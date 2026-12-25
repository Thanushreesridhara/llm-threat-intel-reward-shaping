# ruff: noqa: E501, I001  (unsloth has to be imported before transformers)
"""Did the six SFT runs compute their gradients in float16 instead of bf16? (D93; the fault is described in reports/M7_code.md, section 4.)

  m6_precision.py sft          gradients of the SFT setup (Unsloth and the trainer of scripts/m6_sft.py); then of the same model by hand, with
                               the loss in bf16 and, on purpose, in float16
  m6_precision.py reference    the same batches without Unsloth: float32 for everything but the 4-bit weights; then plain bf16
  m6_precision.py compare      the comparison and the verdict (CPU)

Batches: the 16 rows of step 1 (first weights) and of step 301 (weights of checkpoint 300) of each of the six runs. The runs logged loss and
gradient norm for these steps, so the comparison covers the runs themselves and not only a repetition of them.

Rule, written before the check. The runs count as affected if one of these holds:
  1. a layer of the SFT setup ran under float16, in the forward pass or in its repetition during the backward pass;
  2. on any batch the SFT gradient is further from the float32 reference than twice the distance of plain bf16;
  3. on any batch the gradient norm that the run logged differs from the reference by more than 5%.
There is no verdict, only an error, if no layer was seen, if the 4-bit weights of the two models differ, or if the comparison in float16 did not
run in float16. The gradients made in float16 on purpose show whether rule 2 would notice the fault.
Distance: length of the difference between two gradients over all LoRA weights, divided by the length of the reference.
"""

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import m6_sft as S  # noqa: E402

from ctirl.train import sft  # noqa: E402

OUT = sft.ROOT / "outputs/m6/precision"
STEPS, TIMES, NORM_SHARE = (1, 301), 2.0, 0.05


def points() -> list[dict]:
    out = []
    for data in ("v24", "quote"):
        for seed in (42, 1337, 80085):
            run = sft.ROOT / f"outputs/m6/sft/{data}_{seed}"
            logged = S.metrics(run)
            for step in STEPS:
                weights = OUT / f"init_{seed}.safetensors" if step == 1 else run / "checkpoints/checkpoint-300/adapter_model.safetensors"
                out.append({"name": f"{data}_{seed}_{step}", "data": data, "seed": seed, "step": step, "weights": weights} | {k: logged[step][k] for k in ("rows", "loss", "grad_norm")})
    return out


def set_weights(model, path: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    assert not set_peft_model_state_dict(model, load_file(str(path))).unexpected_keys


def gradients(model) -> dict:
    return {n: p.grad.detach().float().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}


def save(name: str, grads: dict, **facts) -> None:
    from safetensors.torch import save_file

    save_file(grads, str(OUT / f"{name}.safetensors"))
    (OUT / f"{name}.json").write_text(json.dumps(facts) + "\n")


def fingerprint(model) -> str:
    """Hash of all 4-bit weights and their scales: both models have to start from the same ones."""
    import torch

    h, n = hashlib.sha256(), 0
    for name, m in sorted(model.named_modules(), key=lambda x: x[0]):
        if name.endswith("base_layer"):
            q, n = m.weight.quant_state, n + 1
            for t in (m.weight.data, q.absmax, q.offset, q.state2.absmax):
                h.update(t.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return f"{n} layers {h.hexdigest()[:16]}"


def by_hand(model, batch: list[dict], dtype=None, **more) -> float:
    """Loss and gradients of one batch as in training: mean over all response tokens of the batch. dtype None means no autocast."""
    import torch

    n, total = sum(x != sft.IGNORE for e in batch for x in e["labels"]), 0.0
    model.zero_grad(set_to_none=True)
    for e in batch:
        ids = torch.tensor([e["input_ids"]], device="cuda")
        with torch.autocast("cuda", dtype=dtype or torch.bfloat16, enabled=dtype is not None):
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=torch.tensor([e["labels"]], device="cuda"), num_items_in_batch=n, **more).loss
        loss.backward()
        total += float(loss.detach())
    return total


def watch(model) -> Counter:
    """Counts the autocast type at every decoder layer, in the forward pass and in its repetition for gradient checkpointing.
    Not at the projections: Unsloth computes them in one fused step and never calls these modules."""
    import torch

    seen: Counter = Counter()

    def note(module, args):
        seen[str(torch.get_autocast_dtype("cuda")) if torch.is_autocast_enabled("cuda") else "no autocast"] += 1

    for name, m in model.named_modules():
        if re.search(r"\.layers\.\d+$", name):
            m.register_forward_pre_hook(note)
    return seen


def free_gpu() -> None:
    if (used := S.Vram().start_mib) > 2500:
        raise SystemExit(f"ABORT: {used} MiB of GPU memory is in use already")


def run_sft() -> int:
    free_gpu()
    OUT.mkdir(parents=True, exist_ok=True)
    examples = {d: S.examples_of(d)[0] for d in ("v24", "quote")}
    import unsloth  # noqa: F401  (same order as in m6_sft.train)
    import gc
    import tempfile
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import TrainerCallback, set_seed

    for seed in (42, 1337, 80085):
        set_seed(seed)
        model = S.load_model(seed)
        save_file({k: v.contiguous() for k, v in get_peft_model_state_dict(model).items()}, str(OUT / f"init_{seed}.safetensors"))
        same, seen, own = fingerprint(model), watch(model), vars(model).get("forward")
        for p in (x for x in points() if x["seed"] == seed):
            batch, got = [examples[p["data"]][i] for i in p["rows"]], {}

            class Grab(TrainerCallback):
                def on_pre_optimizer_step(self, a, state, control, model=None, got=got, **k):
                    got.update(gradients(model))

            set_weights(model, p["weights"])
            seen.clear()
            with tempfile.TemporaryDirectory() as tmp:
                trainer = sft.make_trainer(model, batch, Path(tmp), {"max_steps": 1, "seed": seed}, learning_rate=0.0, max_grad_norm=0.0, save_strategy="no")
                trainer.add_callback(Grab())
                trainer.train()
                loss = S.metrics(Path(tmp))[1]["loss"]
            save(f"{p['name']}_sft", got, loss=loss, seen=dict(seen), mixed_precision=trainer.accelerator.mixed_precision, weights4bit=same)
            for k in ("forward", "_original_forward"):  # accelerate leaves its bf16 context around the model
                vars(model).pop(k, None)
            if own is not None:
                model.forward = own
            for label, dtype in (("hand", torch.bfloat16), ("float16", torch.float16)):
                set_weights(model, p["weights"])
                seen.clear()
                loss = by_hand(model, batch, dtype)
                save(f"{p['name']}_{label}", gradients(model), loss=loss, seen=dict(seen))
            model.zero_grad(set_to_none=True)
            print(p["name"], "done", flush=True)
        del model, trainer, own
        gc.collect()
        torch.cuda.empty_cache()
    return 0


def all_in(model, dtype) -> None:
    """The type of everything but the 4-bit and the LoRA weights, and the type in which the 4-bit layers compute. bf16 to float32 is exact."""
    for p in model.parameters():
        if p.is_floating_point() and not p.requires_grad:
            p.data = p.data.to(dtype)
    for m in model.modules():
        if hasattr(m, "compute_dtype"):
            m.compute_dtype, m.compute_type_is_set = dtype, True


def run_reference() -> int:
    free_gpu()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    s = sft.SETTINGS
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(S.snapshot(), quantization_config=q, dtype=torch.bfloat16, device_map={"": 0})  # as in training
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=s["lora_r"], lora_alpha=s["lora_alpha"], lora_dropout=0.0, target_modules=s["target_modules"], bias="none", task_type="CAUSAL_LM"))
    model.train()
    assert "unsloth" not in sys.modules
    examples, same = {d: S.examples_of(d)[0] for d in ("v24", "quote")}, fingerprint(model)
    assert {p.dtype for p in model.parameters() if p.requires_grad} == {torch.float32}
    for label, dtype in (("float32", torch.float32), ("bf16", torch.bfloat16)):
        all_in(model, dtype)
        for p in points():
            set_weights(model, p["weights"])
            loss = by_hand(model, [examples[p["data"]][i] for i in p["rows"]], torch.bfloat16 if label == "bf16" else None)
            save(f"{p['name']}_{label}", gradients(model), loss=loss, weights4bit=same)
        print(label, "done", flush=True)
    return 0


def distance(g: dict, ref: dict) -> float:
    assert g.keys() == ref.keys()
    square = lambda x: float((x.double() ** 2).sum())  # noqa: E731
    return math.sqrt(sum(square(g[k] - ref[k]) for k in ref) / sum(square(x) for x in ref.values()))


def verdict(rows: list[dict], seen: set[str]) -> tuple[list[str], int]:
    """What speaks for float16 in the runs, by the rule above, and on how many batches rule 2 notices float16 on purpose."""
    if not seen:
        raise ValueError("no layer was seen; the check says nothing")
    found = ["rule 1: a layer ran under float16"] if "torch.float16" in seen else []
    found += [f"rule 2: {r['name']}" for r in rows if not r["sft"] <= TIMES * r["bf16"]]
    found += [f"rule 3: {r['name']}" for r in rows if not abs(r["logged"] / r["norm"] - 1) <= NORM_SHARE]
    return found, sum(not r["float16"] <= TIMES * r["bf16"] for r in rows)


def compare() -> int:
    from safetensors.torch import load_file

    rows, seen, prints = [], Counter(), set()
    print("| run, step | distance: SFT setup | plain bf16 | float16 on purpose | gradient norm: logged by the run | reference | loss: logged | reference |\n|---|---|---|---|---|---|---|---|")
    for p in points():
        ref = load_file(str(OUT / f"{p['name']}_float32.safetensors"))
        facts = {k: json.loads((OUT / f"{p['name']}_{k}.json").read_text()) for k in ("sft", "hand", "float16", "float32")}
        d = {k: distance(load_file(str(OUT / f"{p['name']}_{k}.safetensors")), ref) for k in ("sft", "hand", "bf16", "float16")}
        norm = math.sqrt(sum(float((x.double() ** 2).sum()) for x in ref.values()))
        seen.update(facts["sft"]["seen"])
        prints |= {facts["sft"]["weights4bit"], facts["float32"]["weights4bit"]}
        if set(facts["float16"]["seen"]) != {"torch.float16"} or len(prints) != 1:
            raise ValueError(f"{p['name']}: float16 on purpose ran in {facts['float16']['seen']}, 4-bit weights {prints}; the check says nothing")
        rows.append(d | {"name": p["name"], "logged": p["grad_norm"], "norm": norm})
        print(f"| {p['data']}, seed {p['seed']}, step {p['step']} | {100 * d['sft']:.2f}% | {100 * d['bf16']:.2f}% | {100 * d['float16']:.2f}% | {p['grad_norm']:.4f} | {norm:.4f} | {p['loss']:.4f} | {facts['float32']['loss']:.4f} |")
    found, noticed = verdict(rows, set(seen))
    print(f"\nautocast type at the decoder layers in the SFT setup: {dict(seen)} passes; 4-bit weights the same in both models ({prints.pop()})")
    print(f"by hand in bf16, largest distance {100 * max(r['hand'] for r in rows):.2f}%; rule 2 notices float16 on {noticed} of {len(rows)} batches")
    print("NOT AFFECTED" if not found else "AFFECTED, stop and report:\n  " + "\n  ".join(found))
    return 3 if found else 0


if __name__ == "__main__":
    todo = {"sft": run_sft, "reference": run_reference, "compare": compare}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        raise SystemExit(__doc__)
    sys.exit(todo[sys.argv[1]]())
