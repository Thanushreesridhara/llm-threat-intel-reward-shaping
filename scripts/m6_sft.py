# ruff: noqa: E501, I001  (unsloth has to be imported before transformers)
"""M6, Model A: supervised fine-tuning on a frozen set. The two runs differ only in --data.

  m6_sft.py train --data v24 --out DIR --max-steps 20 [--stop-at 10]   smoke run; the learning-rate schedule has 20 steps
  m6_sft.py train --data v24 --out DIR --max-steps 20 --resume         continue; the configuration must be the same
  m6_sft.py train --data v24 --out DIR --max-steps 2 --longest         memory probe on the longest examples
  m6_sft.py train --data v24 --out DIR --full --go D99                 2 epochs; needs a committed decision "go for the full SFT runs"
  m6_sft.py check --out DIR          new process: the step-1 loss by hand, and the saved adapter against the trained model
  m6_sft.py compare --out A --with B losses, order, learning rate and adapter weights of two runs
  m6_sft.py generate --out DIR       vLLM as in the evaluation, with the adapter, on 5 SFT-pool prompts

Outputs hold item text, so they stay under outputs/ (not committed). Nothing here reads the validation, GRPO or sealed pools.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
if "generate" not in sys.argv[1:2]:  # vLLM cannot map its memory with this setting on this machine; run_eval.py does not set it either
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if shutil.which("cc") is None:
    os.environ.setdefault("CC", str(HERE / "zig-cc"))

from ctirl.train import sft  # noqa: E402
from ctirl.utils.pins import MODEL_ID, MODEL_REVISION  # noqa: E402

os.environ.update(sft.SETTINGS["env"])  # before unsloth is imported; also in the configuration hash

GO_TEXT = "go for the full SFT runs"
PROBE_ROWS = [0, 400, 800, 1200, 1600, 2000, 2400, 2700]  # fixed rows for the reload check


def approved(decision: str | None) -> bool:
    text = subprocess.run(["git", "show", "HEAD:DECISIONS.md"], cwd=sft.ROOT, capture_output=True, text=True, check=True).stdout
    return bool(decision) and any(x.startswith(f"| {decision} |") and GO_TEXT in x for x in text.splitlines())


class Vram(threading.Thread):
    """Device-wide use through NVML, desktop included."""

    def __init__(self):
        super().__init__(daemon=True)
        import pynvml

        pynvml.nvmlInit()
        self.read = lambda h=pynvml.nvmlDeviceGetHandleByIndex(0): pynvml.nvmlDeviceGetMemoryInfo(h).used // 1024**2
        self.start_mib = self.peak = self.read()

    def run(self):
        while True:
            self.peak = max(self.peak, self.read())
            time.sleep(0.2)


def pool() -> dict:
    import m5_full as M

    return {r["id"]: r for r in M.all_rows()}  # the frozen SFT pool; checks every text hash


def snapshot() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot())


def load_model(seed: int, adapter: Path | None = None, lora: bool = True):
    from unsloth import FastLanguageModel
    import torch

    s = sft.SETTINGS
    model, _ = FastLanguageModel.from_pretrained(model_name=snapshot(), use_exact_model_name=True, max_seq_length=s["max_seq_length"], load_in_4bit=True, dtype=torch.bfloat16)
    q = model.config.quantization_config
    q = q if isinstance(q, dict) else q.to_dict()
    assert q["load_in_4bit"] and q["bnb_4bit_quant_type"] == "nf4" and q["bnb_4bit_use_double_quant"] and "bfloat16" in str(q["bnb_4bit_compute_dtype"]), q
    if adapter:
        from peft import PeftModel

        return PeftModel.from_pretrained(model, str(adapter))
    if not lora:
        return model
    return FastLanguageModel.get_peft_model(model, r=s["lora_r"], lora_alpha=s["lora_alpha"], lora_dropout=s["lora_dropout"], bias="none", target_modules=s["target_modules"],
                                            use_gradient_checkpointing=s["gradient_checkpointing"], random_state=seed)


def by_hand(model, examples: list[dict]) -> list[tuple[float, int]]:
    """(summed cross-entropy, number of tokens) per example, over the response tokens only, from the logits."""
    import torch

    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    was, out = model.training, []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for e in examples:
            ids = torch.tensor([e["input_ids"]], device="cuda")
            start = e["labels"].index(next(x for x in e["labels"] if x != sft.IGNORE))
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, start - 1 : -1].float()
            out.append((float(torch.nn.functional.cross_entropy(logits, ids[0, start:], reduction="sum")), ids.shape[1] - start))
    model.train(was)
    os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
    return out


def examples_of(data: str, subset: str = "all") -> tuple[list[dict], str]:
    rows, digest = sft.verified_rows(data)
    ex = sft.encode_all(tokenizer(), rows, pool())
    if subset == "longest":
        ex = sorted(ex, key=lambda e: -len(e["input_ids"]))[:32]
    return ex, digest


def train(a) -> int:
    if a.full and not approved(a.go):
        print(f"ABORT: a full run needs --go with a committed decision that says '{GO_TEXT}'")
        return 1
    if not a.full and not a.max_steps:
        print("ABORT: give --max-steps (smoke run) or --full")
        return 1
    if subprocess.run(["git", "status", "--porcelain", "src", "scripts/m6_sft.py"], cwd=sft.ROOT, capture_output=True, text=True, check=True).stdout.strip() and a.full:
        print("ABORT: the code is not committed")
        return 1
    subset = "longest" if a.longest else "all"
    ex, digest = examples_of(a.data, subset)  # the hash is checked here, before the model is loaded
    cfg = sft.run_config(a.data, digest, a.seed, -1 if a.full else a.max_steps, subset)
    checkpoint = sft.open_run(a.out, cfg, a.resume)
    vram = Vram()
    if vram.start_mib > 2500:
        print(f"ABORT: {vram.start_mib} MiB of GPU memory is in use already")
        return 2
    vram.start()
    import unsloth  # noqa: F401  (before transformers)
    import torch
    from transformers import set_seed

    set_seed(a.seed)
    model = load_model(a.seed)
    trainer = sft.make_trainer(model, ex, a.out, cfg, a.stop_at, a.save_steps)
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    step, total = trainer.state.global_step, trainer.state.max_steps
    rec = {"data": a.data, "config_hash": cfg["config_hash"], "settings_hash": cfg["settings_hash"], "from_step": int(checkpoint.name.split("-")[1]) if checkpoint else 0, "step": step, "of": total,
           "train_seconds": round(time.time() - began, 1), "gpu_start_mib": vram.start_mib, "gpu_peak_device_mib": vram.peak, "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() // 1024**2,
           "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() // 1024**2, "longest_example": max(len(e["input_ids"]) for e in ex)}
    if step >= total:
        model.save_pretrained(str(a.out / "adapter"))
        rec["adapter_sha256"] = hashlib.sha256((a.out / "adapter/adapter_model.safetensors").read_bytes()).hexdigest()
        if subset == "all":
            rec["probe"] = by_hand(model, [ex[i] for i in PROBE_ROWS])
    with (a.out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print("RUN " + json.dumps(rec), flush=True)
    return 0


def metrics(out: Path) -> dict:
    return {d["step"]: d for d in map(json.loads, (out / "metrics.jsonl").read_text().splitlines())}


def check(a) -> int:
    """In a new process: Trainer's first loss equals the response-only loss worked out from the logits, and the saved adapter gives exactly the losses of the trained model.

    The adapter goes into a model built as for training. Until 2026-12-25 it was loaded with PeftModel and allowed 1%: that path rounds differently (up to 1.2% per
    row), and the adapter of step 300 differed by only 1.5%, so the check could hardly tell a wrong adapter from the right one."""
    import unsloth  # noqa: F401
    import gc
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = json.loads((a.out / "config.json").read_text())
    ex, digest = examples_of(cfg["data"])
    assert digest == cfg["data_sha256"]
    first = metrics(a.out)[1]
    base = load_model(cfg["seed"], lora=False)  # at step 1 the adapter still adds nothing
    parts = by_hand(base, [ex[i] for i in first["rows"]])
    hand = sum(x for x, _ in parts) / sum(n for _, n in parts)
    print(f"step-1 loss: trainer {first['loss']:.4f}, by hand over the {sum(n for _, n in parts)} response tokens {hand:.4f}; tokens agree {sum(n for _, n in parts) == first['response_tokens']}")
    del base
    gc.collect()
    torch.cuda.empty_cache()
    want = [json.loads(x) for x in (a.out / "runs.jsonl").read_text().splitlines()][-1]["probe"]
    model = load_model(cfg["seed"])
    unexpected = set_peft_model_state_dict(model, load_file(str(a.out / "adapter/adapter_model.safetensors"))).unexpected_keys
    got = by_hand(model, [ex[i] for i in PROBE_ROWS])
    rel = max(abs(g[0] - w[0]) / w[0] for g, w in zip(got, want, strict=True))
    mean = lambda p: sum(x for x, _ in p) / sum(n for _, n in p)  # noqa: E731
    print(f"reload: loss on {len(want)} fixed rows, trained model {mean(want):.5f}, adapter from disk {mean(got):.5f}, largest relative difference per row {rel:.2e}")
    ok = abs(hand - first["loss"]) / hand < 0.01 and rel == 0 and not unexpected
    print("CHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def compare(a) -> int:
    from safetensors.torch import load_file

    x, y = metrics(a.out), metrics(a.other)
    assert x.keys() == y.keys(), "different steps"
    print(f"{len(x)} steps; same rows in the same order {all(x[s]['rows'] == y[s]['rows'] for s in x)}; same learning rates {all(x[s]['lr'] == y[s]['lr'] for s in x)}")
    d = {s: abs(x[s]["loss"] - y[s]["loss"]) for s in x}
    print(f"loss difference: largest {max(d.values()):.2e} at step {max(d, key=d.get)}; last step {x[max(x)]['loss']:.5f} and {y[max(y)]['loss']:.5f}")
    p, q = (load_file(str(o / "adapter/adapter_model.safetensors")) for o in (a.out, a.other))
    num, den = sum(float((p[k] - q[k]).float().pow(2).sum()) for k in p) ** 0.5, sum(float(p[k].float().pow(2).sum()) for k in p) ** 0.5
    print(f"adapter weights: bit-identical {all(bool((p[k] == q[k]).all()) for k in p)}; relative distance {num / den:.2e}")
    return 0


def generate(a) -> int:
    import random

    import run_eval as E  # same sampling, cap and engine settings as the evaluation
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from ctirl.rewards.format import VALID, reward_format
    from ctirl.rewards.parsing import primary_id

    items = pool()
    pick = [items[i] for i in random.Random(42).sample(sorted(items), 5)]
    tok = tokenizer()
    llm = LLM(model=snapshot(), quantization="bitsandbytes", dtype="bfloat16", max_model_len=E.MAX_MODEL_LEN, gpu_memory_utilization=0.75, seed=42, enable_lora=True, max_lora_rank=sft.SETTINGS["lora_r"])
    prompts = [sft.prompt_text(tok, r["family"], r["text"]) for r in pick]
    params = SamplingParams(**E.SAMPLING, n=3, max_tokens=E.CAP, seed=42)
    outs = llm.generate(prompts, params, lora_request=LoRARequest("a", 1, str((a.out / "adapter").resolve())))
    rows = []
    for r, o in zip(pick, outs, strict=True):
        same = list(o.prompt_token_ids) == [t for t, y in zip(*(sft.encode(tok, r["family"], r["text"], "x")[k] for k in ("input_ids", "labels")), strict=True) if y == sft.IGNORE]
        for s in o.outputs:
            rows.append({"id": r["id"], "family": r["family"], "gold": r["gold"], "answer": primary_id(s.text, r["family"]), "format_valid": reward_format(s.text) == VALID, "tokens": len(s.token_ids),
                         "ended_with_end_token": s.finish_reason == "stop" and s.token_ids[-1] == tok.convert_tokens_to_ids(sft.END), "prompt_tokens_equal_training": same, "completion": s.text})
    (a.out / "generated.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows)
    print(f"GENERATED {n} answers for {len(pick)} SFT-pool prompts: format valid {sum(r['format_valid'] for r in rows)}, ended with {sft.END} {sum(r['ended_with_end_token'] for r in rows)}, prompt tokens equal to training {sum(r['prompt_tokens_equal_training'] for r in rows)}, right answer {sum(r['answer'] == r['gold'] for r in rows)}; tokens {min(r['tokens'] for r in rows)} to {max(r['tokens'] for r in rows)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "check", "compare", "generate"])
    p.add_argument("--data", choices=list(sft.DATA))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--with", dest="other", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--stop-at", type=int)
    p.add_argument("--save-steps", type=int, default=25)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--longest", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--go", metavar="DECISION")
    a = p.parse_args()
    if a.command == "train" and (not a.data or (a.full and (a.max_steps or a.stop_at or a.longest))):
        p.error("train needs --data; --full takes no step options")
    if a.command == "compare" and not a.other:
        p.error("compare needs --with")
    return {"train": train, "check": check, "compare": compare, "generate": generate}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
