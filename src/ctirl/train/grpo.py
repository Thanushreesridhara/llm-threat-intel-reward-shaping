"""Dr. GRPO runs of M7 (reports/M7_plan.md): settings, arms, prompt order, request seeds, log, trainer.

The arms B', C, R and B'' share every setting; only the ID term differs. scripts/m7_grpo.py loads the model and the
frozen prompts. Nothing here reads a pool. The log holds prompt IDs and answers, so it stays under outputs/.
"""

import copy
import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from ctirl.eval.answer_types import TYPES, answer_type
from ctirl.rewards import ontology
from ctirl.rewards.composite import ARMS as ID_TERMS
from ctirl.rewards.format import VALID, completion_text, reward_format
from ctirl.rewards.graph import normalise_id
from ctirl.rewards.parsing import primary_id
from ctirl.utils.pins import MODEL_ID, MODEL_REVISION

SETTINGS = {
    "model": f"{MODEL_ID}@{MODEL_REVISION}",
    "quantization": "4-bit nf4, double quant, bf16 compute",
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "gradient_checkpointing": "unsloth",
    "prompts_per_step": 8, "group": 6, "micro_batch": 1, "max_prompt": 1536,
    "trainer": {
        "learning_rate": 1e-5, "max_completion_length": 1024, "loss_type": "dr_grpo", "scale_rewards": "none",
        "beta": 0.0,  # how answers are sampled comes with `inputs` in run_config: GRPO_SAMPLING in open_pools.py (D93)
        # The plan does not name the values below. They are the library defaults that the M1 test ran with, written out
        # so that they are the same in every arm (C9 and C11 in DECISIONS.md).
        "lr_scheduler_type": "linear", "warmup_steps": 0.1, "weight_decay": 0.001, "max_grad_norm": 1.0,
        "optim": "paged_adamw_8bit", "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
        "num_iterations": 1, "epsilon": 0.2, "importance_sampling_level": "token", "mask_truncated_completions": False,
        "vllm_importance_sampling_correction": True, "vllm_importance_sampling_mode": "token_truncate",
        "vllm_importance_sampling_clip_max": 3.0,
    },
    "max_logp_gap": 0.05,  # a run stops above it: engine against trainer, mean per step; 0.013 to 0.021 in M1
    "gpu_memory_utilization": 0.65,  # M1: 12.6 GB at the peak with every prompt and answer at full length
    "save_steps": 25,  # full checkpoints to resume from; the last two are kept
    "keep_every": 100,  # adapters that are kept for Dev-Select
    # As in M1 and in the evaluation. Any other switch of these libraries is refused (foreign_switches).
    "env": {"UNSLOTH_LORA_BASE_INT8_FROM_4BIT": "0", "UNSLOTH_GC_KEEP_LAYERS": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
}
COMMON = {"start": "model_a", "steps": 500, "brevity": True}
ARMS = {  # name in files: what differs from COMMON
    "Bp": {"id_term": "binary"},  # B'
    "C": {"id_term": "ontology"},
    "R": {"id_term": "control"},
    "Bpp": {"id_term": "shallow"},  # B''
    "C1": {"id_term": "ontology", "start": "base", "steps": 1000},
    "C2": {"id_term": "ontology", "brevity": False},
}
LABELS = {"Bp": "B'", "Bpp": "B''"}
CHECKPOINT_FILES = ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")
CODE = ("src/ctirl/train/grpo.py", "src/ctirl/rewards/*.py", "src/ctirl/eval/answer_types.py", "scripts/m7_pool.py",
        "scripts/m7_control_r.py", "scripts/m7_grpo.py", "scripts/open_pools.py", "scripts/run_eval.py",
        "scripts/m4_counts.py", "uv.lock")  # everything that decides how a run trains
LOGP_GAP = "sampling/sampling_logp_difference/mean"  # the library's name for it
PLAN = ("arm", "id_term", "seed", "steps", "start", "brevity", "order_sha256", "inputs")  # of one run; never changes
CONDITIONS = ("code", "versions", "settings", "inputs", "overrides")  # what two runs have to share to be compared
SMOKE_SEED = 990001  # of the GPU checks; not a training seed
REPLAY = "replay.jsonl"  # the answers of the leg 'straight', which the resume test trains on again
TEST_BETA = 0.02  # the old value of the plan; only the test uses it


def sha(x) -> str:
    return hashlib.sha256(x if isinstance(x, bytes) else json.dumps(x, sort_keys=True).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    """A last line that a crash cut short is left out."""
    lines = path.read_text().splitlines() if path.exists() else []
    try:
        last = [json.loads(line) for line in lines[-1:]]
    except json.JSONDecodeError:
        last = []
    return [json.loads(line) for line in lines[:-1]] + last


def code_hash(root: Path) -> str:
    files = sorted(p for pattern in CODE for p in root.glob(pattern))
    return sha([[str(p.relative_to(root)), sha(p.read_bytes())] for p in files])[:12]


def foreign_switches(environ: dict) -> list[str]:
    """Environment variables that can change how the libraries train without a trace in the configuration."""
    prefixes = ("UNSLOTH_", "VLLM_", "TRL_", "ACCELERATE_", "PYTORCH_")
    return sorted(k for k, v in environ.items() if k.startswith(prefixes) and SETTINGS["env"].get(k) != v)


def raw_clock() -> float:
    """For durations, within one process. On this WSL machine the normal clock jumps back by up to 2 s and
    time.monotonic() runs about 7% too fast; this clock agrees with a stopwatch."""
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


class StopAndAsk(Exception):
    """The run must not go on before the owner has looked at it."""


def save_stop(file: Path, out: Path, kind: str, step: int, why: str, row: dict | None = None) -> StopAndAsk:
    """Keeps a stop for good, with the complete row of the log, and returns the exception to raise.

    A resumed run does its last steps again and moves their rows out of the log, so the log alone would not keep it.
    scripts/m7_grpo.py starts nothing as long as `file` has a stop that the owner has not approved.
    """
    inside = out != file.parent and out.is_relative_to(file.parent)
    stop = {"run": str(out.relative_to(file.parent)) if inside else out.name, "kind": kind, "step": step, "why": why,
            "clock": time.time(), "metrics": row}
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a") as f:
        f.write(json.dumps(stop) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return StopAndAsk(f"step {step}: {why}")


def stop_reasons(row: dict, vllm: bool = True, probe: bool = False) -> dict[str, str]:
    """Why a run has to stop after the step of this row of the log, by kind. Also read by scripts/m7_grpo.py."""
    found, limit = {}, SETTINGS["max_logp_gap"]
    gaps = [(row.get("library") or {}).get(LOGP_GAP)]
    if row.get("replayed"):  # the library compares with the saved answers, so the engine's own ones count as well
        gaps.append(row["replayed"].get("engine_gap"))
    gap = next((g for g in gaps if not (g is not None and g <= limit)), gaps[0])
    if not probe and (row.get("kl") or row.get("reference_passes")):
        found["KL"] = "a KL term or a reference pass appeared although beta is 0"
    if vllm and not (gap is not None and gap <= limit):
        found["log-probability"] = (
            "the log-probabilities of the engine and of the trainer are "
            f"{gap if gap is None else round(gap, 4)} apart on average, the limit is {limit}. "
            "The engine may not have the trainer's weights")
    return found


# --- one run ----------------------------------------------------------------------------------------------------------


def prompt_order(ids, seed: int, steps: int, per_step: int = SETTINGS["prompts_per_step"]) -> list[str]:
    """The prompts of a run, `per_step` for each step.

    Passes over the whole pool follow one another. Each pass sorts the IDs by a hash of seed, pass and ID, so the arm
    plays no part and a shorter run sees the first prompts of a longer one.
    """
    ids, order, number = sorted(set(ids)), [], 0
    while len(order) < steps * per_step:
        order += sorted(ids, key=lambda i: hashlib.sha256(f"{seed}|{number}|{i}".encode()).digest())
        number += 1
    return order[: steps * per_step]


def versions() -> dict:
    import importlib.metadata as md

    names = ("torch", "transformers", "trl", "unsloth", "unsloth_zoo", "vllm", "peft", "bitsandbytes", "accelerate")
    return {n: md.version(n) for n in names}


def run_config(arm: str, seed: int, steps: int, order: list[str], inputs: dict) -> dict:
    """`inputs`: hashes of the prompts, of R's file and of Model A, and the sampling settings, for every arm alike.

    `settings_hash` covers everything but the ID term, so it is the same for B', C, R and B'' of one seed.
    """
    own = COMMON | ARMS[arm]
    shared = {"settings": SETTINGS, "seed": seed, "steps": steps, "start": own["start"], "brevity": own["brevity"],
              "order_sha256": sha(order), "inputs": inputs, "versions": versions()}
    cfg = shared | {"arm": arm, "id_term": own["id_term"], "settings_hash": sha(shared)[:12]}
    return cfg | {"config_hash": sha(cfg)[:12]}


def last_checkpoint(out: Path) -> Path | None:
    """The newest checkpoint that has every file; a crash during saving can leave a partial one behind."""
    good = [p for p in (out / "checkpoints").glob("checkpoint-*") if all((p / n).exists() for n in CHECKPOINT_FILES)]
    return max(good, key=lambda p: int(p.name.split("-")[1]), default=None)


def finished(out: Path) -> bool:
    return any("adapter_sha256" in r for r in read_jsonl(out / "runs.jsonl"))


def step_of(checkpoint: Path | None) -> int:
    return int(checkpoint.name.split("-")[1]) if checkpoint else 0


def open_run(out: Path, cfg: dict, resume: bool, changed: bool = False) -> Path | None:
    """Write or check config.json. Returns the checkpoint to resume from. A finished run is never started again.

    `changed`: the owner has approved that this run goes on under other conditions than it began with; the caller has to
    check that. The old conditions stay in config.json under `earlier`. Prompts, inputs and plan of a run never change.
    """
    old = out / "config.json"
    if finished(out):
        raise SystemExit(f"ABORT: {out.name} is finished; a finished run is never repeated")
    if not resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"ABORT: {out} is not empty; use --resume")
        out.mkdir(parents=True, exist_ok=True)
        old.write_text(json.dumps(cfg, indent=1) + "\n")
        return None
    before = json.loads(old.read_text()) if old.exists() else None
    same = before is not None and all(before.get(k) == cfg.get(k) for k in ("config_hash", "code"))
    if before is None or not (same or changed):
        raise SystemExit(f"ABORT: {out} has no run with this configuration; not resumed")
    checkpoint = last_checkpoint(out)  # None after a crash before the first one: the run starts again from step 0
    if not same:
        if other := [k for k in PLAN if before.get(k) != json.loads(json.dumps(cfg.get(k)))]:
            raise StopAndAsk(f"{out.name} was begun with another {', '.join(other)}; it cannot be continued")
        then = {k: before.get(k) for k in CONDITIONS} | {"until_step": step_of(checkpoint)}
        earlier = [*before.get("earlier", []), *([then] if checkpoint else [])]  # else nothing is left of that part
        partial = old.with_suffix(".partial")
        partial.write_text(json.dumps(cfg | {"earlier": earlier}, indent=1) + "\n")
        partial.replace(old)
    for name in ("metrics.jsonl", "answers.jsonl"):
        trim(out / name, step_of(checkpoint))
    return checkpoint


def trim(path: Path, step: int) -> None:
    """Steps after the checkpoint are done again. Their old rows move to <name>.redone.jsonl: no step counts twice."""
    rows = read_jsonl(path)
    with path.with_suffix(".redone.jsonl").open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows if r["step"] > step)
    partial = path.with_suffix(".partial")
    partial.write_text("".join(json.dumps(r) + "\n" for r in rows if r["step"] <= step))
    partial.replace(path)


def close_run(out: Path, cfg: dict, trainer, checkpoint: Path | None, facts: dict) -> dict:
    """The record of this part of a run. After the last step, that step's checkpoint becomes the final model."""
    step, total = trainer.state.global_step, trainer.state.max_steps
    began = step_of(checkpoint)
    record = {k: cfg.get(k) for k in ("arm", "seed", "config_hash", "settings_hash", "code")}
    record |= {"from_step": began, "step": step, "of": total, "loaded_exactly": trainer.loaded_exactly,
               "finite_weights": not trainer.diverged, **facts}
    if step >= total or trainer.diverged:
        keep_adapter(out / f"checkpoints/checkpoint-{step}", out / "adapter")
        record["adapter_sha256"] = sha((out / "adapter/adapter_model.safetensors").read_bytes())
    with (out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record


# --- model ------------------------------------------------------------------------------------------------------------


def adapter_problems(folder: Path) -> list[str]:
    """Is this an adapter with the shape that the runs train?"""
    cfg = json.loads((folder / "adapter_config.json").read_text())
    want = {k: SETTINGS[k] for k in ("lora_r", "lora_alpha", "lora_dropout", "target_modules")}
    got = {"lora_r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "lora_dropout": cfg["lora_dropout"],
           "target_modules": cfg["target_modules"]}
    return [k for k in want if (sorted(want[k]) != sorted(got[k]) if k == "target_modules" else want[k] != got[k])]


def load_model(adapter: Path | None, seed: int):
    """The 4-bit base with a LoRA adapter and a vLLM engine on the same weights, set up as in the M1 test.

    `adapter` is the folder of Model A. Without it (arm C1) the adapter starts at zero.
    """
    import sys

    if "unsloth" not in sys.modules and {"transformers", "trl", "peft"} & sys.modules.keys():
        raise RuntimeError("unsloth has to be imported before transformers, trl and peft")
    from unsloth import FastLanguageModel  # isort: skip
    import torch
    from huggingface_hub import snapshot_download
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    s = SETTINGS
    if adapter and (wrong := adapter_problems(adapter)):
        raise RuntimeError(f"{adapter} differs from the settings in {wrong}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True),
        use_exact_model_name=True, max_seq_length=s["max_prompt"] + s["trainer"]["max_completion_length"],
        load_in_4bit=True, dtype=torch.bfloat16, fast_inference=True, max_lora_rank=s["lora_r"],
        gpu_memory_utilization=s["gpu_memory_utilization"])
    q = model.config.quantization_config
    q = q if isinstance(q, dict) else q.to_dict()
    if not (q["load_in_4bit"] and q["bnb_4bit_quant_type"] == "nf4" and q["bnb_4bit_use_double_quant"]
            and "bfloat16" in str(q["bnb_4bit_compute_dtype"])):
        raise RuntimeError(f"another quantization than {s['quantization']}: {q}")
    model = FastLanguageModel.get_peft_model(
        model, r=s["lora_r"], lora_alpha=s["lora_alpha"], lora_dropout=s["lora_dropout"], bias="none",
        target_modules=s["target_modules"], use_gradient_checkpointing=s["gradient_checkpointing"], random_state=seed)
    if adapter:
        saved = load_file(str(adapter / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, saved)
        if wrong := differences(saved, get_peft_model_state_dict(model), "adapter"):
            raise RuntimeError(f"Model A did not load exactly: {wrong[:5]}")
    return model, tokenizer


# --- sampling ---------------------------------------------------------------------------------------------------------


def request_seed(seed: int, step: int, index: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}|{step}|{index}".encode()).digest()[:4], "big") >> 1


def seed_requests(llm, seed: int, step, keep, swap=None) -> None:
    """Every request of the vLLM engine gets its own seed, from the training seed, the step and its place in the step.

    Otherwise vLLM draws from one random state that no checkpoint holds, and a resumed run would sample other answers
    than a straight one. The arm plays no part. `step()` gives the current step; `keep` receives the engine's outputs.
    `swap`, for the resume test only, gets what the engine answered and returns the saved answers to train on.
    """
    inner = getattr(llm, "_unseeded_generate", None) or llm.generate
    llm._unseeded_generate = inner

    def generate(prompts, sampling_params=None, **kwargs):
        params = [copy.copy(sampling_params) for _ in prompts]
        for index, p in enumerate(params):
            p.seed = request_seed(seed, step(), index)
        outputs = inner(prompts, sampling_params=params, **kwargs)
        outputs = swap(outputs) if swap else outputs
        keep(outputs)
        return outputs

    llm.generate = generate


def engine_facts(outputs) -> list[dict]:
    """Per answer: prompt tokens, whether it was cut, and the summed negative log-probability of its tokens."""
    facts = []
    for o in outputs:
        a = o.outputs[0]
        nll = None if a.cumulative_logprob is None else -float(a.cumulative_logprob)
        facts.append({"prompt_token_ids": list(o.prompt_token_ids), "cut": a.finish_reason == "length",
                      "nll": nll if nll is not None and abs(nll) < float("inf") else None})
    return facts


# --- saved answers, for the resume test only --------------------------------------------------------------------------
# The engine does not repeat its answers, not even with equal weights, prompts and seeds (D106). So two equal runs drift
# apart, and a comparison of weights says nothing about the resume. In the resume test the repeated and the resumed run
# therefore train on the answers of the uninterrupted one. The engine still answers every prompt with its own weights,
# and those answers are compared with the trainer (`engine_gap`), but nothing is trained on them.


def refuse_replay(file: Path, out: Path, cfg: dict) -> None:
    """Saved answers are for the legs 'repeat' and 'resumed' of the GPU checks, from 'straight' beside them, and never
    for a training run."""
    folder = out.resolve().parent
    if not (out.resolve().name in ("repeat", "resumed") and folder.parent.name == "smoke" and cfg["seed"] == SMOKE_SEED
            and file.resolve() == folder / "straight" / REPLAY):
        raise SystemExit(f"ABORT: only the resume test of the GPU checks may train on saved answers, not {out}")


def saved_answer(step: int, index: int, output) -> dict:
    a = output.outputs[0]
    return {"step": step, "index": index, "prompt": [int(t) for t in output.prompt_token_ids],
            "tokens": [int(t) for t in a.token_ids], "logps": logps_of(a), "text": a.text, "finish": a.finish_reason,
            "sum": None if a.cumulative_logprob is None else float(a.cumulative_logprob),
            "mask": None if a.sampling_mask is None else [[int(t) for t in m] for m in a.sampling_mask.token_ids]}


def logps_of(answer) -> list[float]:
    return [float(at[t].logprob) for t, at in zip(answer.token_ids, answer.logprobs, strict=True)]


def with_saved(output, row: dict):
    """The engine's output with the saved answer in place of its own."""
    output, a = copy.copy(output), copy.copy(output.outputs[0])
    a.token_ids, a.text, a.finish_reason, a.cumulative_logprob = row["tokens"], row["text"], row["finish"], row["sum"]
    a.logprobs = [{t: SimpleNamespace(logprob=p, rank=1, decoded_token=None)}
                  for t, p in zip(row["tokens"], row["logps"], strict=True)]
    if row["mask"] is not None:
        a.sampling_mask = copy.copy(a.sampling_mask)
        a.sampling_mask.token_ids = row["mask"]
    output.outputs = [a]
    return output


# --- log (section 7 of the plan) --------------------------------------------------------------------------------------


def repetition(text: str) -> float:
    """Share of repeated 4-word sequences: the measure of the brevity term, but over the whole answer.

    The brevity term reads only a closed think block, so it does not see an answer that loops until it is cut.
    """
    words = text.split()
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1 - len(set(grams)) / len(grams) if len(words) > 16 else 0.0


def answer_rows(step: int, inputs: list[dict], completions: list, tokens: list[int], paid: list[list[float]],
                names: list[str], graphs: dict, group: int) -> list[dict]:
    """One row per answer: what it says, each reward term, and the advantage (reward minus the mean of its group).

    The ID is read with the training parser, so the answer type is the one that the reward saw.
    """
    rows = []
    for index, (item, completion, count, terms) in enumerate(zip(inputs, completions, tokens, paid, strict=True)):
        family, gold, text = item["family"], item["gold_id"], completion_text(completion)
        answer, graph = normalise_id(primary_id(completion, family)), graphs[family]
        rows.append({"step": step, "index": index, "id": item["prompt_id"], "family": family, "gold": gold,
                     "answer": answer, "type": answer_type(answer, gold, family, graph),
                     "credit_c": ID_TERMS["ontology"][family](answer, gold, graph),
                     "terms": dict(zip(names, terms, strict=True)), "reward": sum(terms), "tokens": count,
                     "format_valid": reward_format(completion) == VALID, "repetition": repetition(text),
                     "completion": text})
    for start in range(0, len(rows), group):
        part = rows[start : start + group]
        if len(part) != group or len({r["id"] for r in part}) != 1:
            raise RuntimeError("the answers of one prompt are not together; advantages would be wrong")
        mean = sum(r["reward"] for r in part) / group
        for r in part:
            r["advantage"] = r["reward"] - mean
    return rows


def step_summary(rows: list[dict], group: int) -> dict:
    n, kinds = len(rows), Counter(r["type"] for r in rows)
    rewards = [[r["reward"] for r in rows[i : i + group]] for i in range(0, n, group)]
    wrong = [r for r in rows if r["type"] not in ("exact", "invalid")]
    paid = [sum(v for k, v in r["terms"].items() if k.startswith("id_")) for r in wrong]
    scored = [r for r in rows if r.get("nll") is not None]
    return {
        "types": {t: kinds[t] / n for t in TYPES},
        "unrelated_but_near": sum(r["credit_c"] == ontology.SHARED_TACTIC for r in rows) / n,
        "terms": {k: sum(r["terms"][k] for r in rows) / n for k in rows[0]["terms"]},
        "reward": sum(r["reward"] for r in rows) / n,
        "flat_groups": sum(max(g) - min(g) < 1e-6 for g in rewards) / len(rewards),
        "mean_abs_advantage": sum(abs(r["advantage"]) for r in rows) / n,
        "wrong_valid": len(wrong) / n,
        "wrong_valid_paid": sum(p > 1e-6 for p in paid) / len(wrong) if wrong else None,
        "wrong_valid_credit": sum(paid) / len(wrong) if wrong else None,
        "tokens": sum(r["tokens"] for r in rows) / n, "longest": max(r["tokens"] for r in rows),
        "cut": sum(r["cut"] for r in rows) / n if "cut" in rows[0] else None,
        "format_valid": sum(r["format_valid"] for r in rows) / n,
        "repetition": sum(r["repetition"] for r in rows) / n,
        # Mean negative log-probability of the sampled tokens: an estimate of the entropy per token when sampling.
        "entropy": sum(r["nll"] for r in scored) / sum(r["tokens"] for r in scored) if scored else None,
    }


def extremes(rows: list[dict], n: int = 10) -> dict:
    """The highest- and the lowest-paid answers. Among equals a hash decides, so that early steps are not preferred."""
    ranked = sorted(rows, key=lambda r: (-r["reward"], sha([r["id"], r["step"], r["index"]])))
    return {"highest": ranked[:n], "lowest": ranked[::-1][:n]}


# --- trainer ----------------------------------------------------------------------------------------------------------


def scores_reference(trainer, model) -> bool:
    """Is this forward pass for a reference: a second model, the adapter switched off, or the copy called "ref"?"""
    from peft.tuners.tuners_utils import BaseTunerLayer

    if getattr(trainer, "ref_model", None) is not None and model is trainer.ref_model:
        return True
    layer = next((m for m in model.modules() if isinstance(m, BaseTunerLayer)), None)
    return layer is not None and (layer.disable_adapters or "ref" in layer.active_adapters)


def beta_problems(trainer) -> list[str]:
    """Part 1 of the beta-0 test. Every run checks it as well, before its first step."""
    found = []
    if trainer.beta != 0 or trainer.args.beta != 0:
        found.append(f"beta is {trainer.beta} in the trainer and {trainer.args.beta} in its arguments")
    if getattr(trainer, "ref_model", None) is not None:
        found.append("there is a reference model")
    if "ref" in getattr(trainer.model, "peft_config", {}):
        found.append("there is a reference copy of the adapter")
    if getattr(trainer.args, "unsloth_sampler_kl_coef", None):
        found.append("a KL term towards the sampling policy is on")
    return found


def differences(saved, live, name: str) -> list[str]:
    """Where two nested states differ. Exact in value; dtype and device do not count."""
    import numpy as np
    import torch

    if torch.is_tensor(saved) or torch.is_tensor(live):
        a, b = (torch.as_tensor(x).detach().cpu().double() for x in (saved, live))
        return [] if a.shape == b.shape and torch.equal(a, b) else [name]
    if isinstance(saved, np.ndarray) or isinstance(live, np.ndarray):
        return [] if np.array_equal(saved, live) else [name]
    if isinstance(saved, dict) and isinstance(live, dict):
        if saved.keys() != live.keys():
            return [f"{name}: other entries"]
        return [x for k in saved for x in differences(saved[k], live[k], f"{name}.{k}")]
    if isinstance(saved, list | tuple) and isinstance(live, list | tuple):
        if len(saved) != len(live):
            return [f"{name}: other length"]
        return [x for i, (a, b) in enumerate(zip(saved, live, strict=True)) for x in differences(a, b, f"{name}.{i}")]
    return [] if saved == live else [name]


def rng_now() -> dict:
    import numpy as np
    import torch

    state = {"python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.random.get_rng_state()}
    return state | ({"cuda": torch.cuda.random.get_rng_state()} if torch.cuda.is_available() else {})


def grpo_arguments(out: Path, cfg: dict, **overrides) -> dict:
    """The arguments of the TRL trainer. The arm is not an input, so no arm can train differently."""
    s = SETTINGS
    return s["trainer"] | cfg["inputs"]["sampling"] | dict(
        output_dir=str(out / "checkpoints"), max_steps=cfg["steps"], num_generations=s["group"],
        per_device_train_batch_size=s["micro_batch"],
        gradient_accumulation_steps=s["group"] * s["prompts_per_step"] // s["micro_batch"],
        use_vllm=True, bf16=True, shuffle_dataset=False,  # prompt_order has fixed the order
        logging_steps=1, logging_nan_inf_filter=False, save_steps=s["save_steps"], save_total_limit=2,
        report_to="none", seed=cfg["seed"], data_seed=cfg["seed"], disable_tqdm=True,
    ) | overrides


def adapter_now(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def one_answer(prompt, answer, logps, mask=None) -> dict:
    """What alone() needs: token IDs of prompt and answer, the engine's log-probability of each token of the answer, and
    the tokens that it could have drawn there (None if the trainer does not use them)."""
    import torch

    if mask is not None:
        wide = max(map(len, mask))
        mask = torch.tensor([[*map(int, m), *[-1] * (wide - len(m))] for m in mask])[None]
    return {"prompt": torch.as_tensor(prompt), "answer": torch.as_tensor(answer), "mask": mask,
            "engine": torch.tensor([float("nan") if x is None else float(x) for x in logps], dtype=torch.float64)}


def answers_of(batch: dict) -> list[dict]:
    """The answers of a training batch, without the padding."""
    out = []
    for i, used in enumerate(batch["completion_mask"]):
        n = int(used.sum())
        out.append({"prompt": batch["prompt_ids"][i][batch["prompt_mask"][i].bool()],
                    "answer": batch["completion_ids"][i][:n],
                    "mask": batch["sampling_mask"][i : i + 1, :n] if "sampling_mask" in batch else None,
                    "engine": batch["sampling_per_token_logps"][i][:n].double().cpu()})
    return out


def alone(trainer, one: dict):
    """The trainer's log-probabilities of one answer, with the weights that it has now. No padding is involved."""
    import torch

    device = next(trainer.model.parameters()).device
    ids = torch.cat([one["prompt"], one["answer"]])[None].to(device)
    extra = {} if one["mask"] is None else {"sampling_mask": one["mask"].to(device)}
    with torch.no_grad():
        logps = trainer._get_per_token_logps_and_entropies(
            trainer.model, ids, torch.ones_like(ids), len(one["answer"]), batch_size=1, **extra)[0]
    return logps[0, -len(one["answer"]) :].double().cpu()


def engine_report(trainer) -> dict:
    """Did the engine answer with the present adapter, or still with the one that the run started from?

    For the answers that the engine gave in one training step, late in a run: its log-probability of every token, and
    the trainer's own, once with the adapter that it had at that step and once with the starting one. `now` and `start`
    are mean squared differences from the engine, one value per answer; a difference counts as 1 at most. `followed` is
    the share of the way from the starting to the present adapter that the engine has gone: about 1 with the right
    weights, about 0 with the old ones.
    """
    import torch

    answers, states = trainer.compared, {"now": trainer.adapter_then, "start": trainer.adapter_at_start}
    before = adapter_now(trainer.model)
    live = {n: p for n, p in trainer.model.named_parameters() if p.requires_grad}

    def put(state):
        with torch.no_grad():
            for name, value in state.items():
                live[name].copy_(value)

    scores = {}
    try:
        for name, state in states.items():
            put(state)
            scores[name] = [alone(trainer, one) for one in answers]
    finally:
        put(before)
    out = {"now": [], "start": [], "followed": 0.0, "gap_now": 0.0, "gap_start": 0.0, "tokens": 0, "not_scored": 0}
    moved = along = 0.0
    for one, now, start in zip(answers, scores["now"], scores["start"], strict=True):
        engine = one["engine"]
        good = engine.isfinite() & now.isfinite() & start.isfinite()
        out["not_scored"] += int((~good).sum())
        if not good.any():
            continue
        engine, now, start = engine[good], now[good], start[good]
        for name, own in (("now", now), ("start", start)):
            gap = (engine - own).abs().clamp(max=1)
            out[name].append(float(gap.square().mean()))
            out[f"gap_{name}"] += float(gap.sum())
        moved += float((now - start).square().sum())
        along += float(((engine - start) * (now - start)).sum())
        out["tokens"] += len(now)
    out["followed"] = along / moved if moved else 0.0
    return out | {k: out[k] / max(out["tokens"], 1) for k in ("gap_now", "gap_start")}


def finite(model) -> bool:
    return all(bool(p.isfinite().all()) for p in model.parameters() if p.requires_grad)


class ProbeDone(Exception):
    """Ends the run of the beta-0 test before the first weight update."""


def make_trainer(model, tokenizer, rows: list[dict], rewards: list, graphs: dict, out: Path, cfg: dict,
                 checkpoint: Path | None = None, stop_at: int | None = None, probe: bool = False,
                 compare_at: int | None = None, stops: Path | None = None, save_answers: bool = False,
                 replay: Path | None = None, **overrides):
    """`rows`: the prompts of the whole run in order, each with prompt, prompt_id, gold_id and family.

    `compare_at`: keep the answers and the adapter of this step for engine_report().

    `stops`: the file of save_stop(), stops.jsonl in the folder of the run by default.

    `save_answers` writes every answer with its tokens and log-probabilities to REPLAY. `replay` is such a file: the run
    trains on it and not on what the engine answers. Only the resume test can use it, see refuse_replay().

    `overrides` changes trainer arguments; only the tests and the smoke runs use it.
    """
    if replay:
        refuse_replay(replay, out, cfg)
    import torch
    from datasets import Dataset
    from transformers import PrinterCallback, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    stops = stops or out / "stops.jsonl"
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):  # TRL sets them for its engine; the next trainer in the same
        os.environ.pop(name, None)  # process would then set itself up as a distributed one
    arguments = grpo_arguments(out, cfg, **overrides)
    group, micro = arguments["num_generations"], arguments["per_device_train_batch_size"]
    per_step = arguments["gradient_accumulation_steps"] * micro // group
    if len(rows) != cfg["steps"] * per_step:
        raise ValueError(f"{len(rows)} prompts for {cfg['steps']} steps of {per_step}")
    texts = {r["prompt_id"]: r["prompt"] for r in rows}
    want = dict(zip(texts, tokenizer(list(texts.values()), add_special_tokens=False)["input_ids"], strict=True))
    if max(map(len, want.values())) > SETTINGS["max_prompt"]:
        raise ValueError("a prompt is over the limit; nothing is cut")

    class DrGRPO(GRPOTrainer):
        reference_passes, now, engine, loaded_exactly, diverged = 0, {}, None, None, False
        compared, adapter_then, adapter_at_start, own = None, None, None, None

        def _get_per_token_logps_and_entropies(self, model, *a, **k):
            self.reference_passes += scores_reference(self, model)
            return super()._get_per_token_logps_and_entropies(model, *a, **k)

        def _generate_and_score_completions(self, inputs):
            batch = super()._generate_and_score_completions(inputs)
            answers = None
            if replay:  # what the engine itself answered, scored with the trainer's present weights
                outputs, self.own = self.own, None
                answers = [one_answer(o.prompt_token_ids, o.outputs[0].token_ids, logps_of(o.outputs[0]),
                                      o.outputs[0].sampling_mask.token_ids if "sampling_mask" in batch else None)
                           for o in outputs]
                gaps = [float((alone(self, one) - one["engine"]).abs().mean()) for one in answers]
                self.now["replayed"] |= {"engine_gap": sum(gaps) / len(gaps)}
            if compare_at == self.state.global_step + 1:
                self.adapter_then = adapter_now(self.model)
                self.compared = answers or answers_of({k: v.detach().clone() for k, v in batch.items()
                                                       if torch.is_tensor(v)})
            return batch

        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            paid = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
            step = self.state.global_step + 1
            planned = [r["prompt_id"] for r in rows[(step - 1) * per_step : step * per_step] for _ in range(group)]
            if [i["prompt_id"] for i in inputs] != planned:
                raise RuntimeError(f"step {step} got other prompts than planned")
            done = answer_rows(step, inputs, completions, list(map(len, completion_ids_list)), paid.tolist(),
                               self.reward_func_names, graphs, group)
            if self.args.use_vllm:
                facts, self.engine = self.engine, None  # of this step only
                for row, fact in zip(done, facts, strict=True):
                    if fact.pop("prompt_token_ids") != want[row["id"]]:
                        raise RuntimeError(f"step {step}: the engine got other prompt tokens than planned")
                    row.update(fact)
            limit = self.args.max_completion_length
            by_hand = -sum(r["advantage"] * r["tokens"] for r in done) / len(done) / limit
            size = sum(abs(r["advantage"]) * r["tokens"] for r in done) / len(done) / limit  # without the signs
            self.now = {"prompts": planned[::group], **step_summary(done, group), "loss_by_hand": by_hand,
                        "loss_size": size}
            if replay:  # `own_answers_equal`: how far the engine repeats itself, for information
                equal = [list(o.outputs[0].token_ids) == r["tokens"]
                         for o, r in zip(self.own, saved[step], strict=True)]
                self.now["replayed"] = {"own_answers_equal": sum(equal) / len(equal)}
            with (out / "answers.jsonl").open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in done)
            return paid

    class Probe(DrGRPO):
        """Part 2 of the beta-0 test, on the first answers that carry a signal. The run ends there, before an update.

        The answers are generated with beta 0.02, because only then does the library score a reference. Its
        log-probabilities are then swapped for wrong ones, with beta 0 and with beta 0.02.
        """

        def _prepare_inputs(self, batch):
            self.beta = TEST_BETA
            try:
                return super()._prepare_inputs(batch)
            finally:
                self.beta = 0.0

        def compute_loss(self, model, inputs, *a, **k):
            if not bool(inputs["advantages"].any()):
                return super().compute_loss(model, inputs, *a, **k)

            def measure(beta, reference):
                self.beta = beta
                model.zero_grad(set_to_none=True)
                loss = super(Probe, self).compute_loss(model, {**inputs, "ref_per_token_logps": reference}, *a, **k)
                self.accelerator.backward(loss)
                grads = [p.grad.detach().float().flatten() for p in model.parameters() if p.grad is not None]
                return float(loss.detach()), torch.cat(grads)

            right = inputs["ref_per_token_logps"]
            self.found = probe_result(measure, right, 1.5 * right - 1.0) | {"reference_passes": self.reference_passes}
            self.beta = 0.0
            raise ProbeDone

    class Record(TrainerCallback):
        began, seconds, resumed = 0.0, 0.0, checkpoint

        def on_train_begin(self, a, state, control, optimizer=None, lr_scheduler=None, **k):
            if self.resumed:
                self.problems = loaded_differences(self.resumed, trainer.model, optimizer, lr_scheduler)
                trainer.diverged = not finite(trainer.model)  # for the record, if no step is left to do

        def on_step_begin(self, a, state, control, **k):
            if self.resumed:  # the random state is restored last, just before the first step
                saved = torch.load(self.resumed / "rng_state.pth", weights_only=False)
                self.problems += differences(saved, rng_now(), "rng")
                self.resumed = None
                if self.problems:
                    raise RuntimeError(f"the state after the resume differs from the checkpoint: {self.problems[:5]}")
                trainer.loaded_exactly = True
            self.began = raw_clock()

        def on_pre_optimizer_step(self, a, state, control, **k):
            # Unsloth computes the loss in float16 when it does not notice bf16. The loss then looks the same, but
            # gradients of this size are wrong: by 6 to 57% per answer in a CPU test.
            if getattr(trainer, "_autocast_dtype", torch.bfloat16) != torch.bfloat16:
                raise RuntimeError(f"the loss was computed in {trainer._autocast_dtype}, not in bf16")

        def on_step_end(self, a, state, control, **k):
            self.seconds = raw_clock() - self.began
            # Weights that are not finite stay so: the last-step model is already known, and the engine cannot sample.
            trainer.diverged = not finite(trainer.model)
            if trainer.diverged or (stop_at and state.global_step >= stop_at):
                control.should_save = control.should_training_stop = True

        def on_log(self, a, state, control, logs=None, **k):
            if "loss" not in (logs or {}):
                return
            logs = dict(logs)
            row = {"step": state.global_step, "clock": time.time(), "raw": raw_clock(), "seconds": self.seconds,
                   "loss": logs.pop("loss"),
                   "grad_norm": logs.pop("grad_norm", None), "lr": logs.pop("learning_rate"),
                   "kl": logs.pop("kl", None), "reference_passes": trainer.reference_passes,
                   "missing_gold": ontology.missing_gold_count()}
            row |= trainer.now
            if row["entropy"] is None:  # without vLLM (CPU tests) TRL measures it
                row["entropy"] = logs.get("entropy")
            row["library"] = {k: v for k, v in logs.items() if isinstance(v, int | float)}
            # Both stops come before this step is saved, so a run that goes on starts from weights from before it.
            wrong = stop_reasons(row, a.use_vllm and a.vllm_importance_sampling_correction, probe)
            found = [save_stop(stops, out, kind, state.global_step, why, row) for kind, why in wrong.items()]
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"STEP {state.global_step}/{state.max_steps}: {self.seconds:.1f} s, loss {row['loss']:.3g} "
                  f"(by hand {row['loss_by_hand']:.3g}), "
                  f"gradient norm {row['grad_norm']:.3g}, {row['tokens']:.0f} tokens per answer", flush=True)
            if found:
                raise StopAndAsk("; ".join(map(str, found)))

        def on_save(self, a, state, control, **k):
            step = state.global_step
            if step % SETTINGS["keep_every"] == 0 or step == state.max_steps:
                keep_adapter(out / f"checkpoints/checkpoint-{step}", out / f"adapters/step-{step:04d}")
                since = step - (step % SETTINGS["keep_every"] or SETTINGS["keep_every"])
                part = [r for r in read_jsonl(out / "answers.jsonl") if since < r["step"] <= step]
                (out / "paid").mkdir(exist_ok=True)
                (out / f"paid/step-{step:04d}.json").write_text(json.dumps(extremes(part), indent=1) + "\n")

    trainer = (Probe if probe else DrGRPO)(
        model=model, processing_class=tokenizer, reward_funcs=rewards, args=GRPOConfig(**arguments),
        train_dataset=Dataset.from_list(rows), callbacks=[Record()])
    trainer.remove_callback(PrinterCallback)
    if problems := beta_problems(trainer):
        raise save_stop(stops, out, "KL", step_of(checkpoint), "; ".join(problems))
    if {p.dtype for p in trainer.model.parameters() if p.requires_grad} != {torch.float32}:
        raise RuntimeError("the adapter is not in 32-bit; updates at this learning rate would be rounded away")
    if trainer.args.use_vllm:
        llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None) or getattr(trainer, "llm", None)
        if llm is None:
            raise RuntimeError("the vLLM engine of the trainer was not found, so its requests cannot be seeded")

        def now() -> int:
            return trainer.state.global_step + 1

        def keep(outputs):
            trainer.engine = engine_facts(outputs)
            if save_answers:
                with (out / REPLAY).open("a") as f:
                    f.writelines(json.dumps(saved_answer(now(), n, o)) + "\n" for n, o in enumerate(outputs))

        def swap(outputs):
            answers = saved.get(now(), [])
            same = [(n, [int(t) for t in o.prompt_token_ids]) for n, o in enumerate(outputs)]
            if [(r["index"], r["prompt"]) for r in answers] != same:
                raise RuntimeError(f"step {now()}: the saved answers are not for these prompts, or some are missing")
            trainer.own = outputs
            return [with_saved(o, r) for o, r in zip(outputs, answers, strict=True)]

        saved: dict = {}
        for r in read_jsonl(replay) if replay else []:
            saved.setdefault(r["step"], []).append(r)
        seed_requests(llm, cfg["seed"], now, keep, swap if replay else None)
    if compare_at:
        trainer.adapter_at_start = adapter_now(trainer.model)
    return trainer


def loaded_differences(checkpoint: Path, model, optimizer, scheduler) -> list[str]:
    """What differs between the files of a checkpoint and the state that the Trainer loaded from them."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    found = differences(load_file(str(checkpoint / "adapter_model.safetensors")), get_peft_model_state_dict(model),
                        "adapter")
    for name, live in (("optimizer", optimizer), ("scheduler", scheduler)):
        saved = torch.load(checkpoint / f"{name}.pt", map_location="cpu", weights_only=True)
        found += differences(saved, live.state_dict(), name)
    return found


def keep_adapter(checkpoint: Path, target: Path) -> None:
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(checkpoint / name, partial / name)
    if target.exists():  # an earlier try of a step that is done again
        shutil.rmtree(target)
    partial.rename(target)


# --- the beta-0 test and the resume test ------------------------------------------------------------------------------


def probe_result(measure, right, wrong) -> dict:
    """`measure(beta, reference)` gives the loss and the gradient of one fixed batch.

    Two equal calls show how much the GPU itself varies: on this one the gradients of equal calls differ a little.
    """
    def change(x, y):
        return abs(x[0] - y[0]) / max(abs(y[0]), 1e-12), float((x[1] - y[1]).norm() / y[1].norm().clamp(min=1e-12))

    first = measure(0.0, right)
    repeat = [max(x) for x in zip(*(change(measure(0.0, right), first) for _ in range(4)), strict=True)]
    swapped = [change(measure(0.0, reference), first) for reference in (wrong, None, wrong)]
    first = measure(TEST_BETA, right)
    seen = change(measure(TEST_BETA, wrong), first)
    out = {"repeat_loss": repeat[0], "repeat_gradient": repeat[1], "beta0_loss": max(x for x, _ in swapped),
           "beta0_gradient": max(x for _, x in swapped), "test_beta_loss": seen[0], "test_beta_gradient": seen[1]}
    same = out["beta0_loss"] <= max(1e-6, 3 * repeat[0]) and out["beta0_gradient"] <= max(1e-6, 3 * repeat[1])
    able_to_fail = seen[0] > max(1e-4, 10 * out["beta0_loss"]) and seen[1] > max(1e-4, 10 * out["beta0_gradient"])
    return out | {"same_with_beta_0": same, "changes_with_test_beta": able_to_fail}


def adapter_distance(a: Path, b: Path) -> float:
    from safetensors.torch import load_file

    x, y = (load_file(str(p / "adapter_model.safetensors")) for p in (a, b))
    return sum(float((x[k].double() - y[k].double()).pow(2).sum()) for k in x) ** 0.5


MAX_DRIFT, MIN_LIMIT = 0.5, 0.1  # shares of the distance trained
SAVED_USED = "trained on the saved answers in every step"
LIVE_GAP = ("the engine's own answers after the resume: log-probabilities at most "
            f"{SETTINGS['max_logp_gap']} from the trainer's in every step")


def resume_report(start: Path, straight: Path, repeat: Path, resumed: Path, at: int, last: int) -> dict:
    """The exact-resume test (D16). `straight` ran to step `last`; `resumed` continued its checkpoint of step `at`.

    `start` is the adapter that the runs began with. `repeat` is a second fresh run of the first `at` steps: it shows
    how far two equal runs drift apart, because gradients on this GPU are not repeatable to the last bit. Both train on
    the saved answers of `straight` (D107), because the engine does not repeat its own. The engine's own answers after
    the resume have to stay as close to the trainer as in every other step.
    Exact: prompts, learning rates, everything loaded from the checkpoint, random state and scheduler at the end.
    First step after the resume: the same answers (5 points of tolerance) and, if all are the same, the same loss.
    Weights at the end: the gap, as a share of the distance trained since the checkpoint, is at most 3 times that of
    the two equal runs or 10%, whichever is more, and never above 50%. In M6 two equal runs were 6% apart, a resumed one
    6 to 7%, one on other data 106%. The weights of the checkpoint itself are at 100%, so a run that did not train after
    the resume cannot pass. If the two equal runs are more than 50% apart, the test cannot tell anything: `ask` is true.
    """
    import torch

    metrics = {p: {r["step"]: r for r in read_jsonl(p / "metrics.jsonl")} for p in (straight, repeat, resumed)}
    answers = {p: {(r["step"], r["index"]): r for r in read_jsonl(p / "answers.jsonl")} for p in metrics}

    def equal_answers(other, step):
        mine = {i: r["completion"] for (s, i), r in answers[straight].items() if s == step}
        return sum(answers[other].get((step, i), {}).get("completion") == text for i, text in mine.items()) / len(mine)

    def loss_gap(other, step):
        return abs(metrics[straight][step]["loss"] - metrics[other][step]["loss"])

    end = [torch.load(p / f"checkpoints/checkpoint-{last}/{name}", weights_only=False)
           for name in ("rng_state.pth", "scheduler.pt") for p in (straight, resumed)]
    after, before = range(at + 1, last + 1), range(1, at + 1)
    first, half, full = equal_answers(resumed, at + 1), f"checkpoints/checkpoint-{at}", f"checkpoints/checkpoint-{last}"
    noise = adapter_distance(straight / half, repeat / half) / adapter_distance(straight / half, start)
    gap = adapter_distance(straight / full, resumed / full) / adapter_distance(straight / full, straight / half)
    limit = min(max(MIN_LIMIT, 3 * noise), MAX_DRIFT)
    checks = {
        "same prompts": all(metrics[straight][s]["prompts"] == metrics[resumed][s]["prompts"] for s in after),
        "same learning rate": all(metrics[straight][s]["lr"] == metrics[resumed][s]["lr"] for s in after),
        "loaded state equals the checkpoint": read_jsonl(resumed / "runs.jsonl")[-1].get("loaded_exactly") is True,
        SAVED_USED: all(equal_answers(p, s) == 1 and metrics[p][s].get("replayed")
                        for p, steps in ((repeat, before), (resumed, after)) for s in steps),
        LIVE_GAP: all(((metrics[resumed][s].get("replayed") or {}).get("engine_gap", 1)) <= SETTINGS["max_logp_gap"]
                      for s in after),
        "same random state at the end": not differences(end[0], end[1], "rng"),
        "same scheduler at the end": not differences(end[2], end[3], "scheduler"),
        "same answers in the first step after the resume": first >= equal_answers(repeat, 1) - 0.05,
        "same loss in that step": first < 1 or loss_gap(resumed, at + 1) <= 1e-6 + 3 * loss_gap(repeat, 1),
        "weights at the end": gap <= limit,
        "clearly closer to the uninterrupted run than the weights of the checkpoint": gap <= MAX_DRIFT,
        "two equal runs do not drift too far apart": noise <= MAX_DRIFT,
    }
    return {"passed": all(checks.values()), "ask": not noise <= MAX_DRIFT, "checks": checks,
            "weights_gap": gap, "weights_gap_of_equal_runs": noise, "weights_limit": limit,
            "engine_gap": {name: {s: (metrics[p][s].get("replayed") or {}).get("engine_gap") for s in steps}
                           for name, p, steps in (("equal runs", repeat, before), ("resumed", resumed, after))},
            "own_answers_equal": {name: {s: (metrics[p][s].get("replayed") or {}).get("own_answers_equal")
                                         for s in steps}
                                  for name, p, steps in (("equal runs", repeat, before), ("resumed", resumed, after))},
            "equal_answers": {"resumed": {s: equal_answers(resumed, s) for s in after},
                              "equal runs": {s: equal_answers(repeat, s) for s in before}},
            "loss_gap": {"resumed": {s: loss_gap(resumed, s) for s in after},
                         "equal runs": {s: loss_gap(repeat, s) for s in before}}}


def mean_step_seconds(metrics: list[dict], skip: int) -> float:
    """Time per step of one process, saving and logging included; the first `skip` steps are the warm-up."""
    clock = {r["step"]: r["raw"] for r in metrics}
    return (clock[max(clock)] - clock[skip]) / (max(clock) - skip)
