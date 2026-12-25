"""Model A, supervised fine-tuning (M6): settings, encoding, data checks, trainer. scripts/m6_sft.py loads the model.

The prompt is exactly the evaluation prompt (scripts/run_eval.py): one user message, thinking mode on, and the string
ends at `<|im_start|>assistant\\n`, so the model writes `<think>` itself. The response is the trace plus `<|im_end|>`,
the token that ends a generation. Only response tokens carry a label. Nothing is ever truncated: an example over the
limit is an error.
"""

import hashlib
import json
import time
from pathlib import Path

from ctirl.data.prompts import student_prompt
from ctirl.utils.pins import MODEL_ID, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[3]
END = "<|im_end|>"
IGNORE = -100
SETTINGS = {
    "model": f"{MODEL_ID}@{MODEL_REVISION}",
    "quantization": "4-bit nf4, double quant, bf16 compute",
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "gradient_checkpointing": "unsloth",
    "optim": "paged_adamw_8bit", "learning_rate": 2e-4, "warmup_ratio": 0.05, "lr_scheduler_type": "cosine",
    "epochs": 2, "micro_batch": 1, "grad_accumulation": 16,
    "max_seq_length": 2688,  # the plan says 2,048; 4 of 2,702 rows are longer (D86)
    "max_completion": 1024,  # the training limit of the GRPO stage
    # Unsloth picks these from the batch length and the free GPU memory, so the two runs could differ. Fixed here.
    "env": {"UNSLOTH_LORA_BASE_INT8_FROM_4BIT": "0", "UNSLOTH_GC_KEEP_MAX_GB": "4"},
    "weight_decay": 0.0, "max_grad_norm": 1.0,  # not in the plan: library defaults, written down
}
DATA = {
    "v24": ("outputs/m5_v2/sft_traces_v24.jsonl", "data/manifests/m5_sft_traces_v24.json"),
    "quote": ("outputs/m6/sft_quote_v24.jsonl", "data/manifests/m6_sft_quote_v24.json"),
}


def verified_rows(name: str, root: Path = ROOT) -> tuple[list[dict], str]:
    """The rows of a frozen set and its hash. Refuses a file that differs from its manifest."""
    path, manifest = (root / p for p in DATA[name])
    body = path.read_bytes()
    digest, want = hashlib.sha256(body).hexdigest(), json.loads(manifest.read_text())["sha256"]
    if digest != want:
        raise SystemExit(f"ABORT: {path.name} has hash {digest[:12]}, manifest {want[:12]}; nothing is trained")
    return [json.loads(line) for line in body.decode().splitlines()], digest


def prompt_text(tok, family: str, text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": student_prompt(family, text)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)


def encode(tok, family: str, text: str, trace: str) -> dict:
    prompt = tok.encode(prompt_text(tok, family, text), add_special_tokens=False)
    response = tok.encode(trace, add_special_tokens=False) + [tok.convert_tokens_to_ids(END)]
    if len(prompt) + len(response) > SETTINGS["max_seq_length"] or len(response) > SETTINGS["max_completion"]:
        raise ValueError(f"example of {len(prompt)} + {len(response)} tokens is over the limit; it is not truncated")
    return {"input_ids": prompt + response, "labels": [IGNORE] * len(prompt) + response}


def encode_all(tok, rows: list[dict], items: dict) -> list[dict]:
    """Same position, same row: with one seed, both data sets are visited in the same order."""
    return [encode(tok, items[r["id"]]["family"], items[r["id"]]["text"], r["trace"]) | {"index": i}
            for i, r in enumerate(rows)]


def collate(batch: list[dict]) -> dict:
    import torch

    if len(batch) != 1:
        raise ValueError("the micro-batch is 1; no padding is defined")
    ids = torch.tensor([batch[0]["input_ids"]])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": torch.tensor([batch[0]["labels"]]),
            "index": batch[0]["index"]}


def run_config(data: str, digest: str, seed: int, max_steps: int, subset: str = "all") -> dict:
    import importlib.metadata as md

    names = ("torch", "transformers", "unsloth", "peft", "bitsandbytes", "accelerate")
    same = {"settings": SETTINGS, "seed": seed, "max_steps": max_steps, "subset": subset,
            "versions": {n: md.version(n) for n in names}}
    sha = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:12]  # noqa: E731
    cfg = same | {"data": data, "data_sha256": digest, "settings_hash": sha(same)}  # equal for both runs
    return cfg | {"config_hash": sha(cfg)}


def open_run(out: Path, cfg: dict, resume: bool) -> Path | None:
    """Write or check config.json. Returns the checkpoint to resume from."""
    old = out / "config.json"
    if resume:
        if not old.exists() or json.loads(old.read_text())["config_hash"] != cfg["config_hash"]:
            raise SystemExit(f"ABORT: {out} has no run with this configuration; not resumed")
        checkpoint = last_checkpoint(out)
        if checkpoint is None:
            raise SystemExit(f"ABORT: no complete checkpoint in {out}")
        return checkpoint
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"ABORT: {out} is not empty; use --resume or another folder")
    out.mkdir(parents=True, exist_ok=True)
    old.write_text(json.dumps(cfg, indent=1) + "\n")
    return None


def last_checkpoint(out: Path) -> Path | None:
    """The newest checkpoint that has every file; a stop during saving can leave a partial one behind."""
    need = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")
    good = [p for p in (out / "checkpoints").glob("checkpoint-*") if all((p / n).exists() for n in need)]
    return max(good, key=lambda p: int(p.name.split("-")[1]), default=None)


def make_trainer(model, examples: list[dict], out: Path, cfg: dict, stop_at: int | None = None,
                 save_steps: int = 25, **overrides):
    """A plain transformers Trainer. `overrides` is for the CPU test with a tiny model."""
    from transformers import Trainer, TrainerCallback, TrainingArguments

    s, log = SETTINGS, out / "metrics.jsonl"

    class Record(TrainerCallback):
        began, seen, tokens = 0.0, [], 0

        def on_step_begin(self, a, state, control, **k):
            self.began, self.seen, self.tokens = time.time(), [], 0

        def on_step_end(self, a, state, control, **k):
            self.seconds = time.time() - self.began
            if stop_at and state.global_step >= stop_at:
                control.should_save = control.should_training_stop = True

        def on_log(self, a, state, control, logs=None, **k):
            if "loss" in (logs or {}):
                row = {"step": state.global_step, "loss": logs["loss"], "lr": logs["learning_rate"],
                       "grad_norm": logs.get("grad_norm"), "seconds": self.seconds, "rows": self.seen,
                       "response_tokens": self.tokens}
                with log.open("a") as f:
                    f.write(json.dumps(row) + "\n")

    record = Record()

    class SFT(Trainer):
        def compute_loss(self, model, inputs, *a, **k):
            record.seen = [*record.seen, inputs.pop("index")]
            record.tokens += int((inputs["labels"] != IGNORE).sum())
            return super().compute_loss(model, inputs, *a, **k)

    args = dict(
        output_dir=str(out / "checkpoints"), num_train_epochs=s["epochs"], max_steps=cfg["max_steps"],
        per_device_train_batch_size=s["micro_batch"], gradient_accumulation_steps=s["grad_accumulation"],
        learning_rate=s["learning_rate"], warmup_steps=s["warmup_ratio"], lr_scheduler_type=s["lr_scheduler_type"],
        optim=s["optim"], weight_decay=s["weight_decay"], max_grad_norm=s["max_grad_norm"], bf16=True,
        logging_steps=1, logging_nan_inf_filter=False, save_steps=save_steps, save_total_limit=2, report_to="none",
        seed=cfg["seed"], data_seed=cfg["seed"], remove_unused_columns=False, disable_tqdm=True,
    ) | overrides
    return SFT(model=model, args=TrainingArguments(**args), train_dataset=examples, data_collator=collate,
               callbacks=[record])
