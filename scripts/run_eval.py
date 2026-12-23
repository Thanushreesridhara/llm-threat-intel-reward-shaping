"""Generate and score a system on the benchmarks with vLLM.

One generation at a 4,096 cap gives both views: the 1,024 view is the first 1,024 tokens of the same output.
Outputs hold benchmark text, so they stay under outputs/ (not committed). Work is saved in chunks of
prompts: rerunning the same command skips finished chunks, and a changed configuration is refused.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if shutil.which("cc") is None:
    os.environ.setdefault("CC", str(ROOT / "scripts/zig-cc"))
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from huggingface_hub import snapshot_download  # noqa: E402

from ctirl.eval import exemplars  # noqa: E402
from ctirl.eval.score_task import score  # noqa: E402
from ctirl.eval.tasks import CTIBENCH_TASKS, load  # noqa: E402
from ctirl.utils.pins import FSEC_ID, FSEC_REVISION, MODEL_ID, MODEL_REVISION  # noqa: E402

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
CAP, SHORT_CAP = 4096, 1024
CHUNK = 200
MAX_MODEL_LEN = 8192


def write_atomically(path: Path, rows: list[dict]) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text("".join(json.dumps(r) + "\n" for r in rows))
    partial.replace(path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", required=True, choices=["b1", "b2", "fsec"],
                   help="fsec = Foundation-Sec-8B-Reasoning, zero-shot, a domain-specialist reference (D46)")
    p.add_argument("--fsec-quant", choices=["fp8", "bnb4"], default="fp8",
                   help="precision for fsec only: fp8 = vLLM dynamic 8-bit floating point, bnb4 = 4-bit NF4")
    p.add_argument("--tasks", nargs="+", default=[*CTIBENCH_TASKS, "mmlu"])
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--greedy", action="store_true", help="add the one greedy pass")
    p.add_argument("--limit", type=int, default=None, help="pilot: a fixed random subset of each task")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=CHUNK, help="prompts per saved chunk")
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--cap", type=int, default=CAP, help="generation cap; the 1,024 and 4,096 views are cut from it")
    p.add_argument("--projection-limit-hours", type=float, default=None,
                   help="after the first new chunk, stop (exit 3) if the projected GPU time for the task exceeds this")
    p.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN, help="CyberSOCEval needs 40960")
    p.add_argument("--prompt-tokens-max", type=int, default=None,
                   help="keep only prompts of at most this many tokens (chat template included); for fitting a window")
    p.add_argument("--prompt-tokens-min", type=int, default=None,
                   help="keep only prompts of more than this many tokens (the complement of --prompt-tokens-max)")
    p.add_argument("--attention-backend", default=None, help="vLLM attention backend, for example TRITON_ATTN (D59)")
    p.add_argument("--kv-cache-dtype", default=None, help="vLLM KV cache dtype, for example fp8 (D59); default bf16")
    args = p.parse_args()

    if subprocess.run([sys.executable, str(ROOT / "scripts/verify_frozen.py")]).returncode:
        return 2
    from vllm import LLM, SamplingParams

    fsec = args.system == "fsec"
    model_id, revision = (FSEC_ID, FSEC_REVISION) if fsec else (MODEL_ID, MODEL_REVISION)
    quantization = {"fp8": "fp8", "bnb4": "bitsandbytes"}[args.fsec_quant] if fsec else "bitsandbytes"
    path = snapshot_download(model_id, revision=revision, local_files_only=True)
    llm = LLM(model=path, quantization=quantization, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem_util, seed=42,
              **({"kv_cache_dtype": args.kv_cache_dtype} if args.kv_cache_dtype else {}),
              **({"attention_backend": args.attention_backend} if args.attention_backend else {}))
    tok = llm.get_tokenizer()

    precision = ("8-bit fp8 (vLLM dynamic)" if args.fsec_quant == "fp8" else "4-bit bnb") if fsec else "4-bit bnb"
    config = {"system": args.system, "model": f"{model_id}@{revision}", "quantization": precision,
              "thinking": True, "sampling": SAMPLING, "samples": args.samples, "greedy": args.greedy,
              "cap": args.cap, "limit": args.limit, "chunk": args.chunk}
    shots = exemplars.load() if args.system == "b2" else []
    if shots:  # added only for B2, so B1's configuration and hash are unchanged
        config["exemplars_sha256"] = exemplars.sha256()
    if args.max_model_len != MAX_MODEL_LEN:  # added only then, so earlier runs still resume
        config["max_model_len"] = args.max_model_len
    for key in ("prompt_tokens_max", "prompt_tokens_min", "kv_cache_dtype", "attention_backend"):
        if getattr(args, key) is not None:  # added only when set, so hashes of earlier runs are unchanged
            config[key] = getattr(args, key)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    previous = args.out / "config.json"
    if previous.exists() and json.loads(previous.read_text())["config_hash"] != config_hash:
        print(f"ABORT: {args.out} holds results from a different configuration")
        return 2
    chunks = args.out / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(config | {"config_hash": config_hash}, indent=2) + "\n")

    projected = False
    for task in args.tasks:
        items = load(task)
        if args.prompt_tokens_max is not None or args.prompt_tokens_min is not None:
            lengths = [len(tok.encode(tok.apply_chat_template([*shots, {"role": "user", "content": i["prompt"]}],
                                                              tokenize=False, add_generation_prompt=True,
                                                              enable_thinking=True))) for i in items]
            top, bottom = args.prompt_tokens_max or 10**9, args.prompt_tokens_min or 0
            items = [i for i, n in zip(items, lengths, strict=True) if bottom < n <= top]
            print(f"PROMPT FILTER {task}: kept {len(items)} prompts", flush=True)
        if args.limit:
            items = random.Random(42).sample(items, min(args.limit, len(items)))
        prompts = [tok.apply_chat_template([*shots, {"role": "user", "content": i["prompt"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for i in items]
        passes = [("sampled", SamplingParams(**SAMPLING, n=args.samples, max_tokens=args.cap, seed=42))]
        if args.greedy:
            passes.append(("greedy", SamplingParams(temperature=0.0, max_tokens=args.cap)))
        rows = []
        for mode, params in passes:
            for start in range(0, len(items), args.chunk):
                path_chunk = chunks / f"{task}-{mode}-{start:05d}.jsonl"
                if path_chunk.exists():
                    rows += [json.loads(line) for line in path_chunk.read_text().splitlines()]
                    continue
                batch, began = items[start : start + args.chunk], time.time()
                outputs = llm.generate(prompts[start : start + args.chunk], params)
                seconds = time.time() - began
                done = []
                for item, output in zip(batch, outputs, strict=True):
                    for index, sample in enumerate(output.outputs):
                        ids = list(sample.token_ids)
                        short = tok.decode(ids[:SHORT_CAP], skip_special_tokens=True)
                        mid = sample.text if args.cap == CAP else tok.decode(ids[:CAP], skip_special_tokens=True)
                        done.append({"id": item["id"], "task": task, "mode": mode, "sample": index, "tokens": len(ids),
                                     "config_hash": config_hash, "score_1024": score(item, short),
                                     "score_4096": score(item, mid), "completion": sample.text,
                                     "seconds": seconds / (len(batch) * len(output.outputs))}
                                    | ({"score_cap": score(item, sample.text)} if args.cap != CAP else {}))
                write_atomically(path_chunk, done)
                rows += done
                print(f"CHUNK {task} {mode} {start + len(batch)}/{len(items)} {seconds:.0f}s", flush=True)
                if args.projection_limit_hours and not projected:
                    projected = True
                    hours = seconds / len(batch) * len(items) * len(passes) / 3600
                    print(f"PROJECTION {task}: {seconds / len(batch):.1f} s per prompt, about {hours:.1f} GPU h for "
                          f"{len(items)} prompts x {len(passes)} pass(es); "
                          f"limit {args.projection_limit_hours} h", flush=True)
                    if hours > args.projection_limit_hours:
                        print("STOP: projection over the limit; saved chunks are kept", flush=True)
                        return 3
        write_atomically(args.out / f"{task}.jsonl", rows)
        seconds = sum(r["seconds"] for r in rows)
        sampled = [r for r in rows if r["mode"] == "sampled"]
        tokens = [r["tokens"] for r in rows]
        summary = {"task": task, "prompts": len(items), "seconds": round(seconds, 1),
                   "output_tok_per_s": round(sum(tokens) / seconds, 1),
                   "mean_tokens": round(statistics.mean(tokens)), "median_tokens": statistics.median(tokens),
                   "think_closed": round(sum("</think>" in r["completion"] for r in rows) / len(rows), 3),
                   "over_1024": round(sum(t > SHORT_CAP for t in tokens) / len(tokens), 3),
                   "at_cap": round(sum(t >= args.cap for t in tokens) / len(tokens), 3),
                   "score_1024": round(statistics.mean(r["score_1024"] for r in sampled), 3),
                   "score_4096": round(statistics.mean(r["score_4096"] for r in sampled), 3)}
        if args.cap != CAP:
            summary |= {"cap": args.cap, "score_cap": round(statistics.mean(r["score_cap"] for r in sampled), 3)}
        print("TASK " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
