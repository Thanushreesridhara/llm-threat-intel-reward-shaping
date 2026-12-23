"""M5 teacher-trace pilot on OpenRouter (D67). Default is a dry run: no network, no key read.

  m5_pilot.py                 dry run: build the 40 prompts, count tokens, print the worst-case cost
  m5_pilot.py --go            send the pilot (needs OPENROUTER_API_KEY in the environment; never printed or logged)
  m5_pilot.py --score         score saved answers and print yield, cost per kept trace and the full-run projection

Only SFT-pool prompts are sent (20 NVD + 20 ATT&CK, seed 42), with the blind teacher instruction; no gold label and
nothing from the holdout, temporal, validation or GRPO partitions leaves the machine. The run stops by itself if the
billed cost passes the pilot checkpoint (USD 3); only the owner may raise it. Outputs go to outputs/m5_pilot (local).
"""

# ruff: noqa: E501
import argparse
import hashlib
import json
import os
import random
import statistics as st
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ctirl.data.prompts import TEACHER_SYSTEM, student_prompt  # noqa: E402

OUT = ROOT / "outputs/m5_pilot"
URL = "https://openrouter.ai/api/v1/chat/completions"
CHECKPOINT_USD = 3.0
MAX_TOKENS = 1024
PROMPTS_PER_KIND, SAMPLES, SEED = 20, 2, 42
# Model, one named provider endpoint (all three are zero-data-retention fp8 endpoints on DeepInfra, per OpenRouter's
# public lists read on 2026-12-23), and that endpoint's listed price in USD per token (input, output).
MODELS = {
    "deepseek/deepseek-v4.1-flash-1214": ("deepinfra/fp8", 0.000000098, 0.000000294),
    "qwen/qwen3.8-27b": ("deepinfra/fp8", 0.00000015, 0.000001875),
    "deepseek/deepseek-v4-pro-0813": ("deepinfra/fp8", 0.0000013, 0.0000026),
}
TEMPERATURE, TOP_P = 0.7, 0.95


def slug(model: str) -> str:
    return model.replace("/", "__")


def pilot_prompts() -> list[dict]:
    """40 SFT-pool prompts with their gold labels (kept locally, never sent)."""
    from m4_dedup import load_nvd
    from m4_pools import procedures

    sft = json.loads((ROOT / "data/m4/pools/sft.json").read_text())
    nvd_text = {i: t for i, t, _ in load_nvd()}
    proc_text = {p["id"]: p["text"] for p in procedures()}
    rng = random.Random(SEED)
    rows = []
    for kind, family, texts in (("nvd", "cwe", nvd_text), ("attack", "attack", proc_text)):
        for item in sorted(rng.sample(sft[kind], PROMPTS_PER_KIND), key=lambda i: i["id"]):
            text = texts[item["id"]]
            if hashlib.sha256(text.encode()).hexdigest() != item["text_sha256"]:
                raise SystemExit(f"text hash differs from the frozen manifest for {item['id']}")
            rows.append({"id": item["id"], "family": family, "gold": item["label"], "text": text})
    return rows


def messages(row: dict) -> list[dict]:
    return [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": student_prompt(row["family"], row["text"])}]


def tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from ctirl.utils.pins import MODEL_ID, MODEL_REVISION

    return AutoTokenizer.from_pretrained(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))


def dry_run() -> None:
    rows = pilot_prompts()
    tok = tokenizer()
    n_in = [sum(len(tok.encode(m["content"])) for m in messages(r)) for r in rows]
    print(f"{len(rows)} prompts ({sum(r['family'] == 'cwe' for r in rows)} NVD, {sum(r['family'] == 'attack' for r in rows)} ATT&CK); "
          f"input tokens per call: mean {st.mean(n_in):.0f}, max {max(n_in)} (Qwen tokenizer; the providers' counts differ a little)")
    total = 0.0
    for model, (endpoint, p_in, p_out) in MODELS.items():
        calls = len(rows) * SAMPLES
        worst = calls * (st.mean(n_in) * p_in + MAX_TOKENS * p_out)
        typical = calls * (st.mean(n_in) * p_in + 400 * p_out)
        total += worst
        print(f"  {model} via {endpoint}: {calls} calls; worst case ${worst:.3f} (every call uses all {MAX_TOKENS} tokens), typical ${typical:.3f}")
    print(f"worst case for the whole pilot ${total:.3f}; checkpoint ${CHECKPOINT_USD:.2f}. Nothing was sent.")


def request_body(model: str, row: dict, sample: int) -> dict:
    endpoint = MODELS[model][0]
    return {
        "model": model,
        "messages": messages(row),
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": SEED + 2 * sum(map(ord, row["id"])) % 100000 + sample,
        "reasoning": {"effort": "none"},
        "provider": {
            "only": [endpoint],
            "allow_fallbacks": False,
            "require_parameters": True,
            "data_collection": "deny",
            "zdr": True,
            "enforce_distillable_text": True,
        },
    }


def call(body: dict, key: str) -> dict:
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # the body of an error response holds no secret
        return {"error": {"status": e.code, "body": e.read().decode()[:500]}}


def go() -> int:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY is not set in the environment; nothing sent")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pilot_prompts()
    (OUT / "prompts.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "text"} for r in rows], indent=1))
    spent = 0.0
    for model in MODELS:
        path = OUT / f"{slug(model)}.jsonl"
        done = {(d["id"], d["sample"]) for d in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
        spent += sum(json.loads(line).get("cost", 0.0) for line in path.read_text().splitlines()) if path.exists() else 0.0
        for row in rows:
            for sample in range(SAMPLES):
                if (row["id"], sample) in done:
                    continue
                if spent >= CHECKPOINT_USD:
                    print(f"STOP: billed ${spent:.3f} reached the pilot checkpoint ${CHECKPOINT_USD:.2f}; waiting for the owner")
                    return 2
                began = time.time()
                resp = call(request_body(model, row, sample), key)
                if "error" in resp or "choices" not in resp:
                    print(f"STOP: {model} returned an error ({str(resp)[:300]}); not retrying blindly")
                    return 3
                u = resp.get("usage", {})
                rec = {
                    "id": row["id"], "sample": sample, "model_returned": resp.get("model"), "provider": resp.get("provider"),
                    "finish": resp["choices"][0].get("finish_reason"), "content": resp["choices"][0]["message"].get("content") or "",
                    "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                    "cost": u.get("cost", 0.0) or 0.0, "seconds": round(time.time() - began, 1),
                }
                spent += rec["cost"]
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        print(f"{model} done; billed so far ${spent:.4f}", flush=True)
    print(f"pilot finished; billed ${spent:.4f}")
    return 0


def score() -> int:
    from m4_counts import ATTACK, CWE_ZIP, RAW

    from ctirl.rewards import format as fmt
    from ctirl.rewards.cwe import load_cwe_graph
    from ctirl.rewards.graph import load_attack_graph
    from ctirl.rewards.parsing import primary_id

    gold = {r["id"]: r for r in json.loads((OUT / "prompts.json").read_text())}
    attack_ids = {n for n, d in load_attack_graph(RAW / ATTACK["17.1"]).nodes(data=True) if not (d["revoked"] or d["x_mitre_deprecated"])}
    cwe_ids = set(load_cwe_graph(CWE_ZIP).nodes)
    tok = tokenizer()
    total_spent = 0.0
    for model, (_, _, _) in MODELS.items():
        path = OUT / f"{slug(model)}.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(line) for line in path.read_text().splitlines()]
        n = len(recs)
        ok_format = exact = kept = valid_id = under = 0
        per_prompt = {}
        for r in recs:
            g = gold[r["id"]]
            fam = g["family"]
            pred = primary_id(r["content"], fam)
            if pred and fam == "cwe":
                pred = "CWE-" + str(int(pred.split("-")[1]))
            f_ok = fmt.reward_format(r["content"]) == fmt.VALID
            v_ok = pred is not None and pred in (cwe_ids if fam == "cwe" else attack_ids)
            e_ok = pred == g["gold"]
            short = len(tok.encode(r["content"])) <= 800
            ok_format += f_ok
            valid_id += v_ok
            exact += e_ok
            under += short
            good = f_ok and v_ok and e_ok and short
            kept += good
            per_prompt.setdefault(r["id"], []).append(good)
        cost = sum(r["cost"] for r in recs)
        total_spent += cost
        rate = kept / n
        print(f"\n## {model} ({n} calls, provider {recs[0]['provider']}, model returned {recs[0]['model_returned']})")
        print(f"format-valid {ok_format / n:.1%}; valid ID {valid_id / n:.1%}; exact match {exact / n:.1%}; think+answer within 800 tokens {under / n:.1%}; kept (all four) {kept / n:.1%}")
        print(f"billed tokens per call: input {st.mean(r['prompt_tokens'] for r in recs):.0f}, output {st.mean(r['completion_tokens'] for r in recs):.0f} (of which reasoning {st.mean(r['reasoning_tokens'] for r in recs):.0f}); cost per call ${cost / n:.5f}; total ${cost:.4f}")
        print(f"cost per kept trace ${cost / max(kept, 1):.5f} ({kept} kept)")
        both = sum(len(v) == 2 and all(v) for v in per_prompt.values())
        print(f"prompts with both samples kept {both} of {len(per_prompt)} (independence would give about {len(per_prompt) * rate ** 2:.1f})")
        print("full-run projection, 2,000 SFT prompts, at most 2 kept per prompt (assumes the pilot rate holds and tries are independent):")
        for k in (2, 3, 4, 6, 8):
            exp = sum(min(2, j) * __import__("math").comb(k, j) * rate**j * (1 - rate) ** (k - j) for j in range(k + 1))
            print(f"  k={k}: {2000 * k} calls, about {2000 * exp:.0f} kept traces, cost about ${2000 * k * cost / n:.2f}")
    print(f"\ntotal billed in the pilot ${total_spent:.4f}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--go", action="store_true")
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    if a.go:
        return go()
    if a.score:
        return score()
    dry_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
