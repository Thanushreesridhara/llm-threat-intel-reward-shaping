"""M5 teacher-trace pilot on OpenRouter, four arms (D68). Default is a dry run: no network, the key is not read.

  m5_pilot.py                    dry run: build the 200 stratified prompts, count tokens, print the worst-case cost
  m5_pilot.py --go [--arms BADC] send the pilot (needs OPENROUTER_API_KEY in the environment; never printed or logged)
  m5_pilot.py --score            score saved answers, print the per-arm tables and the cascade estimate
  m5_pilot.py --read ARM         print 20 random traces of one arm for the hand read

Only SFT-pool prompts are sent (100 NVD across CWE branches, 100 ATT&CK across tactics, seed 42), with the blind teacher
instruction; no gold label and nothing from the holdout, temporal, validation or GRPO partitions leaves the machine.
The run stops by itself when the billed cost reaches the pilot checkpoint (USD 10); only the owner may raise it.
Outputs go to outputs/m5_pilot (local).
"""

# ruff: noqa: E501
import argparse
import collections
import hashlib
import json
import os
import random
import re
import statistics as st
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ctirl.data.prompts import TEACHER_SYSTEM_NATIVE, TEACHER_SYSTEM_NONTHINK, student_prompt  # noqa: E402

OUT = ROOT / "outputs/m5_pilot"
URL = "https://openrouter.ai/api/v1/chat/completions"
CHECKPOINT_USD = 10.0
MAX_TOKENS, TEMPERATURE, TOP_P, SEED, SAMPLES = 2048, 0.7, 0.95, 42, 2
THINK_LIMIT = 800
# arm: model, provider endpoint (one named provider, DeepInfra, all ZDR-listed), mode, reasoning effort, USD per token in/out
ARMS = {
    "A": dict(model="deepseek/deepseek-v4.1-flash-1214", tag="deepinfra/fp8", mode="native", effort="low", price=(0.098e-6, 0.294e-6)),
    "B": dict(model="deepseek/deepseek-v4.1-flash-1214", tag="deepinfra/fp8", mode="nonthink", effort="none", price=(0.098e-6, 0.294e-6)),
    "C": dict(model="moonshotai/kimi-k3.1-pro", tag="deepinfra/bf16", mode="native", effort="low", price=(1.9e-6, 9.5e-6)),
    "D": dict(model="deepseek/deepseek-v4-pro-0813", tag="deepinfra/fp8", mode="native", effort="low", price=(1.3e-6, 2.6e-6)),
    # fallback candidate for the full run (D70): V4 Pro with arm B's exact prompt and settings; not part of the pilot RUN_ORDER
    "F": dict(model="deepseek/deepseek-v4-pro-0813", tag="deepinfra/fp8", mode="nonthink", effort="none", price=(1.3e-6, 2.6e-6)),
}
RUN_ORDER = "BADC"  # cheapest first
NVD_QUOTA = {"CWE-664": 22, "CWE-707": 16, "CWE-284": 14, "CWE-693": 12, "CWE-710": 10, "CWE-703": 9, "CWE-691": 9, "CWE-682": 8}
TACTICS = ["reconnaissance", "resource-development", "initial-access", "execution", "persistence", "privilege-escalation", "defense-evasion",
           "credential-access", "discovery", "lateral-movement", "collection", "command-and-control", "exfiltration", "impact"]
RARE_TACTICS = {"reconnaissance", "impact", "lateral-movement"}
RARE_CWE_MAX_SFT = 5  # a CWE label with at most this many items in the SFT pool counts as rare


def select() -> list[dict]:
    """100 NVD items across CWE branches and 100 ATT&CK items across tactics (rare ones included), from the frozen SFT pool."""
    from m4_dedup import load_nvd
    from m4_pools import procedures

    sft = json.loads((ROOT / "data/m4/pools/sft.json").read_text())
    nvd_text = {i: t for i, t, _ in load_nvd()}
    proc_text = {p["id"]: p["text"] for p in procedures()}
    rng = random.Random(SEED)
    cwe_count = collections.Counter(i["label"] for i in sft["nvd"])
    chosen, used, per_label = [], set(), collections.Counter()

    def take(items, n, key, per_label_cap=2):
        pool = [i for i in sorted(items, key=lambda i: i["id"]) if i["id"] not in used]
        rng.shuffle(pool)
        got = 0
        for i in pool:
            if got == n:
                break
            if per_label[i["label"]] >= per_label_cap:
                continue
            used.add(i["id"])
            per_label[i["label"]] += 1
            chosen.append((key, i))
            got += 1

    for branch in sorted(NVD_QUOTA, key=lambda b: sum(b in i["roots"] for i in sft["nvd"])):
        take([i for i in sft["nvd"] if branch in i["roots"]], NVD_QUOTA[branch], ("nvd", branch))
    short = 100 - len(chosen)  # a branch with too few distinct labels leaves a shortfall; fill it from the largest branch
    if short:
        take([i for i in sft["nvd"] if "CWE-664" in i["roots"]], short, ("nvd", "CWE-664"), per_label_cap=3)
    quota = {t: 7 for t in TACTICS} | {"defense-evasion": 8, "discovery": 8}
    for tactic in sorted(TACTICS, key=lambda t: sum(t in i["tactics"] for i in sft["attack"])):
        take([i for i in sft["attack"] if tactic in i["tactics"]], quota[tactic], ("attack", tactic))
    rows = []
    for (kind, stratum), item in chosen:
        text = (nvd_text if kind == "nvd" else proc_text)[item["id"]]
        if hashlib.sha256(text.encode()).hexdigest() != item["text_sha256"]:
            raise SystemExit(f"text hash differs from the frozen manifest for {item['id']}")
        rows.append({
            "id": item["id"], "family": "cwe" if kind == "nvd" else "attack", "gold": item["label"], "text": text, "stratum": stratum,
            "roots": item.get("roots", []), "tactics": item.get("tactics", []),
            "rare": (kind == "attack" and bool(set(item["tactics"]) & RARE_TACTICS)) or (kind == "nvd" and cwe_count[item["label"]] <= RARE_CWE_MAX_SFT),
        })
    return rows


def messages(row: dict, mode: str) -> list[dict]:
    system = TEACHER_SYSTEM_NATIVE if mode == "native" else TEACHER_SYSTEM_NONTHINK
    return [{"role": "system", "content": system}, {"role": "user", "content": student_prompt(row["family"], row["text"])}]


def tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from ctirl.utils.pins import MODEL_ID, MODEL_REVISION

    return AutoTokenizer.from_pretrained(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))


def dry_run() -> None:
    rows = select()
    tok = tokenizer()
    print(f"{len(rows)} prompts: {sum(r['family'] == 'cwe' for r in rows)} NVD in {len({r['stratum'] for r in rows if r['family'] == 'cwe'})} CWE branches, "
          f"{sum(r['family'] == 'attack' for r in rows)} ATT&CK in {len({r['stratum'] for r in rows if r['family'] == 'attack'})} tactics; "
          f"rare-label items {sum(r['rare'] for r in rows)}; labels used {len({r['gold'] for r in rows})}")
    print("NVD per branch:", dict(collections.Counter(r["stratum"] for r in rows if r["family"] == "cwe")))
    print("ATT&CK per tactic:", dict(collections.Counter(r["stratum"] for r in rows if r["family"] == "attack")))
    total_worst = total_typ = 0.0
    for arm, a in ARMS.items():
        n_in = st.mean(sum(len(tok.encode(m["content"])) for m in messages(r, a["mode"])) for r in rows)
        calls = len(rows) * SAMPLES
        worst = calls * (n_in * a["price"][0] + MAX_TOKENS * a["price"][1])
        typ = calls * (n_in * a["price"][0] + (250 if a["mode"] == "nonthink" else 900) * a["price"][1])
        total_worst += worst
        total_typ += typ
        print(f"  arm {arm} {a['model']} via {a['tag']} ({a['mode']}, effort {a['effort']}): {calls} calls, input about {n_in:.0f} tokens; worst case ${worst:.2f}, typical ${typ:.2f}")
    print(f"whole pilot: worst case ${total_worst:.2f}, typical ${total_typ:.2f}; checkpoint ${CHECKPOINT_USD:.2f}. Nothing was sent.")


RPM_LIMIT = {"C": 20}  # OpenRouter new-account limit for moonshotai/kimi-k3.1-pro, from the 429 message


def request_body(arm: str, row: dict, sample: int, seed_off: int = 0) -> dict:
    a = ARMS[arm]
    return {
        "model": a["model"],
        "messages": messages(row, a["mode"]),
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": SEED + (sum(map(ord, row["id"])) * 2) % 100000 + sample + seed_off,
        "reasoning": {"effort": a["effort"], "exclude": False},
        "provider": {"only": [a["tag"]], "allow_fallbacks": False, "require_parameters": True, "data_collection": "deny",
                     "zdr": True, "enforce_distillable_text": True},
    }


def call(body: dict, key: str) -> dict:
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # an error body holds no secret
        return {"error": {"status": e.code, "body": e.read().decode()[:500]}}
    except Exception as e:  # network error
        return {"error": {"status": -1, "body": repr(e)[:300]}}


def go(arms: str) -> int:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY is not set in the environment; nothing sent")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rows = select()
    (OUT / "prompts.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "text"} for r in rows], indent=1))
    lock = threading.Lock()
    pace = threading.Lock()
    state = {"spent": 0.0, "stop": None}
    for f in OUT.glob("arm_*.jsonl"):
        state["spent"] += sum(json.loads(line).get("cost", 0.0) for line in f.read_text().splitlines())
    for arm in arms:
        path = OUT / f"arm_{arm}.jsonl"
        done = {(d["id"], d["sample"]) for d in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
        todo = [(r, s) for r in rows for s in range(SAMPLES) if (r["id"], s) not in done]

        def one(task, arm=arm, path=path):
            row, sample = task
            with lock:
                if state["stop"] or state["spent"] >= CHECKPOINT_USD:
                    state["stop"] = state["stop"] or f"billed ${state['spent']:.3f} reached the pilot checkpoint ${CHECKPOINT_USD:.2f}"
                    return
            if arm in RPM_LIMIT:  # new-account limit on this model (HTTP 429 seen for arm C): one call per 60/limit seconds
                with pace:
                    time.sleep(60.0 / RPM_LIMIT[arm] + 0.3)
            began = time.time()
            resp = call(request_body(arm, row, sample), key)
            if "error" in resp or "choices" not in resp:
                with lock:
                    state["stop"] = f"arm {arm} got an error: {str(resp)[:300]}"
                return
            msg, u = resp["choices"][0]["message"], resp.get("usage", {})
            rec = {
                "id": row["id"], "sample": sample, "arm": arm, "model_returned": resp.get("model"), "provider": resp.get("provider"),
                "finish": resp["choices"][0].get("finish_reason"), "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                "cost": u.get("cost", 0.0) or 0.0, "seconds": round(time.time() - began, 1),
            }
            with lock:
                state["spent"] += rec["cost"]
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(one, todo))
        print(f"arm {arm} ({ARMS[arm]['model']}): {len(todo)} calls attempted; billed so far ${state['spent']:.4f}", flush=True)
        if state["stop"]:
            print(f"STOP: {state['stop']}; waiting for the owner")
            return 2
    print(f"pilot finished; billed ${state['spent']:.4f}")
    return 0


# ---------------------------------------------------------------- scoring

_ID_ATTACK = re.compile(r"(?<![A-Za-z0-9])T\d{4}(?:\.\d{3})?(?![A-Za-z0-9]|\.\d)")
_TACTIC_LEAK = re.compile(r"\b(stealth|defen[sc]e[- ]impairment)\b", re.IGNORECASE)
_TACTIC_ID = re.compile(r"\bTA0\d{3}\b")  # ATT&CK tactic IDs only; D72 fix: `TA2541` (a threat-actor name) was a false positive of r"TA\d{4}"
# D72 rules. Version meta-talk: the think block talks about the pinned version instead of the text.
_META = re.compile(r"v?17\.1\b|CWE[ -]?4\.17|\bpinned\b|exists? in (the )?(v\d|ATT&CK|CWE|pinned|this|current|given|version)|\b(in|under|for|per) (the )?(pinned|current|given) (version|release|set)\b", re.IGNORECASE)
COPY_WORDS = 6  # a run of this many words taken verbatim from the teacher instructions counts as copying


def pinned_sets():
    from m4_counts import ATTACK, CWE_ZIP, RAW

    from ctirl.rewards.cwe import load_cwe_graph
    from ctirl.rewards.graph import load_attack_graph

    g = load_attack_graph(RAW / ATTACK["17.1"])
    bundle = json.loads((RAW / ATTACK["17.1"]).read_text())["objects"]
    tactic_ids = {r["external_id"] for o in bundle if o.get("type") == "x-mitre-tactic" for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"}
    active = {n for n, d in g.nodes(data=True) if not (d["revoked"] or d["x_mitre_deprecated"])}
    return set(g.nodes), active, set(load_cwe_graph(CWE_ZIP).nodes), tactic_ids


def leakage(think: str, all_ids: set, tactic_ids: set) -> list[str]:
    """Post-version content in a think block: an ATT&CK ID absent from v17.1, a later tactic name, or an unknown tactic ID."""
    found = [f"id:{m}" for m in _ID_ATTACK.findall(think) if m.upper() not in all_ids]
    found += [f"tactic:{m.lower()}" for m in _TACTIC_LEAK.findall(think)]
    found += [f"tactic-id:{m}" for m in _TACTIC_ID.findall(think) if m not in tactic_ids]
    return found


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:['.-][a-z0-9]+)*", text.lower())


_instr_cache: dict[tuple, set] = {}


PROMPT_SET = "v2"  # which teacher wording the instruction-copy rule checks against; the v1 re-score (m5_freeze.py) sets "v1" (D73)


def instruction_ngrams(mode: str, n: int = COPY_WORDS) -> set:
    """All n-word runs in the teacher instructions for this mode: the system prompt plus the task and format wording (no item text)."""
    from ctirl.data import prompts as pr

    if (mode, n, PROMPT_SET) not in _instr_cache:
        src = pr.V1 if PROMPT_SET == "v1" else {"CWE_TASK": pr.CWE_TASK, "ATTACK_TASK": pr.ATTACK_TASK, "TEACHER_SYSTEM_NONTHINK": pr.TEACHER_SYSTEM_NONTHINK, "TEACHER_SYSTEM_NATIVE": pr.TEACHER_SYSTEM_NATIVE}
        system = src["TEACHER_SYSTEM_NATIVE"] if mode == "native" else src["TEACHER_SYSTEM_NONTHINK"]
        grams = set()
        for part in (system, src["CWE_TASK"].replace("{text}", ""), src["ATTACK_TASK"].replace("{text}", ""), *(pr.FORMAT.format(example=e) for e in pr.EXAMPLES.values())):  # both family examples, as the teacher receives them
            w = _words(part)
            grams |= {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}
        _instr_cache[(mode, n, PROMPT_SET)] = grams
    return _instr_cache[(mode, n, PROMPT_SET)]


def copies_instruction(think: str, mode: str, n: int = COPY_WORDS) -> bool:
    w = _words(think)
    grams = instruction_ngrams(mode, n)
    return any(tuple(w[i : i + n]) in grams for i in range(len(w) - n + 1))


def build_trace(rec: dict, mode: str) -> str:
    """The SFT completion: the teacher's own text, or its reasoning wrapped as the think block plus its answer."""
    if mode == "nonthink" and not rec["reasoning"].strip():
        return rec["content"].strip()
    # arm B: the provider moved the prompted <think> text into the reasoning field (383 of 400 calls), so rebuild as for native modes
    answer = rec["content"].strip()
    return f"<think>\n{rec['reasoning'].strip()}\n</think>\n\n{answer}" if rec["reasoning"].strip() else answer


def judge_format(rec: dict, mode: str) -> bool:
    """Strict format check only (no tokenizer needed), for the live watch of a long run."""
    from ctirl.rewards import format as fmt

    return fmt.reward_format(build_trace(rec, mode)) == fmt.VALID


def judge(rec: dict, row: dict, mode: str, tok, sets) -> dict:
    from ctirl.rewards import format as fmt
    from ctirl.rewards.parsing import primary_id

    all_ids, active, cwe_ids, tactic_ids = sets
    trace = build_trace(rec, mode)
    fam = row["family"]
    pred = primary_id(trace, fam)
    if pred and fam == "cwe":
        pred = "CWE-" + str(int(pred.split("-")[1]))
    think = re.search(r"<think>(.*?)</think>", trace, re.DOTALL)
    think_text = think.group(1).strip() if think else ""
    out = {
        "format": fmt.reward_format(trace) == fmt.VALID,
        "valid_id": pred is not None and pred in (cwe_ids if fam == "cwe" else active),
        "exact": pred == row["gold"],
        "length_finish": rec["finish"] == "length",
        "think_tokens": len(tok.encode(think_text)) if think_text else 0,
        "leak": leakage(think_text, all_ids, tactic_ids),
        "copy": copies_instruction(think_text, mode),
        "meta": bool(_META.search(think_text)),
        "trace": trace,
    }
    out["short"] = 0 < out["think_tokens"] <= THINK_LIMIT
    out["kept"] = out["format"] and out["valid_id"] and out["exact"] and out["short"] and not out["length_finish"] and not out["leak"] and not out["copy"] and not out["meta"]
    return out


def score() -> int:
    gold = {r["id"]: r for r in json.loads((OUT / "prompts.json").read_text())}
    tok, sets = tokenizer(), pinned_sets()
    results, cost_per = {}, {}
    for arm in RUN_ORDER:
        path = OUT / f"arm_{arm}.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(line) for line in path.read_text().splitlines()]
        mode = ARMS[arm]["mode"]
        js = [(r, judge(r, gold[r["id"]], mode, tok, sets)) for r in recs]
        results[arm] = js
        n = len(js)
        kept = sum(j["kept"] for _, j in js)
        cost = sum(r["cost"] for r, _ in js)
        cost_per[arm] = cost / n
        a = ARMS[arm]
        print(f"\n## Arm {arm}: {a['model']} via {a['tag']}, {a['mode']}, effort {a['effort']}; {n} calls; returned model {collections.Counter(r['model_returned'] for r in recs).most_common(1)[0][0]}, provider {collections.Counter(r['provider'] for r in recs).most_common(1)[0][0]}")
        pct = lambda k: f"{100 * sum(bool(j[k]) for _, j in js) / n:.1f}%"  # noqa: E731
        print(f"exact-match yield (answer equals gold, format and ID valid) {100 * sum(j['exact'] and j['format'] and j['valid_id'] for _, j in js) / n:.1f}%; kept (all criteria) {100 * kept / n:.1f}% ({kept} of {n})")
        print(f"format valid {pct('format')}; valid ID {pct('valid_id')}; finish_reason length {pct('length_finish')}; think within {THINK_LIMIT} tokens {pct('short')}; post-version leakage in think {100 * sum(bool(j['leak']) for _, j in js) / n:.1f}%")
        tt = sorted(j["think_tokens"] for _, j in js)
        print(f"think tokens: median {tt[len(tt) // 2]}, 90th percentile {tt[int(0.9 * (len(tt) - 1))]}, max {tt[-1]}; over {THINK_LIMIT}: {100 * sum(t > THINK_LIMIT for t in tt) / n:.1f}%")
        leaks = collections.Counter(x.split(":")[0] + ":" + x.split(":")[1] for _, j in js for x in j["leak"])
        print(f"leak triggers: {dict(leaks.most_common(8))}")
        print(f"billed per call: input {st.mean(r['prompt_tokens'] for r, _ in js):.0f}, output {st.mean(r['completion_tokens'] for r, _ in js):.0f} tokens (reasoning {st.mean(r['reasoning_tokens'] for r, _ in js):.0f}); cost per call ${cost / n:.5f}; total ${cost:.3f}; cost per kept trace ${cost / max(kept, 1):.4f}")
        by = collections.defaultdict(lambda: [0, 0])
        for r, j in js:
            g = gold[r["id"]]
            keys = ([f"tactic {t}" for t in g["tactics"]] if g["family"] == "attack" else [f"CWE branch {b}" for b in g["roots"]]) + (["RARE labels"] if g["rare"] else [])
            for k in keys:
                by[k][0] += j["kept"]
                by[k][1] += 1
        print("kept yield by stratum (kept / calls): " + "; ".join(f"{k} {a_}/{b_}" for k, (a_, b_) in sorted(by.items())))
    # cascade estimate, empirical on the pilot prompts: cheap arm X on every prompt, prompts with no kept trace go to Y
    print("\n## Cascade estimates for the 2,000 SFT prompts (scaled from the 200 pilot prompts; at most 2 kept traces per prompt; teacher logged per trace)")
    scale = 2000 / 200
    for x in ("B", "A"):
        for y in ("D", "C"):
            if x in results and y in results:
                per = collections.defaultdict(lambda: {x: 0, y: 0})
                for arm in (x, y):
                    for r, j in results[arm]:
                        per[r["id"]][arm] += j["kept"]
                failed = [i for i, v in per.items() if v[x] == 0]
                kept_x = sum(min(2, v[x]) for v in per.values())
                kept_y = sum(min(2, per[i][y]) for i in failed)
                cost_x = sum(r["cost"] for r, _ in results[x])
                cost_y_all = sum(r["cost"] for r, _ in results[y])
                cost_y_failed = cost_y_all * len(failed) / len(per)
                print(f"{x} then {y}: {len(failed)} of {len(per)} prompts get no kept trace from {x}; kept per 2,000 prompts about {scale * (kept_x + kept_y):.0f} ({scale * kept_x:.0f} from {x}, {scale * kept_y:.0f} from {y}); cost about ${scale * (cost_x + cost_y_failed):.2f}")
    for arm in results:
        kept = sum(min(2, v) for v in collections.Counter(r["id"] for r, j in results[arm] if j["kept"]).values())
        print(f"{arm} alone: kept per 2,000 prompts about {scale * kept:.0f}; cost about ${scale * cost_per[arm] * len(results[arm]):.2f}")
    print(f"\ntotal billed in the pilot ${sum(r['cost'] for js in results.values() for r, _ in js):.3f}")
    return 0


def read(arm: str) -> int:
    gold = {r["id"]: r for r in json.loads((OUT / "prompts.json").read_text())}
    tok, sets = tokenizer(), pinned_sets()
    recs = [json.loads(line) for line in (OUT / f"arm_{arm}.jsonl").read_text().splitlines()]
    random.Random(SEED).shuffle(recs)
    texts = {r["id"]: r["text"] for r in select()}
    for r in recs[:20]:
        g, j = gold[r["id"]], judge(r, gold[r["id"]], ARMS[arm]["mode"], tok, sets)
        print(f"\n=== {r['id']} sample {r['sample']} gold {g['gold']} kept {j['kept']} exact {j['exact']} finish {r['finish']} think_tokens {j['think_tokens']} leak {j['leak']}")
        print("TEXT:", texts[r["id"]][:400].replace("\n", " "))
        print(j["trace"][:1400])
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--go", action="store_true")
    p.add_argument("--arms", default=RUN_ORDER)
    p.add_argument("--score", action="store_true")
    p.add_argument("--read")
    a = p.parse_args()
    if a.go:
        return go(a.arms)
    if a.score:
        return score()
    if a.read:
        return read(a.read)
    dry_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
