"""Judge-model screen for teacher traces (D73), with a validation step. NOT RUN until the owner approves the model and the cost.

  m5_judge.py --validate --model M --tag T   judge the 30 traces of outputs/m5_full/independent_read_30.txt, compare with the owner's labels,
                                             print precision and recall, and the use rule: flags at least 4 of the 5 clear fails and at most 4 of the passes
  m5_judge.py --screen --model M --tag T     judge candidate v2 traces (up to 4 per prompt after all other rules), write outputs/m5_v2/judge_v2.jsonl
                                             (refuses unless validation passed)

The judge sees the item text and the response only: no gold label, no ID of the item, no teacher name. SFT-pool text only. The judge model must
not be the teacher (deepseek/deepseek-v4.1-flash-1214). Same routing flags as the teacher calls (named provider only, zero data retention,
no fallback). Key from the environment, never printed. Every call is appended to a JSONL file; a restart skips what is done.
"""

# ruff: noqa: E501
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_pilot as P  # noqa: E402

ROOT = P.ROOT
OUT = ROOT / "outputs/m5_v2"
READ30 = ROOT / "outputs/m5_full/independent_read_30.txt"
TEACHER = "deepseek/deepseek-v4.1-flash-1214"
LABELS = {4: "fail", 12: "fail", 22: "fail", 26: "fail", 30: "fail", 29: "weak"}  # the owner's labels; every other number passes
RUBRIC = """You check one model-written reasoning trace for a cybersecurity taxonomy-mapping task. You see the task text and the response. You do not see any reference answer.
Check three points only. Answer each with true (the trace passes) or false (it fails):
1 grounded: every claim the trace makes about the item comes from the given text. The trace adds no detail, cause or behaviour that the text does not state.
2 follows: the final answer follows from the reasoning. The trace does not weigh options and then pick another one, does not pick between two flaws without a reason, and does not choose an answer only because the text names it.
3 readable: the trace is clear and short, has no self-correction ("no.", "actually", "let me recall"), does not circle or repeat itself, and has no aside that it then withdraws.
Do not judge ID names, parent-child relations or instruction copying: other checks do that.
Reply with one JSON object that follows the schema."""
SCHEMA = {"name": "trace_check", "strict": True, "schema": {"type": "object", "additionalProperties": False, "required": ["grounded", "follows", "readable", "reason"],
          "properties": {"grounded": {"type": "boolean"}, "follows": {"type": "boolean"}, "readable": {"type": "boolean"}, "reason": {"type": "string"}}}}
CHECKS = ("grounded", "follows", "readable")
SET2_FAILS = json.loads((OUT / "judge_set2_labels.json").read_text())["fail"] if (OUT / "judge_set2_labels.json").exists() else {}
AUDIT100 = ROOT / "outputs/m5_full/audit100.txt"


def request(model: str, tag: str, text: str, response: str) -> dict:
    return {"model": model, "temperature": 0.0, "max_tokens": 4000, "reasoning": {"effort": "low", "exclude": True},
            "response_format": {"type": "json_schema", "json_schema": SCHEMA},
            "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": f"Task text:\n{text.strip()}\n\nResponse to check:\n{response.strip()}"}],
            "provider": {"only": [tag], "allow_fallbacks": False, "require_parameters": True, "data_collection": "deny", "zdr": True, "enforce_distillable_text": True}}


def parse(content: str) -> dict | None:
    m = re.search(r"\{.*\}", content or "", re.DOTALL)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    return d if d and all(isinstance(d.get(k), bool) for k in CHECKS) else None


def run(items: list[dict], model: str, tag: str, path: Path, rpm: float, pause_usd: float) -> int:
    """items: {"key": [...], "text": str, "response": str}. Resumable. Pauses at the cost line or on repeated errors."""
    if model == TEACHER:
        print("the judge must not be the teacher model")
        return 1
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY is not set; nothing sent")
        return 1
    done = {tuple(d["key"]) for d in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    spent = sum(json.loads(line).get("cost", 0.0) for line in path.read_text().splitlines()) if path.exists() else 0.0
    todo = [it for it in items if tuple(it["key"]) not in done]
    lock, st, gap, nxt = threading.Lock(), {"spent": spent, "stop": None, "bad": 0}, 60.0 / rpm, [0.0]
    print(f"judge {model} via {tag}: {len(todo)} to send, {len(done)} done, billed so far ${spent:.4f}, pause at ${pause_usd:.2f}", flush=True)

    def one(it):
        with lock:
            if st["stop"]:
                return
            if st["spent"] >= pause_usd:
                st["stop"] = f"billed ${st['spent']:.3f} reached ${pause_usd:.2f}"
                return
            slot = max(time.time(), nxt[0])
            nxt[0] = slot + gap
        time.sleep(max(0.0, slot - time.time()))
        for attempt in range(4):
            resp = P.call(request(model, tag, it["text"], it["response"]), key)
            if resp.get("error") is None and "choices" in resp:
                break
            time.sleep(10 * 2**attempt)
        else:
            with lock:
                st["stop"] = f"errors on {it['key']}: {str(resp)[:200]}"
            return
        msg = resp["choices"][0]["message"]
        d = parse(msg.get("content") or "")
        cost = (resp.get("usage") or {}).get("cost", 0.0) or 0.0
        with lock:
            st["spent"] += cost
            st["bad"] += d is None
            with open(path, "a") as f:
                f.write(json.dumps({"key": it["key"], "verdict": ("pass" if all(d[k] for k in CHECKS) else "fail") if d else "unparsed", "checks": d, "cost": cost, "model": resp.get("model")}) + "\n")
            if st["bad"] > 5 and st["bad"] > 0.1 * (len(done) + 1):
                st["stop"] = "more than 10% of judge replies could not be parsed"

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, todo))
    print(f"billed ${st['spent']:.4f}" + (f"; STOP: {st['stop']}" if st["stop"] else ""))
    if st["stop"]:  # the owner is away: write the reason and the state, and do not retry
        n = len(path.read_text().splitlines()) if path.exists() else 0
        with open(ROOT / "outputs/status_m5.txt", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} JUDGE JOB STOPPED: {st['stop']}. Judged so far {n} of {len(items)}; billed ${st['spent']:.4f}; unparsed {st['bad']}. Not retried.\n")
    return 2 if st["stop"] else 0


def read30() -> list[dict]:
    blocks = READ30.read_text().split("\n----------------------------------------\n")
    out = []
    for n, b in enumerate(blocks, 1):
        text = re.search(r"Description:\n(.*?)\n\nResponse:\n", b, re.DOTALL).group(1)
        out.append({"key": [n], "text": text, "response": b.split("Response:\n", 1)[1]})
    return out


def read100() -> list[dict]:
    out = []
    for n, b in enumerate(("\n" + AUDIT100.read_text()).split("\n=== ")[1:], 1):
        text = re.search(r"TEXT: (.*?)\n<think>", b, re.DOTALL).group(1)
        out.append({"key": [n], "text": text, "response": b[b.index("<think>"):]})
    return out


def validate(model: str, tag: str, rpm: float) -> int:
    """Run once on both sets (set 1: the owner's 30 and labels; set 2: the 100 audited v1 traces and my audit labels), then report separately."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "judge_validation.jsonl"
    items = [dict(it, key=["s1", it["key"][0]]) for it in read30()] + [dict(it, key=["s2", it["key"][0]]) for it in read100()]
    code = run(items, model, tag, path, rpm, 3.0)
    res = {tuple(d["key"]): d for d in map(json.loads, path.read_text().splitlines())}
    lines = []

    def rep(name, universe, fails, excluded=()):
        flagged = {n for n in universe if res.get((name, n), {}).get("verdict") == "fail"}
        unparsed = sorted(n for n in universe if res.get((name, n), {}).get("verdict") == "unparsed")
        missing = sorted(n for n in universe if (name, n) not in res)
        passes = [n for n in universe if n not in fails and n not in excluded]
        tp, fp = len(flagged & set(fails)), len(flagged & set(passes))
        fn = len(set(fails) - flagged)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        lines.append(f"{name}: {len(universe)} traces; clear fails {len(fails)}; passes {len(passes)}; excluded {sorted(excluded)}; judged {len(universe) - len(missing)}, unparsed {len(unparsed)} {unparsed}, not sent {len(missing)}")
        lines.append(f"  flagged {sorted(flagged)}; fails flagged (tp) {tp}, fails missed (fn) {fn}, passes flagged (fp) {fp}; precision {prec:.2f}, recall {tp / len(fails):.2f}")
        return tp, fp, flagged

    tp, fp, fl1 = rep("s1", range(1, 31), {4, 12, 22, 26, 30}, {29})
    lines.append(f"  s1 weak [29] flagged: {29 in fl1}")
    ok = tp >= 4 and fp <= 4
    lines.append(f"  USE RULE on set 1 (flags at least 4 of 5 clear fails and at most 4 of 24 passes): {'MET' if ok else 'NOT MET'}")
    rep("s2", range(1, 101), {int(k) for k in SET2_FAILS})
    lines.append("  judge model " + model)
    text = "\n".join(lines)
    print(text)
    (OUT / "judge_validation_report.txt").write_text(text + "\n")
    (OUT / "judge_validation_result.txt").write_text(("pass " if ok else "fail ") + model + "\n")
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--rpm", type=float, default=60.0)
    a = ap.parse_args()
    if not (a.model and a.tag):
        print("--model and --tag are required")
        return 1
    if a.validate:
        return validate(a.model, a.tag, a.rpm)
    if a.screen:
        print("screen: not implemented until the validation passes and the owner approves the cost")
        return 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
