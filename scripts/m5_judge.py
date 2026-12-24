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
RUBRIC = """You check one model-written reasoning trace for a cybersecurity taxonomy-mapping task (ATT&CK technique or CWE weakness). You see the task text and the response. You do not see any reference answer.
Check six points. Answer each with true (the trace passes) or false (it fails):
1 grounded: every claim about the item comes from the given text, and the trace invents no detail that the text does not give.
2 follows: the final answer follows from the reasoning. The reasoning does not weigh two options and then pick the other one, and does not pick one of two flaws without a reason.
3 no_hint: the trace does not state or assume the final ID before it reasons to it, and does not mention a reference answer.
4 no_copy: the trace does not repeat the task instructions, and does not talk about the instructions, the format or the version of the taxonomy.
5 readable: the trace is clear and short, has no self-correction ("no.", "actually", "let me recall"), no circling, no guess about other versions, and states no wrong fact about an ID's name or parent.
6 sound_id: each ID named has the name and the parent-child relation that the trace says it has, as far as you know them; a trace that calls a broader ID "more specific", or the reverse, fails.
Then give verdict: "pass" (all true), "weak" (one minor problem) or "fail" (a clear problem: wrong or unsupported reasoning, a self-correction loop, a wrong ID fact, or an answer that does not follow).
Reply with one JSON object only: {"grounded":bool,"follows":bool,"no_hint":bool,"no_copy":bool,"readable":bool,"sound_id":bool,"verdict":"pass|weak|fail","reason":"one short sentence"}"""


def request(model: str, tag: str, text: str, response: str) -> dict:
    return {"model": model, "temperature": 0.0, "max_tokens": 1500, "reasoning": {"effort": "low", "exclude": True},
            "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": f"Task text:\n{text.strip()}\n\nResponse to check:\n{response.strip()}"}],
            "provider": {"only": [tag], "allow_fallbacks": False, "require_parameters": True, "data_collection": "deny", "zdr": True, "enforce_distillable_text": True}}


def parse(content: str) -> dict | None:
    m = re.search(r"\{.*\}", content or "", re.DOTALL)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    return d if d and d.get("verdict") in ("pass", "weak", "fail") else None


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
                f.write(json.dumps({"key": it["key"], "verdict": d["verdict"] if d else "unparsed", "checks": d, "cost": cost, "model": resp.get("model")}) + "\n")
            if st["bad"] > 5 and st["bad"] > 0.1 * (len(done) + 1):
                st["stop"] = "more than 10% of judge replies could not be parsed"

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, todo))
    print(f"billed ${st['spent']:.4f}" + (f"; STOP: {st['stop']}" if st["stop"] else ""))
    return 2 if st["stop"] else 0


def read30() -> list[dict]:
    blocks = READ30.read_text().split("\n----------------------------------------\n")
    out = []
    for n, b in enumerate(blocks, 1):
        text = re.search(r"Description:\n(.*?)\n\nResponse:\n", b, re.DOTALL).group(1)
        out.append({"key": [n], "text": text, "response": b.split("Response:\n", 1)[1]})
    return out


def validate(model: str, tag: str, rpm: float) -> int:
    path = OUT / f"judge_validation_{re.sub(r'[^a-z0-9]+', '_', model.lower())}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    code = run(read30(), model, tag, path, rpm, 2.0)
    if code:
        return code
    res = {tuple(d["key"])[0]: d for d in map(json.loads, path.read_text().splitlines())}
    flagged = {n for n, d in res.items() if d["verdict"] in ("fail", "weak") or (d["checks"] and not all(d["checks"].get(k, True) for k in ("grounded", "follows", "no_hint", "no_copy", "readable", "sound_id")))}
    fails = {n for n, v in LABELS.items() if v == "fail"}
    passes = {n for n in range(1, 31) if n not in LABELS}
    hit, fp = len(flagged & fails), len(flagged & passes)
    tp_all = len(flagged & set(LABELS))  # clear fails and the weak one
    prec = len(flagged & set(LABELS)) / len(flagged) if flagged else float("nan")
    print(f"judge {model}: flagged {sorted(flagged)}; unparsed {sorted(n for n, d in res.items() if d['verdict'] == 'unparsed')}")
    print(f"  clear fails flagged {hit} of 5 (recall {hit / 5:.2f}); passes flagged {fp} of {len(passes)} (24 clear passes; with the weak one counted as a pass: {fp + (29 in flagged)} of 25)")
    print(f"  precision (flagged items that are clear fails) {hit / len(flagged):.2f}" if flagged else "  nothing flagged", f"; precision counting the weak one as a true flag {prec:.2f}")
    ok = hit >= 4 and fp <= 4
    print(f"  use rule (flags at least 4 of the 5 clear fails and at most 4 of the passes): {'MET' if ok else 'NOT MET'}; weak [29] flagged: {29 in flagged}; tp incl. weak {tp_all}")
    (OUT / "judge_validation_result.txt").write_text(("pass " if ok else "fail ") + model + "\n")
    return 0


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
