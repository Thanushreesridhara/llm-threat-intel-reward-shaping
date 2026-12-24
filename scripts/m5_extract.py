"""D79 claim-extraction screen: a model copies out what a trace says, code checks it against the pinned graph. Rule: docs/m5_extract_rule.md.

  m5_extract.py --estimate            token and cost estimate; sends nothing
  m5_extract.py --validate            the 99 validation traces (one run), then the numbers for the use rule
  m5_extract.py --precision N         record how many of the hand-read flagged sentences are real false claims; writes the use-rule result
  m5_extract.py --screen [--all]      screen the kept calls in rank order until each prompt has two clean traces (--all: every kept call)
  m5_extract.py --report-screen       selection after the screen, gates, and the fallback report of the rule file

--validate and --screen send paid calls. Both refuse without outputs/m5_v2/extract_approval.json, written only after the owner approves:
{"model", "tag", "validate_usd", "screen_usd" or null, "rpm"}. The two amounts are checkpoints: the run stops there and asks. Resumable.
The model sees the trace only: no item text, no gold label, no item ID. The key comes from the environment and is never printed.
"""

# ruff: noqa: E501
import argparse
import collections
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_pilot as P  # noqa: E402
import m5_rules as R  # noqa: E402

OUT = P.ROOT / "outputs/m5_v2"
APPROVAL = OUT / "extract_approval.json"
VAL, VAL_RESULT = OUT / "extract_validation.jsonl", OUT / "extract_validation_result.json"
SCREEN = OUT / "extract_screen.jsonl"
UNKNOWN = "unknown"

PROMPT = """You extract statements from one reasoning trace about MITRE CWE or ATT&CK IDs. Copy out what the trace says. Do not judge whether it is true, and do not correct it or add knowledge of your own.

1. claims: every statement that one ID or named entry is broader, narrower, a parent, a child, a descendant, a sub-technique, a variant, more general or more specific in relation to another. Include short forms: "the broader X", "a more specific child such as Y", "the specific child Z", "its child W", "parent technique V". One entry per pair: "a child such as A or B" gives two entries.
- quote: the exact sentence or clause, copied character for character from the trace.
- relation_word: the word or phrase that states the relation, as written.
- lower: the ID said to be narrower (the child). upper: the ID said to be broader (the parent). Use the ID if the trace gives one, otherwise the name as written.
- lower_source and upper_source: "stated" if that side is in the quote; "implied" if it is not in the quote but the sentences next to it make clear which named ID is meant; "unknown" if the trace does not say, or if it means children or parents that it does not name. Write "unknown" as the ID in that case. Do not guess.
- negated: true if the trace says the relation does not hold ("X is not a child of Y", "X has no children"). "A child such as Y does not apply" is not negated: it still calls Y a child.

2. candidates: every ID the trace considers as a possible answer, once each.
- detail_in_text: what the trace says about the detail that defines this ID. "stated" if the trace says the text gives that detail. "stated_then_qualified" if the trace says the text gives it and then plays it down or calls it not explicit enough. "not_stated" if the trace says the text does not give it. "not_said" if the trace does not say.
- quote: the exact words of the trace that show this, or an empty string for "not_said".

3. final_answer: the ID in the answer tag.

Reply with one JSON object that follows the schema."""


def _obj(props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


_S = {"type": "string"}
_SRC = {"type": "string", "enum": ["stated", "implied", "unknown"]}
DETAIL = ["stated", "stated_then_qualified", "not_stated", "not_said"]
SCHEMA = {"name": "trace_claims", "strict": True, "schema": _obj({
    "claims": {"type": "array", "items": _obj({"quote": _S, "relation_word": _S, "lower": _S, "lower_source": _SRC, "upper": _S, "upper_source": _SRC, "negated": {"type": "boolean"}})},
    "candidates": {"type": "array", "items": _obj({"id": _S, "detail_in_text": {"type": "string", "enum": DETAIL}, "quote": _S})},
    "final_answer": _S})}


def request(model: str, tag: str, trace: str) -> dict:
    return {"model": model, "temperature": 0.0, "max_tokens": 6000, "reasoning": {"effort": "low", "exclude": True}, "response_format": {"type": "json_schema", "json_schema": SCHEMA},
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": f"Trace:\n{trace.strip()}"}],
            "provider": {"only": [tag], "allow_fallbacks": False, "require_parameters": True, "data_collection": "deny", "zdr": True, "enforce_distillable_text": True}}


def parse(content: str) -> dict | None:
    m = re.search(r"\{.*\}", content or "", re.DOTALL)
    try:
        d = json.loads(m.group(0)) if m else None
        ok = (isinstance(d["final_answer"], str) and all(isinstance(c["negated"], bool) and all(isinstance(c[k], str) for k in ("quote", "relation_word", "lower", "upper", "lower_source", "upper_source")) for c in d["claims"])
              and all(c["detail_in_text"] in DETAIL and isinstance(c["id"], str) and isinstance(c["quote"], str) for c in d["candidates"]))
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return d if ok else None


# ---- the check: code only, no model ----
def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').replace("`", "")).strip().lower()


def resolve(text: str) -> str | None:
    """A pinned ID from an ID or an exact pinned name; None if it is unknown or two entries share the name."""
    ids = {R.norm_id(m.group(0)) for m in R._ID_RE.finditer(text)}
    if not ids:
        want = _flat(text)
        ids = {i for i, ns in R.ontology()[0].items() if want in {_flat(n) for n in ns}}
    i = next(iter(ids)) if len(ids) == 1 else None
    return i if i and R._node(i) is not None else None


def check(trace: str, reply: dict) -> dict:
    """{'usable', 'false': [...], 'contradiction': [...], 'counts': {...}} under docs/m5_extract_rule.md."""
    think = (re.search(r"<think>(.*?)</think>", trace, re.DOTALL) or [None, trace])[1]
    answer = R.norm_id((re.search(r"<answer>\s*(.*?)\s*</answer>", trace, re.DOTALL) or [None, ""])[1])
    n = collections.Counter()
    if reply is None or resolve(reply["final_answer"]) != answer:
        return {"usable": False, "false": [], "contradiction": [], "counts": {}}
    flat = _flat(think)
    named = {R.norm_id(m.group(0)) for m in R._ID_RE.finditer(think)} | {answer}
    false, contra = [], []

    def side(c, k):
        """The ID of one side, or None if it is unknown or the trace does not back it."""
        if c[f"{k}_source"] == UNKNOWN or c[k].strip().lower() == UNKNOWN:
            return None
        where = _flat(c["quote"]) if c[f"{k}_source"] == "stated" else flat
        i = resolve(c[k])
        names = [_flat(x) for x in R.ontology()[0].get(i, [])] if i else []
        return i if i and (re.search(rf"(?<![a-z0-9]){re.escape(i.lower())}(?![a-z0-9]|\.\d)", where) or any(x in where for x in names)) else None

    for c in reply["claims"]:
        n["claims"] += 1
        q = _flat(c["quote"])
        if not q or q not in flat or not _flat(c["relation_word"]) or _flat(c["relation_word"]) not in q:
            n["quote not in the trace"] += 1
            continue
        if c["negated"]:
            n["negated"] += 1
            continue
        lo, up = side(c, "lower"), side(c, "upper")
        if lo and up:
            g = R._node(lo)
            if g is not R._node(up):
                n["not judged"] += 1
                continue
            bad = lo == up or not nx.has_path(g, up, lo)
        elif lo:  # "a more specific child such as Y", parent not named
            g = R._node(lo)
            others = {a for a in named if a != lo and R._node(a) is g}
            bad = not any(True for _ in g.predecessors(lo)) if lo == answer else bool(others) and not any(nx.has_path(g, a, lo) for a in others)
        elif up and re.search(r"\bparent\b", _flat(c["relation_word"])) and R.has_children(up) is False:  # "X is a parent", X has no children (D73)
            bad = True
        else:  # "the broader X" with no stated or implied partner, or no ID at all
            n["not judged"] += 1
            continue
        n["judged"] += 1
        if bad:
            false.append({"lower": lo, "upper": up, "word": c["relation_word"], "quote": c["quote"]})
    for c in reply["candidates"]:
        i, q = resolve(c["id"]), _flat(c["quote"])
        if c["detail_in_text"] not in ("stated", "stated_then_qualified") or i is None or i == answer or not q or q not in flat:
            continue
        g = R._node(i)
        if g is R._node(answer) and nx.has_path(g, answer, i):
            contra.append({"child": i, "answer": answer, "detail": c["detail_in_text"], "quote": c["quote"]})
    return {"usable": True, "false": false, "contradiction": contra, "counts": dict(n)}


def flagged(res: dict) -> bool:
    return bool(res["false"] or res["contradiction"])


# ---- the validation set (spent files; labels fixed in the rule file) ----
FAILS = {"v2": [2, 8, 13, 30], "v3": [12, 21, 25], "v5": [19, 20, 26, 30], "audit": [7, 20, 25, 33, 39, 52, 91, 92, 93]}
OTHER = {"v2": [11, 21], "v3": [9]}  # failures of another kind, and one borderline: reported, not counted
NEED_RECALL, NEED_PRECISION, N_READ = 0.70, 0.80, 20


def validation_items() -> list[dict]:
    out = []
    for name in ("v2", "v3", "v5"):
        blocks = (OUT / f"independent_read_30_{name}.txt").read_text().split("\n----------------------------------------\n")
        out += [{"key": [name, int(re.match(r"\s*\[(\d+)\]", b).group(1))], "trace": b.split("Response:\n", 1)[1].strip()} for b in blocks]
    for b in re.split(r"^=== \[", (OUT / "audit100.txt").read_text(), flags=re.M)[1:]:
        k = int(b.split("]")[0])
        if k in FAILS["audit"]:
            out.append({"key": ["audit", k], "trace": b[b.index("<think>") :].strip()})
    assert len(out) == 99 and len({tuple(x["key"]) for x in out}) == 99 and all("<answer>" in x["trace"] for x in out)
    return out


def load(path: Path) -> dict:
    return {tuple(d["key"]): d for d in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def run(items: list[dict], path: Path, ap: dict, stop_usd: float, sender=P.call) -> str | None:
    """Send what is missing; append every reply. Returns the reason if it stopped at a checkpoint or on an error."""
    if ap["model"] == P.ARMS["B"]["model"]:
        return "the screen model must not be the teacher"
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return "OPENROUTER_API_KEY is not set; nothing sent"
    done = load(path)
    todo = [it for it in items if tuple(it["key"]) not in done]
    st = {"spent": sum(d["cost"] for d in done.values()), "stop": None, "n": len(done), "bad": sum(d["reply"] is None for d in done.values()), "next": 0.0}
    lock, gap = threading.Lock(), 60.0 / ap["rpm"]
    print(f"{ap['model']} via {ap['tag']}: {len(todo)} to send, {len(done)} done, billed ${st['spent']:.4f}, checkpoint ${stop_usd:.2f}", flush=True)

    def one(it):
        with lock:
            if not st["stop"] and st["spent"] >= stop_usd:
                st["stop"] = f"billed ${st['spent']:.3f}, checkpoint ${stop_usd:.2f}: ask the owner"
            if st["stop"]:
                return
            slot = max(time.time(), st["next"])
            st["next"] = slot + gap
        time.sleep(max(0.0, slot - time.time()))
        for attempt in range(5):
            resp = sender(request(ap["model"], ap["tag"], it["trace"]), key)
            if resp.get("error") is None and resp.get("choices"):
                break
            time.sleep(min(60, 5 * 2**attempt))
        else:
            with lock:
                st["stop"] = st["stop"] or f"errors on one call after 5 tries: {str(resp.get('error'))[:200]}"
            return
        u, reply = resp.get("usage") or {}, parse(resp["choices"][0]["message"].get("content") or "")
        with lock:
            st["spent"] += u.get("cost", 0.0) or 0.0
            st["n"] += 1
            st["bad"] += reply is None
            with open(path, "a") as f:
                f.write(json.dumps({"key": it["key"], "reply": reply, "cost": u.get("cost", 0.0) or 0.0, "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "model": resp.get("model"), "provider": resp.get("provider")}) + "\n")
            if st["n"] >= 50 and st["bad"] > 0.05 * st["n"]:
                st["stop"] = st["stop"] or f"{st['bad']} of {st['n']} replies do not follow the schema"

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, todo))
    print(f"billed ${st['spent']:.4f}; replies {st['n']}, not usable JSON {st['bad']}" + (f"; STOPPED: {st['stop']}" if st["stop"] else ""))
    return st["stop"]


def approval() -> dict | None:
    if not APPROVAL.exists():
        print("no approval file: the owner has not approved a model, a provider and a cost. Nothing sent.")
        return None
    return json.loads(APPROVAL.read_text())


def validate() -> int:
    ap = approval()
    if not ap:
        return 1
    items = validation_items()
    if run(items, VAL, ap, ap["validate_usd"]):
        return 2
    rep = load(VAL)
    res = {tuple(it["key"]): check(it["trace"], rep[tuple(it["key"])]["reply"]) for it in items}
    fails = {(k, n) for k, v in FAILS.items() for n in v}
    other = {(k, n) for k, v in OTHER.items() for n in v}
    hit = {k for k, r in res.items() if flagged(r)}
    passes = set(res) - fails - other
    print(f"known relation or contradiction failures flagged: {len(hit & fails)} of {len(fails)} ({len(hit & fails) / len(fails):.0%}; need {NEED_RECALL:.0%}); missed {sorted(fails - hit)}")
    print(f"passing traces flagged: {len(hit & passes)} of {len(passes)} {sorted(hit & passes)}; other failures flagged: {sorted(hit & other)}; not usable: {sorted(k for k, r in res.items() if not r['usable'])}")
    sent = {}
    for k in sorted(hit):
        for c in res[k]["false"] + res[k]["contradiction"]:
            sent.setdefault((k, c["quote"]), []).append({x: y for x, y in c.items() if x != "quote"})
    pool = sorted(sent.items())
    random.Random(7900).shuffle(pool)
    print(f"distinct flagged sentences: {len(pool)}; to read by hand: {min(N_READ, len(pool))}")
    for n, ((k, q), cs) in enumerate(pool[:N_READ], 1):
        print(f"[{n}] {k[0]} [{k[1]}] {cs}\n    {q}")
    VAL_RESULT.write_text(json.dumps({"model": ap["model"], "tag": ap["tag"], "recall": len(hit & fails) / len(fails), "read": min(N_READ, len(pool)), "use": None}) + "\n")
    return 0


def precision(real: int) -> int:
    d = json.loads(VAL_RESULT.read_text())
    d["real"] = real
    d["use"] = d["recall"] >= NEED_RECALL and d["read"] > 0 and real / d["read"] >= NEED_PRECISION
    VAL_RESULT.write_text(json.dumps(d) + "\n")
    print(f"recall {d['recall']:.0%}, precision {real} of {d['read']}: use rule {'MET' if d['use'] else 'NOT MET, the screen is not used'}")
    return 0


def screen(everything: bool) -> int:
    import m5_v22 as W
    import m5_v23 as S

    ap = approval()
    val = json.loads(VAL_RESULT.read_text()) if VAL_RESULT.exists() else {}
    if not ap or ap.get("screen_usd") is None or not val.get("use") or (val["model"], val["tag"]) != (ap["model"], ap["tag"]):
        print("the full screen needs its own approved cost, and a validation that met the use rule with the same model and provider. Nothing sent.")
        return 1
    _, _, js = W.calls()
    if everything:
        return 2 if run([{"key": [r["id"], r["sample"]], "trace": j["trace"]} for r, j in js if j["kept_v2"]], SCREEN, ap, ap["screen_usd"]) else 0
    rank = S.ranked(js)
    while True:  # each round: the next unscreened traces of every prompt that still has fewer than two clean ones
        rep, todo = load(SCREEN), []
        for i, xs in rank.items():
            ok, wait = 0, []
            for r, j in xs:
                d = rep.get((i, r["sample"]))
                if d is None:
                    wait.append({"key": [i, r["sample"]], "trace": j["trace"]})
                else:
                    ok += not flagged(check(j["trace"], d["reply"]))
                if ok + len(wait) >= 2:
                    break
            todo += wait
        if not todo:
            return 0
        if run(todo, SCREEN, ap, ap["screen_usd"]):
            return 2


def report_screen() -> int:
    import m5_v2 as V
    import m5_v22 as W
    import m5_v23 as S

    rows, _, js = W.calls()
    rep = load(SCREEN)
    rank0 = S.ranked(js)
    n = collections.Counter()
    for r, j in js:
        d = rep.get((r["id"], r["sample"]))
        if j["kept"] and d is not None:
            c = check(j["trace"], d["reply"])
            n.update(screened=1, unusable=not c["usable"], false_relation=bool(c["false"]), contradiction=bool(c["contradiction"]), rejected=flagged(c))
            j["kept"] = not flagged(c)
    per = S.select(S.ranked(js))
    missing = [(r["id"], r["sample"]) for xs in per.values() for r, _ in xs if (r["id"], r["sample"]) not in rep]
    if missing:
        print(f"{len(missing)} selected traces are not screened yet; run --screen first")
        return 1
    print(dict(n))
    ok = W.gates(rows, per, V.F.parent_flags(rows), print)
    lost = sorted(set(rank0) - set(per))
    (OUT / "extract_no_clean_trace.tsv").write_text("id\n" + "".join(f"{i}\n" for i in lost))
    print(f"prompts left without a clean trace: {len(lost)} (list: outputs/m5_v2/extract_no_clean_trace.tsv, local)")
    if not ok:
        costs = [json.loads(line)["cost"] for line in (OUT / "arm_B.jsonl").read_text().splitlines()]
        print(f"a gate fails: STOP. 8 more samples each with the unchanged arm B prompt: {8 * len(lost)} calls, about ${8 * len(lost) * sum(costs) / len(costs):.3f} at the measured ${sum(costs) / len(costs):.6f} per call, plus screening them. Ask the owner.")
    return 0


def estimate() -> int:
    """Token counts with the local Qwen tokenizer (a proxy for other tokenizers). Reply size from a mock reply built with the D77 reader."""
    import statistics as st

    import m5_v22 as W
    import m5_v23 as S

    tok = P.tokenizer()
    size = lambda s: len(tok.encode(s))  # noqa: E731
    fixed = size(PROMPT) + size(json.dumps(SCHEMA["schema"])) + 20
    _, _, js = W.calls()
    v2 = [(r, j) for r, j in js if j["kept_v2"]]

    def mock(j):
        th = W.V.think_of(j["trace"])
        ids = sorted({R.norm_id(m.group(0)) for m in R._ID_RE.finditer(th)})
        cl = [{"quote": s, "relation_word": "more specific child", "lower": ids[0] if ids else UNKNOWN, "lower_source": "stated", "upper": UNKNOWN, "upper_source": "unknown", "negated": False} for s in R._SENT.split(th) if W.Q.REL_WORD.search(s)]
        return json.dumps({"claims": cl, "candidates": [{"id": i, "detail_in_text": "not_stated", "quote": th[:120]} for i in ids], "final_answer": "CWE-000"})

    rng = random.Random(1)
    smp = rng.sample(v2, 800)
    t_in, t_out = st.mean(size(j["trace"]) for _, j in smp), st.mean(size(mock(j)) for _, j in smp)
    val = validation_items()
    v_in, v_out = st.mean(size(x["trace"]) for x in val), st.mean(size(mock(x)) for x in val)
    rank = S.ranked(js)
    first = sum(min(2, len(xs)) for xs in rank.values())
    print(json.dumps({"fixed_input": fixed, "trace_in": round(t_in), "mock_out": round(t_out), "val_trace_in": round(v_in), "val_mock_out": round(v_out), "kept_v2": len(v2), "kept_after_d76": sum(j["kept"] for _, j in js), "distinct_ranked": sum(map(len, rank.values())), "first_two_per_prompt": first, "prompts": len(rank)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("estimate", "validate", "screen", "all", "report-screen"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--precision", type=int)
    a = ap.parse_args()
    if a.precision is not None:
        return precision(a.precision)
    for on, f in ((a.estimate, estimate), (a.validate, validate), (a.screen, lambda: screen(a.all)), (a.report_screen, report_screen)):
        if on:
            return f()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
