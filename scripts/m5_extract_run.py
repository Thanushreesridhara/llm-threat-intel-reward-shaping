"""D80: unattended run of the D79 screen (step A) and, only if a coverage gate fails, one fallback round (step B). Rule: docs/m5_extract_amendment.md.

  m5_extract_run.py --first 20   send the first 20 calls of the screen and check that every reply parses
  m5_extract_run.py --run        A, gates, then B once if a gate fails, gates again; resumable, same command to continue
  m5_extract_run.py --report     the numbers from the saved replies; sends nothing
  m5_extract_run.py --export     fresh 30 (v6) and the 100-trace audit file, only if all gates pass; sends nothing

The check, prompt and reply parser are imported from m5_extract.py (hash in D79) and are not changed here. One checkpoint covers A and B.
Every raw reply is appended when it arrives. No credit (HTTP 402) and network errors: wait and try again. Any other error: stop.
"""

# ruff: noqa: E501
import argparse
import collections
import contextlib
import fcntl
import hashlib
import json
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_extract as E  # noqa: E402
import m5_pilot as P  # noqa: E402
import m5_v2 as V  # noqa: E402
import m5_v21 as D76  # noqa: E402
import m5_v22 as W  # noqa: E402
import m5_v23 as S  # noqa: E402

M = V.M
OUT = E.OUT
RAW = OUT / "extract_screen_raw.jsonl"
NEW = OUT / "arm_B_fallback.jsonl"  # samples 0 to 7 in the file are samples 8 to 15 of the prompt: same seed formula, offset 208
NEEDY = OUT / "fallback_prompts.json"  # fixed when B starts, so a restart cannot open a second round
FIRST_OK = OUT / "extract_first20_ok.txt"
CAND = OUT / "traces_candidate_v24.jsonl"
V6, V6_KEY, AUDIT = OUT / "independent_read_30_v6.txt", OUT / "independent_read_30_v6_key.tsv", OUT / "audit100_v24.txt"
LIMIT_USD = 25.0
TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529, -1}
LABELS = W.LABELS


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def mend(path: Path):
    """A crash can leave half a line at the end: drop it, that call is sent again."""
    if path.exists() and (b := path.read_bytes()) and not b.endswith(b"\n"):
        path.write_bytes(b[: b.rfind(b"\n") + 1])
        say(f"dropped a half-written last line of {path.name}")


def spent() -> tuple[float, float]:
    return sum(d["cost"] for d in lines(E.SCREEN)), sum(d["cost"] for d in lines(NEW))


_raw_lock, _sent = threading.Lock(), [0]


def saving_sender(body: dict, key: str) -> dict:
    resp = P.call(body, key)
    with _raw_lock:
        with open(RAW, "a") as f:
            f.write(json.dumps({"trace_sha256": hashlib.sha256(body["messages"][1]["content"].encode()).hexdigest(), "response": resp}) + "\n")
        _sent[0] += resp.get("error") is None
        if _sent[0] % 100 == 0 and resp.get("error") is None:
            say(f"{_sent[0]} replies in this session")
    return resp


def code_of(reason: str) -> int | None:
    m = re.search(r"'(?:status|code)': '?(-?\d+)", reason)
    return int(m.group(1)) if m else None


def patient(step, progress) -> str | None:
    """Repeat step() (None when done, else the reason it stopped) through missing credit and network trouble. Other reasons are returned."""
    idle, before = 0, progress()
    while (why := step()) is not None:
        code = code_of(why)
        if "ask the owner" in why or "pause line" in why or "schema" in why or "format-valid" in why or not (code == 402 or code in TRANSIENT or "error rate" in why or why.endswith(": None")):
            return why
        idle = 0 if progress() > before else idle + 1
        before = progress()
        if idle > (288 if code == 402 else 30):
            return why
        say(("NO CREDIT on the OpenRouter account (HTTP 402); trying again in 5 minutes" if code == 402 else "network or provider trouble; trying again in 2 minutes") + f": {why[:160]}")
        time.sleep(300 if code == 402 else 120)
    return None


def fallback_calls(by: dict) -> list:
    js = V.rescore2(NEW, by)
    for r, j in js:
        j["sc"] = D76.single_id_claims(V.think_of(j["trace"]), V.chosen_id(j["trace"], by[r["id"]]["family"]))
        j["sc_false"] = [c for c in j["sc"] if c["false"]]
        r["sample"] += 8
    return js


def calls(with_new: bool):
    """W.calls() on the 8 old samples, plus the 8 new ones of the fallback prompts; the same filters for both."""
    base = W.scored
    try:
        if with_new:
            rows, by, js = base()
            js = js + fallback_calls(by)
            W.scored = lambda: (rows, by, js)
        return W.calls()
    finally:
        W.scored = base


def todo_of(rank: dict, rep: dict) -> list[dict]:
    """As in m5_extract.screen: the next unscreened traces of every prompt with fewer than two clean ones."""
    todo = []
    for i, xs in rank.items():
        ok, wait = 0, []
        for r, j in xs:
            d = rep.get((i, r["sample"]))
            if d is None:
                wait.append({"key": [i, r["sample"]], "trace": j["trace"]})
            else:
                ok += not E.flagged(E.check(j["trace"], d["reply"]))
            if ok + len(wait) >= 2:
                break
        todo += wait
    return todo


def approval() -> dict | None:
    ap, val = E.approval(), json.loads(E.VAL_RESULT.read_text())
    if not ap or ap.get("screen_usd") != LIMIT_USD or not val.get("use") or (val["model"], val["tag"]) != (ap["model"], ap["tag"]):
        print("no approval for the full screen; nothing sent")
        return None
    return ap


def screen(js, ap: dict, first: int | None = None) -> str | None:
    rank = S.ranked(js)
    while todo := todo_of(rank, E.load(E.SCREEN)):
        why = E.run(todo[:first], E.SCREEN, ap, LIMIT_USD - spent()[1], sender=saving_sender)
        if why or first:
            return why
    return None


def teach(rows) -> str | None:
    ids = set(json.loads(NEEDY.read_text()))
    M.SAMPLES, M.SEED_OFF = 8, 208
    (OUT / "PAUSED.txt").unlink(missing_ok=True)
    rc = M.send("B", [r for r in rows if r["id"] in ids], NEW, "fallback arm B x8", rpm=100.0, stop_usd=LIMIT_USD - spent()[0], watch=True)
    return None if rc == 0 else (OUT / "PAUSED.txt").read_text() if (OUT / "PAUSED.txt").exists() else "teacher run refused"


def finish(js, by, emit=None) -> dict:
    """Apply the screen to the kept calls. A kept call that was not needed (its prompt already had two clean traces ranked before it) is left out."""
    rep, n = E.load(E.SCREEN), collections.Counter()
    for r, j in js:
        j["why"] = None
        d = rep.get((r["id"], r["sample"]))
        if not j["kept"]:
            continue
        if d is None:
            j["kept"] = False
            continue
        c = E.check(j["trace"], d["reply"])
        part = "new" if r["sample"] >= 8 else "old"
        childless = [x for x in c["false"] if x["lower"] is None]
        j["why"] = None if not E.flagged(c) else "contradiction" if not c["false"] else "'parent' with no children only" if len(childless) == len(c["false"]) and not c["contradiction"] else "false relation" if not c["contradiction"] else "false relation and contradiction"
        j["unusable"] = not c["usable"]
        n.update({(part, "screened"): 1, (part, "reply not usable, not flagged"): not c["usable"], (part, "reply not JSON"): d["reply"] is None})
        if j["why"]:
            n[(part, "removed: " + j["why"])] += 1
        j["kept"] = not E.flagged(c)
    if emit:
        for part in ("old", "new"):
            if n[(part, "screened")]:
                emit(f"  {part} samples: " + "; ".join(f"{k[1]} {v}" for k, v in sorted(n.items()) if k[0] == part))
    return S.select(S.ranked(js))


def report(with_new: bool, title: str) -> bool:
    out = []
    emit = lambda *x: (out.append(" ".join(map(str, x))), print(*x, flush=True))  # noqa: E731
    rows, by, js = calls(with_new)
    pf = V.F.parent_flags(rows)
    before = S.select(S.ranked([(r, j) for r, j in js if r["sample"] < 8]))
    old_keys = {(r["id"], r["sample"]) for xs in before.values() for r, _ in xs}
    left = todo_of(S.ranked(js), E.load(E.SCREEN))
    emit(f"\n=== {title}")
    if left:
        emit(f"NOT FINISHED: {len(left)} calls still to screen")
        return False
    if with_new:
        new = [(r, j) for r, j in js if r["sample"] >= 8]
        steps = (("sent", lambda j: True), ("format, valid ID, exact label, length", lambda j: j["format"] and j["valid_id"] and j["exact"] and j["short"] and not j["length_finish"]), ("D72 rules", lambda j: j["kept_d72"]),
                 ("D73 rules", lambda j: j["kept_r1"]), ("D74 hard filters", lambda j: j["kept_v2"]), ("D76", lambda j: j["kept"]))
        emit("new samples left after each filter: " + "; ".join(f"{name} {sum(bool(f(j)) for _, j in new)}" for name, f in steps))
    per = finish(js, by, emit)
    why = collections.Counter(j["why"] or "replaced, not flagged" for r, j in js if (r["id"], r["sample"]) in old_keys and not j["kept"])
    emit(f"v2.3 traces removed by the screen: {sum(why.values())} of {len(old_keys)}: {dict(why)}")
    keys = {(r["id"], r["sample"]) for xs in per.values() for r, _ in xs}
    lost = sorted(set(before) - set(per))
    emit(f"v2.4: {len(keys)} traces for {len(per)} prompts ({sum(len(x) == 2 for x in per.values())} with two); v2.3 prompts without a trace now: {len(lost)} (NVD {sum(by[i]['family'] == 'cwe' for i in lost)}, ATT&CK {sum(by[i]['family'] == 'attack' for i in lost)})")
    if with_new:
        got = {i for i, s in keys if s >= 8}
        emit(f"fallback prompts {len(json.loads(NEEDY.read_text()))}; with a trace from the new samples: {len(got)} (NVD {sum(by[i]['family'] == 'cwe' for i in got)}, ATT&CK {sum(by[i]['family'] == 'attack' for i in got)}), {sum(s >= 8 for _, s in keys)} traces")
    sel = [j for xs in per.values() for _, j in xs]
    emit(f"selected traces whose screen reply was not usable (not checked): {sum(bool(j['unusable']) for j in sel)}; still flagged by D77 but cleared by the screen: {sum(bool(j['mc_false']) for j in sel)}")
    ok = W.gates(rows, per, pf, emit)
    st = V.coverage(rows, per, pf)
    old = {}
    for name, f in (("v2", "sft_traces_v2.jsonl"), ("v2.3", "traces_candidate_v23.jsonl")):
        d = collections.defaultdict(list)
        for t in lines(OUT / f):
            d[t["id"]].append(t)
        old[name] = V.coverage(rows, d, pf)
    for k in LABELS:
        emit(f"  {k}: v2.4 {st[k][1]}/{st[k][0]} ({100 * st[k][1] / st[k][0]:.1f}%, {st[k][2]} traces); " + "; ".join(f"{n} {s[k][1]} ({100 * s[k][1] / s[k][0]:.1f}%, {s[k][2]} traces)" for n, s in old.items()))
    a, b = spent()
    emit(f"billed: screen ${a:.4f} for {len(E.load(E.SCREEN))} calls, new samples ${b:.4f} for {len(lines(NEW))} calls, together ${a + b:.4f}")
    emit("GATES: " + ("ALL PASS" if ok else "NOT ALL PASS"))
    CAND.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in S.records(per, "v2.4")))
    (OUT / "gates_v24.txt").write_text("pass\n" if ok else "fail\n")
    (OUT / f"score_report_v24_{'B' if with_new else 'A'}.txt").write_text("\n".join(out) + "\n")
    if not with_new and not NEEDY.exists() and not ok:
        NEEDY.write_text(json.dumps(sorted({r["id"] for r in rows} - set(per))))
    return ok


@contextlib.contextmanager
def alone():
    with open(OUT / "extract_run.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second copy fails here
        for p in (E.SCREEN, RAW, NEW):
            mend(p)
        yield


def first(n: int) -> int:
    ap = approval()
    if not ap:
        return 1
    with alone():
        _, _, js = calls(False)
        began = time.time()
        need = n - len(E.load(E.SCREEN))
        why = screen(js, ap, need) if need > 0 else None
        rep = lines(E.SCREEN)[:n]
        good = sum(d["reply"] is not None for d in rep)
        todo = len(todo_of(S.ranked(js), E.load(E.SCREEN)))
        print(f"{good} of {len(rep)} replies parse; {time.time() - began:.0f} s; billed ${spent()[0]:.4f}; stopped: {why}; still to send in the first round: {todo}")
        if good == n:
            FIRST_OK.write_text("ok\n")
            return 0
    return 2


def run() -> int:
    ap = approval()
    if not ap or not FIRST_OK.exists():
        print("run --first 20 first")
        return 1
    with alone():
        done = lambda: len(E.load(E.SCREEN)) + len(lines(NEW))  # noqa: E731
        if not NEEDY.exists():
            say("step A")
            rows, _, js = calls(False)
            if why := patient(lambda: screen(js, ap), done):
                say(f"STOPPED in step A: {why}")
                return 2
            if report(False, "after step A"):
                say("FINISHED: all gates pass after step A; no fallback")
                return 0
        ids = json.loads(NEEDY.read_text())
        say(f"step B: one round, 8 new samples for {len(ids)} prompts")
        rows = M.all_rows()
        if why := patient(lambda: teach(rows), done):
            say(f"STOPPED in step B, teacher: {why}")
            return 2
        _, _, js = calls(True)
        if why := patient(lambda: screen(js, ap), done):
            say(f"STOPPED in step B, screen: {why}")
            return 2
        ok = report(True, "after step B")
        say("FINISHED: " + ("all gates pass" if ok else "a gate still fails; no second round"))
        return 0 if ok else 3


# ---- after the gates ----
def spent_prompts(rows: dict) -> set:
    """Every prompt in an earlier read, audit, validation or unused file, and the 200 pilot prompts (some were read by hand)."""
    full, out = V.ROOT / "outputs/m5_full", {r["id"] for r in json.loads((P.OUT / "prompts.json").read_text())}
    print(f"excluded: pilot {len(out)} prompts")
    for f in sorted([*full.glob("independent_read_*key.tsv"), *OUT.glob("independent_read_*key.tsv")]):
        if f == V6_KEY:
            continue
        head, *body = f.read_text().splitlines()
        got = {x.split("\t")[head.split("\t").index("id")] for x in body}
        print(f"excluded: {f.name} {len(got)} prompts")
        out |= got
    for f in sorted([*full.glob("audit100*.txt"), *OUT.glob("audit100*.txt")]):
        if f == AUDIT:
            continue
        got = {m.group(1) for m in re.finditer(r"^=== \[\d+\] (\S+) stratum", f.read_text(), re.M)}
        print(f"excluded: {f.name} {len(got)} prompts")
        out |= got
    assert out <= set(rows), "an excluded ID is not an SFT-pool prompt"
    return out


def draw(traces, rows, pf, spent_ids, v1_prompts):
    """(30 for the owner, 100 for the audit): one trace per prompt, no prompt twice, none from an earlier file."""
    free = collections.defaultdict(list)
    for t in traces:
        if t["id"] not in spent_ids:
            free[t["id"]].append(t)
    rng, pick = random.Random(790601), []
    for fam, k in (("attack", 17), ("cwe", 13)):
        pick += [rng.choice(free[i]) for i in rng.sample(sorted(i for i in free if rows[i]["family"] == fam), k)]
    rng.shuffle(pick)
    used, rng, audit = {t["id"] for t in pick}, random.Random(790602), []
    n_label = collections.Counter(r["gold"] for r in rows.values())
    for name, k, f in (("recovered", 34, lambda i: i not in v1_prompts), ("rare-label", 33, lambda i: n_label[rows[i]["gold"]] <= 5), ("parent-level", 33, lambda i: pf[rows[i]["gold"]]), ("random", 100, lambda i: True)):
        pool = sorted(i for i in free if i not in used and f(i))
        for i in rng.sample(pool, min(k, len(pool), 100 - len(audit))):
            used.add(i)
            audit.append((name, rng.choice(free[i])))
    rng.shuffle(audit)
    return pick, audit


def export() -> int:
    if (OUT / "gates_v24.txt").read_text().strip() != "pass" or V6.exists() or AUDIT.exists():
        print("the gates did not pass, or the files exist; nothing exported")
        return 1
    if subprocess.run(["git", "status", "--porcelain", "docs", "scripts"], cwd=V.ROOT, capture_output=True, text=True, check=True).stdout.strip():
        print("rules or code are not committed; nothing exported")
        return 1
    rows = {r["id"]: r for r in M.all_rows()}
    pf = V.F.parent_flags(list(rows.values()))
    old = spent_prompts(rows)
    pick, audit = draw(lines(CAND), rows, pf, old, {t["id"] for t in lines(V.F.FROZEN)})
    V6.write_text("\n----------------------------------------\n".join(f"[{n}]\nDescription:\n{rows[t['id']]['text'].strip()}\n\nResponse:\n{t['trace']}\n" for n, t in enumerate(pick, 1)))
    V6_KEY.write_text("number\tid\tsample\n" + "".join(f"{n}\t{t['id']}\t{t['sample']}\n" for n, t in enumerate(pick, 1)))
    AUDIT.write_text("\n".join(f"=== [{n}] {t['id']} stratum {s} family {rows[t['id']]['family']} gold {rows[t['id']]['gold']} parent-level {pf[rows[t['id']]['gold']]} sample {t['sample']} think_tokens {t['think_tokens']}\nTEXT: {rows[t['id']]['text'][:900]}\n{t['trace']}\n" for n, (s, t) in enumerate(audit, 1)))
    a, b = {t["id"] for t in pick}, {t["id"] for _, t in audit}
    print(f"v6: {len(pick)} traces, {len(a)} prompts, from the fallback {sum(t['sample'] >= 8 for t in pick)}; audit: {len(audit)} traces, {len(b)} prompts, strata {dict(collections.Counter(s for s, _ in audit))}, families {dict(collections.Counter(rows[i]['family'] for i in b))}, from the fallback {sum(t['sample'] >= 8 for _, t in audit)}")
    print(f"overlap v6 and audit {len(a & b)}; with {len(old)} earlier prompts {len((a | b) & old)}; item IDs in the v6 text {sum(i in V6.read_text() for i in a)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", type=int)
    for f in ("run", "report", "export"):
        ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    if a.first:
        return first(a.first)
    if a.run:
        return run()
    if a.report:
        return 0 if report(NEEDY.exists(), "after step " + ("B" if NEEDY.exists() else "A")) else 3
    if a.export:
        return export()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
