"""D82: the final M5 data round, teacher traces without hierarchy talk. Rule: docs/m5_v3_rule.md. Local outputs only (outputs/m5_v3).

  m5_v3.py --draw     draw the 200 pilot prompts; sends nothing
  m5_v3.py --pilot    400 teacher calls, then the kept-rate rule and the file for the hand read
  m5_v3.py --grade    apply the hand-read limits to pilot_read40_grades.json and write the pilot result
  m5_v3.py --full     16,000 teacher calls, only after a passed pilot; resumable, same command to continue; then the report
  m5_v3.py --report   filters, selection, gates and the screen estimate from the saved replies; sends nothing

--pilot and --full refuse to send unless the rule and this file are committed. One checkpoint (USD 3) covers both. Only SFT-pool prompts are sent, no
label. The key comes from the environment and is never printed.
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
import statistics as st
import subprocess
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_extract_run as X  # noqa: E402
import m5_pilot as P  # noqa: E402
import m5_rules as R  # noqa: E402
import m5_v2 as V  # noqa: E402
import m5_v21 as D76  # noqa: E402
import m5_v22 as W  # noqa: E402
import m5_v23 as S  # noqa: E402

from ctirl.data import prompts as pr  # noqa: E402

M, ROOT, OLD = V.M, V.ROOT, V.OUT
OUT = ROOT / "outputs/m5_v3"
PROMPTS, PILOT, FULL = OUT / "pilot_prompts.json", OUT / "pilot.jsonl", OUT / "full.jsonl"
READ, GRADES, RATE, RESULT = OUT / "pilot_read40.txt", OUT / "pilot_read40_grades.json", OUT / "pilot_rate.json", OUT / "pilot_result.json"
CAND = OUT / "traces_candidate_v3.jsonl"
LIMIT_USD, MAX_DROP, MAX_FOLLOWS, MAX_GROUND_REL = 3.0, 5.0, 2, 2
RULE_FILES = ["docs/m5_v3_rule.md", "scripts/m5_v3.py"]

COMMON = "Reason only from the given text and use only terms that appear in it. Do not mention these instructions or any reference answer. "
THINK = (
    "In the think block: (1) quote the words in the description that matter; (2) name the chosen ID and at most one alternative; (3) say which stated "
    "detail matches, or which detail the text lacks. Choose an ID if the text states the detail that defines it. Never say how IDs relate to each other. "
    "These terms are banned in the think block, even where the task message uses them: parent, child, broader, narrower, more specific, more general, "
    "sub-technique, descendant, sibling. At most 200 words."
)
SYSTEM = (
    "You write the model solution for a cybersecurity taxonomy-mapping task. " + pr._VERSION + COMMON
    + "Reply in exactly this form and nothing else:\n<think>\nreasoning\n</think>\n<answer>ID</answer>\n" + THINK
)
VERSION = "teacher-nonthink-v3-" + hashlib.sha256((SYSTEM + pr.CWE_TASK + pr.ATTACK_TASK + pr.FORMAT).encode()).hexdigest()[:12]

_H = r"[\s\-\u00ad\u2010-\u2015\u2212]*"  # any hyphen or space inside a term
BANNED = re.compile(rf"(?<![A-Za-z])(?:(?:grand)?parents?|(?:grand)?child(?:ren|less)?|broader|narrower|more{_H}specific(?:ally)?|more{_H}general(?:ly)?|sub{_H}techniques?|descend[ae]nts?|siblings?)(?![A-Za-z])", re.I)
SOFT = re.compile(r"\b(?:generic|general|subtypes?|variants?|category|base|subset|less specific|falls? under|types? of)\b", re.I)


def banned(text: str) -> list[str]:
    return [m.group(0).lower() for m in BANNED.finditer(re.sub(r"[*`]", "", text))]


def only_quoted(trace: str, description: str) -> bool:
    """Information only: every banned term sits in a pinned name or in words that the description has too."""
    t = re.sub(r"[*`]", "", trace)
    spots = []
    for n in {n for ns in R.ontology()[0].values() for n in ns if BANNED.search(n)}:
        spots += [m.span() for m in re.finditer(re.escape(n), t, re.I)]
    for m in BANNED.finditer(description):  # the term with the next word, as in "parent process"
        near = re.match(r"\W*\w*", description[m.end() :]).group(0)
        spots += [x.span() for x in re.finditer(re.escape(m.group(0) + near), t, re.I)]
    return all(any(a <= m.start() and m.end() <= b for a, b in spots) for m in BANNED.finditer(t))


@contextlib.contextmanager
def new_prompt():
    """The teacher sees SYSTEM, and the copy rule compares with SYSTEM. Put back afterwards, so older traces are always scored with their own prompt."""
    keep = P.TEACHER_SYSTEM_NONTHINK, pr.TEACHER_SYSTEM_NONTHINK, P.PROMPT_SET
    P.TEACHER_SYSTEM_NONTHINK = pr.TEACHER_SYSTEM_NONTHINK = SYSTEM
    P.PROMPT_SET = "v3"  # its own entry in the n-gram cache
    try:
        yield
    finally:
        P.TEACHER_SYSTEM_NONTHINK, pr.TEACHER_SYSTEM_NONTHINK, P.PROMPT_SET = keep


def score_calls(path: Path, by: dict, with_ban: bool) -> list:
    """D68 to D76 on every call of a file (j['kept']), plus the banned terms if asked."""
    js = V.rescore2(path, by)
    for r, j in js:
        fam = by[r["id"]]["family"]
        j["kept_v2"] = j["kept"]
        j["sc_false"] = [c for c in D76.single_id_claims(V.think_of(j["trace"]), V.chosen_id(j["trace"], fam)) if c["false"]] if j["kept"] else []
        j["kept_d76"] = j["kept"] and not j["sc_false"]
        j["banned"] = banned(j["trace"]) if with_ban else []
        j["kept"] = j["kept_d76"] and not j["banned"]
        j["mc"] = W.Q.multi_id_claims(V.think_of(j["trace"]), V.chosen_id(j["trace"], fam)) if j["kept"] else None
        j["mc_false"] = [c for c in j["mc"]["claims"] if c["false"]] if j["mc"] else []
    return js


STEPS = (("sent", lambda j: True), ("format, valid ID, exact label, length", lambda j: j["format"] and j["valid_id"] and j["exact"] and j["short"] and not j["length_finish"]), ("D68 leakage and D72", lambda j: j["kept_d72"]),
         ("D73", lambda j: j["kept_r1"]), ("D74", lambda j: j["kept_v2"]), ("D76", lambda j: j["kept_d76"]), ("banned terms", lambda j: j["kept"]))


def filter_table(js, by, emit):
    emit("calls left after each filter: " + "; ".join(f"{n} {sum(bool(f(j)) for _, j in js)}" for n, f in STEPS))
    hit = [(r, j) for r, j in js if j["banned"]]
    out = [(r, j) for r, j in js if j["kept_d76"] and j["banned"]]
    emit(f"banned term in {len(hit)} of {len(js)} calls ({100 * len(hit) / len(js):.1f}%); removed only by it: {len(out)}, of them the term is only in a quote or a pinned name: {sum(only_quoted(j['trace'], by[r['id']]['text']) for r, j in out)}")
    emit("  terms (calls): " + ", ".join(f"{k} {v}" for k, v in collections.Counter(w for _, j in hit for w in set(j["banned"])).most_common(12)))


def ids_named(trace: str) -> set:
    return {R.norm_id(m.group(0)) for m in R._ID_RE.finditer(trace)}


def info(js, emit, what: str):
    n = max(len(js), 1)
    emit(f"for information, {what}: more than two IDs {sum(len(ids_named(j['trace'])) > 2 for _, j in js)}, near-synonym that is not banned {sum(bool(SOFT.search(V.think_of(j['trace']))) for _, j in js)}, no span of 4 words from the description {sum(not j['span'] for _, j in js)}, of {len(js)}; mean think tokens {sum(j['think_tokens'] for _, j in js) / n:.0f}")


def excluded(rows: dict) -> set:
    """Every prompt used before: the files of D81, and the D81 files themselves. Only the ID column of the v6 key is read; the v6 text is not opened."""
    head, *body = X.V6_KEY.read_text().splitlines()
    v6 = {x.split("\t")[head.split("\t").index("id")] for x in body}
    aud = {m.group(1) for m in re.finditer(r"^=== \[\d+\] (\S+) stratum", X.AUDIT.read_text(), re.M)}
    assert len(v6) == 30 and len(aud) == 100
    print(f"excluded: v6 {len(v6)}, v2.4 audit {len(aud)}")
    return X.spent_prompts(rows) | v6 | aud


def draw_prompts(rows: list[dict], used: set, seed: int = 820001) -> list[tuple[str, str]]:
    """[(stratum, id)]: the quotas of the D68 pilot (rarest stratum first, at most two prompts per label), then random prompts of the family up to 100."""
    rng, used, out = random.Random(seed), set(used), []
    quota = {"cwe": P.NVD_QUOTA, "attack": {t: 7 for t in P.TACTICS} | {"defense-evasion": 8, "discovery": 8}}
    for fam, key in (("cwe", "roots"), ("attack", "tactics")):
        pool = sorted((r for r in rows if r["family"] == fam), key=lambda r: r["id"])
        labels, got = collections.Counter(), 0
        for s in sorted(quota[fam], key=lambda s: (sum(s in r[key] for r in pool), s)):
            cands = [r for r in pool if s in r[key] and r["id"] not in used]
            rng.shuffle(cands)
            n = 0
            for r in cands:
                if n < quota[fam][s] and labels[r["gold"]] < 2:
                    used.add(r["id"])
                    labels[r["gold"]] += 1
                    out.append((s, r["id"]))
                    n += 1
            got += n
        rest = [r for r in pool if r["id"] not in used]
        for r in rng.sample(rest, 100 - got):
            used.add(r["id"])
            out.append(("fill", r["id"]))
    return out


def draw() -> int:
    if PROMPTS.exists():
        print("the pilot prompts are drawn already; not changed")
        return 1
    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    old = excluded(by)
    pick = draw_prompts(rows, old)
    ids = [i for _, i in pick]
    assert len(set(ids)) == 200 and not set(ids) & old
    PROMPTS.write_text(json.dumps(ids))
    pf = V.F.parent_flags(rows)
    print(f"200 prompts, overlap with {len(old)} earlier ones 0; strata {dict(collections.Counter(s for s, _ in pick))}; labels {len({by[i]['gold'] for i in ids})}; parent-level {sum(pf[by[i]['gold']] for i in ids)}")
    return 0


def committed() -> bool:
    dirty = subprocess.run(["git", "status", "--porcelain", *RULE_FILES], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        print("the rule or the code is not committed; nothing sent:\n" + dirty)
    return not dirty


def cost(path: Path) -> float:
    return sum(d["cost"] for d in X.lines(path))


@contextlib.contextmanager
def alone():
    with open(OUT / "run.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second copy fails here
        for p in (PILOT, FULL):
            X.mend(p)
        yield


def teach(rows: list[dict], path: Path, samples: int, offset: int, label: str) -> str | None:
    """Send what is missing. None when done, else why it stopped. Missing credit and network trouble are waited out."""
    limit = LIMIT_USD - cost(FULL if path == PILOT else PILOT)
    keep = M.OUT, M.SAMPLES, M.SEED_OFF

    def step():
        (OUT / "PAUSED.txt").unlink(missing_ok=True)
        rc = M.send("B", rows, path, label, rpm=100.0, stop_usd=limit, watch=True)
        return None if rc == 0 else (OUT / "PAUSED.txt").read_text() if (OUT / "PAUSED.txt").exists() else "teacher run refused"

    M.OUT, M.SAMPLES, M.SEED_OFF = OUT, samples, offset
    try:
        with new_prompt():
            return X.patient(step, lambda: len(X.lines(path)))
    finally:
        M.OUT, M.SAMPLES, M.SEED_OFF = keep


def pilot() -> int:
    if not committed():
        return 1
    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    ids = json.loads(PROMPTS.read_text())
    with alone():
        if why := teach([by[i] for i in ids], PILOT, 2, 300, "v3 pilot"):
            X.say(f"STOPPED: {why}")
            return 2
    return pilot_rate(rows, by, ids)


def pilot_rate(rows, by, ids) -> int:
    with new_prompt():
        js = score_calls(PILOT, by, True)
    small = OUT / "pilot_baseline.jsonl"
    want = set(ids)
    small.write_text("".join(json.dumps(d) + "\n" for d in X.lines(OLD / "arm_B.jsonl") if d["id"] in want and d["sample"] < 2))
    base = score_calls(small, by, False)
    assert len(js) == len(base) == 400 and {(r["id"], r["sample"]) for r, _ in js} == {(r["id"], r["sample"]) for r, _ in base}
    print(f"pilot: {len(js)} calls, billed ${cost(PILOT):.4f}, prompt {VERSION}; format valid {sum(j['format'] for _, j in js)}, right answer {sum(j['format'] and j['exact'] for _, j in js)}")
    filter_table(js, by, print)
    print("arm B, same prompts, " + "; ".join(f"{n} {sum(bool(f(j)) for _, j in base)}" for n, f in STEPS[:-1]))
    a, b = (100 * sum(j["kept"] for _, j in x) / 400 for x in (js, base))
    rep = X.E.load(X.E.SCREEN)
    fl = sum(j["kept"] and (r["id"], r["sample"]) in rep and X.E.flagged(X.E.check(j["trace"], rep[(r["id"], r["sample"])]["reply"])) for r, j in base)
    ok = b - a <= MAX_DROP + 1e-9
    print(f"KEPT RATE: new {a:.2f}%, v2.4 code filters {b:.2f}%, change {a - b:+.2f} points (allowed drop {MAX_DROP}): {'PASS' if ok else 'FAIL'}; for information, arm B without the {fl} calls the Kimi screen flagged {b - fl / 4:.2f}%")
    pf = V.F.parent_flags(rows)
    for name, f in (("ATT&CK leaf", lambda r: r["family"] == "attack" and not pf[r["gold"]]), ("ATT&CK parent-level", lambda r: r["family"] == "attack" and pf[r["gold"]]), ("CWE leaf", lambda r: r["family"] == "cwe" and not pf[r["gold"]]), ("CWE parent-level", lambda r: r["family"] == "cwe" and pf[r["gold"]])):
        x, y = ([j["kept"] for r, j in z if f(by[r["id"]])] for z in (js, base))
        print(f"  {name}: new {sum(x)}/{len(x)}, arm B {sum(y)}/{len(y)}")
    kept = [(r, j) for r, j in js if j["kept"]]
    info(kept, print, "kept pilot calls")
    RATE.write_text(json.dumps({"new": a, "base": b, "pass": ok}) + "\n")
    if not READ.exists():
        write_read(kept, by, pf)
    return 0 if ok else 3


def write_read(kept, by, pf, seed: int = 820002):
    """40 kept traces, 20 per family, one per prompt, with the pinned names and any quoted words that are not in the description, as an aid."""
    rng, pick = random.Random(seed), []
    for fam in ("cwe", "attack"):
        per = collections.defaultdict(list)
        for r, j in kept:
            if by[r["id"]]["family"] == fam:
                per[r["id"]].append((r, j))
        pick += [rng.choice(per[i]) for i in rng.sample(sorted(per), min(20, len(per)))]
    rng.shuffle(pick)
    flat = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))  # noqa: E731
    out = []
    for n, (r, j) in enumerate(pick, 1):
        row, ans = by[r["id"]], V.chosen_id(j["trace"], by[r["id"]]["family"])
        g = R._node(ans)
        names = []
        for i in sorted(ids_named(j["trace"])):
            under = "" if i == ans or R._node(i) is not g else " UNDER THE ANSWER" if nx.has_path(g, ans, i) else " above the answer" if nx.has_path(g, i, ans) else ""
            names.append(f"{i} = {R.ontology()[0][i][-1]}{under}")
        quotes = [q for q in re.findall(r"[\"\u201c]([^\"\u201c\u201d]{3,300})[\"\u201d]", V.think_of(j["trace"])) if flat(q) not in flat(row["text"])]
        out.append(f"=== [{n}] {row['family']} {'has children' if pf[row['gold']] else 'leaf'}\nPINNED: {'; '.join(names)}\nQUOTES NOT IN THE TEXT: {quotes}\nTEXT: {row['text'].strip()}\n{j['trace']}\n")
    READ.write_text("\n".join(out))
    print(f"hand-read file: {len(pick)} traces, {len({r['id'] for r, _ in pick})} prompts, families {dict(collections.Counter(by[r['id']]['family'] for r, _ in pick))}")


def grade() -> int:
    """pilot_read40_grades.json: {"follows": [numbers that fail], "grounded": [...], "relations": [...], "read": 40}"""
    g, rate = json.loads(GRADES.read_text()), json.loads(RATE.read_text())
    n = len(re.findall(r"^=== \[", READ.read_text(), re.M))
    a, b = len(set(g["follows"])), len(set(g["grounded"]) | set(g["relations"]))
    ok = g["read"] == n == 40 and a <= MAX_FOLLOWS and b <= MAX_GROUND_REL
    print(f"hand read of {g['read']}: answer follows {a} fail (at most {MAX_FOLLOWS}); grounded {len(set(g['grounded']))}, relations {len(set(g['relations']))}, together {b} (at most {MAX_GROUND_REL}): {'PASS' if ok else 'FAIL'}")
    print("PILOT " + ("PASSED" if ok and rate["pass"] else "FAILED: stop, no full run"))
    RESULT.write_text(json.dumps({"rate": rate["pass"], "read": ok, "pass": ok and rate["pass"]}) + "\n")
    return 0


def full() -> int:
    if not committed():
        return 1
    if not RESULT.exists() or json.loads(RESULT.read_text())["pass"] is not True:
        print("the pilot has not passed; nothing sent")
        return 1
    with alone():
        if why := teach(M.all_rows(), FULL, 8, 400, "v3 full"):
            X.say(f"STOPPED: {why}")
            return 2
    X.say("all calls are saved")
    return report()


def names_under(trace: str, answer: str) -> bool:
    """The think block names, by ID or by pinned name, an ID that lies under the answer in the pinned graph."""
    g, th = R._node(answer), V.think_of(trace)
    if g is None:
        return False
    low = th.lower()
    named = ids_named(th) | {i for n, i in R._name_index() if n in low}
    return any(i != answer and R._node(i) is g and nx.has_path(g, answer, i) for i in named)


def report() -> int:
    out = []
    emit = lambda *x: (out.append(" ".join(map(str, x))), print(*x, flush=True))  # noqa: E731
    rows = M.all_rows()
    by, pf = {r["id"]: r for r in rows}, V.F.parent_flags(rows)
    with new_prompt():
        js = score_calls(FULL, by, True)
    n = len(js)
    if n != 16000:
        emit(f"NOT FINISHED: {n} of 16000 calls")
        return 1
    emit(f"v3 full run: {n} calls, prompt {VERSION}; billed ${cost(FULL):.4f}, with the pilot ${cost(FULL) + cost(PILOT):.4f}; format valid {100 * sum(j['format'] for _, j in js) / n:.1f}%, right answer {100 * sum(j['format'] and j['exact'] for _, j in js) / n:.1f}%")
    filter_table(js, by, emit)
    per = S.select(S.ranked(js))
    tr = [dict(t, prompt_version=VERSION) for t in S.records(per, "v3")]
    sel = [x for xs in per.values() for x in xs]
    emit(f"\nselection: {len(tr)} traces for {len(per)} of {len(rows)} prompts ({sum(len(x) == 2 for x in per.values())} with two)")
    info(sel, emit, "selected traces")
    emit(f"selected and flagged by D77: {sum(bool(j['mc_false']) for _, j in sel)}; with a banned term: {sum(bool(banned(j['trace'])) for _, j in sel)}")
    ok = W.gates(rows, per, pf, emit)
    now, old = V.coverage(rows, per, pf), {}
    for name, f in (("v2.4", X.CAND), ("v2", OLD / "sft_traces_v2.jsonl")):
        d = collections.defaultdict(list)
        for t in X.lines(f):
            d[t["id"]].append(t)
        old[name] = V.coverage(rows, d, pf)
        emit(f"prompts with a trace in {name} and none here {len(set(d) - set(per))}, the other way {len(set(per) - set(d))}")
    for k in W.LABELS:
        emit(f"  {k}: v3 {now[k][1]}/{now[k][0]} ({100 * now[k][1] / now[k][0]:.1f}%, {now[k][2]} traces); " + "; ".join(f"{m} {s[k][1]} ({100 * s[k][1] / s[k][0]:.1f}%)" for m, s in old.items()))
    for k in sorted(k for k in now if k.startswith(("tactic", "CWE branch"))):
        emit(f"  {k}: {now[k][1]}/{now[k][0]} (v2.4 {old['v2.4'][k][1]})")
    emit("GATES: " + ("ALL PASS" if ok else "NOT ALL PASS"))
    c = sorted(d["cost"] for d in X.lines(X.E.SCREEN))
    hit = [r["id"] for r, j in sel if names_under(j["trace"], V.chosen_id(j["trace"], by[r["id"]]["family"]))]
    emit(f"\nscreen estimate, nothing sent: {len(hit)} of {len(sel)} selected traces ({len(set(hit))} prompts; NVD {sum(by[i]['family'] == 'cwe' for i in hit)}, ATT&CK {sum(by[i]['family'] == 'attack' for i in hit)}) name an ID under the answer; at the measured ${st.mean(c):.5f} per call about ${len(hit) * st.mean(c):.2f}, at the 90th percentile ${c[int(0.9 * len(c))]:.5f} up to ${len(hit) * c[int(0.9 * len(c))]:.2f}; {len(hit) / 20:.0f} minutes at 20 per minute")
    CAND.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in tr))
    emit(f"candidate file sha256 {hashlib.sha256(CAND.read_bytes()).hexdigest()} (local)")
    (OUT / "gates_v3.txt").write_text("pass\n" if ok else "fail\n")
    (OUT / "score_report_v3.txt").write_text("\n".join(out) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmds = {"draw": draw, "pilot": pilot, "grade": grade, "full": full, "report": report}
    for f in cmds:
        ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f, run in cmds.items():
        if getattr(a, f):
            return run()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
