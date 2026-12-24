"""M5 v2.1 candidate (D76): reject traces with a false single-ID relation claim, then re-select with the unchanged D74 ranking.

Rule text: docs/m5_v21_rule.md. Everything is local (outputs/m5_v2/); nothing here freezes anything.
  m5_v21.py --review N   print N flagged sentences (random, seed 76) for a hand review
  m5_v21.py --apply      apply the rule to the kept v2 calls, re-select, print the gates and the comparison with v2
  m5_v21.py --export30   fresh 30 for the owner's read (only if the gates passed)
"""

# ruff: noqa: E501
import argparse
import random
import re
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_full as M  # noqa: E402
import m5_rules as R  # noqa: E402
import m5_v2 as V  # noqa: E402

OUT = V.OUT
DOWN = r"more specific|narrower|children|child|descendants?|sub-?techniques?|subtypes?|variants?"
_PHRASE = re.compile(rf"\b(?P<down>{DOWN})\b", re.I)  # A1: DOWN claims only
_NEG = re.compile(r"\b(?:not|no|never|nor|neither|without)\b|n't", re.I)
_MARK = r"\s*(?:,\s*)?(?:(?:such as|like|e\.g\.,?|i\.e\.,?|for example|including|named|called)\s*)?\(?\s*(?:(?:the|a|an|CWE|technique|weakness|class|ID)\s+){0,3}"
_BEFORE = r"\s*(?:\([^()]*\))?\s*(?:,\s*)?(?:(?:is|are|as|being|would be)\s+)?(?:(?:a|an|the|broad|broader)\s+)?(?:(?:more specific|narrower|broader|more general)\s+)?"
_ID = R._ID_RE


def _mentions(sentence: str):
    """(start, end, id) for every ID and pinned-name occurrence in the sentence."""
    out = [(m.start(), m.end(), R.norm_id(m.group(0))) for m in _ID.finditer(sentence)]
    low = sentence.lower()
    for name, i in R._name_index():
        if name in low:
            out += [(m.start(), m.end(), i) for m in re.finditer(re.escape(name), low)]
    return out


def single_id_claims(think: str, chosen: str) -> list[dict]:
    """Every single-ID relation claim in the think block, with whether it is false against the pinned graph (docs/m5_v21_rule.md)."""
    anchors0 = ({chosen} if chosen else set()) | {R.norm_id(m.group(0)) for m in _ID.finditer(think)}
    claims = []
    for s in R._SENT.split(think):
        if not _PHRASE.search(s):
            continue
        ments = _mentions(s)
        ids = {i for _, _, i in ments}
        if len(ids) != 1:
            continue
        x = next(iter(ids))
        g = R._node(x)
        if g is None:
            continue
        for m in _PHRASE.finditer(s):
            if _NEG.search(s[max(0, m.start() - 30) : m.start()]):
                continue
            after, before = s[m.end() :], s[: m.start()]
            attached = any(st >= m.end() and re.fullmatch(_MARK, after[: st - m.end()], re.I | re.S) for st, en, _ in ments)  # A1: the ID comes after the phrase
            if not attached:
                continue
            anchors = {a for a in anchors0 if a != x and R._node(a) is g}
            if x == chosen:  # A2: the answer called a child or sub-technique is false only if it has no parent at all
                if not re.fullmatch(r"children|child|descendants?|sub-?techniques?|subtypes?|variants?", m.group(0), re.I):
                    continue
                if re.search(r"\bnone\b|\bhas no\b|\bhave no\b", s, re.I) or re.search(re.escape(x) + r"(?:\s+(?:sub-?techniques|children|variants|subtypes)\b|'s|\u2019s)", s, re.I):  # A3
                    continue
                false = not any(True for _ in g.predecessors(x))
            else:
                false = bool(anchors) and not any(nx.has_path(g, a, x) for a in anchors)
            claims.append({"sentence": s.strip(), "id": x, "dir": "down", "phrase": m.group(0), "false": false, "anchors": sorted(anchors)})
    return claims


def kept_calls():
    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    js = V.rescore2(OUT / "arm_B.jsonl", by)
    for r, j in js:
        j["sc"] = single_id_claims(V.think_of(j["trace"]), V.chosen_id(j["trace"], by[r["id"]]["family"]))
        j["sc_false"] = [c for c in j["sc"] if c["false"]]
    return rows, by, js


def review(n: int) -> int:
    rows, by, js = kept_calls()
    pool = [(r, j) for r, j in js if j["kept"] and j["sc_false"]]
    print(f"kept calls under the v2 rules {sum(j['kept'] for _, j in js)}; flagged by the single-ID rule {len(pool)}; claims checked in kept calls {sum(len(j['sc']) for r, j in js if j['kept'])}")
    rng = random.Random(76)
    rng.shuffle(pool)
    seen, pick = set(), []
    for r, j in pool:
        c = j["sc_false"][0]
        if c["sentence"] in seen:
            continue
        seen.add(c["sentence"])
        pick.append((r, c))
        if len(pick) == n:
            break
    for k, (r, c) in enumerate(pick, 1):
        print(f"[{k}] {by[r['id']]['family']} gold {by[r['id']]['gold']} checked {c['id']} ({c['dir']}: '{c['phrase']}') anchors {c['anchors']}\n    {c['sentence']}")
    return 0


def apply() -> int:
    import collections
    import json

    rows, by, js = kept_calls()
    pf = V.F.parent_flags(rows)
    out = []
    emit = lambda *x: out.append(" ".join(str(i) for i in x))  # noqa: E731
    v2 = [json.loads(line) for line in (OUT / "sft_traces_v2.jsonl").read_text().splitlines()]
    v2_keys = {(t["id"], t["sample"]) for t in v2}
    v2_per = collections.defaultdict(list)
    for t in v2:
        v2_per[t["id"]].append(t)
    kept_v2 = [(r, j) for r, j in js if j["kept"]]
    flagged = [(r, j) for r, j in kept_v2 if j["sc_false"]]
    emit(f"kept calls under the v2 rules {len(kept_v2)}; flagged by the D76 rule (A2) {len(flagged)}; claims checked {sum(len(j['sc']) for _, j in kept_v2)}")
    emit(f"flagged calls by family: NVD {sum(by[r['id']]['family'] == 'cwe' for r, _ in flagged)}, ATT&CK {sum(by[r['id']]['family'] == 'attack' for r, _ in flagged)}")
    for r, j in js:
        j["kept_v2"] = j["kept"]
        j["kept"] = j["kept"] and not j["sc_false"]
    traces, per = V.choose2(js)
    new_keys = {(t["id"], t["sample"]) for t in traces}
    removed = v2_keys - new_keys
    flagged_keys = {(r["id"], r["sample"]) for r, _ in flagged}
    emit(f"\nv2 frozen: {len(v2)} traces, {len(v2_per)} prompts. v2.1 candidate: {len(traces)} traces, {len(per)} prompts.")
    emit(f"v2 traces no longer selected: {len(removed)} (of them flagged themselves: {len(removed & flagged_keys)}); traces new in v2.1 (replacements): {len(new_keys - v2_keys)}")
    lost = set(v2_per) - set(per)
    emit(f"prompts that lose all traces: {len(lost)}; prompts that gain one: {len(set(per) - set(v2_per))}")
    stats, _ = V.report(rows, js, traces, per, emit, "v2.1 selection")
    v2stats = V.coverage(rows, v2_per, pf)
    emit("\ncoverage against frozen v2 (prompts with a trace / prompts):")
    for k in ("attack leaf", "attack parent-level", "cwe leaf", "cwe parent-level"):
        x, y, _ = stats[k]
        x2, y2, _ = v2stats[k]
        emit(f"  {k}: v2.1 {y}/{x} ({100 * y / x:.1f}%), v2 {y2}/{x2} ({100 * y2 / x2:.1f}%), change {100 * (y - y2) / x:+.1f} points")
    gates = [len(per) >= V.V1_PROMPTS_WITH_TRACE]
    emit(f"\ngate: prompts with a trace {len(per)} >= {V.V1_PROMPTS_WITH_TRACE}: {'PASS' if gates[0] else 'FAIL'}")
    for fam, label in (("attack", "ATT&CK"), ("cwe", "CWE")):
        a_, b_ = V.V1_LEAF[fam]
        x, y, _ = stats[f"{fam} leaf"]
        drop = 100 * a_ / b_ - 100 * y / x
        g = drop <= V.MAX_LEAF_DROP_POINTS
        gates.append(g)
        emit(f"gate: {label} leaf coverage {100 * y / x:.1f}% (limit {100 * a_ / b_ - V.MAX_LEAF_DROP_POINTS:.1f}%; v1 {100 * a_ / b_:.1f}%): {'PASS' if g else 'FAIL'}")
    emit("coverage gates " + ("ALL PASS" if all(gates) else "NOT ALL PASS"))
    # residuals
    sj = {(r["id"], r["sample"]): j for r, j in js}
    emit(f"\nresidual: selected traces flagged by the rule {sum(bool(sj[(t['id'], t['sample'])]['sc_false']) for t in traces)} (zero by construction)")
    import re

    import networkx as nx
    from m4_counts import CWE_ZIP

    from ctirl.rewards.cwe import load_cwe_graph
    g = load_cwe_graph(CWE_ZIP)
    pat = re.compile(r"(?:child|children|descendant|descendants|more specific|narrower)[^.]{0,40}?\b(CWE-\d+)", re.I)
    pat2 = re.compile(r"\b(CWE-\d+)\b[^.]{0,60}?(?:is|as|are) (?:a |the )?(?:more specific|narrower|child)", re.I)

    def regex_bad(ts):
        bad = set()
        n = 0
        for t in ts:
            r = by[t["id"]]
            if r["family"] != "cwe":
                continue
            n += 1
            th = V.think_of(t["trace"])
            for p in (pat, pat2):
                for m in p.finditer(th):
                    x = m.group(1)
                    if x != r["gold"] and x in g and r["gold"] in g and not nx.has_path(g, r["gold"], x):
                        bad.add((t["id"], t["sample"]))
        return len(bad), n
    emit(f"residual by the D75 regex (child/narrower naming a CWE not under the gold CWE; includes some negations): v2 {regex_bad(v2)[0]} of {regex_bad(v2)[1]} NVD traces; v2.1 {regex_bad(traces)[0]} of {regex_bad(traces)[1]}")
    two = lambda ts: sum(any((not c['verified']) and len(c['ids']) >= 2 for c in R.relation_claims(V.think_of(t['trace']))) for t in ts)  # noqa: E731
    emit(f"traces with a relation claim naming 2 or more IDs that no pair of them verifies (not covered by D76): v2 {two(v2)} of {len(v2)}; v2.1 {two(traces)} of {len(traces)}")
    # the owner's 30 and the audit 100 (in-sample)
    key = [line.split("\t") for line in (OUT / "independent_read_30_v3_key.tsv").read_text().splitlines()[1:]]
    fl = [(int(n), i, smp) for n, i, smp in key if sj[(i, int(smp))]["sc_false"]]
    emit(f"\nin-sample: of the owner's 30 v3 items, flagged by D76: {[n for n, _, _ in fl]}; owner's clear failures were [12], [21], [25]")
    for n, i, smp in fl:
        emit(f"   [{n}] {[(c['id'], c['phrase']) for c in sj[(i, int(smp))]['sc_false']]}")
    txt = (OUT / "audit100.txt").read_text()
    byid = collections.defaultdict(list)
    for t in v2:
        byid[t["id"]].append(t)
    aud = []
    for b in re.split(r"^=== \[(\d+)\] ", txt, flags=re.M)[1:]:
        pass
    blocks = re.split(r"^=== \[\d+\] ", txt, flags=re.M)[1:]
    flagged_aud = []
    for k, b in enumerate(blocks, 1):
        pid = b.split()[0]
        for t in byid[pid]:
            if t["trace"].strip() in b:
                if sj[(t["id"], t["sample"])]["sc_false"]:
                    flagged_aud.append(k)
    emit(f"in-sample: of the 100 audited traces, flagged by D76: {flagged_aud}; the wrong CWE relations I counted by hand were [7], [20], [25], [33], [39], [52], [91], [92], [93]")
    (OUT / "score_report_v21.txt").write_text("\n".join(out) + "\n")
    (OUT / "gates_v21.txt").write_text("pass\n" if all(gates) else "fail\n")
    (OUT / "traces_candidate_v21.jsonl").write_text("".join(json.dumps(dict(t, source="v2.1"), sort_keys=True) + "\n" for t in traces))
    print("\n".join(out))
    return 0


def export30(seed: int) -> int:
    """30 traces (17 ATT&CK, 13 NVD) from the v2.1 candidate; no IDs or metadata in the text file; separate key. Only if the gates passed and the rule and code are committed."""
    import collections
    import json
    import subprocess

    if (OUT / "gates_v21.txt").read_text().strip() != "pass":
        print("the v2.1 coverage gates did not pass; nothing exported")
        return 1
    dirty = subprocess.run(["git", "status", "--porcelain", "docs/m5_v21_rule.md", "scripts/m5_v21.py", "scripts/m5_rules.py", "scripts/m5_v2.py"], cwd=V.ROOT, capture_output=True, text=True).stdout
    if dirty.strip():
        print("the rule or its code is not committed; nothing exported:\n" + dirty)
        return 1
    rows = {r["id"]: r for r in M.all_rows()}
    traces = [json.loads(line) for line in (OUT / "traces_candidate_v21.jsonl").read_text().splitlines()]
    spent = set()
    for f, col in ((V.ROOT / "outputs/m5_full/independent_read_30_key.tsv", 2), (OUT / "independent_read_30_v2_key.tsv", 1), (OUT / "independent_read_30_v3_key.tsv", 1)):
        spent |= {line.split("\t")[col] for line in f.read_text().splitlines()[1:]}
    for f in (V.ROOT / "outputs/m5_full/audit100.txt", OUT / "audit100_drawn.txt", OUT / "audit100.txt"):
        spent |= {m.group(1) for m in re.finditer(r"^=== \[\d+\] (\S+) stratum", f.read_text(), re.M)}
    rng = random.Random(seed)
    pick = []
    for fam, k in (("attack", 17), ("cwe", 13)):
        pool = [t for t in traces if rows[t["id"]]["family"] == fam and t["id"] not in spent]
        rng.shuffle(pool)
        pick += pool[:k]
    rng.shuffle(pick)
    blocks, key = [], []
    for n, t in enumerate(pick, 1):
        blocks.append(f"[{n}]\nDescription:\n{rows[t['id']]['text'].strip()}\n\nResponse:\n{t['trace']}\n")
        key.append(f"{n}\t{t['id']}\t{t['sample']}")
    (OUT / "independent_read_30_v4.txt").write_text("\n----------------------------------------\n".join(blocks))
    (OUT / "independent_read_30_v4_key.tsv").write_text("number\tid\tsample\n" + "\n".join(key) + "\n")
    print(f"exported {len(pick)} traces, seed {seed}; families {dict(collections.Counter(rows[t['id']]['family'] for t in pick))}; prompts overlapping spent files: {sum(t['id'] in spent for t in pick)}; spent prompts {len(spent)}; pool sizes after exclusion: ATT&CK {sum(rows[t['id']]['family'] == 'attack' and t['id'] not in spent for t in traces)}, NVD {sum(rows[t['id']]['family'] == 'cwe' and t['id'] not in spent for t in traces)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review", type=int)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--export30", action="store_true")
    a = ap.parse_args()
    if a.review:
        sys.exit(review(a.review))
    if a.apply:
        sys.exit(apply())
    if a.export30:
        sys.exit(export30(20261226))
