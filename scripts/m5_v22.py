"""M5 v2.2 candidate (D77): the D76 hard reject plus the check of relation claims in sentences that name two or more IDs.

Rule text: docs/m5_v22_rule.md. Everything is local (outputs/m5_v2/); nothing here freezes anything.
  m5_v22.py --review K   counts, and 20 flagged sentences not read before (K = version of the rule, sets the seed)
  m5_v22.py --apply      hard reject; if a coverage gate fails, the pre-registered fallback (first selection preference)
  m5_v22.py --export30   fresh 30 for the owner's read (only if the gates of the final candidate passed)
"""

# ruff: noqa: E501
import argparse
import collections
import hashlib
import json
import pickle
import random
import re
import subprocess
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_full as M  # noqa: E402
import m5_rules as R  # noqa: E402
import m5_v2 as V  # noqa: E402
import m5_v21 as D76  # noqa: E402
import m5_v22_rules as Q  # noqa: E402

OUT = V.OUT
READ = OUT / "d77_sentences_read.json"
CAND = OUT / "traces_candidate_v22.jsonl"
AUDIT_WRONG = [7, 20, 25, 33, 39, 52, 91, 92, 93]
LABELS = ("attack leaf", "attack parent-level", "cwe leaf", "cwe parent-level")


def scored():
    """D76.kept_calls(), cached: it takes about 50 s and does not depend on the D77 rule. The key covers its data and all of its code."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha256((OUT / "arm_B.jsonl").read_bytes())
    for f in sorted([*here.glob("m4_*.py"), *here.glob("m5_*.py"), *(V.ROOT / "src").rglob("*.py")]):
        if not f.name.startswith(("m5_v22", "m5_v23", "m5_extract")):  # these build on the scores, they do not change them
            h.update(f.read_bytes())
    cache = OUT / "cache_scored_d76.pkl"  # written and read only by this script
    if cache.exists():
        key, data = pickle.loads(cache.read_bytes())
        if key == h.hexdigest():
            return data
    data = D76.kept_calls()
    cache.write_bytes(pickle.dumps((h.hexdigest(), data)))
    return data


def calls():
    """All calls with the v2 flags; `kept` is the v2 rules plus D76, `mc` the D77 reading of the kept ones."""
    rows, by, js = scored()
    for r, j in js:
        j["kept_v2"] = j["kept"]
        j["kept"] = j["kept"] and not j["sc_false"]
        j["mc"] = Q.multi_id_claims(V.think_of(j["trace"]), V.chosen_id(j["trace"], by[r["id"]]["family"])) if j["kept_v2"] else None
        j["mc_false"] = [c for c in j["mc"]["claims"] if c["false"]] if j["mc"] else []
    return rows, by, js


def counts(js, by, emit):
    kept = [(r, j) for r, j in js if j["kept"]]
    flagged = [(r, j) for r, j in kept if j["mc_false"]]
    sent = sum(j["mc"]["sentences"] for _, j in kept)
    unparsed = [s for _, j in kept for s in j["mc"]["unparsed"]]
    down = [s for s in unparsed if D76._PHRASE.search(s)]
    emit(f"kept calls after D76: {len(kept)}; in-scope sentences (relation word, two or more IDs or names): {sent}")
    emit(f"  read (at least one stated relation checked) {sent - len(unparsed) - sum(j['mc']['skipped'] for _, j in kept)}; skipped by the A1 to A4 skips {sum(j['mc']['skipped'] for _, j in kept)}; no relation can be read, not flagged: {len(unparsed)} (of them {len(unparsed) - len(down)} have only broader / parent / more general wording, {len(down)} have a child or more-specific word)")
    emit(f"relations checked {sum(len(j['mc']['claims']) for _, j in kept)}, false {sum(len(j['mc_false']) for _, j in kept)}; by form (checked/false): " + ", ".join(f"{f} {n}/{b}" for f, (n, b) in sorted(_forms(kept).items())))
    emit(f"calls flagged by D77: {len(flagged)} (NVD {sum(by[r['id']]['family'] == 'cwe' for r, _ in flagged)}, ATT&CK {sum(by[r['id']]['family'] == 'attack' for r, _ in flagged)})")
    return flagged


def _forms(kept):
    f = collections.defaultdict(lambda: [0, 0])
    for _, j in kept:
        for c in j["mc"]["claims"]:
            f[c["form"]][0] += 1
            f[c["form"]][1] += c["false"]
    return f


def review(version: int) -> int:
    _, by, js = calls()
    flagged = counts(js, by, print)
    read = set(json.loads(READ.read_text())) if READ.exists() else set()
    pool = {}
    for r, j in flagged:
        for s in dict.fromkeys(c["sentence"] for c in j["mc_false"]):
            if s not in read:
                pool.setdefault(s, (r, j["trace"], [c for c in j["mc_false"] if c["sentence"] == s]))
    items = sorted(pool.items())
    random.Random(7700 + version).shuffle(items)
    print(f"distinct flagged sentences not read before: {len(items)}")
    for k, (s, (r, trace, cs)) in enumerate(items[:20], 1):
        print(f"[{k}] answer {V.chosen_id(trace, by[r['id']]['family'])}; false: " + "; ".join(f"{c['form']} {c['low']} under {c['up'] or 'any anchor'} ('{c['rel']}')" for c in cs) + f"\n    {s}")
    un = [s for _, j in js if j["kept"] for s in j["mc"]["unparsed"] if D76._PHRASE.search(s)]
    random.Random(8800 + version).shuffle(un)
    print("\n10 sentences with a child or more-specific word that could not be read:")
    for s in un[:10]:
        print("  -", s)
    READ.write_text(json.dumps(sorted(read | {s for s, _ in items[:20]})))
    return 0


def choose(js, pref: bool):
    """V.choose2 with one optional key in front (the pre-registered fallback): no false D77 relation first."""
    if not pref:
        return V.choose2(js)
    by_prompt, per, traces = collections.defaultdict(list), collections.defaultdict(list), []
    for r, j in js:
        if j["kept"]:
            by_prompt[r["id"]].append((r, j))
    for i in sorted(by_prompt):
        ranked = sorted(by_prompt[i], key=lambda x: (bool(x[1]["mc_false"]), x[1]["unverifiable"] > 0, bool(x[1]["r2"]["boilerplate"]), not x[1]["span"], x[1]["hedges"], x[1]["think_tokens"], x[0]["sample"]))
        for r, j in ranked:
            if len(per[i]) < M.KEEP_MAX and j["trace"] not in {t["trace"] for t in per[i]}:
                t = {"id": i, "sample": r["sample"], "teacher": V.ARM, "model": r["model_returned"], "trace": j["trace"], "think_tokens": j["think_tokens"],
                     "chatter": j["chatter"], "prompt_version": M.PROMPT_VERSION_V2, "source": "v2b"}
                per[i].append(t)
                traces.append(t)
    return traces, per


def gates(rows, per, pf, emit) -> bool:
    st = V.coverage(rows, per, pf)
    ok = [len(per) >= V.V1_PROMPTS_WITH_TRACE]
    emit(f"  gate prompts with a trace: {len(per)} (limit {V.V1_PROMPTS_WITH_TRACE}): {'PASS' if ok[0] else 'FAIL'}")
    for key, name, limit in (("attack leaf", "ATT&CK leaf", 75.8), ("cwe leaf", "CWE leaf", 79.3)):
        x, y, _ = st[key]
        ok.append(round(100 * y / x, 1) >= limit)
        emit(f"  gate {name} coverage: {y}/{x} = {100 * y / x:.1f}% (limit {limit}%): {'PASS' if ok[-1] else 'FAIL'}")
    return all(ok)


_PAT = re.compile(r"(?:child|children|descendant|descendants|more specific|narrower)[^.]{0,40}?\b(CWE-\d+)", re.I)
_PAT2 = re.compile(r"\b(CWE-\d+)\b[^.]{0,60}?(?:is|as|are) (?:a |the )?(?:more specific|narrower|child)", re.I)


def d75_regex(ts, by):
    """The D75 regex: a child or narrower word near a CWE that is not under the gold CWE. Includes some negations and correct sentences."""
    bad, n = set(), 0
    for t in ts:
        gold = by[t["id"]]["gold"]
        if by[t["id"]]["family"] != "cwe":
            continue
        n += 1
        g, th = R._node(gold), V.think_of(t["trace"])
        for x in {m.group(1) for p in (_PAT, _PAT2) for m in p.finditer(th)}:
            if g is not None and x != gold and g.has_node(x) and not nx.has_path(g, gold, x):
                bad.add((t["id"], t["sample"]))
    return bad, n


def apply() -> int:
    out = []
    emit = lambda *x: (out.append(" ".join(str(i) for i in x)), print(*x))  # noqa: E731
    rows, by, js = calls()
    pf = V.F.parent_flags(rows)
    sj = {(r["id"], r["sample"]): j for r, j in js}
    load = lambda n: [json.loads(line) for line in (OUT / n).read_text().splitlines()]  # noqa: E731
    v2, v21 = load("sft_traces_v2.jsonl"), load("traces_candidate_v21.jsonl")
    keys = lambda ts: {(t["id"], t["sample"]) for t in ts}  # noqa: E731
    base, base_per = V.choose2(js)
    assert keys(base) == keys(v21), "the D76 selection is not reproduced"
    flagged = keys([{"id": r["id"], "sample": r["sample"]} for r, _ in counts(js, by, emit)])
    emit(f"selected in v2.1 and flagged by D77: {len(keys(v21) & flagged)} of {len(v21)}; in frozen v2: {sum(bool(sj[k]['mc_false']) for k in keys(v2))} of {len(v2)}")
    for _, j in js:
        j["kept_d76"] = j["kept"]
        j["kept"] = j["kept"] and not j["mc_false"]
    tr, per = choose(js, False)
    emit(f"\nHARD REJECT: {len(tr)} traces for {len(per)} prompts; v2.1 traces dropped {len(keys(v21) - keys(tr))}, replacements {len(keys(tr) - keys(v21))}; prompts that lose all traces against v2.1: {len(set(base_per) - set(per))}, against v2: {len({t['id'] for t in v2} - set(per))}")
    mode = "hard reject"
    ok = gates(rows, per, pf, emit)
    st = V.coverage(rows, per, pf)
    emit("  " + "; ".join(f"{k} {st[k][1]}/{st[k][0]} ({100 * st[k][1] / st[k][0]:.1f}%)" for k in LABELS))
    if not ok:
        emit("  a coverage gate fails: the pre-registered fallback applies")
        mode = "first selection preference (fallback)"
        for _, j in js:
            j["kept"] = j["kept_d76"]
        tr, per = choose(js, True)
        emit(f"\nFALLBACK, first selection preference: {len(tr)} traces for {len(per)} prompts; v2.1 traces dropped {len(keys(v21) - keys(tr))}, replacements {len(keys(tr) - keys(v21))}; prompts that lose all traces against v2.1: {len(set(base_per) - set(per))}, against v2: {len({t['id'] for t in v2} - set(per))}")
        ok = gates(rows, per, pf, emit)
    emit(f"\nFINAL CANDIDATE ({mode}): gates {'ALL PASS' if ok else 'NOT ALL PASS'}")
    st = V.coverage(rows, per, pf)
    v2_per, v21_per = collections.defaultdict(list), collections.defaultdict(list)
    for ts, d in ((v2, v2_per), (v21, v21_per)):
        for t in ts:
            d[t["id"]].append(t)
    s2, s21 = V.coverage(rows, v2_per, pf), V.coverage(rows, v21_per, pf)
    for k in LABELS:
        emit(f"  {k}: v2.2 {st[k][1]}/{st[k][0]} ({100 * st[k][1] / st[k][0]:.1f}%, {st[k][2]} traces); v2.1 {s21[k][1]} ({100 * s21[k][1] / s21[k][0]:.1f}%); v2 {s2[k][1]} ({100 * s2[k][1] / s2[k][0]:.1f}%, {s2[k][2]} traces)")
    emit(f"  prompts that keep 2 traces: {sum(len(v) == 2 for v in per.values())} of {len(per)} (v2: {sum(len(v) == 2 for v in v2_per.values())} of {len(v2_per)})")
    left = keys(tr) & flagged
    emit(f"selected traces still flagged by D77: {len(left)}, in {len({i for i, _ in left})} prompts")
    for name, ts in (("v2", v2), ("v2.1", v21), ("v2.2", tr)):
        bad, n = d75_regex(ts, by)
        emit(f"D75 regex, {name}: {len(bad)} of {n} NVD traces ({100 * len(bad) / n:.1f}%)" + (f"; not flagged by D77: {len(bad - left)}" if name == "v2.2" else ""))
    emit("\nin-sample:")
    items = [(int(a), b, int(c)) for a, b, c in (line.split("\t") for line in (OUT / "independent_read_30_v3_key.tsv").read_text().splitlines()[1:])]
    for n, i, k in items:
        if sj[(i, k)]["mc_false"] or sj[(i, k)]["sc_false"]:
            emit(f"  v3 item [{n}]: D77 {[(c['low'], c['up'] or 'any anchor') for c in sj[(i, k)]['mc_false']]}, D76 {[c['id'] for c in sj[(i, k)]['sc_false']]}")
    hit = {}
    for b in re.split(r"^=== \[", (OUT / "audit100.txt").read_text(), flags=re.M)[1:]:
        n, pid = int(b.split("]")[0]), b.split()[1]
        t = [t for t in v2_per[pid] if t["trace"].strip() in b]
        assert len(t) == 1, n
        hit[n] = [(c["low"], c["up"] or "any anchor") for c in sj[(pid, t[0]["sample"])]["mc_false"]]
    emit(f"  audited wrong relations flagged by D77: {[n for n in AUDIT_WRONG if hit[n]]}; not flagged: {[n for n in AUDIT_WRONG if not hit[n]]}")
    emit(f"  other audited traces flagged: { {n: h for n, h in hit.items() if h and n not in AUDIT_WRONG} }")
    CAND.write_text("".join(json.dumps(dict(t, source="v2.2"), sort_keys=True) + "\n" for t in tr))
    (OUT / "gates_v22.txt").write_text("pass\n" if ok else "fail\n")
    (OUT / "score_report_v22.txt").write_text("\n".join(out) + "\n")
    return 0


def export30(seed: int) -> int:
    """17 ATT&CK and 13 NVD traces from the final candidate; no IDs or metadata; no prompt from an earlier read, audit or the unused v4 file."""
    if (OUT / "gates_v22.txt").read_text().strip() != "pass":
        print("the gates did not pass; nothing exported")
        return 1
    files = ["docs/m5_v21_rule.md", "docs/m5_v22_rule.md", "scripts/m5_v21.py", "scripts/m5_v22.py", "scripts/m5_v22_rules.py", "scripts/m5_rules.py", "scripts/m5_v2.py"]
    dirty = subprocess.run(["git", "status", "--porcelain", *files], cwd=V.ROOT, capture_output=True, text=True, check=True).stdout
    if dirty.strip():
        print("the rule or its code is not committed; nothing exported:\n" + dirty)
        return 1
    target = OUT / "independent_read_30_v5.txt"
    if target.exists():
        print("the v5 file exists; not overwritten")
        return 1
    rows = {r["id"]: r for r in M.all_rows()}
    spent = set()
    full = V.ROOT / "outputs/m5_full"
    for f in sorted([*full.glob("independent_read_*key.tsv"), *OUT.glob("independent_read_*key.tsv")]):
        head, *body = f.read_text().splitlines()
        got = {line.split("\t")[head.split("\t").index("id")] for line in body}
        print(f"excluded: {f.name} {len(got)} prompts")
        spent |= got
    for f in sorted([*full.glob("audit100*.txt"), *OUT.glob("audit100*.txt")]):
        got = {m.group(1) for m in re.finditer(r"^=== \[\d+\] (\S+) stratum", f.read_text(), re.M)}
        print(f"excluded: {f.name} {len(got)} prompts")
        spent |= got
    assert spent <= set(rows), "an excluded ID is not an SFT-pool prompt"
    rng, pick = random.Random(seed), []
    traces = [json.loads(line) for line in CAND.read_text().splitlines()]
    for fam, k in (("attack", 17), ("cwe", 13)):
        prompts = collections.defaultdict(list)
        for t in traces:
            if rows[t["id"]]["family"] == fam and t["id"] not in spent:
                prompts[t["id"]].append(t)
        pick += [rng.choice(prompts[i]) for i in rng.sample(sorted(prompts), k)]  # one trace per prompt
    rng.shuffle(pick)
    target.write_text("\n----------------------------------------\n".join(f"[{n}]\nDescription:\n{rows[t['id']]['text'].strip()}\n\nResponse:\n{t['trace']}\n" for n, t in enumerate(pick, 1)))
    (OUT / "independent_read_30_v5_key.tsv").write_text("number\tid\tsample\n" + "".join(f"{n}\t{t['id']}\t{t['sample']}\n" for n, t in enumerate(pick, 1)))
    print(f"exported {len(pick)} traces, seed {seed}, {len({t['id'] for t in pick})} distinct prompts, overlap with {len(spent)} excluded prompts: {len({t['id'] for t in pick} & spent)}; IDs in the text file: {sum(t['id'] in target.read_text() for t in pick)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review", type=int)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--export30", action="store_true")
    a = ap.parse_args()
    if a.review is not None:
        return review(a.review)
    if a.apply:
        return apply()
    if a.export30:
        return export30(770531)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
