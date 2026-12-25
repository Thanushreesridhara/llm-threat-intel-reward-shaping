"""M5 v2 teacher run (D73): arm B settings, D73 prompt wording, 8 samples on all 2,000 SFT-pool prompts. Resumable; local outputs only.

  m5_v2.py --go [--rpm 100 --pause-usd 3]  send the calls (OpenRouter, DeepSeek V4.1 Flash 1214 non-thinking, DeepInfra fp8 pinned, same settings as arm B)
  m5_v2.py --score                         apply all keep rules, print per-rule removals and the coverage tables, test the selection gates
  m5_v2.py --audit                         write the 100-trace audit set (outputs/m5_v2/audit100.txt)
  m5_v2.py --freeze                        freeze the v2 set (read-only, hash in a manifest) only if the gates pass and audit_result.txt says pass
  m5_v2.py --freeze --exception D84        freeze v2.4 although its audit failed: needs that committed decision; the manifest lists the failed criteria

Keep rules: D68 (format, valid ID, exact gold, think at most 800 Qwen tokens, finish not length, no post-version leakage), D72 (TA ID
pattern, 6-word instruction copy, version meta-talk) and D73 (wrong ID name or wrong parent against the pinned ontology, repetitive loops).
Only SFT-pool prompts are sent, no gold label, key from the environment (never printed). Nothing here is committed except counts.
"""

# ruff: noqa: E501
import argparse
import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_freeze as F  # noqa: E402  (sets the v1 prompt set for the v1 re-score; reset below)
import m5_full as M  # noqa: E402
import m5_pilot as P  # noqa: E402
import m5_rules as R  # noqa: E402

P.PROMPT_SET = "v2"
ROOT = M.ROOT
OUT = ROOT / "outputs/m5_v2"
M.OUT, M.SAMPLES, M.SEED_OFF, M.WORKERS = OUT, 8, 200, 12
FROZEN = OUT / "sft_traces_v2.jsonl"
MANIFEST = ROOT / "data/manifests/m5_sft_traces_v2.json"
V1_PROMPTS_WITH_TRACE, V1_LEAF = 1397, {"attack": (724, 896), "cwe": (209, 248)}  # frozen v1 figures (D72)
MAX_LEAF_DROP_POINTS = 5.0
ARM = "B"


def think_of(trace: str) -> str:
    m = re.search(r"<think>(.*?)</think>", trace, re.DOTALL)
    return m.group(1).strip() if m else ""


def rescore(path: Path, rows_by_id: dict):
    """Every call with the D68 + D72 flags from m5_pilot.judge plus the D73 flags."""
    js = M.judged(ARM, path, rows_by_id)
    for r, j in js:
        j.update(R.judge_think(think_of(j["trace"])))
        j["kept_d72"] = j["kept"]
        j["fresh"] = not (j["selfcorr"] or j["speculation"] or j["parent_specific"])  # D73 rules (b), (c), (d)
        j["kept"] = j["kept_d72"] and not j["bad_id"] and not j["loop"] and j["fresh"] and judge_ok(r["id"], r["sample"])
    return js


_JUDGE: dict | None = None


def judge_ok(i: str, sample: int) -> bool:
    """The judge-model screen (m5_judge.py), once it has been approved and run: a trace the judge fails is out. No file: no screen."""
    global _JUDGE
    f = OUT / "judge_v2.jsonl"
    if _JUDGE is None:
        _JUDGE = {(d["id"], d["sample"]): d["verdict"] for d in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    return _JUDGE.get((i, sample), "pass") != "fail"


def chosen_id(trace: str, family: str) -> str:
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", trace, re.DOTALL)
    return R.norm_id(m.group(1)) if m else ""


def rescore2(path: Path, rows_by_id: dict):
    """Round-1 flags (rescore) plus the round-2 hard filters and the ranking features of docs/m5_v2_selection_rule.md."""
    js = rescore(path, rows_by_id)
    for r, j in js:
        th = think_of(j["trace"])
        j["kept_r1"] = j["kept"]
        f = R.judge_think2(th, chosen_id(j["trace"], rows_by_id[r["id"]]["family"]))
        j["r2"] = f
        j["hard2"] = f["hard2"]
        j["kept"] = j["kept_r1"] and not f["hard2"]
        claims = R.relation_claims(th)
        j["unverifiable"] = sum(not c["verified"] for c in claims)
        j["hedges"] = len(R.HEDGES.findall(th))
        j["span"] = R.span4(th, rows_by_id[r["id"]]["text"])
    return js


def choose2(js, keep_max: int = M.KEEP_MAX, boiler_pref: bool = True):
    """docs/m5_v2_selection_rule.md (D74): no unverifiable claim, no boilerplate on a leaf, description span, fewer hedges, shorter, lowest sample."""
    per, traces = collections.defaultdict(list), []
    by_prompt = collections.defaultdict(list)
    for r, j in js:
        if j["kept"]:
            by_prompt[r["id"]].append((r, j))
    for i in sorted(by_prompt):
        for r, j in sorted(by_prompt[i], key=lambda x: (x[1]["unverifiable"] > 0, bool(x[1]["r2"]["boilerplate"]) if boiler_pref else False, not x[1]["span"], x[1]["hedges"], x[1]["think_tokens"], x[0]["sample"])):
            if len(per[i]) < keep_max and j["trace"] not in {t["trace"] for t in per[i]}:
                t = {"id": i, "sample": r["sample"], "teacher": ARM, "model": r["model_returned"], "trace": j["trace"], "think_tokens": j["think_tokens"],
                     "chatter": j["chatter"], "prompt_version": M.PROMPT_VERSION_V2, "source": "v2b"}
                per[i].append(t)
                traces.append(t)
    return traces, per


def choose(js, keep_max: int = M.KEEP_MAX, version: str = M.PROMPT_VERSION_V2, source: str = "v2"):
    per, traces = collections.defaultdict(list), []
    for r, j in sorted(js, key=lambda x: (x[0]["id"], x[0]["sample"])):
        if j["kept"] and len(per[r["id"]]) < keep_max and j["trace"] not in {t["trace"] for t in per[r["id"]]}:
            t = {"id": r["id"], "sample": r["sample"], "teacher": ARM, "model": r["model_returned"], "trace": j["trace"], "think_tokens": j["think_tokens"],
                 "chatter": j["chatter"], "prompt_version": version, "source": source}
            per[r["id"]].append(t)
            traces.append(t)
    return traces, per


def coverage(rows, per, pf):
    stats = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        keys = [f"label {r['gold']}", "parent-level gold" if pf[r["gold"]] else "leaf gold", f"family {r['family']}", f"{r['family']} {'parent-level' if pf[r['gold']] else 'leaf'}"] + (
            [f"tactic {t}" for t in r["tactics"]] if r["family"] == "attack" else [f"CWE branch {b}" for b in r["roots"]])
        for k in keys:
            stats[k][0] += 1
            stats[k][1] += r["id"] in per
            stats[k][2] += len(per.get(r["id"], []))
    return stats


def report(rows, js, traces, per, emit, title: str):
    pf = F.parent_flags(rows)
    stats = coverage(rows, per, pf)
    emit(f"\n{title}: {len(traces)} traces for {len(per)} of {len(rows)} prompts; without a trace {len(rows) - len(per)}")
    for pre, name in (("family ", "family"), ("tactic ", "tactic"), ("CWE branch ", "CWE branch")):
        emit(f"by {name} (prompts with a trace / prompts; traces):")
        for k, (x, y, z) in sorted(stats.items()):
            if k.startswith(pre):
                emit(f"  {k[len(pre):]}: {y}/{x} ({100 * y / x:.0f}%), {z} traces")
    emit("by label type:")
    for k in ("attack leaf", "attack parent-level", "cwe leaf", "cwe parent-level"):
        x, y, z = stats[k]
        emit(f"  {k}: {y}/{x} ({100 * y / x:.1f}%), {z} traces")
    emit("named broad labels (prompts with a trace / prompts; traces):")
    for lab in ("CWE-119", "CWE-77", "CWE-74", "CWE-668", "CWE-284", "CWE-20", "CWE-200", "CWE-79", "CWE-89", "CWE-787", "T1003", "T1059", "T1071"):
        v = stats.get(f"label {lab}")
        emit(f"  {lab}: {v[1]}/{v[0]}, {v[2]} traces" if v else f"  {lab}: not in the SFT pool")
    labs = {k: v for k, v in stats.items() if k.startswith("label ")}
    emit(f"labels in the pool {len(labs)}; with a trace {sum(v[1] > 0 for v in labs.values())}; with at least 5 prompts {sum(v[0] >= 5 for v in labs.values())}, fully covered {sum(v[0] >= 5 and v[1] == v[0] for v in labs.values())}, under 50% {sum(v[0] >= 5 and v[1] / v[0] < 0.5 for v in labs.values())}")
    return stats, pf


def score(emit) -> int:
    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    path = OUT / "arm_B.jsonl"
    js = rescore(path, by)
    n = len(js)
    cost = sum(r["cost"] for r, _ in js)
    emit(f"v2 run: {n} calls (prompt version {M.PROMPT_VERSION_V2}); billed ${cost:.4f}; format valid {100 * sum(j['format'] for _, j in js) / n:.1f}%; "
         f"leakage {sum(bool(j['leak']) for _, j in js)} calls ({100 * sum(bool(j['leak']) for _, j in js) / n:.2f}%); exact gold with valid format {100 * sum(j['format'] and j['exact'] for _, j in js) / n:.1f}%")
    emit(f"chatter flag (crude regex, not a rule) on {sum(j['chatter'] for _, j in js)} calls")
    pool = [(r, j) for r, j in js if j["format"] and j["valid_id"] and j["exact"] and j["short"] and not j["length_finish"]]
    emit(f"\nrule effects, in order. calls passing D68 format/ID/exact/length: {len(pool)}")
    s1 = [(r, j) for r, j in pool if not j["leak"]]
    emit(f"  after leakage (TA-ID pattern fixed): {len(s1)}  (removes {len(pool) - len(s1)})")
    s2 = [(r, j) for r, j in s1 if not j["copy"]]
    emit(f"  after the 6-word instruction-copy rule: {len(s2)}  (removes {len(s1) - len(s2)})")
    s3 = [(r, j) for r, j in s2 if not j["meta"]]
    emit(f"  after the version meta-talk rule: {len(s3)}  (removes {len(s2) - len(s3)})  = kept under D72 rules")
    s4 = [(r, j) for r, j in s3 if not j["bad_id"]]
    emit(f"  after D73 rule 'wrong ID name or wrong parent': {len(s4)}  (removes {len(s3) - len(s4)}: wrong name {sum(bool(j['wrong_name']) for _, j in s3)}, wrong parent (child-of/parent-of claims) {sum(bool(j['wrong_parent']) for _, j in s3)}, wrong broader/narrower claim {sum(bool(j['wrong_relation']) for _, j in s3)}, any of the three {sum(bool(j['bad_id']) for _, j in s3)}, unknown ID {sum(bool(j['unknown_id']) for _, j in s3)})")
    s5 = [(r, j) for r, j in s4 if not j["loop"]]
    emit(f"  after D73 rule 'repetitive loop': {len(s5)}  (removes {len(s4) - len(s5)}: repeated 4-grams over 25% {sum(j['loop_ratio'] for _, j in s4)}, a 6-word run 3 or more times {sum(j['loop_run'] for _, j in s4)})")
    s6 = [(r, j) for r, j in s5 if not j["selfcorr"]]
    emit(f"  after D73 rule 'self-correction marker': {len(s6)}  (removes {len(s5) - len(s6)})")
    s7 = [(r, j) for r, j in s6 if not j["speculation"]]
    emit(f"  after D73 rule 'speculation about older or current versions': {len(s7)}  (removes {len(s6) - len(s7)})")
    s8 = [(r, j) for r, j in s7 if not j["parent_specific"]]
    emit(f"  after D73 rule 'a parent ID called the most specific': {len(s8)}  (removes {len(s7) - len(s8)})")
    s5 = s8
    emit(f"  (the relation-claim check is part of the wrong-ID rule above: {sum(bool(j['wrong_relation']) for _, j in s3)} calls)")
    emit(f"  loop rule alone on calls kept under D72: {sum(j['loop'] for _, j in s3)}; both D73 rules together on those: {sum(j['bad_id'] or j['loop'] for _, j in s3)}")
    emit(f"kept calls {len(s5)} of {n} ({100 * len(s5) / n:.1f}%); NVD {sum(by[r['id']]['family'] == 'cwe' for r, _ in s5)}, ATT&CK {sum(by[r['id']]['family'] == 'attack' for r, _ in s5)}")
    emit("wrong-ID examples (ID claims only; no item text):")
    for _, j in [(r, j) for r, j in s3 if j["bad_id"]][:8]:
        emit("   " + "; ".join((j["wrong_name"] + j["wrong_parent"] + j["wrong_relation"] + [f"unknown {u}" for u in j["unknown_id"]])[:2]))
    traces, per = choose(js)
    stats, pf = report(rows, js, traces, per, emit, "v2 selection (at most 2 per prompt)")
    # v1 re-scored with the D73 rules, and the merge
    v1 = [json.loads(line) for line in F.FROZEN.read_text().splitlines()]
    v1_bad = [t for t in v1 if (lambda f: f["bad_id"] or f["loop"])(R.judge_think(think_of(t["trace"])))]
    emit(f"\nv1 frozen traces that the D73 rules would remove: {len(v1_bad)} of {len(v1)} (kept in the frozen file; used here only for the merge comparison)")
    v1_ok = [t for t in v1 if t not in v1_bad]
    merged, mper = [], collections.defaultdict(list)
    for t in v2_first(traces) + [dict(t, source="v1") for t in v1_ok]:
        if len(mper[t["id"]]) < 2 and t["trace"] not in {x["trace"] for x in mper[t["id"]]}:
            mper[t["id"]].append(t)
            merged.append(t)
    mstats, _ = report(rows, js, merged, mper, lambda *a: None, "")
    emit(f"merge proposal (v2 traces first, then v1 traces that pass the D73 rules; at most 2 per prompt): {len(merged)} traces for {len(mper)} prompts; "
         f"v2 {sum(t['source'] == 'v2' for t in merged)} / v1 {sum(t['source'] == 'v1' for t in merged)}; " + ", ".join(
             f"{k} {mstats[k][1]}/{mstats[k][0]} ({100 * mstats[k][1] / mstats[k][0]:.1f}%)" for k in ("attack leaf", "attack parent-level", "cwe leaf", "cwe parent-level")))
    # gates
    emit("\nselection gates (D73):")
    g1 = len(per) >= V1_PROMPTS_WITH_TRACE
    emit(f"  prompts with a trace {len(per)} >= {V1_PROMPTS_WITH_TRACE}: {'PASS' if g1 else 'FAIL'}")
    gates = [g1]
    for fam, label in (("attack", "ATT&CK"), ("cwe", "CWE")):
        a, b = V1_LEAF[fam]
        x, y, _ = stats[f"{fam} leaf"]
        drop = 100 * a / b - 100 * y / x
        g = drop <= MAX_LEAF_DROP_POINTS
        gates.append(g)
        emit(f"  {label} leaf coverage {100 * y / x:.1f}% vs v1 {100 * a / b:.1f}%: change {-drop:+.1f} points (allowed drop {MAX_LEAF_DROP_POINTS:.0f}): {'PASS' if g else 'FAIL'}")
    emit("  audit criteria (each >= 95 of 100): decided after the hand audit (outputs/m5_v2/audit_result.txt)")
    emit("coverage gates " + ("ALL PASS" if all(gates) else "NOT ALL PASS"))
    (OUT / "gates.txt").write_text("pass\n" if all(gates) else "fail\n")
    (OUT / "traces_candidate.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in traces))
    (OUT / "traces_merge_candidate.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in merged))
    return 0


def v2_first(traces):
    return [dict(t, source="v2") for t in traces]


def audit() -> int:
    import random

    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    pf = F.parent_flags(rows)
    traces = [json.loads(line) for line in (OUT / "traces_candidate.jsonl").read_text().splitlines()]
    v1_prompts = {json.loads(line)["id"] for line in F.FROZEN.read_text().splitlines()}
    label_prompts = collections.Counter(r["gold"] for r in rows)
    rng, chosen, seen = random.Random(42), [], set()

    def take(label, cands, n):
        cands = [t for t in cands if (t["id"], t["sample"]) not in seen]
        rng.shuffle(cands)
        for t in cands[:n]:
            seen.add((t["id"], t["sample"]))
            chosen.append((label, t))

    take("recovered", [t for t in traces if t["id"] not in v1_prompts], 34)
    take("rare-label", [t for t in traces if label_prompts[by[t["id"]]["gold"]] <= 5], 33)
    take("parent-level", [t for t in traces if pf[by[t["id"]]["gold"]]], 33)
    take("random", traces, 100 - len(chosen))
    rng.shuffle(chosen)
    lines = []
    for k, (label, t) in enumerate(chosen, 1):
        r = by[t["id"]]
        lines.append(f"=== [{k}] {t['id']} stratum {label} family {r['family']} gold {r['gold']} parent-level {pf[r['gold']]} think_tokens {t['think_tokens']}\nTEXT: {r['text'][:700]}\n{t['trace']}\n")
    (OUT / "audit100.txt").write_text("\n".join(lines))
    print("strata", dict(collections.Counter(s for s, _ in chosen)), "families", dict(collections.Counter(by[t["id"]]["family"] for _, t in chosen)),
          "distinct prompts", len({t["id"] for _, t in chosen}), "recovered available", sum(t["id"] not in v1_prompts for t in traces))
    return 0


def freeze() -> int:
    need = ("gates.txt", "audit_result.txt", "owner_read_result.txt")  # the owner's read of 30 v2 traces: at most 3 clear failures
    if any(not (OUT / n).exists() or (OUT / n).read_text().strip() != "pass" for n in need):
        print("coverage gates, the 100-trace audit or the owner's 30-trace read have not passed; nothing frozen")
        return 1
    body = (OUT / "traces_candidate.jsonl").read_text()
    digest = hashlib.sha256(body.encode()).hexdigest()
    if FROZEN.exists():
        same = hashlib.sha256(FROZEN.read_bytes()).hexdigest() == digest
        print("frozen file exists;", "identical" if same else "DIFFERENT, not overwritten")
        return 0 if same else 1
    FROZEN.write_text(body)
    os.chmod(FROZEN, 0o444)
    traces = [json.loads(line) for line in body.splitlines()]
    rec = {"file": "outputs/m5_v2/sft_traces_v2.jsonl (local, not committed)", "sha256": digest, "traces": len(traces), "prompts_with_trace": len({t["id"] for t in traces}),
           "teacher": "deepseek/deepseek-v4.1-flash-1214 via deepinfra/fp8, reasoning off (arm B settings)", "prompt_version": M.PROMPT_VERSION_V2, "samples_per_prompt": 8,
           "rules": "D68 keep rules, D72 rules, D73 wrong-ID-name/parent and loop rules", "max_traces_per_prompt": M.KEEP_MAX}
    MANIFEST.write_text(json.dumps(rec, indent=1) + "\n")
    os.chmod(MANIFEST, 0o444)
    print("FROZEN", len(traces), "traces, sha256", digest)
    return 0


def failed_criteria(detail: dict, limit: int = 95) -> tuple[dict, dict]:
    """(scores of all audit criteria, the ones under the limit) from an audit file {criterion: {trace number: reason}}; relations_* are one criterion."""
    bad = collections.defaultdict(set)
    for k, v in detail.items():
        bad["relations correct in the pinned graph" if k.startswith("relations") else k] |= set(v)
    scores = {k: 100 - len(v) for k, v in bad.items()}
    return scores, {k: n for k, n in scores.items() if n < limit}


def freeze_exception(decision: str) -> int:
    """Freeze v2.4 although its audit failed. Needs a committed decision that names the exception; the failures go into the manifest.
    The coverage gates cannot be excepted. The default check in freeze() is not touched and still refuses this set."""
    import subprocess

    committed = subprocess.run(["git", "show", "HEAD:DECISIONS.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    row = next((x for x in committed.splitlines() if re.fullmatch(r"D\d+", decision) and x.startswith(f"| {decision} |")), "")
    if "exception" not in row.lower() or "v2.4" not in row:
        print(f"{decision!r} is not a committed decision that records an exception for v2.4; nothing frozen")
        return 1
    if (OUT / "gates_v24.txt").read_text().strip() != "pass":
        print("the coverage gates have not passed and cannot be excepted; nothing frozen")
        return 1
    scores, failed = failed_criteria(json.loads((OUT / "audit_result_v24.json").read_text()))
    if not failed or (OUT / "audit_result_v24.txt").read_text().strip() != "fail":
        print("the audit files do not record a failed audit with its criteria; nothing frozen")
        return 1
    body = (OUT / "traces_candidate_v24.jsonl").read_text()
    digest = hashlib.sha256(body.encode()).hexdigest()
    if digest not in committed:
        print("the candidate file is not the one recorded in DECISIONS.md; nothing frozen")
        return 1
    frozen, manifest = OUT / "sft_traces_v24.jsonl", ROOT / "data/manifests/m5_sft_traces_v24.json"
    if frozen.exists() or manifest.exists():
        same = frozen.exists() and manifest.exists() and hashlib.sha256(frozen.read_bytes()).hexdigest() == digest == json.loads(manifest.read_text())["sha256"]
        print("the frozen file or its manifest exists;", "identical, nothing to do" if same else "DIFFERENT or incomplete, not overwritten")
        return 0 if same else 1
    traces = [json.loads(line) for line in body.splitlines()]
    new = [t for t in traces if t["sample"] >= 8]
    rec = {"file": "outputs/m5_v2/sft_traces_v24.jsonl (local, not committed)", "sha256": digest, "traces": len(traces), "prompts_with_trace": len({t["id"] for t in traces}),
           "status": f"FROZEN UNDER EXCEPTION {decision}. The 100-trace audit FAILED. This set has not passed the M5 quality checks.",
           "exception_decision": decision, "audit_failed_criteria": {k: f"{n} of 100, limit 95" for k, n in failed.items()}, "audit_scores": scores,
           "independent_read": (OUT / "owner_read_result_v24.txt").read_text().strip(), "coverage_gates": "pass, after one fallback round",
           "limitation": "No claim that the explanations of a model trained on this set are reliable.",
           "teacher": "deepseek/deepseek-v4.1-flash-1214 via deepinfra/fp8, reasoning off (arm B settings)", "prompt_version": M.PROMPT_VERSION_V2,
           "samples_per_prompt": "8; 16 for the 625 fallback prompts", "traces_from_fallback_samples": len(new), "prompts_with_fallback_traces": len({t["id"] for t in new}),
           "rules": "D68, D72, D73, D74, D76, D78 and the D79 screen (docs/m5_extract_rule.md, docs/m5_extract_amendment.md)", "max_traces_per_prompt": M.KEEP_MAX}
    frozen.write_text(body)
    os.chmod(frozen, 0o444)
    manifest.write_text(json.dumps(rec, indent=1) + "\n")
    os.chmod(manifest, 0o444)
    print(f"FROZEN UNDER EXCEPTION {decision}: {len(traces)} traces, {rec['prompts_with_trace']} prompts, sha256 {digest}; failed criteria {rec['audit_failed_criteria']}")
    return 0


def score2(emit) -> int:
    """Round 2 (D73) with the D74 amendment: boilerplate on a leaf is a selection preference, not a hard filter."""
    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    js = rescore2(OUT / "arm_B.jsonl", by)
    n = len(js)
    pool = [(r, j) for r, j in js if j["kept_r1"]]
    p_before = {r["id"] for r, _ in pool}
    emit(f"v2 run: {n} calls; kept under round 1 (all earlier rules): {len(pool)} calls, {len(p_before)} prompts")
    emit("\nround-2 hard filters (D74: seven rules; boilerplate is not one of them). 'alone' = calls flagged among the round-1 kept calls; 'prompts lost alone' = prompts whose every")
    emit("round-1 kept call is flagged by this rule; 'sequential' = calls and prompts removed when the rules are applied in this order.")
    keys = ["parent_no_children", "bad_descendants", "self_relation", "narrower_child", "no_id", "first_person", "however_but"]
    cur = list(pool)
    for k in keys:
        alone = [(r, j) for r, j in pool if j["r2"][k]]
        lost_alone = {i for i in p_before if all(j["r2"][k] for r, j in pool if r["id"] == i)} if alone else set()
        left_before = {r["id"] for r, _ in cur}
        seq = sum(bool(j["r2"][k]) for r, j in cur)
        cur = [(r, j) for r, j in cur if not j["r2"][k]]
        emit(f"  {k}: alone {len(alone)} calls, {len(lost_alone)} prompts lost; sequential {seq} removed, calls left {len(cur)}, prompts lost {len(left_before - {r['id'] for r, _ in cur})}")
    kept = [(r, j) for r, j in js if j["kept"]]
    p_after = {r["id"] for r, _ in kept}
    emit(f"all seven together: {len(pool) - len(kept)} calls removed ({len(kept)} kept of {n}, {100 * len(kept) / n:.1f}%); prompts with a kept call {len(p_before)} -> {len(p_after)} (lost {len(p_before - p_after)})")
    bp = [(r, j) for r, j in kept if j["r2"]["boilerplate"]]
    emit(f"boilerplate on a leaf (a preference now): {len(bp)} of the {len(kept)} kept calls; prompts where every kept call has it: {len({r['id'] for r, _ in bp} - {r['id'] for r, j in kept if not j['r2']['boilerplate']})}")
    key = [line.split("\t") for line in (OUT / "independent_read_30_v2_key.tsv").read_text().splitlines()[1:]]
    known = {2, 8, 11, 13, 21, 30}
    cj = {(r["id"], r["sample"]): j for r, j in js}
    traces, per = choose2(js)
    sel = {(t["id"], t["sample"]) for t in traces}
    emit("\nthe owner's 30 v2 traces (6 clear failures; the round-2 filters were written after this read):")
    fk = fo = 0
    for num, i, smp in key:
        j = cj[(i, int(smp))]
        flags = [k for k in keys if j["r2"][k]]
        if int(num) in known:
            fk += bool(flags)
            emit(f"  [{num}] KNOWN FAIL flagged by {flags or 'none'}; selected under the new rule: {(i, int(smp)) in sel}")
        elif flags:
            fo += 1
            emit(f"  [{num}] other trace flagged by {flags}")
    emit(f"  hard filters flag {fk} of the 6 known failures and {fo} of the other 24; selected: {sum((i, int(sm)) in sel for nu, i, sm in key if int(nu) in known)} of the 6, {sum((i, int(sm)) in sel for nu, i, sm in key if int(nu) not in known)} of the 24")
    sj = {(r["id"], r["sample"]): j for r, j in js}
    ph = re.compile(r"defin(?:ing|es|e)\b[^.]{0,40}\bdetail|detail[^.]{0,30}\bdefin", re.I)
    results = {}
    for tag, pref in (("WITH the boilerplate preference (the amended rule)", True), ("WITHOUT the boilerplate preference (for comparison)", False)):
        tr, pr = choose2(js, boiler_pref=pref)
        emit(f"\n=============== {tag}")
        stats, pf = report(rows, js, tr, pr, emit, "v2 selection")
        two = sum(len(v) == 2 for v in pr.values())
        emit(f"prompts that keep 2 traces: {two} of {len(pr)} (1 trace: {len(pr) - two})")
        phn = sum(bool(ph.search(think_of(t['trace']))) for t in tr)
        emit(f"'defining detail' phrase in {phn} of {len(tr)} selected traces ({100 * phn / len(tr):.0f}%)")
        emit(f"selected traces: description span {sum(sj[(t['id'], t['sample'])]['span'] for t in tr)}, zero unverifiable relation claims {sum(sj[(t['id'], t['sample'])]['unverifiable'] == 0 for t in tr)}, boilerplate on a leaf {sum(bool(sj[(t['id'], t['sample'])]['r2']['boilerplate']) for t in tr)}, mean hedge words {sum(sj[(t['id'], t['sample'])]['hedges'] for t in tr) / len(tr):.2f}; of {len(tr)}")
        g1 = len(pr) >= V1_PROMPTS_WITH_TRACE
        emit(f"gate: prompts with a trace {len(pr)} >= {V1_PROMPTS_WITH_TRACE}: {'PASS' if g1 else 'FAIL'}")
        gates = [g1]
        for fam, label in (("attack", "ATT&CK"), ("cwe", "CWE")):
            a_, b_ = V1_LEAF[fam]
            x, y, _ = stats[f"{fam} leaf"]
            drop = 100 * a_ / b_ - 100 * y / x
            g = drop <= MAX_LEAF_DROP_POINTS
            gates.append(g)
            emit(f"gate: {label} leaf coverage {100 * y / x:.1f}% vs v1 {100 * a_ / b_:.1f}%: change {-drop:+.1f} points (allowed drop {MAX_LEAF_DROP_POINTS:.0f}): {'PASS' if g else 'FAIL'}")
        emit("coverage gates " + ("ALL PASS" if all(gates) else "NOT ALL PASS"))
        results[pref] = (tr, all(gates))
    emit("\nv1 for comparison (frozen, D72): ATT&CK leaf 724/896, ATT&CK parent-level 59/104, CWE leaf 209/248, CWE parent-level 405/752; CWE-119 13/60, CWE-77 0/11, CWE-74 0/6, CWE-668 0/5, CWE-284 1/8, CWE-20 21/60, CWE-200 24/53")
    (OUT / "gates.txt").write_text("pass\n" if results[True][1] else "fail\n")
    (OUT / "audit_result.txt").write_text("not run for the amended selection\n")
    (OUT / "traces_candidate.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in results[True][0]))
    (OUT / "traces_candidate_noboiler.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in results[False][0]))
    return 0


def export30(seed: int) -> int:
    """30 traces (17 ATT&CK, 13 NVD) from the committed round-2 selection; no IDs or metadata in the text file; the key is separate."""
    import random
    import subprocess

    dirty = subprocess.run(["git", "status", "--porcelain", "docs/m5_v2_selection_rule.md", "scripts/m5_rules.py", "scripts/m5_v2.py"], cwd=ROOT, capture_output=True, text=True).stdout
    if dirty.strip():
        print("the selection rule or its code is not committed; nothing exported:\n" + dirty)
        return 1
    rows = {r["id"]: r for r in M.all_rows()}
    traces = [json.loads(line) for line in (OUT / "traces_candidate.jsonl").read_text().splitlines()]
    spent = set()
    for f in (ROOT / "outputs/m5_full/independent_read_30_key.tsv", OUT / "independent_read_30_v2_key.tsv"):
        spent |= {line.split("\t")[2 if "m5_full" in str(f) else 1] for line in f.read_text().splitlines()[1:]}
    for f in (ROOT / "outputs/m5_full/audit100.txt", OUT / "audit100_drawn.txt"):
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
    (OUT / "independent_read_30_v3.txt").write_text("\n----------------------------------------\n".join(blocks))
    (OUT / "independent_read_30_v3_key.tsv").write_text("number\tid\tsample\n" + "\n".join(key) + "\n")
    print(f"exported {len(pick)} traces, seed {seed}; families {dict(collections.Counter(rows[t['id']]['family'] for t in pick))}; prompts overlapping the spent files: {sum(t['id'] in spent for t in pick)}; spent prompts {len(spent)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for f in ("go", "score", "score2", "export30", "audit", "freeze"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--exception", metavar="DECISION")
    ap.add_argument("--rpm", type=float, default=100.0)
    ap.add_argument("--pause-usd", type=float, default=3.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.go:
        (OUT / "PAUSED.txt").unlink(missing_ok=True)
        return M.send(ARM, M.all_rows(), OUT / "arm_B.jsonl", "v2 arm B x8", rpm=a.rpm, stop_usd=a.pause_usd, watch=True)
    if a.score:
        out = []
        code = score(lambda *x: out.append(" ".join(str(i) for i in x)))
        (OUT / "score_report.txt").write_text("\n".join(out) + "\n")
        print("\n".join(out))
        return code
    if a.score2:
        out = []
        code = score2(lambda *x: out.append(" ".join(str(i) for i in x)))
        (OUT / "score_report_r2.txt").write_text("\n".join(out) + "\n")
        print("\n".join(out))
        return code
    if a.export30:
        return export30(20261224)
    if a.audit:
        return audit()
    if a.freeze:
        return freeze_exception(a.exception) if a.exception is not None else freeze()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
