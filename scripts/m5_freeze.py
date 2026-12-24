"""Re-score the arm B run with the D72 rules, report coverage, and freeze the SFT trace set. Idempotent and resumable.

  m5_freeze.py            re-score, print the report (also saved to outputs/m5_full/freeze_report.txt), freeze if not yet frozen
  m5_freeze.py --check    verify the frozen file against its recorded hash

The frozen file is outputs/m5_full/sft_traces_v1.jsonl (local, read-only, never committed); only its SHA-256 and counts go in
data/manifests/m5_sft_traces.json. If the file exists the script verifies it and refuses to overwrite it.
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
import m5_full as M  # noqa: E402
import m5_pilot as P  # noqa: E402

P.PROMPT_SET = "v1"  # the v1 traces were written and scored under the v1 wording (D73)
FROZEN = M.OUT / "sft_traces_v1.jsonl"
MANIFEST = M.ROOT / "data/manifests/m5_sft_traces.json"
OLD_TA = re.compile(r"\bTA\d{4}\b")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent_flags(rows):
    from m4_counts import ATTACK, CWE_ZIP, RAW

    from ctirl.rewards.cwe import load_cwe_graph
    from ctirl.rewards.graph import load_attack_graph

    ga, gc = load_attack_graph(RAW / ATTACK["17.1"]), load_cwe_graph(CWE_ZIP)
    return {r["gold"]: bool(list((ga if r["family"] == "attack" else gc).successors(r["gold"]))) for r in rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        rec = json.loads(MANIFEST.read_text())
        ok = FROZEN.exists() and sha(FROZEN) == rec["sha256"]
        print("frozen SFT trace set", "MATCHES" if ok else "DIFFERS FROM", "its recorded hash", rec["sha256"])
        return 0 if ok else 1
    out = []
    emit = lambda *x: out.append(" ".join(str(i) for i in x))  # noqa: E731
    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    js = M.judged("B", M.OUT / "arm_B.jsonl", by)
    n = len(js)

    # per-rule effect on calls. old rule set = D68 with the old tactic-ID pattern
    base_ok = lambda j: j["format"] and j["valid_id"] and j["exact"] and j["short"] and not j["length_finish"]  # noqa: E731
    def think_of(j):
        m = re.search(r"<think>(.*?)</think>", j["trace"], re.DOTALL)
        return m.group(1).strip() if m else ""
    tactic_ids = P.pinned_sets()[3]
    for _, j in js:
        extra = [f"tactic-id:{m}" for m in OLD_TA.findall(think_of(j)) if m not in tactic_ids and not re.fullmatch(r"TA0\d{3}", m)]
        j["old_leak"] = j["leak"] + extra
    kept_old = [(r, j) for r, j in js if base_ok(j) and not j["old_leak"]]
    readmit = [(r, j) for r, j in js if base_ok(j) and not j["leak"] and j["old_leak"]]
    pool = [(r, j) for r, j in js if base_ok(j) and not j["leak"]]  # after the TA fix, before the new rules
    rem_copy = [(r, j) for r, j in pool if j["copy"]]
    rem_meta = [(r, j) for r, j in pool if j["meta"]]
    both = [(r, j) for r, j in pool if j["copy"] and j["meta"]]
    kept_new = [(r, j) for r, j in pool if not j["copy"] and not j["meta"]]
    emit(f"calls {n}; kept under the D68 rules with the old TA pattern: {len(kept_old)}")
    emit(f"TA2541 fix: leakage calls before {sum(bool(j['old_leak']) for _, j in js)}, after {sum(bool(j['leak']) for _, j in js)}; calls readmitted as kept: {len(readmit)}")
    emit(f"after the fix: {len(pool)} kept calls")
    emit(f"rule 'verbatim instruction copy' (a run of {P.COPY_WORDS} or more words from the teacher instructions in the think block): removes {len(rem_copy)} calls")
    for k in (5, 8):
        emit(f"   sensitivity: run of {k} words removes {sum(P.copies_instruction(think_of(j), 'nonthink', k) for _, j in pool)} calls")
    emit(f"rule 'version meta-talk' (v17.1, CWE 4.17, pinned, 'exists in ...', 'in the pinned version'): removes {len(rem_meta)} calls; both rules {len(both)}; either {len(rem_copy) + len(rem_meta) - len(both)}")
    emit(f"kept calls after all rules: {len(kept_new)} of {n} ({100 * len(kept_new) / n:.1f}%); NVD {sum(by[r['id']]['family'] == 'cwe' for r, _ in kept_new)}, ATT&CK {sum(by[r['id']]['family'] == 'attack' for r, _ in kept_new)}")
    ex = collections.Counter(m.group(0).lower() for _, j in rem_meta for m in [P._META.search(think_of(j))] if m)
    emit("most common version meta-talk strings:", dict(ex.most_common(6)))
    pt_old = len({r["id"] for r, _ in kept_old})
    # selection and coverage
    by_, traces, per, _, _ = M.pick(rows)
    pf = parent_flags(rows)
    emit(f"\nprompts with a kept trace: before the D72 rules {pt_old} (calls) -> after {len(per)} of {len(rows)}; kept traces after the 2-per-prompt cap {len(traces)}; prompts without a trace {len(rows) - len(per)}")
    emit(f"chatter flag on kept traces {sum(t['chatter'] for t in traces)} of {len(traces)}; prompt version {M.PROMPT_VERSION}")
    emit(f"leakage in all {n} calls (after the TA fix) {sum(bool(j['leak']) for _, j in js)} ({100 * sum(bool(j['leak']) for _, j in js) / n:.2f}%); format valid {100 * sum(j['format'] for _, j in js) / n:.1f}%")
    stats = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        keys = [f"label {r['gold']}", "parent-level gold" if pf[r["gold"]] else "leaf gold", f"family {r['family']}"] + (
            [f"tactic {t}" for t in r["tactics"]] if r["family"] == "attack" else [f"CWE branch {b}" for b in r["roots"]])
        for k in keys:
            stats[k][0] += 1
            stats[k][1] += r["id"] in per
            stats[k][2] += len(per.get(r["id"], []))
    for pre, title in (("family ", "family"), ("tactic ", "tactic"), ("CWE branch ", "CWE branch"), ("", "parent-level or leaf gold")):
        emit(f"\nby {title} (prompts with a trace / prompts; traces):")
        for k, (x, y, z) in sorted(stats.items()):
            if (pre and k.startswith(pre)) or (not pre and k in ("parent-level gold", "leaf gold")):
                emit(f"  {k[len(pre):]}: {y}/{x} ({100 * y / x:.0f}%), {z} traces")
    emit("\nnamed parent-level labels (prompts with a trace / prompts):")
    for lab in ("CWE-119", "CWE-77", "CWE-74", "CWE-668", "CWE-284", "CWE-20", "CWE-200", "T1003", "T1059", "T1071"):
        v = stats.get(f"label {lab}")
        emit(f"  {lab}: {v[1]}/{v[0]}, {v[2]} traces" if v else f"  {lab}: not in the SFT pool")
    labs = {k: v for k, v in stats.items() if k.startswith("label ")}
    parents = {k for k in labs if pf[k[6:]]}
    emit(f"\nlabels: {len(labs)} in the pool, {sum(v[1] > 0 for v in labs.values())} with a trace; parent-level labels {len(parents)} (with a trace {sum(labs[k][1] > 0 for k in parents)}); leaf labels {len(labs) - len(parents)} (with a trace {sum(v[1] > 0 for k, v in labs.items() if k not in parents)})")
    emit(f"labels with at least 5 prompts: {sum(v[0] >= 5 for v in labs.values())}; fully covered {sum(v[0] >= 5 and v[1] == v[0] for v in labs.values())}; under 50% covered {sum(v[0] >= 5 and v[1] / v[0] < 0.5 for v in labs.values())}")
    with open(M.OUT / "per_label_v2.tsv", "w") as f:
        f.write("label\tparent_level\tprompts\twith_trace\ttraces\n")
        for k, v in sorted(labs.items()):
            f.write(f"{k[6:]}\t{k in parents}\t{v[0]}\t{v[1]}\t{v[2]}\n")
    (M.OUT / "no_trace_v2.txt").write_text("\n".join(f"{i}\t{by[i]['gold']}" for i in sorted(by) if i not in per) + "\n")
    # freeze
    body = "".join(json.dumps(t, sort_keys=True) + "\n" for t in traces)
    digest = hashlib.sha256(body.encode()).hexdigest()
    if FROZEN.exists():
        emit(f"\nfrozen file exists; hash {sha(FROZEN)}; this run would write {digest}; {'identical, nothing to do' if sha(FROZEN) == digest else 'DIFFERENT: the frozen file is not overwritten (changing it is an amendment that needs the owner)'}")
    else:
        FROZEN.write_text(body)
        os.chmod(FROZEN, 0o444)
        rec = {"file": "outputs/m5_full/sft_traces_v1.jsonl (local, not committed)", "sha256": digest, "traces": len(traces), "prompts_with_trace": len(per),
               "prompts_without_trace": len(rows) - len(per), "teacher": "deepseek/deepseek-v4.1-flash-1214 via deepinfra/fp8, reasoning off (arm B)",
               "prompt_version": M.PROMPT_VERSION, "rules": "D68 keep rules, D72 TA pattern fix, D72 instruction-copy rule (6-word run), D72 version meta-talk rule",
               "max_traces_per_prompt": M.KEEP_MAX}
        MANIFEST.write_text(json.dumps(rec, indent=1) + "\n")
        os.chmod(MANIFEST, 0o444)
        emit(f"\nFROZEN: {len(traces)} traces, sha256 {digest}")
    text = "\n".join(out)
    (M.OUT / "freeze_report.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
