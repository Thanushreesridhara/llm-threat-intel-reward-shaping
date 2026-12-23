"""100-trace audit set from the frozen SFT traces, stratified, plus a 30-trace metadata-free file for the owner's independent read.

  m5_audit.py --select     write outputs/m5_full/audit100.txt (full read, with strata) and outputs/m5_full/independent_read_30.txt
                           (30 of the 100: item text and trace only; no ID, label, teacher or stratum) plus a local key file
  Strata (seed 42, no trace twice): recovered (kept only because of the TA2541 fix), rare label (label with at most 5 SFT prompts),
  parent-level gold label (the label has children in the pinned graph), then random fill to 100.
All outputs are local and git-ignored (outputs/). Nothing here is committed.
"""

# ruff: noqa: E501
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_freeze as F  # noqa: E402
import m5_full as M  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.parse_args()
    rows = M.all_rows()
    by = {r["id"]: r for r in rows}
    traces = [json.loads(line) for line in F.FROZEN.read_text().splitlines()]
    pf = F.parent_flags(rows)
    label_prompts = {}
    for r in rows:
        label_prompts[r["gold"]] = label_prompts.get(r["gold"], 0) + 1
    # recovered: arm B calls kept only after the TA fix
    tactic_ids = F.P.pinned_sets()[3]
    js = M.judged("B", M.OUT / "arm_B.jsonl", by)
    rec_keys = set()
    for r, j in js:
        m = F.re.search(r"<think>(.*?)</think>", j["trace"], F.re.DOTALL)
        old_extra = [x for x in F.OLD_TA.findall(m.group(1) if m else "") if x not in tactic_ids and not F.re.fullmatch(r"TA0\d{3}", x)]
        if j["kept"] and old_extra:
            rec_keys.add((r["id"], r["sample"]))
    rng = random.Random(42)
    chosen, seen = [], set()

    def take(label, cands, n):
        cands = [t for t in cands if (t["id"], t["sample"]) not in seen]
        rng.shuffle(cands)
        for t in cands[:n]:
            seen.add((t["id"], t["sample"]))
            chosen.append((label, t))

    take("recovered", [t for t in traces if (t["id"], t["sample"]) in rec_keys], 10)
    take("rare-label", [t for t in traces if label_prompts[by[t["id"]]["gold"]] <= 5], 35)
    take("parent-level", [t for t in traces if pf[by[t["id"]]["gold"]]], 35)
    take("random", traces, 100 - len(chosen))
    rng.shuffle(chosen)
    lines, key = [], []
    for k, (label, t) in enumerate(chosen, 1):
        r = by[t["id"]]
        lines.append(f"=== [{k}] {t['id']} stratum {label} gold {r['gold']} parent-level {pf[r['gold']]} think_tokens {t['think_tokens']} chatter {t['chatter']}\nTEXT: {r['text'][:600]}\n{t['trace']}\n")
    (M.OUT / "audit100.txt").write_text("\n".join(lines))
    pick30 = random.Random(43).sample(range(len(chosen)), 30)
    blocks = []
    for n, i in enumerate(pick30, 1):
        label, t = chosen[i]
        blocks.append(f"[{n}]\nDescription:\n{by[t['id']]['text'].strip()}\n\nResponse:\n{t['trace']}\n")
        key.append(f"{n}\t{i + 1}\t{t['id']}\t{t['sample']}")
    (M.OUT / "independent_read_30.txt").write_text("\n----------------------------------------\n".join(blocks))
    (M.OUT / "independent_read_30_key.tsv").write_text("number\taudit100_number\tid\tsample\n" + "\n".join(key) + "\n")
    print("strata", dict(__import__("collections").Counter(s for s, _ in chosen)), "families", dict(__import__("collections").Counter(by[t['id']]['family'] for _, t in chosen)), "recovered available", len(rec_keys & {(t['id'], t['sample']) for t in traces}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
