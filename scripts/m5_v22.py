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
        if not f.name.startswith("m5_v22"):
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review", type=int)
    a = ap.parse_args()
    if a.review is not None:
        return review(a.review)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
