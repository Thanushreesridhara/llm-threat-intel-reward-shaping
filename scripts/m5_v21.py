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
_MARK = r"(?:,\s*)?(?:(?:such as|like|e\.g\.,?|i\.e\.,?|for example|including|named|called)\s*)?\(?\s*(?:(?:the|a|an|CWE|technique|weakness|class|ID)\s+){0,3}"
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review", type=int)
    a = ap.parse_args()
    if a.review:
        sys.exit(review(a.review))
