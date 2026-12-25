# ruff: noqa: E501
"""False relations between IDs in a model's output (D87). Rule text: docs/m6_relation_rule.md.

  m6_relations.py --read N   apply only the new check (N1) to the teacher's saved replies and print N flagged sentences for a hand read

Uses the checks of D73 to D77 unchanged (scripts/m5_rules.py, m5_v21.py, m5_v22_rules.py) and adds one: an ID that has no children in the
pinned graph is called the broader, more general or parent ID. No model is used. The code cannot read every sentence, so a rate is a lower bound.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_rules as R  # noqa: E402
import m5_v21 as D76  # noqa: E402
import m5_v22_rules as D77  # noqa: E402

UP = r"broader|more general|more generic|parent"
_NOUN = r"(?:(?:technique|weakness|class|category|entry|CWE|ID|one|the|a|an)\s+){0,2}"
_MARK = r"(?:\s*,?\s*(?:such as|like|e\.g\.,?|i\.e\.,?|for example,?|namely|named|called)\s+|\s*[(:]\s*|\s+)"
_ID = rf"(?P<id>{R.ANY_ID})(?![A-Za-z0-9]|\.\d)"
_NAME = r"(?:\s*\((?:[^()]|\([^()]*\))*\)|,\s+[A-Z][^.;,<>]{2,60},)?"
_THING = r"(?:\s+(?:technique|weakness|class|category|entry|CWE|ID|one))?"
UP_THEN_ID = re.compile(rf"\b(?P<up>{UP}){_THING}{_MARK}{_NOUN}\(?{_ID}", re.I)
ID_THEN_UP = re.compile(rf"(?<![A-Za-z0-9]){_ID}{_NAME}\s*,?\s*(?:which\s+)?(?:is|are|as|being|would be)\s+(?:(?:also|itself|only|just)\s+)?(?:(?:a|an|the|its)\s+)?(?P<up>{UP})\b(?!\s+(?:\w+\s+){{0,2}}(?:of|than|to)\b)", re.I)
_WORD = re.compile(rf"\b(?:{D76.DOWN}|{UP})\b", re.I)


def parent_of_nothing(text: str) -> list[dict]:
    """N1: 'the broader X', 'the parent X', 'X is the broader one', where X has no children in the pinned graph."""
    out = []
    for s in R._SENT.split(text):
        for rx in (UP_THEN_ID, ID_THEN_UP):
            for m in rx.finditer(s):
                clause = re.split(r"[,;:]", s[max(0, m.start("up") - 30) : m.start("up")])[-1]  # amendment 1: "does not state it, so the broader X" is a claim
                if D76._NEG.search(clause):
                    continue
                i = R.norm_id(m.group("id"))
                if R.has_children(i) is False:
                    out.append({"id": i, "up": m.group("up").lower(), "sentence": s.strip()})
    return out


def scanned(completion: str) -> str:
    """The think block; if there is no closed think block, the whole output without its tags."""
    m = re.search(r"<think>(.*?)</think>", completion, re.DOTALL)
    return m.group(1).strip() if m else re.sub(r"</?(?:think|answer)>", " ", completion).strip()


def states_a_relation(text: str) -> bool:
    """A sentence with a relation word and at least one ID or pinned name."""
    return any(_WORD.search(s) and D76._mentions(s) for s in R._SENT.split(text))


def false_relations(completion: str, chosen: str | None) -> dict[str, list]:
    """Every check that found a false relation, with what it found. Empty if none did."""
    text, chosen = scanned(completion), chosen or ""
    found = {
        "D73 parent or child claim": R.wrong_parents(text), "D73 relation claim": R.wrong_relations(text),
        "D74 parent without children": R.parent_without_children(text), "D74 descendant list": R.bad_descendants(text),
        "D74 related to itself": R.self_relations(text),
        "D76 one ID": [c["sentence"] for c in D76.single_id_claims(text, chosen) if c["false"]],
        "D77 two or more IDs": [c["sentence"] for c in D77.multi_id_claims(text, chosen)["claims"] if c["false"]],
        "N1 broader, but no children": [c["sentence"] for c in parent_of_nothing(text)],
    }
    return {k: v for k, v in found.items() if v}


def judge(completion: str, chosen: str | None) -> dict:
    false = false_relations(completion, chosen)
    return {"false": bool(false), "states": bool(false) or states_a_relation(scanned(completion)), "checks": sorted(false)}


def spent_prompts() -> set:
    """Prompts of earlier reads and audits (scripts/m5_v3.py keeps the list)."""
    import m5_v3

    return m5_v3.excluded({r["id"]: r for r in m5_v3.M.all_rows()})


def read(n: int, seed: int = 870102) -> int:
    import json
    import random

    import m5_v2 as V

    used, picked, flagged, total = spent_prompts(), [], 0, 0
    for line in (V.OUT / "arm_B.jsonl").read_text().splitlines():
        d = json.loads(line)
        total += 1
        hits = parent_of_nothing(d.get("reasoning") or "")  # amendment 1: the think block is in this field, `content` has the answer only
        flagged += bool(hits)
        if hits and d["id"] not in used:
            picked.append((d["id"], hits[0]))
    random.Random(seed).shuffle(picked)
    seen, k = set(), 0
    print(f"N1 on {total} teacher replies: {flagged} flagged ({100 * flagged / total:.1f}%); {len(picked)} of them on prompts not read before")
    for i, h in picked:
        if i in seen or k == n:
            continue
        seen.add(i)
        k += 1
        print(f"[{k}] {h['id']} called '{h['up']}': {h['sentence'][:420]}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--read", type=int, required=True)
    sys.exit(read(ap.parse_args().read))
