"""M5 v2.3 candidate (D78): v2.2 without a D77-flagged trace wherever its prompt also has a clean one. Local outputs only; freezes nothing.

  m5_v23.py --build   write outputs/m5_v2/traces_candidate_v23.jsonl, the list of flagged traces that stay, and the gates
"""

# ruff: noqa: E501
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_full as M  # noqa: E402
import m5_v2 as V  # noqa: E402
import m5_v22 as W  # noqa: E402

OUT = V.OUT
CAND = OUT / "traces_candidate_v23.jsonl"


def ranked(js) -> dict:
    """Kept calls of each prompt in the v2.2 order (D77 preference, then the D74 order), distinct trace texts only."""
    by_prompt = collections.defaultdict(list)
    for r, j in js:
        if j["kept"]:
            by_prompt[r["id"]].append((r, j))
    out = {}
    for i in sorted(by_prompt):
        seen, out[i] = set(), []
        for r, j in sorted(by_prompt[i], key=lambda x: (bool(x[1]["mc_false"]), x[1]["unverifiable"] > 0, bool(x[1]["r2"]["boilerplate"]), not x[1]["span"], x[1]["hedges"], x[1]["think_tokens"], x[0]["sample"])):
            if j["trace"] not in seen:
                seen.add(j["trace"])
                out[i].append((r, j))
    return out


def select(rank: dict) -> dict:
    """Up to two traces per prompt; a flagged trace is taken only if the prompt has no clean one (D78)."""
    per = {}
    for i, xs in rank.items():
        clean = [x for x in xs if not x[1]["mc_false"]]
        per[i] = (clean or xs)[: M.KEEP_MAX]
    return per


def records(per: dict, source: str) -> list[dict]:
    return [{"id": i, "sample": r["sample"], "teacher": V.ARM, "model": r["model_returned"], "trace": j["trace"], "think_tokens": j["think_tokens"], "chatter": j["chatter"],
             "prompt_version": M.PROMPT_VERSION_V2, "source": source} for i, xs in per.items() for r, j in xs]


def build() -> int:
    rows, by, js = W.calls()
    v22 = [json.loads(line) for line in W.CAND.read_text().splitlines()]
    per = select(ranked(js))
    tr = records(per, "v2.3")
    key = lambda ts: {(t["id"], t["sample"]) for t in ts}  # noqa: E731
    bad = {(r["id"], r["sample"]) for r, j in js if j["mc_false"]}
    dropped, stay = key(v22) - key(tr), key(tr) & bad
    assert key(tr) <= key(v22) and dropped <= bad and {i for i, _ in key(tr)} == {i for i, _ in key(v22)}
    print(f"v2.2 {len(v22)} traces; dropped {len(dropped)} flagged traces next to a clean one; v2.3 {len(tr)} traces for {len(per)} prompts; prompts with 2 traces {sum(len(x) == 2 for x in per.values())}")
    print(f"flagged traces that stay (their prompt has no clean kept trace): {len(stay)}, in {len({i for i, _ in stay})} prompts; NVD {sum(by[i]['family'] == 'cwe' for i, _ in stay)}, ATT&CK {sum(by[i]['family'] == 'attack' for i, _ in stay)}")
    ok = W.gates(rows, per, V.F.parent_flags(rows), print)
    CAND.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in tr))
    (OUT / "v23_flagged_kept.tsv").write_text("id\tsample\n" + "".join(f"{i}\t{s}\n" for i, s in sorted(stay)))
    (OUT / "gates_v23.txt").write_text("pass\n" if ok else "fail\n")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    sys.exit(build() if ap.parse_args().build else ap.print_help())
