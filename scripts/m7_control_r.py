# ruff: noqa: E501
"""Control arm R (D89): the credit values of C at the rates of C, given without looking at the ontology. Runs no model.

  m7_control_r.py ROLLOUTS --pool grpo --cut-tokens 1024      rates of C on Model A's rollouts, then R against C for the five training seeds
  m7_control_r.py outputs/m5_v2/arm_B.jsonl --pool sft --text-field content --answer-only      the same on the teacher's answers (proxy)

R pays 1.0 for the exact ID and -0.5 for an invalid one, like every arm. A wrong but valid answer gets one of C's credits (0.5, 0.4, 0.15,
0.05 or 0), picked by a fixed hash of prompt, answer and training seed, so that over the rollouts each value comes up as often as in C.
The same prompt, answer and seed always give the same credit. Rates are per family, because CWE and ATT&CK differ. Prompts with every
answer right are left out, as in the pruned pool. The parser and the rewards are the ones used in training (src/ctirl/rewards). Training stops an
answer at 1,024 tokens, so longer rollouts need --cut-tokens 1024; the script then also says how many prompts the cut moves in or out.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctirl.rewards import ontology  # noqa: E402

SEEDS = (42, 1337, 80085, 7, 2024)
VALUES = (ontology.PARENT, ontology.CHILD, ontology.SIBLING, ontology.SHARED_TACTIC)


def rates(credits_of_c: dict[str, list[float]]) -> dict[str, list[tuple[float, float]]]:
    """{family: [(value, share)]} over the wrong but valid answers; what is missing to 1 gets no credit."""
    return {f: [(v, Counter(c)[v] / len(c)) for v in VALUES] for f, c in credits_of_c.items() if c}


def credit(prompt_id: str, answer: str, seed: int, table: list[tuple[float, float]]) -> float:
    """The credit of R for a wrong but valid answer."""
    u = int.from_bytes(hashlib.sha256(f"{prompt_id}|{answer}|{seed}".encode()).digest()[:8], "big") / 2**64
    for value, share in table:
        if u < share:
            return value
        u -= share
    return ontology.DISCONNECTED


def read_rollouts(path: Path, pool: str, text_field: str = "completion", family: str | None = None) -> dict:
    """{prompt: (family, gold ID, [completions])}; the labels come from the frozen open pool."""
    import open_pools

    items, out = {i["id"]: i for i in open_pools.pool_items(pool)}, {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        item = items[row["id"]]
        if family in (None, item["family"]):
            out.setdefault(row["id"], (item["family"], item["gold"], []))[2].append(row[text_field] or "")
    return out


def score_prompts(prompts: dict, graphs: dict, answer_only: bool) -> dict:
    """{prompt: (family, [answer], C, B', shared terms)} with the parser and the rewards used in training."""
    from ctirl.rewards.brevity import reward_brevity
    from ctirl.rewards.composite import ARMS
    from ctirl.rewards.format import reward_format
    from ctirl.rewards.graph import normalise_id
    from ctirl.rewards.parsing import primary_id

    out = {}
    for key, (family, gold, completions) in prompts.items():
        answers = [normalise_id(primary_id(c, family, thinking=not answer_only)) for c in completions]
        c_term, b_term = (np.array([ARMS[arm][family](a, gold, graphs[family]) for a in answers]) for arm in ("ontology", "binary"))
        shared = np.array([0.0 if answer_only else reward_format(c) + reward_brevity(c) for c in completions])
        out[key] = (family, answers, c_term, b_term, shared)
    return out


def always_exact(scored: dict) -> set:
    """The prompts that the pruning drops: every answer earns the exact credit."""
    return {k for k, v in scored.items() if (v[2] == ontology.EXACT).all()}


def wrong_but_valid(c: np.ndarray) -> np.ndarray:
    return (c != ontology.EXACT) & (c != ontology.INVALID)


def row_of_r(key: str, answers: list[str], c: np.ndarray, seed: int, table: list) -> np.ndarray:
    return np.array([credit(key, a, seed, table) if w else x for a, x, w in zip(answers, c, wrong_but_valid(c), strict=True)])


def measures(groups: np.ndarray) -> tuple[float, float, float]:
    """Of prompts x group rewards: share of groups without reward variance, mean absolute advantage, RMS advantage."""
    a = groups - groups.mean(axis=1, keepdims=True)
    return float((np.ptp(groups, axis=1) < 1e-9).mean()), float(np.abs(a).mean()), float(np.sqrt((a**2).mean()))


def compare(scored: dict, seeds=SEEDS, group: int = 6, draws: int = 20, rng_seed: int = 0) -> dict:
    dropped = always_exact(scored)
    kept = {k: v for k, v in scored.items() if k not in dropped}
    by_family: dict = {}
    for family, _, c, _, _ in kept.values():
        by_family.setdefault(family, []).extend(c[wrong_but_valid(c)].tolist())
    table = rates(by_family)
    arms = {"C": {k: v[2] for k, v in kept.items()}, "B'": {k: v[3] for k, v in kept.items()}}
    arms |= {f"R, seed {s}": {k: row_of_r(k, v[1], v[2], s, table[v[0]]) if v[0] in table else v[2] for k, v in kept.items()} for s in seeds}
    rng, keys = np.random.default_rng(rng_seed), list(kept)
    picks = [np.stack([rng.choice(len(kept[k][2]), group, replace=False) for k in keys]) for _ in range(draws)]
    result = {"prompts": len(kept), "rates": table, "arms": {}}
    drawn_c = [np.stack([arms["C"][k][p] for k, p in zip(keys, pick, strict=True)]) for pick in picks]
    for name, rows in arms.items():
        wrong = np.concatenate([rows[k][wrong_but_valid(kept[k][2])] for k in keys])
        groups = [np.stack([rows[k][p] + kept[k][4][p] for k, p in zip(keys, pick, strict=True)]) for pick in picks]
        corr = np.mean([np.corrcoef((g - g.mean(axis=1, keepdims=True)).ravel(), (c - c.mean(axis=1, keepdims=True)).ravel())[0, 1] for g, c in zip(groups, drawn_c, strict=True)])
        some = np.mean([(rows[k][wrong_but_valid(kept[k][2])] > 0).any() for k in keys])
        result["arms"][name] = {"density": float((wrong > 0).mean()), "mean_credit": float(wrong.mean()), "prompts_with_credit": float(some),
                                **dict(zip(("zero_variance", "mean_abs", "rms"), np.mean([measures(g) for g in groups], axis=0).tolist(), strict=True)), "corr_c": float(corr)}
    return result


def main() -> int:
    from run_eval import pinned_graphs

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path)
    p.add_argument("--pool", choices=["sft", "grpo"], required=True)
    p.add_argument("--text-field", default="completion")
    p.add_argument("--family", choices=["attack", "cwe"])
    p.add_argument("--answer-only", action="store_true", help="the text has no think block: the ID term only")
    p.add_argument("--cut-tokens", type=int, metavar="N", help="score only the first N tokens of an answer")
    p.add_argument("--json", type=Path, help="also write the result, rates included, to this file")
    a = p.parse_args()
    prompts, graphs = read_rollouts(a.file, a.pool, a.text_field, a.family), pinned_graphs()
    scored = score_prompts(prompts, graphs, a.answer_only)
    if a.cut_tokens:
        from m7_advantages import cut_completions

        whole = always_exact(scored)
        cut_completions(prompts, a.cut_tokens)
        scored = score_prompts(prompts, graphs, a.answer_only)
        cut = always_exact(scored)
        print(f"every answer right: {len(cut)} prompts within {a.cut_tokens} tokens, {len(whole)} on the whole text; {len(cut ^ whole)} prompts differ\n")
    r = compare(scored)
    print(f"{r['prompts']} prompts (those with every answer right are left out); rates of C over wrong but valid answers:")
    for family, table in r["rates"].items():
        print(f"  {family}: " + ", ".join(f"{v:g}: {100 * s:.1f}%" for v, s in table) + f", none: {100 * (1 - sum(s for _, s in table)):.1f}%")
    print("\n| Arm | Wrong valid answers with credit | Mean credit | Prompts where a wrong answer earns credit | Groups with zero reward variance | Mean abs. advantage | RMS advantage | Correlation with C |\n|---|---|---|---|---|---|---|---|")
    for name, m in r["arms"].items():
        print(f"| {name} | {100 * m['density']:.1f}% | {m['mean_credit']:.4f} | {100 * m['prompts_with_credit']:.1f}% | {100 * m['zero_variance']:.1f}% | {m['mean_abs']:.3f} | {m['rms']:.3f} | {m['corr_c']:.3f} |")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
