# ruff: noqa: E501
"""Control arm R (D89, D91): the credit values of C, given without looking at the ontology. Runs no model.

  m7_control_r.py ROLLOUTS --pool grpo --cut-tokens 1024      both versions of R against C on Model A's rollouts, for the ten training seeds
  m7_control_r.py outputs/m5_v2/arm_B.jsonl --pool sft --text-field content --answer-only      the same on the teacher's answers (proxy)

R pays 1.0 for the exact ID and -0.5 for an invalid one, like every arm. A wrong but valid answer gets one of C's credits (0.5, 0.4, 0.15,
0.05 or 0). The same prompt, answer and seed always give the same credit.
  even       a hash of prompt, answer and training seed picks the credit, so that over the rollouts each value comes up as often as in C.
             The rates are per family, because CWE and ATT&CK differ.
  clustered  a hash of prompt and seed picks another kept prompt of the same family as donor; a hash of prompt, answer and seed picks one of
             the credits that C pays to the donor's wrong valid answers. So most wrong answers of a prompt earn something, or none do, as in C.
Rule (section 3 of reports/M7_plan.md): a version is allowed if for each of the ten seeds the share of wrong valid answers with credit is within
3 points of C and the mean credit within 10%. Of the allowed ones, the version is used whose share of groups without reward variance is closer
to that of C. If neither is allowed: stop and ask.

Prompts with every answer right are left out, as in the pruned pool. The parser and the rewards are the ones used in training
(src/ctirl/rewards). Training stops an answer at 1,024 tokens, so longer rollouts need --cut-tokens 1024; the script then also says how many
prompts the cut moves in or out.
"""

import argparse
import hashlib
import json
import sys
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctirl.rewards import ontology  # noqa: E402

SEEDS = (42, 1337, 80085, 7, 2024, 11, 101, 555, 3407, 9001)
VERSIONS = ("even", "clustered")
DENSITY_POINTS, SIZE_SHARE = 3.0, 0.10  # the limits of the plan, approved in D91
VALUES = (ontology.PARENT, ontology.CHILD, ontology.SIBLING, ontology.SHARED_TACTIC)


def rates(credits_of_c: dict[str, list[float]]) -> dict[str, list[tuple[float, float]]]:
    """{family: [(value, share)]} over the wrong but valid answers; what is missing to 1 gets no credit."""
    return {f: [(v, Counter(c)[v] / len(c)) for v in VALUES] for f, c in credits_of_c.items() if c}


def fraction(*parts) -> float:
    """A fixed number from 0 to 1 for these parts."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big") / 2**64


def credit(prompt_id: str, answer: str, seed: int, table: list[tuple[float, float]]) -> float:
    """The credit of the even version for a wrong but valid answer."""
    u = fraction(prompt_id, answer, seed)
    for value, share in table:
        if u < share:
            return value
        u -= share
    return ontology.DISCONNECTED


def donor_of(prompt_id: str, seed: int, donors: list[str]) -> str:
    """Another prompt from the sorted list of possible donors of the family; each is equally likely."""
    place = bisect_left(donors, prompt_id)
    listed = place < len(donors) and donors[place] == prompt_id
    pick = int(fraction(prompt_id, seed) * (len(donors) - listed))
    return donors[pick + (listed and pick >= place)]


def donated(prompt_id: str, answer: str, seed: int, credits_of_donor: list[float]) -> float:
    """The credit of the clustered version for a wrong but valid answer: one of the donor's, repeats included."""
    return credits_of_donor[int(fraction(prompt_id, answer, seed) * len(credits_of_donor))]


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


def row_of_r(key: str, answers: list[str], c: np.ndarray, seed: int, source: list, rule=credit) -> np.ndarray:
    """The ID term of R for the answers of one prompt; source is the table of rates (even) or the donor's credits (clustered)."""
    return np.array([rule(key, a, seed, source) if w else x for a, x, w in zip(answers, c, wrong_but_valid(c), strict=True)])


def rows_of_r(kept: dict, version: str, seed: int, table: dict, pots: dict, donors: dict) -> dict:
    """{prompt: ID terms of R}. pots = {prompt: C's credits for its wrong valid answers}, donors = {family: sorted prompts with such answers}."""
    out = {}
    for k, (family, answers, c, _, _) in kept.items():
        if not wrong_but_valid(c).any():
            out[k] = c
        elif version == "even":
            out[k] = row_of_r(k, answers, c, seed, table[family])
        else:
            out[k] = row_of_r(k, answers, c, seed, pots[donor_of(k, seed, donors[family])], donated)
    return out


def measures(groups: np.ndarray) -> tuple[float, float, float]:
    """Of prompts x group rewards: share of groups without reward variance, mean absolute advantage, RMS advantage."""
    a = groups - groups.mean(axis=1, keepdims=True)
    return float((np.ptp(groups, axis=1) < 1e-9).mean()), float(np.abs(a).mean()), float(np.sqrt((a**2).mean()))


def compare(scored: dict, seeds=SEEDS, group: int = 6, draws: int = 20, rng_seed: int = 0) -> dict:
    dropped = always_exact(scored)
    kept = {k: v for k, v in scored.items() if k not in dropped}
    pots = {k: v[2][wrong_but_valid(v[2])].tolist() for k, v in kept.items() if wrong_but_valid(v[2]).any()}
    donors = {f: sorted(k for k in pots if kept[k][0] == f) for f in sorted({kept[k][0] for k in pots})}
    table = rates({f: [x for k in keys for x in pots[k]] for f, keys in donors.items()})
    arms = {"C": {k: v[2] for k, v in kept.items()}, "B'": {k: v[3] for k, v in kept.items()}}
    arms |= {f"R {v}, seed {s}": rows_of_r(kept, v, s, table, pots, donors) for v in VERSIONS for s in seeds}
    rng, keys = np.random.default_rng(rng_seed), list(kept)
    picks = [np.stack([rng.choice(len(kept[k][2]), group, replace=False) for k in keys]) for _ in range(draws)]
    result = {"prompts": len(kept), "without_wrong_valid": len(kept) - len(pots), "rates": table, "arms": {}}
    drawn_c = [np.stack([arms["C"][k][p] for k, p in zip(keys, pick, strict=True)]) for pick in picks]
    for name, rows in arms.items():
        wrong = np.concatenate([rows[k][wrong_but_valid(kept[k][2])] for k in keys])
        groups = [np.stack([rows[k][p] + kept[k][4][p] for k, p in zip(keys, pick, strict=True)]) for pick in picks]
        corr = np.mean([np.corrcoef((g - g.mean(axis=1, keepdims=True)).ravel(), (c - c.mean(axis=1, keepdims=True)).ravel())[0, 1] for g, c in zip(groups, drawn_c, strict=True)])
        some = np.mean([(rows[k][wrong_but_valid(kept[k][2])] > 0).any() for k in keys])
        result["arms"][name] = {"density": float((wrong > 0).mean()), "mean_credit": float(wrong.mean()), "prompts_with_credit": float(some),
                                **dict(zip(("zero_variance", "mean_abs", "rms"), np.mean([measures(g) for g in groups], axis=0).tolist(), strict=True)), "corr_c": float(corr)}
    return result | {"choice": choose(result["arms"])}


def choose(arms: dict) -> dict:
    """The rule of section 3 of the plan: which version of R is used, from the measures of C and of R for every seed."""
    c, out = arms["C"], {"versions": {}}
    for version in VERSIONS:
        rows = [m for name, m in arms.items() if name.startswith(f"R {version},")]
        density = [100 * abs(m["density"] - c["density"]) for m in rows]
        size = [abs(m["mean_credit"] / c["mean_credit"] - 1) if c["mean_credit"] else float("inf") for m in rows]
        out["versions"][version] = {"seeds": len(rows), "worst_density_points": max(density), "worst_size_share": max(size),
                                    "allowed": max(density) <= DENSITY_POINTS and max(size) <= SIZE_SHARE,
                                    "zero_variance_gap": abs(float(np.mean([m["zero_variance"] for m in rows])) - c["zero_variance"])}
    allowed = [v for v in VERSIONS if out["versions"][v]["allowed"]]
    return out | {"use": min(allowed, key=lambda v: out["versions"][v]["zero_variance_gap"]) if allowed else None}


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
    print(f"\n{r['without_wrong_valid']} of the prompts have no wrong valid answer: they get no credit in any version and cannot be donors")
    for version, m in r["choice"]["versions"].items():
        print(f"R {version}: largest gap to C over {m['seeds']} seeds {m['worst_density_points']:.2f} points in density (limit {DENSITY_POINTS:g}) and {100 * m['worst_size_share']:.1f}% in mean credit "
              f"(limit {100 * SIZE_SHARE:.0f}%): {'allowed' if m['allowed'] else 'NOT ALLOWED'}; mean gap in groups without variance {100 * m['zero_variance_gap']:.2f} points")
    print(f"VERSION OF R: {r['choice']['use'] or 'neither is within the limits, STOP AND ASK'}")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
