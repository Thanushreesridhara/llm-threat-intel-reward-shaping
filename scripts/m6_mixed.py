"""Why does one set have fewer mixed prompts? Descriptive only: written after scripts/m6_choice.py had given its result,
so it is not part of the choice rule. Runs no model; prints shares only.

  m6_mixed.py     per prompt of SFT-choice (5 answers): always, sometimes or never right, whether the most frequent
                  answer is right, how many different answers; then quote minus v24, with the interval of the rule
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m6_choice as M  # noqa: E402

from ctirl.eval.stats import crossed_interval  # noqa: E402

COLUMNS = {"accuracy": "accuracy", "always": "always right", "mixed": "mixed", "never": "never right",
           "once": "right at least once", "vote": "most frequent answer right", "different": "different answers"}


def measures(answers: list[tuple[str, bool]]) -> dict[str, float]:
    """Of the (answer, right or not) pairs of one prompt. Equally frequent answers share the vote."""
    right = sum(ok for _, ok in answers)
    counts = Counter(a for a, _ in answers)
    top = [a for a, n in counts.items() if n == max(counts.values())]
    good = {a for a, ok in answers if ok}
    return {"accuracy": right / len(answers), "always": right == len(answers), "mixed": 0 < right < len(answers),
            "never": right == 0, "once": right > 0, "vote": sum(a in good for a in top) / len(top),
            "different": len(counts)}


def table(rows: list[dict]) -> dict[str, np.ndarray]:
    """{measure: values of all prompts, in the order of their IDs}"""
    by: dict = defaultdict(list)
    for r in rows:
        by[r["id"]].append((r["outcome_4096"]["answer"] or "none", r["outcome_4096"]["type"] == "exact"))
    per = [measures(by[i]) for i in sorted(by)]
    return {k: np.array([p[k] for p in per], dtype=float) for k in COLUMNS}


def main() -> int:
    got = {d: [table(M.read_eval(M.eval_dir(d, s), "sft-choice")) for s in M.SEEDS] for d in M.SETS}

    def text(k: str, x: float) -> str:
        return f"{x:.2f}" if k == "different" else f"{100 * x:.1f}%"

    print("| model | " + " | ".join(COLUMNS.values()) + " |\n|" + "---|" * (len(COLUMNS) + 1))
    for d, runs in got.items():
        for s, t in zip(M.SEEDS, runs, strict=True):
            print(f"| {d}, seed {s} | " + " | ".join(text(k, t[k].mean()) for k in COLUMNS) + " |")
        print(f"| **{d}, mean** | " + " | ".join(text(k, np.mean([t[k].mean() for t in runs])) for k in COLUMNS) + " |")
    print("\nquote minus v24, 95% interval over prompts and seeds:")
    for k, name in COLUMNS.items():
        r = crossed_interval(np.stack([q[k] - v[k] for q, v in zip(got["quote"], got["v24"], strict=True)], axis=1))
        unit, scale = ("", 1) if k == "different" else (" points", 100)
        low, high = scale * r["ci_low"], scale * r["ci_high"]
        print(f"  {name}: {scale * r['delta']:+.2f}{unit}, {low:+.2f} to {high:+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
