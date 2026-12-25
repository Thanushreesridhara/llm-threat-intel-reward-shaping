# ruff: noqa: E501
"""Why does one set have fewer mixed prompts? Descriptive only: written after scripts/m6_choice.py had given its result,
so it is not part of the choice rule. Runs no model; prints shares only.

  m6_mixed.py     per prompt of SFT-choice (5 answers): always, sometimes or never right, whether the most frequent
                  answer is right, how many different answers; then quote minus v24, with the interval of the rule
  m6_mixed.py --temperature-test
                  the test of section 7 of reports/M6.md (D93): the seed-42 models again, at temperature 1.0.
                  The rule was committed before the test. Exit code 0: passed, 3: stop and report
  m6_mixed.py --dev-format
                  Dev-Select: how much of the gap between B1 and the quote model is the format of the answer (D93)
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m6_choice as M  # noqa: E402
import run_eval as E  # noqa: E402, N812

from ctirl.eval.stats import crossed_interval, paired_bootstrap  # noqa: E402

FORMAT_LIMIT = 0.99
TESTED = E.SAMPLING | {"temperature": 1.0}  # fixed here: training itself samples at 0.6 since D99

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


def passes(mixed: dict, format_valid: float) -> bool:
    """The rule: the 95% interval of the difference in mixed prompts, over prompts, is not entirely below 0, and at least
    99% of the answers have a valid format."""
    return mixed["ci_high"] >= 0 and format_valid >= FORMAT_LIMIT


def temperature_test() -> int:
    warm = {d: M.ROOT / f"outputs/m6/eval/{d}_42_t1" for d in M.SETS}  # v24 is for information only
    folders = {f"{d}, 0.6": M.eval_dir(d, 42) for d in M.SETS} | {f"{d}, 1.0": f for d, f in warm.items() if (f / "sft-choice.jsonl").exists()}
    cfg = {n: json.loads((f / "config.json").read_text()) for n, f in folders.items()}
    for n, c in cfg.items():
        same = cfg[n.split(",")[0] + ", 0.6"]
        assert c["sampling"] == (TESTED if n.endswith("1.0") else same["sampling"])
        assert {k: v for k, v in c.items() if k not in ("sampling", "config_hash")} == {k: v for k, v in same.items() if k not in ("sampling", "config_hash")}
    rows = {n: M.read_eval(f, "sft-choice") for n, f in folders.items()}
    t = {n: table(r) for n, r in rows.items()}
    valid = {n: float(np.mean([x["outcome_4096"]["format_valid"] for x in r])) for n, r in rows.items()}
    print("| model with seed 42, temperature | " + " | ".join(COLUMNS.values()) + " | valid format |\n|" + "---|" * (len(COLUMNS) + 2))
    for n, v in t.items():
        print(f"| {n} | " + " | ".join(text(k, v[k].mean()) for k in COLUMNS) + f" | {100 * valid[n]:.2f}% |")
    print("\nmixed prompts at 1.0 minus those of v24 at 0.6, 95% interval over the prompts:")
    gaps = {n: paired_bootstrap(v["mixed"].tolist(), t["v24, 0.6"]["mixed"].tolist()) for n, v in t.items() if n.endswith("1.0")}
    for n, r in gaps.items():
        print(f"  {n}: {100 * r['delta']:+.2f} points, {100 * r['ci_low']:+.2f} to {100 * r['ci_high']:+.2f}" + (" (information only)" if n.startswith("v24") else ""))
    ok = passes(gaps["quote, 1.0"], valid["quote, 1.0"])
    print(f"\nquote at 1.0: {'PASSED' if ok else 'FAILED, stop and report'}")
    return 0 if ok else 3


def explains(answer: str) -> bool:
    """One of each tag, but text between the reasoning and the answer tag, which the required format does not allow."""
    return all(answer.count(t) == 1 for t in ("<think>", "</think>", "<answer>", "</answer>")) and bool(answer.split("</think>")[1].split("<answer>")[0].strip())


def by_format(rows: list[dict], other: list[dict]) -> dict[str, float]:
    """One model's answers split by valid format, at 4,096 tokens. `same`: how often the other model is right on the prompts of the valid
    answers, each prompt counted once per valid answer. `strict`: right and in the valid format, as a share of all answers."""
    right, out = lambda r: r["score_4096"], [r["outcome_4096"] for r in rows]
    valid = [r for r, o in zip(rows, out, strict=True) if o["format_valid"]]
    rest = [r for r, o in zip(rows, out, strict=True) if not o["format_valid"]]
    exists = [r for r, o in zip(rows, out, strict=True) if o["type"] != "invalid"]
    of = defaultdict(list)
    for r in other:
        of[r["id"]].append(right(r))
    mean = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
    return {"answers": len(rows), "cut": sum(r["finish"] == "length" for r in rows), "explains": sum(explains(r["completion"]) for r in rest), "valid": len(valid) / len(rows), "all": mean([right(r) for r in rows]),
            "in_valid": mean([right(r) for r in valid]), "in_rest": mean([right(r) for r in rest]), "in_existing": mean([right(r) for r in exists]),
            "strict": sum(right(r) for r in valid) / len(rows), "same": mean([mean(of[r["id"]]) for r in valid])}


def dev_format() -> int:
    b1, quote = (M.read_eval(M.ROOT / f"outputs/m6/eval/{f}_dev", "dev-select") for f in ("b1", "quote_42"))
    print("| model, family | answers | cut at 4,096 tokens | explanation before the answer tag | valid format | right | right among valid format | right among the others | right among existing IDs | right and valid, of all "
          "| the other model on the prompts of the valid answers |\n|" + "---|" * 11)
    for name, mine, other in (("B1", b1, quote), ("quote", quote, b1)):
        for family in ("all", "cwe", "attack"):
            v = by_format(*([r for r in rows if family in ("all", r["family"])] for rows in (mine, other)))
            print(f"| {name}, {family} | {v['answers']} | {v['cut']} | {v['explains']} | " + " | ".join(f"{100 * v[k]:.1f}%" for k in ("valid", "all", "in_valid", "in_rest", "in_existing", "strict", "same")) + " |")
    return 0


def text(k: str, x: float) -> str:
    return f"{x:.2f}" if k == "different" else f"{100 * x:.1f}%"


def main() -> int:
    if sys.argv[1:] == ["--temperature-test"]:
        return temperature_test()
    if sys.argv[1:] == ["--dev-format"]:
        return dev_format()
    if sys.argv[1:]:
        raise SystemExit(__doc__)
    got = {d: [table(M.read_eval(M.eval_dir(d, s), "sft-choice")) for s in M.SEEDS] for d in M.SETS}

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
