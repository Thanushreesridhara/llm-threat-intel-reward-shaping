# ruff: noqa: E501
"""The one check after seed 42 of B', C and R: has any arm moved from Model A? Rule: docs/m7_moved_rule.md. Runs no model.

  m7_moved.py      needs m7_grpo.py devselect for Bp, C and R with seed 42 and for --model-a

Prints "moved" or "not moved" for each arm, below that what the owner has let pass (a change of the conditions, a stop) if there is
anything, and nothing else. Writes the same to outputs/m7/moved.json, once. From the evaluation files it takes the item, the number of the
sample and the answer; it never looks at a gold ID, an answer type or a score. The exit code is 3, stop and ask, if no arm has moved or if
the weights of an arm are not finite numbers. Such an arm never counts as moved.
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import m7_grpo as X  # noqa: E402, N812

from ctirl.eval.stats import paired_bootstrap  # noqa: E402
from ctirl.train import grpo as G  # noqa: E402, N812

P = X.P
ROOT = HERE.parent
RULE = "docs/m7_moved_rule.md"
ARMS, SEED = ("Bp", "C", "R"), 42


def answers(folder: Path, samples: int, adapter: str) -> dict[str, list]:
    """{item: its answers in the order of the samples}, from an output folder of scripts/run_eval.py."""
    from run_eval import CAP, SAMPLING

    if not (folder / "dev-select.jsonl").exists():
        raise SystemExit(f"ABORT: no Dev-Select answers in {folder}")
    cfg = json.loads((folder / "config.json").read_text())
    want = {"system": "adapter", "samples": samples, "sampling": SAMPLING, "cap": CAP, "limit": None}
    if any(cfg.get(k) != v for k, v in want.items()) or cfg["adapter"]["adapter_sha256"] != adapter:
        raise SystemExit(f"ABORT: {folder} was made with other settings or by another model")
    found: dict = {}
    for row in G.read_jsonl(folder / "dev-select.jsonl"):
        found.setdefault(row["id"], {})[row["sample"]] = row["outcome_4096"]["answer"]
    if any(set(s) != set(range(samples)) for s in found.values()):
        raise SystemExit(f"ABORT: {folder} does not have {samples} answers for every item")
    return {k: [s[n] for n in range(samples)] for k, s in found.items()}


def distance(x: list, y: list) -> float:
    """Squared distance between the answer shares of two samples, without bias; 0 on average if one model made both."""
    def within(z: list) -> float:
        return sum(a == b for i, a in enumerate(z) for j, b in enumerate(z) if i != j) / (len(z) * (len(z) - 1))

    return within(x) + within(y) - 2 * sum(a == b for a in x for b in y) / (len(x) * len(y))


def moved(arm: dict, model: dict, second: dict) -> bool:
    if not arm.keys() == model.keys() == second.keys():
        raise SystemExit("ABORT: the answers are not for the same items")
    far, near = ([distance(sample[k], model[k]) for k in sorted(model)] for sample in (arm, second))
    return paired_bootstrap(far, near)["ci_low"] > 0


def main() -> int:
    if (reason := X.not_committed()) or P.committed(RULE, ROOT) is None:
        return X.refuse(reason or f"{RULE} is not committed")
    result = ROOT / "outputs/m7/moved.json"
    if result.exists():
        return X.refuse("the check was made already; its result is in outputs/m7/moved.json")
    if reason := X.why_not_yet("has an arm moved?", P.load_manifest(ROOT)):
        return X.refuse(reason)
    ten = answers(ROOT / "outputs/m7/devselect/model_a", 10, P.load_manifest(ROOT)["source"]["adapter_sha256"])
    model, second = {k: v[5:] for k, v in ten.items()}, {k: v[:5] for k, v in ten.items()}
    verdicts, notes = {}, {}
    for arm in ARMS:
        folder = ROOT / f"outputs/m7/runs/{arm}_{SEED}"
        last = G.read_jsonl(folder / "runs.jsonl")[-1]
        if last["finite_weights"]:
            verdicts[arm] = moved(answers(folder / f"devselect/step-{last['of']:04d}", 5, last["adapter_sha256"]), model, second)
        else:
            verdicts[arm], notes[arm] = False, " (its weights are not finite numbers, so it has no answers)"
    allowed = X.let_pass(P.load_manifest(ROOT))
    result.write_text(json.dumps({"moved": verdicts, "rule_sha256": hashlib.sha256((ROOT / RULE).read_bytes()).hexdigest(), "allowed_by_the_owner": allowed}, indent=1) + "\n")
    for arm, yes in verdicts.items():
        print(f"{G.LABELS.get(arm, arm)}: {'moved' if yes else 'not moved'}{notes.get(arm, '')}")
    X.show_let_pass(allowed)
    if not any(verdicts.values()):
        print("STOP AND ASK: no arm has moved from Model A")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
