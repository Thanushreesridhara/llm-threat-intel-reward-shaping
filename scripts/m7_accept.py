# ruff: noqa: E501
"""Go or no-go to M10 on Dev-Accept, once, after every planned run of M7 (section 4 of reports/M7_plan.md, step 5).
Rule: docs/m7_accept_rule.md.

  m7_accept.py --go D99      first the answers of Model A and of every final model, then the result. Needs the committed owner decision
                             for the runs ("go for the M7 GRPO runs"). After a crash start it again: who has answered is not asked again

This is the only script that opens Dev-Accept. scripts/run_eval.py makes the answers, with the settings of every other evaluation.
Shown, and written once to outputs/m7/accept.json: the share of valid formats of each final model, whether B' and C are clearly worse
than Model A, and go or no-go. No accuracy, no difference and no interval is shown: they would give C minus B'.
C1's share of valid formats is shown as well, but it cannot cause a no-go (D97).
Exit code 0: go. 3: no-go, stop and ask. 1: refused or failed.
"""

import argparse
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import m7_grpo as X  # noqa: E402, N812
import open_pools  # noqa: E402

from ctirl.eval.stats import crossed_interval  # noqa: E402

G, P = X.G, X.P
ROOT = HERE.parent
RULE, RESULT = "docs/m7_accept_rule.md", "outputs/m7/accept.json"
FILES = (RULE, "scripts/m7_accept.py", "scripts/run_eval.py", "scripts/open_pools.py")
TASK, ITEMS, SAMPLES = "dev-accept", 250, 5
MIN_FORMAT, COMPARED, MODEL_A = 0.95, ("Bp", "C"), "model_a"


def why_not_open(go: str | None) -> str | None:
    if (ROOT / RESULT).exists():
        return f"the check was made already; its result is in {RESULT}"
    if reason := X.why_not_start(go, X.GO_TRAIN):
        return reason
    if X.changed(*FILES) or P.committed(RULE, ROOT) is None:
        return "the rule or the code differs from the committed version"
    if (seeds := X.decided_seeds()) is None:
        return f"the number of seeds is not decided and committed ({X.SEEDS})"
    if missing := [f"{a}_{s}" for a, s in X.all_runs(P.load_manifest(ROOT), seeds) if not G.finished(X.OUT / f"runs/{a}_{s}")]:
        return f"Dev-Accept stays closed until every planned run is finished. Missing: {', '.join(missing)}"
    return None


def accept_items(root: Path = ROOT) -> list[dict]:
    """The half of the validation pool that scripts/open_pools.py does not offer."""
    items = [i for i in open_pools.pool_items("validation", root) if i["dev"] == "Dev-Accept"]
    if len(items) != ITEMS:
        raise SystemExit(f"ABORT: {len(items)} Dev-Accept items, expected {ITEMS}")
    return items


def models(manifest: dict, seeds: list[int]) -> dict[str, dict]:
    """Model A, then the last step of every planned run."""
    source, out = manifest["source"], {}
    out[MODEL_A] = {"adapter": ROOT / source["model_a"], "adapter_sha256": source["adapter_sha256"], "finite_weights": True}
    for arm, seed in X.all_runs(manifest, seeds):
        folder = X.OUT / f"runs/{arm}_{seed}"
        last = G.read_jsonl(folder / "runs.jsonl")[-1]
        out[f"{arm}_{seed}"] = {"adapter": folder / "adapter", **{k: last[k] for k in ("adapter_sha256", "finite_weights")}}
    return out


# --- answers ----------------------------------------------------------------------------------------------------------


def answer(name: str, adapter: Path) -> int:
    """In a process of its own: scripts/run_eval.py as it is, in the environment of an evaluation, with Dev-Accept as one more task."""
    os.environ.clear()
    os.environ.update(X.CLEAN)
    offered = open_pools.select
    open_pools.TASKS[TASK] = ("validation", ITEMS)
    open_pools.select = lambda task, root=ROOT: accept_items(root) if task == TASK else offered(task, root)
    sys.argv = ["run_eval.py", "--system", "adapter", "--adapter", str(adapter), "--tasks", TASK, "--samples", str(SAMPLES),
                "--chunk", str(ITEMS), "--out", str(X.OUT / f"accept/{name}")]
    runpy.run_path(str(HERE / "run_eval.py"), run_name="__main__")  # ends with sys.exit
    return 1


def right_and_valid(name: str, model: dict, ids: list[str]) -> tuple[list[float], float]:
    """The share of right answers per item, and the share of valid formats. A model whose weights are not finite has neither."""
    from run_eval import CAP, SAMPLING

    if not model["finite_weights"]:
        return [0.0] * len(ids), 0.0
    folder = X.OUT / f"accept/{name}"
    cfg = X.read_json(folder / "config.json")
    want = {"system": "adapter", "samples": SAMPLES, "sampling": SAMPLING, "cap": CAP, "limit": None, "pool_ids_sha256": {TASK: open_pools.id_hash(ids)}}
    if any(cfg.get(k) != v for k, v in want.items()) or cfg["adapter"]["adapter_sha256"] != model["adapter_sha256"]:
        raise SystemExit(f"ABORT: {folder} was made with other settings, by another model or for other items")
    found: dict = {}
    for row in G.read_jsonl(folder / f"{TASK}.jsonl"):
        found.setdefault(row["id"], {})[row["sample"]] = row["outcome_4096"]
    if found.keys() != set(ids) or any(set(s) != set(range(SAMPLES)) for s in found.values()):
        raise SystemExit(f"ABORT: {folder} does not have {SAMPLES} answers for every item")
    right = [sum(o["type"] == "exact" for o in found[i].values()) / SAMPLES for i in ids]
    return right, sum(o["format_valid"] for s in found.values() for o in s.values()) / (SAMPLES * len(ids))


# --- the rule ---------------------------------------------------------------------------------------------------------


def limited(name: str) -> bool:
    """Does the limit on valid formats hold for this model? For all but C1, which starts without SFT and is descriptive only (D97)."""
    return name.rsplit("_", 1)[0] != "C1"


def judge(shares: dict[str, tuple[list[float], float]], seeds: list[int]) -> dict:
    """`shares`: for Model A and every final model, the share of right answers per item and the share of valid formats."""
    model = np.array(shares[MODEL_A][0])
    worse = {arm: crossed_interval(np.stack([np.array(shares[f"{arm}_{s}"][0]) - model for s in seeds], axis=1))["ci_high"] < 0 for arm in COMPARED}
    valid = {name: v for name, (_, v) in shares.items() if name != MODEL_A}
    return {"go": all(v >= MIN_FORMAT for name, v in valid.items() if limited(name)) and not any(worse.values()), "valid_format": valid, "clearly_worse": worse}


def show(result: dict) -> None:
    def label(name: str) -> str:
        arm, seed = name.rsplit("_", 1)
        return f"{G.LABELS.get(arm, arm)} {seed}"

    for name, v in result["valid_format"].items():
        below = "" if v >= MIN_FORMAT else f", BELOW {MIN_FORMAT:.0%}"
        print(f"{label(name)}: valid format {100 * v:.2f}%" + (below if limited(name) else ", reported only"))
    for arm, worse in result["clearly_worse"].items():
        print(f"{G.LABELS.get(arm, arm)}: {'CLEARLY WORSE' if worse else 'not clearly worse'} than Model A")
    print("GO to M10" if result["go"] else "NO-GO: stop and ask")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--go", metavar="DECISION")
    p.add_argument("--answer", metavar="MODEL", help=argparse.SUPPRESS)  # this script starts itself with it, once per model
    a = p.parse_args(argv)
    if reason := why_not_open(a.go):
        print(f"ABORT: {reason}")
        return 1
    seeds = X.decided_seeds()
    all_models = models(P.load_manifest(ROOT), seeds)
    if a.answer:
        return answer(a.answer, all_models[a.answer]["adapter"])
    ids = sorted(i["id"] for i in accept_items())
    for name, model in all_models.items():
        if not model["finite_weights"] or (X.OUT / f"accept/{name}/{TASK}.jsonl").exists():
            continue
        X.free_gpu()
        log = ROOT / f"logs/m7_accept_{name}.log"
        if not X.evaluate([sys.executable, "-u", str(HERE / "m7_accept.py"), "--answer", name, "--go", a.go], log):
            print(f"FAIL {name} (see {log.relative_to(ROOT)})")
            return 1
        print(f"DONE {name}", flush=True)
    result = judge({name: right_and_valid(name, model, ids) for name, model in all_models.items()}, seeds)
    rule = hashlib.sha256((ROOT / RULE).read_bytes()).hexdigest()
    (ROOT / RESULT).write_text(json.dumps(result | {"rule_sha256": rule}, indent=1) + "\n")
    show(result)
    return 0 if result["go"] else 3


if __name__ == "__main__":
    sys.exit(main())
