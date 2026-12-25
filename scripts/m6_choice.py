# ruff: noqa: E501
"""Which set trains Model A (D87). Rule text: docs/m6_choice_rule.md.

  m6_choice.py simulate   coverage and power of the interval on made-up data (no project data)
  m6_choice.py draw       draw the 1,000 SFT-choice prompts from the frozen GRPO pool; refuses if rule or code is not committed
  m6_choice.py decide     apply the rule to the six finished evaluations; exit 0 = clear choice, 3 = stop and ask
  m6_choice.py dev        Model A against B1 on Dev-Select (reported, decides nothing)

Prints counts, shares and intervals only. Outputs with text stay under outputs/ (not committed).
"""

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import open_pools as O  # noqa: E402, N812

from ctirl.eval.answer_types import shares  # noqa: E402
from ctirl.eval.stats import crossed_interval, paired_bootstrap  # noqa: E402

ROOT = O.ROOT
SETS, SEEDS, SAMPLES = ("v24", "quote"), (42, 1337, 80085), 5
SIZE, DRAW_SEED, FORMAT_MARGIN = 1000, 870001, 1.0
RULE_FILES = ["docs/m6_choice_rule.md", "docs/m6_relation_rule.md", "scripts/m6_choice.py", "scripts/m6_relations.py", "scripts/open_pools.py", "scripts/run_eval.py",
              "src/ctirl/eval/stats.py", "src/ctirl/eval/answer_types.py"]
IDS, MANIFEST = ROOT / "outputs/m6/sft_choice_ids.json", ROOT / "data/manifests/m6_sft_choice.json"


def run_dir(data: str, seed: int) -> Path:
    return ROOT / f"outputs/m6/sft/{data}_{seed}"


def eval_dir(data: str, seed: int) -> Path:
    return ROOT / f"outputs/m6/eval/{data}_{seed}"


def committed(files: list[str]) -> bool:
    clean = subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip() == ""
    known = subprocess.run(["git", "ls-files", "--error-unmatch", "--", *files], cwd=ROOT, capture_output=True).returncode == 0
    return clean and known


# --- the draw -----------------------------------------------------------------------------------------------------------------

def stratum(item: dict, parent_level: bool) -> tuple[str, str, str]:
    """Family, leaf or parent-level label, and the branch: all CWE pillars or all tactics of the item."""
    return item["family"], "parent-level" if parent_level else "leaf", "+".join(sorted(item.get("roots") or item.get("tactics") or ["none"]))


def allocate(sizes: dict, total: int) -> dict:
    """Shares in proportion to size; the places left over go to the largest remainders (ties: stratum name)."""
    whole = sum(sizes.values())
    exact = {k: n * total / whole for k, n in sizes.items()}
    out = {k: int(x) for k, x in exact.items()}
    for k in sorted(sizes, key=lambda k: (out[k] - exact[k], k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def draw_ids(items: list[dict], parent_level, size: int = SIZE, seed: int = DRAW_SEED) -> list[str]:
    groups = defaultdict(list)
    for i in items:
        groups[stratum(i, parent_level(i))].append(i["id"])
    rng, picked = random.Random(seed), []
    for key, n in sorted(allocate({k: len(v) for k, v in groups.items()}, size).items()):
        picked += rng.sample(sorted(groups[key]), n)
    return sorted(picked)


def draw() -> int:
    import m5_rules as R

    if not committed(RULE_FILES):
        print("ABORT: rule or code not committed; nothing is drawn")
        return 1
    if IDS.exists() or MANIFEST.exists():
        print("ABORT: the SFT-choice list exists already; it is drawn once")
        return 1
    items = O.pool_items("grpo")
    parent_level = lambda i: bool(R.has_children(i["gold"]))  # noqa: E731
    ids = draw_ids(items, parent_level)
    chosen, rest = [i for i in items if i["id"] in set(ids)], [i for i in items if i["id"] not in set(ids)]
    assert len(ids) == len(set(ids)) == len(chosen) == SIZE and len(rest) == len(items) - SIZE
    table = lambda part: {f"{f} {lev}": n for (f, lev), n in sorted(Counter(stratum(i, parent_level(i))[:2] for i in part).items())}  # noqa: E731
    record = {"file": "outputs/m6/sft_choice_ids.json (local, not committed)", "ids_sha256": O.id_hash(ids), "size": len(ids), "drawn_from": "data/m4/pools/grpo.json (frozen, unchanged)",
              "seed": DRAW_SEED, "strata": len({stratum(i, parent_level(i)) for i in items}), "counts": table(chosen), "labels": len({i["gold"] for i in chosen}),
              "left_for_grpo": {"size": len(rest), "ids_sha256": O.id_hash(i["id"] for i in rest), "counts": table(rest), "labels": len({i["gold"] for i in rest})},
              "rule_sha256": {f: O.sha((ROOT / f).read_bytes()) for f in RULE_FILES}}
    IDS.parent.mkdir(parents=True, exist_ok=True)
    IDS.write_text(json.dumps(ids, indent=0) + "\n")
    MANIFEST.write_text(json.dumps(record, indent=1) + "\n")
    os.chmod(IDS, 0o444)
    os.chmod(MANIFEST, 0o444)
    print(json.dumps(record, indent=1))
    return 0


# --- the measures -------------------------------------------------------------------------------------------------------------

def _relations(row: tuple[str, str | None]) -> dict:
    import m6_relations

    return m6_relations.judge(*row)


def per_prompt(rows: list[dict], samples: int = SAMPLES, relations: bool = True) -> dict[str, dict[str, float]]:
    """{measure: {prompt: value}} for one model. Every value is a mean over the prompt's outputs; `mixed` is 1 if some are right and some wrong."""
    groups = defaultdict(list)
    for r in rows:
        if r["mode"] == "sampled":
            groups[r["id"]].append(r)
    if {len(g) for g in groups.values()} != {samples}:
        raise SystemExit(f"ABORT: a prompt does not have {samples} outputs")
    found = {}
    if relations:
        from concurrent.futures import ProcessPoolExecutor

        flat = [r for g in groups.values() for r in g]
        with ProcessPoolExecutor(max_workers=6) as ex:
            verdicts = list(ex.map(_relations, [(r["completion"], r["outcome_4096"]["answer"]) for r in flat], chunksize=200))
        found = {(r["id"], r["sample"]): v for r, v in zip(flat, verdicts, strict=True)}
    out = defaultdict(dict)
    for i, g in groups.items():
        right = [r["outcome_4096"]["type"] == "exact" for r in g]
        out["exact"][i], out["exact_1024"][i] = np.mean(right), np.mean([r["outcome_1024"]["type"] == "exact" for r in g])
        out["mixed"][i] = float(0 < sum(right) < len(right))
        out["format"][i], out["invalid_id"][i] = (np.mean([r["outcome_4096"][k] for r in g]) for k in ("format_valid", "invalid_id"))
        if relations:
            out["false_relation"][i], out["states_relation"][i] = (np.mean([found[r["id"], r["sample"]][k] for r in g]) for k in ("false", "states"))
    return out


def tables(runs: dict[tuple[str, int], dict]) -> dict[str, dict[str, np.ndarray]]:
    """{set: {measure: prompts x seeds}}, prompts in one fixed order that all six runs share."""
    ids = sorted(next(iter(runs.values()))["exact"])
    for key, m in runs.items():
        if sorted(m["exact"]) != ids:
            raise SystemExit(f"ABORT: {key} was evaluated on other prompts")
    names = next(iter(runs.values())).keys()
    return {d: {k: np.array([[runs[d, s][k][i] for s in SEEDS] for i in ids]) for k in names} for d in SETS}


# --- the rule -----------------------------------------------------------------------------------------------------------------

def excludes_zero(r: dict) -> bool:
    return r["ci_low"] > 0 or r["ci_high"] < 0


def decide(t: dict[str, dict[str, np.ndarray]]) -> dict:
    """The rule of docs/m6_choice_rule.md. Differences are quote minus v24."""
    diff = {k: crossed_interval(t["quote"][k] - t["v24"][k]) for k in ("exact", "false_relation", "mixed")}
    points = 100 * (t["quote"]["format"].mean() - t["v24"]["format"].mean())
    barred = "quote" if points < -FORMAT_MARGIN else "v24" if points > FORMAT_MARGIN else None
    by = "accuracy" if excludes_zero(diff["exact"]) else "false relations"
    lead = diff["exact"]["delta"] if by == "accuracy" else -diff["false_relation"]["delta"]
    named = "quote" if lead > 0 else "v24" if lead < 0 else None
    winner = next(d for d in SETS if d != named) if named and named == barred else named
    unclear = []
    if named is None:
        unclear.append("no difference in accuracy and the same rate of false relations")
    elif named == barred:
        unclear.append(f"{named} is ahead on {by} but barred by its format validity")
    if named and by == "false relations" and not excludes_zero(diff["false_relation"]):
        unclear.append("the tie-break rests on a difference in false relations whose interval includes 0")
    if winner:
        sign = 1 if winner == "quote" else -1
        if max(sign * diff["mixed"]["ci_low"], sign * diff["mixed"]["ci_high"]) < 0:
            unclear.append(f"{winner} wins but has clearly fewer prompts with mixed right and wrong answers")
    return {"differences": diff, "format_points": points, "barred": barred, "decided_by": by, "named": named, "winner": winner, "clear": not unclear, "why_not_clear": unclear}


def read_eval(folder: Path, task: str) -> list[dict]:
    return [json.loads(x) for x in (folder / f"{task}.jsonl").read_text().splitlines()]


def line(name: str, r: dict) -> str:
    return f"  {name}: {100 * r['delta']:+.2f} points, 95% interval {100 * r['ci_low']:+.2f} to {100 * r['ci_high']:+.2f} (per seed {', '.join(f'{100 * x:+.2f}' for x in r['per_seed'])}; df {r['df']:.1f}; spread between seeds {100 * r['seed_sd']:.2f})"


def report_decide() -> int:
    if not committed(RULE_FILES):
        print("ABORT: rule or code differs from the committed version")
        return 1
    want = json.loads(MANIFEST.read_text())["rule_sha256"]
    changed = [f for f in RULE_FILES if O.sha((ROOT / f).read_bytes()) != want[f]]
    if changed:
        print(f"note: changed since the draw (see DECISIONS.md): {changed}")
    settings, runs, raw = set(), {}, {}
    for d in SETS:
        for s in SEEDS:
            cfg, ev = json.loads((run_dir(d, s) / "config.json").read_text()), json.loads((eval_dir(d, s) / "config.json").read_text())
            assert (cfg["data"], cfg["seed"], cfg["max_steps"], cfg["subset"]) == (d, s, -1, "all") and ev["adapter"]["training_config"] == cfg["config_hash"]
            assert (ev["samples"], ev["cap"]) == (SAMPLES, 4096)
            settings.add((json.dumps(cfg["settings"], sort_keys=True), json.dumps(cfg["versions"], sort_keys=True), json.dumps(ev["sampling"], sort_keys=True), json.dumps(ev["pool_ids_sha256"])))
            raw[d, s] = read_eval(eval_dir(d, s), "sft-choice")
            runs[d, s] = per_prompt(raw[d, s])
    assert len(settings) == 1, "the six runs do not share their settings"
    t = tables(runs)
    print(f"{SIZE} prompts x {SAMPLES} answers, 6 models, one set of settings; the 4,096-token view decides\n")
    cols = [("exact", "exact"), ("exact_1024", "exact at 1,024"), ("format", "format valid"), ("invalid_id", "invalid ID"), ("false_relation", "false relation"), ("states_relation", "states a relation"), ("mixed", "mixed prompts")]
    print("| model | " + " | ".join(h for _, h in cols) + " |\n|---|" + "---|" * len(cols))
    for d in SETS:
        for k, s in enumerate(SEEDS):
            print(f"| {d}, seed {s} | " + " | ".join(f"{100 * t[d][c][:, k].mean():.2f}%" for c, _ in cols) + " |")
        print(f"| **{d}, mean** | " + " | ".join(f"{100 * t[d][c].mean():.2f}%" for c, _ in cols) + " |")
    print("\n| model | cap | " + " | ".join(shares([raw["v24", 42][0]["outcome_4096"]])) + " |\n|---|---|" + "---|" * 11)
    for (d, s), rows in raw.items():
        for cap in (4096, 1024):
            v = shares([r[f"outcome_{cap}"] for r in rows])
            print(f"| {d}, {s} | {cap} | " + " | ".join(str(x) if k == "outputs" else f"{100 * x:.2f}%" for k, x in v.items()) + " |")
    result = decide(t)
    result["family"] = {}
    fam = {i["id"]: i["family"] for i in O.select("sft-choice")}
    order = sorted(runs["v24", 42]["exact"])
    for f in ("attack", "cwe"):
        keep = np.array([fam[i] == f for i in order])
        result["family"][f] = crossed_interval((t["quote"]["exact"] - t["v24"]["exact"])[keep])
    print("\nquote minus v24:")
    for k, name in (("exact", "accuracy"), ("false_relation", "false-relation rate"), ("mixed", "prompts with mixed answers")):
        print(line(name, result["differences"][k]))
    for f, r in result["family"].items():
        print(line(f"accuracy, {f} only (not part of the rule)", r))
    print(f"  format validity: {result['format_points']:+.2f} points; barred: {result['barred']}")
    print(f"\nDECIDED BY {result['decided_by']}: {result['winner']}. Clear: {result['clear']}" + "".join(f"\n  STOP AND ASK: {w}" for w in result["why_not_clear"]))
    out = ROOT / "outputs/m6/choice_result.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    return 0 if result["clear"] else 3


def report_dev(model: str) -> int:
    """Model A (seed 42 of the chosen set) against B1. One model each, so the interval covers prompts only."""
    raw = {n: read_eval(p, "dev-select") for n, p in (("Model A", ROOT / f"outputs/m6/eval/{model}_42_dev"), ("B1", ROOT / "outputs/m6/eval/b1_dev"))}
    m = {n: per_prompt(r, relations=False) for n, r in raw.items()}
    fam = {i["id"]: i["family"] for i in O.select("dev-select")}
    ids = sorted(fam)
    assert all(sorted(x["exact"]) == ids for x in m.values())
    print(f"Dev-Select, {len(ids)} prompts x {SAMPLES} answers\n\n| system | cap | " + " | ".join(shares([raw["B1"][0]["outcome_4096"]])) + " | mean tokens |\n|---|---|" + "---|" * 12)
    for n, rows in raw.items():
        for cap in (4096, 1024):
            v = shares([r[f"outcome_{cap}"] for r in rows])
            print(f"| {n} | {cap} | " + " | ".join(str(x) if k == "outputs" else f"{100 * x:.1f}%" for k, x in v.items()) + f" | {np.mean([r['tokens'] for r in rows]):.0f} |")
    print()
    for part in ("all", "attack", "cwe"):
        keep = [i for i in ids if part in ("all", fam[i])]
        for k, cap in (("exact", "4,096"), ("exact_1024", "1,024")):
            a, b = ([m[n][k][i] for i in keep] for n in ("Model A", "B1"))
            r = paired_bootstrap(a, b)
            print(f"  exact at {cap}, {part} ({len(keep)}): Model A {100 * np.mean(a):.1f}%, B1 {100 * np.mean(b):.1f}%, difference {100 * r['delta']:+.1f} points, 95% interval {100 * r['ci_low']:+.1f} to {100 * r['ci_high']:+.1f}")
    return 0


# --- the interval on made-up data ---------------------------------------------------------------------------------------------

def simulate(trials: int = 1500, prompts: int = SIZE, seeds: int = 3) -> int:
    """Differences per prompt and seed: true difference + seed effect + prompt effect (SD 0.15) + rest (SD 0.30)."""
    print(f"{prompts} prompts, {seeds} seeds, {trials} trials; prompt SD 0.15, rest SD 0.30 (assumed). Share of 95% intervals that contain the true difference:")
    for sd in (0.0, 0.01, 0.02, 0.03):
        rng = np.random.default_rng(int(1000 * sd) + 7)
        hit, width = Counter(), Counter()
        for _ in range(trials):
            d = rng.normal(0, sd, (1, seeds)) + rng.normal(0, 0.15, (prompts, 1)) + rng.normal(0, 0.30, (prompts, seeds))
            mean, cols, rows = d.mean(), d.mean(axis=0), d.mean(axis=1)
            spread = np.sqrt(np.cov(d, rowvar=False) / prompts @ np.ones(seeds) @ np.ones(seeds)) / seeds  # what a bootstrap over prompts estimates
            both = np.sqrt(spread**2 + cols.var() / seeds)  # what a bootstrap over prompts and seeds estimates, to first order
            c = crossed_interval(d)
            for name, low, high in (("prompts only", mean - 1.96 * spread, mean + 1.96 * spread), ("bootstrap of both", mean - 1.96 * both, mean + 1.96 * both), ("crossed, t", c["ci_low"], c["ci_high"])):
                hit[name] += low <= 0 <= high
                width[name] += (high - low) / 2
            assert rows.size == prompts
        print(f"  seed SD {100 * sd:.0f} points: " + "; ".join(f"{n} {100 * hit[n] / trials:.1f}% (half-width {100 * width[n] / trials:.1f})" for n in hit))
    print("Chance that the crossed interval excludes 0, by true difference:")
    for sd in (0.01, 0.02):
        out = []
        for true in (0.0, 0.02, 0.03, 0.05, 0.08):
            rng = np.random.default_rng(int(1000 * (sd + 10 * true)))
            out.append(np.mean([excludes_zero(crossed_interval(true + rng.normal(0, sd, (1, seeds)) + rng.normal(0, 0.15, (prompts, 1)) + rng.normal(0, 0.30, (prompts, seeds)))) for _ in range(trials)]))
        print(f"  seed SD {100 * sd:.0f}: " + ", ".join(f"{100 * t:.0f} points {100 * p:.0f}%" for t, p in zip((0.0, 0.02, 0.03, 0.05, 0.08), out, strict=True)))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["simulate", "draw", "decide", "dev"])
    ap.add_argument("--model", choices=SETS, help="the chosen set, for dev")
    a = ap.parse_args()
    if a.command == "dev" and not a.model:
        ap.error("dev needs --model")
    return {"simulate": simulate, "draw": draw, "decide": report_decide, "dev": lambda: report_dev(a.model)}[a.command]()


if __name__ == "__main__":
    sys.exit(main())
