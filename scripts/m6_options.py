# ruff: noqa: E501
"""Three ways to start GRPO, side by side (D96): the quote model at temperature 1.0, the v2.4 model at 1.0 and at 0.6, all with seed 42.
For information only. It decides nothing, names no Model A and writes no pool. Runs no model; prints counts and shares only.

  m6_options.py     the table, from the rollouts of scripts/m6_options.sh: 6,000 GRPO prompts x 8 answers for each option

What the rows mean. Written before the rollouts were made; the definitions are those of sections 2 and 3 of reports/M7_plan.md.
  Prompts     the 6,000 without the 13 over 1,536 tokens, which the plan leaves out.
  Answers     read up to token 1,024, where training stops them, with the parser and the rewards of training.
  Kept        prompts that are not right 8 times out of 8 (D90).
  Mixed       prompts with at least one right and one wrong answer.
  Signal      on the kept prompts, in groups of 6 of the 8 answers, mean of 20 draws, total reward. The advantage of an answer is its reward
              minus the mean of its group. Without variance: all six answers earn the same. Size: mean of the advantages without their sign.
  R           the version that the rule of D91 picks from the same rollouts, mean over the ten seeds.
  B'' and C   correlation of their advantages.
  Length      tokens of the whole answer (limit 4,096).
Under the table: each option minus v2.4 at 0.6 with a 95% interval over the prompts, paired. The intervals leave out the spread between SFT
runs, because each set has one model here. These rollouts do not repeat the test of D93, and nothing here can turn its result.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m7_advantages as A  # noqa: E402, N812
import m7_control_r as R  # noqa: E402, N812
import m7_pool as P  # noqa: E402, N812
import open_pools  # noqa: E402
import run_eval as E  # noqa: E402, N812

from ctirl.eval.stats import paired_bootstrap  # noqa: E402
from ctirl.rewards import ontology  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOLDER, TASK, SAMPLES, LIMIT = "outputs/m6/options", "grpo-train", 8, 1024
OPTIONS = {"quote, 1.0": ("quote_42_t1", "quote_42", 1.0), "v2.4, 1.0": ("v24_42_t1", "v24_42", 1.0), "v2.4, 0.6": ("v24_42_t06", "v24_42", 0.6)}
PLAN = "v2.4, 0.6"  # the yardstick of the test of D93
PAIRED = {"accuracy": "right answers", "kept": "prompts kept", "mixed": "mixed prompts"}


def read(option: str, items: list[dict], root: Path) -> tuple[list[dict], str]:
    """The rollouts of an option and the hash of their file. Checked: marked as information only, model, sampling, 8 answers for every prompt."""
    folder, model, temperature = OPTIONS[option]
    cfg = json.loads((root / FOLDER / folder / "config.json").read_text())
    want = {"system": "adapter" + E.INFORMATION_ONLY, "sampling": E.SAMPLING | {"temperature": temperature}, "samples": SAMPLES, "cap": E.CAP, "limit": None,
            "adapter": E.adapter_info(root / f"outputs/m6/sft/{model}/adapter"), "pool_ids_sha256": {TASK: open_pools.id_hash(i["id"] for i in items)},
            "prompt_tokens_max": None, "prompt_tokens_min": None}
    if wrong := [k for k in want if cfg.get(k) != want[k]]:
        raise SystemExit(f"ABORT: {folder} was made with other settings: {wrong}")
    body = (root / FOLDER / folder / f"{TASK}.jsonl").read_bytes()
    rows = [json.loads(x) for x in body.decode().splitlines()]
    if sorted((r["id"], r["sample"]) for r in rows) != sorted((i["id"], n) for i in items for n in range(SAMPLES)):
        raise SystemExit(f"ABORT: {folder} does not have {SAMPLES} answers for every prompt")
    return rows, open_pools.sha(body)


def figures(rows: list[dict], items: list[dict], long: set[str], graphs: dict) -> dict:
    """Everything the table says about one option. Labels come from the frozen pool, not from the rows."""
    rows = [r for r in rows if r["id"] not in long]
    prompts, judged = {i["id"]: (i["family"], i["gold"], []) for i in items if i["id"] not in long}, {}
    for r in rows:
        prompts[r["id"]][2].append(r["completion"])
        judged.setdefault(r["id"], []).append((r["score_1024"] == 1, r["score_4096"] == 1))  # by the parser of the evaluation, a cross-check
    A.cut_completions(prompts, LIMIT)
    scored = R.score_prompts(prompts, graphs, False)
    exact, judged = {k: v[2] == ontology.EXACT for k, v in scored.items()}, {k: np.array(v) for k, v in judged.items()}
    right, found = np.array([exact[k].mean() for k in sorted(exact)]), R.compare(scored)
    arms = {a: [found["arms"][a]] for a in ("B'", "C")} | {f"R {v}": [found["arms"][f"R {v}, seed {s}"] for s in R.SEEDS] for v in R.VERSIONS}
    return {"per_prompt": {"accuracy": right, "kept": (right < 1).astype(float), "mixed": ((right > 0) & (right < 1)).astype(float)},
            "families": {f: sum(prompts[k][0] == f and not exact[k].all() for k in exact) for f in ("attack", "cwe")},
            "format": float(np.mean([r["outcome_1024"]["format_valid"] for r in rows])), "invalid": float(np.mean([r["outcome_1024"]["type"] == "invalid" for r in rows])),
            "signal": {a: {m: float(np.mean([x[m] for x in v])) for m in ("zero_variance", "mean_abs")} for a, v in arms.items()},
            "version": found["choice"]["use"], "limits": found["choice"]["versions"], "shallow": P.shallow_correlation(prompts, graphs),
            "tokens": float(np.mean([r["tokens"] for r in rows])), "over": float(np.mean([r["tokens"] > LIMIT for r in rows])),
            "parsers_differ": sum(int((exact[k] != judged[k][:, 0]).sum()) for k in exact), "kept_at_4096": sum(not judged[k][:, 1].all() for k in exact)}


def signal(v: dict, measure: str) -> str:
    """B', C and R in one cell."""
    names = ["B'", "C", *([f"R {v['version']}"] if v["version"] else [])]
    values = [v["signal"][a][measure] for a in names]
    return " / ".join([*(f"{100 * x:.1f}%" if measure == "zero_variance" else f"{x:.3f}" for x in values), *([] if v["version"] else ["none"])])


def table(found: dict[str, dict]) -> str:
    mean = lambda v, k: v["per_prompt"][k].mean()  # noqa: E731
    count = lambda v, k: f"{int(v['per_prompt'][k].sum()):,} ({100 * mean(v, k):.1f}%)"  # noqa: E731
    lines = {
        "Right answers, first 1,024 tokens": lambda v: f"{100 * mean(v, 'accuracy'):.1f}%",
        "Valid format, first 1,024 tokens": lambda v: f"{100 * v['format']:.2f}%",
        "Prompts kept after dropping 8 of 8 right": lambda v: count(v, "kept"),
        "Mixed prompts": lambda v: count(v, "mixed"),
        "Groups of 6 without reward variance, B' / C / R": lambda v: signal(v, "zero_variance"),
        "Mean size of the advantage, B' / C / R": lambda v: signal(v, "mean_abs"),
        "Version of R by the rule of D91": lambda v: v["version"] or "neither, stop and ask",
        "Correlation of B'' and C": lambda v: f"{v['shallow']:.4f}",
        "Tokens per answer, mean": lambda v: f"{v['tokens']:.0f}",
    }
    head = "| | " + " | ".join(found) + " |\n|" + "---|" * (len(found) + 1)
    return "\n".join([head, *(f"| {name} | " + " | ".join(cell(v) for v in found.values()) + " |" for name, cell in lines.items())])


def main() -> int:
    items = open_pools.load(TASK)
    long = P.too_long(items, P.tokenizer())
    if len(long) != P.LONG_PROMPTS:
        raise SystemExit(f"ABORT: {len(long)} prompts are over {P.MAX_PROMPT} tokens, the plan says {P.LONG_PROMPTS}")
    graphs, found = E.pinned_graphs(), {}
    for option in OPTIONS:
        rows, digest = read(option, items, ROOT)
        found[option] = figures(rows, items, long, graphs) | {"sha256": digest}
    print(f"\n{len(items):,} prompts, {len(long)} too long and left out, {SAMPLES} answers each. FOR INFORMATION ONLY, no pool and no choice\n\n{table(found)}\n")
    for option, v in found.items():
        print(f"{option}: file {v['sha256']}\n  kept {v['families']}, {v['kept_at_4096']} if 4,096 tokens counted; invalid ID or none {100 * v['invalid']:.1f}%; {100 * v['over']:.2f}% of the answers "
              f"over {LIMIT:,} tokens; the parsers of training and evaluation differ on {v['parsers_differ']} answers")
        for name, m in v["limits"].items():
            print(f"  R {name}: worst seed {m['worst_density_points']:.2f} points and {100 * m['worst_size_share']:.1f}% from C, {'allowed' if m['allowed'] else 'NOT ALLOWED'}; "
                  f"{100 * v['signal'][f'R {name}']['zero_variance']:.1f}% of the groups without variance, size {v['signal'][f'R {name}']['mean_abs']:.3f}")
    print(f"\nminus {PLAN}, in points, with the 95% interval over the prompts:")
    for option in found:
        if option != PLAN:
            gaps = {k: paired_bootstrap(found[option]["per_prompt"][k].tolist(), found[PLAN]["per_prompt"][k].tolist()) for k in PAIRED}
            print(f"  {option}: " + "; ".join(f"{PAIRED[k]} {100 * g['delta']:+.1f} ({100 * g['ci_low']:+.1f} to {100 * g['ci_high']:+.1f})" for k, g in gaps.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
