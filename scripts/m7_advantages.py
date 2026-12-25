"""How far apart are the rewards of B', B'' and C on a file of rollouts? Runs no model; prints counts and shares only.

  m7_advantages.py ROLLOUTS                 .jsonl or .parquet; rows with id, completion and gold_id
  m7_advantages.py ROLLOUTS --pool grpo     gold labels looked up by id in an open pool (SFT, GRPO or validation)
  m7_advantages.py ROLLOUTS --gold-field gold --where mode=sampled --cut-tokens 1024
                                            a file written by scripts/run_eval.py
  m7_advantages.py outputs/m5_v2/arm_B.jsonl --pool sft --text-field content --answer-only
                                            the proxy numbers in reports/M7_review.md: teacher answers, not student ones

A row holds one completion (text or chat messages) or a list of completions of one prompt. Training stops a completion
at 1,024 tokens, so longer rollouts need --cut-tokens 1024; otherwise they earn rewards that training would not give.

For every prompt a group of --group completions is drawn at random. The advantage is the reward minus the group mean, as
in Dr. GRPO without reward scaling; its mean square is the reward variance within a group. The draw is repeated --draws
times: the tables give the mean over the draws and, in brackets, the lowest and highest value. Pruning at 0 of 8 and at
8 of 8 keeps the prompts called "sometimes exact" here; pruning at 8 of 8 only keeps "not always exact".
The rewards and the parser are the ones used in training (src/ctirl/rewards).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ctirl.rewards import ontology
from ctirl.rewards.brevity import reward_brevity
from ctirl.rewards.composite import ARMS
from ctirl.rewards.cwe import load_cwe_graph
from ctirl.rewards.format import completion_text, reward_format
from ctirl.rewards.graph import load_attack_graph, normalise_id
from ctirl.rewards.parsing import primary_id
from ctirl.utils.pins import MODEL_ID, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"B'": "binary", "B''": "shallow", "C": "ontology"}
PAIRS = (("B''", "C"), ("B'", "C"), ("B'", "B''"))
OPEN_POOLS = ("sft", "grpo", "validation")  # the sealed pools cannot be chosen
TIERS = {ontology.EXACT: "exact", ontology.PARENT: "parent", ontology.CHILD: "child", ontology.SIBLING: "sibling",
         ontology.SHARED_TACTIC: "shared tactic or category", ontology.DISCONNECTED: "unrelated",
         ontology.INVALID: "invalid or no ID"}


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def load_prompts(a: argparse.Namespace) -> dict:
    """{prompt: (family, gold ID, [completions])}. The gold ID decides the family."""
    pool = json.loads((ROOT / f"data/m4/pools/{a.pool}.json").read_text()) if a.pool else {}
    labels = {item["id"]: item["label"] for items in pool.values() for item in items}
    field, _, wanted = (a.where or "").partition("=")
    prompts: dict = {}
    for row in read_rows(a.file):
        if field and str(row.get(field)) != wanted:
            continue
        absent = {a.id_field, a.text_field, *([] if a.pool else [a.gold_field])} - set(row)
        if absent:
            raise SystemExit(f"no field {sorted(absent)} in the file; it has {sorted(row)}")
        key, value = row[a.id_field], row[a.text_field]
        key = key if isinstance(key, str | int) else json.dumps(key)  # chat prompts are lists
        if a.pool and key not in labels:
            raise SystemExit(f"the file has an id that is not in the {a.pool} pool")
        gold = normalise_id(labels[key] if a.pool else row[a.gold_field])
        family = "cwe" if gold.startswith("CWE-") else "attack"
        several = isinstance(value, list) and not (value and isinstance(value[0], dict))
        if a.family in (None, family):
            prompts.setdefault(key, (family, gold, []))[2].extend(value if several else [value or ""])
    return prompts


def cut_completions(prompts: dict, limit: int) -> None:
    """Keeps the first `limit` tokens of every completion, read with the pinned tokenizer from the local cache."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    total = changed = 0
    for _, _, completions in prompts.values():
        encoded = tok([completion_text(c) for c in completions], add_special_tokens=False)["input_ids"]
        for i, ids in enumerate(encoded):
            total += 1
            if len(ids) > limit:
                changed += 1
                completions[i] = tok.decode(ids[:limit], skip_special_tokens=True)
    print(f"{changed} of {total} completions are longer than {limit} tokens and were cut there")


def reward_rows(family: str, gold: str, completions: list, graphs: dict, answer_only: bool) -> tuple:
    """Per completion: the ID term of each arm, then the shared terms (format plus brevity). And the ID terms if every
    answer were replaced by its parent, taking the parent that scores best."""
    graph, scores = graphs[family], [ARMS[arm][family] for arm in NAMES.values()]
    rows, as_parent = [], []
    for completion in completions:
        predicted = normalise_id(primary_id(completion, family, thinking=not answer_only))
        shared = 0.0 if answer_only else reward_format(completion) + reward_brevity(completion)
        rows.append([score(predicted, gold, graph) for score in scores] + [shared])
        parents = list(graph.predecessors(predicted)) if graph.has_node(predicted) else []
        as_parent.append([max(score(node, gold, graph) for node in parents or [predicted]) for score in scores])
    return np.array(rows), np.array(as_parent)


def measure(rewards: np.ndarray) -> np.ndarray:
    """From prompts x group x arms: zero-variance share, mean |A| and RMS A per arm. Then for each of PAIRS the
    correlation of the advantages, and the RMS of their difference divided by the RMS advantage of the second arm."""
    advantages = (rewards - rewards.mean(axis=1, keepdims=True)).reshape(-1, len(NAMES))
    zero_variance = (np.ptp(rewards, axis=1) < 1e-9).mean(axis=0)
    mean_abs, rms = np.abs(advantages).mean(axis=0), np.sqrt((advantages**2).mean(axis=0))
    order = list(NAMES)
    pairs = [(order.index(x), order.index(y)) for x, y in PAIRS]
    with np.errstate(invalid="ignore", divide="ignore"):  # an arm without any signal has neither
        corr = np.corrcoef(advantages, rowvar=False)
        gaps = [np.sqrt(((advantages[:, x] - advantages[:, y]) ** 2).mean()) / rms[y] for x, y in pairs]
    return np.array([*zero_variance, *mean_abs, *rms, *(corr[x, y] for x, y in pairs), *gaps])


def cell(values: np.ndarray, percent: bool = False) -> str:
    if not np.isfinite(values).all():
        return "n/a"
    form = (lambda v: f"{100 * v:.1f}%") if percent else (lambda v: f"{v:.3f}")
    return f"{form(values.mean())} ({form(values.min())} to {form(values.max())})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path)
    p.add_argument("--id-field", default="id", help="field that is the same for all completions of one prompt")
    p.add_argument("--text-field", default="completion")
    p.add_argument("--gold-field", default="gold_id")
    p.add_argument("--pool", choices=OPEN_POOLS, help="look up the gold ID by id instead of reading --gold-field")
    p.add_argument("--family", choices=["attack", "cwe"], help="use one family only")
    p.add_argument("--where", metavar="FIELD=VALUE", help="use only the rows with this value")
    p.add_argument("--cut-tokens", type=int, metavar="N", help="score only the first N tokens of a completion")
    p.add_argument("--answer-only", action="store_true",
                   help="the text has no think block: read its answer block and report the ID term only")
    p.add_argument("--group", type=int, default=6, help="completions per group (G)")
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    graphs = {"attack": load_attack_graph(ROOT / "data/raw/attack-17.1/enterprise-attack-17.1.json"),
              "cwe": load_cwe_graph(ROOT / "data/raw/cwe-4.17/cwec_v4.17.xml.zip")}
    prompts = load_prompts(a)
    usable = [x for x in prompts.values() if len(x[2]) >= a.group]
    if not usable:
        raise SystemExit(f"no prompt has {a.group} completions")
    if a.cut_tokens:
        cut_completions(prompts, a.cut_tokens)
    scored = [reward_rows(*x, graphs, a.answer_only) for x in usable]
    if ontology.missing_gold_count():
        raise SystemExit(f"{ontology.missing_gold_count()} scores have a gold ID that is not active in the graph")
    tables, as_parent = [t for t, _ in scored], np.concatenate([t for _, t in scored])
    counts = Counter(len(t) for t in tables)
    print(f"{len(usable)} prompts with {sum(map(len, tables))} completions; {len(prompts) - len(usable)} prompts with "
          f"fewer than {a.group} are left out. Completions per prompt: {dict(sorted(counts.items()))}\n")

    exact = np.array([(t[:, 0] == ontology.EXACT).mean() for t in tables])
    subsets = {"all prompts": exact >= 0, "sometimes exact": (exact > 0) & (exact < 1), "never exact": exact == 0,
               "not always exact": exact < 1}
    print("| Prompts | Number | Share |\n|---|---|---|")
    for name, mask in subsets.items():
        print(f"| {name} | {mask.sum()} | {100 * mask.mean():.1f}% |")

    print("\nShare of answers by distance from the gold ID\n\n| Prompts | " + " | ".join(TIERS.values()) + " |")
    print("|" + "---|" * (len(TIERS) + 1))
    for name, mask in subsets.items():
        answers = np.concatenate([t[:, 2] for t, keep in zip(tables, mask, strict=True) if keep] or [np.zeros(0)])
        if len(answers):
            row = (f"{100 * np.isclose(answers, value).mean():.1f}%" for value in TIERS)
            print(f"| {name} | " + " | ".join(row) + " |")

    rng = np.random.default_rng(a.seed)
    draws = a.draws if max(counts) > a.group else 1  # a full group is the same in every draw
    groups = [np.stack([t[rng.choice(len(t), a.group, replace=False)] for t in tables]) for _ in range(draws)]
    k = len(NAMES)
    for title, term in (("ID term", 0), *(() if a.answer_only else (("Total reward (format + ID + brevity)", 1),))):
        print(f"\n{title}, groups of {a.group}, {draws} draw(s)\n")
        results = {name: np.array([measure(g[mask][..., :k] + term * g[mask][..., k:]) for g in groups])
                   for name, mask in subsets.items() if mask.any()}
        print("| Prompts | Arm | Groups with zero reward variance | Mean abs. advantage | RMS advantage |")
        print("|---|---|---|---|---|")
        for name, r in results.items():
            for i, arm in enumerate(NAMES):
                zero, mean_abs, rms = cell(r[:, i], percent=True), cell(r[:, k + i]), cell(r[:, 2 * k + i])
                print(f"| {name} | {arm} | {zero} | {mean_abs} | {rms} |")
        n = len(PAIRS)
        for what, first, percent in (("Correlation of the advantages", 3 * k, False),
                                     ("RMS of the difference, as a share of the second arm's RMS", 3 * k + n, True)):
            print(f"\n| {what} | " + " | ".join(f"{x} and {y}" for x, y in PAIRS) + " |\n|" + "---|" * (n + 1))
            for name, r in results.items():
                print(f"| {name} | " + " | ".join(cell(r[:, first + i], percent) for i in range(n)) + " |")

    never = [t for t, keep in zip(tables, subsets["never exact"], strict=True) if keep]
    credit = [np.mean([(t[:, i] > 0).any() for t in never] or [np.nan]) for i in range(k)]
    answered = np.concatenate([t[:, :k] for t in tables]).mean(axis=0)
    print("\n| Arm | Never-exact prompts where some answer earns credit | Mean ID term | "
          "Mean ID term if every answer were its parent |\n|---|---|---|---|")
    for i, arm in enumerate(NAMES):
        print(f"| {arm} | {100 * credit[i]:.1f}% | {answered[i]:.3f} | {as_parent[:, i].mean():.3f} |")


if __name__ == "__main__":
    main()
