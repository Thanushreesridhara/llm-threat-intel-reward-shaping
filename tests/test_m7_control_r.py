"""Control arm R: fixed, blind to the ontology, and as dense and as large as C. Made-up data; no GPU."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m7_control_r as R  # noqa: E402, N812

TABLE = [(0.5, 0.10), (0.4, 0.05), (0.15, 0.08), (0.05, 0.20)]


def test_rates_are_shares_of_the_wrong_valid_answers():
    got = R.rates({"attack": [0.5, 0.5, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.4], "cwe": []})
    assert got == {"attack": [(0.5, 0.2), (0.4, 0.1), (0.15, 0.1), (0.05, 0.1)]}


def test_the_same_prompt_answer_and_seed_always_give_the_same_credit():
    keys = [(f"p{i}", f"T{1000 + i % 90}", s) for i in range(300) for s in (42, 7)]
    first = [R.credit(*k, TABLE) for k in keys]
    assert first == [R.credit(*k, TABLE) for k in keys]
    by_seed = [[R.credit(f"p{i}", "T1000", s, TABLE) for i in range(300)] for s in (42, 7)]
    assert by_seed[0] != by_seed[1]  # another seed is another assignment


def test_the_values_come_up_at_the_rates_of_c():
    n = 40_000
    got = Counter(R.credit(f"p{i}", "CWE-79", 42, TABLE) for i in range(n))
    for value, share in [*TABLE, (0.0, 1 - sum(s for _, s in TABLE))]:
        assert got[value] / n == pytest.approx(share, abs=0.008)


def test_it_never_looks_at_the_gold_id_or_a_graph():
    import inspect

    assert list(inspect.signature(R.credit).parameters) == ["prompt_id", "answer", "seed", "table"]


def test_exact_and_invalid_answers_are_paid_like_in_every_arm():
    c = np.array([1.0, -0.5, 0.5, 0.0])
    row = R.row_of_r("p", ["T1", "", "T2", "T3"], c, 42, [(0.4, 1.0)])
    assert row.tolist() == [1.0, -0.5, 0.4, 0.4]


def test_the_pruning_drops_only_prompts_with_every_answer_right():
    rest = (np.zeros(3), np.zeros(3))
    scored = {"all": ("cwe", [], np.ones(3), *rest), "some": ("cwe", [], np.array([1.0, 1.0, 0.5]), *rest),
              "none": ("cwe", [], np.array([0.0, 0.0, -0.5]), *rest)}
    assert R.always_exact(scored) == {"all"}


def test_an_answer_after_the_cut_does_not_count():
    from m7_advantages import cut_completions
    from run_eval import pinned_graphs

    late = "<think>\n" + "word " * 1500 + "\n</think>\n\n<answer>CWE-79</answer>"
    prompts = {"p": ("cwe", "CWE-79", ["<think>\nshort\n</think>\n\n<answer>CWE-79</answer>", late])}
    graphs = pinned_graphs()
    assert R.always_exact(R.score_prompts(prompts, graphs, False)) == {"p"}
    cut_completions(prompts, 1024)
    assert R.always_exact(R.score_prompts(prompts, graphs, False)) == set()


def test_compare_leaves_out_the_always_exact_prompts_and_matches_density_and_size():
    rng, scored = np.random.default_rng(0), {}
    for i in range(3000):
        kind = rng.choice(4, size=8, p=[0.4, 0.2, 0.3, 0.1])  # exact, parent, unrelated, invalid
        c = np.choose(kind, [1.0, 0.5, 0.0, -0.5])
        answers = [["gold", "parent", f"other{rng.integers(5)}", ""][k] for k in kind]
        scored[f"p{i}"] = ("cwe", answers, c, np.where(c == 0.5, 0.0, c), np.full(8, 0.5))
    scored["easy"] = ("cwe", ["gold"] * 8, np.ones(8), np.ones(8), np.full(8, 0.5))
    r = R.compare(scored, seeds=(42,), draws=3)
    c, control, binary = (r["arms"][k] for k in ("C", "R, seed 42", "B'"))
    assert r["prompts"] == sum((v[2] != 1.0).any() for v in scored.values()) < len(scored)
    assert control["density"] == pytest.approx(c["density"], abs=0.02)
    assert control["mean_credit"] == pytest.approx(c["mean_credit"], rel=0.05)
    assert binary["density"] == 0 and c["corr_c"] == pytest.approx(1) and control["corr_c"] < 0.99
