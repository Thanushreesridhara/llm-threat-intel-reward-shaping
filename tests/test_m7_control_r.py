"""Control arm R, both versions: fixed, blind to the ontology, and as dense and as large as C. Made-up data; no GPU."""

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
    assert list(inspect.signature(R.donor_of).parameters) == ["prompt_id", "seed", "donors"]
    assert list(inspect.signature(R.donated).parameters) == ["prompt_id", "answer", "seed", "credits_of_donor"]


def test_the_donor_is_another_prompt_and_every_other_prompt_can_be_picked():
    donors = [f"p{i:02d}" for i in range(20)]
    for me in (donors[0], donors[7], donors[-1]):
        got = Counter(R.donor_of(me, s, donors) for s in range(6000))
        assert set(got) == set(donors) - {me}
        assert max(got.values()) < 1.3 * 6000 / 19 and min(got.values()) > 0.7 * 6000 / 19
    assert set(R.donor_of("not listed", s, donors) for s in range(3000)) == set(donors)
    assert [R.donor_of(d, 42, donors) for d in donors] == [R.donor_of(d, 42, donors) for d in donors]
    assert [R.donor_of(d, 42, donors) for d in donors] != [R.donor_of(d, 7, donors) for d in donors]


def test_the_credit_is_one_of_the_donors_at_the_donors_rates():
    pot = [0.5, 0.5, 0.5, 0.0]
    got = Counter(R.donated("p", f"T{i}", 42, pot) for i in range(20_000))
    assert set(got) == {0.5, 0.0} and got[0.5] / 20_000 == pytest.approx(0.75, abs=0.01)
    assert R.donated("p", "T1", 42, pot) == R.donated("p", "T1", 42, pot)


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
    c, control, binary = (r["arms"][k] for k in ("C", "R even, seed 42", "B'"))
    assert r["prompts"] == sum((v[2] != 1.0).any() for v in scored.values()) < len(scored)
    assert control["density"] == pytest.approx(c["density"], abs=0.02)
    assert control["mean_credit"] == pytest.approx(c["mean_credit"], rel=0.05)
    assert binary["density"] == 0 and c["corr_c"] == pytest.approx(1) and control["corr_c"] < 0.99


def clustered_prompts(n: int = 1500) -> dict:
    """On half of the prompts C pays every wrong answer, on the other half none. Four different wrong answers each."""
    rng, scored = np.random.default_rng(1), {}
    for i in range(n):
        answers = ["gold" if rng.random() < 0.3 else f"w{rng.integers(4)}" for _ in range(8)]
        exact = np.array([a == "gold" for a in answers])
        scored[f"p{i:04d}"] = ("cwe", answers, np.where(exact, 1.0, 0.5 * (i % 2)), exact.astype(float), np.zeros(8))
    return scored


def test_the_clustered_version_keeps_the_share_of_groups_without_variance():
    r = R.compare(clustered_prompts(), seeds=(42, 7), draws=3)
    c = r["arms"]["C"]["zero_variance"]
    even, clustered = (np.mean([r["arms"][f"R {v}, seed {s}"]["zero_variance"] for s in (42, 7)]) for v in R.VERSIONS)
    assert c - even > 0.05 and abs(c - clustered) < 0.02
    assert r["arms"]["R clustered, seed 42"]["density"] == pytest.approx(0.5, abs=0.04)


def test_a_prompt_without_wrong_valid_answers_is_no_donor_and_gets_no_credit():
    scored = {"a": ("cwe", ["", ""], np.array([-0.5, -0.5]), np.array([-0.5, -0.5]), np.zeros(2)),
              "b": ("cwe", ["w", "gold"], np.array([0.5, 1.0]), np.array([0.0, 1.0]), np.zeros(2)),
              "c": ("cwe", ["w", "x"], np.array([0.0, 0.4]), np.array([0.0, 0.0]), np.zeros(2))}
    pots, donors = {"b": [0.5], "c": [0.0, 0.4]}, {"cwe": ["b", "c"]}
    for seed in range(20):
        rows = R.rows_of_r(scored, "clustered", seed, {}, pots, donors)
        assert rows["a"].tolist() == [-0.5, -0.5]  # invalid stays invalid
        assert rows["b"][0] in (0.0, 0.4) and rows["b"][1] == 1.0  # b can only take from c
        assert rows["c"].tolist() == [0.5, 0.5]  # and c only from b


def measured(density: float, size: float, zero: float) -> dict:
    return {"density": density, "mean_credit": size, "zero_variance": zero}


def test_the_choice_follows_the_rule_of_the_plan():
    c = measured(0.50, 0.200, 0.40)

    def pick(even: list, clustered: list) -> str | None:
        rows = {f"R {v}, seed {i}": m for v, ms in (("even", even), ("clustered", clustered)) for i, m in enumerate(ms)}
        return R.choose({"C": c} | rows)["use"]

    good, near = measured(0.51, 0.205, 0.34), measured(0.48, 0.190, 0.41)
    assert pick([good, good], [near, near]) == "clustered"  # both allowed: the closer one
    assert pick([near, near], [good, good]) == "even"
    assert pick([good, good], [near, measured(0.54, 0.200, 0.40)]) == "even"  # one seed 4 points off in density
    assert pick([good, good], [near, measured(0.50, 0.225, 0.40)]) == "even"  # one seed 12.5% off in mean credit
    assert pick([measured(0.60, 0.2, 0.4)], [measured(0.40, 0.2, 0.4)]) is None  # neither: stop and ask


def test_the_ten_seeds_of_the_plan():
    assert R.SEEDS == (42, 1337, 80085, 7, 2024, 11, 101, 555, 3407, 9001)
    assert (R.DENSITY_POINTS, R.SIZE_SHARE) == (3.0, 0.10)
