"""The interval over prompts and training seeds, and the t quantile behind it."""

import numpy as np
import pytest

from ctirl.eval.stats import crossed_interval, t_quantile


@pytest.mark.parametrize("df,value", [(1, 12.7062), (2, 4.30265), (3, 3.18245), (10, 2.22814), (30, 2.04227),
                                      (120, 1.97993), (1e9, 1.95996)])
def test_t_quantile_against_the_table(df, value):
    assert t_quantile(0.975, df) == pytest.approx(value, abs=1e-5)


def test_without_seed_effects_it_is_the_interval_over_prompts():
    rng = np.random.default_rng(1)
    rows = rng.normal(0.1, 1, size=(500, 1))
    got = crossed_interval(np.repeat(rows, 3, axis=1))  # the three seeds agree exactly
    assert got["se"] == pytest.approx(rows.std(ddof=1) / 500**0.5) and got["df"] == pytest.approx(499)
    assert got["delta"] == pytest.approx(rows.mean()) and got["seed_sd"] < 1e-12


def test_with_only_seed_effects_it_is_the_t_interval_over_seeds():
    seeds = np.array([[0.01, 0.03, 0.08]])
    got = crossed_interval(np.repeat(seeds, 400, axis=0))  # every prompt gives the same difference
    assert got["df"] == pytest.approx(2) and got["se"] == pytest.approx(seeds.std(ddof=1) / 3**0.5)
    assert got["ci_high"] - got["delta"] == pytest.approx(4.30265 * got["se"], rel=1e-4)


def test_it_is_antisymmetric_and_refuses_one_seed():
    d = np.random.default_rng(2).normal(size=(50, 3))
    a, b = crossed_interval(d), crossed_interval(-d)
    assert a["delta"] == pytest.approx(-b["delta"]) and a["ci_low"] == pytest.approx(-b["ci_high"])
    with pytest.raises(ValueError):
        crossed_interval(d[:, :1])


def test_coverage_with_three_seeds_and_a_real_seed_effect():
    """Made-up data: 300 prompts, 3 seeds, a true difference of 0. A fixed seed, so the numbers are always the same."""
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(400):
        d = rng.normal(0, 0.03, size=(1, 3)) + rng.normal(0, 0.3, size=(300, 1)) + rng.normal(0, 0.4, size=(300, 3))
        r = crossed_interval(d)
        hits += r["ci_low"] <= 0 <= r["ci_high"]
    assert 0.92 <= hits / 400 <= 0.985
