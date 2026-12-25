"""Power of an M7 comparison between two arms, by simulation. Runs no model and reads no data (reports/M7_review.md).

  m7_power.py                                     the plan of D73: 250 items, 3 seeds, 2 more if the interval includes 0
  m7_power.py --items 1750 --seeds 5 --extra 0    five fixed seeds on more items; --seed-sd sets the seed spread
  m7_power.py --seeds 1 --extra 0 --seed-sd 0 --item-var 0.2     one SFT run against another, interval over the items

The quantity is the accuracy of one arm minus that of the other. For one seed and one item it is the true gain, plus a
shift of the whole seed (standard deviation --seed-sd), plus item noise (variance --item-var). Every seed is scored on
the same items, so a part of the item noise can be common to all seeds (--shared). An interval over the seeds cannot see
that part. The interval over seeds and items can; it is the one of crossed_interval in src/ctirl/eval/stats.py.

A rule claims a gain when its 95% interval lies above zero. At a true gain of 0 this should happen in at most 2.5% of
cases. The spreads are assumptions. Replace them with measured values once two or more seeds are trained.
"""

import argparse
from functools import cache

import numpy as np

from ctirl.eval.stats import t_quantile


@cache
def t_table() -> tuple[np.ndarray, np.ndarray]:
    df = np.geomspace(0.1, 1e5, 300)
    return np.log(df), np.log([t_quantile(0.975, d) for d in df])


def t975(df: np.ndarray) -> np.ndarray:
    """97.5% point of Student's t for many degrees of freedom at once, interpolated in a fine table."""
    return np.exp(np.interp(np.log(df), *t_table()))


def over_seeds(means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """95% interval over the per-seed differences. It sees the spread between seeds and nothing else."""
    k = means.shape[1]
    centre, half = means.mean(axis=1), t_quantile(0.975, k - 1) * means.std(axis=1, ddof=1) / np.sqrt(k)
    return centre - half, centre + half


def over_seeds_and_items(means: np.ndarray, items: int, own: float, common: float, rng) -> np.ndarray:
    """Lower end of a 95% interval that takes seeds and items both as samples (two-way random effects, Satterthwaite).
    The mean squares of the items are drawn from their known distribution, which is much faster than drawing items."""
    k, rest_df = means.shape[1], (means.shape[1] - 1) * (items - 1)
    seed_ms = items * means.var(axis=1, ddof=1)
    item_ms = (own + k * common) * rng.chisquare(items - 1, len(means)) / (items - 1)
    rest_ms = own * rng.chisquare(rest_df, len(means)) / rest_df
    extra = np.maximum(seed_ms - rest_ms, 0)  # never narrower than the interval over the items alone
    total = item_ms + extra
    spread = item_ms**2 / (items - 1) + (extra > 0) * (seed_ms**2 / (k - 1) + rest_ms**2 / rest_df)
    return means.mean(axis=1) - t975(total**2 / spread) * np.sqrt(total / (k * items))


def claims(gain: float, a: argparse.Namespace, rng) -> dict[str, float]:
    """Share of simulated experiments in which each rule claims a gain, for one true gain in points."""
    k = a.seeds + a.extra
    own, common = a.item_var * (1 - a.shared), a.item_var * a.shared
    means = gain / 100 + rng.normal(0, a.seed_sd / 100, (a.sims, k))
    means += rng.normal(0, np.sqrt(own / a.items), (a.sims, k)) + rng.normal(0, np.sqrt(common / a.items), (a.sims, 1))
    if k == 1:
        return {"1 run, interval over items": np.mean(means[:, 0] > 1.96 * np.sqrt(a.item_var / a.items))}
    low, high = over_seeds(means[:, : a.seeds])
    result = {f"{a.seeds} seeds, interval over seeds": low > 0}
    if a.extra:
        low_all, _ = over_seeds(means)
        later = (low <= 0) & (high >= 0) & (low_all > 0)
        result[f"{a.seeds} seeds, {a.extra} more if it includes zero"] = (low > 0) | later
        result[f"{k} seeds from the start, interval over seeds"] = low_all > 0
    result[f"{k} seeds, interval over seeds and items"] = over_seeds_and_items(means, a.items, own, common, rng) > 0
    return {rule: np.mean(claimed) for rule, claimed in result.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", type=int, default=250, help="items every seed is scored on")
    p.add_argument("--seeds", type=int, default=3, help="seeds trained in the first round")
    p.add_argument("--extra", type=int, default=2, help="seeds added only if the first interval includes zero")
    p.add_argument("--seed-sd", type=float, default=1.5, help="spread of the difference between seeds, in points")
    p.add_argument("--item-var", type=float, default=0.15, help="variance over items of the difference for one seed")
    p.add_argument("--shared", type=float, default=0.0, help="part of the item variance common to all seeds, 0 to 1")
    p.add_argument("--gains", type=float, nargs="+", default=[0, 2, 3, 5, 8], help="true gains to try, in points")
    p.add_argument("--sims", type=int, default=200_000)
    p.add_argument("--rng", type=int, default=1, help="seed of the simulation itself")
    a = p.parse_args()
    if a.seeds < 1 or a.items < 2 or a.item_var <= 0 or not 0 <= a.shared <= 1 or (a.seeds == 1 and a.extra):
        p.error("need --seeds >= 1, or >= 2 with --extra; --items >= 2; --item-var > 0; --shared between 0 and 1")

    rng = np.random.default_rng(a.rng)
    rows = {gain: claims(gain, a, rng) for gain in a.gains}
    print(f"{a.items} items, spread between seeds {a.seed_sd:g} points, item variance {a.item_var:g}, "
          f"{100 * a.shared:g}% of it common to all seeds, {a.sims:,} simulated experiments\n")
    rules = list(rows[a.gains[0]])
    print("| True gain | " + " | ".join(rules) + " |\n|" + "---|" * (len(rules) + 1))
    for gain, shares in rows.items():
        print(f"| {gain:g} points | " + " | ".join(f"{100 * shares[rule]:.1f}%" for rule in rules) + " |")


if __name__ == "__main__":
    main()
