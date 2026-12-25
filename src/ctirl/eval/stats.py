"""Paired intervals: over prompts (bootstrap), and over prompts and training seeds together."""

import math
from statistics import NormalDist

import numpy as np


def paired_bootstrap(a: list[float], b: list[float], resamples: int = 1000, seed: int = 42) -> dict:
    """Mean of a - b with a 95% percentile interval. Scores are per prompt and in the same order."""
    if len(a) != len(b) or not a:
        raise ValueError("paired scores must be non-empty and of equal length")
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return {"delta": float(diff.mean()), "ci_low": float(low), "ci_high": float(high), "n": len(diff)}


def _beta_share(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b), by its continued fraction (Lentz's method)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - _beta_share(b, a, 1 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    tiny, c, d = 1e-300, 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        for step in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                     -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + step * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + step / c
            c = c if abs(c) > tiny else tiny
            h *= c * d
        if abs(c * d - 1) < 1e-13:
            break
    return front * h


def t_quantile(q: float, df: float) -> float:
    """Upper quantile (q > 0.5) of Student's t for any df > 0. The lock file has no scipy."""
    z = NormalDist().inv_cdf(q)
    if df > 5000:
        return z + (z**3 + z) / (4 * df)
    low, high = 0.0, 2.0
    while 0.5 * _beta_share(df / 2, 0.5, df / (df + high * high)) > 1 - q:
        high *= 2
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if 0.5 * _beta_share(df / 2, 0.5, df / (df + mid * mid)) > 1 - q else (low, mid)
    return (low + high) / 2


def crossed_interval(diff, level: float = 0.95) -> dict:
    """Mean of a prompts x seeds table of paired differences, with an interval that covers both.

    Two-way random effects without replication, as in multi-reader multi-case studies: the variance of the mean is
    (MS_prompts + max(MS_seeds - MS_rest, 0)) / (prompts * seeds), with a t quantile and Satterthwaite degrees of
    freedom.
    With few seeds a bootstrap over seeds is too narrow; the t quantile corrects for that.
    """
    d = np.asarray(diff, dtype=float)
    if d.ndim != 2 or min(d.shape) < 2:
        raise ValueError("need a prompts x seeds table with at least two of each")
    p, s = d.shape
    mean, rows, cols = d.mean(), d.mean(axis=1), d.mean(axis=0)
    ms_prompt = s * ((rows - mean) ** 2).sum() / (p - 1)
    ms_seed = p * ((cols - mean) ** 2).sum() / (s - 1)
    ms_rest = ((d - rows[:, None] - cols[None, :] + mean) ** 2).sum() / ((p - 1) * (s - 1))
    extra = max(ms_seed - ms_rest, 0.0)
    total = ms_prompt + extra
    if total == 0:
        return {"delta": float(mean), "ci_low": float(mean), "ci_high": float(mean), "se": 0.0, "df": float("inf"),
                "seed_sd": 0.0, "per_seed": cols.tolist(), "prompts": p, "seeds": s}
    spread = ms_prompt**2 / (p - 1)
    if extra:
        spread += ms_seed**2 / (s - 1) + ms_rest**2 / ((p - 1) * (s - 1))
    df = total**2 / spread
    se = (total / (p * s)) ** 0.5
    half = t_quantile(0.5 + level / 2, df) * se
    return {"delta": float(mean), "ci_low": float(mean - half), "ci_high": float(mean + half), "se": float(se),
            "df": float(df), "seed_sd": float((extra / p) ** 0.5), "per_seed": cols.tolist(), "prompts": p, "seeds": s}
