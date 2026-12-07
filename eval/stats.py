"""Statistics implemented with the stdlib and numpy only: Wilson interval, bootstrap, exact McNemar, run variance."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval of a proportion k/n (0, 1 for n = 0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _ci(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    a = (1 - confidence) / 2
    lo, hi = np.quantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def bootstrap_mean(x: Sequence[float], *, resamples: int = 10000, seed: int = 0, confidence: float = 0.95):
    """(mean, lo, hi): percentile bootstrap over questions."""
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return (math.nan, math.nan, math.nan)
    idx = np.random.default_rng(seed).integers(0, a.size, size=(resamples, a.size))
    return (float(a.mean()), *_ci(a[idx].mean(axis=1), confidence))


def bootstrap_diff(
    a: Sequence[float], b: Sequence[float], *, resamples: int = 10000, seed: int = 0, confidence: float = 0.95
) -> tuple[float, float, float]:
    """(mean(a) - mean(b), lo, hi): paired percentile bootstrap, resampling questions (the pairs) with a fixed seed."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired samples must have the same length")
    if x.size == 0:
        return (math.nan, math.nan, math.nan)
    d = x - y
    idx = np.random.default_rng(seed).integers(0, d.size, size=(resamples, d.size))
    return (float(d.mean()), *_ci(d[idx].mean(axis=1), confidence))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test of paired correctness: b01 = a wrong and b right, b10 = a right and b wrong."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    b01 = sum(1 for x, y in zip(a, b) if y and not x)
    return {"a_only": b10, "b_only": b01, "p": mcnemar_p(b10, b01)}


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        return math.nan
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in set(a) | set(b))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def run_variance(per_run: Sequence[float]) -> dict:
    """Mean, sample standard deviation and range of a per-repeat metric."""
    a = np.asarray(per_run, dtype=float)
    if a.size == 0:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "min": math.nan, "max": math.nan}
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}  # fmt: skip


def cluster_ratio(
    groups: Sequence[tuple[float, float]], *, resamples: int = 10000, seed: int = 0, confidence: float = 0.95
) -> tuple[float, float, float]:
    """(ratio, lo, hi) of sum(num) / sum(den) over clusters (one (num, den) pair per question, summed over repeats).

    Percentile cluster bootstrap: whole questions are resampled, so repeats of a question and the claims of a
    question never count as independent. Clusters with den = 0 stay in (they add nothing); NaN when the total
    denominator is 0."""
    g = np.asarray(groups, dtype=float).reshape(-1, 2)
    if g.shape[0] == 0 or g[:, 1].sum() == 0:
        return (math.nan, math.nan, math.nan)
    idx = np.random.default_rng(seed).integers(0, g.shape[0], size=(resamples, g.shape[0]))
    num, den = g[idx, 0].sum(axis=1), g[idx, 1].sum(axis=1)
    ok = den > 0
    return (float(g[:, 0].sum() / g[:, 1].sum()), *_ci(num[ok] / den[ok], confidence))
