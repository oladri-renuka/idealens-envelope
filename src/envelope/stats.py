"""Interval estimates used by the acceptance gate (preregistration D8) and E0 (D9).

wilson: score interval for one proportion (Wilson 1927; method 3 of Newcombe 1998a).
newcombe_diff: hybrid score interval for a difference of two independent proportions (method 10 of Newcombe 1998b,
"Interval estimation for the difference between independent proportions", Stat Med 17:873-890). It is built from the
two Wilson intervals, so it stays inside [-1, 1] and behaves near 0 and 1, where every gate arm sits.
"""
from __future__ import annotations

from math import sqrt

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float, float]:
    """Point estimate and 95% interval of p1 - p2."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    d = p1 - p2
    lo = d - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi


def equivalent(k1: int, n1: int, k2: int, n2: int, margin: float) -> tuple[bool, float, float, float]:
    """True when the whole 95% interval of p1 - p2 lies inside (-margin, +margin). margin is a proportion."""
    d, lo, hi = newcombe_diff(k1, n1, k2, n2)
    return (-margin < lo and hi < margin), d, lo, hi


BOOT_SEED = 20261202
BOOT_N = 10_000


def cluster_bootstrap(clusters: dict, stat, n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Point estimate and percentile 95% interval of stat(rows), resampling whole clusters with replacement.

    clusters: {cluster key: [row, ...]}; stat: list of rows -> float (may return nan, which is dropped)."""
    import numpy as np
    keys = sorted(clusters, key=str)
    groups = [clusters[k] for k in keys]
    point = stat([r for g in groups for r in g])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(groups), len(groups))
        v = stat([r for i in idx for r in groups[i]])
        if v == v:
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def cluster_bootstrap_mean(clusters: dict, n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float, float, int]:
    """Mean of per-row values (nan rows dropped) with a percentile 95% cluster-bootstrap interval; returns (mean, lo,
    hi, rows used). Same resampling as cluster_bootstrap (whole clusters, with replacement), vectorised."""
    import numpy as np
    keys = sorted(clusters, key=str)
    sums = np.array([np.nansum(np.asarray(clusters[k], float)) for k in keys])
    cnts = np.array([np.count_nonzero(~np.isnan(np.asarray(clusters[k], float))) for k in keys], float)
    used = int(cnts.sum())
    if used == 0:
        return float("nan"), float("nan"), float("nan"), 0
    point = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    g = len(keys)
    w = np.stack([np.bincount(rng.integers(0, g, g), minlength=g) for _ in range(n)]).astype(float)
    den = w @ cnts
    num = w @ sums
    ok = den > 0
    lo, hi = np.percentile(num[ok] / den[ok], [2.5, 97.5])
    return point, float(lo), float(hi), used
