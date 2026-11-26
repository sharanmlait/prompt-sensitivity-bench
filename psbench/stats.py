"""Statistics helpers: bootstrap CIs, exact McNemar, Holm correction."""

from __future__ import annotations

from math import comb

import numpy as np


def bootstrap_indices(n: int, samples: int, seed: int) -> np.ndarray:
    """(samples, n) matrix of resampled question indices. Reuse the SAME matrix for every
    statistic of one model so the CIs are paired (resampling questions, not calls)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(samples, n))


def percentile_ci(values: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test on paired correctness vectors.

    Only discordant questions matter: b01 = A wrong & B right, b10 = A right & B wrong.
    Under H0 (same accuracy) each discordant question is a fair coin flip.
    """
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    b01 = int(np.sum(~a & b))
    b10 = int(np.sum(a & ~b))
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "p": 1.0}
    k = min(b01, b10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"b01": b01, "b10": b10, "p": min(1.0, p)}


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error across all pairs)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[i])
        running = max(running, val)
        adj[i] = running
    return adj
