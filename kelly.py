"""Fractional Kelly sizing under power-law payoffs.

Full Kelly under fat-tailed payoffs is well-known to bankrupt portfolios:
the variance estimate is unreliable and outsized bets lose to the next
drawdown. We use fractional Kelly (default 0.25×) plus a hard per-position
cap. This is the practitioner consensus for non-Gaussian payoffs
(MacLean & Ziemba; Thorp 2006).

Kelly under a discrete outcome distribution {(p_i, multiple_i)}:
    f* = argmax_f  Σ_i p_i · log(1 + f · (m_i - 1))

We solve numerically (1-D, well-behaved). The optimum is in [0, 1] for any
payoff with positive expected log-return; we cap at the hard limit.
"""

from __future__ import annotations

import math

from returns import conviction_adjusted_buckets


def _expected_log_growth(f: float, buckets: list[tuple[float, float, float]]) -> float:
    """E[log(1 + f * (m - 1))] over discrete buckets, using bucket midpoints
    in log-space (consistent with the log-uniform sampler in returns.py)."""
    if f <= 0:
        return 0.0
    total = 0.0
    for p, lo, hi in buckets:
        if hi == lo == 0.0:
            m = 0.0
        elif lo == 0.0:
            m = hi / 2.0
        else:
            m = math.exp((math.log(lo) + math.log(hi)) / 2.0)
        x = 1.0 + f * (m - 1.0)
        if x <= 1e-9:
            return -1e9  # ruin: log(0)
        total += p * math.log(x)
    return total


def optimal_kelly_fraction(composite_score: float) -> float:
    """Numerical 1-D maximization of expected log growth.

    Returns f* in [0, 1] under the conviction-adjusted outcome distribution
    for a candidate with the given composite score (0–10).
    """
    buckets = conviction_adjusted_buckets(composite_score / 10.0)
    # Coarse grid search then refine — function is concave on [0, 1].
    best_f, best_g = 0.0, 0.0
    for i in range(1, 101):
        f = i / 100.0
        g = _expected_log_growth(f, buckets)
        if g > best_g:
            best_g, best_f = g, f
    # Refine around best_f.
    lo = max(0.0, best_f - 0.01)
    hi = min(1.0, best_f + 0.01)
    for i in range(1, 21):
        f = lo + (hi - lo) * (i / 20.0)
        g = _expected_log_growth(f, buckets)
        if g > best_g:
            best_g, best_f = g, f
    return best_f


def fractional_kelly_weights(
    composite_scores: list[float],
    kelly_fraction: float = 0.25,
    cap: float = 0.20,
) -> list[float]:
    """Per-position weight as fraction of total capital.

    Each candidate's standalone Kelly is scaled by `kelly_fraction` (0.25× is
    standard practice), capped at `cap`, then normalized so total ≤ 1. If
    the sum exceeds 1 (over-bet), we proportionally scale down — this is
    the correct multi-asset adjustment.
    """
    raw = [kelly_fraction * optimal_kelly_fraction(s) for s in composite_scores]
    capped = [min(cap, w) for w in raw]
    total = sum(capped)
    if total > 1.0:
        capped = [w / total for w in capped]
    return capped
