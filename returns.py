"""Power-law outcome distribution + per-position monthly trajectory.

Distribution calibrated to public seed exit data 2010-2020 (Correlation
Ventures, AngelList, Crunchbase). Probabilities sum to 1.0.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# (probability, multiple_low, multiple_high)
BASELINE_BUCKETS: list[tuple[float, float, float]] = [
    (0.65, 0.0, 0.0),       # total loss
    (0.10, 0.1, 1.0),       # zombie / sub-1x
    (0.15, 1.0, 3.0),       # modest exit
    (0.07, 3.0, 10.0),      # solid hit
    (0.025, 10.0, 50.0),    # home run
    (0.005, 50.0, 300.0),   # rare outlier (fatter tail than V20)
]

HORIZON_MONTHS = 60


def conviction_adjusted_buckets(
    composite_norm: float,
) -> list[tuple[float, float, float]]:
    """Skew probabilities toward upper tail by composite score.

    composite_norm in [0, 1]. composite_norm=0 → baseline.
    composite_norm=1 → loss prob ≈ 0.55, top-tail mass roughly doubles.

    Even top picks retain meaningful loss probability — the empirical
    difference between top-quartile and median seed managers is dominated
    by tail capture, not loss avoidance.
    """
    skew = max(0.0, min(1.0, composite_norm))
    shift = 0.10 * skew
    probs = [p for p, _, _ in BASELINE_BUCKETS]
    probs[0] -= shift * 0.7
    probs[1] -= shift * 0.3
    upper_total = sum(probs[3:])
    for i in range(3, len(probs)):
        probs[i] += shift * (probs[i] / upper_total)
    s = sum(probs)
    probs = [p / s for p in probs]
    return [(p, lo, hi) for p, (_, lo, hi) in zip(probs, BASELINE_BUCKETS)]


def sample_terminal_multiple(rng: random.Random, composite_score: float) -> float:
    """Sample the hidden terminal multiple for a position (composite 0-10)."""
    buckets = conviction_adjusted_buckets(composite_score / 10.0)
    r = rng.random()
    cum = 0.0
    for p, lo, hi in buckets:
        cum += p
        if r <= cum:
            if hi == lo:
                return lo
            if lo == 0.0:
                return rng.uniform(lo, hi)
            return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return 0.0


def sample_exit_month(rng: random.Random, multiple: float) -> int:
    """Exit timing in months from investment.

    Empirical pattern: failures fail fast; winners take longer to mature.
    """
    if multiple < 1.0:
        return rng.randint(12, 36)         # losses surface inside 1-3 years
    if multiple < 3.0:
        return rng.randint(24, 60)
    if multiple < 10.0:
        return rng.randint(36, 72)
    return rng.randint(48, 96)              # winners take 4-8 years


def trajectory_value(invested: float, terminal_mult: float,
                     month_in_position: int, exit_month: int) -> float:
    """Mark-to-market value at month_in_position (clamped to exit_month).

    Shape depends on terminal multiple:
      M < 1   : exponential decay
      1 ≤ M<5 : linear ramp
      M ≥ 5   : sigmoid (slow then fast)
    """
    t = max(0, min(month_in_position, exit_month))
    if exit_month <= 0:
        return invested * terminal_mult
    frac = t / exit_month

    if terminal_mult < 1.0:
        # Exponential decay toward terminal_mult * invested.
        decay = math.exp(-2.5 * frac)
        return invested * (terminal_mult + (1.0 - terminal_mult) * decay)
    if terminal_mult < 5.0:
        return invested * (1.0 + (terminal_mult - 1.0) * frac)
    # Sigmoid — slow first half, accelerating second half. Calibrated so
    # value(0)=invested, value(exit)=invested*terminal_mult.
    s = 1.0 / (1.0 + math.exp(-6.0 * (frac - 0.6)))
    s0 = 1.0 / (1.0 + math.exp(-6.0 * (0.0 - 0.6)))
    s1 = 1.0 / (1.0 + math.exp(-6.0 * (1.0 - 0.6)))
    s_norm = (s - s0) / (s1 - s0)
    return invested * (1.0 + (terminal_mult - 1.0) * s_norm)


def quality_from_terminal(multiple: float) -> float:
    """Map a terminal multiple to a 0-10 'true quality' score for the
    observable signal-evolution model."""
    if multiple == 0.0:
        return 1.5
    if multiple < 1.0:
        return 3.0
    if multiple < 3.0:
        return 5.0
    if multiple < 10.0:
        return 7.0
    if multiple < 50.0:
        return 8.5
    return 9.5


@dataclass
class Outcome:
    name: str
    invested: float
    terminal_multiple: float
    exit_month: int
    realized_value: float
