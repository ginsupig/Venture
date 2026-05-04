"""Empirically-grounded seed-stage return distribution and 5-year P&L."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# Outcome buckets calibrated to public seed-stage data (Correlation Ventures,
# AngelList, Crunchbase exits 2010-2020). Probabilities sum to 1.0.
#
# Each tuple: (probability, multiple_low, multiple_high)
BASELINE_BUCKETS: list[tuple[float, float, float]] = [
    (0.65, 0.0, 0.0),     # total loss
    (0.10, 0.1, 1.0),     # zombie / sub-1x
    (0.15, 1.0, 3.0),     # modest exit
    (0.07, 3.0, 10.0),    # solid hit
    (0.025, 10.0, 50.0),  # home run
    (0.005, 50.0, 100.0), # outlier
]

HORIZON_YEARS = 5


def conviction_adjusted_buckets(
    composite: float,
) -> list[tuple[float, float, float]]:
    """Skew baseline probabilities toward the upper tail by conviction.

    composite=0.0 → baseline.
    composite=1.0 → loss prob ~0.55, top-tail ~doubled.

    Even the best-scored picks retain meaningful loss probability. This matches
    real outcomes: the difference between top-quartile and median seed managers
    is concentrated in the tail, not in the loss rate.
    """
    skew = max(0.0, min(1.0, composite))
    # shift mass: take from "total loss" and "zombie", give to upper tiers.
    shift = 0.10 * skew
    probs = [p for p, _, _ in BASELINE_BUCKETS]
    probs[0] -= shift * 0.7      # total loss
    probs[1] -= shift * 0.3      # zombie
    # Distribute shifted mass proportionally to upper tiers (3x and above).
    upper_total = sum(probs[3:])
    for i in range(3, len(probs)):
        probs[i] += shift * (probs[i] / upper_total)
    # Renormalize for numeric drift.
    s = sum(probs)
    probs = [p / s for p in probs]
    return [(p, lo, hi) for p, (_, lo, hi) in zip(probs, BASELINE_BUCKETS)]


def sample_multiple(rng: random.Random, composite: float) -> float:
    buckets = conviction_adjusted_buckets(composite)
    r = rng.random()
    cum = 0.0
    for p, lo, hi in buckets:
        cum += p
        if r <= cum:
            if hi == lo:
                return lo
            # log-uniform within bucket: small bumps inside a bucket are common,
            # huge bumps are rare — this is power-law-consistent.
            if lo == 0.0:
                return rng.uniform(lo, hi)
            log_lo, log_hi = math.log(lo), math.log(hi)
            return math.exp(rng.uniform(log_lo, log_hi))
    return 0.0  # numerical safety


def sample_exit_year(rng: random.Random) -> float:
    """Exit timing in years from investment. Uniform 2-7 truncated at horizon."""
    return rng.uniform(2.0, 7.0)


@dataclass
class PositionResult:
    name: str
    invested: float
    multiple: float
    exit_year: float
    realized_value: float


def simulate_position(
    rng: random.Random,
    name: str,
    invested: float,
    composite: float,
) -> PositionResult:
    mult = sample_multiple(rng, composite)
    exit_year = sample_exit_year(rng)
    if exit_year <= HORIZON_YEARS:
        realized = invested * mult
    else:
        # Mark to expected residual: linear glide between invested and final.
        progress = HORIZON_YEARS / exit_year
        realized = invested * (1.0 + (mult - 1.0) * progress)
        realized = max(0.0, realized)
    return PositionResult(
        name=name,
        invested=invested,
        multiple=mult,
        exit_year=exit_year,
        realized_value=realized,
    )


def simulate_portfolio(
    rng: random.Random,
    allocations: list[tuple[str, float, float]],
    cash_reserve: float = 0.0,
) -> tuple[float, list[PositionResult]]:
    """Return (ending_value, per_position) for one trial.

    allocations: list of (name, dollars, composite_score).
    cash_reserve: dollars held as cash (no return assumed).
    """
    results = [simulate_position(rng, n, d, c) for n, d, c in allocations]
    total = cash_reserve + sum(p.realized_value for p in results)
    return total, results
