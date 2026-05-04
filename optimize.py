"""Sweep portfolio configurations and rank by risk-adjusted return."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass

from returns import HORIZON_YEARS, simulate_portfolio
from scoring import ScoredCandidate

STARTING_CAPITAL = 10_000.0


def _alloc_equal(picks: list[ScoredCandidate], capital: float) -> list[tuple[str, float, float]]:
    n = len(picks)
    each = capital / n
    return [(p.name, each, p.composite) for p in picks]


def _alloc_conviction(picks: list[ScoredCandidate], capital: float) -> list[tuple[str, float, float]]:
    weights = [p.composite for p in picks]
    s = sum(weights) or 1.0
    return [(p.name, capital * (w / s), p.composite) for p, w in zip(picks, weights)]


def _alloc_top_heavy(picks: list[ScoredCandidate], capital: float) -> list[tuple[str, float, float]]:
    """Kelly-cap inspired: weight by composite^2, capped at 25% per position."""
    raw = [p.composite ** 2 for p in picks]
    s = sum(raw) or 1.0
    weights = [r / s for r in raw]
    weights = [min(w, 0.25) for w in weights]
    s2 = sum(weights) or 1.0
    weights = [w / s2 for w in weights]
    return [(p.name, capital * w, p.composite) for p, w in zip(picks, weights)]


SIZING_RULES = {
    "equal": _alloc_equal,
    "conviction": _alloc_conviction,
    "top_heavy": _alloc_top_heavy,
}


@dataclass
class ConfigResult:
    n_positions: int
    sizing: str
    reserve_pct: float
    mean_end: float
    median_end: float
    p5_end: float
    p95_end: float
    irr_median: float
    loss_prob: float
    composite_score: float


def _irr(start: float, end: float, years: float) -> float:
    if end <= 0 or start <= 0:
        return -1.0
    return (end / start) ** (1.0 / years) - 1.0


def evaluate_config(
    universe: list[ScoredCandidate],
    n_positions: int,
    sizing: str,
    reserve_pct: float,
    trials: int,
    seed: int,
) -> ConfigResult:
    if n_positions > len(universe):
        n_positions = len(universe)
    picks = universe[:n_positions]
    invest_capital = STARTING_CAPITAL * (1.0 - reserve_pct)
    reserve = STARTING_CAPITAL - invest_capital
    allocator = SIZING_RULES[sizing]
    allocations = allocator(picks, invest_capital)

    rng = random.Random(seed)
    ends: list[float] = []
    for _ in range(trials):
        end, _ = simulate_portfolio(rng, allocations, cash_reserve=reserve)
        ends.append(end)

    ends.sort()
    mean_end = statistics.fmean(ends)
    median_end = ends[len(ends) // 2]
    p5 = ends[int(0.05 * len(ends))]
    p95 = ends[int(0.95 * len(ends))]
    irr = _irr(STARTING_CAPITAL, median_end, HORIZON_YEARS)
    loss_prob = sum(1 for e in ends if e < STARTING_CAPITAL) / len(ends)

    # Composite ranking metric: favor median (robust under power-law), reward
    # mean upside, penalize downside dispersion below starting capital.
    downside = [max(0.0, STARTING_CAPITAL - e) for e in ends]
    downside_dev = math.sqrt(statistics.fmean([d * d for d in downside]))
    composite = median_end + 0.3 * mean_end - 0.5 * downside_dev

    return ConfigResult(
        n_positions=n_positions,
        sizing=sizing,
        reserve_pct=reserve_pct,
        mean_end=mean_end,
        median_end=median_end,
        p5_end=p5,
        p95_end=p95,
        irr_median=irr,
        loss_prob=loss_prob,
        composite_score=composite,
    )


def sweep(
    universe: list[ScoredCandidate],
    trials: int = 10_000,
    seed: int = 42,
) -> list[ConfigResult]:
    configs: list[ConfigResult] = []
    for n in (5, 10, 15, 20):
        for sizing in SIZING_RULES:
            for reserve in (0.0, 0.20):
                if n > len(universe):
                    continue
                cfg = evaluate_config(universe, n, sizing, reserve, trials, seed)
                configs.append(cfg)
    configs.sort(key=lambda c: c.composite_score, reverse=True)
    return configs
