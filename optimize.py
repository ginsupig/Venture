"""Run all strategies on the same universe, compare, and report."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass

from engine import STARTING_CAPITAL, STRATEGIES, Telemetry
from returns import HORIZON_MONTHS
from signals import ScoredCandidate


@dataclass
class StrategyResult:
    name: str
    mean: float
    median: float
    p5: float
    p95: float
    irr_median: float
    loss_prob: float
    sortino: float
    avg_top1: float
    avg_top3: float
    avg_drawdown: float


def _irr(start: float, end: float, years: float) -> float:
    if end <= 0 or start <= 0:
        return -1.0
    return (end / start) ** (1.0 / years) - 1.0


def _modified_sortino(ends: list[float]) -> float:
    """Mean excess return / downside deviation around STARTING_CAPITAL.

    Apply a small downside floor (1% of starting capital) so a strategy that
    is merely lucky on a finite sample doesn't get an infinite score.
    """
    excess = [e - STARTING_CAPITAL for e in ends]
    mean_excess = statistics.fmean(excess)
    downside = [min(0.0, x) ** 2 for x in excess]
    dd = math.sqrt(statistics.fmean(downside))
    floor = 0.01 * STARTING_CAPITAL
    return mean_excess / max(dd, floor)


def evaluate_strategy(
    name: str,
    universe: list[ScoredCandidate],
    trials: int,
    seed: int,
) -> tuple[StrategyResult, list[Telemetry]]:
    fn = STRATEGIES[name]
    ends: list[float] = []
    top1s: list[float] = []
    top3s: list[float] = []
    drawdowns: list[float] = []
    samples: list[Telemetry] = []
    rng = random.Random(seed)
    for i in range(trials):
        sub_rng = random.Random(rng.randint(0, 2**31 - 1))
        tel = fn(sub_rng, universe)
        ends.append(tel.ending_value)
        top1s.append(tel.top1_contribution)
        top3s.append(tel.top3_contribution)
        drawdowns.append(tel.max_drawdown)
        if i < 3:
            samples.append(tel)

    ends.sort()
    result = StrategyResult(
        name=name,
        mean=statistics.fmean(ends),
        median=ends[len(ends) // 2],
        p5=ends[max(0, int(0.05 * len(ends)))],
        p95=ends[min(len(ends) - 1, int(0.95 * len(ends)))],
        irr_median=_irr(STARTING_CAPITAL, ends[len(ends) // 2],
                        HORIZON_MONTHS / 12.0),
        loss_prob=sum(1 for e in ends if e < STARTING_CAPITAL) / len(ends),
        sortino=_modified_sortino(ends),
        avg_top1=statistics.fmean(top1s),
        avg_top3=statistics.fmean(top3s),
        avg_drawdown=statistics.fmean(drawdowns),
    )
    return result, samples


def evaluate_all(
    universe: list[ScoredCandidate],
    trials: int = 5000,
    seed: int = 42,
) -> tuple[list[StrategyResult], dict[str, list[Telemetry]]]:
    results: list[StrategyResult] = []
    samples: dict[str, list[Telemetry]] = {}
    for name in STRATEGIES:
        r, s = evaluate_strategy(name, universe, trials, seed)
        results.append(r)
        samples[name] = s
    return results, samples
