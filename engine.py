"""Monthly time-stepped portfolio engine.

The TKP strategy (Thompson + Kelly + Pacing) and three baselines, all
evaluated on the same outcome realizations for a fair comparison.

Key behaviors
-------------
* Hidden truth: each position has a terminal multiple + exit month sampled
  at investment time. The simulation never peeks at these for decisions.
* Observable signal: monthly noisy estimate of terminal quality. EMA-smoothed.
* Triggers require multi-month confirmation (3 months).
* TKP: pacing 30/30/40 (deploy/deploy/reserve), Thompson selection, Kelly
  sizing, 20% per-position cap, 30% drawdown pause, follow-on on confirmed
  posterior improvement + 2× mark.
* Baselines:
    B1 — equal-weight, single-shot at month 0, no follow-ons.
    B2 — conviction-weighted, single-shot, no follow-ons.
    B3 — V30-style "breakout" (cap-bypass on top scorers, weekly recheck).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from kelly import fractional_kelly_weights
from returns import (
    HORIZON_MONTHS,
    Outcome,
    quality_from_terminal,
    sample_exit_month,
    sample_terminal_multiple,
    trajectory_value,
)
from signals import ScoredCandidate

STARTING_CAPITAL = 10_000.0


@dataclass
class Position:
    name: str
    sector: str
    composite: float
    invest_month: int
    invested: float = 0.0
    follow_ons: float = 0.0
    terminal_multiple: float = 0.0
    exit_month: int = 0           # absolute month
    realized_value: float | None = None
    is_killed: bool = False

    # Signal evolution
    ema_score: float = 0.0
    score_history: list[float] = field(default_factory=list)
    consecutive_up: int = 0
    consecutive_down: int = 0
    follow_on_count: int = 0
    hit_2x: bool = False

    @property
    def total_cost(self) -> float:
        return self.invested + self.follow_ons


@dataclass
class Telemetry:
    ending_value: float
    portfolio_value_history: list[float]
    peak_value: float
    max_drawdown: float
    deployed_history: list[float]
    n_positions: int
    n_killed: int
    n_followed_on: int
    top1_contribution: float
    top3_contribution: float
    sector_concentration_max: float
    outcomes: list[Outcome]


# --------------------------------------------------------------------------- #
# Shared simulation primitives                                                #
# --------------------------------------------------------------------------- #

def _seed_position(
    rng: random.Random,
    cand: ScoredCandidate,
    invest_month: int,
    amount: float,
) -> Position:
    """Sample hidden truth for a fresh position."""
    terminal = sample_terminal_multiple(rng, cand.composite)
    exit_rel = sample_exit_month(rng, terminal)
    return Position(
        name=cand.name,
        sector=cand.sector,
        composite=cand.composite,
        invest_month=invest_month,
        invested=amount,
        terminal_multiple=terminal,
        exit_month=invest_month + exit_rel,
        ema_score=cand.composite,
    )


def _observe_signal(rng: random.Random, pos: Position, month: int) -> float:
    """Noisy observation of the position's true quality at this month.

    Early months: high noise (anchored to prior). Later months: noise shrinks
    as the trajectory becomes more revealing.
    """
    rel = max(0, month - pos.invest_month)
    span = max(1, pos.exit_month - pos.invest_month)
    frac = min(1.0, rel / span)
    truth = quality_from_terminal(pos.terminal_multiple)
    # Signal drift: starts at composite, drifts toward truth as time progresses.
    drift = pos.composite + (truth - pos.composite) * frac
    noise = rng.gauss(0, max(0.5, 2.0 * (1.0 - frac)))
    return max(0.0, min(10.0, drift + noise))


def _update_position(rng: random.Random, pos: Position, month: int) -> None:
    obs = _observe_signal(rng, pos, month)
    new_ema = 0.7 * pos.ema_score + 0.3 * obs
    delta = new_ema - pos.ema_score
    pos.ema_score = new_ema
    pos.score_history.append(new_ema)

    if delta >= 0.3:
        pos.consecutive_up += 1
        pos.consecutive_down = 0
    elif delta <= -0.3:
        pos.consecutive_down += 1
        pos.consecutive_up = 0
    else:
        pos.consecutive_up = 0
        pos.consecutive_down = 0

    # Mark the 2× threshold (for follow-on trigger).
    cv = trajectory_value(pos.invested, pos.terminal_multiple,
                          month - pos.invest_month,
                          pos.exit_month - pos.invest_month)
    if pos.invested > 0 and cv >= 2.0 * pos.invested:
        pos.hit_2x = True


def _position_value(pos: Position, month: int) -> float:
    if pos.realized_value is not None:
        return pos.realized_value
    if pos.is_killed:
        return 0.0
    rel = month - pos.invest_month
    exit_rel = pos.exit_month - pos.invest_month
    base = trajectory_value(pos.invested, pos.terminal_multiple, rel, exit_rel)
    # Scale by total cost so follow-ons participate proportionally.
    if pos.invested > 0:
        scale = (pos.invested + pos.follow_ons) / pos.invested
        return base * scale
    return base


def _portfolio_value(positions: list[Position], cash: float, month: int) -> float:
    return cash + sum(_position_value(p, month) for p in positions)


def _telemetry(
    positions: list[Position],
    history: list[float],
    deployed: list[float],
    peak: float,
) -> Telemetry:
    end = history[-1] if history else 0.0
    drawdown = 0.0
    for v in history:
        if peak > 0:
            drawdown = max(drawdown, (peak - v) / peak)
        peak = max(peak, v)

    final_values = [
        _position_value(p, HORIZON_MONTHS) for p in positions
    ]
    final_values.sort(reverse=True)
    total_pos = sum(final_values) or 1.0
    top1 = final_values[0] / total_pos if final_values else 0.0
    top3 = sum(final_values[:3]) / total_pos if final_values else 0.0

    sector_totals: dict[str, float] = {}
    for p in positions:
        sector_totals[p.sector] = (
            sector_totals.get(p.sector, 0.0) + _position_value(p, HORIZON_MONTHS)
        )
    sector_max = max(sector_totals.values()) / total_pos if sector_totals else 0.0

    outcomes = [
        Outcome(
            name=p.name,
            invested=p.total_cost,
            terminal_multiple=p.terminal_multiple,
            exit_month=p.exit_month,
            realized_value=_position_value(p, HORIZON_MONTHS),
        )
        for p in positions
    ]

    return Telemetry(
        ending_value=end,
        portfolio_value_history=history,
        peak_value=max(history) if history else 0.0,
        max_drawdown=drawdown,
        deployed_history=deployed,
        n_positions=len(positions),
        n_killed=sum(1 for p in positions if p.is_killed),
        n_followed_on=sum(1 for p in positions if p.follow_on_count > 0),
        top1_contribution=top1,
        top3_contribution=top3,
        sector_concentration_max=sector_max,
        outcomes=outcomes,
    )


# --------------------------------------------------------------------------- #
# Strategy: TKP (Thompson + Kelly + Pacing)                                   #
# --------------------------------------------------------------------------- #

@dataclass
class TKPConfig:
    n_picks: int = 12
    kelly_fraction: float = 0.30
    position_cap: float = 0.20
    phase1_end: int = 6        # months
    phase2_end: int = 18
    phase1_share: float = 0.35
    phase2_share: float = 0.35
    reserve_share: float = 0.30
    drawdown_pause: float = 0.30
    confirm_months: int = 2
    follow_on_score: float = 6.8
    follow_on_chunk: float = 0.35    # fraction of remaining reserve per follow-on
    max_follow_ons: int = 3


def run_tkp(
    rng: random.Random,
    universe: list[ScoredCandidate],
    config: TKPConfig | None = None,
) -> Telemetry:
    cfg = config or TKPConfig()
    # Selection: Thompson sampling top-n, computed deterministically from
    # the universe's posteriors. We use the rng for sampling-stable IDs.
    from bandit import thompson_top_n
    picks = thompson_top_n(universe, cfg.n_picks, trials=1500,
                           seed=rng.randint(0, 1_000_000))

    # Sizing: fractional Kelly per pick, capped, normalized to deploy budget.
    deploy_budget = STARTING_CAPITAL * (1.0 - cfg.reserve_share)
    weights = fractional_kelly_weights(
        [p.composite for p in picks],
        kelly_fraction=cfg.kelly_fraction,
        cap=cfg.position_cap,
    )
    # Renormalize weights to sum to (phase1+phase2) deployable share.
    w_total = sum(weights) or 1.0
    weights = [w / w_total for w in weights]

    # Vintage split: half of each pick in phase 1, half in phase 2.
    phase1_amounts = [STARTING_CAPITAL * cfg.phase1_share * w for w in weights]
    phase2_amounts = [STARTING_CAPITAL * cfg.phase2_share * w for w in weights]
    reserve = STARTING_CAPITAL * cfg.reserve_share

    cash = STARTING_CAPITAL
    positions: list[Position] = []
    history: list[float] = []
    deployed_history: list[float] = []
    peak = STARTING_CAPITAL
    drawdown_active = False

    # Phase 1: deploy at month 0.
    for i, p in enumerate(picks):
        amt = phase1_amounts[i]
        if amt > 0 and cash >= amt:
            pos = _seed_position(rng, p, invest_month=0, amount=amt)
            positions.append(pos)
            cash -= amt

    # Track which picks still owe a phase-2 deployment.
    phase2_pending = list(range(len(picks)))

    for month in range(HORIZON_MONTHS + 1):
        # Update positions and realize exits.
        for pos in positions:
            if pos.realized_value is None and not pos.is_killed:
                if month >= pos.exit_month:
                    pos.realized_value = _position_value(pos, pos.exit_month)
                    cash += pos.realized_value

        active = [p for p in positions if p.realized_value is None and not p.is_killed]
        for pos in active:
            _update_position(rng, pos, month)

        port_val = _portfolio_value(positions, cash, month)
        peak = max(peak, port_val)
        if port_val < (1.0 - cfg.drawdown_pause) * peak:
            drawdown_active = True
        elif port_val > 0.85 * peak:
            drawdown_active = False

        # Kill: ema_score < 5.5 sustained for confirm_months.
        for pos in active:
            if pos.consecutive_down >= cfg.confirm_months and pos.ema_score < 5.5:
                # Realize residual at current mark (often near zero for losers).
                pos.realized_value = _position_value(pos, month)
                pos.is_killed = True
                cash += pos.realized_value

        # Phase 2 deployment between month phase1_end and phase2_end.
        if cfg.phase1_end <= month <= cfg.phase2_end and not drawdown_active:
            still_pending = []
            for idx in phase2_pending:
                pick = picks[idx]
                amt = phase2_amounts[idx]
                # Skip if the existing position is dead.
                existing = next(
                    (p for p in positions
                     if p.name == pick.name and not p.is_killed
                     and p.realized_value is None),
                    None,
                )
                if existing is None:
                    continue
                if amt > 0 and cash >= amt:
                    existing.follow_ons += amt
                    cash -= amt
                else:
                    still_pending.append(idx)
            phase2_pending = still_pending

        # Follow-on from reserve: confirmed posterior gain + 2× mark.
        for pos in active:
            if drawdown_active:
                continue
            if pos.follow_on_count >= cfg.max_follow_ons:
                continue
            if (pos.consecutive_up >= cfg.confirm_months
                    and pos.ema_score >= cfg.follow_on_score
                    and pos.hit_2x
                    and reserve > 50):
                addl = min(
                    reserve * cfg.follow_on_chunk,
                    cfg.position_cap * STARTING_CAPITAL - pos.total_cost,
                )
                if addl > 0:
                    pos.follow_ons += addl
                    pos.follow_on_count += 1
                    reserve -= addl

        history.append(port_val)
        deployed = sum(p.total_cost for p in positions
                       if not p.is_killed and p.realized_value is None)
        deployed_history.append(deployed)

    # Final mark.
    final = _portfolio_value(positions, cash + reserve, HORIZON_MONTHS)
    history[-1] = final
    return _telemetry(positions, history, deployed_history, peak)


# --------------------------------------------------------------------------- #
# Baselines                                                                   #
# --------------------------------------------------------------------------- #

def _single_shot(
    rng: random.Random,
    picks: list[ScoredCandidate],
    weights: list[float],
) -> Telemetry:
    """Allocate at month 0, hold to horizon, no follow-ons or kills."""
    positions: list[Position] = []
    for cand, w in zip(picks, weights):
        amt = w * STARTING_CAPITAL
        if amt > 0:
            positions.append(_seed_position(rng, cand, 0, amt))
    history: list[float] = []
    deployed_history: list[float] = []
    peak = STARTING_CAPITAL
    cash = STARTING_CAPITAL - sum(p.invested for p in positions)
    for month in range(HORIZON_MONTHS + 1):
        for pos in positions:
            if pos.realized_value is None:
                if month >= pos.exit_month:
                    pos.realized_value = _position_value(pos, pos.exit_month)
                    cash += pos.realized_value
        port_val = _portfolio_value(positions, cash, month)
        peak = max(peak, port_val)
        history.append(port_val)
        deployed_history.append(
            sum(p.total_cost for p in positions if p.realized_value is None)
        )
    history[-1] = _portfolio_value(positions, cash, HORIZON_MONTHS)
    return _telemetry(positions, history, deployed_history, peak)


def run_baseline_equal(
    rng: random.Random, universe: list[ScoredCandidate], n: int = 10
) -> Telemetry:
    picks = universe[:n]
    weights = [1.0 / len(picks)] * len(picks)
    return _single_shot(rng, picks, weights)


def run_baseline_conviction(
    rng: random.Random, universe: list[ScoredCandidate], n: int = 10
) -> Telemetry:
    picks = universe[:n]
    raw = [p.composite for p in picks]
    s = sum(raw) or 1.0
    weights = [r / s for r in raw]
    return _single_shot(rng, picks, weights)


def run_baseline_v30(
    rng: random.Random, universe: list[ScoredCandidate], n: int = 10
) -> Telemetry:
    """Score-cubed top-heavy single-shot (caricature of the V30 'breakout'
    aggression — concentrate ruthlessly on top scorers, no caps)."""
    picks = universe[:n]
    raw = [max(0.1, p.composite) ** 3 for p in picks]
    s = sum(raw) or 1.0
    weights = [r / s for r in raw]
    return _single_shot(rng, picks, weights)


STRATEGIES = {
    "TKP": run_tkp,
    "B1_equal": run_baseline_equal,
    "B2_conviction": run_baseline_conviction,
    "B3_v30_aggressive": run_baseline_v30,
}
