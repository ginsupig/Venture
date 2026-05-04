"""End-to-end runner: fetch → score → simulate → optimize → report."""

from __future__ import annotations

import argparse
import random
import sys

from optimize import STARTING_CAPITAL, SIZING_RULES, evaluate_config, sweep
from returns import HORIZON_YEARS, simulate_portfolio
from scoring import ScoredCandidate, score, select
from seed_sources import Candidate, fetch_all


def _format_money(x: float) -> str:
    return f"${x:,.0f}"


def _format_pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def header(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def show_universe(universe: list[ScoredCandidate], n: int = 25) -> None:
    header(f"Top {n} candidates by composite score")
    print(f"{'#':>2}  {'score':>5}  {'src':<8}  name")
    print("-" * 72)
    for i, c in enumerate(universe[:n], start=1):
        srcs = ",".join(c.sources)
        print(f"{i:>2}  {c.composite:>5.2f}  {srcs:<8}  {c.name[:48]}")


def show_results(configs) -> None:
    header("Portfolio configuration results (sorted by composite metric)")
    cols = (
        f"{'n':>2}  {'sizing':<10}  {'res':>4}  "
        f"{'mean':>9}  {'median':>9}  {'p5':>8}  {'p95':>10}  "
        f"{'IRR':>7}  {'loss%':>6}"
    )
    print(cols)
    print("-" * len(cols))
    for c in configs[:12]:
        print(
            f"{c.n_positions:>2}  {c.sizing:<10}  "
            f"{int(c.reserve_pct * 100):>3}%  "
            f"{_format_money(c.mean_end):>9}  "
            f"{_format_money(c.median_end):>9}  "
            f"{_format_money(c.p5_end):>8}  "
            f"{_format_money(c.p95_end):>10}  "
            f"{_format_pct(c.irr_median):>7}  "
            f"{c.loss_prob * 100:>5.1f}%"
        )


def show_winner(universe, configs) -> None:
    best = configs[0]
    header("Recommended strategy")
    print(f"  Positions:   {best.n_positions}")
    print(f"  Sizing:      {best.sizing}")
    print(f"  Reserve:     {int(best.reserve_pct * 100)}% in cash")
    print(f"  Capital:     {_format_money(STARTING_CAPITAL)}")
    print()
    invest = STARTING_CAPITAL * (1.0 - best.reserve_pct)
    allocator = SIZING_RULES[best.sizing]
    picks = universe[: best.n_positions]
    allocations = allocator(picks, invest)
    print(f"  {'name':<40}  {'score':>5}  {'$ invested':>12}")
    print("  " + "-" * 62)
    for name, dollars, composite in allocations:
        print(f"  {name[:40]:<40}  {composite:>5.2f}  {_format_money(dollars):>12}")
    print(f"  {'cash reserve':<40}  {'-':>5}  {_format_money(STARTING_CAPITAL - invest):>12}")
    print()
    print(f"  5-year median ending value:  {_format_money(best.median_end)} "
          f"(IRR {_format_pct(best.irr_median)})")
    print(f"  5-year mean ending value:    {_format_money(best.mean_end)}")
    print(f"  5th–95th percentile range:   "
          f"{_format_money(best.p5_end)} – {_format_money(best.p95_end)}")
    print(f"  Probability of losing money: {best.loss_prob * 100:.1f}%")


def show_example_trial(universe, configs, seed: int = 7) -> None:
    """Print a single trial under the recommended strategy for intuition."""
    best = configs[0]
    invest = STARTING_CAPITAL * (1.0 - best.reserve_pct)
    reserve = STARTING_CAPITAL - invest
    allocator = SIZING_RULES[best.sizing]
    picks = universe[: best.n_positions]
    allocations = allocator(picks, invest)
    rng = random.Random(seed)
    end, positions = simulate_portfolio(rng, allocations, cash_reserve=reserve)
    header(f"Single 5-year trial (seed={seed})")
    print(f"  {'name':<40}  {'mult':>6}  {'exit yr':>7}  {'final':>10}")
    print("  " + "-" * 70)
    for p in positions:
        exit_str = f"{p.exit_year:.1f}" if p.exit_year <= HORIZON_YEARS else f">{HORIZON_YEARS}"
        print(f"  {p.name[:40]:<40}  {p.multiple:>5.2f}x  {exit_str:>7}  "
              f"{_format_money(p.realized_value):>10}")
    print(f"  {'cash':<40}  {'-':>6}  {'-':>7}  {_format_money(reserve):>10}")
    print(f"\n  Trial ending value: {_format_money(end)} "
          f"({_format_pct(end / STARTING_CAPITAL - 1)})")


def _synthetic_universe() -> list[ScoredCandidate]:
    """Offline fallback so the simulator runs without network access."""
    fake_names = [
        ("CipherWeave", ["hn", "gh"], 0.92),
        ("Lumen Robotics", ["hn", "ph"], 0.88),
        ("Sundial AI", ["gh", "ph", "hn"], 0.86),
        ("Rivulet DB", ["gh"], 0.81),
        ("Quorra Health", ["hn", "ph"], 0.78),
        ("PaperKite", ["ph"], 0.74),
        ("Kestrel Compute", ["hn", "gh"], 0.72),
        ("Marrow Edge", ["gh"], 0.70),
        ("OpenLedger", ["hn"], 0.68),
        ("BasilOS", ["gh", "hn"], 0.66),
        ("Nimbus Forms", ["ph"], 0.62),
        ("Tessera Labs", ["hn"], 0.60),
        ("Helix Trace", ["gh"], 0.58),
        ("Atlas Pages", ["ph"], 0.55),
        ("Forge Studio", ["hn", "gh"], 0.53),
        ("Glia Notes", ["ph", "hn"], 0.50),
        ("Quietnet", ["gh"], 0.48),
        ("Driftwood AI", ["hn"], 0.45),
        ("Beacon Mesh", ["gh"], 0.42),
        ("Slate Capital", ["ph"], 0.40),
    ]
    out = []
    for name, srcs, comp in fake_names:
        out.append(ScoredCandidate(
            name=name, composite=comp, sources=sorted(srcs),
            per_source={s: comp for s in srcs},
            members=[Candidate(name=name, source=srcs[0], raw_signal=comp)],
        ))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VC seed returns simulation")
    parser.add_argument("--trials", type=int, default=10_000,
                        help="Monte Carlo trials per configuration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true",
                        help="Skip network and use a synthetic candidate universe")
    parser.add_argument("--top", type=int, default=25,
                        help="How many top candidates to display")
    args = parser.parse_args(argv)

    if args.offline:
        print("Running offline with synthetic candidate universe.")
        universe = _synthetic_universe()
    else:
        print("Fetching candidates from Hacker News, GitHub, and Product Hunt...")
        try:
            raw = fetch_all(verbose=True)
        except Exception as e:
            print(f"Network fetch failed ({e}); falling back to synthetic universe.")
            universe = _synthetic_universe()
        else:
            if not raw:
                print("No candidates fetched; falling back to synthetic universe.")
                universe = _synthetic_universe()
            else:
                universe = score(raw)

    if not universe:
        print("Empty universe — nothing to simulate.", file=sys.stderr)
        return 1

    show_universe(universe, n=args.top)
    print(f"\nRunning sweep: {args.trials:,} trials per configuration...")
    configs = sweep(universe, trials=args.trials, seed=args.seed)
    show_results(configs)
    show_winner(universe, configs)
    show_example_trial(universe, configs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
