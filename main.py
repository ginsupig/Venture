"""Orchestrator: fetch → score → run all strategies → dashboard."""

from __future__ import annotations

import argparse
import sys

from engine import STARTING_CAPITAL
from optimize import StrategyResult, evaluate_all
from returns import HORIZON_MONTHS
from seed_sources import Candidate, fetch_all
from signals import ScoredCandidate, score_all


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _pct_pos(x: float) -> str:
    return f"{x * 100:.1f}%"


def header(title: str, char: str = "=") -> None:
    print()
    print(char * 72)
    print(title)
    print(char * 72)


def show_universe(universe: list[ScoredCandidate], n: int) -> None:
    header(f"Top {n} candidates (composite score)")
    print(f"{'#':>2}  {'score':>5}  {'sect':<11}  {'src':<8}  {'FS':>4} {'IS':>4} {'MS':>4}  name")
    print("-" * 78)
    for i, c in enumerate(universe[:n], 1):
        s = c.signals
        srcs = ",".join(c.sources)
        print(
            f"{i:>2}  {c.composite:>5.2f}  {s.sector:<11}  {srcs:<8}  "
            f"{s.fs:>4.1f} {s.is_:>4.1f} {s.ms:>4.1f}  {c.name[:36]}"
        )


def show_comparison(results: list[StrategyResult]) -> None:
    header("Strategy comparison (5,000+ Monte Carlo trials each)")
    cols = (
        f"  {'strategy':<20}  {'mean':>9}  {'median':>9}  "
        f"{'p5':>8}  {'p95':>10}  {'IRR':>7}  {'loss%':>6}  {'Sortino':>8}"
    )
    print(cols)
    print("  " + "-" * (len(cols) - 2))
    # Rank by Sortino (mean over downside dev) — robust for fat-tail comparison.
    ordered = sorted(results, key=lambda r: r.sortino, reverse=True)
    for r in ordered:
        sortino_str = "inf" if r.sortino == float("inf") else f"{r.sortino:.2f}"
        marker = " *" if r.name == ordered[0].name else "  "
        print(
            f"{marker}{r.name:<20}  {_money(r.mean):>9}  {_money(r.median):>9}  "
            f"{_money(r.p5):>8}  {_money(r.p95):>10}  "
            f"{_pct(r.irr_median):>7}  {_pct_pos(r.loss_prob):>6}  {sortino_str:>8}"
        )
    print("\n  * = best by Sortino (mean excess return / downside deviation)")


def show_concentration(results: list[StrategyResult]) -> None:
    header("Power-law capture & concentration")
    print(f"  {'strategy':<20}  {'top-1 share':>12}  {'top-3 share':>12}  "
          f"{'avg drawdown':>13}")
    print("  " + "-" * 64)
    for r in results:
        print(
            f"  {r.name:<20}  {_pct_pos(r.avg_top1):>12}  "
            f"{_pct_pos(r.avg_top3):>12}  {_pct_pos(r.avg_drawdown):>13}"
        )


def show_verdict(results: list[StrategyResult]) -> None:
    by_name = {r.name: r for r in results}
    tkp = by_name["TKP"]
    baselines = [by_name[k] for k in by_name if k != "TKP"]
    best_sortino_baseline = max(baselines, key=lambda r: r.sortino)
    best_median_baseline = max(baselines, key=lambda r: r.median)

    header("Verdict")
    print(f"  TKP:                  median {_money(tkp.median)} | "
          f"Sortino {tkp.sortino:.2f} | loss {_pct_pos(tkp.loss_prob)}")
    print(f"  Best-Sortino baseline:{best_sortino_baseline.name:>14s}  "
          f"median {_money(best_sortino_baseline.median)} | "
          f"Sortino {best_sortino_baseline.sortino:.2f}")
    print(f"  Best-median baseline: {best_median_baseline.name:>14s}  "
          f"median {_money(best_median_baseline.median)} | "
          f"Sortino {best_median_baseline.sortino:.2f}")
    print()

    sortino_wins = tkp.sortino >= best_sortino_baseline.sortino
    median_wins = tkp.median >= best_median_baseline.median * 0.97
    loss_advantage = tkp.loss_prob < best_sortino_baseline.loss_prob - 0.02

    if sortino_wins and median_wins:
        print("  → TKP wins on both risk-adjusted and median return.")
        print("    The added complexity (pacing, Kelly sizing, follow-ons)")
        print("    is paying for itself.")
    elif sortino_wins and loss_advantage:
        print("  → TKP gives up some median to drastically reduce loss risk.")
        print(f"    {_pct_pos(tkp.loss_prob)} loss vs "
              f"{_pct_pos(best_sortino_baseline.loss_prob)} for the best baseline.")
        print("    Worth it for capital you can't afford to lose; otherwise")
        print("    a simpler strategy would do.")
    elif median_wins:
        print("  → TKP wins on median but Sortino is similar to baselines.")
        print("    Modest improvement; the discipline mostly helps in tail trials.")
    else:
        print("  → A simpler baseline matches or beats TKP on this universe.")
        print("    Honest read: on small/biased universes the complexity")
        print("    of TKP doesn't pay. It needs a deeper candidate pool to")
        print("    extract value from selection uncertainty and pacing.")


def show_example(samples: dict, strat: str = "TKP") -> None:
    if strat not in samples or not samples[strat]:
        return
    tel = samples[strat][0]
    header(f"Example {strat} 5-year trial")
    print(f"  {'name':<32}  {'mult':>7}  {'exit':>5}  {'cost':>9}  {'final':>10}")
    print("  " + "-" * 70)
    for o in sorted(tel.outcomes, key=lambda o: o.realized_value, reverse=True):
        exit_str = f"{o.exit_month}m" if o.exit_month <= HORIZON_MONTHS else f">{HORIZON_MONTHS}m"
        print(
            f"  {o.name[:32]:<32}  {o.terminal_multiple:>6.2f}x  "
            f"{exit_str:>5}  {_money(o.invested):>9}  {_money(o.realized_value):>10}"
        )
    total_invested = sum(o.invested for o in tel.outcomes)
    total_final = sum(o.realized_value for o in tel.outcomes)
    cash = tel.ending_value - total_final
    if cash > 0.5:
        print(f"  {'cash + reserve':<32}  {'-':>7}  {'-':>5}  "
              f"{'-':>9}  {_money(cash):>10}")
    print(f"\n  Trial ending value: {_money(tel.ending_value)} "
          f"({_pct(tel.ending_value / STARTING_CAPITAL - 1)})")
    print(f"  Followed-on positions: {tel.n_followed_on} | "
          f"killed: {tel.n_killed} | sector concentration max: "
          f"{_pct_pos(tel.sector_concentration_max)}")


def _synthetic_universe() -> list[ScoredCandidate]:
    """Plausible universe for offline runs (real signal-shaped distributions)."""
    from seed_sources import Candidate as C
    raw: list[Candidate] = []
    rows = [
        # name, hn_pts, hn_comments, gh_spd, gh_stars, ph_pos
        ("CipherWeave",          480, 220,  35, 2400,  3),
        ("Lumen Robotics",       320, 140,  -1,    0,  6),
        ("Sundial AI",           260, 130,  20, 1800,  4),
        ("Rivulet DB",            -1,  -1,  18, 1500, -1),
        ("Quorra Health",        180,  60,  -1,    0, 12),
        ("PaperKite",             -1,  -1,  -1,    0,  2),
        ("Kestrel Compute",      210,  95,  12, 1100, -1),
        ("Marrow Edge",           -1,  -1,  10,  800, -1),
        ("OpenLedger",           150,  70,  -1,    0, -1),
        ("BasilOS",              140,  50,   8,  500, -1),
        ("Nimbus Forms",          -1,  -1,  -1,    0,  9),
        ("Tessera Labs",         100,  30,  -1,    0, -1),
        ("Helix Trace",           -1,  -1,   6,  300, -1),
        ("Atlas Pages",           -1,  -1,  -1,    0, 18),
        ("Forge Studio",          80,  25,   5,  250, -1),
        ("Glia Notes",            70,  30,  -1,    0, 22),
        ("Quietnet",              -1,  -1,   4,  200, -1),
        ("Driftwood AI",          60,  35,  -1,    0, -1),
        ("Beacon Mesh Security",  -1,  -1,   3,  150, -1),
        ("Slate Capital",         -1,  -1,  -1,    0, 28),
        ("Plinth Bio Health",     50,  20,   2,  100, -1),
        ("Marlin LLM Agent",      90,  40,   7,  450, 14),
        ("Foxglove DevTools",     -1,  -1,   9,  600, -1),
        ("Ember Crypto Pay",      40,  15,  -1,    0, -1),
        ("Reed Editor App",       -1,  -1,  -1,    0,  8),
    ]
    for name, hn_pts, hn_c, spd, stars, ppos in rows:
        if hn_pts > 0:
            raw.append(C(name=name, source="hn",
                         raw_signal=hn_pts,
                         blurb=name,
                         extras={"points": hn_pts, "comments": hn_c}))
        if spd > 0:
            raw.append(C(name=name, source="gh",
                         raw_signal=spd,
                         blurb=name,
                         extras={"stars": stars, "stars_per_day": spd}))
        if ppos > 0:
            raw.append(C(name=name, source="ph",
                         raw_signal=40 - ppos,
                         blurb=name,
                         extras={"feed_position": ppos}))
    return score_all(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed allocator: TKP vs naive baselines"
    )
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--offline", action="store_true",
                        help="Use synthetic universe (no network)")
    args = parser.parse_args(argv)

    if args.offline:
        print("Running offline with synthetic universe.")
        universe = _synthetic_universe()
    else:
        print("Fetching candidates from Hacker News, GitHub, and Product Hunt...")
        try:
            raw = fetch_all(verbose=True)
        except Exception as e:
            print(f"Network fetch failed ({e}); using synthetic universe.")
            universe = _synthetic_universe()
        else:
            if not raw:
                print("No live candidates; using synthetic universe.")
                universe = _synthetic_universe()
            else:
                universe = score_all(raw)

    if not universe:
        print("Empty universe — nothing to simulate.", file=sys.stderr)
        return 1

    show_universe(universe, n=min(args.top, len(universe)))

    print(f"\nRunning {args.trials:,} trials × {len(universe)} candidates "
          f"× 4 strategies...")
    results, samples = evaluate_all(universe, trials=args.trials, seed=args.seed)
    show_comparison(results)
    show_concentration(results)
    show_verdict(results)
    show_example(samples, "TKP")
    return 0


if __name__ == "__main__":
    sys.exit(main())
