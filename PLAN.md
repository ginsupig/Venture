# VC Seed Returns Simulation — Plan

Real-world simulation of seed-stage VC returns over a 5-year horizon, starting
from a $10,000 portfolio.

## Goals

1. Discover real seed-stage candidates from three independent public sources.
2. Score and select candidates using signals from all three sources.
3. Simulate 5-year returns under empirically-grounded outcome distributions.
4. Optimize position sizing and portfolio allocation to maximize risk-adjusted
   return on $10,000 starting capital.

## Three Candidate Sources

All public, free, no auth required.

| Source           | Signal                            | API                                 |
|------------------|-----------------------------------|-------------------------------------|
| Hacker News      | Launch traction, community pull   | Algolia HN Search API               |
| GitHub trending  | Technical momentum, dev adoption  | GitHub Search API (created:>recent) |
| Product Hunt     | Consumer/product launch traction  | Public RSS feed                     |

Each source produces a `Candidate` with a normalized signal score in `[0, 1]`.

## Selection

For each candidate we compute:

- `s_hn`  — log-scaled HN points + comments
- `s_gh`  — log-scaled GitHub stars-per-day since creation
- `s_ph`  — Product Hunt rank/upvote position

A composite score weights signal agreement (candidates appearing in >1 source
get a bonus) since multi-source presence empirically correlates with later
funding success.

Top-N candidates by composite score form the investable universe.

## Return Model

Seed-stage outcomes follow a power law. Empirical baseline (Correlation
Ventures, AngelList data, Crunchbase exits 2010–2020):

| Outcome bucket | Probability | Multiple range |
|----------------|-------------|----------------|
| Total loss     | 0.65        | 0x             |
| Sub-1x         | 0.10        | 0.1–1x         |
| 1–3x           | 0.15        | 1–3x           |
| 3–10x          | 0.07        | 3–10x          |
| 10–50x         | 0.025       | 10–50x         |
| 50x+           | 0.005       | 50–100x        |

Conviction modifier: a candidate's composite score skews its outcome bucket
probabilities toward the upper tail (better picks → fatter right tail), but
even top picks retain meaningful loss probability — this is realistic.

Exit timing: uniformly distributed over years 2–7 with truncation at year 5
for the simulation horizon. Unexited positions are marked-to-market at the
expected residual value.

## Optimization

Sweep portfolio configurations across:

- **Number of positions:** 5, 10, 15, 20
- **Sizing rule:** equal-weight | conviction-weighted | top-heavy (Kelly-cap)
- **Reserve:** 0% | 20% follow-on reserve

Run N=10,000 Monte Carlo trials per configuration. Rank by:

- Mean ending value
- Median ending value (more robust under power-law)
- 5-year IRR
- Loss probability (`P(end < $10k)`)
- A composite score: `median + 0.3 * mean - 0.5 * downside_deviation`

## Files

- `seed_sources.py` — three source connectors → unified `Candidate` list
- `scoring.py` — signal normalization, composite score, selection
- `returns.py` — outcome distributions, exit timing, portfolio P&L
- `optimize.py` — config sweep, Monte Carlo, ranking
- `main.py` — end-to-end runner (fetch → select → simulate → optimize → print)
