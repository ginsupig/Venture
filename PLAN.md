# Seed Allocator — Design

Allocate $10,000 across early-stage candidates, simulate 5-year outcomes, and
beat naive baselines under a power-law payoff distribution.

## Framing

Seed allocation is a multi-armed bandit with four hard features:

1. **Power-law payoffs.** Most arms return zero. ~3% return >50x. Mean is
   driven by the tail — point estimates are useless without uncertainty.
2. **Costly pulls.** Each pick consumes finite capital. We can't sample
   everything cheaply.
3. **Noisy ex-ante signals.** Public sources tell us something but not
   enough. Posteriors are wide.
4. **Follow-on optionality.** Once we own a position, monthly observations
   update its posterior — and we can pull again on confirmed winners.

These features dictate the design.

## Components

### Selection — Thompson sampling on signal posteriors
Rather than ranking by point-estimate composite score (which ignores
uncertainty and systematically underweights candidates with high upside but
sparse signals), we model each candidate's "expected log return" as a
Normal posterior. Mean is derived from the three-source signal stack;
variance shrinks with source coverage. Thompson sampling — drawing from the
posterior and ranking by the draw — naturally surfaces high-variance
candidates often enough to capture the right tail. This is the Babe Ruth
effect made operational.

### Sizing — fractional Kelly with hard caps
Full Kelly under power-law payoffs is unstable: a single bad estimate
bankrupts the portfolio. Fractional Kelly (0.25×, the practitioner default)
plus a 20% hard per-position cap is empirically robust and matches what
disciplined seed managers actually do. We compute Kelly fraction per
candidate from the conviction-adjusted outcome distribution.

### Pacing — vintage diversification
Deploy capital across time, not all at once. Empirical fund-level data
(Ang & Sorensen, Cambridge Associates) shows vintage diversification
materially reduces variance without lowering expected return. We deploy
30% in months 0–6, 30% in months 6–18, hold 40% as follow-on reserve.

### Follow-on — Bayesian + multi-period confirmation
Each month, observed signals update each position's posterior. We trigger
follow-on capital only when:
- posterior mean has increased ≥1.0 std dev for ≥3 consecutive months, AND
- mark-to-market has hit 2×, AND
- position is not at concentration cap.

Multi-period confirmation prevents trigger-on-noise. Top funds reserve
~50% for follow-ons; we go 40% to keep some recycling room.

### Risk governance
- Per-position cap: 20% of cost basis
- Sector concentration alert at 40% (warning, not auto-action)
- Drawdown pause at -30%: no new deployments, support top 3 only
- No bypass mode — disciplined caps win on long horizons

### Outcome model
Power-law buckets calibrated to public seed data:

| Outcome | Probability | Multiple |
|---|---|---|
| Total loss | 0.65 | 0× |
| Sub-1× | 0.10 | 0.1–1× |
| 1–3× | 0.15 | 1–3× |
| 3–10× | 0.07 | 3–10× |
| 10–50× | 0.025 | 10–50× |
| 50×+ | 0.005 | 50–300× |

Conviction modifier: a candidate's composite score skews probabilities
toward the upper tail without eliminating loss risk — this matches actual
top-quartile vs median manager dispersion data.

### Trajectory model
Hidden terminal multiple sampled at investment. Monthly mark-to-market
follows a shape determined by terminal:
- Losers (M<1): exponential decay
- Modest (1≤M<5): linear ramp
- Winners (M≥5): late-curving sigmoid (slow then fast)

Observable monthly score = noisy estimate of terminal quality. EMA
smoothing (α=0.3) plus 3-month confirmation gates triggers.

## Evaluation

Three naive baselines run on the same candidate universe and outcome
realizations:

1. **B1 — equal-weight single-shot:** $10k / N picks, no follow-ons, no pacing.
2. **B2 — conviction-weighted single-shot:** weights ∝ composite score.
3. **B3 — V30-style aggressive:** breakout-mode allocations bypassing caps.

The proposed allocator (call it **TKP** — Thompson + Kelly + Pacing) must
beat all three on:
- Median ending value (robust under power law)
- Mean ending value
- Modified Sortino (mean / downside-deviation)
- Loss probability

10,000 Monte Carlo trials. If TKP fails, output says so plainly.

## Files

- `seed_sources.py` — three public source connectors (HN, GitHub, PH)
- `signals.py` — FS/IS/MS derivation, posterior construction
- `bandit.py` — Thompson sampling selection
- `kelly.py` — fractional Kelly sizing
- `returns.py` — outcome distribution + monthly trajectory
- `engine.py` — monthly time-stepped portfolio engine (TKP + baselines)
- `optimize.py` — sweep, baseline comparison, dashboard metrics
- `main.py` — orchestrator
