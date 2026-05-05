"""Thompson sampling for selection under signal uncertainty.

Each candidate has a Normal posterior on log-return (built in signals.py).
Thompson sampling: draw from each posterior, rank by the draw, take top N.
Run many seeds to amortize — the *expected* selection over many seeds gives
each candidate a probability of being picked that matches its right-tail
plausibility, not just its mean.
"""

from __future__ import annotations

import random
from collections import Counter

from signals import ScoredCandidate


def thompson_select(
    candidates: list[ScoredCandidate],
    n: int,
    rng: random.Random,
) -> list[ScoredCandidate]:
    """One Thompson draw → rank by sample → top n."""
    n = min(n, len(candidates))
    samples = []
    for c in candidates:
        s = rng.gauss(c.posterior.mu, c.posterior.sigma)
        samples.append((s, c))
    samples.sort(key=lambda t: t[0], reverse=True)
    return [c for _, c in samples[:n]]


def selection_probabilities(
    candidates: list[ScoredCandidate],
    n: int,
    trials: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Estimate P(candidate selected) under repeated Thompson sampling.

    Used when we want a *stable* portfolio across the simulation rather than
    a single random draw. We then build the actual portfolio by picking the
    top-n candidates by selection probability — this is the limit of
    repeated Thompson sampling.
    """
    rng = random.Random(seed)
    counts: Counter = Counter()
    for _ in range(trials):
        picks = thompson_select(candidates, n, rng)
        for p in picks:
            counts[p.name] += 1
    return {name: counts[name] / trials for name in counts}


def thompson_top_n(
    candidates: list[ScoredCandidate],
    n: int,
    trials: int = 2000,
    seed: int = 0,
) -> list[ScoredCandidate]:
    """Stable top-n by Thompson selection probability.

    This is the right object to invest in: the candidates that *would be
    selected most often* across many independent draws from their
    posteriors, accounting for both signal strength and uncertainty.
    """
    probs = selection_probabilities(candidates, n, trials=trials, seed=seed)
    by_name = {c.name: c for c in candidates}
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    return [by_name[name] for name, _ in ranked[:n] if name in by_name]
