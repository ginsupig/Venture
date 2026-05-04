"""Score candidates across the three sources and select an investable universe."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from seed_sources import Candidate, merge_by_name


@dataclass
class ScoredCandidate:
    name: str
    composite: float          # in [0, 1]
    sources: list[str]
    per_source: dict[str, float]
    members: list[Candidate]

    @property
    def primary_url(self) -> str:
        return self.members[0].url if self.members else ""

    @property
    def blurb(self) -> str:
        for m in self.members:
            if m.blurb:
                return m.blurb
        return ""


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def score(candidates: list[Candidate]) -> list[ScoredCandidate]:
    """Normalize per-source signals to [0,1], merge duplicates, compute composite."""
    by_source: dict[str, list[Candidate]] = {}
    for c in candidates:
        by_source.setdefault(c.source, []).append(c)

    normalized: dict[int, float] = {}
    for src, group in by_source.items():
        norm = _minmax([c.raw_signal for c in group])
        for c, n in zip(group, norm):
            normalized[id(c)] = n

    groups = merge_by_name(candidates)
    out: list[ScoredCandidate] = []
    for key, members in groups.items():
        per_source: dict[str, float] = {}
        for m in members:
            n = normalized.get(id(m), 0.0)
            # If a candidate appears twice in one source, keep the strongest.
            per_source[m.source] = max(per_source.get(m.source, 0.0), n)

        avg = mean(per_source.values())
        # Multi-source agreement bonus: presence in >1 source is rare and strongly
        # predictive — boost composite by source coverage.
        coverage = len(per_source) / 3.0
        composite = min(1.0, 0.7 * avg + 0.3 * coverage)

        # Use the longest / cleanest member name as canonical.
        canonical = max(members, key=lambda m: len(m.name)).name
        out.append(
            ScoredCandidate(
                name=canonical,
                composite=composite,
                sources=sorted(per_source.keys()),
                per_source=per_source,
                members=members,
            )
        )

    out.sort(key=lambda s: s.composite, reverse=True)
    return out


def select(scored: list[ScoredCandidate], n: int) -> list[ScoredCandidate]:
    return scored[:n]
