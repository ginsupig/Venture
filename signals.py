"""Derive observable signals (FS, IS, MS) and Bayesian posteriors from
three-source candidates.

We deliberately use only signals we can actually observe from public data.
Anything we can't observe is treated as a wide prior, not a point estimate
fabricated to look precise.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from seed_sources import Candidate, merge_by_name


# Sector classification (keyword-based, conservative).
SECTOR_KEYWORDS: dict[str, list[str]] = {
    "ai":         ["ai", "llm", "gpt", "agent", "ml", "model", "neural", "rag"],
    "dev_infra":  ["cli", "framework", "library", "compiler", "build", "devops",
                   "kubernetes", "docker", "api", "sdk", "lint"],
    "data":       ["database", "sql", "etl", "warehouse", "analytics", "stream"],
    "security":   ["security", "auth", "vuln", "cve", "encryption", "zero-trust"],
    "consumer":   ["app", "social", "mobile", "video", "audio", "music", "game"],
    "biotech":    ["bio", "health", "medical", "gene", "clinical", "drug"],
    "fintech":    ["finance", "payment", "trading", "crypto", "ledger", "bank"],
    "productivity": ["notes", "todo", "calendar", "writer", "editor", "doc"],
}


def classify_sector(text: str) -> str:
    t = text.lower()
    best = ("other", 0)
    for sector, kws in SECTOR_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in t)
        if hits > best[1]:
            best = (sector, hits)
    return best[0]


@dataclass
class Signals:
    """Observable per-candidate signals on a 0-10 scale.

    `coverage` reflects how many of the three sources weighed in — drives
    posterior variance. Sparse coverage → wider posterior.
    """
    fs: float                  # founder-execution proxy
    is_: float                 # innovation/technical adoption
    ms: float                  # market pull
    coverage: float            # in [0, 1]
    sector: str
    sources: list[str] = field(default_factory=list)


def _safe_log_norm(value: float, scale: float) -> float:
    """Map a non-negative value to roughly 0-10 via log compression."""
    if value <= 0:
        return 0.0
    v = math.log1p(value) / math.log1p(scale)
    return max(0.0, min(10.0, v * 10.0))


def _derive_from_members(members: list[Candidate]) -> Signals:
    """Compute FS/IS/MS from the source-specific extras.

    Mappings — only what we can defend from public data:
      FS  ← HN engagement quality (comments-per-point ratio + Show HN presence)
      IS  ← GitHub stars/day (technical adoption velocity)
      MS  ← max(HN points, PH feed position) (market pull)
    """
    fs = is_ = ms = 0.0
    sources: set[str] = set()
    text_blobs: list[str] = []

    for m in members:
        sources.add(m.source)
        text_blobs.append(f"{m.name} {m.blurb}")
        ex = m.extras or {}

        if m.source == "hn":
            points = ex.get("points", 0)
            comments = ex.get("comments", 0)
            # FS proxy: high comments-to-points ratio = founder narrative
            # quality + community engagement (people are talking back).
            ratio = comments / max(1, points)
            fs = max(fs, _safe_log_norm(points * (0.5 + ratio), scale=400))
            # MS proxy: raw HN points (community pull / market validation).
            ms = max(ms, _safe_log_norm(points, scale=600))

        elif m.source == "gh":
            spd = ex.get("stars_per_day", 0.0)
            stars = ex.get("stars", 0)
            # IS proxy: stars/day (adoption velocity).
            is_ = max(is_, _safe_log_norm(spd * 5, scale=200))
            # FS gets a small bump from sustained build activity (proxy: stars).
            fs = max(fs, 0.6 * _safe_log_norm(stars, scale=2000))

        elif m.source == "ph":
            pos = ex.get("feed_position", 99)
            # MS proxy: earlier in the daily PH feed = stronger consumer launch.
            ms = max(ms, _safe_log_norm(max(0, 40 - pos), scale=40))

    coverage = len(sources) / 3.0
    sector = classify_sector(" ".join(text_blobs))
    return Signals(
        fs=fs, is_=is_, ms=ms,
        coverage=coverage, sector=sector,
        sources=sorted(sources),
    )


def composite(signals: Signals) -> float:
    """Adaptive composite score in [0, 10].

    Default weights 0.4 FS, 0.3 IS, 0.3 MS. Override when one signal is
    dominant — concentrated strength is more predictive than balanced
    mediocrity at the seed stage.
    """
    fs, is_, ms = signals.fs, signals.is_, signals.ms
    if fs >= 8.0:
        score = 0.6 * fs + 0.2 * is_ + 0.2 * ms
    elif is_ >= 8.0:
        score = 0.2 * fs + 0.6 * is_ + 0.2 * ms
    elif ms >= 8.0:
        score = 0.2 * fs + 0.2 * is_ + 0.6 * ms
    else:
        score = 0.4 * fs + 0.3 * is_ + 0.3 * ms

    # Asymmetry bump: any single 9+ signal is rare and right-tail predictive.
    if max(fs, is_, ms) >= 9.0:
        score += 0.5
    return max(0.0, min(10.0, score))


@dataclass
class Posterior:
    """Normal posterior on log-return for a candidate.

    `mu` is the prior mean (from composite signals), `sigma` is its standard
    deviation (shrinks with source coverage).
    """
    mu: float
    sigma: float


def build_posterior(signals: Signals) -> Posterior:
    """Map signals to a Normal posterior on log-return.

    composite score → expected log-return mean (anchored to power-law model)
    coverage         → posterior tightness (more sources = less uncertainty)
    """
    c = composite(signals)
    # Calibrate so composite=5 → ~0 expected log-return (zero alpha),
    # composite=10 → ~+2 (≈ 7× expected, matching upper-bucket geometric mean).
    mu = 0.4 * (c - 5.0)
    # Sigma: floor 1.2, shrink up to 0.5 with full source coverage.
    sigma = 1.2 - 0.7 * signals.coverage
    sigma = max(0.5, sigma)
    return Posterior(mu=mu, sigma=sigma)


@dataclass
class ScoredCandidate:
    name: str
    composite: float
    signals: Signals
    posterior: Posterior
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

    @property
    def sources(self) -> list[str]:
        return self.signals.sources

    @property
    def sector(self) -> str:
        return self.signals.sector


def score_all(candidates: list[Candidate]) -> list[ScoredCandidate]:
    groups = merge_by_name(candidates)
    out: list[ScoredCandidate] = []
    for _, members in groups.items():
        signals = _derive_from_members(members)
        post = build_posterior(signals)
        canonical = max(members, key=lambda m: len(m.name)).name
        out.append(ScoredCandidate(
            name=canonical,
            composite=composite(signals),
            signals=signals,
            posterior=post,
            members=members,
        ))
    out.sort(key=lambda s: s.composite, reverse=True)
    return out
