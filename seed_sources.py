"""Three public sources for seed-stage candidates.

All sources are free and require no auth. Each connector returns a list of
Candidate dataclasses with a raw signal value and the source name.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Iterable
from xml.etree import ElementTree as ET


HTTP_TIMEOUT = 15
USER_AGENT = "vc-sim/1.0 (+https://example.com)"


@dataclass
class Candidate:
    name: str
    source: str
    raw_signal: float
    url: str = ""
    blurb: str = ""
    extras: dict = field(default_factory=dict)


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.read()


# --- Hacker News --------------------------------------------------------------

HN_API = "https://hn.algolia.com/api/v1/search_by_date"


def fetch_hn(days: int = 30, limit: int = 60) -> list[Candidate]:
    """Recent Show HN / Launch HN posts ranked by engagement."""
    since = int(time.time()) - days * 86400
    params = {
        "tags": "(show_hn,story)",
        "numericFilters": f"created_at_i>{since},points>5",
        "hitsPerPage": str(limit),
    }
    url = f"{HN_API}?{urllib.parse.urlencode(params)}"
    data = json.loads(_http_get(url))
    out: list[Candidate] = []
    for hit in data.get("hits", []):
        title = hit.get("title") or ""
        if not title:
            continue
        # Strip "Show HN: " / "Launch HN: " prefix; first clause is the name.
        name = re.sub(r"^(Show|Launch) HN:\s*", "", title, flags=re.I)
        name = re.split(r"\s[–—-]\s", name, maxsplit=1)[0].strip()
        if not name:
            continue
        points = hit.get("points") or 0
        comments = hit.get("num_comments") or 0
        signal = math.log1p(points + 0.5 * comments)
        out.append(
            Candidate(
                name=name,
                source="hn",
                raw_signal=signal,
                url=hit.get("url") or f"https://news.ycombinator.com/item?id={hit['objectID']}",
                blurb=title,
                extras={"points": points, "comments": comments},
            )
        )
    return out


# --- GitHub trending ----------------------------------------------------------

GH_API = "https://api.github.com/search/repositories"


def fetch_github(days: int = 30, limit: int = 50) -> list[Candidate]:
    """Recently-created repos with the highest stars/day."""
    cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - days * 86400))
    params = {
        "q": f"created:>{cutoff} stars:>50",
        "sort": "stars",
        "order": "desc",
        "per_page": str(min(limit, 100)),
    }
    url = f"{GH_API}?{urllib.parse.urlencode(params)}"
    try:
        data = json.loads(_http_get(url))
    except Exception:
        return []
    out: list[Candidate] = []
    now = time.time()
    for item in data.get("items", []):
        created = item.get("created_at", "")
        try:
            t = time.mktime(time.strptime(created, "%Y-%m-%dT%H:%M:%SZ"))
        except Exception:
            continue
        age_days = max(1.0, (now - t) / 86400)
        stars = item.get("stargazers_count", 0)
        spd = stars / age_days
        signal = math.log1p(spd * 10)  # scale: stars/day matters more than absolute
        name = item.get("name", "").replace("-", " ").replace("_", " ").title()
        if not name:
            continue
        out.append(
            Candidate(
                name=name,
                source="gh",
                raw_signal=signal,
                url=item.get("html_url", ""),
                blurb=(item.get("description") or "")[:140],
                extras={"stars": stars, "stars_per_day": round(spd, 2)},
            )
        )
    return out


# --- Product Hunt -------------------------------------------------------------

PH_FEED = "https://www.producthunt.com/feed?category=undefined"


def fetch_producthunt(limit: int = 40) -> list[Candidate]:
    """Latest product launches from the public RSS feed."""
    try:
        body = _http_get(PH_FEED)
    except Exception:
        return []
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return []
    items = root.findall(".//item")
    out: list[Candidate] = []
    for idx, item in enumerate(items[:limit]):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        # Title format: "Product Name — tagline"
        name = re.split(r"\s[–—-]\s", title, maxsplit=1)[0].strip()
        link = (item.findtext("link") or "").strip()
        desc = (item.findtext("description") or "").strip()
        # Position-based signal: earlier in the feed = higher rank that day.
        signal = math.log1p(limit - idx)
        out.append(
            Candidate(
                name=name,
                source="ph",
                raw_signal=signal,
                url=link,
                blurb=re.sub(r"<[^>]+>", "", desc)[:140],
                extras={"feed_position": idx + 1},
            )
        )
    return out


# --- Aggregation --------------------------------------------------------------

def fetch_all(verbose: bool = False) -> list[Candidate]:
    fetchers = [("hn", fetch_hn), ("gh", fetch_github), ("ph", fetch_producthunt)]
    out: list[Candidate] = []
    for name, fn in fetchers:
        try:
            got = fn()
            if verbose:
                print(f"  {name}: {len(got)} candidates")
            out.extend(got)
        except Exception as e:
            if verbose:
                print(f"  {name}: failed ({e})")
    return out


def normalize_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "", name.lower())
    return s


def merge_by_name(cands: Iterable[Candidate]) -> dict[str, list[Candidate]]:
    """Group candidates that look like the same project across sources."""
    groups: dict[str, list[Candidate]] = {}
    for c in cands:
        key = normalize_name(c.name)
        if not key or len(key) < 3:
            continue
        groups.setdefault(key, []).append(c)
    return groups
