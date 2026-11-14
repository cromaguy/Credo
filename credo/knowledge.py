"""Attributed Wikipedia reference lookup.

Google Fact Check returns existing ClaimReview records, not general knowledge.
For an episode like BoBoiBoy it has nothing to say, so the claim model was left
to guess the series. This module resolves the title/channel against Wikipedia and
returns short, attributed snippets for the prompt and evidence trail.

Wikipedia is a tertiary source: its text is attached with the article URL and a
note that it is reference context, never presented as a primary fact-check. The
lookup is best-effort — offline machines, rate limits and ambiguous titles all
degrade to no snippets instead of failing a scan.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"
USER_AGENT = "Credo/0.3.1 (local video forensics; attributed reference lookup)"
MAX_ARTICLES = 2
MAX_EXTRACT_CHARS = 600

_CACHE: dict[tuple[str, str], list[str]] = {}

_EPISODE_MARKERS = re.compile(
    r"\s*(?:[-–—|:]\s*)?(?:season|episode|ep\.?|s\d{1,2}\s*e\d{1,3}|"
    r"full episode|official|hd|4k|part\s*\d+)\b.*$",
    re.IGNORECASE,
)

_LANGUAGE_MARKERS = re.compile(
    r"\b(?:hindi|english|tamil|telugu|malayalam|kannada|bengali|marathi|gujarati|"
    r"punjabi|urdu|dubbed|dub|subbed|subtitles?|full|hd|4k|1080p|720p)\b",
    re.IGNORECASE,
)


def _clean_query(text: str) -> str:
    cleaned = _EPISODE_MARKERS.sub("", (text or "").strip())
    cleaned = re.sub(r"[\[\](){}|]+", " ", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned[:120]


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}


def _search_titles(query: str, timeout: float) -> list[str]:
    try:
        resp = requests.get(
            WIKIPEDIA_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 3,
                "format": "json",
                "utf8": 1,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as error:  # offline, DNS, rate limit, malformed JSON
        logger.debug("Wikipedia search skipped for %r: %s", query, error)
        return []
    results = payload.get("query", {}).get("search", []) or []
    return [str(item.get("title") or "") for item in results if item.get("title")]


def _summary(title: str, timeout: float) -> tuple[str, str] | None:
    try:
        resp = requests.get(
            WIKIPEDIA_SUMMARY + quote(title.replace(" ", "_"), safe=""),
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
    except Exception as error:
        logger.debug("Wikipedia summary skipped for %r: %s", title, error)
        return None
    extract = " ".join(str(payload.get("extract") or "").split())
    if len(extract) < 40:
        return None
    url = str(payload.get("content_urls", {}).get("desktop", {}).get("page") or "")
    if not url:
        url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
    if len(extract) > MAX_EXTRACT_CHARS:
        extract = extract[:MAX_EXTRACT_CHARS].rsplit(" ", 1)[0] + "…"
    return extract, url


def lookup_wikipedia(title: str | None, uploader: str | None, timeout: float = 4.0) -> list[str]:
    """Returns attributed snippets for the video title and channel, or []."""
    queries: list[str] = []
    for raw in (title, uploader):
        cleaned = _clean_query(raw or "")
        if len(cleaned) < 3 or cleaned.lower() in {"raw video", "video", "untitled"}:
            continue
        candidates = [cleaned]
        reduced = " ".join(_LANGUAGE_MARKERS.sub(" ", cleaned).split())
        if reduced != cleaned and len(reduced) >= 3:
            candidates.append(reduced)
        for candidate in candidates:
            if candidate not in queries:
                queries.append(candidate)

    if not queries:
        return []

    cache_key = (queries[0], queries[1] if len(queries) > 1 else "")
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    snippets: list[str] = []
    seen_pages: set[str] = set()
    for query in queries:
        query_tokens = _tokens(query)
        for page_title in _search_titles(query, timeout):
            if len(snippets) >= MAX_ARTICLES:
                break
            if page_title in seen_pages:
                continue
            page_tokens = _tokens(page_title)
            if query_tokens and not (query_tokens & page_tokens):
                continue
            summary = _summary(page_title, timeout)
            if not summary:
                continue
            extract, url = summary
            seen_pages.add(page_title)
            snippets.append(
                f"Wikipedia reference — {page_title}: {extract} ({url}). "
                "Tertiary source; verify against primary reporting."
            )
            if len(snippets) >= MAX_ARTICLES:
                break

    _CACHE[cache_key] = list(snippets)
    return snippets


def clear_cache() -> None:
    """Test helper: drop cached lookups."""
    _CACHE.clear()
