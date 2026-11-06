"""Google Fact Check Tools retrieval for the claim verifier.

A prompt-only verifier can say a transcript sounds misleading; a ClaimReview lookup
can say which publisher rated that exact claim False, when, and where. That is the
evidence a credibility report needs for recycled or misattributed footage.

The lookup is optional: without ``FACT_CHECK_API_KEY`` the verifier keeps its
prompt-only behaviour, and a failed call is logged and skipped rather than failing a
scan, because a fact check is supporting evidence rather than measured media.

The API (``claims:search``, v1alpha1) returns ClaimReview records. The schema is
unstable, so parsing tolerates missing fields instead of raising on them.
"""

from dataclasses import dataclass
from typing import Any

import requests

from credo.errors import PipelineToolError

STAGE = "level_2_detectors"
FACT_CHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_QUERY_CHARS = 500
MAX_PAGE_SIZE = 100


@dataclass(frozen=True)
class FactCheckMatch:
    """One ClaimReview record about one claim."""

    claim_text: str
    claimant: str
    publisher: str
    rating: str
    url: str
    title: str
    review_date: str

    def describe(self, claim_limit: int = 160, title_limit: int = 120) -> str:
        """Renders the match as one evidence line for the scorecard."""
        parts = [f'Fact check: "{_shorten(self.claim_text, claim_limit)}"']
        if self.claimant:
            parts.append(f"claimant {_shorten(self.claimant, 80)}")
        if self.review_date:
            parts.append(f"reviewed {self.review_date}")
        parts.append(
            f"{_shorten(self.publisher, 80) if self.publisher else 'Unknown publisher'} "
            f"rated it {_shorten(self.rating, 60) if self.rating else 'without a textual rating'}"
        )
        if self.title:
            parts.append(f"article '{_shorten(self.title, title_limit)}'")
        if self.url:
            parts.append(self.url)
        return "; ".join(parts)


def _shorten(text: str, limit: int) -> str:
    cleaned = " ".join(str(text).split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def _error_detail(response: requests.Response) -> str:
    """Extracts the API's own error message instead of dumping the body."""
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "").strip()[:200] or "no response body"
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
    return str(payload)[:200]


def search_fact_checks(
    query: str,
    api_key: str,
    language: str = "en",
    page_size: int = 10,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[FactCheckMatch]:
    """Returns ClaimReview matches for ``query``.

    An empty query returns no matches without calling the API. A missing key or a
    failed request raises ``PipelineToolError``; the claim verifier catches it and
    records the reason in the reasoning trace.
    """
    cleaned = " ".join((query or "").split())
    if not cleaned:
        return []

    key = (api_key or "").strip()
    if not key:
        raise PipelineToolError(
            "Fact Check API",
            "FACT_CHECK_API_KEY is not configured, so ClaimReview retrieval is unavailable.",
            stage=STAGE,
        )

    params: dict[str, str | int] = {
        "query": cleaned[:MAX_QUERY_CHARS],
        "key": key,
        "languageCode": language,
        "pageSize": max(1, min(int(page_size), MAX_PAGE_SIZE)),
    }
    try:
        response = requests.get(FACT_CHECK_URL, params=params, timeout=timeout)
    except requests.RequestException as error:
        raise PipelineToolError(
            "Fact Check API",
            f"Could not reach the Fact Check Tools API: {error}",
            stage=STAGE,
        ) from error

    if response.status_code != 200:
        raise PipelineToolError(
            "Fact Check API",
            f"Fact Check Tools API returned HTTP {response.status_code}: "
            f"{_error_detail(response)}",
            stage=STAGE,
        )

    try:
        payload = response.json()
    except ValueError as error:
        raise PipelineToolError(
            "Fact Check API",
            "Fact Check Tools API returned a response that is not JSON.",
            stage=STAGE,
        ) from error

    return _matches_from_payload(payload)


def _matches_from_payload(payload: Any) -> list[FactCheckMatch]:
    """Flattens ``claims[].claimReview[]``, tolerating missing or odd fields."""
    claims = payload.get("claims") if isinstance(payload, dict) else None
    matches: list[FactCheckMatch] = []

    for claim in claims or []:
        if not isinstance(claim, dict):
            continue
        claim_text = str(claim.get("text") or "")
        claimant = str(claim.get("claimant") or "")
        for review in claim.get("claimReview") or []:
            if not isinstance(review, dict):
                continue
            publisher = review.get("publisher")
            matches.append(
                FactCheckMatch(
                    claim_text=claim_text,
                    claimant=claimant,
                    publisher=(
                        str(publisher.get("name") or "")
                        if isinstance(publisher, dict)
                        else ""
                    ),
                    rating=str(review.get("textualRating") or ""),
                    url=str(review.get("url") or ""),
                    title=str(review.get("title") or ""),
                    review_date=str(review.get("reviewDate") or ""),
                )
            )
    return matches
