"""Optional YouTube Data API v3 enrichment for ingestion provenance.

yt-dlp reports what the page exposes; the Data API returns the upload's authoritative
published timestamp, view/like/comment counts, category and channel identity. The
call is optional: without ``YOUTUBE_API_KEY`` no request is made, and a failure is
recorded in the lake metadata instead of stopping the scan, because these fields are
provenance rather than measured media.

The Data API exposes no public "verified channel" flag, so none is claimed here —
only channel identity and the numbers YouTube publishes.
"""

import logging
import re
from typing import Any

import requests

from credo.errors import PipelineToolError

logger = logging.getLogger(__name__)

STAGE = "level_0_ingestion"
YOUTUBE_API_URL = "https://www.googleapis.com/youtube/v3/videos"
DEFAULT_TIMEOUT_SECONDS = 10.0

_VIDEO_ID = r"([A-Za-z0-9_-]{11})"
_URL_PATTERN = re.compile(
    rf"(?:[?&]v=|/shorts/|/embed/|/v/|youtu\.be/){_VIDEO_ID}(?:[?&#/]|$)"
)
_BARE_ID = re.compile(rf"^{_VIDEO_ID}$")
_YOUTUBE_HOSTS = ("youtube.com", "youtu.be")


def extract_video_id(url_or_path: str) -> str | None:
    """Returns the 11-character video id from a YouTube URL, else None."""
    text = (url_or_path or "").strip()
    if not text:
        return None
    bare = _BARE_ID.match(text)
    if bare:
        return bare.group(1)

    lowered = text.lower()
    if not any(host in lowered for host in _YOUTUBE_HOSTS):
        return None
    match = _URL_PATTERN.search(text)
    return match.group(1) if match else None


def _as_int(value: Any) -> int | None:
    """Coerces API counters, which arrive as strings, without inventing zeros."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _error_detail(response: requests.Response) -> str:
    """Extracts the API's human-readable error instead of dumping the body."""
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "").strip()[:200] or "no response body"
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
    return str(payload)[:200]


def _normalise(item: dict[str, Any]) -> dict[str, Any]:
    """Flattens one ``videos`` resource into the fields Credo records."""
    snippet = item.get("snippet") or {}
    statistics = item.get("statistics") or {}
    details = item.get("contentDetails") or {}
    return {
        "video_id": item.get("id"),
        "title": snippet.get("title"),
        "channel_id": snippet.get("channelId"),
        "channel_title": snippet.get("channelTitle"),
        "published_at": snippet.get("publishedAt"),
        "category_id": snippet.get("categoryId"),
        "tags": list(snippet.get("tags") or []),
        "view_count": _as_int(statistics.get("viewCount")),
        "like_count": _as_int(statistics.get("likeCount")),
        "comment_count": _as_int(statistics.get("commentCount")),
        "duration_iso8601": details.get("duration"),
        "definition": details.get("definition"),
        "caption": details.get("caption"),
    }


def fetch_youtube_metadata(
    url_or_id: str,
    api_key: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetches authoritative provenance for one YouTube video.

    Returns an empty dict for a non-YouTube input, so callers can use this
    unconditionally. A rejected or failed API call raises ``PipelineToolError``;
    ``IngestionBroker`` catches it and records the reason in the lake metadata.
    """
    key = (api_key or "").strip()
    if not key:
        raise PipelineToolError(
            "YouTube API",
            "YOUTUBE_API_KEY is not configured, so Data API enrichment is unavailable.",
            stage=STAGE,
        )

    video_id = extract_video_id(url_or_id)
    if not video_id:
        return {}

    params = {
        "part": "snippet,statistics,contentDetails",
        "id": video_id,
        "key": key,
    }
    try:
        response = requests.get(YOUTUBE_API_URL, params=params, timeout=timeout)
    except requests.RequestException as error:
        raise PipelineToolError(
            "YouTube API",
            f"Could not reach the YouTube Data API: {error}",
            stage=STAGE,
        ) from error

    if response.status_code != 200:
        raise PipelineToolError(
            "YouTube API",
            f"YouTube Data API returned HTTP {response.status_code}: "
            f"{_error_detail(response)}",
            stage=STAGE,
        )

    try:
        payload = response.json()
    except ValueError as error:
        raise PipelineToolError(
            "YouTube API",
            "YouTube Data API returned a response that is not JSON.",
            stage=STAGE,
        ) from error

    items = payload.get("items") if isinstance(payload, dict) else None
    if not items:
        raise PipelineToolError(
            "YouTube API",
            f"YouTube Data API returned no video for id '{video_id}'. It may be "
            "private, removed, or region-blocked.",
            stage=STAGE,
        )
    return _normalise(items[0])
