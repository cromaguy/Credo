"""Optional YouTube Data API v3 enrichment."""

import sys
import types
from pathlib import Path

import pytest

import credo.ingestion.broker as broker_module
from credo.config import settings
from credo.errors import PipelineToolError
from credo.ingestion.broker import IngestionBroker
from credo.ingestion.content_lake import ContentLake
from credo.ingestion.youtube_api import extract_video_id, fetch_youtube_metadata

URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

SAMPLE_ITEM = {
    "id": "dQw4w9WgXcQ",
    "snippet": {
        "title": "Authoritative title",
        "channelId": "UC123",
        "channelTitle": "Channel",
        "publishedAt": "2026-01-02T03:04:05Z",
        "categoryId": "24",
        "tags": ["news"],
    },
    "statistics": {"viewCount": "12345", "likeCount": "678", "commentCount": "9"},
    "contentDetails": {"duration": "PT1M5S", "definition": "hd", "caption": "true"},
}


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_extract_video_id_supports_common_url_forms():
    cases = {
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ": "dQw4w9WgXcQ",
        "https://www.youtube.com/watch?list=PL1&v=dQw4w9WgXcQ&t=4": "dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?t=3": "dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ": "dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ": "dQw4w9WgXcQ",
        "dQw4w9WgXcQ": "dQw4w9WgXcQ",
        "https://www.instagram.com/reel/abc123": None,
        "": None,
    }

    for url, expected in cases.items():
        assert extract_video_id(url) == expected


def test_fetch_normalises_api_fields(monkeypatch):
    monkeypatch.setattr(
        "credo.ingestion.youtube_api.requests.get",
        lambda *args, **kwargs: _FakeResponse({"items": [SAMPLE_ITEM]}),
    )

    metadata = fetch_youtube_metadata(URL, "test-key")

    assert metadata["video_id"] == "dQw4w9WgXcQ"
    assert metadata["published_at"] == "2026-01-02T03:04:05Z"
    assert metadata["view_count"] == 12345
    assert metadata["like_count"] == 678
    assert metadata["comment_count"] == 9
    assert metadata["category_id"] == "24"
    assert metadata["channel_id"] == "UC123"
    assert metadata["duration_iso8601"] == "PT1M5S"
    assert metadata["tags"] == ["news"]


def test_non_youtube_url_makes_no_request(monkeypatch):
    def _explode(*args, **kwargs):
        raise AssertionError("no request should be made for a non-YouTube URL")

    monkeypatch.setattr("credo.ingestion.youtube_api.requests.get", _explode)

    assert fetch_youtube_metadata("https://www.tiktok.com/@x/video/1", "key") == {}


def test_missing_api_key_is_a_clear_error():
    with pytest.raises(PipelineToolError) as excinfo:
        fetch_youtube_metadata(URL, "")

    assert "YOUTUBE_API_KEY" in str(excinfo.value)


def test_api_http_error_reports_the_api_message(monkeypatch):
    monkeypatch.setattr(
        "credo.ingestion.youtube_api.requests.get",
        lambda *args, **kwargs: _FakeResponse(
            {"error": {"message": "quota exceeded"}}, status_code=403
        ),
    )

    with pytest.raises(PipelineToolError) as excinfo:
        fetch_youtube_metadata(URL, "key")

    assert "403" in str(excinfo.value)
    assert "quota exceeded" in str(excinfo.value)


def test_empty_item_list_is_an_error_not_an_empty_record(monkeypatch):
    monkeypatch.setattr(
        "credo.ingestion.youtube_api.requests.get",
        lambda *args, **kwargs: _FakeResponse({"items": []}),
    )

    with pytest.raises(PipelineToolError) as excinfo:
        fetch_youtube_metadata(URL, "key")

    assert "no video" in str(excinfo.value)


class _FakeYoutubeDL:
    """Minimal yt-dlp stand-in: returns metadata and writes a small media file."""

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        return {"title": "clip", "duration": 30.0, "fps": 30.0, "upload_date": "20260102"}

    def download(self, urls):
        video_dir = Path(self.opts["outtmpl"].replace("raw_video.%(ext)s", ""))
        (video_dir / "raw_video.mp4").write_bytes(b"0" * 2048)


def test_ingestion_records_youtube_provenance_and_prefers_published_at(
    monkeypatch, tmp_path
):
    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = _FakeYoutubeDL
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    monkeypatch.setattr(broker_module, "ensure_ffmpeg_in_path", lambda: None)
    monkeypatch.setattr(broker_module, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(broker_module, "record_tool_run", lambda *a, **k: None)
    monkeypatch.setattr(
        broker_module,
        "probe_media_metadata",
        lambda path: {"duration": 30.0, "fps": 30.0, "resolution": "640x360"},
    )
    monkeypatch.setattr(settings, "youtube_api_key", "test-key")
    monkeypatch.setattr(
        broker_module,
        "fetch_youtube_metadata",
        lambda url, key: {
            "video_id": "dQw4w9WgXcQ",
            "published_at": "2026-01-02T03:04:05Z",
            "view_count": 12345,
        },
    )

    lake = ContentLake(base_dir=str(tmp_path / "lake"))
    result = IngestionBroker(lake).ingest(URL)

    stored = lake.load_metadata(result.video_id)
    assert stored is not None
    assert stored["youtube_api"]["view_count"] == 12345
    assert "youtube_api_error" not in stored
    assert result.upload_timestamp == "2026-01-02T03:04:05Z"


def test_ingestion_survives_a_failed_enrichment(monkeypatch, tmp_path):
    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = _FakeYoutubeDL
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    monkeypatch.setattr(broker_module, "ensure_ffmpeg_in_path", lambda: None)
    monkeypatch.setattr(broker_module, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(broker_module, "record_tool_run", lambda *a, **k: None)
    monkeypatch.setattr(
        broker_module,
        "probe_media_metadata",
        lambda path: {"duration": 30.0, "fps": 30.0, "resolution": "640x360"},
    )
    monkeypatch.setattr(settings, "youtube_api_key", "test-key")

    def _fail(url, key):
        raise PipelineToolError("YouTube API", "quota exceeded", stage="level_0_ingestion")

    monkeypatch.setattr(broker_module, "fetch_youtube_metadata", _fail)

    lake = ContentLake(base_dir=str(tmp_path / "lake"))
    result = IngestionBroker(lake).ingest(URL)

    stored = lake.load_metadata(result.video_id)
    assert stored is not None
    assert "quota exceeded" in stored["youtube_api_error"]
    assert "youtube_api" not in stored
    assert result.upload_timestamp == "20260102"
