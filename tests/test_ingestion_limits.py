"""Ingestion limits enforced on remote downloads."""

import sys
import types
from pathlib import Path

import pytest

import credo.ingestion.broker as broker_module
from credo.config import settings
from credo.errors import PipelineToolError
from credo.ingestion.broker import IngestionBroker
from credo.ingestion.content_lake import ContentLake

URL = "https://www.youtube.com/watch?v=limit_test"


class FakeYoutubeDL:
    """Minimal stand-in for yt_dlp.YoutubeDL used by IngestionBroker.ingest."""

    info: dict = {}
    downloaded = False
    payload_bytes = 2048

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        return dict(type(self).info)

    def download(self, urls):
        type(self).downloaded = True
        video_dir = Path(self.opts["outtmpl"].replace("raw_video.%(ext)s", ""))
        (video_dir / "raw_video.mp4").write_bytes(b"0" * type(self).payload_bytes)


@pytest.fixture
def broker(monkeypatch, tmp_path):
    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = FakeYoutubeDL
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    monkeypatch.setattr(broker_module, "ensure_ffmpeg_in_path", lambda: None)
    monkeypatch.setattr(broker_module, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(broker_module, "record_tool_run", lambda *a, **k: None)
    monkeypatch.setattr(
        broker_module,
        "probe_media_metadata",
        lambda path: {
            "duration": 30.0,
            "fps": 30.0,
            "resolution": "640x360",
            "bitrate_kbps": 900.0,
        },
    )
    # Enrichment must never be driven by whatever key this developer has in .env.
    monkeypatch.setattr(settings, "youtube_api_key", None)
    FakeYoutubeDL.info = {"title": "clip", "duration": 30.0, "fps": 30.0}
    FakeYoutubeDL.downloaded = False
    FakeYoutubeDL.payload_bytes = 2048
    return IngestionBroker(ContentLake(base_dir=str(tmp_path / "lake")))


def test_rejects_video_over_duration_limit(monkeypatch, broker):
    monkeypatch.setattr(settings, "max_video_duration_seconds", 60)
    FakeYoutubeDL.info = {"title": "long clip", "duration": 600.0}

    with pytest.raises(PipelineToolError) as exc:
        broker.ingest(URL)

    assert "MAX_VIDEO_DURATION_SECONDS" in str(exc.value)
    assert FakeYoutubeDL.downloaded is False


def test_rejects_download_over_estimated_size_limit(monkeypatch, broker):
    monkeypatch.setattr(settings, "max_download_size_mb", 10)
    FakeYoutubeDL.info = {
        "title": "heavy clip",
        "duration": 30.0,
        "filesize_approx": 50 * 1024 * 1024,
    }

    with pytest.raises(PipelineToolError) as exc:
        broker.ingest(URL)

    assert "MAX_DOWNLOAD_SIZE_MB" in str(exc.value)
    assert FakeYoutubeDL.downloaded is False


def test_zero_limits_disable_checks(monkeypatch, broker):
    monkeypatch.setattr(settings, "max_video_duration_seconds", 0)
    monkeypatch.setattr(settings, "max_download_size_mb", 0)
    FakeYoutubeDL.info = {
        "title": "huge clip",
        "duration": 9999.0,
        "filesize_approx": 10**12,
    }

    result = broker.ingest(URL)

    assert FakeYoutubeDL.downloaded is True
    assert result.duration_seconds == 30.0


def test_rejects_and_deletes_download_over_actual_size(monkeypatch, broker):
    monkeypatch.setattr(settings, "max_download_size_mb", 1)
    FakeYoutubeDL.info = {"title": "clip", "duration": 10.0}
    FakeYoutubeDL.payload_bytes = 2 * 1024 * 1024

    with pytest.raises(PipelineToolError) as exc:
        broker.ingest(URL)

    assert "MAX_DOWNLOAD_SIZE_MB" in str(exc.value)
    assert list(broker.content_lake.base_dir.rglob("raw_video.*")) == []


def test_rejects_downloaded_duration_when_metadata_lacked_it(monkeypatch, broker):
    monkeypatch.setattr(settings, "max_video_duration_seconds", 120)
    FakeYoutubeDL.info = {"title": "clip"}
    monkeypatch.setattr(
        broker_module,
        "probe_media_metadata",
        lambda path: {"duration": 900.0, "fps": 30.0, "resolution": "640x360"},
    )

    with pytest.raises(PipelineToolError) as exc:
        broker.ingest(URL)

    assert "MAX_VIDEO_DURATION_SECONDS" in str(exc.value)
    assert list(broker.content_lake.base_dir.rglob("raw_video.*")) == []
