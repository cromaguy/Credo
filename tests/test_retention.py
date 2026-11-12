"""Content-lake retention: prune old media, keep audit metadata."""

import json
import os
import time
from pathlib import Path

from credo.config import settings
from credo.utils.retention import RetentionWorker, prune_content_lake


def _make_video(lake: Path, video_id: str, *, age_hours: float) -> Path:
    """Creates one lake folder whose media and metadata are ``age_hours`` old."""
    video_dir = lake / video_id
    (video_dir / "frames").mkdir(parents=True)
    (video_dir / "audio").mkdir()
    media = [
        video_dir / "raw_video.mp4",
        video_dir / "frames" / "frame_0001.png",
        video_dir / "audio" / "speech_conditioned_16k.wav",
    ]
    sizes = [1000, 500, 500]
    for path, size in zip(media, sizes):
        path.write_bytes(b"0" * size)
    records = [video_dir / "metadata.json", video_dir / "transcript.json"]
    (records[0]).write_text(json.dumps({"title": "clip"}), encoding="utf-8")
    (records[1]).write_text(json.dumps({"full_text": "hello"}), encoding="utf-8")
    media += records

    past = time.time() - age_hours * 3600.0
    for path in media:
        os.utime(path, (past, past))
    return video_dir


def test_prunes_media_older_than_window_and_keeps_metadata(tmp_path):
    lake = tmp_path / "lake"
    video_dir = _make_video(lake, "vid_old", age_hours=100)

    result = prune_content_lake(lake, retention_hours=72)

    assert result.videos_pruned == 1
    assert result.files_removed == 3
    assert result.freed_bytes == 2000
    assert result.videos_kept == 0
    assert result.errors == 0
    assert sorted(path.name for path in video_dir.iterdir()) == ["metadata.json", "transcript.json"]
    assert json.loads((video_dir / "metadata.json").read_text(encoding="utf-8"))["title"] == "clip"


def test_keeps_media_inside_window(tmp_path):
    lake = tmp_path / "lake"
    video_dir = _make_video(lake, "vid_recent", age_hours=1)

    result = prune_content_lake(lake, retention_hours=72)

    assert result.videos_pruned == 0
    assert result.videos_kept == 1
    assert result.files_removed == 0
    assert (video_dir / "raw_video.mp4").exists()
    assert (video_dir / "frames" / "frame_0001.png").exists()


def test_judges_age_by_newest_media_file(tmp_path):
    lake = tmp_path / "lake"
    video_dir = _make_video(lake, "vid_reprocessed", age_hours=100)
    # A re-run wrote fresh frames; the folder must not be pruned on the old video.
    fresh = video_dir / "frames" / "frame_0002.png"
    fresh.write_bytes(b"0" * 10)
    now = time.time()
    os.utime(fresh, (now, now))

    result = prune_content_lake(lake, retention_hours=72)

    assert result.videos_pruned == 0
    assert result.videos_kept == 1
    assert (video_dir / "raw_video.mp4").exists()


def test_zero_hours_disables_pruning(tmp_path):
    lake = tmp_path / "lake"
    video_dir = _make_video(lake, "vid_old", age_hours=100)

    result = prune_content_lake(lake, retention_hours=0)

    assert result == prune_content_lake(lake / "missing", retention_hours=0)
    assert result.videos_pruned == 0
    assert (video_dir / "raw_video.mp4").exists()


def test_missing_lake_is_a_no_op(tmp_path):
    result = prune_content_lake(tmp_path / "absent", retention_hours=72)

    assert result.videos_pruned == 0
    assert result.files_removed == 0
    assert result.errors == 0


def test_leaves_uploads_and_unknown_folders_alone(tmp_path):
    lake = tmp_path / "lake"
    uploads = lake / "uploads"
    uploads.mkdir(parents=True)
    upload = uploads / "uuid_clip.mp4"
    upload.write_bytes(b"0" * 10)
    past = time.time() - 100 * 3600.0
    os.utime(upload, (past, past))

    result = prune_content_lake(lake, retention_hours=72)

    assert result.videos_pruned == 0
    assert upload.exists()


def test_worker_records_status_after_a_sweep(tmp_path, monkeypatch):
    lake = tmp_path / "lake"
    _make_video(lake, "vid_old", age_hours=100)
    monkeypatch.setattr(settings, "content_lake_dir", str(lake))
    worker = RetentionWorker(interval_seconds=60, retention_hours=72)

    result = worker.run_once()
    status = worker.status()

    assert result.videos_pruned == 1
    assert status["enabled"] is True
    assert status["retention_hours"] == 72
    assert status["running"] is False
    assert status["last_videos_pruned"] == 1
    assert status["last_errors"] == 0
    assert status["last_run_at"] is not None


def test_worker_start_refuses_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "content_lake_dir", str(tmp_path / "lake"))
    worker = RetentionWorker(interval_seconds=60, retention_hours=0)

    assert worker.start() is False
    assert worker.status()["running"] is False
    worker.stop()  # must be safe when the thread never ran


def test_worker_sweeps_on_its_schedule_and_stops(tmp_path, monkeypatch):
    lake = tmp_path / "lake"
    _make_video(lake, "vid_old", age_hours=100)
    monkeypatch.setattr(settings, "content_lake_dir", str(lake))
    worker = RetentionWorker(interval_seconds=1, retention_hours=72)

    try:
        assert worker.start() is True
        assert worker.start() is True  # idempotent while the thread is alive
        deadline = time.time() + 10.0
        while worker.last_run_at is None and time.time() < deadline:
            time.sleep(0.05)
        assert worker.last_run_at is not None
        assert worker.status()["last_videos_pruned"] == 1
    finally:
        worker.stop()

    assert worker.status()["running"] is False
