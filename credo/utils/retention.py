"""Scheduled pruning of heavy content-lake media while keeping audit records.

Roadmap Phase 4 storage governance: a video's raw download, frames, audio and
spectrogram dominate disk use and can be re-derived from the source, while the
scorecard and the lake ``metadata.json``/``transcript.json`` are the audit record.
A sweep therefore deletes only the media and leaves those JSON files plus
``reports/`` in place, so an audit stays readable after ``DATA_RETENTION_HOURS``.

Only per-video ``vid_*`` folders are swept. Raw uploads under ``uploads/`` are left
to the explicit delete endpoints, because they exist before any analysis does.

Age is judged by the newest media file in a folder, not the folder or metadata
timestamp, so a video that is currently being processed (frames are being written)
is never pruned mid-scan and a re-processed older download keeps its new artifacts.
"""

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credo.config import settings

logger = logging.getLogger(__name__)

PRESERVED_FILENAMES = {"metadata.json", "transcript.json"}
LAKE_FOLDER_PREFIX = "vid_"
DEFAULT_SWEEP_INTERVAL_SECONDS = 3600.0
MIN_SWEEP_INTERVAL_SECONDS = 1.0


@dataclass(frozen=True)
class RetentionResult:
    """What one sweep did."""

    videos_pruned: int = 0
    files_removed: int = 0
    freed_bytes: int = 0
    videos_kept: int = 0
    errors: int = 0


def _retention_hours(override: float | None) -> float:
    """Returns the configured window in hours; 0 or an unusable value disables it."""
    value = settings.data_retention_hours if override is None else override
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _newest_mtime(files: list[Path]) -> float | None:
    """Returns the newest mtime among ``files``, or None when none can be read."""
    newest: float | None = None
    for path in files:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if newest is None or mtime > newest:
            newest = mtime
    return newest


def _remove_empty_subdirs(video_dir: Path) -> None:
    """Removes empty artifact folders left behind after their media is deleted."""
    for directory in sorted(
        (path for path in video_dir.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            # Not empty (or already gone): keeping it is harmless.
            pass


def prune_content_lake(
    base_dir: str | Path | None = None,
    retention_hours: float | None = None,
    *,
    now: float | None = None,
) -> RetentionResult:
    """Deletes lake media older than the retention window.

    Args:
        base_dir: Content-lake root; defaults to ``settings.content_lake_dir``.
        retention_hours: Window in hours; defaults to ``settings.data_retention_hours``.
            A value of 0 (or below) disables pruning entirely.
        now: Epoch seconds to measure age against; defaults to the current time.

    Returns:
        Counts of pruned videos and files plus the bytes freed. A missing lake is a
        no-op rather than an error, so the sweep is safe before first ingestion.
    """
    hours = _retention_hours(retention_hours)
    if hours <= 0:
        return RetentionResult()

    root = Path(base_dir if base_dir is not None else settings.content_lake_dir)
    if not root.is_dir():
        return RetentionResult()

    cutoff = (time.time() if now is None else now) - hours * 3600.0
    videos_pruned = files_removed = freed_bytes = videos_kept = errors = 0

    for video_dir in sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith(LAKE_FOLDER_PREFIX)
    ):
        media = [
            path
            for path in video_dir.rglob("*")
            if path.is_file() and path.name not in PRESERVED_FILENAMES
        ]
        if not media:
            continue

        newest = _newest_mtime(media)
        if newest is None:
            errors += 1
            logger.warning("Retention could not read media timestamps in %s", video_dir)
            continue
        if newest >= cutoff:
            videos_kept += 1
            continue

        removed_here = 0
        for media_file in media:
            try:
                size = media_file.stat().st_size
                media_file.unlink()
            except OSError as error:
                errors += 1
                logger.warning("Retention could not delete %s: %s", media_file, error)
                continue
            removed_here += 1
            files_removed += 1
            freed_bytes += size

        if removed_here == 0:
            # Every deletion failed; do not claim the video was pruned.
            continue
        videos_pruned += 1
        _remove_empty_subdirs(video_dir)

    return RetentionResult(
        videos_pruned=videos_pruned,
        files_removed=files_removed,
        freed_bytes=freed_bytes,
        videos_kept=videos_kept,
        errors=errors,
    )


class RetentionWorker:
    """Runs :func:`prune_content_lake` on a daemon thread at a fixed interval.

    The first sweep runs one interval after :meth:`start`, so starting the API does
    not compete with the first request for disk I/O. ``DATA_RETENTION_HOURS=0``
    disables the worker entirely, and :meth:`stop` is safe to call when it never ran.
    """

    def __init__(
        self,
        interval_seconds: float = DEFAULT_SWEEP_INTERVAL_SECONDS,
        retention_hours: float | None = None,
    ):
        self.interval_seconds = max(MIN_SWEEP_INTERVAL_SECONDS, float(interval_seconds))
        self.retention_hours = retention_hours
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_result: RetentionResult | None = None
        self.last_run_at: float | None = None

    def run_once(self) -> RetentionResult:
        """Performs one sweep and records it for :meth:`status`."""
        result = prune_content_lake(retention_hours=self.retention_hours)
        with self._lock:
            self.last_result = result
            self.last_run_at = time.time()
        if result.videos_pruned:
            logger.info(
                "Retention pruned %d video(s), %d file(s), freeing %.1f MB.",
                result.videos_pruned,
                result.files_removed,
                result.freed_bytes / (1024 * 1024),
            )
        if result.errors:
            logger.warning("Retention sweep finished with %d error(s).", result.errors)
        return result

    def start(self) -> bool:
        """Starts the sweep thread; returns False when pruning is disabled."""
        hours = _retention_hours(self.retention_hours)
        if hours <= 0:
            logger.info("Data retention is disabled (DATA_RETENTION_HOURS=0).")
            return False

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop.clear()
            thread = threading.Thread(target=self._loop, name="credo-retention", daemon=True)
            self._thread = thread

        thread.start()
        logger.info(
            "Retention sweep started: lake media older than %.0f h is pruned every %.0f s.",
            hours,
            self.interval_seconds,
        )
        return True

    def stop(self) -> None:
        """Signals the sweep thread to exit and waits briefly for it."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        if thread is None or not thread.is_alive():
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.run_once()
            except Exception as error:  # a sweep must never take the API down
                logger.warning("Retention sweep failed: %s", error)

    def status(self) -> dict[str, Any]:
        """Describes the worker's configuration and its most recent sweep."""
        with self._lock:
            result = self.last_result
            last_run = self.last_run_at
        return {
            "enabled": _retention_hours(self.retention_hours) > 0,
            "retention_hours": _retention_hours(self.retention_hours),
            "interval_seconds": self.interval_seconds,
            "running": bool(self._thread is not None and self._thread.is_alive()),
            "last_run_at": (
                datetime.fromtimestamp(last_run, timezone.utc).isoformat(timespec="seconds")
                if last_run is not None
                else None
            ),
            "last_videos_pruned": result.videos_pruned if result else 0,
            "last_freed_mb": round(result.freed_bytes / (1024 * 1024), 3) if result else 0.0,
            "last_errors": result.errors if result else 0,
        }
