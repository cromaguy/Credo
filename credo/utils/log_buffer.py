"""In-memory ring buffer of runtime log records for the developer log viewer.

Silent failures are usually visible at DEBUG level and in warnings that never
reach the UI. This handler keeps the recent log stream in memory (no extra
files, no extra dependencies) and the API exposes it read-only.
"""

import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

_MAX_RECORDS = 2000

_buffer: Deque[Dict[str, Any]] = deque(maxlen=_MAX_RECORDS)
_lock = threading.Lock()
_next_id = 1
_installed = False

_LEVEL_ORDER = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}


class BufferHandler(logging.Handler):
    """Stores formatted records in the shared ring buffer."""

    def emit(self, record: logging.LogRecord) -> None:
        global _next_id
        try:
            traceback_text: Optional[str] = None
            if record.exc_info:
                traceback_text = logging.Formatter().formatException(record.exc_info)

            with _lock:
                entry = {
                    "id": _next_id,
                    "timestamp": datetime.fromtimestamp(
                        record.created, timezone.utc
                    ).isoformat(),
                    "level": record.levelname,
                    "logger": record.name,
                    "message": record.getMessage(),
                    "module": record.module,
                    "line": record.lineno,
                    "thread": record.threadName,
                    "traceback": traceback_text,
                }
                _next_id += 1
                _buffer.append(entry)
        except Exception:  # pragma: no cover - a logging failure must stay silent
            self.handleError(record)


def install_log_buffer() -> None:
    """Attaches the buffer once and lets `credo.*` debug records through.

    The console handler keeps its own level, so enabling DEBUG for the package
    logger enriches this buffer without flooding the terminal.
    """
    global _installed
    if _installed:
        return
    _installed = True

    handler = BufferHandler()
    handler.setLevel(logging.DEBUG)
    logging.getLogger().addHandler(handler)

    package_logger = logging.getLogger("credo")
    if package_logger.getEffectiveLevel() > logging.DEBUG:
        package_logger.setLevel(logging.DEBUG)

    logging.getLogger(__name__).debug("Runtime log buffer installed.")


def get_logs(
    level: str = "DEBUG",
    search: str = "",
    since_id: int = 0,
    limit: int = 500,
) -> Dict[str, Any]:
    """Returns newest-first log entries matching the filters, plus level counts."""
    threshold = _LEVEL_ORDER.get((level or "DEBUG").upper(), 10)
    needle = (search or "").strip().lower()

    with _lock:
        snapshot = list(_buffer)

    counts = {name: 0 for name in _LEVEL_ORDER}
    matched: List[Dict[str, Any]] = []
    for entry in snapshot:
        entry_level = entry.get("level", "INFO")
        counts[entry_level] = counts.get(entry_level, 0) + 1
        if _LEVEL_ORDER.get(entry_level, 20) < threshold:
            continue
        if since_id and int(entry.get("id") or 0) <= since_id:
            continue
        if needle:
            haystack = f"{entry.get('logger', '')} {entry.get('message', '')}".lower()
            if needle not in haystack:
                continue
        matched.append(entry)

    matched.reverse()
    latest_id = snapshot[-1]["id"] if snapshot else 0
    return {
        "entries": matched[: max(1, limit)],
        "total": len(snapshot),
        "matched": len(matched),
        "latest_id": latest_id,
        "counts": counts,
    }


def clear_logs() -> None:
    """Empties the buffer (used by the log viewer's clear action)."""
    with _lock:
        _buffer.clear()
