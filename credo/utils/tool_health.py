"""Runtime health records for the external tools the pipeline depends on.

Tool status in the UI should mean "this tool ran on real media", not merely
"its import succeeded". Every pipeline stage reports its outcome here, and the
telemetry endpoint merges those records with configuration checks.
"""

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_MAX_HISTORY = 20
_state: Dict[str, Dict[str, Any]] = {}
_loaded = False
_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _state_path() -> Path:
    from credo.config import settings

    return Path(settings.credo_data_dir) / "settings" / "tool_health.json"


def _empty_record() -> Dict[str, Any]:
    return {
        "runs": 0,
        "successes": 0,
        "failures": 0,
        "last_run_at": None,
        "last_ok_at": None,
        "last_ok": None,
        "last_error": None,
        "last_message": None,
        "history": [],
    }


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    path = _state_path()
    if not path.exists():
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for tool, record in data.items():
                if isinstance(record, dict):
                    _state[tool] = {**_empty_record(), **record}
    except (OSError, json.JSONDecodeError) as e:
        logger.debug(f"Ignoring unreadable tool health file at {path}: {e}")


def _persist() -> None:
    """Writes the registry, never letting a telemetry write break a scan."""
    path = _state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(_state, f, indent=2)
        os.replace(tmp_path, path)
    except OSError as e:
        logger.debug(f"Could not persist tool health to {path}: {e}")


def record_tool_run(tool: str, ok: bool, message: Optional[str] = None) -> None:
    """Records one real execution of a pipeline tool."""
    timestamp = _now()
    with _lock:
        _ensure_loaded()
        record = _state.setdefault(tool, _empty_record())
        record["runs"] = int(record.get("runs") or 0) + 1
        record["last_run_at"] = timestamp
        record["last_ok"] = bool(ok)
        record["last_message"] = (message or "").strip() or None
        if ok:
            record["successes"] = int(record.get("successes") or 0) + 1
            record["last_ok_at"] = timestamp
            record["last_error"] = None
        else:
            record["failures"] = int(record.get("failures") or 0) + 1
            record["last_error"] = (message or "Unknown tool failure").strip()

        history: List[Dict[str, Any]] = list(record.get("history") or [])
        history.append({"at": timestamp, "ok": bool(ok), "message": message})
        record["history"] = history[-_MAX_HISTORY:]
        # Persist while holding the lock so concurrent detector threads cannot
        # interleave the atomic replace.
        _persist()

    if not ok:
        logger.error(f"Tool '{tool}' failed: {message or 'no detail provided'}")


def get_tool_health(tool: str) -> Dict[str, Any]:
    """Returns the recorded run history plus a derived working/failing status."""
    with _lock:
        _ensure_loaded()
        tracked = tool in _state
        record = {**_empty_record(), **(_state.get(tool) or {})}

    last_ok = record.get("last_ok")
    if not tracked or last_ok is None:
        status = "never_run"
    elif last_ok:
        status = "working"
    else:
        status = "failing"

    return {
        "tool": tool,
        "status": status,
        "runs": int(record.get("runs") or 0),
        "successes": int(record.get("successes") or 0),
        "failures": int(record.get("failures") or 0),
        "last_run_at": record.get("last_run_at"),
        "last_ok_at": record.get("last_ok_at"),
        "last_ok": last_ok,
        "last_error": record.get("last_error"),
        "last_message": record.get("last_message"),
        "history": list(record.get("history") or []),
    }
