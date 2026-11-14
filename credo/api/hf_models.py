"""Download manager for on-device Hugging Face models.

Mirrors the Ollama pull flow: a background worker downloads into the Hugging Face
cache, publishes progress into a registry the UI can poll, and supports cancelling a
download and deleting a cached repository.
"""

from __future__ import annotations

import importlib.util
import re
import threading
import time
from typing import Any, Dict, List

REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
PROGRESS_POLL_SECONDS = 1.5

_lock = threading.Lock()
_pulls: Dict[str, Dict[str, Any]] = {}


def runtime_ready() -> bool:
    """True when the optional local inference stack is importable."""
    return all(
        importlib.util.find_spec(pkg) is not None for pkg in ("transformers", "torch")
    )


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _update(model: str, **fields: Any) -> None:
    with _lock:
        entry = _pulls.setdefault(
            model,
            {"model": model, "state": "pulling", "started_at": _now(), "percent": None},
        )
        entry.update(fields)
        entry["updated_at"] = _now()


def _cache():
    from huggingface_hub import scan_cache_dir

    return scan_cache_dir()


def _is_asr_or_speech_model(repo_id: str) -> bool:
    """True if the cached model belongs to faster-whisper/ASR rather than local LLMs."""
    rid = repo_id.lower()
    return "whisper" in rid or "ctranslate2" in rid or rid.startswith("systran/")


def _installed() -> List[Dict[str, Any]]:
    try:
        info = _cache()
    except Exception:
        return []
    rows = [
        {"id": repo.repo_id, "size": repo.size_on_disk}
        for repo in info.repos
        if getattr(repo, "repo_type", "model") == "model"
        and not _is_asr_or_speech_model(repo.repo_id)
    ]
    return sorted(rows, key=lambda row: row["id"].lower())


def _cached_bytes(model: str) -> int:
    try:
        for repo in _cache().repos:
            if getattr(repo, "repo_type", "model") == "model" and repo.repo_id == model:
                return repo.size_on_disk
    except Exception:
        pass
    return 0


def _remote_bytes(model: str) -> int | None:
    """Total size advertised by the Hub, used only to estimate progress."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model, files_metadata=True)
        total = sum(sibling.size or 0 for sibling in (info.siblings or []))
        return total or None
    except Exception:
        return None


def _monitor(model: str, total: int | None) -> None:
    while True:
        with _lock:
            entry = _pulls.get(model)
            if not entry or entry.get("state") != "pulling":
                return
        completed = _cached_bytes(model)
        fields: Dict[str, Any] = {"completed": completed}
        if total:
            fields["percent"] = min(99.0, round(completed / total * 100, 1))
        _update(model, **fields)
        time.sleep(PROGRESS_POLL_SECONDS)


def _cancelled(model: str) -> bool:
    with _lock:
        return bool(_pulls.get(model, {}).get("cancel_requested"))


def _run_pull(model: str) -> None:
    total = _remote_bytes(model)
    _update(model, total=total, message="Contacting Hugging Face…")
    threading.Thread(target=_monitor, args=(model, total), daemon=True).start()

    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=model)
    except Exception as exc:  # network failure, gated repo, unknown id
        if _cancelled(model):
            _update(model, state="cancelled", message="Download cancelled.")
        else:
            _update(model, state="error", message=f"Download failed: {exc!s}"[:400])
        return

    if _cancelled(model):
        _update(model, state="cancelled", message="Download cancelled.")
        return

    _update(
        model,
        state="success",
        percent=100.0,
        completed=_cached_bytes(model),
        message="Downloaded.",
    )


def start_hf_pull(model: str) -> Dict[str, Any]:
    """Downloads a repository in the background and returns its tracked state."""
    repo_id = (model or "").strip()
    if not REPO_ID_PATTERN.match(repo_id):
        raise ValueError("Use a Hugging Face repository id such as org/model-name.")

    with _lock:
        existing = _pulls.get(repo_id)
        if existing and existing.get("state") == "pulling":
            return dict(existing)

    _update(
        repo_id,
        state="pulling",
        percent=0.0,
        completed=0,
        total=None,
        message="Starting download…",
        started_at=_now(),
        cancel_requested=False,
    )
    threading.Thread(target=_run_pull, args=(repo_id,), daemon=True).start()
    with _lock:
        return dict(_pulls[repo_id])


def cancel_hf_pull(model: str) -> Dict[str, Any]:
    """Marks a download cancelled; files already fetched stay in the cache."""
    repo_id = (model or "").strip()
    with _lock:
        entry = _pulls.get(repo_id)
        if not entry:
            raise KeyError(repo_id)
        if entry.get("state") != "pulling":
            return dict(entry)
        entry["cancel_requested"] = True
        entry["state"] = "cancelled"
        entry["message"] = "Download cancelled. Partial files stay cached."
        entry["updated_at"] = _now()
        return dict(entry)


def delete_hf_model(model: str) -> Dict[str, Any]:
    """Removes a downloaded repository from the local Hugging Face cache."""
    repo_id = (model or "").strip()
    if not REPO_ID_PATTERN.match(repo_id):
        raise ValueError("Use a Hugging Face repository id such as org/model-name.")

    try:
        from huggingface_hub import scan_cache_dir
    except Exception as exc:
        raise RuntimeError(f"huggingface_hub is unavailable: {exc}") from exc

    info = scan_cache_dir()
    repo = next(
        (
            entry
            for entry in info.repos
            if getattr(entry, "repo_type", "model") == "model" and entry.repo_id == repo_id
        ),
        None,
    )
    if repo is None:
        raise KeyError(repo_id)

    try:
        info.delete_revisions(*[rev.commit_hash for rev in repo.revisions]).execute()
    except Exception as exc:
        raise RuntimeError(f"Could not delete {repo_id}: {exc}") from exc

    with _lock:
        _pulls.pop(repo_id, None)
    return {"model": repo_id, "message": "Removed from the local cache."}


def hf_models_snapshot() -> Dict[str, Any]:
    """Installed models, tracked downloads and runtime readiness for the settings UI."""
    with _lock:
        pulls = [dict(entry) for entry in _pulls.values()]
    pulls.sort(key=lambda pull: pull.get("updated_at") or "", reverse=True)
    return {
        "status": "ok",
        "installed": _installed(),
        "pulls": pulls[:10],
        "active": sum(1 for pull in pulls if pull.get("state") == "pulling"),
        "runtime_ready": runtime_ready(),
    }
