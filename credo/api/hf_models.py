"""Download manager for on-device Hugging Face models.

Mirrors the Ollama pull flow: a background worker downloads into the Hugging Face
cache, publishes progress into a registry the UI can poll, and supports cancelling a
download and deleting a cached repository.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
PROGRESS_POLL_SECONDS = 1.5

_lock = threading.Lock()
_pulls: Dict[str, Dict[str, Any]] = {}


def get_hf_token() -> str | None:
    """Returns the effective Hugging Face access token if configured.

    Resolves in priority order:
    1. Credo Settings Database / Config (huggingface_api_key)
    2. Environment variables (HF_TOKEN, HUGGING_FACE_HUB_TOKEN)
    3. Hugging Face CLI cache (~/.cache/huggingface/token)
    """
    try:
        from credo.config import settings

        configured = getattr(settings, "huggingface_api_key", None)
        if configured and str(configured).strip():
            return str(configured).strip()
    except Exception:
        pass

    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_token and env_token.strip():
        return env_token.strip()

    try:
        from huggingface_hub import get_token

        cached_token = get_token()
        if cached_token and cached_token.strip():
            return cached_token.strip()
    except Exception:
        pass

    return None


def verify_hf_token(token: str | None = None) -> Dict[str, Any]:
    """Verifies a Hugging Face token against the whoami API.

    Returns dict with validity, username, and organization details.
    """
    effective_token = token or get_hf_token()
    if not effective_token:
        return {"valid": False, "username": None, "error": "No token provided"}

    try:
        import urllib.request
        import json

        req = urllib.request.Request(
            "https://huggingface.co/api/whoami-v2",
            headers={
                "Authorization": f"Bearer {effective_token}",
                "User-Agent": "Credo-Forensics/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {
                "valid": True,
                "username": data.get("name"),
                "email": data.get("email"),
                "type": data.get("type", "user"),
                "error": None,
            }
    except Exception as exc:
        err_str = str(exc)
        if "401" in err_str:
            err_msg = "Invalid or expired Hugging Face token."
        elif "403" in err_str:
            err_msg = "Token lacks required permissions."
        else:
            err_msg = f"Failed to verify token: {err_str}"
        return {"valid": False, "username": None, "error": err_msg}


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

    try:
        return scan_cache_dir()
    except Exception as e:
        logger.warning(f"Error scanning Hugging Face cache directory: {e}")
        class _EmptyCache:
            repos = []
        return _EmptyCache()


def _is_asr_or_speech_model(repo_id: str) -> bool:
    """True if the cached model belongs to faster-whisper/ASR rather than local LLMs or translators."""
    rid = repo_id.lower()
    if "indictrans" in rid:
        return False
    return "whisper" in rid or "ctranslate2" in rid or rid.startswith("systran/")


def _all_cached_repo_ids() -> set[str]:
    """Returns all repository IDs currently in the local cache regardless of model type."""
    try:
        return {
            repo.repo_id
            for repo in _cache().repos
            if getattr(repo, "repo_type", "model") == "model"
        }
    except Exception:
        return set()


def _installed(include_speech: bool = False) -> List[Dict[str, Any]]:
    try:
        info = _cache()
    except Exception:
        return []
    rows = [
        {
            "id": repo.repo_id,
            "size": repo.size_on_disk,
            "category": "speech" if _is_asr_or_speech_model(repo.repo_id) else "llm",
        }
        for repo in info.repos
        if getattr(repo, "repo_type", "model") == "model"
        and (include_speech or not _is_asr_or_speech_model(repo.repo_id))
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

        token = get_hf_token()
        info = HfApi(token=token).model_info(model, files_metadata=True)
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
    token = get_hf_token()
    total = _remote_bytes(model)
    _update(model, total=total, message="Contacting Hugging Face…")
    threading.Thread(target=_monitor, args=(model, total), daemon=True).start()

    try:
        from huggingface_hub import snapshot_download

        kwargs: Dict[str, Any] = {"repo_id": model}
        if token:
            kwargs["token"] = token
        snapshot_download(**kwargs)
    except Exception as exc:  # network failure, gated repo, unknown id
        if _cancelled(model):
            _update(model, state="cancelled", message="Download cancelled.")
        else:
            err_msg = str(exc)
            if "401" in err_msg or "403" in err_msg or "gated" in err_msg.lower():
                err_msg = (
                    f"Authentication required for {model}. This repository may be gated or private. "
                    "Configure your Hugging Face API key in Settings -> Secrets."
                )
            elif "429" in err_msg or "rate limit" in err_msg.lower():
                err_msg = (
                    "Hugging Face Hub rate limit reached for your IP address. "
                    "Configure a free Hugging Face API token in Settings -> Secrets to bypass rate limits."
                )
            elif "404" in err_msg or "Repository Not Found" in err_msg:
                err_msg = f"Repository '{model}' was not found on Hugging Face Hub."
            _update(model, state="error", message=f"Download failed: {err_msg}"[:400])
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

    import shutil
    from pathlib import Path
    try:
        hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
        Path(hf_home).mkdir(parents=True, exist_ok=True)
        _, _, free_bytes = shutil.disk_usage(hf_home)
        if free_bytes < 1024 * 1024 * 1024:
            raise OSError(f"Insufficient disk space in {hf_home}. At least 1 GB free space is required.")
    except OSError:
        raise
    except Exception:
        pass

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

    with _lock:
        entry = _pulls.get(repo_id)
        if entry and entry.get("state") == "pulling":
            raise ValueError(f"Cannot delete {repo_id} while a download is in progress. Cancel the download first.")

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
        "has_token": bool(get_hf_token()),
    }


def search_hf_hub(
    query: str = "",
    category: str = "all",
    sort: str = "downloads",
    limit: int = 24,
) -> List[Dict[str, Any]]:
    """Live search and browse of Hugging Face Hub models with local cache enrichment."""
    import requests

    token = get_hf_token()
    params: Dict[str, Any] = {
        "limit": min(max(1, limit), 60),
        "direction": "-1",
    }
    q = (query or "").strip()
    if q:
        params["search"] = q

    cat = (category or "all").lower().strip()
    cat_map = {
        "llm": "text-generation",
        "text-generation": "text-generation",
        "speech": "automatic-speech-recognition",
        "asr": "automatic-speech-recognition",
        "automatic-speech-recognition": "automatic-speech-recognition",
        "vision": "image-classification",
        "image-classification": "image-classification",
        "embeddings": "feature-extraction",
        "feature-extraction": "feature-extraction",
    }
    if cat in cat_map:
        params["filter"] = cat_map[cat]

    sort_map = {
        "downloads": "downloads",
        "likes": "likes",
        "trending": "trendingScore",
        "updated": "lastModified",
    }
    params["sort"] = sort_map.get(sort.lower().strip(), "downloads")

    headers = {
        "User-Agent": "Credo-Forensics/0.3.1 (https://github.com/credo-platform)",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    installed_ids = _all_cached_repo_ids()
    with _lock:
        pull_states = {k: v.get("state") for k, v in _pulls.items()}

    results: List[Dict[str, Any]] = []
    try:
        resp = requests.get(
            "https://huggingface.co/api/models", params=params, headers=headers, timeout=8
        )
        if resp.ok:
            for item in resp.json():
                mid = item.get("id") or item.get("modelId")
                if not mid:
                    continue
                results.append(
                    {
                        "id": mid,
                        "name": mid.split("/")[-1],
                        "author": mid.split("/")[0] if "/" in mid else "",
                        "downloads": item.get("downloads", 0),
                        "likes": item.get("likes", 0),
                        "pipeline_tag": item.get("pipeline_tag") or "other",
                        "tags": item.get("tags", [])[:8],
                        "gated": bool(item.get("gated")),
                        "is_downloaded": mid in installed_ids,
                        "pull_state": pull_states.get(mid),
                    }
                )
    except Exception as exc:
        logger.debug(f"HF Hub search failed ({exc}); checking local cache.")

    if not results and q:
        for m in _installed(include_speech=True):
            if q.lower() in m["id"].lower():
                results.append(
                    {
                        "id": m["id"],
                        "name": m["id"].split("/")[-1],
                        "author": m["id"].split("/")[0] if "/" in m["id"] else "",
                        "downloads": 0,
                        "likes": 0,
                        "pipeline_tag": "local-cache",
                        "tags": ["cached"],
                        "gated": False,
                        "is_downloaded": True,
                        "pull_state": pull_states.get(m["id"]),
                    }
                )

    return results
