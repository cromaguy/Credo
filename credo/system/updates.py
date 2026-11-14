"""Multi-origin dependency manager and update orchestrator for Credo.

Supports checking and updating components regardless of origin:
- System and portable binaries (FFmpeg, ffprobe)
- Python packages (PyPI via virtual environment pip: yt-dlp, faster-whisper, PyTorch, Transformers, etc.)
- Local services and daemons (Ollama local daemon)
- Credo core application platform

Adheres to explicit user consent: updates are never downloaded or applied automatically;
they are checked, categorized, and only downloaded when requested by the user.
"""

from __future__ import annotations

import concurrent.futures
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from packaging import version as pkg_version

from credo import __version__ as credo_app_version
from credo.utils.ffmpeg import find_ffmpeg, get_ffmpeg_version

logger = logging.getLogger("credo.system.updates")

CACHE_TTL = 300

_lock = threading.Lock()
_cache_time: float = 0.0
_cached_results: Optional[Dict[str, Any]] = None
_tasks: Dict[str, Dict[str, Any]] = {}

DEPENDENCY_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "ffmpeg",
        "name": "FFmpeg Media Demuxer",
        "category": "binary",
        "category_label": "Media Demuxing",
        "origin": "Portable Binary",
        "pip_package": None,
        "importance": "critical",
        "description": "Extracts 16kHz audio, frame slices, and STFT spectrogram tensors from social video files.",
        "pypi_name": None,
        "target_latest": "7.1",
        "homepage": "https://ffmpeg.org/",
    },
    {
        "id": "ytdlp",
        "name": "yt-dlp Stream Broker",
        "category": "stream_broker",
        "category_label": "Social Ingestion",
        "origin": "PyPI Package",
        "pip_package": "yt-dlp",
        "importance": "critical",
        "description": "Ingests YouTube Shorts, Instagram Reels, and social clips into the content lake.",
        "pypi_name": "yt-dlp",
        "homepage": "https://github.com/yt-dlp/yt-dlp",
    },
    {
        "id": "faster_whisper",
        "name": "faster-whisper Acoustic Transcriber",
        "category": "speech_asr",
        "category_label": "Speech-to-Text",
        "origin": "PyPI Package",
        "pip_package": "faster-whisper",
        "importance": "critical",
        "description": "Transcribes multi-lingual audio on CPU/GPU with word-level millisecond timestamps.",
        "pypi_name": "faster-whisper",
        "homepage": "https://github.com/SYSTRAN/faster-whisper",
    },
    {
        "id": "torch",
        "name": "PyTorch Neural Inference Stack",
        "category": "deep_learning",
        "category_label": "Neural Runtime",
        "origin": "PyPI / Wheel",
        "pip_package": "torch",
        "importance": "recommended",
        "description": "Core tensor runtime powering acoustic AASIST deepfake checks and neural classifiers.",
        "pypi_name": "torch",
        "homepage": "https://pytorch.org/",
    },
    {
        "id": "transformers",
        "name": "Hugging Face Transformers Engine",
        "category": "deep_learning",
        "category_label": "Model Runtime",
        "origin": "PyPI Package",
        "pip_package": "transformers",
        "importance": "recommended",
        "description": "Executes on-device Vision Transformers (ViT) and visual artifact detection models.",
        "pypi_name": "transformers",
        "homepage": "https://huggingface.co/docs/transformers",
    },
    {
        "id": "opencv",
        "name": "OpenCV Computer Vision Stack",
        "category": "deep_learning",
        "category_label": "Visual Forensics",
        "origin": "PyPI Package",
        "pip_package": "opencv-python-headless",
        "importance": "critical",
        "description": "Performs Error Level Analysis (ELA), 2D Fourier transforms, and frame diffing.",
        "pypi_name": "opencv-python-headless",
        "homepage": "https://opencv.org/",
    },
    {
        "id": "scipy",
        "name": "SciPy Spectral Analytics",
        "category": "forensics_ml",
        "category_label": "Signal Forensics",
        "origin": "PyPI Package",
        "pip_package": "scipy",
        "importance": "critical",
        "description": "Computes short-time Fourier transforms (STFT), HTK mel-filterbanks, and acoustic phase flux.",
        "pypi_name": "scipy",
        "homepage": "https://scipy.org/",
    },
    {
        "id": "xgboost",
        "name": "XGBoost Meta-Classifier",
        "category": "forensics_ml",
        "category_label": "Credibility Scoring",
        "origin": "PyPI Package",
        "pip_package": "xgboost",
        "importance": "critical",
        "description": "Gradient-boosted decision forest integrating multi-modal forensic features into the Trust Score.",
        "pypi_name": "xgboost",
        "homepage": "https://xgboost.readthedocs.io/",
    },
    {
        "id": "scikit_learn",
        "name": "scikit-learn Platform Calibrator",
        "category": "forensics_ml",
        "category_label": "Platform Calibration",
        "origin": "PyPI Package",
        "pip_package": "scikit-learn",
        "importance": "critical",
        "description": "Provides isotonic calibration and feature transformers for platform credibility metrics.",
        "pypi_name": "scikit-learn",
        "homepage": "https://scikit-learn.org/",
    },
    {
        "id": "shap",
        "name": "SHAP Explainability Engine",
        "category": "forensics_ml",
        "category_label": "Explainable AI",
        "origin": "PyPI Package",
        "pip_package": "shap",
        "importance": "recommended",
        "description": "Computes Shapley additive explanations for modality attribution on the Trust Score Card.",
        "pypi_name": "shap",
        "homepage": "https://shap.readthedocs.io/",
    },
    {
        "id": "pillow",
        "name": "Pillow (PIL) Image Forensics",
        "category": "forensics_ml",
        "category_label": "Image Forensics",
        "origin": "PyPI Package",
        "pip_package": "pillow",
        "importance": "critical",
        "description": "Handles image decodes, metadata extraction, spatial quantization, and compression forensics.",
        "pypi_name": "pillow",
        "homepage": "https://python-pillow.org/",
    },
    {
        "id": "fastapi",
        "name": "FastAPI & Uvicorn API Core",
        "category": "core",
        "category_label": "API Core",
        "origin": "PyPI Package",
        "pip_package": "fastapi",
        "importance": "critical",
        "description": "High-throughput asynchronous engine powering Credo REST endpoints and background telemetry.",
        "pypi_name": "fastapi",
        "homepage": "https://fastapi.tiangolo.com/",
    },
    {
        "id": "ollama",
        "name": "Ollama Local Daemon",
        "category": "system_daemon",
        "category_label": "Local LLM",
        "origin": "System Daemon",
        "pip_package": None,
        "importance": "recommended",
        "description": "Executes local language models (Llama 3, Qwen 2.5, Mistral) for deep reasoning tasks.",
        "pypi_name": None,
        "target_latest": "0.4.15",
        "homepage": "https://ollama.com/",
    },
    {
        "id": "credo_core",
        "name": "Credo Forensic Verification Platform",
        "category": "core",
        "category_label": "Core App",
        "origin": "Credo Core",
        "pip_package": None,
        "importance": "critical",
        "description": "Core explainable multimodal credibility and deepfake verification platform.",
        "pypi_name": None,
        "target_latest": credo_app_version.replace(" Alpha", "-alpha"),
        "homepage": "https://github.com/credo/credo",
    },
]


def _fetch_pypi_latest(pypi_name: str) -> Optional[str]:
    """Queries PyPI for the latest release version with a short resilient timeout."""
    import requests

    try:
        resp = requests.get(
            f"https://pypi.org/pypi/{pypi_name}/json",
            timeout=2.5,
            headers={"User-Agent": f"Credo/{credo_app_version} (dependency-check)"},
        )
        if resp.status_code == 200:
            return resp.json().get("info", {}).get("version")
    except Exception as exc:
        logger.debug(f"PyPI check for {pypi_name} skipped: {exc}")
    return None


def _get_installed_version(spec: Dict[str, Any]) -> Tuple[Optional[str], bool]:
    """Returns (version_str, is_installed) for a given catalog dependency specification."""
    dep_id = spec["id"]

    if dep_id == "ffmpeg":
        bin_path = find_ffmpeg()
        if not bin_path:
            return None, False
        ver = get_ffmpeg_version(bin_path) or "installed"
        return ver, True

    if dep_id == "ollama":
        from credo.api.app import _ollama_binary, _ollama_version
        binary = _ollama_binary()
        if not binary:
            return None, False
        running_ver = _ollama_version("http://localhost:11434")
        return (running_ver or "installed"), True

    if dep_id == "credo_core":
        return credo_app_version.replace(" Alpha", "-alpha"), True

    pip_name = spec.get("pip_package")
    if pip_name:
        try:
            ver = importlib.metadata.version(pip_name)
            return ver, True
        except importlib.metadata.PackageNotFoundError:
            return None, False
        except Exception:
            spec_obj = importlib.util.find_spec(pip_name.replace("-", "_"))
            if spec_obj is not None:
                return "installed", True
            return None, False

    return None, False


def _check_single_item(spec: Dict[str, Any], latest_lookup: Dict[str, Optional[str]]) -> Dict[str, Any]:
    installed_ver, is_installed = _get_installed_version(spec)
    dep_id = spec["id"]
    pypi_name = spec.get("pypi_name")

    latest_ver = latest_lookup.get(pypi_name) if pypi_name else spec.get("target_latest")

    if not is_installed:
        status = "missing"
        status_message = "Missing requirement. Click Install to download."
    elif latest_ver and installed_ver and installed_ver != "installed":
        try:
            inst_clean = str(installed_ver).split("-")[0].strip()
            late_clean = str(latest_ver).split("-")[0].strip()
            inst_p = pkg_version.parse(inst_clean)
            late_p = pkg_version.parse(late_clean)
            if inst_p < late_p:
                status = "update_available"
                status_message = f"Update available: {installed_ver} → {latest_ver}"
            else:
                status = "up_to_date"
                status_message = f"Up to date ({installed_ver})"
        except Exception:
            if installed_ver != latest_ver and not str(installed_ver).startswith(str(latest_ver)):
                status = "update_available"
                status_message = f"Update available: {installed_ver} → {latest_ver}"
            else:
                status = "up_to_date"
                status_message = f"Up to date ({installed_ver})"
    else:
        status = "up_to_date"
        status_message = f"Installed ({installed_ver or 'ready'})"

    with _lock:
        active_task = _tasks.get(dep_id)
        if active_task and active_task.get("state") in ("queued", "downloading", "installing"):
            status = active_task["state"]
            status_message = active_task.get("message", "Installation in progress...")

    return {
        "id": dep_id,
        "name": spec["name"],
        "category": spec["category"],
        "category_label": spec["category_label"],
        "origin": spec["origin"],
        "importance": spec["importance"],
        "description": spec["description"],
        "homepage": spec["homepage"],
        "installed_version": installed_ver,
        "latest_version": latest_ver or installed_ver or "latest",
        "status": status,
        "status_message": status_message,
        "can_update": status in ("update_available", "missing", "up_to_date"),
    }


def check_dependencies(force_refresh: bool = False) -> Dict[str, Any]:
    """Audits all installed and required dependencies across origins."""
    global _cache_time, _cached_results

    now = time.time()
    with _lock:
        if not force_refresh and _cached_results and (now - _cache_time < CACHE_TTL):
            for item in _cached_results["items"]:
                t = _tasks.get(item["id"])
                if t and t.get("state") in ("queued", "downloading", "installing"):
                    item["status"] = t["state"]
                    item["status_message"] = t.get("message", "Installing...")
            return dict(_cached_results)

    pypi_pkgs = [spec["pypi_name"] for spec in DEPENDENCY_CATALOG if spec.get("pypi_name")]
    latest_lookup: Dict[str, Optional[str]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, len(pypi_pkgs))) as executor:
        future_to_pkg = {executor.submit(_fetch_pypi_latest, pkg): pkg for pkg in pypi_pkgs}
        for future in concurrent.futures.as_completed(future_to_pkg):
            pkg = future_to_pkg[future]
            try:
                latest_lookup[pkg] = future.result()
            except Exception:
                latest_lookup[pkg] = None

    items: List[Dict[str, Any]] = []
    for spec in DEPENDENCY_CATALOG:
        items.append(_check_single_item(spec, latest_lookup))

    summary = {
        "total": len(items),
        "up_to_date": sum(1 for it in items if it["status"] == "up_to_date"),
        "updates_available": sum(1 for it in items if it["status"] == "update_available"),
        "missing": sum(1 for it in items if it["status"] == "missing"),
        "in_progress": sum(1 for it in items if it["status"] in ("queued", "downloading", "installing")),
    }

    result = {
        "status": "ok",
        "last_checked": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "items": items,
    }

    with _lock:
        _cache_time = now
        _cached_results = result

    return result


def _execute_update_worker(dep_id: str) -> None:
    """Background worker that performs the installation/upgrade for a target component."""
    spec = next((s for s in DEPENDENCY_CATALOG if s["id"] == dep_id), None)
    if not spec:
        with _lock:
            _tasks[dep_id] = {"id": dep_id, "state": "error", "message": f"Unknown dependency '{dep_id}'."}
        return

    with _lock:
        _tasks[dep_id] = {
            "id": dep_id,
            "name": spec["name"],
            "state": "installing",
            "message": "Preparing installation...",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "logs": [],
        }

    def _append_log(msg: str):
        with _lock:
            if dep_id in _tasks:
                _tasks[dep_id]["logs"].append(msg)
                _tasks[dep_id]["logs"] = _tasks[dep_id]["logs"][-50:]

    try:
        if dep_id == "ffmpeg":
            installer = Path(__file__).resolve().parent.parent.parent / "scripts" / "install_ffmpeg.py"
            if not installer.exists():
                raise FileNotFoundError(f"Portable FFmpeg installer script not found at {installer}")
            _append_log(f"Spawning portable installer: {installer}")
            proc = subprocess.Popen(
                [sys.executable, str(installer)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in iter(proc.stdout.readline, ""):
                cleaned = line.strip()
                if cleaned:
                    _append_log(cleaned)
                    with _lock:
                        _tasks[dep_id]["message"] = cleaned[:60]
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg installer exited with error code {proc.returncode}")

        elif spec.get("pip_package"):
            pkg = spec["pip_package"]
            _append_log(f"Executing: pip install --upgrade {pkg}")
            with _lock:
                _tasks[dep_id]["message"] = f"Downloading and building {pkg}..."

            cmd = [sys.executable, "-m", "pip", "install", "--upgrade", pkg]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in iter(proc.stdout.readline, ""):
                cleaned = line.strip()
                if cleaned:
                    _append_log(cleaned)
                    if "Downloading" in cleaned or "Installing" in cleaned or "Collecting" in cleaned:
                        with _lock:
                            _tasks[dep_id]["message"] = cleaned[:65]
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(f"pip install failed with exit code {proc.returncode}")

        elif dep_id == "ollama":
            from credo.api.app import _ollama_binary, start_ollama_daemon, OllamaStartRequest
            bin_path = _ollama_binary()
            if not bin_path:
                raise RuntimeError("Ollama binary is not installed on this machine. Download it from https://ollama.com/download.")
            _append_log("Starting Ollama daemon service...")
            start_ollama_daemon(OllamaStartRequest(base_url="http://localhost:11434"))

        importlib.invalidate_caches()
        installed_ver, is_inst = _get_installed_version(spec)
        with _lock:
            _tasks[dep_id]["state"] = "success"
            _tasks[dep_id]["message"] = f"Successfully updated to {installed_ver or 'latest'}."
            _tasks[dep_id]["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            global _cached_results
            _cached_results = None

    except Exception as exc:
        logger.error(f"Failed to update {dep_id}: {exc}", exc_info=True)
        with _lock:
            _tasks[dep_id]["state"] = "error"
            _tasks[dep_id]["message"] = f"Update failed: {exc}"
            _tasks[dep_id]["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def apply_dependency_update(dep_id: str) -> Dict[str, Any]:
    """Queues an installation or upgrade task for a specific dependency or all outdated items."""
    if dep_id == "all":
        data = check_dependencies(force_refresh=False)
        targets = [it["id"] for it in data["items"] if it["status"] in ("update_available", "missing")]
        if not targets:
            return {"status": "ok", "message": "All dependencies are already up to date.", "queued": []}

        for target_id in targets:
            threading.Thread(target=_execute_update_worker, args=(target_id,), daemon=True).start()

        return {
            "status": "ok",
            "message": f"Queued {len(targets)} component update(s).",
            "queued": targets,
        }

    spec = next((s for s in DEPENDENCY_CATALOG if s["id"] == dep_id), None)
    if not spec:
        raise KeyError(f"Unknown dependency '{dep_id}'.")

    threading.Thread(target=_execute_update_worker, args=(dep_id,), daemon=True).start()

    return {
        "status": "ok",
        "id": dep_id,
        "name": spec["name"],
        "message": f"Started update for {spec['name']}.",
    }


def get_update_tasks() -> Dict[str, Any]:
    """Returns active and recent update task statuses."""
    with _lock:
        return {
            "status": "ok",
            "tasks": {k: dict(v) for k, v in _tasks.items()},
            "in_progress": sum(1 for t in _tasks.values() if t.get("state") in ("queued", "downloading", "installing")),
        }
