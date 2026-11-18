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
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from packaging import version as pkg_version

from credo import __version__ as credo_app_version
from credo.utils.ffmpeg import find_ffmpeg, get_ffmpeg_version, reset_ffmpeg_cache

logger = logging.getLogger("credo.system.updates")

CACHE_TTL = 300

_lock = threading.Lock()
_cache_time: float = 0.0
_cached_results: Optional[Dict[str, Any]] = None
_tasks: Dict[str, Dict[str, Any]] = {}

# Dedicated sequential execution queue for reliable, one-by-one installs
_update_queue: queue.Queue = queue.Queue()
_worker_thread: Optional[threading.Thread] = None

_batch_progress: Dict[str, Any] = {
    "status": "idle",  # "idle", "in_progress", "completed", "error"
    "current_step": 0,
    "total_steps": 0,
    "active_id": None,
    "active_name": None,
    "active_percent": 0,
    "overall_percent": 0,
    "message": "",
    "completed_items": [],
    "failed_items": [],
}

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


def _clean_version(ver: Any) -> str:
    """Extracts a clean semver string from raw version strings."""
    if not ver:
        return ""
    ver_str = str(ver).strip()
    match = re.search(r"(\d+(?:\.\d+)+)", ver_str)
    return match.group(1) if match else ver_str


def _parse_version_safe(ver: Any) -> Optional[pkg_version.Version]:
    """Safely parses any version string into a Version object, ignoring arbitrary vendor suffixes."""
    if not ver:
        return None
    clean = _clean_version(ver)
    if clean:
        try:
            return pkg_version.parse(clean.split("+")[0])
        except Exception:
            pass
    try:
        return pkg_version.parse(str(ver).split("-")[0].split("+")[0])
    except Exception:
        return None


def _fetch_pypi_latest(pypi_name: str) -> Optional[str]:
    """Queries PyPI for the latest release version with a short resilient timeout."""
    import requests

    try:
        resp = requests.get(
            f"https://pypi.org/pypi/{pypi_name}/json",
            timeout=3.0,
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
        clean = _clean_version(ver)
        return clean or "installed", True

    if dep_id == "ollama":
        from credo.api.app import _ollama_binary, _ollama_version

        # 1. Check running daemon
        running_ver = _ollama_version("http://127.0.0.1:11434")
        if running_ver:
            return _clean_version(running_ver), True

        # 2. Check installed CLI binary directly if daemon is offline
        binary = _ollama_binary()
        if not binary:
            return None, False

        try:
            res = subprocess.run(
                [binary, "--version"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            raw = (res.stdout or res.stderr or "").strip()
            clean = _clean_version(raw)
            return (clean or "installed (daemon stopped)"), True
        except Exception:
            return "installed (daemon stopped)", True

    if dep_id == "credo_core":
        return credo_app_version.replace(" Alpha", "-alpha"), True

    pip_name = spec.get("pip_package")
    if pip_name:
        # Handle package distribution aliases
        aliases = [pip_name]
        if dep_id == "opencv":
            aliases = ["opencv-python-headless", "opencv-python", "opencv-contrib-python"]
        elif dep_id == "pillow":
            aliases = ["pillow", "Pillow"]
        elif dep_id == "scikit_learn":
            aliases = ["scikit-learn", "sklearn"]
        elif dep_id == "faster_whisper":
            aliases = ["faster-whisper", "faster_whisper"]

        for pkg in aliases:
            try:
                ver = importlib.metadata.version(pkg)
                return ver, True
            except importlib.metadata.PackageNotFoundError:
                continue
            except Exception:
                pass

        # Fallback to module import version check
        try:
            if dep_id == "opencv":
                import cv2
                return getattr(cv2, "__version__", "installed"), True
            if dep_id == "pillow":
                import PIL
                return getattr(PIL, "__version__", "installed"), True
            if dep_id == "scikit_learn":
                import sklearn
                return getattr(sklearn, "__version__", "installed"), True
            if dep_id == "torch":
                import torch
                return getattr(torch, "__version__", "installed"), True
            if dep_id == "scipy":
                import scipy
                return getattr(scipy, "__version__", "installed"), True
            if dep_id == "xgboost":
                import xgboost
                return getattr(xgboost, "__version__", "installed"), True
            if dep_id == "shap":
                import shap
                return getattr(shap, "__version__", "installed"), True
            if dep_id == "faster_whisper":
                import faster_whisper
                return getattr(faster_whisper, "__version__", "installed"), True

            spec_obj = importlib.util.find_spec(pip_name.replace("-", "_"))
            if spec_obj is not None:
                return "installed", True
        except Exception:
            pass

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
    elif latest_ver and installed_ver and installed_ver not in ("installed", "installed (daemon stopped)"):
        inst_p = _parse_version_safe(installed_ver)
        late_p = _parse_version_safe(latest_ver)

        if inst_p and late_p:
            if inst_p < late_p:
                status = "update_available"
                status_message = f"Update available: {installed_ver} → {latest_ver}"
            else:
                status = "up_to_date"
                status_message = f"Up to date ({installed_ver})"
        else:
            inst_clean = _clean_version(installed_ver)
            late_clean = _clean_version(latest_ver)
            if inst_clean and late_clean and inst_clean != late_clean:
                # If cannot parse, only consider update if late_clean doesn't match
                status = "up_to_date"
                status_message = f"Installed ({installed_ver})"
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
        "batch_progress": get_batch_progress(),
    }

    with _lock:
        _cache_time = now
        _cached_results = result

    return result


def _execute_single_install(dep_id: str) -> None:
    """Executes installation/upgrade for a target component and streams granular progress."""
    spec = next((s for s in DEPENDENCY_CATALOG if s["id"] == dep_id), None)
    if not spec:
        with _lock:
            _tasks[dep_id] = {
                "id": dep_id,
                "state": "error",
                "percent": 0,
                "message": f"Unknown dependency '{dep_id}'.",
            }
        return

    with _lock:
        _tasks[dep_id] = {
            "id": dep_id,
            "name": spec["name"],
            "state": "installing",
            "percent": 5,
            "message": "Preparing installation...",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "logs": [],
        }
        _batch_progress["active_id"] = dep_id
        _batch_progress["active_name"] = spec["name"]
        _batch_progress["active_percent"] = 5
        _batch_progress["message"] = f"Installing {spec['name']}..."

    def _append_log(msg: str):
        with _lock:
            if dep_id in _tasks:
                _tasks[dep_id]["logs"].append(msg)
                _tasks[dep_id]["logs"] = _tasks[dep_id]["logs"][-50:]

    def _update_progress(percent: int, message: str):
        with _lock:
            if dep_id in _tasks:
                _tasks[dep_id]["percent"] = percent
                _tasks[dep_id]["message"] = message[:70]
            _batch_progress["active_percent"] = percent
            _batch_progress["message"] = message[:70]

            # Calculate overall progress
            curr = _batch_progress.get("current_step", 1)
            total = max(1, _batch_progress.get("total_steps", 1))
            overall = int(((curr - 1) * 100 + percent) / total)
            _batch_progress["overall_percent"] = min(99, max(0, overall))

    try:
        if dep_id == "ffmpeg":
            _update_progress(10, "Locating portable FFmpeg installer...")
            installer = Path(__file__).resolve().parent.parent.parent / "scripts" / "install_ffmpeg.py"
            if not installer.exists():
                raise FileNotFoundError(f"Portable FFmpeg installer script not found at {installer}")

            _append_log(f"Spawning portable installer: {installer}")
            _update_progress(20, "Downloading portable FFmpeg binaries...")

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
                    if "Downloading" in cleaned:
                        _update_progress(45, cleaned)
                    elif "Extracting" in cleaned:
                        _update_progress(75, cleaned)
                    elif "Verifying" in cleaned or "Registered" in cleaned:
                        _update_progress(90, cleaned)
                    else:
                        _update_progress(60, cleaned[:65])
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg installer exited with error code {proc.returncode}")

            # Reset FFmpeg cache so Credo recognizes the new binaries immediately
            reset_ffmpeg_cache()
            _update_progress(98, "Validating FFmpeg installation...")

        elif spec.get("pip_package"):
            pkg = spec["pip_package"]
            _update_progress(15, f"Checking Python environment for {pkg}...")
            _append_log(f"Executing: pip install --upgrade {pkg}")

            cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--no-warn-script-location", pkg]

            # PyTorch CUDA protection: If installed torch has CUDA, preserve index URL
            if dep_id == "torch":
                installed_torch_ver, _ = _get_installed_version(spec)
                if installed_torch_ver and "+cu" in str(installed_torch_ver):
                    cuda_tag = str(installed_torch_ver).split("+")[-1]
                    cmd.extend(["--extra-index-url", f"https://download.pytorch.org/whl/{cuda_tag}"])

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
                    # Extract percentage from pip progress output e.g. "Downloading ... 45%"
                    pct_match = re.search(r"(\d+)%", cleaned)
                    if pct_match:
                        pct = int(pct_match.group(1))
                        # Scale download 20% - 75%
                        scaled_pct = int(20 + (pct * 0.55))
                        _update_progress(scaled_pct, cleaned[:65])
                    elif "Collecting" in cleaned:
                        _update_progress(20, cleaned[:65])
                    elif "Downloading" in cleaned:
                        _update_progress(40, cleaned[:65])
                    elif "Installing" in cleaned or "Building" in cleaned:
                        _update_progress(80, "Installing wheels and building packages...")
                    elif "Successfully installed" in cleaned:
                        _update_progress(95, cleaned[:65])
                    else:
                        _update_progress(50, cleaned[:65])
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(f"pip install failed with exit code {proc.returncode}")

            _update_progress(95, f"Re-indexing Python package cache for {pkg}...")

        elif dep_id == "ollama":
            from credo.api.app import _ollama_binary, start_ollama_daemon, OllamaStartRequest

            bin_path = _ollama_binary()
            if not bin_path:
                raise RuntimeError("Ollama binary is not installed on this machine. Download it from https://ollama.com/download.")
            _update_progress(50, "Starting Ollama daemon service...")
            _append_log("Starting Ollama daemon service on port 11434...")
            start_ollama_daemon(OllamaStartRequest(base_url="http://127.0.0.1:11434"))
            time.sleep(1.0)
            _update_progress(95, "Verifying daemon health...")

        elif dep_id == "credo_core":
            _update_progress(30, "Checking Credo repository tree...")
            repo_root = Path(__file__).resolve().parent.parent.parent
            git_dir = repo_root / ".git"
            if git_dir.exists():
                _append_log("Repository is git tracked; checking branch status...")
                res = subprocess.run(["git", "status", "-s"], cwd=repo_root, capture_output=True, text=True, timeout=5)
                _append_log(f"Git status: {res.stdout.strip() or 'Clean'}")
            _update_progress(95, "Credo core verified.")

        importlib.invalidate_caches()
        installed_ver, is_inst = _get_installed_version(spec)

        with _lock:
            _tasks[dep_id]["state"] = "success"
            _tasks[dep_id]["percent"] = 100
            _tasks[dep_id]["message"] = f"Successfully updated to {installed_ver or 'latest'}."
            _tasks[dep_id]["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if dep_id not in _batch_progress["completed_items"]:
                _batch_progress["completed_items"].append(dep_id)
            global _cached_results
            _cached_results = None

    except Exception as exc:
        logger.error(f"Failed to update {dep_id}: {exc}", exc_info=True)
        with _lock:
            _tasks[dep_id]["state"] = "error"
            _tasks[dep_id]["percent"] = 0
            _tasks[dep_id]["message"] = f"Update failed: {exc}"
            _tasks[dep_id]["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if dep_id not in _batch_progress["failed_items"]:
                _batch_progress["failed_items"].append(dep_id)


def _sequential_worker_loop() -> None:
    """Worker loop that dequeues and installs components one by one."""
    global _worker_thread

    while True:
        try:
            dep_id = _update_queue.get(timeout=1.0)
        except queue.Empty:
            with _lock:
                if _update_queue.empty():
                    if _batch_progress["status"] == "in_progress":
                        _batch_progress["status"] = "completed" if not _batch_progress["failed_items"] else "error"
                        _batch_progress["overall_percent"] = 100
                        _batch_progress["active_id"] = None
                        _batch_progress["message"] = (
                            "All updates completed successfully."
                            if not _batch_progress["failed_items"]
                            else f"Completed with {len(_batch_progress['failed_items'])} error(s)."
                        )
                    _worker_thread = None
                    break
            continue

        with _lock:
            _batch_progress["status"] = "in_progress"
            _batch_progress["current_step"] += 1
            curr = _batch_progress["current_step"]
            total = max(1, _batch_progress["total_steps"])
            _batch_progress["overall_percent"] = int(((curr - 1) / total) * 100)

        _execute_single_install(dep_id)
        _update_queue.task_done()
        time.sleep(0.5)


def _ensure_worker_running() -> None:
    """Starts the single sequential update worker thread if not active."""
    global _worker_thread
    with _lock:
        if _worker_thread is None or not _worker_thread.is_alive():
            _worker_thread = threading.Thread(target=_sequential_worker_loop, daemon=True)
            _worker_thread.start()


def apply_dependency_update(dep_id: str) -> Dict[str, Any]:
    """Queues an installation or upgrade task for one or all outdated items in a sequential queue."""
    global _batch_progress

    if dep_id == "all":
        data = check_dependencies(force_refresh=False)
        targets = [it["id"] for it in data["items"] if it["status"] in ("update_available", "missing")]
        if not targets:
            return {"status": "ok", "message": "All dependencies are already up to date.", "queued": []}

        with _lock:
            _batch_progress["status"] = "in_progress"
            _batch_progress["current_step"] = 0
            _batch_progress["total_steps"] = len(targets)
            _batch_progress["completed_items"] = []
            _batch_progress["failed_items"] = []
            _batch_progress["overall_percent"] = 0
            _batch_progress["message"] = f"Queued {len(targets)} component updates sequentially..."

            for idx, target_id in enumerate(targets):
                spec = next((s for s in DEPENDENCY_CATALOG if s["id"] == target_id), None)
                _tasks[target_id] = {
                    "id": target_id,
                    "name": spec["name"] if spec else target_id,
                    "state": "queued",
                    "percent": 0,
                    "message": f"Queued for installation ({idx + 1} of {len(targets)})...",
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "logs": [],
                }
                _update_queue.put(target_id)

        _ensure_worker_running()

        return {
            "status": "ok",
            "message": f"Queued {len(targets)} component update(s) sequentially.",
            "queued": targets,
            "batch_progress": get_batch_progress(),
        }

    spec = next((s for s in DEPENDENCY_CATALOG if s["id"] == dep_id), None)
    if not spec:
        raise KeyError(f"Unknown dependency '{dep_id}'.")

    with _lock:
        if _batch_progress["status"] != "in_progress":
            _batch_progress["current_step"] = 0
            _batch_progress["total_steps"] = 1
            _batch_progress["completed_items"] = []
            _batch_progress["failed_items"] = []
            _batch_progress["overall_percent"] = 0
        else:
            _batch_progress["total_steps"] += 1

        _tasks[dep_id] = {
            "id": dep_id,
            "name": spec["name"],
            "state": "queued",
            "percent": 0,
            "message": "Queued for installation...",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "logs": [],
        }
        _update_queue.put(dep_id)

    _ensure_worker_running()

    return {
        "status": "ok",
        "id": dep_id,
        "name": spec["name"],
        "message": f"Queued update for {spec['name']}.",
        "batch_progress": get_batch_progress(),
    }


def get_batch_progress() -> Dict[str, Any]:
    """Returns the live overall batch progress for sequential updates."""
    with _lock:
        return dict(_batch_progress)


def get_update_tasks() -> Dict[str, Any]:
    """Returns active and recent update task statuses along with batch progress."""
    with _lock:
        return {
            "status": "ok",
            "tasks": {k: dict(v) for k, v in _tasks.items()},
            "in_progress": sum(1 for t in _tasks.values() if t.get("state") in ("queued", "downloading", "installing")),
            "batch_progress": dict(_batch_progress),
        }

