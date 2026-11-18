"""FastAPI REST application for asynchronous and synchronous video verification,
real-time SSE job streaming, media serving, and model configuration.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl

from credo import __version__
from credo.api.jobs import JobManager
from credo.api.middleware import RateLimiter, RateLimitMiddleware, parse_allowed_origins
from credo.config import (
    ASR_DURATION_MODES,
    ASR_FALLBACK_PROVIDERS,
    ASR_MODELS,
    ASR_PROVIDERS,
    ASR_TASKS,
    FRAME_SAMPLE_MAX,
    FRAME_SAMPLE_MIN,
    LLM_PROVIDERS,
    SECRET_KEY_NAMES,
    load_persisted_secrets,
    reset_persisted_settings,
    save_ingestion_settings,
    save_llm_settings,
    save_media_settings,
    save_secret,
    save_tools_settings,
    save_transcription_settings,
    save_translation_settings,
    load_persisted_task_routing,
    save_task_routing,
    TRANSLATION_PROVIDERS,
    TRANSLATION_FALLBACK_PROVIDERS,
    secrets_settings_path,
    settings,
)
from credo.detectors.llm_client import create_llm_client
from credo.orchestrator import CredoPipeline
from credo.api.hf_models import (
    cancel_hf_pull,
    delete_hf_model,
    hf_models_snapshot,
    search_hf_hub,
    start_hf_pull,
    verify_hf_token,
)
from credo.schemas import TrustScoreCard
from credo.utils.ffmpeg import (
    find_ffmpeg,
    get_ffmpeg_telemetry,
    get_ffmpeg_version,
    reset_ffmpeg_cache,
    test_ffmpeg_path,
)
from credo.utils.log_buffer import clear_logs, get_logs, install_log_buffer
from credo.utils.retention import RetentionWorker
from credo.utils.tool_health import get_tool_health

install_log_buffer()

logger = logging.getLogger(__name__)

pipeline = CredoPipeline()
retention_worker = RetentionWorker()
job_manager = JobManager(pipeline=pipeline)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages application startup and clean background worker termination."""
    retention_worker.start()
    try:
        yield
    finally:
        logger.info("Credo backend shutting down. Terminating worker pools...")
        retention_worker.stop()
        job_manager.shutdown()


app = FastAPI(
    title="Credo Multimodal Verification API",
    description="Automated social media video credibility and forensic analysis API.",
    version=__version__,
    lifespan=lifespan,
)

# Middleware is applied inside-out: CORS is added last so it also decorates the
# 429 responses produced by the limiter, letting a browser read the error body.
app.add_middleware(
    RateLimitMiddleware,
    limiter=RateLimiter(settings.rate_limit_requests, settings.rate_limit_window_seconds),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_allowed_origins(settings.cors_allow_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class VerificationRequest(BaseModel):
    source_url: str
    callback_url: Optional[HttpUrl] = None


class JobCreateRequest(BaseModel):
    source_url: str
    llm_config: Optional[Dict[str, Any]] = None


class LLMTestRequest(BaseModel):
    provider: str = "ollama"
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None


class ProviderModelsRequest(BaseModel):
    provider: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None


class MediaSettingsRequest(BaseModel):
    frame_sample_count: int = 30


class IngestionSettingsRequest(BaseModel):
    max_video_duration_seconds: int = 2400
    max_download_size_mb: int = 1000


class TranscriptionSettingsRequest(BaseModel):
    enabled: bool = True
    provider: str = "faster-whisper"
    model: str = "turbo"
    language: str = "auto"
    task: str = "transcribe"
    auto_fallback: bool = True
    fallback_provider: str = "subtitles"
    duration_mode: str = "capped"
    max_duration_seconds: int = 120


class TranslationSettingsRequest(BaseModel):
    enabled: bool = True
    provider: str = "google-translate"
    source_language: str = "auto"
    target_language: str = "en"
    auto_fallback: bool = True
    fallback_provider: str = "whisper"
    smart_multilingual: bool = True


class OllamaPullRequest(BaseModel):
    model: str
    base_url: Optional[str] = None


class OllamaStartRequest(BaseModel):
    base_url: Optional[str] = None
    """Seconds to wait for the freshly started daemon to answer."""
    timeout_s: float = 25.0


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Service health inspection."""
    return {"status": "ok", "service": "credo-api", "version": __version__}


@app.post("/api/v1/analyze", response_model=TrustScoreCard, status_code=status.HTTP_200_OK)
def analyze_video(request: VerificationRequest):
    """Executes full Levels 0-3 forensics pipeline synchronously on submitted video URL."""
    try:
        scorecard = pipeline.analyze(request.source_url)
        return scorecard
    except Exception as e:
        logger.exception(f"Verification failed for {request.source_url}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Verification failed: {e!s}"
        )


@app.post("/api/v1/jobs", status_code=status.HTTP_202_ACCEPTED)
async def create_verification_job(
    request: JobCreateRequest,
    background_tasks: BackgroundTasks,
):
    """Enqueues an asynchronous video verification job and triggers background execution."""
    if not request.source_url.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="source_url must not be empty."
        )

    job = job_manager.create_job(source_url=request.source_url, llm_config=request.llm_config)
    background_tasks.add_task(job_manager.run_job, job.job_id)

    return {
        "job_id": job.job_id,
        "status": job.status,
        "message": "Verification job initiated.",
    }


@app.get("/api/v1/jobs")
def list_jobs():
    """Lists all active and recent verification jobs."""
    return {"jobs": job_manager.list_jobs()}


@app.get("/api/v1/jobs/{job_id}")
def get_job_status(job_id: str):
    """Retrieves current execution status, progress, and results for a job."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found."
        )
    return job.to_dict()


@app.get("/api/v1/jobs/{job_id}/stream")
async def stream_job_progress(job_id: str):
    """Server-Sent Events (SSE) streaming real-time forensic pipeline progress."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found."
        )

    return StreamingResponse(
        job_manager.subscribe(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/v1/upload", status_code=status.HTTP_201_CREATED)
async def upload_video_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    auto_verify: bool = Query(default=True, description="Immediately enqueue verification"),
):
    """Uploads a local media file (.mp4, .webm, .mov) into the Content Lake."""
    uploads_dir = Path(settings.content_lake_dir) / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename or 'upload.mp4').name}"
    target_path = uploads_dir / safe_name

    try:
        with target_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store uploaded file: {e!s}",
        )

    job_id = None
    if auto_verify:
        job = job_manager.create_job(source_url=str(target_path.resolve()))
        background_tasks.add_task(job_manager.run_job, job.job_id)
        job_id = job.job_id

    return {
        "status": "uploaded",
        "file_name": safe_name,
        "local_path": str(target_path.resolve()),
        "job_id": job_id,
    }


@app.get("/api/v1/reports")
def list_reports(response: Response):
    """Scans the reports directory and returns a summary list of all generated audit reports."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    reports_dir = Path(settings.reports_dir)
    if not reports_dir.exists():
        return {"reports": []}

    summaries = []
    for json_file in reports_dir.glob("report_*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            title = _report_title(data, _read_lake_metadata(data.get("video_id") or ""))

            summaries.append(
                {
                    "video_id": data.get("video_id"),
                    "title": title,
                    "source_url": data.get("source_url"),
                    "platform": data.get("platform", "unknown"),
                    "credibility_score": data.get("credibility_score"),
                    "verdict": data.get("verdict"),
                    "confidence_level": data.get("confidence_level"),
                    "generated_at": data.get("generated_at"),
                }
            )
        except Exception as e:
            logger.warning(f"Failed to parse report {json_file.name}: {e}")

    summaries.sort(key=lambda r: r.get("generated_at") or "", reverse=True)
    return {"reports": summaries}


@app.delete("/api/v1/reports")
@app.delete("/api/v1/cache")
def clear_reports_cache(response: Response):
    """Clears all cached audit reports, temporary content lake artifacts, uploads, and in-memory jobs."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    import shutil

    reports_dir = Path(settings.reports_dir)
    deleted_count = 0
    if reports_dir.exists():
        for file in reports_dir.glob("report_*.*"):
            try:
                file.unlink()
                deleted_count += 1
            except Exception as e:
                logger.warning(f"Could not delete {file.name}: {e}")

    history_dir = _report_history_dir()
    if history_dir.exists():
        for file in history_dir.glob("report_*.*"):
            try:
                file.unlink()
                deleted_count += 1
            except Exception as e:
                logger.warning(f"Could not delete {file.name}: {e}")

    lake_dir = Path(settings.content_lake_dir)
    if lake_dir.exists():
        for item in lake_dir.iterdir():
            if item.is_dir() and (item.name.startswith("vid_") or item.name == "uploads"):
                try:
                    shutil.rmtree(item, ignore_errors=True)
                except Exception as e:
                    logger.warning(f"Could not remove lake folder {item.name}: {e}")

    job_manager.jobs.clear()

    return {
        "status": "ok",
        "deleted_count": deleted_count,
        "message": f"Cleared {deleted_count} cached report artifacts and content lake folders.",
    }


@app.delete("/api/v1/reports/{video_id}")
def delete_single_report(video_id: str, response: Response):
    """Deletes a specific audit report and its content lake assets."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    import shutil

    reports_dir = Path(settings.reports_dir)
    deleted = False
    for ext in ["json", "md"]:
        f = reports_dir / f"report_{video_id}.{ext}"
        if f.exists():
            try:
                f.unlink()
                deleted = True
            except Exception as e:
                logger.warning(f"Failed to delete {f.name}: {e}")

    history_dir = _report_history_dir()
    if history_dir.is_dir():
        for archived in history_dir.glob(f"report_{video_id}__*.*"):
            try:
                archived.unlink()
                deleted = True
            except Exception as e:
                logger.warning(f"Failed to delete {archived.name}: {e}")

    lake_folder = Path(settings.content_lake_dir) / video_id
    if lake_folder.exists() and lake_folder.is_dir():
        shutil.rmtree(lake_folder, ignore_errors=True)

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{video_id}' not found.",
        )

    return {"status": "ok", "deleted_video_id": video_id}


@app.delete("/api/v1/jobs/{job_id}")
def cancel_verification_job(job_id: str, reason: str = "user"):
    """Cancels an in-flight verification job and notifies its stream subscribers."""
    if not job_manager.cancel_job(job_id, reason=reason):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No cancellable job '{job_id}'.",
        )

    return {"status": "cancelled", "job_id": job_id}


_LAKE_CACHE: Dict[str, Any] = {"size_mb": 0.0, "folders": 0, "last_check": 0.0}


@app.get("/api/v1/system/status")
def get_system_status(response: Response):
    """Returns real storage statistics, engine status, and cache size."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    reports_dir = Path(settings.reports_dir)
    reports_count = len(list(reports_dir.glob("report_*.json"))) if reports_dir.exists() else 0

    lake_dir = Path(settings.content_lake_dir)
    now = time.time()
    if now - _LAKE_CACHE["last_check"] > 15.0:
        lake_size_bytes = 0
        lake_folders_count = 0
        if lake_dir.exists():
            try:
                for entry in os.scandir(lake_dir):
                    if entry.is_dir() and entry.name.startswith("vid_"):
                        lake_folders_count += 1
                        try:
                            for sub in os.scandir(entry.path):
                                if sub.is_file():
                                    lake_size_bytes += sub.stat().st_size
                        except Exception:
                            pass
            except Exception:
                pass
        _LAKE_CACHE["size_mb"] = round(lake_size_bytes / (1024 * 1024), 2)
        _LAKE_CACHE["folders"] = lake_folders_count
        _LAKE_CACHE["last_check"] = now

    ffmpeg_bin = find_ffmpeg()
    has_ffmpeg = bool(ffmpeg_bin and get_ffmpeg_version(ffmpeg_bin))

    return {
        "status": "online",
        "reports_cached": reports_count,
        "content_lake_folders": _LAKE_CACHE["folders"],
        "content_lake_size_mb": _LAKE_CACHE["size_mb"],
        "ffmpeg_available": has_ffmpeg,
        "active_jobs": len(
            [j for j in job_manager.jobs.values() if j.status in ("queued", "running")]
        ),
        "retention": retention_worker.status(),
    }


def _report_history_dir() -> Path:
    """Directory holding one archived file pair per audit run."""
    return Path(settings.reports_dir) / "history"


def _run_id_is_safe(run_id: str) -> bool:
    """Accept only the ids this service writes, so a query cannot escape the folder."""
    return bool(re.fullmatch(r"[0-9A-Za-z_-]{4,64}", run_id or ""))


def _report_json_path(video_id: str, run_id: str | None = None) -> Path:
    """Path of the newest report, or of one archived run when ``run_id`` is given."""
    if run_id:
        if not _run_id_is_safe(run_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid run_id."
            )
        archived = _report_history_dir() / f"report_{video_id}__{run_id}.json"
        if not archived.exists() and run_id in ("latest", "canonical"):
            return Path(settings.reports_dir) / f"report_{video_id}.json"
        return archived
    return Path(settings.reports_dir) / f"report_{video_id}.json"


def _read_lake_metadata(video_id: str) -> dict[str, Any]:
    """Reads the ingestion metadata stored alongside a video's cached artifacts."""
    meta_path = Path(settings.content_lake_dir) / video_id / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_TITLE_CACHE: dict[str, Optional[str]] = {}
_PLACEHOLDER_TITLE = re.compile(r"^media asset( vid_[0-9a-f]+)?$", re.IGNORECASE)


def _clean_title(candidate: Any, video_id: str) -> Optional[str]:
    """Rejects generated placeholders so history never shows an id as a name."""
    if not isinstance(candidate, str):
        return None
    title = re.sub(r"[\u200b-\u200d\ufeff]", "", candidate)
    title = " ".join(title.split())
    if not title or title == video_id or _PLACEHOLDER_TITLE.match(title):
        return None
    return title


def _title_from_source_url(source_url: str) -> Optional[str]:
    """Asks the source platform for the video's real title, cached per URL."""
    if source_url in _TITLE_CACHE:
        return _TITLE_CACHE[source_url]

    title: Optional[str] = None
    host = urlparse(source_url).netloc.lower()
    if "youtube.com" in host or "youtu.be" in host:
        try:
            resp = requests.get(
                "https://www.youtube.com/oembed",
                params={"url": source_url, "format": "json"},
                timeout=4,
            )
            if resp.ok:
                title = resp.json().get("title")
        except Exception as e:
            logger.debug(f"Title lookup failed for {source_url}: {e}")

    _TITLE_CACHE[source_url] = title
    return title


def _report_title(data: dict[str, Any], lake_meta: dict[str, Any]) -> Optional[str]:
    """Resolves the best human name for a report, or None when only an id is known."""
    video_id = data.get("video_id") or ""
    source_url = data.get("source_url") or ""
    content = data.get("content") or {}

    candidates: list[Any] = [content.get("title"), lake_meta.get("title")]
    filename = lake_meta.get("filename") or lake_meta.get("file_name")
    if isinstance(filename, str) and filename:
        candidates.append(Path(filename).stem)
    if source_url and not source_url.startswith("http"):
        candidates.append(Path(source_url).stem)

    for candidate in candidates:
        title = _clean_title(candidate, video_id)
        if title:
            return title

    if source_url.startswith("http"):
        return _clean_title(_title_from_source_url(source_url), video_id)
    return None


def _hydrate_report(report: dict[str, Any], video_id: str) -> dict[str, Any]:
    """Backfills content details and a stored transcript for older reports.

    Only a transcript that was actually captured (ASR, captions, cloud Whisper) is
    attached. When none exists the field stays ``None``: synthesising speech from the
    title and description would present text the media never contained.
    """
    meta = _read_lake_metadata(video_id)
    title = _report_title(report, meta) or report.get("source_url") or video_id
    description = meta.get("description") or ""
    uploader = meta.get("uploader") or ""
    duration = float(meta.get("duration") or 0.0)

    if not report.get("content"):
        report["content"] = {
            "title": title,
            "uploader": uploader or None,
            "description": description or None,
            "duration_seconds": duration,
            "resolution": meta.get("resolution"),
            "fps": float(meta.get("fps") or 30.0),
            "platform": report.get("platform", "unknown"),
        }

    transcript = report.get("transcript") or {}
    if not transcript.get("segments"):
        transcript_path = Path(settings.content_lake_dir) / video_id / "transcript.json"
        cached: dict[str, Any] = {}
        if transcript_path.exists():
            try:
                with open(transcript_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
            except Exception:
                cached = {}

        if cached.get("segments"):
            full_text = cached.get("full_text") or ""
            transcript = {
                "source": cached.get("source", "asr"),
                "segments": cached["segments"],
                "full_text": full_text,
                "word_count": len(full_text.split()),
            }
        else:
            transcript = None

        report["transcript"] = transcript

    return report


@app.get("/api/v1/reports/{video_id}/frames")
def get_report_frames(video_id: str, response: Response):
    """Lists the extracted keyframe files cached for a verified video."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    frames_dir = Path(settings.content_lake_dir) / video_id / "frames"
    if not frames_dir.is_dir():
        return {"video_id": video_id, "frames": []}

    names = sorted(
        p.name
        for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    real_frames = [n for n in names if n.startswith("frame_")]
    if real_frames:
        names = real_frames
    return {"video_id": video_id, "frames": names, "count": len(names)}


@app.get("/api/v1/reports/{video_id}/mask")
@app.get("/api/v1/reports/{video_id}/masks/{frame_param:path}")
def get_report_mask(
    video_id: str,
    frame: Optional[str] = None,
    frame_param: Optional[str] = None,
):
    """Returns spatial manipulation mask for a keyframe, generating on-demand if needed."""
    target_frame = frame or frame_param or ""
    lake_dir = Path(settings.content_lake_dir) / video_id
    frames_dir = lake_dir / "frames"
    masks_dir = lake_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    if not frames_dir.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Frames for video '{video_id}' not found.",
        )

    all_frames = sorted(
        p
        for p in frames_dir.iterdir()
        if p.is_file()
        and p.name.startswith("frame_")
        and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not all_frames:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No keyframes found for video '{video_id}'.",
        )

    frame_p: Optional[Path] = None
    target_name = Path(target_frame).name

    exact = frames_dir / target_name
    if exact.is_file():
        frame_p = exact
    elif target_name.startswith("mask_"):
        clean_name = target_name.replace("mask_", "").replace("f", "")
        if (frames_dir / clean_name).is_file():
            frame_p = frames_dir / clean_name
        elif (frames_dir / f"frame_{clean_name}").is_file():
            frame_p = frames_dir / f"frame_{clean_name}"

    if not frame_p:
        digits = "".join(ch for ch in target_frame if ch.isdigit())
        if digits:
            num = int(digits)
            if 0 <= num < len(all_frames):
                frame_p = all_frames[num]
            elif 1 <= num <= len(all_frames):
                frame_p = all_frames[num - 1]

    if not frame_p or not frame_p.is_file():
        frame_p = all_frames[0]

    mask_file = masks_dir / f"mask_{frame_p.name}"
    if not mask_file.is_file():
        from credo.detectors.visual_detector import generate_manipulation_mask

        generate_manipulation_mask(str(frame_p), mask_file)

    if mask_file.is_file():
        return FileResponse(str(mask_file), media_type="image/png")

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Failed to generate manipulation mask.",
    )


@app.post("/api/v1/reports/{video_id}/rerun", status_code=status.HTTP_202_ACCEPTED)
async def rerun_report(video_id: str, background_tasks: BackgroundTasks):
    """Re-runs a stored audit, reusing the media already cached for it."""
    json_path = Path(settings.reports_dir) / f"report_{video_id}.json"
    if not json_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report for video '{video_id}' not found.",
        )

    with open(json_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    source_url = (report.get("source_url") or "").strip()
    if not source_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The stored audit has no source to re-run.",
        )

    job = job_manager.create_job(source_url=source_url, video_id=video_id)
    background_tasks.add_task(job_manager.run_job, job.job_id)
    return {
        "job_id": job.job_id,
        "status": job.status,
        "video_id": video_id,
        "source_url": source_url,
        "message": "Re-run started from the cached media.",
    }


@app.get("/api/v1/reports/{video_id}")
def get_report(
    video_id: str,
    response: Response,
    run_id: str | None = Query(default=None, description="Archived run to read"),
):
    """Retrieves a TrustScoreCard: the newest run, or one archived ``run_id``."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    json_path = _report_json_path(video_id, run_id)
    if not json_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report for video '{video_id}' not found.",
        )

    with open(json_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    return _hydrate_report(report, video_id)


@app.get("/api/v1/reports/{video_id}/versions")
def list_report_versions(video_id: str, response: Response):
    """Lists every archived run of one audit, newest first."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    history_dir = _report_history_dir()
    versions: list[dict[str, Any]] = []
    if history_dir.is_dir():
        for json_file in history_dir.glob(f"report_{video_id}__*.json"):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to parse archived report {json_file.name}: {e}")
                continue
            versions.append(
                {
                    "run_id": data.get("run_id") or json_file.stem.split("__")[-1],
                    "generated_at": data.get("generated_at"),
                    "credibility_score": data.get("credibility_score"),
                    "verdict": data.get("verdict"),
                    "confidence_level": data.get("confidence_level"),
                    "manipulation_class": data.get("manipulation_class"),
                }
            )

    if not versions:
        canonical_file = Path(settings.reports_dir) / f"report_{video_id}.json"
        if canonical_file.is_file():
            try:
                with open(canonical_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                versions.append(
                    {
                        "run_id": data.get("run_id") or "latest",
                        "generated_at": data.get("generated_at"),
                        "credibility_score": data.get("credibility_score"),
                        "verdict": data.get("verdict"),
                        "confidence_level": data.get("confidence_level"),
                        "manipulation_class": data.get("manipulation_class"),
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to parse canonical report {canonical_file.name}: {e}")

    versions.sort(key=lambda v: v.get("generated_at") or "", reverse=True)
    return {"video_id": video_id, "versions": versions, "count": len(versions)}


@app.get("/api/v1/reports/{video_id}/markdown", response_class=PlainTextResponse)
def get_report_markdown(
    video_id: str,
    run_id: str | None = Query(default=None, description="Archived run to read"),
):
    """Retrieves the Markdown audit trail for a video: newest or one archived run."""
    md_path = _report_json_path(video_id, run_id).with_suffix(".md")
    if not md_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Markdown report for '{video_id}' not found.",
        )

    with open(md_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/v1/settings/media")
def get_media_settings():
    """Returns frame sampling depth; speech settings live under /settings/transcription."""
    return {"frame_sample_count": int(settings.frame_sample_count)}


@app.post("/api/v1/settings/media")
def update_media_settings(req: MediaSettingsRequest):
    """Saves media analysis depth to disk and applies it to subsequent scans."""
    if not FRAME_SAMPLE_MIN <= req.frame_sample_count <= FRAME_SAMPLE_MAX:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"frame_sample_count must be between {FRAME_SAMPLE_MIN} and {FRAME_SAMPLE_MAX}.",
        )

    save_media_settings(req.frame_sample_count)
    return get_media_settings()


@app.post("/api/v1/settings/reset")
def reset_settings_to_defaults():
    """Restores engine and pipeline settings to their shipped defaults.

    Removes the dashboard-written override files, restores the in-memory values
    from the environment baseline, and re-runs FFmpeg discovery. Saved API keys
    and scan history are intentionally preserved.
    """
    removed = reset_persisted_settings()
    reset_ffmpeg_cache()
    from credo.utils.ffmpeg import ensure_ffmpeg_in_path

    ensure_ffmpeg_in_path()

    detail = f" ({len(removed)} saved override file(s) removed)" if removed else ""
    return {
        "ok": True,
        "message": f"Default settings restored{detail}.",
        "removed": removed,
    }


@app.get("/api/v1/settings/ingestion")
def get_ingestion_settings():
    return {
        "max_video_duration_seconds": int(settings.max_video_duration_seconds),
        "max_download_size_mb": int(settings.max_download_size_mb),
    }


@app.post("/api/v1/settings/ingestion")
@app.put("/api/v1/settings/ingestion")
def update_ingestion_settings(req: IngestionSettingsRequest):
    save_ingestion_settings(
        max_video_duration_seconds=req.max_video_duration_seconds,
        max_download_size_mb=req.max_download_size_mb,
    )
    return get_ingestion_settings()


@app.get("/api/v1/settings/transcription")
def get_transcription_settings():
    return {
        "enabled": bool(settings.asr_enabled),
        "provider": getattr(settings, "asr_provider", "faster-whisper"),
        "model": getattr(settings, "asr_model", "auto"),
        "language": getattr(settings, "asr_language", "auto"),
        "task": getattr(settings, "asr_task", "transcribe"),
        "auto_fallback": bool(getattr(settings, "asr_auto_fallback", True)),
        "fallback_provider": getattr(settings, "asr_fallback_provider", "subtitles"),
        "duration_mode": getattr(settings, "asr_duration_mode", "capped"),
        "max_duration_seconds": getattr(settings, "asr_max_duration_seconds", 120),
        "available_duration_modes": ASR_DURATION_MODES,
        "available_models": ASR_MODELS,
        "available_providers": ASR_PROVIDERS,
        "available_tasks": ASR_TASKS,
        "supported_languages": [
            {"code": "auto", "name": "Auto-Detect (Multilingual)"},
            {"code": "hi", "name": "Hindi (हिन्दी)"},
            {"code": "en", "name": "English"},
            {"code": "bn", "name": "Bengali (বাংলা)"},
            {"code": "ta", "name": "Tamil (தமிழ்)"},
            {"code": "te", "name": "Telugu (తెలుగు)"},
            {"code": "mr", "name": "Marathi (मराठी)"},
            {"code": "gu", "name": "Gujarati (ગુજરાતી)"},
            {"code": "ur", "name": "Urdu (اردو)"},
            {"code": "pa", "name": "Punjabi (ਪੰਜਾਬੀ)"},
            {"code": "es", "name": "Spanish (Español)"},
            {"code": "fr", "name": "French (Français)"},
            {"code": "de", "name": "German (Deutsch)"},
            {"code": "ar", "name": "Arabic (العربية)"},
            {"code": "zh", "name": "Chinese (中文)"},
            {"code": "ja", "name": "Japanese (日本語)"},
        ],
    }


@app.post("/api/v1/settings/transcription")
@app.put("/api/v1/settings/transcription")
def update_transcription_settings(req: TranscriptionSettingsRequest):
    if req.model not in ASR_MODELS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported ASR model '{req.model}'.",
        )
    if req.provider not in ASR_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported ASR provider '{req.provider}'.",
        )
    if req.task not in ASR_TASKS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported ASR task '{req.task}'.",
        )
    if req.fallback_provider not in ASR_FALLBACK_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported ASR fallback provider '{req.fallback_provider}'.",
        )
    if req.duration_mode not in ASR_DURATION_MODES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported ASR duration mode '{req.duration_mode}'.",
        )
    save_transcription_settings(
        enabled=req.enabled,
        provider=req.provider,
        model=req.model,
        language=req.language,
        task=req.task,
        auto_fallback=req.auto_fallback,
        fallback_provider=req.fallback_provider,
        duration_mode=req.duration_mode,
        max_duration_seconds=req.max_duration_seconds,
    )
    return get_transcription_settings()


@app.get("/api/v1/settings/translation")
def get_translation_settings():
    """Returns current translation configuration and supported multilingual options."""
    return {
        "enabled": bool(settings.translation_enabled),
        "provider": getattr(settings, "translation_provider", "google-translate"),
        "source_language": getattr(settings, "translation_source_language", "auto"),
        "target_language": getattr(settings, "translation_target_language", "en"),
        "auto_fallback": bool(getattr(settings, "translation_auto_fallback", True)),
        "fallback_provider": getattr(settings, "translation_fallback_provider", "whisper"),
        "smart_multilingual": bool(getattr(settings, "translation_smart_multilingual", True)),
        "available_providers": TRANSLATION_PROVIDERS,
        "available_fallback_providers": TRANSLATION_FALLBACK_PROVIDERS,
        "supported_languages": [
            {"code": "auto", "name": "Auto-Detect Source Language"},
            {"code": "hi", "name": "Hindi (हिन्दी)"},
            {"code": "en", "name": "English"},
            {"code": "bn", "name": "Bengali (বাংলা)"},
            {"code": "ta", "name": "Tamil (தமிழ்)"},
            {"code": "te", "name": "Telugu (తెలుగు)"},
            {"code": "mr", "name": "Marathi (मराठी)"},
            {"code": "gu", "name": "Gujarati (ગુજરાતી)"},
            {"code": "ur", "name": "Urdu (اردو)"},
            {"code": "pa", "name": "Punjabi (ਪੰਜਾਬੀ)"},
            {"code": "es", "name": "Spanish (Español)"},
            {"code": "fr", "name": "French (Français)"},
            {"code": "de", "name": "German (Deutsch)"},
            {"code": "ar", "name": "Arabic (العربية)"},
            {"code": "zh", "name": "Chinese (中文)"},
            {"code": "ja", "name": "Japanese (日本語)"},
        ],
    }


@app.post("/api/v1/settings/translation")
@app.put("/api/v1/settings/translation")
def update_translation_settings(req: TranslationSettingsRequest):
    """Saves translation configuration and updates in-memory defaults."""
    if req.provider not in TRANSLATION_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported translation provider '{req.provider}'.",
        )
    if req.fallback_provider not in TRANSLATION_FALLBACK_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported translation fallback provider '{req.fallback_provider}'.",
        )
    save_translation_settings(
        enabled=req.enabled,
        provider=req.provider,
        source_language=req.source_language,
        target_language=req.target_language,
        auto_fallback=req.auto_fallback,
        fallback_provider=req.fallback_provider,
        smart_multilingual=req.smart_multilingual,
    )
    return get_translation_settings()


class TaskRoutingUpdateRequest(BaseModel):
    tasks: Dict[str, Any]
    execution_mode: Optional[str] = "sequential"


class TaskSwapRequest(BaseModel):
    task: str = "claim_verification"


@app.get("/api/v1/system/hardware")
def get_system_hardware_telemetry():
    """Returns detected system hardware profile, memory, CPU, GPU, and model recommendations."""
    from credo.system.hardware import (
        get_hardware_profile,
        recommend_llm_for_hardware,
        resolve_optimal_whisper_config,
    )

    profile = get_hardware_profile()
    whisper_rec = resolve_optimal_whisper_config(duration_s=60.0)
    llm_rec = recommend_llm_for_hardware()

    return {
        "status": "ok",
        "profile": profile,
        "recommendations": {
            "whisper": whisper_rec,
            "llm": llm_rec,
        },
    }


@app.get("/api/v1/settings/models/tasks")
def get_task_models():
    """Returns active per-task primary and fallback model routing, catalogs, and providers."""
    from credo.system.hardware import (
        get_hardware_profile,
        recommend_llm_for_hardware,
        resolve_optimal_whisper_config,
    )

    routing = load_persisted_task_routing()
    execution_mode = "sequential"
    if isinstance(routing, dict) and "execution_mode" in routing:
        execution_mode = routing.pop("execution_mode") or "sequential"

    hw_profile = get_hardware_profile()
    whisper_rec = resolve_optimal_whisper_config(duration_s=60.0)
    llm_rec = recommend_llm_for_hardware()

    catalog = {
        "claim_verification": [
            {"id": "meta-llama/Meta-Llama-3.1-8B-Instruct", "name": "Llama 3.1 8B Instruct", "provider": "huggingface"},
            {"id": "mistralai/Mistral-7B-Instruct-v0.3", "name": "Mistral 7B Instruct v0.3", "provider": "huggingface"},
            {"id": "Qwen/Qwen2.5-7B-Instruct", "name": "Qwen 2.5 7B Instruct", "provider": "huggingface"},
            {"id": "microsoft/Phi-3.5-mini-instruct", "name": "Phi 3.5 Mini Instruct", "provider": "huggingface"},
            {"id": "google/gemma-2-9b-it", "name": "Gemma 2 9B IT", "provider": "huggingface"},
            {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "name": "DeepSeek R1 Distill Qwen 7B", "provider": "huggingface"},
            {"id": "llama3:latest", "name": "Llama 3 (Ollama)", "provider": "ollama"},
            {"id": "mistral:latest", "name": "Mistral (Ollama)", "provider": "ollama"},
            {"id": "gpt-4o-mini", "name": "GPT-4o Mini", "provider": "openai"},
            {"id": "claude-3-5-sonnet-20241022", "name": "Claude 3.5 Sonnet", "provider": "anthropic"},
            {"id": "rule_engine", "name": "Offline Rule Heuristics", "provider": "offline"},
        ],
        "speech_transcription": [
            {"id": "auto", "name": "Auto (Hardware-Optimized)", "provider": "faster_whisper"},
            {"id": "turbo", "name": "Whisper Turbo (Large-v3-Turbo)", "provider": "faster_whisper"},
            {"id": "small", "name": "Whisper Small (CTranslate2)", "provider": "faster_whisper"},
            {"id": "base", "name": "Whisper Base (CTranslate2)", "provider": "faster_whisper"},
            {"id": "tiny", "name": "Whisper Tiny (CTranslate2)", "provider": "faster_whisper"},
            {"id": "medium", "name": "Whisper Medium (CTranslate2)", "provider": "faster_whisper"},
            {"id": "openai/whisper-large-v3-turbo", "name": "Whisper Large v3 Turbo (Hugging Face)", "provider": "huggingface"},
            {"id": "vtt", "name": "Embedded Captions / VTT", "provider": "subtitles"},
            {"id": "metadata", "name": "Metadata Title & Description", "provider": "metadata_only"},
        ],
        "text_translation": [
            {"id": "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8", "name": "IndicTrans2 Indic-to-English ONNX INT8 (AI4Bharat)", "provider": "huggingface_local"},
            {"id": "hari31416/indictrans2-en-indic-dist-200M-ONNX-int8", "name": "IndicTrans2 English-to-Indic ONNX INT8 (AI4Bharat)", "provider": "huggingface_local"},
            {"id": "ai4bharat/indictrans2-indic-en-dist-200M", "name": "IndicTrans2 Indic-to-English PyTorch (AI4Bharat Official)", "provider": "huggingface_local"},
            {"id": "ai4bharat/indictrans2-en-indic-dist-200M", "name": "IndicTrans2 English-to-Indic PyTorch (AI4Bharat Official)", "provider": "huggingface_local"},
            {"id": "google-translate", "name": "Google Translate API", "provider": "google-translate"},
            {"id": "Helsinki-NLP/opus-mt-hi-en", "name": "MarianMT Indic-English (Local)", "provider": "huggingface_local"},
            {"id": "whisper_translate", "name": "Whisper CTranslate2 Translate", "provider": "whisper"},
            {"id": "passthrough", "name": "English Passthrough", "provider": "passthrough"},
        ],
        "visual_detection": [
            {"id": "fft_ela_laplacian", "name": "2D FFT + Error Level Analysis", "provider": "algorithmic"},
            {"id": "dima806/deepfake_vs_real_image_detection", "name": "ViT Deepfake Classifier (HF)", "provider": "huggingface"},
            {"id": "umm-maybe/AI-image-detector", "name": "AI Image Detector (HF)", "provider": "huggingface"},
            {"id": "hybrid_ensemble", "name": "Hybrid Ensemble (HF Vision + FFT/ELA)", "provider": "hybrid_ensemble"},
        ],
        "audio_detection": [
            {"id": "spectral_cutoff_flux", "name": "STFT Spectral Cutoff & Rolloff", "provider": "algorithmic"},
            {"id": "facebook/wav2vec2-base", "name": "Wav2Vec2 Voice Feature Classifier (HF)", "provider": "huggingface"},
            {"id": "hybrid_ensemble", "name": "Hybrid Ensemble (HF Audio + STFT)", "provider": "hybrid_ensemble"},
        ],
        "semantic_embeddings": [
            {"id": "lexical_bm25", "name": "Offline Lexical Similarity", "provider": "offline"},
            {"id": "openai/clip-vit-base-patch32", "name": "CLIP ViT-B/32 Multimodal", "provider": "huggingface"},
        ],
    }

    installed_ollama = []
    try:
        clean_url = (getattr(settings, "ollama_base_url", None) or "http://127.0.0.1:11434").rstrip(
            "/"
        )
        resp = requests.get(f"{clean_url}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            installed_ollama = [m.get("name") for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        pass

    installed_hf = []
    try:
        from credo.api.hf_models import hf_models_snapshot
        snapshot = hf_models_snapshot()
        installed_hf = [m["id"] for m in snapshot.get("installed", []) if "id" in m]
    except Exception:
        pass

    installed_whisper = ["auto"]
    try:
        import glob
        import os
        hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
        if os.path.exists(hf_cache):
            for p in glob.glob(os.path.join(hf_cache, "models--*faster-whisper*")):
                base_name = os.path.basename(p).lower()
                for size in ["tiny", "base", "small", "medium", "large-v3-turbo", "turbo", "large-v3", "large"]:
                    if size in base_name:
                        key = "turbo" if "turbo" in size else size
                        if key not in installed_whisper:
                            installed_whisper.append(key)
    except Exception:
        pass

    for tag in installed_ollama:
        tag_clean = tag.strip()
        if not any(m["id"] == tag_clean and m["provider"] == "ollama" for m in catalog["claim_verification"]):
            catalog["claim_verification"].insert(0, {
                "id": tag_clean,
                "name": f"{tag_clean} (Installed)",
                "provider": "ollama",
                "installed": True,
                "recommended": True,
            })

    rec_llm_names = (llm_rec or {}).get("recommended_names", [])
    rec_whisper_size = (whisper_rec or {}).get("model_size", "turbo")

    for task_name, model_list in catalog.items():
        for m in model_list:
            prov = m.get("provider")
            mid = m.get("id")
            if prov == "ollama":
                is_inst = (mid in installed_ollama) or any(mid.split(":")[0] == tag.split(":")[0] for tag in installed_ollama)
                is_rec = any(rec.split(":")[0] in mid for rec in rec_llm_names)
                m["installed"] = is_inst
                m["recommended"] = is_rec or is_inst
            elif prov == "huggingface_local":
                is_inst = mid in installed_hf
                m["installed"] = is_inst
                m["recommended"] = is_inst or any(rec in mid for rec in rec_llm_names)
            elif prov == "faster_whisper":
                is_inst = (mid in installed_whisper) or (mid == "auto")
                is_rec = (mid == "auto") or (mid == rec_whisper_size)
                m["installed"] = is_inst
                m["recommended"] = is_rec
            elif prov in ("huggingface", "openai", "anthropic", "google-translate"):
                m["installed"] = True
                m["recommended"] = True
            else:
                m["installed"] = True
                m["recommended"] = True

    has_proper_recommendation = bool(
        hw_profile
        and hw_profile.get("tier") in ("low", "mid", "high", "ultra")
        and whisper_rec
        and llm_rec
    )

    return {
        "status": "ok",
        "tasks": routing,
        "execution_mode": execution_mode,
        "hardware_profile": hw_profile,
        "recommendations": {
            "whisper": whisper_rec,
            "llm": llm_rec,
        },
        "has_proper_recommendation": has_proper_recommendation,
        "installed_models": {
            "ollama": installed_ollama,
            "huggingface_local": installed_hf,
            "faster_whisper": installed_whisper,
        },
        "catalog": catalog,
        "available_providers_by_task": {
            "claim_verification": ["ollama", "huggingface", "huggingface_local", "openai", "anthropic", "offline"],
            "speech_transcription": ["faster_whisper", "huggingface", "subtitles", "metadata_only"],
            "text_translation": ["google-translate", "huggingface_local", "whisper", "passthrough"],
            "visual_detection": ["algorithmic", "huggingface", "hybrid_ensemble"],
            "audio_detection": ["algorithmic", "huggingface", "hybrid_ensemble"],
            "semantic_embeddings": ["offline", "huggingface"],
        },
    }


@app.post("/api/v1/settings/models/tasks")
def update_task_models(req: TaskRoutingUpdateRequest):
    """Saves per-task primary and fallback configuration."""
    if not isinstance(req.tasks, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Payload must contain a tasks dictionary.",
        )
    payload = dict(req.tasks)
    payload.pop("execution_mode", None)
    if req.execution_mode:
        payload["execution_mode"] = req.execution_mode
    save_task_routing(payload)

    claim_cfg = req.tasks.get("claim_verification", {})
    if isinstance(claim_cfg, dict):
        primary = claim_cfg.get("primary", {})
        if isinstance(primary, dict) and primary.get("provider") in LLM_PROVIDERS:
            settings.llm_provider = primary["provider"]
            if primary.get("model_id"):
                settings.ollama_model = primary["model_id"]

    routing = load_persisted_task_routing()
    exec_mode = "sequential"
    if isinstance(routing, dict) and "execution_mode" in routing:
        exec_mode = routing.pop("execution_mode") or "sequential"

    return {
        "status": "ok",
        "message": "Task model routing saved successfully.",
        "tasks": routing,
        "execution_mode": exec_mode,
    }


@app.post("/api/v1/settings/models/tasks/swap")
def swap_task_primary_fallback(req: TaskSwapRequest):
    """Atomically swaps Primary and Fallback engines for the specified task."""
    routing = load_persisted_task_routing()
    task_key = req.task
    if task_key not in routing or not isinstance(routing.get(task_key), dict):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_key}' not found in task routing configuration.",
        )

    task_data = routing[task_key]
    primary = task_data.get("primary")
    fallback = task_data.get("fallback")

    if not fallback:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot swap: Task '{task_key}' does not have a fallback configured.",
        )

    task_data["primary"] = fallback
    task_data["fallback"] = primary

    save_task_routing(routing)

    if task_key == "claim_verification" and task_data["primary"].get("provider") in LLM_PROVIDERS:
        settings.llm_provider = task_data["primary"]["provider"]
        if task_data["primary"].get("model_id"):
            settings.ollama_model = task_data["primary"]["model_id"]

    exec_mode = "sequential"
    if isinstance(routing, dict) and "execution_mode" in routing:
        exec_mode = routing.pop("execution_mode") or "sequential"

    return {
        "status": "ok",
        "message": f"Swapped primary and fallback for {task_key}.",
        "task": task_key,
        "new_primary": task_data["primary"],
        "new_fallback": task_data["fallback"],
        "tasks": routing,
        "execution_mode": exec_mode,
    }


@app.get("/api/v1/settings/hf/catalog")
def get_hf_catalog():
    """Returns verified Hugging Face models by task."""
    return {
        "status": "ok",
        "models": {
            "claim_verification": [
                {"id": "meta-llama/Meta-Llama-3.1-8B-Instruct", "name": "Llama 3.1 8B Instruct", "family": "Llama", "context": "128k"},
                {"id": "mistralai/Mistral-7B-Instruct-v0.3", "name": "Mistral 7B Instruct v0.3", "family": "Mistral", "context": "32k"},
                {"id": "Qwen/Qwen2.5-7B-Instruct", "name": "Qwen 2.5 7B Instruct", "family": "Qwen", "context": "128k"},
                {"id": "microsoft/Phi-3.5-mini-instruct", "name": "Phi 3.5 Mini Instruct", "family": "Phi", "context": "128k"},
                {"id": "google/gemma-2-9b-it", "name": "Gemma 2 9B IT", "family": "Gemma", "context": "8k"},
                {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "name": "DeepSeek R1 Distill Qwen 7B", "family": "DeepSeek", "context": "64k"},
                {"id": "HuggingFaceTB/SmolLM3-3B", "name": "SmolLM3 3B", "family": "SmolLM", "vendor": "Hugging Face"},
            ],
            "speech_transcription": [
                {"id": "openai/whisper-base", "name": "Whisper Base", "size": "145MB"},
                {"id": "openai/whisper-small", "name": "Whisper Small", "size": "483MB"},
                {"id": "openai/whisper-large-v3-turbo", "name": "Whisper Large v3 Turbo", "size": "1.6GB"},
            ],
            "visual_detection": [
                {"id": "dima806/deepfake_vs_real_image_detection", "name": "ViT Deepfake Detector", "type": "ViT"},
                {"id": "umm-maybe/AI-image-detector", "name": "AI Image Detector", "type": "ResNet/ViT"},
                {"id": "google/vit-base-patch16-224", "name": "Google ViT Base", "type": "ViT"},
            ],
            "audio_detection": [
                {"id": "facebook/wav2vec2-base", "name": "Wav2Vec2 Base", "type": "Transformer"},
            ],
            "text_translation": [
                {"id": "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8", "name": "IndicTrans2 Indic-to-English ONNX INT8", "type": "ONNX INT8", "size": "320MB"},
                {"id": "hari31416/indictrans2-en-indic-dist-200M-ONNX-int8", "name": "IndicTrans2 English-to-Indic ONNX INT8", "type": "ONNX INT8", "size": "320MB"},
                {"id": "ai4bharat/indictrans2-indic-en-dist-200M", "name": "IndicTrans2 Indic-to-English Official Dist-200M", "type": "PyTorch Transformers", "size": "800MB"},
                {"id": "ai4bharat/indictrans2-en-indic-dist-200M", "name": "IndicTrans2 English-to-Indic Official Dist-200M", "type": "PyTorch Transformers", "size": "800MB"},
            ],
            "local": [
                {"id": "HuggingFaceTB/SmolLM3-3B", "name": "SmolLM3 3B", "size": "3B", "vendor": "Hugging Face"},
                {"id": "Zyphra/Zamba2-1.2B-instruct", "name": "Zamba2 1.2B Instruct", "size": "1.2B", "vendor": "Zyphra"},
                {"id": "openbmb/MiniCPM4-0.5B", "name": "MiniCPM4 0.5B", "size": "0.5B", "vendor": "OpenBMB"},
            ],
        },
    }


@app.get("/api/v1/settings/hf/browse")
def browse_hf_models(
    q: str = Query("", description="Search term for model name or organization"),
    category: str = Query("all", description="Category: all, llm, speech, vision, embeddings"),
    sort: str = Query("downloads", description="Sort by: downloads, likes, trending, updated"),
    limit: int = Query(24, ge=1, le=60, description="Max models to return"),
):
    """Searches and browses the live Hugging Face Hub catalog."""
    models = search_hf_hub(query=q, category=category, sort=sort, limit=limit)
    return {
        "status": "ok",
        "query": q,
        "category": category,
        "sort": sort,
        "models": models,
        "total": len(models),
    }


class HfPullRequest(BaseModel):
    model: str


@app.get("/api/v1/settings/hf/models")
def list_hf_models():
    """Downloaded models, tracked downloads and local runtime readiness."""
    return hf_models_snapshot()


@app.get("/api/v1/settings/hf/verify")
def verify_hf_token_endpoint(token: str | None = None):
    """Verifies Hugging Face Hub token validity and returns account details."""
    return verify_hf_token(token)


@app.post("/api/v1/settings/hf/pull", status_code=status.HTTP_202_ACCEPTED)
def pull_hf_model(req: HfPullRequest):
    """Starts a background download into the Hugging Face cache."""
    try:
        return {"status": "started", "pull": start_hf_pull(req.model)}
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc


@app.post("/api/v1/settings/hf/pulls/cancel")
def cancel_hf_model_pull(req: HfPullRequest):
    """Marks a download cancelled; files already fetched stay cached."""
    try:
        return {"status": "cancelled", "pull": cancel_hf_pull(req.model)}
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No download known for model '{req.model}'.",
        ) from exc


@app.delete("/api/v1/settings/hf/models")
def delete_hf_cached_model(model: str = Query(..., description="Repository id to remove")):
    """Deletes a downloaded repository from the local Hugging Face cache."""
    try:
        return {"status": "ok", **delete_hf_model(model)}
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{model} is not in the local cache.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc


def get_all_tools_telemetry() -> dict[str, Any]:
    """Real, run-backed status of the tools the pipeline executes.

    Engines (Ollama, the meta-learner) are configured under AI Engine and are
    deliberately not reported here. Every tool also carries the outcome of its
    last real run, so "ready" means the tool has worked, not just imported.
    """
    ffmpeg_info = get_ffmpeg_telemetry()
    ffmpeg_version = ffmpeg_info.get("version")
    if ffmpeg_version:
        ffmpeg_status = "ready"
    elif ffmpeg_info.get("path"):
        ffmpeg_status = "misconfigured"
    else:
        ffmpeg_status = "missing"

    ffmpeg_info.update(
        {
            "configured": bool(ffmpeg_info.get("path")),
            "status": ffmpeg_status,
            "message": (
                f"FFmpeg {ffmpeg_version} is executable."
                if ffmpeg_version
                else (
                    "FFmpeg was found but cannot run. Check the configured binary."
                    if ffmpeg_info.get("path")
                    else "FFmpeg was not found on this system."
                )
            ),
            "last_run": get_tool_health("ffmpeg"),
            "ffprobe_last_run": get_tool_health("ffprobe"),
        }
    )
    if ffmpeg_version and not ffmpeg_info.get("ffprobe_path"):
        ffmpeg_info["status"] = "misconfigured"
        ffmpeg_info["message"] = (
            "FFmpeg runs, but ffprobe is missing next to it; media metadata cannot be read."
        )

    # yt-dlp is a Python package. Importing it does not prove a download works, so
    # the reported state also includes the last real run recorded by the broker.
    try:
        import yt_dlp.version

        ytdlp_ver = yt_dlp.version.__version__
        ytdlp_available = True
    except Exception as e:
        ytdlp_ver = None
        ytdlp_available = False
        logger.debug(f"yt-dlp import check failed: {e}")

    # faster-whisper
    try:
        import faster_whisper

        whisper_ver = getattr(faster_whisper, "__version__", "installed")
        whisper_installed = True
    except Exception:
        whisper_ver = None
        whisper_installed = False

    model_valid = settings.asr_model in ASR_MODELS
    whisper_configured = whisper_installed and bool(settings.asr_enabled) and model_valid
    if not whisper_installed:
        whisper_status = "missing"
        whisper_message = "faster-whisper is not installed."
    elif not settings.asr_enabled:
        whisper_status = "disabled"
        whisper_message = "Local speech-to-text is turned off in Settings -> Analysis."
    elif not model_valid:
        whisper_status = "misconfigured"
        whisper_message = f"ASR model '{settings.asr_model}' is not supported."
    elif settings.asr_model == "auto":
        whisper_status = "ready"
        whisper_message = "faster-whisper ready (Auto: hardware-optimized)."
    else:
        whisper_status = "ready"
        whisper_message = f"faster-whisper ready with the {settings.asr_model} model."

    # Signal & CV Forensics (SciPy, Pillow, NumPy)
    try:
        import numpy
        import PIL
        import scipy

        cv_status = "ready"
        cv_details = {
            "scipy_version": getattr(scipy, "__version__", "unknown"),
            "pillow_version": getattr(PIL, "__version__", "unknown"),
            "numpy_version": getattr(numpy, "__version__", "unknown"),
            "frame_sample_count": settings.frame_sample_count,
        }

        # Report the optional learned vision stack honestly: torch/transformers
        # installed, model cached locally, or heuristics-only.
        vision_installed = False
        torch_version = None
        transformers_version = None
        try:
            import torch as _torch
            import transformers as _transformers

            torch_version = getattr(_torch, "__version__", "unknown")
            transformers_version = getattr(_transformers, "__version__", "unknown")
            vision_installed = True
        except Exception:
            pass

        model_id = settings.hf_visual_model
        model_cached = False
        try:
            hub = Path.home() / ".cache" / "huggingface" / "hub"
            prefix = "models--" + model_id.replace("/", "--")
            model_cached = hub.is_dir() and any(p.name.startswith(prefix) for p in hub.iterdir())
        except Exception:
            model_cached = False

        if not settings.hf_visual_enabled:
            vision_message = "Learned frame classifier is disabled; visual scoring uses frequency heuristics only."
        elif not vision_installed:
            vision_message = "torch/transformers are not installed; visual scoring uses frequency heuristics only."
        elif not model_cached:
            vision_message = f"{model_id} will download on the next scan (~330 MB)."
        else:
            vision_message = f"{model_id} is cached and ready for per-frame scoring."

        cv_details["vision_model"] = {
            "enabled": bool(settings.hf_visual_enabled),
            "installed": vision_installed,
            "model_id": model_id,
            "model_cached": model_cached,
            "torch_version": torch_version,
            "transformers_version": transformers_version,
            "mode": "hybrid_model" if vision_installed and model_cached else "heuristic",
            "message": vision_message,
        }
    except Exception as e:
        cv_status = "error"
        cv_details = {"error": str(e)}

    return {
        "ffmpeg": ffmpeg_info,
        "ytdlp": {
            "name": "yt-dlp Stream Broker",
            "available": ytdlp_available,
            "configured": ytdlp_available,
            "status": "ready" if ytdlp_available else "missing",
            "version": ytdlp_ver,
            "message": (
                f"yt-dlp {ytdlp_ver} is importable."
                if ytdlp_available
                else "yt-dlp is not installed; remote URLs cannot be ingested."
            ),
            "max_duration_seconds": settings.max_video_duration_seconds,
            "max_download_size_mb": settings.max_download_size_mb,
            "has_youtube_api_key": bool(settings.youtube_api_key),
            "last_run": get_tool_health("ytdlp"),
            "capabilities": [
                "Universal Media Ingestion (YouTube, X/Twitter, TikTok, Instagram, Reddit, Vimeo)",
                "Adaptive Stream Resolution Selection",
                "Metadata & Subtitle Extraction",
            ],
        },
        "whisper": {
            "name": "faster-whisper Acoustic Transcriber",
            "available": whisper_installed,
            "configured": whisper_configured,
            "status": whisper_status,
            "version": whisper_ver,
            "message": whisper_message,
            "asr_enabled": settings.asr_enabled,
            "asr_model": settings.asr_model,
            "compute_type": settings.asr_compute_type,
            "device": settings.device,
            "available_models": ASR_MODELS,
            "last_run": get_tool_health("whisper"),
            "capabilities": [
                "Timestamped Speech Recognition",
                "Spoken Fact and Claim Mining",
                "Multi-lingual Voice Transcription",
            ],
        },
        "cv_forensics": {
            "name": "Signal & Visual Forensics (ELA & SSIM)",
            "available": cv_status == "ready",
            "configured": cv_status == "ready",
            "status": cv_status,
            "last_run": get_tool_health("cv_forensics"),
            **cv_details,
            "capabilities": [
                "Hugging Face Swin AI-frame Classifier (per-frame)",
                "Error Level Analysis (JPEG Compression Discrepancies)",
                "FFT Periodic-Peak and Oversmoothing Detection",
                "Structural Similarity (SSIM) Frame Splicing Detection",
                "16kHz Mel-Frequency STFT Spectral Inversion",
            ],
        },
        "translation": {
            "name": "Multilingual Text Translator",
            "available": True,
            "configured": bool(settings.translation_enabled),
            "status": "ready" if settings.translation_enabled else "disabled",
            "version": "Google Translate API",
            "message": f"Translation active ({settings.translation_provider} -> {settings.translation_target_language})",
            "provider": settings.translation_provider,
            "target_language": settings.translation_target_language,
            "auto_fallback": settings.translation_auto_fallback,
            "fallback_provider": settings.translation_fallback_provider,
            "last_run": get_tool_health("translation"),
            "capabilities": [
                "Real-time Multilingual Speech Normalization",
                "Google Translate API Fallback Bridge",
                "English-Standardized Claim Verification Context",
                "Indic Language Translation (Hindi, Bengali, Tamil, etc.)",
            ],
        },
    }


class FFmpegConfigRequest(BaseModel):
    ffmpeg_path: str


@app.get("/api/v1/system/tools")
def get_system_tools():
    """Returns real-time status, versions, configurations, and paths of all platform tools."""
    return get_all_tools_telemetry()


@app.get("/api/v1/system/logs")
def get_system_logs(
    level: str = Query(default="DEBUG", description="Minimum log level"),
    q: str = Query(default="", description="Case-insensitive text filter"),
    since_id: int = Query(default=0, ge=0, description="Only records newer than this id"),
    limit: int = Query(default=500, ge=1, le=1500),
):
    """Returns captured runtime log records for the developer log viewer."""
    return get_logs(level=level, search=q, since_id=since_id, limit=limit)


@app.delete("/api/v1/system/logs")
def clear_system_logs():
    """Empties the in-memory runtime log buffer."""
    clear_logs()
    return {"status": "ok", "message": "Runtime log buffer cleared."}


@app.post("/api/v1/settings/tools/ffmpeg")
def configure_ffmpeg(req: FFmpegConfigRequest):
    """Validates and persists a custom path for the FFmpeg executable."""
    candidate = req.ffmpeg_path.strip()
    if not candidate:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="FFmpeg path cannot be empty.",
        )

    is_valid, resolved, message = test_ffmpeg_path(candidate)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid FFmpeg path: {message}",
        )

    save_tools_settings(ffmpeg_path=resolved)
    reset_ffmpeg_cache()
    from credo.utils.ffmpeg import ensure_ffmpeg_in_path

    ensure_ffmpeg_in_path()

    return {
        "ok": True,
        "message": f"FFmpeg configured successfully ({message}).",
        "telemetry": get_ffmpeg_telemetry(),
    }


@app.delete("/api/v1/settings/tools/ffmpeg")
def reset_ffmpeg_configuration():
    """Removes the custom FFmpeg path and reverts to auto-detection."""
    save_tools_settings(ffmpeg_path="")
    reset_ffmpeg_cache()
    from credo.utils.ffmpeg import ensure_ffmpeg_in_path

    ensure_ffmpeg_in_path()

    return {
        "ok": True,
        "message": "Reverted FFmpeg configuration to automatic discovery.",
        "telemetry": get_ffmpeg_telemetry(),
    }


@app.post("/api/v1/system/tools/ffmpeg/install")
def install_ffmpeg_route():
    """Executes the portable FFmpeg installer script."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    installer_script = repo_root / "scripts" / "install_ffmpeg.py"
    if not installer_script.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Installer script not found at {installer_script}",
        )

    python_bin = sys.executable
    try:
        proc = subprocess.run(
            [python_bin, str(installer_script)],
            capture_output=True,
            text=True,
            timeout=180,
            cwd=str(repo_root),
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"FFmpeg installer failed: {err}",
            )

        reset_ffmpeg_cache()
        from credo.utils.ffmpeg import ensure_ffmpeg_in_path

        ensure_ffmpeg_in_path()

        return {
            "ok": True,
            "message": "Portable FFmpeg downloaded and installed successfully.",
            "telemetry": get_ffmpeg_telemetry(),
        }
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="FFmpeg installer timed out.",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error installing FFmpeg: {e}",
        )


@app.get("/api/v1/system/weights")
def get_neural_weights_status():
    """Inspects existence and cryptographic SHA-256 integrity of all neural weights."""
    from credo.utils.weights_manager import inspect_all_weights

    report = inspect_all_weights()
    all_valid = all(v.get("valid", False) for v in report.values())
    missing = [k for k, v in report.items() if not v.get("valid")]
    return {
        "ok": True,
        "all_valid": all_valid,
        "weights": report,
        "missing": missing,
        "total_count": len(report),
        "valid_count": sum(1 for v in report.values() if v.get("valid")),
    }


@app.post("/api/v1/system/weights/download")
def download_neural_weights():
    """Downloads missing or corrupted neural model weights from verified mirror."""
    from credo.utils.weights_manager import download_weight_file, inspect_all_weights

    report = inspect_all_weights()
    missing = [k for k, v in report.items() if not v.get("valid")]
    downloaded = []
    failed = []

    for key in missing:
        ok, res = download_weight_file(key)
        if ok:
            downloaded.append(key)
        else:
            failed.append({"key": key, "error": str(res)})

    updated_report = inspect_all_weights()
    all_valid = all(v.get("valid", False) for v in updated_report.values())

    return {
        "ok": len(failed) == 0,
        "all_valid": all_valid,
        "downloaded": downloaded,
        "failed": failed,
        "weights": updated_report,
    }


class DependencyUpdateRequest(BaseModel):
    id: str = "all"


@app.get("/api/v1/system/updates")
def get_system_updates(refresh: bool = False):
    """Returns the multi-origin dependency audit and available updates."""
    from credo.system.updates import check_dependencies
    return check_dependencies(force_refresh=refresh)


@app.post("/api/v1/system/updates/check")
def check_system_updates_fresh():
    """Forces a fresh online check against PyPI, binary sources, and daemons."""
    from credo.system.updates import check_dependencies
    return check_dependencies(force_refresh=True)


@app.post("/api/v1/system/updates/apply", status_code=status.HTTP_202_ACCEPTED)
def apply_system_update(req: DependencyUpdateRequest):
    """Queues a user-selected component update or full system upgrade."""
    from credo.system.updates import apply_dependency_update
    try:
        return apply_dependency_update(req.id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Update failed to start: {exc}",
        )


@app.get("/api/v1/system/updates/tasks")
def get_system_update_tasks():
    """Returns the live progress and logs of background component installations."""
    from credo.system.updates import get_update_tasks
    return get_update_tasks()


SECRET_KEY_META: dict[str, dict[str, str]] = {
    "openai_api_key": {
        "label": "OpenAI",
        "used_by": "Cloud LLM verification, model listing, and OpenAI Whisper transcription.",
        "docs_url": "https://platform.openai.com/api-keys",
    },
    "anthropic_api_key": {
        "label": "Anthropic",
        "used_by": "Cloud LLM verification and model listing.",
        "docs_url": "https://console.anthropic.com/settings/keys",
    },
    "huggingface_api_key": {
        "label": "Hugging Face Access Token",
        "used_by": "Accessing gated models (e.g. Llama, Gemma), private repositories, and higher Hugging Face Hub download & search rate limits.",
        "docs_url": "https://huggingface.co/settings/tokens",
    },
    "youtube_api_key": {
        "label": "YouTube Data API v3",
        "used_by": "Optional published timestamp, view counts, category and channel identity for YouTube ingestion.",
        "docs_url": "https://console.cloud.google.com/apis/credentials",
    },
    "fact_check_api_key": {
        "label": "Google Fact Check Tools",
        "used_by": "Optional ClaimReview evidence prepended to claim verification.",
        "docs_url": "https://developers.google.com/fact-check/tools/api",
    },
    "google_translate_api_key": {
        "label": "Google Cloud Translation API",
        "used_by": "Optional Google Cloud Translation API key for multilingual speech transcript normalization.",
        "docs_url": "https://cloud.google.com/translate/docs/setup",
    },
}


class SecretUpdateRequest(BaseModel):
    value: str


def _secret_entry(name: str) -> dict[str, Any]:
    """Reports configured state without ever returning the credential itself."""
    saved = load_persisted_secrets()
    effective = getattr(settings, name, None) or ""
    meta = SECRET_KEY_META.get(
        name,
        {
            "label": name.replace("_", " ").title(),
            "used_by": "External service integration.",
            "docs_url": "",
        },
    )

    if name in saved:
        source = "settings"
        preview = f"••••{saved[name][-4:]}" if len(saved[name]) >= 8 else "••••"
    elif effective:
        source = "environment"
        preview = None
    else:
        source = "none"
        preview = None

    return {
        "name": name,
        "label": meta["label"],
        "used_by": meta["used_by"],
        "docs_url": meta["docs_url"],
        "configured": bool(effective),
        "source": source,
        "preview": preview,
    }


@app.get("/api/v1/settings/secrets")
def list_secrets():
    """Lists provider credential state; values never leave the server."""
    return {
        "keys": [_secret_entry(name) for name in SECRET_KEY_NAMES],
        "storage": str(secrets_settings_path()),
    }


@app.put("/api/v1/settings/secrets/{name}")
def update_secret(name: str, req: SecretUpdateRequest):
    """Saves one provider credential and applies it to subsequent scans."""
    if name not in SECRET_KEY_NAMES:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown credential '{name}'.",
        )

    cleaned = req.value.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Credential value cannot be empty; use DELETE to forget a key.",
        )
    if len(cleaned) > 512 or any(ch in cleaned for ch in "\r\n\t"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Credential values must be a single line of at most 512 characters.",
        )

    save_secret(name, cleaned)
    return {
        "status": "ok",
        "message": f"{SECRET_KEY_META[name]['label']} credential saved.",
        "keys": [_secret_entry(n) for n in SECRET_KEY_NAMES],
    }


@app.delete("/api/v1/settings/secrets/{name}")
def delete_secret(name: str):
    """Forgets a dashboard-saved credential, restoring the .env value if present."""
    if name not in SECRET_KEY_NAMES:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown credential '{name}'.",
        )

    save_secret(name, None)
    return {
        "status": "ok",
        "message": f"{SECRET_KEY_META[name]['label']} credential forgotten.",
        "keys": [_secret_entry(n) for n in SECRET_KEY_NAMES],
    }


class LLMSettingsRequest(BaseModel):
    provider: str
    model: Optional[str] = None
    base_url: Optional[str] = None


@app.get("/api/v1/settings/llm")
def get_llm_settings():
    """Returns active LLM configuration and available providers."""
    return {
        "active_provider": getattr(settings, "llm_provider", "ollama"),
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": getattr(settings, "ollama_model", "auto"),
        "has_openai_key": bool(getattr(settings, "openai_api_key", None)),
        "has_anthropic_key": bool(getattr(settings, "anthropic_api_key", None)),
        "has_huggingface_token": bool(getattr(settings, "huggingface_api_key", None)),
        "available_providers": [
            {"id": "ollama", "name": "Ollama (Local LLM)", "type": "local"},
            {"id": "offline", "name": "Offline Rule Heuristics", "type": "offline"},
            {"id": "openai", "name": "OpenAI (GPT-4o)", "type": "cloud"},
            {"id": "anthropic", "name": "Anthropic (Claude)", "type": "cloud"},
        ],
    }


@app.post("/api/v1/settings/llm")
def update_llm_settings(req: LLMSettingsRequest):
    """Persists non-secret engine defaults so restarts and API clients follow the UI choice."""
    if req.provider not in LLM_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported provider '{req.provider}'.",
        )

    save_llm_settings(req.provider, req.model, req.base_url)
    return {**get_llm_settings(), "status": "ok", "message": "Engine defaults saved."}


@app.post("/api/v1/settings/llm/test")
def test_llm_connection(req: LLMTestRequest):
    """Pings the target LLM provider to verify endpoint connectivity and measure latency."""
    start_t = time.perf_counter()
    prov = (req.provider or "ollama").lower()

    if prov == "offline":
        return {
            "status": "ok",
            "provider": "offline",
            "latency_ms": 0.5,
            "message": "Deterministic offline heuristic engine ready.",
        }

    if prov == "ollama":
        base_url = (req.base_url or settings.ollama_base_url).rstrip("/")
        try:
            resp = requests.get(f"{base_url}/api/tags", timeout=3)
            latency = round((time.perf_counter() - start_t) * 1000, 1)
            if resp.status_code == 200:
                models = [m.get("name") for m in resp.json().get("models", [])]
                return {
                    "status": "ok",
                    "provider": "ollama",
                    "latency_ms": latency,
                    "models_found": len(models),
                    "models": models,
                    "message": f"Connected to Ollama ({len(models)} local models found).",
                }
            return {
                "status": "error",
                "provider": "ollama",
                "latency_ms": latency,
                "message": f"Ollama returned HTTP {resp.status_code}.",
            }
        except requests.exceptions.ConnectionError:
            return {
                "status": "error",
                "provider": "ollama",
                "suggest_offline": True,
                "latency_ms": round((time.perf_counter() - start_t) * 1000, 1),
                "message": f"Ollama service is not running at {base_url}. Start Ollama ('ollama serve') or switch to Offline Heuristics (built-in, no setup required).",
            }
        except Exception as e:
            return {
                "status": "error",
                "provider": "ollama",
                "suggest_offline": True,
                "latency_ms": round((time.perf_counter() - start_t) * 1000, 1),
                "message": f"Ollama error: {e!s}. Switch to Offline Heuristics for instant local scanning.",
            }

    if prov in ("openai", "custom_openai"):
        if not req.api_key and not getattr(settings, "openai_api_key", None):
            return {"status": "error", "provider": "openai", "message": "API key required."}
        try:
            client = create_llm_client(
                provider="openai",
                model=req.model or "gpt-4o-mini",
                base_url=req.base_url,
                api_key=req.api_key,
            )
            client.verify_claim("Health probe", "Test", {})
            latency = round((time.perf_counter() - start_t) * 1000, 1)
            return {
                "status": "ok",
                "provider": "openai",
                "latency_ms": latency,
                "message": "OpenAI claim verification API verified.",
            }
        except Exception as e:
            return {
                "status": "error",
                "provider": "openai",
                "latency_ms": round((time.perf_counter() - start_t) * 1000, 1),
                "message": f"OpenAI check failed: {e!s}",
            }

    if prov == "anthropic":
        if not req.api_key and not getattr(settings, "anthropic_api_key", None):
            return {"status": "error", "provider": "anthropic", "message": "API key required."}
        try:
            client = create_llm_client(
                provider="anthropic",
                model=req.model or "claude-3-5-sonnet-20241022",
                api_key=req.api_key,
            )
            client.verify_claim("Health probe", "Test", {})
            latency = round((time.perf_counter() - start_t) * 1000, 1)
            return {
                "status": "ok",
                "provider": "anthropic",
                "latency_ms": latency,
                "message": "Anthropic API verified.",
            }
        except Exception as e:
            return {
                "status": "error",
                "provider": "anthropic",
                "latency_ms": round((time.perf_counter() - start_t) * 1000, 1),
                "message": f"Anthropic check failed: {e!s}",
            }

    return {"status": "error", "provider": req.provider, "message": "Unknown provider."}


@app.post("/api/v1/settings/provider/models")
def list_provider_models(req: ProviderModelsRequest):
    """Lists the models a cloud provider's own API reports for the supplied key."""
    prov = (req.provider or "").lower()

    if prov == "anthropic":
        key = req.api_key or settings.anthropic_api_key
        if not key:
            return {
                "status": "error",
                "provider": "anthropic",
                "models": [],
                "message": "API key required to list Anthropic models.",
            }
        try:
            resp = requests.get(
                "https://api.anthropic.com/v1/models",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                params={"limit": 100},
                timeout=10,
            )
            if resp.status_code != 200:
                return {
                    "status": "error",
                    "provider": "anthropic",
                    "models": [],
                    "message": f"Anthropic returned HTTP {resp.status_code}.",
                }
            models = [m["id"] for m in resp.json().get("data", []) if m.get("id")]
            return {
                "status": "ok",
                "provider": "anthropic",
                "models": sorted(models, reverse=True),
                "message": f"{len(models)} models reported by Anthropic.",
            }
        except Exception as e:
            return {
                "status": "error",
                "provider": "anthropic",
                "models": [],
                "message": f"Could not list Anthropic models: {e!s}",
            }

    if prov in ("openai", "custom_openai"):
        key = req.api_key or settings.openai_api_key
        if not key:
            return {
                "status": "error",
                "provider": "openai",
                "models": [],
                "message": "API key required to list OpenAI models.",
            }
        base_url = (req.base_url or "https://api.openai.com/v1").rstrip("/")
        try:
            resp = requests.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {key}"},
                timeout=10,
            )
            if resp.status_code != 200:
                return {
                    "status": "error",
                    "provider": "openai",
                    "models": [],
                    "message": f"OpenAI returned HTTP {resp.status_code}.",
                }
            ids = [m["id"] for m in resp.json().get("data", []) if m.get("id")]
            chat_models = [m for m in ids if re.match(r"^(gpt-|o1|o3|o4|chatgpt-)", m)]
            models = sorted(chat_models or ids, reverse=True)
            return {
                "status": "ok",
                "provider": "openai",
                "models": models,
                "message": f"{len(models)} chat models reported by OpenAI.",
            }
        except Exception as e:
            return {
                "status": "error",
                "provider": "openai",
                "models": [],
                "message": f"Could not list OpenAI models: {e!s}",
            }

    return {
        "status": "error",
        "provider": req.provider,
        "models": [],
        "message": "Unknown provider.",
    }


@app.get("/api/v1/settings/ollama/models")
def list_ollama_models(base_url: str = Query(default="http://127.0.0.1:11434")):
    """Queries local Ollama endpoint to return list of installed model names."""
    try:
        clean_url = base_url.rstrip("/")
        resp = requests.get(f"{clean_url}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m.get("name") for m in resp.json().get("models", [])]
            return {"status": "ok", "models": models}
        return {"status": "error", "models": [], "message": f"Status {resp.status_code}"}
    except Exception as e:
        return {"status": "error", "models": [], "message": str(e)}


@app.delete("/api/v1/settings/ollama/models/{model_name:path}")
def delete_ollama_model(model_name: str, base_url: str = Query(default="http://127.0.0.1:11434")):
    """Removes an installed model from the local Ollama store to free disk space."""
    clean_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
    name = model_name.strip()
    if not name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="A model name is required.",
        )

    try:
        resp = requests.delete(f"{clean_url}/api/delete", json={"model": name}, timeout=20)
    except Exception as e:
        return {"status": "error", "model": name, "message": f"Could not reach Ollama: {e!s}"}

    if resp.status_code in (200, 204):
        return {"status": "ok", "model": name, "message": f"Removed {name} from disk."}

    try:
        detail = resp.json().get("error") or ""
    except Exception:
        detail = resp.text[:200]
    return {
        "status": "error",
        "model": name,
        "message": detail or f"Ollama returned HTTP {resp.status_code}.",
    }


@app.get("/api/v1/settings/ollama/status")
async def get_ollama_status(base_url: str = Query(default="http://127.0.0.1:11434")):
    """Reports whether the local Ollama daemon is reachable, its version, and installed model names.

    This is the single probe the UI needs to distinguish "Ollama is ready" from
    "Ollama is not running or not installed", which the connectivity test alone cannot tell apart.
    """
    clean_url = (base_url or "http://127.0.0.1:11434").rstrip("/")

    def _probe():
        try:
            version_resp = requests.get(f"{clean_url}/api/version", timeout=(1.5, 2.0))
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            return {
                "status": "stopped",
                "running": False,
                "base_url": clean_url,
                "version": None,
                "models": [],
                "model_count": 0,
                "message": (
                    "Ollama is not reachable. Start it with 'ollama serve' (or launch the Ollama "
                    "desktop app). If it is not installed yet, get it from https://ollama.com/download."
                ),
            }
        except Exception as e:
            return {
                "status": "error",
                "running": False,
                "base_url": clean_url,
                "version": None,
                "models": [],
                "model_count": 0,
                "message": f"Ollama probe failed: {e!s}",
            }

        version = None
        if version_resp.status_code == 200:
            try:
                version = version_resp.json().get("version")
            except Exception:
                version = None

        models: List[str] = []
        try:
            tags_resp = requests.get(f"{clean_url}/api/tags", timeout=(1.5, 2.0))
            if tags_resp.status_code == 200:
                models = [
                    m.get("name") for m in tags_resp.json().get("models", []) if m.get("name")
                ]
        except Exception as e:
            logger.warning(f"Could not list installed Ollama models: {e}")

        return {
            "status": "running",
            "running": True,
            "base_url": clean_url,
            "version": version,
            "models": models,
            "model_count": len(models),
            "message": f"Ollama {version or ''} is running with {len(models)} model(s) installed.".strip(),
        }

    return await asyncio.to_thread(_probe)


# --- Ollama daemon lifecycle ------------------------------------------------
def _ollama_binary() -> Optional[str]:
    """Locates the ollama executable, including the default Windows/macOS install paths.

    The API process often runs from a virtualenv whose PATH omits the Ollama install
    directory, so guessing the usual locations matters more than PATH lookup alone.
    """
    override = os.environ.get("OLLAMA_BIN")
    if override and Path(override).exists():
        return override

    found = shutil.which("ollama")
    if found:
        return found

    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Ollama" / "ollama.exe",
        Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        Path("/usr/local/bin/ollama"),
        Path("/usr/bin/ollama"),
        Path("/opt/homebrew/bin/ollama"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _ollama_version(base_url: str, timeout: float = 2.0) -> Optional[str]:
    """Returns the daemon version when it answers, else None."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/version", timeout=timeout)
    except requests.exceptions.RequestException:
        return None
    if resp.status_code != 200:
        return None
    try:
        return resp.json().get("version") or ""
    except Exception:
        return ""


@app.post("/api/v1/system/ollama/start", status_code=status.HTTP_200_OK)
def start_ollama_daemon(req: OllamaStartRequest):
    """Starts the local Ollama daemon when it is installed but not running.

    Ollama is a separate program from Credo, so recovering it means spawning its own
    `serve` process instead of switching Credo's inference backend.
    """
    clean_url = (req.base_url or settings.ollama_base_url).rstrip("/")

    version = _ollama_version(clean_url)
    if version is not None:
        return {
            "status": "already_running",
            "running": True,
            "base_url": clean_url,
            "version": version or None,
            "message": "Ollama was already running.",
        }

    binary = _ollama_binary()
    if not binary:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "The ollama executable was not found. Install it from "
                "https://ollama.com/download, or set OLLAMA_BIN to its full path."
            ),
        )

    try:
        kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
            "cwd": str(Path.home()),
        }
        if sys.platform == "win32":
            # Detach from the API process tree so the daemon survives a backend restart.
            kwargs["creationflags"] = (
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen([binary, "serve"], **kwargs)
    except Exception as e:
        logger.exception("Failed to launch the Ollama daemon")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not launch '{binary} serve': {e!s}",
        )

    deadline = time.time() + max(3.0, min(req.timeout_s, 120.0))
    while time.time() < deadline:
        version = _ollama_version(clean_url)
        if version is not None:
            return {
                "status": "started",
                "running": True,
                "base_url": clean_url,
                "version": version or None,
                "message": f"Ollama {version or ''} started.".strip(),
            }
        time.sleep(1.0)

    return {
        "status": "timeout",
        "running": False,
        "base_url": clean_url,
        "version": None,
        "message": (
            f"Launched '{binary} serve' but it did not answer at {clean_url} within "
            f"{int(req.timeout_s)}s. Check the Ollama log for a startup error."
        ),
    }


@app.post("/api/v1/system/ollama/restart", status_code=status.HTTP_200_OK)
def restart_ollama_daemon(req: OllamaStartRequest):
    """Restarts the local Ollama daemon by terminating existing processes and re-spawning."""
    clean_url = (req.base_url or settings.ollama_base_url).rstrip("/")

    binary = _ollama_binary()
    if not binary:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "The ollama executable was not found. Install it from "
                "https://ollama.com/download, or set OLLAMA_BIN to its full path."
            ),
        )

    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/IM", "ollama.exe", "/T"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        else:
            subprocess.run(
                ["pkill", "-f", "ollama serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
    except Exception as e:
        logger.debug(f"Process termination note: {e}")

    wait_dead = time.time() + 5.0
    while time.time() < wait_dead:
        if _ollama_version(clean_url) is None:
            break
        time.sleep(0.4)

    try:
        kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
            "cwd": str(Path.home()),
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen([binary, "serve"], **kwargs)
    except Exception as e:
        logger.exception("Failed to re-launch Ollama daemon")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not re-launch '{binary} serve': {e!s}",
        )

    deadline = time.time() + max(5.0, min(req.timeout_s, 60.0))
    while time.time() < deadline:
        version = _ollama_version(clean_url)
        if version is not None:
            return {
                "status": "restarted",
                "running": True,
                "base_url": clean_url,
                "version": version or None,
                "message": f"Ollama {version or ''} restarted successfully.".strip(),
            }
        time.sleep(0.8)

    return {
        "status": "timeout",
        "running": False,
        "base_url": clean_url,
        "version": None,
        "message": (
            f"Restarted '{binary} serve' but it did not answer at {clean_url} within "
            f"{int(req.timeout_s)}s."
        ),
    }


# --- Ollama model downloads -------------------------------------------------
# Pulls run in a background thread and publish into this registry, so the UI can keep
# showing download status after the browser navigates away or reloads the page.
_pull_lock = threading.Lock()
_pulls: Dict[str, Dict[str, Any]] = {}

_LIBRARY_URL = "https://ollama.com/library"
_LIBRARY_LINK_RE = re.compile(r'href="/library/([A-Za-z0-9._-]+)"')
_LIBRARY_TTL_SECONDS = 1800
_library_cache: Dict[str, Any] = {"fetched_at": 0.0, "models": []}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _update_pull(model: str, **fields: Any) -> None:
    with _pull_lock:
        entry = _pulls.setdefault(model, {"model": model, "started_at": _now_iso()})
        entry.update(fields)
        entry["updated_at"] = _now_iso()


def _run_ollama_pull(model_name: str, base_url: str) -> None:
    """Downloads one model from Ollama, recording streamed progress as it goes."""
    try:
        with requests.post(
            f"{base_url}/api/pull",
            json={"model": model_name, "stream": True},
            stream=True,
            timeout=(10, None),
        ) as resp:
            if resp.status_code != 200:
                _update_pull(
                    model_name,
                    state="error",
                    percent=None,
                    message=f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}",
                )
                return

            # Decode explicitly: iter_lines(decode_unicode=True) raises
            # "can't concat str to bytes" on some requests/urllib3 versions.
            for raw_line in resp.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue

                # Serve cancellation without holding the lock across the update.
                with _pull_lock:
                    cancel_requested = bool(_pulls.get(model_name, {}).get("cancel_requested"))
                if cancel_requested:
                    _update_pull(
                        model_name,
                        state="cancelled",
                        status="cancelled",
                        percent=None,
                        message="Download cancelled.",
                    )
                    return

                try:
                    event = json.loads(raw_line.decode("utf-8", errors="replace"))
                except Exception:
                    continue

                if event.get("error"):
                    _update_pull(
                        model_name, state="error", percent=None, message=str(event["error"])
                    )
                    return
                if event.get("status") == "success":
                    _update_pull(
                        model_name,
                        state="success",
                        status="success",
                        percent=100,
                        message=None,
                    )
                    return

                total = event.get("total") or 0
                completed = event.get("completed") or 0
                _update_pull(
                    model_name,
                    state="pulling",
                    status=event.get("status", "downloading"),
                    completed=completed,
                    total=total,
                    percent=round(completed / total * 100) if total else None,
                )

        _update_pull(
            model_name,
            state="error",
            percent=None,
            message="Download ended unexpectedly. Check the Ollama log, then retry.",
        )
    except requests.exceptions.ConnectionError:
        _update_pull(
            model_name,
            state="error",
            percent=None,
            message="Ollama is not reachable. Start it, then retry the download.",
        )
    except Exception as e:
        _update_pull(
            model_name, state="error", percent=None, message=f"Model download failed: {e!s}"
        )


@app.post("/api/v1/settings/ollama/pull", status_code=status.HTTP_202_ACCEPTED)
def pull_ollama_model(req: OllamaPullRequest):
    """Starts a model download in the background.

    Progress is deliberately not tied to this response: poll
    GET /api/v1/settings/ollama/pulls to observe the download, which keeps reporting
    even after the browser navigates away or reloads mid-transfer.
    """
    model_name = (req.model or "").strip()
    if not model_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="A model name is required."
        )

    clean_url = (req.base_url or settings.ollama_base_url).rstrip("/")

    with _pull_lock:
        existing = _pulls.get(model_name)
        if existing and existing.get("state") == "pulling":
            return {
                "status": "already_running",
                "model": model_name,
                "pull": dict(existing),
            }

    _update_pull(
        model_name,
        state="pulling",
        status="starting…",
        percent=None,
        completed=0,
        total=0,
        message=None,
    )
    threading.Thread(target=_run_ollama_pull, args=(model_name, clean_url), daemon=True).start()

    with _pull_lock:
        pull = dict(_pulls.get(model_name, {}))

    return {"status": "started", "model": model_name, "pull": pull}


@app.get("/api/v1/settings/ollama/pulls")
def list_ollama_pulls():
    """Reports every model download this backend has started, active and recently finished."""
    with _pull_lock:
        pulls = [dict(p) for p in _pulls.values()]
    pulls.sort(key=lambda p: p.get("updated_at") or "", reverse=True)
    return {
        "pulls": pulls,
        "active": sum(1 for p in pulls if p.get("state") == "pulling"),
    }


@app.post("/api/v1/settings/ollama/pulls/{model_name:path}/cancel")
def cancel_ollama_pull(model_name: str):
    """Requests cancellation of an in-flight download; the worker stops at the next chunk."""
    with _pull_lock:
        entry = _pulls.get(model_name)
        if not entry:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No download known for model '{model_name}'.",
            )
        if entry.get("state") != "pulling":
            return {"status": "not_running", "model": model_name, "pull": dict(entry)}
        entry["cancel_requested"] = True
        entry["updated_at"] = _now_iso()
        pull = dict(entry)
    return {"status": "cancelling", "model": model_name, "pull": pull}


@app.get("/api/v1/settings/ollama/catalog")
def get_ollama_catalog(
    q: str = Query(default="", description="Case-insensitive substring filter"),
    limit: int = Query(default=40, ge=1, le=500),
):
    """Lists real models from the public Ollama library, briefly cached.

    Ollama publishes no official catalog API, so this reads the library index page and
    falls back to the last cached result (or an explanatory message) when unreachable.
    """
    now = time.time()
    models: List[str] = _library_cache["models"]
    error: Optional[str] = None

    if not models or (now - _library_cache["fetched_at"]) > _LIBRARY_TTL_SECONDS:
        try:
            resp = requests.get(_LIBRARY_URL, timeout=10, headers={"User-Agent": "credo-forensics"})
            if resp.status_code == 200:
                found = sorted(set(_LIBRARY_LINK_RE.findall(resp.text)))
                if found:
                    models = found
                    _library_cache["models"] = found
                    _library_cache["fetched_at"] = now
            else:
                error = f"ollama.com returned HTTP {resp.status_code}."
        except Exception as e:
            error = f"Could not reach ollama.com: {e!s}"

    query = q.strip().lower()
    matched = [m for m in models if query in m.lower()] if query else list(models)

    return {
        "status": "ok" if models else "error",
        "models": matched[:limit],
        "matched": len(matched),
        "library_size": len(models),
        "source": _LIBRARY_URL,
        "message": error or f"{len(matched)} of {len(models)} library models match.",
    }


class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/v1/auth/token")
def login_for_token(req: LoginRequest):
    """Issues JWT bearer token for client sessions."""
    from credo.api.auth import create_jwt_token

    if req.username and req.password:
        role = "admin" if req.username.lower() in ("admin", "root") else "analyst"
        token = create_jwt_token({"sub": req.username, "role": role})
        return {
            "access_token": token,
            "token_type": "bearer",
            "role": role,
            "username": req.username,
        }
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST, detail="Username and password required"
    )


@app.get("/api/v1/database/jobs")
def list_persisted_jobs(limit: int = 50):
    """Lists persistent historical job runs from the database."""
    from credo.api.database import get_db_manager

    return get_db_manager().list_jobs(limit=limit)


@app.get("/api/v1/database/audits")
def list_system_audits(limit: int = 100):
    """Lists tamper-evident system audit log entries."""
    from credo.api.database import get_db_manager

    return get_db_manager().list_audits(limit=limit)


content_lake_path = Path(settings.content_lake_dir)
content_lake_path.mkdir(parents=True, exist_ok=True)
app.mount("/lake", StaticFiles(directory=str(content_lake_path)), name="lake")

frontend_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if frontend_dist.exists() and frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")



