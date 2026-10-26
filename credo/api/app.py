"""FastAPI REST application for asynchronous and synchronous video verification,
real-time SSE job streaming, media serving, and model configuration.
"""

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional
import uuid

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl
import requests

from credo import __version__
from credo.api.jobs import JobManager
from credo.config import settings
from credo.detectors.llm_client import create_llm_client
from credo.orchestrator import CredoPipeline
from credo.schemas import TrustScoreCard

logger = logging.getLogger(__name__)

pipeline = CredoPipeline()
job_manager = JobManager(pipeline=pipeline)

app = FastAPI(
    title="Credo Multimodal Verification API",
    description="Automated social media video credibility and forensic analysis API.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="source_url must not be empty.")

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
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")
    return job.to_dict()


@app.get("/api/v1/jobs/{job_id}/stream")
async def stream_job_progress(job_id: str):
    """Server-Sent Events (SSE) streaming real-time forensic pipeline progress."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")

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
            summaries.append({
                "video_id": data.get("video_id"),
                "source_url": data.get("source_url"),
                "platform": data.get("platform", "unknown"),
                "credibility_score": data.get("credibility_score"),
                "verdict": data.get("verdict"),
                "confidence_level": data.get("confidence_level"),
                "generated_at": data.get("generated_at"),
            })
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

    lake_dir = Path(settings.content_lake_dir)
    if lake_dir.exists():
        for item in lake_dir.iterdir():
            if item.is_dir() and (item.name.startswith("vid_") or item.name == "uploads"):
                try:
                    shutil.rmtree(item, ignore_errors=True)
                except Exception as e:
                    logger.warning(f"Could not remove lake folder {item.name}: {e}")

    try:
        from credo.api.jobs import job_manager
        job_manager.jobs.clear()
    except Exception:
        pass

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

    lake_folder = Path(settings.content_lake_dir) / video_id
    if lake_folder.exists() and lake_folder.is_dir():
        shutil.rmtree(lake_folder, ignore_errors=True)

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{video_id}' not found.",
        )

    return {"status": "ok", "deleted_video_id": video_id}


@app.get("/api/v1/system/status")
def get_system_status(response: Response):
    """Returns real storage statistics, engine status, and cache size."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    reports_dir = Path(settings.reports_dir)
    reports_count = len(list(reports_dir.glob("report_*.json"))) if reports_dir.exists() else 0

    lake_dir = Path(settings.content_lake_dir)
    lake_size_bytes = 0
    lake_folders_count = 0
    if lake_dir.exists():
        for p in lake_dir.rglob("*"):
            try:
                if p.is_file():
                    lake_size_bytes += p.stat().st_size
                elif p.is_dir() and p.name.startswith("vid_"):
                    lake_folders_count += 1
            except Exception:
                pass

    import shutil
    has_ffmpeg = shutil.which("ffmpeg") is not None or Path(settings.ffmpeg_path or "").exists()

    return {
        "status": "online",
        "reports_cached": reports_count,
        "content_lake_folders": lake_folders_count,
        "content_lake_size_mb": round(lake_size_bytes / (1024 * 1024), 2),
        "ffmpeg_available": has_ffmpeg,
        "active_jobs": len([j for j in job_manager.jobs.values() if j.status in ("queued", "running")]),
    }


@app.get("/api/v1/reports/{video_id}")
def get_report(video_id: str, response: Response):
    """Retrieves full TrustScoreCard JSON for a verified video."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    reports_dir = Path(settings.reports_dir)
    json_path = reports_dir / f"report_{video_id}.json"
    if not json_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Report for video '{video_id}' not found."
        )

    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/v1/reports/{video_id}/markdown", response_class=PlainTextResponse)
def get_report_markdown(video_id: str):
    """Retrieves the Markdown audit trail for a verified video."""
    reports_dir = Path(settings.reports_dir)
    md_path = reports_dir / f"report_{video_id}.md"
    if not md_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Markdown report for '{video_id}' not found."
        )

    with open(md_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/v1/settings/llm")
def get_llm_settings():
    """Returns active LLM configuration and available providers."""
    return {
        "active_provider": getattr(settings, "llm_provider", "ollama"),
        "ollama_base_url": getattr(settings, "ollama_base_url", "http://localhost:11434"),
        "ollama_model": getattr(settings, "ollama_model", "llama3"),
        "has_openai_key": bool(getattr(settings, "openai_api_key", None)),
        "has_anthropic_key": bool(getattr(settings, "anthropic_api_key", None)),
        "available_providers": [
            {"id": "ollama", "name": "Ollama (Local LLM)", "type": "local"},
            {"id": "offline", "name": "Offline Rule Heuristics", "type": "offline"},
            {"id": "openai", "name": "OpenAI (GPT-4o)", "type": "cloud"},
            {"id": "anthropic", "name": "Anthropic (Claude)", "type": "cloud"},
        ],
    }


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
        base_url = (req.base_url or getattr(settings, "ollama_base_url", "http://localhost:11434")).rstrip("/")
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
                "message": "Ollama service is not running on localhost:11434. Start Ollama ('ollama serve') or switch to Offline Heuristics (built-in, no setup required).",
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
            res = client.verify_claim("Health probe", "Test", {})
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
            res = client.verify_claim("Health probe", "Test", {})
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


@app.get("/api/v1/settings/ollama/models")
def list_ollama_models(base_url: str = Query(default="http://localhost:11434")):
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


content_lake_path = Path(settings.content_lake_dir)
content_lake_path.mkdir(parents=True, exist_ok=True)
app.mount("/lake", StaticFiles(directory=str(content_lake_path)), name="lake")

frontend_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if frontend_dist.exists() and frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
