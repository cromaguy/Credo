"""In-memory Job Manager for asynchronous video verification and SSE progress streaming."""

import asyncio
import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Optional

from credo.config import settings, snapshot_transcription_config
from credo.detectors.llm_client import create_llm_client
from credo.orchestrator import CredoPipeline
from credo.preprocessing.pipeline import ScanCancelledException
from credo.schemas import TrustScoreCard

logger = logging.getLogger(__name__)


def _snapshot_llm_config(llm_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Freezes the engine choice for one job, filling in current defaults."""
    config = dict(llm_config or {})
    if not config.get("provider"):
        config["provider"] = settings.llm_provider
    if config.get("provider") == "ollama":
        config["model"] = config.get("model") or settings.ollama_model
        config["base_url"] = config.get("base_url") or settings.ollama_base_url
    return config


def _cancel_message(reason: Optional[str]) -> str:
    if reason == "superseded":
        return "Scan superseded by a newer verification."
    return "Scan cancelled by user."


class VerificationJob:
    """Represents a single asynchronous verification task."""

    def __init__(
        self,
        job_id: str,
        source_url: str,
        llm_config: Optional[Dict[str, Any]] = None,
        video_id: Optional[str] = None,
    ):
        self.job_id = job_id
        self.source_url = source_url
        self.llm_config = _snapshot_llm_config(llm_config)
        self.transcription_config = snapshot_transcription_config()
        self.target_video_id = video_id
        self.status = "queued"  # queued, running, completed, failed, cancelled
        self.cancel_requested = False
        # "user" for an explicit Cancel/Reset, "superseded" when a newer scan replaces it.
        self.cancel_reason: Optional[str] = None
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.updated_at = self.created_at
        self.progress: Dict[str, Any] = {
            "level": 0,
            "stage": "queued",
            "message": "Job registered and queued for execution.",
            "percent": 0,
        }
        self.scorecard: Optional[TrustScoreCard] = None
        self.error: Optional[str] = None
        self.subscribers: List[asyncio.Queue] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def broadcast(self, event_type: str, data: Any) -> None:
        """Pushes an SSE event payload to all active subscriber queues."""
        self.updated_at = datetime.now(timezone.utc).isoformat()
        payload = {"event": event_type, "data": data}

        def _deliver():
            dead_queues = []
            for q in self.subscribers:
                try:
                    q.put_nowait(payload)
                except Exception:
                    dead_queues.append(q)
            for dead in dead_queues:
                if dead in self.subscribers:
                    self.subscribers.remove(dead)

        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(_deliver)
        else:
            _deliver()

    def update_progress(self, progress_dict: Dict[str, Any]) -> None:
        self.progress = progress_dict
        self.status = "running"
        self.broadcast("progress", progress_dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_url": self.source_url,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "progress": self.progress,
            "scorecard": self.scorecard.model_dump() if self.scorecard else None,
            "error": self.error,
        }


class JobManager:
    """Manages creation, execution, and real-time streaming of verification jobs."""

    def __init__(self, pipeline: Optional[CredoPipeline] = None):
        self.pipeline = pipeline or CredoPipeline()
        self.jobs: Dict[str, VerificationJob] = {}
        self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="credo_worker")

    def shutdown(self) -> None:
        """Shuts down worker pool without blocking process termination."""
        logger.info("JobManager shutting down worker threads...")
        for job in self.jobs.values():
            if job.status in ("queued", "running"):
                job.cancel_requested = True
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception as e:
            logger.debug(f"Error terminating worker executor: {e}")

    def create_job(
        self,
        source_url: str,
        llm_config: Optional[Dict[str, Any]] = None,
        video_id: Optional[str] = None,
    ) -> VerificationJob:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job = VerificationJob(
            job_id=job_id, source_url=source_url, llm_config=llm_config, video_id=video_id
        )
        self.jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[VerificationJob]:
        return self.jobs.get(job_id)

    def cancel_job(self, job_id: str, reason: str = "user") -> bool:
        """Flags an in-flight job as cancelled and notifies its subscribers."""
        job = self.get_job(job_id)
        if not job or job.status in ("completed", "failed", "cancelled"):
            return False

        job.cancel_requested = True
        job.cancel_reason = reason
        job.status = "cancelled"
        job.progress = {**job.progress, "stage": "cancelled", "message": _cancel_message(reason)}
        job.broadcast("cancel", {"message": _cancel_message(reason)})
        logger.info(f"Verification job {job_id} cancellation requested (reason: {reason}).")
        return True

    def list_jobs(self) -> List[Dict[str, Any]]:
        return [
            job.to_dict()
            for job in sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
        ]

    async def run_job(self, job_id: str) -> None:
        """Executes a job in a dedicated background worker thread."""
        job = self.get_job(job_id)
        if not job:
            return

        loop = asyncio.get_running_loop()
        job.set_loop(loop)
        job.status = "running"

        def _execute():
            llm_client = None
            if job.llm_config and job.llm_config.get("provider"):
                try:
                    llm_client = create_llm_client(
                        provider=job.llm_config.get("provider", "ollama"),
                        model=job.llm_config.get("model"),
                        base_url=job.llm_config.get("base_url"),
                        api_key=job.llm_config.get("api_key"),
                    )
                except Exception as e:
                    logger.warning(f"Failed to initialize custom LLM client ({e}), using default.")

            def _progress_cb(data: Dict[str, Any]):
                job.update_progress(data)

            return self.pipeline.analyze(
                url_or_path=job.source_url,
                progress_callback=_progress_cb,
                llm_client=llm_client,
                target_video_id=job.target_video_id,
                is_cancelled=lambda: job.cancel_requested,
                asr_config=job.transcription_config,
            )

        try:
            scorecard = await loop.run_in_executor(self._executor, _execute)
            if job.cancel_requested:
                job.status = "cancelled"
                job.progress = {
                    **job.progress,
                    "stage": "cancelled",
                    "message": _cancel_message(job.cancel_reason),
                }
                job.broadcast("cancel", {"message": _cancel_message(job.cancel_reason)})
                return

            job.scorecard = scorecard
            job.status = "completed"
            job.progress = {
                "level": 3,
                "stage": "completed",
                "message": "Forensic verification successfully completed.",
                "percent": 100,
            }
            try:
                from credo.api.database import get_db_manager

                db = get_db_manager()
                card_dump = scorecard.model_dump()
                db.save_scorecard(card_dump)
                db.upsert_job(
                    job_id=job.job_id,
                    source_url=job.source_url,
                    status="completed",
                    progress_percent=100,
                    progress_stage="completed",
                    result_json=json.dumps(card_dump),
                )
            except Exception as db_err:
                logger.debug("Database sync skipped: %s", db_err)
            job.broadcast("complete", scorecard.model_dump())
        except ScanCancelledException:
            if job.cancel_reason == "user":
                logger.info(f"Verification job {job_id} cancelled by user.")
            else:
                logger.info(f"Verification job {job_id} stopped: superseded by a newer scan.")
            job.status = "cancelled"
            job.progress = {
                **job.progress,
                "stage": "cancelled",
                "message": _cancel_message(job.cancel_reason),
            }
            job.broadcast("cancel", {"message": _cancel_message(job.cancel_reason)})
        except Exception as e:
            if job.cancel_requested:
                logger.info(f"Verification job {job_id} cancelled during exception handling.")
                job.status = "cancelled"
                job.progress = {
                    **job.progress,
                    "stage": "cancelled",
                    "message": "Verification cancelled.",
                }
                job.broadcast("cancel", {"message": "Verification cancelled."})
                return
            logger.exception(f"Verification job {job_id} failed: {e}")
            job.status = "failed"
            job.error = str(e)
            job.progress = {
                **job.progress,
                "stage": "failed",
                "message": str(e),
                "error": str(e),
            }
            job.broadcast("error", {"message": str(e)})

    async def subscribe(self, job_id: str) -> AsyncGenerator[str, None]:
        """Subscribes a client to job SSE progress events with keepalive heartbeat."""
        job = self.get_job(job_id)
        if not job:
            yield f'event: error\ndata: {{"message": "Job \'{job_id}\' not found."}}\n\n'
            return

        queue: asyncio.Queue = asyncio.Queue()
        job.subscribers.append(queue)

        import json

        initial_status = job.status
        initial_event = {
            "event": "status",
            "data": {
                "status": job.status,
                "progress": job.progress,
                "scorecard": job.scorecard.model_dump() if job.scorecard else None,
                "error": job.error,
                "source_url": job.source_url,
            },
        }
        yield f"event: {initial_event['event']}\ndata: {json.dumps(initial_event['data'])}\n\n"

        if initial_status in ("completed", "failed", "cancelled"):
            if queue in job.subscribers:
                job.subscribers.remove(queue)
            return

        try:
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=8.0)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue

                ev = msg.get("event", "message")
                data_str = json.dumps(msg.get("data", {}))
                yield f"event: {ev}\ndata: {data_str}\n\n"
                if ev in ("complete", "error", "cancel"):
                    break
        finally:
            if queue in job.subscribers:
                job.subscribers.remove(queue)
