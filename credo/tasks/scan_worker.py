"""Celery worker task for distributed asynchronous video verification scans."""

import logging
from typing import Any, Dict, Optional

from credo.api.database import get_db_manager
from credo.orchestrator import CredoPipeline
from credo.tasks.celery_app import CELERY_AVAILABLE, celery_app

logger = logging.getLogger(__name__)


def execute_scan(
    source_url: str, job_id: str, llm_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Synchronous core scan execution used by both Celery and threadpool workers."""
    db = get_db_manager()
    db.upsert_job(job_id=job_id, source_url=source_url, status="running", progress_percent=10)

    try:
        pipeline = CredoPipeline()
        card = pipeline.analyze(source_url)
        card_dict = card.model_dump()
        db.save_scorecard(card_dict)
        db.upsert_job(
            job_id=job_id,
            source_url=source_url,
            status="completed",
            progress_level=3,
            progress_stage="completed",
            progress_percent=100,
            result_json=str(card_dict),
        )
        return card_dict
    except Exception as e:
        logger.error("Scan task %s failed: %s", job_id, e)
        db.upsert_job(
            job_id=job_id,
            source_url=source_url,
            status="failed",
            progress_stage="failed",
            error=str(e),
        )
        raise e


if CELERY_AVAILABLE and celery_app is not None:

    @celery_app.task(name="credo.tasks.run_video_scan_task", bind=True, max_retries=2)
    def run_video_scan_task(
        self, source_url: str, job_id: str, llm_config: Optional[Dict[str, Any]] = None
    ):
        return execute_scan(source_url=source_url, job_id=job_id, llm_config=llm_config)
else:

    def run_video_scan_task(
        source_url: str, job_id: str, llm_config: Optional[Dict[str, Any]] = None
    ):
        return execute_scan(source_url=source_url, job_id=job_id, llm_config=llm_config)
