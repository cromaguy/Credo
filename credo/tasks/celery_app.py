"""Celery application instance configured with Redis broker.

Supports distributed task execution across dedicated worker nodes and GPU queues.
"""

import logging
from typing import Any

from credo.config import settings

logger = logging.getLogger(__name__)

celery_app: Any = None
CELERY_AVAILABLE = False

try:
    from celery import Celery

    redis_url = (
        getattr(settings, "redis_url", "redis://localhost:6379/0") or "redis://localhost:6379/0"
    )
    celery_app = Celery(
        "credo",
        broker=redis_url,
        backend=redis_url,
        include=["credo.tasks.scan_worker"],
    )

    celery_app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
    )
    CELERY_AVAILABLE = True
    logger.info("Celery distributed task application configured with broker: %s", redis_url)
except Exception as e:
    logger.debug("Celery not available or uninstalled: %s", e)
    celery_app = None
    CELERY_AVAILABLE = False
