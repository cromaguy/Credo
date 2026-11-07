"""S3 / MinIO Object Storage Adapter for distributed content lake deployments.

Enables stateless worker nodes to upload and synchronize frames, spectrograms,
and forensic artifacts to centralized object storage.
"""

import logging
from pathlib import Path
from typing import Any, Optional

from credo.config import settings

logger = logging.getLogger(__name__)


class ObjectStorageAdapter:
    """Manages blob storage uploads to S3 / MinIO or local filesystem."""

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        endpoint_url: Optional[str] = None,
    ):
        self.bucket_name = bucket_name or getattr(settings, "s3_bucket", "credo-lake")
        self.endpoint_url = endpoint_url or getattr(settings, "s3_endpoint_url", None)
        self.client: Any = None
        self.available = False
        self._initialize()

    def _initialize(self) -> None:
        try:
            import boto3
            from botocore.config import Config

            cfg = Config(signature_version="s3v4")
            self.client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                config=cfg,
            )
            self.available = True
            logger.info("Connected to S3 / MinIO storage bucket '%s'", self.bucket_name)
        except Exception as e:
            logger.debug("S3/MinIO client unavailable: %s", e)
            self.client = None
            self.available = False

    def upload_file(self, local_path: Path, object_key: str) -> bool:
        """Uploads a local file to the object store."""
        if not self.available or self.client is None or not local_path.exists():
            return False
        try:
            self.client.upload_file(str(local_path), self.bucket_name, object_key)
            return True
        except Exception as e:
            logger.warning(
                "Failed to upload %s to s3://%s/%s: %s", local_path, self.bucket_name, object_key, e
            )
            return False

    def download_file(self, object_key: str, dest_path: Path) -> bool:
        """Downloads an object from the object store."""
        if not self.available or self.client is None:
            return False
        try:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            self.client.download_file(self.bucket_name, object_key, str(dest_path))
            return True
        except Exception as e:
            logger.warning("Failed to download s3://%s/%s: %s", self.bucket_name, object_key, e)
            return False

    def sync_video_folder(self, video_dir: Path, video_id: str) -> int:
        """Uploads all artifacts inside a video content lake directory to S3."""
        if not self.available or not video_dir.exists():
            return 0
        count = 0
        for file_path in video_dir.rglob("*"):
            if file_path.is_file():
                rel = file_path.relative_to(video_dir)
                key = f"content_lake/{video_id}/{rel.as_posix()}"
                if self.upload_file(file_path, key):
                    count += 1
        return count


_STORAGE_ADAPTER: Optional[ObjectStorageAdapter] = None


def get_storage_adapter() -> ObjectStorageAdapter:
    """Returns singleton ObjectStorageAdapter instance."""
    global _STORAGE_ADAPTER
    if _STORAGE_ADAPTER is None:
        _STORAGE_ADAPTER = ObjectStorageAdapter()
    return _STORAGE_ADAPTER
