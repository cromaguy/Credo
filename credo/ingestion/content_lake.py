"""Content Lake storage manager for Credo."""

import json
from pathlib import Path
from typing import Any, cast

from credo.config import settings


class ContentLake:
    """Manages raw and derived media artifacts partitioned by video_id."""

    def __init__(self, base_dir: str | None = None):
        self.base_dir = Path(base_dir or settings.content_lake_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def get_video_dir(self, video_id: str) -> Path:
        """Returns the isolated folder for a given video ID."""
        video_dir = self.base_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        return video_dir

    def save_metadata(self, video_id: str, metadata: dict[str, Any]) -> Path:
        """Persists raw metadata as JSON."""
        video_dir = self.get_video_dir(video_id)
        meta_path = video_dir / "metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)
        return meta_path

    def load_metadata(self, video_id: str) -> dict[str, Any] | None:
        """Loads saved metadata if it exists."""
        meta_path = self.get_video_dir(video_id) / "metadata.json"
        if not meta_path.exists():
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            return cast(dict[str, Any], json.load(f))
