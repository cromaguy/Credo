"""Configuration settings management for Credo."""

from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    credo_env: str = "development"
    log_level: str = "INFO"

    # Directories
    credo_data_dir: str = "./data"
    content_lake_dir: str = "./data/content_lake"
    weights_dir: str = "./configs/weights"
    reports_dir: str = "./reports"

    # LLM & RAG Verification
    llm_provider: str = "ollama"  # "ollama", "offline", "openai", or "anthropic"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    fact_check_api_key: str | None = None
    youtube_api_key: str | None = None

    # Hardware & Performance
    device: str = "cpu"
    num_workers: int = 4
    max_video_duration_seconds: int = 300
    max_download_size_mb: int = 250


def load_yaml_config(file_path: str) -> dict[str, Any]:
    """Safely loads a YAML configuration file."""
    path = Path(file_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


settings = Settings()
