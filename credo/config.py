"""Configuration settings management for Credo."""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

ASR_MODELS = ["auto", "tiny", "base", "small", "medium", "turbo", "large-v3-turbo"]
ASR_PROVIDERS = ["faster-whisper", "openai", "subtitles"]
ASR_TASKS = ["transcribe", "translate"]
ASR_FALLBACK_PROVIDERS = ["subtitles", "openai", "none"]
ASR_DURATION_MODES = ["capped", "smart_sample", "full"]
TRANSLATION_PROVIDERS = ["indictrans2", "local-model", "google-translate", "whisper", "none"]
TRANSLATION_FALLBACK_PROVIDERS = ["google-translate", "whisper", "none"]
FRAME_SAMPLE_MIN = 6
FRAME_SAMPLE_MAX = 120
LLM_PROVIDERS = ["ollama", "offline", "openai", "anthropic", "custom_openai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    credo_env: str = "development"
    log_level: str = "INFO"

    credo_data_dir: str = "./data"
    content_lake_dir: str = "./data/content_lake"
    weights_dir: str = "./configs/weights"
    reports_dir: str = "./reports"
    # Roadmap Phase 4 storage governance: lake media older than this is pruned by a
    # background sweep. metadata.json and reports/ are kept, so audits stay readable.
    # 0 disables pruning.
    data_retention_hours: float = 72.0

    # Browser origins allowed to call the API. The Vite dev server is the only
    # cross-origin caller in normal use; "*" restores the old wide-open behaviour.
    cors_allow_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    # Requests allowed per client IP per window on /api/v1/*; 0 disables the limit.
    rate_limit_requests: int = 240
    rate_limit_window_seconds: int = 60

    asr_enabled: bool = True
    asr_provider: str = "faster-whisper"
    asr_model: str = "auto"
    asr_language: str = "auto"
    asr_task: str = "transcribe"
    asr_auto_fallback: bool = True
    asr_fallback_provider: str = "subtitles"
    openai_whisper_model: str = "whisper-1"
    asr_compute_type: str = "int8"
    # CPU transcription of the capped audio can take minutes (turbo int8 runs at
    # roughly 2x realtime), so the ASR budget must not be a short HTTP-style value.
    asr_timeout_seconds: int = 600
    asr_duration_mode: str = "capped"
    asr_max_duration_seconds: int = 120
    frame_sample_count: int = 30

    translation_enabled: bool = True
    translation_provider: str = "indictrans2"
    translation_source_language: str = "auto"
    translation_target_language: str = "en"
    translation_auto_fallback: bool = True
    translation_fallback_provider: str = "google-translate"
    translation_smart_multilingual: bool = True
    translation_timeout_seconds: float = 12.0
    translation_indic_en_model: str = "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8"
    translation_en_indic_model: str = "hari31416/indictrans2-en-indic-dist-200M-ONNX-int8"
    google_translate_api_key: str | None = None

    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "auto"
    # Seconds to wait for a local generation. Local models without a GPU can take
    # far longer than a cloud API, and a short timeout silently falls back to rules.
    ollama_timeout: int = 300
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    huggingface_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "huggingface_api_key", "hf_token", "hugging_face_hub_token", "huggingface_token"
        ),
    )
    fact_check_api_key: str | None = None
    wikipedia_lookup_enabled: bool = True
    wikipedia_timeout_seconds: float = 4.0
    youtube_api_key: str | None = None

    # Optional learned frame classifier. When torch/transformers are missing the
    # visual detector falls back to frequency heuristics and reports that mode
    # explicitly instead of presenting a heuristic number as a model verdict.
    hf_visual_enabled: bool = True
    hf_visual_model: str = "umm-maybe/AI-image-detector"

    device: str = "cpu"
    num_workers: int = 4
    max_video_duration_seconds: int = 2400
    max_download_size_mb: int = 1000
    ffmpeg_path: str | None = None


def load_yaml_config(file_path: str) -> dict[str, Any]:
    """Safely loads a YAML configuration file."""
    path = Path(file_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


settings = Settings()

_default_settings = Settings()

SETTINGS_OVERRIDE_FILES = (
    "media.json",
    "ingestion.json",
    "llm.json",
    "tools.json",
    "transcription.json",
    "translation.json",
    "model_tasks.json",
)

_RESETTABLE_FIELDS = (
    "frame_sample_count",
    "max_video_duration_seconds",
    "max_download_size_mb",
    "llm_provider",
    "ollama_model",
    "ollama_base_url",
    "ffmpeg_path",
    "asr_enabled",
    "asr_provider",
    "asr_model",
    "asr_language",
    "asr_task",
    "asr_auto_fallback",
    "asr_fallback_provider",
    "asr_duration_mode",
    "asr_max_duration_seconds",
    "translation_enabled",
    "translation_provider",
    "translation_source_language",
    "translation_target_language",
    "translation_auto_fallback",
    "translation_fallback_provider",
)


def reset_persisted_settings() -> list[str]:
    """Removes UI-saved overrides and restores the environment defaults in memory.

    Returns the names of the override files that were removed. Saved credentials
    (secrets.json) and runtime data such as history or reports are left untouched.
    """
    settings_dir = Path(settings.credo_data_dir) / "settings"
    removed: list[str] = []
    for name in SETTINGS_OVERRIDE_FILES:
        path = settings_dir / name
        try:
            if path.exists():
                path.unlink()
                removed.append(name)
        except OSError as e:
            logger.warning(f"Could not remove settings override {path}: {e}")

    for field in _RESETTABLE_FIELDS:
        setattr(settings, field, getattr(_default_settings, field))
    return removed


def media_settings_path() -> Path:
    """Location of the media analysis settings written by the UI."""
    return Path(settings.credo_data_dir) / "settings" / "media.json"


def load_persisted_media_settings() -> dict[str, Any]:
    """Reads the persisted media analysis settings, ignoring a missing or corrupt file."""
    path = media_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable media settings at {path}: {e}")
        return {}
    return data if isinstance(data, dict) else {}


def apply_persisted_media_settings() -> dict[str, Any]:
    """Overrides frame sampling with the persisted value saved from the UI.

    Speech settings are deliberately not read here: transcription.json is the
    single source of truth for the ASR engine and model.
    """
    data = load_persisted_media_settings()

    frames = data.get("frame_sample_count")
    if isinstance(frames, int) and FRAME_SAMPLE_MIN <= frames <= FRAME_SAMPLE_MAX:
        settings.frame_sample_count = frames

    # One-time migration for installs that still only have the old keys here.
    transcription_path = Path(settings.credo_data_dir) / "settings" / "transcription.json"
    if not transcription_path.exists():
        if isinstance(data.get("speech_enabled"), bool):
            settings.asr_enabled = data["speech_enabled"]
        if data.get("asr_model") in ASR_MODELS:
            settings.asr_model = data["asr_model"]
    return data


def save_media_settings(frame_sample_count: int) -> Path:
    """Persists frame sampling depth; speech settings live in transcription.json."""
    if not FRAME_SAMPLE_MIN <= frame_sample_count <= FRAME_SAMPLE_MAX:
        raise ValueError(
            f"frame_sample_count must be between {FRAME_SAMPLE_MIN} and {FRAME_SAMPLE_MAX}."
        )

    payload = {"frame_sample_count": int(frame_sample_count)}
    path = media_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)

    settings.frame_sample_count = payload["frame_sample_count"]
    return path


def ingestion_settings_path() -> Path:
    """Location of the stream ingestion limits written by the UI."""
    return Path(settings.credo_data_dir) / "settings" / "ingestion.json"


def load_persisted_ingestion_settings() -> dict[str, Any]:
    """Reads persisted ingestion limits, ignoring a missing or corrupt file."""
    path = ingestion_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable ingestion settings at {path}: {e}")
        return {}
    return data if isinstance(data, dict) else {}


def apply_persisted_ingestion_settings() -> dict[str, Any]:
    """Overrides ingestion limits with values saved from the UI."""
    data = load_persisted_ingestion_settings()
    max_dur = data.get("max_video_duration_seconds")
    if isinstance(max_dur, (int, float)) and max_dur >= 0:
        settings.max_video_duration_seconds = int(max_dur)

    max_size = data.get("max_download_size_mb")
    if isinstance(max_size, (int, float)) and max_size >= 0:
        settings.max_download_size_mb = int(max_size)

    return data


def save_ingestion_settings(max_video_duration_seconds: int, max_download_size_mb: int) -> Path:
    """Persists ingestion duration and download size limits."""
    payload = {
        "max_video_duration_seconds": max(0, int(max_video_duration_seconds)),
        "max_download_size_mb": max(0, int(max_download_size_mb)),
    }
    path = ingestion_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)

    settings.max_video_duration_seconds = payload["max_video_duration_seconds"]
    settings.max_download_size_mb = payload["max_download_size_mb"]
    return path


def llm_settings_path() -> Path:
    """Location of the engine defaults written by the UI."""
    return Path(settings.credo_data_dir) / "settings" / "llm.json"


def load_persisted_llm_settings() -> dict[str, Any]:
    """Reads the persisted engine defaults, ignoring a missing or corrupt file."""
    path = llm_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable engine settings at {path}: {e}")
        return {}
    return data if isinstance(data, dict) else {}


def apply_persisted_llm_settings() -> dict[str, Any]:
    """Overrides engine defaults with the values saved from Settings → AI Engine."""
    data = load_persisted_llm_settings()

    if data.get("provider") in LLM_PROVIDERS:
        settings.llm_provider = data["provider"]
    if isinstance(data.get("model"), str):
        settings.ollama_model = data["model"].strip() or "auto"
    if isinstance(data.get("base_url"), str) and data["base_url"].strip():
        settings.ollama_base_url = data["base_url"]
    return data


def save_llm_settings(provider: str, model: str | None, base_url: str | None) -> Path:
    """Persists non-secret engine defaults; API keys stay client-side and per job."""
    if provider not in LLM_PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'.")

    payload = {
        "provider": provider,
        "model": (model or "").strip(),
        "base_url": (base_url or "").strip(),
    }
    path = llm_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)

    settings.llm_provider = payload["provider"]
    settings.ollama_model = payload["model"] or "auto"
    if payload["base_url"]:
        settings.ollama_base_url = payload["base_url"]
    return path


def tools_settings_path() -> Path:
    """Location of the external tool binaries and configurations written by the UI."""
    return Path(settings.credo_data_dir) / "settings" / "tools.json"


def load_persisted_tools_settings() -> dict[str, Any]:
    """Reads the persisted tool configurations, ignoring a missing or corrupt file."""
    path = tools_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable tools settings at {path}: {e}")
        return {}


def apply_persisted_tools_settings() -> dict[str, Any]:
    """Overrides tools configuration with persisted values saved from the UI or installer."""
    data = load_persisted_tools_settings()
    ffmpeg_p = data.get("ffmpeg_path")
    if isinstance(ffmpeg_p, str) and ffmpeg_p.strip():
        settings.ffmpeg_path = ffmpeg_p.strip()
    return data


def save_tools_settings(ffmpeg_path: str | None = None) -> Path:
    """Persists tools configuration and updates settings in memory."""
    path = tools_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    data = load_persisted_tools_settings()
    if ffmpeg_path is not None:
        cleaned = ffmpeg_path.strip()
        if cleaned:
            data["ffmpeg_path"] = cleaned
        else:
            data.pop("ffmpeg_path", None)

    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)

    settings.ffmpeg_path = data.get("ffmpeg_path")
    return path


# --- Provider credentials -------------------------------------------------
# Keys can come from the environment/.env or be saved from the dashboard. A saved
# value overrides .env so the UI is the last word; forgetting it falls back to the
# value the process started with. Values are never returned by the API.
SECRET_KEY_NAMES = (
    "openai_api_key",
    "anthropic_api_key",
    "huggingface_api_key",
    "youtube_api_key",
    "fact_check_api_key",
    "google_translate_api_key",
)


def _sync_huggingface_env(token: str | None) -> None:
    """Syncs the active Hugging Face token into the environment for huggingface_hub."""
    effective = (token or "").strip()
    if effective:
        os.environ["HF_TOKEN"] = effective
        os.environ["HUGGING_FACE_HUB_TOKEN"] = effective
    else:
        init_hf = (_ENV_SECRET_VALUES.get("huggingface_api_key") or "").strip()
        if init_hf:
            os.environ["HF_TOKEN"] = init_hf
            os.environ["HUGGING_FACE_HUB_TOKEN"] = init_hf
        else:
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


def secrets_settings_path() -> Path:
    """Location of the dashboard-saved provider credentials."""
    return Path(settings.credo_data_dir) / "settings" / "secrets.json"


def load_persisted_secrets() -> dict[str, str]:
    """Reads saved credentials, ignoring a missing/corrupt file or unknown names."""
    path = secrets_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable saved credentials at {path}: {e}")
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        name: value.strip()
        for name, value in data.items()
        if name in SECRET_KEY_NAMES and isinstance(value, str) and value.strip()
    }


# Frozen at import time so clearing a dashboard key can restore the .env value.
_ENV_SECRET_VALUES: dict[str, str | None] = {
    name: getattr(settings, name, None) for name in SECRET_KEY_NAMES
}


def apply_persisted_secrets() -> dict[str, str]:
    """Overrides .env credentials with the values saved from the dashboard."""
    data = load_persisted_secrets()
    for name, value in data.items():
        setattr(settings, name, value)
    _sync_huggingface_env(getattr(settings, "huggingface_api_key", None))
    return data


def save_secret(name: str, value: str | None) -> Path:
    """Saves or forgets one credential and applies it in memory immediately.

    ``None`` or an empty string removes the saved entry and restores the value the
    process started with, so deleting in the dashboard falls back to .env.
    """
    if name not in SECRET_KEY_NAMES:
        raise ValueError(f"Unknown credential '{name}'.")
    cleaned = (value or "").strip()
    data = load_persisted_secrets()
    if cleaned:
        data[name] = cleaned
    else:
        data.pop(name, None)

    path = secrets_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, path)

    new_val = cleaned or _ENV_SECRET_VALUES.get(name)
    setattr(settings, name, new_val)
    if name == "huggingface_api_key":
        _sync_huggingface_env(new_val)
    return path


apply_persisted_media_settings()
apply_persisted_llm_settings()
apply_persisted_tools_settings()
apply_persisted_secrets()
apply_persisted_ingestion_settings()


DEFAULT_TASK_ROUTING: dict[str, Any] = {
    "execution_mode": "sequential",
    "claim_verification": {
        "task": "claim_verification",
        "primary": {"provider": "ollama", "model_id": "auto"},
        "fallback": {"provider": "offline", "model_id": "rule_engine"},
        "enable_auto_fallback": True,
        "safety_net": "offline",
    },
    "speech_transcription": {
        "task": "speech_transcription",
        "primary": {"provider": "faster_whisper", "model_id": "auto"},
        "fallback": {"provider": "subtitles", "model_id": "vtt"},
        "enable_auto_fallback": True,
        "safety_net": "metadata",
    },
    "text_translation": {
        "task": "text_translation",
        "primary": {"provider": "huggingface_local", "model_id": "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8"},
        "fallback": {"provider": "google-translate", "model_id": "google-translate"},
        "enable_auto_fallback": True,
        "safety_net": "passthrough",
    },
    "visual_detection": {
        "task": "visual_detection",
        "primary": {"provider": "algorithmic", "model_id": "fft_ela_laplacian"},
        "fallback": None,
        "enable_auto_fallback": True,
        "safety_net": "algorithmic",
    },
    "audio_detection": {
        "task": "audio_detection",
        "primary": {"provider": "algorithmic", "model_id": "spectral_cutoff_flux"},
        "fallback": None,
        "enable_auto_fallback": True,
        "safety_net": "algorithmic",
    },
    "semantic_embeddings": {
        "task": "semantic_embeddings",
        "primary": {"provider": "offline", "model_id": "lexical_bm25"},
        "fallback": None,
        "enable_auto_fallback": True,
        "safety_net": "offline",
    },
}


def task_routing_settings_path() -> Path:
    """Location of the per-task model and fallback routing configuration."""
    return Path(settings.credo_data_dir) / "settings" / "model_tasks.json"


def load_persisted_task_routing() -> dict[str, Any]:
    """Reads persisted task routing, returning default setup if missing or corrupt."""
    path = task_routing_settings_path()
    if not path.exists():
        res = json.loads(json.dumps(DEFAULT_TASK_ROUTING))
        res["claim_verification"]["primary"]["provider"] = settings.llm_provider
        res["claim_verification"]["primary"]["model_id"] = settings.ollama_model
        res["speech_transcription"]["primary"]["model_id"] = settings.asr_model
        return res
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            merged = json.loads(json.dumps(DEFAULT_TASK_ROUTING))
            merged.update(data)
            return merged
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable task routing settings at {path}: {e}")
    return json.loads(json.dumps(DEFAULT_TASK_ROUTING))


def save_task_routing(tasks_config: dict[str, Any]) -> Path:
    """Persists per-task primary and fallback routing."""
    path = task_routing_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(tasks_config, f, indent=2)
    os.replace(tmp_path, path)
    return path


@dataclass(frozen=True)
class TranscriptionRuntimeConfig:
    """Immutable ASR settings captured when a job is created.

    The settings object is global, so without this snapshot editing the model or
    language mid-scan would change what an already-running job is doing.
    """

    enabled: bool
    provider: str
    model: str
    language: str
    task: str
    auto_fallback: bool
    fallback_provider: str
    compute_type: str
    device: str
    timeout_seconds: float
    duration_mode: str = "capped"
    max_duration_seconds: int = 120


def snapshot_transcription_config() -> TranscriptionRuntimeConfig:
    """Freezes the current ASR settings for one job."""
    return TranscriptionRuntimeConfig(
        enabled=bool(settings.asr_enabled),
        provider=(settings.asr_provider or "faster-whisper").lower(),
        model=settings.asr_model,
        language=settings.asr_language,
        task=settings.asr_task,
        auto_fallback=bool(settings.asr_auto_fallback),
        fallback_provider=(settings.asr_fallback_provider or "subtitles").lower(),
        compute_type=settings.asr_compute_type,
        device=settings.device,
        timeout_seconds=float(settings.asr_timeout_seconds or 600),
        duration_mode=getattr(settings, "asr_duration_mode", "capped"),
        max_duration_seconds=int(getattr(settings, "asr_max_duration_seconds", 120) or 120),
    )


def transcription_settings_path() -> Path:
    """Location of the transcription settings written by the UI."""
    return Path(settings.credo_data_dir) / "settings" / "transcription.json"


def load_persisted_transcription_settings() -> dict[str, Any]:
    """Reads persisted transcription settings, ignoring missing or corrupt files."""
    path = transcription_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable transcription settings at {path}: {e}")
        return {}


def apply_persisted_transcription_settings() -> dict[str, Any]:
    """Overrides transcription defaults with saved settings from the UI."""
    data = load_persisted_transcription_settings()
    if isinstance(data.get("enabled"), bool):
        settings.asr_enabled = data["enabled"]
    if data.get("provider") in ASR_PROVIDERS:
        settings.asr_provider = data["provider"]
    if data.get("model") in ASR_MODELS:
        settings.asr_model = data["model"]
    if isinstance(data.get("language"), str) and data["language"].strip():
        settings.asr_language = data["language"].strip().lower()
    if data.get("task") in ASR_TASKS:
        settings.asr_task = data["task"]
    if isinstance(data.get("auto_fallback"), bool):
        settings.asr_auto_fallback = data["auto_fallback"]
    if data.get("fallback_provider") in ASR_FALLBACK_PROVIDERS:
        settings.asr_fallback_provider = data["fallback_provider"]
    if data.get("duration_mode") in ASR_DURATION_MODES:
        settings.asr_duration_mode = data["duration_mode"]
    if (
        isinstance(data.get("max_duration_seconds"), (int, float))
        and data["max_duration_seconds"] > 0
    ):
        settings.asr_max_duration_seconds = int(data["max_duration_seconds"])
    return data


def save_transcription_settings(
    enabled: bool,
    provider: str,
    model: str,
    language: str,
    task: str = "transcribe",
    auto_fallback: bool = True,
    fallback_provider: str = "subtitles",
    duration_mode: str = "capped",
    max_duration_seconds: int = 120,
) -> Path:
    """Persists transcription settings and updates in-memory configuration."""
    if model not in ASR_MODELS:
        raise ValueError(f"Unsupported ASR model '{model}'.")
    if provider not in ASR_PROVIDERS:
        raise ValueError(f"Unsupported ASR provider '{provider}'.")
    if task not in ASR_TASKS:
        raise ValueError(f"Unsupported ASR task '{task}'.")
    if fallback_provider not in ASR_FALLBACK_PROVIDERS:
        raise ValueError(f"Unsupported ASR fallback provider '{fallback_provider}'.")
    if duration_mode not in ASR_DURATION_MODES:
        raise ValueError(f"Unsupported ASR duration mode '{duration_mode}'.")

    payload: dict[str, Any] = {
        "enabled": bool(enabled),
        "provider": provider,
        "model": model,
        "language": (language or "auto").strip().lower(),
        "task": task,
        "auto_fallback": bool(auto_fallback),
        "fallback_provider": fallback_provider,
        "duration_mode": duration_mode,
        "max_duration_seconds": int(max_duration_seconds),
    }
    path = transcription_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)

    settings.asr_enabled = payload["enabled"]
    settings.asr_provider = payload["provider"]
    settings.asr_model = payload["model"]
    settings.asr_language = payload["language"]
    settings.asr_task = payload["task"]
    settings.asr_auto_fallback = payload["auto_fallback"]
    settings.asr_fallback_provider = payload["fallback_provider"]
    settings.asr_duration_mode = payload["duration_mode"]
    settings.asr_max_duration_seconds = payload["max_duration_seconds"]
    return path


apply_persisted_transcription_settings()


@dataclass(frozen=True)
class TranslationRuntimeConfig:
    """Immutable translation settings captured when a job starts."""

    enabled: bool
    provider: str
    source_language: str
    target_language: str
    auto_fallback: bool
    fallback_provider: str
    smart_multilingual: bool = True
    timeout_seconds: float = 12.0


def snapshot_translation_config() -> TranslationRuntimeConfig:
    """Freezes the current translation settings for one job."""
    return TranslationRuntimeConfig(
        enabled=bool(settings.translation_enabled),
        provider=(settings.translation_provider or "google-translate").lower(),
        source_language=(settings.translation_source_language or "auto").strip().lower(),
        target_language=(settings.translation_target_language or "en").strip().lower(),
        auto_fallback=bool(settings.translation_auto_fallback),
        fallback_provider=(settings.translation_fallback_provider or "google-translate").lower(),
        smart_multilingual=bool(getattr(settings, "translation_smart_multilingual", True)),
        timeout_seconds=float(settings.translation_timeout_seconds or 12.0),
    )


def translation_settings_path() -> Path:
    """Location of the translation settings written by the UI."""
    return Path(settings.credo_data_dir) / "settings" / "translation.json"


def load_persisted_translation_settings() -> dict[str, Any]:
    """Reads persisted translation settings, ignoring missing or corrupt files."""
    path = translation_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable translation settings at {path}: {e}")
        return {}


def apply_persisted_translation_settings() -> dict[str, Any]:
    """Overrides translation defaults with saved settings from the UI."""
    data = load_persisted_translation_settings()
    if isinstance(data.get("enabled"), bool):
        settings.translation_enabled = data["enabled"]
    if data.get("provider") in TRANSLATION_PROVIDERS:
        settings.translation_provider = data["provider"]
    if isinstance(data.get("source_language"), str) and data["source_language"].strip():
        settings.translation_source_language = data["source_language"].strip().lower()
    if isinstance(data.get("target_language"), str) and data["target_language"].strip():
        settings.translation_target_language = data["target_language"].strip().lower()
    if isinstance(data.get("auto_fallback"), bool):
        settings.translation_auto_fallback = data["auto_fallback"]
    if data.get("fallback_provider") in TRANSLATION_FALLBACK_PROVIDERS:
        settings.translation_fallback_provider = data["fallback_provider"]
    if isinstance(data.get("smart_multilingual"), bool):
        settings.translation_smart_multilingual = data["smart_multilingual"]
    return data


def save_translation_settings(
    enabled: bool,
    provider: str,
    source_language: str = "auto",
    target_language: str = "en",
    auto_fallback: bool = True,
    fallback_provider: str = "google-translate",
    smart_multilingual: bool = True,
) -> Path:
    """Persists translation settings and updates in-memory configuration."""
    if provider not in TRANSLATION_PROVIDERS:
        raise ValueError(f"Unsupported translation provider '{provider}'.")
    if fallback_provider not in TRANSLATION_FALLBACK_PROVIDERS:
        raise ValueError(f"Unsupported translation fallback provider '{fallback_provider}'.")

    payload: dict[str, Any] = {
        "enabled": bool(enabled),
        "provider": provider,
        "source_language": (source_language or "auto").strip().lower(),
        "target_language": (target_language or "en").strip().lower(),
        "auto_fallback": bool(auto_fallback),
        "fallback_provider": fallback_provider,
        "smart_multilingual": bool(smart_multilingual),
    }
    path = translation_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)

    settings.translation_enabled = payload["enabled"]
    settings.translation_provider = payload["provider"]
    settings.translation_source_language = payload["source_language"]
    settings.translation_target_language = payload["target_language"]
    settings.translation_auto_fallback = payload["auto_fallback"]
    settings.translation_fallback_provider = payload["fallback_provider"]
    settings.translation_smart_multilingual = payload["smart_multilingual"]
    return path


apply_persisted_translation_settings()
