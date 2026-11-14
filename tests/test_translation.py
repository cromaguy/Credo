"""Unit and integration tests for the translation engine, Whisper auto selection,
and task model fallback routing.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from credo.api.app import app
from credo.config import settings
from credo.detectors.fallback_dispatcher import FallbackDispatcher, ModelExecutionTelemetry
from credo.preprocessing.transcriber import resolve_auto_asr_model
from credo.preprocessing.translator import (
    GoogleTranslateProvider,
    PassthroughTranslator,
    TranslationDispatcher,
)
from credo.schemas import TranscriptSegment, TranscriptWord

client = TestClient(app)


def test_whisper_auto_model_resolution_cpu():
    """Verifies that auto resolution chooses a lightweight model on CPU for long audio."""
    model = resolve_auto_asr_model(device="cpu", duration_s=300.0, compute_type="int8")
    assert model in ("small", "base")

    # Fast short audio on multi-core CPU
    model_short = resolve_auto_asr_model(device="cpu", duration_s=30.0, compute_type="int8")
    assert model_short in ("turbo", "small", "base")


def test_passthrough_translator():
    """Verifies that passthrough translator does not modify text or segments."""
    translator = PassthroughTranslator()
    assert translator.is_available() is True

    text = "Hello world"
    assert translator.translate_text(text, source_lang="en", target_lang="en") == text

    segments = [
        TranscriptSegment(text="Hello", start_ms=0, end_ms=500, words=[TranscriptWord(word="Hello", start_ms=0, end_ms=500)])
    ]
    assert translator.translate_segments(segments, source_lang="en", target_lang="en") == segments


def test_google_translate_clean_lang():
    provider = GoogleTranslateProvider()
    assert provider._clean_lang("auto") == "auto"
    assert provider._clean_lang("HI") == "hi"
    assert provider._clean_lang("detect") == "auto"
    assert provider._clean_lang("") == "auto"


def test_google_translate_segment_batching(monkeypatch):
    """Verifies that segment batches are joined and translated preserving boundaries."""
    provider = GoogleTranslateProvider()

    def mock_translate_text(text, source_lang="auto", target_lang="en"):
        # Replace Hindi phrases with mock English
        return text.replace("नमस्ते", "Hello").replace("दुनिया", "World")

    monkeypatch.setattr(provider, "translate_text", mock_translate_text)

    segments = [
        TranscriptSegment(text="नमस्ते", start_ms=0, end_ms=1000, words=[]),
        TranscriptSegment(text="दुनिया", start_ms=1000, end_ms=2000, words=[]),
    ]

    translated = provider.translate_segments(segments, source_lang="hi", target_lang="en")
    assert len(translated) == 2
    assert translated[0].text == "Hello"
    assert translated[0].start_ms == 0
    assert translated[0].end_ms == 1000
    assert translated[1].text == "World"
    assert translated[1].start_ms == 1000
    assert translated[1].end_ms == 2000


def test_translation_dispatcher_english_passthrough():
    """English speech should bypass translation completely with zero overhead."""
    dispatcher = TranslationDispatcher(provider="google-translate", target_lang="en")
    segments = [
        TranscriptSegment(text="Authentic breaking news report", start_ms=0, end_ms=1500, words=[])
    ]
    full_text = "Authentic breaking news report"

    res_segs, res_text, tag = dispatcher.translate(segments, full_text, detected_language="en")
    assert tag == "passthrough_en"
    assert res_text == full_text
    assert res_segs == segments


def test_translation_dispatcher_fallback(monkeypatch):
    """When primary provider fails, dispatcher should trigger fallback."""
    dispatcher = TranslationDispatcher(
        provider="google-translate",
        auto_fallback=True,
        fallback_provider="whisper",
    )

    def failing_translate(*args, **kwargs):
        raise RuntimeError("Google API network unreachable")

    monkeypatch.setattr(dispatcher._google, "translate_segments", failing_translate)

    segments = [TranscriptSegment(text="परीक्षण", start_ms=0, end_ms=1000, words=[])]
    full_text = "परीक्षण"

    res_segs, res_text, tag = dispatcher.translate(segments, full_text, detected_language="hi")
    assert "fallback" in tag or tag == "degraded_passthrough"


def test_fallback_dispatcher_sequential():
    """Sequential mode executes primary, and on error executes fallback."""
    def primary_fail():
        raise ValueError("Primary OOM")

    def fallback_ok():
        return {"verdict": "authentic"}

    res, telemetry = FallbackDispatcher.execute_with_fallback(
        task_name="claim_verification",
        primary_fn=primary_fail,
        primary_provider="ollama",
        primary_model="llama3",
        fallback_fn=fallback_ok,
        fallback_provider="openai",
        fallback_model="gpt-4o",
        mode="sequential",
    )
    assert res == {"verdict": "authentic"}
    assert telemetry.was_fallback is True
    assert telemetry.executed_provider == "openai"


def test_fallback_dispatcher_parallel():
    """Parallel race executes concurrently and returns first successful result."""
    def primary_ok():
        return "primary_result"

    def fallback_ok():
        return "fallback_result"

    res, telemetry = FallbackDispatcher.execute_with_fallback(
        task_name="claim_verification",
        primary_fn=primary_ok,
        primary_provider="ollama",
        primary_model="llama3",
        fallback_fn=fallback_ok,
        fallback_provider="huggingface",
        fallback_model="meta-llama/Llama-3-8B",
        mode="parallel",
    )
    assert res in ("primary_result", "fallback_result")
    assert telemetry.task == "claim_verification"


def test_api_translation_settings(tmp_path, monkeypatch):
    """Tests GET and POST /api/v1/settings/translation."""
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    # GET
    resp = client.get("/api/v1/settings/translation")
    assert resp.status_code == 200
    data = resp.json()
    assert "enabled" in data
    assert "provider" in data
    assert "target_language" in data
    assert any(lang["code"] == "hi" for lang in data["supported_languages"])

    # POST update
    payload = {
        "enabled": True,
        "provider": "google-translate",
        "source_language": "hi",
        "target_language": "en",
        "auto_fallback": True,
        "fallback_provider": "whisper",
    }
    resp_post = client.post("/api/v1/settings/translation", json=payload)
    assert resp_post.status_code == 200
    post_data = resp_post.json()
    assert post_data["source_language"] == "hi"
    assert post_data["target_language"] == "en"
    assert post_data["provider"] == "google-translate"


def test_api_task_model_routing(tmp_path, monkeypatch):
    """Tests GET, POST, and SWAP on /api/v1/settings/models/tasks."""
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    # GET
    resp = client.get("/api/v1/settings/models/tasks")
    assert resp.status_code == 200
    data = resp.json()
    assert "tasks" in data
    assert "claim_verification" in data["tasks"]
    assert "text_translation" in data["tasks"]
    assert "speech_transcription" in data["tasks"]

    # SWAP
    swap_resp = client.post("/api/v1/settings/models/tasks/swap", json={"task": "claim_verification"})
    assert swap_resp.status_code == 200
    swap_data = swap_resp.json()
    assert swap_data["status"] == "ok"
    assert swap_data["task"] == "claim_verification"


def test_api_hf_models_endpoints():
    """Tests GET /api/v1/settings/hf/catalog and GET /api/v1/settings/hf/models."""
    cat_resp = client.get("/api/v1/settings/hf/catalog")
    assert cat_resp.status_code == 200
    cat_data = cat_resp.json()
    assert "models" in cat_data
    assert "claim_verification" in cat_data["models"]

    models_resp = client.get("/api/v1/settings/hf/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert "installed" in models_data
