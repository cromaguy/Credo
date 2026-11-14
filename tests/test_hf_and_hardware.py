"""Tests for Hugging Face token support, Hub browsing, hardware telemetry, and Whisper auto calibration."""

import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from credo.api.app import app
from credo.config import settings, save_secret
from credo.system.hardware import (
    get_cpu_info,
    get_gpu_info,
    get_hardware_profile,
    get_system_memory,
    recommend_llm_for_hardware,
    resolve_optimal_whisper_config,
)
from credo.preprocessing.transcriber import resolve_auto_asr_model

client = TestClient(app)


def test_huggingface_secret_token_sync(tmp_path, monkeypatch):
    """Saving huggingface_api_key syncs HF_TOKEN and HUGGING_FACE_HUB_TOKEN in os.environ."""
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "huggingface_api_key", None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    resp = client.put(
        "/api/v1/settings/secrets/huggingface_api_key",
        json={"value": "hf_test_secret_token_abc123"},
    )
    assert resp.status_code == 200
    assert settings.huggingface_api_key == "hf_test_secret_token_abc123"
    assert os.environ.get("HF_TOKEN") == "hf_test_secret_token_abc123"
    assert os.environ.get("HUGGING_FACE_HUB_TOKEN") == "hf_test_secret_token_abc123"

    listing = client.get("/api/v1/settings/secrets").json()
    hf_entry = next(k for k in listing["keys"] if k["name"] == "huggingface_api_key")
    assert hf_entry["configured"] is True
    assert hf_entry["preview"] == "••••c123"
    assert "hf_test_secret_token_abc123" not in str(listing)

    del_resp = client.delete("/api/v1/settings/secrets/huggingface_api_key")
    assert del_resp.status_code == 200
    assert not settings.huggingface_api_key
    assert "HF_TOKEN" not in os.environ


def test_hardware_telemetry_endpoint():
    """GET /api/v1/system/hardware returns CPU, RAM, GPU, tier, and recommendations."""
    resp = client.get("/api/v1/system/hardware")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "profile" in data
    assert "recommendations" in data

    profile = data["profile"]
    assert profile["tier"] in ("low", "mid", "high", "ultra")
    assert profile["memory"]["total_gb"] > 0
    assert profile["cpu"]["cores"] > 0
    assert "summary" in profile

    recs = data["recommendations"]
    assert "whisper" in recs
    assert recs["whisper"]["device"] in ("cuda", "cpu")
    assert recs["whisper"]["compute_type"] in ("float16", "int8", "int8_float16")


def test_resolve_optimal_whisper_config_edge_cases():
    """Tests Whisper auto resolution across diverse hardware configurations."""
    with patch("credo.system.hardware.get_system_memory", return_value={"total_gb": 4.0, "available_gb": 1.5, "used_gb": 2.5, "percent": 60}):
        with patch("credo.system.hardware.get_cpu_info", return_value={"cores": 2, "threads": 2, "arch": "AMD64", "processor": "Test"}):
            with patch("credo.system.hardware.get_gpu_info", return_value={"has_gpu": False, "type": "none", "devices": [], "ctranslate2_cuda_count": 0, "torch_cuda_available": False, "mps_available": False}):
                cfg = resolve_optimal_whisper_config(duration_s=60.0, requested_device="auto")
                assert cfg["device"] == "cpu"
                assert cfg["model_size"] in ("base", "tiny")
                assert cfg["compute_type"] == "int8"

    with patch("credo.system.hardware.get_gpu_info", return_value={
        "has_gpu": True,
        "type": "cuda",
        "devices": [{"index": 0, "name": "RTX 4070", "total_vram_gb": 12.0, "free_vram_gb": 10.0, "backend": "cuda"}],
        "ctranslate2_cuda_count": 1,
        "torch_cuda_available": True,
        "mps_available": False,
    }):
        cfg = resolve_optimal_whisper_config(duration_s=30.0, requested_device="cuda")
        assert cfg["device"] == "cuda"
        assert cfg["model_size"] == "turbo"
        assert cfg["compute_type"] == "float16"

    with patch("credo.system.hardware.get_gpu_info", return_value={"has_gpu": False, "type": "none", "devices": [], "ctranslate2_cuda_count": 0, "torch_cuda_available": False, "mps_available": False}):
        cfg = resolve_optimal_whisper_config(duration_s=30.0, requested_device="cpu", requested_compute_type="float16")
        assert cfg["device"] == "cpu"
        assert cfg["compute_type"] == "int8"


def test_hf_browse_endpoint():
    """GET /api/v1/settings/hf/browse returns real model search results."""
    resp = client.get("/api/v1/settings/hf/browse?q=qwen&category=llm&limit=3")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "models" in data
    assert isinstance(data["models"], list)


def test_task_models_includes_hardware_profile():
    """GET /api/v1/settings/models/tasks response includes hardware profile and recommendations."""
    resp = client.get("/api/v1/settings/models/tasks")
    assert resp.status_code == 200
    data = resp.json()
    assert "hardware_profile" in data
    assert "recommendations" in data
    assert data["hardware_profile"]["tier"] in ("low", "mid", "high", "ultra")
