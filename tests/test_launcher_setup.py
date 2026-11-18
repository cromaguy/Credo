"""Unit tests for Credo launcher setup wizard, HF token resolution, and weights endpoints."""

import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "setup_wizard.py"

# Import setup_wizard dynamically
spec = importlib.util.spec_from_file_location("setup_wizard", SCRIPT_PATH)
assert spec and spec.loader
setup_wizard = importlib.util.module_from_spec(spec)
sys.modules["setup_wizard"] = setup_wizard
spec.loader.exec_module(setup_wizard)

from credo.api.app import app
from credo.api.hf_models import get_hf_token, verify_hf_token
from credo.utils.weights_manager import WEIGHTS_REGISTRY, inspect_all_weights

client = TestClient(app)


def test_clean_stray_artifacts(tmp_path, monkeypatch):
    """Verifies that stray unquoted pip install artifacts (=*) are detected and cleaned."""
    monkeypatch.setattr(setup_wizard, "REPO_ROOT", tmp_path)
    stray_file = tmp_path / "=2.15.0"
    stray_file.write_text("test")
    assert stray_file.exists()

    setup_wizard.clean_stray_artifacts(auto=True)
    assert not stray_file.exists()


def test_hf_token_resolution_order(monkeypatch):
    """Verifies resolution priority: settings -> env -> hf_cache."""
    # 1. Environment variable (with settings cleared)
    with patch("credo.config.settings") as mock_settings:
        mock_settings.huggingface_api_key = None
        monkeypatch.setenv("HF_TOKEN", "hf_test_env_token")
        assert get_hf_token() == "hf_test_env_token"

    # 2. Settings override takes priority over env
    with patch("credo.config.settings") as mock_settings:
        mock_settings.huggingface_api_key = "hf_settings_token"
        monkeypatch.setenv("HF_TOKEN", "hf_test_env_token")
        assert get_hf_token() == "hf_settings_token"


def test_verify_hf_token_no_token():
    """Verifies that verify_hf_token returns invalid when no token exists."""
    with patch.dict(os.environ, {}, clear=True):
        with patch("credo.config.settings") as mock_settings:
            mock_settings.huggingface_api_key = None
            res = verify_hf_token(None)
            assert res["valid"] is False
            assert "No token" in res["error"]


def test_api_hf_verify_endpoint():
    """Tests /api/v1/settings/hf/verify endpoint."""
    resp = client.get("/api/v1/settings/hf/verify")
    assert resp.status_code == 200
    data = resp.json()
    assert "valid" in data


def test_api_system_weights_endpoint():
    """Tests /api/v1/system/weights status reporting endpoint."""
    resp = client.get("/api/v1/system/weights")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert "weights" in data
    assert "total_count" in data
    assert data["total_count"] == len(WEIGHTS_REGISTRY)


def test_setup_wizard_check_mode(monkeypatch):
    """Verifies that setup_wizard check-only mode runs cleanly without errors."""
    rc = setup_wizard.run_first_launch_wizard(auto=True, check_only=True)
    assert rc == 0


def test_provision_ffmpeg_discovery():
    """Verifies that provision_ffmpeg discovers available system/local FFmpeg."""
    from credo.utils.ffmpeg import find_ffmpeg
    found = find_ffmpeg()
    if found:
        assert setup_wizard.provision_ffmpeg(auto=True) is True


def test_ffmpeg_rejects_unverified_binary(tmp_path, monkeypatch):
    """Verifies that find_ffmpeg ignores dummy binaries that fail version verification."""
    from credo.utils import ffmpeg as ffmpeg_module

    fake_bin = tmp_path / "fake_ffmpeg.exe"
    fake_bin.write_text("not real ffmpeg")

    ffmpeg_module.reset_ffmpeg_cache()
    with patch("credo.config.settings") as mock_settings:
        mock_settings.ffmpeg_path = str(fake_bin)
        with patch.object(ffmpeg_module, "get_ffmpeg_version", return_value=None):
            resolved = ffmpeg_module.find_ffmpeg()
            assert resolved != str(fake_bin)
