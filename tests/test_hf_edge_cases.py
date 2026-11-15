"""Tests for Hugging Face model manager edge cases and error handling."""

from unittest.mock import MagicMock, patch
import pytest

from credo.api.hf_models import (
    _all_cached_repo_ids,
    _installed,
    _is_asr_or_speech_model,
    cancel_hf_pull,
    delete_hf_model,
    search_hf_hub,
    start_hf_pull,
)


def test_is_asr_or_speech_model():
    assert _is_asr_or_speech_model("Systran/faster-whisper-base") is True
    assert _is_asr_or_speech_model("mobiuslabsgmbh/faster-whisper-large-v3-turbo") is True
    assert _is_asr_or_speech_model("AI-pro11/indictrans2-indic-en-ct2-int8") is False
    assert _is_asr_or_speech_model("meta-llama/Llama-2-7b-chat-hf") is False


def test_delete_hf_model_rejects_active_pull():
    with patch.dict("credo.api.hf_models._pulls", {"test-org/active-model": {"state": "pulling"}}):
        with pytest.raises(ValueError, match="while a download is in progress"):
            delete_hf_model("test-org/active-model")


def test_start_hf_pull_disk_space_guard(monkeypatch):
    monkeypatch.setattr("shutil.disk_usage", lambda path: (1000, 500, 500))  # 500 bytes free
    with pytest.raises(OSError, match="Insufficient disk space"):
        start_hf_pull("test-org/huge-model")


def test_cancel_hf_pull_flow():
    with patch.dict("credo.api.hf_models._pulls", {"test-org/model-to-cancel": {"state": "pulling"}}):
        res = cancel_hf_pull("test-org/model-to-cancel")
        assert res["state"] == "cancelled"
        assert res["cancel_requested"] is True
