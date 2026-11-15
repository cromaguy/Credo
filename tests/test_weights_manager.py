"""Unit tests for the Credo weights manager and integrity verifier."""

import tempfile
from pathlib import Path
import pytest

from credo.utils.weights_manager import (
    WEIGHTS_REGISTRY,
    compute_file_sha256,
    ensure_weight_file,
    inspect_all_weights,
    verify_weight_file,
)


def test_registered_weights_are_present_and_verified():
    """Ensures all model weights shipped with Credo pass SHA-256 verification."""
    statuses = inspect_all_weights()
    for key, info in statuses.items():
        assert info["valid"] is True, f"Weight {key} failed verification: {info}"
        assert info["status"] == "verified"
        assert info["sha256"] == WEIGHTS_REGISTRY[key].sha256


def test_missing_weight_file_returns_missing_status(tmp_path):
    """Ensures a missing weight file returns status='missing' and valid=False."""
    info = verify_weight_file("mel_resnet", base_dir=tmp_path)
    assert info["valid"] is False
    assert info["status"] == "missing"
    assert "not found" in info["error"].lower()


def test_corrupted_weight_file_returns_corrupted_status(tmp_path):
    """Ensures a corrupted weight file (modified bytes) fails SHA-256 check."""
    target_rel = Path(WEIGHTS_REGISTRY["mel_resnet"].relative_path)
    fake_target = tmp_path / target_rel
    fake_target.parent.mkdir(parents=True, exist_ok=True)
    fake_target.write_bytes(b"corrupt artificial neural weight data")

    info = verify_weight_file("mel_resnet", base_dir=tmp_path)
    assert info["valid"] is False
    assert info["status"] == "corrupted"
    assert "mismatch" in info["error"].lower()


def test_unknown_weight_key_fails_gracefully():
    info = verify_weight_file("nonexistent_model_key")
    assert info["valid"] is False
    assert info["status"] == "unknown_key"


def test_ensure_weight_file_without_auto_download(tmp_path):
    is_avail, path, msg = ensure_weight_file("aasist", base_dir=tmp_path, auto_download=False)
    assert is_avail is False
    assert path is None
    assert "not found" in msg.lower()
