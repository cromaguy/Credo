"""Unit tests for scripts/repair_frontend.py auto-repair and recovery utility."""

import importlib.util
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "repair_frontend.py"

spec = importlib.util.spec_from_file_location("repair_frontend", SCRIPT_PATH)
assert spec and spec.loader
rf = importlib.util.module_from_spec(spec)
sys.modules["repair_frontend"] = rf
spec.loader.exec_module(rf)


@pytest.fixture
def mock_frontend_env(tmp_path, monkeypatch):
    frontend_dir = tmp_path / "frontend"
    frontend_dir.mkdir()
    node_modules = frontend_dir / "node_modules"
    node_modules.mkdir()
    bin_dir = node_modules / ".bin"
    bin_dir.mkdir()

    package_json = frontend_dir / "package.json"
    package_json.write_text('{"name": "test-frontend", "version": "1.0.0"}', encoding="utf-8")
    package_lock = frontend_dir / "package-lock.json"
    package_lock.write_text('{"name": "test-frontend", "lockfileVersion": 3}', encoding="utf-8")

    stamp_file = node_modules / ".credo_frontend_hash"

    vite_bin = bin_dir / ("vite.cmd" if rf.IS_WINDOWS else "vite")
    vite_bin.write_text("#!/bin/sh\necho vite", encoding="utf-8")

    monkeypatch.setattr(rf, "FRONTEND_DIR", frontend_dir)
    monkeypatch.setattr(rf, "NODE_MODULES", node_modules)
    monkeypatch.setattr(rf, "BIN_DIR", bin_dir)
    monkeypatch.setattr(rf, "PACKAGE_JSON", package_json)
    monkeypatch.setattr(rf, "PACKAGE_LOCK", package_lock)
    monkeypatch.setattr(rf, "STAMP_FILE", stamp_file)
    monkeypatch.setattr(rf, "VITE_CACHE", node_modules / ".vite")
    monkeypatch.setattr(rf, "VITE_TEMP", node_modules / ".vite-temp")

    return {
        "frontend": frontend_dir,
        "node_modules": node_modules,
        "bin": bin_dir,
        "package_json": package_json,
        "package_lock": package_lock,
        "stamp": stamp_file,
        "vite_bin": vite_bin,
    }


def test_compute_package_hash(mock_frontend_env):
    h1 = rf.compute_package_hash()
    assert isinstance(h1, str)
    assert len(h1) == 64

    mock_frontend_env["package_json"].write_text('{"name": "changed"}', encoding="utf-8")
    h2 = rf.compute_package_hash()
    assert h1 != h2


def test_is_frontend_healthy_stamp_missing(mock_frontend_env):
    healthy, reason = rf.is_frontend_healthy()
    assert not healthy
    assert "stamp missing" in reason


def test_is_frontend_healthy_valid(mock_frontend_env):
    rf.write_stamp_file()
    healthy, reason = rf.is_frontend_healthy()
    assert healthy
    assert "verified" in reason


def test_is_frontend_healthy_bin_missing(mock_frontend_env):
    rf.write_stamp_file()
    mock_frontend_env["vite_bin"].unlink()
    healthy, reason = rf.is_frontend_healthy()
    assert not healthy
    assert "executable missing" in reason


def test_is_frontend_healthy_branch_drift(mock_frontend_env):
    rf.write_stamp_file()
    mock_frontend_env["package_json"].write_text('{"dependencies": {"new-dep": "^1.0.0"}}', encoding="utf-8")
    healthy, reason = rf.is_frontend_healthy()
    assert not healthy
    assert "drifted" in reason


def test_clean_vite_cache(mock_frontend_env):
    vite_cache = rf.VITE_CACHE
    vite_cache.mkdir()
    (vite_cache / "deps").mkdir()
    (vite_cache / "deps" / "react.js").write_text("cache", encoding="utf-8")

    vite_temp = rf.VITE_TEMP
    vite_temp.mkdir()

    assert vite_cache.exists()
    assert vite_temp.exists()

    rf.clean_vite_cache()

    assert not vite_cache.exists()
    assert not vite_temp.exists()


@patch("subprocess.run")
def test_install_dependencies_success(mock_subproc, mock_frontend_env):
    mock_subproc.return_value = MagicMock(returncode=0)

    success = rf.install_dependencies(deep_clean=False)
    assert success
    assert mock_frontend_env["stamp"].exists()


@patch("subprocess.run")
def test_launch_vite_supervised_clean_exit(mock_subproc, mock_frontend_env):
    mock_subproc.return_value = MagicMock(returncode=0)

    exit_code = rf.launch_vite_supervised(open_browser=False)
    assert exit_code == 0


@patch("subprocess.run")
def test_launch_vite_supervised_crash_and_recover(mock_subproc, mock_frontend_env, monkeypatch):
    monkeypatch.setattr(rf, "free_port", lambda *a, **k: None)
    mock_subproc.side_effect = [
        MagicMock(returncode=1),
        MagicMock(returncode=0),
    ]

    exit_code = rf.launch_vite_supervised(open_browser=False)
    assert exit_code == 0


@patch("subprocess.run")
def test_launch_vite_supervised_tier2_recovery(mock_subproc, mock_frontend_env, monkeypatch):
    monkeypatch.setattr(rf, "free_port", lambda *a, **k: None)
    install_mock = MagicMock(return_value=True)
    monkeypatch.setattr(rf, "install_dependencies", install_mock)

    mock_subproc.side_effect = [
        MagicMock(returncode=1),
        MagicMock(returncode=1),
        MagicMock(returncode=0),
    ]

    exit_code = rf.launch_vite_supervised(open_browser=False)
    assert exit_code == 0
    assert install_mock.call_count == 1
