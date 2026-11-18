"""Shared test configuration."""

import pytest

from credo.config import settings


@pytest.fixture(autouse=True)
def _no_live_reference_lookup(monkeypatch):
    """Tests must never depend on network access to Wikipedia."""
    monkeypatch.setattr(settings, "wikipedia_lookup_enabled", False)


@pytest.fixture(autouse=True)
def _isolate_test_data_dir(tmp_path, monkeypatch):
    """Keeps every test on an isolated data directory to prevent polluting local settings."""
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path / "data"))
    yield
