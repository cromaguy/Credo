"""Shared test configuration."""

import pytest

from credo.config import settings


@pytest.fixture(autouse=True)
def _no_live_reference_lookup(monkeypatch):
    """Tests must never depend on network access to Wikipedia."""
    monkeypatch.setattr(settings, "wikipedia_lookup_enabled", False)
