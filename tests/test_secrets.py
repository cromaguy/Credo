"""Dashboard-managed provider credentials."""

import json

import pytest
from fastapi.testclient import TestClient

import credo.config as config_module
from credo.api.app import app
from credo.config import (
    SECRET_KEY_NAMES,
    apply_persisted_secrets,
    load_persisted_secrets,
    save_secret,
    secrets_settings_path,
    settings,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_secrets(tmp_path, monkeypatch):
    """Keeps each test on its own data dir and clears any real environment keys."""
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    for name in SECRET_KEY_NAMES:
        monkeypatch.setattr(settings, name, None)
        monkeypatch.setattr(
            config_module, "_ENV_SECRET_VALUES", {**config_module._ENV_SECRET_VALUES, name: None}
        )
    yield


def test_saved_key_persists_applies_and_never_returns_the_value(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    resp = client.put(
        "/api/v1/settings/secrets/youtube_api_key", json={"value": "AIza-secret-value-1234"}
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert settings.youtube_api_key == "AIza-secret-value-1234"
    assert json.loads(secrets_settings_path().read_text(encoding="utf-8")) == {
        "youtube_api_key": "AIza-secret-value-1234"
    }

    listing = client.get("/api/v1/settings/secrets").json()
    assert "AIza-secret-value-1234" not in json.dumps(listing)
    entry = next(k for k in listing["keys"] if k["name"] == "youtube_api_key")
    assert entry["configured"] is True
    assert entry["source"] == "settings"
    assert entry["preview"] == "••••1234"
    assert entry["docs_url"].startswith("https://")


def test_forget_restores_the_environment_value(monkeypatch):
    monkeypatch.setattr(settings, "youtube_api_key", "env-value")
    monkeypatch.setattr(
        config_module,
        "_ENV_SECRET_VALUES",
        {**config_module._ENV_SECRET_VALUES, "youtube_api_key": "env-value"},
    )

    save_secret("youtube_api_key", "dashboard-value")
    assert settings.youtube_api_key == "dashboard-value"

    resp = client.delete("/api/v1/settings/secrets/youtube_api_key")

    assert resp.status_code == 200
    assert settings.youtube_api_key == "env-value"
    entry = next(k for k in resp.json()["keys"] if k["name"] == "youtube_api_key")
    assert entry["source"] == "environment"
    assert entry["preview"] is None


def test_restart_reapplies_saved_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    save_secret("fact_check_api_key", "saved-on-disk")

    monkeypatch.setattr(settings, "fact_check_api_key", None)
    apply_persisted_secrets()

    assert settings.fact_check_api_key == "saved-on-disk"
    assert load_persisted_secrets() == {"fact_check_api_key": "saved-on-disk"}


def test_unknown_and_blank_credentials_are_rejected():
    with pytest.raises(ValueError):
        save_secret("github_token", "x")

    assert client.put("/api/v1/settings/secrets/nope", json={"value": "x"}).status_code == 404
    assert (
        client.put("/api/v1/settings/secrets/openai_api_key", json={"value": "   "}).status_code
        == 422
    )
    assert (
        client.put(
            "/api/v1/settings/secrets/openai_api_key", json={"value": "line1\nline2"}
        ).status_code
        == 422
    )
    assert client.delete("/api/v1/settings/secrets/nope").status_code == 404


def test_clearing_removes_the_saved_entry_and_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    save_secret("anthropic_api_key", "sk-ant-saved")

    save_secret("anthropic_api_key", None)

    assert load_persisted_secrets() == {}
    assert settings.anthropic_api_key is None
