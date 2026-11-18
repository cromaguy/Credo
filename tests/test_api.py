"""Tests for Credo FastAPI REST API endpoints."""

import io
import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from credo.api.app import app
from credo.config import apply_persisted_media_settings, media_settings_path, settings
from credo.schemas import CredibilityVerdict, EvidenceItem, PlatformSource, TrustScoreCard

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "credo-api"
    assert "version" in data


def test_analyze_endpoint_with_mock_pipeline():
    mock_scorecard = TrustScoreCard(
        video_id="vid_bench_123",
        source_url="https://youtu.be/benchmark_clip_001",
        credibility_score=0.92,
        verdict=CredibilityVerdict.CREDIBLE,
        confidence_level=0.95,
        shap_attributions={"visual_score": -0.4},
        detector_breakdown={"visual_detector": {"score": 0.05}},
        evidence_trail=[
            EvidenceItem(
                modality="visual",
                confidence=0.95,
                description="Natural visual spectrum",
            )
        ],
        platform=PlatformSource.YOUTUBE,
        generated_at="2026-10-25T08:00:00Z",
    )

    with patch("credo.api.app.pipeline.analyze", return_value=mock_scorecard):
        response = client.post(
            "/api/v1/analyze", json={"source_url": "https://youtu.be/benchmark_clip_001"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["video_id"] == "vid_bench_123"
        assert data["credibility_score"] == 0.92
        assert data["verdict"] == "CREDIBLE"
        assert data["confidence_level"] == 0.95


def test_jobs_api():
    # Enqueue a job
    resp = client.post("/api/v1/jobs", json={"source_url": "https://youtube.com/shorts/test_job_1"})
    assert resp.status_code == 202
    data = resp.json()
    assert "job_id" in data
    assert data["status"] in ("queued", "running")

    job_id = data["job_id"]

    # Check status
    resp = client.get(f"/api/v1/jobs/{job_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["job_id"] == job_id
    assert "progress" in data

    # List jobs
    resp = client.get("/api/v1/jobs")
    assert resp.status_code == 200
    assert len(resp.json()["jobs"]) >= 1


def test_upload_video():
    dummy_video_bytes = b"fake video bytes for testing"
    files = {"file": ("test_clip.mp4", io.BytesIO(dummy_video_bytes), "video/mp4")}

    resp = client.post("/api/v1/upload?auto_verify=false", files=files)
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "uploaded"
    assert "local_path" in data


def test_reports_api():
    resp = client.get("/api/v1/reports")
    assert resp.status_code == 200
    data = resp.json()
    assert "reports" in data
    assert isinstance(data["reports"], list)


def test_report_read_never_invents_a_transcript_and_exposes_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "reports_dir", str(tmp_path))
    video_id = "vid_versioned_001"
    report = {
        "video_id": video_id,
        "source_url": "local_clip.mp4",
        "credibility_score": 0.81,
        "verdict": "CREDIBLE",
        "confidence_level": 0.9,
        "generated_at": "2026-11-01T00:00:00+00:00",
        "run_id": "20261101T000000000000Z",
        "platform": "unknown",
    }
    (tmp_path / f"report_{video_id}.json").write_text(json.dumps(report), encoding="utf-8")
    history = tmp_path / "history"
    history.mkdir()
    (history / f"report_{video_id}__20261101T000000000000Z.json").write_text(
        json.dumps(report), encoding="utf-8"
    )

    detail = client.get(f"/api/v1/reports/{video_id}")
    assert detail.status_code == 200
    assert detail.json()["transcript"] is None

    versions = client.get(f"/api/v1/reports/{video_id}/versions").json()
    assert versions["count"] == 1
    assert versions["versions"][0]["run_id"] == "20261101T000000000000Z"

    # A run id is a filename component, so anything path-like is rejected.
    assert client.get(f"/api/v1/reports/{video_id}?run_id=../../etc/passwd").status_code == 400


def test_media_settings_persist_to_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    resp = client.post("/api/v1/settings/media", json={"frame_sample_count": 60})
    assert resp.status_code == 200

    saved = json.loads(media_settings_path().read_text(encoding="utf-8"))
    assert saved == {"frame_sample_count": 60}

    # A restarted process must pick the saved value back up.
    monkeypatch.setattr(settings, "frame_sample_count", 30)
    apply_persisted_media_settings()
    assert settings.frame_sample_count == 60


def test_media_settings_rejects_invalid_values():
    assert (
        client.post("/api/v1/settings/media", json={"frame_sample_count": 500}).status_code == 422
    )


def test_settings_reset_restores_defaults_and_preserves_secrets(tmp_path, monkeypatch):
    from credo.config import Settings, media_settings_path, secrets_settings_path

    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()

    default_frames = Settings().frame_sample_count
    override_frames = 60 if default_frames != 60 else 6
    media_settings_path().write_text(
        json.dumps({"frame_sample_count": override_frames}), encoding="utf-8"
    )
    secrets_settings_path().write_text(
        json.dumps({"openai_api_key": "sk-test-secret"}), encoding="utf-8"
    )
    monkeypatch.setattr(settings, "frame_sample_count", override_frames)

    resp = client.post("/api/v1/settings/reset")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert "media.json" in body["removed"]
    assert "secrets.json" not in body["removed"]

    assert not media_settings_path().exists()
    assert settings.frame_sample_count == default_frames
    assert json.loads(secrets_settings_path().read_text(encoding="utf-8")) == {
        "openai_api_key": "sk-test-secret"
    }


def test_media_settings_do_not_override_transcription_model(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    payload = {
        "enabled": True,
        "provider": "faster-whisper",
        "model": "turbo",
        "language": "auto",
        "task": "transcribe",
        "auto_fallback": True,
        "fallback_provider": "none",
    }
    assert client.post("/api/v1/settings/transcription", json=payload).status_code == 200
    assert client.post("/api/v1/settings/media", json={"frame_sample_count": 60}).status_code == 200
    assert client.get("/api/v1/settings/transcription").json()["model"] == "turbo"


def test_transcription_snapshot_is_isolated(monkeypatch):
    from credo.config import snapshot_transcription_config

    monkeypatch.setattr(settings, "asr_model", "turbo")
    snapshot = snapshot_transcription_config()
    monkeypatch.setattr(settings, "asr_model", "base")
    assert snapshot.model == "turbo"


def test_llm_settings_api():
    resp = client.get("/api/v1/settings/llm")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_provider" in data
    assert "available_providers" in data

    # Test offline test
    resp = client.post("/api/v1/settings/llm/test", json={"provider": "offline"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ollama_models_api():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "models": [{"name": "llama3:latest"}, {"name": "mistral:latest"}]
        }
        resp = client.get("/api/v1/settings/ollama/models?base_url=http://localhost:11434")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "llama3:latest" in data["models"]


@patch("requests.delete")
def test_ollama_model_delete_api(mock_delete):
    mock_delete.return_value.status_code = 200

    resp = client.delete(
        "/api/v1/settings/ollama/models/llama3:latest?base_url=http://localhost:11434"
    )

    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert mock_delete.call_args.kwargs["json"] == {"model": "llama3:latest"}


def test_llm_settings_persist_to_disk(tmp_path, monkeypatch):
    from credo.config import apply_persisted_llm_settings, llm_settings_path

    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "llm_provider", "ollama")

    resp = client.post(
        "/api/v1/settings/llm",
        json={"provider": "openai", "model": "gpt-4o-mini", "base_url": "http://box:11434"},
    )
    assert resp.status_code == 200
    assert resp.json()["active_provider"] == "openai"

    saved = json.loads(llm_settings_path().read_text(encoding="utf-8"))
    assert saved == {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "base_url": "http://box:11434",
    }

    monkeypatch.setattr(settings, "llm_provider", "ollama")
    apply_persisted_llm_settings()
    assert settings.llm_provider == "openai"

    assert client.post("/api/v1/settings/llm", json={"provider": "skynet"}).status_code == 422

    # Restore settings
    settings.llm_provider = "ollama"
    settings.ollama_base_url = "http://127.0.0.1:11434"
    settings.ollama_model = "auto"


def test_system_tools_endpoint():
    resp = client.get("/api/v1/system/tools")
    assert resp.status_code == 200
    data = resp.json()

    # Tools report executable pipeline dependencies only; AI engines live under AI Engine.
    assert set(data) == {"ffmpeg", "ytdlp", "whisper", "cv_forensics", "translation"}
    assert "FFmpeg" in data["ffmpeg"]["name"]
    assert data["ffmpeg"]["status"] in ("ready", "misconfigured", "missing")
    assert data["ytdlp"]["status"] in ("ready", "missing")
    assert data["whisper"]["status"] in ("ready", "disabled", "missing", "misconfigured")
    assert data["translation"]["status"] in ("ready", "disabled", "missing", "misconfigured")
    assert "last_run" in data["ffmpeg"]
    assert "last_run" in data["ytdlp"]
    assert "last_run" in data["whisper"]
    assert "last_run" in data["translation"]
    assert isinstance(data["cv_forensics"]["capabilities"], list)


def test_system_logs_endpoint():
    import logging

    logging.getLogger("credo.test.silent").warning("silent failure probe 42")

    resp = client.get("/api/v1/system/logs?level=WARNING")
    assert resp.status_code == 200
    data = resp.json()
    assert any("silent failure probe 42" in entry["message"] for entry in data["entries"])
    assert "counts" in data

    assert client.delete("/api/v1/system/logs").status_code == 200
    after = client.get("/api/v1/system/logs").json()
    assert after["entries"] == []


def test_ffmpeg_settings_endpoint(tmp_path, monkeypatch):
    from credo.config import tools_settings_path

    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    # Test with empty path -> 422
    assert client.post("/api/v1/settings/tools/ffmpeg", json={"ffmpeg_path": ""}).status_code == 422

    # Test with invalid binary path -> 422
    invalid_path = str(tmp_path / "nonexistent" / "ffmpeg.exe")
    resp_invalid = client.post("/api/v1/settings/tools/ffmpeg", json={"ffmpeg_path": invalid_path})
    assert resp_invalid.status_code == 422

    # Mock valid executable
    with patch("credo.api.app.test_ffmpeg_path", return_value=(True, invalid_path, "7.1-test")):
        resp = client.post("/api/v1/settings/tools/ffmpeg", json={"ffmpeg_path": invalid_path})
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert tools_settings_path().exists()

    # Reset endpoint
    resp_del = client.delete("/api/v1/settings/tools/ffmpeg")
    assert resp_del.status_code == 200
    assert resp_del.json()["ok"] is True


def test_transcription_settings_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    # GET defaults
    resp = client.get("/api/v1/settings/transcription")
    assert resp.status_code == 200
    data = resp.json()
    assert "enabled" in data
    assert "provider" in data
    assert "model" in data
    assert "language" in data
    assert "auto_fallback" in data
    assert "supported_languages" in data
    assert any(lang["code"] == "hi" for lang in data["supported_languages"])

    # POST update settings (e.g. Hindi, Turbo, auto_fallback)
    update_payload = {
        "enabled": True,
        "provider": "faster-whisper",
        "model": "turbo",
        "language": "hi",
        "task": "transcribe",
        "auto_fallback": True,
        "fallback_provider": "openai",
    }
    resp_post = client.post("/api/v1/settings/transcription", json=update_payload)
    assert resp_post.status_code == 200
    res_data = resp_post.json()
    assert res_data["language"] == "hi"
    assert res_data["model"] == "turbo"
    assert res_data["fallback_provider"] == "openai"
    assert res_data["auto_fallback"] is True


def test_report_mask_endpoint(tmp_path, monkeypatch):
    """Verifies that the /api/v1/reports/{video_id}/mask endpoint generates on demand."""
    from PIL import Image

    lake_dir = tmp_path / "content_lake"
    monkeypatch.setattr(settings, "content_lake_dir", str(lake_dir))

    resp_404 = client.get("/api/v1/reports/non_existent_vid/mask?frame=frame_0001.png")
    assert resp_404.status_code == 404

    vid_dir = lake_dir / "vid_test_mask"
    frames_dir = vid_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_path = frames_dir / "frame_0001.png"
    Image.new("RGB", (64, 64), color="blue").save(frame_path)

    resp_mask = client.get("/api/v1/reports/vid_test_mask/mask?frame=frame_0001.png")
    assert resp_mask.status_code == 200
    assert resp_mask.headers["content-type"] == "image/png"
    assert len(resp_mask.content) > 0

    resp_mask_path = client.get("/api/v1/reports/vid_test_mask/masks/frame_0001.png")
    assert resp_mask_path.status_code == 200
    assert resp_mask_path.headers["content-type"] == "image/png"


def test_task_models_routing_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))
    client = TestClient(app)

    # 1. GET task models
    resp_get = client.get("/api/v1/settings/models/tasks")
    assert resp_get.status_code == 200
    data_get = resp_get.json()
    assert "tasks" in data_get
    assert "execution_mode" in data_get
    assert "execution_mode" not in data_get["tasks"]

    # 2. POST save task models
    tasks_payload = dict(data_get["tasks"])
    tasks_payload["execution_mode"] = "sequential"  # Even if frontend erroneously passed it
    resp_post = client.post(
        "/api/v1/settings/models/tasks",
        json={"tasks": tasks_payload, "execution_mode": "parallel"},
    )
    assert resp_post.status_code == 200
    data_post = resp_post.json()
    assert data_post["status"] == "ok"
    assert "tasks" in data_post
    assert "execution_mode" in data_post
    assert "execution_mode" not in data_post["tasks"]
    assert data_post["execution_mode"] == "parallel"

    # 3. POST swap task
    resp_swap = client.post(
        "/api/v1/settings/models/tasks/swap",
        json={"task": "claim_verification"},
    )
    assert resp_swap.status_code == 200
    data_swap = resp_swap.json()
    assert data_swap["status"] == "ok"
    assert "tasks" in data_swap
    assert "execution_mode" in data_swap
    assert "execution_mode" not in data_swap["tasks"]
