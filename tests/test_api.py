"""Tests for Credo FastAPI REST API endpoints."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from credo.api.app import app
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
