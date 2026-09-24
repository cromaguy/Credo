"""Unit tests for Credo Pydantic schemas and data contracts."""

import pytest

from credo.schemas import (
    ClaimVerifierResult,
    CredibilityVerdict,
    EvidenceItem,
    IngestionResult,
    PlatformSource,
    TrustScoreCard,
    VisualDetectorResult,
)


def test_ingestion_result_schema():
    ingestion = IngestionResult(
        video_id="test_001",
        source_url="https://youtube.com/shorts/sample",
        platform=PlatformSource.YOUTUBE,
        local_video_path="/tmp/video.mp4",
        title="Test Reel",
        duration_seconds=15.0,
    )
    assert ingestion.video_id == "test_001"
    assert ingestion.platform == PlatformSource.YOUTUBE
    assert ingestion.fps == 30.0


def test_claim_verifier_result_schema():
    claim = ClaimVerifierResult(
        claim_confidence=0.85,
        veracity_label="Supported",
        retrieved_evidence=["Article 1", "Article 2"],
        reasoning_trace="Claims verified by historical registry.",
    )
    assert claim.claim_confidence == 0.85
    assert claim.veracity_label == "Supported"

    # Test out-of-bounds validation
    with pytest.raises(ValueError):
        ClaimVerifierResult(
            claim_confidence=1.5,  # must be <= 1.0
            veracity_label="Supported",
        )


def test_visual_detector_result_schema():
    visual = VisualDetectorResult(
        visual_fake_score=0.92, forgery_type="FaceSwap", compression_rate=0.4
    )
    assert visual.visual_fake_score == 0.92
    assert visual.forgery_type == "FaceSwap"


def test_trust_score_card_schema():
    card = TrustScoreCard(
        video_id="test_vid_123",
        source_url="https://instagram.com/reel/123",
        credibility_score=0.25,
        verdict=CredibilityVerdict.HIGH_RISK_MANIPULATED,
        confidence_level=0.95,
        shap_attributions={"visual_artifacts": 0.35},
        detector_breakdown={},
        evidence_trail=[
            EvidenceItem(modality="visual", confidence=0.9, description="Face boundary artifact")
        ],
        generated_at="2026-09-23T22:00:00Z",
    )
    assert card.credibility_score == 0.25
    assert card.verdict == CredibilityVerdict.HIGH_RISK_MANIPULATED
    assert len(card.evidence_trail) == 1
