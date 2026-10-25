"""Unit tests for Level 3: Fusion Engine & Explainability."""

from credo.fusion.explainer import SHAPExplainer
from credo.fusion.meta_learner import MetaLearner
from credo.fusion.rule_combiner import WeightedRuleCombiner
from credo.schemas import (
    AudioDetectorResult,
    ClaimVerifierResult,
    CredibilityVerdict,
    DetectorResults,
    IngestionResult,
    PlatformSource,
    SpliceDetectorResult,
    VisualDetectorResult,
)


def create_benchmark_detector_results():
    return DetectorResults(
        claim=ClaimVerifierResult(claim_confidence=0.2, veracity_label="Refuted"),
        visual=VisualDetectorResult(visual_fake_score=0.8, forgery_type="FaceSwap"),
        audio=AudioDetectorResult(audio_fake_score=0.85, voice_clone_label=1),
        splice=SpliceDetectorResult(sync_error_rate=0.7, sync_offset_ms=250, ssim_drop_flag=True),
    )


def test_weighted_rule_combiner():
    results = create_benchmark_detector_results()
    combiner = WeightedRuleCombiner()
    score, verdict, conf = combiner.combine(results)
    assert 0.0 <= score <= 1.0
    assert verdict == CredibilityVerdict.HIGH_RISK_MANIPULATED
    assert conf > 0.8


def test_meta_learner_prediction():
    ingestion = IngestionResult(
        video_id="v_1",
        source_url="https://youtube.com/shorts/benchmark_clip_001",
        platform=PlatformSource.YOUTUBE,
        local_video_path="/tmp/v.mp4",
    )
    results = create_benchmark_detector_results()
    learner = MetaLearner()
    score, verdict, conf, features = learner.predict(ingestion, results)
    assert 0.0 <= score <= 1.0
    assert verdict in [
        CredibilityVerdict.CREDIBLE,
        CredibilityVerdict.SUSPICIOUS,
        CredibilityVerdict.HIGH_RISK_MANIPULATED,
    ]
    assert "visual_fake_score" in features


def test_shap_explainer():
    features = {
        "visual_fake_score": 0.85,
        "audio_fake_score": 0.80,
        "claim_confidence": 0.20,
        "sync_error_rate": 0.70,
    }
    explainer = SHAPExplainer()
    attributions = explainer.explain(features)
    assert "visual_artifacts" in attributions
    assert attributions["visual_artifacts"] > 0
