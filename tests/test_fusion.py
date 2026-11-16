"""Unit tests for Level 3: Fusion Engine & Explainability."""

import pickle

import numpy as np
import pytest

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


class _FixedProbaModel:
    """Stands in for a trained scikit-learn classifier with a fixed output."""

    def __init__(self, fake_probability: float):
        self.fake_probability = fake_probability
        self.n_features_in_ = len(MetaLearner.FEATURE_NAMES)

    def predict_proba(self, rows):
        return np.array([[1.0 - self.fake_probability, self.fake_probability]] * len(rows))


def create_ingestion():
    return IngestionResult(
        video_id="v_1",
        source_url="https://youtube.com/shorts/benchmark_clip_001",
        platform=PlatformSource.YOUTUBE,
        local_video_path="/tmp/v.mp4",
    )


def create_credible_detector_results():
    return DetectorResults(
        claim=ClaimVerifierResult(claim_confidence=0.92, veracity_label="Supported"),
        visual=VisualDetectorResult(visual_fake_score=0.08),
        audio=AudioDetectorResult(audio_fake_score=0.10),
        splice=SpliceDetectorResult(sync_error_rate=0.05, sync_offset_ms=10),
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


def test_unmeasured_signals_are_excluded_from_fusion():
    results = DetectorResults(
        claim=ClaimVerifierResult(claim_confidence=0.92, veracity_label="Supported"),
        visual=VisualDetectorResult(visual_fake_score=0.08),
        audio=AudioDetectorResult(audio_fake_score=0.90, voice_clone_label=1, metrics={"coverage_ratio": 0.04}),
        splice=SpliceDetectorResult(
            sync_error_rate=0.90,
            sync_offset_ms=0,
            sync_measurable=False,
            cuts_measurable=False,
            ssim_drop_flag=True,
            cut_timestamps_seconds=[],
        ),
    )
    score, verdict, _ = WeightedRuleCombiner().combine(results)
    assert score == pytest.approx(0.92, abs=0.001)
    assert verdict == CredibilityVerdict.CREDIBLE


def test_meta_learner_skips_model_when_inputs_are_unmeasured(tmp_path):
    fusion_dir = tmp_path / "fusion"
    fusion_dir.mkdir()
    with open(fusion_dir / "meta_learner_rf.pkl", "wb") as f:
        pickle.dump(_FixedProbaModel(0.10), f)

    learner = MetaLearner(weights_path=str(fusion_dir / "meta_learner.json"))
    results = DetectorResults(
        claim=ClaimVerifierResult(claim_confidence=0.92, veracity_label="Supported"),
        visual=VisualDetectorResult(visual_fake_score=0.08),
        audio=AudioDetectorResult(audio_fake_score=0.90, metrics={"coverage_ratio": 0.04}),
        splice=SpliceDetectorResult(
            sync_error_rate=0.50,
            sync_measurable=False,
            cuts_measurable=False,
        ),
    )

    score, verdict, _, _ = learner.predict(create_ingestion(), results)

    assert learner.last_used_model is False
    assert score == pytest.approx(WeightedRuleCombiner().combine(results)[0])
    assert verdict == CredibilityVerdict.CREDIBLE


def test_meta_learner_prediction():
    ingestion = create_ingestion()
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


def test_meta_learner_loads_random_forest_when_booster_missing(tmp_path):
    fusion_dir = tmp_path / "fusion"
    fusion_dir.mkdir()
    with open(fusion_dir / "meta_learner_rf.pkl", "wb") as f:
        pickle.dump(_FixedProbaModel(0.15), f)

    learner = MetaLearner(weights_path=str(fusion_dir / "meta_learner.json"))

    assert learner.model is None
    assert learner.rf_model is not None

    score, verdict, _, _ = learner.predict(create_ingestion(), create_credible_detector_results())

    assert learner.last_used_model is True
    assert score == pytest.approx(0.85)
    assert verdict == CredibilityVerdict.CREDIBLE


def test_random_forest_loads_when_booster_is_corrupt(tmp_path):
    fusion_dir = tmp_path / "fusion"
    fusion_dir.mkdir()
    (fusion_dir / "meta_learner.json").write_text("not a booster", encoding="utf-8")
    with open(fusion_dir / "meta_learner_rf.pkl", "wb") as f:
        pickle.dump(_FixedProbaModel(0.15), f)

    learner = MetaLearner(weights_path=str(fusion_dir / "meta_learner.json"))

    assert learner.model is None
    assert learner.rf_model is not None


def test_random_forest_saturated_output_falls_back_to_rules(tmp_path):
    fusion_dir = tmp_path / "fusion"
    fusion_dir.mkdir()
    with open(fusion_dir / "meta_learner_rf.pkl", "wb") as f:
        pickle.dump(_FixedProbaModel(0.999), f)

    learner = MetaLearner(weights_path=str(fusion_dir / "meta_learner.json"))
    results = create_credible_detector_results()
    expected_score, expected_verdict, expected_conf = WeightedRuleCombiner().combine(results)

    score, verdict, conf, _ = learner.predict(create_ingestion(), results)

    assert learner.last_used_model is False
    assert score == pytest.approx(expected_score)
    assert verdict == expected_verdict
    assert conf == pytest.approx(expected_conf)


def test_random_forest_with_wrong_feature_count_is_ignored(tmp_path):
    fusion_dir = tmp_path / "fusion"
    fusion_dir.mkdir()
    model = _FixedProbaModel(0.15)
    model.n_features_in_ = 4
    with open(fusion_dir / "meta_learner_rf.pkl", "wb") as f:
        pickle.dump(model, f)

    learner = MetaLearner(weights_path=str(fusion_dir / "meta_learner.json"))
    learner.predict(create_ingestion(), create_credible_detector_results())

    assert learner.rf_model is None
    assert learner.last_used_model is False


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


def test_platform_aware_dynamic_calibration():
    from credo.schemas import PlatformSource

    combiner = WeightedRuleCombiner()

    standard_ingest = create_ingestion()
    w_standard = combiner._weights_for(None, ingestion=standard_ingest)
    assert w_standard["visual"] == 0.30

    tiktok_ingest = IngestionResult(
        video_id="vid_tiktok_01",
        source_url="https://tiktok.com/@user/video/123",
        platform=PlatformSource.TIKTOK,
        local_video_path="/tmp/tiktok.mp4",
        bitrate=800_000,
    )
    w_tiktok = combiner._weights_for(None, ingestion=tiktok_ingest)
    assert w_tiktok["visual"] < 0.30
    assert w_tiktok["audio"] > 0.25
