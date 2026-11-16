"""Level 3.1: Enhanced Meta-Learner (XGBoost / Random Forest)."""

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from credo.config import settings
from credo.content_profile import profile_for_ingestion
from credo.schemas import CredibilityVerdict, DetectorResults, IngestionResult

from .rule_combiner import WeightedRuleCombiner

logger = logging.getLogger(__name__)


class MetaLearner:
    """Combines forensic scores using an ensemble classifier trained on labeled real/fake media."""

    SATURATED_LOW = 0.05
    SATURATED_HIGH = 0.95
    MAX_RULE_DISAGREEMENT = 0.25

    FEATURE_NAMES = (
        "claim_confidence",
        "visual_fake_score",
        "audio_fake_score",
        "sync_error_rate",
        "sync_offset_abs_ms",
        "compression_rate",
    )

    def __init__(self, weights_path: str | None = None):
        self.weights_path = Path(weights_path or f"{settings.weights_dir}/fusion/meta_learner.json")
        self.rf_path = self.weights_path.parent / "meta_learner_rf.pkl"
        self.model: Any = None
        self.rf_model: Any = None
        self.fallback = WeightedRuleCombiner()
        self.last_used_model = False
        self._load_model()

    def _load_model(self) -> None:
        """Loads the XGBoost booster, falling back to the trainer's Random Forest.

        Only weights written by ``scripts/train_meta_learner.py`` belong in this
        directory: unpickling executes code, so never point ``WEIGHTS_DIR`` at
        untrusted files.
        """
        if self.weights_path.exists():
            try:
                import xgboost as xgb

                self.model = xgb.Booster()
                self.model.load_model(str(self.weights_path))
                logger.info(f"Loaded XGBoost Meta-Learner weights from {self.weights_path}")
            except Exception as e:
                logger.warning(f"Failed to load XGBoost model: {e}.")
                # The empty Booster built above survives a failed load, and the
                # check below only asks whether a model exists. Drop it so a
                # corrupt booster JSON still falls through to the Random Forest.
                self.model = None

        if self.model is not None or not self.rf_path.exists():
            return

        try:
            with open(self.rf_path, "rb") as f:
                candidate = pickle.load(f)

            if not callable(getattr(candidate, "predict_proba", None)):
                raise TypeError(f"{type(candidate).__name__} has no predict_proba()")
            n_features = getattr(candidate, "n_features_in_", None)
            if n_features is not None and int(n_features) != len(self.FEATURE_NAMES):
                raise ValueError(
                    f"model expects {n_features} features, the pipeline supplies "
                    f"{len(self.FEATURE_NAMES)}"
                )

            self.rf_model = candidate
            logger.info(f"Loaded Random Forest Meta-Learner weights from {self.rf_path}")
        except Exception as e:
            logger.warning(f"Failed to load Random Forest model: {e}. Using rule combiner.")

    def extract_feature_vector(
        self, ingestion: IngestionResult, results: DetectorResults
    ) -> dict[str, float]:
        """Maps multimodal detector outputs into a tabular feature dictionary."""
        return {
            "claim_confidence": float(results.claim.claim_confidence),
            "visual_fake_score": float(results.visual.visual_fake_score),
            "audio_fake_score": float(results.audio.audio_fake_score),
            "sync_error_rate": float(results.splice.sync_error_rate),
            "sync_offset_abs_ms": float(abs(results.splice.sync_offset_ms)),
            "compression_rate": float(results.visual.compression_rate),
        }

    def _combine_probability(
        self,
        model_name: str,
        fake_prob: float,
        rule_score: float,
        rule_verdict: CredibilityVerdict,
        rule_conf: float,
        features: dict[str, float],
    ) -> tuple[float, CredibilityVerdict, float, dict[str, float]]:
        """Applies the safety guards to a model probability, else uses the rules."""
        credibility = max(0.0, min(1.0, 1.0 - fake_prob))

        saturated = fake_prob < self.SATURATED_LOW or fake_prob > self.SATURATED_HIGH
        contradicts_detectors = abs(credibility - rule_score) > self.MAX_RULE_DISAGREEMENT
        if saturated or contradicts_detectors:
            logger.warning(
                f"{model_name} output {credibility:.3f} is saturated or contradicts the "
                f"detectors; using the rule combiner score ({rule_score:.3f}) instead."
            )
            self.last_used_model = False
            return rule_score, rule_verdict, rule_conf, features

        if credibility < 0.40:
            verdict = CredibilityVerdict.HIGH_RISK_MANIPULATED
        elif credibility < 0.70:
            verdict = CredibilityVerdict.SUSPICIOUS
        else:
            verdict = CredibilityVerdict.CREDIBLE

        self.last_used_model = True
        return credibility, verdict, rule_conf, features

    def predict(
        self, ingestion: IngestionResult, results: DetectorResults
    ) -> tuple[float, CredibilityVerdict, float, dict[str, float]]:
        """
        Synthesizes credibility score, verdict, confidence, and feature attributions.
        Returns: (credibility_score, verdict, confidence_level, feature_vector)
        """
        features = self.extract_feature_vector(ingestion, results)
        profile = profile_for_ingestion(ingestion)
        rule_score, rule_verdict, rule_conf = self.fallback.combine(
            results, profile=profile, ingestion=ingestion
        )

        metrics = getattr(results.audio, "metrics", {}) or {}
        coverage_value = metrics.get("coverage_ratio")
        audio_coverage = float(coverage_value) if coverage_value is not None else 1.0
        splice_measured = bool(
            getattr(results.splice, "sync_measurable", False)
            or getattr(results.splice, "cuts_measurable", False)
        )
        if audio_coverage < 0.50 or not splice_measured:
            logger.warning(
                "Meta-Learner inputs are incomplete (audio coverage %.1f%%, splice measured=%s); "
                "using the rule combiner score (%.3f) instead.",
                audio_coverage * 100,
                splice_measured,
                rule_score,
            )
            self.last_used_model = False
            return rule_score, rule_verdict, rule_conf, features

        feature_values = [features[name] for name in self.FEATURE_NAMES]

        if self.model is not None:
            try:
                import xgboost as xgb

                dmatrix = xgb.DMatrix(
                    np.array([feature_values]), feature_names=list(self.FEATURE_NAMES)
                )
                fake_prob = float(self.model.predict(dmatrix)[0])
                return self._combine_probability(
                    "XGBoost", fake_prob, rule_score, rule_verdict, rule_conf, features
                )
            except Exception as e:
                logger.warning(f"XGBoost inference error: {e}.")

        if self.rf_model is not None:
            try:
                probabilities = self.rf_model.predict_proba([feature_values])
                fake_prob = float(probabilities[0][1])
                return self._combine_probability(
                    "Random Forest", fake_prob, rule_score, rule_verdict, rule_conf, features
                )
            except Exception as e:
                logger.warning(f"Random Forest inference error: {e}.")

        self.last_used_model = False
        return rule_score, rule_verdict, rule_conf, features
