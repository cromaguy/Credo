"""Level 3.1: Enhanced Meta-Learner (XGBoost / Random Forest)."""

import logging
from pathlib import Path

import numpy as np

from credo.config import settings
from credo.schemas import CredibilityVerdict, DetectorResults, IngestionResult

from .rule_combiner import WeightedRuleCombiner

logger = logging.getLogger(__name__)


class MetaLearner:
    """Combines forensic scores using an ensemble classifier trained on labeled real/fake media."""

    SATURATED_LOW = 0.05
    SATURATED_HIGH = 0.95
    MAX_RULE_DISAGREEMENT = 0.25

    def __init__(self, weights_path: str | None = None):
        self.weights_path = Path(weights_path or f"{settings.weights_dir}/fusion/meta_learner.json")
        self.model = None
        self.fallback = WeightedRuleCombiner()
        self.last_used_model = False
        self._load_model()

    def _load_model(self):
        if self.weights_path.exists():
            try:
                import xgboost as xgb

                self.model = xgb.Booster()
                self.model.load_model(str(self.weights_path))
                logger.info(f"Loaded XGBoost Meta-Learner weights from {self.weights_path}")
            except Exception as e:
                logger.warning(f"Failed to load XGBoost model: {e}. Using rule combiner.")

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

    def predict(
        self, ingestion: IngestionResult, results: DetectorResults
    ) -> tuple[float, CredibilityVerdict, float, dict[str, float]]:
        """
        Synthesizes credibility score, verdict, confidence, and feature attributions.
        Returns: (credibility_score, verdict, confidence_level, feature_vector)
        """
        features = self.extract_feature_vector(ingestion, results)
        rule_score, rule_verdict, rule_conf = self.fallback.combine(results)

        if self.model is None:
            self.last_used_model = False
            return rule_score, rule_verdict, rule_conf, features

        try:
            import xgboost as xgb

            feature_names = [
                "claim_confidence",
                "visual_fake_score",
                "audio_fake_score",
                "sync_error_rate",
                "sync_offset_abs_ms",
                "compression_rate",
            ]
            feature_vals = np.array(
                [
                    [
                        features["claim_confidence"],
                        features["visual_fake_score"],
                        features["audio_fake_score"],
                        features["sync_error_rate"],
                        features["sync_offset_abs_ms"],
                        features["compression_rate"],
                    ]
                ]
            )
            dmatrix = xgb.DMatrix(feature_vals, feature_names=feature_names)
            fake_prob = float(self.model.predict(dmatrix)[0])
            credibility = max(0.0, min(1.0, 1.0 - fake_prob))

            saturated = fake_prob < self.SATURATED_LOW or fake_prob > self.SATURATED_HIGH
            contradicts_detectors = abs(credibility - rule_score) > self.MAX_RULE_DISAGREEMENT
            if saturated or contradicts_detectors:
                logger.warning(
                    f"Meta-learner output {credibility:.3f} is saturated or contradicts the "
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
        except Exception as e:
            logger.warning(f"XGBoost inference error: {e}. Using rule combiner fallback.")
            self.last_used_model = False
            return rule_score, rule_verdict, rule_conf, features
