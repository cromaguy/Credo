"""Deterministic Weighted Rule Combiner for zero-shot and fallback fusion."""

from statistics import pstdev

from credo.content_profile import CREATIVE_CONTENT_TYPES
from credo.schemas import CredibilityVerdict, DetectorResults


class WeightedRuleCombiner:
    """Calculates credibility score and verdict based on calibrated forensic weights."""

    STRONG_SIGNAL_THRESHOLD = 0.85
    STRONG_SIGNAL_CEILING = 0.39

    ANIMATED_WEIGHTS = {"claim": 0.50, "visual": 0.10, "audio": 0.20, "splice": 0.20}
    PERFORMANCE_WEIGHTS = {"claim": 0.45, "visual": 0.15, "audio": 0.20, "splice": 0.20}
    COMPRESSED_PLATFORM_WEIGHTS = {"claim": 0.32, "visual": 0.18, "audio": 0.30, "splice": 0.20}

    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = weights or {
            "claim": 0.25,
            "visual": 0.30,
            "audio": 0.25,
            "splice": 0.20,
        }

    def _weights_for(self, profile, ingestion=None) -> dict[str, float]:
        if profile is not None:
            if getattr(profile, "is_animated", False):
                return self.ANIMATED_WEIGHTS
            if getattr(profile, "is_performance", False):
                return self.PERFORMANCE_WEIGHTS
        if ingestion is not None:
            from credo.schemas import PlatformSource

            platform = getattr(ingestion, "platform", None)
            bitrate_kbps = getattr(ingestion, "bitrate_kbps", None)
            if platform in (PlatformSource.TIKTOK, PlatformSource.INSTAGRAM, PlatformSource.X) or (
                bitrate_kbps is not None and bitrate_kbps < 1_500
            ):
                return self.COMPRESSED_PLATFORM_WEIGHTS
        return self.weights

    def combine(
        self, results: DetectorResults, profile=None, ingestion=None
    ) -> tuple[float, CredibilityVerdict, float]:
        """Returns (credibility_score, verdict, confidence_level)."""
        weights = self._weights_for(profile, ingestion=ingestion)
        is_satire = (
            bool(getattr(results.claim, "is_satire_or_entertainment", False))
            or getattr(results.claim, "content_type", "") in CREATIVE_CONTENT_TYPES
        )

        claim_signal = results.claim.claim_confidence
        if str(results.claim.veracity_label).strip().lower() == "refuted":
            claim_signal = min(claim_signal, 0.20)

        creative = bool(profile and (profile.is_animated or profile.is_performance))
        if is_satire:
            effective_splice_error = min(results.splice.sync_error_rate, 0.15)
            effective_claim_confidence = max(claim_signal, 0.88)

            claim_term = effective_claim_confidence * weights["claim"]
            visual_term = (1.0 - results.visual.visual_fake_score) * weights["visual"]
            audio_term = (1.0 - results.audio.audio_fake_score) * weights["audio"]
            splice_term = (1.0 - effective_splice_error) * weights["splice"]

            credibility_score = max(
                0.0, min(1.0, claim_term + visual_term + audio_term + splice_term)
            )

            deepfake_anomaly = max(
                results.visual.visual_fake_score,
                results.audio.audio_fake_score,
            )
            strongest_signal = (
                max(results.audio.audio_fake_score, 1.0 - claim_signal)
                if creative
                else max(deepfake_anomaly, 1.0 - claim_signal)
            )
            if strongest_signal >= self.STRONG_SIGNAL_THRESHOLD:
                credibility_score = min(credibility_score, self.STRONG_SIGNAL_CEILING)

            signals = [
                effective_claim_confidence,
                1.0 - results.visual.visual_fake_score,
                1.0 - results.audio.audio_fake_score,
                1.0 - effective_splice_error,
            ]
        else:
            claim_term = claim_signal * weights["claim"]
            visual_term = (1.0 - results.visual.visual_fake_score) * weights["visual"]
            audio_term = (1.0 - results.audio.audio_fake_score) * weights["audio"]
            splice_term = (1.0 - results.splice.sync_error_rate) * weights["splice"]

            credibility_score = max(
                0.0, min(1.0, claim_term + visual_term + audio_term + splice_term)
            )

            candidates = [
                results.visual.visual_fake_score,
                results.audio.audio_fake_score,
                results.splice.sync_error_rate,
                1.0 - claim_signal,
            ]
            if creative:
                candidates = [results.audio.audio_fake_score, 1.0 - claim_signal]
            strongest_anomaly = max(candidates)
            if strongest_anomaly >= self.STRONG_SIGNAL_THRESHOLD:
                credibility_score = min(credibility_score, self.STRONG_SIGNAL_CEILING)

            signals = [
                claim_signal,
                1.0 - results.visual.visual_fake_score,
                1.0 - results.audio.audio_fake_score,
                1.0 - results.splice.sync_error_rate,
            ]

        if credibility_score < 0.40:
            verdict = CredibilityVerdict.HIGH_RISK_MANIPULATED
        elif credibility_score < 0.70:
            verdict = CredibilityVerdict.SUSPICIOUS
        else:
            verdict = CredibilityVerdict.CREDIBLE

        spread = float(pstdev(signals)) if len(signals) > 1 else 0.0
        confidence = max(0.1, min(0.98, 1.0 - spread))
        return round(credibility_score, 4), verdict, round(confidence, 4)
