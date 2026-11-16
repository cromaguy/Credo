"""Deterministic Weighted Rule Combiner for zero-shot and fallback fusion."""

from statistics import pstdev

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
                return dict(self.ANIMATED_WEIGHTS)
            if getattr(profile, "is_performance", False):
                return dict(self.PERFORMANCE_WEIGHTS)
        if ingestion is not None:
            from credo.schemas import PlatformSource

            platform = getattr(ingestion, "platform", None)
            bitrate_kbps = getattr(ingestion, "bitrate_kbps", None)
            if platform in (PlatformSource.TIKTOK, PlatformSource.INSTAGRAM, PlatformSource.X) or (
                bitrate_kbps is not None and bitrate_kbps < 1_500
            ):
                return dict(self.COMPRESSED_PLATFORM_WEIGHTS)
        return dict(self.weights)

    def _measured_weights(
        self, weights: dict[str, float], results: DetectorResults
    ) -> tuple[dict[str, float], bool, bool]:
        splice_measured = bool(
            getattr(results.splice, "sync_measurable", False)
            or getattr(results.splice, "cuts_measurable", False)
        )
        metrics = getattr(results.audio, "metrics", {}) or {}
        coverage_value = metrics.get("coverage_ratio")
        coverage_ratio = float(coverage_value) if coverage_value is not None else 1.0
        audio_measured = coverage_ratio >= 0.50

        effective = dict(weights)
        if not splice_measured:
            effective.pop("splice", None)
        if not audio_measured:
            effective.pop("audio", None)
        if not effective:
            effective = {"claim": 0.5, "visual": 0.5}

        total = sum(effective.values()) or 1.0
        effective = {key: value / total for key, value in effective.items()}
        return effective, audio_measured, splice_measured

    def combine(
        self, results: DetectorResults, profile=None, ingestion=None
    ) -> tuple[float, CredibilityVerdict, float]:
        """Returns (credibility_score, verdict, detector_agreement)."""
        weights, audio_measured, splice_measured = self._measured_weights(
            self._weights_for(profile, ingestion=ingestion), results
        )

        claim_signal = float(results.claim.claim_confidence)
        if str(results.claim.veracity_label).strip().lower() == "refuted":
            claim_signal = min(claim_signal, 0.20)

        claim_term = claim_signal * weights.get("claim", 0.0)
        visual_term = (1.0 - results.visual.visual_fake_score) * weights.get("visual", 0.0)
        audio_term = (1.0 - results.audio.audio_fake_score) * weights.get("audio", 0.0)
        splice_term = (1.0 - results.splice.sync_error_rate) * weights.get("splice", 0.0)

        credibility_score = max(
            0.0, min(1.0, claim_term + visual_term + audio_term + splice_term)
        )

        creative = bool(profile and (profile.is_animated or profile.is_performance))
        candidates = [1.0 - claim_signal]
        if not creative:
            candidates.append(results.visual.visual_fake_score)
        if audio_measured:
            candidates.append(results.audio.audio_fake_score)
        if splice_measured:
            candidates.append(results.splice.sync_error_rate)
        if max(candidates) >= self.STRONG_SIGNAL_THRESHOLD:
            credibility_score = min(credibility_score, self.STRONG_SIGNAL_CEILING)

        signals = [claim_signal, 1.0 - results.visual.visual_fake_score]
        if audio_measured:
            signals.append(1.0 - results.audio.audio_fake_score)
        if splice_measured:
            signals.append(1.0 - results.splice.sync_error_rate)

        if credibility_score < 0.40:
            verdict = CredibilityVerdict.HIGH_RISK_MANIPULATED
        elif credibility_score < 0.70:
            verdict = CredibilityVerdict.SUSPICIOUS
        else:
            verdict = CredibilityVerdict.CREDIBLE

        spread = float(pstdev(signals)) if len(signals) > 1 else 0.0
        confidence = max(0.1, min(0.98, 1.0 - spread))
        return round(credibility_score, 4), verdict, round(confidence, 4)
