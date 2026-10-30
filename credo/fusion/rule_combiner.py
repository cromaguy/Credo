"""Deterministic Weighted Rule Combiner for zero-shot and fallback fusion."""

from statistics import pstdev

from credo.schemas import CredibilityVerdict, DetectorResults


class WeightedRuleCombiner:
    """Calculates credibility score and verdict based on calibrated forensic weights."""

    STRONG_SIGNAL_THRESHOLD = 0.85
    STRONG_SIGNAL_CEILING = 0.39

    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = weights or {
            "claim": 0.25,
            "visual": 0.30,
            "audio": 0.25,
            "splice": 0.20,
        }

    def combine(self, results: DetectorResults) -> tuple[float, CredibilityVerdict, float]:
        """Returns (credibility_score, verdict, confidence_level)."""
        claim_term = results.claim.claim_confidence * self.weights["claim"]
        visual_term = (1.0 - results.visual.visual_fake_score) * self.weights["visual"]
        audio_term = (1.0 - results.audio.audio_fake_score) * self.weights["audio"]
        splice_term = (1.0 - results.splice.sync_error_rate) * self.weights["splice"]

        credibility_score = max(0.0, min(1.0, claim_term + visual_term + audio_term + splice_term))

        strongest_anomaly = max(
            results.visual.visual_fake_score,
            results.audio.audio_fake_score,
            results.splice.sync_error_rate,
            1.0 - results.claim.claim_confidence,
        )
        if strongest_anomaly >= self.STRONG_SIGNAL_THRESHOLD:
            credibility_score = min(credibility_score, self.STRONG_SIGNAL_CEILING)

        if credibility_score < 0.40:
            verdict = CredibilityVerdict.HIGH_RISK_MANIPULATED
        elif credibility_score < 0.70:
            verdict = CredibilityVerdict.SUSPICIOUS
        else:
            verdict = CredibilityVerdict.CREDIBLE

        signals = [
            results.claim.claim_confidence,
            1.0 - results.visual.visual_fake_score,
            1.0 - results.audio.audio_fake_score,
            1.0 - results.splice.sync_error_rate,
        ]
        spread = pstdev(signals)
        confidence_level = max(0.55, min(0.95, 0.55 + 0.40 * (1.0 - min(1.0, spread / 0.35))))

        return credibility_score, verdict, round(confidence_level, 3)
