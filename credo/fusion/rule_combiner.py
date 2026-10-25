"""Deterministic Weighted Rule Combiner for zero-shot and fallback fusion."""

from credo.schemas import CredibilityVerdict, DetectorResults


class WeightedRuleCombiner:
    """Calculates credibility score and verdict based on calibrated forensic weights."""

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

        if credibility_score < 0.40:
            verdict = CredibilityVerdict.HIGH_RISK_MANIPULATED
        elif credibility_score < 0.70:
            verdict = CredibilityVerdict.SUSPICIOUS
        else:
            verdict = CredibilityVerdict.CREDIBLE

        confidence_level = 0.92
        return credibility_score, verdict, confidence_level
