"""Level 2.1: Claim & Intent Verifier."""

import logging

from credo.detectors.llm_client import BaseLLMClient
from credo.schemas import ClaimVerifierResult, IngestionResult, PreprocessedFeatures

from .base import BaseDetector

logger = logging.getLogger(__name__)


class ClaimVerifier(BaseDetector):
    """Detects contextual mismatches, false claims, and historical recycling via RAG & CLIP."""

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        from .llm_client import get_llm_client

        self.llm_client = get_llm_client()

    def analyze(
        self,
        ingestion: IngestionResult,
        features: PreprocessedFeatures,
        llm_client: BaseLLMClient | None = None,
        forensic_context: str = "",
    ) -> ClaimVerifierResult:
        active_client = llm_client or self.llm_client
        claim_text = features.full_transcript_text or ingestion.title or ""
        context_str = f"Title: {ingestion.title or ''}. Description: {ingestion.description or ''}"
        upload_meta = {
            "platform": ingestion.platform.value,
            "upload_timestamp": ingestion.upload_timestamp,
            "duration_seconds": ingestion.duration_seconds,
        }

        eval_result = active_client.verify_claim(
            claim_text=claim_text,
            context=context_str,
            upload_metadata=upload_meta,
            forensic_context=forensic_context,
        )

        return ClaimVerifierResult(
            claim_confidence=float(eval_result.get("claim_confidence", 0.5)),
            veracity_label=eval_result.get("veracity_label", "Supported"),
            retrieved_evidence=eval_result.get("retrieved_evidence", []),
            reasoning_trace=eval_result.get("reasoning_trace", ""),
            matched_historical_events=eval_result.get("matched_historical_events", []),
        )
