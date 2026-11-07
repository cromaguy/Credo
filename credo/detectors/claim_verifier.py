"""Level 2.1: Claim & Intent Verifier."""

import logging

from credo.config import settings
from credo.detectors.llm_client import BaseLLMClient
from credo.detectors.rag.fact_check_client import search_fact_checks
from credo.errors import PipelineToolError
from credo.schemas import ClaimVerifierResult, IngestionResult, PreprocessedFeatures

from .base import BaseDetector

logger = logging.getLogger(__name__)

MAX_FACT_CHECK_EVIDENCE = 3


class ClaimVerifier(BaseDetector):
    """Detects contextual mismatches, false claims, and historical recycling via RAG & CLIP."""

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        from .llm_client import get_llm_client

        self.llm_client = get_llm_client()

    def _fact_check_lookup(self, query: str) -> tuple[list[str], str]:
        """Returns ClaimReview evidence and a reasoning-trace note; never raises.

        The lookup is supporting evidence, so a missing key, an exhausted quota or an
        unreachable API must not fail a scan that already has measured detectors.
        """
        api_key = (settings.fact_check_api_key or "").strip()
        if not api_key:
            return [], ""

        try:
            matches = search_fact_checks(query, api_key)
        except PipelineToolError as error:
            logger.warning("Fact-check retrieval skipped: %s", error)
            return [], f"\nFact-check lookup unavailable: {error}"

        if not matches:
            return [], "\nFact-check lookup returned no matching ClaimReview record."
        evidence = [match.describe() for match in matches[:MAX_FACT_CHECK_EVIDENCE]]
        return evidence, f"\nRetrieved {len(matches)} ClaimReview record(s)."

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
            "uploader": ingestion.uploader or "",
        }

        eval_result = active_client.verify_claim(
            claim_text=claim_text,
            context=context_str,
            upload_metadata=upload_meta,
            forensic_context=forensic_context,
        )

        content_type = str(eval_result.get("content_type") or "factual_claim")
        is_satire = bool(eval_result.get("is_satire_or_entertainment", False))
        if is_satire and content_type == "factual_claim":
            content_type = "satire_or_parody"
        content_summary = str(eval_result.get("content_summary") or "").strip()

        if is_satire:
            fact_check_evidence = [
                "Fact-check registry: Satirical entertainment / parody; exempt from factual claim dispute records."
            ]
            trace_note = ""
        else:
            fact_check_evidence, trace_note = self._fact_check_lookup(
                (claim_text or context_str).strip()
            )

        reasoning_trace = str(eval_result.get("reasoning_trace") or "")

        return ClaimVerifierResult(
            claim_confidence=float(eval_result.get("claim_confidence", 0.5)),
            veracity_label=eval_result.get("veracity_label", "Supported"),
            content_type=content_type,
            is_satire_or_entertainment=is_satire,
            content_summary=content_summary,
            retrieved_evidence=[
                *fact_check_evidence,
                *list(eval_result.get("retrieved_evidence") or []),
            ],
            reasoning_trace=(reasoning_trace + trace_note).strip(),
            matched_historical_events=list(eval_result.get("matched_historical_events") or []),
        )
