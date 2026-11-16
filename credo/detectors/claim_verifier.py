"""Level 2.1: Claim & Intent Verifier."""

import logging
import re

from credo.config import settings
from credo.content_profile import CONTENT_TYPE_BY_GENRE, FICTION_GENRES, profile_for_ingestion
from credo.detectors.llm_client import BaseLLMClient
from credo.detectors.rag.fact_check_client import search_fact_checks
from credo.detectors.rag.multimodal_embeddings import get_multimodal_embedder
from credo.errors import PipelineToolError
from credo.schemas import ClaimVerifierResult, IngestionResult, PreprocessedFeatures

from .base import BaseDetector

logger = logging.getLogger(__name__)

MAX_FACT_CHECK_EVIDENCE = 3

ENTERTAINMENT_CONTENT_TYPES = {genre: CONTENT_TYPE_BY_GENRE[genre] for genre in FICTION_GENRES}


def _is_unsupported_signal_claim(text: str) -> bool:
    lower = text.lower()
    if "audio score" in lower:
        return True
    if "a/v offset" in lower or "av offset" in lower:
        return True
    if "frame cuts" in lower:
        return True
    return "ela" in lower and "speech" in lower


def _strip_unsupported_reasoning(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    kept = [sentence.strip() for sentence in sentences if sentence.strip()]
    return " ".join(sentence for sentence in kept if not _is_unsupported_signal_claim(sentence)).strip()


def _sanitize_evidence(items: list) -> list[str]:
    cleaned: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if text and not _is_unsupported_signal_claim(text):
            cleaned.append(text)
    return cleaned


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
        profile = profile_for_ingestion(ingestion, features.full_transcript_text or "")
        claim_text = features.full_transcript_text or ingestion.title or ""
        context_str = (
            f"Title: {ingestion.title or ''}. Channel/uploader: {ingestion.uploader or ''}. "
            f"Platform: {ingestion.platform.value}. Duration: {ingestion.duration_seconds:.0f}s. "
            f"Description: {ingestion.description or ''}"
        )
        upload_meta = {
            "title": ingestion.title or "",
            "platform": ingestion.platform.value,
            "upload_timestamp": ingestion.upload_timestamp,
            "duration_seconds": ingestion.duration_seconds,
            "uploader": ingestion.uploader or "",
        }

        reference_snippets: list[str] = []
        if getattr(settings, "wikipedia_lookup_enabled", True):
            from credo.knowledge import lookup_wikipedia

            reference_snippets = lookup_wikipedia(
                ingestion.title,
                ingestion.uploader,
                timeout=float(getattr(settings, "wikipedia_timeout_seconds", 4.0) or 4.0),
            )
        reference_block = ""
        if reference_snippets:
            if profile.genre == "other":
                ref_profile = profile_for_ingestion(
                    ingestion,
                    features.full_transcript_text or "",
                    reference_context="\n".join(reference_snippets),
                )
                if ref_profile.genre != "other":
                    profile = ref_profile
            reference_block = (
                "\nReference context (Wikipedia, attributed; use it for the series/channel "
                "identity and do not contradict it without evidence):\n"
                + "\n".join(f"- {snippet}" for snippet in reference_snippets)
            )

        try:
            eval_result = active_client.verify_claim(
                claim_text=claim_text,
                context=context_str + reference_block,
                upload_metadata=upload_meta,
                forensic_context=forensic_context,
            )
        except Exception as e:
            logger.warning(
                "Primary claim verification failed (%s). Falling back to Offline Rule Engine...",
                e,
            )
            from .llm_client import OfflineClient

            eval_result = OfflineClient().verify_claim(
                claim_text=claim_text,
                context=context_str + reference_block,
                upload_metadata=upload_meta,
                forensic_context=forensic_context,
            )

        content_type = str(eval_result.get("content_type") or "factual_claim")
        is_satire = bool(eval_result.get("is_satire_or_entertainment", False))
        veracity = str(eval_result.get("veracity_label") or "Supported")
        confidence = float(eval_result.get("claim_confidence", 0.5))
        reasoning_trace = str(eval_result.get("reasoning_trace") or "")

        if (
            not is_satire
            and profile.genre not in ("other", "deception")
            and content_type in ("factual_claim", "factual_news_or_claim", "")
        ):
            content_type = CONTENT_TYPE_BY_GENRE.get(profile.genre, content_type)

        creative_genre = profile.genre in ENTERTAINMENT_CONTENT_TYPES
        if profile.genre not in ("other",) and profile.confidence >= 0.60:
            if creative_genre:
                is_satire = True
                content_type = ENTERTAINMENT_CONTENT_TYPES[profile.genre]
                if veracity.lower() == "refuted" or confidence < 0.60:
                    confidence = max(confidence, 0.85)
                label = profile.label if profile.genre != "other" else content_type.replace("_", " ").title()
                reasoning_trace = (
                    f"{label} format identified from source metadata and transcript. "
                    "Scripted, staged or fictional content in this format is treated as "
                    "entertainment, not a factual claim."
                )
            elif profile.genre == "deception":
                content_type = "malicious_deception"
                is_satire = False
            else:
                content_type = CONTENT_TYPE_BY_GENRE.get(profile.genre, content_type)
                is_satire = False

        if is_satire:
            veracity = "Not applicable"
            if profile.genre == "other":
                label = content_type.replace("_", " ").title()
                reasoning_trace = (
                    f"{label} format identified from source metadata and transcript. "
                    "Scripted, staged or fictional content in this format is treated as "
                    "entertainment, not a factual claim."
                )
            reasoning_trace = _strip_unsupported_reasoning(reasoning_trace)
        elif veracity.strip().lower() == "refuted" and confidence > 0.35:
            confidence = 0.35
            reasoning_trace = (
                reasoning_trace
                + " Claim confidence is capped at 0.35 because the verdict is Refuted and "
                "this field measures confidence in credibility."
            ).strip()
        else:
            reasoning_trace = _strip_unsupported_reasoning(reasoning_trace)

        if forensic_context:
            measured = " ".join(forensic_context.split())
            reasoning_trace = f"{reasoning_trace}\nMeasured signals: {measured}".strip()

        content_summary = str(eval_result.get("content_summary") or "").strip()

        lookup_query = (
            " ".join(part for part in (ingestion.title, ingestion.uploader) if part)
            or (claim_text or context_str).strip()
        )
        fact_check_evidence, trace_note = self._fact_check_lookup(lookup_query)
        if is_satire:
            if content_type == "satire_or_parody":
                registry_note = "Satirical entertainment / parody"
            elif content_type == "film_entertainment":
                registry_note = "Film/movie entertainment; scripted narrative"
            else:
                registry_note = f"Creative entertainment ({profile.label})"
            fact_check_evidence = [
                f"Format classification: {registry_note}; no factual-claim dispute record applies.",
                *fact_check_evidence,
            ]

        alignment_evidence: list[str] = []
        frame_paths = getattr(features, "enhanced_frame_paths", None)
        transcript_text = getattr(features, "full_transcript_text", "")
        if frame_paths and (transcript_text or getattr(ingestion, "title", None)):
            try:
                embedder = get_multimodal_embedder()
                alignment_score, alignment_note = embedder.compute_crossmodal_alignment(
                    claim_text, frame_paths
                )
                if alignment_score < 0.40 and not is_satire:
                    alignment_evidence.append(f"Multimodal RAG: {alignment_note}")
                    confidence = min(confidence, 0.45)
                elif alignment_score > 0.65:
                    alignment_evidence.append(f"Multimodal RAG: {alignment_note}")
            except Exception as e:
                logger.debug("Multimodal RAG alignment skipped: %s", e)

        if reference_snippets:
            trace_note = (
                f"\nReference lookup: {len(reference_snippets)} Wikipedia article(s) supplied "
                "as attributed context."
            )

        evidence = [
            *alignment_evidence,
            *fact_check_evidence,
            *reference_snippets,
            *_sanitize_evidence(list(eval_result.get("retrieved_evidence") or [])),
        ]
        if not evidence:
            evidence = [
                "Forensic claim assessment (no external fact-check record retrieved): "
                f"{veracity} at {confidence:.2f} confidence. {reasoning_trace}"
            ]

        return ClaimVerifierResult(
            claim_confidence=confidence,
            veracity_label=veracity,
            content_type=content_type,
            is_satire_or_entertainment=is_satire,
            content_summary=content_summary,
            retrieved_evidence=evidence,
            reasoning_trace=(reasoning_trace + trace_note).strip(),
            matched_historical_events=list(eval_result.get("matched_historical_events") or []),
        )
