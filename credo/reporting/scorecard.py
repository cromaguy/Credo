"""Level 3: Trust Score Card and Evidence Trail synthesis."""

import json
from datetime import datetime, timezone
from pathlib import Path

from credo.config import settings
from credo.schemas import (
    ContentMetadata,
    CredibilityVerdict,
    DetectorResults,
    EvidenceItem,
    IngestionResult,
    PreprocessedFeatures,
    TranscriptPayload,
    TrustScoreCard,
)


class ReportGenerator:
    """Compiles multimodal forensic signals into an interpretable Trust Score Card."""

    def __init__(self, reports_dir: str | None = None):
        self.reports_dir = Path(reports_dir or settings.reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def build_evidence_trail(self, results: DetectorResults) -> list[EvidenceItem]:
        """Assembles itemized multimodal evidence trail."""
        evidence: list[EvidenceItem] = []

        if results.claim.claim_confidence < 0.50:
            evidence.append(
                EvidenceItem(
                    modality="text_claim",
                    confidence=round(1.0 - results.claim.claim_confidence, 2),
                    description=f"Claim Mismatch: {results.claim.reasoning_trace}",
                )
            )

        if results.visual.visual_fake_score > 0.50:
            evidence.append(
                EvidenceItem(
                    modality="visual",
                    confidence=round(results.visual.visual_fake_score, 2),
                    description=(
                        f"Pixel-level synthesis detected ({results.visual.forgery_type}). "
                        f"Estimated compression rate: {results.visual.compression_rate:.2f}."
                    ),
                )
            )

        if results.audio.audio_fake_score > 0.50:
            evidence.append(
                EvidenceItem(
                    modality="audio",
                    confidence=round(results.audio.audio_fake_score, 2),
                    description=(
                        f"Voice synthesis artifact identified. Vocoder type: {results.audio.vocoder_type}."
                    ),
                )
            )

        if results.splice.ssim_drop_flag or results.splice.sync_error_rate > 0.40:
            cut_str = ", ".join(f"{t:.1f}s" for t in results.splice.cut_timestamps_seconds)
            evidence.append(
                EvidenceItem(
                    modality="temporal_splice",
                    confidence=round(results.splice.sync_error_rate, 2),
                    description=(
                        f"Temporal cuts detected at [{cut_str}]. "
                        f"A/V desync lag: {results.splice.sync_offset_ms}ms."
                    ),
                )
            )

        return evidence

    def generate_scorecard(
        self,
        ingestion: IngestionResult,
        results: DetectorResults,
        credibility_score: float,
        verdict: CredibilityVerdict,
        confidence_level: float,
        shap_attributions: dict[str, float],
        features: PreprocessedFeatures | None = None,
    ) -> TrustScoreCard:
        """Assembles the TrustScoreCard data object."""
        evidence_trail = self.build_evidence_trail(results)

        segments = list(features.transcript_segments) if features else []
        full_text = (features.full_transcript_text if features else "") or ""
        transcript = TranscriptPayload(
            source="vtt" if (ingestion.raw_metadata or {}).get("subtitles") else "asr",
            segments=segments,
            full_text=full_text,
            word_count=len(full_text.split()),
        )
        content = ContentMetadata(
            title=ingestion.title,
            uploader=ingestion.uploader,
            description=ingestion.description,
            duration_seconds=ingestion.duration_seconds,
            resolution=ingestion.resolution,
            fps=ingestion.fps,
            platform=ingestion.platform,
        )

        return TrustScoreCard(
            video_id=ingestion.video_id,
            source_url=ingestion.source_url,
            credibility_score=round(credibility_score, 3),
            verdict=verdict,
            confidence_level=round(confidence_level, 3),
            shap_attributions=shap_attributions,
            detector_breakdown={
                "claim_verifier": results.claim.model_dump(),
                "visual_detector": results.visual.model_dump(),
                "audio_detector": results.audio.model_dump(),
                "splice_detector": results.splice.model_dump(),
            },
            evidence_trail=evidence_trail,
            platform=ingestion.platform,
            content=content,
            transcript=transcript,
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

    def export_report(self, card: TrustScoreCard) -> Path:
        """Exports the Trust Score Card as both JSON and Markdown."""
        report_base = self.reports_dir / f"report_{card.video_id}"

        json_path = report_base.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(card.model_dump(), f, indent=2)

        md_path = report_base.with_suffix(".md")
        md_content = self.render_markdown_report(card)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        return md_path

    def render_markdown_report(self, card: TrustScoreCard) -> str:
        """Renders an interpretable forensic audit report."""
        evidence_lines = (
            "\n".join(
                f"- **[{e.modality.upper()}]** ({e.confidence * 100:.0f}% confidence): {e.description}"
                for e in card.evidence_trail
            )
            or "- No significant anomalies detected."
        )

        shap_lines = "\n".join(f"| `{k}` | {v:+.4f} |" for k, v in card.shap_attributions.items())

        splice_breakdown = card.detector_breakdown["splice_detector"]
        sync_lag_line = (
            "not sampled (frames too sparse)"
            if splice_breakdown.get("sync_measurable") is False
            else f"{splice_breakdown['sync_offset_ms']} ms"
        )

        return f"""# Credo Forensic Audit Report: {card.video_id}

**Generated At**: {card.generated_at}  
**Source URL**: `{card.source_url}`  
**Platform**: `{card.platform.value}`  

---

## 1. Executive Summary

| Metric | Evaluation |
|---|---|
| **Final Credibility Score** | **{card.credibility_score:.3f}** / 1.000 |
| **Integrity Verdict** | **{card.verdict.value}** |
| **Analysis Confidence** | {card.confidence_level * 100:.1f}% |

---

## 2. Multimodal Explainability (SHAP Feature Contributions)

Positive attributions push towards manipulated/fake; negative values corroborate authenticity:

| Forensic Feature | SHAP Marginal Impact |
|---|---|
{shap_lines}

---

## 3. Itemized Evidence Trail

{evidence_lines}

---

## 4. Forensic Detector Breakdown

- **Claim & Intent Verifier**:
  - Veracity: `{card.detector_breakdown["claim_verifier"]["veracity_label"]}` (Confidence: {card.detector_breakdown["claim_verifier"]["claim_confidence"]:.2f})
  - Reasoning: {card.detector_breakdown["claim_verifier"]["reasoning_trace"]}
- **Visual Forgeries Detector**:
  - Forgery Classification: `{card.detector_breakdown["visual_detector"]["forgery_type"]}` (Score: {card.detector_breakdown["visual_detector"]["visual_fake_score"]:.2f})
- **Audio Forgeries Detector**:
  - Voice Cloned: `{bool(card.detector_breakdown["audio_detector"]["voice_clone_label"])}` (Score: {card.detector_breakdown["audio_detector"]["audio_fake_score"]:.2f})
- **Temporal & Spatial Splice Detector**:
  - Cuts Flagged: `{card.detector_breakdown["splice_detector"]["ssim_drop_flag"]}`
  - A/V Sync Lag: `{sync_lag_line}`
"""
