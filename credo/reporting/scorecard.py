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

        is_satire = getattr(results.claim, "is_satire_or_entertainment", False) or getattr(
            results.claim, "content_type", ""
        ) in ("satire_or_parody", "comedy_entertainment")

        if results.claim.claim_confidence < 0.50 and not is_satire:
            evidence.append(
                EvidenceItem(
                    modality="text_claim",
                    confidence=round(1.0 - results.claim.claim_confidence, 2),
                    description=f"Claim Mismatch: {results.claim.reasoning_trace}",
                )
            )
        elif is_satire:
            evidence.append(
                EvidenceItem(
                    modality="text_claim",
                    confidence=round(results.claim.claim_confidence, 2),
                    description=f"Authentic Satire / Entertainment: {results.claim.reasoning_trace}",
                )
            )

        inspections = results.visual.frame_inspections
        flagged = [f for f in inspections if f.fake_probability >= 0.5]
        if not flagged and inspections:
            flagged = [
                inspections[i]
                for i in results.visual.suspicious_frame_indices
                if 0 <= i < len(inspections)
            ]

        if results.visual.visual_fake_score > 0.50 or flagged:
            top_frames = sorted(
                flagged or inspections, key=lambda f: f.fake_probability, reverse=True
            )[:3]
            frame_note = "; ".join(
                f"frame {f.index}"
                + (f" @ {f.timestamp_s:.1f}s" if f.timestamp_s is not None else "")
                + f" = {f.fake_probability * 100:.0f}%"
                for f in top_frames
            )
            evidence.append(
                EvidenceItem(
                    modality="visual",
                    confidence=round(results.visual.visual_fake_score, 2),
                    timestamp_start_s=top_frames[0].timestamp_s if top_frames else None,
                    description=(
                        f"Pixel-level synthesis evidence ({results.visual.forgery_type}, "
                        f"{results.visual.mode}). "
                        + (
                            f"Strongest frames: {frame_note}."
                            if frame_note
                            else (
                                "Estimated compression rate: "
                                f"{results.visual.compression_rate:.2f}."
                            )
                        )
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

        if (results.splice.ssim_drop_flag or results.splice.sync_error_rate > 0.40) and not is_satire:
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
            source=features.transcript_source if features else "asr",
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

        claim_breakdown = card.detector_breakdown["claim_verifier"]
        content_type_raw = str(claim_breakdown.get("content_type", "factual_claim"))
        is_satire = bool(claim_breakdown.get("is_satire_or_entertainment", False))
        genre_display = content_type_raw.replace("_", " ").title()
        if is_satire and "satire" not in genre_display.lower() and "comedy" not in genre_display.lower():
            genre_display += " (Satire / Entertainment)"

        satire_notice = ""
        if is_satire:
            satire_notice = (
                "\n> [!NOTE]\n"
                "> **Authentic Creative Entertainment**: This content is classified as comedic satire / parody. "
                "Fictional pitches, exaggerated statements, and comedic dramatizations are artistic performance elements, "
                "not factual news claims or digital disinformation.\n"
            )

        summary_line = ""
        if claim_breakdown.get("content_summary"):
            summary_line = f"\n  - Editorial Summary: {claim_breakdown['content_summary']}"

        splice_breakdown = card.detector_breakdown["splice_detector"]
        sync_lag_line = (
            "not sampled (frames too sparse)"
            if splice_breakdown.get("sync_measurable") is False
            else f"{splice_breakdown['sync_offset_ms']} ms"
        )
        frame_section = self._render_frame_section(card)
        audio_section = self._render_audio_section(card)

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
| **Content Genre** | **{genre_display}** |
{satire_notice}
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
  - Content Genre: `{genre_display}`{summary_line}
  - Veracity: `{claim_breakdown["veracity_label"]}` (Confidence: {claim_breakdown["claim_confidence"]:.2f})
  - Reasoning: {claim_breakdown["reasoning_trace"]}
- **Visual Forgeries Detector**:
  - Forgery Classification: `{card.detector_breakdown["visual_detector"]["forgery_type"]}` (Score: {card.detector_breakdown["visual_detector"]["visual_fake_score"]:.2f})
- **Audio Forgeries Detector**:
  - Voice Cloned: `{bool(card.detector_breakdown["audio_detector"]["voice_clone_label"])}` (Score: {card.detector_breakdown["audio_detector"]["audio_fake_score"]:.2f})
- **Temporal & Spatial Splice Detector**:
  - Cuts Flagged: `{card.detector_breakdown["splice_detector"]["ssim_drop_flag"]}`
  - A/V Sync Lag: `{sync_lag_line}`

{frame_section}
{audio_section}"""

    @staticmethod
    def _render_frame_section(card: TrustScoreCard) -> str:
        """Renders every inspected frame with the signals behind its decision."""
        visual = card.detector_breakdown.get("visual_detector", {})
        inspections = visual.get("frame_inspections") or []
        if not inspections:
            return ""

        header = [
            "## 5. Per-frame Visual Inspection",
            "",
            f"Mode: `{visual.get('mode', 'heuristic')}`"
            + (f" · model `{visual.get('model_id')}`" if visual.get("model_id") else "")
            + (
                f" · learned model unavailable ({visual.get('model_error')})"
                if visual.get("model_error")
                else ""
            ),
            "",
            "| # | Time (s) | Model AI % | Heuristic | FFT | ELA | HF ratio | Verdict |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for f in inspections:
            model_pct = (
                "—"
                if f.get("model_fake_probability") is None
                else f"{f['model_fake_probability'] * 100:.1f}"
            )
            timestamp = "—" if f.get("timestamp_s") is None else f"{f['timestamp_s']:.1f}"
            header.append(
                f"| {f['index']} | {timestamp} | {model_pct} | {f['heuristic_score']:.2f} | "
                f"{f['fft_anomaly']:.2f} | {f['ela_score']:.2f} | "
                f"{f['high_frequency_ratio']:.3f} | {f['verdict']} |"
            )

        top = sorted(inspections, key=lambda f: f["fake_probability"], reverse=True)[:3]
        header.extend(["", "**Strongest frames**"])
        for f in top:
            header.append(f"- Frame {f['index']}: {'; '.join(f.get('reasons') or [])}")
        return "\n".join(header) + "\n"

    @staticmethod
    def _render_audio_section(card: TrustScoreCard) -> str:
        """Renders the audio measurements behind the vocoder decision."""
        audio = card.detector_breakdown.get("audio_detector", {})
        metrics = audio.get("metrics") or {}
        if not metrics:
            return ""
        reasons = audio.get("reasons") or []
        lines = [
            "## 6. Audio Measurement Detail",
            "",
            f"- High-band energy ratio: `{metrics.get('upper_ratio', 0.0):.5f}`",
            f"- 6-7.8 kHz decay ratio: `{metrics.get('decay_ratio', 0.0):.4f}`",
            f"- Spectral flux variance: `{metrics.get('flux_variance', 0.0):.3f}`",
            f"- RMS / silence ratio: `{metrics.get('rms', 0.0):.4f}` / `{metrics.get('silence_ratio', 0.0) * 100:.0f}%`",
            f"- Cutoff / flux scores: `{metrics.get('cutoff_score', 0.0):.2f}` / `{metrics.get('flux_score', 0.0):.2f}`",
        ]
        if reasons:
            lines.extend(["", "**Detection notes**"])
            lines.extend(f"- {note}" for note in reasons)
        return "\n".join(lines) + "\n"
