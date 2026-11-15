"""Level 3: Trust Score Card and Evidence Trail synthesis."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from credo.config import settings
from credo.content_profile import CREATIVE_CONTENT_TYPES, profile_for_ingestion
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

RUN_ID_FORMAT = "%Y%m%dT%H%M%S%fZ"
HISTORY_DIRNAME = "history"


def new_run_id() -> str:
    """Time-ordered, filename-safe identifier for one audit run."""
    return datetime.now(timezone.utc).strftime(RUN_ID_FORMAT)


def derive_manipulation_class(
    results: DetectorResults, credibility_score: float, is_satire: bool
) -> str:
    """Assigns fine-grained manipulation category based on multimodal detector cues."""
    if is_satire or credibility_score >= 0.70:
        return "Authentic"
    if getattr(results.visual, "forgery_type", "") == "FaceSwap":
        return "FaceSwap"
    if results.audio.voice_clone_label == 1:
        return "VoiceClone"
    if results.visual.visual_fake_score >= 0.60 and results.audio.audio_fake_score >= 0.60:
        return "FullSyntheticDiffusion"
    if results.visual.visual_fake_score >= 0.60:
        return "VisualDeepfake"
    if results.claim.claim_confidence <= 0.35 and results.visual.visual_fake_score < 0.40:
        return "ContextMisattribution"
    if results.splice.ssim_drop_flag and results.splice.sync_error_rate >= 0.40:
        return "CheapfakeSplice"
    return "Manipulated_Unclassified"


class ReportGenerator:
    """Compiles multimodal forensic signals into an interpretable Trust Score Card."""

    def __init__(self, reports_dir: str | None = None):
        self.reports_dir = Path(reports_dir or settings.reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def build_evidence_trail(
        self, results: DetectorResults, ingestion: IngestionResult | None = None
    ) -> list[EvidenceItem]:
        """Assembles itemized multimodal evidence trail."""
        evidence: list[EvidenceItem] = []
        profile = profile_for_ingestion(ingestion) if ingestion is not None else None
        is_creative = bool(profile and (profile.is_animated or profile.is_performance))

        is_satire = (
            bool(getattr(results.claim, "is_satire_or_entertainment", False))
            or getattr(results.claim, "content_type", "") in CREATIVE_CONTENT_TYPES
        )

        if results.claim.claim_confidence < 0.50 and not is_satire:
            evidence.append(
                EvidenceItem(
                    modality="text_claim",
                    confidence=round(1.0 - results.claim.claim_confidence, 2),
                    description=f"Claim Mismatch: {results.claim.reasoning_trace}",
                )
            )
        elif is_satire:
            claim_label = {
                "satire_or_parody": "Authentic Satire / Parody",
                "comedy_entertainment": "Authentic Comedy / Sketch",
                "film_entertainment": "Authentic Film / Movie Entertainment",
                "animation_entertainment": "Authentic Animated Entertainment",
                "standup_entertainment": "Authentic Standup / Live Comedy",
                "music_entertainment": "Authentic Music / Performance",
                "gaming_entertainment": "Authentic Gaming / Screen Capture",
                "dance_performance": "Authentic Dance / Performance",
                "trailer": "Authentic Trailer / Promo",
            }.get(getattr(results.claim, "content_type", ""), "Authentic Creative Entertainment")
            evidence.append(
                EvidenceItem(
                    modality="text_claim",
                    confidence=round(results.claim.claim_confidence, 2),
                    description=f"{claim_label}: {results.claim.reasoning_trace}",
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

        if profile is not None and profile.is_animated:
            evidence.append(
                EvidenceItem(
                    modality="visual",
                    confidence=round(profile.confidence, 2),
                    description=(
                        f"Format calibration: {profile.label}. The still-image synthesis classifier "
                        "and chroma/FFT heuristics are not used as manipulation evidence for drawn "
                        "or CGI frames; the visual score is reported as limited to this medium."
                    ),
                )
            )
        elif results.visual.visual_fake_score > 0.50 or flagged:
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

        if (
            (results.splice.ssim_drop_flag or results.splice.sync_error_rate > 0.40)
            and not is_satire
            and not is_creative
        ):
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
        evidence_trail = self.build_evidence_trail(results, ingestion)
        is_satire = (
            bool(getattr(results.claim, "is_satire_or_entertainment", False))
            or getattr(results.claim, "content_type", "") in CREATIVE_CONTENT_TYPES
        )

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
            manipulation_class=derive_manipulation_class(results, credibility_score, is_satire),
            content=content,
            transcript=transcript,
            generated_at=datetime.now(timezone.utc).isoformat(),
            run_id=new_run_id(),
        )

    @staticmethod
    def _write_atomic(path: Path, content: str) -> None:
        """Writes beside the target and renames, so a reader never sees half a report."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)

    def export_report(self, card: TrustScoreCard) -> Path:
        """Exports the card, keeping every run instead of overwriting the last one.

        Each run is written to ``reports/history/report_<video_id>__<run_id>.json``
        (and ``.md``), and the canonical ``reports/report_<video_id>.*`` files are
        refreshed to point at the newest run so existing readers keep working.
        """
        if not card.run_id:
            card = card.model_copy(update={"run_id": new_run_id()})
        run_id = card.run_id
        payload = json.dumps(card.model_dump(), indent=2)
        markdown = self.render_markdown_report(card)

        history_dir = self.reports_dir / HISTORY_DIRNAME
        history_stem = f"report_{card.video_id}__{run_id}"
        self._write_atomic(history_dir / f"{history_stem}.json", payload)
        self._write_atomic(history_dir / f"{history_stem}.md", markdown)

        json_path = self.reports_dir / f"report_{card.video_id}.json"
        md_path = self.reports_dir / f"report_{card.video_id}.md"
        self._write_atomic(json_path, payload)
        self._write_atomic(md_path, markdown)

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
        is_creative = bool(claim_breakdown.get("is_satire_or_entertainment", False)) or (
            content_type_raw in CREATIVE_CONTENT_TYPES
        )
        genre_display = content_type_raw.replace("_", " ").title()

        satire_notice = ""
        if is_creative:
            notices = {
                "satire_or_parody": (
                    "Satire / Parody",
                    "This content is an explicit parody or satire. Exaggerated statements, "
                    "mock pitches and fictional dramatizations are artistic performance "
                    "elements, not factual news claims or digital disinformation.",
                ),
                "comedy_entertainment": (
                    "Comedy / Sketch",
                    "This content is a comedy or sketch performance. Jokes, staged situations "
                    "and fictional dialogue are creative expression, not factual news claims.",
                ),
                "film_entertainment": (
                    "Film / Movie",
                    "This content is a scripted film or movie clip. Character dialogue, cast "
                    "and plot events are fictional narrative elements, not factual news claims "
                    "or digital disinformation.",
                ),
                "animation_entertainment": (
                    "Animation / Cartoon",
                    "This content is animated entertainment. Drawn or CGI characters and "
                    "scripted dialogue are the medium itself, not evidence of manipulation.",
                ),
                "standup_entertainment": (
                    "Standup / Live Comedy",
                    "This content is a standup or live-comedy performance. Staged timing, "
                    "audience reactions and editorial cuts are performance conventions.",
                ),
                "music_entertainment": (
                    "Music / Performance",
                    "This content is a music or performance video. Staged visuals and "
                    "creative editing are part of the format, not factual claims.",
                ),
                "gaming_entertainment": (
                    "Gaming / Screen Capture",
                    "This content is gaming or screen-capture footage. Synthetic-looking "
                    "rendering and gameplay edits are expected for the format.",
                ),
                "dance_performance": (
                    "Dance / Performance",
                    "This content is a dance or performance video. Staged choreography and "
                    "editorial cuts are part of the format, not factual claims.",
                ),
                "trailer": (
                    "Trailer / Promo",
                    "This content is a trailer or promo for a creative work. Its scenes are "
                    "promotional or fictional narrative elements, not factual news claims.",
                ),
            }
            label, detail = notices.get(
                content_type_raw,
                (
                    "Creative Entertainment",
                    "This content uses scripted or performative conventions that are part of "
                    "the format, not evidence of fabrication or disinformation.",
                ),
            )
            satire_notice = f"\n> [!NOTE]\n> **Authentic {label}**: {detail}\n"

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

        run_id_line = f"**Run ID**: `{card.run_id}`  \n" if card.run_id else ""
        return f"""# Credo Forensic Audit Report: {card.video_id}

**Generated At**: {card.generated_at}  
{run_id_line}**Source URL**: `{card.source_url}`  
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
