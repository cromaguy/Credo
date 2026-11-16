"""Central Orchestrator executing the cascading waterfall verification pipeline."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from credo.config import TranscriptionRuntimeConfig
from credo.content_profile import profile_for_ingestion
from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.llm_client import BaseLLMClient
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.fusion.explainer import SHAPExplainer
from credo.fusion.meta_learner import MetaLearner
from credo.ingestion.broker import IngestionBroker
from credo.ingestion.content_lake import ContentLake
from credo.preprocessing.pipeline import PreprocessingPipeline, ScanCancelledException
from credo.reporting.scorecard import ReportGenerator
from credo.schemas import DetectorResults, TrustScoreCard
from credo.utils.tool_health import record_tool_run

logger = logging.getLogger(__name__)


def _pct(value: float | None) -> str:
    return f"{(value or 0.0) * 100:.1f}%"


def _build_forensic_context(features, visual, audio, splice, profile=None) -> str:
    """Summarises measured detector output for the claim/reasoning model."""
    summary = visual.signal_summary or {}
    top_frames = sorted(visual.frame_inspections, key=lambda f: f.fake_probability, reverse=True)[
        :3
    ]
    frame_text = (
        "; ".join(
            f"frame {f.index}"
            + (f" at {f.timestamp_s:.1f}s" if f.timestamp_s is not None else "")
            + f" scored {f.fake_probability * 100:.0f}% ({f.verdict})"
            for f in top_frames
        )
        or "no decoded frames"
    )
    audio_metrics = audio.metrics or {}
    transcript = (features.full_transcript_text or "").strip()
    return "\n".join(
        [
            (
                f"Visual: {len(visual.frame_inspections)} frames inspected in {visual.mode} mode; "
                f"overall visual score {_pct(visual.visual_fake_score)} ({visual.forgery_type}). "
                f"Strongest frames: {frame_text}. Mean FFT anomaly "
                f"{summary.get('fft_anomaly', 0.0):.2f}, mean ELA {summary.get('ela_score', 0.0):.2f}, "
                f"mean high-frequency ratio {summary.get('high_frequency_ratio', 0.0):.3f}."
            ),
            (
                f"Audio: {audio.vocoder_type}; synthetic-voice score {_pct(audio.audio_fake_score)}; "
                f"rolloff near {audio.spectral_anomaly_freq_khz or 0:.1f} kHz; cutoff score "
                f"{audio_metrics.get('cutoff_score', 0.0):.2f}, flux score "
                f"{audio_metrics.get('flux_score', 0.0):.2f}, RMS "
                f"{audio_metrics.get('rms', 0.0):.4f}, silence "
                f"{audio_metrics.get('silence_ratio', 0.0) * 100:.0f}%."
            ),
            (
                f"Splice: {len(splice.cut_timestamps_seconds)} frame cuts; A/V offset "
                f"{splice.sync_offset_ms} ms (measurable={splice.sync_measurable}); desync score "
                f"{_pct(splice.sync_error_rate)}."
            ),
            f"Transcript excerpt: {transcript[:500]!r}.",
            (
                f"Format: {profile.label} (confidence {profile.confidence:.2f}; signals: "
                f"{', '.join(profile.reasons) or 'none'}). Do not treat an expected artefact of "
                "this format as tampering."
                if profile is not None
                else "Format: not classified."
            ),
        ]
    )


class CredoPipeline:
    """Coordinates execution across Levels 0, 1, 2, and 3."""

    def __init__(self, content_lake_dir: str | None = None, reports_dir: str | None = None):
        self.lake = ContentLake(base_dir=content_lake_dir)
        self.ingestion_broker = IngestionBroker(content_lake=self.lake)
        self.preprocessor = PreprocessingPipeline(content_lake=self.lake)

        self.claim_verifier = ClaimVerifier()
        self.visual_detector = VisualDetector()
        self.audio_detector = AudioDetector()
        self.splice_detector = SpliceDetector()

        self.meta_learner = MetaLearner()
        self.explainer = SHAPExplainer(model=self.meta_learner.model)
        self.report_generator = ReportGenerator(reports_dir=reports_dir)

    def analyze(
        self,
        url_or_path: str,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        llm_client: BaseLLMClient | None = None,
        target_video_id: str | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        asr_config: TranscriptionRuntimeConfig | None = None,
    ) -> TrustScoreCard:
        """Runs end-to-end verification pipeline on a video URL or local file."""

        def notify(level: int, stage: str, message: str, percent: int, **extra: Any) -> None:
            if progress_callback:
                try:
                    progress_callback(
                        {
                            "level": level,
                            "stage": stage,
                            "message": message,
                            "percent": percent,
                            **extra,
                        }
                    )
                except Exception as e:
                    logger.debug(f"Progress callback error: {e}")

        def check_cancellation(checkpoint: str) -> None:
            if is_cancelled and is_cancelled():
                logger.info(f"Scan cancelled at checkpoint: {checkpoint}")
                raise ScanCancelledException(f"Scan cancelled by user ({checkpoint}).")

        check_cancellation("pre_ingestion")
        logger.info(f"Starting Level 0 Ingestion for: {url_or_path}")
        notify(0, "ingestion", "Fetching video stream and extracting metadata...", 15)
        try:
            ingestion = self.ingestion_broker.ingest(url_or_path, target_video_id=target_video_id)
        except Exception as e:
            logger.error(f"Level 0 ingestion failed for {url_or_path}: {e}")
            notify(0, "failed", f"Ingestion failed: {e}", 15, error=str(e))
            raise

        check_cancellation("pre_level_1")
        logger.info(
            f"Starting Level 1 Intelligent Preprocessing for video_id: {ingestion.video_id}"
        )
        try:
            features = self.preprocessor.process(
                ingestion, notify_fn=notify, is_cancelled=is_cancelled, asr_config=asr_config
            )
            content_profile = profile_for_ingestion(ingestion, features.full_transcript_text or "")
        except ScanCancelledException:
            # A deliberate stop is not a preprocessing failure; reporting it as one
            # hid the real error that preceded it.
            logger.info(
                f"Level 1 preprocessing for video_id {ingestion.video_id} stopped on cancellation."
            )
            raise
        except Exception as e:
            logger.error(f"Level 1 preprocessing failed for video_id {ingestion.video_id}: {e}")
            notify(1, "failed", f"Preprocessing failed: {e}", 35, error=str(e))
            raise

        check_cancellation("pre_level_2")
        logger.info("Executing Level 2 Forensic Detectors...")
        notify(2, "detectors", "Running visual, audio and splice analyzers in parallel...", 55)
        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                future_visual = executor.submit(self.visual_detector.analyze, ingestion, features)
                future_audio = executor.submit(self.audio_detector.analyze, ingestion, features)
                future_splice = executor.submit(self.splice_detector.analyze, ingestion, features)

                visual_result = future_visual.result()
                audio_result = future_audio.result()
                splice_result = future_splice.result()
        except Exception as e:
            record_tool_run("cv_forensics", False, f"Detector stage failed: {e}")
            logger.error(f"Level 2 forensic detectors failed: {e}")
            notify(2, "failed", f"Forensic detectors failed: {e}", 60, error=str(e))
            raise

        record_tool_run(
            "cv_forensics",
            True,
            f"Analysed {len(features.enhanced_frame_paths)} frames ({visual_result.mode})",
        )

        # Claim verification now runs after the measured detectors so the reasoning
        # trace can cite real visual/audio/splice numbers instead of only the title.
        notify(
            2, "detectors", "Correlating transcript claims with measured forensic signals...", 70
        )
        try:
            forensic_context = _build_forensic_context(
                features, visual_result, audio_result, splice_result, profile=content_profile
            )
            claim_result = self.claim_verifier.analyze(
                ingestion, features, llm_client=llm_client, forensic_context=forensic_context
            )
        except Exception as e:
            logger.error(f"Claim verification failed: {e}")
            notify(2, "failed", f"Claim verification failed: {e}", 70, error=str(e))
            raise

        detector_results = DetectorResults(
            claim=claim_result,
            visual=visual_result,
            audio=audio_result,
            splice=splice_result,
        )

        check_cancellation("pre_level_3")
        logger.info("Executing Level 3 Fusion & Meta-Learning...")
        notify(
            3, "fusion", "Synthesizing XGBoost meta-learner and computing feature attributions...", 85
        )
        try:
            credibility_score, verdict, confidence, feature_vector = self.meta_learner.predict(
                ingestion, detector_results
            )

            attribution_features = dict(feature_vector)
            audio_metrics = getattr(detector_results.audio, "metrics", {}) or {}
            coverage_value = audio_metrics.get("coverage_ratio")
            audio_coverage = float(coverage_value) if coverage_value is not None else 1.0
            if audio_coverage < 0.50:
                attribution_features["audio_fake_score"] = 0.20
            if not (
                getattr(detector_results.splice, "sync_measurable", False)
                or getattr(detector_results.splice, "cuts_measurable", False)
            ):
                attribution_features["sync_error_rate"] = 0.20
                attribution_features["sync_offset_abs_ms"] = 0.0

            shap_attributions = self.explainer.explain(
                attribution_features, use_tree=self.meta_learner.last_used_model
            )
        except Exception as e:
            logger.error(f"Level 3 fusion failed: {e}")
            notify(3, "failed", f"Score fusion failed: {e}", 85, error=str(e))
            raise

        check_cancellation("pre_reporting")
        logger.info("Generating Final Trust Score Card & Exporting Evidence...")
        notify(3, "reporting", "Generating Trust Score Card and audit reports...", 95)
        try:
            card = self.report_generator.generate_scorecard(
                ingestion=ingestion,
                results=detector_results,
                credibility_score=credibility_score,
                verdict=verdict,
                confidence_level=confidence,
                shap_attributions=shap_attributions,
                features=features,
            )

            md_report_path = self.report_generator.export_report(card)
        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            notify(3, "failed", f"Report generation failed: {e}", 95, error=str(e))
            raise
        logger.info(f"Analysis complete. Report exported to: {md_report_path}")
        notify(3, "complete", "Verification complete.", 100, video_id=card.video_id)
        return card
