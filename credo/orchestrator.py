"""Central Orchestrator executing the cascading waterfall verification pipeline."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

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

logger = logging.getLogger(__name__)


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
    ) -> TrustScoreCard:
        """Runs end-to-end verification pipeline on a video URL or local file."""

        def notify(level: int, stage: str, message: str, percent: int, **extra: Any) -> None:
            if progress_callback:
                try:
                    progress_callback(
                        {"level": level, "stage": stage, "message": message, "percent": percent, **extra}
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
        ingestion = self.ingestion_broker.ingest(url_or_path, target_video_id=target_video_id)

        check_cancellation("pre_level_1")
        logger.info(
            f"Starting Level 1 Intelligent Preprocessing for video_id: {ingestion.video_id}"
        )
        features = self.preprocessor.process(
            ingestion, notify_fn=notify, is_cancelled=is_cancelled
        )

        check_cancellation("pre_level_2")
        logger.info("Executing Level 2 Parallel Forensic Detectors...")
        notify(2, "detectors", "Executing 4 parallel forensic detectors (Visual, Audio, Splice, Claim)...", 60)
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_claim = executor.submit(
                self.claim_verifier.analyze, ingestion, features, llm_client=llm_client
            )
            future_visual = executor.submit(self.visual_detector.analyze, ingestion, features)
            future_audio = executor.submit(self.audio_detector.analyze, ingestion, features)
            future_splice = executor.submit(self.splice_detector.analyze, ingestion, features)

            detector_results = DetectorResults(
                claim=future_claim.result(),
                visual=future_visual.result(),
                audio=future_audio.result(),
                splice=future_splice.result(),
            )

        check_cancellation("pre_level_3")
        logger.info("Executing Level 3 Fusion & Meta-Learning...")
        notify(3, "fusion", "Synthesizing XGBoost meta-learner and computing SHAP attributions...", 85)
        credibility_score, verdict, confidence, feature_vector = self.meta_learner.predict(
            ingestion, detector_results
        )

        shap_attributions = self.explainer.explain(
            feature_vector, use_tree=self.meta_learner.last_used_model
        )

        check_cancellation("pre_reporting")
        logger.info("Generating Final Trust Score Card & Exporting Evidence...")
        notify(3, "reporting", "Generating Trust Score Card and audit reports...", 95)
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
        logger.info(f"Analysis complete. Report exported to: {md_report_path}")
        notify(3, "complete", "Verification complete.", 100, video_id=card.video_id)
        return card
