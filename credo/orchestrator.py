"""Central Orchestrator executing the cascading waterfall verification pipeline."""

import logging
from concurrent.futures import ThreadPoolExecutor

from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.fusion.explainer import SHAPExplainer
from credo.fusion.meta_learner import MetaLearner
from credo.ingestion.broker import IngestionBroker
from credo.ingestion.content_lake import ContentLake
from credo.preprocessing.pipeline import PreprocessingPipeline
from credo.reporting.scorecard import ReportGenerator
from credo.schemas import DetectorResults, TrustScoreCard

logger = logging.getLogger(__name__)


class CredoPipeline:
    """Coordinates execution across Levels 0, 1, 2, and 3."""

    def __init__(self, content_lake_dir: str | None = None, reports_dir: str | None = None):
        self.lake = ContentLake(base_dir=content_lake_dir)
        self.ingestion_broker = IngestionBroker(content_lake=self.lake)
        self.preprocessor = PreprocessingPipeline(content_lake=self.lake)

        # Level 2 Detectors
        self.claim_verifier = ClaimVerifier()
        self.visual_detector = VisualDetector()
        self.audio_detector = AudioDetector()
        self.splice_detector = SpliceDetector()

        # Level 3 Fusion & Reporting
        self.meta_learner = MetaLearner()
        self.explainer = SHAPExplainer()
        self.report_generator = ReportGenerator(reports_dir=reports_dir)

    def analyze(self, url_or_path: str) -> TrustScoreCard:
        """Runs end-to-end verification pipeline on a video URL or local file."""
        logger.info(f"Starting Level 0 Ingestion for: {url_or_path}")
        ingestion = self.ingestion_broker.ingest(url_or_path)

        logger.info(
            f"Starting Level 1 Intelligent Preprocessing for video_id: {ingestion.video_id}"
        )
        features = self.preprocessor.process(ingestion)

        logger.info("Executing Level 2 Parallel Forensic Detectors...")
        # Run detectors concurrently
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_claim = executor.submit(self.claim_verifier.analyze, ingestion, features)
            future_visual = executor.submit(self.visual_detector.analyze, ingestion, features)
            future_audio = executor.submit(self.audio_detector.analyze, ingestion, features)
            future_splice = executor.submit(self.splice_detector.analyze, ingestion, features)

            detector_results = DetectorResults(
                claim=future_claim.result(),
                visual=future_visual.result(),
                audio=future_audio.result(),
                splice=future_splice.result(),
            )

        logger.info("Executing Level 3 Fusion & Meta-Learning...")
        credibility_score, verdict, confidence, feature_vector = self.meta_learner.predict(
            ingestion, detector_results
        )

        shap_attributions = self.explainer.explain(feature_vector)

        logger.info("Generating Final Trust Score Card & Exporting Evidence...")
        card = self.report_generator.generate_scorecard(
            ingestion=ingestion,
            results=detector_results,
            credibility_score=credibility_score,
            verdict=verdict,
            confidence_level=confidence,
            shap_attributions=shap_attributions,
        )

        md_report_path = self.report_generator.export_report(card)
        logger.info(f"Analysis complete. Report exported to: {md_report_path}")
        return card
