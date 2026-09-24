"""Unit tests for Level 2 forensic detectors."""

from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.schemas import IngestionResult, PlatformSource, PreprocessedFeatures


def get_sample_inputs():
    ingestion = IngestionResult(
        video_id="vid_test",
        source_url="https://youtube.com/shorts/test",
        platform=PlatformSource.YOUTUBE,
        local_video_path="/tmp/test.mp4",
        title="Protest confrontation in Delhi",
    )
    features = PreprocessedFeatures(
        video_id="vid_test",
        enhanced_frame_paths=["/tmp/f1.png", "/tmp/f2.png", "/tmp/f3.png", "/tmp/f4.png"],
        full_transcript_text="Massive military deployment arrived at the border checkpoint.",
    )
    return ingestion, features


def test_claim_verifier():
    ingestion, features = get_sample_inputs()
    detector = ClaimVerifier()
    res = detector.analyze(ingestion, features)
    assert 0.0 <= res.claim_confidence <= 1.0
    assert res.veracity_label in ["Supported", "Refuted", "Unrelated"]
    assert len(res.retrieved_evidence) > 0


def test_visual_detector():
    ingestion, features = get_sample_inputs()
    detector = VisualDetector()
    res = detector.analyze(ingestion, features)
    assert 0.0 <= res.visual_fake_score <= 1.0
    assert isinstance(res.forgery_type, str)


def test_audio_detector():
    ingestion, features = get_sample_inputs()
    detector = AudioDetector()
    res = detector.analyze(ingestion, features)
    assert 0.0 <= res.audio_fake_score <= 1.0
    assert res.voice_clone_label in [0, 1]


def test_splice_detector():
    ingestion, features = get_sample_inputs()
    detector = SpliceDetector()
    res = detector.analyze(ingestion, features)
    assert 0.0 <= res.sync_error_rate <= 1.0
    assert isinstance(res.sync_offset_ms, int)
    assert isinstance(res.ssim_drop_flag, bool)
