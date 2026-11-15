"""Unit tests for Level 2 forensic detectors."""

import numpy as np
import scipy.io.wavfile as wavfile
from PIL import Image

from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.schemas import IngestionResult, PlatformSource, PreprocessedFeatures


def create_benchmark_inputs(tmp_path):
    """Creates valid benchmark media inputs and preprocessed features for detector testing."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = []

    for i in range(4):
        p = frames_dir / f"bench_frame_{i:02d}.png"
        arr = np.full((128, 128, 3), fill_value=(50 + i * 20, 80 + i * 15, 120), dtype=np.uint8)
        Image.fromarray(arr).save(p)
        frame_paths.append(str(p))

    audio_path = tmp_path / "bench_speech.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = 0.4 * np.sin(2 * np.pi * 300 * t) + 0.1 * np.random.normal(0, 0.05, sr)
    sig_int16 = (sig / np.max(np.abs(sig)) * 32000).astype(np.int16)
    wavfile.write(str(audio_path), sr, sig_int16)

    video_path = tmp_path / "bench_video.mp4"
    video_path.touch()

    ingestion = IngestionResult(
        video_id="vid_bench_001",
        source_url="https://youtube.com/shorts/benchmark_clip_001",
        platform=PlatformSource.YOUTUBE,
        local_video_path=str(video_path),
        title="Protest confrontation in Delhi",
        duration_seconds=5.0,
    )
    features = PreprocessedFeatures(
        video_id="vid_bench_001",
        enhanced_frame_paths=frame_paths,
        conditioned_audio_path=str(audio_path),
        full_transcript_text="Massive military deployment arrived at the border checkpoint.",
        frame_count=len(frame_paths),
        sampling_fps=2.0,
    )
    return ingestion, features


def test_claim_verifier(tmp_path, monkeypatch):
    from credo.detectors.llm_client import RuleBasedClaimVerifier

    # A developer's .env must not turn this unit test into a network call.
    monkeypatch.setattr("credo.config.settings.fact_check_api_key", None)
    ingestion, features = create_benchmark_inputs(tmp_path)
    detector = ClaimVerifier()
    res = detector.analyze(ingestion, features, llm_client=RuleBasedClaimVerifier())
    assert 0.0 <= res.claim_confidence <= 1.0
    assert res.veracity_label in ["Supported", "Refuted", "Unrelated"]
    assert len(res.retrieved_evidence) > 0


def test_visual_detector(tmp_path):
    ingestion, features = create_benchmark_inputs(tmp_path)
    detector = VisualDetector()
    res = detector.analyze(ingestion, features)
    assert 0.0 <= res.visual_fake_score <= 1.0
    assert isinstance(res.forgery_type, str)
    assert isinstance(res.manipulation_mask_paths, list)
    assert len(res.manipulation_mask_paths) > 0


def test_audio_detector(tmp_path):
    ingestion, features = create_benchmark_inputs(tmp_path)
    detector = AudioDetector()
    res = detector.analyze(ingestion, features)
    assert 0.0 <= res.audio_fake_score <= 1.0
    assert res.voice_clone_label in [0, 1]


def test_audio_detector_prefers_native_rate_audio(tmp_path):
    ingestion, features = create_benchmark_inputs(tmp_path)

    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = 0.4 * np.sin(2 * np.pi * 300 * t) + 0.08 * np.sin(2 * np.pi * 9000 * t)
    sig_int16 = (sig / np.max(np.abs(sig)) * 32000).astype(np.int16)
    native_path = tmp_path / "bench_speech_native.wav"
    wavfile.write(str(native_path), sr, sig_int16)

    features.native_audio_path = str(native_path)
    res = AudioDetector().analyze(ingestion, features)

    assert res.metrics["sample_rate_hz"] == float(sr)
    assert res.metrics["nyquist_khz"] == 22.1


def test_audio_detector_falls_back_to_conditioned_audio(tmp_path):
    ingestion, features = create_benchmark_inputs(tmp_path)

    features.native_audio_path = str(tmp_path / "missing_native.wav")
    res = AudioDetector().analyze(ingestion, features)

    assert res.metrics["sample_rate_hz"] == 16000.0


def test_splice_detector(tmp_path):
    ingestion, features = create_benchmark_inputs(tmp_path)
    detector = SpliceDetector()
    res = detector.analyze(ingestion, features)
    assert 0.0 <= res.sync_error_rate <= 1.0
    assert isinstance(res.sync_offset_ms, int)
    assert isinstance(res.ssim_drop_flag, bool)


def test_audio_detector_with_mel_resnet(tmp_path):
    ingestion, features = create_benchmark_inputs(tmp_path)
    mel_file = tmp_path / "mel_filterbank_128.npy"
    mel_data = np.random.uniform(-40, 0, (128, 50)).astype(np.float32)
    np.save(str(mel_file), mel_data)

    features.mel_filterbank_path = str(mel_file)
    res = AudioDetector().analyze(ingestion, features)
    assert 0.0 <= res.audio_fake_score <= 1.0
    assert res.mode in ["hybrid_model", "heuristic"]
    if res.mode == "hybrid_model":
        assert "MelResNet34" in res.model_id
        assert res.model_fake_probability is not None


def test_audio_detector_with_aasist(tmp_path):
    from credo.detectors.models.audio_aasist import get_aasist_scorer

    scorer = get_aasist_scorer()
    wave = np.random.uniform(-0.5, 0.5, 16000).astype(np.float32)
    score, label = scorer.score_waveform(wave)
    assert 0.0 <= score <= 1.0
    assert "AASIST" in label


def test_mel_resnet_missing_weights_guards_availability():
    from credo.detectors.models.audio_mel_resnet import MelResNet34Head

    head = MelResNet34Head(weights_path="configs/weights/audio/nonexistent_mel.pth")
    assert head.available is False
    assert "not found" in (head.error or "").lower()
    mel_dummy = np.random.uniform(-40, 0, (128, 50)).astype(np.float32)
    assert head.score_tensor(mel_dummy) is None


def test_aasist_missing_weights_falls_back_to_heuristic():
    from credo.detectors.models.audio_aasist import AASISTWaveformHead

    head = AASISTWaveformHead(weights_path="configs/weights/audio/nonexistent_aasist.pth")
    assert head.available is False
    assert "not found" in (head.error or "").lower()
    wave = np.random.uniform(-0.5, 0.5, 16000).astype(np.float32)
    score, label = head.score_waveform(wave)
    assert 0.0 <= score <= 1.0
    assert label.startswith("Heuristic_")

