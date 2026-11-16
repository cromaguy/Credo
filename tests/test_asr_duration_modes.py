"""Tests for ASR duration modes, subtitle fallback, metadata ad-cleaning, and splice fps handling."""

from credo.config import TranscriptionRuntimeConfig
from credo.detectors.llm_client import clean_metadata_context
from credo.detectors.splice_detector import detect_frame_cuts_and_ssim
from credo.preprocessing.transcriber import (
    extract_transcript,
    parse_vtt_subtitles,
)


def test_clean_metadata_context():
    raw_desc = (
        "Download Winzo and get Rs 50 :\n"
        "https://winzo.onelink.me/VS3O/19bab174\n"
        "Finally 6 mahine ke wait ke baad hum aa chuke hai.\n"
        "Use code ACV20 for discount.\n"
        "Presenting Sasta Shaark Tank where founders pitch ideas."
    )
    cleaned = clean_metadata_context(raw_desc)
    assert "winzo" not in cleaned.lower()
    assert "https://" not in cleaned
    assert "code" not in cleaned.lower()
    assert "Presenting Sasta Shaark Tank" in cleaned


def test_splice_detector_sparse_fps():
    frames = ["f1.png", "f2.png", "f3.png"]
    has_cuts, cut_timestamps, cut_anomaly = detect_frame_cuts_and_ssim(
        frame_paths=frames, fps=0.015
    )
    assert has_cuts is None
    assert cut_timestamps == []
    assert cut_anomaly is None


def test_vtt_subtitle_parsing(tmp_path):
    vtt_content = """WEBVTT

00:00:01.000 --> 00:00:04.000
Welcome to the parody show.

00:00:05.000 --> 00:00:09.000
Here is the first pitch.
"""
    vtt_file = tmp_path / "raw_video.en.vtt"
    vtt_file.write_text(vtt_content, encoding="utf-8")

    segments = parse_vtt_subtitles(vtt_file)
    assert len(segments) == 2
    assert "Welcome to the parody show" in segments[0].text
    assert segments[0].start_ms == 1000
    assert segments[0].end_ms == 4000
    assert segments[1].start_ms == 5000
    assert segments[1].end_ms == 9000


def test_extract_transcript_prioritizes_vtt(tmp_path):
    vtt_content = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello World\n"
    (tmp_path / "raw_video.en.vtt").write_text(vtt_content, encoding="utf-8")

    cfg = TranscriptionRuntimeConfig(
        enabled=True,
        provider="faster-whisper",
        model="turbo",
        language="en",
        task="transcribe",
        auto_fallback=True,
        fallback_provider="none",
        compute_type="int8",
        device="cpu",
        timeout_seconds=600.0,
        duration_mode="full",
        max_duration_seconds=120,
    )

    dummy_wav = tmp_path / "dummy.wav"
    dummy_wav.write_bytes(b"RIFF" + b"\x00" * 100)

    segments, full_text, source = extract_transcript(
        wav_path=str(dummy_wav),
        video_dir=tmp_path,
        title="Title",
        description="Desc",
        duration_s=60.0,
        config=cfg,
    )
    assert source == "vtt"
    assert full_text == "Hello World"
    assert len(segments) == 1


def test_detect_content_genre():
    from credo.detectors.llm_client import detect_content_genre

    genre, is_satire = detect_content_genre(
        claim_text="Sasta Shaark Tank pitch",
        context="Title: Sasta Shaark Tank | Ashish Chanchlani",
        uploader="Ashish Chanchlani Vines",
    )
    assert genre == "satire_or_parody"
    assert is_satire is True

    genre2, is_satire2 = detect_content_genre(
        claim_text="Free BTC send to wallet",
        context="crypto giveaway double your money",
        uploader="elon",
    )
    assert genre2 == "malicious_deception"
    assert is_satire2 is False

    genre3, is_satire3 = detect_content_genre(
        claim_text="Military deployment and curfew imposed in downtown",
        context="breaking news update",
        uploader="news",
    )
    assert genre3 == "factual_news_or_claim"
    assert is_satire3 is False


def test_rule_based_claim_verifier_satire():
    from credo.detectors.llm_client import RuleBasedClaimVerifier

    verifier = RuleBasedClaimVerifier()
    res = verifier.verify_claim(
        claim_text="देशों के 40,000 दुनियाओं में लोगों के सपने तोड़ने वाला सस्ता शाक पैक",
        context="Title: Sasta Shaark Tank | Ashish Chanchlani. Description: Hum aa chuke hai",
        upload_metadata={"uploader": "Ashish Chanchlani Vines"},
    )
    assert res["veracity_label"] == "Supported"
    assert res["claim_confidence"] >= 0.90
    assert res["is_satire_or_entertainment"] is True
    assert res["content_type"] == "satire_or_parody"
    assert "satire / parody" in res["reasoning_trace"].lower()


def test_post_process_verification_intercepts_hallucination():
    from credo.detectors.llm_client import post_process_verification

    hallucinated_llm_output = {
        "claim_confidence": 0.20,
        "veracity_label": "Refuted",
        "reasoning_trace": "The video's transcript contains a claim about Ashish Chanchlani selling a product called Sasta Shaark Tank for Rs 50 using Winzo technology. These findings collectively suggest that the claim is likely fabricated.",
        "retrieved_evidence": [],
    }

    result = post_process_verification(
        parsed=hallucinated_llm_output,
        claim_text="Sasta Shaark Tank pitch",
        context="Title: Sasta Shaark Tank | Ashish Chanchlani",
        upload_metadata={"uploader": "Ashish Chanchlani Vines"},
        forensic_context="visual_fake_score: 0.05, audio_fake_score: 0.02",
        provider_name="Ollama qwen2.5:1.5b",
    )

    assert result["veracity_label"] == "Supported"
    assert result["claim_confidence"] >= 0.90
    assert result["is_satire_or_entertainment"] is True
    assert result["content_type"] == "satire_or_parody"
    assert "authentic comedic performance" in result["reasoning_trace"]


def test_weighted_rule_combiner_does_not_excuse_satire_splice_anomaly():
    from credo.fusion.rule_combiner import WeightedRuleCombiner
    from credo.schemas import (
        AudioDetectorResult,
        ClaimVerifierResult,
        CredibilityVerdict,
        DetectorResults,
        SpliceDetectorResult,
        VisualDetectorResult,
    )

    combiner = WeightedRuleCombiner()

    results = DetectorResults(
        claim=ClaimVerifierResult(
            claim_confidence=0.95,
            veracity_label="Supported",
            content_type="satire_or_parody",
            is_satire_or_entertainment=True,
            reasoning_trace="Authentic parody show",
        ),
        visual=VisualDetectorResult(
            visual_fake_score=0.08,
            forgery_type="Real",
            manipulation_mask_paths=[],
            compression_rate=0.85,
            suspicious_frame_indices=[],
        ),
        audio=AudioDetectorResult(
            audio_fake_score=0.04,
            voice_clone_label=0,
            vocoder_type=None,
            spectral_anomaly_freq_khz=None,
        ),
        splice=SpliceDetectorResult(
            sync_error_rate=0.88,
            sync_offset_ms=45,
            ssim_drop_flag=True,
            cut_timestamps_seconds=[1.2, 3.4, 5.6, 7.8],
        ),
    )

    score, verdict, conf = combiner.combine(results)
    assert verdict == CredibilityVerdict.HIGH_RISK_MANIPULATED
    assert score <= combiner.STRONG_SIGNAL_CEILING


def test_weighted_rule_combiner_catches_deepfake_disguised_as_satire():
    from credo.fusion.rule_combiner import WeightedRuleCombiner
    from credo.schemas import (
        AudioDetectorResult,
        ClaimVerifierResult,
        CredibilityVerdict,
        DetectorResults,
        SpliceDetectorResult,
        VisualDetectorResult,
    )

    combiner = WeightedRuleCombiner()

    results = DetectorResults(
        claim=ClaimVerifierResult(
            claim_confidence=0.92,
            veracity_label="Supported",
            content_type="satire_or_parody",
            is_satire_or_entertainment=True,
            reasoning_trace="Authentic parody show",
        ),
        visual=VisualDetectorResult(
            visual_fake_score=0.86,
            forgery_type="FaceSwap",
            manipulation_mask_paths=[],
            compression_rate=0.85,
            suspicious_frame_indices=[1, 2],
        ),
        audio=AudioDetectorResult(
            audio_fake_score=0.90,
            voice_clone_label=1,
            vocoder_type="HiFiGAN",
            spectral_anomaly_freq_khz=4.2,
        ),
        splice=SpliceDetectorResult(
            sync_error_rate=0.20,
            sync_offset_ms=20,
            ssim_drop_flag=False,
            cut_timestamps_seconds=[],
        ),
    )

    score, verdict, conf = combiner.combine(results)
    assert verdict == CredibilityVerdict.HIGH_RISK_MANIPULATED
    assert score <= combiner.STRONG_SIGNAL_CEILING


def test_report_generator_satire_trail(tmp_path):
    from credo.reporting.scorecard import ReportGenerator
    from credo.schemas import (
        AudioDetectorResult,
        ClaimVerifierResult,
        DetectorResults,
        SpliceDetectorResult,
        VisualDetectorResult,
    )

    gen = ReportGenerator(reports_dir=str(tmp_path))

    results = DetectorResults(
        claim=ClaimVerifierResult(
            claim_confidence=0.95,
            veracity_label="Supported",
            content_type="satire_or_parody",
            is_satire_or_entertainment=True,
            reasoning_trace="Parody sketch",
        ),
        visual=VisualDetectorResult(
            visual_fake_score=0.08,
            forgery_type="Real",
            manipulation_mask_paths=[],
            compression_rate=0.85,
            suspicious_frame_indices=[],
        ),
        audio=AudioDetectorResult(
            audio_fake_score=0.04,
            voice_clone_label=0,
            vocoder_type=None,
            spectral_anomaly_freq_khz=None,
        ),
        splice=SpliceDetectorResult(
            sync_error_rate=0.85,
            sync_offset_ms=50,
            ssim_drop_flag=True,
            cut_timestamps_seconds=[1.0, 2.0],
        ),
    )

    trail = gen.build_evidence_trail(results)
    modalities = [item.modality for item in trail]
    assert "temporal_splice" not in modalities
    claim_items = [item for item in trail if item.modality == "text_claim"]
    assert len(claim_items) == 1
    assert "Authentic Satire / Parody" in claim_items[0].description


def test_flagged_artifacts_are_not_hidden_by_credible_verdict():
    from credo.reporting.scorecard import derive_manipulation_class
    from credo.schemas import (
        AudioDetectorResult,
        ClaimVerifierResult,
        DetectorResults,
        SpliceDetectorResult,
        VisualDetectorResult,
    )

    results = DetectorResults(
        claim=ClaimVerifierResult(claim_confidence=0.92, veracity_label="Supported"),
        visual=VisualDetectorResult(visual_fake_score=0.55),
        audio=AudioDetectorResult(audio_fake_score=0.10),
        splice=SpliceDetectorResult(sync_error_rate=0.10),
    )

    assert derive_manipulation_class(results, 0.80, False) == "Flagged_Artifacts"
    assert derive_manipulation_class(results, 0.80, True) == "Flagged_Artifacts"

    results.visual.visual_fake_score = 0.10
    assert derive_manipulation_class(results, 0.80, False) == "Authentic"
