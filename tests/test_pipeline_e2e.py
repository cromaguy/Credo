"""End-to-end tests for the verification pipeline.

A scan must never finish with a report built from placeholder media. When a tool
cannot do its job, the pipeline raises instead of fabricating frames, audio or a
transcript from metadata.
"""

import json
import subprocess

import numpy as np
import pytest
import scipy.io.wavfile as wavfile

from credo.config import settings
from credo.detectors.llm_client import create_llm_client
from credo.errors import PipelineToolError
from credo.orchestrator import CredoPipeline
from credo.schemas import CredibilityVerdict
from credo.utils.ffmpeg import find_ffmpeg


def test_pipeline_fails_loudly_for_missing_local_media(tmp_path):
    reports_dir = tmp_path / "reports"
    pipeline = CredoPipeline(content_lake_dir=str(tmp_path / "lake"), reports_dir=str(reports_dir))

    with pytest.raises(PipelineToolError) as excinfo:
        pipeline.analyze(str(tmp_path / "does-not-exist.mp4"))

    assert "not found" in str(excinfo.value).lower()
    # No report may be written for media that was never read.
    assert not list(reports_dir.glob("report_*"))


@pytest.mark.skipif(find_ffmpeg() is None, reason="FFmpeg is required for a real local-media scan")
def test_pipeline_analyzes_real_local_media(tmp_path, monkeypatch):
    ffmpeg = find_ffmpeg()
    video_path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )

    # This test covers real media handling; speech transcription has its own settings.
    monkeypatch.setattr(settings, "asr_enabled", False)

    reports_dir = tmp_path / "reports"
    pipeline = CredoPipeline(content_lake_dir=str(tmp_path / "lake"), reports_dir=str(reports_dir))
    card = pipeline.analyze(str(video_path), llm_client=create_llm_client(provider="offline"))

    assert card.video_id.startswith("vid_")
    assert 0.0 <= card.credibility_score <= 1.0
    assert card.verdict in [
        CredibilityVerdict.CREDIBLE,
        CredibilityVerdict.SUSPICIOUS,
        CredibilityVerdict.HIGH_RISK_MANIPULATED,
    ]
    assert "visual_detector" in card.detector_breakdown

    assert (reports_dir / f"report_{card.video_id}.json").exists()
    md_report = reports_dir / f"report_{card.video_id}.md"
    assert md_report.exists()

    # Every run is archived; the canonical files stay as the newest-run pointer.
    archived = list((reports_dir / "history").glob(f"report_{card.video_id}__*.json"))
    assert len(archived) == 1
    assert json.loads(archived[0].read_text(encoding="utf-8"))["run_id"] == card.run_id

    # A second run of the same audit must add a run, not replace the first one.
    pipeline.report_generator.export_report(
        card.model_copy(update={"run_id": "20260101T000000000000Z"})
    )
    assert len(list((reports_dir / "history").glob(f"report_{card.video_id}__*.json"))) == 2
    latest = json.loads(
        (reports_dir / f"report_{card.video_id}.json").read_text(encoding="utf-8")
    )
    assert latest["run_id"] == "20260101T000000000000Z"

    content = md_report.read_text(encoding="utf-8")
    assert "Credo Forensic Audit Report" in content
    assert "Multimodal Feature Contributions" in content
    assert "Analysis Coverage" in content
    assert "20260101T000000000000Z" in content

    # The forensic track keeps the decoder's rate; only the ASR track is downsampled.
    native_wavs = list((tmp_path / "lake").rglob("forensic_native.wav"))
    assert len(native_wavs) == 1
    assert wavfile.read(str(native_wavs[0]))[0] == 44100
    conditioned_wavs = list((tmp_path / "lake").rglob("speech_conditioned_16k.wav"))
    assert len(conditioned_wavs) == 1
    assert wavfile.read(str(conditioned_wavs[0]))[0] == 16000

    mel_banks = list((tmp_path / "lake").rglob("mel_filterbank_128.npy"))
    assert len(mel_banks) == 1
    assert np.load(str(mel_banks[0])).shape[0] == 128
