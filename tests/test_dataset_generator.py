"""Unit tests for the Social Media Links to Dataset Generator."""

import subprocess

import pytest

from credo.config import settings
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.llm_client import RuleBasedClaimVerifier
from credo.errors import PipelineToolError
from credo.utils.ffmpeg import find_ffmpeg
from scripts.generate_dataset_from_links import DatasetGenerator


def test_dataset_generator_rejects_unreadable_source(tmp_path):
    """A failed ingestion must not write dataset rows for media that was never read."""
    generator = DatasetGenerator(output_root=tmp_path)

    with pytest.raises(PipelineToolError):
        generator.process_url(str(tmp_path / "missing.mp4"))

    assert not (tmp_path / "processed" / "claim_verifier" / "claims.jsonl").exists()


@pytest.mark.skipif(find_ffmpeg() is None, reason="FFmpeg is required to build a dataset")
def test_dataset_generator_output_from_local_media(tmp_path, monkeypatch):
    ffmpeg = find_ffmpeg()
    clip = tmp_path / "clip.mp4"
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
            "sine=frequency=440:sample_rate=16000",
            "-t",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )

    monkeypatch.setattr(settings, "asr_enabled", False)
    monkeypatch.setattr(settings, "fact_check_api_key", None)

    generator = DatasetGenerator(output_root=tmp_path)
    # The dataset build itself should not depend on a running LLM daemon.
    generator.claim_verifier = ClaimVerifier()
    generator.claim_verifier.llm_client = RuleBasedClaimVerifier()

    res = generator.process_url(str(clip))

    assert res["video_id"].startswith("vid_")
    assert res["ground_truth_label"] in [0, 1]

    claims_file = tmp_path / "processed" / "claim_verifier" / "claims.jsonl"
    meta_csv = tmp_path / "processed" / "visual_detector" / "metadata.csv"
    audio_csv = tmp_path / "processed" / "audio_detector" / "labels.csv"
    splice_manifest = tmp_path / "processed" / "splice_detector" / "dataset_manifest.jsonl"
    tabular_csv = tmp_path / "processed" / "meta_learner" / "meta_learner_train.csv"

    assert claims_file.exists()
    assert meta_csv.exists()
    assert audio_csv.exists()
    assert splice_manifest.exists()
    assert tabular_csv.exists()

    assert claims_file.stat().st_size > 0
    assert tabular_csv.stat().st_size > 0
