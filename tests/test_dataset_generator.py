"""Unit tests for the Social Media Links to Dataset Generator."""

from scripts.generate_dataset_from_links import DatasetGenerator


def test_dataset_generator_output(tmp_path):
    generator = DatasetGenerator(output_root=tmp_path)
    res = generator.process_url("https://www.youtube.com/shorts/test_delhi_clip_001")

    assert res["video_id"].startswith("vid_")
    assert res["ground_truth_label"] in [0, 1]

    # Verify all 5 output targets are populated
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

    # Check non-empty files
    assert claims_file.stat().st_size > 0
    assert tabular_csv.stat().st_size > 0
