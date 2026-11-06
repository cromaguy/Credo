"""Tests for scripts/evaluate_accuracy.py."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from credo.config import settings
from credo.utils.ffmpeg import find_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "evaluate_accuracy.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("credo_evaluate_accuracy", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluate_accuracy = _load_module()


def test_manifest_parses_labels_and_skips_comments(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "# provenance note\n"
        "id,path,label,source,modality\n"
        "a,/tmp/real.mp4,genuine,own,\n"
        "b,/tmp/fake.mp4,1,self,\n"
        ",/tmp/fake2.mp4,manipulated,self,audio\n",
        encoding="utf-8",
    )

    rows = evaluate_accuracy.load_manifest(manifest)

    assert [row.label for row in rows] == [0, 1, 1]
    assert rows[0].sample_id == "a"
    assert rows[2].sample_id == "sample_0003"
    assert rows[2].modality == "audio"


def test_manifest_keeps_one_row_per_path(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,label\n/tmp/clip.mp4,fake\n/tmp/clip.mp4,real\n", encoding="utf-8"
    )

    assert len(evaluate_accuracy.load_manifest(manifest)) == 1


def test_manifest_rejects_unknown_label(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,label\n/tmp/clip.mp4,maybe\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        evaluate_accuracy.load_manifest(manifest)

    assert "record 2" in str(excinfo.value)


def test_manifest_requires_path_and_label_columns(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("file,label\n/tmp/clip.mp4,fake\n", encoding="utf-8")

    with pytest.raises(ValueError):
        evaluate_accuracy.load_manifest(manifest)


def test_compute_metrics_scores_perfect_separation():
    metrics = evaluate_accuracy.compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])

    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["eer"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["fpr"] <= 0.02
    assert metrics["brier"] == pytest.approx(0.025, abs=0.01)


def test_compute_metrics_is_unscorable_for_one_class():
    metrics = evaluate_accuracy.compute_metrics([1, 1, 1], [0.1, 0.2, 0.3])

    assert metrics["n"] == 3
    assert metrics["auc"] is None
    assert metrics["recall"] is None


def test_compute_metrics_is_unscorable_for_constant_scores():
    metrics = evaluate_accuracy.compute_metrics([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])

    assert metrics["auc"] is None


def test_write_then_read_rows_round_trips_numbers(tmp_path):
    out = tmp_path / "eval.csv"
    evaluate_accuracy.write_rows(
        [
            {
                "sample_id": "b",
                "path": "/tmp/b.mp4",
                "label": 1,
                "status": "ok",
                "final_target_label": 1,
                "score_visual": 0.9,
                "score_audio": None,
            },
            {
                "sample_id": "a",
                "path": "/tmp/a.mp4",
                "label": 0,
                "status": "error",
                "error": "boom",
            },
        ],
        out,
    )

    rows = evaluate_accuracy.read_rows(out)

    assert [row["sample_id"] for row in rows] == ["a", "b"]
    assert rows[0]["status"] == "error"
    assert rows[1]["final_target_label"] == 1.0
    assert rows[1]["score_audio"] is None


@pytest.mark.skipif(find_ffmpeg() is None, reason="FFmpeg is required for a real scan")
def test_cli_evaluates_one_labeled_clip(tmp_path, monkeypatch):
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

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        f"id,path,label,source,modality\nclip_1,{clip},fake,test,visual\n",
        encoding="utf-8",
    )
    out = tmp_path / "eval.csv"

    monkeypatch.setattr(settings, "asr_enabled", False)
    monkeypatch.setattr(settings, "hf_visual_enabled", False)
    monkeypatch.setattr(settings, "frame_sample_count", 6)

    code = evaluate_accuracy.main(
        [
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--lake-dir",
            str(tmp_path / "lake"),
            "--no-asr",
            "--limit",
            "1",
        ]
    )

    assert code == 0
    rows = evaluate_accuracy.read_rows(out)
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["score_visual"] is not None
    assert 0.0 <= rows[0]["score_visual"] <= 1.0
    assert rows[0]["frames"] >= 1

    summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["scored"] == 1
    assert summary["errors"] == 0
    assert summary["metrics"]["score_visual"]["n"] == 1
