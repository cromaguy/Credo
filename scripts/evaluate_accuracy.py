"""Offline accuracy evaluation for Credo's forensic detectors and fusion layer.

Runs the real Level 0 -> Level 3 path (ingestion, preprocessing, detectors, rule
combiner, meta-learner) over a labeled manifest and reports how well each branch
separates manipulated media from authentic media.

Why this exists: ``scripts/train_meta_learner.py`` validates on feature vectors
drawn from its own synthetic generator, so its ROC-AUC only measures how
separable the generator's rules are. Accuracy claims need labeled files.

Manifest format (CSV, UTF-8; blank lines and lines starting with '#' are ignored):

    id,path,label,source,modality

    path      Local video file or a URL yt-dlp supports. Required. Audio-only
              files (for example a bare .wav) still need a video track, so mux
              them against a still image before listing them.
    label     real | genuine | authentic | 0  or  fake | manipulated | 1.
    source    Optional provenance note (dataset name, URL, generator).
    modality  Optional expected manipulation channel: visual | audio | av.
    id        Optional stable sample id; defaults to sample_0001, sample_0002...

Outputs, written next to ``--out``:

    <name>.csv            Per-sample scores and diagnostics. The six feature
                          columns plus ``final_target_label`` are directly
                          usable as ``train_meta_learner.py --data-path``.
    <name>.summary.json   Metrics for every score column and per modality.

Every score is a manipulated probability (higher = fake): ROC-AUC, PR-AUC,
equal error rate, Brier score, and recall at a fixed false-positive rate on
authentic samples (the operating point a credibility product actually needs).

Usage:
    python scripts/evaluate_accuracy.py --manifest eval_manifest.csv \\
        --out reports/accuracy/run1.csv --no-asr

Claim verification defaults to the deterministic offline engine so a run is
reproducible and needs no network; ``--claim-provider configured`` uses the
engine selected in settings (Ollama/OpenAI/Anthropic).
"""

import argparse
import csv
import io
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)

from credo.config import settings
from credo.detectors.llm_client import BaseLLMClient, create_llm_client
from credo.fusion.rule_combiner import WeightedRuleCombiner
from credo.orchestrator import CredoPipeline
from credo.schemas import DetectorResults

REAL_LABELS = {"real", "genuine", "authentic", "0", "false", "negative"}
FAKE_LABELS = {"fake", "manipulated", "synthetic", "1", "true", "positive"}

# CSV columns are ordered so the feature block can be read as training data.
OUTPUT_COLUMNS = (
    "sample_id",
    "path",
    "label",
    "source",
    "modality",
    "status",
    "error",
    "claim_confidence",
    "visual_fake_score",
    "audio_fake_score",
    "sync_error_rate",
    "sync_offset_abs_ms",
    "compression_rate",
    "final_target_label",
    "score_claim",
    "score_visual",
    "score_audio",
    "score_splice",
    "score_rule",
    "score_fused",
    "rule_credibility",
    "fused_credibility",
    "verdict",
    "confidence_level",
    "visual_mode",
    "audio_mode",
    "sync_measurable",
    "model_loaded",
    "booster_used",
    "frames",
    "transcript_source",
    "seconds",
)

NUMERIC_COLUMNS = (
    "final_target_label",
    "claim_confidence",
    "visual_fake_score",
    "audio_fake_score",
    "sync_error_rate",
    "sync_offset_abs_ms",
    "compression_rate",
    "score_claim",
    "score_visual",
    "score_audio",
    "score_splice",
    "score_rule",
    "score_fused",
    "rule_credibility",
    "fused_credibility",
    "confidence_level",
    "frames",
    "seconds",
)

SCORE_COLUMNS = (
    ("score_claim", "claim"),
    ("score_visual", "visual"),
    ("score_audio", "audio"),
    ("score_splice", "splice"),
    ("score_rule", "rule fusion"),
    ("score_fused", "model fusion"),
)

MODALITY_BRANCH = {
    "visual": "score_visual",
    "audio": "score_audio",
    "av": "score_fused",
}


@dataclass(frozen=True)
class ManifestRow:
    """One labeled sample from an evaluation manifest."""

    sample_id: str
    path: str
    label: int
    source: str = ""
    modality: str = "unknown"


def _record_strings(raw: dict[str, Any]) -> dict[str, str]:
    return {
        (str(key).strip().lower() if key is not None else ""): (
            str(value).strip() if value is not None else ""
        )
        for key, value in raw.items()
    }


def _identity(path: str) -> str:
    """Normalises a manifest path so the same file is not scored twice."""
    if path.lower().startswith(("http://", "https://")):
        return path
    return os.path.normcase(str(Path(path).expanduser().resolve()))


def parse_label(raw: str) -> int:
    """Maps a manifest label to 0 (authentic) or 1 (manipulated)."""
    text = str(raw or "").strip().lower()
    if text in REAL_LABELS:
        return 0
    if text in FAKE_LABELS:
        return 1
    raise ValueError(
        f"unrecognised label {raw!r}; use real/genuine/0 or fake/manipulated/1"
    )


def load_manifest(path: Path) -> list[ManifestRow]:
    """Reads and validates an evaluation manifest, preserving first occurrence."""
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")

    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    fields = {str(field or "").strip().lower() for field in (reader.fieldnames or [])}
    if not {"path", "label"} <= fields:
        raise ValueError(
            f"{path}: manifest needs 'path' and 'label' columns, found {sorted(fields)}"
        )

    rows: list[ManifestRow] = []
    seen: set[str] = set()
    for index, raw in enumerate(reader, start=2):
        record = _record_strings(raw)
        sample_path = record.get("path", "")
        if not sample_path:
            raise ValueError(f"{path}: record {index} has an empty path")
        try:
            label = parse_label(record.get("label", ""))
        except ValueError as error:
            raise ValueError(f"{path}: record {index}: {error}") from error

        identity = _identity(sample_path)
        if identity in seen:
            continue
        seen.add(identity)

        rows.append(
            ManifestRow(
                sample_id=record.get("id") or f"sample_{len(rows) + 1:04d}",
                path=sample_path,
                label=label,
                source=record.get("source", ""),
                modality=(record.get("modality") or "unknown").lower(),
            )
        )

    if not rows:
        raise ValueError(f"{path}: manifest contains no samples")
    return rows


def _to_number(value: Any) -> float | None:
    text = str(value if value is not None else "").strip()
    if not text or text.lower() in {"none", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    """Writes the per-sample CSV, sorted by sample id for stable diffs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: str(item.get("sample_id", ""))):
            writer.writerow(
                {key: ("" if value is None else value) for key, value in row.items()}
            )


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Reads a per-sample CSV back, coercing the numeric columns."""
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for column in NUMERIC_COLUMNS:
            row[column] = _to_number(row.get(column))
    return rows


def compute_metrics(
    labels: list[int], scores: list[float], max_fpr: float = 0.02
) -> dict[str, float | int | None]:
    """Summarises rank quality and the operating point for one score column.

    Args:
        labels: 0 for authentic, 1 for manipulated.
        scores: manipulated probability; higher must mean more likely fake.
        max_fpr: false-positive budget on authentic samples for the recall point.
    """
    labels_arr = np.asarray(list(labels), dtype=int)
    scores_arr = np.asarray(list(scores), dtype=float)
    n = int(labels_arr.size)
    positives = int(labels_arr.sum()) if n else 0
    result: dict[str, float | int | None] = {
        "n": n,
        "positives": positives,
        "negatives": n - positives,
        "auc": None,
        "pr_auc": None,
        "eer": None,
        "brier": None,
        "recall": None,
        "fpr": None,
        "threshold": None,
    }
    if n < 2 or positives == 0 or positives == n:
        return result
    if not np.all(np.isfinite(scores_arr)) or float(np.ptp(scores_arr)) == 0.0:
        return result

    result["auc"] = float(roc_auc_score(labels_arr, scores_arr))
    result["pr_auc"] = float(average_precision_score(labels_arr, scores_arr))
    result["brier"] = float(brier_score_loss(labels_arr, np.clip(scores_arr, 0.0, 1.0)))

    fpr, tpr, thresholds = roc_curve(labels_arr, scores_arr)
    fnr = 1.0 - tpr
    eer_index = int(np.argmin(np.abs(fnr - fpr)))
    result["eer"] = float((fpr[eer_index] + fnr[eer_index]) / 2.0)

    within_budget = np.where(fpr <= max_fpr)[0]
    if within_budget.size:
        point = int(within_budget[np.argmax(tpr[within_budget])])
        result["recall"] = float(tpr[point])
        result["fpr"] = float(fpr[point])
        result["threshold"] = float(thresholds[point])
    return result


def evaluate_sample(
    pipeline: CredoPipeline, row: ManifestRow, claim_client: BaseLLMClient | None
) -> dict[str, Any]:
    """Runs one sample through Levels 0-3 and returns a flat result record."""
    started = time.perf_counter()
    record: dict[str, Any] = {
        "sample_id": row.sample_id,
        "path": row.path,
        "label": row.label,
        "source": row.source,
        "modality": row.modality,
        "status": "ok",
        "error": "",
    }

    try:
        ingestion = pipeline.ingestion_broker.ingest(row.path)
        features = pipeline.preprocessor.process(ingestion)
        visual = pipeline.visual_detector.analyze(ingestion, features)
        audio = pipeline.audio_detector.analyze(ingestion, features)
        splice = pipeline.splice_detector.analyze(ingestion, features)
        claim = pipeline.claim_verifier.analyze(
            ingestion, features, llm_client=claim_client
        )

        results = DetectorResults(claim=claim, visual=visual, audio=audio, splice=splice)
        rule_score, _, _ = WeightedRuleCombiner().combine(results)
        fused_score, verdict, confidence, vector = pipeline.meta_learner.predict(
            ingestion, results
        )
    except Exception as error:  # one broken clip must not abort the whole run
        record["status"] = "error"
        record["error"] = f"{type(error).__name__}: {error}"[:400]
        record["seconds"] = round(time.perf_counter() - started, 2)
        return record

    record.update({key: round(float(value), 6) for key, value in vector.items()})
    record.update(
        {
            "final_target_label": row.label,
            "score_claim": round(1.0 - float(claim.claim_confidence), 6),
            "score_visual": visual.visual_fake_score,
            "score_audio": audio.audio_fake_score,
            "score_splice": splice.sync_error_rate,
            "score_rule": round(1.0 - float(rule_score), 6),
            "score_fused": round(1.0 - float(fused_score), 6),
            "rule_credibility": round(float(rule_score), 6),
            "fused_credibility": round(float(fused_score), 6),
            "verdict": verdict.value,
            "confidence_level": confidence,
            "visual_mode": visual.mode,
            "audio_mode": audio.mode,
            "sync_measurable": bool(splice.sync_measurable),
            "model_loaded": bool(
                pipeline.meta_learner.model is not None
                or pipeline.meta_learner.rf_model is not None
            ),
            "booster_used": bool(pipeline.meta_learner.last_used_model),
            "frames": len(features.enhanced_frame_paths),
            "transcript_source": features.transcript_source,
            "seconds": round(time.perf_counter() - started, 2),
        }
    )
    return record


def evaluate(
    rows: list[ManifestRow],
    pipeline: CredoPipeline,
    claim_client: BaseLLMClient | None,
    out_path: Path,
    *,
    limit: int = 0,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Evaluates pending manifest rows, checkpointing the CSV after each sample."""
    collected = read_rows(out_path) if (skip_existing and out_path.exists()) else []
    already_done = {
        str(record.get("sample_id"))
        for record in collected
        if record.get("status") == "ok"
    }
    pending = [row for row in rows if row.sample_id not in already_done]
    if limit > 0:
        pending = pending[:limit]

    if not pending:
        print(f"Nothing to do: {len(collected)} sample(s) already in {out_path}.", flush=True)
        return collected

    for index, row in enumerate(pending, start=1):
        print(
            f"[{index}/{len(pending)}] {row.sample_id} label={row.label} {row.path}",
            flush=True,
        )
        record = evaluate_sample(pipeline, row, claim_client)
        if record["status"] != "ok":
            print(f"    failed: {record['error']}", flush=True)
        collected.append(record)
        write_rows(collected, out_path)
    return collected


def _pairs(rows: list[dict[str, Any]], column: str) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    scores: list[float] = []
    for row in rows:
        label = row.get("final_target_label")
        score = row.get(column)
        if label is None or score is None:
            continue
        labels.append(int(label))
        scores.append(float(score))
    return labels, scores


def build_summary(
    out_path: Path, manifest_path: Path, max_fpr: float
) -> dict[str, Any]:
    """Computes metrics from the written CSV so the JSON matches the file."""
    rows = read_rows(out_path)
    scored = [
        row
        for row in rows
        if row.get("status") == "ok" and row.get("final_target_label") is not None
    ]

    metrics = {
        column: compute_metrics(*_pairs(scored, column), max_fpr=max_fpr)
        for column, _ in SCORE_COLUMNS
    }

    by_modality: dict[str, Any] = {}
    for modality in sorted({str(row.get("modality") or "unknown") for row in scored}):
        branch = MODALITY_BRANCH.get(modality)
        if branch is None:
            continue
        subset = [
            row for row in scored if str(row.get("modality") or "unknown") == modality
        ]
        by_modality[modality] = {
            "n": len(subset),
            "branch": branch,
            "metrics": compute_metrics(*_pairs(subset, branch), max_fpr=max_fpr),
        }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "manifest": str(manifest_path),
        "output_csv": str(out_path),
        "max_fpr": float(max_fpr),
        "attempted": len(rows),
        "scored": len(scored),
        "errors": len(rows) - len(scored),
        "diagnostics": {
            "booster_used": sum(
                1 for row in scored if str(row.get("booster_used")).lower() == "true"
            ),
            "sync_measurable": sum(
                1 for row in scored if str(row.get("sync_measurable")).lower() == "true"
            ),
            "visual_hybrid_model": sum(
                1 for row in scored if row.get("visual_mode") == "hybrid_model"
            ),
            "audio_hybrid_model": sum(
                1 for row in scored if row.get("audio_mode") == "hybrid_model"
            ),
        },
        "metrics": metrics,
        "by_modality": by_modality,
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def print_summary(summary: dict[str, Any], out_path: Path, summary_path: Path) -> None:
    print("", flush=True)
    print(
        f"Attempted {summary['attempted']} sample(s): "
        f"{summary['scored']} scored, {summary['errors']} error(s).",
        flush=True,
    )
    print(f"CSV: {out_path}", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    print("", flush=True)

    header = (
        f"{'score':<13}{'n':>5}{'AUC':>8}{'PR-AUC':>9}{'EER':>8}"
        f"{'Brier':>8}{'recall':>9}{'FPR':>7}"
    )
    print(header)
    print("-" * len(header))
    for column, label in SCORE_COLUMNS:
        metrics = summary["metrics"].get(column, {})
        print(
            f"{label:<13}{int(metrics.get('n') or 0):>5}"
            f"{_fmt(metrics.get('auc')):>8}"
            f"{_fmt(metrics.get('pr_auc')):>9}"
            f"{_fmt(metrics.get('eer')):>8}"
            f"{_fmt(metrics.get('brier')):>8}"
            f"{_fmt(metrics.get('recall')):>9}"
            f"{_fmt(metrics.get('fpr')):>7}"
        )

    if summary["by_modality"]:
        print("", flush=True)
        print(f"Per modality (recall at <= {summary['max_fpr']:.0%} FPR):", flush=True)
        for modality, entry in summary["by_modality"].items():
            metrics = entry["metrics"]
            print(
                f"  {modality:<8} n={entry['n']:<4} branch={entry['branch']:<13} "
                f"AUC={_fmt(metrics.get('auc'))} recall={_fmt(metrics.get('recall'))}",
                flush=True,
            )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure Credo detector and fusion accuracy on labeled media."
    )
    parser.add_argument("--manifest", required=True, help="Labeled sample CSV.")
    parser.add_argument(
        "--out",
        default=None,
        help="Per-sample CSV path (default: reports/accuracy/eval_<timestamp>.csv).",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Score at most N pending samples (0 = all)."
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse rows already marked ok in the output CSV and score the rest.",
    )
    parser.add_argument(
        "--max-fpr",
        type=float,
        default=0.02,
        help="False-positive budget for the reported recall point (default 0.02).",
    )
    parser.add_argument(
        "--no-asr",
        action="store_true",
        help="Skip speech transcription for the run (faster; claim uses title/subtitles).",
    )
    parser.add_argument(
        "--claim-provider",
        choices=["offline", "configured"],
        default="offline",
        help="offline = deterministic rules (default, reproducible); configured = settings.",
    )
    parser.add_argument(
        "--lake-dir",
        default=None,
        help="Content-lake directory for this run (default: settings.content_lake_dir).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = Path(args.manifest)
    try:
        rows = load_manifest(manifest_path)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = (
        Path(args.out)
        if args.out
        else Path("reports") / "accuracy" / f"eval_{stamp}.csv"
    )
    claim_client = (
        create_llm_client(provider="offline")
        if args.claim_provider == "offline"
        else None
    )

    previous_asr = settings.asr_enabled
    if args.no_asr:
        settings.asr_enabled = False
    try:
        pipeline = CredoPipeline(content_lake_dir=args.lake_dir)
        collected = evaluate(
            rows,
            pipeline,
            claim_client,
            out_path,
            limit=args.limit,
            skip_existing=args.skip_existing,
        )
    finally:
        settings.asr_enabled = previous_asr

    write_rows(collected, out_path)
    summary = build_summary(out_path, manifest_path, args.max_fpr)
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary, out_path, summary_path)
    return 0 if summary["scored"] else 1


if __name__ == "__main__":
    sys.exit(main())
