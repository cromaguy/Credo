"""Benchmark Dataset Ingestion & Unified Manifest Generator.

Ingests standard forensic research benchmarks:
- FaceForensics++ (FF++)
- DeepFake Detection Challenge (DFDC)
- FakeAVCeleb
- NewsCLIPpings

Generates standardized evaluation manifests for ``scripts/evaluate_accuracy.py``
and empirical retraining for ``scripts/train_meta_learner.py``.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional


def ingest_faceforensics(dataset_root: Path, limit: Optional[int] = None) -> List[Dict[str, str]]:
    """Discovers real and manipulated clips in FaceForensics++ hierarchy."""
    records = []
    real_dir = dataset_root / "original_sequences" / "youtube" / "c23" / "videos"
    if real_dir.exists():
        for vid in sorted(real_dir.glob("*.mp4")):
            records.append(
                {
                    "video_path": str(vid.resolve()),
                    "ground_truth": "0",  # Real
                    "video_id": f"ff_real_{vid.stem}",
                    "category": "authentic_face",
                }
            )
            if limit and len(records) >= limit // 2:
                break

    manip_methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    for method in manip_methods:
        method_dir = dataset_root / "manipulated_sequences" / method / "c23" / "videos"
        if method_dir.exists():
            for vid in sorted(method_dir.glob("*.mp4")):
                records.append(
                    {
                        "video_path": str(vid.resolve()),
                        "ground_truth": "1",  # Fake
                        "video_id": f"ff_{method.lower()}_{vid.stem}",
                        "category": method.lower(),
                    }
                )
                if limit and len(records) >= limit:
                    break

    return records


def ingest_dfdc(dataset_root: Path, limit: Optional[int] = None) -> List[Dict[str, str]]:
    """Parses DFDC metadata.json files across sub-folders."""
    records = []
    for meta_file in dataset_root.rglob("metadata.json"):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            folder = meta_file.parent
            for filename, info in meta.items():
                vid_path = folder / filename
                if not vid_path.exists():
                    continue
                is_fake = str(info.get("label", "")).upper() == "FAKE"
                records.append(
                    {
                        "video_path": str(vid_path.resolve()),
                        "ground_truth": "1" if is_fake else "0",
                        "video_id": f"dfdc_{vid_path.stem}",
                        "category": "dfdc_synthetic" if is_fake else "dfdc_real",
                    }
                )
                if limit and len(records) >= limit:
                    return records
        except Exception:
            continue
    return records


def ingest_fakeavceleb(dataset_root: Path, limit: Optional[int] = None) -> List[Dict[str, str]]:
    """Parses FakeAVCeleb meta.csv."""
    records = []
    meta_csv = dataset_root / "meta.csv"
    if not meta_csv.exists():
        return records

    with open(meta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_path = row.get("path") or row.get("filename")
            if not rel_path:
                continue
            vid_path = dataset_root / rel_path
            if not vid_path.exists():
                continue
            method = str(row.get("method", "real")).lower()
            is_fake = method != "real"
            records.append(
                {
                    "video_path": str(vid_path.resolve()),
                    "ground_truth": "1" if is_fake else "0",
                    "video_id": f"favc_{vid_path.stem}",
                    "category": method,
                }
            )
            if limit and len(records) >= limit:
                break
    return records


def build_unified_manifest(
    ff_root: Optional[str] = None,
    dfdc_root: Optional[str] = None,
    fakeavceleb_root: Optional[str] = None,
    output_csv: str = "configs/accuracy_manifest.csv",
    limit: Optional[int] = None,
) -> int:
    """Combines discovered datasets into a single evaluation CSV."""
    all_records: List[Dict[str, str]] = []

    if ff_root and Path(ff_root).exists():
        all_records.extend(ingest_faceforensics(Path(ff_root), limit=limit))
    if dfdc_root and Path(dfdc_root).exists():
        all_records.extend(ingest_dfdc(Path(dfdc_root), limit=limit))
    if fakeavceleb_root and Path(fakeavceleb_root).exists():
        all_records.extend(ingest_fakeavceleb(Path(fakeavceleb_root), limit=limit))

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["video_path", "ground_truth", "video_id", "category"]
        )
        writer.writeheader()
        writer.writerows(all_records)

    print(f"Generated unified benchmark manifest with {len(all_records)} samples at {out_path}")
    return len(all_records)


if __name__ == "__main__":
    try:
        from credo.banner import print_banner
        print_banner()
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Ingest forensic datasets into unified manifest")
    parser.add_argument("--ff-root", help="Path to FaceForensics++ root directory")
    parser.add_argument("--dfdc-root", help="Path to DFDC dataset root directory")
    parser.add_argument("--fakeavceleb-root", help="Path to FakeAVCeleb root directory")
    parser.add_argument("--output", default="configs/accuracy_manifest.csv", help="Output CSV path")
    parser.add_argument("--limit", type=int, default=None, help="Max records to ingest")
    args = parser.parse_args()

    build_unified_manifest(
        ff_root=args.ff_root,
        dfdc_root=args.dfdc_root,
        fakeavceleb_root=args.fakeavceleb_root,
        output_csv=args.output,
        limit=args.limit,
    )
