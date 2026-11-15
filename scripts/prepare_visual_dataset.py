"""Prepares real-world visual manipulation benchmark features from FaceForensics++ (C23).

Extracts keyframes and facial bounding boxes, and calculates forensic metrics
(2D FFT azimuthal kurtosis, ELA recompression error, Laplacian smoothness,
sensor noise uniformity, chroma deficit, and facial boundary seam inconsistency).
Supports both uncompressed directories and archive containers.
"""

import argparse
import logging
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from credo.detectors.face_extractor import FaceExtractor
from credo.detectors.visual_detector import analyze_frame_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("visual_preprocessor")


def extract_features_from_video(
    video_path: str | Path,
    face_extractor: FaceExtractor,
    sample_frame_idx: int = 15,
) -> dict[str, float] | None:
    try:
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return None

        target_frame = min(sample_frame_idx, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame_bgr = cap.read()
        cap.release()

        if not ret or frame_bgr is None:
            return None

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)

        metrics = analyze_frame_metrics(img)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        face_extractor._lazy_init()
        boundary_seam = 0.0
        if face_extractor._yunet is not None:
            face_extractor._yunet.setInputSize((frame_bgr.shape[1], frame_bgr.shape[0]))
            _, detected = face_extractor._yunet.detect(frame_bgr)
            if detected is not None and len(detected) > 0:
                bx, by, bw, bh = detected[0][:4]
                boundary_seam = face_extractor._measure_boundary_inconsistency(
                    gray, int(bx), int(by), int(bw), int(bh)
                )
        elif face_extractor._cascade is not None:
            faces = face_extractor._cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
            )
            if len(faces) > 0:
                x, y, w, h = faces[0]
                boundary_seam = face_extractor._measure_boundary_inconsistency(gray, x, y, w, h)

        return {
            "fft_anomaly": metrics.get("fft_anomaly", 0.0),
            "ela_score": metrics.get("ela_score", 0.0),
            "sharpness": metrics.get("sharpness", 0.0),
            "high_frequency_ratio": metrics.get("high_frequency_ratio", 0.0),
            "blockiness": metrics.get("blockiness", 0.0),
            "noise_uniformity": metrics.get("noise_uniformity", 0.0),
            "chroma_smoothness": metrics.get("chroma_smoothness", 0.0),
            "smoothness": metrics.get("smoothness", 0.0),
            "boundary_seam": boundary_seam,
        }
    except Exception as e:
        logger.debug("Extraction failed for %s: %s", video_path, e)
        return None


def prepare_faceforensics(
    source_path: Path,
    output_dir: Path,
    samples_per_category: int = 150,
    random_seed: int = 42,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(random_seed)

    face_extractor = FaceExtractor()
    is_archive = source_path.suffix.lower() == ".zip" and source_path.is_file()

    categories = {
        "original": (0, "Authentic"),
        "Deepfakes": (1, "FaceSwap_Deepfake"),
        "Face2Face": (1, "FaceReenactment_Face2Face"),
        "FaceShifter": (1, "FaceSwap_FaceShifter"),
        "FaceSwap": (1, "FaceSwap_Classic"),
        "NeuralTextures": (1, "NeuralTextures"),
    }

    records = []

    if is_archive:
        logger.info("Opening FaceForensics++ archive: %s", source_path)
        with zipfile.ZipFile(source_path, "r") as z:
            all_members = [f for f in z.namelist() if f.endswith(".mp4")]
            logger.info("Found %d video files in archive.", len(all_members))

            for cat_name, (label_id, label_str) in categories.items():
                cat_files = [f for f in all_members if f"/{cat_name}/" in f]
                np.random.shuffle(cat_files)
                selected = cat_files[:samples_per_category]
                logger.info("Extracting %d samples from category '%s'...", len(selected), cat_name)

                for idx, zip_file in enumerate(selected):
                    raw_bytes = z.read(zip_file)
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                        tmp.write(raw_bytes)
                        tmp_path = tmp.name

                    feats = extract_features_from_video(tmp_path, face_extractor)
                    Path(tmp_path).unlink(missing_ok=True)

                    if feats is None:
                        continue

                    feats["video_file"] = Path(zip_file).name
                    feats["category"] = cat_name
                    feats["label"] = label_id
                    feats["label_name"] = label_str
                    records.append(feats)

                    if (idx + 1) % 50 == 0:
                        logger.info("  [%s] Processed %d / %d...", cat_name, idx + 1, len(selected))
    else:
        base_dir = (
            source_path
            if any((source_path / cat).exists() for cat in categories)
            else source_path / "FaceForensics++_C23"
        )
        logger.info("Reading FaceForensics++ directory: %s", base_dir)

        for cat_name, (label_id, label_str) in categories.items():
            cat_dir = base_dir / cat_name
            if not cat_dir.exists():
                logger.warning("Category directory %s not found.", cat_dir)
                continue

            cat_files = list(cat_dir.glob("*.mp4"))
            np.random.shuffle(cat_files)
            selected = cat_files[:samples_per_category]
            logger.info("Extracting %d samples from category '%s'...", len(selected), cat_name)

            for idx, vid_path in enumerate(selected):
                feats = extract_features_from_video(vid_path, face_extractor)
                if feats is None:
                    continue

                feats["video_file"] = vid_path.name
                feats["category"] = cat_name
                feats["label"] = label_id
                feats["label_name"] = label_str
                records.append(feats)

                if (idx + 1) % 50 == 0:
                    logger.info("  [%s] Processed %d / %d...", cat_name, idx + 1, len(selected))

    df = pd.DataFrame(records)
    logger.info("Extracted %d valid samples across %d categories.", len(df), len(categories))

    csv_out = output_dir / "faceforensics_metrics.csv"
    df.to_csv(csv_out, index=False)
    logger.info("Saved visual features to %s", csv_out)

    feature_cols = [
        "fft_anomaly",
        "ela_score",
        "sharpness",
        "high_frequency_ratio",
        "blockiness",
        "noise_uniformity",
        "chroma_smoothness",
        "smoothness",
        "boundary_seam",
    ]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    npz_out = output_dir / "faceforensics_features.npz"
    np.savez_compressed(npz_out, features=X, labels=y, feature_names=feature_cols)
    logger.info("Saved visual feature tensors to %s", npz_out)

    return csv_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FaceForensics++ Visual Dataset")
    parser.add_argument(
        "--source-path",
        type=str,
        default="data/raw/visual/FaceForensics++_C23",
        help="Path to uncompressed directory or zip archive",
    )
    parser.add_argument("--output-dir", type=str, default="data/processed/visual")
    parser.add_argument("--samples-per-category", type=int, default=150)
    args = parser.parse_args()

    prepare_faceforensics(
        source_path=Path(args.source_path),
        output_dir=Path(args.output_dir),
        samples_per_category=args.samples_per_category,
    )


if __name__ == "__main__":
    main()
