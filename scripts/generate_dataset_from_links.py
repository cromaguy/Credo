"""Social Media Links to Dataset Generator.

Converts social media video URLs (YouTube, Instagram, TikTok, X) or local video files
into formatted training datasets across all 5 verification components:
1. Claim & Intent Verifier (claims.jsonl)
2. Visual Forgeries Detector (frames/ and metadata.csv)
3. Audio Forgeries Detector (wavs/, spectrograms/, and labels.csv)
4. Temporal & Spatial Splice Detector (dataset_manifest.jsonl)
5. Meta-Learner tabular dataset (meta_learner_train.csv)
"""

import argparse
import csv
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.ingestion.broker import IngestionBroker
from credo.ingestion.content_lake import ContentLake
from credo.preprocessing.pipeline import PreprocessingPipeline
from credo.schemas import (
    AudioDetectorResult,
    ClaimVerifierResult,
    SpliceDetectorResult,
    VisualDetectorResult,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dataset_generator")


def compute_multimodal_context_embedding(
    visual_res: VisualDetectorResult,
    audio_res: AudioDetectorResult,
    splice_res: SpliceDetectorResult,
    claim_res: ClaimVerifierResult,
) -> List[float]:
    """Computes a normalized multimodal context embedding vector from forensic features."""
    raw = [
        float(visual_res.visual_fake_score - 0.5),
        float(audio_res.audio_fake_score - 0.5),
        float(splice_res.sync_error_rate - 0.5),
        float(claim_res.claim_confidence - 0.5),
        float(visual_res.compression_rate - 0.5),
    ]
    norm = sum(x**2 for x in raw) ** 0.5
    if norm > 1e-6:
        return [round(x / norm, 4) for x in raw]
    return [round(x, 4) for x in raw]


class DatasetGenerator:
    """Orchestrates downloading social links and packaging them into training datasets."""

    def __init__(self, output_root: Path, content_lake_dir: Optional[Path] = None):
        self.output_root = output_root
        self.lake = ContentLake(base_dir=str(content_lake_dir or (output_root / "content_lake")))
        self.broker = IngestionBroker(content_lake=self.lake)
        self.preprocessor = PreprocessingPipeline(content_lake=self.lake)

        self.claim_verifier = ClaimVerifier()
        self.visual_detector = VisualDetector()
        self.audio_detector = AudioDetector()
        self.splice_detector = SpliceDetector()

        self.claim_dir = self.output_root / "processed" / "claim_verifier"
        self.visual_dir = self.output_root / "processed" / "visual_detector"
        self.audio_dir = self.output_root / "processed" / "audio_detector"
        self.splice_dir = self.output_root / "processed" / "splice_detector"
        self.meta_dir = self.output_root / "processed" / "meta_learner"

        self._init_directories()

    def _init_directories(self):
        for d in [
            self.claim_dir,
            self.visual_dir / "frames",
            self.visual_dir / "masks",
            self.audio_dir / "wavs",
            self.audio_dir / "spectrograms",
            self.splice_dir / "sequences",
            self.meta_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def process_url(self, url: str, ground_truth_label: Optional[int] = None) -> dict:
        """Processes a single video URL and distributes artifacts to dataset partitions."""
        logger.info(f"Ingesting: {url}")
        ingestion = self.broker.ingest(url)

        logger.info(f"Extracting features for video: {ingestion.video_id}")
        features = self.preprocessor.process(ingestion)

        claim_res = self.claim_verifier.analyze(ingestion, features)
        visual_res = self.visual_detector.analyze(ingestion, features)
        audio_res = self.audio_detector.analyze(ingestion, features)
        splice_res = self.splice_detector.analyze(ingestion, features)

        if ground_truth_label is None:
            is_fake = (
                visual_res.visual_fake_score > 0.50
                or audio_res.audio_fake_score > 0.50
                or claim_res.claim_confidence < 0.40
                or splice_res.ssim_drop_flag
            )
            ground_truth_label = 1 if is_fake else 0

        embedding_vec = compute_multimodal_context_embedding(
            visual_res=visual_res,
            audio_res=audio_res,
            splice_res=splice_res,
            claim_res=claim_res,
        )
        claim_entry = {
            "sample_id": f"claim_{ingestion.video_id}",
            "claim_text": features.full_transcript_text or ingestion.title or "Uncaptioned reel",
            "media_context": embedding_vec,
            "retrieved_evidence": claim_res.retrieved_evidence,
            "veracity_label": claim_res.veracity_label,
            "reasoning_trace": claim_res.reasoning_trace,
        }
        claims_file = self.claim_dir / "claims.jsonl"
        with open(claims_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(claim_entry) + "\n")

        visual_records = []
        for idx, fp in enumerate(features.enhanced_frame_paths):
            src_frame = Path(fp)
            if src_frame.exists():
                dst_frame = self.visual_dir / "frames" / f"{ingestion.video_id}_f{idx:03d}.png"
                if not dst_frame.exists():
                    shutil.copy2(src_frame, dst_frame)

                visual_records.append(
                    {
                        "frame_id": f"{ingestion.video_id}_f{idx:03d}",
                        "frame_tensor_path": str(dst_frame.relative_to(self.output_root)),
                        "manipulation_mask_path": "",
                        "forgery_type": visual_res.forgery_type,
                        "compression_rate": visual_res.compression_rate,
                    }
                )

        meta_csv = self.visual_dir / "metadata.csv"
        file_exists = meta_csv.exists()
        with open(meta_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "frame_id",
                    "frame_tensor_path",
                    "manipulation_mask_path",
                    "forgery_type",
                    "compression_rate",
                ],
            )
            if not file_exists:
                writer.writeheader()
            for r in visual_records:
                writer.writerow(r)

        if features.conditioned_audio_path and Path(features.conditioned_audio_path).exists():
            dst_wav = self.audio_dir / "wavs" / f"{ingestion.video_id}.wav"
            shutil.copy2(features.conditioned_audio_path, dst_wav)

            dst_mel = self.audio_dir / "spectrograms" / f"{ingestion.video_id}_mel.npy"
            if features.mel_spectrogram_path and Path(features.mel_spectrogram_path).exists():
                shutil.copy2(features.mel_spectrogram_path, dst_mel)

            audio_labels_csv = self.audio_dir / "labels.csv"
            audio_exists = audio_labels_csv.exists()
            with open(audio_labels_csv, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "sample_id",
                        "audio_waveform",
                        "mel_spectrogram",
                        "voice_clone_label",
                        "vocoder_type",
                    ],
                )
                if not audio_exists:
                    writer.writeheader()
                writer.writerow(
                    {
                        "sample_id": f"audio_{ingestion.video_id}",
                        "audio_waveform": str(dst_wav.relative_to(self.output_root)),
                        "mel_spectrogram": str(dst_mel.relative_to(self.output_root)),
                        "voice_clone_label": audio_res.voice_clone_label,
                        "vocoder_type": audio_res.vocoder_type or "Unknown",
                    }
                )

        splice_entry = {
            "sequence_id": f"splice_{ingestion.video_id}",
            "frame_sequence": [
                str(Path(p).relative_to(self.output_root)) for p in features.enhanced_frame_paths
            ],
            "audio_sequence": str(dst_wav.relative_to(self.output_root))
            if "dst_wav" in locals()
            else "",
            "ssim_drop_flag": splice_res.ssim_drop_flag,
            "sync_offset_ms": splice_res.sync_offset_ms,
            "is_spliced": bool(splice_res.ssim_drop_flag or abs(splice_res.sync_offset_ms) > 100),
        }
        splice_manifest = self.splice_dir / "dataset_manifest.jsonl"
        with open(splice_manifest, "a", encoding="utf-8") as f:
            f.write(json.dumps(splice_entry) + "\n")

        meta_row = {
            "claim_confidence": round(claim_res.claim_confidence, 4),
            "visual_fake_score": round(visual_res.visual_fake_score, 4),
            "audio_fake_score": round(audio_res.audio_fake_score, 4),
            "sync_error_rate": round(splice_res.sync_error_rate, 4),
            "sync_offset_abs_ms": abs(splice_res.sync_offset_ms),
            "compression_rate": round(visual_res.compression_rate, 4),
            "platform_source": ingestion.platform.value,
            "final_target_label": ground_truth_label,
        }
        meta_csv = self.meta_dir / "meta_learner_train.csv"
        meta_exists = meta_csv.exists()
        with open(meta_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "claim_confidence",
                    "visual_fake_score",
                    "audio_fake_score",
                    "sync_error_rate",
                    "sync_offset_abs_ms",
                    "compression_rate",
                    "platform_source",
                    "final_target_label",
                ],
            )
            if not meta_exists:
                writer.writeheader()
            writer.writerow(meta_row)

        return {
            "video_id": ingestion.video_id,
            "platform": ingestion.platform.value,
            "ground_truth_label": ground_truth_label,
            "visual_fake_score": visual_res.visual_fake_score,
            "audio_fake_score": audio_res.audio_fake_score,
        }

    def build_from_links_file(self, file_path: Path) -> List[dict]:
        """Reads a list of URLs or a CSV file with url,label columns."""
        results = []
        if not file_path.exists():
            raise FileNotFoundError(f"Links file not found: {file_path}")

        lines = [
            line.strip()
            for line in file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        for line in lines:
            if line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            url = parts[0]
            label = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            try:
                res = self.process_url(url=url, ground_truth_label=label)
                results.append(res)
            except Exception as e:
                logger.error(f"Failed to process {url}: {e}")

        return results


def main():
    from credo.banner import print_banner

    print_banner()

    parser = argparse.ArgumentParser(description="Social Media Links to Training Dataset Generator")
    parser.add_argument(
        "--links-file", "-f", type=str, help="Text/CSV file containing social media URLs."
    )
    parser.add_argument("--url", "-u", type=str, help="Single social media URL to process.")
    parser.add_argument(
        "--label",
        "-l",
        type=int,
        choices=[0, 1],
        help="Optional ground-truth label (0=Real, 1=Fake).",
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="./data", help="Root directory for dataset exports."
    )

    args = parser.parse_args()
    generator = DatasetGenerator(output_root=Path(args.output_dir))

    if args.links_file:
        res = generator.build_from_links_file(Path(args.links_file))
        print(
            f"Processed {len(res)} social media URLs into datasets under: {args.output_dir}/processed/"
        )
    elif args.url:
        res = generator.process_url(args.url, ground_truth_label=args.label)
        print(f"Processed {args.url}. Target label: {res['ground_truth_label']}")
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
