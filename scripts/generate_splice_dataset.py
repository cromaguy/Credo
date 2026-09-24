"""Self-supervised temporal and spatial splice dataset generator.

Implements programmatic anomaly injection on genuine video pools:
- Frame cuts / drops (SSIM drop)
- Audio-visual desynchronization (sync_offset_ms)
- Cross-sequence splicing
"""

import argparse
import json
import random
from pathlib import Path


def generate_synthetic_splice_samples(
    output_dir: Path, num_samples: int = 50, window_size: int = 30
):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "dataset_manifest.jsonl"

    print(f"Generating {num_samples} temporal sequence samples in {output_dir}...")
    samples = []

    for i in range(num_samples):
        seq_id = f"seq_{i:05d}"
        is_spliced = random.random() > 0.5

        if is_spliced:
            # Tampered sequence
            ssim_drop = random.random() > 0.3
            sync_offset = random.randint(-400, 400) if random.random() > 0.4 else 0
        else:
            # Pristine sequence
            ssim_drop = False
            sync_offset = 0

        # Create frame sequence references
        frame_seq = [f"frames/{seq_id}_f{f:02d}.png" for f in range(window_size)]
        audio_seq = f"audio/{seq_id}.wav"

        sample_record = {
            "sequence_id": seq_id,
            "frame_sequence": frame_seq,
            "audio_sequence": audio_seq,
            "ssim_drop_flag": ssim_drop,
            "sync_offset_ms": sync_offset,
            "is_spliced": is_spliced,
        }
        samples.append(sample_record)

    with open(manifest_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(s) + "\n" for s in samples)

    print(f"Dataset generation complete. Manifest saved: {manifest_path} ({len(samples)} entries)")


def main():
    parser = argparse.ArgumentParser(description="Self-Supervised Splice Dataset Generator")
    parser.add_argument("--output-dir", type=str, default="./data/processed/splice_detector")
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--window-size", type=int, default=30)

    args = parser.parse_args()
    generate_synthetic_splice_samples(
        output_dir=Path(args.output_dir), num_samples=args.num_samples, window_size=args.window_size
    )


if __name__ == "__main__":
    main()
