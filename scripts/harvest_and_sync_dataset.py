import argparse
import csv
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import yt_dlp

from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.ingestion.broker import IngestionBroker
from credo.ingestion.content_lake import ContentLake
from credo.preprocessing.pipeline import PreprocessingPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dataset_harvester")

GDRIVE_ROOT_FOLDER_ID = "1vamLxKkwrbazEvGOrvyf09qZCUjohMFy"
GDRIVE_MANIFESTS_FOLDER_ID = "1cHME3Vrvl77X0r1Yp-wsRD5kCcEhBweg"
GDRIVE_PROCESSED_FOLDER_ID = "1i9WsB_D1Oskqoo-sI0ghhZihkae9iRsv"
GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"

SEARCH_QUERIES = {
    "Authentic": [
        "TED talk official speech 1080p",
        "press briefing White House official",
        "BBC interview 1080p HD",
        "DW news documentary speech",
        "Stanford lecture presentation HD",
        "United Nations assembly speech HD",
        "NASA press conference HD",
        "podcast interview genuine full HD",
        "nature documentary narrator speech 1080p",
        "academic symposium keynote speech 1080p",
    ],
    "FaceSwap": [
        "FaceFusion deepfake demo 1080p",
        "SimSwap face swap demo video",
        "DeepFaceLab comparison HD",
        "Roop face swap test video",
        "celebrity deepfake face swap demo",
        "InsightFace video swap showcase",
        "AI face replacement demo 1080p",
    ],
    "VoiceClone": [
        "ElevenLabs voice clone demo 1080p",
        "Tortoise TTS voice clone sample",
        "RVC AI voice clone test speech",
        "VALL-E speech synthesis sample",
        "AI voice generator demonstration",
        "synthetic voice clone comparison HD",
    ],
    "FullSyntheticDiffusion": [
        "OpenAI Sora official video 1080p",
        "Runway Gen-3 Alpha showcase HD",
        "Kling AI generation showcase",
        "Luma Dream Machine AI video 1080p",
        "Pika Labs generative video demo",
        "Hailuo AI Minimax video showcase",
    ],
    "ContextMisattribution": [
        "fact check debunked viral video",
        "fake news viral clip debunked",
        "out of context footage fact check",
        "recycled disaster video debunked",
    ],
    "CheapfakeSplice": [
        "video edit jump cuts speech",
        "spliced news clip edit",
        "speed shifted audio video edit",
    ],
}


def harvest_urls_for_query(query: str, max_results: int = 50) -> List[Dict[str, Any]]:
    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "noplaylist": True,
    }
    candidates = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            res = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)
            for entry in res.get("entries", []):
                vid_id = entry.get("id")
                title = entry.get("title", "")
                url = entry.get("url") or f"https://www.youtube.com/watch?v={vid_id}"
                duration = entry.get("duration") or 60
                if vid_id and 5 <= duration <= 300:
                    candidates.append(
                        {"video_id": vid_id, "title": title, "url": url, "duration": duration}
                    )
    except Exception as e:
        logger.warning(f"Error harvesting for query '{query}': {e}")
    return candidates


def generate_master_manifest(
    output_path: Path,
    target_count_per_class: int = 20,
) -> List[Dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_urls = set()
    manifest_rows = []
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                manifest_rows.append(row)
                existing_urls.add(row["url"])

    for category, queries in SEARCH_QUERIES.items():
        class_target = (
            target_count_per_class if category != "Authentic" else target_count_per_class * 2
        )
        count_for_class = sum(1 for r in manifest_rows if r.get("manipulation_class") == category)
        needed = class_target - count_for_class
        if needed <= 0:
            continue
        logger.info(f"Harvesting up to {needed} videos for category: {category}")
        per_query = max(5, needed // len(queries) + 2)
        for q in queries:
            if count_for_class >= class_target:
                break
            found = harvest_urls_for_query(q, max_results=per_query)
            for item in found:
                if item["url"] not in existing_urls and count_for_class < class_target:
                    existing_urls.add(item["url"])
                    count_for_class += 1
                    label = "0" if category == "Authentic" else "1"
                    manifest_rows.append(
                        {
                            "video_id": item["video_id"],
                            "title": item["title"],
                            "url": item["url"],
                            "duration": str(item["duration"]),
                            "manipulation_class": category,
                            "label": label,
                            "status": "pending",
                        }
                    )

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "video_id",
            "title",
            "url",
            "duration",
            "manipulation_class",
            "label",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    logger.info(
        f"Master manifest updated at {output_path} with {len(manifest_rows)} total entries."
    )
    return manifest_rows


def upload_file_to_gdrive(local_path: Path, parent_folder_id: str) -> None:
    if not local_path.exists():
        return
    try:
        cmd = [
            "gdrive",
            "mutate",
            "upload",
            str(local_path.resolve()),
            "--parent",
            parent_folder_id,
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info(f"Uploaded {local_path.name} to Google Drive folder {parent_folder_id}")
    except Exception as e:
        logger.warning(f"Failed uploading {local_path.name} to Google Drive: {e}")


def run_harvest_and_stream(
    manifest_path: Path,
    output_root: Path,
    batch_limit: int = 50,
) -> None:
    manifest_rows = generate_master_manifest(manifest_path, target_count_per_class=batch_limit)
    content_lake_dir = output_root / "content_lake"
    lake = ContentLake(base_dir=str(content_lake_dir))
    broker = IngestionBroker(content_lake=lake)
    preprocessor = PreprocessingPipeline(content_lake=lake)

    claim_verifier = ClaimVerifier()
    visual_detector = VisualDetector()
    audio_detector = AudioDetector()
    splice_detector = SpliceDetector()

    meta_csv_path = output_root / "meta_learner_train_5k.csv"
    meta_csv_exists = meta_csv_path.exists()

    processed_count = 0
    for idx, row in enumerate(manifest_rows):
        if row.get("status") == "completed":
            continue
        url = row["url"]
        category = row["manipulation_class"]
        label = int(row["label"])
        logger.info(f"[{idx + 1}/{len(manifest_rows)}] Ingesting 1080p: {url} ({category})")
        try:
            ingestion = broker.ingest(url)
            features = preprocessor.process(ingestion)
            claim_res = claim_verifier.analyze(ingestion, features)
            visual_res = visual_detector.analyze(ingestion, features)
            audio_res = audio_detector.analyze(ingestion, features)
            splice_res = splice_detector.analyze(ingestion, features)

            record = {
                "claim_confidence": round(float(claim_res.claim_confidence), 4),
                "visual_fake_score": round(float(visual_res.visual_fake_score), 4),
                "audio_fake_score": round(float(audio_res.audio_fake_score), 4),
                "sync_error_rate": round(float(splice_res.sync_error_rate), 4),
                "sync_offset_abs_ms": abs(int(splice_res.sync_offset_ms)),
                "compression_rate": round(float(visual_res.compression_rate), 4),
                "manipulation_class": category,
                "final_target_label": label,
            }

            with open(meta_csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(record.keys()))
                if (
                    not meta_csv_exists
                    and processed_count == 0
                    and os.path.getsize(meta_csv_path) == 0
                ):
                    writer.writeheader()
                writer.writerow(record)

            row["status"] = "completed"
            processed_count += 1
            logger.info(f"Features extracted successfully for video {ingestion.video_id}")

            video_dir = lake.get_video_dir(ingestion.video_id)
            for raw_f in video_dir.glob("raw_video.*"):
                try:
                    raw_f.unlink()
                    logger.debug(f"Purged local raw video file: {raw_f.name}")
                except Exception:
                    pass

        except Exception as err:
            logger.warning(f"Failed processing {url}: {err}")
            row["status"] = f"error: {str(err)[:50]}"

        if processed_count > 0 and processed_count % 10 == 0:
            with open(manifest_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
                writer.writeheader()
                writer.writerows(manifest_rows)
            upload_file_to_gdrive(manifest_path, GDRIVE_MANIFESTS_FOLDER_ID)
            upload_file_to_gdrive(meta_csv_path, GDRIVE_PROCESSED_FOLDER_ID)

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    upload_file_to_gdrive(manifest_path, GDRIVE_MANIFESTS_FOLDER_ID)
    upload_file_to_gdrive(meta_csv_path, GDRIVE_PROCESSED_FOLDER_ID)
    logger.info(f"Batch completed! Total processed in this run: {processed_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Harvest 1080p videos and stream dataset to Google Drive."
    )
    parser.add_argument("--output-dir", type=str, default="data/dataset_5k")
    parser.add_argument(
        "--limit", type=int, default=25, help="Number of videos per category to harvest/process"
    )
    args = parser.parse_args()
    out = Path(args.output_dir)
    manifest = out / "master_manifest.csv"
    run_harvest_and_stream(manifest_path=manifest, output_root=out, batch_limit=args.limit)
