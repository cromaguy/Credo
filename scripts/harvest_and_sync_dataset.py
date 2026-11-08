import argparse
import concurrent.futures
import csv
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import yt_dlp
from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.ingestion.broker import IngestionBroker
from credo.ingestion.content_lake import ContentLake
from credo.preprocessing.pipeline import PreprocessingPipeline

os.environ["CREDO_LLM_PROVIDER"] = "offline"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dataset_harvester")

GDRIVE_ROOT_FOLDER_ID = "1vamLxKkwrbazEvGOrvyf09qZCUjohMFy"
GDRIVE_MANIFESTS_FOLDER_ID = "1cHME3Vrvl77X0r1Yp-wsRD5kCcEhBweg"
GDRIVE_PROCESSED_FOLDER_ID = "1i9WsB_D1Oskqoo-sI0ghhZihkae9iRsv"
GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"

SEARCH_QUERIES = {
    "Authentic": [
        "TED talk official speech 1080p",
        "TEDx talk technology keynote 1080p",
        "TEDx presentation leadership 1080p",
        "TED talk science global issues HD",
        "TED talk psychology communication HD",
        "TED talk artificial intelligence ethics HD",
        "White House press briefing official HD",
        "Pentagon press conference HD",
        "NASA official briefing 1080p",
        "United Nations General Assembly speech HD",
        "UK Prime Minister press conference HD",
        "European Parliament debate HD",
        "BBC HARDtalk in-depth interview HD",
        "DW News Conflict Zone interview HD",
        "Lex Fridman Podcast scientist interview HD",
        "Joe Rogan science interview discussion HD",
        "PBS NewsHour headline interview 1080p",
        "60 Minutes full interview HD",
        "Charlie Rose interview documentary HD",
        "Financial Times interview business leader HD",
        "Bloomberg Markets executive interview HD",
        "Stanford University lecture lecture hall 1080p",
        "MIT OpenCourseWare computer science lecture HD",
        "Harvard University lecture humanities HD",
        "Oxford Union debate speech 1080p",
        "Yale University lecture physics 1080p",
        "UC Berkeley lecture biology HD",
        "National Geographic nature wildlife documentary 1080p",
        "BBC Earth David Attenborough commentary 1080p",
        "Smithsonian Channel history documentary 1080p",
        "Reuters news world report broadcast HD",
        "Associated Press global news conference HD",
        "Al Jazeera English studio interview 1080p",
        "Euronews interview European affairs 1080p",
        "France24 English world news interview HD",
        "World Economic Forum Davos keynote speech 1080p",
        "Nobel Prize lecture official speech 1080p",
        "Turing Award lecture computer science HD",
        "Fields Medal lecture mathematics HD",
        "diplomatic press conference bilateral summit 1080p",
        "central bank governor monetary policy speech HD",
        "university commencement speech HD",
    ],
    "FaceSwap": [
        "FaceFusion deepfake demo 1080p",
        "SimSwap face swap demo video HD",
        "DeepFaceLab high resolution comparison HD",
        "Roop face swap test video 1080p",
        "celebrity deepfake face swap demo 1080p",
        "InsightFace video swap showcase 1080p",
        "AI face replacement demo 1080p",
        "DeepFaceLab movie face swap test HD",
        "FaceSwap realistic actor demo 1080p",
        "ReActor face swap benchmark video HD",
        "FaceFusion comparison original vs swapped",
        "real-time face swap live stream test HD",
        "deepfake Obama face swap demonstration",
        "deepfake Tom Cruise viral demo breakdown",
        "deepfake Elon Musk face swap clip",
        "deepfake Keanu Reeves face swap comparison",
        "AI digital double face reenactment 1080p",
        "Wav2Lip face swap sync test HD",
        "neural face swap high resolution test 1080p",
        "synthetic identity face swap experimental video HD",
    ],
    "VoiceClone": [
        "ElevenLabs voice clone demo 1080p",
        "Tortoise TTS voice clone sample HD",
        "RVC AI voice clone test speech 1080p",
        "VALL-E speech synthesis sample Microsoft HD",
        "AI voice generator demonstration 1080p",
        "synthetic voice clone comparison HD",
        "Bark TTS voice cloning demonstration",
        "PlayHT AI voice clone test HD",
        "Coqui TTS voice cloning model sample",
        "Resemble AI synthetic voice benchmark HD",
        "Descript Overdub voice clone demo",
        "ElevenLabs professional voice clone sample",
        "RVC v2 voice conversion test speech 1080p",
        "AI president voice clone speech test",
        "celebrity AI voice clone demonstration HD",
        "neural vocoder HiFi-GAN synthesis speech sample",
        "WaveGlow speech synthesis test audio video",
        "synthetic voice clone podcast experiment",
    ],
    "FullSyntheticDiffusion": [
        "OpenAI Sora official video 1080p",
        "Runway Gen-3 Alpha showcase HD",
        "Kling AI generation showcase 1080p",
        "Luma Dream Machine AI video 1080p",
        "Pika Labs generative video demo HD",
        "Hailuo AI Minimax video showcase 1080p",
        "Stable Video Diffusion official generation HD",
        "Haiper AI video generation 1080p",
        "AnimateDiff AI animation showcase HD",
        "Midjourney video animation demo 1080p",
        "CogVideoX generative video benchmark HD",
        "Open-Sora open source video generation 1080p",
        "text-to-video AI generation comparison 1080p",
        "photorealistic AI generated video demonstration",
        "Runway Gen-2 vs Gen-3 video comparison",
        "Kling 1.5 HD AI video demo",
        "Luma Ray 2 AI generated scene 1080p",
        "full synthetic AI human video generation HD",
    ],
    "ContextMisattribution": [
        "fact check debunked viral video 1080p",
        "fake news viral clip debunked HD",
        "out of context footage fact check 1080p",
        "recycled disaster video debunked BBC",
        "fact check military footage misleading caption",
        "viral protest video false claim debunked",
        "mislabeled historical video fact check",
        "fact check misleading social media clip HD",
        "Snopes fact check video investigation",
        "PolitiFact video verification report",
        "Reuters Fact Check video claim analysis",
        "AFP Fact Check viral video breakdown 1080p",
        "BOOM Live fact check video debunk",
        "Factly video fact check report HD",
        "misattributed disaster footage viral debunk",
    ],
    "CheapfakeSplice": [
        "video edit jump cuts speech 1080p",
        "spliced news clip edit demonstration",
        "speed shifted audio video edit test",
        "video editing jump cut tutorial vlog 1080p",
        "manipulated speech edit comparison BBC",
        "misleading video cut breakdown Trump speech",
        "spliced political speech edit analysis",
        "temporal splice cut detection benchmark video",
        "dropped frames jump cut edit test 1080p",
        "audio video desync editing demonstration",
        "video splice seamless cut editing technique",
        "deceptive edit speech out of order clip",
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
                if (
                    vid_id
                    and 5 <= duration <= 300
                    and not entry.get("is_live")
                    and "live" not in title.lower()
                ):
                    candidates.append(
                        {"video_id": vid_id, "title": title, "url": url, "duration": duration}
                    )
    except Exception as e:
        logger.warning(f"Error harvesting query '{query}': {e}")
    return candidates


def generate_master_manifest(
    output_path: Path,
    target_count: int = 5000,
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

    class_targets = {
        "Authentic": int(target_count * 0.50),
        "FaceSwap": int(target_count * 0.10),
        "VoiceClone": int(target_count * 0.10),
        "FullSyntheticDiffusion": int(target_count * 0.10),
        "ContextMisattribution": int(target_count * 0.10),
        "CheapfakeSplice": int(target_count * 0.10),
    }

    for category, class_target in class_targets.items():
        queries = SEARCH_QUERIES.get(category, [])
        count_for_class = sum(1 for r in manifest_rows if r.get("manipulation_class") == category)
        needed = class_target - count_for_class
        if needed <= 0:
            continue
        logger.info(
            f"Harvesting up to {needed} videos for category: {category} (current: {count_for_class}/{class_target})"
        )
        per_query = max(10, needed // len(queries) + 5)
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
        res = subprocess.run(
            ["gdrive", "readonly", "ls", parent_folder_id],
            shell=True,
            capture_output=True,
            text=True,
        )
        file_id = None
        for line in res.stdout.strip().splitlines()[2:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == local_path.name:
                file_id = parts[0]
                break

        if file_id:
            cmd = ["gdrive", "mutate", "update", file_id, str(local_path.resolve())]
            subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
            logger.info(f"Updated {local_path.name} in Google Drive (ID: {file_id})")
        else:
            cmd = [
                "gdrive",
                "mutate",
                "upload",
                str(local_path.resolve()),
                "--parent",
                parent_folder_id,
            ]
            subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
            logger.info(f"Uploaded {local_path.name} to Google Drive folder {parent_folder_id}")
    except Exception as e:
        logger.warning(f"Failed syncing {local_path.name} to Google Drive: {e}")


def run_harvest_and_stream(
    manifest_path: Path,
    output_root: Path,
    total_target: int = 5000,
    batch_size: int = 50,
) -> None:
    if manifest_path.exists():
        manifest_rows = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                manifest_rows.append(row)
        logger.info(f"Loaded {len(manifest_rows)} entries from existing manifest: {manifest_path}")
    else:
        manifest_rows = generate_master_manifest(manifest_path, target_count=total_target)
        upload_file_to_gdrive(manifest_path, GDRIVE_MANIFESTS_FOLDER_ID)

    content_lake_dir = output_root / "content_lake"
    lake = ContentLake(base_dir=str(content_lake_dir))
    broker = IngestionBroker(content_lake=lake)
    preprocessor = PreprocessingPipeline(content_lake=lake)

    from credo.detectors.llm_client import OfflineClient
    offline_llm = OfflineClient()

    claim_verifier = ClaimVerifier()
    visual_detector = VisualDetector()
    audio_detector = AudioDetector()
    splice_detector = SpliceDetector()

    meta_csv_path = output_root / "meta_learner_train_5k.csv"

    def _extract_one(u: str, cat: str, lab: int) -> dict:
        ingestion = broker.ingest(u)
        features = preprocessor.process(ingestion)
        claim_res = claim_verifier.analyze(ingestion, features, llm_client=offline_llm)
        visual_res = visual_detector.analyze(ingestion, features)
        audio_res = audio_detector.analyze(ingestion, features)
        splice_res = splice_detector.analyze(ingestion, features)

        rec = {
            "claim_confidence": round(float(claim_res.claim_confidence), 4),
            "visual_fake_score": round(float(visual_res.visual_fake_score), 4),
            "audio_fake_score": round(float(audio_res.audio_fake_score), 4),
            "sync_error_rate": round(float(splice_res.sync_error_rate), 4),
            "sync_offset_abs_ms": abs(int(splice_res.sync_offset_ms)),
            "compression_rate": round(float(visual_res.compression_rate), 4),
            "manipulation_class": cat,
            "final_target_label": lab,
        }

        video_dir = lake.get_video_dir(ingestion.video_id)
        # Purge entire video directory immediately after feature extraction to strictly preserve disk space
        try:
            shutil.rmtree(video_dir, ignore_errors=True)
        except Exception:
            pass
        return rec

    processed_count = 0
    for idx, row in enumerate(manifest_rows):
        if row.get("status") == "completed":
            continue
        url = row["url"]
        category = row["manipulation_class"]
        label = int(row["label"])
        logger.info(f"[{idx + 1}/{len(manifest_rows)}] Processing 1080p: {url} ({category})")

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(_extract_one, url, category, label)
        try:
            record = future.result(timeout=300)
            file_empty = not meta_csv_path.exists() or os.path.getsize(meta_csv_path) == 0
            with open(meta_csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(record.keys()))
                if file_empty:
                    writer.writeheader()
                writer.writerow(record)

            row["status"] = "completed"
            processed_count += 1
            logger.info(f"Features extracted successfully for video {url}")
        except concurrent.futures.TimeoutError:
            future.cancel()
            logger.warning(f"Processing timed out after 300s for {url}, skipping.")
            row["status"] = "error: timeout_300s"
        except Exception as err:
            logger.warning(f"Failed processing {url}: {err}")
            row["status"] = f"error: {str(err)[:50]}"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if processed_count > 0 and processed_count % 5 == 0:
            with open(manifest_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
                writer.writeheader()
                writer.writerows(manifest_rows)
            upload_file_to_gdrive(manifest_path, GDRIVE_MANIFESTS_FOLDER_ID)
            upload_file_to_gdrive(meta_csv_path, GDRIVE_PROCESSED_FOLDER_ID)

        if batch_size > 0 and processed_count >= batch_size:
            logger.info(
                f"Reached batch limit of {batch_size} processed items. Stopping current run."
            )
            break

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    upload_file_to_gdrive(manifest_path, GDRIVE_MANIFESTS_FOLDER_ID)
    upload_file_to_gdrive(meta_csv_path, GDRIVE_PROCESSED_FOLDER_ID)
    logger.info(f"Run completed! Total processed in this batch: {processed_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Harvest 1080p videos and stream dataset to Google Drive."
    )
    parser.add_argument("--output-dir", type=str, default="data/dataset_5k")
    parser.add_argument(
        "--target", type=int, default=5000, help="Total target dataset size (e.g. 5000)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=50, help="Number of videos to process in this run"
    )
    parser.add_argument(
        "--manifest-only", action="store_true", help="Only harvest URLs and build master manifest"
    )
    args = parser.parse_args()
    out = Path(args.output_dir)
    manifest = out / "master_manifest.csv"
    if args.manifest_only:
        generate_master_manifest(manifest, target_count=args.target)
        upload_file_to_gdrive(manifest, GDRIVE_MANIFESTS_FOLDER_ID)
    else:
        run_harvest_and_stream(
            manifest_path=manifest,
            output_root=out,
            total_target=args.target,
            batch_size=args.batch_size,
        )
