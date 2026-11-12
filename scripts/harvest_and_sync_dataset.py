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
        "NASA Artemis press briefing 1080p",
        "ESA astronaut space station interview 1080p",
        "United Nations General Assembly speech HD",
        "United Nations Security Council briefing 1080p",
        "World Health Organization briefing 1080p",
        "UK Prime Minister press conference HD",
        "UK Parliament Prime Minister questions official 1080p",
        "European Parliament plenary debate HD",
        "BBC HARDtalk in-depth interview HD",
        "DW News Conflict Zone interview HD",
        "Lex Fridman Podcast scientist interview HD",
        "Joe Rogan science interview discussion HD",
        "PBS NewsHour headline interview 1080p",
        "PBS NewsHour full broadcast 1080p",
        "60 Minutes full interview HD",
        "Charlie Rose interview documentary HD",
        "Financial Times interview business leader HD",
        "Bloomberg Markets executive interview HD",
        "Stanford University lecture lecture hall 1080p",
        "MIT OpenCourseWare computer science lecture HD",
        "Harvard University lecture humanities HD",
        "Oxford Union debate speech 1080p",
        "Cambridge Union Society address 1080p",
        "Yale University lecture physics 1080p",
        "UC Berkeley lecture biology HD",
        "Caltech physics colloquium presentation 1080p",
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
        "Nobel Prize in Physics lecture official 1080p",
        "Nobel Prize in Medicine lecture official 1080p",
        "Turing Award lecture computer science HD",
        "Fields Medal lecture mathematics HD",
        "diplomatic press conference bilateral summit 1080p",
        "central bank governor monetary policy speech HD",
        "university commencement speech HD",
        "Google IO keynote official presentation 1080p",
        "Apple Event keynote official announcement 1080p",
        "Microsoft Build keynote speech 1080p",
        "NVIDIA GTC keynote presentation 1080p",
        "C-SPAN committee hearing official broadcast 1080p",
        "World Bank conference presentation 1080p",
        "IMF press briefing economic outlook 1080p",
        "Royal Society scientific lecture 1080p",
        "Gresham College public lecture 1080p",
        "TED talk inspiration HD",
        "TEDx presentation innovation 1080p",
        "university graduation speech 1080p",
        "scientific documentary narrator HD",
        "historical speech archive official HD",
        "nature documentary BBC 1080p",
        "news interview studio broadcast HD",
        "diplomatic conference keynote 1080p",
        "tech conference keynote 1080p",
        "medical conference keynote speech HD",
        "economics lecture university 1080p",
        "mathematics lecture blackboard 1080p",
        "astronomy lecture planetarium 1080p",
        "literature lecture university 1080p",
        "philosophy discussion podcast HD",
        "biology lecture genetics 1080p",
        "chemistry lecture laboratory 1080p",
        "engineering lecture robotics 1080p",
        "computer science lecture algorithms 1080p",
        "TED talk psychology behavior HD",
        "TED talk neuroscience brain 1080p",
        "TED talk climate change energy HD",
        "TED talk economics inequality 1080p",
        "TED talk education future 1080p",
        "TED talk design architecture 1080p",
        "TED talk business management 1080p",
        "TED talk health medicine 1080p",
        "TED talk global politics 1080p",
        "TED talk personal development 1080p",
        "TED talk communication skills 1080p",
        "TED talk creativity art 1080p",
        "TED talk history archaeology 1080p",
        "TED talk space exploration 1080p",
        "TED talk oceanography marine 1080p",
        "TED talk robotics artificial intelligence 1080p",
        "Smithsonian science channel documentary 1080p",
        "C-SPAN book TV author interview 1080p",
        "Chatham House foreign policy discussion 1080p",
        "Brookings Institution policy forum 1080p",
        "Council on Foreign Relations meeting 1080p",
        "Carnegie Endowment global issues discussion 1080p",
        "Atlantic Council public address 1080p",
        "Center for Strategic and International Studies keynote 1080p",
        "Kennedy Center honors interview 1080p",
        "Library of Congress national book festival 1080p",
        "American Physical Society meeting 1080p",
        "American Chemical Society keynote lecture 1080p",
        "IEEE conference keynote address 1080p",
        "ACM Turing Award banquet speech 1080p",
        "Davos open forum panel discussion 1080p",
        "Milken Institute global conference panel 1080p",
        "PBS Terra science documentary 1080p",
        "Veritasium science physics demonstration 1080p",
        "SmarterEveryDay science engineering 1080p",
        "Numberphile mathematics professor interview 1080p",
        "Computerphile computer science lecture 1080p",
        "Sixty Symbols physics discussion 1080p",
        "Periodic Videos chemistry professor 1080p",
        "StandupMaths comedy math lecture 1080p",
        "3Blue1Brown mathematics visualization 1080p",
        "PBS Space Time astrophysics lecture 1080p",
        "CrashCourse world history educational 1080p",
        "CrashCourse computer science lecture 1080p",
        "CrashCourse biology lecture 1080p",
        "CrashCourse philosophy lecture 1080p",
        "CrashCourse economics lecture 1080p",
        "MIT Technology Review keynote presentation 1080p",
        "Wired keynote speaker presentation 1080p",
        "TechCrunch Disrupt founder interview 1080p",
        "The Economist world affairs briefing 1080p",
        "The Wall Street Journal business report 1080p",
        "Foreign Affairs policy discussion 1080p",
        "Oxford University mathematics lecture 1080p",
        "Cambridge University history lecture 1080p",
        "Imperial College London engineering lecture 1080p",
        "London School of Economics public lecture 1080p",
        "Royal Institution science lecture official 1080p",
        "Perimeter Institute theoretical physics lecture 1080p",
        "Santa Fe Institute complexity science lecture 1080p",
        "BBC Storyville documentary interview 1080p",
        "PBS Frontline investigative documentary 1080p",
        "ITV News in-depth special report 1080p",
        "Channel 4 News in-depth studio discussion 1080p",
        "Australian Broadcasting Corporation ABC 7.30 interview 1080p",
        "CBC News The National in-depth interview 1080p",
        "United Nations climate conference plenary address 1080p",
        "UNESCO global education forum keynote 1080p",
        "European Space Agency official briefing 1080p",
        "NASA Jet Propulsion Laboratory Mars mission briefing 1080p",
        "C-SPAN American History TV lecture 1080p",
        "Smithsonian Folklife festival talk 1080p",
        "Library of Congress poetry and literature reading 1080p",
        "National Science Foundation research lecture 1080p",
        "National Institutes of Health scientific director lecture 1080p",
        "CERN particle physics discovery announcement 1080p",
        "Fermilab physics colloquium lecture 1080p",
        "MIT Lincoln Laboratory technical seminar 1080p",
        "NASA Goddard space flight center lecture 1080p",
        "European Southern Observatory astronomy announcement 1080p",
        "National Gallery London art history lecture 1080p",
        "British Museum curator gallery talk 1080p",
        "Louvre Museum art history conference 1080p",
        "Metropolitan Museum of Art curator talk 1080p",
        "Smithsonian National Air and Space Museum lecture 1080p",
        "Library of Congress music concert talk 1080p",
        "Royal Geographical Society exploration lecture 1080p",
        "Geological Society of London scientific lecture 1080p",
        "Linnean Society biology lecture 1080p",
        "Royal Astronomical Society keynote presentation 1080p",
        "Royal Society of Edinburgh scientific address 1080p",
        "Institute of Physics UK public lecture 1080p",
        "Royal Society of Chemistry public lecture 1080p",
        "Institution of Civil Engineers prestige lecture 1080p",
        "Institution of Mechanical Engineers keynote address 1080p",
        "Royal Aeronautical Society lecture 1080p",
        "British Academy humanities lecture 1080p",
        "Royal Irish Academy discourse lecture 1080p",
        "Australian Academy of Science public symposium 1080p",
        "Royal Society of Canada keynote address 1080p",
        "Japan Prize commemorative lecture 1080p",
        "Kyoto Prize commemorative lecture 1080p",
        "Crafoord Prize scientific lecture 1080p",
        "Wolf Prize scientific presentation 1080p",
        "Breakthrough Prize symposium presentation 1080p",
        "DW Documentary official full documentary 1080p",
        "BBC Newsnight in-depth political debate 1080p",
        "Oxford Union Society full debate speech 1080p",
        "Cambridge Union speech address 1080p",
        "MIT computational biology seminar 1080p",
        "Stanford Graduate School of Business lecture 1080p",
        "Harvard Kennedy School forum address 1080p",
        "Columbia University world leaders forum 1080p",
        "Princeton University public policy lecture 1080p",
        "Yale MacMillan Center international affairs 1080p",
        "Chicago Booth economic policy discussion 1080p",
        "Berkeley Haas dean speaker series 1080p",
        "NASA Goddard scientific colloquium 1080p",
        "European Southern Observatory scientific seminar 1080p",
        "CERN theoretical physics seminar 1080p",
        "Fermilab physics presentation official 1080p",
        "Max Planck Institute scientific conference 1080p",
        "Institut Pasteur medical science lecture 1080p",
        "Karolinska Institutet Nobel forum lecture 1080p",
        "ETH Zurich computer science symposium 1080p",
        "EPFL engineering keynote lecture 1080p",
        "Tsinghua University international forum speech 1080p",
        "University of Tokyo public lecture series 1080p",
        "National University of Singapore public lecture 1080p",
        "McGill University science symposium 1080p",
        "University of Toronto neuroscience lecture 1080p",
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
        "FaceFusion deepfake tutorial comparison 1080p",
        "SimSwap high resolution video demo",
        "DeepFaceLab WF 1080p model test",
        "ReActor face swap ComfyUI demo 1080p",
        "DeepFaceLive real-time webcam deepfake demo",
        "face replacement VFX visual effects breakdown 1080p",
        "celebrity face swap viral clip HD",
        "deepfake digital double movie actor test",
        "deepfake Morgan Freeman face swap demo",
        "FaceSwap multi-person scene test 1080p",
        "AI face swap benchmark comparison video",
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
        "XTTS-v2 voice cloning sample video",
        "OpenVoice zero-shot voice clone test",
        "ChatTTS realistic conversational speech demo",
        "F5-TTS voice cloning demonstration 1080p",
        "AI voice clone celebrity podcast demo 1080p",
        "voice clone presidential debate AI speech",
        "ElevenLabs speech clone vs real voice comparison",
        "Fish Speech voice clone demo 1080p",
        "AI singing voice clone demo 1080p",
        "deepfake voice clone phone scam demonstration",
        "synthetic speech benchmark comparison 1080p",
        "voice cloning open source AI tool 1080p",
        "voice conversion software demo HD",
        "speech synthesis neural network experiment 1080p",
        "voice imitation AI software comparison HD",
        "neural voice generator showcase 1080p",
        "TTS deepfake voice sample audio video",
        "voice mimicry AI technology demo 1080p",
        "voice synthesis realistic emotion demo 1080p",
        "AI voice clone Barack Obama speech 1080p",
        "AI voice clone Joe Biden speech 1080p",
        "AI voice clone Donald Trump speech 1080p",
        "AI voice clone Morgan Freeman speech 1080p",
        "AI voice clone David Attenborough nature speech 1080p",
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
        "OpenAI Sora video generation showcase 1080p",
        "Runway Gen-3 Alpha realistic demo 1080p",
        "Pika Labs Pika 1.5 generative video demo",
        "Hunyuan Video open source generation 1080p",
        "Haiper 2.0 AI video generation showcase",
        "AI cinematic movie trailer generated 1080p",
        "Mochi 1 open source video generation 1080p",
        "Wan 2.1 video generation AI showcase",
        "generative AI video benchmark test 1080p",
        "Cosmos AI generative world model demo 1080p",
        "AI video generation landscape nature 1080p",
        "synthetic AI human dancing video generation 1080p",
        "generative diffusion video physics simulation 1080p",
        "text to video AI photorealistic character 1080p",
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
        "viral video out of context fact check 1080p",
        "misattributed video social media debunked",
        "BBC Verify viral clip origin investigation",
        "disaster footage recycled from years ago debunked",
        "military video game footage claimed as real news",
        "CGI simulation passed off as real video debunk",
        "misleading political speech edit context restored",
        "weather simulation debunked as real viral video",
        "fact check recycled protest footage social media",
        "Channel 4 News FactCheck video report 1080p",
        "Lead Stories fact check viral video 1080p",
        "The Quint WebQoof fact check video HD",
        "Alt News fact check viral video report 1080p",
        "Full Fact UK video verification analysis 1080p",
        "Check Your Fact video investigation report HD",
        "fact check video misinformation social media 1080p",
        "video verification debunking fake caption 1080p",
        "misleading clip fact check analysis 1080p",
        "debunked viral social media video report 1080p",
        "fact check altered context video investigation 1080p",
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
        "misleading edit political interview breakdown",
        "speech audio spliced together edit test",
        "speed altered video slowed down speech debunked",
        "jump cut compilation speech continuity error",
        "cheapfake video manipulation breakdown",
        "selective editing interview out of context demonstration",
        "video manipulation slow down slurred speech debunk",
        "faked interview cut reaction out of sync",
        "video montage deceptive chronological edit test 1080p",
        "audio splice glitch artifact edit demonstration",
        "video splicing continuity break benchmark 1080p",
        "jump cut montage edit compilation 1080p",
        "audio desync delay lag test 1080p",
        "choppy video editing speech splice 1080p",
        "stitched video footage continuity error 1080p",
        "manipulated video interview edit breakdown 1080p",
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
        per_query = min(150, max(50, needed // max(1, len(queries)) + 30))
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
    try:
        from credo.banner import print_banner
        print_banner()
    except Exception:
        pass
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
