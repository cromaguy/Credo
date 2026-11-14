"""Comprehensive verification test runner for three YouTube videos with crosschecking.

Tests:
1. https://youtu.be/C5umJxg32Fs (Tech Review / Hinglish / 1080p 2:1 aspect / 13 min)
2. https://youtu.be/XcFRsXpRUcM (&TEAM x BEYBLADE X Anime MV / Japanese / 1080p 16:9 / 3 min)
3. https://youtu.be/LJtUy6-Aaio (Miraculous Ladybug Theme Song Disney UK / Kids / SABR-only 360p fallback / 2.6 min)
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from credo.banner import print_banner
from credo.orchestrator import CredoPipeline
from credo.schemas import TrustScoreCard

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("test_runner")


def run_single(url: str, output_dir: str = "./reports") -> dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"RUNNING VERIFICATION FOR: {url}")
    print("=" * 80)
    t0 = time.time()
    pipeline = CredoPipeline(reports_dir=output_dir)
    
    card: TrustScoreCard = pipeline.analyze(url)
    elapsed = time.time() - t0

    # Load metadata from content lake
    meta = pipeline.lake.load_metadata(card.video_id) or {}
    lake_dir = pipeline.lake.get_video_dir(card.video_id)
    raw_files = list(lake_dir.glob("raw_video.*"))
    video_file = raw_files[0] if raw_files else None

    result = {
        "url": url,
        "video_id": card.video_id,
        "elapsed_seconds": round(elapsed, 2),
        "title": meta.get("title", card.video_id),
        "duration_seconds": meta.get("duration", 0.0),
        "resolution": meta.get("resolution"),
        "fps": meta.get("fps"),
        "bitrate_kbps": meta.get("bitrate_kbps"),
        "file_size_mb": round(video_file.stat().st_size / (1024 * 1024), 2) if video_file else None,
        "credibility_score": round(card.credibility_score, 4),
        "verdict": card.verdict.value,
        "confidence_level": round(card.confidence_level, 4),
        "detector_breakdown": card.detector_breakdown,
        "shap_attributions": card.shap_attributions,
        "evidence_count": len(card.evidence_trail),
    }

    print("\n--- RESULTS SUMMARY ---")
    print(f"Video ID:          {card.video_id}")
    print(f"Title:             {result['title']}")
    print(f"Probed Resolution: {result['resolution']} ({result['file_size_mb']} MB, {result['fps']} fps)")
    print(f"Duration:          {result['duration_seconds']:.1f}s (processed in {elapsed:.1f}s)")
    print(f"Verdict:           {card.verdict.value}")
    print(f"Credibility Score: {card.credibility_score:.3f}")
    print(f"Confidence Level:  {card.confidence_level * 100:.1f}%")
    print(f"Detector Signals:  {json.dumps(card.detector_breakdown, indent=2)}")
    print(f"Top SHAP Features: {sorted(card.shap_attributions.items(), key=lambda x: abs(x[1]), reverse=True)[:5]}")
    return result


if __name__ == "__main__":
    url_target = sys.argv[1] if len(sys.argv) > 1 else "https://youtu.be/C5umJxg32Fs"
    run_single(url_target)
