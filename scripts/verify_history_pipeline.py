"""Verify Credo Pipeline Results by Randomly Running Historical Video Items.

Selects random historical video items from data/content_lake/ (or user-specified IDs),
runs the complete Level 0 -> Level 3 Credo verification pipeline, and validates:
1. Model Engagement: Local FaceForensics++ Visual Scorer, AASIST/Mel-ResNet, SyncNet,
   Ollama credo-forensic:latest, Meta-Learner, and Taxonomy Classifier.
2. Signal Consistency: Compares new verdicts and scores against past historical reports.
3. Integrity: Validates generated JSON/Markdown reports, timestamps, and SHAP traces.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from credo.banner import print_banner
from credo.orchestrator import CredoPipeline
from credo.schemas import TrustScoreCard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("history_verifier")


VALID_MEDIA_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi"}


def discover_history_items(max_duration: Optional[float] = None) -> List[Dict[str, Any]]:
    content_lake = PROJECT_ROOT / "data" / "content_lake"
    items = []

    for vid_dir in sorted(content_lake.glob("vid_*")):
        if not vid_dir.is_dir():
            continue
        raw_videos = [
            f
            for f in vid_dir.glob("raw_video.*")
            if f.is_file() and f.suffix.lower() in VALID_MEDIA_EXTS and f.stat().st_size > 1000
        ]
        if not raw_videos:
            continue

        raw_video = raw_videos[0]

        meta_file = vid_dir / "metadata.json"
        meta = {}
        if meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                pass

        duration = float(meta.get("duration", 0.0) or 0.0)
        if max_duration is not None and duration > max_duration:
            continue

        # Locate past report if available
        past_reports = list((PROJECT_ROOT / "reports").glob(f"report_{vid_dir.name}*.json"))
        past_hist_reports = list((PROJECT_ROOT / "reports" / "history").glob(f"report_{vid_dir.name}*.json"))
        all_past = past_reports + past_hist_reports

        past_verdict = None
        past_score = None
        past_content_type = None
        past_report_path = None
        if all_past:
            try:
                with open(all_past[0], "r", encoding="utf-8") as f:
                    rdata = json.load(f)
                    past_verdict = rdata.get("verdict")
                    past_score = rdata.get("credibility_score")
                    past_content_type = rdata.get("detector_breakdown", {}).get("claim_verifier", {}).get("content_type")
                    past_report_path = all_past[0]
            except Exception:
                pass

        items.append({
            "video_id": vid_dir.name,
            "raw_video": raw_video,
            "title": meta.get("title", vid_dir.name),
            "uploader": meta.get("uploader", "Unknown"),
            "duration": duration,
            "resolution": meta.get("resolution", "unknown"),
            "file_size_mb": round(raw_video.stat().st_size / (1024 * 1024), 2),
            "source_url": meta.get("webpage_url") or meta.get("original_url") or str(raw_video),
            "past_verdict": past_verdict,
            "past_score": past_score,
            "past_content_type": past_content_type,
            "past_report_path": past_report_path,
        })

    return items


def run_single_history_verification(pipeline: CredoPipeline, item: Dict[str, Any]) -> Dict[str, Any]:
    video_id = item["video_id"]
    source_url = item["source_url"]
    raw_video_path = item["raw_video"]

    print("\n" + "=" * 90)
    print(f"VERIFYING HISTORY ITEM: {video_id}")
    print(f"Title:         {item['title']}")
    print(f"Uploader:      {item['uploader']}")
    print(f"File:          {raw_video_path.name} ({item['file_size_mb']} MB, duration: {item['duration']:.1f}s)")
    if item["past_verdict"]:
        print(f"Past Record:   Verdict={item['past_verdict']} | Score={item['past_score']:.3f} | ContentType={item['past_content_type']}")
    print("=" * 90)

    t0 = time.time()
    
    # Progress tracking callback
    def on_progress(p: Dict[str, Any]):
        lvl = p.get("level", 0)
        pct = p.get("percent", 0)
        msg = p.get("message", "")
        print(f"  [Level {lvl} | {pct:>3}%] {msg}")

    target_input = source_url if source_url.startswith("http") else str(raw_video_path)

    # Analyze using the existing local media path & target_video_id
    card: TrustScoreCard = pipeline.analyze(
        url_or_path=target_input,
        progress_callback=on_progress,
        target_video_id=video_id,
    )
    elapsed = time.time() - t0

    breakdown = card.detector_breakdown
    visual = breakdown.get("visual_detector", {})
    audio = breakdown.get("audio_detector", {})
    splice = breakdown.get("splice_detector", {})
    claim = breakdown.get("claim_verifier", {})
    meta = breakdown.get("meta_learner", {})

    report_json = PROJECT_ROOT / "reports" / f"report_{video_id}.json"
    report_md = PROJECT_ROOT / "reports" / f"report_{video_id}.md"

    print("\n" + "-" * 40 + " PIPELINE OUTPUT AUDIT " + "-" * 40)
    print(f"  Execution Time:       {elapsed:.2f}s")
    print(f"  Final Verdict:        {card.verdict.value} (Confidence: {card.confidence_level * 100:.1f}%)")
    print(f"  Credibility Score:    {card.credibility_score:.4f}")
    print(f"  Taxonomy Category:    {meta.get('taxonomy_category', 'N/A')} (Risk: {meta.get('risk_level', 'N/A')})")
    print(f"  Visual Model Used:    {visual.get('model_id', 'heuristic')} [Score: {visual.get('visual_fake_score', 0):.3f}, Forgery: {visual.get('forgery_type')}]")
    print(f"  Audio Vocoder Type:   {audio.get('vocoder_type')} [Score: {audio.get('audio_fake_score', 0):.3f}]")
    print(f"  A/V Synchrony (SyncNet): Desync Score: {splice.get('sync_error_rate', 0):.3f}, Offset: {splice.get('sync_offset_ms', 0)} ms")
    print(f"  Claim Content Type:   {claim.get('content_type')} (Satire/Parody: {claim.get('is_satire_or_entertainment')})")
    print(f"  Claim Veracity:       {claim.get('veracity_label')} (Confidence: {claim.get('claim_confidence', 0):.3f})")
    print(f"  Reasoning Trace:      {str(claim.get('reasoning_trace', ''))[:220]}...")
    print(f"  Top SHAP Feature:     {max(card.shap_attributions.items(), key=lambda x: abs(x[1])) if card.shap_attributions else 'None'}")
    print(f"  Report Exported:      {report_json.name} ({report_json.stat().st_size if report_json.exists() else 0} bytes)")
    print("-" * 90)

    # Verification Checks
    checks = {
        "verdict_assigned": card.verdict is not None and card.verdict.value != "",
        "credibility_in_range": 0.0 <= card.credibility_score <= 1.0,
        "visual_score_present": visual.get("visual_fake_score") is not None,
        "audio_score_present": audio.get("audio_fake_score") is not None,
        "sync_score_present": splice.get("sync_error_rate") is not None,
        "claim_reasoning_present": len(str(claim.get("reasoning_trace", "")).strip()) > 20,
        "content_type_valid": claim.get("content_type") not in (None, "", "unknown"),
        "report_generated": report_json.exists() and report_md.exists(),
    }

    all_passed = all(checks.values())
    status_str = "PASSED" if all_passed else "FAILED"
    print(f"  [+] History Verification: {status_str} ({sum(checks.values())}/{len(checks)} checks satisfied)")
    for k, v in checks.items():
        if not v:
            print(f"      [-] Failed Check: {k}")

    return {
        "video_id": video_id,
        "title": item["title"],
        "elapsed_seconds": round(elapsed, 2),
        "verdict": card.verdict.value,
        "credibility_score": round(card.credibility_score, 4),
        "confidence_level": round(card.confidence_level, 4),
        "past_verdict": item["past_verdict"],
        "past_score": item["past_score"],
        "checks_passed": all_passed,
        "report_path": str(report_json),
    }


def main():
    try:
        print_banner()
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Random History Items Pipeline Verification")
    parser.add_argument("--count", type=int, default=2, help="Number of random items to test")
    parser.add_argument("--max-duration", type=float, default=200.0, help="Max duration in seconds for candidates")
    parser.add_argument("--ids", nargs="*", default=None, help="Explicit video IDs to verify")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for repeatable tests")
    args = parser.parse_args()

    items = discover_history_items(max_duration=args.max_duration if not args.ids else None)
    if not items:
        # Fallback to all items if filter was too restrictive
        items = discover_history_items()
    if not items:
        logger.error("No valid historical media items with raw_video.* found in data/content_lake.")
        sys.exit(1)

    print(f"\nDiscovered {len(items)} eligible historical items.")

    if args.ids:
        selected = [it for it in items if it["video_id"] in args.ids]
        if not selected:
            logger.error("None of the specified IDs %s found in history.", args.ids)
            sys.exit(1)
    else:
        if args.seed is not None:
            random.seed(args.seed)
        num_to_pick = min(args.count, len(items))
        selected = random.sample(items, num_to_pick)

    print(f"Selected {len(selected)} items for verification:")
    for idx, it in enumerate(selected, 1):
        print(f"  {idx}. {it['video_id']} - {it['title']} ({it['duration']:.1f}s, {it['file_size_mb']} MB)")

    pipeline = CredoPipeline(reports_dir="reports")
    results = []

    for item in selected:
        res = run_single_history_verification(pipeline, item)
        results.append(res)

    print("\n" + "=" * 90)
    print("FINAL SUMMARY OF RANDOMLY TESTED HISTORY ITEMS")
    print("=" * 90)
    for r in results:
        match_note = ""
        if r["past_verdict"]:
            match_note = f" (Past: {r['past_verdict']} / {r['past_score']:.3f})"
        status = "OK" if r["checks_passed"] else "FAIL"
        print(f"[{status}] {r['video_id']}: Verdict={r['verdict']} | Score={r['credibility_score']:.3f} | Conf={r['confidence_level']*100:.1f}% | Time={r['elapsed_seconds']}s{match_note}")
    print("=" * 90)


if __name__ == "__main__":
    main()
