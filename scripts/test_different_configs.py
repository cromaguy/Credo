"""Comprehensive benchmark testing across multiple configurations and pipeline permutations."""

import json
import logging
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from credo.config import TranscriptionRuntimeConfig, settings
from credo.detectors.audio_detector import AudioDetector
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.llm_client import OfflineClient, get_llm_client
from credo.detectors.splice_detector import SpliceDetector
from credo.detectors.visual_detector import VisualDetector
from credo.fusion.meta_learner import MetaLearner
from credo.fusion.explainer import SHAPExplainer
from credo.fusion.rule_combiner import WeightedRuleCombiner
from credo.ingestion.content_lake import ContentLake
from credo.schemas import DetectorResults, VisualDetectorResult, AudioDetectorResult, SpliceDetectorResult, ClaimVerifierResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("benchmark")


def benchmark_asr_configs(lake_dir: str = "./data/content_lake"):
    lake = ContentLake(base_dir=lake_dir)
    test_cases = [
        ("vid_e71d8274091d", "Video 1 (779s, Hinglish)"),
        ("vid_cba3ee1e8376", "Video 3 (156s, English)"),
    ]
    
    results = []
    from credo.preprocessing.transcriber import extract_transcript

    import dataclasses
    from credo.config import snapshot_transcription_config
    base_cfg = snapshot_transcription_config()

    for vid_id, label in test_cases:
        vdir = lake.get_video_dir(vid_id)
        wav_path = vdir / "audio" / "speech_conditioned_16k.wav"
        if not wav_path.exists():
            continue
        meta = lake.load_metadata(vid_id) or {}
        duration_s = float(meta.get("duration", 60.0))

        # Config A: Subtitles / VTT (Fastest, zero-compute)
        cfg_sub = dataclasses.replace(base_cfg, provider="subtitles")
        t0 = time.time()
        try:
            segs_sub, text_sub, src_sub = extract_transcript(str(wav_path), vdir, duration_s=duration_s, config=cfg_sub)
            results.append({
                "video": label,
                "config": "subtitles (VTT)",
                "time_s": round(time.time() - t0, 3),
                "source": src_sub,
                "segment_count": len(segs_sub),
                "word_count": len(text_sub.split()),
            })
        except Exception as e:
            results.append({
                "video": label,
                "config": "subtitles (VTT)",
                "time_s": round(time.time() - t0, 3),
                "status": f"No VTT subtitles: {type(e).__name__}",
            })

        # Config B: faster-whisper (capped 120s, model=base)
        cfg_base_cap = dataclasses.replace(base_cfg, provider="faster-whisper", model="base", duration_mode="capped", max_duration_seconds=120)
        t0 = time.time()
        segs_b, text_b, src_b = extract_transcript(str(wav_path), vdir, duration_s=duration_s, config=cfg_base_cap)
        results.append({
            "video": label,
            "config": "faster-whisper (base, capped 120s)",
            "time_s": round(time.time() - t0, 3),
            "source": src_b,
            "segment_count": len(segs_b),
            "word_count": len(text_b.split()),
        })

        # Config C: faster-whisper (smart_sample, model=small)
        cfg_small_smart = dataclasses.replace(base_cfg, provider="faster-whisper", model="small", duration_mode="smart_sample", max_duration_seconds=120)
        t0 = time.time()
        segs_s, text_s, src_s = extract_transcript(str(wav_path), vdir, duration_s=duration_s, config=cfg_small_smart)
        results.append({
            "video": label,
            "config": "faster-whisper (small, smart_sample)",
            "time_s": round(time.time() - t0, 3),
            "source": src_s,
            "segment_count": len(segs_s),
            "word_count": len(text_s.split()),
        })

    print("\n=== ASR BENCHMARK RESULTS ===")
    print(json.dumps(results, indent=2))
    return results


def benchmark_fusion_models(lake_dir: str = "./data/content_lake"):
    lake = ContentLake(base_dir=lake_dir)
    ml = MetaLearner()
    combiner = WeightedRuleCombiner()
    
    results = []
    # Test feature vectors: [claim_confidence, visual_fake_score, audio_fake_score, sync_error_rate, sync_offset_abs_ms, compression_rate]
    feature_cases = [
        ("Video 1 (Tech Review)", [0.85, 0.359, 0.336, 0.05, 0.0, 0.07]),
        ("Video 2 (Anime MV)", [0.95, 0.111, 0.487, 0.05, 0.0, 0.07]),
        ("Video 3 (Disney Animation)", [1.0, 0.099, 0.585, 0.05, 0.0, 0.07]),
        ("Synthetic Deepfake Scenario", [0.10, 0.88, 0.92, 0.65, 120.0, 0.30]),
    ]

    for name, fvec in feature_cases:
        # XGBoost prediction
        dmatrix = xgb.DMatrix(np.array([fvec]), feature_names=list(ml.FEATURE_NAMES))
        xgb_fake_prob = float(ml.model.predict(dmatrix)[0])
        xgb_cred = 1.0 - xgb_fake_prob

        # Mock detector results for rule combiner
        det_results = DetectorResults(
            claim=ClaimVerifierResult(claim_confidence=fvec[0], veracity_label="Supported" if fvec[0] >= 0.5 else "Refuted"),
            visual=VisualDetectorResult(visual_fake_score=fvec[1], compression_rate=fvec[5], forgery_type="Real"),
            audio=AudioDetectorResult(audio_fake_score=fvec[2]),
            splice=SpliceDetectorResult(sync_error_rate=fvec[3], sync_offset_ms=int(fvec[4])),
        )
        rule_score, rule_verdict, rule_conf = combiner.combine(det_results)

        results.append({
            "case": name,
            "xgboost_raw_credibility": round(xgb_cred, 3),
            "xgboost_fake_prob": round(xgb_fake_prob, 3),
            "rule_combiner_score": round(rule_score, 3),
            "rule_verdict": rule_verdict.value,
            "rule_conf": round(rule_conf, 3),
        })

    print("\n=== FUSION ENGINE COMPARISON RESULTS ===")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    benchmark_asr_configs()
    benchmark_fusion_models()
