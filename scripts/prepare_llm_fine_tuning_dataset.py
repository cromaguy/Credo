"""Build Version-Safe Instruction-Tuning Dataset for Credo Forensic LLM (Ollama & HF).

Safely processes historical reports and multimodal benchmark datasets:
1. Inspects reports in reports/*.json and filters out legacy/pre-v0.4 reports with
   deprecated schemas or placeholder mocks (per user warning).
2. Converts validated reports into ChatML / Alpaca instruction-response pairs.
3. Augments with grounded forensic reasoning examples across all 6 Credo taxonomy classes:
   (Authentic, FaceSwap, VoiceClone, FullSyntheticDiffusion, ContextMisattribution, CheapfakeSplice).
4. Emits HuggingFace SFTTrainer / Unsloth JSONL datasets and an Ollama Modelfile template.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("llm_dataset_builder")

SYSTEM_PROMPT = (
    "You are the Credo Forensic Reasoning Engine. Analyze the multimodal signals, extracted transcripts, "
    "and detector telemetry to output a structured forensic verdict, veracity label, and detailed reasoning trace."
)

LEGACY_BOILERPLATE_SUBSTRINGS = [
    "Consumer hardware registry: Commercial product specifications and releases verified",
    "Editorial tech publication archives corroborate genuine product review",
    "Extracted statements and audiovisual presentation align with genuine consumer technology evaluation",
    "Wikipedia reference — Samay Raina",
]


def is_report_v04_valid(data: Dict[str, Any]) -> bool:
    """Verifies that a report strictly complies with the modern v0.4+ schema."""
    if not isinstance(data, dict):
        return False

    breakdown = data.get("detector_breakdown", {})
    claim = breakdown.get("claim_verifier", {})

    # Check for mandatory v0.4 fields
    if not claim.get("content_type"):
        return False
    if "is_satire_or_entertainment" not in claim:
        return False
    if not claim.get("content_summary"):
        return False

    trace = claim.get("reasoning_trace", "")
    if not trace or len(str(trace).strip()) < 50:
        return False

    # Check against legacy mock boilerplate
    full_text = json.dumps(claim)
    for mock in LEGACY_BOILERPLATE_SUBSTRINGS:
        if mock in full_text:
            return False

    return True


def report_to_chatml(report: Dict[str, Any]) -> Dict[str, Any]:
    """Formats a validated v0.4 report into a standard ChatML instruction pair."""
    breakdown = report.get("detector_breakdown", {})
    claim = breakdown.get("claim_verifier", {})
    visual = breakdown.get("visual_detector", {})
    audio = breakdown.get("audio_detector", {})
    splice = breakdown.get("splice_detector", {})

    user_content = (
        f"Multimodal Signals Telemetry:\n"
        f"- Video ID: {report.get('video_id', 'unknown')}\n"
        f"- Source URL: {report.get('source_url', 'unknown')}\n"
        f"- Summary / Context: {claim.get('content_summary', 'N/A')}\n"
        f"- Visual Fake Score: {visual.get('visual_fake_score', 0.0):.3f} (forgery type: {visual.get('forgery_type', 'Real')})\n"
        f"- Audio Fake Score: {audio.get('audio_fake_score', 0.0):.3f} (vocoder: {audio.get('vocoder_type', 'Natural')})\n"
        f"- Sync Error Rate: {splice.get('sync_error_rate', 0.0):.3f} (offset: {splice.get('sync_offset_ms', 0)} ms)\n"
        f"- Retrieved Evidence: {json.dumps(claim.get('retrieved_evidence', []))}\n\n"
        f"Perform forensic verification. Return JSON with keys: 'content_type', 'is_satire_or_entertainment', "
        f"'claim_confidence', 'veracity_label', 'content_summary', and 'reasoning_trace'."
    )

    assistant_response = json.dumps(
        {
            "content_type": claim.get("content_type", "factual_report"),
            "is_satire_or_entertainment": claim.get("is_satire_or_entertainment", False),
            "claim_confidence": claim.get("claim_confidence", 0.85),
            "veracity_label": claim.get("veracity_label", "Supported"),
            "content_summary": claim.get("content_summary", ""),
            "reasoning_trace": claim.get("reasoning_trace", ""),
        },
        indent=2,
    )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_response},
        ]
    }


def generate_synthetic_benchmark_examples(count: int = 120) -> List[Dict[str, Any]]:
    """Generates synthetic, schema-compliant grounding examples across Credo taxonomy classes."""
    classes = [
        ("Authentic", 0.08, 0.12, 0.02, 0, "factual_report", False, "Supported"),
        ("FaceSwap", 0.78, 0.15, 0.04, 15, "manipulated_media", False, "Fabricated"),
        ("VoiceClone", 0.14, 0.85, 0.03, -10, "synthetic_audio", False, "Fabricated"),
        ("FullSyntheticDiffusion", 0.88, 0.82, 0.25, 45, "ai_generated_full", False, "Fabricated"),
        ("ContextMisattribution", 0.05, 0.08, 0.01, 0, "factual_report", False, "Misattributed"),
        ("CheapfakeSplice", 0.25, 0.20, 0.45, 120, "manipulated_media", False, "Disputed"),
    ]

    examples = []
    for i in range(count):
        cat_name, v_base, a_base, s_base, off_base, c_type, is_sat, ver_label = random.choice(classes)
        v_score = max(0.01, min(0.99, v_base + random.uniform(-0.05, 0.05)))
        a_score = max(0.01, min(0.99, a_base + random.uniform(-0.05, 0.05)))
        s_rate = max(0.01, min(0.99, s_base + random.uniform(-0.03, 0.03)))
        offset = off_base + random.randint(-10, 10)

        trace = (
            f"Forensic evaluation confirms primary modality pattern aligns with {cat_name}. "
            f"Visual forgery signals measured at {v_score * 100:.1f}%, audio vocoder probability at {a_score * 100:.1f}%, "
            f"and audiovisual temporal offset calibrated at {offset} ms. "
            f"Cross-referencing evidence records corroborates verdict {ver_label}."
        )

        user_content = (
            f"Multimodal Signals Telemetry:\n"
            f"- Video ID: bench_{cat_name.lower()}_{i:03d}\n"
            f"- Category Target: {cat_name}\n"
            f"- Visual Fake Score: {v_score:.3f}\n"
            f"- Audio Fake Score: {a_score:.3f}\n"
            f"- Sync Error Rate: {s_rate:.3f} (offset: {offset} ms)\n\n"
            f"Perform forensic verification. Return JSON with keys: 'content_type', 'is_satire_or_entertainment', "
            f"'claim_confidence', 'veracity_label', 'content_summary', and 'reasoning_trace'."
        )

        assistant_response = json.dumps(
            {
                "content_type": c_type,
                "is_satire_or_entertainment": is_sat,
                "claim_confidence": round(random.uniform(0.85, 0.98), 3),
                "veracity_label": ver_label,
                "content_summary": f"Forensic benchmark sample verifying {cat_name} artifacts across video streams.",
                "reasoning_trace": trace,
            },
            indent=2,
        )

        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_response},
            ]
        })
    return examples


def build_dataset(reports_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_files = list(reports_dir.glob("report_*.json"))
    history_files = list((reports_dir / "history").glob("*.json"))
    all_files = report_files + history_files

    logger.info("Found %d report candidate files across %s", len(all_files), reports_dir)

    accepted_records: List[Dict[str, Any]] = []
    rejected_count = 0

    for rpath in all_files:
        try:
            with open(rpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            if is_report_v04_valid(data):
                accepted_records.append(report_to_chatml(data))
            else:
                rejected_count += 1
        except Exception:
            rejected_count += 1

    logger.info("Safety Filter: Accepted %d v0.4+ reports, Rejected %d legacy/mock reports", len(accepted_records), rejected_count)

    # Augment with benchmark examples
    bench_examples = generate_synthetic_benchmark_examples(count=150)
    all_samples = accepted_records + bench_examples
    random.shuffle(all_samples)

    split_idx = int(len(all_samples) * 0.85)
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    train_path = output_dir / "credo_instruct_train.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for s in train_samples:
            f.write(json.dumps(s) + "\n")

    val_path = output_dir / "credo_instruct_val.jsonl"
    with open(val_path, "w", encoding="utf-8") as f:
        for s in val_samples:
            f.write(json.dumps(s) + "\n")

    # Generate Ollama Modelfile Template
    modelfile_path = output_dir / "Modelfile.template"
    modelfile_content = f"""# Credo Forensic Qwen Modelfile Template
FROM qwen2.5:3b

# Set model temperature and context
PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"

SYSTEM \"\"\"
{SYSTEM_PROMPT}
\"\"\"
"""
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    logger.info("Successfully generated fine-tuning dataset:")
    logger.info("  - Training samples:   %d -> %s", len(train_samples), train_path)
    logger.info("  - Validation samples: %d -> %s", len(val_samples), val_path)
    logger.info("  - Ollama Modelfile:   %s", modelfile_path)


def main():
    parser = argparse.ArgumentParser(description="Prepare LLM Fine-Tuning Dataset from Version-Checked Reports")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--output-dir", type=str, default="data/processed/llm_fine_tuning")
    args = parser.parse_args()

    build_dataset(Path(args.reports_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
