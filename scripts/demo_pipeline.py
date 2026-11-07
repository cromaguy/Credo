"""End-to-End Credo Verification Pipeline Demo.

Executes Levels 0 through 3 on a specified video URL or local media file
and displays the synthesized Trust Score Card with SHAP explainability.
"""

import argparse
import sys
from pathlib import Path

from credo.banner import print_banner
from credo.orchestrator import CredoPipeline
from credo.schemas import CredibilityVerdict


def run_pipeline_demo(source: str, output_dir: str | None = None) -> int:
    print_banner()
    print(f"Target Media: {source}\n")

    pipeline = CredoPipeline(reports_dir=output_dir)

    try:
        print("[1/4] Ingesting and conditioning media stream...")
        print("[2/4] Executing Level 2 parallel forensic detectors...")
        print("[3/4] Fusing signals with XGBoost meta-learner...")
        print("[4/4] Computing SHAP explainability attributions...\n")

        card = pipeline.analyze(source)

        verdict_color = {
            CredibilityVerdict.CREDIBLE: "\033[92m",  # Green
            CredibilityVerdict.SUSPICIOUS: "\033[93m",  # Yellow
            CredibilityVerdict.HIGH_RISK_MANIPULATED: "\033[91m",  # Red
        }.get(card.verdict, "")
        reset_color = "\033[0m"

        print("-" * 70)
        print(f"VERIFICATION VERDICT: {verdict_color}{card.verdict.value}{reset_color}")
        print(f"Credibility Score:    {card.credibility_score:.3f} / 1.000")
        print(f"Confidence Level:     {card.confidence_level * 100:.1f}%")
        print(f"Video Identifier:     {card.video_id}")
        print("-" * 70)

        print("\nDetector Signal Breakdown:")
        for detector, metrics in card.detector_breakdown.items():
            print(f"  - {detector:22s}: {metrics}")

        print("\nSHAP Attribution Highlights (Positive = Pushes to Manipulated):")
        for feature, val in sorted(
            card.shap_attributions.items(), key=lambda x: abs(x[1]), reverse=True
        ):
            direction = "-> Pushes Fake" if val > 0 else "-> Corroborates Authentic"
            print(f"  - {feature:22s}: {val:+.4f} ({direction})")

        if card.evidence_trail:
            print("\nEvidence Trail:")
            for item in card.evidence_trail:
                print(
                    f"  [{item.modality.upper()}] (Confidence {item.confidence:.0%}): {item.description}"
                )

        target_reports = Path(output_dir or "./reports")
        json_report = target_reports / f"report_{card.video_id}.json"
        md_report = target_reports / f"report_{card.video_id}.md"

        print("\nGenerated Reports:")
        print(f"  JSON Report:     {json_report}")
        print(f"  Markdown Report: {md_report}")
        print("=" * 70)
        return 0

    except Exception as e:
        print(f"\n[ERROR] Pipeline verification failed: {e}", file=sys.stderr)
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="Credo Multimodal Video Verification Demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="https://youtu.be/DN953UW8iJ8",
        help="Video URL or local media file path to verify",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="./reports",
        help="Directory to save generated JSON and Markdown audit reports",
    )
    args = parser.parse_args()
    sys.exit(run_pipeline_demo(args.source, args.output_dir))


if __name__ == "__main__":
    main()
