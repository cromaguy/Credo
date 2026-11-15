"""CLI tool to verify and provision neural model weights for Credo.

Usage:
  python scripts/download_weights.py --check
  python scripts/download_weights.py --download
  python scripts/download_weights.py --verify
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from credo.utils.weights_manager import (
    WEIGHTS_REGISTRY,
    download_weight_file,
    inspect_all_weights,
    verify_weight_file,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Credo Neural Weights Provisioner & Verifier")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check presence and SHA-256 integrity of all registered weights.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download any missing or corrupt weights from configured mirror.",
    )
    parser.add_argument(
        "--mirror",
        type=str,
        default=None,
        help="Custom base mirror URL for weights download.",
    )
    args = parser.parse_args()

    if not args.check and not args.download:
        args.check = True

    print("=" * 70)
    print("CREDO NEURAL WEIGHTS INTEGRITY & PROVISIONING")
    print("=" * 70)

    statuses = inspect_all_weights()
    all_valid = True

    for key, info in statuses.items():
        entry = WEIGHTS_REGISTRY[key]
        if info["valid"]:
            print(f" [PASS] {key:<14} -> {info['path']} (SHA-256 verified)")
        else:
            all_valid = False
            status = info.get("status", "error")
            print(f" [FAIL] {key:<14} -> {status.upper()}: {info.get('error')}")

            if args.download:
                print(f"        Attempting download for {key}...")
                ok, res = download_weight_file(key, mirror_url=args.mirror)
                if ok:
                    print(f"        Successfully downloaded and verified {key} -> {res}")
                else:
                    print(f"        Download failed: {res}")

    print("=" * 70)
    if all_valid:
        print("All registered neural weights are present and cryptographically verified.")
        return 0
    else:
        print("Some weights are missing or corrupt. Run with --download to fetch them.")
        return 1 if not args.download else 0


if __name__ == "__main__":
    sys.exit(main())
