"""Credo Hardware-Aware Model Bootstrap & Provisioner.

Detects local host hardware (CPU threads, RAM, GPU/VRAM), resolves optimal model tiers,
verifies that bare-minimum priority models and neural weights are ready for the pipeline,
and pulls required models if missing.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from credo.system.hardware import (
    get_hardware_profile,
    recommend_llm_for_hardware,
    resolve_optimal_whisper_config,
)
from credo.utils.weights_manager import inspect_all_weights

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("credo.bootstrap")

WHISPER_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "large-v3": "Systran/faster-whisper-large-v3",
}

DEFAULT_TIER_LLM = {
    "low": "qwen2.5:1.5b",
    "mid": "qwen2.5:3b",
    "high": "llama3.1:8b",
    "ultra": "llama3.1:8b",
}


def _get_hf_cached_repos() -> set[str]:
    """Returns all repository IDs currently in the Hugging Face cache."""
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
        return {
            repo.repo_id
            for repo in cache.repos
            if getattr(repo, "repo_type", "model") == "model"
        }
    except Exception:
        return set()


def _get_ollama_status() -> tuple[bool, Dict[str, float]]:
    """Checks if Ollama is running and returns installed models mapped to parameter size (B)."""
    import urllib.request
    import json

    url = "http://127.0.0.1:11434/api/tags"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Credo-Bootstrap"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models: Dict[str, float] = {}
            for m in data.get("models", []):
                name = m.get("name") or m.get("model") or ""
                size_b = 0.0
                details = m.get("details", {})
                param_str = str(details.get("parameter_size", "")).strip().upper()
                if param_str.endswith("B"):
                    try:
                        size_b = float(param_str[:-1])
                    except ValueError:
                        pass
                models[name] = size_b
            return True, models
    except Exception:
        return False, {}


def bootstrap_hardware_and_models(auto_provision: bool = False, check_only: bool = False) -> int:
    """Detects hardware and verifies/provisions baseline priority models."""
    print("   [*] Detecting hardware telemetry & model requirements...")

    # 1. Hardware Profile
    hw = get_hardware_profile()
    tier = hw["tier"]
    summary = hw["summary"]
    print(f"       [+] Host Hardware:   {summary} [Tier: {tier.upper()}]")

    all_ready = True
    cached_hf = _get_hf_cached_repos()

    # 2. Faster-Whisper ASR
    whisper_rec = resolve_optimal_whisper_config(duration_s=30.0)
    target_whisper = whisper_rec["model_size"]
    target_repo = WHISPER_REPOS.get(target_whisper, f"Systran/faster-whisper-{target_whisper}")
    is_whisper_cached = target_repo in cached_hf or any(target_whisper in r.lower() for r in cached_hf)

    if is_whisper_cached:
        print(f"       [+] ASR Model:       faster-whisper-{target_whisper} ({whisper_rec['compute_type']} on {whisper_rec['device'].upper()}) [ready]")
    else:
        print(f"       [-] ASR Model:       faster-whisper-{target_whisper} not yet cached")
        if auto_provision:
            print(f"           [*] Downloading baseline Whisper ({target_whisper})...")
            try:
                from faster_whisper import WhisperModel

                WhisperModel(
                    target_whisper,
                    device=whisper_rec["device"],
                    compute_type=whisper_rec["compute_type"],
                )
                print(f"           [+] Downloaded faster-whisper-{target_whisper} successfully.")
            except Exception as e:
                print(f"           [-] Warning: Whisper download deferred: {e}")
                all_ready = False
        else:
            all_ready = False

    # 3. Ollama LLM Claim Verifier
    ollama_online, installed_ollama = _get_ollama_status()
    target_llm = DEFAULT_TIER_LLM.get(tier, "qwen2.5:3b")

    if ollama_online:
        if installed_ollama:
            best_installed = None
            # Check if any installed model matches tier
            rec = recommend_llm_for_hardware(installed_ollama)
            best_installed = rec.get("best_installed") or list(installed_ollama.keys())[0]
            print(f"       [+] Claim LLM:       Ollama [{best_installed}] (online)")
        else:
            print(f"       [-] Claim LLM:       Ollama online but 0 models installed. Priority: {target_llm}")
            if auto_provision and shutil.which("ollama"):
                print(f"           [*] Pulling bare-minimum baseline model '{target_llm}' via Ollama...")
                try:
                    subprocess.run(["ollama", "pull", target_llm], check=True)
                    print(f"           [+] Successfully pulled {target_llm}.")
                except Exception as e:
                    print(f"           [-] Failed to pull {target_llm}: {e}")
                    all_ready = False
            else:
                print(f"           Run: 'ollama pull {target_llm}'")
                all_ready = False
    else:
        print("       [-] Claim LLM:       Ollama daemon offline [offline rule engine fallback active]")

    # 4. Neural Weights Check
    weights_report = inspect_all_weights()
    missing_weights = [k for k, v in weights_report.items() if not v.get("valid")]
    if not missing_weights:
        print("       [+] Neural Weights:  All forensic models verified (Mel-ResNet, AASIST, SyncNet, Meta-Learner, Visual Detector)")
    else:
        print(f"       [-] Neural Weights:  Missing or unverified weights: {', '.join(missing_weights)}")
        all_ready = False

    # 5. Translation Model (IndicTrans2)
    indic_en_repos = [
        "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8",
        "ai4bharat/indictrans2-indic-en-dist-200M",
        "AI-pro11/indictrans2-indic-en-ct2-int8",
    ]
    is_indic_cached = any(repo in cached_hf for repo in indic_en_repos)
    if is_indic_cached:
        print("       [+] Translation:     IndicTrans2 (AI4Bharat / ONNX INT8) [ready]")
    else:
        print("       [-] Translation:     IndicTrans2 INT8 not cached [cloud/offline fallback]")

    # 6. Vision Classifier
    vision_repo = "umm-maybe/AI-image-detector"
    if vision_repo in cached_hf:
        print("       [+] Vision Model:    AI-image-detector [ready]")
    else:
        print("       [-] Vision Model:    AI-image-detector not cached [heuristic fallback active]")

    # 7. Normalize settings if needed
    _normalize_active_settings(installed_ollama, target_whisper)

    return 0 if all_ready else 1


def _normalize_active_settings(installed_ollama: Dict[str, float], recommended_whisper: str) -> None:
    """Ensures active configuration files don't point to uninstalled models."""
    import json

    tasks_file = PROJECT_ROOT / "data" / "settings" / "model_tasks.json"
    if tasks_file.exists():
        try:
            with open(tasks_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            claim_primary = cfg.get("claim_verification", {}).get("primary", {})
            curr_model = claim_primary.get("model_id", "")
            # If current model is not installed in Ollama, switch to 'auto'
            if installed_ollama and curr_model not in installed_ollama and curr_model != "auto":
                claim_primary["model_id"] = "auto"
                with open(tasks_file, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Credo Hardware Telemetry & Model Provisioner")
    parser.add_argument("--auto", action="store_true", help="Auto-download missing priority models")
    parser.add_argument("--check", action="store_true", help="Check-only mode; returns exit code 0 or 1")
    args = parser.parse_args()

    rc = bootstrap_hardware_and_models(auto_provision=args.auto, check_only=args.check)
    sys.exit(rc)


if __name__ == "__main__":
    main()
