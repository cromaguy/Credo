"""Credo Interactive First-Launch Setup Wizard & System Provisioner.

Provides an interactive terminal first-launch experience for:
1. Hardware telemetry detection & execution profile selection.
2. Stray artifact cleanup.
3. Media demuxing engine (portable FFmpeg) provisioning.
4. Cryptographic neural forensics weights provisioning (~2.8 MB).
5. Hugging Face Hub token resolution, validation, and model caching.
6. Local LLM (Ollama) model provisioning.
7. Port collision detection & resolution.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from credo.system.hardware import (
    get_hardware_profile,
    recommend_llm_for_hardware,
    resolve_optimal_whisper_config,
)
from credo.utils.weights_manager import (
    WEIGHTS_REGISTRY,
    download_weight_file,
    inspect_all_weights,
)
from credo.api.hf_models import get_hf_token, verify_hf_token

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("credo.setup")

IS_WINDOWS = platform.system().lower() == "windows"

WHISPER_SPECS = {
    "tiny": {"repo": "Systran/faster-whisper-tiny", "size_mb": 75},
    "base": {"repo": "Systran/faster-whisper-base", "size_mb": 145},
    "small": {"repo": "Systran/faster-whisper-small", "size_mb": 460},
    "medium": {"repo": "Systran/faster-whisper-medium", "size_mb": 1500},
    "turbo": {"repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "size_mb": 1600},
    "large-v3": {"repo": "Systran/faster-whisper-large-v3", "size_mb": 3100},
}

TIER_LLM_SPECS = {
    "low": {"name": "qwen2.5:1.5b", "size_gb": 1.0},
    "mid": {"name": "qwen2.5:3b", "size_gb": 2.0},
    "high": {"name": "llama3.1:8b", "size_gb": 4.7},
    "ultra": {"name": "llama3.1:8b", "size_gb": 4.7},
}


def is_interactive() -> bool:
    """True if stdin is an interactive terminal and not redirected."""
    try:
        return sys.stdin.isatty() and os.environ.get("DEBIAN_FRONTEND") != "noninteractive"
    except Exception:
        return False


def prompt_choice(
    prompt_text: str,
    options: List[str],
    default_idx: int = 0,
    non_interactive: bool = False,
) -> int:
    """Displays a numbered choice prompt and returns the chosen index."""
    if non_interactive or not is_interactive():
        return default_idx

    print(f"\n[?] {prompt_text}")
    for i, opt in enumerate(options, 1):
        marker = " (Default)" if (i - 1) == default_idx else ""
        print(f"    {i}) {opt}{marker}")

    while True:
        try:
            choice = input(f"    Choice [1-{len(options)}, Enter={default_idx + 1}]: ").strip()
            if not choice:
                return default_idx
            val = int(choice) - 1
            if 0 <= val < len(options):
                return val
            print(f"    Invalid choice. Please enter a number between 1 and {len(options)}.")
        except (ValueError, EOFError):
            return default_idx


def prompt_yes_no(
    prompt_text: str,
    default: bool = True,
    non_interactive: bool = False,
) -> bool:
    """Prompts the user with [Y/n] or [y/N]."""
    if non_interactive or not is_interactive():
        return default

    suffix = "[Y/n]" if default else "[y/N]"
    try:
        reply = input(f"\n[?] {prompt_text} {suffix}: ").strip().lower()
        if not reply:
            return default
        return reply in ("y", "yes", "true", "1")
    except (EOFError, KeyboardInterrupt):
        print()
        return default


def clean_stray_artifacts(auto: bool = False) -> None:
    """Detects and cleans up unquoted pip install redirect artifacts (e.g., =2.15.0)."""
    stray_files = [
        f for f in REPO_ROOT.glob("=*")
        if f.is_file()
    ]
    if not stray_files:
        return

    names = [f.name for f in stray_files]
    print(f"\n  [!] Detected stray pip artifact(s) in project root: {', '.join(names)}")
    should_clean = auto or prompt_yes_no(
        f"Delete stray file(s) ({', '.join(names)}) automatically?", default=True, non_interactive=auto
    )
    if should_clean:
        for f in stray_files:
            try:
                f.unlink()
                print(f"      [+] Removed stray artifact: {f.name}")
            except Exception as e:
                print(f"      [-] Could not remove {f.name}: {e}")
    else:
        print("      [-] Warning: Stray files left in project root. Future installs may behave unexpectedly.")


def get_cached_hf_repos() -> set[str]:
    """Returns repository IDs currently in the Hugging Face cache."""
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


def setup_huggingface_token(auto: bool = False) -> Optional[str]:
    """Inspects, prompts for, and validates Hugging Face Hub access token."""
    print("\n   [*] Checking Hugging Face Hub Access...")
    current_token = get_hf_token()

    if current_token:
        info = verify_hf_token(current_token)
        if info["valid"]:
            user_label = f"@{info['username']}" if info.get("username") else "authenticated user"
            print(f"       [+] Hugging Face Hub: Authenticated as {user_label} (verified)")
            return current_token
        else:
            print(f"       [-] Hugging Face Hub: Existing token is invalid or expired ({info.get('error')})")

    if auto or not is_interactive():
        print("       [-] Hugging Face Hub: No token configured [anonymous rate limits apply]")
        return None

    print("\n       A free Hugging Face token prevents download rate limits (HTTP 429)")
    print("       and enables access to gated models (e.g. Llama 3.1, Gemma 2).")
    print("       Generate a free Read token at: https://huggingface.co/settings/tokens")
    
    if prompt_yes_no("Configure Hugging Face Access Token now?", default=False, non_interactive=auto):
        for _ in range(3):
            try:
                token_input = input("       Enter your Hugging Face Token (starts with hf_): ").strip()
                if not token_input:
                    break
                print("       [*] Validating token with Hugging Face API...")
                info = verify_hf_token(token_input)
                if info["valid"]:
                    user_label = f"@{info['username']}" if info.get("username") else "authenticated user"
                    print(f"       [+] Token verified successfully! Authenticated as {user_label}.")
                    os.environ["HF_TOKEN"] = token_input
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = token_input
                    _save_token_to_env("HF_TOKEN", token_input)
                    return token_input
                else:
                    print(f"       [-] Validation failed: {info.get('error')}. Please try again.")
            except (KeyboardInterrupt, EOFError):
                print()
                break

    print("       [-] Hugging Face Hub: Proceeding without token (anonymous mode)")
    return None


def _save_token_to_env(key: str, value: str) -> None:
    """Saves or updates a key-value pair in .env file."""
    env_file = REPO_ROOT / ".env"
    lines = []
    found = False

    if env_file.exists():
        try:
            with open(env_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for i, line in enumerate(lines):
                if line.strip().startswith(f"{key}=") or line.strip().startswith(f"export {key}="):
                    lines[i] = f"{key}={value}\n"
                    found = True
                    break
        except Exception:
            pass

    if not found:
        lines.append(f"{key}={value}\n")

    try:
        with open(env_file, "w", encoding="utf-8") as f:
            f.writelines(lines)
        print(f"       [+] Saved {key} to {env_file.name}")
    except Exception as e:
        print(f"       [-] Could not write {key} to {env_file.name}: {e}")


def provision_neural_weights(auto: bool = False) -> bool:
    """Verifies and provisions remote cryptographic neural weights."""
    print("\n   [*] Checking Credo Neural Forensics Weights...")
    status = inspect_all_weights()
    missing = [k for k, v in status.items() if not v.get("valid")]

    if not missing:
        print("       [+] Neural Weights:   All 5 forensic models present & SHA-256 verified")
        return True

    print(f"       [-] Neural Weights:   Missing or unverified weights ({len(missing)}): {', '.join(missing)}")
    total_bytes = sum(WEIGHTS_REGISTRY[k].size_bytes for k in missing if k in WEIGHTS_REGISTRY)
    size_mb = total_bytes / (1024 * 1024)

    should_download = auto or prompt_yes_no(
        f"Download {len(missing)} missing neural weights (~{size_mb:.2f} MB from verified mirror)?",
        default=True,
        non_interactive=auto,
    )

    if not should_download:
        print("       [-] Warning: Forensic heads will use algorithmic/heuristic fallback mode.")
        return False

    success = True
    for key in missing:
        print(f"       [*] Downloading {key} ({WEIGHTS_REGISTRY[key].mirror_filename})...")
        ok, res = download_weight_file(key)
        if ok:
            print(f"       [+] Successfully verified {key} -> {res}")
        else:
            print(f"       [-] Failed to download {key}: {res}")
            success = False

    return success


def provision_ffmpeg(auto: bool = False) -> bool:
    """Verifies and provisions FFmpeg."""
    print("\n   [*] Checking Media Demuxing Engine (FFmpeg)...")
    from credo.utils.ffmpeg import find_ffmpeg, get_ffmpeg_version, ensure_ffmpeg_in_path

    resolved = find_ffmpeg()
    if resolved:
        ver = get_ffmpeg_version(resolved) or "ready"
        print(f"       [+] Media engine:     FFmpeg ({resolved}) [{ver}]")
        ensure_ffmpeg_in_path()
        return True

    print("       [-] Media engine:     Warning - ffmpeg not found [video analysis disabled]")
    should_install = auto or prompt_yes_no(
        "Download and install portable FFmpeg (~60 MB standalone build into .tools/ffmpeg)?",
        default=True,
        non_interactive=auto,
    )

    if should_install:
        installer_script = REPO_ROOT / "scripts" / "install_ffmpeg.py"
        try:
            res = subprocess.run([sys.executable, str(installer_script)], check=False)
            if res.returncode == 0:
                print("       [+] FFmpeg portable build installed successfully.")
                ensure_ffmpeg_in_path()
                return True
            else:
                print(f"       [-] FFmpeg installer returned exit code {res.returncode}.")
        except Exception as e:
            print(f"       [-] Failed to run install_ffmpeg.py: {e}")

    return False


def provision_whisper(recommended_size: str, hf_token: Optional[str], auto: bool = False) -> bool:
    """Provisions recommended faster-whisper model."""
    spec = WHISPER_SPECS.get(recommended_size, WHISPER_SPECS["small"])
    target_repo = spec["repo"]
    cached_repos = get_cached_hf_repos()

    is_cached = target_repo in cached_repos or any(recommended_size in r.lower() for r in cached_repos)
    print(f"\n   [*] Checking Speech Transcription (faster-whisper)...")

    if is_cached:
        print(f"       [+] ASR Model:        faster-whisper-{recommended_size} (cached in Hugging Face Hub) [ready]")
        return True

    print(f"       [-] ASR Model:        faster-whisper-{recommended_size} not yet cached (~{spec['size_mb']} MB)")
    should_pull = auto or prompt_yes_no(
        f"Pre-cache baseline Whisper ASR model ({recommended_size}, ~{spec['size_mb']} MB) now?",
        default=True,
        non_interactive=auto,
    )

    if should_pull:
        print(f"       [*] Downloading faster-whisper-{recommended_size} from Hugging Face Hub...")
        try:
            from faster_whisper import WhisperModel

            WhisperModel(
                recommended_size,
                device="cpu",
                compute_type="int8",
                download_root=None,
            )
            print(f"       [+] faster-whisper-{recommended_size} downloaded and verified.")
            return True
        except Exception as e:
            err_str = str(e)
            if "429" in err_str:
                print("       [-] Hugging Face rate limit hit. Configure an HF_TOKEN to continue.")
            else:
                print(f"       [-] Download deferred: {e}")
            return False

    print("       [-] Whisper pre-cache skipped. Model will download on first speech scan.")
    return False


def provision_ollama(tier: str, auto: bool = False) -> bool:
    """Checks and provisions Ollama LLM for claim verification."""
    print("\n   [*] Checking Local LLM (Ollama)...")
    url = os.environ.get("CREDO_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

    online = False
    installed_models: Dict[str, float] = {}
    try:
        req = urllib.request.Request(f"{url}/api/tags", headers={"User-Agent": "Credo-Setup"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            online = True
            for m in data.get("models", []):
                name = m.get("name") or m.get("model") or ""
                installed_models[name] = 0.0
    except Exception:
        pass

    if not online:
        print("       [-] Local LLM:        Ollama daemon is offline [offline rule engine active]")
        return False

    if installed_models:
        rec = recommend_llm_for_hardware(installed_models)
        best = rec.get("best_installed") or list(installed_models.keys())[0]
        print(f"       [+] Claim LLM:        Ollama [{best}] (online and ready)")
        return True

    target_spec = TIER_LLM_SPECS.get(tier, TIER_LLM_SPECS["mid"])
    target_llm = target_spec["name"]
    print(f"       [-] Claim LLM:        Ollama is online but has 0 models installed.")
    print(f"                             Recommended tier model: '{target_llm}' (~{target_spec['size_gb']} GB)")

    ollama_cli = shutil.which("ollama")
    if not ollama_cli:
        print(f"       [-] Run manually:     ollama pull {target_llm}")
        return False

    should_pull = auto or prompt_yes_no(
        f"Pull '{target_llm}' via Ollama now (~{target_spec['size_gb']} GB)?",
        default=False,
        non_interactive=auto,
    )

    if should_pull:
        print(f"       [*] Pulling {target_llm} via Ollama CLI (this may take several minutes)...")
        try:
            res = subprocess.run(["ollama", "pull", target_llm], check=False)
            if res.returncode == 0:
                print(f"       [+] Successfully pulled {target_llm}.")
                return True
            else:
                print(f"       [-] Ollama pull exited with code {res.returncode}.")
        except Exception as e:
            print(f"       [-] Failed to pull Ollama model: {e}")

    return False


def check_port_conflicts(ports: List[int] = [8000, 5173], auto: bool = False) -> None:
    """Checks for port conflicts on backend and frontend ports."""
    import socket

    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            res = s.connect_ex(("127.0.0.1", port))
            if res == 0:
                # Port is open
                is_credo = False
                try:
                    probe_url = f"http://127.0.0.1:{port}/health" if port == 8000 else f"http://127.0.0.1:{port}/__credo/system/status"
                    req = urllib.request.Request(probe_url, headers={"User-Agent": "Credo-Probe"})
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        if resp.status == 200:
                            data = resp.read().decode("utf-8", errors="ignore")
                            if "credo" in data.lower():
                                is_credo = True
                except Exception:
                    pass

                if is_credo:
                    print(f"       [+] Port {port}:        Credo service active on this port (ready to reuse)")
                else:
                    print(f"       [!] Warning: Port {port} is occupied by an external service.")
                    if not auto and is_interactive():
                        print("           Recommendation: Stop the existing process or run Credo on a different port.")
            else:
                print(f"       [+] Port {port}:        Available (unoccupied)")


def run_first_launch_wizard(auto: bool = False, check_only: bool = False) -> int:
    """Runs the full interactive first-launch setup flow."""
    print("=" * 76)
    print("               CREDO FORENSICS - FIRST LAUNCH SETUP WIZARD")
    print("=" * 76)

    # Clean stray pip artifacts early
    clean_stray_artifacts(auto=auto)

    # 1. Hardware Detection
    hw = get_hardware_profile()
    tier = hw["tier"]
    summary = hw["summary"]
    print(f"\n   [*] Hardware Telemetry & Recommended Profile:")
    print(f"       [+] System:           {summary}")
    print(f"       [+] Hardware Tier:    {tier.upper()}")

    # 2. Execution Profile
    if not auto and is_interactive() and not check_only:
        profiles = [
            f"Full Local AI (Tier {tier.upper()} - Local Whisper + Ollama + Neural Heads)",
            "Lightweight / Low-Resource (CPU-only, Fast Whisper, Offline Heuristics)",
            "Cloud-Augmented (Cloud LLMs, Local Whisper, Neural Heads)",
            "Custom (Select components individually)",
        ]
        choice = prompt_choice("Select your desired Credo execution profile:", profiles, default_idx=0)
    else:
        choice = 0

    whisper_rec = resolve_optimal_whisper_config(duration_s=30.0)
    target_whisper = whisper_rec["model_size"]
    if choice == 1:
        target_whisper = "tiny" if tier == "low" else "base"

    if check_only:
        from credo.utils.ffmpeg import find_ffmpeg, get_ffmpeg_version
        print("\n   [*] Media Demuxing Engine (FFmpeg):")
        resolved = find_ffmpeg()
        if resolved:
            ver = get_ffmpeg_version(resolved) or "ready"
            print(f"       [+] FFmpeg:           {resolved} [{ver}]")
        else:
            print("       [-] FFmpeg:           Warning - ffmpeg not found [video analysis disabled]")

        # 4. Neural Forensics Weights
        print("\n   [*] Credo Neural Forensics Weights:")
        st = inspect_all_weights()
        missing = [k for k, v in st.items() if not v.get("valid")]
        if not missing:
            print("       [+] Neural Weights:   All 5 forensic models present & SHA-256 verified")
        else:
            print(f"       [-] Neural Weights:   Missing or unverified weights ({len(missing)}): {', '.join(missing)}")

        # 5. Hugging Face Access
        print("\n   [*] Hugging Face Hub Access:")
        curr_token = get_hf_token()
        if curr_token:
            info = verify_hf_token(curr_token)
            if info["valid"]:
                user_label = f"@{info['username']}" if info.get("username") else "authenticated user"
                print(f"       [+] HF Access:        Authenticated as {user_label} (verified)")
            else:
                print(f"       [-] HF Access:        Invalid or expired token ({info.get('error')})")
        else:
            print("       [-] HF Access:        No token configured [anonymous rate limits apply]")

        # 6. Whisper ASR
        spec = WHISPER_SPECS.get(target_whisper, WHISPER_SPECS["small"])
        cached_repos = get_cached_hf_repos()
        is_cached = spec["repo"] in cached_repos or any(target_whisper in r.lower() for r in cached_repos)
        print("\n   [*] Speech Transcription (faster-whisper):")
        if is_cached:
            print(f"       [+] ASR Model:        faster-whisper-{target_whisper} (cached) [ready]")
        else:
            print(f"       [-] ASR Model:        faster-whisper-{target_whisper} not yet cached (~{spec['size_mb']} MB)")

        # 7. Local LLM (Ollama)
        print("\n   [*] Local LLM (Ollama):")
        url = os.environ.get("CREDO_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        ollama_online = False
        installed_models = []
        try:
            req = urllib.request.Request(f"{url}/api/tags", headers={"User-Agent": "Credo-Setup"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ollama_online = True
                installed_models = [m.get("name") or m.get("model") for m in data.get("models", [])]
        except Exception:
            pass
        if ollama_online:
            if installed_models:
                print(f"       [+] Claim LLM:        Ollama online ({len(installed_models)} models: {', '.join(installed_models[:3])})")
            else:
                print(f"       [-] Claim LLM:        Ollama online but 0 models installed. Priority: {TIER_LLM_SPECS.get(tier, {}).get('name', 'qwen2.5:3b')}")
        else:
            print("       [-] Claim LLM:        Ollama daemon is offline [offline rule engine active]")

        # 8. Port conflicts
        print("\n   [*] Port Availability:")
        check_port_conflicts(ports=[8000, 5173], auto=True)

        print("\n   [*] Check-only diagnostics completed successfully.")
        return 0

    # 3. Media Engine (FFmpeg)
    provision_ffmpeg(auto=auto)

    # 4. Neural Forensics Weights
    provision_neural_weights(auto=auto)

    # 5. Hugging Face Token & ASR Model
    hf_token = setup_huggingface_token(auto=auto)
    provision_whisper(target_whisper, hf_token=hf_token, auto=auto)

    # 6. Local LLM (Ollama)
    if choice != 1:  # Not lightweight
        provision_ollama(tier, auto=auto)

    # 7. Port check
    check_port_conflicts(ports=[8000, 5173], auto=auto)

    # 8. Mark setup completed
    marker = REPO_ROOT / ".venv" / ".credo-first-run-v1"
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")
    except Exception:
        pass

    print("\n" + "=" * 76)
    print("   [+] Credo setup completed successfully! Ready to launch.")
    print("=" * 76 + "\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Credo First-Launch Interactive Setup Wizard")
    parser.add_argument("--auto", "-y", "--yes", action="store_true", help="Non-interactive setup using recommended defaults")
    parser.add_argument("--check", action="store_true", help="Check-only mode without installing assets")
    parser.add_argument("--token", action="store_true", help="Configure or update Hugging Face Hub Token only")
    args = parser.parse_args()

    if args.token:
        setup_huggingface_token(auto=False)
        sys.exit(0)

    rc = run_first_launch_wizard(auto=args.auto, check_only=args.check)
    sys.exit(rc)


if __name__ == "__main__":
    main()
