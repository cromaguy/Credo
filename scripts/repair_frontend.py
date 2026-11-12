#!/usr/bin/env python3
"""Frontend self-healing and auto-repair utility for Credo.

Detects corrupted Vite dependency caches, severed `.bin/` symlinks,
and package drift across Git branch switches, providing a tiered
self-healing recovery mechanism for `launch.bat` and `launch.sh`.
"""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
NODE_MODULES = FRONTEND_DIR / "node_modules"
BIN_DIR = NODE_MODULES / ".bin"
VITE_CACHE = NODE_MODULES / ".vite"
VITE_TEMP = NODE_MODULES / ".vite-temp"
PACKAGE_JSON = FRONTEND_DIR / "package.json"
PACKAGE_LOCK = FRONTEND_DIR / "package-lock.json"
STAMP_FILE = NODE_MODULES / ".credo_frontend_hash"

IS_WINDOWS = platform.system().lower() == "windows"
DEFAULT_PORT = 5173


def log(msg: str) -> None:
    print(f"      [*] {msg}", flush=True)


def log_success(msg: str) -> None:
    print(f"      [+] {msg}", flush=True)


def log_warn(msg: str) -> None:
    print(f"      [-] {msg}", flush=True)


def log_error(msg: str) -> None:
    print(f"      [!] ERROR: {msg}", flush=True)


def compute_package_hash() -> str:
    """Compute SHA-256 hash of package.json and package-lock.json."""
    hasher = hashlib.sha256()
    if PACKAGE_JSON.exists():
        hasher.update(PACKAGE_JSON.read_bytes())
    if PACKAGE_LOCK.exists():
        hasher.update(PACKAGE_LOCK.read_bytes())
    return hasher.hexdigest()


def find_npm_bin() -> str:
    """Locate npm executable."""
    npm_cmd = "npm.cmd" if IS_WINDOWS else "npm"
    which_npm = shutil.which(npm_cmd) or shutil.which("npm")
    if not which_npm:
        if IS_WINDOWS:
            for path in [
                Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "nodejs" / "npm.cmd",
                Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "node" / "npm.cmd",
            ]:
                if path.exists():
                    return str(path)
        return npm_cmd
    return which_npm


def get_vite_bin_path() -> Optional[Path]:
    """Check for Vite binary in node_modules/.bin/."""
    candidates = ["vite.cmd", "vite.ps1", "vite.exe", "vite"] if IS_WINDOWS else ["vite"]
    for c in candidates:
        target = BIN_DIR / c
        if target.exists():
            return target
    return None


def is_frontend_healthy() -> Tuple[bool, str]:
    """Verify that frontend node_modules is installed, binary links exist,

    and package files match the stamp file.
    """
    if not FRONTEND_DIR.exists() or not PACKAGE_JSON.exists():
        return False, "frontend directory or package.json missing"

    if not NODE_MODULES.exists():
        return False, "node_modules does not exist"

    vite_bin = get_vite_bin_path()
    if not vite_bin:
        return False, "Vite executable missing from node_modules/.bin"

    if not STAMP_FILE.exists():
        return False, "frontend package hash stamp missing"

    current_hash = compute_package_hash()
    try:
        cached_hash = STAMP_FILE.read_text(encoding="utf-8").strip()
        if cached_hash != current_hash:
            return False, "package.json / lockfile drifted across git branch switch"
    except Exception:
        return False, "failed to read package hash stamp"

    return True, "frontend packages and binaries verified"


def clean_vite_cache() -> None:
    """Remove .vite and .vite-temp pre-bundling caches."""
    removed = []
    candidates = [VITE_CACHE, VITE_TEMP]
    if NODE_MODULES.exists():
        try:
            for item in NODE_MODULES.iterdir():
                if item.name.startswith(".vite") and item not in candidates:
                    candidates.append(item)
        except Exception:
            pass

    for p in candidates:
        if p.exists():
            for _ in range(3):
                try:
                    if p.is_dir():
                        shutil.rmtree(p)
                    else:
                        p.unlink()
                    removed.append(p.name)
                    break
                except Exception:
                    time.sleep(0.3)

    if removed:
        log_success(f"Purged Vite cache artifacts: {', '.join(removed)}")
    else:
        log("No stale Vite cache artifacts detected.")


def free_port(port: int = DEFAULT_PORT) -> None:
    """Kill any zombie Node process listening on the given port."""
    try:
        if IS_WINDOWS:
            cmd = f'netstat -ano -p tcp | findstr /R ":{port} .*LISTENING"'
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if res.returncode == 0 and res.stdout.strip():
                pids = set()
                for line in res.stdout.strip().splitlines():
                    parts = line.strip().split()
                    if parts and parts[-1].isdigit():
                        pids.add(int(parts[-1]))
                for pid in pids:
                    if pid > 4:
                        log_warn(f"Releasing port {port} occupied by zombie process PID {pid}...")
                        subprocess.run(f"taskkill /F /PID {pid}", shell=True, capture_output=True)
        else:
            res = subprocess.run(["lsof", "-ti", f":{port}"], capture_output=True, text=True)
            if res.returncode == 0 and res.stdout.strip():
                for line in res.stdout.strip().splitlines():
                    pid = line.strip()
                    if pid.isdigit() and int(pid) > 1:
                        log_warn(f"Releasing port {port} occupied by PID {pid}...")
                        subprocess.run(["kill", "-9", pid], capture_output=True)
    except Exception as e:
        log(f"Port check on :{port} encountered non-critical error: {e}")


def write_stamp_file() -> None:
    """Write current package hash to stamp file."""
    try:
        current_hash = compute_package_hash()
        STAMP_FILE.write_text(current_hash, encoding="utf-8")
    except Exception as e:
        log_warn(f"Could not write frontend stamp file: {e}")


def install_dependencies(deep_clean: bool = False) -> bool:
    """Run npm install to restore binaries and sync packages."""
    clean_vite_cache()
    free_port(DEFAULT_PORT)

    if deep_clean and NODE_MODULES.exists():
        log("Performing deep clean of frontend node_modules...")
        for _ in range(3):
            try:
                shutil.rmtree(NODE_MODULES)
                break
            except Exception as e:
                log_warn(f"Retrying node_modules deletion: {e}")
                time.sleep(0.5)

    npm_bin = find_npm_bin()
    log(f"Running npm install in {FRONTEND_DIR}...")
    try:
        env = dict(os.environ)
        if "CREDO_API_PORT" not in env:
            env["CREDO_API_PORT"] = os.environ.get("CREDO_PORT", "8000")

        proc = subprocess.run(
            [npm_bin, "install"],
            cwd=str(FRONTEND_DIR),
            shell=IS_WINDOWS,
            env=env,
            check=False,
        )
        if proc.returncode == 0:
            write_stamp_file()
            log_success("Frontend dependencies successfully installed and verified.")
            return True
        else:
            log_error(f"npm install failed with exit code {proc.returncode}")
            return False
    except Exception as e:
        log_error(f"Failed to execute npm install: {e}")
        return False


def launch_vite_supervised(open_browser: bool = True, extra_args: Optional[list] = None) -> int:
    """Launch Vite dev server with automated failure interception and tiered recovery."""
    npm_bin = find_npm_bin()
    base_args = [npm_bin, "run", "dev", "--"]
    if open_browser:
        base_args.append("--open")
    if extra_args:
        base_args.extend(extra_args)

    env = dict(os.environ)
    if "CREDO_API_PORT" not in env:
        env["CREDO_API_PORT"] = os.environ.get("CREDO_PORT", "8000")

    max_tiers = 3
    for attempt in range(1, max_tiers + 1):
        clean_vite_cache()
        cmd_args = list(base_args)
        if attempt == 2 and "--force" not in cmd_args:
            cmd_args.append("--force")

        log_success(f"Starting Vite dev server (attempt {attempt}/{max_tiers})...")
        t_start = time.time()
        try:
            proc = subprocess.run(
                cmd_args,
                cwd=str(FRONTEND_DIR),
                shell=IS_WINDOWS,
                env=env,
            )
            duration = time.time() - t_start
            exit_code = proc.returncode

            is_sigint = exit_code in (0, 130, -1073741510, 3221225786)
            if is_sigint or duration >= 10.0:
                return 0 if is_sigint else exit_code

            log_error(f"Vite crashed on startup (exit code {exit_code}) after {duration:.1f}s.")

            if attempt == 1:
                print(
                    "\n  [!] Initiating Tier 1 Auto-Repair: clearing Vite cache & resetting port..."
                )
                clean_vite_cache()
                free_port(DEFAULT_PORT)
                time.sleep(1)
            elif attempt == 2:
                print(
                    "\n  [!] Initiating Tier 2 Auto-Repair: re-syncing npm packages & CLI binaries..."
                )
                if not install_dependencies(deep_clean=False):
                    print("  [-] Tier 2 dependency sync was unsuccessful.")
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n  [*] Credo launcher stopped by user.")
            return 0
        except Exception as e:
            log_error(f"Exception during Vite execution: {e}")

    print("\n" + "=" * 72)
    print("  [-] FATAL: Vite failed to launch after all automated self-repair tiers.")
    print("  [-] Recommendations:")
    print("      1. Run deep repair: python scripts/repair_frontend.py --deep-repair")
    print("      2. Ensure Node.js 20+ and npm are up to date.")
    print("=" * 72 + "\n")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Credo Frontend Auto-Repair and Health Utility")
    parser.add_argument(
        "--check", action="store_true", help="Check if frontend dependencies are intact and synced"
    )
    parser.add_argument(
        "--clean-cache", action="store_true", help="Clear Vite optimizer cache and free port"
    )
    parser.add_argument(
        "--repair", action="store_true", help="Run standard repair (cache clean + npm install)"
    )
    parser.add_argument(
        "--deep-repair",
        action="store_true",
        help="Run deep repair (remove node_modules + fresh install)",
    )
    parser.add_argument(
        "--write-stamp", action="store_true", help="Update the package hash stamp file"
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch Vite dev server with automated crash supervision",
    )
    parser.add_argument(
        "--no-open", action="store_true", help="Do not automatically open browser on startup"
    )

    args = parser.parse_args()

    if args.check:
        healthy, reason = is_frontend_healthy()
        if healthy:
            log_success(f"Frontend health check: {reason}")
            return 0
        else:
            log_warn(f"Frontend health check: unhealthy ({reason})")
            return 1

    if args.clean_cache:
        clean_vite_cache()
        free_port(DEFAULT_PORT)
        return 0

    if args.repair:
        success = install_dependencies(deep_clean=False)
        return 0 if success else 1

    if args.deep_repair:
        success = install_dependencies(deep_clean=True)
        return 0 if success else 1

    if args.write_stamp:
        write_stamp_file()
        log_success(f"Updated hash stamp: {compute_package_hash()[:12]}")
        return 0

    if args.launch:
        return launch_vite_supervised(open_browser=not args.no_open)

    healthy, reason = is_frontend_healthy()
    if healthy:
        log_success(f"Frontend dependencies ready: {reason}")
        return 0
    else:
        log_warn(f"Detected issue: {reason}")
        print("  [*] Automatically repairing frontend dependencies...")
        success = install_dependencies(deep_clean=False)
        return 0 if success else 1


if __name__ == "__main__":
    try:
        from credo.banner import print_banner
        print_banner()
    except Exception:
        pass
    sys.exit(main())
