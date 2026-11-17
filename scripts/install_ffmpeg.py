#!/usr/bin/env python3
"""Automated portable FFmpeg and FFprobe installer for Credo.

Downloads, extracts, verifies, and registers a portable FFmpeg build in
`<repo_root>/.tools/ffmpeg/bin/` without requiring administrative privileges
or system package managers.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / ".tools" / "ffmpeg"
BIN_DIR = TOOLS_DIR / "bin"
DATA_SETTINGS_DIR = REPO_ROOT / "data" / "settings"

# Pre-built portable releases (static / standalone)
DOWNLOAD_URLS = {
    "windows": [
        # Gyan.dev official Windows release essentials build
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
        # GitHub mirror from GyanD
        "https://github.com/GyanD/codexffmpeg/releases/download/7.1/ffmpeg-7.1-essentials_build.zip",
    ],
    "linux": [
        # John Van Sickle's static release builds (x86_64)
        "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz",
    ],
    "darwin": [
        # macOS static builds (Evermeet / osx-64)
        "https://evermeet.cx/ffmpeg/getrelease/zip",
    ],
}


def log(msg: str) -> None:
    print(f"[*] {msg}", flush=True)


def log_success(msg: str) -> None:
    print(f"[+] {msg}", flush=True)


def log_error(msg: str) -> None:
    print(f"[-] ERROR: {msg}", file=sys.stderr, flush=True)


def detect_platform() -> str:
    system = platform.system().lower()
    if system == "windows" or "cygwin" in system or "msys" in system:
        return "windows"
    if system == "darwin":
        return "darwin"
    return "linux"


def get_binary_names(plat: str) -> Tuple[str, str]:
    if plat == "windows":
        return "ffmpeg.exe", "ffprobe.exe"
    return "ffmpeg", "ffprobe"


def check_existing_binary() -> Optional[Path]:
    plat = detect_platform()
    ffmpeg_name, _ = get_binary_names(plat)
    local_bin = BIN_DIR / ffmpeg_name
    if local_bin.is_file() and os.access(str(local_bin), os.X_OK):
        return local_bin

    try:
        from credo.utils.ffmpeg import find_ffmpeg
        discovered = find_ffmpeg()
        if discovered and Path(discovered).is_file():
            return Path(discovered)
    except Exception:
        pass

    return None


def download_with_progress(url: str, dest_path: Path) -> bool:
    log(f"Downloading FFmpeg from:\n    {url}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Credo-Installer/1.0 (Python urllib)"},
        )
        with urllib.request.urlopen(req, timeout=60) as response, open(dest_path, "wb") as out_file:
            total_size = response.getheader("Content-Length")
            total_bytes = int(total_size) if total_size and total_size.isdigit() else 0
            downloaded = 0
            block_size = 65536
            last_percent = -1

            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                out_file.write(buffer)
                downloaded += len(buffer)
                if total_bytes > 0:
                    percent = int((downloaded / total_bytes) * 100)
                    if percent != last_percent and percent % 5 == 0:
                        mb_done = downloaded / (1024 * 1024)
                        mb_total = total_bytes / (1024 * 1024)
                        print(
                            f"    -> {percent}% ({mb_done:.1f} MB / {mb_total:.1f} MB)",
                            end="\r",
                            flush=True,
                        )
                        last_percent = percent
            print("", flush=True)
        return True
    except Exception as e:
        log_error(f"Download failed from {url}: {e}")
        if dest_path.exists():
            try:
                dest_path.unlink()
            except OSError:
                pass
        return False


def extract_archive(archive_path: Path, extract_dir: Path) -> bool:
    log(f"Extracting archive ({archive_path.name})...")
    extract_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.name.lower()

    try:
        if suffix.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as z:
                z.extractall(extract_dir)
            return True
        elif suffix.endswith(".tar.xz") or suffix.endswith(".tar.gz") or suffix.endswith(".tgz"):
            with tarfile.open(archive_path, "r:*") as t:
                t.extractall(extract_dir)
            return True
        else:
            log_error(f"Unsupported archive format: {archive_path.name}")
            return False
    except Exception as e:
        log_error(f"Failed to extract archive: {e}")
        return False


def find_and_relocate_binaries(
    extract_dir: Path, plat: str
) -> Tuple[Optional[Path], Optional[Path]]:
    ffmpeg_name, ffprobe_name = get_binary_names(plat)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    found_ffmpeg: Optional[Path] = None
    found_ffprobe: Optional[Path] = None

    for root, _, files in os.walk(extract_dir):
        for f in files:
            if f.lower() == ffmpeg_name.lower() and not found_ffmpeg:
                src = Path(root) / f
                dest = BIN_DIR / ffmpeg_name
                shutil.copy2(src, dest)
                try:
                    dest.chmod(0o755)
                except OSError:
                    pass
                found_ffmpeg = dest
            elif f.lower() == ffprobe_name.lower() and not found_ffprobe:
                src = Path(root) / f
                dest = BIN_DIR / ffprobe_name
                shutil.copy2(src, dest)
                try:
                    dest.chmod(0o755)
                except OSError:
                    pass
                found_ffprobe = dest

    return found_ffmpeg, found_ffprobe


def verify_installation(ffmpeg_bin: Path) -> Tuple[bool, str]:
    try:
        result = subprocess.run(
            [str(ffmpeg_bin), "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            first_line = (
                result.stdout.splitlines()[0] if result.stdout else "ffmpeg version unknown"
            )
            return True, first_line.strip()
        return False, f"Process exited with code {result.returncode}"
    except Exception as e:
        return False, str(e)


def persist_settings(ffmpeg_bin: Path, ffprobe_bin: Optional[Path] = None) -> None:
    DATA_SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    tools_file = DATA_SETTINGS_DIR / "tools.json"

    data = {}
    if tools_file.exists():
        try:
            with open(tools_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}

    data["ffmpeg_path"] = str(ffmpeg_bin.resolve())
    if ffprobe_bin:
        data["ffprobe_path"] = str(ffprobe_bin.resolve())
    data["ffmpeg_source"] = "portable_installer"

    tmp_file = tools_file.with_suffix(".json.tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_file, tools_file)
    log_success(f"Persisted FFmpeg configuration to: {tools_file}")


def install(force: bool = False) -> int:
    plat = detect_platform()
    log(f"Detected platform: {plat} ({platform.machine()})")

    if not force:
        existing = check_existing_binary()
        if existing:
            ok, ver = verify_installation(existing)
            if ok:
                log_success(f"FFmpeg is already installed at: {existing}")
                log_success(f"Version: {ver}")
                sibling_probe = existing.parent / get_binary_names(plat)[1]
                probe_to_persist = sibling_probe if sibling_probe.is_file() else (BIN_DIR / get_binary_names(plat)[1])
                persist_settings(existing, probe_to_persist if probe_to_persist.is_file() else None)
                return 0

    urls = DOWNLOAD_URLS.get(plat, [])
    if not urls:
        log_error(f"No automated download source configured for platform: {plat}")
        return 1

    temp_dir = TOOLS_DIR / "_temp_install"
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    downloaded = False
    download_archive: Optional[Path] = None

    for url in urls:
        ext = (
            ".zip"
            if ".zip" in url.lower()
            else (".tar.xz" if ".tar.xz" in url.lower() else ".tar.gz")
        )
        archive_path = temp_dir / f"ffmpeg_archive{ext}"
        if download_with_progress(url, archive_path):
            downloaded = True
            download_archive = archive_path
            break

    if not downloaded or not download_archive or not download_archive.exists():
        log_error("Could not download FFmpeg from any configured mirror.")
        shutil.rmtree(temp_dir, ignore_errors=True)
        return 1

    extract_dir = temp_dir / "extracted"
    if not extract_archive(download_archive, extract_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
        return 1

    ffmpeg_bin, ffprobe_bin = find_and_relocate_binaries(extract_dir, plat)

    # Clean up temporary archive and extraction workspace
    shutil.rmtree(temp_dir, ignore_errors=True)

    if not ffmpeg_bin or not ffmpeg_bin.exists():
        log_error("Failed to find FFmpeg executable inside downloaded archive.")
        return 1

    ok, ver_info = verify_installation(ffmpeg_bin)
    if not ok:
        log_error(f"FFmpeg binary verification failed: {ver_info}")
        return 1

    log_success(f"Installed FFmpeg successfully: {ffmpeg_bin}")
    if ffprobe_bin and ffprobe_bin.exists():
        log_success(f"Installed FFprobe successfully: {ffprobe_bin}")
    log_success(f"Verified: {ver_info}")

    persist_settings(ffmpeg_bin, ffprobe_bin)
    return 0


def main() -> int:
    force = "--force" in sys.argv or "-f" in sys.argv
    check = "--check" in sys.argv or "-c" in sys.argv

    if check:
        existing = check_existing_binary()
        if existing:
            ok, ver = verify_installation(existing)
            if ok:
                print(f"installed: {existing} ({ver})")
                return 0
        print("not_installed")
        return 1

    return install(force=force)


if __name__ == "__main__":
    try:
        from credo.banner import print_banner
        print_banner()
    except Exception:
        pass
    sys.exit(main())
