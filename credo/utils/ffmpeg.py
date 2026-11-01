"""FFmpeg and FFprobe system discovery, verification, and environment path injection."""

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_RESOLVED_FFMPEG: Optional[str] = None
_RESOLVED_FFPROBE: Optional[str] = None


def reset_ffmpeg_cache() -> None:
    """Clears cached executable paths to force re-evaluation."""
    global _RESOLVED_FFMPEG, _RESOLVED_FFPROBE
    _RESOLVED_FFMPEG = None
    _RESOLVED_FFPROBE = None


def _resolve_binary_from_input(raw_path: str, binary_name: str) -> Optional[str]:
    """Resolves an executable file whether raw_path is a direct file or a directory."""
    p = Path(raw_path).expanduser()
    if p.is_file():
        return str(p.resolve())
    if p.is_dir():
        exe_name = f"{binary_name}.exe" if os.name == "nt" else binary_name
        child = p / exe_name
        if child.is_file():
            return str(child.resolve())
        # Check subfolder 'bin' if user supplied top-level install folder
        child_bin = p / "bin" / exe_name
        if child_bin.is_file():
            return str(child_bin.resolve())
    return None


def find_ffmpeg() -> Optional[str]:
    """Locates the FFmpeg executable across custom settings, portable dirs, PATH, and standard paths."""
    global _RESOLVED_FFMPEG
    if _RESOLVED_FFMPEG and Path(_RESOLVED_FFMPEG).is_file():
        return _RESOLVED_FFMPEG

    from credo.config import settings

    # 1. Custom path configured in settings
    custom_path = getattr(settings, "ffmpeg_path", None)
    if custom_path:
        resolved_custom = _resolve_binary_from_input(custom_path, "ffmpeg")
        if resolved_custom:
            _RESOLVED_FFMPEG = resolved_custom
            _inject_dir(Path(_RESOLVED_FFMPEG).parent)
            return _RESOLVED_FFMPEG

    # 2. Project-local portable tools directory (.tools/ffmpeg/bin)
    repo_root = Path(__file__).resolve().parent.parent.parent
    portable_candidates = [
        repo_root / ".tools" / "ffmpeg" / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"),
        repo_root / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Credo" / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe",
    ]
    for candidate in portable_candidates:
        if candidate.is_file():
            _RESOLVED_FFMPEG = str(candidate.resolve())
            _inject_dir(candidate.parent)
            logger.info(f"Discovered portable FFmpeg at: {_RESOLVED_FFMPEG}")
            return _RESOLVED_FFMPEG

    # 3. System PATH
    cmd = shutil.which("ffmpeg")
    if cmd:
        _RESOLVED_FFMPEG = cmd
        return _RESOLVED_FFMPEG

    # 4. Standard system discovery paths
    candidates = [
        r"C:\Program Files\Jellyfin\Server\ffmpeg.exe",
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        os.path.expanduser(r"~\scoop\shims\ffmpeg.exe"),
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/opt/homebrew/bin/ffmpeg",
    ]

    for candidate in candidates:
        cand_path = Path(candidate)
        if cand_path.is_file():
            _RESOLVED_FFMPEG = str(cand_path.resolve())
            _inject_dir(cand_path.parent)
            logger.info(f"Discovered FFmpeg at: {_RESOLVED_FFMPEG}")
            return _RESOLVED_FFMPEG

    return None


def find_ffprobe() -> Optional[str]:
    """Locates the FFprobe executable across PATH, settings, and standard installation paths."""
    global _RESOLVED_FFPROBE
    if _RESOLVED_FFPROBE and Path(_RESOLVED_FFPROBE).is_file():
        return _RESOLVED_FFPROBE

    cmd = shutil.which("ffprobe")
    if cmd:
        _RESOLVED_FFPROBE = cmd
        return _RESOLVED_FFPROBE

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        sibling = Path(ffmpeg).parent / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            _RESOLVED_FFPROBE = str(sibling.resolve())
            return _RESOLVED_FFPROBE

    return None


def _inject_dir(directory: Path) -> None:
    """Prepends directory to PATH if not already present."""
    dir_str = str(directory)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if dir_str not in path_entries:
        os.environ["PATH"] = dir_str + os.pathsep + os.environ.get("PATH", "")


def ensure_ffmpeg_in_path() -> Optional[str]:
    """Ensures FFmpeg is located and available in the process environment PATH."""
    return find_ffmpeg()


def get_ffmpeg_version(binary_path: Optional[str] = None) -> Optional[str]:
    """Runs `<binary> -version` and parses the main version header string."""
    bin_to_run = binary_path or find_ffmpeg()
    if not bin_to_run or not Path(bin_to_run).is_file():
        return None

    try:
        proc = subprocess.run(
            [bin_to_run, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout:
            first_line = proc.stdout.splitlines()[0]
            # e.g., "ffmpeg version 7.1-essentials_build-www.gyan.dev Copyright ..."
            match = re.search(r"ffmpeg version\s+([^\s]+)", first_line, re.IGNORECASE)
            return match.group(1) if match else first_line.strip()
    except Exception as e:
        logger.debug(f"Failed to query FFmpeg version: {e}")

    return None


def test_ffmpeg_path(candidate_path: str) -> Tuple[bool, Optional[str], str]:
    """Validates an explicit path or folder candidate.

    Returns:
        (is_valid, resolved_file_path, version_or_error_message)
    """
    resolved = _resolve_binary_from_input(candidate_path, "ffmpeg")
    if not resolved:
        return False, None, f"No ffmpeg executable found at or within '{candidate_path}'."

    version = get_ffmpeg_version(resolved)
    if version:
        return True, resolved, version

    return False, resolved, f"Executable found at '{resolved}', but failed to execute or return version."


def get_ffmpeg_telemetry() -> Dict[str, Any]:
    """Assembles comprehensive telemetry describing the state of FFmpeg & FFprobe."""
    from credo.config import settings

    custom_cfg = getattr(settings, "ffmpeg_path", None)
    active_path = find_ffmpeg()
    ffprobe_path = find_ffprobe()
    version = get_ffmpeg_version(active_path) if active_path else None

    source = "missing"
    if active_path:
        if custom_cfg and Path(custom_cfg).resolve() == Path(active_path).resolve():
            source = "custom_path"
        elif ".tools" in active_path:
            source = "portable_local"
        elif shutil.which("ffmpeg") == active_path:
            source = "system_path"
        else:
            source = "auto_discovered"

    return {
        "name": "FFmpeg & FFprobe",
        "available": active_path is not None,
        "version": version,
        "path": active_path,
        "ffprobe_path": ffprobe_path,
        "is_custom": bool(custom_cfg),
        "configured_path": custom_cfg,
        "source": source,
        "capabilities": [
            "Video Demuxing (MP4, MKV, WebM, MOV)",
            "Accurate Timestamped Frame Extraction",
            "16kHz Audio Resampling (Mono WAV)",
            "High-Resolution STFT Spectrogram Generation",
            "Stream Metadata & Codec Probing",
        ],
    }
