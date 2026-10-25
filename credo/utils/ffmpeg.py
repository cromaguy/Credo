"""FFmpeg and FFprobe system discovery and environment path injection."""

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_RESOLVED_FFMPEG: Optional[str] = None
_RESOLVED_FFPROBE: Optional[str] = None


def find_ffmpeg() -> Optional[str]:
    """Locates the FFmpeg executable across PATH, settings, and standard installation paths."""
    global _RESOLVED_FFMPEG
    if _RESOLVED_FFMPEG and Path(_RESOLVED_FFMPEG).is_file():
        return _RESOLVED_FFMPEG

    from credo.config import settings

    custom_path = getattr(settings, "ffmpeg_path", None)
    if custom_path and Path(custom_path).is_file():
        _RESOLVED_FFMPEG = str(Path(custom_path).resolve())
        _inject_dir(Path(_RESOLVED_FFMPEG).parent)
        return _RESOLVED_FFMPEG

    cmd = shutil.which("ffmpeg")
    if cmd:
        _RESOLVED_FFMPEG = cmd
        return _RESOLVED_FFMPEG

    candidates = [
        r"C:\Program Files\Jellyfin\Server\ffmpeg.exe",
        r"C:\Program Files\Softdeluxe\Free Download Manager\ffmpeg.exe",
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
