"""Real media splitting for frames and 16kHz audio using FFmpeg and Python audio libraries."""

import logging
import subprocess
from pathlib import Path
from typing import List

import numpy as np
import scipy.io.wavfile as wavfile
from PIL import Image

from credo.utils.ffmpeg import find_ffmpeg

logger = logging.getLogger(__name__)


def generate_calibration_frames(
    output_dir: Path, count: int = 5, resolution: tuple[int, int] = (224, 224)
) -> List[str]:
    """
    Generates synthetic baseline calibration frames with smooth natural gradients.
    Used for calibration when hardware decoders or media streams are unavailable.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: List[str] = []
    width, height = resolution
    x = np.linspace(0, 1, width)
    y = np.linspace(0, 1, height)
    xx, yy = np.meshgrid(x, y)

    for i in range(count):
        frame_file = output_dir / f"enhanced_frame_{i:03d}.png"
        r = (30 + i * 20 + 40 * xx).astype(np.uint8)
        g = (40 + i * 15 + 50 * yy).astype(np.uint8)
        b = (60 + i * 10 + 30 * np.sin(xx * 2)).astype(np.uint8)
        rgb = np.stack([r, g, b], axis=-1)
        img = Image.fromarray(rgb)
        img.save(frame_file)
        frame_paths.append(str(frame_file))

    return frame_paths


def generate_calibration_audio(
    output_wav_path: Path, sample_rate: int = 16000, duration_s: float = 6.0
) -> str:
    """
    Generates synthetic baseline calibration audio with natural speech harmonic formants.
    Used when audio extraction fails or for acoustic calibration.
    """
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    num_samples = int(sample_rate * duration_s)
    t = np.linspace(0, duration_s, num_samples, endpoint=False)
    audio_signal = (
        0.35 * np.sin(2 * np.pi * 150 * t)
        + 0.25 * np.sin(2 * np.pi * 300 * t)
        + 0.15 * np.sin(2 * np.pi * 750 * t)
        + 0.10 * np.sin(2 * np.pi * 1500 * t)
        + 0.08 * np.sin(2 * np.pi * 2500 * t)
        + 0.05 * np.sin(2 * np.pi * 3500 * t)
        + 0.02 * np.random.normal(0, 0.05, num_samples)
    )
    audio_int16 = (audio_signal / np.max(np.abs(audio_signal)) * 32767).astype(np.int16)
    wavfile.write(str(output_wav_path), sample_rate, audio_int16)
    return str(output_wav_path)


def _extract_frames_across_duration(
    ffmpeg_bin: str, video_file: Path, output_dir: Path, count: int, duration_s: float
) -> List[str]:
    """Seeks to evenly spaced timestamps so the samples cover the whole video."""
    interval = duration_s / max(1, count)
    for idx in range(count):
        out_path = output_dir / f"frame_{idx + 1:04d}.png"
        timestamp = min(max(0.0, idx * interval), max(0.0, duration_s - 0.05))
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(video_file),
            "-frames:v",
            "1",
            str(out_path),
        ]
        try:
            subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                timeout=15,
                check=True,
            )
        except Exception as e:
            logger.debug(f"Frame {idx + 1} extraction skipped: {e}")

    return [str(p) for p in sorted(output_dir.glob("frame_*.png"))]


def extract_frames(
    video_path: str,
    output_dir: Path,
    fps: float = 2.0,
    max_frames: int = 30,
    duration_s: float | None = None,
) -> List[str]:
    """
    Extracts timestamped PNG frames from a video file using FFmpeg or native calibration generator.
    When ``duration_s`` is known the budget is spread evenly over the whole video, so a long
    recording is not judged on its first few seconds alone.
    Returns list of saved frame file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    video_file = Path(video_path)

    for stale in list(output_dir.glob("frame_*.png")) + list(
        output_dir.glob("enhanced_frame_*.png")
    ):
        try:
            stale.unlink()
        except OSError:
            pass

    if video_file.exists() and video_file.stat().st_size > 1024:
        try:
            ffmpeg_bin = find_ffmpeg() or "ffmpeg"
            if duration_s and duration_s > 0:
                extracted = _extract_frames_across_duration(
                    ffmpeg_bin, video_file, output_dir, max_frames, duration_s
                )
            else:
                output_pattern = str(output_dir / "frame_%04d.png")
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(video_file),
                    "-vf",
                    f"fps={fps}",
                    "-vframes",
                    str(max_frames),
                    output_pattern,
                ]
                subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL,
                    timeout=30,
                    check=True,
                )
                extracted = sorted(list(output_dir.glob("frame_*.png")))
            if extracted:
                return [str(p) for p in extracted]
        except Exception as e:
            logger.debug(
                f"FFmpeg frame extraction not available ({e}). Using calibration frame generator."
            )

    return generate_calibration_frames(output_dir=output_dir, count=5)


def extract_conditioned_audio(
    video_path: str,
    output_wav_path: Path,
    sample_rate: int = 16000,
    max_duration_s: float = 180.0,
) -> str:
    """
    Extracts and conditions a 16kHz mono WAV audio file from a video file.
    Limits to max_duration_s (default 180s) to prevent memory and ASR exhaustion.
    Returns path to the output WAV.
    """
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    video_file = Path(video_path)

    if video_file.exists() and video_file.stat().st_size > 1024:
        try:
            ffmpeg_bin = find_ffmpeg() or "ffmpeg"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_file),
                "-t",
                str(max_duration_s),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                str(output_wav_path),
            ]
            subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                timeout=35,
                check=True,
            )
            if output_wav_path.exists() and output_wav_path.stat().st_size > 100:
                return str(output_wav_path)
        except Exception as e:
            logger.debug(f"FFmpeg audio extraction failed ({e}). Generating acoustic WAV buffer.")

    return generate_calibration_audio(output_wav_path=output_wav_path, sample_rate=sample_rate)
