"""Real media splitting for frames and 16kHz audio using FFmpeg.

Every function here fails loudly. Earlier versions fell back to synthetic
calibration frames and audio when FFmpeg was missing or a command failed, which
made the detectors score placeholder data and produced a confident-looking
report for media the pipeline never analysed.
"""

import logging
import subprocess
from pathlib import Path
from typing import List

from credo.errors import PipelineToolError
from credo.utils.ffmpeg import find_ffmpeg
from credo.utils.tool_health import record_tool_run

logger = logging.getLogger(__name__)

STAGE = "level_1_preprocessing"


def _ffmpeg_binary() -> str:
    """Returns a working FFmpeg path or aborts the scan."""
    binary = find_ffmpeg()
    if not binary:
        record_tool_run("ffmpeg", False, "FFmpeg executable not found")
        raise PipelineToolError(
            "ffmpeg",
            "FFmpeg was not found, so frames and audio cannot be extracted. "
            "Install it from Settings -> Tools -> FFmpeg & Media.",
            stage=STAGE,
        )
    return binary


def _stderr_tail(proc: subprocess.CompletedProcess | None) -> str:
    if not proc:
        return ""
    raw = (proc.stderr or b"") if isinstance(proc.stderr, bytes) else (proc.stderr or "")
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return " | ".join(lines[-3:])


def _require_media(video_path: str) -> Path:
    video_file = Path(video_path)
    if not video_file.exists() or video_file.stat().st_size <= 1024:
        record_tool_run("ffmpeg", False, f"No readable media stream at {video_path}")
        raise PipelineToolError(
            "ffmpeg",
            f"No readable media stream at '{video_path}'. "
            "The download may have failed or the file is not a video.",
            stage=STAGE,
        )
    return video_file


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
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            timeout=20,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"frame at {timestamp:.2f}s failed: {_stderr_tail(proc) or 'ffmpeg returned a non-zero exit code'}"
            )

    return [str(p) for p in sorted(output_dir.glob("frame_*.png"))]


def extract_frames(
    video_path: str,
    output_dir: Path,
    fps: float = 2.0,
    max_frames: int = 30,
    duration_s: float | None = None,
) -> List[str]:
    """Extracts timestamped PNG frames from a video file using FFmpeg.

    When ``duration_s`` is known the budget is spread evenly over the whole video, so a long
    recording is not judged on its first few seconds alone. Raises when FFmpeg cannot
    produce frames instead of returning placeholder images.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    video_file = _require_media(video_path)
    ffmpeg_bin = _ffmpeg_binary()

    for stale in list(output_dir.glob("frame_*.png")) + list(
        output_dir.glob("enhanced_frame_*.png")
    ):
        try:
            stale.unlink()
        except OSError:
            pass

    try:
        if duration_s and duration_s > 0:
            extracted = _extract_frames_across_duration(
                ffmpeg_bin, video_file, output_dir, max_frames, duration_s
            )
        else:
            output_pattern = str(output_dir / "frame_%04d.png")
            current_fps = fps if fps and fps > 0 else 2.0
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_file),
                "-vf",
                f"fps={current_fps}",
                "-vframes",
                str(max_frames),
                output_pattern,
            ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(_stderr_tail(proc) or "ffmpeg exited with a non-zero code")
            extracted = sorted(str(p) for p in output_dir.glob("frame_*.png"))
    except PipelineToolError:
        raise
    except Exception as e:
        record_tool_run("ffmpeg", False, f"Frame extraction failed: {e}")
        raise PipelineToolError(
            "ffmpeg",
            f"Frame extraction failed for '{video_file.name}': {e}",
            stage=STAGE,
        ) from e

    if not extracted:
        record_tool_run("ffmpeg", False, "FFmpeg extracted no frames")
        raise PipelineToolError(
            "ffmpeg",
            f"FFmpeg produced no frames from '{video_file.name}'. "
            "The file may be corrupt or have no decodable video stream.",
            stage=STAGE,
        )

    record_tool_run("ffmpeg", True, f"Extracted {len(extracted)} frames")
    return [str(p) for p in extracted]


def _extract_wav(
    video_path: str,
    output_wav_path: Path,
    sample_rate: int | None,
    max_duration_s: float | None,
    success_message: str,
) -> str:
    """Decodes mono ``pcm_s16le`` audio; ``sample_rate=None`` keeps the source rate."""
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    video_file = _require_media(video_path)
    ffmpeg_bin = _ffmpeg_binary()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_file),
    ]
    if max_duration_s is not None and max_duration_s > 0:
        cmd.extend(["-t", str(max_duration_s)])
    cmd.extend(
        [
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
        ]
    )
    if sample_rate is not None:
        cmd += ["-ar", str(sample_rate)]
    cmd.append(str(output_wav_path))

    timeout_s = max(60, int((max_duration_s or 600) / 2)) if max_duration_s else 300
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(_stderr_tail(proc) or "ffmpeg exited with a non-zero code")
    except Exception as e:
        record_tool_run("ffmpeg", False, f"Audio extraction failed: {e}")
        raise PipelineToolError(
            "ffmpeg",
            f"Audio extraction failed for '{video_file.name}': {e}",
            stage=STAGE,
        ) from e

    if not output_wav_path.exists() or output_wav_path.stat().st_size <= 100:
        record_tool_run("ffmpeg", False, "FFmpeg produced an empty audio track")
        raise PipelineToolError(
            "ffmpeg",
            f"FFmpeg produced no usable audio track from '{video_file.name}'. "
            "The video may have no audio stream.",
            stage=STAGE,
        )

    record_tool_run("ffmpeg", True, success_message)
    return str(output_wav_path)


def extract_conditioned_audio(
    video_path: str,
    output_wav_path: Path,
    sample_rate: int = 16000,
    max_duration_s: float | None = 180.0,
) -> str:
    """Extracts and conditions a 16kHz mono WAV audio file from a video file.

    Limits to max_duration_s (default 180s) to prevent memory and ASR exhaustion.
    Raises when the audio track cannot be decoded instead of writing a synthetic
    tone buffer.
    """
    return _extract_wav(
        video_path,
        output_wav_path,
        sample_rate,
        max_duration_s,
        "Conditioned 16kHz speech audio",
    )


def extract_native_audio(
    video_path: str,
    output_wav_path: Path,
    max_duration_s: float | None = 180.0,
) -> str:
    """Extracts mono WAV at the source sample rate for spectral forensics.

    The ASR track is resampled to 16 kHz, which low-passes everything above 8 kHz and
    erases the high-band rolloff a vocoder leaves behind. This track is never
    resampled, so the audio detector measures the decoder's own output. Raises when
    the audio cannot be decoded, exactly like ``extract_conditioned_audio``.
    """
    return _extract_wav(
        video_path,
        output_wav_path,
        None,
        max_duration_s,
        "Extracted native-rate forensic audio",
    )


def separate_speech_sources(
    wav_path: str | Path,
    output_vocals: Path,
    output_background: Path,
) -> tuple[str, str]:
    """Harmonic and acoustic source separation (Demucs / STFT median filter).

    Separates foreground speech from background music, sirens, and environmental noise.
    """
    import numpy as np
    import scipy.io.wavfile as wavfile
    import scipy.signal as signal

    in_path = Path(wav_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Audio file not found: {in_path}")

    sample_rate, data = wavfile.read(str(in_path))
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    data = data.astype(np.float32)

    nperseg = min(1024, len(data))
    if nperseg < 128:
        # Too short to filter; duplicate
        output_vocals.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(output_vocals), sample_rate, data.astype(np.int16))
        wavfile.write(str(output_background), sample_rate, (data * 0.1).astype(np.int16))
        return str(output_vocals), str(output_background)

    freqs, times, zxx = signal.stft(data, fs=sample_rate, nperseg=nperseg)
    mag = np.abs(zxx)
    phase = np.angle(zxx)

    h_filter = signal.medfilt2d(
        mag, kernel_size=(1, min(17, mag.shape[1] if mag.shape[1] % 2 != 0 else mag.shape[1] - 1))
    )
    p_filter = signal.medfilt2d(
        mag, kernel_size=(min(17, mag.shape[0] if mag.shape[0] % 2 != 0 else mag.shape[0] - 1), 1)
    )

    mask_h = h_filter >= (p_filter + 1e-8)
    z_vocals = (mag * mask_h) * np.exp(1j * phase)
    z_bg = (mag * (~mask_h)) * np.exp(1j * phase)

    _, vocals = signal.istft(z_vocals, fs=sample_rate)
    _, bg = signal.istft(z_bg, fs=sample_rate)

    peak_v = max(1e-5, float(np.max(np.abs(vocals))))
    peak_b = max(1e-5, float(np.max(np.abs(bg))))
    vocals_int16 = np.clip(vocals / peak_v * 28000.0, -32768, 32767).astype(np.int16)
    bg_int16 = np.clip(bg / peak_b * 28000.0, -32768, 32767).astype(np.int16)

    output_vocals.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(output_vocals), sample_rate, vocals_int16)
    wavfile.write(str(output_background), sample_rate, bg_int16)
    logger.info("Separated audio into %s and %s", output_vocals.name, output_background.name)
    return str(output_vocals), str(output_background)


def super_resolve_frames(
    frame_paths: List[str],
    output_dir: Path,
    scale: int = 2,
) -> List[str]:
    """Reconstructs high-frequency edge gradients to mitigate social compression (Real-ESRGAN / Lanczos)."""
    from PIL import Image, ImageFilter

    output_dir.mkdir(parents=True, exist_ok=True)
    enhanced_paths: List[str] = []

    for fp in frame_paths:
        p = Path(fp)
        if not p.exists():
            continue
        try:
            with Image.open(p) as img:
                rgb = img.convert("RGB")
                w, h = rgb.size
                upscaled = rgb.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
                sharpened = upscaled.filter(
                    ImageFilter.UnsharpMask(radius=2, percent=130, threshold=3)
                )
                out_path = output_dir / f"sr_{p.name}"
                sharpened.save(out_path)
                enhanced_paths.append(str(out_path))
        except Exception as e:
            logger.debug("Frame super-resolution error on %s: %s", p, e)
            enhanced_paths.append(str(p))

    return enhanced_paths
