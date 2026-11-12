"""Real spectrogram and frequency-domain feature extractor using SciPy and NumPy."""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
from PIL import Image

from credo.errors import PipelineToolError

logger = logging.getLogger(__name__)


def compute_stft_spectrogram(
    wav_path: str,
    n_fft: int = 1024,
    hop_length: int = 512,
    output_npy_path: Optional[str] = None,
    output_img_path: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """Computes a real STFT power spectrogram from a 16kHz WAV file.

    Fails instead of analysing a synthetic baseline signal: a spectrogram of
    invented audio would silently feed the audio detector an unrelated waveform.
    """
    wav_file = Path(wav_path)
    if not wav_file.exists() or wav_file.stat().st_size == 0:
        raise PipelineToolError(
            "spectrogram",
            f"No audio track available at '{wav_path}'.",
            stage="level_1_preprocessing",
        )

    try:
        sample_rate, audio_data = wavfile.read(str(wav_file))
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        audio_data = audio_data.astype(np.float32)
        max_val = np.max(np.abs(audio_data)) if audio_data.size else 0.0
        if max_val > 0:
            audio_data = audio_data / max_val
        elif audio_data.size == 0:
            raise ValueError("the audio track is empty")
    except Exception as e:
        raise PipelineToolError(
            "spectrogram",
            f"Could not decode '{wav_file.name}' for spectral analysis: {e}",
            stage="level_1_preprocessing",
        ) from e

    frequencies, times, zxx = signal.stft(
        audio_data, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length
    )
    power_spec = np.abs(zxx) ** 2
    log_spec = 10.0 * np.log10(np.maximum(power_spec, 1e-10))

    if output_npy_path:
        np.save(output_npy_path, log_spec)

    if output_img_path:
        norm_spec = log_spec - np.min(log_spec)
        max_spec = np.max(norm_spec)
        if max_spec > 0:
            norm_spec = (norm_spec / max_spec * 255).astype(np.uint8)
        else:
            norm_spec = np.zeros_like(log_spec, dtype=np.uint8)
        img = Image.fromarray(np.flipud(norm_spec))
        img.save(output_img_path)

    return log_spec, sample_rate
