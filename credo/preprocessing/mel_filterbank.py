"""128-band log-mel filterbank extraction for learned audio heads.

``spectrogram.py`` produces the STFT power view the heuristic detectors read.
Learned audio models (Mel-ResNet34, AASIST pre-processing) expect the mel-scale
convention they were trained with, so this module extracts a standard HTK-mel
filterbank and log-mel spectrogram at the ASR sample rate (16 kHz), matching
ASVspoof/Whisper preprocessing.

Nothing here applies model weights: the tensor is written to the content lake so a
future detector can load ``mel_filterbank_128.npy`` without re-decoding audio.
"""

import logging
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from credo.errors import PipelineToolError

logger = logging.getLogger(__name__)

STAGE = "level_1_preprocessing"

DEFAULT_N_MELS = 128
DEFAULT_N_FFT = 512
DEFAULT_HOP_LENGTH = 160
DEFAULT_FMIN_HZ = 20.0
DEFAULT_TOP_DB = 80.0
POWER_FLOOR = 1e-10


def hz_to_mel(freq_hz: float | np.ndarray) -> float | np.ndarray:
    """Converts Hz to the HTK mel scale used by ASVspoof-style front ends."""
    return 2595.0 * np.log10(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    """Inverse of :func:`hz_to_mel`."""
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_mels: int = DEFAULT_N_MELS,
    n_fft: int = DEFAULT_N_FFT,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float | None = None,
) -> np.ndarray:
    """Builds ``(n_mels, n_fft // 2 + 1)`` triangular HTK-mel filters.

    Filters peak at 1.0 and are unnormalised (the HTK default), so the log-mel
    values stay comparable with the reference toolkits a trained head would use.

    At 16 kHz with ``n_fft=512`` a bin is 31.25 Hz wide while the first mel band is
    ~14 Hz wide, so that band falls between bins and comes out empty; the other 127
    are representable. That is the same limitation librosa reports for this
    configuration, and a head must be trained on this exact layout, which is why the
    parameters are fixed defaults rather than per-call guesses.
    """
    nyquist = sample_rate / 2.0
    top = nyquist if fmax is None else float(fmax)
    if sample_rate <= 0 or n_mels <= 0 or n_fft <= 0:
        raise ValueError("sample_rate, n_mels and n_fft must all be positive.")
    if not 0.0 <= fmin < top <= nyquist:
        raise ValueError(
            f"Require 0 <= fmin < fmax <= Nyquist; got fmin={fmin}, fmax={top}, "
            f"Nyquist={nyquist}."
        )

    fft_freqs = np.linspace(0.0, nyquist, n_fft // 2 + 1)
    hz_points = np.asarray(
        mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(top), n_mels + 2)),
        dtype=np.float64,
    )

    filters = np.zeros((n_mels, fft_freqs.size), dtype=np.float32)
    for index in range(n_mels):
        lower, centre, upper = hz_points[index : index + 3]
        rising = (fft_freqs - lower) / max(centre - lower, POWER_FLOOR)
        falling = (upper - fft_freqs) / max(upper - centre, POWER_FLOOR)
        filters[index] = np.clip(np.minimum(rising, falling), 0.0, None)
    return filters


def mel_band_centres_hz(
    sample_rate: int,
    n_mels: int = DEFAULT_N_MELS,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float | None = None,
) -> np.ndarray:
    """Returns the centre frequency of each mel band, for reporting and tests."""
    top = sample_rate / 2.0 if fmax is None else float(fmax)
    points = np.linspace(hz_to_mel(fmin), hz_to_mel(top), n_mels + 2)
    return np.asarray(mel_to_hz(points[1:-1]), dtype=np.float64)


def _read_mono(wav_path: str) -> tuple[np.ndarray, int]:
    """Reads a WAV as peak-normalised mono float32, or fails loudly."""
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        raise PipelineToolError(
            "audio",
            f"Mel filterbank input '{wav_path}' is missing or empty.",
            stage=STAGE,
        )
    try:
        sample_rate, audio = wavfile.read(str(path))
    except Exception as error:
        raise PipelineToolError(
            "audio",
            f"Could not read '{path.name}' for mel analysis: {error}",
            stage=STAGE,
        ) from error

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise PipelineToolError(
            "audio",
            f"'{path.name}' contains no samples to analyse.",
            stage=STAGE,
        )
    return audio / (float(np.max(np.abs(audio))) + POWER_FLOOR), int(sample_rate)


def compute_log_mel_spectrogram(
    wav_path: str,
    n_mels: int = DEFAULT_N_MELS,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float | None = None,
) -> np.ndarray:
    """Returns a ``(n_mels, frames)`` log-mel tensor normalised to 0 dB peak.

    Values are floored at ``-DEFAULT_TOP_DB`` dB, the dynamic range a mel-spectrogram
    model is normally trained on, so silence stays representable instead of ``-inf``.
    """
    audio, sample_rate = _read_mono(wav_path)
    nperseg = int(min(n_fft, audio.size))
    hop = int(max(1, min(hop_length, nperseg)))
    noverlap = nperseg - hop
    if noverlap < 0 or noverlap >= nperseg:
        noverlap = nperseg // 2

    _freqs, _times, stft = signal.stft(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    power = np.abs(stft) ** 2
    filters = mel_filterbank(
        sample_rate, n_mels=n_mels, n_fft=nperseg, fmin=fmin, fmax=fmax
    )
    mel_power = filters @ power

    log_mel = 10.0 * np.log10(np.maximum(mel_power, POWER_FLOOR))
    log_mel -= float(np.max(log_mel))
    log_mel = np.maximum(log_mel, -float(DEFAULT_TOP_DB))
    result: np.ndarray = log_mel.astype(np.float32)
    return result


def compute_and_save_mel_filterbank(
    wav_path: str,
    output_path: str | Path,
    n_mels: int = DEFAULT_N_MELS,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> str:
    """Writes the log-mel tensor as ``.npy`` and returns its path."""
    features = compute_log_mel_spectrogram(
        wav_path, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, features)
    logger.info("Saved %d-band log-mel tensor %s", n_mels, target)
    return str(target)
