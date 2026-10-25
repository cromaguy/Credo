"""Level 2.3: Audio Forgeries Detector with real spectral and vocoder forensics."""

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from credo.schemas import AudioDetectorResult, IngestionResult, PreprocessedFeatures

from .base import BaseDetector

logger = logging.getLogger(__name__)


def analyze_spectral_cutoff_and_flux(wav_path: str) -> Tuple[float, float, float]:
    """
    Analyzes STFT frequency rolloff, high-band attenuation, and normalized spectral flux dynamics
    to detect neural vocoders (e.g. HiFi-GAN, WaveGlow, ElevenLabs) vs natural human speech.
    Returns: (vocoder_cutoff_score, spectral_flux_score, detected_cutoff_khz)
    """
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        return 0.10, 0.10, 14.5

    try:
        sample_rate, audio = wavfile.read(str(path))
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32)
        if len(audio) == 0:
            return 0.10, 0.10, 14.5

        audio = audio / (np.max(np.abs(audio)) + 1e-8)
    except Exception as e:
        logger.debug(f"Audio read error {wav_path}: {e}")
        return 0.15, 0.15, 12.0

    nperseg = min(1024, len(audio))
    freqs, times, zxx = signal.stft(audio, fs=sample_rate, nperseg=nperseg)
    mag_spec = np.abs(zxx)
    power_spec = mag_spec**2

    total_p = np.sum(power_spec) + 1e-8
    b_upper = np.sum(power_spec[freqs >= 4000, :])
    upper_ratio = float(b_upper / total_p)

    if upper_ratio < 0.0005:
        cutoff_score = 0.95
        detected_cutoff_khz = 4.0
    else:
        b_mid = np.sum(power_spec[(freqs >= 3500) & (freqs <= 5500), :])
        b_high = np.sum(power_spec[(freqs >= 6000) & (freqs <= 7800), :])
        decay_ratio = float(b_high / (b_mid + 1e-8))

        if decay_ratio < 0.04:
            cutoff_score = max(0.0, min(1.0, (0.04 - decay_ratio) * 25.0))
            detected_cutoff_khz = 6.0 if decay_ratio < 0.01 else 7.5
        else:
            cutoff_score = max(0.0, 0.15 - min(0.15, decay_ratio * 0.3))
            detected_cutoff_khz = 14.5

    norm_mag = mag_spec / (np.mean(mag_spec) + 1e-8)
    diff = np.diff(norm_mag, axis=1)
    flux = np.sqrt(np.mean(diff**2, axis=0)) if diff.shape[1] > 0 else np.array([1.0])
    flux_var = float(np.var(flux))
    flux_score = max(0.0, min(1.0, (1.2 - flux_var) / 1.2))

    return (
        round(float(cutoff_score), 4),
        round(float(flux_score), 4),
        round(float(detected_cutoff_khz), 1),
    )


class AudioDetector(BaseDetector):
    """Detects voice cloning, neural vocoder signatures, and synthetic speech synthesis."""

    def analyze(
        self, ingestion: IngestionResult, features: PreprocessedFeatures
    ) -> AudioDetectorResult:
        wav_path = features.conditioned_audio_path or ""
        cutoff_score, flux_score, cutoff_khz = analyze_spectral_cutoff_and_flux(wav_path)
        audio_fake_score = max(0.0, min(1.0, 0.6 * cutoff_score + 0.4 * flux_score))
        voice_cloned = int(audio_fake_score > 0.50)

        if voice_cloned:
            vocoder_type = "NeuralVocoder_HiFiGAN" if cutoff_khz <= 8.5 else "ElevenLabs_Synthetic"
        else:
            vocoder_type = "Human_NaturalVocalTract"

        return AudioDetectorResult(
            audio_fake_score=round(audio_fake_score, 3),
            voice_clone_label=voice_cloned,
            vocoder_type=vocoder_type,
            spectral_anomaly_freq_khz=cutoff_khz,
        )
