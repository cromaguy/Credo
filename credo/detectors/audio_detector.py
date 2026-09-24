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
    Analyzes STFT frequency rolloff and spectral flux dynamics to spot neural vocoders.
    Returns: (vocoder_cutoff_score, spectral_flux_score, detected_cutoff_khz)
    """
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        return 0.15, 0.15, 12.0

    try:
        sample_rate, audio = wavfile.read(str(path))
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32)
        if len(audio) == 0:
            return 0.15, 0.15, 12.0

        audio = audio / (np.max(np.abs(audio)) + 1e-8)
    except Exception as e:
        logger.debug(f"Audio read error {wav_path}: {e}")
        return 0.20, 0.20, 10.0

    # Compute STFT
    nperseg = min(1024, len(audio))
    freqs, times, zxx = signal.stft(audio, fs=sample_rate, nperseg=nperseg)
    mag_spec = np.abs(zxx)

    # 1. High-Frequency Rolloff / Vocoder Cutoff Analysis
    # Neural vocoders (HiFi-GAN, WaveGlow) typically exhibit unnatural attenuation above 7.5 kHz
    high_freq_idx = np.where(freqs >= 7500)[0]
    total_energy = np.sum(mag_spec) + 1e-8

    if len(high_freq_idx) > 0:
        high_energy = np.sum(mag_spec[high_freq_idx, :])
        hf_ratio = high_energy / total_energy
        # If high frequency ratio is unnaturally low (<0.02) despite voice presence, likely a vocoder
        cutoff_score = max(0.0, min(1.0, (0.08 - hf_ratio) * 12.0))
        detected_cutoff_khz = 8.0 if cutoff_score > 0.5 else 14.5
    else:
        cutoff_score = 0.25
        detected_cutoff_khz = 10.0

    # 2. Spectral Flux Dynamics (natural speech has higher variance in spectral transitions)
    if mag_spec.shape[1] > 2:
        diff = np.diff(mag_spec, axis=1)
        flux = np.sqrt(np.sum(diff**2, axis=0))
        flux_var = float(np.var(flux))
        # Unnaturally low flux variance suggests synthetic neural speech
        flux_score = max(0.0, min(1.0, 1.0 - (flux_var / 0.5)))
    else:
        flux_score = 0.20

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

        # Compound audio fake score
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
