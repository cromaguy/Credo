"""Level 2.3: Audio Forgeries Detector with real spectral and vocoder forensics."""

import logging
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from credo.content_profile import profile_for_ingestion
from credo.schemas import AudioDetectorResult, IngestionResult, PreprocessedFeatures

from .base import BaseDetector
from .models.audio_aasist import get_aasist_scorer
from .models.audio_mel_resnet import get_mel_resnet_scorer

logger = logging.getLogger(__name__)

DEFAULT_METRICS = {
    "available": 0.0,
    "duration_s": 0.0,
    "rms": 0.0,
    "silence_ratio": 1.0,
    "clipping_ratio": 0.0,
    "upper_ratio": 0.0,
    "decay_ratio": 0.0,
    "cutoff_score": 0.10,
    "flux_score": 0.10,
    "cutoff_khz": 14.5,
    "flux_variance": 0.0,
    "speech_band_ratio": 0.0,
    "sample_rate_hz": 0.0,
    "nyquist_khz": 0.0,
}


def _read_mono(wav_path: str) -> tuple[np.ndarray, int] | None:
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        sample_rate, audio = wavfile.read(str(path))
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32)
        if len(audio) == 0:
            return None
        peak = float(np.max(np.abs(audio))) + 1e-8
        return audio / peak, int(sample_rate)
    except Exception as e:
        logger.debug("Audio read error %s: %s", wav_path, e)
        return None


def _spectral_measurements(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Computes vocoder/cutoff and flux measurements for an already-normalised signal."""
    nperseg = min(1024, len(audio))
    freqs, _times, zxx = signal.stft(audio, fs=sample_rate, nperseg=nperseg)
    mag_spec = np.abs(zxx)
    power_spec = mag_spec**2

    total_p = float(np.sum(power_spec)) + 1e-8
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

    speech_band = float(np.sum(power_spec[(freqs >= 300) & (freqs <= 3400), :]) / total_p)

    return {
        "upper_ratio": round(upper_ratio, 6),
        "decay_ratio": round(
            float(
                np.sum(power_spec[(freqs >= 6000) & (freqs <= 7800), :])
                / (np.sum(power_spec[(freqs >= 3500) & (freqs <= 5500), :]) + 1e-8)
            ),
            6,
        ),
        "cutoff_score": round(float(cutoff_score), 4),
        "cutoff_khz": round(float(detected_cutoff_khz), 1),
        "flux_variance": round(flux_var, 6),
        "flux_score": round(float(flux_score), 4),
        "speech_band_ratio": round(speech_band, 6),
    }


def analyze_audio_metrics(wav_path: str) -> dict[str, float]:
    """Reads a WAV and returns all measurements plus energy/silence context."""
    read = _read_mono(wav_path)
    if read is None:
        return dict(DEFAULT_METRICS)

    audio, sample_rate = read
    duration_s = float(len(audio) / max(1, sample_rate))
    rms = float(np.sqrt(np.mean(audio**2)))
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.999))
    frame = max(1, int(sample_rate * 0.02))
    frames = audio[: (len(audio) // frame) * frame].reshape(-1, frame)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1)) if len(frames) else np.array([rms])
    silence_ratio = float(np.mean(frame_rms < 0.01))

    metrics = _spectral_measurements(audio, sample_rate)
    metrics.update(
        {
            "available": 1.0,
            "duration_s": round(duration_s, 3),
            "rms": round(rms, 6),
            "silence_ratio": round(silence_ratio, 4),
            "clipping_ratio": round(clipping_ratio, 4),
            "sample_rate_hz": float(sample_rate),
            "nyquist_khz": round(sample_rate / 2000.0, 1),
        }
    )
    return metrics


def _select_audio_track(features: PreprocessedFeatures) -> dict[str, float]:
    """Measures the native-rate forensic track, falling back to the 16 kHz ASR downmix.

    The conditioned track is resampled to 16 kHz, so its anti-alias filter removes
    everything above 8 kHz — including the high-band rolloff this detector scores.
    The native track is preferred whenever it decodes; older lakes and hand-built
    feature objects only carry the conditioned path.
    """
    native_metrics = analyze_audio_metrics(features.native_audio_path or "")
    if native_metrics["available"] >= 0.5:
        return native_metrics
    return analyze_audio_metrics(features.conditioned_audio_path or "")


def cutoff_is_probeable(sample_rate_hz: float) -> bool:
    """A band limit below 32 kHz is a codec/resample artefact, not vocoder evidence."""
    return float(sample_rate_hz or 0.0) >= 32000.0


def analyze_spectral_cutoff_and_flux(wav_path: str) -> tuple[float, float, float]:
    """
    Analyzes STFT frequency rolloff, high-band attenuation, and normalized spectral flux dynamics
    to detect neural vocoders (e.g. HiFi-GAN, WaveGlow, ElevenLabs) vs natural human speech.
    Returns: (vocoder_cutoff_score, spectral_flux_score, detected_cutoff_khz)
    """
    read = _read_mono(wav_path)
    if read is None:
        return 0.10, 0.10, 14.5
    audio, sample_rate = read
    metrics = _spectral_measurements(audio, sample_rate)
    return metrics["cutoff_score"], metrics["flux_score"], metrics["cutoff_khz"]


class AudioDetector(BaseDetector):
    """Detects voice cloning, neural vocoder signatures, and synthetic speech synthesis."""

    def analyze(
        self, ingestion: IngestionResult, features: PreprocessedFeatures
    ) -> AudioDetectorResult:
        profile = profile_for_ingestion(ingestion, features.full_transcript_text or "")
        metrics = _select_audio_track(features)
        total_duration_s = float(getattr(ingestion, "duration_seconds", 0.0) or 0.0)
        analyzed_duration_s = float(metrics.get("duration_s", 0.0) or 0.0)
        coverage_ratio = (
            min(1.0, analyzed_duration_s / total_duration_s) if total_duration_s > 0 else 1.0
        )
        metrics["total_duration_s"] = round(total_duration_s, 3)
        metrics["coverage_ratio"] = round(coverage_ratio, 4)
        coverage_limited = total_duration_s > 0 and coverage_ratio < 0.50
        cutoff_score = metrics["cutoff_score"]
        flux_score = metrics["flux_score"]
        cutoff_khz = metrics["cutoff_khz"]
        probeable = cutoff_is_probeable(metrics["sample_rate_hz"])
        cutoff_usable = probeable and profile.genre != "music"
        if cutoff_usable:
            base_score = max(0.0, min(1.0, 0.6 * cutoff_score + 0.4 * flux_score))
        else:
            base_score = max(0.0, min(1.0, 0.4 * flux_score))
        if profile.genre == "music":
            base_score = min(base_score, 0.45)

        reasons: list[str] = []
        if coverage_limited:
            reasons.append(
                f"Audio analysis covers {analyzed_duration_s:.1f}s of "
                f"{total_duration_s:.1f}s ({coverage_ratio * 100:.1f}%); the window is too "
                "short to generalise a voice-clone verdict to the full video."
            )
        if not probeable:
            reasons.append(
                f"Native track is band-limited at {metrics['sample_rate_hz'] / 1000:.1f} kHz "
                "(codec/resample), so spectral cutoff is not treated as vocoder evidence."
            )
        elif profile.genre == "music":
            reasons.append(
                "Music/performance audio has no speech-band vocoder baseline; only spectral "
                "flux is scored."
            )
        if metrics["available"] < 0.5:
            audio_fake_score = 0.0
            reasons.append("No readable speech track was extracted; audio verdict is inconclusive.")
        elif (
            metrics["duration_s"] < 0.5 or metrics["rms"] < 1e-3 or metrics["silence_ratio"] > 0.75
        ):
            audio_fake_score = min(base_score, 0.25)
            reasons.append(
                f"Speech energy is too low for a confident vocoder verdict "
                f"(RMS {metrics['rms']:.4f}, {metrics['silence_ratio'] * 100:.0f}% silence); "
                f"raw spectral score {base_score:.2f} was capped."
            )
        else:
            audio_fake_score = base_score
            if cutoff_usable:
                reasons.append(
                    f"High-band energy ratio {metrics['upper_ratio']:.5f} and "
                    f"6-7.8kHz decay ratio {metrics['decay_ratio']:.4f} give a cutoff score of "
                    f"{cutoff_score:.2f} (detected rolloff near {cutoff_khz:.1f} kHz)."
                )
            reasons.append(
                f"Normalized spectral-flux variance {metrics['flux_variance']:.3f} gives a "
                f"synthesis score of {flux_score:.2f}."
            )
            reasons.append(
                f"Measured a {metrics['sample_rate_hz'] / 1000:.1f} kHz track "
                f"(Nyquist {metrics['nyquist_khz']:.1f} kHz)."
            )

        audio_fake_score = round(max(0.0, min(1.0, audio_fake_score)), 3)
        voice_cloned = int(audio_fake_score > 0.50 and cutoff_usable)
        vocoder_type: str | None = None

        mode = "heuristic"
        model_id = None
        model_fake_prob = None
        mel_path = getattr(features, "mel_filterbank_path", None)
        raw_audio_path = (
            getattr(features, "vocals_audio_path", None)
            or getattr(features, "conditioned_audio_path", None)
            or getattr(features, "native_audio_path", None)
        )
        mel_prob = None
        aasist_prob = None
        aasist_is_model = False

        if mel_path and Path(mel_path).exists() and metrics["available"] >= 0.5:
            try:
                scorer = get_mel_resnet_scorer()
                scored = scorer.score_file(mel_path)
                if scored is not None:
                    mel_prob, model_label = scored
                    reasons.append(
                        f"Mel-ResNet34 neural filterbank classifier scored {mel_prob:.2f} ({model_label})."
                    )
            except Exception as e:
                logger.debug("Mel-ResNet audio scoring exception: %s", e)

        if raw_audio_path and Path(raw_audio_path).exists() and metrics["available"] >= 0.5:
            try:
                aasist_scorer = get_aasist_scorer()
                scored_aasist = aasist_scorer.score_file(raw_audio_path)
                if scored_aasist is not None:
                    aasist_prob, aasist_label = scored_aasist
                    if getattr(aasist_scorer, "available", False):
                        aasist_is_model = True
                        reasons.append(
                            f"AASIST raw-waveform graph attention head scored {aasist_prob:.2f} ({aasist_label})."
                        )
                    else:
                        reasons.append(
                            f"Waveform heuristic fallback scored {aasist_prob:.2f} ({aasist_label})."
                        )
            except Exception as e:
                logger.debug("AASIST audio scoring exception: %s", e)

        if mel_prob is not None and (aasist_prob is not None and aasist_is_model):
            model_fake_prob = round(0.5 * mel_prob + 0.5 * aasist_prob, 4)
            model_id = "MelResNet34+AASIST"
            mode = "hybrid_model"
        elif mel_prob is not None:
            model_fake_prob = mel_prob
            model_id = "MelResNet34"
            mode = "hybrid_model"
        elif aasist_prob is not None and aasist_is_model:
            model_fake_prob = aasist_prob
            model_id = "AASIST"
            mode = "hybrid_model"

        if model_fake_prob is not None and cutoff_usable:
            metrics["model_fake_probability"] = model_fake_prob
            spectral_score = audio_fake_score
            audio_fake_score = round(
                max(0.0, min(1.0, 0.5 * audio_fake_score + 0.5 * model_fake_prob)), 3
            )
            reasons.append(
                f"Blended spectral score {spectral_score:.2f} with model probability "
                f"{model_fake_prob:.2f} to {audio_fake_score:.2f}."
            )

        if coverage_limited:
            audio_fake_score = min(audio_fake_score, 0.45)
            voice_cloned = 0
            reasons.append(
                f"Voice-clone flag withheld because only {coverage_ratio * 100:.1f}% of the "
                "timeline was analysed; the score is capped at 0.45."
            )
        else:
            voice_cloned = int(audio_fake_score > 0.50 and cutoff_usable)

        if voice_cloned:
            vocoder_type = "NeuralVocoder_Generic"
            reasons.append(
                f"Combined vocoder evidence {audio_fake_score:.2f} exceeds the 0.50 flag."
            )
        elif coverage_limited:
            vocoder_type = "Inconclusive_LowCoverage"
        elif not probeable:
            vocoder_type = "Inconclusive_Bandlimited"
        elif profile.genre == "music":
            vocoder_type = "Inconclusive_NonSpeech"
        else:
            vocoder_type = "Human_NaturalVocalTract"

        return AudioDetectorResult(
            audio_fake_score=audio_fake_score,
            voice_clone_label=voice_cloned,
            vocoder_type=vocoder_type,
            spectral_anomaly_freq_khz=cutoff_khz,
            mode=mode,
            model_id=model_id,
            model_fake_probability=model_fake_prob,
            vocals_audio_path=getattr(features, "vocals_audio_path", None),
            background_audio_path=getattr(features, "background_audio_path", None),
            metrics=metrics,
            reasons=reasons,
        )
