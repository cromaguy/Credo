"""128-band log-mel filterbank extraction."""

import numpy as np
import pytest
import scipy.io.wavfile as wavfile

from credo.errors import PipelineToolError
from credo.preprocessing.mel_filterbank import (
    compute_log_mel_spectrogram,
    hz_to_mel,
    mel_band_centres_hz,
    mel_filterbank,
    mel_to_hz,
)

SAMPLE_RATE = 16000


def _write_tone(
    path, frequency_hz: float = 1000.0, seconds: float = 1.0
) -> str:
    timeline = np.linspace(0.0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    tone = (0.4 * np.sin(2 * np.pi * frequency_hz * timeline) * 32000).astype(np.int16)
    wavfile.write(str(path), SAMPLE_RATE, tone)
    return str(path)


def test_mel_scale_round_trips_and_increases_monotonically():
    freqs = np.array([0.0, 100.0, 1000.0, 4000.0, 8000.0])
    mels = hz_to_mel(freqs)

    assert np.allclose(mel_to_hz(mels), freqs, rtol=1e-9)
    assert np.all(np.diff(mels) > 0)


def test_filterbank_has_128_bands_aligned_with_stft_bins():
    filters = mel_filterbank(SAMPLE_RATE, n_mels=128, n_fft=512)

    assert filters.shape == (128, 512 // 2 + 1)
    assert np.all(filters >= 0.0)

    peaks = filters.max(axis=1)
    assert np.all(peaks <= 1.0 + 1e-6)
    # A 16 kHz / 512-point FFT resolves 31.25 Hz, wider than the first ~14 Hz mel
    # band, so that one falls between bins (librosa reports the same limitation);
    # the remaining 127 bands must be representable.
    non_empty = int(np.count_nonzero(peaks > 0.0))
    assert non_empty in (127, 128)
    assert non_empty >= 127
    assert np.all(peaks[-16:] > 0.0)


def test_each_band_rises_to_a_peak_then_falls():
    filters = mel_filterbank(SAMPLE_RATE, n_mels=16, n_fft=512)

    for band in filters:
        peak = int(np.argmax(band))
        assert np.all(np.diff(band[:peak]) >= -1e-6)
        assert np.all(np.diff(band[peak:]) <= 1e-6)


def test_log_mel_of_a_tone_peaks_in_the_matching_band(tmp_path):
    wav = _write_tone(tmp_path / "tone_1khz.wav", 1000.0)

    log_mel = compute_log_mel_spectrogram(wav, n_mels=128, n_fft=512)

    assert log_mel.shape[0] == 128
    assert log_mel.shape[1] > 0
    assert np.isfinite(log_mel).all()
    assert log_mel.max() == pytest.approx(0.0, abs=1e-6)
    assert log_mel.min() >= -80.0 - 1e-3

    centres = mel_band_centres_hz(SAMPLE_RATE, n_mels=128)
    strongest_hz = float(centres[int(np.argmax(log_mel.mean(axis=1)))])
    assert 800.0 <= strongest_hz <= 1200.0


def test_filterbank_rejects_impossible_band_ranges():
    with pytest.raises(ValueError):
        mel_filterbank(SAMPLE_RATE, fmin=9000.0)
    with pytest.raises(ValueError):
        mel_filterbank(0)


def test_missing_audio_fails_loudly(tmp_path):
    with pytest.raises(PipelineToolError) as excinfo:
        compute_log_mel_spectrogram(str(tmp_path / "absent.wav"))

    assert "missing or empty" in str(excinfo.value).lower()
