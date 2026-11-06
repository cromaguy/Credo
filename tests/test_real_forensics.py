"""Unit tests for real forensic mathematical algorithms."""

import numpy as np
import pytest
from PIL import Image

from credo.detectors.audio_detector import (
    analyze_audio_metrics,
    analyze_spectral_cutoff_and_flux,
)
from credo.detectors.splice_detector import compute_frame_ssim
from credo.detectors.visual_detector import (
    compute_error_level_analysis,
    compute_fft_frequency_anomaly,
    compute_laplacian_edge_variance,
)
from credo.errors import PipelineToolError
from credo.preprocessing.spectrogram import compute_stft_spectrogram


def test_fft_frequency_anomaly():
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    anomaly = compute_fft_frequency_anomaly(img)
    assert 0.0 <= anomaly <= 1.0


def test_error_level_analysis():
    img = Image.new("RGB", (64, 64), color=(50, 100, 150))
    ela_score, comp_rate = compute_error_level_analysis(img)
    assert 0.0 <= ela_score <= 1.0
    assert 0.0 <= comp_rate <= 1.0


def test_laplacian_edge_variance():
    img = Image.new("RGB", (64, 64), color=(50, 100, 150))
    sharpness = compute_laplacian_edge_variance(img)
    assert 0.0 <= sharpness <= 1.0


def test_frame_ssim():
    arr1 = np.ones((64, 64), dtype=np.float32) * 100
    arr2 = np.ones((64, 64), dtype=np.float32) * 100
    arr3 = np.zeros((64, 64), dtype=np.float32)

    ssim_identical = compute_frame_ssim(arr1, arr2)
    assert ssim_identical > 0.95

    ssim_diff = compute_frame_ssim(arr1, arr3)
    assert ssim_diff < 0.20


def test_audio_spectral_analysis(tmp_path):
    wav_path = tmp_path / "test.wav"
    cutoff, flux, khz = analyze_spectral_cutoff_and_flux(str(wav_path))
    assert 0.0 <= cutoff <= 1.0
    assert 0.0 <= flux <= 1.0
    assert khz > 0.0


def test_stft_spectrogram(tmp_path):
    import scipy.io.wavfile as wavfile

    sample_rate = 16000
    t = np.linspace(0, 1.0, sample_rate, endpoint=False)
    tone = (0.4 * np.sin(2 * np.pi * 440 * t) * 32000).astype(np.int16)
    wav_path = tmp_path / "test.wav"
    wavfile.write(str(wav_path), sample_rate, tone)

    spec, sr = compute_stft_spectrogram(str(wav_path))
    assert spec is not None
    assert sr == sample_rate


def test_stft_spectrogram_rejects_missing_audio(tmp_path):
    with pytest.raises(PipelineToolError):
        compute_stft_spectrogram(str(tmp_path / "missing.wav"))


def test_fft_checkerboard_vs_natural():
    x = np.linspace(0, 1, 256)
    xx, yy = np.meshgrid(x, x)
    nat_arr = (100 + 50 * xx + 30 * np.sin(yy * 3)).astype(np.uint8)
    nat_img = Image.fromarray(nat_arr)
    nat_score = compute_fft_frequency_anomaly(nat_img)
    assert nat_score < 0.20

    synth_arr = np.random.normal(120, 10, (256, 256)).astype(np.float32)
    y_idx, x_idx = np.ogrid[:256, :256]
    synth_arr += 40 * np.sin(2 * np.pi * x_idx / 8) * np.sin(2 * np.pi * y_idx / 8)
    synth_img = Image.fromarray(np.clip(synth_arr, 0, 255).astype(np.uint8))
    synth_score = compute_fft_frequency_anomaly(synth_img)
    assert synth_score > 0.25


def test_audio_metrics_report_native_sample_rate(tmp_path):
    import scipy.io.wavfile as wavfile

    sr = 44100
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    tone = (0.4 * np.sin(2 * np.pi * 440 * t) * 32000).astype(np.int16)
    wav_path = tmp_path / "native_44k.wav"
    wavfile.write(str(wav_path), sr, tone)

    metrics = analyze_audio_metrics(str(wav_path))
    assert metrics["sample_rate_hz"] == float(sr)
    assert metrics["nyquist_khz"] == 22.1


def test_audio_vocoder_cliff_detection(tmp_path):
    import scipy.io.wavfile as wavfile
    import scipy.signal as signal

    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    speech = (
        0.3 * np.sin(2 * np.pi * 150 * t)
        + 0.2 * np.sin(2 * np.pi * 800 * t)
        + 0.1 * np.sin(2 * np.pi * 2200 * t)
        + 0.05 * np.sin(2 * np.pi * 4500 * t)
        + 0.03 * np.sin(2 * np.pi * 6500 * t)
        + 0.02 * np.random.normal(0, 0.05, len(t))
    )
    speech_int16 = (speech / np.max(np.abs(speech)) * 32000).astype(np.int16)
    nat_wav = tmp_path / "natural_speech.wav"
    wavfile.write(str(nat_wav), sr, speech_int16)

    cutoff_nat, _, _ = analyze_spectral_cutoff_and_flux(str(nat_wav))
    assert cutoff_nat < 0.35

    b, a = signal.butter(10, 3500 / (sr / 2), btype="low")
    filtered = signal.filtfilt(b, a, speech.astype(np.float32))
    filtered_int16 = (filtered / np.max(np.abs(filtered)) * 32000).astype(np.int16)
    fake_wav = tmp_path / "vocoder_cliff.wav"
    wavfile.write(str(fake_wav), sr, filtered_int16)

    cutoff_fake, _, khz = analyze_spectral_cutoff_and_flux(str(fake_wav))
    assert cutoff_fake > 0.70
    assert khz <= 8.0
