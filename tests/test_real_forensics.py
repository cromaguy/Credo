"""Unit tests for real forensic mathematical algorithms."""

import numpy as np
from PIL import Image

from credo.detectors.audio_detector import analyze_spectral_cutoff_and_flux
from credo.detectors.splice_detector import compute_frame_ssim
from credo.detectors.visual_detector import (
    compute_error_level_analysis,
    compute_fft_frequency_anomaly,
    compute_laplacian_edge_variance,
)
from credo.preprocessing.spectrogram import compute_stft_spectrogram


def test_fft_frequency_anomaly():
    # Natural gradient test image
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

    # Identical frames should yield SSIM ~ 1.0
    ssim_identical = compute_frame_ssim(arr1, arr2)
    assert ssim_identical > 0.95

    # Dissimilar frames should yield SSIM < 0.20
    ssim_diff = compute_frame_ssim(arr1, arr3)
    assert ssim_diff < 0.20


def test_audio_spectral_analysis(tmp_path):
    wav_path = tmp_path / "test.wav"
    # Empty path fallback
    cutoff, flux, khz = analyze_spectral_cutoff_and_flux(str(wav_path))
    assert 0.0 <= cutoff <= 1.0
    assert 0.0 <= flux <= 1.0
    assert khz > 0.0


def test_stft_spectrogram(tmp_path):
    wav_path = tmp_path / "test.wav"
    spec, sr = compute_stft_spectrogram(str(wav_path))
    assert spec is not None
    assert sr == 16000
