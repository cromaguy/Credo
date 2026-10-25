"""Level 2.2: Visual Forgeries Detector with real frequency & compression forensics."""

import io
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import scipy.ndimage as ndimage
from PIL import Image, ImageChops, ImageFilter

from credo.schemas import IngestionResult, PreprocessedFeatures, VisualDetectorResult

from .base import BaseDetector

logger = logging.getLogger(__name__)


def compute_fft_frequency_anomaly(img: Image.Image) -> float:
    """
    Computes 2D Fast Fourier Transform power spectrum to detect GAN periodic checkerboard artifacts.
    Standardizes input resolution to 256x256 for scale invariance and fast execution.
    Returns anomaly score between 0.0 (natural continuous spectrum) and 1.0 (anomalous periodic peaks).
    """
    img_res = img.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
    gray = np.array(img_res, dtype=np.float32)

    hann = np.hanning(256)
    window = np.outer(hann, hann)
    gray_windowed = (gray - np.mean(gray)) * window

    f_transform = np.fft.fft2(gray_windowed)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift) + 1e-8
    log_magnitude = np.log1p(magnitude_spectrum)

    cy, cx = 128, 128
    y, x = np.ogrid[:256, :256]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = 128

    axis_mask = (np.abs(x - cx) <= 2) | (np.abs(y - cy) <= 2)
    hf_mask = (r >= 0.35 * max_r) & (r <= 0.85 * max_r) & (~axis_mask)
    if not np.any(hf_mask):
        return 0.05

    bg_median = ndimage.median_filter(log_magnitude, size=5)
    residual = np.maximum(0, log_magnitude - bg_median)
    hf_spikes = residual[hf_mask]

    top_spikes = np.sort(hf_spikes)[-10:]
    peak_prominence = float(np.mean(top_spikes))

    anomaly_score = max(0.0, min(1.0, (peak_prominence - 2.8) / 2.0))
    return round(float(anomaly_score), 4)


def compute_error_level_analysis(img: Image.Image, quality: int = 90) -> Tuple[float, float]:
    """
    Error Level Analysis (ELA): Identifies compression discrepancies by comparing original to re-saved JPEG.
    Returns: (ela_mean_error, estimated_compression_rate)
    """
    rgb_img = img.convert("RGB")
    buffer = io.BytesIO()
    rgb_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    resaved_img = Image.open(buffer)

    diff = ImageChops.difference(rgb_img, resaved_img)
    diff_arr = np.array(diff, dtype=np.float32)
    mean_diff = float(np.mean(diff_arr))

    ela_score = max(0.0, min(1.0, mean_diff / 15.0))
    compression_rate = max(0.0, min(1.0, mean_diff / 25.0))
    return round(ela_score, 4), round(compression_rate, 4)


def compute_laplacian_edge_variance(img: Image.Image) -> float:
    """Computes edge variance using Laplacian filtering to evaluate blur boundary seams."""
    gray = img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edges, dtype=np.float32)
    var = float(np.var(edge_arr))
    sharpness = max(0.0, min(1.0, var / 5000.0))
    return round(sharpness, 4)


class VisualDetector(BaseDetector):
    """Detects pixel-level synthetic artifacts, GAN periodic features, and compression tampering."""

    def analyze(
        self, ingestion: IngestionResult, features: PreprocessedFeatures
    ) -> VisualDetectorResult:
        frame_paths = features.enhanced_frame_paths
        if not frame_paths:
            return VisualDetectorResult(
                visual_fake_score=0.15, forgery_type="Real", compression_rate=0.3
            )

        fft_scores: List[float] = []
        ela_scores: List[float] = []
        comp_rates: List[float] = []
        suspicious_frames: List[int] = []

        for idx, fp in enumerate(frame_paths):
            path = Path(fp)
            if not path.exists() or path.stat().st_size == 0:
                continue

            try:
                with Image.open(path) as img:
                    fft_val = compute_fft_frequency_anomaly(img)
                    ela_val, comp_val = compute_error_level_analysis(img)

                    fft_scores.append(fft_val)
                    ela_scores.append(ela_val)
                    comp_rates.append(comp_val)

                    if fft_val > 0.60 or ela_val > 0.60:
                        suspicious_frames.append(idx)
            except Exception as e:
                logger.debug(f"Frame analysis error on {fp}: {e}")

        avg_fft = float(np.mean(fft_scores)) if fft_scores else 0.10
        avg_ela = float(np.mean(ela_scores)) if ela_scores else 0.15
        avg_comp = float(np.mean(comp_rates)) if comp_rates else 0.20

        visual_fake_score = max(0.0, min(1.0, 0.5 * avg_fft + 0.5 * avg_ela))

        if visual_fake_score < 0.35:
            forgery_type = "Real"
        elif avg_fft > avg_ela:
            forgery_type = "GAN_Artifact"
        elif avg_ela > 0.55:
            forgery_type = "FaceSwap"
        else:
            forgery_type = "Diffusion_Generated"

        return VisualDetectorResult(
            visual_fake_score=round(visual_fake_score, 3),
            forgery_type=forgery_type,
            manipulation_mask_paths=[],
            compression_rate=round(avg_comp, 3),
            suspicious_frame_indices=suspicious_frames,
        )
