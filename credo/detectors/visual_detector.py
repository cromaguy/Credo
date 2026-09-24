"""Level 2.2: Visual Forgeries Detector with real frequency & compression forensics."""

import io
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageFilter

from credo.schemas import IngestionResult, PreprocessedFeatures, VisualDetectorResult

from .base import BaseDetector

logger = logging.getLogger(__name__)


def compute_fft_frequency_anomaly(img: Image.Image) -> float:
    """
    Computes 2D Fast Fourier Transform power spectrum to detect GAN periodic checkerboard artifacts.
    Returns anomaly score between 0.0 (natural continuous spectrum) and 1.0 (anomalous periodic peaks).
    """
    gray = np.array(img.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.1

    # 2D FFT and center shift
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift) + 1e-8
    log_magnitude = np.log(magnitude_spectrum)

    # Calculate high-frequency ring energy ratio
    center_y, center_x = h // 2, w // 2
    y_coords, x_coords = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)

    max_radius = min(center_x, center_y)
    high_freq_mask = (dist_from_center > 0.6 * max_radius) & (dist_from_center <= max_radius)

    high_freq_energy = np.mean(log_magnitude[high_freq_mask]) if np.any(high_freq_mask) else 0.0
    total_energy = np.mean(log_magnitude) + 1e-8

    # Natural images have $1/f^\alpha$ power drop-off; GANs retain anomalous high-frequency energy
    ratio = float(high_freq_energy / total_energy)
    anomaly_score = max(0.0, min(1.0, (ratio - 0.45) * 2.5))
    return round(anomaly_score, 4)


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

    # Compute absolute pixel difference
    diff = ImageChops.difference(rgb_img, resaved_img)
    diff_arr = np.array(diff, dtype=np.float32)
    mean_diff = float(np.mean(diff_arr))

    # Normalize error to 0.0 - 1.0
    ela_score = max(0.0, min(1.0, mean_diff / 15.0))
    compression_rate = max(0.0, min(1.0, mean_diff / 25.0))
    return round(ela_score, 4), round(compression_rate, 4)


def compute_laplacian_edge_variance(img: Image.Image) -> float:
    """Computes edge variance using Laplacian filtering to evaluate blur boundary seams."""
    gray = img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edges, dtype=np.float32)
    var = float(np.var(edge_arr))
    # Normalized focus/edge sharpness indicator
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

        # Compute aggregate scores
        avg_fft = float(np.mean(fft_scores)) if fft_scores else 0.20
        avg_ela = float(np.mean(ela_scores)) if ela_scores else 0.25
        avg_comp = float(np.mean(comp_rates)) if comp_rates else 0.35

        # Compound fake probability
        visual_fake_score = max(0.0, min(1.0, 0.5 * avg_fft + 0.5 * avg_ela))

        # Classify dominant forgery characteristic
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
