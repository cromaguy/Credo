"""Level 2.2: Visual Forgeries Detector with per-frame forensic inspection.

Scores every sampled keyframe and records exactly what was measured, so a report
can show each frame's evidence instead of a single opaque percentage. When the
optional Hugging Face vision stack (torch + transformers) is installed, a learned
Swin classifier scores the same frames; otherwise the detector runs frequency
heuristics and marks itself ``mode="heuristic"`` rather than passing a heuristic
average off as a model probability.
"""

import io
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndimage
from PIL import Image, ImageChops, ImageFilter

from credo.config import settings
from credo.content_profile import ContentProfile, profile_for_ingestion
from credo.schemas import (
    FrameInspection,
    IngestionResult,
    PreprocessedFeatures,
    VisualDetectorResult,
)

from .base import BaseDetector

logger = logging.getLogger(__name__)

ANALYSIS_SIZE = 256
HF_BATCH_SIZE = 8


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


def compute_error_level_analysis(img: Image.Image, quality: int = 90) -> tuple[float, float]:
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


def generate_manipulation_mask(img_path: str, output_path: Path) -> str | None:
    """Generates high-contrast spatial ELA difference mask for artifact localization."""
    try:
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            buffer = io.BytesIO()
            rgb_img.save(buffer, format="JPEG", quality=90)
            buffer.seek(0)
            resaved_img = Image.open(buffer)
            diff = ImageChops.difference(rgb_img, resaved_img)
            diff_arr = np.array(diff, dtype=np.float32)
            max_v = float(np.max(diff_arr)) + 1e-8
            norm = np.clip((diff_arr / max_v) * 255.0 * 2.5, 0, 255).astype(np.uint8)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(norm).save(output_path)
            return str(output_path)
    except Exception as e:
        logger.debug("Failed to generate mask: %s", e)
        return None


def compute_laplacian_edge_variance(img: Image.Image) -> float:
    """Computes edge variance using Laplacian filtering to evaluate blur boundary seams."""
    gray = img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edges, dtype=np.float32)
    var = float(np.var(edge_arr))
    sharpness = max(0.0, min(1.0, var / 5000.0))
    return round(sharpness, 4)


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _high_frequency_ratio(gray: np.ndarray) -> float:
    """Laplacian energy relative to luminance variance (low means oversmoothed)."""
    lap = ndimage.laplace(gray)
    return float(np.var(lap) / (np.var(gray) + 1e-6))


def _blockiness(gray: np.ndarray) -> float:
    """8x8 block-boundary step relative to interior steps (double-compression tell)."""
    g = gray.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    if dx.shape[1] < 8 or dy.shape[0] < 8:
        return 0.0
    boundary = float(np.mean(dx[:, 7::8]) + np.mean(dy[7::8, :])) / 2.0
    interior_x = np.delete(dx, np.s_[7::8], axis=1)
    interior_y = np.delete(dy, np.s_[7::8], axis=0)
    interior = float(np.mean(interior_x) + np.mean(interior_y)) / 2.0
    ratio = boundary / (interior + 1e-6)
    return _clip01((ratio - 1.05) / 0.45)


def _noise_uniformity(gray: np.ndarray) -> float:
    """How uniform the sensor-noise field is across the frame (AI frames are often flat)."""
    residual = gray - ndimage.median_filter(gray, size=5)
    h, w = residual.shape
    block = 32
    stds = []
    for y in range(0, max(1, h - block + 1), block):
        for x in range(0, max(1, w - block + 1), block):
            patch = residual[y : y + block, x : x + block]
            if patch.size:
                stds.append(float(np.std(patch)))
    if len(stds) < 4:
        return 0.0
    mean_std = float(np.mean(stds))
    if mean_std < 1e-4:
        return 0.0
    cv = float(np.std(stds) / mean_std)
    return _clip01((1.0 - cv / 1.5 - 0.5) / 0.5)


def _chroma_smoothness(img: Image.Image) -> float:
    """Chroma high-frequency deficit relative to luma (diffusion output often smooths chroma)."""
    ycbcr = np.asarray(img.convert("YCbCr"), dtype=np.float32)
    luma_hf = float(np.var(ndimage.laplace(ycbcr[..., 0])))
    chroma_hf = float(
        (np.var(ndimage.laplace(ycbcr[..., 1])) + np.var(ndimage.laplace(ycbcr[..., 2]))) / 2.0
    )
    if luma_hf < 1e-4:
        return 0.0
    ratio = chroma_hf / luma_hf
    return _clip01((0.35 - ratio) / 0.35)


def calibrate_visual_medium(
    profile: ContentProfile,
    score: float,
    means: dict[str, float],
    model_used: bool,
    is_animated_medium: bool = False,
) -> tuple[float, str, str, str | None]:
    """Applies format calibration and returns (score, forgery_type, mode, note).

    A still-image "AI or human" classifier is not a manipulation detector for
    animation, and it also fires on compressed stage footage whose frame
    heuristics are clean. In both cases the score is capped and the report says
    why instead of printing ``Diffusion_Generated``.
    """
    if profile.is_animated or is_animated_medium:
        return (
            round(min(score, 0.30), 3),
            "Animated_Medium",
            "heuristic",
            "Animated/illustrated content: the still-image classifier is excluded because it "
            "labels drawn or CGI frames as synthetic; only frame heuristics are reported.",
        )

    uncorroborated = (
        model_used
        and (profile.is_creative or profile.genre in ("tech", "gaming"))
        and means.get("heuristic_score", 0.0) < 0.15
        and means.get("fft_anomaly", 0.0) < 0.25
        and means.get("ela_score", 0.0) < 0.35
    )
    if uncorroborated and score >= 0.35:
        return (
            round(min(score, 0.45), 3),
            "Inconclusive",
            "hybrid_model",
            "The still-image classifier flagged most frames while frame heuristics and "
            "compression signals were clean; the score is capped until independently corroborated.",
        )

    if score < 0.35:
        forgery_type = "Real"
    elif means.get("fft_anomaly", 0.0) > 0.45:
        forgery_type = "GAN_Artifact"
    elif means.get("ela_score", 0.0) > 0.45:
        forgery_type = "Compression_Inconsistency"
    elif score >= 0.55:
        forgery_type = "Diffusion_Generated"
    else:
        forgery_type = "Inconclusive"
    return round(score, 3), forgery_type, "hybrid_model" if model_used else "heuristic", None


def analyze_frame_metrics(img: Image.Image) -> dict[str, float]:
    """Measures all per-frame forensic signals and derives a heuristic anomaly score."""
    rgb = img.convert("RGB").resize((ANALYSIS_SIZE, ANALYSIS_SIZE), Image.Resampling.BILINEAR)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)

    fft_anomaly = compute_fft_frequency_anomaly(rgb)
    ela_score, compression_rate = compute_error_level_analysis(rgb)
    sharpness = compute_laplacian_edge_variance(rgb)
    hf_ratio = _high_frequency_ratio(gray)
    blockiness = _blockiness(gray)
    noise_uniformity = _noise_uniformity(gray)
    chroma_smoothness = _chroma_smoothness(rgb)
    smoothness = _clip01((0.035 - hf_ratio) / 0.035)

    fft_component = _clip01(fft_anomaly / 0.60)
    ela_component = _clip01((ela_score - 0.35) / 0.45)

    heuristic_score = _clip01(
        0.30 * fft_component
        + 0.25 * ela_component
        + 0.20 * smoothness
        + 0.10 * noise_uniformity
        + 0.08 * chroma_smoothness
        + 0.07 * blockiness
    )

    return {
        "fft_anomaly": fft_anomaly,
        "ela_score": ela_score,
        "compression_rate": compression_rate,
        "sharpness": sharpness,
        "high_frequency_ratio": round(hf_ratio, 4),
        "blockiness": round(blockiness, 4),
        "noise_uniformity": round(noise_uniformity, 4),
        "chroma_smoothness": round(chroma_smoothness, 4),
        "smoothness": round(smoothness, 4),
        "heuristic_score": round(heuristic_score, 4),
    }


class HFImageScorer:
    """Lazy Hugging Face image classifier used to score keyframes as AI or human."""

    def __init__(self, model_id: str, device: str = "cpu"):
        self.model_id = model_id
        self.device = device
        self.processor: Any = None
        self.model: Any = None
        self.torch: Any = None
        self.fake_index = 0
        self.fake_label = "artificial"
        self.error: str | None = None
        self._load()

    @property
    def available(self) -> bool:
        return self.model is not None and self.processor is not None

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.torch = torch
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageClassification.from_pretrained(self.model_id)
            self.model.to(self.device)
            self.model.eval()

            id2label = getattr(self.model.config, "id2label", {}) or {}
            for raw_idx, label in id2label.items():
                low = str(label).lower()
                if any(token in low for token in ("artificial", "fake", "deepfake", "synthetic")):
                    self.fake_index = int(raw_idx)
                    self.fake_label = str(label)
                    break
            logger.info(
                "Loaded Hugging Face vision model %s (label '%s', index %s).",
                self.model_id,
                self.fake_label,
                self.fake_index,
            )
        except Exception as e:  # optional dependency or offline model download
            self.error = f"{type(e).__name__}: {e}"
            self.model = None
            self.processor = None
            logger.warning("Hugging Face vision model unavailable (%s): %s", self.model_id, e)

    def score_paths(self, paths: list[str]) -> list[tuple[float, str] | None]:
        """Returns (fake_probability, label) per frame, or None where scoring failed."""
        if not self.available:
            return [None] * len(paths)

        results: list[tuple[float, str] | None] = []
        try:
            for start in range(0, len(paths), HF_BATCH_SIZE):
                batch_paths = paths[start : start + HF_BATCH_SIZE]
                images = []
                keep = []
                for p in batch_paths:
                    try:
                        with Image.open(p) as im:
                            images.append(im.convert("RGB").copy())
                        keep.append(p)
                    except Exception as e:
                        logger.debug("Skipping unreadable frame %s: %s", p, e)
                if not images:
                    results.extend([None] * len(batch_paths))
                    continue

                with self.torch.inference_mode():
                    inputs = self.processor(images=images, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    logits = self.model(**inputs).logits
                    probs = self.torch.softmax(logits, dim=-1)[:, self.fake_index].tolist()

                for prob in probs:
                    label = self.fake_label if prob >= 0.5 else "human"
                    results.append((round(float(prob), 4), label))
                for _ in range(len(batch_paths) - len(images)):
                    results.append(None)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            logger.warning("Hugging Face frame scoring failed: %s", e)
            return [None] * len(paths)

        return results


_HF_SCORERS: dict[str, HFImageScorer] = {}


class LocalVisualScorer:
    """Loads locally trained FaceForensics++ classifier for fast, zero-network artifact scoring."""

    def __init__(self, model_path: Path | None = None):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.threshold = 0.5
        self._load(model_path)

    def _load(self, model_path: Path | None = None) -> None:
        import pickle

        search_paths = [
            model_path,
            Path("data/models/visual_detector_rf.pkl"),
            Path("configs/weights/visual/visual_detector_rf.pkl"),
        ]
        for p in search_paths:
            if p and Path(p).exists():
                try:
                    with open(p, "rb") as f:
                        data = pickle.load(f)
                    self.model = data.get("model")
                    self.scaler = data.get("scaler")
                    self.feature_names = data.get(
                        "feature_names",
                        [
                            "fft_anomaly",
                            "ela_score",
                            "sharpness",
                            "high_frequency_ratio",
                            "blockiness",
                            "noise_uniformity",
                            "chroma_smoothness",
                            "smoothness",
                            "boundary_seam",
                        ],
                    )
                    self.threshold = data.get("optimal_threshold", 0.5)
                    logger.info("Loaded local FaceForensics++ visual detector from %s", p)
                    break
                except Exception as e:
                    logger.debug("Failed loading local visual detector from %s: %s", p, e)

    @property
    def available(self) -> bool:
        return self.model is not None and self.scaler is not None

    def score_metrics(self, metrics: dict[str, float]) -> float | None:
        if not self.available:
            return None
        try:
            vec = [float(metrics.get(k, 0.0)) for k in self.feature_names]
            X = np.array([vec], dtype=np.float32)
            X_scaled = self.scaler.transform(X)
            prob = float(self.model.predict_proba(X_scaled)[0, 1])
            return round(prob, 4)
        except Exception:
            return None


def _get_hf_scorer(model_id: str, device: str) -> HFImageScorer:
    key = f"{model_id}::{device}"
    if key not in _HF_SCORERS:
        _HF_SCORERS[key] = HFImageScorer(model_id=model_id, device=device)
    return _HF_SCORERS[key]


def _frame_reasons(
    metrics: dict[str, float],
    model_prob: float | None,
    model_label: str | None,
    verdict: str,
    score: float,
) -> list[str]:
    reasons: list[str] = []
    if model_prob is not None:
        reasons.append(
            f"Learned classifier ({model_label or 'model'}): {model_prob * 100:.1f}% artificial."
        )
    if metrics["fft_anomaly"] >= 0.20:
        reasons.append(f"FFT periodic-peak anomaly {metrics['fft_anomaly']:.2f}.")
    if metrics["ela_score"] >= 0.35:
        reasons.append(f"ELA recompression mismatch {metrics['ela_score']:.2f}.")
    if metrics["smoothness"] >= 0.25:
        reasons.append(
            f"High-frequency energy ratio {metrics['high_frequency_ratio']:.3f} looks oversmoothed."
        )
    if metrics["noise_uniformity"] >= 0.45:
        reasons.append(f"Near-uniform noise field ({metrics['noise_uniformity']:.2f}).")
    if metrics["chroma_smoothness"] >= 0.35:
        reasons.append(f"Chroma detail is smoother than luma ({metrics['chroma_smoothness']:.2f}).")
    if metrics["blockiness"] >= 0.25:
        reasons.append(f"8x8 block-boundary step {metrics['blockiness']:.2f}.")
    if not reasons:
        reasons.append("No strong synthetic artifact in this frame.")
    reasons.append(f"Frame decision: {verdict} (combined score {score:.2f}).")
    return reasons


class VisualDetector(BaseDetector):
    """Detects pixel-level synthetic artifacts, GAN periodic features, and compression tampering."""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.use_hf = bool(self.config.get("use_hf", settings.hf_visual_enabled))
        self.model_id = str(self.config.get("model_id") or settings.hf_visual_model)
        self.device = str(self.config.get("device") or settings.device)
        self._scorer: HFImageScorer | None = None
        self._local_scorer: LocalVisualScorer = LocalVisualScorer()

    def _scorer_for_run(self) -> HFImageScorer | None:
        if not self.use_hf:
            return None
        if self._scorer is None:
            self._scorer = _get_hf_scorer(self.model_id, self.device)
        return self._scorer

    def analyze(
        self, ingestion: IngestionResult, features: PreprocessedFeatures
    ) -> VisualDetectorResult:
        profile = profile_for_ingestion(ingestion, features.full_transcript_text or "")
        frame_paths = features.enhanced_frame_paths
        if not frame_paths:
            return VisualDetectorResult(
                visual_fake_score=0.15,
                forgery_type="Real",
                compression_rate=0.3,
                mode="heuristic",
                model_error="No extracted keyframes were available to inspect.",
            )

        usable_paths: list[str] = []
        for fp in frame_paths:
            path = Path(fp)
            if path.exists() and path.stat().st_size > 0:
                usable_paths.append(str(path))

        if not usable_paths:
            return VisualDetectorResult(
                visual_fake_score=0.15,
                forgery_type="Real",
                compression_rate=0.3,
                mode="heuristic",
                model_error="Every extracted keyframe was missing or empty.",
            )

        metrics_per_frame: list[dict[str, float]] = []
        for fp in usable_paths:
            try:
                with Image.open(fp) as img:
                    metrics_per_frame.append(analyze_frame_metrics(img))
            except Exception as e:
                logger.debug("Frame analysis error on %s: %s", fp, e)
                metrics_per_frame.append({})

        scorer = self._scorer_for_run()
        model_scores = scorer.score_paths(usable_paths) if scorer else [None] * len(usable_paths)
        local_available = bool(self._local_scorer and self._local_scorer.available)
        model_used = bool(
            (scorer and scorer.available and any(s is not None for s in model_scores))
            or local_available
        )

        is_animated_medium = profile.is_animated
        if not is_animated_medium and usable_paths:
            try:
                from credo.detectors.rag.multimodal_embeddings import get_multimodal_embedder

                embedder = get_multimodal_embedder()
                medium, conf = embedder.classify_visual_medium(usable_paths, max_frames=5)
                if medium == "animation" and conf >= 0.70:
                    is_animated_medium = True
                    logger.info(
                        "Zero-shot visual medium classifier detected animation/drawing (confidence: %.2f)",
                        conf,
                    )
            except Exception as e:
                logger.debug("Visual medium zero-shot classification error: %s", e)

        fps = float(getattr(features, "sampling_fps", 2.0) or 2.0)
        inspections: list[FrameInspection] = []
        frame_scores: list[float] = []

        for idx, (fp, metrics) in enumerate(zip(usable_paths, metrics_per_frame)):
            if not metrics:
                continue
            model_prob, model_label = (
                model_scores[idx] if idx < len(model_scores) else (None, None)
            ) or (
                None,
                None,
            )
            heuristic = float(metrics.get("heuristic_score", 0.0))
            local_prob = self._local_scorer.score_metrics(metrics) if local_available else None

            if model_prob is not None and not is_animated_medium:
                if local_prob is not None:
                    frame_score = 0.50 * float(model_prob) + 0.30 * float(local_prob) + 0.20 * heuristic
                else:
                    frame_score = 0.75 * float(model_prob) + 0.25 * heuristic
            elif local_prob is not None and not is_animated_medium:
                frame_score = 0.70 * float(local_prob) + 0.30 * heuristic
            elif is_animated_medium:
                frame_score = min(heuristic, 0.30)
            else:
                frame_score = heuristic
            frame_score = round(_clip01(frame_score), 4)

            if frame_score >= 0.65:
                verdict = "synthetic"
            elif frame_score >= 0.45:
                verdict = "suspicious"
            elif frame_score < 0.30:
                verdict = "natural"
            else:
                verdict = "inconclusive"

            frame_scores.append(frame_score)
            inspections.append(
                FrameInspection(
                    index=idx,
                    filename=Path(fp).name,
                    timestamp_s=round(idx / fps, 2) if fps > 0 else None,
                    fake_probability=frame_score,
                    heuristic_score=round(heuristic, 4),
                    model_fake_probability=(
                        round(float(model_prob), 4) if model_prob is not None else None
                    ),
                    model_label=model_label,
                    fft_anomaly=round(float(metrics.get("fft_anomaly", 0.0)), 4),
                    ela_score=round(float(metrics.get("ela_score", 0.0)), 4),
                    compression_rate=round(float(metrics.get("compression_rate", 0.0)), 4),
                    sharpness=round(float(metrics.get("sharpness", 0.0)), 4),
                    high_frequency_ratio=round(float(metrics.get("high_frequency_ratio", 0.0)), 4),
                    chroma_smoothness=round(float(metrics.get("chroma_smoothness", 0.0)), 4),
                    noise_uniformity=round(float(metrics.get("noise_uniformity", 0.0)), 4),
                    blockiness=round(float(metrics.get("blockiness", 0.0)), 4),
                    verdict=verdict,
                    reasons=_frame_reasons(metrics, model_prob, model_label, verdict, frame_score),
                )
            )

        if not frame_scores:
            return VisualDetectorResult(
                visual_fake_score=0.15,
                forgery_type="Real",
                compression_rate=0.3,
                mode="heuristic",
                model_error="No keyframe could be decoded for inspection.",
            )

        ordered = sorted(frame_scores, reverse=True)
        top_k = ordered[: min(5, len(ordered))]
        if model_used:
            visual_fake_score = 0.55 * float(np.mean(frame_scores)) + 0.45 * float(np.mean(top_k))
        else:
            visual_fake_score = 0.60 * float(np.mean(frame_scores)) + 0.40 * float(
                np.mean(top_k[:3])
            )
        visual_fake_score = round(_clip01(visual_fake_score), 3)

        means = {
            key: round(float(np.mean([m.get(key, 0.0) for m in metrics_per_frame if m])), 4)
            for key in (
                "fft_anomaly",
                "ela_score",
                "compression_rate",
                "sharpness",
                "high_frequency_ratio",
                "chroma_smoothness",
                "noise_uniformity",
                "blockiness",
                "heuristic_score",
            )
        }
        model_probs = [
            f.model_fake_probability for f in inspections if f.model_fake_probability is not None
        ]
        means["model_mean"] = round(float(np.mean(model_probs)), 4) if model_probs else 0.0
        means["model_max"] = round(float(np.max(model_probs)), 4) if model_probs else 0.0
        means["inspected_frames"] = float(len(inspections))

        visual_fake_score, forgery_type, mode, medium_note = calibrate_visual_medium(
            profile, visual_fake_score, means, model_used, is_animated_medium=is_animated_medium
        )
        suspicious = [i for i, f in enumerate(inspections) if f.fake_probability >= 0.5]
        means["flagged_frames"] = float(len(suspicious))
        means["animated_medium"] = 1.0 if (profile.is_animated or is_animated_medium) else 0.0

        mask_paths: list[str] = []
        masks_dir = (
            Path(usable_paths[0]).parent.parent / "masks" if usable_paths else None
        )
        target_indices = suspicious[:3]
        if not target_indices and visual_fake_score > 0.50 and inspections:
            target_indices = [
                max(inspections, key=lambda inspection: inspection.fake_probability).index
            ]
        if masks_dir:
            masks_dir.mkdir(parents=True, exist_ok=True)
            for idx in target_indices:
                if idx < len(usable_paths):
                    frame_p = usable_paths[idx]
                    frame_name = Path(frame_p).name
                    mask_file = masks_dir / f"mask_{frame_name}"
                    saved = generate_manipulation_mask(frame_p, mask_file)
                    if saved:
                        mask_paths.append(saved)
                        legacy_file = masks_dir / f"mask_f{idx:03d}.png"
                        if not legacy_file.exists():
                            try:
                                shutil.copy2(saved, legacy_file)
                            except Exception:
                                pass

        return VisualDetectorResult(
            visual_fake_score=visual_fake_score,
            forgery_type=forgery_type,
            manipulation_mask_paths=mask_paths,
            compression_rate=means["compression_rate"],
            suspicious_frame_indices=suspicious,
            mode=mode,
            model_id=(
                self.model_id
                if (scorer and scorer.available)
                else ("FaceForensics++ C23 Local Classifier" if local_available else None)
            )
            if mode == "hybrid_model"
            else None,
            model_error=medium_note or (scorer.error if scorer and not model_used else None),
            frame_inspections=inspections,
            signal_summary=means,
        )
