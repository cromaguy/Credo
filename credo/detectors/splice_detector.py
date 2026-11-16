"""Level 2.4: Temporal & Spatial Splice Detector with real SSIM cut & A/V sync tracking."""

import logging
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
from PIL import Image

from credo.schemas import IngestionResult, PreprocessedFeatures, SpliceDetectorResult

from .base import BaseDetector

logger = logging.getLogger(__name__)

NORMAL_CUT_RATE = 1.0
SYNC_MIN_SAMPLING_FPS = 2.0


def compute_frame_ssim(arr1: np.ndarray, arr2: np.ndarray) -> float:
    """
    Computes Structural Similarity Index (SSIM) between two grayscale frames.
    Returns value between 0.0 (completely dissimilar) and 1.0 (identical).
    """
    if arr1.shape != arr2.shape:
        return 0.5

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = np.mean(arr1)
    mu2 = np.mean(arr2)
    sigma1_sq = np.var(arr1)
    sigma2_sq = np.var(arr2)
    sigma12 = np.mean((arr1 - mu1) * (arr2 - mu2))

    numerator = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1**2 + mu2**2 + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim = float(numerator / (denominator + 1e-8))
    return max(0.0, min(1.0, ssim))


def detect_frame_cuts_and_ssim(
    frame_paths: List[str], fps: float = 2.0, ssim_cut_threshold: float = 0.65
) -> Tuple[bool, List[float], float]:
    """
    Tracks frame-to-frame SSIM drops to identify cuts and scene transitions.
    Distinguishes natural editing transitions from anomalous high-frequency micro-splicing.
    Returns: (cut_flag, cut_timestamps_seconds, cut_anomaly_score), where the flag and
    score are None when the frame rate is too low to compare adjacent frames.
    """
    if len(frame_paths) < 2:
        return None, [], None

    if fps < 0.5:
        return None, [], None

    cut_timestamps: List[float] = []
    prev_gray = None

    for i, fp in enumerate(frame_paths):
        path = Path(fp)
        if not path.exists():
            continue
        try:
            with Image.open(path) as img:
                curr_gray = np.array(img.convert("L").resize((64, 64)), dtype=np.float32)

                if prev_gray is not None:
                    ssim_val = compute_frame_ssim(prev_gray, curr_gray)
                    if ssim_val < ssim_cut_threshold:
                        t_sec = round(i / fps, 2)
                        cut_timestamps.append(t_sec)

                prev_gray = curr_gray
        except Exception as e:
            logger.debug(f"Error computing frame cut for {fp}: {e}")

    has_cuts = len(cut_timestamps) > 0
    duration_s = max(1.0, len(frame_paths) / fps)
    cut_frequency = len(cut_timestamps) / duration_s

    if cut_frequency <= NORMAL_CUT_RATE:
        cut_anomaly = 0.10 if has_cuts else 0.05
    else:
        cut_anomaly = min(1.0, 0.10 + (cut_frequency - NORMAL_CUT_RATE) * 0.45)

    return has_cuts, cut_timestamps, round(cut_anomaly, 4)


def estimate_av_sync_offset(
    wav_path: str, frame_paths_or_count: Union[List[str], int], fps: float = 2.0
) -> Tuple[int, float | None]:
    """
    Estimates audio-visual synchronization offset via visual motion and acoustic envelope correlation.
    Returns: (sync_offset_ms, sync_error_rate), or a None error when the frames are too sparse
    to resolve a lag (sampled sparsely across a long video, one frame can cover minutes).
    """
    if fps < SYNC_MIN_SAMPLING_FPS:
        return 0, None

    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        return 0, None

    motion_series: List[float] = []
    if isinstance(frame_paths_or_count, list):
        prev_arr = None
        for fp in frame_paths_or_count:
            f_path = Path(fp)
            if not f_path.exists():
                continue
            try:
                with Image.open(f_path) as img:
                    arr = np.array(img.convert("L").resize((64, 64)), dtype=np.float32)
                    if prev_arr is not None:
                        diff = float(np.mean(np.abs(arr - prev_arr)))
                        motion_series.append(diff)
                    prev_arr = arr
            except Exception:
                pass
    else:
        motion_series = [1.0] * max(1, frame_paths_or_count - 1)

    if len(motion_series) < 2:
        return 0, None

    try:
        sample_rate, audio = wavfile.read(str(path))
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = np.abs(audio.astype(np.float32))

        samples_per_frame = int(sample_rate / fps)
        num_windows = min(len(motion_series), len(audio) // samples_per_frame)
        if num_windows < 2:
            return 0, None

        audio_env = np.array(
            [
                np.mean(audio[w * samples_per_frame : (w + 1) * samples_per_frame])
                for w in range(num_windows)
            ]
        )
        visual_motion = np.array(motion_series[:num_windows])

        std_a = np.std(audio_env)
        std_v = np.std(visual_motion)
        if std_a > 1e-4 and std_v > 1e-4:
            a_norm = (audio_env - np.mean(audio_env)) / std_a
            v_norm = (visual_motion - np.mean(visual_motion)) / std_v

            corr = signal.correlate(a_norm, v_norm, mode="full")
            lags = signal.correlation_lags(len(a_norm), len(v_norm), mode="full")

            max_lag_frames = int(1.0 * fps)
            valid_mask = np.abs(lags) <= max_lag_frames
            if np.any(valid_mask):
                best_lag_frames = lags[valid_mask][np.argmax(corr[valid_mask])]
                sync_offset_ms = int((best_lag_frames / fps) * 1000)
            else:
                sync_offset_ms = 0
        else:
            sync_offset_ms = 0

        frame_ms = 1000.0 / fps
        if abs(sync_offset_ms) <= frame_ms:
            sync_error_rate = 0.10
        else:
            sync_error_rate = min(1.0, 0.10 + (abs(sync_offset_ms) - frame_ms) / 800.0)

        return sync_offset_ms, round(sync_error_rate, 3)
    except Exception as e:
        logger.debug(f"A/V sync estimation error: {e}")
        return 0, None


def cap_splice_for_profile(error: float, profile) -> float:
    """Editorial cuts and staged timing are expected in performance/animation."""
    if getattr(profile, "is_performance", False) or getattr(profile, "is_animated", False):
        return min(error, 0.30)
    return error


class SpliceDetector(BaseDetector):
    """Detects temporal cuts, frame splices, and audio-video desynchronization."""

    def analyze(
        self, ingestion: IngestionResult, features: PreprocessedFeatures
    ) -> SpliceDetectorResult:
        from credo.content_profile import profile_for_ingestion

        profile = profile_for_ingestion(ingestion, features.full_transcript_text or "")
        sampling_fps = getattr(features, "sampling_fps", 2.0) or 2.0
        frame_paths = features.enhanced_frame_paths
        wav_path = features.conditioned_audio_path or ""

        has_cuts, cut_timestamps, cut_anomaly = detect_frame_cuts_and_ssim(
            frame_paths=frame_paths, fps=sampling_fps
        )

        sync_offset_ms, sync_error_rate = estimate_av_sync_offset(
            wav_path=wav_path, frame_paths_or_count=frame_paths, fps=sampling_fps
        )

        cuts_measurable = cut_anomaly is not None
        sync_measurable = sync_error_rate is not None

        if sync_measurable and cuts_measurable:
            combined_error = 0.6 * float(sync_error_rate) + 0.4 * float(cut_anomaly)
        elif sync_measurable:
            combined_error = float(sync_error_rate)
        elif cuts_measurable:
            combined_error = float(cut_anomaly)
        else:
            combined_error = 0.5

        notes: list[str] = []
        if not cuts_measurable:
            notes.append(
                f"Cut detection skipped: {len(frame_paths)} frames sampled at "
                f"{sampling_fps:.4f} fps is too sparse to compare adjacent frames."
            )
        if not sync_measurable:
            notes.append(
                f"A/V sync skipped: {sampling_fps:.4f} fps is below the 2 fps minimum."
            )

        raw_error = max(0.0, min(1.0, combined_error))
        if cuts_measurable or sync_measurable:
            combined_error = cap_splice_for_profile(raw_error, profile)
            if combined_error < raw_error:
                notes.append(
                    f"{profile.label} content: {len(cut_timestamps)} cut(s) are treated as "
                    "editorial/performance timing, not tampering."
                )

        return SpliceDetectorResult(
            sync_error_rate=round(combined_error, 3),
            sync_offset_ms=sync_offset_ms,
            sync_measurable=sync_measurable,
            cuts_measurable=cuts_measurable,
            ssim_drop_flag=bool(has_cuts),
            cut_timestamps_seconds=cut_timestamps,
            notes=notes,
        )
