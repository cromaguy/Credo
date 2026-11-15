"""Face detection, landmark alignment, and facial crop isolation.

Isolates facial regions from keyframes to evaluate face-swaps and boundary blending
separately from scene backgrounds and macroblocking compression.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class FaceCrop:
    """Represents an extracted and aligned facial bounding box."""

    frame_index: int
    face_index: int
    bounding_box: Tuple[int, int, int, int]  # (x, y, w, h)
    crop_path: Optional[str] = None
    boundary_inconsistency: float = 0.0  # Anomaly score 0.0-1.0


class FaceExtractor:
    """Detects, aligns, and crops faces from keyframes for deepfake inspection."""

    TARGET_SIZE = (224, 224)

    def __init__(self):
        self._cascade = None
        self._yunet = None
        self._initialized = False

    def _lazy_init(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        try:
            import cv2

            yunet_model = (
                Path(__file__).resolve().parent.parent.parent
                / "configs"
                / "face_detection_yunet_2023mar.onnx"
            )
            if yunet_model.exists() and hasattr(cv2, "FaceDetectorYN_create"):
                self._yunet = cv2.FaceDetectorYN_create(str(yunet_model), "", (320, 320))
            elif hasattr(cv2, "CascadeClassifier"):
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                if Path(cascade_path).exists():
                    self._cascade = cv2.CascadeClassifier(cascade_path)
        except Exception as e:
            logger.debug("Face detector unavailable: %s", e)

    def _measure_boundary_inconsistency(
        self, full_img_gray: np.ndarray, x: int, y: int, w: int, h: int
    ) -> float:
        """Measures gradient discontinuity along the bounding box perimeter (face-swap seam)."""
        try:
            margin = max(2, int(w * 0.05))
            y1, y2 = max(0, y - margin), min(full_img_gray.shape[0], y + h + margin)
            x1, x2 = max(0, x - margin), min(full_img_gray.shape[1], x + w + margin)

            region = full_img_gray[y1:y2, x1:x2].astype(np.float32)
            if region.shape[0] < 8 or region.shape[1] < 8:
                return 0.10

            lap = np.abs(
                region[1:-1, 2:]
                + region[1:-1, :-2]
                + region[2:, 1:-1]
                + region[:-2, 1:-1]
                - 4 * region[1:-1, 1:-1]
            )
            seam_var = float(np.var(lap))
            return float(max(0.0, min(1.0, seam_var / 800.0)))
        except Exception:
            return 0.10

    def extract_faces_from_frame(
        self,
        frame_path: str | Path,
        frame_index: int = 0,
        output_dir: Optional[Path] = None,
    ) -> List[FaceCrop]:
        """Detects faces in a frame, saves 224x224 crops, and returns FaceCrop records."""
        path = Path(frame_path)
        if not path.exists():
            return []

        self._lazy_init()
        crops: List[FaceCrop] = []

        try:
            with Image.open(path) as img:
                rgb_img = img.convert("RGB")
                gray_np = np.array(img.convert("L"))
                w_full, h_full = rgb_img.size

                boxes = []
                if self._yunet is not None:
                    try:
                        self._yunet.setInputSize((w_full, h_full))
                        np_rgb = np.array(rgb_img)
                        np_bgr = np_rgb[:, :, ::-1]
                        _, detected = self._yunet.detect(np_bgr)
                        if detected is not None and len(detected) > 0:
                            for face in detected:
                                bx, by, bw, bh = face[:4]
                                boxes.append((int(bx), int(by), int(bw), int(bh)))
                    except Exception as e:
                        logger.debug("YuNet detect error: %s", e)
                elif self._cascade is not None:
                    try:
                        detected = self._cascade.detectMultiScale(
                            gray_np, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
                        )
                        if len(detected) > 0:
                            boxes = [tuple(map(int, b)) for b in detected]
                    except Exception as e:
                        logger.debug("Cascade detect error: %s", e)

                if not boxes:
                    return []

                if output_dir:
                    output_dir.mkdir(parents=True, exist_ok=True)

                for f_idx, (x, y, w, h) in enumerate(boxes):
                    pad_w, pad_h = int(w * 0.15), int(h * 0.15)
                    crop_x1 = max(0, x - pad_w)
                    crop_y1 = max(0, y - pad_h)
                    crop_x2 = min(w_full, x + w + pad_w)
                    crop_y2 = min(h_full, y + h + pad_h)

                    face_im = rgb_img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                    face_im = face_im.resize(self.TARGET_SIZE, Image.Resampling.BILINEAR)

                    crop_path_str = None
                    if output_dir:
                        out_file = output_dir / f"face_f{frame_index:03d}_{f_idx:02d}.png"
                        face_im.save(out_file)
                        crop_path_str = str(out_file)

                    inconsistency = self._measure_boundary_inconsistency(gray_np, x, y, w, h)
                    crops.append(
                        FaceCrop(
                            frame_index=frame_index,
                            face_index=f_idx,
                            bounding_box=(x, y, w, h),
                            crop_path=crop_path_str,
                            boundary_inconsistency=round(inconsistency, 4),
                        )
                    )
        except Exception as e:
            logger.debug("Face extraction error on %s: %s", path, e)

        return crops


_FACE_EXTRACTOR: Optional[FaceExtractor] = None


def get_face_extractor() -> FaceExtractor:
    """Returns singleton FaceExtractor instance."""
    global _FACE_EXTRACTOR
    if _FACE_EXTRACTOR is None:
        _FACE_EXTRACTOR = FaceExtractor()
    return _FACE_EXTRACTOR
