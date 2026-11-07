"""Vision Transformer (ViT-B/16) deepfake classification head.

Evaluates keyframes and face crops using vit_base_patch16_224 to detect transformer-based
and diffusion-generated image synthesis artifacts.
"""

import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)


class ViTClassifierHead:
    """Lazy PyTorch / Transformers ViT-B/16 image classification head."""

    def __init__(
        self,
        model_id: str = "google/vit-base-patch16-224",
        weights_path: Optional[str] = None,
        device: str = "cpu",
    ):
        self.model_id = model_id
        self.weights_path = Path(weights_path) if weights_path else None
        self.device = device
        self.processor: Any = None
        self.model: Any = None
        self.torch: Any = None
        self.available = False
        self.fake_index = 1
        self.error: Optional[str] = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.torch = torch
            self.processor = AutoImageProcessor.from_pretrained(
                self.model_id, local_files_only=True
            )
            self.model = AutoModelForImageClassification.from_pretrained(
                self.model_id, local_files_only=True
            )

            if self.weights_path and self.weights_path.exists():
                try:
                    state_dict = torch.load(str(self.weights_path), map_location=self.device)
                    self.model.load_state_dict(state_dict)
                    logger.info("Loaded custom ViT weights from %s", self.weights_path)
                except Exception as w_err:
                    logger.warning(
                        "Could not load ViT weights from %s: %s", self.weights_path, w_err
                    )

            self.model.to(self.device)
            self.model.eval()

            id2label = getattr(self.model.config, "id2label", {}) or {}
            for raw_idx, label in id2label.items():
                low = str(label).lower()
                if any(tok in low for tok in ("artificial", "fake", "synthetic", "deepfake")):
                    self.fake_index = int(raw_idx)
                    break

            self.available = True
            logger.info("Loaded ViT-B/16 vision classifier (%s).", self.model_id)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.available = False
            logger.debug("ViT-B/16 classifier lazy load skipped: %s", e)

    def score_images(self, images: List[Image.Image]) -> List[Optional[Tuple[float, str]]]:
        """Scores a batch of PIL RGB images."""
        if not self.available or self.model is None:
            return [None] * len(images)

        try:
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits
                probs = self.torch.softmax(logits, dim=-1)
                fake_probs = probs[:, self.fake_index].tolist()

            results = []
            for p in fake_probs:
                label = "Synthetic_ViT" if p >= 0.5 else "Authentic_ViT"
                results.append((round(float(p), 4), label))
            return results
        except Exception as e:
            logger.debug("ViT scoring failed: %s", e)
            return [None] * len(images)


_VIT_INSTANCE: Optional[ViTClassifierHead] = None


def get_vit_classifier(
    model_id: str = "google/vit-base-patch16-224",
    weights_path: Optional[str] = None,
    device: str = "cpu",
) -> ViTClassifierHead:
    """Returns singleton instance of ViTClassifierHead."""
    global _VIT_INSTANCE
    if _VIT_INSTANCE is None:
        _VIT_INSTANCE = ViTClassifierHead(
            model_id=model_id, weights_path=weights_path, device=device
        )
    return _VIT_INSTANCE
