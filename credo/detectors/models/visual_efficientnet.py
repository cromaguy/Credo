"""EfficientNet-V2 / B4 secondary voter for visual forgery detection.

Provides a complementary convolutional perspective to the ViT attention heads.
"""

import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)


class EfficientNetClassifierHead:
    """Lazy PyTorch EfficientNet visual classification voter."""

    def __init__(
        self,
        model_id: str = "timm/efficientnet_b4",
        weights_path: Optional[str] = None,
        device: str = "cpu",
    ):
        self.model_id = model_id
        self.weights_path = Path(weights_path) if weights_path else None
        self.device = device
        self.model: Any = None
        self.torch: Any = None
        self.available = False
        self.error: Optional[str] = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.torch = torch
            hf_id = "google/efficientnet-b4" if "timm" in self.model_id else self.model_id
            self.processor = AutoImageProcessor.from_pretrained(hf_id, local_files_only=True)
            self.model = AutoModelForImageClassification.from_pretrained(
                hf_id, local_files_only=True
            )

            if self.weights_path and self.weights_path.exists():
                try:
                    state_dict = torch.load(str(self.weights_path), map_location=self.device)
                    self.model.load_state_dict(state_dict)
                    logger.info("Loaded custom EfficientNet weights from %s", self.weights_path)
                except Exception as w_err:
                    logger.warning("Could not load EfficientNet weights: %s", w_err)

            self.model.to(self.device)
            self.model.eval()
            self.available = True
            logger.info("Loaded EfficientNet classifier (%s).", hf_id)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.available = False
            logger.debug("EfficientNet classifier lazy load skipped: %s", e)

    def score_images(self, images: List[Image.Image]) -> List[Optional[Tuple[float, str]]]:
        """Scores a batch of PIL RGB images."""
        if not self.available or self.model is None or self.torch is None:
            return [None] * len(images)

        try:
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits
                probs = self.torch.softmax(logits, dim=-1)
                fake_index = min(1, logits.shape[-1] - 1)
                fake_probs = probs[:, fake_index].tolist()

            results = []
            for p in fake_probs:
                label = "Synthetic_EfficientNet" if p >= 0.5 else "Authentic_EfficientNet"
                results.append((round(float(p), 4), label))
            return results
        except Exception as e:
            logger.debug("EfficientNet scoring failed: %s", e)
            return [None] * len(images)


_EFF_INSTANCE: Optional[EfficientNetClassifierHead] = None


def get_efficientnet_classifier(
    model_id: str = "timm/efficientnet_b4",
    weights_path: Optional[str] = None,
    device: str = "cpu",
) -> EfficientNetClassifierHead:
    """Returns singleton instance of EfficientNetClassifierHead."""
    global _EFF_INSTANCE
    if _EFF_INSTANCE is None:
        _EFF_INSTANCE = EfficientNetClassifierHead(
            model_id=model_id, weights_path=weights_path, device=device
        )
    return _EFF_INSTANCE
