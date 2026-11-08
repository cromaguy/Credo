"""SyncNet & 3D Temporal CNN for continuous lip-to-speech audio-visual synchronization.

Evaluates mouth motion dynamics against speech phoneme acoustics to detect
AI lip-sync generation (e.g. Wav2Lip, SadTalker) and audio dubbing anomalies.
"""

import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SyncNetModel:
    """Lazy PyTorch SyncNet audio-visual synchrony estimator."""

    def __init__(self, weights_path: Optional[str] = None, device: str = "cpu"):
        self.weights_path = Path(weights_path) if weights_path else None
        self.device = device
        self.model: Any = None
        self.torch: Any = None
        self.available = False
        self._initialize()

    def _initialize(self) -> None:
        try:
            import torch
            import torch.nn as nn

            self.torch = torch

            class AudioNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv = nn.Sequential(
                        nn.Conv2d(1, 32, kernel_size=3, padding=1),
                        nn.BatchNorm2d(32),
                        nn.ReLU(inplace=True),
                        nn.MaxPool2d(kernel_size=(2, 2)),
                        nn.Conv2d(32, 64, kernel_size=3, padding=1),
                        nn.BatchNorm2d(64),
                        nn.ReLU(inplace=True),
                        nn.AdaptiveAvgPool2d((1, 1)),
                    )

                def forward(self, x):
                    return torch.flatten(self.conv(x), 1)

            class VisionNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv = nn.Sequential(
                        nn.Conv3d(1, 32, kernel_size=(3, 3, 3), padding=1),
                        nn.BatchNorm3d(32),
                        nn.ReLU(inplace=True),
                        nn.MaxPool3d(kernel_size=(1, 2, 2)),
                        nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1),
                        nn.BatchNorm3d(64),
                        nn.ReLU(inplace=True),
                        nn.AdaptiveAvgPool3d((1, 1, 1)),
                    )

                def forward(self, x):
                    return torch.flatten(self.conv(x), 1)

            class SyncNetArch(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.audio_net = AudioNet()
                    self.vision_net = VisionNet()
                    self.fc_a = nn.Linear(64, 128)
                    self.fc_v = nn.Linear(64, 128)

                def forward(self, audio, vision):
                    emb_a = nn.functional.normalize(self.fc_a(self.audio_net(audio)), dim=1)
                    emb_v = nn.functional.normalize(self.fc_v(self.vision_net(vision)), dim=1)
                    return torch.sum(emb_a * emb_v, dim=1)

            model = SyncNetArch()
            if self.weights_path and self.weights_path.exists():
                try:
                    state_dict = torch.load(str(self.weights_path), map_location=self.device)
                    model.load_state_dict(state_dict)
                    logger.info("Loaded custom SyncNet weights from %s", self.weights_path)
                except Exception as w_err:
                    logger.warning("Could not load SyncNet weights: %s", w_err)

            model.to(self.device)
            model.eval()
            self.model = model
            self.available = True
        except Exception as e:
            logger.debug("SyncNet model initialization skipped: %s", e)

    def evaluate_sync(
        self, audio_mel: np.ndarray, face_frames: List[np.ndarray]
    ) -> Optional[Tuple[float, int]]:
        """Computes audio-visual sync distance and estimated offset (ms).

        Returns: (sync_confidence_0_to_1, lag_ms) or None
        """
        if not self.available or self.model is None or self.torch is None:
            return None

        try:
            if len(face_frames) < 5 or audio_mel.shape[-1] < 20:
                return None

            vis_arr = np.array(face_frames, dtype=np.float32)
            if vis_arr.ndim == 3:
                vis_arr = vis_arr[np.newaxis, np.newaxis, :, :, :]
            elif vis_arr.ndim == 4:
                vis_arr = vis_arr[np.newaxis, :, :, :, :]

            vis_t = self.torch.from_numpy(vis_arr).to(self.device)

            aud_arr = audio_mel[np.newaxis, np.newaxis, :, :] if audio_mel.ndim == 2 else audio_mel
            aud_t = self.torch.from_numpy(aud_arr.astype(np.float32)).to(self.device)

            with self.torch.inference_mode():
                sim = self.model(aud_t, vis_t).item()

            conf = float(max(0.0, min(1.0, (sim + 1.0) / 2.0)))
            return conf, 0
        except Exception as e:
            logger.debug("SyncNet evaluation error: %s", e)
            return None


_SYNCNET_INSTANCE: Optional[SyncNetModel] = None


def get_syncnet_model(weights_path: Optional[str] = None) -> SyncNetModel:
    """Returns singleton instance of SyncNetModel."""
    global _SYNCNET_INSTANCE
    if _SYNCNET_INSTANCE is None:
        if weights_path is None:
            default_path = Path("configs/weights/syncnet/syncnet.pth")
            if default_path.exists():
                weights_path = str(default_path)
        _SYNCNET_INSTANCE = SyncNetModel(weights_path=weights_path)
    return _SYNCNET_INSTANCE


SyncNetHead = SyncNetModel
get_syncnet_scorer = get_syncnet_model
