"""ResNet-based deep audio forensic classifier for 128-band log-mel filterbanks.

Evaluates the standard 128-band HTK log-mel filterbank tensor extracted by
``credo/preprocessing/mel_filterbank.py`` to detect deepfake vocal clones, neural
vocoder traces, and synthetic voice acoustics.
"""

import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MelResNet34Head:
    """Lazy PyTorch ResNet classifier for 128-band mel-spectrogram tensors."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: str = "cpu",
    ):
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
            import torch.nn as nn

            self.torch = torch

            class ResidualBlock(nn.Module):
                def __init__(self, channels: int):
                    super().__init__()
                    self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                    self.bn1 = nn.BatchNorm2d(channels)
                    self.relu = nn.ReLU(inplace=True)
                    self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                    self.bn2 = nn.BatchNorm2d(channels)

                def forward(self, x):
                    residual = x
                    out = self.relu(self.bn1(self.conv1(x)))
                    out = self.bn2(self.conv2(out))
                    out += residual
                    return self.relu(out)

            class MelResNet(nn.Module):
                """Mel-spectrogram ResNet architecture optimized for 128-bin inputs."""

                def __init__(self, num_classes: int = 2):
                    super().__init__()
                    self.prep = nn.Sequential(
                        nn.Conv2d(1, 32, kernel_size=(5, 5), stride=(2, 2), padding=2, bias=False),
                        nn.BatchNorm2d(32),
                        nn.ReLU(inplace=True),
                        nn.MaxPool2d(kernel_size=2, stride=2),
                    )
                    self.layer1 = nn.Sequential(
                        nn.Conv2d(32, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False),
                        nn.BatchNorm2d(64),
                        nn.ReLU(inplace=True),
                        ResidualBlock(64),
                    )
                    self.layer2 = nn.Sequential(
                        nn.Conv2d(64, 128, kernel_size=3, stride=(2, 2), padding=1, bias=False),
                        nn.BatchNorm2d(128),
                        nn.ReLU(inplace=True),
                        ResidualBlock(128),
                    )
                    self.pool = nn.AdaptiveAvgPool2d((1, 1))
                    self.fc = nn.Linear(128, num_classes)

                def forward(self, x):
                    x = self.prep(x)
                    x = self.layer1(x)
                    x = self.layer2(x)
                    x = self.pool(x)
                    x = torch.flatten(x, 1)
                    return self.fc(x)

            model = MelResNet(num_classes=2)
            if self.weights_path and self.weights_path.exists():
                try:
                    state_dict = torch.load(str(self.weights_path), map_location=self.device)
                    model.load_state_dict(state_dict)
                    logger.info("Loaded pretrained Mel-ResNet weights from %s", self.weights_path)
                except Exception as load_err:
                    logger.warning(
                        "Could not load weights from %s: %s", self.weights_path, load_err
                    )

            model.to(self.device)
            model.eval()
            self.model = model
            self.available = True
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.available = False
            logger.warning("Mel-ResNet audio classifier initialization skipped: %s", e)

    def score_tensor(self, mel_tensor: np.ndarray) -> Optional[Tuple[float, str]]:
        """Scores a (128, T) or (1, 128, T) mel filterbank numpy array.

        Returns (fake_probability, label) or None if model unavailable.
        """
        if not self.available or self.model is None or self.torch is None:
            return None

        try:
            if mel_tensor.ndim == 2:
                tensor_data = mel_tensor[np.newaxis, np.newaxis, :, :]
            elif mel_tensor.ndim == 3:
                tensor_data = mel_tensor[np.newaxis, :, :, :]
            else:
                tensor_data = mel_tensor

            if tensor_data.shape[-1] < 16:
                return None

            t = self.torch.from_numpy(tensor_data.astype(np.float32)).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(t)
                probs = self.torch.softmax(logits, dim=-1)
                fake_prob = float(probs[0, 1].item())

            label = "Synthetic_Vocoder" if fake_prob >= 0.5 else "Natural_VocalTract"
            return round(fake_prob, 4), label
        except Exception as e:
            logger.debug("Mel-ResNet inference error: %s", e)
            return None

    def score_file(self, mel_path: str | Path) -> Optional[Tuple[float, str]]:
        """Loads .npy mel filterbank file and scores it."""
        path = Path(mel_path)
        if not path.exists():
            return None
        try:
            mel = np.load(str(path))
            return self.score_tensor(mel)
        except Exception as e:
            logger.debug("Failed to load mel filterbank from %s: %s", path, e)
            return None


_MEL_SCORERS: dict[str, MelResNet34Head] = {}


def get_mel_resnet_scorer(
    weights_path: Optional[str] = None, device: str = "cpu"
) -> MelResNet34Head:
    """Returns singleton instance of MelResNet34Head."""
    if weights_path is None:
        default_path = Path("configs/weights/audio/mel_resnet.pth")
        if default_path.exists():
            weights_path = str(default_path)
    key = f"{weights_path}::{device}"
    if key not in _MEL_SCORERS:
        _MEL_SCORERS[key] = MelResNet34Head(weights_path=weights_path, device=device)
    return _MEL_SCORERS[key]
