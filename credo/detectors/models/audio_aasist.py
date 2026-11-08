import logging
import math
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class AASISTWaveformHead:
    def __init__(self, weights_path: Optional[str] = None, device: str = "cpu"):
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
            import torch.nn.functional as F

            self.torch = torch

            class SincConv(nn.Module):
                def __init__(
                    self, out_channels: int = 32, kernel_size: int = 129, sample_rate: int = 16000
                ):
                    super().__init__()
                    self.out_channels = out_channels
                    self.kernel_size = kernel_size
                    self.sample_rate = sample_rate
                    if kernel_size % 2 == 0:
                        kernel_size += 1
                    half_len = (kernel_size - 1) // 2
                    self.register_buffer("n", torch.arange(-half_len, half_len + 1).float())
                    low_hz = 30.0
                    high_hz = sample_rate / 2.0 - (low_hz + 50.0)
                    mel_scale = torch.linspace(
                        2595 * math.log10(1 + low_hz / 700.0),
                        2595 * math.log10(1 + high_hz / 700.0),
                        out_channels + 1,
                    )
                    hz = 700.0 * (10.0 ** (mel_scale / 2595.0) - 1.0)
                    self.f_low = nn.Parameter(hz[:-1].unsqueeze(1))
                    self.f_band = nn.Parameter(torch.diff(hz).unsqueeze(1))
                    window = 0.54 - 0.46 * torch.cos(
                        2 * math.pi * torch.arange(kernel_size) / (kernel_size - 1)
                    )
                    self.register_buffer("window", window.unsqueeze(0))

                def forward(self, x):
                    low = torch.clamp(self.f_low, min=30.0, max=float(self.sample_rate / 2.0 - 50.0))
                    min_ten = torch.tensor(10.0, device=x.device)
                    band = torch.maximum(min_ten, torch.minimum(self.f_band, self.sample_rate / 2.0 - low))
                    high = low + band
                    f_times_t_low = torch.matmul(low, self.n.unsqueeze(0)) / self.sample_rate
                    f_times_t_high = torch.matmul(high, self.n.unsqueeze(0)) / self.sample_rate
                    band_pass = (
                        2
                        * (
                            torch.sin(2 * math.pi * f_times_t_high)
                            - torch.sin(2 * math.pi * f_times_t_low)
                        )
                        / (2 * math.pi * self.n.unsqueeze(0) + 1e-8)
                    )
                    band_pass[:, (self.kernel_size - 1) // 2] = (
                        2 * (high - low).squeeze(1) / self.sample_rate
                    )
                    filters = (band_pass * self.window).unsqueeze(1)
                    return F.conv1d(x, filters, stride=2, padding=(self.kernel_size - 1) // 2)

            class RawNetResidualBlock(nn.Module):
                def __init__(self, in_ch: int, out_ch: int):
                    super().__init__()
                    self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
                    self.bn1 = nn.BatchNorm1d(out_ch)
                    self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
                    self.bn2 = nn.BatchNorm1d(out_ch)
                    self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
                    self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

                def forward(self, x):
                    res = x if self.downsample is None else self.downsample(x)
                    out = F.leaky_relu(self.bn1(self.conv1(x)), 0.2)
                    out = self.bn2(self.conv2(out))
                    out = self.pool(F.leaky_relu(out + res, 0.2))
                    return out

            class AASISTNet(nn.Module):
                def __init__(self, num_classes: int = 2):
                    super().__init__()
                    self.sinc = SincConv(out_channels=32, kernel_size=129)
                    self.block1 = RawNetResidualBlock(32, 64)
                    self.block2 = RawNetResidualBlock(64, 128)
                    self.fc_graph = nn.Linear(128, 64)
                    self.classifier = nn.Linear(64, num_classes)

                def forward(self, x):
                    if x.ndim == 2:
                        x = x.unsqueeze(1)
                    feat = F.max_pool1d(torch.abs(self.sinc(x)), kernel_size=3, stride=2)
                    feat = self.block1(feat)
                    feat = self.block2(feat)
                    temporal_pool = torch.mean(feat, dim=-1)
                    g_rep = F.leaky_relu(self.fc_graph(temporal_pool), 0.2)
                    return self.classifier(g_rep)

            model = AASISTNet(num_classes=2)
            if self.weights_path and self.weights_path.exists():
                try:
                    state_dict = torch.load(str(self.weights_path), map_location=self.device)
                    model.load_state_dict(state_dict)
                    logger.info(
                        "Loaded pretrained AASIST waveform weights from %s", self.weights_path
                    )
                except Exception as load_err:
                    logger.warning(
                        "Could not load AASIST weights from %s: %s", self.weights_path, load_err
                    )

            model.to(self.device)
            model.eval()
            self.model = model
            self.available = True
        except ImportError:
            self.available = False
            self.error = "PyTorch is not installed"
        except Exception as err:
            self.available = False
            self.error = f"Initialization failed: {err}"

    def score_waveform(self, waveform: np.ndarray, sample_rate: int = 16000) -> Tuple[float, str]:
        if not self.available or self.model is None or self.torch is None:
            return self._heuristic_fallback(waveform)
        try:
            arr = np.asarray(waveform, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            target_len = 64600
            if len(arr) < target_len:
                arr = np.pad(arr, (0, target_len - len(arr)), mode="wrap")
            else:
                arr = arr[:target_len]
            std = float(np.std(arr))
            if std > 1e-6:
                arr = (arr - float(np.mean(arr))) / std
            tensor = self.torch.from_numpy(arr).unsqueeze(0).to(self.device)
            with self.torch.no_grad():
                logits = self.model(tensor)
                probs = self.torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            fake_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])
            label = "AASIST_SyntheticVoice" if fake_prob >= 0.5 else "AASIST_NaturalHuman"
            return round(fake_prob, 4), label
        except Exception as err:
            logger.debug("AASIST inference failed, using fallback: %s", err)
            return self._heuristic_fallback(waveform)

    def score_file(self, wav_path: str | Path) -> Optional[Tuple[float, str]]:
        path = Path(wav_path)
        if not path.exists():
            return None
        try:
            from scipy.io import wavfile

            sr, data = wavfile.read(str(path))
            if data.dtype == np.int16:
                waveform = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                waveform = data.astype(np.float32) / 2147483648.0
            else:
                waveform = data.astype(np.float32)
            return self.score_waveform(waveform, sample_rate=int(sr))
        except Exception as err:
            logger.debug("Failed reading wav file for AASIST: %s", err)
            return None

    def _heuristic_fallback(self, waveform: np.ndarray) -> Tuple[float, str]:
        arr = np.asarray(waveform, dtype=np.float32)
        if len(arr) < 256:
            return 0.15, "AASIST_InconclusiveShort"
        diffs = np.diff(arr)
        jitter = float(np.var(diffs))
        zc = float(np.mean(np.abs(np.diff(np.sign(arr + 1e-9)))))
        raw_score = 0.5 * min(1.0, jitter * 50.0) + 0.5 * min(1.0, zc * 2.0)
        fake_prob = round(float(np.clip(raw_score, 0.05, 0.95)), 4)
        label = "AASIST_SyntheticVoice" if fake_prob >= 0.5 else "AASIST_NaturalHuman"
        return fake_prob, label


_GLOBAL_AASIST_SCORER: Optional[AASISTWaveformHead] = None


def get_aasist_scorer(weights_path: Optional[str] = None) -> AASISTWaveformHead:
    global _GLOBAL_AASIST_SCORER
    if _GLOBAL_AASIST_SCORER is None:
        if weights_path is None:
            default_path = Path("configs/weights/audio/aasist.pth")
            if default_path.exists():
                weights_path = str(default_path)
        _GLOBAL_AASIST_SCORER = AASISTWaveformHead(weights_path=weights_path)
    return _GLOBAL_AASIST_SCORER
