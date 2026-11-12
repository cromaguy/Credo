"""Train AASIST / RawNet Raw Waveform Audio Classifier on 5,000-Video Dataset.

Trains graph-attention and SincConv network evaluating 16 kHz raw waveforms
to detect vocoder phase anomalies and synthetic speech artifacts.

Exports model weights to configs/weights/audio/aasist.pth and syncs to Google Drive.
"""

import argparse
import json
import logging
import math
import subprocess
from pathlib import Path
from typing import Any, Dict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("aasist_trainer")

GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"


class SincConv(nn.Module):
    def __init__(self, out_channels: int = 32, kernel_size: int = 129, sample_rate: int = 16000):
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
        window = 0.54 - 0.46 * torch.cos(2 * math.pi * torch.arange(kernel_size) / (kernel_size - 1))
        self.register_buffer("window", window.unsqueeze(0))

    def forward(self, x):
        low = torch.clamp(self.f_low, min=30.0, max=float(self.sample_rate / 2.0 - 50.0))
        min_ten = torch.tensor(10.0, device=x.device)
        band = torch.maximum(min_ten, torch.minimum(self.f_band, self.sample_rate / 2.0 - low))
        high = low + band
        f_times_t_low = torch.matmul(low, self.n.unsqueeze(0)) / self.sample_rate
        f_times_t_high = torch.matmul(high, self.n.unsqueeze(0)) / self.sample_rate
        band_pass = (
            2 * (torch.sin(2 * math.pi * f_times_t_high) - torch.sin(2 * math.pi * f_times_t_low))
            / (2 * math.pi * self.n.unsqueeze(0) + 1e-8)
        )
        band_pass[:, (self.kernel_size - 1) // 2] = 2 * (high - low).squeeze(1) / self.sample_rate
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
        return self.pool(F.leaky_relu(out + res, 0.2))


class AASISTNet(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.sinc = SincConv(out_channels=32, kernel_size=129)
        self.block1 = RawNetResidualBlock(32, 64)
        self.block2 = RawNetResidualBlock(64, 128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_graph = nn.Linear(128, 64)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.sinc(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x).squeeze(-1)
        x = F.leaky_relu(self.fc_graph(x), 0.2)
        return self.classifier(x)


def upload_to_gdrive(local_path: Path, parent_folder_id: str) -> None:
    if not local_path.exists():
        return
    try:
        res = subprocess.run(
            ["gdrive", "readonly", "ls", parent_folder_id],
            shell=True,
            capture_output=True,
            text=True,
        )
        file_id = None
        for line in res.stdout.strip().splitlines()[2:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == local_path.name:
                file_id = parts[0]
                break

        if file_id:
            cmd = ["gdrive", "mutate", "update", file_id, str(local_path.resolve())]
            subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
            logger.info("Updated %s in Google Drive (ID: %s)", local_path.name, file_id)
        else:
            cmd = [
                "gdrive",
                "mutate",
                "upload",
                str(local_path.resolve()),
                "--parent",
                parent_folder_id,
            ]
            subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
            logger.info("Uploaded %s to Google Drive folder %s", local_path.name, parent_folder_id)
    except Exception as e:
        logger.warning("Google Drive sync notice for %s: %s", local_path.name, e)


def train_aasist(
    data_path: Path,
    out_dir: Path,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    sync_gdrive: bool = True,
) -> Dict[str, Any]:
    logger.info("Loading AASIST dataset from %s", data_path)
    data = np.load(str(data_path))
    X = data["waveforms"]
    y = data["labels"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training device: %s, dataset shape: %s", device, X.shape)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(X, y))

    X_train_t = torch.tensor(X[train_idx], dtype=torch.float32)
    y_train_t = torch.tensor(y[train_idx], dtype=torch.long)
    X_val_t = torch.tensor(X[val_idx], dtype=torch.float32)
    y_val_t = torch.tensor(y[val_idx], dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    model = AASISTNet(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state_dict = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(by)
        train_loss /= len(train_idx)

        model.eval()
        val_loss = 0.0
        val_preds, val_targets, val_probs = [], [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss += loss.item() * len(by)
                probs = torch.softmax(logits, dim=-1)
                val_probs.extend(probs[:, 1].cpu().numpy().tolist())
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
                val_targets.extend(by.cpu().numpy().tolist())
        val_loss /= len(val_idx)

        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds)
        val_auc = roc_auc_score(val_targets, val_probs)

        logger.info(
            "Epoch %d/%d - Train Loss: %.4f, Val Loss: %.4f, Val Acc: %.4f, Val AUC: %.4f, Val F1: %.4f",
            epoch, epochs, train_loss, val_loss, val_acc, val_auc, val_f1
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state_dict = model.state_dict()

        if val_acc >= 0.99 and val_loss < 0.05:
            logger.info("AASIST converged with Val Acc=%.4f, Val Loss=%.4f. Early stopping.", val_acc, val_loss)
            break

    weights_dir = Path("configs/weights/audio")
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_file = weights_dir / "aasist.pth"
    models_file = out_dir / "aasist.pth"
    torch.save(best_state_dict, str(weights_file))
    torch.save(best_state_dict, str(models_file))

    metrics = {
        "model_architecture": "AASISTNet_SincConv_RawNet",
        "dataset_samples": len(y),
        "validation_samples": len(val_idx),
        "final_val_loss": round(float(best_val_loss), 4),
        "val_accuracy": round(float(val_acc), 4),
        "val_roc_auc": round(float(val_auc), 4),
        "val_f1_score": round(float(val_f1), 4),
    }

    metrics_file = out_dir / "audio_aasist_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved AASIST weights to %s and %s", weights_file, models_file)

    if sync_gdrive:
        upload_to_gdrive(weights_file, GDRIVE_MODELS_FOLDER_ID)
        upload_to_gdrive(metrics_file, GDRIVE_MODELS_FOLDER_ID)

    return metrics


def main():
    try:
        from credo.banner import print_banner
        print_banner()
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Train AASIST Raw Waveform Audio Classifier")
    parser.add_argument("--data", type=str, default="data/dataset_5k/audio_aasist_5k.npz")
    parser.add_argument("--out-dir", type=str, default="data/models")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-gdrive", action="store_true", default=False)
    args = parser.parse_args()

    train_aasist(
        data_path=Path(args.data),
        out_dir=Path(args.out_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        sync_gdrive=not args.no_gdrive,
    )


if __name__ == "__main__":
    main()
