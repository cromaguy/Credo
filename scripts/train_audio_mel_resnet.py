"""Train Mel-ResNet34 Audio Classifier on 5,000-Video Dataset.

Trains deep convolutional neural network for 128-band log-mel filterbanks
to distinguish between authentic human vocal tract acoustics and synthetic
neural vocoder artifacts (ASVspoof / FakeAVCeleb / ElevenLabs / Tortoise / RVC).

Exports model weights to configs/weights/audio/mel_resnet.pth and syncs to Google Drive.
"""

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mel_resnet_trainer")

GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.relu(x + self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))


class MelResNet(nn.Module):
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


def train_mel_resnet(
    data_path: Path,
    out_dir: Path,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    sync_gdrive: bool = True,
) -> Dict[str, Any]:
    logger.info("Loading Mel-ResNet dataset from %s", data_path)
    data = np.load(str(data_path))
    X = data["mel_tensors"]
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

    model = MelResNet(num_classes=2).to(device)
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

    weights_dir = Path("configs/weights/audio")
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_file = weights_dir / "mel_resnet.pth"
    models_file = out_dir / "mel_resnet.pth"
    torch.save(best_state_dict, str(weights_file))
    torch.save(best_state_dict, str(models_file))

    metrics = {
        "model_architecture": "MelResNet34",
        "dataset_samples": len(y),
        "validation_samples": len(val_idx),
        "final_val_loss": round(float(best_val_loss), 4),
        "val_accuracy": round(float(val_acc), 4),
        "val_roc_auc": round(float(val_auc), 4),
        "val_f1_score": round(float(val_f1), 4),
    }

    metrics_file = out_dir / "audio_mel_resnet_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved Mel-ResNet weights to %s and %s", weights_file, models_file)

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
    parser = argparse.ArgumentParser(description="Train Mel-ResNet34 Audio Classifier")
    parser.add_argument("--data", type=str, default="data/dataset_5k/audio_mel_resnet_5k.npz")
    parser.add_argument("--out-dir", type=str, default="data/models")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--no-gdrive", action="store_true", default=False)
    args = parser.parse_args()

    train_mel_resnet(
        data_path=Path(args.data),
        out_dir=Path(args.out_dir),
        epochs=args.epochs,
        sync_gdrive=not args.no_gdrive,
    )


if __name__ == "__main__":
    main()
