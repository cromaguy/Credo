"""Train SyncNet Audio-Visual Synchrony Model on 5,000-Video Dataset.

Trains AudioNet and VisionNet contrastive embeddings to detect lip-to-speech
desynchronization, dubbing, and AI lip-sync generation anomalies (e.g. Wav2Lip).

Exports model weights to configs/weights/syncnet/syncnet.pth and syncs to Google Drive.
"""

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("syncnet_trainer")

GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"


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


def train_syncnet(
    data_path: Path,
    out_dir: Path,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    sync_gdrive: bool = True,
) -> Dict[str, Any]:
    logger.info("Loading SyncNet dataset from %s", data_path)
    data = np.load(str(data_path))
    v_data = data["video_crops"]
    a_data = data["audio_mels"]
    y_data = data["labels"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training device: %s, video shape: %s, audio shape: %s", device, v_data.shape, a_data.shape)

    target_sim = np.where(y_data == 0, 1.0, -1.0).astype(np.float32)

    indices = np.arange(len(y_data))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=y_data)

    v_tr = torch.tensor(v_data[train_idx], dtype=torch.float32)
    a_tr = torch.tensor(a_data[train_idx], dtype=torch.float32)
    y_tr = torch.tensor(target_sim[train_idx], dtype=torch.float32)

    v_va = torch.tensor(v_data[val_idx], dtype=torch.float32)
    a_va = torch.tensor(a_data[val_idx], dtype=torch.float32)
    y_va = torch.tensor(target_sim[val_idx], dtype=torch.float32)
    y_va_binary = y_data[val_idx]

    train_loader = DataLoader(TensorDataset(a_tr, v_tr, y_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(a_va, v_va, y_va), batch_size=batch_size, shuffle=False)

    model = SyncNetArch().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state_dict = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for ba, bv, by in train_loader:
            ba, bv, by = ba.to(device), bv.to(device), by.to(device)
            optimizer.zero_grad()
            cos_sim = model(ba, bv)
            loss = criterion(cos_sim, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(by)
        train_loss /= len(train_idx)

        model.eval()
        val_loss = 0.0
        val_sims = []
        with torch.no_grad():
            for ba, bv, by in val_loader:
                ba, bv, by = ba.to(device), bv.to(device), by.to(device)
                cos_sim = model(ba, bv)
                loss = criterion(cos_sim, by)
                val_loss += loss.item() * len(by)
                val_sims.extend(cos_sim.cpu().numpy().tolist())
        val_loss /= len(val_idx)

        val_sims = np.array(val_sims)
        val_preds_binary = np.where(val_sims > 0.0, 0, 1)

        val_acc = accuracy_score(y_va_binary, val_preds_binary)
        val_f1 = f1_score(y_va_binary, val_preds_binary)
        val_auc = roc_auc_score(y_va_binary, -val_sims)

        logger.info(
            "Epoch %d/%d - Train Loss: %.4f, Val Loss: %.4f, Val Acc: %.4f, Val AUC: %.4f, Val F1: %.4f",
            epoch, epochs, train_loss, val_loss, val_acc, val_auc, val_f1
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state_dict = model.state_dict()

    weights_dir = Path("configs/weights/syncnet")
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_file = weights_dir / "syncnet.pth"
    models_file = out_dir / "syncnet.pth"
    torch.save(best_state_dict, str(weights_file))
    torch.save(best_state_dict, str(models_file))

    metrics = {
        "model_architecture": "SyncNet_3D_AudioVisual_Synchrony",
        "dataset_samples": len(y_data),
        "validation_samples": len(val_idx),
        "final_val_loss": round(float(best_val_loss), 4),
        "val_accuracy": round(float(val_acc), 4),
        "val_roc_auc": round(float(val_auc), 4),
        "val_f1_score": round(float(val_f1), 4),
    }

    metrics_file = out_dir / "syncnet_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved SyncNet weights to %s and %s", weights_file, models_file)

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
    parser = argparse.ArgumentParser(description="Train SyncNet Audio-Visual Synchrony Model")
    parser.add_argument("--data", type=str, default="data/dataset_5k/syncnet_5k.npz")
    parser.add_argument("--out-dir", type=str, default="data/models")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--no-gdrive", action="store_true", default=False)
    args = parser.parse_args()

    train_syncnet(
        data_path=Path(args.data),
        out_dir=Path(args.out_dir),
        epochs=args.epochs,
        sync_gdrive=not args.no_gdrive,
    )


if __name__ == "__main__":
    main()
