"""Train Visual Forgery & Deepfake Detector on Real FaceForensics++ (C23) Dataset.

Trains a calibrated multi-head visual classifier (PyTorch VisualArtifactNet + Random Forest)
on extracted forensic features:
- 2D FFT azimuthal kurtosis (frequency domain GAN/diffusion periodic anomalies)
- Error Level Analysis (ELA JPEG compression gradient discrepancies)
- Laplacian edge variance and sharpness metrics
- High-frequency DCT energy ratio and blockiness
- Local noise uniformity and chroma channel smoothness
- Facial boundary seam inconsistency (YuNet/Haar blend boundaries)

Outputs model weights to data/models/visual_detector.pth and data/models/visual_detector_rf.pkl,
with full 5-fold cross-validation metrics saved to data/models/visual_detector_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("visual_trainer")

FEATURE_COLS = [
    "fft_anomaly",
    "ela_score",
    "sharpness",
    "high_frequency_ratio",
    "blockiness",
    "noise_uniformity",
    "chroma_smoothness",
    "smoothness",
    "boundary_seam",
]


class VisualArtifactNet(nn.Module):
    """Deep residual MLP for classifying facial & visual manipulation features."""

    def __init__(self, in_features: int = 9, hidden_dim: int = 64, num_classes: int = 2, dropout: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_bn1 = nn.BatchNorm1d(hidden_dim)
        self.res_act1 = nn.GELU()
        self.res_drop1 = nn.Dropout(dropout)

        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_bn2 = nn.BatchNorm1d(hidden_dim)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.bn1(self.fc1(x))))
        residual = h
        h = self.res_drop1(self.res_act1(self.res_bn1(self.res_fc1(h))))
        h = self.res_bn2(self.res_fc2(h))
        h = F.gelu(h + residual)
        return self.head(h)


def train_visual_models(
    csv_path: Path,
    output_dir: Path,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    n_splits: int = 5,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading FaceForensics++ visual metrics from %s...", csv_path)

    df = pd.read_csv(csv_path)
    logger.info("Dataset shape: %s | Categories: %s", df.shape, df["category"].unique().tolist())

    # Fill any missing values with column median
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 0.0

    X_raw = df[FEATURE_COLS].values.astype(np.float32)
    # Binary label: 0 = Authentic, 1 = Fake
    y = (df["label"].values > 0).astype(np.int64)
    categories = df["category"].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw).astype(np.float32)

    logger.info("Starting %d-Fold Stratified Cross-Validation...", n_splits)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    nn_oof_probs = np.zeros(len(df), dtype=np.float32)
    rf_oof_probs = np.zeros(len(df), dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("PyTorch training device: %s", device)

    # Balanced class weights for imbalanced datasets
    num_0 = float(np.sum(y == 0))
    num_1 = float(np.sum(y == 1))
    total = float(len(y))
    weight_0 = total / (2.0 * max(num_0, 1.0))
    weight_1 = total / (2.0 * max(num_1, 1.0))
    class_weights_t = torch.tensor([weight_0, weight_1], dtype=torch.float32, device=device)
    logger.info("Class distribution: Authentic=%d, Manipulated=%d (weights=[%.2f, %.2f])", int(num_0), int(num_1), weight_0, weight_1)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        # 1. Random Forest Fold Model
        rf_fold = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42 + fold)
        rf_fold.fit(X_tr, y_tr)
        rf_oof_probs[val_idx] = rf_fold.predict_proba(X_va)[:, 1]

        # 2. PyTorch Neural Net Fold Model
        X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long)
        X_va_t = torch.tensor(X_va, dtype=torch.float32)
        y_va_t = torch.tensor(y_va, dtype=torch.long)

        train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=batch_size, shuffle=False)

        model = VisualArtifactNet(in_features=len(FEATURE_COLS), hidden_dim=64, num_classes=2).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_t)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

        best_val_loss = float("inf")
        best_fold_weights = None

        for ep in range(1, epochs + 1):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

            model.eval()
            val_loss = 0.0
            fold_preds = []
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    logits = model(bx)
                    loss = criterion(logits, by)
                    val_loss += loss.item() * len(by)
                    probs = torch.softmax(logits, dim=-1)[:, 1]
                    fold_preds.extend(probs.cpu().numpy().tolist())

            val_loss /= len(val_idx)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_fold_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                nn_oof_probs[val_idx] = np.array(fold_preds, dtype=np.float32)

        fold_rf_auc = roc_auc_score(y_va, rf_oof_probs[val_idx])
        fold_nn_auc = roc_auc_score(y_va, nn_oof_probs[val_idx])
        logger.info(
            "  Fold %d/%d: RF ROC-AUC = %.4f | NN ROC-AUC = %.4f (Val Loss = %.4f)",
            fold + 1,
            n_splits,
            fold_rf_auc,
            fold_nn_auc,
            best_val_loss,
        )

    ensemble_probs = 0.5 * rf_oof_probs + 0.5 * nn_oof_probs

    # Compute optimal decision threshold via Youden's J statistic
    fpr, tpr, thresholds = roc_curve(y, ensemble_probs)
    j_scores = tpr - fpr
    optimal_idx = int(np.argmax(j_scores))
    optimal_threshold = round(float(thresholds[optimal_idx]), 4)
    # Clamp to reasonable bounds
    optimal_threshold = max(0.25, min(0.75, optimal_threshold))
    logger.info("Optimal Youden decision threshold: %.4f", optimal_threshold)

    rf_bin = (rf_oof_probs >= optimal_threshold).astype(int)
    nn_bin = (nn_oof_probs >= optimal_threshold).astype(int)
    ensemble_bin = (ensemble_probs >= optimal_threshold).astype(int)

    metrics = {
        "dataset_samples": int(len(df)),
        "optimal_threshold": optimal_threshold,
        "rf_metrics": {
            "roc_auc": round(float(roc_auc_score(y, rf_oof_probs)), 4),
            "pr_auc": round(float(average_precision_score(y, rf_oof_probs)), 4),
            "accuracy": round(float(accuracy_score(y, rf_bin)), 4),
            "f1_score": round(float(f1_score(y, rf_bin, zero_division=0)), 4),
            "precision": round(float(precision_score(y, rf_bin, zero_division=0)), 4),
            "recall": round(float(recall_score(y, rf_bin, zero_division=0)), 4),
            "brier_score": round(float(brier_score_loss(y, rf_oof_probs)), 4),
        },
        "nn_metrics": {
            "roc_auc": round(float(roc_auc_score(y, nn_oof_probs)), 4),
            "pr_auc": round(float(average_precision_score(y, nn_oof_probs)), 4),
            "accuracy": round(float(accuracy_score(y, nn_bin)), 4),
            "f1_score": round(float(f1_score(y, nn_bin, zero_division=0)), 4),
            "precision": round(float(precision_score(y, nn_bin, zero_division=0)), 4),
            "recall": round(float(recall_score(y, nn_bin, zero_division=0)), 4),
            "brier_score": round(float(brier_score_loss(y, nn_oof_probs)), 4),
        },
        "ensemble_metrics": {
            "roc_auc": round(float(roc_auc_score(y, ensemble_probs)), 4),
            "pr_auc": round(float(average_precision_score(y, ensemble_probs)), 4),
            "accuracy": round(float(accuracy_score(y, ensemble_bin)), 4),
            "f1_score": round(float(f1_score(y, ensemble_bin, zero_division=0)), 4),
        },
    }

    # Category breakdown
    class_breakdown: Dict[str, float] = {}
    for cat in np.unique(categories):
        mask = categories == cat
        cat_acc = float(accuracy_score(y[mask], ensemble_bin[mask]))
        class_breakdown[str(cat)] = round(cat_acc, 4)
    metrics["category_accuracy"] = class_breakdown

    logger.info("Overall Results: Ensemble ROC-AUC = %.4f | Accuracy = %.4f | F1 = %.4f",
                metrics["ensemble_metrics"]["roc_auc"],
                metrics["ensemble_metrics"]["accuracy"],
                metrics["ensemble_metrics"]["f1_score"])

    # Train Final Production Models on full dataset
    logger.info("Training Final Production Models on 100% of dataset...")
    final_rf = RandomForestClassifier(n_estimators=150, max_depth=7, class_weight="balanced", random_state=42)
    final_rf.fit(X, y)

    rf_path = output_dir / "visual_detector_rf.pkl"
    with open(rf_path, "wb") as f:
        pickle.dump({
            "model": final_rf,
            "scaler": scaler,
            "feature_names": FEATURE_COLS,
            "optimal_threshold": optimal_threshold,
        }, f)
    logger.info("Saved Random Forest visual model to %s", rf_path)

    # Train Final PyTorch Model
    final_model = VisualArtifactNet(in_features=len(FEATURE_COLS), hidden_dim=64, num_classes=2).to(device)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=1e-3)
    full_loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )
    for ep in range(1, epochs + 1):
        final_model.train()
        for bx, by in full_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = nn.CrossEntropyLoss(weight=class_weights_t)(final_model(bx), by)
            loss.backward()
            optimizer.step()

    pth_path = output_dir / "visual_detector.pth"
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "feature_names": FEATURE_COLS,
            "optimal_threshold": optimal_threshold,
            "architecture": "VisualArtifactNet",
        },
        str(pth_path),
    )
    logger.info("Saved PyTorch visual model to %s", pth_path)

    # Feature Importance
    importance_dict = {
        col: round(float(imp), 4)
        for col, imp in sorted(zip(FEATURE_COLS, final_rf.feature_importances_), key=lambda x: x[1], reverse=True)
    }
    metrics["feature_importance"] = importance_dict
    metrics["feature_columns"] = FEATURE_COLS

    metrics_path = output_dir / "visual_detector_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved visual detection metrics to %s", metrics_path)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FaceForensics++ Visual Artifact Detector")
    parser.add_argument(
        "--csv-path",
        type=str,
        default="data/processed/visual/faceforensics_metrics.csv",
        help="Path to preprocessed FaceForensics++ CSV metrics",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/models",
        help="Directory to persist trained models and metrics",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_visual_models(
        csv_path=Path(args.csv_path),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
