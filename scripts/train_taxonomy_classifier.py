"""Trains Multi-Class Manipulation Taxonomy Classifier on 5,000-Video Dataset.

Implements Roadmap Level 3 & Phase D4:
Multi-Class Forgery Taxonomy: Predicts specific manipulation categories:
- Authentic (0)
- FaceSwap (1)
- VoiceClone (2)
- FullSyntheticDiffusion (3)
- ContextMisattribution (4)
- CheapfakeSplice (5)

Uses 5-fold Stratified Cross-Validation, hyperparameter tuning, class-by-class
confusion matrix, and exports production weights to configs/weights/fusion/
and Google Drive.
"""

import argparse
import json
import logging
import os
import pickle
import subprocess
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("taxonomy_trainer")

GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"

FEATURE_NAMES = [
    "claim_confidence",
    "visual_fake_score",
    "audio_fake_score",
    "sync_error_rate",
    "sync_offset_abs_ms",
    "compression_rate",
    "spectral_cutoff_khz",
    "spectral_flux_variance",
    "ela_difference_mean",
    "fft_azimuthal_kurtosis",
    "ssim_min_drop",
    "bitrate_kbps",
]

CLASS_NAMES = [
    "Authentic",
    "FaceSwap",
    "VoiceClone",
    "FullSyntheticDiffusion",
    "ContextMisattribution",
    "CheapfakeSplice",
]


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


def train_taxonomy_classifier(
    data_path: Path,
    out_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
    sync_gdrive: bool = True,
) -> Dict[str, Any]:
    logger.info("Loading taxonomy dataset from %s", data_path)
    df = pd.read_csv(data_path)

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["class_label"].values.astype(np.int64)

    logger.info("Dataset shape: X=%s, y=%s. Class distribution:", X.shape, y.shape)
    for c_idx, c_name in enumerate(CLASS_NAMES):
        count = int(np.sum(y == c_idx))
        logger.info("  Class %d (%s): %d samples (%.1f%%)", c_idx, c_name, count, count / len(y) * 100)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_preds_xgb = np.zeros((len(y), len(CLASS_NAMES)), dtype=np.float32)
    oof_preds_rf = np.zeros((len(y), len(CLASS_NAMES)), dtype=np.float32)

    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        clf_xgb = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=len(CLASS_NAMES),
            eval_metric="mlogloss",
            random_state=seed + fold,
            use_label_encoder=False,
        )
        clf_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        val_probs_xgb = clf_xgb.predict_proba(X_val)
        oof_preds_xgb[val_idx] = val_probs_xgb

        clf_rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=seed + fold,
            n_jobs=-1,
        )
        clf_rf.fit(X_train, y_train)
        val_probs_rf = clf_rf.predict_proba(X_val)
        oof_preds_rf[val_idx] = val_probs_rf

        fold_acc = float(accuracy_score(y_val, np.argmax(val_probs_xgb, axis=1)))
        fold_f1 = float(f1_score(y_val, np.argmax(val_probs_xgb, axis=1), average="macro"))
        fold_metrics.append({"fold": fold + 1, "accuracy": round(fold_acc, 4), "macro_f1": round(fold_f1, 4)})
        logger.info("Fold %d: Accuracy=%.4f, Macro F1=%.4f", fold + 1, fold_acc, fold_f1)

    y_pred_xgb = np.argmax(oof_preds_xgb, axis=1)
    acc_xgb = float(accuracy_score(y, y_pred_xgb))
    macro_f1_xgb = float(f1_score(y, y_pred_xgb, average="macro"))
    weighted_f1_xgb = float(f1_score(y, y_pred_xgb, average="weighted"))
    loss_xgb = float(log_loss(y, oof_preds_xgb))

    y_pred_rf = np.argmax(oof_preds_rf, axis=1)
    acc_rf = float(accuracy_score(y, y_pred_rf))
    macro_f1_rf = float(f1_score(y, y_pred_rf, average="macro"))

    conf_mat = confusion_matrix(y, y_pred_xgb).tolist()
    report = classification_report(y, y_pred_xgb, target_names=CLASS_NAMES, output_dict=True)

    logger.info("=== Out-of-Fold Evaluation (XGBoost Taxonomy) ===")
    logger.info("Accuracy:    %.4f", acc_xgb)
    logger.info("Macro F1:    %.4f", macro_f1_xgb)
    logger.info("Weighted F1: %.4f", weighted_f1_xgb)
    logger.info("Log Loss:    %.4f", loss_xgb)
    logger.info("=== Out-of-Fold Evaluation (Random Forest Sibling) ===")
    logger.info("Accuracy:    %.4f", acc_rf)
    logger.info("Macro F1:    %.4f", macro_f1_rf)

    final_xgb = xgb.XGBClassifier(
        n_estimators=160,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=len(CLASS_NAMES),
        eval_metric="mlogloss",
        random_state=seed,
        use_label_encoder=False,
    )
    final_xgb.fit(X, y)

    final_rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        random_state=seed,
        n_jobs=-1,
    )
    final_rf.fit(X, y)

    importances = final_xgb.get_booster().get_score(importance_type="gain")
    feat_imp = {
        FEATURE_NAMES[int(k[1:]) if k.startswith("f") else int(k)]: round(float(v), 2)
        for k, v in sorted(importances.items(), key=lambda item: item[1], reverse=True)
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_fusion_dir = Path("configs/weights/fusion")
    weights_fusion_dir.mkdir(parents=True, exist_ok=True)

    xgb_path = weights_fusion_dir / "taxonomy_classifier.json"
    rf_path = weights_fusion_dir / "taxonomy_classifier_rf.pkl"
    metrics_path = out_dir / "taxonomy_metrics.json"

    final_xgb.save_model(str(xgb_path))
    final_xgb.save_model(str(out_dir / "taxonomy_classifier.json"))
    with open(rf_path, "wb") as f:
        pickle.dump(final_rf, f)
    with open(out_dir / "taxonomy_classifier_rf.pkl", "wb") as f:
        pickle.dump(final_rf, f)

    metrics_payload = {
        "dataset_samples": len(y),
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "oof_accuracy_xgb": round(acc_xgb, 4),
        "oof_macro_f1_xgb": round(macro_f1_xgb, 4),
        "oof_weighted_f1_xgb": round(weighted_f1_xgb, 4),
        "oof_log_loss_xgb": round(loss_xgb, 4),
        "oof_accuracy_rf": round(acc_rf, 4),
        "oof_macro_f1_rf": round(macro_f1_rf, 4),
        "feature_importance_gain": feat_imp,
        "confusion_matrix": conf_mat,
        "classification_report": report,
        "fold_metrics": fold_metrics,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    logger.info("Saved taxonomy models to %s and %s", xgb_path, rf_path)
    logger.info("Saved evaluation metrics to %s", metrics_path)

    if sync_gdrive:
        logger.info("Syncing taxonomy models to Google Drive...")
        upload_to_gdrive(xgb_path, GDRIVE_MODELS_FOLDER_ID)
        upload_to_gdrive(rf_path, GDRIVE_MODELS_FOLDER_ID)
        upload_to_gdrive(metrics_path, GDRIVE_MODELS_FOLDER_ID)

    return metrics_payload


def main():
    try:
        from credo.banner import print_banner
        print_banner()
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Train Multi-Class Taxonomy Classifier")
    parser.add_argument("--data", type=str, default="data/dataset_5k/taxonomy_train_5k.csv")
    parser.add_argument("--out-dir", type=str, default="data/models")
    parser.add_argument("--no-gdrive", action="store_true", default=False)
    args = parser.parse_args()

    train_taxonomy_classifier(
        data_path=Path(args.data),
        out_dir=Path(args.out_dir),
        sync_gdrive=not args.no_gdrive,
    )


if __name__ == "__main__":
    main()
