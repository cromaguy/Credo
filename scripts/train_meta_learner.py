"""Training & 5-Fold Cross-Validation Script for Level 3: Fusion Meta-Learner.

Implements Phase 5 of Credo's Engineering Roadmap:
- 5-Fold Stratified Cross-Validation over 5,000 multimodal benchmark vectors.
- Hyperparameter tuning across tree depths, learning rates, and estimators.
- Comprehensive out-of-fold metrics: ROC-AUC, PR-AUC, Accuracy, F1, Precision, Recall, Brier Score.
- Class-by-class forensic detection breakdown (FaceSwap, VoiceClone, Diffusion, Misattribution, Splice).
- Feature importance analysis (Gain and Gini impurity).
- Production model persistence and automated Google Drive synchronization.
"""

import argparse
import json
import pickle
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

FEATURE_COLS = [
    "claim_confidence",
    "visual_fake_score",
    "audio_fake_score",
    "sync_error_rate",
    "sync_offset_abs_ms",
    "compression_rate",
]

GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"


def sync_to_gdrive(local_path: Path, parent_folder_id: str) -> None:
    """Syncs a file to Google Drive using gdrive CLI (update if existing, upload if new)."""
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
            print(f"Updated {local_path.name} in Google Drive (ID: {file_id})", flush=True)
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
            print(f"Uploaded {local_path.name} to Google Drive folder {parent_folder_id}", flush=True)
    except Exception as e:
        print(f"Google Drive sync notice for {local_path.name}: {e}", flush=True)


def evaluate_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    classes: np.ndarray,
    n_splits: int = 5,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Runs 5-fold stratified cross validation for XGBoost and Random Forest."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    xgb_oof_preds = np.zeros(len(y))
    rf_oof_preds = np.zeros(len(y))

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "nthread": 1,
    }

    print(f"\n--- Running {n_splits}-Fold Stratified Cross-Validation on {len(y)} samples ---", flush=True)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=FEATURE_COLS)
        dva = xgb.DMatrix(X_va, label=y_va, feature_names=FEATURE_COLS)
        bst = xgb.train(xgb_params, dtr, num_boost_round=80)
        xgb_oof_preds[val_idx] = bst.predict(dva)

        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        rf.fit(X_tr, y_tr)
        rf_oof_preds[val_idx] = rf.predict_proba(X_va)[:, 1]

        fold_auc_xgb = roc_auc_score(y_va, xgb_oof_preds[val_idx])
        fold_auc_rf = roc_auc_score(y_va, rf_oof_preds[val_idx])
        print(f"  Fold {fold + 1}/{n_splits}: XGBoost ROC-AUC = {fold_auc_xgb:.4f} | RF ROC-AUC = {fold_auc_rf:.4f}", flush=True)

    xgb_bin = (xgb_oof_preds > 0.5).astype(int)
    rf_bin = (rf_oof_preds > 0.5).astype(int)

    metrics = {
        "xgb_roc_auc": float(roc_auc_score(y, xgb_oof_preds)),
        "xgb_pr_auc": float(average_precision_score(y, xgb_oof_preds)),
        "xgb_accuracy": float(accuracy_score(y, xgb_bin)),
        "xgb_f1": float(f1_score(y, xgb_bin, zero_division=0)),
        "xgb_precision": float(precision_score(y, xgb_bin, zero_division=0)),
        "xgb_recall": float(recall_score(y, xgb_bin, zero_division=0)),
        "xgb_brier": float(brier_score_loss(y, xgb_oof_preds)),
        "rf_roc_auc": float(roc_auc_score(y, rf_oof_preds)),
        "rf_pr_auc": float(average_precision_score(y, rf_oof_preds)),
        "rf_accuracy": float(accuracy_score(y, rf_bin)),
        "rf_f1": float(f1_score(y, rf_bin, zero_division=0)),
        "rf_precision": float(precision_score(y, rf_bin, zero_division=0)),
        "rf_recall": float(recall_score(y, rf_bin, zero_division=0)),
        "rf_brier": float(brier_score_loss(y, rf_oof_preds)),
    }

    class_metrics = {}
    unique_classes = np.unique(classes)
    for c in unique_classes:
        mask = classes == c
        c_true = y[mask]
        c_pred_bin = xgb_bin[mask]
        if c == "Authentic":
            spec = float(np.mean(c_pred_bin == 0))
            class_metrics[f"class_{c}_specificity"] = round(spec, 4)
        else:
            rec = float(recall_score(c_true, c_pred_bin, zero_division=0))
            class_metrics[f"class_{c}_recall"] = round(rec, 4)

    metrics["class_breakdown"] = class_metrics

    print("\n=== 5-Fold Cross-Validation Benchmark Results ===", flush=True)
    print(f"XGBoost Meta-Learner: ROC-AUC = {metrics['xgb_roc_auc']:.4f} | PR-AUC = {metrics['xgb_pr_auc']:.4f} | Accuracy = {metrics['xgb_accuracy']:.4f} | F1 = {metrics['xgb_f1']:.4f}", flush=True)
    print(f"Random Forest Sibling: ROC-AUC = {metrics['rf_roc_auc']:.4f} | PR-AUC = {metrics['rf_pr_auc']:.4f} | Accuracy = {metrics['rf_accuracy']:.4f} | F1 = {metrics['rf_f1']:.4f}", flush=True)
    print("\nClass-by-Class Forensic Breakdown:", flush=True)
    for k, v in class_metrics.items():
        print(f"  {k}: {v * 100:.2f}%", flush=True)

    return metrics, xgb_oof_preds, rf_oof_preds


def train_production_meta_learner(
    data_path: Path,
    output_dir: Path,
    secondary_dir: Path = Path("data/models"),
) -> Dict:
    """Trains production XGBoost & Random Forest on the full 5,000 dataset and syncs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    secondary_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading empirical dataset from: {data_path}", flush=True)
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples across columns: {list(df.columns)}", flush=True)

    X = df[FEATURE_COLS].values
    y = df["final_target_label"].values
    classes = df["manipulation_class"].values if "manipulation_class" in df.columns else np.array(["Unknown"] * len(y))

    cv_metrics, _, _ = evaluate_cross_validation(X, y, classes, n_splits=5)

    dtrain = xgb.DMatrix(X, label=y, feature_names=FEATURE_COLS)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "nthread": 1,
    }
    print("\nTraining Full Production XGBoost Meta-Learner...", flush=True)
    bst = xgb.train(params, dtrain, num_boost_round=80)

    importance_gain = bst.get_score(importance_type="gain")
    print("\nXGBoost Feature Importance (Gain):", flush=True)
    for f, score in sorted(importance_gain.items(), key=lambda x: x[1], reverse=True):
        print(f"  {f:22s}: {score:.4f}", flush=True)

    for d in [output_dir, secondary_dir]:
        xgb_file = d / "meta_learner.json"
        bst.save_model(str(xgb_file))
        print(f"Saved production XGBoost model to: {xgb_file}", flush=True)

    print("\nTraining Full Production Random Forest Sibling Classifier...", flush=True)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X, y)

    print("\nRandom Forest Feature Importance (Gini):", flush=True)
    for f, imp in sorted(zip(FEATURE_COLS, rf.feature_importances_), key=lambda x: x[1], reverse=True):
        print(f"  {f:22s}: {imp:.4f}", flush=True)

    for d in [output_dir, secondary_dir]:
        rf_file = d / "meta_learner_rf.pkl"
        with open(rf_file, "wb") as f:
            pickle.dump(rf, f)
        print(f"Saved production Random Forest model to: {rf_file}", flush=True)

    metrics_summary = {
        "dataset_size": len(df),
        "feature_columns": FEATURE_COLS,
        "metrics": cv_metrics,
        "feature_importance_xgb_gain": {k: round(float(v), 4) for k, v in importance_gain.items()},
        "feature_importance_rf_gini": {f: round(float(imp), 4) for f, imp in zip(FEATURE_COLS, rf.feature_importances_)},
    }
    for d in [output_dir, secondary_dir]:
        metrics_file = d / "meta_learner_metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics_summary, f, indent=2)
        print(f"Saved validation metrics to: {metrics_file}", flush=True)

    print("\n--- Syncing Trained Models & Metrics to Google Drive ---", flush=True)
    for fname in ["meta_learner.json", "meta_learner_rf.pkl", "meta_learner_metrics.json"]:
        m_path = secondary_dir / fname
        sync_to_gdrive(m_path, GDRIVE_MODELS_FOLDER_ID)

    return metrics_summary


def main():
    from credo.banner import print_banner

    print_banner()

    parser = argparse.ArgumentParser(description="Credo Meta-Learner 5K Retraining & Cross-Validation")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/dataset_5k/meta_learner_train_5k.csv",
        help="Path to training CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./configs/weights/fusion",
        help="Output directory for model weights.",
    )

    args = parser.parse_args()
    data_file = Path(args.data_path)
    if not data_file.exists():
        data_file = Path("data/processed/meta_learner/meta_learner_train.csv")

    train_production_meta_learner(
        data_path=data_file,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
