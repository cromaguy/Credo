"""Training script for Level 3: Fusion Meta-Learner (XGBoost / Random Forest)."""

import argparse
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def generate_synthetic_tabular_data(n_samples: int = 1000) -> pd.DataFrame:
    """Synthesizes balanced unimodal and multimodal forensic detector feature vectors."""
    np.random.seed(42)

    labels = np.random.binomial(1, 0.5, n_samples)
    records = []

    for y in labels:
        if y == 0:
            claim_conf = np.random.uniform(0.70, 0.98)
            visual_fake = np.random.uniform(0.02, 0.30)
            audio_fake = np.random.uniform(0.01, 0.25)
            sync_error = np.random.uniform(0.01, 0.20)
            sync_offset = np.random.uniform(0, 50)
        else:
            fake_type = np.random.choice(["visual", "audio", "claim", "multimodal"])
            claim_conf = (
                np.random.uniform(0.10, 0.45)
                if fake_type in ["claim", "multimodal"]
                else np.random.uniform(0.60, 0.90)
            )
            visual_fake = (
                np.random.uniform(0.65, 0.99)
                if fake_type in ["visual", "multimodal"]
                else np.random.uniform(0.05, 0.35)
            )
            audio_fake = (
                np.random.uniform(0.70, 0.99)
                if fake_type in ["audio", "multimodal"]
                else np.random.uniform(0.05, 0.30)
            )
            sync_error = (
                np.random.uniform(0.50, 0.95)
                if fake_type in ["visual", "multimodal"]
                else np.random.uniform(0.05, 0.30)
            )
            sync_offset = (
                np.random.uniform(150, 450)
                if fake_type in ["visual", "multimodal"]
                else np.random.uniform(0, 80)
            )

        compression = np.random.uniform(0.2, 0.8)

        records.append(
            {
                "claim_confidence": claim_conf,
                "visual_fake_score": visual_fake,
                "audio_fake_score": audio_fake,
                "sync_error_rate": sync_error,
                "sync_offset_abs_ms": sync_offset,
                "compression_rate": compression,
                "final_target_label": y,
            }
        )

    return pd.DataFrame(records)


def train_meta_learner(output_dir: Path, data_path: Path | None = None):
    output_dir.mkdir(parents=True, exist_ok=True)
    default_data = Path("data/processed/meta_learner/meta_learner_train.csv")

    if data_path is not None and data_path.exists():
        print(f"Loading training data from: {data_path}")
        df = pd.read_csv(data_path)
    elif default_data.exists():
        print(f"Loading training data from default path: {default_data}")
        df = pd.read_csv(default_data)
    else:
        print("No training CSV found. Bootstrapping initial balanced dataset for meta-learner...")
        df = generate_synthetic_tabular_data(n_samples=1000)

    if len(df) < 50 or df["final_target_label"].nunique() < 2:
        print(
            f"Training CSV has insufficient balanced samples ({len(df)} rows). Bootstrapping balanced dataset..."
        )
        synthetic_df = generate_synthetic_tabular_data(n_samples=1000)
        df = pd.concat([df, synthetic_df], ignore_index=True)

    feature_cols = [
        "claim_confidence",
        "visual_fake_score",
        "audio_fake_score",
        "sync_error_rate",
        "sync_offset_abs_ms",
        "compression_rate",
    ]

    X = df[feature_cols].values
    y = df["final_target_label"].values

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    secondary_dir = Path("data/models")
    secondary_dir.mkdir(parents=True, exist_ok=True)

    try:
        import xgboost as xgb

        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
        dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_cols)

        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "max_depth": 4,
            "learning_rate": 0.05,
            "nthread": 1,
        }

        print("Training XGBoost Meta-Learner (nthread=1)...", flush=True)
        bst = xgb.train(params, dtrain, num_boost_round=60)

        preds = bst.predict(dtest)
        bin_preds = (preds > 0.5).astype(int)
        auc = roc_auc_score(y_test, preds)
        acc = accuracy_score(y_test, bin_preds)
        f1 = f1_score(y_test, bin_preds, zero_division=0)
        prec = precision_score(y_test, bin_preds, zero_division=0)
        rec = recall_score(y_test, bin_preds, zero_division=0)

        print(
            f"XGBoost Metrics: ROC-AUC = {auc:.4f}, Accuracy = {acc:.4f}, F1 = {f1:.4f}, Precision = {prec:.4f}, Recall = {rec:.4f}",
            flush=True,
        )

        for d in [output_dir, secondary_dir]:
            weights_file = d / "meta_learner.json"
            bst.save_model(str(weights_file))
            print(f"Saved XGBoost model to: {weights_file}", flush=True)
    except Exception as e:
        print(f"XGBoost training exception: {e}", flush=True)

    print("Training Random Forest Sibling Classifier...", flush=True)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict_proba(X_test)[:, 1]
    rf_bin = (rf_preds > 0.5).astype(int)
    rf_auc = roc_auc_score(y_test, rf_preds)
    rf_acc = accuracy_score(y_test, rf_bin)
    rf_f1 = f1_score(y_test, rf_bin, zero_division=0)

    print(
        f"Random Forest Metrics: ROC-AUC = {rf_auc:.4f}, Accuracy = {rf_acc:.4f}, F1 = {rf_f1:.4f}",
        flush=True,
    )

    for d in [output_dir, secondary_dir]:
        rf_file = d / "meta_learner_rf.pkl"
        with open(rf_file, "wb") as f:
            pickle.dump(rf, f)
        print(f"Saved Random Forest model to: {rf_file}", flush=True)

    gdrive_models_id = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"
    try:
        res = subprocess.run(
            ["gdrive", "readonly", "ls", gdrive_models_id],
            shell=True,
            capture_output=True,
            text=True,
        )
        remote_files = {}
        for line in res.stdout.strip().splitlines()[2:]:
            parts = line.split()
            if len(parts) >= 2:
                remote_files[parts[1]] = parts[0]

        for fname in ["meta_learner.json", "meta_learner_rf.pkl"]:
            m_path = secondary_dir / fname
            if not m_path.exists():
                continue
            if fname in remote_files:
                fid = remote_files[fname]
                subprocess.run(
                    ["gdrive", "mutate", "update", fid, str(m_path.resolve())],
                    shell=True,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                print(f"Updated {fname} in Google Drive (ID: {fid})", flush=True)
            else:
                subprocess.run(
                    [
                        "gdrive",
                        "mutate",
                        "upload",
                        str(m_path.resolve()),
                        "--parent",
                        gdrive_models_id,
                    ],
                    shell=True,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                print(f"Uploaded {fname} to Google Drive folder {gdrive_models_id}", flush=True)
    except Exception as e:
        print(f"Google drive model sync notice: {e}", flush=True)


def main():
    from credo.banner import print_banner

    print_banner()

    parser = argparse.ArgumentParser(description="Credo Meta-Learner Training")
    parser.add_argument("--data-path", type=str, default=None, help="Path to training CSV file.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./configs/weights/fusion",
        help="Output directory for model weights.",
    )

    args = parser.parse_args()
    train_meta_learner(
        output_dir=Path(args.output_dir),
        data_path=Path(args.data_path) if args.data_path else None,
    )


if __name__ == "__main__":
    main()
