"""Training script for Level 3: Fusion Meta-Learner (XGBoost / Random Forest)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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
        if len(df) < 50 or df["final_target_label"].nunique() < 2:
            print(
                "Default CSV has insufficient balanced samples. Bootstrapping balanced dataset..."
            )
            synthetic_df = generate_synthetic_tabular_data(n_samples=1000)
            df = pd.concat([df, synthetic_df], ignore_index=True)
    else:
        print("No training CSV found. Bootstrapping initial balanced dataset for meta-learner...")
        df = generate_synthetic_tabular_data(n_samples=1000)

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

    try:
        import xgboost as xgb
        from sklearn.metrics import accuracy_score, roc_auc_score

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
        bst = xgb.train(params, dtrain, num_boost_round=50)

        preds = bst.predict(dtest)
        auc = roc_auc_score(y_test, preds)
        acc = accuracy_score(y_test, (preds > 0.5).astype(int))

        print(f"Validation Results: ROC-AUC = {auc:.4f}, Accuracy = {acc:.4f}", flush=True)

        weights_file = output_dir / "meta_learner.json"
        bst.save_model(str(weights_file))
        print(f"Saved model weights to: {weights_file}", flush=True)
    except Exception as e:
        print(
            f"XGBoost training exception ({e}). Falling back to Random Forest...",
            flush=True,
        )
        import pickle

        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, roc_auc_score

        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        rf.fit(X_train, y_train)
        preds = rf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds)
        acc = accuracy_score(y_test, (preds > 0.5).astype(int))
        print(f"Random Forest Validation: ROC-AUC = {auc:.4f}, Accuracy = {acc:.4f}", flush=True)
        weights_file = output_dir / "meta_learner_rf.pkl"
        with open(weights_file, "wb") as f:
            pickle.dump(rf, f)
        print(f"Saved Random Forest model to: {weights_file}", flush=True)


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
