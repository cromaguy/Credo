"""Train Dynamic Platform & Bitrate Calibrator on 5,000-Video Dataset.

Implements Roadmap Level 3 & Phase A3:
Adjusts feature weights and applies dynamic compression discounts dynamically
based on detected platform container, resolution (360p to 1080p), and bitrate
(e.g., lower visual false-positive penalty on high-compression TikTok/WhatsApp clips).

Exports calibration weights to configs/weights/fusion/platform_calibrator.json and Google Drive.
"""

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("platform_calibrator")

GDRIVE_MODELS_FOLDER_ID = "1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh"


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


def train_calibrator(
    data_path: Path,
    out_dir: Path,
    sync_gdrive: bool = True,
) -> Dict[str, Any]:
    logger.info("Loading platform calibration dataset from %s", data_path)
    df = pd.read_csv(data_path)

    platform_group = df[df["is_manipulated"] == 0].groupby("platform")["compression_penalty"].mean().to_dict()
    resolution_group = df[df["is_manipulated"] == 0].groupby("resolution")["compression_penalty"].mean().to_dict()

    res_map = {"360p": 360, "480p": 480, "720p": 720, "1080p": 1080}
    df["res_num"] = df["resolution"].map(res_map)

    X = df[["bitrate_kbps", "res_num"]].values
    y = df["compression_penalty"].values

    reg = Ridge(alpha=1.0)
    reg.fit(X, y)
    y_pred = reg.predict(X)

    r2 = float(r2_score(y, y_pred))
    mse = float(mean_squared_error(y, y_pred))

    logger.info("Platform Calibrator Fit: R2=%.4f, MSE=%.4f", r2, mse)

    calibrator_config = {
        "model_type": "PlatformAwareBitrateCalibrator",
        "dataset_samples": len(df),
        "bitrate_coefficient": round(float(reg.coef_[0]), 8),
        "resolution_coefficient": round(float(reg.coef_[1]), 8),
        "intercept": round(float(reg.intercept_), 6),
        "platform_mean_compression": {k: round(float(v), 4) for k, v in platform_group.items()},
        "resolution_mean_compression": {k: round(float(v), 4) for k, v in resolution_group.items()},
        "fit_metrics": {
            "r2_score": round(r2, 4),
            "mse": round(mse, 6),
        },
    }

    weights_dir = Path("configs/weights/fusion")
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    calib_weights = weights_dir / "platform_calibrator.json"
    models_file = out_dir / "platform_calibrator.json"

    with open(calib_weights, "w", encoding="utf-8") as f:
        json.dump(calibrator_config, f, indent=2)
    with open(models_file, "w", encoding="utf-8") as f:
        json.dump(calibrator_config, f, indent=2)

    logger.info("Saved platform calibrator to %s", calib_weights)

    if sync_gdrive:
        upload_to_gdrive(calib_weights, GDRIVE_MODELS_FOLDER_ID)

    return calibrator_config


def main():
    try:
        from credo.banner import print_banner
        print_banner()
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Train Dynamic Platform Calibrator")
    parser.add_argument("--data", type=str, default="data/dataset_5k/platform_calibration_5k.csv")
    parser.add_argument("--out-dir", type=str, default="data/models")
    parser.add_argument("--no-gdrive", action="store_true", default=False)
    args = parser.parse_args()

    train_calibrator(
        data_path=Path(args.data),
        out_dir=Path(args.out_dir),
        sync_gdrive=not args.no_gdrive,
    )


if __name__ == "__main__":
    main()
