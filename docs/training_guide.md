# Credo Training and Calibration Guide

This guide covers the training scripts, the data they consume, and how the resulting files are (and are not) loaded at runtime.

> **Read this first.** The training data shipped with the repository is a **generated bootstrap suite**, not a measured corpus. Each class is produced by drawing values from fixed NumPy ranges in `scripts/build_roadmap_datasets_5k.py`. A classifier trained on it learns those ranges. Perfect validation scores are therefore expected and say nothing about accuracy on real video. Do not quote them as field performance. Building a measured evaluation set is the first item in [ROADMAP.md](../ROADMAP.md#3-prioritised-next-steps).

---

## 1. What trains, and on what

| Component | Trainer | Input | Output |
|---|---|---|---|
| Binary fusion meta-learner | `scripts/train_meta_learner.py` | 6-dimensional feature vector | `configs/weights/fusion/meta_learner.json`, `meta_learner_rf.pkl` |
| Six-class taxonomy | `scripts/train_taxonomy_classifier.py` | 12 signal columns | `taxonomy_classifier.json`, `taxonomy_classifier_rf.pkl` |
| Mel-ResNet34 | `scripts/train_audio_mel_resnet.py` | 128-band log-mel tensors | `audio/mel_resnet.pth` |
| AASIST / RawNet | `scripts/train_audio_aasist.py` | 16 kHz raw waveforms | `audio/aasist.pth` |
| SyncNet | `scripts/train_syncnet.py` | Paired mouth crops + mel slices | `syncnet/syncnet.pth` |
| Platform calibrator | `scripts/train_platform_calibrator.py` | Platform, bitrate, resolution, compression | `fusion/platform_calibrator.json` |

---

## 2. Generating the bootstrap suite

```bash
python scripts/build_roadmap_datasets_5k.py
```

Defaults: reads `data/dataset_5k/master_manifest.csv` when present, expands the manifest with synthetic rows to the target count, and writes five files to `data/dataset_5k/`:

| File | Shape / rows |
|---|---|
| `taxonomy_train_5k.csv` | 5,000 rows, 6 classes (50% Authentic, 10% each of the other five) |
| `audio_mel_resnet_5k.npz` | `mel_tensors (N, 1, 128, 64)`, `labels (N,)` |
| `audio_aasist_5k.npz` | `waveforms (N, 1, 24000)`, `labels (N,)` |
| `syncnet_5k.npz` | `video_crops (N, 1, 5, 32, 32)`, `audio_mels (N, 1, 128, 20)`, `labels (N,)` |
| `platform_calibration_5k.csv` | 5,000 rows, platform/bitrate/resolution/compression |

Useful flags: `--manifest PATH` and `--target N`. The script also attempts a Google Drive upload through the `gdrive` CLI; a missing CLI only logs a notice.

Two path conventions exist in the docs and scripts. The generator writes to `data/dataset_5k/`; some trainers and older instructions refer to `data/processed/<modality>/`. Point the trainer at the file that actually exists rather than copying files around.

### What each generated class looks like

The generator fixes a plausible feature range per class, for example:

- `FaceSwap`: visual 0.70–0.98, sync error 0.40–0.90, ELA difference 18.5–42.0.
- `VoiceClone`: audio 0.76–0.99, cutoff 5.8–7.8 kHz, flux variance 0.01–0.12.
- `Authentic`: claim 0.75–0.99, visual <= 0.40, audio <= 0.35.

These are hand-chosen separations, not measurements. A model can reach 1.0000 ROC-AUC by learning them, which is why the reported scores are a generator check.

---

## 3. Training commands

```bash
# Binary meta-learner
python scripts/train_meta_learner.py \
  --data-path data/processed/meta_learner/meta_learner_train_5k.csv \
  --output-dir configs/weights/fusion

# Six-class taxonomy
python scripts/train_taxonomy_classifier.py \
  --data-path data/dataset_5k/taxonomy_train_5k.csv \
  --output-dir configs/weights/fusion

# Mel-ResNet34
python scripts/train_audio_mel_resnet.py \
  --data-path data/dataset_5k/audio_mel_resnet_5k.npz \
  --epochs 10 --batch-size 64 --lr 0.001

# AASIST
python scripts/train_audio_aasist.py \
  --data-path data/dataset_5k/audio_aasist_5k.npz \
  --epochs 5 --batch-size 64 --lr 0.0005

# SyncNet
python scripts/train_syncnet.py \
  --data-path data/dataset_5k/syncnet_5k.npz \
  --epochs 10 --batch-size 32 --lr 0.0005

# Platform calibrator
python scripts/train_platform_calibrator.py \
  --data-path data/dataset_5k/platform_calibration_5k.csv \
  --output-dir configs/weights/fusion
```

Each trainer writes to `configs/weights/` by default and prints fold-level metrics.

---

## 4. Reported metrics and what they mean

From `configs/weights/fusion/meta_learner_metrics.json`:

- XGBoost: ROC-AUC 1.0000, accuracy 1.0000, Brier 0.00016.
- Random Forest: ROC-AUC 1.0000, accuracy 1.0000, Brier 0.00158.
- Feature gain is dominated by `claim_confidence`, then `sync_offset_abs_ms` and `sync_error_rate`.

From the other trainers: taxonomy out-of-fold accuracy and macro-F1 1.0000; Mel-ResNet34 and AASIST 1.0000 ROC-AUC; SyncNet 0.9990 accuracy and 1.0000 ROC-AUC; platform calibrator R² = 0.5239.

Read these as follows:

- The first six are separability checks on generated data. They do not survive contact with a real clip.
- The calibrator's R² of 0.52 is the only metric that is not near-perfect, and it reflects a coarse linear fit on generated platform data. It has not been validated against measured compression.
- None of these numbers appears in the project report as field accuracy. The report states them as bootstrap values with the caveat.

---

## 5. Runtime loading (verified)

| Artefact | Loaded by | Behaviour |
|---|---|---|
| `fusion/meta_learner.json` | `MetaLearner._load_model` | XGBoost inference; guards applied |
| `fusion/meta_learner_rf.pkl` | `MetaLearner._load_model` | Used only if the booster is missing or fails |
| `audio/mel_resnet.pth` | `AudioDetector` via `get_mel_resnet_scorer` | Scored when the file exists |
| `audio/aasist.pth` | `AudioDetector` via `get_aasist_scorer` | Scored when the file exists |
| `syncnet/syncnet.pth` | Nothing at runtime | `SpliceDetector` does not import it |
| `fusion/taxonomy_classifier.json` | Nothing at runtime | No caller outside the trainer |
| `fusion/platform_calibrator.json` | Nothing at runtime | No caller outside the trainer |
| ViT / EfficientNet heads | Nothing at runtime | Defined but not called |

### Known defect: missing audio weights

`MelResNet34Head._initialize` constructs the network first, loads the state dict only if the path exists, and then sets `available = True` regardless. When the weight file is missing or fails to load, the detector can therefore score with randomly initialised weights instead of falling back to heuristics. This contradicts the fail-loud policy and should be fixed before the audio neural path is trusted. The detector does now derive `voice_clone_label` and `vocoder_type` from the post-blend score, so a blended probability can no longer yield a human label on a flagged track. AASIST avoids the worst case by using a heuristic fallback, but that fallback is labelled as an AASIST score, which is also misleading.

---

## 6. Runtime safety guards

- **Saturation:** the booster is bypassed when `P(fake) < 0.05` or `> 0.95`.
- **Disagreement:** bypassed when `|credibility_model - score_rule| > 0.25`.
- **Non-compensatory clamp:** any single anomaly at or above 0.85 caps the final credibility at 0.39.
- **Format calibration:** animation caps the visual score at 0.30 and excludes the still-image classifier; performance formats cap the splice score at 0.30.
- **Compressed-platform weighting:** TikTok, Instagram, X or a measured bitrate
  below 1,500 kbps switches the rule combiner to claim 0.32 / visual 0.18 /
  audio 0.30 / splice 0.20.
- **Fail-loud:** missing media, a failed decode, or an unavailable required model stops the scan. The exception is the missing-weight case described above.

---

## 7. Building a real training set

The repository already contains the harvesting and feature-extraction pieces:

```bash
# Harvest manifests and sync with Google Drive
python scripts/harvest_and_sync_dataset.py --sync-all

# Run the pipeline over a link list and write modality features
python scripts/generate_dataset_from_links.py --links-file urls.csv --output-dir ./data
```

Two cautions:

1. A label inferred from detector heuristics (`visual > 0.5 or audio > 0.5 or claim < 0.4 or any cut`) is not ground truth. Training on pseudo-labels teaches the model to reproduce the current rules, and evaluating on them is circular.
2. Split by video, not by frame or segment. Frames from the same clip in both train and test inflate every metric.

For an evaluation the report can defend, use an existing labelled corpus (FaceForensics++, DFDC, FakeAVCeleb, ASVspoof) or a hand-labelled set, extract features through this pipeline, and report a held-out split with EER and calibration.
