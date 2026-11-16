# Credo Training and Calibration Guide

This guide covers the training scripts, the data they consume, and how the resulting files are (and are not) loaded at runtime.

> **Read this first.** Two kinds of training data live in the repository. The
> fusion, taxonomy, platform-calibrator and SyncNet models train on a **generated
> bootstrap suite** (`scripts/build_roadmap_datasets_5k.py`): each class is drawn
> from fixed NumPy ranges, so perfect validation scores are expected and say
> nothing about real video. The Mel-ResNet34, AASIST and local visual RF models
> train on **measured corpora** — In-the-Wild / ASVspoof audio and FaceForensics++
> C23 frames — and report non-perfect metrics. Neither path is an end-to-end field
> evaluation; building one is the first item in
> [ROADMAP.md](../ROADMAP.md#3-prioritised-next-steps).

---

## 1. What trains, and on what

| Component | Trainer | Input | Output |
|---|---|---|---|
| Binary fusion meta-learner | `scripts/train_meta_learner.py` | 6-dimensional feature vector | `configs/weights/fusion/meta_learner.json`, `meta_learner_rf.pkl` |
| Six-class taxonomy | `scripts/train_taxonomy_classifier.py` | 12 signal columns | `taxonomy_classifier.json`, `taxonomy_classifier_rf.pkl` |
| Mel-ResNet34 | `scripts/train_audio_mel_resnet.py` | 128-band log-mel tensors (In-the-Wild or generated bootstrap) | `audio/mel_resnet.pth` |
| AASIST / RawNet | `scripts/train_audio_aasist.py` | 16 kHz raw waveforms (In-the-Wild or generated bootstrap) | `audio/aasist.pth` |
| SyncNet | `scripts/train_syncnet.py` | Paired mouth crops + mel slices | `syncnet/syncnet.pth` |
| Platform calibrator | `scripts/train_platform_calibrator.py` | Platform, bitrate, resolution, compression | `fusion/platform_calibrator.json` |
| Local visual detector | `scripts/train_visual_detector.py` | Per-frame FFT/ELA/HF/blockiness/noise/chroma features | `visual/visual_detector_rf.pkl`, `visual/visual_detector.pth` |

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
# Binary meta-learner (generated bootstrap data)
python scripts/train_meta_learner.py \
  --data-path data/processed/meta_learner/meta_learner_train_5k.csv \
  --output-dir configs/weights/fusion

# Six-class taxonomy (generated bootstrap data)
python scripts/train_taxonomy_classifier.py \
  --data data/dataset_5k/taxonomy_train_5k.csv \
  --out-dir configs/weights/fusion

# Prepare measured audio (In-the-Wild / ASVspoof layout)
python scripts/prepare_audio_dataset.py \
  --source-path data/raw/audio/release_in_the_wild \
  --output-dir data/processed/audio

# Mel-ResNet34 (measured audio)
python scripts/train_audio_mel_resnet.py \
  --data data/processed/audio/in_the_wild_mel_resnet.npz \
  --epochs 8 --batch-size 64

# AASIST (measured audio)
python scripts/train_audio_aasist.py \
  --data data/processed/audio/in_the_wild_aasist.npz \
  --epochs 5 --batch-size 64

# SyncNet (generated bootstrap data)
python scripts/train_syncnet.py \
  --data data/dataset_5k/syncnet_5k.npz \
  --epochs 10 --batch-size 32

# Platform calibrator (generated bootstrap data)
python scripts/train_platform_calibrator.py \
  --data data/dataset_5k/platform_calibration_5k.csv \
  --out-dir configs/weights/fusion

# Prepare FaceForensics++ C23 features, then train the local visual detector
python scripts/prepare_visual_dataset.py \
  --source-path data/raw/visual/FaceForensics++_C23 \
  --output-dir data/processed/visual
python scripts/train_visual_detector.py --output-dir data/models
```

Copy the resulting `visual_detector_rf.pkl` into
`configs/weights/visual/` (the detector's first search path) when deploying it.

Each trainer writes to `data/models/` by default and prints fold-level metrics. The
meta-learner, taxonomy and calibrator commands above override the output directory
to `configs/weights/fusion`; copy the audio and visual artefacts into
`configs/weights/audio` and `configs/weights/visual` for the runtime to read them.

---

## 4. Reported metrics and what they mean

Generated-data models, from `configs/weights/fusion/meta_learner_metrics.json`:

- XGBoost: ROC-AUC 1.0000, accuracy 1.0000, Brier 0.00016.
- Random Forest: ROC-AUC 1.0000, accuracy 1.0000, Brier 0.00158.
- Feature gain is dominated by `claim_confidence`, then `sync_offset_abs_ms` and `sync_error_rate`.

Also on generated data: taxonomy out-of-fold accuracy and macro-F1 1.0000; SyncNet 0.9990 accuracy and 1.0000 ROC-AUC; platform calibrator R² = 0.5239.

Measured-data models, from `data/models/`:

| Model | Validation | Accuracy | ROC-AUC | F1 |
|---|---|---|---|---|
| Mel-ResNet34 | 1,200 clips, In-the-Wild audio | 0.8292 | 0.9881 | 0.8528 |
| AASIST | 1,200 clips, In-the-Wild audio | 0.9550 | 0.9895 | 0.9552 |
| Local visual RF | 600 clips, FaceForensics++ C23 | 0.6917 | 0.5724 | 0.8042 |

The visual RF's PR-AUC is 0.8683 and its Brier score 0.2075; per-category accuracy ranges from 0.37 on `original` to 0.88 on `FaceShifter`, so it is a weak but honestly measured signal. Its low ROC-AUC is why the runtime blend keeps a 20–30 % heuristic term.

Read these as follows:

- The near-perfect fusion/taxonomy/SyncNet/calibrator numbers are separability checks on generated data. They do not survive contact with a real clip.
- The audio and visual numbers are validation splits from their source corpora, not a held-out field benchmark of the full pipeline.
- None of these numbers appears in the project report as field accuracy. The report states their provenance and caveats.

---

## 5. Runtime loading (verified)

| Artefact | Loaded by | Behaviour |
|---|---|---|
| `fusion/meta_learner.json` | `MetaLearner._load_model` | XGBoost inference; guards applied |
| `fusion/meta_learner_rf.pkl` | `MetaLearner._load_model` | Used only if the booster is missing or fails |
| `audio/mel_resnet.pth` | `AudioDetector` via `get_mel_resnet_scorer` | Scored when the file exists |
| `audio/aasist.pth` | `AudioDetector` via `get_aasist_scorer` | Scored when the file exists |
| `visual/visual_detector_rf.pkl` | `VisualDetector` via `LocalVisualScorer` | Blended into the frame score when present |
| `syncnet/syncnet.pth` | Nothing at runtime | `SpliceDetector` does not import it |
| `fusion/taxonomy_classifier.json` | Nothing at runtime | No caller outside the trainer |
| `fusion/platform_calibrator.json` | Nothing at runtime | No caller outside the trainer |
| ViT / EfficientNet heads | Nothing at runtime | Defined but not called |

### Weight guard (verified)

`MelResNet34Head._initialize` and `AASISTWaveformHead._initialize` now check the
weight file before constructing a usable scorer. When the path is missing or the
state dict fails to load, they set `available = False` and record `error`; the
detector then skips that head. AASIST's waveform heuristic is used only when the
model is unavailable, and its label begins with `Heuristic_`, so it is never
reported as a model score. `voice_clone_label` and `vocoder_type` are derived from
the post-blend score and require a usable cutoff band, so a blended probability
cannot yield a human label on a flagged track.

---

## 6. Runtime safety guards

- **Saturation:** the booster is bypassed when `P(fake) < 0.05` or `> 0.95`.
- **Disagreement:** bypassed when `|credibility_model - score_rule| > 0.25`.
- **Non-compensatory clamp:** any single anomaly at or above 0.85 caps the final credibility at 0.39.
- **Format calibration:** animation caps the visual score at 0.30 and excludes the still-image classifier; performance formats cap the splice score at 0.30.
- **Compressed-platform weighting:** TikTok, Instagram, X or a measured bitrate
  below 1,500 kbps switches the rule combiner to claim 0.32 / visual 0.18 /
  audio 0.30 / splice 0.20.
- **Fail-loud:** missing media, a failed decode, or an unavailable required model stops the scan. Optional neural heads that lack weights are skipped, not replaced by random inference.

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

The audio and visual heads already use such corpora, but the fused pipeline does not: for an evaluation the report can defend, run the full scan on a labelled set (FaceForensics++, DFDC, FakeAVCeleb, ASVspoof or hand-labelled clips), store the six features with labels, and report a held-out split with EER and calibration.
