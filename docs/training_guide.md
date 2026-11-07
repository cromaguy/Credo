# Credo Training Guide

Credo contains exactly one training program: the Level 3 fusion meta-learner
(`scripts/train_meta_learner.py`). The three forensic detectors and the claim
verifier are heuristic and have no training loop in this repository; their
intended architectures are
summarised in [§6](#6-detector-training-roadmap) as roadmap, not instructions.

---

## 1. What trains, and on what

| Component | Trainable today | Input | Output |
|---|---|---|---|
| Fusion meta-learner | Yes | Six forensic features per video | `meta_learner.json` (XGBoost) or `meta_learner_rf.pkl` (Random Forest) |
| Claim verifier | No | — | Prompt-configured LLM or rule engine |
| Visual detector | No | — | Hand-weighted heuristics + optional pretrained HF classifier |
| Audio detector | No | — | Hand-weighted cutoff/flux heuristics |
| Splice detector | No | — | SSIM threshold + cross-correlation |

The meta-learner does not see pixels or audio. It learns how to weight the four
detector outputs into one credibility score.

---

## 2. Feature vector

Order is fixed by `MetaLearner.extract_feature_vector` and must match the model:

```python
[
    "claim_confidence",     # 0–1, higher = more credible
    "visual_fake_score",    # 0–1, higher = more likely synthetic
    "audio_fake_score",     # 0–1
    "sync_error_rate",      # 0–1, combined splice/desync severity
    "sync_offset_abs_ms",   # absolute A/V offset in ms
    "compression_rate",     # 0–1, ELA-derived
]
```

The training CSV written by the dataset generator has these six columns plus
`platform_source` and `final_target_label`; the extra columns are ignored by the
trainer.

---

## 3. Running the trainer

```bash
python scripts/train_meta_learner.py \
  --data-path data/processed/meta_learner/meta_learner_train.csv \
  --output-dir configs/weights/fusion
```

Arguments (and nothing else):

| Flag | Default | Meaning |
|---|---|---|
| `--data-path` | `None` | CSV to train on; falls back to `data/processed/meta_learner/meta_learner_train.csv` |
| `--output-dir` | `./configs/weights/fusion` | Where weights are written |

There is no `--eval-splits`, no early stopping, no cross-validation, and no
hyperparameter search.

### Data selection

1. `--data-path` if it exists.
2. Otherwise the default CSV. If it has fewer than 50 rows **or** only one class,
   the trainer appends 1000 synthetic rows so training can proceed.
3. Otherwise, if no CSV exists at all, it trains purely on 1000 synthetic rows.

The synthetic bootstrap (`generate_synthetic_tabular_data`, `seed=42`) samples
labels 50/50 and, for positives, picks a manipulation type among
`visual / audio / claim / multimodal` to create plausible multi-signal patterns.
Models trained on it mostly learn the generator's assumptions — which is why the
runtime applies the safety guards in [§5](#5-runtime-guards).

### Training procedure

- 80/20 split at `int(len(X) * 0.8)` — **not shuffled**. Shuffle the CSV first if
  your rows are ordered by source or label.
- XGBoost (`nthread=1` to stay reproducible on CI):

```python
params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "max_depth": 4,
    "learning_rate": 0.05,
    "nthread": 1,
}
num_boost_round = 50
```

- Validation prints ROC-AUC and accuracy on the holdout.
- On any exception (including a missing `xgboost`), it falls back to
  `RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)` and
  writes `meta_learner_rf.pkl`.
- **The runtime loads both artifacts.** `MetaLearner` prefers
  `configs/weights/fusion/meta_learner.json` (XGBoost). When that file is missing
  or fails to load or infer, it loads the sibling `meta_learner_rf.pkl` with
  `pickle` and uses its positive-class probability as the fake probability. A
  pickled model is rejected if it has no `predict_proba` or expects a feature
  count other than six. If neither loads, the weighted rule combiner is used.

### Deploying new weights

```bash
cp meta_learner.json configs/weights/fusion/meta_learner.json
# if the trainer fell back, copy meta_learner_rf.pkl beside it instead
# restart the API process
```

`MetaLearner` is constructed when the API module is imported, so weights are read
once per process. The file is keyed by feature name; renaming or reordering
features requires retraining.

---

## 4. Evaluating the fusion model

With labelled rows (not pseudo-labels), measure:

- **ROC-AUC** and **accuracy** (the trainer prints both; the harness below adds
  PR-AUC, equal error rate, Brier score and recall at a fixed false-positive rate)
- **Calibration**: whether `credibility_score` tracks observed authenticity
- **Rule agreement**: share of rows where the model and `WeightedRuleCombiner`
  differ by more than 0.25 — those are the cases the runtime discards
- **Per-manipulation recall**: visual-only, audio-only, claim-only, multimodal.
  A model that only fires on multimodal fakes is not useful for recycled footage.

### Running the harness

```bash
python scripts/evaluate_accuracy.py \
  --manifest configs/accuracy_manifest.example.csv \
  --out reports/accuracy/run1.csv --no-asr
```

The manifest is CSV with required `path,label` and optional `id,source,modality`
(`visual`, `audio`, `av`); start from `configs/accuracy_manifest.example.csv`.
Each path is scored once per run, `--skip-existing` resumes an interrupted run,
and the output CSV plus a sibling `.summary.json` land beside `--out`. The CSV's
six feature columns and `final_target_label` are valid `--data-path` input for
the trainer, so an evaluation run doubles as a labelled training set. Claim
verification uses the deterministic offline engine by default;
`--claim-provider configured` uses the engine selected in settings.

To keep only rows with trustworthy labels, filter the CSV on
`final_target_label` that came from a supplied label rather than pseudo-labelling.
The generator does not record which rows were inferred, so keep your input link
file as the source of truth.

---

## 5. Runtime guards

`fusion/meta_learner.py` refuses a model verdict when:

- the fake probability is `< 0.05` or `> 0.95` (saturated), or
- `|model credibility − rule credibility| > 0.25` (contradicts the detectors).

In either case the rule combiner's score, verdict, and confidence are used, and
`last_used_model=False` sends SHAP down the linear attribution path. This means a
poorly trained booster degrades to the deterministic combiner rather than producing
absurd scores.

The rule combiner itself:

| Signal combination | Result |
|---|---|
| Weighted sum of `claim 0.25`, `visual 0.30`, `audio 0.25`, `splice 0.20` | Credibility score |
| Any modality anomaly `>= 0.85` | Score clamped to `0.39` (`HIGH_RISK_MANIPULATED`) |
| Spread of the four agreement signals | Confidence in `[0.55, 0.95]` |

Thresholds: `< 0.40` manipulated, `< 0.70` suspicious, otherwise credible.

---

## 6. Detector training roadmap

Nothing below is implemented. These are the architectures the config files and
earlier design documents describe; each would need data loaders, a training loop,
and an inference adapter behind the existing `BaseDetector` interface.

### Visual

- Backbone: ViT-B/16, optionally ensembled with EfficientNet.
- Input: sampled frames normalized to 224×224.
- Objective: binary real/synthetic with focal loss; optional mask branch (Dice)
  for splice boundaries.
- Augmentations that matter for social media: JPEG quality 30–85, resize/downscale
  round-trips, blur, colour jitter.
- Data: DFDC, FakeAVCeleb, modern diffusion sets. Frame-level labels are required;
  Credo's generator only produces video-level labels.

### Audio

- Two branches: raw waveform (SincNet/AASIST-style) and log-mel spectrogram
  (ResNet).
- Objective: ArcFace or cross-entropy over spoof/bonafide.
- Augmentation: background noise mixing, frequency/time masking.
- Data: ASVspoof 2021 plus generated TTS from the target vocoder families.

Note the current spectrogram is a raw STFT, not a mel filterbank (see
[dataset_preparation.md](dataset_preparation.md#5-audio-split)); a mel-based model
needs a new extractor.

### Splice / sync

- 3D CNN or ConvLSTM over frame sequences, multi-task: cut classification plus
  offset regression (Smooth L1).
- Training data must be produced by a real augmentation pipeline (frame drops,
  audio shifts, cross-clip inserts) — the shipped script only writes random
  manifests.

### Claim verification

Fine-tuning a retrieval model would require claim/evidence pairs
(NewsCLIPpings, RW-Post) and a vector index. Today the verifier is a prompted LLM,
so "training" means prompt and provider configuration, not gradient updates.

### Suggested interfaces

Any trained detector should:

1. Subclass `credo.detectors.base.BaseDetector`.
2. Return the existing Pydantic result type (`VisualDetectorResult`,
   `AudioDetectorResult`, `SpliceDetectorResult`) so fusion and reporting keep
   working.
3. Report its mode (`mode="model"` / `"hybrid_model"`) and a `model_error` when the
   weights are unavailable, matching the visual detector's convention.
4. Fail loudly (or degrade to heuristics with an explicit mode) rather than
   returning a placeholder prediction.

---

## 7. Performance targets from the design

These were targets, not measurements; nothing in the repo benchmarks them:

| Metric | Target |
|---|---|
| Fusion AUC-ROC | ≥ 0.93 on out-of-domain reels |
| Audio EER | ≤ 6.5 % |
| Latency | < 25 s per 60 s reel on an RTX 4090 / A10G |

Measured behaviour on CPU is far slower: sampling 30 frames, 120 s of ASR at
roughly 2× realtime, plus optional CPU inference of the vision classifier.
