# Credo Dataset Preparation

Credo has four dataset paths, and they are not interchangeable:

1. **Generated bootstrap suite** (`scripts/build_roadmap_datasets_5k.py` for
   taxonomy/audio/SyncNet/calibration, `scripts/build_empirical_dataset_5k.py`
   for the six fusion features) — fast, balanced, and synthetic. Used by the
   fusion, taxonomy, calibrator and SyncNet trainers. Useful for exercising training code and checking tensor shapes; its
   metrics do not describe real media.
2. **Measured public corpora** (`scripts/prepare_audio_dataset.py`,
   `scripts/prepare_visual_dataset.py`) — extracts mel/waveform tensors from
   In-the-Wild / ASVspoof audio and forensic frame features from FaceForensics++
   C23. The shipped Mel-ResNet34, AASIST and local visual RF weights were trained
   this way.
3. **Pipeline-harvested data** (`scripts/harvest_and_sync_dataset.py`,
   `scripts/generate_dataset_from_links.py`) — downloads clips and runs the actual
   pipeline to extract all six fusion features. This is the path that can support
   an end-to-end accuracy claim.
4. **Forensic-LLM instruction data** (`scripts/prepare_llm_fine_tuning_dataset.py`)
   — converts schema-valid v0.4+ reports into ChatML JSONL and adds 150 generated
   taxonomy examples. It feeds the Ollama/Hugging Face LLM fine-tuners; it is
   prompt-calibration data, not a benchmark.

---

## 1. Generated bootstrap suite

```bash
python scripts/build_roadmap_datasets_5k.py
```

Options: `--manifest PATH` (default `data/dataset_5k/master_manifest.csv`), `--target N` (default 5000), `--sync-gdrive`.

Output directory: **`data/dataset_5k/`**.

| File | Contents |
|---|---|
| `taxonomy_train_5k.csv` | 5,000 rows; `Authentic` 50%, the other five classes 10% each |
| `audio_mel_resnet_5k.npz` | `mel_tensors (N, 1, 128, 64)`, `labels (N,)` |
| `audio_aasist_5k.npz` | `waveforms (N, 1, 24000)`, `labels (N,)` |
| `syncnet_5k.npz` | `video_crops (N, 1, 5, 32, 32)`, `audio_mels (N, 1, 128, 20)`, `labels (N,)` |
| `platform_calibration_5k.csv` | 5,000 rows of platform, bitrate, resolution, compression |

The generator first reads the manifest, then appends synthetic rows until each class meets its quota. Every value is sampled from a per-class NumPy distribution; no clip is downloaded and no detector is run.

### Fusion feature vectors

```bash
python scripts/build_empirical_dataset_5k.py \
  --manifest data/dataset_5k/master_manifest.csv \
  --output data/dataset_5k/meta_learner_train_5k.csv
```

`build_empirical_dataset_5k.py` writes the six-feature meta-learner CSV. It keeps
existing rows and tops up each class to the target balance, still sampling from
per-class NumPy ranges; see the schema in §5.1.

### Taxonomy columns

`video_id`, `claim_confidence`, `visual_fake_score`, `audio_fake_score`, `sync_error_rate`, `sync_offset_abs_ms`, `compression_rate`, `spectral_cutoff_khz`, `spectral_flux_variance`, `ela_difference_mean`, `fft_azimuthal_kurtosis`, `ssim_min_drop`, `bitrate_kbps`, `manipulation_class`, `class_label`, `final_target_label`.

The six classes are `Authentic`, `FaceSwap`, `VoiceClone`, `FullSyntheticDiffusion`, `ContextMisattribution`, `CheapfakeSplice`.

### Why the scores are perfect

The class ranges are hand-separated. For example, `FaceSwap` draws a visual score from 0.70–0.98 and `Authentic` from a beta distribution scaled to at most 0.40. Any model with enough capacity learns the boundary. Treat the resulting 1.0000 metrics as a check that training and evaluation code run, not as evidence of detection quality.

---

## 2. Measured data

### 2.1 Harvesting links

```bash
python scripts/harvest_and_sync_dataset.py --sync-all
```

This collects platform URLs into manifests under `data/manifests/` and can sync datasets, manifests and weights with Google Drive. Harvesting is subject to platform terms and to the download caps in `credo/config.py`.

### 2.2 Extracting features

```bash
python scripts/generate_dataset_from_links.py --links-file urls.csv --output-dir ./data
python scripts/generate_dataset_from_links.py --url "https://youtu.be/VIDEO_ID" --label 1 -o ./data
```

The per-frame visual features can also train the local visual classifier used by the
running detector:

```bash
python scripts/prepare_visual_dataset.py
python scripts/train_visual_detector.py
```

That writes `visual_detector_rf.pkl` and `visual_detector.pth` to `data/models/` by
default; the detector reads the RF from `configs/weights/visual/` when it is copied
there.

The script ingests each source, runs preprocessing and the detectors, and writes per-modality features. It reuses the same pipeline as a normal scan, so a failure is a hard failure rather than a skipped row. A clip with no usable speech yields `transcript.json` with `source: "none"`; no transcript is synthesised from metadata.

### 2.3 Public corpora

```bash
# In-the-Wild / ASVspoof audio -> mel tensors + waveforms
python scripts/prepare_audio_dataset.py \
  --source-path data/raw/audio/release_in_the_wild \
  --output-dir data/processed/audio \
  --samples-per-class 3000

# FaceForensics++ C23 frames -> per-frame forensic features
python scripts/prepare_visual_dataset.py \
  --source-path data/raw/visual/FaceForensics++_C23 \
  --output-dir data/processed/visual \
  --samples-per-category 150
```

`prepare_audio_dataset.py` writes `in_the_wild_mel_resnet.npz` and
`in_the_wild_aasist.npz`; `prepare_visual_dataset.py` writes
`faceforensics_features.npz` and `faceforensics_metrics.csv`. The audio trainers
read the `.npz` files directly; `train_visual_detector.py` reads the features and
writes `visual_detector_rf.pkl` plus its metrics to `data/models/`.

### 2.4 Labels

If the link file contains a label in the second column, that label is stored. If not, the script infers one from the detectors:

```python
is_fake = (
    visual.visual_fake_score > 0.50
    or audio.audio_fake_score > 0.50
    or claim.claim_confidence < 0.40
    or splice.ssim_drop_flag
)
```

**Do not train and evaluate on these pseudo-labels.** They reproduce the current rule set, so the resulting score measures agreement with the rules, not with reality. Use a labelled source corpus or manual annotation, and split by video so frames from one clip never appear in both halves.

### 2.5 Forensic-LLM instruction data

```bash
python scripts/prepare_llm_fine_tuning_dataset.py \
  --reports-dir reports \
  --output-dir data/processed/llm_fine_tuning
```

The script accepts only reports that carry the v0.4+ claim fields (`content_type`,
`is_satire_or_entertainment`, `content_summary`, and a non-trivial reasoning trace)
and rejects legacy or boilerplate reports. It writes an 85/15 train/validation
split (`credo_instruct_train.jsonl`, `credo_instruct_val.jsonl`) plus an Ollama
Modelfile template. The 150 generated examples cover the six taxonomy classes;
use them to exercise the fine-tuning path, not to claim reasoning accuracy.

---

## 3. Directory layout

```
data/
├── content_lake/
│   ├── uploads/                       # POST /api/v1/upload
│   └── vid_<12 hex>/
│       ├── raw_video.mp4
│       ├── metadata.json
│       ├── transcript.json
│       ├── frames/frame_0001.png …
│       ├── faces/                     # face crops when the extractor runs
│       └── audio/
│           ├── speech_conditioned_16k.wav
│           ├── forensic_native.wav
│           ├── mel_spectrogram.npy
│           ├── mel_spectrogram.png
│           └── mel_filterbank_128.npy
├── dataset_5k/                        # generated bootstrap suite
│   ├── master_manifest.csv
│   ├── taxonomy_train_5k.csv
│   ├── meta_learner_train_5k.csv
│   ├── audio_mel_resnet_5k.npz
│   ├── audio_aasist_5k.npz
│   ├── syncnet_5k.npz
│   └── platform_calibration_5k.csv
├── models/                            # trained visual/audio/fusion artefacts
│   ├── visual_detector_rf.pkl
│   ├── visual_detector_metrics.json
│   └── hf_forensic_llm/                # HF SFT checkpoint (no runtime loader)
├── manifests/                         # harvested URL lists
├── processed/
│   ├── audio/
│   │   ├── in_the_wild_mel_resnet.npz
│   │   └── in_the_wild_aasist.npz
│   ├── visual/
│   │   ├── faceforensics_features.npz
│   │   └── faceforensics_metrics.csv
│   ├── meta_learner/
│   │   ├── meta_learner_train.csv
│   │   └── meta_learner_train_5k.csv  # when copied here for the trainer
│   └── llm_fine_tuning/
│       ├── credo_instruct_train.jsonl
│       └── credo_instruct_val.jsonl
└── settings/                          # persisted UI settings
```

Media is pruned after `DATA_RETENTION_HOURS` (default 72). Metadata, transcripts and reports survive.

---

## 4. Cloud synchronization

The generators and harvester use the `gdrive` CLI. Folder IDs used by the existing scripts:

| Target | Folder ID |
|---|---|
| Processed datasets | `1i9WsB_D1Oskqoo-sI0ghhZihkae9iRsv` |
| Harvested manifests | `1cHME3Vrvl77X0r1Yp-wsRD5kCcEhBweg` |
| Model weights | `1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh` |

A missing `gdrive` binary produces a logged notice, not a failed build. The folder IDs point to the project's own Drive space; treat them as a backup location, not as a public benchmark release.

---

## 5. Feature schemas

### 5.1 Fusion features (`meta_learner_train*.csv`)

| Column | Range | Source |
|---|---|---|
| `claim_confidence` | 0–1 | Claim verifier; confidence in credibility |
| `visual_fake_score` | 0–1 | Visual detector |
| `audio_fake_score` | 0–1 | Acoustic detector |
| `sync_error_rate` | 0–1 | Splice detector |
| `sync_offset_abs_ms` | ms | Splice detector |
| `compression_rate` | 0–1 | Visual detector ELA |
| `platform_source` | enum | Ingestion |
| `final_target_label` | 0/1 | Ground truth (not pseudo-label) |

### 5.2 Visual records

`frame_id`, `frame_path`, `mask_path`, `fft_anomaly`, `ela_score`, `sharpness`, `high_frequency_ratio`, `blockiness`, `noise_uniformity`, `chroma_smoothness`, `smoothness`, `model_probability`, `verdict`. These are the columns consumed by `scripts/train_visual_detector.py`; the trained RF is blended into the runtime frame score when `visual_detector_rf.pkl` is present.

### 5.3 Audio records

`sample_id`, `wav_path` (native-rate for forensics, 16 kHz for ASR), `mel_path`, `sample_rate_hz`, `cutoff_score`, `flux_score`, `model_probability`, `voice_clone_label`, `vocoder_type`.

### 5.4 Claim records

`sample_id`, `claim_text`, `content_type`, `veracity_label`, `claim_confidence`, `retrieved_evidence`, `reasoning_trace`. Evidence strings from external APIs should be stored with their source URL.

---

## 6. Practical checks before training

1. Confirm the file path exists; the generator writes to `data/dataset_5k/`, while some trainers default to `data/processed/`.
2. Confirm class balance and that no row has an empty label.
3. Confirm the mel tensor shape is `(N, 1, 128, 64)` and the AASIST waveform is 24,000 samples; the runtime pads or truncates to 64,600 samples for AASIST, so a training/inference length mismatch is possible and should be tested.
4. Keep a held-out split by video and record the source corpus and date.
