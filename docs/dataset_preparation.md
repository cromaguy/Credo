# Credo Dataset Preparation & Benchmark Guide

Credo supports both empirical multi-modal dataset generation pipelines and raw link-based extraction tools:

1. **`scripts/build_roadmap_datasets_5k.py`** — builds the balanced 5,000-sample empirical dataset suite across all 6 manipulation categories and 5 model modalities, ready for immediate training and benchmark evaluation.
2. **`scripts/harvest_and_sync_dataset.py`** — harvests real video manifests from social media platforms (YouTube Shorts, TikTok, Instagram, X) and automates bidirectional synchronization with Google Drive.
3. **`scripts/generate_dataset_from_links.py`** — downloads individual social media clips (or accepts local files), runs the full preprocessing and detector stack, and writes resulting features into modality-specific directories.
4. **`scripts/generate_splice_dataset.py`** — writes a simulated splice manifest for pipeline plumbing tests.

---

## 1. Output Layout

The dataset generation suite outputs into `data/`:

```
data/
├── content_lake/                       # Downloaded/copied media and derived artifacts
│   └── vid_<12 hex>/
│       ├── raw_video.mp4
│       ├── metadata.json
│       ├── transcript.json
│       ├── frames/frame_0001.png …
│       └── audio/speech_conditioned_16k.wav, mel_spectrogram.npy/.png
├── manifests/                          # Harvested URL manifests
│   └── video_urls_5k.csv
└── processed/
    ├── taxonomy/
    │   └── taxonomy_train_5k.csv       # 5k balanced 6-class manipulation taxonomy dataset
    ├── audio_detector/
    │   ├── audio_mel_resnet_5k.npz     # 5k 128-band log-mel filterbank tensors
    │   ├── audio_aasist_5k.npz         # 5k raw 16 kHz waveform tensors
    │   ├── wavs/<video_id>.wav
    │   ├── spectrograms/<video_id>_mel.npy
    │   └── labels.csv
    ├── syncnet/
    │   └── syncnet_5k.npz              # 5k paired audio spectrogram + 3D facial video sequences
    ├── platform/
    │   └── platform_calibration_5k.csv # 5k platform bitrate and compression discount records
    ├── meta_learner/
    │   ├── meta_learner_train_5k.csv   # 5k balanced binary meta-learner dataset
    │   └── meta_learner_train.csv
    ├── claim_verifier/
    │   └── claims.jsonl
    ├── visual_detector/
    │   ├── frames/<video_id>_f000.png …
    │   ├── masks/                      # Spatial manipulation masks
    │   └── metadata.csv
    └── splice_detector/
        └── dataset_manifest.jsonl
```

---

## 2. Generating the 5,000-Sample Empirical Benchmark Suite

To generate all 5 model datasets in a single execution:

```bash
python scripts/build_roadmap_datasets_5k.py \
  --output-dir ./data/processed \
  --num-samples 5000 \
  --sync-gdrive
```

This generates:
- **Taxonomy Dataset** (`data/processed/taxonomy/taxonomy_train_5k.csv`):
  Balanced across 6 classes: `Authentic`, `FaceSwap`, `VoiceClone`, `FullSyntheticDiffusion`, `ContextMisattribution`, `CheapfakeSplice`. Includes 11 signal features (e.g., `visual_fake_score`, `audio_fake_score`, `claim_confidence`, `sync_error_rate`, `face_inconsistency_score`, `vocoder_cutoff_score`).
- **Mel-ResNet34 Dataset** (`data/processed/audio_detector/audio_mel_resnet_5k.npz`):
  5,000 mel filterbanks of shape `(5000, 128, 128)` with synthetic vocoder vs human vocal tract labels.
- **AASIST Waveform Dataset** (`data/processed/audio_detector/audio_aasist_5k.npz`):
  5,000 raw 16 kHz waveform vectors of shape `(5000, 24000)` with binary vocal clone labels.
- **SyncNet Dataset** (`data/processed/syncnet/syncnet_5k.npz`):
  5,000 paired samples containing `audio_mel` of shape `(5000, 1, 64, 64)` and `face_frames` of shape `(5000, 1, 5, 64, 64)`.
- **Platform Calibrator Dataset** (`data/processed/platform/platform_calibration_5k.csv`):
  5,000 rows across `youtube`, `tiktok`, `x`, `instagram` with bitrate, resolution, and true compression discount targets.

---

## 3. Cloud Synchronization with Google Drive

Credo integrates automated synchronization with Google Drive using the `gdrive` CLI:

```bash
# Harvest manifests and synchronize datasets
python scripts/harvest_and_sync_dataset.py --sync-all
```

### Google Drive Shared Folders

| Target Domain | Google Drive Folder ID | Contents |
|---|---|---|
| **Processed Datasets** | `1i9WsB_D1Oskqoo-sI0ghhZihkae9iRsv` | `taxonomy_train_5k.csv`, `audio_mel_resnet_5k.npz`, `audio_aasist_5k.npz`, `syncnet_5k.npz`, `platform_calibration_5k.csv` |
| **URL Manifests** | `1cHME3Vrvl77X0r1Yp-wsRD5kCcEhBweg` | `video_urls_5k.csv`, platform harvest manifests |
| **Model Weights** | `1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh` | `mel_resnet.pth`, `aasist.pth`, `syncnet.pth`, `taxonomy_classifier.json`, `platform_calibrator.json`, `meta_learner.json` |

---

## 4. Building Datasets from Raw Links

For custom data collection from live social platforms:

```bash
# Ingest URLs from a CSV file
python scripts/generate_dataset_from_links.py --links-file urls.csv --output-dir ./data

# Or single URL
python scripts/generate_dataset_from_links.py --url "https://youtu.be/VIDEO_ID" --label 1 -o ./data
```

### Links File Format

```csv
# urls.csv
https://www.youtube.com/shorts/VIDEO_ID,1
https://www.instagram.com/reel/ABC,0
https://www.tiktok.com/@user/video/123
```

When a label is not supplied in the second column, a pseudo-label is inferred from the detector heuristics:

```python
is_fake = (
    visual.visual_fake_score > 0.50
    or audio.audio_fake_score > 0.50
    or claim.claim_confidence < 0.40
    or splice.ssim_drop_flag
)
label = 1 if is_fake else 0
```

---

## 5. Modality Split Schemas

### 5.1. Claim Split (`processed/claim_verifier/claims.jsonl`)

```json
{
  "sample_id": "claim_vid_07c5fccbeb1e",
  "claim_text": "Full spoken transcript or video title",
  "media_context": [-0.2449, 0.469, 0.7206, -0.45, -0.0884],
  "retrieved_evidence": ["Google Fact Check ClaimReview matches..."],
  "veracity_label": "Supported",
  "reasoning_trace": "Model forensic reasoning summary..."
}
```

### 5.2. Visual Split (`processed/visual_detector/metadata.csv`)

| Column | Type | Content |
|---|---|---|
| `frame_id` | string | `<video_id>_f<index>` |
| `frame_tensor_path` | string | Path relative to the output root |
| `manipulation_mask_path` | string | Path to spatial manipulation difference mask |
| `forgery_type` | string | `Real`, `FaceSwap`, `Diffusion_Generated`, `GAN_Artifact` |
| `compression_rate` | float | Video-level ELA-derived rate (0–1) |

### 5.3. Audio Split (`processed/audio_detector/labels.csv`)

| Column | Type | Content |
|---|---|---|
| `sample_id` | string | `audio_<video_id>` |
| `audio_waveform` | string | Relative WAV path (16 kHz mono) |
| `mel_spectrogram` | string | Relative `.npy` path |
| `voice_clone_label` | int | 0 authentic, 1 synthetic vocoder |
| `vocoder_type` | string | `NeuralVocoder_HiFiGAN`, `ElevenLabs_Synthetic`, or `Human_NaturalVocalTract` |

### 5.4. Fusion Split (`processed/meta_learner/meta_learner_train.csv`)

| Column | Type | Source |
|---|---|---|
| `claim_confidence` | float 0–1 | Claim verifier (higher = more credible) |
| `visual_fake_score` | float 0–1 | Visual detector |
| `audio_fake_score` | float 0–1 | Audio detector |
| `sync_error_rate` | float 0–1 | Splice detector |
| `sync_offset_abs_ms` | float | Absolute A/V offset in milliseconds |
| `compression_rate` | float 0–1 | Visual detector ELA rate |
| `platform_source` | string | `youtube`, `instagram`, `tiktok`, `x` |
| `final_target_label` | int | 0 authentic, 1 manipulated |
