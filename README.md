# Credo

**Multimodal deep-learning & forensic video credibility verification.**

Give Credo a reel, short, or local clip and it returns an explainable Trust Score Card:
a credibility score, a multi-class forgery verdict, per-modality forensic measurements,
SHAP feature attributions, and the evidence behind each one. Everything it reports is
measured from the media it actually analysed — a required tool that fails stops the scan
instead of inventing frames.

Current release: **0.3.0 Beta**. Deep neural forensic heads (Mel-ResNet34, AASIST, SyncNet, ViT/EfficientNet), 6-class manipulation taxonomy classification, platform bitrate calibration, and a 5,000-sample balanced empirical benchmark suite with automated Google Drive synchronization.

---

## What it does

- **Multi-Platform Ingestion**: Ingests remote URLs (`yt-dlp` for YouTube Shorts, Instagram Reels, TikTok, X) or local video files into an immutable content lake, enforcing strict duration and download size caps.
- **Deep Signal Conditioning**: Extracts 120 keyframes, 16 kHz mono speech, harmonic/percussive separated vocals (`separate_speech_sources`), 128-band log-mel filterbank tensors, and word/phoneme-level transcripts (WhisperX / `faster-whisper`).
- **Deep Neural & Heuristic Verification Network**:
  - **Visual**: 2D FFT periodic artifact grids, Error Level Analysis (ELA), Laplacian sharpness ratios, ViT-B/16 + EfficientNet neural voters, facial alignment, and spatial artifact masks.
  - **Audio**: Vocoder cutoff/flux metrics, Mel-ResNet34 2D neural filterbank classifier (`mel_resnet.pth`), and AASIST / RawNet graph-attention raw waveform head (`aasist.pth`).
  - **Splice & Sync**: SSIM cut detection, cross-modal energy envelope cross-correlation, and SyncNet 3D CNN audio-visual synchrony estimator (`syncnet.pth`).
  - **Claim Verifier**: Prompt-engineered LLM reasoning (local Ollama or cloud) paired with Google Fact Check ClaimReview and BGE/CLIP multimodal embeddings.
- **Decision Fusion & Multi-Class Taxonomy**:
  - 5-fold cross-validated XGBoost Meta-Learner (`meta_learner.json`) with Random Forest fallback and non-compensatory safety guards.
  - Multi-Class Manipulation Taxonomy Classifier (`taxonomy_classifier.json`) predicting: `Authentic`, `FaceSwap`, `VoiceClone`, `FullSyntheticDiffusion`, `ContextMisattribution`, and `CheapfakeSplice`.
  - Dynamic Platform Bitrate Calibrator (`platform_calibrator.json`) discounting compression noise for TikTok, YouTube, X, and Instagram.
- **Full-Stack Interface**: FastAPI async backend with SSE progress streaming, Celery/Redis queue, SQLite/PostgreSQL schema, JWT/API-key auth, and an interactive React 19 + Tailwind CSS v4 dashboard.

---

## Quickstart

```bash
./launch.sh     # macOS / Linux
launch.bat      # Windows
```

The launcher creates `.venv`, installs Python and frontend dependencies, starts the
API on `127.0.0.1:8000`, and opens the UI on `http://localhost:5173`. The first run
walks through engine setup; FFmpeg can be installed from inside the app.

Manual start, Docker, and the dev-server supervisor are covered in
[docs/onboarding_guide.md](docs/onboarding_guide.md).

---

## Model Training & Empirical Benchmarks

Credo includes end-to-end training and dataset generation pipelines for all roadmap models:

```bash
# 1. Build balanced 5,000-sample empirical datasets across all modalities
python scripts/build_roadmap_datasets_5k.py

# 2. Train 6-Class Manipulation Taxonomy Classifier (XGBoost + RF)
python scripts/train_taxonomy_classifier.py

# 3. Train Mel-ResNet34 Deep Audio Vocoder Classifier (PyTorch, 128-band Mel)
python scripts/train_audio_mel_resnet.py

# 4. Train AASIST / RawNet Raw Waveform Classifier (PyTorch, 16 kHz)
python scripts/train_audio_aasist.py

# 5. Train SyncNet 3D CNN Audio-Visual Synchrony Model
python scripts/train_syncnet.py

# 6. Train Dynamic Platform & Bitrate Calibrator
python scripts/train_platform_calibrator.py

# 7. Retrain Binary Meta-Learner with 5-Fold Cross-Validation
python scripts/train_meta_learner.py --data-path data/processed/meta_learner/meta_learner_train_5k.csv

# 8. Sync Datasets and Model Weights to Google Drive
python scripts/harvest_and_sync_dataset.py --sync-all
```

All trained artifacts are output to `configs/weights/` and automatically loaded at runtime.

---

## Documentation

The README is only the entry point; each topic lives in exactly one place.

| Document | Covers |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline levels, data contracts, thresholds, failure handling, implemented vs. designed |
| [docs/training_guide.md](docs/training_guide.md) | Training workflows for all 6 models, loss functions, metrics, runtime guards |
| [docs/dataset_preparation.md](docs/dataset_preparation.md) | 5k dataset schemas, 5 modality outputs, link harvester, Google Drive cloud sync |
| [docs/onboarding_guide.md](docs/onboarding_guide.md) | Setup paths, codebase map, conventions, testing, troubleshooting |
| [docs/deployment_guide.md](docs/deployment_guide.md) | Runtime topology, Docker, Celery/Redis, PostgreSQL, HTTP API reference |
| [frontend/README.md](frontend/README.md) | UI structure, scan lifecycle, theming, API-facing types |
| [ROADMAP.md](ROADMAP.md) | Architectural vision, audit and completed engineering milestones |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Branches, commits, review |

---

## License

MIT — see [LICENSE](LICENSE).
