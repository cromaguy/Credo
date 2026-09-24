# Credo Developer Onboarding Guide

Welcome to the Credo engineering team. Credo is a multimodal credibility verification platform engineered to detect AI-generated media, audio-visual manipulation, temporal cuts, and contextual misattribution in viral social media videos (such as protest reels).

This guide walks new engineers through setting up their development environment, understanding the codebase architecture, picking up subsystem tasks, and contributing according to team standards.

---

## 1. System Requirements & Prerequisites

### Hardware
- **Operating System**: Linux (Ubuntu 22.04+ recommended), macOS (Apple Silicon M-series), or Windows 11 with WSL2 / native PowerShell.
- **CPU**: 4+ cores minimum (8+ cores recommended for video rendering and feature extraction).
- **RAM**: 16 GB minimum (32 GB recommended).
- **GPU (Optional but Recommended)**: NVIDIA GPU with at least 8 GB VRAM and CUDA 11.8 or 12.1+ for local execution of WhisperX, Real-ESRGAN, and Vision Transformers. CPU execution is supported natively for FFT, ELA, and spectral forensic models.

### System Software
- **Python**: Version 3.10 or 3.11.
- **FFmpeg**: Required for media extraction, audio splitting, and video slicing.
  - *Ubuntu/Debian*: `sudo apt update && sudo apt install ffmpeg`
  - *macOS*: `brew install ffmpeg`
  - *Windows*: `winget install Gyan.FFmpeg` or download from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) and add `bin` to `PATH`.
- **Git**: Ensure Git is configured with your user name and email.

---

## 2. Local Environment Setup

### Step 1: Clone the Repository
```bash
git clone https://github.com/cromaguy/Credo.git
cd Credo
```

### Step 2: Configure Virtual Environment
Using standard Python `venv`:
```bash
python -m venv venv

# Activate the virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate
```

Alternatively, using Conda:
```bash
conda env create -f environment.yml
conda activate credo
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

### Step 4: Configure Environment Variables
Copy the template configuration and supply your local keys:
```bash
cp .env.example .env
```
Key variables to inspect:
- `CREDO_ENV`: Set to `development`.
- `CONTENT_LAKE_DIR`: Path to store ingested videos (default: `./data/content_lake`).
- `LLM_PROVIDER`: Set to `ollama` (default local LLM), `offline` (rule engine), `openai`, or `anthropic`.
- `OLLAMA_BASE_URL`: Local Ollama server address (default: `http://localhost:11434`).
- `OLLAMA_MODEL`: Model name (e.g., `llama3`, `mistral`, `qwen2.5`, `phi3`).
- `YOUTUBE_API_KEY`: Google Cloud YouTube Data API v3 key (optional, fallback to yt-dlp).
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`: Cloud LLM keys (optional for future cloud deployment).

---

## 3. Day 1 Verification Checklist

Verify your local installation by running the automated test suite and analyzing a sample video:

```bash
# 1. Run unit test suite
pytest tests/ -v

# 2. Run multimodal forensic analysis on a video URL or local file
credo analyze "https://www.youtube.com/shorts/sample_video" --output-dir ./reports

# 3. Check CLI help commands
credo --help
```

If the analysis generates a complete Markdown and JSON Trust Score Card in `./reports`, your environment is fully operational.

---

## 4. Subsystem Ownership & Team Workstreams

Credo's architecture is divided into clear functional boundaries. New engineers are typically assigned to one of the following tracks:

```
┌────────────────────────────────────────────────────────┐
│ Track 1: Ingestion & Preprocessing (Levels 0 & 1)     │
│ Modules: credo/ingestion/ & credo/preprocessing/       │
├────────────────────────────────────────────────────────┤
│ Track 2: Forensic Verification Network (Level 2)       │
│ Sub-track 2A: Claim & Intent Verifier (NLP / RAG)      │
│ Sub-track 2B: Visual Forgeries Detector (CV / ViT)     │
│ Sub-track 2C: Audio Forgeries Detector (Speech / ASR)  │
│ Sub-track 2D: Splice & A/V Sync Detector (Video Sync)  │
├────────────────────────────────────────────────────────┤
│ Track 3: Fusion & Explainability (Level 3)             │
│ Modules: credo/fusion/ & credo/reporting/              │
├────────────────────────────────────────────────────────┤
│ Track 4: Platform, API & Infrastructure                │
│ Modules: credo/api/, credo/cli.py, Docker, CI/CD       │
└────────────────────────────────────────────────────────┘
```

### Track 1: Ingestion & Preprocessing
- **Focus**: Resilient video downloading, metadata preservation, Real-ESRGAN super-resolution, speech isolation, and WhisperX forced word alignment.
- **Key Files**:
  - `credo/ingestion/broker.py`: Ingestion Broker replacing brittle single-endpoint calls.
  - `credo/preprocessing/pipeline.py`: Media conditioning orchestrator.
  - `credo/preprocessing/transcriber.py`: WhisperX integration.
- **Documentation**: [docs/architecture.md](architecture.md#2-level-0-multimodal-ingestion-broker).

### Track 2: Forensic Verification Network

#### Sub-track 2A: Claim & Intent Verifier
- **Focus**: Cross-referencing WhisperX transcripts and keyframe CLIP embeddings against fact-checking APIs (Google Fact Check, ClaimReview) using LangChain RAG.
- **Key Files**: `credo/detectors/claim_verifier.py`.
- **Primary Datasets**: NewsCLIPpings, RW-Post.

#### Sub-track 2B: Visual Forgeries Detector
- **Focus**: Detecting GAN and diffusion artifacts, boundary blurring, and face-swaps using EfficientNet / ViT architectures.
- **Key Files**: `credo/detectors/visual_detector.py`.
- **Primary Datasets**: DFDC, FakeAVCeleb, Mega-MMDF.

#### Sub-track 2C: Audio Forgeries Detector
- **Focus**: Detecting AI voice cloning, synthetic vocoders, and spectral anomalies from 16kHz conditioned audio.
- **Key Files**: `credo/detectors/audio_detector.py`.
- **Primary Datasets**: ASVspoof 2021, FakeAVCeleb audio split.

#### Sub-track 2D: Temporal & Spatial Splice Detector
- **Focus**: Detecting frame-to-frame SSIM drops, abrupt cut inconsistencies, and lip-sync desynchronization (`sync_offset_ms`).
- **Key Files**:
  - `credo/detectors/splice_detector.py`
  - `scripts/generate_splice_dataset.py` (Self-supervised anomaly generation).

### Track 3: Fusion & Explainability
- **Focus**: Training the XGBoost/Random Forest meta-learner, calibrating multi-detector confidence scores, and computing SHAP attribution plots.
- **Key Files**:
  - `credo/fusion/meta_learner.py`
  - `credo/fusion/explainer.py`
  - `credo/reporting/scorecard.py`

### Track 4: Platform & Infrastructure
- **Focus**: FastAPI REST server, asynchronous Celery task workers, Redis message brokering, Docker container optimization, and GitHub Actions CI/CD.
- **Key Files**:
  - `credo/api/`
  - `Dockerfile`
  - `.github/workflows/`

---

## 5. Development & Contribution Workflow

### Branching Policy
- `main`: Production-ready code only. Direct commits are restricted.
- Feature branches:
  - `feat/ingestion-<name>`
  - `feat/detector-<claim|visual|audio|splice>-<name>`
  - `feat/fusion-<name>`
  - `fix/<issue-description>`
  - `docs/<documentation-topic>`

### Standard Contribution Cycle
1. Pull the latest `main`:
   ```bash
   git checkout main
   git pull origin main
   ```
2. Create your feature branch:
   ```bash
   git checkout -b feat/detector-visual-vit-eval
   ```
3. Implement changes following typing and documentation standards.
4. Run formatting and linting:
   ```bash
   ruff check credo/ tests/
   ruff format credo/ tests/
   mypy credo/
   ```
5. Run test suite:
   ```bash
   pytest tests/
   ```
6. Commit with conventional commit messages:
   - `feat(visual): implement ViT spatial mask inference`
   - `fix(ingestion): handle Instagram reel rate limit fallback`
   - `docs(training): add ASVspoof data splitting guidelines`
7. Push branch and open a Pull Request using the Credo PR Template.

---

## 6. Common Troubleshooting

### Issue: `ffmpeg` not found
- Ensure FFmpeg binary directory is included in your system `PATH`.
- Check installation via `ffmpeg -version`.

### Issue: CUDA Out of Memory (OOM)
- Decrease batch size or resolution in `configs/models_config.yaml`.
- Set `device: cpu` in `configs/models_config.yaml` or run signal-processing forensic engines (FFT/ELA/STFT) to execute verification without GPU VRAM requirements.

### Issue: WhisperX dependency conflicts
- WhisperX requires specific PyTorch and torchaudio versions. Refer to [docs/dataset_preparation.md](dataset_preparation.md) for pinned dependency versions.
