# Credo: Multimodal Social Media Video Credibility Verification Platform

Credo is an automated credibility verification system designed to evaluate the veracity of viral social media videos (reels, shorts, and user-generated clips). It is engineered to perform robust digital forensics in adversarial, high-velocity environments—such as public protests and breaking news events—where platform compression, background chaos, and rapid misattribution distort digital media.

Credo detects AI-generated content (GAN and diffusion models), AI-driven manipulation (face-swapping, voice cloning), temporal/spatial splices (hidden cuts, audio-video desync), and out-of-context historical recycling using a four-pronged verification network unified by an explainable meta-learner.

---

## Architecture Overview

Credo operates across four cascading levels, moving from raw media ingestion to intelligent conditioning, parallel multimodal forensic analysis, and explainable meta-learning synthesis.

![Credo System Architecture](docs/assets/architecture.jpg)

### Cascading Waterfall Flow

```
[ Ingest URL ]
      │
      ▼
[ Metadata & Raw Video Pool ]
      │
      ▼
[ Media Conditioning (Enhance & Denoise) ]
      │
      ▼
[ Feature Extraction (Frames, Audio, Transcript, Metadata) ]
      │
      ▼
[ Parallel Multimodal Analysis (4 Detectors) ]
      │
      ▼
[ Data Fusion & Meta-Learning ]
      │
      ▼
[ Synthesized Report & Explainability ]
```

### Pipeline Levels

| Level | Component | Purpose | Key Technologies |
|---|---|---|---|
| **Level 0** | **Multimodal Ingestion Broker** | Fetches video streams and platform metadata across YouTube, Instagram, TikTok, and X. Stores raw bytes and schema metadata in a local/cloud Content Lake. | YouTube Data API v3, `yt-dlp`, FFmpeg |
| **Level 1** | **Intelligent Preprocessing & Feature Engineering** | Defensively repairs compression artifacts, isolates speech, aligns transcripts, and creates feature representations. | Real-ESRGAN, Speech Denoising / Source Separation, WhisperX, Librosa |
| **Level 2** | **Multimodal Verification Network** | Executes four parallel specialized forensic detectors covering text, visual pixels, voice, and temporal alignment. | Vision Transformers (ViT), EfficientNet, LangChain RAG, CLIP, OpenCV |
| **Level 3** | **Synthesis & Reporting** | Fuses detector confidence logits using an XGBoost meta-learner and computes SHAP feature attributions into a Trust Score Card. | XGBoost, Random Forest, SHAP, Jinja2 / JSON |

---

## Core Detection Capabilities

### 1. Claim & Intent Verifier (Context & Misattribution)
- Cross-references extracted audio transcripts and video captions against verified fact-checking registries and trusted news feeds using local LLMs (Ollama with Llama 3 / Mistral) or cloud adapters (OpenAI / Anthropic).
- Features an offline heuristic rule engine for zero-network environments to detect historical protest misattribution and crisis escalation claims.

### 2. Visual Forgeries Detector (Pixel-Level Synthesis)
- Computes 2D Fast Fourier Transform (FFT) radial frequency power spectra to detect periodic GAN checkerboard deconvolution grids.
- Evaluates Error Level Analysis (ELA) compression differentials (JPEG quality 90) to spot spliced inserts and face-swap boundary seams.
- Analyzes Laplacian edge sharpness variance across foreground and background subjects.

### 3. Audio Forgeries Detector (Voice Cloning & Synthetic Speech)
- Analyzes Short-Time Fourier Transform (STFT) spectral rolloff and vocoder cutoffs ($>8.0\text{ kHz}$) to detect neural speech synthesizers (HiFi-GAN, WaveGlow, ElevenLabs).
- Evaluates spectral flux dynamics across time frames to distinguish flat algorithmic pitch transitions from chaotic human crowd speech.

### 4. Temporal & Spatial Splice Detector (A/V Synchronization & Cuts)
- Computes frame-to-frame Structural Similarity Index (SSIM) drops to locate exact cut and splice timestamps.
- Quantifies audio-visual desynchronization offsets (`sync_offset_ms`) via cross-modal acoustic envelope to visual motion correlation.

### 5. Explainable Fusion Engine (Enhanced Meta-Learner)
- Combines continuous detector outputs using an XGBoost / Random Forest classifier trained on balanced unimodal and multimodal manipulation benchmarks.
- Computes SHAP (SHapley Additive exPlanations) values to output transparent feature contributions rather than an opaque black-box judgment.

---

## Repository Structure

```
Credo/
├── .github/
│   ├── workflows/             # CI/CD, linting, testing, and container builds
│   │   ├── ci.yml
│   │   ├── data_pipeline.yml
│   │   └── docker_build.yml
│   └── ISSUE_TEMPLATE/        # Standardized engineering issue templates
├── configs/                   # Configuration files for models and pipeline stages
│   ├── pipeline_config.yaml
│   └── models_config.yaml
├── credo/                     # Core application source code
│   ├── __init__.py
│   ├── config.py              # Configuration loaders and environment variables
│   ├── schemas.py             # Pydantic data models and pipeline contracts
│   ├── orchestrator.py        # Central execution engine coordinating Levels 0-3
│   ├── cli.py                 # Command line interface (analyze, dataset build)
│   ├── api/                   # FastAPI REST service
│   ├── ingestion/             # Level 0: Ingestion broker and extractors
│   ├── preprocessing/         # Level 1: Preprocessing and feature engineering
│   ├── detectors/             # Level 2: Parallel forensic detection models & Ollama LLM
│   ├── fusion/                # Level 3: Meta-learner and SHAP explainer
│   └── reporting/             # Trust Score Card and evidence trail generator
├── docs/                      # Technical documentation and guides
│   ├── assets/                # Architectural diagrams and visual assets
│   ├── architecture.md        # Comprehensive system architecture document
│   ├── onboarding_guide.md    # Step-by-step developer onboarding manual
│   ├── dataset_preparation.md # Dataset structures, formats, and synthetic generation
│   ├── training_guide.md      # Training paradigms, loss functions, and hyperparameters
│   └── deployment_guide.md    # Production deployment, Docker, and worker queues
├── scripts/                   # Training and data utilities
│   ├── generate_dataset_from_links.py # Social links to training dataset generator
│   ├── generate_splice_dataset.py     # Programmatic self-supervised splice generator
│   ├── train_meta_learner.py          # XGBoost meta-learner trainer
│   └── demo_pipeline.py               # End-to-end pipeline verification script
├── tests/                     # Unit and integration test suites (27 tests)
│   ├── test_schemas.py
│   ├── test_detectors.py
│   ├── test_real_forensics.py
│   ├── test_llm_client.py
│   ├── test_dataset_generator.py
│   ├── test_fusion.py
│   ├── test_api.py
│   └── test_pipeline_e2e.py
├── .env.example               # Template for environment configuration
├── Dockerfile                 # Container definition
├── docker-compose.yml         # Local orchestration with API and Redis workers
├── pyproject.toml             # Python packaging configuration
└── requirements.txt           # Production dependencies
```

---

## Quickstart

### Prerequisites
- Python 3.12+
- FFmpeg installed (auto-discovered on system `PATH` and common installation paths, or configured via `FFMPEG_PATH`)
- Local Ollama installed (optional, for local LLM claim verification: `ollama run llama3`)

### One-command launch (recommended for forks)

```bash
./launch.sh        # macOS / Linux
type launch.bat    # Windows (or double-click it)
```

The launcher creates `.venv`, installs `requirements.txt` plus the package itself, copies `.env.example` to `.env` on first run, installs `frontend/node_modules`, then starts the backend on port 8000 and the UI on <http://localhost:5173>. It only reinstalls when `.venv/.credo-installed` is missing or `requirements.txt` is newer, so later runs start straight away.

You can also do this without the terminal: start the UI in dev mode and use the **Set up Credo** button on the onboarding screen, which drives the same steps through the dev server.

### 1. Clone and Create Virtual Environment

```bash
git clone https://github.com/cromaguy/Credo.git
cd Credo

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
# Set LLM_PROVIDER=ollama (default) or offline / openai / anthropic
```

### 4. Analyze a Video URL via CLI

```bash
credo analyze "https://www.youtube.com/shorts/sample_id" --output-dir ./reports
```

### 5. Build Training Datasets from Social Media Links

Convert a list of social media URLs into full training datasets (Claims, Frames, Audio, Splices, Tabular Meta-Learner):

```bash
# From a links file (text or CSV with url,label)
credo dataset build --links-file urls.csv --output-dir ./data

# Or directly using the python script:
python scripts/generate_dataset_from_links.py --links-file urls.csv --output-dir ./data
```

---

## Developer Guides & Team Onboarding

- **[Developer Onboarding Guide](docs/onboarding_guide.md)**: Setup instructions, codebase orientation, subsystem assignment guide, and development standards.
- **[System Architecture Guide](docs/architecture.md)**: Technical breakdown of data contracts, fallback handling, and pipeline modules.
- **[Dataset Preparation Guide](docs/dataset_preparation.md)**: Schemas and sourcing for NewsCLIPpings, DFDC, ASVspoof, and synthetic splice generation.
- **[Model Training Guide](docs/training_guide.md)**: Training loops, loss functions, augmentations, and evaluation metrics for each detector.
- **[Production Deployment Guide](docs/deployment_guide.md)**: Container orchestration, GPU resource allocation, and asynchronous worker architecture.
- **[Contributing Guide](CONTRIBUTING.md)**: Branching policy, pull request standards, and commit conventions.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
