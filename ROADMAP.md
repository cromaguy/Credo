# Credo Project Roadmap: Architectural Vision, Implementation Audit & Future Tasks

This document reconstructs the original architectural vision of Credo prior to commit `26819b2ecac5a9c0246579f41a4ea061e0d53579`, benchmarks what has been built versus what was designed, and provides a structured engineering roadmap for all remaining tasks.

---

## 1. Executive Summary: What We Built vs. Original Vision

Credo was originally architected as an enterprise-grade, deep-learning-powered multimodal verification system spanning end-to-end neural network detectors (ViT, AASIST, SyncNet), super-resolution preprocessing (Real-ESRGAN, Demucs, WhisperX), vector-based retrieval-augmented claim verification (RAG with CLIP and BGE embeddings), and distributed asynchronous task queues (Celery + Redis).

In the current release, Credo successfully implements a fully functioning, explainable, and production-tested **signal processing and heuristic forensic foundation** coordinated by a cascading orchestrator, an XGBoost decision-fusion meta-learner, and an interactive React 19 dashboard. Commit `26819b2ecac5a9c0246579f41a4ea061e0d53579` updated documentation to reflect this reality and enforce a strict **"fail-loud, never invent media"** doctrine.

### High-Level Capability Matrix

| System Domain | Original Architectural Design | Current Implementation State | Status |
|---|---|---|---|
| **Level 0: Ingestion** | Official YouTube Data API v3 + `yt-dlp` fallback + download caps | Direct `yt-dlp` + `ffprobe` metadata + enforced duration/size caps + optional Data API v3 provenance + immutable content lake | **Functional** (API key optional) |
| **Level 1: Visual Conditioning** | Blind Super-Resolution via Real-ESRGAN (2x/4x upscaling) | Raw frame decoding via FFmpeg (seek-based sampling 6–120 frames) | **Deferred** |
| **Level 1: Audio Conditioning** | Deep source separation via Demucs / spectral filtering | FFmpeg 16 kHz mono downmix (180 s cap) | **Basic Implemented** |
| **Level 1: Transcription** | WhisperX with wav2vec2 forced phoneme alignment | `faster-whisper` (int8 turbo) + OpenAI Whisper + VTT fallback | **Functional** |
| **Level 1: Spectrogram** | 128-band Mel Filterbank spectrogram | SciPy Hann-windowed STFT log-power spectrogram (.npy + PNG) | **Functional** (STFT basis) |
| **Level 2: Visual Detection** | ViT-B/16 + EfficientNet-V2 ensemble with spatial pixel mask | 7 heuristic metrics (2D FFT, ELA, HF ratio, etc.) + optional HF classifier | **Hybrid Heuristic** |
| **Level 2: Audio Detection** | AASIST (RawNet) waveform + Mel-ResNet34 anti-spoofing | Heuristic spectral roll-off, 6–7.8 kHz decay, spectral flux variance | **Heuristic Implemented** |
| **Level 2: Splice & Sync** | 3D-ResNet18 / SyncNet lip-sync regression | Inter-frame SSIM cut detection + envelope cross-correlation | **Functional Signal Processing** |
| **Level 2: Claim Verification** | LangChain / LlamaIndex RAG + CLIP embeddings + Fact-Check APIs | Prompted LLM (Ollama, OpenAI, Anthropic, or offline rules) | **Prompt-Only Implemented** |
| **Level 3: Decision Fusion** | Multi-task tabular classifier trained on benchmark datasets | XGBoost booster (`meta_learner.json`) + dual guards + rule fallback | **Functional** |
| **Level 3: Explainability** | SHAP TreeExplainer decomposing feature attributions | TreeSHAP for booster + exact linear attribution for rule fallback | **Fully Operational** |
| **Level 4: Task Queue & Infra** | Distributed Celery workers + Redis queue + Nginx + Auth | In-process FastAPI thread pool (`max_workers=3`) + SSE streaming | **Single-Node Implemented** |
| **Level 4: Web Dashboard** | Web frontend interface | React 19 + TypeScript + Vite + Tailwind CSS v4 dashboard | **Fully Operational** |

---

## 2. Detailed Audit: What Is Done vs. What Is Left

### Level 0: Ingestion & Content Lake
- [x] **Implemented**:
  - Deterministic content lake directory layout: `data/content_lake/vid_<12 hex>/`.
  - Multi-platform extraction via `yt-dlp` (YouTube Shorts, Instagram Reels, TikTok, X).
  - Local video file ingestion and format probing (`ffprobe` duration, fps, resolution, bitrate).
  - Strong failure handling: corrupted media without readable duration raises typed `PipelineToolError`.
  - Auto-discovery of FFmpeg binary across custom paths, `.tools/ffmpeg/bin`, and system `PATH`.
  - **Download guardrails**: `MAX_VIDEO_DURATION_SECONDS` and `MAX_DOWNLOAD_SIZE_MB` are enforced before downloading (from yt-dlp metadata) and again after (ffprobe duration plus actual file size), with rejected files deleted. `0` disables either check; local files and uploads are never capped.
  - **Optional YouTube Data API v3 enrichment**: with `YOUTUBE_API_KEY` set, YouTube ingestion records the authoritative published timestamp (used as `upload_timestamp`), view/like/comment counts, category and channel identity under `metadata.json` → `youtube_api`; a failed call is recorded as `youtube_api_error` and never stops a scan. The Data API exposes no public verified-channel flag, so none is claimed.
- [ ] **Remaining from Original Vision**:
  - **Network Resilience**: Proxy rotation, session pooling, and rate-limit handling for high-throughput social scraping.
  - **Download provenance**: Unify guardrail constants with the 480p format selector so the reported limit matches the merged-stream estimate exactly (the pre-download size check is best-effort when yt-dlp omits per-stream sizes).

---

### Level 1: Preprocessing & Feature Conditioning
- [x] **Implemented**:
  - Deterministic seek-based frame sampling ($t_i = i \cdot \frac{D}{N}$) spanning 6 to 120 keyframes without temporal bias.
  - Audio extraction downmixed to 16 kHz mono 16-bit PCM WAV (capped at 180 seconds).
  - Hann-windowed STFT log-power spectrogram generation ($N_{fft}=1024$, hop size 512).
  - 128-band HTK log-mel filterbank tensor (`audio/mel_filterbank_128.npy`, $N_{fft}=512$, hop 160, 0 dB peak, −80 dB floor) matching learned audio-model front ends; no detector reads it yet.
  - Multi-tier speech transcription cascade: VTT subtitles $\rightarrow$ local `faster-whisper` (`turbo` int8) $\rightarrow$ OpenAI Whisper API $\rightarrow$ metadata synthesis.
  - Fail-loud error handling: missing audio or unreadable input halts the scan cleanly.
- [ ] **Remaining from Original Vision**:
  - **Real-ESRGAN Super-Resolution**: Preprocessing hook running blind 2x/4x super-resolution to mitigate heavy platform compression artifacts (macroblocking, ringing) prior to edge inspection.
  - **Acoustic Source Separation (Demucs)**: Isolating foreground speech from background music (BGM), crowd noise, and sirens.
  - **WhisperX Forced Alignment**: Sub-phoneme acoustic alignment utilizing wav2vec2 to obtain precise word-level and phoneme-level boundaries.

---

### Level 2: Forensic Verification Network
- [x] **Implemented**:
  - **Visual Forgery**:
    - 2D FFT periodic residual peak detection in the 0.35–0.85 frequency annulus (captures GAN/diffusion upsampling grids).
    - Error Level Analysis (ELA) with $Q=90$ JPEG re-encoding.
    - Laplacian sharpness variance, high-frequency oversmoothing ratio ($Var(\nabla^2 I) / Var(I)$).
    - 8x8 DCT blockiness, 32x32 residual noise uniformity, chroma channel smoothness.
    - Optional Hugging Face transformer integration (`umm-maybe/AI-image-detector`).
  - **Audio Forgery**:
    - High-frequency upper-band energy ratio ($>4\text{ kHz}$).
    - 6.0–7.8 kHz vs 3.5–5.5 kHz decay ratio identifying neural vocoder cutoff bands (HiFi-GAN, ElevenLabs).
    - Normalized spectral flux variance distinguishing synthetic speech from human vocal dynamics.
  - **Splice & Sync**:
    - Frame-to-frame grayscale SSIM calculation ($SSIM < 0.65$ cut flagging).
    - Audio energy envelope vs visual motion gradient normalized cross-correlation across $\pm 1000$ ms.
  - **Claim Verifier**:
    - Prompt-engineered LLM inference (Ollama, OpenAI, Anthropic, or offline rule engine).
    - Feeds measured detector numbers into prompt context to prevent hallucinated veracity labels.
    - Optional Google Fact Check Tools ClaimReview lookup (up to three matches) when `FACT_CHECK_API_KEY` is set; failures are logged to the reasoning trace, never fatal.
- [ ] **Remaining from Original Vision**:
  - **Vision Transformer (ViT) & EfficientNet Ensemble**:
    - End-to-end trained `vit_base_patch16_224` and `efficientnet_b4` heads.
    - Pixel-level manipulation segmentation mask output (Dice loss / BCE) for localization.
    - Facial bounding box localization and landmark alignment (RetinaFace / MTCNN) to evaluate face-swaps separately from scene backgrounds.
  - **AASIST & Mel-ResNet34 Deep Audio Models**:
    - RawNet / AASIST graph-attention network evaluating raw 16 kHz waveform phase anomalies.
    - 2D ResNet34 classifier over mel-spectrograms trained on ASVspoof 2021.
    - Audio fingerprinting / music identification (Shazam/Chromaprint style) when speech is absent.
  - **3D-ResNet / Temporal SyncNet**:
    - Temporal 3D convolutional network for continuous lip-to-speech synchronization.
    - Self-supervised temporal splice generator producing realistic cross-clip cuts and audio jitter.
  - **Multimodal RAG with Vector Retrieval**:
    - Dense text retrieval via sentence-transformers (`BAAI/bge-large-en-v1.5`).
    - Keyframe image vectorization via CLIP (`ViT-B/32`).
    - Vector index search over news claim registries and fact-checking APIs (Google Fact Check Tools API, ClaimReview schema).

---

### Level 3: Fusion & Explainability
- [x] **Implemented**:
  - 6-dimensional feature vector extraction:
    $$[c_{claim}, s_{visual}, s_{audio}, r_{sync}, \Delta_{offset}, r_{compression}]$$
  - XGBoost booster inference (`meta_learner.json`) with the trainer's `meta_learner_rf.pkl` Random Forest as a sibling fallback.
  - **Saturation Guard**: Bypasses booster when $P_{fake} < 0.05$ or $P_{fake} > 0.95$.
  - **Disagreement Guard**: Bypasses booster when $|Credibility_{xgb} - Score_{rule}| > 0.25$.
  - **Non-Compensatory Safety Clamping**: Clamps final score to $\le 0.39$ if any single anomaly is $\ge 0.85$.
  - **Explainability**: TreeSHAP feature attributions for booster; exact linear attribution for rule combiner.
  - Complete `TrustScoreCard` generation with itemized evidence trail.
- [ ] **Remaining from Original Vision**:
  - **Empirical Multi-Domain Training**: Retraining the meta-learner on genuine multimodal datasets (DFDC, FakeAVCeleb, NewsCLIPpings) with cross-validation rather than the synthetic bootstrap generator. The measurement half exists (`scripts/evaluate_accuracy.py`: labeled manifest → per-sample scores, ROC-AUC/PR-AUC/EER/Brier/recall-at-FPR, and a CSV that feeds `train_meta_learner.py --data-path`); the labeled corpus does not.
- **Reported Accuracy Numbers**: No detector or fusion precision/recall figure is published yet, because no labeled manifest has been scored. Claims in this document describe capability, not measured accuracy.
  - **Platform-Aware Dynamic Calibration**: Conditioning feature weights on platform bitrates (e.g., down-weighting visual artifacts on high-compression TikTok/WhatsApp clips while up-weighting vocoder cues).
  - **Multi-Class Forgery Classification**: Predicting specific manipulation classes (`FaceSwap`, `VoiceClone`, `FullSyntheticDiffusion`, `ContextMisattribution`) within the fusion layer.

---

### Level 4: API, UI & Production Infrastructure
- [x] **Implemented**:
  - FastAPI backend with asynchronous SSE job streaming (`/api/v1/jobs/{id}/stream`).
  - Thread-safe job management (`JobManager`) running on an internal thread pool.
  - Synchronous analysis endpoint (`POST /api/v1/analyze`).
  - Full report persistence and management (JSON, Markdown, and frame asset hydration).
  - Dynamic settings management with atomic JSON file persistence (`data/settings/*.json`).
  - Provider credentials can be saved from the dashboard into `data/settings/secrets.json` (mode `0600`, values never returned by the API), with `.env` as the fallback.
  - In-memory 2000-record log ring buffer (`/api/v1/system/logs`) and tool telemetry (`/api/v1/system/tools`).
  - React 19 + TypeScript + Vite + Tailwind CSS v4 interactive dashboard.
  - Configurable CORS allowlist (`CORS_ALLOW_ORIGINS`) and an in-process per-client rate limiter on `/api/v1/*` (`credo/api/middleware.py`).
  - **Data Retention Sweep**: `credo/utils/retention.py` runs an hourly daemon sweep that prunes raw media, frames, audio and spectrograms from `vid_*` folders older than `DATA_RETENTION_HOURS` (default 72), keeping `metadata.json`, `transcript.json` and every report. Age is the newest media file, so an in-flight scan is never pruned, `uploads/` is untouched, and the last sweep is reported under `retention` in `/api/v1/system/status`.
- [ ] **Remaining from Original Vision**:
  - **Distributed Celery + Redis Task Architecture**:
    - Decoupling job queuing from process memory.
    - Multi-worker task execution across dedicated GPU nodes.
  - **Persistent Relational Database**:
    - PostgreSQL schema storing job records, scorecards, audit histories, and user accounts.
  - **Security, Auth & Multi-Tenancy**:
    - API key authentication, JWT bearer tokens, and role-based access control (RBAC).
    - Sandboxed execution for `ffmpeg` and `yt-dlp` subprocesses.

---

## 3. Phased Engineering Roadmap

```mermaid
gantt
    title Credo Technical Roadmap
    dateFormat  YYYY-MM
    section Phase 1: Deep Learning Detectors
    ViT & EfficientNet Visual Head          :2026-11, 2026-12
    AASIST & Mel-ResNet Audio Head          :2026-12, 2027-01
    Face Detection & Crop Isolation         :2027-01, 2027-02
    section Phase 2: Conditioning Upgrades
    Real-ESRGAN Super-Resolution Hook       :2027-01, 2027-02
    Demucs Audio Denoising & Purifier       :2027-02, 2027-03
    WhisperX Forced Alignment               :2027-02, 2027-03
    section Phase 3: Multimodal RAG
    CLIP & BGE Vector Indexing              :2027-03, 2027-04
    Google Fact Check API Connector         :2027-04, 2027-05
    section Phase 4: Production Scale
    Celery + Redis Worker Architecture       :2027-04, 2027-05
    PostgreSQL Storage & Auth Layer         :2027-05, 2027-06
    Automated Retention Pruning             :2027-06, 2027-07
```

---

### Phase 1: Deep Learning Forensic Detectors (High Priority)
**Goal:** Transition from pure signal-processing heuristics to neural detector ensembles while preserving the heuristic baseline as an immutable fallback.

1. **Visual Detector Deep Learning Heads**:
   - Implement `credo/detectors/models/visual_vit.py`: `vit_base_patch16_224` backbone with pretrained deepfake classification weights.
   - Implement `credo/detectors/models/visual_efficientnet.py`: `efficientnet_b4` secondary voter.
   - Integrate RetinaFace / MTCNN face alignment: when faces are present, extract $224\times 224$ crops to detect boundary blending and face-swaps.
   - Add spatial mask output head for artifact localization.
2. **Audio Detector Deep Learning Heads**:
   - Implement `credo/detectors/models/audio_aasist.py`: RawNet-based spectral-temporal graph attention network analyzing raw waveforms.
   - Implement `credo/detectors/models/audio_mel_resnet.py`: ResNet34 classifier over mel-spectrogram tensors.
   - Benchmark against ASVspoof 2021 logical access evaluation set.
3. **Temporal Deep Sync**:
   - Implement SyncNet / Temporal 3D CNN for continuous A/V lip-sync error estimation.

---

### Phase 2: Signal Conditioning & Enhancement Upgrades
**Goal:** Prevent social media compression from triggering false positives on low-bitrate clips.

1. **Real-ESRGAN Preprocessing Hook**:
   - Add optional GPU enhancement step in `credo/preprocessing/pipeline.py`.
   - Reconstruct 2x high-frequency edge gradients prior to ELA and FFT inspection.
   - Ensure the original unenhanced frames are retained in the content lake for audit provenance.
2. **Demucs Speech Isolation**:
   - Implement audio purification in `credo/preprocessing/media_splitter.py`.
   - Separate noisy audio streams into `vocals.wav` and `background.wav`.
   - Pass isolated speech to the audio vocoder detector and Whisper ASR.
3. **WhisperX Phoneme Alignment**:
   - Upgrade `credo/preprocessing/transcriber.py` to optionally load WhisperX with wav2vec2 forced alignment.
   - Output millisecond-level word and phoneme timestamps for fine-grained lip-sync cross-referencing.

---

### Phase 3: Multimodal RAG & Semantic Fact Retrieval
**Goal:** Transform the Claim Verifier into an active investigation agent capable of detecting out-of-context genuine video recycling.

1. **Multimodal Embeddings**:
   - Compute sentence embeddings on transcripts using `BAAI/bge-large-en-v1.5`.
   - Compute visual feature embeddings on keyframes using `openai/clip-vit-base-patch32`.
   - Store embeddings in `data/content_lake/<video_id>/embeddings.npy`.
2. **Fact-Checking Knowledge Connector**:
   - [x] Implemented in `credo/detectors/rag/fact_check_client.py`: query Google Fact Check Tools API (`claims:search`) and ClaimReview database using `FACT_CHECK_API_KEY`; matches are normalised and prepended to `retrieved_evidence`.
   - Implement dense vector search against cached debunk databases.
3. **Multimodal Chain-of-Thought Verifier**:
   - Feed retrieved claim snippets, visual CLIP similarity scores, and detector measurements into structured CoT prompts.

---

### Phase 4: Production Scale & Enterprise Infrastructure
**Goal:** Transform Credo from a single-node research workbench into a horizontally scalable cloud service.

1. **Asynchronous Distributed Task Processing**:
   - Activate the Celery worker pattern backed by the existing `docker-compose.yml` Redis service.
   - Migrate `credo/api/jobs.py` to dispatch Celery tasks across worker containers.
   - Support dedicated GPU worker pools with sequential model loading.
2. **Persistent Relational Database**:
   - Implement SQLAlchemy / SQLModel models with PostgreSQL backend.
   - Persist job statuses, raw telemetry, user accounts, and scorecards.
3. **Security & Sandboxing**:
   - **CORS and rate limiting (implemented)**: `CORS_ALLOW_ORIGINS` (default: the Vite dev server) replaces the wildcard, and `/api/v1/*` is limited per client IP by `RATE_LIMIT_REQUESTS`/`RATE_LIMIT_WINDOW_SECONDS`, answering `429` with `Retry-After`. The limiter is in-process and dependency-free, so `slowapi` was not needed.
   - Implement API key authentication and JWT user auth (`/api/v1/auth`).
   - Run `ffmpeg` and `yt-dlp` subprocesses under isolated unprivileged Linux user accounts or gVisor sandbox.
4. **Data Lifecycle & Storage Governance**:
   - **Retention sweep (implemented)**: hourly daemon enforcing `DATA_RETENTION_HOURS=72`, pruning heavy video caches while preserving `metadata.json`, `transcript.json` and JSON scorecards.
   - S3 / MinIO object storage adapter for distributed content lake deployments.

---

### Phase 5: Empirical Benchmark & Dataset Curation
**Goal:** Replace the synthetic bootstrap meta-learner weights with high-confidence empirical training.

1. **Benchmark Ingestion Pipeline**:
   - Create dataset ingestion scripts for FaceForensics++, DFDC, FakeAVCeleb, and NewsCLIPpings.
   - Run Credo feature extraction across 5,000+ benchmark videos.
2. **Meta-Learner Retraining**:
   - Train XGBoost and Random Forest classifiers on real evaluation vectors.
   - Perform 5-fold cross-validation and hyperparameter optimization (`optuna`).
   - Calibrate confidence thresholds against real-world social media compression rates.

---

## 4. Subsystem File Map for Engineering Assignments

When assigning workstreams to contributors, reference the functional ownership map below:

```
Credo/
├── credo/
│   ├── ingestion/             <-- Track 1: YouTube API v3, proxy rotators, duration caps
│   ├── preprocessing/         <-- Track 1: Real-ESRGAN, Demucs, WhisperX, Mel filterbanks
│   ├── detectors/
│   │   ├── visual_detector.py <-- Track 2: ViT / EfficientNet models, facial alignment
│   │   ├── audio_detector.py  <-- Track 2: AASIST, RawNet, Mel-ResNet34, audio fingerprinting
│   │   ├── splice_detector.py <-- Track 2: SyncNet, 3D-ResNet temporal sequence models
│   │   └── claim_verifier.py  <-- Track 2: BGE / CLIP embeddings, Google Fact Check RAG
│   ├── fusion/                <-- Track 3: Empirical training, platform-aware calibration
│   └── api/                   <-- Track 4: Celery workers, Redis queue, Postgres, Auth
├── configs/
│   ├── pipeline_config.yaml   <-- Reference architecture specifications
│   └── models_config.yaml     <-- Deep learning weights and threshold specifications
├── scripts/
│   ├── train_meta_learner.py   <-- Benchmark retraining & cross-validation
│   ├── evaluate_accuracy.py    <-- Labeled-manifest accuracy harness (AUC/EER/recall)
│   └── generate_dataset_*.py   <-- Self-supervised dataset generation
└── frontend/                  <-- Track 4: React 19 UI, mask overlays, audio scrubbers
```
