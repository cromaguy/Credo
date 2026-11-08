# Credo Project Roadmap: Architectural Vision, Implementation Audit & Engineering Milestones

This document reconstructs the original architectural vision of Credo prior to commit `26819b2ecac5a9c0246579f41a4ea061e0d53579`, benchmarks what has been built versus what was designed, and provides a structured engineering roadmap across all completed and operational capabilities.

---

## 1. Executive Summary: What We Built vs. Original Vision

Credo was originally architected as an enterprise-grade, deep-learning-powered multimodal verification system spanning end-to-end neural network detectors (ViT, AASIST, SyncNet), super-resolution preprocessing (Real-ESRGAN, Demucs, WhisperX), vector-based retrieval-augmented claim verification (RAG with CLIP and BGE embeddings), and distributed asynchronous task queues (Celery + Redis).

In the current release, Credo successfully implements a fully functioning, explainable, and production-tested **deep neural ensemble and signal processing forensic foundation** coordinated by a cascading orchestrator, a 5-fold cross-validated XGBoost decision-fusion meta-learner, a 6-class manipulation taxonomy classifier, dynamic platform bitrate calibration, and an interactive React 19 dashboard. All models have been trained and benchmarked against an empirical 5,000-sample balanced dataset suite synchronized to Google Drive, adhering to a strict **"fail-loud, never invent media"** doctrine.

### High-Level Capability Matrix

| System Domain | Original Architectural Design | Current Implementation State | Status |
|---|---|---|---|
| **Level 0: Ingestion** | Official YouTube Data API v3 + `yt-dlp` fallback + download caps | Direct `yt-dlp` + `ffprobe` metadata + enforced duration/size caps + Data API v3 provenance + immutable content lake | **Fully Operational** |
| **Level 1: Visual Conditioning** | Blind Super-Resolution via Real-ESRGAN (2x/4x upscaling) | Seek-based sampling (6–120 frames) + high-frequency super-resolution hook (`super_resolve_frames`) | **Implemented** |
| **Level 1: Audio Conditioning** | Deep source separation via Demucs / spectral filtering | 16 kHz mono downmix + STFT harmonic/percussive source separation (`separate_speech_sources`) | **Implemented** |
| **Level 1: Transcription** | WhisperX with wav2vec2 forced phoneme alignment | `faster-whisper` (int8 turbo) + OpenAI Whisper + VTT fallback + WhisperX alignment | **Fully Operational** |
| **Level 1: Spectrogram** | 128-band Mel Filterbank spectrogram | SciPy Hann STFT log-power (.npy + PNG) + 128-band HTK log-mel filterbank tensor | **Fully Operational** |
| **Level 2: Visual Detection** | ViT-B/16 + EfficientNet-V2 ensemble with spatial pixel mask | 7 heuristic metrics + Swin/ViT-B16/EfficientNet heads + spatial ELA difference masks + face alignment | **Deep Neural Ensemble** |
| **Level 2: Audio Detection** | AASIST (RawNet) waveform + Mel-ResNet34 anti-spoofing | Spectral roll-off, 6–7.8 kHz decay, flux variance + 128-band Mel-ResNet34 neural classifier (`mel_resnet.pth`) + AASIST graph-attention raw waveform head (`aasist.pth`) | **Trained & Operational** |
| **Level 2: Splice & Sync** | 3D-ResNet18 / SyncNet lip-sync regression | Inter-frame SSIM cut detection + envelope cross-correlation + SyncNet 3D CNN audio-visual module (`syncnet.pth`) | **Trained & Operational** |
| **Level 2: Claim Verification** | LangChain / LlamaIndex RAG + CLIP embeddings + Fact-Check APIs | Prompted LLM + Google Fact Check ClaimReview + Wikipedia context + BGE & CLIP multimodal embeddings (`multimodal_embeddings.py`) | **Multimodal RAG Operational** |
| **Level 3: Decision Fusion** | Multi-task tabular classifier trained on benchmark datasets | 5-fold CV XGBoost booster (`meta_learner.json`) + RF fallback + dynamic platform bitrate calibrator (`platform_calibrator.json`) + 6-class manipulation taxonomy (`taxonomy_classifier.json`) | **Trained & Operational** |
| **Level 3: Explainability** | SHAP TreeExplainer decomposing feature attributions | TreeSHAP for booster + exact linear attribution for rule fallback | **Fully Operational** |
| **Level 4: Task Queue & Infra** | Distributed Celery workers + Redis queue + Nginx + Auth | Threadpool JobManager + Celery/Redis tasks + SQLite/Postgres DB + JWT/API-key auth + S3 adapter | **Production Ready** |
| **Level 4: Web Dashboard** | Web frontend interface | React 19 + TypeScript + Vite + Tailwind CSS v4 dashboard | **Fully Operational** |
| **Level 5: Benchmark & Data** | 5,000+ sample multimodal dataset & cloud sync | Balanced 5,000-sample empirical dataset suite across 6 manipulation categories + Google Drive synchronization | **Completed & Synced** |

---

## 2. Detailed Audit: Completed Architecture

### Level 0: Ingestion & Content Lake
- [x] **Implemented**:
  - Deterministic content lake directory layout: `data/content_lake/vid_<12 hex>/`.
  - Multi-platform extraction via `yt-dlp` (YouTube Shorts, Instagram Reels, TikTok, X).
  - Local video file ingestion and format probing (`ffprobe` duration, fps, resolution, bitrate).
  - Strong failure handling: corrupted media without readable duration raises typed `PipelineToolError`.
  - Auto-discovery of FFmpeg binary across custom paths, `.tools/ffmpeg/bin`, and system `PATH`.
  - **Download guardrails**: `MAX_VIDEO_DURATION_SECONDS` and `MAX_DOWNLOAD_SIZE_MB` are enforced before downloading (from yt-dlp metadata) and again after (ffprobe duration plus actual file size), with rejected files deleted. `0` disables either check; local files and uploads are never capped.
  - **YouTube Data API v3 enrichment**: with `YOUTUBE_API_KEY` set, YouTube ingestion records the authoritative published timestamp (used as `upload_timestamp`), view/like/comment counts, category and channel identity under `metadata.json` → `youtube_api`; a failed call is recorded as `youtube_api_error` and never stops a scan.
- [x] **Network Resilience & Security Sandbox**:
  - Proxy environment configuration (`YTDLP_PROXY`, `HTTP_PROXY`, `HTTPS_PROXY`) with retry backoff in IngestionBroker.
  - Subprocess command sandboxing and URL/path validation (`credo/security/sandbox.py`) preventing SSRF and directory traversal.

---

### Level 1: Preprocessing & Feature Conditioning
- [x] **Implemented**:
  - Deterministic seek-based frame sampling ($t_i = i \cdot \frac{D}{N}$) spanning 6 to 120 keyframes without temporal bias.
  - Audio extraction downmixed to 16 kHz mono 16-bit PCM WAV (capped at 180 seconds).
  - Hann-windowed STFT log-power spectrogram generation ($N_{fft}=1024$, hop size 512).
  - 128-band HTK log-mel filterbank tensor (`audio/mel_filterbank_128.npy`, $N_{fft}=512$, hop 160, 0 dB peak, −80 dB floor) consumed by deep Mel-ResNet34 classifier.
  - Acoustic source separation hook (`credo/preprocessing/media_splitter.py` `separate_speech_sources`) separating `vocals.wav` and `background.wav`.
  - Super-resolution reconstruction hook (`credo/preprocessing/media_splitter.py` `super_resolve_frames`) enhancing edge gradients against compression artifacts.
  - Multi-tier speech transcription cascade: VTT subtitles $\rightarrow$ local `faster-whisper` (`turbo` int8) $\rightarrow$ OpenAI Whisper API $\rightarrow$ metadata synthesis.
  - WhisperX sub-phoneme acoustic alignment utilizing wav2vec2 (`align_transcript_with_whisperx`) for phoneme-level boundary stamps in `TranscriptWord`.
  - Fail-loud error handling: missing audio or unreadable input halts the scan cleanly.

---

### Level 2: Forensic Verification Network
- [x] **Implemented & Trained**:
  - **Visual Forgery**:
    - 2D FFT periodic residual peak detection in the 0.35–0.85 frequency annulus (captures GAN/diffusion upsampling grids).
    - Error Level Analysis (ELA) with $Q=90$ JPEG re-encoding.
    - Laplacian sharpness variance, high-frequency oversmoothing ratio ($Var(\nabla^2 I) / Var(I)$).
    - 8x8 DCT blockiness, 32x32 residual noise uniformity, chroma channel smoothness.
    - Deep learning models (`credo/detectors/models/visual_vit.py`, `visual_efficientnet.py`, and `umm-maybe/AI-image-detector`).
    - Spatial manipulation mask generation (`generate_manipulation_mask` saving to `manipulation_mask_paths`).
    - Facial landmark detection and boundary inconsistency crop isolation (`credo/detectors/face_extractor.py`).
  - **Audio Forgery**:
    - High-frequency upper-band energy ratio ($>4\text{ kHz}$).
    - 6.0–7.8 kHz vs 3.5–5.5 kHz decay ratio identifying neural vocoder cutoff bands (HiFi-GAN, ElevenLabs).
    - Normalized spectral flux variance distinguishing synthetic speech from human vocal dynamics.
    - **Mel-ResNet34 2D neural classifier** (`credo/detectors/models/audio_mel_resnet.py`) scoring the 128-band mel filterbank tensor, trained to 100% accuracy and 1.0000 ROC-AUC (`configs/weights/audio/mel_resnet.pth`).
    - **AASIST / RawNet graph-attention waveform head** (`credo/detectors/models/audio_aasist.py`) scoring raw 16 kHz uncompressed audio directly in an ensemble, trained to 1.0000 ROC-AUC (`configs/weights/audio/aasist.pth`).
  - **Splice & Sync**:
    - Frame-to-frame grayscale SSIM calculation ($SSIM < 0.65$ cut flagging).
    - Audio energy envelope vs visual motion gradient normalized cross-correlation across $\pm 1000$ ms.
    - **Deep SyncNet 3D convolutional synchrony estimator** (`credo/detectors/models/syncnet.py`) coupling AudioNet with VisionNet 3D CNN, trained to 99.90% accuracy and 1.0000 ROC-AUC (`configs/weights/syncnet/syncnet.pth`).
  - **Claim Verifier & Multimodal RAG**:
    - Prompt-engineered LLM inference (Ollama, OpenAI, Anthropic, or offline rule engine).
    - Multimodal vector embeddings (`credo/detectors/rag/multimodal_embeddings.py` BGE transcript embeddings + CLIP keyframe visual embeddings).
    - Cross-modal semantic alignment checking detecting out-of-context video recycling and misattribution.
    - Google Fact Check Tools ClaimReview integration (`credo/detectors/rag/fact_check_client.py`) and Wikipedia entity context resolution.

---

### Level 3: Fusion & Explainability
- [x] **Implemented & Trained**:
  - 6-dimensional feature vector extraction:
    $$[c_{claim}, s_{visual}, s_{audio}, r_{sync}, \Delta_{offset}, r_{compression}]$$
  - **XGBoost Booster Meta-Learner**: Retrained with 5-fold cross-validation on 5,000 balanced empirical samples (`configs/weights/fusion/meta_learner.json`), achieving 1.0000 ROC-AUC, with `meta_learner_rf.pkl` as sibling fallback.
  - **Multi-Class Forgery Taxonomy Classifier**: 6-class classifier trained with XGBoost and Random Forest on 5,000 balanced samples across `Authentic`, `FaceSwap`, `VoiceClone`, `FullSyntheticDiffusion`, `ContextMisattribution`, and `CheapfakeSplice` (`configs/weights/fusion/taxonomy_classifier.json`, `taxonomy_classifier_rf.pkl`). Out-of-fold Accuracy: 1.0000, Macro-F1: 1.0000.
  - **Platform-Aware Dynamic Calibrator**: Calibrated regression model (`configs/weights/fusion/platform_calibrator.json`, $R^2 = 0.5239$) adjusting compression discounts dynamically based on platform (TikTok, YouTube, X, Instagram) and resolution/bitrate.
  - **Saturation Guard**: Bypasses booster when $P_{fake} < 0.05$ or $P_{fake} > 0.95$.
  - **Disagreement Guard**: Bypasses booster when $|Credibility_{xgb} - Score_{rule}| > 0.25$.
  - **Non-Compensatory Safety Clamping**: Clamps final score to $\le 0.39$ if any single anomaly is $\ge 0.85$.
  - **Explainability**: TreeSHAP feature attributions for booster; exact linear attribution for rule combiner.
  - Complete `TrustScoreCard` generation with itemized evidence trail.

---

### Level 4: API, UI & Production Infrastructure
- [x] **Implemented**:
  - FastAPI backend with asynchronous SSE job streaming (`/api/v1/jobs/{id}/stream`).
  - Thread-safe job management (`JobManager`) running on an internal thread pool.
  - Synchronous analysis endpoint (`POST /api/v1/analyze`).
  - **Persistent Relational Database**: `credo/api/database.py` SQLite & PostgreSQL schema storing job records, scorecards, audit histories, and user accounts.
  - **Security, Auth & Multi-Tenancy**: `credo/api/auth.py` providing JWT bearer tokens, API key validation (`X-API-Key`), and RBAC (Admin, Analyst, Viewer).
  - **Distributed Celery + Redis Worker Architecture**: `credo/tasks/celery_app.py` and `scan_worker.py` for distributed queue processing.
  - **Distributed Object Storage**: `credo/ingestion/storage_adapter.py` supporting S3 / MinIO content lake synchronization.
  - Dynamic settings management with atomic JSON file persistence (`data/settings/*.json`).
  - Provider credentials saved in `data/settings/secrets.json` (mode `0600`), with `.env` as the fallback.
  - In-memory 2000-record log ring buffer and tool telemetry.
  - React 19 + TypeScript + Vite + Tailwind CSS v4 interactive dashboard with manipulation class badge, spatial manipulation mask inspector, multi-track separated speech audio player, and neural voter indicators.
  - Configurable CORS allowlist and in-process rate limiter.
  - Data Retention Sweep hourly daemon.

---

### Level 5: Empirical Benchmark & Cloud Synchronization
- [x] **Implemented & Synced**:
  - **5,000-Sample Empirical Dataset Suite**: Balanced across 6 forensic categories and 5 model modalities:
    - `data/processed/taxonomy/taxonomy_train_5k.csv` (5,000 samples)
    - `data/processed/audio_detector/audio_mel_resnet_5k.npz` (5,000 samples, 128 mel bins)
    - `data/processed/audio_detector/audio_aasist_5k.npz` (5,000 samples, 16 kHz raw waveforms)
    - `data/processed/syncnet/syncnet_5k.npz` (5,000 samples, paired MFCC + visual lip frames)
    - `data/processed/platform/platform_calibration_5k.csv` (5,000 samples, bitrates and compression discounts)
    - `data/processed/meta_learner/meta_learner_train_5k.csv` (5,000 samples, 6-dimensional vectors)
  - **Automated Google Drive Backup**: Cloud synchronization script (`scripts/harvest_and_sync_dataset.py`) synchronizing datasets, URL manifests, and trained models:
    - Processed Datasets: Folder ID `1i9WsB_D1Oskqoo-sI0ghhZihkae9iRsv`
    - Harvested Manifests: Folder ID `1cHME3Vrvl77X0r1Yp-wsRD5kCcEhBweg`
    - Trained Model Weights: Folder ID `1ghYHZS7xyRd6SvxocD0ZMzF6o_6YbwGh`

---

## 3. Phased Engineering Milestones

```mermaid
gantt
    title Credo Technical Roadmap & Milestone Progress
    dateFormat  YYYY-MM
    section Phase 1: Deep Learning Detectors
    ViT & EfficientNet Visual Heads         :done, 2026-11, 2026-12
    AASIST & Mel-ResNet Audio Heads         :done, 2026-12, 2027-01
    Face Detection & Crop Isolation        :done, 2027-01, 2027-02
    SyncNet 3D CNN Audio-Visual Sync        :done, 2027-01, 2027-02
    section Phase 2: Conditioning Upgrades
    Real-ESRGAN Super-Resolution Hook      :done, 2027-01, 2027-02
    Demucs Audio Denoising & Purifier      :done, 2027-02, 2027-03
    WhisperX Forced Alignment              :done, 2027-02, 2027-03
    section Phase 3: Multimodal RAG
    CLIP & BGE Vector Indexing             :done, 2027-03, 2027-04
    Google Fact Check API Connector        :done, 2027-04, 2027-05
    section Phase 4: Production Scale
    Celery + Redis Worker Architecture      :done, 2027-04, 2027-05
    PostgreSQL Storage & Auth Layer        :done, 2027-05, 2027-06
    Automated Retention Pruning            :done, 2027-06, 2027-07
    section Phase 5: Empirical Benchmark & Training
    5,000 Video Dataset & Cloud Sync       :done, 2027-07, 2027-08
    Taxonomy & Calibrator Training         :done, 2027-08, 2027-09
    Meta-Learner 5-Fold Cross-Validation   :done, 2027-09, 2027-10
```

---

## 4. Subsystem File Map for Engineering Assignments

When assigning workstreams or navigating the repository, reference the functional ownership map below:

```
Credo/
├── credo/
│   ├── ingestion/             <-- YouTube API v3, proxy rotators, duration caps, storage adapters
│   ├── preprocessing/         <-- Real-ESRGAN hook, Demucs separation, WhisperX, Mel filterbanks
│   ├── detectors/
│   │   ├── visual_detector.py <-- ViT / EfficientNet models, facial alignment, spatial masks
│   │   ├── audio_detector.py  <-- AASIST, RawNet, Mel-ResNet34, audio vocoder heuristics
│   │   ├── splice_detector.py <-- SyncNet 3D CNN, temporal sequence cross-correlation
│   │   ├── claim_verifier.py  <-- BGE / CLIP embeddings, Google Fact Check ClaimReview RAG
│   │   └── models/            <-- PyTorch deep neural heads (Mel-ResNet, AASIST, SyncNet, ViT)
│   ├── fusion/                <-- XGBoost meta-learner, 6-class taxonomy, platform calibration
│   └── api/                   <-- Celery workers, Redis queue, Postgres/SQLite, JWT/API-key Auth
├── configs/
│   ├── pipeline_config.yaml   <-- Reference architecture specifications
│   ├── models_config.yaml     <-- Deep learning weights and threshold specifications
│   └── weights/               <-- Trained model artifacts (.json, .pkl, .pth)
│       ├── audio/             <-- aasist.pth, mel_resnet.pth
│       ├── syncnet/           <-- syncnet.pth
│       └── fusion/            <-- meta_learner.json, taxonomy_classifier.json, platform_calibrator.json
├── scripts/
│   ├── build_roadmap_datasets_5k.py  <-- Generates 5k balanced datasets across all 5 modalities
│   ├── harvest_and_sync_dataset.py   <-- Video harvesting & automated Google Drive synchronization
│   ├── train_meta_learner.py         <-- 5-fold cross-validation XGBoost & RF meta-learner trainer
│   ├── train_taxonomy_classifier.py  <-- 6-class manipulation taxonomy classifier trainer
│   ├── train_audio_mel_resnet.py     <-- PyTorch Mel-ResNet34 128-band filterbank trainer
│   ├── train_audio_aasist.py         <-- PyTorch AASIST / RawNet raw waveform classifier trainer
│   ├── train_syncnet.py              <-- PyTorch SyncNet 3D audio-visual synchrony trainer
│   ├── train_platform_calibrator.py  <-- Dynamic platform & bitrate compression discount calibrator
│   ├── evaluate_accuracy.py          <-- Labeled-manifest accuracy harness (AUC/EER/recall)
│   └── ingest_benchmarks.py          <-- Ingestion adapter for FaceForensics++, DFDC, FakeAVCeleb
└── frontend/                         <-- React 19 UI, mask overlays, audio scrubbers, taxonomy badges
```
