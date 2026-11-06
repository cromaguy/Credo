# Credo: Multimodal Social Media Video Credibility Verification

Credo analyses a social media video (reel, short, or uploaded clip) and produces an
explainable **Trust Score Card**: a credibility score, a verdict, per-modality
forensic measurements, and the evidence behind each one.

The pipeline runs in four cascading levels: ingestion, media conditioning and
feature extraction, four parallel forensic detectors, then fusion into a scorecard.
Every stage reports what it actually measured, and a required tool that fails stops
the scan with a typed error instead of silently substituting placeholder media.

---

## What is implemented today

Credo is a working forensics pipeline built on signal processing, `ffmpeg`, ASR and an
optional learned image classifier. It is deliberately honest about which stages are
heuristic and which are model-backed.

| Capability | Status | How it works |
|---|---|---|
| URL / file ingestion | Implemented | `yt-dlp` download plus `ffprobe` metadata, or local file copy, into a content lake; optional YouTube Data API provenance when `YOUTUBE_API_KEY` is set |
| Frame sampling | Implemented | `ffmpeg` samples 6–120 PNGs spread evenly across the clip duration |
| Speech conditioning | Implemented | `ffmpeg` extracts 16 kHz mono PCM for ASR plus a native-rate track for the audio detector, each capped at 180 s |
| Spectrogram | Implemented | SciPy STFT (1024-point FFT, 512 hop) saved as `.npy` and PNG |
| Mel filterbank | Implemented | 128-band HTK log-mel tensor at 16 kHz (`audio/mel_filterbank_128.npy`) for the planned learned audio head |
| Transcription | Implemented | `faster-whisper` (default `turbo`, int8), OpenAI Whisper API, or VTT subtitles, with configurable fallback |
| Visual forgery detection | Implemented | FFT periodic-peak analysis, Error Level Analysis, Laplacian sharpness, high-frequency ratio, blockiness, noise uniformity, chroma smoothness; optional Hugging Face classifier (`umm-maybe/AI-image-detector`) blends into the per-frame score |
| Audio forgery detection | Implemented (heuristic) | STFT high-band energy, 6–7.8 kHz decay ratio, normalized spectral flux variance |
| Splice / A-V sync detection | Implemented | Frame-to-frame SSIM drops for cuts, cross-correlation of audio envelope vs. frame motion for offset |
| Claim verification | Implemented | Local Ollama, OpenAI, Anthropic, or an offline rule engine; the prompt receives the measured detector numbers, plus optional Google Fact Check ClaimReview evidence when `FACT_CHECK_API_KEY` is set |
| Fusion | Implemented | XGBoost booster (`configs/weights/fusion/meta_learner.json`), Random Forest sibling fallback, and a deterministic weighted-rule guard |
| Explainability | Implemented | SHAP TreeSHAP when the booster is used, linear attribution otherwise |
| Reports | Implemented | JSON + Markdown scorecards in `reports/`, per-frame and audio detail sections |
| Data retention | Implemented | An hourly daemon sweep prunes lake media older than `DATA_RETENTION_HOURS` (72 h) and keeps `metadata.json`, `transcript.json` and reports |
| REST API + SSE jobs | Implemented | FastAPI with in-process job threads and event streaming |
| API protections | Implemented (no auth) | CORS restricted to `CORS_ALLOW_ORIGINS` and a per-client rate limit on `/api/v1/*`; authentication is not implemented |
| Web UI | Implemented | React 19 + TypeScript + Vite + Tailwind 4 dashboard |
| Meta-learner training | Implemented | `scripts/train_meta_learner.py` (XGBoost, Random Forest fallback) |
| Dataset generation | Implemented | `scripts/generate_dataset_from_links.py` and `scripts/generate_splice_dataset.py` |

### Designed, not yet implemented

These appear in the architecture docs as design intent but are **not** in the code
path. Do not assume they run:

- Real-ESRGAN super-resolution, Demucs source separation, WhisperX forced alignment
- Vector retrieval (CLIP / bge embeddings, LangChain/LlamaIndex RAG, fact-check APIs)
- Trained ViT/EfficientNet/AASIST detector heads; there is no detector training loop in this repo
- Celery/Redis task workers (the Compose file provisions Redis, but the app does not use it)
- Authentication and multi-tenant isolation on the API

See [docs/architecture.md](docs/architecture.md#12-implemented-vs-designed) for the
full comparison.

---

## Pipeline

```
[ URL or local file ]
        │
        ▼  Level 0 — IngestionBroker (yt-dlp, ffprobe)
[ Content lake: raw video + metadata.json ]
        │
        ▼  Level 1 — PreprocessingPipeline (ffmpeg, SciPy, faster-whisper)
[ Frames, 16 kHz speech WAV, mel spectrogram, transcript ]
        │
        ▼  Level 2 — three detectors in a thread pool, then the claim verifier
[ Visual | Audio | Splice ]  ──►  [ Claim & Intent (transcript + measured signals) ]
        │
        ▼  Level 3 — MetaLearner → WeightedRuleCombiner fallback
[ SHAP attributions + TrustScoreCard ]
        │
        ▼
[ reports/report_<video_id>.json and .md ]
```

Verdicts are derived from the credibility score:

| Credibility score | Verdict |
|---|---|
| `< 0.40` | `HIGH_RISK_MANIPULATED` |
| `0.40 ≤ score < 0.70` | `SUSPICIOUS` |
| `>= 0.70` | `CREDIBLE` |

The weighted rule combiner clamps the score to `0.39` when any single modality
reports an anomaly `>= 0.85`, so one strong signal cannot be averaged away.

---

## Repository layout

```
Credo/
├── credo/
│   ├── config.py              # Pydantic settings + persisted settings files
│   ├── schemas.py             # Pydantic contracts between pipeline levels
│   ├── orchestrator.py        # CredoPipeline: runs Levels 0-3, emits progress
│   ├── cli.py                 # `credo analyze`, `credo dataset build`, `credo version`
│   ├── banner.py              # ASCII banner
│   ├── errors.py              # PipelineToolError
│   ├── api/
│   │   ├── app.py             # FastAPI routes, telemetry, settings, Ollama control
│   │   ├── jobs.py            # In-memory JobManager + SSE streaming
│   │   └── middleware.py      # CORS allowlist + per-client rate limit
│   ├── ingestion/
│   │   ├── broker.py          # yt-dlp / local-file ingestion
│   │   └── content_lake.py    # Per-video artifact folders
│   ├── preprocessing/
│   │   ├── pipeline.py        # Level 1 orchestration
│   │   ├── media_splitter.py  # ffmpeg frame/audio extraction (fails loudly)
│   │   ├── transcriber.py     # faster-whisper / OpenAI Whisper / VTT
│   │   ├── mel_filterbank.py  # 128-band HTK log-mel tensor
│   │   └── spectrogram.py     # STFT power spectrogram
│   ├── detectors/
│   │   ├── base.py            # BaseDetector interface
│   │   ├── visual_detector.py # Heuristics + optional HF classifier
│   │   ├── audio_detector.py  # Vocoder/cutoff and flux analysis
│   │   ├── splice_detector.py # SSIM cuts + A/V sync
│   │   ├── claim_verifier.py  # Delegates to an LLM client
│   │   └── llm_client.py      # Ollama / OpenAI / Anthropic / offline rules
│   ├── fusion/
│   │   ├── meta_learner.py    # model loader (XGBoost / Random Forest) + guards
│   │   ├── rule_combiner.py   # Deterministic weighted fallback
│   │   └── explainer.py       # SHAP TreeExplainer or linear attribution
│   ├── reporting/scorecard.py # TrustScoreCard assembly + JSON/Markdown export
│   └── utils/
│       ├── ffmpeg.py          # Binary discovery, ffprobe, telemetry
│       ├── retention.py       # Scheduled pruning of lake media
│       ├── tool_health.py     # Last real run per tool
│       └── log_buffer.py      # In-memory log ring buffer for the UI
├── frontend/                  # React 19 + Vite dashboard (see frontend/README.md)
├── configs/
│   ├── pipeline_config.yaml   # Reference document only — not read at runtime
│   ├── models_config.yaml     # Reference document only — not read at runtime
│   └── weights/fusion/meta_learner.json
├── scripts/
│   ├── demo_pipeline.py           # End-to-end run with console output
│   ├── generate_dataset_from_links.py
│   ├── generate_splice_dataset.py # Simulated splice manifests
│   ├── evaluate_accuracy.py       # Accuracy harness over a labeled manifest
│   ├── train_meta_learner.py
│   └── install_ffmpeg.py          # Portable FFmpeg installer
├── tests/                     # 55 pytest tests
├── docs/                      # Architecture, onboarding, dataset, training, deployment
├── launch.sh / launch.bat     # One-command launcher
├── Dockerfile
└── docker-compose.yml
```

`configs/*.yaml` describe the intended architecture of each component; the running
code reads settings from environment variables and `data/settings/*.json` instead.

---

## Quickstart

### Prerequisites

- Python 3.12+
- Node.js 20+ and npm (only for the web UI)
- FFmpeg on `PATH`, in `.tools/ffmpeg/bin`, or configured later through the UI.
  The UI can also install a portable build (`scripts/install_ffmpeg.py`).
- Ollama is optional. Without it, choose **Offline Heuristics** in the UI; the
  claim verifier then uses deterministic rules.

### One-command launch

```bash
./launch.sh          # macOS / Linux
launch.bat           # Windows
```

The launcher creates `.venv`, installs `requirements.txt` plus the package, copies
`.env.example` to `.env` on first run, installs `frontend/node_modules`, starts the
API on `127.0.0.1:8000`, and opens the UI on <http://localhost:5173>.

Dependencies are reinstalled only when `.venv/.credo-deps-v3` is missing or
`requirements.txt` is newer, so subsequent runs start immediately.

You can also start just the UI (`cd frontend && npm run dev`) and use the
**Set up Credo** action in the onboarding screen; the Vite dev server's supervisor
plugin creates the virtualenv, installs dependencies, and starts the backend.

### Manual setup

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

cp .env.example .env        # then edit if needed
uvicorn credo.api.app:app --host 127.0.0.1 --port 8000

# in a second terminal
cd frontend && npm install && npm run dev
```

### Docker

```bash
docker compose up --build
```

The container serves the API on port 8000 and mounts `./reports`. It does **not**
build or serve the frontend; use the Vite dev server or build `frontend/dist`
yourself. The Compose file also starts Redis, which the current application does not
use (kept for the planned worker architecture).

---

## Command line

```bash
# Analyse a URL or a local file, writing JSON + Markdown reports
credo analyze "https://www.youtube.com/shorts/VIDEO_ID" --output-dir ./reports
credo analyze ./clip.mp4 --output-dir ./reports --lake-dir ./data/content_lake

# Version banner
credo version

# Build training data from links
credo dataset build --links-file urls.csv --output-dir ./data
credo dataset build --url "https://www.instagram.com/reel/XYZ" --label 1 --output-dir ./data
```

`urls.csv` accepts one URL per line with an optional comma-separated label
(`0` authentic, `1` manipulated); lines beginning with `#` are skipped.

The demo script prints the scorecard to the terminal:

```bash
python scripts/demo_pipeline.py https://youtu.be/VIDEO_ID --output-dir ./reports
```

---

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service liveness and version |
| `POST` | `/api/v1/analyze` | Synchronous analysis, returns a `TrustScoreCard` |
| `POST` | `/api/v1/jobs` | Queue an async job (`202` + `job_id`) |
| `GET` | `/api/v1/jobs/{job_id}` | Job status, progress, scorecard, error |
| `GET` | `/api/v1/jobs/{job_id}/stream` | SSE progress stream (`status`, `progress`, `complete`, `error`, `cancel`) |
| `DELETE` | `/api/v1/jobs/{job_id}` | Cancel a queued/running job |
| `POST` | `/api/v1/upload` | Upload media into the content lake (`auto_verify=true` queues a job) |
| `GET` | `/api/v1/reports` | List stored reports |
| `GET` | `/api/v1/reports/{video_id}` | Full report JSON (hydrated with content and transcript) |
| `GET` | `/api/v1/reports/{video_id}/markdown` | Markdown report |
| `GET` | `/api/v1/reports/{video_id}/frames` | Extracted keyframe filenames |
| `POST` | `/api/v1/reports/{video_id}/rerun` | Re-run using cached media |
| `DELETE` | `/api/v1/reports/{video_id}` | Delete one report and its lake folder |
| `DELETE` | `/api/v1/reports` or `/api/v1/cache` | Clear all reports, lake folders, and in-memory jobs |
| `GET` | `/api/v1/system/status` | Storage, report count, FFmpeg availability, active jobs, retention sweep state |
| `GET` | `/api/v1/system/tools` | Per-tool telemetry and last real run |
| `GET`/`DELETE` | `/api/v1/system/logs` | Runtime log ring buffer |

Settings endpoints cover media depth (`/api/v1/settings/media`), transcription
(`/settings/transcription`), the AI engine (`/settings/llm`, `/settings/llm/test`),
FFmpeg (`/settings/tools/ffmpeg`), and Ollama model management
(`/settings/ollama/*`, `/system/ollama/start|restart`).

Full request/response examples are in
[docs/deployment_guide.md](docs/deployment_guide.md#5-http-api-reference).

---

## Configuration

Environment variables are read from `.env` at import time. Values saved from the
Settings UI live in `data/settings/*.json` and take precedence for the engine,
transcription, media, and tool settings — see `.env.example` for the annotated list.

The settings that change pipeline behaviour most often:

| Variable | Default | Effect |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `offline`, `openai`, `anthropic` |
| `OLLAMA_MODEL` | `auto` | `auto` picks the largest installed model |
| `ASR_PROVIDER` | `faster-whisper` | `faster-whisper`, `openai`, `subtitles` |
| `ASR_MODEL` | `turbo` | `tiny`, `base`, `small`, `medium`, `turbo`, `large-v3-turbo` |
| `FRAME_SAMPLE_COUNT` | `30` | Keyframes sampled per video, clamped to 6–120 |
| `HF_VISUAL_ENABLED` | `true` | Blend the Hugging Face frame classifier when installed |
| `DEVICE` | `cpu` | Torch device for the vision model and ASR |
| `CONTENT_LAKE_DIR` | `./data/content_lake` | Cached media and derived artifacts |
| `REPORTS_DIR` | `./reports` | JSON/Markdown report output |
| `DATA_RETENTION_HOURS` | `72` | Lake media older than this is pruned hourly; audit JSON and `reports/` are kept. `0` disables pruning |
| `CORS_ALLOW_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Browser origins allowed to call the API; `*` reopens the old behaviour |
| `RATE_LIMIT_REQUESTS` | `240` | Requests per client IP per window on `/api/v1/*`; `0` disables the limit |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Window used by the rate limiter |
| `YOUTUBE_API_KEY` | unset | Optional Data API v3 enrichment for YouTube ingestion (published time, views, category, channel); failures are recorded, never fatal |
| `FACT_CHECK_API_KEY` | unset | Optional Google Fact Check Tools lookup for claim verification; failures are traced, never fatal |

Provider keys can also be saved from **Settings → AI Engine → API Keys**. They are
written to `data/settings/secrets.json` (created with mode `0600`), are never returned
by the API, and a saved key overrides `.env`; **Forget** removes the saved copy and
falls back to `.env`.

`NUM_WORKERS` is currently only surfaced in telemetry (unused). `YOUTUBE_API_KEY` and
`FACT_CHECK_API_KEY` are optional: they enrich YouTube ingestion and claim
verification respectively, and their failures never stop a scan.
`MAX_VIDEO_DURATION_SECONDS` (default 300) and
`MAX_DOWNLOAD_SIZE_MB` (default 250) are enforced for remote downloads: yt-dlp's
reported duration/size is checked before downloading, and the downloaded file is
checked again. Set either to `0` to disable the check. Local files and uploads are
not limited.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

120 tests cover schemas, detector math (FFT/ELA/STFT/SSIM), the mel filterbank,
YouTube enrichment, Fact Check retrieval, the LLM clients,
fusion/rule combiner, ingestion limits, retention pruning, CORS/rate-limit
protections, the API, dataset generation, accuracy evaluation, and an end-to-end
pipeline run on generated local media. Some tests
require FFmpeg; the network-dependent CLI step in CI (`credo analyze` against a
YouTube URL) will fail offline.

```bash
ruff check credo/ tests/ scripts/
ruff format credo/ tests/
mypy credo/ --ignore-missing-imports
```

---

## Documentation

- [Roadmap](ROADMAP.md) — architectural vision, audit & phases
- [Architecture](docs/architecture.md) — levels, data contracts, thresholds, failure modes
- [Developer onboarding](docs/onboarding_guide.md) — setup, codebase map, conventions
- [Dataset preparation](docs/dataset_preparation.md) — generator outputs and real schemas
- [Training guide](docs/training_guide.md) — meta-learner training, detector roadmap
- [Deployment guide](docs/deployment_guide.md) — Docker, API reference, operations
- [Contributing](CONTRIBUTING.md) — branches, commits, review
- [Frontend](frontend/README.md) — UI structure, dev server, settings

---

## License

MIT — see [LICENSE](LICENSE).
