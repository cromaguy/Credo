# Credo Developer Onboarding Guide

Credo is a video-credibility forensics pipeline: it ingests a clip, extracts frames,
audio and a transcript, runs three forensic detectors plus a claim verifier, fuses
their scores, and writes an explainable Trust Score Card. This guide gets you from a
fresh clone to a working scan, then explains where things live and how to add to them.

Read [architecture.md](architecture.md) once end-to-end; it is the reference for
thresholds and data contracts.

---

## 1. Requirements

### Required

- **Python 3.12+**
- **FFmpeg** (and `ffprobe`) — needed for every scan. Install one of:
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - macOS: `brew install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`, or use the built-in portable installer
    (`python scripts/install_ffmpeg.py`, or Settings → Tools → Media Demuxing in the UI)
- **Node.js 20+ / npm** — only for the web UI

### Optional

- **Ollama** for local claim verification (`ollama serve`, then
  `ollama pull qwen2.5:3b`). Without it, select **Offline Heuristics**; the claim
  verifier then uses deterministic rules and says so in every reasoning trace.
- **OpenAI / Anthropic keys** for cloud claim verification.
- **Hugging Face token** (`HUGGINGFACE_API_KEY`, or `HF_TOKEN`) for gated model
  downloads and higher Hub rate limits; anonymous downloads still work.
- **NVIDIA GPU** — only used by `faster-whisper` and the optional vision classifier
  when `DEVICE=cuda`. Detection is NumPy/SciPy/Pillow code plus optional torch heads for the visual, mel and waveform models.

Disk: each audit keeps the raw video plus frames and a WAV. Plan for 100–500 MB per
long clip.

---

## 2. Setup

### Fast path

```bash
git clone <your-fork-url> Credo
cd Credo
./launch.sh        # macOS/Linux
launch.bat         # Windows
```

The launcher:

1. verifies Python and npm, and looks for FFmpeg (portable, `PATH`, or common
   install dirs),
2. creates `.venv` and installs `requirements.txt` + `pip install -e .`,
3. copies `.env.example` → `.env` on first run,
4. starts Ollama when it is installed but not answering, so the setup wizard and
   onboarding engine check see it as online,
5. runs `scripts/setup_wizard.py` on first launch (hardware profile, portable
   FFmpeg, SHA-256-verified neural weights, optional Hugging Face token, Whisper
   cache and an Ollama model when available),
6. runs `npm install` in `frontend/`,
7. starts the API on `127.0.0.1:8000` and Vite on `5173`.

Dependencies are only reinstalled when `.venv/.credo-deps-v4` is missing or
`requirements.txt` is newer. `./launch.sh --setup` re-runs the terminal wizard;
`python scripts/setup_wizard.py --check` prints diagnostics without installing
anything, and `--token` updates only the Hugging Face token.

### Manual path

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .

cp .env.example .env               # edit if needed

# terminal 1
uvicorn credo.api.app:app --host 127.0.0.1 --port 8000 --reload

# terminal 2
cd frontend && npm install && npm run dev
```

Conda alternative: `conda env create -f environment.yml && conda activate credo`.

### UI-only path

`cd frontend && npm run dev` starts Vite with a supervisor plugin
(`frontend/dev-supervisor.ts`). The onboarding screen's setup action can create the
virtualenv, install dependencies, and start the backend; the plugin also starts the
Ollama daemon on request. These routes exist only in dev — a production build is
served by the backend, which cannot restart itself.

---

## 3. Day-one verification

```bash
# 1. Full pytest suite (252 tests across 31 modules: schemas, detector math,
#    ingestion limits, API, pipeline)
pytest tests/ -v

# 2. Model and weight readiness
python scripts/bootstrap_models.py --check
python scripts/download_weights.py --check

# 3. End-to-end scan with console output
python scripts/demo_pipeline.py ./some_clip.mp4 --output-dir ./reports
#    or a URL
python scripts/demo_pipeline.py "https://youtu.be/VIDEO_ID"

# 4. CLI
credo --help
credo analyze "https://youtu.be/VIDEO_ID" --output-dir ./reports

# 5. API
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{"source_url":"./some_clip.mp4","llm_config":{"provider":"offline"}}'
```

You are operational when `reports/report_<video_id>.json` and `.md` exist and the
JSON contains `credibility_score`, `detector_breakdown`, and `evidence_trail`.

Useful UI entry points: <http://localhost:5173> (dashboard),
<http://127.0.0.1:8000/docs> (OpenAPI), `GET /api/v1/system/tools` (tool health),
and Settings → Developer → Runtime logs (runtime log buffer).

---

## 4. Codebase map

```
credo/
├── config.py          Pydantic settings + persisted data/settings/*.json
├── schemas.py         All Pydantic contracts between levels
├── orchestrator.py    CredoPipeline.analyze() — the only place levels are wired
├── cli.py             click CLI
├── errors.py          PipelineToolError
├── content_profile.py  Format/genre detection and calibration
├── knowledge.py        Wikipedia context lookup
├── ingestion/         Level 0: yt-dlp/local files → content lake
├── preprocessing/     Level 1: ffmpeg frames/audio, STFT, transcription
├── detectors/         Level 2: visual, audio, splice, claim + LLM clients
├── fusion/            Level 3: meta-learner, rule combiner, SHAP explainer
├── reporting/         TrustScoreCard assembly and JSON/Markdown rendering
├── api/               FastAPI routes and in-memory job manager
└── utils/             FFmpeg discovery, tool health, log buffer
```

Suggested workstreams for new contributors:

| Track | Modules | Typical work |
|---|---|---|
| Ingestion & preprocessing | `ingestion/`, `preprocessing/` | Downloader resilience, sampling strategy, ASR providers |
| Detectors | `detectors/` | Add measurements, improve heuristics, integrate trained models |
| Fusion & reporting | `fusion/`, `reporting/` | Scoring calibration, attribution, report content |
| Platform | `api/`, `frontend/`, CI | Endpoints, job lifecycle, UI, tooling |

### Where to make common changes

**Add a measurement to the visual detector**
1. Implement a pure function in `detectors/visual_detector.py` returning a float.
2. Add it in `analyze_frame_metrics`, give it a weight if it should affect the score.
3. Extend `FrameInspection` in `schemas.py` (the field appears in reports and the
   frontend types), then update `_frame_reasons` and
   `reporting/scorecard.py::_render_frame_section`.
4. Add a unit test in `tests/test_real_forensics.py`.

**Add an API endpoint**
1. Add the route in `credo/api/app.py`; keep responses JSON-serializable.
2. Add a request model next to the existing ones if it takes a body.
3. Test with `fastapi.testclient.TestClient` in `tests/test_api.py`.
4. Mirror anything the UI needs in `frontend/src/types/credo.ts`.

**Add a setting**
1. Field on `Settings` in `config.py` with a safe default.
2. If it is user-editable, add a `save_*_settings` function and a
   `data/settings/*.json` file, and call the `apply_persisted_*` loader at import.
3. Expose it via `/api/v1/settings/...` and document it in `.env.example`.

**Change scoring**
Change `fusion/rule_combiner.py` (deterministic) or retrain the booster. Never
change one without checking the other: `MetaLearner` compares them and falls back
on disagreement.

---

## 5. Conventions

### Python

- Python 3.12, type hints on new functions, Pydantic models for anything crossing a
  module boundary.
- Line length 100, Ruff rules `E`, `F`, `I` (`E501` ignored). CI runs
  `ruff check credo/ tests/ scripts/` and `mypy credo/ --ignore-missing-imports`.
- Prefer `Path` over string paths; prefer `logger` over `print` (except CLI/scripts).
- **Fail loudly.** A stage that cannot get real data must raise
  `PipelineToolError`; never synthesize frames, audio, or transcripts to keep the
  pipeline moving. See the module docstring in `preprocessing/media_splitter.py`
  for the reasoning.
- Optional heavy dependencies (`torch`, `transformers`, `faster_whisper`,
  `xgboost`, `shap`) are imported lazily and degraded explicitly, with the mode
  recorded in the result.

### TypeScript / React

- React 19 function components, hooks, no class components.
- Types for API payloads live in `frontend/src/types/credo.ts`; keep them in sync
  with `credo/schemas.py`.
- Styling uses Tailwind 4 with CSS variables (`--bg-app`, `--text-primary`, …).
  Do not hardcode colours that duplicate a token.
- Lint with `npm run lint` (oxlint) and typecheck/build with `npm run build`.

### Git

```bash
git checkout -b feat/visual-chroma-feature
# work
ruff check credo/ tests/ scripts/ && ruff format credo/ tests/
pytest tests/
git commit -m "feat(visual): add chroma smoothness signal"
```

Branch prefixes: `feat/`, `fix/`, `docs/`, `test/`, `chore/`. Commits follow
Conventional Commits with the subsystem in parentheses (`feat(audio): …`,
`fix(api): …`, `docs(architecture): …`).

---

## 6. Testing notes

- `tests/test_real_forensics.py` builds synthetic images/audio and checks the
  detector math (FFT checkerboards, ELA, spectrogram rejection paths).
- `tests/test_pipeline_e2e.py` generates a real clip with FFmpeg and runs the whole
  pipeline; FFmpeg must be installed.
- `tests/test_api.py` uses `TestClient` and monkeypatches the pipeline where needed;
  it also verifies settings persistence into `tmp_path`.
- `tests/test_llm_client.py` covers the offline rules, placeholder sanitisation,
  and the Ollama model-resolution/repeat-guard logic with mocked HTTP.
- Network-dependent behaviour (real downloads, real cloud LLM calls) is skipped or
  mocked. The CI step that runs `credo analyze` against a YouTube URL does hit the
  network.

Run a subset while iterating:

```bash
pytest tests/test_detectors.py -v
pytest tests/ -k "ollama"
```

---

## 7. Troubleshooting

**`ffmpeg` not found**
- Check `ffmpeg -version` and `ffprobe -version`.
- The app searches, in order: `FFMPEG_PATH`, `.tools/ffmpeg/bin`, `PATH`, then
  common install locations. Set the path in Settings → Tools → Media Demuxing, or run
  `python scripts/install_ffmpeg.py`.
- `GET /api/v1/system/tools` shows the resolved path, version, and last run.

**Ollama problems**
- `ollama serve` must be running. `OLLAMA_MODEL=auto` prefers an installed
  `credo-forensic` tag, then the largest model that fits the hardware (CPU stays
  at or below 14B); a missing saved tag is replaced by an installed one.
- A missing saved tag is auto-replaced by an installed model, and repeated-token
  aborts retry with a compact prompt and then a larger model. If all of that fails
  the scan stops with a message naming the remedy.
- On a machine without a GPU, keep `OLLAMA_TIMEOUT` generous (default 300 s).

**Transcription is slow or times out**
- CPU `turbo` runs at roughly 2× realtime over the first 120 s of audio, plus model
  load. Raise `ASR_TIMEOUT_SECONDS` (default 600) or choose a smaller model.
- First run also downloads the model.
- `ASR_ENABLED=false` skips recognition entirely: the report records
  `transcript_source: "disabled"` and the claim verifier falls back to the title.
  Nothing is synthesised.
- Non-English speech is translated to English after recognition. Indic languages
  use the on-device IndicTrans2 INT8 model; other languages use Google Translate.
  If the primary engine fails, the configured fallback (`google-translate` by
  default) runs; if that also fails the text stays in its source language and
  `transcript_source` ends with `+degraded_passthrough`.
- IndicTrans2 downloads its CTranslate2 weights on first use. Set
  `TRANSLATION_PROVIDER=google-translate` to skip the local model entirely.

**Visual detector says `heuristic`**
- `torch`/`transformers` not installed, or the HF model could not be downloaded,
  and the local FaceForensics++ RF (`configs/weights/visual/visual_detector_rf.pkl`)
  is absent. The report's `model_error` explains which. Heuristic scoring is fully
  supported.

**Tests fail on FFmpeg or network**
- Install FFmpeg; skip network-dependent cases when offline.

**Port already in use**
- `CREDO_PORT` changes the backend port for `launch.sh`; the Vite proxy in
  `frontend/vite.config.ts` assumes 8000.
- `launch.sh` reuses an already-running Vite server instead of starting a second.

**Changed settings and want the shipped defaults back**
- Use Settings → General → Restore defaults. This removes the dashboard-written
  override files (`media.json`, `ingestion.json`, `llm.json`, `tools.json`,
  `transcription.json`, `translation.json`, `model_tasks.json`) and restores the
  environment values in memory. `secrets.json`, appearance, voice and scan history
  are preserved, and FFmpeg discovery runs again.

**Launcher will not reinstall after you changed dependencies or switched branches**
- For Python: Delete `.venv/.credo-deps-v4` (or the whole `.venv`).
- For Frontend: Run `./launch.sh --repair-frontend` (or `launch.bat --repair-frontend`), or use `python scripts/repair_frontend.py --deep-repair`. The launcher also automatically detects branch drift, repairs missing binaries, and recovers from corrupted Vite caches on startup.

**Reports keep old content**
- `/api/v1/reports` responses are `no-store`, but the UI also appends `?_t=` cache
  busters. If you hit the API directly, disable client caching.
- Every run is archived under `reports/history/` with its own `run_id`, so a
  re-run never destroys the previous verdict. Read an older run with
  `GET /api/v1/reports/{video_id}?run_id=…`, or list them with
  `/api/v1/reports/{video_id}/versions`. The dashboard does not expose either
  endpoint yet.
