# Credo Deployment and Operations Guide

How to run Credo outside a developer laptop: container build, process model,
configuration, the HTTP API, and the operational limits you need to know before
putting it behind a proxy.

> **Read this first:** Credo implements authentication but does not enforce it on API routes, keeps jobs in process memory,
> and writes to a local directory. It is suitable for a trusted network or a
> single-user deployment. See [§7](#7-security-and-limits).

---

## 1. Runtime topology

A single FastAPI process serves the API, runs verification jobs on an internal
thread pool, and can also serve the built frontend.

```
Client (browser / API consumer)
   │  HTTP + SSE
   ▼
uvicorn → credo.api.app:app
   ├── JobManager (ThreadPoolExecutor, max_workers=3)
   │      └── CredoPipeline → yt-dlp / ffmpeg / faster-whisper / LLM
   ├── reports/            (JSON + Markdown scorecards)
   ├── data/content_lake/  (media + derived artifacts, served at /lake)
   ├── data/settings/      (persisted UI settings + tool health)
   └── frontend/dist/      (optional static mount at /, if built)
```

There is no running Celery worker and no Redis job queue: the Celery application and task exist in `credo/tasks/`, but nothing dispatches them. The
`docker-compose.yml` still provisions Redis, but nothing in `credo/` connects to
it; it is left for the planned worker architecture.

### Process model implications

- **Job state is in memory.** A restart loses queued/running jobs and their SSE
  subscribers. Reports already written to disk survive.
- **Do not run multiple uvicorn workers** (`--workers N`) unless you accept that a
  job created on one worker is invisible to the others. Use one process and scale
  vertically, or put the work behind an external queue (not implemented).
- Each job runs in a thread; CPU-heavy stages (ASR, large frame counts) contend for
  the same cores. `NUM_WORKERS` in `.env` is currently unused.

---

## 2. Container build

`Dockerfile` builds a Python 3.12 image with FFmpeg, installs
`requirements.txt` + `requirements-dev.txt`, and starts uvicorn on port 8000.

```bash
docker build -t credo-app:latest -f Dockerfile .
docker run --rm -p 8000:8000 \
  -v "$PWD/reports:/app/reports" \
  -v credo_data:/data \
  -e CONTENT_LAKE_DIR=/data/content_lake \
  credo-app:latest
```

Notes:

- The image does **not** build the frontend. Either run `npm run build` and copy
  `frontend/dist` into the image/app tree (the backend mounts it at `/` only when
  it exists), or serve the UI separately.
- `faster-whisper` models download on first use into the container's cache. Mount
  a volume there if you do not want to re-download on every recreation.
- The `deeplearning` extra (`torchvision`, `whisperx`, `librosa`, …) is not
  installed by the Dockerfile. `torch` and `transformers` come from
  `requirements.txt`, so the optional visual classifier works if the model can be
  downloaded.

### Docker Compose

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f api
```

`docker-compose.yml` sets:

| Variable | Value |
|---|---|
| `CREDO_ENV` | `development` |
| `LLM_PROVIDER` | `ollama` |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` |
| `CONTENT_LAKE_DIR` | `/data/content_lake` |
| `REDIS_URL` | `redis://redis:6379/0` (unused by the app) |

API: <http://localhost:8000> · OpenAPI docs: <http://localhost:8000/docs>

---

## 3. Configuration

Settings resolve in this order: defaults in `credo/config.py` → `.env` →
`data/settings/*.json` written by the UI. See `.env.example` for the annotated
list.

### Environment variables that matter operationally

| Variable | Default | Notes |
|---|---|---|
| `CREDO_DATA_DIR` | `./data` | Parent of `settings/` and the default lake |
| `CONTENT_LAKE_DIR` | `./data/content_lake` | Media is also mounted read-only at `/lake` |
| `REPORTS_DIR` | `./reports` | Must be writable |
| `DATA_RETENTION_HOURS` | `72` | Lake media older than this is pruned hourly; `metadata.json`, `transcript.json` and reports are kept. `0` disables pruning |
| `CORS_ALLOW_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated browser origins; `*` reopens the API to any origin |
| `RATE_LIMIT_REQUESTS` | `240` | Requests per client IP per window on `/api/v1/*`; `0` disables |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate-limit window length |
| `YOUTUBE_API_KEY` | unset | Optional Data API v3 provenance for YouTube ingestion; failures are recorded, never fatal |
| `FACT_CHECK_API_KEY` | unset | Optional Google Fact Check Tools lookup for claim verification; failures are traced, never fatal |
| `WIKIPEDIA_LOOKUP_ENABLED` | `true` | Attributed Wikipedia lookup for the video title/channel; best-effort, never fatal |
| `WIKIPEDIA_TIMEOUT_SECONDS` | `4` | Per-request timeout for the Wikipedia lookup |
| `WEIGHTS_DIR` | `./configs/weights` | Meta-learner is looked up at `fusion/meta_learner.json`; all registered heads are verified here |
| `CREDO_WEIGHTS_MIRROR` | `https://github.com/credo-ai/credo-weights/releases/download/v0.3.1` | Base URL for the five SHA-256-pinned neural weight files used by the setup wizard and `POST /api/v1/system/weights/download`; read from the process environment at import, not from `.env` |
| `FFMPEG_PATH` | auto | File or directory; also settable from the UI |
| `LLM_PROVIDER` | `ollama` | `ollama`, `offline`, `openai`, `anthropic`, `custom_openai` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Use `host.docker.internal` from a container |
| `OLLAMA_MODEL` | `auto` | Prefers an installed `credo-forensic` tag, then the largest model the hardware can run (GPU unrestricted, CPU at most 14B); a missing saved tag is replaced |
| `OLLAMA_TIMEOUT` | `300` | Seconds per generation; too low silently favours fallback |
| `ASR_ENABLED` | `true` | `false` skips speech recognition; the report records `transcript_source="disabled"` and the claim verifier uses the title |
| `ASR_MODEL` | `auto` | `auto` resolves from the hardware profile and clip length; `tiny`…`large-v3-turbo` are accepted, and large models are downgraded to `turbo` on CPU |
| `ASR_TIMEOUT_SECONDS` | `600` | CPU transcription is slow; keep this generous |
| `ASR_AUTO_FALLBACK` | `true` | Fall back to `ASR_FALLBACK_PROVIDER` (`subtitles`, `openai` or `none`); no transcript is synthesised |
| `ASR_DURATION_MODE` | `capped` | `capped` (first window), `smart_sample` (start/middle/end), `full` |
| `ASR_MAX_DURATION_SECONDS` | `120` | Window cap for `capped` mode (the extractor enforces at least 60 s); `smart_sample` uses fixed 60 s windows and `full` uses the whole track |
| `FRAME_SAMPLE_COUNT` | `30` | Clamped to 6–120 |
| `TRANSLATION_ENABLED` | `true` | Translate non-English speech to `TRANSLATION_TARGET_LANGUAGE` (default `en`) |
| `TRANSLATION_PROVIDER` | `indictrans2` | `indictrans2` (on-device IndicTrans2 INT8 for Indic languages), `google-translate`, `local-model` (alias for IndicTrans2), `whisper` (passthrough) or `none` |
| `TRANSLATION_SOURCE_LANGUAGE` | `auto` | Source language, or `auto` for detection |
| `TRANSLATION_TARGET_LANGUAGE` | `en` | Target language for the claim verifier |
| `TRANSLATION_FALLBACK_PROVIDER` | `google-translate` | Engine used when the primary fails (`google-translate`, `whisper`, `none`) |
| `TRANSLATION_AUTO_FALLBACK` | `true` | When off, a failed primary leaves the text in its source language and the run is tagged `degraded_passthrough` |
| `TRANSLATION_INDIC_EN_MODEL` | `AI-pro11/indictrans2-indic-en-ct2-int8` | Hugging Face CTranslate2 model for Indic-to-English translation |
| `TRANSLATION_EN_INDIC_MODEL` | `AI-pro11/indictrans2-en-indic-ct2-int8` | Hugging Face CTranslate2 model for English-to-Indic translation |
| `GOOGLE_TRANSLATE_API_KEY` | unset | Optional Cloud Translation key; without it the zero-config endpoint is used |
| `HUGGINGFACE_API_KEY` | unset | Optional Hugging Face token for gated downloads and hub browsing; also read as `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or `HUGGINGFACE_TOKEN`, with the Hugging Face CLI cache as a final fallback |
| `MAX_VIDEO_DURATION_SECONDS` | `2400` | Remote URLs only; `0` disables |
| `MAX_DOWNLOAD_SIZE_MB` | `1000` | Remote URLs only; `0` disables |
| `HF_VISUAL_ENABLED` | `true` | Ignored if torch/transformers are absent |
| `DEVICE` | `cpu` | `cuda`, `cuda:0`, `mps`, `cpu` |

### Provider credentials and GitHub secrets

Provider keys can be saved from **Settings → AI Engine → API Keys** instead of
editing `.env`. They are written to `data/settings/secrets.json` (mode `0600`), are
never returned by the API (status reports only configured/source and the last four
characters), and a saved key overrides `.env`; forgetting it restores the `.env`
value. The endpoints are `GET /api/v1/settings/secrets`,
`PUT /api/v1/settings/secrets/{name}`, and `DELETE /api/v1/settings/secrets/{name}`.

GitHub Actions secrets are a separate store and are not read by the runtime. The
current workflows (`ci.yml`, `data_pipeline.yml`, `docker_build.yml`) require none:
tests mock remote APIs and the pipeline checks run local scripts. If a future job
needs live credentials, keep them out of the repository and set them as repository
or environment secrets:

```bash
gh secret set YOUTUBE_API_KEY --body "…"
gh secret set FACT_CHECK_API_KEY --body "…"
gh secret set OPENAI_API_KEY --body "…"
gh secret set ANTHROPIC_API_KEY --body "…"
```

Or use **GitHub → Settings → Secrets and variables → Actions → New repository
secret**. Workflows read them as `${{ secrets.YOUTUBE_API_KEY }}`. Never commit a
populated `.env`, and rotate anything that was pasted into a chat or a commit.

Reserved/unused: `NUM_WORKERS` is unused (the API runs an in-process thread pool).
`YOUTUBE_API_KEY` and `FACT_CHECK_API_KEY` are optional: the first enriches YouTube
ingestion with Data API v3 provenance, the second adds ClaimReview evidence to claim
verification. Their failures are logged and recorded, never fatal.
`MAX_VIDEO_DURATION_SECONDS` and `MAX_DOWNLOAD_SIZE_MB` are enforced for remote
URLs only (0 disables each); local files and uploads bypass them.

### Persisted state

```
data/settings/
├── media.json          # frame_sample_count
├── transcription.json  # ASR provider/model/language/task/fallback/duration mode
├── translation.json    # translation provider/languages/fallback
├── ingestion.json      # remote duration and download-size caps
├── llm.json            # provider, model, base_url  (never API keys)
├── model_tasks.json    # per-task primary/fallback routing
├── secrets.json        # dashboard-saved provider keys (mode 0600)
├── tools.json          # ffmpeg_path
└── tool_health.json    # last runs per tool
```

Provider keys saved from Settings → AI Engine → API Keys go to `secrets.json`
and override `.env`; a key supplied only in a job's `llm_config` stays with that
job and is not persisted.

`POST /api/v1/settings/reset` (Settings → General → Restore defaults) removes the
seven non-secret override files above and restores the environment/.env values in
memory, then re-runs FFmpeg discovery. It does not remove `secrets.json`,
`tool_health.json`, appearance/voice preferences, reports or scan history.

### Resource sizing

| Workload | Practical guidance |
|---|---|
| Frame extraction | 6–120 PNGs per video via FFmpeg; raise `FRAME_SAMPLE_COUNT` for long clips |
| Audio | Default `capped` mode extracts the first 120 s (minimum 60 s) and transcribes that window; `full` extracts and transcribes the whole track |
| ASR (CPU, `turbo` int8) | Roughly 2× realtime; the default 600 s timeout covers the 120 s cap plus model load |
| ASR (GPU) | Set `DEVICE=cuda`; dramatically faster than CPU |
| Visual classifier | ~330 MB download on first scan; CPU inference on 30 frames is the usual bottleneck |
| Disk | Each audit keeps raw video plus frames/WAV; clean with the delete endpoints |

---

## 4. Reverse proxy notes

- SSE endpoint `/api/v1/jobs/{id}/stream` sets `X-Accel-Buffering: no`. Disable
  proxy buffering (nginx: `proxy_buffering off;`) and allow long-lived connections.
- Raise the read timeout above the expected scan time (ASR alone can take minutes).
- If you terminate TLS at the proxy, keep `/health`, `/api`, `/lake`, and `/` on the
  same origin so the UI's relative fetches keep working.
- `/lake` exposes every ingested artifact. If that is not acceptable, omit the
  mount or restrict the route at the proxy.

---

## 5. HTTP API reference

Base URL: `http://<host>:8000`. All bodies are JSON unless noted.

### Health

```http
GET /health
```
```json
{"status": "ok", "service": "credo-api", "version": "0.4.6 Alpha"}
```

### Synchronous analysis

```http
POST /api/v1/analyze
{"source_url": "https://www.youtube.com/shorts/VIDEO_ID"}
```

Returns `200` with a complete `TrustScoreCard`. This request blocks for the whole
pipeline (minutes on CPU) and returns `500` on any pipeline failure with
`{"detail": "Verification failed: …"}`. Prefer the job API for UI use.

### Asynchronous jobs

```http
POST /api/v1/jobs
{"source_url": "./clip.mp4", "llm_config": {"provider": "offline"}}
```
```json
{"job_id": "job_4f92d8e1a0b2", "status": "queued", "message": "Verification job initiated."}
```

`llm_config` is optional; accepted keys are `provider`, `model`, `base_url`,
`api_key`. Missing fields fall back to the persisted/default engine.

```http
GET /api/v1/jobs/{job_id}
```
```json
{
  "job_id": "job_4f92d8e1a0b2",
  "source_url": "https://www.youtube.com/shorts/VIDEO_ID",
  "status": "completed",
  "created_at": "2026-11-04T09:12:00+00:00",
  "updated_at": "2026-11-04T09:14:31+00:00",
  "progress": {"level": 3, "stage": "completed", "message": "Forensic verification successfully completed.", "percent": 100},
  "scorecard": { "video_id": "vid_0123456789ab", "…": "TrustScoreCard" },
  "error": null
}
```

Status values: `queued`, `running`, `completed`, `failed`, `cancelled`.

```http
GET /api/v1/jobs/{job_id}/stream
```

Server-Sent Events. The first frame is `event: status` with the current state;
then `progress`, and exactly one terminal `complete`, `error`, or `cancel`.
A `: ping` comment is sent every 8 s to keep the connection alive.

```http
GET /api/v1/jobs
DELETE /api/v1/jobs/{job_id}?reason=user
```

`DELETE` returns `{"status": "cancelled", "job_id": …}` or `404` when the job is
already finished. `reason=superseded` is used by the UI when a new scan replaces a
running one.

### Upload

```http
POST /api/v1/upload?auto_verify=true
Content-Type: multipart/form-data
file=@clip.mp4
```
```json
{"status": "uploaded", "file_name": "04c9965d_clip.mp4", "local_path": "…/data/content_lake/uploads/04c9965d_clip.mp4", "job_id": "job_…"}
```

With `auto_verify=false` the response has `job_id: null`.

### Reports

| Request | Response |
|---|---|
| `GET /api/v1/reports` | `{"reports": [{video_id, title, source_url, platform, credibility_score, verdict, confidence_level, generated_at}]}`, newest first |
| `GET /api/v1/reports/{video_id}?run_id=` | Full report JSON for the newest run, or one archived run; hydrated with `content` and `transcript` when missing |
| `GET /api/v1/reports/{video_id}/versions` | `{video_id, versions: [{run_id, generated_at, credibility_score, verdict, confidence_level, manipulation_class}], count}`, newest first |
| `GET /api/v1/reports/{video_id}/markdown?run_id=` | `text/plain` Markdown, newest or one archived run |
| `GET /api/v1/reports/{video_id}/frames` | `{"video_id", "frames": ["frame_0001.png", …], "count"}` |
| `GET /api/v1/reports/{video_id}/mask?frame=` | PNG error-level-analysis mask for a frame, generated on demand |
| `GET /api/v1/reports/{video_id}/masks/{frame}` | Same mask via a path parameter (used by the dashboard) |
| `POST /api/v1/reports/{video_id}/rerun` | `202` with a new `job_id`, reusing cached media |
| `DELETE /api/v1/reports/{video_id}` | Deletes JSON, Markdown, and the lake folder |
| `DELETE /api/v1/reports` or `/api/v1/cache` | Clears all reports, `vid_*` folders, `uploads`, and in-memory jobs |

Report files are named `report_<video_id>.json` / `.md` in `REPORTS_DIR` and always hold the newest run. Every run is also archived as `reports/history/report_<video_id>__<run_id>.json|.md`; deleting an audit or clearing the cache removes those archives too. An unsafe `run_id` returns `400`, an unknown one `404`.

### Settings

| Request | Purpose |
|---|---|
| `GET/POST /api/v1/settings/media` | `{"frame_sample_count": 6–120}` |
| `GET /api/v1/settings/transcription` | Current ASR config plus available models/providers/tasks/languages |
| `POST`/`PUT /api/v1/settings/transcription` | Persist ASR config (`enabled`, `provider`, `model`, `language`, `task`, `auto_fallback`, `fallback_provider`, `duration_mode`, `max_duration_seconds`) |
| `GET/POST/PUT /api/v1/settings/translation` | Translation enabled/provider/languages/fallback |
| `GET/POST /api/v1/settings/models/tasks` | Per-task primary/fallback routing, catalogs and recommendations |
| `POST /api/v1/settings/models/tasks/swap` | Swap primary and fallback for one task |
| `GET/POST/PUT /api/v1/settings/ingestion` | Remote download caps (`max_video_duration_seconds`, `max_download_size_mb`; `0` = unlimited) |
| `GET /api/v1/settings/secrets` | Credential status per provider — configured/source/preview, never the value |
| `PUT/DELETE /api/v1/settings/secrets/{name}` | Save or forget `openai_api_key`, `anthropic_api_key`, `youtube_api_key`, `fact_check_api_key` |
| `GET/POST /api/v1/settings/llm` | Engine defaults (`provider`, `model`, `base_url`), active provider and which cloud keys exist |
| `POST /api/v1/settings/llm/test` | Connectivity + latency probe; `offline` returns immediately |
| `POST /api/v1/settings/reset` | Removes dashboard-written non-secret overrides, restores environment defaults and re-runs FFmpeg discovery; returns `{ok, message, removed}` |
| `POST /api/v1/settings/provider/models` | Lists models from Anthropic/OpenAI with the supplied key |
| `POST/DELETE /api/v1/settings/tools/ffmpeg` | Validate/persist a custom FFmpeg path, or revert to auto-discovery |
| `POST /api/v1/system/tools/ffmpeg/install` | Runs `scripts/install_ffmpeg.py` (180 s timeout) |

### System and Ollama

| Request | Purpose |
|---|---|
| `GET /api/v1/system/status` | Report count, lake size (15 s cache), FFmpeg availability, active jobs, retention sweep state |
| `GET /api/v1/system/hardware` | CPU/GPU/memory profile and Whisper/LLM recommendations |
| `GET /api/v1/settings/hf/catalog` | Curated local models by task |
| `GET /api/v1/settings/hf/browse?q&category&sort&limit` | Live Hugging Face Hub search |
| `GET /api/v1/settings/hf/models` | Downloaded models, tracked pulls and runtime readiness |
| `GET /api/v1/settings/hf/verify?token=` | Validates a Hugging Face token (or the configured one) against `/api/whoami-v2` |
| `POST /api/v1/settings/hf/pull`, `POST .../pulls/cancel` | Start or cancel a background Hugging Face download |
| `DELETE /api/v1/settings/hf/models` | Delete a cached repository |
| `GET /api/v1/system/updates`, `/check`, `/tasks`, `POST /apply` | Dependency audit, forced refresh, progress and user-approved installs |
| `POST /api/v1/auth/token`, `GET /api/v1/database/jobs`, `GET /api/v1/database/audits` | Present but unused by the UI; auth is not enforced (see §7) |
| `GET /api/v1/system/weights` | Existence, size and SHA-256 status for the five registered neural heads |
| `POST /api/v1/system/weights/download` | Downloads missing or corrupted heads from `CREDO_WEIGHTS_MIRROR`, verifying each checksum |
| `GET /api/v1/system/tools` | FFmpeg/ffprobe, yt-dlp, faster-whisper, CV stack, vision model, plus last run per tool |
| `GET /api/v1/system/logs?level&q&since_id&limit` | Ring-buffer log records |
| `DELETE /api/v1/system/logs` | Clear the buffer |
| `GET /api/v1/settings/ollama/status?base_url` | Daemon running, version, installed models |
| `GET /api/v1/settings/ollama/models?base_url` | Installed models |
| `DELETE /api/v1/settings/ollama/models/{model}` | Delete a model |
| `GET /api/v1/settings/ollama/catalog?q` | Names scraped from ollama.com/library, cached 30 min |
| `POST /api/v1/settings/ollama/pull` | Start a background model download |
| `GET /api/v1/settings/ollama/pulls` | Progress of all downloads started by this process |
| `POST /api/v1/settings/ollama/pulls/{model}/cancel` | Request cancellation |
| `POST /api/v1/system/ollama/start` | Spawn `ollama serve` (needs the binary) |
| `POST /api/v1/system/ollama/restart` | Kill and respawn the daemon |

---

## 6. Upgrades and data migration

- Report and content-lake formats are plain JSON/directories; no migration tool
  exists. A schema change can make old reports fail `/api/v1/reports/{id}`
  hydration — regenerate with the rerun endpoint if needed. Reports written
  before run history existed still load; `/versions` falls back to the canonical
  file and lists `run_id: "latest"`. Hydration only attaches a transcript that
  was actually captured; it never synthesises one.
- Persisted settings are validated on load (`ASR_MODELS`, `LLM_PROVIDERS`, …).
  Unknown values in `data/settings/*.json` are ignored rather than raising.
- `.venv/.credo-deps-v4` is the launcher's dependency marker; delete it to force a
  reinstall after manual dependency changes.
- The meta-learner is loaded from disk at request time. Replacing
  `configs/weights/fusion/meta_learner.json` takes effect on the next process start
  (the booster is loaded in `MetaLearner.__init__` at API startup).

---

## 7. Security and limits

Current state, stated plainly:

1. **Authentication is not enforced.** The JWT/API-key helpers and a token endpoint exist, but no route depends on them. Every endpoint, including settings mutation, report
   deletion, and FFmpeg installation, is open.
2. **CORS is restricted to `CORS_ALLOW_ORIGINS`** (default: the Vite dev server on
   `localhost:5173`/`127.0.0.1:5173`). Set `*` only for trusted local development;
   a browser origin outside the list cannot read responses.
3. **Requests are rate limited in-process.** `/api/v1/*` allows
   `RATE_LIMIT_REQUESTS` (240) per client IP per `RATE_LIMIT_WINDOW_SECONDS` (60),
   returning `429` with `Retry-After`. The bucket is keyed on the socket peer, so
   behind a reverse proxy every client shares one bucket; an open job stream counts
   as one request, and `0` disables the limit.
4. **Media is publicly served** under `/lake`.
5. **Subprocesses are not sandboxed.** `yt-dlp`, `ffmpeg`, and the FFmpeg installer
   run as the API user with timeouts but no privilege separation.
6. **Retention is in-process and best-effort.** A daemon thread prunes lake media
   older than `DATA_RETENTION_HOURS` (72) once an hour, keeping `metadata.json`,
   `transcript.json` and `reports/`. A folder's newest media file decides its age,
   so running scans are safe. Because the sweep lives in the API process, a crashed
   or stopped API prunes nothing; `0` disables it, and `uploads/` is never swept.
7. **Download caps apply only to URL ingestion.** `MAX_VIDEO_DURATION_SECONDS`
   (2400) and `MAX_DOWNLOAD_SIZE_MB` (1000) are enforced by `IngestionBroker`
   before and after each `yt-dlp` download; `0` disables either, and both are
   editable under Settings → Tools → Stream Ingestion. Local files and
   `/api/v1/upload` are not limited. Processing caps are separate: speech coverage
   follows the ASR mode (capped window of 120 s by default, sampled
   start/middle/end windows, or the whole track), frames are clamped to 6–120,
   and remote video is downloaded at up to 1080p (preferring at least 720p).
8. **LLM prompts send media context off-box** when a cloud provider is selected.

Recommended before exposure: put the service behind an authenticating reverse
proxy, restrict `/lake` and `/api/v1/system/*`, pin `CORS_ALLOW_ORIGINS` to your
UI origin, and run the
container as a non-root user with a read-only root filesystem plus writable
`/data` and `/app/reports`.

---

## 8. Troubleshooting

| Symptom | Check |
|---|---|
| `ffmpeg failed during level_1_preprocessing` | `GET /api/v1/system/tools` → `ffmpeg.available`; set a path via `/settings/tools/ffmpeg` |
| `yt-dlp failed` | URL reachability, private/age-gated content, `yt-dlp` version (run `pip install -U yt-dlp`) |
| Job stuck at "Running speech transcription" | CPU ASR is slow; check the log buffer for `whisper` entries, raise `ASR_TIMEOUT_SECONDS`, use a smaller model or GPU |
| `LLM provider failed` | `/api/v1/settings/llm/test`; for Ollama confirm `ollama serve` and that a model is installed |
| Always falls back to rule combiner | Inspect the log for "saturated or contradicts"; if the booster was trained on the synthetic bootstrap data, the rules will often override it |
| Visual detector says `mode: heuristic` | `torch`/`transformers` missing or model download failed; see `model_error` in the report |
| SSE stream drops | Proxy buffering/timeout; the UI falls back to polling every 2.5 s |
| Reports missing after restart | Reports are on disk; only in-memory jobs are lost |
