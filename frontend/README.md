# Credo Web UI

The dashboard for the Credo forensics backend. It submits a video URL or file,
streams pipeline progress, and renders the resulting Trust Score Card: verdict,
credibility score, per-modality cards, SHAP attributions, evidence trail, transcript,
and (in developer mode) per-frame and audio measurements.

Stack: React 19, TypeScript, Vite 8, Tailwind 4 (via `@tailwindcss/vite`),
`lucide-react` icons, `clsx` + `tailwind-merge`. Linting uses Oxlint.

---

## Running

The backend must be reachable on port 8000. Either use the repository launcher
(`../launch.sh` / `../launch.bat`), or start the two halves yourself:

```bash
# repository root
uvicorn credo.api.app:app --host 127.0.0.1 --port 8000

# this directory
npm install
npm run dev
```

Vite serves <http://localhost:5173> and proxies `/api`, `/health`, and `/lake` to
`http://localhost:8000` (`vite.config.ts`). The dev server opens a browser
automatically.

### Scripts

| Script | What it does |
|---|---|
| `npm run dev` | Vite dev server with HMR and the Credo supervisor plugin |
| `npm run build` | `tsc -b && vite build` → `dist/` (type-checks first) |
| `npm run lint` | Oxlint |
| `npm run preview` | Serve the production build locally |

The backend mounts `frontend/dist` at `/` when it exists, so a production build can
be served by the API on port 8000 with no separate web server.

### Environment overrides

The supervisor plugin reads:

| Variable | Default | Purpose |
|---|---|---|
| `CREDO_PYTHON` | `.venv` interpreter, else `python`/`python3` | Interpreter used to start the backend |
| `CREDO_API_PORT` | `8000` | Backend port to probe/spawn |
| `CREDO_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL to probe/spawn |
| `OLLAMA_BIN` | auto-detected install path | Ollama executable |

---

## Dev-server supervisor

`dev-supervisor.ts` is a Vite plugin (`apply: 'serve'`) that lets the browser start
and restart the processes a web page normally cannot. It only exists in dev; the
production build is served by the backend, which cannot restart itself.

| Route | Action |
|---|---|
| `GET /__credo/system/status` | Backend/Ollama reachability and recent log lines |
| `POST /__credo/system/setup` | Create `.venv`, install Python and npm dependencies, start the backend |
| `POST /__credo/system/backend/start` | Start uvicorn if it is not answering `/health` |
| `POST /__credo/system/backend/restart` | Stop and respawn the backend |
| `POST /__credo/system/ollama/start` | Spawn `ollama serve` |
| `POST /__credo/system/ollama/restart` | Restart the daemon |
| `POST /__credo/system/tools/ffmpeg/install` | Run `scripts/install_ffmpeg.py` |
| `POST /__credo/system/weights/download` | Run the verified neural-weight provisioning script |

Long operations return `409` if another backend/Ollama operation is already in
flight. The plugin keeps the last 60 lines of process output in memory; status
responses include the most recent 25.

---

## Structure

```
src/
├── main.tsx                   React root
├── App.tsx                    View state, job/SSE lifecycle, polling fallback, hotkeys
├── index.css                  Tailwind entry + theme tokens
├── types/credo.ts             API types — mirror of credo/schemas.py
├── hooks/
│   ├── useLLMSettings.ts      Persisted engine config (localStorage)
│   ├── usePreferences.ts      Theme mode, hotkeys, developer mode
│   └── useTheme.ts            Theme + accent
├── utils/
│   ├── ollama.ts              Model/status helpers (auto-model, installed checks)
│   ├── system.ts              Tool/telemetry types and helpers
│   ├── consoleBuffer.ts       Captures browser warnings/errors for the log viewer
│   └── platform.ts            Platform labels/icons
└── components/
    ├── layout/                DockNav, TopBar, Subheader
    ├── input/                 OmniInput (URL paste / file drop)
    ├── pipeline/              PipelineTracker, ScanDock, UpdateNotificationDock
    ├── scorecard/             ScorecardHero, ContentTranscript, ShapWaterfall,
    │                          EvidenceTrail, ReportReveal
    ├── bento/                 AuditTimelineCard, VisualRealismCard,
    │                          AudioVoiceCard, CapsuleEqualizerCard
    ├── inspectors/            ForensicInspectors (frame table, raw signals)
    ├── common/                CredoLogo, DropdownSelect, Logos, PlatformBadge
    ├── views/                 MonitoringView (system health), InsightsView (methodology)
    ├── settings/              SettingsModal, SettingsUIComponents, OllamaModelManager,
    │                          HuggingFaceModelManager, TaskModelMatrix, ApiKeysPanel,
    │                          RuntimeLogsPanel, UpdatesManager, CredoVoicePanel
    ├── onboarding/            OnboardingWizard (welcome, engine check, Ollama/Hugging Face
    │                          local models, API keys, completion)
    ├── history/               AuditDrawer (report list, search, rerun, delete)
    └── system/                CatastrophicOutageView, EngineRecoveryPanel,
                               CredoVoice audio cues (`CredoVoice/*.mp3`)
```

### Navigation

Three tabs: **Verification**, **System Monitoring**, **Insights & Help**. The left
dock adds History, AI Engine and Settings.

Settings opens full-screen and is a tree: **General** (Guided setup, Processes,
Restore defaults), **Appearance** (Theme & color, Density), **AI Engine** (Task
Routing, Local LLMs → Ollama / Hugging Face Local, API Keys, Cloud LLMs →
OpenAI/Anthropic), **Tools**
(Transcription, Translation, Media Demuxing, Stream Ingestion, Visual Forensics,
Runtime health), **Data** (History & cache, Server addresses), **Productivity**
(Automation, Keyboard shortcuts), **Updates**, **About**, and **Developer**
(Developer mode, Runtime logs). Deep links still use the `SettingsTab` values
`general`, `appearance`, `developer`, `productivity`, `engine`, `data`, `tools`,
`logs`.

### Scan lifecycle

1. `POST /api/v1/jobs` (URL/paste) or `POST /api/v1/upload?auto_verify=true` (file)
   returns a `job_id`.
2. `App.tsx` opens `EventSource` on `/api/v1/jobs/{id}/stream` and listens for
   `status`, `progress`, `complete`, `error`, and `cancel`.
3. If the stream breaks it falls back to polling `GET /api/v1/jobs/{id}` every
   2.5 s.
4. Starting a new scan cancels the previous one with `reason=superseded`.
5. The active job id, URL, and start time are kept in `sessionStorage` so a reload
   resumes the scan view.
6. CredoVoice (`src/utils/credoVoice.ts`, toggleable in Settings) plays short
   status cues for scan start, completion, failure, updates and recovery.
7. Report runs are versioned on the backend (`/api/v1/reports/{id}/versions` and
   `?run_id=`). The dashboard still reads only the newest run.

### Keyboard shortcuts

Enabled unless disabled in Settings → Productivity:

| Key | Action |
|---|---|
| `Ctrl/Cmd + K` | Open history search (focus the URL input when there is no history) |
| `D` | Toggle developer mode |
| `H` | Toggle the history drawer |
| `R` | Reset the current scan |
| `Esc` | Close settings/history, or blur the focused input |

---

## Theming

Colours, radii, and motion come from CSS custom properties declared in
`src/index.css` (`--bg-app`, `--bg-surface`, `--text-primary`, `--text-muted`,
`--accent-lime`, `--accent-orange`, `--accent-danger`, `--border-subtle`, …).
Accent choices are applied by `useTheme`. When adding UI, prefer existing tokens and
the animation classes (`animate-view-in`, `animate-fade-up`, `animate-card-in`,
`animate-state-in`, `stagger-*`) rather than new one-off styles.
`animate-state-in` is the fade-and-rise used when a panel swaps between a loader
and its content. Selection and caret colours come from `--accent-lime-bg` and
`--accent-lime` in `index.css`; do not hardcode `selection:` classes or a caret
colour on the body.

Select-like controls use `src/components/common/DropdownSelect.tsx` (theme-aware
menu, optional label/icon/group/download badge). Do not add native `<select>`
elements.

---

## Changing API-facing types

`src/types/credo.ts` is the single source of truth for payload shapes on the
client. It must stay in sync with `credo/schemas.py`:

- `TrustScoreCard`, `DetectorBreakdown`, `FrameInspection`, `EvidenceItem`,
  `TranscriptPayload`, `ReportSummary`, `JobProgress`
- Tool telemetry: `SystemToolsTelemetry`, `FFmpegToolTelemetry`,
  `WhisperToolTelemetry`, `CVForensicsToolTelemetry`, `VisionModelTelemetry`
- Settings: `LLMConfig`, `TranscriptionConfig`, `OllamaStatus`, `OllamaPull`,
  `RuntimeLogEntry`

When you add a field to a response model, add it here (usually optional) and handle
its absence — older reports on disk will not have it.
