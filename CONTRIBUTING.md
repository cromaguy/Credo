# Contributing to Credo

Contributions are welcome across forensics, media processing, the API, the web UI,
and documentation.

Credo exists to produce **honest** media forensics. Two rules shape most review
decisions:

1. A report must describe only media the pipeline actually analysed.
2. A heuristic must never be presented as a model verdict.

Keep both in mind when changing detector, preprocessing, or reporting code.

---

## 1. Getting set up

See [docs/onboarding_guide.md](docs/onboarding_guide.md) for the full setup. The
short version:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
cp .env.example .env

cd frontend && npm install && cd ..
```

You need FFmpeg for any test that touches media, and Node 20+ for UI work.

---

## 2. Branching and commits

Branch names:

- `feat/<area>-<name>` — e.g. `feat/visual-chroma-signal`, `feat/api-batch-upload`
- `fix/<issue>` — e.g. `fix/asr-timeout-cancel`
- `docs/<topic>` — e.g. `docs/architecture-thresholds`
- `test/<topic>`, `chore/<topic>`

Commits follow Conventional Commits, with the subsystem as the scope:

```
feat(audio): add spectral flux variance guard
fix(ingestion): reuse cached media when the video id is pinned
docs(deployment): correct the SSE proxy requirements
test(fusion): cover saturated meta-learner fallback
refactor(api): split settings routes from job routes
```

Useful scopes: `ingestion`, `preprocessing`, `transcriber`, `visual`, `audio`,
`splice`, `claim`, `llm`, `fusion`, `reporting`, `api`, `ui`, `docs`, `ci`.

Avoid committing `.env`, `data/`, `reports/`, model weights you did not intend to
add, or downloaded media.

---

## 3. Code standards

### Python

- Python 3.12+, type hints on new functions and methods.
- Pydantic models for data crossing module boundaries; extend
  `credo/schemas.py` rather than passing raw dicts.
- Docstrings explain *why* a threshold or fallback exists, not just what the code
  does — the codebase relies on this for maintainability.
- Lazy-import optional heavy dependencies (`torch`, `transformers`,
  `faster_whisper`, `xgboost`, `shap`) and degrade with an explicit `mode` or
  logged reason.
- Never introduce synthetic frames, audio, or transcripts as a fallback. Raise
  `PipelineToolError` with an actionable message instead.

### Frontend

- React 19 function components and hooks; no class components.
- `frontend/src/types/credo.ts` must mirror `credo/schemas.py`. When you add a
  response field, update both.
- Use the CSS variable palette (`--bg-app`, `--text-primary`, `--accent-*`) rather
  than hardcoded colours.
- Accessibility basics: buttons need discernible labels, dialogs need a close
  affordance and Escape handling (the app already wires global hotkeys in
  `App.tsx`).

### Formatting and checks

```bash
# Python
ruff check credo/ tests/ scripts/
ruff format credo/ tests/
mypy credo/ --ignore-missing-imports

# Frontend
cd frontend
npm run lint          # oxlint
npm run build         # tsc -b && vite build
```

Ruff config (`pyproject.toml`): line length 100, rules `E`, `F`, `I`, `E501`
ignored.

---

## 4. Tests

```bash
pytest tests/ -v
pytest tests/ --cov=credo
```

Expectations:

- New pure functions in `detectors/` or `preprocessing/` need unit tests in
  `tests/test_real_forensics.py` (or a new focused file) using synthetic signals,
  so they run without network access.
- New endpoints need a `TestClient` test in `tests/test_api.py`, including the
  persistence or validation behaviour they add.
- Schema changes need coverage in `tests/test_schemas.py` when they affect
  validation bounds.
- Pipeline-behaviour changes should be exercised by `tests/test_pipeline_e2e.py`,
  which generates a small clip with FFmpeg.

Do not weaken assertions, skip tests, or add type/lint suppressions to get a green
run. If a change genuinely requires one, say why in the PR.

Known environment-dependent cases: media tests require FFmpeg; cloud LLM tests are
mocked unless keys are supplied; the CI workflow also runs `credo analyze` against
a live YouTube URL, which fails without network access.

---

## 5. Documentation

Documentation is part of the change:

- Behaviour change → update [docs/architecture.md](docs/architecture.md) (and the
  README table if the capability status changed).
- New or changed setting → `.env.example` plus the configuration table in the
  README/deployment guide.
- New endpoint → the API table in
  [docs/deployment_guide.md](docs/deployment_guide.md#5-http-api-reference).
- Report or run-history change → [docs/architecture.md](docs/architecture.md)
  §5.4–5.5 and the report rows in the deployment guide.
- Dataset output change → [docs/dataset_preparation.md](docs/dataset_preparation.md),
  including exact column names.
- Do not describe unimplemented designs in the present tense. The
  "Implemented vs. designed" table in the architecture doc is the place for
  roadmap items.

---

## 6. Pull requests

1. Reference the issue the PR closes.
2. Fill in `.github/PULL_REQUEST_TEMPLATE.md`.
3. State what you verified: commands run, tests added, manual checks, and anything
   you could not run.
4. Call out any score-affecting change (detector weights, thresholds, fusion
   fallbacks) explicitly — these change verdicts for every future scan.
5. Ensure CI passes: Ruff, Mypy, pytest with coverage, and (when Docker files
   change) the container build.
6. Get one approval, then squash-merge.

### Review checklist for forensic changes

- Is the new signal measured, or assumed?
- Are thresholds justified (or at least documented as hand-calibrated)?
- Does the failure path stop the scan rather than fabricate data?
- Do the report and the frontend show the new value honestly, including when it is
  unavailable?
- Do the rule combiner and meta-learner still agree, or is the fallback exercised?
