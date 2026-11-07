# Credo

**Multimodal social-media video credibility verification.**

Give Credo a reel, short, or local clip and it returns an explainable Trust Score Card:
a credibility score, a verdict, per-modality forensic measurements, and the evidence
behind each one. Everything it reports is measured from the media it actually
analysed — a required tool that fails stops the scan instead of inventing frames.

Current release: **0.2.8 Alpha**. Local-first: FFmpeg and faster-whisper run on your
machine, claim verification uses a local Ollama model, a cloud provider you key in,
or the built-in deterministic rules. There is no authentication — run it on localhost.

## What it does

- Ingests a URL (yt-dlp) or a local file into a content lake, with duration and size
  caps for remote downloads.
- Extracts frames, speech, native-rate audio, a spectrogram, a mel tensor and a
  transcript, using configurable coverage instead of always transcribing the whole clip.
- Runs visual, audio and temporal-splice detectors, then checks the spoken claims
  against a language model.
- Fuses the signals with a meta-learner (weighted-rule guard when no model is usable)
  and explains the result.
- Stores JSON + Markdown reports, serves a job API with SSE progress, and ships a
  React dashboard with audit history, settings, and runtime logs.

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

## Documentation

The README is only the entry point; each topic lives in exactly one place.

| Document | Covers |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline levels, data contracts, thresholds, failure handling, implemented vs. designed |
| [docs/onboarding_guide.md](docs/onboarding_guide.md) | Setup paths, codebase map, conventions, testing, troubleshooting |
| [docs/deployment_guide.md](docs/deployment_guide.md) | Runtime topology, Docker, configuration, HTTP API reference, operations |
| [docs/dataset_preparation.md](docs/dataset_preparation.md) | Dataset outputs, labels, per-modality splits, link-based generation |
| [docs/training_guide.md](docs/training_guide.md) | Meta-learner training, evaluation, runtime guards, detector roadmap |
| [frontend/README.md](frontend/README.md) | UI structure, scan lifecycle, theming, API-facing types |
| [ROADMAP.md](ROADMAP.md) | Architectural vision, audit and phases |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Branches, commits, review |

## License

MIT — see [LICENSE](LICENSE).
