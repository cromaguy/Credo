# Credo

**Multimodal video credibility and deepfake verification.**

Give Credo a reel, short, or local clip and it returns an explainable Trust Score Card: a credibility score, per-modality measurements, SHAP attributions, and the evidence behind each one. Everything it reports is measured from the media it actually analysed; a required tool that fails stops the scan instead of inventing frames.

Release: **0.3.1 Alpha** across backend and frontend.

---

## What runs today

| Area | State |
|---|---|
| Ingestion (URL / local file, content lake, duration and size caps) | Working |
| Frame sampling, 16 kHz + native-rate audio, STFT, 128-band mel filterbank | Working |
| Visual heuristics (FFT, ELA, blockiness, noise, chroma) + optional HF image classifier | Working |
| Acoustic heuristics (rolloff, flux) + optional Mel-ResNet34 and AASIST heads | Working when weights exist |
| SSIM cuts and audio-visual envelope correlation | Working |
| Claim verification (Ollama, OpenAI, Anthropic, offline rules) with optional Fact Check and Wikipedia context | Working |
| Transcript translation (Google Translate zero-config or Cloud API) | Working |
| Format calibration for animation, stand-up, comedy, music and similar content | Working |
| XGBoost fusion, RF fallback, saturation/disagreement guards, strong-signal clamp, SHAP | Working |
| FastAPI service with SSE jobs and React 19 dashboard | Working |
| Versioned reports (per-run history, newest kept as the canonical file) | Working |
| Six-class taxonomy classifier | Trained, **not loaded at runtime** |
| Platform bitrate calibrator | Trained, **not loaded at runtime** |
| SyncNet audio-visual model | Trained, **not called by the splice detector** |
| ViT / EfficientNet visual heads | Present, **not called** by the visual detector |
| JWT / API-key auth, SQLite schema, Celery + Redis | Modules present, **not on the request path** |

The 5,000-sample training suite is generated from parametric distributions, not measured media. Perfect cross-validation scores on it describe the generator, not field accuracy; see [ROADMAP.md](ROADMAP.md#0-verification-audit-8-november-2026) and [docs/training_guide.md](docs/training_guide.md).

---

## What it does

- **Ingestion**: fetches YouTube Shorts, Instagram Reels, TikTok and X URLs with `yt-dlp`, or copies a local MP4/MKV into `data/content_lake/vid_<12 hex>/`. Remote downloads are bounded by `MAX_VIDEO_DURATION_SECONDS` and `MAX_DOWNLOAD_SIZE_MB`; local files are not capped.
- **Conditioning**: samples 6–120 frames at `i * duration / N`, extracts 16 kHz mono speech for ASR plus a native-rate track for acoustic forensics, writes a log-power STFT and a 128-band HTK mel tensor, transcribes with `faster-whisper` (VTT first, then local, then OpenAI Whisper), and translates non-English speech to English when translation is enabled. A run with no speech records `transcript_source: "none"`; no transcript is invented from the title.
- **Detection**: runs visual, acoustic and splice detectors concurrently, each recording per-frame or per-measurement evidence and its mode (model or heuristic).
- **Claim check**: sends the transcript, source metadata and measured detector summary to an LLM; optional Fact Check ClaimReview and Wikipedia lookups supply attributed context and never fail a scan.
- **Fusion**: six features enter an XGBoost booster. The deterministic rule combiner takes over when weights are missing, the probability saturates, or the two disagree by more than 0.25. A single anomaly at or above 0.85 clamps credibility to 0.39.
- **Explanation and reporting**: TreeSHAP when the booster decides, linear attribution otherwise; JSON and Markdown reports with an itemized evidence trail. Each run is archived under `reports/history/` with its own `run_id`, and the canonical report files always hold the newest run.
- **Format awareness**: animation, stand-up, comedy, satire, film, music, gaming, dance and trailer content get calibrated weights and caps, with the reason printed in the report.

---

## Quickstart

```bash
./launch.sh     # macOS / Linux
launch.bat      # Windows
```

The launcher creates `.venv`, installs Python and frontend dependencies, starts the API on `127.0.0.1:8000`, and opens the UI on `http://localhost:5173`. FFmpeg can be installed from inside the app (Settings → Tools → Media Demuxing).

Manual start, Docker, and the dev-server supervisor are covered in [docs/onboarding_guide.md](docs/onboarding_guide.md).

---

## Verification

Run on 15 November 2026:

```bash
pytest -q
# 213 passed in 125.57s
```

The repository also holds 25 completed audit reports under `reports/`, with earlier runs of a re-scanned video kept in `reports/history/`. The full audit of documentation against code, including the defects found, is in [ROADMAP.md](ROADMAP.md#0-verification-audit-8-november-2026).

---

## Training (read the caveat first)

The scripts below train against the generated bootstrap suite in `data/dataset_5k/`. They are useful for exercising the training code and for checking that shapes and loaders work. They are **not** a substitute for a labelled corpus measured from real media.

```bash
# 1. Build the generated bootstrap suite (5,000 rows per modality)
python scripts/build_roadmap_datasets_5k.py

# 2. Train the six-class taxonomy classifier
python scripts/train_taxonomy_classifier.py

# 3. Train the Mel-ResNet34 audio classifier
python scripts/train_audio_mel_resnet.py

# 4. Train the AASIST / RawNet waveform head
python scripts/train_audio_aasist.py

# 5. Train SyncNet
python scripts/train_syncnet.py

# 6. Train the platform calibrator
python scripts/train_platform_calibrator.py

# 7. Retrain the binary meta-learner
python scripts/train_meta_learner.py --data-path data/processed/meta_learner/meta_learner_train_5k.csv

# 8. Sync artefacts to Google Drive
python scripts/harvest_and_sync_dataset.py --sync-all
```

Trained artefacts are written to `configs/weights/`. Only the meta-learner, Mel-ResNet34, AASIST and optional HF classifier are read by the running pipeline.

---

## Documentation

| Document | Covers |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline levels, data contracts, thresholds, failure handling, wired vs. unused components |
| [docs/training_guide.md](docs/training_guide.md) | Training workflows, the synthetic-data caveat, runtime loading, guards |
| [docs/dataset_preparation.md](docs/dataset_preparation.md) | Bootstrap generator vs. real harvesting, schemas, cloud sync |
| [docs/onboarding_guide.md](docs/onboarding_guide.md) | Setup, codebase map, conventions, testing, troubleshooting |
| [docs/deployment_guide.md](docs/deployment_guide.md) | Runtime topology, Docker, configuration, HTTP API reference, security limits |
| [docs/project_report.tex](docs/project_report.tex) | Full project report (LaTeX source for Overleaf) |
| [frontend/README.md](frontend/README.md) | UI structure, scan lifecycle, theming, API-facing types |
| [ROADMAP.md](ROADMAP.md) | Verification audit, corrected capability matrix, prioritised next steps |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Branches, commits, review |

---

## License

MIT — see [LICENSE](LICENSE).
