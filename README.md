# Credo

**Multimodal video credibility and deepfake verification.**

Give Credo a reel, short, or local clip and it returns an explainable Trust Score Card: a credibility score, per-modality measurements, SHAP attributions, and the evidence behind each one. Everything it reports is measured from the media it actually analysed; a required tool that fails stops the scan instead of inventing frames.

Release: **0.4.6 Alpha** across backend and frontend.

---

## What runs today

| Area | State |
|---|---|
| Ingestion (URL / local file, content lake, duration and size caps) | Working |
| Frame sampling, 16 kHz + native-rate audio, STFT, 128-band mel filterbank | Working |
| Visual heuristics (FFT, ELA, blockiness, noise, chroma) + optional HF classifier or local FaceForensics++ RF | Working |
| Acoustic heuristics (rolloff, flux) + optional Mel-ResNet34 and AASIST heads | Working when weights exist |
| SSIM cuts and audio-visual envelope correlation | Working |
| Claim verification (Ollama, OpenAI, Anthropic, offline rules) with optional Fact Check and Wikipedia context | Working |
| Transcript translation (IndicTrans2 INT8 on-device for Indic languages, Google Translate fallback) | Working |
| Format calibration for animation, stand-up, comedy, music and similar content | Working |
| XGBoost fusion, RF fallback, saturation/disagreement guards, strong-signal clamp, SHAP | Working |
| FastAPI service with SSE jobs and React 19 dashboard | Working |
| First-run setup wizard and onboarding engine check (Ollama, Hugging Face, cloud or offline) | Working |
| On-device Hugging Face model manager (browse, download, cancel and delete) | Working |
| Restore shipped settings without clearing API keys, appearance, voice or history | Working |
| Versioned reports (per-run history, newest kept as the canonical file) | Working |
| Six-class taxonomy classifier | Trained, **not loaded at runtime** |
| Platform bitrate calibrator | Trained, **not loaded at runtime** |
| SyncNet audio-visual model | Trained, **not called by the splice detector** |
| ViT / EfficientNet visual heads | Present, **not called** by the visual detector |
| JWT / API-key auth, SQLite schema, Celery + Redis | Modules present, **not on the request path** |

The fusion, taxonomy, platform-calibrator and SyncNet artefacts were trained on a 5,000-sample suite generated from parametric distributions, so their perfect cross-validation scores describe the generator, not field accuracy. The Mel-ResNet34, AASIST and local visual RF heads were trained on measured corpora (In-the-Wild audio and FaceForensics++ C23) and report non-perfect metrics, but the pipeline has not yet been evaluated end-to-end on a held-out field benchmark. See [ROADMAP.md](ROADMAP.md#0-verification-audit-8-november-2026) and [docs/training_guide.md](docs/training_guide.md).

---

## What it does

- **Ingestion**: fetches YouTube Shorts, Instagram Reels, TikTok and X URLs with `yt-dlp`, or copies a local MP4/MKV into `data/content_lake/vid_<12 hex>/`. Remote downloads are bounded by `MAX_VIDEO_DURATION_SECONDS` and `MAX_DOWNLOAD_SIZE_MB`; local files are not capped. URL ingestion targets up to 1080p, preferring at least 720p.
- **Conditioning**: samples 6–120 frames at `i * duration / N`, extracts 16 kHz mono speech for ASR plus a native-rate track for acoustic forensics, writes a log-power STFT and a 128-band HTK mel tensor, transcribes with `faster-whisper` (VTT first, then local, then OpenAI Whisper), and translates non-English speech to English when translation is enabled (IndicTrans2 for Indic languages, Google Translate otherwise). A run with no speech records `transcript_source: "none"`; no transcript is invented from the title.
- **Detection**: runs visual, acoustic and splice detectors concurrently, each recording per-frame or per-measurement evidence and its mode (model or heuristic).
- **Claim check**: sends the transcript, source metadata and measured detector summary to an LLM; optional Fact Check ClaimReview and Wikipedia lookups supply attributed context and never fail a scan.
- **Fusion**: six features enter an XGBoost booster. The deterministic rule combiner takes over when weights are missing, the probability saturates, audio coverage is below 50%, splice is unmeasurable, or the two disagree by more than 0.25. A single measured anomaly at or above 0.85 clamps credibility to 0.39.
- **Explanation and reporting**: TreeSHAP when the booster decides, linear attribution otherwise; JSON and Markdown reports with an itemized evidence trail. Each run is archived under `reports/history/` with its own `run_id`, and the canonical report files always hold the newest run.
- **Format awareness**: animation, stand-up, comedy, satire, film, music, gaming, dance and trailer content get calibrated weights and caps, with the reason printed in the report.

---

## Quickstart

```bash
./launch.sh     # macOS / Linux
launch.bat      # Windows
```

The launcher creates `.venv`, installs Python and frontend dependencies, starts Ollama if it is installed but offline, runs the first-launch setup wizard, starts the API on `127.0.0.1:8000`, and opens the UI on `http://localhost:5173`. The browser then shows the onboarding engine check. FFmpeg can be installed from inside the app (Settings → Tools → Media Demuxing), and shipped engine, pipeline and tool defaults can be restored from Settings → General → Restore defaults (saved API keys, appearance, voice and scan history are kept).

Manual start, Docker, and the dev-server supervisor are covered in [docs/onboarding_guide.md](docs/onboarding_guide.md).

---

## Verification

Run on 18 November 2026:

```bash
pytest -q
# 252 passed in 122.11s
```

The suite spans 31 test modules. No labelled field benchmark is included; stored development runs are not used as evidence. The full audit of documentation against code, including the defects found, is in [ROADMAP.md](ROADMAP.md#0-verification-audit-8-november-2026).

---

## Training (read the caveat first)

The fusion, taxonomy, calibrator and SyncNet trainers consume the generated
bootstrap suite in `data/dataset_5k/`; use them to exercise the training code and
check shapes, not to claim field accuracy. The audio and visual trainers can also
consume measured corpora prepared from In-the-Wild / ASVspoof and FaceForensics++
C23 (`data/processed/audio/`, `data/processed/visual/`). The two forensic-LLM
trainers consume instruction data built from validated v0.4+ reports plus 150
generated taxonomy examples; `train_or_register_forensic_llm.py` registers
`credo-forensic:latest` with Ollama (which `auto` selection prefers), while the
Hugging Face checkpoint has no runtime loader.

```bash
# 1. Build the generated bootstrap suite (taxonomy, audio, SyncNet, calibration)
python scripts/build_roadmap_datasets_5k.py

# 2. Build the synthetic fusion feature vectors for the meta-learner
python scripts/build_empirical_dataset_5k.py

# 3. Train the six-class taxonomy classifier
python scripts/train_taxonomy_classifier.py

# 4. Prepare measured audio, then train the Mel-ResNet34 and AASIST heads
python scripts/prepare_audio_dataset.py --source-path data/raw/audio/release_in_the_wild --output-dir data/processed/audio
python scripts/train_audio_mel_resnet.py --data data/processed/audio/in_the_wild_mel_resnet.npz
python scripts/train_audio_aasist.py --data data/processed/audio/in_the_wild_aasist.npz

# 5. Train SyncNet (generated bootstrap data)
python scripts/train_syncnet.py

# 6. Train the platform calibrator
python scripts/train_platform_calibrator.py

# 7. Retrain the binary meta-learner
python scripts/train_meta_learner.py --data-path data/dataset_5k/meta_learner_train_5k.csv

# 8. Prepare FaceForensics++ features, then train the local visual detector
python scripts/prepare_visual_dataset.py --source-path data/raw/visual/FaceForensics++_C23 --output-dir data/processed/visual
python scripts/train_visual_detector.py

# 9. Build LLM instruction data and register the Ollama forensic model
python scripts/prepare_llm_fine_tuning_dataset.py
python scripts/train_or_register_forensic_llm.py --base-model qwen2.5:3b

# 10. Sync artefacts to Google Drive
python scripts/harvest_and_sync_dataset.py --sync-all
```

The trainers write to `data/models/` by default, except `train_meta_learner.py`, which writes to `configs/weights/fusion`. Copy the artefacts the runtime reads into `configs/weights/` (`fusion/`, `audio/`, `visual/`); only the meta-learner, Mel-ResNet34, AASIST, the local FaceForensics++ visual classifier and the optional HF classifier are read by the running pipeline.

---

## Documentation

| Document | Covers |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline levels, data contracts, thresholds, failure handling, wired vs. unused components |
| [docs/training_guide.md](docs/training_guide.md) | Training workflows, the synthetic-data caveat, runtime loading, guards |
| [docs/dataset_preparation.md](docs/dataset_preparation.md) | Bootstrap vs. measured data, forensic-LLM instruction data, schemas, cloud sync |
| [docs/onboarding_guide.md](docs/onboarding_guide.md) | Setup, codebase map, conventions, testing, troubleshooting |
| [docs/deployment_guide.md](docs/deployment_guide.md) | Runtime topology, Docker, configuration, HTTP API reference, security limits |
| [docs/project_report.tex](docs/project_report.tex) | Full project report (LaTeX source for Overleaf) |
| [frontend/README.md](frontend/README.md) | UI structure, scan lifecycle, theming, API-facing types |
| [ROADMAP.md](ROADMAP.md) | Verification audit, corrected capability matrix, prioritised next steps |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Branches, commits, review |

---

## License

MIT — see [LICENSE](LICENSE).
