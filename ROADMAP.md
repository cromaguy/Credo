# Credo Roadmap: Audit, Current State and Next Steps

This roadmap replaces the earlier version, which described every trained file as an operational feature and treated synthetic benchmark scores as evidence of accuracy. The audit below was performed on 8 November 2026 against the code, the test suite and the stored reports.

---

## 0. Verification audit (8 November 2026)

**Method.** Read the orchestrator, detectors, fusion, ingestion, API, task and training code; searched for every reference to each trained artefact outside its trainer; ran the full test suite; inspected the stored reports; examined the weight files and their metrics.

**Test result (re-run 16 November 2026).** `pytest -q` → **243 passed** in 139.53 s (no failures). 28 test modules.

### Findings

| # | Finding | Evidence | Severity |
|---|---|---|---|
| F1 | The 5,000-sample "empirical" suite is synthetic. Each class is drawn from fixed NumPy ranges; no detector is run on real media. This applies to the fusion, taxonomy, calibrator and SyncNet trainers. The audio and visual trainers now consume measured data (In-the-Wild, FaceForensics++ C23) and report non-perfect metrics. | `scripts/build_roadmap_datasets_5k.py`, `generate_*` functions; `data/processed/audio`, `data/processed/visual`, `data/models/*_metrics.json` | High for fusion/taxonomy/calibrator/SyncNet; resolved for audio/visual |
| F2 | The six-class taxonomy classifier is never loaded. | No reference to `taxonomy_classifier` outside `scripts/train_taxonomy_classifier.py` | Medium |
| F3 | The platform bitrate calibrator is never loaded. | No reference to `platform_calibrator` outside `scripts/train_platform_calibrator.py` | Medium |
| F4 | SyncNet is trained but not called. `SpliceDetector` uses SSIM and envelope correlation only. | `credo/detectors/splice_detector.py` imports no model | Medium |
| F5 | ViT and EfficientNet heads are defined but not called. The active visual path uses the HF image classifier. | Only `detectors/models/__init__.py` imports them | Low (dead code) |
| F6 | MelResNet34Head and AASISTWaveformHead guarded against missing/unloaded weights. | `audio_mel_resnet.py`, `audio_aasist.py` | Resolved |
| F7 | The rule combiner reads `ingestion.bitrate`, but the schema field is `bitrate_kbps`, so bitrate-based weighting never fires. | `fusion/rule_combiner.py::_weights_for` | Low |
| F8 | Auth, database and Celery exist but are not wired. No route uses `get_current_user`; the DB is opened only by `scan_worker`; nothing calls `delay`/`apply_async`. | Grep of `credo/api/app.py`, `credo/tasks/` | High for multi-user deployment |
| F9 | Release metadata was inconsistent: README said 0.3.0 Beta, `pyproject.toml` said 0.2.8a0, and the deployment guide's health example said 0.2.8 Alpha. All now report 0.4.6 (`0.4.6a0` in packaging form). | `README.md`, `pyproject.toml`, `docs/deployment_guide.md` | Resolved |
| F10 | Detector scoring in the report of `vid_07c5fccbeb1e` is internally consistent, but the claim transcript is malformed Korean text, which makes the claim verdict unreliable on that sample. | `reports/report_vid_07c5fccbeb1e.md` | Low (data quality) |

**Resolved since the audit (16 November 2026):** F6 is fixed (`MelResNet34Head`
and `AASISTWaveformHead` set `available = False` when weight files are absent or unreadable,
and the AASIST fallback is explicitly labelled as `Heuristic_...`); F7 is fixed (`_weights_for`
reads `bitrate_kbps` and applies the compressed-platform profile below 1,500 kbps);
the synthesised-transcript and placeholder-evidence paths are gone; the audio
detector derives `voice_clone_label` and `vocoder_type` from the post-blend score;
translation now runs IndicTrans2 INT8 on-device for Indic languages with Google
Translate as the fallback, and the local FaceForensics++ visual classifier
(`configs/weights/visual/visual_detector_rf.pkl`) is wired into the frame blend;
and reports are versioned per run under `reports/history/`. Release metadata (F9)
is aligned at 0.4.6. F2–F5 and F8 remain open.

### Consequences for the documentation

- `docs/architecture.md` previously claimed a Persistent DB/Auth/Celery "Production Ready" state and, in the same file, "no vector index and no CLIP embedding" while the claim verifier already calls the CLIP/BGE aligner. Both statements are corrected.
- `docs/deployment_guide.md` said "no authentication" while `credo/api/auth.py` exists. It now says authentication is implemented but not enforced.
- `docs/training_guide.md` reported 1.0000 accuracy as model performance. It now labels the suite as synthetic and explains what the numbers do and do not measure.
- The project report no longer claims a 200-clip field benchmark. No such corpus is in the repository.

---

## 1. Corrected capability matrix

| Domain | Implementation | Status |
|---|---|---|
| Level 0: ingestion | `yt-dlp`, ffprobe, local files, content lake, download caps, YouTube Data API provenance | **Working** |
| Level 1: frames/audio | Seek sampling 6–120 frames, 16 kHz + native WAV, STFT, 128-band mel | **Working** |
| Level 1: transcription | VTT → faster-whisper (`auto`/turbo int8) → OpenAI Whisper; duration modes; timeouts; no synthesised fallback | **Working** |
| Level 1: translation | IndicTrans2 INT8 on-device for Indic languages; Google Translate (zero-config or Cloud API) for other languages and as fallback | **Working** |
| Level 2: visual | heuristics + optional HF classifier or local FaceForensics++ RF, per-frame records, ELA masks, face crops, format caps | **Working** |
| Level 2: visual (local RF) | FaceForensics++ C23 features, 600 clips; ROC-AUC 0.5724, accuracy 0.6917 | **Wired, measured but weak** |
| Level 2: visual (ViT/EfficientNet) | Model classes only | **Unused** |
| Level 2: audio heuristics | Native-rate rolloff and flux, band-limit and silence guards | **Working** |
| Level 2: audio neural | Mel-ResNet34 + AASIST ensemble | **Wired, trained on In-the-Wild audio (acc 0.8292 / 0.9550)** |
| Level 2: splice | SSIM cuts, A/V envelope correlation, sparsity handling | **Working** |
| Level 2: SyncNet | 3D CNN with trained weights | **Unused** |
| Level 2: claim | LLM clients + offline rules, Fact Check, Wikipedia, optional CLIP/BGE alignment | **Working** |
| Level 3: binary fusion | XGBoost + RF fallback + saturation/disagreement guards + clamp | **Working** |
| Level 3: taxonomy | Six-class XGBoost + RF weights | **Unused** |
| Level 3: platform calibration | Ridge/Huber weights, R² = 0.5239 | **Unused** |
| Level 3: explanation | TreeSHAP + linear fallback | **Working** |
| Level 4: API/jobs | FastAPI, SSE, in-memory thread pool | **Working** |
| Level 4: auth/RBAC | JWT, API keys, role hierarchy, token endpoint | **Not enforced** |
| Level 4: database | SQLite schema and helpers | **Unused by API** |
| Level 4: Celery/Redis | App and task defined | **Not dispatched** |
| Level 4: storage adapter | S3/MinIO adapter | **Optional, untested in deployment** |
| Level 4: dashboard | React 19, TypeScript, Vite, Tailwind 4 | **Working** |
| Level 5: datasets | Generated bootstrap suite + measured In-the-Wild audio and FaceForensics++ visual features + harvest scripts | **Mixed: real audio/visual, synthetic fusion** |

---

## 2. What is genuinely complete

- Fail-loud ingestion, conditioning and detector pipeline with typed errors.
- Per-frame visual evidence and the Markdown/JSON scorecard.
- Format classification and calibration for creative content, covered by `tests/test_genre_calibration.py`.
- Rule combiner, guards, clamp and explanation, covered by `tests/test_fusion.py`.
- Content lake, retention sweep, download caps, settings persistence and credential storage.
- SSE job lifecycle and the React workbench.
- 243 passing tests, including an end-to-end scan on a generated clip.
- Measured audio and visual training sets with non-perfect, honestly reported metrics; the fusion/taxonomy/calibrator/SyncNet metrics remain generator checks.

---

## 3. Prioritised next steps

### P0: correctness and honest evaluation

1. **Build an end-to-end measured evaluation set.** The audio and visual heads now train on measured corpora, but the fused pipeline still has no field benchmark. Run the pipeline on labelled real clips (public fact-check datasets, FaceForensics++, DFDC, FakeAVCeleb, or a hand-labelled set), store the six features with labels, and report accuracy, EER and calibration on a held-out split. Acceptance: a CSV of measured features, a train/test split by video, and a metrics file that names the source corpus.
2. ~~**Guard untrained weights (F6).**~~ Done: `MelResNet34Head` and `AASISTWaveformHead` set `available = False` and record errors when weight files are absent or unreadable; AASIST fallback is labelled `Heuristic_...` and covered by `tests/test_detectors.py`.
3. ~~**Fix the bitrate branch (F7).**~~ Done: `_weights_for` reads `bitrate_kbps` and the compressed-platform profile covers a low-bitrate source. A dedicated test case is still worth adding.
4. **Wire or delete the unused models (F2–F5).** Load the taxonomy classifier and calibrator in `MetaLearner` and surface `manipulation_class`; call SyncNet from `SpliceDetector` with a measured fallback; either use ViT/EfficientNet in the visual vote or remove the modules. Acceptance: each artifact has a caller or is deleted.

### P1: deployment correctness

5. **Enforce auth.** Apply `require_role("viewer"/"analyst"/"admin")` to the relevant routes, keep the dev bypass behind `CREDO_ENV=development`, and add tests for 401/403.
6. **Initialise the database and persist jobs.** Create tables in the application lifespan, write job transitions to the database, and read them on restart. This is a prerequisite for more than one API worker.
7. **Dispatch or remove Celery (F8).** Either enqueue scans when `REDIS_URL` is reachable or remove the Redis service and the Celery dependency. Two half-implemented queue paths are worse than one.
8. **Add a release check (F9).** Versions are aligned at 0.4.6; add a CI check that compares `pyproject.toml`, `credo/__init__.py` and `README.md` so they cannot drift again.

### P2: quality improvements

9. **Persistent retrieval.** Index transcripts and frame embeddings so claim verification can retrieve comparable cases; today the CLIP/BGE comparison is one clip in isolation.
10. **Calibration and abstention.** Report calibrated probabilities and add an explicit `INSUFFICIENT_EVIDENCE` verdict when audio is band-limited, sampling is too sparse, or the claim is unreadable.
11. **ASR quality signal.** The malformed transcript in `vid_07c5fccbeb1e` shows that language and confidence should be recorded per segment and surfaced in the report; low-confidence transcripts should weaken the claim signal rather than produce a confident refutation.
12. **Performance measurement.** The earlier draft claimed 14.6 s for a 45-second clip. Measure and publish a small benchmark (cold/warm ASR, 30 vs 120 frames) instead of quoting an unverified figure.
13. **Frontend types drift.** Keep `frontend/src/types/credo.ts` in sync with `credo/schemas.py`; add a CI check that compares the field lists.

---

## 4. File map

```
Credo/
├── credo/
│   ├── ingestion/          broker, content lake, YouTube API, storage adapter
│   ├── preprocessing/      frames, audio, STFT, mel filterbank, transcription
│   ├── detectors/          visual, audio, splice, claim, LLM clients, face extractor
│   │   ├── models/         Mel-ResNet34, AASIST, SyncNet, ViT, EfficientNet (last three unused)
│   │   └── rag/            Fact Check client, BGE/CLIP embeddings
│   ├── fusion/             meta-learner, rule combiner, SHAP explainer
│   ├── reporting/          TrustScoreCard assembly and Markdown/JSON export
│   ├── api/                FastAPI app, auth helpers, database schema, jobs
│   ├── tasks/              Celery app and scan task (not dispatched)
│   ├── security/           URL/path validation and subprocess sandbox
│   ├── content_profile.py  format/genre detection and calibration
│   └── knowledge.py        Wikipedia context lookup
├── configs/
│   ├── weights/            audio/, fusion/, syncnet/ artefacts
│   ├── models_config.yaml  reference model settings
│   └── pipeline_config.yaml reference pipeline settings
├── scripts/                dataset builders, trainers, evaluator, harvesters
├── tests/                  28 modules, 243 tests
├── docs/                   architecture, deployment, training, dataset, onboarding, report
└── frontend/               React 19 dashboard
```
