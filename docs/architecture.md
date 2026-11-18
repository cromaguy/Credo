# Credo System Architecture

This document describes how Credo actually processes a video today: the modules,
the data contracts between them, the thresholds each detector applies, and what
happens when a dependency fails. Where the code does less than the original design
sketch, that is called out in [§12](#12-implemented-vs-designed).

---

## 1. Processing overview

`credo.orchestrator.CredoPipeline` is the only coordinator. It owns one instance of
each stage and runs them in order, with a thread pool only for the three measured
detectors.

```mermaid
flowchart TD
    IN[URL or local file] --> L0[IngestionBroker]
    L0 --> LAKE[(Content lake<br/>vid_xxx/raw_video + metadata.json)]
    LAKE --> L1[PreprocessingPipeline]
    L1 --> ART[(frames/*.png<br/>audio/*.wav<br/>audio/mel_spectrogram.npy<br/>transcript.json)]
    ART --> POOL{ThreadPoolExecutor max_workers=3}
    POOL --> V[VisualDetector]
    POOL --> A[AudioDetector]
    POOL --> S[SpliceDetector]
    V --> CTX[Forensic context summary]
    A --> CTX
    S --> CTX
    CTX --> C[ClaimVerifier + LLM client]
    C --> F[MetaLearner]
    F -->|model missing, saturated,<br/>or disagrees| R[WeightedRuleCombiner]
    F --> X[SHAPExplainer]
    R --> X
    X --> REP[ReportGenerator]
    REP --> OUT[reports/report_id.json + .md]
```

Progress is reported through an optional callback as
`{level, stage, message, percent, ...}`. The stage names are `ingestion`,
`preprocessing`, `detectors`, `fusion`, `reporting`, `complete`, and `failed`;
cancellation is checked before ingestion, before each level, and inside
preprocessing.

---

## 2. Level 0 — Ingestion

`credo/ingestion/broker.py`

### Behaviour

1. `ensure_ffmpeg_in_path()` locates FFmpeg (custom path → `.tools/ffmpeg/bin` →
   `PATH` → common install locations) and prepends its directory to `PATH`.
2. The video id is `"vid_" + md5(canonical_source)[:12]`. For URLs the query string
   is reduced to `v`; for local files the resolved path is hashed. A re-run can pin
   the id (`target_video_id`) so cached media is reused.
3. Platform detection is domain-based: `youtube`/`youtu.be`, `instagram.com`,
   `tiktok.com`, `twitter.com`/`x.com`, otherwise `unknown`.
4. **Local file:** copied to `<lake>/<video_id>/raw_video.<ext>`, then `ffprobe`
   reads duration/FPS/resolution/bitrate. A file without a readable duration is a
   hard failure.
5. **Remote URL:** `yt-dlp` metadata extraction, then download with
   `bestvideo[height<=1080][height>=720]+bestaudio/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best`,
   merged to MP4 (targeting up to 1080p, minimum 720p preferred).
   A download that produces no usable file is a hard failure.
6. Metadata is written to `<lake>/<video_id>/metadata.json`.

### Ingestion limits

Remote downloads are bounded by `MAX_VIDEO_DURATION_SECONDS` (default 2400) and
`MAX_DOWNLOAD_SIZE_MB` (default 1000), both editable in Settings → Tools → Stream
Ingestion. Setting either to `0` disables that check.

1. **Before downloading**, yt-dlp metadata is checked: a reported `duration` over
   the limit, or the summed `requested_downloads` / `filesize(_approx)` over the
   size limit, aborts with `PipelineToolError` before any bytes are written.
2. **After downloading**, the ffprobe duration and the actual file size are
   checked again, and a rejected file is deleted. This catches sources that do
   not report duration or size up front.
3. **Local files and API uploads are not limited.** The caps exist to stop
   downloads, not to refuse media the operator already has.

Errors name the offending value and the variable to raise.

### Optional YouTube Data API enrichment

When `YOUTUBE_API_KEY` is set and the source is a YouTube URL,
`credo/ingestion/youtube_api.py` queries Data API v3 (`videos?part=snippet,statistics,
contentDetails`) and stores the published timestamp, view/like/comment counts,
category and channel identity under `metadata.json` → `youtube_api`. `published_at`
becomes `IngestionResult.upload_timestamp` when available. A failed or rejected call
is recorded as `youtube_api_error` and the scan continues, because these fields are
provenance rather than measured media. The Data API exposes no public
verified-channel flag, so none is claimed.

Provider credentials may be set in `.env` or saved from the dashboard, which writes
`data/settings/secrets.json` with mode `0600`. A saved value overrides `.env` and is
applied to `settings` immediately and at startup; forgetting it restores the value the
process started with. The API reports only whether a key is configured, where it came
from, and the last four characters of a dashboard-saved value — never the key itself.

### Data contract — `IngestionResult`

```json
{
  "video_id": "vid_0123456789ab",
  "source_url": "https://www.youtube.com/shorts/abc123",
  "platform": "youtube",
  "local_video_path": "data/content_lake/vid_0123456789ab/raw_video.mp4",
  "title": "Protest footage",
  "description": "…",
  "upload_timestamp": "20260112",
  "uploader": "channel name",
  "duration_seconds": 45.2,
  "resolution": "480x854",
  "fps": 30.0,
  "bitrate_kbps": 811.4,
  "raw_metadata": { "…": "as returned by yt-dlp or the file probe" }
}
```

`platform` is the `PlatformSource` enum. `upload_timestamp` is yt-dlp's
`upload_date` string (not ISO-8601) and may be empty for local files.

### Content lake layout

```
data/content_lake/
├── uploads/                       # raw uploads from POST /api/v1/upload
│   └── 04c9965d_clip.mp4
└── vid_0123456789ab/
    ├── raw_video.mp4
    ├── metadata.json
    ├── transcript.json            # written by Level 1
    ├── frames/frame_0001.png …    # 6–120 files
    └── audio/
        ├── speech_conditioned_16k.wav
        ├── forensic_native.wav
        ├── mel_spectrogram.npy
        └── mel_spectrogram.png
```

---

## 3. Level 1 — Preprocessing and feature extraction

`credo/preprocessing/pipeline.py`

### Frame sampling

```python
frame_budget   = clamp(settings.frame_sample_count, 6, 120)   # default 30
sampling_fps   = min(2.0, frame_budget / duration_s) if duration_s > 0 else 2.0
```

When the duration is known, `media_splitter.extract_frames` seeks to
`i * duration / count` for each frame, so the samples span the whole clip rather
than its opening seconds. Without a duration it uses the `fps` filter. Each frame
is written as `frame_%04d.png`. Any FFmpeg failure, empty output, or unreadable
input raises `PipelineToolError` — there are no placeholder frames.

### Audio conditioning

`extract_conditioned_audio` writes mono 16 kHz `pcm_s16le` WAV. In the default
`capped` ASR mode the track is limited to `max(60, ASR_MAX_DURATION_SECONDS)`
seconds (120 by default); in `smart_sample` and `full` mode the whole track is
extracted. A missing audio stream is a hard failure at this stage (FFmpeg returns
non-zero or produces an empty file).

`extract_native_audio` writes `forensic_native.wav` from the same source: mono
`pcm_s16le` at the **source** sample rate, with the same duration cap as the
conditioned track. The audio detector measures this track, because resampling to
16 kHz applies an 8 kHz anti-alias filter that removes the high-band rolloff it
scores. ASR and the spectrogram keep using the 16 kHz file.

### Spectrogram

`compute_stft_spectrogram` computes a Hann-windowed STFT (`n_fft=1024`,
`hop=512`), stores the log power spectrogram as `.npy`, and saves a normalized
PNG. Missing or empty audio raises `PipelineToolError`.

`compute_log_mel_spectrogram` (`credo/preprocessing/mel_filterbank.py`) builds a
128-band HTK-mel filterbank (`n_fft=512`, `hop=160`, `fmin=20 Hz`, unnormalised
triangles, 0 dB peak, floored at −80 dB) from the same 16 kHz track and stores the
`[128, frames]` tensor as `audio/mel_filterbank_128.npy`. A 512-point FFT resolves
31.25 Hz while the first band is ~14 Hz wide, so band 0 falls between bins and is
empty by construction — the same limitation librosa reports for this configuration;
the other 127 bands are populated. A head trained on this tensor must use the same
parameters. It is the input convention consumed by the trained Mel-ResNet34 classifier
(`configs/weights/audio/mel_resnet.pth`), while the STFT view above is simultaneously
inspected for vocoder spectral rolloff heuristics.

### Transcription

`credo/preprocessing/transcriber.py`, selection order:

1. Any `*.vtt` file already in the video folder is parsed first (source `vtt`).
2. If `ASR_ENABLED=false`, no transcript is produced (`transcript_source="disabled"`)
   and the claim verifier falls back to the title. Text is never synthesised from
   the title or description.
3. Otherwise the configured provider runs:
   - `faster-whisper` (default): model from `ASR_MODEL` (`auto` resolves from the
     hardware profile and clip length; `turbo` is typical), `compute_type=int8`,
     `device` from settings, VAD on, word timestamps on. Speech coverage follows
     `ASR_DURATION_MODE`: `capped` (first `ASR_MAX_DURATION_SECONDS`, default 120),
     `smart_sample` (three fixed 60 s start/middle/end windows) or `full` (the
     whole track). `smart_sample` and `full` raise the effective timeout to at
     least 600 s, and `full` to at least 2.5× the clip length. Runs in a
     single-worker pool that is shut down without waiting.
   - `openai`: OpenAI Whisper API (`whisper-1`, verbose JSON with word timestamps).
   - `subtitles`: requires a VTT file; otherwise it fails into the fallback path.
4. On failure, if `ASR_AUTO_FALLBACK` is on, the fallback provider is tried:
   `openai`, `subtitles` (already known absent), or `none`. If nothing succeeds,
   the scan stops with `PipelineToolError`.

Large models (`large`, `large-v1`, `large-v2`) are silently calibrated to `turbo`
on CPU. Models are cached per `(model, compute_type, device)` for the process.

### Translation

`credo/preprocessing/translator.py` runs after transcription when
`TRANSLATION_ENABLED` is on and the detected speech is not English. The default
provider is `indictrans2`, which runs the Hugging Face INT8 CTranslate2 models
`AI-pro11/indictrans2-indic-en-ct2-int8` and
`AI-pro11/indictrans2-en-indic-ct2-int8` on-device for Hindi and the other
scheduled Indic languages. Non-Indic source languages route directly to
Google Translate (zero-config web endpoint, or the Cloud Translation API when
`GOOGLE_TRANSLATE_API_KEY` is set). When the primary engine fails and
`TRANSLATION_AUTO_FALLBACK` is on, the configured fallback runs; the default is
`google-translate`. The aliases `local`, `local-model` and `huggingface_local`
map to IndicTrans2, `whisper` and other unrecognised names map to the
passthrough engine, and `none` is an explicit passthrough. If every engine fails,
the original text is kept and the run is tagged `degraded_passthrough`.
Translation is best-effort: the scan continues and `transcript_source` records
what happened. Segment timestamps are preserved; word timings inside translated
segments are approximate.

### Data contract — `PreprocessedFeatures`

| Field | Meaning |
|---|---|
| `video_id` | Lake folder id |
| `enhanced_frame_paths` | Sampled PNG paths (no enhancement is applied despite the name) |
| `conditioned_audio_path` | 16 kHz WAV path (ASR and spectrogram input) |
| `native_audio_path` | Source-rate WAV path measured by the audio detector |
| `mel_spectrogram_path` | `.npy` log-power STFT |
| `mel_filterbank_path` | `.npy` 128-band log-mel tensor (`[128, frames]`) |
| `vocals_audio_path`, `background_audio_path` | Demucs/STFT source-separation outputs when separation succeeds, otherwise `null` |
| `transcript_segments` | `TranscriptSegment[]` with word-level timings |
| `full_transcript_text` | Joined segment text |
| `transcript_source` | `asr`, `vtt`, `asr_fallback_openai`, `none` (no speech) or `disabled`, with a translation suffix when translation ran (`asr+indictrans2`, `asr+google-translate`, `asr+fallback_google-translate`, or `asr+passthrough_en` when the detected language was already English); a failed translation leaves the original text and no suffix |
| `frame_count`, `fps`, `sampling_fps` | Sampling bookkeeping (used for timestamps and sync) |
| `clip_embeddings_path` | Path to saved text/frame embeddings when the optional CLIP/BGE stack loads, otherwise `null` |

---

## 4. Level 2 — Forensic detectors

The three measured detectors run concurrently (`ThreadPoolExecutor(max_workers=3)`).
Their results are summarized into a short text block and handed to the claim
verifier, which runs afterwards so it can cite real numbers.

### 4.1 Visual — `detectors/visual_detector.py`

Per usable frame (decoded with Pillow, resized to 256×256 for analysis):

| Signal | Method | Interpreted as |
|---|---|---|
| `fft_anomaly` | Hann-windowed 2D FFT, log magnitude minus a 5×5 median background, mean of top 10 residual peaks in the 0.35–0.85 radius annulus (axis lines excluded); `(peak − 2.8) / 2.0` | Periodic GAN/diffusion upsampling peaks |
| `ela_score` | JPEG re-encode at quality 90, mean absolute difference, divided by 15 | Recompression mismatch / splice seams |
| `sharpness` | `FIND_EDGES` variance / 5000 | Boundary blur; recorded but not part of the weighted score |
| `high_frequency_ratio` | Var(Laplacian) / Var(gray) | Oversmoothing (AI frames) |
| `blockiness` | 8×8 boundary step vs. interior step, scaled | Double compression |
| `noise_uniformity` | Coefficient of variation of 32×32 median-residual patches | Flat synthetic noise |
| `chroma_smoothness` | Chroma Laplacian energy vs. luma | Diffusion chroma smoothing |

Heuristic frame score (the FFT and ELA terms are normalised against their own
scales before weighting):

```
0.30·fft_component + 0.25·ela_component + 0.20·smoothness
+ 0.10·noise_uniformity + 0.08·chroma_smoothness + 0.07·blockiness
```

Optional learned classifier: `HF_VISUAL_MODEL` (default
`umm-maybe/AI-image-detector`) is loaded lazily via `transformers`. If `torch` or
`transformers` is missing, or the download fails, that head is skipped and the
reason is reported in `model_error`; the detector never presents a heuristic
average as a model verdict.

A local Random Forest trained on FaceForensics++ frame features
(`configs/weights/visual/visual_detector_rf.pkl`) is also loaded when present. The
frame blend is `0.50·HF + 0.30·local_RF + 0.20·heuristic` when both learned heads
are available, `0.75·HF + 0.25·heuristic` with only the HF classifier, and
`0.70·local_RF + 0.30·heuristic` with only the local RF. The detector also asks the optional CLIP/BGE
embedder for a zero-shot animation check; a confident `animation` result triggers
the same calibration as a metadata animation match.

**Format calibration** (`content_profile.py`): the classifier was trained on
photographs, so drawn/CGI frames are not evidence of synthesis. For animation the
classifier is excluded (`mode="heuristic"`, `forgery_type="Animated_Medium"`) and
the frame score is capped at 0.30. For other creative formats (standup, comedy,
music, gaming, sports, tech), a model-only flag with clean frame heuristics is capped at
0.45 and labelled `Inconclusive` instead of `Diffusion_Generated`.

Frame verdict bands: `>= 0.65` synthetic, `>= 0.45` suspicious, `< 0.30` natural,
else inconclusive.

Overall score:

- model used: `0.55·mean(all frames) + 0.45·mean(top 5)`
- heuristic only: `0.60·mean(all frames) + 0.40·mean(top 3)`

`forgery_type` is `Real` below 0.35, otherwise `GAN_Artifact` when the mean FFT
anomaly exceeds 0.45, `Compression_Inconsistency` when the mean ELA exceeds 0.45,
`Diffusion_Generated` at a score of at least 0.55, else `Inconclusive`. The
heuristic score normalises the FFT and ELA terms against their own scales before
weighting them, and records `sharpness` alongside the other per-frame signals.

Each frame is recorded as a `FrameInspection` with every metric, the model
probability, a verdict, and human-readable reasons. These populate the report's
per-frame table.

**Neural Enhancement & Masks:** When neural weights are active or face crops are
detected (`credo/detectors/face_extractor.py`), facial boundary blending is evaluated,
and spatial manipulation difference masks are stored in `manipulation_mask_paths` for
visual inspection in the React dashboard.

### 4.2 Audio — `detectors/audio_detector.py`

Reads `native_audio_path` and, when that file is missing or empty, falls back to
the 16 kHz `conditioned_audio_path`. It normalizes by peak, computes an STFT, then:

- `upper_ratio` = power above 4 kHz / total power. Below `5e-4` the track is treated
  as low-passed (`cutoff_score = 0.95`, cutoff reported as 4.0 kHz).
- Otherwise `decay_ratio` = power in 6–7.8 kHz / power in 3.5–5.5 kHz.
  `decay_ratio < 0.04` yields `(0.04 − decay_ratio) · 25`, reported cutoff 6.0 kHz
  below 0.01 and 7.5 kHz otherwise; otherwise `cutoff_score = max(0, 0.15 − min(0.15, decay_ratio · 0.3))`.
- `flux_score` = `(1.2 − Var(normalized spectral flux)) / 1.2`, clipped to [0, 1].

`sample_rate_hz` and `nyquist_khz` are recorded with every measurement, so an
evaluation run can tell whether the track carried any bandwidth above the 7.8 kHz
band the rules score.

```
audio_fake_score = 0.6·cutoff_score + 0.4·flux_score
```

Guardrails: no readable audio → score `0.0` with an "inconclusive" note;
duration < 0.5 s, RMS < 1e-3, or > 75 % silence → the score is capped at `0.25`.
A native track below 32 kHz is a codec/resample limit, not a vocoder rolloff, so
the cutoff term is dropped (`Inconclusive_Bandlimited`); music/performance audio
scores flux only and is capped at 0.45 (`Inconclusive_NonSpeech`). When the
analysed window covers less than 50 % of the video, the score is capped at 0.45,
the voice-clone flag is withheld, and the vocoder type is
`Inconclusive_LowCoverage`.
When pretrained weights (`configs/weights/audio/mel_resnet.pth` and
`aasist.pth`) are loaded, their mean probability is blended into the spectral
score: `audio_fake_score = 0.5·spectral + 0.5·model`, and the blend is logged as
`Blended spectral score X with model probability Y to Z.` The blend only runs
when the cutoff term is usable (native rate at least 32 kHz and speech content).
The mode is `hybrid_model` with `model_id` `MelResNet34`, `AASIST` or
`MelResNet34+AASIST`; without usable weights the detector stays in
`mode="heuristic"`. AASIST uses a separately labelled waveform heuristic when
its weights are absent, and that heuristic is never reported as a model score.

`voice_clone_label` is `1` only when that **final** score exceeds 0.50 and the
cutoff term is usable, and `vocoder_type` is derived from the same final decision,
so the label can never contradict the score: `NeuralVocoder_Generic` when
flagged, `Inconclusive_LowCoverage` when the analysed window is too short,
`Inconclusive_Bandlimited` when the native rate is below 32 kHz,
`Inconclusive_NonSpeech` for music/performance audio, or
`Human_NaturalVocalTract` when not flagged. `MelResNet34Head` and
`AASISTWaveformHead` now set `available = False` (and record `error`) when their
weight files are missing or unreadable, so a random-head probability cannot enter
the blend.

### 4.3 Splice / A-V sync — `detectors/splice_detector.py`

Cuts: each frame is resized to 64×64 grayscale and compared with the previous frame
using a global SSIM implementation; `SSIM < 0.65` records a cut timestamp. Cut
frequency above one per second raises the anomaly:

```
cut_anomaly = 0.05 (no cuts) | 0.10 (normal rate) | min(1, 0.10 + (freq − 1)·0.45)
```

A/V offset: frame-to-frame mean absolute difference forms a motion series; the
absolute audio envelope is averaged into windows of `1/fps` seconds. The two
zero-normalized series are cross-correlated, and the best lag within ±1 second is
converted to `sync_offset_ms`.

```
sync_error_rate = 0.10                                  if |offset| <= one frame
                = min(1, 0.10 + (|offset| − frame_ms)/800) otherwise
combined        = 0.6·sync_error_rate + 0.4·cut_anomaly  (cut_anomaly alone if unmeasurable)
```

`sync_measurable` is `false` when sampling FPS < 2.0 or no audio/motion series can
be built; the report prints "not sampled (frames too sparse)". `ssim_drop_flag`
marks any cut at all — including legitimate editing — so it is a flag, not a
verdict. For standup, comedy, music, animation and other performance formats the
combined error is capped at 0.30 and `notes` records that the cuts are editorial.

### 4.4 Claim & intent — `detectors/claim_verifier.py` + `llm_client.py`

Inputs: transcript (or title if there is no speech), title/description, platform,
upload timestamp, duration, and the forensic summary produced by the three
detectors. The prompt asks for strict JSON:
`veracity_label`, `claim_confidence`, `reasoning_trace`, `retrieved_evidence`,
`matched_historical_events`. The verifier never invents citations: model-written evidence strings are
sanitised, and the offline rule client cites only the heuristic phrase it matched
(its neutral branch returns an empty list). Only attributed Fact Check and
Wikipedia results are presented as external sources.

Providers (`create_llm_client`):

| Provider | Behaviour |
|---|---|
| `ollama` | `POST {base_url}/api/generate`, `format=json`, temperature 0.2, bounded `num_predict`. `auto` prefers an installed `credo-forensic` tag, then the largest model that fits the hardware (GPU pick is unrestricted; CPU stays at or below 14B). A missing saved tag is replaced by an installed one; repeated-token aborts retry with a compact prompt and then a larger installed model. Unreachable daemon → `PipelineToolError` |
| `openai` / `custom_openai` | `/chat/completions` with `response_format=json_object`; requires a key |
| `anthropic` | `/v1/messages`, key required |
| `offline` (default fallback) | `RuleBasedClaimVerifier`: scam triggers (crypto giveaway, etc.), crisis-escalation triggers (military deployment, curfew, …), consumer-tech triggers, otherwise a neutral "supported" baseline. Every trace appends a caveat that offline rules cannot verify against live fact databases |

Retrieval has two independent, optional sources:

- **Fact Check Tools** (`FACT_CHECK_API_KEY`): `detectors/rag/fact_check_client.py`
  queries `claims:search` with the title and channel (not just the transcript) and
  prepends up to three ClaimReview matches. This runs for entertainment too; the old
  code skipped it as soon as it saw satire, which removed the only external source
  that could identify the series.
- **Wikipedia** (`WIKIPEDIA_LOOKUP_ENABLED`, default on): `knowledge.py` resolves the
  title and channel through the MediaWiki search + summary APIs, keeps at most two
  relevant pages, and supplies short snippets to the prompt and evidence trail as
  attributed tertiary context (`Wikipedia reference — <page>: … (<url>)`). It is
  never presented as a primary fact-check, and offline/rate-limited/ambiguous
  lookups return nothing without failing the scan.

A missing key, exhausted quota or unreachable API is logged and skipped, never
fatal. There is still **no persistent vector index**; CLIP/BGE alignment is computed on demand when the optional stack loads, and the claim model
never receives frame pixels — only the measured visual/audio/splice summary. Format
identification, not scene understanding, is what the source metadata supplies.

---

## 5. Level 3 — Fusion, explanation, reporting

### 5.1 Meta-learner

`fusion/meta_learner.py` prefers `configs/weights/fusion/meta_learner.json`
(`xgboost.Booster`). If that file is missing or fails to load or infer, it loads
the sibling `meta_learner_rf.pkl` and uses the Random Forest's positive-class
probability as the fake probability. If neither loads, the rule combiner is used.
Random Forest weights are unpickled, so `WEIGHTS_DIR` must only contain files this
project generated.

Feature order is fixed:

```
claim_confidence, visual_fake_score, audio_fake_score,
sync_error_rate, sync_offset_abs_ms, compression_rate
```

Inference from either backend returns `credibility = 1 − fake_probability`. The
meta-learner itself is skipped (rule combiner used) when audio coverage is below
50 % or neither splice signal was measurable, because its feature vector would
contain values the detectors did not measure. When it does run, two further
guards fall back to the rule combiner:

- **saturation**: `fake_probability < 0.05` or `> 0.95`
- **disagreement**: `|credibility − rule_score| > 0.25`

Any load or inference error also falls back. `last_used_model` records which path
produced the score and drives whether SHAP uses the tree explainer.

### 5.2 Rule combiner

`fusion/rule_combiner.py`, weights `claim 0.25`, `visual 0.30`, `audio 0.25`,
`splice 0.20`:

```
score = 0.25·claim_confidence
      + 0.30·(1 − visual_fake_score)
      + 0.25·(1 − audio_fake_score)
      + 0.20·(1 − sync_error_rate)
```

The combiner drops audio when coverage is below 50 %, drops splice when neither
cuts nor sync were measurable, and renormalises the remaining weights. If the
strongest measured anomaly (`max(1 − claim, visual, audio, sync)`) is `>= 0.85`,
the score is clamped to `0.39`. For animation and performance profiles the visual
term is excluded from that maximum, because stylised frames are expected.
Confidence is derived from the population standard deviation of the measured
agreement signals and bounded to `[0.10, 0.98]`. When the meta-learner is used,
this confidence value is still the one reported.

`claim_confidence` means confidence in **credibility**, not confidence in the
model's own label. A `Refuted` verdict is therefore treated as a claim signal of at
most 0.20 and its reported confidence is capped at 0.35; otherwise providers that
return "Refuted, 0.95" would raise the score. Format-aware weights are used when a
profile is available:

| Format | claim | visual | audio | splice |
|---|---|---|---|---|
| Animation / cartoon | 0.50 | 0.10 | 0.20 | 0.20 |
| Standup / comedy / satire / film / music / performance | 0.45 | 0.15 | 0.20 | 0.20 |
| Compressed platform (TikTok, Instagram, X, or bitrate < 1,500 kbps) | 0.32 | 0.18 | 0.30 | 0.20 |
| General / news | 0.25 | 0.30 | 0.25 | 0.20 |

The compressed-platform profile applies when no creative profile matched and the
source is TikTok/Instagram/X or reports a `bitrate_kbps` below 1,500. Re-encoding on
those platforms degrades audio and text more than the visual signal, so the audio
and claim weights rise.

For animation and performance, the strong-signal clamp considers only synthetic
audio and a refuted claim, because stylised frames and editorial cuts are expected
for the medium.

### 5.3 Explanation

`fusion/explainer.py` maps the six features onto four report keys:
`visual_artifacts`, `audio_voice_cloning`, `claim_context_mismatch`,
`temporal_cut_or_desync`. TreeSHAP is used only when the booster produced the
score; otherwise a fixed linear attribution is computed. Positive values push
toward manipulated.

### 5.4 Scorecard and reports

`reporting/scorecard.py` assembles `TrustScoreCard` and writes
`reports/report_<video_id>.json` and `.md`. Evidence items are emitted when:

- `claim_confidence < 0.50` (or when the claim is entertainment, shown as authentic)
- `visual_fake_score > 0.50` or any frame scored `>= 0.50`, except animation, which
  emits a format-calibration note instead of a synthesis claim
- `audio_fake_score > 0.50`
- a cut was flagged or `sync_error_rate > 0.40`, except for creative/performance
  formats (animation, standup, comedy, satire, film, music, dance, trailer) where
  cuts are editorial
- a Wikipedia reference was attached, and the source identity is recorded for
  creative formats

The Markdown report contains the summary table, SHAP table, evidence trail,
detector breakdown, **§5 per-frame visual inspection** (all inspected frames with
model AI %, heuristic, FFT, ELA, HF ratio, verdict, plus the three strongest frame
reasons), and **§6 audio measurement detail**.

### 5.5 Report history

Every run gets a `run_id` (`%Y%m%dT%H%M%S%fZ`) and is archived as
`reports/history/report_<video_id>__<run_id>.json` and `.md`. The canonical
`reports/report_<video_id>.json|.md` files are atomically rewritten to hold the
newest run, so existing readers and globs keep working; writes use a temp file plus
`os.replace`, so a crash cannot leave half a report. Deleting one audit removes its
whole run history, and clearing the cache removes `reports/history` too.
`GET /api/v1/reports/{video_id}/versions` lists runs newest first, and
`GET /api/v1/reports/{video_id}` (and `/markdown`) accept `?run_id=` to read an
older run. Run ids must match `[0-9A-Za-z_-]{4,64}`; anything else is `400`.

---

## 6. Orchestration, concurrency, cancellation

- Detector parallelism uses threads because the work is numpy/SciPy/Pillow bound.
- The claim verifier runs after them, not in the pool, because it needs their
  output.
- `ScanCancelledException` is raised at checkpoints. The job manager marks the job
  `cancelled`; the orchestrator re-raises rather than reporting it as a pipeline
  failure.
- Exceptions at any level are logged, reported to the progress callback with
  `stage="failed"`, and re-raised. There is no partial scorecard.

---

## 7. Configuration and persisted state

Environment settings come from `credo/config.py` (`pydantic-settings`, `.env`).
At import time the module applies persisted overrides from `data/settings/`:

| File | Written by | Applies to |
|---|---|---|
| `media.json` | `POST /settings/media` | `frame_sample_count` |
| `transcription.json` | `POST/PUT /settings/transcription` | ASR enabled/provider/model/language/task/fallback plus `duration_mode` (`capped`, `smart_sample`, `full`) and `max_duration_seconds` |
| `translation.json` | `POST/PUT /settings/translation` | translation enabled/provider/languages/fallback |
| `model_tasks.json` | `POST /settings/models/tasks` | per-task primary and fallback model routing |
| `ingestion.json` | `POST/PUT /settings/ingestion` | `max_video_duration_seconds`, `max_download_size_mb` for remote URLs |
| `llm.json` | `POST /settings/llm` | provider, model, base URL |
| `secrets.json` | `PUT/DELETE /settings/secrets/{name}` | saved provider credentials (mode `0600`; values are never returned by the API) |
| `tools.json` | FFmpeg settings/installer | `ffmpeg_path` |
| `tool_health.json` | pipeline stages | run history per tool |

Provider precedence: a key saved from the dashboard overrides `.env` for the running
process; deleting it restores the value the process started with. `LLM_PROVIDERS`
accepted by the API are `ollama`, `offline`, `openai`, `anthropic` and
`custom_openai` (the dashboard exposes the first four).

`POST /api/v1/settings/reset` deletes the seven non-secret override files above
(`secrets.json` and `tool_health.json` are not in the list), restores the
environment baseline in memory and re-runs FFmpeg discovery. Appearance, voice,
reports, content-lake history and saved credentials are untouched.

Writes use a temp file plus `os.replace`, so a crash cannot leave partial JSON.
Corrupt files are logged and ignored.

Each job snapshots transcription configuration at creation
(`snapshot_transcription_config`) and the LLM choice in `VerificationJob`, so
changing settings mid-scan does not alter a running job.

---

## 8. Observability

- **Tool health** (`utils/tool_health.py`): every stage records success/failure for
  `ffmpeg`, `ffprobe`, `ytdlp`, `whisper`, `llm`, `cv_forensics`. The registry keeps
  the last 20 events per tool and is exposed at `/api/v1/system/tools`.
- **Log buffer** (`utils/log_buffer.py`): a 2000-record ring buffer with level,
  logger, thread, and traceback, exposed read-only at `/api/v1/system/logs`.
- **Progress**: SSE events for async jobs; the UI falls back to 2.5 s polling if the
  stream drops.

---

## 9. API and job lifecycle

FastAPI exposes synchronous analysis, asynchronous jobs, uploads, report
management (including run history), settings (including restore-defaults), tool
telemetry, hardware telemetry, Hugging Face model management, neural-weight
integrity/provisioning, dependency updates, and Ollama control. The full table is in
[deployment_guide.md](deployment_guide.md#5-http-api-reference).

A job moves through `queued → running → completed | failed | cancelled`. Jobs live
in memory only (`JobManager.jobs`) and run on a `ThreadPoolExecutor(max_workers=3)`.
Restarting the backend clears them; reports on disk survive.

---

## 10. Failure handling

| Scenario | Actual behaviour |
|---|---|
| FFmpeg missing | `PipelineToolError("ffmpeg")` at the first extraction; message points to Settings → Tools → Media Demuxing |
| Local file missing / unreadable | `PipelineToolError("ingestion")` or `("ffprobe")` before any analysis |
| Download fails or yields no file | `PipelineToolError("yt-dlp")`; no cached artifacts are reused unless the id was pinned |
| No audio stream | Audio extraction fails the scan; it does not continue with silence |
| ASR model unavailable / times out | Fallback per settings; without a usable fallback the scan fails with the primary error text |
| No speech detected (music only) | Empty transcript, `transcript_source="none"`; claim verifier falls back to the title, audio detector reports inconclusive |
| VTT subtitles present | Used ahead of ASR regardless of the provider setting |
| Ollama unreachable / no models / repeat loop | `PipelineToolError` with a concrete remedy; no fabricated verdict |
| Missing OpenAI/Anthropic key | `PipelineToolError` naming the provider |
| Meta-learner weights missing or unusable | Rule combiner, logged at warning level |
| Meta-learner saturated or disagreeing | Rule combiner, `last_used_model=false` |
| `torch`/`transformers` absent | Visual detector runs heuristics and labels the mode |
| Frame sampling too sparse for sync | `sync_measurable=false`; splice score uses cut anomaly only |
| Report directory unwritable | Exception propagates; job marked `failed` |

The deliberate rule behind all of this: **Credo never invents media.** Earlier
versions wrote synthetic frames and tone buffers when FFmpeg failed, which produced
confident reports about content that was never analysed. `credo/errors.py` codifies
the replacement behaviour.

---

## 11. Security and operational state

- Optional JWT authentication and API key validation (`X-API-Key`) with Role-Based
  Access Control (Admin, Analyst, Viewer) backed by `credo/api/auth.py` and persistent
  relational database schemas (`credo/api/database.py`). CORS is restricted to
  `CORS_ALLOW_ORIGINS` (default: the Vite dev server on port 5173), and `/api/v1/*`
  is rate limited per client IP by `RATE_LIMIT_REQUESTS` /
  `RATE_LIMIT_WINDOW_SECONDS` (default 240 per 60 s; `0` disables). The limiter is
  in-process and keyed on the socket peer, so behind a proxy every client shares one
  bucket, and an open event stream counts as one request. A rejected request gets
  `429` with `Retry-After`. Do not expose the API to the public internet as-is.
- `yt-dlp` and `ffmpeg` run as subprocesses with timeouts (yt-dlp via its own
  settings, FFmpeg 20–60 s per operation) but not in a sandbox or as a separate
  user.
- Uploads are stored under `content_lake/uploads` with a UUID prefix; the original
  filename is preserved inside that name.
- Data retention is enforced by `credo/utils/retention.py`. A daemon thread sweeps
  every hour and deletes raw media, frames, audio and spectrograms from `vid_*`
  folders older than `DATA_RETENTION_HOURS` (default 72), while `metadata.json`,
  `transcript.json` and `reports/` are kept so a stored audit stays readable.
  A folder's age is its newest media file, so a scan that is writing frames is
  never pruned mid-run. `0` disables the sweep, and `uploads/` is never swept.
  The last sweep is reported under `retention` in `/api/v1/system/status`.

---

## 12. Implemented vs. designed

| Area | Designed (docs/configs) | In the code today | Operational Status |
|---|---|---|---|
| Frame enhancement | Real-ESRGAN super-resolution | `super_resolve_frames` exists in `media_splitter.py`, but nothing calls it | Not wired |
| Audio isolation | Demucs / harmonic source separation | `separate_speech_sources` is called from `pipeline.py` and writes `vocals.wav` / `background.wav` when separation succeeds | Wired (best-effort) |
| Transcript alignment | WhisperX + wav2vec2 forced alignment | `align_transcript_with_whisperx` exists in `transcriber.py`, but nothing calls it | Not wired |
| Claim retrieval | BGE/CLIP embeddings, Fact Check RAG | `multimodal_embeddings.py` (BGE + CLIP) + Google Fact Check Tools ClaimReview | Operational |
| Translation | Multilingual translation | `preprocessing/translator.py` with IndicTrans2 INT8 on-device for Indic languages and Google (zero-config or Cloud API) for other languages and as fallback | Wired |
| Visual model | ViT + EfficientNet ensemble, mask output | HF image classifier plus a local FaceForensics++ RF, ELA spatial masks and face alignment; ViT/EfficientNet modules are not called | Partially wired |
| Audio model | AASIST / Mel-ResNet34 | Mel-ResNet34 (`mel_resnet.pth`) + AASIST head (`aasist.pth`) + STFT | Wired; trained on measured In-the-Wild audio |
| Splice model | Temporal ResNet / SyncNet | SSIM cuts + envelope cross-correlation are used; SyncNet weights exist but are not called | Partially wired |
| Fusion | Trainable meta-learner on labeled folds | Binary XGBoost (`meta_learner.json`) is wired; taxonomy and calibrator are trained but never loaded | Partially wired |
| Workers | Celery + Redis | In-process thread pool only; the Celery app and task exist but nothing dispatches them | Not wired |
| Storage & Auth | Persistent DB, Auth & Object Storage | Modules exist; no route enforces auth and the API never opens the database | Not wired |
| Detector training | Per-detector training loops | 9 dedicated trainers in `scripts/` (including the Ollama/Hugging Face forensic-LLM fine-tuners) + the 5k bootstrap generator (`build_roadmap_datasets_5k.py`) + measured audio/visual preparation (`prepare_audio_dataset.py`, `prepare_visual_dataset.py`) | Completed |

Trained weights are present for the audio heads, SyncNet, the binary and taxonomy classifiers, the platform calibrator and the local visual RF. The binary meta-learner, the optional audio heads and the local visual RF are read by the running pipeline; the taxonomy, calibrator, SyncNet and the ViT/EfficientNet heads are not. The fusion, taxonomy, calibrator and SyncNet metrics come from the generated 5,000-sample suite and are not field accuracy. The audio and visual heads are trained on measured In-the-Wild and FaceForensics++ data, but the fused pipeline still has no held-out field benchmark. See [ROADMAP.md §0](../ROADMAP.md#0-verification-audit-8-november-2026).
