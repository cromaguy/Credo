# Credo Dataset Preparation Guide

Credo ships two dataset builders:

1. **`scripts/generate_dataset_from_links.py`** — downloads social media clips (or
   accepts local files), runs the real preprocessing and detector stack, and writes
   the resulting features into five split directories. This is the only generator
   that produces media-derived training data.
2. **`scripts/generate_splice_dataset.py`** — writes a *simulated* splice manifest
   with random labels. It does not touch media files. Use it for pipeline
   plumbing tests, not as a real training set.

This document describes the exact files and columns these scripts emit. Where a
field looks like it should hold a deep embedding but does not, that is stated
explicitly.

---

## 1. Output layout

Both the CLI (`credo dataset build`) and the script default `--output-dir` to
`./data`:

```
data/
├── content_lake/                       # downloaded/copied media and derived artifacts
│   └── vid_<12 hex>/
│       ├── raw_video.mp4
│       ├── metadata.json
│       ├── transcript.json
│       ├── frames/frame_0001.png …
│       └── audio/speech_conditioned_16k.wav, mel_spectrogram.npy/.png
└── processed/
    ├── claim_verifier/
    │   └── claims.jsonl
    ├── visual_detector/
    │   ├── frames/<video_id>_f000.png …
    │   ├── masks/                      # created, left empty
    │   └── metadata.csv
    ├── audio_detector/
    │   ├── wavs/<video_id>.wav
    │   ├── spectrograms/<video_id>_mel.npy
    │   └── labels.csv
    ├── splice_detector/
    │   ├── sequences/                  # created, left empty
    │   └── dataset_manifest.jsonl
    └── meta_learner/
        └── meta_learner_train.csv
```

Directories are created up front; `masks/` and `sequences/` exist because the
intended detectors consume them, but the current generators do not write into them.

---

## 2. Labels

`process_url(url, ground_truth_label=...)`:

- If a label is supplied (`--label` on the CLI, second CSV column, or the Python
  argument), it is used verbatim.
- Otherwise a **pseudo-label** is inferred:

```python
is_fake = (
    visual.visual_fake_score > 0.50
    or audio.audio_fake_score  > 0.50
    or claim.claim_confidence  < 0.40
    or splice.ssim_drop_flag
)
label = 1 if is_fake else 0
```

Pseudo-labels reflect the current heuristics, so training on them teaches the
meta-learner to reproduce those heuristics. Prefer supplied labels when you have
them. The inference is also brittle: any detected cut sets `ssim_drop_flag`, which
includes ordinary editing.

---

## 3. Claim & intent split

`processed/claim_verifier/claims.jsonl` — one JSON object per processed video,
appended:

```json
{
  "sample_id": "claim_vid_07c5fccbeb1e",
  "claim_text": "transcript text, or the title when there is no speech",
  "media_context": [-0.2449, 0.469, 0.7206, -0.45, -0.0884],
  "retrieved_evidence": ["…"],
  "veracity_label": "Supported",
  "reasoning_trace": "…"
}
```

| Field | Type | Reality |
|---|---|---|
| `sample_id` | string | `claim_<video_id>` |
| `claim_text` | string | `full_transcript_text`, falling back to the title, then `"Uncaptioned reel"` |
| `media_context` | float[5] | **Not a CLIP embedding.** Each entry is a detector score minus 0.5 (`visual_fake_score`, `audio_fake_score`, `sync_error_rate`, `claim_confidence`, `compression_rate`), L2-normalized to unit length (left unnormalized if the norm is ~0) |
| `retrieved_evidence` | string[] | Whatever the LLM or rule engine returned; no retrieval index is involved |
| `veracity_label` | string | `Supported`, `Refuted`, `Unrelated` from the claim verifier |
| `reasoning_trace` | string | Model or rule explanation, including the measured-signal summary |

Consumers that expect 512/768-dimensional CLIP vectors must be adapted; this file
cannot train a retrieval model as-is.

---

## 4. Visual split

`processed/visual_detector/frames/` receives a copy of every sampled frame, named
`<video_id>_f<000>.png`. PNG dimensions are whatever FFmpeg produced; frames are
**not** resized or super-resolved.

`processed/visual_detector/metadata.csv` columns:

| Column | Type | Content |
|---|---|---|
| `frame_id` | string | `<video_id>_f<index>` |
| `frame_tensor_path` | string | Path relative to the output root |
| `manipulation_mask_path` | string | Always empty — no masks are produced |
| `forgery_type` | string | Video-level detector verdict (`Real`, `FaceSwap`, `Diffusion_Generated`, `GAN_Artifact`) copied onto every frame |
| `compression_rate` | float | Video-level ELA-derived rate (0–1) |

Consequence: labels are per-video, not per-frame. To train a frame classifier you
need an external frame-level dataset (DFDC, FakeAVCeleb, etc.) and a loader that
reads those annotations; Credo does not provide one.

---

## 5. Audio split

`processed/audio_detector/wavs/<video_id>.wav` is the conditioned 16 kHz mono
speech track (first 180 s). `spectrograms/<video_id>_mel.npy` is the log-power STFT
array (`n_fft=1024`, `hop=512`) — **not** a 128-band mel filterbank, despite the
filename.

`processed/audio_detector/labels.csv`:

| Column | Type | Content |
|---|---|---|
| `sample_id` | string | `audio_<video_id>` |
| `audio_waveform` | string | Relative WAV path |
| `mel_spectrogram` | string | Relative `.npy` path |
| `voice_clone_label` | 0/1 | `1` when `audio_fake_score > 0.50` |
| `vocoder_type` | string | `NeuralVocoder_HiFiGAN`, `ElevenLabs_Synthetic`, or `Human_NaturalVocalTract` |

These are heuristic labels produced by the same cutoff/flux rules the detector
uses.

---

## 6. Splice split

`processed/splice_detector/dataset_manifest.jsonl`, one object per video:

```json
{
  "sequence_id": "splice_vid_07c5fccbeb1e",
  "frame_sequence": ["data/content_lake/vid_.../frames/frame_0001.png", "…"],
  "audio_sequence": "data/content_lake/vid_.../audio/speech_conditioned_16k.wav",
  "ssim_drop_flag": false,
  "sync_offset_ms": 0,
  "is_spliced": false
}
```

`is_spliced` is `ssim_drop_flag or |sync_offset_ms| > 100`. `audio_sequence` is an
empty string when no audio was extracted.

### Simulated manifest generator

```bash
python scripts/generate_splice_dataset.py \
  --output-dir ./data/processed/splice_detector \
  --num-samples 50 \
  --window-size 30
```

It writes a manifest of random records (`is_spliced` ~50 %, `ssim_drop_flag` and
`sync_offset_ms` set independently) and references frame/audio paths that do **not**
exist. There is no `--input-dir`, no frame dropping, no audio offsetting, and no
cross-scene injection. It is a shape/fixture generator for tests and for exercising
training code paths.

Real splice training requires either labelled splice datasets or an augmentation
step you write yourself (drop frames, re-encode, shift the audio track) applied to
genuine footage.

---

## 7. Fusion split

`processed/meta_learner/meta_learner_train.csv` — the only split the shipped
training script consumes:

| Column | Type | Source |
|---|---|---|
| `claim_confidence` | float 0–1 | Claim verifier (higher = more credible) |
| `visual_fake_score` | float 0–1 | Visual detector |
| `audio_fake_score` | float 0–1 | Audio detector |
| `sync_error_rate` | float 0–1 | Splice detector (combined) |
| `sync_offset_abs_ms` | float | Absolute A/V offset in milliseconds |
| `compression_rate` | float 0–1 | Visual detector |
| `platform_source` | string | `youtube`, `instagram`, `tiktok`, `x`, `unknown` |
| `final_target_label` | int | 0 authentic, 1 manipulated (supplied or inferred) |

The first six columns are exactly the feature order `MetaLearner` expects.
`platform_source` is written for analysis but not used by the model.

---

## 8. Building a dataset from links

### Input file

One entry per line; comma-separated, first field is the URL, an all-digit second
field is the label. Blank lines and lines starting with `#` are skipped.

```csv
# urls.csv
https://www.youtube.com/shorts/VIDEO_ID,1
https://www.instagram.com/reel/ABC,0
https://www.tiktok.com/@user/video/123
```

The third line gets a pseudo-label.

```bash
python scripts/generate_dataset_from_links.py --links-file urls.csv --output-dir ./data
# or
credo dataset build --links-file urls.csv --output-dir ./data
```

### Single source

```bash
python scripts/generate_dataset_from_links.py --url "https://youtu.be/VIDEO_ID" --label 1 -o ./data
credo dataset build --url "https://youtu.be/VIDEO_ID" --label 1 -o ./data
```

### Behaviour and caveats

- Each source runs the full ingestion → preprocessing → detector stack, so a
  dataset build has the same requirements as an analysis: FFmpeg, and a working
  ASR path unless metadata transcripts are acceptable.
- In the links-file path, per-source failures are caught, logged
  (`Failed to process <url>: …`), and skipped; the script reports how many
  succeeded, not how many failed. A single `--url` run raises instead.
- A clip with no audio stream fails preprocessing rather than contributing an
  empty audio row.
- Rows are appended; re-running the same URL adds duplicate rows. Deduplicate on
  `sample_id` / `frame_id` / `sequence_id` before training.
- There is no train/validation/test split and no balancing. Do that downstream
  (see the training guide).

---

## 9. External benchmarks referenced by the design

The architecture borrows its intended detector training data from:

| Component | Datasets named in the design |
|---|---|
| Claim verification | NewsCLIPpings, RW-Post |
| Visual forgery | DFDC, FakeAVCeleb, Mega-MMDF |
| Audio forgery | ASVspoof 2021, FakeAVCeleb audio splits |

None of these are downloaded, parsed, or referenced by code in this repository.
If you add detector training, you also need to add the loaders and the license
review for each dataset.
