# Credo System Architecture Specification

This document details the architectural design, inter-module data contracts, failure-mode mitigation, and operational workflow of the Credo platform.

---

## 1. High-Level Architectural Flow

Credo transforms raw, untrusted social media video streams into structured forensic assessments and explainable credibility scorecards. The platform employs a four-level hierarchical processing pattern:

```mermaid
flowchart TD
    URL[Social Media Reel / Video URL] --> L0[Level 0: Multimodal Ingestion Broker]
    L0 --> Lake[(Content Lake: Raw Bytes & JSON Metadata)]
    
    Lake --> L1[Level 1: Intelligent Preprocessing & Feature Engineering]
    
    subgraph L1_Internal [Level 1 Pipeline]
        Enhance[Real-ESRGAN Frame Enhancement]
        Denoise[Auditory Denoising & Purifier]
        SplitFrames[Timestamped Frame Splitter]
        SplitAudio[Conditioned 16kHz WAV Splitter]
        ParseMeta[Metadata & Context Parser]
        Whisper[WhisperX Forced Alignment]
        Mel[Mel-Spectrogram Visualizer]
    end
    
    L1 --> L1_Internal
    L1_Internal --> ExtractedFeatures[(Conditioned Features & Artifacts)]
    
    ExtractedFeatures --> L2[Level 2: Multimodal Verification Network]
    
    subgraph L2_Detectors [Parallel Detectors]
        D1[Claim & Intent Verifier\nRAG + CLIP]
        D2[Visual Forgeries Detector\nViT / EfficientNet]
        D3[Audio Forgeries Detector\nVocoder & Voice Clone]
        D4[Temporal & Spatial Splice Detector\nSSIM & A/V Sync]
    end
    
    L2 --> L2_Detectors
    
    D1 --> L3[Level 3: Synthesis & Reporting]
    D2 --> L3
    D3 --> L3
    D4 --> L3
    
    subgraph L3_Internal [Level 3 Engine]
        Fusion[Enhanced Meta-Learner\nXGBoost / Random Forest]
        RuleFallback[Weighted Rule Combiner]
        SHAP[SHAP Multimodal Explainability]
        Scorecard[Trust Score Card & Evidence Trail]
    end
    
    L3 --> L3_Internal
    Scorecard --> OutputReport[Final Forensics Report JSON / Markdown / Web UI]
```

---

## 2. Level 0: Multimodal Ingestion Broker

Social media platforms (YouTube Shorts, Instagram Reels, TikTok, X) implement aggressive anti-scraping policies and proprietary metadata wrappers. The Ingestion Broker acts as an abstraction gateway.

### Components
1. **YouTube Meta-API Adapter**:
   - Queries the official YouTube Data API v3 for verified channel upload metadata, engagement statistics, tags, localized titles, and content category.
   - Extracts platform-verified upload timestamps to counter timestamp spoofing.
2. **Multi-Platform Extractor (`yt-dlp` Subprocess Gateway)**:
   - Operates as a fallback extractor for cross-platform reels (Instagram, TikTok, X, Facebook).
   - Downloads the highest available stream bitrate without re-encoding to preserve native compression artifacts.
3. **Content Lake**:
   - Directory structure partitioned by `video_id`:
     ```
     content_lake/
     └── {video_id}/
         ├── raw_video.mp4
         ├── metadata.json
         └── ingestion_manifest.json
     ```

### Data Contract: `IngestionResult`
```json
{
  "video_id": "yt_dQw4w9WgXcQ",
  "source_url": "https://www.youtube.com/shorts/dQw4w9WgXcQ",
  "platform": "youtube",
  "local_video_path": "/var/credo/content_lake/yt_dQw4w9WgXcQ/raw_video.mp4",
  "title": "Protest near Delhi Border, March 2026",
  "description": "Footage showing confrontation...",
  "upload_timestamp": "2026-03-12T14:32:00Z",
  "uploader_channel_id": "UC1234567890",
  "duration_seconds": 45.2,
  "resolution": "1080x1920",
  "fps": 30.0,
  "video_codec": "h264",
  "audio_codec": "aac"
}
```

---

## 3. Level 1: Intelligent Preprocessing & Feature Engineering

Social media video codecs apply lossy compression, spatial downsampling, and temporal chroma subsampling. Level 1 repairs high-frequency information and standardizes multimodal inputs.

### Preprocessing Pipelines

#### 1. Frame Enhancement (Real-ESRGAN)
- **Problem**: Social media downscales video to 720p or 480p with heavy macroblocking, obscuring deepfake boundary seams.
- **Action**: Applies a blind super-resolution GAN (Real-ESRGAN) defensively to reconstruct high-frequency edge gradients without altering semantic content.
- **Output**: 3x224x224 and high-resolution frame tensors.

#### 2. Auditory Denoising & Purifier
- **Problem**: Protest recordings are characterized by background noise (shouting, megaphones, wind, sirens) that masks synthetic voice vocoder anomalies.
- **Action**: Implements source separation (Demucs / deep spectral filtering) to isolate foreground speech tracks from ambient acoustic clutter.
- **Output**: 16kHz mono WAV speech stream (`speech_isolated.wav`).

#### 3. Temporal Frame Splitter
- Samples frames at uniform keyframe intervals and adaptive scene-change thresholds.
- Outputs timestamped frame metadata and indexed PNG assets.

#### 4. WhisperX Transcript Engine
- Executes automatic speech recognition using Whisper-large-v3.
- Runs forced phone/word alignment (wav2vec2 alignment model) to assign strict millisecond start/end timestamps to every token.
- **Output**: `transcript_aligned.json` with word-level intervals.

#### 5. Mel-Spectrogram Visualizer
- Computes Short-Time Fourier Transforms (STFT) with 128 mel-filterbanks over 25ms windows with 10ms hops.
- Generates 2D frequency representations for the audio forgery detector.

---

## 4. Level 2: Multimodal Verification Network (Parallel Detectors)

Level 2 deploys four specialized models operating in parallel to evaluate orthogonal manipulation dimensions.

```
                      [ Extracted Multimodal Pool ]
                                    │
       ┌────────────────┬───────────┴───────────┬────────────────┐
       ▼                ▼                       ▼                ▼
┌──────────────┐ ┌──────────────┐       ┌──────────────┐ ┌──────────────┐
│  Detector 1  │ │  Detector 2  │       │  Detector 3  │ │  Detector 4  │
│ Claim/Intent │ │Visual Forgery│       │Audio Forgery │ │ Splice & Sync│
└──────┬───────┘ └──────┬───────┘       └──────┬───────┘ └──────┬───────┘
       │                │                       │                │
       ▼                ▼                       ▼                ▼
[Claim Evidence] [Pixel Heatmaps]       [Voice Scores]   [Cut Log & Sync]
```

### Detector 1: Claim & Intent Verifier
- **Forensic Target**: Contextual mismatches, out-of-context re-uploading, and historical recycling (e.g., claiming an older demonstration occurred yesterday in Delhi).
- **Architecture**:
  - **Local LLM Engine (Ollama)**: Integrates directly with local models (`llama3`, `mistral`, `qwen2.5`, `phi3`) over HTTP REST (`http://localhost:11434/api/generate`) with strict JSON schema enforcement.
  - **Cloud LLM Adapters**: Modular architecture supporting OpenAI (GPT-4o) and Anthropic (Claude 3.5 Sonnet) when API keys are configured.
  - **Zero-Cost Heuristic Fallback**: Evaluates crisis escalation triggers and protest mismatch patterns when local LLM daemons are offline.
  - **Multimodal Visual Context**: Embeds keyframe context alongside transcribed speech claims.
- **Output Metrics**:
  - `claim_confidence`: Veracity likelihood (0.0 = completely refuted / mismatched context, 1.0 = fully verified).
  - `veracity_label`: Categorical verification (`Supported`, `Refuted`, `Unrelated`).
  - `retrieved_evidence`: Citations of conflicting or verifying sources.
  - `reasoning_trace`: Step-by-step natural language explanation.

### Detector 2: Visual Forgeries Detector
- **Forensic Target**: AI-generated frames (Stable Diffusion, Midjourney, Sora) and facial manipulation (FaceSwap, DeepFaceLab, LivePortrait).
- **Algorithms**:
  - **2D Fast Fourier Transform (FFT) Analysis**: Computes the radial frequency power spectrum of grayscale frames. Detects periodic spikes and anomalous high-frequency energy caused by GAN deconvolution checkerboard grids and diffusion upsamplers.
  - **Error Level Analysis (ELA)**: Computes the pixel differential between the input frame and a standardized re-compressed JPEG frame (quality 90) to expose spliced regions and composite boundary seams.
  - **Laplacian Edge Variance**: Quantifies boundary sharpness and blur discrepancies between foreground subjects and ambient backgrounds.
- **Output Metrics**:
  - `visual_fake_score`: Probability of synthetic origin (0.0 = authentic, 1.0 = synthetic).
  - `forgery_type`: Classification (`Real`, `FaceSwap`, `Diffusion_Generated`, `GAN_Artifact`).
  - `compression_rate`: Estimated platform downscaling and compression degradation rate.

### Detector 3: Audio Forgeries Detector
- **Forensic Target**: Algorithmic voice cloning, neural text-to-speech (TTS), and audio splicing.
- **Algorithms**:
  - **STFT High-Frequency Rolloff / Vocoder Cutoff Analysis**: Neural vocoders (HiFi-GAN, WaveGlow, ElevenLabs) often display unnatural lowpass cutoffs at $8.0\text{ kHz}$ to $12.0\text{ kHz}$. Credo calculates the high-to-total spectral energy ratio to flag artificial vocoders.
  - **Spectral Flux Dynamics**: Computes frame-to-frame Euclidean distance across frequency bins to distinguish repetitive, flat synthetic voice transitions from the chaotic acoustic dynamics of human vocal cords in protest crowds.
- **Output Metrics**:
  - `audio_fake_score`: Probability of algorithmic synthesis (0.0 = human voice, 1.0 = clone/synthetic).
  - `voice_clone_label`: Binary classification (`0` = natural speech, `1` = synthesized voice).
  - `vocoder_type`: Detected vocoder class (`NeuralVocoder_HiFiGAN`, `ElevenLabs_Synthetic`, or `Human_NaturalVocalTract`).
  - `spectral_anomaly_frequency_khz`: Detected vocoder cutoff frequency.

### Detector 4: Temporal & Spatial Splice Detector
- **Forensic Target**: Selective video cutting, temporal insertions, maliciously removed frames, and mismatched dubbing.
- **Algorithms**:
  - **Frame-to-Frame Structural Similarity (SSIM)**: Compares consecutive video frames. Sudden structural similarity drops ($\text{SSIM} < 0.65$) indicate hidden cuts, scene splices, or deleted frames.
  - **Audio-Visual Envelope Cross-Correlation**: Compares the temporal amplitude envelope of conditioned speech audio against visual frame motion energy to measure lip-sync lag and dubbing drift (`sync_offset_ms`).
- **Output Metrics**:
  - `sync_error_rate`: Cross-modal drift score.
  - `sync_offset_ms`: Millisecond offset between audio and visual speech.
  - `ssim_drop_flag`: Boolean flag indicating anomalous visual cuts.
  - `cut_timestamps_seconds`: List of identified cut and splice timestamps.

---

## 5. Level 3: Synthesis & Reporting

### Enhanced Meta-Learner (XGBoost / Random Forest)
Rather than relying on naive weighted averages, Level 3 trains an ensemble classifier on historical evaluation vectors:

$$\mathbf{x} = [\text{claim\_score}, \text{visual\_score}, \text{audio\_score}, \text{sync\_error}, \text{platform\_enc}, \text{compression\_rate}]$$

- **Objective**: Learn platform-specific weighting curves. For example, on platforms with extreme visual compression (e.g., TikTok / WhatsApp forwards), visual artifacts are noisier; the meta-learner dynamically upweights audio vocoder features and RAG claim context.
- **Fallback**: If model weights are missing or cold-starting, a deterministic `WeightedRuleCombiner` handles evaluation with calibrated confidence bands.

### Multimodal Explainability (SHAP)
- Computes TreeSHAP feature attributions on the meta-learner output.
- Breaks down how each forensic modality pushed the score toward "Credible" or "Manipulated".
- Exposes marginal contribution percentages directly on the Trust Score Card.

### Trust Score Card Schema
```json
{
  "video_id": "yt_dQw4w9WgXcQ",
  "credibility_score": 0.18,
  "verdict": "HIGH_RISK_MANIPULATED",
  "confidence_level": 0.94,
  "shap_attributions": {
    "audio_fake_score": 0.42,
    "visual_fake_score": 0.28,
    "sync_error_rate": 0.16,
    "claim_confidence": -0.08
  },
  "detector_breakdown": {
    "claim_verifier": {
      "score": 0.85,
      "flag": "CONTEXT_MISMATCH",
      "summary": "Visuals originate from 2021 protest, text claims current Delhi event."
    },
    "visual_detector": {
      "score": 0.72,
      "forgery_type": "FaceSwap",
      "altered_frames_ratio": 0.38
    },
    "audio_detector": {
      "score": 0.96,
      "voice_cloned": true,
      "vocoder_signatures": ["ElevenLabs-V2-artifact"]
    },
    "splice_detector": {
      "sync_offset_ms": 280,
      "cuts_detected": 4
    }
  },
  "evidence_trail": [
    {
      "timestamp_start": 4.2,
      "timestamp_end": 7.8,
      "modality": "audio",
      "finding": "Spectral discontinuity consistent with neural speech synthesis."
    },
    {
      "timestamp_start": 12.0,
      "timestamp_end": 14.5,
      "modality": "visual",
      "finding": "Face boundary blending artifact detected."
    }
  ]
}
```

---

## 6. Error Handling & Edge-Case Resilience

| Failure Scenario | Impact | Mitigation Strategy |
|---|---|---|
| Ingestion URL 404 / Private | Media unreachable | Multi-platform fallback extractor; surface explicit error code to caller. |
| Zero Speech Detected (BGM only) | Audio Detector / WhisperX cannot transcribe | Audio Detector falls back to background music audio fingerprinting; Claim Verifier relies purely on video metadata and visual OCR. |
| Severe Platform Compression | Visual detector false positives | Real-ESRGAN super-resolution preprocessing step; feature normalizer conditioned on detected platform bitrate. |
| Non-English Regional Dialects | Whisper ASR transcription errors | WhisperX multilingual model with language auto-detection (Hindi, Punjabi, Bengali, etc.). |
| Fact-Checking API Unavailable | RAG retrieval fails | Claim Verifier marks context confidence as `UNAVAILABLE` and triggers Meta-Learner fallback policy without halting other detectors. |
