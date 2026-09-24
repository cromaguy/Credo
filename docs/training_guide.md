# Credo Model Training Guide

This guide details the training methodologies, loss formulations, optimization configurations, and evaluation metrics for Credo's four forensic detectors and the XGBoost meta-learner.

---

## 1. Overview of Verification Architectures

| Model Component | Primary Architecture | Input Data | Target Objective |
|---|---|---|---|
| **Claim & Intent Verifier** | Sentence-Transformer + RAG Agent (LLM) | WhisperX text + CLIP frame vectors | Contextual attribution & veracity classification |
| **Visual Forgeries Detector** | ViT-B/16 + EfficientNet-V2 Ensemble | Super-resolved RGB frames ($3 \times 224 \times 224$) | Pixel-level generative artifact & mask detection |
| **Audio Forgeries Detector** | AASIST (RawNet) + Mel-ResNet34 | 16kHz WAV + Mel-Spectrogram ($128 \times T$) | Synthetic vocoder & voice clone discrimination |
| **Temporal Splice Detector** | 3D-ResNet18 / ConvLSTM | 30-frame sequence + aligned audio chunk | Cut identification & A/V desync detection |
| **Fusion Meta-Learner** | XGBoost / Random Forest Classifier | 8-dim tabular forensic feature vector | Unified credibility score with SHAP attribution |

---

## 2. Claim & Intent Verifier Training & Tuning

### Architecture
The Claim Verifier uses a two-stage approach:
1. **Dense Retrieval Stage**: Fine-tunes a bi-encoder (e.g., `BAAI/bge-large-en-v1.5`) using Multiple Negatives Ranking Loss (MNRL) on news claim pairs to retrieve matching fact-checking debunks.
2. **Reasoning Agent Stage**: LangChain or LlamaIndex agent prompted with Chain-of-Thought (CoT) instructions to compare the video's multimodal context (CLIP visual embeddings, timestamp, geolocation) against retrieved evidence.

### Prompt & Verification Contract
The LLM evaluates whether the visual evidence corroborates the textual narrative:
```text
Given:
- Video Claim: "{claim_text}"
- Video Visual Context: "{clip_summary_tags}"
- Video Upload Metadata: "{upload_date}, {platform}"
- Retrieved Evidence Registry: "{retrieved_snippets}"

Task:
Determine whether the video matches the claimed event or represents historical recycling/misattribution.
Output strict JSON with: veracity_label (Supported/Refuted/Unrelated), confidence (0.0-1.0), and reasoning_trace.
```

---

## 3. Visual Forgeries Detector Training

### Objective & Loss Formulation
Social media datasets exhibit severe class imbalance and subtle boundary artifacts. We employ a compound loss combining Binary Cross-Entropy with Focal Loss to prioritize hard boundary examples:

$$\mathcal{L}_{\text{visual}} = \alpha (1 - p_t)^\gamma \text{BCE}(p, y) + \lambda \mathcal{L}_{\text{mask}}$$

where $\gamma = 2.0$, $\alpha = 0.25$, and $\mathcal{L}_{\text{mask}}$ is Dice Loss over the spatial manipulation mask.

### Robust Data Augmentation Pipeline
To prevent the model from overfitting to camera noise and breaking on compressed reels, the training pipeline applies adversarial social media transformations via Albumentations:
- **JPEG Compression**: Quality factor randomized between 30 and 85.
- **Gaussian Blur / Motion Blur**: Simulating mobile camera shaking during protests.
- **Resize Downsampling / Upsampling**: Bilinear downscale to 480p followed by bicubic upscale.
- **Color Jitter & Gamma Contrast**: Simulating social media filter presets.

### Training Configuration
```yaml
model:
  backbone: "vit_base_patch16_224"
  pretrained: true
  num_classes: 2
training:
  batch_size: 64
  learning_rate: 1.0e-4
  weight_decay: 1.0e-2
  optimizer: "AdamW"
  scheduler: "CosineAnnealingLR"
  epochs: 30
  mixed_precision: "fp16"
```

---

## 4. Audio Forgeries Detector Training

### Architecture & Feature Fusion
The audio verification branch combines two complementary representations:
1. **Raw Waveform Branch**: Operates directly on the 16kHz time-domain signal using 1D SincNet filters to capture phase incoherencies left by neural vocoders (e.g., HiFi-GAN, WaveGlow).
2. **Spectral Branch**: 2D ResNet-34 operating on 128-band log mel-spectrograms to identify unnatural high-frequency cutoffs ($>8\text{ kHz}$) common in compressed TTS synthesis.

### Loss Function
Trained with Additive Angular Margin Loss (ArcFace loss) to maximize intra-class compactness for authentic human voices while pushing cloned voices across a distinct angular boundary:

$$\mathcal{L}_{\text{audio}} = -\log \frac{e^{s(\cos(\theta_{y,i} + m))}}{e^{s(\cos(\theta_{y,i} + m))} + \sum_{j \neq y} e^{s \cos \theta_{j,i}}}$$

### Data Augmentation
- **Acoustic Noise Mixing**: Additive background noise sampled from protest soundscapes (crowd chanting, traffic, sirens) at signal-to-noise ratios (SNR) from 5 dB to 20 dB.
- **SpecAugment**: Frequency masking (max 16 bands) and time masking (max 30 frames).

---

## 5. Temporal & Spatial Splice Detector Training

### Training Paradigm
Trained on self-supervised sequences synthesized using `scripts/generate_splice_dataset.py`.

### Loss Formulation
A multi-task objective that simultaneously predicts:
1. Frame-cut classification (Binary Cross-Entropy on `ssim_drop_flag`).
2. Continuous A/V synchronization offset regression (Smooth L1 Loss on `sync_offset_ms`):

$$\mathcal{L}_{\text{splice}} = \mathcal{L}_{\text{cut\_bce}} + \beta \text{SmoothL1}(\hat{\Delta}_{\text{sync}}, \Delta_{\text{sync}})$$

---

## 6. Fusion Engine (XGBoost Meta-Learner) Training

### Feature Input Matrix
The meta-learner trains on tabular arrays representing forensic signals extracted across training validation folds:
```
X = [
    claim_confidence,        # [0.0, 1.0] from Claim Verifier
    visual_fake_score,       # [0.0, 1.0] from ViT
    audio_fake_score,        # [0.0, 1.0] from Audio Detector
    sync_error_rate,         # [0.0, 1.0] from Splice Detector
    sync_offset_abs_ms,      # Absolute millisecond audio/video drift
    compression_crf_est,     # Estimated video compression
    platform_youtube,        # One-hot platform encoding
    platform_instagram,
    platform_tiktok,
    platform_x
]
```

### Hyperparameter Search & Objective
```python
xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": ["logloss", "auc"],
    "max_depth": 4,
    "learning_rate": 0.05,
    "n_estimators": 250,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 1.0  # Kept balanced via stratified sampling
}
```

### SHAP Explainer Generation
After training, generate the tree explainer object:
```python
import shap
import xgboost as xgb

model = xgb.Booster()
model.load_model("weights/fusion/meta_learner.json")
explainer = shap.TreeExplainer(model)
# Save explainer for real-time inference
```

---

## 7. Execution Commands

### Train the Fusion Meta-Learner
```bash
python scripts/train_meta_learner.py \
  --data-path data/processed/meta_learner/train.csv \
  --output-dir configs/weights/fusion \
  --eval-splits 5
```

### Evaluation & Metrics Checklist
- **AUC-ROC**: Target $\ge 0.93$ on out-of-domain protest reels.
- **Equal Error Rate (EER)**: Target $\le 6.5\%$ on audio voice cloning.
- **Latency Budget**: $< 25\text{ seconds}$ per 60-second reel on an NVIDIA RTX 4090 / A10G.
