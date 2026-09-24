---
name: Detector Implementation & Benchmark Tracker
about: Track the implementation, dataset sourcing, and evaluation of a forensic detector
title: "[DETECTOR]: "
labels: ["detector", "ml"]
assignees: ''
---

## Target Detector Component
- [ ] Claim & Intent Verifier (Level 2.1)
- [ ] Visual Forgeries Detector (Level 2.2)
- [ ] Audio Forgeries Detector (Level 2.3)
- [ ] Temporal & Spatial Splice Detector (Level 2.4)
- [ ] Fusion Engine / Meta-Learner (Level 3.1)

## Assigned Engineer(s)
@username

## Dataset Checklist
- [ ] Raw benchmark dataset acquired (e.g., NewsCLIPpings / DFDC / ASVspoof / Injected Splices)
- [ ] Preprocessing pipeline executed into `data/processed/`
- [ ] Train / Validation / Test stratified split completed
- [ ] Data format verified against [docs/dataset_preparation.md](../../docs/dataset_preparation.md)

## Implementation Checklist
- [ ] Model architecture implemented subclassing `BaseDetector` (`credo/detectors/base.py`)
- [ ] Pretrained weights / checkpoints configured in `configs/models_config.yaml`
- [ ] Graceful fallback heuristic implemented for uninitialized/mock mode
- [ ] Output conforms to `DetectorResult` schema in `credo/schemas.py`
- [ ] Unit tests added in `tests/test_detectors.py`

## Benchmark & Performance Metrics
- **Validation ROC-AUC**:
- **Inference Latency (per 30s video)**:
- **Equal Error Rate (EER)**:
