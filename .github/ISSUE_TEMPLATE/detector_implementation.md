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
- [ ] Weights path and model id added to `credo/config.py` (the YAML files under `configs/` are reference documents, not read at runtime)
- [ ] Falls back to the existing heuristic with an explicit `mode`/`model_error`, never a fabricated prediction
- [ ] Output conforms to `VisualDetectorResult`, `AudioDetectorResult`, or `SpliceDetectorResult` in `credo/schemas.py`
- [ ] Frontend types updated if report fields changed (`frontend/src/types/credo.ts`)
- [ ] Unit tests added in `tests/test_real_forensics.py` and, for the fallback path, `tests/test_detectors.py`

## Benchmark & Performance Metrics
- **Validation ROC-AUC**:
- **Inference Latency (per 30s video)**:
- **Equal Error Rate (EER)**:
