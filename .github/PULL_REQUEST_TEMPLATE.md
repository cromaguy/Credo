## Description
Briefly explain the intent of this Pull Request and reference any related issues (e.g., `Fixes #12`).

## Architectural Level
- [ ] Level 0: Ingestion Broker
- [ ] Level 1: Preprocessing & Feature Engineering
- [ ] Level 2: Multimodal Verification Network
- [ ] Level 3: Synthesis & Reporting (Fusion/SHAP)
- [ ] Platform / API / UI / CI / Docs

## Changes Introduced
- Detailed itemized list of changes made.

## Verification & Testing
- [ ] Unit tests pass locally (`pytest tests/`)
- [ ] Code formatted and linted (`ruff check credo/ tests/ scripts/`)
- [ ] Type checks pass (`mypy credo/ --ignore-missing-imports`)
- [ ] Demo pipeline verified (`python scripts/demo_pipeline.py <clip>`)
- [ ] Frontend checks pass when UI changed (`cd frontend && npm run lint && npm run build`)

## Documentation
- [ ] Docs updated for behaviour, settings, endpoints, or dataset format changes
- [ ] Unimplemented work is described as roadmap, not present-tense behaviour

## Performance or Forensic Impact
Describe any impact on latency, memory footprint, or detection accuracy. Flag any
change to detector weights, thresholds, or fusion fallbacks, since these alter
verdicts for every future scan.
