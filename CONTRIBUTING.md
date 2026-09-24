# Contributing to Credo

Thank you for contributing to Credo. We welcome contributions across forensic detection modeling, data engineering, feature extraction, API development, and documentation.

---

## 1. Code of Conduct & Core Values

Credo is built to provide trustworthy, transparent, and reproducible media forensics. All contributors are expected to uphold integrity, maintain rigorous validation standards, and avoid biased or opaque verification heuristics.

---

## 2. Git Branching & Workflow

We follow a structured Git feature-branch workflow:

1. **Fork or Clone**:
   ```bash
   git clone https://github.com/cromaguy/Credo.git
   cd Credo
   ```
2. **Branch Naming**:
   - `feat/detector-<type>-<name>` (e.g., `feat/detector-visual-vit-eval`)
   - `feat/ingestion-<name>` (e.g., `feat/ingestion-instagram-retry`)
   - `feat/fusion-<name>` (e.g., `feat/fusion-shap-calibrator`)
   - `fix/<issue-description>` (e.g., `fix/whisperx-alignment-crash`)
   - `docs/<topic>` (e.g., `docs/dataset-benchmark-update`)
3. **Commit Messages**: Follow Conventional Commits:
   - `feat(audio): add vocoder artifact feature extractor`
   - `fix(splice): correct temporal window boundary index`
   - `docs(onboarding): clarify ffmpeg installation on Windows`
   - `test(pipeline): add end-to-end integration test`

---

## 3. Engineering & Code Standards

### Python Standards
- Python 3.10 or 3.11 compatibility.
- Explicit type annotations on all function and method signatures.
- Pydantic models for all data interchange schemas.
- Clear docstrings detailing arguments, return values, and exceptions.

### Linters & Formatters
Before submitting changes, format and lint code using Ruff and Mypy:
```bash
ruff check credo/ tests/
ruff format credo/ tests/
mypy credo/
```

### Testing Policy
- Every new detector or preprocessing module must include corresponding unit tests in `tests/`.
- Ensure tests run deterministically with synthetic signals so CI runs rapidly without requiring external network calls.
- Verify test coverage:
  ```bash
  pytest tests/ -v --cov=credo
  ```

---

## 4. Pull Request Review Process

1. Open a Pull Request referencing the related issue ID.
2. Fill out all sections of the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md).
3. Ensure all CI checks (linting, type checks, unit tests) pass.
4. Obtain code review approval from at least one subsystem maintainer.
5. PR will be squashed and merged into `main`.
