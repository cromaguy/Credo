# Credo Production Deployment Guide

This guide describes how to deploy Credo in staging and production environments, configure GPU resource allocations, run asynchronous video analysis queues, and containerize the service using Docker and Docker Compose.

---

## 1. Deployment Topology

Credo is designed as a decoupled service composed of three core tiers:

```
[ Social Media Reel URL / File Upload ]
                   │
                   ▼
       ┌────────────────────────┐
       │   Nginx Ingress / SSL  │
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │   FastAPI Web Server   │  (Receives requests, issues Job IDs)
       └───────────┬────────────┘
                   │
                   ▼  (Analysis Task Enqueue)
       ┌────────────────────────┐
       │      Redis Broker      │
       └───────────┬────────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
┌──────────────────┐ ┌──────────────────┐
│ Celery Worker 1  │ │ Celery Worker N  │  (GPU Node: Levels 0-3 Pipeline)
│ (NVIDIA GPU Host)│ │ (NVIDIA GPU Host)│
└────────┬─────────┘ └────────┬─────────┘
         │                    │
         └─────────┬──────────┘
                   ▼
       ┌────────────────────────┐
       │  Shared Content Lake   │  (S3 / MinIO / Local NVMe Storage)
       └────────────────────────┘
```

---

## 2. Hardware & VRAM Allocation

Running all deep learning models concurrently requires appropriate GPU memory planning:

| Pipeline Stage | Model Architecture | Minimum VRAM | Recommended VRAM |
|---|---|---|---|
| Ingestion & Audio Splitting | FFmpeg / yt-dlp | 0 GB (CPU) | 0 GB (CPU) |
| Video Super-Resolution | Real-ESRGAN | 2.5 GB | 4.0 GB |
| Speech Denoising & Purifier | Demucs / Deep Filter | 1.5 GB | 2.0 GB |
| ASR & Forced Alignment | WhisperX (large-v3) | 4.0 GB | 6.0 GB |
| Visual Forgeries Detection | ViT-B/16 / EfficientNet-V2 | 2.0 GB | 4.0 GB |
| Audio Forgeries Detection | AASIST / Mel-ResNet34 | 1.0 GB | 2.0 GB |
| Splice & A/V Sync Detection | SyncNet / SSIM Engine | 1.5 GB | 2.5 GB |
| Fusion & Explainability | XGBoost + SHAP | 0.5 GB (CPU/GPU) | 1.0 GB |

### Deployment Profiles
- **Single High-Memory GPU (Recommended)**: 1x NVIDIA A10G (24 GB) or RTX 4090 (24 GB). All pipeline stages execute with maximum batch throughput.
- **Mid-Range GPU with Sequential Execution**: 1x NVIDIA T4 (16 GB) or RTX 3080/4080 (16 GB). Preprocessing models unload weights sequentially before detector inference.
- **CPU-Only Evaluation**: Set `device: cpu` in `configs/models_config.yaml` for CI/CD runners, local development, or low-power verification nodes utilizing signal-processing forensic analyzers (FFT/ELA/STFT).

---

## 3. Containerized Deployment with Docker

### Building the Production Container
```bash
docker build -t credo-app:latest -f Dockerfile .
```

### Running with Docker Compose
The repository includes a ready-to-run `docker-compose.yml` defining the API server, worker nodes, and Redis message queue:

```bash
docker compose up -d
```

Verify container status:
```bash
docker compose ps
docker compose logs -f api
```

The REST API will be available at `http://localhost:8000`, with interactive OpenAPI documentation at `http://localhost:8000/docs`.

---

## 4. API Endpoints

### 1. Submit Verification Request
`POST /api/v1/analyze`
```json
{
  "source_url": "https://www.youtube.com/shorts/sample_protest_video",
  "priority": "high",
  "callback_url": "https://client.credo.internal/webhook/reports"
}
```

Response (`202 Accepted`):
```json
{
  "job_id": "credo_job_4f92d8e1",
  "status": "QUEUED",
  "created_at": "2026-09-23T22:45:00Z"
}
```

### 2. Poll Verification Status
`GET /api/v1/jobs/{job_id}`

Response (`200 OK` when complete):
```json
{
  "job_id": "credo_job_4f92d8e1",
  "status": "COMPLETED",
  "credibility_score": 0.18,
  "verdict": "HIGH_RISK_MANIPULATED",
  "report_url": "/api/v1/reports/credo_job_4f92d8e1.json"
}
```

---

## 5. Security & Ingestion Sandboxing

1. **Subprocess Isolation**: `yt-dlp` and `ffmpeg` executions are restricted via timeouts and unprivileged system users to prevent arbitrary command execution from malicious URLs.
2. **File Size & Duration Caps**:
   - Default maximum duration: 180 seconds.
   - Default maximum file size: 250 MB.
   - Prevents denial-of-service (DoS) via resource exhaustion on viral streaming platforms.
3. **Data Retention**:
   - Conditioned frames and temporary WAV buffers are pruned from the Content Lake according to configurable retention windows (`DATA_RETENTION_HOURS=72`).
