FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies including FFmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency requirements
COPY requirements.txt requirements-dev.txt pyproject.toml ./

# Install Python packages
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt && \
    pip install -r requirements-dev.txt

# Copy application source
COPY configs/ ./configs/
COPY credo/ ./credo/
COPY scripts/ ./scripts/
COPY README.md LICENSE ./

# Install package in editable mode
RUN pip install -e .

# Create lake and reports directories
RUN mkdir -p /data/content_lake /app/reports

EXPOSE 8000

CMD ["uvicorn", "credo.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
