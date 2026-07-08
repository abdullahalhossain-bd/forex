# ═══════════════════════════════════════════════════════════════
# Dockerfile — Forex AI Trading System
# ═══════════════════════════════════════════════════════════════
# Multi-stage build: lightweight production image.
# MT5 is NOT available on Linux — this image runs in PAPER mode
# or connects to a remote MT5 via Wine (advanced setup).
#
# Build:  docker build -t forex-ai .
# Run:    docker run -d --env-file .env -v $(pwd)/state:/app/state forex-ai
# ═══════════════════════════════════════════════════════════════

FROM python:3.12-slim AS base

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Create state directory (mounted volume in production)
RUN mkdir -p state memory data/logs

# Default env
ENV EXECUTION_MODE=paper
ENV TEST_MODE=false
ENV LOG_LEVEL=INFO
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=60s --timeout=10s --retries=3 \
  CMD python -c "import sys; sys.path.insert(0,'.'); from config import Config; exit(0 if not Config.TEST_MODE else 1)" || exit 1

# Entrypoint
CMD ["python", "main.py", "--mode", "paper"]
