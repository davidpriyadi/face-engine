# syntax=docker/dockerfile:1.7
#
# InsightFace-only Face API (SCRFD det_10g + ArcFace w600k_r50).
#
#   GPU (default):
#         docker build -t face-api-insightface:gpu .
#         docker run --gpus all -p 9341:9341 face-api-insightface:gpu
#
#   CPU:
#         docker build \
#           --build-arg BASE_IMAGE=python:3.10-slim-bookworm \
#           --build-arg ONNXRUNTIME_PACKAGE=onnxruntime==1.20.1 \
#           -t face-api-insightface:cpu .
#         docker run -p 9341:9341 \
#           -e EXECUTION_PROVIDER=CPUExecutionProvider \
#           face-api-insightface:cpu

ARG BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# ---------------------------------------------------------------------------
# Models are downloaded at build time and baked into the image.
# ---------------------------------------------------------------------------
FROM python:3.10-slim-bookworm AS models

ARG BUFFALO_URL=https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models/buffalo_l \
    && curl -fL --retry 3 --retry-delay 2 "$BUFFALO_URL" -o /tmp/buffalo.zip \
    && unzip -j /tmp/buffalo.zip det_10g.onnx w600k_r50.onnx -d /models/buffalo_l \
    && rm -f /tmp/buffalo.zip \
    && test -s /models/buffalo_l/det_10g.onnx \
    && test -s /models/buffalo_l/w600k_r50.onnx

# ---------------------------------------------------------------------------
# Builder: same base as runtime so the venv interpreter path matches
# (Ubuntu: /usr/bin/python3.10, python-slim: /usr/local/bin/python3.10).
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS builder

ARG ONNXRUNTIME_PACKAGE=onnxruntime-gpu==1.20.2

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN if ! command -v python3.10 >/dev/null 2>&1; then \
        apt-get update \
        && apt-get install -y --no-install-recommends \
            python3.10 python3.10-venv python3.10-dev; \
    fi \
    # insightface==0.7.3 ships Cython extensions, so the wheel build needs g++.
    && apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /tmp/requirements.txt
RUN grep -v '^onnxruntime' /tmp/requirements.txt > /tmp/requirements-no-ort.txt \
    && pip install -r /tmp/requirements-no-ort.txt \
    && pip install "$ONNXRUNTIME_PACKAGE"

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS runtime

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MODELS_DIR=/models/buffalo_l \
    DET_SIZES=96x96,512x512 \
    EXECUTION_PROVIDER=CUDAExecutionProvider \
    MAX_CONCURRENCY=8 \
    INTRA_OP_THREADS=2

RUN if ! command -v python3.10 >/dev/null 2>&1; then \
        apt-get update \
        && apt-get install -y --no-install-recommends python3.10; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=models /models /models
COPY --chown=10001:10001 app.py ./
COPY --chown=10001:10001 core ./core
COPY --chown=10001:10001 engines ./engines

USER 10001:10001
EXPOSE 9341

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9341/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9341", "--workers", "1"]
