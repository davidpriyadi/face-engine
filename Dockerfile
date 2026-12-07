# syntax=docker/dockerfile:1.7
#
# One Dockerfile, one image family. The same container serves both backends:
#
#   CPU:  docker build -t face-api:cpu .
#         docker run -p 9341:9341 face-api:cpu
#
#   CUDA (InsightFace ONNX + dlib compiled with CUDA):
#         docker build \
#           --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 \
#           --build-arg BUILDER_BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 \
#           --build-arg ONNXRUNTIME_PACKAGE=onnxruntime-gpu==1.20.2 \
#           --build-arg DLIB_USE_CUDA=ON \
#           --build-arg CUDAARCHS='75;80;86;89' \
#           -t face-api:cuda .
#         docker run --gpus all \
#           -e EXECUTION_PROVIDER=CUDAExecutionProvider \
#           -p 9341:9341 face-api:cuda
#
# CUDAARCHS must match the target GPU (T4=75, A100=80, A10/L4=86/89, H100=90).
# The CUDA image also contains the CPU provider, so it can run without --gpus if
# EXECUTION_PROVIDER is left at CPUExecutionProvider.

ARG BASE_IMAGE=python:3.10-slim-bookworm
ARG BUILDER_BASE_IMAGE=python:3.10-slim-bookworm

# ---------------------------------------------------------------------------
# Both model sets are baked into the image.
# ---------------------------------------------------------------------------
FROM python:3.10-slim-bookworm AS models

ARG BUFFALO_URL=https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
ARG SHAPE_PREDICTOR_URL=https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
ARG FACE_RECOGNIZER_URL=https://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2
ARG CNN_DETECTOR_URL=https://dlib.net/files/mmod_human_face_detector.dat.bz2

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip bzip2 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models/buffalo_l /models/dlib \
    && curl -fL --retry 3 --retry-delay 2 "$BUFFALO_URL" -o /tmp/buffalo.zip \
    && unzip -j /tmp/buffalo.zip det_10g.onnx w600k_r50.onnx -d /models/buffalo_l \
    && rm -f /tmp/buffalo.zip \
    && curl -fL --retry 5 --retry-delay 2 --retry-all-errors "$SHAPE_PREDICTOR_URL" -o /tmp/shape.bz2 \
    && bzip2 -dc /tmp/shape.bz2 > /models/dlib/shape_predictor_68_face_landmarks.dat \
    && curl -fL --retry 5 --retry-delay 2 --retry-all-errors "$FACE_RECOGNIZER_URL" -o /tmp/rec.bz2 \
    && bzip2 -dc /tmp/rec.bz2 > /models/dlib/dlib_face_recognition_resnet_model_v1.dat \
    && curl -fL --retry 5 --retry-delay 2 --retry-all-errors "$CNN_DETECTOR_URL" -o /tmp/cnn.bz2 \
    && bzip2 -dc /tmp/cnn.bz2 > /models/dlib/mmod_human_face_detector.dat \
    && rm -f /tmp/*.bz2 \
    && test -s /models/buffalo_l/det_10g.onnx \
    && test -s /models/buffalo_l/w600k_r50.onnx \
    && test -s /models/dlib/shape_predictor_68_face_landmarks.dat \
    && test -s /models/dlib/dlib_face_recognition_resnet_model_v1.dat \
    && test -s /models/dlib/mmod_human_face_detector.dat

# ---------------------------------------------------------------------------
# Builder. On the CPU base Python is already present; on the CUDA base it is
# installed from Ubuntu packages. Both paths use Python 3.10.
# ---------------------------------------------------------------------------
FROM ${BUILDER_BASE_IMAGE} AS builder

ARG ONNXRUNTIME_PACKAGE=onnxruntime==1.20.1
ARG DLIB_USE_CUDA=OFF
ARG CUDAARCHS=75;80;86;89
ARG DEBIAN_FRONTEND=noninteractive

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DLIB_USE_CUDA=${DLIB_USE_CUDA} \
    CUDAARCHS=${CUDAARCHS}

RUN if ! command -v python3.10 >/dev/null 2>&1; then \
        apt-get update \
        && apt-get install -y --no-install-recommends \
            python3.10 python3.10-venv python3.10-dev; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake libopenblas-dev liblapack-dev libx11-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# Ubuntu 22.04's CMake 3.22 is too old for CUDA 12 language support.
RUN if [ "$DLIB_USE_CUDA" = "ON" ]; then pip install cmake==3.31.6; fi

COPY requirements.txt /tmp/requirements.txt
RUN grep -v '^onnxruntime' /tmp/requirements.txt > /tmp/requirements-no-ort.txt \
    && pip install -r /tmp/requirements-no-ort.txt \
    && pip install "$ONNXRUNTIME_PACKAGE" \
    && if [ "$DLIB_USE_CUDA" = "ON" ]; then \
         python -c "import dlib, sys; print('dlib CUDA:', dlib.DLIB_USE_CUDA); sys.exit(0 if dlib.DLIB_USE_CUDA else 1)"; \
       fi

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS runtime

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    FACE_BACKEND=multi \
    MODELS_DIR=/models/buffalo_l \
    DLIB_MODELS_DIR=/models/dlib \
    DET_SIZES=96x96,512x512 \
    EXECUTION_PROVIDER=CPUExecutionProvider \
    MAX_CONCURRENCY=4 \
    INTRA_OP_THREADS=0 \
    DLIB_DETECTOR=hog \
    DLIB_UPSAMPLE=1 \
    DLIB_MAX_CONCURRENCY=1 \
    DLIB_DEFAULT_THRESHOLD=0.4

RUN if ! command -v python3.10 >/dev/null 2>&1; then \
        apt-get update \
        && apt-get install -y --no-install-recommends python3.10; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgomp1 libopenblas0 liblapack3 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=models /models /models
COPY --chown=10001:10001 app.py app_multi.py ./
COPY --chown=10001:10001 core ./core
COPY --chown=10001:10001 engines ./engines

USER 10001:10001
EXPOSE 9341

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9341/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9341", "--workers", "1"]
