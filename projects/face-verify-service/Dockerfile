# syntax=docker/dockerfile:1.7
#
# Face verify orchestrator (detect -> compare) in front of an InsightFace
# backend. No GPU and no model files inside this image.
#
#   docker build -t face-verify:latest .
#   docker run -d --name face-verify --network host \
#     -e BACKEND_URL=http://127.0.0.1:9341 face-verify:latest

FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    BACKEND_URL=http://127.0.0.1:9341

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY app.py settings.py backend.py errors.py ./

USER 10001:10001
EXPOSE 9343

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9343/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9343", "--workers", "1"]
