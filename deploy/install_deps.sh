#!/usr/bin/env bash
set -euo pipefail
export PATH=/opt/faceapi-venv/bin:$PATH
/opt/faceapi-venv/bin/pip install -q --no-input \
  "numpy>=1.26,<3" "onnxruntime==1.20.1" opencv-python-headless pillow scikit-image \
  "fastapi==0.115.6" uvicorn python-multipart anyio "insightface==0.7.3" \
  httpx >/tmp/pipface.log 2>&1 || {
    echo "PIP FAILED"; tail -30 /tmp/pipface.log; exit 1;
  }
/opt/faceapi-venv/bin/python - <<'PY'
import numpy, onnxruntime, cv2, skimage, insightface, fastapi
print("numpy", numpy.__version__)
print("ort", onnxruntime.__version__, onnxruntime.get_available_providers())
print("cv2", cv2.__version__)
print("skimage", skimage.__version__)
print("insightface", insightface.__version__)
print("fastapi", fastapi.__version__)
PY
