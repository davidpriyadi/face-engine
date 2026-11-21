"""ASGI entry point. Keeps the historical ``app:app`` target for systemd/uvicorn.

The implementation lives in the ``faceapi`` package (api/, inference/, services/,
config.py, errors.py) mirroring insightface_server's layout.
"""

from __future__ import annotations

from faceapi.app import create_app

app = create_app()
