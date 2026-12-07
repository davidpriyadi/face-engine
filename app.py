"""ASGI entrypoint. Select the inference backend with FACE_BACKEND.

    FACE_BACKEND=insightface  (default) -> SCRFD + ArcFace
    FACE_BACKEND=dlib                   -> dlib HOG/CNN + ResNet
    FACE_BACKEND=multi                  -> both, one port, /insightface + /dlib

The HTTP layer and services are shared in ``core``; each backend only
implements the inference contract.
"""

from __future__ import annotations

import os

from fastapi import FastAPI

VALID_BACKENDS = {"insightface", "dlib", "multi"}


def create_app() -> FastAPI:
    backend = os.getenv("FACE_BACKEND", "insightface").strip().lower()
    if backend == "insightface":
        from engines.insightface.app import create_app as build

        return build()
    if backend == "dlib":
        from engines.dlib.app import create_app as build

        return build()
    if backend == "multi":
        from app_multi import create_app as build

        return build()
    raise ValueError(
        f"FACE_BACKEND must be one of {sorted(VALID_BACKENDS)}, got {backend!r}"
    )


app = create_app()
