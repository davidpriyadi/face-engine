"""dlib-only ASGI entrypoint (HOG/CNN + 68-point landmarks + ResNet 128-dim)."""

from __future__ import annotations

from fastapi import FastAPI

from engines.dlib.app import create_app

app: FastAPI = create_app()
