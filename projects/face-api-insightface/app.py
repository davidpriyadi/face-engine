"""InsightFace-only ASGI entrypoint (SCRFD det_10g + ArcFace w600k_r50)."""

from __future__ import annotations

from fastapi import FastAPI

from engines.insightface.app import create_app

app: FastAPI = create_app()
