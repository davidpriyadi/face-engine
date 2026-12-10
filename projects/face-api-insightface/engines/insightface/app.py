"""InsightFace entrypoint factory. Delegates HTTP concerns to core."""

from __future__ import annotations

from fastapi import FastAPI

from core.app import create_app as create_common_app

from . import __version__
from .config import Settings
from .inference.engine import Engine


def build_engine(settings: Settings) -> Engine:
    return Engine(
        models_dir=settings.models_dir,
        det_file=settings.det_file,
        rec_file=settings.rec_file,
        sizes=settings.sizes,
        det_threshold=settings.det_threshold,
        nms_threshold=settings.nms_threshold,
        selection=settings.selection,
        max_concurrency=settings.max_concurrency,
        intra_op_threads=settings.intra_op_threads,
        providers=settings.providers,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    configured = settings or Settings.from_env()
    configured.validate()
    return create_common_app(
        configured,
        lambda: build_engine(configured),
        title="Face API",
        version=__version__,
        description=(
            "Self-hosted face detection, comparison and embeddings "
            "(SCRFD + ArcFace via InsightFace)."
        ),
    )
