"""dlib entrypoint factory. Delegates HTTP concerns to core."""

from __future__ import annotations

from fastapi import FastAPI

from core.app import create_app as create_common_app

from . import __version__
from .config import DlibSettings
from .inference.engine import DlibEngine


def build_engine(settings: DlibSettings) -> DlibEngine:
    return DlibEngine(
        models_dir=settings.models_dir,
        shape_predictor_file=settings.shape_predictor_file,
        recognizer_file=settings.recognizer_file,
        detector=settings.detector,
        cnn_model_file=settings.cnn_model_file,
        upsample=settings.upsample,
        detection_threshold=settings.detection_threshold,
        selection=settings.selection,
        max_concurrency=settings.max_concurrency,
        num_jitters=settings.num_jitters,
    )


def create_app(settings: DlibSettings | None = None) -> FastAPI:
    configured = settings or DlibSettings.from_env()
    configured.validate()
    return create_common_app(
        configured,
        lambda: build_engine(configured),
        title="Dlib Face API",
        version=__version__,
        description=(
            "Self-hosted face detection, comparison and embeddings using dlib "
            "(HOG/CNN + 68-point landmarks + 128-dim ResNet)."
        ),
    )
