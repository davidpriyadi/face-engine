"""One FastAPI process, one port, two prefixed backends.

    /insightface/v1/...  -> SCRFD + ArcFace
    /dlib/v1/...         -> dlib HOG/CNN + ResNet

Use ``app.py`` with ``FACE_BACKEND=multi`` or run this module directly.
"""

from __future__ import annotations

from fastapi import FastAPI

from core.app import BackendSpec, create_multi_app

from engines.insightface import __version__ as insightface_version
from engines.insightface.app import build_engine as build_insightface
from engines.insightface.config import Settings as InsightfaceSettings
from engines.dlib import __version__ as dlib_version
from engines.dlib.app import build_engine as build_dlib
from engines.dlib.config import DlibSettings


def create_app() -> FastAPI:
    insightface = InsightfaceSettings.from_env()
    insightface.validate()
    dlib = DlibSettings.from_env()
    dlib.validate()
    return create_multi_app(
        [
            BackendSpec(
                name="insightface",
                prefix="/insightface",
                settings=insightface,
                factory=lambda: build_insightface(insightface),
            ),
            BackendSpec(
                name="dlib",
                prefix="/dlib",
                settings=dlib,
                factory=lambda: build_dlib(dlib),
            ),
        ],
        title="Face API (multi-backend)",
        version=f"{insightface_version}+dlib{dlib_version}",
        description=(
            "One port with two independent face backends: "
            "/insightface/v1/* and /dlib/v1/*."
        ),
    )


app = create_app()
