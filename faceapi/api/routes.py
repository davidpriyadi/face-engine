"""The four routes. Thin: read input, call the engine, shape the response."""

from __future__ import annotations

import asyncio
import time
from functools import partial

import anyio
from fastapi import APIRouter, File, Form, Request, UploadFile

from ..config import Settings
from ..inference.engine import Engine
from ..inference.base import cosine_similarity
from ..services.images import Loaded, read_upload
from ..services.presentation import face_payload
from ..services.selection import require_usable_face
from ..api.auth import authorize
from ..api.envelope import payload

router = APIRouter()


def _engine(request: Request) -> Engine:
    return request.app.state.engine


async def _run(function, *args, **kwargs):
    return await anyio.to_thread.run_sync(partial(function, *args, **kwargs))


@router.get("/v1/health", tags=["system"])
async def health(request: Request):
    settings: Settings = request.app.state.settings
    ready = bool(getattr(request.app.state, "ready", False))
    return payload(
        request,
        {
            "status": "ready" if ready else "not_ready",
            "version": request.app.version,
            "auth_enabled": settings.api_key is not None,
        },
        status=200 if ready else 503,
    )


@router.get("/v1/system", tags=["system"])
async def system(request: Request):
    settings: Settings = request.app.state.settings
    authorize(request, settings.api_key)
    engine = _engine(request)
    return payload(
        request,
        {
            "server_version": request.app.version,
            "model": engine.summary(),
            "sessions": engine.session_report(),
            "safe_config": {
                "default_threshold": settings.default_threshold,
                "max_detected_faces": settings.max_detected_faces,
                "max_image_bytes": settings.max_image_bytes,
                "max_image_pixels": settings.max_image_pixels,
                "request_timeout_seconds": settings.request_timeout_seconds,
                "intra_op_threads": settings.intra_op_threads,
                "liveness": settings.liveness,
                "liveness_threshold": settings.liveness_threshold,
                "liveness_mode": settings.liveness_mode,
                "liveness_compare_scope": settings.liveness_compare_scope,
            },
        },
    )


@router.post("/v1/detect", tags=["faces"])
async def detect(
    request: Request,
    image: UploadFile = File(...),
    max_faces: int | None = Form(default=None, ge=1, le=100),
):
    """Detect faces without recognition embeddings."""
    settings: Settings = request.app.state.settings
    authorize(request, settings.api_key)
    started = time.perf_counter()
    loaded: Loaded = await read_upload(image, settings)
    limit = (
        settings.max_detected_faces
        if max_faces is None
        else min(settings.max_detected_faces, max_faces)
    )
    faces = await _run(
        _engine(request).analyze,
        loaded.pixels,
        require_embeddings=False,
        single_face=False,
        max_faces=limit,
    )
    height, width = loaded.pixels.shape[:2]
    return payload(
        request,
        {
            "faces": [face_payload(face, width, height) for face in faces],
            "image": {"width": width, "height": height, "sha256": loaded.sha256},
            "processing_ms": round((time.perf_counter() - started) * 1000, 3),
        },
    )


@router.post("/v1/compare", tags=["faces"])
async def compare(
    request: Request,
    source: UploadFile = File(...),
    target: UploadFile = File(...),
    threshold: float | None = Form(default=None, ge=0.0, le=1.0),
):
    """Compare the selected face in each image by cosine similarity."""
    settings: Settings = request.app.state.settings
    authorize(request, settings.api_key)
    started = time.perf_counter()
    source_loaded, target_loaded = await asyncio.gather(
        read_upload(source, settings), read_upload(target, settings)
    )
    # LIVENESS_COMPARE_SCOPE decides which side is evaluated: both, source, target.
    scope = settings.liveness_compare_scope
    engine = _engine(request)
    source_faces = await _run(
        engine.analyze,
        source_loaded.pixels,
        require_embeddings=True,
        single_face=True,
        apply_liveness=scope in ("both", "source"),
    )
    target_faces = await _run(
        engine.analyze,
        target_loaded.pixels,
        require_embeddings=True,
        single_face=True,
        apply_liveness=scope in ("both", "target"),
    )
    source_face = require_usable_face(source_faces, mode=settings.liveness_mode, side="source")
    target_face = require_usable_face(target_faces, mode=settings.liveness_mode, side="target")
    score = cosine_similarity(source_face.embedding, target_face.embedding)
    selected = settings.default_threshold if threshold is None else threshold
    source_h, source_w = source_loaded.pixels.shape[:2]
    target_h, target_w = target_loaded.pixels.shape[:2]
    return payload(
        request,
        {
            "matched": score >= selected,
            "similarity": round(score, 6),
            "threshold": selected,
            "source_face": face_payload(source_face, source_w, source_h),
            "target_face": face_payload(target_face, target_w, target_h),
            "processing_ms": round((time.perf_counter() - started) * 1000, 3),
        },
    )


@router.post("/v1/embeddings", tags=["faces"])
async def embeddings(request: Request, image: UploadFile = File(...)):
    """Generate the selected face's recognition embedding (L2-normalized)."""
    settings: Settings = request.app.state.settings
    authorize(request, settings.api_key)
    started = time.perf_counter()
    loaded: Loaded = await read_upload(image, settings)
    engine = _engine(request)
    faces = await _run(engine.analyze, loaded.pixels, require_embeddings=True, single_face=True)
    face = require_usable_face(faces, mode=settings.liveness_mode)
    height, width = loaded.pixels.shape[:2]
    return payload(
        request,
        {
            "faces": [
                {
                    **face_payload(face, width, height),
                    "embedding": [round(float(value), 8) for value in face.embedding],
                }
            ],
            "model": engine.summary(),
            "processing_ms": round((time.perf_counter() - started) * 1000, 3),
        },
    )
