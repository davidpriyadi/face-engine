"""Shared REST routes, mounted once per backend prefix.

``build_router(context_key)`` returns the same API bound to
``request.app.state.contexts[context_key]``. The route paths stay ``/v1/...``;
the caller adds the public prefix (for example ``/insightface`` or ``/dlib``).
"""

from __future__ import annotations

import asyncio
import time
from functools import partial

import anyio
from fastapi import APIRouter, File, Form, Request, UploadFile

from ..contracts import BackendContext
from ..services.images import Loaded, read_upload
from ..services.presentation import face_payload
from ..services.selection import require_usable_face
from .auth import authorize
from .envelope import payload


async def _run(function, *args, **kwargs):
    return await anyio.to_thread.run_sync(partial(function, *args, **kwargs))


def build_router(context_key: str) -> APIRouter:
    router = APIRouter()

    def context(request: Request) -> BackendContext:
        return request.app.state.contexts[context_key]

    @router.get(
        "/v1/health",
        tags=["system"],
        operation_id=f"{context_key}_health",
    )
    async def health(request: Request):
        ctx = context(request)
        ready = bool(getattr(request.app.state, "ready", False))
        return payload(
            request,
            {
                "status": "ready" if ready else "not_ready",
                "version": request.app.version,
                "backend": context_key,
                "auth_enabled": ctx.settings.api_key is not None,
            },
            status=200 if ready else 503,
        )

    @router.get(
        "/v1/system",
        tags=["system"],
        operation_id=f"{context_key}_system",
    )
    async def system(request: Request):
        ctx = context(request)
        authorize(request, ctx.settings.api_key)
        return payload(
            request,
            {
                "server_version": request.app.version,
                "backend": context_key,
                "model": ctx.backend.summary(),
                "sessions": ctx.backend.session_report(),
                "safe_config": {
                    "default_threshold": ctx.settings.default_threshold,
                    "max_detected_faces": ctx.settings.max_detected_faces,
                    "max_image_bytes": ctx.settings.max_image_bytes,
                    "max_image_pixels": ctx.settings.max_image_pixels,
                    "request_timeout_seconds": ctx.settings.request_timeout_seconds,
                },
            },
        )

    @router.post(
        "/v1/detect",
        tags=["faces"],
        operation_id=f"{context_key}_detect",
    )
    async def detect(
        request: Request,
        image: UploadFile = File(...),
        max_faces: int | None = Form(default=None, ge=1, le=100),
    ):
        """Detect faces without recognition embeddings."""
        ctx = context(request)
        authorize(request, ctx.settings.api_key)
        started = time.perf_counter()
        loaded: Loaded = await read_upload(image, ctx.settings)
        limit = (
            ctx.settings.max_detected_faces
            if max_faces is None
            else min(ctx.settings.max_detected_faces, max_faces)
        )
        faces = await _run(
            ctx.backend.analyze,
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

    @router.post(
        "/v1/compare",
        tags=["faces"],
        operation_id=f"{context_key}_compare",
    )
    async def compare(
        request: Request,
        source: UploadFile = File(...),
        target: UploadFile = File(...),
        threshold: float | None = Form(default=None, ge=0.0, le=1.0),
    ):
        """Compare the selected face in each image using the backend's metric."""
        ctx = context(request)
        authorize(request, ctx.settings.api_key)
        started = time.perf_counter()
        source_loaded, target_loaded = await asyncio.gather(
            read_upload(source, ctx.settings), read_upload(target, ctx.settings)
        )
        source_faces = await _run(
            ctx.backend.analyze,
            source_loaded.pixels,
            require_embeddings=True,
            single_face=True,
        )
        target_faces = await _run(
            ctx.backend.analyze,
            target_loaded.pixels,
            require_embeddings=True,
            single_face=True,
        )
        source_face = require_usable_face(source_faces, side="source")
        target_face = require_usable_face(target_faces, side="target")
        score = ctx.backend.similarity(source_face.embedding, target_face.embedding)
        selected = (
            ctx.settings.default_threshold if threshold is None else threshold
        )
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

    @router.post(
        "/v1/embeddings",
        tags=["faces"],
        operation_id=f"{context_key}_embeddings",
    )
    async def embeddings(
        request: Request,
        image: UploadFile = File(...),
        all_faces: bool = Form(default=False),
        max_faces: int | None = Form(default=None, ge=1, le=100),
    ):
        """Generate embeddings for the selected face, or for every face.

        ``all_faces=true`` returns one entry per usable detected face (for group
        photos / attendance). The default keeps the single-face contract.
        """
        ctx = context(request)
        authorize(request, ctx.settings.api_key)
        started = time.perf_counter()
        loaded: Loaded = await read_upload(image, ctx.settings)
        height, width = loaded.pixels.shape[:2]

        if all_faces:
            limit = (
                ctx.settings.max_detected_faces
                if max_faces is None
                else min(ctx.settings.max_detected_faces, max_faces)
            )
            faces = await _run(
                ctx.backend.analyze,
                loaded.pixels,
                require_embeddings=True,
                single_face=False,
                max_faces=limit,
            )
            usable = [face for face in faces if face.embedding is not None]
            return payload(
                request,
                {
                    "faces": [
                        {
                            **face_payload(face, width, height),
                            "embedding": [
                                round(float(value), 8) for value in face.embedding
                            ],
                        }
                        for face in usable
                    ],
                    "detected_faces": len(faces),
                    "image": {
                        "width": width,
                        "height": height,
                        "sha256": loaded.sha256,
                    },
                    "model": ctx.backend.summary(),
                    "processing_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )

        faces = await _run(
            ctx.backend.analyze,
            loaded.pixels,
            require_embeddings=True,
            single_face=True,
        )
        face = require_usable_face(faces)
        return payload(
            request,
            {
                "faces": [
                    {
                        **face_payload(face, width, height),
                        "embedding": [
                            round(float(value), 8) for value in face.embedding
                        ],
                    }
                ],
                "model": ctx.backend.summary(),
                "processing_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )

    return router
