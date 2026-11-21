"""Face API: /v1/detect, /v1/compare, /v1/embeddings. No UI, no database.

Wire format follows upstream insightface_server: pixel + normalized bbox,
5-point landmarks, detection_score, quality, and an error envelope carrying
request_id. Auth is a single optional Bearer key (API_KEY env).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path

import anyio
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

from engine import DEFAULT_DET_THRESHOLD, DEFAULT_NMS_THRESHOLD, Engine, cosine_similarity, parse_sizes
from liveness import LivenessError

LOGGER = logging.getLogger("face_api")
VERSION = "1.0.0"
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


def env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(slots=True)
class Settings:
    models_dir: Path
    det_file: str
    rec_file: str
    sizes: tuple[tuple[int, int], ...]
    det_threshold: float
    nms_threshold: float
    selection: str
    max_concurrency: int
    provider: str
    api_key: str | None
    default_threshold: float
    max_detected_faces: int
    max_image_bytes: int
    max_image_pixels: int
    request_timeout_seconds: float
    liveness: bool
    liveness_threshold: float
    liveness_mode: str
    liveness_compare_scope: str
    liveness_model: str | None

    def validate(self) -> None:
        if self.liveness_mode not in {"normal", "observe"}:
            raise ValueError(f"LIVENESS_MODE must be normal or observe, got {self.liveness_mode}")
        if self.liveness_compare_scope not in {"both", "source", "target"}:
            raise ValueError(
                "LIVENESS_COMPARE_SCOPE must be both, source or target, "
                f"got {self.liveness_compare_scope}"
            )
        if not 0.0 <= self.liveness_threshold <= 1.0:
            raise ValueError("LIVENESS_THRESHOLD must be between 0 and 1")
        if not 0.0 <= self.default_threshold <= 1.0:
            raise ValueError("DEFAULT_THRESHOLD must be between 0 and 1")
        if self.max_concurrency < 1:
            raise ValueError("MAX_CONCURRENCY must be positive")

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            models_dir=Path(os.getenv("MODELS_DIR", "/root/.insightface/models/buffalo_l")),
            det_file=os.getenv("DET_FILE", "det_10g.onnx"),
            rec_file=os.getenv("REC_FILE", "w600k_r50.onnx"),
            sizes=parse_sizes(os.getenv("DET_SIZES")),
            det_threshold=env_float("DET_THRESHOLD", DEFAULT_DET_THRESHOLD),
            nms_threshold=env_float("DET_NMS_THRESHOLD", DEFAULT_NMS_THRESHOLD),
            selection=os.getenv("SINGLE_FACE_SELECTION", "largest"),
            max_concurrency=env_int("MAX_CONCURRENCY", 4),
            provider=os.getenv("EXECUTION_PROVIDER", "CPUExecutionProvider"),
            api_key=os.getenv("API_KEY") or None,
            default_threshold=env_float("DEFAULT_THRESHOLD", 0.4),
            max_detected_faces=env_int("MAX_DETECTED_FACES", 100),
            max_image_bytes=env_int("MAX_IMAGE_BYTES", 10 * 1024 * 1024),
            max_image_pixels=env_int("MAX_IMAGE_PIXELS", 40_000_000),
            request_timeout_seconds=env_float("REQUEST_TIMEOUT_SECONDS", 30.0),
            liveness=os.getenv("LIVENESS", "off").strip().lower() in {"1", "on", "true", "yes"},
            liveness_threshold=env_float("LIVENESS_THRESHOLD", 0.8),
            liveness_mode=os.getenv("LIVENESS_MODE", "normal").strip().lower(),
            liveness_compare_scope=os.getenv("LIVENESS_COMPARE_SCOPE", "both").strip().lower(),
            liveness_model=os.getenv("LIVENESS_MODEL") or None,
        )


class ApiError(Exception):
    def __init__(self, code: str, message: str, status: int = 400, **details: object) -> None:
        super().__init__(message)
        self.code, self.message, self.status, self.details = code, message, status, details

    def body(self, request_id: str) -> dict[str, object]:
        return {
            "error": {"code": self.code, "message": self.message, "details": self.details},
            "request_id": request_id,
        }


@dataclass(slots=True)
class Loaded:
    pixels: np.ndarray
    sha256: str
    filename: str


def load_image(content: bytes, filename: str, settings: Settings) -> Loaded:
    if not content:
        raise ApiError("invalid_image", "The image is empty.", 422)
    if len(content) > settings.max_image_bytes:
        raise ApiError("image_too_large", "The image exceeds the byte limit.", 413)
    try:
        with Image.open(BytesIO(content)) as source:
            width, height = source.size
            image_format = source.format
            if width <= 0 or height <= 0 or width * height > settings.max_image_pixels:
                raise ApiError("image_too_large", "The image pixel limit was exceeded.", 413)
            rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    except ApiError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ApiError("invalid_image", "The image could not be decoded.", 422) from exc
    if image_format not in ALLOWED_FORMATS:
        raise ApiError(
            "invalid_image", "Only JPEG, PNG, WebP, and BMP images are supported.", 422
        )
    return Loaded(
        pixels=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        sha256=hashlib.sha256(content).hexdigest(),
        filename=filename,
    )


async def read_upload(upload: UploadFile, settings: Settings) -> Loaded:
    chunks = bytearray()
    while chunk := await upload.read(1024 * 1024):
        if len(chunks) + len(chunk) > settings.max_image_bytes:
            raise ApiError("image_too_large", "The image exceeds the configured byte limit.", 413)
        chunks.extend(chunk)
    return await anyio.to_thread.run_sync(
        lambda: load_image(bytes(chunks), upload.filename or "upload", settings)
    )


def clamp01(value: float) -> float:
    return round(float(np.clip(value, 0.0, 1.0)), 6)


def face_payload(face, width: int, height: int) -> dict[str, object]:
    left, top, right, bottom = face.bbox
    x = max(0, min(width, int(round(left))))
    y = max(0, min(height, int(round(top))))
    x2 = max(x, min(width, int(round(right))))
    y2 = max(y, min(height, int(round(bottom))))
    box_w, box_h = x2 - x, y2 - y
    sharpness, brightness = clamp01(face.sharpness), clamp01(face.brightness)
    pose = clamp01(1.0 - min(1.0, (abs(face.yaw) + abs(face.pitch) + abs(face.roll)) / 135.0))
    landmarks = []
    if face.landmarks is not None and np.isfinite(face.landmarks).all():
        landmarks = [
            [round(float(px), 3), round(float(py), 3)] for px, py in face.landmarks
        ]
    return {
        "bbox": {
            "pixels": {"x": x, "y": y, "width": box_w, "height": box_h},
            "normalized": {
                "left": round(x / width, 8),
                "top": round(y / height, 8),
                "width": round(box_w / width, 8),
                "height": round(box_h / height, 8),
            },
        },
        "landmarks": landmarks,
        "detection_score": clamp01(face.detection_score),
        "quality": {
            "score": clamp01(face.quality_score),
            "sharpness": sharpness,
            "brightness": brightness,
            "pose": pose,
        },
        **({"liveness": dict(face.liveness)} if face.liveness is not None else {}),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    configured = settings or Settings.from_env()
    configured.validate()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        liveness_path = None
        if configured.liveness:
            from liveness import resolve_model

            liveness_path = resolve_model(configured.models_dir, configured.liveness_model)
        engine = Engine(
            models_dir=configured.models_dir,
            det_file=configured.det_file,
            rec_file=configured.rec_file,
            sizes=configured.sizes,
            det_threshold=configured.det_threshold,
            nms_threshold=configured.nms_threshold,
            selection=configured.selection,
            max_concurrency=configured.max_concurrency,
            provider=configured.provider,
            liveness_path=liveness_path,
            liveness_threshold=configured.liveness_threshold,
            liveness_mode=configured.liveness_mode,
        )
        engine.startup()
        app.state.engine = engine
        app.state.ready = True
        LOGGER.info("ready %s", json.dumps(engine.summary(), default=str))
        try:
            yield
        finally:
            app.state.ready = False
            engine.close()

    app = FastAPI(
        title="Face API",
        version=VERSION,
        description="Self-hosted face detection, comparison and embeddings (SCRFD + ArcFace).",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def context(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        try:
            # Bound every request so a stuck model call cannot pile up.
            response = await asyncio.wait_for(
                call_next(request), timeout=configured.request_timeout_seconds
            )
        except TimeoutError:
            error = ApiError("request_timeout", "The request timed out.", 503)
            response = JSONResponse(
                status_code=503, content=error.body(request.state.request_id)
            )
        response.headers["x-request-id"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=exc.body(request.state.request_id))

    @app.exception_handler(LivenessError)
    async def liveness_unavailable(request: Request, exc: LivenessError):
        # Model fault, not a verdict: never report fake for an inference failure.
        LOGGER.exception("liveness_inference_failed")
        error = ApiError("liveness_unavailable", "Liveness inference is unavailable.", 503)
        return JSONResponse(status_code=503, content=error.body(request.state.request_id))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {"msg": "invalid request"}
        error = ApiError(
            "invalid_request", f"Request validation failed: {first.get('msg', 'invalid request')}", 400
        )
        return JSONResponse(status_code=400, content=error.body(request.state.request_id))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        code = {404: "route_not_found", 405: "method_not_allowed"}.get(
            exc.status_code, "http_error"
        )
        error = ApiError(code, str(exc.detail), exc.status_code)
        return JSONResponse(status_code=exc.status_code, content=error.body(request.state.request_id))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        LOGGER.exception("unhandled error path=%s", request.url.path)
        error = ApiError("internal_error", "The server could not complete the request.", 500)
        return JSONResponse(status_code=500, content=error.body(request.state.request_id))

    def authorize(request: Request) -> None:
        if configured.api_key is None:
            return
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not key or not _constant_equal(key, configured.api_key):
            raise ApiError("unauthorized", "A valid Bearer API key is required.", 401)

    def payload(request: Request, content: dict[str, object], status: int = 200) -> JSONResponse:
        return JSONResponse(status_code=status, content={**content, "request_id": request.state.request_id})

    def analyze(
        loaded: Loaded,
        *,
        embeddings: bool,
        single: bool,
        max_faces: int | None = None,
        apply_liveness: bool = True,
    ):
        return app.state.engine.analyze(
            loaded.pixels,
            require_embeddings=embeddings,
            single_face=single,
            max_faces=max_faces,
            apply_liveness=apply_liveness,
        )

    def usable(faces, *, side: str | None = None):
        """Return the selected face, or raise the documented liveness error."""
        if not faces:
            detail = {"side": side} if side else {}
            message = (
                f"No usable face was detected in {side}."
                if side
                else "No usable face was detected."
            )
            raise ApiError("face_not_found", message, 422, **detail)
        face = faces[0]
        if face.liveness is not None:
            status = face.liveness["status"]
            if status == "input_rejected":
                details = {"liveness": dict(face.liveness)}
                if side:
                    details["side"] = side
                reason = face.liveness.get("reason")
                raise ApiError(
                    "liveness_input_rejected",
                    reason if isinstance(reason, str) and reason.strip()
                    else "Input does not meet liveness requirements.",
                    422,
                    **details,
                )
            if face.liveness["is_live"] is not True and configured.liveness_mode == "normal":
                details = {"liveness": dict(face.liveness)}
                if side:
                    details["side"] = side
                raise ApiError(
                    "liveness_fake",
                    "The face did not pass liveness detection.",
                    422,
                    **details,
                )
        if face.embedding is None:
            raise ApiError(
                "embedding_unavailable",
                "Recognition embedding is unavailable.",
                422,
                **({"liveness": dict(face.liveness)} if face.liveness is not None else {}),
            )
        return face

    async def run(function, *args, **kwargs):
        return await anyio.to_thread.run_sync(partial(function, *args, **kwargs))

    @app.get("/v1/health", tags=["system"])
    async def health(request: Request):
        ready = bool(getattr(app.state, "ready", False))
        return payload(
            request,
            {"status": "ready" if ready else "not_ready", "version": VERSION,
             "auth_enabled": configured.api_key is not None},
            status=200 if ready else 503,
        )

    @app.get("/v1/system", tags=["system"])
    async def system(request: Request):
        authorize(request)
        return payload(
            request,
            {
                "server_version": VERSION,
                "model": app.state.engine.summary(),
                "safe_config": {
                    "default_threshold": configured.default_threshold,
                    "max_detected_faces": configured.max_detected_faces,
                    "max_image_bytes": configured.max_image_bytes,
                    "max_image_pixels": configured.max_image_pixels,
                    "request_timeout_seconds": configured.request_timeout_seconds,
                    "liveness": configured.liveness,
                    "liveness_threshold": configured.liveness_threshold,
                    "liveness_mode": configured.liveness_mode,
                    "liveness_compare_scope": configured.liveness_compare_scope,
                },
            },
        )

    @app.post("/v1/detect", tags=["faces"])
    async def detect(
        request: Request,
        image: UploadFile = File(...),
        max_faces: int | None = Form(default=None, ge=1, le=100),
    ):
        """Detect faces without recognition embeddings."""
        authorize(request)
        started = time.perf_counter()
        loaded = await read_upload(image, configured)
        limit = configured.max_detected_faces if max_faces is None else min(
            configured.max_detected_faces, max_faces
        )
        faces = await run(analyze, loaded, embeddings=False, single=False, max_faces=limit)
        height, width = loaded.pixels.shape[:2]
        return payload(
            request,
            {
                "faces": [face_payload(face, width, height) for face in faces],
                "image": {"width": width, "height": height, "sha256": loaded.sha256},
                "processing_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )

    @app.post("/v1/compare", tags=["faces"])
    async def compare(
        request: Request,
        source: UploadFile = File(...),
        target: UploadFile = File(...),
        threshold: float | None = Form(default=None, ge=0.0, le=1.0),
    ):
        """Compare the selected face in each image by cosine similarity."""
        authorize(request)
        started = time.perf_counter()
        source_loaded, target_loaded = await asyncio.gather(
            read_upload(source, configured), read_upload(target, configured)
        )
        # LIVENESS_COMPARE_SCOPE decides which side is evaluated: both, source, target.
        scope = configured.liveness_compare_scope
        source_faces = await run(
            analyze, source_loaded, embeddings=True, single=True,
            apply_liveness=scope in ("both", "source"),
        )
        target_faces = await run(
            analyze, target_loaded, embeddings=True, single=True,
            apply_liveness=scope in ("both", "target"),
        )
        source_face = usable(source_faces, side="source")
        target_face = usable(target_faces, side="target")
        score = cosine_similarity(source_face.embedding, target_face.embedding)
        selected = configured.default_threshold if threshold is None else threshold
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

    @app.post("/v1/embeddings", tags=["faces"])
    async def embeddings(request: Request, image: UploadFile = File(...)):
        """Generate the selected face's recognition embedding (L2-normalized)."""
        authorize(request)
        started = time.perf_counter()
        loaded = await read_upload(image, configured)
        faces = await run(analyze, loaded, embeddings=True, single=True)
        face = usable(faces)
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
                "model": app.state.engine.summary(),
                "processing_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )

    return app


def _constant_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode(), right.encode())


app = create_app()
