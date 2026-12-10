"""Face verify orchestrator: detect both images, then compare them.

It is a thin service in front of an existing face backend (InsightFace by
default). ``POST /v1/verify`` performs:

    1. POST {BACKEND_URL}/v1/detect  for source and target (in parallel)
    2. POST {BACKEND_URL}/v1/compare for the pair

and returns both stages in one response. Detection is intentionally run first
so a request without a usable face fails before the compare call.
"""

from __future__ import annotations

import asyncio
import hmac
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend import BackendClient
from errors import ApiError
from settings import Settings

SETTINGS = Settings.from_env()
SETTINGS.validate()

CHUNK = 1024 * 1024
VERSION = "0.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.backend = BackendClient(
        SETTINGS.backend_url,
        SETTINGS.request_timeout_seconds,
        SETTINGS.backend_api_key,
    )
    app.state.ready = True
    try:
        yield
    finally:
        app.state.ready = False
        await app.state.backend.close()


app = FastAPI(
    title="Face Verify Orchestrator",
    version=VERSION,
    description=(
        "Runs face detection first, then face comparison, against an existing "
        "InsightFace backend. One request, two stages, combined response."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def authorize(request: Request) -> None:
    if SETTINGS.api_key is None:
        return
    scheme, _, key = request.headers.get("authorization", "").partition(" ")
    if (
        scheme.lower() != "bearer"
        or not key
        or not hmac.compare_digest(key.encode(), SETTINGS.api_key.encode())
    ):
        raise ApiError(
            "A valid Bearer API key is required.", code="unauthorized", status=401
        )


def payload(
    request: Request, content: dict[str, object], status: int = 200
) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={**content, "request_id": request.state.request_id}
    )


async def read_upload(upload: UploadFile, side: str) -> tuple[str, bytes, str]:
    chunks = bytearray()
    while chunk := await upload.read(CHUNK):
        if len(chunks) + len(chunk) > SETTINGS.max_image_bytes:
            raise ApiError(
                "The image exceeds the configured byte limit.",
                code="image_too_large",
                status=413,
                side=side,
            )
        chunks.extend(chunk)
    if not chunks:
        raise ApiError(
            "The image is empty.", code="invalid_image", status=422, side=side
        )
    return (
        upload.filename or f"{side}.jpg",
        bytes(chunks),
        upload.content_type or "application/octet-stream",
    )


def detection_summary(detection: dict) -> dict[str, object]:
    faces = detection.get("faces") or []
    return {
        "face_count": len(faces),
        "top_face": faces[0] if faces else None,
        "image": detection.get("image"),
        "processing_ms": detection.get("processing_ms"),
        "request_id": detection.get("request_id"),
    }


# ---------------------------------------------------------------------------
# Middleware / error handling
# ---------------------------------------------------------------------------


@app.middleware("http")
async def request_context(request: Request, call_next):
    request.state.request_id = str(uuid.uuid4())
    try:
        response = await asyncio.wait_for(
            call_next(request), timeout=SETTINGS.request_timeout_seconds
        )
    except asyncio.TimeoutError:
        error = ApiError(
            "The request timed out.", code="request_timeout", status=503
        )
        response = JSONResponse(
            status_code=503, content=error.body(request.state.request_id)
        )
    response.headers["x-request-id"] = request.state.request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(ApiError)
async def api_error(request: Request, exc: ApiError):
    return JSONResponse(
        status_code=exc.status, content=exc.body(request.state.request_id)
    )


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {"msg": "invalid request"}
    error = ApiError(
        f"Request validation failed: {first.get('msg', 'invalid request')}",
        code="invalid_request",
        status=400,
        loc=list(first.get("loc", ())),
    )
    return JSONResponse(
        status_code=400, content=error.body(request.state.request_id)
    )


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    code = {404: "route_not_found", 405: "method_not_allowed"}.get(
        exc.status_code, "http_error"
    )
    error = ApiError(str(exc.detail), code=code, status=exc.status_code)
    return JSONResponse(
        status_code=exc.status_code, content=error.body(request.state.request_id)
    )


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    error = ApiError(
        "The service could not complete the request.",
        code="internal_error",
        status=500,
    )
    return JSONResponse(
        status_code=500, content=error.body(request.state.request_id)
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", include_in_schema=False)
async def health(request: Request):
    code, body = await request.app.state.backend.health()
    ready = bool(getattr(request.app.state, "ready", False)) and (
        code == 200 and body.get("status") == "ready"
    )
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "not_ready",
            "service": "face-verify",
            "version": VERSION,
            "backend": SETTINGS.backend_url,
            "backend_status": body.get("status", "unreachable"),
            "backend_ready": code == 200 and body.get("status") == "ready",
        },
    )


@app.get("/v1/health", tags=["system"])
async def v1_health(request: Request):
    return await health(request)


@app.get("/v1/system", tags=["system"])
async def system(request: Request):
    authorize(request)
    return payload(
        request,
        {
            "service": "face-verify",
            "version": VERSION,
            "backend_url": SETTINGS.backend_url,
            "backend": await request.app.state.backend.system(),
        },
    )


@app.post("/v1/verify", tags=["faces"])
async def verify(
    request: Request,
    source: UploadFile = File(...),
    target: UploadFile = File(...),
    threshold: float | None = Form(default=None, ge=0.0, le=1.0),
):
    """Detect faces in both images, then compare the selected faces."""
    authorize(request)
    started = time.perf_counter()

    source_file, target_file = await asyncio.gather(
        read_upload(source, "source"), read_upload(target, "target")
    )

    detect_started = time.perf_counter()
    source_detection, target_detection = await asyncio.gather(
        request.app.state.backend.detect(*source_file, SETTINGS.max_faces),
        request.app.state.backend.detect(*target_file, SETTINGS.max_faces),
    )
    detect_ms = (time.perf_counter() - detect_started) * 1000

    for side, detection in (
        ("source", source_detection),
        ("target", target_detection),
    ):
        if not detection.get("faces"):
            raise ApiError(
                f"No usable face was detected in {side}.",
                code="face_not_found",
                status=422,
                side=side,
            )

    compare_started = time.perf_counter()
    comparison = await request.app.state.backend.compare(
        source_file, target_file, threshold
    )
    compare_ms = (time.perf_counter() - compare_started) * 1000

    return payload(
        request,
        {
            "matched": comparison.get("matched"),
            "similarity": comparison.get("similarity"),
            "threshold": comparison.get("threshold"),
            "detection": {
                "source": detection_summary(source_detection),
                "target": detection_summary(target_detection),
            },
            "comparison": comparison,
            "timings": {
                "detect_ms": round(detect_ms, 3),
                "compare_ms": round(compare_ms, 3),
                "total_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        },
    )
