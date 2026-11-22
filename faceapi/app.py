"""App factory: lifespan, middleware, exception handlers, router mount."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .api import routes
from .config import Settings
from .errors import ApiError, LivenessError, ServiceError
from .inference.engine import Engine
from .inference.liveness import resolve_model

LOGGER = logging.getLogger("faceapi")


def create_app(settings: Settings | None = None) -> FastAPI:
    configured = settings or Settings.from_env()
    configured.validate()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        liveness_path = None
        if configured.liveness:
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
            intra_op_threads=configured.intra_op_threads,
            providers=configured.providers,
            liveness_path=liveness_path,
            liveness_threshold=configured.liveness_threshold,
            liveness_mode=configured.liveness_mode,
        )
        engine.startup()
        app.state.engine = engine
        app.state.settings = configured
        app.state.ready = True
        LOGGER.info("ready %s", json.dumps(engine.summary(), default=str))
        try:
            yield
        finally:
            app.state.ready = False
            engine.close()

    app = FastAPI(
        title="Face API",
        version=__version__,
        description=(
            "Self-hosted face detection, comparison and embeddings "
            "(SCRFD + ArcFace), with optional liveness."
        ),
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
            error = ApiError(
                "The request timed out.", code="request_timeout", status=503
            )
            response = JSONResponse(
                status_code=503, content=error.body(request.state.request_id)
            )
        response.headers["x-request-id"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError):
        if isinstance(exc, LivenessError):
            # Model fault, not a verdict: never report fake for an inference failure.
            LOGGER.exception("liveness_inference_failed")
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
        LOGGER.exception("unhandled error path=%s", request.url.path)
        error = ApiError(
            "The server could not complete the request.", code="internal_error", status=500
        )
        return JSONResponse(status_code=500, content=error.body(request.state.request_id))

    app.include_router(routes.router)
    return app
