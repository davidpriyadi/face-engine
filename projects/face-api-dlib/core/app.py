"""Shared FastAPI factory.

``create_app`` serves one backend at the root (``/v1/...``).
``create_multi_app`` serves several backends on one port, each under its own
prefix (for example ``/insightface/v1/...`` and ``/dlib/v1/...``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Callable, Sequence

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api.routes import build_router
from .contracts import Backend, BackendContext, Settings
from .errors import ApiError, ServiceError

LOGGER = logging.getLogger("core")


@dataclass(slots=True)
class BackendSpec:
    name: str
    prefix: str
    settings: Settings
    factory: Callable[[], Backend]


def _normalize_prefix(prefix: str) -> str:
    value = prefix.strip()
    if not value:
        return ""
    if not value.startswith("/"):
        value = "/" + value
    return value.rstrip("/")


def create_multi_app(
    specs: Sequence[BackendSpec],
    *,
    title: str,
    version: str,
    description: str,
) -> FastAPI:
    if not specs:
        raise ValueError("at least one backend is required")
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"backend names must be unique: {names}")
    prefixes = [_normalize_prefix(spec.prefix) for spec in specs]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"backend prefixes must be unique: {prefixes}")
    timeout = max(spec.settings.request_timeout_seconds for spec in specs)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        contexts: dict[str, BackendContext] = {}
        started: list[Backend] = []
        try:
            for spec in specs:
                backend = spec.factory()
                try:
                    backend.startup()
                except Exception:
                    backend.close()
                    raise
                started.append(backend)
                contexts[spec.name] = BackendContext(
                    settings=spec.settings, backend=backend
                )
                LOGGER.info(
                    "backend %s ready %s",
                    spec.name,
                    json.dumps(backend.summary(), default=str),
                )
            app.state.contexts = contexts
            app.state.settings = (
                specs[0].settings
                if len(specs) == 1
                else {spec.name: spec.settings for spec in specs}
            )
            if len(specs) == 1:
                app.state.backend = contexts[specs[0].name].backend
            app.state.ready = True
            try:
                yield
            finally:
                app.state.ready = False
        finally:
            for backend in reversed(started):
                backend.close()

    app = FastAPI(
        title=title,
        version=version,
        description=description,
        lifespan=lifespan,
    )

    @app.get("/health", include_in_schema=False)
    async def aggregate_health():
        ready = bool(getattr(app.state, "ready", False))
        contexts = getattr(app.state, "contexts", {})
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ready" if ready else "not_ready",
                "version": app.version,
                "backends": sorted(contexts),
            },
        )

    @app.middleware("http")
    async def context(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        try:
            response = await asyncio.wait_for(call_next(request), timeout=timeout)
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

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError):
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

    for spec, prefix in zip(specs, prefixes):
        app.include_router(build_router(spec.name), prefix=prefix)

    return app


def create_app(
    settings: Settings,
    backend_factory: Callable[[], Backend],
    *,
    title: str,
    version: str,
    description: str,
) -> FastAPI:
    """Single-backend compatibility wrapper; routes stay at ``/v1/...``."""
    return create_multi_app(
        [BackendSpec("default", "", settings, backend_factory)],
        title=title,
        version=version,
        description=description,
    )
