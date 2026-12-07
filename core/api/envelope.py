"""Response helpers: every body carries request_id."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse


def payload(
    request: Request, content: dict[str, object], status: int = 200
) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={**content, "request_id": request.state.request_id}
    )
