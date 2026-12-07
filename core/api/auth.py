"""Optional single-key Bearer auth. Constant-time compare, no key = open."""

from __future__ import annotations

import hmac

from fastapi import Request

from ..errors import ApiError


def constant_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode(), right.encode())


def authorize(request: Request, api_key: str | None) -> None:
    if api_key is None:
        return
    scheme, _, key = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not key or not constant_equal(key, api_key):
        raise ApiError("A valid Bearer API key is required.", code="unauthorized", status=401)
