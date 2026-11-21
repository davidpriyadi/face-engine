"""Error types that carry an HTTP mapping.

Same envelope as upstream: {error:{code,message,details}, request_id}.
"""

from __future__ import annotations


class ServiceError(Exception):
    """Base for errors the API layer turns into a JSON response."""

    status = 500
    code = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        **details: object,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code if code is not None else type(self).code
        self.status = status if status is not None else type(self).status
        self.details = details

    def body(self, request_id: str) -> dict[str, object]:
        return {
            "error": {"code": self.code, "message": self.message, "details": self.details},
            "request_id": request_id,
        }


class ApiError(ServiceError):
    """A client-visible failure with an explicit code and status."""

    status = 400
    code = "invalid_request"


class LivenessError(ServiceError):
    """Liveness inference could not run. Never a verdict, always a 503."""

    status = 503
    code = "liveness_unavailable"
