"""API error type with the same envelope as the face backends."""

from __future__ import annotations


class ApiError(Exception):
    def __init__(self, message: str, *, code: str, status: int, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.details = details

    def body(self, request_id: str) -> dict[str, object]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            },
            "request_id": request_id,
        }
