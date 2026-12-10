"""Configuration from environment for the verify orchestrator."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(slots=True)
class Settings:
    backend_url: str
    backend_api_key: str | None
    api_key: str | None
    request_timeout_seconds: float
    max_image_bytes: int
    max_faces: int

    def validate(self) -> None:
        if not self.backend_url.startswith(("http://", "https://")):
            raise ValueError("BACKEND_URL must start with http:// or https://")
        if self.request_timeout_seconds <= 0:
            raise ValueError("REQUEST_TIMEOUT_SECONDS must be positive")
        if self.max_image_bytes < 1:
            raise ValueError("MAX_IMAGE_BYTES must be positive")
        if self.max_faces < 1:
            raise ValueError("MAX_FACES must be positive")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            backend_url=os.getenv("BACKEND_URL", "http://127.0.0.1:9341").rstrip("/"),
            backend_api_key=os.getenv("BACKEND_API_KEY") or None,
            api_key=os.getenv("API_KEY") or None,
            request_timeout_seconds=_float("REQUEST_TIMEOUT_SECONDS", 60.0),
            max_image_bytes=_int("MAX_IMAGE_BYTES", 10 * 1024 * 1024),
            max_faces=_int("MAX_FACES", 5),
        )
