"""Configuration from the environment, validated once at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .inference.base import (
    DEFAULT_DET_THRESHOLD,
    DEFAULT_NMS_THRESHOLD,
    DEFAULT_PROVIDER,
    DEFAULT_SIZES,
    parse_sizes,
    resolve_providers,
)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def choice(name: str, value: str, allowed: set[str]) -> str:
    """Validate an enum value. Garbage is an error, never a silent fallback."""
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return value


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
    intra_op_threads: int
    providers: tuple[str, ...]
    api_key: str | None
    default_threshold: float
    max_detected_faces: int
    max_image_bytes: int
    max_image_pixels: int
    request_timeout_seconds: float

    def validate(self) -> None:
        choice("SINGLE_FACE_SELECTION", self.selection, {"largest", "center_largest"})
        if not 0.0 <= self.default_threshold <= 1.0:
            raise ValueError("DEFAULT_THRESHOLD must be between 0 and 1")
        if not 0.0 < self.det_threshold <= 1.0:
            raise ValueError("DET_THRESHOLD must be in (0, 1]")
        if not 0.0 < self.nms_threshold <= 1.0:
            raise ValueError("DET_NMS_THRESHOLD must be in (0, 1]")
        if self.max_concurrency < 1:
            raise ValueError("MAX_CONCURRENCY must be positive")
        if not 0 <= self.intra_op_threads <= 256:
            raise ValueError("INTRA_OP_THREADS must be 0 (auto) or 1..256")
        if self.request_timeout_seconds <= 0:
            raise ValueError("REQUEST_TIMEOUT_SECONDS must be positive")
        if not self.providers:
            raise ValueError("no ONNX execution provider is available")
        resolve_providers(self.providers)  # fail fast if CUDA was asked for and is absent

    @property
    def provider(self) -> str:
        """The provider that will actually be used first."""
        return self.providers[0]

    @classmethod
    def from_env(cls) -> Settings:
        requested = os.getenv("EXECUTION_PROVIDER")
        return cls(
            models_dir=Path(os.getenv("MODELS_DIR", "/root/.insightface/models/buffalo_l")),
            det_file=os.getenv("DET_FILE", "det_10g.onnx"),
            rec_file=os.getenv("REC_FILE", "w600k_r50.onnx"),
            sizes=parse_sizes(os.getenv("DET_SIZES")),
            det_threshold=_env_float("DET_THRESHOLD", DEFAULT_DET_THRESHOLD),
            nms_threshold=_env_float("DET_NMS_THRESHOLD", DEFAULT_NMS_THRESHOLD),
            selection=os.getenv("SINGLE_FACE_SELECTION", "largest").strip().lower(),
            max_concurrency=_env_int("MAX_CONCURRENCY", 4),
            intra_op_threads=_env_int("INTRA_OP_THREADS", 0),
            providers=tuple(
                resolve_providers(
                    (requested,) if requested else DEFAULT_PROVIDERS_FALLBACK
                )
            ),
            api_key=os.getenv("API_KEY") or None,
            default_threshold=_env_float("DEFAULT_THRESHOLD", 0.4),
            max_detected_faces=_env_int("MAX_DETECTED_FACES", 100),
            max_image_bytes=_env_int("MAX_IMAGE_BYTES", 10 * 1024 * 1024),
            max_image_pixels=_env_int("MAX_IMAGE_PIXELS", 40_000_000),
            request_timeout_seconds=_env_float("REQUEST_TIMEOUT_SECONDS", 30.0),
        )


# Checked lazily so this module imports before onnxruntime is touched.
DEFAULT_PROVIDERS_FALLBACK = (DEFAULT_PROVIDER,)

assert DEFAULT_SIZES  # re-exported for tests
