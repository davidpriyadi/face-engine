"""Configuration for the dlib service, read from DLIB_* environment variables.

The prefix keeps this service fully independent from the insightface service:
both can run in the same shell or host without overwriting each other's config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .inference.base import (
    DEFAULT_DETECTION_THRESHOLD,
    DEFAULT_DETECTOR,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_NUM_JITTERS,
    DEFAULT_UPSAMPLE,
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
class DlibSettings:
    models_dir: Path
    shape_predictor_file: str
    recognizer_file: str
    detector: str
    cnn_model_file: str
    upsample: int
    detection_threshold: float
    selection: str
    max_concurrency: int
    num_jitters: int
    default_threshold: float
    max_detected_faces: int
    max_image_bytes: int
    max_image_pixels: int
    request_timeout_seconds: float
    api_key: str | None

    def validate(self) -> None:
        choice("DLIB_DETECTOR", self.detector, {"hog", "cnn"})
        choice("DLIB_SINGLE_FACE_SELECTION", self.selection, {"largest", "center_largest"})
        if not 0.0 <= self.default_threshold <= 1.0:
            raise ValueError("DLIB_DEFAULT_THRESHOLD must be between 0 and 1")
        if not 0.0 <= self.detection_threshold <= 1.0:
            raise ValueError("DLIB_DETECTION_THRESHOLD must be between 0 and 1")
        if not 0 <= self.upsample <= 4:
            raise ValueError("DLIB_UPSAMPLE must be between 0 and 4")
        if not 0 <= self.num_jitters <= 100:
            raise ValueError("DLIB_NUM_JITTERS must be between 0 and 100")
        if self.max_concurrency < 1:
            raise ValueError("DLIB_MAX_CONCURRENCY must be positive")
        if self.max_detected_faces < 1:
            raise ValueError("DLIB_MAX_DETECTED_FACES must be positive")
        if self.max_image_bytes < 1:
            raise ValueError("DLIB_MAX_IMAGE_BYTES must be positive")
        if self.max_image_pixels < 1:
            raise ValueError("DLIB_MAX_IMAGE_PIXELS must be positive")
        if self.request_timeout_seconds <= 0:
            raise ValueError("DLIB_REQUEST_TIMEOUT_SECONDS must be positive")

    @classmethod
    def from_env(cls) -> DlibSettings:
        return cls(
            models_dir=Path(os.getenv("DLIB_MODELS_DIR", "/models/dlib")),
            shape_predictor_file=os.getenv(
                "DLIB_SHAPE_PREDICTOR_FILE",
                "shape_predictor_68_face_landmarks.dat",
            ),
            recognizer_file=os.getenv(
                "DLIB_RECOGNIZER_FILE",
                "dlib_face_recognition_resnet_model_v1.dat",
            ),
            detector=os.getenv("DLIB_DETECTOR", DEFAULT_DETECTOR).strip().lower(),
            cnn_model_file=os.getenv(
                "DLIB_CNN_MODEL_FILE", "mmod_human_face_detector.dat"
            ),
            upsample=_env_int("DLIB_UPSAMPLE", DEFAULT_UPSAMPLE),
            detection_threshold=_env_float(
                "DLIB_DETECTION_THRESHOLD", DEFAULT_DETECTION_THRESHOLD
            ),
            selection=os.getenv("DLIB_SINGLE_FACE_SELECTION", "largest").strip().lower(),
            max_concurrency=_env_int("DLIB_MAX_CONCURRENCY", 1),
            num_jitters=_env_int("DLIB_NUM_JITTERS", DEFAULT_NUM_JITTERS),
            default_threshold=_env_float(
                "DLIB_DEFAULT_THRESHOLD", DEFAULT_MATCH_THRESHOLD
            ),
            max_detected_faces=_env_int("DLIB_MAX_DETECTED_FACES", 100),
            max_image_bytes=_env_int("DLIB_MAX_IMAGE_BYTES", 10 * 1024 * 1024),
            max_image_pixels=_env_int("DLIB_MAX_IMAGE_PIXELS", 40_000_000),
            request_timeout_seconds=_env_float(
                "DLIB_REQUEST_TIMEOUT_SECONDS", 30.0
            ),
            api_key=os.getenv("DLIB_API_KEY") or None,
        )
