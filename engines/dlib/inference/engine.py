"""Engine: owns dlib models and orchestrates detect -> embed."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import dlib
import numpy as np
from core.concurrency import Limiter
from core.quality import enrich_quality
from core.types import Face

from .base import (
    DEFAULT_DETECTION_THRESHOLD,
    DEFAULT_DETECTOR,
    DEFAULT_MAX_DISTANCE,
    DEFAULT_NUM_JITTERS,
    DEFAULT_UPSAMPLE,
    distance_similarity,
)
from .detector import DlibDetector
from .recognizer import DlibRecognizer

LOGGER = logging.getLogger("engines.dlib.engine")


class DlibEngine:
    """All state that needs a dlib model lives here. One instance per process."""

    def __init__(
        self,
        models_dir: Path | str,
        *,
        shape_predictor_file: str = "shape_predictor_68_face_landmarks.dat",
        recognizer_file: str = "dlib_face_recognition_resnet_model_v1.dat",
        detector: str = DEFAULT_DETECTOR,
        cnn_model_file: str = "mmod_human_face_detector.dat",
        upsample: int = DEFAULT_UPSAMPLE,
        detection_threshold: float = DEFAULT_DETECTION_THRESHOLD,
        selection: str = "largest",
        max_concurrency: int = 1,
        num_jitters: int = DEFAULT_NUM_JITTERS,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.shape_predictor_file = shape_predictor_file
        self.recognizer_file = recognizer_file
        self.detector_kind = detector
        self.cnn_model_file = cnn_model_file
        self.upsample = int(upsample)
        self.detection_threshold = float(detection_threshold)
        self.selection = selection
        self.max_concurrency = int(max_concurrency)
        self.num_jitters = int(num_jitters)

        self._lock = threading.RLock()
        self._limiter: Limiter | None = None
        self._detector: DlibDetector | None = None
        self._recognizer: DlibRecognizer | None = None

    # ---- lifecycle -----------------------------------------------------

    def startup(self) -> None:
        with self._lock:
            if self._detector is not None:
                return
            shape_path = self.models_dir / self.shape_predictor_file
            rec_path = self.models_dir / self.recognizer_file
            required = [shape_path, rec_path]
            if self.detector_kind == "cnn":
                required.append(self.models_dir / self.cnn_model_file)
            for path in required:
                if not path.is_file():
                    raise RuntimeError(f"model file missing: {path}")

            self._detector = DlibDetector(
                kind=self.detector_kind,
                shape_predictor_file=shape_path,
                cnn_model_file=(
                    self.models_dir / self.cnn_model_file
                    if self.detector_kind == "cnn"
                    else None
                ),
                upsample=self.upsample,
                threshold=self.detection_threshold,
            )
            self._recognizer = DlibRecognizer(
                rec_path, num_jitters=self.num_jitters
            )
            self._limiter = Limiter(self.max_concurrency)

    def close(self) -> None:
        with self._lock:
            if self._limiter is not None:
                self._limiter.close()
            self._detector = self._recognizer = None

    # ---- introspection -------------------------------------------------

    @property
    def embedding_dimension(self) -> int:
        return DlibRecognizer.dimension

    @property
    def provider(self) -> str:
        return "CUDA" if dlib.DLIB_USE_CUDA else "CPU"

    def similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        return distance_similarity(left, right)

    def session_report(self) -> list[dict[str, object]]:
        return [
            {
                "name": "detector",
                "backend": "dlib",
                "kind": self.detector_kind,
                "upsample": self.upsample,
                "threshold": self.detection_threshold,
                "provider": self.provider,
            },
            {
                "name": "recognizer",
                "backend": "dlib",
                "model": self.recognizer_file,
                "embedding_dimension": self.embedding_dimension,
                "num_jitters": self.num_jitters,
                "provider": self.provider,
            },
        ]

    def summary(self) -> dict[str, object]:
        return {
            "backend": "dlib",
            "models_dir": str(self.models_dir),
            "detector": self.detector_kind,
            "detector_model": (
                self.cnn_model_file if self.detector_kind == "cnn" else "HOG (built-in)"
            ),
            "shape_predictor": self.shape_predictor_file,
            "recognizer": self.recognizer_file,
            "provider": self.provider,
            "cuda_available": bool(dlib.DLIB_USE_CUDA),
            "embedding_dimension": self.embedding_dimension,
            "match_metric": "1 - euclidean_distance",
            "match_distance_threshold": DEFAULT_MAX_DISTANCE,
            "detector_upsample": self.upsample,
            "detector_threshold": self.detection_threshold,
            "single_face_selection": self.selection,
            "num_jitters": self.num_jitters,
            "concurrency": self._limiter.summary() if self._limiter else None,
        }

    # ---- inference -----------------------------------------------------

    def analyze(
        self,
        image: np.ndarray,
        *,
        require_embeddings: bool = True,
        max_faces: int | None = None,
        single_face: bool = False,
    ) -> list[Face]:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
            or image.dtype != np.uint8
        ):
            raise ValueError("image must be a non-empty BGR uint8 array with three channels")
        if self._limiter is None or self._detector is None or self._recognizer is None:
            raise RuntimeError("engine not started")

        with self._limiter:
            height, width = image.shape[:2]
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            faces = self._detector.detect(image_rgb, height, width)
            if single_face and faces:
                faces = [self._detector.select(faces, width, height, self.selection)]
            # Slice before quality/embedding: aligned crops and Laplacian are the
            # expensive parts.
            if max_faces is not None:
                faces = faces[:max_faces]
            for face in faces:
                enrich_quality(image, face)
            if require_embeddings:
                for face in faces:
                    embedding = self._recognizer.embed(image_rgb, face)
                    if embedding is not None:
                        face.embedding = embedding
            return faces
