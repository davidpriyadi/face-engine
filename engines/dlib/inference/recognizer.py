"""dlib face-recognition ResNet: 68-point shape -> 128-dim embedding."""

from __future__ import annotations

from pathlib import Path

import dlib
import numpy as np
from core.types import Face

from .base import DEFAULT_NUM_JITTERS
from .types import DlibFaceData


class DlibRecognizer:
    dimension = 128

    def __init__(
        self,
        model_file: Path,
        *,
        num_jitters: int = DEFAULT_NUM_JITTERS,
    ) -> None:
        self.model_file = Path(model_file)
        self.num_jitters = int(num_jitters)
        self.model = dlib.face_recognition_model_v1(str(self.model_file))

    def embed(self, image_rgb: np.ndarray, face: Face) -> np.ndarray | None:
        """Compute dlib's 128-dim descriptor (kept raw; dlib compares by distance)."""
        data = face.backend_data
        if not isinstance(data, DlibFaceData) or not data.has_full_landmarks:
            return None
        descriptor = self.model.compute_face_descriptor(
            image_rgb, data.shape, self.num_jitters
        )
        vector = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
            return None
        return vector
