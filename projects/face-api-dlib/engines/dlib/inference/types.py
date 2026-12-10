"""dlib-specific state attached to a backend-neutral Face."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class DlibFaceData:
    # dlib.full_object_detection, reused by the descriptor model.
    shape: object
    # All 68 points are needed by dlib's descriptor model.
    full_landmarks: np.ndarray

    @property
    def has_full_landmarks(self) -> bool:
        return (
            self.full_landmarks.shape == (68, 2)
            and bool(np.isfinite(self.full_landmarks).all())
        )
