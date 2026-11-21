"""Detected-face value object. Plain data, no model access."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class Face:
    bbox: tuple[float, float, float, float]
    detection_score: float
    landmarks: np.ndarray | None = None
    embedding: np.ndarray | None = None
    quality_score: float = 0.0
    sharpness: float = 0.0
    brightness: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    liveness: dict[str, object] | None = None

    @property
    def area(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0]) * max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def has_landmarks(self) -> bool:
        return (
            self.landmarks is not None
            and self.landmarks.shape == (5, 2)
            and bool(np.isfinite(self.landmarks).all())
        )
