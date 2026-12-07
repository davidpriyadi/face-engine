"""Shared constants and scoring helpers for the dlib backend."""

from __future__ import annotations

import numpy as np

DEFAULT_DETECTOR = "cnn"
DEFAULT_UPSAMPLE = 1
DEFAULT_NUM_JITTERS = 0
DEFAULT_DETECTION_THRESHOLD = 0.0
# dlib's canonical match threshold is Euclidean distance 0.6. The REST field is
# "similarity", so expose 1 - distance and use 0.4 as the equivalent default.
DEFAULT_MATCH_THRESHOLD = 0.4
DEFAULT_MAX_DISTANCE = 0.6


def distance_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Convert dlib's Euclidean distance to a higher-is-better similarity."""
    left = np.asarray(left, dtype=np.float32).reshape(-1)
    right = np.asarray(right, dtype=np.float32).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("embedding dimensions do not match")
    distance = float(np.linalg.norm(left - right))
    return float(np.clip(1.0 - distance, -1.0, 1.0))
