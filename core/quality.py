"""Quality heuristics, ported verbatim from upstream inference/quality.py."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .types import Face


def enrich_quality(image: np.ndarray, face: Face) -> None:
    """Populate brightness, sharpness, pose and the blended quality score."""
    image_height, image_width = image.shape[:2]
    left, top, right, bottom = face.bbox
    x1, y1 = max(0, int(math.floor(left))), max(0, int(math.floor(top)))
    x2 = min(image_width, int(math.ceil(right)))
    y2 = min(image_height, int(math.ceil(bottom)))
    crop = image[y1:y2, x1:x2]
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        face.brightness = float(np.clip(np.mean(gray) / 255.0, 0.0, 1.0))
        laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        face.sharpness = float(np.clip(1.0 - math.exp(-laplacian_variance / 100.0), 0, 1))

    if face.has_landmarks:
        points = face.landmarks.astype(np.float64)
        eyes_midpoint = (points[0] + points[1]) / 2.0
        mouth_midpoint = (points[3] + points[4]) / 2.0
        eye_delta = points[1] - points[0]
        eye_distance = max(float(np.linalg.norm(eye_delta)), 1e-6)
        face.roll = float(np.degrees(np.arctan2(eye_delta[1], eye_delta[0])))
        face.yaw = float((points[2, 0] - eyes_midpoint[0]) / eye_distance * 90.0)
        vertical = max(float(mouth_midpoint[1] - eyes_midpoint[1]), 1e-6)
        face.pitch = float(((points[2, 1] - eyes_midpoint[1]) / vertical - 0.45) * 90.0)

    face_width = max(0.0, right - left)
    face_height = max(0.0, bottom - top)
    size_score = float(np.clip(min(face_width, face_height) / 80.0, 0.0, 1.0))
    brightness_score = float(np.clip(1.0 - abs(face.brightness - 0.5) / 0.5, 0.0, 1.0))
    pose_score = float(
        np.clip(1.0 - max(abs(face.yaw), abs(face.pitch), abs(face.roll)) / 90.0, 0.0, 1.0)
    )
    face.quality_score = float(
        np.clip(
            0.35 * face.detection_score
            + 0.25 * face.sharpness
            + 0.15 * brightness_score
            + 0.15 * size_score
            + 0.10 * pose_score,
            0.0,
            1.0,
        )
    )
