"""Wire format for a face. Matches upstream byte-for-byte on the shared fields."""

from __future__ import annotations

import numpy as np

from ..inference.types import Face


def clamp01(value: float) -> float:
    return round(float(np.clip(value, 0.0, 1.0)), 6)


def face_payload(face: Face, width: int, height: int) -> dict[str, object]:
    left, top, right, bottom = face.bbox
    x = max(0, min(width, int(round(left))))
    y = max(0, min(height, int(round(top))))
    x2 = max(x, min(width, int(round(right))))
    y2 = max(y, min(height, int(round(bottom))))
    box_w, box_h = x2 - x, y2 - y
    sharpness, brightness = clamp01(face.sharpness), clamp01(face.brightness)
    pose = clamp01(1.0 - min(1.0, (abs(face.yaw) + abs(face.pitch) + abs(face.roll)) / 135.0))
    landmarks = []
    if face.landmarks is not None and np.isfinite(face.landmarks).all():
        landmarks = [
            [round(float(px), 3), round(float(py), 3)] for px, py in face.landmarks
        ]
    return {
        "bbox": {
            "pixels": {"x": x, "y": y, "width": box_w, "height": box_h},
            "normalized": {
                "left": round(x / width, 8),
                "top": round(y / height, 8),
                "width": round(box_w / width, 8),
                "height": round(box_h / height, 8),
            },
        },
        "landmarks": landmarks,
        "detection_score": clamp01(face.detection_score),
        "quality": {
            "score": clamp01(face.quality_score),
            "sharpness": sharpness,
            "brightness": brightness,
            "pose": pose,
        },
        **({"liveness": dict(face.liveness)} if face.liveness is not None else {}),
    }
