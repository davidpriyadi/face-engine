"""dlib detector + 68-point shape predictor.

HOG is the default because it needs no extra model. The CNN MMOD detector can be
selected with DLIB_DETECTOR=cnn; both use the same shape predictor and therefore
produce the same 68-point landmark structure.
"""

from __future__ import annotations

from pathlib import Path

import dlib
import numpy as np
from core.types import Face

from .base import DEFAULT_DETECTION_THRESHOLD, DEFAULT_UPSAMPLE
from .types import DlibFaceData

# dlib's 68-point layout: eye centres, nose tip, mouth corners.
_LEFT_EYE = range(36, 42)
_RIGHT_EYE = range(42, 48)
_NOSE_TIP = 30
_MOUTH_LEFT = 48
_MOUTH_RIGHT = 54


class DlibDetector:
    def __init__(
        self,
        *,
        kind: str,
        shape_predictor_file: Path,
        cnn_model_file: Path | None = None,
        upsample: int = DEFAULT_UPSAMPLE,
        threshold: float = DEFAULT_DETECTION_THRESHOLD,
    ) -> None:
        if kind not in {"hog", "cnn"}:
            raise ValueError(f"unsupported dlib detector: {kind}")
        self.kind = kind
        self.upsample = int(upsample)
        self.threshold = float(threshold)
        self.shape_predictor_file = Path(shape_predictor_file)
        self.cnn_model_file = Path(cnn_model_file) if cnn_model_file else None

        self.shape_predictor = dlib.shape_predictor(str(self.shape_predictor_file))
        if kind == "hog":
            self.detector = dlib.get_frontal_face_detector()
        else:
            if self.cnn_model_file is None:
                raise ValueError("cnn detector selected without a model file")
            self.detector = dlib.cnn_face_detection_model_v1(str(self.cnn_model_file))

    def detect(self, image_rgb: np.ndarray, image_height: int, image_width: int) -> list[Face]:
        """Run the detector and attach both 68-point and 5-point landmarks."""
        if self.kind == "hog":
            rects, scores, _ = self.detector.run(
                image_rgb, self.upsample, 0.0
            )
            candidates = zip(rects, scores)
        else:
            detections = self.detector(image_rgb, self.upsample)
            candidates = ((item.rect, item.confidence) for item in detections)

        faces: list[Face] = []
        for rect, raw_score in candidates:
            score = float(raw_score)
            if score < self.threshold:
                continue
            left = max(0, int(rect.left()))
            top = max(0, int(rect.top()))
            right = min(image_width, int(rect.right()) + 1)
            bottom = min(image_height, int(rect.bottom()) + 1)
            if right <= left or bottom <= top:
                continue

            shape = self.shape_predictor(image_rgb, rect)
            points = np.asarray(
                [[point.x, point.y] for point in shape.parts()], dtype=np.float32
            )
            if points.shape != (68, 2):
                continue

            landmarks = np.asarray(
                [
                    points[list(_LEFT_EYE)].mean(axis=0),
                    points[list(_RIGHT_EYE)].mean(axis=0),
                    points[_NOSE_TIP],
                    points[_MOUTH_LEFT],
                    points[_MOUTH_RIGHT],
                ],
                dtype=np.float32,
            )
            faces.append(
                Face(
                    bbox=(float(left), float(top), float(right), float(bottom)),
                    detection_score=float(np.clip(score, 0.0, 1.0)),
                    landmarks=landmarks,
                    backend_data=DlibFaceData(shape=shape, full_landmarks=points),
                )
            )

        faces.sort(key=lambda item: item.area, reverse=True)
        return faces

    def select(self, faces: list[Face], width: int, height: int, strategy: str) -> Face:
        """Pick one face. Same strategies as the insightface service."""
        if strategy == "largest":
            return faces[0]
        if strategy != "center_largest":
            raise ValueError(f"unsupported selection strategy: {strategy}")

        def score(face: Face) -> float:
            left, top, right, bottom = face.bbox
            return face.area - 2.0 * (
                ((left + right - width) * 0.5) ** 2
                + ((top + bottom - height) * 0.5) ** 2
            )

        return max(faces, key=score)
