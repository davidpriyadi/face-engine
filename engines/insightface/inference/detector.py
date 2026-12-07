"""SCRFD detector wrapper with multi-size detection and one global NMS pass."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import onnxruntime as ort
from insightface.model_zoo.scrfd import SCRFD

from core.quality import enrich_quality
from core.types import Face

from .base import DEFAULT_DET_THRESHOLD, DEFAULT_NMS_THRESHOLD, DEFAULT_SIZES


class Detector:
    """Detect faces at several input sizes, then merge the candidates."""

    def __init__(
        self,
        model_file: Path,
        session: ort.InferenceSession,
        *,
        sizes: tuple[tuple[int, int], ...] = DEFAULT_SIZES,
        threshold: float = DEFAULT_DET_THRESHOLD,
        nms_threshold: float = DEFAULT_NMS_THRESHOLD,
    ) -> None:
        if not sizes:
            raise ValueError("at least one detector input size is required")
        self.model_file = Path(model_file)
        self.session = session
        self.sizes = tuple((int(w), int(h)) for w, h in sizes)
        self.threshold = float(threshold)
        self.nms_threshold = float(nms_threshold)
        self.model = SCRFD(model_file=str(self.model_file), session=session)
        # Keep the session providers intact regardless of the GPU index: the
        # provider list, not ctx_id, decides where inference runs.
        self.model.prepare(0, det_thresh=self.threshold, nms_thresh=self.nms_threshold)

    @property
    def input_name(self) -> str:
        return self.model.input_name

    def detect(self, image: np.ndarray) -> list[Face]:
        height, width = image.shape[:2]
        boxes_batches: list[np.ndarray] = []
        point_batches: list[np.ndarray] = []
        for size in self.sizes:
            # Per-request copy keeps SCRFD's anchor cache and thresholds private.
            detector = copy.copy(self.model)
            detector.center_cache = dict(self.model.center_cache)
            detector.det_thresh = self.threshold
            detector.nms_thresh = self.nms_threshold
            boxes, keypoints = detector.detect(image, input_size=size, max_num=0)
            if boxes.size:
                boxes_batches.append(boxes)
                # Models without a landmark head return None; keep batches aligned.
                point_batches.append(
                    keypoints if keypoints is not None else np.full((len(boxes), 5, 2), np.nan)
                )
        if not boxes_batches:
            return []

        merged = np.vstack(boxes_batches)
        points = np.vstack(point_batches)
        order = merged[:, 4].argsort()[::-1]
        merged, points = merged[order], points[order]
        keep = self.model.nms(merged)
        merged, points = merged[keep], points[keep]

        faces: list[Face] = []
        for row, keypoint in zip(merged, points):
            score = float(np.clip(row[4], 0.0, 1.0))
            if score < self.threshold:
                continue
            face = Face(
                bbox=(
                    float(np.clip(row[0], 0, width)),
                    float(np.clip(row[1], 0, height)),
                    float(np.clip(row[2], 0, width)),
                    float(np.clip(row[3], 0, height)),
                ),
                detection_score=score,
                landmarks=np.asarray(keypoint, dtype=np.float32),
            )
            enrich_quality(image, face)
            faces.append(face)
        faces.sort(key=lambda item: item.area, reverse=True)
        return faces

    def select(self, faces: list[Face], image: np.ndarray, strategy: str) -> Face:
        """Pick one face. Upstream weights area against distance from center."""
        height, width = image.shape[:2]
        if strategy == "largest":
            return faces[0]
        if strategy != "center_largest":
            raise ValueError(f"unsupported selection strategy: {strategy}")

        def score(face: Face) -> float:
            left, top, right, bottom = face.bbox
            return face.area - 2.0 * (
                ((left + right - width) * 0.5) ** 2 + ((top + bottom - height) * 0.5) ** 2
            )

        return max(faces, key=score)

    def warm_up(self) -> None:
        for width, height in self.sizes:
            blob = np.zeros((1, 3, height, width), dtype=np.float32)
            self.session.run(None, {self.input_name: blob})
