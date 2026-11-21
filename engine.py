"""SCRFD detector + ArcFace recognizer, one shared ONNX session each.

Multi-size detection: every configured input size is run, candidates are mapped
back to source pixels, then one global NMS pass keeps the survivors.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.model_zoo.arcface_onnx import ArcFaceONNX
from insightface.model_zoo.scrfd import SCRFD
from insightface.utils import face_align

DEFAULT_SIZES = ((96, 96), (512, 512))
DEFAULT_DET_THRESHOLD = 0.50
DEFAULT_NMS_THRESHOLD = 0.40


def parse_sizes(raw: str | None) -> tuple[tuple[int, int], ...]:
    if not raw:
        return DEFAULT_SIZES
    sizes = []
    for chunk in raw.split(","):
        width, _, height = chunk.strip().lower().partition("x")
        sizes.append((int(width), int(height)))
    if not sizes or any(w <= 0 or h <= 0 for w, h in sizes):
        raise ValueError(f"invalid DET_SIZES: {raw!r}")
    return tuple(sizes)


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


def enrich_quality(image: np.ndarray, face: Face) -> None:
    height, width = image.shape[:2]
    left, top, right, bottom = face.bbox
    crop = image[
        max(0, int(np.floor(top))) : min(height, int(np.ceil(bottom))),
        max(0, int(np.floor(left))) : min(width, int(np.ceil(right))),
    ]
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        face.brightness = float(np.clip(np.mean(gray) / 255.0, 0.0, 1.0))
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        face.sharpness = float(np.clip(1.0 - np.exp(-variance / 100.0), 0.0, 1.0))

    if (
        face.landmarks is not None
        and face.landmarks.shape == (5, 2)
        and np.isfinite(face.landmarks).all()
    ):
        points = face.landmarks.astype(np.float64)
        eyes = (points[0] + points[1]) / 2.0
        mouth = (points[3] + points[4]) / 2.0
        eye_delta = points[1] - points[0]
        eye_distance = max(float(np.linalg.norm(eye_delta)), 1e-6)
        face.roll = float(np.degrees(np.arctan2(eye_delta[1], eye_delta[0])))
        face.yaw = float((points[2, 0] - eyes[0]) / eye_distance * 90.0)
        vertical = max(float(mouth[1] - eyes[1]), 1e-6)
        face.pitch = float(((points[2, 1] - eyes[1]) / vertical - 0.45) * 90.0)

    size_score = float(np.clip(min(max(0.0, right - left), max(0.0, bottom - top)) / 80.0, 0.0, 1.0))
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


class Limiter:
    """Bound concurrent model work; queued requests just wait."""

    def __init__(self, max_concurrency: int) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self.max_concurrency = max_concurrency
        self._condition = threading.Condition()
        self._active = 0
        self._peak = 0
        self._closed = False

    def __enter__(self) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("engine closed")
            while self._active >= self.max_concurrency:
                self._condition.wait()
                if self._closed:
                    raise RuntimeError("engine closed")
            self._active += 1
            self._peak = max(self._peak, self._active)

    def __exit__(self, *_exc: object) -> None:
        with self._condition:
            self._active -= 1
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def summary(self) -> dict[str, int]:
        with self._condition:
            return {
                "max_concurrency": self.max_concurrency,
                "active": self._active,
                "peak_active": self._peak,
            }


@dataclass
class Engine:
    models_dir: Path
    det_file: str = "det_10g.onnx"
    rec_file: str = "w600k_r50.onnx"
    sizes: tuple[tuple[int, int], ...] = DEFAULT_SIZES
    det_threshold: float = DEFAULT_DET_THRESHOLD
    nms_threshold: float = DEFAULT_NMS_THRESHOLD
    selection: str = "largest"
    max_concurrency: int = 4
    provider: str = "CPUExecutionProvider"
    liveness_path: Path | None = None
    liveness_threshold: float = 0.8
    liveness_mode: str = "normal"
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _limiter: Limiter | None = field(default=None, repr=False)
    _detector: SCRFD | None = field(default=None, repr=False)
    _recognizer: ArcFaceONNX | None = field(default=None, repr=False)
    _det_session: object | None = field(default=None, repr=False)
    _rec_session: object | None = field(default=None, repr=False)
    _liveness: object | None = field(default=None, repr=False)
    _live_session: object | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # Accept a plain string so the dataclass works when built by hand.
        self.models_dir = Path(self.models_dir)
        self.sizes = tuple((int(w), int(h)) for w, h in self.sizes)

    def _session(self, path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(path), sess_options=options, providers=[self.provider])
        if session.get_providers()[0] != self.provider:
            raise RuntimeError(f"{self.provider} unavailable; got {session.get_providers()}")
        return session

    def startup(self) -> None:
        with self._lock:
            if self._detector is not None:
                return
            det_path = self.models_dir / self.det_file
            rec_path = self.models_dir / self.rec_file
            for path in (det_path, rec_path):
                if not path.is_file():
                    raise RuntimeError(f"model file missing: {path}")
            self._det_session = self._session(det_path)
            self._rec_session = self._session(rec_path)
            self._detector = SCRFD(model_file=str(det_path), session=self._det_session)
            # ctx_id >= 0 keeps the session providers intact; -1 forces CPU only.
            ctx_id = -1 if self.provider == "CPUExecutionProvider" else 0
            self._detector.prepare(
                ctx_id, det_thresh=self.det_threshold, nms_thresh=self.nms_threshold
            )
            self._recognizer = ArcFaceONNX(model_file=str(rec_path), session=self._rec_session)
            if self.liveness_path is not None:
                from liveness import Liveness

                self._live_session = self._session(Path(self.liveness_path))
                self._liveness = Liveness(
                    Path(self.liveness_path),
                    session=self._live_session,
                    threshold=self.liveness_threshold,
                )
            self._limiter = Limiter(self.max_concurrency)
            self._warm_up()

    def _warm_up(self) -> None:
        assert self._detector is not None and self._recognizer is not None
        for width, height in self.sizes:
            blob = np.zeros((1, 3, height, width), dtype=np.float32)
            self._det_session.run(None, {self._detector.input_name: blob})
        width, height = self._recognizer.input_size
        blob = np.zeros((1, 3, height, width), dtype=np.float32)
        self._rec_session.run(None, {self._recognizer.input_name: blob})
        if self._liveness is not None:
            from liveness import DESTINATION_LANDMARKS

            self._liveness.predict(
                np.zeros((80, 80, 3), dtype=np.uint8), DESTINATION_LANDMARKS
            )

    @property
    def embedding_dimension(self) -> int:
        assert self._recognizer is not None
        return int(self._recognizer.output_shape[1])

    def summary(self) -> dict[str, object]:
        return {
            "models_dir": str(self.models_dir),
            "detector": self.det_file,
            "recognizer": self.rec_file,
            "provider": self.provider,
            "embedding_dimension": self.embedding_dimension,
            "detector_input_sizes": [list(size) for size in self.sizes],
            "detector_threshold": self.det_threshold,
            "detector_nms_threshold": self.nms_threshold,
            "single_face_selection": self.selection,
            "liveness": (
                {
                    "enabled": True,
                    "threshold": self.liveness_threshold,
                    "mode": self.liveness_mode,
                    "model": str(self.liveness_path),
                }
                if self._liveness is not None
                else {"enabled": False}
            ),
            "concurrency": self._limiter.summary() if self._limiter else None,
        }

    def _detect(self, image: np.ndarray) -> list[Face]:
        assert self._detector is not None
        height, width = image.shape[:2]
        detections: list[np.ndarray] = []
        landmarks: list[np.ndarray] = []
        for size in self.sizes:
            # Per-request copy keeps SCRFD's anchor cache and thresholds private.
            detector = copy.copy(self._detector)
            detector.center_cache = dict(self._detector.center_cache)
            detector.det_thresh = self.det_threshold
            detector.nms_thresh = self.nms_threshold
            boxes, keypoints = detector.detect(image, input_size=size, max_num=0)
            if boxes.size:
                detections.append(boxes)
                # Models without a landmark head return None; keep the batch aligned.
                landmarks.append(keypoints if keypoints is not None else np.full((len(boxes), 5, 2), np.nan))
        if not detections:
            return []

        merged = np.vstack(detections)
        points = np.vstack(landmarks)
        order = merged[:, 4].argsort()[::-1]
        merged, points = merged[order], points[order]
        keep = self._detector.nms(merged)
        merged, points = merged[keep], points[keep]

        faces = []
        for row, keypoint in zip(merged, points):
            score = float(np.clip(row[4], 0.0, 1.0))
            if score < self.det_threshold:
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

    def _select(self, faces: list[Face], image: np.ndarray) -> Face:
        height, width = image.shape[:2]
        if self.selection == "largest":
            return faces[0]
        if self.selection != "center_largest":
            raise ValueError(f"unsupported selection strategy: {self.selection}")

        def score(face: Face) -> float:
            left, top, right, bottom = face.bbox
            return face.area - 2.0 * (
                ((left + right - width) * 0.5) ** 2 + ((top + bottom - height) * 0.5) ** 2
            )

        return max(faces, key=score)

    def analyze(
        self,
        image: np.ndarray,
        *,
        require_embeddings: bool = True,
        max_faces: int | None = None,
        single_face: bool = False,
        apply_liveness: bool = True,
    ) -> list[Face]:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("image must be a non-empty BGR uint8 array with three channels")
        if self._limiter is None:
            raise RuntimeError("engine not started")
        with self._limiter:
            faces = self._detect(image)
            if single_face and faces:
                faces = [self._select(faces, image)]
            # Slice before the recognizer: aligned crops are the expensive part.
            if max_faces is not None:
                faces = faces[:max_faces]
            liveness = self._liveness if apply_liveness else None
            for face in faces:
                if liveness is not None and face.landmarks is not None:
                    try:
                        face.liveness = liveness.predict(image, face.landmarks)
                    except ValueError as exc:
                        # Bad landmarks are a model-consumption failure, not a verdict.
                        from liveness import LivenessError

                        raise LivenessError(str(exc)) from exc
                # Normal mode treats a fake face as unusable, so skip the
                # recognizer; observe mode keeps the embedding and reports both.
                blocked = self.liveness_blocked(face)
                if require_embeddings and not blocked:
                    self._embed(image, face)
            return faces

    def _embed(self, image: np.ndarray, face: Face) -> None:
        assert self._recognizer is not None
        if face.landmarks is None or not np.isfinite(face.landmarks).all():
            return
        aligned = face_align.norm_crop(
            image, landmark=face.landmarks, image_size=self._recognizer.input_size[0]
        )
        face.embedding = l2_normalize(self._recognizer.get_feat(aligned)[0])

    def liveness_blocked(self, face: Face) -> bool:
        """True when liveness disqualifies this face under normal mode."""
        if face.liveness is None or self.liveness_mode != "normal":
            return False
        if face.liveness["status"] == "input_rejected":
            return True
        return face.liveness["is_live"] is not True

    def close(self) -> None:
        with self._lock:
            if self._limiter:
                self._limiter.close()
            self._detector = self._recognizer = None
            self._det_session = self._rec_session = None
            self._liveness = self._live_session = None


def l2_normalize(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("model returned a zero or non-finite embedding")
    return (vector / norm).astype(np.float32, copy=False)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left, right = l2_normalize(left), l2_normalize(right)
    if left.shape != right.shape:
        raise ValueError("embedding dimensions do not match")
    return float(np.clip(np.dot(left, right), -1.0, 1.0))
