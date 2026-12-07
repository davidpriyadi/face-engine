"""ArcFace recognizer: 112x112 aligned crop -> L2-normalized embedding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from insightface.model_zoo.arcface_onnx import ArcFaceONNX
from insightface.utils import face_align

from core.types import Face

from .base import l2_normalize


class Recognizer:
    def __init__(self, model_file: Path, session: ort.InferenceSession) -> None:
        self.model_file = Path(model_file)
        self.session = session
        self.model = ArcFaceONNX(model_file=str(self.model_file), session=session)
        self.model.prepare(0)

    @property
    def input_name(self) -> str:
        return self.model.input_name

    @property
    def input_size(self) -> int:
        return int(self.model.input_size[0])

    @property
    def dimension(self) -> int:
        return int(self.model.output_shape[1])

    def embed(self, image: np.ndarray, face: Face) -> np.ndarray | None:
        """Align on the five landmarks and return a unit-length embedding."""
        if not face.has_landmarks:
            return None
        aligned = face_align.norm_crop(
            image, landmark=face.landmarks, image_size=self.input_size
        )
        return l2_normalize(self.model.get_feat(aligned)[0])

    def warm_up(self) -> None:
        size = self.input_size
        blob = np.zeros((1, 3, size, size), dtype=np.float32)
        self.session.run(None, {self.input_name: blob})
