"""80x80 anti-spoofing adapter — port of insightface.addons.liveness.

The ONNX file is distributed separately (1.4MB, pinned SHA256). Input follows
the BGR convention of the rest of this service; RGB/255 happens only after the
dedicated five-point alignment. The output is already a live probability, so it
must not pass through another softmax.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from skimage.transform import SimilarityTransform

LOGGER = logging.getLogger("face_api.liveness")

INPUT_SIZE = 80
MAX_OOB_RATIO = 0.30
DEFAULT_THRESHOLD = 0.8
FILENAME = "liveness.onnx"
SHA256 = "87a9ac1dbb16a61eec212957e5095e62a8769c1e188af9b0198f253302c4afdb"
DOWNLOAD_URL = (
    "https://github.com/deepinsight/insightface-model-addons/releases/download/addons/liveness.onnx"
)
DESTINATION_LANDMARKS = np.array(
    [[32.03, 38.06], [47.89, 37.98], [40.01, 47.08], [33.50, 56.36], [46.63, 56.29]],
    dtype=np.float32,
)
DESTINATION_LANDMARKS.setflags(write=False)
OUT_OF_BOUNDS_REASON = (
    "Insufficient image area around the face for liveness detection. "
    "Move the face toward the center, step back from the camera, "
    "or use a less tightly cropped image."
)


class LivenessError(RuntimeError):
    """The model could not complete inference (caller should return 503)."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_model(models_dir: Path, path: str | None = None) -> Path:
    """Return a digest-verified liveness model, downloading it when absent."""
    target = Path(path) if path else models_dir / "addons" / FILENAME
    if target.exists():
        if sha256_file(target) != SHA256:
            raise LivenessError(f"liveness model digest mismatch: {target}")
        return target
    import urllib.request

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    LOGGER.info("downloading_liveness_model %s", DOWNLOAD_URL)
    with urllib.request.urlopen(DOWNLOAD_URL, timeout=120) as response:
        temporary.write_bytes(response.read())
    if sha256_file(temporary) != SHA256:
        temporary.unlink(missing_ok=True)
        raise LivenessError("downloaded liveness model failed the SHA256 check")
    temporary.replace(target)
    return target


class Liveness:
    """Evaluate one detected face; no detection or recognition inside."""

    taskname = "liveness"

    def __init__(self, model_file: Path, *, session=None, threshold: float = DEFAULT_THRESHOLD) -> None:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("liveness threshold must be between 0 and 1")
        self.threshold = float(threshold)
        self.session = session or ort.InferenceSession(
            str(model_file), providers=["CPUExecutionProvider"]
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise LivenessError("liveness model must have one input and one output")
        if list(inputs[0].shape[1:]) != [3, INPUT_SIZE, INPUT_SIZE]:
            raise LivenessError(f"unexpected liveness input shape: {inputs[0].shape}")
        if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
            raise LivenessError("liveness model must use float32 tensors")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def predict(self, image: np.ndarray, landmarks: np.ndarray) -> dict[str, object]:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
            or image.dtype != np.uint8
        ):
            raise ValueError("liveness image must be a non-empty uint8 HxWx3 BGR array")
        points = np.asarray(landmarks, dtype=np.float32)
        if points.shape != (5, 2) or not np.all(np.isfinite(points)):
            raise ValueError("liveness landmarks must contain five finite 2D points")

        try:
            if hasattr(SimilarityTransform, "from_estimate"):
                transform = SimilarityTransform.from_estimate(points, DESTINATION_LANDMARKS)
                if not transform:
                    raise LivenessError("liveness face alignment failed")
            else:
                transform = SimilarityTransform()
                if not transform.estimate(points, DESTINATION_LANDMARKS):
                    raise LivenessError("liveness face alignment failed")
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise LivenessError("liveness face alignment failed") from exc
        matrix = np.asarray(transform.params[:2, :], dtype=np.float64)
        if not np.all(np.isfinite(matrix)) or np.linalg.det(matrix[:, :2]) <= 0:
            raise LivenessError("liveness face alignment failed")

        # Reject crops that mostly come from outside the image: padding would
        # fabricate pixels the model never actually saw.
        coverage = cv2.warpAffine(
            np.ones(image.shape[:2], dtype=np.float32),
            matrix,
            (INPUT_SIZE, INPUT_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        oob_ratio = float(np.clip(1.0 - np.mean(coverage), 0.0, 1.0))
        if oob_ratio > MAX_OOB_RATIO:
            return {
                "status": "input_rejected",
                "is_live": None,
                "live_score": None,
                "reason": OUT_OF_BOUNDS_REASON,
            }

        crop = cv2.warpAffine(
            image,
            matrix,
            (INPUT_SIZE, INPUT_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        tensor = np.ascontiguousarray(
            crop[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        tensor /= 255.0
        scores = np.asarray(self.session.run([self.output_name], {self.input_name: tensor})[0])
        if scores.shape != (1,):
            raise LivenessError(f"liveness model returned invalid score shape: {scores.shape}")
        score = float(scores[0])
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise LivenessError(f"liveness model returned invalid probability: {score}")
        return {"status": "ok", "is_live": score >= self.threshold, "live_score": score}
