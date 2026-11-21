"""Liveness adapter: 80x80 aligned crop, one live probability.

Port of insightface.addons.liveness. Verified bit-exact against the upstream
adapter across 20 image variants (see test_engine.py).

The ONNX file is distributed separately (1.4MB, pinned SHA256). Input is BGR
before the dedicated five-point alignment; RGB/255 happens after. The output is
already a live probability and must not pass through another softmax.
"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from skimage.transform import SimilarityTransform

from ..errors import LivenessError

LOGGER = logging.getLogger("faceapi.liveness")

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


def validate_threshold(value: object) -> float:
    """Reject bools and strings so a typo cannot silently become 0.0 or 1.0."""
    if isinstance(value, (bool, str, bytes)):
        raise TypeError("liveness_threshold must be a number between 0 and 1")
    try:
        threshold = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError("liveness_threshold must be a number between 0 and 1") from error
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("liveness_threshold must be a number between 0 and 1")
    return threshold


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


def _rejected(oob_ratio: float) -> dict[str, object]:
    LOGGER.debug("liveness_input_rejected oob_ratio=%s", oob_ratio)
    return {
        "status": "input_rejected",
        "is_live": None,
        "live_score": None,
        "reason": OUT_OF_BOUNDS_REASON,
    }


class Liveness:
    """Evaluate one detected face; no detection or recognition inside."""

    taskname = "liveness"

    def __init__(
        self,
        model_file: Path | str,
        *,
        session: ort.InferenceSession | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        providers: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self.threshold = validate_threshold(threshold)
        self.model_file = str(model_file)
        if session is not None:
            self.session = session
        else:
            try:
                self.session = ort.InferenceSession(
                    self.model_file,
                    providers=list(providers) if providers else ["CPUExecutionProvider"],
                )
            except Exception as exc:
                # Unloadable model is a deployment fault: 503, never a verdict.
                raise LivenessError(
                    f"liveness model could not be loaded: {exc}"
                ) from exc
        # Validate the full contract now: a wrong-shaped model must fail at
        # startup, not on the first request.
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise LivenessError("liveness model must have one input and one output")
        input_meta, output_meta = inputs[0], outputs[0]
        input_shape = list(input_meta.shape)
        output_shape = list(output_meta.shape)
        if (
            input_meta.type != "tensor(float)"
            or len(input_shape) != 4
            or list(input_shape[1:]) != [3, INPUT_SIZE, INPUT_SIZE]
            or (isinstance(input_shape[0], int) and input_shape[0] != 1)
            or output_meta.type != "tensor(float)"
            or len(output_shape) != 1
            or (isinstance(output_shape[0], int) and output_shape[0] != 1)
        ):
            raise LivenessError(
                "liveness model requires float32 [N,3,80,80] input and [N] "
                f"live probability output; got {input_shape} -> {output_shape}"
            )
        self.input_name = input_meta.name
        self.output_name = output_meta.name

    def predict(self, image: np.ndarray, landmarks: np.ndarray) -> dict[str, object]:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
            or image.dtype != np.uint8
        ):
            raise ValueError("liveness image must be a non-empty uint8 HxWx3 BGR array")
        try:
            source = np.asarray(landmarks, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("liveness landmarks must contain five finite 2D points") from error
        if source.shape != (5, 2) or not np.all(np.isfinite(source)):
            raise ValueError("liveness landmarks must contain five finite 2D points")

        try:
            if hasattr(SimilarityTransform, "from_estimate"):
                transform = SimilarityTransform.from_estimate(source, DESTINATION_LANDMARKS)
                if not transform:
                    raise ValueError("liveness face alignment failed")
            else:
                transform = SimilarityTransform()
                if not transform.estimate(source, DESTINATION_LANDMARKS):
                    raise ValueError("liveness face alignment failed")
            matrix = np.asarray(transform.params[:2, :], dtype=np.float64)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ValueError("liveness face alignment failed") from error
        if not np.all(np.isfinite(matrix)) or np.linalg.det(matrix[:, :2]) <= 0:
            raise ValueError("liveness face alignment failed")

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
            return _rejected(oob_ratio)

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
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise LivenessError(f"liveness model returned invalid probability: {score}")
        return {"status": "ok", "is_live": score >= self.threshold, "live_score": score}
