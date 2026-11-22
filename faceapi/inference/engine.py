"""Engine: owns the ONNX sessions and orchestrates detect -> liveness -> embed."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .base import DEFAULT_DET_THRESHOLD, DEFAULT_NMS_THRESHOLD, DEFAULT_SIZES, resolve_providers
from .concurrency import Limiter
from .detector import Detector
from .liveness import DEFAULT_THRESHOLD as LIVENESS_DEFAULT_THRESHOLD
from .liveness import Liveness
from .recognizer import Recognizer
from .types import Face
from ..errors import LivenessError

LOGGER = logging.getLogger("faceapi.engine")


class Engine:
    """All state that needs a model lives here. One instance per process."""

    def __init__(
        self,
        models_dir: Path | str,
        *,
        det_file: str = "det_10g.onnx",
        rec_file: str = "w600k_r50.onnx",
        sizes: tuple[tuple[int, int], ...] = DEFAULT_SIZES,
        det_threshold: float = DEFAULT_DET_THRESHOLD,
        nms_threshold: float = DEFAULT_NMS_THRESHOLD,
        selection: str = "largest",
        max_concurrency: int = 4,
        providers: tuple[str, ...] | list[str] | None = None,
        liveness_path: Path | str | None = None,
        liveness_threshold: float = LIVENESS_DEFAULT_THRESHOLD,
        liveness_mode: str = "normal",
        intra_op_threads: int = 0,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.det_file = det_file
        self.rec_file = rec_file
        self.sizes = tuple((int(w), int(h)) for w, h in sizes)
        self.det_threshold = float(det_threshold)
        self.nms_threshold = float(nms_threshold)
        self.selection = selection
        self.max_concurrency = int(max_concurrency)
        self.providers = resolve_providers(providers or ("CPUExecutionProvider",))
        self.liveness_path = Path(liveness_path) if liveness_path else None
        self.liveness_threshold = float(liveness_threshold)
        self.liveness_mode = liveness_mode
        # 0 = let onnxruntime choose (it picks every core, which then oversubscribes
        # once max_concurrency requests run side by side). OMP_NUM_THREADS has no
        # effect on ORT: it must be set on SessionOptions.
        self.intra_op_threads = int(intra_op_threads)

        self._lock = threading.RLock()
        self._limiter: Limiter | None = None
        self._detector: Detector | None = None
        self._recognizer: Recognizer | None = None
        self._liveness: Liveness | None = None
        self._sessions: list[ort.InferenceSession] = []

    # ---- lifecycle -----------------------------------------------------

    def _session(self, path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.intra_op_threads > 0:
            options.intra_op_num_threads = self.intra_op_threads
            # One op at a time: parallel execution inside a request competes with
            # the other in-flight requests instead of helping.
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=list(self.providers)
        )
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

            det_session = self._session(det_path)
            rec_session = self._session(rec_path)
            self._sessions += [det_session, rec_session]
            self._detector = Detector(
                det_path,
                det_session,
                sizes=self.sizes,
                threshold=self.det_threshold,
                nms_threshold=self.nms_threshold,
            )
            self._recognizer = Recognizer(rec_path, rec_session)

            if self.liveness_path is not None:
                live_session = self._session(self.liveness_path)
                self._sessions.append(live_session)
                self._liveness = Liveness(
                    self.liveness_path,
                    session=live_session,
                    threshold=self.liveness_threshold,
                    providers=self.providers,
                )

            self._limiter = Limiter(self.max_concurrency)
            self._warm_up()

    def _warm_up(self) -> None:
        """Pay the first-inference cost at startup, not on the first request."""
        assert self._detector is not None and self._recognizer is not None
        self._detector.warm_up()
        self._recognizer.warm_up()
        if self._liveness is not None:
            from .liveness import DESTINATION_LANDMARKS

            self._liveness.predict(np.zeros((80, 80, 3), dtype=np.uint8), DESTINATION_LANDMARKS)

    def close(self) -> None:
        with self._lock:
            if self._limiter is not None:
                self._limiter.close()
            self._detector = self._recognizer = None
            self._liveness = None
            self._sessions.clear()

    # ---- introspection -------------------------------------------------

    @property
    def embedding_dimension(self) -> int:
        assert self._recognizer is not None
        return self._recognizer.dimension

    @property
    def provider(self) -> str:
        return self.providers[0]

    def session_report(self) -> list[dict[str, object]]:
        """Which provider each session actually bound to. Proves CUDA vs CPU."""
        report = []
        for session in self._sessions:
            report.append(
                {
                    "providers": session.get_providers(),
                    "inputs": [item.name for item in session.get_inputs()],
                }
            )
        return report

    def summary(self) -> dict[str, object]:
        return {
            "models_dir": str(self.models_dir),
            "detector": self.det_file,
            "recognizer": self.rec_file,
            "provider": self.provider,
            "providers_requested": list(self.providers),
            "providers_available": __import__("onnxruntime").get_available_providers(),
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
            "intra_op_threads": self.intra_op_threads or "auto",
            "concurrency": self._limiter.summary() if self._limiter else None,
        }

    # ---- inference -----------------------------------------------------

    def liveness_blocked(self, face: Face) -> bool:
        """True when liveness disqualifies this face under normal mode."""
        if face.liveness is None or self.liveness_mode != "normal":
            return False
        if face.liveness["status"] == "input_rejected":
            return True
        return face.liveness["is_live"] is not True

    def analyze(
        self,
        image: np.ndarray,
        *,
        require_embeddings: bool = True,
        max_faces: int | None = None,
        single_face: bool = False,
        apply_liveness: bool = True,
    ) -> list[Face]:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
            or image.dtype != np.uint8
        ):
            raise ValueError("image must be a non-empty BGR uint8 array with three channels")
        if self._limiter is None or self._detector is None or self._recognizer is None:
            raise RuntimeError("engine not started")

        with self._limiter:
            faces = self._detector.detect(image)
            if single_face and faces:
                faces = [self._detector.select(faces, image, self.selection)]
            # Slice before the recognizer: aligned crops are the expensive part.
            if max_faces is not None:
                faces = faces[:max_faces]
            liveness = self._liveness if apply_liveness else None
            for face in faces:
                landmarks = face.landmarks
                if liveness is not None and landmarks is not None and face.has_landmarks:
                    try:
                        face.liveness = liveness.predict(image, landmarks)
                    except LivenessError:
                        raise
                    except Exception as exc:
                        # A model fault is never a verdict: surface it as a 503 so
                        # the caller cannot mistake "broken" for "spoof". Catching
                        # Exception, not just ValueError, is the whole point.
                        raise LivenessError(str(exc) or "liveness inference failed") from exc
                blocked = self.liveness_blocked(face)
                if require_embeddings and not blocked:
                    embedding = self._recognizer.embed(image, face)
                    if embedding is not None:
                        face.embedding = embedding
            return faces
