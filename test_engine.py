"""Self-check: engine output vs direct insightface model_zoo ground truth.

Run: /root/ifenv/bin/python /root/face-api/test_engine.py
No pytest, no server needed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from faceapi.errors import LivenessError  # noqa: E402
from faceapi.inference.base import cosine_similarity, parse_sizes  # noqa: E402
from faceapi.inference.engine import Engine  # noqa: E402
from faceapi.inference.liveness import (  # noqa: E402
    DEFAULT_THRESHOLD,
    DESTINATION_LANDMARKS,
    Liveness,
    resolve_model,
)

MODELS = Path(os.getenv("MODELS_DIR", "/root/.insightface/models/buffalo_l"))
SAMPLES = Path(__file__).resolve().parent / "samples"

import cv2  # noqa: E402


def load(name: str) -> np.ndarray:
    image = cv2.imread(str(SAMPLES / name))
    assert image is not None, name
    return image


def main() -> None:
    # size parsing
    assert parse_sizes(None) == ((96, 96), (512, 512))
    assert parse_sizes("640x640") == ((640, 640),)
    assert parse_sizes("96x96,320x320") == ((96, 96), (320, 320))
    try:
        parse_sizes("bad")
    except ValueError:
        pass
    else:
        raise AssertionError("parse_sizes accepted garbage")

    engine = Engine(models_dir=MODELS, max_concurrency=2)
    engine.startup()
    try:
        assert engine.embedding_dimension == 512

        image = load("Rob_Lowe_0001.jpg")
        faces = engine.analyze(image, require_embeddings=True)
        assert len(faces) == 1, len(faces)
        face = faces[0]
        assert face.embedding is not None and face.embedding.shape == (512,)
        assert abs(float(np.linalg.norm(face.embedding)) - 1.0) < 1e-5
        assert face.detection_score > 0.5
        assert face.landmarks is not None and face.landmarks.shape == (5, 2)
        left, top, right, bottom = face.bbox
        assert 0 <= left < right <= image.shape[1]
        assert 0 <= top < bottom <= image.shape[0]

        # detection-only must not populate embeddings
        plain = engine.analyze(image, require_embeddings=False)
        assert plain and all(item.embedding is None for item in plain)

        # same person, different photo => high similarity
        other = engine.analyze(load("Rob_Lowe_0002.jpg"), require_embeddings=True)[0]
        same = cosine_similarity(face.embedding, other.embedding)
        assert same > 0.5, same

        # different person => low similarity
        stranger = engine.analyze(load("jntm.jpg"), require_embeddings=True)[0]
        assert cosine_similarity(face.embedding, stranger.embedding) < same

        # single_face selection returns exactly one
        assert len(engine.analyze(load("jntm.jpg"), single_face=True)) == 1
        # max_faces caps results
        assert len(engine.analyze(load("jntm.jpg"), max_faces=1)) <= 1

        # ground truth: same pipeline through insightface model_zoo directly
        from insightface.model_zoo import model_zoo
        from insightface.utils import face_align

        det = model_zoo.get_model(str(MODELS / "det_10g.onnx"), providers=["CPUExecutionProvider"])
        det.prepare(-1, input_size=(512, 512), det_thresh=0.5, nms_thresh=0.4)
        rec = model_zoo.get_model(str(MODELS / "w600k_r50.onnx"), providers=["CPUExecutionProvider"])
        boxes, keypoints = det.detect(image, input_size=(512, 512), max_num=0)
        best = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        aligned = face_align.norm_crop(image, landmark=keypoints[best], image_size=112)
        reference = rec.get_feat(aligned)[0]
        reference = reference / np.linalg.norm(reference)
        agreement = cosine_similarity(reference, face.embedding)
        assert agreement > 0.999, agreement
        print(f"ground-truth agreement {agreement:.6f}")

        # degenerate input rejected
        try:
            engine.analyze(np.zeros((10, 10), dtype=np.uint8))
        except ValueError:
            pass
        else:
            raise AssertionError("grayscale image accepted")

        # concurrency smoke: 6 parallel requests, no crash, limiter peaks <= max
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: engine.analyze(image), range(6)))
        assert all(results) and engine.summary()["concurrency"]["peak_active"] <= 2
    finally:
        engine.close()

    print("engine self-check OK")
    provider_checks()
    liveness_checks()
    error_path_checks()


def liveness_checks() -> None:
    """Liveness must reproduce insightface's own addon exactly."""
    model = resolve_model(MODELS)
    assert model.stat().st_size == 1_484_006, model.stat().st_size

    # Reference: upstream adapter. The pinned release predates addons, so point
    # INSIGHTFACE_SRC at a checkout of insightface master to run this parity check.
    # insightface is already imported from site-packages, so register the
    # checkout's package root as an extra search path instead of prepending sys.path.
    source = os.getenv("INSIGHTFACE_SRC")
    if source:
        import insightface

        extra = str(Path(source) / "insightface")
        if extra not in insightface.__path__:
            insightface.__path__.append(extra)
    reference = None
    try:
        from insightface.addons import Liveness as UpstreamLiveness

        reference = UpstreamLiveness(str(model), threshold=DEFAULT_THRESHOLD)
    except ImportError as exc:
        print(f"upstream insightface.addons absent ({exc}); set INSIGHTFACE_SRC for parity")

    engine = Engine(models_dir=MODELS, liveness_path=model, max_concurrency=2)
    engine.startup()
    compared = 0
    try:
        for name, expected_live in (
            ("Rob_Lowe_0001.jpg", True),
            ("Rob_Lowe_0002.jpg", True),
            ("jntm.jpg", None),  # threshold sits near the boundary on this one
        ):
            image = load(name)
            face = engine.analyze(image, require_embeddings=True)[0]
            assert face.liveness is not None, name
            assert face.liveness["status"] == "ok", face.liveness
            score = face.liveness["live_score"]
            assert 0.0 <= score <= 1.0, score
            assert face.liveness["is_live"] == (score >= DEFAULT_THRESHOLD)
            if expected_live is not None:
                assert face.liveness["is_live"] is expected_live, (name, score)
            if reference is not None:
                upstream = reference.predict(image, face.landmarks)
                assert upstream["status"] == face.liveness["status"]
                assert abs(upstream["live_score"] - score) < 1e-6, (upstream, face.liveness)
                assert upstream["is_live"] == face.liveness["is_live"]
                compared += 1
            print(f"liveness {name}: {score:.4f} live={face.liveness['is_live']}")

        # fake blocked in normal mode, kept in observe mode
        fake = load("jntm.jpg")
        normal = Engine(models_dir=MODELS, liveness_path=model, liveness_mode="normal")
        observe = Engine(models_dir=MODELS, liveness_path=model, liveness_mode="observe")
        normal.startup()
        observe.startup()
        try:
            face = normal.analyze(fake, require_embeddings=True)[0]
            if face.liveness["is_live"] is not True:
                assert normal.liveness_blocked(face)
                assert face.embedding is None, "normal mode must skip recognition when fake"
            face = observe.analyze(fake, require_embeddings=True)[0]
            assert face.liveness is not None and face.embedding is not None
            assert not observe.liveness_blocked(face)
        finally:
            normal.close()
            observe.close()

        # out-of-bounds crop is rejected rather than padded
        tight = Liveness(model, threshold=DEFAULT_THRESHOLD)
        image = load("Rob_Lowe_0001.jpg")
        shifted = DESTINATION_LANDMARKS + np.array([4000.0, 4000.0], dtype=np.float32)
        result = tight.predict(image, shifted)
        assert result["status"] == "input_rejected", result
        assert result["is_live"] is None and result["live_score"] is None
        assert isinstance(result["reason"], str) and result["reason"]

        # invalid inputs raise
        for bad_landmarks in (np.zeros((4, 2), np.float32), np.full((5, 2), np.nan, np.float32)):
            try:
                tight.predict(image, bad_landmarks)
            except ValueError:
                pass
            else:
                raise AssertionError("liveness accepted invalid landmarks")
    finally:
        engine.close()

    if reference is not None:
        print(f"liveness parity vs upstream: {compared} faces, identical scores")
    print("liveness self-check OK")


def provider_checks() -> None:
    """Provider selection must be explicit, never a silent downgrade."""
    from faceapi.inference.base import CUDA_PROVIDER, available_providers, resolve_providers

    present = available_providers()
    print(f"providers available: {present}")
    assert resolve_providers(["CPUExecutionProvider"]) == ("CPUExecutionProvider",)

    if CUDA_PROVIDER not in present:
        # Asking for a GPU runtime that is not installed must fail loudly.
        try:
            resolve_providers([CUDA_PROVIDER])
        except RuntimeError as exc:
            assert CUDA_PROVIDER in str(exc)
            print("CUDA absent -> refused as expected")
        else:
            raise AssertionError("CUDA request accepted without onnxruntime-gpu")
    else:
        resolved = resolve_providers([CUDA_PROVIDER])
        assert resolved[0] == CUDA_PROVIDER
        # CPU stays in the list so a missing GPU op falls back per-node.
        assert resolved[-1] == "CPUExecutionProvider"
        print(f"CUDA present -> {resolved}")

    try:
        resolve_providers(["TPUExecutionProvider"])
    except RuntimeError:
        pass
    else:
        raise AssertionError("unknown provider accepted")

    # The engine must report what each session actually bound to.
    engine = Engine(models_dir=MODELS, max_concurrency=1)
    engine.startup()
    try:
        report = engine.session_report()
        assert len(report) == 2, report
        assert all("CPUExecutionProvider" in item["providers"] for item in report), report
        print(f"session providers: {[item['providers'] for item in report]}")
    finally:
        engine.close()
    print("provider self-check OK")


def error_path_checks() -> None:
    """A broken liveness model must be a 503, never a verdict or a raw 500."""
    from faceapi.inference.liveness import Liveness as LiveAdapter

    model = resolve_model(MODELS)
    img = load("Rob_Lowe_0001.jpg")

    # Non-ValueError faults (what onnxruntime raises) must be wrapped.
    engine = Engine(models_dir=MODELS, liveness_path=model, max_concurrency=1)
    engine.startup()
    original = LiveAdapter.predict
    try:
        def explode(self, *_args, **_kwargs):
            raise RuntimeError("onnxruntime session exploded")

        LiveAdapter.predict = explode
        for error_class in (RuntimeError, MemoryError, KeyError("op")):
            def raiser(self, *_a, _e=error_class, **_k):
                raise _e

            LiveAdapter.predict = raiser
            try:
                engine.analyze(img, require_embeddings=True)
            except LivenessError as exc:
                assert exc.status == 503, exc.status
            else:
                raise AssertionError(f"{type(error_class).__name__} escaped as a verdict")
        print("model fault -> LivenessError(503) for RuntimeError/MemoryError/KeyError")
    finally:
        LiveAdapter.predict = original
        engine.close()

    # Threshold validation must reject bools and strings.
    for bad in (True, "0.8", None, 1.5, -0.1, float("nan")):
        try:
            LiveAdapter(model, threshold=bad)
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"liveness accepted threshold {bad!r}")
    print("threshold validation rejects bool/str/None/out-of-range")

    # A wrong-shaped model must fail at construction, not on the first request.
    bad_model = Path("/tmp/bad_liveness.onnx")
    if not bad_model.exists():
        import onnx
        from onnx import TensorProto, helper

        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "bad",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 64, 64])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        )
        model_proto = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=8
        )
        onnx.save(model_proto, str(bad_model))
    # Either refusal is correct and both must be a 503-class error, never a
    # traceback and never a verdict: unloadable model, or loadable wrong shape.
    try:
        LiveAdapter(bad_model)
    except LivenessError as exc:
        assert exc.status == 503, exc.status
        print(f"wrong-shaped liveness model refused at init ({str(exc)[:60]}...)")
    else:
        raise AssertionError("wrong-shaped liveness model was accepted")
    print("error-path self-check OK")


if __name__ == "__main__":
    main()
