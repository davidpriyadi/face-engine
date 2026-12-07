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

from engines.insightface.inference.base import cosine_similarity, parse_sizes  # noqa: E402
from engines.insightface.inference.engine import Engine  # noqa: E402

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


def provider_checks() -> None:
    """Provider selection must be explicit, never a silent downgrade."""
    from engines.insightface.inference.base import CUDA_PROVIDER, available_providers, resolve_providers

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


if __name__ == "__main__":
    main()
