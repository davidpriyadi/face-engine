"""API self-check over ASGI (no network). Run: /root/ifenv/bin/python test_api.py"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402

from faceapi.app import create_app  # noqa: E402
from faceapi.config import Settings  # noqa: E402

SAMPLES = Path(__file__).resolve().parent / "samples"
MODELS = Path(os.getenv("MODELS_DIR", "/root/.insightface/models/buffalo_l"))


def settings(**overrides) -> Settings:
    base = dict(
        models_dir=MODELS,
        det_file="det_10g.onnx",
        rec_file="w600k_r50.onnx",
        sizes=((96, 96), (512, 512)),
        det_threshold=0.5,
        nms_threshold=0.4,
        selection="largest",
        max_concurrency=2,
        intra_op_threads=0,
        providers=("CPUExecutionProvider",),
        api_key=None,
        default_threshold=0.4,
        max_detected_faces=100,
        max_image_bytes=10 * 1024 * 1024,
        max_image_pixels=40_000_000,
        request_timeout_seconds=60.0,
        liveness=False,
        liveness_threshold=0.8,
        liveness_mode="normal",
        liveness_compare_scope="both",
        liveness_model=None,
    )
    base.update(overrides)
    return Settings(**base)


def file(name: str) -> dict[str, tuple[str, bytes, str]]:
    return {"image": (name, (SAMPLES / name).read_bytes(), "image/jpeg")}


def main() -> None:
    with TestClient(create_app(settings())) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200 and health.json()["status"] == "ready"
        assert "request_id" in health.json()

        detected = client.post("/v1/detect", files=file("Rob_Lowe_0001.jpg"))
        assert detected.status_code == 200
        body = detected.json()
        assert len(body["faces"]) == 1
        assert body["image"]["width"] > 0 and len(body["image"]["sha256"]) == 64
        assert 0.0 <= body["faces"][0]["detection_score"] <= 1.0
        assert set(body["faces"][0]["quality"]) == {"score", "sharpness", "brightness", "pose"}
        assert "embedding" not in body["faces"][0]

        capped = client.post(
            "/v1/detect", files=file("jntm.jpg"), data={"max_faces": "1"}
        ).json()
        assert len(capped["faces"]) <= 1

        embedded = client.post("/v1/embeddings", files=file("Rob_Lowe_0001.jpg"))
        assert embedded.status_code == 200
        face = embedded.json()["faces"][0]
        assert len(face["embedding"]) == 512
        assert abs(sum(v * v for v in face["embedding"]) ** 0.5 - 1.0) < 1e-4
        assert embedded.json()["model"]["embedding_dimension"] == 512

        same = client.post(
            "/v1/compare",
            files={
                "source": ("a.jpg", (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes(), "image/jpeg"),
                "target": ("b.jpg", (SAMPLES / "Rob_Lowe_0002.jpg").read_bytes(), "image/jpeg"),
            },
        ).json()
        assert same["matched"] is True and same["similarity"] > 0.4
        assert same["threshold"] == 0.4

        other = client.post(
            "/v1/compare",
            files={
                "source": ("a.jpg", (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes(), "image/jpeg"),
                "target": ("c.jpg", (SAMPLES / "jntm.jpg").read_bytes(), "image/jpeg"),
            },
            data={"threshold": "0.9"},
        ).json()
        assert other["matched"] is False and other["threshold"] == 0.9

        # error contract
        bad = client.post("/v1/detect", files={"image": ("x.txt", b"nope", "text/plain")})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "invalid_image"
        assert "request_id" in bad.json()

        # blank image => valid upload, but no face
        import cv2
        import numpy as np

        cv2.imwrite("/tmp/blank_face_test.png", np.full((300, 400, 3), 128, np.uint8))
        blank = client.post(
            "/v1/embeddings",
            files={"image": ("blank.png", Path("/tmp/blank_face_test.png").read_bytes(), "image/png")},
        )
        assert blank.status_code == 422
        assert blank.json()["error"]["code"] == "face_not_found"

        assert client.get("/v1/nope").status_code == 404
        assert client.get("/v1/system").status_code == 200

    # auth enabled: everything under /v1 except health needs the key
    with TestClient(create_app(settings(api_key="secret-key"))) as client:
        assert client.get("/v1/health").status_code == 200
        assert client.post("/v1/detect", files=file("Rob_Lowe_0001.jpg")).status_code == 401
        assert (
            client.post(
                "/v1/detect",
                files=file("Rob_Lowe_0001.jpg"),
                headers={"Authorization": "Bearer wrong"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/detect",
                files=file("Rob_Lowe_0001.jpg"),
                headers={"Authorization": "Bearer secret-key"},
            ).status_code
            == 200
        )

    # liveness enabled: response carries liveness, fake blocks embeddings/compare
    from faceapi.inference.liveness import resolve_model

    model = resolve_model(MODELS)
    with TestClient(create_app(settings(liveness=True, liveness_model=str(model)))) as client:
        live = client.post("/v1/detect", files=file("Rob_Lowe_0001.jpg")).json()
        assert live["faces"][0]["liveness"]["status"] == "ok"
        assert "live_score" in live["faces"][0]["liveness"]

        embedded = client.post("/v1/embeddings", files=file("Rob_Lowe_0001.jpg"))
        assert embedded.status_code == 200
        assert embedded.json()["faces"][0]["liveness"]["is_live"] is True

        # jntm.jpg scores below threshold => fake in normal mode
        fake = client.post("/v1/embeddings", files=file("jntm.jpg"))
        assert fake.status_code == 422
        assert fake.json()["error"]["code"] == "liveness_fake"
        assert fake.json()["error"]["details"]["liveness"]["is_live"] is False

        compared = client.post(
            "/v1/compare",
            files={
                "source": ("a.jpg", (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes(), "image/jpeg"),
                "target": ("b.jpg", (SAMPLES / "jntm.jpg").read_bytes(), "image/jpeg"),
            },
        )
        assert compared.status_code == 422
        assert compared.json()["error"]["details"]["side"] == "target"

        # face clipped by the frame is rejected before the model runs
        clipped = client.post(
            "/v1/embeddings",
            files={
                "image": (
                    "clipped.jpg",
                    cv2.imencode(
                        ".jpg", cv2.imread(str(SAMPLES / "Rob_Lowe_0001.jpg"))[:, 100:]
                    )[1].tobytes(),
                    "image/jpeg",
                )
            },
        )
        assert clipped.status_code == 422
        assert clipped.json()["error"]["code"] == "liveness_input_rejected"

        # a failing model must surface as 503, never as a fake verdict
        from faceapi.inference import liveness as liveness_module

        original = liveness_module.Liveness.predict

        def explode(self, *_args, **_kwargs):
            raise liveness_module.LivenessError("boom")

        liveness_module.Liveness.predict = explode
        try:
            broken = client.post("/v1/embeddings", files=file("Rob_Lowe_0001.jpg"))
            assert broken.status_code == 503
            assert broken.json()["error"]["code"] == "liveness_unavailable"
        finally:
            liveness_module.Liveness.predict = original

    # observe mode reports the score but still returns the embedding
    with TestClient(
        create_app(settings(liveness=True, liveness_model=str(model), liveness_mode="observe"))
    ) as client:
        observed = client.post("/v1/embeddings", files=file("jntm.jpg"))
        assert observed.status_code == 200
        face = observed.json()["faces"][0]
        assert face["liveness"]["is_live"] is False
        assert len(face["embedding"]) == 512

    print("api self-check OK")


if __name__ == "__main__":
    main()
