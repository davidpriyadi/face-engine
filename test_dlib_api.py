"""API self-check for the dlib service (no network).

Run:
  DLIB_MODELS_DIR="$HOME/.dlib-face/models" .venv-dlib/bin/python test_dlib_api.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402

from engines.dlib.app import create_app  # noqa: E402
from engines.dlib.config import DlibSettings  # noqa: E402

SAMPLES = Path(__file__).resolve().parent / "samples"
MODELS = Path(os.getenv("DLIB_MODELS_DIR", "/models/dlib"))


def settings(**overrides) -> DlibSettings:
    base = dict(
        models_dir=MODELS,
        shape_predictor_file="shape_predictor_68_face_landmarks.dat",
        recognizer_file="dlib_face_recognition_resnet_model_v1.dat",
        detector="hog",
        cnn_model_file="mmod_human_face_detector.dat",
        upsample=1,
        detection_threshold=0.0,
        selection="largest",
        max_concurrency=1,
        num_jitters=0,
        default_threshold=0.4,
        max_detected_faces=100,
        max_image_bytes=10 * 1024 * 1024,
        max_image_pixels=40_000_000,
        request_timeout_seconds=60.0,
        api_key=None,
    )
    base.update(overrides)
    return DlibSettings(**base)


def file(name: str) -> dict[str, tuple[str, bytes, str]]:
    return {"image": (name, (SAMPLES / name).read_bytes(), "image/jpeg")}


def main() -> None:
    with TestClient(create_app(settings())) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200 and health.json()["status"] == "ready"
        assert "request_id" in health.json()

        system = client.get("/v1/system")
        assert system.status_code == 200
        assert system.json()["model"]["backend"] == "dlib"
        assert system.json()["model"]["embedding_dimension"] == 128

        detected = client.post("/v1/detect", files=file("Rob_Lowe_0001.jpg"))
        assert detected.status_code == 200
        body = detected.json()
        assert len(body["faces"]) == 1
        face = body["faces"][0]
        assert len(face["landmarks"]) == 5
        assert set(face["quality"]) == {"score", "sharpness", "brightness", "pose"}
        assert "embedding" not in face

        capped = client.post(
            "/v1/detect", files=file("jntm.jpg"), data={"max_faces": "1"}
        ).json()
        assert len(capped["faces"]) <= 1

        embedded = client.post("/v1/embeddings", files=file("Rob_Lowe_0001.jpg"))
        assert embedded.status_code == 200
        embedding = embedded.json()["faces"][0]["embedding"]
        assert len(embedding) == 128
        assert all(isinstance(value, float) for value in embedding)
        assert any(value != 0.0 for value in embedding)

        same = client.post(
            "/v1/compare",
            files={
                "source": (
                    "a.jpg",
                    (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes(),
                    "image/jpeg",
                ),
                "target": (
                    "b.jpg",
                    (SAMPLES / "Rob_Lowe_0002.jpg").read_bytes(),
                    "image/jpeg",
                ),
            },
        ).json()
        assert same["matched"] is True and same["similarity"] > 0.4
        assert same["threshold"] == 0.4

        other = client.post(
            "/v1/compare",
            files={
                "source": (
                    "a.jpg",
                    (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes(),
                    "image/jpeg",
                ),
                "target": (
                    "c.jpg",
                    (SAMPLES / "jntm.jpg").read_bytes(),
                    "image/jpeg",
                ),
            },
            data={"threshold": "0.9"},
        ).json()
        assert other["matched"] is False and other["threshold"] == 0.9

        bad = client.post("/v1/detect", files={"image": ("x.txt", b"nope", "text/plain")})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "invalid_image"
        assert "request_id" in bad.json()

        assert client.get("/v1/nope").status_code == 404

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

    print("dlib api self-check OK")


if __name__ == "__main__":
    main()
