"""Self-check for one process serving both backends on one port.

Run with a combined environment:
  MODELS_DIR="$HOME/.insightface/models/buffalo_l" \
  DLIB_MODELS_DIR="$HOME/.dlib-face/models" \
  .venv-all/bin/python test_multi_api.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402

from core.app import BackendSpec, create_multi_app  # noqa: E402
from engines.insightface.app import build_engine as build_insightface  # noqa: E402
from engines.insightface.config import Settings as InsightfaceSettings  # noqa: E402
from engines.dlib.app import build_engine as build_dlib  # noqa: E402
from engines.dlib.config import DlibSettings  # noqa: E402

SAMPLES = Path(__file__).resolve().parent / "samples"


def main() -> None:
    insightface = InsightfaceSettings.from_env()
    insightface.validate()
    dlib = DlibSettings.from_env()
    dlib.validate()

    app = create_multi_app(
        [
            BackendSpec(
                "insightface",
                "/insightface",
                insightface,
                lambda: build_insightface(insightface),
            ),
            BackendSpec("dlib", "/dlib", dlib, lambda: build_dlib(dlib)),
        ],
        title="Face API (multi-backend)",
        version="test",
        description="test",
    )

    with TestClient(app) as client:
        for prefix, backend in (("/insightface", "insightface"), ("/dlib", "dlib")):
            health = client.get(f"{prefix}/v1/health")
            assert health.status_code == 200, health.text
            assert health.json()["status"] == "ready"
            assert health.json()["backend"] == backend

        insightface_body = client.post(
            "/insightface/v1/embeddings",
            files={"image": ("a.jpg", (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes(), "image/jpeg")},
        ).json()
        dlib_body = client.post(
            "/dlib/v1/embeddings",
            files={"image": ("a.jpg", (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes(), "image/jpeg")},
        ).json()
        assert len(insightface_body["faces"][0]["embedding"]) == 512
        assert len(dlib_body["faces"][0]["embedding"]) == 128

        for prefix in ("/insightface", "/dlib"):
            compared = client.post(
                f"{prefix}/v1/compare",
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
            )
            assert compared.status_code == 200, compared.text
            assert compared.json()["matched"] is True

        assert client.get("/v1/health").status_code == 404

    print("multi-backend self-check OK")


if __name__ == "__main__":
    main()
