"""Integration self-check for the verify orchestrator.

Run with the service and the InsightFace backend already up:
    BASE=http://127.0.0.1:9343 python test_verify.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

BASE = os.getenv("BASE", "http://127.0.0.1:9343").rstrip("/")
SAMPLES = Path(__file__).resolve().parent / "samples"
TIMEOUT = float(os.getenv("TIMEOUT", "120"))

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name} {detail}")


def image(name: str) -> tuple[str, bytes, str]:
    return (name, (SAMPLES / name).read_bytes(), "image/jpeg")


def main() -> int:
    with httpx.Client(base_url=BASE, timeout=TIMEOUT) as client:
        print("health")
        r = client.get("/health")
        check("health 200", r.status_code == 200, str(r.status_code))
        check("backend ready", r.json().get("backend_ready") is True, r.text[:200])

        print("verify same person")
        r = client.post(
            "/v1/verify",
            files={
                "source": image("Rob_Lowe_0001.jpg"),
                "target": image("Rob_Lowe_0002.jpg"),
            },
        )
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        check("status 200", r.status_code == 200, r.text[:300])
        check("matched true", body.get("matched") is True, str(body.get("matched")))
        check(
            "detection source 1 face",
            body.get("detection", {}).get("source", {}).get("face_count") == 1,
            str(body.get("detection", {}).get("source")),
        )
        check(
            "detection target 1 face",
            body.get("detection", {}).get("target", {}).get("face_count") == 1,
            str(body.get("detection", {}).get("target")),
        )
        check(
            "timings present",
            all(k in body.get("timings", {}) for k in ("detect_ms", "compare_ms", "total_ms")),
            str(body.get("timings")),
        )
        check(
            "comparison present",
            body.get("comparison", {}).get("similarity") is not None,
            str(body.get("comparison")),
        )

        print("verify different person")
        r = client.post(
            "/v1/verify",
            files={
                "source": image("Rob_Lowe_0001.jpg"),
                "target": image("jntm.jpg"),
            },
        )
        body = r.json()
        check("status 200", r.status_code == 200, r.text[:300])
        check("matched false", body.get("matched") is False, str(body.get("matched")))

        print("threshold override")
        r = client.post(
            "/v1/verify",
            files={
                "source": image("Rob_Lowe_0001.jpg"),
                "target": image("Rob_Lowe_0002.jpg"),
            },
            data={"threshold": "0.99"},
        )
        body = r.json()
        check("status 200", r.status_code == 200, r.text[:300])
        check("threshold echoed", body.get("threshold") == 0.99, str(body.get("threshold")))
        check("matched false at 0.99", body.get("matched") is False, str(body.get("matched")))

        print("invalid image")
        r = client.post(
            "/v1/verify",
            files={
                "source": ("bad.txt", b"bukan gambar", "text/plain"),
                "target": image("Rob_Lowe_0002.jpg"),
            },
        )
        body = r.json()
        check("status 422", r.status_code == 422, str(r.status_code))
        check(
            "code invalid_image",
            body.get("error", {}).get("code") == "invalid_image",
            str(body.get("error")),
        )

        print("missing field")
        r = client.post("/v1/verify", files={"source": image("Rob_Lowe_0001.jpg")})
        body = r.json()
        check("status 400", r.status_code == 400, str(r.status_code))
        check(
            "code invalid_request",
            body.get("error", {}).get("code") == "invalid_request",
            str(body.get("error")),
        )

    print(f"\n{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
