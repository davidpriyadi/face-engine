"""Concurrent smoke test for the one-process, two-prefix service.

Example:
  BASE=http://127.0.0.1:9344 .venv/bin/python test_multi_concurrent.py

Sends detect/embeddings/compare to /insightface and /dlib at the same time,
then checks response correctness and reports latency per backend/endpoint.
"""

from __future__ import annotations

import asyncio
import os
import statistics
import time
from pathlib import Path

import httpx

BASE = os.getenv("BASE", "http://127.0.0.1:9344").rstrip("/")
SAMPLES = Path(__file__).resolve().parent / "samples"
ROUNDS = int(os.getenv("ROUNDS", "4"))
TIMEOUT = float(os.getenv("TIMEOUT", "120"))

IMAGE = (SAMPLES / "Rob_Lowe_0001.jpg").read_bytes()
IMAGE_2 = (SAMPLES / "Rob_Lowe_0002.jpg").read_bytes()
IMAGE_OTHER = (SAMPLES / "jntm.jpg").read_bytes()


def files(name: str, content: bytes) -> dict[str, tuple[str, bytes, str]]:
    return {"image": (name, content, "image/jpeg")}


COMPARE_FILES = {
    "source": ("a.jpg", IMAGE, "image/jpeg"),
    "target": ("b.jpg", IMAGE_2, "image/jpeg"),
}


async def one(
    client: httpx.AsyncClient,
    prefix: str,
    endpoint: str,
    payload: dict,
) -> dict:
    started = time.perf_counter()
    response = await client.post(f"{BASE}{prefix}/v1/{endpoint}", **payload)
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "backend": prefix.strip("/"),
        "endpoint": endpoint,
        "status": response.status_code,
        "ms": elapsed,
        "body": response.json() if response.headers.get("content-type", "").startswith("application/json") else {},
        "request_id": response.headers.get("x-request-id"),
    }


async def main() -> None:
    limits = {"insightface": 512, "dlib": 128}
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        health = await asyncio.gather(
            client.get(f"{BASE}/insightface/v1/health"),
            client.get(f"{BASE}/dlib/v1/health"),
        )
        for response in health:
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "ready"
        print("health: both ready")

        jobs = []
        for _ in range(ROUNDS):
            for prefix in ("/insightface", "/dlib"):
                jobs.append(one(client, prefix, "detect", {"files": files("a.jpg", IMAGE), "data": {"max_faces": "5"}}))
                jobs.append(one(client, prefix, "embeddings", {"files": files("a.jpg", IMAGE)}))
                jobs.append(one(client, prefix, "compare", {"files": COMPARE_FILES}))

        started = time.perf_counter()
        results = await asyncio.gather(*jobs)
        wall_ms = (time.perf_counter() - started) * 1000

    assert len(results) == ROUNDS * 6
    request_ids = set()
    latencies: dict[tuple[str, str], list[float]] = {}
    for result in results:
        key = (result["backend"], result["endpoint"])
        latencies.setdefault(key, []).append(result["ms"])
        assert result["status"] == 200, result
        assert result["request_id"], result
        request_ids.add(result["request_id"])
        body = result["body"]
        if result["endpoint"] == "detect":
            assert body["faces"], result
        elif result["endpoint"] == "embeddings":
            face = body["faces"][0]
            assert len(face["embedding"]) == limits[result["backend"]], result
            assert any(value != 0.0 for value in face["embedding"]), result
        elif result["endpoint"] == "compare":
            assert body["matched"] is True, result
            assert body["similarity"] > 0.4, result

    assert len(request_ids) == len(results), "request_id should be unique per request"

    print(f"total requests: {len(results)} ({ROUNDS} rounds x 2 backends x 3 endpoints)")
    print(f"wall time: {wall_ms:.1f} ms")
    print(f"{'backend':12s} {'endpoint':11s} {'n':>3s} {'min':>8s} {'avg':>8s} {'p95':>8s} {'max':>8s}")
    for backend in ("insightface", "dlib"):
        for endpoint in ("detect", "embeddings", "compare"):
            values = sorted(latencies[(backend, endpoint)])
            p95 = values[min(len(values) - 1, int(len(values) * 0.95))]
            print(
                f"{backend:12s} {endpoint:11s} {len(values):3d} "
                f"{values[0]:8.1f} {statistics.mean(values):8.1f} "
                f"{p95:8.1f} {values[-1]:8.1f}"
            )

    print("concurrent multi-backend test OK")


if __name__ == "__main__":
    asyncio.run(main())
