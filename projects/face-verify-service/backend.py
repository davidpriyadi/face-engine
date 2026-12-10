"""Async client for the InsightFace backend service."""

from __future__ import annotations

import httpx

from errors import ApiError


class BackendClient:
    def __init__(self, base_url: str, timeout: float, api_key: str | None = None) -> None:
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            headers=headers,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _post(
        self,
        path: str,
        *,
        files: dict[str, tuple[str, bytes, str]],
        data: dict[str, str],
    ) -> dict:
        try:
            response = await self._client.post(path, files=files, data=data)
        except httpx.RequestError as exc:
            raise ApiError(
                f"Backend is unreachable: {exc}",
                code="backend_unavailable",
                status=502,
                backend=self.base_url,
            ) from exc

        if response.status_code >= 400:
            try:
                error = response.json().get("error", {})
            except ValueError:
                error = {}
            details = error.get("details") or {}
            if not isinstance(details, dict):
                details = {"detail": details}
            raise ApiError(
                error.get("message", f"Backend returned HTTP {response.status_code}."),
                code=error.get("code", "backend_error"),
                status=response.status_code,
                backend=self.base_url,
                **details,
            )
        return response.json()

    async def detect(
        self, filename: str, content: bytes, content_type: str, max_faces: int
    ) -> dict:
        return await self._post(
            "/v1/detect",
            files={"image": (filename, content, content_type)},
            data={"max_faces": str(max_faces)},
        )

    async def compare(
        self,
        source: tuple[str, bytes, str],
        target: tuple[str, bytes, str],
        threshold: float | None,
    ) -> dict:
        data: dict[str, str] = {}
        if threshold is not None:
            data["threshold"] = str(threshold)
        return await self._post(
            "/v1/compare",
            files={"source": source, "target": target},
            data=data,
        )

    async def health(self) -> tuple[int, dict]:
        try:
            response = await self._client.get("/v1/health", timeout=3.0)
            return response.status_code, response.json()
        except (httpx.RequestError, ValueError):
            return 0, {}

    async def system(self) -> dict:
        try:
            response = await self._client.get("/v1/system", timeout=10.0)
        except httpx.RequestError as exc:
            raise ApiError(
                f"Backend is unreachable: {exc}",
                code="backend_unavailable",
                status=502,
                backend=self.base_url,
            ) from exc
        if response.status_code >= 400:
            raise ApiError(
                "Backend system endpoint failed.",
                code="backend_error",
                status=502,
                backend=self.base_url,
            )
        return response.json()
