"""Contracts shared by every inference backend.

The API layer depends only on these protocols; it never imports a concrete
backend. Adding a backend means implementing ``Backend`` and supplying a
settings object with the ``Settings`` attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .types import Face


@runtime_checkable
class Settings(Protocol):
    api_key: str | None
    default_threshold: float
    max_detected_faces: int
    max_image_bytes: int
    max_image_pixels: int
    request_timeout_seconds: float


@runtime_checkable
class Backend(Protocol):
    @property
    def embedding_dimension(self) -> int: ...

    @property
    def provider(self) -> str: ...

    def startup(self) -> None: ...

    def close(self) -> None: ...

    def analyze(
        self,
        image: np.ndarray,
        *,
        require_embeddings: bool = True,
        max_faces: int | None = None,
        single_face: bool = False,
    ) -> list[Face]: ...

    def similarity(self, left: np.ndarray, right: np.ndarray) -> float: ...

    def summary(self) -> dict[str, object]: ...

    def session_report(self) -> list[dict[str, object]]: ...


@dataclass(slots=True)
class BackendContext:
    """One mounted backend: its settings and running engine."""

    settings: Settings
    backend: Backend
