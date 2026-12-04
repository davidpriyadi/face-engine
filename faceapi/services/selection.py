"""Turning a detected face into a usable result, or the documented error."""

from __future__ import annotations

from ..errors import ApiError
from ..inference.types import Face


def require_usable_face(faces: list[Face], *, side: str | None = None) -> Face:
    """Return the selected face or raise the documented error.

    A missing embedding is the only failure left now that liveness is gone.
    """
    if not faces:
        detail = {"side": side} if side else {}
        message = (
            f"No usable face was detected in {side}." if side else "No usable face was detected."
        )
        raise ApiError(message, code="face_not_found", status=422, **detail)

    face = faces[0]
    if face.embedding is None:
        raise ApiError(
            "Recognition embedding is unavailable.",
            code="embedding_unavailable",
            status=422,
        )
    return face
