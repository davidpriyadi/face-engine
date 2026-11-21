"""Turning a detected face into a usable result, or the documented error."""

from __future__ import annotations

from ..errors import ApiError
from ..inference.types import Face


def require_usable_face(
    faces: list[Face], *, mode: str, side: str | None = None
) -> Face:
    """Return the selected face or raise the liveness/embedding error.

    Order matters: a rejected crop is a different reality from a spoof, and a
    missing embedding is different from both. Clients key off the code.
    """
    if not faces:
        detail = {"side": side} if side else {}
        message = (
            f"No usable face was detected in {side}." if side else "No usable face was detected."
        )
        raise ApiError(message, code="face_not_found", status=422, **detail)

    face = faces[0]
    if face.liveness is not None:
        details: dict[str, object] = {"liveness": dict(face.liveness)}
        if side:
            details["side"] = side
        if face.liveness["status"] == "input_rejected":
            reason = face.liveness.get("reason")
            raise ApiError(
                reason if isinstance(reason, str) and reason.strip()
                else "Input does not meet liveness requirements.",
                code="liveness_input_rejected",
                status=422,
                **details,
            )
        if face.liveness["is_live"] is not True and mode == "normal":
            raise ApiError(
                "The face did not pass liveness detection.",
                code="liveness_fake",
                status=422,
                **details,
            )

    if face.embedding is None:
        raise ApiError(
            "Recognition embedding is unavailable.",
            code="embedding_unavailable",
            status=422,
            **({"liveness": dict(face.liveness)} if face.liveness is not None else {}),
        )
    return face
