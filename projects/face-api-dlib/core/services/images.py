"""Upload decoding: bounded, EXIF-corrected, format-checked."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO

import anyio
import cv2
import numpy as np
from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from ..contracts import Settings
from ..errors import ApiError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
CHUNK = 1024 * 1024


@dataclass(slots=True)
class Loaded:
    pixels: np.ndarray
    sha256: str
    filename: str


def load_image(content: bytes, filename: str, settings: Settings) -> Loaded:
    if not content:
        raise ApiError("The image is empty.", code="invalid_image", status=422)
    if len(content) > settings.max_image_bytes:
        raise ApiError("The image exceeds the byte limit.", code="image_too_large", status=413)
    try:
        with Image.open(BytesIO(content)) as source:
            width, height = source.size
            image_format = source.format
            if image_format not in ALLOWED_FORMATS:
                raise ApiError(
                    "Only JPEG, PNG, WebP, and BMP images are supported.",
                    code="invalid_image",
                    status=422,
                )
            if width <= 0 or height <= 0 or width * height > settings.max_image_pixels:
                raise ApiError("The image pixel limit was exceeded.", code="image_too_large", status=413)
            rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    except ApiError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ApiError("The image could not be decoded.", code="invalid_image", status=422) from exc
    return Loaded(
        pixels=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        sha256=hashlib.sha256(content).hexdigest(),
        filename=filename,
    )


async def read_upload(upload: UploadFile, settings: Settings) -> Loaded:
    """Stream the body with a byte cap, then decode off the event loop."""
    chunks = bytearray()
    while chunk := await upload.read(CHUNK):
        if len(chunks) + len(chunk) > settings.max_image_bytes:
            raise ApiError(
                "The image exceeds the configured byte limit.",
                code="image_too_large",
                status=413,
            )
        chunks.extend(chunk)
    return await anyio.to_thread.run_sync(
        lambda: load_image(bytes(chunks), upload.filename or "upload", settings)
    )
