"""InsightFace inference primitives: ONNX sessions, detection, recognition."""

from core.concurrency import Limiter
from core.quality import enrich_quality
from core.types import Face

from .base import (
    DEFAULT_DET_THRESHOLD,
    DEFAULT_NMS_THRESHOLD,
    DEFAULT_PROVIDER,
    DEFAULT_SIZES,
    available_providers,
    cosine_similarity,
    l2_normalize,
    parse_sizes,
    resolve_providers,
)

__all__ = [
    "DEFAULT_DET_THRESHOLD",
    "DEFAULT_NMS_THRESHOLD",
    "DEFAULT_PROVIDER",
    "DEFAULT_SIZES",
    "Face",
    "Limiter",
    "available_providers",
    "cosine_similarity",
    "enrich_quality",
    "l2_normalize",
    "parse_sizes",
    "resolve_providers",
]
