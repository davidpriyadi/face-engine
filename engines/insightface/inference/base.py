"""Provider selection and shared scoring helpers for the ONNX engines.

A provider list is ordered by preference. CUDA is requested first when asked for
and silently dropped to CPU only if the runtime genuinely lacks it — but explicitly
asking for CUDA on a CPU-only runtime is an error, not a surprise downgrade.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SIZES = ((96, 96), (512, 512))
DEFAULT_DET_THRESHOLD = 0.50
DEFAULT_NMS_THRESHOLD = 0.40
DEFAULT_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"


def available_providers() -> list[str]:
    import onnxruntime as ort

    return list(ort.get_available_providers())


def default_providers() -> tuple[str, ...]:
    """CUDA when the runtime exposes it, CPU otherwise.

    This only applies when EXECUTION_PROVIDER is unset. An explicit request is
    still validated verbatim, so asking for CUDA on a CPU-only runtime fails
    instead of silently downgrading.
    """
    return (CUDA_PROVIDER,) if CUDA_PROVIDER in available_providers() else (DEFAULT_PROVIDER,)


def resolve_providers(requested: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Return the ordered provider list that will actually be used.

    CUDA requests also enable the CPU fallback so a single node without a GPU
    does not fail an otherwise valid deployment; every other request must be
    available verbatim.
    """
    present = available_providers()
    resolved: list[str] = []
    for name in requested:
        if name in present:
            resolved.append(name)
        elif name == CUDA_PROVIDER:
            raise RuntimeError(
                f"{CUDA_PROVIDER} was requested but onnxruntime only has {present}. "
                "Install onnxruntime-gpu (and CUDA/cuDNN) or set "
                "EXECUTION_PROVIDER=CPUExecutionProvider."
            )
        else:
            raise RuntimeError(f"unknown execution provider {name!r}; available {present}")
    if CUDA_PROVIDER in resolved and DEFAULT_PROVIDER not in resolved:
        # Per-node fallback: a missing GPU op runs on CPU instead of crashing.
        resolved.append(DEFAULT_PROVIDER)
    if not resolved:
        raise RuntimeError(f"no usable execution provider; available {present}")
    return tuple(resolved)


def parse_sizes(raw: str | None) -> tuple[tuple[int, int], ...]:
    if not raw:
        return DEFAULT_SIZES
    sizes = []
    for chunk in raw.split(","):
        width, _, height = chunk.strip().lower().partition("x")
        sizes.append((int(width), int(height)))
    if not sizes or any(w <= 0 or h <= 0 for w, h in sizes):
        raise ValueError(f"invalid DET_SIZES: {raw!r}")
    return tuple(sizes)


def l2_normalize(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("model returned a zero or non-finite embedding")
    result = vector / norm
    if not np.all(np.isfinite(result)):
        raise ValueError("model returned a non-finite embedding")
    return result.astype(np.float32, copy=False)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Re-normalize defensively; upstream trusts unit-length input."""
    left, right = l2_normalize(left), l2_normalize(right)
    if left.shape != right.shape:
        raise ValueError("embedding dimensions do not match")
    return float(np.clip(np.dot(left, right), -1.0, 1.0))
