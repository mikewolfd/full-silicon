"""Pure-NumPy post-norm Walsh-Hadamard block rotation helpers for ANE W8 quantization.

Extracted from ``fast_shared.ane_ffn`` so callers such as
``packages/fast-gemma4/scripts/build_ane_models.py`` can apply post-norm
Hadamard rotations with zero MLX, zero ``ctypes``, and zero private Apple
``_ANEClient``/``AneWave`` SPI imports.
"""

from __future__ import annotations

import functools
import math

import numpy as np

ANE_FFN_INPUT_BLOCK = 128
DEFAULT_HADAMARD_SEED = 20260930


@functools.lru_cache(maxsize=8)
def hadamard_matrix(n: int) -> np.ndarray:
    """Return unnormalized Sylvester Walsh-Hadamard matrix H_n (float32, n x n)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a positive power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]]).astype(np.float32, copy=False)
    return h


def make_hadamard_signs(dim: int, seed: int = DEFAULT_HADAMARD_SEED) -> np.ndarray:
    """Deterministic Rademacher {+1, -1} vector (float32) of length `dim`."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    rng = np.random.Generator(np.random.MT19937(int(seed)))
    bits = rng.integers(0, 2, size=dim, dtype=np.int32)
    return (bits * 2 - 1).astype(np.float32)


def hadamard_rotate_blocks(
    x: np.ndarray,
    block_size: int,
    signs: np.ndarray | None = None,
) -> np.ndarray:
    """Apply block-diagonal post-norm orthogonal Hadamard Q_b = H_b * diag(s) / sqrt(b)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >= 1D array, got shape {arr.shape}")
    dim = arr.shape[-1]
    if dim % block_size != 0:
        raise ValueError(f"Last dimension {dim} is not divisible by block_size {block_size}")
    if signs is not None:
        s = np.asarray(signs, dtype=np.float32)
        if s.shape != (dim,):
            raise ValueError(f"Expected signs shape {(dim,)}, got {s.shape}")
        arr = arr * s
    h = hadamard_matrix(block_size)
    inv_sqrt_b = np.float32(1.0 / math.sqrt(float(block_size)))
    blocks = arr.shape[:-1] + (dim // block_size, block_size)
    rotated = (arr.reshape(blocks) @ h) * inv_sqrt_b
    return rotated.reshape(arr.shape)


__all__ = [
    "ANE_FFN_INPUT_BLOCK",
    "DEFAULT_HADAMARD_SEED",
    "hadamard_matrix",
    "hadamard_rotate_blocks",
    "make_hadamard_signs",
]
