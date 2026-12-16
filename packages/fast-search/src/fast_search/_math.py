"""Pure-NumPy vector math and signature helpers (zero MLX dependency)."""

from __future__ import annotations

import inspect
from typing import Any, Callable

import numpy as np


def truncate_and_normalize(vecs: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Slice embeddings to `[:dim]` and L2-normalize across the trailing axis in `float32`."""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("`vecs` must be at least 1D")
    if dim is None:
        sub = np.array(arr, dtype=np.float32, copy=True, order="C")
    else:
        eff_dim = int(dim)
        if eff_dim <= 0 or eff_dim > arr.shape[-1]:
            raise ValueError(f"Cannot truncate vectors of width {arr.shape[-1]} to dimensions={eff_dim}")
        sub = np.array(arr[..., :eff_dim], dtype=np.float32, copy=True, order="C")
    if sub.size == 0:
        return sub
    norms = np.linalg.norm(sub, axis=-1, keepdims=True)
    sub /= np.maximum(norms, np.float32(1e-12))
    return sub


def accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if `fn` accepts keyword argument `name` (explicitly or via `**kwargs`)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    for p in params:
        if p.name == name and p.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            return True
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False

__all__ = ["accepts_kwarg", "truncate_and_normalize"]
