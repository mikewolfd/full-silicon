"""Shared pure-NumPy numeric & BF16 conversion helpers without private codec or eager MLX imports."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np


def _fp16_ceil(x: np.ndarray) -> np.ndarray:
    """Round finite float values upward to the smallest representable float16 >= x."""
    arr = np.asarray(x, dtype=np.float64)
    f16 = arr.astype(np.float16)
    need_up = f16.astype(np.float64) < arr
    return np.where(need_up, np.nextafter(f16, np.float16(np.inf)), f16).astype(np.float16)


def to_numpy_bf16_safe(
    arr: Any,
    *,
    dtype: Any = np.float64,
    copy: bool = False,
) -> np.ndarray:
    """Convert array-like (including `mx.bfloat16` & `mx.float64`) to NumPy without PEP-3118 crashes or MLX import."""
    if not isinstance(arr, np.ndarray):
        mx_mod = sys.modules.get("mlx.core")
        if mx_mod is not None and isinstance(arr, mx_mod.array):
            a_mx = arr.astype(mx_mod.float32) if arr.dtype == mx_mod.bfloat16 else arr  # guard: allow-fp32
            mx_mod.eval(a_mx)  # guard: allow-eval
            return np.array(a_mx, dtype=dtype, copy=True) if copy else np.asarray(a_mx, dtype=dtype)
    arr_np = np.asarray(arr)
    if arr_np.dtype.name == "bfloat16":
        arr_np = arr_np.astype(np.float32)
    return np.array(arr_np, dtype=dtype, copy=True) if copy else np.asarray(arr_np, dtype=dtype)
