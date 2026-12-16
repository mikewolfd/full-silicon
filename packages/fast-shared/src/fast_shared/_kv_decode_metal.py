"""Combine partial attention outputs using their base-2 normalizers."""

from __future__ import annotations
from functools import partial
import mlx.core as mx


LN2: float = 0.6931471805599453


@partial(mx.compile, shapeless=True)
def _merge_attention_lse_log2_compiled(
    out1: mx.array,
    lse1_f: mx.array,
    out2: mx.array,
    lse2_f: mx.array,
) -> mx.array:
    zero_f = mx.array([0.0], dtype=mx.float32)  # guard: allow-fp32
    eps_f = mx.array([1e-38], dtype=mx.float32)  # guard: allow-fp32
    ln2_f = mx.array([LN2], dtype=mx.float32)  # guard: allow-fp32
    m = mx.maximum(lse1_f, lse2_f)
    v1 = lse1_f > -1e30
    v2 = lse2_f > -1e30
    w1 = mx.where(v1, mx.exp(mx.where(v1, lse1_f - m, zero_f) * ln2_f), zero_f)
    w2 = mx.where(v2, mx.exp(mx.where(v2, lse2_f - m, zero_f) * ln2_f), zero_f)
    denom = w1 + w2
    inv_d = mx.where(denom > zero_f, 1.0 / mx.maximum(denom, eps_f), zero_f)
    return (out1.astype(mx.float32) * w1 + out2.astype(mx.float32) * w2) * inv_d  # guard: allow-fp32


def merge_attention_lse_log2(
    out1: mx.array,
    lse1: mx.array,
    out2: mx.array,
    lse2: mx.array,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Exact FP32 online-softmax base-2 LSE merge for 2-pass Hydragen shared-prefix + suffix attention."""
    target_dt = out1.dtype if out_dtype is None else out_dtype
    lse1_f = lse1.astype(mx.float32)  # guard: allow-fp32
    lse2_f = lse2.astype(mx.float32)  # guard: allow-fp32
    if lse1_f.ndim == out1.ndim - 1:
        lse1_f = mx.expand_dims(lse1_f, axis=-1)
    if lse2_f.ndim == out2.ndim - 1:
        lse2_f = mx.expand_dims(lse2_f, axis=-1)
    merged = _merge_attention_lse_log2_compiled(out1, lse1_f, out2, lse2_f)
    return merged.astype(target_dt)
