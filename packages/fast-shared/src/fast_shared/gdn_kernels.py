"""Threadgroup-staged `GdnDecodeShared` Metal kernels (`FP32`/`BF16`/`INT8 block-32`/`INT8+EF4`) and pure-MLX fallback.

`int8_ef4` is the `auto` quantized default for `B >= 8` (`B >= 4` on `<= 28 GB` hosts): block-32 `INT8` codes and
`BF16` scales identical to `int8_blk32`, plus the quantization residual of each element stored as a signed 4-bit nibble
on the centered odd 15-level grid in units of `scale / 15` (`[-7, +7]` around `8`, `nib == 0` reserved as zero-init
sentinel; 4 nibbles per `uint16`, `0.5 B/elem`, no extra scale arrays). In Model-I pre-transition restoration, the
residual is added back (times `GDN_EF4_DECAY = 1.0`) when the state is loaded, bounding 1-step residual error by
`scale / 30` (1-step MSE `1/2700`, `alpha_ef = 224/225`). Layer 0 stays `fp32` (`gdn_layer_state_mode`), avoiding the
`-21 dB` `int8_blk32` precision cliff; plain `int8_blk32` remains opt-in only.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache, partial
import math
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .hw_check import host_phys_memory_gib
from .prefix_tree import dequantize_gdn_state_block32, quantize_gdn_state_block32

VALID_GDN_STATE_MODES: tuple[str, ...] = ("fp32", "bf16", "int8_blk32", "int8_ef4")
GDN_BLK32_STATE_MODES: tuple[str, ...] = ("int8_blk32", "int8_ef4")

_STATE_MODE_ALIASES: dict[str, str] = {
    "fp32": "fp32",
    "float32": "fp32",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "int8_blk32": "int8_blk32",
    "int8": "int8_blk32",
    "i8": "int8_blk32",
    "int8_ef4": "int8_ef4",
    "i8_ef4": "int8_ef4",
}

GDN_EF4_DECAY = 1.0
_EF4_DENOM = 15.0
# fp32 value of one residual nibble step times the decay; the Metal kernels embed this exact constant.
_EF4_STEP = float(np.float32(GDN_EF4_DECAY) / np.float32(_EF4_DENOM))


@partial(mx.compile, shapeless=True)
def _rmsnorm_gated_compiled(
    y: mx.array,
    z: mx.array,
    weight: mx.array,
    eps: float,
    activation: str = "silu",
    bf16_exact: bool = False,
) -> mx.array:
    if activation == "sigmoid" and bf16_exact:
        yf = mx.fast.rms_norm(y, weight.astype(y.dtype), eps).astype(mx.float32)
        return (yf * mx.sigmoid(z.astype(mx.float32))).astype(y.dtype)
    yf = mx.fast.rms_norm(y.astype(mx.float32), weight.astype(mx.float32), eps)
    zf = z.astype(mx.float32)
    zf = nn.silu(zf) if activation == "silu" else mx.sigmoid(zf)
    return (yf * zf).astype(y.dtype)


class RMSNormGated(nn.Module):
    """Apply unshifted RMSNorm and an FP32 gate, with optional BF16 norm rounding."""

    def __init__(self, weight: mx.array, eps: float = 1e-6, activation: str = "silu",
                 *, bf16_exact: bool = False) -> None:
        super().__init__()
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"Unsupported RMSNormGated activation {activation!r}. Use 'silu' or 'sigmoid'.")
        self.weight = weight.astype(mx.bfloat16)
        self.eps = float(eps)
        self.activation = activation
        self.bf16_exact = bf16_exact

    def __call__(self, y: mx.array, z: mx.array) -> mx.array:
        return _rmsnorm_gated_compiled(y, z, self.weight, self.eps, self.activation, self.bf16_exact)


@partial(mx.compile, shapeless=True)
def fused_swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


@partial(mx.compile, shapeless=True)
def fused_sigmoid_attn_gate(attn_out: mx.array, gate: mx.array) -> mx.array:
    return (attn_out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(attn_out.dtype)


@partial(mx.compile, shapeless=True)
def compute_gdn_gates(
    A_log: mx.array,
    a: mx.array,
    dt_bias: mx.array,
    b: mx.array,
    *,
    bf16_exact: bool = False,
) -> tuple[mx.array, mx.array]:
    if bf16_exact:
        decay = nn.softplus(a + dt_bias.astype(a.dtype)).astype(mx.float32)
        return mx.exp(-mx.exp(A_log.astype(mx.float32)) * decay), mx.sigmoid(b)
    g = mx.exp(
        -mx.exp(A_log.astype(mx.float32))
        * nn.softplus(a.astype(mx.float32) + dt_bias.astype(mx.float32))
    )
    beta = mx.sigmoid(b.astype(mx.float32)).astype(a.dtype)
    return g, beta


@partial(mx.compile, shapeless=True)
def normalize_gdn_qk(
    q: mx.array,
    k: mx.array,
    inv_scale: float,
    rms_eps: float,
    *,
    bf16_exact: bool = False,
) -> tuple[mx.array, mx.array]:
    """Use Qwen3 FP32 RMS normalization or Qwen4 BF16 L2 normalization.

    When `bf16_exact=True` receives `mx.float16` inputs, upcasts safely to FP32 before squaring
    so `|x| > sqrt(65504)` cannot overflow `mx.square(x)` to `+inf` and zero-wipe via `rsqrt(+inf)`.
    """
    if bf16_exact:
        q_is_f16 = q.dtype == mx.float16
        k_is_f16 = k.dtype == mx.float16
        qf = q.astype(mx.float32) if q_is_f16 else q
        kf = k.astype(mx.float32) if k_is_f16 else k
        qn = qf * mx.rsqrt(mx.sum(mx.square(qf), axis=-1, keepdims=True) + 1e-6)
        kn = kf * mx.rsqrt(mx.sum(mx.square(kf), axis=-1, keepdims=True) + 1e-6)
        qn = qn * inv_scale
        return (qn.astype(q.dtype) if q_is_f16 else qn), (kn.astype(k.dtype) if k_is_f16 else kn)
    qf = mx.fast.rms_norm(q.astype(mx.float32), None, rms_eps) * (inv_scale * inv_scale)
    kf = mx.fast.rms_norm(k.astype(mx.float32), None, rms_eps) * inv_scale
    return qf.astype(q.dtype), kf.astype(k.dtype)


@partial(mx.compile, shapeless=True)
def normalize_gdn_qk_l2(
    q: mx.array,
    k: mx.array,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Normalize each vector by sqrt(sum(x**2) + eps) in FP32, with no head-dimension scaling."""
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + eps)
    kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + eps)
    return qf.astype(q.dtype), kf.astype(k.dtype)


@mx.compile
def apply_partial_rope_trig(
    x: mx.array,
    cos_a: mx.array,
    sin_a: mx.array,
    rot_dims: int,
) -> mx.array:
    """Apply non-traditional (`GPT-NeoX` half-split) RoPE to the leading `rot_dims` of `x`."""
    half = rot_dims // 2
    x_rot, x_pass = mx.split(x, [rot_dims], axis=-1)
    x0, x1 = mx.split(x_rot, [half], axis=-1)
    c = cos_a.astype(x.dtype)
    s = sin_a.astype(x.dtype)
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return mx.concatenate([y0, y1, x_pass], axis=-1)


def permute_q_proj_rows_to_q_gate(
    arr: mx.array,
    num_q_heads: int,
    head_dim: int,
) -> tuple[mx.array, mx.array]:
    """Split Qwen3.5 interleaved `[num_q_heads, 2, head_dim, ...]` rows into `(query_rows, gate_rows)` (`0` ULP)."""
    tail_shape = arr.shape[1:]
    reshaped = arr.reshape((num_q_heads, 2, head_dim, *tail_shape))
    q_rows = mx.contiguous(reshaped[:, 0].reshape((num_q_heads * head_dim, *tail_shape)))
    g_rows = mx.contiguous(reshaped[:, 1].reshape((num_q_heads * head_dim, *tail_shape)))
    return q_rows, g_rows


def split_linear_q_proj_to_q_gate(
    lin: nn.Module,
    num_q_heads: int,
    head_dim: int,
) -> tuple[nn.Module, nn.Module]:
    """Split a `Linear` or `QuantizedLinear` `q_proj` along axis 0 into `(q_query_lin, q_gate_lin)` with `0.0` ULP."""
    out_half = num_q_heads * head_dim
    if isinstance(lin, nn.QuantizedLinear):
        in_dims = (int(lin.weight.shape[1]) * 32) // int(lin.bits)
        wq, wg = permute_q_proj_rows_to_q_gate(lin.weight, num_q_heads, head_dim)
        sq, sg = permute_q_proj_rows_to_q_gate(lin.scales, num_q_heads, head_dim)
        has_b = getattr(lin, "biases", None) is not None
        lq = nn.QuantizedLinear(in_dims, out_half, bias=False, group_size=lin.group_size, bits=lin.bits)
        lg = nn.QuantizedLinear(in_dims, out_half, bias=False, group_size=lin.group_size, bits=lin.bits)
        lq.weight, lq.scales = wq, sq
        lg.weight, lg.scales = wg, sg
        if has_b:
            bq, bg = permute_q_proj_rows_to_q_gate(lin.biases, num_q_heads, head_dim)
            lq.biases, lg.biases = bq, bg
        if getattr(lin, "bias", None) is not None:
            bi_q, bi_g = permute_q_proj_rows_to_q_gate(lin.bias, num_q_heads, head_dim)
            lq.bias, lg.bias = bi_q, bi_g
        return lq, lg

    if isinstance(lin, nn.Linear):
        in_dims = int(lin.weight.shape[1])
        has_bias = "bias" in lin
        wq, wg = permute_q_proj_rows_to_q_gate(lin.weight, num_q_heads, head_dim)
        lq = nn.Linear(in_dims, out_half, bias=has_bias)
        lg = nn.Linear(in_dims, out_half, bias=has_bias)
        lq.weight, lg.weight = wq, wg
        if has_bias:
            bi_q, bi_g = permute_q_proj_rows_to_q_gate(lin.bias, num_q_heads, head_dim)
            lq.bias, lg.bias = bi_q, bi_g
        return lq, lg

    raise TypeError(f"Unsupported q_proj module type: {type(lin)}")


def quantize_gdn_state_int8(state: mx.array) -> tuple[mx.array, mx.array]:
    """Block-32 symmetric `INT8` compression (`3.76x` memory reduction) via `fast_shared.prefix_tree`."""
    if int(state.shape[-1]) % 32 != 0:
        raise ValueError(f"GDN Dk must be divisible by 32 for block-32 INT8 codec, got {state.shape[-1]}")
    return quantize_gdn_state_block32(state)


def dequantize_gdn_state_int8(
    codes: mx.array,
    scales: mx.array,
    *,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Restore `[B, Hv, Dv, Dk]` GDN recurrent state from block-32 `(int8 codes, bfloat16 scales)`."""
    return dequantize_gdn_state_block32(codes, scales, out_dtype=dtype)


def _host_phys_memory_gb() -> float:
    return host_phys_memory_gib(default=24.0)


def normalize_gdn_state_mode(mode: str) -> str:
    """Normalize a canonical GDN live-state storage mode (`'fp32'`, `'bf16'`, `'int8_blk32'`, or `'int8_ef4'`)."""
    key = str(mode).strip().lower()
    norm = _STATE_MODE_ALIASES.get(key)
    if norm is None:
        raise ValueError(
            f"Unsupported GDN state mode {mode!r}; expected one of {VALID_GDN_STATE_MODES} or 'auto'"
        )
    return norm


def resolve_gdn_state_mode(
    mode: str | None = "auto",
    *,
    batch_size: int = 1,
    head_k_dim: int = 128,
    host_gb: float | None = None,
    env_var: str = "FAST_QWEN3_GDN_STATE_MODE",
) -> str:
    """Use the explicit mode, then `env_var`, then choose based on batch size and host memory."""
    metal_ok = bool(mx.metal.is_available())
    dk = int(head_k_dim)
    blk32_ok = dk >= 32 and (dk % 32 == 0)

    raw = "" if mode is None else str(mode).strip().lower()
    if raw in ("", "auto"):
        env_raw = os.environ.get(env_var, "").strip()
        if env_raw and env_raw.lower() != "auto":
            chosen = normalize_gdn_state_mode(env_raw)
            if chosen in GDN_BLK32_STATE_MODES and not blk32_ok:
                return "bf16" if metal_ok else "fp32"
            return chosen
        eff_host_gb = _host_phys_memory_gb() if host_gb is None else float(host_gb)
        b = int(batch_size)
        if metal_ok and blk32_ok and (b >= 8 or (eff_host_gb <= 28.0 and b >= 4)):
            # Default quantized auto mode to `int8_ef4` (Layer-0 FP32 via `gdn_layer_state_mode`),
            # preventing the `-21 dB` `int8_blk32` precision cliff on B >= 8 batches (`fs-qwk2`).
            return "int8_ef4"
        # At B < 8 (< 4 on 24 GB), GDN state fits comfortably in SLC and native
        # `mx.fast.gated_delta_update` avoids Metal kernel dispatch overhead on PLD T<=5 steps.
        return "fp32"

    chosen = normalize_gdn_state_mode(raw)
    if chosen in GDN_BLK32_STATE_MODES and not blk32_ok:
        return "bf16" if metal_ok else "fp32"
    return chosen


def gdn_layer_state_mode(mode: str, layer_idx: int) -> str:
    """Per-layer storage mode: `int8_ef4` keeps model layer 0 in `fp32` (its drift feeds every later layer)."""
    return "fp32" if mode == "int8_ef4" and int(layer_idx) == 0 else mode


def _quantize_blk32(state: mx.array, *, ef4: bool) -> tuple[mx.array, ...]:
    st = state.astype(mx.float32)
    b_sz, hv, dv, dk = (int(d) for d in st.shape)
    if dk < 32 or (dk % 32) != 0:
        raise ValueError(f"GDN Dk must be >= 32 and divisible by 32 for block-32 state, got {dk}")
    if st.size == 0:
        empty: tuple[mx.array, ...] = (
            mx.zeros((b_sz, hv, dv, dk), dtype=mx.int8),
            mx.zeros((b_sz, hv, dv, dk // 32), dtype=mx.bfloat16),
        )
        return (*empty, mx.zeros((b_sz, hv, dv, dk // 4), dtype=mx.uint16)) if ef4 else empty
    blocks = st.reshape(b_sz, hv, dv, dk // 32, 32)
    finite_blk = mx.all(mx.isfinite(blocks), axis=-1)
    amax = mx.max(mx.abs(mx.where(finite_blk[..., None], blocks, 0.0)), axis=-1)
    sc_bf = (amax * (1.0 / 127.0)).astype(mx.bfloat16)
    nan_bf = mx.array(float("nan"), dtype=mx.bfloat16)
    scales = mx.where(finite_blk, sc_bf, nan_bf)
    sc_f32 = scales.astype(mx.float32)[..., None]
    ok = finite_blk[..., None] & (sc_f32 > 0.0)
    denom = mx.where(ok, sc_f32, 1.0)
    scaled = mx.where(ok, blocks / denom, 0.0)
    q = mx.clip(mx.round(scaled), -127.0, 127.0)
    codes = q.astype(mx.int8).reshape(b_sz, hv, dv, dk)
    if not ef4:
        return codes, scales
    # Centered odd 15-level residual in units of scale/15 lies in [-7, 7] (|scaled - q| <= 0.5, max err scale/30);
    # nibble 0 is reserved as the "no residual" zero-init sentinel.
    nib = mx.where(ok, mx.clip(mx.round((scaled - q) * _EF4_DENOM), -7.0, 7.0) + 8.0, 0.0).astype(mx.uint32)
    quads = nib.reshape(b_sz, hv, dv, dk // 4, 4)
    packed = quads[..., 0] | (quads[..., 1] << 4) | (quads[..., 2] << 8) | (quads[..., 3] << 12)
    return codes, scales, packed.astype(mx.uint16)


def quantize_gdn_state_blk32(state: mx.array) -> tuple[mx.array, mx.array]:
    """Compress `[B, Hv, Dv, Dk]` GDN state into block-32 symmetric `INT8` + `BF16` scales with `NaN`/`Inf` guard."""
    codes, scales = _quantize_blk32(state, ef4=False)
    return codes, scales


def quantize_gdn_state_ef4(state: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """`quantize_gdn_state_blk32` codes/scales plus the packed 4-bit residual (`[B, Hv, Dv, Dk // 4]` `uint16`)."""
    codes, scales, ef = _quantize_blk32(state, ef4=True)
    return codes, scales, ef


def dequantize_gdn_state_ef4(
    codes: mx.array,
    scales: mx.array,
    ef: mx.array,
    *,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Restore `[B, Hv, Dv, Dk]` state as `(code + nibble * GDN_EF4_DECAY / 15) * scale`, matching the kernels."""
    b_sz, hv, dv, dk = (int(d) for d in codes.shape)
    u = ef.astype(mx.uint32)
    nib = mx.stack([u & 0xF, (u >> 4) & 0xF, (u >> 8) & 0xF, (u >> 12) & 0xF], axis=-1).astype(mx.int32)
    resid = mx.where(nib == 0, 0, nib - 8).astype(mx.float32).reshape(b_sz, hv, dv, dk // 32, 32)
    c_blk = codes.astype(mx.float32).reshape(b_sz, hv, dv, dk // 32, 32)
    step = mx.array(_EF4_STEP, dtype=mx.float32)
    vals = (c_blk + resid * step) * scales.astype(mx.float32)[..., None]
    return vals.reshape(b_sz, hv, dv, dk).astype(dtype)


def dequantize_gdn_state(state: tuple[Any, ...], *, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Dense view of a block-32 `(codes, scales)` or `(codes, scales, ef4)` state tuple."""
    if len(state) > 2 and state[2] is not None:
        return dequantize_gdn_state_ef4(state[0], state[1], state[2], dtype=dtype)
    return dequantize_gdn_state_int8(state[0], state[1], dtype=dtype)


def _blk32_state(
    state: mx.array | tuple[Any, ...] | None,
    shape: tuple[int, int, int, int],
    *,
    ef4: bool,
) -> tuple[mx.array, ...]:
    """Coerce `None` / dense / `(codes, scales[, ef4])` state into kernel-ready block-32 arrays for one mode."""
    b_sz, hv, dv, dk = shape
    if state is not None and not isinstance(state, tuple):
        return quantize_gdn_state_ef4(state) if ef4 else quantize_gdn_state_blk32(state)
    if state is None:
        codes = mx.zeros((b_sz, hv, dv, dk), dtype=mx.int8)
        scales = mx.zeros((b_sz, hv, dv, dk // 32), dtype=mx.bfloat16)
        ef = None
    else:
        codes = state[0] if state[0].dtype == mx.int8 else state[0].astype(mx.int8)
        scales = state[1] if state[1].dtype == mx.bfloat16 else state[1].astype(mx.bfloat16)
        ef = state[2] if len(state) > 2 else None
    if not ef4:
        return codes, scales
    if ef is None:
        ef = mx.zeros((*codes.shape[:3], int(codes.shape[3]) // 4), dtype=mx.uint16)
    return codes, scales, ef


_GDN_STATE_LOAD_HEADER = """
inline float4 _gdn_load_f4(const device float* p) {
  return *reinterpret_cast<const device float4*>(p);
}
inline float4 _gdn_load_f4(const constant float* p) {
  return *reinterpret_cast<const constant float4*>(p);
}
template <typename T>
inline float4 _gdn_load_f4(const device T* p) {
  return float4(
      static_cast<float>(p[0]),
      static_cast<float>(p[1]),
      static_cast<float>(p[2]),
      static_cast<float>(p[3]));
}
template <typename T>
inline float4 _gdn_load_f4(const constant T* p) {
  return float4(
      static_cast<float>(p[0]),
      static_cast<float>(p[1]),
      static_cast<float>(p[2]),
      static_cast<float>(p[3]));
}
inline vec<int8_t, 4> _gdn_load_i8x4(const device int8_t* p) {
  return *reinterpret_cast<const device vec<int8_t, 4>*>(p);
}
inline vec<int8_t, 4> _gdn_load_i8x4(const constant int8_t* p) {
  return *reinterpret_cast<const constant vec<int8_t, 4>*>(p);
}
"""

_STATE_IO_DENSE_LOAD = """
        if (rdv < Dv) {
          auto rs = @IN@ + (@ROW@ * Dv + rdv) * Dk;
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            int d0 = pb * 32 + int(lane_in_row) * 4;
            st[pb] = _gdn_load_f4(rs + d0);
          }
        } else {
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            st[pb] = float4(0.0f);
          }
        }
        """

_STATE_IO_DENSE_STORE = """
        if (rdv < Dv) {
          auto ws = state_out + (size_t(n) * Dv + rdv) * Dk;
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            int d0 = pb * 32 + int(lane_in_row) * 4;
            float4 v4 = st[pb];
            if constexpr (sizeof(StT) == 4) {
              *reinterpret_cast<device float4*>(ws + d0) = v4;
            } else {
              ws[d0 + 0] = static_cast<StT>(v4.x);
              ws[d0 + 1] = static_cast<StT>(v4.y);
              ws[d0 + 2] = static_cast<StT>(v4.z);
              ws[d0 + 3] = static_cast<StT>(v4.w);
            }
          }
        }
        """

_STATE_IO_BLK32_LOAD = """
        if (rdv < Dv) {
          auto rc = @CODES@ + (@ROW@ * Dv + rdv) * Dk;
          auto rs = @SCALES@ + (@ROW@ * Dv + rdv) * kQuads;@EF_PTR@
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            bfloat sc_bf = rs[pb];
            ushort sc_bits = as_type<ushort>(sc_bf);
            bool sc_finite = (sc_bits & 0x7f80u) < 0x7f80u;
            int d0 = pb * 32 + int(lane_in_row) * 4;
            if (sc_finite) {
              float sc = float(sc_bf);@ST_FROM_CODES@
            } else {
              st[pb] = float4(as_type<float>(0x7fc00000u));
            }
          }
        } else {
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            st[pb] = float4(0.0f);
          }
        }
        """

_STATE_IO_BLK32_STORE = """
        if (rdv < Dv) {
          auto wc = state_codes_out + (size_t(n) * Dv + rdv) * Dk;
          auto ws = state_scales_out + (size_t(n) * Dv + rdv) * kQuads;@EF_PTR@
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            float4 v4 = st[pb];
            uint m0 = as_type<uint>(v4.x) & 0x7fffffffu;
            uint m1 = as_type<uint>(v4.y) & 0x7fffffffu;
            uint m2 = as_type<uint>(v4.z) & 0x7fffffffu;
            uint m3 = as_type<uint>(v4.w) & 0x7fffffffu;
            uint mag = max(max(m0, m1), max(m2, m3));
            mag = max(mag, simd_shuffle_xor(mag, 1));
            mag = max(mag, simd_shuffle_xor(mag, 2));
            mag = max(mag, simd_shuffle_xor(mag, 4));
            bfloat sc_bf = (mag < 0x7f800000u)
                ? bfloat(as_type<float>(mag) * (1.0f / 127.0f))
                : as_type<bfloat>(ushort(0x7fc0));
            if (lane_in_row == 0) {
              ws[pb] = sc_bf;
            }
            float sc_f = float(sc_bf);
            bool ok = (mag < 0x7f800000u) && (sc_f > 0.0f);
            int d0 = pb * 32 + int(lane_in_row) * 4;
            if (ok) {@CODES_FROM_ST@
            } else {
              wc[d0 + 0] = static_cast<int8_t>(0);
              wc[d0 + 1] = static_cast<int8_t>(0);
              wc[d0 + 2] = static_cast<int8_t>(0);
              wc[d0 + 3] = static_cast<int8_t>(0);@EF_ZERO@
            }
          }
        }
        """

_I8_ST_FROM_CODES = """
              st[pb] = float4(
                  static_cast<float>(rc[d0 + 0]) * sc,
                  static_cast<float>(rc[d0 + 1]) * sc,
                  static_cast<float>(rc[d0 + 2]) * sc,
                  static_cast<float>(rc[d0 + 3]) * sc);"""

_EF4_ST_FROM_CODES = """
              ushort ef_u = re[pb * 8 + int(lane_in_row)];
              int e0 = int(ef_u & 0xFu);
              int e1 = int((ef_u >> 4) & 0xFu);
              int e2 = int((ef_u >> 8) & 0xFu);
              int e3 = int((ef_u >> 12) & 0xFu);
              float4 r4 = float4(
                  e0 ? float(e0 - 8) : 0.0f,
                  e1 ? float(e1 - 8) : 0.0f,
                  e2 ? float(e2 - 8) : 0.0f,
                  e3 ? float(e3 - 8) : 0.0f);
              float4 c4 = float4(
                  static_cast<float>(rc[d0 + 0]),
                  static_cast<float>(rc[d0 + 1]),
                  static_cast<float>(rc[d0 + 2]),
                  static_cast<float>(rc[d0 + 3]));
              st[pb] = (c4 + r4 * kEfStep) * sc;"""

_I8_CODES_FROM_ST = """
              wc[d0 + 0] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.x, sc_f)), -127.0f, 127.0f));
              wc[d0 + 1] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.y, sc_f)), -127.0f, 127.0f));
              wc[d0 + 2] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.z, sc_f)), -127.0f, 127.0f));
              wc[d0 + 3] = static_cast<int8_t>(clamp(precise::rint(precise::divide(v4.w, sc_f)), -127.0f, 127.0f));"""

_EF4_CODES_FROM_ST = f"""
              float s0 = precise::divide(v4.x, sc_f);
              float s1 = precise::divide(v4.y, sc_f);
              float s2 = precise::divide(v4.z, sc_f);
              float s3 = precise::divide(v4.w, sc_f);
              float q0 = clamp(precise::rint(s0), -127.0f, 127.0f);
              float q1 = clamp(precise::rint(s1), -127.0f, 127.0f);
              float q2 = clamp(precise::rint(s2), -127.0f, 127.0f);
              float q3 = clamp(precise::rint(s3), -127.0f, 127.0f);
              wc[d0 + 0] = static_cast<int8_t>(q0);
              wc[d0 + 1] = static_cast<int8_t>(q1);
              wc[d0 + 2] = static_cast<int8_t>(q2);
              wc[d0 + 3] = static_cast<int8_t>(q3);
              int n0 = int(clamp(precise::rint((s0 - q0) * {_EF4_DENOM:.1f}f), -7.0f, 7.0f)) + 8;
              int n1 = int(clamp(precise::rint((s1 - q1) * {_EF4_DENOM:.1f}f), -7.0f, 7.0f)) + 8;
              int n2 = int(clamp(precise::rint((s2 - q2) * {_EF4_DENOM:.1f}f), -7.0f, 7.0f)) + 8;
              int n3 = int(clamp(precise::rint((s3 - q3) * {_EF4_DENOM:.1f}f), -7.0f, 7.0f)) + 8;
              we[pb * 8 + int(lane_in_row)] = ushort(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));"""


def _gdn_state_io(state: str, *, suffix: str, row: str) -> tuple[str, str, list[str], list[str]]:
    """Metal `(load, store, input_names, output_names)` for one state layout (`dense` / `i8` / `i8_ef4`).

    `suffix` names the state inputs (`_in` in-place, `_pool` slot-indexed); `row` is the flat `batch * Hv + head`
    index the state is read from. The store always writes row `n` of the outputs.
    """
    if state == "dense":
        load = _STATE_IO_DENSE_LOAD.replace("@IN@", f"state{suffix}").replace("@ROW@", row)
        return load, _STATE_IO_DENSE_STORE, [f"state{suffix}"], ["state_out"]
    ef4 = state == "i8_ef4"
    if not ef4 and state != "i8":
        raise ValueError(f"Unknown GDN kernel state layout {state!r}")
    ef_in = f"state_ef{suffix}"
    load = (
        _STATE_IO_BLK32_LOAD.replace("@CODES@", f"state_codes{suffix}")
        .replace("@SCALES@", f"state_scales{suffix}")
        .replace("@ROW@", row)
        .replace(
            "@EF_PTR@",
            f"\n          auto re = {ef_in} + ({row} * Dv + rdv) * (kQuads * 8);"
            f"\n          constexpr float kEfStep = {_EF4_STEP:.9g}f;"
            if ef4
            else "",
        )
        .replace("@ST_FROM_CODES@", _EF4_ST_FROM_CODES if ef4 else _I8_ST_FROM_CODES)
    )
    store = (
        _STATE_IO_BLK32_STORE.replace(
            "@EF_PTR@",
            "\n          auto we = state_ef_out + (size_t(n) * Dv + rdv) * (kQuads * 8);" if ef4 else "",
        )
        .replace("@CODES_FROM_ST@", _EF4_CODES_FROM_ST if ef4 else _I8_CODES_FROM_ST)
        .replace("@EF_ZERO@", "\n              we[pb * 8 + int(lane_in_row)] = ushort(0);" if ef4 else "")
    )
    inputs = [f"state_codes{suffix}", f"state_scales{suffix}"] + ([ef_in] if ef4 else [])
    outputs = ["state_codes_out", "state_scales_out"] + (["state_ef_out"] if ef4 else [])
    return load, store, inputs, outputs


_STATE_KERNEL_SUFFIX: dict[str, str] = {"dense": "", "i8": "_i8", "i8_ef4": "_i8_ef4"}


def _make_gdn_decode_shared_kernel(*, segmented: bool = False, state: str = "dense",
                                   exact_order: bool = False):
    """Build threadgroup-staged `GdnDecodeShared` Metal kernel (`128` threads, `TG_DV=16`, `FP32` `g`)."""
    if not mx.metal.is_available():
        return None

    seg_decl = "threadgroup uint8_t sh_f[TILE_ROWS];" if segmented else ""
    flg_ptr = "auto flg_base = flags + size_t(b_idx) * size_t(T);" if segmented else ""
    seg_load = (
        "if (int(tid) < tile_rows) { sh_f[tid] = flg_base[t_base + int(tid)]; }"
        if segmented
        else ""
    )
    seg_open = (
        """
            uint8_t flg = sh_f[r];
            if (flg == 0) {
              if (lane_in_row == 0 && rdv < Dv) {
                y_row[rdv] = static_cast<InT>(0);
              }
            } else {
              if (flg == 2) {
                #pragma unroll
                for (int pb = 0; pb < kQuads; ++pb) {
                  st[pb] = float4(0.0f);
                }
              }
        """
        if segmented
        else "{"
    )

    state_load_block, state_store_block, state_inputs, state_outputs = _gdn_state_io(
        state, suffix="_in", row="size_t(n)"
    )
    input_names = ["q", "k", "v", "g", "beta", *state_inputs, "T_arr"]
    output_names = ["y", *state_outputs]
    kname = f"fast_qwen3_gdn_decode_shared{'_seg' if segmented else ''}{_STATE_KERNEL_SUFFIX[state]}"

    if segmented:
        input_names.append("flags")

    # The reference gives each of 32 lanes a contiguous group. Eight physical
    # lanes can keep four adjacent groups each and perform the first two
    # butterfly levels locally before the remaining three lane shuffles.
    coord = "int(lane_in_row) * kQuads * 4 + pb * 4" if exact_order else "pb * 32 + int(lane_in_row) * 4"
    if exact_order:
        kname += "_exact_order"
        state_load_block = state_load_block.replace("pb * 32 + int(lane_in_row) * 4", coord)
        state_store_block = state_store_block.replace("pb * 32 + int(lane_in_row) * 4", coord)

    def dot_update(kind, accumulator):
        if not exact_order:
            return (f"{accumulator} += st[pb] * {kind}_reg[pb];",
                    f"({accumulator}.x + {accumulator}.y) + ({accumulator}.z + {accumulator}.w)")
        reg = f"{kind}_reg[pb]"
        return (f"""
            float accum = st[pb].x * {reg}.x;
            accum = metal::fma(st[pb].y, {reg}.y, accum);
            accum = metal::fma(st[pb].z, {reg}.z, accum);
            {accumulator}[pb] = metal::fma(st[pb].w, {reg}.w, accum);
            """, f"({accumulator}[0] + {accumulator}[1]) + ({accumulator}[2] + {accumulator}[3])")

    k_dot, k_tree = dot_update("k", "kv_sum4")
    q_dot, q_tree = dot_update("q", "out_sum4")
    dot_type = "float" if exact_order else "float4"
    dot_init = "" if exact_order else " = float4(0.0f)"

    source = f"""
        #pragma clang fp reassociate(off)
        constexpr int kThreads = 128;
        constexpr int kLanesPerRow = 8;
        constexpr int kSgs = kThreads / 32;
        constexpr int kRowsPerSg = 32 / kLanesPerRow;
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kQuads = Dk / 32;
        static_assert(TG_DV == kSgs * kRowsPerSg, "TG_DV must equal 16");

        int T = int(T_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);

        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_in_sg = lane / kLanesPerRow;
        uint lane_in_row = lane & (kLanesPerRow - 1u);

        threadgroup InT sh_q[TILE_ROWS * Dk];
        threadgroup InT sh_k[TILE_ROWS * Dk];
        threadgroup InT sh_v[TILE_ROWS * TG_DV];
        threadgroup float sh_g[TILE_ROWS];
        threadgroup float sh_b[TILE_ROWS];
        {seg_decl}

        auto q_base = q + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
        auto k_base = k + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
        auto v_base = v + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
        auto y_base = y + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
        auto g_base = g + size_t(b_idx) * size_t(T) * Hv + hv_idx;
        static_assert(sizeof(*g_base) == sizeof(float), "g must stay FP32 float");
        auto b_base = beta + size_t(b_idx) * size_t(T) * Hv + hv_idx;
        {flg_ptr}

        int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
        int rdv = int(row_tile) * TG_DV + ldv;
        float4 st[kQuads];
        {state_load_block}

        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        int dv_tile_base = int(row_tile) * TG_DV;
        constexpr int kQkVecs = Dk / 4;
        constexpr int kVVecs = TG_DV / 4;

        for (int t_base = 0; t_base < T; t_base += TILE_ROWS) {{
          int tile_rows = min(TILE_ROWS, T - t_base);
          int total_qk4 = tile_rows * kQkVecs;
          for (int idx4 = int(tid); idx4 < total_qk4; idx4 += kThreads) {{
            int r = idx4 / kQkVecs;
            int d = (idx4 - r * kQkVecs) * 4;
            size_t src_off = size_t(t_base + r) * size_t(total_qk_stride) + size_t(d);
            int dst_off = r * Dk + d;
            sh_q[dst_off + 0] = q_base[src_off + 0];
            sh_q[dst_off + 1] = q_base[src_off + 1];
            sh_q[dst_off + 2] = q_base[src_off + 2];
            sh_q[dst_off + 3] = q_base[src_off + 3];
            sh_k[dst_off + 0] = k_base[src_off + 0];
            sh_k[dst_off + 1] = k_base[src_off + 1];
            sh_k[dst_off + 2] = k_base[src_off + 2];
            sh_k[dst_off + 3] = k_base[src_off + 3];
          }}
          int total_v4 = tile_rows * kVVecs;
          for (int idx4 = int(tid); idx4 < total_v4; idx4 += kThreads) {{
            int r = idx4 / kVVecs;
            int dv_off = (idx4 - r * kVVecs) * 4;
            int grdv = dv_tile_base + dv_off;
            int dst_off = r * TG_DV + dv_off;
            if (grdv + 3 < Dv) {{
              size_t src_off = size_t(t_base + r) * size_t(total_vy_stride) + size_t(grdv);
              sh_v[dst_off + 0] = v_base[src_off + 0];
              sh_v[dst_off + 1] = v_base[src_off + 1];
              sh_v[dst_off + 2] = v_base[src_off + 2];
              sh_v[dst_off + 3] = v_base[src_off + 3];
            }} else {{
              #pragma unroll
              for (int j = 0; j < 4; ++j) {{
                sh_v[dst_off + j] = (grdv + j < Dv)
                    ? v_base[size_t(t_base + r) * size_t(total_vy_stride) + size_t(grdv + j)]
                    : static_cast<InT>(0);
              }}
            }}
          }}
          if (int(tid) < tile_rows) {{
            sh_g[tid] = g_base[size_t(t_base + int(tid)) * size_t(Hv)];
            sh_b[tid] = static_cast<float>(b_base[size_t(t_base + int(tid)) * size_t(Hv)]);
          }}
          {seg_load}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int r = 0; r < tile_rows; ++r) {{
            auto y_row = y_base + size_t(t_base + r) * size_t(total_vy_stride);
            {seg_open}
            float gt = sh_g[r];
            float bt = sh_b[r];
            const threadgroup InT* kr_ptr = sh_k + r * Dk;
            const threadgroup InT* qr_ptr = sh_q + r * Dk;
            float v_val = static_cast<float>(sh_v[r * TG_DV + ldv]);

            float4 k_reg[kQuads];
            float4 q_reg[kQuads];
            {dot_type} kv_sum4{"[4]" if exact_order else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = {coord};
              k_reg[pb] = float4(
                  static_cast<float>(kr_ptr[d0 + 0]),
                  static_cast<float>(kr_ptr[d0 + 1]),
                  static_cast<float>(kr_ptr[d0 + 2]),
                  static_cast<float>(kr_ptr[d0 + 3]));
              q_reg[pb] = float4(
                  static_cast<float>(qr_ptr[d0 + 0]),
                  static_cast<float>(qr_ptr[d0 + 1]),
                  static_cast<float>(qr_ptr[d0 + 2]),
                  static_cast<float>(qr_ptr[d0 + 3]));
              st[pb] *= gt;
              {k_dot}
            }}
            float kv_mem = {k_tree};
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);

            float delta = (v_val - kv_mem) * bt;

            {dot_type} out_sum4{"[4]" if exact_order else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              st[pb] += k_reg[pb] * delta;
              {q_dot}
            }}
            float out_val = {q_tree};
            out_val += simd_shuffle_xor(out_val, 1);
            out_val += simd_shuffle_xor(out_val, 2);
            out_val += simd_shuffle_xor(out_val, 4);

            if (lane_in_row == 0 && rdv < Dv) {{
              y_row[rdv] = static_cast<InT>(out_val);
            }}
            }}
          }}
          if (t_base + TILE_ROWS < T) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
        }}

        {state_store_block}
    """
    return mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        header=_GDN_STATE_LOAD_HEADER if state == "dense" else "",
        source=source,
    )


_GDN_DECODE_SHARED: dict[tuple[bool, str], Any] = {
    (seg, st): _make_gdn_decode_shared_kernel(segmented=seg, state=st)
    for seg in (False, True)
    for st in ("dense", "i8", "i8_ef4")
}


@lru_cache(maxsize=2)
def _gdn_exact_decode_kernel(segmented):
    return _make_gdn_decode_shared_kernel(segmented=segmented, exact_order=True)


@mx.compile
def _gdn_step_ops(
    q_t: mx.array,
    k_t: mx.array,
    v_t: mx.array,
    g_t: mx.array,
    beta_t: mx.array,
    state: mx.array,
    mask_t: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    old_state = state
    qf = q_t.astype(mx.float32)
    kf = k_t.astype(mx.float32)
    vf = v_t.astype(mx.float32)
    gf = g_t.astype(mx.float32)
    bf = beta_t.astype(mx.float32)

    state = state * gf[..., None, None]
    kv_mem = (state * kf[..., None, :]).sum(axis=-1)
    delta = (vf - kv_mem) * bf[..., None]
    state = state + kf[..., None, :] * delta[..., None]
    y_t = (state * qf[..., None, :]).sum(axis=-1)

    if mask_t is not None:
        m_bool = mask_t.astype(mx.bool_)
        state = mx.where(mx.expand_dims(m_bool, axis=(1, 2, 3)), state, old_state)
        y_t = mx.where(m_bool[:, None, None], y_t, mx.zeros_like(y_t))
    return y_t.astype(q_t.dtype), state


def _state_for_mode(
    b: int,
    hv: int,
    dv: int,
    dk: int,
    state: mx.array | tuple[mx.array, ...] | None,
    mode: str,
) -> mx.array | tuple[mx.array, ...]:
    if mode in GDN_BLK32_STATE_MODES and dk >= 32 and (dk % 32 == 0):
        return _blk32_state(state, (b, hv, dv, dk), ef4=mode == "int8_ef4")
    target_dt = mx.bfloat16 if mode == "bf16" else mx.float32
    if state is None:
        return mx.zeros((b, hv, dv, dk), dtype=target_dt)
    if isinstance(state, tuple):
        return dequantize_gdn_state(state, dtype=target_dt)
    return state if state.dtype == target_dt else state.astype(target_dt)


def gated_delta_update_fallback(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None = None,
    mask: mx.array | None = None,
    *,
    state_mode: str = "fp32",
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Pure-MLX FP32-recurrence fallback for GatedDeltaNet when Metal is unavailable or `Dk % 32 != 0`."""
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype

    if t_len == 0 or b_sz == 0:
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), _state_for_mode(
            b_sz, hv, dv, dk, state, mode
        )

    if state is None:
        st_f32 = mx.zeros((b_sz, hv, dv, dk), dtype=mx.float32)
    elif isinstance(state, tuple):
        st_f32 = dequantize_gdn_state(state, dtype=mx.float32)
    else:
        st_f32 = state.astype(mx.float32)

    if hv != hk:
        rep = hv // hk
        q_run = mx.repeat(q, rep, axis=-2)
        k_run = mx.repeat(k, rep, axis=-2)
    else:
        q_run, k_run = q, k

    ys: list[mx.array] = []
    for t in range(t_len):
        mask_t = None if mask is None else mask[:, t]
        y_t, st_f32 = _gdn_step_ops(
            q_run[:, t],
            k_run[:, t],
            v[:, t],
            g[:, t],
            beta[:, t],
            st_f32,
            mask_t,
        )
        ys.append(y_t)
    y_out = mx.stack(ys, axis=1)

    if mode in GDN_BLK32_STATE_MODES and dk >= 32 and (dk % 32 == 0):
        return y_out, _blk32_state(st_f32, (b_sz, hv, dv, dk), ef4=mode == "int8_ef4")
    if mode == "bf16":
        return y_out, st_f32.astype(mx.bfloat16)
    return y_out, st_f32


_T_LEN_ARR_CACHE: dict[int, mx.array] = {}
_DENSE_GDN_TEMPLATE_CACHE: dict[tuple[Any, ...], list[tuple[str, Any]]] = {}


def _get_t_len_arr(t_len: int) -> mx.array:
    key = int(t_len)
    arr = _T_LEN_ARR_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.int32)
        if len(_T_LEN_ARR_CACHE) < 128:
            _T_LEN_ARR_CACHE[key] = arr
    return arr


def _effective_gdn_tile_rows(dk: int, dtype: Any, requested: int = 16) -> int:
    """Cap `TILE_ROWS` so threadgroup staging buffers stay safely within Metal's 32 KB limit."""
    req = max(1, int(requested))
    if req <= 1:
        return 1
    elem_bytes = 4 if dtype == mx.float32 else 2
    per_row_bytes = (2 * int(dk) + 16) * elem_bytes + 9
    max_rows = max(1, (28672 // max(1, per_row_bytes) // 4) * 4)
    return min(req, max_rows)


def _select_tile_rows(t_len: int, dk: int, in_dtype: mx.Dtype) -> int:
    if t_len <= 1:
        return 1
    return _effective_gdn_tile_rows(dk, in_dtype, min(16, int(t_len)))


_GDN_SLOT_KERNELS: dict[tuple[str, bool, bool, bool], Any] = {}
_FUSED_PRE_KERN: Any | None = None
_FUSED_PRE_VARLEN_KERN: Any | None = None


def _gdn_state_raw_copy(state: str) -> str:
    """Metal raw-byte copy from `*_pool[n_in]` to `*_out[n]` for zero-length frozen rows."""
    if state == "dense":
        return """
        if (rdv < Dv) {
          auto rs = state_pool + (n_in * Dv + rdv) * Dk;
          auto ws = state_out + (size_t(n) * Dv + rdv) * Dk;
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {
            int d0 = pb * 32 + int(lane_in_row) * 4;
            ws[d0 + 0] = rs[d0 + 0];
            ws[d0 + 1] = rs[d0 + 1];
            ws[d0 + 2] = rs[d0 + 2];
            ws[d0 + 3] = rs[d0 + 3];
          }
        }
        """
    ef4 = state == "i8_ef4"
    ef_ptrs = (
        "\n          auto re = state_ef_pool + (n_in * Dv + rdv) * (kQuads * 8);"
        "\n          auto we = state_ef_out + (size_t(n) * Dv + rdv) * (kQuads * 8);"
        if ef4
        else ""
    )
    ef_copy = "\n            we[pb * 8 + int(lane_in_row)] = re[pb * 8 + int(lane_in_row)];" if ef4 else ""
    return f"""
        if (rdv < Dv) {{
          auto rc = state_codes_pool + (n_in * Dv + rdv) * Dk;
          auto wc = state_codes_out + (size_t(n) * Dv + rdv) * Dk;
          auto rs = state_scales_pool + (n_in * Dv + rdv) * kQuads;
          auto ws = state_scales_out + (size_t(n) * Dv + rdv) * kQuads;{ef_ptrs}
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {{
            if (lane_in_row == 0) {{
              ws[pb] = rs[pb];
            }}
            int d0 = pb * 32 + int(lane_in_row) * 4;
            wc[d0 + 0] = rc[d0 + 0];
            wc[d0 + 1] = rc[d0 + 1];
            wc[d0 + 2] = rc[d0 + 2];
            wc[d0 + 3] = rc[d0 + 3];{ef_copy}
          }}
        }}
        """


def _get_gdn_slot_kernel(
    *,
    state: str,
    masked: bool = False,
    exact_order: bool = False,
    varlen: bool = False,
) -> Any:
    """Lazily compile slot-indexed `GdnDecodeShared` Metal kernel (`state` = `dense` / `i8` / `i8_ef4`)."""
    eff_exact = bool(exact_order and state == "dense")
    eff_masked = bool(masked and not varlen)
    cache_key = (state, eff_masked, eff_exact, bool(varlen))
    cached = _GDN_SLOT_KERNELS.get(cache_key)
    if cached is not None:
        return cached
    load, state_store_block, state_inputs, state_outputs = _gdn_state_io(state, suffix="_pool", row="n_in")
    coord = "int(lane_in_row) * kQuads * 4 + pb * 4" if eff_exact else "pb * 32 + int(lane_in_row) * 4"
    if eff_exact:
        load = load.replace("pb * 32 + int(lane_in_row) * 4", coord)
        state_store_block = state_store_block.replace("pb * 32 + int(lane_in_row) * 4", coord)
    state_load_block = (
        "\n        uint slot_b = uint(slot_ids[b_idx]);\n        size_t n_in = size_t(slot_b) * Hv + hv_idx;" + load
    )
    input_names = ["q", "k", "v", "g", "beta", *state_inputs, "slot_ids", "cu_seqlens" if varlen else "T_arr"]
    if eff_masked:
        input_names.append("valid_lens")
    output_names = ["y", *state_outputs]
    kname = (
        f"fast_qwen3_gdn_slot_{state}"
        f"{'_varlen' if varlen else ''}"
        f"{'_masked' if eff_masked else ''}"
        f"{'_exact_order' if eff_exact else ''}"
    )

    def dot_update(kind: str, accumulator: str) -> tuple[str, str]:
        if not eff_exact:
            return (
                f"{accumulator} += st[pb] * {kind}_reg[pb];",
                f"({accumulator}.x + {accumulator}.y) + ({accumulator}.z + {accumulator}.w)",
            )
        reg = f"{kind}_reg[pb]"
        return (
            f"""
            float accum = st[pb].x * {reg}.x;
            accum = metal::fma(st[pb].y, {reg}.y, accum);
            accum = metal::fma(st[pb].z, {reg}.z, accum);
            {accumulator}[pb] = metal::fma(st[pb].w, {reg}.w, accum);
            """,
            f"({accumulator}[0] + {accumulator}[1]) + ({accumulator}[2] + {accumulator}[3])",
        )

    k_dot, k_tree = dot_update("k", "kv_sum4")
    q_dot, q_tree = dot_update("q", "out_sum4")
    dot_type = "float" if eff_exact else "float4"
    dot_init = "" if eff_exact else " = float4(0.0f)"

    t_decl = (
        "int start_i = int(cu_seqlens[b_idx]);\n        int T = max(0, int(cu_seqlens[b_idx + 1]) - start_i);"
        if varlen
        else "int T = int(T_arr[0]);"
    )
    base_tok = "size_t(start_i)" if varlen else "size_t(b_idx) * size_t(T)"
    vlen_decl = "int v_len = clamp(int(valid_lens[b_idx]), 0, T);" if eff_masked else "int v_len = T;"
    if varlen:
        zero_early = f"""
        if (T <= 0) {{
          uint slot_b = uint(slot_ids[b_idx]);
          size_t n_in = size_t(slot_b) * Hv + hv_idx;
          {_gdn_state_raw_copy(state)}
          return;
        }}
        """
    elif eff_masked:
        zero_early = f"""
        if (v_len <= 0) {{
          uint slot_b = uint(slot_ids[b_idx]);
          size_t n_in = size_t(slot_b) * Hv + hv_idx;
          for (int t = 0; t < T; ++t) {{
            if (lane_in_row == 0 && rdv < Dv) {{
              y_base[t * total_vy_stride + rdv] = static_cast<InT>(0);
            }}
          }}
          {_gdn_state_raw_copy(state)}
          return;
        }}
        """
    else:
        zero_early = ""
    tile_skip = (
        """
          if (t_base >= v_len) {
            for (int r = 0; r < tile_rows; ++r) {
              if (lane_in_row == 0 && rdv < Dv) {
                y_base[(t_base + r) * total_vy_stride + rdv] = static_cast<InT>(0);
              }
            }
            continue;
          }
        """
        if eff_masked
        else ""
    )
    row_skip = (
        """
            if (t_base + r >= v_len) {
              if (lane_in_row == 0 && rdv < Dv) {
                y_row[rdv] = static_cast<InT>(0);
              }
              continue;
            }
        """
        if eff_masked
        else ""
    )

    source = f"""
        #pragma clang fp reassociate(off)
        constexpr int kThreads = 128;
        constexpr int kLanesPerRow = 8;
        constexpr int kSgs = kThreads / 32;
        constexpr int kRowsPerSg = 32 / kLanesPerRow;
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kQuads = Dk / 32;
        static_assert(TG_DV == kSgs * kRowsPerSg, "TG_DV must equal 16");

        uint tid = thread_position_in_threadgroup.x;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);
        {t_decl}
        {vlen_decl}

        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_in_sg = lane / kLanesPerRow;
        uint lane_in_row = lane & (kLanesPerRow - 1u);

        threadgroup InT sh_q[TILE_ROWS * Dk];
        threadgroup InT sh_k[TILE_ROWS * Dk];
        threadgroup InT sh_v[TILE_ROWS * TG_DV];
        threadgroup float sh_g[TILE_ROWS];
        threadgroup float sh_b[TILE_ROWS];

        auto q_base = q + ({base_tok} * Hk + hk_idx) * Dk;
        auto k_base = k + ({base_tok} * Hk + hk_idx) * Dk;
        auto v_base = v + ({base_tok} * Hv + hv_idx) * Dv;
        auto y_base = y + ({base_tok} * Hv + hv_idx) * Dv;
        auto g_base = g + {base_tok} * Hv + hv_idx;
        auto b_base = beta + {base_tok} * Hv + hv_idx;

        int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
        int rdv = int(row_tile) * TG_DV + ldv;
        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        int dv_tile_base = int(row_tile) * TG_DV;
        constexpr int kQkVecs = Dk / 4;
        constexpr int kVVecs = TG_DV / 4;
        {zero_early}

        float4 st[kQuads];
        {state_load_block}

        for (int t_base = 0; t_base < T; t_base += TILE_ROWS) {{
          int tile_rows = min(TILE_ROWS, T - t_base);
          {tile_skip}
          int total_qk4 = tile_rows * kQkVecs;
          for (int idx4 = int(tid); idx4 < total_qk4; idx4 += kThreads) {{
            int r = idx4 / kQkVecs;
            int d = (idx4 - r * kQkVecs) * 4;
            size_t src_off = size_t(t_base + r) * size_t(total_qk_stride) + size_t(d);
            int dst_off = r * Dk + d;
            sh_q[dst_off + 0] = q_base[src_off + 0];
            sh_q[dst_off + 1] = q_base[src_off + 1];
            sh_q[dst_off + 2] = q_base[src_off + 2];
            sh_q[dst_off + 3] = q_base[src_off + 3];
            sh_k[dst_off + 0] = k_base[src_off + 0];
            sh_k[dst_off + 1] = k_base[src_off + 1];
            sh_k[dst_off + 2] = k_base[src_off + 2];
            sh_k[dst_off + 3] = k_base[src_off + 3];
          }}
          int total_v4 = tile_rows * kVVecs;
          for (int idx4 = int(tid); idx4 < total_v4; idx4 += kThreads) {{
            int r = idx4 / kVVecs;
            int dv_off = (idx4 - r * kVVecs) * 4;
            int grdv = dv_tile_base + dv_off;
            int dst_off = r * TG_DV + dv_off;
            if (grdv + 3 < Dv) {{
              size_t src_off = size_t(t_base + r) * size_t(total_vy_stride) + size_t(grdv);
              sh_v[dst_off + 0] = v_base[src_off + 0];
              sh_v[dst_off + 1] = v_base[src_off + 1];
              sh_v[dst_off + 2] = v_base[src_off + 2];
              sh_v[dst_off + 3] = v_base[src_off + 3];
            }} else {{
              #pragma unroll
              for (int j = 0; j < 4; ++j) {{
                sh_v[dst_off + j] = (grdv + j < Dv)
                    ? v_base[size_t(t_base + r) * size_t(total_vy_stride) + size_t(grdv + j)]
                    : static_cast<InT>(0);
              }}
            }}
          }}
          if (int(tid) < tile_rows) {{
            sh_g[tid] = g_base[size_t(t_base + int(tid)) * size_t(Hv)];
            sh_b[tid] = static_cast<float>(b_base[size_t(t_base + int(tid)) * size_t(Hv)]);
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int r = 0; r < tile_rows; ++r) {{
            auto y_row = y_base + size_t(t_base + r) * size_t(total_vy_stride);
            {row_skip}
            float gt = sh_g[r];
            float bt = sh_b[r];
            const threadgroup InT* kr_ptr = sh_k + r * Dk;
            const threadgroup InT* qr_ptr = sh_q + r * Dk;
            float v_val = static_cast<float>(sh_v[r * TG_DV + ldv]);

            float4 k_reg[kQuads];
            float4 q_reg[kQuads];
            {dot_type} kv_sum4{"[4]" if eff_exact else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = {coord};
              k_reg[pb] = float4(
                  static_cast<float>(kr_ptr[d0 + 0]),
                  static_cast<float>(kr_ptr[d0 + 1]),
                  static_cast<float>(kr_ptr[d0 + 2]),
                  static_cast<float>(kr_ptr[d0 + 3]));
              q_reg[pb] = float4(
                  static_cast<float>(qr_ptr[d0 + 0]),
                  static_cast<float>(qr_ptr[d0 + 1]),
                  static_cast<float>(qr_ptr[d0 + 2]),
                  static_cast<float>(qr_ptr[d0 + 3]));
              st[pb] *= gt;
              {k_dot}
            }}
            float kv_mem = {k_tree};
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);

            float delta = (v_val - kv_mem) * bt;

            {dot_type} out_sum4{"[4]" if eff_exact else ""}{dot_init};
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              st[pb] += k_reg[pb] * delta;
              {q_dot}
            }}
            float out_val = {q_tree};
            out_val += simd_shuffle_xor(out_val, 1);
            out_val += simd_shuffle_xor(out_val, 2);
            out_val += simd_shuffle_xor(out_val, 4);

            if (lane_in_row == 0 && rdv < Dv) {{
              y_row[rdv] = static_cast<InT>(out_val);
            }}
          }}
          if (t_base + TILE_ROWS < T) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
        }}

        {state_store_block}
    """
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        header=_GDN_STATE_LOAD_HEADER if state == "dense" else "",
        source=source,
    )
    _GDN_SLOT_KERNELS[cache_key] = kern
    return kern


def _get_fused_gdn_pre_kernel() -> Any:
    """Lazily compile fused Conv1d(k=4)+SiLU+L2-QKNorm+GDN-Gates Metal kernel with valid-length state guard."""
    global _FUSED_PRE_KERN
    if _FUSED_PRE_KERN is not None:
        return _FUSED_PRE_KERN
    source = """
        #pragma clang fp reassociate(off)
        constexpr int kD = HEAD_DIM;
        constexpr int kElems = kD / 32;
        constexpr int kConvK = 4;
        constexpr int kDepth = 3;

        uint lane = thread_index_in_simdgroup;
        uint bt = threadgroup_position_in_grid.y;
        uint head_global = threadgroup_position_in_grid.z;

        uint t_len = params[0];
        uint Hk = params[1];
        uint Hv = params[2];
        uint conv_dim = params[3];
        float inv_scale = fparams[0];
        float rms_eps = fparams[1];

        uint b_idx = bt / t_len;
        uint t_idx = bt % t_len;
        uint slot_b = uint(slot_ids[b_idx]);
        int v_len = clamp(valid_lens[b_idx], 0, int(t_len));
        bool t_valid = int(t_idx) < v_len;

        bool is_q = head_global < Hk;
        bool is_k = (head_global >= Hk) && (head_global < 2 * Hk);
        uint c_base = head_global * kD + lane * kElems;

        float vals[kElems];
        if (t_valid) {
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            uint c = c_base + e;
            float acc = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < kConvK; ++tap) {
              int pos_in_cat = int(t_idx) + tap;
              float x_val;
              if (pos_in_cat < kDepth) {
                x_val = float(conv_pool[(size_t(slot_b) * kDepth + pos_in_cat) * conv_dim + c]);
              } else {
                x_val = float(qkv[(size_t(b_idx) * t_len + uint(pos_in_cat - kDepth)) * conv_dim + c]);
              }
              float w_val = float(conv_w[c * kConvK + tap]);
              acc += x_val * w_val;
            }
            float acc_bf = float(T(acc));
            float sig;
            if (BF16_EXACT) {
              T den = T(1.0f + float(T(metal::precise::exp(metal::abs(acc_bf)))));
              T inv = T(1.0f / float(den));
              sig = acc_bf < 0.0f ? float(inv) : float(T(1.0f - float(inv)));
            } else {
              sig = 1.0f / (1.0f + metal::exp(-acc_bf));
            }
            vals[e] = float(T(acc_bf * sig));
          }
        } else {
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            vals[e] = 0.0f;
          }
        }

        // Write updated conv_state_out using exact per-slot valid_len (done slots retain conv_pool[slot_b]).
        if (t_idx == t_len - 1) {
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            uint c = c_base + e;
            #pragma unroll
            for (int j = 0; j < kDepth; ++j) {
              int src_p = v_len + j;
              T cs_val = (src_p < kDepth)
                  ? conv_pool[(size_t(slot_b) * kDepth + src_p) * conv_dim + c]
                  : qkv[(size_t(b_idx) * t_len + uint(src_p - kDepth)) * conv_dim + c];
              conv_state_out[(size_t(b_idx) * kDepth + j) * conv_dim + c] = cs_val;
            }
          }
        }

        if (is_q || is_k) {
          if (BF16_EXACT) {
            // MLX's contiguous BF16 row sum rounds each lane's local
            // accumulation before the SIMD-wide reduction.
            T local = T(0);
            for (int e = 0; e < kElems; ++e)
              local = T(float(local) + float(T(vals[e] * vals[e])));
            T sq = T(simd_sum(float(local)));
            T denom = T(float(sq) + float(T(1.0e-6f)));
            T inv = T(metal::precise::rsqrt(float(denom)));
            size_t off = ((size_t(b_idx) * t_len + t_idx) * Hk
                          + (is_q ? head_global : head_global - Hk)) * kD + lane * kElems;
            for (int e = 0; e < kElems; ++e) {
              T norm = t_valid ? T(vals[e] * float(inv)) : T(0);
              if (is_q) q_out[off + e] = T(float(norm) * float(T(inv_scale)));
              else k_out[off + e] = norm;
            }
          } else {
          float sq = 0.0f;
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            sq += vals[e] * vals[e];
          }
          sq += simd_shuffle_xor(sq, 1);
          sq += simd_shuffle_xor(sq, 2);
          sq += simd_shuffle_xor(sq, 4);
          sq += simd_shuffle_xor(sq, 8);
          sq += simd_shuffle_xor(sq, 16);
          bool sq_finite = (as_type<uint>(sq) & 0x7f800000u) < 0x7f800000u;
          float sc = (t_valid && sq_finite)
              ? (metal::rsqrt(sq * (1.0f / float(kD)) + rms_eps) * (is_q ? (inv_scale * inv_scale) : inv_scale))
              : 0.0f;
          if (is_q) {
            uint h_idx = head_global;
            size_t out_off = ((size_t(b_idx) * t_len + t_idx) * Hk + h_idx) * kD + lane * kElems;
            #pragma unroll
            for (int e = 0; e < kElems; ++e) {
              q_out[out_off + e] = T(vals[e] * sc);
            }
          } else {
            uint h_idx = head_global - Hk;
            size_t out_off = ((size_t(b_idx) * t_len + t_idx) * Hk + h_idx) * kD + lane * kElems;
            #pragma unroll
            for (int e = 0; e < kElems; ++e) {
              k_out[out_off + e] = T(vals[e] * sc);
            }
          }
          }
        } else {
          uint h_idx = head_global - 2 * Hk;
          size_t out_off = ((size_t(b_idx) * t_len + t_idx) * Hv + h_idx) * kD + lane * kElems;
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            v_out[out_off + e] = T(vals[e]);
          }
          if (lane == 0) {
            size_t g_off = (size_t(b_idx) * t_len + t_idx) * Hv + h_idx;
            if (t_valid) {
              if (BF16_EXACT) {
                float a_v = float(T(float(a_gate[g_off]) + float(T(dt_bias[h_idx]))));
                T e = T(metal::precise::exp(-metal::abs(a_v)));
                float ef = float(e);
                float u = 1.0f + ef;
                float l1p = (u == 1.0f)
                    ? ef
                    : (metal::precise::log(u) * metal::precise::divide(ef, u - 1.0f));
                T sp = T(metal::max(a_v, 0.0f) + float(T(l1p)));
                g_out[g_off] = metal::precise::exp(
                    -metal::precise::exp(float(A_log[h_idx])) * float(sp));
                float b_v = float(b_gate[g_off]);
                T den = T(1.0f + float(T(metal::precise::exp(metal::abs(b_v)))));
                T inv = T(1.0f / float(den));
                beta_out[g_off] = b_v < 0.0f ? inv : T(1.0f - float(inv));
              } else {
                float a_v = float(a_gate[g_off]) + float(dt_bias[h_idx]);
                float sp = (a_v > 20.0f) ? a_v : metal::log(1.0f + metal::exp(a_v));
                g_out[g_off] = metal::exp(-metal::exp(float(A_log[h_idx])) * sp);
                float b_v = float(b_gate[g_off]);
                beta_out[g_off] = T(1.0f / (1.0f + metal::exp(-b_v)));
              }
            } else {
              g_out[g_off] = 1.0f;
              beta_out[g_off] = T(0.0f);
            }
          }
        }
    """
    _FUSED_PRE_KERN = mx.fast.metal_kernel(
        name="fast_qwen3_fused_conv_qknorm_gates",
        input_names=[
            "qkv",
            "conv_pool",
            "slot_ids",
            "conv_w",
            "a_gate",
            "b_gate",
            "A_log",
            "dt_bias",
            "valid_lens",
            "params",
            "fparams",
        ],
        output_names=["q_out", "k_out", "v_out", "g_out", "beta_out", "conv_state_out"],
        source=source,
    )
    return _FUSED_PRE_KERN


_PRE_VLENS_CACHE: dict[tuple[int, int], mx.array] = {}
_PRE_PARAMS_CACHE: dict[tuple[int, int, int, int], mx.array] = {}
_PRE_FPARAMS_CACHE: dict[tuple[float, float], mx.array] = {}


def _get_pre_vlens(b_act: int, t_len: int) -> mx.array:
    key = (int(b_act), int(t_len))
    arr = _PRE_VLENS_CACHE.get(key)
    if arr is None:
        arr = mx.full((key[0],), key[1], dtype=mx.int32)
        if len(_PRE_VLENS_CACHE) < 128:
            _PRE_VLENS_CACHE[key] = arr
    return arr


def _get_pre_params(t_len: int, hk: int, hv: int, conv_dim: int) -> mx.array:
    key = (int(t_len), int(hk), int(hv), int(conv_dim))
    arr = _PRE_PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(key, dtype=mx.uint32)
        if len(_PRE_PARAMS_CACHE) < 128:
            _PRE_PARAMS_CACHE[key] = arr
    return arr


def _get_pre_fparams(inv_scale: float, rms_eps: float) -> mx.array:
    key = (float(inv_scale), float(rms_eps))
    arr = _PRE_FPARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(key, dtype=mx.float32)  # guard: allow-fp32
        if len(_PRE_FPARAMS_CACHE) < 64:
            _PRE_FPARAMS_CACHE[key] = arr
    return arr


def fused_gdn_pre_recurrence(
    qkv: mx.array,
    conv_pool: mx.array,
    slot_ids: mx.array,
    conv_w_2d: mx.array,
    a_gate: mx.array,
    b_gate: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    hk: int,
    hv: int,
    head_dim: int,
    inv_scale: float,
    rms_eps: float,
    valid_lengths: mx.array | None = None,
    use_kernel: bool = True,
    bf16_exact: bool = False,
    conv_w_contiguous: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused Conv1d(k=4)+SiLU+L2-QK-Norm+GDN-Gates reading `conv_pool[slot_ids]` with pure-MLX fallback."""
    b_act, t_len, conv_dim = (int(d) for d in qkv.shape)
    dt = qkv.dtype
    conv_k = int(conv_w_2d.shape[1]) if conv_w_2d.ndim == 2 else 0
    if valid_lengths is None:
        v_lens = _get_pre_vlens(b_act, t_len)
    else:
        v_lens = valid_lengths if valid_lengths.dtype == mx.int32 else valid_lengths.astype(mx.int32)

    metal_ok = (
        use_kernel
        and b_act > 0
        and t_len > 0
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and conv_k == 4
        and int(conv_pool.shape[1]) == 3
        and int(head_dim) >= 32
        and (int(head_dim) % 32) == 0
        and dt in (mx.bfloat16, mx.float16)
        and (not bf16_exact or (head_dim == 128 and dt == a_gate.dtype == b_gate.dtype == mx.bfloat16))
    )
    if metal_ok:
        slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
        if conv_w_contiguous and conv_w_2d.dtype == dt:
            cw = conv_w_2d
        else:
            cw = mx.contiguous(conv_w_2d if conv_w_2d.dtype == dt else conv_w_2d.astype(dt))
        a_in = a_gate if a_gate.dtype == dt else a_gate.astype(dt)
        b_in = b_gate if b_gate.dtype == dt else b_gate.astype(dt)
        alog = A_log if A_log.dtype == mx.float32 else A_log.astype(mx.float32)  # guard: allow-fp32
        dtb = dt_bias if dt_bias.dtype == mx.float32 else dt_bias.astype(mx.float32)  # guard: allow-fp32
        params = _get_pre_params(t_len, hk, hv, conv_dim)
        fparams = _get_pre_fparams(inv_scale, rms_eps)
        kern = _get_fused_gdn_pre_kernel()
        outputs = kern(  # guard: allow-fp32
            inputs=[qkv, conv_pool, slot_idx, cw, a_in, b_in, alog, dtb, v_lens, params, fparams],
            template=[("T", dt), ("HEAD_DIM", int(head_dim)), ("BF16_EXACT", bf16_exact)],
            grid=(32, b_act * t_len, 2 * int(hk) + int(hv)),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (b_act, t_len, int(hk), int(head_dim)),
                (b_act, t_len, int(hk), int(head_dim)),
                (b_act, t_len, int(hv), int(head_dim)),
                (b_act, t_len, int(hv)),
                (b_act, t_len, int(hv)),
                (b_act, 3, conv_dim),
            ],
            output_dtypes=[dt, dt, dt, mx.float32, dt, dt],
        )
        return outputs

    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    cs_in = mx.take(conv_pool, slot_idx, axis=0).astype(dt)
    depth = int(cs_in.shape[1])
    t_pos = mx.arange(t_len, dtype=mx.int32)[None, :, None]
    v_mask_3d = t_pos < v_lens[:, None, None]
    qkv_masked = mx.where(v_mask_3d, qkv, mx.zeros_like(qkv))
    cin = mx.concatenate([cs_in, qkv_masked], axis=1)
    tap_offsets = mx.arange(depth, dtype=mx.int32)[None, :, None]
    v_clamped = mx.clip(v_lens, 0, t_len)[:, None, None]
    gather_idx = v_clamped + tap_offsets
    cs_out = mx.contiguous(mx.take_along_axis(cin, gather_idx, axis=1))

    # Depthwise conv1d via explicit tap sum over conv_w_2d (works on any conv_k without nn module state)
    w_t = conv_w_2d.astype(mx.float32)  # (conv_dim, k)  # guard: allow-fp32
    k_tap_w = int(w_t.shape[1])
    acc = mx.zeros((b_act, t_len, conv_dim), dtype=mx.float32)  # guard: allow-fp32
    for tap in range(k_tap_w):
        acc = acc + cin[:, tap : tap + t_len, :].astype(mx.float32) * w_t[:, tap][None, None, :]  # guard: allow-fp32
    conv_bf = acc.astype(dt)
    cout = nn.silu(conv_bf)
    cout = mx.where(v_mask_3d, cout, mx.zeros_like(cout))

    key_dim = int(hk) * int(head_dim)
    qr, kr, vr = mx.split(cout, [key_dim, 2 * key_dim], axis=-1)
    q_o, k_o = normalize_gdn_qk(
        qr.reshape(b_act, t_len, int(hk), int(head_dim)),
        kr.reshape(b_act, t_len, int(hk), int(head_dim)),
        float(inv_scale),
        float(rms_eps),
        bf16_exact=bf16_exact,
    )
    v_o = vr.reshape(b_act, t_len, int(hv), int(head_dim))
    q_o = mx.where(v_mask_3d[:, :, None, :], q_o, mx.zeros_like(q_o))
    k_o = mx.where(v_mask_3d[:, :, None, :], k_o, mx.zeros_like(k_o))
    v_o = mx.where(v_mask_3d[:, :, None, :], v_o, mx.zeros_like(v_o))

    g_o, beta_o = compute_gdn_gates(A_log, a_gate, dt_bias, b_gate, bf16_exact=bf16_exact)
    v_mask_h = t_pos[:, :, 0][:, :, None] < v_lens[:, None, None]
    g_o = mx.where(v_mask_h, g_o, mx.ones_like(g_o))
    beta_o = mx.where(v_mask_h, beta_o, mx.zeros_like(beta_o))
    return q_o, k_o, v_o, g_o, beta_o.astype(dt), cs_out


def _get_fused_gdn_pre_varlen_kernel() -> Any:
    """Lazily compile zero-pad packed-varlen Conv1d(k=4)+SiLU+L2-QKNorm+GDN-Gates Metal kernel."""
    global _FUSED_PRE_VARLEN_KERN
    if _FUSED_PRE_VARLEN_KERN is not None:
        return _FUSED_PRE_VARLEN_KERN
    source = """
        #pragma clang fp reassociate(off)
        constexpr int kD = HEAD_DIM;
        constexpr int kElems = kD / 32;
        constexpr int kConvK = 4;
        constexpr int kDepth = 3;

        uint lane = thread_index_in_simdgroup;
        uint tok_i = threadgroup_position_in_grid.y;
        uint head_global = threadgroup_position_in_grid.z;

        uint Hk = params[1];
        uint Hv = params[2];
        uint conv_dim = params[3];
        float inv_scale = fparams[0];
        float rms_eps = fparams[1];

        uint b_idx = uint(tok_row[tok_i]);
        int t_idx = int(tok_off[tok_i]);
        int start_i = int(cu_seqlens[b_idx]);
        int v_len = int(cu_seqlens[b_idx + 1]) - start_i;
        uint slot_b = uint(slot_ids[b_idx]);

        bool is_q = head_global < Hk;
        bool is_k = (head_global >= Hk) && (head_global < 2 * Hk);
        uint c_base = head_global * kD + lane * kElems;

        float vals[kElems];
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
          uint c = c_base + e;
          float acc = 0.0f;
          #pragma unroll
          for (int tap = 0; tap < kConvK; ++tap) {
            int pos_in_cat = t_idx + tap;
            float x_val;
            if (pos_in_cat < kDepth) {
              x_val = float(conv_pool[(size_t(slot_b) * kDepth + pos_in_cat) * conv_dim + c]);
            } else {
              x_val = float(qkv[size_t(start_i + (pos_in_cat - kDepth)) * conv_dim + c]);
            }
            float w_val = float(conv_w[c * kConvK + tap]);
            acc += x_val * w_val;
          }
          float acc_bf = float(T(acc));
          float sig;
          if (BF16_EXACT) {
            T den = T(1.0f + float(T(metal::precise::exp(metal::abs(acc_bf)))));
            T inv = T(1.0f / float(den));
            sig = acc_bf < 0.0f ? float(inv) : float(T(1.0f - float(inv)));
          } else {
            sig = 1.0f / (1.0f + metal::exp(-acc_bf));
          }
          vals[e] = float(T(acc_bf * sig));
        }

        // Write updated conv_state_out once per active slot from its final valid token.
        if (t_idx == v_len - 1) {
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            uint c = c_base + e;
            #pragma unroll
            for (int j = 0; j < kDepth; ++j) {
              int src_p = v_len + j;
              T cs_val = (src_p < kDepth)
                  ? conv_pool[(size_t(slot_b) * kDepth + src_p) * conv_dim + c]
                  : qkv[size_t(start_i + (src_p - kDepth)) * conv_dim + c];
              conv_state_out[(size_t(b_idx) * kDepth + j) * conv_dim + c] = cs_val;
            }
          }
        }

        if (is_q || is_k) {
          if (BF16_EXACT) {
            T local = T(0);
            for (int e = 0; e < kElems; ++e)
              local = T(float(local) + float(T(vals[e] * vals[e])));
            T sq = T(simd_sum(float(local)));
            T denom = T(float(sq) + float(T(1.0e-6f)));
            T inv = T(metal::precise::rsqrt(float(denom)));
            size_t off = (size_t(tok_i) * Hk + (is_q ? head_global : head_global - Hk)) * kD + lane * kElems;
            for (int e = 0; e < kElems; ++e) {
              T norm = T(vals[e] * float(inv));
              if (is_q) q_out[off + e] = T(float(norm) * float(T(inv_scale)));
              else k_out[off + e] = norm;
            }
          } else {
            float sq = 0.0f;
            #pragma unroll
            for (int e = 0; e < kElems; ++e) {
              sq += vals[e] * vals[e];
            }
            sq += simd_shuffle_xor(sq, 1);
            sq += simd_shuffle_xor(sq, 2);
            sq += simd_shuffle_xor(sq, 4);
            sq += simd_shuffle_xor(sq, 8);
            sq += simd_shuffle_xor(sq, 16);
            bool sq_finite = (as_type<uint>(sq) & 0x7f800000u) < 0x7f800000u;
            float sc = sq_finite
                ? (metal::rsqrt(sq * (1.0f / float(kD)) + rms_eps) * (is_q ? (inv_scale * inv_scale) : inv_scale))
                : 0.0f;
            if (is_q) {
              uint h_idx = head_global;
              size_t out_off = (size_t(tok_i) * Hk + h_idx) * kD + lane * kElems;
              #pragma unroll
              for (int e = 0; e < kElems; ++e) {
                q_out[out_off + e] = T(vals[e] * sc);
              }
            } else {
              uint h_idx = head_global - Hk;
              size_t out_off = (size_t(tok_i) * Hk + h_idx) * kD + lane * kElems;
              #pragma unroll
              for (int e = 0; e < kElems; ++e) {
                k_out[out_off + e] = T(vals[e] * sc);
              }
            }
          }
        } else {
          uint h_idx = head_global - 2 * Hk;
          size_t out_off = (size_t(tok_i) * Hv + h_idx) * kD + lane * kElems;
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            v_out[out_off + e] = T(vals[e]);
          }
          if (lane == 0) {
            size_t g_off = size_t(tok_i) * Hv + h_idx;
            if (BF16_EXACT) {
              float a_v = float(T(float(a_gate[g_off]) + float(T(dt_bias[h_idx]))));
              T e = T(metal::precise::exp(-metal::abs(a_v)));
              float ef = float(e);
              float u = 1.0f + ef;
              float l1p = (u == 1.0f)
                  ? ef
                  : (metal::precise::log(u) * metal::precise::divide(ef, u - 1.0f));
              T sp = T(metal::max(a_v, 0.0f) + float(T(l1p)));
              g_out[g_off] = metal::precise::exp(
                  -metal::precise::exp(float(A_log[h_idx])) * float(sp));
              float b_v = float(b_gate[g_off]);
              T den = T(1.0f + float(T(metal::precise::exp(metal::abs(b_v)))));
              T inv = T(1.0f / float(den));
              beta_out[g_off] = b_v < 0.0f ? inv : T(1.0f - float(inv));
            } else {
              float a_v = float(a_gate[g_off]) + float(dt_bias[h_idx]);
              float sp = (a_v > 20.0f) ? a_v : metal::log(1.0f + metal::exp(a_v));
              g_out[g_off] = metal::exp(-metal::exp(float(A_log[h_idx])) * sp);
              float b_v = float(b_gate[g_off]);
              beta_out[g_off] = T(1.0f / (1.0f + metal::exp(-b_v)));
            }
          }
        }
    """
    _FUSED_PRE_VARLEN_KERN = mx.fast.metal_kernel(
        name="fast_qwen3_fused_conv_qknorm_gates_varlen",
        input_names=[
            "qkv",
            "conv_pool",
            "slot_ids",
            "cu_seqlens",
            "tok_row",
            "tok_off",
            "conv_w",
            "a_gate",
            "b_gate",
            "A_log",
            "dt_bias",
            "params",
            "fparams",
        ],
        output_names=["q_out", "k_out", "v_out", "g_out", "beta_out", "conv_state_out"],
        source=source,
    )
    return _FUSED_PRE_VARLEN_KERN


def fused_gdn_pre_recurrence_varlen(
    qkv: mx.array,
    conv_pool: mx.array,
    slot_ids: mx.array,
    cu_seqlens: mx.array,
    tok_row: mx.array,
    tok_off: mx.array,
    conv_w_2d: mx.array,
    a_gate: mx.array,
    b_gate: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    hk: int,
    hv: int,
    head_dim: int,
    inv_scale: float,
    rms_eps: float,
    use_kernel: bool = True,
    bf16_exact: bool = False,
    conv_w_contiguous: bool = False,
    all_nonempty: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Zero-pad packed-varlen Conv1d(k=4)+SiLU+L2-QKNorm+GDN-Gates reading `conv_pool[slot_ids]`."""
    qkv_2d = qkv[0] if (qkv.ndim == 3 and int(qkv.shape[0]) == 1) else qkv
    a_2d = a_gate[0] if (a_gate.ndim == 3 and int(a_gate.shape[0]) == 1) else a_gate
    b_2d = b_gate[0] if (b_gate.ndim == 3 and int(b_gate.shape[0]) == 1) else b_gate
    if qkv_2d.ndim != 2:
        raise ValueError(f"qkv must have shape (n_tok, conv_dim), got {qkv.shape}")
    n_tok, conv_dim = int(qkv_2d.shape[0]), int(qkv_2d.shape[1])
    dt = qkv_2d.dtype
    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    cu_arr = cu_seqlens.astype(mx.int32) if cu_seqlens.dtype != mx.int32 else cu_seqlens
    trow = tok_row.astype(mx.int32) if tok_row.dtype != mx.int32 else tok_row
    toff = tok_off.astype(mx.int32) if tok_off.dtype != mx.int32 else tok_off
    b_act = int(slot_idx.shape[0])
    if slot_idx.ndim != 1 or cu_arr.ndim != 1 or int(cu_arr.shape[0]) != b_act + 1:
        raise ValueError(
            f"slot_ids ({slot_idx.shape}) and cu_seqlens ({cu_arr.shape}) shape mismatch"
        )
    if trow.ndim != 1 or int(trow.shape[0]) != n_tok or toff.ndim != 1 or int(toff.shape[0]) != n_tok:
        raise ValueError(
            f"tok_row ({trow.shape}) and tok_off ({toff.shape}) must have shape ({n_tok},)"
        )
    depth = int(conv_pool.shape[1])
    if b_act == 0:
        return (
            mx.zeros((0, int(hk), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hk), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hv), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hv)), dtype=mx.float32),
            mx.zeros((0, int(hv)), dtype=dt),
            mx.zeros((0, depth, conv_dim), dtype=dt),
        )
    if n_tok == 0:
        cs_keep = mx.take(conv_pool, slot_idx, axis=0).astype(dt)
        return (
            mx.zeros((0, int(hk), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hk), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hv), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hv)), dtype=mx.float32),
            mx.zeros((0, int(hv)), dtype=dt),
            cs_keep,
        )

    conv_k = int(conv_w_2d.shape[1]) if conv_w_2d.ndim == 2 else 0
    expected_conv_dim = (2 * int(hk) + int(hv)) * int(head_dim)
    metal_ok = (
        use_kernel
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and conv_k == 4
        and depth == 3
        and conv_dim == expected_conv_dim
        and int(conv_pool.shape[2]) == conv_dim
        and int(conv_w_2d.shape[0]) == conv_dim
        and int(head_dim) >= 32
        and (int(head_dim) % 32) == 0
        and dt in (mx.bfloat16, mx.float16)
        and (not bf16_exact or (head_dim == 128 and dt == a_2d.dtype == b_2d.dtype == mx.bfloat16))
    )
    if metal_ok:
        if conv_w_contiguous and conv_w_2d.dtype == dt:
            cw = conv_w_2d
        else:
            cw = mx.contiguous(conv_w_2d if conv_w_2d.dtype == dt else conv_w_2d.astype(dt))
        cp_in = conv_pool if conv_pool.dtype == dt else conv_pool.astype(dt)
        a_in = a_2d if a_2d.dtype == dt else a_2d.astype(dt)
        b_in = b_2d if b_2d.dtype == dt else b_2d.astype(dt)
        alog = A_log if A_log.dtype == mx.float32 else A_log.astype(mx.float32)  # guard: allow-fp32
        dtb = dt_bias if dt_bias.dtype == mx.float32 else dt_bias.astype(mx.float32)  # guard: allow-fp32
        params = _get_pre_params(n_tok, hk, hv, conv_dim)
        fparams = _get_pre_fparams(inv_scale, rms_eps)
        kern = _get_fused_gdn_pre_varlen_kernel()
        outputs = kern(  # guard: allow-fp32
            inputs=[qkv_2d, cp_in, slot_idx, cu_arr, trow, toff, cw, a_in, b_in, alog, dtb, params, fparams],
            template=[("T", dt), ("HEAD_DIM", int(head_dim)), ("BF16_EXACT", bf16_exact)],
            grid=(32, n_tok, 2 * int(hk) + int(hv)),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (n_tok, int(hk), int(head_dim)),
                (n_tok, int(hk), int(head_dim)),
                (n_tok, int(hv), int(head_dim)),
                (n_tok, int(hv)),
                (n_tok, int(hv)),
                (b_act, 3, conv_dim),
            ],
            output_dtypes=[dt, dt, dt, mx.float32, dt, dt],
        )
        cs_out = outputs[5]
        if not all_nonempty:
            seqlens = cu_arr[1:] - cu_arr[:-1]
            cs_orig = mx.take(cp_in, slot_idx, axis=0)
            cs_out = mx.where((seqlens > 0)[:, None, None], cs_out, cs_orig)
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4], cs_out

    # Pure-MLX fallback (CPU / use_kernel=False / non-k4 conv / fp32)
    cu_list = [int(x) for x in cu_arr.tolist()]  # guard: allow-sync
    cs_in = mx.take(conv_pool, slot_idx, axis=0).astype(dt)
    w_t = conv_w_2d.astype(mx.float32)  # (conv_dim, k)  # guard: allow-fp32
    k_tap_w = int(w_t.shape[1])
    key_dim = int(hk) * int(head_dim)
    q_parts: list[mx.array] = []
    k_parts: list[mx.array] = []
    v_parts: list[mx.array] = []
    g_parts: list[mx.array] = []
    b_parts: list[mx.array] = []
    cs_parts: list[mx.array] = []
    for r in range(b_act):
        s0, s1 = cu_list[r], cu_list[r + 1]
        vl = s1 - s0
        cs_r = cs_in[r : r + 1]
        if vl <= 0:
            cs_parts.append(cs_r[0])
            continue
        qkv_r = qkv_2d[s0:s1][None, :, :]
        cin = mx.concatenate([cs_r, qkv_r], axis=1)
        cs_parts.append(mx.contiguous(cin[0, vl : vl + depth, :]))
        acc = mx.zeros((1, vl, conv_dim), dtype=mx.float32)  # guard: allow-fp32
        for tap in range(k_tap_w):
            acc = acc + cin[:, tap : tap + vl, :].astype(mx.float32) * w_t[:, tap][None, None, :]  # guard: allow-fp32
        cout = nn.silu(acc.astype(dt))
        qr, kr, vr = mx.split(cout, [key_dim, 2 * key_dim], axis=-1)
        q_r, k_r = normalize_gdn_qk(
            qr.reshape(1, vl, int(hk), int(head_dim)),
            kr.reshape(1, vl, int(hk), int(head_dim)),
            float(inv_scale),
            float(rms_eps),
            bf16_exact=bf16_exact,
        )
        v_r = vr.reshape(1, vl, int(hv), int(head_dim))
        g_r, beta_r = compute_gdn_gates(
            A_log, a_2d[s0:s1][None, :, :], dt_bias, b_2d[s0:s1][None, :, :], bf16_exact=bf16_exact
        )
        q_parts.append(q_r[0])
        k_parts.append(k_r[0])
        v_parts.append(v_r[0])
        g_parts.append(g_r[0])
        b_parts.append(beta_r[0].astype(dt))
    if not q_parts:
        return (
            mx.zeros((0, int(hk), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hk), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hv), int(head_dim)), dtype=dt),
            mx.zeros((0, int(hv)), dtype=mx.float32),
            mx.zeros((0, int(hv)), dtype=dt),
            mx.stack(cs_parts, axis=0),
        )
    return (
        mx.concatenate(q_parts, axis=0),
        mx.concatenate(k_parts, axis=0),
        mx.concatenate(v_parts, axis=0),
        mx.concatenate(g_parts, axis=0),
        mx.concatenate(b_parts, axis=0),
        mx.stack(cs_parts, axis=0),
    )


_APPLE10_NAX_GDN_CACHE: bool | None = None
_APPLE10_GDN_FALLBACK_MAX_N = 32


def _host_is_apple10_nax() -> bool:
    global _APPLE10_NAX_GDN_CACHE
    if _APPLE10_NAX_GDN_CACHE is not None:
        return _APPLE10_NAX_GDN_CACHE
    res = False
    try:
        from fast_shared.hw_check import probe_host_hardware, supports_apple10_nax

        res = bool(supports_apple10_nax(probe_host_hardware()))
    except Exception:
        res = False
    _APPLE10_NAX_GDN_CACHE = res
    return res


def _resolve_gdn_use_metal_kernel(
    *,
    b_sz: int,
    hv: int,
    use_kernel: bool,
    metal_capable: bool,
    apple10_nax: bool | None = None,
    context: str = "gdn_delta_update",
) -> bool:
    """Guard Apple10 GPU pure-MLX GDN fallback when `N = B * Hv > 32` (`fs-qwk2`).

    On Base M5 (`Apple10`), MLX GPU FP32 fallback drifts up to `~6.16e-3` for `N > 32` vs
    `~1.19e-7` for the fused Metal `GdnDecodeShared` kernel. When running on Apple10 GPU
    with `N > 32`, force the fused Metal kernel if eligible or fail closed instead of
    silently taking the drifting GPU fallback.
    """
    if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
        is_nax = _host_is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
        n_rows = int(b_sz) * int(hv)
        if is_nax and n_rows > _APPLE10_GDN_FALLBACK_MAX_N:
            if metal_capable:
                return True
            raise RuntimeError(
                f"{context}: Apple10 GPU pure-MLX GDN fallback is blocked for "
                f"N=B*Hv={n_rows} > {_APPLE10_GDN_FALLBACK_MAX_N} (drifts ~6.16e-3 vs "
                "1.19e-7 fused Metal); require fused Metal kernel (Dk % 32 == 0) or run on CPU."
            )
    return bool(use_kernel and metal_capable)


GDN_NATIVE_ANY_B_ENV: str = "FAST_SILICON_GDN_NATIVE_ANY_B"
GDN_NATIVE_ANY_B_MIN_T: int = 64
GDN_NATIVE_ANY_B_HEAD_DIM: int = 128
# Compiled Metal `gated_delta_fused_nax_*` / `gated_delta_fused_chunk_*` head pairs in
# MLX 0.32.4 `GatedDeltaUpdate::use_fallback` (all other shapes silently fall back to an
# unrolled O(T) pure-op GPU loop, which would bypass the Apple10 N > 32 `fs-qwk2` guard).
# Includes production Qwen3/Qwen4 `(16, 32, 128, 128)` and fast-pplx/Kev `(16, 16, 128, 128)`.
GDN_NATIVE_ANY_B_HEAD_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {(16, 16), (16, 32), (16, 48), (16, 64), (24, 24), (32, 32)}
)
GDN_NATIVE_PROTECTED_LAYERS: tuple[int, ...] = (0, 1)
_GDN_NATIVE_IN_DTYPES: tuple[mx.Dtype, ...] = (mx.bfloat16, mx.float16, mx.float32)
_GDN_NATIVE_ENV_TRUE: tuple[str, ...] = ("1", "true", "on", "yes")


def _validate_gdn_strict_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(f"{name} must be a bool, got {type(value).__name__} ({value!r})")


def _validate_gdn_nonneg_int(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    val = int(value)
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return val


def _validate_gdn_layer_idx(layer_idx: Any) -> int:
    return _validate_gdn_nonneg_int(layer_idx, name="layer_idx")


def _validate_gdn_native_min_t(min_t: Any) -> int:
    if isinstance(min_t, (bool, np.bool_)) or not isinstance(min_t, (int, np.integer)):
        raise ValueError(f"native_min_t must be an integer >= 1, got {min_t!r}")
    val = int(min_t)
    if val < 1:
        raise ValueError(f"native_min_t must be >= 1, got {min_t!r}")
    return val


def _validate_gdn_native_protected_layers(
    protected_layers: Collection[int],
) -> tuple[int, ...] | frozenset[int]:
    if protected_layers is GDN_NATIVE_PROTECTED_LAYERS:
        return GDN_NATIVE_PROTECTED_LAYERS
    if (
        isinstance(protected_layers, (str, bytes, bytearray, memoryview, Mapping))
        or (isinstance(protected_layers, np.ndarray) and protected_layers.ndim != 1)
        or not isinstance(protected_layers, Collection)
    ):
        raise TypeError(
            "native_protected_layers must be a collection of non-negative layer indices"
        )
    return frozenset(_validate_gdn_layer_idx(i) for i in protected_layers)


def _validate_gdn_native_any_b_options(
    *,
    layer_idx: int | None,
    native_any_b: bool | None,
    native_min_t: int,
    native_protected_layers: Collection[int],
    native_allow_unknown_layer: bool,
) -> tuple[bool, int, int | None, tuple[int, ...] | frozenset[int], bool]:
    if native_any_b is not None:
        enabled = _validate_gdn_strict_bool(native_any_b, name="native_any_b")
    else:
        enabled = os.environ.get(GDN_NATIVE_ANY_B_ENV, "").strip().lower() in _GDN_NATIVE_ENV_TRUE
    min_t = _validate_gdn_native_min_t(native_min_t)
    allow_unknown = _validate_gdn_strict_bool(
        native_allow_unknown_layer, name="native_allow_unknown_layer"
    )
    eff_layer = None if layer_idx is None else _validate_gdn_layer_idx(layer_idx)
    protected = _validate_gdn_native_protected_layers(native_protected_layers)
    return enabled, min_t, eff_layer, protected, allow_unknown


def _check_gdn_native_any_b(
    *,
    opts: tuple[bool, int, int | None, tuple[int, ...] | frozenset[int], bool],
    batch_size: int,
    t_len: int,
    exact_order: bool,
    has_mask: bool,
    is_nax: bool,
    on_gpu: bool,
    g_ndim: int,
    beta_ndim: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    in_dtype: mx.Dtype | None,
    use_kernel: bool,
) -> bool:
    enabled, min_t, eff_layer, protected, allow_unknown = opts
    if not enabled or not use_kernel or not on_gpu or not is_nax:
        return False
    if exact_order or has_mask:
        return False
    b_i = int(batch_size)
    t_i = int(t_len)
    if b_i < 2 or t_i <= 1 or t_i < min_t:
        return False
    if int(g_ndim) != 3 or int(beta_ndim) != 3:
        return False
    if int(dk) != GDN_NATIVE_ANY_B_HEAD_DIM or int(dv) != GDN_NATIVE_ANY_B_HEAD_DIM:
        return False
    if (int(hk), int(hv)) not in GDN_NATIVE_ANY_B_HEAD_PAIRS:
        return False
    if in_dtype is not None and in_dtype not in _GDN_NATIVE_IN_DTYPES:
        return False
    if eff_layer is None:
        if protected and not allow_unknown:
            return False
    elif eff_layer in protected:
        return False
    return hasattr(mx.fast, "gated_delta_update")


def resolve_gdn_native_any_b(
    *,
    batch_size: int,
    t_len: int,
    exact_order: bool,
    has_mask: bool,
    is_nax: bool,
    on_gpu: bool,
    g_ndim: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    layer_idx: int | None = None,
    native_any_b: bool | None = None,
    native_min_t: int = GDN_NATIVE_ANY_B_MIN_T,
    native_protected_layers: Collection[int] = GDN_NATIVE_PROTECTED_LAYERS,
    native_allow_unknown_layer: bool = False,
    beta_ndim: int = 3,
    in_dtype: mx.Dtype | None = None,
    use_kernel: bool = True,
) -> bool:
    """Resolve opt-in Apple10+ NAX `mx.fast.gated_delta_update` for `B >= 2` unmasked prefill (`fs-6gdc`).

    Defaults to `False` unless opted in via `native_any_b=True` or `FAST_SILICON_GDN_NATIVE_ANY_B=1`
    (explicit `native_any_b=False` overrides the env var; unrecognized env values fail closed).
    Applies strictly to `batch_size >= 2` so `B == 1` behavior stays unchanged in both dispatchers.
    Always blocks `t_len == 1` (Row 218), `t_len < native_min_t` (default `64`), `exact_order=True`,
    masked/ragged inputs, `g_ndim != 3`, `beta_ndim != 3`, `dk != 128` or `dv != 128`, head pairs
    outside `GDN_NATIVE_ANY_B_HEAD_PAIRS` (MLX `0.32.4` `GatedDeltaUpdate::use_fallback` compiled
    Metal kernels, avoiding silent fallback to an unrolled pure-op GPU loop ahead of the Apple10
    `N > 32` `fs-qwk2` guard), unsupported input dtypes, `use_kernel=False`, non-NAX hosts (Apple9),
    non-GPU execution, missing `mx.fast.gated_delta_update`, and any `layer_idx` in
    `native_protected_layers` (default `(0, 1)` per `fs-bt2u`). When `layer_idx is None` and
    `native_protected_layers` is non-empty, fails closed unless `native_allow_unknown_layer=True`
    so callers that do not forward `layer_idx` cannot silently route `L0`/`L1` into reduced-precision
    NAX prefill.
    """
    opts = _validate_gdn_native_any_b_options(
        layer_idx=layer_idx,
        native_any_b=native_any_b,
        native_min_t=native_min_t,
        native_protected_layers=native_protected_layers,
        native_allow_unknown_layer=native_allow_unknown_layer,
    )
    hk_i = _validate_gdn_nonneg_int(hk, name="hk")
    hv_i = _validate_gdn_nonneg_int(hv, name="hv")
    dk_i = _validate_gdn_nonneg_int(dk, name="dk")
    dv_i = _validate_gdn_nonneg_int(dv, name="dv")
    return _check_gdn_native_any_b(
        opts=opts,
        batch_size=batch_size,
        t_len=t_len,
        exact_order=exact_order,
        has_mask=has_mask,
        is_nax=is_nax,
        on_gpu=on_gpu,
        g_ndim=g_ndim,
        beta_ndim=beta_ndim,
        hk=hk_i,
        hv=hv_i,
        dk=dk_i,
        dv=dv_i,
        in_dtype=in_dtype,
        use_kernel=use_kernel,
    )


def _run_gdn_native_update(
    q: mx.array,
    k_in: mx.array,
    v_in: mx.array,
    g_f32: mx.array,
    beta: mx.array,
    init_state: mx.array | tuple[mx.array, ...] | None,
    *,
    b_sz: int,
    hv: int,
    dv: int,
    dk: int,
    in_dtype: mx.Dtype,
    mode: str,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    st_f32 = _state_for_mode(b_sz, hv, dv, dk, init_state, "fp32")
    beta_in = beta if beta.dtype == in_dtype else beta.astype(in_dtype)
    y_nat, st_nat = mx.fast.gated_delta_update(q, k_in, v_in, g_f32, beta_in, st_f32)
    y_out = y_nat if y_nat.dtype == in_dtype else y_nat.astype(in_dtype)
    return y_out, _state_for_mode(b_sz, hv, dv, dk, st_nat, mode)


def gdn_delta_update_slot_indexed(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    slot_ids: mx.array,
    *,
    codes_pool: mx.array | None = None,
    scales_pool: mx.array | None = None,
    ef_pool: mx.array | None = None,
    state_pool: mx.array | None = None,
    state_mode: str = "int8_blk32",
    apple10_nax: bool | None = None,
    use_kernel: bool = True,
    valid_lengths: mx.array | Sequence[int] | None = None,
    exact_order: bool = False,
    chunkwise_wy: bool | str = "auto",
    layer_idx: int | None = None,
    native_any_b: bool | None = None,
    native_min_t: int = GDN_NATIVE_ANY_B_MIN_T,
    native_protected_layers: Collection[int] = GDN_NATIVE_PROTECTED_LAYERS,
    native_allow_unknown_layer: bool = False,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Zero-copy slot-indexed `GdnDecodeShared` reading `[slot_ids]` with Apple10 native crossover.

    Returns `(y, state)` for the `b_act` active rows in `slot_ids` order without mutating pool
    buffers in place (callers scatter `state` back via `write_slots`). Preserves the existing
    Apple10 `b_act == 1, t_len > 1` native crossover and adds an opt-in `b_act >= 2` unmasked
    `t_len >= native_min_t` (default `64`) Apple10 NAX `mx.fast.gated_delta_update` path gated by
    `resolve_gdn_native_any_b` (`FAST_SILICON_GDN_NATIVE_ANY_B=1` or `native_any_b=True`).
    The `native_any_b` path also requires matching slot pools (`pools_ready`) so enabling it never
    suppresses missing-pool `ValueError` checks on GPU. Explicit `chunkwise_wy="on"` /
    `FAST_SILICON_GDN_CHUNKWISE_WY=1` runs before either native path.
    """
    mode = normalize_gdn_state_mode(state_mode)
    native_opts = _validate_gdn_native_any_b_options(
        layer_idx=layer_idx,
        native_any_b=native_any_b,
        native_min_t=native_min_t,
        native_protected_layers=native_protected_layers,
        native_allow_unknown_layer=native_allow_unknown_layer,
    )
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_act, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    k_in = k if k.dtype == in_dtype else k.astype(in_dtype)
    v_in = v if v.dtype == in_dtype else v.astype(in_dtype)
    g_f32 = g if g.dtype == mx.float32 else g.astype(mx.float32)  # guard: allow-fp32
    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    if slot_idx.ndim != 1 or int(slot_idx.shape[0]) != b_act:
        raise ValueError(f"slot_ids must have shape ({b_act},), got {slot_idx.shape}")
    blk32 = mode in GDN_BLK32_STATE_MODES
    ef4 = mode == "int8_ef4"

    v_lens: mx.array | None = None
    if valid_lengths is not None:
        v_lens = (
            valid_lengths.astype(mx.int32)
            if isinstance(valid_lengths, mx.array)
            else mx.array(valid_lengths, dtype=mx.int32)
        )
        if v_lens.ndim != 1 or int(v_lens.shape[0]) != b_act:
            raise ValueError(f"valid_lengths must have shape ({b_act},), got {v_lens.shape}")

    if t_len == 0 or b_act == 0:
        return mx.zeros((b_act, t_len, hv, dv), dtype=in_dtype), _state_for_mode(b_act, hv, dv, dk, None, mode)

    def _slot_state() -> mx.array | tuple[mx.array, ...] | None:
        if codes_pool is not None and scales_pool is not None and (blk32 or state_pool is None):
            pools = (codes_pool, scales_pool) if ef_pool is None else (codes_pool, scales_pool, ef_pool)
            return tuple(mx.take(p, slot_idx, axis=0) for p in pools)
        if state_pool is not None:
            return mx.take(state_pool, slot_idx, axis=0)
        return None

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    is_nax = _host_is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    if (
        use_kernel
        and on_gpu
        and g_f32.ndim == 3
        and (hv % hk) == 0
        and resolve_gdn_chunkwise_wy(
            chunkwise_wy,
            t_len=t_len,
            exact_order=exact_order,
            has_mask=(v_lens is not None),
            dk=dk,
            dv=dv,
            batch_size=b_act,
            state_mode=mode,
            apple10_nax=is_nax,
        )
    ):
        return gdn_chunkwise_wy_prefill(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            _slot_state(),
            state_mode=mode,
            use_kernel=True,
        )
    native_b1_tgt1 = bool(
        b_act == 1
        and t_len > 1
        and v_lens is None
        and not exact_order
        and is_nax
        and on_gpu
        and g_f32.ndim == 3
        and hasattr(mx.fast, "gated_delta_update")
    )
    pools_ready = (
        (codes_pool is not None and scales_pool is not None and (not ef4 or ef_pool is not None))
        if blk32
        else (state_pool is not None)
    )
    use_native_any_b = (
        (not native_b1_tgt1)
        and pools_ready
        and _check_gdn_native_any_b(
            opts=native_opts,
            batch_size=b_act,
            t_len=t_len,
            exact_order=exact_order,
            has_mask=(v_lens is not None),
            is_nax=is_nax,
            on_gpu=on_gpu,
            g_ndim=g_f32.ndim,
            beta_ndim=beta.ndim,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            in_dtype=in_dtype,
            use_kernel=use_kernel,
        )
    )
    if native_b1_tgt1 or use_native_any_b:
        return _run_gdn_native_update(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            _slot_state(),
            b_sz=b_act,
            hv=hv,
            dv=dv,
            dk=dk,
            in_dtype=in_dtype,
            mode=mode,
        )

    shape_metal_capable = (
        on_gpu
        and dk >= 32
        and (dk % 32) == 0
        and (hv % hk) == 0
        and g_f32.ndim == 3
    )
    if use_kernel and shape_metal_capable:
        metal_ok = True
    else:
        metal_ok = _resolve_gdn_use_metal_kernel(
            b_sz=b_act,
            hv=hv,
            use_kernel=use_kernel,
            metal_capable=bool(shape_metal_capable and pools_ready),
            apple10_nax=is_nax,
            context="gdn_delta_update_slot_indexed",
        )
    if not metal_ok:
        orig_state = _slot_state()
        t_mask = None if v_lens is None else (mx.arange(t_len, dtype=mx.int32)[None, :] < v_lens[:, None])
        y_fb, st_fb = gated_delta_update_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            orig_state,
            t_mask,
            state_mode=mode,
        )
        if v_lens is not None and orig_state is not None:
            nz = (v_lens > 0)[:, None, None, None]
            if isinstance(st_fb, tuple) and isinstance(orig_state, tuple) and len(st_fb) == len(orig_state):
                st_fb = tuple(mx.where(nz, new_p, old_p) for new_p, old_p in zip(st_fb, orig_state))
            elif not isinstance(st_fb, tuple) and not isinstance(orig_state, tuple):
                st_fb = mx.where(nz, st_fb, orig_state.astype(st_fb.dtype))
        return y_fb, st_fb

    tile_rows = _select_tile_rows(t_len, dk, in_dtype)
    t_arr = _get_t_len_arr(t_len)
    masked = v_lens is not None

    if blk32:
        if codes_pool is None or scales_pool is None or (ef4 and ef_pool is None):
            raise ValueError(f"codes_pool, scales_pool{' and ef_pool' if ef4 else ''} are required for {mode} slot update")
        pools = [codes_pool, scales_pool] + ([ef_pool] if ef4 else [])
        kern = _get_gdn_slot_kernel(state="i8_ef4" if ef4 else "i8", masked=masked)
        inputs: list[Any] = [q, k_in, v_in, g_f32, beta, *pools, slot_idx, t_arr]
        if v_lens is not None:
            inputs.append(v_lens)
        outs = kern(
            inputs=inputs,
            template=[
                ("InT", in_dtype),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("TILE_ROWS", tile_rows),
                ("TG_DV", 16),
            ],
            grid=(128, (dv + 15) // 16, b_act * hv),
            threadgroup=(128, 1, 1),
            output_shapes=[(b_act, t_len, hv, dv)] + [(b_act, *p.shape[1:]) for p in pools],
            output_dtypes=[in_dtype] + [p.dtype for p in pools],
        )
        return outs[0], tuple(outs[1:])

    if state_pool is None:
        raise ValueError(f"state_pool is required for {mode!r} slot update")
    st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
    if state_pool.dtype != st_dt:
        state_pool = state_pool.astype(st_dt)
    kern = _get_gdn_slot_kernel(state="dense", masked=masked, exact_order=bool(exact_order and dk == 128))
    dense_inputs: list[Any] = [q, k_in, v_in, g_f32, beta, state_pool, slot_idx, t_arr]
    if v_lens is not None:
        dense_inputs.append(v_lens)
    y_out, st_out = kern(  # guard: allow-fp32
        inputs=dense_inputs,
        template=[
            ("InT", in_dtype),
            ("StT", st_dt),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
            ("TILE_ROWS", tile_rows),
            ("TG_DV", 16),
        ],
        grid=(128, (dv + 15) // 16, b_act * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_act, t_len, hv, dv), (b_act, hv, dv, dk)],
        output_dtypes=[in_dtype, st_dt],
    )
    return y_out, st_out


def gdn_delta_update_slot_indexed_varlen(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    slot_ids: mx.array,
    cu_seqlens: mx.array,
    *,
    max_seq_len: int,
    codes_pool: mx.array | None = None,
    scales_pool: mx.array | None = None,
    ef_pool: mx.array | None = None,
    state_pool: mx.array | None = None,
    state_mode: str = "int8_blk32",
    apple10_nax: bool | None = None,
    use_kernel: bool = True,
    exact_order: bool = False,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Zero-pad packed-varlen slot-indexed `GdnDecodeShared` reading `[slot_ids]` via `cu_seqlens`."""
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 3 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 3 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D packed q/k/v, got q={q.shape}, k={k.shape}, v={v.shape}")
    n_tok, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[1]), int(v.shape[2])
    in_dtype = q.dtype
    k_in = k if k.dtype == in_dtype else k.astype(in_dtype)
    v_in = v if v.dtype == in_dtype else v.astype(in_dtype)
    g_f32 = g if g.dtype == mx.float32 else g.astype(mx.float32)  # guard: allow-fp32
    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    cu_arr = cu_seqlens.astype(mx.int32) if cu_seqlens.dtype != mx.int32 else cu_seqlens
    b_act = int(slot_idx.shape[0])
    if slot_idx.ndim != 1 or cu_arr.ndim != 1 or int(cu_arr.shape[0]) != b_act + 1:
        raise ValueError(
            f"slot_ids ({slot_idx.shape}) and cu_seqlens ({cu_arr.shape}) shape mismatch"
        )
    blk32 = mode in GDN_BLK32_STATE_MODES
    ef4 = mode == "int8_ef4"

    def _slot_state() -> mx.array | tuple[mx.array, ...] | None:
        if codes_pool is not None and scales_pool is not None and (blk32 or state_pool is None):
            pools = (codes_pool, scales_pool) if ef_pool is None else (codes_pool, scales_pool, ef_pool)
            return tuple(mx.take(p, slot_idx, axis=0) for p in pools)
        if state_pool is not None:
            return mx.take(state_pool, slot_idx, axis=0)
        return None

    if b_act == 0:
        return mx.zeros((0, hv, dv), dtype=in_dtype), _state_for_mode(0, hv, dv, dk, None, mode)
    if n_tok == 0:
        orig_st = _slot_state()
        return mx.zeros((0, hv, dv), dtype=in_dtype), _state_for_mode(b_act, hv, dv, dk, orig_st, mode)

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    is_nax = _host_is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    pools_ready = (
        (codes_pool is not None and scales_pool is not None and (not ef4 or ef_pool is not None))
        if blk32
        else (state_pool is not None)
    )
    shape_metal_capable = (
        on_gpu
        and dk >= 32
        and (dk % 32) == 0
        and (hv % hk) == 0
        and g_f32.ndim == 2
    )
    if use_kernel and shape_metal_capable:
        metal_ok = True
    else:
        metal_ok = _resolve_gdn_use_metal_kernel(
            b_sz=b_act,
            hv=hv,
            use_kernel=use_kernel,
            metal_capable=bool(shape_metal_capable and pools_ready),
            apple10_nax=is_nax,
            context="gdn_delta_update_slot_indexed_varlen",
        )

    if not metal_ok:
        orig_state = _slot_state()
        cu_list = [int(x) for x in cu_arr.tolist()]  # guard: allow-sync
        y_parts: list[mx.array] = []
        st_parts: list[mx.array | tuple[mx.array, ...]] = []
        for r in range(b_act):
            s0, s1 = cu_list[r], cu_list[r + 1]
            if isinstance(orig_state, tuple):
                st_r: mx.array | tuple[mx.array, ...] | None = tuple(p[r : r + 1] for p in orig_state)
            elif orig_state is not None:
                st_r = orig_state[r : r + 1]
            else:
                st_r = None
            if s1 <= s0:
                st_parts.append(_state_for_mode(1, hv, dv, dk, st_r, mode))
                continue
            y_r, new_st_r = gated_delta_update_fallback(
                q[s0:s1][None],
                k_in[s0:s1][None],
                v_in[s0:s1][None],
                g_f32[s0:s1][None],
                beta[s0:s1][None],
                st_r,
                None,
                state_mode=mode,
            )
            y_parts.append(y_r[0])
            st_parts.append(new_st_r)
        y_cat = mx.concatenate(y_parts, axis=0) if y_parts else mx.zeros((0, hv, dv), dtype=in_dtype)
        if isinstance(st_parts[0], tuple):
            n_t = len(st_parts[0])
            st_cat: mx.array | tuple[mx.array, ...] = tuple(
                mx.concatenate([p[i] for p in st_parts], axis=0)  # type: ignore[index]
                for i in range(n_t)
            )
        else:
            st_cat = mx.concatenate(st_parts, axis=0)  # type: ignore[arg-type]
        return y_cat, st_cat

    tile_rows = _select_tile_rows(max(1, int(max_seq_len)), dk, in_dtype)
    if blk32:
        if codes_pool is None or scales_pool is None or (ef4 and ef_pool is None):
            raise ValueError(
                f"codes_pool, scales_pool{' and ef_pool' if ef4 else ''} are required for {mode} varlen slot update"
            )
        pools = [codes_pool, scales_pool] + ([ef_pool] if ef4 else [])
        kern = _get_gdn_slot_kernel(state="i8_ef4" if ef4 else "i8", masked=False, varlen=True)
        outs = kern(
            inputs=[q, k_in, v_in, g_f32, beta, *pools, slot_idx, cu_arr],
            template=[
                ("InT", in_dtype),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("TILE_ROWS", tile_rows),
                ("TG_DV", 16),
            ],
            grid=(128, (dv + 15) // 16, b_act * hv),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, hv, dv)] + [(b_act, *p.shape[1:]) for p in pools],
            output_dtypes=[in_dtype] + [p.dtype for p in pools],
        )
        return outs[0], tuple(outs[1:])

    if state_pool is None:
        raise ValueError(f"state_pool is required for {mode!r} varlen slot update")
    st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
    if state_pool.dtype != st_dt:
        state_pool = state_pool.astype(st_dt)
    kern = _get_gdn_slot_kernel(
        state="dense",
        masked=False,
        exact_order=bool(exact_order and dk == 128),
        varlen=True,
    )
    y_out, st_out = kern(  # guard: allow-fp32
        inputs=[q, k_in, v_in, g_f32, beta, state_pool, slot_idx, cu_arr],
        template=[
            ("InT", in_dtype),
            ("StT", st_dt),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
            ("TILE_ROWS", tile_rows),
            ("TG_DV", 16),
        ],
        grid=(128, (dv + 15) // 16, b_act * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tok, hv, dv), (b_act, hv, dv, dk)],
        output_dtypes=[in_dtype, st_dt],
    )
    return y_out, st_out


def gdn_delta_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None = None,
    mask: mx.array | None = None,
    *,
    state_mode: str = "fp32",
    use_kernel: bool = True,
    exact_order: bool = False,
    apple10_nax: bool | None = None,
    chunkwise_wy: bool | str = "auto",
    layer_idx: int | None = None,
    native_any_b: bool | None = None,
    native_min_t: int = GDN_NATIVE_ANY_B_MIN_T,
    native_protected_layers: Collection[int] = GDN_NATIVE_PROTECTED_LAYERS,
    native_allow_unknown_layer: bool = False,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Run GatedDeltaNet recurrence via `GdnDecodeShared` (`FP32` `g`; `FP32`/`BF16`/block-32 state) or fallback.

    Supports the opt-in Apple10+ NAX `mx.fast.gated_delta_update` path for `b_sz >= 2` unmasked
    `t_len >= native_min_t` (default `64`) prefill via `resolve_gdn_native_any_b` (leaving `b_sz == 1`
    unchanged and giving explicit `chunkwise_wy="on"` / `FAST_SILICON_GDN_CHUNKWISE_WY=1` priority).
    """
    mode = normalize_gdn_state_mode(state_mode)
    native_opts = _validate_gdn_native_any_b_options(
        layer_idx=layer_idx,
        native_any_b=native_any_b,
        native_min_t=native_min_t,
        native_protected_layers=native_protected_layers,
        native_allow_unknown_layer=native_allow_unknown_layer,
    )
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    k_in = k if k.dtype == in_dtype else k.astype(in_dtype)
    v_in = v if v.dtype == in_dtype else v.astype(in_dtype)
    g_f32 = g if g.dtype == mx.float32 else g.astype(mx.float32)

    if t_len == 0 or b_sz == 0:
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), _state_for_mode(
            b_sz, hv, dv, dk, state, mode
        )

    is_seg = mask is not None
    ef4 = mode == "int8_ef4"
    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    if (
        use_kernel
        and on_gpu
        and g_f32.ndim == 3
        and (hv % hk) == 0
        and resolve_gdn_chunkwise_wy(
            chunkwise_wy,
            t_len=t_len,
            exact_order=exact_order,
            has_mask=is_seg,
            dk=dk,
            dv=dv,
            batch_size=b_sz,
            state_mode=mode,
            apple10_nax=apple10_nax,
        )
    ):
        return gdn_chunkwise_wy_prefill(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            state,
            state_mode=mode,
            use_kernel=True,
        )
    if native_opts[0] and on_gpu:
        is_nax = _host_is_apple10_nax() if apple10_nax is None else bool(apple10_nax)
        if _check_gdn_native_any_b(
            opts=native_opts,
            batch_size=b_sz,
            t_len=t_len,
            exact_order=exact_order,
            has_mask=is_seg,
            is_nax=is_nax,
            on_gpu=on_gpu,
            g_ndim=g_f32.ndim,
            beta_ndim=beta.ndim,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            in_dtype=in_dtype,
            use_kernel=use_kernel,
        ):
            return _run_gdn_native_update(
                q,
                k_in,
                v_in,
                g_f32,
                beta,
                state,
                b_sz=b_sz,
                hv=hv,
                dv=dv,
                dk=dk,
                in_dtype=in_dtype,
                mode=mode,
            )
    if on_gpu:
        if mode in GDN_BLK32_STATE_MODES:
            kern = _GDN_DECODE_SHARED[(is_seg, "i8_ef4" if ef4 else "i8")]
        else:
            kern = (
                _gdn_exact_decode_kernel(is_seg)
                if exact_order and dk == 128
                else _GDN_DECODE_SHARED[(is_seg, "dense")]
            )
    else:
        kern = None

    metal_capable = (
        on_gpu
        and dk >= 32
        and (dk % 32 == 0)
        and (hv % hk == 0)
        and g_f32.ndim == 3
        and kern is not None
    )
    metal_ok = _resolve_gdn_use_metal_kernel(
        b_sz=b_sz,
        hv=hv,
        use_kernel=use_kernel,
        metal_capable=metal_capable,
        apple10_nax=apple10_nax,
        context="gdn_delta_update",
    )
    if not metal_ok:
        return gated_delta_update_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta,
            state,
            mask,
            state_mode=mode,
        )

    tile_rows = _select_tile_rows(t_len, dk, in_dtype)
    t_arr = _get_t_len_arr(t_len)

    if mode in GDN_BLK32_STATE_MODES:
        assert kern is not None
        state_in = _blk32_state(state, (b_sz, hv, dv, dk), ef4=ef4)
        inputs: list[Any] = [q, k_in, v_in, g_f32, beta, *state_in, t_arr]
        if is_seg and mask is not None:
            inputs.append(mask.astype(mx.uint8))
        outs = kern(
            inputs=inputs,
            template=[
                ("InT", in_dtype),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("TILE_ROWS", tile_rows),
                ("TG_DV", 16),
            ],
            grid=(128, (dv + 15) // 16, b_sz * hv),
            threadgroup=(128, 1, 1),
            output_shapes=[(b_sz, t_len, hv, dv)] + [a.shape for a in state_in],
            output_dtypes=[in_dtype] + [a.dtype for a in state_in],
        )
        return outs[0], tuple(outs[1:])

    assert kern is not None
    st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
    if state is None:
        state_in = mx.zeros((b_sz, hv, dv, dk), dtype=st_dt)
    elif isinstance(state, tuple):
        state_in = dequantize_gdn_state(state, dtype=st_dt)
    else:
        state_in = state if state.dtype == st_dt else state.astype(st_dt)

    dense_inputs: list[Any] = [q, k_in, v_in, g_f32, beta, state_in, t_arr]
    if is_seg and mask is not None:
        dense_inputs.append(mask.astype(mx.uint8))
    tpl_key = (in_dtype, st_dt, dk, dv, hk, hv, tile_rows)
    tpl = _DENSE_GDN_TEMPLATE_CACHE.get(tpl_key)
    if tpl is None:
        tpl = [
            ("InT", in_dtype),
            ("StT", st_dt),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
            ("TILE_ROWS", tile_rows),
            ("TG_DV", 16),
        ]
        if len(_DENSE_GDN_TEMPLATE_CACHE) < 128:
            _DENSE_GDN_TEMPLATE_CACHE[tpl_key] = tpl
    y_out, state_out = kern(  # guard: allow-fp32
        inputs=dense_inputs,
        template=tpl,
        grid=(128, (dv + 15) // 16, b_sz * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, t_len, hv, dv), state_in.shape],
        output_dtypes=[in_dtype, st_dt],
    )
    return y_out, state_out


_TREE_WY_MAX_N: int = 32
_TREE_WY_MAX_RING: int = 64
_TREE_WY_LOG_G_FLOOR: float = 1e-30
_CHAIN_PARENT_CACHE: dict[tuple[int, int], mx.array] = {}
_FULL_RING_LENS_CACHE: dict[tuple[int, int], mx.array] = {}
_TREE_WY_TEMPLATE_CACHE: dict[tuple[Any, ...], list[tuple[str, Any]]] = {}


def _get_chain_parent_ids(b_sz: int, n_len: int) -> mx.array:
    key = (int(b_sz), int(n_len))
    arr = _CHAIN_PARENT_CACHE.get(key)
    if arr is None:
        base = mx.arange(-1, key[1] - 1, dtype=mx.int32)
        arr = mx.contiguous(mx.broadcast_to(base[None, :], key))
        if len(_CHAIN_PARENT_CACHE) < 128:
            _CHAIN_PARENT_CACHE[key] = arr
    return arr


def _get_full_ring_lens(b_sz: int, length: int) -> mx.array:
    key = (int(b_sz), int(length))
    arr = _FULL_RING_LENS_CACHE.get(key)
    if arr is None:
        arr = mx.full((key[0],), key[1], dtype=mx.int32)
        if len(_FULL_RING_LENS_CACHE) < 128:
            _FULL_RING_LENS_CACHE[key] = arr
    return arr


def _validate_dfs_parent_rows(rows: list[list[int]], n_len: int) -> None:
    for b_idx, row in enumerate(rows):
        for t in range(n_len):
            pt = int(row[t])
            if pt < -1 or pt >= t:
                raise ValueError(
                    f"parent_ids[{b_idx}, {t}]={pt} violates DFS pre-order (-1 <= parent < t)"
                )


def _normalize_tree_parent_ids(
    parent_ids: mx.array | Sequence[int] | np.ndarray | None,
    b_sz: int,
    n_len: int,
) -> mx.array:
    if parent_ids is None:
        return _get_chain_parent_ids(b_sz, n_len)
    if isinstance(parent_ids, mx.array):
        p = parent_ids if parent_ids.dtype == mx.int32 else parent_ids.astype(mx.int32)
        if p.ndim == 1:
            if int(p.shape[0]) != n_len:
                raise ValueError(f"parent_ids shape {p.shape} does not match N={n_len}")
            p_2d = p.reshape((1, n_len)) if b_sz == 1 else mx.broadcast_to(p[None, :], (b_sz, n_len))
        elif p.ndim == 2:
            if int(p.shape[1]) != n_len or int(p.shape[0]) not in (1, b_sz):
                raise ValueError(f"parent_ids shape {p.shape} incompatible with (B={b_sz}, N={n_len})")
            p_2d = mx.broadcast_to(p, (b_sz, n_len)) if int(p.shape[0]) != b_sz else p
        else:
            raise ValueError(f"parent_ids must be 1D or 2D, got ndim={p.ndim}")
        if mx.default_device().type == mx.DeviceType.cpu:
            _validate_dfs_parent_rows(p_2d.tolist(), n_len)  # guard: allow-sync
        return p_2d

    p_np = np.asarray(parent_ids, dtype=np.int32)
    if p_np.ndim == 1:
        if int(p_np.shape[0]) != n_len:
            raise ValueError(f"parent_ids shape {p_np.shape} does not match N={n_len}")
        p_np = np.broadcast_to(p_np[None, :], (b_sz, n_len))
    elif p_np.ndim == 2:
        if int(p_np.shape[1]) != n_len or int(p_np.shape[0]) not in (1, b_sz):
            raise ValueError(f"parent_ids shape {p_np.shape} incompatible with (B={b_sz}, N={n_len})")
        if int(p_np.shape[0]) != b_sz:
            p_np = np.broadcast_to(p_np, (b_sz, n_len))
    else:
        raise ValueError(f"parent_ids must be 1D or 2D, got ndim={p_np.ndim}")
    _validate_dfs_parent_rows(p_np.tolist(), n_len)
    return mx.array(np.ascontiguousarray(p_np, dtype=np.int32), dtype=mx.int32)


def _select_tree_wy_max_n(n_len: int) -> int:
    if n_len <= 8:
        return 8
    if n_len <= 16:
        return 16
    return 32


_GDN_TREE_WY_HEADER = (
    """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
"""
    + _GDN_STATE_LOAD_HEADER
)


@lru_cache(maxsize=4)
def _get_gdn_tree_wy_prep_kernel(*, has_ring: bool):
    """Build hoisted `(b, hk)` Tree-WY prep kernel (`O(N^2)` division-free DP + Gram + `Ab` inversion).

    Computes `KK^T`, `QK^T` (and optional `K@R_K^T`, `Q@R_K^T`) ONCE per `(b, hk)` via zero-spill
    `simdgroup_matrix<float, 8, 8>`, runs strictly multiplicative `O(N^2)` topological DP for
    `gamma_pair` and `gamma_root` (zero division, exact `g=0.0`), and inverts `M = I + A_strict`
    into `Ab = M^{-1} diag(beta)` across all 4 simdgroups (`<= 12,944 B` TG-SRAM at `MAX_N=32`).
    """
    if not mx.metal.is_available():
        return None

    input_names = ["q", "k", "g", "beta", "parent_ids"]
    output_names = ["out_Ab", "out_QK_g", "out_head"]
    if has_ring:
        input_names.extend(["ring_k", "ring_log_g", "ring_lens", "M_cap_arr"])
        output_names.extend(["out_u", "out_w", "out_tail", "out_chunk_decay"])
    input_names.append("N_arr")

    sh_b_rows = "32" if has_ring else "MAX_N"
    ring_decl = "threadgroup float sh_ring_root_decay;" if has_ring else ""
    ring_init = (
        """
        int M_cap = int(M_cap_arr[0]);
        int m_ring = min(max(int(ring_lens[b_idx]), 0), min(M_cap, 64));
        """
        if has_ring
        else ""
    )
    ring_hv_decay = (
        """
          if (sg == 1u && lane == 0u) {
            auto rlg_base = ring_log_g + size_t(b_idx) * size_t(M_cap) * Hv + hv_idx;
            auto g2e_out = out_chunk_decay + size_t(hv_flat) * size_t(M_cap);
            float acc_l = 0.0f;
            for (int r = m_ring - 1; r >= 0; --r) {
              g2e_out[r] = metal::exp(acc_l);
              acc_l += rlg_base[size_t(r) * Hv];
            }
            for (int r = m_ring; r < M_cap; ++r) {
              g2e_out[r] = 0.0f;
            }
            sh_ring_root_decay = metal::exp(acc_l);
          }
        """
        if has_ring
        else ""
    )
    head_write = (
        """
          if (int(tid) < MAX_N) {
            float gr = (int(tid) < N) ? sh_gamma_root[tid] : 0.0f;
            out_head[size_t(hv_flat) * MAX_N + tid] = gr * sh_ring_root_decay;
            out_tail[size_t(hv_flat) * MAX_N + tid] = gr;
          }
        """
        if has_ring
        else """
          if (int(tid) < MAX_N) {
            float gr = (int(tid) < N) ? sh_gamma_root[tid] : 0.0f;
            out_head[size_t(hv_flat) * MAX_N + tid] = gr;
          }
        """
    )

    ring_gram_block = (
        """
        if (m_ring > 0) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          auto rk_base = ring_k + (size_t(b_idx) * size_t(M_cap) * Hk + hk_idx) * Dk;
          auto g_kr_out = out_u + size_t(n_hk) * size_t(MAX_N) * size_t(M_cap);
          auto g_qr_out = out_w + size_t(n_hk) * size_t(MAX_N) * size_t(M_cap);
          for (int r_base = 0; r_base < m_ring; r_base += 32) {
            int r_len = min(32, m_ring - r_base);
            simdgroup_matrix<float, 8, 8> acc_kr_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_kr_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_kr_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_kr_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_qr_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_qr_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_qr_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_qr_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (int kb = 0; kb < Dk; kb += 32) {
              for (int idx = int(tid); idx < 32 * 32; idx += kThreads) {
                int ri = idx >> 5;
                int dl = idx & 31;
                sh_b[idx] = (ri < r_len)
                    ? static_cast<float>(rk_base[size_t(r_base + ri) * size_t(qk_t_stride) + kb + dl])
                    : 0.0f;
              }
              for (int idx = int(tid); idx < MAX_N * 32; idx += kThreads) {
                int ti = idx >> 5;
                int dl = idx & 31;
                sh_a[idx] = (ti < N)
                    ? static_cast<float>(k_base[size_t(ti) * size_t(qk_t_stride) + kb + dl])
                    : 0.0f;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (int(sg) < kNb) {
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 8) {
                  simdgroup_matrix<float, 8, 8> mk, mr;
                  simdgroup_load(mk, &sh_a[sg * 8 * 32 + kk], 32);
                  simdgroup_load(mr, &sh_b[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                  simdgroup_multiply_accumulate(acc_kr_0, mk, mr, acc_kr_0);
                  if (r_len > 8) {
                    simdgroup_load(mr, &sh_b[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_kr_1, mk, mr, acc_kr_1);
                  }
                  if (r_len > 16) {
                    simdgroup_load(mr, &sh_b[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_kr_2, mk, mr, acc_kr_2);
                  }
                  if (r_len > 24) {
                    simdgroup_load(mr, &sh_b[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_kr_3, mk, mr, acc_kr_3);
                  }
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              for (int idx = int(tid); idx < MAX_N * 32; idx += kThreads) {
                int ti = idx >> 5;
                int dl = idx & 31;
                sh_a[idx] = (ti < N)
                    ? static_cast<float>(q_base[size_t(ti) * size_t(qk_t_stride) + kb + dl])
                    : 0.0f;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (int(sg) < kNb) {
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 8) {
                  simdgroup_matrix<float, 8, 8> mq, mr;
                  simdgroup_load(mq, &sh_a[sg * 8 * 32 + kk], 32);
                  simdgroup_load(mr, &sh_b[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                  simdgroup_multiply_accumulate(acc_qr_0, mq, mr, acc_qr_0);
                  if (r_len > 8) {
                    simdgroup_load(mr, &sh_b[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_qr_1, mq, mr, acc_qr_1);
                  }
                  if (r_len > 16) {
                    simdgroup_load(mr, &sh_b[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_qr_2, mq, mr, acc_qr_2);
                  }
                  if (r_len > 24) {
                    simdgroup_load(mr, &sh_b[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_qr_3, mq, mr, acc_qr_3);
                  }
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (int(sg) < kNb) {
              simdgroup_store(acc_kr_0, &sh_a[sg * 8 * 32 + 0], 32);
              simdgroup_store(acc_kr_1, &sh_a[sg * 8 * 32 + 8], 32);
              simdgroup_store(acc_kr_2, &sh_a[sg * 8 * 32 + 16], 32);
              simdgroup_store(acc_kr_3, &sh_a[sg * 8 * 32 + 24], 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = int(tid); idx < MAX_N * 32; idx += kThreads) {
              int ti = idx >> 5;
              int rl = idx & 31;
              if (ti < N && rl < r_len) {
                g_kr_out[size_t(ti) * size_t(M_cap) + size_t(r_base + rl)] = sh_a[idx];
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(sg) < kNb) {
              simdgroup_store(acc_qr_0, &sh_a[sg * 8 * 32 + 0], 32);
              simdgroup_store(acc_qr_1, &sh_a[sg * 8 * 32 + 8], 32);
              simdgroup_store(acc_qr_2, &sh_a[sg * 8 * 32 + 16], 32);
              simdgroup_store(acc_qr_3, &sh_a[sg * 8 * 32 + 24], 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = int(tid); idx < MAX_N * 32; idx += kThreads) {
              int ti = idx >> 5;
              int rl = idx & 31;
              if (ti < N && rl < r_len) {
                g_qr_out[size_t(ti) * size_t(M_cap) + size_t(r_base + rl)] = sh_a[idx];
              }
            }
            if (r_base + 32 < m_ring) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
          }
        }
        """
        if has_ring
        else ""
    )

    source = f"""
        static_assert(MAX_N == 8 || MAX_N == 16 || MAX_N == 32, "MAX_N must be 8, 16, or 32");
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kThreads = 128;
        constexpr int kNb = MAX_N / 8;
        constexpr int kRatio = Hv / Hk;

        int N = int(N_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint n_hk = thread_position_in_grid.z;
        uint b_idx = n_hk / Hk;
        uint hk_idx = n_hk % Hk;

        threadgroup float sh_a[MAX_N * 32];
        threadgroup float sh_b[{sh_b_rows} * 32];
        threadgroup float sh_m[MAX_N * MAX_N];
        threadgroup int sh_parent[MAX_N];
        threadgroup uint sh_anc_mask[MAX_N];
        threadgroup float sh_g[MAX_N];
        threadgroup float sh_beta[MAX_N];
        threadgroup float sh_gamma_root[MAX_N];
        {ring_decl}

        int qk_t_stride = Hk * Dk;
        auto q_base = q + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto k_base = k + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto p_base = parent_ids + size_t(b_idx) * size_t(N);
        {ring_init}

        if (int(tid) < MAX_N) {{
          sh_parent[tid] = (int(tid) < N) ? int(p_base[tid]) : -1;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
          for (int t = 0; t < N; ++t) {{
            int pt = sh_parent[t];
            if (pt < -1 || pt >= t) {{
              pt = -1;
              sh_parent[t] = -1;
            }}
            sh_anc_mask[t] = (pt < 0) ? (1u << uint(t)) : (sh_anc_mask[pt] | (1u << uint(t)));
          }}
          for (int t = N; t < MAX_N; ++t) {{
            sh_parent[t] = -1;
            sh_anc_mask[t] = 0u;
          }}
        }}

        // 1. Compute KK^T and QK^T ONCE per (b, hk) via zero-spill simdgroup_matrix<float, 8, 8>.
        if constexpr (MAX_N == 32) {{
          simdgroup_matrix<float, 8, 8> acc_kk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_kk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_kk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_kk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_qk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_qk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_qk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_qk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          for (int kb = 0; kb < Dk; kb += 32) {{
            for (int idx = int(tid); idx < 32 * 32; idx += kThreads) {{
              int ti = idx >> 5;
              int dl = idx & 31;
              if (ti < N) {{
                sh_a[idx] = static_cast<float>(q_base[size_t(ti) * size_t(qk_t_stride) + kb + dl]);
                sh_b[idx] = static_cast<float>(k_base[size_t(ti) * size_t(qk_t_stride) + kb + dl]);
              }} else {{
                sh_a[idx] = 0.0f;
                sh_b[idx] = 0.0f;
              }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {{
              simdgroup_matrix<float, 8, 8> mq, mk, mkt;
              simdgroup_load(mq, &sh_a[sg * 8 * 32 + kk], 32);
              simdgroup_load(mk, &sh_b[sg * 8 * 32 + kk], 32);
              simdgroup_load(mkt, &sh_b[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_kk_0, mk, mkt, acc_kk_0);
              simdgroup_multiply_accumulate(acc_qk_0, mq, mkt, acc_qk_0);
              simdgroup_load(mkt, &sh_b[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_kk_1, mk, mkt, acc_kk_1);
              simdgroup_multiply_accumulate(acc_qk_1, mq, mkt, acc_qk_1);
              simdgroup_load(mkt, &sh_b[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_kk_2, mk, mkt, acc_kk_2);
              simdgroup_multiply_accumulate(acc_qk_2, mq, mkt, acc_qk_2);
              simdgroup_load(mkt, &sh_b[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_kk_3, mk, mkt, acc_kk_3);
              simdgroup_multiply_accumulate(acc_qk_3, mq, mkt, acc_qk_3);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
          simdgroup_store(acc_kk_0, &sh_a[sg * 8 * 32 + 0], 32);
          simdgroup_store(acc_kk_1, &sh_a[sg * 8 * 32 + 8], 32);
          simdgroup_store(acc_kk_2, &sh_a[sg * 8 * 32 + 16], 32);
          simdgroup_store(acc_kk_3, &sh_a[sg * 8 * 32 + 24], 32);
          simdgroup_store(acc_qk_0, &sh_b[sg * 8 * 32 + 0], 32);
          simdgroup_store(acc_qk_1, &sh_b[sg * 8 * 32 + 8], 32);
          simdgroup_store(acc_qk_2, &sh_b[sg * 8 * 32 + 16], 32);
          simdgroup_store(acc_qk_3, &sh_b[sg * 8 * 32 + 24], 32);
        }} else if constexpr (MAX_N == 16) {{
          simdgroup_matrix<float, 8, 8> acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_matrix<float, 8, 8> acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          bool is_qk = (sg >= 2u);
          uint sg_r = sg & 1u;
          for (int kb = 0; kb < Dk; kb += 32) {{
            for (int idx = int(tid); idx < 16 * 32; idx += kThreads) {{
              int ti = idx >> 5;
              int dl = idx & 31;
              if (ti < N) {{
                sh_a[idx] = static_cast<float>(q_base[size_t(ti) * size_t(qk_t_stride) + kb + dl]);
                sh_b[idx] = static_cast<float>(k_base[size_t(ti) * size_t(qk_t_stride) + kb + dl]);
              }} else {{
                sh_a[idx] = 0.0f;
                sh_b[idx] = 0.0f;
              }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {{
              simdgroup_matrix<float, 8, 8> ml, mkt;
              if (is_qk) {{
                simdgroup_load(ml, &sh_a[sg_r * 8 * 32 + kk], 32);
              }} else {{
                simdgroup_load(ml, &sh_b[sg_r * 8 * 32 + kk], 32);
              }}
              simdgroup_load(mkt, &sh_b[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_0, ml, mkt, acc_0);
              simdgroup_load(mkt, &sh_b[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_1, ml, mkt, acc_1);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
          if (is_qk) {{
            simdgroup_store(acc_0, &sh_b[sg_r * 8 * 16 + 0], 16);
            simdgroup_store(acc_1, &sh_b[sg_r * 8 * 16 + 8], 16);
          }} else {{
            simdgroup_store(acc_0, &sh_a[sg_r * 8 * 16 + 0], 16);
            simdgroup_store(acc_1, &sh_a[sg_r * 8 * 16 + 8], 16);
          }}
        }} else {{
          simdgroup_matrix<float, 8, 8> acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          for (int kb = 0; kb < Dk; kb += 32) {{
            for (int idx = int(tid); idx < 8 * 32; idx += kThreads) {{
              int ti = idx >> 5;
              int dl = idx & 31;
              if (ti < N) {{
                sh_a[idx] = static_cast<float>(q_base[size_t(ti) * size_t(qk_t_stride) + kb + dl]);
                sh_b[idx] = static_cast<float>(k_base[size_t(ti) * size_t(qk_t_stride) + kb + dl]);
              }} else {{
                sh_a[idx] = 0.0f;
                sh_b[idx] = 0.0f;
              }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 2u) {{
              #pragma unroll
              for (int kk = 0; kk < 32; kk += 8) {{
                simdgroup_matrix<float, 8, 8> ml, mkt;
                if (sg == 1u) {{
                  simdgroup_load(ml, &sh_a[kk], 32);
                }} else {{
                  simdgroup_load(ml, &sh_b[kk], 32);
                }}
                simdgroup_load(mkt, &sh_b[kk], 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_0, ml, mkt, acc_0);
              }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
          if (sg == 0u) {{
            simdgroup_store(acc_0, &sh_a[0], 8);
          }} else if (sg == 1u) {{
            simdgroup_store(acc_0, &sh_b[0], 8);
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. For each value head sharing hk: O(N^2) division-free multiplicative DP + M^{-1} inversion.
        for (int sub = 0; sub < kRatio; ++sub) {{
          uint hv_idx = hk_idx * kRatio + uint(sub);
          uint hv_flat = b_idx * Hv + hv_idx;
          auto g_base = g + size_t(b_idx) * size_t(N) * Hv + hv_idx;
          static_assert(sizeof(*g_base) == sizeof(float), "g must stay FP32 float");
          auto b_base = beta + size_t(b_idx) * size_t(N) * Hv + hv_idx;

          if (int(tid) < MAX_N) {{
            sh_g[tid] = (int(tid) < N) ? g_base[size_t(tid) * Hv] : 0.0f;
            sh_beta[tid] = (int(tid) < N) ? static_cast<float>(b_base[size_t(tid) * Hv]) : 0.0f;
          }}
          {ring_hv_decay}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          // Division-free multiplicative O(N^2) topological DP (zero P_i/P_j, zero log/exp, exact g=0.0).
          // Each lane `i < MAX_N` only reads `sh_m[pt * MAX_N + i]` written by the SAME lane at `pt < t`
          // (and `lane == 0` only reads `sh_gamma_root[pt]` written by itself), so no intra-loop barrier is needed.
          if (sg == 0u) {{
            for (int t = 0; t < N; ++t) {{
              int pt = sh_parent[t];
              float gt = sh_g[t];
              if (int(lane) < MAX_N) {{
                float val;
                if (int(lane) == t) {{
                  val = 1.0f;
                }} else if (pt >= 0 && ((sh_anc_mask[pt] & (1u << lane)) != 0u)) {{
                  val = sh_m[pt * MAX_N + int(lane)] * gt;
                }} else {{
                  val = 0.0f;
                }}
                sh_m[t * MAX_N + int(lane)] = val;
              }}
              if (lane == 0u) {{
                sh_gamma_root[t] = (pt < 0) ? gt : (sh_gamma_root[pt] * gt);
              }}
            }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          auto ab_out_ptr = out_Ab + size_t(hv_flat) * size_t(MAX_N * MAX_N);
          auto qkg_out_ptr = out_QK_g + size_t(hv_flat) * size_t(MAX_N * MAX_N);

          for (int idx = int(tid); idx < MAX_N * MAX_N; idx += kThreads) {{
            int t = idx / MAX_N;
            int i = idx - t * MAX_N;
            if (t < N && i < N) {{
              uint mask_t = sh_anc_mask[t];
              bool is_anc = (i <= t) && ((mask_t & (1u << uint(i))) != 0u);
              float gam = sh_m[idx];
              qkg_out_ptr[idx] = is_anc ? (gam * sh_b[idx]) : 0.0f;
              if (t == i) {{
                sh_m[idx] = 1.0f;
              }} else if (i < t && is_anc) {{
                sh_m[idx] = sh_beta[t] * gam * sh_a[idx];
              }} else {{
                sh_m[idx] = 0.0f;
              }}
            }} else {{
              qkg_out_ptr[idx] = 0.0f;
              sh_m[idx] = (t == i) ? 1.0f : 0.0f;
            }}
          }}
          {head_write}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          // 4-SG load-balanced zero-spill unit lower-triangular inversion Ab = M^{-1} * diag(beta).
          constexpr int kPairs = MAX_N / 8;
          for (int p = 0; p < kPairs; ++p) {{
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {{
              int row = (hi == 0) ? (int(sg) * kPairs + p) : (MAX_N - 1 - (int(sg) * kPairs + p));
              if (row < N) {{
                float r = (int(lane) == row) ? 1.0f : 0.0f;
                for (int m = row; m >= 1; --m) {{
                  float am = simd_broadcast(r, ushort(m));
                  if (int(lane) < m) {{
                    r = metal::fma(-am, sh_m[m * MAX_N + int(lane)], r);
                  }}
                }}
                if (int(lane) < MAX_N) {{
                  ab_out_ptr[row * MAX_N + int(lane)] = (int(lane) <= row) ? (r * sh_beta[lane]) : 0.0f;
                }}
              }} else if (int(lane) < MAX_N) {{
                ab_out_ptr[row * MAX_N + int(lane)] = 0.0f;
              }}
            }}
          }}
          if (sub + 1 < kRatio) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
        }}

        {ring_gram_block}
    """
    return mx.fast.metal_kernel(  # guard: allow-fp32
        name=f"fast_gdn_tree_wy_prep{'_ring' if has_ring else ''}",
        input_names=input_names,
        output_names=output_names,
        header=_GDN_TREE_WY_HEADER,
        source=source,
    )


@lru_cache(maxsize=24)
def _get_gdn_tree_wy_verify_kernel(*, state: str, has_state: bool, has_ring: bool):
    """Build hoisted-Gram read-only Forward Tree-WY Metal kernel (`<= 8,704 B` TG-SRAM, `0 B` spill).

    Consumes precomputed `(in_Ab, in_QK_g, in_head)` (and optional ring `(in_u, in_w, in_tail, in_chunk_decay)`)
    from `_get_gdn_tree_wy_prep_kernel`, streaming `32x32` tiles of read-only `S_0` via `simdgroup_matrix`
    with `TG_DV=32` (4 Dv-tiles vs 8), `0 B` stack spill, and overloaded `device`/`constant` state loads.
    """
    if not mx.metal.is_available():
        return None

    if has_state:
        if state == "dense":
            state_inputs = ["state_in"]
            s0_tile_load = """
              auto st_in_ptr = state_in + size_t(n) * size_t(Dv) * size_t(Dk);
              for (int v_idx = int(tid); v_idx < 32 * 8; v_idx += kThreads) {
                int dvl = v_idx >> 3;
                int dkl4 = (v_idx & 7) << 2;
                int gdv = dv_base + dvl;
                float4 v4 = (gdv < Dv)
                    ? _gdn_load_f4(st_in_ptr + size_t(gdv) * size_t(Dk) + kb + dkl4)
                    : float4(0.0f);
                sh_s[dvl * 32 + dkl4 + 0] = v4.x;
                sh_s[dvl * 32 + dkl4 + 1] = v4.y;
                sh_s[dvl * 32 + dkl4 + 2] = v4.z;
                sh_s[dvl * 32 + dkl4 + 3] = v4.w;
              }
            """
        elif state in ("i8", "i8_ef4"):
            ef4 = state == "i8_ef4"
            state_inputs = ["state_codes_in", "state_scales_in"] + (["state_ef_in"] if ef4 else [])
            if ef4:
                deq_body = f"""
                    constexpr float kEfStep = {_EF4_STEP:.9g}f;
                    ushort ef_u = state_ef_in[row_off * size_t(kQuads * 8) + size_t(pb * 8 + lane4)];
                    int e0 = int(ef_u & 0xFu);
                    int e1 = int((ef_u >> 4) & 0xFu);
                    int e2 = int((ef_u >> 8) & 0xFu);
                    int e3 = int((ef_u >> 12) & 0xFu);
                    float4 r4 = float4(
                        e0 ? float(e0 - 8) : 0.0f,
                        e1 ? float(e1 - 8) : 0.0f,
                        e2 ? float(e2 - 8) : 0.0f,
                        e3 ? float(e3 - 8) : 0.0f);
                    vec<int8_t, 4> ci = _gdn_load_i8x4(rc);
                    float4 c4 = float4(float(ci.x), float(ci.y), float(ci.z), float(ci.w));
                    v4 = (c4 + r4 * kEfStep) * sc;
                """
            else:
                deq_body = """
                    vec<int8_t, 4> ci = _gdn_load_i8x4(rc);
                    v4 = float4(float(ci.x), float(ci.y), float(ci.z), float(ci.w)) * sc;
                """
            s0_tile_load = f"""
              int pb = kb >> 5;
              for (int v_idx = int(tid); v_idx < 32 * 8; v_idx += kThreads) {{
                int dvl = v_idx >> 3;
                int lane4 = v_idx & 7;
                int dkl4 = lane4 << 2;
                int gdv = dv_base + dvl;
                float4 v4 = float4(0.0f);
                if (gdv < Dv) {{
                  size_t row_off = size_t(n) * size_t(Dv) + size_t(gdv);
                  bfloat sc_bf = state_scales_in[row_off * size_t(kQuads) + size_t(pb)];
                  ushort sc_bits = as_type<ushort>(sc_bf);
                  if ((sc_bits & 0x7f80u) < 0x7f80u) {{
                    float sc = float(sc_bf);
                    auto rc = state_codes_in + row_off * size_t(Dk) + size_t(kb + dkl4);
                    {deq_body}
                  }} else {{
                    v4 = float4(as_type<float>(0x7fc00000u));
                  }}
                }}
                sh_s[dvl * 32 + dkl4 + 0] = v4.x;
                sh_s[dvl * 32 + dkl4 + 1] = v4.y;
                sh_s[dvl * 32 + dkl4 + 2] = v4.z;
                sh_s[dvl * 32 + dkl4 + 3] = v4.w;
              }}
            """
        else:
            raise ValueError(f"Unknown GDN kernel state layout {state!r}")
    else:
        state_inputs = []
        s0_tile_load = ""

    input_names = ["q", "k", "v", "in_Ab", "in_QK_g", "in_head", *state_inputs]
    if has_ring:
        input_names.extend(
            ["in_u", "in_w", "in_tail", "in_chunk_decay", "ring_v_tilde", "ring_lens", "M_cap_arr"]
        )
    input_names.append("N_arr")
    output_names = ["y", "v_tilde"]

    s0_phase_block = (
        f"""
        auto head_base = in_head + size_t(n) * MAX_N;
        for (int kb = 0; kb < Dk; kb += 32) {{
          {s0_tile_load}
          for (int idx = int(tid); idx < MAX_N * 32; idx += kThreads) {{
            int ti = idx >> 5;
            int dl = idx & 31;
            if (ti < N) {{
              float gs0 = head_base[ti];
              size_t qk_off = size_t(ti) * size_t(total_qk_stride) + kb + dl;
              sh_k[idx] = static_cast<float>(k_base[qk_off]) * gs0;
              sh_q[idx] = static_cast<float>(q_base[qk_off]) * gs0;
            }} else {{
              sh_k[idx] = 0.0f;
              sh_q[idx] = 0.0f;
            }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            simdgroup_matrix<float, 8, 8> ms, mkt, mqt;
            simdgroup_load(ms, &sh_s[sg * 8 * 32 + kk], 32);
            simdgroup_load(mkt, &sh_k[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
            simdgroup_load(mqt, &sh_q[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_0, ms, mkt, acc_sk_0);
            simdgroup_multiply_accumulate(acc_sq_0, ms, mqt, acc_sq_0);
            if constexpr (MAX_N >= 16) {{
              simdgroup_load(mkt, &sh_k[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_load(mqt, &sh_q[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_sk_1, ms, mkt, acc_sk_1);
              simdgroup_multiply_accumulate(acc_sq_1, ms, mqt, acc_sq_1);
            }}
            if constexpr (MAX_N >= 32) {{
              simdgroup_load(mkt, &sh_k[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_load(mqt, &sh_q[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_sk_2, ms, mkt, acc_sk_2);
              simdgroup_multiply_accumulate(acc_sq_2, ms, mqt, acc_sq_2);
              simdgroup_load(mkt, &sh_k[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_load(mqt, &sh_q[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_sk_3, ms, mkt, acc_sk_3);
              simdgroup_multiply_accumulate(acc_sq_3, ms, mqt, acc_sq_3);
            }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        """
        if has_state
        else ""
    )

    ring_phase_block = (
        """
        int M_cap = int(M_cap_arr[0]);
        int m_ring = min(max(int(ring_lens[b_idx]), 0), min(M_cap, 64));
        if (m_ring > 0) {
          size_t hk_flat = size_t(b_idx) * Hk + hk_idx;
          auto g_kr_base = in_u + hk_flat * size_t(MAX_N) * size_t(M_cap);
          auto g_qr_base = in_w + hk_flat * size_t(MAX_N) * size_t(M_cap);
          auto tail_base = in_tail + size_t(n) * MAX_N;
          auto g2e_base = in_chunk_decay + size_t(n) * size_t(M_cap);
          auto rv_base = ring_v_tilde + (size_t(b_idx) * size_t(M_cap) * Hv + hv_idx) * Dv;
          for (int r_base = 0; r_base < m_ring; r_base += 32) {
            int r_len = min(32, m_ring - r_base);
            for (int idx = int(tid); idx < 32 * 32; idx += kThreads) {
              int dvl = idx >> 5;
              int rl = idx & 31;
              int gdv = dv_base + dvl;
              sh_s[idx] = (rl < r_len && gdv < Dv)
                  ? (rv_base[size_t(r_base + rl) * size_t(total_vy_stride) + gdv] * g2e_base[r_base + rl])
                  : 0.0f;
            }
            for (int idx = int(tid); idx < MAX_N * 32; idx += kThreads) {
              int ti = idx >> 5;
              int rl = idx & 31;
              if (ti < N && rl < r_len) {
                float gr = tail_base[ti];
                size_t g_off = size_t(ti) * size_t(M_cap) + size_t(r_base + rl);
                sh_k[idx] = g_kr_base[g_off] * gr;
                sh_q[idx] = g_qr_base[g_off] * gr;
              } else {
                sh_k[idx] = 0.0f;
                sh_q[idx] = 0.0f;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < r_len; kk += 8) {
              simdgroup_matrix<float, 8, 8> mrv, mkt, mqt;
              simdgroup_load(mrv, &sh_s[sg * 8 * 32 + kk], 32);
              simdgroup_load(mkt, &sh_k[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_load(mqt, &sh_q[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_sk_0, mrv, mkt, acc_sk_0);
              simdgroup_multiply_accumulate(acc_sq_0, mrv, mqt, acc_sq_0);
              if constexpr (MAX_N >= 16) {
                simdgroup_load(mkt, &sh_k[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                simdgroup_load(mqt, &sh_q[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_sk_1, mrv, mkt, acc_sk_1);
                simdgroup_multiply_accumulate(acc_sq_1, mrv, mqt, acc_sq_1);
              }
              if constexpr (MAX_N >= 32) {
                simdgroup_load(mkt, &sh_k[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                simdgroup_load(mqt, &sh_q[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_sk_2, mrv, mkt, acc_sk_2);
                simdgroup_multiply_accumulate(acc_sq_2, mrv, mqt, acc_sq_2);
                simdgroup_load(mkt, &sh_k[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                simdgroup_load(mqt, &sh_q[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_sk_3, mrv, mkt, acc_sk_3);
                simdgroup_multiply_accumulate(acc_sq_3, mrv, mqt, acc_sq_3);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
        """
        if has_ring
        else ""
    )

    if has_state or has_ring:
        rhs_setup_block = """
        simdgroup_store(acc_sk_0, &sh_k[sg * 8 * MAX_N + 0], MAX_N);
        if constexpr (MAX_N >= 16) {
          simdgroup_store(acc_sk_1, &sh_k[sg * 8 * MAX_N + 8], MAX_N);
        }
        if constexpr (MAX_N >= 32) {
          simdgroup_store(acc_sk_2, &sh_k[sg * 8 * MAX_N + 16], MAX_N);
          simdgroup_store(acc_sk_3, &sh_k[sg * 8 * MAX_N + 24], MAX_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 32 * MAX_N; idx += kThreads) {
          int dvl = idx / MAX_N;
          int ti = idx - dvl * MAX_N;
          int gdv = dv_base + dvl;
          if (ti < N && gdv < Dv) {
            float vv = static_cast<float>(v_base[size_t(ti) * size_t(total_vy_stride) + gdv]);
            sh_k[idx] = vv - sh_k[idx];
          } else {
            sh_k[idx] = 0.0f;
          }
        }
        """
    else:
        rhs_setup_block = """
        for (int idx = int(tid); idx < 32 * MAX_N; idx += kThreads) {
          int dvl = idx / MAX_N;
          int ti = idx - dvl * MAX_N;
          int gdv = dv_base + dvl;
          sh_k[idx] = (ti < N && gdv < Dv)
              ? static_cast<float>(v_base[size_t(ti) * size_t(total_vy_stride) + gdv])
              : 0.0f;
        }
        """

    kname = (
        f"fast_gdn_tree_wy_verify{_STATE_KERNEL_SUFFIX[state]}"
        f"{'_st' if has_state else '_nost'}"
        f"{'_ring' if has_ring else ''}"
    )

    source = f"""
        static_assert(MAX_N == 8 || MAX_N == 16 || MAX_N == 32, "MAX_N must be 8, 16, or 32");
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kThreads = 128;
        constexpr int kQuads = Dk / 32;

        int N = int(N_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);
        int dv_base = int(row_tile) * 32;

        threadgroup float sh_s[32 * 32];
        threadgroup float sh_k[32 * MAX_N];
        threadgroup float sh_q[MAX_N * 32];

        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        auto q_base = q + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto k_base = k + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto v_base = v + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto y_base = y + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto vt_base = v_tilde + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto ab_base = in_Ab + size_t(n) * size_t(MAX_N * MAX_N);
        auto qkg_base = in_QK_g + size_t(n) * size_t(MAX_N * MAX_N);

        simdgroup_matrix<float, 8, 8> acc_sk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sq_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sq_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sq_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sq_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        {s0_phase_block}
        {ring_phase_block}
        {rhs_setup_block}

        for (int idx = int(tid); idx < MAX_N * MAX_N; idx += kThreads) {{
          sh_s[idx] = ab_base[idx];
          sh_q[idx] = qkg_base[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: v_tilde = (V - kv_base) @ Ab^T (lower-triangular pruned MMA).
        acc_sk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if constexpr (MAX_N >= 16) {{
          acc_sk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        if constexpr (MAX_N >= 32) {{
          acc_sk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          acc_sk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        {{
          simdgroup_matrix<float, 8, 8> rm, abm;
          simdgroup_load(rm, &sh_k[sg * 8 * MAX_N + 0], MAX_N);
          simdgroup_load(abm, &sh_s[0 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_sk_0, rm, abm, acc_sk_0);
          if constexpr (MAX_N >= 16) {{
            simdgroup_load(abm, &sh_s[1 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_1, rm, abm, acc_sk_1);
          }}
          if constexpr (MAX_N >= 32) {{
            simdgroup_load(abm, &sh_s[2 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_2, rm, abm, acc_sk_2);
            simdgroup_load(abm, &sh_s[3 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_3, rm, abm, acc_sk_3);
          }}
        }}
        if constexpr (MAX_N >= 16) {{
          simdgroup_matrix<float, 8, 8> rm, abm;
          simdgroup_load(rm, &sh_k[sg * 8 * MAX_N + 8], MAX_N);
          simdgroup_load(abm, &sh_s[1 * 8 * MAX_N + 8], MAX_N, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_sk_1, rm, abm, acc_sk_1);
          if constexpr (MAX_N >= 32) {{
            simdgroup_load(abm, &sh_s[2 * 8 * MAX_N + 8], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_2, rm, abm, acc_sk_2);
            simdgroup_load(abm, &sh_s[3 * 8 * MAX_N + 8], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_3, rm, abm, acc_sk_3);
          }}
        }}
        if constexpr (MAX_N >= 32) {{
          {{
            simdgroup_matrix<float, 8, 8> rm, abm;
            simdgroup_load(rm, &sh_k[sg * 8 * MAX_N + 16], MAX_N);
            simdgroup_load(abm, &sh_s[2 * 8 * MAX_N + 16], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_2, rm, abm, acc_sk_2);
            simdgroup_load(abm, &sh_s[3 * 8 * MAX_N + 16], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_3, rm, abm, acc_sk_3);
          }}
          {{
            simdgroup_matrix<float, 8, 8> rm, abm;
            simdgroup_load(rm, &sh_k[sg * 8 * MAX_N + 24], MAX_N);
            simdgroup_load(abm, &sh_s[3 * 8 * MAX_N + 24], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk_3, rm, abm, acc_sk_3);
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(acc_sk_0, &sh_k[sg * 8 * MAX_N + 0], MAX_N);
        if constexpr (MAX_N >= 16) {{
          simdgroup_store(acc_sk_1, &sh_k[sg * 8 * MAX_N + 8], MAX_N);
        }}
        if constexpr (MAX_N >= 32) {{
          simdgroup_store(acc_sk_2, &sh_k[sg * 8 * MAX_N + 16], MAX_N);
          simdgroup_store(acc_sk_3, &sh_k[sg * 8 * MAX_N + 24], MAX_N);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 32 * MAX_N; idx += kThreads) {{
          int ti = idx >> 5;
          int dvl = idx & 31;
          int gdv = dv_base + dvl;
          if (ti < N && gdv < Dv) {{
            vt_base[size_t(ti) * size_t(total_vy_stride) + gdv] = sh_k[dvl * MAX_N + ti];
          }}
        }}

        // Phase 4: y = out_base + v_tilde @ QKG^T (QKG already staged in sh_q!).
        {{
          simdgroup_matrix<float, 8, 8> dm, qm;
          simdgroup_load(dm, &sh_k[sg * 8 * MAX_N + 0], MAX_N);
          simdgroup_load(qm, &sh_q[0 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_sq_0, dm, qm, acc_sq_0);
          if constexpr (MAX_N >= 16) {{
            simdgroup_load(qm, &sh_q[1 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_1, dm, qm, acc_sq_1);
          }}
          if constexpr (MAX_N >= 32) {{
            simdgroup_load(qm, &sh_q[2 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_2, dm, qm, acc_sq_2);
            simdgroup_load(qm, &sh_q[3 * 8 * MAX_N + 0], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_3, dm, qm, acc_sq_3);
          }}
        }}
        if constexpr (MAX_N >= 16) {{
          simdgroup_matrix<float, 8, 8> dm, qm;
          simdgroup_load(dm, &sh_k[sg * 8 * MAX_N + 8], MAX_N);
          simdgroup_load(qm, &sh_q[1 * 8 * MAX_N + 8], MAX_N, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_sq_1, dm, qm, acc_sq_1);
          if constexpr (MAX_N >= 32) {{
            simdgroup_load(qm, &sh_q[2 * 8 * MAX_N + 8], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_2, dm, qm, acc_sq_2);
            simdgroup_load(qm, &sh_q[3 * 8 * MAX_N + 8], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_3, dm, qm, acc_sq_3);
          }}
        }}
        if constexpr (MAX_N >= 32) {{
          {{
            simdgroup_matrix<float, 8, 8> dm, qm;
            simdgroup_load(dm, &sh_k[sg * 8 * MAX_N + 16], MAX_N);
            simdgroup_load(qm, &sh_q[2 * 8 * MAX_N + 16], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_2, dm, qm, acc_sq_2);
            simdgroup_load(qm, &sh_q[3 * 8 * MAX_N + 16], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_3, dm, qm, acc_sq_3);
          }}
          {{
            simdgroup_matrix<float, 8, 8> dm, qm;
            simdgroup_load(dm, &sh_k[sg * 8 * MAX_N + 24], MAX_N);
            simdgroup_load(qm, &sh_q[3 * 8 * MAX_N + 24], MAX_N, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sq_3, dm, qm, acc_sq_3);
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(acc_sq_0, &sh_k[sg * 8 * MAX_N + 0], MAX_N);
        if constexpr (MAX_N >= 16) {{
          simdgroup_store(acc_sq_1, &sh_k[sg * 8 * MAX_N + 8], MAX_N);
        }}
        if constexpr (MAX_N >= 32) {{
          simdgroup_store(acc_sq_2, &sh_k[sg * 8 * MAX_N + 16], MAX_N);
          simdgroup_store(acc_sq_3, &sh_k[sg * 8 * MAX_N + 24], MAX_N);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 32 * MAX_N; idx += kThreads) {{
          int ti = idx >> 5;
          int dvl = idx & 31;
          int gdv = dv_base + dvl;
          if (ti < N && gdv < Dv) {{
            y_base[size_t(ti) * size_t(total_vy_stride) + gdv] = static_cast<InT>(sh_k[dvl * MAX_N + ti]);
          }}
        }}
    """
    return mx.fast.metal_kernel(  # guard: allow-fp32
        name=kname,
        input_names=input_names,
        output_names=output_names,
        header=_GDN_TREE_WY_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _get_gdn_tree_wy_verify_small8_kernel(*, state: str, has_state: bool):
    """Single-launch zero-spill `N <= 8, ring=0` Tree-WY kernel (`<= 7,840 B` TG-SRAM, bank-free stride-36)."""
    if not mx.metal.is_available():
        return None

    if has_state:
        if state == "dense":
            state_inputs = ["state_in"]
            s0_tile_load = """
              auto st_in_ptr = state_in + size_t(n) * size_t(Dv) * size_t(Dk);
              for (int v_idx = int(tid); v_idx < 32 * 8; v_idx += kThreads) {
                int dvl = v_idx >> 3;
                int dkl4 = (v_idx & 7) << 2;
                int gdv = dv_base + dvl;
                float4 v4 = (gdv < Dv)
                    ? _gdn_load_f4(st_in_ptr + size_t(gdv) * size_t(Dk) + kb + dkl4)
                    : float4(0.0f);
                sh_s[dvl * kS + dkl4 + 0] = v4.x;
                sh_s[dvl * kS + dkl4 + 1] = v4.y;
                sh_s[dvl * kS + dkl4 + 2] = v4.z;
                sh_s[dvl * kS + dkl4 + 3] = v4.w;
              }
            """
        elif state in ("i8", "i8_ef4"):
            ef4 = state == "i8_ef4"
            state_inputs = ["state_codes_in", "state_scales_in"] + (["state_ef_in"] if ef4 else [])
            if ef4:
                deq_body = f"""
                    constexpr float kEfStep = {_EF4_STEP:.9g}f;
                    ushort ef_u = state_ef_in[row_off * size_t(kQuads * 8) + size_t(pb * 8 + lane4)];
                    int e0 = int(ef_u & 0xFu);
                    int e1 = int((ef_u >> 4) & 0xFu);
                    int e2 = int((ef_u >> 8) & 0xFu);
                    int e3 = int((ef_u >> 12) & 0xFu);
                    float4 r4 = float4(
                        e0 ? float(e0 - 8) : 0.0f,
                        e1 ? float(e1 - 8) : 0.0f,
                        e2 ? float(e2 - 8) : 0.0f,
                        e3 ? float(e3 - 8) : 0.0f);
                    vec<int8_t, 4> ci = _gdn_load_i8x4(rc);
                    float4 c4 = float4(float(ci.x), float(ci.y), float(ci.z), float(ci.w));
                    v4 = (c4 + r4 * kEfStep) * sc;
                """
            else:
                deq_body = """
                    vec<int8_t, 4> ci = _gdn_load_i8x4(rc);
                    v4 = float4(float(ci.x), float(ci.y), float(ci.z), float(ci.w)) * sc;
                """
            s0_tile_load = f"""
              int pb = kb >> 5;
              for (int v_idx = int(tid); v_idx < 32 * 8; v_idx += kThreads) {{
                int dvl = v_idx >> 3;
                int lane4 = v_idx & 7;
                int dkl4 = lane4 << 2;
                int gdv = dv_base + dvl;
                float4 v4 = float4(0.0f);
                if (gdv < Dv) {{
                  size_t row_off = size_t(n) * size_t(Dv) + size_t(gdv);
                  bfloat sc_bf = state_scales_in[row_off * size_t(kQuads) + size_t(pb)];
                  ushort sc_bits = as_type<ushort>(sc_bf);
                  if ((sc_bits & 0x7f80u) < 0x7f80u) {{
                    float sc = float(sc_bf);
                    auto rc = state_codes_in + row_off * size_t(Dk) + size_t(kb + dkl4);
                    {deq_body}
                  }} else {{
                    v4 = float4(as_type<float>(0x7fc00000u));
                  }}
                }}
                sh_s[dvl * kS + dkl4 + 0] = v4.x;
                sh_s[dvl * kS + dkl4 + 1] = v4.y;
                sh_s[dvl * kS + dkl4 + 2] = v4.z;
                sh_s[dvl * kS + dkl4 + 3] = v4.w;
              }}
            """
        else:
            raise ValueError(f"Unknown GDN kernel state layout {state!r}")

        sh_s_decl = "threadgroup float sh_s[32 * kS];"
        acc_s0_decl = """
        simdgroup_matrix<float, 8, 8> acc_sk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_sq = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        """
        s0_mma_block = """
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<float, 8, 8> ms, mkt, mqt;
            simdgroup_load(ms, &sh_s[sg * 8 * kS + kk], kS);
            simdgroup_load(mkt, &sh_k[kk], kS, ulong2(0, 0), true);
            simdgroup_load(mqt, &sh_q[kk], kS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_sk, ms, mkt, acc_sk);
            simdgroup_multiply_accumulate(acc_sq, ms, mqt, acc_sq);
          }
        """
        s0_store_block = """
        simdgroup_store(acc_sk, &sh_k[sg * 8 * 8], 8);
        simdgroup_store(acc_sq, &sh_q[sg * 8 * 8], 8);
        """
        rhs_prep_block = """
        for (int idx = int(tid); idx < 32 * 8; idx += kThreads) {
          int dvl = idx >> 3;
          int ti = idx & 7;
          int gdv = dv_base + dvl;
          if (ti < N && gdv < Dv) {
            float gr = sh_gamma_root[ti];
            float vv = static_cast<float>(v_base[size_t(ti) * size_t(total_vy_stride) + gdv]);
            sh_k[idx] = vv - gr * sh_k[idx];
            sh_q[idx] = gr * sh_q[idx];
          } else {
            sh_k[idx] = 0.0f;
            sh_q[idx] = 0.0f;
          }
        }
        """
        acc_y_init = "simdgroup_load(acc_y, &sh_q[sg * 8 * 8], 8);"
    else:
        state_inputs = []
        s0_tile_load = ""
        sh_s_decl = "threadgroup float sh_s[32 * 8];"
        acc_s0_decl = ""
        s0_mma_block = ""
        s0_store_block = ""
        rhs_prep_block = """
        for (int idx = int(tid); idx < 32 * 8; idx += kThreads) {
          int dvl = idx >> 3;
          int ti = idx & 7;
          int gdv = dv_base + dvl;
          sh_k[idx] = (ti < N && gdv < Dv)
              ? static_cast<float>(v_base[size_t(ti) * size_t(total_vy_stride) + gdv])
              : 0.0f;
        }
        """
        acc_y_init = "acc_y = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"

    input_names = ["q", "k", "v", "g", "beta", "parent_ids", *state_inputs, "N_arr"]
    output_names = ["y", "v_tilde"]
    kname = f"fast_gdn_tree_wy_verify_s8{_STATE_KERNEL_SUFFIX[state]}{'_st' if has_state else '_nost'}"

    source = f"""
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kThreads = 128;
        constexpr int kQuads = Dk / 32;
        constexpr int kS = 36;

        int N = int(N_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);
        int dv_base = int(row_tile) * 32;

        {sh_s_decl}
        threadgroup float sh_k[8 * kS];
        threadgroup float sh_q[8 * kS];
        threadgroup float sh_ab[64];
        threadgroup float sh_qkg[64];
        threadgroup float sh_kk[64];
        threadgroup int sh_parent[8];
        threadgroup uint sh_anc_mask[8];
        threadgroup float sh_g[8];
        threadgroup float sh_beta[8];
        threadgroup float sh_gamma_root[8];

        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        auto q_base = q + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto k_base = k + (size_t(b_idx) * size_t(N) * Hk + hk_idx) * Dk;
        auto v_base = v + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto y_base = y + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto vt_base = v_tilde + (size_t(b_idx) * size_t(N) * Hv + hv_idx) * Dv;
        auto g_base = g + size_t(b_idx) * size_t(N) * Hv + hv_idx;
        static_assert(sizeof(*g_base) == sizeof(float), "g must stay FP32 float");
        auto b_base = beta + size_t(b_idx) * size_t(N) * Hv + hv_idx;
        auto p_base = parent_ids + size_t(b_idx) * size_t(N);

        if (int(tid) < 8) {{
          sh_parent[tid] = (int(tid) < N) ? int(p_base[tid]) : -1;
          sh_g[tid] = (int(tid) < N) ? g_base[size_t(tid) * Hv] : 0.0f;
          sh_beta[tid] = (int(tid) < N) ? static_cast<float>(b_base[size_t(tid) * Hv]) : 0.0f;
        }}

        {acc_s0_decl}
        simdgroup_matrix<float, 8, 8> acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // Single fused kb loop: K/Q + S_0 tile load -> S_0@K^T, S_0@Q^T, KK^T (SG0), QK^T (SG1), O(N^2) DP (SG2).
        for (int kb = 0; kb < Dk; kb += 32) {{
          {s0_tile_load}
          for (int idx = int(tid); idx < 8 * 32; idx += kThreads) {{
            int ti = idx >> 5;
            int dl = idx & 31;
            int dst = ti * kS + dl;
            if (ti < N) {{
              size_t src = size_t(ti) * size_t(total_qk_stride) + kb + dl;
              sh_k[dst] = static_cast<float>(k_base[src]);
              sh_q[dst] = static_cast<float>(q_base[src]);
            }} else {{
              sh_k[dst] = 0.0f;
              sh_q[dst] = 0.0f;
            }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          {s0_mma_block}
          if (sg == 0u) {{
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {{
              simdgroup_matrix<float, 8, 8> mk, mkt;
              simdgroup_load(mk, &sh_k[kk], kS);
              simdgroup_load(mkt, &sh_k[kk], kS, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_g, mk, mkt, acc_g);
            }}
          }} else if (sg == 1u) {{
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {{
              simdgroup_matrix<float, 8, 8> mq, mkt;
              simdgroup_load(mq, &sh_q[kk], kS);
              simdgroup_load(mkt, &sh_k[kk], kS, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc_g, mq, mkt, acc_g);
            }}
          }} else if (sg == 2u && kb == 0) {{
            if (lane == 0u) {{
              for (int t = 0; t < N; ++t) {{
                int pt = sh_parent[t];
                if (pt < -1 || pt >= t) {{
                  pt = -1;
                  sh_parent[t] = -1;
                }}
                sh_anc_mask[t] = (pt < 0) ? (1u << uint(t)) : (sh_anc_mask[pt] | (1u << uint(t)));
              }}
              for (int t = N; t < 8; ++t) {{
                sh_parent[t] = -1;
                sh_anc_mask[t] = 0u;
                sh_gamma_root[t] = 0.0f;
              }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Each lane `i < 8` only reads `sh_ab[pt * 8 + i]` written by itself at `pt < t` (0 intra-loop barriers).
            for (int t = 0; t < N; ++t) {{
              int pt = sh_parent[t];
              float gt = sh_g[t];
              if (int(lane) < 8) {{
                float val;
                if (int(lane) == t) {{
                  val = 1.0f;
                }} else if (pt >= 0 && ((sh_anc_mask[pt] & (1u << lane)) != 0u)) {{
                  val = sh_ab[pt * 8 + int(lane)] * gt;
                }} else {{
                  val = 0.0f;
                }}
                sh_ab[t * 8 + int(lane)] = val;
              }}
              if (lane == 0u) {{
                sh_gamma_root[t] = (pt < 0) ? gt : (sh_gamma_root[pt] * gt);
              }}
            }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (sg == 0u) {{
          simdgroup_store(acc_g, &sh_kk[0], 8);
        }} else if (sg == 1u) {{
          simdgroup_store(acc_g, &sh_qkg[0], 8);
        }}
        {s0_store_block}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) < 64) {{
          int t = int(tid) >> 3;
          int i = int(tid) & 7;
          if (t < N && i < N) {{
            bool is_anc = (i <= t) && ((sh_anc_mask[t] & (1u << uint(i))) != 0u);
            float gam = sh_ab[tid];
            sh_qkg[tid] = is_anc ? (gam * sh_qkg[tid]) : 0.0f;
            sh_ab[tid] = (t == i) ? 1.0f : ((i < t && is_anc) ? (sh_beta[t] * gam * sh_kk[tid]) : 0.0f);
          }} else {{
            sh_qkg[tid] = 0.0f;
            sh_ab[tid] = (t == i) ? 1.0f : 0.0f;
          }}
        }}
        {rhs_prep_block}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {{
          int row = (hi == 0) ? int(sg) : (7 - int(sg));
          if (row < N) {{
            float r = (int(lane) == row) ? 1.0f : 0.0f;
            for (int m = row; m >= 1; --m) {{
              float am = simd_broadcast(r, ushort(m));
              if (int(lane) < m) {{
                r = metal::fma(-am, sh_ab[m * 8 + int(lane)], r);
              }}
            }}
            if (int(lane) < 8) {{
              sh_kk[row * 8 + int(lane)] = (int(lane) <= row) ? (r * sh_beta[lane]) : 0.0f;
            }}
          }} else if (int(lane) < 8) {{
            sh_kk[row * 8 + int(lane)] = 0.0f;
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {{
          simdgroup_matrix<float, 8, 8> rm, abm;
          simdgroup_matrix<float, 8, 8> acc_vt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_load(rm, &sh_k[sg * 8 * 8], 8);
          simdgroup_load(abm, &sh_kk[0], 8, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_vt, rm, abm, acc_vt);
          simdgroup_store(acc_vt, &sh_s[sg * 8 * 8], 8);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {{
          simdgroup_matrix<float, 8, 8> dm, qm, acc_y;
          {acc_y_init}
          simdgroup_load(dm, &sh_s[sg * 8 * 8], 8);
          simdgroup_load(qm, &sh_qkg[0], 8, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_y, dm, qm, acc_y);
          simdgroup_store(acc_y, &sh_k[sg * 8 * 8], 8);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 32 * 8; idx += kThreads) {{
          int ti = idx >> 5;
          int dvl = idx & 31;
          int gdv = dv_base + dvl;
          if (ti < N && gdv < Dv) {{
            size_t out_off = size_t(ti) * size_t(total_vy_stride) + gdv;
            vt_base[out_off] = sh_s[dvl * 8 + ti];
            y_base[out_off] = static_cast<InT>(sh_k[dvl * 8 + ti]);
          }}
        }}
    """
    return mx.fast.metal_kernel(  # guard: allow-fp32
        name=kname,
        input_names=input_names,
        output_names=output_names,
        header=_GDN_TREE_WY_HEADER,
        source=source,
    )


@lru_cache(maxsize=12)
def _get_gdn_replay_flush_kernel(*, state: str, has_state: bool):
    """Build single-launch rank-L ReplaySSM FP32 flush kernel (`path_log_sum` suffix decay)."""
    if not mx.metal.is_available():
        return None

    state_load_block, state_store_block, state_inputs, state_outputs = _gdn_state_io(
        state, suffix="_in", row="size_t(n)"
    )
    if not has_state:
        state_load_block = """
        #pragma unroll
        for (int pb = 0; pb < kQuads; ++pb) {
          st[pb] = float4(0.0f);
        }
        """
        state_inputs = []

    input_names = ["k_ring", "v_tilde_ring", "log_g_ring", *state_inputs, "valid_lens", "L_arr"]
    kname = f"fast_gdn_replay_ssm_flush{_STATE_KERNEL_SUFFIX[state]}{'_st' if has_state else '_nost'}"

    if has_state:
        if state == "dense":
            zero_len_copy_block = """
        if (Lb == 0) {
          if (rdv < Dv) {
            auto rs = state_in + (size_t(n) * Dv + rdv) * Dk;
            auto ws = state_out + (size_t(n) * Dv + rdv) * Dk;
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {
              int d0 = pb * 32 + int(lane_in_row) * 4;
              ws[d0 + 0] = rs[d0 + 0];
              ws[d0 + 1] = rs[d0 + 1];
              ws[d0 + 2] = rs[d0 + 2];
              ws[d0 + 3] = rs[d0 + 3];
            }
          }
          return;
        }
        """
        else:
            ef4_copy_ptrs = (
                "\n            auto re = state_ef_in + (size_t(n) * Dv + rdv) * (kQuads * 8);"
                "\n            auto we = state_ef_out + (size_t(n) * Dv + rdv) * (kQuads * 8);"
                if state == "i8_ef4"
                else ""
            )
            ef4_copy_stmt = (
                "\n              we[pb * 8 + int(lane_in_row)] = re[pb * 8 + int(lane_in_row)];"
                if state == "i8_ef4"
                else ""
            )
            zero_len_copy_block = f"""
        if (Lb == 0) {{
          if (rdv < Dv) {{
            auto rc = state_codes_in + (size_t(n) * Dv + rdv) * Dk;
            auto wc = state_codes_out + (size_t(n) * Dv + rdv) * Dk;
            auto rs = state_scales_in + (size_t(n) * Dv + rdv) * kQuads;
            auto ws = state_scales_out + (size_t(n) * Dv + rdv) * kQuads;{ef4_copy_ptrs}
            #pragma unroll
            for (int pb = 0; pb < kQuads; ++pb) {{
              int d0 = pb * 32 + int(lane_in_row) * 4;
              wc[d0 + 0] = rc[d0 + 0];
              wc[d0 + 1] = rc[d0 + 1];
              wc[d0 + 2] = rc[d0 + 2];
              wc[d0 + 3] = rc[d0 + 3];
              if (lane_in_row == 0) {{
                ws[pb] = rs[pb];
              }}{ef4_copy_stmt}
            }}
          }}
          return;
        }}
        """
    else:
        zero_len_copy_block = ""

    source = f"""
        #pragma clang fp reassociate(off)
        constexpr int kThreads = 128;
        constexpr int kLanesPerRow = 8;
        constexpr int kSgs = kThreads / 32;
        constexpr int kRowsPerSg = 32 / kLanesPerRow;
        static_assert(Dk >= 32 && (Dk % 32) == 0, "Dk must be a positive multiple of 32");
        constexpr int kQuads = Dk / 32;
        static_assert(TG_DV == kSgs * kRowsPerSg, "TG_DV must equal 16");

        int L = int(L_arr[0]);
        uint tid = thread_position_in_threadgroup.x;
        uint row_tile = thread_position_in_grid.y;
        uint n = thread_position_in_grid.z;
        uint b_idx = n / Hv;
        uint hv_idx = n % Hv;
        uint hk_idx = hv_idx / (Hv / Hk);

        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row_in_sg = lane / kLanesPerRow;
        uint lane_in_row = lane & (kLanesPerRow - 1u);

        int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
        int rdv = int(row_tile) * TG_DV + ldv;
        int dv_tile_base = int(row_tile) * TG_DV;
        int total_qk_stride = Hk * Dk;
        int total_vy_stride = Hv * Dv;
        constexpr int kQkVecs = Dk / 4;

        int Lb = min(max(int(valid_lens[b_idx]), 0), L);
        {zero_len_copy_block}

        threadgroup InT sh_k[TILE_R * Dk];
        threadgroup float sh_v[TILE_R * TG_DV];
        threadgroup float sh_g2e[TILE_R];
        threadgroup float sh_suffix_acc;

        auto k_base = k_ring + (size_t(b_idx) * size_t(L) * Hk + hk_idx) * Dk;
        auto rv_base = v_tilde_ring + (size_t(b_idx) * size_t(L) * Hv + hv_idx) * Dv;
        auto lg_base = log_g_ring + size_t(b_idx) * size_t(L) * Hv + hv_idx;

        float4 st[kQuads];
        {state_load_block}

        if (Lb > 0) {{
          if (tid == 0) {{
            sh_suffix_acc = 0.0f;
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float4 upd[kQuads];
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {{
            upd[pb] = float4(0.0f);
          }}
          for (int r_end = Lb; r_end > 0; r_end -= TILE_R) {{
            int r_start = max(0, r_end - TILE_R);
            int tile_len = r_end - r_start;
            if (tid == 0) {{
              float acc_l = sh_suffix_acc;
              for (int r = r_end - 1; r >= r_start; --r) {{
                sh_g2e[r - r_start] = metal::precise::exp(acc_l);
                acc_l += lg_base[size_t(r) * Hv];
              }}
              sh_suffix_acc = acc_l;
            }}
            int total_k4 = tile_len * kQkVecs;
            for (int idx4 = int(tid); idx4 < total_k4; idx4 += kThreads) {{
              int tr = idx4 / kQkVecs;
              int d = (idx4 - tr * kQkVecs) * 4;
              size_t src_off = size_t(r_start + tr) * size_t(total_qk_stride) + d;
              int dst_off = tr * Dk + d;
              sh_k[dst_off + 0] = k_base[src_off + 0];
              sh_k[dst_off + 1] = k_base[src_off + 1];
              sh_k[dst_off + 2] = k_base[src_off + 2];
              sh_k[dst_off + 3] = k_base[src_off + 3];
            }}
            int total_v = tile_len * TG_DV;
            for (int idx = int(tid); idx < total_v; idx += kThreads) {{
              int tr = idx / TG_DV;
              int ldv_i = idx - tr * TG_DV;
              int grdv = dv_tile_base + ldv_i;
              sh_v[idx] = (grdv < Dv)
                  ? rv_base[size_t(r_start + tr) * size_t(total_vy_stride) + grdv]
                  : 0.0f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int tr = 0; tr < tile_len; ++tr) {{
              float vs = sh_v[tr * TG_DV + ldv] * sh_g2e[tr];
              const threadgroup InT* kr_ptr = sh_k + tr * Dk;
              #pragma unroll
              for (int pb = 0; pb < kQuads; ++pb) {{
                int d0 = pb * 32 + int(lane_in_row) * 4;
                float4 kv = float4(
                    static_cast<float>(kr_ptr[d0 + 0]),
                    static_cast<float>(kr_ptr[d0 + 1]),
                    static_cast<float>(kr_ptr[d0 + 2]),
                    static_cast<float>(kr_ptr[d0 + 3]));
                upd[pb] = metal::fma(kv, float4(vs), upd[pb]);
              }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
          float root_decay = metal::precise::exp(sh_suffix_acc);
          #pragma unroll
          for (int pb = 0; pb < kQuads; ++pb) {{
            st[pb] = metal::fma(st[pb], float4(root_decay), upd[pb]);
          }}
        }}

        {state_store_block}
    """
    return mx.fast.metal_kernel(  # guard: allow-fp32
        name=kname,
        input_names=input_names,
        output_names=state_outputs,
        header=_GDN_STATE_LOAD_HEADER if (state == "dense" and has_state) else "",
        source=source,
    )


def _compute_ring_suffix_path_log_sum(
    log_g_ring: mx.array,
    ring_lengths: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """Compute `(ring_root_decay [B, Hv], ring_gamma_to_end [B, Hv, M])` strictly via `path_log_sum`."""
    b_sz, m_len, hv = (int(d) for d in log_g_ring.shape)
    lg_f32 = log_g_ring if log_g_ring.dtype == mx.float32 else log_g_ring.astype(mx.float32)  # guard: allow-fp32
    if m_len == 0:
        return (
            mx.ones((b_sz, hv), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((b_sz, hv, 0), dtype=mx.float32),  # guard: allow-fp32
        )
    if ring_lengths is not None:
        r_idx = mx.arange(m_len, dtype=mx.int32)[None, :, None]
        valid = r_idx < ring_lengths[:, None, None]
        lg_eff = mx.where(valid, lg_f32, mx.zeros_like(lg_f32))
    else:
        lg_eff = lg_f32

    suffix_cols: list[mx.array] = [mx.zeros((b_sz, hv), dtype=mx.float32)] * m_len  # guard: allow-fp32
    acc_l = mx.zeros((b_sz, hv), dtype=mx.float32)  # guard: allow-fp32
    for r in range(m_len - 1, -1, -1):
        suffix_cols[r] = acc_l
        acc_l = acc_l + lg_eff[:, r, :]
    ring_root_decay = mx.exp(acc_l)
    ring_gamma_to_end = mx.exp(mx.stack(suffix_cols, axis=2))
    return ring_root_decay, ring_gamma_to_end


def _invert_unit_lower_tri(l_strict: mx.array) -> mx.array:
    """Invert unit lower-triangular `(I + L)` via recursive `O(log N)` block doubling (zero `mx.stack` loop)."""
    n_len = int(l_strict.shape[-1])
    if n_len <= 1:
        return mx.ones(l_strict.shape, dtype=mx.float32)  # guard: allow-fp32
    lead = l_strict.shape[:-2]
    p_len = 1
    while p_len < n_len:
        p_len <<= 1
    if p_len != n_len:
        pad = p_len - n_len
        l_pad = mx.pad(l_strict, [(0, 0)] * len(lead) + [(0, pad), (0, pad)])
    else:
        l_pad = l_strict

    inv_blk = mx.ones((*lead, p_len, 1, 1), dtype=mx.float32)  # guard: allow-fp32
    s = 1
    while s < p_len:
        nb = p_len // (2 * s)
        inv11 = inv_blk[..., 0::2, :, :]
        inv22 = inv_blk[..., 1::2, :, :]
        diag_idx = mx.arange(nb, dtype=mx.int32) * (nb + 1)
        l_view = mx.swapaxes(l_pad.reshape(*lead, nb, 2 * s, nb, 2 * s), -3, -2)
        l_diag = mx.take(l_view.reshape(*lead, nb * nb, 2 * s, 2 * s), diag_idx, axis=-3)
        l21 = l_diag[..., s:, :s]
        inv21 = -mx.matmul(inv22, mx.matmul(l21, inv11))
        zeros_12 = mx.zeros((*lead, nb, s, s), dtype=mx.float32)  # guard: allow-fp32
        top = mx.concatenate([inv11, zeros_12], axis=-1)
        bot = mx.concatenate([inv21, inv22], axis=-1)
        inv_blk = mx.concatenate([top, bot], axis=-2)
        s <<= 1
    inv_full = inv_blk.reshape(*lead, p_len, p_len)
    return inv_full if p_len == n_len else inv_full[..., :n_len, :n_len]


def _gdn_tree_wy_verify_fallback(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g_f32: mx.array,
    beta_f32: mx.array,
    state: mx.array | tuple[mx.array, ...] | None,
    p_ids: mx.array,
    *,
    ring_k: mx.array | None = None,
    ring_v_tilde: mx.array | None = None,
    ring_log_g: mx.array | None = None,
    ring_lengths: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX vectorized Forward Tree-WY (division-free multiplicative block inversion, zero `O(N^3)` `mx.stack`)."""
    b_sz, n_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype

    q_exp = mx.repeat(q, hv // hk, axis=2) if hv != hk else q
    k_exp = mx.repeat(k, hv // hk, axis=2) if hv != hk else k
    qf = mx.transpose(q_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, N, Dk]  # guard: allow-fp32
    kf = mx.transpose(k_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, N, Dk]  # guard: allow-fp32
    vf = mx.transpose(v.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, N, Dv]  # guard: allow-fp32
    bf = mx.transpose(beta_f32, (0, 2, 1))  # [B, Hv, N]
    gf = mx.transpose(g_f32, (0, 2, 1))  # [B, Hv, N]

    # Build 1-step parent adjacency P[b, t, j] = 1[0 <= p[b, t] < t and p[b, t] == j]
    # and compute exact division-free multiplicative Gamma_pair = (I - W)^{-1} via O(log N) block doubling.
    node_idx = mx.arange(n_len, dtype=mx.int32)
    is_root = (p_ids < 0) | (p_ids >= node_idx[None, :])  # [B, N]
    p_adj = ((~is_root[:, :, None]) & (p_ids[:, :, None] == node_idx[None, None, :])).astype(
        mx.float32  # guard: allow-fp32
    )  # [B, N, N], strictly lower triangular with <= 1 nonzero per row
    anc_float = _invert_unit_lower_tri(-p_adj)  # [B, N, N]
    anc_mask = anc_float > 0.5
    eye_n = node_idx[:, None] == node_idx[None, :]
    strict_mask = anc_mask & (~eye_n[None, :, :])

    w_step = gf[:, :, :, None] * p_adj[:, None, :, :]  # [B, Hv, N, N]
    gamma_pair_raw = _invert_unit_lower_tri(-w_step)  # [B, Hv, N, N]
    gamma_pair = mx.where(
        anc_mask[:, None, :, :],
        gamma_pair_raw,
        mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
    )
    root_g = mx.where(is_root[:, None, :], gf, mx.array(0.0, dtype=mx.float32))  # [B, Hv, N]  # guard: allow-fp32
    gamma_root = mx.matmul(gamma_pair, root_g[:, :, :, None])[:, :, :, 0]  # [B, Hv, N]

    has_ring = (
        ring_k is not None
        and ring_v_tilde is not None
        and ring_log_g is not None
        and int(ring_k.shape[1]) > 0
    )
    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_log_g is not None
        ring_root_decay, ring_g2e = _compute_ring_suffix_path_log_sum(ring_log_g, ring_lengths)
        gamma_s0 = gamma_root * ring_root_decay[:, :, None]
    else:
        ring_g2e = None
        gamma_s0 = gamma_root

    if state is None:
        kv_base = mx.zeros((b_sz, hv, n_len, dv), dtype=mx.float32)  # guard: allow-fp32
        out_base = mx.zeros((b_sz, hv, n_len, dv), dtype=mx.float32)  # guard: allow-fp32
    else:
        if isinstance(state, tuple):
            s0_f32 = dequantize_gdn_state(state, dtype=mx.float32)  # guard: allow-fp32
        else:
            s0_f32 = state if state.dtype == mx.float32 else state.astype(mx.float32)  # guard: allow-fp32
        kq = mx.concatenate([kf, qf], axis=2)  # [B, Hv, 2N, Dk]
        s0_kq = mx.matmul(kq, mx.swapaxes(s0_f32, -1, -2))  # [B, Hv, 2N, Dv]
        s0_k, s0_q = mx.split(s0_kq, [n_len], axis=2)
        kv_base = gamma_s0[:, :, :, None] * s0_k
        out_base = gamma_s0[:, :, :, None] * s0_q

    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_g2e is not None
        m_len = int(ring_k.shape[1])
        rk_exp = mx.repeat(ring_k, hv // hk, axis=2) if hv != hk else ring_k
        rk_f = mx.transpose(rk_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, M, Dk]  # guard: allow-fp32
        rv_f = mx.transpose(ring_v_tilde.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, M, Dv]  # guard: allow-fp32
        if ring_lengths is not None:
            r_valid = mx.arange(m_len, dtype=mx.int32)[None, None, :, None] < ring_lengths[:, None, None, None]
            rk_f = mx.where(r_valid, rk_f, mx.zeros_like(rk_f))
            rv_f = mx.where(r_valid, rv_f, mx.zeros_like(rv_f))
        decay_nm = gamma_root[:, :, :, None] * ring_g2e[:, :, None, :]  # [B, Hv, N, M]
        rk_t = mx.swapaxes(rk_f, -1, -2)  # [B, Hv, Dk, M]
        ring_w_k = mx.matmul(kf, rk_t) * decay_nm
        ring_w_q = mx.matmul(qf, rk_t) * decay_nm
        kv_base = kv_base + mx.matmul(ring_w_k, rv_f)
        out_base = out_base + mx.matmul(ring_w_q, rv_f)

    rhs = bf[:, :, :, None] * (vf - kv_base)  # [B, Hv, N, Dv]

    kf_t = mx.swapaxes(kf, -1, -2)  # [B, Hv, Dk, N]
    kk = mx.matmul(kf, kf_t)  # [B, Hv, N, N]
    a_strict = bf[:, :, :, None] * mx.where(
        strict_mask[:, None, :, :],
        gamma_pair * kk,
        mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
    )
    m_inv = _invert_unit_lower_tri(a_strict)  # [B, Hv, N, N]
    v_tilde_bhnd = mx.matmul(m_inv, rhs)  # [B, Hv, N, Dv]

    qk = mx.matmul(qf, kf_t)  # [B, Hv, N, N]
    m_mat = mx.where(
        anc_mask[:, None, :, :],
        gamma_pair * qk,
        mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
    )
    out_bhnd = out_base + mx.matmul(m_mat, v_tilde_bhnd)  # [B, Hv, N, Dv]

    y_out = mx.transpose(out_bhnd, (0, 2, 1, 3)).astype(in_dtype)
    v_tilde_out = mx.transpose(v_tilde_bhnd, (0, 2, 1, 3))
    return y_out, v_tilde_out


REPLAY_SSM_DEFAULT_WINDOW: int = 16
REPLAY_SSM_B16_MAX_WINDOW: int = 8


def resolve_replay_ssm_policy(
    *,
    b_slots: int,
    has_rollback: bool,
    window_size: int | None = None,
) -> tuple[bool, int]:
    """Gate ReplaySSM strictly to rollback/branching & RAM-constrained `B>=8` regimes (`fs-9sq4`).

    Returns `(enabled, replay_window)` where:
      - `enabled=False` on non-rollback active-commit paths (preserving 100% baseline B=1 / M5 throughput).
      - `replay_window` is capped at `W=8` for `b_slots >= 16` (`151-155 MiB` vs `3.75-30 GiB` clone state)
        and defaults to `W=16` for `b_slots < 16`.
    """
    bs = max(1, int(b_slots))
    cap_w = REPLAY_SSM_B16_MAX_WINDOW if bs >= 16 else REPLAY_SSM_DEFAULT_WINDOW
    eff_w = cap_w if window_size is None else min(max(1, int(window_size)), cap_w)
    return bool(has_rollback), eff_w


class ReplaySsmRingBuffer:
    """Compact ReplaySSM deferred FP32 delta ring (`Hk` native-dtype `k` + FP32 `v_tilde` & `log_g`).

    Verification stays read-only against base state `S_0` + buffered ring entries; rollback is a
    zero-cost pointer discard; state mutation & quantization happen only at flush boundaries.
    """

    def __init__(
        self,
        *,
        window_size: int = 16,
        k_dtype: mx.Dtype | None = None,
        exact_order: bool = False,
    ) -> None:
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer reassociates FP32 sums and requires exact_order=False"
            )
        if int(window_size) < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size: int = int(window_size)
        self.k_dtype: mx.Dtype | None = k_dtype
        self._k_chunks: list[mx.array] = []
        self._vt_chunks: list[mx.array] = []
        self._lg_chunks: list[mx.array] = []
        self._length: int = 0
        self._slot_lengths: list[int] | None = None
        self._cached_packed: tuple[mx.array, mx.array, mx.array] | None = None
        self.total_appended_tokens: int = 0
        self.total_flushes: int = 0
        self.total_rollbacks: int = 0

    @property
    def slot_lengths(self) -> tuple[int, ...] | None:
        return None if self._slot_lengths is None else tuple(self._slot_lengths)

    def ring_lengths_mx(self) -> mx.array | None:
        """Return `(B,)` int32 per-slot ring lengths when ragged, or `None` when uniform."""
        if self._length == 0 or self._slot_lengths is None:
            return None
        if all(l == self._length for l in self._slot_lengths):
            return None
        return mx.array(self._slot_lengths, dtype=mx.int32)

    @property
    def length(self) -> int:
        return self._length

    def __len__(self) -> int:
        return self._length

    @property
    def has_pending(self) -> bool:
        return self._length > 0

    @property
    def should_flush(self) -> bool:
        return self._length >= self.window_size

    @property
    def nbytes(self) -> int:
        if self._length == 0:
            return 0
        if self._cached_packed is not None:
            return sum(int(a.nbytes) for a in self._cached_packed)
        return (
            sum(int(a.nbytes) for a in self._k_chunks)
            + sum(int(a.nbytes) for a in self._vt_chunks)
            + sum(int(a.nbytes) for a in self._lg_chunks)
        )

    def append(
        self,
        k: mx.array,
        v_tilde: mx.array,
        *,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
    ) -> int:
        """Append accepted `(k [B, a, Hk, Dk], v_tilde [B, a, Hv, Dv], log_g/g [B, a, Hv])`."""
        if log_g is None:
            if g is None:
                raise ValueError("ReplaySsmRingBuffer.append requires either `log_g` or `g`")
            g_arr = mx.squeeze(g, axis=-1) if g.ndim == 4 and int(g.shape[-1]) == 1 else g
            g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
            lg_arr = mx.log(mx.maximum(g_f32, mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)))  # guard: allow-fp32
        else:
            lg_raw = mx.squeeze(log_g, axis=-1) if log_g.ndim == 4 and int(log_g.shape[-1]) == 1 else log_g
            lg_arr = lg_raw if lg_raw.dtype == mx.float32 else lg_raw.astype(mx.float32)  # guard: allow-fp32

        if k.ndim != 4 or v_tilde.ndim != 4 or lg_arr.ndim != 3:
            raise ValueError(
                f"Expected k [B,a,Hk,Dk], v_tilde [B,a,Hv,Dv], log_g [B,a,Hv]; "
                f"got {k.shape}, {v_tilde.shape}, {lg_arr.shape}"
            )
        b_k, a_len, hk, _ = (int(d) for d in k.shape)
        b_v, a_v, hv, _ = (int(d) for d in v_tilde.shape)
        if b_k != b_v or a_len != a_v or int(lg_arr.shape[0]) != b_k or int(lg_arr.shape[1]) != a_len or int(lg_arr.shape[2]) != hv:
            raise ValueError(
                f"Mismatched append shapes: k={k.shape}, v_tilde={v_tilde.shape}, log_g={lg_arr.shape}"
            )
        if hv % hk != 0:
            raise ValueError(f"Hv={hv} must be divisible by Hk={hk}")
        if a_len == 0:
            return self._length

        target_k_dt = k.dtype if self.k_dtype is None else self.k_dtype
        k_store = mx.contiguous(k if k.dtype == target_k_dt else k.astype(target_k_dt))
        vt_store = mx.contiguous(v_tilde if v_tilde.dtype == mx.float32 else v_tilde.astype(mx.float32))  # guard: allow-fp32
        lg_store = mx.contiguous(lg_arr)

        self._k_chunks.append(k_store)
        self._vt_chunks.append(vt_store)
        self._lg_chunks.append(lg_store)
        if self._slot_lengths is not None:
            if len(self._slot_lengths) != b_k:
                raise ValueError(
                    f"Batch size mismatch in append: ring has B={len(self._slot_lengths)}, got B={b_k}"
                )
            # If previously ragged, route through append_ragged so per-slot offsets stay contiguous.
            self._k_chunks.pop()
            self._vt_chunks.pop()
            self._lg_chunks.pop()
            self.append_ragged(k_store, vt_store, valid_lengths=[a_len] * b_k, log_g=lg_store)
            return self._length
        self._length += a_len
        self.total_appended_tokens += a_len
        self._cached_packed = None
        return self._length

    def append_ragged(
        self,
        k: mx.array,
        v_tilde: mx.array,
        *,
        valid_lengths: Sequence[int] | mx.array,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
    ) -> tuple[int, ...]:
        """Append per-slot ragged accepted deltas without forcing uniform eager flushes (`fs-9sq4`)."""
        if log_g is None:
            if g is None:
                raise ValueError("ReplaySsmRingBuffer.append_ragged requires either `log_g` or `g`")
            g_arr = mx.squeeze(g, axis=-1) if g.ndim == 4 and int(g.shape[-1]) == 1 else g
            g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
            lg_arr = mx.log(mx.maximum(g_f32, mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)))  # guard: allow-fp32
        else:
            lg_raw = mx.squeeze(log_g, axis=-1) if log_g.ndim == 4 and int(log_g.shape[-1]) == 1 else log_g
            lg_arr = lg_raw if lg_raw.dtype == mx.float32 else lg_raw.astype(mx.float32)  # guard: allow-fp32

        b_k, a_len, hk, dk = (int(d) for d in k.shape)
        hv, dv = int(v_tilde.shape[2]), int(v_tilde.shape[3])
        if isinstance(valid_lengths, mx.array):
            mx.eval(valid_lengths)  # guard: allow-eval
            v_list = [int(x) for x in valid_lengths.tolist()]
        else:
            v_list = [int(x) for x in valid_lengths]
        if len(v_list) != b_k:
            raise ValueError(f"valid_lengths len {len(v_list)} != B={b_k}")
        v_clamped = [max(0, min(na, a_len)) for na in v_list]

        if max(v_clamped, default=0) == 0:
            if self._slot_lengths is None:
                return tuple([self._length] * b_k)
            return tuple(self._slot_lengths)

        # Fast path: completely uniform and not yet ragged.
        if (
            self._slot_lengths is None
            and all(na == v_clamped[0] for na in v_clamped)
            and v_clamped[0] == a_len
        ):
            self.append(k, v_tilde, log_g=lg_arr)
            return tuple([self._length] * b_k)

        target_k_dt = k.dtype if self.k_dtype is None else self.k_dtype
        k_store = mx.contiguous(k if k.dtype == target_k_dt else k.astype(target_k_dt))
        vt_store = mx.contiguous(v_tilde if v_tilde.dtype == mx.float32 else v_tilde.astype(mx.float32))  # guard: allow-fp32
        lg_store = mx.contiguous(lg_arr)

        old_packed = self.packed_arrays()
        if old_packed is None:
            old_lens = [0] * b_k
            old_max = 0
        else:
            old_max = int(old_packed[0].shape[1])
            old_lens = (
                list(self._slot_lengths)
                if self._slot_lengths is not None
                else [old_max] * b_k
            )
            if len(old_lens) != b_k:
                raise ValueError(f"Batch size mismatch: ring has B={len(old_lens)}, got B={b_k}")

        new_lens = [ol + na for ol, na in zip(old_lens, v_clamped)]
        new_max = max(new_lens)
        sentinel_col = old_max + a_len

        idx_np = np.full((b_k, new_max), sentinel_col, dtype=np.int32)
        for bi in range(b_k):
            ol = old_lens[bi]
            na = v_clamped[bi]
            if ol > 0:
                idx_np[bi, :ol] = np.arange(ol, dtype=np.int32)
            if na > 0:
                idx_np[bi, ol : ol + na] = old_max + np.arange(na, dtype=np.int32)
        idx_mx = mx.array(idx_np, dtype=mx.int32)

        zero_k = mx.zeros((b_k, 1, hk, dk), dtype=k_store.dtype)
        zero_vt = mx.zeros((b_k, 1, hv, dv), dtype=mx.float32)  # guard: allow-fp32
        zero_lg = mx.zeros((b_k, 1, hv), dtype=mx.float32)  # guard: allow-fp32
        if old_packed is not None:
            k_cat = mx.concatenate([old_packed[0], k_store, zero_k], axis=1)
            vt_cat = mx.concatenate([old_packed[1], vt_store, zero_vt], axis=1)
            lg_cat = mx.concatenate([old_packed[2], lg_store, zero_lg], axis=1)
        else:
            k_cat = mx.concatenate([k_store, zero_k], axis=1)
            vt_cat = mx.concatenate([vt_store, zero_vt], axis=1)
            lg_cat = mx.concatenate([lg_store, zero_lg], axis=1)

        new_k = mx.contiguous(mx.take_along_axis(k_cat, idx_mx[:, :, None, None], axis=1))
        new_vt = mx.contiguous(mx.take_along_axis(vt_cat, idx_mx[:, :, None, None], axis=1))
        new_lg = mx.contiguous(mx.take_along_axis(lg_cat, idx_mx[:, :, None], axis=1))

        self._k_chunks = [new_k]
        self._vt_chunks = [new_vt]
        self._lg_chunks = [new_lg]
        self._slot_lengths = new_lens
        self._length = new_max
        self._cached_packed = (new_k, new_vt, new_lg)
        self.total_appended_tokens += sum(v_clamped)
        return tuple(new_lens)

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        """Reset buffered ring lengths for evicted/recycled rolling slots (`fs-9sq4`)."""
        if self._length == 0:
            return
        packed = self.packed_arrays()
        if packed is None:
            self.reset()
            return
        b_sz = int(packed[0].shape[0])
        if self._slot_lengths is None:
            self._slot_lengths = [self._length] * b_sz
        for s in slot_ids:
            si = int(s)
            if 0 <= si < b_sz:
                self._slot_lengths[si] = 0
        if max(self._slot_lengths, default=0) == 0:
            self.reset()

    def slice_slots(
        self, slot_ids: Sequence[int] | mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None] | None:
        """Extract `(ring_k, ring_v_tilde, ring_log_g, ring_lengths)` for an active slot subset."""
        packed = self.packed_arrays()
        if packed is None:
            return None
        rk, rvt, rlg = packed
        b_sz = int(rk.shape[0])
        if isinstance(slot_ids, mx.array):
            mx.eval(slot_ids)  # guard: allow-eval
            s_list = [int(x) for x in slot_ids.tolist()]
        else:
            s_list = [int(x) for x in slot_ids]
        slot_lens = self._slot_lengths if self._slot_lengths is not None else [self._length] * b_sz
        sub_lens = [slot_lens[s] for s in s_list]
        sub_max = max(sub_lens, default=0)
        if sub_max == 0:
            return None
        idx_mx = mx.array(s_list, dtype=mx.int32)
        sk = mx.take(rk, idx_mx, axis=0)[:, :sub_max]
        svt = mx.take(rvt, idx_mx, axis=0)[:, :sub_max]
        slg = mx.take(rlg, idx_mx, axis=0)[:, :sub_max]
        r_lens_mx = None if all(x == sub_max for x in sub_lens) else mx.array(sub_lens, dtype=mx.int32)
        return sk, svt, slg, r_lens_mx

    def compact_slots(self, keep_rows: Sequence[int]) -> None:
        """Compact batch axis=0 in place to `keep_rows`, preserving ragged per-slot `slot_lengths`."""
        if self._length == 0:
            return
        kept = [int(r) for r in keep_rows]
        if not kept:
            self.reset()
            return
        packed = self.packed_arrays()
        if packed is None:
            return
        rk, rvt, rlg = packed
        b_sz = int(rk.shape[0])
        slot_lens = self._slot_lengths if self._slot_lengths is not None else [self._length] * b_sz
        sub_lens = [slot_lens[s] for s in kept]
        sub_max = max(sub_lens, default=0)
        if sub_max == 0:
            self.reset()
            return
        idx_mx = mx.array(kept, dtype=mx.int32)
        sk = mx.contiguous(mx.take(rk, idx_mx, axis=0)[:, :sub_max])
        svt = mx.contiguous(mx.take(rvt, idx_mx, axis=0)[:, :sub_max])
        slg = mx.contiguous(mx.take(rlg, idx_mx, axis=0)[:, :sub_max])
        self._k_chunks = [sk]
        self._vt_chunks = [svt]
        self._lg_chunks = [slg]
        self._length = sub_max
        self._slot_lengths = None if all(x == sub_max for x in sub_lens) else list(sub_lens)
        self._cached_packed = (sk, svt, slg)

    def packed_arrays(self) -> tuple[mx.array, mx.array, mx.array] | None:
        """Return contiguous `(ring_k [B, M, Hk, Dk], ring_v_tilde [B, M, Hv, Dv], ring_log_g [B, M, Hv])`."""
        if self._length == 0:
            return None
        if self._cached_packed is None:
            if len(self._k_chunks) == 1:
                self._cached_packed = (self._k_chunks[0], self._vt_chunks[0], self._lg_chunks[0])
            else:
                self._cached_packed = (
                    mx.contiguous(mx.concatenate(self._k_chunks, axis=1)),
                    mx.contiguous(mx.concatenate(self._vt_chunks, axis=1)),
                    mx.contiguous(mx.concatenate(self._lg_chunks, axis=1)),
                )
        return self._cached_packed

    def arrays(self) -> list[mx.array]:
        """Return live MLX arrays held in the ring without forcing a flush."""
        if self._length == 0:
            return []
        if self._cached_packed is not None:
            return list(self._cached_packed)
        return [*self._k_chunks, *self._vt_chunks, *self._lg_chunks]

    def snapshot(
        self,
    ) -> tuple[list[mx.array], list[mx.array], list[mx.array], int, int, int, int]:
        """Capture an O(W) zero-copy shallow snapshot of ring chunks and counters for atomic rollback."""
        return (
            list(self._k_chunks),
            list(self._vt_chunks),
            list(self._lg_chunks),
            self._length,
            self.total_appended_tokens,
            self.total_flushes,
            self.total_rollbacks,
        )

    def restore(
        self,
        snap: tuple[list[mx.array], list[mx.array], list[mx.array], int, int, int, int],
    ) -> None:
        """Restore ring chunks and counters from a prior `snapshot()`."""
        k_chunks, vt_chunks, lg_chunks, length, appended, flushes, rollbacks = snap
        self._k_chunks = list(k_chunks)
        self._vt_chunks = list(vt_chunks)
        self._lg_chunks = list(lg_chunks)
        self._length = int(length)
        self.total_appended_tokens = int(appended)
        self.total_flushes = int(flushes)
        self.total_rollbacks = int(rollbacks)
        self._cached_packed = None

    def record_rollback(self) -> None:
        """Record a zero-cost speculative rejection without mutating committed ring entries."""
        self.total_rollbacks += 1

    def reset(self) -> None:
        """Clear all buffered entries (zero-cost pointer reset)."""
        self._k_chunks.clear()
        self._vt_chunks.clear()
        self._lg_chunks.clear()
        self._length = 0
        self._slot_lengths = None
        self._cached_packed = None

    def flush(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        *,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> mx.array | tuple[mx.array, ...] | None:
        """Flush buffered deltas into `state` via single batched FP32 rank-M update and clear ring."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.flush reassociates FP32 sums and requires exact_order=False"
            )
        packed = self.packed_arrays()
        if packed is None:
            return state
        k_cat, vt_cat, lg_cat = packed
        v_lens = self.ring_lengths_mx()
        new_state = gdn_replay_ssm_flush(
            k_cat,
            vt_cat,
            None,
            None,
            state,
            valid_lengths=v_lens,
            state_mode=state_mode,
            exact_order=False,
            use_kernel=use_kernel,
            is_v_tilde=True,
            log_g_ring=lg_cat,
        )
        self.reset()
        self.total_flushes += 1
        return new_state

    def materialize(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        *,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> mx.array | tuple[mx.array, ...] | None:
        """Return logical materialized state (`S_0` + ring) without clearing buffered entries."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.materialize reassociates FP32 sums and requires exact_order=False"
            )
        packed = self.packed_arrays()
        if packed is None:
            return state
        k_cat, vt_cat, lg_cat = packed
        return gdn_replay_ssm_flush(
            k_cat,
            vt_cat,
            None,
            None,
            state,
            valid_lengths=self.ring_lengths_mx(),
            state_mode=state_mode,
            exact_order=False,
            use_kernel=use_kernel,
            is_v_tilde=True,
            log_g_ring=lg_cat,
        )

    def append_and_maybe_flush(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        k: mx.array,
        v_tilde: mx.array,
        *,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> tuple[mx.array | tuple[mx.array, ...] | None, bool]:
        """Append accepted deltas and flush into `state` iff buffered length reaches `window_size`."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.append_and_maybe_flush requires exact_order=False"
            )
        flushed = False
        a_len = int(k.shape[1])
        if self.has_pending and (self._length + a_len) > self.window_size:
            state = self.flush(
                state,
                state_mode=state_mode,
                exact_order=False,
                use_kernel=use_kernel,
            )
            flushed = True
        self.append(k, v_tilde, g=g, log_g=log_g)
        if self.should_flush:
            return (
                self.flush(
                    state,
                    state_mode=state_mode,
                    exact_order=False,
                    use_kernel=use_kernel,
                ),
                True,
            )
        return state, flushed

    def append_and_maybe_flush_ragged(
        self,
        state: mx.array | tuple[mx.array, ...] | None,
        k: mx.array,
        v_tilde: mx.array,
        *,
        valid_lengths: Sequence[int] | mx.array,
        g: mx.array | None = None,
        log_g: mx.array | None = None,
        state_mode: str = "fp32",
        exact_order: bool = False,
        use_kernel: bool = True,
    ) -> tuple[mx.array | tuple[mx.array, ...] | None, bool]:
        """Append per-slot ragged accepted deltas and flush only when `max(ring_lengths) >= window_size` (`fs-9sq4`)."""
        if exact_order:
            raise ValueError(
                "ReplaySsmRingBuffer.append_and_maybe_flush_ragged requires exact_order=False"
            )
        if isinstance(valid_lengths, mx.array):
            mx.eval(valid_lengths)  # guard: allow-eval
            v_list = [int(x) for x in valid_lengths.tolist()]
        else:
            v_list = [int(x) for x in valid_lengths]
        b_k = int(k.shape[0])
        a_len = int(k.shape[1])
        v_clamped = [max(0, min(na, a_len)) for na in v_list]
        cur_lens = (
            list(self._slot_lengths)
            if self._slot_lengths is not None
            else [self._length] * b_k
        )
        projected_max = max((ol + na for ol, na in zip(cur_lens, v_clamped)), default=0)
        flushed = False
        if self.has_pending and projected_max > self.window_size:
            state = self.flush(
                state,
                state_mode=state_mode,
                exact_order=False,
                use_kernel=use_kernel,
            )
            flushed = True
        self.append_ragged(k, v_tilde, valid_lengths=v_clamped, g=g, log_g=log_g)
        if self.should_flush:
            return (
                self.flush(
                    state,
                    state_mode=state_mode,
                    exact_order=False,
                    use_kernel=use_kernel,
                ),
                True,
            )
        return state, flushed


def gdn_tree_wy_verify(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None,
    parent_ids: mx.array | Sequence[int] | np.ndarray | None = None,
    *,
    state_mode: str = "fp32",
    exact_order: bool = False,
    use_kernel: bool = True,
    ring_buffer: ReplaySsmRingBuffer | None = None,
    ring_k: mx.array | None = None,
    ring_v_tilde: mx.array | None = None,
    ring_log_g: mx.array | None = None,
    ring_lengths: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Read-only `O(N * Dv)` Forward Tree-WY verification (`path_log_sum`, zero `S_0` mutation).

    Returns `(y_out [B, N, Hv, Dv], v_tilde [B, N, Hv, Dv] FP32)`.
    Strictly requires `exact_order=False`; raises `ValueError` if `exact_order=True`.
    """
    if exact_order:
        raise ValueError(
            "gdn_tree_wy_verify reassociates FP32 sums and requires exact_order=False"
        )
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, n_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    if hv % hk != 0:
        raise ValueError(f"Hv={hv} must be divisible by Hk={hk}")
    if n_len > _TREE_WY_MAX_N:
        raise ValueError(f"gdn_tree_wy_verify supports N <= {_TREE_WY_MAX_N}, got N={n_len}")
    if n_len == 0 or b_sz == 0:
        return (
            mx.zeros((b_sz, n_len, hv, dv), dtype=in_dtype),
            mx.zeros((b_sz, n_len, hv, dv), dtype=mx.float32),  # guard: allow-fp32
        )

    p_ids = _normalize_tree_parent_ids(parent_ids, b_sz, n_len)
    k_in = k if k.dtype == in_dtype else k.astype(in_dtype)
    v_in = v if v.dtype == in_dtype else v.astype(in_dtype)
    g_f32 = g if g.dtype == mx.float32 else g.astype(mx.float32)  # guard: allow-fp32

    if ring_buffer is not None:
        packed = ring_buffer.packed_arrays()
        if packed is not None:
            ring_k, ring_v_tilde, ring_log_g = packed
            if ring_lengths is None:
                ring_lengths = ring_buffer.ring_lengths_mx()

    has_ring = (
        ring_k is not None
        and ring_v_tilde is not None
        and ring_log_g is not None
        and int(ring_k.shape[1]) > 0
    )
    m_cap = int(ring_k.shape[1]) if has_ring and ring_k is not None else 0
    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_log_g is not None
        if ring_k.ndim != 4 or ring_v_tilde.ndim != 4 or ring_log_g.ndim != 3:
            raise ValueError(
                f"Expected ring_k [B,M,Hk,Dk], ring_v_tilde [B,M,Hv,Dv], ring_log_g [B,M,Hv]; "
                f"got {ring_k.shape}, {ring_v_tilde.shape}, {ring_log_g.shape}"
            )
        if (
            tuple(int(d) for d in ring_k.shape) != (b_sz, m_cap, hk, dk)
            or tuple(int(d) for d in ring_v_tilde.shape) != (b_sz, m_cap, hv, dv)
            or tuple(int(d) for d in ring_log_g.shape) != (b_sz, m_cap, hv)
        ):
            raise ValueError(
                f"Ring tensor shapes disagree with query/value geometry: "
                f"ring_k={ring_k.shape} expected {(b_sz, m_cap, hk, dk)}, "
                f"ring_v_tilde={ring_v_tilde.shape} expected {(b_sz, m_cap, hv, dv)}, "
                f"ring_log_g={ring_log_g.shape} expected {(b_sz, m_cap, hv)}"
            )
        if ring_lengths is not None:
            r_lens = ring_lengths if ring_lengths.dtype == mx.int32 else ring_lengths.astype(mx.int32)
            if r_lens.ndim != 1 or int(r_lens.shape[0]) != b_sz:
                raise ValueError(f"ring_lengths must have shape ({b_sz},), got {r_lens.shape}")
        else:
            r_lens = _get_full_ring_lens(b_sz, m_cap)
    else:
        r_lens = None

    max_n = _select_tree_wy_max_n(n_len)

    metal_ok = (
        use_kernel
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and dk >= 32
        and (dk % 32) == 0
        and g_f32.ndim == 3
        and (not has_ring or m_cap <= _TREE_WY_MAX_RING)
    )
    if not metal_ok:
        beta_f32 = beta if beta.dtype == mx.float32 else beta.astype(mx.float32)  # guard: allow-fp32
        return _gdn_tree_wy_verify_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta_f32,
            state,
            p_ids,
            ring_k=ring_k if has_ring else None,
            ring_v_tilde=ring_v_tilde if has_ring else None,
            ring_log_g=ring_log_g if has_ring else None,
            ring_lengths=r_lens,
        )

    has_state = state is not None
    blk32 = mode in GDN_BLK32_STATE_MODES
    ef4 = mode == "int8_ef4"
    st_kind = ("i8_ef4" if ef4 else "i8") if (has_state and blk32) else "dense"

    # Fast single-launch path for N <= 8 without ring: eliminates 2nd-kernel launch boundary
    # while keeping <= 7,840 B TG-SRAM, 0 B spill, and O(N^2) division-free DP.
    if n_len <= 8 and not has_ring:
        s8_kern = _get_gdn_tree_wy_verify_small8_kernel(state=st_kind, has_state=has_state)
        if s8_kern is not None:
            s8_inputs: list[Any] = [q, k_in, v_in, g_f32, beta, p_ids]
            st_dt: Any = None
            if has_state:
                if blk32:
                    s8_inputs.extend(_blk32_state(state, (b_sz, hv, dv, dk), ef4=ef4))
                else:
                    st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
                    if isinstance(state, tuple):
                        st_dense = dequantize_gdn_state(state, dtype=st_dt)
                    else:
                        assert state is not None
                        st_dense = state if state.dtype == st_dt else state.astype(st_dt)
                    s8_inputs.append(st_dense)
            s8_inputs.append(_get_t_len_arr(n_len))
            s8_key = ("s8", in_dtype, st_dt, dk, dv, hk, hv)
            s8_template = _TREE_WY_TEMPLATE_CACHE.get(s8_key)
            if s8_template is None:
                s8_template = [
                    ("InT", in_dtype),
                    ("Dk", dk),
                    ("Dv", dv),
                    ("Hk", hk),
                    ("Hv", hv),
                ]
                if st_dt is not None:
                    s8_template.append(("StT", st_dt))
                if len(_TREE_WY_TEMPLATE_CACHE) < 128:
                    _TREE_WY_TEMPLATE_CACHE[s8_key] = s8_template
            y_out, vt_out = s8_kern(  # guard: allow-fp32
                inputs=s8_inputs,
                template=s8_template,
                grid=(128, (dv + 31) // 32, b_sz * hv),
                threadgroup=(128, 1, 1),
                output_shapes=[(b_sz, n_len, hv, dv), (b_sz, n_len, hv, dv)],
                output_dtypes=[in_dtype, mx.float32],
            )
            return y_out, vt_out

    prep_kern = _get_gdn_tree_wy_prep_kernel(has_ring=has_ring)
    kern = _get_gdn_tree_wy_verify_kernel(state=st_kind, has_state=has_state, has_ring=has_ring)
    if prep_kern is None or kern is None:
        beta_f32 = beta if beta.dtype == mx.float32 else beta.astype(mx.float32)  # guard: allow-fp32
        return _gdn_tree_wy_verify_fallback(
            q,
            k_in,
            v_in,
            g_f32,
            beta_f32,
            state,
            p_ids,
            ring_k=ring_k if has_ring else None,
            ring_v_tilde=ring_v_tilde if has_ring else None,
            ring_log_g=ring_log_g if has_ring else None,
            ring_lengths=r_lens,
        )

    n_arr = _get_t_len_arr(n_len)
    n_heads = b_sz * hv
    n_k_heads = b_sz * hk

    prep_inputs: list[Any] = [q, k_in, g_f32, beta, p_ids]
    prep_out_shapes: list[tuple[int, ...]] = [
        (n_heads, max_n, max_n),
        (n_heads, max_n, max_n),
        (n_heads, max_n),
    ]
    prep_out_dtypes: list[Any] = [mx.float32, mx.float32, mx.float32]  # guard: allow-fp32
    if has_ring:
        assert ring_k is not None and ring_v_tilde is not None and ring_log_g is not None and r_lens is not None
        rk_c = ring_k if ring_k.dtype == in_dtype else ring_k.astype(in_dtype)
        rv_c = ring_v_tilde if ring_v_tilde.dtype == mx.float32 else ring_v_tilde.astype(mx.float32)  # guard: allow-fp32
        rlg_c = ring_log_g if ring_log_g.dtype == mx.float32 else ring_log_g.astype(mx.float32)  # guard: allow-fp32
        m_cap_arr = _get_t_len_arr(m_cap)
        prep_inputs.extend([rk_c, rlg_c, r_lens, m_cap_arr])
        prep_out_shapes.extend([
            (n_k_heads, max_n, m_cap),
            (n_k_heads, max_n, m_cap),
            (n_heads, max_n),
            (n_heads, m_cap),
        ])
        prep_out_dtypes.extend([mx.float32, mx.float32, mx.float32, mx.float32])  # guard: allow-fp32
    prep_inputs.append(n_arr)

    prep_key = ("prep", in_dtype, dk, hk, hv, max_n)
    prep_template = _TREE_WY_TEMPLATE_CACHE.get(prep_key)
    if prep_template is None:
        prep_template = [
            ("InT", in_dtype),
            ("Dk", dk),
            ("Hk", hk),
            ("Hv", hv),
            ("MAX_N", max_n),
        ]
        if len(_TREE_WY_TEMPLATE_CACHE) < 128:
            _TREE_WY_TEMPLATE_CACHE[prep_key] = prep_template

    prep_outs = prep_kern(  # guard: allow-fp32
        inputs=prep_inputs,
        template=prep_template,
        grid=(128, 1, n_k_heads),
        threadgroup=(128, 1, 1),
        output_shapes=prep_out_shapes,
        output_dtypes=prep_out_dtypes,
    )
    ab_arr, qkg_arr, head_arr = prep_outs[0], prep_outs[1], prep_outs[2]

    inputs: list[Any] = [q, k_in, v_in, ab_arr, qkg_arr, head_arr]
    st_dt_v: Any = None
    if has_state:
        if blk32:
            inputs.extend(_blk32_state(state, (b_sz, hv, dv, dk), ef4=ef4))
        else:
            st_dt_v = mx.bfloat16 if mode == "bf16" else mx.float32
            if isinstance(state, tuple):
                st_dense = dequantize_gdn_state(state, dtype=st_dt_v)
            else:
                assert state is not None
                st_dense = state if state.dtype == st_dt_v else state.astype(st_dt_v)
            inputs.append(st_dense)
    if has_ring:
        g_kr_arr, g_qr_arr, tail_arr, g2e_arr = prep_outs[3], prep_outs[4], prep_outs[5], prep_outs[6]
        inputs.extend([g_kr_arr, g_qr_arr, tail_arr, g2e_arr, rv_c, r_lens, m_cap_arr])
    inputs.append(n_arr)

    ver_key = ("ver", in_dtype, st_dt_v, dk, dv, hk, hv, max_n)
    template = _TREE_WY_TEMPLATE_CACHE.get(ver_key)
    if template is None:
        template = [
            ("InT", in_dtype),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
            ("MAX_N", max_n),
            ("TG_DV", 32),
        ]
        if st_dt_v is not None:
            template.append(("StT", st_dt_v))
        if len(_TREE_WY_TEMPLATE_CACHE) < 128:
            _TREE_WY_TEMPLATE_CACHE[ver_key] = template

    y_out, vt_out = kern(  # guard: allow-fp32
        inputs=inputs,
        template=template,
        grid=(128, (dv + 31) // 32, n_heads),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, n_len, hv, dv), (b_sz, n_len, hv, dv)],
        output_dtypes=[in_dtype, mx.float32],
    )
    return y_out, vt_out


def _gdn_replay_ssm_flush_vtilde(
    k_ring: mx.array,
    v_tilde_ring: mx.array,
    log_g_ring: mx.array,
    state: mx.array | tuple[mx.array, ...] | None,
    *,
    valid_lengths: mx.array | None,
    mode: str,
    use_kernel: bool,
) -> mx.array | tuple[mx.array, ...]:
    b_sz, l_len, hk, dk = (int(d) for d in k_ring.shape)
    hv, dv = int(v_tilde_ring.shape[2]), int(v_tilde_ring.shape[3])
    if hv % hk != 0:
        raise ValueError(f"Hv={hv} must be divisible by Hk={hk}")
    if l_len == 0 or b_sz == 0:
        return _state_for_mode(b_sz, hv, dv, dk, state, mode)

    v_lens = (
        _get_full_ring_lens(b_sz, l_len)
        if valid_lengths is None
        else (valid_lengths if valid_lengths.dtype == mx.int32 else valid_lengths.astype(mx.int32))
    )
    if v_lens.ndim != 1 or int(v_lens.shape[0]) != b_sz:
        raise ValueError(f"valid_lengths must have shape ({b_sz},), got {v_lens.shape}")

    vt_f32 = v_tilde_ring if v_tilde_ring.dtype == mx.float32 else v_tilde_ring.astype(mx.float32)  # guard: allow-fp32
    lg_f32 = log_g_ring if log_g_ring.dtype == mx.float32 else log_g_ring.astype(mx.float32)  # guard: allow-fp32
    k_dt = k_ring.dtype

    metal_ok = (
        use_kernel
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and dk >= 32
        and (dk % 32) == 0
    )
    if metal_ok:
        blk32 = mode in GDN_BLK32_STATE_MODES
        ef4 = mode == "int8_ef4"
        st_kind = ("i8_ef4" if ef4 else "i8") if blk32 else "dense"
        has_state = state is not None
        kern = _get_gdn_replay_flush_kernel(state=st_kind, has_state=has_state)
        if kern is not None:
            tile_r = min(16, _effective_gdn_tile_rows(dk, k_dt, 16))
            inputs: list[Any] = [mx.contiguous(k_ring), mx.contiguous(vt_f32), mx.contiguous(lg_f32)]
            template: list[tuple[str, Any]] = [
                ("InT", k_dt),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("TILE_R", tile_r),
                ("TG_DV", 16),
            ]
            if blk32:
                out_shapes = [(b_sz, hv, dv, dk), (b_sz, hv, dv, dk // 32)]
                out_dtypes: list[Any] = [mx.int8, mx.bfloat16]
                if ef4:
                    out_shapes.append((b_sz, hv, dv, dk // 4))
                    out_dtypes.append(mx.uint16)
                if has_state:
                    st_tuple = _blk32_state(state, (b_sz, hv, dv, dk), ef4=ef4)
                    inputs.extend(mx.contiguous(p) for p in st_tuple)
            else:
                st_dt = mx.bfloat16 if mode == "bf16" else mx.float32
                template.append(("StT", st_dt))
                out_shapes = [(b_sz, hv, dv, dk)]
                out_dtypes = [st_dt]
                if has_state:
                    if isinstance(state, tuple):
                        st_dense = dequantize_gdn_state(state, dtype=st_dt)
                    else:
                        assert state is not None
                        st_dense = state if state.dtype == st_dt else state.astype(st_dt)
                    inputs.append(mx.contiguous(st_dense))
            inputs.extend([mx.contiguous(v_lens), _get_t_len_arr(l_len)])
            outs = kern(  # guard: allow-fp32
                inputs=inputs,
                template=template,
                grid=(128, (dv + 15) // 16, b_sz * hv),
                threadgroup=(128, 1, 1),
                output_shapes=out_shapes,
                output_dtypes=out_dtypes,
            )
            return tuple(outs) if blk32 else outs[0]

    # Pure-MLX FP32 rank-L path_log_sum flush fallback
    ring_root_decay, ring_g2e = _compute_ring_suffix_path_log_sum(lg_f32, valid_lengths)
    k_exp = mx.repeat(k_ring, hv // hk, axis=2) if hv != hk else k_ring
    kf = mx.transpose(k_exp.astype(mx.float32), (0, 2, 1, 3))  # [B, Hv, L, Dk]  # guard: allow-fp32
    vt_bhld = mx.transpose(vt_f32, (0, 2, 1, 3))  # [B, Hv, L, Dv]
    if valid_lengths is not None:
        r_valid = mx.arange(l_len, dtype=mx.int32)[None, None, :, None] < v_lens[:, None, None, None]
        vt_bhld = mx.where(r_valid, vt_bhld, mx.zeros_like(vt_bhld))
    v_scaled = vt_bhld * ring_g2e[:, :, :, None]
    update = mx.matmul(mx.swapaxes(v_scaled, -1, -2), kf)  # [B, Hv, Dv, Dk]

    if state is None:
        new_f32 = update
    else:
        if isinstance(state, tuple):
            s0_f32 = dequantize_gdn_state(state, dtype=mx.float32)  # guard: allow-fp32
        else:
            s0_f32 = state if state.dtype == mx.float32 else state.astype(mx.float32)  # guard: allow-fp32
        new_f32 = ring_root_decay[:, :, None, None] * s0_f32 + update
    out_state = _state_for_mode(b_sz, hv, dv, dk, new_f32, mode)
    if valid_lengths is not None and state is not None:
        orig_mode_state = _state_for_mode(b_sz, hv, dv, dk, state, mode)
        nz = (v_lens > 0)[:, None, None, None]
        if isinstance(out_state, tuple) and isinstance(orig_mode_state, tuple):
            out_state = tuple(
                mx.where(nz, new_p, old_p) for new_p, old_p in zip(out_state, orig_mode_state)
            )
        elif not isinstance(out_state, tuple) and not isinstance(orig_mode_state, tuple):
            out_state = mx.where(nz, out_state, orig_mode_state)
    return out_state


def gdn_replay_ssm_flush(
    k_ring: mx.array,
    v_ring: mx.array,
    g_ring: mx.array | None,
    beta_ring: mx.array | None,
    state: mx.array | tuple[mx.array, ...] | None,
    *,
    valid_lengths: mx.array | Sequence[int] | None = None,
    state_mode: str = "fp32",
    exact_order: bool = False,
    use_kernel: bool = True,
    is_v_tilde: bool = False,
    log_g_ring: mx.array | None = None,
) -> mx.array | tuple[mx.array, ...]:
    """Batched FP32 ReplaySSM state flush (`path_log_sum`, quantizing back only at flush boundary).

    - When `is_v_tilde=True`: `v_ring` holds precomputed Tree-WY `v_tilde` and `log_g_ring` (or `g_ring`)
      provides forward decays for a single rank-L outer-product update.
    - When `is_v_tilde=False`: `v_ring`, `g_ring`, `beta_ring` hold raw accepted tokens; solves `v_tilde`
      in FP32 via `gdn_tree_wy_verify` (in chunks of `<= 32`) without intermediate re-quantization.
    Strictly requires `exact_order=False`; raises `ValueError` if `exact_order=True`.
    """
    if exact_order:
        raise ValueError(
            "gdn_replay_ssm_flush reassociates FP32 sums and requires exact_order=False"
        )
    mode = normalize_gdn_state_mode(state_mode)
    b_sz, l_len, hk, dk = (int(d) for d in k_ring.shape)
    hv, dv = int(v_ring.shape[2]), int(v_ring.shape[3])
    if l_len == 0 or b_sz == 0:
        return _state_for_mode(b_sz, hv, dv, dk, state, mode)

    v_lens: mx.array | None = None
    if valid_lengths is not None:
        v_lens = (
            valid_lengths.astype(mx.int32)
            if isinstance(valid_lengths, mx.array)
            else mx.array(valid_lengths, dtype=mx.int32)
        )
        if v_lens.ndim != 1 or int(v_lens.shape[0]) != b_sz:
            raise ValueError(f"valid_lengths must have shape ({b_sz},), got {v_lens.shape}")

    if is_v_tilde:
        if log_g_ring is None:
            if g_ring is None:
                raise ValueError("gdn_replay_ssm_flush(is_v_tilde=True) requires `log_g_ring` or `g_ring`")
            g_arr = mx.squeeze(g_ring, axis=-1) if g_ring.ndim == 4 and int(g_ring.shape[-1]) == 1 else g_ring
            g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
            lg_arr = mx.log(mx.maximum(g_f32, mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)))  # guard: allow-fp32
        else:
            lg_arr = mx.squeeze(log_g_ring, axis=-1) if log_g_ring.ndim == 4 and int(log_g_ring.shape[-1]) == 1 else log_g_ring
        return _gdn_replay_ssm_flush_vtilde(
            k_ring,
            v_ring,
            lg_arr,
            state,
            valid_lengths=v_lens,
            mode=mode,
            use_kernel=use_kernel,
        )

    if g_ring is None or beta_ring is None:
        raise ValueError("gdn_replay_ssm_flush(is_v_tilde=False) requires `g_ring` and `beta_ring`")
    g_arr = mx.squeeze(g_ring, axis=-1) if g_ring.ndim == 4 and int(g_ring.shape[-1]) == 1 else g_ring
    b_arr = mx.squeeze(beta_ring, axis=-1) if beta_ring.ndim == 4 and int(beta_ring.shape[-1]) == 1 else beta_ring
    g_f32 = g_arr if g_arr.dtype == mx.float32 else g_arr.astype(mx.float32)  # guard: allow-fp32
    k_eff = k_ring
    v_eff = v_ring
    if v_lens is not None:
        valid_2d = mx.arange(l_len, dtype=mx.int32)[None, :] < v_lens[:, None]
        valid_mask = valid_2d[:, :, None]
        valid_4d = valid_2d[:, :, None, None]
        k_eff = mx.where(valid_4d, k_ring, mx.zeros_like(k_ring))
        v_eff = mx.where(valid_4d, v_ring, mx.zeros_like(v_ring))
        g_f32 = mx.where(valid_mask, g_f32, mx.ones_like(g_f32))
        b_arr = mx.where(valid_mask, b_arr, mx.zeros_like(b_arr))

    # Keep intermediate chunk state strictly in FP32 and quantize to `mode` ONLY once at flush exit.
    if state is None:
        cur_f32: mx.array | None = None
    elif isinstance(state, tuple):
        cur_f32 = dequantize_gdn_state(state, dtype=mx.float32)  # guard: allow-fp32
    else:
        cur_f32 = state if state.dtype == mx.float32 else state.astype(mx.float32)  # guard: allow-fp32

    floor_arr = mx.array(_TREE_WY_LOG_G_FLOOR, dtype=mx.float32)  # guard: allow-fp32
    for start in range(0, l_len, _TREE_WY_MAX_N):
        end = min(l_len, start + _TREE_WY_MAX_N)
        k_c = k_eff[:, start:end]
        v_c = v_eff[:, start:end]
        g_c = g_f32[:, start:end]
        b_c = b_arr[:, start:end]
        _, vt_c = gdn_tree_wy_verify(
            k_c,
            k_c,
            v_c,
            g_c,
            b_c,
            cur_f32,
            None,
            state_mode="fp32",
            exact_order=False,
            use_kernel=use_kernel,
        )
        lg_c = mx.log(mx.maximum(g_c, floor_arr))
        is_last = end == l_len
        cur_out = _gdn_replay_ssm_flush_vtilde(
            k_c,
            vt_c,
            lg_c,
            cur_f32,
            valid_lengths=None,
            mode=mode if is_last else "fp32",
            use_kernel=use_kernel,
        )
        if is_last:
            if v_lens is not None and state is not None:
                orig_mode_state = _state_for_mode(b_sz, hv, dv, dk, state, mode)
                nz = (v_lens > 0)[:, None, None, None]
                if isinstance(cur_out, tuple) and isinstance(orig_mode_state, tuple):
                    return tuple(
                        mx.where(nz, new_p, old_p) for new_p, old_p in zip(cur_out, orig_mode_state)
                    )
                if not isinstance(cur_out, tuple) and not isinstance(orig_mode_state, tuple):
                    return mx.where(nz, cur_out, orig_mode_state)
            return cur_out
        assert isinstance(cur_out, mx.array)
        cur_f32 = cur_out
    return _state_for_mode(b_sz, hv, dv, dk, cur_f32, mode)


# ---------------------------------------------------------------------------
# Fused 2-Kernel Metal Chunkwise WY GDN Prefill (C = 32, FP32 g & FP32 S)
# ---------------------------------------------------------------------------

GDN_CHUNKWISE_WY_MIN_T: int = 128
_GDN_CHUNK_WY_C: int = 32
_GDN_CHUNK_WY_MAX_DK: int = 128

_GDN_CHUNK_WY_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_GDN_CHUNK_WY_ZERO_LOG_G: float = -1000.0
_GDN_CHUNK_WY_FTZ_LOG_G: float = -104.0

_GDN_CHUNK_WY_PREP_SOURCE = r"""
constexpr int C = 32;
constexpr int kThreads = 128;
uint tid = thread_position_in_threadgroup.x;
uint sg = tid >> 5;
uint lane = tid & 31u;
uint c_idx = thread_position_in_grid.y;
uint n = thread_position_in_grid.z;

int T = int(dims[0]);
int Nc = int(dims[1]);
uint b_idx = n / Hv;
uint hv_idx = n % Hv;
uint hk_idx = hv_idx / (Hv / Hk);
int t0 = int(c_idx) * C;

size_t chunk_flat = size_t(n) * size_t(Nc) + size_t(c_idx);

threadgroup float sh_a[C * C];
threadgroup float sh_b[C * C];
threadgroup float sh_log_g[C];
threadgroup float sh_beta[C];
threadgroup float sh_head[C];
threadgroup float sh_tail[C];
threadgroup float sh_chunk_decay;

int qk_t_stride = Hk * Dk;
auto q_base = q + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto k_base = k + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto g_base = g + size_t(b_idx) * size_t(T) * Hv + hv_idx;
auto beta_base = beta + size_t(b_idx) * size_t(T) * Hv + hv_idx;

if (int(tid) < C) {
    int tt = t0 + int(tid);
    if (tt < T) {
        float gv = g_base[size_t(tt) * Hv];
        bool g_nan = (as_type<uint>(gv) & 0x7fffffffu) > 0x7f800000u;
        sh_log_g[tid] = g_nan ? gv : ((gv <= 0.0f) ? -1000.0f : metal::log((gv < 1e-30f) ? 1e-30f : gv));
        sh_beta[tid] = beta_base[size_t(tt) * Hv];
    } else {
        sh_log_g[tid] = 0.0f;
        sh_beta[tid] = 0.0f;
    }
}

simdgroup_matrix<float, 8, 8> acc_kk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_kk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_kk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_kk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> acc_qk_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

for (int kb = 0; kb < Dk; kb += 32) {
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        if (tt < T && (kb + dl) < Dk) {
            sh_a[idx] = float(q_base[size_t(tt) * qk_t_stride + kb + dl]);
            sh_b[idx] = float(k_base[size_t(tt) * qk_t_stride + kb + dl]);
        } else {
            sh_a[idx] = 0.0f;
            sh_b[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_matrix<float, 8, 8> mq;
        simdgroup_matrix<float, 8, 8> mk;
        simdgroup_load(mq, &sh_a[sg * 8 * 32 + kk], 32);
        simdgroup_load(mk, &sh_b[sg * 8 * 32 + kk], 32);
        simdgroup_matrix<float, 8, 8> mkt;
        simdgroup_load(mkt, &sh_b[0 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_0, mk, mkt, acc_kk_0);
        simdgroup_multiply_accumulate(acc_qk_0, mq, mkt, acc_qk_0);
        simdgroup_load(mkt, &sh_b[1 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_1, mk, mkt, acc_kk_1);
        simdgroup_multiply_accumulate(acc_qk_1, mq, mkt, acc_qk_1);
        simdgroup_load(mkt, &sh_b[2 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_2, mk, mkt, acc_kk_2);
        simdgroup_multiply_accumulate(acc_qk_2, mq, mkt, acc_qk_2);
        simdgroup_load(mkt, &sh_b[3 * 8 * 32 + kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_kk_3, mk, mkt, acc_kk_3);
        simdgroup_multiply_accumulate(acc_qk_3, mq, mkt, acc_qk_3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

simdgroup_store(acc_kk_0, &sh_a[sg * 8 * 32 + 0], 32);
simdgroup_store(acc_qk_0, &sh_b[sg * 8 * 32 + 0], 32);
simdgroup_store(acc_kk_1, &sh_a[sg * 8 * 32 + 8], 32);
simdgroup_store(acc_qk_1, &sh_b[sg * 8 * 32 + 8], 32);
simdgroup_store(acc_kk_2, &sh_a[sg * 8 * 32 + 16], 32);
simdgroup_store(acc_qk_2, &sh_b[sg * 8 * 32 + 16], 32);
simdgroup_store(acc_kk_3, &sh_a[sg * 8 * 32 + 24], 32);
simdgroup_store(acc_qk_3, &sh_b[sg * 8 * 32 + 24], 32);
threadgroup_barrier(mem_flags::mem_threadgroup);

auto qkg_out_ptr = out_QK_g + chunk_flat * size_t(C * C);
auto ab_out_ptr = out_Ab + chunk_flat * size_t(C * C);

// 4-SG load-balanced strictly-forward log-decay Gamma (0 bank conflicts, 0 prefix subtraction).
for (int p = 0; p < 4; ++p) {
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        int i = (hi == 0) ? (int(sg) * 4 + p) : (31 - (int(sg) * 4 + p));
        float bi = sh_beta[i];
        float s = (int(lane) < i) ? sh_log_g[lane + 1] : 0.0f;
        #pragma unroll
        for (uint off = 1; off < 32; off <<= 1) {
            float up = simd_shuffle_down(s, off);
            if (lane + off < 32u) {
                s += up;
            }
        }
        float qkg_val;
        if (int(lane) < i) {
            float gam = metal::exp(s);
            sh_a[i * 32 + lane] = bi * gam * sh_a[i * 32 + lane];
            qkg_val = gam * sh_b[i * 32 + lane];
            if (i == 31) {
                sh_tail[lane] = gam;
            }
        } else if (int(lane) == i) {
            sh_a[i * 32 + lane] = 1.0f;
            qkg_val = sh_b[i * 32 + lane];
            if (i == 31) {
                sh_tail[31] = 1.0f;
            }
        } else {
            sh_a[i * 32 + lane] = 0.0f;
            qkg_val = 0.0f;
        }
        qkg_out_ptr[i * 32 + lane] = qkg_val;
        if (lane == 0u) {
            float head_gam = metal::exp(s + sh_log_g[0]);
            sh_head[i] = head_gam;
            if (i == 31) {
                sh_chunk_decay = head_gam;
            }
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (int(tid) < C) {
    out_head[chunk_flat * C + tid] = sh_head[tid];
    out_tail[chunk_flat * C + tid] = sh_tail[tid];
    if (tid == 0) {
        out_chunk_decay[chunk_flat] = sh_chunk_decay;
    }
}

// 4-SG load-balanced zero-spill unit lower-triangular inversion A = M^{-1} (scalar register + simd_broadcast).
for (int p = 0; p < 4; ++p) {
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        int i = (hi == 0) ? (int(sg) * 4 + p) : (31 - (int(sg) * 4 + p));
        float r = (int(lane) == i) ? 1.0f : 0.0f;
        for (int m = i; m >= 1; --m) {
            float am = simd_broadcast(r, ushort(m));
            if (int(lane) < m) {
                r = metal::fma(-am, sh_a[m * 32 + lane], r);
            }
        }
        ab_out_ptr[i * 32 + lane] = r * sh_beta[lane];
    }
}
"""


def _build_gdn_chunk_wy_scan_source(*, has_state: bool, dk: int = _GDN_CHUNK_WY_MAX_DK) -> str:
    """Emit zero-spill Associative Chunkwise WY scan MSL for `dk in {32, 64, 96, 128}`.

    Uses Python-unrolled named `S_reg_0..(dk/8-1)` tiles (`0 B` Apple9 Mach-O stack spill, `8,448 B` TG-SRAM),
    direct `.thread_elements()` scalar decay (eliminating `sh_diag[64]` and `16x` `simdgroup_multiply` FLOPs),
    and associative `Delta^T = (V^T - (S @ K^T) * head) @ Ab^T` with `10/16` lower-triangular MMA pruning
    (eliminating `out_W` and `out_U` DRAM intermediates — `4.5x` lower intermediate UMA).
    """
    dk_i = int(dk)
    if not (32 <= dk_i <= _GDN_CHUNK_WY_MAX_DK and dk_i % 32 == 0):
        raise ValueError(f"Unsupported Chunkwise WY Dk={dk_i}; expected multiple of 32 in [32, {_GDN_CHUNK_WY_MAX_DK}]")
    n_tiles = dk_i // 8
    kb_list = list(range(0, dk_i, 32))
    s_decls = "\n".join(f"simdgroup_matrix<float, 8, 8> S_reg_{i};" for i in range(n_tiles))
    if has_state:
        init_parts = ["auto st_in_ptr = state_in + size_t(n) * size_t(Dv) * size_t(Dk);"]
        for kb in kb_list:
            kt0 = kb // 8
            init_parts.append(f"""
for (int idx = int(tid); idx < 32 * 32; idx += kThreads) {{
    int dvl = idx >> 5;
    int dkl = idx & 31;
    int gdv = dv_base + dvl;
    sh_x[idx] = (gdv < Dv) ? float(st_in_ptr[size_t(gdv) * Dk + {kb} + dkl]) : 0.0f;
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
simdgroup_load(S_reg_{kt0 + 0}, &sh_x[sg * 8 * 32 + 0], 32);
simdgroup_load(S_reg_{kt0 + 1}, &sh_x[sg * 8 * 32 + 8], 32);
simdgroup_load(S_reg_{kt0 + 2}, &sh_x[sg * 8 * 32 + 16], 32);
simdgroup_load(S_reg_{kt0 + 3}, &sh_x[sg * 8 * 32 + 24], 32);
threadgroup_barrier(mem_flags::mem_threadgroup);""")
        init_block = "\n".join(init_parts)
    else:
        init_block = "\n".join(
            f"S_reg_{i} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
            for i in range(n_tiles)
        )

    sk_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        muls = []
        for kk in range(4):
            for cb in range(4):
                muls.append(
                    f"        {{ simdgroup_matrix<float, 8, 8> kt; "
                    f"simdgroup_load(kt, &sh_x[{cb * 8 * 32 + kk * 8}], 32, ulong2(0, 0), true); "
                    f"simdgroup_multiply_accumulate(acc_z_{cb}, S_reg_{kt0 + kk}, kt, acc_z_{cb}); }}"
                )
        sk_parts.append(f"""
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {{
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        sh_x[idx] = (tt < T) ? float(k_base[size_t(tt) * qk_t_stride + {kb} + dl]) : 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(muls)}
    threadgroup_barrier(mem_flags::mem_threadgroup);""")

    ab_muls = []
    for cin in range(4):
        ab_muls.append(
            f"        {{ simdgroup_matrix<float, 8, 8> rm, abm; "
            f"simdgroup_load(rm, &sh_dt[sg * 8 * 32 + {cin * 8}], 32);"
        )
        for cout in range(cin, 4):
            ab_muls.append(
                f"          simdgroup_load(abm, &sh_x[{cout * 8 * 32 + cin * 8}], 32, ulong2(0, 0), true);"
            )
            ab_muls.append(
                f"          simdgroup_multiply_accumulate(acc_dt_{cout}, rm, abm, acc_dt_{cout});"
            )
        ab_muls.append("        }")

    sq_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        muls = []
        for kk in range(4):
            for cb in range(4):
                muls.append(
                    f"        {{ simdgroup_matrix<float, 8, 8> qt; "
                    f"simdgroup_load(qt, &sh_x[{cb * 8 * 32 + kk * 8}], 32, ulong2(0, 0), true); "
                    f"simdgroup_multiply_accumulate(acc_y_{cb}, S_reg_{kt0 + kk}, qt, acc_y_{cb}); }}"
                )
        sq_parts.append(f"""
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {{
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        sh_x[idx] = (tt < T) ? (float(q_base[size_t(tt) * qk_t_stride + {kb} + dl]) * sh_head[ci]) : 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(muls)}
    threadgroup_barrier(mem_flags::mem_threadgroup);""")

    qkg_muls = []
    for cin in range(4):
        qkg_muls.append(
            f"        {{ simdgroup_matrix<float, 8, 8> dm, qm; "
            f"simdgroup_load(dm, &sh_dt[sg * 8 * 32 + {cin * 8}], 32);"
        )
        for cout in range(cin, 4):
            qkg_muls.append(
                f"          simdgroup_load(qm, &sh_x[{cout * 8 * 32 + cin * 8}], 32, ulong2(0, 0), true);"
            )
            qkg_muls.append(
                f"          simdgroup_multiply_accumulate(acc_y_{cout}, dm, qm, acc_y_{cout});"
            )
        qkg_muls.append("        }")

    decay_lines = "\n".join(
        f"    S_reg_{i}.thread_elements()[0] *= cdec; S_reg_{i}.thread_elements()[1] *= cdec;"
        for i in range(n_tiles)
    )

    upd_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        muls = []
        for cb in range(4):
            muls.append(f"""        {{
            simdgroup_matrix<float, 8, 8> dtm, km;
            simdgroup_load(dtm, &sh_dt[sg * 8 * 32 + {cb * 8}], 32);
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 0}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 0}, dtm, km, S_reg_{kt0 + 0});
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 8}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 1}, dtm, km, S_reg_{kt0 + 1});
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 16}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 2}, dtm, km, S_reg_{kt0 + 2});
            simdgroup_load(km, &sh_x[{cb * 8 * 32 + 24}], 32);
            simdgroup_multiply_accumulate(S_reg_{kt0 + 3}, dtm, km, S_reg_{kt0 + 3});
        }}""")
        upd_parts.append(f"""
    for (int idx = int(tid); idx < C * 32; idx += kThreads) {{
        int ci = idx >> 5;
        int dl = idx & 31;
        int tt = t0 + ci;
        sh_x[idx] = (tt < T) ? float(k_base[size_t(tt) * qk_t_stride + {kb} + dl]) : 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(muls)}
    threadgroup_barrier(mem_flags::mem_threadgroup);""")

    store_parts = []
    for kb in kb_list:
        kt0 = kb // 8
        store_parts.append(f"""
simdgroup_store(S_reg_{kt0 + 0}, &sh_x[sg * 8 * 32 + 0], 32);
simdgroup_store(S_reg_{kt0 + 1}, &sh_x[sg * 8 * 32 + 8], 32);
simdgroup_store(S_reg_{kt0 + 2}, &sh_x[sg * 8 * 32 + 16], 32);
simdgroup_store(S_reg_{kt0 + 3}, &sh_x[sg * 8 * 32 + 24], 32);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int idx = int(tid); idx < 32 * 32; idx += kThreads) {{
    int dvl = idx >> 5;
    int dkl = idx & 31;
    int gdv = dv_base + dvl;
    if (gdv < Dv) {{
        st_out_ptr[size_t(gdv) * Dk + {kb} + dkl] = static_cast<StT>(sh_x[idx]);
    }}
}}
threadgroup_barrier(mem_flags::mem_threadgroup);""")

    return f"""
constexpr int C = 32;
constexpr int kThreads = 128;
uint tid = thread_position_in_threadgroup.x;
uint sg = tid >> 5;
uint dv_tile = thread_position_in_grid.y;
uint n = thread_position_in_grid.z;

int T = int(dims[0]);
int Nc = int(dims[1]);
uint b_idx = n / Hv;
uint hv_idx = n % Hv;
uint hk_idx = hv_idx / (Hv / Hk);
int dv_base = int(dv_tile) * 32;

threadgroup float sh_x[C * 32];
threadgroup float sh_dt[32 * C];
threadgroup float sh_head[C];
threadgroup float sh_tail[C];

int qk_t_stride = Hk * Dk;
int vy_t_stride = Hv * Dv;
auto q_base = q + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto k_base = k + (size_t(b_idx) * size_t(T) * Hk + hk_idx) * Dk;
auto v_base = v + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;
auto y_base = y + (size_t(b_idx) * size_t(T) * Hv + hv_idx) * Dv;

{s_decls}
{init_block}

for (int c = 0; c < Nc; ++c) {{
    int t0 = c * C;
    size_t chunk_flat = size_t(n) * size_t(Nc) + size_t(c);

    if (int(tid) < C) {{
        sh_head[tid] = in_head[chunk_flat * C + tid];
        sh_tail[tid] = in_tail[chunk_flat * C + tid];
    }}

    {{
        simdgroup_matrix<float, 8, 8> acc_z_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_z_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_z_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_z_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{"".join(sk_parts)}
        simdgroup_store(acc_z_0, &sh_dt[sg * 8 * 32 + 0], 32);
        simdgroup_store(acc_z_1, &sh_dt[sg * 8 * 32 + 8], 32);
        simdgroup_store(acc_z_2, &sh_dt[sg * 8 * 32 + 16], 32);
        simdgroup_store(acc_z_3, &sh_dt[sg * 8 * 32 + 24], 32);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * C; idx += kThreads) {{
        int dvl = idx >> 5;
        int ci = idx & 31;
        int tt = t0 + ci;
        int gdv = dv_base + dvl;
        float vv = (tt < T && gdv < Dv) ? float(v_base[size_t(tt) * vy_t_stride + gdv]) : 0.0f;
        sh_dt[idx] = vv - sh_head[ci] * sh_dt[idx];
        sh_x[idx] = in_Ab[chunk_flat * size_t(C * C) + idx];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {{
        simdgroup_matrix<float, 8, 8> acc_dt_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_dt_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_dt_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_dt_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{chr(10).join(ab_muls)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc_dt_0, &sh_dt[sg * 8 * 32 + 0], 32);
        simdgroup_store(acc_dt_1, &sh_dt[sg * 8 * 32 + 8], 32);
        simdgroup_store(acc_dt_2, &sh_dt[sg * 8 * 32 + 16], 32);
        simdgroup_store(acc_dt_3, &sh_dt[sg * 8 * 32 + 24], 32);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {{
        simdgroup_matrix<float, 8, 8> acc_y_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_y_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_y_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_y_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{"".join(sq_parts)}
        for (int idx = int(tid); idx < C * C; idx += kThreads) {{
            sh_x[idx] = in_QK_g[chunk_flat * size_t(C * C) + idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(qkg_muls)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc_y_0, &sh_x[sg * 8 * 32 + 0], 32);
        simdgroup_store(acc_y_1, &sh_x[sg * 8 * 32 + 8], 32);
        simdgroup_store(acc_y_2, &sh_x[sg * 8 * 32 + 16], 32);
        simdgroup_store(acc_y_3, &sh_x[sg * 8 * 32 + 24], 32);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * C; idx += kThreads) {{
        int ci = idx >> 5;
        int dvl = idx & 31;
        int tt = t0 + ci;
        int gdv = dv_base + dvl;
        if (tt < T && gdv < Dv) {{
            y_base[size_t(tt) * vy_t_stride + gdv] = static_cast<InT>(sh_x[dvl * 32 + ci]);
        }}
    }}

    for (int idx = int(tid); idx < 32 * C; idx += kThreads) {{
        sh_dt[idx] *= sh_tail[idx & 31];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cdec = in_chunk_decay[chunk_flat];
{decay_lines}
{"".join(upd_parts)}
}}

auto st_out_ptr = state_out + size_t(n) * size_t(Dv) * size_t(Dk);
{"".join(store_parts)}
"""


_GDN_CHUNK_WY_PREP_KERNEL: Any = None
_GDN_CHUNK_WY_SCAN_KERNELS: dict[tuple[bool, int], Any] = {}


def _get_gdn_chunk_wy_prep_kernel() -> Any:
    global _GDN_CHUNK_WY_PREP_KERNEL
    if _GDN_CHUNK_WY_PREP_KERNEL is None and mx.metal.is_available():
        _GDN_CHUNK_WY_PREP_KERNEL = mx.fast.metal_kernel(
            name="fast_gdn_chunk_wy_prep_c32",
            input_names=["q", "k", "g", "beta", "dims"],
            output_names=["out_Ab", "out_QK_g", "out_head", "out_tail", "out_chunk_decay"],
            header=_GDN_CHUNK_WY_HEADER,
            source=_GDN_CHUNK_WY_PREP_SOURCE,
        )
    return _GDN_CHUNK_WY_PREP_KERNEL


def _get_gdn_chunk_wy_scan_kernel(*, has_state: bool, dk: int = _GDN_CHUNK_WY_MAX_DK) -> Any:
    dk_i = int(dk)
    key = (bool(has_state), dk_i)
    kern = _GDN_CHUNK_WY_SCAN_KERNELS.get(key)
    if kern is None and mx.metal.is_available():
        in_names = ["q", "k", "v", "in_Ab", "in_QK_g", "in_head", "in_tail", "in_chunk_decay"]
        if key[0]:
            in_names.append("state_in")
        in_names.append("dims")
        kern = mx.fast.metal_kernel(
            name=f"fast_gdn_chunk_wy_scan_c32_d{dk_i}{'_s' if key[0] else '_z'}",
            input_names=in_names,
            output_names=["y", "state_out"],
            header=_GDN_CHUNK_WY_HEADER,
            source=_build_gdn_chunk_wy_scan_source(has_state=key[0], dk=dk_i),
        )
        _GDN_CHUNK_WY_SCAN_KERNELS[key] = kern
    return kern


def normalize_gdn_chunkwise_wy_mode(mode: bool | str) -> bool | str:
    """Validate and normalize `chunkwise_wy` (`bool`, `'auto'`, `'on'`, `'off'`, or aliases)."""
    if isinstance(mode, bool):
        return mode
    if isinstance(mode, str):
        norm = mode.strip().lower()
        if norm in ("on", "true", "1", "yes"):
            return "on"
        if norm in ("off", "false", "0", "no"):
            return "off"
        if norm == "auto":
            return "auto"
    raise ValueError(f"chunkwise_wy must be 'auto', 'on', 'off', or bool; got {mode!r}")


def gdn_chunkwise_wy_should_auto(
    *,
    t_len: int,
    dk: int,
    dv: int,
    batch_size: int = 1,
    state_mode: str = "fp32",
    apple10_nax: bool | None = None,
    has_seg_flags: bool = False,
) -> bool:
    """Auto-crossover policy for zero-spill Chunkwise WY GDN prefill (`fs-3b5m` / `fs-r4vz`).

    Stays fail-closed (`False`) on both Apple9 (M4 Pro) and Apple10 (M5 NAX):
    - **Apple9 (M4 Pro):** Live paired ABBA across 37 shapes in `fast-pplx`, `fast-qwen3`, and
      `fast-decision-models` (`B=1..8`, `T=128..4096`, FP16/BF16, unmasked & `seg_flags`,
      FP32/INT8/EF4) confirmed `0.400x–0.713x` vs register-resident `GdnDecodeShared` /
      `mx.fast.gated_delta_update`.
    - **Apple10 (Base M5, macOS 27.2.1, MLX 0.32.5, `fs-3b5m` Part B):** All 14 audited WY
      Metal variants compiled with `0 B` Apple10 Mach-O stack spill and `const_device_violation=False`
      (`prep` `8,720 B` TG, `scan` `8,448 B` TG), `y_SNR=93.3–132.3 dB`, FP32 `S_SNR=138.5–139.1 dB`,
      `int8_ef4` `S_SNR=66.99 dB` (exact match to `GdnDecodeShared`), `0.0` `seg_flags` cross-doc
      leak, and `swap_delta=-72.00 MiB`. Across 117 paired ABBA/ABC-CBA configurations
      (`B=1..16`, `T=128..4096`, `Hk in {8,16}`, `Hv in {16,32}`, `Dk=Dv=128`, FP16/BF16,
      carried & `state=None`, unmasked & `seg_flags`, `fp32`/`bf16`/`int8_blk32`/`int8_ef4`),
      **`0/117` reached the `>= 1.15x` auto-enable gate** (max `0.90x` vs `GdnDecodeShared`,
      max `0.69x` vs native `mx.fast.gated_delta_update`):
      * `fast-pplx` (`Hk=8, Hv=16, FP16`): `0.73x–0.90x` (`fp32`), `0.36x–0.73x` (`int8_blk32`),
        `0.61x–0.77x` (`seg_flags`) vs `GdnDecodeShared`.
      * `fast-pplx-0.6B` / `Kev-0.8B` (`Hk=16, Hv=16, FP16/BF16`): `0.73x–0.88x` vs
        `GdnDecodeShared`, `0.48x–0.69x` vs `mx.fast.gated_delta_update` (`0.68x` on `int8_blk32`).
      * `fast-qwen3` / `fast-qwen4` (`Hk=16, Hv=32, BF16`): `0.74x–0.82x` vs `GdnDecodeShared`
        and `0.46x–0.60x` vs `mx.fast.gated_delta_update` (`fp32`/`bf16`), and `0.16x–0.66x` vs
        fused `GdnDecodeShared` (`0.55x–0.92x` vs `mx.fast` + requant) on `int8_ef4`.
      Roofline cause: FP32 `simdgroup_matrix<float, 8, 8>` shares Apple10 FP32 SIMD ALUs with
      scalar `GdnDecodeShared` (no NAX matmul boost; at `B=8, T=1024, Hv=32`, `scan=15.69 ms`
      alone exceeds `GdnDecodeShared=14.41 ms`, plus `prep=2.89 ms` and `Ab`/`QK_g` DRAM traffic),
      native `mx.fast.gated_delta_update` (`8.54–8.69 ms`) uses reduced-precision NAX (`~60 dB`
      `S_SNR`), and `int8_*` modes incur unfused dequant/quant overhead vs register-fused
      `GdnDecodeShared`. Explicit `chunkwise_wy="on"` / `FAST_SILICON_GDN_CHUNKWISE_WY=1` remains
      supported for opt-in full-FP32 (`~139 dB`) chunked WY runs.
    """
    _ = (t_len, dk, dv, batch_size, state_mode, apple10_nax, has_seg_flags)
    return False


def resolve_gdn_chunkwise_wy(
    mode: bool | str = "auto",
    *,
    t_len: int,
    exact_order: bool,
    has_mask: bool,
    dk: int,
    dv: int,
    min_t: int = GDN_CHUNKWISE_WY_MIN_T,
    batch_size: int = 1,
    state_mode: str = "fp32",
    apple10_nax: bool | None = None,
    has_seg_flags: bool = False,
) -> bool:
    """Resolve whether to route GDN prefill through fused Chunkwise WY Metal kernels.

    Never engages when `exact_order=True`, `has_mask=True` (unmapped raw mask), `t_len < min_t`,
    or unsupported shapes. In `"auto"` mode, respects `FAST_SILICON_GDN_CHUNKWISE_WY` (or alias
    `FAST_SILICON_GDN_WY`), fails closed (`False`) on unrecognized env values, and delegates
    unset/`"auto"` to `gdn_chunkwise_wy_should_auto(...)`.
    """
    norm = normalize_gdn_chunkwise_wy_mode(mode)
    if isinstance(norm, bool):
        requested = norm
    elif norm == "on":
        requested = True
    elif norm == "off":
        requested = False
    else:
        env = os.environ.get("FAST_SILICON_GDN_CHUNKWISE_WY", "").strip().lower()
        if not env:
            env = os.environ.get("FAST_SILICON_GDN_WY", "").strip().lower()
        if env in ("1", "true", "on", "yes"):
            requested = True
        elif env in ("0", "false", "off", "no"):
            requested = False
        elif env in ("", "auto"):
            requested = gdn_chunkwise_wy_should_auto(
                t_len=int(t_len),
                dk=int(dk),
                dv=int(dv),
                batch_size=int(batch_size),
                state_mode=str(state_mode),
                apple10_nax=apple10_nax,
                has_seg_flags=bool(has_seg_flags),
            )
        else:
            requested = False

    if not requested:
        return False
    if exact_order or has_mask:
        return False
    if int(t_len) < int(min_t):
        return False
    if not (32 <= int(dk) <= _GDN_CHUNK_WY_MAX_DK and int(dk) % 32 == 0 and int(dv) >= 1):
        return False
    return True


def _gdn_chunkwise_wy_fallback(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g_f32: mx.array,
    beta_f32: mx.array,
    state_f32: mx.array | None,
    *,
    in_dtype: mx.Dtype,
    chunk_size: int = _GDN_CHUNK_WY_C,
) -> tuple[mx.array, mx.array]:
    """Exact FP32 Chunkwise WY reference (CPU/fallback) with strictly forward log-decay."""
    q_np = np.asarray(q.astype(mx.float32))  # guard: allow-fp32
    k_np = np.asarray(k.astype(mx.float32))  # guard: allow-fp32
    v_np = np.asarray(v.astype(mx.float32))  # guard: allow-fp32
    g_np = np.asarray(g_f32)
    b_np = np.asarray(beta_f32)
    b_sz, t_len, hk, dk = q_np.shape
    hv, dv = v_np.shape[2], v_np.shape[3]
    s_arr = (
        np.zeros((b_sz, hv, dv, dk), dtype=np.float32)
        if state_f32 is None
        else np.asarray(state_f32).copy()
    )
    y_arr = np.zeros((b_sz, t_len, hv, dv), dtype=np.float32)
    c_sz = int(chunk_size)
    n_chunks = (t_len + c_sz - 1) // c_sz
    ratio = hv // hk
    for b_i in range(b_sz):
        for hv_i in range(hv):
            hk_i = hv_i // ratio
            s_cur = s_arr[b_i, hv_i]
            for c_i in range(n_chunks):
                t0 = c_i * c_sz
                t1 = min(t_len, t0 + c_sz)
                seg_l = t1 - t0
                qc = np.zeros((c_sz, dk), dtype=np.float32)
                kc = np.zeros((c_sz, dk), dtype=np.float32)
                vc = np.zeros((c_sz, dv), dtype=np.float32)
                lg = np.zeros((c_sz,), dtype=np.float32)
                bc = np.zeros((c_sz,), dtype=np.float32)
                qc[:seg_l] = q_np[b_i, t0:t1, hk_i]
                kc[:seg_l] = k_np[b_i, t0:t1, hk_i]
                vc[:seg_l] = v_np[b_i, t0:t1, hv_i]
                g_seg = g_np[b_i, t0:t1, hv_i]
                lg[:seg_l] = np.where(
                    g_seg <= 0.0,
                    np.float32(_GDN_CHUNK_WY_ZERO_LOG_G),
                    np.log(np.maximum(g_seg, _TREE_WY_LOG_G_FLOOR)),
                )
                bc[:seg_l] = b_np[b_i, t0:t1, hv_i]

                kk = kc @ kc.T
                qk = qc @ kc.T
                m_mat = np.eye(c_sz, dtype=np.float32)
                qkg = np.zeros((c_sz, c_sz), dtype=np.float32)
                head = np.zeros((c_sz,), dtype=np.float32)
                tail = np.zeros((c_sz,), dtype=np.float32)
                for row_i in range(c_sz):
                    qkg[row_i, row_i] = qk[row_i, row_i]
                    acc_lg = 0.0
                    for col_j in range(row_i - 1, -1, -1):
                        acc_lg += float(lg[col_j + 1])
                        gam = 0.0 if acc_lg <= _GDN_CHUNK_WY_FTZ_LOG_G else math.exp(acc_lg)
                        m_mat[row_i, col_j] = bc[row_i] * gam * kk[row_i, col_j]
                        qkg[row_i, col_j] = gam * qk[row_i, col_j]
                        if row_i == c_sz - 1:
                            tail[col_j] = gam
                    h_lg = acc_lg + float(lg[0])
                    head[row_i] = 0.0 if h_lg <= _GDN_CHUNK_WY_FTZ_LOG_G else math.exp(h_lg)
                tail[c_sz - 1] = 1.0
                c_decay = float(head[c_sz - 1])

                a_inv = np.eye(c_sz, dtype=np.float32)
                for row_i in range(c_sz):
                    for col_j in range(row_i - 1, -1, -1):
                        a_inv[row_i, col_j] = -float(
                            np.dot(a_inv[row_i, col_j + 1 : row_i + 1], m_mat[col_j + 1 : row_i + 1, col_j])
                        )
                ab = a_inv * bc[None, :]
                delta = ab @ (vc - (kc @ s_cur.T) * head[:, None])
                y_c = (qc * head[:, None]) @ s_cur.T + qkg @ delta
                y_arr[b_i, t0:t1, hv_i] = y_c[:seg_l]
                s_cur = c_decay * s_cur + (delta * tail[:, None]).T @ kc
            s_arr[b_i, hv_i] = s_cur
    return mx.array(y_arr, dtype=mx.float32).astype(in_dtype), mx.array(s_arr, dtype=mx.float32)  # guard: allow-fp32


def gdn_chunkwise_wy_prefill(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | tuple[mx.array, ...] | None = None,
    *,
    state_mode: str = "fp32",
    use_kernel: bool = True,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    """Run GatedDeltaNet prefill via zero-spill associative Metal Chunkwise WY (`C=32`, FP32 `g` & `S`).

    - Kernel 1 (`prep`, `0 B` spill, `8.7 KiB` TG): 4-SG parallel `KK^T`, `QK^T`, strictly-forward
      log-decay `Gamma` (with bitwise NaN propagation and `g <= 0 -> -1000` reset flush-to-zero),
      and SIMD-broadcast unit lower-triangular inversion `A_beta = M^{-1} * diag(beta)` without
      materializing `W` or `U`.
    - Kernel 2 (`scan`, `0 B` spill, `8.4 KiB` TG): holds `S` resident in named FP32
      `simdgroup_matrix<float, 8, 8>` registers across all `Nc` chunks with `.thread_elements()`
      scalar decay and associative `Delta^T = (V^T - (S @ K^T) * head) @ A_beta^T` + `10/16`
      lower-triangular MMA pruning (`4.5x` less intermediate DRAM than materialized `W`/`U`).
    """
    mode = normalize_gdn_state_mode(state_mode)
    if g.ndim == 4 and int(g.shape[-1]) == 1:
        g = mx.squeeze(g, axis=-1)
    if beta.ndim == 4 and int(beta.shape[-1]) == 1:
        beta = mx.squeeze(beta, axis=-1)

    b_sz, t_len, hk, dk = (int(d) for d in q.shape)
    hv, dv = int(v.shape[2]), int(v.shape[3])
    in_dtype = q.dtype
    if t_len == 0 or b_sz == 0:
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), _state_for_mode(
            b_sz, hv, dv, dk, state, mode
        )
    if hv % hk != 0:
        raise ValueError(f"Hv ({hv}) must be divisible by Hk ({hk})")

    q_c = mx.contiguous(q)
    k_c = mx.contiguous(k if k.dtype == in_dtype else k.astype(in_dtype))
    v_c = mx.contiguous(v if v.dtype == in_dtype else v.astype(in_dtype))
    g_f32 = mx.contiguous(g if g.dtype == mx.float32 else g.astype(mx.float32))  # guard: allow-fp32
    beta_f32 = mx.contiguous(beta if beta.dtype == mx.float32 else beta.astype(mx.float32))  # guard: allow-fp32

    if state is None:
        state_f32: mx.array | None = None
    elif isinstance(state, tuple):
        state_f32 = mx.contiguous(dequantize_gdn_state(state, dtype=mx.float32))  # guard: allow-fp32
    else:
        state_f32 = mx.contiguous(state if state.dtype == mx.float32 else state.astype(mx.float32))  # guard: allow-fp32

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    can_metal = (
        use_kernel
        and on_gpu
        and 32 <= dk <= _GDN_CHUNK_WY_MAX_DK
        and (dk % 32 == 0)
        and dv >= 1
        and g_f32.ndim == 3
    )
    if not can_metal:
        y_fb, st_fb_f32 = _gdn_chunkwise_wy_fallback(
            q_c, k_c, v_c, g_f32, beta_f32, state_f32, in_dtype=in_dtype
        )
        return y_fb, _state_for_mode(b_sz, hv, dv, dk, st_fb_f32, mode)

    prep = _get_gdn_chunk_wy_prep_kernel()
    has_state = state_f32 is not None
    scan = _get_gdn_chunk_wy_scan_kernel(has_state=has_state, dk=dk)
    assert prep is not None and scan is not None

    c_sz = _GDN_CHUNK_WY_C
    n_chunks = (t_len + c_sz - 1) // c_sz
    n_heads = b_sz * hv
    dims = mx.array([t_len, n_chunks], dtype=mx.int32)

    ab_arr, qkg_arr, head_arr, tail_arr, cdec_arr = prep(  # guard: allow-fp32
        inputs=[q_c, k_c, g_f32, beta_f32, dims],
        template=[("InT", in_dtype), ("Dk", dk), ("Hk", hk), ("Hv", hv)],
        grid=(128, n_chunks, n_heads),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (n_heads * n_chunks, c_sz, c_sz),
            (n_heads * n_chunks, c_sz, c_sz),
            (n_heads * n_chunks, c_sz),
            (n_heads * n_chunks, c_sz),
            (n_heads * n_chunks,),
        ],
        output_dtypes=[mx.float32] * 5,
    )

    st_out_dt = mx.bfloat16 if mode == "bf16" else mx.float32  # guard: allow-fp32
    scan_inputs: list[Any] = [q_c, k_c, v_c, ab_arr, qkg_arr, head_arr, tail_arr, cdec_arr]
    if has_state:
        assert state_f32 is not None
        scan_inputs.append(state_f32)
    scan_inputs.append(dims)

    y_out, st_out = scan(  # guard: allow-fp32
        inputs=scan_inputs,
        template=[("InT", in_dtype), ("StT", st_out_dt), ("Dk", dk), ("Dv", dv), ("Hk", hk), ("Hv", hv)],
        grid=(128, (dv + 31) // 32, n_heads),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, t_len, hv, dv), (b_sz, hv, dv, dk)],
        output_dtypes=[in_dtype, st_out_dt],
    )
    if mode in GDN_BLK32_STATE_MODES:
        return y_out, _state_for_mode(b_sz, hv, dv, dk, st_out, mode)
    return y_out, st_out


# =============================================================================
# Promoted NemoChonk / Mistral-5 Primitives (`fs-p8gt` Part A):
#   1. TG-staged register-resident vectorized FP32-decay Rank-3 Householder GDP
#      (`gdp_r3_delta_update`: `TILE_ROWS=8` prefill & `TILE_ROWS=1` decode,
#      strictly FP32 `g_tok`, `beta_exp`, and recurrent `state`, `0 B` spill).
#   2. Fused 3-stream retention-gated `wide_residual` (`wide_residual_read_norm`,
#      `wide_residual_write`, `wide_residual_write_dual_read_norm`, FP32 logits
#      honoring FMA #140, `0 B` spill).
#   3. Bit-level IEEE NaN-safe `clamped_squared_relu` (`clamped_squared_relu`,
#      honoring `fs-snqf` strict AIR contracts, `0 B` spill).
#   4. `build_gdp_r3_spill_specs()` for offline Apple9 + Apple10 `spill_guard`.
# =============================================================================

GDP_R3_NUM_HOUSEHOLDER: int = 3
GDP_R3_DEFAULT_PREFILL_TILE_ROWS: int = 8
CLAMPED_SQUARED_RELU_DEFAULT_LIMIT: float = 16.0
WIDE_RESIDUAL_NUM_STREAMS: int = 3
WIDE_RESIDUAL_DEFAULT_MAX_FORGET: float = 0.1

_GDP_R3_VEC_TG_SOURCE = """
#pragma clang fp reassociate(off)
constexpr int kThreads = 128;
constexpr int kLanesPerRow = 8;
constexpr int kSgs = 4;
constexpr int kRowsPerSg = 4;
static_assert(Dk == 128, "GDP R=3 TG kernel requires Dk == 128");
static_assert(TG_DV == 16, "TG_DV must equal 16");
static_assert(R == 3, "GDP R=3 TG kernel requires R == 3");

int seq_len = int(dims[0]);
uint tid = thread_position_in_threadgroup.x;
uint row_tile = thread_position_in_grid.y;
uint n = thread_position_in_grid.z;
uint b_idx = n / Hv;
uint hv_idx = n % Hv;
uint hk_idx = hv_idx / (Hv / Hk);

uint sg = tid >> 5;
uint lane = tid & 31u;
uint row_in_sg = lane >> 3;
uint lane_in_row = lane & 7u;

auto q_base = q_tok + (size_t(b_idx) * size_t(seq_len) * Hk + hk_idx) * Dk;
auto k_base = k_exp + (size_t(b_idx) * size_t(seq_len) * R * Hk + hk_idx) * Dk;
auto v_base = v_exp + (size_t(b_idx) * size_t(seq_len) * R * Hv + hv_idx) * Dv;
auto y_base = y + (size_t(b_idx) * size_t(seq_len) * Hv + hv_idx) * Dv;
auto g_base = g_tok + size_t(b_idx) * size_t(seq_len) * Hv + hv_idx;
auto beta_base = beta_exp + size_t(b_idx) * size_t(seq_len) * R * Hv + hv_idx;
static_assert(sizeof(*g_base) == sizeof(float), "g_tok must stay FP32 float");
static_assert(sizeof(*beta_base) == sizeof(float), "beta_exp must stay FP32 float");

alignas(16) threadgroup InT sh_q[TILE_ROWS * Dk];
alignas(16) threadgroup InT sh_k[TILE_ROWS * R * Dk];
threadgroup InT sh_v[TILE_ROWS * R * TG_DV];
threadgroup float sh_g[TILE_ROWS];
threadgroup float sh_beta[TILE_ROWS * R];

int ldv = int(sg) * kRowsPerSg + int(row_in_sg);
int rdv = int(row_tile) * TG_DV + ldv;
int dv_tile_base = int(row_tile) * TG_DV;
int l4 = int(lane_in_row) * 4;

float4 st0 = float4(0.0f);
float4 st1 = float4(0.0f);
float4 st2 = float4(0.0f);
float4 st3 = float4(0.0f);
if (HAS_STATE && rdv < Dv) {
    auto rs = state_in + (size_t(n) * Dv + rdv) * Dk;
    st0 = _gdn_load_f4(rs + 0 * 32 + l4);
    st1 = _gdn_load_f4(rs + 1 * 32 + l4);
    st2 = _gdn_load_f4(rs + 2 * 32 + l4);
    st3 = _gdn_load_f4(rs + 3 * 32 + l4);
}

int qk_stride = Hk * Dk;
int vy_stride = Hv * Dv;
constexpr int kQkVecs = Dk / 4;
constexpr int kVVecs = TG_DV / 4;

for (int t_base = 0; t_base < seq_len; t_base += TILE_ROWS) {
    int tile_rows = min(TILE_ROWS, seq_len - t_base);

    int total_q4 = tile_rows * kQkVecs;
    for (int idx4 = int(tid); idx4 < total_q4; idx4 += kThreads) {
        int tr = idx4 >> 5;
        int d = (idx4 & 31) * 4;
        size_t src = size_t(t_base + tr) * size_t(qk_stride) + size_t(d);
        sh_q[tr * Dk + d + 0] = q_base[src + 0];
        sh_q[tr * Dk + d + 1] = q_base[src + 1];
        sh_q[tr * Dk + d + 2] = q_base[src + 2];
        sh_q[tr * Dk + d + 3] = q_base[src + 3];
    }
    int total_k4 = tile_rows * R * kQkVecs;
    for (int idx4 = int(tid); idx4 < total_k4; idx4 += kThreads) {
        int sr = idx4 >> 5;
        int d = (idx4 & 31) * 4;
        size_t src = (size_t(t_base) * size_t(R) + size_t(sr)) * size_t(qk_stride) + size_t(d);
        sh_k[sr * Dk + d + 0] = k_base[src + 0];
        sh_k[sr * Dk + d + 1] = k_base[src + 1];
        sh_k[sr * Dk + d + 2] = k_base[src + 2];
        sh_k[sr * Dk + d + 3] = k_base[src + 3];
    }
    int total_v4 = tile_rows * R * kVVecs;
    for (int idx4 = int(tid); idx4 < total_v4; idx4 += kThreads) {
        int sr = idx4 >> 2;
        int dv_off = (idx4 & 3) * 4;
        int grdv = dv_tile_base + dv_off;
        size_t src = (size_t(t_base) * size_t(R) + size_t(sr)) * size_t(vy_stride) + size_t(grdv);
        sh_v[sr * TG_DV + dv_off + 0] = (grdv + 0 < Dv) ? v_base[src + 0] : static_cast<InT>(0);
        sh_v[sr * TG_DV + dv_off + 1] = (grdv + 1 < Dv) ? v_base[src + 1] : static_cast<InT>(0);
        sh_v[sr * TG_DV + dv_off + 2] = (grdv + 2 < Dv) ? v_base[src + 2] : static_cast<InT>(0);
        sh_v[sr * TG_DV + dv_off + 3] = (grdv + 3 < Dv) ? v_base[src + 3] : static_cast<InT>(0);
    }
    if (int(tid) < tile_rows) {
        sh_g[tid] = g_base[size_t(t_base + int(tid)) * size_t(Hv)];
    }
    if (int(tid) < tile_rows * R) {
        sh_beta[tid] = beta_base[(size_t(t_base) * size_t(R) + size_t(tid)) * size_t(Hv)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int tr = 0; tr < tile_rows; ++tr) {
        float gt = sh_g[tr];
        st0 *= gt;
        st1 *= gt;
        st2 *= gt;
        st3 *= gt;

        #pragma unroll
        for (int hh = 0; hh < R; ++hh) {
            int sr = tr * R + hh;
            const threadgroup InT* kr = sh_k + sr * Dk;
            float4 k0 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(kr + 0 * 32 + l4));
            float4 k1 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(kr + 1 * 32 + l4));
            float4 k2 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(kr + 2 * 32 + l4));
            float4 k3 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(kr + 3 * 32 + l4));

            float4 kv4 = metal::fma(st0, k0, metal::fma(st1, k1, metal::fma(st2, k2, st3 * k3)));
            float kv_mem = (kv4.x + kv4.y) + (kv4.z + kv4.w);
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);

            float delta = (float(sh_v[sr * TG_DV + ldv]) - kv_mem) * sh_beta[sr];
            st0 = metal::fma(k0, delta, st0);
            st1 = metal::fma(k1, delta, st1);
            st2 = metal::fma(k2, delta, st2);
            st3 = metal::fma(k3, delta, st3);
        }

        const threadgroup InT* qr = sh_q + tr * Dk;
        float4 q0 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(qr + 0 * 32 + l4));
        float4 q1 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(qr + 1 * 32 + l4));
        float4 q2 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(qr + 2 * 32 + l4));
        float4 q3 = float4(*reinterpret_cast<const threadgroup vec<InT, 4>*>(qr + 3 * 32 + l4));

        float4 out4 = metal::fma(st0, q0, metal::fma(st1, q1, metal::fma(st2, q2, st3 * q3)));
        float out_val = (out4.x + out4.y) + (out4.z + out4.w);
        out_val += simd_shuffle_xor(out_val, 1);
        out_val += simd_shuffle_xor(out_val, 2);
        out_val += simd_shuffle_xor(out_val, 4);

        if (lane_in_row == 0 && rdv < Dv) {
            y_base[size_t(t_base + tr) * size_t(vy_stride) + rdv] = static_cast<InT>(out_val);
        }
    }
    if (t_base + TILE_ROWS < seq_len) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

if (rdv < Dv) {
    auto ws = state_out + (size_t(n) * Dv + rdv) * Dk;
    *reinterpret_cast<device float4*>(ws + 0 * 32 + l4) = st0;
    *reinterpret_cast<device float4*>(ws + 1 * 32 + l4) = st1;
    *reinterpret_cast<device float4*>(ws + 2 * 32 + l4) = st2;
    *reinterpret_cast<device float4*>(ws + 3 * 32 + l4) = st3;
}
"""

_WIDE_RESIDUAL_HEADER = """
inline float _wr_sigmoid_f32(float x) {
    bool x_ord = (as_type<uint>(x) & 0x7fffffffu) <= 0x7f800000u;
    if (x_ord && x < -80.0f) return 0.0f;
    if (x_ord && x > 80.0f) return 1.0f;
    return 1.0f / (1.0f + metal::precise::exp(-x));
}
"""

_WIDE_RESIDUAL_READ_NORM_SOURCE = """
constexpr int kThreads = 256;
constexpr int kSgs = kThreads / 32;
uint tid = thread_position_in_threadgroup.x;
uint sg = tid >> 5;
uint lane = tid & 31u;
uint row = thread_position_in_grid.y;

static_assert(sizeof(*read_logit) == sizeof(float), "wide_residual read_logit must stay FP32 float");
float r0 = _wr_sigmoid_f32(read_logit[0]);
float r1 = _wr_sigmoid_f32(read_logit[1]);
float r2 = _wr_sigmoid_f32(read_logit[2]);
float eps = fparams[0];

threadgroup float sh_h[D_DIM];
threadgroup float sh_sg[kSgs];

size_t base = size_t(row) * size_t(3 * D_DIM);
auto s0 = streams + base;
auto s1 = s0 + D_DIM;
auto s2 = s1 + D_DIM;

float sum_sq = 0.0f;
for (int d = int(tid); d < D_DIM; d += kThreads) {
    float h = metal::fma(r0, float(s0[d]), metal::fma(r1, float(s1[d]), r2 * float(s2[d])));
    sh_h[d] = h;
    sum_sq = metal::fma(h, h, sum_sq);
}
sum_sq = simd_sum(sum_sq);
if (lane == 0u) {
    sh_sg[sg] = sum_sq;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float total_sq = simd_sum((lane < kSgs) ? sh_sg[lane] : 0.0f);
float inv_rms = metal::rsqrt(total_sq * (1.0f / float(D_DIM)) + eps);

auto y_row = out + size_t(row) * size_t(D_DIM);
for (int d = int(tid); d < D_DIM; d += kThreads) {
    y_row[d] = static_cast<InT>(sh_h[d] * inv_rms * float(norm_weight[d]));
}
"""

_WIDE_RESIDUAL_WRITE_SOURCE = """
uint tid = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
if (int(tid) >= D_DIM) return;

static_assert(sizeof(*retention_logit) == sizeof(float), "wide_residual retention_logit must stay FP32 float");
static_assert(sizeof(*write_logit) == sizeof(float), "wide_residual write_logit must stay FP32 float");
float max_forget = fparams[0];
float ret0 = 1.0f - max_forget * _wr_sigmoid_f32(-retention_logit[0]);
float ret1 = 1.0f - max_forget * _wr_sigmoid_f32(-retention_logit[1]);
float ret2 = 1.0f - max_forget * _wr_sigmoid_f32(-retention_logit[2]);
float w0 = 2.0f * _wr_sigmoid_f32(write_logit[0]);
float w1 = 2.0f * _wr_sigmoid_f32(write_logit[1]);
float w2 = 2.0f * _wr_sigmoid_f32(write_logit[2]);

size_t base = size_t(row) * size_t(3 * D_DIM) + size_t(tid);
float uv = float(update[size_t(row) * size_t(D_DIM) + size_t(tid)]);
streams_out[base + 0 * D_DIM] = static_cast<InT>(metal::fma(ret0, float(streams[base + 0 * D_DIM]), w0 * uv));
streams_out[base + 1 * D_DIM] = static_cast<InT>(metal::fma(ret1, float(streams[base + 1 * D_DIM]), w1 * uv));
streams_out[base + 2 * D_DIM] = static_cast<InT>(metal::fma(ret2, float(streams[base + 2 * D_DIM]), w2 * uv));
"""

_WIDE_RESIDUAL_WRITE_DUAL_READ_NORM_SOURCE = """
constexpr int kThreads = 256;
constexpr int kSgs = kThreads / 32;
uint tid = thread_position_in_threadgroup.x;
uint sg = tid >> 5;
uint lane = tid & 31u;
uint row = thread_position_in_grid.y;

static_assert(sizeof(*retention_logit) == sizeof(float), "wide_residual retention_logit must stay FP32 float");
static_assert(sizeof(*write_logit) == sizeof(float), "wide_residual write_logit must stay FP32 float");
static_assert(sizeof(*read_logit_a) == sizeof(float), "wide_residual read_logit_a must stay FP32 float");
static_assert(sizeof(*read_logit_b) == sizeof(float), "wide_residual read_logit_b must stay FP32 float");
float eps = fparams[0];
float max_forget = fparams[1];

float ret0 = 1.0f - max_forget * _wr_sigmoid_f32(-retention_logit[0]);
float ret1 = 1.0f - max_forget * _wr_sigmoid_f32(-retention_logit[1]);
float ret2 = 1.0f - max_forget * _wr_sigmoid_f32(-retention_logit[2]);

float w0 = 2.0f * _wr_sigmoid_f32(write_logit[0]);
float w1 = 2.0f * _wr_sigmoid_f32(write_logit[1]);
float w2 = 2.0f * _wr_sigmoid_f32(write_logit[2]);

float ra0 = _wr_sigmoid_f32(read_logit_a[0]);
float ra1 = _wr_sigmoid_f32(read_logit_a[1]);
float ra2 = _wr_sigmoid_f32(read_logit_a[2]);

float rb0 = _wr_sigmoid_f32(read_logit_b[0]);
float rb1 = _wr_sigmoid_f32(read_logit_b[1]);
float rb2 = _wr_sigmoid_f32(read_logit_b[2]);

threadgroup float sh_a[D_DIM];
threadgroup float sh_b[D_DIM];
threadgroup float sh_sg_a[kSgs];
threadgroup float sh_sg_b[kSgs];

size_t base = size_t(row) * size_t(3 * D_DIM);
auto x0 = streams + base;
auto x1 = x0 + D_DIM;
auto x2 = x1 + D_DIM;
auto o0 = streams_out + base;
auto o1 = o0 + D_DIM;
auto o2 = o1 + D_DIM;
auto u_row = update + size_t(row) * size_t(D_DIM);

float sq_a = 0.0f;
float sq_b = 0.0f;
for (int d = int(tid); d < D_DIM; d += kThreads) {
    float uv = float(u_row[d]);
    float n0 = metal::fma(ret0, float(x0[d]), w0 * uv);
    float n1 = metal::fma(ret1, float(x1[d]), w1 * uv);
    float n2 = metal::fma(ret2, float(x2[d]), w2 * uv);
    InT q0 = static_cast<InT>(n0);
    InT q1 = static_cast<InT>(n1);
    InT q2 = static_cast<InT>(n2);
    o0[d] = q0;
    o1[d] = q1;
    o2[d] = q2;
    float f0 = float(q0);
    float f1 = float(q1);
    float f2 = float(q2);

    float ha = metal::fma(ra0, f0, metal::fma(ra1, f1, ra2 * f2));
    float hb = metal::fma(rb0, f0, metal::fma(rb1, f1, rb2 * f2));
    sh_a[d] = ha;
    sh_b[d] = hb;
    sq_a = metal::fma(ha, ha, sq_a);
    sq_b = metal::fma(hb, hb, sq_b);
}

sq_a = simd_sum(sq_a);
sq_b = simd_sum(sq_b);
if (lane == 0u) {
    sh_sg_a[sg] = sq_a;
    sh_sg_b[sg] = sq_b;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_a = simd_sum((lane < kSgs) ? sh_sg_a[lane] : 0.0f);
float tot_b = simd_sum((lane < kSgs) ? sh_sg_b[lane] : 0.0f);
float inv_a = metal::rsqrt(tot_a * (1.0f / float(D_DIM)) + eps);
float inv_b = metal::rsqrt(tot_b * (1.0f / float(D_DIM)) + eps);

auto ya = out_a + size_t(row) * size_t(D_DIM);
auto yb = out_b + size_t(row) * size_t(D_DIM);
for (int d = int(tid); d < D_DIM; d += kThreads) {
    ya[d] = static_cast<InT>(sh_a[d] * inv_a * float(norm_weight_a[d]));
    yb[d] = static_cast<InT>(sh_b[d] * inv_b * float(norm_weight_b[d]));
}
"""

_CLAMPED_SQUARED_RELU_HEADER = """
inline float _act_clamped_squared_relu_f32(float x, float limit, float inv_limit) {
    uint ux = as_type<uint>(x);
    uint abs_u = ux & 0x7fffffffu;
    // Bit-level IEEE NaN propagation (prevents LLVM nnan folding to maxnum/minnum)
    if (abs_u > 0x7f800000u) {
        return x;
    }
    // Exact 0.0f for x <= 0 (including -0.0f and -inf) without calling tanh
    if (ux >= 0x80000000u || abs_u == 0u) {
        return 0.0f;
    }
    // Saturate +inf directly to limit^2
    if (abs_u == 0x7f800000u) {
        return limit * limit;
    }
    // Positive finite x: tanh(z) == 1.0f in IEEE FP32 for z >= 10.0f
    float z = x * inv_limit;
    float c = (z >= 10.0f) ? limit : (limit * metal::precise::tanh(z));
    return c * c;
}
"""

_CLAMPED_SQUARED_RELU_SOURCE = """
uint idx = thread_position_in_grid.x;
uint n = uint(dims[0]);
if (idx >= n) return;
float limit = fparams[0];
float inv_limit = fparams[1];
float xv = float(x[idx]);
out[idx] = static_cast<InT>(_act_clamped_squared_relu_f32(xv, limit, inv_limit));
"""

_GDP_R3_METAL_CACHE: dict[str, Any] = {}


def _compile_gdp_r3_cached(
    cache_key: str,
    *,
    name: str,
    input_names: list[str],
    output_names: list[str],
    header: str,
    source: str,
) -> Any:
    """Lazy-compile and cache promoted `fs-p8gt` Metal kernels via `mx.fast.metal_kernel`."""
    kern = _GDP_R3_METAL_CACHE.get(cache_key)
    if kern is None and mx.metal.is_available():
        kern = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=header,
            source=source,
            ensure_row_contiguous=True,
        )
        _GDP_R3_METAL_CACHE[cache_key] = kern
    return kern


def _get_gdp_r3_vec_tg_kernel() -> Any:
    return _compile_gdp_r3_cached(
        "gdp_r3_vec_tg",
        name="fast_shared_gdp_r3_vec_tg_fp32",
        input_names=["q_tok", "k_exp", "v_exp", "g_tok", "beta_exp", "state_in", "dims"],
        output_names=["y", "state_out"],
        header=_GDN_STATE_LOAD_HEADER,
        source=_GDP_R3_VEC_TG_SOURCE,
    )


def _get_wide_residual_read_norm_kernel() -> Any:
    return _compile_gdp_r3_cached(
        "wide_res_read_norm",
        name="fast_shared_wide_residual_read_norm",
        input_names=["streams", "read_logit", "norm_weight", "fparams"],
        output_names=["out"],
        header=_WIDE_RESIDUAL_HEADER,
        source=_WIDE_RESIDUAL_READ_NORM_SOURCE,
    )


def _get_wide_residual_write_kernel() -> Any:
    return _compile_gdp_r3_cached(
        "wide_res_write",
        name="fast_shared_wide_residual_write",
        input_names=["streams", "update", "retention_logit", "write_logit", "fparams"],
        output_names=["streams_out"],
        header=_WIDE_RESIDUAL_HEADER,
        source=_WIDE_RESIDUAL_WRITE_SOURCE,
    )


def _get_wide_residual_write_dual_read_norm_kernel() -> Any:
    return _compile_gdp_r3_cached(
        "wide_res_write_dual_read_norm",
        name="fast_shared_wide_residual_write_dual_read_norm",
        input_names=[
            "streams",
            "update",
            "retention_logit",
            "write_logit",
            "read_logit_a",
            "norm_weight_a",
            "read_logit_b",
            "norm_weight_b",
            "fparams",
        ],
        output_names=["streams_out", "out_a", "out_b"],
        header=_WIDE_RESIDUAL_HEADER,
        source=_WIDE_RESIDUAL_WRITE_DUAL_READ_NORM_SOURCE,
    )


def _get_clamped_squared_relu_kernel() -> Any:
    return _compile_gdp_r3_cached(
        "clamped_squared_relu",
        name="fast_shared_clamped_squared_relu_nan_safe",
        input_names=["x", "fparams", "dims"],
        output_names=["out"],
        header=_CLAMPED_SQUARED_RELU_HEADER,
        source=_CLAMPED_SQUARED_RELU_SOURCE,
    )


def _validate_gdp_r3_shapes(
    q_tok: mx.array,
    k_exp: mx.array,
    v_exp: mx.array,
    g_tok: mx.array,
    beta_exp: mx.array,
    state: mx.array | None,
    r_cnt: int,
) -> tuple[int, int, int, int, int, int]:
    if q_tok.ndim != 4 or k_exp.ndim != 4 or v_exp.ndim != 4:
        raise ValueError(
            f"Expected 4D q_tok/k_exp/v_exp, got q={q_tok.shape}, k={k_exp.shape}, v={v_exp.shape}"
        )
    if g_tok.ndim != 3 or beta_exp.ndim != 3:
        raise ValueError(
            f"Expected 3D g_tok/beta_exp (or 4D with trailing 1), got g={g_tok.shape}, beta={beta_exp.shape}"
        )
    b_sz, t_len, hk, dk = (int(d) for d in q_tok.shape)
    hv, dv = int(v_exp.shape[2]), int(v_exp.shape[3])
    if r_cnt < 1:
        raise ValueError(f"num_householder must be >= 1, got {r_cnt}")
    if hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0:
        raise ValueError(f"Head counts and dims must be positive, got Hk={hk}, Hv={hv}, Dk={dk}, Dv={dv}")
    if hv % hk != 0:
        raise ValueError(f"Hv ({hv}) must be divisible by Hk ({hk})")
    exp_k = (b_sz, t_len * r_cnt, hk, dk)
    exp_v = (b_sz, t_len * r_cnt, hv, dv)
    exp_g = (b_sz, t_len, hv)
    exp_beta = (b_sz, t_len * r_cnt, hv)
    if tuple(int(d) for d in k_exp.shape) != exp_k:
        raise ValueError(f"Expected k_exp shape {exp_k}, got {tuple(int(d) for d in k_exp.shape)}")
    if tuple(int(d) for d in v_exp.shape) != exp_v:
        raise ValueError(f"Expected v_exp shape {exp_v}, got {tuple(int(d) for d in v_exp.shape)}")
    if tuple(int(d) for d in g_tok.shape) != exp_g:
        raise ValueError(f"Expected g_tok shape {exp_g}, got {tuple(int(d) for d in g_tok.shape)}")
    if tuple(int(d) for d in beta_exp.shape) != exp_beta:
        raise ValueError(f"Expected beta_exp shape {exp_beta}, got {tuple(int(d) for d in beta_exp.shape)}")
    if state is not None:
        exp_st = (b_sz, hv, dv, dk)
        if tuple(int(d) for d in state.shape) != exp_st:
            raise ValueError(f"Expected state shape {exp_st}, got {tuple(int(d) for d in state.shape)}")
    return b_sz, t_len, hk, dk, hv, dv


def gdp_r3_delta_update_fallback(
    q_tok: mx.array,
    k_exp: mx.array,
    v_exp: mx.array,
    g_tok: mx.array,
    beta_exp: mx.array,
    state: mx.array | None = None,
    *,
    num_householder: int = GDP_R3_NUM_HOUSEHOLDER,
) -> tuple[mx.array, mx.array]:
    """Exact FP32-decay Rank-R Householder GDP reference (pure MLX/NumPy fallback)."""
    if g_tok.ndim == 4 and int(g_tok.shape[-1]) == 1:
        g_tok = mx.squeeze(g_tok, axis=-1)
    if beta_exp.ndim == 4 and int(beta_exp.shape[-1]) == 1:
        beta_exp = mx.squeeze(beta_exp, axis=-1)
    r_cnt = int(num_householder)
    b_sz, t_len, hk, dk, hv, dv = _validate_gdp_r3_shapes(
        q_tok, k_exp, v_exp, g_tok, beta_exp, state, r_cnt
    )
    in_dtype = q_tok.dtype
    if t_len == 0 or b_sz == 0:
        st_out = (
            mx.zeros((b_sz, hv, dv, dk), dtype=mx.float32)  # guard: allow-fp32
            if state is None
            else state.astype(mx.float32)  # guard: allow-fp32
        )
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), st_out

    q_np = np.asarray(q_tok.astype(mx.float32))  # guard: allow-fp32
    k_np = np.asarray(k_exp.astype(mx.float32))  # guard: allow-fp32
    v_np = np.asarray(v_exp.astype(mx.float32))  # guard: allow-fp32
    g_np = np.asarray(g_tok.astype(mx.float32))  # guard: allow-fp32
    b_np = np.asarray(beta_exp.astype(mx.float32))  # guard: allow-fp32
    st_np = (
        np.zeros((b_sz, hv, dv, dk), dtype=np.float32)
        if state is None
        else np.asarray(state.astype(mx.float32)).copy()  # guard: allow-fp32
    )
    y_np = np.zeros((b_sz, t_len, hv, dv), dtype=np.float32)
    ratio = hv // hk
    for b_i in range(b_sz):
        for hv_i in range(hv):
            hk_i = hv_i // ratio
            s_mat = st_np[b_i, hv_i]
            for t in range(t_len):
                s_mat *= g_np[b_i, t, hv_i]
                base = t * r_cnt
                for hh in range(r_cnt):
                    kr = k_np[b_i, base + hh, hk_i]
                    vr = v_np[b_i, base + hh, hv_i]
                    br = b_np[b_i, base + hh, hv_i]
                    delta = (vr - (s_mat @ kr)) * br
                    s_mat += np.outer(delta, kr)
                y_np[b_i, t, hv_i] = s_mat @ q_np[b_i, t, hk_i]
            st_np[b_i, hv_i] = s_mat
    return mx.array(y_np, dtype=mx.float32).astype(in_dtype), mx.array(st_np, dtype=mx.float32)  # guard: allow-fp32


def gdp_r3_delta_update(
    q_tok: mx.array,
    k_exp: mx.array,
    v_exp: mx.array,
    g_tok: mx.array,
    beta_exp: mx.array,
    state: mx.array | None = None,
    *,
    num_householder: int = GDP_R3_NUM_HOUSEHOLDER,
    tile_rows: int | None = None,
    use_kernel: bool = True,
) -> tuple[mx.array, mx.array]:
    """TG-staged vectorized FP32-decay Rank-3 Householder GDP prefill & decode (`0 B` spill).

    Keeps `g_tok`, `beta_exp`, and recurrent `state` strictly FP32 (preventing upstream
    BF16 decay truncation where learned `g0 = 0.999999` snaps to `1.0` on 40.95% of real
    NemoChonk L0 token-head steps). Uses `TILE_ROWS=1` for `T=1` decode and `TILE_ROWS=8`
    for prefill (`O(1)` `0 B` DRAM workspace, `3.35x-4.40x` vs sequential at `L >= 16K`).
    """
    if g_tok.ndim == 4 and int(g_tok.shape[-1]) == 1:
        g_tok = mx.squeeze(g_tok, axis=-1)
    if beta_exp.ndim == 4 and int(beta_exp.shape[-1]) == 1:
        beta_exp = mx.squeeze(beta_exp, axis=-1)

    r_cnt = int(num_householder)
    b_sz, t_len, hk, dk, hv, dv = _validate_gdp_r3_shapes(
        q_tok, k_exp, v_exp, g_tok, beta_exp, state, r_cnt
    )
    in_dtype = q_tok.dtype
    if t_len == 0 or b_sz == 0:
        st_out = (
            mx.zeros((b_sz, hv, dv, dk), dtype=mx.float32)  # guard: allow-fp32
            if state is None
            else state.astype(mx.float32)  # guard: allow-fp32
        )
        return mx.zeros((b_sz, t_len, hv, dv), dtype=in_dtype), st_out

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    can_metal = (
        use_kernel
        and on_gpu
        and r_cnt == GDP_R3_NUM_HOUSEHOLDER
        and dk == 128
        and dv >= 1
        and in_dtype in (mx.bfloat16, mx.float16, mx.float32)
    )
    if not can_metal:
        return gdp_r3_delta_update_fallback(
            q_tok, k_exp, v_exp, g_tok, beta_exp, state, num_householder=r_cnt
        )

    kern = _get_gdp_r3_vec_tg_kernel()
    assert kern is not None
    has_state = 1 if state is not None else 0
    st_in = (
        mx.contiguous(state.astype(mx.float32))  # guard: allow-fp32
        if state is not None
        else mx.zeros((1,), dtype=mx.float32)  # guard: allow-fp32
    )
    tr = (1 if t_len == 1 else GDP_R3_DEFAULT_PREFILL_TILE_ROWS) if tile_rows is None else int(tile_rows)
    if tr not in (1, 4, 8):
        raise ValueError(f"Unsupported GDP R=3 tile_rows={tr}; expected 1, 4, or 8")
    dims = mx.array([t_len], dtype=mx.int32)
    return kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_tok),
            mx.contiguous(k_exp if k_exp.dtype == in_dtype else k_exp.astype(in_dtype)),
            mx.contiguous(v_exp if v_exp.dtype == in_dtype else v_exp.astype(in_dtype)),
            mx.contiguous(g_tok if g_tok.dtype == mx.float32 else g_tok.astype(mx.float32)),
            mx.contiguous(beta_exp if beta_exp.dtype == mx.float32 else beta_exp.astype(mx.float32)),
            st_in,
            dims,
        ],
        template=[
            ("InT", in_dtype),
            ("Dk", dk),
            ("Dv", dv),
            ("Hk", hk),
            ("Hv", hv),
            ("R", GDP_R3_NUM_HOUSEHOLDER),
            ("TG_DV", 16),
            ("TILE_ROWS", tr),
            ("HAS_STATE", has_state),
        ],
        grid=(128, (dv + 15) // 16, b_sz * hv),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, t_len, hv, dv), (b_sz, hv, dv, dk)],
        output_dtypes=[in_dtype, mx.float32],
    )


def _wide_residual_validate_streams(streams: mx.array) -> tuple[tuple[int, ...], int, int]:
    if streams.ndim < 2 or int(streams.shape[-2]) != WIDE_RESIDUAL_NUM_STREAMS:
        raise ValueError(
            f"wide_residual expects streams shape [..., {WIDE_RESIDUAL_NUM_STREAMS}, D], "
            f"got {tuple(int(d) for d in streams.shape)}"
        )
    orig_prefix = tuple(int(d) for d in streams.shape[:-2])
    d_dim = int(streams.shape[-1])
    n_rows = int(streams.size) // (WIDE_RESIDUAL_NUM_STREAMS * d_dim) if d_dim > 0 else 0
    return orig_prefix, n_rows, d_dim


def wide_residual_read_norm(
    streams: mx.array,
    read_logit: mx.array,
    norm_weight: mx.array,
    *,
    eps: float = 1e-5,
    use_kernel: bool = True,
) -> mx.array:
    """Fused 3-stream FP32-logit read + RMSNorm (`streams: [..., 3, D] -> [..., D]`, FMA #140)."""
    orig_prefix, n_rows, d_dim = _wide_residual_validate_streams(streams)
    in_dtype = streams.dtype
    r_f32 = mx.contiguous(read_logit.astype(mx.float32))  # guard: allow-fp32
    if int(r_f32.size) != WIDE_RESIDUAL_NUM_STREAMS:
        raise ValueError(f"read_logit must have {WIDE_RESIDUAL_NUM_STREAMS} elements, got {r_f32.size}")
    if int(norm_weight.size) != d_dim:
        raise ValueError(f"norm_weight must have {d_dim} elements, got {norm_weight.size}")
    if n_rows == 0:
        return mx.zeros((*orig_prefix, d_dim), dtype=in_dtype)

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    # Guard TG-SRAM: sh_h[D_DIM] * 4B + 32B <= 28 KiB -> d_dim <= 7168
    if use_kernel and on_gpu and 0 < d_dim <= 7168 and in_dtype in (mx.bfloat16, mx.float16, mx.float32):
        kern = _get_wide_residual_read_norm_kernel()
        assert kern is not None
        (out,) = kern(
            inputs=[
                mx.contiguous(streams.reshape(n_rows, WIDE_RESIDUAL_NUM_STREAMS, d_dim)),
                r_f32.reshape(WIDE_RESIDUAL_NUM_STREAMS),
                mx.contiguous(
                    (norm_weight if norm_weight.dtype == in_dtype else norm_weight.astype(in_dtype)).reshape(d_dim)
                ),
                mx.array([float(eps)], dtype=mx.float32),  # guard: allow-fp32
            ],
            template=[("InT", in_dtype), ("D_DIM", d_dim)],
            grid=(256, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows, d_dim)],
            output_dtypes=[in_dtype],
        )
        return out.reshape(*orig_prefix, d_dim)

    rw = mx.sigmoid(r_f32).reshape(*([1] * len(orig_prefix)), WIDE_RESIDUAL_NUM_STREAMS, 1)
    h = mx.sum(streams.astype(mx.float32) * rw, axis=-2)  # guard: allow-fp32
    return mx.fast.rms_norm(h, norm_weight.astype(mx.float32), float(eps)).astype(in_dtype)  # guard: allow-fp32


def wide_residual_write(
    streams: mx.array,
    update: mx.array,
    retention_logit: mx.array,
    write_logit: mx.array,
    *,
    max_forget: float = WIDE_RESIDUAL_DEFAULT_MAX_FORGET,
    use_kernel: bool = True,
) -> mx.array:
    """Fused 3-stream FP32-logit retention-gated write (`streams: [..., 3, D]`, FMA #140)."""
    orig_prefix, n_rows, d_dim = _wide_residual_validate_streams(streams)
    in_dtype = streams.dtype
    ret_f32 = mx.contiguous(retention_logit.astype(mx.float32))  # guard: allow-fp32
    wr_f32 = mx.contiguous(write_logit.astype(mx.float32))  # guard: allow-fp32
    if int(ret_f32.size) != WIDE_RESIDUAL_NUM_STREAMS or int(wr_f32.size) != WIDE_RESIDUAL_NUM_STREAMS:
        raise ValueError(f"retention_logit and write_logit must each have {WIDE_RESIDUAL_NUM_STREAMS} elements")
    if tuple(int(d) for d in update.shape) != (*orig_prefix, d_dim):
        raise ValueError(
            f"update shape must match {(*orig_prefix, d_dim)}, got {tuple(int(d) for d in update.shape)}"
        )
    if n_rows == 0:
        return mx.zeros_like(streams)

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    if use_kernel and on_gpu and d_dim > 0 and in_dtype in (mx.bfloat16, mx.float16, mx.float32):
        kern = _get_wide_residual_write_kernel()
        assert kern is not None
        grid_x = ((d_dim + 255) // 256) * 256
        (out,) = kern(
            inputs=[
                mx.contiguous(streams.reshape(n_rows, WIDE_RESIDUAL_NUM_STREAMS, d_dim)),
                mx.contiguous((update if update.dtype == in_dtype else update.astype(in_dtype)).reshape(n_rows, d_dim)),
                ret_f32.reshape(WIDE_RESIDUAL_NUM_STREAMS),
                wr_f32.reshape(WIDE_RESIDUAL_NUM_STREAMS),
                mx.array([float(max_forget)], dtype=mx.float32),  # guard: allow-fp32
            ],
            template=[("InT", in_dtype), ("D_DIM", d_dim)],
            grid=(grid_x, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows, WIDE_RESIDUAL_NUM_STREAMS, d_dim)],
            output_dtypes=[in_dtype],
        )
        return out.reshape(streams.shape)

    shape_bcast = (*([1] * len(orig_prefix)), WIDE_RESIDUAL_NUM_STREAMS, 1)
    ret_w = (1.0 - float(max_forget) * mx.sigmoid(-ret_f32)).reshape(shape_bcast)
    wr_w = (2.0 * mx.sigmoid(wr_f32)).reshape(shape_bcast)
    out_f32 = streams.astype(mx.float32) * ret_w + update.astype(mx.float32)[..., None, :] * wr_w  # guard: allow-fp32
    return out_f32.astype(in_dtype)


def wide_residual_write_dual_read_norm(
    streams: mx.array,
    update: mx.array,
    retention_logit: mx.array,
    write_logit: mx.array,
    read_logit_a: mx.array,
    norm_weight_a: mx.array,
    read_logit_b: mx.array,
    norm_weight_b: mx.array,
    *,
    eps: float = 1e-5,
    max_forget: float = WIDE_RESIDUAL_DEFAULT_MAX_FORGET,
    use_kernel: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-launch 3-stream write + dual read (attn + shortcut_moe) + dual RMSNorm (FP32 logits)."""
    orig_prefix, n_rows, d_dim = _wide_residual_validate_streams(streams)
    in_dtype = streams.dtype
    ret_f32 = mx.contiguous(retention_logit.astype(mx.float32))  # guard: allow-fp32
    wr_f32 = mx.contiguous(write_logit.astype(mx.float32))  # guard: allow-fp32
    ra_f32 = mx.contiguous(read_logit_a.astype(mx.float32))  # guard: allow-fp32
    rb_f32 = mx.contiguous(read_logit_b.astype(mx.float32))  # guard: allow-fp32
    for nm, arr in (
        ("retention_logit", ret_f32),
        ("write_logit", wr_f32),
        ("read_logit_a", ra_f32),
        ("read_logit_b", rb_f32),
    ):
        if int(arr.size) != WIDE_RESIDUAL_NUM_STREAMS:
            raise ValueError(f"{nm} must have {WIDE_RESIDUAL_NUM_STREAMS} elements, got {arr.size}")
    if tuple(int(d) for d in update.shape) != (*orig_prefix, d_dim):
        raise ValueError(
            f"update shape must match {(*orig_prefix, d_dim)}, got {tuple(int(d) for d in update.shape)}"
        )
    if int(norm_weight_a.size) != d_dim or int(norm_weight_b.size) != d_dim:
        raise ValueError(
            f"norm_weight_a/b must each have {d_dim} elements, got {norm_weight_a.size} and {norm_weight_b.size}"
        )
    if n_rows == 0:
        empty = mx.zeros((*orig_prefix, d_dim), dtype=in_dtype)
        return mx.zeros_like(streams), empty, empty

    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    # Guard TG-SRAM: 2 * sh[D_DIM] * 4B + 64B <= 28 KiB -> d_dim <= 3584 (covers D=3072 @ 24,640 B)
    if use_kernel and on_gpu and 0 < d_dim <= 3584 and in_dtype in (mx.bfloat16, mx.float16, mx.float32):
        kern = _get_wide_residual_write_dual_read_norm_kernel()
        assert kern is not None
        s_out, out_a, out_b = kern(
            inputs=[
                mx.contiguous(streams.reshape(n_rows, WIDE_RESIDUAL_NUM_STREAMS, d_dim)),
                mx.contiguous((update if update.dtype == in_dtype else update.astype(in_dtype)).reshape(n_rows, d_dim)),
                ret_f32.reshape(WIDE_RESIDUAL_NUM_STREAMS),
                wr_f32.reshape(WIDE_RESIDUAL_NUM_STREAMS),
                ra_f32.reshape(WIDE_RESIDUAL_NUM_STREAMS),
                mx.contiguous(
                    (norm_weight_a if norm_weight_a.dtype == in_dtype else norm_weight_a.astype(in_dtype)).reshape(d_dim)
                ),
                rb_f32.reshape(WIDE_RESIDUAL_NUM_STREAMS),
                mx.contiguous(
                    (norm_weight_b if norm_weight_b.dtype == in_dtype else norm_weight_b.astype(in_dtype)).reshape(d_dim)
                ),
                mx.array([float(eps), float(max_forget)], dtype=mx.float32),  # guard: allow-fp32
            ],
            template=[("InT", in_dtype), ("D_DIM", d_dim)],
            grid=(256, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows, WIDE_RESIDUAL_NUM_STREAMS, d_dim), (n_rows, d_dim), (n_rows, d_dim)],
            output_dtypes=[in_dtype, in_dtype, in_dtype],
        )
        return s_out.reshape(streams.shape), out_a.reshape(*orig_prefix, d_dim), out_b.reshape(*orig_prefix, d_dim)

    s_new = wide_residual_write(streams, update, ret_f32, wr_f32, max_forget=max_forget, use_kernel=False)
    out_a = wide_residual_read_norm(s_new, ra_f32, norm_weight_a, eps=eps, use_kernel=False)
    out_b = wide_residual_read_norm(s_new, rb_f32, norm_weight_b, eps=eps, use_kernel=False)
    return s_new, out_a, out_b


def clamped_squared_relu(
    x: mx.array,
    *,
    limit: float = CLAMPED_SQUARED_RELU_DEFAULT_LIMIT,
    use_kernel: bool = True,
) -> mx.array:
    """Bit-level IEEE NaN-safe `ReLU(limit * tanh(x / limit))^2` honoring `fs-snqf` (`0 B` spill)."""
    lim = float(limit)
    if not (math.isfinite(lim) and lim > 0.0):
        raise ValueError(f"clamped_squared_relu limit must be finite > 0, got {limit!r}")
    n = int(x.size)
    if n == 0:
        return mx.zeros_like(x)
    in_dtype = x.dtype
    on_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    if use_kernel and on_gpu and n <= 0x7FFFFFFF and in_dtype in (mx.bfloat16, mx.float16, mx.float32):
        kern = _get_clamped_squared_relu_kernel()
        assert kern is not None
        grid_x = ((n + 255) // 256) * 256
        (out,) = kern(
            inputs=[
                mx.contiguous(x.reshape(-1)),
                mx.array([lim, 1.0 / lim], dtype=mx.float32),  # guard: allow-fp32
                mx.array([n], dtype=mx.int32),
            ],
            template=[("InT", in_dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[in_dtype],
        )
        return out.reshape(x.shape)

    xf = x.astype(mx.float32)  # guard: allow-fp32
    is_nan = mx.isnan(xf)
    is_pos = xf > 0.0
    z = mx.where(is_pos, xf * (1.0 / lim), 0.0)
    c = mx.where(z >= 10.0, lim, lim * mx.tanh(z))
    y = mx.where(is_pos, c * c, 0.0)
    y = mx.where(is_nan, xf, y)
    return y.astype(in_dtype)


def build_gdp_r3_spill_specs() -> list[Any]:
    """Return `spill_guard.KernelAuditSpec` entries for all promoted `fs-p8gt` Metal kernels."""
    from . import spill_guard as sg  # noqa: PLC0415

    specs: list[Any] = []
    for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        tr_pairs = ((1, 1), (4, 1), (8, 0), (8, 1)) if tag == "bf16" else ((1, 1), (8, 1))
        for tr, has_st in tr_pairs:
            specs.append(
                sg.KernelAuditSpec(
                    key=f"fast_shared.gdn_kernels::gdp_r3_vec_tg_fp32_{tag}_tr{tr}_s{has_st}",
                    package="fast-shared",
                    module="fast_shared.gdn_kernels",
                    label=f"gdp_r3_vec_tg_fp32_{tag}_tr{tr}_s{has_st}",
                    header=_GDN_STATE_LOAD_HEADER,
                    source=_GDP_R3_VEC_TG_SOURCE,
                    input_names=("q_tok", "k_exp", "v_exp", "g_tok", "beta_exp", "state_in", "dims"),
                    output_names=("y", "state_out"),
                    t_metal=mtype,
                    template_defs={
                        "InT": mtype,
                        "Dk": "128",
                        "Dv": "64",
                        "Hk": "24",
                        "Hv": "24",
                        "R": "3",
                        "TG_DV": "16",
                        "TILE_ROWS": str(tr),
                        "HAS_STATE": str(has_st),
                    },
                    buf_overrides={
                        "q_tok": f"const device {mtype}*",
                        "k_exp": f"const device {mtype}*",
                        "v_exp": f"const device {mtype}*",
                        "g_tok": "const device float*",
                        "beta_exp": "const device float*",
                        "state_in": "const device float*",
                        "dims": "const device int*",
                        "y": f"device {mtype}*",
                        "state_out": "device float*",
                    },
                    hot_path="NemoChonk GDP R=3 vectorized TG-staged prefill/decode (fs-p8gt)",
                )
            )

    for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        specs.append(
            sg.KernelAuditSpec(
                key=f"fast_shared.gdn_kernels::wide_residual_read_norm_{tag}",
                package="fast-shared",
                module="fast_shared.gdn_kernels",
                label=f"wide_residual_read_norm_{tag}",
                header=_WIDE_RESIDUAL_HEADER,
                source=_WIDE_RESIDUAL_READ_NORM_SOURCE,
                input_names=("streams", "read_logit", "norm_weight", "fparams"),
                output_names=("out",),
                t_metal=mtype,
                template_defs={"InT": mtype, "D_DIM": "3072"},
                buf_overrides={
                    "streams": f"const device {mtype}*",
                    "read_logit": "const device float*",
                    "norm_weight": f"const device {mtype}*",
                    "fparams": "const device float*",
                    "out": f"device {mtype}*",
                },
                precision_contract=("no_fast_exp",),
                hot_path="NemoChonk 3-stream wide_residual read + RMSNorm (fs-p8gt)",
            )
        )
        specs.append(
            sg.KernelAuditSpec(
                key=f"fast_shared.gdn_kernels::wide_residual_write_{tag}",
                package="fast-shared",
                module="fast_shared.gdn_kernels",
                label=f"wide_residual_write_{tag}",
                header=_WIDE_RESIDUAL_HEADER,
                source=_WIDE_RESIDUAL_WRITE_SOURCE,
                input_names=("streams", "update", "retention_logit", "write_logit", "fparams"),
                output_names=("streams_out",),
                t_metal=mtype,
                template_defs={"InT": mtype, "D_DIM": "3072"},
                buf_overrides={
                    "streams": f"const device {mtype}*",
                    "update": f"const device {mtype}*",
                    "retention_logit": "const device float*",
                    "write_logit": "const device float*",
                    "fparams": "const device float*",
                    "streams_out": f"device {mtype}*",
                },
                precision_contract=("no_fast_exp",),
                hot_path="NemoChonk 3-stream wide_residual retention-gated write (fs-p8gt)",
            )
        )
        specs.append(
            sg.KernelAuditSpec(
                key=f"fast_shared.gdn_kernels::wide_residual_write_dual_read_norm_{tag}",
                package="fast-shared",
                module="fast_shared.gdn_kernels",
                label=f"wide_residual_write_dual_read_norm_{tag}",
                header=_WIDE_RESIDUAL_HEADER,
                source=_WIDE_RESIDUAL_WRITE_DUAL_READ_NORM_SOURCE,
                input_names=(
                    "streams",
                    "update",
                    "retention_logit",
                    "write_logit",
                    "read_logit_a",
                    "norm_weight_a",
                    "read_logit_b",
                    "norm_weight_b",
                    "fparams",
                ),
                output_names=("streams_out", "out_a", "out_b"),
                t_metal=mtype,
                template_defs={"InT": mtype, "D_DIM": "3072"},
                buf_overrides={
                    "streams": f"const device {mtype}*",
                    "update": f"const device {mtype}*",
                    "retention_logit": "const device float*",
                    "write_logit": "const device float*",
                    "read_logit_a": "const device float*",
                    "norm_weight_a": f"const device {mtype}*",
                    "read_logit_b": "const device float*",
                    "norm_weight_b": f"const device {mtype}*",
                    "fparams": "const device float*",
                    "streams_out": f"device {mtype}*",
                    "out_a": f"device {mtype}*",
                    "out_b": f"device {mtype}*",
                },
                precision_contract=("no_fast_exp",),
                hot_path="NemoChonk 3-stream wide_residual write + dual read + RMSNorm (fs-p8gt)",
            )
        )
    for tag, mtype in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        specs.append(
            sg.KernelAuditSpec(
                key=f"fast_shared.gdn_kernels::clamped_squared_relu_nan_safe_{tag}",
                package="fast-shared",
                module="fast_shared.gdn_kernels",
                label=f"clamped_squared_relu_nan_safe_{tag}",
                header=_CLAMPED_SQUARED_RELU_HEADER,
                source=_CLAMPED_SQUARED_RELU_SOURCE,
                input_names=("x", "fparams", "dims"),
                output_names=("out",),
                t_metal=mtype,
                template_defs={"InT": mtype},
                buf_overrides={
                    "x": f"const device {mtype}*",
                    "fparams": "const device float*",
                    "dims": "const device int*",
                    "out": f"device {mtype}*",
                },
                precision_contract=(
                    "no_fast_tanh",
                    "no_fast_exp",
                    "no_fast_fmin",
                    "no_fast_fmax",
                    "no_fast_clamp",
                ),
                hot_path="NemoChonk NaN-safe clamped_squared_relu(16) (fs-p8gt / fs-snqf)",
            )
        )
    return specs


__all__ = [
    "CLAMPED_SQUARED_RELU_DEFAULT_LIMIT",
    "GDN_BLK32_STATE_MODES",
    "GDN_CHUNKWISE_WY_MIN_T",
    "GDN_EF4_DECAY",
    "GDN_NATIVE_ANY_B_ENV",
    "GDN_NATIVE_ANY_B_HEAD_DIM",
    "GDN_NATIVE_ANY_B_HEAD_PAIRS",
    "GDN_NATIVE_ANY_B_MIN_T",
    "GDN_NATIVE_PROTECTED_LAYERS",
    "GDP_R3_DEFAULT_PREFILL_TILE_ROWS",
    "GDP_R3_NUM_HOUSEHOLDER",
    "RMSNormGated",
    "ReplaySsmRingBuffer",
    "VALID_GDN_STATE_MODES",
    "WIDE_RESIDUAL_DEFAULT_MAX_FORGET",
    "WIDE_RESIDUAL_NUM_STREAMS",
    "_effective_gdn_tile_rows",
    "apply_partial_rope_trig",
    "build_gdp_r3_spill_specs",
    "clamped_squared_relu",
    "compute_gdn_gates",
    "dequantize_gdn_state",
    "dequantize_gdn_state_ef4",
    "dequantize_gdn_state_int8",
    "fused_gdn_pre_recurrence",
    "fused_gdn_pre_recurrence_varlen",
    "fused_sigmoid_attn_gate",
    "fused_swiglu",
    "gated_delta_update_fallback",
    "gdn_chunkwise_wy_prefill",
    "gdn_chunkwise_wy_should_auto",
    "gdn_delta_update",
    "gdn_delta_update_slot_indexed",
    "gdn_delta_update_slot_indexed_varlen",
    "gdn_layer_state_mode",
    "gdn_replay_ssm_flush",
    "gdn_tree_wy_verify",
    "gdp_r3_delta_update",
    "gdp_r3_delta_update_fallback",
    "normalize_gdn_chunkwise_wy_mode",
    "normalize_gdn_state_mode",
    "normalize_gdn_qk",
    "normalize_gdn_qk_l2",
    "permute_q_proj_rows_to_q_gate",
    "quantize_gdn_state_blk32",
    "quantize_gdn_state_ef4",
    "quantize_gdn_state_int8",
    "resolve_gdn_chunkwise_wy",
    "resolve_gdn_native_any_b",
    "resolve_gdn_state_mode",
    "split_linear_q_proj_to_q_gate",
    "wide_residual_read_norm",
    "wide_residual_write",
    "wide_residual_write_dual_read_norm",
]
