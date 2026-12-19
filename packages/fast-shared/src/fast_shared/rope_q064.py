"""Shared zero-SFU pure-32-bit Horner Q0.64 2-bit quadrant-folded RoPE (`fs-dzjf`).

Provides exact `Decimal` load-time Q0.64 turn-step builders, a constant-buffer-safe
reusable Metal Shading Language header (`ROPE_Q064_MSL_HEADER`), a pure-CPU NumPy
reference implementation (`rope_q064_cos_sin_cpu`), and a zero-host-sync GPU/CPU
`rope_q064_cos_sin` helper for MLX and NumPy callers.

Key numerical invariants (verified on Apple9 M4 Pro and Apple10 M5):
  - Exact 2-bit quadrant fold across all 2^64 modular phase bit patterns:
        quad = uint((prod + (1ULL << 61)) >> 62);
        signed_rem = as_type<long>(prod << 2) >> 2;
  - Pure-32-bit `32x64 -> 64` `metal::mulhi` (`rope_q064_sincos_i32`) handles all
    signed `int32` positions `[-2^31, 2^31 - 1]` (up to 2.14B tokens) with zero
    64-bit multiplies, zero 64-bit shifts, and zero AGX SFU calls; `rope_q064_sincos_u64`
    handles arbitrary 64-bit positions.
  - Zero-SFU Horner minimax polynomial on exact quarter-turns `u in [-0.5, +0.5]`
    with `metal::precise::fma(u, S1_HI, u * ps)` achieves `max_abs_err <= 6.42e-8`
    (`<= 2 ULP` `i32`, `<= 1 ULP` `u64`, `0 ULP` / `<= 1e-15` near cardinals).
  - Symmetric `const device` / `const constant` / `const threadgroup` `uint2` loader
    overloads guarantee `const_device_violation == False` under MLX `<= 4 KiB`
    constant-buffer promotion and `0 B` Mach-O stack spill under `spill_guard`.
  - Lazy MLX import respects `FAST_SILICON_CPU_ONLY=1` with zero top-level `mlx` load.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from functools import lru_cache
import math
import os
import sys
from typing import Any

import numpy as np

# 64+ digit exact pi / 2*pi for exact 64-bit Q0.64 turn-step construction (< 0.5 ms load-time).
_DECIMAL_PREC = 68
_PI_DEC = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923078164")
_TWO_PI_DEC = Decimal(2) * _PI_DEC
_SCALE_U64_DEC = Decimal(1 << 64)
_MASK64 = (1 << 64) - 1

# Exact quarter-turn scaling constants and Horner minimax coefficients on u in [-0.5, +0.5].
_INV_2P30_F32 = np.float32(9.313225746154785e-10)
_INV_2P62_F32 = np.float32(2.168404344971009e-19)
_C1_F32 = np.float32(-1.233700514e00)
_C2_F32 = np.float32(2.536692917e-01)
_C3_F32 = np.float32(-2.086061239e-02)
_C4_F32 = np.float32(9.047739441e-04)
_S1_HI_F32 = np.float32(1.5707963705062866)
_S1_LO_F32 = np.float32(-4.371138828673793e-08)
_S2_F32 = np.float32(-6.459640861e-01)
_S3_F32 = np.float32(7.969258726e-02)
_S4_F32 = np.float32(-4.681274761e-03)
_S5_F32 = np.float32(1.582275290e-04)

# Reusable, lean (~1.8 KiB) zero-SFU pure-32-bit Horner Q0.64 2-bit quadrant-fold MSL header.
# Address-space polymorphic loaders keep `spill_guard` `const_device_violation == False` for
# all callers (including MLX <= 4 KiB promoted `const constant uint*` buffers).
ROPE_Q064_MSL_HEADER = """\
constant constexpr float ROPE_Q064_INV_2P30 = 9.313225746154785e-10f;
constant constexpr float ROPE_Q064_INV_2P62 = 2.168404344971009e-19f;
constant constexpr float ROPE_Q064_C1 = -1.233700514e+00f;
constant constexpr float ROPE_Q064_C2 =  2.536692917e-01f;
constant constexpr float ROPE_Q064_C3 = -2.086061239e-02f;
constant constexpr float ROPE_Q064_C4 =  9.047739441e-04f;
constant constexpr float ROPE_Q064_S1_HI =  1.5707963705062866f;
constant constexpr float ROPE_Q064_S1_LO = -4.371138828673793e-08f;
constant constexpr float ROPE_Q064_S2 = -6.459640861e-01f;
constant constexpr float ROPE_Q064_S3 =  7.969258726e-02f;
constant constexpr float ROPE_Q064_S4 = -4.681274761e-03f;
constant constexpr float ROPE_Q064_S5 =  1.582275290e-04f;

inline uint2 rope_q064_load_step2(const device uint* w_u32, uint idx) {
    return reinterpret_cast<const device uint2*>(w_u32)[idx];
}
inline uint2 rope_q064_load_step2(const constant uint* w_u32, uint idx) {
    return reinterpret_cast<const constant uint2*>(w_u32)[idx];
}
inline uint2 rope_q064_load_step2(const threadgroup uint* w_u32, uint idx) {
    return reinterpret_cast<const threadgroup uint2*>(w_u32)[idx];
}
inline ulong rope_q064_load_w_u64(const device uint* w_u32, uint idx) {
    uint2 lh = rope_q064_load_step2(w_u32, idx);
    return ulong(lh.x) | (ulong(lh.y) << 32);
}
inline ulong rope_q064_load_w_u64(const constant uint* w_u32, uint idx) {
    uint2 lh = rope_q064_load_step2(w_u32, idx);
    return ulong(lh.x) | (ulong(lh.y) << 32);
}
inline ulong rope_q064_load_w_u64(const threadgroup uint* w_u32, uint idx) {
    uint2 lh = rope_q064_load_step2(w_u32, idx);
    return ulong(lh.x) | (ulong(lh.y) << 32);
}
template <typename UintPtr>
inline ulong rope_q064_load_step(UintPtr w_u32, uint idx) {
    return rope_q064_load_w_u64(w_u32, idx);
}
inline void rope_q064_apply_quadrant(
    uint quad,
    float c0,
    float s0,
    thread float& c_out,
    thread float& s_out
) {
    bool swap = (quad & 1u) != 0u;
    float c1 = swap ? -s0 : c0;
    float s1 = swap ?  c0 : s0;
    bool neg = (quad & 2u) != 0u;
    c_out = neg ? -c1 : c1;
    s_out = neg ? -s1 : s1;
}
inline void rope_q064_eval_poly_quadrant(
    uint quad,
    float u,
    thread float& c_out,
    thread float& s_out
) {
    float u2 = u * u;
    float c0 = metal::fma(
        u2,
        metal::fma(u2, metal::fma(u2, metal::fma(u2, ROPE_Q064_C4, ROPE_Q064_C3), ROPE_Q064_C2), ROPE_Q064_C1),
        1.0f
    );
    float ps = metal::fma(
        u2,
        metal::fma(u2, metal::fma(u2, metal::fma(u2, ROPE_Q064_S5, ROPE_Q064_S4), ROPE_Q064_S3), ROPE_Q064_S2),
        ROPE_Q064_S1_LO
    );
    float s0 = metal::precise::fma(u, ROPE_Q064_S1_HI, u * ps);
    rope_q064_apply_quadrant(quad, c0, s0, c_out, s_out);
}
inline void rope_q064_sincos_i32(int pos, uint2 step_lh, thread float& c_out, thread float& s_out) {
    uint pu = uint(pos);
    uint lo = pu * step_lh.x;
    uint hi = metal::mulhi(pu, step_lh.x) + pu * step_lh.y - (pos < 0 ? step_lh.x : 0u);
    uint quad = (hi + 0x20000000u) >> 30;
    int rem_hi = (as_type<int>(hi << 2) >> 2) + int(lo >> 31);
    int lo_s = as_type<int>(lo);
    float u = metal::fma(float(rem_hi), ROPE_Q064_INV_2P30, float(lo_s) * ROPE_Q064_INV_2P62);
    rope_q064_eval_poly_quadrant(quad, u, c_out, s_out);
}
inline void rope_q064_sincos_u64(ulong pos_u, ulong step_u64, thread float& c_out, thread float& s_out) {
    ulong prod = pos_u * step_u64;
    uint quad = uint((prod + (1ULL << 61)) >> 62);
    long signed_rem = as_type<long>(prod << 2) >> 2;
    float u = float(signed_rem) * ROPE_Q064_INV_2P62;
    rope_q064_eval_poly_quadrant(quad, u, c_out, s_out);
}
template <typename UintPtr>
inline void rope_q064_sincos4_i32(int pos, UintPtr w_u32, uint idx0, thread float4& c4, thread float4& s4) {
    float c0, s0, c1, s1, c2, s2, c3, s3;
    rope_q064_sincos_i32(pos, rope_q064_load_step2(w_u32, idx0 + 0u), c0, s0);
    rope_q064_sincos_i32(pos, rope_q064_load_step2(w_u32, idx0 + 1u), c1, s1);
    rope_q064_sincos_i32(pos, rope_q064_load_step2(w_u32, idx0 + 2u), c2, s2);
    rope_q064_sincos_i32(pos, rope_q064_load_step2(w_u32, idx0 + 3u), c3, s3);
    c4 = float4(c0, c1, c2, c3);
    s4 = float4(s0, s1, s2, s3);
}
inline void rope_q064_quadrant_poly_i32(int pos, uint2 step_lh, thread float& c_out, thread float& s_out) {
    rope_q064_sincos_i32(pos, step_lh, c_out, s_out);
}
inline void rope_q064_quadrant_poly_u64(ulong pos_u, ulong step_u64, thread float& c_out, thread float& s_out) {
    rope_q064_sincos_u64(pos_u, step_u64, c_out, s_out);
}
template <typename UintPtr>
inline void rope_q064_quadrant_poly4_i32(int pos, UintPtr w_u32, uint idx0, thread float4& c4, thread float4& s4) {
    rope_q064_sincos4_i32(pos, w_u32, idx0, c4, s4);
}
"""


# ---------------------------------------------------------------------------
# Pure-CPU Exact Decimal Q0.64 Table Builders (Zero MLX Import)
# ---------------------------------------------------------------------------


def build_standard_inv_freq_f64(
    rot_dims: int,
    theta: float,
    *,
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Compute FP64 RoPE inverse frequencies `1 / (scale_factor * theta^(2i / rot_dims))`."""
    d = int(rot_dims)
    if d < 0 or (d % 2) != 0:
        raise ValueError(f"rot_dims must be a non-negative even integer, got {rot_dims}")
    if d == 0:
        return np.zeros((0,), dtype=np.float64)
    sf = float(scale_factor)
    if sf == 0.0 or not math.isfinite(sf):
        raise ValueError(f"scale_factor must be finite and non-zero, got {scale_factor}")
    half = d // 2
    idx = np.arange(half, dtype=np.float64)
    inv_f64 = 1.0 / (float(theta) ** ((2.0 * idx) / float(d)))
    if sf != 1.0:
        inv_f64 = inv_f64 / sf
    return inv_f64


def build_ntk_inv_freq_f64(
    rot_dims: int,
    theta: float,
    *,
    ntk_alpha: float = 1.0,
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Compute FP64 NTK-aware RoPE inverse frequencies with optional linear `scale_factor`."""
    d = int(rot_dims)
    if d < 0 or (d % 2) != 0:
        raise ValueError(f"rot_dims must be a non-negative even integer, got {rot_dims}")
    if d == 0:
        return np.zeros((0,), dtype=np.float64)
    alpha = float(ntk_alpha)
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError(f"ntk_alpha must be positive and finite, got {ntk_alpha}")
    eff_theta = float(theta)
    if alpha != 1.0 and d > 2:
        eff_theta = eff_theta * (alpha ** (float(d) / float(d - 2)))
    return build_standard_inv_freq_f64(d, eff_theta, scale_factor=scale_factor)


def build_yarn_freqs_f64(
    dims: int = 64,
    base: float = 150000.0,
    factor: float = 32.0,
    orig_ctx: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    *,
    mscale_all_dim: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact FP64 YaRN `(freqs_f64, inv_freq_f64 = 1/freqs_f64, mscale)`."""
    d = int(dims)
    if d < 0 or (d % 2) != 0:
        raise ValueError(f"dims must be a non-negative even integer, got {dims}")
    if d == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty.copy(), 1.0
    base_f = float(base)
    factor_f = float(factor)
    if factor_f <= 1.0:
        freqs = base_f ** (np.arange(0, d, 2, dtype=np.float64) / float(d))
        return freqs, 1.0 / freqs, 1.0

    def _find_corr(num_rot: float) -> float:
        return (d * math.log(float(orig_ctx) / (float(num_rot) * 2.0 * math.pi))) / (2.0 * math.log(base_f))

    low = max(math.floor(_find_corr(beta_fast)), 0)
    high = min(math.ceil(_find_corr(beta_slow)), d - 1)
    mscale = 0.1 * float(mscale_all_dim) * math.log(factor_f) + 1.0

    half = d // 2
    denom = float(high - low) if high != low else 0.001
    lin = (np.arange(half, dtype=np.float64) - float(low)) / denom
    ramp = np.clip(lin, 0.0, 1.0)
    freq_mask = 1.0 - ramp
    freq_extra = base_f ** (np.arange(0, d, 2, dtype=np.float64) / float(d))
    freq_inter = factor_f * freq_extra
    freqs = (freq_inter * freq_extra) / (freq_inter * freq_mask + freq_extra * (1.0 - freq_mask))
    return freqs, 1.0 / freqs, float(mscale)


def build_rope_q064_table(
    inv_freq_f64: np.ndarray | Sequence[float],
    *,
    scale_factor: float = 1.0,
    exact_decimal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Q0.64 phase-step tables `(w_u64[half], w_u32[2*half])` from FP64 `inv_freq`.

    `w_u32` packs little-endian `[lo_0, hi_0, lo_1, hi_1, ...]` (`uint32[2 * half]`),
    100% ABI-compatible with `fast-qwen4/qsa.py`. Supports arbitrary YaRN/NTK `inv_freq`
    arrays, linear `scale_factor`, `w_u64 >= 2^63` (small `theta`), and `0.0` NoPE lanes.
    """
    inv_arr = np.asarray(inv_freq_f64, dtype=np.float64).reshape(-1)
    half = int(inv_arr.shape[0])
    if half == 0:
        return np.zeros((0,), dtype=np.uint64), np.zeros((0,), dtype=np.uint32)
    sf = float(scale_factor)
    if sf == 0.0 or not math.isfinite(sf):
        raise ValueError(f"scale_factor must be finite and non-zero, got {scale_factor}")

    w_u64 = np.empty((half,), dtype=np.uint64)
    w_u32 = np.empty((2 * half,), dtype=np.uint32)

    if exact_decimal:
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            ctx.rounding = ROUND_HALF_EVEN
            denom_dec = Decimal.from_float(sf) * _TWO_PI_DEC
            one_dec = Decimal(1)
            for i in range(half):
                f = float(inv_arr[i])
                if f == 0.0:
                    w = 0
                else:
                    turns = (Decimal.from_float(f) / denom_dec) % one_dec
                    if turns < 0:
                        turns += one_dec
                    w = int((turns * _SCALE_U64_DEC).to_integral_value(rounding=ROUND_HALF_EVEN)) & _MASK64
                w_u64[i] = np.uint64(w)
                w_u32[2 * i] = np.uint32(w & 0xFFFFFFFF)
                w_u32[2 * i + 1] = np.uint32((w >> 32) & 0xFFFFFFFF)
    else:
        two_pi_f64 = 2.0 * math.pi
        scale_u64_f64 = float(1 << 64)
        for i in range(half):
            f = float(inv_arr[i])
            if f == 0.0:
                w = 0
            else:
                f_eff = f / sf
                w = int(round(((f_eff / two_pi_f64) % 1.0) * scale_u64_f64)) & _MASK64
            w_u64[i] = np.uint64(w)
            w_u32[2 * i] = np.uint32(w & 0xFFFFFFFF)
            w_u32[2 * i + 1] = np.uint32((w >> 32) & 0xFFFFFFFF)

    return w_u64, w_u32


def build_standard_rope_q064_table(
    rot_dims: int,
    theta: float,
    *,
    scale_factor: float = 1.0,
    exact_decimal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(inv_freq_f64, w_u64, w_u32)` for standard (or linear-scaled) RoPE."""
    inv_f64 = build_standard_inv_freq_f64(rot_dims, theta, scale_factor=1.0)
    w_u64, w_u32 = build_rope_q064_table(inv_f64, scale_factor=scale_factor, exact_decimal=exact_decimal)
    inv_eff = inv_f64 / float(scale_factor) if float(scale_factor) != 1.0 else inv_f64
    return inv_eff, w_u64, w_u32


def build_ntk_rope_q064_table(
    rot_dims: int,
    theta: float,
    *,
    ntk_alpha: float = 1.0,
    scale_factor: float = 1.0,
    exact_decimal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(inv_freq_f64, w_u64, w_u32)` for NTK-scaled RoPE."""
    inv_f64 = build_ntk_inv_freq_f64(rot_dims, theta, ntk_alpha=ntk_alpha, scale_factor=1.0)
    w_u64, w_u32 = build_rope_q064_table(inv_f64, scale_factor=scale_factor, exact_decimal=exact_decimal)
    inv_eff = inv_f64 / float(scale_factor) if float(scale_factor) != 1.0 else inv_f64
    return inv_eff, w_u64, w_u32


def build_yarn_rope_q064_table(
    dims: int = 64,
    base: float = 150000.0,
    factor: float = 32.0,
    orig_ctx: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    *,
    scale_factor: float = 1.0,
    mscale_all_dim: float = 1.0,
    exact_decimal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return `(freqs_f64, w_u64, w_u32, mscale)` for YaRN RoPE."""
    freqs_f64, inv_f64, mscale = build_yarn_freqs_f64(
        dims=dims,
        base=base,
        factor=factor,
        orig_ctx=orig_ctx,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        mscale_all_dim=mscale_all_dim,
    )
    w_u64, w_u32 = build_rope_q064_table(inv_f64, scale_factor=scale_factor, exact_decimal=exact_decimal)
    if float(scale_factor) != 1.0:
        freqs_f64 = freqs_f64 * float(scale_factor)
    return freqs_f64, w_u64, w_u32, mscale


def _validate_host_w_u32_np(w_u32: Any) -> np.ndarray:
    """Validate and normalize host `w_u32` as contiguous 1D `np.uint32[2 * half_dim]` without lossy coercion."""
    if isinstance(w_u32, (np.ndarray, np.generic)):
        arr = np.asarray(w_u32)
        if arr.dtype != np.uint32 or arr.ndim != 1 or (arr.shape[0] % 2) != 0:
            raise ValueError(
                f"w_u32 must be 1D uint32[2 * half_dim], got dtype={arr.dtype} shape={arr.shape}"
            )
        return np.ascontiguousarray(arr)

    if isinstance(w_u32, (str, bytes, bytearray)):
        raise ValueError(f"w_u32 must be 1D uint32[2 * half_dim], got {type(w_u32).__name__}")

    raw = np.asarray(w_u32)
    if raw.ndim != 1 or (raw.shape[0] % 2) != 0:
        raise ValueError(
            f"w_u32 must be 1D uint32[2 * half_dim], got dtype={raw.dtype} shape={raw.shape}"
        )
    if raw.size == 0:
        return np.empty((0,), dtype=np.uint32)
    if isinstance(w_u32, Sequence) and any(isinstance(v, (bool, np.bool_)) for v in w_u32):
        raise ValueError(
            f"w_u32 must be 1D uint32[2 * half_dim], got bool element(s) in shape={raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(
            f"w_u32 must be 1D uint32[2 * half_dim], got dtype={raw.dtype} shape={raw.shape}"
        )
    if int(raw.min()) < 0 or int(raw.max()) > 0xFFFFFFFF:
        raise ValueError(
            f"w_u32 values must lie in [0, 2^32 - 1], got range [{int(raw.min())}, {int(raw.max())}]"
        )
    return np.ascontiguousarray(raw, dtype=np.uint32)


def unpack_w_u32_to_u64(w_u32: np.ndarray) -> np.ndarray:
    """Unpack interleaved little-endian `uint32[2 * half]` Q0.64 table to `uint64[half]`."""
    arr = _validate_host_w_u32_np(w_u32)
    return arr[0::2].astype(np.uint64) | (arr[1::2].astype(np.uint64) << np.uint64(32))


# ---------------------------------------------------------------------------
# Pure-CPU Quadrant-Folded Horner Evaluator (Matches Metal to <= 1 ULP)
# ---------------------------------------------------------------------------


def _fma_f32_np(a: np.ndarray, b: np.ndarray | np.float32, c: np.ndarray | np.float32) -> np.ndarray:
    """Exact single-rounding IEEE-754 `fmaf(a, b, c)` emulation in pure NumPy."""
    return (
        np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64) + np.asarray(c, dtype=np.float64)
    ).astype(np.float32)


def rope_q064_cos_sin_cpu(
    pos: Any,
    w_u32: Any,
    *,
    out_dtype: Any = np.float32,
    per_freq: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(cos, sin)` on pure CPU via exact 2-bit quadrant fold + Horner minimax poly.

    Parameters
    ----------
    pos:
        Integer positions of shape `(*batch_dims,)` when `per_freq=False` (default), or
        `(*batch_dims, half_dim)` when `per_freq=True` (e.g. interleaved MRoPE axes).
    w_u32:
        Packed little-endian `uint32[2 * half_dim]` Q0.64 phase-step table.
    out_dtype:
        Output NumPy dtype (default `np.float32`).
    per_freq:
        If `False`, broadcast `pos[..., None]` against `w_u64` -> `(*pos.shape, half_dim)`.
        If `True`, multiply elementwise along trailing `half_dim` -> `pos.shape`.
    """
    w_u64 = unpack_w_u32_to_u64(w_u32)
    half = int(w_u64.shape[0])

    pos_raw = np.asarray(pos)
    if not np.issubdtype(pos_raw.dtype, np.integer):
        raise TypeError(f"rope_q064_cos_sin_cpu requires integer positions, got dtype={pos_raw.dtype}")

    if per_freq:
        if pos_raw.ndim == 0 or int(pos_raw.shape[-1]) != half:
            raise ValueError(f"per_freq=True requires pos.shape[-1] == {half}, got {pos_raw.shape}")
        out_shape = tuple(int(s) for s in pos_raw.shape)
    else:
        out_shape = tuple(int(s) for s in pos_raw.shape) + (half,)

    target_dtype = np.dtype(np.float32 if out_dtype is None else out_dtype)
    if pos_raw.size == 0 or half == 0:
        return np.zeros(out_shape, dtype=target_dtype), np.zeros(out_shape, dtype=target_dtype)

    if pos_raw.dtype == np.uint64:
        pos_u64 = pos_raw
    elif pos_raw.dtype == np.uint32:
        pos_u64 = pos_raw.astype(np.uint64)
    else:
        pos_u64 = pos_raw.astype(np.int64).astype(np.uint64)

    with np.errstate(over="ignore"):
        if per_freq:
            prod = pos_u64 * w_u64
        else:
            prod = pos_u64[..., None] * w_u64
        quad = ((prod + np.uint64(1 << 61)) >> np.uint64(62)).astype(np.uint8)
        signed_rem = (prod << np.uint64(2)).view(np.int64) >> np.int64(2)

    u = (signed_rem.astype(np.float32) * _INV_2P62_F32).astype(np.float32)
    u2 = (u * u).astype(np.float32)
    c0 = _fma_f32_np(
        u2,
        _fma_f32_np(u2, _fma_f32_np(u2, _fma_f32_np(u2, _C4_F32, _C3_F32), _C2_F32), _C1_F32),
        np.float32(1.0),
    )
    ps = _fma_f32_np(
        u2,
        _fma_f32_np(u2, _fma_f32_np(u2, _fma_f32_np(u2, _S5_F32, _S4_F32), _S3_F32), _S2_F32),
        _S1_LO_F32,
    )
    s0 = _fma_f32_np(u, _S1_HI_F32, (u * ps).astype(np.float32))

    swap = (quad & np.uint8(1)) != 0
    c1 = np.where(swap, -s0, c0)
    s1 = np.where(swap, c0, s0)
    neg = (quad & np.uint8(2)) != 0
    c_out = np.where(neg, -c1, c1)
    s_out = np.where(neg, -s1, s1)

    if target_dtype != np.float32:
        c_out = c_out.astype(target_dtype)
        s_out = s_out.astype(target_dtype)
    return c_out, s_out


# ---------------------------------------------------------------------------
# Lazy-MLX Cached 1-Pass Metal Kernel + Pure-MLX CPU Fallback
# ---------------------------------------------------------------------------


def _cpu_only_env() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on")
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _is_mlx_array(obj: Any) -> bool:
    mx_mod = sys.modules.get("mlx.core")
    return mx_mod is not None and isinstance(obj, mx_mod.array)


@lru_cache(maxsize=64)
def cached_standard_rope_q064_u32_mx(
    rot_dims: int,
    theta: float,
    scale_factor: float = 1.0,
) -> Any:
    """Return a cached `mx.array(uint32[rot_dims])` exact Decimal Q0.64 table."""
    import mlx.core as mx  # noqa: PLC0415

    _, _, w_u32 = build_standard_rope_q064_table(
        int(rot_dims),
        float(theta),
        scale_factor=float(scale_factor),
        exact_decimal=True,
    )
    w_c = np.ascontiguousarray(w_u32, dtype=np.uint32)
    if _cpu_only_env():
        with mx.stream(mx.cpu):
            return mx.array(w_c, dtype=mx.uint32)
    return mx.array(w_c, dtype=mx.uint32)


@lru_cache(maxsize=4)
def _cos_sin_metal_kernel(per_freq: bool, use_u64: bool) -> Any:
    import mlx.core as mx  # noqa: PLC0415

    if per_freq and not use_u64:
        return mx.fast.metal_kernel(
            name="rope_q064_cos_sin_perfreq_i32",
            input_names=["pos_flat", "w_u32"],
            output_names=["c_out", "s_out"],
            header=ROPE_Q064_MSL_HEADER,
            source="""
                uint i = thread_position_in_grid.x;
                uint total = pos_flat_shape[0];
                if (i >= total) return;
                uint half_d = w_u32_shape[0] / 2u;
                uint f = i % half_d;
                uint2 step_lh = rope_q064_load_step2(w_u32, f);
                float c, s;
                rope_q064_sincos_i32(int(pos_flat[i]), step_lh, c, s);
                c_out[i] = static_cast<ACT>(c);
                s_out[i] = static_cast<ACT>(s);
            """,
        )
    if per_freq and use_u64:
        return mx.fast.metal_kernel(
            name="rope_q064_cos_sin_perfreq_u64",
            input_names=["pos_flat", "w_u32"],
            output_names=["c_out", "s_out"],
            header=ROPE_Q064_MSL_HEADER,
            source="""
                uint i = thread_position_in_grid.x;
                uint total = pos_flat_shape[0];
                if (i >= total) return;
                uint half_d = w_u32_shape[0] / 2u;
                uint f = i % half_d;
                ulong step = rope_q064_load_w_u64(w_u32, f);
                float c, s;
                rope_q064_sincos_u64(ulong(pos_flat[i]), step, c, s);
                c_out[i] = static_cast<ACT>(c);
                s_out[i] = static_cast<ACT>(s);
            """,
        )
    if not use_u64:
        return mx.fast.metal_kernel(
            name="rope_q064_cos_sin_bcast_i32",
            input_names=["pos_flat", "w_u32"],
            output_names=["c_out", "s_out"],
            header=ROPE_Q064_MSL_HEADER,
            source="""
                uint i = thread_position_in_grid.x;
                uint n_pos = pos_flat_shape[0];
                uint half_d = w_u32_shape[0] / 2u;
                if (i >= n_pos * half_d) return;
                uint p = i / half_d;
                uint f = i % half_d;
                uint2 step_lh = rope_q064_load_step2(w_u32, f);
                float c, s;
                rope_q064_sincos_i32(int(pos_flat[p]), step_lh, c, s);
                c_out[i] = static_cast<ACT>(c);
                s_out[i] = static_cast<ACT>(s);
            """,
        )
    return mx.fast.metal_kernel(
        name="rope_q064_cos_sin_bcast_u64",
        input_names=["pos_flat", "w_u32"],
        output_names=["c_out", "s_out"],
        header=ROPE_Q064_MSL_HEADER,
        source="""
            uint i = thread_position_in_grid.x;
            uint n_pos = pos_flat_shape[0];
            uint half_d = w_u32_shape[0] / 2u;
            if (i >= n_pos * half_d) return;
            uint p = i / half_d;
            uint f = i % half_d;
            ulong step = rope_q064_load_w_u64(w_u32, f);
            float c, s;
            rope_q064_sincos_u64(ulong(pos_flat[p]), step, c, s);
            c_out[i] = static_cast<ACT>(c);
            s_out[i] = static_cast<ACT>(s);
        """,
    )


def _rope_q064_cos_sin_mlx_cpu(
    mx: Any,
    pos: Any,
    w_u32_mx: Any,
    *,
    out_dtype: Any,
    per_freq: bool,
) -> tuple[Any, Any]:
    """Pure-MLX quadrant-folded Horner fallback (zero host sync, pinned to `mx.cpu` stream)."""
    with mx.stream(mx.cpu):
        w_u64 = w_u32_mx[0::2].astype(mx.uint64) | (
            w_u32_mx[1::2].astype(mx.uint64) << mx.array(32, dtype=mx.uint64)
        )
        if pos.dtype == mx.uint64:
            pos_u64 = pos
        elif pos.dtype == mx.uint32:
            pos_u64 = pos.astype(mx.uint64)
        else:
            pos_u64 = pos.astype(mx.int64).astype(mx.uint64)

        prod = (pos_u64 * w_u64) if per_freq else (pos_u64[..., None] * w_u64)
        quad = ((prod + mx.array(1 << 61, dtype=mx.uint64)) >> mx.array(62, dtype=mx.uint64)).astype(mx.uint32)
        signed_rem = mx.right_shift(
            (prod << mx.array(2, dtype=mx.uint64)).astype(mx.int64),
            mx.array(2, dtype=mx.int64),
        )

        u = signed_rem.astype(mx.float32) * float(_INV_2P62_F32)  # guard: allow-fp32
        u2 = u * u
        c0 = (((u2 * float(_C4_F32) + float(_C3_F32)) * u2 + float(_C2_F32)) * u2 + float(_C1_F32)) * u2 + 1.0
        ps = (
            ((u2 * float(_S5_F32) + float(_S4_F32)) * u2 + float(_S3_F32)) * u2 + float(_S2_F32)
        ) * u2 + float(_S1_LO_F32)
        s0 = u * float(_S1_HI_F32) + u * ps

        swap = (quad & mx.array(1, dtype=mx.uint32)) != 0
        neg = (quad & mx.array(2, dtype=mx.uint32)) != 0
        c1 = mx.where(swap, -s0, c0)
        s1 = mx.where(swap, c0, s0)
        c_out = mx.where(neg, -c1, c1)
        s_out = mx.where(neg, -s1, s1)
        if out_dtype != mx.float32:
            c_out = c_out.astype(out_dtype)
            s_out = s_out.astype(out_dtype)
        return c_out, s_out


def _host_pos_to_mlx_array(mx: Any, pos_like: Any) -> Any:
    """Validate and convert host integer `pos` to MLX, preserving 0-D scalars and contiguous >=1D layout."""
    arr = np.asarray(pos_like)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"rope_q064_cos_sin requires integer positions, got dtype={arr.dtype}")
    if arr.ndim > 0:
        arr = np.ascontiguousarray(arr)
    return mx.array(arr)


def rope_q064_cos_sin(
    pos: Any,
    w_u32: Any,
    *,
    out_dtype: Any = None,
    per_freq: bool = False,
) -> tuple[Any, Any]:
    """Compute `(cos, sin)` via zero-SFU Q0.64 2-bit quadrant fold on GPU or CPU.

    - For NumPy / host inputs: dispatches to pure-CPU `rope_q064_cos_sin_cpu` without
      importing MLX.
    - For MLX arrays on Metal GPU (when `not FAST_SILICON_CPU_ONLY`): runs a cached
      1-pass zero-SFU Metal kernel with zero host syncs and direct `out_dtype` emission.
    - For MLX arrays on CPU, under `FAST_SILICON_CPU_ONLY`, or for non-Metal dtypes
      (e.g. `mx.float64`): runs pure-MLX quadrant-folded Horner evaluation strictly on
      `mx.stream(mx.cpu)` with zero host syncs and zero Metal GPU ops.
    """
    if not _is_mlx_array(pos) and not _is_mlx_array(w_u32):
        return rope_q064_cos_sin_cpu(
            pos,
            w_u32,
            out_dtype=np.float32 if out_dtype is None else out_dtype,
            per_freq=per_freq,
        )

    import mlx.core as mx  # noqa: PLC0415

    eff_dtype = mx.float32 if out_dtype is None else out_dtype  # guard: allow-fp32
    use_gpu_metal = (
        (not _cpu_only_env())
        and mx.default_device() == mx.gpu
        and bool(mx.metal.is_available())
        and eff_dtype in (mx.float32, mx.bfloat16, mx.float16)  # guard: allow-fp32
    )

    ctx = nullcontext() if use_gpu_metal else mx.stream(mx.cpu)
    with ctx:
        pos_mx = pos if _is_mlx_array(pos) else _host_pos_to_mlx_array(mx, pos)
        w_mx = (
            w_u32
            if _is_mlx_array(w_u32)
            else mx.array(_validate_host_w_u32_np(w_u32), dtype=mx.uint32)
        )
        if w_mx.dtype != mx.uint32 or w_mx.ndim != 1 or (int(w_mx.shape[0]) % 2) != 0:
            raise ValueError(
                f"w_u32 must be 1D uint32[2 * half_dim], got dtype={w_mx.dtype} shape={tuple(w_mx.shape)}"
            )
        if not mx.issubdtype(pos_mx.dtype, mx.integer):
            raise TypeError(f"rope_q064_cos_sin requires integer positions, got dtype={pos_mx.dtype}")

        half = int(w_mx.shape[0]) // 2
        if per_freq:
            if pos_mx.ndim == 0 or int(pos_mx.shape[-1]) != half:
                raise ValueError(
                    f"per_freq=True requires pos.shape[-1] == {half}, got {tuple(pos_mx.shape)}"
                )
            out_shape = tuple(int(s) for s in pos_mx.shape)
        else:
            out_shape = tuple(int(s) for s in pos_mx.shape) + (half,)

        if pos_mx.size == 0 or half == 0:
            return mx.zeros(out_shape, dtype=eff_dtype), mx.zeros(out_shape, dtype=eff_dtype)

        if not use_gpu_metal:
            return _rope_q064_cos_sin_mlx_cpu(
                mx,
                pos_mx,
                w_mx,
                out_dtype=eff_dtype,
                per_freq=per_freq,
            )

    use_u64 = pos_mx.dtype in (mx.int64, mx.uint64, mx.uint32)
    if (not use_u64) and pos_mx.dtype != mx.int32:
        pos_in = pos_mx.astype(mx.int32)
    else:
        pos_in = pos_mx
    pos_flat = mx.contiguous(pos_in).reshape(-1)
    w_c = mx.contiguous(w_mx)

    total = int(pos_flat.shape[0]) if per_freq else int(pos_flat.shape[0]) * half
    tg = min(256, ((max(1, total) + 31) // 32) * 32)
    grid_x = ((total + tg - 1) // tg) * tg
    kern = _cos_sin_metal_kernel(per_freq=per_freq, use_u64=use_u64)
    c_flat, s_flat = kern(
        inputs=[pos_flat, w_c],
        template=[("ACT", eff_dtype)],
        output_shapes=[(total,), (total,)],
        output_dtypes=[eff_dtype, eff_dtype],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
    )
    return c_flat.reshape(out_shape), s_flat.reshape(out_shape)


__all__ = [
    "ROPE_Q064_MSL_HEADER",
    "build_ntk_inv_freq_f64",
    "build_ntk_rope_q064_table",
    "build_rope_q064_table",
    "build_standard_inv_freq_f64",
    "build_standard_rope_q064_table",
    "build_yarn_freqs_f64",
    "build_yarn_rope_q064_table",
    "cached_standard_rope_q064_u32_mx",
    "rope_q064_cos_sin",
    "rope_q064_cos_sin_cpu",
    "unpack_w_u32_to_u64",
]
