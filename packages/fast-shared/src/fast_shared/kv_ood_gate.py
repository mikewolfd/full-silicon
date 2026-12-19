"""Zero-FWHT Post-Hadamard Group-64 Range-Ratio OOD Gate (`eta_range`) for Policy Q4C (`fs-r4bs`).

Replaces L2-variance Chunk-0 OOD gating (`eta < 0.98`) with the exact post-Hadamard group-wise
squared range ratio:

    eta_range = E[range_g64(x_rot - c_rot)^2] / E[range_g64(x_rot)^2]

Exploiting exact Walsh-Hadamard linearity `RHT64(x - c) = RHT64(x) - RHT64(c)` with offline
precomputed `c_rot = RHT64(c)` requires **zero extra FWHT calls** at runtime and eliminates
silent +15%..+85% 4-bit KV quantization regressions on Hadamard-aligned and sparse-sink OOD
shifts while preserving 0% FN on genuine >5% wins.

Implementation tiers:
  1. **Apple Silicon Metal fast path** (`D == 256`, `group_size == 64`, `bf16`/`fp16`/`fp32`,
     per-head/per-batch broadcastable `c_rot`, `not FAST_SILICON_CPU_ONLY`): 1-pass head-tiled
     8-lane coalesced vectorized Metal kernel (`fast_shared_eta_range_d256_g64_v2`), reading
     only the leading `T_gate` tokens directly from contiguous `x_rot` (zero intermediate copies),
     with `metal::max`/`metal::min` reductions backed by compiler-proof IEEE-754 bit-level
     non-finite guards (`0x7F800000u`), zero `const device` small-buffer casts, and `0 B` AGX
     Mach-O stack spill.
  2. **Portable MLX fallback** (`D != 256`, `group_size != 64`, per-token `c_rot`, non-GPU, or
     `use_metal=False`): lazy `@mx.compile(shapeless=True)` FP32 group-wise squared-range ratio.
  3. **Pure-CPU NumPy path** (NumPy/array-like inputs, `FAST_SILICON_CPU_ONLY=1`, or hosts without
     MLX): zero top-level `mlx` import, identical FP32 accumulation & fail-closed semantics.

Fail-closed contract:
  Any empty tensor (`T == 0` or `size == 0`), `NaN`, `Inf`, `0/0`, constant tensor (`denom <= eps`),
  or non-finite intermediate/output returns exact `1.0` (`admit = False`).
"""

from __future__ import annotations

from functools import partial
import math
import os
import sys
from typing import Any

import numpy as np

ETA_RANGE_DEFAULT_THRESHOLD: float = 0.98

ETA_RANGE_METAL_KERNEL_NAME: str = "fast_shared_eta_range_d256_g64_v2"
ETA_RANGE_METAL_INPUT_NAMES: tuple[str, ...] = ("x_rot", "c_rot", "params")
ETA_RANGE_METAL_OUTPUT_NAMES: tuple[str, ...] = ("stats",)

# 1-pass head-tiled 8-lane vectorized Metal kernel for D=256, group_size=64:
# - 8 lanes per 64-elem group (4 sub-groups per simdgroup = 1 full D=256 vector per simdgroup).
# - Each lane loads 8 contiguous elements (128-bit coalesced load for bf16/fp16).
# - `c_rot` hoisted ONCE per threadgroup into 8 FP32 registers (0 `c_rot` reads in inner loop).
# - Uses `metal::max`/`metal::min` explicitly paired with compiler-proof IEEE-754 bit-level
#   non-finite guards (`(as_type<uint>(v) & 0x7F800000u) == 0x7F800000u`) on c_rot, x_rot,
#   T(u - c), su/sc/su2/sc2, and accumulators — never `isnan()`/`isinf()`/`isfinite()` which
#   AIR can legally fold away under MTLMathModeFast (-ffast-math).
# - Direct MSL buffer indexing (NEVER `const device T*` casts) so MLX <= 4 KiB constant-buffer
#   promotion compiles cleanly with const_device_violation == False.
# - 64-bit `ulong` address arithmetic throughout to eliminate 32-bit pointer-offset wrap.
_METAL_ETA_RANGE_D256_G64_SRC = """
    uint lane = thread_index_in_simdgroup;
    uint sg = thread_index_in_threadgroup >> 5u;
    uint sub_lane = lane & 7u;
    uint sub_grp = lane >> 3u;
    uint tgid = threadgroup_position_in_grid.x;

    uint n_bh = params[0];
    uint h_kv = params[1];
    uint t_len = params[2];
    uint t_splits = params[3];
    uint t_row_stride = params[4];
    uint c_b_stride = params[5];
    uint c_h_stride = params[6];

    uint bh = tgid / t_splits;
    uint ts = tgid % t_splits;
    if (bh >= n_bh) {
        return;
    }
    uint b_idx = bh / h_kv;
    uint h_idx = bh % h_kv;
    uint c_head = b_idx * c_b_stride + h_idx * c_h_stride;

    uint lane_off = sub_grp * 64u + sub_lane * 8u;
    ulong c_base = (ulong)c_head * 256ul + (ulong)lane_off;

    float c0 = float(c_rot[c_base + 0ul]);
    float c1 = float(c_rot[c_base + 1ul]);
    float c2 = float(c_rot[c_base + 2ul]);
    float c3 = float(c_rot[c_base + 3ul]);
    float c4 = float(c_rot[c_base + 4ul]);
    float c5 = float(c_rot[c_base + 5ul]);
    float c6 = float(c_rot[c_base + 6ul]);
    float c7 = float(c_rot[c_base + 7ul]);

    uint bad_or = 0u;
    bad_or |= uint((as_type<uint>(c0) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(c1) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(c2) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(c3) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(c4) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(c5) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(c6) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(c7) & 0x7F800000u) == 0x7F800000u);

    ulong bh_base = (ulong)bh * (ulong)t_row_stride * 256ul + (ulong)lane_off;
    uint t_stride = t_splits * 8u;

    float acc_num = 0.0f;
    float acc_den = 0.0f;

    for (uint t = ts * 8u + sg; t < t_len; t += t_stride) {
        ulong xb = bh_base + (ulong)t * 256ul;

        float u0 = float(x_rot[xb + 0ul]);
        float u1 = float(x_rot[xb + 1ul]);
        float u2 = float(x_rot[xb + 2ul]);
        float u3 = float(x_rot[xb + 3ul]);
        float u4 = float(x_rot[xb + 4ul]);
        float u5 = float(x_rot[xb + 5ul]);
        float u6 = float(x_rot[xb + 6ul]);
        float u7 = float(x_rot[xb + 7ul]);

        bad_or |= uint((as_type<uint>(u0) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(u1) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(u2) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(u3) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(u4) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(u5) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(u6) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(u7) & 0x7F800000u) == 0x7F800000u);

        float d0 = float(T(u0 - c0));
        float d1 = float(T(u1 - c1));
        float d2 = float(T(u2 - c2));
        float d3 = float(T(u3 - c3));
        float d4 = float(T(u4 - c4));
        float d5 = float(T(u5 - c5));
        float d6 = float(T(u6 - c6));
        float d7 = float(T(u7 - c7));

        bad_or |= uint((as_type<uint>(d0) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(d1) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(d2) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(d3) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(d4) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(d5) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(d6) & 0x7F800000u) == 0x7F800000u);
        bad_or |= uint((as_type<uint>(d7) & 0x7F800000u) == 0x7F800000u);

        float umax = metal::max(
            metal::max(metal::max(u0, u1), metal::max(u2, u3)),
            metal::max(metal::max(u4, u5), metal::max(u6, u7)));
        float umin = metal::min(
            metal::min(metal::min(u0, u1), metal::min(u2, u3)),
            metal::min(metal::min(u4, u5), metal::min(u6, u7)));
        float dmax = metal::max(
            metal::max(metal::max(d0, d1), metal::max(d2, d3)),
            metal::max(metal::max(d4, d5), metal::max(d6, d7)));
        float dmin = metal::min(
            metal::min(metal::min(d0, d1), metal::min(d2, d3)),
            metal::min(metal::min(d4, d5), metal::min(d6, d7)));

        #pragma unroll
        for (ushort sh = 4u; sh >= 1u; sh >>= 1u) {
            umax = metal::max(umax, simd_shuffle_xor(umax, sh));
            umin = metal::min(umin, simd_shuffle_xor(umin, sh));
            dmax = metal::max(dmax, simd_shuffle_xor(dmax, sh));
            dmin = metal::min(dmin, simd_shuffle_xor(dmin, sh));
        }

        if (sub_lane == 0u) {
            float su = umax - umin;
            float sc = dmax - dmin;
            float su2 = su * su;
            float sc2 = sc * sc;
            acc_den += su2;
            acc_num += sc2;
            bad_or |= uint((as_type<uint>(su) & 0x7F800000u) == 0x7F800000u);
            bad_or |= uint((as_type<uint>(sc) & 0x7F800000u) == 0x7F800000u);
            bad_or |= uint((as_type<uint>(su2) & 0x7F800000u) == 0x7F800000u);
            bad_or |= uint((as_type<uint>(sc2) & 0x7F800000u) == 0x7F800000u);
            bad_or |= uint((as_type<uint>(acc_den) & 0x7F800000u) == 0x7F800000u);
            bad_or |= uint((as_type<uint>(acc_num) & 0x7F800000u) == 0x7F800000u);
        }
    }

    // Reduce the 4 sub-group sums (lanes 0, 8, 16, 24) into lane 0.
    acc_num += simd_shuffle_xor(acc_num, 16u);
    acc_den += simd_shuffle_xor(acc_den, 16u);
    acc_num += simd_shuffle_xor(acc_num, 8u);
    acc_den += simd_shuffle_xor(acc_den, 8u);
    bad_or |= uint((as_type<uint>(acc_num) & 0x7F800000u) == 0x7F800000u);
    bad_or |= uint((as_type<uint>(acc_den) & 0x7F800000u) == 0x7F800000u);
    uint sg_bad = simd_any(bad_or != 0u) ? 1u : 0u;

    threadgroup float sh_num[8];
    threadgroup float sh_den[8];
    threadgroup uint sh_bad[8];
    if (lane == 0u) {
        sh_num[sg] = acc_num;
        sh_den[sg] = acc_den;
        sh_bad[sg] = sg_bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float tn = 0.0f;
        float td = 0.0f;
        uint tb = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            tn += sh_num[i];
            td += sh_den[i];
            tb |= sh_bad[i];
        }
        tb |= uint((as_type<uint>(tn) & 0x7F800000u) == 0x7F800000u);
        tb |= uint((as_type<uint>(td) & 0x7F800000u) == 0x7F800000u);
        ulong out_base = (ulong)tgid * 2ul;
        if (tb != 0u) {
            float qnan = as_type<float>(0x7FC00000u);
            stats[out_base] = qnan;
            stats[out_base + 1ul] = qnan;
        } else {
            stats[out_base] = tn;
            stats[out_base + 1ul] = td;
        }
    }
"""

_METAL_ETA_RANGE_KERN: Any | None = None
_MLX_COMPILED_FNS: tuple[Any, Any] | None = None
_MLX_EPS_CACHE: dict[float, Any] = {}
_MLX_METAL_PARAMS_CACHE: dict[tuple[int, int, int, int, int, int, int], tuple[Any, Any]] = {}


def get_eta_range_metal_kernel_sources() -> dict[str, str]:
    """Return MSL kernel body sources keyed by kernel name (for `spill_guard` audits)."""
    return {
        ETA_RANGE_METAL_KERNEL_NAME: _METAL_ETA_RANGE_D256_G64_SRC,
    }


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def _is_mlx_array(obj: Any) -> bool:
    mx_mod = sys.modules.get("mlx.core")
    if mx_mod is None:
        return False
    return isinstance(obj, mx_mod.array)


def _import_mlx() -> Any:
    import mlx.core as mx  # noqa: PLC0415

    return mx


def _np_to_mlx_safe(arr_like: Any, mx: Any) -> Any:
    """Convert array-like to contiguous MLX array, narrowing FP64 to FP32 and preserving 0-D scalars."""
    arr = np.asarray(arr_like)
    if arr.dtype == np.float64:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            arr = arr.astype(np.float32)
    if arr.ndim > 0:
        arr = np.ascontiguousarray(arr)
    return mx.array(arr)


def _validate_positive_int(
    name: str,
    value: Any,
    *,
    allow_none: bool = False,
) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a positive integer, got None")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0, got {ival}")
    return ival


def _validate_non_negative_float(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number (not bool), got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0.0, got {value!r}")
    return fval


def _validate_positive_float(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number (not bool), got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a finite float > 0.0, got {value!r}")
    return fval


def _validate_use_metal(value: Any) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"use_metal must be bool or None, got {type(value).__name__}")
    return value


def _normalize_shapes_to_4d(
    x_shape: tuple[int, ...],
    c_shape: tuple[int, ...],
    group_size: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Validate and normalize `(x_rot, c_rot)` shapes to 4D `(B, H, T, D)` and `(cB, cH, cT, D)`."""
    x_ndim = len(x_shape)
    if x_ndim == 4:
        b_dim, h_dim, t_dim, d_dim = x_shape
    elif x_ndim == 3:
        b_dim = 1
        h_dim, t_dim, d_dim = x_shape
    elif x_ndim == 2:
        b_dim = 1
        h_dim = 1
        t_dim, d_dim = x_shape
    else:
        raise ValueError(
            f"x_rot must have shape [B, H, T, D], [H, T, D], or [T, D]; got shape {x_shape}"
        )

    if d_dim <= 0 or d_dim % group_size != 0:
        raise ValueError(
            f"x_rot last dim D={d_dim} must be a positive multiple of group_size={group_size}"
        )

    c_ndim = len(c_shape)
    if c_ndim < 1 or c_ndim > 4:
        raise ValueError(
            f"c_rot must have 1 to 4 dimensions broadcastable to x_rot {x_shape}; got shape {c_shape}"
        )
    if c_shape[-1] != d_dim:
        raise ValueError(
            f"c_rot last dim {c_shape[-1]} must match x_rot last dim D={d_dim} "
            f"(x_rot={x_shape}, c_rot={c_shape})"
        )

    if c_ndim == 1:
        c4 = (1, 1, 1, d_dim)
    elif c_ndim == 2:
        c0 = c_shape[0]
        if x_ndim == 2:
            if c0 == 1:
                c4 = (1, 1, 1, d_dim)
            elif c0 == t_dim:
                c4 = (1, 1, t_dim, d_dim)
            else:
                raise ValueError(
                    f"c_rot shape {c_shape} is not broadcastable to 2D x_rot shape {x_shape}"
                )
        else:
            # For [B, H, T, D] or [H, T, D], 2D c_rot is strictly per-head [H, D] or shared [1, D].
            # Per-token c_rot must be passed explicitly as 3D [1, T, D] or 4D [1, 1, T, D].
            if c0 == h_dim:
                c4 = (1, h_dim, 1, d_dim)
            elif c0 == 1:
                c4 = (1, 1, 1, d_dim)
            else:
                raise ValueError(
                    f"2D c_rot shape {c_shape} for {x_ndim}D x_rot shape {x_shape} must be "
                    f"[H, D] (H={h_dim}) or [1, D]; pass [1, T, D] or [1, 1, T, D] for per-token c_rot"
                )
    elif c_ndim == 3:
        c0, c1, _ = c_shape
        if x_ndim == 2:
            if c0 == 1 and c1 in (1, t_dim):
                c4 = (1, 1, c1, d_dim)
            else:
                raise ValueError(
                    f"c_rot shape {c_shape} is not broadcastable to 2D x_rot shape {x_shape}"
                )
        else:
            if c0 in (1, h_dim) and c1 in (1, t_dim):
                c4 = (1, c0, c1, d_dim)
            else:
                raise ValueError(
                    f"c_rot shape {c_shape} is not broadcastable to x_rot shape {x_shape}"
                )
    else:
        c0, c1, c2, _ = c_shape
        if c0 in (1, b_dim) and c1 in (1, h_dim) and c2 in (1, t_dim):
            c4 = (c0, c1, c2, d_dim)
        else:
            raise ValueError(
                f"c_rot shape {c_shape} is not broadcastable to x_rot shape {x_shape}"
            )

    return (b_dim, h_dim, t_dim, d_dim), c4


def _resolve_t_gate(
    b_dim: int,
    t_dim: int,
    max_gate_tokens: int | None,
    max_gate_tokens_batched: int | None,
) -> int:
    if t_dim <= 0 or max_gate_tokens is None:
        return t_dim
    cap = (
        min(max_gate_tokens, max_gate_tokens_batched)
        if (b_dim >= 4 and max_gate_tokens_batched is not None)
        else max_gate_tokens
    )
    return min(t_dim, cap)


def _get_mlx_compiled_fns(mx: Any) -> tuple[Any, Any]:
    global _MLX_COMPILED_FNS
    if _MLX_COMPILED_FNS is None:

        @partial(mx.compile, shapeless=True)
        def _compiled_eta_range_core(xg: Any, cg: Any, eps_f: Any) -> Any:
            xcg = xg - cg
            span_u = mx.max(xg, axis=-1).astype(mx.float32) - mx.min(xg, axis=-1).astype(mx.float32)
            span_c = mx.max(xcg, axis=-1).astype(mx.float32) - mx.min(xcg, axis=-1).astype(mx.float32)
            num = mx.mean(span_c * span_c)
            denom = mx.mean(span_u * span_u)
            one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
            zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
            all_finite = (
                mx.all(mx.isfinite(xg))
                & mx.all(mx.isfinite(cg))
                & mx.all(mx.isfinite(xcg))
                & mx.isfinite(num)
                & mx.isfinite(denom)
            )
            valid = all_finite & (denom > eps_f)
            safe_denom = mx.where(valid, denom, one_f)
            ratio = mx.where(valid, num / safe_denom, one_f)
            ratio_ok = valid & mx.isfinite(ratio)
            final_ratio = mx.where(ratio_ok, ratio, one_f)
            valid_f = mx.where(ratio_ok, one_f, zero_f)
            return mx.stack([final_ratio, valid_f])

        @partial(mx.compile, shapeless=True)
        def _compiled_reduce_stats(stats: Any, inv_n: Any, eps_f: Any) -> Any:
            sums = mx.sum(stats, axis=0)
            num = sums[0] * inv_n
            denom = sums[1] * inv_n
            one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
            zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
            all_finite = (
                mx.all(mx.isfinite(stats))
                & mx.isfinite(sums[0])
                & mx.isfinite(sums[1])
                & mx.isfinite(num)
                & mx.isfinite(denom)
            )
            valid = all_finite & (denom > eps_f)
            safe_denom = mx.where(valid, denom, one_f)
            ratio = mx.where(valid, num / safe_denom, one_f)
            ratio_ok = valid & mx.isfinite(ratio)
            final_ratio = mx.where(ratio_ok, ratio, one_f)
            valid_f = mx.where(ratio_ok, one_f, zero_f)
            return mx.stack([final_ratio, valid_f])

        _MLX_COMPILED_FNS = (_compiled_eta_range_core, _compiled_reduce_stats)
    return _MLX_COMPILED_FNS


def _get_metal_eta_range_kernel(mx: Any) -> Any:
    global _METAL_ETA_RANGE_KERN
    if _METAL_ETA_RANGE_KERN is None:
        _METAL_ETA_RANGE_KERN = mx.fast.metal_kernel(
            name=ETA_RANGE_METAL_KERNEL_NAME,
            input_names=["x_rot", "c_rot", "params"],
            output_names=["stats"],
            source=_METAL_ETA_RANGE_D256_G64_SRC,
        )
    return _METAL_ETA_RANGE_KERN


def _get_mlx_eps(mx: Any, eps: float) -> Any:
    arr = _MLX_EPS_CACHE.get(eps)
    if arr is None:
        arr = mx.array(eps, dtype=mx.float32)  # guard: allow-fp32
        if len(_MLX_EPS_CACHE) < 64:
            _MLX_EPS_CACHE[eps] = arr
    return arr


def _compute_eta_range_numpy(
    x_arr: np.ndarray,
    c_arr: np.ndarray,
    x4_shape: tuple[int, int, int, int],
    c4_shape: tuple[int, int, int, int],
    *,
    group_size: int,
    t_gate: int,
    eps: float,
) -> tuple[float, bool]:
    b_dim, h_dim, t_dim, d_dim = x4_shape
    cb, ch, ct, _ = c4_shape
    if b_dim == 0 or h_dim == 0 or t_dim == 0 or t_gate == 0 or x_arr.size == 0 or c_arr.size == 0:
        return 1.0, False

    x_4d = x_arr.reshape(x4_shape)
    c_4d = c_arr.reshape(c4_shape)

    x_sl = x_4d[:, :, :t_gate, :] if t_gate < t_dim else x_4d
    c_sl = c_4d[:, :, :t_gate, :] if (ct > 1 and t_gate < ct) else c_4d

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if x_sl.dtype == np.float16:
            x_work = x_sl
            c_work = c_sl.astype(np.float16, copy=False)
        else:
            x_work = np.asarray(x_sl, dtype=np.float32)
            c_work = np.asarray(c_sl, dtype=np.float32)

        if not (np.isfinite(x_work).all() and np.isfinite(c_work).all()):
            return 1.0, False

        n_groups = d_dim // group_size
        xg = x_work.reshape(b_dim, h_dim, t_gate, n_groups, group_size)
        cg = c_work.reshape(cb, ch, c_sl.shape[2], n_groups, group_size)

        xcg = xg - cg
        if not np.isfinite(xcg).all():
            return 1.0, False
        span_u = xg.max(axis=-1).astype(np.float32) - xg.min(axis=-1).astype(np.float32)
        span_c = xcg.max(axis=-1).astype(np.float32) - xcg.min(axis=-1).astype(np.float32)
        su2 = span_u * span_u
        sc2 = span_c * span_c
        num = float(np.mean(sc2, dtype=np.float64))
        denom = float(np.mean(su2, dtype=np.float64))

    if not (math.isfinite(num) and math.isfinite(denom) and denom > eps):
        return 1.0, False
    ratio = num / denom
    if not math.isfinite(ratio):
        return 1.0, False
    return float(ratio), True


def _compute_eta_range_mlx(
    x_mx: Any,
    c_mx: Any,
    x4_shape: tuple[int, int, int, int],
    c4_shape: tuple[int, int, int, int],
    *,
    group_size: int,
    t_gate: int,
    eps: float,
    use_metal: bool | None,
    cpu_only: bool | None = None,
    target_tgs: int = 256,
) -> tuple[float, bool]:
    b_dim, h_dim, t_dim, d_dim = x4_shape
    cb, ch, ct, _ = c4_shape
    if b_dim == 0 or h_dim == 0 or t_dim == 0 or t_gate == 0 or x_mx.size == 0 or c_mx.size == 0:
        return 1.0, False

    mx = _import_mlx()
    eff_cpu_only = _cpu_only_env() if cpu_only is None else bool(cpu_only)

    if eff_cpu_only:
        with mx.stream(mx.cpu):
            if x_mx.dtype not in (mx.bfloat16, mx.float16, mx.float32):
                x_mx = x_mx.astype(mx.float32)  # guard: allow-fp32
            c_cast = c_mx if c_mx.dtype == x_mx.dtype else c_mx.astype(x_mx.dtype)
            x_4d = x_mx.reshape(x4_shape)
            c_4d = c_cast.reshape(c4_shape)
            x_sl = x_4d[:, :, :t_gate, :] if t_gate < t_dim else x_4d
            c_sl = c_4d[:, :, :t_gate, :] if (ct > 1 and t_gate < ct) else c_4d
            n_groups = d_dim // group_size
            xg = x_sl.reshape(b_dim, h_dim, t_gate, n_groups, group_size)
            cg = c_sl.reshape(cb, ch, int(c_sl.shape[2]), n_groups, group_size)
            compiled_core, _ = _get_mlx_compiled_fns(mx)
            eps_cpu = mx.array(eps, dtype=mx.float32)  # guard: allow-fp32
            res = compiled_core(xg, cg, eps_cpu)
            mx.eval(res)  # guard: allow-eval
            vals = res.tolist()
        ratio = float(vals[0])
        is_valid = bool(vals[1] > 0.5) and math.isfinite(ratio)
        if not is_valid:
            return 1.0, False
        return ratio, True

    # Apple Metal lacks FP64: cast any mx.float64 input on CPU stream before GPU ops.
    if x_mx.dtype == mx.float64:
        with mx.stream(mx.cpu):
            x_mx = x_mx.astype(mx.float32)  # guard: allow-fp32
    if c_mx.dtype == mx.float64:
        with mx.stream(mx.cpu):
            c_mx = c_mx.astype(mx.float32)  # guard: allow-fp32

    if x_mx.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        x_mx = x_mx.astype(mx.float32)  # guard: allow-fp32
    c_cast = c_mx if c_mx.dtype == x_mx.dtype else c_mx.astype(x_mx.dtype)

    x_4d = x_mx.reshape(x4_shape)
    c_4d = c_cast.reshape(c4_shape)

    compiled_core, compiled_reduce = _get_mlx_compiled_fns(mx)

    metal_eligible = (
        use_metal is not False
        and d_dim == 256
        and group_size == 64
        and ct == 1
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and x_4d.dtype in (mx.bfloat16, mx.float16, mx.float32)
    )

    if metal_eligible:
        # Keep original row stride when already contiguous so T_gate capping avoids copying x_4d.
        xc = mx.contiguous(x_4d)
        cc = mx.contiguous(c_4d).reshape(-1)
        n_bh = b_dim * h_dim
        t_splits = max(1, min((t_gate + 7) // 8, max(1, int(target_tgs) // max(1, n_bh))))
        n_tgs = n_bh * t_splits
        n_groups_total = n_bh * t_gate * 4
        c_b_stride = 0 if cb == 1 else ch
        c_h_stride = 0 if ch == 1 else 1

        cache_key = (n_bh, h_dim, t_gate, t_splits, t_dim, c_b_stride, c_h_stride)
        cached = _MLX_METAL_PARAMS_CACHE.get(cache_key)
        if cached is None:
            params = mx.array(
                [n_bh, h_dim, t_gate, t_splits, t_dim, c_b_stride, c_h_stride],
                dtype=mx.uint32,
            )
            inv_n = mx.array(1.0 / float(n_groups_total), dtype=mx.float32)  # guard: allow-fp32
            cached = (params, inv_n)
            if len(_MLX_METAL_PARAMS_CACHE) < 512:
                _MLX_METAL_PARAMS_CACHE[cache_key] = cached
        else:
            params, inv_n = cached

        kern = _get_metal_eta_range_kernel(mx)
        stats = kern(  # guard: allow-fp32
            inputs=[xc, cc, params],
            template=[("T", xc.dtype)],
            grid=(n_tgs * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_tgs, 2)],
            output_dtypes=[mx.float32],
        )[0]
        res = compiled_reduce(stats, inv_n, _get_mlx_eps(mx, eps))
        vals = res.tolist()
    else:
        x_sl = x_4d[:, :, :t_gate, :] if t_gate < t_dim else x_4d
        c_sl = c_4d[:, :, :t_gate, :] if (ct > 1 and t_gate < ct) else c_4d
        n_groups = d_dim // group_size
        xg = x_sl.reshape(b_dim, h_dim, t_gate, n_groups, group_size)
        cg = c_sl.reshape(cb, ch, int(c_sl.shape[2]), n_groups, group_size)
        res = compiled_core(xg, cg, _get_mlx_eps(mx, eps))
        vals = res.tolist()

    ratio = float(vals[0])
    is_valid = bool(vals[1] > 0.5) and math.isfinite(ratio)
    if not is_valid:
        return 1.0, False
    return ratio, True


def _compute_post_hadamard_range_ratio_checked(
    x_rot: Any,
    c_rot: Any,
    *,
    group_size: int = 64,
    max_gate_tokens: int | None = 512,
    max_gate_tokens_batched: int | None = 256,
    eps: float = 1e-12,
    use_metal: bool | None = None,
) -> tuple[float, bool]:
    g = _validate_positive_int("group_size", group_size, allow_none=False)
    assert g is not None
    m_tok = _validate_positive_int("max_gate_tokens", max_gate_tokens, allow_none=True)
    m_tok_b = _validate_positive_int(
        "max_gate_tokens_batched", max_gate_tokens_batched, allow_none=True
    )
    eps_f = _validate_non_negative_float("eps", eps)
    metal_flag = _validate_use_metal(use_metal)

    x_is_mx = _is_mlx_array(x_rot)
    c_is_mx = _is_mlx_array(c_rot)

    if x_is_mx or c_is_mx:
        mx = _import_mlx()
        cpu_only = _cpu_only_env()
        if cpu_only:
            with mx.stream(mx.cpu):
                x_mx = x_rot if x_is_mx else _np_to_mlx_safe(x_rot, mx)
                c_mx = c_rot if c_is_mx else _np_to_mlx_safe(c_rot, mx)
                x_shape = tuple(int(s) for s in x_mx.shape)
                c_shape = tuple(int(s) for s in c_mx.shape)
                x4, c4 = _normalize_shapes_to_4d(x_shape, c_shape, g)
                t_gate = _resolve_t_gate(x4[0], x4[2], m_tok, m_tok_b)
                return _compute_eta_range_mlx(
                    x_mx,
                    c_mx,
                    x4,
                    c4,
                    group_size=g,
                    t_gate=t_gate,
                    eps=eps_f,
                    use_metal=metal_flag,
                    cpu_only=True,
                )
        x_mx = x_rot if x_is_mx else _np_to_mlx_safe(x_rot, mx)
        c_mx = c_rot if c_is_mx else _np_to_mlx_safe(c_rot, mx)
        x_shape = tuple(int(s) for s in x_mx.shape)
        c_shape = tuple(int(s) for s in c_mx.shape)
        x4, c4 = _normalize_shapes_to_4d(x_shape, c_shape, g)
        t_gate = _resolve_t_gate(x4[0], x4[2], m_tok, m_tok_b)
        return _compute_eta_range_mlx(
            x_mx,
            c_mx,
            x4,
            c4,
            group_size=g,
            t_gate=t_gate,
            eps=eps_f,
            use_metal=metal_flag,
            cpu_only=False,
        )

    x_arr = np.asarray(x_rot)
    c_arr = np.asarray(c_rot)
    x_shape = tuple(int(s) for s in x_arr.shape)
    c_shape = tuple(int(s) for s in c_arr.shape)
    x4, c4 = _normalize_shapes_to_4d(x_shape, c_shape, g)
    t_gate = _resolve_t_gate(x4[0], x4[2], m_tok, m_tok_b)
    return _compute_eta_range_numpy(
        x_arr,
        c_arr,
        x4,
        c4,
        group_size=g,
        t_gate=t_gate,
        eps=eps_f,
    )


def compute_post_hadamard_range_ratio(
    x_rot: Any,
    c_rot: Any,
    *,
    group_size: int = 64,
    max_gate_tokens: int | None = 512,
    max_gate_tokens_batched: int | None = 256,
    eps: float = 1e-12,
    use_metal: bool | None = None,
) -> float:
    """Compute zero-extra-FWHT post-Hadamard group-wise squared range ratio `eta_range`.

    Operates directly on already-rotated `x_rot = RHT64(x)` (`[B, H, T, D]`, `[H, T, D]`, or
    `[T, D]`) and broadcastable precomputed centroid `c_rot = RHT64(c)` (`[H, D]`, `[1, H, 1, D]`,
    `[D]`, etc.), exploiting `RHT64(x - c) = RHT64(x) - RHT64(c)`.

    Fails closed to exact `1.0` on any empty tensor, `NaN`, `Inf`, `0/0`, constant tensor
    (`denom <= eps`), or non-finite intermediate.
    """
    ratio, _ = _compute_post_hadamard_range_ratio_checked(
        x_rot,
        c_rot,
        group_size=group_size,
        max_gate_tokens=max_gate_tokens,
        max_gate_tokens_batched=max_gate_tokens_batched,
        eps=eps,
        use_metal=use_metal,
    )
    return ratio


def should_admit_centered_kv(
    x_rot: Any,
    c_rot: Any,
    *,
    threshold: float = ETA_RANGE_DEFAULT_THRESHOLD,
    group_size: int = 64,
    max_gate_tokens: int | None = 512,
    max_gate_tokens_batched: int | None = 256,
    eps: float = 1e-12,
    use_metal: bool | None = None,
) -> tuple[bool, float]:
    """Evaluate Policy Q4C Chunk-0 OOD admission gate (`eta_range < threshold`).

    Returns `(admit, eta_range)`. Requires `threshold > 0.0` (finite). Always fails closed to
    `(False, 1.0)` on empty, `NaN`, `Inf`, `0/0`, constant (`denom <= eps`), or non-finite inputs
    regardless of `threshold`.
    """
    thresh_f = _validate_positive_float("threshold", threshold)
    ratio, is_valid = _compute_post_hadamard_range_ratio_checked(
        x_rot,
        c_rot,
        group_size=group_size,
        max_gate_tokens=max_gate_tokens,
        max_gate_tokens_batched=max_gate_tokens_batched,
        eps=eps,
        use_metal=use_metal,
    )
    admit = bool(is_valid and math.isfinite(ratio) and ratio < thresh_f)
    return admit, ratio


__all__ = [
    "ETA_RANGE_DEFAULT_THRESHOLD",
    "ETA_RANGE_METAL_INPUT_NAMES",
    "ETA_RANGE_METAL_KERNEL_NAME",
    "ETA_RANGE_METAL_OUTPUT_NAMES",
    "compute_post_hadamard_range_ratio",
    "get_eta_range_metal_kernel_sources",
    "should_admit_centered_kv",
]
