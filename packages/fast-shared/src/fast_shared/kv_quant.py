"""Shared quantized KV cache (`q8` / `q4_quarot`) and online `FWHT-64` `QuaRot` rotations for MLX LLMs.

Key empirical invariants on Apple Silicon (`MLX 0.32.4+`):
  1. Fused `mx.quantized_matmul` directly on packed `(k_w, k_s, k_b)` and `(v_w, v_s, v_b)`
     runs `4.72x` faster than Python-dequant `INT8` SDPA at `B=4, T=16,384` (`2.53 ms` vs `11.94 ms`)
     and `4.42x` faster for `4-bit g64` (`2.70 ms`), with `< 1e-3` strided-slice max diff.
  2. Raw `4-bit` KV (`88.9%` passkey) and `K-only QuaRot` (`55.6%` passkey) drop needles at `>=4K`,
     whereas online `(Q, K, V)` block-64 Walsh-Hadamard `QuaRot` (`kv_q4_quarot`, `3.56x-3.8x` smaller)
     recovers `100%` (`27/27`) multi-depth passkeys and `100%` exact greedy matches.
  3. On gated-attention layers (`Qwen3.5` `FullAttentionLayer` with `q_norm`/`k_norm` + `sigmoid(gate)`),
     Hadamard rotation does NOT commute with `RMSNorm` (`rel_frob 0.12-0.28`) or `sigmoid(gate)`:
     apply `FWHT-64` to `(Q, K, V)` *post-RoPE*, and invert `FWHT-64` on `attn_out` *immediately before*
     the elementwise `sigmoid(gate)` multiply.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import partial
import math
import os
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .hw_check import host_phys_memory_bytes, should_force_fused_d256_sdpa, supports_apple10_nax
from .runtime_lessons import (
    MASK_NEG_VAL_FP16,
    get_active_mlx_cache_limit_mb,
    resolve_safe_wired_limit_bytes,
    sample_host_memory,
)

if TYPE_CHECKING:
    from .sparse_kv import SparseKvPagePool, SparseKvSlotBuffer


_ORIG_SUPPORTS_APPLE10_NAX = supports_apple10_nax
_APPLE10_NAX_CACHE: tuple[Any, bool] | None = None


def _is_apple10_gpu_active() -> bool:
    """Return True when running on an Apple10+ GPU (native fused D=256 SDPA; skip Q-tiling)."""
    global _APPLE10_NAX_CACHE
    try:
        if mx.default_device().type != mx.DeviceType.gpu:
            return False
    except Exception:
        return False
    fn = supports_apple10_nax
    cached = _APPLE10_NAX_CACHE
    if cached is not None and cached[0] is fn:
        return cached[1]
    try:
        val = bool(fn())
    except Exception:
        val = False
    if fn is _ORIG_SUPPORTS_APPLE10_NAX:
        _APPLE10_NAX_CACHE = (fn, val)
    return val

DEFAULT_QUAROT_N_SINKS: int = 8
DEFAULT_QUAROT_N_SINKS_LEGACY: int = 4
DEFAULT_QUAROT_N_HOT: int = 32
DEFAULT_QUAROT_PAGE_SIZE: int = 32

DEFAULT_DEQUANT_EVAL_TOKEN_THRESHOLD: int = 8192
DEFAULT_DEQUANT_EVAL_BYTES_THRESHOLD: int = 32 * 1024 * 1024
DEFAULT_DEQUANT_BATCH_CHUNK_BYTES: int = 128 * 1024 * 1024
DEFAULT_DEFER_SEAL_HEADROOM_MULT: float = 2.5
DEFAULT_DEFER_SEAL_STRIPE_TOKENS: int = 16384
# Unfused Apple9 D=256 SDPA materializes FP32 (4 B/elem) score matrices; keep <= 34K unsplit
# at chunk=1024 (2133 MiB <= 2200 MiB) while capping >= 35K tiles to <= 1.0-1.25 GiB FP32.
DEFAULT_SDPA_QTILE_SCORE_BYTES: int = 2200 * 1024 * 1024
DEFAULT_SDPA_QTILE_TARGET_BYTES: int = 1024 * 1024 * 1024
_LOG2E: float = 1.4426950408889634
_LN2: float = math.log(2.0)


def kv_dequant_eval_disabled() -> bool:
    """Return True if `FAST_SILICON_DISABLE_KV_DEQUANT_EVAL` is set to a truthy value."""
    val = os.environ.get("FAST_SILICON_DISABLE_KV_DEQUANT_EVAL", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def kv_defer_seal_disabled() -> bool:
    """Return True if `FAST_SILICON_DISABLE_KV_DEFER_SEAL` is set to a truthy value."""
    val = os.environ.get("FAST_SILICON_DISABLE_KV_DEFER_SEAL", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def estimate_uma_headroom_bytes(
    *,
    host_bytes: int | None = None,
    used_bytes: int | None = None,
    available_bytes: int | None = None,
    respect_env: bool | None = None,
) -> int:
    """Estimate safe unified-memory headroom (bytes) without spawning subprocesses (`fs-3u0l`).

    Bounds headroom by both the ``<= 72–75%`` wired-memory ceiling (honoring
    ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES``) and live Darwin Mach VM healthy/available memory,
    returning ``0`` immediately under ``"warning"`` or ``"critical"`` OS memory pressure.
    """
    if host_bytes is not None and int(host_bytes) <= 0:
        return 0
    eff_respect_env = (host_bytes is None) if respect_env is None else bool(respect_env)
    if host_bytes is not None or used_bytes is not None or available_bytes is not None:
        eff_host = (
            max(0, int(host_bytes))
            if host_bytes is not None
            else int(host_phys_memory_bytes(default=0))
        )
        safe_wired = resolve_safe_wired_limit_bytes(
            host_bytes=eff_host if eff_host > 0 else None,
            rec_max_bytes=0 if host_bytes is not None else None,
            respect_env=eff_respect_env,
            mx_mod=mx,
        )
        eff_used = max(0, int(used_bytes)) if used_bytes is not None else 0
        wired_headroom = max(0, int(safe_wired or 0) - eff_used)
        if available_bytes is not None:
            return min(wired_headroom, max(0, int(available_bytes)))
        return wired_headroom

    snap = sample_host_memory()
    if snap.pressure_level in ("warning", "critical"):
        return 0
    eff_host = int(snap.host_mem_bytes) if int(snap.host_mem_bytes) > 0 else int(host_phys_memory_bytes(default=0))
    safe_wired = resolve_safe_wired_limit_bytes(
        host_bytes=eff_host if eff_host > 0 else None,
        respect_env=eff_respect_env,
        mx_mod=mx,
    )
    mlx_active = 0
    get_active = getattr(mx, "get_active_memory", None)
    if callable(get_active):
        try:
            mlx_active = max(0, int(get_active()))
        except Exception:
            mlx_active = 0
    eff_used = max(int(snap.phys_footprint_bytes), mlx_active)
    wired_headroom = max(0, int(safe_wired or 0) - eff_used)
    if int(snap.host_mem_bytes) > 0 and (
        snap.source in ("mach", "mach_host_statistics64")
        or (
            snap.source == "mach_partial"
            and (int(snap.healthy_bytes) > 0 or int(snap.available_bytes) > 0)
        )
    ):
        vm_headroom = max(0, min(int(snap.healthy_bytes), int(snap.available_bytes)))
        return min(wired_headroom, vm_headroom)
    return wired_headroom


def should_defer_seal_bf16_kv(
    bf16_kv_bytes: int,
    *,
    uma_headroom_bytes: int | None = None,
    headroom_mult: float = DEFAULT_DEFER_SEAL_HEADROOM_MULT,
) -> bool:
    """Return True iff `uma_headroom >= headroom_mult * bf16_kv_bytes` (`2.5x` default, `fs-3u0l`)."""
    if kv_defer_seal_disabled():
        return False
    req = int(bf16_kv_bytes)
    if req <= 0:
        return False
    headroom = (
        int(uma_headroom_bytes)
        if uma_headroom_bytes is not None
        else estimate_uma_headroom_bytes()
    )
    return headroom >= int(math.ceil(float(headroom_mult) * req))


def _apply_learned_sinks_log2(
    out: mx.array,
    lse_log2: mx.array,
    sinks: mx.array,
) -> mx.array:
    """Apply per-head learned attention sinks to `(out, lse_log2)` with 0 NaN on `-1e38` empty rows.

    Rescales attention output by `sigmoid(lse_log2 * ln(2) - sinks)` so weights sum to
    `Z / (Z + exp(sinks))` exactly matching `mx.fast.scaled_dot_product_attention(..., sinks=sinks)`.
    """
    lse_f32 = lse_log2.astype(mx.float32)  # guard: allow-fp32
    if lse_f32.ndim == out.ndim - 1:
        lse_f32 = mx.expand_dims(lse_f32, axis=-1)
    sinks_f32 = sinks.astype(mx.float32)  # guard: allow-fp32
    if sinks_f32.ndim == 1:
        sinks_f32 = sinks_f32.reshape(1, -1, 1, 1)
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    valid = (lse_f32 > mx.array(-1e37, dtype=mx.float32)) | mx.isnan(lse_f32)  # guard: allow-fp32
    lse_ln = lse_f32 * mx.array(_LN2, dtype=mx.float32)  # guard: allow-fp32
    delta = mx.where(valid, lse_ln - sinks_f32, zero_f)
    gate = mx.where(valid, mx.sigmoid(delta), zero_f)
    scaled = mx.where(valid, out.astype(mx.float32) * gate, zero_f)  # guard: allow-fp32
    return scaled.astype(out.dtype)


def _merge_lse_log2(lse1: mx.array, lse2: mx.array) -> mx.array:
    """Combine two base-2 LSE tensors safely across `-1e38` empty-row sentinels while propagating NaN."""
    l1 = lse1.astype(mx.float32)  # guard: allow-fp32
    l2 = lse2.astype(mx.float32)  # guard: allow-fp32
    if l1.ndim == 3:
        l1 = mx.expand_dims(l1, axis=-1)
    if l2.ndim == 3:
        l2 = mx.expand_dims(l2, axis=-1)
    thresh = mx.array(-1e37, dtype=mx.float32)  # guard: allow-fp32
    neg_big = mx.array(-1e38, dtype=mx.float32)  # guard: allow-fp32
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    safe_neg = mx.array(-100.0, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(math.nan, dtype=mx.float32)  # guard: allow-fp32
    any_nan = mx.isnan(l1) | mx.isnan(l2)
    v1 = l1 > thresh
    v2 = l2 > thresh
    both = v1 & v2
    m = mx.maximum(l1, l2)
    d1 = mx.where(both, mx.where(l1 == m, zero_f, l1 - m), safe_neg)
    d2 = mx.where(both, mx.where(l2 == m, zero_f, l2 - m), safe_neg)
    ln2 = mx.array(_LN2, dtype=mx.float32)  # guard: allow-fp32
    both_lse = m + mx.log(mx.exp(d1 * ln2) + mx.exp(d2 * ln2)) * mx.array(_LOG2E, dtype=mx.float32)  # guard: allow-fp32
    merged = mx.where(both, both_lse, mx.where(v1, l1, mx.where(v2, l2, neg_big)))
    return mx.where(any_nan, nan_f, merged)


def _sdpa_prefill_maybe_qtiled(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    mask: str | mx.array | None,
    force_fused_d256: bool,
    score_bytes_threshold: int = DEFAULT_SDPA_QTILE_SCORE_BYTES,
    target_bytes: int = DEFAULT_SDPA_QTILE_TARGET_BYTES,
    sinks: mx.array | None = None,
) -> mx.array:
    """Run prefill SDPA, sub-tiling `Q` on large unfused Apple9 `D>=256` calls to cap score-matrix RAM.

    On Apple9 (`MLX 0.32.4`), `D=256` causal SDPA falls back to materialized `O(S_q * L)` score
    matrices (`2.4 GB` at `S_q=2048, L=32K`; `4.8 GB` at `L=65K`). Sub-tiling `Q` into `256/512`
    causal tiles cuts peak SDPA RAM `5.2x-5.4x` while preserving exact `0.0` ULP causal parity.
    """
    sinks_dt = None if sinks is None else (sinks if sinks.dtype == q.dtype else sinks.astype(q.dtype))
    if force_fused_d256:
        _, h_q_ff, s_len_ff, d_ff = map(int, q.shape)
        h_kv_ff = max(1, int(k.shape[1]))
        dev_ff = mx.default_device()
        if should_force_fused_d256_sdpa(
            s_len_ff,
            max(1, h_q_ff // h_kv_ff),
            d_ff,
            device_gen=True,
            dtype=q.dtype,
            is_gpu=(getattr(dev_ff, "type", dev_ff) == mx.DeviceType.gpu),
        ):
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=mask, sinks=sinks_dt, force_fused=True
            )
    if _is_apple10_gpu_active():
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks_dt)
    b, h_q, s_len, d = map(int, q.shape)
    kv_len = int(k.shape[2])
    # Unfused causal SDPA materializes FP32 (4 B/elem) attention score matrices.
    row_score_bytes = max(1, b * h_q * kv_len * 4)
    score_bytes_est = row_score_bytes * s_len
    if (
        d >= 256
        and isinstance(mask, str)
        and mask == "causal"
        and s_len > 128
        and kv_len >= s_len
        and score_bytes_est > int(score_bytes_threshold)
        and not kv_dequant_eval_disabled()
    ):
        max_256_bytes = (int(target_bytes) * 5) // 4
        raw_qt = int(target_bytes) // row_score_bytes
        if raw_qt >= 1024:
            q_tile = 1024
        elif raw_qt >= 384:
            q_tile = 512
        elif raw_qt >= 192 or (row_score_bytes * 256) <= max_256_bytes:
            q_tile = 256
        else:
            q_tile = 128
        if q_tile < s_len:
            q_base = kv_len - s_len
            parts: list[mx.array] = []
            for q0 in range(0, s_len, q_tile):
                q1 = min(s_len, q0 + q_tile)
                out_t = mx.fast.scaled_dot_product_attention(
                    q[:, :, q0:q1, :],
                    k[:, :, : q_base + q1, :],
                    v[:, :, : q_base + q1, :],
                    scale=scale,
                    mask=(None if (q1 - q0) == 1 else "causal"),
                    sinks=sinks_dt,
                )
                mx.eval(out_t)  # guard: allow-eval
                parts.append(out_t)
            return mx.concatenate(parts, axis=2)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks_dt)

KVMode = Literal["bf16", "q8", "q4_quarot"]
VALID_KV_MODES: frozenset[str] = frozenset({"bf16", "q8", "q4_quarot"})


def normalize_kv_mode(kv_i8_or_mode: bool | str) -> KVMode:
    """Normalize legacy `bool` or string KV spec (`False/'bf16'`, `True/'q8'`, `'q4_quarot'`) to `KVMode`."""
    if isinstance(kv_i8_or_mode, bool):
        return "q8" if kv_i8_or_mode else "bf16"
    s = str(kv_i8_or_mode).strip().lower()
    if s in ("false", "0", "off", "none", "bf16", "fp16"):
        return "bf16"
    if s in ("true", "1", "on", "i8", "int8", "q8", "kv_i8", "kv_q8"):
        return "q8"
    if s in ("q4", "q4_quarot", "quarot", "kv_q4", "kv_q4_quarot"):
        return "q4_quarot"
    raise ValueError(
        f"Unsupported KV mode {kv_i8_or_mode!r}; expected False/'bf16', True/'q8', or 'q4_quarot'."
    )


def build_sylvester_hadamard(n: int = 64) -> np.ndarray:
    """Build normalized `n x n` Sylvester Walsh-Hadamard matrix (`H @ H.T = I_n`, `H = H.T`)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def build_rademacher_signs(dim: int, *, seed: int = 20261122) -> np.ndarray:
    """Deterministic Rademacher `{-1, +1}` vector for randomized `QuaRot` block-64 Hadamard."""
    if dim <= 0 or dim % 64 != 0:
        raise ValueError(f"Hadamard head_dim must be a positive multiple of 64, got {dim}")
    rng = np.random.default_rng(int(seed))
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(int(dim),))


_H64_NP: np.ndarray = build_sylvester_hadamard(64)

_METAL_FWHT64_FWD_SRC = """
    uint lane = thread_index_in_simdgroup;
    uint vec_idx = thread_position_in_grid.y;
    uint n_vecs = params[0];
    uint n_blocks = params[1];
    if (vec_idx >= n_vecs) return;
    uint blk = vec_idx % n_blocks;
    ulong base = (ulong)vec_idx * 64ul;
    float s0 = float(signs[blk * 64u + lane]);
    float s1 = float(signs[blk * 64u + lane + 32u]);
    float x0 = float(inp[base + lane]) * s0;
    float x1 = float(inp[base + lane + 32u]) * s1;
    float t0 = x0 + x1;
    float t1 = x0 - x1;
    x0 = t0;
    x1 = t1;
    for (ushort st = 16; st >= 1; st >>= 1) {
        float o0 = simd_shuffle_xor(x0, st);
        float o1 = simd_shuffle_xor(x1, st);
        bool up = (lane & st) != 0;
        x0 = up ? (o0 - x0) : (x0 + o0);
        x1 = up ? (o1 - x1) : (x1 + o1);
    }
    out[base + lane] = T(x0 * 0.125f);
    out[base + lane + 32u] = T(x1 * 0.125f);
"""

_METAL_FWHT64_INV_SRC = """
    uint lane = thread_index_in_simdgroup;
    uint vec_idx = thread_position_in_grid.y;
    uint n_vecs = params[0];
    uint n_blocks = params[1];
    if (vec_idx >= n_vecs) return;
    uint blk = vec_idx % n_blocks;
    ulong base = (ulong)vec_idx * 64ul;
    float x0 = float(inp[base + lane]);
    float x1 = float(inp[base + lane + 32u]);
    float t0 = x0 + x1;
    float t1 = x0 - x1;
    x0 = t0;
    x1 = t1;
    for (ushort st = 16; st >= 1; st >>= 1) {
        float o0 = simd_shuffle_xor(x0, st);
        float o1 = simd_shuffle_xor(x1, st);
        bool up = (lane & st) != 0;
        x0 = up ? (o0 - x0) : (x0 + o0);
        x1 = up ? (o1 - x1) : (x1 + o1);
    }
    float s0 = float(signs[blk * 64u + lane]);
    float s1 = float(signs[blk * 64u + lane + 32u]);
    out[base + lane] = T(x0 * 0.125f * s0);
    out[base + lane + 32u] = T(x1 * 0.125f * s1);
"""

_METAL_KERNELS: tuple[Any, Any] | None = None


def _get_metal_fwht64_kernels() -> tuple[Any, Any]:
    global _METAL_KERNELS
    if _METAL_KERNELS is None:
        fwd = mx.fast.metal_kernel(
            name="fast_shared_fwht64_simd_fwd",
            input_names=["inp", "signs", "params"],
            output_names=["out"],
            source=_METAL_FWHT64_FWD_SRC,
        )
        inv = mx.fast.metal_kernel(
            name="fast_shared_fwht64_simd_inv",
            input_names=["inp", "signs", "params"],
            output_names=["out"],
            source=_METAL_FWHT64_INV_SRC,
        )
        _METAL_KERNELS = (fwd, inv)
    return _METAL_KERNELS


@partial(mx.compile, shapeless=True)
def _compiled_fwht64_fwd_3d(xr: mx.array, h64: mx.array, signs_3d: mx.array) -> mx.array:
    return mx.matmul(xr * signs_3d, h64)


@partial(mx.compile, shapeless=True)
def _compiled_fwht64_inv_3d(yr: mx.array, h64: mx.array, signs_3d: mx.array) -> mx.array:
    return mx.matmul(yr, h64) * signs_3d


class HadamardTransformBank:
    """Reusable block-64 Walsh-Hadamard + Rademacher bank for any `head_dim % 64 == 0` (`64..512`)."""

    def __init__(
        self,
        head_dim: int = 256,
        *,
        use_random_signs: bool = True,
        seed: int = 20261122,
        use_metal: bool = True,
    ) -> None:
        if head_dim <= 0 or head_dim % 64 != 0:
            raise ValueError(f"head_dim must be a positive multiple of 64, got {head_dim}")
        self.head_dim: int = int(head_dim)
        self.n_blocks: int = self.head_dim // 64
        self.use_metal: bool = bool(use_metal)
        signs_np = (
            build_rademacher_signs(self.head_dim, seed=seed)
            if use_random_signs
            else np.ones((self.head_dim,), dtype=np.float32)
        )
        self.signs_np: np.ndarray = signs_np
        self._h64_by_dtype: dict[mx.Dtype, mx.array] = {
            mx.bfloat16: mx.array(_H64_NP, dtype=mx.bfloat16),
            mx.float16: mx.array(_H64_NP, dtype=mx.float16),
            mx.float32: mx.array(_H64_NP, dtype=mx.float32),
        }
        self._signs_flat_by_dtype: dict[mx.Dtype, mx.array] = {
            mx.bfloat16: mx.array(signs_np, dtype=mx.bfloat16),
            mx.float16: mx.array(signs_np, dtype=mx.float16),
            mx.float32: mx.array(signs_np, dtype=mx.float32),
        }
        s3d = signs_np.reshape(1, self.n_blocks, 64)
        self._signs_3d_by_dtype: dict[mx.Dtype, mx.array] = {
            mx.bfloat16: mx.array(s3d, dtype=mx.bfloat16),
            mx.float16: mx.array(s3d, dtype=mx.float16),
            mx.float32: mx.array(s3d, dtype=mx.float32),
        }

    def transform_compile(self, x: mx.array, *, inverse: bool = False) -> mx.array:
        """Portable `@mx.compile(shapeless=True)` block-64 Hadamard transform (CPU & GPU)."""
        if int(x.shape[-1]) != self.head_dim:
            raise ValueError(f"Expected last dim {self.head_dim}, got {x.shape[-1]}")
        orig_shape = x.shape
        dt = x.dtype if x.dtype in self._h64_by_dtype else mx.float32
        x_cast = x if x.dtype == dt else x.astype(dt)
        xr = x_cast.reshape(-1, self.n_blocks, 64)
        h64 = self._h64_by_dtype[dt]
        s3d = self._signs_3d_by_dtype[dt]
        out = _compiled_fwht64_inv_3d(xr, h64, s3d) if inverse else _compiled_fwht64_fwd_3d(xr, h64, s3d)
        res = out.reshape(orig_shape)
        return res if res.dtype == x.dtype else res.astype(x.dtype)

    def transform_metal(self, x: mx.array, *, inverse: bool = False) -> mx.array:
        """In-register `simd_shuffle_xor` Metal `FWHT-64` (`0` shared memory, `1D` params buffer)."""
        if int(x.shape[-1]) != self.head_dim:
            raise ValueError(f"Expected last dim {self.head_dim}, got {x.shape[-1]}")
        if x.size == 0:
            return x
        xc = mx.contiguous(x)
        dt = xc.dtype if xc.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.bfloat16
        if xc.dtype != dt:
            xc = xc.astype(dt)
        n_vecs = xc.size // 64
        tg_y = 8
        grid_y = ((n_vecs + tg_y - 1) // tg_y) * tg_y
        fwd_k, inv_k = _get_metal_fwht64_kernels()
        kern = inv_k if inverse else fwd_k
        params = mx.array([n_vecs, self.n_blocks], dtype=mx.uint32)
        signs_t = self._signs_flat_by_dtype[dt]
        out = kern(
            inputs=[xc, signs_t, params],
            template=[("T", dt)],
            grid=(32, grid_y, 1),
            threadgroup=(32, tg_y, 1),
            output_shapes=[xc.shape],
            output_dtypes=[dt],
        )[0]
        return out if out.dtype == x.dtype else out.astype(x.dtype)

    def transform(self, x: mx.array, *, inverse: bool = False) -> mx.array:
        """Dispatch `transform_metal` on `mx.gpu` (when enabled) and `transform_compile` on `mx.cpu`."""
        if (
            self.use_metal
            and mx.metal.is_available()
            and mx.default_device().type == mx.DeviceType.gpu
            and x.dtype in (mx.bfloat16, mx.float16)
        ):
            return self.transform_metal(x, inverse=inverse)
        return self.transform_compile(x, inverse=inverse)


_HADAMARD_CACHE: dict[tuple[int, int, bool], HadamardTransformBank] = {}


def get_hadamard_bank(
    head_dim: int,
    *,
    seed: int = 20261122,
    use_metal: bool = True,
) -> HadamardTransformBank:
    """Return process-wide cached `HadamardTransformBank` for `(head_dim, seed, use_metal)`."""
    key = (int(head_dim), int(seed), bool(use_metal))
    bank = _HADAMARD_CACHE.get(key)
    if bank is None:
        bank = HadamardTransformBank(head_dim, seed=seed, use_metal=use_metal)
        _HADAMARD_CACHE[key] = bank
    return bank


def _to_1d_int32(arr: mx.array | Sequence[int] | None, b: int, default_val: int) -> mx.array:
    if arr is None:
        return mx.full((b,), int(default_val), dtype=mx.int32)
    if isinstance(arr, mx.array):
        if arr.ndim != 1 or int(arr.shape[0]) != b:
            raise ValueError(f"Expected 1D array of length {b}, got shape {arr.shape}")
        return arr.astype(mx.int32)
    if len(arr) != b:
        raise ValueError(f"Expected sequence of length {b}, got {len(arr)}")
    return mx.array([max(0, int(v)) for v in arr], dtype=mx.int32)


def _build_ragged_valid_mask(
    b: int,
    l_q: int,
    n_sinks: int,
    l_sealed: int,
    n_hot: int,
    *,
    is_causal: bool,
    row_starts: mx.array | Sequence[int] | None = None,
    row_ends: mx.array | Sequence[int] | None = None,
    row_hot_lens: mx.array | Sequence[int] | None = None,
    row_q_lens: mx.array | Sequence[int] | None = None,
) -> mx.array:
    """Return boolean valid-token mask `[B, l_q, n_sinks + l_sealed + n_hot]` matching `_kv_decode_metal`."""
    l_tot_max = n_sinks + l_sealed + n_hot
    r_ends = mx.minimum(_to_1d_int32(row_ends, b, l_tot_max), l_tot_max)
    r_starts = mx.minimum(_to_1d_int32(row_starts, b, 0), r_ends)
    sq_idx = mx.arange(l_q, dtype=mx.int32)[None, :]
    if is_causal:
        if row_q_lens is not None:
            v_q = mx.minimum(_to_1d_int32(row_q_lens, b, l_q), l_q)
            prev_ends = mx.maximum(r_ends - v_q, 0)
            valid_end_raw = mx.minimum(r_ends[:, None], prev_ends[:, None] + sq_idx + 1)
        else:
            valid_end_raw = mx.where(
                r_ends[:, None] > l_q,
                r_ends[:, None] - l_q + sq_idx + 1,
                mx.minimum(r_ends[:, None], sq_idx + 1),
            )
    else:
        valid_end_raw = mx.broadcast_to(r_ends[:, None], (b, l_q))
    valid_end = mx.maximum(r_starts[:, None], valid_end_raw)

    use_row_hot = row_hot_lens is not None and (n_sinks > 0 or n_hot > 0)
    if use_row_hot:
        r_hot = _to_1d_int32(row_hot_lens, b, n_hot)
        s_b = mx.minimum(r_ends, n_sinks)
        rem = r_ends - s_b
        h_b = mx.minimum(mx.minimum(r_hot, n_hot), rem)
        q_len_b = mx.minimum(rem - h_b, l_sealed)
        hot_off = s_b + q_len_b

        sink_start = mx.minimum(s_b, r_starts)[:, None, None]
        sink_end = mx.minimum(s_b[:, None], valid_end)[:, :, None]
        q_start = mx.where(r_starts > s_b, mx.minimum(q_len_b, r_starts - s_b), 0)[:, None, None]
        q_end = mx.where(valid_end > s_b[:, None], mx.minimum(q_len_b[:, None], valid_end - s_b[:, None]), 0)[
            :, :, None
        ]
        hot_start = mx.where(r_starts > hot_off, mx.minimum(h_b, r_starts - hot_off), 0)[:, None, None]
        hot_end = mx.where(valid_end > hot_off[:, None], mx.minimum(h_b[:, None], valid_end - hot_off[:, None]), 0)[
            :, :, None
        ]
    else:
        sink_start = mx.minimum(r_starts, n_sinks)[:, None, None]
        sink_end = mx.minimum(valid_end, n_sinks)[:, :, None]
        q_start = mx.where(r_starts > n_sinks, mx.minimum(r_starts - n_sinks, l_sealed), 0)[:, None, None]
        q_end = mx.where(valid_end > n_sinks, mx.minimum(valid_end - n_sinks, l_sealed), 0)[:, :, None]
        hot_off_i = n_sinks + l_sealed
        hot_start = mx.where(r_starts > hot_off_i, mx.minimum(r_starts - hot_off_i, n_hot), 0)[:, None, None]
        hot_end = mx.where(valid_end > hot_off_i, mx.minimum(valid_end - hot_off_i, n_hot), 0)[:, :, None]

    parts: list[mx.array] = []
    if n_sinks > 0:
        j_s = mx.arange(n_sinks, dtype=mx.int32)[None, None, :]
        parts.append((j_s >= sink_start) & (j_s < sink_end))
    if l_sealed > 0:
        j_q = mx.arange(l_sealed, dtype=mx.int32)[None, None, :]
        parts.append((j_q >= q_start) & (j_q < q_end))
    if n_hot > 0:
        j_h = mx.arange(n_hot, dtype=mx.int32)[None, None, :]
        parts.append((j_h >= hot_start) & (j_h < hot_end))
    if len(parts) == 1:
        return parts[0]
    return mx.concatenate(parts, axis=-1)


def _scores_softmax_and_lse(
    scores: mx.array,
    *,
    valid_bool: mx.array | None,
    out_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Compute exact FP32 softmax probabilities + base-2 `lse` (safe on empty rows, propagates unmasked NaN)."""
    scores_f32 = scores.astype(mx.float32)  # guard: allow-fp32
    zero_f = mx.array([0.0], dtype=mx.float32)  # guard: allow-fp32
    neg_big = mx.array([-1e38], dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array([-math.inf], dtype=mx.float32)  # guard: allow-fp32
    eps_f = mx.array([1e-38], dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array([math.nan], dtype=mx.float32)  # guard: allow-fp32
    if valid_bool is not None:
        row_has_nan = mx.any(mx.isnan(scores_f32) & valid_bool, axis=-1, keepdims=True)
        scores_masked = mx.where(valid_bool, scores_f32, neg_inf)
        any_valid = mx.any(valid_bool, axis=-1, keepdims=True)
    else:
        row_has_nan = mx.any(mx.isnan(scores_f32), axis=-1, keepdims=True)
        scores_masked = scores_f32
        any_valid = None
    m_f32 = mx.max(scores_masked, axis=-1, keepdims=True)
    m_finite_or_pos = m_f32 > neg_inf
    shifted = mx.where(
        m_finite_or_pos,
        mx.where(scores_masked == m_f32, zero_f, scores_masked - m_f32),
        neg_inf,
    )
    exp_s = mx.where(valid_bool, mx.exp(shifted), zero_f) if valid_bool is not None else mx.exp(shifted)
    l_f32 = mx.sum(exp_s, axis=-1, keepdims=True)
    has_mass = (l_f32 > zero_f) if any_valid is None else (any_valid & (l_f32 > zero_f))
    probs_f32 = mx.where(has_mass, exp_s / mx.maximum(l_f32, eps_f), zero_f)
    lse_log2 = mx.where(has_mass, (m_f32 + mx.log(mx.maximum(l_f32, eps_f))) * _LOG2E, neg_big)
    probs_f32 = mx.where(row_has_nan, nan_f, probs_f32)
    lse_log2 = mx.where(row_has_nan, nan_f, lse_log2)
    return probs_f32.astype(out_dtype), lse_log2


def _normalize_gqa_mask(
    mask: mx.array,
    *,
    b: int,
    n_kv: int,
    n_rep: int,
) -> mx.array:
    """Normalize 2D/3D/4D/5D attention masks cleanly into GQA layout `(B, n_kv, 1|n_rep, l_q, l_k)`."""
    m = mask
    n_q = n_kv * n_rep
    if m.ndim == 2:
        return m[None, None, None, :, :] if n_rep > 1 else m[None, None, :, :]
    if m.ndim == 3:
        d0 = int(m.shape[0])
        if d0 == 1 or d0 == b:
            return m[:, None, None, :, :] if n_rep > 1 else m[:, None, :, :]
        if n_rep > 1 and d0 == n_q:
            return m.reshape(1, n_kv, n_rep, int(m.shape[1]), int(m.shape[2]))
        if d0 == n_kv:
            return m[None, :, None, :, :] if n_rep > 1 else m[None, :, :, :]
        if n_rep > 1 and d0 == n_rep:
            return m[None, None, :, :, :]
        return m[:, None, None, :, :] if n_rep > 1 else m[:, None, :, :]
    if m.ndim == 4 and n_rep > 1:
        if int(m.shape[1]) == n_q:
            return m.reshape(int(m.shape[0]), n_kv, n_rep, int(m.shape[2]), int(m.shape[3]))
        return mx.expand_dims(m, axis=2)
    return m


def _apply_sdpa_mask(
    scores: mx.array,
    mask: mx.array,
    valid_bool: mx.array | None,
    *,
    b: int,
    n_kv: int,
    n_rep: int,
) -> tuple[mx.array, mx.array]:
    """Apply normalized boolean or additive float mask without masked K/V NaN or zero-collapse."""
    m = _normalize_gqa_mask(mask, b=b, n_kv=n_kv, n_rep=n_rep)
    if m.dtype == mx.bool_:
        valid_out = m if valid_bool is None else (valid_bool & m)
        return scores, valid_out
    m_cast = m.astype(scores.dtype)
    neg_inf_s = mx.array(-math.inf, dtype=scores.dtype)
    m_valid = m_cast != neg_inf_s
    valid_out = m_valid if valid_bool is None else (valid_bool & m_valid)
    safe_mask = mx.where(m_valid, m_cast, mx.array(0.0, dtype=scores.dtype))
    scores_out = mx.where(valid_out, scores + safe_mask, neg_inf_s)
    return scores_out, valid_out


def _mask_v_slice_for_sdpa(
    v_slice: mx.array,
    v_valid: mx.array | None,
    *,
    n_kv: int,
    n_rep: int,
) -> mx.array:
    """Zero value columns masked for all queries on a row to prevent `0.0 * NaN` leaks."""
    if v_valid is None or int(v_slice.shape[-2]) == 0:
        return v_slice
    vv = v_valid
    if n_rep > 1 and vv.ndim == 4 and v_slice.ndim == 5:
        if int(vv.shape[1]) == n_kv * n_rep:
            vv = vv.reshape(int(vv.shape[0]), n_kv, n_rep, int(vv.shape[2]), int(vv.shape[3]))
        else:
            vv = mx.expand_dims(vv, axis=2)
    while vv.ndim < v_slice.ndim:
        vv = mx.expand_dims(vv, axis=0)
    if vv.ndim != v_slice.ndim:
        return v_slice
    # Reduce query (and broadcast batch/head/rep) axes so columns masked for all queries
    # on a row cannot poison active rows via `0.0 * NaN`.
    reduce_axes: list[int] = [vv.ndim - 2]
    if n_rep > 1:
        reduce_axes.append(2)
    if int(v_slice.shape[0]) == 1 and int(vv.shape[0]) > 1:
        reduce_axes.append(0)
    if int(v_slice.shape[1]) == 1 and int(vv.shape[1]) > 1:
        reduce_axes.append(1)
    col_any = mx.any(vv, axis=tuple(sorted(set(reduce_axes))), keepdims=True).swapaxes(-1, -2)
    return mx.where(col_any, v_slice, mx.array(0.0, dtype=v_slice.dtype))


def _bf16_sdpa_with_lse(
    queries: mx.array,
    k_bf16: mx.array | None,
    v_bf16: mx.array | None,
    *,
    scale: float,
    mask: str | mx.array | None = None,
    seq_lens: mx.array | Sequence[int] | None = None,
    row_starts: mx.array | Sequence[int] | None = None,
    row_ends: mx.array | Sequence[int] | None = None,
    row_q_lens: mx.array | Sequence[int] | None = None,
) -> tuple[mx.array, mx.array]:
    """Exact BF16/FP16 GQA attention returning `(out, lse_log2)` with zero-copy `B_kv==1` & ragged support."""
    b, n_q, l_q, d = map(int, queries.shape)
    if k_bf16 is None or v_bf16 is None or int(k_bf16.shape[2]) == 0:
        return (
            mx.zeros_like(queries),
            mx.full((b, n_q, l_q, 1), -1e38, dtype=mx.float32),  # guard: allow-fp32
        )
    n_kv = int(k_bf16.shape[1])
    k_len = int(k_bf16.shape[2])
    n_rep = n_q // n_kv
    q_scaled = queries * mx.array(scale, dtype=queries.dtype)
    if n_rep > 1:
        q_scaled = q_scaled.reshape(b, n_kv, n_rep, l_q, d)
        ke = mx.expand_dims(k_bf16, axis=2)
        ve = mx.expand_dims(v_bf16, axis=2)
    else:
        ke, ve = k_bf16, v_bf16

    scores = mx.matmul(q_scaled, ke.swapaxes(-1, -2))
    eff_row_ends = seq_lens if seq_lens is not None else row_ends
    has_ragged = row_starts is not None or eff_row_ends is not None or row_q_lens is not None
    is_causal = isinstance(mask, str) and mask == "causal" and l_q > 1

    valid_bool: mx.array | None = None
    if has_ragged:
        vb = _build_ragged_valid_mask(
            b,
            l_q,
            0,
            k_len,
            0,
            is_causal=is_causal,
            row_starts=row_starts,
            row_ends=eff_row_ends,
            row_q_lens=row_q_lens,
        )
        valid_bool = vb[:, None, None, :, :] if n_rep > 1 else vb[:, None, :, :]
    elif is_causal:
        q_idx = mx.arange(k_len - l_q, k_len, dtype=mx.int32)[:, None]
        k_idx = mx.arange(k_len, dtype=mx.int32)[None, :]
        cb = k_idx <= q_idx
        valid_bool = cb[None, None, None, :, :] if n_rep > 1 else cb[None, None, :, :]

    if mask is not None and not isinstance(mask, str):
        scores, valid_bool = _apply_sdpa_mask(
            scores, mask, valid_bool, b=b, n_kv=n_kv, n_rep=n_rep
        )

    neg_inf_s = mx.array(-math.inf, dtype=scores.dtype)
    eff_valid: mx.array | None = (
        valid_bool & (scores != neg_inf_s) if valid_bool is not None else (scores != neg_inf_s)
    )
    probs, lse_log2 = _scores_softmax_and_lse(scores, valid_bool=eff_valid, out_dtype=queries.dtype)
    safe_ve = _mask_v_slice_for_sdpa(ve, eff_valid, n_kv=n_kv, n_rep=n_rep)
    out = mx.matmul(probs, safe_ve)
    out = mx.where(
        (lse_log2 > mx.array(-1e37, dtype=mx.float32)) | mx.isnan(lse_log2),  # guard: allow-fp32
        out,
        mx.array(0.0, dtype=out.dtype),
    )
    if n_rep > 1:
        out = out.reshape(b, n_q, l_q, d)
        lse_log2 = lse_log2.reshape(b, n_q, l_q, 1)
    return out, lse_log2


def fused_quantized_sdpa(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    *,
    scale: float,
    mask: str | mx.array | None = None,
    k_bits: int = 8,
    k_group_size: int = 64,
    v_bits: int = 8,
    v_group_size: int = 64,
    k_sink_bf16: mx.array | None = None,
    v_sink_bf16: mx.array | None = None,
    k_hot_bf16: mx.array | None = None,
    v_hot_bf16: mx.array | None = None,
    seq_lens: mx.array | Sequence[int] | None = None,
    row_starts: mx.array | Sequence[int] | None = None,
    row_ends: mx.array | Sequence[int] | None = None,
    row_hot_lens: mx.array | Sequence[int] | None = None,
    row_q_lens: mx.array | Sequence[int] | None = None,
    return_lse: bool = False,
    sinks: mx.array | None = None,
) -> mx.array | tuple[mx.array, mx.array]:
    """Zero-dequantized-KV SDPA using Split-K Metal FlashDecoding (`fs-1dob`, `fs-k7w2`) or `mx.quantized_matmul`."""
    if seq_lens is not None and row_ends is not None:
        raise ValueError("Pass either seq_lens or row_ends, not both")
    if sinks is not None and return_lse:
        raise ValueError("return_lse=True cannot be combined with sinks (apply sinks after LSE merge)")
    need_lse = bool(return_lse or sinks is not None)

    from ._kv_decode_metal import (  # noqa: PLC0415
        can_use_flash_decode_quant_gqa_metal,
        flash_decode_quant_gqa_metal,
    )

    metal_q_causal_ok = not (
        row_q_lens is not None and isinstance(mask, str) and mask == "causal" and int(queries.shape[2]) > 1
    )
    if metal_q_causal_ok and can_use_flash_decode_quant_gqa_metal(
        queries,
        q_keys,
        q_values,
        mask=mask,
        k_bits=k_bits,
        k_group_size=k_group_size,
        v_bits=v_bits,
        v_group_size=v_group_size,
        k_sink_bf16=k_sink_bf16,
        k_hot_bf16=k_hot_bf16,
        seq_lens=seq_lens,
        row_starts=row_starts,
        row_ends=row_ends,
        row_hot_lens=row_hot_lens,
        return_lse=need_lse,
    ):
        m_res = flash_decode_quant_gqa_metal(
            queries,
            q_keys,
            q_values,
            scale=scale,
            mask=mask if isinstance(mask, str) else None,
            k_bits=k_bits,
            v_bits=v_bits,
            group_size=k_group_size,
            k_sink_bf16=k_sink_bf16,
            v_sink_bf16=v_sink_bf16,
            k_hot_bf16=k_hot_bf16,
            v_hot_bf16=v_hot_bf16,
            seq_lens=seq_lens,
            row_starts=row_starts,
            row_ends=row_ends,
            row_hot_lens=row_hot_lens,
            return_lse=need_lse,
        )
        if sinks is not None:
            assert isinstance(m_res, tuple)
            return _apply_learned_sinks_log2(m_res[0], m_res[1], sinks)
        return m_res

    b, n_q, l_q, d = map(int, queries.shape)
    n_kv = int(q_keys[0].shape[1])
    n_rep = n_q // n_kv
    n_sinks = int(k_sink_bf16.shape[2]) if k_sink_bf16 is not None else 0
    n_hot = int(k_hot_bf16.shape[2]) if k_hot_bf16 is not None else 0
    l_sealed = int(q_keys[0].shape[2])

    q_scaled = queries * mx.array(scale, dtype=queries.dtype)
    if n_rep > 1:
        q_scaled = q_scaled.reshape(b, n_kv, n_rep, l_q, d)
        kq = (
            mx.expand_dims(q_keys[0], axis=2),
            mx.expand_dims(q_keys[1], axis=2),
            mx.expand_dims(q_keys[2], axis=2),
        )
        vq = (
            mx.expand_dims(q_values[0], axis=2),
            mx.expand_dims(q_values[1], axis=2),
            mx.expand_dims(q_values[2], axis=2),
        )
        ksink_e = mx.expand_dims(k_sink_bf16, axis=2) if (k_sink_bf16 is not None and n_sinks > 0) else None
        vsink_e = mx.expand_dims(v_sink_bf16, axis=2) if (v_sink_bf16 is not None and n_sinks > 0) else None
        khot_e = mx.expand_dims(k_hot_bf16, axis=2) if (k_hot_bf16 is not None and n_hot > 0) else None
        vhot_e = mx.expand_dims(v_hot_bf16, axis=2) if (v_hot_bf16 is not None and n_hot > 0) else None
    else:
        kq = q_keys
        vq = q_values
        ksink_e = k_sink_bf16 if (k_sink_bf16 is not None and n_sinks > 0) else None
        vsink_e = v_sink_bf16 if (v_sink_bf16 is not None and n_sinks > 0) else None
        khot_e = k_hot_bf16 if (k_hot_bf16 is not None and n_hot > 0) else None
        vhot_e = v_hot_bf16 if (v_hot_bf16 is not None and n_hot > 0) else None

    scores_q = mx.quantized_matmul(
        q_scaled,
        kq[0],
        kq[1],
        kq[2],
        transpose=True,
        group_size=k_group_size,
        bits=k_bits,
    )

    if n_sinks > 0 or n_hot > 0:
        score_parts: list[mx.array] = []
        if ksink_e is not None:
            score_parts.append(mx.matmul(q_scaled, ksink_e.swapaxes(-1, -2)))
        score_parts.append(scores_q)
        if khot_e is not None:
            score_parts.append(mx.matmul(q_scaled, khot_e.swapaxes(-1, -2)))
        scores = mx.concatenate(score_parts, axis=-1) if len(score_parts) > 1 else scores_q
    else:
        scores = scores_q

    eff_row_ends = seq_lens if seq_lens is not None else row_ends
    has_ragged = (
        row_starts is not None
        or eff_row_ends is not None
        or row_hot_lens is not None
        or row_q_lens is not None
    )
    is_causal = isinstance(mask, str) and mask == "causal" and l_q > 1

    valid_bool: mx.array | None = None
    if has_ragged:
        vb = _build_ragged_valid_mask(
            b,
            l_q,
            n_sinks,
            l_sealed,
            n_hot,
            is_causal=is_causal,
            row_starts=row_starts,
            row_ends=eff_row_ends,
            row_hot_lens=row_hot_lens,
            row_q_lens=row_q_lens,
        )
        valid_bool = vb[:, None, None, :, :] if n_rep > 1 else vb[:, None, :, :]
    elif is_causal:
        k_len = int(scores.shape[-1])
        q_idx = mx.arange(k_len - l_q, k_len, dtype=mx.int32)[:, None]
        k_idx = mx.arange(k_len, dtype=mx.int32)[None, :]
        cb = k_idx <= q_idx
        valid_bool = cb[None, None, None, :, :] if n_rep > 1 else cb[None, None, :, :]

    if mask is not None and not isinstance(mask, str):
        scores, valid_bool = _apply_sdpa_mask(
            scores, mask, valid_bool, b=b, n_kv=n_kv, n_rep=n_rep
        )

    if need_lse or has_ragged:
        eff_valid = (
            valid_bool & (scores != mx.array(-math.inf, dtype=scores.dtype))
            if valid_bool is not None
            else None
        )
        probs, lse_log2 = _scores_softmax_and_lse(scores, valid_bool=eff_valid, out_dtype=queries.dtype)
    else:
        if valid_bool is not None:
            neg_inf = mx.array(-math.inf, dtype=scores.dtype)
            eff_valid = valid_bool & (scores != neg_inf)
            any_valid = mx.any(eff_valid, axis=-1, keepdims=True)
            zero_s = mx.array(0.0, dtype=scores.dtype)
            scores = mx.where(eff_valid, scores, mx.where(any_valid, neg_inf, zero_s))
            probs = mx.softmax(scores, axis=-1, precise=True)
            probs = mx.where(any_valid, probs, mx.array(0.0, dtype=probs.dtype))
        else:
            eff_valid = None
            probs = mx.softmax(scores, axis=-1, precise=True)
        lse_log2 = None

    zero_p = mx.array(0.0, dtype=probs.dtype)
    zero_o = mx.array(0.0, dtype=queries.dtype)

    def _mask_bf16_v_slice(v_slice: mx.array, v_valid: mx.array | None) -> mx.array:
        return _mask_v_slice_for_sdpa(v_slice, v_valid, n_kv=n_kv, n_rep=n_rep)

    if n_sinks > 0 or n_hot > 0:
        probs_q = probs[..., n_sinks : n_sinks + l_sealed]
        has_q = mx.any((probs_q > zero_p) | mx.isnan(probs_q), axis=-1, keepdims=True)
        q_valid = None if eff_valid is None else eff_valid[..., n_sinks : n_sinks + l_sealed]
        safe_vq1 = _mask_bf16_v_slice(vq[1], q_valid)
        safe_vq2 = _mask_bf16_v_slice(vq[2], q_valid)
        out = mx.quantized_matmul(
            probs_q,
            vq[0],
            safe_vq1,
            safe_vq2,
            transpose=False,
            group_size=v_group_size,
            bits=v_bits,
        )
        out = mx.where(has_q, out, zero_o)
        if vsink_e is not None:
            probs_sink = probs[..., :n_sinks]
            has_sink = mx.any((probs_sink > zero_p) | mx.isnan(probs_sink), axis=-1, keepdims=True)
            safe_vsink = _mask_bf16_v_slice(
                vsink_e, None if eff_valid is None else eff_valid[..., :n_sinks]
            )
            out = out + mx.where(has_sink, mx.matmul(probs_sink, safe_vsink), zero_o)
        if vhot_e is not None:
            probs_hot = probs[..., n_sinks + l_sealed :]
            has_hot = mx.any((probs_hot > zero_p) | mx.isnan(probs_hot), axis=-1, keepdims=True)
            safe_vhot = _mask_bf16_v_slice(
                vhot_e, None if eff_valid is None else eff_valid[..., n_sinks + l_sealed :]
            )
            out = out + mx.where(has_hot, mx.matmul(probs_hot, safe_vhot), zero_o)
    else:
        safe_vq1 = _mask_bf16_v_slice(vq[1], eff_valid)
        safe_vq2 = _mask_bf16_v_slice(vq[2], eff_valid)
        out = mx.quantized_matmul(
            probs,
            vq[0],
            safe_vq1,
            safe_vq2,
            transpose=False,
            group_size=v_group_size,
            bits=v_bits,
        )
    if lse_log2 is not None:
        out = mx.where(
            (lse_log2 > mx.array(-1e37, dtype=mx.float32)) | mx.isnan(lse_log2),  # guard: allow-fp32
            out,
            mx.array(0.0, dtype=out.dtype),
        )
    elif eff_valid is not None:
        out = mx.where(
            mx.any(eff_valid, axis=-1, keepdims=True),
            out,
            mx.array(0.0, dtype=out.dtype),
        )
    if n_rep > 1:
        out = out.reshape(b, n_q, l_q, d)
        if lse_log2 is not None:
            lse_log2 = lse_log2.reshape(b, n_q, l_q, 1)
    if sinks is not None:
        assert lse_log2 is not None
        return _apply_learned_sinks_log2(out, lse_log2, sinks)
    if return_lse:
        assert lse_log2 is not None
        return out, lse_log2
    return out


def fused_quantized_sdpa_shared_prefix(
    queries: mx.array,
    shared_q_keys: tuple[mx.array, mx.array, mx.array] | None,
    shared_q_values: tuple[mx.array, mx.array, mx.array] | None,
    suffix_q_keys: tuple[mx.array, mx.array, mx.array] | None,
    suffix_q_values: tuple[mx.array, mx.array, mx.array] | None,
    *,
    scale: float,
    mask: str | mx.array | None = None,
    k_bits: int = 8,
    k_group_size: int = 64,
    v_bits: int = 8,
    v_group_size: int = 64,
    shared_k_sink_bf16: mx.array | None = None,
    shared_v_sink_bf16: mx.array | None = None,
    shared_k_hot_bf16: mx.array | None = None,
    shared_v_hot_bf16: mx.array | None = None,
    suffix_k_sink_bf16: mx.array | None = None,
    suffix_v_sink_bf16: mx.array | None = None,
    suffix_k_hot_bf16: mx.array | None = None,
    suffix_v_hot_bf16: mx.array | None = None,
    shared_seq_len: int | None = None,
    shared_row_starts: mx.array | Sequence[int] | None = None,
    shared_row_ends: mx.array | Sequence[int] | None = None,
    suffix_seq_lens: mx.array | Sequence[int] | None = None,
    suffix_row_starts: mx.array | Sequence[int] | None = None,
    suffix_row_ends: mx.array | Sequence[int] | None = None,
    suffix_row_hot_lens: mx.array | Sequence[int] | None = None,
    suffix_row_q_lens: mx.array | Sequence[int] | None = None,
    sinks: mx.array | None = None,
) -> mx.array:
    """Zero-copy 2-pass Hydragen decode attention over `[1, H_kv, L_shared, ...]` prefix + `[B, H_kv, L_suf, ...]` suffix.

    Reads the shared prefix once without `mx.repeat` (`B*x` shared-prefix KV RAM savings) and combines
    prefix + per-slot suffix via exact FP32 online-softmax base-2 LSE merge (`fs-k7w2`). When
    `sinks` is provided, both passes run with `sinks=None, return_lse=True` and `_apply_learned_sinks_log2`
    is applied strictly ONCE to the merged `(out, lse_merged_log2)` (zero double-counting).
    """
    from ._kv_decode_metal import merge_attention_lse_log2  # noqa: PLC0415

    if shared_seq_len is not None and shared_row_ends is not None:
        raise ValueError("Pass either shared_seq_len or shared_row_ends, not both")

    b = int(queries.shape[0])
    pre_q_len = int(shared_q_keys[0].shape[2]) if (shared_q_keys is not None and shared_q_values is not None) else 0
    pre_sink_len = int(shared_k_sink_bf16.shape[2]) if shared_k_sink_bf16 is not None else 0
    pre_hot_len = int(shared_k_hot_bf16.shape[2]) if shared_k_hot_bf16 is not None else 0
    has_shared_q = pre_q_len > 0
    has_shared_sink = pre_sink_len > 0
    has_shared_hot = pre_hot_len > 0
    has_shared = has_shared_q or has_shared_sink or has_shared_hot
    pre_len = pre_sink_len + pre_q_len + pre_hot_len

    suf_q_len = int(suffix_q_keys[0].shape[2]) if (suffix_q_keys is not None and suffix_q_values is not None) else 0
    suf_sink_len = int(suffix_k_sink_bf16.shape[2]) if suffix_k_sink_bf16 is not None else 0
    suf_hot_len = int(suffix_k_hot_bf16.shape[2]) if suffix_k_hot_bf16 is not None else 0
    has_suffix_q = suf_q_len > 0
    has_suffix_sink = suf_sink_len > 0
    has_suffix_hot = suf_hot_len > 0
    has_suffix = has_suffix_q or has_suffix_sink or has_suffix_hot
    suf_len = suf_sink_len + suf_q_len + suf_hot_len

    if not has_shared and not has_suffix:
        return mx.zeros_like(queries)

    l_q = int(queries.shape[2])
    mask_pre: str | mx.array | None
    mask_suf: str | mx.array | None
    if isinstance(mask, mx.array):
        m_last = int(mask.shape[-1])
        if m_last == 1:
            mask_pre = mask if has_shared else None
            mask_suf = mask if has_suffix else None
        else:
            if m_last != pre_len + suf_len:
                raise ValueError(
                    f"Explicit shared-prefix mask key width {m_last} != pre_len({pre_len}) + suf_len({suf_len})"
                )
            mask_pre = mask[..., :pre_len] if has_shared else None
            mask_suf = mask[..., pre_len : pre_len + suf_len] if has_suffix else None
    elif isinstance(mask, str):
        if mask == "causal" and has_shared and has_suffix and l_q > 1:
            raw_se = suffix_seq_lens if suffix_seq_lens is not None else suffix_row_ends
            need_global_causal = (
                shared_row_ends is not None
                or (shared_seq_len is not None and int(shared_seq_len) < pre_len)
                or suf_len < l_q
                or isinstance(raw_se, mx.array)
                or (raw_se is not None and any(int(x) < l_q for x in raw_se))
            )
            if need_global_causal:
                if shared_row_ends is not None:
                    pe = mx.clip(_to_1d_int32(shared_row_ends, b, pre_len), 0, pre_len)
                elif shared_seq_len is not None:
                    pe = mx.full((b,), max(0, min(int(shared_seq_len), pre_len)), dtype=mx.int32)
                else:
                    pe = mx.full((b,), pre_len, dtype=mx.int32)
                if raw_se is not None:
                    se = mx.clip(_to_1d_int32(raw_se, b, suf_len), 0, suf_len)
                else:
                    se = mx.full((b,), suf_len, dtype=mx.int32)
                global_ends = pe + se
                sq_idx = mx.arange(l_q, dtype=mx.int32)[None, :]
                if suffix_row_q_lens is not None:
                    v_q = mx.minimum(_to_1d_int32(suffix_row_q_lens, b, l_q), l_q)
                    prev_ends = mx.maximum(global_ends - v_q, 0)
                    valid_end_g = mx.minimum(global_ends[:, None], prev_ends[:, None] + sq_idx + 1)
                else:
                    valid_end_g = mx.where(
                        global_ends[:, None] > l_q,
                        global_ends[:, None] - l_q + sq_idx + 1,
                        mx.minimum(global_ends[:, None], sq_idx + 1),
                    )
                k_pre = mx.arange(pre_len, dtype=mx.int32)[None, None, :]
                mask_pre = (k_pre < mx.minimum(valid_end_g, pe[:, None])[:, :, None])[:, None, :, :]
                valid_end_suf = mx.where(
                    se[:, None] > 0, mx.maximum(valid_end_g - pe[:, None], 0), 0
                )
                if suffix_row_hot_lens is not None and (suf_sink_len > 0 or suf_hot_len > 0):
                    r_hot = _to_1d_int32(suffix_row_hot_lens, b, suf_hot_len)
                    s_b = mx.minimum(se, suf_sink_len)
                    rem = se - s_b
                    h_b = mx.minimum(mx.minimum(r_hot, suf_hot_len), rem)
                    q_len_b = mx.minimum(rem - h_b, suf_q_len)
                    hot_off = s_b + q_len_b
                    suf_parts: list[mx.array] = []
                    if suf_sink_len > 0:
                        j_s = mx.arange(suf_sink_len, dtype=mx.int32)[None, None, :]
                        suf_parts.append(j_s < mx.minimum(s_b[:, None], valid_end_suf)[:, :, None])
                    if suf_q_len > 0:
                        j_q = mx.arange(suf_q_len, dtype=mx.int32)[None, None, :]
                        q_hi = mx.where(
                            valid_end_suf > s_b[:, None],
                            mx.minimum(q_len_b[:, None], valid_end_suf - s_b[:, None]),
                            0,
                        )[:, :, None]
                        suf_parts.append(j_q < q_hi)
                    if suf_hot_len > 0:
                        j_h = mx.arange(suf_hot_len, dtype=mx.int32)[None, None, :]
                        h_hi = mx.where(
                            valid_end_suf > hot_off[:, None],
                            mx.minimum(h_b[:, None], valid_end_suf - hot_off[:, None]),
                            0,
                        )[:, :, None]
                        suf_parts.append(j_h < h_hi)
                    suf_m = suf_parts[0] if len(suf_parts) == 1 else mx.concatenate(suf_parts, axis=-1)
                    mask_suf = suf_m[:, None, :, :]
                else:
                    k_suf = mx.arange(suf_len, dtype=mx.int32)[None, None, :]
                    mask_suf = (k_suf < valid_end_suf[:, :, None])[:, None, :, :]
            else:
                mask_pre = None
                mask_suf = mask
        else:
            mask_pre = None if has_suffix else mask
            mask_suf = mask if has_suffix else None
    else:
        mask_pre = None
        mask_suf = None

    # Pass 1: Shared Prefix (`B_kv == 1`, zero-copy broadcast, honors sliced explicit mask & prefix row_starts/ends)
    o_pre: mx.array | None = None
    lse_pre: mx.array | None = None
    if has_shared:
        pre_seq_lens = [int(shared_seq_len)] * b if shared_seq_len is not None else None
        need_pre_lse = bool(has_suffix or sinks is not None)
        if has_shared_q:
            assert shared_q_keys is not None and shared_q_values is not None
            pre_res = fused_quantized_sdpa(
                queries,
                shared_q_keys,
                shared_q_values,
                scale=scale,
                mask=mask_pre,
                k_bits=k_bits,
                k_group_size=k_group_size,
                v_bits=v_bits,
                v_group_size=v_group_size,
                k_sink_bf16=shared_k_sink_bf16 if has_shared_sink else None,
                v_sink_bf16=shared_v_sink_bf16 if has_shared_sink else None,
                k_hot_bf16=shared_k_hot_bf16 if has_shared_hot else None,
                v_hot_bf16=shared_v_hot_bf16 if has_shared_hot else None,
                seq_lens=pre_seq_lens,
                row_starts=shared_row_starts,
                row_ends=shared_row_ends,
                return_lse=need_pre_lse,
                sinks=None,
            )
            if need_pre_lse:
                assert isinstance(pre_res, tuple)
                o_pre, lse_pre = pre_res
                if not has_suffix:
                    assert sinks is not None
                    return _apply_learned_sinks_log2(o_pre, lse_pre, sinks)
            else:
                assert isinstance(pre_res, mx.array)
                return pre_res
        else:
            k_parts = [p for p in (shared_k_sink_bf16 if has_shared_sink else None, shared_k_hot_bf16 if has_shared_hot else None) if p is not None]
            v_parts = [p for p in (shared_v_sink_bf16 if has_shared_sink else None, shared_v_hot_bf16 if has_shared_hot else None) if p is not None]
            k_bf = k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2)
            v_bf = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2)
            o_pre, lse_pre = _bf16_sdpa_with_lse(
                queries,
                k_bf,
                v_bf,
                scale=scale,
                mask=mask_pre,
                seq_lens=pre_seq_lens,
                row_starts=shared_row_starts,
                row_ends=shared_row_ends,
            )
            if not has_suffix:
                return _apply_learned_sinks_log2(o_pre, lse_pre, sinks) if sinks is not None else o_pre

    # Pass 2: Per-Slot Suffix (`B` slots, ragged, sliced explicit mask & causal aware)
    need_suf_lse = bool(has_shared or sinks is not None)
    if has_suffix_q:
        assert suffix_q_keys is not None and suffix_q_values is not None
        suf_res = fused_quantized_sdpa(
            queries,
            suffix_q_keys,
            suffix_q_values,
            scale=scale,
            mask=mask_suf,
            k_bits=k_bits,
            k_group_size=k_group_size,
            v_bits=v_bits,
            v_group_size=v_group_size,
            k_sink_bf16=suffix_k_sink_bf16 if has_suffix_sink else None,
            v_sink_bf16=suffix_v_sink_bf16 if has_suffix_sink else None,
            k_hot_bf16=suffix_k_hot_bf16 if has_suffix_hot else None,
            v_hot_bf16=suffix_v_hot_bf16 if has_suffix_hot else None,
            seq_lens=suffix_seq_lens,
            row_starts=suffix_row_starts,
            row_ends=suffix_row_ends,
            row_hot_lens=suffix_row_hot_lens,
            row_q_lens=suffix_row_q_lens,
            return_lse=need_suf_lse,
            sinks=None,
        )
        if not has_shared:
            if sinks is not None:
                assert isinstance(suf_res, tuple)
                return _apply_learned_sinks_log2(suf_res[0], suf_res[1], sinks)
            assert isinstance(suf_res, mx.array)
            return suf_res
        assert isinstance(suf_res, tuple)
        o_suf, lse_suf = suf_res
    else:
        k_parts = [p for p in (suffix_k_sink_bf16 if has_suffix_sink else None, suffix_k_hot_bf16 if has_suffix_hot else None) if p is not None]
        v_parts = [p for p in (suffix_v_sink_bf16 if has_suffix_sink else None, suffix_v_hot_bf16 if has_suffix_hot else None) if p is not None]
        k_bf = k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2)
        v_bf = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2)
        o_suf, lse_suf = _bf16_sdpa_with_lse(
            queries,
            k_bf,
            v_bf,
            scale=scale,
            mask=mask_suf,
            seq_lens=suffix_seq_lens,
            row_starts=suffix_row_starts,
            row_ends=suffix_row_ends,
            row_q_lens=suffix_row_q_lens,
        )
        if not has_shared:
            return _apply_learned_sinks_log2(o_suf, lse_suf, sinks) if sinks is not None else o_suf

    assert o_pre is not None and lse_pre is not None
    merged = merge_attention_lse_log2(o_pre, lse_pre, o_suf, lse_suf, out_dtype=queries.dtype)
    if sinks is not None:
        lse_merged_log2 = _merge_lse_log2(lse_pre, lse_suf)
        return _apply_learned_sinks_log2(merged, lse_merged_log2, sinks)
    return merged


from .sparse_kv import (
    _FAST_INT_SEQ_TYPES as _FAST_SPARSE_SEQ_TYPES,
    _IS_ALL_EXACT_INTS,
    collapse_uniform_positive_span as _collapse_uniform_positive_span,
    defer_pending_zero_flushes as _defer_pending_zero_flushes,
    planes_all_hit_writable_window as _sparse_planes_all_hit_writable_window,
    prune_pending_zero_targets as _prune_pending_zero_targets,
    release_sparse_shared_pins as _release_sparse_shared_pins,
    rollback_sparse_targets as _rollback_sparse_targets,
    snapshot_sparse_targets as _snapshot_sparse_targets,
    unmap_sparse_trailing_pages as _unmap_sparse_trailing_pages,
    validate_and_normalize_sparse_args as _validate_and_normalize_sparse_args,
)


class _SparseQuantizedStorage:
    """Three head-major pairs for the packed words, affine scales and biases."""

    def __init__(
        self, pool: SparseKvPagePool, capacity: int, batch: int, heads: int,
        words: int, groups: int, dtype: mx.Dtype,
    ) -> None:
        from .sparse_kv import SparseKvSlotBuffer

        if dtype not in (mx.bfloat16, mx.float16):
            raise ValueError("Sparse quantized KV scales must be bfloat16 or float16")
        scale_type = "bfloat16" if dtype == mx.bfloat16 else "float16"
        self.pool = pool
        self.capacity = capacity
        self.batch = batch
        self.heads = heads
        self.words = words
        self.groups = groups
        self.dtype = dtype
        self.slots = list(range(batch))
        self.ids = mx.arange(batch, dtype=mx.int32)
        self.planes: list[SparseKvSlotBuffer] = []
        # FlashDecode uses the same time stride for all three planes. Pad each
        # head to a metadata page (the smallest byte stride per token).
        tokens_per_page = pool.page_size_bytes // (groups * 2)
        if not tokens_per_page or pool.page_size_bytes % (groups * 2):
            raise ValueError("Sparse quantized KV group stride must divide the page size")
        aligned = ((capacity + tokens_per_page - 1) // tokens_per_page) * tokens_per_page
        try:
            for width, name in ((words, "uint32"), (groups, scale_type), (groups, scale_type)):
                self.planes.append(SparseKvSlotBuffer(
                    pool, b_slots=batch, cap=aligned, n_kv=heads, head_dim=width,
                    dtype_name=name, layout="b_h_t_d",
                ))
        except BaseException:
            self.close()
            raise

    def arrays(self) -> tuple[mx.array, ...]:
        w, s, b = self.planes
        return w.k_buf, s.k_buf, b.k_buf, w.v_buf, s.v_buf, b.v_buf

    def ensure_mapped(
        self,
        slots: Sequence[int],
        positions: Sequence[int],
        spans: int | Sequence[int],
    ) -> None:
        """Map all planes for per-slot spans in one fence before any row scatter or metadata mutation."""
        if not self.planes:
            raise RuntimeError("Sparse quantized KV storage is closed")
        n_slots = len(slots)
        if n_slots == 0:
            _, _, norm_spans0 = _validate_and_normalize_sparse_args(slots, positions, spans)
            if type(norm_spans0) is int and norm_spans0 < 0:
                raise ValueError("Packed KV write exceeds sparse capacity")
            if self.pool.closed or any(p._closed for p in self.planes):
                raise RuntimeError("Sparse quantized KV storage is closed")
            return
        if len(positions) != n_slots:
            raise ValueError("slots and positions length mismatch")
        eff_spans = _collapse_uniform_positive_span(spans, n_slots)
        fast_int_args = (
            type(slots) in _FAST_SPARSE_SEQ_TYPES
            and type(positions) in _FAST_SPARSE_SEQ_TYPES
            and _IS_ALL_EXACT_INTS(map(type, slots))
            and _IS_ALL_EXACT_INTS(map(type, positions))
            and (
                type(eff_spans) is int
                or (
                    type(eff_spans) in _FAST_SPARSE_SEQ_TYPES
                    and len(eff_spans) == n_slots
                    and _IS_ALL_EXACT_INTS(map(type, eff_spans))
                )
            )
        )
        if fast_int_args:
            norm_slots: Sequence[int] = slots
            norm_positions: Sequence[int] = positions
            norm_spans: int | Sequence[int] = eff_spans
        else:
            norm_slots, norm_positions, norm_spans = _validate_and_normalize_sparse_args(
                slots, positions, eff_spans
            )
        if type(norm_spans) is int:
            if norm_spans < 0:
                raise ValueError("Packed KV write exceeds sparse capacity")
            if norm_spans == 0:
                for pos in norm_positions:
                    if pos < 0 or pos > self.capacity:
                        raise ValueError("Packed KV write exceeds sparse capacity")
                if self.pool.closed or any(p._closed for p in self.planes):
                    raise RuntimeError("Sparse quantized KV storage is closed")
                return
            for pos in norm_positions:
                if pos < 0 or pos + norm_spans > self.capacity:
                    raise ValueError("Packed KV write exceeds sparse capacity")
        else:
            any_pos = False
            for pos, span in zip(norm_positions, norm_spans, strict=True):
                if pos < 0 or span < 0 or pos + span > self.capacity:
                    raise ValueError("Packed KV write exceeds sparse capacity")
                if span > 0:
                    any_pos = True
            if not any_pos:
                if self.pool.closed or any(p._closed for p in self.planes):
                    raise RuntimeError("Sparse quantized KV storage is closed")
                return
        if _sparse_planes_all_hit_writable_window(
            self.planes, norm_slots, norm_positions, norm_spans
        ):
            return
        if self.pool.closed or any(p._closed for p in self.planes):
            raise RuntimeError("Sparse quantized KV storage is closed")
        pre_unmapped, pre_deferred, pre_shared = _snapshot_sparse_targets(
            self.planes, norm_slots, norm_positions, norm_spans, pin_shared=True
        )
        total_new = 0
        failed = False
        try:
            with _defer_pending_zero_flushes((self.pool,)):
                for plane in self.planes:
                    total_new += plane.ensure_mapped_batch_for_write(
                        norm_slots, norm_positions, norm_spans, deferred_fence=True
                    )
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if failed:
                    _prune_pending_zero_targets(pre_unmapped)
                try:
                    with self.pool._lock:
                        if not self.pool.closed and (
                            total_new > 0 or self.pool.has_uncommitted_fence
                        ):
                            self.pool.commit_map_fence()
                except Exception:
                    if not failed:
                        failed = True
                        raise
                except BaseException:
                    failed = True
                    raise
            finally:
                try:
                    if failed and not self.pool.closed:
                        try:
                            _rollback_sparse_targets(
                                pre_unmapped, pre_deferred, pre_shared=pre_shared
                            )
                        except Exception:
                            pass
                finally:
                    _release_sparse_shared_pins(pre_shared)

    def write(
        self, start: int, values: tuple[mx.array, ...], row: int | None,
        valid_lens: Sequence[int] | None,
        *,
        already_mapped: bool = False,
    ) -> None:
        if not self.planes:
            raise RuntimeError("Sparse quantized KV storage is closed")
        length = int(values[0].shape[2])
        if start < 0 or start + length > self.capacity:
            raise ValueError("Packed KV write exceeds sparse capacity")
        slots = self.slots if row is None else [int(row)]
        ids = self.ids if row is None else self.ids[row:row + 1]
        for src, dst in zip(values, self.arrays(), strict=True):
            if src.dtype != dst.dtype or src.shape != (len(slots), self.heads, length, dst.shape[-1]):
                raise ValueError("Sparse packed KV source shape or dtype mismatch")
        mask = None if valid_lens is None else mx.array(valid_lens, dtype=mx.int32)
        if not already_mapped:
            # Commit one mapping fence across all planes with atomic mid-plane rollback.
            # Never enqueue a partial K/V update on allocation failure or leave a pending map fence.
            positions = [int(start)] * len(slots)
            spans: int | Sequence[int] = length if valid_lens is None else valid_lens
            self.ensure_mapped(slots, positions, spans)
        for i, plane in enumerate(self.planes):
            plane.scatter_prefill(
                slots, values[i], values[i + 3], start_pos=start, slot_ids_arr=ids, already_mapped=True,
                valid_lens_arr=mask,
            )

    def compact(self, indices: mx.array) -> _SparseQuantizedStorage:
        """Remap the retained rows without gathering the virtual time dimension."""
        rows = [int(i) for i in indices.tolist()]
        if not rows or min(rows) < 0 or max(rows) >= self.batch:
            raise ValueError("Sparse KV compaction requires nonempty valid row indices")
        mx.eval(*self.arrays())  # guard: allow-eval
        new = _SparseQuantizedStorage(
            self.pool, self.capacity, len(rows), self.heads, self.words, self.groups, self.dtype,
        )
        try:
            for src, dst in zip(self.planes, new.planes):
                for target, source in enumerate(rows):
                    dst.alias_mapped_slot(src, source, target)
            return new
        except BaseException:
            new.close()
            raise

    def close(self) -> None:
        first_err: BaseException | None = None
        planes = list(self.planes)
        try:
            for plane in planes:
                try:
                    plane.close()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        finally:
            self.planes.clear()
        if first_err is not None:
            raise first_err


class QuantizedKVCache:
    """Chunk-allocated `O(1)` affine quantized KV cache (`bits=8` or `4`, `group_size=64`) with fused SDPA.

    Pass `bf16_window=True` (defaults to `Sink8+Hot32`, `n_sinks=8, n_hot=32, page_size=32`, `fs-k7w2`,
    or explicit `n_sinks=4` for `Sink4+Hot32`, `fs-hnqq`) to protect the first attention sinks and
    rolling 32-token hot tail in BF16 (fused inline into `flash_decode_quant_gqa_metal`). Default
    `bf16_window=False` keeps flat 1-to-1 packed indexing for direct callers, `SketchKVCache`, and rolling.

    Pass a caller-owned `sparse_pool` and `sparse_capacity` (maximum local packed tokens)
    to opt into Metal placement-sparse storage. Only used pages are mapped. Scales
    must be BF16 or FP16. Finish evaluating consumers before closing the cache.

    Supports:
      - `fs-iw0g`: batch-and-length-gated (`B * needed >= 8192` or byte-budgeted) per-layer materialization
        & batch-chunked native Apple10 NAX FlashAttention prefill (bounding transient BF16 dequant scratch).
      - `fs-k7w2`: zero-copy `[1, H_kv, L_shared, ...]` shared-prefix attachment (`attach_shared_prefix`),
        right-padded per-slot ragged writes (`write_ragged` / `append_ragged`) with 0 PAD sink corruption
        and per-slot `Hot32`, and `Sink8+Hot32` / `Sink4+Hot32` full compatibility.
    """

    def __init__(
        self,
        step: int = 256,
        *,
        bits: int = 8,
        group_size: int = 64,
        use_quarot: bool = False,
        max_fused_q_len: int = 8,
        bf16_window: bool | str = False,
        n_sinks: int | None = None,
        n_hot: int | None = None,
        page_size: int | None = None,
        dequant_eval_token_threshold: int = DEFAULT_DEQUANT_EVAL_TOKEN_THRESHOLD,
        dequant_eval_bytes_threshold: int = DEFAULT_DEQUANT_EVAL_BYTES_THRESHOLD,
        dequant_batch_chunk_bytes: int = DEFAULT_DEQUANT_BATCH_CHUNK_BYTES,
        sparse_pool: SparseKvPagePool | None = None,
        sparse_capacity: int | None = None,
    ) -> None:
        if (sparse_pool is None) != (sparse_capacity is None):
            raise ValueError("Pass sparse_pool and sparse_capacity together")
        if sparse_capacity is not None and (type(sparse_capacity) is not int or sparse_capacity <= 0):
            raise ValueError("sparse_capacity must be a positive integer")
        self._sparse_pool = sparse_pool
        self._sparse_capacity = sparse_capacity
        self._sparse: _SparseQuantizedStorage | None = None
        if bits not in (4, 8):
            raise ValueError(f"QuantizedKVCache bits must be 4 or 8, got {bits}")
        if group_size not in (32, 64, 128):
            raise ValueError(f"QuantizedKVCache group_size must be 32, 64, or 128, got {group_size}")
        eff_bf16_window = (
            bool(bits == 4 and use_quarot)
            if (isinstance(bf16_window, str) and bf16_window.strip().lower() == "auto")
            else bool(bf16_window)
        )
        if eff_bf16_window:
            eff_sinks = DEFAULT_QUAROT_N_SINKS if n_sinks is None else int(n_sinks)
            eff_hot = DEFAULT_QUAROT_N_HOT if n_hot is None else int(n_hot)
            eff_page = DEFAULT_QUAROT_PAGE_SIZE if page_size is None else int(page_size)
        elif n_sinks is None and n_hot is None and page_size is None:
            eff_sinks, eff_hot, eff_page = 0, 0, 1
        else:
            eff_sinks = 0 if n_sinks is None else int(n_sinks)
            eff_hot = 0 if n_hot is None else int(n_hot)
            eff_page = 1 if page_size is None else int(page_size)
        if eff_sinks < 0 or eff_hot < 0 or eff_page < 1:
            raise ValueError(
                f"Invalid BF16 window config: n_sinks={eff_sinks}, n_hot={eff_hot}, page_size={eff_page}"
            )

        self.step: int = int(step)
        self.bits: int = int(bits)
        self.group_size: int = int(group_size)
        self.use_quarot: bool = bool(use_quarot)
        self.max_fused_q_len: int = int(max_fused_q_len)
        self.n_sinks: int = eff_sinks
        self.n_hot: int = eff_hot
        self.page_size: int = eff_page
        self.dequant_eval_token_threshold: int = max(1, int(dequant_eval_token_threshold))
        self.dequant_eval_bytes_threshold: int = max(1, int(dequant_eval_bytes_threshold))
        self.dequant_batch_chunk_bytes: int = max(1, int(dequant_batch_chunk_bytes))

        # Optional zero-copy read-only B=1 shared prefix (`fs-k7w2`)
        self._shared_prefix: QuantizedKVCache | None = None

        # BF16 Sink buffer `[0, sink_len)`
        self.k_sink: mx.array | None = None
        self.v_sink: mx.array | None = None
        self.sink_len: int = 0

        # Packed sealed quantized store `[sink_len, sink_len + n_sealed)`
        self.k_w: mx.array | None = None
        self.k_s: mx.array | None = None
        self.k_b: mx.array | None = None
        self.v_w: mx.array | None = None
        self.v_s: mx.array | None = None
        self.v_b: mx.array | None = None
        self.n_sealed: int = 0

        # BF16 Hot tail buffer `[sink_len + n_sealed, local_offset)`
        self.k_hot: mx.array | None = None
        self.v_hot: mx.array | None = None
        self.hot_len: int = 0

        # Per-slot right-padded ragged lengths inside local storage (`None` for dense rectangular batches)
        self.row_ends: list[int] | None = None
        self.row_hot_lens: list[int] | None = None

        # Tiny 1-page BF16 backup for exact `0.0`-drift speculative rollback across a seal boundary
        self._last_seal_backup: tuple[int, int, mx.array, mx.array] | None = None

        # Deferred-seal BF16 prefill staging (`fs-3u0l`): eliminates O(L^2 / C) dequant + eval churn
        self._defer_seal: bool = False
        self._defer_k: mx.array | None = None
        self._defer_v: mx.array | None = None
        self._defer_base_offset: int = 0
        self._defer_new_len: int = 0
        self._defer_expected_total: int = 0

        self.head_dim: int = 0
        self.offset: int = 0

    @property
    def defer_seal_active(self) -> bool:
        return bool(self._defer_seal)

    @property
    def kv_mode(self) -> KVMode:
        return "q4_quarot" if (self.bits == 4 and self.use_quarot) else "q8"

    @property
    def has_bf16_window(self) -> bool:
        return self.n_sinks > 0 or self.n_hot > 0

    @property
    def shared_prefix_len(self) -> int:
        return 0 if self._shared_prefix is None else int(self._shared_prefix.offset)

    @property
    def suffix_offset(self) -> int:
        return int(self.offset) - self.shared_prefix_len

    @property
    def sealed_end(self) -> int:
        return self.sink_len + self.n_sealed

    @property
    def total_row_ends(self) -> list[int] | None:
        if self.row_ends is None:
            return None
        pre = self.shared_prefix_len
        return [pre + r for r in self.row_ends]

    def _effective_local_n_sinks(self) -> int:
        if self._shared_prefix is None:
            return self.n_sinks
        return max(0, self.n_sinks - int(self._shared_prefix.offset))

    def attach_shared_prefix(self, prefix_cache: "QuantizedKVCache") -> None:
        """Attach a read-only `B=1` shared prefix cache with zero copies (`0` `mx.repeat`, `fs-k7w2`)."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        if prefix_cache._defer_seal:
            prefix_cache.seal_deferred_prefill()
        if self.suffix_offset != 0:
            raise ValueError(
                f"Cannot attach shared prefix after suffix tokens were written (suffix_offset={self.suffix_offset})"
            )
        if prefix_cache._shared_prefix is not None:
            raise ValueError("Nested shared prefixes are not supported")
        if (
            prefix_cache.bits != self.bits
            or prefix_cache.group_size != self.group_size
            or prefix_cache.use_quarot != self.use_quarot
        ):
            raise ValueError(
                f"Shared prefix spec mismatch: prefix=({prefix_cache.bits}, {prefix_cache.group_size}, "
                f"{prefix_cache.use_quarot}) vs cache=({self.bits}, {self.group_size}, {self.use_quarot})"
            )
        for arr in (prefix_cache.k_sink, prefix_cache.k_w, prefix_cache.k_hot):
            if arr is not None and int(arr.shape[0]) != 1:
                raise ValueError(f"Shared prefix cache must have batch dim 1, got {int(arr.shape[0])}")
        self._shared_prefix = prefix_cache
        if prefix_cache.head_dim > 0:
            self.head_dim = int(prefix_cache.head_dim)
        self.offset = int(prefix_cache.offset)

    def detach_shared_prefix(self) -> None:
        """Detach any attached zero-copy shared prefix, keeping local suffix state intact."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        if self._shared_prefix is None:
            return
        local_off = self.suffix_offset
        self._shared_prefix = None
        self.offset = local_off

    def begin_deferred_prefill(self, *, expected_total_tokens: int = 0) -> bool:
        """Stage prefill tokens in contiguous BF16 and seal once at prefill end (`fs-3u0l`).

        Eliminates repeated `O(L^2 / C)` `fetch_dequantized()` + `mx.concatenate` + per-layer
        `mx.eval` barriers during multi-chunk prefill. Any already-committed prefix tokens
        `[0 : offset)` are materialized once on the first write and left untouched when
        `seal_deferred_prefill()` commits only the newly appended tail (`0` double-quantization).
        """
        if self._defer_seal:
            self._defer_expected_total = max(self._defer_expected_total, int(expected_total_tokens))
            return True
        if self.row_ends is not None or self._shared_prefix is not None:
            return False
        self._defer_seal = True
        self._defer_base_offset = int(self.offset)
        self._defer_new_len = 0
        self._defer_expected_total = max(int(expected_total_tokens), int(self.offset))
        self._defer_k = None
        self._defer_v = None
        return True

    def _ensure_defer_capacity(
        self, b: int, h_kv: int, needed_total: int, d: int, dtype: mx.Dtype
    ) -> int:
        prev_total = self._defer_base_offset + self._defer_new_len
        if self._defer_k is not None and int(self._defer_k.shape[0]) != b:
            raise ValueError(
                f"Deferred prefill batch size mismatch: active staging batch={int(self._defer_k.shape[0])}, got {b}"
            )
        cur_cap = 0 if self._defer_k is None else int(self._defer_k.shape[2])
        if self._defer_k is None or needed_total > cur_cap:
            kp: mx.array | None = None
            vp: mx.array | None = None
            if self._defer_k is None and self._defer_base_offset > 0:
                kp, vp = self._fetch_local_dequantized_rows(None, None, out_dtype=dtype)
                assert kp is not None and vp is not None
                if int(kp.shape[0]) != b:
                    raise ValueError(
                        f"Deferred prefill batch size mismatch: committed prefix batch={int(kp.shape[0])}, got {b}"
                    )
            self.head_dim = int(d)
            if self._defer_k is None:
                target = max(needed_total, self._defer_expected_total)
            else:
                grow_step = max(2048, int(self.step) if 0 < int(self.step) <= 4096 else 2048)
                target = ((needed_total + grow_step - 1) // grow_step) * grow_step
            nk = mx.zeros((b, h_kv, target, d), dtype=dtype)
            nv = mx.zeros((b, h_kv, target, d), dtype=dtype)
            if self._defer_k is not None and prev_total > 0:
                nk[:, :, :prev_total, :] = self._defer_k[:, :, :prev_total, :]
                nv[:, :, :prev_total, :] = self._defer_v[:, :, :prev_total, :]  # type: ignore[index]
            elif kp is not None and vp is not None:
                nk[:, :, : self._defer_base_offset, :] = kp
                nv[:, :, : self._defer_base_offset, :] = vp
            self._defer_k, self._defer_v = nk, nv
        else:
            self.head_dim = int(d)
        return prev_total

    def _eval_live_buffers(self) -> None:
        arrs = [
            a
            for a in (
                self.k_sink,
                self.v_sink,
                self.k_w,
                self.k_s,
                self.k_b,
                self.v_w,
                self.v_s,
                self.v_b,
                self.k_hot,
                self.v_hot,
            )
            if a is not None
        ]
        if self._last_seal_backup is not None:
            arrs.extend((self._last_seal_backup[2], self._last_seal_backup[3]))
        if arrs:
            mx.eval(*arrs)  # guard: allow-eval

    def seal_deferred_prefill(
        self,
        *,
        eval_on_seal: bool = True,
        seal_stripe: int = DEFAULT_DEFER_SEAL_STRIPE_TOKENS,
    ) -> int:
        """Quantize staged BF16 tail tokens once into packed KV (`Sink8+Hot32` / `q8`) and free staging buffers."""
        if not self._defer_seal:
            return 0
        base_off = int(self._defer_base_offset)
        new_len = int(self._defer_new_len)
        dk = self._defer_k
        dv = self._defer_v

        self._defer_seal = False
        self._defer_k = None
        self._defer_v = None
        self._defer_base_offset = 0
        self._defer_new_len = 0
        self._defer_expected_total = 0
        self.offset = base_off

        if new_len <= 0 or dk is None or dv is None:
            return 0

        b, h_kv, _, d = map(int, dk.shape)
        kv_dtype = dk.dtype
        if self.has_bf16_window:
            eff_sinks = self._effective_local_n_sinks()
            rem_after_sink = max(0, new_len - max(0, eff_sinks - self.sink_len))
            tot_u = self.hot_len + rem_after_sink
            avail = tot_u - self.n_hot
            add_seal = (avail // self.page_size) * self.page_size if avail >= self.page_size else 0
            target_sealed = self.n_sealed + add_seal
        else:
            target_sealed = self.suffix_offset + new_len
        orig_sink_len = int(self.sink_len)
        orig_n_sealed = int(self.n_sealed)
        orig_hot_len = int(self.hot_len)
        orig_backup = self._last_seal_backup
        had_sparse = self._sparse is not None

        stripe = max(1, int(seal_stripe))
        pos = 0
        try:
            if target_sealed > 0:
                self._ensure_capacity(b, h_kv, target_sealed, d, kv_dtype)
            while pos < new_len:
                end = min(new_len, pos + stripe)
                ks_sl = dk[:, :, base_off + pos : base_off + end, :]
                vs_sl = dv[:, :, base_off + pos : base_off + end, :]
                self.write(ks_sl, vs_sl)
                del ks_sl, vs_sl
                if eval_on_seal and end < new_len:
                    self._eval_live_buffers()
                pos = end
        except BaseException:
            try:
                if (
                    self.has_bf16_window
                    and orig_hot_len > 0
                    and self.k_hot is not None
                    and self.v_hot is not None
                ):
                    hot_start = orig_sink_len + orig_n_sealed
                    hk_orig = dk[:, :, hot_start:base_off, :]
                    hv_orig = dv[:, :, hot_start:base_off, :]
                    if hk_orig.dtype != self.k_hot.dtype:
                        hk_orig = hk_orig.astype(self.k_hot.dtype)
                    if hv_orig.dtype != self.v_hot.dtype:
                        hv_orig = hv_orig.astype(self.v_hot.dtype)
                    self.k_hot[:, :, :orig_hot_len, :] = hk_orig
                    self.v_hot[:, :, :orig_hot_len, :] = hv_orig
                    del hk_orig, hv_orig
                    try:
                        mx.eval(self.k_hot, self.v_hot)  # guard: allow-eval
                    except Exception:
                        pass
            finally:
                self.sink_len = orig_sink_len
                self.n_sealed = orig_n_sealed
                self.hot_len = orig_hot_len
                self.offset = base_off
                self._last_seal_backup = orig_backup
                if self._sparse is not None:
                    if not had_sparse and orig_n_sealed == 0:
                        try:
                            self._sparse.close()
                        except Exception:
                            pass
                        finally:
                            self._sparse = None
                            self._set_packed((None,) * 6)
                    else:
                        try:
                            _unmap_sparse_trailing_pages(
                                self._sparse.planes, orig_n_sealed, deferred_fence=False
                            )
                            self._set_packed(self._sparse.arrays())
                        except Exception:
                            pass
            raise
        finally:
            del dk, dv

        if eval_on_seal:
            self._eval_live_buffers()
        return new_len

    def discard_deferred_prefill(self) -> None:
        """Drop deferred BF16 staging buffers on abort without mutating committed KV state."""
        if not self._defer_seal:
            return
        base_off = int(self._defer_base_offset)
        self._defer_seal = False
        self._defer_k = None
        self._defer_v = None
        self._defer_base_offset = 0
        self._defer_new_len = 0
        self._defer_expected_total = 0
        self.offset = base_off

    def shared_prefix_nbytes(self) -> int:
        return 0 if self._shared_prefix is None else self._shared_prefix.allocated_nbytes()

    def _window_signature_bytes(self) -> bytes:
        return (
            f"{self.kv_mode}:{self.bits}:{self.group_size}:{self.n_sinks}:"
            f"{self.n_hot}:{self.page_size}:{int(self.use_quarot)}"
        ).encode("ascii")

    @staticmethod
    def _parse_window_signature_bytes(sig: bytes) -> tuple[str, int, int, int, int, int, bool]:
        parts = sig.decode("ascii").split(":")
        return (
            parts[0],
            int(parts[1]),
            int(parts[2]),
            int(parts[3]),
            int(parts[4]),
            int(parts[5]),
            bool(int(parts[6])),
        )

    def _ensure_sink_buffer(self, b: int, h_kv: int, d: int, dtype: mx.Dtype) -> None:
        self.head_dim = int(d)
        eff_sinks = self._effective_local_n_sinks()
        if eff_sinks <= 0:
            return
        if self.k_sink is None or int(self.k_sink.shape[0]) != b or int(self.k_sink.shape[2]) < eff_sinks:
            nk = mx.zeros((b, h_kv, eff_sinks, d), dtype=dtype)
            nv = mx.zeros((b, h_kv, eff_sinks, d), dtype=dtype)
            if self.k_sink is not None and self.sink_len > 0 and int(self.k_sink.shape[0]) == b:
                nk[:, :, : self.sink_len, :] = self.k_sink[:, :, : self.sink_len, :]
                nv[:, :, : self.sink_len, :] = self.v_sink[:, :, : self.sink_len, :]  # type: ignore[index]
            self.k_sink, self.v_sink = nk, nv

    def _ensure_hot_capacity(self, b: int, h_kv: int, needed_hot: int, d: int, dtype: mx.Dtype) -> None:
        self.head_dim = int(d)
        min_cap = max(needed_hot, self.n_hot + self.page_size, 1)
        cur_cap = 0 if self.k_hot is None else int(self.k_hot.shape[2])
        if self.k_hot is None or needed_hot > cur_cap or int(self.k_hot.shape[0]) != b:
            nk = mx.zeros((b, h_kv, min_cap, d), dtype=dtype)
            nv = mx.zeros((b, h_kv, min_cap, d), dtype=dtype)
            if self.k_hot is not None and self.hot_len > 0 and int(self.k_hot.shape[0]) == b:
                nk[:, :, : self.hot_len, :] = self.k_hot[:, :, : self.hot_len, :]
                nv[:, :, : self.hot_len, :] = self.v_hot[:, :, : self.hot_len, :]  # type: ignore[index]
            self.k_hot, self.v_hot = nk, nv

    @property
    def is_placement_sparse(self) -> bool:
        return self._sparse_pool is not None

    def _set_packed(self, arrays: tuple[mx.array | None, ...]) -> None:
        self.k_w, self.k_s, self.k_b, self.v_w, self.v_s, self.v_b = arrays

    def _store_packed(
        self, start: int, values: tuple[mx.array, ...], *, row: int | None = None,
        valid_lens: Sequence[int] | None = None, already_mapped: bool = False,
    ) -> tuple[mx.array, ...]:
        """Update one row or the whole batch without copying a sparse virtual allocation."""
        if self._sparse is not None:
            try:
                self._sparse.write(
                    start, values, row, valid_lens, already_mapped=already_mapped
                )
            except BaseException:
                # A new cache has no live pages to preserve if a later plane failed or was interrupted.
                if not self.n_sealed:
                    try:
                        self._sparse.close()
                    except Exception:
                        pass
                    finally:
                        self._sparse = None
                        self._set_packed((None,) * 6)
                raise
            arrays = self._sparse.arrays()
            self._set_packed(arrays)
            return arrays
        rows = slice(None) if row is None else slice(row, row + 1)
        stop = start + int(values[0].shape[2])
        arrays = (self.k_w, self.k_s, self.k_b, self.v_w, self.v_s, self.v_b)
        for dst, src in zip(arrays, values, strict=True):
            assert dst is not None
            dst[rows, :, start:stop, :] = src
        return arrays

    def close(self) -> None:
        """Release owned sparse buffers. The pool and any shared prefix belong to the caller."""
        if self._sparse_pool is None:
            return
        sparse = self._sparse
        try:
            if sparse is not None:
                sparse.close()
        finally:
            self._sparse = None
            self._set_packed((None,) * 6)
            self.k_hot = self.v_hot = self.k_sink = self.v_sink = None
            self.discard_deferred_prefill()
            self.n_sealed = self.hot_len = self.sink_len = 0
            self.offset = self.shared_prefix_len
            self.row_ends = self.row_hot_lens = self._last_seal_backup = None

    def _ensure_capacity(self, b: int, h_kv: int, needed: int, d: int, dtype: mx.Dtype) -> int:
        if d % self.group_size != 0:
            raise ValueError(f"head_dim={d} is not divisible by group_size={self.group_size}")
        prev = self.n_sealed if self.has_bf16_window else self.suffix_offset
        if self._sparse_pool is not None:
            assert self._sparse_capacity is not None
            if needed > self._sparse_capacity:
                raise ValueError(f"Requested {needed} packed tokens exceeds sparse capacity {self._sparse_capacity}")
            if self._sparse is None:
                self._sparse = _SparseQuantizedStorage(
                    self._sparse_pool, self._sparse_capacity, b, h_kv, d * self.bits // 32,
                    d // self.group_size, dtype,
                )
                self._set_packed(self._sparse.arrays())
                self.head_dim = d
            elif (b, h_kv, d, dtype) != (self._sparse.batch, self._sparse.heads, self.head_dim, self._sparse.dtype):
                raise ValueError("Sparse KV dimensions and dtype must remain fixed")
            return prev
        self.head_dim = int(d)
        cur_cap = 0 if self.k_w is None else int(self.k_w.shape[2])
        if self.k_w is None or needed > cur_cap or int(self.k_w.shape[0]) != b:
            alloc = ((needed + self.step - 1) // self.step) * self.step
            pack_d = (d * self.bits) // 32
            n_grp = d // self.group_size
            new_kw = mx.zeros((b, h_kv, alloc, pack_d), dtype=mx.uint32)
            new_ks = mx.zeros((b, h_kv, alloc, n_grp), dtype=dtype)
            new_kb = mx.zeros((b, h_kv, alloc, n_grp), dtype=dtype)
            new_vw = mx.zeros((b, h_kv, alloc, pack_d), dtype=mx.uint32)
            new_vs = mx.zeros((b, h_kv, alloc, n_grp), dtype=dtype)
            new_vb = mx.zeros((b, h_kv, alloc, n_grp), dtype=dtype)
            if self.k_w is not None and prev > 0 and int(self.k_w.shape[0]) == b:
                new_kw[:, :, :prev, :] = self.k_w[:, :, :prev, :]
                new_ks[:, :, :prev, :] = self.k_s[:, :, :prev, :]  # type: ignore[index]
                new_kb[:, :, :prev, :] = self.k_b[:, :, :prev, :]  # type: ignore[index]
                new_vw[:, :, :prev, :] = self.v_w[:, :, :prev, :]  # type: ignore[index]
                new_vs[:, :, :prev, :] = self.v_s[:, :, :prev, :]  # type: ignore[index]
                new_vb[:, :, :prev, :] = self.v_b[:, :, :prev, :]  # type: ignore[index]
            self.k_w, self.k_s, self.k_b = new_kw, new_ks, new_kb
            self.v_w, self.v_s, self.v_b = new_vw, new_vs, new_vb
        return prev

    def _append_sealed_raw(
        self,
        kw: mx.array,
        ks: mx.array,
        kb: mx.array,
        vw: mx.array,
        vs: mx.array,
        vb: mx.array,
        *,
        valid_lens: Sequence[int] | None = None,
    ) -> None:
        b, h_kv, s, pack_d = kw.shape
        if s == 0:
            return
        d = (pack_d * 32) // self.bits
        needed = self.n_sealed + s
        prev = self._ensure_capacity(b, h_kv, needed, d, ks.dtype)
        assert self.k_w is not None and self.k_s is not None and self.k_b is not None
        assert self.v_w is not None and self.v_s is not None and self.v_b is not None
        self._store_packed(prev, (kw, ks, kb, vw, vs, vb), valid_lens=valid_lens)
        self.n_sealed = needed
        self.offset = self.shared_prefix_len + self.sink_len + self.n_sealed + self.hot_len

    def _quantize_and_append_sealed(
        self, k_seal: mx.array, v_seal: mx.array, *, valid_lens: Sequence[int] | None = None,
    ) -> None:
        s = int(k_seal.shape[2])
        if s == 0:
            return
        prev_end = self.sealed_end
        kw, ks, kb = mx.quantize(k_seal, group_size=self.group_size, bits=self.bits)
        vw, vs, vb = mx.quantize(v_seal, group_size=self.group_size, bits=self.bits)
        self._append_sealed_raw(kw, ks, kb, vw, vs, vb, valid_lens=valid_lens)
        if valid_lens is None and s <= 2 * self.page_size:
            self._last_seal_backup = (
                prev_end,
                prev_end + s,
                mx.contiguous(k_seal),
                mx.contiguous(v_seal),
            )
        else:
            self._last_seal_backup = None

    def write(self, k: mx.array, v: mx.array) -> int:
        b, h_kv, s, d = k.shape
        if s == 0:
            return self.offset
        if self._defer_seal:
            needed_total = self._defer_base_offset + self._defer_new_len + s
            prev_total = self._ensure_defer_capacity(b, h_kv, needed_total, d, k.dtype)
            assert self._defer_k is not None and self._defer_v is not None
            self._defer_k[:, :, prev_total:needed_total, :] = k
            self._defer_v[:, :, prev_total:needed_total, :] = v
            self._defer_new_len += s
            self.offset = needed_total
            return self.offset
        if not self.has_bf16_window:
            needed = self.suffix_offset + s
            orig_n_sealed = int(self.n_sealed)
            orig_offset = int(self.offset)
            had_sparse = self._sparse is not None
            prev = self._ensure_capacity(b, h_kv, needed, d, k.dtype)
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            pre_u: list[Any] = []
            pre_d: list[Any] = []
            pre_s: list[Any] = []
            if self._sparse is not None and had_sparse:
                w_slots = list(range(b))
                w_starts = [prev] * b
                if not _sparse_planes_all_hit_writable_window(
                    self._sparse.planes, w_slots, w_starts, s
                ):
                    pre_u, pre_d, pre_s = _snapshot_sparse_targets(
                        self._sparse.planes, w_slots, w_starts, s, pin_shared=True
                    )
            try:
                kw, ks, kb = mx.quantize(k, group_size=self.group_size, bits=self.bits)
                vw, vs, vb = mx.quantize(v, group_size=self.group_size, bits=self.bits)
                self._store_packed(prev, (kw, ks, kb, vw, vs, vb))
                self.n_sealed = needed
                self.offset = self.shared_prefix_len + needed
            except BaseException:
                self.n_sealed = orig_n_sealed
                self.offset = orig_offset
                if self._sparse is not None:
                    if not had_sparse and orig_n_sealed == 0:
                        try:
                            self._sparse.close()
                        except Exception:
                            pass
                        finally:
                            self._sparse = None
                            self._set_packed((None,) * 6)
                    elif pre_u or pre_d or pre_s:
                        try:
                            _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                            self._set_packed(self._sparse.arrays())
                        except Exception:
                            pass
                raise
            finally:
                if pre_s:
                    _release_sparse_shared_pins(pre_s)
            return self.offset

        eff_sinks = self._effective_local_n_sinks()
        orig_sink_len = int(self.sink_len)
        orig_n_sealed = int(self.n_sealed)
        orig_hot_len = int(self.hot_len)
        orig_offset = int(self.offset)
        orig_backup = self._last_seal_backup
        had_sparse = self._sparse is not None

        take_sink = min(s, max(0, eff_sinks - orig_sink_len))
        rem_s = s - take_sink
        total_unsealed = orig_hot_len + rem_s
        avail = total_unsealed - self.n_hot
        n_to_seal = (avail // self.page_size) * self.page_size if (rem_s > 0 and avail >= self.page_size) else 0
        rem_len = total_unsealed - n_to_seal

        # Hoist BF16 sink & hot buffer allocations BEFORE mutating metadata or mapping sparse pages.
        if take_sink > 0:
            self._ensure_sink_buffer(b, h_kv, d, k.dtype)
        if rem_s > 0 and (n_to_seal == 0 or rem_len > 0):
            need_hot = total_unsealed if n_to_seal == 0 else rem_len
            self._ensure_hot_capacity(b, h_kv, need_hot, d, k.dtype)

        pre_u = []
        pre_d = []
        pre_s = []
        if n_to_seal > 0 and self._sparse is not None and had_sparse:
            w_slots = list(range(b))
            w_starts = [orig_n_sealed] * b
            if not _sparse_planes_all_hit_writable_window(
                self._sparse.planes, w_slots, w_starts, n_to_seal
            ):
                pre_u, pre_d, pre_s = _snapshot_sparse_targets(
                    self._sparse.planes,
                    w_slots,
                    w_starts,
                    n_to_seal,
                    pin_shared=True,
                )

        u_k: mx.array | None = None
        u_v: mx.array | None = None
        hot_overwritten = False
        try:
            # 1. Fill BF16 attention-sink region `[0, eff_sinks)`
            if take_sink > 0:
                assert self.k_sink is not None and self.v_sink is not None
                self.k_sink[:, :, orig_sink_len : orig_sink_len + take_sink, :] = k[:, :, :take_sink, :]
                self.v_sink[:, :, orig_sink_len : orig_sink_len + take_sink, :] = v[:, :, :take_sink, :]
                self.sink_len = orig_sink_len + take_sink
                if rem_s == 0:
                    self.offset = self.shared_prefix_len + self.sink_len + self.n_sealed + self.hot_len
                    return self.offset
                k_rem = k[:, :, take_sink:, :]
                v_rem = v[:, :, take_sink:, :]
            else:
                k_rem, v_rem = k, v

            # 2. Remaining incoming tokens enter hot tail and seal exact `page_size` pages
            if n_to_seal == 0:
                assert self.k_hot is not None and self.v_hot is not None
                self.k_hot[:, :, orig_hot_len : total_unsealed, :] = k_rem
                self.v_hot[:, :, orig_hot_len : total_unsealed, :] = v_rem
                self.hot_len = total_unsealed
                self.offset = self.shared_prefix_len + self.sink_len + self.n_sealed + self.hot_len
                return self.offset

            if orig_hot_len > 0:
                assert self.k_hot is not None and self.v_hot is not None
                u_k = mx.concatenate([self.k_hot[:, :, :orig_hot_len, :], k_rem], axis=2)
                u_v = mx.concatenate([self.v_hot[:, :, :orig_hot_len, :], v_rem], axis=2)
            else:
                u_k, u_v = k_rem, v_rem

            seal_k = u_k[:, :, :n_to_seal, :]
            seal_v = u_v[:, :, :n_to_seal, :]
            self.hot_len = 0
            self._quantize_and_append_sealed(seal_k, seal_v)

            if rem_len > 0:
                assert self.k_hot is not None and self.v_hot is not None
                if orig_hot_len > 0:
                    hot_overwritten = True
                self.k_hot[:, :, :rem_len, :] = u_k[:, :, n_to_seal:, :]
                self.v_hot[:, :, :rem_len, :] = u_v[:, :, n_to_seal:, :]
                self.hot_len = rem_len

            self.offset = self.shared_prefix_len + self.sink_len + self.n_sealed + self.hot_len
            return self.offset
        except BaseException:
            try:
                if (
                    hot_overwritten
                    and orig_hot_len > 0
                    and u_k is not None
                    and u_v is not None
                    and self.k_hot is not None
                    and self.v_hot is not None
                ):
                    self.k_hot[:, :, :orig_hot_len, :] = u_k[:, :, :orig_hot_len, :]
                    self.v_hot[:, :, :orig_hot_len, :] = u_v[:, :, :orig_hot_len, :]
            finally:
                self.sink_len = orig_sink_len
                self.n_sealed = orig_n_sealed
                self.hot_len = orig_hot_len
                self.offset = orig_offset
                self._last_seal_backup = orig_backup
                if self._sparse is not None:
                    if not had_sparse and orig_n_sealed == 0:
                        try:
                            self._sparse.close()
                        except Exception:
                            pass
                        finally:
                            self._sparse = None
                            self._set_packed((None,) * 6)
                    elif pre_u or pre_d or pre_s:
                        try:
                            _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                            self._set_packed(self._sparse.arrays())
                        except Exception:
                            pass
            raise
        finally:
            if pre_s:
                _release_sparse_shared_pins(pre_s)

    def write_ragged(
        self,
        k: mx.array,
        v: mx.array,
        seq_lens: Sequence[int] | mx.array,
        *,
        page_align_hot: bool = False,
    ) -> int:
        """Write a right-padded batch `[B, H_kv, L_pad, D]` with per-slot lengths `seq_lens[B]`.

        Protects real tokens `[0 : min(n_sinks, L_b)]` in BF16 sinks (0 PAD sink corruption) AND each
        slot's own last `min(n_hot, L_b - s_b)` tokens in BF16 `k_hot` (0 Hot32 starvation on shorter files).
        When `page_align_hot=True`, seals multiples of `page_size` per slot identically to `B=1` `write()`.
        """
        if self._defer_seal:
            self.seal_deferred_prefill()
        if self.suffix_offset != 0:
            raise ValueError(
                f"write_ragged requires an empty local suffix cache (suffix_offset={self.suffix_offset}); "
                "use append_ragged for decode steps."
            )
        b, h_kv, l_pad, d = map(int, k.shape)
        if isinstance(seq_lens, mx.array):
            lens = [int(x) for x in np.array(seq_lens).tolist()]
        else:
            lens = [int(x) for x in seq_lens]
        if len(lens) != b:
            raise ValueError(f"seq_lens length {len(lens)} does not match batch size {b}")
        for idx_i, ln in enumerate(lens):
            if ln < 0 or ln > l_pad:
                raise ValueError(f"seq_lens[{idx_i}]={ln} out of bounds for L_pad={l_pad}")

        orig_sink_len = int(self.sink_len)
        orig_n_sealed = int(self.n_sealed)
        orig_hot_len = int(self.hot_len)
        orig_offset = int(self.offset)
        orig_row_ends = self.row_ends
        orig_row_hot_lens = self.row_hot_lens
        orig_backup = self._last_seal_backup
        had_sparse = self._sparse is not None

        self.head_dim = int(d)
        if not self.has_bf16_window:
            pre_u: list[Any] = []
            pre_d: list[Any] = []
            pre_s: list[Any] = []
            if self._sparse is not None and had_sparse and any(lens):
                wr_slots = list(range(b))
                wr_starts = [orig_n_sealed] * b
                if not _sparse_planes_all_hit_writable_window(
                    self._sparse.planes, wr_slots, wr_starts, lens
                ):
                    pre_u, pre_d, pre_s = _snapshot_sparse_targets(
                        self._sparse.planes, wr_slots, wr_starts, lens, pin_shared=True
                    )
            try:
                if self._sparse_pool is not None:
                    length = max(lens, default=0)
                    self._quantize_and_append_sealed(k[:, :, :length], v[:, :, :length], valid_lens=lens)
                elif l_pad > 0:
                    self.write(k, v)
                self.row_ends = lens
                self.row_hot_lens = None
                self.offset = self.shared_prefix_len + (max(lens) if lens else 0)
            except BaseException:
                self.sink_len = orig_sink_len
                self.n_sealed = orig_n_sealed
                self.hot_len = orig_hot_len
                self.offset = orig_offset
                self.row_ends = orig_row_ends
                self.row_hot_lens = orig_row_hot_lens
                self._last_seal_backup = orig_backup
                if self._sparse is not None:
                    if not had_sparse and orig_n_sealed == 0:
                        try:
                            self._sparse.close()
                        except Exception:
                            pass
                        finally:
                            self._sparse = None
                            self._set_packed((None,) * 6)
                    elif pre_u or pre_d or pre_s:
                        try:
                            _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                            self._set_packed(self._sparse.arrays())
                        except Exception:
                            pass
                raise
            finally:
                if pre_s:
                    _release_sparse_shared_pins(pre_s)
            return self.offset

        eff_sinks = self._effective_local_n_sinks()
        s_lens = [min(eff_sinks, ln) for ln in lens]
        if page_align_hot:
            q_lens: list[int] = []
            h_lens: list[int] = []
            for ln, s_i in zip(lens, s_lens):
                rem = max(0, ln - s_i)
                avail = rem - self.n_hot
                q_i = (avail // self.page_size) * self.page_size if avail >= self.page_size else 0
                q_lens.append(q_i)
                h_lens.append(rem - q_i)
        else:
            h_lens = [min(self.n_hot, max(0, ln - s_i)) for ln, s_i in zip(lens, s_lens)]
            q_lens = [ln - s_i - h_i for ln, s_i, h_i in zip(lens, s_lens, h_lens)]

        max_s = max(s_lens) if s_lens else 0
        max_q = max(q_lens) if q_lens else 0
        max_h = max(h_lens) if h_lens else 0

        # Hoist BF16 sink & hot buffer allocations BEFORE mutating metadata or mapping sparse pages.
        if max_s > 0:
            self._ensure_sink_buffer(b, h_kv, d, k.dtype)
        if max_h > 0:
            self._ensure_hot_capacity(b, h_kv, max_h, d, k.dtype)

        pre_u = []
        pre_d = []
        pre_s = []
        if max_q > 0 and self._sparse is not None and had_sparse:
            wr_slots = list(range(b))
            wr_starts = [orig_n_sealed] * b
            if not _sparse_planes_all_hit_writable_window(
                self._sparse.planes, wr_slots, wr_starts, q_lens
            ):
                pre_u, pre_d, pre_s = _snapshot_sparse_targets(
                    self._sparse.planes, wr_slots, wr_starts, q_lens, pin_shared=True
                )

        try:
            if max_s > 0:
                assert self.k_sink is not None and self.v_sink is not None
                self.k_sink[:, :, :max_s, :] = k[:, :, :max_s, :]
                self.v_sink[:, :, :max_s, :] = v[:, :, :max_s, :]
                self.sink_len = max_s

            if max_q > 0:
                # Invariant: whenever q_i > 0, ln > eff_sinks so s_i == eff_sinks identically across rows!
                k_q_src = k[:, :, eff_sinks : eff_sinks + max_q, :]
                v_q_src = v[:, :, eff_sinks : eff_sinks + max_q, :]
                self._quantize_and_append_sealed(k_q_src, v_q_src, valid_lens=q_lens)
                self._last_seal_backup = None

            if max_h > 0:
                assert self.k_hot is not None and self.v_hot is not None
                # Single vectorized gather of each slot's own hot tail `[s_i + q_i : s_i + q_i + h_i]`
                idx_rows: list[list[int]] = []
                for s_i, q_i, h_i in zip(s_lens, q_lens, h_lens):
                    start_h = s_i + q_i
                    idx_rows.append([(start_h + j) if j < h_i else 0 for j in range(max_h)])
                idx_mx = mx.array(idx_rows, dtype=mx.int32)[:, None, :, None]
                self.k_hot[:, :, :max_h, :] = mx.take_along_axis(k, idx_mx, axis=2)
                self.v_hot[:, :, :max_h, :] = mx.take_along_axis(v, idx_mx, axis=2)
                self.hot_len = max_h

            self.row_ends = lens
            self.row_hot_lens = h_lens
            self.offset = self.shared_prefix_len + (max(lens) if lens else 0)
            return self.offset
        except BaseException:
            self.sink_len = orig_sink_len
            self.n_sealed = orig_n_sealed
            self.hot_len = orig_hot_len
            self.offset = orig_offset
            self.row_ends = orig_row_ends
            self.row_hot_lens = orig_row_hot_lens
            self._last_seal_backup = orig_backup
            if self._sparse is not None:
                if not had_sparse and orig_n_sealed == 0:
                    try:
                        self._sparse.close()
                    except Exception:
                        pass
                    finally:
                        self._sparse = None
                        self._set_packed((None,) * 6)
                elif pre_u or pre_d or pre_s:
                    try:
                        _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                        self._set_packed(self._sparse.arrays())
                    except Exception:
                        pass
            raise
        finally:
            if pre_s:
                _release_sparse_shared_pins(pre_s)

    def append_ragged(
        self,
        k_step: mx.array,
        v_step: mx.array,
        *,
        active_mask: Sequence[bool] | Sequence[int] | None = None,
        valid_lengths: Sequence[int] | mx.array | None = None,
    ) -> int:
        """Append per-slot tokens (`valid_lengths[b]` or `s` on `active_mask`) to a right-padded ragged cache."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        if self.row_ends is None:
            return self.write(k_step, v_step)
        b, h_kv, s, d = map(int, k_step.shape)
        if s == 0:
            return self.offset
        if len(self.row_ends) != b:
            raise ValueError(f"row_ends length {len(self.row_ends)} does not match batch size {b}")
        if valid_lengths is not None:
            v_lens = (
                [int(x) for x in np.array(valid_lengths).tolist()]
                if isinstance(valid_lengths, mx.array)
                else [int(x) for x in valid_lengths]
            )
            if len(v_lens) != b:
                raise ValueError(f"valid_lengths length {len(v_lens)} does not match batch size {b}")
            for idx_i, vi in enumerate(v_lens):
                if vi < 0 or vi > s:
                    raise ValueError(f"valid_lengths[{idx_i}]={vi} out of bounds for step width {s}")
            if active_mask is not None:
                if len(active_mask) != b:
                    raise ValueError(f"active_mask length {len(active_mask)} does not match batch size {b}")
                v_lens = [vi if bool(act) else 0 for vi, act in zip(v_lens, active_mask)]
        else:
            active = [True] * b if active_mask is None else [bool(x) for x in active_mask]
            if len(active) != b:
                raise ValueError(f"active_mask length {len(active)} does not match batch size {b}")
            v_lens = [s if act else 0 for act in active]

        if not any(v_lens):
            return self.offset

        if not self.has_bf16_window:
            max_new = max(r + vi for r, vi in zip(self.row_ends, v_lens))
            had_sparse = self._sparse is not None
            orig_n_sealed = int(self.n_sealed)
            self._ensure_capacity(b, h_kv, max_new, d, k_step.dtype)
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            active_rows = [(i, self.row_ends[i], vi) for i, vi in enumerate(v_lens) if vi > 0]
            pre_u: list[Any] = []
            pre_d: list[Any] = []
            pre_s: list[Any] = []
            if self._sparse is not None:
                a_slots = [i for i, _, _ in active_rows]
                a_starts = [p0 for _, p0, _ in active_rows]
                a_spans = [vi for _, _, vi in active_rows]
                a_first = a_spans[0]
                eff_a_spans: int | list[int] = (
                    a_first if all(sp == a_first for sp in a_spans) else a_spans
                )
                if had_sparse and not _sparse_planes_all_hit_writable_window(
                    self._sparse.planes, a_slots, a_starts, eff_a_spans
                ):
                    pre_u, pre_d, pre_s = _snapshot_sparse_targets(
                        self._sparse.planes, a_slots, a_starts, eff_a_spans, pin_shared=True
                    )
            try:
                kw, ks, kb = mx.quantize(k_step, group_size=self.group_size, bits=self.bits)
                vw, vs, vb = mx.quantize(v_step, group_size=self.group_size, bits=self.bits)
                if self._sparse is not None:
                    self._sparse.ensure_mapped(a_slots, a_starts, eff_a_spans)
                next_row_ends = list(self.row_ends)
                next_n_sealed = orig_n_sealed
                for i, p0, vi in active_rows:
                    parts = tuple(a[i:i + 1, :, :vi, :] for a in (kw, ks, kb, vw, vs, vb))
                    self._store_packed(p0, parts, row=i, already_mapped=(self._sparse is not None))
                    next_row_ends[i] = p0 + vi
                    next_n_sealed = max(next_n_sealed, p0 + vi)
            except BaseException:
                if self._sparse is not None:
                    if not had_sparse and not orig_n_sealed:
                        try:
                            self._sparse.close()
                        except Exception:
                            pass
                        finally:
                            self._sparse = None
                            self._set_packed((None,) * 6)
                    elif pre_u or pre_d or pre_s:
                        try:
                            _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                            self._set_packed(self._sparse.arrays())
                        except Exception:
                            pass
                raise
            finally:
                if pre_s:
                    _release_sparse_shared_pins(pre_s)
            self.row_ends = next_row_ends
            self.n_sealed = next_n_sealed
            self.offset = self.shared_prefix_len + self.n_sealed
            return self.offset

        eff_sinks = self._effective_local_n_sinks()
        assert self.row_hot_lens is not None
        orig_sink_len = int(self.sink_len)
        orig_n_sealed = int(self.n_sealed)
        orig_hot_len = int(self.hot_len)
        orig_offset = int(self.offset)
        orig_row_ends = list(self.row_ends)
        orig_row_hot_lens = list(self.row_hot_lens)
        orig_backup = self._last_seal_backup
        had_sparse = self._sparse is not None

        new_ends = list(orig_row_ends)
        new_hots = list(orig_row_hot_lens)

        # Compute exact post-seal hot capacity needed (avoids over-allocating k_hot on chunked prefill)
        max_h_after = 0
        any_seal = False
        seal_rows: list[tuple[int, int, int]] = []
        for i, (ln_i, h_i, vi) in enumerate(zip(new_ends, new_hots, v_lens)):
            if vi <= 0:
                max_h_after = max(max_h_after, h_i)
                continue
            s_take = min(vi, max(0, eff_sinks - ln_i))
            rem_s = vi - s_take
            tot_u = h_i + rem_s
            avail = tot_u - self.n_hot
            if avail >= self.page_size:
                any_seal = True
                n_seal_i = (avail // self.page_size) * self.page_size
                ln_after_sink = ln_i + s_take
                q_i = ln_after_sink - min(eff_sinks, ln_after_sink) - h_i
                seal_rows.append((i, q_i, n_seal_i))
                max_h_after = max(max_h_after, tot_u - n_seal_i)
            else:
                max_h_after = max(max_h_after, tot_u)
        if eff_sinks > 0 and any(vi > 0 and ln < eff_sinks for ln, vi in zip(new_ends, v_lens)):
            self._ensure_sink_buffer(b, h_kv, d, k_step.dtype)
        if max_h_after > 0:
            self._ensure_hot_capacity(b, h_kv, max_h_after, d, k_step.dtype)

        # Fast vectorized append when all active rows are past the sink region and none overflow a page
        all_past_sink = all((vi == 0) or (ln >= eff_sinks) for ln, vi in zip(new_ends, v_lens))
        if all_past_sink and not any_seal and s == 1 and all(vi == 1 for vi in v_lens):
            assert self.k_hot is not None and self.v_hot is not None
            b_idx = mx.arange(b, dtype=mx.int32)
            h_idx = mx.array(new_hots, dtype=mx.int32)
            # Scatter [B, H_kv, 1, D] into [B, H_kv, cap, D] along (b, h_pos)
            k_hot_t = self.k_hot.transpose(0, 2, 1, 3)
            v_hot_t = self.v_hot.transpose(0, 2, 1, 3)
            k_hot_t[b_idx, h_idx] = k_step[:, :, 0, :]
            v_hot_t[b_idx, h_idx] = v_step[:, :, 0, :]
            self.k_hot = k_hot_t.transpose(0, 2, 1, 3)
            self.v_hot = v_hot_t.transpose(0, 2, 1, 3)
            self.row_ends = [ln + 1 for ln in new_ends]
            self.row_hot_lens = [h_i + 1 for h_i in new_hots]
            self.hot_len = max(self.row_hot_lens)
            self.offset = self.shared_prefix_len + max(self.row_ends)
            return self.offset

        pre_u = []
        pre_d = []
        pre_s = []
        s_slots: list[int] = []
        s_starts: list[int] = []
        eff_s_spans: int | list[int] = 0
        if seal_rows:
            max_seal = max(q_i + n_seal_i for _, q_i, n_seal_i in seal_rows)
            self._ensure_capacity(b, h_kv, max_seal, d, k_step.dtype)
            if self._sparse is not None:
                s_slots = [i for i, _, _ in seal_rows]
                s_starts = [q_i for _, q_i, _ in seal_rows]
                s_spans = [n_seal_i for _, _, n_seal_i in seal_rows]
                s_first = s_spans[0]
                eff_s_spans = s_first if all(sp == s_first for sp in s_spans) else s_spans
                if had_sparse and not _sparse_planes_all_hit_writable_window(
                    self._sparse.planes, s_slots, s_starts, eff_s_spans
                ):
                    pre_u, pre_d, pre_s = _snapshot_sparse_targets(
                        self._sparse.planes, s_slots, s_starts, eff_s_spans, pin_shared=True
                    )

        hot_backups: list[tuple[int, int, mx.array, mx.array]] = []
        next_sink_len = orig_sink_len
        next_n_sealed = orig_n_sealed
        try:
            if seal_rows and self._sparse is not None:
                self._sparse.ensure_mapped(s_slots, s_starts, eff_s_spans)
            for i in range(b):
                rem_s = v_lens[i]
                if rem_s <= 0:
                    continue
                ki = k_step[i : i + 1, :, :rem_s, :]
                vi = v_step[i : i + 1, :, :rem_s, :]
                ln_i = new_ends[i]
                if ln_i < eff_sinks:
                    take = min(rem_s, eff_sinks - ln_i)
                    assert self.k_sink is not None and self.v_sink is not None
                    self.k_sink[i : i + 1, :, ln_i : ln_i + take, :] = ki[:, :, :take, :]
                    self.v_sink[i : i + 1, :, ln_i : ln_i + take, :] = vi[:, :, :take, :]
                    ln_i += take
                    next_sink_len = max(next_sink_len, ln_i)
                    rem_s -= take
                    if rem_s == 0:
                        new_ends[i] = ln_i
                        continue
                    ki = ki[:, :, take:, :]
                    vi = vi[:, :, take:, :]

                h_i = new_hots[i]
                tot_u = h_i + rem_s
                avail = tot_u - self.n_hot
                n_seal_i = (avail // self.page_size) * self.page_size if avail >= self.page_size else 0
                assert self.k_hot is not None and self.v_hot is not None
                if n_seal_i == 0:
                    self.k_hot[i : i + 1, :, h_i:tot_u, :] = ki
                    self.v_hot[i : i + 1, :, h_i:tot_u, :] = vi
                    new_hots[i] = tot_u
                else:
                    u_k = mx.concatenate([self.k_hot[i : i + 1, :, :h_i, :], ki], axis=2) if h_i > 0 else ki
                    u_v = mx.concatenate([self.v_hot[i : i + 1, :, :h_i, :], vi], axis=2) if h_i > 0 else vi
                    q_i = ln_i - min(eff_sinks, ln_i) - h_i
                    assert self.k_w is not None and self.k_s is not None and self.k_b is not None
                    assert self.v_w is not None and self.v_s is not None and self.v_b is not None
                    kw, ks, kb = mx.quantize(u_k[:, :, :n_seal_i, :], group_size=self.group_size, bits=self.bits)
                    vw, vs, vb = mx.quantize(u_v[:, :, :n_seal_i, :], group_size=self.group_size, bits=self.bits)
                    self._store_packed(
                        q_i, (kw, ks, kb, vw, vs, vb), row=i, already_mapped=(self._sparse is not None)
                    )
                    next_n_sealed = max(next_n_sealed, q_i + n_seal_i)
                    rem_h = tot_u - n_seal_i
                    if rem_h > 0:
                        if h_i > 0:
                            hot_backups.append((i, h_i, u_k[:, :, :h_i, :], u_v[:, :, :h_i, :]))
                        self.k_hot[i : i + 1, :, :rem_h, :] = u_k[:, :, n_seal_i:, :]
                        self.v_hot[i : i + 1, :, :rem_h, :] = u_v[:, :, n_seal_i:, :]
                    new_hots[i] = rem_h
                new_ends[i] = ln_i + rem_s
        except BaseException:
            try:
                if hot_backups and self.k_hot is not None and self.v_hot is not None:
                    for row_i, h_len_i, hk_prev, hv_prev in hot_backups:
                        self.k_hot[row_i : row_i + 1, :, :h_len_i, :] = hk_prev
                        self.v_hot[row_i : row_i + 1, :, :h_len_i, :] = hv_prev
            finally:
                self.sink_len = orig_sink_len
                self.n_sealed = orig_n_sealed
                self.hot_len = orig_hot_len
                self.offset = orig_offset
                self.row_ends = orig_row_ends
                self.row_hot_lens = orig_row_hot_lens
                self._last_seal_backup = orig_backup
                if self._sparse is not None:
                    if not had_sparse and orig_n_sealed == 0:
                        try:
                            self._sparse.close()
                        except Exception:
                            pass
                        finally:
                            self._sparse = None
                            self._set_packed((None,) * 6)
                    elif pre_u or pre_d or pre_s:
                        try:
                            _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                            self._set_packed(self._sparse.arrays())
                        except Exception:
                            pass
            raise
        finally:
            if pre_s:
                _release_sparse_shared_pins(pre_s)

        self.sink_len = next_sink_len
        self.n_sealed = next_n_sealed
        self.row_ends = new_ends
        self.row_hot_lens = new_hots
        self.hot_len = max(new_hots) if new_hots else 0
        self.offset = self.shared_prefix_len + (max(new_ends) if new_ends else 0)
        self._last_seal_backup = None
        return self.offset

    def append_cached_quantized(
        self,
        kw: mx.array,
        ks: mx.array,
        kb: mx.array,
        vw: mx.array,
        vs: mx.array,
        vb: mx.array,
    ) -> None:
        """Append pre-quantized `(kw, ks, kb, vw, vs, vb)` slices directly (`0` double-quantization)."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        b, h_kv, s, pack_d = kw.shape
        if s == 0:
            return
        if not self.has_bf16_window:
            d = (pack_d * 32) // self.bits
            needed = self.suffix_offset + s
            prev = self._ensure_capacity(b, h_kv, needed, d, ks.dtype)
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            self._store_packed(prev, (kw, ks, kb, vw, vs, vb))
            self.n_sealed = needed
            self.offset = self.shared_prefix_len + needed
            return

        # Backwards-compatible legacy restore into a windowed cache
        if self.sink_len < self.n_sinks:
            take = min(s, self.n_sinks - self.sink_len)
            k_dq = mx.dequantize(
                kw[:, :, :take, :],
                ks[:, :, :take, :],
                kb[:, :, :take, :],
                group_size=self.group_size,
                bits=self.bits,
                dtype=ks.dtype,
            )
            v_dq = mx.dequantize(
                vw[:, :, :take, :],
                vs[:, :, :take, :],
                vb[:, :, :take, :],
                group_size=self.group_size,
                bits=self.bits,
                dtype=vs.dtype,
            )
            self.write(k_dq, v_dq)
            if take == s:
                return
            kw, ks, kb = kw[:, :, take:, :], ks[:, :, take:, :], kb[:, :, take:, :]
            vw, vs, vb = vw[:, :, take:, :], vs[:, :, take:, :], vb[:, :, take:, :]

        if self.hot_len > 0:
            assert self.k_hot is not None and self.v_hot is not None
            hk = mx.contiguous(self.k_hot[:, :, : self.hot_len, :])
            hv = mx.contiguous(self.v_hot[:, :, : self.hot_len, :])
            self.hot_len = 0
            self._quantize_and_append_sealed(hk, hv)
        self._append_sealed_raw(kw, ks, kb, vw, vs, vb)
        self._last_seal_backup = None

    def slice_quantized(
        self, start: int, end: int
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Extract contiguous packed slice `[start:end]` for legacy callers."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        s0, s1 = int(start), int(end)
        if not self.has_bf16_window:
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            return (
                mx.contiguous(self.k_w[:, :, s0:s1, :]),
                mx.contiguous(self.k_s[:, :, s0:s1, :]),
                mx.contiguous(self.k_b[:, :, s0:s1, :]),
                mx.contiguous(self.v_w[:, :, s0:s1, :]),
                mx.contiguous(self.v_s[:, :, s0:s1, :]),
                mx.contiguous(self.v_b[:, :, s0:s1, :]),
            )

        kw_p: list[mx.array] = []
        ks_p: list[mx.array] = []
        kb_p: list[mx.array] = []
        vw_p: list[mx.array] = []
        vs_p: list[mx.array] = []
        vb_p: list[mx.array] = []

        a0, a1 = max(s0, 0), min(s1, self.sink_len)
        if a1 > a0:
            assert self.k_sink is not None and self.v_sink is not None
            kw, ks, kb = mx.quantize(self.k_sink[:, :, a0:a1, :], group_size=self.group_size, bits=self.bits)
            vw, vs, vb = mx.quantize(self.v_sink[:, :, a0:a1, :], group_size=self.group_size, bits=self.bits)
            kw_p.append(kw)
            ks_p.append(ks)
            kb_p.append(kb)
            vw_p.append(vw)
            vs_p.append(vs)
            vb_p.append(vb)

        b0, b1 = max(s0, self.sink_len), min(s1, self.sealed_end)
        if b1 > b0:
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            q0, q1 = b0 - self.sink_len, b1 - self.sink_len
            kw_p.append(self.k_w[:, :, q0:q1, :])
            ks_p.append(self.k_s[:, :, q0:q1, :])
            kb_p.append(self.k_b[:, :, q0:q1, :])
            vw_p.append(self.v_w[:, :, q0:q1, :])
            vs_p.append(self.v_s[:, :, q0:q1, :])
            vb_p.append(self.v_b[:, :, q0:q1, :])

        c0, c1 = max(s0, self.sealed_end), min(s1, self.offset)
        if c1 > c0:
            assert self.k_hot is not None and self.v_hot is not None
            h0, h1 = c0 - self.sealed_end, c1 - self.sealed_end
            kw, ks, kb = mx.quantize(self.k_hot[:, :, h0:h1, :], group_size=self.group_size, bits=self.bits)
            vw, vs, vb = mx.quantize(self.v_hot[:, :, h0:h1, :], group_size=self.group_size, bits=self.bits)
            kw_p.append(kw)
            ks_p.append(ks)
            kb_p.append(kb)
            vw_p.append(vw)
            vs_p.append(vs)
            vb_p.append(vb)

        if len(kw_p) == 1:
            return (
                mx.contiguous(kw_p[0]),
                mx.contiguous(ks_p[0]),
                mx.contiguous(kb_p[0]),
                mx.contiguous(vw_p[0]),
                mx.contiguous(vs_p[0]),
                mx.contiguous(vb_p[0]),
            )
        return (
            mx.contiguous(mx.concatenate(kw_p, axis=2)),
            mx.contiguous(mx.concatenate(ks_p, axis=2)),
            mx.contiguous(mx.concatenate(kb_p, axis=2)),
            mx.contiguous(mx.concatenate(vw_p, axis=2)),
            mx.contiguous(mx.concatenate(vs_p, axis=2)),
            mx.contiguous(mx.concatenate(vb_p, axis=2)),
        )

    def extract_window_payload(self, start: int, end: int) -> tuple[Any, ...]:
        """Extract exact `[start:end]` payload preserving BF16 sink/hot & packed sealed segments (`0.0` drift).

        All metadata elements are `bytes` so `PrefixTree.payload_nbytes` measures exact footprint cleanly.
        """
        if self._defer_seal:
            self.seal_deferred_prefill()
        s0, s1 = int(start), int(end)
        if s0 < 0 or s1 < s0 or s1 > self.offset:
            raise ValueError(f"Invalid slice [{s0}:{s1}] for offset {self.offset}")
        segments: list[tuple[Any, ...]] = []
        to_eval: list[mx.array] = []

        a0, a1 = max(s0, 0), min(s1, self.sink_len)
        if a1 > a0:
            assert self.k_sink is not None and self.v_sink is not None
            ks_seg = mx.contiguous(self.k_sink[:, :, a0:a1, :])
            vs_seg = mx.contiguous(self.v_sink[:, :, a0:a1, :])
            segments.append((b"bf16", ks_seg, vs_seg))
            to_eval.extend([ks_seg, vs_seg])

        b0, b1 = max(s0, self.sink_len), min(s1, self.sealed_end)
        if b1 > b0:
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            q0, q1 = b0 - self.sink_len, b1 - self.sink_len
            kw = mx.contiguous(self.k_w[:, :, q0:q1, :])
            ks = mx.contiguous(self.k_s[:, :, q0:q1, :])
            kb = mx.contiguous(self.k_b[:, :, q0:q1, :])
            vw = mx.contiguous(self.v_w[:, :, q0:q1, :])
            vs = mx.contiguous(self.v_s[:, :, q0:q1, :])
            vb = mx.contiguous(self.v_b[:, :, q0:q1, :])
            segments.append((b"quant", kw, ks, kb, vw, vs, vb))
            to_eval.extend([kw, ks, kb, vw, vs, vb])

        c0, c1 = max(s0, self.sealed_end), min(s1, self.offset)
        if c1 > c0:
            assert self.k_hot is not None and self.v_hot is not None
            h0, h1 = c0 - self.sealed_end, c1 - self.sealed_end
            kh_seg = mx.contiguous(self.k_hot[:, :, h0:h1, :])
            vh_seg = mx.contiguous(self.v_hot[:, :, h0:h1, :])
            segments.append((b"bf16", kh_seg, vh_seg))
            to_eval.extend([kh_seg, vh_seg])

        if to_eval:
            mx.eval(*to_eval)  # guard: allow-eval
        return (b"kv_win_v1", self._window_signature_bytes(), tuple(segments))

    def append_window_payloads(self, payloads: Sequence[tuple[Any, ...]], *, repeat_batch: int = 1) -> None:
        """Restore `extract_window_payload` chunks with `0` double-quantization and `0` premature sealing."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        b_rep = max(1, int(repeat_batch))
        eff_sinks = self._effective_local_n_sinks()
        for pl in payloads:
            if not (isinstance(pl, tuple) and len(pl) == 3 and pl[0] == b"kv_win_v1"):
                raise ValueError("Unsupported windowed KV payload format")
            _, src_bits, src_gs, _, _, _, src_quarot = self._parse_window_signature_bytes(pl[1])
            segments = pl[2]
            same_quant = (
                src_bits == self.bits
                and src_gs == self.group_size
                and src_quarot == self.use_quarot
            )
            for seg in segments:
                kind = seg[0]
                if kind == b"bf16":
                    _, k_seg, v_seg = seg
                    if b_rep > 1:
                        k_seg = mx.repeat(k_seg, b_rep, axis=0)
                        v_seg = mx.repeat(v_seg, b_rep, axis=0)
                    if src_quarot != self.use_quarot:
                        bank = get_hadamard_bank(int(k_seg.shape[-1]))
                        k_seg = bank.transform(k_seg, inverse=src_quarot)
                        v_seg = bank.transform(v_seg, inverse=src_quarot)
                    self.write(k_seg, v_seg)
                elif kind == b"quant":
                    _, kw, ks, kb, vw, vs, vb = seg
                    if b_rep > 1:
                        kw = mx.repeat(kw, b_rep, axis=0)
                        ks = mx.repeat(ks, b_rep, axis=0)
                        kb = mx.repeat(kb, b_rep, axis=0)
                        vw = mx.repeat(vw, b_rep, axis=0)
                        vs = mx.repeat(vs, b_rep, axis=0)
                        vb = mx.repeat(vb, b_rep, axis=0)
                    if same_quant:
                        # Handle cross-sink restore (e.g. Sink4 payload -> Sink8 cache): only dequantize
                        # the few tokens needed to finish filling `eff_sinks`, keeping the rest zero-re-quant.
                        if self.sink_len < eff_sinks:
                            q_seg_len = int(kw.shape[2])
                            need_s = min(q_seg_len, eff_sinks - self.sink_len)
                            k_head = mx.dequantize(
                                kw[:, :, :need_s, :],
                                ks[:, :, :need_s, :],
                                kb[:, :, :need_s, :],
                                group_size=src_gs,
                                bits=src_bits,
                                dtype=ks.dtype,
                            )
                            v_head = mx.dequantize(
                                vw[:, :, :need_s, :],
                                vs[:, :, :need_s, :],
                                vb[:, :, :need_s, :],
                                group_size=src_gs,
                                bits=src_bits,
                                dtype=vs.dtype,
                            )
                            self.write(k_head, v_head)
                            if need_s == q_seg_len:
                                continue
                            kw, ks, kb = kw[:, :, need_s:, :], ks[:, :, need_s:, :], kb[:, :, need_s:, :]
                            vw, vs, vb = vw[:, :, need_s:, :], vs[:, :, need_s:, :], vb[:, :, need_s:, :]
                        if self.hot_len > 0:
                            assert self.k_hot is not None and self.v_hot is not None
                            hk = mx.contiguous(self.k_hot[:, :, : self.hot_len, :])
                            hv = mx.contiguous(self.v_hot[:, :, : self.hot_len, :])
                            self.hot_len = 0
                            self._quantize_and_append_sealed(hk, hv)
                        self._append_sealed_raw(kw, ks, kb, vw, vs, vb)
                        self._last_seal_backup = None
                    else:
                        k_dq = mx.dequantize(kw, ks, kb, group_size=src_gs, bits=src_bits, dtype=ks.dtype)
                        v_dq = mx.dequantize(vw, vs, vb, group_size=src_gs, bits=src_bits, dtype=vs.dtype)
                        if src_quarot != self.use_quarot:
                            bank = get_hadamard_bank(int(k_dq.shape[-1]))
                            k_dq = bank.transform(k_dq, inverse=src_quarot)
                            v_dq = bank.transform(v_dq, inverse=src_quarot)
                        self.write(k_dq, v_dq)
                else:
                    raise ValueError(f"Unknown windowed KV segment kind {kind!r}")

    def compact_rows(self, idx_mx: mx.array) -> list[mx.array]:
        """Compact batch axis=0 across local sink, sealed quantized, hot tail, ragged lengths, and backup buffers."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        to_eval: list[mx.array] = []
        attrs = ("k_sink", "v_sink", "k_hot", "v_hot")
        if self._sparse is not None:
            old = self._sparse
            self._sparse = old.compact(idx_mx)
            self._set_packed(self._sparse.arrays())
            to_eval.extend(self._sparse.arrays())
            old.close()
        else:
            attrs += ("k_w", "k_s", "k_b", "v_w", "v_s", "v_b")
        for attr in attrs:
            arr = getattr(self, attr, None)
            if isinstance(arr, mx.array):
                sliced = mx.take(arr, idx_mx, axis=0)
                setattr(self, attr, sliced)
                to_eval.append(sliced)
        if self._last_seal_backup is not None:
            b0, b1, bk_k, bk_v = self._last_seal_backup
            nk = mx.take(bk_k, idx_mx, axis=0)
            nv = mx.take(bk_v, idx_mx, axis=0)
            self._last_seal_backup = (b0, b1, nk, nv)
            to_eval.extend([nk, nv])
        if self.row_ends is not None:
            keep_idx = [int(x) for x in np.array(idx_mx).tolist()]
            self.row_ends = [self.row_ends[i] for i in keep_idx]
            if self.row_hot_lens is not None:
                self.row_hot_lens = [self.row_hot_lens[i] for i in keep_idx]
        return to_eval

    def _fetch_local_dequantized_rows(
        self,
        start_b: int | None,
        end_b: int | None,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array | None, mx.array | None]:
        bsl = slice(start_b, end_b)
        if not self.has_bf16_window:
            needed = self.n_sealed if self._defer_seal else self.suffix_offset
            if needed <= 0:
                return None, None
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            k_out = mx.dequantize(
                self.k_w[bsl, :, :needed, :],
                self.k_s[bsl, :, :needed, :],
                self.k_b[bsl, :, :needed, :],
                group_size=self.group_size,
                bits=self.bits,
                dtype=out_dtype,
            )
            v_out = mx.dequantize(
                self.v_w[bsl, :, :needed, :],
                self.v_s[bsl, :, :needed, :],
                self.v_b[bsl, :, :needed, :],
                group_size=self.group_size,
                bits=self.bits,
                dtype=out_dtype,
            )
            return k_out, v_out

        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        if self.sink_len > 0:
            assert self.k_sink is not None and self.v_sink is not None
            k_parts.append(self.k_sink[bsl, :, : self.sink_len, :].astype(out_dtype))
            v_parts.append(self.v_sink[bsl, :, : self.sink_len, :].astype(out_dtype))
        if self.n_sealed > 0:
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            k_parts.append(
                mx.dequantize(
                    self.k_w[bsl, :, : self.n_sealed, :],
                    self.k_s[bsl, :, : self.n_sealed, :],
                    self.k_b[bsl, :, : self.n_sealed, :],
                    group_size=self.group_size,
                    bits=self.bits,
                    dtype=out_dtype,
                )
            )
            v_parts.append(
                mx.dequantize(
                    self.v_w[bsl, :, : self.n_sealed, :],
                    self.v_s[bsl, :, : self.n_sealed, :],
                    self.v_b[bsl, :, : self.n_sealed, :],
                    group_size=self.group_size,
                    bits=self.bits,
                    dtype=out_dtype,
                )
            )
        if self.hot_len > 0:
            assert self.k_hot is not None and self.v_hot is not None
            k_parts.append(self.k_hot[bsl, :, : self.hot_len, :].astype(out_dtype))
            v_parts.append(self.v_hot[bsl, :, : self.hot_len, :].astype(out_dtype))
        if not k_parts:
            return None, None
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return mx.concatenate(k_parts, axis=2), mx.concatenate(v_parts, axis=2)

    def fetch_dequantized_rows(
        self,
        start_b: int,
        end_b: int,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        """Dequantize batch slice `[start_b:end_b]` (including broadcast shared prefix if attached)."""
        if self._defer_seal and self._defer_k is not None and self._defer_v is not None:
            tot = self._defer_base_offset + self._defer_new_len
            k_sl = self._defer_k[start_b:end_b, :, :tot, :]
            v_sl = self._defer_v[start_b:end_b, :, :tot, :]
            return (
                k_sl if k_sl.dtype == out_dtype else k_sl.astype(out_dtype),
                v_sl if v_sl.dtype == out_dtype else v_sl.astype(out_dtype),
            )
        k_loc, v_loc = self._fetch_local_dequantized_rows(start_b, end_b, out_dtype=out_dtype)
        if self._shared_prefix is None or self._shared_prefix.offset == 0:
            assert k_loc is not None and v_loc is not None
            return k_loc, v_loc
        k_pre, v_pre = self._shared_prefix.fetch_dequantized(out_dtype=out_dtype)
        b_slice = int(end_b) - int(start_b)
        if b_slice > 1:
            k_pre = mx.broadcast_to(k_pre, (b_slice, int(k_pre.shape[1]), int(k_pre.shape[2]), int(k_pre.shape[3])))
            v_pre = mx.broadcast_to(v_pre, (b_slice, int(v_pre.shape[1]), int(v_pre.shape[2]), int(v_pre.shape[3])))
        if k_loc is None or v_loc is None:
            return k_pre, v_pre
        return mx.concatenate([k_pre, k_loc], axis=2), mx.concatenate([v_pre, v_loc], axis=2)

    def fetch_dequantized_row(self, row_idx: int, out_dtype: mx.Dtype = mx.bfloat16) -> tuple[mx.array, mx.array]:
        """Fetch exact dequantized logical tokens `[1, H_kv, row_len, D]` for a single batch row (ragged-aware)."""
        i = int(row_idx)
        if self._defer_seal and self._defer_k is not None and self._defer_v is not None:
            tot = self._defer_base_offset + self._defer_new_len
            k_sl = self._defer_k[i : i + 1, :, :tot, :]
            v_sl = self._defer_v[i : i + 1, :, :tot, :]
            return (
                k_sl if k_sl.dtype == out_dtype else k_sl.astype(out_dtype),
                v_sl if v_sl.dtype == out_dtype else v_sl.astype(out_dtype),
            )
        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        if self._shared_prefix is not None and self._shared_prefix.offset > 0:
            kp, vp = self._shared_prefix.fetch_dequantized(out_dtype=out_dtype)
            k_parts.append(kp)
            v_parts.append(vp)
        if self.row_ends is None:
            kl, vl = self._fetch_local_dequantized_rows(i, i + 1, out_dtype=out_dtype)
            if kl is not None and vl is not None:
                k_parts.append(kl)
                v_parts.append(vl)
        else:
            ln = int(self.row_ends[i])
            if not self.has_bf16_window:
                if ln > 0:
                    assert self.k_w is not None and self.k_s is not None and self.k_b is not None
                    assert self.v_w is not None and self.v_s is not None and self.v_b is not None
                    k_parts.append(
                        mx.dequantize(
                            self.k_w[i : i + 1, :, :ln, :],
                            self.k_s[i : i + 1, :, :ln, :],
                            self.k_b[i : i + 1, :, :ln, :],
                            group_size=self.group_size,
                            bits=self.bits,
                            dtype=out_dtype,
                        )
                    )
                    v_parts.append(
                        mx.dequantize(
                            self.v_w[i : i + 1, :, :ln, :],
                            self.v_s[i : i + 1, :, :ln, :],
                            self.v_b[i : i + 1, :, :ln, :],
                            group_size=self.group_size,
                            bits=self.bits,
                            dtype=out_dtype,
                        )
                    )
            else:
                s_i = min(self.sink_len, ln)
                h_raw = self.hot_len if self.row_hot_lens is None else int(self.row_hot_lens[i])
                h_i = min(self.hot_len, h_raw, max(0, ln - s_i))
                q_i = min(self.n_sealed, max(0, ln - s_i - h_i))
                if s_i > 0:
                    assert self.k_sink is not None and self.v_sink is not None
                    k_parts.append(self.k_sink[i : i + 1, :, :s_i, :].astype(out_dtype))
                    v_parts.append(self.v_sink[i : i + 1, :, :s_i, :].astype(out_dtype))
                if q_i > 0:
                    assert self.k_w is not None and self.k_s is not None and self.k_b is not None
                    assert self.v_w is not None and self.v_s is not None and self.v_b is not None
                    k_parts.append(
                        mx.dequantize(
                            self.k_w[i : i + 1, :, :q_i, :],
                            self.k_s[i : i + 1, :, :q_i, :],
                            self.k_b[i : i + 1, :, :q_i, :],
                            group_size=self.group_size,
                            bits=self.bits,
                            dtype=out_dtype,
                        )
                    )
                    v_parts.append(
                        mx.dequantize(
                            self.v_w[i : i + 1, :, :q_i, :],
                            self.v_s[i : i + 1, :, :q_i, :],
                            self.v_b[i : i + 1, :, :q_i, :],
                            group_size=self.group_size,
                            bits=self.bits,
                            dtype=out_dtype,
                        )
                    )
                if h_i > 0:
                    assert self.k_hot is not None and self.v_hot is not None
                    k_parts.append(self.k_hot[i : i + 1, :, :h_i, :].astype(out_dtype))
                    v_parts.append(self.v_hot[i : i + 1, :, :h_i, :].astype(out_dtype))
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return mx.concatenate(k_parts, axis=2), mx.concatenate(v_parts, axis=2)

    def fetch_dequantized(self, out_dtype: mx.Dtype = mx.bfloat16) -> tuple[mx.array, mx.array]:
        if self._defer_seal and self._defer_k is not None and self._defer_v is not None:
            tot = self._defer_base_offset + self._defer_new_len
            k_sl = self._defer_k[:, :, :tot, :]
            v_sl = self._defer_v[:, :, :tot, :]
            return (
                k_sl if k_sl.dtype == out_dtype else k_sl.astype(out_dtype),
                v_sl if v_sl.dtype == out_dtype else v_sl.astype(out_dtype),
            )
        k_loc, v_loc = self._fetch_local_dequantized_rows(None, None, out_dtype=out_dtype)
        if self._shared_prefix is None or self._shared_prefix.offset == 0:
            assert k_loc is not None and v_loc is not None
            return k_loc, v_loc
        k_pre, v_pre = self._shared_prefix.fetch_dequantized(out_dtype=out_dtype)
        if k_loc is None or v_loc is None:
            return k_pre, v_pre
        b = int(k_loc.shape[0])
        if b > 1:
            k_pre = mx.broadcast_to(k_pre, (b, int(k_pre.shape[1]), int(k_pre.shape[2]), int(k_pre.shape[3])))
            v_pre = mx.broadcast_to(v_pre, (b, int(v_pre.shape[1]), int(v_pre.shape[2]), int(v_pre.shape[3])))
        return mx.concatenate([k_pre, k_loc], axis=2), mx.concatenate([v_pre, v_loc], axis=2)

    def _local_fused_parts(
        self,
    ) -> tuple[
        tuple[mx.array, mx.array, mx.array] | None,
        tuple[mx.array, mx.array, mx.array] | None,
        mx.array | None,
        mx.array | None,
        mx.array | None,
        mx.array | None,
    ]:
        if self.has_bf16_window:
            n_s = self.n_sealed
            q_k = (
                (self.k_w[:, :, :n_s, :], self.k_s[:, :, :n_s, :], self.k_b[:, :, :n_s, :])
                if (n_s > 0 and self.k_w is not None and self.k_s is not None and self.k_b is not None)
                else None
            )
            q_v = (
                (self.v_w[:, :, :n_s, :], self.v_s[:, :, :n_s, :], self.v_b[:, :, :n_s, :])
                if (n_s > 0 and self.v_w is not None and self.v_s is not None and self.v_b is not None)
                else None
            )
            k_sk = self.k_sink[:, :, : self.sink_len, :] if (self.sink_len > 0 and self.k_sink is not None) else None
            v_sk = self.v_sink[:, :, : self.sink_len, :] if (self.sink_len > 0 and self.v_sink is not None) else None
            k_ht = self.k_hot[:, :, : self.hot_len, :] if (self.hot_len > 0 and self.k_hot is not None) else None
            v_ht = self.v_hot[:, :, : self.hot_len, :] if (self.hot_len > 0 and self.v_hot is not None) else None
            return q_k, q_v, k_sk, v_sk, k_ht, v_ht
        n_s = self.suffix_offset
        if n_s <= 0 or self.k_w is None or self.k_s is None or self.k_b is None:
            return None, None, None, None, None, None
        assert self.v_w is not None and self.v_s is not None and self.v_b is not None
        return (
            (self.k_w[:, :, :n_s, :], self.k_s[:, :, :n_s, :], self.k_b[:, :, :n_s, :]),
            (self.v_w[:, :, :n_s, :], self.v_s[:, :, :n_s, :], self.v_b[:, :, :n_s, :]),
            None,
            None,
            None,
            None,
        )

    def attend(
        self,
        q: mx.array,
        k_new: mx.array,
        v_new: mx.array,
        *,
        scale: float,
        mask: str | mx.array | None = "causal",
        use_apple10_force_fused: bool = False,
        seq_lens: mx.array | Sequence[int] | None = None,
        row_starts: mx.array | Sequence[int] | None = None,
        row_ends: mx.array | Sequence[int] | None = None,
        row_hot_lens: mx.array | Sequence[int] | None = None,
        active_mask: Sequence[bool] | Sequence[int] | None = None,
        valid_lengths: mx.array | Sequence[int] | None = None,
        sinks: mx.array | None = None,
    ) -> mx.array:
        """Write `(k_new, v_new)` and execute fused FlashDecoding for `s_len <= max_fused_q_len` else NAX Flash SDPA.

        On prefill (`s_len > max_fused_q_len`), enforces the `fs-iw0g` batch-and-length-gated (`B * needed >= 8192`
        or `>= 32 MiB` transient BF16 dequant) per-layer materialization & batch-chunking guard so multi-layer
        graphs never stack gigabytes of transient BF16 `(k_dq, v_dq)` scratch.
        """
        if seq_lens is not None and row_ends is not None:
            raise ValueError("Pass either seq_lens or row_ends, not both")
        b, _, s_len, d = map(int, q.shape)
        h_kv = int(k_new.shape[1])
        if self._defer_seal:
            if (
                self.row_ends is not None
                or seq_lens is not None
                or row_starts is not None
                or row_ends is not None
                or row_hot_lens is not None
                or active_mask is not None
                or valid_lengths is not None
            ):
                self.seal_deferred_prefill()
            else:
                if s_len == 0:
                    return mx.zeros_like(q)
                needed = self.write(k_new, v_new)
                eff_mask_d: str | mx.array | None = (
                    None if (s_len == 1 and isinstance(mask, str) and mask == "causal") else mask
                )
                assert self._defer_k is not None and self._defer_v is not None
                k_all = self._defer_k[:, :, :needed, :]
                v_all = self._defer_v[:, :, :needed, :]
                if k_all.dtype != q.dtype:
                    k_all = k_all.astype(q.dtype)
                if v_all.dtype != q.dtype:
                    v_all = v_all.astype(q.dtype)
                dev_d = mx.default_device()
                gqa_d = max(1, int(q.shape[1]) // max(1, h_kv))
                return _sdpa_prefill_maybe_qtiled(
                    q,
                    k_all,
                    v_all,
                    scale=scale,
                    mask=eff_mask_d,
                    force_fused_d256=should_force_fused_d256_sdpa(
                        s_len,
                        gqa_d,
                        d,
                        device_gen=bool(use_apple10_force_fused),
                        dtype=q.dtype,
                        is_gpu=(getattr(dev_d, "type", dev_d) == mx.DeviceType.gpu),
                    ),
                    sinks=sinks,
                )
        use_ragged_vlen = valid_lengths is not None and (
            self.row_ends is not None or not isinstance(mask, mx.array)
        )
        v_lens_list: list[int] | None = None
        if use_ragged_vlen:
            assert valid_lengths is not None
            v_lens_list = (
                [int(x) for x in np.array(valid_lengths).tolist()]  # guard: allow-sync
                if isinstance(valid_lengths, mx.array)
                else [int(x) for x in valid_lengths]
            )
            if len(v_lens_list) != b:
                raise ValueError(f"valid_lengths length {len(v_lens_list)} does not match batch size {b}")
        if self.row_ends is not None:
            needed = self.append_ragged(
                k_new, v_new, active_mask=active_mask, valid_lengths=v_lens_list
            )
        elif v_lens_list is not None and any(vi != s_len for vi in v_lens_list):
            if self.suffix_offset == 0:
                needed = self.write_ragged(k_new, v_new, v_lens_list, page_align_hot=True)
            else:
                prev_seal_backup = self._last_seal_backup
                prev_row_ends = self.row_ends
                prev_row_hot_lens = self.row_hot_lens
                self._last_seal_backup = None
                self.row_ends = [self.suffix_offset] * b
                self.row_hot_lens = [self.hot_len] * b if self.has_bf16_window else None
                try:
                    needed = self.append_ragged(
                        k_new, v_new, active_mask=active_mask, valid_lengths=v_lens_list
                    )
                except BaseException:
                    self._last_seal_backup = prev_seal_backup
                    self.row_ends = prev_row_ends
                    self.row_hot_lens = prev_row_hot_lens
                    raise
        else:
            needed = self.write(k_new, v_new)
        eff_mask: str | mx.array | None = None if (s_len == 1 and mask == "causal") else mask
        eff_row_q_lens: Sequence[int] | None = None
        if s_len > 1:
            if v_lens_list is not None and any(vi != s_len for vi in v_lens_list):
                eff_row_q_lens = v_lens_list
            elif self.row_ends is not None and active_mask is not None and not all(bool(a) for a in active_mask):
                eff_row_q_lens = [s_len if bool(a) else 0 for a in active_mask]

        if s_len <= self.max_fused_q_len:
            if self._shared_prefix is not None and self._shared_prefix.offset > 0:
                pre_q_k, pre_q_v, pre_k_sk, pre_v_sk, pre_k_ht, pre_v_ht = self._shared_prefix._local_fused_parts()
                suf_q_k, suf_q_v, suf_k_sk, suf_v_sk, suf_k_ht, suf_v_ht = self._local_fused_parts()
                pre_len = self.shared_prefix_len
                eff_pre_starts: mx.array | Sequence[int] | None = None
                eff_suf_starts: mx.array | Sequence[int] | None = None
                if row_starts is not None:
                    if isinstance(row_starts, mx.array):
                        rs_i32 = row_starts.astype(mx.int32)
                        eff_pre_starts = mx.clip(rs_i32, 0, pre_len)
                        eff_suf_starts = mx.maximum(rs_i32 - pre_len, 0)
                    else:
                        eff_pre_starts = [max(0, min(int(x), pre_len)) for x in row_starts]
                        eff_suf_starts = [max(0, int(x) - pre_len) for x in row_starts]
                eff_pre_ends: mx.array | Sequence[int] | None = None
                eff_suf_ends: mx.array | Sequence[int] | None
                if seq_lens is not None or row_ends is not None:
                    raw_e = seq_lens if seq_lens is not None else row_ends
                    if isinstance(raw_e, mx.array):
                        re_i32 = raw_e.astype(mx.int32)
                        eff_pre_ends = mx.clip(re_i32, 0, pre_len)
                        eff_suf_ends = mx.maximum(re_i32 - pre_len, 0)
                    else:
                        assert raw_e is not None
                        re_list = [int(x) for x in raw_e]
                        if any(x < pre_len for x in re_list):
                            eff_pre_ends = [max(0, min(x, pre_len)) for x in re_list]
                        eff_suf_ends = [max(0, x - pre_len) for x in re_list]
                else:
                    eff_suf_ends = self.row_ends
                eff_suf_hot = row_hot_lens if row_hot_lens is not None else self.row_hot_lens
                return fused_quantized_sdpa_shared_prefix(
                    q,
                    pre_q_k,
                    pre_q_v,
                    suf_q_k,
                    suf_q_v,
                    scale=scale,
                    mask=eff_mask,
                    k_bits=self.bits,
                    k_group_size=self.group_size,
                    v_bits=self.bits,
                    v_group_size=self.group_size,
                    shared_k_sink_bf16=pre_k_sk,
                    shared_v_sink_bf16=pre_v_sk,
                    shared_k_hot_bf16=pre_k_ht,
                    shared_v_hot_bf16=pre_v_ht,
                    suffix_k_sink_bf16=suf_k_sk,
                    suffix_v_sink_bf16=suf_v_sk,
                    suffix_k_hot_bf16=suf_k_ht,
                    suffix_v_hot_bf16=suf_v_ht,
                    shared_row_starts=eff_pre_starts,
                    shared_row_ends=eff_pre_ends,
                    suffix_row_starts=eff_suf_starts,
                    suffix_row_ends=eff_suf_ends,
                    suffix_row_hot_lens=eff_suf_hot,
                    suffix_row_q_lens=eff_row_q_lens,
                    sinks=sinks,
                )

            eff_ends = (
                seq_lens
                if seq_lens is not None
                else (row_ends if row_ends is not None else self.row_ends)
            )
            eff_hot = row_hot_lens if row_hot_lens is not None else self.row_hot_lens
            has_ragged = (
                row_starts is not None
                or eff_ends is not None
                or eff_hot is not None
                or eff_row_q_lens is not None
            )

            if self.has_bf16_window:
                n_s = self.n_sealed
                if n_s == 0:
                    if self.offset == 0:
                        return mx.zeros_like(q)
                    k_bf, v_bf = self.fetch_dequantized(out_dtype=q.dtype)
                    if has_ragged:
                        out_bf, lse_bf = _bf16_sdpa_with_lse(
                            q,
                            k_bf,
                            v_bf,
                            scale=scale,
                            mask=eff_mask,
                            row_starts=row_starts,
                            row_ends=eff_ends,
                            row_q_lens=eff_row_q_lens,
                        )
                        return _apply_learned_sinks_log2(out_bf, lse_bf, sinks) if sinks is not None else out_bf
                    sinks_dt = None if sinks is None else (sinks if sinks.dtype == q.dtype else sinks.astype(q.dtype))
                    return mx.fast.scaled_dot_product_attention(
                        q, k_bf, v_bf, scale=scale, mask=eff_mask, sinks=sinks_dt
                    )
                assert self.k_w is not None and self.k_s is not None and self.k_b is not None
                assert self.v_w is not None and self.v_s is not None and self.v_b is not None
                k_sk = self.k_sink[:, :, : self.sink_len, :] if (self.sink_len > 0 and self.k_sink is not None) else None
                v_sk = self.v_sink[:, :, : self.sink_len, :] if (self.sink_len > 0 and self.v_sink is not None) else None
                k_ht = self.k_hot[:, :, : self.hot_len, :] if (self.hot_len > 0 and self.k_hot is not None) else None
                v_ht = self.v_hot[:, :, : self.hot_len, :] if (self.hot_len > 0 and self.v_hot is not None) else None
                res = fused_quantized_sdpa(
                    q,
                    (self.k_w[:, :, :n_s, :], self.k_s[:, :, :n_s, :], self.k_b[:, :, :n_s, :]),
                    (self.v_w[:, :, :n_s, :], self.v_s[:, :, :n_s, :], self.v_b[:, :, :n_s, :]),
                    scale=scale,
                    mask=eff_mask,
                    k_bits=self.bits,
                    k_group_size=self.group_size,
                    v_bits=self.bits,
                    v_group_size=self.group_size,
                    k_sink_bf16=k_sk,
                    v_sink_bf16=v_sk,
                    k_hot_bf16=k_ht,
                    v_hot_bf16=v_ht,
                    row_starts=row_starts,
                    row_ends=eff_ends,
                    row_hot_lens=eff_hot,
                    row_q_lens=eff_row_q_lens,
                    sinks=sinks,
                )
                assert isinstance(res, mx.array)
                return res
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            res = fused_quantized_sdpa(
                q,
                (self.k_w[:, :, :needed, :], self.k_s[:, :, :needed, :], self.k_b[:, :, :needed, :]),
                (self.v_w[:, :, :needed, :], self.v_s[:, :, :needed, :], self.v_b[:, :, :needed, :]),
                scale=scale,
                mask=eff_mask,
                k_bits=self.bits,
                k_group_size=self.group_size,
                v_bits=self.bits,
                v_group_size=self.group_size,
                row_starts=row_starts,
                row_ends=eff_ends,
                row_q_lens=eff_row_q_lens,
                sinks=sinks,
            )
            assert isinstance(res, mx.array)
            return res

        # Prefill path (`s_len > max_fused_q_len`): 100% native Apple10 NAX FlashAttention
        # with `fs-iw0g` batch-and-length-gated (`B * needed >= 8192` or byte-budgeted) scratch cap.
        prefill_mask: str | mx.array | None = eff_mask
        any_valid_pf: mx.array | None = None
        eff_ends_pf = (
            seq_lens
            if seq_lens is not None
            else (row_ends if row_ends is not None else self.total_row_ends)
        )
        eff_hot_pf = row_hot_lens if row_hot_lens is not None else self.row_hot_lens
        if row_starts is not None or eff_ends_pf is not None or eff_row_q_lens is not None:
            is_causal_pf = isinstance(eff_mask, str) and eff_mask == "causal"
            pre_len_pf = self.shared_prefix_len
            if self.has_bf16_window and eff_hot_pf is not None:
                # Account for per-slot [shared_prefix + sink, sealed, hot] layout in fetch_dequantized()
                valid_pf = _build_ragged_valid_mask(
                    b,
                    s_len,
                    pre_len_pf + self.sink_len,
                    self.n_sealed,
                    self.hot_len,
                    is_causal=is_causal_pf,
                    row_starts=row_starts,
                    row_ends=eff_ends_pf,
                    row_hot_lens=eff_hot_pf,
                    row_q_lens=eff_row_q_lens,
                )
            else:
                valid_pf = _build_ragged_valid_mask(
                    b,
                    s_len,
                    0,
                    needed,
                    0,
                    is_causal=is_causal_pf,
                    row_starts=row_starts,
                    row_ends=eff_ends_pf,
                    row_q_lens=eff_row_q_lens,
                )
            valid_pf_4d = valid_pf[:, None, :, :]
            any_valid_pf = mx.any(valid_pf_4d, axis=-1, keepdims=True)
            add_mask = mx.where(
                valid_pf_4d,
                mx.array(0.0, dtype=q.dtype),
                mx.array(MASK_NEG_VAL_FP16, dtype=q.dtype),
            )
            if eff_mask is not None and not isinstance(eff_mask, str):
                if eff_mask.dtype == mx.bool_:
                    add_mask = mx.where(
                        eff_mask,
                        add_mask,
                        mx.array(MASK_NEG_VAL_FP16, dtype=q.dtype),
                    )
                else:
                    add_mask = mx.where(
                        valid_pf_4d,
                        eff_mask.astype(q.dtype),
                        mx.array(-mx.inf, dtype=q.dtype),
                    )
            prefill_mask = add_mask

        elem_bytes = 4 if q.dtype == mx.float32 else 2
        dequant_nbytes = 2 * b * h_kv * needed * d * elem_bytes
        should_flush = (not kv_dequant_eval_disabled()) and (
            (b * needed >= self.dequant_eval_token_threshold)
            or (dequant_nbytes >= self.dequant_eval_bytes_threshold)
        )
        dev_p = mx.default_device()
        gqa_p = max(1, int(q.shape[1]) // max(1, h_kv))
        force_fused_d256 = should_force_fused_d256_sdpa(
            s_len,
            gqa_p,
            d,
            device_gen=bool(use_apple10_force_fused),
            dtype=q.dtype,
            is_gpu=(getattr(dev_p, "type", dev_p) == mx.DeviceType.gpu),
        )

        eff_chunk_bytes = self.dequant_batch_chunk_bytes
        active_cache_mb = get_active_mlx_cache_limit_mb()
        if active_cache_mb is not None and active_cache_mb < 256:
            active_cache_limit_bytes = max(0, int(active_cache_mb)) * 1024 * 1024
            eff_chunk_bytes = min(eff_chunk_bytes, max(16 * 1024 * 1024, active_cache_limit_bytes // 2))

        if should_flush and b > 1 and dequant_nbytes > eff_chunk_bytes:
            row_bytes = max(1, 2 * h_kv * needed * d * elem_bytes)
            b_chunk = max(1, eff_chunk_bytes // row_bytes)
            out_chunks: list[mx.array] = []
            for b0 in range(0, b, b_chunk):
                b1 = min(b, b0 + b_chunk)
                k_ch, v_ch = self.fetch_dequantized_rows(b0, b1, out_dtype=q.dtype)
                q_ch = q[b0:b1]
                if isinstance(prefill_mask, mx.array) and prefill_mask.ndim >= 1 and int(prefill_mask.shape[0]) == b:
                    m_ch: str | mx.array | None = prefill_mask[b0:b1]
                else:
                    m_ch = prefill_mask
                out_ch = _sdpa_prefill_maybe_qtiled(
                    q_ch,
                    k_ch,
                    v_ch,
                    scale=scale,
                    mask=m_ch,
                    force_fused_d256=force_fused_d256,
                    sinks=sinks,
                )
                if any_valid_pf is not None:
                    out_ch = mx.where(
                        any_valid_pf[b0:b1], out_ch, mx.zeros((), dtype=out_ch.dtype)
                    )
                del k_ch, v_ch
                mx.eval(out_ch)  # guard: allow-eval
                out_chunks.append(out_ch)
            return mx.concatenate(out_chunks, axis=0)

        k_dq, v_dq = self.fetch_dequantized(out_dtype=q.dtype)
        out = _sdpa_prefill_maybe_qtiled(
            q,
            k_dq,
            v_dq,
            scale=scale,
            mask=prefill_mask,
            force_fused_d256=force_fused_d256,
            sinks=sinks,
        )
        if any_valid_pf is not None:
            out = mx.where(any_valid_pf, out, mx.zeros((), dtype=out.dtype))
        if should_flush:
            del k_dq, v_dq
            mx.eval(out)  # guard: allow-eval
        return out

    def active_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        total = self._shared_prefix.active_nbytes() if (include_shared_prefix and self._shared_prefix is not None) else 0
        if self._defer_seal and self._defer_k is not None and self._defer_v is not None:
            tot_d = self._defer_base_offset + self._defer_new_len
            if tot_d > 0:
                total += int(
                    self._defer_k[:, :, :tot_d, :].nbytes + self._defer_v[:, :, :tot_d, :].nbytes
                )
        if self.suffix_offset <= 0:
            return total
        if self.sink_len > 0 and self.k_sink is not None and self.v_sink is not None:
            total += int(self.k_sink[:, :, : self.sink_len, :].nbytes + self.v_sink[:, :, : self.sink_len, :].nbytes)
        n_s = self.n_sealed if (self.has_bf16_window or self._defer_seal) else self.suffix_offset
        if n_s > 0 and self.k_w is not None:
            total += int(
                self.k_w[:, :, :n_s, :].nbytes
                + self.k_s[:, :, :n_s, :].nbytes  # type: ignore[index]
                + self.k_b[:, :, :n_s, :].nbytes  # type: ignore[index]
                + self.v_w[:, :, :n_s, :].nbytes  # type: ignore[index]
                + self.v_s[:, :, :n_s, :].nbytes  # type: ignore[index]
                + self.v_b[:, :, :n_s, :].nbytes  # type: ignore[index]
            )
        if self.hot_len > 0 and self.k_hot is not None and self.v_hot is not None:
            total += int(self.k_hot[:, :, : self.hot_len, :].nbytes + self.v_hot[:, :, : self.hot_len, :].nbytes)
        return total

    def allocated_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        total = (
            self._shared_prefix.allocated_nbytes()
            if (include_shared_prefix and self._shared_prefix is not None)
            else 0
        )
        for arr in (self.k_sink, self.v_sink, self.k_hot, self.v_hot, self._defer_k, self._defer_v):
            if arr is not None:
                total += int(arr.nbytes)
        if self._sparse is not None:
            total += sum(plane.physical_mapped_bytes() for plane in self._sparse.planes)
        else:
            for arr in (self.k_w, self.k_s, self.k_b, self.v_w, self.v_s, self.v_b):
                if arr is not None:
                    total += int(arr.nbytes)
        return total

    def _canonical_n_sealed(self, total_local_len: int) -> int:
        eff_sinks = self._effective_local_n_sinks()
        if total_local_len <= eff_sinks:
            return 0
        rem = total_local_len - eff_sinks
        avail = rem - self.n_hot
        return (avail // self.page_size) * self.page_size if avail >= self.page_size else 0

    def rewind_to(self, new_offset: int) -> None:
        new_off = int(new_offset)
        pre_len = self.shared_prefix_len
        if new_off < pre_len or new_off > self.offset:
            raise ValueError(
                f"Invalid rewind offset {new_off} for current offset {self.offset} (shared_prefix_len={pre_len})"
            )
        if new_off == self.offset:
            return
        if self._defer_seal:
            if new_off >= self._defer_base_offset:
                self._defer_new_len = new_off - self._defer_base_offset
                self.offset = new_off
                return
            self.discard_deferred_prefill()
        local_new = new_off - pre_len
        prev_row_ends = list(self.row_ends) if self.row_ends is not None else None
        prev_row_hot = list(self.row_hot_lens) if self.row_hot_lens is not None else None

        def _sync_ragged_after_rewind(*, hot_zeroed: bool) -> None:
            if prev_row_ends is None:
                return
            new_re = [min(r, local_new) for r in prev_row_ends]
            if not self.has_bf16_window:
                if local_new == 0 or all(r == local_new for r in new_re):
                    self.row_ends = None
                    self.row_hot_lens = None
                else:
                    self.row_ends = new_re
                    self.row_hot_lens = None
                return
            if prev_row_hot is not None:
                if hot_zeroed or self.hot_len == 0:
                    new_rh = [0] * len(new_re)
                else:
                    new_rh = [
                        max(0, min(old_h - (old_r - new_r), self.hot_len, max(0, new_r - self.sink_len)))
                        for old_r, new_r, old_h in zip(prev_row_ends, new_re, prev_row_hot)
                    ]
            else:
                new_rh = None
            if local_new == 0 or (
                all(r == local_new for r in new_re)
                and (new_rh is None or all(h == self.hot_len for h in new_rh))
            ):
                self.row_ends = None
                self.row_hot_lens = None
            else:
                self.row_ends = new_re
                self.row_hot_lens = new_rh

        if not self.has_bf16_window:
            self.n_sealed = local_new
            self.offset = new_off
            _sync_ragged_after_rewind(hot_zeroed=True)
            return

        # Case 1: Rewind crosses the most recent seal boundary AND 1-page BF16 backup is available
        if self._last_seal_backup is not None:
            b_start, b_end, bk_k, bk_v = self._last_seal_backup
            target_ns = self._canonical_n_sealed(local_new)
            if (
                b_end == self.sealed_end
                and local_new >= b_start
                and (local_new < b_end or self.n_sealed > target_ns)
            ):
                self.n_sealed = b_start - self.sink_len
                if local_new <= b_end:
                    restored_k = bk_k[:, :, : local_new - b_start, :]
                    restored_v = bk_v[:, :, : local_new - b_start, :]
                else:
                    keep_hot = local_new - b_end
                    assert self.k_hot is not None and self.v_hot is not None
                    restored_k = mx.concatenate([bk_k, self.k_hot[:, :, :keep_hot, :]], axis=2)
                    restored_v = mx.concatenate([bk_v, self.v_hot[:, :, :keep_hot, :]], axis=2)
                unsealed_len = int(restored_k.shape[2])
                if unsealed_len > 0:
                    b, h_kv, _, d = restored_k.shape
                    self._ensure_hot_capacity(b, h_kv, unsealed_len, d, restored_k.dtype)
                    assert self.k_hot is not None and self.v_hot is not None
                    self.k_hot[:, :, :unsealed_len, :] = restored_k
                    self.v_hot[:, :, :unsealed_len, :] = restored_v
                self.hot_len = unsealed_len
                self.offset = new_off
                self._last_seal_backup = None
                self.row_ends = None
                self.row_hot_lens = None
                return

        # Case 2: Rewind stays inside hot tail (`>= sealed_end`)
        if local_new >= self.sealed_end:
            self.hot_len = local_new - self.sealed_end
            self.offset = new_off
            _sync_ragged_after_rewind(hot_zeroed=False)
            return

        # Case 3: Deep rewind into sealed pages or sink region
        self._last_seal_backup = None
        eff_sinks = self._effective_local_n_sinks()
        if local_new <= eff_sinks:
            self.sink_len = local_new
            self.n_sealed = 0
            self.hot_len = 0
            self.offset = new_off
            _sync_ragged_after_rewind(hot_zeroed=True)
            return

        self.sink_len = eff_sinks
        self.n_sealed = local_new - eff_sinks
        self.hot_len = 0
        self.offset = new_off
        _sync_ragged_after_rewind(hot_zeroed=True)

    def _infer_kv_layout(self) -> tuple[int, int, mx.Dtype] | None:
        """Infer `(h_kv, head_dim, kv_dtype)` from whichever local KV buffer is populated."""
        if self._defer_k is not None:
            return int(self._defer_k.shape[1]), int(self._defer_k.shape[3]), self._defer_k.dtype
        if self.k_sink is not None:
            return int(self.k_sink.shape[1]), int(self.k_sink.shape[3]), self.k_sink.dtype
        if self.k_hot is not None:
            return int(self.k_hot.shape[1]), int(self.k_hot.shape[3]), self.k_hot.dtype
        if self.k_w is not None and self.k_s is not None:
            h_kv = int(self.k_w.shape[1])
            d_head = (int(self.k_w.shape[3]) * 32) // int(self.bits)
            return h_kv, d_head, self.k_s.dtype
        return None

    def _read_logical_bf16(
        self,
        start: int,
        end: int,
        *,
        out_dtype: mx.Dtype | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Read logical local token slice `[start:end]` as dense BF16/float tensors across sink/sealed/hot."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        s0, s1 = int(start), int(end)
        if s0 < 0 or s1 <= s0 or s1 > self.suffix_offset:
            raise ValueError(f"Invalid logical slice [{s0}:{s1}] for suffix_offset {self.suffix_offset}")
        layout = self._infer_kv_layout()
        assert layout is not None
        tgt_dt = layout[2] if out_dtype is None else out_dtype
        if not self.has_bf16_window:
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            k_dq = mx.dequantize(
                self.k_w[:, :, s0:s1, :],
                self.k_s[:, :, s0:s1, :],
                self.k_b[:, :, s0:s1, :],
                group_size=self.group_size,
                bits=self.bits,
                dtype=tgt_dt,
            )
            v_dq = mx.dequantize(
                self.v_w[:, :, s0:s1, :],
                self.v_s[:, :, s0:s1, :],
                self.v_b[:, :, s0:s1, :],
                group_size=self.group_size,
                bits=self.bits,
                dtype=tgt_dt,
            )
            return k_dq, v_dq

        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        a0, a1 = max(s0, 0), min(s1, self.sink_len)
        if a1 > a0:
            assert self.k_sink is not None and self.v_sink is not None
            k_parts.append(self.k_sink[:, :, a0:a1, :].astype(tgt_dt))
            v_parts.append(self.v_sink[:, :, a0:a1, :].astype(tgt_dt))

        b0, b1 = max(s0, self.sink_len), min(s1, self.sealed_end)
        if b1 > b0:
            assert self.k_w is not None and self.k_s is not None and self.k_b is not None
            assert self.v_w is not None and self.v_s is not None and self.v_b is not None
            q0, q1 = b0 - self.sink_len, b1 - self.sink_len
            k_parts.append(
                mx.dequantize(
                    self.k_w[:, :, q0:q1, :],
                    self.k_s[:, :, q0:q1, :],
                    self.k_b[:, :, q0:q1, :],
                    group_size=self.group_size,
                    bits=self.bits,
                    dtype=tgt_dt,
                )
            )
            v_parts.append(
                mx.dequantize(
                    self.v_w[:, :, q0:q1, :],
                    self.v_s[:, :, q0:q1, :],
                    self.v_b[:, :, q0:q1, :],
                    group_size=self.group_size,
                    bits=self.bits,
                    dtype=tgt_dt,
                )
            )

        c0, c1 = max(s0, self.sealed_end), min(s1, self.suffix_offset)
        if c1 > c0:
            assert self.k_hot is not None and self.v_hot is not None
            h0, h1 = c0 - self.sealed_end, c1 - self.sealed_end
            k_parts.append(self.k_hot[:, :, h0:h1, :].astype(tgt_dt))
            v_parts.append(self.v_hot[:, :, h0:h1, :].astype(tgt_dt))

        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return mx.concatenate(k_parts, axis=2), mx.concatenate(v_parts, axis=2)

    def scatter_slot_from(
        self,
        src: QuantizedKVCache,
        *,
        slot_r: int,
        b_slots: int,
        new_len: int,
        new_max_kv: int,
        min_cap: int = 0,
    ) -> list[mx.array]:
        """Scatter a `B=1` cache `src` (`new_len` tokens) into `slot_r` of `self`, preserving sinks/sealed/hot."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        if src._defer_seal:
            src.seal_deferred_prefill()
        if self.shared_prefix_len != 0 or src.shared_prefix_len != 0:
            raise ValueError("scatter_slot_from does not support attached shared prefixes")
        if self.row_ends is not None or src.row_ends is not None:
            raise ValueError("scatter_slot_from requires rectangular (non-ragged) cache state")
        to_eval: list[mx.array] = []
        r = int(slot_r)
        n_new = int(new_len)
        target_off = int(new_max_kv)
        layout = src._infer_kv_layout() or self._infer_kv_layout()
        if layout is None:
            self.offset = target_off
            return to_eval
        h_kv, d_head, kv_dtype = layout

        if not self.has_bf16_window:
            if n_new > 0:
                needed_cap = max(target_off, int(min_cap), 1)
                self._ensure_capacity(b_slots, h_kv, needed_cap, d_head, kv_dtype)
                assert self.k_w is not None and self.k_s is not None and self.k_b is not None
                assert self.v_w is not None and self.v_s is not None and self.v_b is not None
                if not src.has_bf16_window and src.k_w is not None:
                    parts = tuple(
                        getattr(src, attr)[:, :, :n_new, :]
                        for attr in ("k_w", "k_s", "k_b", "v_w", "v_s", "v_b")
                    )
                else:
                    parts = src.slice_quantized(0, n_new)
                to_eval.extend(self._store_packed(0, parts, row=r))
            self.n_sealed = target_off
            self.offset = target_off
            return to_eval

        # Windowed (`has_bf16_window=True`): align shared (sink_len, n_sealed, hot_len) to target_off safely
        self._last_seal_backup = None
        if target_off < self.offset:
            self.rewind_to(target_off)
        elif target_off > self.offset:
            eff_sinks = self._effective_local_n_sinks()
            tgt_sink = min(eff_sinks, target_off)
            if self.sink_len < tgt_sink:
                self._ensure_sink_buffer(b_slots, h_kv, d_head, kv_dtype)
                self.sink_len = tgt_sink
            tgt_sealed = max(self.n_sealed, self._canonical_n_sealed(target_off))
            delta_seal = tgt_sealed - self.n_sealed
            if delta_seal > 0:
                take_hot = min(delta_seal, self.hot_len)
                if take_hot > 0:
                    assert self.k_hot is not None and self.v_hot is not None
                    self._quantize_and_append_sealed(
                        self.k_hot[:, :, :take_hot, :],
                        self.v_hot[:, :, :take_hot, :],
                    )
                    self._last_seal_backup = None
                    rem_old_hot = self.hot_len - take_hot
                    if rem_old_hot > 0:
                        self.k_hot[:, :, :rem_old_hot, :] = mx.contiguous(
                            self.k_hot[:, :, take_hot : self.hot_len, :]
                        )
                        self.v_hot[:, :, :rem_old_hot, :] = mx.contiguous(
                            self.v_hot[:, :, take_hot : self.hot_len, :]
                        )
                    self.hot_len = rem_old_hot
                if self.n_sealed < tgt_sealed:
                    self._ensure_capacity(b_slots, h_kv, max(tgt_sealed, int(min_cap), 1), d_head, kv_dtype)
                    self.n_sealed = tgt_sealed
            tgt_hot = target_off - self.sink_len - self.n_sealed
            if tgt_hot > 0:
                self._ensure_hot_capacity(b_slots, h_kv, tgt_hot, d_head, kv_dtype)
            self.hot_len = tgt_hot
            self.offset = target_off

        if n_new > 0:
            s_len = self.sink_len
            q_end = self.sealed_end

            # 1. Sink region `[0 : min(n_new, sink_len))` — exact BF16 copy (protects visual/prompt sinks!)
            a1 = min(n_new, s_len)
            if a1 > 0:
                k_s_seg, v_s_seg = src._read_logical_bf16(0, a1, out_dtype=kv_dtype)
                self._ensure_sink_buffer(b_slots, h_kv, d_head, kv_dtype)
                assert self.k_sink is not None and self.v_sink is not None
                self.k_sink[r : r + 1, :, :a1, :] = k_s_seg
                self.v_sink[r : r + 1, :, :a1, :] = v_s_seg
                to_eval.extend([self.k_sink, self.v_sink])

            # 2. Sealed region `[sink_len : min(n_new, sealed_end))` — zero double-quant on sealed overlap
            b0, b1 = s_len, min(n_new, q_end)
            if b1 > b0:
                self._ensure_capacity(b_slots, h_kv, max(self.n_sealed, int(min_cap), 1), d_head, kv_dtype)
                assert self.k_w is not None and self.k_s is not None and self.k_b is not None
                assert self.v_w is not None and self.v_s is not None and self.v_b is not None
                same_q = (
                    src.bits == self.bits
                    and src.group_size == self.group_size
                    and src.use_quarot == self.use_quarot
                )
                if same_q:
                    kw, ks, kb, vw, vs, vb = src.slice_quantized(b0, b1)
                else:
                    k_bf, v_bf = src._read_logical_bf16(b0, b1, out_dtype=kv_dtype)
                    kw, ks, kb = mx.quantize(k_bf, group_size=self.group_size, bits=self.bits)
                    vw, vs, vb = mx.quantize(v_bf, group_size=self.group_size, bits=self.bits)
                to_eval.extend(self._store_packed(b0 - s_len, (kw, ks, kb, vw, vs, vb), row=r))

            # 3. Hot tail `[sealed_end : n_new)` — exact BF16 copy
            c0, c1 = q_end, n_new
            if c1 > c0:
                k_h_seg, v_h_seg = src._read_logical_bf16(c0, c1, out_dtype=kv_dtype)
                self._ensure_hot_capacity(b_slots, h_kv, self.hot_len, d_head, kv_dtype)
                assert self.k_hot is not None and self.v_hot is not None
                dst0, dst1 = c0 - q_end, c1 - q_end
                self.k_hot[r : r + 1, :, dst0:dst1, :] = k_h_seg
                self.v_hot[r : r + 1, :, dst0:dst1, :] = v_h_seg
                to_eval.extend([self.k_hot, self.v_hot])

        return to_eval

    def scatter_decode_and_rewind(
        self,
        slot_kv_len: Sequence[int],
        n_acc: Sequence[int],
        kv_prev: int,
        l_q: int,
        cur_b: int,
    ) -> list[mx.array]:
        """Scatter newly accepted `[kv_prev : kv_prev + n_acc[r])` rows into `[slot_kv_len[r] : ...)` and rewind."""
        if self._defer_seal:
            self.seal_deferred_prefill()
        if self.shared_prefix_len != 0:
            raise ValueError("scatter_decode_and_rewind does not support attached shared prefixes")
        if self.row_ends is not None:
            raise ValueError("scatter_decode_and_rewind requires rectangular (non-ragged) cache state")
        new_max_kv = max((int(slot_kv_len[r]) + int(n_acc[r]) for r in range(cur_b)), default=0)
        need_scatter = any(int(slot_kv_len[r]) < int(kv_prev) and int(n_acc[r]) > 0 for r in range(cur_b))
        to_eval: list[mx.array] = []

        if not need_scatter:
            prev_sealed_end = self.sealed_end
            self.rewind_to(new_max_kv)
            if (
                self.has_bf16_window
                and self.sealed_end < prev_sealed_end
                and self.hot_len > 0
                and self.k_hot is not None
                and self.v_hot is not None
            ):
                to_eval.extend([self.k_hot, self.v_hot])
            return to_eval

        if not self.has_bf16_window:
            if self._sparse is not None:
                # The source and destination may overlap. Gather the accepted block
                # before any in-place GPU scatter touches its input.
                cols = mx.arange(kv_prev, kv_prev + l_q, dtype=mx.int32)
                chunks = [mx.take(arr, cols, axis=2) for arr in self._sparse.arrays()]
                mx.eval(*chunks)  # guard: allow-eval
                for row in range(cur_b):
                    count = int(n_acc[row])
                    if count:
                        parts = tuple(a[row:row + 1, :, :count] for a in chunks)
                        self._store_packed(int(slot_kv_len[row]), parts, row=row)
                self.rewind_to(new_max_kv)
                return list(self._sparse.arrays())
            b_3d = mx.arange(cur_b, dtype=mx.int32)[:, None, None]
            t_3d = (
                mx.array([int(x) for x in slot_kv_len[:cur_b]], dtype=mx.int32)[:, None, None]
                + mx.arange(l_q, dtype=mx.int32)[None, None, :]
            )
            for attr in ("k_w", "k_s", "k_b", "v_w", "v_s", "v_b"):
                arr = getattr(self, attr, None)
                if arr is not None:
                    h_3d = mx.arange(int(arr.shape[1]), dtype=mx.int32)[None, :, None]
                    chunk = mx.contiguous(arr[:, :, kv_prev : kv_prev + l_q, :])
                    arr[b_3d, h_3d, t_3d] = chunk
                    to_eval.append(arr)
            self.rewind_to(new_max_kv)
            return to_eval

        # Windowed (`has_bf16_window=True`): read l_q newly written BF16 tokens and scatter per-slot cleanly
        k_chunk, v_chunk = self._read_logical_bf16(int(kv_prev), int(kv_prev) + int(l_q))
        s_len = self.sink_len
        q_end = self.sealed_end
        for r in range(cur_b):
            sl = int(slot_kv_len[r])
            na = int(n_acc[r])
            if sl >= int(kv_prev) or na <= 0:
                continue
            dst0, dst1 = sl, sl + na
            kr = k_chunk[r : r + 1, :, :na, :]
            vr = v_chunk[r : r + 1, :, :na, :]

            # Sink overlap
            a0, a1 = max(dst0, 0), min(dst1, s_len)
            if a1 > a0:
                assert self.k_sink is not None and self.v_sink is not None
                self.k_sink[r : r + 1, :, a0:a1, :] = kr[:, :, a0 - dst0 : a1 - dst0, :]
                self.v_sink[r : r + 1, :, a0:a1, :] = vr[:, :, a0 - dst0 : a1 - dst0, :]
                to_eval.extend([self.k_sink, self.v_sink])

            # Sealed overlap (+ update _last_seal_backup if overlapping so rewind_to preserves scattered tokens!)
            b0, b1 = max(dst0, s_len), min(dst1, q_end)
            if b1 > b0:
                assert self.k_w is not None and self.k_s is not None and self.k_b is not None
                assert self.v_w is not None and self.v_s is not None and self.v_b is not None
                k_sub = kr[:, :, b0 - dst0 : b1 - dst0, :]
                v_sub = vr[:, :, b0 - dst0 : b1 - dst0, :]
                kw, ks, kb = mx.quantize(k_sub, group_size=self.group_size, bits=self.bits)
                vw, vs, vb = mx.quantize(v_sub, group_size=self.group_size, bits=self.bits)
                to_eval.extend(self._store_packed(b0 - s_len, (kw, ks, kb, vw, vs, vb), row=r))
                if self._last_seal_backup is not None:
                    bk0, bk1, bk_k, bk_v = self._last_seal_backup
                    ov0, ov1 = max(b0, bk0), min(b1, bk1)
                    if ov1 > ov0:
                        bk_k[r : r + 1, :, ov0 - bk0 : ov1 - bk0, :] = kr[:, :, ov0 - dst0 : ov1 - dst0, :]
                        bk_v[r : r + 1, :, ov0 - bk0 : ov1 - bk0, :] = vr[:, :, ov0 - dst0 : ov1 - dst0, :]

            # Hot tail overlap
            c0, c1 = max(dst0, q_end), min(dst1, self.suffix_offset)
            if c1 > c0:
                assert self.k_hot is not None and self.v_hot is not None
                h0, h1 = c0 - q_end, c1 - q_end
                self.k_hot[r : r + 1, :, h0:h1, :] = kr[:, :, c0 - dst0 : c1 - dst0, :]
                self.v_hot[r : r + 1, :, h0:h1, :] = vr[:, :, c0 - dst0 : c1 - dst0, :]
                to_eval.extend([self.k_hot, self.v_hot])

        prev_sealed_end = self.sealed_end
        self.rewind_to(new_max_kv)
        if (
            self.has_bf16_window
            and self.sealed_end < prev_sealed_end
            and self.hot_len > 0
            and self.k_hot is not None
            and self.v_hot is not None
        ):
            to_eval.extend([self.k_hot, self.v_hot])
        return to_eval


def linear_quant_spec_key(lin: nn.Module) -> tuple[bool, int, int, bool, bool]:
    """Return `(is_quant, bits, group_size, has_qbiases, has_linear_bias)` spec key for safe axis-0 fusion."""
    has_lin_bias = getattr(lin, "bias", None) is not None
    if isinstance(lin, nn.QuantizedLinear):
        has_qb = getattr(lin, "biases", None) is not None
        return (True, int(lin.bits), int(lin.group_size), has_qb, has_lin_bias)
    if isinstance(lin, nn.Linear):
        return (False, 16, 0, False, has_lin_bias)
    raise TypeError(f"Unsupported linear module for spec-bucketing: {type(lin)}")


def concat_compatible_linears(mods: Sequence[nn.Module]) -> nn.Module:
    """Horizontally concatenate axis-0 rows of compatible `Linear` or `QuantizedLinear` modules (`0.0` ULP)."""
    if not mods:
        raise ValueError("mods must be non-empty")
    if len(mods) == 1:
        return mods[0]
    first = mods[0]
    spec0 = linear_quant_spec_key(first)
    for m in mods[1:]:
        if linear_quant_spec_key(m) != spec0:
            raise ValueError("Cannot concatenate linears with mismatched quantization specs")

    is_quant, bits, group_size, has_qb, has_lin_bias = spec0
    if is_quant:
        mode0 = str(getattr(first, "mode", "affine"))
        w_cols = int(first.weight.shape[1])
        s_cols = int(first.scales.shape[1])
        in_dims = s_cols * group_size
        for m in mods[1:]:
            m_mode = str(getattr(m, "mode", "affine"))
            if m_mode != mode0:
                raise ValueError(
                    f"Cannot concatenate QuantizedLinear modules with mismatched modes: "
                    f"{mode0!r} vs {m_mode!r}"
                )
            if int(m.weight.shape[1]) != w_cols or int(m.scales.shape[1]) != s_cols:
                m_in = int(m.scales.shape[1]) * group_size
                raise ValueError(
                    f"Cannot concatenate QuantizedLinear modules with mismatched in_features: "
                    f"{in_dims} vs {m_in}"
                )
        total_out = sum(int(m.weight.shape[0]) for m in mods)
        fused = nn.QuantizedLinear(
            in_dims, total_out, bias=has_lin_bias, group_size=group_size, bits=bits, mode=mode0
        )
        fused.weight = mx.contiguous(mx.concatenate([m.weight for m in mods], axis=0))
        fused.scales = mx.contiguous(mx.concatenate([m.scales for m in mods], axis=0))
        if has_qb:
            fused.biases = mx.contiguous(mx.concatenate([m.biases for m in mods], axis=0))
        if has_lin_bias:
            fused.bias = mx.contiguous(mx.concatenate([m.bias for m in mods], axis=0))
        return fused

    in_dims = int(first.weight.shape[1])
    for m in mods[1:]:
        if int(m.weight.shape[1]) != in_dims:
            raise ValueError(
                f"Cannot concatenate Linear modules with mismatched in_features: "
                f"{in_dims} vs {int(m.weight.shape[1])}"
            )
    total_out = sum(int(m.weight.shape[0]) for m in mods)
    fused_d = nn.Linear(in_dims, total_out, bias=has_lin_bias)
    fused_d.weight = mx.contiguous(mx.concatenate([m.weight for m in mods], axis=0))
    if has_lin_bias:
        fused_d.bias = mx.contiguous(mx.concatenate([m.bias for m in mods], axis=0))
    return fused_d


@runtime_checkable
class BucketableLinear(Protocol):
    """Typed axis-0 bucketing protocol for linear modules sharing an input `x`."""

    @property
    def out_features(self) -> int: ...

    def bucket_spec_key(self) -> tuple[Any, ...]: ...

    @classmethod
    def concat_bucket(cls, mods: Sequence[Any]) -> nn.Module: ...


_BucketableAdapter = tuple[
    Callable[[Any], tuple[Any, ...]],
    Callable[[Sequence[Any]], nn.Module],
    Callable[[Any], int],
]
_BUCKETABLE_REGISTRY: dict[type, _BucketableAdapter] = {}


def register_bucketable_linear(
    cls_or_types: type | Sequence[type],
    *,
    spec_key_fn: Callable[[Any], tuple[Any, ...]],
    concat_fn: Callable[[Sequence[Any]], nn.Module],
    out_features_fn: Callable[[Any], int] | None = None,
) -> None:
    """Register external linear module class(es) for unified `SpecBucketedLinearGroup` dispatch."""
    types: tuple[type, ...] = (
        (cls_or_types,) if isinstance(cls_or_types, type) else tuple(cls_or_types)
    )
    if not types or any(not isinstance(t, type) for t in types):
        raise TypeError("cls_or_types must be a type or non-empty sequence of types")
    if not callable(spec_key_fn) or not callable(concat_fn):
        raise TypeError("spec_key_fn and concat_fn must be callable")
    if out_features_fn is not None and not callable(out_features_fn):
        raise TypeError("out_features_fn must be callable when provided")
    eff_out_fn: Callable[[Any], int] = (
        out_features_fn if out_features_fn is not None else (lambda m: int(m.out_features))
    )
    adapter: _BucketableAdapter = (spec_key_fn, concat_fn, eff_out_fn)
    for typ in types:
        _BUCKETABLE_REGISTRY[typ] = adapter


def _lookup_bucketable_registry(lin: Any) -> _BucketableAdapter | None:
    for base in type(lin).__mro__:
        adapter = _BUCKETABLE_REGISTRY.get(base)
        if adapter is not None:
            return adapter
    return None


def _resolve_bucketable_adapter(
    lin: Any,
) -> tuple[tuple[Any, ...], Callable[[Sequence[Any]], nn.Module], int]:
    """Resolve `(bucket_key, concat_fn, out_features)` for `lin` without mutating it."""
    if isinstance(lin, (nn.QuantizedLinear, nn.Linear)):
        return (("std", linear_quant_spec_key(lin)), concat_compatible_linears, int(lin.weight.shape[0]))
    adapter = _lookup_bucketable_registry(lin)
    if adapter is not None:
        spec_key_fn, concat_fn, out_fn = adapter
        return (("custom", spec_key_fn(lin)), concat_fn, int(out_fn(lin)))
    if isinstance(lin, BucketableLinear):
        cls = type(lin)
        return (("proto", cls.__module__, cls.__qualname__, lin.bucket_spec_key()), cls.concat_bucket, int(lin.out_features))
    if type(lin).__name__ in ("L5Linear", "L5D8Linear"):
        from . import l5_io as _l5_io  # noqa: F401
        adapter = _lookup_bucketable_registry(lin)
        if adapter is not None:
            spec_key_fn, concat_fn, out_fn = adapter
            return (("custom", spec_key_fn(lin)), concat_fn, int(out_fn(lin)))
    raise TypeError(f"Unsupported linear module for spec-bucketing: {type(lin)}")


class SpecBucketedLinearGroup(nn.Module):
    """Arbitrary-order per-layer spec-bucketing over named projections sharing input `x` (`0.0` ULP drift)."""

    def __init__(
        self,
        named_linears: Sequence[tuple[str, nn.Module]],
        *,
        enable_fusion: bool = True,
    ) -> None:
        super().__init__()
        if not named_linears:
            raise ValueError("named_linears must be non-empty")

        self.names: tuple[str, ...] = tuple(nm for nm, _ in named_linears)
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"Duplicate projection names in named_linears: {self.names}")
        if not enable_fusion:
            self.buckets = [lin for _, lin in named_linears]
            self._bucket_meta: list[tuple[list[str], list[int]]] = [
                ([nm], []) for nm, _ in named_linears
            ]
        else:
            grouped: OrderedDict[
                tuple[tuple[Any, ...], Any],
                tuple[Callable[[Sequence[Any]], nn.Module], list[tuple[str, nn.Module, int]]],
            ] = OrderedDict()
            for nm, lin in named_linears:
                key, concat_fn, out_f = _resolve_bucketable_adapter(lin)
                if out_f < 0:
                    raise ValueError(f"Negative out_features={out_f} for projection {nm!r}")
                group_id = (key, concat_fn)
                bucket_entry = grouped.get(group_id)
                if bucket_entry is None:
                    grouped[group_id] = (concat_fn, [(nm, lin, out_f)])
                else:
                    bucket_entry[1].append((nm, lin, out_f))

            self.buckets = []
            self._bucket_meta = []
            for concat_fn, entries in grouped.values():
                sub_names = [nm for nm, _, _ in entries]
                sub_mods = [lin for _, lin, _ in entries]
                sub_outs = [out_f for _, _, out_f in entries]
                fused_mod = sub_mods[0] if len(sub_mods) == 1 else concat_fn(sub_mods)
                stops: list[int] = []
                acc = 0
                for out_f in sub_outs[:-1]:
                    acc += out_f
                    stops.append(acc)
                self.buckets.append(fused_mod)
                self._bucket_meta.append((sub_names, stops))

        self._lora_stacked_A: mx.array | None = None
        self._lora_stacked_A_T: mx.array | None = None
        self._lora_meta: list[tuple[str, int, int, mx.array, float]] = []

    @property
    def num_gemms(self) -> int:
        return len(self.buckets)

    def clear_lora(self) -> None:
        self._lora_stacked_A = None
        self._lora_stacked_A_T = None
        self._lora_meta = []

    def set_lora_slices(
        self,
        entries: Sequence[tuple[str, mx.array, mx.array, float]],
    ) -> None:
        """Attach hot-swappable `lora_accel` adapters (`(target_name, lora_A[r, in], lora_B[out, r], scale)`).

        Stores stacked `A` in canonical row-major `(R_total, in)` contiguous BF16 (viewed via `.T`
        so MLX dispatches the coalesced transposed-RHS GEMV instead of the 5.35x slower col-major
        `(in, R_total)` path on Apple9/Apple10) and keeps each `B` in contiguous `(r, out)` BF16
        (stride-1 along `out`, avoiding a 2.1x `B=2..8` regression vs `(out, r).T`).
        """
        self.clear_lora()
        if not entries:
            return
        valid_names = set(self.names)
        a_list: list[mx.array] = []
        meta: list[tuple[str, int, int, mx.array, float]] = []
        offset = 0
        for nm, la, lb, scale in entries:
            if nm not in valid_names:
                raise KeyError(f"Unknown target {nm!r} for SpecBucketedLinearGroup({self.names})")
            if la.ndim != 2 or lb.ndim != 2 or int(la.shape[0]) != int(lb.shape[1]):
                raise ValueError(
                    f"SpecBucketedLinearGroup({nm!r}) expects 2D LoRA tensors (r, in) and (out, r) "
                    f"with matching rank; got A={tuple(la.shape)} and B={tuple(lb.shape)}"
                )
            la_bf = la.astype(mx.bfloat16)
            r = int(la_bf.shape[0])
            if r == 0:
                continue
            lb_t = mx.contiguous(lb.astype(mx.bfloat16).T)
            a_list.append(la_bf)
            meta.append((nm, offset, offset + r, lb_t, float(scale)))
            offset += r
        if not a_list:
            return
        self._lora_stacked_A = mx.contiguous(mx.concatenate(a_list, axis=0))
        self._lora_stacked_A_T = self._lora_stacked_A.T
        self._lora_meta = meta

    def __call__(self, x: mx.array, *, project_fn=None) -> dict[str, mx.array]:
        outputs: dict[str, mx.array] = {}
        for bucket_mod, (sub_names, stops) in zip(self.buckets, self._bucket_meta):
            y = bucket_mod(x) if project_fn is None else project_fn(bucket_mod, x)
            if not stops:
                outputs[sub_names[0]] = y
            else:
                parts = mx.split(y, stops, axis=-1)
                for nm, part in zip(sub_names, parts):
                    outputs[nm] = part

        if self._lora_stacked_A is not None:
            a_t = self._lora_stacked_A_T if self._lora_stacked_A_T is not None else self._lora_stacked_A.T
            low = mx.matmul(x.astype(mx.bfloat16), a_t)
            for nm, s0, s1, lb_t, sc in self._lora_meta:
                delta = (mx.matmul(low[..., s0:s1], lb_t) * sc).astype(outputs[nm].dtype)
                outputs[nm] = outputs[nm] + delta
        return outputs


from .kv_ood_gate import (  # noqa: E402
    ETA_RANGE_DEFAULT_THRESHOLD,
    ETA_RANGE_METAL_INPUT_NAMES,
    ETA_RANGE_METAL_KERNEL_NAME,
    ETA_RANGE_METAL_OUTPUT_NAMES,
    compute_post_hadamard_range_ratio,
    get_eta_range_metal_kernel_sources,
    should_admit_centered_kv,
)
