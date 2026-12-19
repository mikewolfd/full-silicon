"""Zero-materialization fused `simdgroup_matrix` BF16 QSA indexer scorer (`fs-ojyr`).

Computes `sum_{h=0..3} ReLU(Q[b, h, t, :] @ pooled[b, n, :]^T) / sqrt(128)` with inline
causal masking (`-inf` for `n >= complete[b, t]`) in a single Metal kernel launch across
`B >= 1` (`grid.z = b`), loading each `[BN=64, D=128]` pooled BF16 key tile once into
threadgroup SRAM across all 4 heads and never allocating the `[B, 4, T, N]` FP32 score tensor.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import math
from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared.hw_check import host_phys_memory_bytes
from fast_shared.kv_quant import estimate_uma_headroom_bytes
from fast_shared.topk_metal import (
    _argpartition_topk_fallback,
    _float32_to_ord32_mlx,
    hist11_fp16bin_topk_f32_metal,
    should_use_hist11_topk_metal,
)

QSA_INDEXER_METAL_HEADS: int = 4
QSA_INDEXER_METAL_HEAD_DIM: int = 128
QSA_INDEXER_METAL_MIN_T: int = 32
QSA_INDEXER_METAL_MIN_N: int = 1024
QSA_INDEXER_METAL_MIN_BT: int = 64
QSA_INDEXER_MAX_T_CHUNK: int = 256
QSA_INDEXER_MAX_SCRATCH_BYTES: int = 8 * 1024 * 1024
QSA_INDEXER_MAX_SCRATCH_CAP_BYTES: int = 128 * 1024 * 1024

_QSA_INDEXER_DETERMINISTIC: ContextVar[bool] = ContextVar(
    "_QSA_INDEXER_DETERMINISTIC", default=False
)


def is_qsa_indexer_deterministic() -> bool:
    """Return True when the current execution context disables live UMA headroom scaling."""
    return bool(_QSA_INDEXER_DETERMINISTIC.get())


@contextmanager
def qsa_indexer_deterministic_scope(enabled: bool = True) -> Iterator[None]:
    """Pin QSA indexer scratch config to static host-bucket caps (zero live UMA probe)."""
    tok = _QSA_INDEXER_DETERMINISTIC.set(bool(enabled))
    try:
        yield
    finally:
        _QSA_INDEXER_DETERMINISTIC.reset(tok)

_QSA_INDEXER_MIN_SCRATCH_BYTES: int = 4096
_QSA_INDEXER_SCRATCH_STEP_BYTES: int = 8 * 1024 * 1024
_QSA_INDEXER_HEADROOM_DIVISOR: int = 32
_QSA_INDEXER_FALLBACK_SCRATCH_MULT: int = 6
_HOST_BUCKET_16G_BYTES: int = (33 << 30) // 2  # 16.5 GiB (covers 8/16 GB decimal & binary)
_HOST_BUCKET_24G_BYTES: int = 28 << 30         # 28 GiB (covers 24 GB decimal & binary)
_HOST_BUCKET_36G_BYTES: int = 40 << 30         # 40 GiB (covers 36 GB decimal & binary)
_INT32_MAX: int = 0x7FFFFFFF
_INV_SQRT_128: float = 1.0 / math.sqrt(128.0)
_METAL_AVAILABLE: bool | None = None


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def resolve_qsa_indexer_scratch_config(
    *,
    max_scratch_bytes: int | None = None,
    max_t_chunk: int | None = None,
    host_bytes: int | None = None,
    uma_headroom_bytes: int | None = None,
    used_bytes: int | None = None,
    available_bytes: int | None = None,
    deterministic: bool | None = None,
) -> tuple[int, int]:
    """Resolve `(max_scratch_bytes, max_t_chunk)` for chunked QSA indexer selection (`fs-2bq2`).

    Explicit integer overrides are validated (rejecting booleans/non-integers and values `< 1`)
    and returned verbatim. When `max_scratch_bytes` is `None`, scales adaptively from the host
    memory bucket and Two-Cap UMA headroom (`fast_shared.kv_quant.estimate_uma_headroom_bytes`),
    using an `8 MiB` (`QSA_INDEXER_MAX_SCRATCH_BYTES`) floor on `<= 16 GB` hosts or under memory
    pressure (so score scratch stays at `8 MiB` even if `headroom < 256 MiB`), and capping at
    `32 MiB` (`24 GB`), `64 MiB` (`36 GB`), and `128 MiB` (`48 GB+`) so `T_c` stays `128–256`
    through `512K` context on `36/48 GB` hosts while staying `<= headroom // 32` above the floor
    (`<= ~2x` including `hist11` Top-K scratch, or `~6x` on the non-`hist11` `uint64` fallback).
    """
    resolved_t = (
        QSA_INDEXER_MAX_T_CHUNK
        if max_t_chunk is None
        else _require_int(max_t_chunk, "max_t_chunk", minimum=1)
    )
    if max_scratch_bytes is not None:
        return _require_int(max_scratch_bytes, "max_scratch_bytes", minimum=1), resolved_t

    eff_host = (
        _require_int(host_bytes, "host_bytes", minimum=0)
        if host_bytes is not None
        else max(0, int(host_phys_memory_bytes(default=0)))
    )
    eff_headroom = (
        None
        if uma_headroom_bytes is None
        else _require_int(uma_headroom_bytes, "uma_headroom_bytes", minimum=0)
    )
    eff_used = None if used_bytes is None else _require_int(used_bytes, "used_bytes", minimum=0)
    eff_avail = (
        None
        if available_bytes is None
        else _require_int(available_bytes, "available_bytes", minimum=0)
    )

    if eff_host <= _HOST_BUCKET_16G_BYTES:
        bucket_cap = QSA_INDEXER_MAX_SCRATCH_BYTES
    elif eff_host <= _HOST_BUCKET_24G_BYTES:
        bucket_cap = 32 * 1024 * 1024
    elif eff_host <= _HOST_BUCKET_36G_BYTES:
        bucket_cap = 64 * 1024 * 1024
    else:
        bucket_cap = QSA_INDEXER_MAX_SCRATCH_CAP_BYTES

    if bucket_cap <= QSA_INDEXER_MAX_SCRATCH_BYTES:
        return QSA_INDEXER_MAX_SCRATCH_BYTES, resolved_t

    eff_det = (
        bool(_QSA_INDEXER_DETERMINISTIC.get())
        if deterministic is None
        else bool(deterministic)
    )
    if eff_det and eff_headroom is None:
        return bucket_cap, resolved_t

    if eff_headroom is not None:
        headroom = eff_headroom
    elif host_bytes is not None or eff_used is not None or eff_avail is not None:
        headroom = estimate_uma_headroom_bytes(
            host_bytes=eff_host if host_bytes is not None else None,
            used_bytes=eff_used,
            available_bytes=eff_avail,
            respect_env=(host_bytes is None),
        )
    else:
        headroom = estimate_uma_headroom_bytes()

    headroom_cap = max(0, int(headroom)) // _QSA_INDEXER_HEADROOM_DIVISOR
    headroom_cap = (
        headroom_cap // _QSA_INDEXER_SCRATCH_STEP_BYTES
    ) * _QSA_INDEXER_SCRATCH_STEP_BYTES
    return max(QSA_INDEXER_MAX_SCRATCH_BYTES, min(bucket_cap, headroom_cap)), resolved_t


def _is_gpu_metal() -> bool:
    global _METAL_AVAILABLE
    if mx.default_device() != mx.gpu:
        return False
    if _METAL_AVAILABLE is None:
        _METAL_AVAILABLE = bool(mx.metal.is_available())
    return _METAL_AVAILABLE


def should_use_qsa_indexer_score_metal(query: mx.array, pooled: mx.array) -> bool:
    """Return True when the fused BF16 `simdgroup_matrix` 4-head indexer kernel applies."""
    if not _is_gpu_metal():
        return False
    if query.ndim != 4 or pooled.ndim != 3:
        return False
    if query.dtype != mx.bfloat16 or pooled.dtype != mx.bfloat16:
        return False
    b_q, h_q, t_q, d_q = (int(x) for x in query.shape)
    b_k, n_k, d_k = (int(x) for x in pooled.shape)
    if (
        b_q < 1
        or b_q != b_k
        or h_q != QSA_INDEXER_METAL_HEADS
        or d_q != QSA_INDEXER_METAL_HEAD_DIM
        or d_k != QSA_INDEXER_METAL_HEAD_DIM
        or n_k < QSA_INDEXER_METAL_MIN_N
    ):
        return False
    return t_q >= QSA_INDEXER_METAL_MIN_T or (b_q * t_q) >= QSA_INDEXER_METAL_MIN_BT


@lru_cache(maxsize=2)
def _build_qsa_indexer_score_bf16_mma_kernel():
    """BM=32, BN=64, 4 simdgroups (16x32/SG), `simdgroup_matrix<bfloat, 8, 8>` -> `float` acc."""
    header = f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
constant constexpr float INV_SQRT_128 = {_INV_SQRT_128:.10f}f;
inline void _qsa_sg_load_bf8x8(
    thread simdgroup_matrix<bfloat, 8, 8>& m,
    const device bfloat* ptr,
    ulong stride,
    uint /*my_row*/,
    uint /*my_col*/
) {{
    simdgroup_load(m, ptr, stride);
}}
inline void _qsa_sg_load_bf8x8(
    thread simdgroup_matrix<bfloat, 8, 8>& m,
    const constant bfloat* ptr,
    ulong stride,
    uint my_row,
    uint my_col
) {{
    const ulong off = ulong(my_row) * stride + ulong(my_col);
    m.thread_elements()[0] = ptr[off];
    m.thread_elements()[1] = ptr[off + 1ul];
}}
"""
    source = """
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint D = 128u;
    constexpr uint K_STRIDE = 136u;   // bank-padded bfloat stride (64 * 136 * 2B = 17.0 KiB)

    const uint tid = thread_position_in_threadgroup.x;   // 0..127
    const uint sg = simdgroup_index_in_threadgroup;      // 0..3
    const uint lane = thread_index_in_simdgroup;         // 0..31
    const uint n0 = threadgroup_position_in_grid.x * BN;
    const uint t0 = threadgroup_position_in_grid.y * BM;
    const uint b_idx = threadgroup_position_in_grid.z;

    const uint T = uint(Q_shape[2]);
    const uint N = uint(K_shape[1]);
    if (t0 >= T || n0 >= N) return;

    const uint tmax = min(BM, T - t0);
    const uint nmax = min(BN, N - n0);

    threadgroup int comp_sh[BM];
    if (tid < BM) {
        comp_sh[tid] = (tid < tmax) ? complete[size_t(b_idx) * size_t(T) + size_t(t0 + tid)] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Causal early-exit: skip Q/K loads & MMA completely when every row in the tile masks n >= n0.
    int max_comp = simd_max(comp_sh[lane]);
    if (int(n0) >= max_comp) {
        for (uint idx = tid; idx < tmax * nmax; idx += 128u) {
            uint tr = idx / nmax;
            uint nc = idx - tr * nmax;
            scores[
                size_t(b_idx) * size_t(T) * size_t(N)
                + size_t(t0 + tr) * size_t(N)
                + size_t(n0 + nc)
            ] = -INFINITY;
        }
        return;
    }

    // K_sh[64][136] bfloat (17.0 KiB) + sg_out[4][16][32] float (8.0 KiB) = 25.0 KiB SRAM.
    threadgroup bfloat K_sh[BN * K_STRIDE];
    threadgroup float sg_out[4 * 512];

    auto k_base = K + size_t(b_idx) * size_t(N) * size_t(D);
    const uint k_row_in_step = tid >> 4;
    const uint k_col0 = (tid & 15u) * 8u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        uint nr = s * 8u + k_row_in_step;
        uint dst = nr * K_STRIDE + k_col0;
        if (nr < nmax) {
            auto src = k_base + size_t(n0 + nr) * size_t(D) + size_t(k_col0);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) K_sh[dst + c] = src[c];
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) K_sh[dst + c] = bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const bool full_m = (sg_m * 16u + 16u) <= tmax;
    const uint qid = lane >> 2;
    const uint my_row = (qid & 4u) + ((lane >> 1) & 3u);
    const uint my_col = ((qid & 2u) << 1) + ((lane & 1u) << 1);

    float relu_sum[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) relu_sum[i] = 0.0f;

    const size_t q_b_off = size_t(b_idx) * size_t(4u) * size_t(T) * size_t(D);
    const uint k_c0 = (sg_n * 32u + 0u) * K_STRIDE;
    const uint k_c1 = (sg_n * 32u + 8u) * K_STRIDE;
    const uint k_c2 = (sg_n * 32u + 16u) * K_STRIDE;
    const uint k_c3 = (sg_n * 32u + 24u) * K_STRIDE;
    threadgroup float* my_out = &sg_out[sg * 512u];

    for (uint h = 0u; h < 4u; ++h) {
        auto qh_base = Q + q_b_off + size_t(h) * size_t(T) * size_t(D);

        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        if (full_m) {
            auto q_r0 = qh_base + size_t(t0 + sg_m * 16u + 0u) * size_t(D);
            auto q_r1 = qh_base + size_t(t0 + sg_m * 16u + 8u) * size_t(D);
            #pragma unroll
            for (uint k = 0u; k < D; k += 8u) {
                simdgroup_matrix<bfloat, 8, 8> mq0, mq1;
                simdgroup_matrix<bfloat, 8, 8> mk0, mk1, mk2, mk3;
                _qsa_sg_load_bf8x8(mq0, q_r0 + k, D, my_row, my_col);
                _qsa_sg_load_bf8x8(mq1, q_r1 + k, D, my_row, my_col);
                simdgroup_load(mk0, &K_sh[k_c0 + k], K_STRIDE, ulong2(0, 0), true);
                simdgroup_load(mk1, &K_sh[k_c1 + k], K_STRIDE, ulong2(0, 0), true);
                simdgroup_load(mk2, &K_sh[k_c2 + k], K_STRIDE, ulong2(0, 0), true);
                simdgroup_load(mk3, &K_sh[k_c3 + k], K_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, mq0, mk0, acc00);
                simdgroup_multiply_accumulate(acc01, mq0, mk1, acc01);
                simdgroup_multiply_accumulate(acc02, mq0, mk2, acc02);
                simdgroup_multiply_accumulate(acc03, mq0, mk3, acc03);
                simdgroup_multiply_accumulate(acc10, mq1, mk0, acc10);
                simdgroup_multiply_accumulate(acc11, mq1, mk1, acc11);
                simdgroup_multiply_accumulate(acc12, mq1, mk2, acc12);
                simdgroup_multiply_accumulate(acc13, mq1, mk3, acc13);
            }
        } else {
            // Bounded BK=32 staging inside my_out (16 * 32 bfloats = 1,024 B <= 2,048 B).
            threadgroup bfloat* q_pad = (threadgroup bfloat*)my_out;
            #pragma unroll
            for (uint bk = 0u; bk < D; bk += 32u) {
                for (uint idx = lane; idx < 16u * 32u; idx += 32u) {
                    uint r = idx >> 5;
                    uint c = idx & 31u;
                    uint tr = sg_m * 16u + r;
                    q_pad[idx] = (tr < tmax)
                        ? qh_base[size_t(t0 + tr) * size_t(D) + size_t(bk + c)]
                        : bfloat(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<bfloat, 8, 8> mq0, mq1;
                    simdgroup_matrix<bfloat, 8, 8> mk0, mk1, mk2, mk3;
                    simdgroup_load(mq0, &q_pad[0u * 32u + kk], 32u);
                    simdgroup_load(mq1, &q_pad[8u * 32u + kk], 32u);
                    simdgroup_load(mk0, &K_sh[k_c0 + bk + kk], K_STRIDE, ulong2(0, 0), true);
                    simdgroup_load(mk1, &K_sh[k_c1 + bk + kk], K_STRIDE, ulong2(0, 0), true);
                    simdgroup_load(mk2, &K_sh[k_c2 + bk + kk], K_STRIDE, ulong2(0, 0), true);
                    simdgroup_load(mk3, &K_sh[k_c3 + bk + kk], K_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc00, mq0, mk0, acc00);
                    simdgroup_multiply_accumulate(acc01, mq0, mk1, acc01);
                    simdgroup_multiply_accumulate(acc02, mq0, mk2, acc02);
                    simdgroup_multiply_accumulate(acc03, mq0, mk3, acc03);
                    simdgroup_multiply_accumulate(acc10, mq1, mk0, acc10);
                    simdgroup_multiply_accumulate(acc11, mq1, mk1, acc11);
                    simdgroup_multiply_accumulate(acc12, mq1, mk2, acc12);
                    simdgroup_multiply_accumulate(acc13, mq1, mk3, acc13);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        simdgroup_store(acc00, my_out + 0u * 32u + 0u, 32u);
        simdgroup_store(acc01, my_out + 0u * 32u + 8u, 32u);
        simdgroup_store(acc02, my_out + 0u * 32u + 16u, 32u);
        simdgroup_store(acc03, my_out + 0u * 32u + 24u, 32u);
        simdgroup_store(acc10, my_out + 8u * 32u + 0u, 32u);
        simdgroup_store(acc11, my_out + 8u * 32u + 8u, 32u);
        simdgroup_store(acc12, my_out + 8u * 32u + 16u, 32u);
        simdgroup_store(acc13, my_out + 8u * 32u + 24u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            relu_sum[r] += metal::max(my_out[r * 32u + lane], 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced 32-lane row stores (full 128B cache lines).
    const uint col_local = sg_n * 32u + lane;
    if (col_local < nmax) {
        const uint n_glob = n0 + col_local;
        const size_t out_b_off = size_t(b_idx) * size_t(T) * size_t(N) + size_t(n_glob);
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            uint tr = sg_m * 16u + r;
            if (tr < tmax) {
                float val = (int(n_glob) < comp_sh[tr])
                    ? (relu_sum[r] * INV_SQRT_128)
                    : -INFINITY;
                scores[out_b_off + size_t(t0 + tr) * size_t(N)] = val;
            }
        }
    }
    """
    return mx.fast.metal_kernel(
        name="fast_qwen4_qsa_indexer_score_bf16_mma",
        input_names=["Q", "K", "complete"],
        output_names=["scores"],
        header=header,
        source=source,
    )


def _reference_score_and_mask(
    query: mx.array,
    pooled: mx.array,
    complete: mx.array,
) -> mx.array:
    scores = (
        query.astype(mx.float32)  # guard: allow-fp32
        @ pooled.astype(mx.float32).transpose(0, 2, 1)[:, None]  # guard: allow-fp32
    )
    scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(int(query.shape[-1]))
    steps = mx.arange(int(pooled.shape[1]), dtype=mx.int32)
    return mx.where(steps < complete[..., None], scores, -mx.inf)


def fused_qsa_indexer_score_and_mask_metal(
    query: mx.array,
    pooled: mx.array,
    complete: mx.array,
    *,
    force_metal: bool = False,
) -> mx.array:
    """Compute reduced `[B, T, N]` FP32 QSA indexer scores with inline ReLU-sum and causal mask.

    Args:
        query: `[B, 4, T, 128]` BF16 post-RoPE indexer queries.
        pooled: `[B, N, 128]` BF16 post-RoPE pooled indexer keys.
        complete: `[B, T]` int32 valid causal block counts per `(b, t)`.
        force_metal: Bypass size thresholds when Metal GPU is active (for parity tests).
    """
    if query.ndim != 4 or pooled.ndim != 3:
        raise ValueError(
            f"Expected query [B, H, T, D] and pooled [B, N, D]; got {query.shape}, {pooled.shape}"
        )
    b_sz, h_sz, t_sz, d_sz = (int(x) for x in query.shape)
    b_k, n_sz, d_k = (int(x) for x in pooled.shape)
    if b_sz != b_k or d_sz != d_k:
        raise ValueError(f"Mismatched query {query.shape} and pooled {pooled.shape}")
    if tuple(int(x) for x in complete.shape) != (b_sz, t_sz):
        raise ValueError(
            f"Expected complete shape {(b_sz, t_sz)}, got {complete.shape}"
        )
    if b_sz == 0 or t_sz == 0 or n_sz == 0:
        return mx.full((b_sz, t_sz, n_sz), -mx.inf, dtype=mx.float32)  # guard: allow-fp32

    eligible = (
        _is_gpu_metal()
        and query.dtype == mx.bfloat16
        and pooled.dtype == mx.bfloat16
        and h_sz == QSA_INDEXER_METAL_HEADS
        and d_sz == QSA_INDEXER_METAL_HEAD_DIM
    )
    use_metal = eligible if force_metal else should_use_qsa_indexer_score_metal(query, pooled)
    if not use_metal:
        return _reference_score_and_mask(query, pooled, complete)

    q_c = mx.contiguous(query)
    k_c = mx.contiguous(pooled)
    comp_c = mx.contiguous(complete.astype(mx.int32))
    n_tg_x = (n_sz + 63) // 64
    n_tg_y = (t_sz + 31) // 32
    (scores,) = _build_qsa_indexer_score_bf16_mma_kernel()(  # guard: allow-fp32
        inputs=[q_c, k_c, comp_c],
        output_shapes=[(b_sz, t_sz, n_sz)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * 128, n_tg_y, b_sz),
        threadgroup=(128, 1, 1),
    )
    return scores


def _topk_tile_scratch_bytes(n_rows: int, n_cols: int, k: int) -> int:
    """Estimate unevaluated scratch bytes for scoring + selecting top-`k` on `[1, n_rows, n_cols]`."""
    base = n_rows * n_cols * 4
    if n_cols <= k or should_use_hist11_topk_metal(n_rows, n_cols, k):
        return base
    return base * _QSA_INDEXER_FALLBACK_SCRATCH_MULT


def _mx_complete_to_i32(complete: mx.array, n_sz: int) -> mx.array:
    """Validate integer dtype and clamp `complete` into `[0, min(n_sz, INT32_MAX)]` as `int32`."""
    if not mx.issubdtype(complete.dtype, mx.integer):
        raise TypeError(f"complete must have integer dtype, got {complete.dtype}")
    hi = min(n_sz, _INT32_MAX)
    if complete.dtype == mx.int32:
        return mx.clip(complete, 0, hi)
    if complete.dtype == mx.uint64:
        return mx.minimum(complete, mx.array(hi, dtype=mx.uint64)).astype(mx.int32)
    return mx.clip(complete.astype(mx.int64), 0, hi).astype(mx.int32)


def _select_topk_from_scores(
    scores: mx.array,
    complete: mx.array,
    k: int,
) -> mx.array:
    """Select exact top-`k` valid block indices `< complete` from `[B, T, N]` FP32 scores."""
    n_rows = int(scores.shape[0]) * int(scores.shape[1])
    n_cols = int(scores.shape[2])
    if should_use_hist11_topk_metal(n_rows, n_cols, k):
        return hist11_fp16bin_topk_f32_metal(scores, complete, k=k, stable_ties=True)
    return _argpartition_topk_fallback(scores, complete, k, stable_ties=True)


def _stream_topk_over_n_tiles(
    q_slice: mx.array,
    k_slice: mx.array,
    comp_slice: mx.array,
    *,
    k: int,
    n_eff: int,
    n_chunk: int,
    force_metal: bool,
) -> mx.array:
    """AttnEx-style streaming Top-K over `N` tiles `[ns, ne)` with bounded `[1, T_c, n_chunk]` scratch."""
    t_c = int(q_slice.shape[2])
    run_vals = mx.full((1, t_c, k), -mx.inf, dtype=mx.float32)  # guard: allow-fp32
    run_idx = mx.full((1, t_c, k), -1, dtype=mx.int32)
    zero_u32 = mx.array(0, dtype=mx.uint32)
    zero_i32 = mx.array(0, dtype=mx.int32)
    neg_one = mx.array(-1, dtype=mx.int32)
    shift32 = mx.array(32, dtype=mx.uint64)
    for ns in range(0, n_eff, n_chunk):
        ne = min(n_eff, ns + n_chunk)
        n_len = ne - ns
        comp_rel = mx.minimum(mx.maximum(mx.maximum(comp_slice, 0) - ns, 0), n_len)
        tile_sc = fused_qsa_indexer_score_and_mask_metal(
            q_slice,
            k_slice[:, ns:ne, :],
            comp_rel,
            force_metal=force_metal,
        )
        if n_len <= k:
            tile_idx_rel = mx.broadcast_to(
                mx.arange(n_len, dtype=mx.int32)[None, None, :], (1, t_c, n_len)
            )
            valid_rel = tile_idx_rel < comp_rel[..., None]
            tile_vals = mx.where(valid_rel, tile_sc, -mx.inf)
            tile_idx = mx.where(valid_rel, tile_idx_rel + ns, neg_one)
        else:
            tile_idx_rel = _select_topk_from_scores(tile_sc, comp_rel, k)
            valid_rel = tile_idx_rel >= 0
            safe_rel = mx.where(valid_rel, tile_idx_rel, zero_i32)
            tile_vals = mx.where(
                valid_rel,
                mx.take_along_axis(tile_sc, safe_rel, axis=-1),
                -mx.inf,
            )
            tile_idx = mx.where(valid_rel, tile_idx_rel + ns, neg_one)
        del tile_sc

        # Pack `(ord32, global_idx)` so equal-score ties break deterministically toward the
        # highest index (matching `stable_ties=True`) and valid `-inf` outranks invalid `-1` (`0u`).
        cand_vals = mx.concatenate([run_vals, tile_vals], axis=-1)
        cand_idx = mx.concatenate([run_idx, tile_idx], axis=-1)
        cand_valid = cand_idx >= 0
        cand_ord = mx.where(cand_valid, _float32_to_ord32_mlx(cand_vals), zero_u32)
        cand_safe_idx = mx.where(cand_valid, cand_idx, zero_i32).astype(mx.uint64)
        cand_key = (cand_ord.astype(mx.uint64) << shift32) | cand_safe_idx
        pick = mx.argpartition(cand_key, kth=-k, axis=-1)[..., -k:]
        run_vals = mx.take_along_axis(cand_vals, pick, axis=-1)
        run_idx = mx.take_along_axis(cand_idx, pick, axis=-1)
        mx.eval(run_vals, run_idx)  # guard: allow-eval
    return run_idx


def _normalize_host_complete(
    value: Any,
    name: str,
    b_sz: int,
    t_sz: int,
) -> int | np.ndarray | list[list[int]]:
    """Validate and normalize host-resident `complete` counts without invoking `np.asarray`."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must contain integers, got {type(value).__name__}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.dtype.kind not in "iu":
            raise TypeError(f"{name} must have integer dtype, got {value.dtype}")
        if value.shape != (b_sz, t_sz):
            raise ValueError(f"Expected {name} shape {(b_sz, t_sz)}, got {value.shape}")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) == 0:
            if b_sz == 0:
                return []
            if b_sz == 1 and t_sz == 0:
                return [[]]
            raise ValueError(f"Expected {name} shape {(b_sz, t_sz)}, got length 0")
        first = value[0]
        if b_sz == 1 and (
            isinstance(first, (bool, np.bool_, int, np.integer))
            or not isinstance(first, (Sequence, np.ndarray))
            or isinstance(first, (str, bytes, bytearray))
        ):
            if len(value) != t_sz:
                raise ValueError(
                    f"Expected {name} shape {(b_sz, t_sz)} (or length {t_sz} for B=1), got length {len(value)}"
                )
            return [[_require_int(v, f"{name}[{j}]") for j, v in enumerate(value)]]
        if len(value) != b_sz:
            raise ValueError(f"Expected {name} shape {(b_sz, t_sz)}, got outer length {len(value)}")
        rows: list[list[int]] = []
        for bi, row in enumerate(value):
            if not isinstance(row, (Sequence, np.ndarray)) or isinstance(row, (str, bytes, bytearray)):
                raise TypeError(
                    f"{name}[{bi}] must be a sequence of integers, got {type(row).__name__}"
                )
            if isinstance(row, np.ndarray) and (row.dtype == np.bool_ or row.dtype.kind not in "iu"):
                raise TypeError(f"{name}[{bi}] must have integer dtype, got {row.dtype}")
            if len(row) != t_sz:
                raise ValueError(f"Expected {name}[{bi}] length {t_sz}, got {len(row)}")
            rows.append([_require_int(v, f"{name}[{bi}][{j}]") for j, v in enumerate(row)])
        return rows
    raise TypeError(
        f"{name} must be an mx.array, ndarray, integer, or integer sequence; got {type(value).__name__}"
    )


def _normalize_max_complete(value: Any, b_sz: int, n_sz: int) -> list[int]:
    """Normalize a scalar or per-batch host upper bound on `complete` counts."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("max_complete must be an integer or sequence of integers, got bool")
    if isinstance(value, (int, np.integer)):
        return [min(n_sz, int(value))] * b_sz
    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, (str, bytes, bytearray)):
        if isinstance(value, np.ndarray):
            if value.dtype == np.bool_ or value.dtype.kind not in "iu":
                raise TypeError(f"max_complete must have integer dtype, got {value.dtype}")
            if value.ndim != 1:
                raise ValueError(f"Expected 1D max_complete ndarray, got shape {value.shape}")
        if len(value) != b_sz:
            raise ValueError(f"Expected max_complete length {b_sz}, got {len(value)}")
        return [min(n_sz, _require_int(v, f"max_complete[{bi}]")) for bi, v in enumerate(value)]
    raise TypeError(
        f"max_complete must be an integer or sequence of integers, got {type(value).__name__}"
    )


def _host_complete_to_mx(
    host_complete: int | np.ndarray | list[list[int]],
    b_sz: int,
    t_sz: int,
    n_sz: int,
) -> mx.array:
    hi = min(n_sz, _INT32_MAX)
    if isinstance(host_complete, int):
        return mx.full((b_sz, t_sz), max(0, min(host_complete, hi)), dtype=mx.int32)
    if isinstance(host_complete, np.ndarray):
        return mx.array(host_complete.clip(0, hi).astype(np.int32, copy=False), dtype=mx.int32)
    return mx.array(
        [[max(0, min(v, hi)) for v in row] for row in host_complete],
        dtype=mx.int32,
    )


def fused_qsa_indexer_select_topk_metal(
    query: mx.array,
    pooled: mx.array,
    complete: mx.array | np.ndarray | Sequence[Sequence[int]] | Sequence[int] | int,
    *,
    k: int,
    max_t_chunk: int | None = None,
    max_scratch_bytes: int | None = None,
    stream_n_chunk: int | None = None,
    complete_host: np.ndarray | Sequence[Sequence[int]] | Sequence[int] | int | None = None,
    max_complete: int | Sequence[int] | None = None,
    force_metal: bool = False,
) -> mx.array:
    """Chunked (`T_c <= 256`) + causal upper-tile-skip + AttnEx streaming Top-K block selection (`fs-1wj2`, `fs-2bq2`).

    Prevents `[B, T, N]` (`16 GiB` at `128K`) FP32 score-matrix OOMs by bounding peak intermediate
    indexer score scratch to `<= max_scratch_bytes` (when omitted, resolved adaptively from Two-Cap
    UMA headroom via :func:`resolve_qsa_indexer_scratch_config`: `8 MiB`
    `QSA_INDEXER_MAX_SCRATCH_BYTES` floor on `<= 16 GB` hosts or under memory pressure, up to
    `32 MiB` on `24 GB`, `64 MiB` on `36 GB`, and `128 MiB` on `48 GB+`; `<= ~2x` including
    `hist11` Top-K scratch, or `~6x` on the non-`hist11` `uint64` `argpartition` fallback, which
    is weighted into pending-tile flushes). Assembles `[B, T, k]` strictly on device via tile
    concatenation (zero per-tile GPU->CPU `np.asarray` copies) and avoids the upfront host read of
    `complete` when counts are already supplied on host (`complete` as an `int`/sequence/`ndarray`).
    When `complete` is an `mx.array`, callers may pass at most one of `complete_host` or
    `max_complete` as **trusted host upper bounds** (`>= complete`) used solely for chunk sizing
    and causal upper-tile skipping (exact masking still reads `complete`); passing either alongside
    a non-`mx.array` `complete` raises `ValueError`. Preserves exact `stable_ties=True` Top-K block
    parity across `B >= 1` and `L = 2K..1M+`.
    """
    k_int = _require_int(k, "k", minimum=1)
    if stream_n_chunk is not None:
        eff_stream_n = _require_int(stream_n_chunk, "stream_n_chunk", minimum=1)
    else:
        eff_stream_n = None
    if max_t_chunk is not None:
        _require_int(max_t_chunk, "max_t_chunk", minimum=1)
    if max_scratch_bytes is not None:
        _require_int(max_scratch_bytes, "max_scratch_bytes", minimum=1)
    if complete_host is not None and max_complete is not None:
        raise ValueError("Pass at most one of complete_host and max_complete")

    if query.ndim != 4 or pooled.ndim != 3:
        raise ValueError(
            f"Expected query [B, H, T, D] and pooled [B, N, D]; got {query.shape}, {pooled.shape}"
        )
    b_sz, _h_sz, t_sz, d_sz = (int(x) for x in query.shape)
    b_k, n_sz, d_k = (int(x) for x in pooled.shape)
    if b_sz != b_k or d_sz != d_k:
        raise ValueError(f"Mismatched query {query.shape} and pooled {pooled.shape}")

    complete_is_mx = isinstance(complete, mx.array)
    host_complete: int | np.ndarray | list[list[int]] | None = None
    if complete_is_mx:
        if not mx.issubdtype(complete.dtype, mx.integer):
            raise TypeError(f"complete must have integer dtype, got {complete.dtype}")
        if tuple(int(x) for x in complete.shape) != (b_sz, t_sz):
            raise ValueError(f"Expected complete shape {(b_sz, t_sz)}, got {complete.shape}")
        if complete_host is not None:
            host_complete = _normalize_host_complete(complete_host, "complete_host", b_sz, t_sz)
    else:
        if complete_host is not None or max_complete is not None:
            raise ValueError(
                "complete_host and max_complete may only be passed when complete is an mx.array"
            )
        host_complete = _normalize_host_complete(complete, "complete", b_sz, t_sz)

    row_upper_bounds = (
        _normalize_max_complete(max_complete, b_sz, n_sz) if max_complete is not None else None
    )

    if b_sz == 0 or t_sz == 0 or n_sz == 0:
        return mx.full((b_sz, t_sz, k_int), -1, dtype=mx.int32)

    if not complete_is_mx and isinstance(host_complete, int):
        clamped_c = min(host_complete, n_sz)
        if clamped_c <= 0:
            return mx.full((b_sz, t_sz, k_int), -1, dtype=mx.int32)
        if clamped_c <= k_int:
            idx_1d = mx.arange(k_int, dtype=mx.int32)
            row_1d = mx.where(idx_1d < clamped_c, idx_1d, mx.array(-1, dtype=mx.int32))
            return mx.contiguous(mx.broadcast_to(row_1d[None, None, :], (b_sz, t_sz, k_int)))

    if n_sz <= k_int:
        comp_mx = (
            _mx_complete_to_i32(complete, n_sz)
            if complete_is_mx
            else _host_complete_to_mx(host_complete, b_sz, t_sz, n_sz)  # type: ignore[arg-type]
        )
        idx_k = mx.arange(k_int, dtype=mx.int32)[None, None, :]
        return mx.where(idx_k < comp_mx[..., None], idx_k, mx.array(-1, dtype=mx.int32))

    # Avoid probing live UMA headroom on tiny calls that always fit in the 8 MiB floor.
    full_score_bytes = b_sz * t_sz * n_sz * 4
    if max_scratch_bytes is None and eff_stream_n is None and full_score_bytes <= QSA_INDEXER_MAX_SCRATCH_BYTES:
        comp_mx = (
            _mx_complete_to_i32(complete, n_sz)
            if complete_is_mx
            else _host_complete_to_mx(host_complete, b_sz, t_sz, n_sz)  # type: ignore[arg-type]
        )
        scores = fused_qsa_indexer_score_and_mask_metal(
            query, pooled, comp_mx, force_metal=force_metal
        )
        return _select_topk_from_scores(scores, comp_mx, k_int)

    resolved_scratch, resolved_t_chunk = resolve_qsa_indexer_scratch_config(
        max_scratch_bytes=max_scratch_bytes,
        max_t_chunk=max_t_chunk,
    )
    t_cap = max(1, min(resolved_t_chunk, t_sz))
    budget = max(_QSA_INDEXER_MIN_SCRATCH_BYTES, resolved_scratch)

    # Fast zero-sync single-shot path when the entire `[B, T, N]` score tensor fits comfortably in budget.
    if eff_stream_n is None and full_score_bytes <= budget:
        comp_mx = (
            _mx_complete_to_i32(complete, n_sz)
            if complete_is_mx
            else _host_complete_to_mx(host_complete, b_sz, t_sz, n_sz)  # type: ignore[arg-type]
        )
        scores = fused_qsa_indexer_score_and_mask_metal(
            query, pooled, comp_mx, force_metal=force_metal
        )
        return _select_topk_from_scores(scores, comp_mx, k_int)

    comp_i32 = (
        mx.contiguous(_mx_complete_to_i32(complete, n_sz))
        if complete_is_mx
        else _host_complete_to_mx(host_complete, b_sz, t_sz, n_sz)  # type: ignore[arg-type]
    )
    if host_complete is None and row_upper_bounds is None:
        host_complete = np.asarray(comp_i32, dtype=np.int32)

    def _slice_max_complete(bi: int, lo: int, hi: int) -> int:
        if row_upper_bounds is not None:
            return row_upper_bounds[bi]
        if isinstance(host_complete, int):
            return min(n_sz, host_complete)
        if isinstance(host_complete, np.ndarray):
            return min(n_sz, int(host_complete[bi, lo:hi].max()))
        assert host_complete is not None
        return min(n_sz, max(host_complete[bi][lo:hi]))

    idx_k_dev: mx.array | None = None
    neg_one_dev: mx.array | None = None
    is_gpu = _is_gpu_metal()
    async_eval = getattr(mx, "async_eval", None)
    pending_tile_evals: list[mx.array] = []
    pending_scratch_bytes = 0
    batch_chunks: list[mx.array] = []

    for bi in range(b_sz):
        q_b = query[bi : bi + 1]
        k_b = pooled[bi : bi + 1]
        c_b = comp_i32[bi : bi + 1]
        row_chunks: list[mx.array] = []
        t0 = 0
        while t0 < t_sz:
            probe_hi = min(t_sz, t0 + t_cap)
            probe_max_c = _slice_max_complete(bi, t0, probe_hi)
            if probe_max_c <= 0:
                row_chunks.append(mx.full((1, probe_hi - t0, k_int), -1, dtype=mx.int32))
                t0 = probe_hi
                continue
            if probe_max_c <= k_int:
                if idx_k_dev is None or neg_one_dev is None:
                    idx_k_dev = mx.arange(k_int, dtype=mx.int32)[None, None, :]
                    neg_one_dev = mx.array(-1, dtype=mx.int32)
                c_sl = mx.minimum(c_b[:, t0:probe_hi], n_sz)
                row_chunks.append(mx.where(idx_k_dev < c_sl[..., None], idx_k_dev, neg_one_dev))
                t0 = probe_hi
                continue

            # Pick largest BM=32-aligned T_c <= t_cap whose `[1, T_c, n_eff]` FP32 score fits in budget.
            raw_t_fit = budget // max(1, probe_max_c * 4)
            if raw_t_fit >= 32:
                t_fit = (raw_t_fit // 32) * 32
            else:
                t_fit = min(32, t_cap)
            t_c = min(t_cap, max(1, t_fit), t_sz - t0)
            t1 = t0 + t_c
            n_eff = _slice_max_complete(bi, t0, t1)
            if n_eff <= 0:
                row_chunks.append(mx.full((1, t_c, k_int), -1, dtype=mx.int32))
                t0 = t1
                continue
            if n_eff <= k_int:
                if idx_k_dev is None or neg_one_dev is None:
                    idx_k_dev = mx.arange(k_int, dtype=mx.int32)[None, None, :]
                    neg_one_dev = mx.array(-1, dtype=mx.int32)
                c_sl = mx.minimum(c_b[:, t0:t1], n_sz)
                row_chunks.append(mx.where(idx_k_dev < c_sl[..., None], idx_k_dev, neg_one_dev))
                t0 = t1
                continue

            q_chunk = q_b[:, :, t0:t1, :]
            c_chunk = c_b[:, t0:t1]
            if eff_stream_n is not None:
                eff_n_chunk = eff_stream_n
            elif (t_c * n_eff * 4) > budget:
                eff_n_chunk = max(k_int, ((budget // max(1, t_c * 4)) // 64) * 64)
            else:
                eff_n_chunk = n_eff

            if eff_n_chunk < n_eff:
                stream_tile_bytes = _topk_tile_scratch_bytes(t_c, eff_n_chunk, k_int)
                if pending_tile_evals and (pending_scratch_bytes + stream_tile_bytes) > budget:
                    mx.eval(*pending_tile_evals)  # guard: allow-eval
                    pending_tile_evals.clear()
                    pending_scratch_bytes = 0
                blk = _stream_topk_over_n_tiles(
                    q_chunk,
                    k_b,
                    c_chunk,
                    k=k_int,
                    n_eff=n_eff,
                    n_chunk=eff_n_chunk,
                    force_metal=force_metal,
                )
            else:
                tile_scratch_bytes = _topk_tile_scratch_bytes(t_c, n_eff, k_int)
                if pending_tile_evals and (pending_scratch_bytes + tile_scratch_bytes) > budget:
                    mx.eval(*pending_tile_evals)  # guard: allow-eval
                    pending_tile_evals.clear()
                    pending_scratch_bytes = 0
                sc = fused_qsa_indexer_score_and_mask_metal(
                    q_chunk,
                    k_b[:, :n_eff, :],
                    c_chunk,
                    force_metal=force_metal,
                )
                blk = _select_topk_from_scores(sc, c_chunk, k_int)
                del sc
                if is_gpu and callable(async_eval):
                    async_eval(blk)
                pending_tile_evals.append(blk)
                pending_scratch_bytes += tile_scratch_bytes
            row_chunks.append(blk)
            t0 = t1
        batch_chunks.append(
            row_chunks[0] if len(row_chunks) == 1 else mx.concatenate(row_chunks, axis=1)
        )
    return batch_chunks[0] if len(batch_chunks) == 1 else mx.concatenate(batch_chunks, axis=0)


__all__ = [
    "QSA_INDEXER_METAL_HEADS",
    "QSA_INDEXER_METAL_HEAD_DIM",
    "QSA_INDEXER_METAL_MIN_BT",
    "QSA_INDEXER_METAL_MIN_N",
    "QSA_INDEXER_METAL_MIN_T",
    "QSA_INDEXER_MAX_T_CHUNK",
    "QSA_INDEXER_MAX_SCRATCH_BYTES",
    "QSA_INDEXER_MAX_SCRATCH_CAP_BYTES",
    "fused_qsa_indexer_score_and_mask_metal",
    "fused_qsa_indexer_select_topk_metal",
    "is_qsa_indexer_deterministic",
    "qsa_indexer_deterministic_scope",
    "resolve_qsa_indexer_scratch_config",
    "should_use_qsa_indexer_score_metal",
]
