"""Zero-materialization fused `simdgroup_matrix` BF16 QSA indexer scorer (`fs-ojyr`).

Computes `sum_{h=0..3} ReLU(Q[b, h, t, :] @ pooled[b, n, :]^T) / sqrt(128)` with inline
causal masking (`-inf` for `n >= complete[b, t]`) in a single Metal kernel launch across
`B >= 1` (`grid.z = b`), loading each `[BN=64, D=128]` pooled BF16 key tile once into
threadgroup SRAM across all 4 heads and never allocating the `[B, 4, T, N]` FP32 score tensor.
"""

from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx
import numpy as np

from fast_shared.topk_metal import (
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

_INV_SQRT_128: float = 1.0 / math.sqrt(128.0)
_METAL_AVAILABLE: bool | None = None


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
    if n_cols < k:
        scores = mx.pad(
            scores,
            [(0, 0), (0, 0), (0, k - n_cols)],
            constant_values=-mx.inf,
        )
    blocks = mx.argpartition(scores, kth=-k, axis=-1)[..., -k:]
    return mx.where(blocks < complete[..., None], blocks.astype(mx.int32), mx.array(-1, dtype=mx.int32))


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
    for ns in range(0, n_eff, n_chunk):
        ne = min(n_eff, ns + n_chunk)
        n_len = ne - ns
        comp_rel = mx.minimum(mx.maximum(comp_slice - ns, 0), n_len)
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
            tile_idx = mx.where(valid_rel, tile_idx_rel + ns, mx.array(-1, dtype=mx.int32))
        else:
            tile_idx_rel = _select_topk_from_scores(tile_sc, comp_rel, k)
            valid_rel = tile_idx_rel >= 0
            safe_rel = mx.where(valid_rel, tile_idx_rel, 0)
            tile_vals = mx.where(
                valid_rel,
                mx.take_along_axis(tile_sc, safe_rel, axis=-1),
                -mx.inf,
            )
            tile_idx = mx.where(valid_rel, tile_idx_rel + ns, mx.array(-1, dtype=mx.int32))

        cand_vals = mx.concatenate([run_vals, tile_vals], axis=-1)
        cand_idx = mx.concatenate([run_idx, tile_idx], axis=-1)
        pick = mx.argpartition(cand_vals, kth=-k, axis=-1)[..., -k:]
        run_vals = mx.take_along_axis(cand_vals, pick, axis=-1)
        run_idx = mx.take_along_axis(cand_idx, pick, axis=-1)
        mx.eval(run_vals, run_idx)  # guard: allow-eval
    return run_idx


def fused_qsa_indexer_select_topk_metal(
    query: mx.array,
    pooled: mx.array,
    complete: mx.array,
    *,
    k: int,
    max_t_chunk: int = QSA_INDEXER_MAX_T_CHUNK,
    max_scratch_bytes: int = QSA_INDEXER_MAX_SCRATCH_BYTES,
    stream_n_chunk: int | None = None,
    force_metal: bool = False,
) -> mx.array:
    """Chunked (`T_c <= 256`) + causal upper-tile-skip + AttnEx streaming Top-K block selection (`fs-1wj2`).

    Prevents `[B, T, N]` (`16 GiB` at `128K`) FP32 score-matrix OOMs by bounding peak intermediate
    indexer scratch to `<= max_scratch_bytes` (`16 MiB` default, `<= 32 MiB` including Top-K scratch)
    while preserving exact Top-K block parity across `B >= 1` and `L = 2K..128K+`.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if query.ndim != 4 or pooled.ndim != 3:
        raise ValueError(
            f"Expected query [B, H, T, D] and pooled [B, N, D]; got {query.shape}, {pooled.shape}"
        )
    b_sz, _h_sz, t_sz, d_sz = (int(x) for x in query.shape)
    b_k, n_sz, d_k = (int(x) for x in pooled.shape)
    if b_sz != b_k or d_sz != d_k:
        raise ValueError(f"Mismatched query {query.shape} and pooled {pooled.shape}")
    if tuple(int(x) for x in complete.shape) != (b_sz, t_sz):
        raise ValueError(f"Expected complete shape {(b_sz, t_sz)}, got {complete.shape}")
    if b_sz == 0 or t_sz == 0 or n_sz == 0:
        return mx.full((b_sz, t_sz, k), -1, dtype=mx.int32)

    t_cap = max(1, min(int(max_t_chunk), t_sz))
    budget = max(4096, int(max_scratch_bytes))
    if stream_n_chunk is not None and int(stream_n_chunk) < 1:
        raise ValueError(f"stream_n_chunk must be >= 1, got {stream_n_chunk}")

    # Fast zero-sync single-shot path when the entire `[B, T, N]` score tensor fits comfortably in budget.
    if stream_n_chunk is None and (b_sz * t_sz * n_sz * 4) <= budget:
        scores = fused_qsa_indexer_score_and_mask_metal(
            query, pooled, complete, force_metal=force_metal
        )
        return _select_topk_from_scores(scores, complete, k)

    comp_i32 = mx.contiguous(complete.astype(mx.int32))
    comp_np = np.asarray(comp_i32, dtype=np.int32)
    idx_k_np = np.arange(k, dtype=np.int32)[None, :]

    # Assemble chunks into a single host buffer while keeping Metal GPU scratch strictly
    # bounded to `<= max_scratch_bytes` (zero `[B, T, k]` Metal doubling from `slice_update`/`concatenate`).
    out_np = np.full((b_sz, t_sz, k), -1, dtype=np.int32)

    for bi in range(b_sz):
        q_b = query[bi : bi + 1]
        k_b = pooled[bi : bi + 1]
        c_b = comp_i32[bi : bi + 1]
        c_b_np = comp_np[bi]
        t0 = 0
        while t0 < t_sz:
            probe_hi = min(t_sz, t0 + t_cap)
            probe_max_c = min(n_sz, int(np.max(c_b_np[t0:probe_hi])))
            if probe_max_c <= 0:
                t0 = probe_hi
                continue
            if probe_max_c <= k:
                c_sl = c_b_np[t0:probe_hi, None]
                out_np[bi, t0:probe_hi] = np.where(idx_k_np < c_sl, idx_k_np, -1)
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
            n_eff = min(n_sz, int(np.max(c_b_np[t0:t1])))
            if n_eff <= 0:
                t0 = t1
                continue
            if n_eff <= k:
                c_sl = c_b_np[t0:t1, None]
                out_np[bi, t0:t1] = np.where(idx_k_np < c_sl, idx_k_np, -1)
                t0 = t1
                continue

            q_chunk = q_b[:, :, t0:t1, :]
            c_chunk = c_b[:, t0:t1]
            if stream_n_chunk is not None:
                eff_n_chunk = int(stream_n_chunk)
            elif (t_c * n_eff * 4) > budget:
                eff_n_chunk = max(k, ((budget // max(1, t_c * 4)) // 64) * 64)
                eff_n_chunk = max(k, eff_n_chunk)
            else:
                eff_n_chunk = n_eff

            if eff_n_chunk < n_eff:
                blk = _stream_topk_over_n_tiles(
                    q_chunk,
                    k_b,
                    c_chunk,
                    k=k,
                    n_eff=n_eff,
                    n_chunk=eff_n_chunk,
                    force_metal=force_metal,
                )
            else:
                sc = fused_qsa_indexer_score_and_mask_metal(
                    q_chunk,
                    k_b[:, :n_eff, :],
                    c_chunk,
                    force_metal=force_metal,
                )
                blk = _select_topk_from_scores(sc, c_chunk, k)
            out_np[bi, t0:t1] = np.asarray(blk[0], dtype=np.int32)
            t0 = t1
    return mx.array(out_np, dtype=mx.int32)


__all__ = [
    "QSA_INDEXER_METAL_HEADS",
    "QSA_INDEXER_METAL_HEAD_DIM",
    "QSA_INDEXER_METAL_MIN_BT",
    "QSA_INDEXER_METAL_MIN_N",
    "QSA_INDEXER_METAL_MIN_T",
    "QSA_INDEXER_MAX_T_CHUNK",
    "QSA_INDEXER_MAX_SCRATCH_BYTES",
    "fused_qsa_indexer_score_and_mask_metal",
    "fused_qsa_indexer_select_topk_metal",
    "should_use_qsa_indexer_score_metal",
]
