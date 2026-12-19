"""Lazy Metal GPU IVF build and fused list-probed register-TopK search (`fs-id6i`).

ZERO top-level `mlx` import: safe to import on Linux x86_64 and under `FAST_SILICON_CPU_ONLY=1`.

Provides:
  1. `build_ivfpq4d_metal(...)`: Streaming `8192`-row chunked Metal GPU IVF build
     (spherical k-means++, PQ4D codebook fit, and fused chunked assignment/FWHT/encode
     eliminating full-corpus `[N, D]` float32 `normed` & `d_c_rot` copies — `-8 GB` at 1M),
     returning a standard `IVFPQ4DIndex`.
  2. `MetalIVFIndex`: Contiguous list-ordered Metal IVF index supporting both `ivf_gw1b` (`4bQ`)
     and `ivf_pq4d` (`half` `8 KiB` TG-SRAM LUT) fused per-subwarp register-TopK search plus
     optional GPU or `Chimera-UMA` zero-copy CPU NEON FP16 rerank.
  3. `search_ivfpq4d_metal(...)`: Drop-in Metal accelerator for any `IVFPQ4DIndex` enforcing the
     measured Apple Silicon UMA auto-routing boundary (`N <= 250_000` and `B < 4` -> CPU IVF;
     `B >= 4` or `N > 250_000` -> Metal IVF).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
import math
from typing import Any, Literal

import numpy as np

from fast_search.codecs.common import (
    DEFAULT_FWHT_SEED,
    _METAL_COMMON_HEADER,
    _cached_fwht_signs,
    _resolve_use_metal,
    fwht128x2_mlx,
    l2_normalize_f32,
    validate_v3_dim,
)
from fast_search.codecs.gw1b import _ORD32_METAL_HELPER
from fast_search.codecs.pq4d import _pq4d_build_lut_mlx
from fast_search.backends.cpu import (
    CpuBackendMode,
    exact_topk_rows,
    pack_pq4d_c16_fastscan_blocks,
    rerank_dense_fp16_candidates_fast,
)
from fast_search.index import validate_vector_space, validate_vector_space_match
from fast_search.vpack import (
    CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES,
    _q_center_fwht_4bq_metal,
    _q_center_fwht_rotate_metal,
    _resolve_rerank_on_cpu,
    final_topk_metal,
    rerank_dense_fp16_batch_metal,
)

METAL_IVF_SMALL_N_THRESHOLD: int = 250_000
METAL_IVF_SMALL_N_MIN_BATCH: int = 4
_PAD_BIAS_F16: np.float16 = np.float16(-65504.0)
_INVALID_U32: int = 0xFFFFFFFF
_POPCOUNT_U8_LUT: np.ndarray = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1
).sum(axis=1, dtype=np.int32)


def _float32_to_ord32_np(scores: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy mirror of Metal `vpack_float_to_ord32` (`NaN -> 0xFFFFFFFF`, `-0.0 == +0.0`)."""
    fb = np.ascontiguousarray(scores, dtype=np.float32).view(np.uint32)
    is_nan = (fb & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    fb_norm = np.where(fb == np.uint32(0x80000000), np.uint32(0), fb)
    is_neg = (fb_norm & np.uint32(0x80000000)) != np.uint32(0)
    ord32 = np.where(is_neg, fb_norm ^ np.uint32(0xFFFFFFFF), fb_norm | np.uint32(0x80000000))
    return np.where(is_nan, np.uint32(0xFFFFFFFF), ord32)


def _pack_ivf_keys_u64(scores_f32: np.ndarray, doc_ids_u32: np.ndarray) -> np.ndarray:
    """Pack `(score_f32, doc_id_u32)` into Metal IVF's descending-score / ascending-ID `uint64` key."""
    ord32 = _float32_to_ord32_np(scores_f32).astype(np.uint64)
    inv_id = (np.uint32(0xFFFFFFFF) - np.asarray(doc_ids_u32, dtype=np.uint32)).astype(np.uint64)
    return (ord32 << np.uint64(32)) | inv_id


def _pack_ivf_keys_u64_mlx(mx: Any, scores_f32: Any, ids_i64: Any) -> Any:
    """Device twin of `_pack_ivf_keys_u64` for `final_topk_metal(..., out_i64=True)` outputs."""
    u32 = mx.uint32
    u64 = mx.uint64
    fb = scores_f32.view(u32)
    is_nan = (fb & mx.array(0x7FFFFFFF, dtype=u32)) > mx.array(0x7F800000, dtype=u32)
    fb_norm = mx.where(fb == mx.array(0x80000000, dtype=u32), mx.array(0, dtype=u32), fb)
    is_neg = (fb_norm & mx.array(0x80000000, dtype=u32)) != mx.array(0, dtype=u32)
    ord32 = mx.where(
        is_neg,
        fb_norm ^ mx.array(0xFFFFFFFF, dtype=u32),
        fb_norm | mx.array(0x80000000, dtype=u32),
    )
    ord32 = mx.where(is_nan, mx.array(0xFFFFFFFF, dtype=u32), ord32)
    valid = ids_i64 >= mx.array(0, dtype=mx.int64)
    safe_ids_u32 = mx.where(valid, ids_i64, mx.array(0, dtype=mx.int64)).astype(u32)
    inv_id = mx.array(0xFFFFFFFF, dtype=u32) - safe_ids_u32
    keys = (ord32.astype(u64) << mx.array(32, dtype=u64)) | inv_id.astype(u64)
    return mx.where(valid, keys, mx.array(0, dtype=u64))


def _device_topk_result(
    mx: Any,
    dev: tuple[Any, Any],
    q_n: int,
    top_k: int,
    was_1d: bool,
    *,
    eval_dev: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Host `(scores, ids)` from `final_topk_metal(..., out_i64=True)` output, padded like `exact_topk_rows`."""
    if eval_dev:
        mx.eval(*dev)  # guard: allow-eval
    out_id = np.array(dev[0], dtype=np.int64, copy=True)
    out_sc = np.array(dev[1], dtype=np.float32, copy=True)
    width = int(out_id.shape[1])
    if width < top_k:
        pad_id = np.full((q_n, top_k), -1, dtype=np.int64)
        pad_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
        pad_id[:, :width] = out_id
        pad_sc[:, :width] = out_sc
        out_id, out_sc = pad_id, pad_sc
    return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)


def _find_saturated_ivf_groups(
    cand_keys_raw: np.ndarray,
    m_per_subwarp: int,
    stage1_k: int,
) -> np.ndarray:
    """Return `[Q, G]` bool mask of subwarp groups whose entire local Top-M survived global Top-K.

    Dr. Top-k Rule-3 delegate certificate (`fs-rtmi` Part C): every valid key is strictly positive
    and unique across a non-SOAR index, so if a group has any slot strictly below the global
    `stage1_k`-th key (or any unfilled `0` slot), none of its discarded entries can enter Top-K.
    Only groups with `min_slot_key > 0` and `min_slot_key >= tau_k` can have dropped a winner.
    """
    keys = np.asarray(cand_keys_raw, dtype=np.uint64)
    if keys.ndim != 2:
        raise ValueError(f"cand_keys_raw must be 2D [Q, G*M], got shape {keys.shape}")
    m = int(m_per_subwarp)
    k = int(stage1_k)
    q_n, n_raw = int(keys.shape[0]), int(keys.shape[1])
    if m <= 0 or n_raw % m != 0:
        raise ValueError(f"n_cand_raw={n_raw} must be a positive multiple of m_per_subwarp={m}")
    n_groups = n_raw // m
    if q_n == 0 or n_groups == 0 or k <= 0:
        return np.zeros((q_n, n_groups), dtype=np.bool_)

    group_min = keys.reshape(q_n, n_groups, m).min(axis=-1)
    if n_raw > k:
        tau_k = np.partition(keys, n_raw - k, axis=-1)[:, n_raw - k : n_raw - k + 1]
    else:
        tau_k = np.zeros((q_n, 1), dtype=np.uint64)
    return (group_min > np.uint64(0)) & (group_min >= tau_k)


def _collect_ivf_group_positions(
    probed_lists_1d: np.ndarray,
    list_offsets: np.ndarray,
    group_id: int,
    n_groups: int,
    *,
    radial: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(positions_i64, list_ids_i64)` visited by subwarp `group_id` in Metal IVF order."""
    pos_chunks: list[np.ndarray] = []
    lid_chunks: list[np.ndarray] = []
    offset = int(group_id)
    stride = int(n_groups)
    for lid_raw in probed_lists_1d:
        lid = int(lid_raw)
        start = int(list_offsets[lid])
        end = int(list_offsets[lid + 1])
        length = end - start
        if length <= 0:
            continue
        if radial:
            if offset < length:
                rel = np.arange(offset, length, stride, dtype=np.int64)
                pos_chunks.append(start + rel)
                lid_chunks.append(np.full(rel.size, lid, dtype=np.int64))
                offset = offset + int(rel.size) * stride - length
            else:
                offset -= length
        elif group_id < length:
            rel = np.arange(group_id, length, stride, dtype=np.int64)
            pos_chunks.append(start + rel)
            lid_chunks.append(np.full(rel.size, lid, dtype=np.int64))
    if not pos_chunks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(pos_chunks), np.concatenate(lid_chunks)


def certify_and_recover_ivf_shortlist(
    cand_keys_raw: np.ndarray,
    cand_sc_raw: np.ndarray,
    cand_id_raw: np.ndarray,
    *,
    m_per_subwarp: int,
    stage1_k: int,
    rescore_group_fn: Callable[[int, int], tuple[np.ndarray, np.ndarray, np.ndarray] | None],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Certify a Metal IVF per-subwarp shortlist and rescan ONLY saturated partitions (`fs-rtmi` Part C).

    `rescore_group_fn(qi, group_id)` returns `(keys_u64, scores_f32, ids_u32)` for ALL positions
    assigned to `group_id` in query `qi`, or `None` when that group visited `<= m_per_subwarp`
    rows (proving no candidates were evicted). Replacing only saturated groups' partial top-M
    slices with their exhaustive rescored rows produces the exact Stage-1 top-`stage1_k` shortlist
    with zero omitted or duplicated candidates in a single pass.
    """
    keys = np.asarray(cand_keys_raw, dtype=np.uint64)
    scs = np.asarray(cand_sc_raw, dtype=np.float32)
    ids = np.asarray(cand_id_raw, dtype=np.uint32)
    if keys.ndim != 2 or scs.shape != keys.shape or ids.shape != keys.shape:
        raise ValueError(
            f"Expected matching 2D [Q, G*M] arrays, got {keys.shape}, {scs.shape}, {ids.shape}"
        )
    q_n, n_raw = int(keys.shape[0]), int(keys.shape[1])
    m = int(m_per_subwarp)
    k = int(stage1_k)
    if m <= 0 or n_raw % m != 0:
        raise ValueError(f"n_cand_raw={n_raw} must be a positive multiple of m_per_subwarp={m}")
    if k <= 0:
        raise ValueError(f"stage1_k must be positive, got {stage1_k}")
    n_groups = n_raw // m

    sat_mask = _find_saturated_ivf_groups(keys, m, k)
    out_ids = np.full((q_n, k), np.uint32(_INVALID_U32), dtype=np.uint32)
    out_sc = np.full((q_n, k), np.float32(-1e30), dtype=np.float32)
    stats = {
        "saturated_groups": int(sat_mask.sum()),
        "rescored_groups": 0,
        "rescored_rows": 0,
        "queries_recovered": 0,
    }

    for qi in range(q_n):
        sat_groups = np.flatnonzero(sat_mask[qi])
        if sat_groups.size == 0:
            valid = (keys[qi] > np.uint64(0)) & (ids[qi] != np.uint32(_INVALID_U32))
            pool_k = keys[qi, valid]
            pool_s = scs[qi, valid]
            pool_i = ids[qi, valid]
        else:
            keep_groups = np.ones(n_groups, dtype=np.bool_)
            keep_groups[sat_groups] = False
            rec_k: list[np.ndarray] = []
            rec_s: list[np.ndarray] = []
            rec_i: list[np.ndarray] = []
            rescored_any = False
            for g_raw in sat_groups:
                g = int(g_raw)
                rescored = rescore_group_fn(qi, g)
                if rescored is None:
                    keep_groups[g] = True
                    continue
                rk, rs, ri = rescored
                rk_a = np.asarray(rk, dtype=np.uint64)
                rs_a = np.asarray(rs, dtype=np.float32)
                ri_a = np.asarray(ri, dtype=np.uint32)
                rescored_any = True
                stats["rescored_groups"] += 1
                stats["rescored_rows"] += int(ri_a.size)
                if ri_a.size > 0:
                    rec_k.append(rk_a)
                    rec_s.append(rs_a)
                    rec_i.append(ri_a)
            if rescored_any:
                stats["queries_recovered"] += 1
            kept_mask = (
                np.repeat(keep_groups, m)
                & (keys[qi] > np.uint64(0))
                & (ids[qi] != np.uint32(_INVALID_U32))
            )
            k_parts = [keys[qi, kept_mask], *rec_k]
            s_parts = [scs[qi, kept_mask], *rec_s]
            i_parts = [ids[qi, kept_mask], *rec_i]
            pool_k = np.concatenate(k_parts) if k_parts else np.empty(0, dtype=np.uint64)
            pool_s = np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.float32)
            pool_i = np.concatenate(i_parts) if i_parts else np.empty(0, dtype=np.uint32)

        n_pool = int(pool_k.size)
        if n_pool == 0:
            continue
        take = min(k, n_pool)
        inv_k = ~pool_k
        if n_pool > take:
            top_loc = np.argpartition(inv_k, take - 1)[:take]
            order = top_loc[np.argsort(inv_k[top_loc], kind="mergesort")]
        else:
            order = np.argsort(inv_k, kind="mergesort")
        out_ids[qi, :take] = pool_i[order]
        out_sc[qi, :take] = pool_s[order]

    return out_ids, out_sc, stats

MetalIVFCodec = Literal["pq4d_c16", "gw1b_fwht", "both"]


# ---------------------------------------------------------------------------
# Auto-Routing Policy
# ---------------------------------------------------------------------------


def should_use_metal_ivf(
    n_vecs: int,
    batch_size: int,
    *,
    dim: int = 1024,
    has_filter: bool = False,
    force_metal: bool = False,
) -> bool:
    """Return True iff IVF search should execute on Metal GPU instead of CPU FastScan.

    Measured Apple Silicon UMA crossover (`fs-id6i`):
      - Bare `mx.eval()` commit floor (`~172 us`) exceeds 100K CPU IVF `B=1` (`~148 us`).
      - Route `N <= 250_000` with `B < 4` (including `B == 1`) to CPU IVF unless `force_metal=True`.
      - Route `B >= 4` or `N > 250_000` (including `1M B=1` at `0.311-0.449 ms`) to Metal IVF.
      - Filtered queries delegate to CPU IVF's zero-leak bitset / direct-exact path.
    """
    if int(n_vecs) <= 0 or int(batch_size) <= 0 or int(dim) > 2048:
        return False
    if has_filter:
        return False
    if force_metal:
        _resolve_use_metal(True)
        return True
    if _resolve_use_metal("auto") is None:
        return False
    if int(n_vecs) <= METAL_IVF_SMALL_N_THRESHOLD and int(batch_size) < METAL_IVF_SMALL_N_MIN_BATCH:
        return False
    return True


# ---------------------------------------------------------------------------
# Fused List-Probed Per-Subwarp Register-TopK Metal Kernels
# ---------------------------------------------------------------------------


@lru_cache(maxsize=48)
def _build_ivf_gw1b_4bq_fused_topk_kernel(dim: int, m_per_subwarp: int = 4) -> tuple[Any, int]:
    """Fused Metal `IVF-GW1B(4bQ)` list-probed scan + per-subwarp register Top-M (`fs-id6i`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d_valid = validate_v3_dim(dim)
    if m_per_subwarp not in (2, 4, 8):
        raise ValueError(f"m_per_subwarp must be 2, 4, or 8, got {m_per_subwarp}")
    n_words = d_valid // 32
    lanes = 8 if (n_words % 8 == 0) else 4
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg = 4 * vecs_per_sg
    scale_c = math.sqrt(math.pi / 2.0) / math.sqrt(float(d_valid))

    src = f"""
    constexpr uint DIM = {d_valid}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG = {vecs_per_tg}u;
    constexpr uint M = {m_per_subwarp}u;
    constexpr float SCALE_C = {scale_c:.10e}f;

    const uint Q_TOT = uint(q_delta_shape[0]);
    const uint NPROBE = uint(probed_lists_shape[1]);
    const uint P_SPLIT = uint(cfg[0]);
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;
    const uint sub_global = sg * VECS_PER_SG + sub_v;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= Q_TOT || split_id >= P_SPLIT) return;

    threadgroup uint q_sh[4u * N_WORDS];
    const size_t q_off = (size_t)qi * (4u * N_WORDS);
    for (uint i = tid; i < 4u * N_WORDS; i += 128u) {{
        q_sh[i] = q_planes[q_off + i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_sc = q_delta[qi] * SCALE_C;
    const float q_c = q_const[qi];

    ulong top_key[M];
    float top_sc[M];
    uint top_id[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) {{
        top_key[m] = 0ULL;
        top_sc[m] = -1e30f;
        top_id[m] = 0xFFFFFFFFu;
    }}
    ulong min_key = 0ULL;
    uint min_idx = 0u;

    for (uint pi = 0u; pi < NPROBE; ++pi) {{
        const uint lid = uint(probed_lists[(size_t)qi * NPROBE + pi]);
        const uint start = uint(list_offsets[lid]);
        const uint end = uint(list_offsets[lid + 1u]);
        for (uint pos = start + split_id * VECS_PER_TG + sub_global; pos < end; pos += P_SPLIT * VECS_PER_TG) {{
            const size_t row_off = (size_t)pos * N_WORDS;
            uint h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
            #pragma unroll(4)
            for (uint it = 0u; it < ITERS_K; ++it) {{
                const uint wi = lane_k + it * LANES;
                const uint w = d_bits[row_off + wi];
                h0 += popcount(q_sh[0u * N_WORDS + wi] ^ w);
                h1 += popcount(q_sh[1u * N_WORDS + wi] ^ w);
                h2 += popcount(q_sh[2u * N_WORDS + wi] ^ w);
                h3 += popcount(q_sh[3u * N_WORDS + wi] ^ w);
            }}
            h0 = subwarp_sum_u32<LANES>(h0);
            h1 = subwarp_sum_u32<LANES>(h1);
            h2 = subwarp_sum_u32<LANES>(h2);
            h3 = subwarp_sum_u32<LANES>(h3);
            if (lane_k == 0u) {{
                const int acc = (int(DIM) - 2 * int(h0))
                              + 2 * (int(DIM) - 2 * int(h1))
                              + 4 * (int(DIM) - 2 * int(h2))
                              + 8 * (int(DIM) - 2 * int(h3));
                const float rd = float(d_norms[pos]);
                const float sc = (rd < 0.0f)
                    ? ((isnan(q_c) || isnan(q_sc)) ? NAN : 0.0f)
                    : (q_c + fma(q_sc * rd, float(acc), -0.5f * rd * rd));
                const uint did = vec_ids[pos];
                const ulong key = (ulong(vpack_float_to_ord32(sc)) << 32) | ulong(0xFFFFFFFFu - did);
                if (key > min_key) {{
                    top_key[min_idx] = key;
                    top_sc[min_idx] = sc;
                    top_id[min_idx] = did;
                    ulong new_min = top_key[0];
                    uint new_mi = 0u;
                    #pragma unroll
                    for (uint m = 1u; m < M; ++m) {{
                        if (top_key[m] < new_min) {{
                            new_min = top_key[m];
                            new_mi = m;
                        }}
                    }}
                    min_key = new_min;
                    min_idx = new_mi;
                }}
            }}
        }}
    }}

    if (lane_k == 0u) {{
        const size_t base_out = ((size_t)qi * P_SPLIT + split_id) * (VECS_PER_TG * M) + sub_global * M;
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {{
            out_keys[base_out + m] = top_key[m];
            out_scores[base_out + m] = top_sc[m];
            out_ids[base_out + m] = top_id[m];
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_ivf_gw1b_4bq_fused_d{d_valid}_m{m_per_subwarp}",
        input_names=[
            "q_planes",
            "q_delta",
            "q_const",
            "probed_lists",
            "list_offsets",
            "d_bits",
            "d_norms",
            "vec_ids",
            "cfg",
        ],
        output_names=["out_keys", "out_scores", "out_ids"],
        header=_METAL_COMMON_HEADER + _ORD32_METAL_HELPER,
        source=src,
    )
    return kern, vecs_per_tg


@lru_cache(maxsize=1)
def _build_radial_coarse_kernel() -> Any:
    """Keep FP32 dot products for both list selection and radial correction.

    Batched matmul changed 11 of 512 FiQA probe sets on M5. One SIMD group
    per query/list pair also avoids materializing a [batch, lists, dim] product.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    return mx.fast.metal_kernel(
        name="vpack_v3_ivf_radial_coarse",
        input_names=["queries", "centroids"],
        output_names=["coarse"],
        source="""
        const uint lid = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint qi = threadgroup_position_in_grid.y;
        const uint nlist = uint(centroids_shape[0]);
        const uint dim = uint(centroids_shape[1]);
        if (lid >= nlist) return;
        const uint lane = thread_index_in_simdgroup;
        float acc = 0.0f;
        for (uint i = lane; i < dim; i += 32u) {
            acc = fma(queries[(size_t)qi * dim + i], centroids[(size_t)lid * dim + i], acc);
        }
        const float score = simd_sum(acc);
        if (lane == 0u) coarse[(size_t)qi * nlist + lid] = score;
        """,
    )


@lru_cache(maxsize=48)
def _build_ivf_pq4d_fused_topk_kernel(
    dim: int, m_per_subwarp: int = 4, *, radial: bool = False
) -> tuple[Any, int]:
    """Fused Metal `IVF-PQ4D` list-probed scan (`half` `8 KiB` TG-SRAM LUT) + per-subwarp register Top-M (`fs-id6i`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d_valid = validate_v3_dim(dim)
    if d_valid > 2048:
        raise ValueError(f"Metal IVF-PQ4D kernel supports dim <= 2048, got {d_valid}")
    if m_per_subwarp not in (2, 4, 8):
        raise ValueError(f"m_per_subwarp must be 2, 4, or 8, got {m_per_subwarp}")
    g = d_valid // 4
    n_words = d_valid // 32
    lanes = 8 if (n_words % 8 == 0) else 4
    iters_k = n_words // lanes
    vecs_per_sg = 32 // lanes
    vecs_per_tg = 4 * vecs_per_sg
    t_elems = g * 16

    # Residual packs store the signed radial error in the bias lane. Only +4
    # denotes a zero vector there. Reuse the coarse dot for every slot in a
    # probed list, including when nprobe == nlist (no separate per-list LUT).
    list_setup = """
        const float qdc = coarse[(size_t)qi * coarse_shape[1] + lid];
        const float list_bias = qdc * mu_c_norms[lid];
    """ if radial else ""
    score = (
        "bd >= 4.0f ? 0.0f : fma(acc, sd, fma(qdc, bd, list_bias))"
        if radial else
        "bd > 0.0f ? ((isnan(q_c) || isnan(acc)) ? NAN : 0.0f) : fma(acc, sd, q_c + bd)"
    )
    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint ITERS_K = {iters_k}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG = {vecs_per_tg}u;
    constexpr uint T_ELEMS = {t_elems}u;
    constexpr uint M = {m_per_subwarp}u;

    const uint Q_TOT = uint(probed_lists_shape[0]);
    const uint NPROBE = uint(probed_lists_shape[1]);
    const uint P_SPLIT = uint(cfg[0]);
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;
    const uint sub_global = sg * VECS_PER_SG + sub_v;

    const uint split_id = threadgroup_position_in_grid.x;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= Q_TOT || split_id >= P_SPLIT) return;

    // 8 KiB half LUT at D=1024 (16 KiB at D=2048): 2x occupancy vs float T_sh
    threadgroup half T_sh[T_ELEMS];
    const size_t t_off = (size_t)qi * T_ELEMS;
    for (uint idx = tid; idx < T_ELEMS; idx += 128u) {{
        T_sh[idx] = half(T[t_off + idx]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {"" if radial else "const float q_c = q_const[qi];"}
    ulong top_key[M];
    float top_sc[M];
    uint top_id[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) {{
        top_key[m] = 0ULL;
        top_sc[m] = -1e30f;
        top_id[m] = 0xFFFFFFFFu;
    }}
    ulong min_key = 0ULL;
    uint min_idx = 0u;

    // Carry the lane position across residual lists. Restarting every list
    // at lane zero discards all but M results for singleton clusters.
    uint offset = split_id * VECS_PER_TG + sub_global;
    for (uint pi = 0u; pi < NPROBE; ++pi) {{
        const uint lid = uint(probed_lists[(size_t)qi * NPROBE + pi]);
        {list_setup}
        const uint start = uint(list_offsets[lid]);
        const uint end = uint(list_offsets[lid + 1u]);
        uint pos = start + offset;
        for (; pos < end; pos += P_SPLIT * VECS_PER_TG) {{
            const size_t row_off = (size_t)pos * N_WORDS;
            float acc = 0.0f;
            #pragma unroll(4)
            for (uint it = 0u; it < ITERS_K; ++it) {{
                const uint wi = lane_k + it * LANES;
                const uint w = codes[row_off + wi];
                const uint g0 = wi * 8u;
                acc += float(T_sh[((g0 + 0u) << 4) + ( w        & 0xFu)]);
                acc += float(T_sh[((g0 + 1u) << 4) + ((w >>  4) & 0xFu)]);
                acc += float(T_sh[((g0 + 2u) << 4) + ((w >>  8) & 0xFu)]);
                acc += float(T_sh[((g0 + 3u) << 4) + ((w >> 12) & 0xFu)]);
                acc += float(T_sh[((g0 + 4u) << 4) + ((w >> 16) & 0xFu)]);
                acc += float(T_sh[((g0 + 5u) << 4) + ((w >> 20) & 0xFu)]);
                acc += float(T_sh[((g0 + 6u) << 4) + ((w >> 24) & 0xFu)]);
                acc += float(T_sh[((g0 + 7u) << 4) + ((w >> 28) & 0xFu)]);
            }}
            acc = subwarp_sum_f32<LANES>(acc);
            if (lane_k == 0u) {{
                const float sd = float(scale_bias[(size_t)pos * 2u]);
                const float bd = float(scale_bias[(size_t)pos * 2u + 1u]);
                const float sc = {score};
                const uint did = vec_ids[pos];
                const ulong key = (ulong(vpack_float_to_ord32(sc)) << 32) | ulong(0xFFFFFFFFu - did);
                if (key > min_key) {{
                    top_key[min_idx] = key;
                    top_sc[min_idx] = sc;
                    top_id[min_idx] = did;
                    ulong new_min = top_key[0];
                    uint new_mi = 0u;
                    #pragma unroll
                    for (uint m = 1u; m < M; ++m) {{
                        if (top_key[m] < new_min) {{
                            new_min = top_key[m];
                            new_mi = m;
                        }}
                    }}
                    min_key = new_min;
                    min_idx = new_mi;
                }}
            }}
        }}
        {"offset = pos - end;" if radial else ""}
    }}

    if (lane_k == 0u) {{
        const size_t base_out = ((size_t)qi * P_SPLIT + split_id) * (VECS_PER_TG * M) + sub_global * M;
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {{
            out_keys[base_out + m] = top_key[m];
            out_scores[base_out + m] = top_sc[m];
            out_ids[base_out + m] = top_id[m];
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_ivf_pq4d_fused_d{d_valid}_m{m_per_subwarp}" + ("_radial" if radial else ""),
        input_names=[
            "T",
            *(["coarse", "mu_c_norms"] if radial else ["q_const"]),
            "probed_lists",
            "list_offsets",
            "codes",
            "scale_bias",
            "vec_ids",
            "cfg",
        ],
        output_names=["out_keys", "out_scores", "out_ids"],
        header=_METAL_COMMON_HEADER + _ORD32_METAL_HELPER,
        source=src,
    )
    return kern, vecs_per_tg


# fast-search leaves MLX's free-buffer cache uncapped, so a bulk Metal IVF build keeps its freed
# chunk intermediates cached afterwards (0.90 GB at 250K x 1024 on M5, `fs-ej2j`) and the CPU
# packing and searches that follow stack on top. Builders return it once; query paths never do.
_BUILD_CACHE_RELEASE_BYTES: int = 256 << 20


def _release_mlx_build_cache(mx: Any) -> None:
    """Return MLX's cached free buffers after a bulk build once they exceed 256 MiB."""
    get_cache = getattr(mx, "get_cache_memory", None)
    clear = getattr(mx, "clear_cache", None)
    if callable(get_cache) and callable(clear) and int(get_cache()) > _BUILD_CACHE_RELEASE_BYTES:
        clear()


def _resolve_ivf_fused_topk_schedule(
    q_n: int, n_vecs: int, nlist: int, stage1_k: int, vecs_per_tg: int
) -> tuple[int, int]:
    """Return `(p_split, m_sw)` for the fused IVF kernels.

    - Cap `p_split` to `ceil(avg_list / vecs_per_tg)` so high-nlist / small-N indexes
      do not launch empty splits that waste active subwarp slots.
    - Use `M >= 4` across all batch widths (`M=2` suffers `O(lambda^2 / 2)` Poisson
      per-subwarp register-TopK eviction, whereas `M=4` drops to `O(lambda^4 / 24)`
      and `M=8` to `O(lambda^8 / 40320)`), guaranteeing `>= 4x` Stage-1 oversampling.
    """
    avg_list = max(1, n_vecs // max(1, nlist))
    max_useful_p = max(1, (avg_list + vecs_per_tg - 1) // vecs_per_tg)
    target_cand = max(stage1_k * 4, 512)
    if q_n <= 4:
        m_sw = 4
        p_split = min(32 if n_vecs >= 500_000 else 16, max_useful_p)
    elif q_n <= 16:
        m_sw = 4
        p_split = min(16 if n_vecs >= 500_000 else 8, max_useful_p)
    else:
        m_sw = 8
        p_split = min(8 if n_vecs >= 500_000 else 4, max_useful_p)

    if p_split * vecs_per_tg * m_sw < target_cand and m_sw < 8:
        m_sw = 8
    if p_split * vecs_per_tg * m_sw < target_cand:
        p_split = (target_cand + vecs_per_tg * m_sw - 1) // (vecs_per_tg * m_sw)
    return p_split, m_sw


# ---------------------------------------------------------------------------
# Streaming 8K-Chunk Metal GPU IVF Build Core
# ---------------------------------------------------------------------------


def _streaming_ivf_build_metal_arrays(
    vecs: np.ndarray,
    *,
    nlist: int = 128,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    kmeans_iters: int = 15,
    pq_iters: int = 12,
    max_train_samples: int = 32768,
    chunk_rows: int = 8192,
    include_rerank_fp16: bool = True,
    build_pq4d: bool = True,
    build_gw1b: bool = False,
    mx: Any,
) -> dict[str, Any]:
    """Streaming chunked Metal GPU IVF build eliminating full-corpus FP32 `normed` & `d_c_rot` copies."""
    if vecs.ndim != 2:
        raise ValueError(f"vecs must be 2D [N, D], got shape {vecs.shape}")
    n_vecs, dim = int(vecs.shape[0]), validate_v3_dim(int(vecs.shape[1]))
    eff_nlist = max(1, min(int(nlist), n_vecs))
    step = max(256, int(chunk_rows))
    n_words = dim // 32

    rng = np.random.default_rng(int(fwht_seed) + 7)
    r1_np, r2_np = _cached_fwht_signs(dim, int(fwht_seed))
    r1_mx = mx.array(r1_np, dtype=mx.float32)  # guard: allow-fp32
    r2_mx = mx.array(r2_np, dtype=mx.float32)  # guard: allow-fp32

    # Pass 1: streaming L2-norm + optional FP16 rerank + mean mu + stratified k-means sample
    n_samp = min(n_vecs, max(int(max_train_samples), eff_nlist * 32))
    samp_idx = np.sort(rng.choice(n_vecs, size=n_samp, replace=False))
    samp_buf = np.empty((n_samp, dim), dtype=np.float32)
    rerank_f16 = np.empty((n_vecs, dim), dtype=np.float16) if include_rerank_fp16 else None
    mu_acc = np.zeros((dim,), dtype=np.float64)
    s_cur = 0

    for st in range(0, n_vecs, step):
        ed = min(st + step, n_vecs)
        x_np = np.ascontiguousarray(vecs[st:ed], dtype=np.float32)
        x_mx = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
        norms = mx.sqrt(mx.sum(x_mx * x_mx, axis=-1, keepdims=True))
        xn_mx = mx.where(norms > 1e-12, x_mx / mx.maximum(norms, 1e-12), 0.0)
        c_sum = mx.sum(xn_mx, axis=0)
        lo = int(np.searchsorted(samp_idx, st))
        hi = int(np.searchsorted(samp_idx, ed))
        s_chunk_mx = None
        if hi > lo:
            loc = (samp_idx[lo:hi] - st).astype(np.int32)
            s_chunk_mx = xn_mx[mx.array(loc, dtype=mx.int32)]
        if rerank_f16 is not None:
            x_f16 = xn_mx.astype(mx.float16)
            if s_chunk_mx is not None:
                mx.eval(x_f16, c_sum, s_chunk_mx)  # guard: allow-eval
            else:
                mx.eval(x_f16, c_sum)  # guard: allow-eval
            rerank_f16[st:ed] = np.asarray(x_f16, dtype=np.float16)
        else:
            if s_chunk_mx is not None:
                mx.eval(c_sum, s_chunk_mx)  # guard: allow-eval
            else:
                mx.eval(c_sum)  # guard: allow-eval
        mu_acc += np.asarray(c_sum, dtype=np.float64)
        if s_chunk_mx is not None:
            cnt = hi - lo
            samp_buf[s_cur : s_cur + cnt] = np.asarray(s_chunk_mx, dtype=np.float32)
            s_cur += cnt

    mu_f32 = np.ascontiguousarray((mu_acc / float(n_vecs)).astype(np.float32), dtype=np.float32)
    mu_mx = mx.array(mu_f32, dtype=mx.float32)  # guard: allow-fp32

    # Stage 2: Metal GPU spherical k-means++ seeding + Lloyd iterations
    samp_mx = mx.array(samp_buf, dtype=mx.float32)  # guard: allow-fp32
    if eff_nlist == 1:
        mean_v = np.mean(samp_buf, axis=0, dtype=np.float64).astype(np.float32)
        norm_v = float(np.linalg.norm(mean_v))
        if norm_v > 1e-12:
            mean_v = mean_v / np.float32(norm_v)
        centroids_f32 = np.ascontiguousarray(mean_v[None, :], dtype=np.float32)
        cent_mx = mx.array(centroids_f32, dtype=mx.float32)  # guard: allow-fp32
    else:
        cent_list = []
        first = int(rng.integers(0, n_samp))
        c0 = samp_mx[first : first + 1]
        cent_list.append(c0)
        max_sim = mx.matmul(samp_mx, c0.T).squeeze(-1)
        mx.eval(max_sim)  # guard: allow-eval
        for _ in range(1, eff_nlist):
            d2 = np.maximum(0.0, 2.0 - 2.0 * np.asarray(max_sim, dtype=np.float32))
            tot = float(np.sum(d2, dtype=np.float64))
            if tot > 1e-12:
                pick = int(rng.choice(n_samp, p=d2.astype(np.float64) / tot))
            else:
                pick = int(rng.integers(0, n_samp))
            ci = samp_mx[pick : pick + 1]
            cent_list.append(ci)
            max_sim = mx.maximum(max_sim, mx.matmul(samp_mx, ci.T).squeeze(-1))
            mx.eval(max_sim)  # guard: allow-eval
        cent_mx = mx.concatenate(cent_list, axis=0)
        cn = mx.sqrt(mx.sum(cent_mx * cent_mx, axis=-1, keepdims=True))
        cent_mx = mx.where(cn > 1e-12, cent_mx / mx.maximum(cn, 1e-12), cent_mx)

        for _ in range(max(1, int(kmeans_iters))):
            sims = mx.matmul(samp_mx, cent_mx.T)
            assign_mx = mx.argmax(sims, axis=-1)
            best_sim_mx = mx.max(sims, axis=-1)
            mx.eval(assign_mx, best_sim_mx)  # guard: allow-eval
            assign_np = np.asarray(assign_mx, dtype=np.int32)
            counts = np.bincount(assign_np, minlength=eff_nlist)
            sums_mx = mx.zeros((eff_nlist, dim), dtype=mx.float32)  # guard: allow-fp32
            sums_mx = sums_mx.at[assign_mx].add(samp_mx)
            cn = mx.sqrt(mx.sum(sums_mx * sums_mx, axis=-1, keepdims=True))
            non_empty = mx.array((counts > 0)[:, None])
            cent_mx = mx.where(non_empty & (cn > 1e-12), sums_mx / mx.maximum(cn, 1e-12), cent_mx)
            empty_c = np.flatnonzero(counts == 0)
            if empty_c.size > 0:
                best_np = np.asarray(best_sim_mx, dtype=np.float32)
                worst_idx = np.argpartition(best_np, min(empty_c.size, n_samp - 1))[: empty_c.size]
                reseed = l2_normalize_f32(samp_buf[worst_idx])
                cent_np = np.asarray(cent_mx, dtype=np.float32).copy()
                cent_np[empty_c] = reseed
                cent_mx = mx.array(cent_np, dtype=mx.float32)  # guard: allow-fp32
            mx.eval(cent_mx)  # guard: allow-eval
        centroids_f32 = np.ascontiguousarray(np.asarray(cent_mx, dtype=np.float32), dtype=np.float32)

    # Stage 3: Metal GPU PQ4D shared 4D codebook fit
    cb_f32: np.ndarray | None = None
    cb_mx = None
    c_n2_mx = None
    cb_t_mx = None
    if build_pq4d:
        g = dim // 4
        n_pq_rows = min(n_samp, max(1, (65536 + g - 1) // g))
        rot_samp_mx = fwht128x2_mlx(
            samp_mx[:n_pq_rows] - mu_mx[None, :], r1_mx, r2_mx, chunk_rows=min(n_pq_rows, 2048)
        )
        blk_samp = rot_samp_mx.reshape(-1, 4)[:65536]
        mx.eval(blk_samp)  # guard: allow-eval
        blk_np = np.asarray(blk_samp, dtype=np.float32)
        n_blk = int(blk_np.shape[0])
        rng_pq = np.random.default_rng(int(fwht_seed) + 1)
        cb = np.zeros((16, 4), dtype=np.float32)
        cb[0] = blk_np[int(rng_pq.integers(0, n_blk))]
        min_d2 = np.sum((blk_np - cb[0]) ** 2, axis=-1)
        for ci in range(1, 16):
            tot = float(np.sum(min_d2, dtype=np.float64))
            if tot > 1e-12:
                pick = int(rng_pq.choice(n_blk, p=min_d2.astype(np.float64) / tot))
            else:
                pick = int(rng_pq.integers(0, n_blk))
            cb[ci] = blk_np[pick]
            min_d2 = np.minimum(min_d2, np.sum((blk_np - cb[ci]) ** 2, axis=-1))
        cb_mx = mx.array(cb, dtype=mx.float32)  # guard: allow-fp32
        ones_blk = mx.ones((n_blk, 1), dtype=mx.float32)  # guard: allow-fp32
        for _ in range(max(1, int(pq_iters))):
            c_n2 = mx.sum(cb_mx * cb_mx, axis=-1)[None, :]
            cid = mx.argmin(c_n2 - 2.0 * mx.matmul(blk_samp, cb_mx.T), axis=-1)
            sums = mx.zeros((16, 4), dtype=mx.float32).at[cid].add(blk_samp)  # guard: allow-fp32
            cnts = mx.zeros((16, 1), dtype=mx.float32).at[cid].add(ones_blk)  # guard: allow-fp32
            cb_mx = mx.where(cnts > 0, sums / mx.maximum(cnts, 1.0), cb_mx)
            mx.eval(cb_mx)  # guard: allow-eval
        cb_f32 = np.ascontiguousarray(np.asarray(cb_mx, dtype=np.float32), dtype=np.float32)
        c_n2_mx = mx.sum(cb_mx * cb_mx, axis=-1)[None, :]
        cb_t_mx = cb_mx.T

    # Free k-means sample buffers before Pass 2 to minimize peak RSS
    del samp_buf, samp_mx

    # Pass 2: Streaming chunked Metal assignment + FWHT + PQ4D/GW1B encode (ZERO full d_c_rot!)
    list_assign = np.empty((n_vecs,), dtype=np.int32)
    pq_codes = np.empty((n_vecs, n_words), dtype=np.uint32) if build_pq4d else None
    pq_sb = np.empty((n_vecs, 2), dtype=np.float16) if build_pq4d else None
    gw_bits = np.empty((n_vecs, n_words), dtype=np.uint32) if build_gw1b else None
    gw_norms = np.empty((n_vecs,), dtype=np.float16) if build_gw1b else None

    cent_t_mx = cent_mx.T
    shifts4 = mx.arange(8, dtype=mx.uint32) * mx.array(4, dtype=mx.uint32)
    shifts32 = mx.arange(32, dtype=mx.uint32)

    for st in range(0, n_vecs, step):
        ed = min(st + step, n_vecs)
        cn_rows = ed - st
        if rerank_f16 is not None:
            xn_mx = mx.array(rerank_f16[st:ed], dtype=mx.float16).astype(mx.float32)  # guard: allow-fp32
            orig_n2 = mx.sum(xn_mx * xn_mx, axis=-1)
        else:
            x_np = np.ascontiguousarray(vecs[st:ed], dtype=np.float32)
            x_mx = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
            norms = mx.sqrt(mx.sum(x_mx * x_mx, axis=-1, keepdims=True))
            xn_mx = mx.where(norms > 1e-12, x_mx / mx.maximum(norms, 1e-12), 0.0)
            orig_n2 = mx.sum(xn_mx * xn_mx, axis=-1)

        if eff_nlist == 1:
            asgn = mx.zeros((cn_rows,), dtype=mx.int32)
        else:
            asgn = mx.argmax(mx.matmul(xn_mx, cent_t_mx), axis=-1).astype(mx.int32)

        xc_mx = xn_mx - mu_mx[None, :]
        x_rot = fwht128x2_mlx(xc_mx, r1_mx, r2_mx, chunk_rows=cn_rows)
        x_n2 = mx.sum(x_rot * x_rot, axis=-1)

        to_eval: list[Any] = [asgn]
        pk = sb_mx = gb = gn = None

        if build_pq4d:
            assert cb_mx is not None and c_n2_mx is not None and cb_t_mx is not None
            blk = x_rot.reshape(-1, 4)
            cid = mx.argmin(c_n2_mx - 2.0 * mx.matmul(blk, cb_t_mx), axis=-1).astype(mx.uint32)
            pk = mx.sum(cid.reshape(cn_rows, n_words, 8) << shifts4, axis=-1).astype(mx.uint32)
            d_hat = mx.take(cb_mx, cid, axis=0).reshape(cn_rows, dim)
            dh_n2 = mx.sum(d_hat * d_hat, axis=-1)
            dot_xd = mx.sum(x_rot * d_hat, axis=-1)
            min_dot = mx.maximum(1e-6 * mx.sqrt(mx.maximum(x_n2 * dh_n2, 0.0)), 1e-12)
            s_opt = mx.where(
                dh_n2 > 1e-12, mx.clip(dot_xd / mx.maximum(dh_n2, 1e-12), 0.0, 65504.0), 0.0
            )
            s_unb = mx.where(
                (x_n2 > 1e-12) & (dot_xd > min_dot),
                mx.minimum(x_n2 / mx.maximum(dot_xd, 1e-12), 65504.0),
                s_opt,
            )
            b_exact = mx.clip(-0.5 * x_n2, -65504.0, 0.0)
            sb_mx = mx.stack([s_unb.astype(mx.float16), b_exact.astype(mx.float16)], axis=-1)
            to_eval.extend([pk, sb_mx])

        if build_gw1b:
            gn = mx.where(orig_n2 < 1e-12, -1.0, mx.sqrt(mx.maximum(x_n2, 0.0))).astype(mx.float16)
            gb = mx.sum(
                ((x_rot >= 0.0).astype(mx.uint32).reshape(cn_rows, n_words, 32)) << shifts32,
                axis=-1,
            ).astype(mx.uint32)
            to_eval.extend([gb, gn])

        mx.eval(*to_eval)  # guard: allow-eval
        list_assign[st:ed] = np.asarray(asgn, dtype=np.int32)
        if pq_codes is not None and pq_sb is not None:
            pq_codes[st:ed] = np.asarray(pk, dtype=np.uint32)
            pq_sb[st:ed] = np.asarray(sb_mx, dtype=np.float16)
        if gw_bits is not None and gw_norms is not None:
            gw_bits[st:ed] = np.asarray(gb, dtype=np.uint32)
            gw_norms[st:ed] = np.asarray(gn, dtype=np.float16)

    order = np.argsort(list_assign, kind="stable").astype(np.int32)
    list_sizes = np.bincount(list_assign, minlength=eff_nlist).astype(np.int32)
    list_offsets = np.zeros((eff_nlist + 1,), dtype=np.int32)
    np.cumsum(list_sizes, out=list_offsets[1:])

    return {
        "dim": dim,
        "n_vecs": n_vecs,
        "nlist": eff_nlist,
        "centroids_f32": centroids_f32,
        "mu_f32": mu_f32,
        "codebook_f32": cb_f32,
        "order": order,
        "list_sizes": list_sizes,
        "list_offsets": list_offsets,
        "pq_codes": pq_codes,
        "pq_sb": pq_sb,
        "gw_bits": gw_bits,
        "gw_norms": gw_norms,
        "rerank_fp16": rerank_f16,
    }


def build_ivfpq4d_metal(
    vecs: np.ndarray,
    *,
    nlist: int = 128,
    doc_ids: Sequence[int] | np.ndarray | None = None,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    kmeans_iters: int = 15,
    pq_iters: int = 12,
    max_train_samples: int = 32768,
    chunk_rows: int = 8192,
    include_rerank_fp16: bool = True,
    vector_space: str | None = None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    use_metal: bool | Literal["auto"] | None = "auto",
    soar_lambda: float = 0.0,
    soar_spill_frac: float = 0.0,
    residual_mu_c: bool = False,
    list_slack_blocks: int = 0,
    rerank_capacity: int | None = None,
) -> Any:
    """Streaming 8K-chunk Metal GPU IVF build returning a standard `IVFPQ4DIndex` (`fs-id6i`).

    Falls back cleanly to pure-CPU `IVFPQ4DIndex.build(...)` when `use_metal=False`,
    `FAST_SILICON_CPU_ONLY=1`, `mlx.core` is unavailable, `N == 0`, `dim > 2048`, or
    CPU-specialized IVF extensions (`residual_mu_c`, SOAR spill, slack/capacity preallocation)
    are requested.
    """
    from fast_search.ivf import IVFPQ4DIndex, _validate_doc_ids_for_insert  # noqa: PLC0415

    if vecs.ndim != 2:
        raise ValueError(f"vecs must be 2D [N, D], got shape {vecs.shape}")
    n_vecs, dim = int(vecs.shape[0]), validate_v3_dim(int(vecs.shape[1]))
    if isinstance(nlist, (bool, np.bool_)) or not isinstance(nlist, (int, np.integer)) or int(nlist) <= 0:
        raise ValueError(f"nlist must be a positive integer, got {nlist!r}")

    mx = _resolve_use_metal(use_metal)
    needs_cpu_ext = (
        bool(residual_mu_c)
        or float(soar_spill_frac) > 0.0
        or float(soar_lambda) > 0.0
        or int(list_slack_blocks) > 0
        or rerank_capacity is not None
    )
    if mx is None or n_vecs == 0 or dim > 2048 or needs_cpu_ext:
        cpu_kw: dict[str, Any] = {}
        if needs_cpu_ext:
            cpu_kw = {
                "soar_lambda": soar_lambda,
                "soar_spill_frac": soar_spill_frac,
                "residual_mu_c": residual_mu_c,
                "list_slack_blocks": list_slack_blocks,
                "rerank_capacity": rerank_capacity,
            }
        return IVFPQ4DIndex.build(
            vecs,
            nlist=int(nlist),
            doc_ids=doc_ids,
            fwht_seed=fwht_seed,
            kmeans_iters=kmeans_iters,
            pq_iters=pq_iters,
            max_train_samples=max_train_samples,
            include_rerank_fp16=include_rerank_fp16,
            vector_space=vector_space,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
            **cpu_kw,
        )

    eff_vs = validate_vector_space(vector_space, dim=dim)
    doc_ids_i64, is_identity = _validate_doc_ids_for_insert(doc_ids, n_vecs, 0)

    try:
        built = _streaming_ivf_build_metal_arrays(
            vecs,
            nlist=int(nlist),
            fwht_seed=int(fwht_seed),
            kmeans_iters=int(kmeans_iters),
            pq_iters=int(pq_iters),
            max_train_samples=int(max_train_samples),
            chunk_rows=int(chunk_rows),
            include_rerank_fp16=include_rerank_fp16,
            build_pq4d=True,
            build_gw1b=False,
            mx=mx,
        )
    finally:
        # The builder's chunk temporaries are freed on return; hand them back before CPU packing.
        _release_mlx_build_cache(mx)

    eff_nlist = int(built["nlist"])
    order = built["order"]
    list_sizes = built["list_sizes"]
    codes_u32 = built["pq_codes"]
    sb_f16 = built["pq_sb"]
    assert codes_u32 is not None and sb_f16 is not None

    n_bytes = dim // 8
    blocks_per_list = ((list_sizes + 31) // 32).astype(np.int32)
    list_block_offsets = np.zeros((eff_nlist + 1,), dtype=np.int32)
    np.cumsum(blocks_per_list, out=list_block_offsets[1:])
    total_blocks = int(list_block_offsets[-1])
    total_slots = total_blocks * 32

    packed_blocks = np.zeros((total_blocks, n_bytes, 32), dtype=np.uint8)
    slot_doc_ids = np.full((total_slots,), -1, dtype=np.int64)
    slot_vec_idx = np.full((total_slots,), -1, dtype=np.int32)
    slot_sb = np.empty((total_slots, 2), dtype=np.float16)
    slot_sb[:, 0] = np.float16(0.0)
    slot_sb[:, 1] = _PAD_BIAS_F16
    vec_to_slot = np.empty((n_vecs,), dtype=np.int32)

    cursor = 0
    for cid in range(eff_nlist):
        sz = int(list_sizes[cid])
        if sz == 0:
            continue
        vidx_c = order[cursor : cursor + sz]
        cursor += sz
        b0 = int(list_block_offsets[cid])
        b1 = int(list_block_offsets[cid + 1])
        packed_blocks[b0:b1] = pack_pq4d_c16_fastscan_blocks(
            codes_u32[vidx_c], cpu_backend=cpu_backend, max_threads=max_threads
        )
        s0 = b0 * 32
        s1 = s0 + sz
        slot_doc_ids[s0:s1] = doc_ids_i64[vidx_c]
        slot_vec_idx[s0:s1] = vidx_c
        slot_sb[s0:s1] = sb_f16[vidx_c]
        vec_to_slot[vidx_c] = np.arange(s0, s1, dtype=np.int32)

    return IVFPQ4DIndex(
        dim=dim,
        nlist=eff_nlist,
        default_nlist=int(nlist),
        fwht_seed=int(fwht_seed),
        centroids_f32=built["centroids_f32"],
        mu_f32=built["mu_f32"],
        codebook_f32=built["codebook_f32"],
        packed_blocks=packed_blocks,
        list_block_offsets=list_block_offsets,
        list_sizes=list_sizes,
        slot_doc_ids=slot_doc_ids,
        slot_vec_idx=slot_vec_idx,
        slot_scale_bias_f16=slot_sb,
        vec_to_slot=vec_to_slot,
        doc_ids_i64=doc_ids_i64,
        rerank_fp16=built["rerank_fp16"],
        vector_space=eff_vs,
        identity_doc_ids=is_identity,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
    )


# ---------------------------------------------------------------------------
# Contiguous List-Ordered `MetalIVFIndex` (IVF-GW1B 4bQ + IVF-PQ4D)
# ---------------------------------------------------------------------------


class MetalIVFIndex:
    """Lazy Metal GPU IVF index supporting fused `IVF-GW1B(4bQ)` and `IVF-PQ4D` search (`fs-id6i`).

    All `mlx` allocations happen lazily on Metal search calls; constructing or holding this
    object does not import `mlx` at module import time.
    """

    def __init__(
        self,
        *,
        dim: int,
        nlist: int,
        fwht_seed: int,
        centroids_f32: np.ndarray,
        mu_f32: np.ndarray,
        list_offsets: np.ndarray,
        list_vec_idx: np.ndarray,
        doc_ids_i64: np.ndarray,
        identity_doc_ids: bool = True,
        codebook_f32: np.ndarray | None = None,
        ivf_pq_codes: np.ndarray | None = None,
        ivf_pq_sb: np.ndarray | None = None,
        radial_norms: np.ndarray | None = None,
        ivf_gw_bits: np.ndarray | None = None,
        ivf_gw_norms: np.ndarray | None = None,
        rerank_fp16: np.ndarray | None = None,
        vector_space: str | None = None,
        default_codec: Literal["pq4d_c16", "gw1b_fwht"] | None = None,
    ) -> None:
        self.dim: int = validate_v3_dim(dim)
        self.nlist: int = int(nlist)
        self.fwht_seed: int = int(fwht_seed)
        self.vector_space: str | None = validate_vector_space(vector_space, dim=self.dim)
        self.centroids_f32: np.ndarray = np.ascontiguousarray(centroids_f32, dtype=np.float32)
        self.mu_f32: np.ndarray = np.ascontiguousarray(mu_f32, dtype=np.float32)
        self.list_offsets: np.ndarray = np.ascontiguousarray(list_offsets, dtype=np.int32)
        self.list_vec_idx: np.ndarray = np.ascontiguousarray(list_vec_idx, dtype=np.uint32)
        self.doc_ids_i64: np.ndarray = np.ascontiguousarray(doc_ids_i64, dtype=np.int64)
        self._identity_doc_ids: bool = bool(identity_doc_ids)
        self.codebook_f32: np.ndarray | None = (
            np.ascontiguousarray(codebook_f32, dtype=np.float32) if codebook_f32 is not None else None
        )
        self.ivf_pq_codes: np.ndarray | None = (
            np.ascontiguousarray(ivf_pq_codes, dtype=np.uint32) if ivf_pq_codes is not None else None
        )
        self.ivf_pq_sb: np.ndarray | None = (
            np.ascontiguousarray(ivf_pq_sb, dtype=np.float16) if ivf_pq_sb is not None else None
        )
        self.radial_norms = None if radial_norms is None else np.ascontiguousarray(radial_norms, dtype=np.float32)
        if self.radial_norms is not None:
            # These buffers are addressed directly by the fused kernel, including
            # on indexes opened from disk. Check once when creating the view.
            n = self.num_vectors
            if self.radial_norms.shape != (self.nlist,) or self.centroids_f32.shape != (self.nlist, self.dim):
                raise ValueError("Malformed radial IVF centroids or norms")
            if (
                self.list_offsets.shape != (self.nlist + 1,)
                or self.list_offsets[0] != 0
                or self.list_offsets[-1] != n
                or np.any(self.list_offsets[1:] < self.list_offsets[:-1])
                or self.list_vec_idx.shape != (n,)
                or (n and self.list_vec_idx.max() >= n)
            ):
                raise ValueError("Invalid radial IVF list offsets or row IDs")
            if (
                self.mu_f32.shape != (self.dim,)
                or np.shape(self.codebook_f32) != (16, 4)
                or np.shape(self.ivf_pq_codes) != (n, self.dim // 32)
                or np.shape(self.ivf_pq_sb) != (n, 2)
                or (rerank_fp16 is not None and rerank_fp16.shape != (n, self.dim))
                or ivf_gw_bits is not None
            ):
                raise ValueError("Inconsistent radial IVF buffers")
        self.ivf_gw_bits: np.ndarray | None = (
            np.ascontiguousarray(ivf_gw_bits, dtype=np.uint32) if ivf_gw_bits is not None else None
        )
        self.ivf_gw_norms: np.ndarray | None = (
            np.ascontiguousarray(ivf_gw_norms, dtype=np.float16) if ivf_gw_norms is not None else None
        )
        self.rerank_fp16: np.ndarray | None = rerank_fp16
        if default_codec is not None:
            self.default_codec: Literal["pq4d_c16", "gw1b_fwht"] = default_codec
        elif self.ivf_gw_bits is not None:
            self.default_codec = "gw1b_fwht"
        else:
            self.default_codec = "pq4d_c16"
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32: np.ndarray = r1
        self._r2_f32: np.ndarray = r2
        self._mlx_cache: dict[str, Any] = {}

    @property
    def num_vectors(self) -> int:
        return int(self.doc_ids_i64.shape[0])

    @property
    def num_docs(self) -> int:
        return self.num_vectors

    @property
    def total_nbytes(self) -> int:
        total = 0
        for arr in (
            self.centroids_f32,
            self.mu_f32,
            self.list_offsets,
            self.list_vec_idx,
            self.doc_ids_i64,
            self.codebook_f32,
            self.ivf_pq_codes,
            self.ivf_pq_sb,
            self.radial_norms,
            self.ivf_gw_bits,
            self.ivf_gw_norms,
            self.rerank_fp16,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    @classmethod
    def build(
        cls,
        vecs: np.ndarray,
        *,
        nlist: int = 128,
        codec: MetalIVFCodec = "gw1b_fwht",
        doc_ids: Sequence[int] | np.ndarray | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        kmeans_iters: int = 15,
        pq_iters: int = 12,
        max_train_samples: int = 32768,
        chunk_rows: int = 8192,
        include_rerank_fp16: bool = True,
        vector_space: str | None = None,
    ) -> MetalIVFIndex:
        """Build a contiguous Metal IVF index using the streaming 8K-chunk Metal GPU builder."""
        from fast_search.ivf import _validate_doc_ids_for_insert  # noqa: PLC0415

        if codec not in ("pq4d_c16", "gw1b_fwht", "both"):
            raise ValueError(f"codec must be 'pq4d_c16', 'gw1b_fwht', or 'both', got {codec!r}")
        if vecs.ndim != 2:
            raise ValueError(f"vecs must be 2D [N, D], got shape {vecs.shape}")
        n_vecs, dim = int(vecs.shape[0]), validate_v3_dim(int(vecs.shape[1]))
        if isinstance(nlist, (bool, np.bool_)) or not isinstance(nlist, (int, np.integer)) or int(nlist) <= 0:
            raise ValueError(f"nlist must be a positive integer, got {nlist!r}")
        doc_ids_i64, is_identity = _validate_doc_ids_for_insert(doc_ids, n_vecs, 0)
        eff_vs = validate_vector_space(vector_space, dim=dim)
        want_pq = codec in ("pq4d_c16", "both")
        want_gw = codec in ("gw1b_fwht", "both")

        if n_vecs == 0:
            n_words = dim // 32
            return cls(
                dim=dim,
                nlist=0,
                fwht_seed=int(fwht_seed),
                centroids_f32=np.empty((0, dim), dtype=np.float32),
                mu_f32=np.zeros((dim,), dtype=np.float32),
                list_offsets=np.zeros((1,), dtype=np.int32),
                list_vec_idx=np.empty((0,), dtype=np.uint32),
                doc_ids_i64=doc_ids_i64,
                identity_doc_ids=is_identity,
                codebook_f32=np.zeros((16, 4), dtype=np.float32) if want_pq else None,
                ivf_pq_codes=np.empty((0, n_words), dtype=np.uint32) if want_pq else None,
                ivf_pq_sb=np.empty((0, 2), dtype=np.float16) if want_pq else None,
                ivf_gw_bits=np.empty((0, n_words), dtype=np.uint32) if want_gw else None,
                ivf_gw_norms=np.empty((0,), dtype=np.float16) if want_gw else None,
                rerank_fp16=np.empty((0, dim), dtype=np.float16) if include_rerank_fp16 else None,
                vector_space=eff_vs,
                default_codec="gw1b_fwht" if want_gw else "pq4d_c16",
            )

        mx = _resolve_use_metal(True)
        assert mx is not None
        try:
            built = _streaming_ivf_build_metal_arrays(
                vecs,
                nlist=int(nlist),
                fwht_seed=int(fwht_seed),
                kmeans_iters=int(kmeans_iters),
                pq_iters=int(pq_iters),
                max_train_samples=int(max_train_samples),
                chunk_rows=int(chunk_rows),
                include_rerank_fp16=include_rerank_fp16,
                build_pq4d=want_pq,
                build_gw1b=want_gw,
                mx=mx,
            )
        finally:
            _release_mlx_build_cache(mx)
        order = built["order"]
        ivf_pq_codes = (
            np.ascontiguousarray(built["pq_codes"][order], dtype=np.uint32)
            if built["pq_codes"] is not None
            else None
        )
        ivf_pq_sb = (
            np.ascontiguousarray(built["pq_sb"][order], dtype=np.float16)
            if built["pq_sb"] is not None
            else None
        )
        ivf_gw_bits = (
            np.ascontiguousarray(built["gw_bits"][order], dtype=np.uint32)
            if built["gw_bits"] is not None
            else None
        )
        ivf_gw_norms = (
            np.ascontiguousarray(built["gw_norms"][order], dtype=np.float16)
            if built["gw_norms"] is not None
            else None
        )
        return cls(
            dim=dim,
            nlist=int(built["nlist"]),
            fwht_seed=int(fwht_seed),
            centroids_f32=built["centroids_f32"],
            mu_f32=built["mu_f32"],
            list_offsets=built["list_offsets"],
            list_vec_idx=np.ascontiguousarray(order, dtype=np.uint32),
            doc_ids_i64=doc_ids_i64,
            identity_doc_ids=is_identity,
            codebook_f32=built["codebook_f32"],
            ivf_pq_codes=ivf_pq_codes,
            ivf_pq_sb=ivf_pq_sb,
            ivf_gw_bits=ivf_gw_bits,
            ivf_gw_norms=ivf_gw_norms,
            rerank_fp16=built["rerank_fp16"],
            vector_space=eff_vs,
            default_codec="gw1b_fwht" if codec == "gw1b_fwht" else "pq4d_c16",
        )

    @classmethod
    def from_ivfpq4d(cls, index: Any) -> MetalIVFIndex:
        """Build a contiguous list-ordered `MetalIVFIndex` view from any standard `IVFPQ4DIndex`."""
        reason = _unsupported_ivf_layout(index)
        if reason:
            raise ValueError(reason)
        dim = int(index.dim)
        n_vecs = int(index.num_vectors)
        n_words = dim // 32
        list_sizes = np.asarray(index.list_sizes, dtype=np.int32)
        if index.radial_comp and (
            list_sizes.shape != (int(index.nlist),)
            or np.any(list_sizes < 0)
            or list_sizes.sum(dtype=np.int64) != n_vecs
        ):
            raise ValueError("Invalid radial IVF list sizes")
        list_offsets = np.zeros((int(index.nlist) + 1,), dtype=np.int32)
        if list_sizes.size > 0:
            np.cumsum(list_sizes, out=list_offsets[1:])

        if n_vecs == 0:
            return cls(
                dim=dim,
                nlist=int(index.nlist),
                fwht_seed=int(index.fwht_seed),
                centroids_f32=index.centroids_f32,
                mu_f32=index.mu_f32,
                list_offsets=list_offsets,
                list_vec_idx=np.empty((0,), dtype=np.uint32),
                doc_ids_i64=index.doc_ids_i64,
                identity_doc_ids=bool(index._identity_doc_ids),
                codebook_f32=index.codebook_f32,
                ivf_pq_codes=np.empty((0, n_words), dtype=np.uint32),
                ivf_pq_sb=np.empty((0, 2), dtype=np.float16),
                rerank_fp16=index.rerank_fp16,
                vector_space=index.vector_space,
                default_codec="pq4d_c16",
            )

        valid_slots = np.flatnonzero(index.slot_vec_idx >= 0).astype(np.int32)
        ivf_pq_codes = np.empty((valid_slots.size, n_words), dtype=np.uint32)
        unpack_step = 65536
        for st in range(0, valid_slots.size, unpack_step):
            ed = min(st + unpack_step, valid_slots.size)
            sl = valid_slots[st:ed]
            blk_idx = sl >> 5
            lane_idx = sl & 31
            codes_u8 = np.ascontiguousarray(index.packed_blocks[blk_idx, :, lane_idx], dtype=np.uint8)
            ivf_pq_codes[st:ed] = codes_u8.view(np.uint32).reshape(ed - st, n_words)

        ivf_pq_sb = np.ascontiguousarray(index.slot_scale_bias_f16[valid_slots], dtype=np.float16)
        list_vec_idx = np.ascontiguousarray(index.slot_vec_idx[valid_slots], dtype=np.uint32)
        return cls(
            dim=dim,
            nlist=int(index.nlist),
            fwht_seed=int(index.fwht_seed),
            centroids_f32=index.centroids_f32,
            mu_f32=index.mu_f32,
            list_offsets=list_offsets,
            list_vec_idx=list_vec_idx,
            doc_ids_i64=index.doc_ids_i64,
            identity_doc_ids=bool(index._identity_doc_ids),
            codebook_f32=index.codebook_f32,
            ivf_pq_codes=ivf_pq_codes,
            ivf_pq_sb=ivf_pq_sb,
            radial_norms=index.mu_c_norms_f32 if index.radial_comp else None,
            rerank_fp16=index.rerank_fp16,
            vector_space=index.vector_space,
            default_codec="pq4d_c16",
        )

    def _get_mlx_buffers(
        self,
        mx: Any,
        *,
        codec: Literal["pq4d_c16", "gw1b_fwht"],
        need_rerank: bool = False,
        rerank_on_cpu: bool | Literal["auto"] = "auto",
    ) -> dict[str, Any]:
        c = self._mlx_cache
        if "mu" not in c:
            c["mu"] = mx.array(self.mu_f32, dtype=mx.float32)  # guard: allow-fp32
            c["r1"] = mx.array(self._r1_f32, dtype=mx.float32)  # guard: allow-fp32
            c["r2"] = mx.array(self._r2_f32, dtype=mx.float32)  # guard: allow-fp32
            cent_mx = mx.array(self.centroids_f32, dtype=mx.float32)  # guard: allow-fp32
            c["centroids"] = cent_mx if self.radial_norms is not None else mx.contiguous(cent_mx.T)
            c["list_offsets"] = mx.array(self.list_offsets, dtype=mx.int32)
            c["vec_ids"] = mx.array(self.list_vec_idx, dtype=mx.uint32)
            mx.eval(c["mu"], c["r1"], c["r2"], c["centroids"], c["list_offsets"], c["vec_ids"])  # guard: allow-eval

        if codec == "pq4d_c16" and "pq_codes" not in c:
            if self.ivf_pq_codes is None or self.ivf_pq_sb is None or self.codebook_f32 is None:
                raise ValueError("MetalIVFIndex does not contain pq4d_c16 codes")
            c["codebook"] = mx.array(self.codebook_f32, dtype=mx.float32)  # guard: allow-fp32
            c["pq_codes"] = mx.array(self.ivf_pq_codes, dtype=mx.uint32)
            c["pq_sb"] = mx.array(self.ivf_pq_sb, dtype=mx.float16)
            if self.radial_norms is not None:
                c["mu_c_norms"] = mx.array(self.radial_norms, dtype=mx.float32)  # guard: allow-fp32
            mx.eval(c["codebook"], c["pq_codes"], c["pq_sb"])  # guard: allow-eval

        if codec == "gw1b_fwht" and "gw_bits" not in c:
            if self.ivf_gw_bits is None or self.ivf_gw_norms is None:
                raise ValueError("MetalIVFIndex does not contain gw1b_fwht codes")
            c["gw_bits"] = mx.array(self.ivf_gw_bits, dtype=mx.uint32)
            c["gw_norms"] = mx.array(self.ivf_gw_norms, dtype=mx.float16)
            mx.eval(c["gw_bits"], c["gw_norms"])  # guard: allow-eval

        offload_rr = _resolve_rerank_on_cpu(rerank_on_cpu, self.rerank_fp16)
        if need_rerank and not offload_rr and "rerank_fp16" not in c and self.rerank_fp16 is not None:
            c["rerank_fp16"] = mx.array(self.rerank_fp16, dtype=mx.float16)
            mx.eval(c["rerank_fp16"])  # guard: allow-eval
        return c

    def _rescore_stage1_positions_cpu(
        self,
        positions: np.ndarray,
        list_ids: np.ndarray,
        *,
        codec: Literal["pq4d_c16", "gw1b_fwht"],
        radial: bool,
        t_lut_qi: np.ndarray | None = None,
        q_const_qi: float = 0.0,
        coarse_qi: np.ndarray | None = None,
        q_planes_qi: np.ndarray | None = None,
        q_delta_qi: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score exact Stage-1 list positions on CPU matching the fused Metal IVF kernel arithmetic."""
        if positions.size == 0:
            return (
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.uint32),
            )
        dids = self.list_vec_idx[positions].astype(np.uint32, copy=False)
        if codec == "gw1b_fwht":
            assert self.ivf_gw_bits is not None and self.ivf_gw_norms is not None
            assert q_planes_qi is not None
            scale_c = math.sqrt(math.pi / 2.0) / math.sqrt(float(self.dim))
            q_sc = np.float32(np.float32(q_delta_qi) * np.float32(scale_c))
            q_c = np.float32(q_const_qi)
            db = self.ivf_gw_bits[positions]
            dim_i32 = np.int32(self.dim)
            h_vals: list[np.ndarray] = []
            for plane_idx in range(4):
                x = np.bitwise_xor(db, q_planes_qi[plane_idx][None, :])
                xb = np.ascontiguousarray(x, dtype=np.uint32).view(np.uint8)
                h_vals.append(_POPCOUNT_U8_LUT[xb].sum(axis=1, dtype=np.int32))
            acc = (
                (dim_i32 - np.int32(2) * h_vals[0])
                + np.int32(2) * (dim_i32 - np.int32(2) * h_vals[1])
                + np.int32(4) * (dim_i32 - np.int32(2) * h_vals[2])
                + np.int32(8) * (dim_i32 - np.int32(2) * h_vals[3])
            )
            rd = self.ivf_gw_norms[positions].astype(np.float32)
            zero_val = (
                np.float32(np.nan)
                if (math.isnan(float(q_c)) or math.isnan(float(q_sc)))
                else np.float32(0.0)
            )
            sc = np.where(
                rd < np.float32(0.0),
                zero_val,
                q_c + (q_sc * rd) * acc.astype(np.float32) - np.float32(0.5) * rd * rd,
            ).astype(np.float32)
        else:
            assert self.ivf_pq_codes is not None and self.ivf_pq_sb is not None
            assert t_lut_qi is not None
            g_cnt = self.dim // 4
            t_f16 = np.asarray(t_lut_qi, dtype=np.float32).reshape(g_cnt, 16).astype(np.float16).astype(np.float32)
            code_u8 = np.ascontiguousarray(self.ivf_pq_codes[positions], dtype=np.uint32).view(np.uint8)
            nibs = np.empty((positions.size, g_cnt), dtype=np.uint8)
            nibs[:, 0::2] = code_u8 & np.uint8(0x0F)
            nibs[:, 1::2] = code_u8 >> np.uint8(4)
            acc = t_f16[np.arange(g_cnt, dtype=np.intp)[None, :], nibs].sum(axis=1, dtype=np.float32)
            sb = self.ivf_pq_sb[positions].astype(np.float32)
            sd = sb[:, 0]
            bd = sb[:, 1]
            if radial:
                assert coarse_qi is not None and self.radial_norms is not None
                qdc = coarse_qi[list_ids].astype(np.float32, copy=False)
                list_bias = qdc * self.radial_norms[list_ids].astype(np.float32, copy=False)
                sc = np.where(
                    bd >= np.float32(4.0),
                    np.float32(0.0),
                    acc * sd + (qdc * bd + list_bias),
                ).astype(np.float32)
            else:
                q_c = np.float32(q_const_qi)
                zero_val = np.where(
                    np.isnan(q_c) | np.isnan(acc),
                    np.float32(np.nan),
                    np.float32(0.0),
                )
                sc = np.where(
                    bd > np.float32(0.0),
                    zero_val,
                    acc * sd + (q_c + bd),
                ).astype(np.float32)
        return _pack_ivf_keys_u64(sc, dids), sc, dids

    def search(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        nprobe: int = 8,
        rerank_k: int | None = None,
        *,
        codec: Literal["pq4d_c16", "gw1b_fwht"] | None = None,
        rerank_on_cpu: bool | Literal["auto"] = "auto",
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        query_vector_space: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run fused Metal IVF search returning `(scores_f32, doc_ids_i64)` (matching `IVFPQ4DIndex.search`)."""
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="MetalIVFIndex.search",
        )
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if nprobe <= 0:
            raise ValueError(f"nprobe must be positive, got {nprobe}")

        q_arr = np.asarray(queries, dtype=np.float32)
        was_1d = q_arr.ndim == 1
        if was_1d:
            q_arr = q_arr[None, :]
        if q_arr.ndim != 2 or int(q_arr.shape[1]) != self.dim:
            raise ValueError(f"Expected queries shape [Q, {self.dim}] or [{self.dim}], got {q_arr.shape}")

        q_n = int(q_arr.shape[0])
        n_vecs = self.num_vectors
        if q_n == 0 or n_vecs == 0 or self.nlist == 0:
            es = np.full((q_n, top_k), -1e30, dtype=np.float32)
            ei = np.full((q_n, top_k), -1, dtype=np.int64)
            return (es[0], ei[0]) if was_1d else (es, ei)

        eff_codec: Literal["pq4d_c16", "gw1b_fwht"] = (
            self.default_codec if codec is None else codec
        )
        if eff_codec not in ("pq4d_c16", "gw1b_fwht"):
            raise ValueError(f"codec must be 'pq4d_c16' or 'gw1b_fwht', got {eff_codec!r}")

        mx = _resolve_use_metal(True)
        assert mx is not None

        eff_nprobe = min(int(nprobe), self.nlist)
        if self.rerank_fp16 is not None:
            eff_rerank_k = max(int(top_k) * 4, 64) if rerank_k is None else max(0, int(rerank_k))
        else:
            eff_rerank_k = 0
        do_rerank = self.rerank_fp16 is not None and eff_rerank_k > 0
        stage1_k = max(int(top_k), eff_rerank_k)
        use_cpu_rerank = do_rerank and _resolve_rerank_on_cpu(rerank_on_cpu, self.rerank_fp16)

        bufs = self._get_mlx_buffers(
            mx,
            codec=eff_codec,
            need_rerank=(do_rerank and not use_cpu_rerank),
            rerank_on_cpu=use_cpu_rerank,
        )

        q_norm = l2_normalize_f32(q_arr)
        q_mx = mx.array(q_norm, dtype=mx.float32)  # guard: allow-fp32
        radial = self.radial_norms is not None and eff_codec == "pq4d_c16"
        if radial:
            (coarse,) = _build_radial_coarse_kernel()(  # guard: allow-fp32
                inputs=[q_mx, bufs["centroids"]],
                output_shapes=[(q_n, self.nlist)],
                output_dtypes=[mx.float32],
                grid=(((self.nlist + 3) // 4) * 128, q_n, 1),
                threadgroup=(128, 1, 1),
            )
        elif eff_nprobe < self.nlist:
            coarse = mx.matmul(q_mx, bufs["centroids"])
        if eff_nprobe >= self.nlist:
            probed = mx.broadcast_to(
                mx.arange(self.nlist, dtype=mx.uint32)[None, :], (q_n, self.nlist)
            )
        else:
            probed = mx.argpartition(coarse, kth=-eff_nprobe, axis=-1)[:, -eff_nprobe:].astype(
                mx.uint32
            )

        n_words = self.dim // 32
        lanes = 8 if (n_words % 8 == 0) else 4
        vecs_per_tg = 4 * (32 // lanes)
        p_split, m_sw = _resolve_ivf_fused_topk_schedule(q_n, n_vecs, self.nlist, stage1_k, vecs_per_tg)
        n_cand_raw = p_split * vecs_per_tg * m_sw
        cfg = mx.array([p_split], dtype=mx.uint32)

        if eff_codec == "gw1b_fwht":
            q_planes, q_delta, q_const = _q_center_fwht_4bq_metal(
                q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
            )
            kern, _ = _build_ivf_gw1b_4bq_fused_topk_kernel(self.dim, m_per_subwarp=m_sw)
            cand_keys_raw, cand_sc_raw, cand_id_raw = kern(  # guard: allow-fp32
                inputs=[
                    q_planes,
                    q_delta,
                    q_const,
                    mx.contiguous(probed),
                    bufs["list_offsets"],
                    bufs["gw_bits"],
                    bufs["gw_norms"],
                    bufs["vec_ids"],
                    cfg,
                ],
                output_shapes=[(q_n, n_cand_raw), (q_n, n_cand_raw), (q_n, n_cand_raw)],
                output_dtypes=[mx.uint64, mx.float32, mx.uint32],
                grid=(p_split * 128, q_n, 1),
                threadgroup=(128, 1, 1),
            )
        else:
            # The residual codebook rotates raw normalized queries, not q - global_mu.
            mu = mx.zeros_like(bufs["mu"]) if radial else bufs["mu"]
            q_rot, q_const = _q_center_fwht_rotate_metal(q_mx, mu, bufs["r1"], bufs["r2"])
            t_lut = mx.contiguous(_pq4d_build_lut_mlx(q_rot.reshape(q_n, self.dim // 4, 4), bufs["codebook"]))
            kern, _ = _build_ivf_pq4d_fused_topk_kernel(self.dim, m_per_subwarp=m_sw, radial=radial)
            cand_keys_raw, cand_sc_raw, cand_id_raw = kern(  # guard: allow-fp32
                inputs=[
                    t_lut,
                    *([mx.contiguous(coarse), bufs["mu_c_norms"]] if radial else [q_const]),
                    mx.contiguous(probed),
                    bufs["list_offsets"],
                    bufs["pq_codes"],
                    bufs["pq_sb"],
                    bufs["vec_ids"],
                    cfg,
                ],
                output_shapes=[(q_n, n_cand_raw), (q_n, n_cand_raw), (q_n, n_cand_raw)],
                output_dtypes=[mx.uint64, mx.float32, mx.uint32],
                grid=(p_split * 128, q_n, 1),
                threadgroup=(128, 1, 1),
            )

        n_groups = p_split * vecs_per_tg
        group_min_mx = mx.min(cand_keys_raw.reshape(q_n, n_groups, m_sw), axis=-1)

        def _recover_saturated_queries(
            cid_u32_arr: np.ndarray,
            csc_f32_arr: np.ndarray | None,
            sat_mask_src: Any,
        ) -> np.ndarray:
            """Rescan ONLY saturated partitions for affected queries and patch their shortlists in-place."""
            if eff_codec == "gw1b_fwht":
                mx.eval(
                    sat_mask_src, probed, cand_keys_raw, cand_sc_raw, cand_id_raw, q_planes, q_delta, q_const
                )  # guard: allow-eval
                qp_np = np.asarray(q_planes, dtype=np.uint32)
                qd_np = np.asarray(q_delta, dtype=np.float32)
                qc_np = np.asarray(q_const, dtype=np.float32)
                tl_np = None
                coarse_np = None
            else:
                eval_list: list[Any] = [
                    sat_mask_src, probed, cand_keys_raw, cand_sc_raw, cand_id_raw, t_lut
                ]
                if radial:
                    eval_list.append(coarse)
                else:
                    eval_list.append(q_const)
                mx.eval(*eval_list)  # guard: allow-eval
                tl_np = np.asarray(t_lut, dtype=np.float32)
                coarse_np = np.asarray(coarse, dtype=np.float32) if radial else None
                qc_np = None if radial else np.asarray(q_const, dtype=np.float32)
                qp_np = None
                qd_np = None

            sat_np = np.asarray(sat_mask_src, dtype=np.bool_)
            sat_qis = np.flatnonzero(sat_np.any(axis=1))
            if sat_qis.size == 0:
                return sat_qis
            probed_np = np.asarray(probed, dtype=np.uint32)
            raw_keys_np = np.asarray(cand_keys_raw, dtype=np.uint64)
            raw_sc_np = np.asarray(cand_sc_raw, dtype=np.float32)
            raw_id_np = np.asarray(cand_id_raw, dtype=np.uint32)

            def _rescore_sub(local_qi: int, group_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
                orig_qi = int(sat_qis[local_qi])
                pos, lids = _collect_ivf_group_positions(
                    probed_np[orig_qi],
                    self.list_offsets,
                    group_id,
                    n_groups,
                    radial=radial,
                )
                if pos.size <= m_sw:
                    return None
                return self._rescore_stage1_positions_cpu(
                    pos,
                    lids,
                    codec=eff_codec,
                    radial=radial,
                    t_lut_qi=(tl_np[orig_qi] if tl_np is not None else None),
                    q_const_qi=(float(qc_np[orig_qi]) if qc_np is not None else 0.0),
                    coarse_qi=(coarse_np[orig_qi] if coarse_np is not None else None),
                    q_planes_qi=(qp_np[orig_qi] if qp_np is not None else None),
                    q_delta_qi=(float(qd_np[orig_qi]) if qd_np is not None else 0.0),
                )

            rec_ids, rec_sc, _ = certify_and_recover_ivf_shortlist(
                raw_keys_np[sat_qis],
                raw_sc_np[sat_qis],
                raw_id_np[sat_qis],
                m_per_subwarp=m_sw,
                stage1_k=stage1_k,
                rescore_group_fn=_rescore_sub,
            )
            cid_u32_arr[sat_qis] = rec_ids
            if csc_f32_arr is not None:
                csc_f32_arr[sat_qis] = rec_sc
            return sat_qis

        if not do_rerank and self._identity_doc_ids and stage1_k <= 16:
            # Part C (`fs-n7un`) composed with Dr. Top-k Rule-3 saturation check (`fs-rtmi`):
            # order Stage-1 entries on device and fuse the 1-scalar saturation flag into the
            # same GPU sync (0 extra syncs on the unsaturated fast path).
            dev = final_topk_metal(
                mx,
                cand_sc_raw,
                cand_id_raw,
                int(top_k),
                drop_invalid=True,
                stage1_nan_first=True,
                out_i64=True,
            )
            if dev is not None:
                if n_cand_raw > stage1_k:
                    tau_k_dev = mx.min(_pack_ivf_keys_u64_mlx(mx, dev[1], dev[0]), axis=-1, keepdims=True)
                else:
                    tau_k_dev = mx.zeros((q_n, 1), dtype=mx.uint64)
                sat_mask_dev = (group_min_mx > mx.array(0, dtype=mx.uint64)) & (group_min_mx >= tau_k_dev)
                any_sat_dev = mx.any(sat_mask_dev)
                mx.eval(*dev, any_sat_dev)  # guard: allow-eval
                out_sc, out_id = _device_topk_result(mx, dev, q_n, int(top_k), False, eval_dev=False)
                if bool(any_sat_dev):
                    rec_ids_all = np.full((q_n, stage1_k), np.uint32(_INVALID_U32), dtype=np.uint32)
                    rec_sc_all = np.full((q_n, stage1_k), -1e30, dtype=np.float32)
                    sat_qis = _recover_saturated_queries(rec_ids_all, rec_sc_all, sat_mask_dev)
                    if sat_qis.size > 0:
                        r_ids = rec_ids_all[sat_qis]
                        r_sc = rec_sc_all[sat_qis]
                        s_id, s_sc = exact_topk_rows(
                            r_sc, r_ids, int(top_k), valid=(r_ids != np.uint32(_INVALID_U32)), id_dtype=np.int64
                        )
                        out_id[sat_qis] = s_id
                        out_sc[sat_qis] = s_sc
                return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        if n_cand_raw > stage1_k:
            top_loc = mx.argpartition(cand_keys_raw, kth=-stage1_k, axis=-1)[:, -stage1_k:]
            cand_keys_mx = mx.take_along_axis(cand_keys_raw, top_loc, axis=-1)
            cand_ids_mx = mx.take_along_axis(cand_id_raw, top_loc, axis=-1)
            cand_sc_mx = mx.take_along_axis(cand_sc_raw, top_loc, axis=-1)
            tau_k_mx = mx.min(cand_keys_mx, axis=-1, keepdims=True)
        else:
            cand_ids_mx = cand_id_raw
            cand_sc_mx = cand_sc_raw
            tau_k_mx = mx.zeros((q_n, 1), dtype=mx.uint64)
        sat_mask_mx = (group_min_mx > mx.array(0, dtype=mx.uint64)) & (group_min_mx >= tau_k_mx)
        any_sat_mx = mx.any(sat_mask_mx)

        if do_rerank and use_cpu_rerank:
            assert self.rerank_fp16 is not None
            mx.eval(cand_ids_mx, any_sat_mx)  # guard: allow-eval
            cid_u32 = np.array(cand_ids_mx, dtype=np.uint32, copy=True)
            if bool(any_sat_mx):
                _recover_saturated_queries(cid_u32, None, sat_mask_mx)
            valid_mask = cid_u32 != np.uint32(_INVALID_U32)
            cand_i32 = np.where(valid_mask, cid_u32.astype(np.int32), np.int32(-1)).astype(
                np.int32, copy=False
            )
            q_f16 = np.ascontiguousarray(q_norm.astype(np.float16).astype(np.float32), dtype=np.float32)
            if self._identity_doc_ids:
                rr_i, rr_s = rerank_dense_fp16_candidates_fast(
                    q_f16,
                    self.rerank_fp16,
                    cand_i32,
                    k=int(top_k),
                    cpu_backend=cpu_backend,
                    max_threads=int(max_threads),
                )
                out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
                out_id = np.full((q_n, top_k), -1, dtype=np.int64)
                out_id[:, :top_k] = rr_i.astype(np.int64, copy=False)
                out_sc[:, :top_k] = rr_s
                return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)
            cand_scores = rerank_dense_fp16_candidates_fast(
                q_f16,
                self.rerank_fp16,
                cand_i32,
                k=None,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
            dids = self.doc_ids_i64[np.where(valid_mask, cand_i32, 0)]
            out_id, out_sc = exact_topk_rows(
                cand_scores, dids, int(top_k), valid=valid_mask, id_dtype=np.int64
            )
            return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        if do_rerank:
            rr_mx = bufs["rerank_fp16"]
            valid_mx = cand_ids_mx != mx.array(_INVALID_U32, dtype=mx.uint32)
            safe_ids = mx.where(valid_mx, cand_ids_mx, mx.array(0, dtype=mx.uint32))
            rr_raw = rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, safe_ids, self.dim)
            cand_sc_mx = mx.where(
                valid_mx, rr_raw, mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
            )
            if self._identity_doc_ids:
                # Part B (`fs-n7un`) composed with Dr. Top-k Rule-3 saturation recovery (`fs-rtmi`):
                dev = final_topk_metal(
                    mx, cand_sc_mx, cand_ids_mx, int(top_k), drop_invalid=True, out_i64=True
                )
                if dev is not None:
                    mx.eval(*dev, any_sat_mx)  # guard: allow-eval
                    out_sc, out_id = _device_topk_result(mx, dev, q_n, int(top_k), False, eval_dev=False)
                    if bool(any_sat_mx):
                        rec_ids_all = np.full((q_n, stage1_k), np.uint32(_INVALID_U32), dtype=np.uint32)
                        sat_qis = _recover_saturated_queries(rec_ids_all, None, sat_mask_mx)
                        if sat_qis.size > 0:
                            r_ids = rec_ids_all[sat_qis]
                            rec_ids_mx = mx.array(r_ids, dtype=mx.uint32)
                            valid_rec_mx = rec_ids_mx != mx.array(_INVALID_U32, dtype=mx.uint32)
                            safe_rec_ids = mx.where(valid_rec_mx, rec_ids_mx, mx.array(0, dtype=mx.uint32))
                            q_sat_mx = mx.array(q_norm[sat_qis], dtype=mx.float16)
                            rr_sat = rerank_dense_fp16_batch_metal(q_sat_mx, rr_mx, safe_rec_ids, self.dim)
                            rr_sat_masked = mx.where(
                                valid_rec_mx, rr_sat, mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
                            )
                            mx.eval(rr_sat_masked)  # guard: allow-eval
                            r_sc = np.asarray(rr_sat_masked, dtype=np.float32)
                            s_id, s_sc = exact_topk_rows(
                                r_sc, r_ids, int(top_k), valid=(r_ids != np.uint32(_INVALID_U32)), id_dtype=np.int64
                            )
                            out_id[sat_qis] = s_id
                            out_sc[sat_qis] = s_sc
                    return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        mx.eval(cand_ids_mx, cand_sc_mx, any_sat_mx)  # guard: allow-eval
        cid_u32 = np.array(cand_ids_mx, dtype=np.uint32, copy=True)
        csc_f32 = np.array(cand_sc_mx, dtype=np.float32, copy=True)
        if bool(any_sat_mx):
            sat_qis = _recover_saturated_queries(cid_u32, None if do_rerank else csc_f32, sat_mask_mx)
            if do_rerank and sat_qis.size > 0:
                rr_mx = bufs["rerank_fp16"]
                rec_ids_mx = mx.array(cid_u32[sat_qis], dtype=mx.uint32)
                valid_rec_mx = rec_ids_mx != mx.array(_INVALID_U32, dtype=mx.uint32)
                safe_rec_ids = mx.where(valid_rec_mx, rec_ids_mx, mx.array(0, dtype=mx.uint32))
                q_sat_mx = mx.array(q_norm[sat_qis], dtype=mx.float16)
                rr_sat = rerank_dense_fp16_batch_metal(q_sat_mx, rr_mx, safe_rec_ids, self.dim)
                rr_sat_masked = mx.where(
                    valid_rec_mx, rr_sat, mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
                )
                mx.eval(rr_sat_masked)  # guard: allow-eval
                csc_f32[sat_qis] = np.asarray(rr_sat_masked, dtype=np.float32)

        valid = cid_u32 != np.uint32(_INVALID_U32)
        dids = cid_u32 if self._identity_doc_ids else self.doc_ids_i64[np.where(valid, cid_u32, 0)]
        out_id, out_sc = exact_topk_rows(csc_f32, dids, int(top_k), valid=valid, id_dtype=np.int64)
        return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)


# ---------------------------------------------------------------------------
# Drop-In Wrapper for `IVFPQ4DIndex.search`
# ---------------------------------------------------------------------------


def _unsupported_ivf_layout(index: Any) -> str | None:
    """Reject packed layouts that require different deduplication or sentinel rules."""
    if index.soar_enabled:
        return "SOAR requires CPU duplicate handling"
    if index.residual_mu_c:
        if not index.radial_comp:
            return "Legacy residual IVF requires CPU scoring without radial correction"
        if index.mu_c_norms_f32 is None:
            return "Missing centroid norms for radial correction"
        if not index._identity_doc_ids:
            return "Residual IVF with custom document IDs requires CPU tie handling"
    return None


def search_ivfpq4d_metal(
    index: Any,
    queries: np.ndarray,
    top_k: int = 10,
    nprobe: int = 8,
    rerank_k: int | None = None,
    *,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int | None = None,
    query_vector_space: str | None = None,
    force_metal: bool = False,
    rerank_on_cpu: bool | Literal["auto"] = "auto",
    _fallback_cpu: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Auto-routed Metal IVF search over any standard `IVFPQ4DIndex` (`fs-id6i`).

    Enforces the Apple Silicon UMA auto-routing boundary:
      - Delegates `N <= 250_000` with `B < 4` (including `B == 1`), filtered queries, `dim > 2048`,
        and CPU-only hosts cleanly to CPU `index.search(...)` (or returns `None` when `_fallback_cpu=False`
        so `IVFPQ4DIndex.search` can fall through without recursion).
      - Uses Metal fused list-probed register-TopK for `B >= 4`, `N > 250_000`, or `force_metal=True`.
      - Corrected residual indexes use Metal only when forced. SOAR, custom residual document IDs,
        uncorrected residual layouts and nonfinite inputs use the CPU even if Metal is requested.
    """
    q_arr = np.asarray(queries, dtype=np.float32)
    q_n = 1 if q_arr.ndim == 1 else (int(q_arr.shape[0]) if q_arr.ndim == 2 else 0)
    has_filter = (allow_ids is not None) or (allow_mask is not None)
    # Preserve CPU as the automatic baseline for residual indexes until a
    # workload-specific crossover is verified independently of global-mean IVF.
    cpu_only = _unsupported_ivf_layout(index) or (index.residual_mu_c and not force_metal)
    if cpu_only or not np.isfinite(q_arr).all() or not should_use_metal_ivf(
        index.num_vectors,
        q_n,
        dim=index.dim,
        has_filter=has_filter,
        force_metal=force_metal,
    ):
        if not _fallback_cpu:
            return None
        return index.search(
            queries,
            top_k=top_k,
            nprobe=nprobe,
            rerank_k=rerank_k,
            allow_ids=allow_ids,
            allow_mask=allow_mask,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
            query_vector_space=query_vector_space,
        )

    cache_key = (
        int(index.num_vectors),
        int(index.total_blocks),
        int(index.nlist),
        id(index.packed_blocks),
        id(index.mu_c_norms_f32),
        id(index.rerank_fp16),
    )
    cached = getattr(index, "_metal_ivf_cache", None)
    if cached is not None and cached[0] == cache_key:
        metal_idx: MetalIVFIndex = cached[1]
    else:
        metal_idx = MetalIVFIndex.from_ivfpq4d(index)
        try:
            index._metal_ivf_cache = (cache_key, metal_idx)
        except Exception:
            pass

    eff_thr = int(index.max_threads) if max_threads is None else int(max_threads)
    return metal_idx.search(
        queries,
        top_k=top_k,
        nprobe=nprobe,
        rerank_k=rerank_k,
        codec="pq4d_c16",
        rerank_on_cpu=rerank_on_cpu,
        cpu_backend=cpu_backend,
        max_threads=eff_thr,
        query_vector_space=query_vector_space,
    )


__all__ = [
    "CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES",
    "METAL_IVF_SMALL_N_MIN_BATCH",
    "METAL_IVF_SMALL_N_THRESHOLD",
    "MetalIVFCodec",
    "MetalIVFIndex",
    "build_ivfpq4d_metal",
    "certify_and_recover_ivf_shortlist",
    "search_ivfpq4d_metal",
    "should_use_metal_ivf",
]
