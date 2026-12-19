"""Sublinear pure-CPU IVF-FastScan (`IVFPQ4DIndex` & `IVFMaxSimIndex`) for Linux x64 & Apple Silicon.

100% pure-CPU (ZERO `mlx` imports) sublinear retrieval over `.vpack v3` `pq4d_c16` codes:
  1. `IVFPQ4DIndex`: Coarse spherical k-means++ inverted lists (`nlist`), shared 4D codebook
     `Q[16, 4]`, 64-byte-aligned transposed 32-doc FastScan blocks, adaptive in-scan bitset
     metadata filtering with 32-doc block-skipping, O(1)-refit incremental `append()` that
     refills partial tail blocks without re-encoding the corpus, and zero-copy `save_mmap()` /
     `load_mmap()` with safe `madvise` hints for multi-worker page-cache sharing.
  2. `IVFMaxSimIndex`: Multi-vector ColBERT/PLAID-style token-centroid inverted lists solving
     the single-vector sign-rank wall at droplet scale, with coarse centroid-interaction routing,
     in-scan doc bitset filtering, zero-temp `pq4d_c16` Fused MaxSim FastScan + optional exact
     FP16 polish, incremental `append()`, and zero-copy `save_mmap()` / `load_mmap()`.
"""

from __future__ import annotations

import atexit
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import json
import math
import mmap
import os
import sys
from pathlib import Path
import tempfile
import threading
from typing import Any, Literal

import numpy as np

from fast_search.backends import cpu as _cpu_kernels
from fast_search.codecs.common import _resolve_use_metal
from fast_search.codecs.pq4d import pq4d_c16_maxsim_score_candidates_metal
from fast_search.backends.ivf_native import (
    ivf_count_allowed_per_list_fast,
    ivf_soar_batch_topk_fast,
    warp_select_route_batch_fast,
)
from fast_search.codecs.adaptive_rescore import close_handles
from fast_search.backends.cpu import (
    CpuBackendMode,
    detect_cpu_isa,
    exact_topk_rows,
    fp16_maxsim_rerank_candidates_fast,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_ivf_batch_topk_fastscan,
    pq4d_c16_score_maxsim_fastscan,
    pq4d_c16_topk_dense_fastscan,
    rerank_dense_fp16_candidates_fast,
)
from fast_search.index import (
    _align64,
    _write_aligned_shard,
    _fn_accepts_kwarg,
    _resolve_allow_filter,
    _safe_madvise,
    pack_allow_bitset,
    validate_vector_space,
    validate_vector_space_match,
)
from fast_search.vpack import (
    DEFAULT_FWHT_SEED,
    _cached_fwht_signs,
    encode_pq4d_c16_with_codebook,
    fit_and_encode_pq4d_c16,
    fwht128x2,
    l2_normalize_f32,
    maxsim_aggregate_cpu,
    pq4d_c16_score_dense_cpu,
    validate_v3_dim,
)

_IVF_PQ4D_MAGIC: bytes = b"FSIVFPQ1"
_IVF_MAXSIM_MAGIC: bytes = b"FSIVFMS1"
_IVF_SCHEMA_VERSION: str = "1"
_IVF_ALIGN: int = 64
_PAD_BIAS_F16: np.float16 = np.float16(-65504.0)
_DELTA_RAD_CLIP: float = 3.5
_ZERO_NORM_SENTINEL_RADIAL_F16: np.float16 = np.float16(4.0)
_AUTO_NPROBE_COEFF: float = 1.3
_DIRECT_FP16_CROSSOVER_CAP: int = 2048
_BYTE_POPCNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

_IVF_POOL_LOCK = threading.Lock()
_IVF_POOL: ThreadPoolExecutor | None = None


def compute_auto_nprobe(
    nlist: int,
    top_k: int,
    *,
    coeff: float = _AUTO_NPROBE_COEFF,
    max_nprobe: int | None = None,
) -> int:
    """Compute SereneDB-style auto-nprobe `ceil(coeff * log10(max(k, 10)) * sqrt(nlist))` clamped `[1, nlist]`."""
    nl = int(nlist)
    if nl <= 0:
        return 0
    k_eff = max(int(top_k), 10)
    raw = math.ceil(float(coeff) * math.log10(float(k_eff)) * math.sqrt(float(nl)))
    val = max(1, min(nl, int(raw)))
    if max_nprobe is not None:
        val = min(val, max(1, int(max_nprobe)))
    return val


def _compute_list_delta_rad_f16(
    x_norm_c: np.ndarray,
    codes_u32_c: np.ndarray,
    scales_f16_c: np.ndarray,
    c_unit_c: np.ndarray,
    c_unit_rot_c: np.ndarray,
    mu_c_norm: float,
    codebook_f32: np.ndarray,
    *,
    clip_abs: float = _DELTA_RAD_CLIP,
) -> np.ndarray:
    """Compute clipped zero-byte radial error `delta_rad = c_hat @ (r_i - r_hat_i)` in FP16 via build-time LUT."""
    sz = int(x_norm_c.shape[0])
    if sz <= 0:
        return np.empty((0,), dtype=np.float16)
    dim = int(x_norm_c.shape[1])
    g_cnt = dim // 4
    n_bytes = dim // 8
    codes_u8 = np.ascontiguousarray(codes_u32_c, dtype=np.uint32).view(np.uint8).reshape(sz, n_bytes)
    nibs = np.empty((sz, 2 * n_bytes), dtype=np.uint8)
    nibs[:, 0::2] = codes_u8 & np.uint8(0x0F)
    nibs[:, 1::2] = codes_u8 >> np.uint8(4)
    c_lut = np.einsum("gd,cd->gc", c_unit_rot_c.reshape(g_cnt, 4), codebook_f32, optimize=True).astype(
        np.float32, copy=False
    )
    g_idx = np.arange(g_cnt, dtype=np.int32)[None, :]
    dot_dc = c_lut[g_idx, nibs].sum(axis=1, dtype=np.float64).astype(np.float32)
    rad_true = (x_norm_c @ c_unit_c) - np.float32(mu_c_norm)
    rad_hat = scales_f16_c.astype(np.float32) * dot_dc
    return np.clip(rad_true - rad_hat, -float(clip_abs), float(clip_abs)).astype(np.float16)


def _resolve_ivf_outer_workers(eff_thr_cfg: int, q_n: int) -> int:
    """Choose Python query workers using the explicit hint or the job’s OpenMP thread limit."""
    if eff_thr_cfg == 1 or q_n < 4:
        return 1
    try:
        isa = detect_cpu_isa()
        hw = int(isa.get("p_cores") or isa.get("effective_cpu_count") or os.cpu_count() or 1)
    except Exception:
        hw = int(os.cpu_count() or 1)
    hw = max(1, min(64, hw))
    if eff_thr_cfg <= 0:
        outer = os.environ.get("OMP_NUM_THREADS", "0").partition(",")[0]
        try:
            eff_thr_cfg = int(outer)
        except ValueError:
            eff_thr_cfg = 0
    eff = min(hw, eff_thr_cfg) if eff_thr_cfg > 0 else hw
    return max(1, min(q_n, eff))


def _get_ivf_thread_pool(min_workers: int) -> ThreadPoolExecutor:
    """Lazy persistent thread pool for pure-Python/fallback outer-Q IVF batching."""
    global _IVF_POOL
    target = max(2, min(32, int(min_workers)))
    with _IVF_POOL_LOCK:
        if _IVF_POOL is None:
            cap = max(target, min(32, int(os.cpu_count() or 4)))
            _IVF_POOL = ThreadPoolExecutor(max_workers=cap, thread_name_prefix="fs-ivf-q")
            atexit.register(_shutdown_ivf_thread_pool)
        return _IVF_POOL


def _shutdown_ivf_thread_pool() -> None:
    global _IVF_POOL
    with _IVF_POOL_LOCK:
        pool = _IVF_POOL
        _IVF_POOL = None
    if pool is not None:
        pool.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Pure-CPU Coarse Spherical K-Means++ & Shared Helpers
# ---------------------------------------------------------------------------


def _prepare_pq4d_queries_cpu(
    q_norm: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast query centering + 2-pass FWHT for `pq4d_c16` (skips unused sign-bit packing & norm sqrt)."""
    q_c = q_norm - mu_f32[None, :]
    q_rot = fwht128x2(q_c, r1_f32, r2_f32)
    q_sq = np.einsum("ij,ij->i", q_c, q_c, dtype=np.float32)
    q_const = (np.float32(1.0) - np.float32(0.5) * q_sq).astype(np.float32)
    return q_rot, q_const


def _map_local_slots_to_global(
    loc_slots: np.ndarray,
    ranges: list[tuple[int, int]],
) -> np.ndarray:
    """Map local slot IDs from concatenated block ranges back to global slot IDs in O(k log nprobe)."""
    if loc_slots.size == 0:
        return np.empty((0,), dtype=np.int32)
    if len(ranges) == 1:
        return (loc_slots.astype(np.int32, copy=False) + np.int32(ranges[0][0] * 32)).astype(np.int32)
    n_r = len(ranges)
    cum = np.empty((n_r + 1,), dtype=np.int32)
    starts = np.empty((n_r,), dtype=np.int32)
    cum[0] = 0
    acc = 0
    for idx, (b0, b1) in enumerate(ranges):
        starts[idx] = b0
        acc += b1 - b0
        cum[idx + 1] = acc
    loc_i32 = loc_slots.astype(np.int32, copy=False)
    loc_blk = loc_i32 >> np.int32(5)
    lane = loc_i32 & np.int32(31)
    ri = np.searchsorted(cum, loc_blk, side="right") - 1
    glob_blk = starts[ri] + (loc_blk - cum[ri])
    return ((glob_blk << np.int32(5)) | lane).astype(np.int32)


def _train_spherical_kmeans_pp(
    normed: np.ndarray,
    nlist: int,
    *,
    iters: int = 15,
    max_train_samples: int = 32768,
    seed: int = DEFAULT_FWHT_SEED + 7,
) -> np.ndarray:
    """Train L2-normalized spherical k-means++ centroids `[eff_nlist, D]` float32 on pure CPU."""
    n_vecs, dim = int(normed.shape[0]), int(normed.shape[1])
    if n_vecs == 0:
        return np.empty((0, dim), dtype=np.float32)
    eff_nlist = max(1, min(int(nlist), n_vecs))
    rng = np.random.default_rng(int(seed))

    n_samp = min(n_vecs, max(int(max_train_samples), eff_nlist * 32))
    if n_samp < n_vecs:
        samp_idx = rng.choice(n_vecs, size=n_samp, replace=False)
        samp = np.ascontiguousarray(normed[samp_idx], dtype=np.float32)
    else:
        samp = np.ascontiguousarray(normed, dtype=np.float32)
        n_samp = n_vecs

    # Spherical k-means++ seeding: ||x - c||^2 = 2 - 2 <x, c> (1 SGEMV per centroid!)
    centroids = np.empty((eff_nlist, dim), dtype=np.float32)
    first = int(rng.integers(0, n_samp))
    centroids[0] = samp[first]
    max_sim = samp @ centroids[0]
    for ci in range(1, eff_nlist):
        d2 = np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * max_sim)
        tot = float(np.sum(d2, dtype=np.float64))
        if tot > 1e-12:
            probs = d2.astype(np.float64) / tot
            pick = int(rng.choice(n_samp, p=probs))
        else:
            pick = int(rng.integers(0, n_samp))
        centroids[ci] = samp[pick]
        new_sim = samp @ centroids[ci]
        max_sim = np.maximum(max_sim, new_sim)

    centroids = l2_normalize_f32(centroids)
    if eff_nlist == 1:
        mean_v = np.mean(samp, axis=0, dtype=np.float64).astype(np.float32)
        norm = float(np.linalg.norm(mean_v))
        if norm > 1e-12:
            centroids[0] = mean_v / np.float32(norm)
        return centroids

    # Vectorized spherical Lloyd iterations (argsort + np.add.reduceat avoids slow np.add.at)
    chunk = 8192
    assign = np.empty((n_samp,), dtype=np.int32)
    best_sim = np.empty((n_samp,), dtype=np.float32)
    for _ in range(max(1, int(iters))):
        cent_t = np.ascontiguousarray(centroids.T, dtype=np.float32)
        for st in range(0, n_samp, chunk):
            ed = min(st + chunk, n_samp)
            sims = samp[st:ed] @ cent_t
            a_blk = np.argmax(sims, axis=1).astype(np.int32)
            assign[st:ed] = a_blk
            best_sim[st:ed] = sims[np.arange(ed - st), a_blk]

        counts = np.bincount(assign, minlength=eff_nlist)
        order = np.argsort(assign, kind="mergesort")
        non_empty = np.flatnonzero(counts > 0)
        if non_empty.size > 0:
            starts = np.zeros((non_empty.size,), dtype=np.int64)
            if non_empty.size > 1:
                np.cumsum(counts[non_empty[:-1]], out=starts[1:])
            sums = np.add.reduceat(samp[order], starts, axis=0)
            centroids[non_empty] = l2_normalize_f32(sums)

        empty_c = np.flatnonzero(counts == 0)
        if empty_c.size > 0:
            # Re-seed empty centroids from the worst-represented sample vectors
            worst_idx = np.argpartition(best_sim, min(empty_c.size, n_samp - 1))[: empty_c.size]
            centroids[empty_c] = samp[worst_idx]
            centroids[empty_c] = l2_normalize_f32(centroids[empty_c])

    return np.ascontiguousarray(centroids, dtype=np.float32)


def _assign_to_centroids_chunked(
    normed: np.ndarray,
    centroids_f32: np.ndarray,
    *,
    chunk: int = 16384,
) -> np.ndarray:
    """Assign L2-normalized `[N, D]` vectors to nearest unit centroids `[nlist, D]` -> `int32[N]`."""
    n_vecs = int(normed.shape[0])
    if n_vecs == 0:
        return np.empty((0,), dtype=np.int32)
    if int(centroids_f32.shape[0]) <= 1:
        return np.zeros((n_vecs,), dtype=np.int32)
    cent_t = np.ascontiguousarray(centroids_f32.T, dtype=np.float32)
    out = np.empty((n_vecs,), dtype=np.int32)
    for st in range(0, n_vecs, chunk):
        ed = min(st + chunk, n_vecs)
        out[st:ed] = np.argmax(normed[st:ed] @ cent_t, axis=1).astype(np.int32)
    return out


def _assign_and_margin_chunked(
    normed: np.ndarray,
    centroids_f32: np.ndarray,
    *,
    compute_mu_c: bool = False,
    chunk: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Assign unit vectors to nearest centroids, returning `(c1, top1_minus_top2_margin, optional_mu_c)`."""
    n_vecs, dim = int(normed.shape[0]), int(normed.shape[1])
    nlist = int(centroids_f32.shape[0])
    if n_vecs == 0:
        mu_empty = np.zeros((nlist, dim), dtype=np.float32) if compute_mu_c else None
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32), mu_empty
    cent_t = np.ascontiguousarray(centroids_f32.T, dtype=np.float32)
    c1 = np.empty((n_vecs,), dtype=np.int32)
    margin = np.empty((n_vecs,), dtype=np.float32)
    mu_sum = np.zeros((nlist, dim), dtype=np.float64) if compute_mu_c else None
    mu_cnt = np.zeros((nlist,), dtype=np.int64) if compute_mu_c else None

    for st in range(0, n_vecs, chunk):
        ed = min(st + chunk, n_vecs)
        x = np.ascontiguousarray(normed[st:ed], dtype=np.float32)
        if nlist >= 2:
            sims = x @ cent_t
            rows = np.arange(ed - st)
            top2 = np.argpartition(-sims, 1, axis=1)[:, :2]
            s0 = sims[rows, top2[:, 0]]
            s1 = sims[rows, top2[:, 1]]
            swap = s1 > s0
            best1 = np.where(swap, top2[:, 1], top2[:, 0]).astype(np.int32)
            sim1 = np.where(swap, s1, s0)
            sim2 = np.where(swap, s0, s1)
            margin[st:ed] = (sim1 - sim2).astype(np.float32, copy=False)
        else:
            best1 = np.zeros((ed - st,), dtype=np.int32)
            margin[st:ed] = np.float32(0.0)
        c1[st:ed] = best1
        if compute_mu_c:
            assert mu_sum is not None and mu_cnt is not None
            cnt_b = np.bincount(best1, minlength=nlist)
            mu_cnt += cnt_b
            ord_b = np.argsort(best1, kind="mergesort")
            ne = np.flatnonzero(cnt_b > 0)
            if ne.size > 0:
                starts = np.zeros((ne.size,), dtype=np.int64)
                if ne.size > 1:
                    np.cumsum(cnt_b[ne[:-1]], out=starts[1:])
                mu_sum[ne] += np.add.reduceat(x[ord_b].astype(np.float64), starts, axis=0)

    if not compute_mu_c:
        return c1, margin, None
    assert mu_sum is not None and mu_cnt is not None
    mu_c = np.zeros((nlist, dim), dtype=np.float32)
    ne_all = mu_cnt > 0
    mu_c[ne_all] = (mu_sum[ne_all] / mu_cnt[ne_all, None]).astype(np.float32)
    return c1, margin, mu_c


def _compute_list_popcnt(
    slot_bitset: np.ndarray,
    list_block_offsets: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Compute `(list_pop [nlist] int32, total_active_blocks)` from a 64-bit slot bitset in O(total_blocks)."""
    nlist = max(0, int(list_block_offsets.size) - 1)
    if nlist == 0:
        return np.empty((0,), dtype=np.int32), 0
    total_blocks = int(list_block_offsets[-1])
    if total_blocks <= 0:
        return np.zeros((nlist,), dtype=np.int32), 0

    bs_u64 = np.ascontiguousarray(slot_bitset, dtype=np.uint64)
    if sys.byteorder == "little":
        bs_u32 = bs_u64.view(np.uint32)[:total_blocks]
    else:
        n_words = int(bs_u64.size)
        bs_u32_full = np.empty((n_words * 2,), dtype=np.uint32)
        bs_u32_full[0::2] = (bs_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        bs_u32_full[1::2] = (bs_u64 >> np.uint64(32)).astype(np.uint32)
        bs_u32 = bs_u32_full[:total_blocks]

    bw = getattr(np, "bitwise_count", None)
    if bw is not None:
        blk_pop = bw(bs_u32).astype(np.int32, copy=False)
    else:
        b8 = bs_u32.view(np.uint8).reshape(total_blocks, 4)
        blk_pop = _BYTE_POPCNT_LUT[b8].sum(axis=1, dtype=np.int32)

    active_blocks = int(np.count_nonzero(blk_pop))
    csum = np.empty((total_blocks + 1,), dtype=np.int32)
    csum[0] = 0
    np.cumsum(blk_pop, out=csum[1:])
    list_pop = (csum[list_block_offsets[1:]] - csum[list_block_offsets[:-1]]).astype(np.int32, copy=False)
    return list_pop, active_blocks


def _exact_topk_custom_ids(
    scores_row: np.ndarray,
    doc_ids_row: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select exact top-k sorted by `(-score, doc_id)` immune to `argpartition` tie arbitrariness."""
    n = int(scores_row.size)
    if n == 0 or top_k <= 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)
    finite_mask = ~np.isnan(scores_row)
    if not bool(np.all(finite_mask)):
        scores_row = scores_row[finite_mask]
        doc_ids_row = doc_ids_row[finite_mask]
        n = int(scores_row.size)
        if n == 0:
            return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)
    take = min(int(top_k), n)
    if take == n or n <= 64:
        order = np.lexsort((doc_ids_row, -scores_row))[:take]
        return scores_row[order], doc_ids_row[order]
    thresh = np.partition(scores_row, n - take)[n - take]
    cand = np.flatnonzero(scores_row >= thresh)
    c_sc = scores_row[cand]
    c_id = doc_ids_row[cand]
    order = np.lexsort((c_id, -c_sc))[:take]
    return c_sc[order], c_id[order]


def _adaptive_rerank_custom_ids_batch(
    q_f16: np.ndarray,
    cand_vidx: np.ndarray,
    cand_est: np.ndarray,
    rerank_fp16: np.ndarray,
    sigma_u8: np.ndarray,
    sigma_scale: float,
    q_err_norm: np.ndarray,
    doc_ids_i64: np.ndarray,
    *,
    top_k: int,
    z: float,
    cpu_backend: CpuBackendMode,
    max_threads: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Adaptive `fs-gwr8` Stage-2 rerank with exact `(-score, +custom_doc_id)` tie-breaking."""
    m_rows = int(q_f16.shape[0])
    r_max = int(cand_vidx.shape[1]) if cand_vidx.ndim == 2 else 0
    out_sc = np.full((m_rows, top_k), -1e30, dtype=np.float32)
    out_id = np.full((m_rows, top_k), -1, dtype=np.int64)
    evals = np.zeros((m_rows,), dtype=np.int32)
    r_stop = np.zeros((m_rows,), dtype=np.int32)
    z_scale = float(z) * float(sigma_scale)

    for li in range(m_rows):
        vm = cand_vidx[li] >= 0
        if not bool(np.any(vm)):
            continue
        v = cand_vidx[li, vm].astype(np.int32, copy=False)
        est = cand_est[li, vm].astype(np.float32, copy=False)
        dids = doc_ids_i64[v]
        m_c = int(v.size)

        # Deterministic stage-1 order: descending est, ascending custom doc_id
        s1_ord = np.lexsort((dids, -est))
        v = v[s1_ord]
        est = est[s1_ord]
        dids = dids[s1_ord]

        if m_c <= top_k:
            sc_all = rerank_dense_fp16_candidates_fast(
                q_f16[li], rerank_fp16, v, k=None, cpu_backend=cpu_backend, max_threads=max_threads
            )
            top_sc, top_ids = _exact_topk_custom_ids(sc_all, dids, top_k)
            take = int(top_ids.size)
            if take > 0:
                out_sc[li, :take] = top_sc
                out_id[li, :take] = top_ids
            evals[li] = m_c
            r_stop[li] = m_c
            continue

        ub = (
            np.full_like(est, np.float32(np.inf))
            if (math.isinf(z) or math.isinf(z_scale))
            else (est + np.float32(z_scale * float(q_err_norm[li])) * sigma_u8[v].astype(np.float32))
        )
        suf_ub = np.maximum.accumulate(ub[::-1])[::-1]

        init_n = min(m_c, max(top_k, 16))
        sc_init = rerank_dense_fp16_candidates_fast(
            q_f16[li], rerank_fp16, v[:init_n], k=None, cpu_backend=cpu_backend, max_threads=max_threads
        )
        ev_sc_parts: list[np.ndarray] = [sc_init]
        ev_id_parts: list[np.ndarray] = [dids[:init_n]]
        ev_est_parts: list[np.ndarray] = [est[:init_n]]
        n_eval = init_n
        stop_pos = init_n

        all_ev_sc = sc_init
        all_ev_est = est[:init_n]
        fin_sc = all_ev_sc[~np.isnan(all_ev_sc)]
        kth_score = (
            float(np.partition(fin_sc, int(fin_sc.size) - top_k)[int(fin_sc.size) - top_k])
            if int(fin_sc.size) >= top_k
            else -1e30
        )
        tie_mask = all_ev_sc == np.float32(kth_score)
        kth_tie_est = float(np.min(all_ev_est[tie_mask])) if bool(np.any(tie_mask)) else -1e30

        pos = init_n
        step = 16
        while pos < m_c:
            # Strict `<` guarantees any doc that can tie or beat kth_score (or match the kth stage-1 est) is scored.
            if float(suf_ub[pos]) < kth_score and float(est[pos]) < kth_tie_est:
                stop_pos = pos
                break
            end = min(m_c, pos + step)
            w_need = (ub[pos:end] >= np.float32(kth_score)) | (est[pos:end] >= np.float32(kth_tie_est))
            if bool(np.any(w_need)):
                w_idx = np.flatnonzero(w_need) + pos
                sc_w = rerank_dense_fp16_candidates_fast(
                    q_f16[li], rerank_fp16, v[w_idx], k=None, cpu_backend=cpu_backend, max_threads=max_threads
                )
                ev_sc_parts.append(sc_w)
                ev_id_parts.append(dids[w_idx])
                ev_est_parts.append(est[w_idx])
                n_eval += int(w_idx.size)
                all_ev_sc = np.concatenate(ev_sc_parts)
                all_ev_est = np.concatenate(ev_est_parts)
                fin_sc = all_ev_sc[~np.isnan(all_ev_sc)]
                if int(fin_sc.size) >= top_k:
                    kth_score = float(np.partition(fin_sc, int(fin_sc.size) - top_k)[int(fin_sc.size) - top_k])
                    tie_mask = all_ev_sc == np.float32(kth_score)
                    kth_tie_est = float(np.min(all_ev_est[tie_mask])) if bool(np.any(tie_mask)) else -1e30
            pos = end
            stop_pos = pos

        all_ev_sc_final = ev_sc_parts[0] if len(ev_sc_parts) == 1 else np.concatenate(ev_sc_parts)
        all_ev_id_final = ev_id_parts[0] if len(ev_id_parts) == 1 else np.concatenate(ev_id_parts)
        top_sc, top_ids = _exact_topk_custom_ids(all_ev_sc_final, all_ev_id_final, top_k)
        take = int(top_ids.size)
        if take > 0:
            out_sc[li, :take] = top_sc
            out_id[li, :take] = top_ids
        evals[li] = n_eval
        r_stop[li] = stop_pos

    stats: dict[str, Any] = {
        "used_adaptive": True,
        "evals": evals,
        "r_stop": r_stop,
        "evals_mean": float(np.mean(evals)) if m_rows > 0 else 0.0,
        "r_stop_mean": float(np.mean(r_stop)) if m_rows > 0 else 0.0,
        "r_max": r_max,
        "pooled_across_clusters": True,
    }
    return out_sc, out_id, stats


def _compute_soar_assignments_chunked(
    normed: np.ndarray,
    centroids_f32: np.ndarray,
    c1: np.ndarray,
    *,
    lam: float = 1.0,
    chunk: int = 16384,
) -> np.ndarray:
    """Compute Google ScaNN SOAR secondary cluster `c2 = argmin_{c != c1} ||x-c||^2 + lam * (<r_hat, x-c>)^2`."""
    n_vecs = int(normed.shape[0])
    nlist = int(centroids_f32.shape[0])
    if n_vecs == 0:
        return np.empty((0,), dtype=np.int32)
    if nlist <= 1:
        return np.zeros((n_vecs,), dtype=np.int32)
    cent_t = np.ascontiguousarray(centroids_f32.T, dtype=np.float32)
    c2 = np.empty((n_vecs,), dtype=np.int32)
    lam_f = np.float32(lam)
    for st in range(0, n_vecs, chunk):
        ed = min(st + chunk, n_vecs)
        x = np.ascontiguousarray(normed[st:ed], dtype=np.float32)
        c1_blk = c1[st:ed]
        rows = np.arange(ed - st)
        xc = x @ cent_t
        if lam_f > np.float32(0.0):
            r = x - centroids_f32[c1_blk]
            r_hat = l2_normalize_f32(r)
            rx = np.einsum("ij,ij->i", r_hat, x, dtype=np.float32)
            rc = r_hat @ cent_t
            proj = rx[:, None] - rc
            obj = (np.float32(2.0) - np.float32(2.0) * xc) + lam_f * (proj * proj)
        else:
            obj = np.float32(2.0) - np.float32(2.0) * xc
        obj[rows, c1_blk] = np.float32(1e30)
        c2[st:ed] = np.argmin(obj, axis=1).astype(np.int32)
    return c2


def _extract_list_codes_u8(
    packed_blocks: np.ndarray,
    b0: int,
    sz: int,
    n_bytes: int,
) -> np.ndarray:
    """Extract raw `[sz, n_bytes]` uint8 PQ4D codes from transposed 32-doc FastScan blocks."""
    if sz <= 0:
        return np.empty((0, n_bytes), dtype=np.uint8)
    n_blk = (sz + 31) // 32
    raw = np.transpose(packed_blocks[b0 : b0 + n_blk], (0, 2, 1)).reshape(n_blk * 32, n_bytes)
    return np.ascontiguousarray(raw[:sz], dtype=np.uint8)


def _local_spherical_2means(
    x: np.ndarray,
    *,
    iters: int = 12,
    seed: int = 1337,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast local spherical 2-means++ on a single list `[M, D]` -> `(c_a, c_b, assign_01)`."""
    n = int(x.shape[0])
    rng = np.random.default_rng(int(seed))
    i0 = int(rng.integers(0, n))
    c0 = x[i0].copy()
    sims0 = x @ c0
    d2 = np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * sims0)
    tot = float(np.sum(d2, dtype=np.float64))
    if tot > 1e-12:
        i1 = int(rng.choice(n, p=(d2.astype(np.float64) / tot)))
    else:
        i1 = (i0 + 1) % n
    c1 = x[i1].copy()

    cents = np.vstack([c0, c1]).astype(np.float32)
    assign = np.zeros((n,), dtype=np.int32)
    for it in range(max(1, int(iters))):
        sims = x @ cents.T
        new_a = (sims[:, 1] > sims[:, 0]).astype(np.int32)
        if np.array_equal(new_a, assign) and it > 0:
            break
        assign = new_a
        m0 = assign == 0
        m1 = ~m0
        if not bool(np.any(m0)) or not bool(np.any(m1)):
            break
        s0 = np.sum(x[m0], axis=0, dtype=np.float64).astype(np.float32)
        s1 = np.sum(x[m1], axis=0, dtype=np.float64).astype(np.float32)
        n0 = float(np.linalg.norm(s0))
        n1 = float(np.linalg.norm(s1))
        if n0 > 1e-12:
            cents[0] = s0 / np.float32(n0)
        if n1 > 1e-12:
            cents[1] = s1 / np.float32(n1)
    return cents[0], cents[1], assign


def _validate_doc_ids_for_insert(
    doc_ids: Sequence[int] | np.ndarray | None,
    count: int,
    start_default: int,
) -> tuple[np.ndarray, bool]:
    if doc_ids is None:
        return np.arange(start_default, start_default + count, dtype=np.int64), True
    arr = np.ascontiguousarray(doc_ids, dtype=np.int64)
    if arr.ndim != 1 or int(arr.shape[0]) != int(count):
        raise ValueError(f"doc_ids must be 1D of length {count}, got shape {arr.shape}")
    if count > 0 and bool(np.any(arr < 0)):
        raise ValueError("doc_ids must be non-negative integers (-1 is reserved for empty slots)")
    is_identity = bool(
        count == 0 or np.array_equal(arr, np.arange(start_default, start_default + count, dtype=np.int64))
    )
    return arr, is_identity


def _open_aligned_shard(
    bin_path: Path,
    expected_magic: bytes,
    sections: dict[str, Any],
    *,
    madvise: bool = True,
    advice_names: Sequence[str] = ("MADV_SEQUENTIAL", "MADV_WILLNEED"),
) -> tuple[Any, mmap.mmap, dict[str, np.ndarray]]:
    """Open and validate a 64-byte-aligned read-only mmap shard returning `(file_obj, mm, views)`."""
    if bin_path.is_symlink():
        raise ValueError(f"IVF mmap shard must not be a symlink: {bin_path}")
    if not bin_path.is_file():
        raise ValueError(f"IVF mmap shard not found: {bin_path}")
    file_obj = bin_path.open("rb")
    mm: mmap.mmap | None = None
    views: dict[str, np.ndarray] = {}
    try:
        file_size = bin_path.stat().st_size
        if file_size < _IVF_ALIGN:
            raise ValueError(f"Truncated IVF mmap shard ({file_size}B): {bin_path}")
        mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        if mm[: len(expected_magic)] != expected_magic:
            raise ValueError(f"Invalid IVF mmap magic in {bin_path}")
        if madvise:
            _safe_madvise(mm, advice_names)
        mm_len = len(mm)

        intervals: list[tuple[int, int, str]] = []
        for sec_name, meta in sections.items():
            if not isinstance(meta, dict):
                raise ValueError(f"Malformed section {sec_name!r} in {bin_path}")
            off = meta.get("offset")
            nb = meta.get("nbytes")
            dt_str = meta.get("dtype")
            shape_raw = meta.get("shape")
            if (
                isinstance(off, bool)
                or not isinstance(off, int)
                or isinstance(nb, bool)
                or not isinstance(nb, int)
                or not isinstance(dt_str, str)
                or not isinstance(shape_raw, list)
            ):
                raise ValueError(f"Malformed section metadata for {sec_name!r}")
            if off < _IVF_ALIGN or off % _IVF_ALIGN != 0:
                raise ValueError(f"Section {sec_name!r} offset {off} is not 64-byte aligned")
            if nb < 0 or off + nb > mm_len:
                raise ValueError(f"Section {sec_name!r} bounds [{off}, {off + nb}) exceed {mm_len}")
            dt = np.dtype(dt_str)
            shape = tuple(int(s) for s in shape_raw)
            count = 1
            for s in shape:
                if s < 0:
                    raise ValueError(f"Negative shape dim in {sec_name!r}: {shape}")
                count *= s
            if count * dt.itemsize != nb:
                raise ValueError(f"Section {sec_name!r} byte count {nb} != shape {shape} * {dt.itemsize}")
            if nb > 0:
                intervals.append((off, off + nb, sec_name))
        intervals.sort()
        for idx in range(1, len(intervals)):
            if intervals[idx][0] < intervals[idx - 1][1]:
                raise ValueError(
                    f"Overlapping IVF sections {intervals[idx - 1][2]!r} and {intervals[idx][2]!r}"
                )

        for sec_name, meta in sections.items():
            dt = np.dtype(meta["dtype"])
            shape = tuple(int(s) for s in meta["shape"])
            count = 1
            for s in shape:
                count *= s
            views[sec_name] = np.frombuffer(
                mm, dtype=dt, count=count, offset=int(meta["offset"])
            ).reshape(shape)
        return file_obj, mm, views
    except BaseException:
        views.clear()
        close_handles(mm, file_obj)
        raise


def _resolve_custom_allow_filter(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
    allow_mask: np.ndarray | None,
    n_items: int,
    doc_ids_i64: np.ndarray,
    identity_doc_ids: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Resolve `(allow_ids, allow_mask)` against either identity `[0..N)` or custom `doc_ids_i64`."""
    if allow_ids is None and allow_mask is None:
        return None, None
    if allow_ids is not None and allow_mask is not None:
        raise ValueError("Specify at most one of allow_ids or allow_mask, not both")

    if allow_mask is not None or identity_doc_ids:
        return _resolve_allow_filter(allow_ids, allow_mask, n_items)

    # Custom non-identity doc IDs: map allow_ids onto internal item indices [0..n_items)
    assert allow_ids is not None
    if isinstance(allow_ids, np.ndarray) and allow_ids.dtype == np.bool_:
        return _resolve_allow_filter(None, allow_ids, n_items)
    if isinstance(allow_ids, (set, frozenset)):
        id_arr = np.asarray(list(allow_ids), dtype=np.int64) if allow_ids else np.empty((0,), dtype=np.int64)
    else:
        id_arr = np.asarray(allow_ids)
        if id_arr.dtype == np.bool_:
            return _resolve_allow_filter(None, id_arr, n_items)
        id_arr = id_arr.astype(np.int64, copy=False) if id_arr.size > 0 else np.empty((0,), dtype=np.int64)
    if id_arr.size == 0 or n_items == 0:
        return pack_allow_bitset(np.empty((0,), dtype=np.int64), n_items), np.empty((0,), dtype=np.int32)
    mask = np.isin(doc_ids_i64, id_arr)
    return _resolve_allow_filter(None, mask, n_items)


# ---------------------------------------------------------------------------
# 1. Sublinear Dense IVF-FastScan (`IVFPQ4DIndex`)
# ---------------------------------------------------------------------------


class IVFPQ4DIndex:
    """Pure-CPU sublinear IVF-FastScan Dense retrieval index over `.vpack v3` `pq4d_c16` blocks.

    Each inverted list is stored as a contiguous slice of 64-byte-aligned 32-doc FastScan blocks
    `[total_blocks, D // 8, 32] uint8` alongside aligned per-slot `(scale, bias)` and `doc_ids`.
    """

    def __init__(
        self,
        *,
        dim: int,
        nlist: int,
        fwht_seed: int,
        centroids_f32: np.ndarray,
        mu_f32: np.ndarray,
        codebook_f32: np.ndarray,
        packed_blocks: np.ndarray,
        list_block_offsets: np.ndarray,
        list_sizes: np.ndarray,
        slot_doc_ids: np.ndarray,
        slot_vec_idx: np.ndarray,
        slot_scale_bias_f16: np.ndarray,
        vec_to_slot: np.ndarray,
        doc_ids_i64: np.ndarray,
        rerank_fp16: np.ndarray | None = None,
        vector_space: str | None = None,
        identity_doc_ids: bool = True,
        default_nlist: int | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        mu_c_norms_f32: np.ndarray | None = None,
        block_to_list: np.ndarray | None = None,
        residual_mu_c: bool = False,
        radial_comp: bool = False,
        soar_lambda: float = 0.0,
        soar_spill_frac: float = 0.0,
        soar_enabled: bool = False,
        list_slack_blocks: int = 0,
        sigma_u8: np.ndarray | None = None,
        sigma_scale: float = 0.0,
        _rerank_backing: np.ndarray | None = None,
        _doc_ids_backing: np.ndarray | None = None,
        _vec_to_slot_backing: np.ndarray | None = None,
    ) -> None:
        self.dim: int = validate_v3_dim(dim)
        self.nlist: int = int(nlist)
        self.default_nlist: int = int(default_nlist) if default_nlist is not None else max(1, int(nlist))
        self.fwht_seed: int = int(fwht_seed)
        self.vector_space: str | None = validate_vector_space(vector_space, dim=self.dim)
        self.centroids_f32: np.ndarray = centroids_f32
        self.mu_f32: np.ndarray = mu_f32
        self.mu_c_norms_f32: np.ndarray | None = mu_c_norms_f32
        self.block_to_list: np.ndarray | None = block_to_list
        self.residual_mu_c: bool = bool(residual_mu_c or (mu_c_norms_f32 is not None))
        if bool(radial_comp) and not self.residual_mu_c:
            raise ValueError("radial_comp=True requires residual_mu_c=True")
        self.radial_comp: bool = bool(radial_comp and self.residual_mu_c)
        self.soar_lambda: float = float(soar_lambda)
        self.soar_spill_frac: float = float(soar_spill_frac)
        self._soar_enabled: bool = bool(soar_enabled)
        self._list_slack_blocks: int = max(0, int(list_slack_blocks))
        self.sigma_u8: np.ndarray | None = sigma_u8
        self.sigma_scale: float = float(sigma_scale)
        self._last_adaptive_stats: dict[str, Any] | None = None
        self.codebook_f32: np.ndarray = codebook_f32
        self.packed_blocks: np.ndarray = packed_blocks
        self.list_block_offsets: np.ndarray = list_block_offsets
        self.list_sizes: np.ndarray = list_sizes
        self.slot_doc_ids: np.ndarray = slot_doc_ids
        self.slot_vec_idx: np.ndarray = slot_vec_idx
        self.slot_scale_bias_f16: np.ndarray = slot_scale_bias_f16
        self.vec_to_slot: np.ndarray = vec_to_slot
        self.doc_ids_i64: np.ndarray = doc_ids_i64
        self.rerank_fp16: np.ndarray | None = rerank_fp16
        self._rerank_backing: np.ndarray | None = _rerank_backing
        self._doc_ids_backing: np.ndarray | None = _doc_ids_backing
        self._vec_to_slot_backing: np.ndarray | None = _vec_to_slot_backing
        self._identity_doc_ids: bool = bool(identity_doc_ids)
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.max_threads: int = int(max_threads)
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32: np.ndarray = r1
        self._r2_f32: np.ndarray = r2
        self._mmap_handle: mmap.mmap | None = None
        self._mmap_file: Any | None = None
        self._rerank_mmap_handle: mmap.mmap | None = None
        self._rerank_mmap_file: Any | None = None

    @property
    def soar_enabled(self) -> bool:
        return bool(self._soar_enabled)

    @property
    def num_vectors(self) -> int:
        return 0 if self.doc_ids_i64 is None else int(self.doc_ids_i64.shape[0])

    @property
    def num_docs(self) -> int:
        return self.num_vectors

    @property
    def total_blocks(self) -> int:
        return 0 if self.packed_blocks is None else int(self.packed_blocks.shape[0])

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (
            self.centroids_f32,
            self.mu_f32,
            self.mu_c_norms_f32,
            self.codebook_f32,
            self.packed_blocks,
            self.list_block_offsets,
            self.list_sizes,
            self.block_to_list,
            self.slot_doc_ids,
            self.slot_vec_idx,
            self.slot_scale_bias_f16,
            self.vec_to_slot,
            self.doc_ids_i64,
            self.sigma_u8,
        ):
            if buf is not None:
                total += int(buf.nbytes)
        return total

    @property
    def total_nbytes(self) -> int:
        rr = int(self.rerank_fp16.nbytes) if self.rerank_fp16 is not None else 0
        return self.nbytes + rr

    def close(self) -> None:
        """Release zero-copy `mmap` views and close underlying file descriptors."""
        if (
            self._mmap_handle is None
            and self._mmap_file is None
            and self._rerank_mmap_handle is None
            and self._rerank_mmap_file is None
        ):
            return
        self.centroids_f32 = None  # type: ignore[assignment]
        self.mu_f32 = None  # type: ignore[assignment]
        self.mu_c_norms_f32 = None
        self.block_to_list = None
        self.codebook_f32 = None  # type: ignore[assignment]
        self.packed_blocks = None  # type: ignore[assignment]
        self.list_block_offsets = None  # type: ignore[assignment]
        self.list_sizes = None  # type: ignore[assignment]
        self.slot_doc_ids = None  # type: ignore[assignment]
        self.slot_vec_idx = None  # type: ignore[assignment]
        self.slot_scale_bias_f16 = None  # type: ignore[assignment]
        self.vec_to_slot = None  # type: ignore[assignment]
        self.doc_ids_i64 = None  # type: ignore[assignment]
        self.sigma_u8 = None
        self.rerank_fp16 = None
        self._rerank_backing = None
        self._doc_ids_backing = None
        self._vec_to_slot_backing = None

        close_handles(self._rerank_mmap_handle, self._rerank_mmap_file, self._mmap_handle, self._mmap_file)
        self._rerank_mmap_handle = self._rerank_mmap_file = self._mmap_handle = self._mmap_file = None

    def __enter__(self) -> IVFPQ4DIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def build(
        cls,
        vecs: np.ndarray,
        *,
        nlist: int = 128,
        doc_ids: Sequence[int] | np.ndarray | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        kmeans_iters: int = 15,
        pq_iters: int = 12,
        max_train_samples: int = 32768,
        include_rerank_fp16: bool = True,
        vector_space: str | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        soar_lambda: float = 0.0,
        soar_spill_frac: float = 0.0,
        residual_mu_c: bool = False,
        radial_comp: bool | None = None,
        include_sigma_u8: bool = False,
        list_slack_blocks: int = 0,
        rerank_capacity: int | None = None,
        use_metal: bool | Literal["auto"] | None = False,
        chunk_rows: int = 8192,
    ) -> IVFPQ4DIndex:
        """Build an `IVFPQ4DIndex` on pure CPU (ZERO MLX) or via streaming Metal when `use_metal` is enabled."""
        if use_metal is not False:
            from fast_search.backends.ivf_metal import build_ivfpq4d_metal  # noqa: PLC0415

            return build_ivfpq4d_metal(
                vecs,
                nlist=nlist,
                doc_ids=doc_ids,
                fwht_seed=fwht_seed,
                kmeans_iters=kmeans_iters,
                pq_iters=pq_iters,
                max_train_samples=max_train_samples,
                chunk_rows=chunk_rows,
                include_rerank_fp16=include_rerank_fp16,
                vector_space=vector_space,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                use_metal=use_metal,
                soar_lambda=soar_lambda,
                soar_spill_frac=soar_spill_frac,
                residual_mu_c=residual_mu_c,
                list_slack_blocks=list_slack_blocks,
                rerank_capacity=rerank_capacity,
            )
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vecs must be 2D [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
        if isinstance(nlist, (bool, np.bool_)) or not isinstance(nlist, (int, np.integer)) or int(nlist) <= 0:
            raise ValueError(f"nlist must be a positive integer, got {nlist!r}")
        if not math.isfinite(float(soar_lambda)) or float(soar_lambda) < 0.0:
            raise ValueError(f"soar_lambda must be finite and >= 0, got {soar_lambda!r}")
        if not math.isfinite(float(soar_spill_frac)) or not (0.0 <= float(soar_spill_frac) <= 1.0):
            raise ValueError(f"soar_spill_frac must be in [0.0, 1.0], got {soar_spill_frac!r}")
        if isinstance(list_slack_blocks, (bool, np.bool_)) or int(list_slack_blocks) < 0:
            raise ValueError(f"list_slack_blocks must be >= 0, got {list_slack_blocks!r}")
        if rerank_capacity is not None and (isinstance(rerank_capacity, (bool, np.bool_)) or int(rerank_capacity) < 0):
            raise ValueError(f"rerank_capacity must be >= 0 or None, got {rerank_capacity!r}")

        eff_vs = validate_vector_space(vector_space, dim=dim)
        doc_ids_i64, is_identity = _validate_doc_ids_for_insert(doc_ids, n_vecs, 0)
        n_bytes = dim // 8
        eff_slack = int(list_slack_blocks)
        use_mu_c = bool(residual_mu_c)
        if radial_comp is None:
            use_radial_comp = use_mu_c
        else:
            use_radial_comp = bool(radial_comp)
            if use_radial_comp and not use_mu_c:
                raise ValueError("radial_comp=True requires residual_mu_c=True")
        eff_soar_lam = float(soar_lambda)
        eff_spill = float(soar_spill_frac)

        if n_vecs == 0:
            return cls(
                dim=dim,
                nlist=0,
                default_nlist=int(nlist),
                fwht_seed=fwht_seed,
                centroids_f32=np.empty((0, dim), dtype=np.float32),
                mu_f32=np.zeros((dim,), dtype=np.float32),
                mu_c_norms_f32=np.empty((0,), dtype=np.float32) if use_mu_c else None,
                block_to_list=np.empty((0,), dtype=np.int32) if use_mu_c else None,
                residual_mu_c=use_mu_c,
                radial_comp=use_radial_comp,
                soar_lambda=eff_soar_lam,
                soar_spill_frac=eff_spill,
                soar_enabled=False,
                list_slack_blocks=eff_slack,
                sigma_u8=np.empty((0,), dtype=np.uint8) if include_sigma_u8 else None,
                sigma_scale=0.0,
                codebook_f32=np.zeros((16, 4), dtype=np.float32),
                packed_blocks=np.empty((0, n_bytes, 32), dtype=np.uint8),
                list_block_offsets=np.zeros((1,), dtype=np.int32),
                list_sizes=np.empty((0,), dtype=np.int32),
                slot_doc_ids=np.empty((0,), dtype=np.int64),
                slot_vec_idx=np.empty((0,), dtype=np.int32),
                slot_scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                vec_to_slot=np.empty((0,), dtype=np.int32),
                doc_ids_i64=doc_ids_i64,
                rerank_fp16=np.empty((0, dim), dtype=np.float16) if include_rerank_fp16 else None,
                vector_space=eff_vs,
                identity_doc_ids=is_identity,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )

        raw_norms = np.linalg.norm(arr, axis=-1)
        zero_mask = raw_norms <= np.float32(1e-12)
        normed = l2_normalize_f32(arr)

        if rerank_capacity is not None and int(rerank_capacity) > n_vecs:
            backing_cap = int(rerank_capacity)
        elif eff_slack > 0:
            backing_cap = n_vecs + min(max(n_vecs // 4, 256), max(256, int(nlist) * eff_slack * 32))
        else:
            backing_cap = n_vecs

        rr_backing: np.ndarray | None = None
        if include_rerank_fp16:
            if backing_cap > n_vecs:
                rr_backing = np.empty((backing_cap, dim), dtype=np.float16)
                rr_backing[:n_vecs] = normed.astype(np.float16)
                rerank_f16: np.ndarray | None = rr_backing[:n_vecs]
            else:
                rerank_f16 = np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
        else:
            rerank_f16 = None

        doc_backing: np.ndarray | None = None
        v2s_backing: np.ndarray | None = None
        if backing_cap > n_vecs:
            doc_backing = np.empty((backing_cap,), dtype=np.int64)
            doc_backing[:n_vecs] = doc_ids_i64
            doc_ids_i64 = doc_backing[:n_vecs]
            v2s_backing = np.empty((backing_cap,), dtype=np.int32)
            vec_to_slot = v2s_backing[:n_vecs]
        else:
            vec_to_slot = np.empty((n_vecs,), dtype=np.int32)

        # 1. Train coarse spherical k-means++ centroids on pure CPU
        centroids = _train_spherical_kmeans_pp(
            normed,
            nlist=int(nlist),
            iters=kmeans_iters,
            max_train_samples=max_train_samples,
            seed=int(fwht_seed) + 7,
        )
        eff_nlist = int(centroids.shape[0])
        r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        mu_f32 = np.ascontiguousarray(
            np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
        )

        soar_enabled = bool(eff_spill > 0.0 and eff_nlist > 1)
        if not use_mu_c and not soar_enabled:
            # Legacy global-mean single-assignment path (100% bit-identical to pre-SOAR builds!)
            list_assign = _assign_to_centroids_chunked(normed, centroids)
            d_c_rot = np.empty((n_vecs, dim), dtype=np.float32)
            chunk = 16384
            for st in range(0, n_vecs, chunk):
                ed = min(st + chunk, n_vecs)
                d_c_rot[st:ed] = fwht128x2(normed[st:ed] - mu_f32[None, :], r1, r2)

            cb_f32, codes_u32, sb_f16 = fit_and_encode_pq4d_c16(
                d_c_rot,
                iters=pq_iters,
                seed=int(fwht_seed) + 1,
                use_metal=False,
                return_scale_bias=True,
            )
            if bool(np.any(zero_mask)):
                sb_f16[zero_mask, 0] = np.float16(0.0)
                sb_f16[zero_mask, 1] = np.float16(1.0)

            order = np.argsort(list_assign, kind="stable").astype(np.int32)
            list_sizes = np.bincount(list_assign, minlength=eff_nlist).astype(np.int32)
            blocks_per_list = (((list_sizes + 31) // 32) + eff_slack).astype(np.int32)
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

            cursor = 0
            for cid in range(eff_nlist):
                sz = int(list_sizes[cid])
                if sz == 0:
                    continue
                vidx_c = order[cursor : cursor + sz]
                cursor += sz
                b0 = int(list_block_offsets[cid])
                used_b = (sz + 31) // 32
                packed_blocks[b0 : b0 + used_b] = pack_pq4d_c16_fastscan_blocks(
                    codes_u32[vidx_c], cpu_backend=cpu_backend, max_threads=max_threads
                )
                s0 = b0 * 32
                s1 = s0 + sz
                slot_doc_ids[s0:s1] = doc_ids_i64[vidx_c]
                slot_vec_idx[s0:s1] = vidx_c
                slot_sb[s0:s1] = sb_f16[vidx_c]
                vec_to_slot[vidx_c] = np.arange(s0, s1, dtype=np.int32)

            built_legacy = cls(
                dim=dim,
                nlist=eff_nlist,
                default_nlist=int(nlist),
                fwht_seed=fwht_seed,
                centroids_f32=centroids,
                mu_f32=mu_f32,
                codebook_f32=cb_f32,
                packed_blocks=packed_blocks,
                list_block_offsets=list_block_offsets,
                list_sizes=list_sizes,
                slot_doc_ids=slot_doc_ids,
                slot_vec_idx=slot_vec_idx,
                slot_scale_bias_f16=slot_sb,
                vec_to_slot=vec_to_slot,
                doc_ids_i64=doc_ids_i64,
                rerank_fp16=rerank_f16,
                vector_space=eff_vs,
                identity_doc_ids=is_identity,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                list_slack_blocks=eff_slack,
                _rerank_backing=rr_backing,
                _doc_ids_backing=doc_backing,
                _vec_to_slot_backing=v2s_backing,
            )
            if include_sigma_u8:
                built_legacy.enable_adaptive_rerank(vecs_normed=normed)
            return built_legacy

        # Opt-in SOAR spilling and/or collinear zero-SGEMM cluster-mean residual (fs-uifq)
        c1, margin, mu_c = _assign_and_margin_chunked(normed, centroids, compute_mu_c=use_mu_c)
        mu_c_norms: np.ndarray | None = None
        if use_mu_c:
            assert mu_c is not None
            mu_c_norms = np.linalg.norm(mu_c, axis=1).astype(np.float32)
            valid_c = mu_c_norms > np.float32(1e-12)
            centroids = centroids.copy()
            # 1 free exact spherical M-step -> mu_c[c] == mu_c_norms[c] * centroids[c] identically!
            centroids[valid_c] = mu_c[valid_c] / mu_c_norms[valid_c, None]
            centroids = np.ascontiguousarray(centroids, dtype=np.float32)

        if soar_enabled:
            c2 = _compute_soar_assignments_chunked(normed, centroids, c1, lam=eff_soar_lam)
            if eff_spill >= 0.999999:
                spilled_vidx = np.arange(n_vecs, dtype=np.int32)
            else:
                k_spill = max(1, int(round(n_vecs * eff_spill)))
                spilled_vidx = np.sort(np.argpartition(margin, k_spill - 1)[:k_spill]).astype(np.int32)
            entry_vidx = np.concatenate([np.arange(n_vecs, dtype=np.int32), spilled_vidx])
            entry_list = np.concatenate([c1, c2[spilled_vidx]])
            entry_is_primary = np.zeros((entry_vidx.size,), dtype=np.bool_)
            entry_is_primary[:n_vecs] = True
        else:
            entry_vidx = np.arange(n_vecs, dtype=np.int32)
            entry_list = c1
            entry_is_primary = np.ones((n_vecs,), dtype=np.bool_)

        n_entries = int(entry_vidx.size)
        rng_cb = np.random.default_rng(int(fwht_seed) + 1)
        samp_n = min(n_entries, 32768)
        s_idx = (
            rng_cb.choice(n_entries, size=samp_n, replace=False)
            if samp_n < n_entries
            else np.arange(n_entries, dtype=np.int64)
        )
        s_x = normed[entry_vidx[s_idx]]
        if use_mu_c:
            assert mu_c is not None
            s_res = s_x - mu_c[entry_list[s_idx]]
        else:
            s_res = s_x - mu_f32[None, :]
        s_rot = fwht128x2(s_res, r1, r2)
        cb_f32, _, _ = fit_and_encode_pq4d_c16(
            s_rot,
            iters=pq_iters,
            seed=int(fwht_seed) + 1,
            use_metal=False,
            return_scale_bias=True,
        )
        del s_x, s_res, s_rot

        order = np.argsort(entry_list, kind="stable").astype(np.int32)
        list_sizes = np.bincount(entry_list, minlength=eff_nlist).astype(np.int32)
        blocks_per_list = (((list_sizes + 31) // 32) + eff_slack).astype(np.int32)
        list_block_offsets = np.zeros((eff_nlist + 1,), dtype=np.int32)
        np.cumsum(blocks_per_list, out=list_block_offsets[1:])
        total_blocks = int(list_block_offsets[-1])
        total_slots = total_blocks * 32

        block_to_list: np.ndarray | None = None
        if use_mu_c:
            block_to_list = np.empty((total_blocks,), dtype=np.int32)
            for cid in range(eff_nlist):
                b0, b1 = int(list_block_offsets[cid]), int(list_block_offsets[cid + 1])
                if b1 > b0:
                    block_to_list[b0:b1] = cid

        packed_blocks = np.zeros((total_blocks, n_bytes, 32), dtype=np.uint8)
        slot_doc_ids = np.full((total_slots,), -1, dtype=np.int64)
        slot_vec_idx = np.full((total_slots,), -1, dtype=np.int32)
        slot_sb = np.empty((total_slots, 2), dtype=np.float16)
        slot_sb[:, 0] = np.float16(0.0)
        slot_sb[:, 1] = _PAD_BIAS_F16

        c_unit_rot = fwht128x2(centroids, r1, r2) if (use_mu_c and use_radial_comp) else None
        cursor = 0
        for cid in range(eff_nlist):
            sz = int(list_sizes[cid])
            if sz == 0:
                continue
            e_idx = order[cursor : cursor + sz]
            cursor += sz
            vidx_c = entry_vidx[e_idx]
            is_prim_c = entry_is_primary[e_idx]
            x_c = normed[vidx_c]
            zm_c = zero_mask[vidx_c]

            if use_mu_c:
                assert mu_c is not None and mu_c_norms is not None
                res_rot_c = fwht128x2(x_c - mu_c[cid][None, :], r1, r2)
                codes_u32_c, sb_c = encode_pq4d_c16_with_codebook(
                    res_rot_c,
                    cb_f32,
                    mu_f32=None,
                    normalize=False,
                    apply_fwht=False,
                    return_scale_bias=True,
                    use_metal=False,
                )
                if use_radial_comp:
                    assert c_unit_rot is not None
                    # Zero-byte radial error compensation (fs-uwa1): store delta_rad in free FP16 sb[:,1]
                    sb_c[:, 1] = _compute_list_delta_rad_f16(
                        x_c,
                        codes_u32_c,
                        sb_c[:, 0],
                        centroids[cid],
                        c_unit_rot[cid],
                        float(mu_c_norms[cid]),
                        cb_f32,
                    )
                else:
                    # Legacy collinear Formula 1: <q, mu_c> + s_unb * <q_rot, d_hat_r> (bias=0.0; bd>0 zero-norm)
                    sb_c[:, 1] = np.float16(0.0)
            else:
                res_rot_c = fwht128x2(x_c - mu_f32[None, :], r1, r2)
                codes_u32_c, sb_c = encode_pq4d_c16_with_codebook(
                    res_rot_c,
                    cb_f32,
                    mu_f32=None,
                    normalize=False,
                    apply_fwht=False,
                    return_scale_bias=True,
                    use_metal=False,
                )

            if bool(np.any(zm_c)):
                sb_c[zm_c, 0] = np.float16(0.0)
                sb_c[zm_c, 1] = _ZERO_NORM_SENTINEL_RADIAL_F16 if use_radial_comp else np.float16(1.0)

            b0 = int(list_block_offsets[cid])
            used_b = (sz + 31) // 32
            packed_blocks[b0 : b0 + used_b] = pack_pq4d_c16_fastscan_blocks(
                codes_u32_c, cpu_backend=cpu_backend, max_threads=max_threads
            )
            s0 = b0 * 32
            s1 = s0 + sz
            slot_doc_ids[s0:s1] = doc_ids_i64[vidx_c]
            slot_vec_idx[s0:s1] = vidx_c
            slot_sb[s0:s1] = sb_c
            prim_slots = np.arange(s0, s1, dtype=np.int32)[is_prim_c]
            vec_to_slot[vidx_c[is_prim_c]] = prim_slots

        built = cls(
            dim=dim,
            nlist=eff_nlist,
            default_nlist=int(nlist),
            fwht_seed=fwht_seed,
            centroids_f32=centroids,
            mu_f32=mu_f32,
            mu_c_norms_f32=mu_c_norms,
            block_to_list=block_to_list,
            residual_mu_c=use_mu_c,
            radial_comp=use_radial_comp,
            soar_lambda=eff_soar_lam,
            soar_spill_frac=eff_spill,
            soar_enabled=soar_enabled,
            list_slack_blocks=eff_slack,
            codebook_f32=cb_f32,
            packed_blocks=packed_blocks,
            list_block_offsets=list_block_offsets,
            list_sizes=list_sizes,
            slot_doc_ids=slot_doc_ids,
            slot_vec_idx=slot_vec_idx,
            slot_scale_bias_f16=slot_sb,
            vec_to_slot=vec_to_slot,
            doc_ids_i64=doc_ids_i64,
            rerank_fp16=rerank_f16,
            vector_space=eff_vs,
            identity_doc_ids=is_identity,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
            _rerank_backing=rr_backing,
            _doc_ids_backing=doc_backing,
            _vec_to_slot_backing=v2s_backing,
        )
        if include_sigma_u8:
            built.enable_adaptive_rerank(vecs_normed=normed)
        return built

    from_vectors = build

    def enable_adaptive_rerank(
        self,
        *,
        vecs_normed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Compute conservative `1 B/vec` `sigma_u8` residual scales for cross-shard `fs-gwr8` Stage-2 pooling."""
        from fast_search.codecs.pq4d import quantize_sigma_u8  # noqa: PLC0415

        n_vecs = self.num_vectors
        if n_vecs == 0 or self.nlist == 0:
            self.sigma_u8 = np.empty((0,), dtype=np.uint8)
            self.sigma_scale = 0.0
            return self.sigma_u8, self.sigma_scale

        if vecs_normed is not None:
            vecs = np.ascontiguousarray(vecs_normed, dtype=np.float32)
        elif self.rerank_fp16 is not None:
            vecs = self.rerank_fp16.astype(np.float32)
        else:
            raise ValueError("enable_adaptive_rerank requires rerank_fp16 (include_rerank_fp16=True) or vecs_normed")

        dim = self.dim
        n_bytes = dim // 8
        inv_sqrt_dm1 = np.float32(1.0 / math.sqrt(max(1, dim - 1)))
        sigma_f32 = np.zeros((n_vecs,), dtype=np.float32)
        c_unit_rot = (
            fwht128x2(self.centroids_f32, self._r1_f32, self._r2_f32)
            if (self.residual_mu_c and self.radial_comp)
            else None
        )

        for cid in range(self.nlist):
            sz = int(self.list_sizes[cid])
            if sz <= 0:
                continue
            b0 = int(self.list_block_offsets[cid])
            s0 = b0 * 32
            s1 = s0 + sz
            vidx_c = self.slot_vec_idx[s0:s1]
            codes_u8 = _extract_list_codes_u8(self.packed_blocks, b0, sz, n_bytes)
            nibs = np.empty((sz, 2 * n_bytes), dtype=np.uint8)
            nibs[:, 0::2] = codes_u8 & np.uint8(0x0F)
            nibs[:, 1::2] = codes_u8 >> np.uint8(4)
            d_rot = self.codebook_f32[nibs].reshape(sz, dim)
            sb_c = self.slot_scale_bias_f16[s0:s1].astype(np.float32)

            if self.residual_mu_c:
                assert self.mu_c_norms_f32 is not None
                mu_c_vec = self.centroids_f32[cid] * self.mu_c_norms_f32[cid]
                res_rot = fwht128x2(vecs[vidx_c] - mu_c_vec[None, :], self._r1_f32, self._r2_f32)
                err = res_rot - sb_c[:, 0:1] * d_rot
                if self.radial_comp:
                    assert c_unit_rot is not None
                    zm = sb_c[:, 1] >= np.float32(4.0)
                    dr = np.where(zm, np.float32(0.0), sb_c[:, 1])
                    err = err - dr[:, None] * c_unit_rot[cid][None, :]
                else:
                    zm = sb_c[:, 1] > np.float32(0.0)
            else:
                res_rot = fwht128x2(vecs[vidx_c] - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
                err = res_rot - sb_c[:, 0:1] * d_rot
                zm = sb_c[:, 1] > np.float32(0.0)

            sig_c = np.linalg.norm(err, axis=1).astype(np.float32) * inv_sqrt_dm1
            if bool(np.any(zm)):
                sig_c = np.where(zm, np.float32(0.0), sig_c)
            np.maximum.at(sigma_f32, vidx_c, sig_c)

        sig_u8, sig_scale = quantize_sigma_u8(sigma_f32)
        # Publish sigma_scale BEFORE sigma_u8 so concurrent readers never observe sigma_u8 with stale scale=0.0.
        self.sigma_scale = float(sig_scale)
        self.sigma_u8 = sig_u8
        return self.sigma_u8, self.sigma_scale

    def _ensure_append_backings(self, old_n: int, tot_n: int) -> None:
        """Ensure writable capacity-doubled backing buffers for `doc_ids_i64`, `vec_to_slot`, and `rerank_fp16`."""
        if (
            self._doc_ids_backing is None
            or not self._doc_ids_backing.flags.writeable
            or int(self._doc_ids_backing.shape[0]) < tot_n
            or (old_n > 0 and not np.shares_memory(self.doc_ids_i64, self._doc_ids_backing))
        ):
            new_cap = max(tot_n, old_n * 2, 256)
            doc_b = np.empty((new_cap,), dtype=np.int64)
            if old_n > 0:
                doc_b[:old_n] = self.doc_ids_i64
            self._doc_ids_backing = doc_b

        if (
            self._vec_to_slot_backing is None
            or not self._vec_to_slot_backing.flags.writeable
            or int(self._vec_to_slot_backing.shape[0]) < tot_n
            or (old_n > 0 and not np.shares_memory(self.vec_to_slot, self._vec_to_slot_backing))
        ):
            new_cap = max(tot_n, old_n * 2, 256)
            v2s_b = np.empty((new_cap,), dtype=np.int32)
            if old_n > 0:
                v2s_b[:old_n] = self.vec_to_slot
            self._vec_to_slot_backing = v2s_b

        if self.rerank_fp16 is not None:
            if (
                self._rerank_backing is None
                or not self._rerank_backing.flags.writeable
                or int(self._rerank_backing.shape[0]) < tot_n
                or (old_n > 0 and not np.shares_memory(self.rerank_fp16, self._rerank_backing))
            ):
                new_cap = max(tot_n, old_n * 2, 256)
                rr_b = np.empty((new_cap, self.dim), dtype=np.float16)
                if old_n > 0:
                    rr_b[:old_n] = self.rerank_fp16
                self._rerank_backing = rr_b

    def append(
        self,
        vecs: np.ndarray,
        doc_ids: Sequence[int] | np.ndarray | None = None,
        *,
        cpu_backend: CpuBackendMode | None = None,
        max_threads: int | None = None,
    ) -> int:
        """Incrementally append new vectors using frozen centroids & codebook (amortized O(1) capacity growth)."""
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or int(arr.shape[1]) != self.dim:
            raise ValueError(f"Expected vecs shape [M, {self.dim}], got {arr.shape}")
        n_new = int(arr.shape[0])
        if n_new == 0:
            if doc_ids is not None:
                _validate_doc_ids_for_insert(doc_ids, 0, self.num_vectors)
            return 0

        eff_be = self.cpu_backend if cpu_backend is None else cpu_backend
        eff_thr = self.max_threads if max_threads is None else int(max_threads)
        old_n = self.num_vectors

        # Bootstrap empty index cleanly on first non-empty append
        if old_n == 0 and self.nlist == 0:
            built = IVFPQ4DIndex.build(
                arr,
                nlist=self.default_nlist,
                doc_ids=doc_ids,
                fwht_seed=self.fwht_seed,
                include_rerank_fp16=(self.rerank_fp16 is not None),
                vector_space=self.vector_space,
                cpu_backend=eff_be,
                max_threads=eff_thr,
                soar_lambda=self.soar_lambda,
                soar_spill_frac=self.soar_spill_frac,
                residual_mu_c=self.residual_mu_c,
                radial_comp=self.radial_comp,
                include_sigma_u8=(self.sigma_u8 is not None),
                list_slack_blocks=self._list_slack_blocks,
            )
            self.nlist = built.nlist
            self.centroids_f32 = built.centroids_f32
            self.mu_f32 = built.mu_f32
            self.mu_c_norms_f32 = built.mu_c_norms_f32
            self.block_to_list = built.block_to_list
            self.residual_mu_c = built.residual_mu_c
            self.radial_comp = built.radial_comp
            self._soar_enabled = built._soar_enabled
            self.codebook_f32 = built.codebook_f32
            self.packed_blocks = built.packed_blocks
            self.list_block_offsets = built.list_block_offsets
            self.list_sizes = built.list_sizes
            self.slot_doc_ids = built.slot_doc_ids
            self.slot_vec_idx = built.slot_vec_idx
            self.slot_scale_bias_f16 = built.slot_scale_bias_f16
            self.vec_to_slot = built.vec_to_slot
            self.doc_ids_i64 = built.doc_ids_i64
            self.rerank_fp16 = built.rerank_fp16
            self.sigma_u8 = built.sigma_u8
            self.sigma_scale = built.sigma_scale
            self._rerank_backing = built._rerank_backing
            self._doc_ids_backing = built._doc_ids_backing
            self._vec_to_slot_backing = built._vec_to_slot_backing
            self._identity_doc_ids = built._identity_doc_ids
            return n_new

        tot_n = old_n + n_new
        new_doc_ids, new_is_id = _validate_doc_ids_for_insert(doc_ids, n_new, old_n)
        raw_norms = np.linalg.norm(arr, axis=-1)
        zero_mask = raw_norms <= np.float32(1e-12)
        normed = l2_normalize_f32(arr)
        new_vidx_all = np.arange(old_n, tot_n, dtype=np.int32)

        if self._soar_enabled and self.nlist > 1:
            c1, margin, _ = _assign_and_margin_chunked(normed, self.centroids_f32, compute_mu_c=False)
            c2 = _compute_soar_assignments_chunked(normed, self.centroids_f32, c1, lam=self.soar_lambda)
            if self.soar_spill_frac >= 0.999999:
                spilled_loc = np.arange(n_new, dtype=np.int32)
            else:
                k_spill = max(1, int(round(n_new * float(self.soar_spill_frac))))
                spilled_loc = np.sort(np.argpartition(margin, k_spill - 1)[:k_spill]).astype(np.int32)
            ent_loc = np.concatenate([np.arange(n_new, dtype=np.int32), spilled_loc])
            ent_lists = np.concatenate([c1, c2[spilled_loc]])
            ent_is_prim = np.zeros((ent_loc.size,), dtype=np.bool_)
            ent_is_prim[:n_new] = True
        else:
            ent_loc = np.arange(n_new, dtype=np.int32)
            ent_lists = _assign_to_centroids_chunked(normed, self.centroids_f32)
            ent_is_prim = np.ones((n_new,), dtype=np.bool_)

        n_ent = int(ent_loc.size)
        n_bytes = self.dim // 8
        if self.residual_mu_c:
            assert self.mu_c_norms_f32 is not None
            mu_c_full = self.centroids_f32 * self.mu_c_norms_f32[:, None]
            res_ent = normed[ent_loc] - mu_c_full[ent_lists]
            res_rot = fwht128x2(res_ent, self._r1_f32, self._r2_f32)
            ent_codes_u32, ent_sb = encode_pq4d_c16_with_codebook(
                res_rot,
                self.codebook_f32,
                mu_f32=None,
                normalize=False,
                apply_fwht=False,
                return_scale_bias=True,
                use_metal=False,
            )
            if self.radial_comp:
                uniq_c = np.unique(ent_lists)
                c_rot_map = fwht128x2(self.centroids_f32[uniq_c], self._r1_f32, self._r2_f32)
                ent_sb[:, 1] = np.float16(0.0)
                for ui, cid in enumerate(uniq_c.tolist()):
                    m_c = ent_lists == cid
                    ent_sb[m_c, 1] = _compute_list_delta_rad_f16(
                        normed[ent_loc[m_c]],
                        ent_codes_u32[m_c],
                        ent_sb[m_c, 0],
                        self.centroids_f32[cid],
                        c_rot_map[ui],
                        float(self.mu_c_norms_f32[cid]),
                        self.codebook_f32,
                    )
            else:
                ent_sb[:, 1] = np.float16(0.0)
            zm_ent = zero_mask[ent_loc]
            if bool(np.any(zm_ent)):
                ent_sb[zm_ent, 0] = np.float16(0.0)
                ent_sb[zm_ent, 1] = (
                    _ZERO_NORM_SENTINEL_RADIAL_F16 if self.radial_comp else np.float16(1.0)
                )
        else:
            base_codes_u32, base_sb = encode_pq4d_c16_with_codebook(
                normed,
                self.codebook_f32,
                mu_f32=self.mu_f32,
                r1_f32=self._r1_f32,
                r2_f32=self._r2_f32,
                normalize=False,
                apply_fwht=True,
                return_scale_bias=True,
                use_metal=False,
            )
            if bool(np.any(zero_mask)):
                base_sb[zero_mask, 0] = np.float16(0.0)
                base_sb[zero_mask, 1] = np.float16(1.0)
            if n_ent == n_new:
                ent_codes_u32, ent_sb = base_codes_u32, base_sb
            else:
                ent_codes_u32 = np.ascontiguousarray(base_codes_u32[ent_loc], dtype=np.uint32)
                ent_sb = np.ascontiguousarray(base_sb[ent_loc], dtype=np.float16)

        ent_codes_u8 = np.ascontiguousarray(ent_codes_u32, dtype=np.uint32).view(np.uint8).reshape(
            n_ent, n_bytes
        )
        ent_doc_ids = new_doc_ids[ent_loc]
        ent_vidx = new_vidx_all[ent_loc]

        order = np.argsort(ent_lists, kind="stable").astype(np.int32)
        add_counts = np.bincount(ent_lists, minlength=self.nlist).astype(np.int32)
        old_sizes = self.list_sizes.astype(np.int32, copy=False)
        new_sizes = old_sizes + add_counts
        old_b_offs = self.list_block_offsets
        req_blocks_per_list = ((new_sizes + 31) // 32).astype(np.int32)
        old_blocks_per_list = np.diff(old_b_offs).astype(np.int32)

        is_writable = bool(
            self.packed_blocks.flags.writeable
            and self.slot_doc_ids.flags.writeable
            and self.slot_vec_idx.flags.writeable
            and self.slot_scale_bias_f16.flags.writeable
            and self.list_sizes.flags.writeable
        )
        needs_realloc = (not is_writable) or bool(np.any(req_blocks_per_list > old_blocks_per_list))

        self._ensure_append_backings(old_n, tot_n)
        assert self._doc_ids_backing is not None and self._vec_to_slot_backing is not None
        self._doc_ids_backing[old_n:tot_n] = new_doc_ids

        if not needs_realloc:
            cursor = 0
            for cid in range(self.nlist):
                add_n = int(add_counts[cid])
                if add_n == 0:
                    continue
                loc_idx = order[cursor : cursor + add_n]
                cursor += add_n
                pos = int(old_sizes[cid])
                b0 = int(old_b_offs[cid])
                rem = add_n
                src_off = 0
                while rem > 0:
                    blk_rel = pos >> 5
                    lane0 = pos & 31
                    take = min(rem, 32 - lane0)
                    blk_abs = b0 + blk_rel
                    sub_loc = loc_idx[src_off : src_off + take]
                    self.packed_blocks[blk_abs, :, lane0 : lane0 + take] = ent_codes_u8[sub_loc].T
                    s0 = blk_abs * 32 + lane0
                    s1 = s0 + take
                    self.slot_doc_ids[s0:s1] = ent_doc_ids[sub_loc]
                    self.slot_vec_idx[s0:s1] = ent_vidx[sub_loc]
                    self.slot_scale_bias_f16[s0:s1] = ent_sb[sub_loc]
                    prim_m = ent_is_prim[sub_loc]
                    if bool(np.any(prim_m)):
                        self._vec_to_slot_backing[ent_vidx[sub_loc][prim_m]] = np.arange(s0, s1, dtype=np.int32)[
                            prim_m
                        ]
                    pos += take
                    src_off += take
                    rem -= take
            self.list_sizes[:] = new_sizes
        else:
            if self._list_slack_blocks > 0:
                new_blocks_per_list = np.where(
                    req_blocks_per_list > old_blocks_per_list,
                    req_blocks_per_list + np.int32(self._list_slack_blocks),
                    np.maximum(old_blocks_per_list, req_blocks_per_list),
                ).astype(np.int32)
            else:
                new_blocks_per_list = np.maximum(old_blocks_per_list, req_blocks_per_list).astype(np.int32)
            new_b_offs = np.zeros((self.nlist + 1,), dtype=np.int32)
            np.cumsum(new_blocks_per_list, out=new_b_offs[1:])
            total_blocks = int(new_b_offs[-1])
            total_slots = total_blocks * 32

            new_packed = np.zeros((total_blocks, n_bytes, 32), dtype=np.uint8)
            new_slot_doc_ids = np.full((total_slots,), -1, dtype=np.int64)
            new_slot_vec_idx = np.full((total_slots,), -1, dtype=np.int32)
            new_slot_sb = np.empty((total_slots, 2), dtype=np.float16)
            new_slot_sb[:, 0] = np.float16(0.0)
            new_slot_sb[:, 1] = _PAD_BIAS_F16
            old_v2s_snapshot = self.vec_to_slot.copy() if self._soar_enabled else None

            cursor = 0
            for cid in range(self.nlist):
                ob0 = int(old_b_offs[cid])
                nb0 = int(new_b_offs[cid])
                old_sz = int(old_sizes[cid])
                old_used_blks = (old_sz + 31) // 32

                if old_used_blks > 0:
                    new_packed[nb0 : nb0 + old_used_blks] = self.packed_blocks[ob0 : ob0 + old_used_blks]
                    os0 = ob0 * 32
                    ns0 = nb0 * 32
                    new_slot_doc_ids[ns0 : ns0 + old_sz] = self.slot_doc_ids[os0 : os0 + old_sz]
                    old_v = self.slot_vec_idx[os0 : os0 + old_sz]
                    new_slot_vec_idx[ns0 : ns0 + old_sz] = old_v
                    new_slot_sb[ns0 : ns0 + old_sz] = self.slot_scale_bias_f16[os0 : os0 + old_sz]
                    new_slot_range = np.arange(ns0, ns0 + old_sz, dtype=np.int32)
                    if old_v2s_snapshot is None:
                        self._vec_to_slot_backing[old_v] = new_slot_range
                    else:
                        prim_old = old_v2s_snapshot[old_v] == np.arange(os0, os0 + old_sz, dtype=np.int32)
                        if bool(np.any(prim_old)):
                            self._vec_to_slot_backing[old_v[prim_old]] = new_slot_range[prim_old]

                add_n = int(add_counts[cid])
                if add_n == 0:
                    continue
                loc_idx = order[cursor : cursor + add_n]
                cursor += add_n
                pos = old_sz
                src_off = 0
                rem = add_n

                lane0 = pos & 31
                if lane0 != 0:
                    take = min(rem, 32 - lane0)
                    tail_blk = nb0 + (pos >> 5)
                    sub_loc = loc_idx[:take]
                    new_packed[tail_blk, :, lane0 : lane0 + take] = ent_codes_u8[sub_loc].T
                    s0 = tail_blk * 32 + lane0
                    s1 = s0 + take
                    new_slot_doc_ids[s0:s1] = ent_doc_ids[sub_loc]
                    new_slot_vec_idx[s0:s1] = ent_vidx[sub_loc]
                    new_slot_sb[s0:s1] = ent_sb[sub_loc]
                    prim_m = ent_is_prim[sub_loc]
                    if bool(np.any(prim_m)):
                        self._vec_to_slot_backing[ent_vidx[sub_loc][prim_m]] = np.arange(s0, s1, dtype=np.int32)[
                            prim_m
                        ]
                    pos += take
                    src_off += take
                    rem -= take

                if rem > 0:
                    rem_loc = loc_idx[src_off:]
                    extra_b0 = nb0 + (pos >> 5)
                    extra_nb = (rem + 31) // 32
                    new_packed[extra_b0 : extra_b0 + extra_nb] = pack_pq4d_c16_fastscan_blocks(
                        ent_codes_u32[rem_loc], cpu_backend=eff_be, max_threads=eff_thr
                    )
                    s0 = extra_b0 * 32
                    s1 = s0 + rem
                    new_slot_doc_ids[s0:s1] = ent_doc_ids[rem_loc]
                    new_slot_vec_idx[s0:s1] = ent_vidx[rem_loc]
                    new_slot_sb[s0:s1] = ent_sb[rem_loc]
                    prim_m = ent_is_prim[rem_loc]
                    if bool(np.any(prim_m)):
                        self._vec_to_slot_backing[ent_vidx[rem_loc][prim_m]] = np.arange(s0, s1, dtype=np.int32)[
                            prim_m
                        ]

            self.packed_blocks = new_packed
            self.list_block_offsets = new_b_offs
            self.list_sizes = new_sizes
            self.slot_doc_ids = new_slot_doc_ids
            self.slot_vec_idx = new_slot_vec_idx
            self.slot_scale_bias_f16 = new_slot_sb
            if self.residual_mu_c:
                b2l = np.empty((total_blocks,), dtype=np.int32)
                for cid in range(self.nlist):
                    b0, b1 = int(new_b_offs[cid]), int(new_b_offs[cid + 1])
                    if b1 > b0:
                        b2l[b0:b1] = cid
                self.block_to_list = b2l

        self.doc_ids_i64 = self._doc_ids_backing[:tot_n]
        self.vec_to_slot = self._vec_to_slot_backing[:tot_n]
        self._identity_doc_ids = bool(self._identity_doc_ids and new_is_id)
        if self.rerank_fp16 is not None:
            assert self._rerank_backing is not None
            self._rerank_backing[old_n:tot_n] = normed.astype(np.float16)
            self.rerank_fp16 = self._rerank_backing[:tot_n]
        if self.sigma_u8 is not None:
            if self.rerank_fp16 is not None:
                self.enable_adaptive_rerank()
            else:
                self.sigma_u8 = None
                self.sigma_scale = 0.0
        return n_new

    def rebalance_lire(
        self,
        split_ratio: float = 1.75,
        merge_ratio: float = 0.25,
        k_neighbors: int = 16,
        refresh_centroids: bool = True,
        *,
        max_list_size: int | None = None,
        use_lire_reassign: bool = True,
        max_splits: int = 512,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """SPFresh/LIRE local list split-merge + selective boundary reassignment + centroid refresh (in-place).

        Rebalances drifted/skewed inverted lists without global k-means or global codebook refit,
        moving existing PQ4D codes raw for global-mean indexes (zero PQ4D re-encoding!).
        """
        if self.num_vectors == 0 or self.nlist == 0:
            return {
                "orig_nlist": self.nlist,
                "new_nlist": self.nlist,
                "splits_done": 0,
                "merges_done": 0,
                "touched_lists": 0,
                "neighbors_scanned": 0,
                "vectors_moved_nbr": 0,
                "max_list_size_before": 0,
                "max_list_size_after": 0,
                "mean_list_size_after": 0.0,
                "std_list_size_before": 0.0,
                "std_list_size_after": 0.0,
            }
        if self.rerank_fp16 is None:
            raise ValueError("rebalance_lire requires rerank_fp16 (include_rerank_fp16=True)")
        if split_ratio <= 1.0:
            raise ValueError(f"split_ratio must be > 1.0, got {split_ratio!r}")
        if merge_ratio < 0.0 or merge_ratio >= 1.0:
            raise ValueError(f"merge_ratio must be in [0.0, 1.0), got {merge_ratio!r}")

        n_vecs = self.num_vectors
        dim = self.dim
        n_bytes = dim // 8
        orig_nlist = self.nlist
        orig_sizes = self.list_sizes.astype(np.int32, copy=False)
        total_entries = int(np.sum(orig_sizes))
        mean_sz = total_entries / max(1, orig_nlist)
        eff_max_sz = (
            max(8, int(max_list_size))
            if max_list_size is not None
            else max(32, int(round(float(split_ratio) * mean_sz)))
        )
        eff_min_sz = int(round(float(merge_ratio) * mean_sz)) if merge_ratio > 0.0 else 0
        eff_seed = (int(self.fwht_seed) + 99) if seed is None else int(seed)

        centroids_list: list[np.ndarray] = [self.centroids_f32[c].copy() for c in range(orig_nlist)]
        sizes_list: list[int] = [int(orig_sizes[c]) for c in range(orig_nlist)]
        orig_b0_list: list[int] = [int(self.list_block_offsets[c]) for c in range(orig_nlist)]
        active_list: list[bool] = [True] * orig_nlist
        touched: list[dict[str, np.ndarray] | None] = [None] * orig_nlist
        unsplittable: set[int] = set()

        def ensure_unpacked(cid: int) -> dict[str, np.ndarray]:
            entry = touched[cid]
            if entry is not None:
                return entry
            b0 = orig_b0_list[cid]
            sz = sizes_list[cid]
            s0 = b0 * 32
            s1 = s0 + sz
            entry = {
                "vidx": self.slot_vec_idx[s0:s1].copy(),
                "doc_ids": self.slot_doc_ids[s0:s1].copy(),
                "codes_u8": _extract_list_codes_u8(self.packed_blocks, b0, sz, n_bytes),
                "sb": self.slot_scale_bias_f16[s0:s1].copy(),
            }
            touched[cid] = entry
            return entry

        def dedup_entry_if_soar(ent: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            if not self._soar_enabled or ent["vidx"].size <= 1:
                return ent
            _, first_idx = np.unique(ent["vidx"], return_index=True)
            if first_idx.size == ent["vidx"].size:
                return ent
            keep_idx = np.sort(first_idx)
            return {k: v[keep_idx].copy() for k, v in ent.items()}

        # Step 0: Fast centroid refresh for drifted non-empty lists
        if refresh_centroids:
            for cid in range(orig_nlist):
                sz = sizes_list[cid]
                if sz <= 0:
                    continue
                s0 = orig_b0_list[cid] * 32
                v_sl = self.slot_vec_idx[s0 : s0 + sz]
                mean_v = np.sum(self.rerank_fp16[v_sl].astype(np.float32), axis=0, dtype=np.float64).astype(
                    np.float32
                )
                nm = float(np.linalg.norm(mean_v))
                if nm > 1e-12:
                    centroids_list[cid] = mean_v / np.float32(nm)

        # Step 1: LIRE local split of oversized lists (> split_ratio * mean)
        splits_done = 0
        merges_done = 0
        vectors_moved_nbr = 0
        neighbors_scanned = 0

        while splits_done < int(max_splits):
            best_c = -1
            best_sz = eff_max_sz
            for cid, sz in enumerate(sizes_list):
                if active_list[cid] and sz > best_sz and cid not in unsplittable:
                    best_sz = sz
                    best_c = cid
            if best_c < 0:
                break

            c_old = centroids_list[best_c].copy()
            ent_c = ensure_unpacked(best_c)
            vidx_c = ent_c["vidx"]
            x_c = self.rerank_fp16[vidx_c].astype(np.float32)

            c_a, c_b, assign_2 = _local_spherical_2means(x_c, iters=12, seed=eff_seed + splits_done * 17)
            m_a = assign_2 == 0
            m_b = ~m_a
            n_a = int(np.sum(m_a))
            n_b = int(np.sum(m_b))
            if n_a < 4 or n_b < 4:
                unsplittable.add(best_c)
                continue

            c_new = len(centroids_list)
            centroids_list[best_c] = c_a
            centroids_list.append(c_b)
            active_list.append(True)

            ent_a = {k: v[m_a].copy() for k, v in ent_c.items()}
            ent_b = {k: v[m_b].copy() for k, v in ent_c.items()}
            touched[best_c] = ent_a
            touched.append(ent_b)
            sizes_list[best_c] = n_a
            sizes_list.append(n_b)
            orig_b0_list.append(-1)

            if use_lire_reassign and int(k_neighbors) > 0:
                act_ids = [i for i, ok in enumerate(active_list) if ok and i != best_c and i != c_new]
                if act_ids:
                    c_act = np.asarray([centroids_list[i] for i in act_ids], dtype=np.float32)
                    nbr_sims = c_act @ c_old
                    eff_kn = min(int(k_neighbors), len(act_ids))
                    top_loc = (
                        np.argpartition(-nbr_sims, eff_kn - 1)[:eff_kn]
                        if eff_kn < len(act_ids)
                        else np.arange(len(act_ids))
                    )
                    nbrs = np.asarray([act_ids[int(i)] for i in top_loc], dtype=np.int32)
                    nbr_cents = c_act[top_loc]

                    # Split -> Neighbor symmetric boundary check
                    s_ab_c = x_c @ np.vstack([c_a, c_b]).T
                    max_ab_c = np.maximum(s_ab_c[:, 0], s_ab_c[:, 1])
                    s_nbr_c = x_c @ nbr_cents.T
                    best_n_col = np.argmax(s_nbr_c, axis=1)
                    best_n_sim = s_nbr_c[np.arange(x_c.shape[0]), best_n_col]
                    move_to_nbr = best_n_sim > max_ab_c

                    if bool(np.any(move_to_nbr)):
                        stay = ~move_to_nbr
                        stay_a = stay & m_a
                        stay_b = stay & m_b
                        touched[best_c] = {k: v[stay_a].copy() for k, v in ent_c.items()}
                        touched[c_new] = {k: v[stay_b].copy() for k, v in ent_c.items()}
                        sizes_list[best_c] = int(np.sum(stay_a))
                        sizes_list[c_new] = int(np.sum(stay_b))

                        mv_idx = np.flatnonzero(move_to_nbr)
                        mv_dst = nbrs[best_n_col[mv_idx]]
                        for dst_c in np.unique(mv_dst).tolist():
                            sub = mv_idx[mv_dst == dst_c]
                            ent_dst = ensure_unpacked(int(dst_c))
                            for k in ("vidx", "doc_ids", "codes_u8", "sb"):
                                ent_dst[k] = np.concatenate([ent_dst[k], ent_c[k][sub]], axis=0)
                            ent_dst = dedup_entry_if_soar(ent_dst)
                            touched[int(dst_c)] = ent_dst
                            sizes_list[int(dst_c)] = int(ent_dst["vidx"].size)
                            vectors_moved_nbr += int(sub.size)

                    # Neighbor -> Split reassignment
                    ab_t = np.ascontiguousarray(np.vstack([c_a, c_b]).T, dtype=np.float32)
                    add_a_chunks: list[dict[str, np.ndarray]] = []
                    add_b_chunks: list[dict[str, np.ndarray]] = []
                    for nc_raw in nbrs.tolist():
                        nc = int(nc_raw)
                        sz_n = sizes_list[nc]
                        if sz_n == 0:
                            continue
                        neighbors_scanned += 1
                        if touched[nc] is not None:
                            vidx_n = touched[nc]["vidx"]  # type: ignore[index]
                        else:
                            s0 = orig_b0_list[nc] * 32
                            vidx_n = self.slot_vec_idx[s0 : s0 + sz_n]
                        x_n = self.rerank_fp16[vidx_n].astype(np.float32)
                        s_cur = x_n @ centroids_list[nc]
                        s_ab = x_n @ ab_t
                        better_a = (s_ab[:, 0] > s_cur) & (s_ab[:, 0] >= s_ab[:, 1])
                        better_b = (s_ab[:, 1] > s_cur) & (s_ab[:, 1] > s_ab[:, 0])
                        moved_any = better_a | better_b
                        if not bool(np.any(moved_any)):
                            continue
                        ent_n = ensure_unpacked(nc)
                        if bool(np.any(better_a)):
                            add_a_chunks.append({k: v[better_a] for k, v in ent_n.items()})
                            vectors_moved_nbr += int(np.sum(better_a))
                        if bool(np.any(better_b)):
                            add_b_chunks.append({k: v[better_b] for k, v in ent_n.items()})
                            vectors_moved_nbr += int(np.sum(better_b))
                        keep_n = ~moved_any
                        touched[nc] = {k: v[keep_n].copy() for k, v in ent_n.items()}
                        sizes_list[nc] = int(np.sum(keep_n))

                    if add_a_chunks:
                        cur_a = touched[best_c]
                        assert cur_a is not None
                        for k in ("vidx", "doc_ids", "codes_u8", "sb"):
                            cur_a[k] = np.concatenate([cur_a[k], *[ch[k] for ch in add_a_chunks]], axis=0)
                        cur_a = dedup_entry_if_soar(cur_a)
                        touched[best_c] = cur_a
                        sizes_list[best_c] = int(cur_a["vidx"].size)
                    if add_b_chunks:
                        cur_b = touched[c_new]
                        assert cur_b is not None
                        for k in ("vidx", "doc_ids", "codes_u8", "sb"):
                            cur_b[k] = np.concatenate([cur_b[k], *[ch[k] for ch in add_b_chunks]], axis=0)
                        cur_b = dedup_entry_if_soar(cur_b)
                        touched[c_new] = cur_b
                        sizes_list[c_new] = int(cur_b["vidx"].size)

                    for upd_c in (best_c, c_new):
                        ent_u = touched[upd_c]
                        assert ent_u is not None
                        if ent_u["vidx"].size > 0:
                            mean_u = np.sum(
                                self.rerank_fp16[ent_u["vidx"]].astype(np.float32), axis=0, dtype=np.float64
                            ).astype(np.float32)
                            nm = float(np.linalg.norm(mean_u))
                            if nm > 1e-12:
                                centroids_list[upd_c] = mean_u / np.float32(nm)

            splits_done += 1

        # Step 2: Merge tiny underflow lists (< merge_ratio * mean) into nearest compatible neighbor
        if eff_min_sz > 0:
            for cid in range(len(centroids_list)):
                if not active_list[cid] or sizes_list[cid] >= eff_min_sz:
                    continue
                sz = sizes_list[cid]
                if sz == 0:
                    active_list[cid] = False
                    merges_done += 1
                    continue
                cands = [
                    i
                    for i, ok in enumerate(active_list)
                    if ok and i != cid and sizes_list[i] + sz <= eff_max_sz
                ]
                if not cands:
                    continue
                c_mat = np.asarray([centroids_list[i] for i in cands], dtype=np.float32)
                best_nbr = cands[int(np.argmax(c_mat @ centroids_list[cid]))]
                ent_src = ensure_unpacked(cid)
                ent_dst = ensure_unpacked(best_nbr)
                for k in ("vidx", "doc_ids", "codes_u8", "sb"):
                    ent_dst[k] = np.concatenate([ent_dst[k], ent_src[k]], axis=0)
                ent_dst = dedup_entry_if_soar(ent_dst)
                touched[best_nbr] = ent_dst
                sizes_list[best_nbr] = int(ent_dst["vidx"].size)
                sizes_list[cid] = 0
                active_list[cid] = False
                touched[cid] = None
                mean_d = np.sum(
                    self.rerank_fp16[ent_dst["vidx"]].astype(np.float32), axis=0, dtype=np.float64
                ).astype(np.float32)
                nm = float(np.linalg.norm(mean_d))
                if nm > 1e-12:
                    centroids_list[best_nbr] = mean_d / np.float32(nm)
                merges_done += 1

        # Materialize contiguous blocks over active lists (preserving tail slack & residual_mu_c if enabled)
        kept_cids = [i for i, ok in enumerate(active_list) if ok and sizes_list[i] > 0]
        new_nlist = len(kept_cids)
        new_sizes = np.asarray([sizes_list[i] for i in kept_cids], dtype=np.int32)
        new_bpl = (((new_sizes + 31) // 32) + self._list_slack_blocks).astype(np.int32)
        new_b_offs = np.zeros((new_nlist + 1,), dtype=np.int32)
        np.cumsum(new_bpl, out=new_b_offs[1:])
        total_blocks = int(new_b_offs[-1])
        total_slots = total_blocks * 32

        new_packed = np.zeros((total_blocks, n_bytes, 32), dtype=np.uint8)
        new_slot_doc_ids = np.full((total_slots,), -1, dtype=np.int64)
        new_slot_vec_idx = np.full((total_slots,), -1, dtype=np.int32)
        new_slot_sb = np.empty((total_slots, 2), dtype=np.float16)
        new_slot_sb[:, 0] = np.float16(0.0)
        new_slot_sb[:, 1] = _PAD_BIAS_F16

        if (
            self._vec_to_slot_backing is not None
            and self._vec_to_slot_backing.flags.writeable
            and int(self._vec_to_slot_backing.shape[0]) >= n_vecs
        ):
            new_vec_to_slot = self._vec_to_slot_backing[:n_vecs]
        else:
            new_vec_to_slot = np.empty((n_vecs,), dtype=np.int32)
            self._vec_to_slot_backing = None

        new_centroids = np.empty((new_nlist, dim), dtype=np.float32)
        new_mu_c_norms = np.zeros((new_nlist,), dtype=np.float32) if self.residual_mu_c else None
        new_b2l = np.empty((total_blocks,), dtype=np.int32) if self.residual_mu_c else None

        touched_lists_count = 0
        for new_cid, old_cid in enumerate(kept_cids):
            sz = int(new_sizes[new_cid])
            nb0, nb1 = int(new_b_offs[new_cid]), int(new_b_offs[new_cid + 1])
            used_b = (sz + 31) // 32
            ns0 = nb0 * 32
            if new_b2l is not None and nb1 > nb0:
                new_b2l[nb0:nb1] = new_cid

            ent = touched[old_cid]
            if ent is None and (not self.residual_mu_c or not refresh_centroids):
                ob0 = orig_b0_list[old_cid]
                new_packed[nb0 : nb0 + used_b] = self.packed_blocks[ob0 : ob0 + used_b]
                os0 = ob0 * 32
                new_slot_doc_ids[ns0 : ns0 + sz] = self.slot_doc_ids[os0 : os0 + sz]
                v_slice = self.slot_vec_idx[os0 : os0 + sz]
                new_slot_vec_idx[ns0 : ns0 + sz] = v_slice
                new_slot_sb[ns0 : ns0 + sz] = self.slot_scale_bias_f16[os0 : os0 + sz]
                new_vec_to_slot[v_slice] = np.arange(ns0, ns0 + sz, dtype=np.int32)
                new_centroids[new_cid] = centroids_list[old_cid]
                if new_mu_c_norms is not None and self.mu_c_norms_f32 is not None and old_cid < orig_nlist:
                    new_mu_c_norms[new_cid] = self.mu_c_norms_f32[old_cid]
            else:
                if ent is None:
                    ent = ensure_unpacked(old_cid)
                else:
                    touched_lists_count += 1
                v_slice = ent["vidx"]
                if self.residual_mu_c:
                    assert new_mu_c_norms is not None
                    x_c = self.rerank_fp16[v_slice].astype(np.float32)
                    mu_c_vec = np.mean(x_c, axis=0, dtype=np.float64).astype(np.float32)
                    mu_nm = float(np.linalg.norm(mu_c_vec))
                    new_mu_c_norms[new_cid] = np.float32(mu_nm)
                    if mu_nm > 1e-12:
                        new_centroids[new_cid] = mu_c_vec / np.float32(mu_nm)
                    else:
                        new_centroids[new_cid] = centroids_list[old_cid]
                    res_rot = fwht128x2(x_c - mu_c_vec[None, :], self._r1_f32, self._r2_f32)
                    codes_u32, sb_c = encode_pq4d_c16_with_codebook(
                        res_rot,
                        self.codebook_f32,
                        mu_f32=None,
                        normalize=False,
                        apply_fwht=False,
                        return_scale_bias=True,
                        use_metal=False,
                    )
                    if self.radial_comp:
                        zm_c = ent["sb"][:, 1].astype(np.float32) >= 4.0
                        c_rot = fwht128x2(new_centroids[new_cid : new_cid + 1], self._r1_f32, self._r2_f32)[0]
                        sb_c[:, 1] = _compute_list_delta_rad_f16(
                            x_c,
                            codes_u32,
                            sb_c[:, 0],
                            new_centroids[new_cid],
                            c_rot,
                            mu_nm,
                            self.codebook_f32,
                        )
                        if bool(np.any(zm_c)):
                            sb_c[zm_c, 0] = np.float16(0.0)
                            sb_c[zm_c, 1] = _ZERO_NORM_SENTINEL_RADIAL_F16
                    else:
                        sb_c[:, 1] = np.float16(0.0)
                        zm_c = ent["sb"][:, 1].astype(np.float32) > 0.0
                        if bool(np.any(zm_c)):
                            sb_c[zm_c, 0] = np.float16(0.0)
                            sb_c[zm_c, 1] = np.float16(1.0)
                    new_packed[nb0 : nb0 + used_b] = pack_pq4d_c16_fastscan_blocks(
                        codes_u32, cpu_backend=self.cpu_backend, max_threads=self.max_threads
                    )
                    new_slot_sb[ns0 : ns0 + sz] = sb_c
                else:
                    new_centroids[new_cid] = centroids_list[old_cid]
                    codes_u32 = np.ascontiguousarray(ent["codes_u8"], dtype=np.uint8).view(np.uint32).reshape(
                        sz, dim // 32
                    )
                    new_packed[nb0 : nb0 + used_b] = pack_pq4d_c16_fastscan_blocks(
                        codes_u32, cpu_backend=self.cpu_backend, max_threads=self.max_threads
                    )
                    new_slot_sb[ns0 : ns0 + sz] = ent["sb"]
                new_slot_doc_ids[ns0 : ns0 + sz] = ent["doc_ids"]
                new_slot_vec_idx[ns0 : ns0 + sz] = v_slice
                new_vec_to_slot[v_slice] = np.arange(ns0, ns0 + sz, dtype=np.int32)

        stats = {
            "orig_nlist": orig_nlist,
            "new_nlist": new_nlist,
            "splits_done": splits_done,
            "merges_done": merges_done,
            "touched_lists": touched_lists_count,
            "neighbors_scanned": neighbors_scanned,
            "vectors_moved_nbr": vectors_moved_nbr,
            "max_list_size_before": int(np.max(orig_sizes)) if orig_nlist > 0 else 0,
            "max_list_size_after": int(np.max(new_sizes)) if new_nlist > 0 else 0,
            "mean_list_size_after": float(np.mean(new_sizes)) if new_nlist > 0 else 0.0,
            "std_list_size_before": float(np.std(orig_sizes)) if orig_nlist > 0 else 0.0,
            "std_list_size_after": float(np.std(new_sizes)) if new_nlist > 0 else 0.0,
        }

        self.nlist = new_nlist
        self.centroids_f32 = np.ascontiguousarray(new_centroids, dtype=np.float32)
        self.mu_c_norms_f32 = new_mu_c_norms
        self.block_to_list = new_b2l
        self.packed_blocks = new_packed
        self.list_block_offsets = new_b_offs
        self.list_sizes = new_sizes
        self.slot_doc_ids = new_slot_doc_ids
        self.slot_vec_idx = new_slot_vec_idx
        self.slot_scale_bias_f16 = new_slot_sb
        self.vec_to_slot = new_vec_to_slot
        if self.sigma_u8 is not None and self.rerank_fp16 is not None:
            self.enable_adaptive_rerank()
        return stats

    def _score_allowed_direct_fp16(
        self,
        q_norm: np.ndarray,
        allowed_vidx: np.ndarray,
        *,
        top_k: int,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Direct native NEON/AVX2 FP16 exact scorer over `allowed_vidx` (zero copy, 100% exact recall)."""
        assert self.rerank_fp16 is not None
        q_n = int(q_norm.shape[0])
        n_allowed = int(allowed_vidx.size)
        out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
        out_id = np.full((q_n, top_k), -1, dtype=np.int64)
        if q_n == 0 or n_allowed == 0:
            return out_sc, out_id

        eff_k = min(int(top_k), n_allowed)
        q_f16 = np.ascontiguousarray(q_norm.astype(np.float16).astype(np.float32), dtype=np.float32)
        q_finite = np.all(np.isfinite(q_f16), axis=1)
        if not bool(np.any(q_finite)):
            return out_sc, out_id

        if bool(np.all(q_finite)):
            q_sub = q_f16
            row_map: np.ndarray | None = None
        else:
            row_map = np.flatnonzero(q_finite)
            q_sub = np.ascontiguousarray(q_f16[row_map], dtype=np.float32)

        cand_i32 = np.ascontiguousarray(allowed_vidx, dtype=np.int32)
        if self._identity_doc_ids:
            rr_i, rr_s = rerank_dense_fp16_candidates_fast(
                q_sub,
                self.rerank_fp16,
                cand_i32,
                k=eff_k,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
            if rr_i.ndim == 1:
                rr_i = rr_i[None, :]
                rr_s = rr_s[None, :]
            if row_map is None:
                out_id[:, :eff_k] = rr_i.astype(np.int64, copy=False)
                out_sc[:, :eff_k] = rr_s
            else:
                out_id[row_map, :eff_k] = rr_i.astype(np.int64, copy=False)
                out_sc[row_map, :eff_k] = rr_s
            return out_sc, out_id

        allowed_doc_ids = self.doc_ids_i64[cand_i32]
        cand_scores = rerank_dense_fp16_candidates_fast(
            q_sub,
            self.rerank_fp16,
            cand_i32,
            k=None,
            cpu_backend=cpu_backend,
            max_threads=int(max_threads),
        )
        if cand_scores.ndim == 1:
            cand_scores = cand_scores[None, :]
        for li in range(int(q_sub.shape[0])):
            dst_qi = li if row_map is None else int(row_map[li])
            top_sc, top_ids = _exact_topk_custom_ids(cand_scores[li], allowed_doc_ids, eff_k)
            take = int(top_ids.size)
            if take > 0:
                out_sc[dst_qi, :take] = top_sc
                out_id[dst_qi, :take] = top_ids
        return out_sc, out_id

    def _finalize_vidx_candidates_batch(
        self,
        q_norm: np.ndarray,
        cand_vidx: np.ndarray,
        cand_sc: np.ndarray,
        out_sc: np.ndarray,
        out_id: np.ndarray,
        *,
        top_k: int,
        eff_rerank_k: int,
        cpu_backend: CpuBackendMode,
        max_threads: int,
        row_indices: np.ndarray | None = None,
        rescore_width_z: float | None = None,
        adaptive_use_madvise: bool = False,
    ) -> None:
        """Finalize `[M, R]` deduplicated vector-index candidates via fused FP16 or cross-shard `fs-gwr8` rerank."""
        m_rows = int(cand_vidx.shape[0])
        if m_rows == 0 or int(cand_vidx.shape[1]) == 0 or top_k <= 0:
            return
        valid_mask = cand_vidx >= 0

        if self.rerank_fp16 is not None and eff_rerank_k > 0:
            q_sub = q_norm if row_indices is None else q_norm[row_indices]
            q_f16 = np.ascontiguousarray(q_sub.astype(np.float16).astype(np.float32), dtype=np.float32)
            c_i32 = np.ascontiguousarray(cand_vidx, dtype=np.int32)
            if rescore_width_z is not None and int(c_i32.shape[1]) > int(top_k):
                from fast_search.codecs.adaptive_rescore import adaptive_dense_fp16_rerank_fast  # noqa: PLC0415

                if self.sigma_u8 is None:
                    self.enable_adaptive_rerank()
                q_err_norm = (
                    np.ones((m_rows,), dtype=np.float32)
                    if self.residual_mu_c
                    else np.linalg.norm(q_sub - self.mu_f32[None, :], axis=1).astype(np.float32)
                )
                if self._identity_doc_ids:
                    rr_i, rr_s, stats = adaptive_dense_fp16_rerank_fast(
                        q_f16,
                        c_i32,
                        np.ascontiguousarray(cand_sc, dtype=np.float32),
                        self.rerank_fp16,
                        self.sigma_u8,
                        self.sigma_scale,
                        q_norm=q_err_norm,
                        use_q_perp=False,
                        k=int(top_k),
                        z=float(rescore_width_z),
                        use_madvise=bool(adaptive_use_madvise),
                        force_adaptive=True,
                        cpu_backend=cpu_backend,
                        max_threads=int(max_threads),
                        return_stats=True,
                    )
                    stats["pooled_across_clusters"] = True
                    stats["r_max"] = int(c_i32.shape[1])
                    self._last_adaptive_stats = stats
                    if row_indices is None:
                        out_id[:, :top_k] = rr_i.astype(np.int64, copy=False)
                        out_sc[:, :top_k] = rr_s
                    else:
                        out_id[row_indices, :top_k] = rr_i.astype(np.int64, copy=False)
                        out_sc[row_indices, :top_k] = rr_s
                    return
                rr_s_c, rr_i_c, stats = _adaptive_rerank_custom_ids_batch(
                    q_f16,
                    c_i32,
                    np.ascontiguousarray(cand_sc, dtype=np.float32),
                    self.rerank_fp16,
                    self.sigma_u8,
                    self.sigma_scale,
                    q_err_norm,
                    self.doc_ids_i64,
                    top_k=int(top_k),
                    z=float(rescore_width_z),
                    cpu_backend=cpu_backend,
                    max_threads=int(max_threads),
                )
                self._last_adaptive_stats = stats
                if row_indices is None:
                    out_sc[:, :top_k] = rr_s_c
                    out_id[:, :top_k] = rr_i_c
                else:
                    out_sc[row_indices, :top_k] = rr_s_c
                    out_id[row_indices, :top_k] = rr_i_c
                return
            if self._identity_doc_ids:
                rr_i, rr_s = rerank_dense_fp16_candidates_fast(
                    q_f16,
                    self.rerank_fp16,
                    c_i32,
                    k=int(top_k),
                    cpu_backend=cpu_backend,
                    max_threads=int(max_threads),
                )
                if rr_i.ndim == 1:
                    rr_i = rr_i[None, :]
                    rr_s = rr_s[None, :]
                if row_indices is None:
                    out_id[:, :top_k] = rr_i.astype(np.int64, copy=False)
                    out_sc[:, :top_k] = rr_s
                else:
                    out_id[row_indices, :top_k] = rr_i.astype(np.int64, copy=False)
                    out_sc[row_indices, :top_k] = rr_s
                return

            cand_scores = rerank_dense_fp16_candidates_fast(
                q_f16,
                self.rerank_fp16,
                c_i32,
                k=None,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
            if cand_scores.ndim == 1:
                cand_scores = cand_scores[None, :]
            cand_sc = cand_scores
        # Same order as `_exact_topk_custom_ids` per row: NaNs dropped, `(-score, doc_id)`.
        top_id, top_sc = exact_topk_rows(
            cand_sc,
            self.doc_ids_i64[np.where(valid_mask, cand_vidx, 0)],
            int(top_k),
            valid=valid_mask,
            drop_nan=True,
            id_dtype=np.int64,
        )
        dst = slice(None) if row_indices is None else row_indices
        out_sc[dst, :top_k] = top_sc
        out_id[dst, :top_k] = top_id

    def _search_soar_or_muc_numpy(
        self,
        q_norm: np.ndarray,
        q_rot: np.ndarray,
        q_const: np.ndarray,
        probed_all: np.ndarray,
        list_biases: np.ndarray | None,
        *,
        stage1_k: int,
        allow_bitset: np.ndarray | None,
        coarse_sims: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pure-NumPy fallback for SOAR / per-list `mu_c` / `delta_rad` IVF search (exact parity with C++ kernel)."""
        q_n = int(q_norm.shape[0])
        out_vidx = np.full((q_n, stage1_k), -1, dtype=np.int32)
        out_sc = np.full((q_n, stage1_k), -1e30, dtype=np.float32)
        b_offs = self.list_block_offsets
        n_bytes = self.dim // 8
        n_words = self.dim // 32

        for qi in range(q_n):
            if not bool(np.all(np.isfinite(q_rot[qi]))):
                continue
            best_by_vidx: dict[int, float] = {}
            plist = probed_all[qi]
            for cid in plist.tolist():
                if cid < 0 or cid >= self.nlist:
                    continue
                sz = int(self.list_sizes[cid])
                if sz <= 0:
                    continue
                b0 = int(b_offs[cid])
                s0 = b0 * 32
                s1 = s0 + sz
                v_c = self.slot_vec_idx[s0:s1]
                d_c = self.slot_doc_ids[s0:s1]
                valid = (v_c >= 0) & (d_c >= 0)
                if allow_bitset is not None:
                    v_u64 = np.maximum(v_c, 0).astype(np.uint64)
                    valid = valid & (
                        ((allow_bitset[v_u64 >> np.uint64(6)] >> (v_u64 & np.uint64(63))) & np.uint64(1)) != 0
                    )
                if not bool(np.any(valid)):
                    continue
                loc_valid = np.flatnonzero(valid)
                codes_u8_all = _extract_list_codes_u8(self.packed_blocks, b0, sz, n_bytes)
                sb_c = np.ascontiguousarray(self.slot_scale_bias_f16[s0 + loc_valid], dtype=np.float16)
                if self.radial_comp:
                    assert coarse_sims is not None and self.mu_c_norms_f32 is not None
                    qdc = float(coarse_sims[qi, cid])
                    lb = (
                        float(list_biases[qi, cid])
                        if list_biases is not None
                        else float(qdc * float(self.mu_c_norms_f32[cid]))
                    )
                    if not (math.isfinite(lb) and math.isfinite(qdc)):
                        continue
                    codes_sel = codes_u8_all[loc_valid]
                    nibs = np.empty((loc_valid.size, 2 * n_bytes), dtype=np.uint8)
                    nibs[:, 0::2] = codes_sel & np.uint8(0x0F)
                    nibs[:, 1::2] = codes_sel >> np.uint8(4)
                    d_rot = self.codebook_f32[nibs].reshape(loc_valid.size, self.dim)
                    dot_c = (d_rot @ q_rot[qi]).astype(np.float32)
                    sb_f32 = sb_c.astype(np.float32)
                    sc_c = np.where(
                        sb_f32[:, 1] >= np.float32(4.0),
                        np.float32(0.0),
                        (np.float32(lb) + np.float32(qdc) * sb_f32[:, 1]) + sb_f32[:, 0] * dot_c,
                    )
                else:
                    codes_u32 = np.ascontiguousarray(codes_u8_all[loc_valid], dtype=np.uint8).view(np.uint32).reshape(
                        loc_valid.size, n_words
                    )
                    lb = float(list_biases[qi, cid]) if list_biases is not None else float(q_const[qi])
                    sc_c = pq4d_c16_score_dense_cpu(
                        q_rot[qi : qi + 1],
                        np.asarray([lb], dtype=np.float32),
                        self.codebook_f32,
                        codes_u32,
                        sb_c,
                    )[0]
                v_sel = v_c[loc_valid]
                for vi, sv in zip(v_sel.tolist(), sc_c.tolist()):
                    if math.isnan(sv):
                        continue
                    prev = best_by_vidx.get(vi)
                    if prev is None or sv > prev:
                        best_by_vidx[vi] = sv

            if not best_by_vidx:
                continue
            v_arr = np.fromiter(best_by_vidx.keys(), dtype=np.int32, count=len(best_by_vidx))
            s_arr = np.fromiter(best_by_vidx.values(), dtype=np.float32, count=len(best_by_vidx))
            d_arr = self.doc_ids_i64[v_arr]
            take = min(int(stage1_k), int(v_arr.size))
            if take == int(v_arr.size) or int(v_arr.size) <= 64:
                ord_i = np.lexsort((d_arr, -s_arr))[:take]
                out_vidx[qi, :take] = v_arr[ord_i]
                out_sc[qi, :take] = s_arr[ord_i]
            else:
                thresh = np.partition(s_arr, int(v_arr.size) - take)[int(v_arr.size) - take]
                cand = np.flatnonzero(s_arr >= thresh)
                ord_i = np.lexsort((d_arr[cand], -s_arr[cand]))[:take]
                sel = cand[ord_i]
                out_vidx[qi, :take] = v_arr[sel]
                out_sc[qi, :take] = s_arr[sel]
        return out_vidx, out_sc

    def _score_allowed_direct(
        self,
        q_norm: np.ndarray,
        q_rot: np.ndarray,
        q_const: np.ndarray,
        allowed_vidx: np.ndarray,
        *,
        top_k: int,
        eff_rerank_k: int,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        polish_extra: int = 48,
        slot_bitset: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact NEON FP16 / C++ zero-copy bitset FastScan scorer for high-selectivity filters (zero leaks)."""
        q_n = int(q_norm.shape[0])
        n_allowed = int(allowed_vidx.size)
        out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
        out_id = np.full((q_n, top_k), -1, dtype=np.int64)
        if q_n == 0 or n_allowed == 0:
            return out_sc, out_id
        eff_k = min(int(top_k), n_allowed)
        allowed_doc_ids = self.doc_ids_i64[allowed_vidx]

        # Direct native NEON/AVX2 FP16 crossover (calibrated <= 2048 rows: 1.5x-4.5x faster & 100% exact!)
        direct_fp16_cap = max(int(eff_rerank_k), _DIRECT_FP16_CROSSOVER_CAP)
        if self.rerank_fp16 is not None and (
            eff_rerank_k >= n_allowed or (eff_rerank_k > 0 and n_allowed <= direct_fp16_cap)
        ):
            return self._score_allowed_direct_fp16(
                q_norm,
                allowed_vidx,
                top_k=int(top_k),
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )

        # SOAR / per-list mu_c / non-identity custom doc_id filtered direct scan over all lists
        # (preserves exact mu_c bias, dedup, and exact (-score, doc_id) tie-breaking!)
        if self.residual_mu_c or self._soar_enabled or (not self._identity_doc_ids and cpu_backend != "numpy"):
            vidx_bs = (
                allow_bitset
                if allow_bitset is not None
                else pack_allow_bitset(allowed_vidx, self.num_vectors)
            )
            all_lists = np.ascontiguousarray(
                np.broadcast_to(np.arange(self.nlist, dtype=np.int32)[None, :], (q_n, self.nlist)).copy(),
                dtype=np.int32,
            )
            list_biases: np.ndarray | None = None
            coarse_sims_dir: np.ndarray | None = None
            if self.residual_mu_c:
                assert self.mu_c_norms_f32 is not None
                coarse_sims_dir = np.ascontiguousarray(q_norm @ self.centroids_f32.T, dtype=np.float32)
                if not self.radial_comp:
                    list_biases = np.ascontiguousarray(
                        coarse_sims_dir * self.mu_c_norms_f32[None, :],
                        dtype=np.float32,
                    )
            stage1_k = (
                min(n_allowed, max(eff_k, int(eff_rerank_k), 128))
                if (self.rerank_fp16 is not None and eff_rerank_k > 0)
                else eff_k
            )
            native_res = None
            if cpu_backend != "numpy":
                native_res = ivf_soar_batch_topk_fast(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    self.packed_blocks,
                    self.slot_scale_bias_f16,
                    all_lists,
                    self.list_block_offsets,
                    list_biases_f32=list_biases,
                    q_dot_c_f32=coarse_sims_dir if self.radial_comp else None,
                    mu_c_norms_f32=self.mu_c_norms_f32 if self.radial_comp else None,
                    list_sizes=self.list_sizes if self.radial_comp else None,
                    radial_comp=self.radial_comp,
                    block_to_list=self.block_to_list,
                    slot_vec_idx=self.slot_vec_idx,
                    slot_doc_ids=self.slot_doc_ids,
                    allow_vidx_bitset=vidx_bs,
                    top_k=max(1, stage1_k),
                    polish_extra=max(int(polish_extra), 48),
                    dedup_vidx=self._soar_enabled,
                    cpu_backend=cpu_backend,
                    max_threads=int(max_threads),
                )
            if native_res is not None:
                cand_vidx, cand_sc = native_res
            else:
                cand_vidx, cand_sc = self._search_soar_or_muc_numpy(
                    q_norm,
                    q_rot,
                    q_const,
                    all_lists,
                    list_biases,
                    stage1_k=max(1, stage1_k),
                    allow_bitset=vidx_bs,
                    coarse_sims=coarse_sims_dir,
                )
            self._finalize_vidx_candidates_batch(
                q_norm,
                cand_vidx,
                cand_sc,
                out_sc,
                out_id,
                top_k=eff_k,
                eff_rerank_k=eff_rerank_k,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
            return out_sc, out_id

        # Zero-copy C++ bitset FastScan across allowed slots + top-stage1_k FP16 polish
        pq_filt_fn = getattr(_cpu_kernels, "pq4d_c16_search_topk_fastscan", pq4d_c16_topk_dense_fastscan)
        if cpu_backend != "numpy" and _fn_accepts_kwarg(pq_filt_fn, "allow_bitset"):
            total_slots = int(self.slot_doc_ids.shape[0])
            eff_slot_bs = (
                slot_bitset
                if slot_bitset is not None
                else pack_allow_bitset(self.vec_to_slot[allowed_vidx], total_slots)
            )
            stage1_k = (
                min(n_allowed, max(eff_k, int(eff_rerank_k), 128))
                if (self.rerank_fp16 is not None and eff_rerank_k > 0)
                else eff_k
            )
            eff_polish = max(int(polish_extra), 48)
            slot_i, slot_s = pq_filt_fn(
                q_rot,
                q_const,
                self.codebook_f32,
                self.packed_blocks,
                self.slot_scale_bias_f16,
                num_vectors=total_slots,
                k=stage1_k,
                polish_extra=eff_polish,
                allow_bitset=eff_slot_bs,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
            self._finalize_slot_candidates_batch(
                q_norm,
                slot_i,
                slot_s,
                out_sc,
                out_id,
                top_k=eff_k,
                eff_rerank_k=eff_rerank_k,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
            return out_sc, out_id

        # Pure-NumPy fallback: direct pq4d_c16 extraction strictly from allowed slots
        slots = self.vec_to_slot[allowed_vidx]
        blk_idx = slots >> 5
        lane_idx = slots & 31
        codes_u8 = np.ascontiguousarray(self.packed_blocks[blk_idx, :, lane_idx], dtype=np.uint8)
        codes_u32 = codes_u8.view(np.uint32).reshape(n_allowed, self.dim // 32)
        sub_sb = np.ascontiguousarray(self.slot_scale_bias_f16[slots], dtype=np.float16)
        stage1 = pq4d_c16_score_dense_cpu(q_rot, q_const, self.codebook_f32, codes_u32, sub_sb)

        eff_r = min(max(eff_k, eff_rerank_k), n_allowed)
        for qi in range(q_n):
            row = stage1[qi]
            if self.rerank_fp16 is not None and eff_rerank_k > 0:
                if eff_r < n_allowed:
                    thresh = np.partition(row, n_allowed - eff_r)[n_allowed - eff_r]
                    cand = np.flatnonzero(row >= thresh)
                    ord_s1 = np.lexsort((allowed_doc_ids[cand], -row[cand]))[:eff_r]
                    loc_c = cand[ord_s1]
                else:
                    loc_c = np.arange(n_allowed)
                c_vidx = allowed_vidx[loc_c]
                c_ids = allowed_doc_ids[loc_c]
                q_f16 = q_norm[qi].astype(np.float16).astype(np.float32)
                c_sc = (self.rerank_fp16[c_vidx].astype(np.float32) @ q_f16).astype(np.float32)
                top_sc, top_ids = _exact_topk_custom_ids(c_sc, c_ids, eff_k)
                take = int(top_ids.size)
                if take > 0:
                    out_sc[qi, :take] = top_sc
                    out_id[qi, :take] = top_ids
            else:
                top_sc, top_ids = _exact_topk_custom_ids(row, allowed_doc_ids, eff_k)
                take = int(top_ids.size)
                if take > 0:
                    out_sc[qi, :take] = top_sc
                    out_id[qi, :take] = top_ids
        return out_sc, out_id

    def _finalize_slot_candidates_batch(
        self,
        q_norm: np.ndarray,
        slot_i: np.ndarray,
        slot_s: np.ndarray,
        out_sc: np.ndarray,
        out_id: np.ndarray,
        *,
        top_k: int,
        eff_rerank_k: int,
        cpu_backend: CpuBackendMode,
        max_threads: int,
        row_indices: np.ndarray | None = None,
        rescore_width_z: float | None = None,
        adaptive_use_madvise: bool = False,
    ) -> None:
        """Finalize `[M, R]` Stage-1 IVF slot candidates via fused NEON FP16 or cross-shard `fs-gwr8` rerank."""
        m_rows = int(slot_i.shape[0])
        if m_rows == 0 or int(slot_i.shape[1]) == 0 or top_k <= 0:
            return
        safe_slots = np.maximum(slot_i, 0)
        valid_mask = (slot_i >= 0) & (self.slot_doc_ids[safe_slots] >= 0)

        if self.rerank_fp16 is not None and eff_rerank_k > 0:
            q_sub = q_norm if row_indices is None else q_norm[row_indices]
            q_f16 = np.ascontiguousarray(q_sub.astype(np.float16).astype(np.float32), dtype=np.float32)
            cand_vidx = np.where(valid_mask, self.slot_vec_idx[safe_slots], np.int32(-1)).astype(
                np.int32, copy=False
            )
            if rescore_width_z is not None and int(cand_vidx.shape[1]) > int(top_k):
                from fast_search.codecs.adaptive_rescore import adaptive_dense_fp16_rerank_fast  # noqa: PLC0415

                if self.sigma_u8 is None:
                    self.enable_adaptive_rerank()
                q_err_norm = (
                    np.ones((m_rows,), dtype=np.float32)
                    if self.residual_mu_c
                    else np.linalg.norm(q_sub - self.mu_f32[None, :], axis=1).astype(np.float32)
                )
                if self._identity_doc_ids:
                    rr_i, rr_s, stats = adaptive_dense_fp16_rerank_fast(
                        q_f16,
                        np.ascontiguousarray(cand_vidx, dtype=np.int32),
                        np.ascontiguousarray(slot_s, dtype=np.float32),
                        self.rerank_fp16,
                        self.sigma_u8,
                        self.sigma_scale,
                        q_norm=q_err_norm,
                        use_q_perp=False,
                        k=int(top_k),
                        z=float(rescore_width_z),
                        use_madvise=bool(adaptive_use_madvise),
                        force_adaptive=True,
                        cpu_backend=cpu_backend,
                        max_threads=int(max_threads),
                        return_stats=True,
                    )
                    stats["pooled_across_clusters"] = True
                    stats["r_max"] = int(cand_vidx.shape[1])
                    self._last_adaptive_stats = stats
                    if row_indices is None:
                        out_id[:, :top_k] = rr_i.astype(np.int64, copy=False)
                        out_sc[:, :top_k] = rr_s
                    else:
                        out_id[row_indices, :top_k] = rr_i.astype(np.int64, copy=False)
                        out_sc[row_indices, :top_k] = rr_s
                    return
                rr_s_c, rr_i_c, stats = _adaptive_rerank_custom_ids_batch(
                    q_f16,
                    np.ascontiguousarray(cand_vidx, dtype=np.int32),
                    np.ascontiguousarray(slot_s, dtype=np.float32),
                    self.rerank_fp16,
                    self.sigma_u8,
                    self.sigma_scale,
                    q_err_norm,
                    self.doc_ids_i64,
                    top_k=int(top_k),
                    z=float(rescore_width_z),
                    cpu_backend=cpu_backend,
                    max_threads=int(max_threads),
                )
                self._last_adaptive_stats = stats
                if row_indices is None:
                    out_sc[:, :top_k] = rr_s_c
                    out_id[:, :top_k] = rr_i_c
                else:
                    out_sc[row_indices, :top_k] = rr_s_c
                    out_id[row_indices, :top_k] = rr_i_c
                return
            if self._identity_doc_ids:
                rr_i, rr_s = rerank_dense_fp16_candidates_fast(
                    q_f16,
                    self.rerank_fp16,
                    cand_vidx,
                    k=int(top_k),
                    cpu_backend=cpu_backend,
                    max_threads=int(max_threads),
                )
                if row_indices is None:
                    out_id[:, :top_k] = rr_i.astype(np.int64, copy=False)
                    out_sc[:, :top_k] = rr_s
                else:
                    out_id[row_indices, :top_k] = rr_i.astype(np.int64, copy=False)
                    out_sc[row_indices, :top_k] = rr_s
                return

            slot_s = rerank_dense_fp16_candidates_fast(
                q_f16,
                self.rerank_fp16,
                cand_vidx,
                k=None,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
            )
        top_id, top_sc = exact_topk_rows(
            slot_s, self.slot_doc_ids[safe_slots], int(top_k), valid=valid_mask, id_dtype=np.int64
        )
        dst = slice(None) if row_indices is None else row_indices
        out_sc[dst, :top_k] = top_sc
        out_id[dst, :top_k] = top_id

    def search(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        nprobe: int | Literal["auto"] = 8,
        rerank_k: int | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        cpu_backend: CpuBackendMode = "auto",
        *,
        max_threads: int | None = None,
        query_vector_space: str | None = None,
        use_metal: bool | Literal["auto"] | None = False,
        rerank_on_cpu: bool | Literal["auto"] = "auto",
        rescore_width_z: float | None = None,
        adaptive_use_madvise: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sublinear IVF-FastScan Dense search returning `(scores, doc_ids)`.

        Supports `nprobe='auto'` (`ceil(1.3 * log10(max(k, 10)) * sqrt(nlist))`, clamped `[1, nlist]`)
        and opt-in cross-shard Stage-2 `fs-gwr8` adaptive rerank pooling via `rescore_width_z`.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if isinstance(nprobe, str):
            if nprobe != "auto":
                raise ValueError(f"nprobe must be a positive int or 'auto', got {nprobe!r}")
            resolved_nprobe = compute_auto_nprobe(self.nlist, top_k) if self.nlist > 0 else 1
        else:
            if isinstance(nprobe, (bool, np.bool_)) or not isinstance(nprobe, (int, np.integer)) or int(nprobe) <= 0:
                raise ValueError(f"nprobe must be a positive int or 'auto', got {nprobe!r}")
            resolved_nprobe = int(nprobe)
        if rescore_width_z is not None:
            from fast_search.codecs.adaptive_rescore import validate_rescore_width_z  # noqa: PLC0415

            z_opt = validate_rescore_width_z(rescore_width_z)
        else:
            z_opt = None
        if use_metal is not False and z_opt is None:
            from fast_search.backends.ivf_metal import search_ivfpq4d_metal  # noqa: PLC0415

            metal_res = search_ivfpq4d_metal(
                self,
                queries,
                top_k=top_k,
                nprobe=resolved_nprobe,
                rerank_k=rerank_k,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                query_vector_space=query_vector_space,
                force_metal=(use_metal is True),
                rerank_on_cpu=rerank_on_cpu,
                _fallback_cpu=False,
            )
            if metal_res is not None:
                return metal_res
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="IVFPQ4DIndex.search",
        )
        q_arr = np.asarray(queries, dtype=np.float32)
        was_1d = q_arr.ndim == 1
        if was_1d:
            q_arr = q_arr[None, :]
        if q_arr.ndim != 2 or int(q_arr.shape[1]) != self.dim:
            raise ValueError(f"Expected queries shape [Q, {self.dim}] or [{self.dim}], got {q_arr.shape}")

        q_n = int(q_arr.shape[0])
        n_vecs = self.num_vectors
        allow_bitset, allowed_vidx = _resolve_custom_allow_filter(
            allow_ids, allow_mask, n_vecs, self.doc_ids_i64, self._identity_doc_ids
        )
        if q_n == 0 or n_vecs == 0 or self.nlist == 0:
            es = np.full((q_n, top_k), -1e30, dtype=np.float32)
            ei = np.full((q_n, top_k), -1, dtype=np.int64)
            return (es[0], ei[0]) if was_1d else (es, ei)

        if allow_bitset is not None:
            assert allowed_vidx is not None
            if allowed_vidx.size == 0:
                es = np.full((q_n, top_k), -1e30, dtype=np.float32)
                ei = np.full((q_n, top_k), -1, dtype=np.int64)
                return (es[0], ei[0]) if was_1d else (es, ei)

        eff_thr_cfg = self.max_threads if max_threads is None else int(max_threads)
        eff_nprobe = min(resolved_nprobe, self.nlist)
        if self.rerank_fp16 is not None:
            eff_rerank_k = max(int(top_k) * 4, 64) if rerank_k is None else max(0, int(rerank_k))
        else:
            eff_rerank_k = 0
        if z_opt is not None and self.rerank_fp16 is not None and eff_rerank_k > 0 and self.sigma_u8 is None:
            # Pre-compute once on caller thread before any ThreadPoolExecutor worker dispatch (P1-2).
            self.enable_adaptive_rerank()
        stage1_k = max(int(top_k), eff_rerank_k)
        polish_extra = 48 if (self.rerank_fp16 is not None or rerank_k is None) else max(48, int(rerank_k))

        if not bool(np.isfinite(q_arr).all()):
            out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
            out_id = np.full((q_n, top_k), -1, dtype=np.int64)
            valid_q = np.flatnonzero(np.all(np.isfinite(q_arr), axis=1))
            if valid_q.size > 0:
                v_sc, v_id = self.search(
                    q_arr[valid_q],
                    top_k=top_k,
                    nprobe=nprobe,
                    rerank_k=rerank_k,
                    allow_ids=allow_ids,
                    allow_mask=allow_mask,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                    query_vector_space=query_vector_space,
                    rescore_width_z=rescore_width_z,
                    adaptive_use_madvise=adaptive_use_madvise,
                )
                out_sc[valid_q] = v_sc
                out_id[valid_q] = v_id
            return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        q_norm = l2_normalize_f32(q_arr)

        # Direct native NEON/AVX2 FP16 crossover for selective filters BEFORE FWHT & coarse SGEMM (fs-0ryj)!
        if allow_bitset is not None and self.rerank_fp16 is not None and eff_rerank_k > 0:
            assert allowed_vidx is not None
            n_allowed = int(allowed_vidx.size)
            direct_fp16_cap = max(int(eff_rerank_k), _DIRECT_FP16_CROSSOVER_CAP)
            if n_allowed <= direct_fp16_cap:
                sc_d, id_d = self._score_allowed_direct_fp16(
                    q_norm,
                    allowed_vidx,
                    top_k=int(top_k),
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr_cfg,
                )
                return (sc_d[0], id_d[0]) if was_1d else (sc_d, id_d)

        if self.residual_mu_c:
            q_rot = np.ascontiguousarray(fwht128x2(q_norm, self._r1_f32, self._r2_f32), dtype=np.float32)
            q_const = np.zeros((q_n,), dtype=np.float32)
        else:
            q_rot, q_const = _prepare_pq4d_queries_cpu(q_norm, self.mu_f32, self._r1_f32, self._r2_f32)

        out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
        out_id = np.full((q_n, top_k), -1, dtype=np.int64)
        total_slots = int(self.slot_doc_ids.shape[0])
        b_offs = self.list_block_offsets

        # Full-scan zero-copy fast path when nprobe == nlist, unfiltered, identity doc_ids, and legacy global-mean non-SOAR
        if (
            eff_nprobe >= self.nlist
            and allow_bitset is None
            and self._identity_doc_ids
            and not self.residual_mu_c
            and not self._soar_enabled
        ):
            k_req = min(stage1_k, total_slots)
            slot_i, slot_s = pq4d_c16_topk_dense_fastscan(
                q_rot,
                q_const,
                self.codebook_f32,
                self.packed_blocks,
                self.slot_scale_bias_f16,
                num_vectors=total_slots,
                k=k_req,
                polish_extra=polish_extra,
                cpu_backend=cpu_backend,
                max_threads=eff_thr_cfg,
            )
            self._finalize_slot_candidates_batch(
                q_norm,
                slot_i,
                slot_s,
                out_sc,
                out_id,
                top_k=int(top_k),
                eff_rerank_k=eff_rerank_k,
                cpu_backend=cpu_backend,
                max_threads=eff_thr_cfg,
                rescore_width_z=z_opt,
                adaptive_use_madvise=adaptive_use_madvise,
            )
            return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        slot_bitset_shared: np.ndarray | None = None
        list_biases: np.ndarray | None = None
        q_dot_c_full: np.ndarray | None = None

        if allow_bitset is not None:
            assert allowed_vidx is not None
            n_allowed = int(allowed_vidx.size)
            list_blocks = np.diff(b_offs).astype(np.int32)

            # Per-list bitset popcnt empty-list skipping + cardinality-aware list planner (fs-0ryj)
            if not self._soar_enabled:
                slot_bitset_shared = pack_allow_bitset(self.vec_to_slot[allowed_vidx], total_slots)
                list_pop, total_active_blocks = _compute_list_popcnt(slot_bitset_shared, b_offs)
            else:
                cnt_res = (
                    ivf_count_allowed_per_list_fast(
                        allow_bitset,
                        self.slot_vec_idx,
                        b_offs,
                        self.list_sizes,
                        cpu_backend=cpu_backend,
                    )
                    if cpu_backend != "numpy"
                    else None
                )
                if cnt_res is not None:
                    list_pop, list_act_blks = cnt_res
                    total_active_blocks = int(np.sum(list_act_blks))
                else:
                    sv_2d = self.slot_vec_idx.reshape(self.total_blocks, 32)
                    safe_u64 = np.maximum(sv_2d, 0).astype(np.uint64)
                    lane_ok = (sv_2d >= 0) & (
                        ((allow_bitset[safe_u64 >> np.uint64(6)] >> (safe_u64 & np.uint64(63))) & np.uint64(1))
                        != 0
                    )
                    blk_pop = np.sum(lane_ok, axis=1, dtype=np.int32)
                    total_active_blocks = int(np.count_nonzero(blk_pop))
                    csum = np.empty((self.total_blocks + 1,), dtype=np.int32)
                    csum[0] = 0
                    np.cumsum(blk_pop, out=csum[1:])
                    list_pop = (csum[b_offs[1:]] - csum[b_offs[:-1]]).astype(np.int32, copy=False)

            ne_idx = np.flatnonzero(list_pop > 0).astype(np.int32)
            n_ne = int(ne_idx.size)
            if n_ne == 0:
                return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

            if n_ne == self.nlist:
                coarse_sims_ne = q_norm @ self.centroids_f32.T
            else:
                coarse_sims_ne = q_norm @ self.centroids_f32[ne_idx].T

            ne_pop = list_pop[ne_idx]
            total_ne_pop = int(np.sum(ne_pop))
            ne_blks = list_blocks[ne_idx]
            avg_probed = (n_vecs * eff_nprobe) // max(1, self.nlist)
            target_allowed = max(avg_probed, stage1_k * 12, int(top_k) * 16)
            eff_target = max(1, min(int(math.ceil(total_ne_pop * 0.95)), target_allowed))

            ord_ne = np.argsort(-coarse_sims_ne, axis=1, kind="stable")
            cum_pop = np.cumsum(ne_pop[ord_ne], axis=1)
            hit_t = cum_pop >= eff_target
            need_idx = np.where(hit_t[:, -1], np.argmax(hit_t, axis=1) + 1, n_ne)
            cov98 = max(1, min(total_ne_pop, int(math.ceil(total_ne_pop * 0.98))))
            hit98 = cum_pop >= cov98
            idx98 = np.where(hit98[:, -1], np.argmax(hit98, axis=1) + 1, n_ne)
            # When a filter concentrates into a subset of lists (n_ne < nlist), out-of-cone queries
            # see noisier boundary centroid ranks; widen probe allowance up to 2x eff_nprobe (capped by n_ne)
            # while still skipping 100% of empty lists.
            skew_mult = 1.0 if n_ne == self.nlist else min(2.0, float(self.nlist) / float(max(1, n_ne)))
            skew_min = min(n_ne, int(math.ceil(float(eff_nprobe) * skew_mult)))
            min_lists = np.minimum(skew_min, idx98)
            q_probe_k = np.maximum(need_idx, min_lists)

            cum_blks = np.cumsum(ne_blks[ord_ne], axis=1)
            q_blks = cum_blks[np.arange(q_n), q_probe_k - 1]

            if (not self.residual_mu_c and not self._soar_enabled) and (
                n_allowed <= max(int(top_k) * 8, 512)
                or float(np.mean(q_blks)) >= 0.85 * float(max(1, self.total_blocks))
            ):
                sc_d, id_d = self._score_allowed_direct(
                    q_norm,
                    q_rot,
                    q_const,
                    allowed_vidx,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr_cfg,
                    polish_extra=polish_extra,
                    slot_bitset=slot_bitset_shared,
                    allow_bitset=allow_bitset,
                )
                return (sc_d[0], id_d[0]) if was_1d else (sc_d, id_d)

            max_p = int(np.max(q_probe_k))
            probed_all = np.full((q_n, max_p), -1, dtype=np.int32)
            top_ord = ord_ne[:, :max_p]
            keep_p = np.arange(max_p, dtype=np.int32)[None, :] < q_probe_k[:, None]
            probed_all[keep_p] = ne_idx[top_ord[keep_p]]

            if self.residual_mu_c:
                assert self.mu_c_norms_f32 is not None
                if self.radial_comp:
                    if n_ne == self.nlist:
                        q_dot_c_full = np.ascontiguousarray(coarse_sims_ne, dtype=np.float32)
                    else:
                        q_dot_c_full = np.zeros((q_n, self.nlist), dtype=np.float32)
                        q_dot_c_full[:, ne_idx] = coarse_sims_ne
                elif n_ne == self.nlist:
                    list_biases = np.ascontiguousarray(
                        coarse_sims_ne * self.mu_c_norms_f32[None, :], dtype=np.float32
                    )
                else:
                    list_biases = np.zeros((q_n, self.nlist), dtype=np.float32)
                    list_biases[:, ne_idx] = coarse_sims_ne * self.mu_c_norms_f32[ne_idx][None, :]
        else:
            # Unfiltered coarse centroid scoring (1 batched BLAS SGEMM for all Q queries!)
            coarse_sims = np.ascontiguousarray(q_norm @ self.centroids_f32.T, dtype=np.float32)
            if eff_nprobe < self.nlist:
                probed_all = np.ascontiguousarray(
                    np.argpartition(-coarse_sims, eff_nprobe - 1, axis=1)[:, :eff_nprobe],
                    dtype=np.int32,
                )
            else:
                probed_all = np.ascontiguousarray(
                    np.broadcast_to(np.arange(self.nlist, dtype=np.int32)[None, :], (q_n, self.nlist)).copy(),
                    dtype=np.int32,
                )
            if self.residual_mu_c:
                assert self.mu_c_norms_f32 is not None
                if self.radial_comp:
                    q_dot_c_full = coarse_sims
                else:
                    # Zero-SGEMM collinear identity: <q, mu_c[c]> == ||mu_c[c]|| * <q, c_unit[c]>!
                    list_biases = np.ascontiguousarray(
                        coarse_sims * self.mu_c_norms_f32[None, :], dtype=np.float32
                    )

        # SOAR spilling, per-list collinear mu_c residual, or custom non-identity doc_id path
        # (native C++17 with exact (-score, doc_id) heap ties + pure-NumPy fallback)
        if self.residual_mu_c or self._soar_enabled or not self._identity_doc_ids:
            k_req_soar = (
                min(stage1_k, n_vecs)
                if allow_bitset is None
                else min(stage1_k, int(allowed_vidx.size))  # type: ignore[union-attr]
            )
            native_res = None
            if cpu_backend != "numpy":
                native_res = ivf_soar_batch_topk_fast(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    self.packed_blocks,
                    self.slot_scale_bias_f16,
                    probed_all,
                    b_offs,
                    list_biases_f32=list_biases,
                    q_dot_c_f32=q_dot_c_full if self.radial_comp else None,
                    mu_c_norms_f32=self.mu_c_norms_f32 if self.radial_comp else None,
                    list_sizes=self.list_sizes if self.radial_comp else None,
                    radial_comp=self.radial_comp,
                    block_to_list=self.block_to_list,
                    slot_vec_idx=self.slot_vec_idx,
                    slot_doc_ids=self.slot_doc_ids,
                    allow_vidx_bitset=allow_bitset,
                    top_k=max(1, k_req_soar),
                    polish_extra=polish_extra,
                    dedup_vidx=self._soar_enabled,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr_cfg,
                )
            if native_res is not None:
                cand_vidx, cand_sc = native_res
            else:
                cand_vidx, cand_sc = self._search_soar_or_muc_numpy(
                    q_norm,
                    q_rot,
                    q_const,
                    probed_all,
                    list_biases,
                    stage1_k=max(1, k_req_soar),
                    allow_bitset=allow_bitset,
                    coarse_sims=q_dot_c_full,
                )

            if allow_bitset is None:
                self._finalize_vidx_candidates_batch(
                    q_norm,
                    cand_vidx,
                    cand_sc,
                    out_sc,
                    out_id,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr_cfg,
                    rescore_width_z=z_opt,
                    adaptive_use_madvise=adaptive_use_madvise,
                )
                return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

            assert allowed_vidx is not None
            target_k = min(int(top_k), int(allowed_vidx.size))
            valid_counts = np.sum(cand_vidx >= 0, axis=1)
            need_fb = valid_counts < target_k
            ok_rows = np.flatnonzero(~need_fb)
            if ok_rows.size > 0:
                self._finalize_vidx_candidates_batch(
                    q_norm,
                    cand_vidx[ok_rows],
                    cand_sc[ok_rows],
                    out_sc,
                    out_id,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr_cfg,
                    row_indices=ok_rows,
                    rescore_width_z=z_opt,
                    adaptive_use_madvise=adaptive_use_madvise,
                )
            fb_rows = np.flatnonzero(need_fb)
            if fb_rows.size > 0:
                fb_sc, fb_id = self._score_allowed_direct(
                    q_norm[fb_rows],
                    q_rot[fb_rows],
                    q_const[fb_rows],
                    allowed_vidx,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr_cfg,
                    polish_extra=polish_extra,
                    allow_bitset=allow_bitset,
                )
                out_sc[fb_rows] = fb_sc
                out_id[fb_rows] = fb_id
            return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        slot_vidx_2d = self.slot_vec_idx.reshape(self.total_blocks, 32)
        slot_doc_2d = self.slot_doc_ids.reshape(self.total_blocks, 32)
        slot_sb_3d = self.slot_scale_bias_f16.reshape(self.total_blocks, 32, 2)

        # Feature-detect Wave 1 C++ block_ids & allow_bitset fast-paths
        pq_block_fn = getattr(_cpu_kernels, "pq4d_c16_search_topk_fastscan", None)
        if not _fn_accepts_kwarg(pq_block_fn, "block_ids"):
            pq_block_fn = pq4d_c16_topk_dense_fastscan
        has_cpp_block_ids = _fn_accepts_kwarg(pq_block_fn, "block_ids") and allow_bitset is None
        has_cpp_filtered_block_ids = (
            allow_bitset is not None
            and cpu_backend != "numpy"
            and _fn_accepts_kwarg(pq_block_fn, "block_ids")
            and _fn_accepts_kwarg(pq_block_fn, "allow_bitset")
        )
        if has_cpp_filtered_block_ids and slot_bitset_shared is None:
            assert allowed_vidx is not None
            slot_bitset_shared = pack_allow_bitset(self.vec_to_slot[allowed_vidx], total_slots)

        # Fast C++ outer-Q parallel IVF-PQ4D FastScan + fused NEON FP16 rerank (zero GIL, zero nested oversubscription, fs-ey7s)
        can_cpp_ivf_batch = (
            cpu_backend != "numpy"
            and pq_block_fn is pq4d_c16_topk_dense_fastscan
            and (
                (allow_bitset is None and has_cpp_block_ids)
                or (allow_bitset is not None and has_cpp_filtered_block_ids and slot_bitset_shared is not None)
            )
        )
        if can_cpp_ivf_batch:
            k_req_batch = (
                min(stage1_k, total_slots)
                if allow_bitset is None
                else min(stage1_k, total_slots, int(allowed_vidx.size))  # type: ignore[union-attr]
            )
            batch_res = pq4d_c16_ivf_batch_topk_fastscan(
                q_rot,
                q_const,
                self.codebook_f32,
                self.packed_blocks,
                probed_all,
                b_offs,
                self.slot_scale_bias_f16,
                num_vectors=total_slots,
                k=max(1, k_req_batch),
                polish_extra=polish_extra,
                allow_bitset=slot_bitset_shared if allow_bitset is not None else None,
                cpu_backend=cpu_backend,
                max_threads=eff_thr_cfg,
            )
            if batch_res is not None:
                slot_i, slot_s = batch_res
                if allow_bitset is None:
                    self._finalize_slot_candidates_batch(
                        q_norm,
                        slot_i,
                        slot_s,
                        out_sc,
                        out_id,
                        top_k=int(top_k),
                        eff_rerank_k=eff_rerank_k,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr_cfg,
                        rescore_width_z=z_opt,
                        adaptive_use_madvise=adaptive_use_madvise,
                    )
                    return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

                assert allowed_vidx is not None
                target_k = min(int(top_k), int(allowed_vidx.size))
                safe_slots = np.maximum(slot_i, 0)
                valid_counts = np.sum((slot_i >= 0) & (self.slot_doc_ids[safe_slots] >= 0), axis=1)
                need_fb = valid_counts < target_k
                ok_rows = np.flatnonzero(~need_fb)
                if ok_rows.size > 0:
                    self._finalize_slot_candidates_batch(
                        q_norm,
                        slot_i[ok_rows],
                        slot_s[ok_rows],
                        out_sc,
                        out_id,
                        top_k=int(top_k),
                        eff_rerank_k=eff_rerank_k,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr_cfg,
                        row_indices=ok_rows,
                        rescore_width_z=z_opt,
                        adaptive_use_madvise=adaptive_use_madvise,
                    )
                fb_rows = np.flatnonzero(need_fb)
                if fb_rows.size > 0:
                    fb_sc, fb_id = self._score_allowed_direct(
                        q_norm[fb_rows],
                        q_rot[fb_rows],
                        q_const[fb_rows],
                        allowed_vidx,
                        top_k=int(top_k),
                        eff_rerank_k=eff_rerank_k,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr_cfg,
                        polish_extra=polish_extra,
                    )
                    out_sc[fb_rows] = fb_sc
                    out_id[fb_rows] = fb_id
                return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

        q_f16_all = (
            np.ascontiguousarray(q_norm.astype(np.float16).astype(np.float32), dtype=np.float32)
            if (self.rerank_fp16 is not None and eff_rerank_k > 0)
            else None
        )

        per_q_evals = np.zeros((q_n,), dtype=np.int32)
        per_q_r_stop = np.zeros((q_n,), dtype=np.int32)
        per_q_r_max = np.zeros((q_n,), dtype=np.int32)
        per_q_adaptive_used = np.zeros((q_n,), dtype=np.bool_)

        def _rerank_one(
            qi: int,
            c_vidx: np.ndarray,
            c_ids: np.ndarray,
            inner_thr: int,
            c_est: np.ndarray | None = None,
        ) -> None:
            assert self.rerank_fp16 is not None and q_f16_all is not None
            if z_opt is not None and c_est is not None and int(c_vidx.size) > int(top_k):
                from fast_search.codecs.adaptive_rescore import adaptive_dense_fp16_rerank_fast  # noqa: PLC0415

                assert self.sigma_u8 is not None
                q_err_norm = (
                    np.ones((1,), dtype=np.float32)
                    if self.residual_mu_c
                    else np.linalg.norm(q_norm[qi : qi + 1] - self.mu_f32[None, :], axis=1).astype(np.float32)
                )
                if self._identity_doc_ids:
                    rr_i, rr_s, stats = adaptive_dense_fp16_rerank_fast(
                        q_f16_all[qi : qi + 1],
                        np.ascontiguousarray(c_vidx, dtype=np.int32)[None, :],
                        np.ascontiguousarray(c_est, dtype=np.float32)[None, :],
                        self.rerank_fp16,
                        self.sigma_u8,
                        self.sigma_scale,
                        q_norm=q_err_norm,
                        use_q_perp=False,
                        k=int(top_k),
                        z=float(z_opt),
                        use_madvise=bool(adaptive_use_madvise),
                        force_adaptive=True,
                        cpu_backend=cpu_backend,
                        max_threads=inner_thr,
                        return_stats=True,
                    )
                    out_id[qi, :top_k] = rr_i[0].astype(np.int64, copy=False)
                    out_sc[qi, :top_k] = rr_s[0]
                else:
                    rr_s_c, rr_i_c, stats = _adaptive_rerank_custom_ids_batch(
                        q_f16_all[qi : qi + 1],
                        np.ascontiguousarray(c_vidx, dtype=np.int32)[None, :],
                        np.ascontiguousarray(c_est, dtype=np.float32)[None, :],
                        self.rerank_fp16,
                        self.sigma_u8,
                        self.sigma_scale,
                        q_err_norm,
                        self.doc_ids_i64,
                        top_k=int(top_k),
                        z=float(z_opt),
                        cpu_backend=cpu_backend,
                        max_threads=inner_thr,
                    )
                    out_sc[qi, :top_k] = rr_s_c[0]
                    out_id[qi, :top_k] = rr_i_c[0]
                ev_arr = np.asarray(stats.get("evals", [0]), dtype=np.int32).reshape(-1)
                rs_arr = np.asarray(stats.get("r_stop", [0]), dtype=np.int32).reshape(-1)
                per_q_evals[qi] = int(ev_arr[0]) if ev_arr.size > 0 else 0
                per_q_r_stop[qi] = int(rs_arr[0]) if rs_arr.size > 0 else 0
                per_q_r_max[qi] = int(c_vidx.size)
                per_q_adaptive_used[qi] = True
                return
            if self._identity_doc_ids:
                rr_i, rr_s = rerank_dense_fp16_candidates_fast(
                    q_f16_all[qi],
                    self.rerank_fp16,
                    c_vidx,
                    k=int(top_k),
                    cpu_backend=cpu_backend,
                    max_threads=inner_thr,
                )
                out_id[qi, :top_k] = rr_i.astype(np.int64, copy=False)
                out_sc[qi, :top_k] = rr_s
                return
            c_sc = rerank_dense_fp16_candidates_fast(
                q_f16_all[qi],
                self.rerank_fp16,
                c_vidx,
                k=None,
                cpu_backend=cpu_backend,
                max_threads=inner_thr,
            )
            take = min(int(top_k), int(c_ids.size))
            order = np.lexsort((c_ids, -c_sc))[:take]
            out_sc[qi, :take] = c_sc[order]
            out_id[qi, :take] = c_ids[order]

        def _run_one_query(qi: int, force_inner_thr: int | None) -> None:
            probed_lists = probed_all[qi]
            ranges: list[tuple[int, int]] = []
            n_pb = 0
            for cid in probed_lists.tolist():
                if cid < 0 or cid >= self.nlist:
                    continue
                b0 = int(b_offs[cid])
                b1 = int(b_offs[cid + 1])
                if b1 > b0:
                    ranges.append((b0, b1))
                    n_pb += b1 - b0
            if n_pb == 0:
                return

            if allow_bitset is None:
                if has_cpp_block_ids:
                    probed_blks = np.concatenate(
                        [np.arange(b0, b1, dtype=np.int32) for b0, b1 in ranges]
                    )
                    sub_slots = int(probed_blks.size) * 32
                    k_req = min(stage1_k, sub_slots)
                    eff_thr = (
                        force_inner_thr
                        if force_inner_thr is not None
                        else (1 if (eff_thr_cfg == 0 and sub_slots <= 8192) else eff_thr_cfg)
                    )
                    loc_i, loc_s = pq_block_fn(
                        q_rot[qi],
                        q_const[qi],
                        self.codebook_f32,
                        self.packed_blocks,
                        self.slot_scale_bias_f16,
                        num_vectors=total_slots,
                        k=k_req,
                        polish_extra=polish_extra,
                        block_ids=probed_blks,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr,
                    )
                    valid = (loc_i >= 0) & (self.slot_doc_ids[np.maximum(loc_i, 0)] >= 0)
                    v_slots = loc_i[valid]
                    if v_slots.size == 0:
                        return
                    c_ids = self.slot_doc_ids[v_slots]
                    c_sc = loc_s[valid]
                    if self.rerank_fp16 is not None and eff_rerank_k > 0:
                        _rerank_one(qi, self.slot_vec_idx[v_slots], c_ids, eff_thr, c_sc)
                        return
                else:
                    # Contiguous list-slice concat (ONLY packed_blocks + scale_bias!) -> 1 C++ FastScan call!
                    if len(ranges) == 1:
                        b0, b1 = ranges[0]
                        sub_pb = self.packed_blocks[b0:b1]
                        sub_sb = self.slot_scale_bias_f16[b0 * 32 : b1 * 32]
                    else:
                        sub_pb = np.concatenate([self.packed_blocks[b0:b1] for b0, b1 in ranges], axis=0)
                        sub_sb = np.concatenate(
                            [self.slot_scale_bias_f16[b0 * 32 : b1 * 32] for b0, b1 in ranges], axis=0
                        )
                    sub_slots = int(sub_sb.shape[0])
                    k_req = min(stage1_k, sub_slots)
                    eff_thr = (
                        force_inner_thr
                        if force_inner_thr is not None
                        else (1 if (eff_thr_cfg == 0 and sub_slots <= 16384) else eff_thr_cfg)
                    )
                    loc_i, loc_s = pq4d_c16_topk_dense_fastscan(
                        q_rot[qi],
                        q_const[qi],
                        self.codebook_f32,
                        sub_pb,
                        sub_sb,
                        num_vectors=sub_slots,
                        k=k_req,
                        polish_extra=polish_extra,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr,
                    )
                    pos_mask = loc_i >= 0
                    loc_pos = loc_i[pos_mask]
                    if loc_pos.size == 0:
                        return
                    glob_slots = _map_local_slots_to_global(loc_pos, ranges)
                    non_pad = self.slot_doc_ids[glob_slots] >= 0
                    v_slots = glob_slots[non_pad]
                    if v_slots.size == 0:
                        return
                    c_ids = self.slot_doc_ids[v_slots]
                    c_sc = loc_s[pos_mask][non_pad]
                    if self.rerank_fp16 is not None and eff_rerank_k > 0:
                        _rerank_one(qi, self.slot_vec_idx[v_slots], c_ids, eff_thr, c_sc)
                        return

                take = min(int(top_k), int(c_ids.size))
                order = np.lexsort((c_ids, -c_sc))[:take]
                out_sc[qi, :take] = c_sc[order]
                out_id[qi, :take] = c_ids[order]
                return

            # Zero-copy C++ in-scan bitset + block_ids fast-path (no packed_blocks/scale_bias copy!)
            assert allowed_vidx is not None
            probed_blks = np.concatenate(
                [np.arange(b0, b1, dtype=np.int32) for b0, b1 in ranges]
            )
            target_k = min(int(top_k), int(allowed_vidx.size))
            fb_thr = force_inner_thr if force_inner_thr is not None else eff_thr_cfg
            if has_cpp_filtered_block_ids and slot_bitset_shared is not None:
                sub_slots = int(probed_blks.size) * 32
                k_req = min(stage1_k, sub_slots, int(allowed_vidx.size))
                eff_thr = (
                    force_inner_thr
                    if force_inner_thr is not None
                    else (1 if (eff_thr_cfg == 0 and sub_slots <= 8192) else eff_thr_cfg)
                )
                loc_i, loc_s = pq_block_fn(
                    q_rot[qi],
                    q_const[qi],
                    self.codebook_f32,
                    self.packed_blocks,
                    self.slot_scale_bias_f16,
                    num_vectors=total_slots,
                    k=k_req,
                    polish_extra=polish_extra,
                    allow_bitset=slot_bitset_shared,
                    block_ids=probed_blks,
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr,
                )
                valid = (loc_i >= 0) & (self.slot_doc_ids[np.maximum(loc_i, 0)] >= 0)
                v_slots = loc_i[valid]
                if int(v_slots.size) < target_k:
                    fb_sc, fb_id = self._score_allowed_direct(
                        q_norm[qi : qi + 1],
                        q_rot[qi : qi + 1],
                        q_const[qi : qi + 1],
                        allowed_vidx,
                        top_k=int(top_k),
                        eff_rerank_k=eff_rerank_k,
                        cpu_backend=cpu_backend,
                        max_threads=fb_thr,
                        polish_extra=polish_extra,
                    )
                    out_sc[qi] = fb_sc[0]
                    out_id[qi] = fb_id[0]
                    return
                c_ids = self.slot_doc_ids[v_slots]
                c_sc = loc_s[valid]
                if self.rerank_fp16 is not None and eff_rerank_k > 0:
                    _rerank_one(qi, self.slot_vec_idx[v_slots], c_ids, eff_thr, c_sc)
                    return
                take = min(int(top_k), int(c_ids.size))
                order = np.lexsort((c_ids, -c_sc))[:take]
                out_sc[qi, :take] = c_sc[order]
                out_id[qi, :take] = c_ids[order]
                return

            # Fallback pure-NumPy in-scan bitset filter with 32-doc block-skipping
            blk_vidx = slot_vidx_2d[probed_blks]
            safe_u64 = np.maximum(blk_vidx, 0).astype(np.uint64)
            lane_ok = (blk_vidx >= 0) & (
                ((allow_bitset[safe_u64 >> np.uint64(6)] >> (safe_u64 & np.uint64(63))) & np.uint64(1))
                != 0
            )
            keep_blk = np.any(lane_ok, axis=1)
            surv_blks = probed_blks[keep_blk]
            surv_ok = lane_ok[keep_blk]
            n_allowed_here = int(np.sum(surv_ok))

            # Adversarial filter safety: if probed lists contain fewer than min(top_k, n_allowed), backfill directly!
            if n_allowed_here < target_k:
                fb_sc, fb_id = self._score_allowed_direct(
                    q_norm[qi : qi + 1],
                    q_rot[qi : qi + 1],
                    q_const[qi : qi + 1],
                    allowed_vidx,
                    top_k=int(top_k),
                    eff_rerank_k=eff_rerank_k,
                    cpu_backend=cpu_backend,
                    max_threads=fb_thr,
                    polish_extra=polish_extra,
                )
                out_sc[qi] = fb_sc[0]
                out_id[qi] = fb_id[0]
                return

            sub_pb = np.ascontiguousarray(self.packed_blocks[surv_blks], dtype=np.uint8)
            sub_sb = slot_sb_3d[surv_blks].copy()
            sub_doc = slot_doc_2d[surv_blks].copy()
            sub_vidx = slot_vidx_2d[surv_blks].copy()
            disallowed_lanes = ~surv_ok
            sub_sb[disallowed_lanes, 0] = np.float16(0.0)
            sub_sb[disallowed_lanes, 1] = _PAD_BIAS_F16
            sub_doc[disallowed_lanes] = -1
            sub_vidx[disallowed_lanes] = -1

            sub_slots = int(surv_blks.size) * 32
            sub_sb_flat = sub_sb.reshape(sub_slots, 2)
            sub_doc_flat = sub_doc.reshape(sub_slots)
            sub_vidx_flat = sub_vidx.reshape(sub_slots)

            k_req = min(stage1_k, n_allowed_here)
            eff_thr = (
                force_inner_thr
                if force_inner_thr is not None
                else (1 if (eff_thr_cfg == 0 and sub_slots <= 8192) else eff_thr_cfg)
            )
            loc_i, loc_s = pq4d_c16_topk_dense_fastscan(
                q_rot[qi],
                q_const[qi],
                self.codebook_f32,
                sub_pb,
                sub_sb_flat,
                num_vectors=sub_slots,
                k=k_req,
                polish_extra=polish_extra,
                cpu_backend=cpu_backend,
                max_threads=eff_thr,
            )
            valid = (loc_i >= 0) & (sub_doc_flat[np.maximum(loc_i, 0)] >= 0)
            v_loc = loc_i[valid]
            if v_loc.size == 0:
                return
            c_ids = sub_doc_flat[v_loc]
            c_sc = loc_s[valid]
            if self.rerank_fp16 is not None and eff_rerank_k > 0:
                _rerank_one(qi, sub_vidx_flat[v_loc], c_ids, eff_thr, c_sc)
                return
            take = min(int(top_k), int(c_ids.size))
            order = np.lexsort((c_ids, -c_sc))[:take]
            out_sc[qi, :take] = c_sc[order]
            out_id[qi, :take] = c_ids[order]

        n_outer = _resolve_ivf_outer_workers(eff_thr_cfg, q_n)
        if n_outer > 1:
            pool = _get_ivf_thread_pool(n_outer)

            def _run_slice(q0: int, q1: int) -> None:
                for qi in range(q0, q1):
                    _run_one_query(qi, 1)

            futs = []
            for tid in range(n_outer):
                q0 = (tid * q_n) // n_outer
                q1 = ((tid + 1) * q_n) // n_outer
                if q0 < q1:
                    futs.append(pool.submit(_run_slice, q0, q1))
            for fut in futs:
                fut.result()
        else:
            for qi in range(q_n):
                _run_one_query(qi, None)

        if bool(np.any(per_q_adaptive_used)):
            self._last_adaptive_stats = {
                "used_adaptive": True,
                "evals": per_q_evals,
                "r_stop": per_q_r_stop,
                "evals_mean": float(np.mean(per_q_evals)),
                "r_stop_mean": float(np.mean(per_q_r_stop)),
                "r_max": int(np.max(per_q_r_max)),
                "pooled_across_clusters": True,
            }

        return (out_sc[0], out_id[0]) if was_1d else (out_sc, out_id)

    def save_mmap(self, dir_path: Path | str) -> Path:
        """Persist `IVFPQ4DIndex` as 64-byte-aligned binary shards + JSON manifest for zero-copy `mmap`."""
        out_dir = Path(dir_path).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        shard_items: list[tuple[str, np.ndarray]] = [
            ("centroids_f32", self.centroids_f32),
            ("mu_f32", self.mu_f32),
            ("codebook_f32", self.codebook_f32),
            ("packed_blocks", self.packed_blocks),
            ("list_block_offsets", self.list_block_offsets),
            ("list_sizes", self.list_sizes),
            ("slot_doc_ids", self.slot_doc_ids),
            ("slot_vec_idx", self.slot_vec_idx),
            ("slot_scale_bias_f16", self.slot_scale_bias_f16),
            ("vec_to_slot", self.vec_to_slot),
            ("doc_ids_i64", self.doc_ids_i64),
        ]
        if self.mu_c_norms_f32 is not None:
            shard_items.append(("mu_c_norms_f32", self.mu_c_norms_f32))
        if self.block_to_list is not None:
            shard_items.append(("block_to_list", self.block_to_list))
        if self.sigma_u8 is not None:
            shard_items.append(("sigma_u8", self.sigma_u8))

        sections, total_bytes = _write_aligned_shard(
            out_dir,
            _IVF_PQ4D_MAGIC,
            shard_items,
            filename="index.bin",
        )

        rerank_sections: dict[str, dict[str, Any]] | None = None
        rerank_path = out_dir / "rerank.f16"
        if self.rerank_fp16 is not None:
            rerank_sections, _ = _write_aligned_shard(
                out_dir,
                _IVF_PQ4D_MAGIC,
                [("rerank_fp16", self.rerank_fp16)],
                filename="rerank.f16",
            )
        elif rerank_path.exists() and not rerank_path.is_symlink():
            rerank_path.unlink(missing_ok=True)

        manifest: dict[str, Any] = {
            "schemaVersion": _IVF_SCHEMA_VERSION,
            "format": "ivf_pq4d_mmap_v1",
            "alignment": _IVF_ALIGN,
            "totalBytes": int(total_bytes),
            "dim": int(self.dim),
            "nlist": int(self.nlist),
            "defaultNlist": int(self.default_nlist),
            "numVectors": int(self.num_vectors),
            "totalBlocks": int(self.total_blocks),
            "fwhtSeed": int(self.fwht_seed),
            "vectorSpace": self.vector_space,
            "identityDocIds": bool(self._identity_doc_ids),
            "sections": sections,
            "rerankSections": rerank_sections,
        }
        if self.residual_mu_c:
            manifest["residualMuC"] = True
        if self.radial_comp:
            manifest["radialComp"] = True
        if self.soar_lambda > 0.0:
            manifest["soarLambda"] = float(self.soar_lambda)
        if self.soar_spill_frac > 0.0:
            manifest["soarSpillFrac"] = float(self.soar_spill_frac)
        if self._soar_enabled:
            manifest["soarEnabled"] = True
        if self._list_slack_blocks > 0:
            manifest["listSlackBlocks"] = int(self._list_slack_blocks)
        if self.sigma_u8 is not None:
            manifest["sigmaScale"] = float(self.sigma_scale)
        raw_manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest_path = out_dir / "manifest.json"
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest.json.", suffix=".tmp", dir=str(out_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_bytes(raw_manifest)
            os.replace(tmp_path, manifest_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out_dir

    @classmethod
    def load_mmap(
        cls,
        dir_path: Path | str,
        *,
        load_rerank: bool = True,
        madvise: bool = True,
        willneed: bool = False,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> IVFPQ4DIndex:
        """Open a 64-byte-aligned `IVFPQ4DIndex` via read-only zero-copy `mmap` (`madvise`)."""
        base = Path(dir_path).expanduser()
        if base.is_symlink():
            raise ValueError(f"IVFPQ4DIndex mmap directory must not be a symlink: {dir_path}")
        resolved_dir = base.resolve(strict=True)
        if not resolved_dir.is_dir():
            raise ValueError(f"IVFPQ4DIndex mmap path is not a directory: {resolved_dir}")

        manifest_path = resolved_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"Missing or invalid manifest.json in {resolved_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schemaVersion") != _IVF_SCHEMA_VERSION
            or manifest.get("format") != "ivf_pq4d_mmap_v1"
        ):
            raise ValueError(f"Unsupported IVFPQ4DIndex manifest in {manifest_path}")

        file_obj, mm, views = _open_aligned_shard(
            resolved_dir / "index.bin",
            _IVF_PQ4D_MAGIC,
            manifest["sections"],
            madvise=madvise,
            advice_names=("MADV_SEQUENTIAL", "MADV_WILLNEED") if willneed else ("MADV_RANDOM",),
        )
        rr_file: Any | None = None
        rr_mm: mmap.mmap | None = None
        rr_views: dict[str, np.ndarray] | None = None
        rr_view: np.ndarray | None = None
        mu_c_norms_view: np.ndarray | None = None
        b2l_view: np.ndarray | None = None
        sigma_u8_view: np.ndarray | None = None
        obj: IVFPQ4DIndex | None = None
        try:
            rr_secs = manifest.get("rerankSections")
            if load_rerank and isinstance(rr_secs, dict):
                rr_file, rr_mm, rr_views = _open_aligned_shard(
                    resolved_dir / "rerank.f16",
                    _IVF_PQ4D_MAGIC,
                    rr_secs,
                    madvise=madvise,
                    advice_names=("MADV_RANDOM",),
                )
                rr_view = rr_views.get("rerank_fp16")

            mu_c_norms_view = views.get("mu_c_norms_f32")
            b2l_view = views.get("block_to_list")
            sigma_u8_view = views.get("sigma_u8")
            res_mu_c = bool(manifest.get("residualMuC", mu_c_norms_view is not None))
            rad_comp = bool(manifest.get("radialComp", False))
            soar_lam = float(manifest.get("soarLambda", 0.0))
            soar_sf = float(manifest.get("soarSpillFrac", 0.0))
            soar_en = bool(manifest.get("soarEnabled", soar_sf > 0.0 and int(manifest["nlist"]) > 1))
            slack_blks = int(manifest.get("listSlackBlocks", 0))
            sig_scale = float(manifest.get("sigmaScale", 0.0))

            obj = cls(
                dim=int(manifest["dim"]),
                nlist=int(manifest["nlist"]),
                default_nlist=int(manifest.get("defaultNlist", max(1, int(manifest["nlist"])))),
                fwht_seed=int(manifest["fwhtSeed"]),
                centroids_f32=views["centroids_f32"],
                mu_f32=views["mu_f32"],
                mu_c_norms_f32=mu_c_norms_view,
                block_to_list=b2l_view,
                residual_mu_c=res_mu_c,
                radial_comp=rad_comp,
                soar_lambda=soar_lam,
                soar_spill_frac=soar_sf,
                soar_enabled=soar_en,
                list_slack_blocks=slack_blks,
                sigma_u8=sigma_u8_view,
                sigma_scale=sig_scale,
                codebook_f32=views["codebook_f32"],
                packed_blocks=views["packed_blocks"],
                list_block_offsets=views["list_block_offsets"],
                list_sizes=views["list_sizes"],
                slot_doc_ids=views["slot_doc_ids"],
                slot_vec_idx=views["slot_vec_idx"],
                slot_scale_bias_f16=views["slot_scale_bias_f16"],
                vec_to_slot=views["vec_to_slot"],
                doc_ids_i64=views["doc_ids_i64"],
                rerank_fp16=rr_view,
                vector_space=manifest.get("vectorSpace"),
                identity_doc_ids=bool(manifest.get("identityDocIds", True)),
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            obj._mmap_handle = mm
            obj._mmap_file = file_obj
            obj._rerank_mmap_handle = rr_mm
            obj._rerank_mmap_file = rr_file
            return obj
        except BaseException:
            views.clear()
            if rr_views is not None:
                rr_views.clear()
            rr_view = None
            mu_c_norms_view = None
            b2l_view = None
            sigma_u8_view = None
            if obj is not None:
                obj.close()
            close_handles(rr_mm, rr_file, mm, file_obj)
            raise


# ---------------------------------------------------------------------------
# 2. Sublinear Multi-Vector ColBERT IVF + MaxSim (`IVFMaxSimIndex`)
# ---------------------------------------------------------------------------


def _normalize_multivector_input(
    vecs: np.ndarray | Sequence[np.ndarray],
    doc_offsets: np.ndarray | Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize `(vecs, doc_offsets)` or `list[doc_tokens]` into `(flat_f32 [N_toks, D], offs_i32 [N_docs+1])`."""
    if isinstance(vecs, np.ndarray):
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vecs must be 2D [N_toks, D] when passed as ndarray, got shape {arr.shape}")
        n_toks = int(arr.shape[0])
        if doc_offsets is None:
            return arr, np.arange(n_toks + 1, dtype=np.int32)
        offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        if (
            offs.ndim != 1
            or offs.size < 1
            or int(offs[0]) != 0
            or int(offs[-1]) != n_toks
            or bool(np.any(np.diff(offs) < 0))
        ):
            raise ValueError(f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N_toks={n_toks}")
        return arr, offs

    if doc_offsets is not None:
        arr = np.asarray(vecs, dtype=np.float32)
        return _normalize_multivector_input(arr, doc_offsets)

    doc_mats = [np.asarray(m, dtype=np.float32) for m in vecs]
    if not doc_mats:
        raise ValueError("Cannot infer embedding dim from an empty list of docs; pass an ndarray of shape (0, D)")
    dim: int | None = None
    offs_list = [0]
    norm_mats: list[np.ndarray] = []
    for m in doc_mats:
        if m.ndim == 1:
            m = m[None, :]
        if m.ndim != 2:
            raise ValueError(f"Each document token matrix must be 2D [T_d, D], got shape {m.shape}")
        if dim is None:
            dim = int(m.shape[1])
        elif int(m.shape[1]) != dim:
            raise ValueError(f"Inconsistent token dim {m.shape[1]} != {dim}")
        offs_list.append(offs_list[-1] + int(m.shape[0]))
        if m.shape[0] > 0:
            norm_mats.append(m)
    assert dim is not None
    flat = np.concatenate(norm_mats, axis=0) if norm_mats else np.empty((0, dim), dtype=np.float32)
    return np.ascontiguousarray(flat, dtype=np.float32), np.asarray(offs_list, dtype=np.int32)


def _build_token_centroid_postings(
    tok_centroids: np.ndarray,
    doc_offsets: np.ndarray,
    nlist: int,
    *,
    doc_id_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR inverted lists mapping each token centroid `c in [0, nlist)` -> sorted unique doc indices."""
    n_docs = max(0, int(doc_offsets.size) - 1)
    if nlist <= 0 or n_docs == 0 or tok_centroids.size == 0:
        return np.zeros((max(0, nlist) + 1,), dtype=np.int32), np.empty((0,), dtype=np.int32)

    tok_lens = np.diff(doc_offsets)
    tok_to_doc = np.repeat(np.arange(n_docs, dtype=np.int32) + np.int32(doc_id_offset), tok_lens)
    # Deduplicate (centroid, doc_idx) pairs in a single vectorized sort!
    keys = (tok_centroids.astype(np.uint64) << np.uint64(32)) | tok_to_doc.astype(np.uint64)
    uniq = np.unique(keys)
    u_cent = (uniq >> np.uint64(32)).astype(np.int32)
    u_docs = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)

    counts = np.bincount(u_cent, minlength=nlist).astype(np.int32)
    c_offs = np.zeros((nlist + 1,), dtype=np.int32)
    np.cumsum(counts, out=c_offs[1:])
    return c_offs, np.ascontiguousarray(u_docs, dtype=np.int32)


class IVFMaxSimIndex:
    """Pure-CPU sublinear Multi-Vector ColBERT IVF + Doc-Filter Fused MaxSim index (ZERO MLX).

    Indexes document tokens into token-level spherical k-means++ inverted lists (`nlist`), routes
    multi-token queries via PLAID-style coarse centroid interaction + optional in-scan doc bitset,
    and scores ONLY shortlisted candidate docs using zero-temp `pq4d_c16` Fused MaxSim FastScan.
    """

    def __init__(
        self,
        *,
        dim: int,
        nlist: int,
        fwht_seed: int,
        centroids_f32: np.ndarray,
        mu_f32: np.ndarray,
        codebook_f32: np.ndarray,
        codes_u32: np.ndarray,
        scale_bias_f16: np.ndarray,
        doc_offsets_i32: np.ndarray,
        doc_ids_i64: np.ndarray,
        centroid_doc_offsets_i32: np.ndarray,
        centroid_doc_ids_i32: np.ndarray,
        rerank_fp16: np.ndarray | None = None,
        vector_space: str | None = None,
        identity_doc_ids: bool = True,
        default_nlist: int | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> None:
        self.dim: int = validate_v3_dim(dim)
        self.nlist: int = int(nlist)
        self.default_nlist: int = int(default_nlist) if default_nlist is not None else max(1, int(nlist))
        self.fwht_seed: int = int(fwht_seed)
        self.vector_space: str | None = validate_vector_space(vector_space, dim=self.dim)
        self.centroids_f32: np.ndarray = centroids_f32
        self.mu_f32: np.ndarray = mu_f32
        self.codebook_f32: np.ndarray = codebook_f32
        self.codes_u32: np.ndarray = codes_u32
        self.scale_bias_f16: np.ndarray = scale_bias_f16
        self.doc_offsets_i32: np.ndarray = doc_offsets_i32
        self.doc_ids_i64: np.ndarray = doc_ids_i64
        self.centroid_doc_offsets_i32: np.ndarray = centroid_doc_offsets_i32
        self.centroid_doc_ids_i32: np.ndarray = centroid_doc_ids_i32
        self.rerank_fp16: np.ndarray | None = rerank_fp16
        self._identity_doc_ids: bool = bool(identity_doc_ids)
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.max_threads: int = int(max_threads)
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32: np.ndarray = r1
        self._r2_f32: np.ndarray = r2
        self._packed_blocks: np.ndarray | None = None
        self._metal_bufs: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        self._mmap_handle: mmap.mmap | None = None
        self._mmap_file: Any | None = None
        self._rerank_mmap_handle: mmap.mmap | None = None
        self._rerank_mmap_file: Any | None = None

    @property
    def num_tokens(self) -> int:
        return 0 if self.codes_u32 is None else int(self.codes_u32.shape[0])

    @property
    def num_docs(self) -> int:
        return 0 if self.doc_ids_i64 is None else int(self.doc_ids_i64.shape[0])

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (
            self.centroids_f32,
            self.mu_f32,
            self.codebook_f32,
            self.codes_u32,
            self.scale_bias_f16,
            self.doc_offsets_i32,
            self.doc_ids_i64,
            self.centroid_doc_offsets_i32,
            self.centroid_doc_ids_i32,
        ):
            if buf is not None:
                total += int(buf.nbytes)
        return total

    @property
    def total_nbytes(self) -> int:
        rr = int(self.rerank_fp16.nbytes) if self.rerank_fp16 is not None else 0
        return self.nbytes + rr

    def _get_packed_blocks(self, *, cpu_backend: CpuBackendMode = "auto", max_threads: int = 0) -> np.ndarray:
        if self._packed_blocks is None:
            self._packed_blocks = pack_pq4d_c16_fastscan_blocks(
                self.codes_u32, cpu_backend=cpu_backend, max_threads=max_threads
            )
        return self._packed_blocks

    def close(self) -> None:
        self._metal_bufs = None
        if (
            self._mmap_handle is None
            and self._mmap_file is None
            and self._rerank_mmap_handle is None
            and self._rerank_mmap_file is None
        ):
            return
        self._packed_blocks = None
        self.centroids_f32 = None  # type: ignore[assignment]
        self.mu_f32 = None  # type: ignore[assignment]
        self.codebook_f32 = None  # type: ignore[assignment]
        self.codes_u32 = None  # type: ignore[assignment]
        self.scale_bias_f16 = None  # type: ignore[assignment]
        self.doc_offsets_i32 = None  # type: ignore[assignment]
        self.doc_ids_i64 = None  # type: ignore[assignment]
        self.centroid_doc_offsets_i32 = None  # type: ignore[assignment]
        self.centroid_doc_ids_i32 = None  # type: ignore[assignment]
        self.rerank_fp16 = None

        close_handles(self._rerank_mmap_handle, self._rerank_mmap_file, self._mmap_handle, self._mmap_file)
        self._rerank_mmap_handle = self._rerank_mmap_file = self._mmap_handle = self._mmap_file = None

    def __enter__(self) -> IVFMaxSimIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def build(
        cls,
        vecs: np.ndarray | Sequence[np.ndarray],
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        *,
        nlist: int = 128,
        doc_ids: Sequence[int] | np.ndarray | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        kmeans_iters: int = 15,
        pq_iters: int = 12,
        max_train_samples: int = 32768,
        include_rerank_fp16: bool = True,
        vector_space: str | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> IVFMaxSimIndex:
        """Build an `IVFMaxSimIndex` from multi-vector documents on pure CPU (ZERO MLX)."""
        flat_arr, offs_i32 = _normalize_multivector_input(vecs, doc_offsets)
        n_toks, dim = int(flat_arr.shape[0]), validate_v3_dim(int(flat_arr.shape[1]))
        n_docs = max(0, int(offs_i32.size) - 1)
        if isinstance(nlist, (bool, np.bool_)) or not isinstance(nlist, (int, np.integer)) or int(nlist) <= 0:
            raise ValueError(f"nlist must be a positive integer, got {nlist!r}")
        eff_vs = validate_vector_space(vector_space, dim=dim)
        doc_ids_i64, is_identity = _validate_doc_ids_for_insert(doc_ids, n_docs, 0)

        if n_toks == 0:
            return cls(
                dim=dim,
                nlist=0,
                default_nlist=int(nlist),
                fwht_seed=fwht_seed,
                centroids_f32=np.empty((0, dim), dtype=np.float32),
                mu_f32=np.zeros((dim,), dtype=np.float32),
                codebook_f32=np.zeros((16, 4), dtype=np.float32),
                codes_u32=np.empty((0, dim // 32), dtype=np.uint32),
                scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                doc_offsets_i32=offs_i32,
                doc_ids_i64=doc_ids_i64,
                centroid_doc_offsets_i32=np.zeros((1,), dtype=np.int32),
                centroid_doc_ids_i32=np.empty((0,), dtype=np.int32),
                rerank_fp16=np.empty((0, dim), dtype=np.float16) if include_rerank_fp16 else None,
                vector_space=eff_vs,
                identity_doc_ids=is_identity,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )

        normed = l2_normalize_f32(flat_arr)
        rerank_f16 = (
            np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            if include_rerank_fp16
            else None
        )

        # 1. Token-level spherical k-means++ centroids + unique doc postings per centroid
        centroids = _train_spherical_kmeans_pp(
            normed,
            nlist=int(nlist),
            iters=kmeans_iters,
            max_train_samples=max_train_samples,
            seed=int(fwht_seed) + 11,
        )
        eff_nlist = int(centroids.shape[0])
        tok_centroids = _assign_to_centroids_chunked(normed, centroids)
        c_offs, c_docs = _build_token_centroid_postings(tok_centroids, offs_i32, eff_nlist)

        # 2. Global centering + 2-pass FWHT + shared pq4d_c16 codebook (ZERO MLX!)
        mu_f32 = np.ascontiguousarray(
            np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
        )
        r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        d_c_rot = np.empty((n_toks, dim), dtype=np.float32)
        chunk = 16384
        for st in range(0, n_toks, chunk):
            ed = min(st + chunk, n_toks)
            d_c_rot[st:ed] = fwht128x2(normed[st:ed] - mu_f32[None, :], r1, r2)

        cb_f32, codes_u32, sb_f16 = fit_and_encode_pq4d_c16(
            d_c_rot,
            iters=pq_iters,
            seed=int(fwht_seed) + 1,
            use_metal=False,
            return_scale_bias=True,
        )

        return cls(
            dim=dim,
            nlist=eff_nlist,
            default_nlist=int(nlist),
            fwht_seed=fwht_seed,
            centroids_f32=centroids,
            mu_f32=mu_f32,
            codebook_f32=cb_f32,
            codes_u32=codes_u32,
            scale_bias_f16=sb_f16,
            doc_offsets_i32=offs_i32,
            doc_ids_i64=doc_ids_i64,
            centroid_doc_offsets_i32=c_offs,
            centroid_doc_ids_i32=c_docs,
            rerank_fp16=rerank_f16,
            vector_space=eff_vs,
            identity_doc_ids=is_identity,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )

    from_vectors = build

    def append(
        self,
        vecs: np.ndarray | Sequence[np.ndarray],
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        doc_ids: Sequence[int] | np.ndarray | None = None,
    ) -> int:
        """Incrementally append new multi-vector documents against frozen centroids & codebook (O(1) refit)."""
        flat_arr, new_offs = _normalize_multivector_input(vecs, doc_offsets)
        n_new_toks, dim = int(flat_arr.shape[0]), int(flat_arr.shape[1])
        if dim != self.dim:
            raise ValueError(f"Expected token dim {self.dim}, got {dim}")
        n_new_docs = max(0, int(new_offs.size) - 1)
        if n_new_docs == 0:
            if doc_ids is not None:
                _validate_doc_ids_for_insert(doc_ids, 0, self.num_docs)
            return 0

        old_docs = self.num_docs
        old_toks = self.num_tokens

        if old_toks == 0 and self.nlist == 0 and n_new_toks > 0:
            built = IVFMaxSimIndex.build(
                flat_arr,
                new_offs,
                nlist=self.default_nlist,
                doc_ids=doc_ids,
                fwht_seed=self.fwht_seed,
                include_rerank_fp16=(self.rerank_fp16 is not None),
                vector_space=self.vector_space,
                cpu_backend=self.cpu_backend,
                max_threads=self.max_threads,
            )
            self.nlist = built.nlist
            self.centroids_f32 = built.centroids_f32
            self.mu_f32 = built.mu_f32
            self.codebook_f32 = built.codebook_f32
            self.codes_u32 = built.codes_u32
            self.scale_bias_f16 = built.scale_bias_f16
            if old_docs > 0:
                self.doc_offsets_i32 = np.ascontiguousarray(
                    np.concatenate([self.doc_offsets_i32, built.doc_offsets_i32[1:]], axis=0),
                    dtype=np.int32,
                )
                self.doc_ids_i64 = np.ascontiguousarray(
                    np.concatenate([self.doc_ids_i64, built.doc_ids_i64], axis=0), dtype=np.int64
                )
                self._identity_doc_ids = bool(
                    np.array_equal(self.doc_ids_i64, np.arange(self.doc_ids_i64.size, dtype=np.int64))
                )
                self.centroid_doc_ids_i32 = built.centroid_doc_ids_i32 + np.int32(old_docs)
            else:
                self.doc_offsets_i32 = built.doc_offsets_i32
                self.doc_ids_i64 = built.doc_ids_i64
                self._identity_doc_ids = built._identity_doc_ids
                self.centroid_doc_ids_i32 = built.centroid_doc_ids_i32
            self.centroid_doc_offsets_i32 = built.centroid_doc_offsets_i32
            self.rerank_fp16 = built.rerank_fp16
            self._packed_blocks = None
            self._metal_bufs = None
            return n_new_docs

        new_doc_ids, new_is_id = _validate_doc_ids_for_insert(doc_ids, n_new_docs, old_docs)
        if n_new_toks > 0:
            normed = l2_normalize_f32(flat_arr)
            new_codes_u32, new_sb = encode_pq4d_c16_with_codebook(
                normed,
                self.codebook_f32,
                mu_f32=self.mu_f32,
                r1_f32=self._r1_f32,
                r2_f32=self._r2_f32,
                normalize=False,
                apply_fwht=True,
                return_scale_bias=True,
                use_metal=False,
            )
            tok_c = _assign_to_centroids_chunked(normed, self.centroids_f32)
            add_c_offs, add_c_docs = _build_token_centroid_postings(
                tok_c, new_offs, self.nlist, doc_id_offset=old_docs
            )

            # Merge per-centroid sorted postings (append new higher doc indices to each list)
            old_c_offs = self.centroid_doc_offsets_i32
            old_c_docs = self.centroid_doc_ids_i32
            merged_offs = np.zeros((self.nlist + 1,), dtype=np.int32)
            chunks: list[np.ndarray] = []
            for cid in range(self.nlist):
                o0, o1 = int(old_c_offs[cid]), int(old_c_offs[cid + 1])
                a0, a1 = int(add_c_offs[cid]), int(add_c_offs[cid + 1])
                if o1 > o0:
                    chunks.append(old_c_docs[o0:o1])
                if a1 > a0:
                    chunks.append(add_c_docs[a0:a1])
                merged_offs[cid + 1] = merged_offs[cid] + (o1 - o0) + (a1 - a0)
            self.centroid_doc_offsets_i32 = merged_offs
            self.centroid_doc_ids_i32 = (
                np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.int32)
                if chunks
                else np.empty((0,), dtype=np.int32)
            )

            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes_u32], axis=0), dtype=np.uint32
            )
            self.scale_bias_f16 = np.ascontiguousarray(
                np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
            )
            if self.rerank_fp16 is not None:
                new_rr = np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
                self.rerank_fp16 = np.ascontiguousarray(
                    np.concatenate([self.rerank_fp16, new_rr], axis=0), dtype=np.float16
                )

        shifted_offs = new_offs[1:] + np.int32(old_toks)
        self.doc_offsets_i32 = np.ascontiguousarray(
            np.concatenate([self.doc_offsets_i32, shifted_offs], axis=0), dtype=np.int32
        )
        self.doc_ids_i64 = np.ascontiguousarray(
            np.concatenate([self.doc_ids_i64, new_doc_ids], axis=0), dtype=np.int64
        )
        self._identity_doc_ids = bool(self._identity_doc_ids and new_is_id)
        self._packed_blocks = None
        self._metal_bufs = None
        return n_new_docs

    def _score_candidate_docs_maxsim(
        self,
        q_norm_single: np.ndarray,
        q_rot_single: np.ndarray,
        q_const_single: np.ndarray,
        cand_internal_docs: np.ndarray,
        *,
        top_k: int,
        eff_rerank_k: int,
        cpu_backend: CpuBackendMode,
        max_threads: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score ONLY `cand_internal_docs` using zero-temp `pq4d_c16` Fused MaxSim + optional FP16 polish."""
        n_cand = int(cand_internal_docs.size)
        out_sc = np.full((top_k,), -1e30, dtype=np.float32)
        out_id = np.full((top_k,), -1, dtype=np.int64)
        if n_cand == 0:
            return out_sc, out_id

        eff_k = min(int(top_k), n_cand)
        eff_r = min(max(eff_k, eff_rerank_k), n_cand)
        offs = self.doc_offsets_i32

        # Full-corpus zero-copy path when all docs are candidates
        if n_cand == self.num_docs and bool(
            np.array_equal(cand_internal_docs, np.arange(self.num_docs, dtype=np.int32))
        ):
            packed = self._get_packed_blocks(cpu_backend=cpu_backend, max_threads=max_threads)
            doc_sc = pq4d_c16_score_maxsim_fastscan(
                q_rot_single,
                q_const_single,
                self.codebook_f32,
                packed,
                offs,
                self.scale_bias_f16,
                raw_codes=self.codes_u32,
                polish_top_r=max(64, eff_r),
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        else:
            # Feature-detect Wave 1 C++ doc_ids MaxSim FastScan if available
            ms_fn = getattr(_cpu_kernels, "pq4d_c16_maxsim_search_topk_fastscan", None)
            if _fn_accepts_kwarg(ms_fn, "doc_ids"):
                packed = self._get_packed_blocks(cpu_backend=cpu_backend, max_threads=max_threads)
                stage1_k = eff_r if (self.rerank_fp16 is not None and eff_rerank_k > 0) else eff_k
                req_s1_k = n_cand if (not self._identity_doc_ids) else stage1_k
                extra_kw: dict[str, Any] = {}
                if _fn_accepts_kwarg(ms_fn, "polish_top_r"):
                    extra_kw["polish_top_r"] = max(64, eff_r, req_s1_k)
                c_loc_ids, c_loc_sc = ms_fn(
                    q_rot_single,
                    q_const_single,
                    self.codebook_f32,
                    packed,
                    offs,
                    self.scale_bias_f16,
                    k=req_s1_k,
                    raw_codes=self.codes_u32,
                    doc_ids=cand_internal_docs,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                    **extra_kw,
                )
                valid = c_loc_ids >= 0
                sel_docs = c_loc_ids[valid].astype(np.int32)
                sel_s1_sc = c_loc_sc[valid]
                if sel_docs.size == 0:
                    return out_sc, out_id
                if not self._identity_doc_ids and int(sel_docs.size) > stage1_k:
                    ord_s1 = np.lexsort((self.doc_ids_i64[sel_docs], -sel_s1_sc))[:stage1_k]
                    sel_docs = sel_docs[ord_s1]
                    sel_s1_sc = sel_s1_sc[ord_s1]
                c_ext_ids = self.doc_ids_i64[sel_docs]
                if self.rerank_fp16 is not None and eff_rerank_k > 0:
                    q_f16 = q_norm_single.astype(np.float16).astype(np.float32)
                    rr_sc = fp16_maxsim_rerank_candidates_fast(
                        q_f16,
                        self.rerank_fp16,
                        offs,
                        sel_docs,
                        agg="sum",
                        cpu_backend=cpu_backend,
                        max_threads=max_threads,
                    )
                else:
                    rr_sc = sel_s1_sc
                top_sc, top_ids = _exact_topk_custom_ids(rr_sc, c_ext_ids, eff_k)
                take = int(top_ids.size)
                if take > 0:
                    out_sc[:take] = top_sc
                    out_id[:take] = top_ids
                return out_sc, out_id

            starts = offs[cand_internal_docs]
            ends = offs[cand_internal_docs + 1]
            lens = ends - starts
            sub_offsets = np.zeros((n_cand + 1,), dtype=np.int32)
            np.cumsum(lens, out=sub_offsets[1:])
            total_sub_toks = int(sub_offsets[-1])
            if total_sub_toks == 0:
                return out_sc, out_id

            spans = [
                np.arange(int(s), int(e), dtype=np.int32)
                for s, e in zip(starts.tolist(), ends.tolist())
                if e > s
            ]
            flat_toks = np.concatenate(spans)

            # Exact FP16 MaxSim direct fast-path when candidate set already fits inside rerank budget
            if self.rerank_fp16 is not None and eff_rerank_k >= n_cand and total_sub_toks <= 8192:
                q_f16 = q_norm_single.astype(np.float16).astype(np.float32)
                rr_sub = self.rerank_fp16[flat_toks].astype(np.float32)
                tok_sims = (q_f16 @ rr_sub.T).astype(np.float32)
                doc_sc = maxsim_aggregate_cpu(tok_sims, sub_offsets)
                c_ext_ids = self.doc_ids_i64[cand_internal_docs]
                top_sc, top_ids = _exact_topk_custom_ids(doc_sc, c_ext_ids, eff_k)
                take = int(top_ids.size)
                if take > 0:
                    out_sc[:take] = top_sc
                    out_id[:take] = top_ids
                return out_sc, out_id

            sub_codes = np.ascontiguousarray(self.codes_u32[flat_toks], dtype=np.uint32)
            sub_sb = np.ascontiguousarray(self.scale_bias_f16[flat_toks], dtype=np.float16)
            eff_thr = 1 if (max_threads == 0 and total_sub_toks <= 4096) else max_threads
            if total_sub_toks >= 64:
                sub_packed = pack_pq4d_c16_fastscan_blocks(
                    sub_codes, cpu_backend=cpu_backend, max_threads=eff_thr
                )
                doc_sc = pq4d_c16_score_maxsim_fastscan(
                    q_rot_single,
                    q_const_single,
                    self.codebook_f32,
                    sub_packed,
                    sub_offsets,
                    sub_sb,
                    raw_codes=sub_codes,
                    polish_top_r=max(64, eff_r),
                    cpu_backend=cpu_backend,
                    max_threads=eff_thr,
                )
            else:
                tok_sc = pq4d_c16_score_dense_cpu(
                    q_rot_single, q_const_single, self.codebook_f32, sub_codes, sub_sb
                )
                doc_sc = maxsim_aggregate_cpu(tok_sc, sub_offsets)

        if self.rerank_fp16 is not None and eff_rerank_k > 0:
            if eff_r < n_cand:
                c_ext_all = self.doc_ids_i64[cand_internal_docs]
                finite_m = ~np.isnan(doc_sc)
                if not bool(np.any(finite_m)):
                    return out_sc, out_id
                f_idx = np.flatnonzero(finite_m)
                if int(f_idx.size) > eff_r:
                    f_sc = doc_sc[f_idx]
                    thresh = np.partition(f_sc, int(f_idx.size) - eff_r)[int(f_idx.size) - eff_r]
                    cand_m = f_idx[f_sc >= thresh]
                    ord_r = np.lexsort((c_ext_all[cand_m], -doc_sc[cand_m]))[:eff_r]
                    loc_c = cand_m[ord_r]
                else:
                    loc_c = f_idx
            else:
                loc_c = np.arange(n_cand)
            sel_docs = cand_internal_docs[loc_c]
            sel_ext = self.doc_ids_i64[sel_docs]
            q_f16 = q_norm_single.astype(np.float16).astype(np.float32)
            rr_sc = fp16_maxsim_rerank_candidates_fast(
                q_f16,
                self.rerank_fp16,
                offs,
                sel_docs,
                agg="sum",
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            top_sc, top_ids = _exact_topk_custom_ids(rr_sc, sel_ext, eff_k)
            take = int(top_ids.size)
            if take > 0:
                out_sc[:take] = top_sc
                out_id[:take] = top_ids
            return out_sc, out_id

        top_sc, top_ids = _exact_topk_custom_ids(doc_sc, self.doc_ids_i64[cand_internal_docs], eff_k)
        take = int(top_ids.size)
        if take > 0:
            out_sc[:take] = top_sc
            out_id[:take] = top_ids
        return out_sc, out_id

    def _stage1_metal(
        self,
        mx: Any,
        q_normed: np.ndarray,
        cand_mat: np.ndarray,
        cand_counts: np.ndarray,
        stage1_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score every routed candidate with exact FP32-LUT `pq4d_c16` MaxSim on Metal (`fs-4uyb`).

        Returns the same `(s1_ids, s1_scs)` layout as the CPU Stage-1 loop: per query the top
        `stage1_k` candidates by `(-score, doc id)`, NaN scores dropped, `-1` padding. Only the
        routed candidates reach the kernel, so filters applied during routing cannot leak.
        """
        n_q, q_toks = int(q_normed.shape[0]), int(q_normed.shape[1])
        s1_ids = np.full((n_q, stage1_k), -1, dtype=np.int32)
        s1_scs = np.full((n_q, stage1_k), -1e30, dtype=np.float32)
        width = int(cand_counts.max()) if n_q else 0
        if width <= 0:
            return s1_ids, s1_scs
        # Rebuild the device copies whenever append() or load swapped any source array.
        src = (self.codes_u32, self.scale_bias_f16, self.doc_offsets_i32, self.codebook_f32)
        if (
            self._metal_bufs is None
            or len(self._metal_bufs[0]) != len(src)
            or any(a is not b for a, b in zip(self._metal_bufs[0], src))
        ):
            bufs = {
                "codes": mx.array(self.codes_u32, dtype=mx.uint32),
                "sb": mx.array(self.scale_bias_f16, dtype=mx.float16),
                "offsets": mx.array(self.doc_offsets_i32, dtype=mx.int32),
                "codebook": mx.array(self.codebook_f32, dtype=mx.float32),  # guard: allow-fp32
            }
            mx.eval(*bufs.values())  # guard: allow-eval
            self._metal_bufs = (src, bufs)
        bufs = self._metal_bufs[1]
        q_rot, q_const = _prepare_pq4d_queries_cpu(
            q_normed.reshape(n_q * q_toks, self.dim), self.mu_f32, self._r1_f32, self._r2_f32
        )
        if bool(np.all(cand_counts == width)):
            cand = np.ascontiguousarray(cand_mat[:, :width], dtype=np.int32)
        else:
            cand = np.where(
                np.arange(width, dtype=np.int32)[None, :] < cand_counts[:, None], cand_mat[:, :width], -1
            ).astype(np.int32)
        scores_mx = pq4d_c16_maxsim_score_candidates_metal(
            mx.array(q_rot.reshape(n_q, q_toks, self.dim), dtype=mx.float32),  # guard: allow-fp32
            mx.array(q_const.reshape(n_q, q_toks), dtype=mx.float32),  # guard: allow-fp32
            bufs["codebook"],
            bufs["codes"],
            bufs["offsets"],
            mx.array(cand, dtype=mx.int32),
            bufs["sb"],
        )
        mx.eval(scores_mx)  # guard: allow-eval
        scores = np.asarray(scores_mx, dtype=np.float32)
        n_docs = self.num_docs
        for qi in range(n_q):
            keep = (cand[qi] >= 0) & (cand[qi] < n_docs) & ~np.isnan(scores[qi])
            ids = cand[qi, keep]
            if ids.size == 0:
                continue
            scs = scores[qi, keep]
            if self._identity_doc_ids:
                order = np.lexsort((ids, -scs))[:stage1_k]
            else:
                order = np.lexsort((ids, self.doc_ids_i64[ids], -scs))[:stage1_k]
            s1_ids[qi, : order.size] = ids[order]
            s1_scs[qi, : order.size] = scs[order]
        return s1_ids, s1_scs

    def _stage1_native(
        self,
        ms_fn: Any,
        q_normed: np.ndarray,
        cand_mat: np.ndarray,
        cand_counts: np.ndarray,
        stage1_k: int,
        *,
        cpu_backend: CpuBackendMode,
        max_threads: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-query native FastScan Stage-1 over routed candidates (the CPU twin of `_stage1_metal`)."""
        n_q, q_toks = int(q_normed.shape[0]), int(q_normed.shape[1])
        packed = self._get_packed_blocks(cpu_backend=cpu_backend, max_threads=max_threads)
        q_rot_all, q_const_all = _prepare_pq4d_queries_cpu(
            q_normed.reshape(n_q * q_toks, self.dim), self.mu_f32, self._r1_f32, self._r2_f32
        )
        q_rot_all = q_rot_all.reshape(n_q, q_toks, self.dim)
        q_const_all = q_const_all.reshape(n_q, q_toks)
        s1_ids = np.full((n_q, stage1_k), -1, dtype=np.int32)
        s1_scs = np.full((n_q, stage1_k), -1e30, dtype=np.float32)
        extra_kw: dict[str, Any] = {}
        if _fn_accepts_kwarg(ms_fn, "polish_top_r"):
            extra_kw["polish_top_r"] = max(64, stage1_k)

        for qi in range(n_q):
            cnt = int(cand_counts[qi])
            if cnt <= 0:
                continue
            c_int = cand_mat[qi, :cnt]
            eff_s1_k = cnt if (not self._identity_doc_ids) else min(stage1_k, cnt)
            q_extra_kw = extra_kw
            if not self._identity_doc_ids and "polish_top_r" in extra_kw and eff_s1_k > extra_kw["polish_top_r"]:
                q_extra_kw = {"polish_top_r": eff_s1_k}
            c_loc_ids, c_loc_sc = ms_fn(
                q_rot_all[qi],
                q_const_all[qi],
                self.codebook_f32,
                packed,
                self.doc_offsets_i32,
                self.scale_bias_f16,
                k=eff_s1_k,
                raw_codes=self.codes_u32,
                doc_ids=c_int,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                **q_extra_kw,
            )
            if not self._identity_doc_ids and int(c_loc_ids.size) > stage1_k:
                valid_l = c_loc_ids >= 0
                v_ids = c_loc_ids[valid_l]
                v_scs = c_loc_sc[valid_l]
                if v_ids.size > 0:
                    take_s1 = min(stage1_k, int(v_ids.size))
                    ord_s1 = np.lexsort((self.doc_ids_i64[v_ids], -v_scs))[:take_s1]
                    s1_ids[qi, :take_s1] = v_ids[ord_s1]
                    s1_scs[qi, :take_s1] = v_scs[ord_s1]
            else:
                n_ret = min(stage1_k, int(c_loc_ids.size))
                s1_ids[qi, :n_ret] = c_loc_ids[:n_ret]
                s1_scs[qi, :n_ret] = c_loc_sc[:n_ret]
        return s1_ids, s1_scs

    def _finish_stage1(
        self,
        q_normed: np.ndarray,
        s1_ids: np.ndarray,
        s1_scs: np.ndarray,
        out_sc: np.ndarray,
        out_id: np.ndarray,
        *,
        top_k: int,
        eff_rerank_k: int,
        cpu_backend: CpuBackendMode,
        max_threads: int,
    ) -> None:
        """FP16-rerank (or keep) the Stage-1 shortlist and write the final top-k rows in place."""
        n_q = int(q_normed.shape[0])
        if self.rerank_fp16 is not None and eff_rerank_k > 0:
            q_f16_batch = np.ascontiguousarray(q_normed.astype(np.float16).astype(np.float32), dtype=np.float32)
            rr_mat = fp16_maxsim_rerank_candidates_fast(
                q_f16_batch,
                self.rerank_fp16,
                self.doc_offsets_i32,
                s1_ids,
                agg="sum",
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            for qi in range(n_q):
                valid = s1_ids[qi] >= 0
                if not bool(np.any(valid)):
                    continue
                sel_docs = s1_ids[qi, valid]
                c_ext = self.doc_ids_i64[sel_docs]
                top_sc, top_ids = _exact_topk_custom_ids(rr_mat[qi, valid], c_ext, top_k)
                take = int(top_ids.size)
                if take > 0:
                    out_sc[qi, :take] = top_sc
                    out_id[qi, :take] = top_ids
        else:
            for qi in range(n_q):
                valid = s1_ids[qi] >= 0
                if not bool(np.any(valid)):
                    continue
                sel_docs = s1_ids[qi, valid]
                c_ext = self.doc_ids_i64[sel_docs]
                top_sc, top_ids = _exact_topk_custom_ids(s1_scs[qi, valid], c_ext, top_k)
                take = int(top_ids.size)
                if take > 0:
                    out_sc[qi, :take] = top_sc
                    out_id[qi, :take] = top_ids

    def _warp_select_route_numpy(
        self,
        q_normed: np.ndarray,
        *,
        eff_nprobe: int,
        eff_cand_budget: int,
        allow_bitset: np.ndarray | None,
        allowed_docs: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pure-NumPy `WARP_SELECT` routing with dynamic `m_i = sim[nprobe]` imputation (C++ parity fallback)."""
        n_q, q_toks, dim = int(q_normed.shape[0]), int(q_normed.shape[1]), int(q_normed.shape[2])
        n_docs = self.num_docs
        out_cands = np.full((n_q, eff_cand_budget), -1, dtype=np.int32)
        out_counts = np.zeros((n_q,), dtype=np.int32)
        if n_q == 0 or n_docs == 0 or self.nlist == 0 or eff_cand_budget <= 0:
            return out_cands, out_counts

        c_offs = self.centroid_doc_offsets_i32
        c_docs = self.centroid_doc_ids_i32
        if q_toks > 0:
            q_c_sims = (q_normed.reshape(n_q * q_toks, dim) @ self.centroids_f32.T).reshape(
                n_q, q_toks, self.nlist
            )
        else:
            q_c_sims = np.empty((n_q, 0, self.nlist), dtype=np.float32)

        doc_coarse = np.zeros((n_docs,), dtype=np.float32)
        tok_gain = np.zeros((n_docs,), dtype=np.float32)
        touched_mask = np.zeros((n_docs,), dtype=np.bool_)
        ext_ids = self.doc_ids_i64

        for qi in range(n_q):
            doc_coarse.fill(np.float32(0.0))
            touched_mask.fill(False)
            for ti in range(q_toks):
                sim_row = q_c_sims[qi, ti]
                safe_sim = np.where(np.isnan(sim_row), np.float32(-np.inf), sim_row)
                order_c = np.argsort(-safe_sim, kind="stable")
                top_c = order_c[:eff_nprobe]
                if eff_nprobe < self.nlist:
                    mv = float(sim_row[order_c[eff_nprobe]])
                    m_i = -2.0 if math.isnan(mv) else mv
                else:
                    m_i = -2.0

                tok_gain.fill(np.float32(0.0))
                for cid in reversed(top_c.tolist()):
                    p0, p1 = int(c_offs[cid]), int(c_offs[cid + 1])
                    if p1 <= p0:
                        continue
                    sv = float(sim_row[cid])
                    if math.isnan(sv):
                        continue
                    delta = sv - m_i
                    if math.isnan(delta):
                        continue
                    if delta <= 0.0:
                        delta = 1e-7
                    docs_c = c_docs[p0:p1]
                    tok_gain[docs_c] = np.float32(delta)
                    touched_mask[docs_c] = True
                doc_coarse += tok_gain

            if allow_bitset is not None:
                assert allowed_docs is not None
                n_allowed = int(allowed_docs.size)
                target = min(eff_cand_budget, n_allowed)
                t_mask = touched_mask[allowed_docs]
                hit_docs = allowed_docs[t_mask]
                if int(hit_docs.size) < target:
                    need = target - int(hit_docs.size)
                    backfill = allowed_docs[~t_mask][:need]
                    chosen = np.sort(np.concatenate([hit_docs, backfill]).astype(np.int32))
                elif int(hit_docs.size) > target:
                    hit_sc = doc_coarse[hit_docs]
                    hit_ext = ext_ids[hit_docs]
                    ord_i = np.lexsort((hit_docs, hit_ext, -hit_sc))[:target]
                    chosen = np.sort(hit_docs[ord_i].astype(np.int32))
                else:
                    chosen = np.sort(hit_docs.astype(np.int32))
            else:
                hit_docs = np.flatnonzero(touched_mask).astype(np.int32)
                if hit_docs.size == 0:
                    continue
                if int(hit_docs.size) > eff_cand_budget:
                    hit_sc = doc_coarse[hit_docs]
                    hit_ext = ext_ids[hit_docs]
                    ord_i = np.lexsort((hit_docs, hit_ext, -hit_sc))[:eff_cand_budget]
                    chosen = np.sort(hit_docs[ord_i].astype(np.int32))
                else:
                    chosen = hit_docs

            cnt = int(chosen.size)
            if cnt > 0:
                out_cands[qi, :cnt] = chosen
                out_counts[qi] = cnt
        return out_cands, out_counts

    def search(
        self,
        query_toks: np.ndarray,
        top_k: int = 10,
        nprobe: int = 8,
        rerank_k: int | None = None,
        candidate_docs: int | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        cpu_backend: CpuBackendMode = "auto",
        *,
        max_threads: int | None = None,
        query_vector_space: str | None = None,
        use_metal: bool | Literal["auto"] = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sublinear multi-vector MaxSim search returning `(scores, doc_ids)`.

        `use_metal=True` runs the PQ4D Stage-1 candidate pass (routed or fixed candidate sets) on
        Metal and raises when Metal is unavailable or `dim > 1024`; `"auto"` does so only when Metal
        is available. Routing, the FP16 rerank and the exact-FP16 shortcut for candidate sets that
        already fit `rerank_k` stay on CPU; queries without tokens keep the empty-token result.
        """
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="IVFMaxSimIndex.search",
        )
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if nprobe <= 0:
            raise ValueError(f"nprobe must be positive, got {nprobe}")
        if not (use_metal is True or use_metal is False or (isinstance(use_metal, str) and use_metal == "auto")):
            raise ValueError(f"use_metal must be True, False or 'auto', got {use_metal!r}")
        if use_metal is True and self.dim > 1024:
            raise ValueError(f"Metal MaxSim Stage-1 supports dim <= 1024, got {self.dim}")
        # Resolve before any early return so use_metal=True fails closed when Metal is unavailable.
        metal = _resolve_use_metal(use_metal) if use_metal is not False and self.dim <= 1024 else None

        q_arr = np.asarray(query_toks, dtype=np.float32)
        was_2d = q_arr.ndim == 2
        if was_2d:
            q_arr = q_arr[None, :, :]
        if q_arr.ndim != 3 or int(q_arr.shape[2]) != self.dim:
            raise ValueError(
                f"Expected query_toks shape [Q_toks, {self.dim}] or [N_q, Q_toks, {self.dim}], got {q_arr.shape}"
            )
        n_q = int(q_arr.shape[0])
        n_docs = self.num_docs
        if metal is not None and int(q_arr.shape[1]) == 0:
            metal = None  # no query tokens: nothing to score, keep the legacy empty-token result
        allow_bitset, allowed_docs = _resolve_custom_allow_filter(
            allow_ids, allow_mask, n_docs, self.doc_ids_i64, self._identity_doc_ids
        )
        if n_q == 0 or n_docs == 0 or self.nlist == 0:
            es = np.full((n_q, top_k), -1e30, dtype=np.float32)
            ei = np.full((n_q, top_k), -1, dtype=np.int64)
            return (es[0], ei[0]) if was_2d else (es, ei)

        if allow_bitset is not None:
            assert allowed_docs is not None
            if allowed_docs.size == 0:
                es = np.full((n_q, top_k), -1e30, dtype=np.float32)
                ei = np.full((n_q, top_k), -1, dtype=np.int64)
                return (es[0], ei[0]) if was_2d else (es, ei)

        eff_thr = self.max_threads if max_threads is None else int(max_threads)
        eff_nprobe = min(int(nprobe), self.nlist)
        if self.rerank_fp16 is not None:
            eff_rerank_k = max(int(top_k) * 4, 32) if rerank_k is None else max(0, int(rerank_k))
        else:
            eff_rerank_k = 0
        eff_cand_budget = (
            max(int(top_k) * 16, eff_rerank_k * 4, 256)
            if candidate_docs is None
            else max(int(top_k), eff_rerank_k, int(candidate_docs))
        )

        q_normed = l2_normalize_f32(q_arr)
        out_sc = np.full((n_q, top_k), -1e30, dtype=np.float32)
        out_id = np.full((n_q, top_k), -1, dtype=np.int64)

        # With a fixed candidate set there is no centroid routing to perform.
        fixed_docs = None
        if allowed_docs is not None:
            if allowed_docs.size <= max(eff_cand_budget, 512) or eff_nprobe >= self.nlist:
                fixed_docs = allowed_docs
        elif eff_nprobe >= self.nlist and candidate_docs is None:
            fixed_docs = np.arange(n_docs, dtype=np.int32)

        if fixed_docs is not None:
            # The compressed shortlist cannot remove any document when every
            # candidate fits the FP16 budget. Keep legacy empty-token semantics.
            # Accelerate can round an incomplete eight-phrase group differently
            # when the same passages reach SGEMM in a different order.
            phrases = q_normed.shape[1]
            apple_tail = sys.platform == "darwin" and phrases >= 8 and phrases % 8 != 0
            if self.rerank_fp16 is not None and eff_rerank_k >= fixed_docs.size and not apple_tail:
                lengths = self.doc_offsets_i32[fixed_docs + 1] - self.doc_offsets_i32[fixed_docs]
            else:
                lengths = None
            if (
                lengths is not None
                and np.all(lengths > 0)
                and phrases > 0
                and np.isfinite(q_normed).all()
            ):
                ext_ids = self.doc_ids_i64[fixed_docs]
                take = min(int(top_k), int(fixed_docs.size))
                # A larger batch can switch small token sets to a different native
                # accumulator. Keep single-query arithmetic below its 64-token threshold.
                tile = 1
                if n_q > 1 and lengths.sum() >= 64:
                    # Limit temporary query copies and candidate score matrices.
                    tile = max(1, min(16, 65536 // max(len(fixed_docs), q_normed.shape[1] * self.dim)))
                for start in range(0, n_q, tile):
                    batch = q_normed[start : start + tile].astype(np.float16).astype(np.float32)
                    scores = fp16_maxsim_rerank_candidates_fast(
                        batch,
                        self.rerank_fp16,
                        self.doc_offsets_i32,
                        np.broadcast_to(fixed_docs, (len(batch), len(fixed_docs))),
                        agg="sum",
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr,
                    )
                    stop = start + len(batch)
                    out_id[start:stop, :take], out_sc[start:stop, :take] = exact_topk_rows(
                        scores, ext_ids, take, id_dtype=np.int64
                    )
            elif metal is not None:
                cand = np.ascontiguousarray(np.broadcast_to(fixed_docs.astype(np.int32), (n_q, fixed_docs.size)))
                counts = np.full((n_q,), fixed_docs.size, dtype=np.int32)
                stage1_k = max(int(top_k), eff_rerank_k) if (self.rerank_fp16 is not None and eff_rerank_k > 0) else int(top_k)
                s1_ids, s1_scs = self._stage1_metal(metal, q_normed, cand, counts, stage1_k)
                self._finish_stage1(
                    q_normed, s1_ids, s1_scs, out_sc, out_id,
                    top_k=int(top_k), eff_rerank_k=eff_rerank_k, cpu_backend=cpu_backend, max_threads=eff_thr,
                )
            else:
                for qi, q_mat in enumerate(q_normed):
                    q_rot, q_const = _prepare_pq4d_queries_cpu(
                        q_mat, self.mu_f32, self._r1_f32, self._r2_f32
                    )
                    out_sc[qi], out_id[qi] = self._score_candidate_docs_maxsim(
                        q_mat, q_rot, q_const, fixed_docs,
                        top_k=int(top_k),
                        eff_rerank_k=eff_rerank_k,
                        cpu_backend=cpu_backend,
                        max_threads=eff_thr,
                    )
            return (out_sc[0], out_id[0]) if was_2d else (out_sc, out_id)

        if allowed_docs is not None:
            eff_cand_budget = min(eff_cand_budget, int(allowed_docs.size))

        # C++17 generational-stamp WARP_SELECT routing + dynamic m_i imputation (fs-j673 Part A)
        route_res = None
        if cpu_backend != "numpy":
            route_res = warp_select_route_batch_fast(
                q_normed,
                self.centroids_f32,
                self.centroid_doc_offsets_i32,
                self.centroid_doc_ids_i32,
                num_docs=n_docs,
                nprobe=eff_nprobe,
                cand_budget=eff_cand_budget,
                impute_mode=1,
                ext_doc_ids=None if self._identity_doc_ids else self.doc_ids_i64,
                allow_bitset=allow_bitset,
                allowed_docs=allowed_docs,
                cpu_backend=cpu_backend,
                max_threads=eff_thr,
            )
        if route_res is not None:
            cand_mat, cand_counts = route_res
        else:
            cand_mat, cand_counts = self._warp_select_route_numpy(
                q_normed,
                eff_nprobe=eff_nprobe,
                eff_cand_budget=eff_cand_budget,
                allow_bitset=allow_bitset,
                allowed_docs=allowed_docs,
            )

        q_toks = int(q_normed.shape[1])
        ms_fn = getattr(_cpu_kernels, "pq4d_c16_maxsim_search_topk_fastscan", None)
        use_batched_native = (
            cpu_backend != "numpy"
            and q_toks > 0
            and _fn_accepts_kwarg(ms_fn, "doc_ids")
        )

        # Direct-to-FP16 fast path when routed candidate budget already fits inside rerank_k
        if (
            use_batched_native
            and self.rerank_fp16 is not None
            and eff_rerank_k > 0
            and eff_cand_budget <= eff_rerank_k
        ):
            q_f16_batch = np.ascontiguousarray(q_normed.astype(np.float16).astype(np.float32), dtype=np.float32)
            rr_mat = fp16_maxsim_rerank_candidates_fast(
                q_f16_batch,
                self.rerank_fp16,
                self.doc_offsets_i32,
                cand_mat,
                agg="sum",
                cpu_backend=cpu_backend,
                max_threads=eff_thr,
            )
            offs = self.doc_offsets_i32
            for qi in range(n_q):
                cnt = int(cand_counts[qi])
                if cnt <= 0:
                    continue
                c_int = cand_mat[qi, :cnt]
                non_empty = (offs[c_int + 1] - offs[c_int]) > 0
                if not bool(np.any(non_empty)):
                    continue
                c_int = c_int[non_empty]
                sc_row = rr_mat[qi, :cnt][non_empty]
                c_ext = self.doc_ids_i64[c_int]
                top_sc, top_ids = _exact_topk_custom_ids(sc_row, c_ext, int(top_k))
                take = int(top_ids.size)
                if take > 0:
                    out_sc[qi, :take] = top_sc
                    out_id[qi, :take] = top_ids
            return (out_sc[0], out_id[0]) if was_2d else (out_sc, out_id)

        if metal is not None or use_batched_native:
            stage1_k = max(int(top_k), eff_rerank_k) if (self.rerank_fp16 is not None and eff_rerank_k > 0) else int(top_k)
            if metal is not None:
                s1_ids, s1_scs = self._stage1_metal(metal, q_normed, cand_mat, cand_counts, stage1_k)
            else:
                s1_ids, s1_scs = self._stage1_native(
                    ms_fn, q_normed, cand_mat, cand_counts, stage1_k, cpu_backend=cpu_backend, max_threads=eff_thr
                )

            self._finish_stage1(
                q_normed, s1_ids, s1_scs, out_sc, out_id,
                top_k=int(top_k), eff_rerank_k=eff_rerank_k, cpu_backend=cpu_backend, max_threads=eff_thr,
            )
            return (out_sc[0], out_id[0]) if was_2d else (out_sc, out_id)

        # Pure-NumPy / fallback candidate scoring path
        for qi in range(n_q):
            cnt = int(cand_counts[qi])
            if cnt <= 0:
                continue
            q_mat = q_normed[qi]
            q_rot, q_const = _prepare_pq4d_queries_cpu(
                q_mat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            sc_q, id_q = self._score_candidate_docs_maxsim(
                q_mat,
                q_rot,
                q_const,
                cand_mat[qi, :cnt],
                top_k=int(top_k),
                eff_rerank_k=eff_rerank_k,
                cpu_backend=cpu_backend,
                max_threads=eff_thr,
            )
            out_sc[qi] = sc_q
            out_id[qi] = id_q

        return (out_sc[0], out_id[0]) if was_2d else (out_sc, out_id)

    def save_mmap(self, dir_path: Path | str) -> Path:
        """Persist `IVFMaxSimIndex` as 64-byte-aligned binary shards + JSON manifest for zero-copy `mmap`."""
        out_dir = Path(dir_path).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        sections, total_bytes = _write_aligned_shard(
            out_dir,
            _IVF_MAXSIM_MAGIC,
            [
                ("centroids_f32", self.centroids_f32),
                ("mu_f32", self.mu_f32),
                ("codebook_f32", self.codebook_f32),
                ("codes_u32", self.codes_u32),
                ("scale_bias_f16", self.scale_bias_f16),
                ("doc_offsets_i32", self.doc_offsets_i32),
                ("doc_ids_i64", self.doc_ids_i64),
                ("centroid_doc_offsets_i32", self.centroid_doc_offsets_i32),
                ("centroid_doc_ids_i32", self.centroid_doc_ids_i32),
            ],
            filename="index.bin",
        )

        rerank_sections: dict[str, dict[str, Any]] | None = None
        rerank_path = out_dir / "rerank.f16"
        if self.rerank_fp16 is not None:
            rerank_sections, _ = _write_aligned_shard(
                out_dir,
                _IVF_MAXSIM_MAGIC,
                [("rerank_fp16", self.rerank_fp16)],
                filename="rerank.f16",
            )
        elif rerank_path.exists() and not rerank_path.is_symlink():
            rerank_path.unlink(missing_ok=True)

        manifest: dict[str, Any] = {
            "schemaVersion": _IVF_SCHEMA_VERSION,
            "format": "ivf_maxsim_mmap_v1",
            "alignment": _IVF_ALIGN,
            "totalBytes": int(total_bytes),
            "dim": int(self.dim),
            "nlist": int(self.nlist),
            "defaultNlist": int(self.default_nlist),
            "numDocs": int(self.num_docs),
            "numTokens": int(self.num_tokens),
            "fwhtSeed": int(self.fwht_seed),
            "vectorSpace": self.vector_space,
            "identityDocIds": bool(self._identity_doc_ids),
            "sections": sections,
            "rerankSections": rerank_sections,
        }
        raw_manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest_path = out_dir / "manifest.json"
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest.json.", suffix=".tmp", dir=str(out_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_bytes(raw_manifest)
            os.replace(tmp_path, manifest_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out_dir

    @classmethod
    def load_mmap(
        cls,
        dir_path: Path | str,
        *,
        load_rerank: bool = True,
        madvise: bool = True,
        willneed: bool = False,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> IVFMaxSimIndex:
        """Open a 64-byte-aligned `IVFMaxSimIndex` via read-only zero-copy `mmap` (`madvise`)."""
        base = Path(dir_path).expanduser()
        if base.is_symlink():
            raise ValueError(f"IVFMaxSimIndex mmap directory must not be a symlink: {dir_path}")
        resolved_dir = base.resolve(strict=True)
        if not resolved_dir.is_dir():
            raise ValueError(f"IVFMaxSimIndex mmap path is not a directory: {resolved_dir}")

        manifest_path = resolved_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"Missing or invalid manifest.json in {resolved_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schemaVersion") != _IVF_SCHEMA_VERSION
            or manifest.get("format") != "ivf_maxsim_mmap_v1"
        ):
            raise ValueError(f"Unsupported IVFMaxSimIndex manifest in {manifest_path}")

        file_obj, mm, views = _open_aligned_shard(
            resolved_dir / "index.bin",
            _IVF_MAXSIM_MAGIC,
            manifest["sections"],
            madvise=madvise,
            advice_names=("MADV_SEQUENTIAL", "MADV_WILLNEED") if willneed else ("MADV_RANDOM",),
        )
        rr_file: Any | None = None
        rr_mm: mmap.mmap | None = None
        rr_views: dict[str, np.ndarray] | None = None
        rr_view: np.ndarray | None = None
        obj: IVFMaxSimIndex | None = None
        try:
            rr_secs = manifest.get("rerankSections")
            if load_rerank and isinstance(rr_secs, dict):
                rr_file, rr_mm, rr_views = _open_aligned_shard(
                    resolved_dir / "rerank.f16",
                    _IVF_MAXSIM_MAGIC,
                    rr_secs,
                    madvise=madvise,
                    advice_names=("MADV_RANDOM",),
                )
                rr_view = rr_views.get("rerank_fp16")

            obj = cls(
                dim=int(manifest["dim"]),
                nlist=int(manifest["nlist"]),
                default_nlist=int(manifest.get("defaultNlist", max(1, int(manifest["nlist"])))),
                fwht_seed=int(manifest["fwhtSeed"]),
                centroids_f32=views["centroids_f32"],
                mu_f32=views["mu_f32"],
                codebook_f32=views["codebook_f32"],
                codes_u32=views["codes_u32"],
                scale_bias_f16=views["scale_bias_f16"],
                doc_offsets_i32=views["doc_offsets_i32"],
                doc_ids_i64=views["doc_ids_i64"],
                centroid_doc_offsets_i32=views["centroid_doc_offsets_i32"],
                centroid_doc_ids_i32=views["centroid_doc_ids_i32"],
                rerank_fp16=rr_view,
                vector_space=manifest.get("vectorSpace"),
                identity_doc_ids=bool(manifest.get("identityDocIds", True)),
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            obj._mmap_handle = mm
            obj._mmap_file = file_obj
            obj._rerank_mmap_handle = rr_mm
            obj._rerank_mmap_file = rr_file
            return obj
        except BaseException:
            views.clear()
            if rr_views is not None:
                rr_views.clear()
            rr_view = None
            if obj is not None:
                obj.close()
            close_handles(rr_mm, rr_file, mm, file_obj)
            raise


__all__ = [
    "IVFMaxSimIndex",
    "IVFPQ4DIndex",
    "compute_auto_nprobe",
    "pack_allow_bitset",
]
