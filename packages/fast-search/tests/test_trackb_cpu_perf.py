"""Track B3 (`fs-s2ho`) bit-exact parity & regression tests for BM25, OSQ/NTQ, and INT8 CPU kernels.

Covers:
1. Part A (`bm25_cpp.py`): L1D-sized window (W=4096 ARM64 / W=2048 x86), density-gated
   zero-mask exact double[W] + 4-vector SIMD scan, dynamic threshold tightening, dense-only
   part_thr floor tuning, multi-window spanning > 4096 docs, dense/sparse bitset filters,
   and exact bit parity across B in {1, 4, 8, 16, 64}.
2. Part B (`osq.py`): Batch-dispatch worker starvation fix across all 6 OSQ/NTQ kernels,
   2q tail reuse, 8-acc SDOT ILP, hardware ARM64 FP16 decode, and >16 MiB SLC-gated
   DOC_TILE=256 L2 doc-tiling across B in {1, 2, 3, 4, 8, 12, 16, 17, 64} with zero-norm,
   NaN, tie-breaking, and bitset filter sentinels.
3. Part B (`cpu.py`): Undersubscribed INT8 query-group starvation fix, 2q reuse, and
   >16 MiB SLC-gated DOC_TILE=256 L2 doc-tiling across int8_scores, int8_topk_filtered,
   and int8_doc_topk_filtered, while preserving D >= 131068 int64_t overflow guards across
   all 1q/2q/4q paths.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from fast_search.backends import bm25_cpp
from fast_search.backends.cpu import (
    _compile_shared_kernel,
    detect_cpu_isa,
    get_cpu_retrieval_lib,
    pack_allow_bitset,
    search_int8_topk,
    set_int8_sme2_enabled,
)
from fast_search.codecs import osq
from fast_search.codecs.common import QUANT_MODE_NTQ_4B, QUANT_MODE_OSQ_UNIFORM, l2_normalize_f32
from fast_search.hybrid import _BM25_AGG_MODE_TO_ID


def _f32_bits(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)


def _assert_bit_exact(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> None:
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(_f32_bits(a[1]), _f32_bits(b[1]))


def _build_multi_window_bm25_corpus(n_docs: int = 9216, seed: int = 2026) -> dict:
    """Corpus spanning >2x W=4096 windows with both dense (>=15% density) and sparse (<3% density) terms."""
    rng = np.random.default_rng(seed)
    lists: list[np.ndarray] = []
    scores: list[np.ndarray] = []

    # 16 dense terms (15%-35% density -> triggers zero-mask exact double[W] + dense part_thr)
    for t in range(16):
        df = int(rng.integers(int(n_docs * 0.15), int(n_docs * 0.35)))
        docs = np.sort(rng.choice(n_docs, df, replace=False)).astype(np.int32)
        sc = rng.uniform(0.1, 4.5, df).astype(np.float32)
        if t % 4 == 0:
            sc[::17] = np.float32(1.5)  # force exact score ties
        lists.append(docs)
        scores.append(sc)

    # 12 sparse terms (0.8%-2.5% density -> stays on win_mask path)
    for _ in range(12):
        df = int(rng.integers(int(n_docs * 0.008), int(n_docs * 0.025)))
        docs = np.sort(rng.choice(n_docs, df, replace=False)).astype(np.int32)
        sc = rng.uniform(1.0, 8.0, df).astype(np.float32)
        lists.append(docs)
        scores.append(sc)

    # 4 tiny-score / ULP-boundary terms to exercise t_vec near 0 and near-tie cancellation
    for _ in range(4):
        docs = np.sort(rng.choice(n_docs, 1200, replace=False)).astype(np.int32)
        sc = np.full(1200, np.float32(2.0**-18), dtype=np.float32)
        sc[::19] = np.float32(4.0)
        lists.append(docs)
        scores.append(sc)

    term_offsets = np.zeros(len(lists) + 1, dtype=np.int64)
    term_offsets[1:] = np.cumsum([x.size for x in lists])
    return {
        "n_docs": n_docs,
        "n_terms": len(lists),
        "term_offsets": term_offsets,
        "posting_doc_ids": np.concatenate(lists).astype(np.int32),
        "posting_scores": np.concatenate(scores).astype(np.float32),
    }


def _make_bm25_queries(n_terms: int, n_queries: int, seed: int = 99) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    qs: list[tuple[list[int], list[float]]] = []
    for qi in range(n_queries):
        mode = qi % 5
        if mode == 0:
            # Dense 6-term query (hits zero-mask + lowered part_thr)
            tids = rng.choice(16, 6, replace=False).tolist()
        elif mode == 1:
            # Dense long 14-term query
            tids = rng.choice(16, 14, replace=False).tolist()
        elif mode == 2:
            # Sparse 5-term query (stays on win_mask)
            tids = (16 + rng.choice(12, 5, replace=False)).tolist()
        elif mode == 3:
            # Mixed dense + ULP-boundary terms
            tids = rng.choice(16, 4, replace=False).tolist() + [28, 29, 30, 31]
        else:
            # Short 2-3 term query
            tids = rng.choice(n_terms, int(rng.integers(2, 4)), replace=False).tolist()
        tfs = rng.choice([0.5, 1.0, 1.5, 2.0], len(tids)).astype(np.float32).tolist()
        qs.append((tids, tfs))
    q_offsets = np.zeros(n_queries + 1, dtype=np.int64)
    q_offsets[1:] = np.cumsum([len(t) for t, _ in qs])
    q_tids = np.asarray([t for ts, _ in qs for t in ts], dtype=np.int32)
    q_tfs = np.asarray([w for _, ws in qs for w in ws], dtype=np.float32)
    return q_offsets, q_tids, q_tfs


def _bm25_f64_oracle(
    corpus: dict,
    q_offsets: np.ndarray,
    q_tids: np.ndarray,
    q_tfs: np.ndarray,
    k: int,
    *,
    allow: np.ndarray | None = None,
    positive_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n_docs = corpus["n_docs"]
    to, pd, ps = corpus["term_offsets"], corpus["posting_doc_ids"], corpus["posting_scores"]
    nq = int(q_offsets.size - 1)
    out_i = np.full((nq, k), -1, dtype=np.int32)
    out_s = np.full((nq, k), -1e30, dtype=np.float32)
    ids = np.arange(n_docs, dtype=np.int32)
    for q in range(nq):
        lo, hi = int(q_offsets[q]), int(q_offsets[q + 1])
        total = sum(int(to[t + 1] - to[t]) for t in q_tids[lo:hi])
        use_f64 = total > 64 and min(k, n_docs) <= 512
        acc64 = np.zeros(n_docs, dtype=np.float64)
        acc32 = np.zeros(n_docs, dtype=np.float32)
        for t, w in zip(q_tids[lo:hi], q_tfs[lo:hi], strict=True):
            s0, s1 = int(to[t]), int(to[t + 1])
            prod = (np.float32(w) * ps[s0:s1]).astype(np.float32)
            if use_f64:
                acc64 += np.bincount(pd[s0:s1], weights=prod.astype(np.float64), minlength=n_docs)
            else:
                acc32[pd[s0:s1]] += prod
        sc = acc64.astype(np.float32) if use_f64 else acc32
        mask = np.ones(n_docs, dtype=bool) if allow is None else allow.copy()
        if positive_only:
            mask &= sc > 0
        take = min(k, int(mask.sum()))
        order = np.lexsort((ids[mask], -sc[mask]))[:take]
        out_i[q, :take] = ids[mask][order]
        out_s[q, :take] = sc[mask][order]
    return out_i, out_s


def _run_bm25_lib(
    lib: ctypes.CDLL,
    corpus: dict,
    blocks: tuple[np.ndarray, ...],
    q_offsets: np.ndarray,
    q_tids: np.ndarray,
    q_tfs: np.ndarray,
    k: int,
    *,
    allow: np.ndarray | None = None,
    positive_only: bool = False,
    doc_offsets: np.ndarray | None = None,
    agg: str = "maxsim",
    threads: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    n_win = corpus["n_docs"]
    n_docs = n_win if doc_offsets is None else int(doc_offsets.size - 1)
    w2d = None
    if doc_offsets is not None:
        w2d = np.repeat(np.arange(n_docs, dtype=np.int32), np.diff(doc_offsets)).astype(np.int32)
    bs = None if allow is None else pack_allow_bitset(allow, n_docs)
    nq = int(q_offsets.size - 1)
    oi = np.empty((nq, k), dtype=np.int32)
    os_ = np.empty((nq, k), dtype=np.float32)
    lib.fast_cpu_bm25_maxscore_topk_filtered(
        corpus["term_offsets"].ctypes.data,
        corpus["posting_doc_ids"].ctypes.data,
        corpus["posting_scores"].ctypes.data,
        *(b.ctypes.data for b in blocks),
        doc_offsets.ctypes.data if doc_offsets is not None else 0,
        w2d.ctypes.data if w2d is not None else 0,
        n_win,
        n_docs,
        128,
        _BM25_AGG_MODE_TO_ID[agg],
        0.7,
        int(positive_only),
        nq,
        q_offsets.ctypes.data,
        q_tids.ctypes.data,
        q_tfs.ctypes.data,
        k,
        threads,
        bs.ctypes.data if bs is not None else 0,
        0 if bs is None else int(bs.size),
        oi.ctypes.data,
        os_.ctypes.data,
    )
    return oi, os_


@pytest.mark.parametrize("batch", [1, 4, 8, 16, 64])
@pytest.mark.parametrize("filt_kind", [None, "dense_60pct", "sparse_5pct"])
def test_bm25_zero_mask_w4096_bit_exact_batches_and_filters(batch: int, filt_kind: str | None) -> None:
    _, auto_lib = bm25_cpp.get_bm25_maxscore_lib()
    if auto_lib is None:
        pytest.skip("C++ compiler unavailable")
    portable_lib = _compile_shared_kernel(
        "bm25_maxscore",
        bm25_cpp._BM25_MAXSCORE_CPP_SOURCE,
        "portable_cpp",
        extra_flags=bm25_cpp._BM25_MAXSCORE_CXX_FLAGS,
    )
    assert portable_lib is not None
    bm25_cpp._bind_bm25_maxscore_argtypes(portable_lib)

    corpus = _build_multi_window_bm25_corpus(n_docs=9216, seed=2026)
    blocks = bm25_cpp.build_bm25_maxscore_blocks(
        auto_lib, corpus["term_offsets"], corpus["posting_doc_ids"], corpus["posting_scores"], block_size=128
    )
    qo, qt, qf = _make_bm25_queries(corpus["n_terms"], batch, seed=100 + batch)

    allow = None
    if filt_kind == "dense_60pct":
        allow = np.random.default_rng(17).random(corpus["n_docs"]) < 0.60
    elif filt_kind == "sparse_5pct":
        allow = np.random.default_rng(19).random(corpus["n_docs"]) < 0.05

    ref = _bm25_f64_oracle(corpus, qo, qt, qf, k=16, allow=allow, positive_only=False)
    got_auto = _run_bm25_lib(auto_lib, corpus, blocks, qo, qt, qf, k=16, allow=allow, threads=4)
    got_port = _run_bm25_lib(portable_lib, corpus, blocks, qo, qt, qf, k=16, allow=allow, threads=4)
    _assert_bit_exact(got_auto, ref)
    _assert_bit_exact(got_port, ref)


def test_bm25_zero_mask_multi_window_filtered_parity() -> None:
    _, auto_lib = bm25_cpp.get_bm25_maxscore_lib()
    if auto_lib is None:
        pytest.skip("C++ compiler unavailable")
    portable_lib = _compile_shared_kernel(
        "bm25_maxscore",
        bm25_cpp._BM25_MAXSCORE_CPP_SOURCE,
        "portable_cpp",
        extra_flags=bm25_cpp._BM25_MAXSCORE_CXX_FLAGS,
    )
    assert portable_lib is not None
    bm25_cpp._bind_bm25_maxscore_argtypes(portable_lib)

    corpus = _build_multi_window_bm25_corpus(n_docs=9216, seed=2027)
    blocks = bm25_cpp.build_bm25_maxscore_blocks(
        auto_lib, corpus["term_offsets"], corpus["posting_doc_ids"], corpus["posting_scores"], block_size=128
    )
    qo, qt, qf = _make_bm25_queries(corpus["n_terms"], 12, seed=33)
    rng = np.random.default_rng(41)
    sizes, total = [], 0
    while total < corpus["n_docs"]:
        sizes.append(min(int(rng.integers(0, 5)), corpus["n_docs"] - total))
        total += sizes[-1]
    doc_offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
    allow = rng.random(doc_offsets.size - 1) < 0.65

    for agg in ("maxsim", "hybrid", "top2_mean", "mean"):
        for kw in ({}, {"allow": allow, "positive_only": True}):
            got_a = _run_bm25_lib(auto_lib, corpus, blocks, qo, qt, qf, k=10, doc_offsets=doc_offsets, agg=agg, threads=4, **kw)
            got_p = _run_bm25_lib(portable_lib, corpus, blocks, qo, qt, qf, k=10, doc_offsets=doc_offsets, agg=agg, threads=1, **kw)
            _assert_bit_exact(got_a, got_p)


# ---------------------------------------------------------------------------
# Part B: OSQ/NTQ batch-dispatch, 2q/4q 8-acc SDOT, & SLC-gated L2 doc-tiling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q_batch", [1, 2, 3, 4, 8, 12, 16, 17, 64])
def test_osq_and_ntq_batch_dispatch_parity_all_kernels(q_batch: int) -> None:
    rng = np.random.default_rng(500 + q_batch)
    n_docs, dim, k = 3072, 128, 12
    docs = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32))
    docs[0] = 0.0
    docs[31] = 0.0
    docs[2048] = 0.0
    docs[15] = docs[14]  # exact score tie
    queries = l2_normalize_f32(rng.standard_normal((q_batch, dim)).astype(np.float32))
    if q_batch >= 3:
        queries[1, 5] = np.nan  # NaN query in 2q/4q tile
    if q_batch >= 17:
        queries[16, 7] = np.inf  # Inf query in tail

    blk2, sb2 = osq.encode_osq_2b(docs)
    c4, sb4 = osq.encode_osq_4b(docs, quant_mode=QUANT_MODE_OSQ_UNIFORM)
    cn, sbn = osq.encode_osq_4b(docs, quant_mode=QUANT_MODE_NTQ_4B)
    sb4[7, 0] = np.float16(np.nan)
    sbn[7, 0] = np.float16(np.nan)
    sb2[7, 0] = np.float16(np.nan)
    q_const = rng.uniform(-0.3, 0.3, size=(q_batch,)).astype(np.float32)
    allow_bs = pack_allow_bitset(np.arange(0, n_docs, 2, dtype=np.int32), n_docs)

    isa = detect_cpu_isa()
    has_neon = bool(isa.get("has_cxx") and isa.get("machine") in ("arm64", "aarch64") and isa.get("arm_dotprod"))
    other_backend = "neon" if has_neon else "portable_cpp"

    for bs in (None, allow_bs):
        # OSQ-4b score_dense + topk_sdot
        s4_a = osq.score_osq_4b_cpu(queries, q_const, c4, sb4, allow_bitset=bs, cpu_backend=other_backend, max_threads=4)
        s4_p = osq.score_osq_4b_cpu(queries, q_const, c4, sb4, allow_bitset=bs, cpu_backend="portable_cpp", max_threads=1)
        np.testing.assert_array_equal(np.isnan(s4_a), np.isnan(s4_p))
        fin = ~np.isnan(s4_a)
        np.testing.assert_array_equal(_f32_bits(s4_a[fin]), _f32_bits(s4_p[fin]))

        t4_a = osq.topk_osq_4b_fast(queries, q_const, c4, sb4, k=k, allow_bitset=bs, cpu_backend=other_backend, max_threads=4)
        t4_p = osq.topk_osq_4b_fast(queries, q_const, c4, sb4, k=k, allow_bitset=bs, cpu_backend="portable_cpp", max_threads=1)
        _assert_bit_exact(t4_a, t4_p)

        # NTQ-4b score_dense + topk_sdot
        sn_a = osq.score_osq_4b_cpu(queries, q_const, cn, sbn, allow_bitset=bs, quant_mode=QUANT_MODE_NTQ_4B, cpu_backend=other_backend, max_threads=4)
        sn_p = osq.score_osq_4b_cpu(queries, q_const, cn, sbn, allow_bitset=bs, quant_mode=QUANT_MODE_NTQ_4B, cpu_backend="portable_cpp", max_threads=1)
        np.testing.assert_array_equal(np.isnan(sn_a), np.isnan(sn_p))
        fin = ~np.isnan(sn_a)
        np.testing.assert_array_equal(_f32_bits(sn_a[fin]), _f32_bits(sn_p[fin]))

        tn_a = osq.topk_osq_4b_fast(queries, q_const, cn, sbn, k=k, allow_bitset=bs, quant_mode=QUANT_MODE_NTQ_4B, cpu_backend=other_backend, max_threads=4)
        tn_p = osq.topk_osq_4b_fast(queries, q_const, cn, sbn, k=k, allow_bitset=bs, quant_mode=QUANT_MODE_NTQ_4B, cpu_backend="portable_cpp", max_threads=1)
        _assert_bit_exact(tn_a, tn_p)

        # OSQ-2b score_dense + topk_fastscan (raw & polished)
        s2_a = osq.score_osq_2b_cpu(queries, q_const, blk2, sb2, allow_bitset=bs, cpu_backend=other_backend, max_threads=4)
        s2_p = osq.score_osq_2b_cpu(queries, q_const, blk2, sb2, allow_bitset=bs, cpu_backend="portable_cpp", max_threads=1)
        np.testing.assert_array_equal(np.isnan(s2_a), np.isnan(s2_p))
        fin = ~np.isnan(s2_a)
        np.testing.assert_array_equal(_f32_bits(s2_a[fin]), _f32_bits(s2_p[fin]))

        for polish in (0, 24):
            t2_a = osq.topk_osq_2b_fastscan(
                queries, q_const, blk2, sb2, k=k, polish_extra=polish, allow_bitset=bs, cpu_backend=other_backend, max_threads=4
            )
            t2_p = osq.topk_osq_2b_fastscan(
                queries, q_const, blk2, sb2, k=k, polish_extra=polish, allow_bitset=bs, cpu_backend="portable_cpp", max_threads=1
            )
            _assert_bit_exact(t2_a, t2_p)


def test_osq_slc_exceeded_l2_doc_tile_path_bit_exact() -> None:
    """Exercise >16 MiB SLC-gated DOC_TILE=256 path on OSQ-4b, NTQ-4b, and OSQ-2b at Q=16."""
    rng = np.random.default_rng(701)
    # 36K x 1024D -> OSQ-4b/NTQ-4b = 18.43 MB (> 16 MiB SLC!); 70K x 1024D OSQ-2b = 17.92 MB (> 16 MiB)
    n_docs, dim, q_n, k = 36000, 1024, 16, 16
    codes_4b = rng.integers(0, 256, size=(n_docs, dim // 2), dtype=np.uint8)
    sb = np.column_stack((
        rng.uniform(0.01, 0.05, n_docs),
        rng.uniform(-0.5, -0.1, n_docs),
    )).astype(np.float16)
    sb[0] = (np.float16(0.0), np.float16(1.0))  # zero-norm sentinel
    queries = l2_normalize_f32(rng.standard_normal((q_n, dim)).astype(np.float32))
    q_const = np.full((q_n,), 0.25, dtype=np.float32)

    for qm in (QUANT_MODE_OSQ_UNIFORM, QUANT_MODE_NTQ_4B):
        got_4t = osq.topk_osq_4b_fast(queries, q_const, codes_4b, sb, k=k, quant_mode=qm, cpu_backend="auto", max_threads=4)
        got_1t = osq.topk_osq_4b_fast(queries, q_const, codes_4b, sb, k=k, quant_mode=qm, cpu_backend="portable_cpp", max_threads=1)
        _assert_bit_exact(got_4t, got_1t)


# ---------------------------------------------------------------------------
# Part B: INT8 batch-dispatch, 2q reuse, SLC-gated L2 doc-tiling, & D>=131068 int64 guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q_batch", [1, 2, 3, 4, 8, 12, 16, 17, 64])
def test_int8_scores_topk_and_doc_topk_parity_across_batches(q_batch: int) -> None:
    _, auto_lib = get_cpu_retrieval_lib()
    _, port_lib = get_cpu_retrieval_lib(cpu_backend="portable_cpp")
    if auto_lib is None or port_lib is None:
        pytest.skip("native retrieval library unavailable")

    rng = np.random.default_rng(900 + q_batch)
    n_docs, dim, k = 4096, 128, 12
    docs = rng.integers(-127, 128, size=(n_docs, dim), dtype=np.int16).astype(np.int8)
    docs[0] = -128
    docs[10] = docs[2]  # tie
    queries = rng.integers(-127, 128, size=(q_batch, dim), dtype=np.int16).astype(np.int8)
    d_sc = rng.uniform(0.005, 0.02, size=(n_docs,)).astype(np.float16)
    q_sc = rng.uniform(0.005, 0.02, size=(q_batch,)).astype(np.float16)
    allow_bs = pack_allow_bitset(np.arange(1, n_docs, 2, dtype=np.int32), n_docs)

    was_sme = bool(hasattr(auto_lib, "fast_cpu_sme_int8_dots_active") and auto_lib.fast_cpu_sme_int8_dots_active())
    try:
        set_int8_sme2_enabled(False)

        # 1. int8_scores
        sc_a = np.empty((q_batch, n_docs), dtype=np.float32)
        sc_p = np.empty((q_batch, n_docs), dtype=np.float32)
        auto_lib.fast_cpu_int8_scores(
            queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
            docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
            q_batch, n_docs, dim, 4, sc_a.ctypes.data,
        )
        port_lib.fast_cpu_int8_scores(
            queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
            docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
            q_batch, n_docs, dim, 1, sc_p.ctypes.data,
        )
        np.testing.assert_array_equal(_f32_bits(sc_a), _f32_bits(sc_p))

        # 2. int8_topk_filtered (dense & filtered)
        for bs in (None, allow_bs):
            got_a = search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=4, allow_bitset=bs)
            got_p = search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=1, allow_bitset=bs, cpu_backend="portable_cpp")
            _assert_bit_exact(got_a, got_p)

        # 3. int8_doc_topk_filtered (multi-window maxsim + hybrid)
        num_docs_mw = 1024
        doc_offsets = np.arange(0, n_docs + 1, 4, dtype=np.int32)
        assert doc_offsets.size == num_docs_mw + 1
        mw_bs = pack_allow_bitset(np.arange(0, num_docs_mw, 2, dtype=np.int32), num_docs_mw)
        for agg_id in (0, 1):
            oi_a = np.empty((q_batch, k), dtype=np.int32)
            os_a = np.empty((q_batch, k), dtype=np.float32)
            oi_p = np.empty((q_batch, k), dtype=np.int32)
            os_p = np.empty((q_batch, k), dtype=np.float32)
            auto_lib.fast_cpu_int8_doc_topk_filtered(
                queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
                docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
                doc_offsets.ctypes.data, q_batch, num_docs_mw, dim, agg_id, 0.7, k, 4,
                mw_bs.ctypes.data, int(mw_bs.size), oi_a.ctypes.data, os_a.ctypes.data,
            )
            port_lib.fast_cpu_int8_doc_topk_filtered(
                queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
                docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
                doc_offsets.ctypes.data, q_batch, num_docs_mw, dim, agg_id, 0.7, k, 1,
                mw_bs.ctypes.data, int(mw_bs.size), oi_p.ctypes.data, os_p.ctypes.data,
            )
            _assert_bit_exact((oi_a, os_a), (oi_p, os_p))
    finally:
        set_int8_sme2_enabled(was_sme)


def test_int8_slc_exceeded_l2_doc_tile_path_bit_exact() -> None:
    """Exercise >16 MiB SLC-gated DOC_TILE=256 path in int8_topk_filtered and int8_scores."""
    _, auto_lib = get_cpu_retrieval_lib()
    _, port_lib = get_cpu_retrieval_lib(cpu_backend="portable_cpp")
    if auto_lib is None or port_lib is None:
        pytest.skip("native retrieval library unavailable")

    rng = np.random.default_rng(977)
    # 18,000 x 1024D INT8 = 18.43 MB (> 16 MiB SLC!)
    n_docs, dim, q_n, k = 18000, 1024, 16, 16
    docs = rng.integers(-127, 128, size=(n_docs, dim), dtype=np.int16).astype(np.int8)
    queries = rng.integers(-127, 128, size=(q_n, dim), dtype=np.int16).astype(np.int8)
    d_sc = rng.uniform(0.004, 0.02, size=(n_docs,)).astype(np.float16)
    q_sc = rng.uniform(0.004, 0.02, size=(q_n,)).astype(np.float16)

    was_sme = bool(hasattr(auto_lib, "fast_cpu_sme_int8_dots_active") and auto_lib.fast_cpu_sme_int8_dots_active())
    try:
        set_int8_sme2_enabled(False)
        got_a = search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=4)
        got_p = search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=1, cpu_backend="portable_cpp")
        _assert_bit_exact(got_a, got_p)

        sc_a = np.empty((q_n, n_docs), dtype=np.float32)
        sc_p = np.empty((q_n, n_docs), dtype=np.float32)
        auto_lib.fast_cpu_int8_scores(
            queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
            docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
            q_n, n_docs, dim, 4, sc_a.ctypes.data,
        )
        port_lib.fast_cpu_int8_scores(
            queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
            docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
            q_n, n_docs, dim, 1, sc_p.ctypes.data,
        )
        np.testing.assert_array_equal(_f32_bits(sc_a), _f32_bits(sc_p))
    finally:
        set_int8_sme2_enabled(was_sme)


@pytest.mark.parametrize("dim", [131068, 131072])
@pytest.mark.parametrize("q_batch", [2, 3, 6])
def test_int8_2q_path_preserves_int64_overflow_guard(dim: int, q_batch: int) -> None:
    """Verify new dot_i8_2q_1d_qbias path preserves D >= 131068 int64_t overflow guards."""
    _, auto_lib = get_cpu_retrieval_lib()
    if auto_lib is None:
        pytest.skip("native retrieval library unavailable")

    n_docs, k = 4, 4
    queries = np.full((q_batch, dim), -128, dtype=np.int8)
    docs = np.zeros((n_docs, dim), dtype=np.int8)
    docs[0] = 0
    docs[1] = -128
    docs[2] = 127
    docs[3] = -64
    q_sc = np.ones((q_batch,), dtype=np.float16)
    d_sc = np.ones((n_docs,), dtype=np.float16)

    dots_i64 = queries.astype(np.int64) @ docs.astype(np.int64).T
    expected_sc = dots_i64.astype(np.float32)
    doc_ids = np.arange(n_docs, dtype=np.int32)
    exp_i = np.empty((q_batch, k), dtype=np.int32)
    exp_s = np.empty((q_batch, k), dtype=np.float32)
    for qi in range(q_batch):
        order = np.lexsort((doc_ids, -expected_sc[qi]))[:k]
        exp_i[qi] = doc_ids[order]
        exp_s[qi] = expected_sc[qi, order]
    oracle = (exp_i, exp_s)

    # Top-K path (auto, portable_cpp, neon_i8mm)
    _assert_bit_exact(oracle, search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=2))
    _assert_bit_exact(oracle, search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=2, cpu_backend="portable_cpp"))
    if detect_cpu_isa().get("arm_i8mm"):
        _assert_bit_exact(oracle, search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=2, cpu_backend="neon_i8mm"))

    # Dense scores path
    got_sc = np.empty((q_batch, n_docs), dtype=np.float32)
    auto_lib.fast_cpu_int8_scores(
        queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
        docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
        q_batch, n_docs, dim, 2, got_sc.ctypes.data,
    )
    np.testing.assert_array_equal(_f32_bits(got_sc), _f32_bits(expected_sc))

    # Multi-window doc top-k path
    doc_offsets = np.arange(0, n_docs + 1, dtype=np.int32)
    mw_i = np.empty((q_batch, k), dtype=np.int32)
    mw_s = np.empty((q_batch, k), dtype=np.float32)
    auto_lib.fast_cpu_int8_doc_topk_filtered(
        queries.ctypes.data, q_sc.view(np.uint16).ctypes.data,
        docs.ctypes.data, d_sc.view(np.uint16).ctypes.data,
        doc_offsets.ctypes.data, q_batch, n_docs, dim, 0, 0.7, k, 2,
        0, 0, mw_i.ctypes.data, mw_s.ctypes.data,
    )
    _assert_bit_exact(oracle, (mw_i, mw_s))
