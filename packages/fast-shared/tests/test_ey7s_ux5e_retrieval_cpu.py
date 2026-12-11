"""Pure-CPU tests for fs-ey7s (NEON FP16 rerank + outer-Q IVFPQ4D) and fs-ux5e (batched MaxSim + 64 MiB chunking)."""

from __future__ import annotations

import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

from fast_shared import cpu_kernels as ck
from fast_shared import retrieval_index as ri
from fast_shared import vpack_compressed as vc
from fast_shared.retrieval_index import (
    CompactRetrievalIndex,
    _exact_fp16_maxsim_small_bypass,
    search_engine_compressed_vectors,
)
from fast_shared.vpack_compressed import CompressedVPackIndex
from fast_shared.vpack_ivf import IVFPQ4DIndex


def _unit_vecs(rng: np.random.Generator, *shape: int) -> np.ndarray:
    x = rng.standard_normal(shape).astype(np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.where(norms > 0.0, norms, np.float32(1.0))
    return (x / norms).astype(np.float32)


def _numpy_dense_fp16_rerank_ref(
    q_f32: np.ndarray,
    rr_f16: np.ndarray,
    cand_ids: np.ndarray,
    k: int | None,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    q2 = q_f32[None, :] if q_f32.ndim == 1 else q_f32
    c2 = cand_ids[None, :] if cand_ids.ndim == 1 else cand_ids
    if c2.shape[0] == 1 and q2.shape[0] > 1:
        c2 = np.broadcast_to(c2, (q2.shape[0], c2.shape[1]))
    q_n = int(q2.shape[0])
    n_docs = int(rr_f16.shape[0])
    n_c = int(c2.shape[1])
    if k is None:
        out_s = np.full((q_n, n_c), np.float32(-1e30), dtype=np.float32)
        for qi in range(q_n):
            row_c = c2[qi]
            vm = (row_c >= 0) & (row_c < n_docs)
            if bool(np.any(vm)):
                vc_ids = row_c[vm]
                out_s[qi, vm] = (rr_f16[vc_ids].astype(np.float32) @ q2[qi]).astype(np.float32)
        return out_s[0] if q_f32.ndim == 1 else out_s

    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), np.float32(-1e30), dtype=np.float32)
    for qi in range(q_n):
        row_c = c2[qi]
        valid_c = row_c[(row_c >= 0) & (row_c < n_docs)]
        nv = int(valid_c.size)
        if nv == 0:
            continue
        sc_c = (rr_f16[valid_c].astype(np.float32) @ q2[qi]).astype(np.float32)
        take = min(k, nv)
        order = np.lexsort((valid_c, -sc_c))[:take]
        out_i[qi, :take] = valid_c[order]
        out_s[qi, :take] = sc_c[order]
    return (out_i[0], out_s[0]) if q_f32.ndim == 1 else (out_i, out_s)


# ---------------------------------------------------------------------------
# 1. fs-ey7s: Fused C++17 NEON/Multi-ISA Dense FP16 Candidate Rerank
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 7, 16, 32, 128, 384, 1024])
@pytest.mark.parametrize("q_n,r_n,k", [(1, 13, 5), (4, 32, 10), (16, 64, 10), (1, 300, 12), (0, 16, 5), (4, 0, 5)])
def test_dense_fp16_rerank_candidates_parity_all_backends(dim: int, q_n: int, r_n: int, k: int) -> None:
    rng = np.random.default_rng(1000 + dim * 31 + q_n * 7 + r_n)
    n_docs = max(320, r_n + 16)
    rr_f16 = _unit_vecs(rng, n_docs, dim).astype(np.float16)
    q_f32 = _unit_vecs(rng, q_n, dim) if q_n > 0 else np.empty((0, dim), dtype=np.float32)
    cands = (
        rng.integers(0, n_docs, size=(q_n, r_n), dtype=np.int32)
        if (q_n > 0 and r_n > 0)
        else np.empty((q_n, r_n), dtype=np.int32)
    )

    ref_i, ref_s = _numpy_dense_fp16_rerank_ref(q_f32, rr_f16, cands, k)
    ref_scores_only = _numpy_dense_fp16_rerank_ref(q_f32, rr_f16, cands, None)

    for backend in ("auto", "portable_cpp", "numpy"):
        for thr in (1, 4):
            got_i, got_s = ck.rerank_dense_fp16_candidates_fast(
                q_f32, rr_f16, cands, k=k, cpu_backend=backend, max_threads=thr
            )
            assert got_i.shape == (q_n, k) and got_i.dtype == np.int32
            assert got_s.shape == (q_n, k) and got_s.dtype == np.float32
            assert np.array_equal(got_i, ref_i), f"ID mismatch backend={backend} thr={thr} D={dim} Q={q_n}"
            if got_s.size > 0:
                np.testing.assert_allclose(got_s, ref_s, atol=1e-5, rtol=0.0)

            got_sc = ck.rerank_dense_fp16_candidates_fast(
                q_f32, rr_f16, cands, k=None, cpu_backend=backend, max_threads=thr
            )
            assert got_sc.shape == (q_n, r_n) and got_sc.dtype == np.float32
            if got_sc.size > 0:
                np.testing.assert_allclose(got_sc, ref_scores_only, atol=1e-5, rtol=0.0)


def test_dense_fp16_rerank_sentinels_zero_norm_nan_ties_and_1d() -> None:
    dim = 128
    n_docs = 40
    rng = np.random.default_rng(77)
    rr_f16 = _unit_vecs(rng, n_docs, dim).astype(np.float16)

    # Doc 3: zero-norm vector (||d||=0 -> dot=0.0), Doc 5: NaN vector
    rr_f16[3] = np.float16(0.0)
    rr_f16[5, 17] = np.float16(np.nan)
    # Docs 10..19: exact ties (identical unit vector)
    tie_vec = np.zeros((dim,), dtype=np.float16)
    tie_vec[0] = np.float16(1.0)
    rr_f16[10:20] = tie_vec

    # Query 0: aligned with tie_vec -> exact ties on 10..19; Query 1: negative of non-tie + zero-norm doc 3; Query 2: NaN query
    q = np.zeros((3, dim), dtype=np.float32)
    q[0, 0] = 1.0
    q[1] = -rr_f16[0].astype(np.float32)
    q[2, 4] = np.nan

    # Reverse-ordered candidates with -1 & out-of-range sentinels + NaN doc 5 + zero-norm doc 3
    row0 = np.array([-1, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 5, 3, 999, -5], dtype=np.int32)
    row1 = np.array([-1, 5, 0, 3, -1, 40, -1, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    row2 = np.array([7, 2, -1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    cands = np.stack([row0, row1, row2], axis=0)

    ref_i, ref_s = _numpy_dense_fp16_rerank_ref(q, rr_f16, cands, 6)
    for backend in ("auto", "portable_cpp", "numpy"):
        got_i, got_s = ck.rerank_dense_fp16_candidates_fast(q, rr_f16, cands, k=6, cpu_backend=backend, max_threads=2)
        assert np.array_equal(got_i, ref_i), f"mismatch on {backend}: got={got_i} ref={ref_i}"
        # Row 0: smallest tied IDs [10, 11, 12, 13, 14, 15] deterministically win!
        assert np.array_equal(got_i[0], np.array([10, 11, 12, 13, 14, 15], dtype=np.int32))
        # Row 1: zero-norm doc 3 (score 0.0) beats doc 0 (score -1.0) which beats NaN doc 5, tail is (-1, -1e30)
        assert got_i[1, 0] == 3 and got_s[1, 0] == pytest.approx(0.0, abs=1e-6)
        assert got_i[1, 1] == 0 and got_s[1, 1] < -0.5
        assert got_i[1, 2] == 5 and np.isnan(got_s[1, 2])
        assert np.all(got_i[1, 3:] == -1) and np.all(got_s[1, 3:] == np.float32(-1e30))
        # Row 2: all valid docs produce NaN, sorted deterministically by ascending doc_id [0, 2, 5, 7, -1, -1]
        assert np.array_equal(got_i[2], np.array([0, 2, 5, 7, -1, -1], dtype=np.int32))
        assert np.all(np.isnan(got_s[2, :4]))
        assert np.all(got_s[2, 4:] == np.float32(-1e30))

        # Score-only mode preserves sentinel -1e30 and exact NaN / zero-norm
        sc_only = ck.rerank_dense_fp16_candidates_fast(q, rr_f16, cands, k=None, cpu_backend=backend, max_threads=2)
        assert sc_only[0, 0] == np.float32(-1e30) and sc_only[0, 13] == np.float32(-1e30)
        assert np.isnan(sc_only[0, 11])
        assert sc_only[0, 12] == pytest.approx(0.0, abs=1e-6)

    # 1D query + 1D cand_ids and broadcast 1D cand_ids over 2D query
    i1, s1 = ck.rerank_dense_fp16_candidates_fast(q[0], rr_f16, row0, k=5)
    assert i1.shape == (5,) and np.array_equal(i1, np.array([10, 11, 12, 13, 14], dtype=np.int32))
    assert s1.shape == (5,)
    ib, sb = ck.rerank_dense_fp16_candidates_fast(q[:2], rr_f16, np.array([19, 10, 12, -1], dtype=np.int32), k=3)
    assert ib.shape == (2, 3) and sb.shape == (2, 3)
    assert np.array_equal(ib[0], np.array([10, 12, 19], dtype=np.int32))

    # Validation fail-closed checks
    with pytest.raises(ValueError, match="positive"):
        ck.rerank_dense_fp16_candidates_fast(q, rr_f16, cands, k=0)
    with pytest.raises(ValueError, match="dim"):
        ck.rerank_dense_fp16_candidates_fast(q[:, :64], rr_f16, cands, k=5)


def test_compact_binary_int8_fp16_rerank_and_4q_tiling_parity() -> None:
    rng = np.random.default_rng(202612)
    n_docs, dim = 512, 256
    docs = _unit_vecs(rng, n_docs, dim)
    queries = _unit_vecs(rng, 20, dim)
    allow_mask = rng.random(n_docs) < 0.45

    idx_auto = CompactRetrievalIndex(docs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="auto", max_threads=4)
    idx_port = CompactRetrievalIndex(docs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="portable_cpp", max_threads=1)
    idx_np = CompactRetrievalIndex(docs, mode="binary_int8", include_rerank_fp16=True, cpu_backend="numpy", max_threads=1)

    for q_sub in (queries[:1], queries[:4], queries[:5], queries[:16], queries):
        ia, sa = idx_auto.search(q_sub, k=10, rerank_top_r=96, rerank_top_f16=48)
        ip, sp = idx_port.search(q_sub, k=10, rerank_top_r=96, rerank_top_f16=48)
        in_, sn = idx_np.search(q_sub, k=10, rerank_top_r=96, rerank_top_f16=48)
        assert np.array_equal(ia, ip) and np.array_equal(ia, in_)
        np.testing.assert_allclose(sa, sp, atol=1e-5)
        np.testing.assert_allclose(sa, sn, atol=1e-5)

        # Filtered path
        fa, fsa = idx_auto.search(q_sub, k=10, rerank_top_r=96, rerank_top_f16=48, allow_mask=allow_mask)
        fp, fsp = idx_port.search(q_sub, k=10, rerank_top_r=96, rerank_top_f16=48, allow_mask=allow_mask)
        assert np.array_equal(fa, fp)
        np.testing.assert_allclose(fsa, fsp, atol=1e-5)

    # Doc-sharded L1-tiled 4-query Hamming + SIMD cutoff gather path (scan_n >= 2048, n_q_groups < workers)
    n_large = 2560
    docs_lg = _unit_vecs(rng, n_large, 256)
    q_lg = _unit_vecs(rng, 16, 256)
    mask_lg = rng.random(n_large) < 0.85  # scan_n > 2048 after filtering too
    idx_lg_mt = CompactRetrievalIndex(docs_lg, mode="binary_int8", include_rerank_fp16=True, cpu_backend="auto", max_threads=8)
    idx_lg_st = CompactRetrievalIndex(docs_lg, mode="binary_int8", include_rerank_fp16=True, cpu_backend="portable_cpp", max_threads=1)
    for am in (None, mask_lg):
        i_mt, s_mt = idx_lg_mt.search(q_lg, k=10, rerank_top_r=128, rerank_top_f16=64, allow_mask=am)
        i_st, s_st = idx_lg_st.search(q_lg, k=10, rerank_top_r=128, rerank_top_f16=64, allow_mask=am)
        assert np.array_equal(i_mt, i_st)
        np.testing.assert_allclose(s_mt, s_st, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. fs-ey7s: Outer-Q Parallelism & NEON Rerank in IVFPQ4DIndex.search
# ---------------------------------------------------------------------------


def test_ivfpq4d_outer_q_parallel_determinism_custom_ids_ties_and_filters() -> None:
    rng = np.random.default_rng(31415)
    n_docs, dim = 640, 128
    docs = _unit_vecs(rng, n_docs, dim)
    queries = _unit_vecs(rng, 24, dim)

    # A. Identity doc IDs: bit-exact identical across max_threads=1 vs 4 AND vs Q=1 serial loop!
    ivf = IVFPQ4DIndex.build(docs, nlist=16, kmeans_iters=6, pq_iters=6, include_rerank_fp16=True, max_threads=4)
    try:
        for nprobe in (4, 16):
            for rk in (0, 48):
                s1, i1 = ivf.search(queries, top_k=10, nprobe=nprobe, rerank_k=rk, max_threads=1)
                s4, i4 = ivf.search(queries, top_k=10, nprobe=nprobe, rerank_k=rk, max_threads=4)
                assert np.array_equal(i1, i4)
                np.testing.assert_array_equal(s1, s4)

                # Compare against Q=1 per-query search
                for qi in range(4):
                    sq, iq = ivf.search(queries[qi], top_k=10, nprobe=nprobe, rerank_k=rk, max_threads=1)
                    assert np.array_equal(iq, i4[qi])
                    np.testing.assert_allclose(sq, s4[qi], atol=1e-6)

        # Filtered IVF (both moderate 45% in-scan C++ bitset AND sparse 3% backfill)
        for sel in (0.45, 0.03):
            mask = rng.random(n_docs) < sel
            fs1, fi1 = ivf.search(queries, top_k=10, nprobe=4, rerank_k=32, allow_mask=mask, max_threads=1)
            fs4, fi4 = ivf.search(queries, top_k=10, nprobe=4, rerank_k=32, allow_mask=mask, max_threads=4)
            assert np.array_equal(fi1, fi4)
            np.testing.assert_allclose(fs1, fs4, atol=1e-6)
            valid = fi4 >= 0
            assert np.all(mask[fi4[valid]])

        # NumPy backend fallback exercises ThreadPoolExecutor outer-Q parallelism cleanly
        sn1, in1 = ivf.search(queries[:8], top_k=10, nprobe=4, rerank_k=32, cpu_backend="numpy", max_threads=1)
        sn4, in4 = ivf.search(queries[:8], top_k=10, nprobe=4, rerank_k=32, cpu_backend="numpy", max_threads=4)
        assert np.array_equal(in1, in4)
        np.testing.assert_allclose(sn1, sn4, atol=1e-6)
    finally:
        ivf.close()

    # B. Custom non-monotonic 64-bit doc IDs (> 2^32) + deterministic tie-breaking
    custom_ids = (np.int64(10_000_000_000) + rng.permutation(n_docs).astype(np.int64))
    ivf64 = IVFPQ4DIndex.build(
        docs, nlist=16, kmeans_iters=6, pq_iters=6, doc_ids=custom_ids, include_rerank_fp16=True, max_threads=4
    )
    try:
        s64_1, i64_1 = ivf64.search(queries[:16], top_k=10, nprobe=4, rerank_k=48, max_threads=1)
        s64_4, i64_4 = ivf64.search(queries[:16], top_k=10, nprobe=4, rerank_k=48, max_threads=4)
        assert i64_4.dtype == np.int64
        assert np.all(i64_4 >= np.int64(10_000_000_000))
        assert np.array_equal(i64_1, i64_4)
        np.testing.assert_array_equal(s64_1, s64_4)
    finally:
        ivf64.close()

    # C. Exact tied vectors: smallest doc_id wins deterministically across Q=16, max_threads=1 vs 4
    tie_docs = np.zeros((128, dim), dtype=np.float32)
    tie_docs[:, 0] = 1.0
    ivf_tie = IVFPQ4DIndex.build(tie_docs, nlist=4, kmeans_iters=2, pq_iters=2, include_rerank_fp16=True, max_threads=4)
    try:
        q_tie = np.tile(tie_docs[0], (8, 1))
        _, it1 = ivf_tie.search(q_tie, top_k=5, nprobe=4, rerank_k=32, max_threads=1)
        _, it4 = ivf_tie.search(q_tie, top_k=5, nprobe=4, rerank_k=32, max_threads=4)
        assert np.array_equal(it1, it4)
        assert np.all(it4 == np.arange(5, dtype=np.int64)[None, :])
    finally:
        ivf_tie.close()


# ---------------------------------------------------------------------------
# 3. fs-ux5e: <= 64 MiB all_sims Chunking + Batched Metal MaxSim Wiring (Pure CPU)
# ---------------------------------------------------------------------------


def test_exact_fp16_maxsim_small_bypass_64mib_chunking_and_ties() -> None:
    rng = np.random.default_rng(42)
    n_docs, dim = 24, 128
    lens = rng.integers(0, 12, size=(n_docs,), dtype=np.int32)
    lens[0] = 0  # explicit empty doc
    lens[3] = 0
    lens[1] = 5
    offs = np.zeros((n_docs + 1,), dtype=np.int32)
    np.cumsum(lens, out=offs[1:])
    rr_f16 = _unit_vecs(rng, int(offs[-1]), dim).astype(np.float16)
    q3 = _unit_vecs(rng, 16, 12, dim)

    ref_i, ref_s = _exact_fp16_maxsim_small_bypass(q3, rr_f16, offs, 10, max_all_sims_bytes=64 * 1024 * 1024)
    # Force multi-chunk over B_q
    qi_i, qi_s = _exact_fp16_maxsim_small_bypass(q3, rr_f16, offs, 10, max_all_sims_bytes=8192)
    # Force multi-chunk over Q_toks (even 1 query > cap!)
    qt_i, qt_s = _exact_fp16_maxsim_small_bypass(q3, rr_f16, offs, 10, max_all_sims_bytes=1024)

    assert np.array_equal(ref_i, qi_i) and np.allclose(ref_s, qi_s, atol=1e-6)
    assert np.array_equal(ref_i, qt_i) and np.allclose(ref_s, qt_s, atol=1e-5)

    # q_toks == 0: deterministic tie-break on smallest non-empty doc IDs (never arbitrary argpartition!)
    q_empty = np.empty((4, 0, dim), dtype=np.float32)
    ei, es = _exact_fp16_maxsim_small_bypass(q_empty, rr_f16, offs, 5)
    expected_nonempty = np.flatnonzero(lens > 0).astype(np.int32)[:5]
    for qi in range(4):
        assert np.array_equal(ei[qi], expected_nonempty)
        assert np.all(es[qi] == np.float32(0.0))

    # search_engine_compressed_vectors routes small corpus through chunked bypass cleanly
    idx = CompressedVPackIndex.build(
        rr_f16.astype(np.float32), codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True, use_metal=False
    )
    se_i, se_s = search_engine_compressed_vectors(idx, q3, k=10, rerank_top_r=n_docs, use_metal=False)
    assert np.array_equal(se_i, ref_i)
    np.testing.assert_allclose(se_s, ref_s, atol=1e-5)


def test_search_maxsim_batched_metal_single_dispatch_and_chunking_pure_cpu_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies Q=16 uses ONE batched Metal dispatch + ONE mx.eval (NOT 16 serial syncs!) and respects 64 MiB cap."""
    rng = np.random.default_rng(99)
    dim = 128
    n_docs = 24
    offs = np.arange(0, n_docs * 4 + 1, 4, dtype=np.int32)
    vecs = _unit_vecs(rng, int(offs[-1]), dim)
    q_batch = _unit_vecs(rng, 16, 6, dim)

    idx = CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True, use_metal=False)
    cpu_i, cpu_s = idx.search_maxsim(q_batch, k=5, rerank_top_r=12, use_metal=False)

    stats = {"fwht": 0, "stage1": 0, "rerank": 0, "eval": 0, "rerank_shapes": []}

    class _FakeMxArray(np.ndarray):
        def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
            return np.asarray(self, dtype=dtype).view(_FakeMxArray)

        def reshape(self, *shape: Any, **kwargs: Any) -> Any:
            return np.ndarray.reshape(self, *shape).view(_FakeMxArray)

    def _fake_eval(*_args: Any) -> None:
        stats["eval"] += 1

    fake_mx = types.SimpleNamespace(
        float16=np.float16,
        float32=np.float32,
        int32=np.int32,
        array=lambda x, dtype=None: np.asarray(x, dtype=dtype).view(_FakeMxArray),
        zeros=lambda shape, dtype=None: np.zeros(shape, dtype=dtype).view(_FakeMxArray),
        eval=_fake_eval,
    )

    def _fake_fwht(q_mx: Any, mu: Any, r1: Any, r2: Any) -> tuple[Any, Any, Any, Any]:
        stats["fwht"] += 1
        qr, qb, qn, qc = vc.prepare_queries_cpu(np.asarray(q_mx), mu, r1, r2)
        return (
            fake_mx.array(qr, dtype=np.float32),
            fake_mx.array(qb, dtype=np.uint32),
            fake_mx.array(qn, dtype=np.float32),
            fake_mx.array(qc, dtype=np.float32),
        )

    def _fake_gw1b_s1(qb: Any, qn: Any, qc: Any, codes: Any, norms: Any, doffs: Any, d: int) -> Any:
        stats["stage1"] += 1
        qb_np = np.asarray(qb)
        qn_np = np.asarray(qn)
        qc_np = np.asarray(qc)
        if qb_np.ndim == 2:
            return fake_mx.array(ck.gw1b_1bq_score_maxsim_fast(qb_np, qn_np, qc_np, codes, norms, doffs, d), dtype=np.float32)
        rows = [
            ck.gw1b_1bq_score_maxsim_fast(qb_np[i], qn_np[i], qc_np[i], codes, norms, doffs, d)
            for i in range(qb_np.shape[0])
        ]
        return fake_mx.array(np.stack(rows, axis=0), dtype=np.float32)

    def _fake_rerank_metal(
        stage1_scores: Any, q_f16: Any, rr_f16: Any, doc_offs: Any, *, top_r: int, top_k: int
    ) -> tuple[Any, Any]:
        stats["rerank"] += 1
        s1 = np.asarray(stage1_scores, dtype=np.float32)
        qf = np.asarray(q_f16, dtype=np.float32)
        rr = np.asarray(rr_f16, dtype=np.float32)
        of = np.asarray(doc_offs, dtype=np.int32)
        stats["rerank_shapes"].append((s1.shape, qf.shape))
        if s1.ndim == 1:
            cands = np.argsort(-s1)[:top_r].astype(np.int32)
            sc = np.array(
                [float(np.sum(np.max(qf @ rr[int(of[d]) : int(of[d + 1])].T, axis=1))) for d in cands],
                dtype=np.float32,
            )
            order = np.lexsort((cands, -sc))[:top_k]
            return fake_mx.array(cands[order], dtype=np.int32), fake_mx.array(sc[order], dtype=np.float32)
        b_q = s1.shape[0]
        out_d = np.empty((b_q, top_k), dtype=np.int32)
        out_s = np.empty((b_q, top_k), dtype=np.float32)
        for qi in range(b_q):
            cands = np.argsort(-s1[qi])[:top_r].astype(np.int32)
            sc = np.array(
                [float(np.sum(np.max(qf[qi] @ rr[int(of[d]) : int(of[d + 1])].T, axis=1))) for d in cands],
                dtype=np.float32,
            )
            order = np.lexsort((cands, -sc))[:top_k]
            out_d[qi] = cands[order]
            out_s[qi] = sc[order]
        return fake_mx.array(out_d, dtype=np.int32), fake_mx.array(out_s, dtype=np.float32)

    monkeypatch.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx if use_metal is not False else None)
    monkeypatch.setattr(
        idx,
        "_get_mlx_buffers",
        lambda mx, need_rerank=False: {
            "mu": idx.mu_f32,
            "r1": idx._r1_f32,
            "r2": idx._r2_f32,
            "codes": idx.codes_u32,
            "norms": idx.norms_f16,
            "doc_offsets": offs,
            "rerank_fp16": fake_mx.array(idx.rerank_fp16, dtype=np.float16),
        },
    )
    monkeypatch.setattr(vc, "q_center_fwht_pack_metal", _fake_fwht)
    monkeypatch.setattr(vc, "gw1b_maxsim_score_metal", _fake_gw1b_s1)
    monkeypatch.setattr(vc, "rerank_maxsim_fp16_metal", _fake_rerank_metal)

    # 1. Batched Q=16 -> ONE single dispatch & ONE mx.eval!
    mtl_i, mtl_s = idx.search_maxsim(q_batch, k=5, rerank_top_r=12, use_metal=True)
    assert stats["fwht"] == 1
    assert stats["stage1"] == 1
    assert stats["rerank"] == 1
    assert stats["eval"] == 1
    assert stats["rerank_shapes"] == [((16, n_docs), (16, 6, dim))]
    assert np.array_equal(mtl_i, cpu_i)
    np.testing.assert_allclose(mtl_s, cpu_s, atol=1e-5)

    # 2. Small scratch cap forces multi-chunk batched execution with identical results!
    for k_name in ("fwht", "stage1", "rerank", "eval"):
        stats[k_name] = 0
    stats["rerank_shapes"].clear()
    monkeypatch.setattr(vc, "_MAXSIM_METAL_SCRATCH_CAP_BYTES", 28 * 1024)  # ~4 queries per chunk
    ch_i, ch_s = idx.search_maxsim(q_batch, k=5, rerank_top_r=12, use_metal=True)
    assert stats["rerank"] > 1 and stats["rerank"] == stats["eval"]
    assert np.array_equal(ch_i, cpu_i)
    np.testing.assert_allclose(ch_s, cpu_s, atol=1e-5)

    # 3. Chip detector helper stays fail-closed on mock modules without importing real MLX
    assert vc._is_apple10_gpu(types.SimpleNamespace()) is False
    assert vc._is_apple10_gpu(types.SimpleNamespace(device_info=lambda: {"device_name": "Apple M4 Pro", "architecture": "applegpu_g16s"})) is False
    assert vc._is_apple10_gpu(types.SimpleNamespace(device_info=lambda: {"device_name": "Apple M5", "architecture": "applegpu_g17g"})) is True


def test_direct_and_rerank_metal_multichunk_per_chunk_eval_pure_cpu_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises `_direct_fp16_maxsim_metal` (b_chunk & qt_chunk) and `rerank_maxsim_fp16_metal` per-chunk `mx.eval`."""
    rng = np.random.default_rng(20261211)
    dim = 128
    b_q = 7
    q_toks = 6
    lens = np.array([0, 4, 3, 5, 0, 2, 6, 4], dtype=np.int32)
    n_docs = int(lens.size)
    offs = np.zeros((n_docs + 1,), dtype=np.int32)
    np.cumsum(lens, out=offs[1:])
    n_toks = int(offs[-1])
    doc_f32 = _unit_vecs(rng, n_toks, dim)
    doc_f16 = doc_f32.astype(np.float16)
    q_f32 = _unit_vecs(rng, b_q, q_toks, dim)
    q_f16 = q_f32.astype(np.float16)

    # Exact FP16 MaxSim reference [B_q, N_docs]
    ref_scores = np.full((b_q, n_docs), -1e30, dtype=np.float32)
    qf = q_f16.astype(np.float32)
    df = doc_f16.astype(np.float32)
    for qi in range(b_q):
        sims_q = (qf[qi] @ df.T).astype(np.float16).astype(np.float32)
        for di in range(n_docs):
            j0, j1 = int(offs[di]), int(offs[di + 1])
            if j1 > j0:
                ref_scores[qi, di] = float(np.sum(np.max(sims_q[:, j0:j1], axis=1), dtype=np.float32))

    eval_count = 0

    class _FakeArr(np.ndarray):
        def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
            return np.asarray(self, dtype=dtype).view(_FakeArr)

        def reshape(self, *shape: Any, **kwargs: Any) -> Any:
            return np.ndarray.reshape(self, *shape).view(_FakeArr)

    def _wrap(x: Any, dtype: Any = None) -> _FakeArr:
        return np.asarray(x, dtype=dtype).view(_FakeArr)

    def _fake_eval(*_args: Any) -> None:
        nonlocal eval_count
        eval_count += 1

    fake_mx = types.SimpleNamespace(
        float16=np.float16,
        float32=np.float32,
        int32=np.int32,
        uint32=np.uint32,
        array=_wrap,
        zeros=lambda shape, dtype=None: np.zeros(shape, dtype=dtype).view(_FakeArr),
        arange=lambda n, dtype=None: np.arange(n, dtype=dtype).view(_FakeArr),
        contiguous=lambda x: np.ascontiguousarray(x).view(_FakeArr),
        matmul=lambda a, b: (np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32)).astype(np.float16).view(_FakeArr),
        where=lambda cond, x, y: np.where(np.asarray(cond), np.asarray(x), np.asarray(y)).view(_FakeArr),
        concatenate=lambda xs, axis=0: np.concatenate([np.asarray(v) for v in xs], axis=axis).view(_FakeArr),
        broadcast_to=lambda x, shape: np.broadcast_to(np.asarray(x), shape).view(_FakeArr),
        argpartition=lambda x, kth, axis=-1: np.argpartition(np.asarray(x), kth=kth, axis=axis).view(_FakeArr),
        argsort=lambda x, axis=-1: np.argsort(np.asarray(x), axis=axis, kind="stable").view(_FakeArr),
        take_along_axis=lambda a, i, axis=-1: np.take_along_axis(np.asarray(a), np.asarray(i), axis=axis).view(_FakeArr),
        eval=_fake_eval,
    )

    def _fake_sims_reduce_kernel():
        def _call(*, inputs, output_shapes, output_dtypes, grid, threadgroup):
            sims_np, offs_np, params_np = [np.asarray(x) for x in inputs]
            cb, cqt, nd, nt = [int(v) for v in params_np]
            s3 = sims_np.astype(np.float32).reshape(cb, cqt, nt)
            out = np.full((cb, nd), -1e30, dtype=np.float32)
            for qi in range(cb):
                for di in range(nd):
                    j0, j1 = int(offs_np[di]), int(offs_np[di + 1])
                    if j1 > j0:
                        out[qi, di] = float(np.sum(np.max(s3[qi, :, j0:j1], axis=1), dtype=np.float32))
            return (_wrap(out, dtype=np.float32),)

        return _call

    def _fake_rerank_kernel(d_val: int, q_tile: int = 32):
        def _call(*, inputs, output_shapes, output_dtypes, grid, threadgroup):
            q_in, d_in, offs_in, cand_in, q_param = [np.asarray(x) for x in inputs]
            qt, cb, top_r, q_stride, q_off = [int(v) for v in q_param]
            qf_in = q_in.astype(np.float32)
            df_in = d_in.astype(np.float32)
            out = np.full((cb, top_r), -1e30, dtype=np.float32)
            for qi in range(cb):
                q_sl = qf_in[qi, q_off : q_off + qt, :]
                for ci in range(top_r):
                    di = int(cand_in[qi, ci])
                    j0, j1 = int(offs_in[di]), int(offs_in[di + 1])
                    if j1 > j0:
                        out[qi, ci] = float(np.sum(np.max(q_sl @ df_in[j0:j1].T, axis=1), dtype=np.float32))
            return (_wrap(out, dtype=np.float32),)

        return _call

    monkeypatch.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx if use_metal is not False else None)
    monkeypatch.setattr(vc, "_build_fp16_maxsim_sims_reduce_kernel", _fake_sims_reduce_kernel)
    monkeypatch.setattr(vc, "_build_fp16_maxsim_rerank_kernel", _fake_rerank_kernel)

    q_mx = _wrap(q_f16, dtype=np.float16)
    d_mx_f32 = _wrap(doc_f32, dtype=np.float32)  # also tests float32 -> float16 auto-cast!
    o_mx = _wrap(offs, dtype=np.int32)

    # 1. _direct_fp16_maxsim_metal single-chunk: zero extra eval inside helper
    eval_count = 0
    got_single = np.asarray(vc._direct_fp16_maxsim_metal(fake_mx, q_mx, d_mx_f32, o_mx, max_scratch_bytes=64 * 1024 * 1024))
    assert eval_count == 0
    np.testing.assert_allclose(got_single, ref_scores, atol=1e-4)

    # 2. _direct_fp16_maxsim_metal b_chunk multi-chunk (b_chunk=2 -> ceil(7/2)=4 evals!)
    per_q_bytes = q_toks * n_toks * 2
    eval_count = 0
    got_bchunk = np.asarray(vc._direct_fp16_maxsim_metal(fake_mx, q_mx, d_mx_f32, o_mx, max_scratch_bytes=per_q_bytes * 2))
    assert eval_count == 4
    np.testing.assert_allclose(got_bchunk, ref_scores, atol=1e-4)

    # 3. _direct_fp16_maxsim_metal qt_chunk multi-chunk (max_elems = 2*n_toks -> qt_chunk=2 -> 7*3=21 evals!)
    eval_count = 0
    got_qtchunk = np.asarray(vc._direct_fp16_maxsim_metal(fake_mx, q_mx, d_mx_f32, o_mx, max_scratch_bytes=2 * n_toks * 2))
    assert eval_count == b_q * ((q_toks + 1) // 2)
    np.testing.assert_allclose(got_qtchunk, ref_scores, atol=1e-4)
    assert np.all(got_qtchunk[:, 0] == np.float32(-1e30)) and np.all(got_qtchunk[:, 4] == np.float32(-1e30))

    # 4. rerank_maxsim_fp16_metal batched single-chunk vs multi-chunk per-chunk mx.eval + parity
    s1_mx = _wrap(ref_scores, dtype=np.float32)
    d_mx_f16 = _wrap(doc_f16, dtype=np.float16)
    eval_count = 0
    td_s, ts_s = vc.rerank_maxsim_fp16_metal(s1_mx, q_mx, d_mx_f16, o_mx, top_r=6, top_k=4, max_scratch_bytes=64 * 1024 * 1024)
    assert eval_count == 0

    # Force b_chunk=2 -> ceil(7/2)=4 chunks -> 4 per-chunk mx.eval calls!
    per_q_rr = n_docs * 8 + 6 * 28 + q_toks * dim * 2
    eval_count = 0
    td_m, ts_m = vc.rerank_maxsim_fp16_metal(s1_mx, q_mx, d_mx_f16, o_mx, top_r=6, top_k=4, max_scratch_bytes=per_q_rr * 2)
    assert eval_count == 4
    assert np.array_equal(np.asarray(td_m), np.asarray(td_s))
    np.testing.assert_allclose(np.asarray(ts_m), np.asarray(ts_s), atol=1e-5)


def test_pq4d_ivf_batch_topk_validation_errors() -> None:
    q = np.zeros((4, 128), dtype=np.float32)
    qc = np.zeros((4,), dtype=np.float32)
    cb = np.zeros((16, 4), dtype=np.float32)
    pb = np.zeros((2, 16, 32), dtype=np.uint8)
    pl = np.zeros((4, 2), dtype=np.int32)
    lbo = np.array([0, 1, 2], dtype=np.int32)
    sb = np.ones((64, 2), dtype=np.float16)

    with pytest.raises(ValueError, match="q_c_rot"):
        ck.pq4d_c16_ivf_batch_topk_fastscan(np.zeros((2, 2, 128), dtype=np.float32), qc, cb, pb, pl, lbo, sb, k=5)
    with pytest.raises(ValueError, match="q_const"):
        ck.pq4d_c16_ivf_batch_topk_fastscan(q, np.zeros((3,), dtype=np.float32), cb, pb, pl, lbo, sb, k=5)
    with pytest.raises(ValueError, match="codebook_f32"):
        ck.pq4d_c16_ivf_batch_topk_fastscan(q, qc, np.zeros((8, 4), dtype=np.float32), pb, pl, lbo, sb, k=5)
    with pytest.raises(ValueError, match="raw_codes"):
        ck.pq4d_c16_ivf_batch_topk_fastscan(
            q, qc, cb, pb, pl, lbo, sb, raw_codes=np.zeros((32, 16), dtype=np.uint8), k=5
        )


def test_vpack_search_dense_cpu_uses_neon_rerank_with_tie_determinism() -> None:
    rng = np.random.default_rng(1234)
    dim = 128
    docs = _unit_vecs(rng, 64, dim)
    q = _unit_vecs(rng, 8, dim)
    idx = CompressedVPackIndex.build(docs, codec="pq4d_c16", include_rerank_fp16=True, pq_iters=6, use_metal=False)
    di, ds = idx.search_dense(q, k=5, rerank_top_r=32, use_metal=False)
    assert di.shape == (8, 5) and ds.shape == (8, 5)

    # Exact tied docs -> smallest doc IDs win deterministically
    tie_docs = np.zeros((32, dim), dtype=np.float32)
    tie_docs[:, 0] = 1.0
    t_idx = CompressedVPackIndex.build(tie_docs, codec="gw1b_fwht", include_rerank_fp16=True, use_metal=False)
    ti, ts = t_idx.search_dense(tie_docs[:4], k=5, rerank_top_r=32, use_metal=False)
    assert np.all(ti == np.arange(5, dtype=np.int32)[None, :])
    np.testing.assert_allclose(ts, 1.0, atol=1e-5)


def test_zero_mlx_eager_import_preserved() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "import fast_shared.cpu_kernels, fast_shared.retrieval_index, "
            "fast_shared.vpack_ivf, fast_shared.vpack_compressed; "
            "assert 'mlx' not in sys.modules, 'mlx imported eagerly!'; "
            "print('ZERO_MLX_OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_MLX_OK" in proc.stdout
