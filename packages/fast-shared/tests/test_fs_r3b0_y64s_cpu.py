"""Pure-CPU regression tests for fs-y64s (fail-closed validation) and fs-r3b0 Parts A & B."""
from __future__ import annotations

import ctypes
import sys

import numpy as np
import pytest

import fast_shared.cpu_kernels as ck
import fast_shared.mesc_pruner as mp
import fast_shared.vpack_compressed as vc


def _unit_vecs(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    x = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, np.float32(1e-12))).astype(np.float32)


# ---------------------------------------------------------------------------
# fs-y64s: Fail-closed validation in CompressedVPackIndex.search_dense/score_dense
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"])
def test_fs_y64s_search_dense_and_score_dense_fail_closed_validation(codec: str) -> None:
    rng = np.random.default_rng(6401)
    dim = 128
    vecs = _unit_vecs(rng, 48, dim)
    q = _unit_vecs(rng, 2, dim)
    idx = vc.CompressedVPackIndex.build(
        vecs, codec=codec, include_rerank_fp16=True, use_metal=False, pq_iters=4
    )

    # Unsupported / boolean query_bits must raise ValueError (never silently fall back)
    for bad_qb in (0, -1, 2, 3, 8, True, False, np.bool_(True), np.bool_(False), 1.0, "4"):
        with pytest.raises(ValueError):
            idx.search_dense(q, k=5, query_bits=bad_qb, use_metal=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            idx.score_dense(q, query_bits=bad_qb, use_metal=False)  # type: ignore[arg-type]

    # Negative / boolean / non-int rerank_top_r must raise ValueError
    for bad_r in (-1, -16, True, False, np.bool_(True), np.bool_(False), 4.0, "8"):
        with pytest.raises(ValueError):
            idx.search_dense(q, k=5, rerank_top_r=bad_r, use_metal=False)  # type: ignore[arg-type]

    # Non-positive / boolean / non-int k must raise ValueError
    for bad_k in (0, -1, True, False, np.bool_(True), np.bool_(False), 2.5):
        with pytest.raises(ValueError):
            idx.search_dense(q, k=bad_k, use_metal=False)  # type: ignore[arg-type]

    # Valid boundary values (including rerank_top_r=0 and numpy integer scalars) must succeed
    valid_qb = np.int64(1) if codec == "gw1b_fwht" else np.int64(4)
    ids0, sc0 = idx.search_dense(
        q, k=np.int64(5), rerank_top_r=np.int64(0), query_bits=valid_qb, use_metal=False  # type: ignore[arg-type]
    )
    assert ids0.shape == (2, 5) and sc0.shape == (2, 5)
    assert np.all(np.isfinite(sc0))

    ids1, sc1 = idx.search_dense(
        q, k=5, rerank_top_r=np.int64(10), query_bits=4, use_metal=False  # type: ignore[arg-type]
    )
    assert ids1.shape == (2, 5) and np.all(np.isfinite(sc1))
    with pytest.raises(ValueError):
        idx.search_dense(q, k=5, query_bits=None, use_metal=False)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# fs-r3b0 Part A: Multi-query batched MaxSim agg=sum/mean/max + sentinels,
#                 gw1b_4bq 4q/D_SLAB tiling, lazy scale upcast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "codec,l5_cm,qbits",
    [
        ("pq4d_c16", "none", 4),
        ("gw1b_fwht", "none", 1),
        ("gw1b_fwht", "none", 4),
        ("e8_2b", "none", 4),
        ("l5_r4", "none", 4),
        ("l5_r4", "dg_55_75", 4),
    ],
)
@pytest.mark.parametrize("agg", ["sum", "mean", "max"])
def test_part_a_batched_maxsim_parity_zero_norm_and_nan_sentinels(
    codec: str, l5_cm: str, qbits: int, agg: str
) -> None:
    rng = np.random.default_rng(7011)
    dim = 128
    # Ragged docs including empty doc (idx 3), partial zero-norm doc (idx 5), all-zero doc (idx 7)
    lengths = [6, 4, 9, 0, 5, 4, 8, 3, 7, 5, 6, 4]
    offs = np.zeros((len(lengths) + 1,), dtype=np.int32)
    np.cumsum(lengths, out=offs[1:])
    docs = _unit_vecs(rng, int(offs[-1]), dim)
    docs[offs[5] + 1] = 0.0
    docs[offs[7] : offs[8]] = 0.0

    idx = vc.CompressedVPackIndex.build(
        docs,
        codec=codec,
        doc_offsets=offs,
        include_rerank_fp16=False,
        l5_compand_mode=l5_cm,
        use_metal=False,
        pq_iters=4,
    )
    n_q, q_toks = 5, 11
    q_batch = _unit_vecs(rng, n_q * q_toks, dim).reshape(n_q, q_toks, dim)
    allow_mask = np.ones((len(lengths),), dtype=np.bool_)
    allow_mask[[1, 6, 10]] = False
    allow_bs = ck.pack_allow_bitset(allow_mask, len(lengths))
    valid_unfilt = np.diff(offs) > 0
    valid_filt = valid_unfilt & allow_mask

    # Batched call via _score_maxsim_agg_raw vs single-query per-query reference
    got_unfilt = idx._score_maxsim_agg_raw(
        q_batch,
        offs,
        agg=agg,  # type: ignore[arg-type]
        use_metal=False,
        eff_qbits=qbits,
        query_vector_space="normalized",
        fastscan=True,
        fastscan_polish_top_r=0,
        allow_bitset=None,
        allowed_docs=None,
    )
    got_filt = idx._score_maxsim_agg_raw(
        q_batch,
        offs,
        agg=agg,  # type: ignore[arg-type]
        use_metal=False,
        eff_qbits=qbits,
        query_vector_space="normalized",
        fastscan=True,
        fastscan_polish_top_r=0,
        allow_bitset=allow_bs,
        allowed_docs=np.flatnonzero(allow_mask).astype(np.int32),
    )

    for qi in range(n_q):
        ref_single = idx._score_maxsim_agg_raw(
            q_batch[qi : qi + 1],
            offs,
            agg=agg,  # type: ignore[arg-type]
            use_metal=False,
            eff_qbits=qbits,
            query_vector_space="normalized",
            fastscan=True,
            fastscan_polish_top_r=0,
            allow_bitset=None,
            allowed_docs=None,
        )[0]
        np.testing.assert_allclose(got_unfilt[qi, valid_unfilt], ref_single[valid_unfilt], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_filt[qi, valid_filt], ref_single[valid_filt], rtol=1e-5, atol=1e-5)
        assert got_unfilt[qi, 3] == np.float32(-1e30)
        assert got_filt[qi, 3] == np.float32(-1e30)
        assert np.all(got_filt[qi, ~allow_mask] == np.float32(-1e30))
        # All-zero doc (idx 7) must score exact 0.0 sentinel!
        assert got_unfilt[qi, 7] == np.float32(0.0)
        assert got_filt[qi, 7] == np.float32(0.0)

    # NaN propagation check directly on low-level batched C++ wrappers
    q_flat = q_batch.reshape(n_q * q_toks, dim)
    q_rot, q_bits, q_norm, q_const = vc.prepare_queries_cpu(q_flat, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    # Inject NaN into query 2, token 4
    q_rot_nan = q_rot.reshape(n_q, q_toks, dim).copy()
    q_const_nan = q_const.reshape(n_q, q_toks).copy()
    q_const_nan[2, 4] = np.float32(np.nan)
    if codec == "pq4d_c16":
        assert idx.codebook_f32 is not None
        packed = idx._get_pq4d_fastscan_blocks()
        sc_nan = ck.pq4d_c16_score_maxsim_fastscan(
            q_rot_nan, q_const_nan, idx.codebook_f32, packed, offs, idx.scale_bias_f16, polish_top_r=0, agg=agg
        )
    elif codec == "gw1b_fwht" and qbits == 1:
        assert idx.norms_f16 is not None
        sc_nan = ck.gw1b_1bq_score_maxsim_fast(
            q_bits.reshape(n_q, q_toks, dim // 32), q_norm.reshape(n_q, q_toks), q_const_nan,
            idx.codes_u32, idx.norms_f16, offs, dim, agg=agg
        )
    elif codec == "gw1b_fwht" and qbits == 4:
        assert idx.norms_f16 is not None
        qp, qd = vc.quantize_query_4bit_planes_cpu(q_rot)
        sc_nan = ck.gw1b_4bq_score_maxsim_fast(
            qp.reshape(n_q, q_toks, *qp.shape[1:]), qd.reshape(n_q, q_toks), q_const_nan,
            idx.codes_u32, idx.norms_f16, offs, dim, agg=agg
        )
    elif codec == "e8_2b":
        assert idx.scale_bias_f16 is not None
        sc_nan = ck.e8_2b_score_maxsim_fastscan(
            q_rot_nan, q_const_nan, idx.codes_u32, idx.scale_bias_f16, offs, agg=agg
        )
    else:
        assert idx.scale_bias_f16 is not None
        sc_nan = ck.l5_r4_score_maxsim_fastscan(
            q_rot_nan, q_const_nan, idx.codes_u32, idx.scale_bias_f16, offs, compand_mode=l5_cm, agg=agg
        )
    assert np.all(np.isnan(sc_nan[2, valid_unfilt]))
    assert sc_nan[2, 3] == np.float32(-1e30)
    assert np.all(np.isfinite(sc_nan[0, valid_unfilt]))


def test_part_a_gw1b_4bq_tiled_scores_topk_and_lazy_scale_rerank() -> None:
    rng = np.random.default_rng(7022)
    # N=4500 > D_SLAB=2048, Q=9 (tests 4q tiles + 1-query remainder), D=256 (multi-chunk weighted hamming)
    n_vecs, dim, n_q = 4500, 256, 9
    vecs = _unit_vecs(rng, n_vecs, dim)
    vecs[13] = 0.0  # ||d||=0 sentinel
    vecs[2100] = 0.0  # ||d||=0 sentinel in 2nd D_SLAB
    idx = vc.CompressedVPackIndex.build(vecs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    queries = _unit_vecs(rng, n_q, dim)
    q_rot, _, _, q_const = vc.prepare_queries_cpu(queries, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_planes, q_delta = vc.quantize_query_4bit_planes_cpu(q_rot)

    # Full score matrix vs numpy fallback
    sc_simd = ck.gw1b_4bq_score_dense_fast(q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, dim)
    sc_ref = ck.gw1b_4bq_score_dense_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, dim, use_neon=False
    )
    np.testing.assert_allclose(sc_simd, sc_ref, rtol=1e-5, atol=1e-5)
    assert np.all(sc_simd[:, 13] == np.float32(0.0))
    assert np.all(sc_simd[:, 2100] == np.float32(0.0))

    # Top-K unfiltered & filtered
    allow_mask = np.ones((n_vecs,), dtype=np.bool_)
    allow_mask[::3] = False
    allow_bs = ck.pack_allow_bitset(allow_mask, n_vecs)
    for bs, m in ((None, None), (allow_bs, allow_mask)):
        ti, ts = ck.gw1b_4bq_topk_dense_fast(
            q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, dim, k=10, allow_bitset=bs
        )
        for qi in range(n_q):
            ref_row = sc_ref[qi].copy()
            if m is not None:
                ref_row[~m] = np.float32(-1e30)
            exp_ids = np.lexsort((np.arange(n_vecs, dtype=np.int32), -ref_row))[:10]
            assert np.array_equal(ti[qi], exp_ids)
            np.testing.assert_allclose(ts[qi], ref_row[exp_ids], rtol=1e-5, atol=1e-5)

    # Lazy FP16 scale upcast in binary_topr_rerank_int8_filtered
    d_i8 = rng.integers(-127, 128, size=(512, 128), dtype=np.int8)
    d_sc = rng.uniform(0.01, 0.2, size=(512,)).astype(np.float16)
    d_bits = np.packbits((d_i8 >= 0).astype(np.uint8), axis=1)
    q_f32 = _unit_vecs(rng, 4, 128)
    q_bits = np.packbits((q_f32 >= 0).astype(np.uint8), axis=1)
    q_scale = np.max(np.abs(q_f32), axis=1, keepdims=True) / np.float32(127.0)
    q_i8 = np.clip(np.rint(q_f32 / np.maximum(q_scale, np.float32(1e-12))), -127, 127).astype(np.int8)
    q_sc_f16 = q_scale.reshape(-1).astype(np.float16)

    bm_mask = np.ones((512,), dtype=np.bool_)
    bm_mask[::5] = False
    bm_bs = ck.pack_allow_bitset(bm_mask, 512)

    ri_simd, rs_simd = ck.search_binary_int8_topk(
        q_bits, q_i8, q_sc_f16, d_bits, d_i8, d_sc, top_r=64, k=10, allow_bitset=bm_bs
    )
    ri_ref, rs_ref = ck.search_binary_int8_topk(
        q_bits, q_i8, q_sc_f16, d_bits, d_i8, d_sc, top_r=64, k=10, allow_bitset=bm_bs, use_neon=False
    )
    assert np.array_equal(ri_simd, ri_ref)
    np.testing.assert_allclose(rs_simd, rs_ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# fs-r3b0 Part B: BM25/BMW generational stamp + O(m) pivot & FlatTopK min-heap
# ---------------------------------------------------------------------------


def _brute_bm25(
    term_offs: np.ndarray,
    post_ids: np.ndarray,
    post_sc: np.ndarray,
    q_terms: list[list[tuple[int, float]]],
    n_win: int,
    top_k: int,
    *,
    positive_only: bool = True,
    allow_mask: np.ndarray | None = None,
    doc_offs: np.ndarray | None = None,
    agg_mode: int = 0,
    hybrid_alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    n_docs = n_win if doc_offs is None else int(doc_offs.size) - 1
    Q = len(q_terms)
    out_i = np.full((Q, top_k), -1, dtype=np.int32)
    out_s = np.full((Q, top_k), np.float32(-1e30), dtype=np.float32)
    for qi, terms in enumerate(q_terms):
        acc = np.zeros((n_win,), dtype=np.float32)
        for tid, w in terms:
            s0, s1 = int(term_offs[tid]), int(term_offs[tid + 1])
            acc[post_ids[s0:s1]] += np.float32(w) * post_sc[s0:s1]
        if doc_offs is None:
            doc_sc = acc
        else:
            doc_sc = np.full((n_docs,), np.float32(-1e30), dtype=np.float32)
            for d in range(n_docs):
                w0, w1 = int(doc_offs[d]), int(doc_offs[d + 1])
                if w1 <= w0:
                    continue
                sl = acc[w0:w1]
                if agg_mode == 0:
                    doc_sc[d] = np.max(sl)
                elif agg_mode == 3:
                    doc_sc[d] = np.mean(sl)
                elif agg_mode == 1:
                    doc_sc[d] = np.float32(hybrid_alpha) * np.max(sl) + np.float32(1.0 - hybrid_alpha) * np.mean(sl)
                else:
                    if sl.size == 1:
                        doc_sc[d] = sl[0]
                    else:
                        top2 = np.sort(sl)[-2:]
                        doc_sc[d] = np.float32(0.5) * (top2[0] + top2[1])
        cands = []
        for d in range(n_docs):
            if allow_mask is not None and not allow_mask[d]:
                continue
            if positive_only and doc_sc[d] <= 0.0:
                continue
            cands.append((-float(doc_sc[d]), d, np.float32(doc_sc[d])))
        cands.sort()
        take = min(top_k, len(cands))
        for k in range(take):
            out_i[qi, k] = cands[k][1]
            out_s[qi, k] = cands[k][2]
    return out_i, out_s


def test_part_b_bm25_bmw_generational_stamp_and_windowed_exact_parity() -> None:
    _, lib = ck.get_cpu_bm25_lib()
    assert lib is not None
    rng = np.random.default_rng(8011)
    n_docs = 8000
    vocab = 40
    block_size = 64

    # Terms 0..19 selective (df 50..400 -> BMW), 20..39 high-DF (df 2500..4000 -> sparse stamp)
    tdocs, tsc = [], []
    for t in range(vocab):
        df = int(rng.integers(50, 400)) if t < 20 else int(rng.integers(2500, 4000))
        d = np.sort(rng.choice(n_docs, size=df, replace=False)).astype(np.int32)
        s = (rng.exponential(0.7, size=df) + 0.1).astype(np.float32)
        tdocs.append(d)
        tsc.append(s)
    term_offs = np.zeros((vocab + 1,), dtype=np.int64)
    for t in range(vocab):
        term_offs[t + 1] = term_offs[t] + tdocs[t].size
    post_ids = np.ascontiguousarray(np.concatenate(tdocs), dtype=np.int32)
    post_sc = np.ascontiguousarray(np.concatenate(tsc), dtype=np.float32)

    n_blks = sum((int(term_offs[t + 1] - term_offs[t]) + block_size - 1) // block_size for t in range(vocab))
    t_blk_offs = np.zeros((vocab + 1,), dtype=np.int64)
    blk_max_doc = np.zeros((n_blks,), dtype=np.int32)
    blk_max_sc = np.zeros((n_blks,), dtype=np.float32)
    term_max_sc = np.zeros((vocab,), dtype=np.float32)
    lib.fast_cpu_bm25_build_blocks(
        term_offs.ctypes.data, post_ids.ctypes.data, post_sc.ctypes.data,
        vocab, block_size,
        t_blk_offs.ctypes.data, blk_max_doc.ctypes.data, blk_max_sc.ctypes.data, term_max_sc.ctypes.data,
    )

    # Mix selective BMW, high-DF, single-term, and empty queries across repeated calls (tests generational stamp reuse!)
    queries: list[list[tuple[int, float]]] = [
        [(0, 1.0), (1, 1.5), (2, 0.8), (20, 0.5)],  # BMW
        [(3, 2.0), (4, 1.0), (21, 1.0)],            # BMW
        [(20, 1.0), (21, 1.2), (22, 0.9)],          # high-DF sparse
        [(25, 1.0), (26, 0.7), (27, 1.3)],          # high-DF sparse
        [],                                          # empty query
        [(5, 1.0)],                                  # single term
    ]
    Q = len(queries)
    q_offs = np.zeros((Q + 1,), dtype=np.int64)
    tids, tfs = [], []
    for i, q in enumerate(queries):
        q_offs[i + 1] = q_offs[i] + len(q)
        for tid, w in q:
            tids.append(tid)
            tfs.append(w)
    qtids = np.asarray(tids, dtype=np.int32)
    qtfs = np.asarray(tfs, dtype=np.float32)
    top_k = 15

    allow_mask = np.ones((n_docs,), dtype=np.bool_)
    allow_mask[::4] = False
    allow_bs = ck.pack_allow_bitset(allow_mask, n_docs)

    for positive_only in (1, 0):
        for use_filter in (False, True):
            for _rep in range(3):  # repeated calls stress TLS generational counter!
                out_i = np.empty((Q, top_k), dtype=np.int32)
                out_s = np.empty((Q, top_k), dtype=np.float32)
                lib.fast_cpu_bm25_topk_filtered(
                    term_offs.ctypes.data, post_ids.ctypes.data, post_sc.ctypes.data,
                    t_blk_offs.ctypes.data, blk_max_doc.ctypes.data, blk_max_sc.ctypes.data, term_max_sc.ctypes.data,
                    0, 0, n_docs, n_docs, block_size, 0, ctypes.c_float(0.5), positive_only, Q,
                    q_offs.ctypes.data, qtids.ctypes.data, qtfs.ctypes.data,
                    top_k, 4,
                    allow_bs.ctypes.data if use_filter else 0,
                    int(allow_bs.size) if use_filter else 0,
                    out_i.ctypes.data, out_s.ctypes.data,
                )
                ref_i, ref_s = _brute_bm25(
                    term_offs, post_ids, post_sc, queries, n_docs, top_k,
                    positive_only=bool(positive_only),
                    allow_mask=allow_mask if use_filter else None,
                )
                assert np.array_equal(out_i, ref_i)
                np.testing.assert_allclose(out_s, ref_s, rtol=1e-5, atol=1e-5)

    # Windowed mode (doc_offsets != None) across all 4 agg_modes (tests reduce_windows_stamped + doc_stamp!)
    win_lens = [3, 0, 5, 2, 4] * 400  # 2000 docs, 5600 windows (Wait: fit inside n_docs=8000 windows)
    doc_offs = np.zeros((len(win_lens) + 1,), dtype=np.int32)
    np.cumsum(win_lens, out=doc_offs[1:])
    n_win = int(doc_offs[-1])
    n_wdocs = len(win_lens)
    win_to_doc = np.empty((n_win,), dtype=np.int32)
    for d in range(n_wdocs):
        win_to_doc[doc_offs[d] : doc_offs[d + 1]] = d
    # Filter postings to < n_win
    w_tdocs, w_tsc = [], []
    for t in range(vocab):
        m_w = tdocs[t] < n_win
        w_tdocs.append(tdocs[t][m_w])
        w_tsc.append(tsc[t][m_w])
    w_offs = np.zeros((vocab + 1,), dtype=np.int64)
    for t in range(vocab):
        w_offs[t + 1] = w_offs[t] + w_tdocs[t].size
    w_pids = np.ascontiguousarray(np.concatenate(w_tdocs), dtype=np.int32)
    w_psc = np.ascontiguousarray(np.concatenate(w_tsc), dtype=np.float32)

    for agg_mode in (0, 1, 2, 3):
        out_i = np.empty((Q, top_k), dtype=np.int32)
        out_s = np.empty((Q, top_k), dtype=np.float32)
        lib.fast_cpu_bm25_topk_filtered(
            w_offs.ctypes.data, w_pids.ctypes.data, w_psc.ctypes.data,
            0, 0, 0, 0,
            doc_offs.ctypes.data, win_to_doc.ctypes.data, n_win, n_wdocs, block_size,
            agg_mode, ctypes.c_float(0.6), 0, Q,
            q_offs.ctypes.data, qtids.ctypes.data, qtfs.ctypes.data,
            top_k, 4, 0, 0, out_i.ctypes.data, out_s.ctypes.data,
        )
        ref_i, ref_s = _brute_bm25(
            w_offs, w_pids, w_psc, queries, n_win, top_k,
            positive_only=False, doc_offs=doc_offs, agg_mode=agg_mode, hybrid_alpha=0.6,
        )
        assert np.array_equal(out_i, ref_i)
        np.testing.assert_allclose(out_s, ref_s, rtol=1e-5, atol=1e-5)


def test_part_b_flattopk_min_heap_ascending_and_ties_parity() -> None:
    _, mesc_lib = mp.get_mesc_pruner_lib()
    assert mesc_lib is not None
    n_docs, dim = 4096, 32
    d_i8 = np.zeros((n_docs, dim), dtype=np.int8)
    d_i8[:, 0] = 100
    # Strictly ascending scores with deliberate plateau ties to verify deterministic lowest-id tie-breaking
    d_sc = (1.0 + (np.arange(n_docs, dtype=np.int32) // 4).astype(np.float32) * np.float32(1e-3)).astype(np.float32)
    doc_offs = np.arange(0, n_docs + 1, dtype=np.int32)
    q_i8 = np.zeros((1, dim), dtype=np.int8)
    q_i8[0, 0] = 100
    q_sc = np.array([1.0], dtype=np.float32)
    true_scores = (100.0 * 100.0) * d_sc

    for K in (128, 256):
        for n_threads in (1, 4):
            o_i = np.empty((1, K), dtype=np.int32)
            o_s = np.empty((1, K), dtype=np.float32)
            mesc_lib.mesc_baseline_int8_doc_topk(
                q_i8.ctypes.data, q_sc.ctypes.data,
                d_i8.ctypes.data, d_sc.ctypes.data, doc_offs.ctypes.data,
                1, n_docs, dim, K, n_threads, o_i.ctypes.data, o_s.ctypes.data,
            )
            exp_ids = np.lexsort((np.arange(n_docs, dtype=np.int32), -true_scores))[:K]
            assert np.array_equal(o_i[0], exp_ids)
            np.testing.assert_allclose(o_s[0], true_scores[exp_ids], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# fs-r3b0 Part A: gw1b_4bq register-pinned NEON fast paths (D=128/256/512)
#                 with filtered/unfiltered bitsets, ||d||=0 & NaN sentinels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [128, 256, 512])
def test_part_a_gw1b_4bq_neon_slab_scores_and_topk_filtered_parity(dim: int) -> None:
    rng = np.random.default_rng(9040 + dim)
    n_docs = 640  # > D_SLAB=512 to exercise multi-slab + non-multiple-of-4 tail
    vecs = _unit_vecs(rng, n_docs, dim)
    vecs[19] = 0.0  # ||d||=0 zero-norm sentinel inside slab 0
    vecs[515] = 0.0  # ||d||=0 zero-norm sentinel inside slab 1
    idx = vc.CompressedVPackIndex.build(vecs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)

    q = _unit_vecs(rng, 9, dim)
    q[7] = np.nan  # NaN query sentinel
    q_rot, _, _, q_const = vc.prepare_queries_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_planes, q_delta = vc.quantize_query_4bit_planes_cpu(q_rot)
    q_const[7] = np.nan

    sc_fast = ck.gw1b_4bq_score_dense_fast(q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, dim)
    sc_port = ck.gw1b_4bq_score_dense_fast(
        q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, dim, cpu_backend="portable_cpp"
    )
    assert np.all(np.isnan(sc_fast[7]))
    np.testing.assert_allclose(sc_fast[:7], sc_port[:7], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sc_fast[8:], sc_port[8:], rtol=1e-6, atol=1e-6)
    assert np.all(sc_fast[:7, 19] == 0.0)
    assert np.all(sc_fast[:7, 515] == 0.0)

    # Unfiltered and filtered top-k parity against portable_cpp
    allow = np.zeros(((n_docs + 63) // 64,), dtype=np.uint64)
    for d in range(0, n_docs, 2):
        allow[d >> 6] |= np.uint64(1) << np.uint64(d & 63)
    allow[19 >> 6] |= np.uint64(1) << np.uint64(19 & 63)

    for bs in (None, allow):
        i_fast, s_fast = ck.gw1b_4bq_topk_dense_fast(
            q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, dim, k=10, allow_bitset=bs
        )
        i_port, s_port = ck.gw1b_4bq_topk_dense_fast(
            q_planes, q_delta, q_const, idx.codes_u32, idx.norms_f16, dim, k=10, allow_bitset=bs, cpu_backend="portable_cpp"
        )
        assert np.array_equal(i_fast, i_port)
        np.testing.assert_allclose(s_fast, s_port, rtol=1e-6, atol=1e-6)

    # Verify zero MLX import throughout pure-CPU test file
    assert "mlx" not in sys.modules
