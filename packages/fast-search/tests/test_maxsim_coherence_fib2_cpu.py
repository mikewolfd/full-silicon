"""Pure-CPU regression tests for `fs-fib2`: MaxSim adaptive rerank query coherence scale (0 B overhead).

Verifies:
  1. `_maxsim_query_l2_scale` exact mathematical identities, FWHT orthogonality invariance, and validation.
  2. Correlated / ColBERT `[MASK]`-padded queries across `B in {1, 16, 64}` and `L_doc in {4, 8, 16, 64}`
     recover 100.0% Recall@10 (eliminating the legacy `sqrt(sum(q_sq))` miss cliff) across all three
     `vpack.py` adaptive MaxSim paths (unfiltered, sparse-filtered `allow_ids`, dense-filtered `allow_mask`)
     and across C++ (`auto`) + `numpy` backends.
  3. Independent / uncorrelated queries preserve `<= 1.01x` rerank evaluations and `0 B` extra `.vpack`
     index/UMA memory.
  4. Zero `mlx` import invariant in `fast-search` CPU paths.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_search import vpack as vp
from fast_search.codecs.adaptive_rescore import adaptive_maxsim_fp16_rerank_fast
from fast_search.codecs.common import _cached_fwht_signs, fwht128x2, l2_normalize_f32
from fast_search.codecs.pq4d import pq4d_c16_score_dense_cpu


def _build_maxsim_corpus(
    *,
    n_docs: int,
    l_doc: int,
    n_q: int,
    q_toks: int,
    dim: int = 512,
    correlated: bool = True,
    seed: int = 20261219,
) -> tuple[vp.CompressedVPackIndex, np.ndarray, np.ndarray]:
    """Build a synthetic `pq4d_c16` MaxSim index + correlated or independent query batch."""
    rng = np.random.default_rng(seed)
    n_topics = 24
    topics = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32))
    doc_topics = rng.integers(0, n_topics, size=n_docs)
    q_topics = rng.integers(0, n_topics, size=n_q)

    doc_toks = np.empty((n_docs * l_doc, dim), dtype=np.float32)
    for di in range(n_docs):
        base = topics[doc_topics[di]]
        noise = l2_normalize_f32(rng.standard_normal((l_doc, dim)).astype(np.float32))
        if correlated:
            v = 0.78 * base[None, :] + 0.626 * noise
        else:
            v = 0.72 * base[None, :] + 0.694 * noise
        doc_toks[di * l_doc : (di + 1) * l_doc] = l2_normalize_f32(v.astype(np.float32))
    offs = np.arange(n_docs + 1, dtype=np.int32) * l_doc

    queries = np.empty((n_q, q_toks, dim), dtype=np.float32)
    for qi in range(n_q):
        t_vec = topics[q_topics[qi]]
        qn = l2_normalize_f32(rng.standard_normal((q_toks, dim)).astype(np.float32))
        if correlated:
            # ColBERT [MASK]-padded / narrow-cone correlated query (coherence gamma ~ 4.5-5.0)
            anchor = l2_normalize_f32((0.85 * t_vec + 0.53 * rng.standard_normal(dim)).astype(np.float32))
            qv = 0.87 * anchor[None, :] + 0.493 * qn
        else:
            # Independent query tokens (pairwise cosine ~ 0.05)
            qv = 0.22 * t_vec[None, :] + 0.975 * qn
        queries[qi] = l2_normalize_f32(qv.astype(np.float32))

    idx = vp.CompressedVPackIndex.build(
        doc_toks,
        codec="pq4d_c16",
        doc_offsets=offs,
        include_rerank_fp16=True,
        pq_iters=10,
        use_metal=False,
    )
    return idx, queries, offs


def _recall_at_k(got: np.ndarray, ref: np.ndarray, k: int) -> tuple[float, int]:
    n_q = int(got.shape[0])
    recs = []
    misses = 0
    for qi in range(n_q):
        hit = len(set(int(x) for x in got[qi, :k] if int(x) >= 0) & set(int(x) for x in ref[qi, :k] if int(x) >= 0))
        recs.append(hit / float(k))
        if hit < k:
            misses += 1
    return float(np.mean(recs)), misses


def test_maxsim_query_l2_scale_math_and_orthogonality_invariants() -> None:
    """Verify `_maxsim_query_l2_scale` identities, FWHT invariance, and error guards."""
    rng = np.random.default_rng(12345)
    dim = 512
    r1, r2 = _cached_fwht_signs(dim, 2026)

    # Empty & 1D / single-token inputs
    assert vp._maxsim_query_l2_scale(np.empty((0, dim), dtype=np.float32), np.empty((0,), dtype=np.float32)) == 0.0
    v1 = rng.standard_normal((dim,)).astype(np.float32)
    qsq1 = np.array([float(np.dot(v1, v1))], dtype=np.float32)
    assert math.isclose(vp._maxsim_query_l2_scale(v1, qsq1), float(np.linalg.norm(v1)), rel_tol=1e-6)
    assert math.isclose(vp._maxsim_query_l2_scale(v1[None, :], qsq1), float(np.linalg.norm(v1)), rel_tol=1e-6)

    # Orthogonal tokens (16 mutually orthogonal unit vectors via modified Gram-Schmidt): sum_vec_sq == sum_sq
    q_orth_raw = rng.standard_normal((16, dim)).astype(np.float64)
    for i in range(16):
        for j in range(i):
            q_orth_raw[i] -= np.dot(q_orth_raw[i], q_orth_raw[j]) * q_orth_raw[j]
        q_orth_raw[i] /= np.linalg.norm(q_orth_raw[i])
    q_orth_f32 = q_orth_raw.astype(np.float32)  # (16, 512) orthonormal rows
    q_orth_rot = fwht128x2(q_orth_f32, r1, r2)
    q_orth_sq = np.sum(q_orth_f32 * q_orth_f32, axis=-1)
    assert math.isclose(vp._maxsim_query_l2_scale(q_orth_rot, q_orth_sq), math.sqrt(16.0), rel_tol=1e-5)

    # Anti-correlated tokens (q_1 = -q_0): sum_vec_sq == 0 < sum_sq -> excess clamped to 0 -> sqrt(sum_sq)
    q_anti = np.stack([v1, -v1], axis=0)
    q_anti_rot = fwht128x2(q_anti, r1, r2)
    q_anti_sq = np.sum(q_anti * q_anti, axis=-1)
    assert math.isclose(
        vp._maxsim_query_l2_scale(q_anti_rot, q_anti_sq),
        math.sqrt(float(np.sum(q_anti_sq))),
        rel_tol=1e-6,
    )

    # Identical tokens (max coherence, Q_toks=32): scale == 32 * ||v|| = ||sum q||_2
    u = l2_normalize_f32(v1[None, :])[0]
    q_dup = np.repeat(u[None, :], 32, axis=0)
    q_dup_rot = fwht128x2(q_dup, r1, r2)
    q_dup_sq = np.sum(q_dup * q_dup, axis=-1)
    assert math.isclose(vp._maxsim_query_l2_scale(q_dup_rot, q_dup_sq), 32.0, rel_tol=1e-5)
    assert math.isclose(
        vp._maxsim_query_l2_scale(q_dup_rot, q_dup_sq, coherence_weight=0.0),
        math.sqrt(32.0),
        rel_tol=1e-5,
    )

    # Orthogonality invariance on arbitrary correlated matrix: ||sum q_rot|| == ||sum q_c||
    qn = l2_normalize_f32(rng.standard_normal((32, dim)).astype(np.float32))
    q_corr = l2_normalize_f32((0.85 * u[None, :] + 0.52 * qn).astype(np.float32))
    q_corr_rot = fwht128x2(q_corr, r1, r2)
    q_corr_sq = np.sum(q_corr * q_corr, axis=-1)
    s_rot = vp._maxsim_query_l2_scale(q_corr_rot, q_corr_sq)
    s_raw = vp._maxsim_query_l2_scale(q_corr, q_corr_sq)
    assert math.isclose(s_rot, s_raw, rel_tol=1e-5)
    assert s_rot > 3.5 * math.sqrt(float(np.sum(q_corr_sq)))

    # Validation guards
    for bad_c in (-0.1, math.nan, math.inf, True, "1.0"):
        with pytest.raises(ValueError, match="coherence_weight"):
            vp._maxsim_query_l2_scale(q_corr_rot, q_corr_sq, coherence_weight=bad_c)  # type: ignore[arg-type]


@pytest.mark.parametrize("l_doc", [4, 8, 16, 64])
def test_maxsim_correlated_mask_queries_100pct_recall_across_B_and_Ldoc(l_doc: int) -> None:
    """Verify 100.0% Recall@10 across `B in {1, 16, 64}` and `L_doc in {4, 8, 16, 64}` (fixing legacy miss cliff)."""
    n_docs = 256
    n_q = 64
    k = 10
    r_max = 128
    z = 2.5

    idx, queries, offs = _build_maxsim_corpus(
        n_docs=n_docs,
        l_doc=l_doc,
        n_q=n_q,
        q_toks=32,
        dim=512,
        correlated=True,
        seed=20261219 + l_doc,
    )

    # Ground truth: exact fixed-R FP16 MaxSim rerank (`rescore_width_z=None`)
    ref_i, _ref_s = idx.search_maxsim(queries, k=k, rerank_top_r=r_max, use_metal=False, rescore_width_z=None)

    # Live fixed `search_maxsim` across B=64, B=16, and B=1 (unfiltered path: vpack.py:6556)
    got_64, _ = idx.search_maxsim(queries, k=k, rerank_top_r=r_max, use_metal=False, rescore_width_z=z)
    rec_64, miss_64 = _recall_at_k(got_64, ref_i, k)
    assert rec_64 == 1.0 and miss_64 == 0, f"L_doc={l_doc} B=64 recall={rec_64} misses={miss_64}"

    got_16, _ = idx.search_maxsim(queries[:16], k=k, rerank_top_r=r_max, use_metal=False, rescore_width_z=z)
    rec_16, miss_16 = _recall_at_k(got_16, ref_i[:16], k)
    assert rec_16 == 1.0 and miss_16 == 0, f"L_doc={l_doc} B=16 recall={rec_16} misses={miss_16}"

    b1_hits = []
    for qi in range(16):
        g1, _ = idx.search_maxsim(queries[qi], k=k, rerank_top_r=r_max, use_metal=False, rescore_width_z=z)
        b1_hits.append(g1)
    rec_1, miss_1 = _recall_at_k(np.stack(b1_hits, axis=0), ref_i[:16], k)
    assert rec_1 == 1.0 and miss_1 == 0, f"L_doc={l_doc} B=1 recall={rec_1} misses={miss_1}"

    # On short docs (L_doc=4), also confirm:
    # (a) legacy `sqrt(sum(q_sq))` genuinely drops Recall@10 (proving test catches the real bug!),
    # (b) C++ `auto` and `numpy` adaptive backends agree exactly, and
    # (c) BOTH filtered MaxSim paths (sparse allow_ids & dense allow_mask) achieve 100.0% Recall@10!
    if l_doc == 4:
        assert idx.rerank_fp16 is not None and idx.codebook_f32 is not None and idx.scale_bias_f16 is not None
        doc_sig_u8, doc_sig_scale = idx._resolve_maxsim_doc_sigma(idx.rerank_fp16, offs)
        q_f16 = np.ascontiguousarray(queries.astype(np.float16).astype(np.float32), dtype=np.float32)

        cand_ids = np.empty((n_q, r_max), dtype=np.int32)
        cand_est = np.empty((n_q, r_max), dtype=np.float32)
        ql2_legacy = np.empty((n_q,), dtype=np.float32)
        ql2_fixed = np.empty((n_q,), dtype=np.float32)
        for qi in range(n_q):
            q_rot, q_sq, q_const = vp._rotate_query_cpu(queries[qi], idx.mu_f32, idx._r1_f32, idx._r2_f32)
            tok_sc = pq4d_c16_score_dense_cpu(q_rot, q_const, idx.codebook_f32, idx.codes_u32, idx.scale_bias_f16)
            doc_sc = np.sum(np.max(tok_sc.reshape(32, n_docs, l_doc), axis=2), axis=0)
            top_c = np.argpartition(-doc_sc, r_max - 1)[:r_max]
            ord_c = np.lexsort((top_c, -doc_sc[top_c]))
            cand_ids[qi] = top_c[ord_c]
            cand_est[qi] = doc_sc[top_c[ord_c]]
            ql2_legacy[qi] = float(np.sqrt(np.sum(q_sq)))
            ql2_fixed[qi] = vp._maxsim_query_l2_scale(q_rot, q_sq)

        leg_i, _ = adaptive_maxsim_fp16_rerank_fast(
            q_f16, cand_ids, cand_est, idx.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
            q_l2_scale=ql2_legacy, k=k, z=z, codec="pq4d_c16", force_adaptive=True, cpu_backend="numpy",
        )
        leg_rec, leg_miss = _recall_at_k(leg_i, ref_i, k)
        assert leg_miss > 0 and leg_rec < 0.995, (
            f"Expected legacy sqrt_sum to exhibit misses on L_doc=4, got recall={leg_rec}, misses={leg_miss}"
        )

        # C++ auto vs numpy exact parity with fixed scale
        fix_np_i, fix_np_s = adaptive_maxsim_fp16_rerank_fast(
            q_f16, cand_ids, cand_est, idx.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
            q_l2_scale=ql2_fixed, k=k, z=z, codec="pq4d_c16", force_adaptive=True, cpu_backend="numpy",
        )
        fix_cpp_i, fix_cpp_s = adaptive_maxsim_fp16_rerank_fast(
            q_f16, cand_ids, cand_est, idx.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
            q_l2_scale=ql2_fixed, k=k, z=z, codec="pq4d_c16", force_adaptive=True, cpu_backend="auto",
        )
        np.testing.assert_array_equal(fix_cpp_i, fix_np_i)
        np.testing.assert_allclose(fix_cpp_s, fix_np_s, atol=1e-5)
        fix_rec, fix_miss = _recall_at_k(fix_cpp_i, ref_i, k)
        assert fix_rec == 1.0 and fix_miss == 0

        # Dense-filtered path (allow_mask -> vpack.py:5739): >= 75% docs allowed -> hits dense filter fast path
        dense_mask = np.ones((n_docs,), dtype=np.bool_)
        dense_mask[::10] = False
        ref_df, _ = idx.search_maxsim(
            queries[:16], k=k, rerank_top_r=r_max, allow_mask=dense_mask, use_metal=False, rescore_width_z=None
        )
        got_df, _ = idx.search_maxsim(
            queries[:16], k=k, rerank_top_r=r_max, allow_mask=dense_mask, use_metal=False, rescore_width_z=z
        )
        rec_df, miss_df = _recall_at_k(got_df, ref_df, k)
        assert rec_df == 1.0 and miss_df == 0

        # Sparse-filtered path (allow_ids -> vpack.py:5630): n_allowed > r_max but <= 12% of corpus
        idx_big, q_big, _ = _build_maxsim_corpus(
            n_docs=1400, l_doc=4, n_q=8, q_toks=32, dim=512, correlated=True, seed=999
        )
        sparse_ids = np.arange(0, 140, dtype=np.int32)  # 10% selectivity (< 12% sparse cutoff) and > r_max=96
        ref_sf, _ = idx_big.search_maxsim(
            q_big, k=k, rerank_top_r=96, allow_ids=sparse_ids, use_metal=False, rescore_width_z=None
        )
        got_sf, _ = idx_big.search_maxsim(
            q_big, k=k, rerank_top_r=96, allow_ids=sparse_ids, use_metal=False, rescore_width_z=z
        )
        rec_sf, miss_sf = _recall_at_k(got_sf, ref_sf, k)
        assert rec_sf == 1.0 and miss_sf == 0


def test_maxsim_uncorrelated_queries_eval_parity_and_zero_byte_overhead(tmp_path: Path) -> None:
    """Verify <= 1.01x eval count on independent queries (B=1, 16, 64) and 0 B index overhead."""
    n_docs = 512
    l_doc = 16
    n_q = 64
    q_toks = 16
    k = 10
    r_max = 128
    z = 2.5

    idx, queries, offs = _build_maxsim_corpus(
        n_docs=n_docs,
        l_doc=l_doc,
        n_q=n_q,
        q_toks=q_toks,
        dim=512,
        correlated=False,
        seed=20261221,
    )
    assert idx.rerank_fp16 is not None and idx.codebook_f32 is not None and idx.scale_bias_f16 is not None
    doc_sig_u8, doc_sig_scale = idx._resolve_maxsim_doc_sigma(idx.rerank_fp16, offs)
    q_f16 = np.ascontiguousarray(queries.astype(np.float16).astype(np.float32), dtype=np.float32)

    cand_ids = np.empty((n_q, r_max), dtype=np.int32)
    cand_est = np.empty((n_q, r_max), dtype=np.float32)
    ql2_legacy = np.empty((n_q,), dtype=np.float32)
    ql2_fixed = np.empty((n_q,), dtype=np.float32)
    for qi in range(n_q):
        q_rot, q_sq, q_const = vp._rotate_query_cpu(queries[qi], idx.mu_f32, idx._r1_f32, idx._r2_f32)
        tok_sc = pq4d_c16_score_dense_cpu(q_rot, q_const, idx.codebook_f32, idx.codes_u32, idx.scale_bias_f16)
        doc_sc = np.sum(np.max(tok_sc.reshape(q_toks, n_docs, l_doc), axis=2), axis=0)
        top_c = np.argpartition(-doc_sc, r_max - 1)[:r_max]
        ord_c = np.lexsort((top_c, -doc_sc[top_c]))
        cand_ids[qi] = top_c[ord_c]
        cand_est[qi] = doc_sc[top_c[ord_c]]
        ql2_legacy[qi] = float(np.sqrt(np.sum(q_sq)))
        ql2_fixed[qi] = vp._maxsim_query_l2_scale(q_rot, q_sq)

    ref_i, _ = idx.search_maxsim(queries, k=k, rerank_top_r=r_max, use_metal=False, rescore_width_z=None)

    for b_sz in (1, 16, 64):
        leg_i, _, leg_st = adaptive_maxsim_fp16_rerank_fast(
            q_f16[:b_sz], cand_ids[:b_sz], cand_est[:b_sz], idx.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
            q_l2_scale=ql2_legacy[:b_sz], k=k, z=z, codec="pq4d_c16", force_adaptive=True, return_stats=True,
        )
        fix_i, _, fix_st = adaptive_maxsim_fp16_rerank_fast(
            q_f16[:b_sz], cand_ids[:b_sz], cand_est[:b_sz], idx.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
            q_l2_scale=ql2_fixed[:b_sz], k=k, z=z, codec="pq4d_c16", force_adaptive=True, return_stats=True,
        )
        ev_leg = float(np.mean(leg_st["evals"]))
        ev_fix = float(np.mean(fix_st["evals"]))
        assert ev_fix < r_max, f"Expected active early-exit on independent queries (B={b_sz}), got {ev_fix}"
        assert ev_fix <= 1.01 * ev_leg + 1e-6, (
            f"Eval inflation > 1.01x on independent queries (B={b_sz}): fixed={ev_fix:.2f} vs legacy={ev_leg:.2f}"
        )
        rec_fix, miss_fix = _recall_at_k(fix_i, ref_i[:b_sz], k)
        rec_leg, _ = _recall_at_k(leg_i, ref_i[:b_sz], k)
        assert rec_fix >= rec_leg and rec_fix == 1.0 and miss_fix == 0

    # Zero-byte index/disk overhead: sigma_u8 stays exact 1 B/doc and .vpack header adds zero new sections
    from fast_search.index import open_compressed_index, save_compressed_index

    assert doc_sig_u8.nbytes == n_docs
    out_vp = tmp_path / "maxsim_fib2.vpack"
    save_compressed_index(out_vp, idx)
    with open_compressed_index(out_vp) as handle:
        assert "doc_sigma_u8" not in handle.header["sections"]
        assert "query_coherence" not in handle.header


def test_fast_search_zero_mlx_import_invariant() -> None:
    """Ensure `fast_search.vpack` and `fast_search.hybrid` CPU paths never import `mlx`."""
    env = dict(os.environ, FAST_SEARCH_DISABLE_METAL="1")
    code = (
        "import sys, numpy as np; "
        "import fast_search.vpack as vp; "
        "import fast_search.hybrid as hyb; "
        "rng = np.random.default_rng(7); "
        "toks = rng.standard_normal((160, 512)).astype(np.float32); "
        "toks /= np.linalg.norm(toks, axis=-1, keepdims=True); "
        "offs = np.arange(0, 161, 4, dtype=np.int32); "
        "idx = vp.CompressedVPackIndex.build(toks, codec='pq4d_c16', doc_offsets=offs, use_metal=False); "
        "q = toks[:16].reshape(2, 8, 512); "
        "_ = idx.search_maxsim(q, k=5, rerank_top_r=32, use_metal=False, rescore_width_z=2.5); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert hasattr(vp, '_maxsim_query_l2_scale'); "
        "assert hasattr(hyb, 'encode_contextual_subchunks')"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr={res.stderr}"
