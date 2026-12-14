"""Tests for Stage-0 Metal GPU search promotions (`fs-id6i`, `fs-v1z4`, `fs-4uyb` Part A).

Covers:
  (a) Zero-MLX import safety under `FAST_SILICON_CPU_ONLY=1`
  (b) Streaming 8K-chunk Metal IVF build parity vs CPU `IVFPQ4DIndex.build`
  (c) Metal IVF (`IVF-GW1B(4bQ)` & `IVF-PQ4D`) search recall, auto-routing, & tie-breaking vs CPU
  (d) Fused `4bQ` query prep (`_q_center_fwht_4bq_metal`, `quantize_query_4bit_planes_mlx`) &
      per-subwarp register-TopK exact numerical/tie parity (`max_abs_diff <= 1e-5`)
  (e) `TileMaxSim` MMA escape recall & score parity (GPU-resident FP16 bypass & chunked dequant)
  (f) `Chimera-UMA` zero-MLX-buffer verification (`"rerank_fp16" not in bufs` + bit-exact top-k scores)
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pytest

from fast_shared import _vpack_ivf_metal as ivf_metal
from fast_shared import vpack_compressed as vp
from fast_shared.cpu_kernels import (
    fp16_maxsim_rerank_candidates_fast,
    rerank_dense_fp16_candidates_fast,
)
from fast_shared.vpack_ivf import IVFPQ4DIndex


def _make_clustered_data(
    n_docs: int,
    dim: int,
    *,
    n_queries: int = 32,
    n_clusters: int = 16,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = vp.l2_normalize_f32(rng.standard_normal((n_clusters, dim)).astype(np.float32))
    c_assign = rng.integers(0, n_clusters, size=n_docs)
    scale = np.float32(1.0 / math.sqrt(float(dim)))
    docs = centers[c_assign] + (np.float32(0.45) * scale) * rng.standard_normal((n_docs, dim)).astype(np.float32)
    docs = vp.l2_normalize_f32(docs)
    q_assign = rng.integers(0, n_clusters, size=n_queries)
    queries = centers[q_assign] + (np.float32(0.35) * scale) * rng.standard_normal((n_queries, dim)).astype(np.float32)
    queries = vp.l2_normalize_f32(queries)
    return docs, queries


def _recall_at_k(pred_ids: np.ndarray, gt_ids: np.ndarray, k: int = 10) -> float:
    n_q = int(pred_ids.shape[0])
    hits = 0
    for i in range(n_q):
        gt_set = {int(x) for x in gt_ids[i, :k]}
        for x in pred_ids[i, :k]:
            if int(x) in gt_set:
                hits += 1
    return float(hits) / float(max(1, n_q * k))


def _exact_gt_ids(docs: np.ndarray, queries: np.ndarray, k: int = 10) -> np.ndarray:
    sims = queries @ docs.T
    ids = np.broadcast_to(np.arange(docs.shape[0], dtype=np.int64)[None, :], sims.shape)
    order = np.lexsort((ids, -sims), axis=-1)[:, :k]
    return order.astype(np.int64)


# ---------------------------------------------------------------------------
# (a) Zero-MLX Import Safety & Auto-Routing Policy (Pure CPU)
# ---------------------------------------------------------------------------


def test_zero_mlx_import_safety_under_cpu_only_env() -> None:
    """Importing promoted modules & running CPU fallback under FAST_SILICON_CPU_ONLY=1 must never load mlx."""
    code = """
import sys
import numpy as np
from fast_shared import _vpack_ivf_metal as ivf_m
from fast_shared import vpack_compressed as vp
from fast_shared import _vpack_gw1b as gw1b
from fast_shared import _vpack_pq4d as pq4d

assert "mlx" not in sys.modules, f"mlx unexpectedly loaded: {[k for k in sys.modules if 'mlx' in k]}"
assert "mlx.core" not in sys.modules
assert not vp.metal_available()
assert not ivf_m.should_use_metal_ivf(1_000_000, 64, force_metal=False)

rng = np.random.default_rng(7)
docs = vp.l2_normalize_f32(rng.standard_normal((96, 128)).astype(np.float32))
idx = ivf_m.build_ivfpq4d_metal(docs, nlist=8, kmeans_iters=4, pq_iters=4, use_metal="auto")
sc, dids = ivf_m.search_ivfpq4d_metal(idx, docs[:8], top_k=5, nprobe=4)
assert sc.shape == (8, 5) and dids.shape == (8, 5)
assert np.all(dids[:, 0] == np.arange(8))
assert "mlx" not in sys.modules
assert "mlx.core" not in sys.modules
"""
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_ivf_metal_auto_routing_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact UMA auto-routing boundary: N<=250K & B<4 -> CPU; B>=4 or N>250K -> Metal."""
    monkeypatch.setattr(ivf_metal, "_resolve_use_metal", lambda mode: object())
    assert not ivf_metal.should_use_metal_ivf(100_000, 1)
    assert not ivf_metal.should_use_metal_ivf(250_000, 1)
    assert not ivf_metal.should_use_metal_ivf(250_000, 3)
    assert ivf_metal.should_use_metal_ivf(250_000, 4)
    assert ivf_metal.should_use_metal_ivf(250_001, 1)
    assert ivf_metal.should_use_metal_ivf(1_000_000, 1)
    assert ivf_metal.should_use_metal_ivf(10_000, 1, force_metal=True)
    assert not ivf_metal.should_use_metal_ivf(1_000_000, 64, has_filter=True, force_metal=True)
    assert not ivf_metal.should_use_metal_ivf(1_000_000, 64, dim=4096, force_metal=True)

    # Confirm non-recursive hook protocol (_fallback_cpu=False returns None when auto-routing picks CPU)
    docs, queries = _make_clustered_data(128, 128, n_queries=4, n_clusters=4, seed=11)
    idx = IVFPQ4DIndex.build(docs, nlist=4, kmeans_iters=4, pq_iters=4)
    assert ivf_metal.search_ivfpq4d_metal(idx, queries[0], top_k=5, nprobe=2, _fallback_cpu=False) is None


# ---------------------------------------------------------------------------
# (b) Metal Streaming IVF Build Parity vs CPU (`fs-id6i`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("dim", [384, 1024])
def test_metal_streaming_ivf_build_parity_vs_cpu(dim: int) -> None:
    """Streaming 8K-chunk Metal IVF build returns a valid IVFPQ4DIndex with parity vs CPU build."""
    docs, queries = _make_clustered_data(1024, dim, n_queries=32, n_clusters=16, seed=2026 + dim)
    gt = _exact_gt_ids(docs, queries, k=10)
    custom_ids = np.arange(10_000, 10_000 + docs.shape[0], dtype=np.int64)

    cpu_idx = IVFPQ4DIndex.build(
        docs,
        nlist=16,
        doc_ids=custom_ids,
        kmeans_iters=10,
        pq_iters=8,
        include_rerank_fp16=True,
    )
    gpu_idx = ivf_metal.build_ivfpq4d_metal(
        docs,
        nlist=16,
        doc_ids=custom_ids,
        kmeans_iters=10,
        pq_iters=8,
        chunk_rows=256,
        include_rerank_fp16=True,
        use_metal=True,
    )
    assert isinstance(gpu_idx, IVFPQ4DIndex)
    assert gpu_idx.num_vectors == cpu_idx.num_vectors == docs.shape[0]
    assert gpu_idx.nlist == cpu_idx.nlist == 16
    assert int(np.sum(gpu_idx.list_sizes)) == docs.shape[0]
    assert float(np.max(np.abs(gpu_idx.mu_f32 - cpu_idx.mu_f32))) <= 1e-4
    assert gpu_idx.rerank_fp16 is not None and cpu_idx.rerank_fp16 is not None
    assert float(np.max(np.abs(gpu_idx.rerank_fp16.astype(np.float32) - cpu_idx.rerank_fp16.astype(np.float32)))) <= 1e-3

    # Recall@10 parity under CPU search and Metal search (mapped back from custom_ids)
    _, cpu_ids = cpu_idx.search(queries, top_k=10, nprobe=6, rerank_k=64)
    _, gpu_built_cpu_ids = gpu_idx.search(queries, top_k=10, nprobe=6, rerank_k=64)
    _, gpu_built_metal_ids = ivf_metal.search_ivfpq4d_metal(gpu_idx, queries, top_k=10, nprobe=6, rerank_k=64)

    r10_cpu = _recall_at_k(cpu_ids - 10_000, gt, 10)
    r10_gpu_cpu = _recall_at_k(gpu_built_cpu_ids - 10_000, gt, 10)
    r10_gpu_metal = _recall_at_k(gpu_built_metal_ids - 10_000, gt, 10)
    assert r10_cpu >= 0.85
    assert abs(r10_gpu_cpu - r10_cpu) <= 0.03
    assert abs(r10_gpu_metal - r10_gpu_cpu) <= 0.02

    # Stage-1-only (include_rerank_fp16=False) and empty / nlist=1 edge cases
    no_rr = ivf_metal.build_ivfpq4d_metal(
        docs[:256], nlist=1, chunk_rows=128, include_rerank_fp16=False, use_metal=True
    )
    assert no_rr.rerank_fp16 is None and no_rr.nlist == 1
    empty_idx = ivf_metal.build_ivfpq4d_metal(np.empty((0, dim), dtype=np.float32), nlist=8, use_metal=True)
    assert empty_idx.num_vectors == 0 and empty_idx.nlist == 0

    # Incremental append invalidates cached Metal mirror cleanly
    extra = docs[:4].copy()
    extra_ids = np.array([999_001, 999_002, 999_003, 999_004], dtype=np.int64)
    gpu_idx.append(extra, doc_ids=extra_ids)
    sc_post, ids_post = ivf_metal.search_ivfpq4d_metal(gpu_idx, extra, top_k=2, nprobe=16, force_metal=True)
    assert sc_post.shape == (4, 2)
    for qi in range(4):
        assert int(extra_ids[qi]) in set(ids_post[qi].tolist())


# ---------------------------------------------------------------------------
# (c) Metal IVF Search Recall, Both Codecs, & Deterministic Tie-Breaking (`fs-id6i`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_metal_ivf_search_recall_tie_breaking_and_codecs() -> None:
    """Verify Metal IVF-PQ4D and IVF-GW1B(4bQ) recall, Chimera rerank, and deterministic tie-breaking."""
    docs, queries = _make_clustered_data(1536, 1024, n_queries=32, n_clusters=16, seed=77)
    gt = _exact_gt_ids(docs, queries, k=10)

    # 1. MetalIVFIndex supporting both gw1b_fwht (4bQ) and pq4d_c16
    m_both = ivf_metal.MetalIVFIndex.build(
        docs, nlist=16, codec="both", kmeans_iters=10, pq_iters=8, chunk_rows=512, include_rerank_fp16=True
    )
    for codec in ("gw1b_fwht", "pq4d_c16"):
        sc_gpu, ids_gpu = m_both.search(queries, top_k=10, nprobe=8, rerank_k=64, codec=codec, rerank_on_cpu=False)
        r10 = _recall_at_k(ids_gpu, gt, 10)
        assert r10 >= 0.90, f"Low Metal IVF {codec} Recall@10={r10:.4f}"
        assert np.all(np.diff(sc_gpu, axis=1) <= 1e-6)

    # 2. Chimera-UMA zero-copy CPU rerank on MetalIVFIndex never allocates rerank_fp16 on GPU
    m_ch = ivf_metal.MetalIVFIndex.build(
        docs, nlist=16, codec="gw1b_fwht", kmeans_iters=8, chunk_rows=512, include_rerank_fp16=True
    )
    sc_ch, ids_ch = m_ch.search(queries[:16], top_k=10, nprobe=8, rerank_k=64, rerank_on_cpu=True)
    assert "rerank_fp16" not in m_ch._mlx_cache
    assert _recall_at_k(ids_ch, gt[:16], 10) >= 0.90
    assert sc_ch.shape == (16, 10)

    # 3. Deterministic tie-breaking vs CPU IVFPQ4DIndex on identical duplicate vectors
    rng = np.random.default_rng(314)
    tie_docs = vp.l2_normalize_f32(rng.standard_normal((512, 384)).astype(np.float32))
    tie_docs[:80] = tie_docs[0]
    tie_ivf = IVFPQ4DIndex.build(tie_docs, nlist=8, kmeans_iters=6, pq_iters=6, include_rerank_fp16=True)
    for rerank_k in (64, 0):
        cpu_sc, cpu_ids = tie_ivf.search(tie_docs[:4], top_k=10, nprobe=8, rerank_k=rerank_k)
        gpu_sc, gpu_ids = ivf_metal.search_ivfpq4d_metal(
            tie_ivf, tie_docs[:4], top_k=10, nprobe=8, rerank_k=rerank_k, force_metal=True
        )
        np.testing.assert_array_equal(gpu_ids, cpu_ids)
        assert np.all(gpu_ids[0] == np.arange(10, dtype=np.int64))
        assert float(np.max(np.abs(gpu_sc - cpu_sc))) <= 2e-3

    # 4. Under-filled probed set (top_k > probed count) pads cleanly with -1 and -1e30
    tiny_ivf = IVFPQ4DIndex.build(docs[:6], nlist=6, kmeans_iters=4, pq_iters=4, include_rerank_fp16=True)
    t_sc, t_ids = ivf_metal.search_ivfpq4d_metal(tiny_ivf, docs[0], top_k=10, nprobe=1, force_metal=True)
    assert t_sc.shape == (10,) and t_ids.shape == (10,)
    assert int(t_ids[0]) == 0
    assert np.all(t_ids[t_ids < 0] == -1)
    assert np.all(t_sc[t_ids < 0] == np.float32(-1e30))


# ---------------------------------------------------------------------------
# (d) Fused 4bQ Prep & Register-TopK Exact Numerical Parity (`fs-v1z4` Part A)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
def test_fused_4bq_prep_and_register_topk_exact_parity(dim: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fused 4bQ prep & single-pass register-TopK match reference within <= 1e-5 and exact ties."""
    import mlx.core as mx  # noqa: PLC0415

    docs, queries = _make_clustered_data(1024, dim, n_queries=17, n_clusters=8, seed=909 + dim)
    docs[0] = 0.0  # zero-doc sentinel
    queries = queries.copy()
    queries[1] = 0.0  # zero-query sentinel

    idx = vp.CompressedVPackIndex.build(docs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    bufs = idx._get_mlx_buffers(mx, need_rerank=False)
    q_norm = vp.l2_normalize_f32(queries)
    q_mx = mx.array(q_norm, dtype=mx.float32)

    # 1. Standalone fused quantize_query_4bit_planes_mlx vs CPU
    q_rot_cpu, _, q_const_cpu = vp._rotate_query_cpu(q_norm, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    planes_cpu, delta_cpu = vp.quantize_query_4bit_planes_cpu(q_rot_cpu)
    planes_mlx, delta_mlx = vp.quantize_query_4bit_planes_mlx(mx.array(q_rot_cpu, dtype=mx.float32))
    mx.eval(planes_mlx, delta_mlx)
    np.testing.assert_array_equal(np.array(planes_mlx), planes_cpu)
    assert float(np.max(np.abs(np.array(delta_mlx) - delta_cpu))) <= 1e-5

    # 2. Fused _q_center_fwht_4bq_metal vs unfused (_q_center_fwht_rotate_metal + quantize_query_4bit_planes_mlx)
    f_planes, f_delta, f_const = vp._q_center_fwht_4bq_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
    u_rot, u_const = vp._q_center_fwht_rotate_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
    u_planes, u_delta = vp.quantize_query_4bit_planes_mlx(u_rot)
    mx.eval(f_planes, f_delta, f_const, u_planes, u_delta, u_const)
    np.testing.assert_array_equal(np.array(f_planes), np.array(u_planes))
    assert float(np.max(np.abs(np.array(f_delta) - np.array(u_delta)))) <= 1e-5
    assert float(np.max(np.abs(np.array(f_const) - np.array(u_const)))) <= 1e-5
    assert float(np.max(np.abs(np.array(f_const) - q_const_cpu))) <= 1e-5

    # 3. Single-pass fused per-subwarp register-TopK vs exhaustive Metal gw1b 4bQ + lexsort
    full_sc_mx = vp.gw1b_4bq_dense_batch_score_metal(
        f_planes[:1], f_delta[:1], f_const[:1], bufs["codes"], bufs["norms"], dim
    )
    fused_ids_mx, fused_sc_mx = vp.gw1b_4bq_dense_fused_topk_metal(
        f_planes[:1], f_delta[:1], f_const[:1], bufs["codes"], bufs["norms"], dim, k=32
    )
    mx.eval(full_sc_mx, fused_ids_mx, fused_sc_mx)
    full_sc = np.array(full_sc_mx, dtype=np.float32)[0]
    ref_ids = np.lexsort((np.arange(docs.shape[0], dtype=np.int32), -full_sc))[:32]
    ref_sc = full_sc[ref_ids]

    got_ids_raw = np.array(fused_ids_mx, dtype=np.int32)[0]
    got_sc_raw = np.array(fused_sc_mx, dtype=np.float32)[0]
    got_ord = np.lexsort((got_ids_raw, -got_sc_raw))
    np.testing.assert_array_equal(got_ids_raw[got_ord], ref_ids)
    assert float(np.max(np.abs(got_sc_raw[got_ord] - ref_sc))) <= 1e-5

    # 4. End-to-end search_dense with lowered _GW1B_FUSED_TOPK_MIN_N threshold + adversarial ties
    tie_docs = docs.copy()
    tie_docs[10:90] = tie_docs[10]
    tie_idx = vp.CompressedVPackIndex.build(tie_docs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    ref_i, ref_s = tie_idx.search_dense(tie_docs[10], k=16, use_metal=False, query_bits=4)
    monkeypatch.setattr(vp, "_GW1B_FUSED_TOPK_MIN_N", 512)
    got_i, got_s = tie_idx.search_dense(tie_docs[10], k=16, use_metal=True, query_bits=4)
    np.testing.assert_array_equal(got_i, ref_i)
    assert float(np.max(np.abs(got_s - ref_s))) <= 1e-5


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_select_topk_2d_metal_b1_large_n_exact_stable_ties() -> None:
    """B=1 large-N Hist11 path in _select_topk_indices_2d_metal matches stable ascending tail exactly."""
    import mlx.core as mx  # noqa: PLC0415

    rng = np.random.default_rng(42)
    scores = rng.normal(size=(1, 70_000)).astype(np.float32)
    scores[0, 100:600] = 5.0  # 500-way tie spanning cutoff
    scores[0, 10:20] = np.inf
    scores[0, 20:25] = np.nan
    scores[0, ::1000] = -0.0

    expected = np.sort(np.argsort(scores, axis=1, kind="stable")[:, -64:])
    got = vp._select_topk_indices_2d_metal(mx, mx.array(scores), 64, out_dtype=mx.uint32)
    mx.eval(got)
    np.testing.assert_array_equal(np.sort(np.array(got, dtype=np.int64)), expected)


# ---------------------------------------------------------------------------
# (e) TileMaxSim MMA Escape Recall & Score Parity (`fs-v1z4` Part B)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_tilemaxsim_mma_escape_recall_and_score_parity() -> None:
    """Verify both GPU-resident FP16 bypass and chunked pq4d->fp16 dequant MMA escape."""
    import mlx.core as mx  # noqa: PLC0415

    docs, queries = _make_clustered_data(4096, 512, n_queries=64, n_clusters=16, seed=555)
    docs[0] = 0.0  # zero-doc sentinel
    gt = _exact_gt_ids(docs, queries, k=10)

    # 1. GPU-resident rerank_fp16 exact FP16 mx.matmul bypass (B=64, N=4096 -> auto triggers!)
    idx_rr = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", include_rerank_fp16=True, pq_iters=8, use_metal=False)
    ids_lut, sc_lut = idx_rr.search_dense(queries, k=10, rerank_top_r=64, use_metal=True, rerank_on_cpu=False, mma_escape=False)
    ids_mma, sc_mma = idx_rr.search_dense(queries, k=10, rerank_top_r=64, use_metal=True, rerank_on_cpu=False, mma_escape="auto")
    r10_lut = _recall_at_k(ids_lut, gt, 10)
    r10_mma = _recall_at_k(ids_mma, gt, 10)
    assert r10_mma >= r10_lut - 0.002 and r10_mma >= 0.99
    # Verify returned scores match exact FP16 dot products
    q_f16 = queries.astype(np.float16).astype(np.float32)
    assert idx_rr.rerank_fp16 is not None
    ref_exact_sc = np.take_along_axis(q_f16 @ idx_rr.rerank_fp16.astype(np.float32).T, ids_mma, axis=1)
    assert float(np.max(np.abs(sc_mma - ref_exact_sc))) <= 1e-3

    # 2. Chunked pq4d->fp16 dequant + MMA escape (multi-chunk scratch cap + zero-doc sentinel!)
    idx_s1 = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", include_rerank_fp16=False, pq_iters=8, use_metal=False)
    bufs = idx_s1._get_mlx_buffers(mx, need_rerank=False)
    q_mx = mx.array(queries, dtype=mx.float32)
    q_rot, q_const = vp._q_center_fwht_rotate_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
    # Force multiple chunks with non-multiple tail via small chunk_bytes (1 MiB -> 1024 rows/chunk)
    mma_ids_mx, mma_sc_mx = vp.pq4d_c16_dense_mma_topk_metal(
        q_rot, q_const, bufs["codebook"], bufs["codes"], bufs["scale_bias"], k=64, chunk_bytes=1 << 20
    )
    lut_sc_mx = vp.pq4d_c16_dense_batch_score_metal(
        q_rot, q_const, bufs["codebook"], bufs["cb_half_n2"], bufs["codes"], bufs["scale_bias"]
    )
    mx.eval(mma_ids_mx, mma_sc_mx, lut_sc_mx)
    mma_ids_np = np.array(mma_ids_mx, dtype=np.int32)
    mma_sc_np = np.array(mma_sc_mx, dtype=np.float32)
    lut_sc_np = np.array(lut_sc_mx, dtype=np.float32)
    ref_at_mma = np.take_along_axis(lut_sc_np, mma_ids_np, axis=1)
    assert float(np.max(np.abs(mma_sc_np - ref_at_mma))) <= 3e-3

    # End-to-end Chimera-UMA + chunked MMA escape (offloaded rerank_fp16)
    ids_ch_lut, _ = idx_rr.search_dense(queries, k=10, rerank_top_r=64, use_metal=True, rerank_on_cpu=True, mma_escape=False)
    ids_ch_mma, _ = idx_rr.search_dense(queries, k=10, rerank_top_r=64, use_metal=True, rerank_on_cpu=True, mma_escape=True)
    assert abs(_recall_at_k(ids_ch_mma, gt, 10) - _recall_at_k(ids_ch_lut, gt, 10)) <= 0.005


# ---------------------------------------------------------------------------
# (f) Chimera-UMA Zero-MLX-Buffer Verification (`fs-4uyb` Part A)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16"])
def test_chimera_uma_dense_zero_mlx_buffer_and_bit_exact_scores(
    codec: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chimera-UMA keeps rerank_fp16 out of _mlx_cache and matches CPU NEON rerank bit-exactly."""
    import mlx.core as mx  # noqa: PLC0415

    docs, queries = _make_clustered_data(512, 384, n_queries=132, n_clusters=8, seed=808)
    idx = vp.CompressedVPackIndex.build(docs, codec=codec, include_rerank_fp16=True, pq_iters=6, use_metal=False)
    assert idx.rerank_fp16 is not None

    # Exercise B=1, B=16, and B=132 (triggers 2-microbatch GPU/CPU pipelining!)
    for q_sub in (queries[0], queries[:16], queries):
        ids_ch, sc_ch = idx.search_dense(
            q_sub,
            k=10,
            rerank_top_r=64,
            use_metal=True,
            rerank_on_cpu=True,
            mma_escape=False,
            query_cone_proj="off",
        )
        assert "rerank_fp16" not in idx._mlx_cache, f"rerank_fp16 leaked into _mlx_cache for {codec}"

        # Bit-exact verification against CPU NEON rerank on identical GPU Stage-1 candidates
        q2 = vp.l2_normalize_f32(q_sub[None, :] if q_sub.ndim == 1 else q_sub)
        bufs = idx._get_mlx_buffers(mx, need_rerank=False, rerank_on_cpu=True)
        assert "rerank_fp16" not in bufs
        s1_mx = idx._score_dense_stage1_metal(mx, bufs, mx.array(q2, dtype=mx.float32), query_bits=4)
        cids_mx = vp._select_topk_indices_2d_metal(mx, s1_mx, 64, out_dtype=mx.uint32)
        mx.eval(cids_mx)
        ref_i, ref_s = rerank_dense_fp16_candidates_fast(
            np.ascontiguousarray(q2.astype(np.float16).astype(np.float32), dtype=np.float32),
            idx.rerank_fp16,
            np.array(cids_mx, dtype=np.int32),
            k=10,
        )
        if q_sub.ndim == 1:
            ref_i, ref_s = ref_i[0], ref_s[0]
        np.testing.assert_array_equal(ids_ch, ref_i)
        np.testing.assert_array_equal(sc_ch.view(np.uint32), ref_s.view(np.uint32))

    # Auto threshold triggers Chimera-UMA automatically without creating rerank_fp16 buffer
    idx_auto = vp.CompressedVPackIndex.build(docs, codec=codec, include_rerank_fp16=True, pq_iters=6, use_metal=False)
    monkeypatch.setattr(vp, "CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES", 1024)
    ids_auto, sc_auto = idx_auto.search_dense(queries[:8], k=10, rerank_top_r=64, use_metal=True, rerank_on_cpu="auto")
    assert "rerank_fp16" not in idx_auto._mlx_cache

    # Compare Chimera-UMA against all-GPU rerank_on_cpu=False
    ids_gpu, sc_gpu = idx.search_dense(
        queries[:8], k=10, rerank_top_r=64, use_metal=True, rerank_on_cpu=False, mma_escape=False
    )
    assert "rerank_fp16" in idx._mlx_cache
    np.testing.assert_array_equal(ids_auto, ids_gpu)
    assert float(np.max(np.abs(sc_auto - sc_gpu))) <= 1e-4


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16"])
def test_chimera_uma_maxsim_zero_mlx_buffer_and_bit_exact_scores(codec: str) -> None:
    """Chimera-UMA MaxSim keeps rerank_fp16 out of _mlx_cache and matches CPU NEON rerank bit-exactly."""
    import mlx.core as mx  # noqa: PLC0415

    rng = np.random.default_rng(606)
    # 420 docs * 8 toks = 3360 tokens (> 3200 small-corpus direct-FP16 bypass cap) so both
    # Chimera-UMA and all-GPU paths run identical Stage-1 + Stage-2 rerank.
    n_docs, tok_per_doc, dim = 420, 8, 256
    toks = vp.l2_normalize_f32(rng.standard_normal((n_docs * tok_per_doc, dim)).astype(np.float32))
    offs = np.arange(0, n_docs * tok_per_doc + 1, tok_per_doc, dtype=np.int32)
    q_toks = vp.l2_normalize_f32(rng.standard_normal((6, 4, dim)).astype(np.float32))

    idx = vp.CompressedVPackIndex.build(
        toks, codec=codec, doc_offsets=offs, include_rerank_fp16=True, pq_iters=6, use_metal=False
    )
    assert idx.rerank_fp16 is not None

    for q_in in (q_toks[0], q_toks):
        ids_ch, sc_ch = idx.search_maxsim(
            q_in, k=5, rerank_top_r=24, use_metal=True, rerank_on_cpu=True
        )
        assert "rerank_fp16" not in idx._mlx_cache

        q3 = vp.l2_normalize_f32(q_in[None, :, :] if q_in.ndim == 2 else q_in)
        bufs = idx._get_mlx_buffers(mx, need_rerank=False, rerank_on_cpu=True)
        assert "rerank_fp16" not in bufs
        if q3.shape[0] == 1:
            s1_2d = idx._score_maxsim_stage1_metal(bufs, mx.array(q3[0], dtype=mx.float32), bufs["doc_offsets"])[None, :]
        else:
            s1_2d = idx._score_maxsim_stage1_metal(bufs, mx.array(q3, dtype=mx.float32), bufs["doc_offsets"])
        cids_mx = vp._select_topk_indices_2d_metal(mx, s1_2d, 24, out_dtype=mx.int32)
        mx.eval(cids_mx)
        cids_np = np.array(cids_mx, dtype=np.int32)
        q_f16 = q3.astype(np.float16).astype(np.float32)
        ref_cand_sc = fp16_maxsim_rerank_candidates_fast(q_f16, idx.rerank_fp16, offs, cids_np, agg="sum")
        ref_i = np.empty((q3.shape[0], 5), dtype=np.int32)
        ref_s = np.empty((q3.shape[0], 5), dtype=np.float32)
        for qi in range(q3.shape[0]):
            ord_i = np.lexsort((cids_np[qi], -ref_cand_sc[qi]))[:5]
            ref_i[qi] = cids_np[qi, ord_i]
            ref_s[qi] = ref_cand_sc[qi, ord_i]
        if q_in.ndim == 2:
            ref_i, ref_s = ref_i[0], ref_s[0]
        np.testing.assert_array_equal(ids_ch, ref_i)
        np.testing.assert_array_equal(sc_ch.view(np.uint32), ref_s.view(np.uint32))

    # Full-rerank bypass (eff_r >= n_docs) also keeps rerank_fp16 off MLX GPU
    ids_full, sc_full = idx.search_maxsim(q_toks, k=5, rerank_top_r=n_docs, use_metal=True, rerank_on_cpu=True)
    assert "rerank_fp16" not in idx._mlx_cache
    assert ids_full.shape == (6, 5) and sc_full.shape == (6, 5)

    # Agreement against all-GPU rerank_on_cpu=False
    ids_gpu, sc_gpu = idx.search_maxsim(q_toks, k=5, rerank_top_r=24, use_metal=True, rerank_on_cpu=False)
    assert "rerank_fp16" in idx._mlx_cache
    np.testing.assert_array_equal(ids_ch, ids_gpu)
    assert float(np.max(np.abs(sc_ch - sc_gpu))) <= 1e-3


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16"])
def test_metal_ivf_batch_parity_b1_b4_b16_b32_and_total_nbytes(codec: str) -> None:
    """Verify MetalIVFIndex exposes total_nbytes/num_docs and preserves recall across B=1,4,16,32 (fs-id6i)."""
    from fast_shared._vpack_ivf_metal import MetalIVFIndex  # noqa: PLC0415

    rng = np.random.default_rng(707)
    n_docs, dim = 4096, 256
    # Clustered corpus so many true neighbors share lists and stress per-subwarp Top-M eviction.
    centers = vp.l2_normalize_f32(rng.standard_normal((32, dim)).astype(np.float32))
    assign = rng.integers(0, 32, size=n_docs)
    docs = vp.l2_normalize_f32(centers[assign] + 0.25 * rng.standard_normal((n_docs, dim)).astype(np.float32))
    queries = vp.l2_normalize_f32(centers[rng.integers(0, 32, size=32)] + 0.25 * rng.standard_normal((32, dim)).astype(np.float32))

    idx = MetalIVFIndex.build(docs, nlist=32, codec=codec, pq_iters=6, include_rerank_fp16=True)
    assert idx.num_docs == idx.num_vectors == n_docs
    assert idx.total_nbytes > n_docs * dim * 2  # at least FP16 rerank bytes + codes

    # Reference B=1 top-10 IDs
    ref_ids = np.vstack([idx.search(queries[i : i + 1], top_k=10, nprobe=16, rerank_k=128)[1] for i in range(32)])
    for b in (4, 16, 32):
        got = np.vstack([
            idx.search(queries[s : s + b], top_k=10, nprobe=16, rerank_k=128)[1]
            for s in range(0, 32, b)
        ])
        overlap = sum(len(set(r.tolist()) & set(g.tolist())) for r, g in zip(ref_ids, got)) / (32 * 10)
        assert overlap >= 0.995, f"{codec} B={b} diverged from B=1: overlap={overlap:.4f}"
