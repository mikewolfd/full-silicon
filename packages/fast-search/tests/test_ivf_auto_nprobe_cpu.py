"""Pure-CPU tests for `fs-kfdo` Part B: Auto-`nprobe` & Cross-Shard Stage-2 `fs-gwr8` Rerank Pooling in `ivf.py`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from fast_search.ivf import IVFPQ4DIndex, compute_auto_nprobe
from fast_search.vpack import l2_normalize_f32


def _make_clustered(n_docs: int, dim: int, n_queries: int, n_topics: int, *, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    axis = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    eig = np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.5)
    t_noise = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32) * eig)
    topics = l2_normalize_f32(0.55 * axis[None, :] + 0.83 * t_noise)
    assign = rng.integers(0, n_topics, size=n_docs)
    d_noise = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32) * eig)
    docs = l2_normalize_f32(0.86 * topics[assign] + 0.51 * d_noise)
    q_assign = rng.integers(0, n_topics, size=n_queries)
    q_noise = l2_normalize_f32(rng.standard_normal((n_queries, dim)).astype(np.float32) * eig)
    queries = l2_normalize_f32(0.86 * topics[q_assign] + 0.51 * q_noise)
    return (
        np.ascontiguousarray(docs, dtype=np.float32),
        np.ascontiguousarray(queries, dtype=np.float32),
    )


def _recall_at_k(pred: np.ndarray, gt: np.ndarray, k: int) -> float:
    hits = 0
    for qi in range(int(pred.shape[0])):
        hits += len(set(pred[qi, :k].tolist()) & set(gt[qi, :k].tolist()))
    return float(hits) / float(max(1, int(pred.shape[0]) * k))


def test_compute_auto_nprobe_formula_clamping_and_validation() -> None:
    """Verify exact `ceil(1.3 * log10(max(k, 10)) * sqrt(nlist))` clamped `[1, nlist]`."""
    for nlist in (1, 16, 256, 1024, 4096):
        for k in (1, 10, 50, 100):
            expected = max(1, min(nlist, math.ceil(1.3 * math.log10(max(k, 10)) * math.sqrt(nlist))))
            assert compute_auto_nprobe(nlist, k) == expected
    assert compute_auto_nprobe(256, 1) == 21
    assert compute_auto_nprobe(256, 10) == 21
    assert compute_auto_nprobe(256, 50) == 36
    assert compute_auto_nprobe(256, 100) == 42
    assert compute_auto_nprobe(1024, 10) == 42
    assert compute_auto_nprobe(1024, 100) == 84
    assert compute_auto_nprobe(1024, 10, max_nprobe=12) == 12
    assert compute_auto_nprobe(0, 10) == 0

    docs, queries = _make_clustered(256, 128, 4, 16, seed=11)
    idx = IVFPQ4DIndex.build(docs, nlist=16, kmeans_iters=4, pq_iters=4)
    for bad in (0, -3, True, False, "fast", "AUTO"):
        with pytest.raises(ValueError, match="nprobe"):
            idx.search(queries, top_k=5, nprobe=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("nlist", [256, 1024])
def test_auto_nprobe_recall_across_k_and_batch_parity(nlist: int) -> None:
    """Verify `nprobe='auto'` hits >= 92% recall across `k in {1, 10, 50, 100}` and matches explicit int."""
    n_docs = 6400 if nlist == 256 else 12000
    docs, queries = _make_clustered(n_docs, 128, 32, min(nlist, 256), seed=500 + nlist)
    idx = IVFPQ4DIndex.build(
        docs,
        nlist=nlist,
        residual_mu_c=True,
        radial_comp=True,
        soar_lambda=1.0,
        soar_spill_frac=0.5,
        kmeans_iters=8,
        pq_iters=8,
        max_threads=4,
    )
    exact = queries @ docs.T
    gt_100 = np.argsort(-exact, axis=1)[:, :100]

    for k in (1, 10, 50, 100):
        exp_np = compute_auto_nprobe(idx.nlist, k)
        rk = max(k * 4, 64)
        sc_auto, id_auto = idx.search(queries, top_k=k, nprobe="auto", rerank_k=rk, max_threads=4)
        sc_expl, id_expl = idx.search(queries, top_k=k, nprobe=exp_np, rerank_k=rk, max_threads=4)
        assert np.array_equal(id_auto, id_expl)
        assert np.array_equal(sc_auto, sc_expl)
        rec = _recall_at_k(id_auto, gt_100, k)
        assert rec >= 0.92, f"nlist={nlist}, k={k}, nprobe={exp_np}: recall={rec:.4f} < 0.92"

    # Batch parity B in {1, 2, 4, 8, 16}
    sc_16, id_16 = idx.search(queries[:16], top_k=10, nprobe="auto", max_threads=4)
    for bs in (1, 2, 4, 8, 16):
        sc_b, id_b = idx.search(queries[:bs], top_k=10, nprobe="auto", max_threads=4)
        assert np.array_equal(id_b, id_16[:bs])
        np.testing.assert_allclose(sc_b, sc_16[:bs], atol=1e-6)


@pytest.mark.parametrize("residual_mu_c", [False, True])
@pytest.mark.parametrize("use_custom_ids", [False, True])
def test_cross_shard_stage2_gwr8_pooling_and_mmap_roundtrip(
    tmp_path: Path,
    residual_mu_c: bool,
    use_custom_ids: bool,
) -> None:
    """Verify cross-shard Stage-2 `fs-gwr8` rerank pooling cuts FP16 evals while keeping high recall."""
    docs, queries = _make_clustered(3200, 128, 16, 32, seed=707)
    custom_ids = (
        (np.int64(1 << 34) + np.arange(1000, 1000 + len(docs), dtype=np.int64))
        if use_custom_ids
        else None
    )

    idx = IVFPQ4DIndex.build(
        docs,
        nlist=32,
        doc_ids=custom_ids,
        residual_mu_c=residual_mu_c,
        soar_lambda=1.0 if residual_mu_c else 0.0,
        soar_spill_frac=0.5 if residual_mu_c else 0.0,
        include_sigma_u8=True,
        kmeans_iters=8,
        pq_iters=8,
        max_threads=2,
    )
    assert idx.sigma_u8 is not None and idx.sigma_u8.shape == (len(docs),)
    assert idx.sigma_scale > 0.0

    # Fixed-R reference (rerank_k=256)
    sc_fix, id_fix = idx.search(queries, top_k=10, nprobe="auto", rerank_k=256, max_threads=2)

    # Pooled cross-shard Stage-2 fs-gwr8 adaptive rerank (z=3.25) across backends
    for be in ("auto", "portable_cpp", "numpy"):
        sc_ad, id_ad = idx.search(
            queries,
            top_k=10,
            nprobe="auto",
            rerank_k=256,
            rescore_width_z=3.25,
            cpu_backend=be,
            max_threads=2,
        )
        assert idx._last_adaptive_stats is not None
        assert idx._last_adaptive_stats.get("used_adaptive") is True
        assert idx._last_adaptive_stats.get("pooled_across_clusters") is True
        mean_evals = float(np.mean(idx._last_adaptive_stats["evals"]))
        assert mean_evals < 256.0, f"Expected adaptive early-exit evals < 256 ({be}), got {mean_evals:.1f}"
        ov = _recall_at_k(id_ad, id_fix, 10)
        assert ov >= 0.96, f"Expected >= 96% overlap vs fixed-R=256 ({be}), got {ov:.4f}"
        for row in id_ad.tolist():
            assert len(set(row)) == 10

    # Save & load mmap preserves sigma_u8 and sigmaScale
    out_dir = tmp_path / f"ivf_sigma_{int(residual_mu_c)}_{int(use_custom_ids)}"
    idx.save_mmap(out_dir)
    man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "sigma_u8" in man["sections"] and man["sigmaScale"] > 0.0
    sc_ref, id_ref = idx.search(queries[:8], top_k=10, nprobe="auto", rerank_k=256, rescore_width_z=3.25, max_threads=2)
    with IVFPQ4DIndex.load_mmap(out_dir) as loaded:
        assert loaded.sigma_u8 is not None and loaded.sigma_scale == pytest.approx(idx.sigma_scale)
        sc_ld, id_ld = loaded.search(
            queries[:8], top_k=10, nprobe="auto", rerank_k=256, rescore_width_z=3.25, max_threads=2
        )
        assert np.array_equal(id_ref, id_ld)
        np.testing.assert_allclose(sc_ref, sc_ld, atol=1e-6)


def test_ivf_maxsim_no_duplicate_enable_adaptive_rerank() -> None:
    """P1-1: IVFMaxSimIndex must not inherit/duplicate IVFPQ4DIndex.enable_adaptive_rerank."""
    from fast_search.ivf import IVFMaxSimIndex

    assert not hasattr(IVFMaxSimIndex, "enable_adaptive_rerank")


def test_multithread_q16_adaptive_stats_shape_and_lazy_init() -> None:
    """P1-2: Multi-threaded Q=16 search lazily initializes sigma_u8 once on caller thread & aggregates [Q] stats."""
    docs, queries = _make_clustered(n_docs=2048, dim=128, n_queries=16, n_topics=16, seed=707)
    idx = IVFPQ4DIndex.build(
        docs,
        nlist=16,
        residual_mu_c=False,
        include_rerank_fp16=True,
        include_sigma_u8=False,
        kmeans_iters=6,
        pq_iters=6,
        max_threads=4,
    )
    assert idx.sigma_u8 is None and idx.sigma_scale == 0.0

    # Multi-thread Q=16 search on residual_mu_c=False triggers ThreadPoolExecutor _run_one_query path
    sc_mt, id_mt = idx.search(
        queries,
        top_k=10,
        nprobe="auto",
        rerank_k=128,
        rescore_width_z=3.25,
        max_threads=4,
    )
    assert idx.sigma_u8 is not None and idx.sigma_scale > 0.0
    assert idx._last_adaptive_stats is not None
    assert idx._last_adaptive_stats.get("used_adaptive") is True
    assert idx._last_adaptive_stats.get("pooled_across_clusters") is True
    assert np.asarray(idx._last_adaptive_stats["evals"]).shape == (16,)
    assert np.asarray(idx._last_adaptive_stats["r_stop"]).shape == (16,)
    assert np.all(np.asarray(idx._last_adaptive_stats["evals"]) > 0)

    sc_st, id_st = idx.search(
        queries,
        top_k=10,
        nprobe="auto",
        rerank_k=128,
        rescore_width_z=3.25,
        max_threads=1,
    )
    assert np.array_equal(id_mt, id_st)
    np.testing.assert_allclose(sc_mt, sc_st, atol=1e-6)


def test_adaptive_rerank_bypasses_metal_when_rescore_width_z_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-5(a): search() must bypass search_ivfpq4d_metal whenever rescore_width_z is set."""
    import fast_search.backends.ivf_metal as ivf_metal

    def _boom(*_a: object, **_kw: object) -> object:
        raise AssertionError("search_ivfpq4d_metal must be bypassed when rescore_width_z is not None")

    monkeypatch.setattr(ivf_metal, "search_ivfpq4d_metal", _boom)
    docs, queries = _make_clustered(n_docs=512, dim=128, n_queries=4, n_topics=8, seed=708)
    idx = IVFPQ4DIndex.build(
        docs,
        nlist=8,
        residual_mu_c=True,
        radial_comp=True,
        include_rerank_fp16=True,
        include_sigma_u8=True,
        kmeans_iters=6,
        pq_iters=6,
    )
    sc, ids = idx.search(queries, top_k=10, nprobe="auto", rerank_k=64, use_metal="auto", rescore_width_z=3.0)
    assert ids.shape == (4, 10) and sc.shape == (4, 10)
    assert idx._last_adaptive_stats is not None and idx._last_adaptive_stats.get("used_adaptive") is True


@pytest.mark.parametrize("residual_mu_c", [True, False])
def test_adaptive_rerank_reversed_custom_doc_ids_30_tie_exact(residual_mu_c: bool) -> None:
    """P1-5(b): Reversed custom doc_ids with 30 identical tied vectors match fixed-R top-K 100% under rescore_width_z."""
    rng = np.random.default_rng(709)
    n_docs, dim = 320, 128
    docs = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32))
    # First 30 docs are exact duplicates of a shared target vector so all 30 tie with identical FP16 cosine!
    target_vec = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    docs[:30] = target_vec
    # Reversed custom doc_ids: internal vec_idx 0..29 map to custom doc_ids 319..290!
    custom_ids = np.arange(n_docs - 1, -1, -1, dtype=np.int64)
    idx = IVFPQ4DIndex.build(
        docs,
        doc_ids=custom_ids,
        nlist=8,
        residual_mu_c=residual_mu_c,
        radial_comp=residual_mu_c,
        include_rerank_fp16=True,
        include_sigma_u8=True,
        kmeans_iters=6,
        pq_iters=6,
        max_threads=2,
    )
    q = target_vec[None, :]
    sc_fix, id_fix = idx.search(q, top_k=10, nprobe=8, rerank_k=64, rescore_width_z=None, max_threads=2)
    # Expected top-10 among 30 tied docs with custom_ids 319..290 MUST be the 10 smallest custom doc_ids: 290..299!
    assert id_fix[0].tolist() == list(range(290, 300))

    for z_val in (3.0, 0.0):
        sc_ad, id_ad = idx.search(q, top_k=10, nprobe=8, rerank_k=64, rescore_width_z=z_val, max_threads=2)
        assert np.array_equal(id_ad, id_fix), (
            f"Custom reversed-ID 30-tie mismatch (residual_mu_c={residual_mu_c}, z={z_val}): "
            f"got {id_ad[0].tolist()} vs expected {id_fix[0].tolist()}"
        )
        np.testing.assert_allclose(sc_ad, sc_fix, atol=1e-6)
