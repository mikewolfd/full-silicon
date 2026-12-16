"""Pure-CPU tests for `fast_search.sparse` (`SparseInvertedIndex`, `SparseRerankFusion`)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import fast_search
from fast_search.sparse import (
    SparseInvertedIndex,
    SparseRerankFusion,
    build_sparse_index,
    open_sparse_index,
)


def _make_synthetic_corpus(num_docs: int = 250, vocab_size: int = 512, seed: int = 17):
    rng = np.random.default_rng(seed)
    docs: list[list[tuple[int, float]]] = []
    for _ in range(num_docs):
        n_terms = int(rng.integers(5, 35))
        tids = rng.choice(vocab_size, size=n_terms, replace=False)
        wts = rng.uniform(0.05, 4.5, size=n_terms).astype(np.float32)
        docs.append([(int(t), float(w)) for t, w in zip(tids, wts)])
    return docs


def test_native_vs_numpy_exact_parity_full_and_filtered():
    docs = _make_synthetic_corpus(num_docs=300, vocab_size=600, seed=42)
    idx = build_sparse_index(docs, vocab_size=600, max_terms_per_doc=256)
    assert idx.num_docs == 300
    assert idx.vocab_size == 600
    assert idx.nnz > 0
    assert idx.index_bytes == idx.term_offsets.nbytes + idx.posting_doc_ids.nbytes + idx.posting_weights.nbytes

    rng = np.random.default_rng(99)
    queries = []
    pools = []
    for _ in range(25):
        nt = int(rng.integers(3, 18))
        tids = rng.choice(600, size=nt, replace=False)
        wts = rng.uniform(0.1, 3.5, size=nt).astype(np.float32)
        queries.append([(int(t), float(w)) for t, w in zip(tids, wts)])
        pools.append(rng.choice(300, size=40, replace=False).astype(np.int32))

    # Full-corpus single + batch parity
    batch_native = idx.score_batch(queries, top_k=10, backend="native")
    batch_numpy = idx.score_batch(queries, top_k=10, backend="numpy")
    for qi, ((id_n, sc_n), (id_p, sc_p)) in enumerate(zip(batch_native, batch_numpy, strict=True)):
        np.testing.assert_array_equal(id_n, id_p, err_msg=f"full-corpus mismatch on query {qi}")
        np.testing.assert_allclose(sc_n, sc_p, rtol=1e-5, atol=1e-5)

    # Filtered candidate-pool parity
    filt_native = idx.score_batch(queries, top_k=5, candidate_ids_batch=pools, fallback_ids_batch=pools, backend="native")
    filt_numpy = idx.score_batch(queries, top_k=5, candidate_ids_batch=pools, fallback_ids_batch=pools, backend="numpy")
    for qi, ((id_n, sc_n), (id_p, sc_p)) in enumerate(zip(filt_native, filt_numpy, strict=True)):
        np.testing.assert_array_equal(id_n, id_p, err_msg=f"filtered mismatch on query {qi}")
        np.testing.assert_allclose(sc_n, sc_p, rtol=1e-5, atol=1e-5)
        assert len(id_n) == 5
        assert set(id_n.tolist()).issubset(set(pools[qi].tolist()))


def test_canonicalize_ties_fallback_and_edge_cases():
    # Doc 0 and Doc 2 tie identically; ascending doc_id (0 before 2) must win.
    docs = [
        [(10, 2.0), (10, 1.0), (20, 0.0), (30, -1.0)],  # dedup keeps max (2.0), drops <=0
        [(10, 1.5)],
        {10: 2.0},
        [],
    ]
    idx = SparseInvertedIndex.build(docs, vocab_size=64, max_terms_per_doc=256)
    for backend in ("native", "numpy"):
        ids, scores = idx.score([(10, 1.0), (999, 5.0)], top_k=3, backend=backend)
        np.testing.assert_array_equal(ids, np.array([0, 2, 1], dtype=np.int32))
        np.testing.assert_allclose(scores, np.array([2.0, 2.0, 1.5], dtype=np.float32))

        # Filtered pool with zero positive hits falls back cleanly in fallback order
        ids_fb, sc_fb = idx.score(
            [(50, 3.0)],
            top_k=3,
            candidate_ids=[3, 1, 0],
            fallback_ids=[3, 1, 0],
            backend=backend,
        )
        np.testing.assert_array_equal(ids_fb, np.array([3, 1, 0], dtype=np.int32))
        np.testing.assert_array_equal(sc_fb, np.zeros(3, dtype=np.float32))

    with pytest.raises(ValueError, match="finite"):
        SparseInvertedIndex.build([[(1, float("nan"))]], vocab_size=8)


def test_mmap_save_open_roundtrip(tmp_path):
    docs = _make_synthetic_corpus(num_docs=120, vocab_size=256, seed=7)
    idx = build_sparse_index(docs, vocab_size=256, max_terms_per_doc=64)
    path = idx.save(tmp_path / "sparse_test.fssp")
    assert path.exists()

    for mmap_flag in (True, False):
        reloaded = open_sparse_index(path, mmap=mmap_flag)
        assert reloaded.num_docs == idx.num_docs
        assert reloaded.vocab_size == idx.vocab_size
        assert reloaded.nnz == idx.nnz
        q = [(int(t), 1.25) for t in range(0, 256, 7)]
        id0, sc0 = idx.score(q, top_k=8)
        id1, sc1 = reloaded.score(q, top_k=8)
        np.testing.assert_array_equal(id0, id1)
        np.testing.assert_allclose(sc0, sc1, rtol=0, atol=0)


def test_sparse_rerank_fusion_and_lazy_exports():
    assert fast_search.SparseInvertedIndex is SparseInvertedIndex
    assert fast_search.SparseRerankFusion is SparseRerankFusion

    docs = [[(1, 3.0)], [(2, 4.0)], [(1, 1.0), (2, 1.0)], [(3, 5.0)]]
    idx = build_sparse_index(docs, vocab_size=16)

    def dummy_encoder(texts: list[str]):
        return [[(1, 2.0)] if "alpha" in t else [(2, 2.0)] for t in texts]

    fusion = SparseRerankFusion(idx, dummy_encoder)
    ids, scores = fusion.rerank("alpha query", [1, 2, 0], top_k=2)
    np.testing.assert_array_equal(ids, np.array([0, 2], dtype=np.int32))
    np.testing.assert_allclose(scores, np.array([6.0, 2.0], dtype=np.float32))

    batch_out = fusion.rerank_batch(["alpha", "beta"], [[1, 2, 0], [0, 2, 1]], top_k=2)
    np.testing.assert_array_equal(batch_out[0][0], np.array([0, 2], dtype=np.int32))
    np.testing.assert_array_equal(batch_out[1][0], np.array([1, 2], dtype=np.int32))


def test_sparse_module_zero_mlx_torch_fast_shared_imports():
    code = (
        "import sys; import fast_search; from fast_search import HybridSparsePipeline, SparseInvertedIndex, SparseRerankFusion; "
        "bad = [m for m in ('mlx', 'torch', 'transformers', 'fast_shared') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
