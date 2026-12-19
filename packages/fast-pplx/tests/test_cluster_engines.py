"""fs-c31k: BGE, EmbeddingGemma-2 and PPLX share build and multi-subquery search behavior.

Pure CPU with deterministic stub encoders (no weights, no MLX kernels). The parity matrix feeds the
same vectors through all three engines and checks identical results, plus agreement with a direct
per-group search within 1e-6. The drift guard keeps the copied helper block identical.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_bge_small.engine import FastBgeSmall
from fast_embeddinggemma_2.engine import FastEmbeddingGemma2
from fast_pplx.engine import FastPplx
from fast_search.index import (
    _attach_compressed_metadata,
    build_compressed_index,
    build_ivf_index,
    search_engine_compressed_vectors,
)
from fast_shared.embeddings import truncate_and_normalize

DIM = 128
N_DOCS, PER_DOC = 64, 3
SUBS = [f"doc{d}/{s}" for d in range(N_DOCS) for s in range(PER_DOC)]
OFFS = np.arange(0, len(SUBS) + 1, PER_DOC, dtype=np.int32)
BLOCK_START = "# --- Multi-subquery search helpers (fs-c31k) ---"
BLOCK_END = "# --- End multi-subquery search helpers ---"


def _mat(texts: list[str], dim: int = DIM) -> np.ndarray:
    rows = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
        rows.append(v / np.linalg.norm(v))
    return np.stack(rows) if rows else np.empty((0, dim), dtype=np.float32)


def _stub(texts: Any, dimensions: int | None = None, **_kw: Any) -> np.ndarray:
    out = _mat([texts] if isinstance(texts, str) else list(texts), dimensions or DIM)
    return out[0] if isinstance(texts, str) else out


def _engines() -> dict[str, Any]:
    bge = FastBgeSmall.__new__(FastBgeSmall)
    bge.encode_texts = _stub  # type: ignore[method-assign]
    emb2 = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    emb2.encode_texts = _stub  # type: ignore[method-assign]
    emb2._can_use_q512_qr = lambda: False  # type: ignore[method-assign]
    pplx = FastPplx.__new__(FastPplx)
    pplx.encode_queries = _stub  # type: ignore[method-assign]
    pplx.encode_corpus = _stub  # type: ignore[method-assign]
    pplx.max_dim = DIM
    return {"bge": bge, "emb2": emb2, "pplx": pplx}


def _groups(batch: int, ragged: bool) -> list[list[str]]:
    rng = np.random.default_rng(batch)
    lens = [1 + (i % 3) for i in range(batch)] if ragged else [2] * batch
    return [[f"doc{int(rng.integers(N_DOCS))}/{int(rng.integers(PER_DOC))}" for _ in range(n)] for n in lens]


@pytest.fixture(scope="module")
def cidx() -> Any:
    return build_compressed_index(_mat(SUBS), codec="e8_2b", doc_offsets=OFFS, use_metal=False)


@pytest.fixture(scope="module")
def ivf() -> Any:
    with build_ivf_index(_mat(SUBS), doc_offsets=OFFS, nlist=8, max_threads=1) as index:
        yield index


def _assert_same_everywhere(results: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    ids, scores = results["pplx"]
    for name, (other_i, other_s) in results.items():
        np.testing.assert_array_equal(other_i, ids, err_msg=name)
        np.testing.assert_array_equal(other_s, scores, err_msg=name)
    return ids, scores


@pytest.mark.parametrize("bypass", [True, False])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("ragged", [False, True], ids=["uniform", "ragged"])
def test_compressed_multi_subquery_parity(cidx: Any, batch: int, ragged: bool, bypass: bool) -> None:
    groups = _groups(batch, ragged)
    negatives = [[f"doc{i}/0"] * (i % 2) for i in range(batch)]
    kw = {"k": 5, "use_metal": False, "small_corpus_bypass": bypass}
    for q_neg in (None, negatives):
        results = {name: eng.search_compressed(cidx, groups, q_neg=q_neg, **kw) for name, eng in _engines().items()}
        ids, scores = _assert_same_everywhere(results)
        assert ids.shape == (batch, 5)
        for row, group in enumerate(groups):
            neg = None if q_neg is None else _mat(q_neg[row])
            ref_i, ref_s = search_engine_compressed_vectors(cidx, _mat(group), multivector_query=True, q_neg=neg, **kw)
            np.testing.assert_array_equal(ids[row], ref_i)
            np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)


@pytest.mark.parametrize("nprobe", [1, 8])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("ragged", [False, True], ids=["uniform", "ragged"])
def test_ivf_multi_subquery_parity(ivf: Any, batch: int, ragged: bool, nprobe: int) -> None:
    groups = _groups(batch, ragged)
    results = {name: eng.search_ivf(ivf, groups, k=5, nprobe=nprobe) for name, eng in _engines().items()}
    ids, scores = _assert_same_everywhere(results)
    assert ids.shape == (batch, 5)
    for row, group in enumerate(groups):
        ref_s, ref_i = ivf.search(_mat(group), top_k=5, nprobe=nprobe)
        np.testing.assert_array_equal(ids[row], ref_i)
        np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)


@pytest.mark.parametrize("queries", ["doc3/1", [], ["doc3/1"], [f"doc{i}/0" for i in range(16)]])
def test_flat_queries_match_across_engines(cidx: Any, ivf: Any, queries: Any) -> None:
    _assert_same_everywhere({n: e.search_compressed(cidx, queries, k=4, use_metal=False) for n, e in _engines().items()})
    _assert_same_everywhere({n: e.search_ivf(ivf, queries, k=4, nprobe=2) for n, e in _engines().items()})


def test_pplx_negatives_follow_batch_rules(cidx: Any) -> None:
    pplx = _engines()["pplx"]
    kw = {"k": 4, "use_metal": False}
    flat = ["doc1/0", "doc2/1"]
    ids, _ = pplx.search_compressed(cidx, flat, q_neg=[["doc1/1"], ["doc5/0", "doc6/0"]], **kw)
    for row, (query, negs) in enumerate(zip(flat, [["doc1/1"], ["doc5/0", "doc6/0"]])):
        ref_i, _ = search_engine_compressed_vectors(cidx, _mat([query])[0], q_neg=_mat(negs), **kw)
        np.testing.assert_array_equal(ids[row], ref_i)
    groups = _groups(3, ragged=True)
    row_negs = _mat(["doc9/0", "doc8/0", "doc7/0"])
    ids, _ = pplx.search_compressed(cidx, groups, q_neg=row_negs, **kw)
    ref_i, _ = search_engine_compressed_vectors(cidx, _mat(groups[1]), multivector_query=True, q_neg=row_negs[1], **kw)
    np.testing.assert_array_equal(ids[1], ref_i)
    with pytest.raises(ValueError, match="q_neg batch size"):
        pplx.search_compressed(cidx, groups, q_neg=row_negs[:2], **kw)
    with pytest.raises(ValueError, match="q_neg batch size"):
        pplx.search_compressed(cidx, "doc1/0", q_neg=[["doc2/0"], ["doc3/0", "doc4/0"]], **kw)
    with pytest.raises(ValueError, match="1D, 2D, or 3D"):
        pplx.search_compressed(cidx, groups, q_neg=np.zeros((3, 1, 1, DIM), dtype=np.float32), **kw)
    with pytest.raises(ValueError, match="at least one query string"):
        pplx.search_compressed(cidx, [["doc1/0"], []], **kw)
    with pytest.raises(ValueError, match="multi-vector index"):
        pplx.search_compressed(build_compressed_index(_mat(SUBS), codec="e8_2b", use_metal=False), groups, **kw)


def test_ragged_results_map_doc_ids(cidx: Any) -> None:
    named = _attach_compressed_metadata(
        build_compressed_index(_mat(SUBS), codec="e8_2b", doc_offsets=OFFS, use_metal=False),
        doc_ids=[f"id-{d}" for d in range(N_DOCS)],
    )
    groups = [["doc4/0", "doc4/1"], ["doc9/2"]]
    for eng in _engines().values():
        hits, scores = eng.search_compressed(named, groups, k=2, use_metal=False, return_doc_ids=True)
        assert [row[0] for row in hits] == ["id-4", "id-9"] and scores.shape == (2, 2)


def test_pplx_build_ivf_mrl_dim_applies_to_vectors() -> None:
    pplx = _engines()["pplx"]
    wide = _mat(SUBS[:12], 256)
    with pplx.build_ivf_index(wide, mrl_dim=128, nlist=1, max_threads=1) as narrow:
        assert narrow.dim == 128
        scores, ids = narrow.search(truncate_and_normalize(wide[:4], 128), top_k=1, nprobe=1)
        np.testing.assert_array_equal(scores.ravel() > 0.999, True)
        np.testing.assert_array_equal(ids.ravel(), np.arange(4))
    with pplx.build_ivf_index(wide, nlist=1, max_threads=1) as full:
        assert full.dim == 256
    for bad in (100, 512):
        with pytest.raises(ValueError, match="mrl_dim|divisible by 128"):
            pplx.build_ivf_index(wide, mrl_dim=bad, nlist=1, max_threads=1)
    # MINOR #1: 1D ndarray must raise ValueError (not IndexError) across all three engines.
    vec_1d = _mat(["doc0/0"])[0]
    for name, eng in _engines().items():
        with pytest.raises(ValueError, match="2D"):
            eng.build_ivf_index(vec_1d, nlist=1, max_threads=1)


def test_cross_engine_mixed_queries_multivector_2d_neg_and_generator_allow_ids(cidx: Any, ivf: Any) -> None:
    kw = {"k": 4, "use_metal": False}
    q2d = _mat(["doc1/0", "doc1/1"])
    ragged_neg = [["doc3/0"], ["doc4/0", "doc5/0"]]
    ragged_groups = _groups(3, ragged=True)
    for name, eng in _engines().items():
        # P1 #1: symmetric str-first and list-first mixed validation on search_compressed, q_neg, and search_ivf.
        for bad in (["doc1/0", ["doc2/0", "doc2/1"]], ["doc1/0", ("doc2/0", "doc2/1")], [["doc1/0"], "doc2/0"]):
            with pytest.raises(TypeError, match="not a mix"):
                eng.search_compressed(cidx, bad, **kw)
            with pytest.raises(TypeError, match="not a mix"):
                eng.search_compressed(cidx, ["doc1/0", "doc2/0"], q_neg=bad, **kw)
            with pytest.raises(TypeError, match="not a mix"):
                eng.search_ivf(ivf, bad, k=4, nprobe=2)
        with pytest.raises(TypeError, match="only query strings"):
            eng.search_compressed(cidx, [["doc1/0", ["doc2/0", "doc2/1"]]], **kw)
        # P1 #2: 2D ndarray with multivector_query=True is a single query (n=1), so 2-group ragged q_neg raises.
        with pytest.raises(ValueError, match=r"q_neg batch size \(2\) != queries len \(1\)"):
            eng.search_compressed(cidx, q2d, multivector_query=True, q_neg=ragged_neg, **kw)
        # Invalid 4D ndarray with ragged q_neg raises ValueError instead of slicing into 3D sub-batches.
        with pytest.raises(ValueError, match="1D, 2D, or 3D"):
            eng.search_compressed(cidx, np.zeros((2, 1, 2, DIM), dtype=np.float32), q_neg=ragged_neg, **kw)
        # 2D ndarray with multivector_query=False treats rows as 2 queries matching ragged_neg len 2.
        out_i, out_s = eng.search_compressed(cidx, q2d, multivector_query=False, q_neg=ragged_neg, **kw)
        assert out_i.shape == out_s.shape == (2, 4), name
        for row, negs in enumerate(ragged_neg):
            ref_i, ref_s = search_engine_compressed_vectors(cidx, q2d[row], q_neg=_mat(negs), **kw)
            np.testing.assert_array_equal(out_i[row], ref_i, err_msg=name)
            np.testing.assert_allclose(out_s[row], ref_s, rtol=0, atol=1e-6, err_msg=name)
        # MINOR #2: generator allow_ids must not be exhausted after group 0 in ragged IVF search.
        ref_ivf_i, ref_ivf_s = eng.search_ivf(ivf, ragged_groups, k=4, nprobe=2, allow_ids=list(range(16)))
        gen_ivf_i, gen_ivf_s = eng.search_ivf(ivf, ragged_groups, k=4, nprobe=2, allow_ids=(x for x in range(16)))
        np.testing.assert_array_equal(gen_ivf_i, ref_ivf_i, err_msg=name)
        np.testing.assert_allclose(gen_ivf_s, ref_ivf_s, rtol=0, atol=1e-6, err_msg=name)
        assert bool(np.all(gen_ivf_i >= 0)), name


def test_query_group_helpers_stay_identical_across_engines() -> None:
    blocks = {}
    for module in ("fast_bge_small.engine", "fast_embeddinggemma_2.engine", "fast_pplx.engine"):
        spec = importlib.util.find_spec(module)
        assert spec is not None and spec.origin is not None
        source = Path(spec.origin).read_text(encoding="utf-8")
        start = source.index(BLOCK_START)
        blocks[module] = source[start : source.index(BLOCK_END, start)]
    assert len(set(blocks.values())) == 1, sorted(blocks)
    assert "def _search_compressed_queries(" in blocks["fast_pplx.engine"]
