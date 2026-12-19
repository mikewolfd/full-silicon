"""fs-c31k: BGE-small index builds and multi-subquery search follow the shared engine contract.

Pure CPU with a deterministic stub encoder (no weights, no MLX). Cross-engine parity lives in
packages/fast-pplx/tests/test_cluster_engines.py.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from fast_bge_small.engine import FastBgeSmall, _search_compressed_queries
from fast_search.hybrid import split_subchunk_spans
from fast_search.index import build_compressed_index, build_ivf_index, search_engine_compressed_vectors

DIM = 128
SUBS = [f"doc{d}/{s}" for d in range(8) for s in "ab"]
OFFS = np.arange(0, len(SUBS) + 1, 2, dtype=np.int32)
RAGGED = [["doc1/a", "doc1/b", "doc6/a"], ["doc4/b"], ["doc2/a", "doc7/b"]]
UNIFORM = [["doc1/a", "doc1/b"], ["doc4/b", "doc3/a"]]


def _vec(text: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _mat(texts: list[str]) -> np.ndarray:
    return np.stack([_vec(t) for t in texts]) if texts else np.empty((0, DIM), dtype=np.float32)


def _engine(calls: list[dict[str, Any]] | None = None) -> FastBgeSmall:
    eng = FastBgeSmall.__new__(FastBgeSmall)

    def encode_texts(texts: Any, **kw: Any) -> np.ndarray:
        if calls is not None:
            calls.append({"texts": texts, **kw})
        return _vec(texts) if isinstance(texts, str) else _mat(list(texts))

    eng.encode_texts = encode_texts  # type: ignore[method-assign]
    eng.encode_documents = lambda texts, **kw: _mat(list(texts))  # type: ignore[method-assign]
    eng.dim = DIM
    return eng


@pytest.fixture(scope="module")
def cidx() -> Any:
    return build_compressed_index(_mat(SUBS), codec="e8_2b", doc_offsets=OFFS, use_metal=False)


@pytest.mark.parametrize("bypass", [True, False])
@pytest.mark.parametrize("groups", [RAGGED, UNIFORM], ids=["ragged", "uniform"])
def test_nested_compressed_queries_match_per_group_search(cidx: Any, groups: list[list[str]], bypass: bool) -> None:
    calls: list[dict[str, Any]] = []
    kw = {"k": 3, "use_metal": False, "small_corpus_bypass": bypass}
    ids, scores = _engine(calls).search_compressed(cidx, groups, add_query_prefix=False, encode_mode="cpu", **kw)
    # One encode call carries every subquery with BGE query preprocessing intact.
    assert [c["texts"] for c in calls] == [[t for g in groups for t in g]]
    assert (calls[0]["is_query"], calls[0]["add_query_prefix"], calls[0]["mode"]) == (True, False, "cpu")
    assert ids.shape == scores.shape == (len(groups), 3)
    for row, group in enumerate(groups):
        ref_i, ref_s = search_engine_compressed_vectors(cidx, _mat(group), multivector_query=True, **kw)
        np.testing.assert_array_equal(ids[row], ref_i)
        np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)


def test_nested_negatives_pair_with_each_group(cidx: Any) -> None:
    eng = _engine()
    kw = {"k": 3, "use_metal": False}
    q_neg = [["doc1/b"], [], ["doc2/a", "doc0/a"]]
    ids, scores = eng.search_compressed(cidx, RAGGED, q_neg=q_neg, neg_weight=0.5, **kw)
    for row, (group, negs) in enumerate(zip(RAGGED, q_neg)):
        ref_i, ref_s = search_engine_compressed_vectors(
            cidx, _mat(group), multivector_query=True, q_neg=_mat(negs), neg_weight=0.5, **kw
        )
        np.testing.assert_array_equal(ids[row], ref_i)
        np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)
    # A single string negative is shared by every group.
    ids_shared, _ = eng.search_compressed(cidx, RAGGED, q_neg="doc1/b", **kw)
    ref_i, _ = search_engine_compressed_vectors(cidx, _mat(RAGGED[0]), multivector_query=True, q_neg=_vec("doc1/b"), **kw)
    np.testing.assert_array_equal(ids_shared[0], ref_i)


@pytest.mark.parametrize("groups", [RAGGED, UNIFORM], ids=["ragged", "uniform"])
def test_nested_ivf_queries_match_per_group_search(groups: list[list[str]]) -> None:
    eng = _engine()
    with build_ivf_index(_mat(SUBS), doc_offsets=OFFS, nlist=2, max_threads=1) as ivf:
        ids, scores = eng.search_ivf(ivf, groups, k=3, nprobe=2)
        assert ids.shape == scores.shape == (len(groups), 3)
        for row, group in enumerate(groups):
            ref_s, ref_i = ivf.search(_mat(group), top_k=3, nprobe=2)
            np.testing.assert_array_equal(ids[row], ref_i)
            np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)


def test_flat_queries_keep_existing_shapes(cidx: Any) -> None:
    eng = _engine()
    single_i, _ = eng.search_compressed(cidx, "doc3/a", k=2, use_metal=False)
    assert single_i.shape == (2,) and single_i[0] == 3
    empty_i, empty_s = eng.search_compressed(cidx, [], k=2, use_metal=False)
    assert empty_i.shape == empty_s.shape == (0, 2)
    with build_ivf_index(_mat(SUBS), doc_offsets=OFFS, nlist=2, max_threads=1) as ivf:
        assert eng.search_ivf(ivf, "doc3/a", k=2, nprobe=2)[0].shape == (2,)
        assert eng.search_ivf(ivf, [], k=2, nprobe=2)[0].shape == (0, 2)
        assert eng.search_ivf(ivf, _mat(RAGGED[0]), k=2, nprobe=2)[0].shape == (2,)  # 2D ndarray = one phrase query


def test_nested_queries_fail_closed(cidx: Any) -> None:
    eng = _engine()
    dense = build_compressed_index(_mat(SUBS), codec="e8_2b", use_metal=False)
    for groups in (RAGGED, UNIFORM):
        with pytest.raises(ValueError, match="multi-vector index"):
            eng.search_compressed(dense, groups, k=2, use_metal=False)
    with pytest.raises(ValueError, match="at least one query string"):
        eng.search_compressed(cidx, [["doc1/a"], []], k=2, use_metal=False)
    with pytest.raises(TypeError, match="not a mix"):
        eng.search_compressed(cidx, [["doc1/a"], "doc2/a"], k=2, use_metal=False)
    # P1 #1: str-first mixed queries (including 2-string nested group that HF tokenizers would treat as a pair)
    # and deeply nested non-strings must fail closed before calling encode_texts.
    calls: list[dict[str, Any]] = []
    guarded = _engine(calls)
    q_arr = _mat(["doc1/a", "doc2/a"])
    for bad in (["doc1/a", ["doc2/a", "doc2/b"]], ["doc1/a", ("doc2/a", "doc2/b")], [["doc1/a"], "doc2/a"]):
        with pytest.raises(TypeError, match="not a mix"):
            guarded.search_compressed(cidx, bad, k=2, use_metal=False)
        with pytest.raises(TypeError, match="not a mix"):
            guarded.search_compressed(cidx, q_arr, q_neg=bad, k=2, use_metal=False)
    with pytest.raises(TypeError, match="only query strings"):
        guarded.search_compressed(cidx, [["doc1/a", ["doc2/a", "doc2/b"]]], k=2, use_metal=False)
    with build_ivf_index(_mat(SUBS), doc_offsets=OFFS, nlist=2, max_threads=1) as mv_ivf:
        with pytest.raises(TypeError, match="not a mix"):
            guarded.search_ivf(mv_ivf, ["doc1/a", ["doc2/a", "doc2/b"]], k=2, nprobe=2)
    assert calls == []
    with pytest.raises(ValueError, match="q_neg batch size"):
        eng.search_compressed(cidx, RAGGED, q_neg=[["doc1/a"], ["doc2/a"]], k=2, use_metal=False)
    with build_ivf_index(_mat(SUBS), nlist=2, max_threads=1) as dense_ivf:
        for groups in (RAGGED, UNIFORM):
            with pytest.raises(ValueError, match="not supported on this IVF search path"):
                eng.search_ivf(dense_ivf, groups, k=2)


def test_multivector_2d_query_with_ragged_negatives_and_ivf_generator_allow_ids(cidx: Any) -> None:
    eng = _engine()
    kw = {"k": 3, "use_metal": False}
    q2d = _mat(["doc1/a", "doc1/b"])
    ragged_neg = [["doc3/a"], ["doc4/a", "doc5/a"]]
    # P1 #2: 2D ndarray or flat 2-string query with multivector_query=True is 1 query, not 2 dense queries.
    with pytest.raises(ValueError, match=r"q_neg batch size \(2\) != queries len \(1\)"):
        eng.search_compressed(cidx, q2d, multivector_query=True, q_neg=ragged_neg, **kw)
    with pytest.raises(ValueError, match=r"q_neg batch size \(2\) != queries len \(1\)"):
        eng.search_compressed(cidx, ["doc1/a", "doc1/b"], multivector_query=True, q_neg=ragged_neg, **kw)
    # Single-element ragged negative list with 2D multivector_query=True returns 1D (k,) matching direct search.
    one_i, one_s = _search_compressed_queries(
        cidx, q2d, nested=False, q_neg=[_mat(["doc3/a", "doc4/a"])], multivector_query=True, return_doc_ids=False, **kw
    )
    ref_i, ref_s = search_engine_compressed_vectors(
        cidx, q2d, multivector_query=True, q_neg=_mat(["doc3/a", "doc4/a"]), **kw
    )
    assert one_i.shape == (3,)
    np.testing.assert_array_equal(one_i, ref_i)
    np.testing.assert_allclose(one_s, ref_s, rtol=0, atol=1e-6)
    # multivector_query=False on 2D ndarray treats rows as 2 independent queries matching ragged_neg len 2.
    dense_i, dense_s = eng.search_compressed(cidx, q2d, multivector_query=False, q_neg=ragged_neg, **kw)
    assert dense_i.shape == dense_s.shape == (2, 3)
    for row, negs in enumerate(ragged_neg):
        ri, rs = search_engine_compressed_vectors(cidx, q2d[row], q_neg=_mat(negs), **kw)
        np.testing.assert_array_equal(dense_i[row], ri)
        np.testing.assert_allclose(dense_s[row], rs, rtol=0, atol=1e-6)
    # MINOR #2: one-shot generator allow_ids must not be exhausted after group 0 in ragged IVF search.
    with build_ivf_index(_mat(SUBS), doc_offsets=OFFS, nlist=2, max_threads=1) as ivf:
        ref_ivf_i, ref_ivf_s = eng.search_ivf(ivf, RAGGED, k=3, nprobe=2, allow_ids=list(range(8)))
        gen_ivf_i, gen_ivf_s = eng.search_ivf(ivf, RAGGED, k=3, nprobe=2, allow_ids=(x for x in range(8)))
        np.testing.assert_array_equal(gen_ivf_i, ref_ivf_i)
        np.testing.assert_allclose(gen_ivf_s, ref_ivf_s, rtol=0, atol=1e-6)
        assert bool(np.all(gen_ivf_i >= 0))
        with pytest.raises(TypeError, match="allow_ids"):
            eng.search_ivf(ivf, RAGGED, k=3, nprobe=2, allow_ids="012")


def test_build_ivf_subchunks_handle_empty_and_token_corpora() -> None:
    eng = _engine()
    with eng.build_ivf_index([], sub_chunk_chars=32, nlist=1, max_threads=1) as empty_mv:
        assert type(empty_mv).__name__ == "IVFMaxSimIndex"
        np.testing.assert_array_equal(empty_mv.doc_offsets_i32, [0])
    with eng.build_ivf_index([], nlist=1, max_threads=1) as empty_dense:
        assert type(empty_dense).__name__ == "IVFPQ4DIndex"
    with pytest.raises(TypeError, match="raw document strings"):
        eng.build_ivf_index([[101, 2054, 102]], sub_chunk_chars=32)
    docs = ["alpha beta gamma delta " * 4, "epsilon zeta " * 3]
    with eng.build_ivf_index(docs, sub_chunk_chars=32, nlist=1, max_threads=1) as index:
        np.testing.assert_array_equal(index.doc_offsets_i32, split_subchunk_spans(docs, sub_chunk_chars=32)[1])
