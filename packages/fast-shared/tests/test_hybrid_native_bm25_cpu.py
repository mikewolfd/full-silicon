"""Filtered native BM25 (MaxScore and legacy fallback) must agree exactly with exhaustive eligible scoring."""

from unittest.mock import patch

import numpy as np
import pytest

from fast_shared import BM25Index, CompactRetrievalIndex, HybridRetrievalPipeline
from fast_shared import hybrid_retrieval as hr


def _pipeline(index):
    vectors = np.eye(index.num_docs, 16, dtype=np.float32)
    return HybridRetrievalPipeline(
        dense_index=CompactRetrievalIndex(vectors, mode="fp32", cpu_backend="numpy"),
        bm25_index=index,
        fusion_mode="tmm_cc",
    )


@pytest.fixture
def native_libs():
    _, ms_lib = hr.get_bm25_maxscore_lib()
    _, legacy_lib = hr.get_cpu_bm25_lib()
    if ms_lib is None and legacy_lib is None:
        pytest.skip("Native BM25 libraries unavailable")
    return ms_lib, legacy_lib


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("use_ids", [False, True])
def test_filtered_hybrid_native_calls_and_score_parity(width, use_ids, native_libs):
    ms_lib, legacy_lib = native_libs
    docs = ["alpha beta", "alpha", "beta", "gamma", "alpha beta"] * 417
    allowed = [0, 1, 3, 63, 64, 128, 129, 201, 2064, len(docs) - 1]
    mask = np.zeros(len(docs), dtype=bool)
    mask[allowed] = True
    scope = dict(allow_ids=[-1, *allowed[::-1], 63, len(docs)]) if use_ids else dict(allow_mask=mask)
    queries = (["alpha beta beta beta", "missing", "gamma", "alpha"] * 4)[:width]
    vec = np.eye(width, 16, dtype=np.float32)
    index = BM25Index(docs, max_threads=4)
    pipeline = _pipeline(index)
    oracle = _pipeline(BM25Index(docs, cpu_backend="numpy"))
    kwargs = dict(mode="hybrid", k=12, bm25_top_k=3, dense_top_k=12, **scope)
    expected = oracle.search_detailed(queries, vec, **kwargs)
    packed = []
    resolve = hr._resolve_allow_filter

    def capture(*args):
        words, ids = resolve(*args)
        packed.append(words)
        return words, ids

    target_lib, fn_name = (
        (ms_lib, "fast_cpu_bm25_maxscore_topk_filtered")
        if ms_lib is not None
        else (legacy_lib, "fast_cpu_bm25_topk_filtered")
    )
    with (
        patch.object(hr, "_resolve_allow_filter", capture),
        patch.object(target_lib, fn_name, wraps=getattr(target_lib, fn_name)) as kernel,
        patch.object(index, "score_all", wraps=index.score_all) as exhaustive,
    ):
        actual = pipeline.search_detailed(queries, vec, **kwargs)
    assert actual == expected
    assert all(mask[hit.doc_idx] for row in actual for hit in row)
    assert len(packed) == 1
    kernel.assert_called_once()
    exhaustive.assert_not_called()
    args = kernel.call_args.args
    assert args[15] == width
    assert args[20:23] == (4, packed[0].ctypes.data, packed[0].size)


@pytest.mark.parametrize("use_maxscore", [True, False])
def test_masked_repeated_terms_round_before_accumulating(use_maxscore, native_libs):
    # In float32, fusing 0.1 + 3 * 0.2 changes the last bit and the tie order.
    ms_lib, legacy_lib = native_libs
    if use_maxscore and ms_lib is None:
        pytest.skip("MaxScore BM25 library unavailable")
    if not use_maxscore and legacy_lib is None:
        pytest.skip("Legacy BM25 library unavailable")

    index = BM25Index(["alpha", "alpha beta", "beta"])
    index._posting_scores[:] = [0.7, 0.1, 0.2, 0.2]
    oracle_index = BM25Index(["alpha", "alpha beta", "beta"], cpu_backend="numpy")
    oracle_index._posting_scores[:] = [0.7, 0.1, 0.2, 0.2]

    words, ids = hr._resolve_allow_filter([0, 1], None, 3)
    queries = ["alpha beta beta beta", "absent"]
    kwargs = dict(k=4, positive_only=True, agg=None, hybrid_alpha=None, allowed_docs=ids, allow_bitset=words)
    expected = _pipeline(oracle_index)._search_bm25_stage(queries, **kwargs)
    if use_maxscore:
        actual = _pipeline(index)._search_bm25_stage(queries, **kwargs)
    else:
        with patch.object(hr, "get_bm25_maxscore_lib", return_value=("numpy", None)):
            actual = _pipeline(index)._search_bm25_stage(queries, **kwargs)
    assert expected[0].tolist() == [[1, 0, -1, -1], [-1] * 4]
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("scope", [None, [], [0, 1, 2]])
def test_full_or_empty_scope_handles_boundaries_cleanly(scope, native_libs):
    ms_lib, legacy_lib = native_libs
    pipeline = _pipeline(BM25Index(["a", "b", "c"]))
    result = pipeline.search_detailed(["a", "c"], np.eye(2, 16, dtype=np.float32), mode="hybrid", allow_ids=scope)
    assert [len(row) for row in result] == ([0, 0] if scope == [] else [3, 3])


def test_windowed_and_zero_filling_match_numpy_oracle(native_libs):
    queries = ["alpha alpha", "absent"]
    index = BM25Index(["alpha", "alpha", "beta"], doc_offsets=[0, 2, 2, 3], agg="hybrid")
    oracle = BM25Index(["alpha", "alpha", "beta"], doc_offsets=[0, 2, 2, 3], agg="hybrid", cpu_backend="numpy")
    got = _pipeline(index).search(queries, np.eye(2, 16, dtype=np.float32), mode="hybrid", allow_ids=[0, 2])
    ref = _pipeline(oracle).search(queries, np.eye(2, 16, dtype=np.float32), mode="hybrid", allow_ids=[0, 2])
    for left, right in zip(got, ref, strict=True):
        np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-6)

    flat = _pipeline(BM25Index(["alpha", "beta", "gamma"]))
    ids, _ = flat.search(queries, k=2, mode="bm25", allow_ids=[1, 2])
    assert ids.tolist() == [[1, 2], [1, 2]]


@pytest.mark.parametrize("unavailable", [None, object()])
def test_filtered_no_kernel_keeps_scope(unavailable):
    index = BM25Index(["match", "match", "miss"])
    pipeline = _pipeline(index)
    vector = np.eye(2, 16, dtype=np.float32)
    with (
        patch.object(hr, "get_bm25_maxscore_lib", return_value=("numpy", unavailable)),
        patch.object(hr, "get_cpu_bm25_lib", return_value=("numpy", unavailable)),
    ):
        rows = pipeline.search_detailed(["match", "match"], vector, k=2, mode="hybrid", allow_ids=[1, 2])
    assert all([h.doc_idx for h in row if h.bm25_rank is not None] == [1] for row in rows)


def test_custom_bm25_scoring_is_not_bypassed():
    class CustomBM25(BM25Index):
        def score_all(self, queries, **options):
            return np.array([[1, 7, 99], [1, 7, 99]], dtype=np.float32)

    pipeline = _pipeline(CustomBM25(["alpha", "beta", "gamma"]))
    rows = pipeline.search_detailed(
        ["missing", "missing"], np.eye(2, 16, dtype=np.float32), k=2, mode="hybrid", allow_ids=[0, 1]
    )
    assert all({h.doc_idx: h.bm25_score for h in row} == {0: 1.0, 1: 7.0} for row in rows)


def test_malformed_packed_words_fail_before_native_dispatch():
    index = BM25Index(["alpha", "beta", "gamma"])
    with pytest.raises(ValueError, match="1D uint64"):
        index.search(["alpha", "beta"], k=1, positive_only=True, allow_bitset=np.ones(3, dtype=bool))
