"""Public scenario routes including real compressed search and resource filters."""

import numpy as np
import pytest

from fast_shared import BM25Index, CompactRetrievalSemanticIndex, vpack_profile, write_vpack


def test_answer_public_search_and_dense_fallback():
    p = vpack_profile("answer")
    d = np.random.default_rng(12).normal(size=(128, 384)).astype("f")
    index = p.build(d)
    lex = BM25Index(["orchid" if j == 4 else "grass" for j in range(len(d))], max_threads=4)
    pipe = p.pipeline(index, lex, max_threads=4)
    assert (pipe.bm25_top_k, pipe.dense_top_k, pipe.dense_rerank_top_r) == (50, 50, 128)
    assert (pipe.dense_max_threads, pipe.fusion_mode, pipe.bm25_weight, pipe.dense_weight) == (
        4,
        "tmm_cc",
        1,
        1,
    )
    texts = ["orchid", "grass"]
    opts = dict(allow_ids=[3, 4, 8, 9])
    hits = p.search(index, d[:2], texts=texts, bm25_index=lex, max_threads=4, k=3, **opts)
    expected = pipe.search(texts, d[:2], mode="hybrid", k=3, **opts)
    for actual, target in zip(hits, expected):
        np.testing.assert_array_equal(actual, target)
    assert set(hits[0].flat) <= {3, 4, 8, 9}
    ids, _ = p.search(index, d[0], k=3, texts="orchid", **opts)
    assert ids.tolist() == vpack_profile("local_rag").search(index, d[0], k=3, **opts)[0].tolist()
    with pytest.raises(ValueError, match="texts"):
        p.search(index, d[:2], bm25_index=lex)
    assert vpack_profile("hybrid").pipeline(index, lex).bm25_weight == 0.25


@pytest.mark.parametrize("chip", ["M4 Pro", "M5"])
def test_match_distinct_ids_and_deferral(tmp_path, chip):
    p = vpack_profile("match", chip=chip)
    assert p.precision == ("fp16" if chip == "M4 Pro" else "grouped9")
    d = np.random.default_rng(15).normal(size=(256, 384)).astype("f")
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[1] = d[0]
    d[3] = d[2]
    path = tmp_path / "terms.vpack"
    pin = write_vpack(path, d, [[i or 1] for i in range(len(d))], **p.write_kwargs)
    with CompactRetrievalSemanticIndex.from_vpack(path, trusted_sidecar_digest=pin, use_metal=False) as idx:
        raw = idx.search_rids_batch(d[[0, 2]], top_k=10, min_cosine=0.645, rerank_top_r=32)
        result = p.match_batch(idx, d[[0, 2]])
        assert result == [raw[0][0], None] and result[0][0] == 1
        assert p.match_batch(idx, d[[2]], allowed_rids=[3])[0][0] == 3
        assert p.match_batch(idx, d[[2]], allowed_rids=[]) == [None]
        assert p.match_batch(idx, np.zeros_like(d[:1])) == [None]


def test_match_close_runner_below_floor():
    class Index:
        def search_rids_batch(self, *args, **kwargs):
            assert kwargs["min_cosine"] == pytest.approx(0.645)
            return [[(1, 0.651), (2, 0.649)], [(1, 0.64)], [(1, 0.9)]]

    p = vpack_profile("match")
    assert p.match_batch(Index(), [1, 2, 3]) == [None, None, (1, 0.9)]
    with pytest.raises(ValueError):
        p.match_batch(Index(), [], min_lead=float("nan"))


def test_workload_routes():
    assert vpack_profile("search", documents=100000) == vpack_profile()
    for chip in ("M4 Pro", "M5"):
        assert vpack_profile("search", documents=1000000, chip=chip) == vpack_profile("large_99")
        assert vpack_profile("batch", chip=chip, batch_size=256) == vpack_profile("bulk", chip=chip)
        metal_batch = vpack_profile("batch", chip=chip, metal=True, batch_size=256)
        assert metal_batch == vpack_profile("bulk", chip=chip, metal=True)
        assert metal_batch.codec == ("pq4d_c16" if chip == "M5" else "e8q_c4")
        assert not vpack_profile("batch", chip=chip, metal=True, batch_size=8).use_metal
    assert vpack_profile("search", documents=1000000, chip="M5", batch_size=4) == vpack_profile()
    assert vpack_profile("search", documents=1000000, chip="M4 Pro", batch_size=4).nprobe == 80
    with pytest.raises(ValueError):
        vpack_profile("search", batch_size=0)


def test_one_answer_preserves_query_vector_shape():
    p = vpack_profile("answer")
    d = np.random.default_rng(12).normal(size=(128, 384)).astype("f")
    index = p.build(d)
    lex = BM25Index(["orchid"] * len(d), max_threads=4)
    one = p.search(index, d[0], texts=["orchid"], bm25_index=lex, k=3)
    batch = p.search(index, d[:1], texts="orchid", bm25_index=lex, k=3)
    assert one[0].shape == (3,) and batch[0].shape == (1, 3)
    np.testing.assert_array_equal(one[0], batch[0][0])
    assert vpack_profile("batch", metal=True).batch == 256
    with pytest.raises(ValueError, match="one query text"):
        p.search(index, d[:2], texts=[], bm25_index=lex)
