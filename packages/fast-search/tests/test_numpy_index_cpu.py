"""Check the standalone dense index and text command paths with no model or network."""

import argparse
import json

import numpy as np
import pytest

from fast_search import BM25Index, CompactRetrievalIndex
from fast_search.commands import run_index_command, run_search_command


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
def test_order_and_append(tmp_path, width):
    rng = np.random.default_rng(19)
    docs = rng.normal(size=(51, 13)).astype(np.float32)
    queries = rng.normal(size=(width, 13)).astype(np.float32)
    idx = CompactRetrievalIndex(docs[:37])
    idx.append(docs[37:])
    loaded = CompactRetrievalIndex.load_mmap(idx.save_mmap(tmp_path / "index"))
    try:
        got, scores = loaded.search(queries, k=10)
        oracle = (queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ (
            docs / np.linalg.norm(docs, axis=1, keepdims=True)
        ).T
        expected = np.argsort(-oracle, axis=1)[:, :10]
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_allclose(
            scores, np.take_along_axis(oracle, expected, axis=1), atol=1e-6
        )
    finally:
        loaded.close()


def test_wrong_format_does_not_load_vectors(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text('{"format": "unknown"}')
    monkeypatch.setattr(
        np, "load", lambda *a, **kw: pytest.fail("No arrays should load")
    )
    for bad in (tmp_path, tmp_path / "manifest.json"):
        with pytest.raises(ValueError, match="Rebuild"):
            CompactRetrievalIndex.load_mmap(bad)


def test_windows_filter_and_ties(tmp_path):
    idx = CompactRetrievalIndex([[0, 1], [1, 0], [1, 0]], doc_offsets=[0, 2, 3])
    idx.append([[0, 1]], doc_offsets=[0, 1])
    opened = CompactRetrievalIndex.load_mmap(idx.save_mmap(tmp_path / "a"))
    assert opened.search([1, 0], k=3)[0].tolist() == [0, 1, 2]
    assert opened.search([1, 0], k=2, allow_ids=[1])[0].tolist() == [1, -1]
    opened.close()


def test_embedding_commands(tmp_path, capsys, monkeypatch):
    corpus = tmp_path / "input.jsonl"
    corpus.write_text('{"id":"west","text":"sun"}\n{"id":"east","text":"moon"}\n')
    out = tmp_path / "index"
    args = argparse.Namespace(
        input=corpus,
        format="numpy",
        output=out,
        mode="cpu",
        json=True,
        text_col=None,
        title_col=None,
        id_col=None,
        save_docs_sidecar=True,
        index=out,
        queries=["moon"],
        stdin=False,
        top_k=1,
        reranker="none",
        docs_sidecar=None,
        fusion_mode="rrf",
        rerank_margin_threshold=None,
    )

    class Engine:
        def build_index(self, texts, *, doc_ids, encode_mode):
            return CompactRetrievalIndex(np.eye(2))

        def encode_texts(self, texts, *, is_query, add_query_prefix, mode):
            assert is_query and add_query_prefix
            return [[0, 1]]

    def build(args):
        return Engine()

    run_index_command(args, build)
    assert json.loads(capsys.readouterr().out)["num_docs"] == 2
    monkeypatch.setattr(BM25Index, "__init__", _numpy_only(BM25Index.__init__))
    for mode in ("dense", "bm25", "hybrid"):
        args.retrieval_mode = mode
        run_search_command(
            args,
            build if mode != "bm25" else lambda *_: pytest.fail("No encoder needed"),
        )
        result = json.loads(capsys.readouterr().out)
        assert result["results"][0]["hits"][0]["doc_id"] == "east"


def _numpy_only(init):
    return lambda self, texts: init(self, texts, cpu_backend="numpy")


@pytest.mark.parametrize("mode", ["auto", "float32", "fp16", "int8", "mrl_int8"])
def test_public_numpy_round_trip_and_query_precision(tmp_path, mode):
    docs = [[1, -0.01], [1, 0.01]]
    idx = CompactRetrievalIndex(docs, mode=mode)
    root = idx.save_mmap(tmp_path / "docs")
    assert json.loads((root / "manifest.json").read_text())["format"] == "numpy-cosine-v1"
    with pytest.raises(FileExistsError):
        idx.save_mmap(root)
    loaded = CompactRetrievalIndex.load_mmap(root)
    try:
        query = [1, 0.001]
        for index in (idx, loaded):
            assert index.score_all(query)[1] > index.score_all(query)[0]
            assert index.search(query, k=1)[0].tolist() == [1]
            with pytest.raises(ValueError):
                index.search(query, k=True)
            with pytest.raises(ValueError):
                index.search([np.nan, 0])
        loaded.append([[0, 1]])
        assert loaded.search([0, 1], k=1)[0].tolist() == [2]
    finally:
        loaded.close()


def test_public_mrl_keeps_width_and_format(tmp_path):
    docs = np.eye(2, 768, dtype=np.float32)
    assert CompactRetrievalIndex(docs, is_mrl_trained=True).dim == 768
    with pytest.raises(ValueError):
        CompactRetrievalIndex(docs, mode="mrl_int8", mrl_dim=2)
    idx = CompactRetrievalIndex(docs, is_mrl_trained=True, mrl_dim=2)
    root = idx.save_mmap(tmp_path / "docs")
    assert np.load(root / "vectors.npy").shape == (2, 2)
    with pytest.raises(FileExistsError):
        idx.save_mmap(root)


def test_hybrid_auto_respects_available_input():
    from fast_search import HybridRetrievalPipeline

    texts = ["East", "West"]
    dense = CompactRetrievalIndex(np.eye(2))
    lexical = BM25Index(texts, cpu_backend="numpy")

    def unexpected(*args, **kwargs):
        pytest.fail("auto should not invoke a reranker")

    pipe = HybridRetrievalPipeline.from_corpus(
        texts, dense_index=dense, bm25_index=lexical, reranker=unexpected
    )
    assert pipe.dense_index is dense and pipe.bm25_index is lexical
    for q in (None, np.array([0, 1], dtype=np.float32)):
        assert pipe.search("West", q, k=1)[0].tolist() == [1]
        assert pipe.search_detailed("West", q, k=1)[0].doc_idx == 1


def test_numpy_cli_remains_compatible(tmp_path, capsys):
    from fast_search import cli

    vectors = tmp_path / "vectors.npy"
    queries = tmp_path / "queries.npy"
    output = tmp_path / "index"
    np.save(vectors, np.eye(2))
    np.save(queries, [0, 1])
    assert cli.main(["index", str(vectors), str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "fp32"
    assert cli.main(["inspect", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["num_docs"] == 2
    assert cli.main(["search", str(output), str(queries), "-k", "1"]) == 0
    assert json.loads(capsys.readouterr().out)[0][0]["index"] == 1
