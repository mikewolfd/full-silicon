"""fs-c31k: EmbeddingGemma-2 multi-subquery search and IVF builds keep prompts and vector spaces.

Pure CPU with a deterministic 768D stub encoder and a real `CanonicalQRSubspace` (no weights, no
MLX). Cross-engine parity lives in packages/fast-pplx/tests/test_cluster_engines.py.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from fast_embeddinggemma_2._qr_subspace import compute_canonical_qr_basis
from fast_embeddinggemma_2.engine import EMBED_DIM, FastEmbeddingGemma2
from fast_search.index import (
    EMB2_Q512_QR_VECTOR_SPACE as Q512,
    build_compressed_index,
    build_ivf_index,
    search_engine_compressed_vectors,
)
from fast_shared.embeddings import truncate_and_normalize

SUBS = [f"doc{d}/{s}" for d in range(8) for s in "ab"]
OFFS = np.arange(0, len(SUBS) + 1, 2, dtype=np.int32)
RAGGED = [["doc1/a", "doc1/b", "doc6/a"], ["doc4/b"], ["doc2/a", "doc7/b"]]
UNIFORM = [["doc1/a", "doc1/b"], ["doc4/b", "doc3/a"]]


def _mat(texts: list[str], dim: int = EMBED_DIM) -> np.ndarray:
    rows = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).standard_normal(EMBED_DIM).astype(np.float32)
        rows.append(v / np.linalg.norm(v))
    base = np.stack(rows) if rows else np.empty((0, EMBED_DIM), dtype=np.float32)
    return base if dim == EMBED_DIM else truncate_and_normalize(base, dim)


@pytest.fixture(scope="module")
def qr() -> Any:
    w = np.random.default_rng(2026).standard_normal((EMBED_DIM, 512)).astype(np.float32) * np.float32(0.45)
    return compute_canonical_qr_basis(w)


def _engine(calls: list[dict[str, Any]], qr: Any = None) -> FastEmbeddingGemma2:
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.max_dim = EMBED_DIM
    eng._qr_subspace = qr
    eng._is_openinfinity_backend = lambda: False  # type: ignore[method-assign]
    eng._can_use_q512_qr = lambda: qr is not None  # type: ignore[method-assign]

    def encode_texts(texts: Any, *, dimensions: int | None = None, vector_space: str = "auto", **kw: Any) -> np.ndarray:
        calls.append({"texts": texts, "dimensions": dimensions, "vector_space": vector_space, **kw})
        out = _mat([texts] if isinstance(texts, str) else list(texts), dimensions or EMBED_DIM)
        return out[0] if isinstance(texts, str) else out

    eng.encode_texts = encode_texts  # type: ignore[method-assign]
    return eng


def test_nested_queries_keep_prompt_and_index_dim() -> None:
    calls: list[dict[str, Any]] = []
    eng = _engine(calls)
    cidx = build_compressed_index(_mat(SUBS, 256), codec="e8_2b", doc_offsets=OFFS, use_metal=False)
    ids, scores = eng.search_compressed(
        cidx, RAGGED, k=3, use_metal=False, prompt_name="query", max_length=64, add_query_prefix=False
    )
    assert len(calls) == 1
    call = calls[0]
    assert call["texts"] == [t for g in RAGGED for t in g]
    assert (call["dimensions"], call["vector_space"], call["is_query"]) == (256, "mrl", True)
    assert (call["prompt_name"], call["max_length"], call["add_query_prefix"]) == ("query", 64, False)
    for row, group in enumerate(RAGGED):
        ref_i, ref_s = search_engine_compressed_vectors(
            cidx, _mat(group, 256), k=3, multivector_query=True, use_metal=False
        )
        np.testing.assert_array_equal(ids[row], ref_i)
        np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)


@pytest.mark.parametrize("groups", [RAGGED, UNIFORM], ids=["ragged", "uniform"])
def test_nested_queries_project_into_q512_indexes(qr: Any, groups: list[list[str]]) -> None:
    calls: list[dict[str, Any]] = []
    eng = _engine(calls, qr)
    docs_q512 = qr.project_768_to_512(_mat(SUBS))
    cidx = build_compressed_index(docs_q512, codec="e8_2b", doc_offsets=OFFS, use_metal=False, vector_space=Q512)
    ids, scores = eng.search_compressed(cidx, groups, k=3, use_metal=False)
    assert calls[0]["dimensions"] == EMBED_DIM and calls[0]["vector_space"] == "mrl"
    for row, group in enumerate(groups):
        ref_i, ref_s = search_engine_compressed_vectors(
            cidx, qr.project_768_to_512(_mat(group)), k=3, multivector_query=True, use_metal=False, query_vector_space=Q512
        )
        np.testing.assert_array_equal(ids[row], ref_i)
        np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)

    with build_ivf_index(docs_q512, doc_offsets=OFFS, nlist=2, max_threads=1, vector_space=Q512) as ivf:
        ivf_i, ivf_s = eng.search_ivf(ivf, groups, k=3, nprobe=2)
        for row, group in enumerate(groups):
            ref_s, ref_i = ivf.search(qr.project_768_to_512(_mat(group)), top_k=3, nprobe=2, query_vector_space=Q512)
            np.testing.assert_array_equal(ivf_i[row], ref_i)
            np.testing.assert_allclose(ivf_s[row], ref_s, rtol=0, atol=1e-6)


def test_nested_queries_fail_closed_on_vector_space_mismatch(qr: Any) -> None:
    eng = _engine([], qr)
    mrl_512 = _mat(SUBS, 512)
    cidx = build_compressed_index(mrl_512, codec="e8_2b", doc_offsets=OFFS, use_metal=False)
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(cidx, RAGGED, k=2, use_metal=False, query_vector_space=Q512)
    with build_ivf_index(mrl_512, doc_offsets=OFFS, nlist=2, max_threads=1) as ivf:
        with pytest.raises(ValueError, match="Vector space mismatch"):
            eng.search_ivf(ivf, RAGGED, k=2, nprobe=2, query_vector_space=Q512)
    tagged = build_compressed_index(
        qr.project_768_to_512(_mat(SUBS)), codec="e8_2b", doc_offsets=OFFS, use_metal=False, vector_space=Q512
    )
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(tagged, mrl_512[:3], k=2, use_metal=False)


def test_q512_gate_fails_before_encoding_nested_queries(qr: Any) -> None:
    calls: list[dict[str, Any]] = []
    eng = _engine(calls, qr)
    eng._is_openinfinity_backend = lambda: True  # type: ignore[method-assign]
    docs_q512 = qr.project_768_to_512(_mat(SUBS))
    cidx = build_compressed_index(docs_q512, codec="e8_2b", doc_offsets=OFFS, use_metal=False, vector_space=Q512)
    with pytest.raises(ValueError, match="OpenInfinity"):
        eng.search_compressed(cidx, RAGGED, k=2, use_metal=False)
    with build_ivf_index(docs_q512, doc_offsets=OFFS, nlist=2, max_threads=1, vector_space=Q512) as ivf:
        with pytest.raises(ValueError, match="OpenInfinity"):
            eng.search_ivf(ivf, RAGGED, k=2, nprobe=2)
    assert calls == []


def test_build_ivf_empty_subchunks_keep_vector_space(qr: Any) -> None:
    eng = _engine([], qr)
    with eng.build_ivf_index([], sub_chunk_chars=32, vector_space="q512_qr", nlist=1, max_threads=1) as q512:
        assert type(q512).__name__ == "IVFMaxSimIndex"
        assert (q512.dim, q512.vector_space) == (512, Q512)
        np.testing.assert_array_equal(q512.doc_offsets_i32, [0])
    with eng.build_ivf_index([], sub_chunk_chars=32, vector_space="mrl", mrl_dim=256, nlist=1, max_threads=1) as mrl:
        assert (type(mrl).__name__, mrl.dim, mrl.vector_space) == ("IVFMaxSimIndex", 256, None)
        np.testing.assert_array_equal(mrl.doc_offsets_i32, [0])


def test_q512_negatives_and_openinfinity_gate(qr: Any) -> None:
    calls: list[dict[str, Any]] = []
    eng = _engine(calls, qr)
    docs_q512 = qr.project_768_to_512(_mat(SUBS))
    cidx = build_compressed_index(docs_q512, codec="e8_2b", doc_offsets=OFFS, use_metal=False, vector_space=Q512)
    q_neg = [["doc1/b"], [], ["doc2/a", "doc0/a"]]
    ids, scores = eng.search_compressed(cidx, RAGGED, q_neg=q_neg, neg_weight=0.5, k=3, use_metal=False)
    assert len(calls) == 2
    assert all(c["dimensions"] == EMBED_DIM and c["vector_space"] == "mrl" for c in calls)
    for row, (group, negs) in enumerate(zip(RAGGED, q_neg)):
        neg_q512 = qr.project_768_to_512(_mat(negs)) if negs else np.empty((0, 512), dtype=np.float32)
        ref_i, ref_s = search_engine_compressed_vectors(
            cidx,
            qr.project_768_to_512(_mat(group)),
            k=3,
            multivector_query=True,
            use_metal=False,
            query_vector_space=Q512,
            q_neg=neg_q512,
            neg_weight=0.5,
        )
        np.testing.assert_array_equal(ids[row], ref_i)
        np.testing.assert_allclose(scores[row], ref_s, rtol=0, atol=1e-6)
    # Single string negative and 768D ndarray negative both project into Q512 space.
    str_i, _ = eng.search_compressed(cidx, RAGGED, q_neg="doc1/b", k=3, use_metal=False)
    arr_i, _ = eng.search_compressed(cidx, RAGGED, q_neg=_mat(["doc1/b"])[0], k=3, use_metal=False)
    np.testing.assert_array_equal(str_i, arr_i)
    # OpenInfinity must fail closed BEFORE encoding string or nested q_neg even when queries are pre-projected 512D.
    oi_calls: list[dict[str, Any]] = []
    oi_eng = _engine(oi_calls, qr)
    oi_eng._is_openinfinity_backend = lambda: True  # type: ignore[method-assign]
    q_512 = qr.project_768_to_512(_mat(["doc1/a", "doc4/b"]))
    with pytest.raises(ValueError, match="OpenInfinity"):
        oi_eng.search_compressed(cidx, q_512, q_neg="doc1/b", query_vector_space=Q512, k=2, use_metal=False)
    with pytest.raises(ValueError, match="OpenInfinity"):
        oi_eng.search_compressed(cidx, q_512, q_neg=[["doc1/b"], []], query_vector_space=Q512, k=2, use_metal=False)
    assert oi_calls == []


def test_mixed_queries_multivector_neg_1d_ivf_and_generator_allow_ids(qr: Any) -> None:
    calls: list[dict[str, Any]] = []
    eng = _engine(calls, qr)
    docs_q512 = qr.project_768_to_512(_mat(SUBS))
    cidx = build_compressed_index(docs_q512, codec="e8_2b", doc_offsets=OFFS, use_metal=False, vector_space=Q512)
    # P1 #1: str-first mixed queries and nested non-strings fail closed before encoding.
    q_512 = qr.project_768_to_512(_mat(["doc1/a", "doc2/a"]))
    for bad in (["doc1/a", ["doc2/a", "doc2/b"]], [["doc1/a"], "doc2/a"]):
        with pytest.raises(TypeError, match="not a mix"):
            eng.search_compressed(cidx, bad, k=2, use_metal=False)
        with pytest.raises(TypeError, match="not a mix"):
            eng.search_compressed(cidx, q_512, q_neg=bad, query_vector_space=Q512, k=2, use_metal=False)
    with pytest.raises(TypeError, match="only query strings"):
        eng.search_compressed(cidx, [["doc1/a", ["doc2/a", "doc2/b"]]], k=2, use_metal=False)
    with build_ivf_index(docs_q512, doc_offsets=OFFS, nlist=2, max_threads=1, vector_space=Q512) as ivf:
        with pytest.raises(TypeError, match="not a mix"):
            eng.search_ivf(ivf, ["doc1/a", ["doc2/a", "doc2/b"]], k=2, nprobe=2)
        assert calls == []
        # MINOR #2: generator allow_ids must apply to every ragged group.
        ref_i, ref_s = eng.search_ivf(ivf, RAGGED, k=3, nprobe=2, allow_ids=list(range(8)))
        gen_i, gen_s = eng.search_ivf(ivf, RAGGED, k=3, nprobe=2, allow_ids=(x for x in range(8)))
        np.testing.assert_array_equal(gen_i, ref_i)
        np.testing.assert_allclose(gen_s, ref_s, rtol=0, atol=1e-6)
        assert bool(np.all(gen_i >= 0))
    # P1 #2: 2D ndarray with multivector_query=True and 2-group ragged q_neg raises ValueError (batch 2 != 1).
    q2d_768 = _mat(["doc1/a", "doc1/b"])
    with pytest.raises(ValueError, match=r"q_neg batch size \(2\) != queries len \(1\)"):
        eng.search_compressed(cidx, q2d_768, multivector_query=True, q_neg=[["doc3/a"], ["doc4/a", "doc5/a"]], k=3, use_metal=False)
    # MINOR #1: 1D ndarray to build_ivf_index raises ValueError, not IndexError.
    vec_1d = _mat(["doc0/a"])[0]
    with pytest.raises(ValueError, match="2D"):
        eng.build_ivf_index(vec_1d, vector_space="mrl", nlist=1, max_threads=1)
    with pytest.raises(ValueError, match="2D"):
        eng.build_ivf_index(vec_1d, vector_space="q512_qr", nlist=1, max_threads=1)
