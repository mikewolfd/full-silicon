"""Pure-CPU regression tests for `fs-1esg`: Q_512 vs MRL-512D vector-space propagation & fail-closed guards.

Exercises the REAL `FastEmbeddingGemma2` encode/index/search/image methods (where `vector_space="auto"`
resolves `dim=512` to `Q_512` whenever `W_proj` is present) backed by a deterministic pure-CPU linear
projection `h_512 @ W_proj.T` and real `CanonicalQRSubspace`, plus `fast_search.hybrid`,
`fast_shared.server`, `fast_shared.cli_common`, and `fast_shared.parquet_pipeline`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import threading
import types
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fast_embeddinggemma_2.engine as emb2_engine_mod
from fast_embeddinggemma_2._qr_subspace import (
    EMB2_Q512_QR_VECTOR_SPACE,
    EMB2_SOURCE_DIM,
    EMB2_SUBSPACE_DIM,
)
from fast_embeddinggemma_2.engine import EMBED_DIM, HIDDEN_SIZE, FastEmbeddingGemma2
from fast_search.hybrid import build_contextual_subchunk_index, encode_contextual_subchunks
from fast_search.codecs.common import l2_normalize_f32
from fast_shared.cli_common import (
    add_embed_arguments,
    add_parquet_arguments,
    run_embed_command,
    run_parquet_command,
)
from fast_shared.embeddings import truncate_and_normalize
from fast_shared.gemma4_vision import Gemma4ImageInputs, Gemma4VisionConfig
from fast_shared.parquet_pipeline import (
    PARQUET_VECTOR_SPACE_META_KEY,
    embed_parquet,
    run_corpus_backfill,
)
from fast_shared.server import run_embedding_request


def _make_non_axis_aligned_w_proj(seed: int = 2026) -> np.ndarray:
    """Create a realistic full-rank 768x512 W_proj where Q_512 and MRL-512D are nearly orthogonal.

    Avoids `np.linalg.qr` on Apple Silicon Accelerate (blocked DGEQRF heap overrun; see `_qr_subspace.py`).
    """
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((EMB2_SOURCE_DIM, EMB2_SUBSPACE_DIM)).astype(np.float32) * np.float32(0.45)
    return np.ascontiguousarray(w, dtype=np.float32)


def _hidden_from_key(key: str) -> np.ndarray:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed).standard_normal((EMB2_SUBSPACE_DIM,)).astype(np.float32)


class _PureCpuLinearTokenizer:
    """Deterministic reversible tokenizer mapping strings to unique token sequences."""

    bos_id = 2
    eos_id = 1
    pad_id = 0
    query_prefix = "task: search result | query: "
    document_prefix = "title: none | text: "

    def __init__(self) -> None:
        self._text_to_id: dict[str, int] = {}
        self._id_to_text: dict[int, str] = {}
        self._next_id = 100

    def _intern(self, text: str) -> int:
        tid = self._text_to_id.get(text)
        if tid is None:
            tid = self._next_id
            self._next_id += 1
            self._text_to_id[text] = tid
            self._id_to_text[tid] = text
        return tid

    def resolve_prefix(
        self,
        *,
        prefix: str | None = None,
        prompt_name: str | None = None,
        add_query_prefix: bool = False,
        add_document_prefix: bool = False,
    ) -> str:
        if prefix is not None:
            return str(prefix)
        if prompt_name == "query" or add_query_prefix:
            return self.query_prefix
        if prompt_name == "document" or add_document_prefix:
            return self.document_prefix
        return ""

    def format_document_text(self, text: str, title: str | None = None) -> str:
        return f"title: {title} | text: {text}" if title else text

    def encode(
        self,
        text: str,
        *,
        prefix: str | None = None,
        prompt_name: str | None = None,
        add_query_prefix: bool = False,
        add_document_prefix: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        del max_length
        eff_pref = self.resolve_prefix(
            prefix=prefix,
            prompt_name=prompt_name,
            add_query_prefix=add_query_prefix,
            add_document_prefix=add_document_prefix,
        )
        full = f"{eff_pref}{text}"
        return [self.bos_id, self._intern(full), self.eos_id]

    def encode_batch(
        self,
        texts: list[str],
        *,
        prefix: str | None = None,
        prompt_name: str | None = None,
        add_query_prefix: bool = False,
        add_document_prefix: bool = False,
        max_length: int | None = None,
    ) -> list[list[int]]:
        return [
            self.encode(
                t,
                prefix=prefix,
                prompt_name=prompt_name,
                add_query_prefix=add_query_prefix,
                add_document_prefix=add_document_prefix,
                max_length=max_length,
            )
            for t in texts
        ]

    def key_for_tokens(self, token_ids: np.ndarray | list[int] | tuple[int, ...]) -> str:
        seq = [int(x) for x in token_ids]
        if len(seq) >= 2 and seq[1] in self._id_to_text:
            return self._id_to_text[seq[1]]
        return ",".join(str(x) for x in seq)


class _PureCpuLinearQueryEncoder:
    """Pure-CPU `Eg2CpuQueryEncoder` drop-in computing exact `h_512 @ W_proj.T` + MRL truncation."""

    def __init__(self, tok: _PureCpuLinearTokenizer, w_proj: np.ndarray) -> None:
        self._tok = tok
        self._w_proj = w_proj
        self.calls: list[dict[str, Any]] = []

    def _encode_one(self, token_ids: Any, dimensions: int) -> np.ndarray:
        key = self._tok.key_for_tokens(token_ids)
        h = _hidden_from_key(key)
        x_768 = l2_normalize_f32((h @ self._w_proj.T)[None, :])[0]
        if dimensions == EMBED_DIM:
            return x_768
        return truncate_and_normalize(x_768, dimensions)

    def encode_token_ids(self, token_ids: Any, *, dimensions: int = EMBED_DIM) -> np.ndarray:
        if isinstance(token_ids, np.ndarray) and token_ids.ndim == 1:
            self.calls.append({"n": 1, "dimensions": int(dimensions)})
            return self._encode_one(token_ids, int(dimensions))
        if isinstance(token_ids, (list, tuple)) and token_ids and isinstance(token_ids[0], (int, np.integer)):
            self.calls.append({"n": 1, "dimensions": int(dimensions)})
            return self._encode_one(token_ids, int(dimensions))
        seqs = list(token_ids)
        self.calls.append({"n": len(seqs), "dimensions": int(dimensions)})
        if not seqs:
            return np.empty((0, int(dimensions)), dtype=np.float32)
        return np.stack([self._encode_one(s, int(dimensions)) for s in seqs], axis=0)


class _PureCpuFakeGPU:
    """Minimal GPU facade for single-seq `mode='gpu'` and pure-CPU vision `encode_embedded_batch`."""

    def __init__(self, cpu_enc: _PureCpuLinearQueryEncoder, w_proj: np.ndarray) -> None:
        self._cpu_enc = cpu_enc
        self._w_proj = w_proj
        self.token_table = self

    def gather_scaled_f16(self, ids: np.ndarray) -> np.ndarray:
        arr = np.asarray(ids, dtype=np.int32)
        return np.zeros((arr.size, HIDDEN_SIZE), dtype=np.float16)

    def encode_single(self, arr: np.ndarray, *, dimensions: int = EMBED_DIM) -> np.ndarray:
        return self._cpu_enc.encode_token_ids(arr, dimensions=dimensions)

    def encode_embedded_batch(
        self,
        h_arr: Any,
        msk_arr: Any,
        *,
        dimensions: int | None = None,
    ) -> np.ndarray:
        eff_dim = EMBED_DIM if dimensions is None else int(dimensions)
        m_np = np.asarray(msk_arr, dtype=bool)
        b_sz, l_pad = int(m_np.shape[0]), int(m_np.shape[1])
        h_np = np.asarray(h_arr, dtype=np.float32).reshape(b_sz, l_pad, HIDDEN_SIZE)
        # Pool scattered visual token rows (positions 2..2+n_vis carry exact latent h_512)
        pooled = np.empty((b_sz, HIDDEN_SIZE), dtype=np.float32)
        for bi in range(b_sz):
            valid = h_np[bi, m_np[bi]]
            vis_rows = valid[2:-1]
            pooled[bi] = vis_rows.mean(axis=0)
        x_768 = l2_normalize_f32(pooled @ self._w_proj.T)
        if eff_dim == EMBED_DIM:
            return x_768
        return truncate_and_normalize(x_768, eff_dim)


def _make_real_emb2_cpu_engine(
    w_proj: np.ndarray | None,
    *,
    openinfinity: bool = False,
    default_mode: str = "cpu",
    dim: int = EMBED_DIM,
) -> FastEmbeddingGemma2:
    """Build a real `FastEmbeddingGemma2` instance using real encode/index methods on pure CPU."""
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.is_mrl_trained = True
    eng.supports_dimensions = True
    eng.max_dim = EMBED_DIM
    eng.dim = int(dim)
    eng.default_mode = default_mode
    eng.ane_available = False
    eng.cpu_sme_available = False
    eng.ane_handles = {}
    eng.cpu_handles = {}
    eng._oi_handles = {32: 1} if openinfinity else {}
    eng._openinfinity_dir = Path("/tmp/fake_oi") if openinfinity else None
    eng._emb_proj_T32_np = np.ascontiguousarray(w_proj.T, dtype=np.float32) if w_proj is not None else None
    eng._qr_subspace = None
    eng._qr_subspace_lock = threading.Lock()
    eng._gpu_lock = threading.Lock()
    eng._corpus_lock = threading.Lock()
    eng._vision_init_lock = threading.Lock()
    eng._vision_model_dir = None
    eng._vision_model = None
    eng.paths = types.SimpleNamespace(home=Path("/tmp/fake_emb2"), weights_npz=Path("/tmp/nonexistent_weights.npz"))  # type: ignore[assignment]

    tok = _PureCpuLinearTokenizer()
    ref_w = w_proj if w_proj is not None else _make_non_axis_aligned_w_proj(9001)
    cpu_enc = _PureCpuLinearQueryEncoder(tok, ref_w)
    eng.tokenizer = tok  # type: ignore[assignment]
    eng._cpu_query_encoder = cpu_enc
    eng._gpu = _PureCpuFakeGPU(cpu_enc, ref_w)
    return eng


def _make_non_emb2_engine(dim: int = 384) -> Any:
    """Minimal non-Emb2 engine whose encode methods do NOT accept `vector_space`."""
    tok = _PureCpuLinearTokenizer()
    rng = np.random.default_rng(77)

    class _SimpleEngine:
        model_name = "simple-non-emb2"
        max_dim = dim
        supports_dimensions = False
        is_mrl_trained = False
        max_seq_len = 512
        ane_query_max_len = 512

        def __init__(self) -> None:
            self.dim = dim
            self.tokenizer = tok

        def _vec(self, key: str) -> np.ndarray:
            seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
            v = np.random.default_rng(seed).standard_normal((dim,)).astype(np.float32)
            return v / max(float(np.linalg.norm(v)), 1e-12)

        def encode_query(self, token_ids, prefer_ane: bool = True) -> np.ndarray:
            del prefer_ane
            return self._vec(tok.key_for_tokens(token_ids))

        def encode_corpus(self, token_lists, *, mode: str | None = None) -> np.ndarray:
            del mode
            return np.stack([self._vec(tok.key_for_tokens(t)) for t in token_lists], axis=0)

        def encode_texts(self, texts, *, is_query: bool = False, add_query_prefix: bool = False, mode: str | None = None) -> np.ndarray:
            del is_query, add_query_prefix, mode
            if isinstance(texts, str):
                return self._vec(texts)
            return np.stack([self._vec(t) for t in texts], axis=0)

        def encode_documents(self, texts, *, mode: str | None = None) -> np.ndarray:
            del mode
            return np.stack([self._vec(t) for t in texts], axis=0)

    del rng
    return _SimpleEngine()


def _recall_at_1(pred_ids: list[str] | np.ndarray, expected: list[str] | np.ndarray) -> float:
    hits = sum(1 for p, e in zip(pred_ids, expected, strict=True) if p == e)
    return float(hits) / max(len(expected), 1)


def test_build_compressed_index_mrl_512_and_q512_all_input_paths_r1_100() -> None:
    """Regression for P0 `fs-1esg`: `build_compressed_index(vector_space='mrl', mrl_dim=512|None)` preserves R@1=1.0."""
    w_proj = _make_non_axis_aligned_w_proj(2026)
    eng = _make_real_emb2_cpu_engine(w_proj)

    # Confirm the real engine's default auto at dim=512 genuinely produces Q_512 != MRL-512D!
    docs = [f"contract provision section {i} covering obligation {i * 7}" for i in range(64)]
    doc_ids = [f"doc-{i}" for i in range(64)]
    v_auto_512 = eng.encode_documents(docs[:8], dimensions=512)
    v_mrl_512 = eng.encode_documents(docs[:8], dimensions=512, vector_space="mrl")
    v_q512 = eng.encode_documents(docs[:8], dimensions=512, vector_space="q512_qr")
    assert float(np.max(np.abs(v_auto_512 - v_q512))) < 1e-6
    assert abs(float(np.mean(np.sum(v_mrl_512 * v_q512, axis=1)))) < 0.2

    # 1. Raw document strings: vector_space="mrl" with BOTH mrl_dim=512 and mrl_dim=None
    for mrl_opt in (512, None):
        idx_mrl = eng.build_compressed_index(
            docs,
            codec="e8_2b",
            doc_ids=doc_ids,
            mrl_dim=mrl_opt,
            vector_space="mrl",
            use_metal=False,
        )
        assert idx_mrl.dim == 512 and idx_mrl.vector_space is None
        hit_ids, hit_sc = eng.search_compressed(
            idx_mrl,
            docs,
            k=1,
            add_query_prefix=False,
            return_doc_ids=True,
            use_metal=False,
        )
        top1 = [row[0] for row in hit_ids]
        assert _recall_at_1(top1, doc_ids) == 1.0
        assert float(np.min(hit_sc[:, 0])) > 0.99

    # 2. Pre-tokenized token lists with vector_space="mrl", mrl_dim=512
    tok_lists = eng.tokenizer.encode_batch(docs)
    idx_tok_mrl = eng.build_compressed_index(
        tok_lists,
        codec="e8_2b",
        doc_ids=doc_ids,
        mrl_dim=512,
        vector_space="mrl",
        use_metal=False,
    )
    assert idx_tok_mrl.dim == 512 and idx_tok_mrl.vector_space is None
    tok_hits, tok_sc = eng.search_compressed(
        idx_tok_mrl,
        docs,
        k=1,
        add_query_prefix=False,
        return_doc_ids=True,
        use_metal=False,
    )
    assert _recall_at_1([r[0] for r in tok_hits], doc_ids) == 1.0
    assert float(np.min(tok_sc[:, 0])) > 0.99

    # 3. Sub-chunk multi-vector corpus with vector_space="mrl", mrl_dim=512
    long_docs = [f"clause_{i}: " + (" ".join(f"token_{i}_{j}" for j in range(18))) for i in range(16)]
    long_ids = [f"long-{i}" for i in range(16)]
    from fast_search.hybrid import split_subchunk_spans

    sub_texts, sub_offs = split_subchunk_spans(long_docs, sub_chunk_chars=64)
    idx_sub_mrl = eng.build_compressed_index(
        long_docs,
        codec="e8_2b",
        doc_ids=long_ids,
        sub_chunk_chars=64,
        mrl_dim=512,
        vector_space="mrl",
        use_metal=False,
    )
    assert idx_sub_mrl.is_multi_vector and idx_sub_mrl.dim == 512 and idx_sub_mrl.vector_space is None
    sub_queries = [sub_texts[int(sub_offs[i])] for i in range(len(long_docs))]
    sub_hits, sub_sc = eng.search_compressed(
        idx_sub_mrl,
        sub_queries,
        k=1,
        add_query_prefix=False,
        return_doc_ids=True,
        use_metal=False,
    )
    assert _recall_at_1([r[0] for r in sub_hits], long_ids) == 1.0
    assert float(np.min(sub_sc[:, 0])) > 0.99

    # 4. Default vector_space="auto" preserves lossless emb2_q512_qr_v1 + fail-closed mismatch guards
    idx_auto = eng.build_compressed_index(docs, codec="e8_2b", doc_ids=doc_ids, use_metal=False)
    assert idx_auto.dim == 512 and idx_auto.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    auto_hits, auto_sc = eng.search_compressed(
        idx_auto, docs, k=1, add_query_prefix=False, return_doc_ids=True, use_metal=False
    )
    assert _recall_at_1([r[0] for r in auto_hits], doc_ids) == 1.0
    assert float(np.min(auto_sc[:, 0])) > 0.99

    # Fail closed on Q_512 vs MRL-512D mismatch in BOTH directions
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(idx_auto, v_mrl_512[0], k=3, use_metal=False)
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(
            idx_mrl, v_q512[0], k=3, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(
            idx_mrl, docs[0], k=3, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )


def test_build_ivf_subchunks_encode_corpus_single_and_hybrid_vector_space() -> None:
    """Verify `build_ivf_index` (incl. `sub_chunk_chars`), `encode_corpus` 1-doc fast path, and `hybrid.py`."""
    w_proj = _make_non_axis_aligned_w_proj(4242)
    eng = _make_real_emb2_cpu_engine(w_proj)

    # 1. Single-document encode_corpus(..., mode="gpu", dimensions=512, vector_space="mrl") must NOT flip to Q_512!
    single_tok = eng.tokenizer.encode("single document corpus fast path check")
    v_single_mrl = eng.encode_corpus([single_tok], mode="gpu", dimensions=512, vector_space="mrl")
    v_single_ref = eng.encode_query(single_tok, prefer_ane=False, dimensions=512, vector_space="mrl")[None, :]
    v_single_q512 = eng.encode_query(single_tok, prefer_ane=False, dimensions=512, vector_space="q512_qr")[None, :]
    assert float(np.max(np.abs(v_single_mrl - v_single_ref))) < 1e-6
    assert float(np.max(np.abs(v_single_mrl - v_single_q512))) > 0.1

    # 2. build_ivf_index with sub_chunk_chars + vector_space="mrl" preserves R@1 == 1.000
    long_docs = [f"ivf_doc_{i}: " + (" ".join(f"term_{i}_{j}" for j in range(18))) for i in range(16)]
    from fast_search.hybrid import split_subchunk_spans

    sub_texts, sub_offs = split_subchunk_spans(long_docs, sub_chunk_chars=64)
    sub_queries = [sub_texts[int(sub_offs[i])] for i in range(len(long_docs))]

    ivf_mrl = eng.build_ivf_index(
        long_docs,
        sub_chunk_chars=64,
        nlist=4,
        mrl_dim=512,
        vector_space="mrl",
    )
    assert ivf_mrl.dim == 512 and ivf_mrl.vector_space is None
    ivf_i, ivf_s = eng.search_ivf(ivf_mrl, sub_queries, k=1, nprobe=4, add_query_prefix=False)
    assert list(ivf_i[:, 0]) == list(range(len(long_docs)))
    assert float(np.min(ivf_s[:, 0])) > 0.99

    # 3. build_ivf_index with sub_chunk_chars + vector_space="auto" -> emb2_q512_qr_v1 + fail-closed guard
    ivf_q = eng.build_ivf_index(long_docs, sub_chunk_chars=64, nlist=4, vector_space="auto")
    assert ivf_q.dim == 512 and ivf_q.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    ivf_qi, ivf_qs = eng.search_ivf(ivf_q, sub_queries, k=1, nprobe=4, add_query_prefix=False)
    assert list(ivf_qi[:, 0]) == list(range(len(long_docs)))
    assert float(np.min(ivf_qs[:, 0])) > 0.99

    untagged_mrl = eng.encode_texts(sub_queries[:2], dimensions=512, vector_space="mrl")
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_ivf(ivf_q, untagged_mrl, k=1, nprobe=4)
    tagged_q512 = eng.encode_texts(sub_queries[:2], dimensions=512, vector_space="q512_qr")
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_ivf(ivf_mrl, tagged_q512, k=1, nprobe=4, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)

    # 4. Direct encode_contextual_subchunks & build_contextual_subchunk_index propagation & fail-closed checks
    vecs_default, _ = encode_contextual_subchunks(eng, long_docs[:3], sub_chunk_chars=64, dimensions=512)
    vecs_mrl, _ = encode_contextual_subchunks(
        eng, long_docs[:3], sub_chunk_chars=64, dimensions=512, vector_space="mrl"
    )
    vecs_q512, _ = encode_contextual_subchunks(
        eng, long_docs[:3], sub_chunk_chars=64, dimensions=512, vector_space="q512_qr"
    )
    assert float(np.max(np.abs(vecs_default - vecs_mrl))) < 1e-6
    assert float(np.max(np.abs(vecs_mrl - vecs_q512))) > 0.1

    # Engine with dim=512 passed to build_contextual_subchunk_index(vector_space=None) stays MRL-512D
    eng_512 = _make_real_emb2_cpu_engine(w_proj, dim=512)
    cidx_mrl = build_contextual_subchunk_index(eng_512, long_docs[:4], sub_chunk_chars=64, index_mode="fp32")
    assert cidx_mrl.dim == 512 and cidx_mrl.vector_space is None
    q_sub_mrl = eng.encode_texts([sub_texts[int(sub_offs[2])]], dimensions=512, vector_space="mrl")
    ci, cs = cidx_mrl.search(q_sub_mrl, k=1)
    assert int(ci[0, 0]) == 2 and float(cs[0, 0]) > 0.99

    cidx_q = build_contextual_subchunk_index(
        eng, long_docs[:4], sub_chunk_chars=64, index_mode="fp32", vector_space=EMB2_Q512_QR_VECTOR_SPACE
    )
    assert cidx_q.dim == 512 and cidx_q.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    with pytest.raises(ValueError, match="Vector space mismatch"):
        cidx_q.search(q_sub_mrl, k=1)
    q_sub_q512 = eng.encode_texts([sub_texts[int(sub_offs[2])]], dimensions=512, vector_space="q512_qr")
    cqi, cqs = cidx_q.search(q_sub_q512, k=1, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
    assert int(cqi[0, 0]) == 2 and float(cqs[0, 0]) > 0.99

    # Non-Emb2 engine rejects explicit q512_qr fail-closed
    simple_eng = _make_non_emb2_engine(384)
    with pytest.raises(ValueError, match="vector_space"):
        encode_contextual_subchunks(simple_eng, long_docs[:2], sub_chunk_chars=64, vector_space="q512_qr")
    with pytest.raises(ValueError, match="requires dim=512"):
        build_contextual_subchunk_index(
            eng, long_docs[:2], sub_chunk_chars=64, mrl_dim=256, vector_space=EMB2_Q512_QR_VECTOR_SPACE
        )


def test_server_cli_and_parquet_512d_mrl_default_and_explicit_q512_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify HTTP server, CLI `embed`/`parquet`, and Parquet backfill default to MRL-512D & tag opt-in Q_512."""
    w_proj = _make_non_axis_aligned_w_proj(7777)
    eng = _make_real_emb2_cpu_engine(w_proj)
    simple_eng = _make_non_emb2_engine(384)

    texts = [f"clause text number {i} for API and Parquet parity" for i in range(16)]
    ref_mrl_512 = eng.encode_texts(texts, dimensions=512, vector_space="mrl")
    ref_q512 = eng.encode_texts(texts, dimensions=512, vector_space="q512_qr")
    assert float(np.max(np.abs(ref_mrl_512 - ref_q512))) > 0.1

    # --- 1. HTTP server (`run_embedding_request`) ---
    # Single-input (encode_query) AND batch-input (encode_corpus) at dimensions=512 default to MRL-512D
    st1, p1 = run_embedding_request(eng, {"input": texts[0], "dimensions": 512, "is_query": True})
    assert st1 == 200 and "vector_space" not in p1
    got_single = np.asarray(p1["data"][0]["embedding"], dtype=np.float32)
    assert got_single.shape == (512,)
    assert float(np.max(np.abs(got_single - ref_mrl_512[0]))) < 1e-5

    st_b, pb = run_embedding_request(eng, {"input": texts, "dimensions": 512})
    assert st_b == 200 and "vector_space" not in pb
    got_batch = np.asarray([row["embedding"] for row in pb["data"]], dtype=np.float32)
    assert got_batch.shape == (len(texts), 512)
    assert float(np.max(np.abs(got_batch - ref_mrl_512))) < 1e-5
    assert _recall_at_1(np.argmax(got_batch @ ref_mrl_512.T, axis=1), np.arange(len(texts))) == 1.0

    # Explicit opt-in to q512_qr (both with dimensions=512 and omitted dimensions) tags response!
    for req_extra in ({"dimensions": 512, "vector_space": "q512_qr"}, {"vector_space": "q512_qr"}):
        st_q, pq_resp = run_embedding_request(eng, {"input": texts[:4], **req_extra})
        assert st_q == 200 and pq_resp["vector_space"] == EMB2_Q512_QR_VECTOR_SPACE
        got_q = np.asarray([row["embedding"] for row in pq_resp["data"]], dtype=np.float32)
        assert got_q.shape == (4, 512)
        assert float(np.max(np.abs(got_q - ref_q512[:4]))) < 1e-5

    # Single-query explicit q512_qr opt-in
    st_q1, pq1 = run_embedding_request(
        eng, {"input": texts[3], "is_query": True, "vector_space": EMB2_Q512_QR_VECTOR_SPACE}
    )
    assert st_q1 == 200 and pq1["vector_space"] == EMB2_Q512_QR_VECTOR_SPACE
    assert float(np.max(np.abs(np.asarray(pq1["data"][0]["embedding"], dtype=np.float32) - ref_q512[3]))) < 1e-5

    # Server fail-closed 400 checks
    for bad_req in (
        {"input": texts[0], "dimensions": 256, "vector_space": "q512_qr"},
        {"input": texts[0], "dimensions": 512, "vector_space": "auto"},
        {"input": texts[0], "dimensions": 512, "vector_space": "bogus"},
        {"input": texts[0], "dimensions": 512, "vector_space": True},
    ):
        st_bad, _ = run_embedding_request(eng, bad_req)
        assert st_bad == 400
    st_unsup, _ = run_embedding_request(simple_eng, {"input": texts[0], "vector_space": "q512_qr"})
    assert st_unsup == 400
    eng_oi = _make_real_emb2_cpu_engine(w_proj, openinfinity=True)
    st_oi, _ = run_embedding_request(eng_oi, {"input": texts[:2], "vector_space": "q512_qr"})
    assert st_oi == 400

    # --- 2. CLI `embed` (`cli_common.py`) ---
    p_em = argparse.ArgumentParser()
    add_embed_arguments(p_em, mode_choices=("cpu", "gpu"), default_mode="cpu", allow_dimensions=True)
    args_mrl = p_em.parse_args(["--dimensions", "512", "--mode", "cpu", "--json", *texts[:4]])
    assert run_embed_command(args_mrl, lambda _a: eng) == 0
    cli_mrl = json.loads(capsys.readouterr().out)
    assert cli_mrl["dim"] == 512 and cli_mrl["vector_space"] == "mrl"
    assert float(np.max(np.abs(np.asarray(cli_mrl["embeddings"], dtype=np.float32) - ref_mrl_512[:4]))) < 1e-5

    args_q = p_em.parse_args(
        ["--dimensions", "512", "--vector-space", "q512_qr", "--mode", "cpu", "--json", *texts[:4]]
    )
    assert run_embed_command(args_q, lambda _a: eng) == 0
    cli_q = json.loads(capsys.readouterr().out)
    assert cli_q["dim"] == 512 and cli_q["vector_space"] == EMB2_Q512_QR_VECTOR_SPACE
    assert float(np.max(np.abs(np.asarray(cli_q["embeddings"], dtype=np.float32) - ref_q512[:4]))) < 1e-5

    args_bad_dim = p_em.parse_args(["--dimensions", "256", "--vector-space", "q512_qr", "--mode", "cpu", texts[0]])
    with pytest.raises(ValueError, match="requires --dimensions 512"):
        run_embed_command(args_bad_dim, lambda _a: eng)
    with pytest.raises(ValueError, match="does not support vector_space"):
        run_embed_command(args_q, lambda _a: simple_eng)

    # --- 3. Parquet pipeline (`embed_parquet`, `run_parquet_command`, `run_corpus_backfill`) ---
    in_pq = tmp_path / "input.parquet"
    pq.write_table(pa.table({"id": list(range(len(texts))), "text": texts}), in_pq)

    out_mrl = tmp_path / "out_mrl.parquet"
    sum_mrl = embed_parquet(
        eng, in_pq, out_mrl, mode="cpu", dimensions=512, batch_rows=8, encode_batch_rows=8, progress_every=0
    )
    assert sum_mrl.vector_space == "mrl"
    tbl_mrl = pq.read_table(out_mrl)
    assert (tbl_mrl.schema.metadata or {}).get(PARQUET_VECTOR_SPACE_META_KEY) == b"mrl"
    pq_vecs_mrl = np.asarray(tbl_mrl.column("vector").to_pylist(), dtype=np.float32)
    assert pq_vecs_mrl.shape == (len(texts), 512)
    assert float(np.max(np.abs(pq_vecs_mrl - ref_mrl_512))) < 1e-5

    out_q = tmp_path / "out_q512.parquet"
    sum_q = embed_parquet(
        eng,
        in_pq,
        out_q,
        mode="cpu",
        vector_space="q512_qr",
        batch_rows=8,
        encode_batch_rows=8,
        progress_every=0,
    )
    assert sum_q.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    tbl_q = pq.read_table(out_q)
    assert (tbl_q.schema.metadata or {}).get(PARQUET_VECTOR_SPACE_META_KEY) == EMB2_Q512_QR_VECTOR_SPACE.encode("utf-8")
    pq_vecs_q = np.asarray(tbl_q.column("vector").to_pylist(), dtype=np.float32)
    assert pq_vecs_q.shape == (len(texts), 512)
    assert float(np.max(np.abs(pq_vecs_q - ref_q512))) < 1e-5

    # Sharded resume invalidates cleanly when vector_space changes (never mixes MRL & Q_512 shards!)
    shard_dir = tmp_path / "shards"
    embed_parquet(
        eng,
        in_pq,
        shard_dir,
        mode="cpu",
        dimensions=512,
        shard_rows=8,
        batch_rows=8,
        encode_batch_rows=8,
        progress_every=0,
    )
    sum_res_same = embed_parquet(
        eng,
        in_pq,
        shard_dir,
        mode="cpu",
        dimensions=512,
        shard_rows=8,
        batch_rows=8,
        encode_batch_rows=8,
        resume=True,
        progress_every=0,
    )
    assert sum_res_same.rows_emitted == 0
    sum_res_switch = embed_parquet(
        eng,
        in_pq,
        shard_dir,
        mode="cpu",
        dimensions=512,
        vector_space="q512_qr",
        shard_rows=8,
        batch_rows=8,
        encode_batch_rows=8,
        resume=True,
        progress_every=0,
    )
    assert sum_res_switch.rows_emitted == len(texts)
    assert sum_res_switch.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    sh0 = pq.read_table(shard_dir / "part-00000.parquet")
    assert (sh0.schema.metadata or {}).get(PARQUET_VECTOR_SPACE_META_KEY) == EMB2_Q512_QR_VECTOR_SPACE.encode("utf-8")

    # CLI `parquet` command forwards `--vector-space` cleanly
    p_pq = argparse.ArgumentParser()
    add_parquet_arguments(p_pq, mode_choices=("cpu", "gpu"), default_mode="cpu", allow_dimensions=True)
    out_cli_pq = tmp_path / "cli_q512.parquet"
    args_pq = p_pq.parse_args(
        [
            "--input",
            str(in_pq),
            "--output",
            str(out_cli_pq),
            "--mode",
            "cpu",
            "--dimensions",
            "512",
            "--vector-space",
            "q512_qr",
            "--progress-every",
            "0",
        ]
    )
    assert run_parquet_command(args_pq, lambda _a: eng) == 0
    tbl_cli_pq = pq.read_table(out_cli_pq)
    assert (tbl_cli_pq.schema.metadata or {}).get(PARQUET_VECTOR_SPACE_META_KEY) == EMB2_Q512_QR_VECTOR_SPACE.encode("utf-8")

    # Corpus backfill defaults to MRL-512D (NOT silent Q_512!)
    out_bf = tmp_path / "backfill.parquet"
    bf_sum = run_corpus_backfill(eng, in_pq, out_bf, mode="cpu", dtype="float32", progress_every=0)
    assert bf_sum.vector_space == "mrl"
    bf_vecs = np.asarray(pq.read_table(out_bf).column("vector").to_pylist(), dtype=np.float32)
    assert float(np.max(np.abs(bf_vecs - ref_mrl_512))) < 1e-5

    # Parquet fail-closed checks
    with pytest.raises(ValueError, match="requires dimensions=512"):
        embed_parquet(eng, in_pq, tmp_path / "bad1.parquet", mode="cpu", dimensions=256, vector_space="q512_qr")
    with pytest.raises(ValueError, match="Unsupported vector_space"):
        embed_parquet(eng, in_pq, tmp_path / "bad2.parquet", mode="cpu", dimensions=512, vector_space="auto")
    with pytest.raises(ValueError, match="does not support vector_space"):
        embed_parquet(simple_eng, in_pq, tmp_path / "bad3.parquet", mode="cpu", vector_space="q512_qr")


def test_cross_modal_encode_images_and_build_image_index_512d_r1_100_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cross-modal `encode_images` vs `encode_texts` and `build_image_index` at 512D preserve R@1=1.0."""
    w_proj = _make_non_axis_aligned_w_proj(31415)
    eng = _make_real_emb2_cpu_engine(w_proj)

    # Pure-CPU numpy shim for `mx` inside `encode_images` (zero Metal/GPU execution!)
    class _FakeMxArray:
        def __new__(cls, x: Any, dtype: Any = None) -> np.ndarray:
            return np.asarray(x, dtype=dtype)

    class _FakeMx:
        array = _FakeMxArray
        float16 = np.float16

    monkeypatch.setattr(emb2_engine_mod, "mx", _FakeMx)

    captions = [f"diagram exhibit {i} showing metric curve {i * 13}" for i in range(32)]
    # Pre-built Gemma4ImageInputs whose pixel_values[0, 0, 0] identifies caption index i
    img_inputs = [
        Gemma4ImageInputs(
            pixel_values=np.full((3, 16, 16), float(i), dtype=np.float32),
            grid_hw=(1, 1),
            resized_height=16,
            resized_width=16,
            num_soft_tokens=4,
        )
        for i in range(len(captions))
    ]

    class _AlignedFakeVisionModel:
        cfg = Gemma4VisionConfig(
            hidden_size=768,
            text_hidden_size=HIDDEN_SIZE,
            patch_size=16,
            pooling_kernel_size=3,
            default_output_length=140,
            boi_token_id=255999,
            image_token_id=258880,
            eoi_token_id=258882,
        )

        def encode_images(self, inputs, *, batch_size: int = 8):
            del batch_size
            outs = []
            for item in inputs:
                idx = int(round(float(item.pixel_values[0, 0, 0])))
                # Same latent h_512 as caption[idx] (realistic aligned multimodal space!)
                h = _hidden_from_key(captions[idx])
                arr = np.broadcast_to(h[None, :], (int(item.num_soft_tokens), HIDDEN_SIZE)).astype(np.float16).copy()
                outs.append(arr)
            return outs

    eng._vision_model = _AlignedFakeVisionModel()

    # 1. Default 512D cross-modal: encode_images(..., dimensions=512) vs encode_texts(..., dimensions=512)
    # BOTH resolve vector_space="auto" -> Q_512 -> exact R@1 == 1.000!
    img_auto = eng.encode_images(img_inputs, dimensions=512, batch_size=8)
    txt_auto = eng.encode_texts(captions, dimensions=512)
    assert img_auto.shape == (len(captions), 512) and txt_auto.shape == (len(captions), 512)
    sims_auto = txt_auto @ img_auto.T
    assert _recall_at_1(np.argmax(sims_auto, axis=1), np.arange(len(captions))) == 1.0
    assert float(np.min(np.diag(sims_auto))) > 0.999

    # 2. Explicit MRL-512D cross-modal: R@1 == 1.000
    img_mrl = eng.encode_images(img_inputs, dimensions=512, vector_space="mrl", batch_size=8)
    txt_mrl = eng.encode_texts(captions, dimensions=512, vector_space="mrl")
    sims_mrl = txt_mrl @ img_mrl.T
    assert _recall_at_1(np.argmax(sims_mrl, axis=1), np.arange(len(captions))) == 1.0
    assert float(np.min(np.diag(sims_mrl))) > 0.999

    # Confirm cross-space mismatch (MRL image vs Q_512 text) really collapses (~random chance!)
    sims_mismatch = txt_auto @ img_mrl.T
    assert _recall_at_1(np.argmax(sims_mismatch, axis=1), np.arange(len(captions))) < 0.25

    # 3. Explicit q512_qr cross-modal (omitted dimensions -> 512D): R@1 == 1.000 & matches auto!
    img_q = eng.encode_images(img_inputs, vector_space="q512_qr", batch_size=8)
    txt_q = eng.encode_texts(captions, vector_space="q512_qr")
    assert float(np.max(np.abs(img_q - img_auto))) < 1e-6
    assert _recall_at_1(np.argmax(txt_q @ img_q.T, axis=1), np.arange(len(captions))) == 1.0

    # 4. build_image_index in MRL-512D vs Q_512 (both "q512_qr" and "auto") + fail-closed guards
    idx_img_mrl = eng.build_image_index(img_inputs, mode="fp32", mrl_dim=512, vector_space="mrl")
    assert idx_img_mrl.dim == 512 and idx_img_mrl.vector_space is None
    mi, ms = idx_img_mrl.search(txt_mrl, k=1)
    assert list(mi[:, 0]) == list(range(len(captions))) and float(np.min(ms[:, 0])) > 0.999
    with pytest.raises(ValueError, match="Vector space mismatch"):
        idx_img_mrl.search(txt_q, k=1, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)

    for vs_opt in ("q512_qr", "auto"):
        idx_img_q = eng.build_image_index(img_inputs, mode="fp32", mrl_dim=512, vector_space=vs_opt)  # type: ignore[arg-type]
        assert idx_img_q.dim == 512 and idx_img_q.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        qi, qs = idx_img_q.search(txt_q, k=1, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
        assert list(qi[:, 0]) == list(range(len(captions))) and float(np.min(qs[:, 0])) > 0.999
        with pytest.raises(ValueError, match="Vector space mismatch"):
            idx_img_q.search(txt_mrl, k=1)

    # 5. encode_images fail-closed validation & empty input
    with pytest.raises(ValueError, match="requires dimensions=512"):
        eng.encode_images(img_inputs[:2], dimensions=256, vector_space="q512_qr")
    assert eng.encode_images([], vector_space="q512_qr").shape == (0, 512)
    eng_oi = _make_real_emb2_cpu_engine(w_proj, openinfinity=True)
    with pytest.raises(ValueError, match="OpenInfinity"):
        eng_oi.encode_images([], vector_space="q512_qr")
