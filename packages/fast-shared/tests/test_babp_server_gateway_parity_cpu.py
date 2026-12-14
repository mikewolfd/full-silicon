"""Pure-CPU parity tests for `fs-babp` Parts A & C:
- Part A: `fast_shared.server.run_embedding_request` / `/v1/embeddings` prefix & span-pooling parity
  with `FastPplx.encode_texts` (default `[D] ` document prefix + span exclusion, explicit
  `add_document_prefix=False`, `is_query=True`, `add_query_prefix`, `prefix`, `prompt_name`,
  and OpenAI SDK `extra_body`), while preserving default unprefixed behavior on
  `FastEmbeddingGemma2` and `FastBgeSmall`.
- Part C: `fast_shared.gateway` honest capability matrix (`tools` advertised only on `qwen4`,
  not on `gemma4`, `qwen3`, `gpt-oss`, or unconfigured chat `ModelSpec.to_ollama_metadata()`).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import urllib.request

import mlx.core as mx
import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from fast_shared.gateway import BUILTIN_MODEL_CATALOG, ModelSpec, UnifiedModelGateway
from fast_shared.server import EmbeddingHTTPServer, run_embedding_request


def _write_synthetic_pplx_tokenizer(path: Path) -> Path:
    vocab = {
        "<unk>": 0,
        "D": 1,
        "[": 2,
        "]": 3,
        "hello": 4,
        "world": 5,
        "lighthouse": 6,
        "inspection": 7,
        "custom": 8,
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<|endoftext|>", "[Q] ", "[D] "])
    tok.add_tokens(["<|chunk_sep|>"])
    out = path / "tokenizer.json"
    tok.save(str(out))
    return out


def _build_cpu_pplx_engine(tmp_path: Path):
    from fast_pplx.config import DEFAULT_PPLX_CONFIG
    from fast_pplx.engine import FastPplx
    from fast_pplx.gpu import FastPplxGPU
    from fast_pplx.tokenizer import ContextualTokenizer

    tok_path = _write_synthetic_pplx_tokenizer(tmp_path)
    tok = ContextualTokenizer(tok_path, DEFAULT_PPLX_CONFIG)

    class _ContextSensitiveCPU(FastPplxGPU):
        """Pure-CPU deterministic backend whose hidden states depend on token ID, position, and leading prefix."""

        def __init__(self) -> None:
            self.tokenizer = tok
            self.max_seq_len = 512
            self.max_batch_size = 8
            self.dim = 4
            self.dtype_name = "float32"
            self.model = SimpleNamespace(contextual_projection=lambda x: x)

        def forward_hidden(self, input_ids: Any, attention_mask: Any = None, **_kwargs: Any) -> mx.array:
            ids = np.asarray(input_ids, dtype=np.float32)
            bsz, seqlen = ids.shape
            pos = np.arange(seqlen, dtype=np.float32)[None, :]
            lead = ids[:, :1]
            # Distinct per-channel basis so prefix presence AND span exclusion both change vector direction.
            h = np.stack(
                [
                    np.sin(ids * 0.73 + lead * 0.19 + pos * 0.31),
                    np.cos(ids * 0.41 - lead * 0.27 + pos * 0.53),
                    np.sin(ids * 0.29 + lead * 0.61 - pos * 0.17) + 0.2 * (ids == float(tok.query_prefix_id)),
                    np.cos(ids * 0.97 + lead * 0.13 + pos * 0.11) - 0.15 * (pos == 0.0),
                ],
                axis=-1,
            ).astype(np.float32)
            with mx.stream(mx.cpu):
                return mx.array(h)

        def _project_mean_pool(self, hidden: mx.array, attention_mask: mx.array | None) -> np.ndarray:
            h_np = np.asarray(hidden, dtype=np.float32)
            if attention_mask is None:
                return h_np.mean(axis=1)
            m = np.asarray(attention_mask, dtype=np.float32)[..., None]
            return (h_np * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1.0)

        def _project_span_pool(self, hidden: mx.array, spans: np.ndarray) -> np.ndarray:
            h_np = np.asarray(hidden, dtype=np.float32)
            out = np.zeros((spans.shape[0], spans.shape[1], 4), dtype=np.float32)
            for i in range(spans.shape[0]):
                for j in range(spans.shape[1]):
                    s, e = int(spans[i, j, 0]), int(spans[i, j, 1])
                    if e > s:
                        out[i, j] = h_np[i, s:e].mean(axis=0)
            return out

    return FastPplx(home=tmp_path, mode="gpu", dimensions=4, _gpu_backend=_ContextSensitiveCPU(), _tokenizer=tok)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))


def test_pplx_server_and_python_prefix_and_span_parity_cpu(tmp_path: Path) -> None:
    """`run_embedding_request` and `/v1/embeddings` match `FastPplx.encode_texts` across all prefix modes."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with _build_cpu_pplx_engine(tmp_path) as eng:
            text_a = "lighthouse inspection"
            text_b = "hello world"

            # Sanity check: the synthetic backend genuinely separates default [D]+span, unprefixed,
            # naive [D]-without-span-exclusion, and [Q] query vectors.
            py_doc_single = eng.encode_texts([text_a], output_dtype="float32", normalize=True)
            py_doc_explicit = eng.encode_documents([text_a], output_dtype="float32", normalize=True)
            py_nopfx = eng.encode_texts([text_a], add_document_prefix=False, output_dtype="float32", normalize=True)
            py_query = eng.encode_texts([text_a], is_query=True, output_dtype="float32", normalize=True)
            py_custom = eng.encode_texts([text_a], prefix="custom ", output_dtype="float32", normalize=True)
            naive_doc_toks = eng.tokenizer.encode_batch([text_a], prefix=eng.tokenizer.document_prefix)
            naive_doc_no_span = eng.encode_tokens(naive_doc_toks, exclude_document_prefix=False, output_dtype="float32", normalize=True)

            np.testing.assert_allclose(py_doc_single, py_doc_explicit, rtol=1e-6, atol=1e-6)
            assert _cosine(py_doc_single[0], py_nopfx[0]) < 0.99
            assert _cosine(py_doc_single[0], naive_doc_no_span[0]) < 0.999
            assert _cosine(py_doc_single[0], py_query[0]) < 0.99

            # 1. Default single string and single-element list match Python document embedding (cos == 1.0).
            for req in ({"input": text_a}, {"input": [text_a]}):
                status, payload = run_embedding_request(eng, req)
                assert status == 200
                got = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
                np.testing.assert_allclose(got, py_doc_single[0], rtol=1e-6, atol=1e-6)
                assert _cosine(got, py_doc_single[0]) > 0.999999

            # 2. Default batch matches Python document batch.
            py_batch = eng.encode_texts([text_a, text_b], output_dtype="float32", normalize=True)
            status, payload = run_embedding_request(eng, {"input": [text_a, text_b]})
            assert status == 200
            got_batch = np.asarray([row["embedding"] for row in payload["data"]], dtype=np.float32)
            np.testing.assert_allclose(got_batch, py_batch, rtol=1e-6, atol=1e-6)

            # 3. Explicit opt-out (`add_document_prefix=False`, top-level and via OpenAI SDK `extra_body`).
            for req in (
                {"input": text_a, "add_document_prefix": False},
                {"input": text_a, "extra_body": {"add_document_prefix": False}},
                {"input": text_a, "prefix": ""},
            ):
                status, payload = run_embedding_request(eng, req)
                assert status == 200
                got = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
                np.testing.assert_allclose(got, py_nopfx[0], rtol=1e-6, atol=1e-6)

            # 4. Query requests (`is_query=True`, `add_query_prefix=True`, `prompt_name="query"`, `extra_body`).
            for req in (
                {"input": text_a, "is_query": True},
                {"input": text_a, "extra_body": {"is_query": True}},
                {"input": text_a, "add_query_prefix": True},
                {"input": text_a, "prompt_name": "query"},
            ):
                status, payload = run_embedding_request(eng, req)
                assert status == 200
                got = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
                np.testing.assert_allclose(got, py_query[0], rtol=1e-6, atol=1e-6)

            # 5. Explicit `is_query=True, add_query_prefix=False` honors explicit opt-out (unprefixed).
            status, payload = run_embedding_request(eng, {"input": text_a, "is_query": True, "add_query_prefix": False})
            assert status == 200
            got_optout_q = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
            np.testing.assert_allclose(got_optout_q, py_nopfx[0], rtol=1e-6, atol=1e-6)

            # 6. Explicit custom prefix and prompt_name="document".
            status, payload = run_embedding_request(eng, {"input": text_a, "prefix": "custom "})
            assert status == 200
            np.testing.assert_allclose(
                np.asarray(payload["data"][0]["embedding"], dtype=np.float32),
                py_custom[0],
                rtol=1e-6,
                atol=1e-6,
            )
            status, payload = run_embedding_request(eng, {"input": text_a, "prompt_name": "document"})
            assert status == 200
            np.testing.assert_allclose(
                np.asarray(payload["data"][0]["embedding"], dtype=np.float32),
                py_doc_single[0],
                rtol=1e-6,
                atol=1e-6,
            )

            # 7. End-to-end HTTP `POST /v1/embeddings` through `EmbeddingHTTPServer`.
            with EmbeddingHTTPServer(eng, host="127.0.0.1", port=0, use_wired_limit=False) as srv:
                base = f"http://{srv.host}:{srv.port}"
                for req_body, expected_vec in (
                    ({"input": text_a}, py_doc_single[0]),
                    ({"input": text_a, "add_document_prefix": False}, py_nopfx[0]),
                    ({"input": text_a, "is_query": True}, py_query[0]),
                ):
                    http_req = urllib.request.Request(
                        f"{base}/v1/embeddings",
                        data=json.dumps(req_body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(http_req, timeout=5) as resp:
                        assert resp.status == 200
                        body = json.loads(resp.read().decode("utf-8"))
                    got_http = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
                    np.testing.assert_allclose(got_http, expected_vec, rtol=1e-6, atol=1e-6)
    finally:
        mx.set_default_device(prev_dev)


def test_non_pplx_embedding_engines_keep_default_unprefixed_behavior_cpu() -> None:
    """Engines whose `encode_texts` defaults `add_document_prefix=False` stay unprefixed unless opted in."""

    class _RecordingTokenizer:
        query_prefix = "task: search result | query: "
        document_prefix = "title: none | text: "

        def __init__(self) -> None:
            self.resolved_calls: list[dict[str, Any]] = []

        def resolve_prefix(
            self,
            *,
            prefix: str | None = None,
            prompt_name: str | None = None,
            add_query_prefix: bool = False,
            add_document_prefix: bool = False,
        ) -> str:
            self.resolved_calls.append(
                {
                    "prefix": prefix,
                    "prompt_name": prompt_name,
                    "add_query_prefix": add_query_prefix,
                    "add_document_prefix": add_document_prefix,
                }
            )
            if prefix is not None:
                return prefix
            if prompt_name == "query":
                return self.query_prefix
            if prompt_name == "document":
                return self.document_prefix
            if add_query_prefix:
                return self.query_prefix
            if add_document_prefix:
                return self.document_prefix
            return ""

        def encode_batch(self, texts: list[str], *, prefix: str = "", max_length: int = 512) -> list[list[int]]:
            _ = max_length
            return [[len(prefix), len(t)] for t in texts]

    class _Emb2LikeEngine:
        dim = 4
        model_name = "embeddinggemma-2"
        max_seq_len = 2048
        ane_query_max_len = 512

        def __init__(self) -> None:
            self.tokenizer = _RecordingTokenizer()

        def encode_texts(self, texts: Any, *, is_query: bool = False, add_query_prefix: bool = False, add_document_prefix: bool = False) -> np.ndarray:
            _ = (texts, is_query, add_query_prefix, add_document_prefix)
            return np.ones((1, self.dim), dtype=np.float32)

        def encode_query(self, toks: list[int]) -> np.ndarray:
            v = np.array([1.0 + toks[0], 1.0 + toks[1], 1.0, 1.0], dtype=np.float32)
            return v / np.linalg.norm(v)

        def encode_corpus(self, tok_lists: list[list[int]], mode: str | None = None) -> np.ndarray:
            _ = mode
            return np.stack([self.encode_query(t) for t in tok_lists], axis=0)

    eng = _Emb2LikeEngine()
    st, _ = run_embedding_request(eng, {"input": "plain passage"})
    assert st == 200
    assert eng.tokenizer.resolved_calls[-1] == {
        "prefix": None,
        "prompt_name": None,
        "add_query_prefix": False,
        "add_document_prefix": False,
    }

    st, _ = run_embedding_request(eng, {"input": "plain query", "is_query": True})
    assert st == 200
    assert eng.tokenizer.resolved_calls[-1]["add_query_prefix"] is False
    assert eng.tokenizer.resolved_calls[-1]["add_document_prefix"] is False

    st, _ = run_embedding_request(eng, {"input": "prefixed passage", "add_document_prefix": True})
    assert st == 200
    assert eng.tokenizer.resolved_calls[-1]["add_document_prefix"] is True

    st, _ = run_embedding_request(eng, {"input": "prefixed query", "add_query_prefix": True})
    assert st == 200
    assert eng.tokenizer.resolved_calls[-1]["add_query_prefix"] is True


def test_gateway_capability_matrix_tools_only_on_native_tool_parsers_cpu() -> None:
    """`BUILTIN_MODEL_CATALOG` and `ModelSpec.to_ollama_metadata()` advertise `tools` only on `qwen4`."""
    by_id = {spec.model_id: spec for spec in BUILTIN_MODEL_CATALOG}

    assert set(by_id) >= {"bge-small", "embeddinggemma-2", "pplx", "gemma4", "qwen3", "qwen4", "gpt-oss"}

    # Chat models with native tool parsing vs without.
    assert "tools" in by_id["qwen4"].capabilities
    assert "tools" in by_id["qwen4"].to_ollama_metadata()["capabilities"]

    for no_tools_id in ("gemma4", "qwen3", "gpt-oss"):
        assert "tools" not in by_id[no_tools_id].capabilities, f"{no_tools_id} must not advertise native tools"
        assert "tools" not in by_id[no_tools_id].to_ollama_metadata()["capabilities"]
        assert "completion" in by_id[no_tools_id].capabilities

    # Preserve non-tools capabilities intact.
    assert by_id["gemma4"].capabilities == ("completion", "vision", "thinking")
    assert by_id["qwen3"].capabilities == ("completion", "vision", "thinking", "insert")
    assert by_id["qwen4"].capabilities == ("completion", "tools", "thinking")
    assert by_id["gpt-oss"].capabilities == ("completion", "thinking")

    # Embedding models remain embedding-only.
    for emb_id in ("bge-small", "embeddinggemma-2", "pplx"):
        assert by_id[emb_id].capabilities == ("embedding",)
        assert by_id[emb_id].to_ollama_metadata()["capabilities"] == ["embedding"]

    # Default ModelSpec fallback when capabilities=() must not assume native `tools`.
    bare_chat = ModelSpec(
        model_id="custom-chat",
        kind="chat",
        package="custom_pkg",
        factory="custom_pkg:Engine",
    )
    assert bare_chat.to_ollama_metadata()["capabilities"] == ["completion"]

    bare_emb = ModelSpec(
        model_id="custom-emb",
        kind="embedding",
        package="custom_pkg",
        factory="custom_pkg:EmbEngine",
    )
    assert bare_emb.to_ollama_metadata()["capabilities"] == ["embedding"]

    # Verify live Ollama `/api/show` payload served by UnifiedModelGateway reflects honest capabilities.
    gw_specs = [
        ModelSpec(
            model_id=spec.model_id,
            kind=spec.kind,
            package=spec.package,
            factory=spec.factory,
            capabilities=spec.capabilities,
            approx_ram_gb=1.0,
        )
        for spec in (by_id["gemma4"], by_id["qwen3"], by_id["qwen4"], by_id["gpt-oss"])
    ]
    with UnifiedModelGateway(
        gw_specs,
        host="127.0.0.1",
        port=0,
        idle_unload_sec=60.0,
        batch_executor="local",
        respect_fast_worker_quiescence=False,
        include_agx_telemetry=False,
    ) as gw:
        base = f"http://{gw.host}:{gw.port}"
        for mid, expect_tools in (("gemma4", False), ("qwen3", False), ("qwen4", True), ("gpt-oss", False)):
            req = urllib.request.Request(
                f"{base}/api/show",
                data=json.dumps({"model": mid}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                show_pl = json.loads(resp.read().decode("utf-8"))
            caps = show_pl["capabilities"]
            assert ("tools" in caps) is expect_tools, f"/api/show for {mid} returned unexpected capabilities={caps}"
            assert "completion" in caps
