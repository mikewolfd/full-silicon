"""ETL manifest and index safety, server batching and prefix tree tests."""

from __future__ import annotations

from typing import Any

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def test_etl_pipeline_llm_orig_row_idx_manifest_and_dedup(tmp_path: Path) -> None:
    from fast_shared.pipeline_llm import extract_parquet

    in_pq = tmp_path / "llm_in.parquet"

    pq.write_table(
        pa.table(
            {
                "id": [100, 101, 102, 103, 104],
                "is_ocr": [True, False, True, True, True],
                "body_text": ["   ", "ignored-non-ocr", "doc-two", "doc-three", ""],
            }
        ),
        in_pq,
    )

    seen_callable_rows: list[tuple[Any, int]] = []
    schema_a = {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]}
    schema_b = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    seq_grammars = [schema_a, schema_a, schema_b, schema_a, schema_a]

    def _per_doc_cb(row: dict[str, Any]) -> dict[str, Any]:
        seen_callable_rows.append((row["id"], row["_row_index"]))
        return seq_grammars[row["_row_index"]]

    class _IdxTestEngine:
        model_name = "test-llm-v1"

        def generate_batch(self, prompts, **kwargs):
            items = []
            for p in prompts:
                if p == "doc-two":
                    # Succeeds only after retry if invalid on pass 1
                    items.append(
                        SimpleNamespace(
                            text='{"bad": 1}',
                            parsed={"bad": 1},
                            valid_json=True,
                            valid_schema=False,
                            finish_reason="stop",
                            prompt_tokens=3,
                            completion_tokens=2,
                        )
                    )
                else:
                    items.append(
                        SimpleNamespace(
                            text='{"v":"ok"}',
                            parsed={"v": "ok"},
                            valid_json=True,
                            valid_schema=True,
                            finish_reason="stop",
                            prompt_tokens=3,
                            completion_tokens=2,
                        )
                    )
            return SimpleNamespace(items=items, stats={"valid_json_count": len(items), "valid_schema_count": 1})

    deferred: list[Any] = []
    out_dir = tmp_path / "llm_out"
    extract_parquet(
        _IdxTestEngine(),
        in_pq,
        out_dir,
        system_prompt="sys-v1",
        per_doc_grammars=_per_doc_cb,
        filter_ocr=True,
        skip_empty=True,
        defer_retries=True,
        deferred_retries=deferred,
        shard_rows=10,
    )
    assert seen_callable_rows == [(102, 2), (103, 3)]
    assert [req.row_index for req in deferred] == [2]


    seen_seq_schemas: list[Any] = []

    class _SeqCheckEngine:
        model_name = "test-llm-v1"

        def generate_batch(self, prompts, **kwargs):
            seen_seq_schemas.append(kwargs.get("json_schema"))
            items = [
                SimpleNamespace(
                    text='{"n":1}',
                    parsed={"n": 1},
                    valid_json=True,
                    valid_schema=True,
                    finish_reason="stop",
                    prompt_tokens=2,
                    completion_tokens=2,
                )
                for _ in prompts
            ]
            return SimpleNamespace(items=items, stats={"valid_json_count": len(items), "valid_schema_count": len(items)})

    extract_parquet(
        _SeqCheckEngine(),
        in_pq,
        tmp_path / "seq_out",
        system_prompt="sys-v1",
        per_doc_grammars=seq_grammars,
        filter_ocr=True,
        skip_empty=True,
        shard_rows=10,
    )

    assert seen_seq_schemas != [schema_a, schema_a]

    # Resume retry must NOT leave duplicate primary key id=102 across shards!
    class _Pass2FixEngine:
        model_name = "test-llm-v1"

        def __init__(self) -> None:
            self.seen_prompts: list[str] = []

        def generate_batch(self, prompts, **kwargs):
            self.seen_prompts.extend(prompts)
            items = [
                SimpleNamespace(
                    text='{"n":2}',
                    parsed={"n": 2},
                    valid_json=True,
                    valid_schema=True,
                    finish_reason="stop",
                    prompt_tokens=2,
                    completion_tokens=2,
                )
                for _ in prompts
            ]
            return SimpleNamespace(items=items, stats={"valid_json_count": len(items), "valid_schema_count": len(items)})

    eng2 = _Pass2FixEngine()
    extract_parquet(
        eng2,
        in_pq,
        out_dir,
        system_prompt="sys-v1",
        per_doc_grammars=_per_doc_cb,
        filter_ocr=True,
        skip_empty=True,
        resume=True,
        shard_rows=10,
    )
    assert eng2.seen_prompts == ["doc-two"]
    all_rows = pa.concat_tables([pq.read_table(p) for p in sorted(out_dir.glob("part-*.parquet"))])
    ids = all_rows.column("id").to_pylist()
    assert sorted(ids) == [102, 103] and len(ids) == 2

    # Fingerprint mismatch fails closed on resume (changed prompt or model_name).
    with pytest.raises(ValueError, match="manifest mismatch"):
        extract_parquet(
            eng2,
            in_pq,
            out_dir,
            system_prompt="sys-v2-changed",
            resume=True,
        )

    class _OtherModelEngine(_Pass2FixEngine):
        model_name = "test-llm-v2"

    with pytest.raises(ValueError, match="manifest mismatch"):
        extract_parquet(
            _OtherModelEngine(),
            in_pq,
            out_dir,
            system_prompt="sys-v1",
            resume=True,
        )

    # Corrupt .extract_manifest.json fails closed instead of silently ignoring.
    (out_dir / ".extract_manifest.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt extract resume manifest"):
        extract_parquet(eng2, in_pq, out_dir, system_prompt="sys-v1", resume=True)


def test_etl_parquet_pipeline_manifest_fingerprint_and_early_skip(tmp_path: Path) -> None:
    import numpy as np
    from fast_shared.parquet_pipeline import _load_manifest, _MANIFEST_FILENAME, embed_parquet
    from fast_shared.tokenizer import BaseFastTokenizer
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from tokenizers.processors import TemplateProcessing

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "alpha": 4, "beta": 5, "gamma": 6}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = WhitespaceSplit()
    tok_obj.post_processor = TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[("<bos>", 1), ("<eos>", 2)],
    )
    tok_json = tmp_path / "tok.json"
    tok_obj.save(str(tok_json))
    tok_wrap = BaseFastTokenizer(tok_json, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>")
    tok_wrap.name_or_path = "dummy-tok-v1"  # type: ignore[attr-defined]

    class _EmbedSpyEngine:
        dim = 4

        def __init__(self, model_name: str = "embed-v1") -> None:
            self.model_name = model_name
            self.tokenizer = tok_wrap
            self.max_length = 32
            self.encode_calls: list[int] = []

        def encode_tokens(self, tok_lists, **kwargs):
            n = len(tok_lists)
            self.encode_calls.append(n)
            return np.ones((n, 4), dtype=np.float32)

    in_pq = tmp_path / "embed_in.parquet"
    pq.write_table(
        pa.table({"id": list(range(6)), "body": ["alpha beta" for _ in range(6)]}),
        in_pq,
    )
    out_dir = tmp_path / "embed_out"
    eng1 = _EmbedSpyEngine("embed-v1")
    embed_parquet(
        eng1,
        in_pq,
        out_dir,
        batch_rows=2,
        shard_rows=2,
        dimensions=4,
        dtype="float32",
        sort_macro_window=False,
        progress_every=0,
    )

    # _load_manifest fails closed on corrupt or non-dict JSON.
    manifest_p = out_dir / _MANIFEST_FILENAME
    assert manifest_p.is_file()
    bad_p = tmp_path / "bad_manifest.json"
    bad_p.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt"):
        _load_manifest(bad_p)
    bad_p.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        _load_manifest(bad_p)

    # Corrupt output manifest fails closed during resume=True.
    saved_manifest = manifest_p.read_text(encoding="utf-8")
    manifest_p.write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt"):
        embed_parquet(eng1, in_pq, out_dir, batch_rows=2, shard_rows=2, dimensions=4, dtype="float32", resume=True, progress_every=0)
    manifest_p.write_text(saved_manifest, encoding="utf-8")

    # Deleting shard 2 with resume=True skips shards 0 & 1 BEFORE tokenizing their rows!
    (out_dir / "part-00002.parquet").unlink()
    tok_encoded_counts: list[int] = []
    orig_encode_batch = tok_wrap.encode_batch

    def _spy_encode_batch(texts, **kwargs):
        tok_encoded_counts.append(len(texts))
        return orig_encode_batch(texts, **kwargs)

    tok_wrap.encode_batch = _spy_encode_batch  # type: ignore[method-assign]
    eng2 = _EmbedSpyEngine("embed-v1")
    s_res = embed_parquet(
        eng2,
        in_pq,
        out_dir,
        batch_rows=2,
        shard_rows=2,
        dimensions=4,
        dtype="float32",
        sort_macro_window=False,
        resume=True,
        progress_every=0,
    )
    assert s_res.rows_emitted == 2
    assert sum(tok_encoded_counts) == 2
    assert eng2.encode_calls == [2]

    # Changed model_name invalidates fingerprint so all 6 rows re-encode cleanly.
    tok_encoded_counts.clear()
    eng3 = _EmbedSpyEngine("embed-v2")
    s_model_chg = embed_parquet(
        eng3,
        in_pq,
        out_dir,
        batch_rows=2,
        shard_rows=2,
        dimensions=4,
        dtype="float32",
        sort_macro_window=False,
        resume=True,
        progress_every=0,
    )
    assert s_model_chg.rows_emitted == 6 and sum(tok_encoded_counts) == 6

    # Changed input file size/mtime invalidates fingerprint cleanly.
    tok_encoded_counts.clear()
    pq.write_table(
        pa.table({"id": list(range(6)), "body": [f"alpha gamma" for _ in range(6)]}),
        in_pq,
    )
    eng4 = _EmbedSpyEngine("embed-v2")
    s_input_chg = embed_parquet(
        eng4,
        in_pq,
        out_dir,
        batch_rows=2,
        shard_rows=2,
        dimensions=4,
        dtype="float32",
        sort_macro_window=False,
        resume=True,
        progress_every=0,
    )
    assert s_input_chg.rows_emitted == 6 and sum(tok_encoded_counts) == 6


def test_server_schema_key_sse_error_and_prefix_tree_admission() -> None:
    from fast_shared.prefix_tree import (
        DEFAULT_ADMISSION_MIN_HITS,
        PrefixMatch,
        PrefixTree,
        dequantize_gdn_state_block32,
        quantize_gdn_state_block32,
    )
    from fast_shared.server import (
        ManagedHTTPServer,
        OpenAIChatAdapter,
        make_chat_handler,
        schema_cache_key,
    )

    # 1. schema_cache_key preserves llguidance property insertion order while canonicalizing schema metadata keys & whitespace.
    s_ab = {"type": "object", "additionalProperties": False, "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}}
    s_ab_reordered = {"properties": {"a": {"type": "integer"}, "b": {"type": "string"}}, "additionalProperties": False, "type": "object"}
    s_ba = {"type": "object", "additionalProperties": False, "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}}
    assert schema_cache_key(s_ab) == schema_cache_key(s_ab_reordered)
    assert schema_cache_key(s_ab) != schema_cache_key(s_ba)
    assert schema_cache_key('{"b":1,"a":2}') == '{"b":1,"a":2}'

    # 2. _send_sse + iter_chat_sse_events returns HTTP 500 JSON when first-token generation raises.
    class _StreamErrEngine:
        model_name = "dummy-sse"
        default_mode = "gpu"
        ane_available = False

        def generate_chat_stream(self, messages, **kwargs):
            last = messages[-1]["content"]
            if last == "fail-first":
                raise RuntimeError("prefill failed before token 0")
            yield {"delta": "hello ", "prompt_tokens": 2, "completion_tokens": 1}
            yield {"delta": "world", "finish_reason": "stop", "prompt_tokens": 2, "completion_tokens": 2}

    import http.client

    adapter = OpenAIChatAdapter(_StreamErrEngine(), coalesce_ms=0.0)
    with ManagedHTTPServer(make_chat_handler(adapter), host="127.0.0.1", port=0) as srv:
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"messages": [{"role": "user", "content": "fail-first"}], "stream": True}).encode(),
                headers={"Content-Type": "application/json"},
            )
            bad_resp = conn.getresponse()
            bad_status = bad_resp.status
            err_body = json.loads(bad_resp.read().decode())
        finally:
            conn.close()
        assert bad_status == 500
        assert "prefill failed before token 0" in err_body["error"]["message"]

        conn_ok = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
        try:
            conn_ok.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"messages": [{"role": "user", "content": "ok"}], "stream": True}).encode(),
                headers={"Content-Type": "application/json"},
            )
            ok_resp = conn_ok.getresponse()
            ok_status = ok_resp.status
            ok_ct = ok_resp.getheader("Content-Type", "")
            sse_text = ok_resp.read().decode("utf-8")
        finally:
            conn_ok.close()
        assert ok_status == 200
        assert "text/event-stream" in ok_ct
        assert '"role": "assistant"' in sse_text
        assert '"hello "' in sse_text
        assert "data: [DONE]" in sse_text

    # 3. PrefixTree admit_prefix(..., admission_min_hits=2) & record(..., count_for_circuit_breaker=...)
    assert DEFAULT_ADMISSION_MIN_HITS == 1
    tree = PrefixTree(chunk_tokens=4, byte_budget=4096, circuit_breaker_min_lookups=4, min_hit_rate=0.5)
    toks = [1, 2, 3, 4, 5, 6]
    assert tree.admit_prefix(toks, admission_min_hits=2) is False
    assert tree.admit_prefix(toks, admission_min_hits=2) is True
    assert tree.admit_prefix(toks, profile="off", admission_min_hits=2) is False

    empty_match = PrefixMatch(keys=(), chunks=(), snapshot=None, reused_tokens=0, replayed_tokens=4)
    for _ in range(10):
        tree.record(empty_match, restored=False, count_for_circuit_breaker=False)
    assert tree.circuit_breaker_open is False

    for _ in range(4):
        tree.record(empty_match, restored=False, count_for_circuit_breaker=True)
    assert tree.circuit_breaker_open is True
    assert callable(tree.rollback_keys)
    assert callable(quantize_gdn_state_block32) and callable(dequantize_gdn_state_block32)
