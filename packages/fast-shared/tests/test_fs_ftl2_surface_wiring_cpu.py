"""Pure-CPU verification suite for `fs-ftl2` surface wiring.

Covers:
1. All 5 user-facing Qwen3/shared `deer_early_exit` surfaces (default False, opt-in True forwarding,
   byte-identical legacy behavior when off, non-thinking/B>1/bool negative controls, unsupported-engine
   fail-closed checks):
   - `fast_qwen3.cli`
   - `fast_qwen3.server`
   - `fast_shared.server` (+ `serving_options`)
   - `fast_shared.rolling_server` (+ `idle_evict`)
   - `fast_shared.pipeline_llm`
2. All 20+ production `BudgetClosureGuard` `max_tokens` pass-through call sites via opt-in
   `budget_closure: bool = False` across:
   - `fast_qwen3.engine` (4/4 production sites + 2 wrapper delegations)
   - `fast_gemma4.engine` (5/5 production sites)
   - `fast_gpt_oss.engine` (4/4 production sites)
   - `fast_qwen4.engine` (3/3 production sites + fail-closed fenced `generate_batch`)
   - `fast_shared.pipeline_llm` (3/3 grammar helper paths)
   - `fast_shared.rolling_server` (2/2 rolling slot grammar paths)
   with strict `bool` rejection (`max_tokens=True/False`, non-bool `budget_closure`), cache isolation,
   and real `BudgetClosureGuard` / `BudgetClosureGuardedMatcher` attachment.
"""

from __future__ import annotations

from collections import OrderedDict
import functools
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Sequence

import llguidance
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_shared.grammar import (
    BudgetClosureGuardedMatcher,
    GrammarHelper,
    GrammarHelperCache,
)


class _ByteLevelTok:
    """Self-contained byte-level BPE tokenizer backed by a real `llguidance.LLTokenizer`."""

    def __init__(self) -> None:
        pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        raw = Tokenizer(BPE(vocab={piece: idx for idx, piece in enumerate(pieces)}, merges=[]))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        raw.decoder = decoders.ByteLevel()
        raw.add_special_tokens([AddedToken(piece, special=True) for piece in pieces[:3]])
        self._raw = raw
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.return_token_id = 1
        self.stop_token_ids = frozenset({1})
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)
        self.vocab_size = int(self._ltok.vocab_size)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str, **_kw: Any) -> list[int]:
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]

    def decode(self, ids: Sequence[int], **_kw: Any) -> str:
        return str(self._raw.decode([int(i) for i in ids], skip_special_tokens=True))


@pytest.fixture(scope="module")
def tok() -> _ByteLevelTok:
    return _ByteLevelTok()


def _simple_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }


def _make_item(text: str = '{"ok": true}', *, finish_reason: str = "stop", token_ids: list[int] | None = None) -> Any:
    return SimpleNamespace(
        text=text,
        reasoning=None,
        parsed={"ok": True} if text.startswith("{") else None,
        prompt_tokens=4,
        completion_tokens=len(token_ids) if token_ids is not None else 4,
        token_ids=list(token_ids) if token_ids is not None else [10, 11, 12, 1],
        valid_json=text.startswith("{"),
        valid_schema=text.startswith("{"),
        finish_reason=finish_reason,
        telemetry=None,
        repaired=False,
    )


class _Qwen3CapableMockEngine:
    """Pure-CPU mock engine matching `FastQwen3Engine`'s explicit generation kwargs."""

    model_name = "mock-qwen3-4b"
    default_enable_thinking = False
    default_mode = "auto"

    def __init__(self, *, tokenizer: Any = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.generate_calls: list[dict[str, Any]] = []
        self.tokenizer = tokenizer
        self.closed = False

    def generate(
        self,
        prompt: Any,
        *,
        system_prompt: str | None = None,
        json_schema: Any = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        deer_early_exit: bool = False,
        budget_closure: bool = False,
        **extra: Any,
    ) -> Any:
        rec = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "json_schema": json_schema,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": enable_thinking,
            "deer_early_exit": deer_early_exit,
            "budget_closure": budget_closure,
            "unordered_object_keys": unordered_object_keys,
            "extra": dict(extra),
        }
        self.generate_calls.append(rec)
        return _make_item("42")

    def generate_batch(
        self,
        prompts: Sequence[Any],
        *,
        system_prompt: str | None = None,
        json_schema: Any = None,
        per_doc_grammars: Any = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        batch_size: int | None = None,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        deer_early_exit: bool = False,
        budget_closure: bool = False,
        **_ignored_kwargs: Any,
    ) -> Any:
        rec = {
            "prompts": list(prompts),
            "n_docs": len(prompts),
            "json_schema": json_schema,
            "per_doc_grammars": per_doc_grammars,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "batch_size": batch_size,
            "enable_thinking": enable_thinking,
            "thinking_budget_tokens": thinking_budget_tokens,
            "deer_early_exit": deer_early_exit,
            "budget_closure": budget_closure,
            "unordered_object_keys": unordered_object_keys,
        }
        self.calls.append(rec)
        return SimpleNamespace(
            items=[_make_item('{"ok": true}' if json_schema else "42") for _ in prompts],
            stats={"docs": len(prompts), "decode_sec": 0.001},
        )

    def close(self) -> None:
        self.closed = True


class _StrictNonDeerEngine:
    """Engine without `deer_early_exit` or `budget_closure` in its signature (like legacy / non-Qwen3)."""

    model_name = "mock-strict"
    default_mode = "auto"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate_batch(
        self,
        prompts: Sequence[Any],
        *,
        json_schema: Any = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        enable_thinking: bool | None = None,
    ) -> Any:
        self.calls.append({"n": len(prompts), "max_tokens": max_tokens, "enable_thinking": enable_thinking})
        return SimpleNamespace(
            items=[_make_item("ok") for _ in prompts],
            stats={"docs": len(prompts)},
        )


# ---------------------------------------------------------------------------
# Part 1 — All 5 Qwen3 / Shared `deer_early_exit` Surfaces
# ---------------------------------------------------------------------------


def test_deer_surface_1_fast_qwen3_cli_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_qwen3.cli as q3_cli

    parser = q3_cli.build_parser()

    # Default False across all 5 subcommands
    assert parser.parse_args(["generate", "hi"]).deer_early_exit is False
    assert parser.parse_args(["generate", "hi"]).budget_closure is False
    assert parser.parse_args(["extract", "--input", "a.jsonl", "--output", "b.jsonl"]).deer_early_exit is False
    assert parser.parse_args(["extract", "--input", "a.jsonl", "--output", "b.jsonl"]).budget_closure is False
    assert parser.parse_args(["parquet", "--input", "a.parquet", "--output", "b.parquet"]).deer_early_exit is False
    assert parser.parse_args(["parquet", "--input", "a.parquet", "--output", "b.parquet"]).budget_closure is False
    assert parser.parse_args(["serve"]).deer_early_exit is False
    assert parser.parse_args(["serve"]).budget_closure is False
    assert parser.parse_args(["bench"]).deer_early_exit is False
    assert parser.parse_args(["bench"]).budget_closure is False

    # Opt-in True across all 5 subcommands
    assert parser.parse_args(["generate", "hi", "--enable-thinking", "--deer-early-exit", "--budget-closure"]).deer_early_exit is True
    assert parser.parse_args(["generate", "hi", "--budget-closure"]).budget_closure is True
    assert parser.parse_args(["extract", "--input", "a.jsonl", "--output", "b.jsonl", "--deer-early-exit", "--budget-closure"]).deer_early_exit is True
    assert parser.parse_args(["parquet", "--input", "a.parquet", "--output", "b.parquet", "--deer-early-exit", "--budget-closure"]).deer_early_exit is True
    assert parser.parse_args(["serve", "--deer-early-exit", "--budget-closure"]).deer_early_exit is True
    assert parser.parse_args(["bench", "--deer-early-exit", "--budget-closure"]).deer_early_exit is True

    # Forwarding in _cmd_generate: default omits kwargs (byte-identical), opt-in passes True
    seen_gen_kw: list[dict[str, Any]] = []

    class _SpyGenEngine:
        def generate(self, prompt: str, **kw: Any) -> Any:
            seen_gen_kw.append(dict(kw))
            return _make_item("42")

        def generate_batch(self, prompts: list[str], **kw: Any) -> Any:
            seen_gen_kw.append(dict(kw))
            return SimpleNamespace(items=[_make_item("42") for _ in prompts], stats={})

        model_name = "spy-qwen3"

        def close(self) -> None:
            pass

    monkeypatch.setattr(q3_cli, "_make_engine", lambda _args: _SpyGenEngine())
    assert q3_cli._cmd_generate(parser.parse_args(["generate", "solve"])) == 0
    assert "deer_early_exit" not in seen_gen_kw[-1]
    assert "budget_closure" not in seen_gen_kw[-1]

    assert q3_cli._cmd_generate(parser.parse_args(["generate", "solve", "--enable-thinking", "--deer-early-exit"])) == 0
    assert seen_gen_kw[-1]["enable_thinking"] is True
    assert seen_gen_kw[-1]["deer_early_exit"] is True
    assert "budget_closure" not in seen_gen_kw[-1]

    # Non-thinking CLI negative control: --deer-early-exit without --enable-thinking forwards enable_thinking=False
    assert q3_cli._cmd_generate(parser.parse_args(["generate", "solve", "--deer-early-exit"])) == 0
    assert seen_gen_kw[-1]["enable_thinking"] is False
    assert seen_gen_kw[-1]["deer_early_exit"] is True

    # Bench default vs opt-in
    assert q3_cli._cmd_bench(parser.parse_args(["bench", "--batch-size", "2"])) == 0
    assert "deer_early_exit" not in seen_gen_kw[-1]
    assert q3_cli._cmd_bench(parser.parse_args(["bench", "--batch-size", "2", "--deer-early-exit", "--budget-closure"])) == 0
    assert seen_gen_kw[-1]["deer_early_exit"] is True
    assert seen_gen_kw[-1]["budget_closure"] is True

    # Non-bool negative controls on programmatic Namespace calls
    bad_args = parser.parse_args(["generate", "solve"])
    bad_args.deer_early_exit = "true"
    with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
        q3_cli._cmd_generate(bad_args)

    bad_bc = parser.parse_args(["generate", "solve"])
    bad_bc.budget_closure = 1
    with pytest.raises(ValueError, match="budget_closure must be a bool"):
        q3_cli._cmd_generate(bad_bc)

    bad_mt = parser.parse_args(["generate", "solve"])
    bad_mt.max_tokens = True
    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        q3_cli._cmd_generate(bad_mt)

    # _cmd_extract & _cmd_parquet forwarding
    ext_calls: list[dict[str, Any]] = []
    pq_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(q3_cli, "extract_jsonl", lambda _e, _i, _o, **kw: ext_calls.append(kw) or {"docs": 0})
    monkeypatch.setattr(
        q3_cli,
        "extract_parquet",
        lambda _e, _i, _o, **kw: pq_calls.append(kw)
        or SimpleNamespace(
            docs_processed=0,
            valid_json=0,
            valid_schema=0,
            prompt_tokens=0,
            completion_tokens=0,
            elapsed_sec=0.0,
            docs_per_sec=0.0,
            decode_tok_s=0.0,
            output_path=tmp_path / "out.parquet",
        ),
    )
    assert q3_cli._cmd_extract(parser.parse_args(["extract", "--input", "a.jsonl", "--output", "b.jsonl"])) == 0
    assert "deer_early_exit" not in ext_calls[-1]
    assert q3_cli._cmd_extract(parser.parse_args(["extract", "--input", "a.jsonl", "--output", "b.jsonl", "--deer-early-exit", "--budget-closure"])) == 0
    assert ext_calls[-1]["deer_early_exit"] is True and ext_calls[-1]["budget_closure"] is True

    assert q3_cli._cmd_parquet(parser.parse_args(["parquet", "--input", "a.parquet", "--output", "b.parquet"])) == 0
    assert "deer_early_exit" not in pq_calls[-1]
    assert q3_cli._cmd_parquet(parser.parse_args(["parquet", "--input", "a.parquet", "--output", "b.parquet", "--deer-early-exit", "--budget-closure"])) == 0
    assert pq_calls[-1]["deer_early_exit"] is True and pq_calls[-1]["budget_closure"] is True

    # _build_serve_server standard + rolling-sse wiring
    srv_kw_seen: list[dict[str, Any]] = []

    class _SpySrv:
        def __init__(self, _eng: Any, **kw: Any) -> None:
            srv_kw_seen.append(kw)

    monkeypatch.setattr(q3_cli, "FastQwen3Server", _SpySrv)
    q3_cli._build_serve_server(parser.parse_args(["serve"]), _SpyGenEngine())
    assert "default_deer_early_exit" not in srv_kw_seen[-1]
    assert "default_budget_closure" not in srv_kw_seen[-1]

    q3_cli._build_serve_server(parser.parse_args(["serve", "--deer-early-exit", "--budget-closure"]), _SpyGenEngine())
    assert srv_kw_seen[-1]["default_deer_early_exit"] is True
    assert srv_kw_seen[-1]["default_budget_closure"] is True

    bad_srv = parser.parse_args(["serve"])
    bad_srv.deer_early_exit = 1
    with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
        q3_cli._build_serve_server(bad_srv, _SpyGenEngine())


def test_deer_surface_2_fast_qwen3_server_cpu() -> None:
    from fast_qwen3.server import FastQwen3OpenAIAdapter, FastQwen3Server, make_qwen3_handler

    eng = _Qwen3CapableMockEngine()
    adapter_default = FastQwen3OpenAIAdapter(eng, model_name="qwen3-mock")
    assert adapter_default.default_deer_early_exit is False
    assert adapter_default.default_budget_closure is False
    assert adapter_default.health_info(include_agx=False)["default_deer_early_exit"] is False

    # Default False: omitted request -> deer_early_exit stays False
    st, _, _ = adapter_default.handle_chat_completion(
        {"messages": [{"role": "user", "content": "2+2?"}], "enable_thinking": True}
    )
    assert st == 200
    assert eng.calls[-1]["deer_early_exit"] is False

    # Per-request opt-in True (top-level & extra_body)
    st, _, _ = adapter_default.handle_chat_completion(
        {"messages": [{"role": "user", "content": "2+2?"}], "enable_thinking": True, "deer_early_exit": True}
    )
    assert st == 200
    assert eng.calls[-1]["deer_early_exit"] is True

    st, _, _ = adapter_default.handle_chat_completion(
        {
            "messages": [{"role": "user", "content": "2+2?"}],
            "enable_thinking": True,
            "extra_body": {"deer_early_exit": True},
        }
    )
    assert st == 200
    assert eng.calls[-1]["deer_early_exit"] is True

    # Streaming buffered SSE on FastQwen3OpenAIAdapter also forwards deer_early_exit=True
    st_s, events, is_sse = adapter_default.handle_chat_completion(
        {
            "messages": [{"role": "user", "content": "2+2?"}],
            "enable_thinking": True,
            "deer_early_exit": True,
            "stream": True,
        }
    )
    assert st_s == 200 and is_sse is True
    assert list(events)
    assert eng.calls[-1]["deer_early_exit"] is True

    # Server-level default_deer_early_exit=True + per-request False override
    adapter_on = FastQwen3OpenAIAdapter(eng, model_name="qwen3-mock", default_deer_early_exit=True, default_budget_closure=True)
    assert adapter_on.health_info(include_agx=False)["default_deer_early_exit"] is True
    assert adapter_on.health_info(include_agx=False)["default_budget_closure"] is True
    st_def_on, _, _ = adapter_on.handle_chat_completion(
        {"messages": [{"role": "user", "content": "2+2?"}], "enable_thinking": True}
    )
    assert st_def_on == 200
    assert eng.calls[-1]["deer_early_exit"] is True
    st_override, _, _ = adapter_on.handle_chat_completion(
        {"messages": [{"role": "user", "content": "2+2?"}], "enable_thinking": True, "deer_early_exit": False}
    )
    assert st_override == 200
    assert eng.calls[-1]["deer_early_exit"] is False

    # B>1 negative control via /v1/completions with prompt list
    st_b2, _, _ = adapter_default.handle_completion(
        {"prompt": ["q1", "q2"], "enable_thinking": True, "deer_early_exit": True}
    )
    assert st_b2 == 200
    assert eng.calls[-1]["n_docs"] == 2
    assert eng.calls[-1]["deer_early_exit"] is True

    # Non-bool negative controls & conflict detection
    for bad in (1, 0, "true", "false", [], {}):
        st_bad, err_bad, _ = adapter_default.handle_chat_completion(
            {"messages": [{"role": "user", "content": "hi"}], "deer_early_exit": bad}
        )
        assert st_bad == 400 and "boolean" in err_bad["error"]["message"]
        with pytest.raises(ValueError, match="default_deer_early_exit must be a boolean"):
            FastQwen3OpenAIAdapter(eng, default_deer_early_exit=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="default_budget_closure must be a boolean"):
            FastQwen3OpenAIAdapter(eng, default_budget_closure=bad)  # type: ignore[arg-type]

    st_conf, err_conf, _ = adapter_default.handle_chat_completion(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "deer_early_exit": True,
            "extra_body": {"deer_early_exit": False},
        }
    )
    assert st_conf == 400 and "Conflicting deer_early_exit" in err_conf["error"]["message"]

    # make_qwen3_handler & FastQwen3Server constructor pass-through
    handler_cls = make_qwen3_handler(eng, default_deer_early_exit=True, default_budget_closure=True)
    assert handler_cls is not None
    with FastQwen3Server(eng, host="127.0.0.1", port=0, default_deer_early_exit=True, default_budget_closure=True) as srv:
        assert srv.adapter.default_deer_early_exit is True
        assert srv.adapter.default_budget_closure is True


def test_deer_surface_3_fast_shared_server_and_microbatcher_cpu() -> None:
    from fast_shared.server import (
        ChatMicroBatcher,
        OpenAIChatAdapter,
        _gen_kwargs,
        extract_budget_closure,
        extract_deer_early_exit,
    )
    from fast_shared.serving_options import check_requirements, checked_kwargs, settings

    schema = _simple_schema()

    # 1. Extraction, conflict, and strict bool validation
    assert extract_deer_early_exit({"messages": []}) is None
    assert extract_deer_early_exit({"deer_early_exit": False}) is False
    assert extract_deer_early_exit({"deer_early_exit": True}) is True
    assert extract_deer_early_exit({"extra_body": {"deer_early_exit": True}}) is True
    assert extract_budget_closure({"messages": []}) is None
    assert extract_budget_closure({"budget_closure": True}) is True
    assert extract_budget_closure({"extra_body": {"budget_closure": True}}) is True
    assert extract_budget_closure(
        {"response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema, "budget_closure": True}}}
    ) is True

    for bad in (1, 0, "true", "false", [], {}):
        with pytest.raises(ValueError, match="must be a boolean"):
            extract_deer_early_exit({"deer_early_exit": bad})
        with pytest.raises(ValueError, match="must be a boolean"):
            extract_deer_early_exit({"extra_body": {"deer_early_exit": bad}})
        with pytest.raises(ValueError, match="must be a boolean"):
            extract_budget_closure({"budget_closure": bad})
        with pytest.raises(ValueError, match="must be a boolean"):
            extract_budget_closure({"response_format": {"type": "json_object", "budget_closure": bad}})

    with pytest.raises(ValueError, match="Conflicting deer_early_exit"):
        extract_deer_early_exit({"deer_early_exit": True, "extra_body": {"deer_early_exit": False}})
    with pytest.raises(ValueError, match="Conflicting budget_closure"):
        extract_budget_closure({"budget_closure": False, "extra_body": {"budget_closure": True}})

    # serving_options check_requirements & settings
    for bad in (1, "true"):
        with pytest.raises(ValueError, match="deer_early_exit must be boolean"):
            check_requirements({"deer_early_exit": bad})
        with pytest.raises(ValueError, match="budget_closure must be boolean"):
            check_requirements({"budget_closure": bad})
    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        check_requirements({"max_tokens": True})
    assert settings({"deer_early_exit": True, "budget_closure": True}) == {
        "deer_early_exit": True,
        "budget_closure": True,
    }

    # _gen_kwargs omits keys when off (byte-identical default)
    kw_def = _gen_kwargs({"messages": [{"role": "user", "content": "hi"}]})
    assert "deer_early_exit" not in kw_def
    assert "budget_closure" not in kw_def

    # 2. Micro-batcher coalescing key isolation & selective anti-coalescing for DEER-active requests (P1 #2)
    eng = _Qwen3CapableMockEngine()
    mb = ChatMicroBatcher(eng, coalesce_ms=100.0, max_batch_size=2)
    base_kw = dict(json_schema=None, max_tokens=32, temperature=0.0, top_p=1.0, seed=42, enable_thinking=True)
    e_omit = mb._build_entry([[{"role": "user", "content": "a"}]], kind="chat", **base_kw)
    e_false = mb._build_entry([[{"role": "user", "content": "b"}]], kind="chat", deer_early_exit=False, **base_kw)
    e_true = mb._build_entry([[{"role": "user", "content": "c"}]], kind="chat", deer_early_exit=True, **base_kw)
    e_bc_off = mb._build_entry([[{"role": "user", "content": "d"}]], kind="chat", budget_closure=False, **base_kw)
    e_bc_on = mb._build_entry([[{"role": "user", "content": "e"}]], kind="chat", budget_closure=True, **base_kw)
    assert e_omit.key == e_false.key == e_bc_off.key
    assert e_true.key != e_false.key
    assert e_bc_on.key != e_bc_off.key
    assert e_true.kwargs["deer_early_exit"] is True
    assert e_bc_on.kwargs["budget_closure"] is True

    with pytest.raises(ValueError, match="max_tokens"):
        mb._build_entry([[{"role": "user", "content": "x"}]], kind="chat", json_schema=None, max_tokens=True, temperature=0.0, top_p=1.0, seed=42)  # type: ignore[arg-type]

    # Direct ChatMicroBatcher: DEER-active thinking (no schema) stays B=1 ([1, 1]),
    # while explicit deer_early_exit=True on non-thinking OR JSON-schema still coalesces to B=2!
    batch_sizes_seen: list[int] = []
    orig_gen_batch = eng.generate_batch

    @functools.wraps(orig_gen_batch)
    def _recording_gen_batch(prompts: Sequence[Any], **kw: Any) -> Any:
        batch_sizes_seen.append(len(prompts))
        time.sleep(0.01)
        return orig_gen_batch(prompts, **kw)

    eng.generate_batch = _recording_gen_batch  # type: ignore[method-assign]

    def _run_concurrent_mb(submit_kw: dict[str, Any]) -> list[int]:
        batch_sizes_seen.clear()
        barrier = threading.Barrier(2)
        errs: list[BaseException] = []

        def _worker(idx: int) -> None:
            try:
                barrier.wait(timeout=2.0)
                mb.submit([{"role": "user", "content": f"q{idx}"}], **submit_kw)
            except BaseException as exc:
                errs.append(exc)

        ts = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
        assert errs == []
        return list(batch_sizes_seen)

    assert _run_concurrent_mb({**base_kw, "deer_early_exit": True}) == [1, 1]
    assert _run_concurrent_mb({**base_kw, "enable_thinking": False, "deer_early_exit": True}) == [2]
    assert _run_concurrent_mb({**base_kw, "json_schema": schema, "deer_early_exit": True}) == [2]

    # OpenAIChatAdapter(default_deer_early_exit=True, coalesce_ms=100.0):
    # non-thinking and JSON-schema requests MUST NOT get deer_early_exit=True injected and MUST coalesce to B=2,
    # while concurrent thinking requests stay B=1 ([1, 1]).
    eng_coal = _Qwen3CapableMockEngine()
    coal_sizes: list[int] = []
    coal_deer_flags: list[bool] = []
    orig_coal_gb = eng_coal.generate_batch

    @functools.wraps(orig_coal_gb)
    def _recording_coal_gb(prompts: Sequence[Any], **kw: Any) -> Any:
        coal_sizes.append(len(prompts))
        coal_deer_flags.append(bool(kw.get("deer_early_exit", False)))
        time.sleep(0.01)
        return orig_coal_gb(prompts, **kw)

    eng_coal.generate_batch = _recording_coal_gb  # type: ignore[method-assign]
    adapter_coal = OpenAIChatAdapter(
        eng_coal,
        model_name="qwen3-coal",
        default_deer_early_exit=True,
        coalesce_ms=100.0,
        max_batch_size=2,
    )

    def _run_concurrent_adapter(req_body: dict[str, Any]) -> tuple[list[int], list[bool]]:
        coal_sizes.clear()
        coal_deer_flags.clear()
        barrier = threading.Barrier(2)
        errs: list[BaseException] = []

        def _worker(idx: int) -> None:
            try:
                body = dict(req_body)
                body["messages"] = [{"role": "user", "content": f"req-{idx}"}]
                barrier.wait(timeout=2.0)
                st, _, _ = adapter_coal.handle_chat_completion(body)
                assert st == 200
            except BaseException as exc:
                errs.append(exc)

        ts = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
        assert errs == []
        return list(coal_sizes), list(coal_deer_flags)

    # Non-thinking (omitted enable_thinking on default_enable_thinking=False engine, and explicit False) -> B=2, deer=False
    assert _run_concurrent_adapter({"max_tokens": 16}) == ([2], [False])
    assert _run_concurrent_adapter({"max_tokens": 16, "enable_thinking": False}) == ([2], [False])
    # JSON-schema (even with enable_thinking=True) -> B=2, deer=False
    assert _run_concurrent_adapter(
        {
            "max_tokens": 16,
            "enable_thinking": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
        }
    ) == ([2], [False])
    # Concurrent thinking requests without schema -> B=1 ([1, 1]), deer=True
    assert _run_concurrent_adapter({"max_tokens": 16, "enable_thinking": True}) == ([1, 1], [True, True])
    # Engine with default_enable_thinking=True + omitted enable_thinking -> B=1 ([1, 1]), deer=True; explicit False -> B=2
    eng_coal.default_enable_thinking = True  # type: ignore[attr-defined]
    assert _run_concurrent_adapter({"max_tokens": 16}) == ([1, 1], [True, True])
    assert _run_concurrent_adapter({"max_tokens": 16, "enable_thinking": False}) == ([2], [False])
    eng_coal.default_enable_thinking = False  # type: ignore[attr-defined]

    # P2 nit: dispatch_chat_completion & dispatch_completion reject non-bool engine defaults (no bool() coercion)
    from fast_shared.server import dispatch_chat_completion, dispatch_completion

    bad_default_eng = _Qwen3CapableMockEngine()
    bad_default_eng.default_deer_early_exit = "yes"  # type: ignore[attr-defined]
    st_bd, err_bd, _ = dispatch_chat_completion(
        bad_default_eng,
        {"messages": [{"role": "user", "content": "hi"}]},
    )
    assert st_bd == 400 and "default_deer_early_exit" in err_bd["error"]["message"]
    with pytest.raises(ValueError, match="default_deer_early_exit"):
        dispatch_completion(bad_default_eng, {"prompt": "hi"})
    bad_default_eng.default_deer_early_exit = False  # type: ignore[attr-defined]
    bad_default_eng.default_budget_closure = 1  # type: ignore[attr-defined]
    st_bc_bd, err_bc_bd, _ = dispatch_chat_completion(
        bad_default_eng,
        {"messages": [{"role": "user", "content": "hi"}]},
    )
    assert st_bc_bd == 400 and "default_budget_closure" in err_bc_bd["error"]["message"]
    with pytest.raises(ValueError, match="default_budget_closure"):
        dispatch_completion(bad_default_eng, {"prompt": "hi"})

    # 3. Strict / non-Qwen3 engine rejects deer_early_exit=True & budget_closure=True, allows False/omitted
    strict_adapter = OpenAIChatAdapter(_StrictNonDeerEngine(), model_name="strict-mock")
    st_ok, _, _ = strict_adapter.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "deer_early_exit": False, "budget_closure": False}
    )
    assert st_ok == 200
    st_rej_d, err_rej_d, _ = strict_adapter.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "deer_early_exit": True}
    )
    assert st_rej_d == 400 and "deer_early_exit" in err_rej_d["error"]["message"]
    st_rej_b, err_rej_b, _ = strict_adapter.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "json_schema": schema, "budget_closure": True}
    )
    assert st_rej_b == 400 and "budget_closure" in err_rej_b["error"]["message"]

    # 4. _DelegatingEngine proxy preserves deer_early_exit/budget_closure in _requested_options
    class _DelegatingProxy:
        _delegates_generation = True

        def generate_batch(self, prompts: Sequence[Any], **kw: Any) -> Any:
            return SimpleNamespace(items=[_make_item() for _ in prompts], stats={})

    proxy = _DelegatingProxy()
    ck_on = checked_kwargs(proxy.generate_batch, {"max_tokens": 16, "deer_early_exit": True, "budget_closure": True})
    assert "deer_early_exit" in ck_on["_requested_options"]
    assert "budget_closure" in ck_on["_requested_options"]


def test_deer_surface_4_fast_shared_rolling_server_cpu() -> None:
    from fast_shared.rolling_server import (
        ContinuousStreamingDispatcher,
        Gemma4RollingSlotBackend,
        GptOssRollingSlotBackend,
        PreparedStreamRequest,
        Qwen3RollingSlotBackend,
        Qwen4RollingSlotBackend,
        RollingOpenAIChatAdapter,
        SlotStepOutput,
        StreamingGeneratorSlotBackend,
        _SubprocessStreamDispatcher,
    )

    # 1. Qwen3RollingSlotBackend + ContinuousStreamingDispatcher:
    #    - stream=False forwards deer_early_exit=True via ChatMicroBatcher
    #    - stream=True + enable_thinking=True + deer_early_exit=True routes through SALT-admitted generate_batch
    #    - stream=True + enable_thinking=False + deer_early_exit=True stays on slot streaming (0 DEER probes)
    eng_q3 = _Qwen3CapableMockEngine()
    eng_q3.model = SimpleNamespace(vocab_n=32)
    eng_q3.tokenizer = SimpleNamespace(stop_token_ids=frozenset({1}), bos_token_id=2, encode_chat=lambda *a, **k: [2, 3])
    slot_prefills: list[int] = []

    class _MockQwen3SlotBackend(Qwen3RollingSlotBackend):
        def __init__(self, engine: Any) -> None:
            self.engine = engine
            self.model = engine.model
            self.tokenizer = engine.tokenizer
            self.max_slots = 2
            self._cap = 256
            self._gdn_state_mode = "fp32"
            self._use_placement_sparse = False
            self._sparse_kv_budget_bytes = None
            self._use_prefix_tree = False
            self._tok_lock = threading.Lock()
            self._cache = None
            self._slots = {}
            self._stop_token_ids = frozenset({1})
            self._bos_id = 2
            self.prefix_hits_total = 0
            self.prefix_misses_total = 0
            self.prefix_reused_tokens_total = 0
            self.prefix_inserted_chunks_total = 0

        def prefill_slots(self, slot_requests: Sequence[tuple[int, PreparedStreamRequest]]) -> dict[int, SlotStepOutput]:
            out: dict[int, SlotStepOutput] = {}
            for sid, req in slot_requests:
                slot_prefills.append(sid)
                out[sid] = SlotStepOutput(delta_text="slot-ok", done=True, finish_reason="stop", prompt_tokens=len(req.prompt_ids), completion_tokens=1)
            return out

        def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
            return {}

        def release_slot(self, slot_id: int) -> None:
            return None

        def reset_cache(self) -> None:
            return None

    q3_be = _MockQwen3SlotBackend(eng_q3)
    adapter = RollingOpenAIChatAdapter(
        eng_q3,
        backend=q3_be,
        model_name="qwen3-rolling-mock",
        max_concurrent_streams=2,
        memory_guard=None,
        default_whitespace_flexible=None,
    )
    try:
        # stream=False default -> False; opt-in -> True
        st_off, _, _ = adapter.handle_chat_completion(
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True}
        )
        assert st_off == 200 and eng_q3.calls[-1]["deer_early_exit"] is False

        st_on, _, _ = adapter.handle_chat_completion(
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True, "deer_early_exit": True}
        )
        assert st_on == 200 and eng_q3.calls[-1]["deer_early_exit"] is True

        # stream=True + enable_thinking=True + deer_early_exit=True -> SALT-admitted generate_batch
        n_before = len(eng_q3.calls)
        st_s_on, ev_s_on, is_sse = adapter.handle_chat_completion(
            {
                "messages": [{"role": "user", "content": "solve"}],
                "enable_thinking": True,
                "deer_early_exit": True,
                "stream": True,
            }
        )
        assert st_s_on == 200 and is_sse is True
        chunks = list(ev_s_on)
        assert chunks
        assert len(eng_q3.calls) == n_before + 1
        assert eng_q3.calls[-1]["deer_early_exit"] is True
        assert eng_q3.calls[-1]["enable_thinking"] is True
        assert slot_prefills == []

        # stream=True + non-thinking negative control -> stays on Qwen3RollingSlotBackend (0 DEER generate_batch calls)
        n_before_nt = len(eng_q3.calls)
        st_s_nt, ev_s_nt, is_sse_nt = adapter.handle_chat_completion(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "enable_thinking": False,
                "deer_early_exit": True,
                "stream": True,
            }
        )
        assert st_s_nt == 200 and is_sse_nt is True
        assert list(ev_s_nt)
        assert len(eng_q3.calls) == n_before_nt
        assert len(slot_prefills) == 1

        # stream=True + json_schema + deer_early_exit=True -> rejected cleanly (HTTP 400)
        with pytest.raises(ValueError, match="does not support json_schema"):
            list(
                adapter.dispatcher.stream_chat(
                    [{"role": "user", "content": "hi"}],
                    enable_thinking=True,
                    deer_early_exit=True,
                    json_schema=_simple_schema(),
                )
            )

        # Direct dispatcher stream_chat + tools + deer_early_exit=True -> rejected (never silently dropped)
        with pytest.raises(ValueError, match="does not support tools"):
            list(
                adapter.dispatcher.stream_chat(
                    [{"role": "user", "content": "hi"}],
                    enable_thinking=True,
                    deer_early_exit=True,
                    tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                )
            )

        # Non-bool negative controls
        for bad in (1, "true"):
            with pytest.raises(ValueError, match="must be a boolean"):
                adapter.dispatcher.stream_chat([{"role": "user", "content": "hi"}], deer_early_exit=bad)
            with pytest.raises(ValueError, match="must be a boolean"):
                adapter.dispatcher.stream_chat([{"role": "user", "content": "hi"}], budget_closure=bad)
        with pytest.raises(ValueError, match="max_tokens"):
            adapter.dispatcher.stream_chat([{"role": "user", "content": "hi"}], max_tokens=True)  # type: ignore[arg-type]
    finally:
        adapter.close()

    # 2. Non-Qwen3 slot backends reject deer_early_exit=True cleanly
    for backend_cls in (Gemma4RollingSlotBackend, GptOssRollingSlotBackend, Qwen4RollingSlotBackend):
        be = backend_cls.__new__(backend_cls)
        be.engine = SimpleNamespace()
        be._tok_lock = threading.Lock()
        be._bos_id = 2
        with pytest.raises(ValueError, match="does not support deer_early_exit"):
            be.prepare_request(
                [{"role": "user", "content": "hi"}],
                max_tokens=16,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                kwargs={"deer_early_exit": True},
            )
        with pytest.raises(ValueError, match="max_tokens"):
            be.prepare_request(
                [{"role": "user", "content": "hi"}],
                max_tokens=True,  # type: ignore[arg-type]
                temperature=0.0,
                top_p=1.0,
                seed=42,
                kwargs={},
            )

    # 3. StreamingGeneratorSlotBackend + _SubprocessStreamDispatcher validation & forwarding
    class _DeerStreamEng:
        def generate_chat_stream(
            self,
            messages: Any,
            *,
            max_tokens: int = 16,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int = 42,
            deer_early_exit: bool = False,
            budget_closure: bool = False,
        ):
            yield {"content": "ok", "finish_reason": "stop"}

    sg_ok = StreamingGeneratorSlotBackend(_DeerStreamEng(), max_slots=1)
    prep_sg = sg_ok.prepare_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=16,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        kwargs={"deer_early_exit": True, "budget_closure": True},
    )
    assert prep_sg.extra["call_kwargs"]["deer_early_exit"] is True
    assert prep_sg.extra["call_kwargs"]["budget_closure"] is True

    class _StrictStreamEng:
        def generate_chat_stream(self, messages: Any, *, max_tokens: int = 16, temperature: float = 0.0, top_p: float = 1.0, seed: int = 42):
            yield {"content": "ok", "finish_reason": "stop"}

    sg_strict = StreamingGeneratorSlotBackend(_StrictStreamEng(), max_slots=1)
    with pytest.raises(ValueError, match="deer_early_exit"):
        sg_strict.prepare_request(
            [{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            kwargs={"deer_early_exit": True},
        )
    with pytest.raises(ValueError, match="budget_closure"):
        sg_strict.prepare_request(
            [{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            kwargs={"budget_closure": True},
        )

    sub_disp = _SubprocessStreamDispatcher(_DeerStreamEng(), max_concurrent_streams=1, memory_guard=None)
    with pytest.raises(ValueError, match="must be a boolean"):
        sub_disp.stream_chat([{"role": "user", "content": "hi"}], deer_early_exit="yes")
    with pytest.raises(ValueError, match="max_tokens"):
        sub_disp.stream_chat([{"role": "user", "content": "hi"}], max_tokens=True)
    # P2 nit: explicit max_tokens=None must not fail validation in _SubprocessStreamDispatcher
    sub_none_chunks = list(sub_disp.stream_chat([{"role": "user", "content": "hi"}], max_tokens=None))
    assert any(c.get("content") == "ok" for c in sub_none_chunks)
    sub_disp.close()


def test_deer_surface_5_pipeline_llm_cpu(tmp_path: Path) -> None:
    from fast_shared.pipeline_llm import (
        ExtractRetryRequest,
        extract_jsonl,
        extract_parquet,
        run_deferred_retries,
    )

    # 1. extract_jsonl: default False omits deer_early_exit; opt-in True forwards it & handles retries cleanly
    in_jsonl = tmp_path / "in.jsonl"
    in_jsonl.write_text('{"text": "solve 1+1"}\n', encoding="utf-8")

    eng = _Qwen3CapableMockEngine()
    extract_jsonl(
        eng,
        in_jsonl,
        tmp_path / "out_off.jsonl",
        system_prompt="Be concise.",
        max_tokens=32,
        batch_size=1,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    assert eng.calls[-1]["deer_early_exit"] is False

    extract_jsonl(
        eng,
        in_jsonl,
        tmp_path / "out_on.jsonl",
        system_prompt="Be concise.",
        max_tokens=32,
        batch_size=1,
        enable_thinking=True,
        deer_early_exit=True,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    assert eng.calls[-1]["deer_early_exit"] is True
    assert eng.calls[-1]["enable_thinking"] is True

    # 2. extract_parquet: default False leaves manifest fingerprint identical; opt-in True records & forwards + retries
    in_pq = tmp_path / "in.parquet"
    pq.write_table(pa.table({"id": [1], "text": ["solve 2+2"]}), in_pq)
    out_dir_off = tmp_path / "pq_off"
    out_dir_on = tmp_path / "pq_on"

    extract_parquet(
        eng,
        in_pq,
        out_dir_off,
        system_prompt="Be concise.",
        max_tokens=32,
        gpu_batch_size=1,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    man_off = json.loads((out_dir_off / ".extract_manifest.json").read_text(encoding="utf-8"))
    assert "deer_early_exit" not in man_off["fingerprint"]
    assert "budget_closure" not in man_off["fingerprint"]

    extract_parquet(
        eng,
        in_pq,
        out_dir_on,
        system_prompt="Be concise.",
        max_tokens=32,
        gpu_batch_size=1,
        enable_thinking=True,
        deer_early_exit=True,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    man_on = json.loads((out_dir_on / ".extract_manifest.json").read_text(encoding="utf-8"))
    assert man_on["fingerprint"]["deer_early_exit"] is True
    assert eng.calls[-1]["deer_early_exit"] is True

    # Resume mismatch if deer_early_exit toggled on existing sharded output
    with pytest.raises(ValueError, match="Extract resume manifest mismatch"):
        extract_parquet(
            eng,
            in_pq,
            out_dir_on,
            system_prompt="Be concise.",
            max_tokens=32,
            gpu_batch_size=1,
            resume=True,
            deer_early_exit=False,
            use_wired_limit=False,
            memory_governor=False,
            emit_extractconf=False,
        )

    # 3. run_deferred_retries forwarding & validation
    req = ExtractRetryRequest(
        row_index=0,
        prompt="solve",
        system_prompt="Be concise.",
        json_schema=None,
        json_schema_dict=None,
        max_tokens=16,
        attempt=1,
        finish_reason="length",
        valid_json=True,
        valid_schema=True,
        extractconf_risk=0.0,
        response_text="",
    )
    run_deferred_retries(
        eng,
        [req],
        retry_max_tokens=32,
        b_slots=1,
        enable_thinking=True,
        deer_early_exit=True,
        emit_extractconf=False,
    )
    assert eng.calls[-1]["deer_early_exit"] is True

    # 4. Negative controls: non-bool deer_early_exit, bool max_tokens, unsupported engine
    for bad in (1, "true"):
        with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
            extract_jsonl(eng, in_jsonl, tmp_path / "x.jsonl", system_prompt="s", deer_early_exit=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
            extract_parquet(eng, in_pq, tmp_path / "x_pq", system_prompt="s", deer_early_exit=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
            run_deferred_retries(eng, [], deer_early_exit=bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        extract_jsonl(eng, in_jsonl, tmp_path / "x.jsonl", system_prompt="s", max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        extract_parquet(eng, in_pq, tmp_path / "x_pq", system_prompt="s", max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="retry_max_tokens must be an integer"):
        run_deferred_retries(eng, [], retry_max_tokens=True)  # type: ignore[arg-type]

    strict_eng = _StrictNonDeerEngine()
    with pytest.raises(ValueError, match="Pipeline engine does not support deer_early_exit"):
        extract_jsonl(strict_eng, in_jsonl, tmp_path / "x.jsonl", system_prompt="s", deer_early_exit=True)
    with pytest.raises(ValueError, match="Pipeline engine does not support deer_early_exit"):
        extract_parquet(strict_eng, in_pq, tmp_path / "x_pq", system_prompt="s", deer_early_exit=True)
    with pytest.raises(ValueError, match="Pipeline engine does not support deer_early_exit"):
        run_deferred_retries(strict_eng, [req], deer_early_exit=True)

    # P1 #1: max_tokens=False must NEVER bypass via `or 0` in fallback helpers or ExtractRetryRequest
    from fast_shared.pipeline_llm import (
        _generate_batch_with_schema_fallback,
        _generate_multimodal_batch_with_schema_fallback,
    )

    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        _generate_batch_with_schema_fallback(
            eng,
            ["p1"],
            entry_schemas=[None],
            fallback_schema=None,
            base_gen_kw={"max_tokens": False},
            accepts_per_doc=False,
            eff_b_slots=1,
        )

    class _MMMockEng:
        def generate_multimodal_batch(self, prompts: Sequence[Any], images_list: Any, **kw: Any) -> Any:
            return SimpleNamespace(items=[_make_item("ok") for _ in prompts], stats={})

    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        _generate_multimodal_batch_with_schema_fallback(
            _MMMockEng(),
            ["p1"],
            [[b"img"]],
            entry_schemas=[None],
            fallback_schema=None,
            max_soft_tokens=256,
            base_gen_kw={"max_tokens": False},
            eff_b_slots=1,
        )

    for bad_req_mt in (True, False):
        bad_req = ExtractRetryRequest(
            row_index=0,
            prompt="solve",
            system_prompt="s",
            json_schema=None,
            json_schema_dict=None,
            max_tokens=bad_req_mt,  # type: ignore[arg-type]
            attempt=1,
            finish_reason="length",
            valid_json=True,
            valid_schema=True,
            extractconf_risk=0.0,
            response_text="",
        )
        with pytest.raises(ValueError, match="max_tokens must be an integer"):
            run_deferred_retries(eng, [bad_req], retry_max_tokens=None, b_slots=1, emit_extractconf=False)
        with pytest.raises(ValueError, match="max_tokens must be an integer"):
            run_deferred_retries(eng, [bad_req], retry_max_tokens=32, b_slots=1, emit_extractconf=False)

    # P1 #3: Plain **kwargs engine MUST fail closed (aligned with server.py:3095) unless declared
    class _PlainKwargsEngine:
        model_name = "plain-kwargs"
        default_mode = "gpu"

        def generate_batch(self, prompts: Sequence[Any], **kwargs: Any) -> Any:
            return SimpleNamespace(items=[_make_item("ok") for _ in prompts], stats={})

    plain_kw_eng = _PlainKwargsEngine()
    for opt_kw, opt_name in (({"deer_early_exit": True}, "deer_early_exit"), ({"budget_closure": True}, "budget_closure")):
        with pytest.raises(ValueError, match=f"Pipeline engine does not support {opt_name}"):
            extract_jsonl(plain_kw_eng, in_jsonl, tmp_path / f"pk_{opt_name}.jsonl", system_prompt="s", **opt_kw)
        with pytest.raises(ValueError, match=f"Pipeline engine does not support {opt_name}"):
            extract_parquet(plain_kw_eng, in_pq, tmp_path / f"pk_{opt_name}_pq", system_prompt="s", **opt_kw)
        with pytest.raises(ValueError, match=f"Pipeline engine does not support {opt_name}"):
            run_deferred_retries(plain_kw_eng, [req], **opt_kw)

    # Declaring supported_generation_options unlocks **kwargs engines cleanly
    plain_kw_eng.supported_generation_options = ("deer_early_exit", "budget_closure")  # type: ignore[attr-defined]
    extract_jsonl(
        plain_kw_eng,
        in_jsonl,
        tmp_path / "pk_supported.jsonl",
        system_prompt="s",
        deer_early_exit=True,
        budget_closure=True,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )

    # P1 #3: Rolling engine without generate_batch(budget_closure=...) MUST fail closed when use_rolling=False
    # or when forced onto generate_batch by thinking / multimodal, and plain **kwargs get_grammar MUST fail closed!
    class _RollingNoBatchBudgetEngine:
        model_name = "roll-only-bc"
        default_mode = "gpu"

        def encode_prompts(self, prompts: Sequence[str], **_kw: Any) -> list[list[int]]:
            return [[2, 3] for _ in prompts]

        def get_grammar(self, spec: Any, *, whitespace_flexible: bool | None = None, max_tokens: int | None = None) -> Any:
            return SimpleNamespace(upfront_ff=[])

        def run_rolling(self, *, suf_ids_list: list[list[int]], **_kw: Any) -> dict[str, Any]:
            return {
                "gen_toks": [[] for _ in suf_ids_list],
                "valid_schemas": [True for _ in suf_ids_list],
                "finish_reasons": ["stop" for _ in suf_ids_list],
                "decode_sec": 0.001,
            }

        def generate_batch(self, prompts: Sequence[Any], *, max_tokens: int = 32, json_schema: Any = None) -> Any:
            return SimpleNamespace(items=[_make_item("ok") for _ in prompts], stats={})

    roll_no_gb = _RollingNoBatchBudgetEngine()
    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        extract_jsonl(roll_no_gb, in_jsonl, tmp_path / "r_off.jsonl", system_prompt="s", use_rolling=False, budget_closure=True)
    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        extract_parquet(roll_no_gb, in_pq, tmp_path / "r_off_pq", system_prompt="s", use_rolling=False, budget_closure=True)
    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        run_deferred_retries(roll_no_gb, [req], use_rolling=False, budget_closure=True)
    # Forced onto generate_batch by enable_thinking=True (no schema) in auto mode -> must fail closed!
    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        extract_jsonl(
            roll_no_gb,
            in_jsonl,
            tmp_path / "r_think.jsonl",
            system_prompt="s",
            use_rolling="auto",
            enable_thinking=True,
            budget_closure=True,
        )
    # Multimodal (image_key / image_col / req.images) -> must fail closed!
    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        extract_jsonl(
            roll_no_gb,
            in_jsonl,
            tmp_path / "r_mm.jsonl",
            system_prompt="s",
            image_key="img",
            use_rolling=True,
            budget_closure=True,
        )
    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        extract_parquet(
            roll_no_gb,
            in_pq,
            tmp_path / "r_mm_pq",
            system_prompt="s",
            image_col="img",
            use_rolling=True,
            budget_closure=True,
        )
    mm_req = ExtractRetryRequest(
        row_index=0,
        prompt="describe",
        system_prompt="s",
        json_schema=None,
        json_schema_dict=None,
        max_tokens=16,
        attempt=1,
        finish_reason="length",
        valid_json=True,
        valid_schema=True,
        extractconf_risk=0.0,
        response_text="",
        images=["dummy.png"],
    )
    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        run_deferred_retries(roll_no_gb, [mm_req], use_rolling=True, budget_closure=True)

    # Rolling engine with plain **kwargs get_grammar (no supported_generation_options) MUST fail closed!
    class _RollingPlainKwargsGrammarEngine(_RollingNoBatchBudgetEngine):
        def get_grammar(self, spec: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(upfront_ff=[])

    with pytest.raises(ValueError, match="Pipeline engine does not support budget_closure"):
        extract_jsonl(
            _RollingPlainKwargsGrammarEngine(),
            in_jsonl,
            tmp_path / "r_pkw.jsonl",
            system_prompt="s",
            use_rolling=True,
            budget_closure=True,
        )


def test_deer_end_to_end_real_engine_b1_non_thinking_and_b_gt_1_through_surfaces_cpu(
    tmp_path: Path,
) -> None:
    """Verify real `FastQwen3Engine` DEER controller firing positively on B=1 thinking & bypassing on
    non-thinking/B>1 when invoked through `FastQwen3OpenAIAdapter`, `RollingOpenAIChatAdapter`, and `extract_jsonl` (zero GPU)."""
    pytest.importorskip("mlx.core")
    import sys

    q3_tests_dir = str(Path(__file__).resolve().parents[2] / "fast-qwen3" / "tests")
    if q3_tests_dir not in sys.path:
        sys.path.insert(0, q3_tests_dir)
    from fast_qwen3.server import FastQwen3OpenAIAdapter
    from fast_shared.pipeline_llm import extract_jsonl
    from fast_shared.rolling_server import (
        PreparedStreamRequest,
        Qwen3RollingSlotBackend,
        RollingOpenAIChatAdapter,
        SlotStepOutput,
    )
    from test_deer_engine_b1_cpu import _INDUCER_IDS, _make_deer_stub_engine, _one_hot_logits

    # Script a 65-token thinking trajectory ending with '.' (7) then ' Wait' (8) so the default
    # DEERConfig(min_think_tokens=64, reserve_tokens=36, tau=0.90) fires organically at max_tokens=160!
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            return _one_hot_logits(1, margin=10.0)
        gen_len = len(hist) - 3
        if gen_len < 63:
            return _one_hot_logits(5 if (gen_len % 2 == 0) else 6, margin=10.0)
        if gen_len == 63:
            return _one_hot_logits(7, margin=10.0)
        if gen_len == 64:
            return _one_hot_logits(8, margin=10.0)
        return _one_hot_logits(18, margin=10.0)

    eng, trace = _make_deer_stub_engine(logits_fn=logits_fn)

    # Strict bool rejection on FastQwen3Engine entrypoints directly
    for bad in (1, "true"):
        with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
            eng.generate("solve", deer_early_exit=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
            eng.generate_batch(["solve"], deer_early_exit=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="deer_early_exit must be a bool"):
            next(eng.generate_stream("solve", deer_early_exit=bad))  # type: ignore[arg-type]

    # 1. Positive B=1 thinking DEER firing through FastQwen3OpenAIAdapter (off -> 0 probes; on -> accepted >= 1)
    adapter = FastQwen3OpenAIAdapter(eng, model_name="qwen3-real-stub")
    trace["exact_calls"].clear()
    st_th_off, p_th_off, _ = adapter.handle_chat_completion(
        {
            "messages": [{"role": "user", "content": "solve"}],
            "enable_thinking": True,
            "max_tokens": 160,
            "deer_early_exit": False,
        }
    )
    assert st_th_off == 200
    assert trace["exact_calls"] == []
    assert eng.last_deer_stats is None
    assert "42" not in (p_th_off["choices"][0]["message"]["content"] or "")

    trace["exact_calls"].clear()
    st_th_on, p_th_on, _ = adapter.handle_chat_completion(
        {
            "messages": [{"role": "user", "content": "solve"}],
            "enable_thinking": True,
            "max_tokens": 160,
            "deer_early_exit": True,
        }
    )
    assert st_th_on == 200
    assert len(trace["exact_calls"]) >= 1 and all(trace["exact_calls"])
    assert eng.last_deer_stats is not None
    assert eng.last_deer_stats["accepted"] is True
    assert eng.last_deer_stats["probes"] >= 1
    assert "42" in (p_th_on["choices"][0]["message"]["content"] or "")

    # 2. Positive B=1 thinking DEER firing through extract_jsonl (off -> 0 probes; on -> accepted >= 1)
    in_b1 = tmp_path / "b1_deer.jsonl"
    in_b1.write_text('{"text": "solve"}\n', encoding="utf-8")
    out_b1_off = tmp_path / "b1_deer_off.jsonl"
    out_b1_on = tmp_path / "b1_deer_on.jsonl"

    trace["exact_calls"].clear()
    extract_jsonl(
        eng,
        in_b1,
        out_b1_off,
        system_prompt="",
        max_tokens=160,
        batch_size=1,
        enable_thinking=True,
        thinking_budget_tokens=0,
        use_rolling=False,
        deer_early_exit=False,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    assert trace["exact_calls"] == []
    assert eng.last_deer_stats is None

    trace["exact_calls"].clear()
    extract_jsonl(
        eng,
        in_b1,
        out_b1_on,
        system_prompt="",
        max_tokens=160,
        batch_size=1,
        enable_thinking=True,
        thinking_budget_tokens=0,
        use_rolling=False,
        deer_early_exit=True,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    assert len(trace["exact_calls"]) >= 1 and all(trace["exact_calls"])
    assert eng.last_deer_stats is not None
    assert eng.last_deer_stats["accepted"] is True
    assert eng.last_deer_stats["probes"] >= 1
    out_row = json.loads(out_b1_on.read_text(encoding="utf-8").strip())
    assert "42" in str(out_row.get("output_text", ""))

    # 3. Positive B=1 thinking DEER firing through RollingOpenAIChatAdapter (stream=True -> SALT generate_batch)
    class _MinimalQ3SlotBackend(Qwen3RollingSlotBackend):
        def __init__(self, engine: Any) -> None:
            self.engine = engine
            self.model = engine.model
            self.tokenizer = engine.tokenizer
            self.max_slots = 2
            self._cap = 256
            self._gdn_state_mode = "fp32"
            self._use_placement_sparse = False
            self._sparse_kv_budget_bytes = None
            self._use_prefix_tree = False
            self._tok_lock = threading.Lock()
            self._cache = None
            self._slots = {}
            self._stop_token_ids = frozenset({1})
            self._bos_id = 2
            self.prefix_hits_total = 0
            self.prefix_misses_total = 0
            self.prefix_reused_tokens_total = 0
            self.prefix_inserted_chunks_total = 0

        def prefill_slots(self, slot_requests: Sequence[tuple[int, PreparedStreamRequest]]) -> dict[int, SlotStepOutput]:
            return {
                sid: SlotStepOutput(delta_text="slot", done=True, finish_reason="stop", prompt_tokens=len(r.prompt_ids), completion_tokens=1)
                for sid, r in slot_requests
            }

        def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
            return {}

        def release_slot(self, slot_id: int) -> None:
            return None

        def reset_cache(self) -> None:
            return None

    roll_adapter = RollingOpenAIChatAdapter(
        eng,
        backend=_MinimalQ3SlotBackend(eng),
        model_name="qwen3-real-rolling",
        max_concurrent_streams=2,
        memory_guard=None,
        default_whitespace_flexible=None,
    )
    try:
        trace["exact_calls"].clear()
        st_r_on, ev_r_on, is_sse_r = roll_adapter.handle_chat_completion(
            {
                "messages": [{"role": "user", "content": "solve"}],
                "enable_thinking": True,
                "max_tokens": 160,
                "deer_early_exit": True,
                "stream": True,
            }
        )
        assert st_r_on == 200 and is_sse_r is True
        sse_events = list(ev_r_on)
        joined_r = "".join(
            str(e["choices"][0]["delta"].get("content") or "")
            for e in sse_events
            if e.get("choices")
        )
        assert len(trace["exact_calls"]) >= 1 and all(trace["exact_calls"])
        assert eng.last_deer_stats is not None
        assert eng.last_deer_stats["accepted"] is True
        assert "42" in joined_r
    finally:
        roll_adapter.close()

    # 4. Non-thinking through FastQwen3OpenAIAdapter: 0 probes, byte-identical output
    trace["exact_calls"].clear()
    st_nt_off, p_nt_off, _ = adapter.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False, "max_tokens": 12}
    )
    st_nt_on, p_nt_on, _ = adapter.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False, "max_tokens": 12, "deer_early_exit": True}
    )
    assert st_nt_off == 200 and st_nt_on == 200
    assert p_nt_on["choices"][0]["message"]["content"] == p_nt_off["choices"][0]["message"]["content"]
    assert trace["exact_calls"] == []

    # 5. B>1 through extract_jsonl: 2 prompts with batch_size=2 -> 0 probes
    trace["exact_calls"].clear()
    in_b2 = tmp_path / "b2.jsonl"
    in_b2.write_text('{"text": "q1"}\n{"text": "q2"}\n', encoding="utf-8")
    extract_jsonl(
        eng,
        in_b2,
        tmp_path / "b2_out.jsonl",
        system_prompt="",
        max_tokens=160,
        batch_size=2,
        enable_thinking=True,
        thinking_budget_tokens=0,
        use_rolling=False,
        deer_early_exit=True,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    assert trace["exact_calls"] == []


# ---------------------------------------------------------------------------
# Part 2 — All 20+ Production `BudgetClosureGuard` `max_tokens` Call Sites
# ---------------------------------------------------------------------------


def test_budget_closure_fast_qwen3_all_4_sites_cpu(tok: _ByteLevelTok) -> None:
    pytest.importorskip("mlx.core")
    from contextlib import nullcontext
    from fast_qwen3.engine import FastQwen3Engine

    schema = _simple_schema()
    n2o = np.arange(tok.vocab_size, dtype=np.int32)

    q3 = FastQwen3Engine.__new__(FastQwen3Engine)
    q3.tokenizer = tok
    q3.tokenizer.encode_chat = lambda p, system_prompt=None, enable_thinking=False: [2, 3]  # type: ignore[attr-defined]
    q3._new_to_old = n2o
    q3._lock = threading.RLock()
    q3._active_stream = False
    q3._grammar_cache = OrderedDict()
    q3.default_enable_thinking = False
    q3.default_thinking_budget = 0
    q3.default_max_b_slots = 4
    q3.default_mode = "gpu"
    q3._is_low_ram = False
    q3._rolling_auto_host = False
    q3._mlx_cache_limit_mb = None
    q3.prefix_tree = None
    q3.prefix_disk_store = None
    q3.max_prefix_cache_entries = 0
    q3._memory_governor = SimpleNamespace(adapt=lambda b, **kw: SimpleNamespace(b_slots=b))
    q3._engine_lock = lambda: nullcontext()  # type: ignore[method-assign]
    q3._no_active_stream_scope = lambda _op: nullcontext()  # type: ignore[method-assign]
    q3._stream_scope = lambda: nullcontext()  # type: ignore[method-assign]
    q3._batch_preexisting_scope = lambda: nullcontext()  # type: ignore[method-assign]
    q3._proud_batch_scope = lambda **_kw: nullcontext()  # type: ignore[method-assign]
    q3._prepare_multimodal_prefill = lambda *_a, **_kw: ([2, 3], "emb", None, 0)  # type: ignore[method-assign]

    seen_gh_calls: list[dict[str, Any]] = []
    real_get_gh = FastQwen3Engine._get_grammar_helper

    def _spy_get_gh(self: Any, s: Any, wf: Any, **kw: Any) -> GrammarHelper:
        seen_gh_calls.append({"schema": s, "wf": wf, **kw})
        return real_get_gh(self, s, wf, **kw)

    q3._get_grammar_helper = _spy_get_gh.__get__(q3, FastQwen3Engine)  # type: ignore[method-assign]
    q3._decode_single = lambda *_a, gram=None, **_kw: _make_item('{"ok": true}')  # type: ignore[method-assign]
    q3._iter_decode_single = lambda *_a, gram=None, **_kw: iter([([1], _make_item('{"ok": true}'))])  # type: ignore[method-assign]

    # Site 1: generate_batch (per_doc_grammars branch)
    q3.generate_batch(["p"], per_doc_grammars=[schema], max_tokens=24, batch_size=1)
    assert "max_tokens" not in seen_gh_calls[-1]
    q3.generate_batch(["p"], per_doc_grammars=[schema], max_tokens=24, batch_size=1, budget_closure=True)
    assert seen_gh_calls[-1]["max_tokens"] == 24
    gh_on = q3.get_grammar(schema, max_tokens=24)
    assert gh_on.budget_guard is not None
    assert isinstance(gh_on.new_matcher(), BudgetClosureGuardedMatcher)

    # Site 2: generate_batch (json_schema branch) + two-phase bound_answer_to_total budget math
    q3.generate_batch(["p"], json_schema=schema, max_tokens=24, batch_size=1)
    assert "max_tokens" not in seen_gh_calls[-1]
    q3.generate_batch(["p"], json_schema=schema, max_tokens=24, batch_size=1, budget_closure=True)
    assert seen_gh_calls[-1]["max_tokens"] == 24
    q3.generate_batch(["p"], json_schema=schema, max_tokens=512, enable_thinking=True, batch_size=1, budget_closure=True)
    # auto_answer_reserve reserves 128 tail tokens (eff_budget=384) -> answer budget = 512 - 384 = 128
    assert seen_gh_calls[-1]["max_tokens"] == 128

    # Site 3: generate_stream
    list(q3.generate_stream("p", json_schema=schema, max_tokens=24))
    assert "max_tokens" not in seen_gh_calls[-1]
    list(q3.generate_stream("p", json_schema=schema, max_tokens=24, budget_closure=True))
    assert seen_gh_calls[-1]["max_tokens"] == 24

    # Site 4: generate (multimodal images branch + text branch delegation)
    q3.generate("p", images=["fake_img"], json_schema=schema, max_tokens=24)
    assert "max_tokens" not in seen_gh_calls[-1]
    q3.generate("p", images=["fake_img"], json_schema=schema, max_tokens=24, budget_closure=True)
    assert seen_gh_calls[-1]["max_tokens"] == 24
    q3.generate("p", json_schema=schema, max_tokens=24, budget_closure=True)
    assert seen_gh_calls[-1]["max_tokens"] == 24

    # Bool rejection across all entrypoints
    for bad_mt in (True, False):
        with pytest.raises(ValueError, match="max_tokens"):
            q3.get_grammar(schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            q3.generate("p", json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            q3.generate_batch(["p"], json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            next(q3.generate_stream("p", json_schema=schema, max_tokens=bad_mt))  # type: ignore[arg-type]
    for bad_bc in (1, "true"):
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            q3.generate("p", json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            q3.generate_batch(["p"], json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            next(q3.generate_stream("p", json_schema=schema, budget_closure=bad_bc))  # type: ignore[arg-type]


def test_budget_closure_fast_gemma4_all_5_sites_cpu(tok: _ByteLevelTok) -> None:
    pytest.importorskip("mlx.core")
    from contextlib import nullcontext
    from fast_gemma4.engine import FastGemma4Engine

    schema = _simple_schema()
    n2o = np.arange(tok.vocab_size, dtype=np.int32)

    gm = FastGemma4Engine.__new__(FastGemma4Engine)
    gm.tokenizer = tok
    gm.model = SimpleNamespace(new_to_old=n2o, window_size=512)
    gm.canon_bpe_tier_a = False
    gm._grammar_cache = {}
    gm._gpu_lock = nullcontext()
    gm.default_mode = "gpu"
    gm.default_max_b_slots = 4
    gm._is_low_ram = False
    gm._clear_b1_slot_cache_buf = lambda: None  # type: ignore[method-assign]
    gm._enter_batch_adapters = lambda **_kw: (None, None)  # type: ignore[method-assign]
    gm._exit_batch_adapters = lambda *_a: None  # type: ignore[method-assign]
    gm.encode_prompts = lambda ps, **_kw: [[2, 3] for _ in ps]  # type: ignore[method-assign]
    gm._prepare_multimodal_prefill = lambda *_a, **_kw: ([2, 3], np.zeros((1, 2, 4), dtype=np.float32), 0.0, 1)  # type: ignore[method-assign]

    seen_calls: list[dict[str, Any]] = []
    real_get_g = FastGemma4Engine.get_grammar

    class _StopAfterGrammar(RuntimeError):
        pass

    def _spy_get_g(self: Any, js: Any, **kw: Any) -> GrammarHelper:
        seen_calls.append({"schema": js, **kw})
        gh = real_get_g(self, js, **kw)
        if kw.get("max_tokens") is not None:
            assert gh.budget_guard is not None
            assert isinstance(gh.new_matcher(), BudgetClosureGuardedMatcher)
        else:
            assert gh.budget_guard is None
        return gh

    gm.get_grammar = _spy_get_g.__get__(gm, FastGemma4Engine)  # type: ignore[method-assign]
    # Stop right after grammar compilation so zero MLX GPU ops run!
    gm.resolve_call_kv_i8 = lambda **_kw: (_ for _ in ()).throw(_StopAfterGrammar())  # type: ignore[method-assign]
    gm._expand_multimodal_prompt_ids = lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterGrammar())  # type: ignore[method-assign]
    gm.model.embed_tokens = lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterGrammar())  # type: ignore[attr-defined]
    gm._ensure_vision_model = lambda: SimpleNamespace(  # type: ignore[method-assign]
        cfg=SimpleNamespace(boi_token_id=2, image_token_id=2, eoi_token_id=2, default_output_length=4, patch_size=16, pooling_kernel_size=3),
        encode_images=lambda xs, **_kw: [],
    )
    import fast_shared.gemma4_vision as g4_vis

    orig_prep_img = g4_vis.preprocess_gemma4_image
    g4_vis.preprocess_gemma4_image = lambda *_a, **_kw: SimpleNamespace(num_soft_tokens=4)  # type: ignore[assignment]
    try:
        # Site 1: _generate_multimodal (via generate with images)
        with pytest.raises(_StopAfterGrammar):
            gm.generate("p", images=["img"], json_schema=schema, max_tokens=24)
        assert "max_tokens" not in seen_calls[-1]
        with pytest.raises(_StopAfterGrammar):
            gm.generate("p", images=["img"], json_schema=schema, max_tokens=24, budget_closure=True)
        assert seen_calls[-1]["max_tokens"] == 24

        # Site 2: generate_multimodal_batch (json_schema branch)
        with pytest.raises(_StopAfterGrammar):
            gm.generate_multimodal_batch(["p1", "p2"], [["i1"], ["i2"]], json_schema=schema, max_tokens=24, batch_size=2)
        assert "max_tokens" not in seen_calls[-1]
        with pytest.raises(_StopAfterGrammar):
            gm.generate_multimodal_batch(["p1", "p2"], [["i1"], ["i2"]], json_schema=schema, max_tokens=24, batch_size=2, budget_closure=True)
        assert seen_calls[-1]["max_tokens"] == 24

        # Site 3: generate_multimodal_batch (per_doc_grammars branch)
        with pytest.raises(_StopAfterGrammar):
            gm.generate_multimodal_batch(["p1", "p2"], [["i1"], ["i2"]], per_doc_grammars=[schema, schema], max_tokens=24, batch_size=2)
        assert "max_tokens" not in seen_calls[-1]
        with pytest.raises(_StopAfterGrammar):
            gm.generate_multimodal_batch(["p1", "p2"], [["i1"], ["i2"]], per_doc_grammars=[schema, schema], max_tokens=24, batch_size=2, budget_closure=True)
        assert seen_calls[-1]["max_tokens"] == 24

        # Site 4: _generate_batch_inner (json_schema branch via generate_batch)
        with pytest.raises(_StopAfterGrammar):
            gm.generate_batch(["p"], json_schema=schema, max_tokens=24)
        assert "max_tokens" not in seen_calls[-1]
        with pytest.raises(_StopAfterGrammar):
            gm.generate_batch(["p"], json_schema=schema, max_tokens=24, budget_closure=True)
        assert seen_calls[-1]["max_tokens"] == 24

        # Site 5: _generate_batch_inner (per_doc_grammars branch)
        with pytest.raises(_StopAfterGrammar):
            gm.generate_batch(["p"], per_doc_grammars=[schema], max_tokens=24)
        assert "max_tokens" not in seen_calls[-1]
        with pytest.raises(_StopAfterGrammar):
            gm.generate_batch(["p"], per_doc_grammars=[schema], max_tokens=24, budget_closure=True)
        assert seen_calls[-1]["max_tokens"] == 24
    finally:
        g4_vis.preprocess_gemma4_image = orig_prep_img

    # Bool rejection across all entrypoints
    for bad_mt in (True, False):
        with pytest.raises(ValueError, match="max_tokens"):
            gm.get_grammar(schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            gm.generate("p", json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            gm.generate_batch(["p"], json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            gm.generate_multimodal_batch(["p"], [["i"]], json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
    for bad_bc in (1, "true"):
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            gm.generate("p", json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            gm.generate_batch(["p"], json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]


def test_budget_closure_fast_gpt_oss_all_4_sites_cpu(tok: _ByteLevelTok) -> None:
    pytest.importorskip("mlx.core")
    from contextlib import nullcontext
    from fast_gpt_oss.engine import FastGptOssEngine

    schema = _simple_schema()
    n2o = np.arange(tok.vocab_size, dtype=np.int32)

    oss = FastGptOssEngine.__new__(FastGptOssEngine)
    oss.tokenizer = tok
    oss.model = SimpleNamespace(new_to_old=n2o)
    oss._grammar_cache = OrderedDict()
    oss._max_grammar_cache = 32
    oss._lock = nullcontext()
    oss._batch_preexisting_scope = lambda: nullcontext()  # type: ignore[method-assign]
    oss.default_mode = "b1"
    oss.resolve_serving_reasoning = lambda _opts: ("skip", 0)  # type: ignore[method-assign]

    seen_calls: list[dict[str, Any]] = []
    real_get_g = FastGptOssEngine._get_grammar

    class _StopAfterGrammar(RuntimeError):
        pass

    def _spy_get_g(self: Any, js: Any, **kw: Any) -> Any:
        seen_calls.append({"schema": js, **kw})
        gh = real_get_g(self, js, **kw)
        if js is not None and isinstance(js, (str, dict)):
            if kw.get("max_tokens") is not None:
                assert gh.budget_guard is not None
                assert isinstance(gh.new_matcher(), BudgetClosureGuardedMatcher)
            else:
                assert gh.budget_guard is None
        return gh

    oss._get_grammar = _spy_get_g.__get__(oss, FastGptOssEngine)  # type: ignore[method-assign]
    oss._doc_upfront_ff = lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterGrammar())  # type: ignore[method-assign]
    oss._get_or_compute_prefix = lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterGrammar())  # type: ignore[method-assign]
    oss.encode_prompts = lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterGrammar())  # type: ignore[method-assign]
    rng = np.random.default_rng(0)

    # Site 1: _run_b1_single (per_doc_grammars branch)
    with pytest.raises(_StopAfterGrammar):
        oss._run_b1_single(
            [2, 3],
            grammar=None,
            per_doc_grammars=[schema],
            shared_prefix=None,
            prefix_len=0,
            max_tokens=24,
            temperature=0.0,
            top_p=1.0,
            rng=rng,
            started_in_final=True,
            analysis_budget=0,
        )
    assert "max_tokens" not in seen_calls[-1]
    with pytest.raises(_StopAfterGrammar):
        oss._run_b1_single(
            [2, 3],
            grammar=None,
            per_doc_grammars=[schema],
            shared_prefix=None,
            prefix_len=0,
            max_tokens=24,
            temperature=0.0,
            top_p=1.0,
            rng=rng,
            started_in_final=True,
            analysis_budget=0,
            budget_closure=True,
        )
    assert seen_calls[-1]["max_tokens"] == 24

    # Site 2: _run_batched_wave (per_doc_grammars branch)
    with pytest.raises(_StopAfterGrammar):
        oss._run_batched_wave(
            [[2, 3], [2, 4]],
            grammar=None,
            per_doc_grammars=[schema, schema],
            max_tokens=24,
            temperature=0.0,
            top_p=1.0,
            rng=rng,
            started_in_final=True,
        )
    assert "max_tokens" not in seen_calls[-1]
    with pytest.raises(_StopAfterGrammar):
        oss._run_batched_wave(
            [[2, 3], [2, 4]],
            grammar=None,
            per_doc_grammars=[schema, schema],
            max_tokens=24,
            temperature=0.0,
            top_p=1.0,
            rng=rng,
            started_in_final=True,
            budget_closure=True,
        )
    assert seen_calls[-1]["max_tokens"] == 24

    # Sites 3 & 4: generate_batch (json_schema & per_doc_grammars) + generate delegation
    with pytest.raises(_StopAfterGrammar):
        oss.generate("p", json_schema=schema, max_tokens=24)
    assert "max_tokens" not in seen_calls[-1]
    with pytest.raises(_StopAfterGrammar):
        oss.generate("p", json_schema=schema, max_tokens=24, budget_closure=True)
    assert seen_calls[-1]["max_tokens"] == 24
    with pytest.raises(_StopAfterGrammar):
        oss.generate_batch(["p"], per_doc_grammars=[schema], max_tokens=24, budget_closure=True)
    assert seen_calls[-1]["max_tokens"] == 24

    # Bool rejection across all entrypoints
    for bad_mt in (True, False):
        with pytest.raises(ValueError, match="max_tokens"):
            oss.get_grammar(schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            oss.generate("p", json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens"):
            oss.generate_batch(["p"], json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
    for bad_bc in (1, "true"):
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            oss.generate("p", json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            oss.generate_batch(["p"], json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]


def test_budget_closure_fast_qwen4_all_3_sites_and_fenced_batch_cpu(tok: _ByteLevelTok) -> None:
    pytest.importorskip("mlx.core")
    from contextlib import nullcontext
    from fast_qwen4.engine import FastQwen4Engine

    schema = _simple_schema()
    n2o = np.arange(tok.vocab_size, dtype=np.int32)

    q4 = FastQwen4Engine.__new__(FastQwen4Engine)
    q4.tokenizer = tok
    q4.new_to_old = n2o
    q4._grammar_cache = GrammarHelperCache(max_entries=16)
    q4._lock = nullcontext()
    q4._closed = False
    q4.stop_ids = frozenset({1})
    q4.model = SimpleNamespace(config=SimpleNamespace(eos_id=1, max_position_embeddings=4096))
    q4._no_active_stream_scope = lambda _op: nullcontext()  # type: ignore[method-assign]
    q4._stream_scope = lambda: nullcontext()  # type: ignore[method-assign]
    q4._proud_batch_scope = lambda **_kw: nullcontext()  # type: ignore[method-assign]
    q4._encode_batch_prompt = lambda *_a, **_kw: [2, 3]  # type: ignore[method-assign]

    seen_calls: list[dict[str, Any]] = []
    real_get_gh = FastQwen4Engine._get_grammar_helper

    class _StopAfterGrammar(RuntimeError):
        pass

    def _spy_get_gh(self: Any, s: Any, **kw: Any) -> Any:
        seen_calls.append({"schema": s, **kw})
        gh = real_get_gh(self, s, **kw)
        if kw.get("max_tokens") is not None:
            assert gh.budget_guard is not None
            assert isinstance(gh.new_matcher(), BudgetClosureGuardedMatcher)
        else:
            assert gh.budget_guard is None
        raise _StopAfterGrammar()

    # Bool check on _get_grammar_helper itself BEFORE monkeypatching
    for bad_mt in (True, False):
        with pytest.raises(ValueError, match="max_tokens must be an integer or None"):
            q4._get_grammar_helper(schema, max_tokens=bad_mt)  # type: ignore[arg-type]

    q4._get_grammar_helper = _spy_get_gh.__get__(q4, FastQwen4Engine)  # type: ignore[method-assign]

    # Site 1: generate
    with pytest.raises(_StopAfterGrammar):
        q4.generate([2, 3], json_schema=schema, max_tokens=24)
    assert "max_tokens" not in seen_calls[-1]
    with pytest.raises(_StopAfterGrammar):
        q4.generate([2, 3], json_schema=schema, max_tokens=24, budget_closure=True)
    assert seen_calls[-1]["max_tokens"] == 24

    # Site 2: _run_two_pass_chat_single (verifies answer_max is forwarded!)
    orig_encode = tok.encode
    q4.tokenizer = SimpleNamespace(
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
        return_token_id=tok.return_token_id,
        stop_token_ids=tok.stop_token_ids,
        vocab_size=tok.vocab_size,
        llguidance_tokenizer=tok.llguidance_tokenizer,
        encode=lambda text, **kw: [3] if "</think>" in text else orig_encode(text),
        decode=tok.decode,
    )
    q4._make_b1_cache = lambda _cap: object()  # type: ignore[method-assign]
    q4._prefill = lambda *_a: np.zeros((1, 4), dtype=np.float32)  # type: ignore[method-assign]
    q4._choose = lambda *_a, **_kw: (3, None)  # emit </think> immediately!  # type: ignore[method-assign]
    with pytest.raises(_StopAfterGrammar):
        q4._run_two_pass_chat_single(
            [2, 3],
            think_budget=8,
            answer_max=28,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            json_schema=schema,
            whitespace_flexible=None,
            collect_telemetry=False,
            loop_abort=False,
            tools=None,
            effort="low",
        )
    assert "max_tokens" not in seen_calls[-1]
    with pytest.raises(_StopAfterGrammar):
        q4._run_two_pass_chat_single(
            [2, 3],
            think_budget=8,
            answer_max=28,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            json_schema=schema,
            whitespace_flexible=None,
            collect_telemetry=False,
            loop_abort=False,
            tools=None,
            effort="low",
            budget_closure=True,
        )
    assert seen_calls[-1]["max_tokens"] == 28

    # Site 3: generate_chat_stream (verifies eff_ans_max is forwarded!)
    with pytest.raises(_StopAfterGrammar):
        next(q4.generate_chat_stream([{"role": "user", "content": "hi"}], json_schema=schema, max_tokens=24))
    assert "max_tokens" not in seen_calls[-1]
    with pytest.raises(_StopAfterGrammar):
        next(q4.generate_chat_stream([{"role": "user", "content": "hi"}], json_schema=schema, max_tokens=24, budget_closure=True))
    assert seen_calls[-1]["max_tokens"] == 24

    # Fenced generate_batch fails closed cleanly rather than silently dropping budget_closure
    with pytest.raises(ValueError, match="rolling.py is fenced"):
        q4.generate_batch(["hi"], json_schema=schema, max_tokens=24, budget_closure=True)

    # Bool rejection across all entrypoints (including numpy bool_ on _get_grammar_helper)
    for bad_mt in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="max_tokens must be an integer"):
            FastQwen4Engine._get_grammar_helper(q4, schema, max_tokens=bad_mt)  # type: ignore[arg-type]
    for bad_mt in (True, False):
        with pytest.raises(ValueError, match="max_tokens must be an integer"):
            q4.generate([2, 3], json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens must be an integer"):
            q4.chat([{"role": "user", "content": "hi"}], json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens must be an integer"):
            next(q4.generate_chat_stream([{"role": "user", "content": "hi"}], json_schema=schema, max_tokens=bad_mt))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_tokens must be an integer"):
            q4.generate_batch(["hi"], json_schema=schema, max_tokens=bad_mt)  # type: ignore[arg-type]
    for bad_bc in (1, "true"):
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            q4.generate([2, 3], json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            q4.chat([{"role": "user", "content": "hi"}], json_schema=schema, budget_closure=bad_bc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="budget_closure must be a bool"):
            next(q4.generate_chat_stream([{"role": "user", "content": "hi"}], json_schema=schema, budget_closure=bad_bc))  # type: ignore[arg-type]


def test_budget_closure_pipeline_llm_all_3_sites_cpu(tok: _ByteLevelTok, tmp_path: Path) -> None:
    from fast_shared.pipeline_llm import (
        _execute_rolling_batch,
        _normalize_batch_finish_reasons,
        extract_jsonl,
        extract_parquet,
    )

    schema = _simple_schema()
    n2o = np.arange(tok.vocab_size, dtype=np.int32)
    g_calls: list[dict[str, Any]] = []

    class _RollingCapableEngine:
        model_name = "mock-rolling-budget"
        default_mode = "gpu"
        tokenizer = tok

        def encode_prompts(self, prompts: Sequence[str], **_kw: Any) -> list[list[int]]:
            return [[2, 3] for _ in prompts]

        def get_grammar(
            self,
            spec: Any,
            *,
            whitespace_flexible: bool | None = None,
            max_whitespace_run: int | None = None,
            unordered_object_keys: bool = False,
            max_tokens: int | None = None,
        ) -> GrammarHelper:
            g_calls.append(
                {
                    "whitespace_flexible": whitespace_flexible,
                    "unordered_object_keys": unordered_object_keys,
                    "max_tokens": max_tokens,
                }
            )
            return GrammarHelper(
                tok,
                spec,
                new_to_old=n2o,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=max_whitespace_run or 0,
                unordered_object_keys=unordered_object_keys,
                max_tokens=max_tokens,
            )

        def run_rolling(
            self,
            *,
            suf_ids_list: list[list[int]],
            gh: Any = None,
            per_doc_grammars: Any = None,
            max_tokens: int = 32,
            **_kw: Any,
        ) -> dict[str, Any]:
            ok_ids = tok.encode('{"ok": true}')
            return {
                "gen_toks": [list(ok_ids) for _ in suf_ids_list],
                "valid_schemas": [True for _ in suf_ids_list],
                "finish_reasons": ["stop" for _ in suf_ids_list],
                "decode_sec": 0.001,
            }

    r_eng = _RollingCapableEngine()

    # Site 1: _normalize_batch_finish_reasons._upfront_for
    _normalize_batch_finish_reasons(r_eng, [_make_item()], max_tokens=24, entry_schemas=[schema])
    assert g_calls[-1]["max_tokens"] is None
    _normalize_batch_finish_reasons(r_eng, [_make_item()], max_tokens=24, entry_schemas=[schema], budget_closure=True)
    assert g_calls[-1]["max_tokens"] == 24
    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        _normalize_batch_finish_reasons(r_eng, [_make_item()], max_tokens=True, entry_schemas=[schema])  # type: ignore[arg-type]

    # Sites 2 & 3: _execute_rolling_batch._get_gh (both ordered & unordered branches + cache key isolation!)
    g_cache: dict[tuple[Any, ...], Any] = {}
    _execute_rolling_batch(
        r_eng,
        ["p1"],
        pre_encoded_ids=[[2, 3]],
        system_prompt="",
        entry_schemas=[schema],
        grammar_cache=g_cache,
        max_tokens=24,
        temperature=0.0,
        whitespace_flexible=None,
        max_whitespace_run=None,
        b_slots=1,
        sort_by_length=False,
        clean_extra={},
        use_chat_template=True,
        enable_thinking=False,
    )
    assert g_calls[-1]["max_tokens"] is None
    _execute_rolling_batch(
        r_eng,
        ["p1"],
        pre_encoded_ids=[[2, 3]],
        system_prompt="",
        entry_schemas=[schema],
        grammar_cache=g_cache,
        max_tokens=24,
        temperature=0.0,
        whitespace_flexible=None,
        max_whitespace_run=None,
        b_slots=1,
        sort_by_length=False,
        clean_extra={"budget_closure": True},
        use_chat_template=True,
        enable_thinking=False,
    )
    assert g_calls[-1]["max_tokens"] == 24
    _execute_rolling_batch(
        r_eng,
        ["p1"],
        pre_encoded_ids=[[2, 3]],
        system_prompt="",
        entry_schemas=[schema],
        grammar_cache=g_cache,
        max_tokens=32,
        temperature=0.0,
        whitespace_flexible=None,
        max_whitespace_run=None,
        b_slots=1,
        sort_by_length=False,
        clean_extra={"budget_closure": True, "unordered_object_keys": True},
        use_chat_template=True,
        enable_thinking=False,
    )
    assert g_calls[-1]["max_tokens"] == 32 and g_calls[-1]["unordered_object_keys"] is True
    # 3 distinct cache entries: (off), (on, 24), (on, uok, 32)
    assert len(g_cache) == 3

    # Rolling engine without max_tokens support fails closed when budget_closure=True
    class _LegacyRollingEng:
        def encode_prompts(self, prompts: Sequence[str], **_kw: Any) -> list[list[int]]:
            return [[2, 3] for _ in prompts]

        def get_grammar(self, spec: Any, *, whitespace_flexible: bool | None = None) -> Any:
            return SimpleNamespace(upfront_ff=[])

        def run_rolling(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(items=[], stats={})

    with pytest.raises(ValueError, match="does not support budget_closure"):
        _execute_rolling_batch(
            _LegacyRollingEng(),
            ["p1"],
            pre_encoded_ids=[[2, 3]],
            system_prompt="",
            entry_schemas=[schema],
            grammar_cache={},
            max_tokens=24,
            temperature=0.0,
            whitespace_flexible=None,
            max_whitespace_run=None,
            b_slots=1,
            sort_by_length=False,
            clean_extra={"budget_closure": True},
            use_chat_template=True,
            enable_thinking=False,
        )

    # End-to-end extract_jsonl & extract_parquet with budget_closure=True through rolling path + manifest fingerprint
    in_jsonl = tmp_path / "bc.jsonl"
    in_jsonl.write_text('{"text": "hi"}\n', encoding="utf-8")
    extract_jsonl(
        r_eng,
        in_jsonl,
        tmp_path / "bc_out.jsonl",
        system_prompt="",
        json_schema=schema,
        max_tokens=28,
        use_rolling=True,
        budget_closure=True,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    assert g_calls[-1]["max_tokens"] == 28

    in_pq = tmp_path / "bc.parquet"
    pq.write_table(pa.table({"id": [1], "text": ["hi"]}), in_pq)
    out_pq_dir = tmp_path / "bc_pq"
    extract_parquet(
        r_eng,
        in_pq,
        out_pq_dir,
        system_prompt="",
        json_schema=schema,
        max_tokens=28,
        use_rolling=True,
        budget_closure=True,
        use_wired_limit=False,
        memory_governor=False,
        emit_extractconf=False,
    )
    man = json.loads((out_pq_dir / ".extract_manifest.json").read_text(encoding="utf-8"))
    assert man["fingerprint"]["budget_closure"] is True
    assert man["fingerprint"]["budget_closure_max_tokens"] == 28


def test_budget_closure_rolling_server_all_2_sites_cpu(tok: _ByteLevelTok) -> None:
    from fast_shared.rolling_server import (
        Gemma4RollingSlotBackend,
        GptOssRollingSlotBackend,
        Qwen3RollingSlotBackend,
        Qwen4RollingSlotBackend,
    )

    schema = _simple_schema()
    n2o = np.arange(tok.vocab_size, dtype=np.int32)
    seen_calls: list[dict[str, Any]] = []

    class _RollingBudgetEngine:
        def encode_prompts(self, prompts: Any, **_kw: Any) -> list[list[int]]:
            return [[2, 3, 4] for _ in prompts]

        def get_grammar(
            self,
            json_schema: Any,
            *,
            whitespace_flexible: bool | None = None,
            max_whitespace_run: int | None = None,
            unordered_object_keys: bool = False,
            max_tokens: int | None = None,
        ) -> GrammarHelper:
            seen_calls.append({"max_tokens": max_tokens, "unordered_object_keys": unordered_object_keys})
            return GrammarHelper(
                tok,
                json_schema,
                new_to_old=n2o,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=max_whitespace_run or 0,
                unordered_object_keys=unordered_object_keys,
                max_tokens=max_tokens,
            )

    r_eng = _RollingBudgetEngine()

    # Site 1: Gemma4RollingSlotBackend.prepare_request
    g_be = Gemma4RollingSlotBackend.__new__(Gemma4RollingSlotBackend)
    g_be.engine = r_eng
    g_be._tok_lock = threading.Lock()
    g_be._bos_id = 2

    prep_g_off = g_be.prepare_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=24,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        kwargs={"json_schema": schema},
    )
    assert prep_g_off.grammar is not None and prep_g_off.grammar.budget_guard is None
    assert seen_calls[-1]["max_tokens"] is None

    prep_g_on = g_be.prepare_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=24,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        kwargs={"json_schema": schema, "budget_closure": True},
    )
    assert prep_g_on.grammar is not None and prep_g_on.grammar.budget_guard is not None
    assert isinstance(prep_g_on.matcher, BudgetClosureGuardedMatcher)
    assert seen_calls[-1]["max_tokens"] == 24

    with pytest.raises(ValueError, match="must be a boolean"):
        g_be.prepare_request(
            [{"role": "user", "content": "hi"}],
            max_tokens=24,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            kwargs={"json_schema": schema, "budget_closure": 1},
        )

    # Site 2: GptOssRollingSlotBackend.prepare_request
    o_be = GptOssRollingSlotBackend.__new__(GptOssRollingSlotBackend)
    o_be.engine = r_eng
    o_be._tok_lock = threading.Lock()
    o_be._bos_id = 2
    o_be._cap = 128
    o_be._resolves_to_qcache = lambda _n: False  # type: ignore[method-assign]

    prep_o_off = o_be.prepare_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=24,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        kwargs={"json_schema": schema},
    )
    assert prep_o_off.grammar is not None and prep_o_off.grammar.budget_guard is None
    assert seen_calls[-1]["max_tokens"] is None

    prep_o_on = o_be.prepare_request(
        [{"role": "user", "content": "hi"}],
        max_tokens=24,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        kwargs={"json_schema": schema, "budget_closure": True},
    )
    assert prep_o_on.grammar is not None and prep_o_on.grammar.budget_guard is not None
    assert isinstance(prep_o_on.matcher, BudgetClosureGuardedMatcher)
    assert seen_calls[-1]["max_tokens"] == 24

    with pytest.raises(ValueError, match="must be a boolean"):
        o_be.prepare_request(
            [{"role": "user", "content": "hi"}],
            max_tokens=24,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            kwargs={"json_schema": schema, "budget_closure": "true"},
        )

    # Qwen3/Qwen4 slot backends fail closed on budget_closure=True
    for q_cls in (Qwen3RollingSlotBackend, Qwen4RollingSlotBackend):
        q_be = q_cls.__new__(q_cls)
        q_be.engine = SimpleNamespace()
        q_be._tok_lock = threading.Lock()
        q_be._bos_id = 2
        with pytest.raises(ValueError, match="does not support budget_closure"):
            q_be.prepare_request(
                [{"role": "user", "content": "hi"}],
                max_tokens=24,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                kwargs={"budget_closure": True},
            )


def test_idle_evict_can_use_slots_deer_and_budget_closure_qwen3_vs_qwen4_cpu(tmp_path: Path) -> None:
    """Verify `idle_evict.py` `_can_use_slots` keeps plain streams on rolling slots while routing
    `deer_early_exit=True` and `budget_closure=True` to native `generate_chat_stream` on Qwen3 vs Qwen4."""
    import os
    from fast_shared.idle_evict import SubprocessIdleEngineManager

    mock_src = '''
from __future__ import annotations
from types import SimpleNamespace
import numpy as np


class _MockTok:
    bos_token_id = 0
    eos_token_id = 1
    stop_token_ids = frozenset({1})

    def encode(self, text: str, **_kw):
        return [0, 2]

    def encode_chat(self, messages, **_kw):
        return [0, 2]

    def apply_chat_template(self, messages, *, tokenize: bool = False, **_kw):
        return [0, 2] if tokenize else "hi"

    def decode(self, ids, *, skip_special_tokens: bool = True):
        table = {2: "H", 3: "i"}
        return "".join(table.get(int(t), "") for t in ids if int(t) != 1)


class _MockQ3Cache:
    def __init__(self, cap: int) -> None:
        self.cap = int(cap)
        self.steps: dict[int, int] = {}

    def prefill_slots(self, sids, prompts, start_positions=None):
        out = np.zeros((len(sids), 8), dtype=np.float32)
        for r, sid in enumerate(sids):
            self.steps[int(sid)] = 1
            out[r, 2] = 10.0  # "H"
        return out

    def reset_slots(self, sids) -> None:
        for sid in sids:
            self.steps.pop(int(sid), None)

    def close(self) -> None:
        pass


class _MockQ3Model:
    def make_rolling_hybrid_cache(self, *, b_slots: int, cap: int, **_kw):
        return _MockQ3Cache(cap)

    def forward_hidden_rolling(self, cache, token_ids, slot_ids, positions, valid_lens):
        out = np.zeros((len(slot_ids), 8), dtype=np.float32)
        for r, sid in enumerate(slot_ids):
            st = cache.steps.get(int(sid), 1)
            tok = 3 if st == 1 else 1
            cache.steps[int(sid)] = st + 1
            out[r, tok] = 10.0
        return out

    def project_logits(self, hidden):
        return hidden


class MockQwen3SubprocEngine:
    model_name = "mock-qwen3-slots"
    default_mode = "gpu"
    ane_available = False

    def __init__(self) -> None:
        self.tokenizer = _MockTok()
        self.model = _MockQ3Model()

    def generate_chat_stream(
        self,
        messages,
        *,
        max_tokens: int = 16,
        deer_early_exit: bool = False,
        budget_closure: bool = False,
        **_ignored_kwargs,
    ):
        yield {"content": f"NATIVE_Q3:deer={deer_early_exit},bc={budget_closure}", "finish_reason": "stop"}

    def close(self) -> None:
        pass


class _MockQ4Cache:
    _is_numpy_mock = True

    def __init__(self, cap: int, b_slots: int) -> None:
        self.capacity = int(cap)
        self.b_slots = int(b_slots)
        self.steps: dict[int, int] = {}

    def reset_slots(self, sids) -> None:
        for sid in sids:
            self.steps.pop(int(sid), None)

    def close(self) -> None:
        pass


class _MockQ4Model:
    config = SimpleNamespace(eos_id=1, hidden_size=8, num_hidden_layers=1)

    def make_rolling_cache(self, capacity: int, b_slots: int, **_kw):
        return _MockQ4Cache(capacity, b_slots)

    def forward_streams(self, tokens, cache, *, slot_ids=(), valid_lengths=None, **_kw):
        arr = np.asarray(tokens, dtype=np.int32)
        b, t = arr.shape
        out = np.zeros((b, t, 8), dtype=np.float32)
        seq = (2, 3, 1)
        for r, sid in enumerate(slot_ids):
            st = cache.steps.get(int(sid), 0)
            tok = seq[min(st, len(seq) - 1)]
            cache.steps[int(sid)] = st + 1
            pos = int(valid_lengths[r]) - 1 if valid_lengths is not None else t - 1
            out[r, pos, tok] = 10.0
        return out

    def lm_head(self, x):
        return x


class MockQwen4SubprocEngine:
    model_name = "mock-qwen4-slots"
    default_mode = "gpu"
    ane_available = False

    def __init__(self) -> None:
        self.tokenizer = _MockTok()
        self.stop_ids = frozenset({1})
        self.model = _MockQ4Model()

    def generate_chat_stream(
        self,
        messages,
        *,
        max_tokens: int = 16,
        budget_closure: bool = False,
        **_ignored_kwargs,
    ):
        yield {"content": f"NATIVE_Q4:bc={budget_closure}", "finish_reason": "stop"}

    def close(self) -> None:
        pass


def create_qwen3(**_kw):
    return MockQwen3SubprocEngine()


def create_qwen4(**_kw):
    return MockQwen4SubprocEngine()
'''
    mod_file = tmp_path / "_mock_idle_evict_ftl2.py"
    mod_file.write_text(mock_src, encoding="utf-8")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{existing_pp}" if existing_pp else str(tmp_path)
    msgs = [{"role": "user", "content": "hi"}]

    # 1. Qwen3 worker (Qwen3RollingSlotBackend): default/False stays on rolling slots;
    #    deer_early_exit=True and budget_closure=True bypass slots to native generate_chat_stream.
    with SubprocessIdleEngineManager(
        "_mock_idle_evict_ftl2:create_qwen3",
        env=env,
        idle_unload_sec=None,
        max_concurrent_streams=2,
        register_atexit=False,
    ) as mgr_q3:
        s_plain: dict[str, Any] = {}
        chunks_plain = list(mgr_q3.iter_generate_stream(msgs, max_tokens=8, _serving_stats=s_plain))
        assert s_plain["route"] == "rolling"
        assert "".join(str(c.get("content", "")) for c in chunks_plain) == "Hi"

        s_false: dict[str, Any] = {}
        chunks_false = list(
            mgr_q3.iter_generate_stream(
                msgs, max_tokens=8, deer_early_exit=False, budget_closure=False, _serving_stats=s_false
            )
        )
        assert s_false["route"] == "rolling"
        assert "".join(str(c.get("content", "")) for c in chunks_false) == "Hi"

        s_deer: dict[str, Any] = {}
        chunks_deer = list(
            mgr_q3.iter_generate_stream(msgs, max_tokens=8, deer_early_exit=True, _serving_stats=s_deer)
        )
        assert s_deer["route"] == "generate_chat_stream"
        assert "".join(str(c.get("content", "")) for c in chunks_deer) == "NATIVE_Q3:deer=True,bc=False"

        s_bc: dict[str, Any] = {}
        chunks_bc = list(
            mgr_q3.iter_generate_stream(msgs, max_tokens=8, budget_closure=True, _serving_stats=s_bc)
        )
        assert s_bc["route"] == "generate_chat_stream"
        assert "".join(str(c.get("content", "")) for c in chunks_bc) == "NATIVE_Q3:deer=False,bc=True"

    # 2. Qwen4 worker (Qwen4RollingSlotBackend): default/False stays on rolling slots;
    #    budget_closure=True routes to native generate_chat_stream; deer_early_exit=True bypasses slots & fails closed!
    with SubprocessIdleEngineManager(
        "_mock_idle_evict_ftl2:create_qwen4",
        env=env,
        idle_unload_sec=None,
        max_concurrent_streams=2,
        register_atexit=False,
    ) as mgr_q4:
        s_plain4: dict[str, Any] = {}
        chunks_plain4 = list(mgr_q4.iter_generate_stream(msgs, max_tokens=8, _serving_stats=s_plain4))
        assert s_plain4["route"] == "rolling"
        assert "".join(str(c.get("content", "")) for c in chunks_plain4) == "Hi"

        s_bc4: dict[str, Any] = {}
        chunks_bc4 = list(
            mgr_q4.iter_generate_stream(msgs, max_tokens=8, budget_closure=True, _serving_stats=s_bc4)
        )
        assert s_bc4["route"] == "generate_chat_stream"
        assert "".join(str(c.get("content", "")) for c in chunks_bc4) == "NATIVE_Q4:bc=True"

        with pytest.raises(ValueError, match="deer_early_exit"):
            list(mgr_q4.iter_generate_stream(msgs, max_tokens=8, deer_early_exit=True))


def test_deer_thinking_budget_and_subprocess_idle_defaults_p1_regressions_cpu() -> None:
    """Verify Peer Review R1 P1-5 regressions:
    1. `thinking_budget_tokens > 0` without `enable_thinking=True` prevents B>1 coalescing,
       receives `default_deer_early_exit=True` injection, and routes cleanly through
       `ContinuousStreamingDispatcher.stream_chat` on `Qwen3RollingSlotBackend`.
    2. `SubprocessIdleEngineManager` propagates `default_enable_thinking` & `default_thinking_budget`
       from `factory_kwargs` and worker `ready` payloads; unloaded proxy avoids dropping
       `default_deer_early_exit=True` or coalescing explicit `deer_early_exit=True` into B>1.
    """
    from fast_shared.idle_evict import SubprocessIdleEngineManager
    from fast_shared.rolling_server import ContinuousStreamingDispatcher, Qwen3RollingSlotBackend
    from fast_shared.server import ChatMicroBatcher, OpenAIChatAdapter, _gen_kwargs

    # 1a. `_gen_kwargs` injects `deer_early_exit=True` when `thinking_budget_tokens > 0` (even if enable_thinking omitted)
    kw_tb = _gen_kwargs(
        {"messages": [{"role": "user", "content": "solve"}], "thinking_budget_tokens": 512},
        default_deer_early_exit=True,
        default_enable_thinking=False,
    )
    assert kw_tb["thinking_budget_tokens"] == 512
    assert kw_tb.get("deer_early_exit") is True

    # Explicit `thinking_budget_tokens=0` stays non-thinking -> no injection
    kw_tb0 = _gen_kwargs(
        {"messages": [{"role": "user", "content": "hi"}], "thinking_budget_tokens": 0},
        default_deer_early_exit=True,
        default_enable_thinking=False,
    )
    assert "deer_early_exit" not in kw_tb0

    # 1b. `ChatMicroBatcher` keeps concurrent `thinking_budget_tokens=512, deer_early_exit=True` at B=1 ([1, 1])
    eng_tb = _Qwen3CapableMockEngine()
    eng_tb.default_enable_thinking = False  # type: ignore[attr-defined]
    seen_sizes: list[int] = []
    seen_deer: list[bool] = []
    orig_gb = eng_tb.generate_batch

    @functools.wraps(orig_gb)
    def _rec_gb(prompts: Sequence[Any], **kw: Any) -> Any:
        seen_sizes.append(len(prompts))
        seen_deer.append(bool(kw.get("deer_early_exit", False)))
        time.sleep(0.01)
        return orig_gb(prompts, **kw)

    eng_tb.generate_batch = _rec_gb  # type: ignore[method-assign]
    adapter_tb = OpenAIChatAdapter(
        eng_tb,
        model_name="qwen3-tb",
        default_deer_early_exit=True,
        coalesce_ms=100.0,
        max_batch_size=2,
    )

    def _run_pair(ad: OpenAIChatAdapter, req_body: dict[str, Any]) -> tuple[list[int], list[bool]]:
        seen_sizes.clear()
        seen_deer.clear()
        barrier = threading.Barrier(2)
        errs: list[BaseException] = []

        def _w(idx: int) -> None:
            try:
                body = dict(req_body)
                body["messages"] = [{"role": "user", "content": f"q{idx}"}]
                barrier.wait(timeout=2.0)
                st, _, _ = ad.handle_chat_completion(body)
                assert st == 200
            except BaseException as exc:
                errs.append(exc)

        ts = [threading.Thread(target=_w, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
        assert errs == []
        return list(seen_sizes), list(seen_deer)

    assert _run_pair(adapter_tb, {"max_tokens": 64, "thinking_budget_tokens": 512}) == ([1, 1], [True, True])

    # 1c. `ContinuousStreamingDispatcher.stream_chat` routes `thinking_budget_tokens=512, deer_early_exit=True`
    #     on `Qwen3RollingSlotBackend` (default_enable_thinking=False) to buffered `generate_batch` (NOT ValueError)
    eng_roll = _Qwen3CapableMockEngine()
    eng_roll.default_enable_thinking = False  # type: ignore[attr-defined]
    be_q3 = Qwen3RollingSlotBackend.__new__(Qwen3RollingSlotBackend)
    be_q3.engine = eng_roll
    be_q3.reset_cache = lambda: None  # type: ignore[method-assign]
    disp = ContinuousStreamingDispatcher(eng_roll, backend=be_q3, max_concurrent_streams=2, memory_guard=None)
    try:
        chunks_tb = list(
            disp.stream_chat(
                [{"role": "user", "content": "solve"}],
                max_tokens=64,
                thinking_budget_tokens=512,
                deer_early_exit=True,
            )
        )
        assert chunks_tb
        assert len(eng_roll.calls) == 1
        assert eng_roll.calls[-1]["deer_early_exit"] is True
        assert eng_roll.calls[-1]["enable_thinking"] is True
        assert eng_roll.calls[-1]["thinking_budget_tokens"] == 512
    finally:
        disp.close()

    # 2a. `SubprocessIdleEngineManager` inherits `default_enable_thinking` & `default_thinking_budget` from `factory_kwargs`
    mgr_hint = SubprocessIdleEngineManager(
        "fast_qwen3:FastQwen3Engine",
        factory_kwargs={"default_enable_thinking": True, "default_thinking_budget": 512},
        register_atexit=False,
    )
    assert mgr_hint.default_enable_thinking is True
    assert mgr_hint.default_thinking_budget == 512

    # 2b. Unloaded delegating proxy without static hints preserves `default_deer_early_exit=True` and B=1 isolation,
    #     then coalesces non-thinking requests once `_discovered_thinking_defaults=True` reports False!
    sub_sizes: list[int] = []
    sub_deer: list[bool] = []

    class _MockDelegatingProxy:
        _delegates_generation = True
        default_enable_thinking = False
        default_thinking_budget = 0
        _discovered_thinking_defaults = False

        def generate_batch(self, prompts: Sequence[Any], **kw: Any) -> Any:
            sub_sizes.append(len(prompts))
            sub_deer.append(bool(kw.get("deer_early_exit", False)))
            time.sleep(0.01)
            return SimpleNamespace(items=[_make_item() for _ in prompts], stats={})

    sub_proxy = _MockDelegatingProxy()
    sub_ad = OpenAIChatAdapter(
        sub_proxy,
        model_name="subproc-qwen3",
        default_deer_early_exit=True,
        coalesce_ms=100.0,
        max_batch_size=2,
    )

    def _run_sub_pair(req_body: dict[str, Any]) -> tuple[list[int], list[bool]]:
        sub_sizes.clear()
        sub_deer.clear()
        barrier = threading.Barrier(2)
        errs: list[BaseException] = []

        def _w(idx: int) -> None:
            try:
                body = dict(req_body)
                body["messages"] = [{"role": "user", "content": f"s{idx}"}]
                barrier.wait(timeout=2.0)
                st, _, _ = sub_ad.handle_chat_completion(body)
                assert st == 200
            except BaseException as exc:
                errs.append(exc)

        ts = [threading.Thread(target=_w, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
        assert errs == []
        return list(sub_sizes), list(sub_deer)

    # Before worker discovery: omitted enable_thinking stays B=1 with deer_early_exit=True; explicit False coalesces B=2
    assert _run_sub_pair({"max_tokens": 16}) == ([1, 1], [True, True])
    assert _run_sub_pair({"max_tokens": 16, "enable_thinking": False}) == ([2], [False])
    # After worker ready discovers `default_enable_thinking=False`: omitted enable_thinking coalesces B=2 with deer=False
    sub_proxy._discovered_thinking_defaults = True
    assert _run_sub_pair({"max_tokens": 16}) == ([2], [False])
    # After worker ready discovers `default_enable_thinking=True`: omitted enable_thinking stays B=1 with deer=True
    sub_proxy.default_enable_thinking = True
    assert _run_sub_pair({"max_tokens": 16}) == ([1, 1], [True, True])

    # 2c. Real subprocess worker `ready` IPC propagates `default_enable_thinking` & `default_thinking_budget`
    import os
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        (mod_dir / "fake_think_worker.py").write_text(
            "from types import SimpleNamespace\n"
            "class _Eng:\n"
            "    model_name = 'fake-think-qwen3'\n"
            "    default_enable_thinking = True\n"
            "    default_thinking_budget = 512\n"
            "    def generate_batch(self, prompts, *, deer_early_exit=False, **kw):\n"
            "        return SimpleNamespace(\n"
            "            items=[SimpleNamespace(text=f'deer={deer_early_exit}', prompt_tokens=1, completion_tokens=1, finish_reason='stop') for _ in prompts],\n"
            "            stats={},\n"
            "        )\n"
            "    def close(self):\n"
            "        pass\n"
            "def make_engine():\n"
            "    return _Eng()\n",
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{mod_dir}:{env.get('PYTHONPATH', '')}"
        mgr_real = SubprocessIdleEngineManager(
            "fake_think_worker:make_engine",
            factory_kwargs={},
            idle_unload_sec=None,
            python_executable=sys.executable,
            env=env,
            register_atexit=False,
            use_rolling_in_worker=False,
        )
        try:
            assert mgr_real.default_enable_thinking is False
            assert mgr_real._discovered_thinking_defaults is False
            ad_real = OpenAIChatAdapter(mgr_real, model_name="fake-think-qwen3", default_deer_early_exit=True)
            st_r1, body_r1, _ = ad_real.handle_chat_completion(
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}
            )
            assert st_r1 == 200
            assert body_r1["choices"][0]["message"]["content"] == "deer=True"
            assert mgr_real._discovered_thinking_defaults is True
            assert mgr_real.default_enable_thinking is True
            assert mgr_real.default_thinking_budget == 512
        finally:
            mgr_real.close()


def test_deer_reasoning_effort_off_idle_evict_qwen3_without_chat_stream_and_anthropic_batch_defaults_p1_cpu(
    tmp_path: Path,
) -> None:
    """Verify Peer Review R2 P1-1, P1-2, and P1-3 regressions:
    - P1-1: `reasoning_effort in ('off', 'none', 'skip')` keeps `_is_deer_thinking_active=False`
      even when engine has `default_enable_thinking=True` / `default_thinking_budget > 0`, so
      `RollingOpenAIChatAdapter(..., default_deer_early_exit=True)` and `ContinuousStreamingDispatcher`
      stream non-thinking requests cleanly without crashing.
    - P1-2: `idle_evict.py:_can_use_slots()` falls back to `generate_batch` for real-shaped
      `FastQwen3Engine` (which has `generate_batch` + rolling cache and NO `generate_chat_stream`)
      when `budget_closure=True` / `json_schema` / `deer_early_exit=True` is passed over `stream=True`.
    - P1-3: `/v1/messages` (`anthropic_api.py`) and `/v1/batches` (`batch_api.py`) forward
      adapter-level `default_deer_early_exit`, `default_budget_closure`, and engine thinking defaults.
    """
    import os
    import sys
    from fast_qwen3.server import FastQwen3OpenAIAdapter
    from fast_shared.anthropic_api import dispatch_anthropic_messages
    from fast_shared.batch_api import BatchManager
    from fast_shared.idle_evict import SubprocessIdleEngineManager
    from fast_shared.rolling_server import (
        ContinuousStreamingDispatcher,
        PreparedStreamRequest,
        Qwen3RollingSlotBackend,
        RollingOpenAIChatAdapter,
        SlotStepOutput,
    )
    from fast_shared.server import _gen_kwargs, _is_deer_thinking_active

    # --- P1-1: reasoning_effort in ("off", "none", "skip") ---
    for off_eff in ("off", "none", "skip", " NONE "):
        assert (
            _is_deer_thinking_active(
                {"reasoning_effort": off_eff},
                default_enable_thinking=True,
                default_thinking_budget=512,
                unknown_delegated_defaults=True,
            )
            is False
        )
        kw_off = _gen_kwargs(
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": off_eff},
            default_deer_early_exit=True,
            default_enable_thinking=True,
            default_thinking_budget=512,
            unknown_delegated_defaults=True,
        )
        assert "deer_early_exit" not in kw_off

    # Live RollingOpenAIChatAdapter(default_deer_early_exit=True) + Qwen3RollingSlotBackend with thinking defaults
    eng_re = _Qwen3CapableMockEngine()
    eng_re.default_enable_thinking = True  # type: ignore[attr-defined]
    eng_re.default_thinking_budget = 512  # type: ignore[attr-defined]
    slot_runs: list[int] = []

    class _MockQwen3SlotBackend(Qwen3RollingSlotBackend):
        def __init__(self, engine: Any) -> None:
            self.engine = engine

        def prepare_request(self, messages, *, max_tokens, temperature, top_p, seed, kwargs):
            return PreparedStreamRequest(
                prompt_ids=[1, 2],
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
                prompt_tokens=2,
            )

        def prefill_slots(self, slots):
            slot_runs.append(len(slots))
            return {
                sid: SlotStepOutput(
                    delta_text="ok",
                    token_ids=(10,),
                    done=True,
                    finish_reason="stop",
                    prompt_tokens=2,
                    completion_tokens=1,
                )
                for sid, _req in slots
            }

        def decode_step(self, slot_ids):
            return {}

        def free_slot(self, slot_id):
            pass

        def reset_cache(self):
            pass

    ad_roll = RollingOpenAIChatAdapter(
        eng_re,
        backend=_MockQwen3SlotBackend(eng_re),
        model_name="qwen3-re",
        max_concurrent_streams=2,
        memory_guard=None,
        default_deer_early_exit=True,
    )
    try:
        for off_eff in ("none", "off", "skip"):
            st, evs, is_sse = ad_roll.handle_chat_completion(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": off_eff,
                    "stream": True,
                }
            )
            assert st == 200 and is_sse is True
            chunks = list(evs)
            assert chunks
            # Direct dispatcher stream_chat with explicit deer_early_exit=True + reasoning_effort=off_eff also works!
            direct_chunks = list(
                ad_roll.dispatcher.stream_chat(
                    [{"role": "user", "content": "hi"}],
                    reasoning_effort=off_eff,
                    deer_early_exit=True,
                )
            )
            assert direct_chunks
        assert len(eng_re.calls) == 0  # Never entered DEER generate_batch bypass
        assert len(slot_runs) == 6
    finally:
        ad_roll.close()

    # --- P1-2: Real-shaped Qwen3 engine (NO generate_chat_stream!) in SubprocessIdleEngineManager ---
    mod_dir = tmp_path / "q3_real_shape_worker"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "q3_no_chat_stream.py").write_text(
        "from types import SimpleNamespace\n"
        "from fast_shared.rolling_server import PreparedStreamRequest, Qwen3RollingSlotBackend, SlotStepOutput\n"
        "class _FakeQwen3Backend(Qwen3RollingSlotBackend):\n"
        "    def __init__(self, engine):\n"
        "        self.engine = engine\n"
        "    def prepare_request(self, messages, *, max_tokens, temperature, top_p, seed, kwargs):\n"
        "        return PreparedStreamRequest(prompt_ids=[1], max_tokens=int(max_tokens), temperature=float(temperature), top_p=float(top_p), seed=int(seed), prompt_tokens=1)\n"
        "    def prefill_slots(self, slots):\n"
        "        return {sid: SlotStepOutput(delta_text='slot', token_ids=(1,), done=True, finish_reason='stop', prompt_tokens=1, completion_tokens=1) for sid, _req in slots}\n"
        "    def decode_step(self, slot_ids):\n"
        "        return {}\n"
        "    def free_slot(self, slot_id):\n"
        "        pass\n"
        "    def reset_cache(self):\n"
        "        pass\n"
        "class _RealShapeQwen3:\n"
        "    model_name = 'real-shape-qwen3'\n"
        "    default_enable_thinking = False\n"
        "    def generate_batch(self, prompts, *, json_schema=None, max_tokens=64, temperature=0.0, top_p=1.0, seed=42, enable_thinking=None, deer_early_exit=False, budget_closure=False, **_ignored_kwargs):\n"
        "        tag = f'gb:bc={budget_closure}:deer={deer_early_exit}:sch={json_schema is not None}'\n"
        "        return SimpleNamespace(\n"
        "            items=[SimpleNamespace(text=tag, prompt_tokens=1, completion_tokens=1, finish_reason='stop') for _ in prompts],\n"
        "            stats={},\n"
        "        )\n"
        "    def close(self):\n"
        "        pass\n"
        "def make_engine():\n"
        "    import fast_shared.rolling_server as rs\n"
        "    rs.supports_rolling_slot_backend = lambda e: isinstance(e, _RealShapeQwen3)\n"
        "    rs.build_rolling_slot_backend = lambda e, **kw: _FakeQwen3Backend(e)\n"
        "    return _RealShapeQwen3()\n",
        encoding="utf-8",
    )
    env_q3 = dict(os.environ)
    env_q3["PYTHONPATH"] = f"{mod_dir}:{env_q3.get('PYTHONPATH', '')}"
    mgr_q3 = SubprocessIdleEngineManager(
        "q3_no_chat_stream:make_engine",
        factory_kwargs={},
        idle_unload_sec=None,
        python_executable=sys.executable,
        env=env_q3,
        register_atexit=False,
        use_rolling_in_worker=True,
    )
    try:
        # 1. Plain non-thinking stream -> uses Qwen3RollingSlotBackend ('slot')
        plain_chunks = list(mgr_q3.generate_chat_stream([{"role": "user", "content": "hi"}], max_tokens=16))
        assert "".join(str(c.get("content", "")) for c in plain_chunks) == "slot"

        # 2. stream=True + budget_closure=True (no schema) -> falls back to generate_batch (NOT ValueError!)
        bc_chunks = list(
            mgr_q3.generate_chat_stream([{"role": "user", "content": "hi"}], max_tokens=16, budget_closure=True)
        )
        assert "".join(str(c.get("content", "")) for c in bc_chunks) == "gb:bc=True:deer=False:sch=False"

        # 3. stream=True + json_schema + budget_closure=True -> falls back to generate_batch (NOT ValueError!)
        bc_sch_chunks = list(
            mgr_q3.generate_chat_stream(
                [{"role": "user", "content": "hi"}],
                max_tokens=16,
                json_schema=_simple_schema(),
                budget_closure=True,
            )
        )
        assert "".join(str(c.get("content", "")) for c in bc_sch_chunks) == "gb:bc=True:deer=False:sch=True"

        # 4. stream=True + enable_thinking=True + deer_early_exit=True -> falls back to generate_batch!
        deer_chunks = list(
            mgr_q3.generate_chat_stream(
                [{"role": "user", "content": "solve"}],
                max_tokens=16,
                enable_thinking=True,
                deer_early_exit=True,
            )
        )
        assert "".join(str(c.get("content", "")) for c in deer_chunks) == "gb:bc=False:deer=True:sch=False"
    finally:
        mgr_q3.close()

    # --- P1-3: Anthropic `/v1/messages` & `/v1/batches` forward adapter default_deer_early_exit & default_budget_closure ---
    eng_ab = _Qwen3CapableMockEngine()
    eng_ab.batch_model_identity = "mock-qwen3-defaults"  # type: ignore[attr-defined]
    ad_ab = FastQwen3OpenAIAdapter(
        eng_ab,
        model_name="qwen3-defaults",
        default_deer_early_exit=True,
        default_budget_closure=True,
    )
    # 3a. Anthropic `/v1/messages` thinking request -> gets deer_early_exit=True
    res_anth_think = dispatch_anthropic_messages(
        ad_ab,
        {
            "model": "qwen3-defaults",
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 512},
            "messages": [{"role": "user", "content": "solve 2+2"}],
        },
    )
    assert res_anth_think.status == 200
    assert eng_ab.calls[-1]["deer_early_exit"] is True
    assert eng_ab.calls[-1]["budget_closure"] is False

    # 3b. Anthropic `/v1/messages` structured request -> gets budget_closure=True
    res_anth_sch = dispatch_anthropic_messages(
        ad_ab,
        {
            "model": "qwen3-defaults",
            "max_tokens": 64,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "s", "schema": _simple_schema()},
            },
            "messages": [{"role": "user", "content": "json"}],
        },
    )
    assert res_anth_sch.status == 200
    assert eng_ab.calls[-1]["budget_closure"] is True
    assert eng_ab.calls[-1]["deer_early_exit"] is False

    # 3c. `/v1/batches` OpenAI chat text row -> gets budget_closure=True and deer_early_exit=True
    bm = BatchManager(chat_engines={"qwen3-defaults": ad_ab}, storage_dir=tmp_path / "batch_store")
    try:
        import json as _json

        jsonl_bytes = (
            _json.dumps(
                {
                    "custom_id": "r-sch",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "qwen3-defaults",
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "json"}],
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "s", "schema": _simple_schema()},
                        },
                    },
                }
            )
            + "\n"
            + _json.dumps(
                {
                    "custom_id": "r-think",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "qwen3-defaults",
                        "max_tokens": 32,
                        "enable_thinking": True,
                        "messages": [{"role": "user", "content": "think"}],
                    },
                }
            )
            + "\n"
        ).encode("utf-8")
        eng_ab.calls.clear()
        f_obj = bm.file_store.create_file(jsonl_bytes, filename="in.jsonl", purpose="batch")
        batch_obj = bm.create_openai_batch(
            {
                "input_file_id": f_obj.file_id,
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            }
        )
        deadline = time.monotonic() + 10.0
        cur = None
        while time.monotonic() < deadline:
            cur = bm.get_openai_batch_dict(batch_obj.batch_id)
            if cur is not None and cur["status"] in ("completed", "failed", "cancelled", "expired"):
                break
            time.sleep(0.02)
        assert cur is not None and cur["status"] == "completed"
        by_schema = {c["json_schema"] is not None: c for c in eng_ab.calls}
        assert by_schema[True]["budget_closure"] is True
        assert by_schema[False]["deer_early_exit"] is True

        # 3d. `/v1/batches` OpenAI completions row -> forwards adapter defaults via _completion_kwargs
        comp_jsonl = (
            _json.dumps(
                {
                    "custom_id": "c-think",
                    "method": "POST",
                    "url": "/v1/completions",
                    "body": {
                        "model": "qwen3-defaults",
                        "prompt": "solve 2+2",
                        "max_tokens": 32,
                        "enable_thinking": True,
                    },
                }
            )
            + "\n"
            + _json.dumps(
                {
                    "custom_id": "c-sch",
                    "method": "POST",
                    "url": "/v1/completions",
                    "body": {
                        "model": "qwen3-defaults",
                        "prompt": "json",
                        "max_tokens": 32,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "s", "schema": _simple_schema()},
                        },
                    },
                }
            )
            + "\n"
        ).encode("utf-8")
        eng_ab.calls.clear()
        cf_obj = bm.file_store.create_file(comp_jsonl, filename="comp.jsonl", purpose="batch")
        cb_obj = bm.create_openai_batch(
            {
                "input_file_id": cf_obj.file_id,
                "endpoint": "/v1/completions",
                "completion_window": "24h",
            }
        )
        deadline = time.monotonic() + 10.0
        cur_c = None
        while time.monotonic() < deadline:
            cur_c = bm.get_openai_batch_dict(cb_obj.batch_id)
            if cur_c is not None and cur_c["status"] in ("completed", "failed", "cancelled", "expired"):
                break
            time.sleep(0.02)
        assert cur_c is not None and cur_c["status"] == "completed"
        by_schema_c = {c["json_schema"] is not None: c for c in eng_ab.calls}
        assert by_schema_c[True]["budget_closure"] is True
        assert by_schema_c[False]["deer_early_exit"] is True

        # 3e. `/v1/batches` Responses API row -> forwards adapter defaults
        resp_jsonl = (
            _json.dumps(
                {
                    "custom_id": "resp-think",
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {
                        "model": "qwen3-defaults",
                        "input": "solve 2+2",
                        "max_output_tokens": 32,
                        "enable_thinking": True,
                    },
                }
            )
            + "\n"
        ).encode("utf-8")
        eng_ab.calls.clear()
        rf_obj = bm.file_store.create_file(resp_jsonl, filename="resp.jsonl", purpose="batch")
        rb_obj = bm.create_openai_batch(
            {
                "input_file_id": rf_obj.file_id,
                "endpoint": "/v1/responses",
                "completion_window": "24h",
            }
        )
        deadline = time.monotonic() + 10.0
        cur_r = None
        while time.monotonic() < deadline:
            cur_r = bm.get_openai_batch_dict(rb_obj.batch_id)
            if cur_r is not None and cur_r["status"] in ("completed", "failed", "cancelled", "expired"):
                break
            time.sleep(0.02)
        assert cur_r is not None and cur_r["status"] == "completed"
        assert eng_ab.calls and eng_ab.calls[-1]["deer_early_exit"] is True

        # 3f. Anthropic `/v1/messages/batches` row -> forwards adapter defaults
        eng_ab.calls.clear()
        ab_obj = bm.create_anthropic_batch(
            {
                "requests": [
                    {
                        "custom_id": "a-think",
                        "params": {
                            "model": "qwen3-defaults",
                            "max_tokens": 32,
                            "thinking": {"type": "enabled", "budget_tokens": 256},
                            "messages": [{"role": "user", "content": "think"}],
                        },
                    }
                ]
            }
        )
        deadline = time.monotonic() + 10.0
        cur_a = None
        while time.monotonic() < deadline:
            cur_a = bm.get_anthropic_batch_dict(ab_obj.batch_id)
            if cur_a is not None and cur_a["processing_status"] == "ended":
                break
            time.sleep(0.02)
        assert cur_a is not None and cur_a["processing_status"] == "ended"
        assert eng_ab.calls and eng_ab.calls[-1]["deer_early_exit"] is True
    finally:
        bm.close()


def test_deer_positive_reasoning_effort_active_fail_closed_and_no_coalesce_p1_cpu() -> None:
    """Verify Peer Review R3 P1-2: positive `reasoning_effort` levels ('low', 'medium', 'high',
    'minimal', 'xhigh') activate `_is_deer_thinking_active` even when `default_enable_thinking=False`
    and `default_thinking_budget=0`, preserving:
    - fail-closed parity on non-DEER engines (`default_deer_early_exit=True` -> HTTP 400 on
      `reasoning_effort='high'`, HTTP 200 on `reasoning_effort='none'`),
    - Anthropic `output_config={'effort': 'high'}` forwarding `deer_early_exit=True`, and
    - `ChatMicroBatcher` B=1 anti-coalescing for concurrent `reasoning_effort='high', deer_early_exit=True`.
    """
    import threading
    from fast_shared.anthropic_api import dispatch_anthropic_messages
    from fast_shared.server import (
        ChatMicroBatcher,
        OpenAIChatAdapter,
        _gen_kwargs,
        _is_deer_thinking_active,
    )

    for active_eff in ("low", "medium", "high", "minimal", "xhigh", " HIGH "):
        assert (
            _is_deer_thinking_active(
                {"reasoning_effort": active_eff},
                default_enable_thinking=False,
                default_thinking_budget=0,
                unknown_delegated_defaults=False,
            )
            is True
        )
        # json_schema or explicit enable_thinking=False still wins
        assert _is_deer_thinking_active({"reasoning_effort": active_eff, "json_schema": _simple_schema()}) is False
        assert _is_deer_thinking_active({"reasoning_effort": active_eff, "enable_thinking": False}) is False
        kw_on = _gen_kwargs(
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": active_eff},
            default_deer_early_exit=True,
            default_enable_thinking=False,
            default_thinking_budget=0,
            unknown_delegated_defaults=False,
        )
        assert kw_on.get("deer_early_exit") is True

    # 1. Fail-closed parity on a non-DEER engine supporting reasoning_effort (e.g. GPT-OSS shape)
    class _NonDeerEffortEngine:
        model_name = "mock-gpt-oss"
        default_enable_thinking = False

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            max_tokens: int = 64,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int | None = None,
            enable_thinking: bool | None = None,
            reasoning_effort: str | None = None,
            use_chat_template: bool = True,
        ) -> Any:
            self.calls.append({"reasoning_effort": reasoning_effort, "enable_thinking": enable_thinking})
            return SimpleNamespace(
                items=[
                    SimpleNamespace(
                        text="ok",
                        prompt_tokens=2,
                        completion_tokens=1,
                        finish_reason="stop",
                    )
                    for _ in prompts
                ],
                stats={},
            )

    eng_nd = _NonDeerEffortEngine()
    ad_nd = OpenAIChatAdapter(eng_nd, model_name="mock-gpt-oss", default_deer_early_exit=True)
    st_high, payload_high, _ = ad_nd.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"}
    )
    assert st_high == 400
    assert "deer_early_exit" in str(payload_high)

    st_none, _payload_none, _ = ad_nd.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}
    )
    assert st_none == 200
    assert len(eng_nd.calls) == 1

    # 2. Anthropic output_config={'effort': 'high'} (no thinking block) + ChatMicroBatcher B=1 isolation
    class _EffortAndDeerEngine:
        model_name = "mock-effort-deer"
        default_enable_thinking = False

        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.calls: list[dict[str, Any]] = []
            self.started = threading.Event()
            self.release = threading.Event()

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            max_tokens: int = 64,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int | None = None,
            enable_thinking: bool | None = None,
            reasoning_effort: str | None = None,
            deer_early_exit: bool = False,
            use_chat_template: bool = True,
        ) -> Any:
            self.batch_sizes.append(len(prompts))
            self.calls.append({"reasoning_effort": reasoning_effort, "deer_early_exit": deer_early_exit})
            if len(self.batch_sizes) == 1 and not self.release.is_set():
                self.started.set()
                self.release.wait(timeout=2.0)
            return SimpleNamespace(
                items=[
                    SimpleNamespace(
                        text="ok",
                        prompt_tokens=2,
                        completion_tokens=1,
                        finish_reason="stop",
                    )
                    for _ in prompts
                ],
                stats={},
            )

    eng_ed = _EffortAndDeerEngine()
    eng_ed.release.set()
    ad_ed = OpenAIChatAdapter(eng_ed, model_name="mock-effort-deer", default_deer_early_exit=True)
    res_anth = dispatch_anthropic_messages(
        ad_ed,
        {
            "model": "mock-effort-deer",
            "max_tokens": 32,
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": "solve"}],
        },
    )
    assert res_anth.status == 200
    assert eng_ed.calls[-1]["reasoning_effort"] == "high"
    assert eng_ed.calls[-1]["deer_early_exit"] is True

    # Verify ChatMicroBatcher does NOT coalesce two concurrent reasoning_effort="high" + deer_early_exit=True requests
    eng_iso = _EffortAndDeerEngine()
    mb = ChatMicroBatcher(eng_iso, coalesce_ms=40.0, max_batch_size=8)
    try:
        outs: list[Any] = [None, None]
        errs: list[BaseException] = []

        def _worker(idx: int) -> None:
            try:
                outs[idx] = mb.submit(
                    [{"role": "user", "content": f"q{idx}"}],
                    json_schema=None,
                    max_tokens=16,
                    temperature=0.0,
                    top_p=1.0,
                    seed=42,
                    reasoning_effort="high",
                    deer_early_exit=True,
                )
            except BaseException as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_worker, args=(0,))
        t2 = threading.Thread(target=_worker, args=(1,))
        t1.start()
        t2.start()
        assert eng_iso.started.wait(timeout=2.0)
        time.sleep(0.06)
        eng_iso.release.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not errs
        assert eng_iso.batch_sizes == [1, 1]
    finally:
        pass


def test_deer_default_reasoning_effort_inproc_subprocess_and_batcher_p1_cpu(tmp_path: Path) -> None:
    """Verify Peer Review R4 P1: `_engine_thinking_defaults()` and `SubprocessIdleEngineManager`
    honor `default_reasoning_effort` (e.g. real `FastGptOssEngine.default_reasoning_effort='low'`):
    - In-process non-DEER adapter with `default_deer_early_exit=True` fails closed (HTTP 400)
      on omitted `reasoning_effort` when `default_reasoning_effort='low'`, while allowing explicit
      `reasoning_effort='skip'` / `enable_thinking=False` / `default_reasoning_effort='skip'` (HTTP 200).
    - `SubprocessIdleEngineManager` propagates `default_reasoning_effort` over `ready` IPC so
      Call 1 (cold) AND Call 2 (warm) both idempotently fail closed (HTTP 400 -> 400, no 400 -> 200 flip!),
      while Call 3 with explicit `reasoning_effort='skip'` succeeds (HTTP 200).
    - `ChatMicroBatcher` preserves B=1 isolation for concurrent `deer_early_exit=True` requests
      omitting `reasoning_effort` when `engine.default_reasoning_effort='low'`.
    """
    import os
    import sys
    import threading
    from fast_shared.idle_evict import SubprocessIdleEngineManager
    from fast_shared.server import (
        ChatMicroBatcher,
        OpenAIChatAdapter,
        _engine_thinking_defaults,
    )

    # 1. Unit check for `_engine_thinking_defaults`
    for active_dre in ("low", "medium", "high", "minimal", "xhigh", " LOW "):
        det, dtb, unk = _engine_thinking_defaults(SimpleNamespace(default_reasoning_effort=active_dre))
        assert (det, dtb, unk) == (True, 0, False)
    for off_dre in ("off", "none", "skip", " SKIP ", "", "   ", None):
        det, dtb, unk = _engine_thinking_defaults(SimpleNamespace(default_reasoning_effort=off_dre))
        assert (det, dtb, unk) == (False, 0, False)

    # 2. In-process GPT-OSS-shaped engine (`default_reasoning_effort='low'`, no `default_enable_thinking`)
    class _GptOssShapeEngine:
        model_name = "mock-gpt-oss-default"

        def __init__(self, default_reasoning_effort: str = "low") -> None:
            self.default_reasoning_effort = default_reasoning_effort
            self.calls: list[dict[str, Any]] = []

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            max_tokens: int = 64,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int | None = None,
            enable_thinking: bool | None = None,
            reasoning_effort: str | None = None,
            use_chat_template: bool = True,
        ) -> Any:
            self.calls.append({"reasoning_effort": reasoning_effort, "enable_thinking": enable_thinking})
            return SimpleNamespace(
                items=[
                    SimpleNamespace(text="ok", prompt_tokens=2, completion_tokens=1, finish_reason="stop")
                    for _ in prompts
                ],
                stats={},
            )

    eng_low = _GptOssShapeEngine("low")
    ad_low = OpenAIChatAdapter(eng_low, model_name="mock-gpt-oss-low", default_deer_early_exit=True)
    # Omitted reasoning_effort executes Harmony thinking -> MUST fail closed (HTTP 400)
    st_omit, p_omit, _ = ad_low.handle_chat_completion({"messages": [{"role": "user", "content": "hi"}]})
    assert st_omit == 400
    assert "deer_early_exit" in str(p_omit)
    # Explicit off overrides default -> HTTP 200
    st_skip, _, _ = ad_low.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "skip"}
    )
    assert st_skip == 200
    st_en_off, _, _ = ad_low.handle_chat_completion(
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False}
    )
    assert st_en_off == 200
    assert len(eng_low.calls) == 2

    # Engine with default_reasoning_effort="skip" -> omitted reasoning_effort succeeds (HTTP 200)
    eng_skip = _GptOssShapeEngine("skip")
    ad_skip = OpenAIChatAdapter(eng_skip, model_name="mock-gpt-oss-skip", default_deer_early_exit=True)
    st_def_skip, _, _ = ad_skip.handle_chat_completion({"messages": [{"role": "user", "content": "hi"}]})
    assert st_def_skip == 200
    assert len(eng_skip.calls) == 1

    # 3. SubprocessIdleEngineManager wrapping a default_reasoning_effort="low" non-DEER engine:
    #    Call 1 (cold) AND Call 2 (warm) MUST both return HTTP 400 (no 400 -> 200 flip!).
    mod_dir = tmp_path / "gpt_oss_dre_worker"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "gpt_oss_dre_mod.py").write_text(
        "from types import SimpleNamespace\n"
        "class _SubGptOss:\n"
        "    model_name = 'sub-gpt-oss'\n"
        "    default_reasoning_effort = 'low'\n"
        "    def generate_batch(self, prompts, *, max_tokens=64, temperature=0.0, top_p=1.0, seed=42, enable_thinking=None, reasoning_effort=None, use_chat_template=True):\n"
        "        return SimpleNamespace(\n"
        "            items=[SimpleNamespace(text='ok', prompt_tokens=1, completion_tokens=1, finish_reason='stop') for _ in prompts],\n"
        "            stats={},\n"
        "        )\n"
        "    def close(self):\n"
        "        pass\n"
        "def make_engine():\n"
        "    return _SubGptOss()\n",
        encoding="utf-8",
    )
    env_sub = dict(os.environ)
    env_sub["PYTHONPATH"] = f"{mod_dir}:{env_sub.get('PYTHONPATH', '')}"
    mgr = SubprocessIdleEngineManager(
        "gpt_oss_dre_mod:make_engine",
        factory_kwargs={},
        idle_unload_sec=None,
        python_executable=sys.executable,
        env=env_sub,
        register_atexit=False,
        use_rolling_in_worker=False,
    )
    try:
        ad_sub = OpenAIChatAdapter(mgr, model_name="sub-gpt-oss", default_deer_early_exit=True)
        # Call 1 (cold): raises ValueError (HTTP 400 in do_POST) and discovers default_reasoning_effort='low' via ready IPC
        with pytest.raises(ValueError, match="deer_early_exit"):
            ad_sub.handle_chat_completion({"messages": [{"role": "user", "content": "hi"}]})
        assert mgr.default_reasoning_effort == "low"
        assert mgr._discovered_thinking_defaults is True

        # Call 2 (warm, identical request): MUST still raise ValueError (idempotent 400 -> 400, no 400 -> 200 flip!)
        with pytest.raises(ValueError, match="deer_early_exit"):
            ad_sub.handle_chat_completion({"messages": [{"role": "user", "content": "hi"}]})

        # Call 3 (explicit reasoning_effort='skip'): HTTP 200
        st3, _, _ = ad_sub.handle_chat_completion(
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "skip"}
        )
        assert st3 == 200
    finally:
        mgr.close()

    # 4. ChatMicroBatcher B=1 isolation when engine has default_reasoning_effort="low" and request omits it
    class _DreDeerEngine:
        model_name = "mock-dre-deer"
        default_reasoning_effort = "low"

        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.started = threading.Event()
            self.release = threading.Event()

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            max_tokens: int = 64,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int | None = None,
            deer_early_exit: bool = False,
            use_chat_template: bool = True,
        ) -> Any:
            self.batch_sizes.append(len(prompts))
            if len(self.batch_sizes) == 1:
                self.started.set()
                self.release.wait(timeout=2.0)
            return SimpleNamespace(
                items=[
                    SimpleNamespace(text="ok", prompt_tokens=1, completion_tokens=1, finish_reason="stop")
                    for _ in prompts
                ],
                stats={},
            )

    eng_mb = _DreDeerEngine()
    mb = ChatMicroBatcher(eng_mb, coalesce_ms=40.0, max_batch_size=8)
    errs: list[BaseException] = []

    def _run(idx: int) -> None:
        try:
            mb.submit(
                [{"role": "user", "content": f"q{idx}"}],
                json_schema=None,
                max_tokens=16,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                deer_early_exit=True,
            )
        except BaseException as exc:
            errs.append(exc)

    t1 = threading.Thread(target=_run, args=(0,))
    t2 = threading.Thread(target=_run, args=(1,))
    t1.start()
    t2.start()
    assert eng_mb.started.wait(timeout=2.0)
    time.sleep(0.06)
    eng_mb.release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errs
    assert eng_mb.batch_sizes == [1, 1]
