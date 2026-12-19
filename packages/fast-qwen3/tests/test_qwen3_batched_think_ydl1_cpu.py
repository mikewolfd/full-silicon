"""Pure-CPU regression tests for `fs-ydl1` (single-pass batched thinking B>1 & `gdn_state_mode` plumbing)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen3.engine as q3_engine_mod
from fast_qwen3.engine import (
    FastQwen3Engine,
    _resolve_qwen3_thinking_budget,
    _validate_engine_gdn_state_mode,
)
from fast_qwen3.rolling import run_qwen3_decode_rolling


def _make_stub_qwen3_engine(
    *,
    gdn_state_mode: str = "auto",
    vocab_n: int = 32,
) -> tuple[FastQwen3Engine, dict[str, Any]]:
    """Build a zero-GPU stub `FastQwen3Engine` recording encode_chat, make_cache, restore, rolling, and multimodal calls."""
    rec: dict[str, Any] = {
        "encode_chat_calls": [],
        "make_cache_calls": [],
        "restore_calls": [],
        "rolling_calls": [],
        "multimodal_calls": [],
        "mm_expand_calls": [],
    }
    _vocab_n = int(vocab_n)
    _eos_id = 1
    _think_open_id = 2
    _think_close_id = 3

    class _StubTok:
        eos_token_id = _eos_id
        stop_token_ids = frozenset({_eos_id})
        vocab_size = _vocab_n
        think_open_id = _think_open_id
        think_close_id = _think_close_id

        def __init__(self) -> None:
            self.backend_tokenizer = SimpleNamespace(
                get_vocab_size=lambda with_added_tokens=True: _vocab_n,
                token_to_id=lambda tok: 9 if tok == "<|image_pad|>" else None,
            )

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if "<|image_pad|>" in text:
                return [9]
            return [5, 6]

        def encode_chat(
            self,
            prompt: Any,
            *,
            system_prompt: str | None = None,
            enable_thinking: bool = False,
        ) -> list[int]:
            rec["encode_chat_calls"].append(
                {"prompt": prompt, "system_prompt": system_prompt, "enable_thinking": bool(enable_thinking)}
            )
            return [5, 6, _think_open_id] if enable_thinking else [5, 6, _think_open_id, _think_close_id]

        def encode_think_close_suffix(self, *, trailing_newline_before_close: bool = True) -> list[int]:
            _ = trailing_newline_before_close
            return [4, _think_close_id, 4]

        def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return "".join(
                chr(65 + (int(t) % 26))
                for t in ids
                if int(t) not in (_eos_id, _think_open_id, _think_close_id)
            )

    class _StubModel:
        vocab_remap = None
        has_full_vocab_fallback = False
        model_dir = None
        vocab_n = _vocab_n
        cfg = SimpleNamespace(
            hidden_size=16,
            is_moe=False,
            head_dim=64,
            linear_key_head_dim=32,
            num_hidden_layers=2,
        )

        def make_cache(
            self,
            *,
            kv_step: int = 256,
            kv_i8: bool | str = False,
            gdn_state_mode: str | None = "auto",
            batch_size: int = 1,
            **_kw: Any,
        ) -> list[Any]:
            rec["make_cache_calls"].append(
                {
                    "kv_step": kv_step,
                    "kv_i8": kv_i8,
                    "gdn_state_mode": gdn_state_mode,
                    "batch_size": batch_size,
                }
            )
            return []

        def forward_hidden(self, toks: mx.array, cache: Any, **_kw: Any) -> mx.array:
            _ = cache
            b, s = int(toks.shape[0]), int(toks.shape[1])
            return mx.zeros((b, s, 4), dtype=mx.float32)

        def project_logits(self, h: mx.array, **_kw: Any) -> mx.array:
            b, s = int(h.shape[0]), int(h.shape[1])
            lg = np.full((b, s, _vocab_n), -20.0, dtype=np.float32)
            # Emit one valid token (10) then EOS (1) via deterministic shape check; here emit EOS on decode step
            lg[:, :, 10 if s > 1 else _eos_id] = 20.0
            return mx.array(lg, dtype=mx.float32)

    eng = FastQwen3Engine(
        model=_StubModel(),  # type: ignore[arg-type]
        tokenizer=_StubTok(),  # type: ignore[arg-type]
        gdn_state_mode=gdn_state_mode,
        kv_i8="bf16",
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        warmup=False,
    )
    eng.default_max_b_slots = 8
    eng._is_low_ram = False
    eng._is_apple10 = False
    eng._rolling_auto_host = False
    eng._lock = threading.RLock()
    eng._memory_governor = SimpleNamespace(adapt=lambda bs, **_kw: SimpleNamespace(b_slots=bs))  # type: ignore[assignment]
    return eng, rec


# =============================================================================
# 1. Thinking budget resolution & single-pass batched thinking (B > 1)
# =============================================================================


def test_ydl1_resolve_thinking_budget_single_pass_vs_valley_guard_cpu() -> None:
    """Verify `_resolve_qwen3_thinking_budget` unblocks single-pass thinking while keeping the 384-tok valley guard."""
    # Free-text batched single-pass opt-in (`allow_unbudgeted_single_pass=True`):
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024,
        enable_thinking=True,
        thinking_budget_tokens=None,
        auto_answer_reserve=False,
        allow_unbudgeted_single_pass=True,
    ) == (0, False)
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024,
        enable_thinking=True,
        thinking_budget_tokens=0,
        auto_answer_reserve=True,
        allow_unbudgeted_single_pass=True,
    ) == (0, False)

    # 384-token truncated-thinking valley guard remains STRICT whenever 1 <= budget < 384!
    for bad_b in (1, 64, 128, 383):
        with pytest.raises(ValueError, match="truncated-thinking valley"):
            _resolve_qwen3_thinking_budget(
                max_tokens=1024,
                enable_thinking=True,
                thinking_budget_tokens=bad_b,
                auto_answer_reserve=False,
                allow_unbudgeted_single_pass=True,
            )

    # Explicit override allow_short_thinking_budget=True still honored
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024,
        enable_thinking=True,
        thinking_budget_tokens=128,
        allow_short_thinking_budget=True,
        auto_answer_reserve=False,
        allow_unbudgeted_single_pass=True,
    ) == (128, False)

    # Budgeted two-phase paths preserved: auto_answer_reserve=True or explicit budget >= 384
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024,
        enable_thinking=True,
        thinking_budget_tokens=None,
        auto_answer_reserve=True,
        allow_unbudgeted_single_pass=True,
    ) == (896, True)
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024,
        enable_thinking=True,
        thinking_budget_tokens=384,
        auto_answer_reserve=False,
        allow_unbudgeted_single_pass=True,
    ) == (384, False)

    # When single-pass is NOT allowed (e.g. JSON grammar active or B=1 legacy), auto_answer_reserve=False keeps (384, False)
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024,
        enable_thinking=True,
        thinking_budget_tokens=None,
        auto_answer_reserve=False,
        allow_unbudgeted_single_pass=False,
    ) == (384, False)


def test_ydl1_generate_batch_unblocks_single_pass_batched_thinking_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`generate_batch` dispatches B>1 static/rolling with `enable_thinking=True` for unbudgeted free-text thinking."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        prompts = ["Q1", "Q2", "Q3", "Q4"]

        # 1. Free-text B=4 with auto_answer_reserve=False -> static B>1 (NOT sequential) & prompt encoded with enable_thinking=True!
        eng1, rec1 = _make_stub_qwen3_engine(gdn_state_mode="fp32")
        res1 = eng1.generate_batch(
            prompts,
            enable_thinking=True,
            auto_answer_reserve=False,
            max_tokens=16,
            rolling=False,
            speculative=False,
        )
        assert res1.stats["decode_path"] == "static"
        assert len(res1.items) == 4
        assert len(rec1["encode_chat_calls"]) == 4
        assert all(c["enable_thinking"] is True for c in rec1["encode_chat_calls"])
        assert rec1["make_cache_calls"][-1]["batch_size"] == 4

        # 2. Free-text B=4 with explicit thinking_budget_tokens=0 (even with auto_answer_reserve=True) -> static B>1!
        eng2, rec2 = _make_stub_qwen3_engine(gdn_state_mode="int8_ef4")
        res2 = eng2.generate_batch(
            prompts,
            enable_thinking=True,
            thinking_budget_tokens=0,
            auto_answer_reserve=True,
            max_tokens=16,
            rolling=False,
            speculative=False,
        )
        assert res2.stats["decode_path"] == "static"
        assert all(c["enable_thinking"] is True for c in rec2["encode_chat_calls"])

        # 3. Rolling B=4 unbudgeted single-pass thinking -> rolling decode_path (NOT sequential)!
        eng3, rec3 = _make_stub_qwen3_engine(gdn_state_mode="int8_ef4")

        def _fake_rolling(model, tok, encoded, grams, schs, fin_fn, sel_fn, **kw: Any):
            rec3["rolling_calls"].append(kw)
            items = [
                fin_fn(
                    prompt_tokens=len(e),
                    answer_ids=[10],
                    reasoning_text=None,
                    hit_max_tokens=False,
                    schema_obj=None,
                    telemetry=None,
                )
                for e in encoded
            ]
            return items, {"gdn_state_mode": kw.get("gdn_state_mode")}

        monkeypatch.setattr(q3_engine_mod, "run_qwen3_decode_rolling", _fake_rolling)
        res3 = eng3.generate_batch(
            prompts,
            enable_thinking=True,
            auto_answer_reserve=False,
            max_tokens=16,
            rolling=True,
            speculative=False,
        )
        assert res3.stats["decode_path"] == "rolling"
        assert all(c["enable_thinking"] is True for c in rec3["encode_chat_calls"])
        assert len(rec3["rolling_calls"]) == 1
        assert rec3["rolling_calls"][0]["gdn_state_mode"] == "int8_ef4"

        # 4. Preserves ValueError on 1 <= thinking_budget_tokens < 384
        with pytest.raises(ValueError, match="truncated-thinking valley"):
            eng1.generate_batch(prompts, enable_thinking=True, thinking_budget_tokens=128, max_tokens=512)

        # 5. Preserves two-phase budgeted thinking when auto_answer_reserve=True, budget>=384, or JSON schema is active!
        eng4, _ = _make_stub_qwen3_engine()
        res_auto = eng4.generate_batch(prompts[:2], enable_thinking=True, auto_answer_reserve=True, max_tokens=512, speculative=False)
        assert res_auto.stats["decode_path"] == "sequential"
        assert res_auto.stats.get("auto_answer_reserve") is True

        res_exp = eng4.generate_batch(
            prompts[:2],
            enable_thinking=True,
            thinking_budget_tokens=384,
            auto_answer_reserve=False,
            max_tokens=16,
            speculative=False,
        )
        assert res_exp.stats["decode_path"] == "sequential"

        # Active JSON schema MUST keep two-phase budgeted thinking even with auto_answer_reserve=False / budget=0
        monkeypatch.setattr(
            eng4,
            "_get_grammar_helper",
            lambda sch, wf=None: SimpleNamespace(schema_obj={"type": "object"}, upfront_ff=[], new_matcher=lambda: None),
        )
        res_gram = eng4.generate_batch(
            prompts[:2],
            json_schema={"type": "object"},
            enable_thinking=True,
            auto_answer_reserve=False,
            max_tokens=16,
            speculative=False,
        )
        assert res_gram.stats["decode_path"] == "sequential"

        res_gram0 = eng4.generate_batch(
            prompts[:2],
            json_schema={"type": "object"},
            enable_thinking=True,
            thinking_budget_tokens=0,
            max_tokens=16,
            speculative=False,
        )
        assert res_gram0.stats["decode_path"] == "sequential"
    finally:
        mx.set_default_device(prev)


# =============================================================================
# 2. Engine-level `gdn_state_mode` validation & forwarding across all paths
# =============================================================================


def test_ydl1_engine_gdn_state_mode_validation_and_forwarding_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FastQwen3Engine(..., gdn_state_mode=...)` validates and forwards to single, static, rolling, and multimodal."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Validation matrix
        assert _validate_engine_gdn_state_mode("auto") == "auto"
        assert _validate_engine_gdn_state_mode(None) == "auto"
        assert _validate_engine_gdn_state_mode("FP32") == "fp32"
        assert _validate_engine_gdn_state_mode("int8_blk32") == "int8_blk32"
        assert _validate_engine_gdn_state_mode("int8_ef4") == "int8_ef4"
        assert _validate_engine_gdn_state_mode("bf16") == "bf16"
        with pytest.raises(ValueError, match="Unsupported"):
            _validate_engine_gdn_state_mode("fp8_e4m3")
        with pytest.raises(ValueError, match="Unsupported"):
            _validate_engine_gdn_state_mode(True)  # type: ignore[arg-type]

        # Empty rolling call also validates gdn_state_mode cleanly
        with pytest.raises(ValueError, match="Unsupported"):
            run_qwen3_decode_rolling(
                SimpleNamespace(),  # type: ignore[arg-type]
                SimpleNamespace(stop_token_ids=frozenset({1})),
                [],
                [],
                [],
                lambda **kw: kw,
                lambda *a, **kw: ({}, {}, 0),
                gdn_state_mode="fp8_bad",
            )

        for mode in ("auto", "fp32", "int8_blk32", "int8_ef4"):
            eng, rec = _make_stub_qwen3_engine(gdn_state_mode=mode)
            assert eng.gdn_state_mode == mode

            # 1. Single-doc path (`generate` -> `_decode_single` -> `make_cache`)
            rec["make_cache_calls"].clear()
            eng.generate("hello", max_tokens=4, speculative=False)
            assert rec["make_cache_calls"] and rec["make_cache_calls"][-1]["gdn_state_mode"] == mode

            # 2. Static batched path (`generate_batch(..., rolling=False)` -> `_decode_wave` -> `make_cache`)
            rec["make_cache_calls"].clear()
            eng.generate_batch(["a", "b"], max_tokens=4, rolling=False, speculative=False)
            assert rec["make_cache_calls"] and rec["make_cache_calls"][-1]["gdn_state_mode"] == mode

            # 3. Rolling path (`generate_batch(..., rolling=True)` -> `run_qwen3_decode_rolling`)
            rolling_seen: list[str] = []

            def _spy_rolling(model, tok, encoded, grams, schs, fin_fn, sel_fn, **kw: Any):
                rolling_seen.append(str(kw.get("gdn_state_mode")))
                return [
                    fin_fn(
                        prompt_tokens=len(e),
                        answer_ids=[],
                        reasoning_text=None,
                        hit_max_tokens=False,
                        schema_obj=None,
                        telemetry=None,
                    )
                    for e in encoded
                ], {"gdn_state_mode": kw.get("gdn_state_mode")}

            monkeypatch.setattr(q3_engine_mod, "run_qwen3_decode_rolling", _spy_rolling)
            eng.generate_batch(["a", "b"], max_tokens=4, rolling=True, speculative=False)
            assert rolling_seen == [mode]

            # 4. Multimodal batched path (`generate_batch(..., images=...)` -> `batched_multimodal_generate`)
            mm_seen: list[str] = []

            def _spy_mm(**kw: Any):
                mm_seen.append(str(kw.get("gdn_state_mode")))
                return [
                    SimpleNamespace(prompt_tokens=4, generated_ids=[], hit_max_tokens=False, telemetry=None),
                    SimpleNamespace(prompt_tokens=4, generated_ids=[], hit_max_tokens=False, telemetry=None),
                ], {"decode_path": "multimodal"}

            monkeypatch.setattr(q3_engine_mod, "batched_multimodal_generate", _spy_mm)
            monkeypatch.setattr(eng, "_ensure_vision_model", lambda: SimpleNamespace())
            eng.generate_batch(
                ["img1", "img2"],
                images=[None, None],
                max_tokens=4,
                batch_size=2,
                speculative=False,
            )
            assert mm_seen == [mode]
    finally:
        mx.set_default_device(prev)
