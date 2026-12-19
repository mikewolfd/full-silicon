"""Pure-CPU regression suite for `fs-wpsm`: unified grammar stop/accepting finish-reason helper.

Covers:
1. `grammar_is_clean_stop` and `resolve_grammar_termination` full truth table + real `llguidance` matchers.
2. `fast-ocr` `FastOvisOCREngine`: both `B=1` `ocr_image` and batched `ocr_images` KIE (`schema_seq[i] is not None`),
   including post-cap loop recovery firing on repeating KIE cap-hit tails.
3. `fast-qwen3`: `batched_multimodal_generate`, `FastQwen3Engine` (single & batched wave), and `run_qwen3_decode_rolling`.
4. `fast-qwen4`: `FastQwen4Engine` (`generate`, `ff_splice`, two-pass chat, streaming) and `FastQwen4RollingEngine`
   (upfront FF, mid-FF, `_apply_sampled_token`, `continue_b1_state`).
5. `fast-gpt-oss`: `FastGptOssEngine` (`mode="b1"` Case 1/2 and `mode="batched"` wave + `b1_tail_mode`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

import fast_shared
from fast_shared.grammar import (
    GrammarHelper,
    grammar_is_accepting,
    grammar_is_clean_stop,
    resolve_grammar_termination,
)


@pytest.fixture(autouse=True)
def _force_mlx_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Shared configurable test matcher / grammar doubles
# ---------------------------------------------------------------------------


class _ScriptedMatcher:
    """Configurable matcher double covering accepting, non-accepting, error, FF, and consume-fail states."""

    def __init__(
        self,
        *,
        stop_after: int = 2,
        accepting_on_stop: bool = True,
        accepting_always: bool = False,
        fail_consume_at: int | None = None,
        ff_at: dict[int, list[int]] | None = None,
        fail_ff_consume: bool = False,
        stop_after_ff: bool = False,
        accepting_after_ff: bool = False,
        is_err: bool = False,
        initial_stopped: bool = False,
        initial_accepting: bool = False,
        vocab_size: int = 320,
    ) -> None:
        self.stop_after = int(stop_after)
        self.accepting_on_stop = bool(accepting_on_stop)
        self.accepting_always = bool(accepting_always)
        self.fail_consume_at = fail_consume_at
        self.ff_at = {int(k): list(v) for k, v in (ff_at or {}).items()}
        self.fail_ff_consume = bool(fail_ff_consume)
        self.stop_after_ff = bool(stop_after_ff)
        self.accepting_after_ff = bool(accepting_after_ff)
        self._is_err = bool(is_err)
        self._stopped = bool(initial_stopped)
        self._accepting = bool(initial_accepting)
        self.vocab_size = int(vocab_size)
        self.consumed: list[int] = []
        self._ff_used: set[int] = set()
        self._in_ff_stop = False

    def is_stopped(self) -> bool:
        return self._stopped

    def is_accepting(self) -> bool:
        if self.accepting_always:
            return True
        return self._accepting

    def is_error(self) -> bool:
        return self._is_err

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        if self._stopped or not tokens:
            return False
        t = int(tokens[0])
        return 0 <= t < self.vocab_size

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        if not toks or self._stopped:
            return 0
        if len(toks) > 1 and self.fail_ff_consume:
            return 0
        # Single-token FF failure check if FF list had 1 token
        if self.fail_ff_consume and len(self.consumed) in self._ff_used and toks == self.ff_at.get(len(self.consumed)):
            return 0
        n = 0
        for tid in toks:
            if self.fail_consume_at is not None and len(self.consumed) == self.fail_consume_at:
                return n
            self.consumed.append(tid)
            n += 1
            if self.stop_after_ff and self._ff_used and len(self.consumed) >= max(self._ff_used) + len(
                self.ff_at.get(max(self._ff_used), [])
            ):
                self._stopped = True
                self._accepting = self.accepting_after_ff
                self._in_ff_stop = True
                break
            if len(self.consumed) >= self.stop_after:
                self._stopped = True
                self._accepting = self.accepting_on_stop
                break
        return n

    def consume_token(self, tok: int) -> bool:
        return self.try_consume_tokens([int(tok)]) == 1

    def consume_tokens(self, toks: Sequence[int]) -> bool:
        tlist = [int(t) for t in toks]
        return self.try_consume_tokens(tlist) == len(tlist)

    def compute_ff_tokens(self) -> list[int]:
        pos = len(self.consumed)
        if pos in self.ff_at and pos not in self._ff_used:
            self._ff_used.add(pos)
            return list(self.ff_at[pos])
        return []

    def can_rollback(self, count: int) -> bool:
        return 0 <= int(count) <= len(self.consumed)

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n < 0 or n > len(self.consumed):
            return False
        if n > 0:
            del self.consumed[-n:]
            self._stopped = False
            self._accepting = False
        return True

    def deep_copy(self) -> "_ScriptedMatcher":
        c = _ScriptedMatcher(
            stop_after=self.stop_after,
            accepting_on_stop=self.accepting_on_stop,
            accepting_always=self.accepting_always,
            fail_consume_at=self.fail_consume_at,
            ff_at=self.ff_at,
            fail_ff_consume=self.fail_ff_consume,
            stop_after_ff=self.stop_after_ff,
            accepting_after_ff=self.accepting_after_ff,
            is_err=self._is_err,
            initial_stopped=self._stopped,
            initial_accepting=self._accepting,
            vocab_size=self.vocab_size,
        )
        c.consumed = list(self.consumed)
        c._ff_used = set(self._ff_used)
        return c


class _ScriptedGrammar:
    """Minimal `GrammarHelper`-compatible duck-type wrapping a `_ScriptedMatcher` factory."""

    def __init__(
        self,
        matcher_factory: Any,
        *,
        pick_seq: Sequence[int],
        upfront_ff: Sequence[int] = (),
        eos_token_id: int = 0,
        vocab_size: int = 320,
        valid_seq: bool = False,
        schema_obj: dict[str, Any] | None = None,
    ) -> None:
        self._factory = matcher_factory
        self._pick_seq = [int(t) for t in pick_seq]
        self.upfront_ff = [int(t) for t in upfront_ff]
        self.eos_token_id = int(eos_token_id)
        self.ltok = SimpleNamespace(vocab_size=int(vocab_size))
        self.new_to_old = np.arange(vocab_size, dtype=np.int32)
        self.schema_obj = schema_obj
        self._valid_seq = bool(valid_seq)
        self.last_matcher: _ScriptedMatcher | None = None
        self._pick_idx = 0

    def new_matcher(self, *, consume_upfront: bool = True) -> _ScriptedMatcher:
        self._pick_idx = 0
        m = self._factory()
        if consume_upfront and self.upfront_ff:
            m.consume_tokens(self.upfront_ff)
        self.last_matcher = m
        return m

    def pick_valid_token(
        self,
        matcher: Any,
        logits_1d: Any,
        argmax_idx: int,
        **_kwargs: Any,
    ) -> tuple[int, bool]:
        _ = (matcher, logits_1d, argmax_idx)
        idx = self._pick_idx
        self._pick_idx += 1
        if idx < len(self._pick_seq):
            return int(self._pick_seq[idx]), False
        return int(self.eos_token_id), True

    def validate_token_sequence(self, _full_ids: Sequence[int]) -> bool:
        return self._valid_seq

    def has_any_allowed(self, matcher: Any) -> bool:
        return not matcher.is_stopped()


# ---------------------------------------------------------------------------
# 1. Core helpers truth table & real `llguidance` behavior
# ---------------------------------------------------------------------------


def test_grammar_is_clean_stop_and_resolve_termination_truth_table() -> None:
    """Verify every truth-table row, lazy exports, missing-method safety, and real `llguidance` matchers."""
    assert fast_shared.grammar_is_accepting is grammar_is_accepting
    assert fast_shared.grammar_is_clean_stop is grammar_is_clean_stop
    assert fast_shared.resolve_grammar_termination is resolve_grammar_termination

    class _Stub:
        def __init__(self, stopped: bool, accepting: bool | None = None, error: bool = False) -> None:
            self._s = stopped
            self._a = accepting
            self._e = error

        def is_stopped(self) -> bool:
            return self._s

        def is_error(self) -> bool:
            return self._e

    class _StubWithAccept(_Stub):
        def is_accepting(self) -> bool:
            assert self._a is not None
            return self._a

    class _NoMethods:
        pass

    # `grammar_is_accepting` checks (fail-closed on None, missing method, error, non-accepting)
    assert grammar_is_accepting(None) is False
    assert grammar_is_accepting(_NoMethods()) is False
    assert grammar_is_accepting(_Stub(stopped=True)) is False
    assert grammar_is_accepting(_StubWithAccept(stopped=False, accepting=False)) is False
    assert grammar_is_accepting(_StubWithAccept(stopped=False, accepting=True, error=True)) is False
    assert grammar_is_accepting(_StubWithAccept(stopped=True, accepting=True, error=True)) is False
    assert grammar_is_accepting(_StubWithAccept(stopped=False, accepting=True, error=False)) is True
    assert grammar_is_accepting(_StubWithAccept(stopped=True, accepting=True, error=False)) is True

    # `grammar_is_clean_stop` checks
    assert grammar_is_clean_stop(None) is False
    assert grammar_is_clean_stop(_NoMethods()) is False
    assert grammar_is_clean_stop(_Stub(stopped=True)) is False  # missing is_accepting -> fail-closed
    assert grammar_is_clean_stop(_Stub(stopped=False)) is False
    assert grammar_is_clean_stop(_StubWithAccept(stopped=False, accepting=False)) is False
    assert grammar_is_clean_stop(_StubWithAccept(stopped=False, accepting=True)) is False
    assert grammar_is_clean_stop(_StubWithAccept(stopped=True, accepting=False)) is False
    assert grammar_is_clean_stop(_StubWithAccept(stopped=True, accepting=True, error=True)) is False
    assert grammar_is_clean_stop(_StubWithAccept(stopped=True, accepting=True, error=False)) is True

    m_acc_stop = _StubWithAccept(stopped=True, accepting=True)
    m_nonacc_stop = _StubWithAccept(stopped=True, accepting=False)
    m_acc_active = _StubWithAccept(stopped=False, accepting=True)
    m_nonacc_active = _StubWithAccept(stopped=False, accepting=False)
    m_err_stop = _StubWithAccept(stopped=True, accepting=True, error=True)
    m_no_acc = _Stub(stopped=True)

    # Accepting stop before & on cap -> "stop"; strictly over cap (clipped upfront_ff) -> "length"
    assert resolve_grammar_termination(m_acc_stop, emitted_len=5, max_tokens=10, hit_eos=False) == "stop"
    assert resolve_grammar_termination(m_acc_stop, emitted_len=10, max_tokens=10, hit_eos=False) == "stop"
    assert resolve_grammar_termination(m_acc_stop, emitted_len=11, max_tokens=10, hit_eos=False) == "length"
    assert resolve_grammar_termination(m_acc_stop, emitted_len=0, max_tokens=0, hit_eos=False) == "stop"

    # Non-accepting stop (at cap AND before cap) -> "length" (never silent "stop")
    assert resolve_grammar_termination(m_nonacc_stop, emitted_len=10, max_tokens=10, hit_eos=False) == "length"
    assert resolve_grammar_termination(m_nonacc_stop, emitted_len=4, max_tokens=10, hit_eos=False) == "length"

    # Cap hit on active matcher -> "length"
    assert resolve_grammar_termination(m_nonacc_active, emitted_len=10, max_tokens=10, hit_eos=False) == "length"
    assert resolve_grammar_termination(m_acc_active, emitted_len=10, max_tokens=10, hit_eos=False) == "length"

    # Failed consume -> ALWAYS "length" even if matcher looks stopped/accepting or hit_eos=True
    assert (
        resolve_grammar_termination(m_acc_stop, emitted_len=5, max_tokens=10, hit_eos=False, consume_ok=False)
        == "length"
    )
    assert (
        resolve_grammar_termination(m_acc_active, emitted_len=5, max_tokens=10, hit_eos=True, consume_ok=False)
        == "length"
    )

    # EOS + accepting -> "stop"; EOS + non-accepting (e.g. dead-end `pick_valid_token` fallback) -> "length"!
    assert resolve_grammar_termination(m_acc_active, emitted_len=5, max_tokens=10, hit_eos=True) == "stop"
    assert resolve_grammar_termination(m_acc_stop, emitted_len=5, max_tokens=10, hit_eos=True) == "stop"
    assert resolve_grammar_termination(m_nonacc_active, emitted_len=5, max_tokens=10, hit_eos=True) == "length"
    assert resolve_grammar_termination(m_nonacc_stop, emitted_len=5, max_tokens=10, hit_eos=True) == "length"
    assert resolve_grammar_termination(m_nonacc_active, emitted_len=11, max_tokens=10, hit_eos=True) == "length"

    # Errored / missing-`is_accepting` matchers -> fail-closed "length" (even on hit_eos=True)
    assert resolve_grammar_termination(m_err_stop, emitted_len=5, max_tokens=10, hit_eos=False) == "length"
    assert resolve_grammar_termination(m_err_stop, emitted_len=5, max_tokens=10, hit_eos=True) == "length"
    assert resolve_grammar_termination(m_no_acc, emitted_len=5, max_tokens=10, hit_eos=False) == "length"
    assert resolve_grammar_termination(m_no_acc, emitted_len=5, max_tokens=10, hit_eos=True) == "length"
    assert resolve_grammar_termination(m_no_acc, emitted_len=10, max_tokens=10, hit_eos=False) == "length"

    # `None` matcher (unconstrained)
    assert resolve_grammar_termination(None, emitted_len=5, max_tokens=10, hit_eos=True) == "stop"
    assert resolve_grammar_termination(None, emitted_len=10, max_tokens=10, hit_eos=True) == "stop"
    assert resolve_grammar_termination(None, emitted_len=10, max_tokens=10, hit_eos=False) == "length"
    assert resolve_grammar_termination(None, emitted_len=5, max_tokens=10, hit_eos=False) == "length"
    assert resolve_grammar_termination(None, emitted_len=11, max_tokens=10, hit_eos=True) == "length"

    # Real `llguidance` `LLMatcher` sanity check (byte tokenizer)
    import llguidance

    ltok = llguidance.LLTokenizer("byte")
    gram = llguidance.JsonCompiler(whitespace_flexible=True).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"],
                "additionalProperties": False,
            }
        )
    )
    m_real_ok = llguidance.LLMatcher(ltok, gram)
    assert m_real_ok.consume_tokens(ltok.tokenize_str('{"a": 1}'))
    assert grammar_is_clean_stop(m_real_ok) is True
    assert resolve_grammar_termination(m_real_ok, emitted_len=8, max_tokens=8, hit_eos=False) == "stop"

    # Real `llguidance` non-accepting prefix (`'{"a":'`) with `hit_eos=True` (dead-end fallback) -> "length"!
    m_real_trunc = llguidance.LLMatcher(ltok, gram)
    assert m_real_trunc.consume_tokens(ltok.tokenize_str('{"a":'))
    assert m_real_trunc.is_error() is False
    assert m_real_trunc.is_accepting() is False
    assert grammar_is_accepting(m_real_trunc) is False
    assert grammar_is_clean_stop(m_real_trunc) is False
    assert resolve_grammar_termination(m_real_trunc, emitted_len=5, max_tokens=5, hit_eos=False) == "length"
    assert resolve_grammar_termination(m_real_trunc, emitted_len=5, max_tokens=16, hit_eos=True) == "length"

    # Real `llguidance` accepting-but-unstopped integer (`"12"`) with `hit_eos=True` -> "stop"; `hit_eos=False` -> "length"
    gram_int = llguidance.JsonCompiler(whitespace_flexible=True).compile(json.dumps({"type": "integer"}))
    m_real_int = llguidance.LLMatcher(ltok, gram_int)
    assert m_real_int.consume_tokens(ltok.tokenize_str("12"))
    assert m_real_int.is_stopped() is False
    assert m_real_int.is_accepting() is True
    assert grammar_is_accepting(m_real_int) is True
    assert grammar_is_clean_stop(m_real_int) is False
    assert resolve_grammar_termination(m_real_int, emitted_len=2, max_tokens=16, hit_eos=True) == "stop"
    assert resolve_grammar_termination(m_real_int, emitted_len=2, max_tokens=2, hit_eos=False) == "length"

    # Poisoned / InternalError matcher: is_stopped() == True, is_accepting() == False
    m_real_err = llguidance.LLMatcher(ltok, gram)
    assert m_real_err.consume_tokens(ltok.tokenize_str('{"a":'))
    assert m_real_err.consume_token(ltok.eos_token) is False
    assert m_real_err.is_stopped() is True
    assert m_real_err.is_accepting() is False
    assert grammar_is_clean_stop(m_real_err) is False
    assert resolve_grammar_termination(m_real_err, emitted_len=5, max_tokens=16, hit_eos=False) == "length"
    assert resolve_grammar_termination(m_real_err, emitted_len=5, max_tokens=16, hit_eos=True) == "length"


# ---------------------------------------------------------------------------
# 2. `fast-ocr`: `ovis_engine.py` B=1 `ocr_image` & batched KIE `ocr_images`
# ---------------------------------------------------------------------------


def _make_minimal_ovis_engine(monkeypatch: pytest.MonkeyPatch, vocab_size: int = 320):
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from fast_qwen3.model import FastQwen3Model, Qwen3Config
    from fast_shared.vision_preprocess import QwenVisionInputs

    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=vocab_size,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
    )
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim
    mx.random.seed(11)

    def rw(o: int, i: int) -> mx.array:
        return (mx.random.normal((o, i)) * 0.03).astype(mx.bfloat16)

    weights = {
        "model.embed_tokens.weight": rw(vocab_size, h),
        "model.norm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.input_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.linear_attn.in_proj_qkv.weight": rw(conv_dim, h),
        "model.layers.0.linear_attn.in_proj_z.weight": rw(v_dim, h),
        "model.layers.0.linear_attn.in_proj_b.weight": rw(cfg.linear_num_value_heads, h),
        "model.layers.0.linear_attn.in_proj_a.weight": rw(cfg.linear_num_value_heads, h),
        "model.layers.0.linear_attn.out_proj.weight": rw(h, v_dim),
        "model.layers.0.linear_attn.conv1d.weight": (
            mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.03
        ).astype(mx.bfloat16),
        "model.layers.0.linear_attn.dt_bias": mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5,
        "model.layers.0.linear_attn.A_log": mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16),
        "model.layers.0.linear_attn.norm.weight": mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": rw(inter, h),
        "model.layers.0.mlp.up_proj.weight": rw(inter, h),
        "model.layers.0.mlp.down_proj.weight": rw(h, inter),
        "model.layers.1.input_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.1.post_attention_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.1.self_attn.q_proj.weight": rw(2 * q_dim, h),
        "model.layers.1.self_attn.k_proj.weight": rw(kv_dim, h),
        "model.layers.1.self_attn.v_proj.weight": rw(kv_dim, h),
        "model.layers.1.self_attn.o_proj.weight": rw(h, q_dim),
        "model.layers.1.self_attn.q_norm.weight": mx.ones((cfg.head_dim,), dtype=mx.bfloat16),
        "model.layers.1.self_attn.k_norm.weight": mx.ones((cfg.head_dim,), dtype=mx.bfloat16),
        "model.layers.1.mlp.gate_proj.weight": rw(inter, h),
        "model.layers.1.mlp.up_proj.weight": rw(inter, h),
        "model.layers.1.mlp.down_proj.weight": rw(h, inter),
    }
    mx.eval(*weights.values())
    model = FastQwen3Model(cfg, weights)

    eos_id = 2

    class _ToyTok:
        vocab_size = 320
        eos_token_id = eos_id
        stop_token_ids = frozenset({eos_id})
        _map = {
            10: '{"a":',
            11: '"ok"',
            12: "}",
            13: '"trunc',
            14: "x",
            15: "y",
            16: "z",
            17: "w",
        }

        def encode(self, _text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [20, 21]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return "".join(self._map.get(int(i), "a") for i in ids)

        def llguidance_tokenizer(self) -> object:
            return object()

    class _StubVision:
        spatial_merge_size = 2

        def __call__(self, _px: mx.array, _grid: list[tuple[int, int, int]]) -> mx.array:
            return mx.zeros((4, h), dtype=mx.float32)

    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.model_dir = Path("toy-ovis")
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    eng.output_format = "raw"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 0
    eng.max_tokens = 32
    eng.loop_breaker = False
    eng.image_token_id = 5
    eng.vision_start_token_id = 3
    eng.vision_end_token_id = 4
    eng.video_token_id = 6
    eng.tokenizer = _ToyTok()  # type: ignore[assignment]
    eng.vocab_remap = None  # type: ignore[assignment]
    eng._new_to_old = np.arange(vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng.vision_model = _StubVision()  # type: ignore[assignment]
    eng.lm = model
    eng._vision_prepass = None
    eng._prev_mlx_memory_limit = None
    eng._prev_mlx_cache_limit = None
    eng._build_prompt_ids = lambda num_vis, _inst: [1, 3] + ([5] * num_vis) + [4, 7]  # type: ignore[method-assign]
    monkeypatch.setattr(
        "fast_ocr.ovis_engine.build_qwen_vision_inputs",
        lambda _img, **_kw: QwenVisionInputs(
            pixel_values=np.zeros((1, 4, 4, 3), dtype=np.float32),
            grid_thw=(1, 4, 4),
            resized_height=56,
            resized_width=56,
            num_visual_tokens=4,
        ),
    )
    return eng


def test_fast_ocr_ovis_b1_and_batched_kie_finish_reason_and_post_cap_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fast-ocr` B=1 `ocr_image` and batched KIE `ocr_images` never mask truncation as 'stop'
    and trigger post-cap loop recovery on repeating KIE cap-hit tails."""
    from fast_ocr.types import OCRResult, OCRTimings
    from fast_qwen3.multimodal_batch import BatchedMMItemResult

    eng = _make_minimal_ovis_engine(monkeypatch)
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    schema_str = json.dumps(
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": False,
        }
    )

    # 2a-i. B=1 `ocr_image`: non-accepting stopped matcher at cap -> finish_reason == "length"
    monkeypatch.setattr(
        "fast_ocr.ovis_engine.GrammarHelper",
        lambda *_a, **_kw: _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=3, accepting_on_stop=False),
            pick_seq=[10, 13, 14],
            eos_token_id=2,
        ),
    )
    res_nonacc = eng.ocr_image(img, schema=schema_str, max_tokens=3, auto_loop_recover=False)
    assert res_nonacc.finish_reason == "length"

    # 2a-ii. B=1 `ocr_image`: failed `consume_tokens_non_poisoning` before cap -> finish_reason == "length"
    monkeypatch.setattr(
        "fast_ocr.ovis_engine.GrammarHelper",
        lambda *_a, **_kw: _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=5, accepting_on_stop=True, fail_consume_at=1),
            pick_seq=[10, 13, 14],
            eos_token_id=2,
        ),
    )
    res_fail_consume = eng.ocr_image(img, schema=schema_str, max_tokens=8, auto_loop_recover=False)
    assert res_fail_consume.finish_reason == "length"

    # 2a-iii. B=1 `ocr_image`: clean accepting stop -> finish_reason == "stop"
    monkeypatch.setattr(
        "fast_ocr.ovis_engine.GrammarHelper",
        lambda *_a, **_kw: _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=3, accepting_on_stop=True),
            pick_seq=[10, 11, 12],
            eos_token_id=2,
        ),
    )
    res_clean = eng.ocr_image(img, schema=schema_str, max_tokens=8, auto_loop_recover=False)
    assert res_clean.finish_reason == "stop"
    assert res_clean.raw_text == '{"a":"ok"}'

    # 2b. Batched KIE `ocr_images` with `schema_seq[i] is not None`:
    # - Item 0: cap hit (len==tok_cap=40) with incomplete JSON even if upstream passed hit_max_tokens=False -> "length"
    # - Item 1: valid exact-cap JSON (len==tok_cap=3 via separate call) -> "stop"
    # - Item 2: cap hit (len==tok_cap=40) with repeating 4-gram tail (tail_rep4 >= 0.35) -> fires post-cap loop recovery!
    monkeypatch.setattr(
        "fast_ocr.ovis_engine.GrammarHelper",
        lambda *_a, **_kw: SimpleNamespace(
            schema_obj=json.loads(schema_str),
            upfront_ff=[],
            eos_token_id=2,
        ),
    )

    non_repeating_trunc = [10, 13] + [20 + i for i in range(38)]  # 40 distinct tokens -> tail_rep4 == 0
    repeating_trunc = [10, 13] + ([14, 15, 16, 17] * 9) + [14, 15]  # 40 tokens, period-4 tail -> tail_rep4 >= 0.9

    def _fake_batched_mm(**_kw: Any):
        return (
            [
                BatchedMMItemResult(
                    generated_ids=non_repeating_trunc,
                    prompt_tokens=12,
                    hit_eos=False,
                    hit_max_tokens=False,  # Deliberately simulate legacy silent mask!
                    vit_ms=1.0,
                    prefill_ms=1.0,
                    decode_ms=2.0,
                    evicted_loop=None,
                    finish_reason="stop",
                ),
                BatchedMMItemResult(
                    generated_ids=repeating_trunc,
                    prompt_tokens=12,
                    hit_eos=False,
                    hit_max_tokens=False,  # Deliberately simulate legacy silent mask!
                    vit_ms=1.0,
                    prefill_ms=1.0,
                    decode_ms=2.0,
                    evicted_loop=None,
                    finish_reason="stop",
                ),
            ],
            {"waves": 1},
        )

    monkeypatch.setattr("fast_ocr.ovis_engine.batched_multimodal_generate", _fake_batched_mm)
    retry_calls: list[dict[str, Any]] = []

    def _spy_ocr_image(_src: Any, **kw: Any) -> OCRResult:
        retry_calls.append(dict(kw))
        return OCRResult(
            text='{"a":"ok"}',
            raw_text='{"a":"ok"}',
            initial_raw_text='{"a":"ok"}',
            backend_used="ovis:toy-ovis",
            page_index=int(kw.get("page_index", 0)),
            output_format="raw",
            finish_reason="stop",
            timings=OCRTimings(generated_tokens=3),
            metadata={},
        )

    monkeypatch.setattr(eng, "ocr_image", _spy_ocr_image)
    out_batch = eng.ocr_images(
        [img, img],
        schemas=[schema_str, schema_str],
        max_tokens=40,
        auto_loop_recover=True,
    )
    assert len(out_batch) == 2
    # Item 0: truncated non-repeating KIE item MUST report finish_reason == "length" (not "stop")!
    assert out_batch[0].finish_reason == "length"
    # Item 1: repeating KIE cap-hit MUST trigger post-cap loop recovery!
    assert len(retry_calls) == 1
    assert retry_calls[0]["_post_cap_retries"] == 1
    assert retry_calls[0]["_loop_retry_depth"] == 1
    assert out_batch[1].finish_reason == "stop"
    assert "loop_recovery" in out_batch[1].metadata

    # Valid exact-cap KIE completion (`len(gen_ids) == tok_cap`, valid schema JSON) MUST keep "stop"!
    # Use B=2 (`[img, img]`) so `ocr_images` genuinely executes the batched `ovis_engine.py:5179` path (not B=1)!
    retry_calls.clear()
    batched_hits = [0]

    def _fake_batched_exact_valid(**_kw: Any):
        batched_hits[0] += 1
        return (
            [
                BatchedMMItemResult(
                    generated_ids=[10, 11, 12],
                    prompt_tokens=12,
                    hit_eos=False,
                    hit_max_tokens=False,
                    vit_ms=1.0,
                    prefill_ms=1.0,
                    decode_ms=2.0,
                    evicted_loop=None,
                    finish_reason="stop",
                ),
                BatchedMMItemResult(
                    generated_ids=[10, 13, 14],
                    prompt_tokens=12,
                    hit_eos=False,
                    hit_max_tokens=False,
                    vit_ms=1.0,
                    prefill_ms=1.0,
                    decode_ms=2.0,
                    evicted_loop=None,
                    finish_reason="stop",
                ),
            ],
            {"waves": 1},
        )

    monkeypatch.setattr("fast_ocr.ovis_engine.batched_multimodal_generate", _fake_batched_exact_valid)
    out_exact_valid = eng.ocr_images(
        [img, img],
        schemas=[schema_str, schema_str],
        max_tokens=3,
        auto_loop_recover=False,
    )
    assert batched_hits[0] == 1 and retry_calls == []
    assert out_exact_valid[0].raw_text == '{"a":"ok"}'
    assert out_exact_valid[0].finish_reason == "stop"
    assert out_exact_valid[1].finish_reason == "length"

    # 2c. Real `GrammarHelper.validate_token_sequence` path (`ovis_engine.py:5179`) with real `llguidance`!
    import llguidance

    ltok_real = llguidance.LLTokenizer("byte")
    gram_real = llguidance.JsonCompiler(whitespace_flexible=True).compile(schema_str)
    gh_real = GrammarHelper.__new__(GrammarHelper)
    gh_real._llguidance = llguidance
    gh_real.ltok = ltok_real
    gh_real.gram = gram_real
    gh_real.schema_obj = json.loads(schema_str)
    gh_real.upfront_ff = []
    gh_real.eos_token_id = ltok_real.eos_token
    valid_bytes_ids = list(ltok_real.tokenize_str('{"a":"ok"}'))
    trunc_bytes_ids = list(ltok_real.tokenize_str('{"a":"ok  '))
    assert len(valid_bytes_ids) == 10 and len(trunc_bytes_ids) == 10

    monkeypatch.setattr("fast_ocr.ovis_engine.GrammarHelper", lambda *_a, **_kw: gh_real)
    monkeypatch.setattr(
        eng.tokenizer,
        "decode",
        lambda ids, skip_special_tokens=True: ltok_real.decode_str(list(ids)),
    )
    batched_real_hits = [0]

    def _fake_batched_real_val(**_kw: Any):
        batched_real_hits[0] += 1
        return (
            [
                BatchedMMItemResult(
                    generated_ids=valid_bytes_ids,
                    prompt_tokens=12,
                    hit_eos=False,
                    hit_max_tokens=False,
                    vit_ms=1.0,
                    prefill_ms=1.0,
                    decode_ms=2.0,
                    evicted_loop=None,
                    finish_reason="stop",
                ),
                BatchedMMItemResult(
                    generated_ids=trunc_bytes_ids,
                    prompt_tokens=12,
                    hit_eos=False,
                    hit_max_tokens=False,
                    vit_ms=1.0,
                    prefill_ms=1.0,
                    decode_ms=2.0,
                    evicted_loop=None,
                    finish_reason="stop",
                ),
            ],
            {"waves": 1},
        )

    monkeypatch.setattr("fast_ocr.ovis_engine.batched_multimodal_generate", _fake_batched_real_val)
    out_real_val = eng.ocr_images(
        [img, img],
        schemas=[schema_str, schema_str],
        max_tokens=len(valid_bytes_ids),
        auto_loop_recover=False,
    )
    assert batched_real_hits[0] == 1 and retry_calls == []
    assert out_real_val[0].finish_reason == "stop"    # real `validate_token_sequence` -> True
    assert out_real_val[1].finish_reason == "length"  # real `validate_token_sequence` -> False


# ---------------------------------------------------------------------------
# 3. `fast-qwen3`: `multimodal_batch.py` (`batched_multimodal_generate`)
# ---------------------------------------------------------------------------


def test_fast_qwen3_multimodal_batch_grammar_finish_reason() -> None:
    """Verify `batched_multimodal_generate` classifies clean stop, non-accepting stop,
    failed consume, post-FF non-accepting stop, and EOS+non-accepting accurately."""
    from fast_qwen3.multimodal_batch import batched_multimodal_generate

    vocab_sz = 32
    eos_id = 0
    pad_id = 1
    img_tok = 2

    @dataclass
    class _Cfg:
        hidden_size: int = 8
        rot_dims: int = 4
        rope_theta: float = 10000.0
        mrope_section: tuple[int, int, int] = (1, 1, 1)

    class _SimpleMockLM:
        def __init__(self) -> None:
            self.cfg = _Cfg()
            self.vocab_n = vocab_sz

        def make_cache(self, **_kw: Any) -> list[Any]:
            return [SimpleNamespace(offset=0)]

        def embed_tokens(self, ids: mx.array) -> mx.array:
            b, s = int(ids.shape[0]), int(ids.shape[1])
            out = np.zeros((b, s, 8), dtype=np.float32)
            out[:, :, 0] = np.asarray(ids, dtype=np.float32)
            return mx.array(out, dtype=mx.bfloat16)

        def forward_hidden(
            self,
            tokens: mx.array | None,
            cache: list[Any],
            *,
            inputs_embeds: mx.array | None = None,
            **_kw: Any,
        ) -> mx.array:
            embeds = inputs_embeds if inputs_embeds is not None else self.embed_tokens(tokens)  # type: ignore[arg-type]
            cache[0].offset += int(embeds.shape[1])
            return embeds

        def forward_hidden_from_embeds(self, embeds: mx.array, cache: list[Any], **_kw: Any) -> mx.array:
            cache[0].offset += int(embeds.shape[1])
            return embeds

        def precompute_rope_trig(self, pos: mx.array) -> tuple[mx.array, mx.array]:
            b, s = int(pos.shape[0]), int(pos.shape[1])
            return (
                mx.ones((b, 1, s, self.cfg.rot_dims), dtype=mx.bfloat16),
                mx.zeros((b, 1, s, self.cfg.rot_dims), dtype=mx.bfloat16),
            )

        def project_logits(self, hidden: mx.array) -> mx.array:
            b, s, _ = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
            logits = np.full((b, s, vocab_sz), -10.0, dtype=np.float32)
            logits[:, :, 10] = 10.0
            return mx.array(logits, dtype=mx.bfloat16)

    class _Tok:
        vocab_size = vocab_sz

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return ",".join(str(int(t)) for t in ids)

    grammars = [
        # 0: clean accepting stop before cap
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=True, vocab_size=vocab_sz),
            pick_seq=[10, 11],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
        # 1: non-accepting stop right at cap (max_tokens=4)
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=4, accepting_on_stop=False, vocab_size=vocab_sz),
            pick_seq=[10, 11, 12, 13],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
        # 2: non-accepting stop BEFORE cap (at 2 < 4)
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=False, vocab_size=vocab_sz),
            pick_seq=[10, 11],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
        # 3: failed consume_tokens_non_poisoning before cap
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=4, accepting_on_stop=True, fail_consume_at=1, vocab_size=vocab_sz),
            pick_seq=[10, 11, 12],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
        # 4: post-FF non-accepting stop (1 sampled + 2 FF -> stopped non-accepting)
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(
                stop_after=10,
                ff_at={1: [14, 15]},
                stop_after_ff=True,
                accepting_after_ff=False,
                vocab_size=vocab_sz,
            ),
            pick_seq=[10],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
        # 5: EOS while matcher is non-accepting (NOT errored; simulates dead-end `pick_valid_token` fallback) -> "length"
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=10, accepting_on_stop=False, is_err=False, vocab_size=vocab_sz),
            pick_seq=[10, eos_id],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
        # 6: EOS while accepting -> clean "stop"
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=10, accepting_always=True, vocab_size=vocab_sz),
            pick_seq=[10, eos_id],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
        # 7: post-FF stop token on non-accepting matcher -> "length" AND `hit_eos == False` (`multimodal_batch.py:1057`)
        _ScriptedGrammar(
            lambda: _ScriptedMatcher(
                stop_after=10,
                ff_at={1: [14, eos_id]},
                accepting_on_stop=False,
                vocab_size=vocab_sz,
            ),
            pick_seq=[10],
            eos_token_id=eos_id,
            vocab_size=vocab_sz,
        ),
    ]

    n = len(grammars)
    res, _stats = batched_multimodal_generate(
        lm=_SimpleMockLM(),
        vision_model=None,
        tokenizer=_Tok(),
        images_per_item=[None] * n,
        prompt_builder=lambda i, _vc: ([3, 4, 5 + i], []),
        image_token_id=img_tok,
        new_to_old=np.arange(vocab_sz, dtype=np.int32),
        old_to_new=None,
        grammars=grammars,
        rolling=False,
        compact_active=False,
        max_tokens=4,
        batch_size=n,
        stop_ids=frozenset({eos_id}),
        pad_token_id=pad_id,
    )

    assert [r.finish_reason for r in res] == [
        "stop",    # 0: clean accepting stop
        "length",  # 1: non-accepting stop at cap
        "length",  # 2: non-accepting stop before cap
        "length",  # 3: failed consume
        "length",  # 4: post-FF non-accepting stop
        "length",  # 5: EOS + non-accepting (non-errored) matcher
        "stop",    # 6: EOS + accepting
        "length",  # 7: post-FF EOS + non-accepting matcher
    ]
    assert [r.hit_max_tokens for r in res] == [False, True, True, True, True, True, False, True]
    assert res[5].hit_eos is False
    assert res[6].hit_eos is True
    assert res[7].hit_eos is False


# ---------------------------------------------------------------------------
# 4. `fast-qwen3`: `engine.py` (batched wave & single) + `rolling.py`
# ---------------------------------------------------------------------------


def test_fast_qwen3_engine_and_rolling_grammar_finish_reason() -> None:
    """Verify `FastQwen3Engine` batched/single and `run_qwen3_decode_rolling` report 'length'
    on non-accepting stops and failed consumes while keeping 'stop' on valid accepting stops."""
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.model import FastQwen3Model, Qwen3Config
    from fast_qwen3.rolling import run_qwen3_decode_rolling

    vocab_sz = 64
    eos_id = 0
    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=vocab_sz,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
    )
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim
    mx.random.seed(29)

    def rw(o: int, i: int) -> mx.array:
        return (mx.random.normal((o, i)) * 0.03).astype(mx.bfloat16)

    weights = {
        "model.embed_tokens.weight": rw(vocab_sz, h),
        "model.norm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.input_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.linear_attn.in_proj_qkv.weight": rw(conv_dim, h),
        "model.layers.0.linear_attn.in_proj_z.weight": rw(v_dim, h),
        "model.layers.0.linear_attn.in_proj_b.weight": rw(cfg.linear_num_value_heads, h),
        "model.layers.0.linear_attn.in_proj_a.weight": rw(cfg.linear_num_value_heads, h),
        "model.layers.0.linear_attn.out_proj.weight": rw(h, v_dim),
        "model.layers.0.linear_attn.conv1d.weight": (
            mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.03
        ).astype(mx.bfloat16),
        "model.layers.0.linear_attn.dt_bias": mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5,
        "model.layers.0.linear_attn.A_log": mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16),
        "model.layers.0.linear_attn.norm.weight": mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": rw(inter, h),
        "model.layers.0.mlp.up_proj.weight": rw(inter, h),
        "model.layers.0.mlp.down_proj.weight": rw(h, inter),
        "model.layers.1.input_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.1.post_attention_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.1.self_attn.q_proj.weight": rw(2 * q_dim, h),
        "model.layers.1.self_attn.k_proj.weight": rw(kv_dim, h),
        "model.layers.1.self_attn.v_proj.weight": rw(kv_dim, h),
        "model.layers.1.self_attn.o_proj.weight": rw(h, q_dim),
        "model.layers.1.self_attn.q_norm.weight": mx.ones((cfg.head_dim,), dtype=mx.bfloat16),
        "model.layers.1.self_attn.k_norm.weight": mx.ones((cfg.head_dim,), dtype=mx.bfloat16),
        "model.layers.1.mlp.gate_proj.weight": rw(inter, h),
        "model.layers.1.mlp.up_proj.weight": rw(inter, h),
        "model.layers.1.mlp.down_proj.weight": rw(h, inter),
    }
    mx.eval(*weights.values())
    model = FastQwen3Model(cfg, weights)

    class _Tok:
        vocab_size = vocab_sz
        eos_token_id = eos_id
        stop_token_ids = frozenset({eos_id})
        backend_tokenizer = SimpleNamespace(get_vocab_size=lambda with_added_tokens=True: vocab_sz)

        def encode(self, _text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [2, 3, 4]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return '{"ok":true}' if list(ids) == [10, 11] else '{"ok":'

    eng = FastQwen3Engine(model=model, tokenizer=_Tok(), warmup=False, prefix_cache_mb=0)
    try:
        def _make_cases() -> list[_ScriptedGrammar]:
            return [
                # 0: valid accepting stop
                _ScriptedGrammar(
                    lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=True, vocab_size=vocab_sz),
                    pick_seq=[10, 11],
                    eos_token_id=eos_id,
                    vocab_size=vocab_sz,
                ),
                # 1: non-accepting stop at cap (max_tokens=4)
                _ScriptedGrammar(
                    lambda: _ScriptedMatcher(stop_after=4, accepting_on_stop=False, vocab_size=vocab_sz),
                    pick_seq=[10, 11, 12, 13],
                    eos_token_id=eos_id,
                    vocab_size=vocab_sz,
                ),
                # 2: non-accepting stop before cap
                _ScriptedGrammar(
                    lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=False, vocab_size=vocab_sz),
                    pick_seq=[10, 11],
                    eos_token_id=eos_id,
                    vocab_size=vocab_sz,
                ),
                # 3: failed consume_tokens_non_poisoning before cap
                _ScriptedGrammar(
                    lambda: _ScriptedMatcher(stop_after=4, accepting_on_stop=True, fail_consume_at=1, vocab_size=vocab_sz),
                    pick_seq=[10, 11, 12],
                    eos_token_id=eos_id,
                    vocab_size=vocab_sz,
                ),
                # 4: post-FF non-accepting stop
                _ScriptedGrammar(
                    lambda: _ScriptedMatcher(
                        stop_after=10,
                        ff_at={1: [14, 15]},
                        stop_after_ff=True,
                        accepting_after_ff=False,
                        vocab_size=vocab_sz,
                    ),
                    pick_seq=[10],
                    eos_token_id=eos_id,
                    vocab_size=vocab_sz,
                ),
            ]

        # 4a. Batched wave (`FastQwen3Engine._decode_wave_batched`)
        wave_grams = _make_cases()
        n_docs = len(wave_grams)
        wave_items = eng._decode_wave_batched(
            wave_prompt_ids=[[2, 3, 4 + i] for i in range(n_docs)],
            wave_suffix_ids=[[2, 3, 4 + i] for i in range(n_docs)],
            prefix_snap=None,
            grammars=wave_grams,
            schema_objs=[None] * n_docs,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            slot_seeds=[None] * n_docs,
            collect_telemetry=False,
        )
        assert [it.finish_reason for it in wave_items] == ["stop", "length", "length", "length", "length"]

        # 4b. Single-item decode (`FastQwen3Engine._decode_single`)
        single_clean = eng._decode_single(
            [2, 3, 4],
            prefix_snap=None,
            suffix_ids=[2, 3, 4],
            gram=_ScriptedGrammar(
                lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=True, vocab_size=vocab_sz),
                pick_seq=[10, 11],
                eos_token_id=eos_id,
                vocab_size=vocab_sz,
            ),
            schema_obj=None,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            thinking_budget=0,
            seed=None,
            collect_telemetry=False,
            speculative=False,
        )
        assert single_clean.finish_reason == "stop"

        single_fail = eng._decode_single(
            [2, 3, 4],
            prefix_snap=None,
            suffix_ids=[2, 3, 4],
            gram=_ScriptedGrammar(
                lambda: _ScriptedMatcher(stop_after=4, accepting_on_stop=True, fail_consume_at=0, vocab_size=vocab_sz),
                pick_seq=[10, 11],
                eos_token_id=eos_id,
                vocab_size=vocab_sz,
            ),
            schema_obj=None,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            thinking_budget=0,
            seed=None,
            collect_telemetry=False,
            speculative=False,
        )
        assert single_fail.finish_reason == "length"

        single_nonacc = eng._decode_single(
            [2, 3, 4],
            prefix_snap=None,
            suffix_ids=[2, 3, 4],
            gram=_ScriptedGrammar(
                lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=False, vocab_size=vocab_sz),
                pick_seq=[10, 11],
                eos_token_id=eos_id,
                vocab_size=vocab_sz,
            ),
            schema_obj=None,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            thinking_budget=0,
            seed=None,
            collect_telemetry=False,
            speculative=False,
        )
        assert single_nonacc.finish_reason == "length"

        # 4c. Rolling decode (`run_qwen3_decode_rolling`)
        roll_grams = _make_cases()
        roll_items, _rstats = run_qwen3_decode_rolling(
            model,
            eng.tokenizer,
            [[2, 3, 4 + i] for i in range(len(roll_grams))],
            roll_grams,
            [None] * len(roll_grams),
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=len(roll_grams),
            Cap=32,
            max_tokens=4,
            b1_mtp_handoff=False,
        )
        assert [it.finish_reason for it in roll_items] == ["stop", "length", "length", "length", "length"]
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 5. `fast-qwen4`: `engine.py` & `rolling.py`
# ---------------------------------------------------------------------------


def _make_qwen4_scripted_env(vocab_size: int = 48):
    from fast_qwen4 import FastQwen4Engine, Qwen4Config, Qwen4LanguageModel
    from fast_qwen4._head import HeadRows
    from fast_qwen4.chat import THINK_C, THINK_O

    eos_id = 0
    think_close_id = 1
    cfg = Qwen4Config(
        hidden_size=vocab_size,
        vocab_size=vocab_size,
        num_hidden_layers=0,
        layer_types=[],
        hc_lowrank=vocab_size,
        ple_layer_ids=[],
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=vocab_size,
    )

    import mlx.nn as nn

    class _IdMixer(nn.Module):
        def __call__(self, streams: mx.array, **kwargs: Any) -> mx.array:
            _ = kwargs
            return streams

    class _ScriptedQwen4Model(Qwen4LanguageModel):
        def __init__(self, script: Sequence[int]) -> None:
            super().__init__(cfg)
            self.active_vocab_size = vocab_size
            self.lm_head = HeadRows(mx.eye(vocab_size, dtype=mx.bfloat16))
            self.hyper_connection_mixer = _IdMixer()
            self._script = list(script)
            self._idx = 0

        def set_script(self, script: Sequence[int]) -> None:
            self._script = list(script)
            self._idx = 0

        def _next_logits_1d(self) -> mx.array:
            tok = self._script[self._idx] if self._idx < len(self._script) else eos_id
            self._idx += 1
            lg = mx.full((vocab_size,), -30.0, dtype=mx.bfloat16)
            lg[tok] = 30.0
            return lg

        def forward_hidden(self, inputs: mx.array, cache: Any, **kwargs: Any) -> mx.array:
            _ = (cache, kwargs)
            b = int(inputs.shape[0])
            rows = [self._next_logits_1d() for _ in range(b)]
            return mx.stack(rows, axis=0)[:, None, :]

        def forward_streams(self, inputs: mx.array, cache: Any, **kwargs: Any) -> mx.array:
            return self.forward_hidden(inputs, cache, **kwargs)

    class _ToyQwen4Tok:
        def __init__(self) -> None:
            self.vocab_size = vocab_size
            self.mapped_vocab_size = vocab_size
            self.eos_token_id = eos_id
            self.endoftext_id = eos_id
            self.bos_token_id = eos_id
            self.pad_token_id = eos_id
            self.stop_token_ids = frozenset({eos_id})
            self.think_open_id = 2
            self.think_close_id = think_close_id
            self.special_token_ids = {THINK_O: 2, THINK_C: think_close_id}

        def encode(self, text: str, allow_special: bool = False) -> list[int]:
            _ = allow_special
            if text == THINK_O:
                return [self.think_open_id]
            if text == THINK_C:
                return [self.think_close_id]
            return [5, 6]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return '{"a":1}' if list(ids) == [10, 11] else '{"a":'

        def apply_chat_template(
            self,
            messages: Sequence[dict[str, Any]],
            *,
            enable_thinking: bool = False,
            **_kw: Any,
        ) -> list[int]:
            _ = (messages, enable_thinking)
            return [5, 6]

    tok = _ToyQwen4Tok()
    model = _ScriptedQwen4Model([10, 11, 12, 13])
    eng = FastQwen4Engine(model=model, tokenizer=tok)
    return eng, model, tok


def test_fast_qwen4_engine_and_rolling_grammar_finish_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `FastQwen4Engine` (`generate`, `ff_splice`, two-pass chat, streaming) and
    `FastQwen4RollingEngine` (upfront FF, mid-FF, `_apply_sampled_token`, `continue_b1_state`)
    never report 'stop' on non-accepting stopped matchers."""
    from fast_qwen4.rolling import FastQwen4RollingEngine, Qwen4B1State, continue_b1_state

    eng, model, tok = _make_qwen4_scripted_env(vocab_size=48)
    try:
        # 5a. `FastQwen4Engine.generate`: non-accepting stop -> "length", clean stop -> "stop"
        helper_nonacc = _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=False, vocab_size=48),
            pick_seq=[10, 11, 12],
            eos_token_id=0,
            vocab_size=48,
        )
        monkeypatch.setattr(eng, "_get_grammar_helper", lambda *_a, **_kw: helper_nonacc)
        model.set_script([10, 11, 12])
        res_nonacc = eng.generate("p", json_schema={"type": "object"}, max_tokens=4, speculative=False, loop_abort=False)
        assert res_nonacc.finish_reason == "length"

        # 5b. `FastQwen4Engine.generate` with `ff_splice` non-accepting FF stop -> "length"
        helper_ff_nonacc = _ScriptedGrammar(
            lambda: _ScriptedMatcher(
                stop_after=10,
                ff_at={1: [14, 15]},
                stop_after_ff=True,
                accepting_after_ff=False,
                vocab_size=48,
            ),
            pick_seq=[10],
            eos_token_id=0,
            vocab_size=48,
        )
        monkeypatch.setattr(eng, "_get_grammar_helper", lambda *_a, **_kw: helper_ff_nonacc)
        model.set_script([10, 11])
        res_ff_nonacc = eng.generate(
            "p",
            json_schema={"type": "object"},
            max_tokens=6,
            speculative=False,
            loop_abort=False,
        )
        assert res_ff_nonacc.finish_reason == "length"

        # 5c. `FastQwen4Engine.generate`: clean accepting stop -> "stop"
        helper_clean = _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=True, vocab_size=48),
            pick_seq=[10, 11],
            eos_token_id=0,
            vocab_size=48,
        )
        monkeypatch.setattr(eng, "_get_grammar_helper", lambda *_a, **_kw: helper_clean)
        model.set_script([10, 11])
        res_clean = eng.generate("p", json_schema={"type": "object"}, max_tokens=4, speculative=False, loop_abort=False)
        assert res_clean.finish_reason == "stop"

        # 5c-ii. `FastQwen4Engine` post-loop fail-closed check: `is_err=True, accepting_always=True` AND
        # missing `is_accepting` at exact cap MUST stay "length" across `generate`, `chat`, and `generate_chat_stream`!
        class _NoAcceptQ4Matcher:
            def __init__(self) -> None:
                self._n = 0

            def is_stopped(self) -> bool:
                return False

            def is_error(self) -> bool:
                return False

            def validate_tokens(self, _toks: Sequence[int]) -> bool:
                return True

            def try_consume_tokens(self, toks: Sequence[int]) -> int:
                self._n += len(toks)
                return len(toks)

            def consume_tokens(self, toks: Sequence[int]) -> bool:
                self._n += len(toks)
                return True

            def compute_ff_tokens(self) -> list[int]:
                return []

        for bad_helper in (
            _ScriptedGrammar(
                lambda: _ScriptedMatcher(stop_after=10, accepting_always=True, is_err=True, vocab_size=48),
                pick_seq=[10],
                eos_token_id=0,
                vocab_size=48,
            ),
            _ScriptedGrammar(
                lambda: _NoAcceptQ4Matcher(),
                pick_seq=[10],
                eos_token_id=0,
                vocab_size=48,
            ),
        ):
            monkeypatch.setattr(eng, "_get_grammar_helper", lambda *_a, _h=bad_helper, **_kw: _h)
            model.set_script([10])
            assert eng.generate("p", json_schema={"type": "object"}, max_tokens=1, speculative=False, loop_abort=False).finish_reason == "length"
            model.set_script([1, 10])
            assert (
                eng.chat(
                    [{"role": "user", "content": "hi"}],
                    json_schema={"type": "object"},
                    enable_thinking=True,
                    thinking_budget_tokens=4,
                    answer_max_tokens=1,
                    loop_abort=False,
                ).finish_reason
                == "length"
            )
            model.set_script([10])
            evs_bad = list(
                eng.generate_chat_stream(
                    [{"role": "user", "content": "hi"}],
                    json_schema={"type": "object"},
                    enable_thinking=False,
                    max_tokens=1,
                    speculative=False,
                    loop_abort=False,
                )
            )
            assert evs_bad[-1]["finish_reason"] == "length"

        # 5d. Two-pass chat (`_run_two_pass_chat_single`) & `stream_chat` with non-accepting stop -> "length"
        monkeypatch.setattr(eng, "_get_grammar_helper", lambda *_a, **_kw: helper_nonacc)
        model.set_script([1, 10, 11])  # think closes immediately on token 1, then answer emits 10, 11 -> non-accepting stop
        res_tp = eng.chat(
            [{"role": "user", "content": "hi"}],
            json_schema={"type": "object"},
            enable_thinking=True,
            thinking_budget_tokens=4,
            answer_max_tokens=4,
            loop_abort=False,
        )
        assert res_tp.finish_reason == "length"

        model.set_script([10, 11])
        stream_events = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "hi"}],
                json_schema={"type": "object"},
                enable_thinking=False,
                max_tokens=4,
                speculative=False,
                loop_abort=False,
            )
        )
        assert stream_events[-1]["finish_reason"] == "length"

        # 5e. `continue_b1_state`: non-accepting stop -> "length", clean stop -> "stop"
        b1_cache = model.make_cache(16)
        m_nonacc = _ScriptedMatcher(stop_after=1, accepting_on_stop=False, vocab_size=48)
        state_nonacc = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=b1_cache,
            next_position=2,
            last_streams=mx.zeros((1, 1, 48), dtype=mx.bfloat16),
            context_ids=(5, 6),
            output_ids=(),
            remaining_tokens=4,
            grammar=helper_nonacc,
            matcher=m_nonacc,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset({0}),
            loop_abort=False,
            telemetry=None,
            think_close_id=1,
        )
        assert continue_b1_state(eng, state_nonacc).finish_reason == "length"

        m_clean = _ScriptedMatcher(stop_after=1, accepting_on_stop=True, vocab_size=48)
        helper_clean_b1 = _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=1, accepting_on_stop=True, vocab_size=48),
            pick_seq=[10],
            eos_token_id=0,
            vocab_size=48,
        )
        state_clean = replace(state_nonacc, matcher=m_clean, grammar=helper_clean_b1)
        assert continue_b1_state(eng, state_clean).finish_reason == "stop"

        # 5f. `FastQwen4RollingEngine._apply_sampled_token` & upfront-FF `_run_pass`:
        # non-accepting stop -> "length", clean accepting stop -> "stop"
        rolling = FastQwen4RollingEngine(eng, b_slots=2, prefix_budget_bytes=0, ple_cache_bytes=0)
        slot_nonacc = SimpleNamespace(
            matcher=_ScriptedMatcher(stop_after=1, accepting_on_stop=False, vocab_size=48),
            stop_ids=frozenset({0}),
            phase="answer",
            think_close_id=1,
            output_ids=[],
            remaining_tokens=4,
            telemetry=None,
            finish_reason="length",
            finished=False,
            pending_input=None,
        )
        rolling._apply_sampled_token(slot_nonacc, 10, None, loop_abort=False)
        assert slot_nonacc.finished is True and slot_nonacc.finish_reason == "length"

        slot_clean = SimpleNamespace(
            matcher=_ScriptedMatcher(stop_after=1, accepting_on_stop=True, vocab_size=48),
            stop_ids=frozenset({0}),
            phase="answer",
            think_close_id=1,
            output_ids=[],
            remaining_tokens=4,
            telemetry=None,
            finish_reason="length",
            finished=False,
            pending_input=None,
        )
        rolling._apply_sampled_token(slot_clean, 10, None, loop_abort=False)
        assert slot_clean.finished is True and slot_clean.finish_reason == "stop"

        # 5g. Upfront-FF non-accepting stop vs clean accepting stop inside `FastQwen4RollingEngine._run_pass`
        h_up_nonacc = _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=False, vocab_size=48),
            pick_seq=[],
            upfront_ff=[10, 11],
            eos_token_id=0,
            vocab_size=48,
        )
        h_up_clean = _ScriptedGrammar(
            lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=True, vocab_size=48),
            pick_seq=[],
            upfront_ff=[10, 11],
            eos_token_id=0,
            vocab_size=48,
        )
        up_helpers = [h_up_nonacc, h_up_clean]
        fake_pdg = SimpleNamespace(
            helper_for_doc=lambda d: up_helpers[d],
            new_matcher_for_doc=lambda d, consume_upfront=False: up_helpers[d].new_matcher(
                consume_upfront=consume_upfront
            ),
            upfront_ff_for_doc=lambda d: list(up_helpers[d].upfront_ff),
            schema_group_for_doc=lambda d: d,
        )
        up_stats: dict[str, Any] = defaultdict(int)
        up_stats["admission_order"] = []
        up_items = rolling._run_pass(
            [[5, 6], [5, 6]],
            [4, 4],
            stop_ids_per_doc=[frozenset({0}), frozenset({0})],
            phase="answer",
            think_close_id=None,
            per_doc_grammar=fake_pdg,  # type: ignore[arg-type]
            temperature=0.0,
            top_p=1.0,
            seed=1,
            collect_telemetry=False,
            loop_abort=False,
            pass_capacity=32,
            stats=up_stats,
        )
        assert [it.finish_reason for it in up_items] == ["length", "stop"]
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 6. `fast-gpt-oss`: `engine.py` (`mode="b1"` Case 1/2 & `mode="batched"` + tail)
# ---------------------------------------------------------------------------


def test_fast_gpt_oss_engine_b1_and_batched_grammar_finish_reason() -> None:
    """Verify `FastGptOssEngine` in both `b1` and `batched` modes reports 'length' on
    non-accepting stops and failed consumes, while valid accepting stops return 'stop'."""
    from fast_gpt_oss.engine import FastGptOssEngine

    vocab_n = 64
    eos_id = 1
    prompt_ids = [2, 3, 4, 5]

    class _ToyGptOssModel:
        def __init__(self) -> None:
            self.vocab_n = vocab_n
            self.new_to_old = np.arange(vocab_n, dtype=np.int32)
            self.old_to_new = np.arange(vocab_n, dtype=np.int32)
            self._cold_lm_head = None

        def make_b1_cache(self, max_full_len: int, **_kw: Any) -> list[dict[str, Any]]:
            return [{"is_full": True, "pos": 0, "cap": max_full_len}]

        def forward_b1(self, tokens: mx.array, cache: list[dict[str, Any]], last_only: bool = True) -> mx.array:
            t_len = int(tokens.shape[1])
            cache[0]["pos"] = int(cache[0]["pos"]) + t_len
            lg = np.full((1, 1 if last_only else t_len, vocab_n), -8.0, dtype=np.float32)
            lg[:, :, 10] = 8.0
            return mx.array(lg, dtype=mx.float32)

        def alloc_batch_cache(self, _sp: Any, *, B: int, suf_max: int, max_dec: int) -> dict[str, Any]:
            _ = (suf_max, max_dec)
            return {"B": B, "pos": 0, "layers": []}

        def prefill_batch_suffixes(self, suf_lists: list[list[int]], bc: dict[str, Any], **_kw: Any) -> mx.array:
            bc["pos"] = max(len(s) for s in suf_lists)
            lg = np.full((len(suf_lists), vocab_n), -8.0, dtype=np.float32)
            lg[:, 10] = 8.0
            return mx.array(lg, dtype=mx.float32)

        def decode_step_batch(
            self, tok_mx: mx.array, bc: dict[str, Any], *, samp_indices: Any = None, **_kw: Any
        ) -> mx.array:
            bc["pos"] = int(bc.get("pos", 0)) + 1
            n_rows = int(samp_indices.shape[0]) if samp_indices is not None else int(tok_mx.shape[0])
            lg = np.full((n_rows, vocab_n), -8.0, dtype=np.float32)
            lg[:, 10] = 8.0
            return mx.array(lg, dtype=mx.float32)

        def compact_batch_cache(self, bc: dict[str, Any], keep_local: list[int]) -> None:
            bc["B"] = len(keep_local)

        def extract_b1_cache(self, bc: dict[str, Any], _slot: int, *, max_rem: int) -> list[dict[str, Any]]:
            return self.make_b1_cache(int(bc.get("pos", 0)) + max_rem + 8)

    eng = FastGptOssEngine.__new__(FastGptOssEngine)
    eng.model = _ToyGptOssModel()
    eng.kv_mode = "fp16"
    eng._suffix_speculative = False
    eng._suffix_speculative_cfg = False
    eng._session_suffix_tree = None
    eng.prefix_tree = None
    eng.prefix_disk_store = None
    eng._grammar_cache = {}  # type: ignore[assignment]
    eng._lock = threading.RLock()
    eng.default_mode = "auto"
    eng.default_reasoning_effort = "skip"
    eng._dummy_pad_id = 0
    eng._trans_ids = ()
    eng._final_channel_seq = ()
    eng._host_memory_bytes = 48 << 30
    eng._model_weight_bytes = 1 << 30
    eng._effective_cache_limit_bytes = 64 << 20
    eng._memory_governor = None
    eng._wave_reclaimer = None
    eng._maybe_reclaim_wave_memory = lambda **kw: False  # type: ignore[method-assign]
    eng.tokenizer = SimpleNamespace(
        eos_token_id=eos_id,
        end_token_id=eos_id,
        call_token_id=2,
        return_token_id=eos_id,
        analysis_stop_token_ids=frozenset((eos_id,)),
        final_stop_token_ids=frozenset((eos_id,)),
        final_channel_seq=(),
        encode=lambda _s: list(prompt_ids),
        decode=lambda ids, skip_special_tokens=False: '{"ok":true}' if list(ids) == [10, 11] else '{"ok":',
    )
    eng.encode_prompts = lambda prompts, **kw: [list(prompt_ids) for _ in prompts]  # type: ignore[method-assign]
    eng._get_or_compute_prefix = lambda ids, **kw: ({"L_sys": 0}, 0.0, False)  # type: ignore[method-assign]

    g_clean = _ScriptedGrammar(
        lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=True, vocab_size=vocab_n),
        pick_seq=[10, 11],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=True,
    )
    g_nonacc_cap = _ScriptedGrammar(
        lambda: _ScriptedMatcher(stop_after=4, accepting_on_stop=False, vocab_size=vocab_n),
        pick_seq=[10, 11, 12, 13],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=False,
    )
    g_nonacc_early = _ScriptedGrammar(
        lambda: _ScriptedMatcher(stop_after=2, accepting_on_stop=False, vocab_size=vocab_n),
        pick_seq=[10, 11],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=False,
    )
    g_fail_consume = _ScriptedGrammar(
        lambda: _ScriptedMatcher(stop_after=4, accepting_on_stop=True, fail_consume_at=1, vocab_size=vocab_n),
        pick_seq=[10, 11, 12],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=False,
    )

    g_fail_ff = _ScriptedGrammar(
        lambda: _ScriptedMatcher(
            stop_after=10,
            ff_at={1: [14, 15]},
            fail_ff_consume=True,
            vocab_size=vocab_n,
        ),
        pick_seq=[10, 11],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=False,
    )

    # 6a. `mode="b1"` Case 2 (skip reasoning)
    assert eng.generate_batch(["a"], json_schema=g_clean, max_tokens=4, mode="b1").items[0].finish_reason == "stop"
    assert eng.generate_batch(["b"], json_schema=g_nonacc_cap, max_tokens=4, mode="b1").items[0].finish_reason == "length"
    assert eng.generate_batch(["c"], json_schema=g_nonacc_early, max_tokens=4, mode="b1").items[0].finish_reason == "length"
    assert eng.generate_batch(["d"], json_schema=g_fail_consume, max_tokens=4, mode="b1").items[0].finish_reason == "length"
    assert eng.generate_batch(["e"], json_schema=g_fail_ff, max_tokens=4, mode="b1").items[0].finish_reason == "length"

    # 6b. `mode="batched"` (B=5 wave exercising `_consume_logits_step` and `b1_tail_mode`)
    res_bat = eng.generate_batch(
        ["a", "b", "c", "d", "e"],
        per_doc_grammars=[g_clean, g_nonacc_cap, g_nonacc_early, g_fail_consume, g_fail_ff],
        max_tokens=4,
        mode="batched",
        batch_size=5,
    )
    assert [it.finish_reason for it in res_bat.items] == ["stop", "length", "length", "length", "length"]


# ---------------------------------------------------------------------------
# 7. Phase 3 Regressions: fail-closed `grammar_is_accepting` on `fast-qwen4` /
#    `suffix_drafter` + `rolling_server.py` (`_upfront_finish`, `_consume_forced`,
#    `Gemma4RollingSlotBackend`, `GptOssRollingSlotBackend`)
# ---------------------------------------------------------------------------


def test_qwen4_and_suffix_drafter_fail_closed_on_errored_or_missing_accepting_cpu() -> None:
    """Verify `fast-qwen4` (`engine`, `rolling`, `continue_b1_state`) and `suffix_drafter`
    fail closed on `is_error() == True` + `is_accepting() == True`, missing `is_accepting`,
    and never clobber `"no_valid_token"` at `remaining == 0`."""
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.rolling import FastQwen4RollingEngine, Qwen4B1State, continue_b1_state
    from fast_shared.suffix_drafter import verify_constrained_mtp_round

    class _NoAcceptMatcher:
        def __init__(self, *, stopped: bool = False, ff: Sequence[int] = ()) -> None:
            self._stopped = stopped
            self._ff = list(ff)
            self._consumed = 0

        def is_stopped(self) -> bool:
            return self._stopped

        def is_error(self) -> bool:
            return False

        def validate_tokens(self, _toks: Sequence[int]) -> bool:
            return True

        def try_consume_tokens(self, toks: Sequence[int]) -> int:
            self._consumed += len(toks)
            return len(toks)

        def consume_tokens(self, toks: Sequence[int]) -> bool:
            self._consumed += len(toks)
            return True

        def consume_token(self, _t: int) -> bool:
            self._consumed += 1
            return True

        def compute_ff_tokens(self) -> list[int]:
            out = list(self._ff)
            self._ff = []
            return out

        def rollback(self, n: int) -> None:
            self._consumed = max(0, self._consumed - int(n))

    class _ErrAcceptMatcher(_NoAcceptMatcher):
        def is_error(self) -> bool:
            return True

        def is_accepting(self) -> bool:
            return True

    # 7a. `suffix_drafter.verify_constrained_mtp_round` at `rem_cap <= 0`, exact-cap step, and exact-cap FF splice
    for bad_m in (_ErrAcceptMatcher(), _NoAcceptMatcher()):
        r0 = verify_constrained_mtp_round(
            bad_m,
            [10],
            [],
            lambda _r, _b: 10,
            output_prefix=[],
            remaining=0,
            stop_ids=frozenset({0}),
            stop_reason_fn=lambda _t: "stop",
            ff_splice=False,
        )
        assert r0["done"] is True and r0["reason"] == "length"

    for bad_m in (_ErrAcceptMatcher(), _NoAcceptMatcher()):
        r1 = verify_constrained_mtp_round(
            bad_m,
            [10],
            [],
            lambda _r, _b: 10,
            output_prefix=[],
            remaining=1,
            stop_ids=frozenset({0}),
            stop_reason_fn=lambda _t: "stop",
            ff_splice=False,
        )
        assert r1["done"] is True and r1["reason"] == "length"

    for bad_m in (_ErrAcceptMatcher(ff=[10]), _NoAcceptMatcher(ff=[10])):
        r_ff = verify_constrained_mtp_round(
            bad_m,
            [10],
            [10],
            lambda _r, _b: 10,
            output_prefix=[],
            remaining=1,
            stop_ids=frozenset({0}),
            stop_reason_fn=lambda _t: "stop",
            ff_splice=True,
        )
        assert r_ff["done"] is True and r_ff["reason"] == "length"

    # 7b. `FastQwen4RollingEngine._apply_sampled_token` at exact cap (`remaining_tokens == 1`)
    rolling = FastQwen4RollingEngine.__new__(FastQwen4RollingEngine)
    rolling.engine = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids, **_kw: "", decode_bytes=lambda _ids: b""))
    for bad_m in (_ErrAcceptMatcher(), _NoAcceptMatcher()):
        slot = SimpleNamespace(
            matcher=bad_m,
            stop_ids=frozenset({0}),
            phase="answer",
            think_close_id=1,
            output_ids=[],
            remaining_tokens=1,
            telemetry=None,
            finish_reason="length",
            finished=False,
            pending_input=None,
        )
        rolling._apply_sampled_token(slot, 10, None, loop_abort=False)
        assert slot.finished is True and slot.finish_reason == "length"

    # 7c. `continue_b1_state`:
    #   (i) `is_error()=True, is_accepting()=True` and missing `is_accepting` at exact cap -> "length" (no AttributeError!)
    #   (ii) `"no_valid_token"` at `remaining == 0` with `is_accepting() == True` MUST NOT be clobbered to `"stop"`!
    eng = FastQwen4Engine.__new__(FastQwen4Engine)
    eng._lock = threading.RLock()
    eng._closed = False
    eng.model = SimpleNamespace(
        vocab_n=48,
        embed_dim=16,
        _cold_lm_head=None,
        hyper_connection_mixer=lambda s: s,
        lm_head_argmax=lambda h: (mx.zeros((1,), dtype=mx.float32), mx.array([10], dtype=mx.int32)),
        lm_head_logits=lambda h: mx.zeros((1, 48), dtype=mx.float32),
        forward_streams=lambda toks, cache, **_kw: mx.zeros((1, int(toks.shape[1]), 16), dtype=mx.float32),
    )
    eng.tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens=True: ",".join(str(int(t)) for t in ids),
        decode_bytes=lambda ids: b"",
        eos_token_id=0,
        stop_token_ids=frozenset({0}),
    )
    eng._choose = lambda *_a, **_kw: (10, None)  # type: ignore[method-assign]

    for bad_m in (_ErrAcceptMatcher(), _NoAcceptMatcher()):
        st_bad = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=[],
            next_position=2,
            last_streams=mx.zeros((1, 1, 16), dtype=mx.float32),
            context_ids=(5, 6),
            output_ids=(),
            remaining_tokens=1,
            grammar=SimpleNamespace(upfront_ff=[], ltok=SimpleNamespace(vocab_size=48)),
            matcher=bad_m,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset({0}),
            loop_abort=False,
            telemetry=None,
            think_close_id=1,
        )
        assert continue_b1_state(eng, st_bad).finish_reason == "length"

    # Non-clobber check: `remaining == 1`, `_choose` returns a token failing `consume_tokens_non_poisoning`
    # -> `continue_b1_state` breaks with `reason = "no_valid_token"` while `remaining` is 0 or 1;
    # specifically test when `remaining` reaches 0 via `fail_consume` / `"no_valid_token"` with `is_accepting() == True`!
    class _AcceptingNoConsumeMatcher:
        def is_stopped(self) -> bool:
            return False

        def is_accepting(self) -> bool:
            return True

        def is_error(self) -> bool:
            return False

        def validate_tokens(self, _toks: Sequence[int]) -> bool:
            return False

        def try_consume_tokens(self, _toks: Sequence[int]) -> int:
            return 0

        def consume_tokens(self, _toks: Sequence[int]) -> bool:
            return False

        def compute_ff_tokens(self) -> list[int]:
            return []

    st_nvt = Qwen4B1State(
        doc_index=0,
        phase="answer",
        cache=[],
        next_position=2,
        last_streams=mx.zeros((1, 1, 16), dtype=mx.float32),
        context_ids=(5, 6),
        output_ids=(),
        remaining_tokens=1,
        grammar=SimpleNamespace(upfront_ff=[], ltok=SimpleNamespace(vocab_size=48)),
        matcher=_AcceptingNoConsumeMatcher(),
        rng=np.random.default_rng(0),
        temperature=0.0,
        top_p=1.0,
        stop_ids=frozenset({0}),
        loop_abort=False,
        telemetry=None,
        think_close_id=1,
    )
    eng._choose = lambda *_a, **_kw: (-1, None)  # type: ignore[method-assign]
    # Note: `_choose` returning -1 sets `reason = "invalid_logits"` before `remaining` decrements,
    # AND when `remaining_tokens == 0` with an already-set non-"length" reason, line 2428 must guard `reason == "length"`.
    # Simulate exact `remaining == 0` + `"loop"` exit (`_is_repeat_abort` after decrementing `remaining` to 0)!
    class _AcceptingConsumeOnce(_AcceptingNoConsumeMatcher):
        def validate_tokens(self, _toks: Sequence[int]) -> bool:
            return True

        def try_consume_tokens(self, toks: Sequence[int]) -> int:
            return len(toks)

        def consume_tokens(self, _toks: Sequence[int]) -> bool:
            return True

    eng._choose = lambda *_a, **_kw: (10, None)  # type: ignore[method-assign]
    import fast_qwen4.rolling as q4_roll_mod

    orig_repeat = q4_roll_mod._is_repeat_abort
    try:
        q4_roll_mod._is_repeat_abort = lambda *_a, **_kw: True  # type: ignore[assignment]
        st_loop = replace(st_nvt, matcher=_AcceptingConsumeOnce(), remaining_tokens=1, loop_abort=True)
        # On the single step: `remaining` drops 1 -> 0, `_is_repeat_abort` sets `reason = "loop"` and breaks;
        # post-loop `if reason == "length" and remaining <= 0 and grammar_is_accepting(matcher):` MUST keep `"loop"`!
        assert continue_b1_state(eng, st_loop).finish_reason == "loop"
    finally:
        q4_roll_mod._is_repeat_abort = orig_repeat  # type: ignore[assignment]


def test_rolling_server_grammar_termination_fail_closed_cpu() -> None:
    """Verify `rolling_server.py` (`_upfront_finish`, `_consume_forced`,
    `Gemma4RollingSlotBackend._consume_token`, `GptOssRollingSlotBackend._consume_token`)
    all route through `resolve_grammar_termination` and fail closed."""
    from fast_shared.rolling_server import (
        Gemma4RollingSlotBackend,
        GptOssRollingSlotBackend,
        PreparedStreamRequest,
        _Gemma4SlotState,
        _consume_forced,
        _upfront_finish,
    )

    class _MinMatcher:
        def __init__(
            self,
            *,
            stopped: bool = False,
            accepting: bool | None = None,
            error: bool = False,
            ff: Sequence[int] = (),
            fail_consume: bool = False,
            stop_on_consume: bool = False,
        ) -> None:
            self._stopped = stopped
            self._accepting = accepting
            self._error = error
            self._ff = list(ff)
            self._fail = fail_consume
            self._stop_on_consume = stop_on_consume

        def is_stopped(self) -> bool:
            return self._stopped

        def is_error(self) -> bool:
            return self._error

        def compute_ff_tokens(self) -> list[int]:
            return list(self._ff)

        def validate_tokens(self, _toks: Sequence[int]) -> bool:
            return not self._fail

        def try_consume_tokens(self, toks: Sequence[int]) -> int:
            if self._fail:
                return 0
            if self._stop_on_consume:
                self._stopped = True
            return len(toks)

        def consume_tokens(self, _toks: Sequence[int]) -> bool:
            if self._fail:
                return False
            if self._stop_on_consume:
                self._stopped = True
            return True

    class _MinMatcherWithAccept(_MinMatcher):
        def is_accepting(self) -> bool:
            assert self._accepting is not None
            return self._accepting

    def _req(matcher: Any, *, max_tokens: int = 8, upfront: list[int] | None = None) -> PreparedStreamRequest:
        return PreparedStreamRequest(
            prompt_ids=[1, 2],
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=0,
            prompt_tokens=2,
            grammar=SimpleNamespace(ltok=SimpleNamespace(vocab_size=64)),
            matcher=matcher,
            upfront_tokens=list(upfront or []),
        )

    # 1. `_upfront_finish`
    assert _upfront_finish(_req(_MinMatcherWithAccept(stopped=True, accepting=True))) == "stop"
    assert _upfront_finish(_req(_MinMatcherWithAccept(stopped=True, accepting=False))) == "length"
    assert _upfront_finish(_req(_MinMatcherWithAccept(stopped=True, accepting=True, error=True))) == "length"
    assert _upfront_finish(_req(_MinMatcher(stopped=True))) == "length"  # missing `is_accepting` -> fail-closed!

    # 2. `_consume_forced`
    # Failed consume -> ([], "length") (never "stop"!)
    assert _consume_forced(_MinMatcherWithAccept(accepting=True, ff=[10, 11], fail_consume=True), 4) == ([], "length")
    # Forced stop token on non-accepting / errored / missing-accepting matcher -> "length"
    assert _consume_forced(_MinMatcherWithAccept(accepting=False, ff=[10, 0]), 4, frozenset({0})) == ([10], "length")
    assert _consume_forced(_MinMatcherWithAccept(accepting=True, error=True, ff=[10, 0]), 4, frozenset({0})) == ([10], "length")
    assert _consume_forced(_MinMatcher(ff=[10, 0]), 4, frozenset({0})) == ([10], "length")
    # Forced stop token on clean accepting matcher -> "stop"
    assert _consume_forced(_MinMatcherWithAccept(accepting=True, ff=[10, 0]), 4, frozenset({0})) == ([10], "stop")
    # Stopped non-accepting / errored / missing-accepting after FF -> (taken, "length") (never None or "stop")
    assert _consume_forced(_MinMatcherWithAccept(accepting=False, ff=[10], stop_on_consume=True), 4) == ([10], "length")
    assert _consume_forced(_MinMatcherWithAccept(accepting=True, error=True, ff=[10], stop_on_consume=True), 4) == ([10], "length")
    assert _consume_forced(_MinMatcher(ff=[10], stop_on_consume=True), 4) == ([10], "length")
    # Clean accepting stop after FF -> (taken, "stop")
    assert _consume_forced(_MinMatcherWithAccept(accepting=True, ff=[10], stop_on_consume=True), 4) == ([10], "stop")

    # 3. `Gemma4RollingSlotBackend._consume_token`
    g4_be = Gemma4RollingSlotBackend.__new__(Gemma4RollingSlotBackend)
    g4_be._stop_token_ids = frozenset({0})
    g4_be._decode_ids = lambda ids: ",".join(str(int(t)) for t in ids)

    for bad_m, tok_id, c_ok in (
        (_MinMatcherWithAccept(stopped=True, accepting=False), 10, True),
        (_MinMatcherWithAccept(stopped=True, accepting=True, error=True), 10, True),
        (_MinMatcher(stopped=True), 10, True),
        (_MinMatcherWithAccept(stopped=False, accepting=False), 0, True),  # EOS on non-accepting
        (_MinMatcherWithAccept(stopped=True, accepting=True), 10, False),  # consume_ok=False
    ):
        st = _Gemma4SlotState(req=_req(bad_m, max_tokens=8))
        out = g4_be._consume_token(st, tok_id, consume_ok=c_ok)
        assert out.done is True and out.finish_reason == "length"

    st_g4_ok = _Gemma4SlotState(req=_req(_MinMatcherWithAccept(stopped=True, accepting=True), max_tokens=8))
    out_g4_ok = g4_be._consume_token(st_g4_ok, 10, consume_ok=True)
    assert out_g4_ok.done is True and out_g4_ok.finish_reason == "stop"

    # 4. `GptOssRollingSlotBackend._consume_token`
    gpt_be = GptOssRollingSlotBackend.__new__(GptOssRollingSlotBackend)
    gpt_be._final_stop_token_ids = frozenset({0})
    gpt_be._has_harmony_channels = False
    gpt_be._decode_ids = lambda ids: ",".join(str(int(t)) for t in ids)
    gpt_be._is_catastrophic_loop = lambda _ids: False  # type: ignore[method-assign]

    for bad_m, tok_id in (
        (_MinMatcherWithAccept(accepting=True, fail_consume=True), 10),         # consume fail
        (_MinMatcherWithAccept(accepting=False), 0),                            # EOS on non-accepting
        (_MinMatcherWithAccept(accepting=True, error=True), 0),                 # EOS on errored
        (_MinMatcher(stopped=True), 10),                                        # stopped missing is_accepting
        (_MinMatcherWithAccept(stopped=False, accepting=False, stop_on_consume=True), 10),  # stopped non-accepting
        (_MinMatcherWithAccept(stopped=False, accepting=True, error=True, stop_on_consume=True), 10),  # stopped errored
    ):
        st = GptOssRollingSlotBackend._SlotState(req=_req(bad_m, max_tokens=8))
        out = gpt_be._consume_token(st, tok_id)
        assert out.done is True and out.finish_reason == "length"

    st_gpt_ok = GptOssRollingSlotBackend._SlotState(
        req=_req(_MinMatcherWithAccept(stopped=False, accepting=True, stop_on_consume=True), max_tokens=8),
    )
    out_gpt_ok = gpt_be._consume_token(st_gpt_ok, 10)
    assert out_gpt_ok.done is True and out_gpt_ok.finish_reason == "stop"

    st_gpt_eos_ok = GptOssRollingSlotBackend._SlotState(
        req=_req(_MinMatcherWithAccept(stopped=False, accepting=True), max_tokens=8),
    )
    out_gpt_eos_ok = gpt_be._consume_token(st_gpt_eos_ok, 0)
    assert out_gpt_eos_ok.done is True and out_gpt_eos_ok.finish_reason == "stop"

    # 5. Real `llguidance` + secondary stop token / already-stopped EOS regressions:
    #    Valid EOS stop (e.g. secondary stop token `<end_of_turn>`/`<|return|>` on accepting `LLMatcher`,
    #    or primary `<eos>` on already-stopped accepting `LLMatcher`) MUST resolve to `"stop"`,
    #    even though `consume_tokens_non_poisoning(m, [stop_id])` returns False, while non-accepting
    #    matchers MUST still fail closed to `"length"`.
    import llguidance

    ltok_b = llguidance.LLTokenizer("byte")
    eos_b = int(ltok_b.eos_token)
    sec_stop_b = 1  # Secondary stop token distinct from `ltok_b.eos_token` (e.g. `<end_of_turn>` / `<|return|>`)
    assert sec_stop_b != eos_b
    gram_int = llguidance.JsonCompiler(whitespace_flexible=True).compile(json.dumps({"type": "integer"}))
    gram_obj = llguidance.JsonCompiler(whitespace_flexible=True).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"],
                "additionalProperties": False,
            }
        )
    )

    # 5a. `GptOssRollingSlotBackend._consume_token` with real `LLMatcher`
    gpt_be_real = GptOssRollingSlotBackend.__new__(GptOssRollingSlotBackend)
    gpt_be_real._final_stop_token_ids = frozenset({eos_b, sec_stop_b})
    gpt_be_real._has_harmony_channels = False
    gpt_be_real._decode_ids = lambda ids: ltok_b.decode_str(list(ids))
    gpt_be_real._is_catastrophic_loop = lambda _ids: False  # type: ignore[method-assign]

    def _req_real(m_obj: Any, *, max_tokens: int = 8) -> PreparedStreamRequest:
        return PreparedStreamRequest(
            prompt_ids=[1, 2],
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=0,
            prompt_tokens=2,
            grammar=SimpleNamespace(ltok=ltok_b, eos_token_id=eos_b),
            matcher=m_obj,
            upfront_tokens=[],
        )

    m_acc_int = llguidance.LLMatcher(ltok_b, gram_int)
    assert m_acc_int.consume_tokens(ltok_b.tokenize_str("12"))
    assert m_acc_int.is_accepting() is True and m_acc_int.is_stopped() is False
    # Secondary stop token on accepting integer -> "stop" (NOT "length"!)
    st_gpt_sec = GptOssRollingSlotBackend._SlotState(req=_req_real(m_acc_int))
    out_gpt_sec = gpt_be_real._consume_token(st_gpt_sec, sec_stop_b)
    assert out_gpt_sec.done is True and out_gpt_sec.finish_reason == "stop"

    # Already-stopped accepting object + primary EOS -> "stop" (NOT "length"!)
    m_acc_obj = llguidance.LLMatcher(ltok_b, gram_obj)
    assert m_acc_obj.consume_tokens(ltok_b.tokenize_str('{"a": 1}'))
    assert m_acc_obj.is_stopped() is True and m_acc_obj.is_accepting() is True
    st_gpt_stopped_eos = GptOssRollingSlotBackend._SlotState(req=_req_real(m_acc_obj))
    out_gpt_stopped_eos = gpt_be_real._consume_token(st_gpt_stopped_eos, eos_b)
    assert out_gpt_stopped_eos.done is True and out_gpt_stopped_eos.finish_reason == "stop"

    # Non-accepting prefix + secondary stop token -> MUST STILL fail closed to "length"!
    m_nonacc_obj = llguidance.LLMatcher(ltok_b, gram_obj)
    assert m_nonacc_obj.consume_tokens(ltok_b.tokenize_str('{"a":'))
    assert m_nonacc_obj.is_accepting() is False
    st_gpt_nonacc_sec = GptOssRollingSlotBackend._SlotState(req=_req_real(m_nonacc_obj))
    out_gpt_nonacc_sec = gpt_be_real._consume_token(st_gpt_nonacc_sec, sec_stop_b)
    assert out_gpt_nonacc_sec.done is True and out_gpt_nonacc_sec.finish_reason == "length"

    # 5b. `Gemma4RollingSlotBackend._sample_outputs` (greedy fast path + dense path) & `_consume_token`
    g4_be_real = Gemma4RollingSlotBackend.__new__(Gemma4RollingSlotBackend)
    g4_be_real._stop_token_ids = frozenset({eos_b, sec_stop_b})
    g4_be_real._new_to_old = np.arange(int(ltok_b.vocab_size), dtype=np.int32)
    g4_be_real._old_to_new = np.arange(int(ltok_b.vocab_size), dtype=np.int32)
    g4_be_real._decode_ids = lambda ids: ltok_b.decode_str(list(ids))
    g4_be_real._repeat_penalties = lambda _st: {}  # type: ignore[method-assign]
    g4_be_real.model = SimpleNamespace(
        _apply_lm_head=lambda x, apply_softcap=True: mx.zeros(
            (int(x.shape[0]), 1, int(ltok_b.vocab_size)), dtype=mx.float32
        )
    )

    # Greedy fast path: accepting integer + argmax = secondary stop token -> stops cleanly ("stop")!
    m_g4_acc = llguidance.LLMatcher(ltok_b, gram_int)
    assert m_g4_acc.consume_tokens(ltok_b.tokenize_str("12"))
    st_g4_sec = _Gemma4SlotState(req=_req_real(m_g4_acc))
    g4_be_real._slots = {0: st_g4_sec}
    res_g4_sec = g4_be_real._sample_outputs([0], mx.zeros((1, 1, 4), dtype=mx.float32), np.array([sec_stop_b]))
    assert res_g4_sec[0].done is True and res_g4_sec[0].finish_reason == "stop"

    # Already-stopped accepting object + argmax = primary EOS -> stops cleanly ("stop")!
    m_g4_stopped = llguidance.LLMatcher(ltok_b, gram_obj)
    assert m_g4_stopped.consume_tokens(ltok_b.tokenize_str('{"a": 1}'))
    st_g4_stopped = _Gemma4SlotState(req=_req_real(m_g4_stopped))
    g4_be_real._slots = {0: st_g4_stopped}
    res_g4_stopped = g4_be_real._sample_outputs([0], mx.zeros((1, 1, 4), dtype=mx.float32), np.array([eos_b]))
    assert res_g4_stopped[0].done is True and res_g4_stopped[0].finish_reason == "stop"

    # Non-accepting prefix + `_consume_token` with secondary stop token -> MUST fail closed to "length"!
    m_g4_nonacc = llguidance.LLMatcher(ltok_b, gram_obj)
    assert m_g4_nonacc.consume_tokens(ltok_b.tokenize_str('{"a":'))
    st_g4_nonacc = _Gemma4SlotState(req=_req_real(m_g4_nonacc))
    out_g4_nonacc = g4_be_real._consume_token(st_g4_nonacc, sec_stop_b, consume_ok=False)
    assert out_g4_nonacc.done is True and out_g4_nonacc.finish_reason == "length"


def test_fast_gpt_oss_secondary_stop_token_accepting_vs_non_accepting_cpu() -> None:
    """Verify `FastGptOssEngine` (`b1`, `batched`, and `b1_tail_mode`) classifies secondary stop tokens
    where `consume_tokens_non_poisoning` returns False as 'stop' iff accepting, else 'length'."""
    from fast_gpt_oss.engine import FastGptOssEngine

    vocab_n = 64
    eos_id = 1
    sec_stop_id = 3  # Secondary stop token in `final_stop_token_ids` rejected by matcher.try_consume_tokens
    prompt_ids = [4, 5, 6, 7]

    class _StopRejectMatcher(_ScriptedMatcher):
        """Accepts normal tokens, rejects `sec_stop_id` on consume (matching real `llguidance` secondary stop)."""

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            if any(int(t) == sec_stop_id for t in tokens):
                return 0
            return super().try_consume_tokens(tokens)

    class _ToyModel:
        def __init__(self) -> None:
            self.vocab_n = vocab_n
            self.new_to_old = np.arange(vocab_n, dtype=np.int32)
            self.old_to_new = np.arange(vocab_n, dtype=np.int32)
            self._cold_lm_head = None

        def make_b1_cache(self, max_full_len: int, **_kw: Any) -> list[dict[str, Any]]:
            return [{"is_full": True, "pos": 0, "cap": max_full_len}]

        def forward_b1(self, tokens: mx.array, cache: list[dict[str, Any]], last_only: bool = True) -> mx.array:
            cache[0]["pos"] = int(cache[0]["pos"]) + int(tokens.shape[1])
            lg = np.full((1, 1 if last_only else int(tokens.shape[1]), vocab_n), -8.0, dtype=np.float32)
            lg[:, :, 10] = 8.0
            return mx.array(lg, dtype=mx.float32)

        def alloc_batch_cache(self, _sp: Any, *, B: int, suf_max: int, max_dec: int) -> dict[str, Any]:
            _ = (suf_max, max_dec)
            return {"B": B, "pos": 0, "layers": []}

        def prefill_batch_suffixes(self, suf_lists: list[list[int]], bc: dict[str, Any], **_kw: Any) -> mx.array:
            bc["pos"] = max(len(s) for s in suf_lists)
            lg = np.full((len(suf_lists), vocab_n), -8.0, dtype=np.float32)
            lg[:, 10] = 8.0
            return mx.array(lg, dtype=mx.float32)

        def decode_step_batch(
            self, tok_mx: mx.array, bc: dict[str, Any], *, samp_indices: Any = None, **_kw: Any
        ) -> mx.array:
            bc["pos"] = int(bc.get("pos", 0)) + 1
            n_rows = int(samp_indices.shape[0]) if samp_indices is not None else int(tok_mx.shape[0])
            lg = np.full((n_rows, vocab_n), -8.0, dtype=np.float32)
            lg[:, 10] = 8.0
            return mx.array(lg, dtype=mx.float32)

        def compact_batch_cache(self, bc: dict[str, Any], keep_local: list[int]) -> None:
            bc["B"] = len(keep_local)

        def extract_b1_cache(self, bc: dict[str, Any], _slot: int, *, max_rem: int) -> list[dict[str, Any]]:
            return self.make_b1_cache(int(bc.get("pos", 0)) + max_rem + 8)

    eng = FastGptOssEngine.__new__(FastGptOssEngine)
    eng.model = _ToyModel()
    eng.kv_mode = "fp16"
    eng._suffix_speculative = False
    eng._suffix_speculative_cfg = False
    eng._session_suffix_tree = None
    eng.prefix_tree = None
    eng.prefix_disk_store = None
    eng._grammar_cache = {}  # type: ignore[assignment]
    eng._lock = threading.RLock()
    eng.default_mode = "auto"
    eng.default_reasoning_effort = "skip"
    eng._dummy_pad_id = 0
    eng._trans_ids = ()
    eng._final_channel_seq = ()
    eng._host_memory_bytes = 48 << 30
    eng._model_weight_bytes = 1 << 30
    eng._effective_cache_limit_bytes = 64 << 20
    eng._memory_governor = None
    eng._wave_reclaimer = None
    eng._maybe_reclaim_wave_memory = lambda **kw: False  # type: ignore[method-assign]
    eng.tokenizer = SimpleNamespace(
        eos_token_id=eos_id,
        end_token_id=eos_id,
        call_token_id=2,
        return_token_id=sec_stop_id,
        analysis_stop_token_ids=frozenset((eos_id, sec_stop_id)),
        final_stop_token_ids=frozenset((eos_id, sec_stop_id)),
        final_channel_seq=(),
        encode=lambda _s: list(prompt_ids),
        decode=lambda ids, skip_special_tokens=False: "12",
    )
    eng.encode_prompts = lambda prompts, **kw: [list(prompt_ids) for _ in prompts]  # type: ignore[method-assign]
    eng._get_or_compute_prefix = lambda ids, **kw: ({"L_sys": 0}, 0.0, False)  # type: ignore[method-assign]

    # Accepting matcher emitting `[10, sec_stop_id]` -> "stop"
    g_sec_acc = _ScriptedGrammar(
        lambda: _StopRejectMatcher(stop_after=10, accepting_always=True, vocab_size=vocab_n),
        pick_seq=[10, sec_stop_id],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=True,
    )
    # Non-accepting matcher emitting `[10, sec_stop_id]` -> fail-closed "length"
    g_sec_nonacc = _ScriptedGrammar(
        lambda: _StopRejectMatcher(stop_after=10, accepting_always=False, vocab_size=vocab_n),
        pick_seq=[10, sec_stop_id],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=False,
    )
    # Longer accepting doc surviving into `b1_tail_mode`, then stopping on `sec_stop_id` -> "stop"
    g_tail_sec_acc = _ScriptedGrammar(
        lambda: _StopRejectMatcher(stop_after=10, accepting_always=True, vocab_size=vocab_n),
        pick_seq=[10, 11, 12, sec_stop_id],
        eos_token_id=eos_id,
        vocab_size=vocab_n,
        valid_seq=True,
    )

    assert eng.generate_batch(["a"], json_schema=g_sec_acc, max_tokens=6, mode="b1").items[0].finish_reason == "stop"
    assert (
        eng.generate_batch(["b"], json_schema=g_sec_nonacc, max_tokens=6, mode="b1").items[0].finish_reason == "length"
    )
    res_bat = eng.generate_batch(
        ["a", "b", "c"],
        per_doc_grammars=[g_sec_acc, g_sec_nonacc, g_tail_sec_acc],
        max_tokens=6,
        mode="batched",
        batch_size=3,
    )
    assert [it.finish_reason for it in res_bat.items] == ["stop", "length", "stop"]


def test_qwen4_suffix_drafter_and_qwen3_rolling_spec_fail_closed_p1_regressions_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Peer Review R1 P1-1, P1-2, and P1-3 regressions:
    - P1-1: extensible-grammar cap hit (`is_accepting()=True, is_stopped()=False`, no EOS) -> 'length'
      in `fast-qwen4` (`generate`, `chat`, `generate_chat_stream`, `continue_b1_state`,
      `FastQwen4RollingEngine._apply_sampled_token`, `_iter_decode_mtp`) and `suffix_drafter`.
    - P1-2: fail-closed EOS on errored / non-accepting / missing-`is_accepting` matchers -> 'length'
      (and accepting + EOS -> 'stop') in `fast-qwen4` and `suffix_drafter`.
    - P1-3: `continue_qwen3_b1_from_rolling` speculative verify loop fails closed on non-accepting EOS
      and invalid-logit sentinel `etok < 0` (`hit_max_tokens=True` -> 'length').
    """
    import llguidance
    from fast_qwen3.rolling import Qwen3B1HandoffState, continue_qwen3_b1_from_rolling
    from fast_qwen4.mtp import _iter_decode_mtp
    from fast_qwen4.rolling import FastQwen4RollingEngine, Qwen4B1State, continue_b1_state
    from fast_shared.suffix_drafter import verify_constrained_mtp_round

    # --- P1-1: Real `llguidance` extensible integer grammar truncated at cap (no EOS) -> "length" ---
    ltok = llguidance.LLTokenizer("byte")
    gram_int = llguidance.JsonCompiler(whitespace_flexible=True).compile(json.dumps({"type": "integer"}))
    t_1, t_2 = list(ltok.tokenize_str("12"))
    eos_b = int(ltok.eos_token)

    def _new_int_matcher() -> Any:
        return llguidance.LLMatcher(ltok, gram_int)

    # Verify `verify_constrained_mtp_round` returns "length" on cap hit with accepting-but-unstopped integer
    m_int_sd = _new_int_matcher()
    assert m_int_sd.consume_tokens([t_1])
    assert m_int_sd.is_accepting() is True and m_int_sd.is_stopped() is False
    r_sd_cap = verify_constrained_mtp_round(
        m_int_sd,
        [t_1],
        [],
        lambda _r, _b: t_2,
        output_prefix=[t_1],
        remaining=1,
        stop_ids=frozenset({eos_b}),
        stop_reason_fn=lambda _t: "stop",
        ff_splice=False,
    )
    assert r_sd_cap["done"] is True and r_sd_cap["reason"] == "length"
    # And at rem_cap == 0 on accepting-but-unstopped integer -> "length"
    r_sd_zero = verify_constrained_mtp_round(
        m_int_sd,
        [t_2],
        [],
        lambda _r, _b: t_2,
        output_prefix=[t_1, t_2],
        remaining=0,
        stop_ids=frozenset({eos_b}),
        stop_reason_fn=lambda _t: "stop",
        ff_splice=False,
    )
    assert r_sd_zero["done"] is True and r_sd_zero["reason"] == "length"

    # Verify `FastQwen4RollingEngine._apply_sampled_token` returns "length" on cap hit with accepting-but-unstopped integer
    rolling_min = FastQwen4RollingEngine.__new__(FastQwen4RollingEngine)
    rolling_min.engine = SimpleNamespace(
        tokenizer=SimpleNamespace(vocab_size=int(ltok.vocab_size), decode=lambda ids, **_kw: "", decode_bytes=lambda _ids: b"")
    )
    m_int_roll = _new_int_matcher()
    assert m_int_roll.consume_tokens([t_1])
    slot_int = SimpleNamespace(
        matcher=m_int_roll,
        stop_ids=frozenset({eos_b}),
        phase="answer",
        think_close_id=1,
        output_ids=[t_1],
        remaining_tokens=1,
        telemetry=None,
        finish_reason="length",
        finished=False,
        pending_input=None,
    )
    rolling_min._apply_sampled_token(slot_int, t_2, None, loop_abort=False)
    assert slot_int.finished is True and slot_int.finish_reason == "length"

    # Verify `FastQwen4Engine` (`generate`, `chat`, `generate_chat_stream`, `continue_b1_state`, `_iter_decode_mtp`)
    eng, model, _tok = _make_qwen4_scripted_env(vocab_size=int(ltok.vocab_size))
    try:
        helper_ext = _ScriptedGrammar(
            _new_int_matcher,
            pick_seq=[t_1, t_2],
            eos_token_id=eos_b,
            vocab_size=int(ltok.vocab_size),
        )
        monkeypatch.setattr(eng, "_get_grammar_helper", lambda *_a, **_kw: helper_ext)
        model.set_script([t_1, t_2])
        assert (
            eng.generate("p", json_schema={"type": "integer"}, max_tokens=2, speculative=False, loop_abort=False).finish_reason
            == "length"
        )
        model.set_script([1, t_1, t_2])
        assert (
            eng.chat(
                [{"role": "user", "content": "hi"}],
                json_schema={"type": "integer"},
                enable_thinking=True,
                thinking_budget_tokens=4,
                answer_max_tokens=2,
                loop_abort=False,
            ).finish_reason
            == "length"
        )
        model.set_script([t_1, t_2])
        evs_ext = list(
            eng.generate_chat_stream(
                [{"role": "user", "content": "hi"}],
                json_schema={"type": "integer"},
                enable_thinking=False,
                max_tokens=2,
                speculative=False,
                loop_abort=False,
            )
        )
        assert evs_ext[-1]["finish_reason"] == "length"

        m_int_b1 = _new_int_matcher()
        assert m_int_b1.consume_tokens([t_1])
        st_b1_ext = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=model.make_cache(16),
            next_position=2,
            last_streams=mx.zeros((1, 1, int(ltok.vocab_size)), dtype=mx.bfloat16),
            context_ids=(5, 6),
            output_ids=(t_1,),
            remaining_tokens=1,
            grammar=_ScriptedGrammar(
                _new_int_matcher, pick_seq=[t_2], eos_token_id=eos_b, vocab_size=int(ltok.vocab_size)
            ),
            matcher=m_int_b1,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset({eos_b}),
            loop_abort=False,
            telemetry=None,
            think_close_id=1,
        )
        assert continue_b1_state(eng, st_b1_ext).finish_reason == "length"

        # --- P1-2: Fail-closed EOS on errored / non-accepting / missing-is_accepting matchers ---
        class _ValidateTrueNoAccept:
            def is_stopped(self) -> bool:
                return False

            def is_error(self) -> bool:
                return False

            def validate_tokens(self, _toks: Sequence[int]) -> bool:
                return True

            def compute_ff_tokens(self) -> list[int]:
                return []

        class _ValidateTrueErrAccept(_ValidateTrueNoAccept):
            def is_error(self) -> bool:
                return True

            def is_accepting(self) -> bool:
                return True

        class _ValidateTrueNonAccept(_ValidateTrueNoAccept):
            def is_accepting(self) -> bool:
                return False

        class _ValidateTrueAccept(_ValidateTrueNoAccept):
            def is_accepting(self) -> bool:
                return True

        for bad_cls in (_ValidateTrueNoAccept, _ValidateTrueErrAccept, _ValidateTrueNonAccept):
            # suffix_drafter EOS
            r_eos_bad = verify_constrained_mtp_round(
                bad_cls(),
                [10],
                [],
                lambda _r, _b: 0,
                output_prefix=[],
                remaining=4,
                stop_ids=frozenset({0}),
                stop_reason_fn=lambda _t: "stop",
                ff_splice=False,
            )
            assert r_eos_bad["done"] is True and r_eos_bad["reason"] == "length"

            # FastQwen4RollingEngine._apply_sampled_token EOS
            sl_bad = SimpleNamespace(
                matcher=bad_cls(),
                stop_ids=frozenset({0}),
                phase="answer",
                think_close_id=1,
                output_ids=[],
                remaining_tokens=4,
                telemetry=None,
                finish_reason="length",
                finished=False,
                pending_input=None,
            )
            rolling_min._apply_sampled_token(sl_bad, 0, None, loop_abort=False)
            assert sl_bad.finished is True and sl_bad.finish_reason == "length"

            # FastQwen4Engine generate / chat / stream / continue_b1_state / _iter_decode_mtp step 0 EOS
            h_eos_bad = _ScriptedGrammar(bad_cls, pick_seq=[0], eos_token_id=0, vocab_size=int(ltok.vocab_size))
            monkeypatch.setattr(eng, "_get_grammar_helper", lambda *_a, _h=h_eos_bad, **_kw: _h)
            model.set_script([0])
            assert eng.generate("p", json_schema={"type": "object"}, max_tokens=4, speculative=False, loop_abort=False).finish_reason == "length"
            model.set_script([1, 0])
            assert (
                eng.chat(
                    [{"role": "user", "content": "hi"}],
                    json_schema={"type": "object"},
                    enable_thinking=True,
                    thinking_budget_tokens=4,
                    answer_max_tokens=4,
                    loop_abort=False,
                ).finish_reason
                == "length"
            )
            model.set_script([0])
            evs_eos_bad = list(
                eng.generate_chat_stream(
                    [{"role": "user", "content": "hi"}],
                    json_schema={"type": "object"},
                    enable_thinking=False,
                    max_tokens=4,
                    speculative=False,
                    loop_abort=False,
                )
            )
            assert evs_eos_bad[-1]["finish_reason"] == "length"

            st_eos_b1 = replace(
                st_b1_ext,
                output_ids=(),
                remaining_tokens=4,
                stop_ids=frozenset({0}),
                grammar=_ScriptedGrammar(bad_cls, pick_seq=[0], eos_token_id=0, vocab_size=int(ltok.vocab_size)),
                matcher=bad_cls(),
            )
            assert continue_b1_state(eng, st_eos_b1).finish_reason == "length"

            st_eos_mtp = replace(
                st_eos_b1,
                grammar=_ScriptedGrammar(bad_cls, pick_seq=[0], eos_token_id=0, vocab_size=int(ltok.vocab_size)),
                matcher=bad_cls(),
            )
            model.mtp = SimpleNamespace(make_cache=lambda *_a, **_kw: SimpleNamespace(offset=0))
            mtp_out = list(_iter_decode_mtp(eng, st_eos_mtp, draft_k=1))
            assert mtp_out[-1][1] is not None and mtp_out[-1][1].finish_reason == "length"
            model.mtp = None

        # Positive control: accepting non-errored matcher + EOS -> "stop"
        r_eos_ok = verify_constrained_mtp_round(
            _ValidateTrueAccept(),
            [10],
            [],
            lambda _r, _b: 0,
            output_prefix=[],
            remaining=4,
            stop_ids=frozenset({0}),
            stop_reason_fn=lambda _t: "stop",
            ff_splice=False,
        )
        assert r_eos_ok["done"] is True and r_eos_ok["reason"] == "stop"
        sl_ok = SimpleNamespace(
            matcher=_ValidateTrueAccept(),
            stop_ids=frozenset({0}),
            phase="answer",
            think_close_id=1,
            output_ids=[],
            remaining_tokens=4,
            telemetry=None,
            finish_reason="length",
            finished=False,
            pending_input=None,
        )
        rolling_min._apply_sampled_token(sl_ok, 0, None, loop_abort=False)
        assert sl_ok.finished is True and sl_ok.finish_reason == "stop"
    finally:
        eng.close()

    # --- P1-3: `continue_qwen3_b1_from_rolling` speculative verify loop fails closed on non-accepting EOS & etok < 0 ---
    class _ToySpecModel:
        vocab_n = 32
        vocab_remap = None
        cfg = SimpleNamespace(is_moe=False, vocab_size=32)

        def forward_hidden(self, toks: mx.array, _cache: Any, **_kw: Any) -> mx.array:
            return mx.zeros((1, int(toks.shape[1]), 8), dtype=mx.float32)

        def project_logits(self, h: mx.array) -> mx.array:
            return mx.zeros((1, int(h.shape[1]), 32), dtype=mx.float32)

    class _FakeDrafter:
        def begin_request(self, _toks: Sequence[int]) -> None:
            pass

        def reset_session(self) -> None:
            pass

        def commit_tokens(self, _toks: Sequence[int]) -> None:
            pass

        def record_outcome(self, _k: int, _acc: int) -> None:
            pass

        def memory_bytes(self) -> int:
            return 0

    monkeypatch.setattr(
        "fast_qwen3.rolling.draft_suffix_candidates_qwen3",
        lambda *_a, **_kw: ([11], 2, 1.0, False),
    )

    toy_tok_q3 = SimpleNamespace(
        stop_token_ids=frozenset({0}),
        eos_token_id=0,
        vocab_size=32,
        decode=lambda ids, skip_special_tokens=False: ",".join(str(int(t)) for t in ids),
    )

    for emit_tok, m_obj, expected_reason in (
        (0, _ScriptedMatcher(stop_after=10, accepting_always=False, vocab_size=32), "length"),  # non-accepting EOS
        (-1, _ScriptedMatcher(stop_after=10, accepting_always=True, vocab_size=32), "length"),  # invalid logit sentinel
        (0, _ScriptedMatcher(stop_after=10, accepting_always=True, vocab_size=32), "stop"),  # accepting EOS
    ):
        monkeypatch.setattr(
            "fast_qwen3.rolling.verify_draft_sequence_b1",
            lambda *_a, _et=emit_tok, **_kw: ([_et], mx.zeros((1, 1, 8), dtype=mx.float32), 0),
        )
        st_q3 = Qwen3B1HandoffState(
            doc_index=0,
            slot_id=0,
            cache=[SimpleNamespace(offset=4)],  # type: ignore[list-item]
            cur_h_1d=mx.zeros((8,), dtype=mx.float32),
            prompt_ids=[1, 2, 3],
            prefill_ids=[1, 2, 3],
            answer_ids=[10],
            pending_token=10,
            remaining_tokens=5,
            max_tokens=6,
            position=4,
            grammar=SimpleNamespace(ltok=SimpleNamespace(vocab_size=32), eos_token_id=0),  # type: ignore[arg-type]
            matcher=m_obj,
            schema_obj=None,
            suffix_drafter=_FakeDrafter(),  # type: ignore[arg-type]
        )
        res_q3, _ = continue_qwen3_b1_from_rolling(
            _ToySpecModel(),  # type: ignore[arg-type]
            toy_tok_q3,
            st_q3,
            lambda **kw: SimpleNamespace(
                finish_reason="length" if kw["hit_max_tokens"] else "stop",
                token_ids=list(kw["answer_ids"]),
            ),
            lambda *_a, **_kw: ({0: 0}, {0: None}, 0),
            new_to_old=np.arange(32, dtype=np.int32),
            suffix_drafter=_FakeDrafter(),  # type: ignore[arg-type]
        )
        assert res_q3.finish_reason == expected_reason


def test_qwen3_max_tokens_zero_deterministic_schema_returns_length_cpu() -> None:
    """Verify Peer Review R3 P1-1: `max_tokens=0` on a deterministic non-empty JSON schema
    (where `new_matcher(consume_upfront=True)` pre-consumes all `upfront_ff` into a stopped,
    accepting state) MUST return `finish_reason='length'` (never `'stop'`) with empty text."""
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen3.rolling import run_qwen3_decode_rolling
    import llguidance

    ltok = llguidance.LLTokenizer("byte")
    eos_id = int(ltok.eos_token)

    class _ByteTok:
        eos_token_id = eos_id
        vocab_size = int(ltok.vocab_size)
        stop_token_ids = frozenset({eos_id})

        def llguidance_tokenizer(self) -> Any:
            return ltok

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return str(ltok.decode_str([int(t) for t in ids]))

    tok = _ByteTok()

    eng = object.__new__(FastQwen3Engine)
    eng.tokenizer = SimpleNamespace(
        stop_token_ids=frozenset({eos_id}),
        eos_token_id=eos_id,
        vocab_size=tok.vocab_size,
        decode=lambda ids, skip_special_tokens=False: tok.decode(list(ids)),
    )
    eng.model = SimpleNamespace(
        vocab_n=tok.vocab_size,
        vocab_remap=None,
        cfg=SimpleNamespace(is_moe=False, num_experts=0, vocab_size=tok.vocab_size),
    )
    eng.last_spec_stats = None
    eng.last_deer_stats = None
    eng._finalize_item = lambda **kw: SimpleNamespace(  # type: ignore[method-assign]
        text=tok.decode(list(kw["answer_ids"])),
        token_ids=list(kw["answer_ids"]),
        finish_reason="length" if kw["hit_max_tokens"] else "stop",
    )

    for schema in (
        {"type": "string", "const": "ok"},
        {"type": "null"},
        {"type": "boolean", "const": True},
    ):
        gram = GrammarHelper(tok, schema, whitespace_flexible=False, eos_token_id=eos_id)
        # Sanity check: default `new_matcher()` pre-consumes all upfront_ff into clean stop.
        assert gram.upfront_ff, f"Expected deterministic upfront_ff for {schema}"
        assert grammar_is_clean_stop(gram.new_matcher()) is True
        assert grammar_is_clean_stop(gram.new_matcher(consume_upfront=False)) is False

        # 1. `FastQwen3Engine._iter_decode_single_impl` with `max_tokens=0`
        items = list(
            eng._iter_decode_single_impl(
                [1, 2],
                _sparse_holder=[None, None],
                prefix_snap=None,
                suffix_ids=[1, 2],
                gram=gram,
                schema_obj=schema,
                max_tokens=0,
                temperature=0.0,
                top_p=1.0,
                seed=0,
                collect_telemetry=False,
                thinking_budget=0,
                speculative=False,
                allow_ff_jump=False,
                allow_session_suffix=False,
            )
        )
        assert len(items) == 1
        emitted_toks, final_item = items[0]
        assert emitted_toks == []
        assert final_item is not None
        assert final_item.text == ""
        assert final_item.token_ids == []
        assert final_item.finish_reason == "length"

        # 2. `run_qwen3_decode_rolling` with `max_tokens=0`
        roll_items, _roll_stats = run_qwen3_decode_rolling(
            eng.model,  # type: ignore[arg-type]
            eng.tokenizer,
            [[1, 2]],
            [gram],
            [schema],
            eng._finalize_item,
            lambda *_a, **_kw: ({}, {}, 0),
            B_slots=1,
            max_tokens=0,
            temperature=0.0,
            top_p=1.0,
            slot_seeds=[0],
            collect_telemetry=False,
        )
        assert len(roll_items) == 1
        assert roll_items[0].text == ""
        assert roll_items[0].token_ids == []
        assert roll_items[0].finish_reason == "length"



