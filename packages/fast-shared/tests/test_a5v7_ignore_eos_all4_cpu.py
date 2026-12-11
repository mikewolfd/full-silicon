"""Pure-CPU tests for `fs-a5v7` Part B: explicit `ignore_eos: bool = False` across all 4 LLM engines."""

from __future__ import annotations

import inspect
import threading
import types
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import pytest


def test_all_four_engines_expose_explicit_ignore_eos_parameter() -> None:
    """`scripts/bench_lib/showcase.py` inspects `generate_batch` signature — MUST NOT hide in `**kwargs`."""
    from fast_gemma4.engine import FastGemma4Engine
    from fast_gpt_oss.engine import FastGptOssEngine
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen4.engine import FastQwen4Engine

    for cls in (FastGemma4Engine, FastQwen3Engine, FastGptOssEngine, FastQwen4Engine):
        sig = inspect.signature(cls.generate_batch)
        assert "ignore_eos" in sig.parameters, f"{cls.__name__}.generate_batch missing explicit ignore_eos"
        param = sig.parameters["ignore_eos"]
        assert param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ), f"{cls.__name__}.generate_batch ignore_eos has wrong kind: {param.kind}"
        assert param.default is False, f"{cls.__name__}.generate_batch ignore_eos default != False"


# ---------------------------------------------------------------------------
# 1. FastGemma4Engine ignore_eos=True vs False (B=1 & B=2 rolling)
# ---------------------------------------------------------------------------


def test_gemma4_ignore_eos_reaches_max_tokens_and_zero_diff_when_false() -> None:
    from fast_gemma4.engine import FastGemma4Engine

    eos_id = 1
    vocab_n = 16
    dim = 8

    class _AlwaysEosGemma4Model:
        def __init__(self) -> None:
            self.hidden_size = dim
            self.window_size = 512
            self.swa_layers = [0]
            self.full_layers = [1]
            self.new_to_old = np.arange(vocab_n, dtype=np.int32)
            self.old_to_new = np.arange(vocab_n, dtype=np.int32)
            self.enable_moe = False
            self.kv_i8 = False

        def _eos_logits(self, b: int, l: int = 1) -> mx.array:
            arr = np.full((b, l, vocab_n), -5.0, dtype=np.float32)
            arr[:, :, eos_id] = 10.0
            return mx.array(arr, dtype=mx.float32)

        def prefill_prefix(self, sys_ids: Any) -> dict[str, Any]:
            return {"l_sys": len(sys_ids)}

        def make_batch_cache(self, pkv: Any, *, batch_size: int, doc_cap_full: int, swa_ring_cap: int) -> dict[str, Any]:
            return {
                "batch_size": batch_size,
                "l_sys": pkv["l_sys"],
                "layers": [{"cap": swa_ring_cap}, {"cap": doc_cap_full}],
            }

        def make_slot_cache(self, pkv: Any, *, batch_size: int, doc_cap_full: int, swa_ring_cap: int, **kw: Any) -> dict[str, Any]:
            del kw
            return {
                "batch_size": batch_size,
                "l_sys": pkv["l_sys"],
                "swa_cap": swa_ring_cap,
                "full_cap": doc_cap_full,
                "drain_slack": 16,
                "layers": [{"cap": swa_ring_cap}, {"cap": doc_cap_full}],
            }

        def prefill_suffix_batch(self, sufs: list[list[int]], cache: Any, **kw: Any) -> tuple[mx.array, mx.array]:
            del cache, kw
            B = len(sufs)
            return self._eos_logits(B, 1), mx.array([len(s) for s in sufs], dtype=mx.int32)

        def prefill_slots_lazy_lg(self, sufs: list[list[int]], slots: list[int], cache: Any, *, return_logits: bool = False, **kw: Any) -> tuple[mx.array, mx.array, list[int]]:
            del slots, kw
            B = len(sufs)
            x = mx.zeros((B, 1, dim), dtype=mx.float32)
            cache["_last_x_in"] = x
            am = mx.full((B,), eos_id, dtype=mx.int32)
            offs = [len(s) for s in sufs]
            return (self._eos_logits(B, 1) if return_logits else x), am, offs

        def forward_step_ragged(self, toks: mx.array, cache: Any, off_cur: Any, **kw: Any) -> mx.array:
            del cache, off_cur, kw
            return self._eos_logits(int(toks.shape[0]), int(toks.shape[1]))

        def forward_decode_step_slot(self, toks: mx.array, cache: Any, off_cur: Any, slot_idx: Any, *, return_logits: bool = False, **kw: Any) -> tuple[mx.array, mx.array]:
            del off_cur, slot_idx, kw
            B = int(toks.shape[0])
            x = mx.zeros((B, 1, dim), dtype=mx.float32)
            cache["_last_x_in"] = x
            am = mx.full((B,), eos_id, dtype=mx.int32)
            return (self._eos_logits(B, 1) if return_logits else x), am

        def compact_cache(self, cache: Any, keep_rows: list[int]) -> Any:
            del keep_rows
            return cache

        def _apply_lm_head(self, x: mx.array, *, apply_softcap: bool = True) -> mx.array:
            del apply_softcap
            return self._eos_logits(int(x.shape[0]), int(x.shape[1]))

    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = _AlwaysEosGemma4Model()
    eng.tokenizer = types.SimpleNamespace(
        bos_token_id=2,
        eos_token_id=eos_id,
        stop_token_ids=frozenset((eos_id,)),
        encode=lambda s, add_special_tokens=False: [2, 3, 4],
        decode=lambda ids, skip_special_tokens=True: " ".join(str(t) for t in ids if (not skip_special_tokens or t != eos_id)),
    )
    eng._gpu_lock = threading.RLock()
    eng.default_mode = "gpu"
    eng.ane_available = False
    eng.default_max_b_slots = 16
    eng.profile = "auto"
    eng.speculative_mode = "auto"
    eng.cascade_hysteresis_k0 = 1
    eng.mtp_drafter = None
    eng.prefix_tree = None
    eng.prefix_disk_store = None
    eng.playbook_gate = None
    eng.proud_runtime = None
    eng._memory_governor = None
    eng._b1_slot_cache_buf = None
    eng._last_prefix_stats = {}
    eng._align_b1_lcp = False
    eng.encode_prompts = lambda prompts, **kw: [[2, 3, 4 + i] for i in range(len(prompts))]
    eng._resolve_prefix_kv = lambda sys_ids, **kw: {"l_sys": len(sys_ids)}
    eng._maybe_get_ane_ring = lambda *a, **kw: None
    eng._maybe_ensure_mtp_drafter = lambda *a, **kw: None
    eng._has_mtp_drafter_candidate = lambda: False
    eng._can_use_prefix_tree = lambda: False
    eng._engine_apple10_nax = lambda: False
    eng._loop_decode_fn = lambda: None
    eng._effective_ane_ring_variant = lambda: None
    eng.resolve_call_kv_i8 = lambda **kw: False
    eng._maybe_reclaim_wave_memory = lambda **kw: None
    eng._acquire_b1_slot_cache = lambda pkv, **kw: eng.model.make_slot_cache(pkv, batch_size=1, **kw)
    eng._release_b1_slot_cache = lambda cache: None
    eng._resolve_session_suffix_drafter = lambda **kw: (None, False)

    # B=1 & B=2 rolling with ignore_eos=False stops immediately at 0 tokens
    res_f1 = eng.generate_batch(["hi"], max_tokens=12, speculative=False, ignore_eos=False)
    assert [it.completion_tokens for it in res_f1.items] == [0]
    res_f2 = eng.generate_batch(["hi", "hello"], max_tokens=12, speculative=False, ignore_eos=False)
    assert [it.completion_tokens for it in res_f2.items] == [0, 0]

    # B=1 & B=2 rolling with ignore_eos=True generates exactly max_tokens=12 on every item!
    res_t1 = eng.generate_batch(["hi"], max_tokens=12, speculative=False, ignore_eos=True)
    assert [it.completion_tokens for it in res_t1.items] == [12]
    assert [it.finish_reason for it in res_t1.items] == ["length"]

    res_t2 = eng.generate_batch(["hi", "hello"], max_tokens=12, speculative=False, ignore_eos=True)
    assert [it.completion_tokens for it in res_t2.items] == [12, 12]
    assert [it.finish_reason for it in res_t2.items] == ["length", "length"]


# ---------------------------------------------------------------------------
# 2. FastQwen3Engine ignore_eos=True vs False (B=1 & static wave)
# ---------------------------------------------------------------------------


def test_qwen3_ignore_eos_reaches_max_tokens_and_zero_diff_when_false() -> None:
    from fast_qwen3.engine import FastQwen3Engine

    eos_id = 1
    vocab_n = 16
    dim = 8

    class _AlwaysEosQwen3Model:
        def __init__(self) -> None:
            self.vocab_remap = None
            self.vocab_n = vocab_n
            self._cold_lm_head = None
            self.cfg = types.SimpleNamespace(
                vocab_size=vocab_n,
                hidden_size=dim,
                is_moe=False,
                num_experts=0,
                final_logit_softcapping=None,
            )

        def make_cache(self, **kw: Any) -> list[Any]:
            del kw
            return []

        def forward_hidden(self, inp: mx.array, cache: Any, **kw: Any) -> mx.array:
            del cache, kw
            return mx.zeros((int(inp.shape[0]), int(inp.shape[1]), dim), dtype=mx.float32)

        def project_logits(self, h: mx.array) -> mx.array:
            B = int(h.shape[0])
            arr = np.full((B, vocab_n), -5.0, dtype=np.float32)
            arr[:, eos_id] = 10.0
            if h.ndim == 3:
                return mx.array(arr[:, None, :], dtype=mx.float32)
            return mx.array(arr, dtype=mx.float32)

    eng = FastQwen3Engine.__new__(FastQwen3Engine)
    eng.model = _AlwaysEosQwen3Model()
    eng.tokenizer = types.SimpleNamespace(
        eos_token_id=eos_id,
        stop_token_ids=frozenset((eos_id,)),
        encode_chat=lambda p, **kw: [2, 3, 4],
        encode=lambda s, add_special_tokens=False: [2, 3],
        decode=lambda ids, skip_special_tokens=True: " ".join(str(t) for t in ids if (not skip_special_tokens or t != eos_id)),
    )
    eng._new_to_old = np.arange(vocab_n, dtype=np.int32)
    eng._new_to_old_mx = mx.array(eng._new_to_old, dtype=mx.int32)
    eng.default_enable_thinking = False
    eng.default_thinking_budget = 0
    eng.default_max_b_slots = 16
    eng.default_mode = "gpu"
    eng._is_low_ram = False
    eng._rolling_auto_host = False
    eng._mlx_cache_limit_mb = 256
    eng.max_prefix_cache_entries = 0
    eng.prefix_tree = None
    eng.mtp_drafter = None
    eng.proud_runtime = None
    eng._engine_rlock = threading.RLock()
    eng._active_stream_id = None
    eng._memory_governor = types.SimpleNamespace(adapt=lambda bs, **kw: types.SimpleNamespace(b_slots=bs))
    eng._resolve_kv_i8 = lambda *a, **kw: "bf16"
    eng._kv_sketch_kwargs = lambda *a, **kw: {}
    eng._loop_decode_fn = lambda: (lambda ids: " ".join(map(str, ids)))
    eng._resolve_session_suffix_drafter = lambda **kw: (None, False)
    eng._prefill_single_with_caches = lambda prompt_ids, **kw: (
        [],
        mx.zeros((1, len(prompt_ids), dim), dtype=mx.float32),
        list(prompt_ids),
    )

    def _always_eos_select(h_2d: mx.array, need_rows: list[int], cur_b: int, **kw: Any):
        del h_2d, cur_b, kw
        return {r: eos_id for r in need_rows}, {r: None for r in need_rows}, 0

    eng._select_tokens_from_hidden = _always_eos_select

    # B=1 & B=2 static with ignore_eos=False stops immediately at 0 tokens
    r_f1 = eng.generate_batch(["hi"], max_tokens=28, speculative=False, rolling=False, ignore_eos=False)
    assert [it.completion_tokens for it in r_f1.items] == [0]
    r_f2 = eng.generate_batch(["hi", "hello"], max_tokens=28, speculative=False, rolling=False, ignore_eos=False)
    assert [it.completion_tokens for it in r_f2.items] == [0, 0]

    # B=1 & B=2 static with ignore_eos=True emits all 28 tokens (even past >=24 loop-check threshold!)
    r_t1 = eng.generate_batch(["hi"], max_tokens=28, speculative=False, rolling=False, ignore_eos=True)
    assert [it.completion_tokens for it in r_t1.items] == [28]
    assert [it.finish_reason for it in r_t1.items] == ["length"]

    r_t2 = eng.generate_batch(["hi", "hello"], max_tokens=28, speculative=False, rolling=False, ignore_eos=True)
    assert [it.completion_tokens for it in r_t2.items] == [28, 28]
    assert [it.finish_reason for it in r_t2.items] == ["length", "length"]


# ---------------------------------------------------------------------------
# 3. FastGptOssEngine ignore_eos=True vs False (B=1 & batched wave)
# ---------------------------------------------------------------------------


def test_gpt_oss_ignore_eos_reaches_max_tokens_and_zero_diff_when_false() -> None:
    from fast_gpt_oss.engine import FastGptOssEngine

    eos_id = 1
    vocab_n = 16

    class _AlwaysEosGptOssModel:
        def __init__(self) -> None:
            self.new_to_old = np.arange(vocab_n, dtype=np.int32)
            self.old_to_new = np.arange(vocab_n, dtype=np.int32)

        def _eos_lg(self, b: int) -> mx.array:
            arr = np.full((b, vocab_n), -5.0, dtype=np.float32)
            arr[:, eos_id] = 10.0
            return mx.array(arr, dtype=mx.float32)

        def alloc_b1_cache(self, max_full_len: int) -> list[dict[str, Any]]:
            del max_full_len
            return []

        def forward_b1(self, toks: mx.array, cache: Any, *, last_only: bool = True) -> mx.array:
            del toks, cache, last_only
            return self._eos_lg(1)[None, :, :]

        def alloc_batch_cache(self, sp: Any, *, B: int, suf_max: int, max_dec: int) -> dict[str, Any]:
            del sp, suf_max, max_dec
            return {"B": B, "layers": []}

        def prefill_batch_suffixes(self, suf_lists: list[list[int]], bc: dict[str, Any], **kw: Any) -> mx.array:
            del bc, kw
            return self._eos_lg(len(suf_lists))

        def append_batch_suffixes(self, extra_lists: list[list[int]], bc: dict[str, Any], **kw: Any) -> mx.array:
            del bc, kw
            return self._eos_lg(len(extra_lists))

        def decode_step_batch(self, tok_mx: mx.array, bc: dict[str, Any], *, samp_indices: Any = None, **kw: Any) -> mx.array:
            del bc, kw
            n = int(samp_indices.shape[0]) if samp_indices is not None else int(tok_mx.shape[0])
            return self._eos_lg(n)

        def compact_batch_cache(self, bc: dict[str, Any], keep_local: list[int]) -> None:
            bc["B"] = len(keep_local)

    eng = FastGptOssEngine.__new__(FastGptOssEngine)
    eng.model = _AlwaysEosGptOssModel()
    eng.tokenizer = types.SimpleNamespace(
        eos_token_id=eos_id,
        end_token_id=eos_id,
        call_token_id=99,
        analysis_stop_token_ids=frozenset((eos_id,)),
        final_stop_token_ids=frozenset((eos_id,)),
        final_channel_seq=(),
        encode=lambda s: [2, 3, 4],
        decode=lambda ids, skip_special_tokens=False: " ".join(str(t) for t in ids),
    )
    eng._lock = threading.RLock()
    eng.default_mode = "auto"
    eng.default_reasoning_effort = "skip"
    eng.new_to_old = np.arange(vocab_n, dtype=np.int32)
    eng.old_to_new = np.arange(vocab_n, dtype=np.int32)
    eng._active_vocab_n = vocab_n
    eng._dummy_pad_id = 0
    eng._trans_ids = ()
    eng._final_channel_seq = ()
    eng._host_memory_bytes = 48 << 30
    eng.encode_prompts = lambda prompts, **kw: [[2, 3, 4] for _ in prompts]
    eng._get_grammar = lambda spec, **kw: None
    eng._prepare_b1_cache_with_tree = lambda ids, **kw: ([], 0, False)
    eng._get_or_compute_prefix = lambda ids, **kw: ({"L_sys": 0}, 0.0, False)
    eng._maybe_reclaim_wave_memory = lambda **kw: None

    # B=1 & B=2 with ignore_eos=False stops immediately on EOS (1 token emitted: the EOS stop token)
    r_f1 = eng.generate_batch(["hi"], max_tokens=20, mode="b1", ignore_eos=False)
    assert [it.completion_tokens for it in r_f1.items] == [1]
    r_f2 = eng.generate_batch(["hi", "hello"], max_tokens=20, mode="batch", ignore_eos=False)
    assert [it.completion_tokens for it in r_f2.items] == [1, 1]

    # B=1 & B=2 with ignore_eos=True ignores EOS & loop abort and generates exactly max_tokens=20!
    r_t1 = eng.generate_batch(["hi"], max_tokens=20, mode="b1", ignore_eos=True)
    assert [it.completion_tokens for it in r_t1.items] == [20]
    assert [it.finish_reason for it in r_t1.items] == ["length"]

    r_t2 = eng.generate_batch(["hi", "hello"], max_tokens=20, mode="batch", ignore_eos=True)
    assert [it.completion_tokens for it in r_t2.items] == [20, 20]
    assert [it.finish_reason for it in r_t2.items] == ["length", "length"]

    # Regression for BLOCKER-3: explicit two-phase reasoning (`reasoning_budget=4, ignore_eos=True`)
    # MUST reach (20, "length") in BOTH mode="b1" and mode="batch"!
    eng._trans_ids = (2,)
    eng.default_reasoning_effort = "low"
    r_tp_b1 = eng.generate_batch(
        ["hi"], max_tokens=20, mode="b1", reasoning_effort="low", reasoning_budget=4, ignore_eos=True
    )
    assert [(it.completion_tokens, it.finish_reason) for it in r_tp_b1.items] == [(20, "length")]

    r_tp_batch = eng.generate_batch(
        ["hi", "hello"], max_tokens=20, mode="batch", reasoning_effort="low", reasoning_budget=4, ignore_eos=True
    )
    assert [(it.completion_tokens, it.finish_reason) for it in r_tp_batch.items] == [
        (20, "length"),
        (20, "length"),
    ]


# ---------------------------------------------------------------------------
# 4. FastQwen4Engine ignore_eos=True vs False (B=1 AR & rolling B=2)
# ---------------------------------------------------------------------------


def test_qwen4_ignore_eos_reaches_max_tokens_and_zero_diff_when_false() -> None:
    from fast_qwen4.engine import FastQwen4Engine

    eos_id = 1
    vocab_n = 16
    dim = 8

    class _FakeCache:
        def __init__(self, b: int) -> None:
            self.b = b
            self.layers: list[Any] = []

    class _AlwaysEosQwen4Model:
        def __init__(self) -> None:
            self.sample_indices = None
            self._cold_lm_head = None
            self.config = types.SimpleNamespace(
                vocab_size=vocab_n,
                max_position_embeddings=512,
                eos_id=eos_id,
                num_hidden_layers=1,
            )

        def lm_head(self, x: mx.array) -> mx.array:
            arr = np.full(x.shape[:-1] + (vocab_n,), -5.0, dtype=np.float32)
            arr[..., eos_id] = 10.0
            return mx.array(arr, dtype=mx.float32)

        def lm_head_argmax(self, row: mx.array, *, telemetry: bool = False, valid_mask: Any = None) -> tuple[mx.array, mx.array]:
            del row, telemetry, valid_mask
            return mx.array(10.0, dtype=mx.float32), mx.array(eos_id, dtype=mx.int32)

        def forward_hidden(self, toks: mx.array, cache: Any, **kw: Any) -> mx.array:
            del cache, kw
            return mx.zeros((int(toks.shape[0]), int(toks.shape[1]), dim), dtype=mx.float32)

    eng = FastQwen4Engine.__new__(FastQwen4Engine)
    eng.model = _AlwaysEosQwen4Model()
    eng.tokenizer = types.SimpleNamespace(
        bos_token_id=2,
        eos_token_id=eos_id,
        encode=lambda s, **kw: [2, 3, 4],
        decode=lambda ids, skip_special_tokens=True: " ".join(str(t) for t in ids if (not skip_special_tokens or t != eos_id)),
        parse_assistant_response_ids=lambda ids, tools=None: {
            "content": "",
            "reasoning_content": None,
            "tool_calls": [],
        },
    )
    eng._lock = threading.RLock()
    eng._closed = False
    eng._active_stream_id = None
    eng.proud_runtime = None
    eng.stop_ids = frozenset((eos_id,))
    eng.new_to_old = np.arange(vocab_n, dtype=np.int32)
    eng.old_to_new = np.arange(vocab_n, dtype=np.int32)
    eng._active_uma_head_view = None
    eng._active_uma_head_ref = None
    eng.gdn_state_mode = "fp32"
    eng._prefix_budget_bytes = 0
    eng.prefix_disk_dir = None
    eng.prefix_disk_budget_mb = 0
    eng.prefix_disk_min_tokens = 256
    eng.prefix_disk_admission_min_hits = 2
    eng.prefix_disk_pin_sessions = False
    eng.prefix_disk_snapshot_stride = 256
    eng.prefix_disk_snapshot_codec = "fp32"
    eng.prefix_disk_store = None
    eng._rolling_cache = {}
    eng._ple_packed_caches = {}
    eng.last_mtp_stats = None
    eng._make_b1_cache = lambda cap: _FakeCache(1)
    eng._prefill = lambda ids, cache: mx.zeros((1, 1, dim), dtype=mx.float32)
    eng._encode_batch_prompt = lambda p, **kw: [2, 3, 4]
    eng._resolve_mtp_draft_k = lambda **kw: 0

    # Test single-request AR `generate(..., ignore_eos=False/True)`
    g_f = eng.generate("hi", max_tokens=24, speculative=False, ignore_eos=False)
    assert g_f.completion_tokens == 0 and g_f.finish_reason == "stop"

    g_t = eng.generate("hi", max_tokens=24, speculative=False, ignore_eos=True)
    assert g_t.completion_tokens == 24 and g_t.finish_reason == "length"

    # Test `FastQwen4RollingEngine.generate_batch` stop_ids & loop_abort propagation via spy _run_pass
    from fast_qwen4.rolling import FastQwen4RollingEngine, GenerationItem

    roll = FastQwen4RollingEngine.__new__(FastQwen4RollingEngine)
    roll.engine = eng
    roll.b_slots = 2
    roll.gdn_state_mode = "fp32"
    roll.capacity = 512
    roll.speculative = False
    roll.prefix_tree = None
    roll.prefix_disk_store = None
    roll._encode_prompts = lambda prompts, **kw: [[2, 3, 4] for _ in prompts]
    roll.ple_cache_stats = lambda: {}

    captured: list[dict[str, Any]] = []

    def _fake_run_pass(
        prompts_ids: list[list[int]],
        budgets: list[int],
        *,
        stop_ids_per_doc: list[frozenset[int]],
        loop_abort: bool,
        **kw: Any,
    ) -> list[GenerationItem]:
        del kw
        captured.append({"stop_ids_per_doc": list(stop_ids_per_doc), "loop_abort": bool(loop_abort)})
        items = []
        for idx, b in enumerate(budgets):
            stops = stop_ids_per_doc[idx]
            out = []
            for _ in range(b):
                if eos_id in stops:
                    break
                out.append(eos_id)
            items.append(
                GenerationItem(
                    text="",
                    token_ids=out,
                    finish_reason="length" if len(out) >= b else "stop",
                    prompt_tokens=len(prompts_ids[idx]),
                    completion_tokens=len(out),
                )
            )
        return items

    roll._run_pass = _fake_run_pass
    eng._rolling_cache[(2, "fp32")] = roll

    res_bf = eng.generate_batch(["a", "b"], max_tokens=20, batch_size=2, speculative=False, ignore_eos=False)
    assert [it.completion_tokens for it in res_bf.items] == [0, 0]
    assert captured[-1]["stop_ids_per_doc"] == [frozenset((eos_id,)), frozenset((eos_id,))]
    assert captured[-1]["loop_abort"] is True

    res_bt = eng.generate_batch(["a", "b"], max_tokens=20, batch_size=2, speculative=False, ignore_eos=True)
    assert [it.completion_tokens for it in res_bt.items] == [20, 20]
    assert [it.finish_reason for it in res_bt.items] == ["length", "length"]
    assert captured[-1]["stop_ids_per_doc"] == [frozenset(), frozenset()]
    assert captured[-1]["loop_abort"] is False

    # Regression for WARNING-1: per-slot `_slot_loop_abort` disables loop-abort for unconstrained ignore_eos=True slots
    # even inside a mixed-schema batch, and `_run_two_pass_chat_single(..., ignore_eos=True)` honors ignore_eos!
    from fast_qwen4.rolling import _slot_loop_abort

    slot_unconstrained_ign = types.SimpleNamespace(helper=None, stop_ids=frozenset(), think_close_id=None)
    slot_schema_doc = types.SimpleNamespace(helper=object(), stop_ids=frozenset((eos_id,)), think_close_id=None)
    slot_think_ign = types.SimpleNamespace(helper=None, stop_ids=frozenset((7,)), think_close_id=7)
    slot_think_norm = types.SimpleNamespace(helper=None, stop_ids=frozenset((eos_id, 7)), think_close_id=7)
    assert _slot_loop_abort(slot_unconstrained_ign, True) is False
    assert _slot_loop_abort(slot_schema_doc, True) is True
    assert _slot_loop_abort(slot_think_ign, True) is False
    assert _slot_loop_abort(slot_think_norm, True) is True

    eng.tokenizer.encode = lambda s, **kw: [7] if "</think>" in str(s) else [2, 3, 4]
    eng._forward = lambda toks, cache: mx.zeros((1, 1, dim), dtype=mx.float32)
    eng._decode = lambda tid, cache: mx.zeros((1, 1, dim), dtype=mx.float32)
    tp_ign = eng._run_two_pass_chat_single(
        [2, 3, 4],
        think_budget=4,
        answer_max=16,
        temperature=0.0,
        top_p=1.0,
        seed=0,
        json_schema=None,
        whitespace_flexible=None,
        collect_telemetry=False,
        loop_abort=True,
        tools=None,
        effort="low",
        ignore_eos=True,
    )
    assert tp_ign.answer_tokens == 16 and tp_ign.finish_reason == "length"
