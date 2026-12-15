"""Pure-CPU tests for raw unmasked decode opt-out in `FastQwen3Engine` (fs-e4w5 Part B)."""

from __future__ import annotations

import inspect
import threading
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen3.engine as q3_engine_mod
from fast_qwen3.engine import FastQwen3Engine
from fast_qwen3.model import GrowingKVCache
from fast_shared.outcome_eval.ptq_freerun import (
    _batched_free_generate_qwen3,
    repeat_ngram_rate,
    score_math500_free_running,
)


def _make_stub_engine(
    *,
    vocab_n: int = 512,
    eos_id: int = 1,
    logits_fn: Callable[[int, int, int], np.ndarray],
    mtp_drafter: Any | None = None,
    max_b_slots: int = 16,
) -> tuple[FastQwen3Engine, list[dict[str, Any]]]:
    """Create a zero-GPU `FastQwen3Engine` whose stub model calls `logits_fn(slot_id, step_i, last_tok)`."""
    cache_calls: list[dict[str, Any]] = []
    _vocab_n = int(vocab_n)
    _eos_id = int(eos_id)

    class _StubTok:
        eos_token_id = _eos_id
        stop_token_ids = frozenset({_eos_id})
        vocab_size = _vocab_n
        think_open_id = 2
        think_close_id = 3

        def __init__(self) -> None:
            self.backend_tokenizer = SimpleNamespace(
                get_vocab_size=lambda with_added_tokens=True: _vocab_n,
                token_to_id=lambda _tok: None,
            )

        def encode(self, _text: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [5, 6]

        def encode_chat(
            self,
            prompt: Any,
            *,
            system_prompt: str | None = None,
            enable_thinking: bool = False,
        ) -> list[int]:
            _ = prompt, system_prompt
            return [5, 6, 7, 2] if enable_thinking else [5, 6, 7, 2, 3]

        def encode_think_close_suffix(self, *, trailing_newline_before_close: bool = True) -> list[int]:
            _ = trailing_newline_before_close
            return [4, 3, 4]

        def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            # Distinct non-table prose words so loop-breaker & loop detector treat repeats as prose
            return " ".join(f"tok{int(t)}" for t in ids if int(t) not in (_eos_id, 2, 3))

    class _StubModel:
        vocab_remap = None
        has_full_vocab_fallback = False
        model_dir = None
        vocab_n = _vocab_n
        cfg = SimpleNamespace(
            vocab_size=_vocab_n,
            hidden_size=4,
            is_moe=False,
            head_dim=64,
            linear_key_head_dim=32,
            linear_conv_kernel_dim=4,
            num_hidden_layers=1,
            layer_types=["full_attention"],
        )

        def make_cache(
            self,
            *,
            kv_step: int = 256,
            kv_i8: bool | str = False,
            batch_size: int = 1,
            **_kw: Any,
        ) -> list[GrowingKVCache]:
            cache_calls.append({"batch_size": batch_size, "kv_step": kv_step, "kv_i8": kv_i8})
            c = GrowingKVCache(step=kv_step)
            c._step_i = 0  # type: ignore[attr-defined]
            c._slots = list(range(batch_size))  # type: ignore[attr-defined]
            return [c]

        def precompute_rope_trig(self, pos_mx: mx.array) -> tuple[mx.array, mx.array]:
            sh = (int(pos_mx.shape[0]), 1, int(pos_mx.shape[1]), 4)
            return mx.zeros(sh, dtype=mx.float32), mx.zeros(sh, dtype=mx.float32)

        def forward_hidden(self, input_ids: mx.array, cache: list[Any], **_kw: Any) -> mx.array:
            ids_np = np.asarray(input_ids, dtype=np.int32)
            b, s = int(ids_np.shape[0]), int(ids_np.shape[1])
            c0 = cache[0]
            step_i = int(getattr(c0, "_step_i", c0.offset))
            if hasattr(c0, "_step_i"):
                c0._step_i = step_i + 1
            c0.offset = int(c0.offset) + s
            arr = np.zeros((b, s, 4), dtype=np.float32)
            for r in range(b):
                for j in range(s):
                    arr[r, j, 0] = float(r)
                    arr[r, j, 1] = float(step_i)
                    arr[r, j, 2] = float(ids_np[r, j])
                    arr[r, j, 3] = float(j)
            return mx.array(arr, dtype=mx.float32)

        def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
            _ = full_vocab
            h_np = np.asarray(h.astype(mx.float32))
            if h_np.ndim == 2:
                h_np = h_np[:, None, :]
                squeeze = True
            else:
                squeeze = False
            b, s, _ = h_np.shape
            out = np.empty((b, s, vocab_n), dtype=np.float32)
            for r in range(b):
                for j in range(s):
                    slot_id = int(round(float(h_np[r, j, 0])))
                    step_i = int(round(float(h_np[r, j, 1])))
                    last_tok = int(round(float(h_np[r, j, 2])))
                    out[r, j] = logits_fn(slot_id, step_i, last_tok)
            return mx.array(out[:, 0, :] if squeeze else out, dtype=mx.float32)

    eng = FastQwen3Engine(
        model=_StubModel(),  # type: ignore[arg-type]
        tokenizer=_StubTok(),  # type: ignore[arg-type]
        mtp_drafter=mtp_drafter,
        kv_i8="bf16",
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        warmup=False,
    )
    eng.default_max_b_slots = max_b_slots
    eng._is_low_ram = False
    eng._is_apple10 = False
    eng._rolling_auto_host = False
    eng._lock = threading.RLock()
    eng._memory_governor = SimpleNamespace(adapt=lambda bs, **_kw: SimpleNamespace(b_slots=bs))  # type: ignore[assignment]
    return eng, cache_calls


def test_engine_raw_decode_signature_defaults_remain_true_cpu() -> None:
    """Production serving defaults MUST stay `repeat_penalty=True, abort_on_catastrophic_loop=True`."""
    for method_name in (
        "_iter_decode_single",
        "_decode_single",
        "_decode_wave_batched",
        "generate_batch",
        "generate_stream",
        "generate",
    ):
        sig = inspect.signature(getattr(FastQwen3Engine, method_name))
        assert sig.parameters["repeat_penalty"].default is True, f"{method_name} repeat_penalty default changed"
        assert (
            sig.parameters["abort_on_catastrophic_loop"].default is True
        ), f"{method_name} abort_on_catastrophic_loop default changed"


@pytest.mark.parametrize("period", [1, 2, 3, 4, 8])
def test_raw_decode_recovers_unmasked_cycles_b1_and_b16_cpu(
    period: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On stuck `p=1..8` cycles, `(False, False)` runs full `max_tokens` with 0x CTIR deflation at B=1 and B=16."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        vocab_n = 512
        max_tokens = 192
        cycle = [20 + k for k in range(period)]
        lb_calls = 0
        abort_calls = 0
        orig_lb = q3_engine_mod.compute_loop_breaker_penalties
        orig_abort = q3_engine_mod.detect_catastrophic_token_loop

        def _spy_lb(*a: Any, **kw: Any) -> dict[int, float]:
            nonlocal lb_calls
            lb_calls += 1
            return orig_lb(*a, **kw)

        def _spy_abort(*a: Any, **kw: Any) -> tuple[int, int] | None:
            nonlocal abort_calls
            abort_calls += 1
            return orig_abort(*a, **kw)

        monkeypatch.setattr(q3_engine_mod, "compute_loop_breaker_penalties", _spy_lb)
        monkeypatch.setattr(q3_engine_mod, "detect_catastrophic_token_loop", _spy_abort)

        # Markov-escaped logits: primary cycle token beats unique escape token by margin 3.0 (< -16.0 penalty).
        # Once deflected to an escape token (>= 100), emits unique incrementing tokens (no further loop!).
        def _markov_escape_logits(_slot: int, step_i: int, last_tok: int) -> np.ndarray:
            lg = np.full((vocab_n,), -30.0, dtype=np.float32)
            if step_i > 0 and last_tok >= 100:
                nxt_esc = min(vocab_n - 1, 100 + step_i)
                lg[nxt_esc] = 20.0
                return lg
            primary = cycle[step_i % period]
            escape = min(vocab_n - 1, 100 + step_i)
            lg[primary] = 10.0
            lg[escape] = 7.0  # margin 3.0 -> flipped by -16.0 repeat_penalty
            return lg

        eng, _ = _make_stub_engine(vocab_n=vocab_n, logits_fn=_markov_escape_logits, max_b_slots=16)

        # 1. Default serving (True, True) masks the Markov-escaped cycle below loop8 < 0.15
        res_def = eng.generate("loop", max_tokens=max_tokens, temperature=0.0, speculative=False)
        assert lb_calls > 0
        assert repeat_ngram_rate(res_def.token_ids, n=8) < 0.15

        # 2. Raw unmasked (False, False) at B=1: exact cycle, full length, 0 penalty/abort calls, 0x CTIR deflation
        lb_calls = 0
        abort_calls = 0
        res_raw_b1 = eng.generate(
            "loop",
            max_tokens=max_tokens,
            temperature=0.0,
            speculative=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        expected_seq = [cycle[i % period] for i in range(max_tokens)]
        assert res_raw_b1.token_ids == expected_seq
        assert res_raw_b1.finish_reason == "length"
        assert lb_calls == 0
        assert abort_calls == 0
        assert repeat_ngram_rate(res_raw_b1.token_ids, n=8) >= 0.85

        # 3. Raw unmasked (False, False) at B=16 via generate_batch (including rolling=False)
        lb_calls = 0
        abort_calls = 0
        prompts_16 = [f"loop_{i}" for i in range(16)]
        res_raw_b16 = eng.generate_batch(
            prompts_16,
            max_tokens=max_tokens,
            batch_size=16,
            temperature=0.0,
            rolling=False,
            speculative=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        assert len(res_raw_b16.items) == 16
        assert all(it.token_ids == expected_seq and it.finish_reason == "length" for it in res_raw_b16.items)
        assert lb_calls == 0
        assert abort_calls == 0

        # 4. Also verify high-margin cycle (margin 35 > 16) early-aborts under default (True, True)
        #    and recovers full length (0x CTIR deflation) under _batched_free_generate_qwen3 at B=1 and B=16!
        def _extreme_margin_logits(_slot: int, step_i: int, _last_tok: int) -> np.ndarray:
            lg = np.full((vocab_n,), -20.0, dtype=np.float32)
            lg[cycle[step_i % period]] = 30.0
            return lg

        eng_ext, _ = _make_stub_engine(vocab_n=vocab_n, logits_fn=_extreme_margin_logits, max_b_slots=16)
        res_ext_def = eng_ext.generate("loop", max_tokens=max_tokens, temperature=0.0, speculative=False)
        expected_abort_len = max(24, 16 * period)
        assert len(res_ext_def.token_ids) == expected_abort_len
        assert res_ext_def.finish_reason == "length"

        # Independent toggle check: repeat_penalty=False, abort_on_catastrophic_loop=True still early-aborts
        lb_calls = 0
        abort_calls = 0
        res_no_pen_abort = eng_ext.generate(
            "loop",
            max_tokens=max_tokens,
            temperature=0.0,
            speculative=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=True,
        )
        assert lb_calls == 0 and abort_calls > 0
        assert len(res_no_pen_abort.token_ids) == expected_abort_len

        # Independent toggle check: repeat_penalty=True, abort_on_catastrophic_loop=False runs to max_tokens
        lb_calls = 0
        abort_calls = 0
        res_pen_no_abort = eng_ext.generate(
            "loop",
            max_tokens=max_tokens,
            temperature=0.0,
            speculative=False,
            repeat_penalty=True,
            abort_on_catastrophic_loop=False,
        )
        assert lb_calls > 0 and abort_calls == 0
        assert len(res_pen_no_abort.token_ids) == max_tokens

        # ptq-freerun _batched_free_generate_qwen3 end-to-end at B=1 and B=16
        for bs, n_docs in ((1, 1), (16, 16)):
            lb_calls = 0
            abort_calls = 0
            gens, obs_b = _batched_free_generate_qwen3(
                eng_ext,
                [f"p{i}" for i in range(n_docs)],
                enable_thinking=True,
                max_tokens=max_tokens,
                temperature=0.0,
                batch_size=bs,
            )
            assert obs_b == bs
            assert lb_calls == 0 and abort_calls == 0
            scored = score_math500_free_running(
                [{"id": f"m{i}", "level": 1, "answer": "42"} for i in range(n_docs)],
                gens,
                eng_ext.tokenizer,
                bf16_mean_tokens=48.0,
            )
            assert scored["mean_tokens"] == float(max_tokens)
            assert scored["ctir_vs_bf16"] == pytest.approx(max_tokens / 48.0, abs=1e-4)
            assert scored["repeat_8gram_loop_rate_pct"] == 100.0
    finally:
        mx.set_default_device(prev_dev)


def test_raw_decode_preserves_eos_blocks_rolling_bypass_and_covers_stream_think_mtp_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify EOS still stops, rolling cannot silently bypass opt-out, and stream/think/MTP paths honor flags."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        vocab_n = 128
        eos_id = 1
        lb_calls = 0
        abort_calls = 0
        orig_lb = q3_engine_mod.compute_loop_breaker_penalties
        orig_abort = q3_engine_mod.detect_catastrophic_token_loop

        def _spy_lb(*a: Any, **kw: Any) -> dict[int, float]:
            nonlocal lb_calls
            lb_calls += 1
            return orig_lb(*a, **kw)

        def _spy_abort(*a: Any, **kw: Any) -> tuple[int, int] | None:
            nonlocal abort_calls
            abort_calls += 1
            return orig_abort(*a, **kw)

        monkeypatch.setattr(q3_engine_mod, "compute_loop_breaker_penalties", _spy_lb)
        monkeypatch.setattr(q3_engine_mod, "detect_catastrophic_token_loop", _spy_abort)

        # 1. EOS still terminates cleanly under (False, False) (unlike ignore_eos=True)
        def _eos_at_5(_slot: int, step_i: int, _last_tok: int) -> np.ndarray:
            lg = np.full((vocab_n,), -20.0, dtype=np.float32)
            lg[eos_id if step_i >= 5 else 20] = 20.0
            return lg

        eng_eos, _ = _make_stub_engine(vocab_n=vocab_n, eos_id=eos_id, logits_fn=_eos_at_5)
        res_eos = eng_eos.generate(
            "hi", max_tokens=64, temperature=0.0, speculative=False, repeat_penalty=False, abort_on_catastrophic_loop=False
        )
        assert res_eos.token_ids == [20, 20, 20, 20, 20]
        assert res_eos.finish_reason == "stop"

        res_eos_b = eng_eos.generate_batch(
            ["a", "b"],
            max_tokens=64,
            batch_size=2,
            temperature=0.0,
            rolling=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        assert all(it.token_ids == [20, 20, 20, 20, 20] and it.finish_reason == "stop" for it in res_eos_b.items)

        # 2. generate_batch with rolling=True and rolling="auto" falls back to static when opt-out is set
        def _const_loop(_slot: int, _step_i: int, _last_tok: int) -> np.ndarray:
            lg = np.full((vocab_n,), -20.0, dtype=np.float32)
            lg[20] = 30.0
            return lg

        rolling_called = 0

        def _forbid_rolling(*_a: Any, **_kw: Any) -> Any:
            nonlocal rolling_called
            rolling_called += 1
            raise AssertionError("run_qwen3_decode_rolling must not bypass repeat_penalty/abort_on_catastrophic_loop")

        monkeypatch.setattr(q3_engine_mod, "run_qwen3_decode_rolling", _forbid_rolling)
        eng_roll, _ = _make_stub_engine(vocab_n=vocab_n, eos_id=eos_id, logits_fn=_const_loop, max_b_slots=16)
        eng_roll._rolling_auto_host = True

        for roll_opt in (True, "auto"):
            lb_calls = 0
            abort_calls = 0
            res_r = eng_roll.generate_batch(
                [f"p{i}" for i in range(16)],
                max_tokens=48,
                batch_size=16,
                temperature=0.0,
                rolling=roll_opt,
                speculative=False,
                repeat_penalty=False,
                abort_on_catastrophic_loop=False,
            )
            assert rolling_called == 0
            assert lb_calls == 0 and abort_calls == 0
            assert all(len(it.token_ids) == 48 for it in res_r.items)
            assert res_r.stats["decode_path"] in ("static", "static_fallback")

        # 3. generate_stream honors (False, False) vs default (True, True)
        lb_calls = 0
        abort_calls = 0
        stream_toks: list[int] = []
        stream_final = None
        for toks, item in eng_roll.generate_stream(
            "s",
            max_tokens=48,
            temperature=0.0,
            speculative=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        ):
            stream_toks.extend(toks)
            if item is not None:
                stream_final = item
        assert stream_final is not None
        assert len(stream_final.token_ids) == 48 and stream_toks == [20] * 48
        assert lb_calls == 0 and abort_calls == 0

        # 3b. generate_stream default (True, True) early-aborts at 24 tokens
        lb_calls = 0
        abort_calls = 0
        stream_def_final = None
        for _toks, item in eng_roll.generate_stream("s", max_tokens=48, temperature=0.0, speculative=False):
            if item is not None:
                stream_def_final = item
        assert stream_def_final is not None
        assert len(stream_def_final.token_ids) == 24 and abort_calls > 0 and lb_calls > 0

        # 4. Phase-1 budgeted thinking (`thinking_budget > 0`) respects repeat_penalty=False
        lb_calls = 0
        abort_calls = 0
        res_th = eng_roll.generate(
            "think",
            max_tokens=48,
            enable_thinking=True,
            thinking_budget_tokens=16,
            allow_short_thinking_budget=True,
            temperature=0.0,
            speculative=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        assert len(res_th.token_ids) == 48
        assert lb_calls == 0 and abort_calls == 0

        # 5. MTP speculative path (`pen_near`, `d_pen`, `_pick_greedy_gpu`) respects (False, False)
        class _RewindKV(GrowingKVCache):
            def __init__(self) -> None:
                super().__init__(step=64)

            def rewind_to(self, off: int) -> None:
                self.offset = int(off)

        class _MtpStub:
            def make_cache(self) -> _RewindKV:
                return _RewindKV()

            def forward_hidden(self, tok_mx: mx.array, _prev_h: mx.array, _model: Any, cache: _RewindKV) -> mx.array:
                b, s = int(tok_mx.shape[0]), int(tok_mx.shape[1])
                cache.offset = int(cache.offset) + s
                return mx.zeros((b, s, 4), dtype=mx.float32)

        def _mtp_logits(_slot: int, _step_i: int, _last_tok: int) -> np.ndarray:
            lg = np.full((vocab_n,), -20.0, dtype=np.float32)
            lg[20] = 10.0
            lg[21] = 7.0  # margin 3.0 -> flipped by repeat_penalty=True
            return lg

        eng_mtp, _ = _make_stub_engine(vocab_n=vocab_n, eos_id=eos_id, logits_fn=_mtp_logits, mtp_drafter=_MtpStub())
        monkeypatch.setattr(eng_mtp.model, "make_cache", lambda **_kw: [_RewindKV()])

        lb_calls = 0
        abort_calls = 0
        res_mtp_raw = eng_mtp._decode_single(
            [5, 6, 7, 8],
            prefix_snap=None,
            suffix_ids=[5, 6, 7, 8],
            gram=None,
            schema_obj=None,
            max_tokens=48,
            temperature=0.0,
            top_p=1.0,
            seed=0,
            thinking_budget=0,
            speculative=True,
            collect_telemetry=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        assert res_mtp_raw.token_ids == [20] * 48
        assert lb_calls == 0 and abort_calls == 0

        lb_calls = 0
        res_mtp_def = eng_mtp._decode_single(
            [5, 6, 7, 8],
            prefix_snap=None,
            suffix_ids=[5, 6, 7, 8],
            gram=None,
            schema_obj=None,
            max_tokens=48,
            temperature=0.0,
            top_p=1.0,
            seed=0,
            thinking_budget=0,
            speculative=True,
            collect_telemetry=False,
        )
        assert lb_calls > 0
        assert 21 in res_mtp_def.token_ids

        # 6. B=16 default (True, True) early-abort/masking vs independent toggles
        def _high_margin_loop(_slot: int, _step_i: int, _last_tok: int) -> np.ndarray:
            lg = np.full((vocab_n,), -20.0, dtype=np.float32)
            lg[20] = 30.0
            return lg

        eng_b16, _ = _make_stub_engine(vocab_n=vocab_n, eos_id=eos_id, logits_fn=_high_margin_loop, max_b_slots=16)
        p16 = [f"q{i}" for i in range(16)]
        lb_calls = abort_calls = 0
        res_b16_def = eng_b16.generate_batch(p16, max_tokens=48, batch_size=16, temperature=0.0, rolling=False)
        assert all(len(it.token_ids) == 24 for it in res_b16_def.items) and lb_calls > 0 and abort_calls > 0

        lb_calls = abort_calls = 0
        res_b16_ft = eng_b16.generate_batch(
            p16, max_tokens=48, batch_size=16, temperature=0.0, rolling=False, repeat_penalty=False, abort_on_catastrophic_loop=True
        )
        assert all(len(it.token_ids) == 24 for it in res_b16_ft.items) and lb_calls == 0 and abort_calls > 0

        lb_calls = abort_calls = 0
        res_b16_tf = eng_b16.generate_batch(
            p16, max_tokens=48, batch_size=16, temperature=0.0, rolling=False, repeat_penalty=True, abort_on_catastrophic_loop=False
        )
        assert all(len(it.token_ids) == 48 for it in res_b16_tf.items) and lb_calls > 0 and abort_calls == 0

        # 7. breaker_handoff tail loop respects (False, False)
        class _TripBreaker:
            def __init__(self) -> None:
                self.tripped = False

            def observe(self, _drafted: int, _accepted: int, *, allow_trip: bool = True) -> bool:
                if allow_trip:
                    self.tripped = True
                    return True
                return False

        class _MtpTripStub(_MtpStub):
            def make_circuit_breaker(self, **_kw: Any) -> _TripBreaker:
                return _TripBreaker()

        monkeypatch.setattr(q3_engine_mod, "should_use_speculative_qwen", lambda *_a, **_kw: True)
        eng_bh, _ = _make_stub_engine(vocab_n=vocab_n, eos_id=eos_id, logits_fn=_mtp_logits, mtp_drafter=_MtpTripStub())
        monkeypatch.setattr(eng_bh.model, "make_cache", lambda **_kw: [_RewindKV()])
        spec_stats: dict[str, Any] = {}
        lb_calls = abort_calls = 0
        res_bh = eng_bh._decode_single(
            [5, 6, 7, 8],
            prefix_snap=None,
            suffix_ids=[5, 6, 7, 8],
            gram=None,
            schema_obj=None,
            max_tokens=48,
            temperature=0.0,
            top_p=1.0,
            seed=0,
            thinking_budget=0,
            speculative=None,
            collect_telemetry=False,
            allow_session_suffix=False,
            spec_stats=spec_stats,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        assert spec_stats.get("breaker_handoff") is True
        assert res_bh.token_ids == [20] * 48
        assert lb_calls == 0 and abort_calls == 0

        # 8. Constrained-grammar path respects abort_on_catastrophic_loop=False (_decode_single & _decode_wave_batched)
        class _AllowAllMatcher:
            def validate_tokens(self, _toks: Sequence[int]) -> bool:
                return True

            def try_consume_tokens(self, toks: Sequence[int]) -> int:
                return len(toks)

            def consume_token(self, _tok: int) -> bool:
                return True

            def consume_tokens(self, _toks: Sequence[int]) -> bool:
                return True

            def is_stopped(self) -> bool:
                return False

            def is_accepting(self) -> bool:
                return False

            def compute_ff_tokens(self) -> list[int]:
                return []

            def deep_copy(self) -> "_AllowAllMatcher":
                return _AllowAllMatcher()

            def rollback(self, _count: int) -> bool:
                return True

        class _StubGram:
            upfront_ff: list[int] = []
            schema_obj: dict[str, Any] = {}
            ltok = SimpleNamespace(vocab_size=vocab_n)

            def new_matcher(self) -> _AllowAllMatcher:
                return _AllowAllMatcher()

            def pick_valid_token(
                self, _matcher: Any, _work: np.ndarray, argmax_idx: int, **_kw: Any
            ) -> tuple[int, bool]:
                return int(argmax_idx), False

        gram = _StubGram()
        lb_calls = abort_calls = 0
        res_g_raw = eng_b16._decode_wave_batched(
            [[5, 6], [5, 6]],
            prefix_snap=None,
            wave_suffix_ids=[[5, 6], [5, 6]],
            grammars=[gram, gram],  # type: ignore[list-item]
            schema_objs=[{}, {}],
            max_tokens=48,
            temperature=0.0,
            collect_telemetry=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        assert all(len(it.token_ids) == 48 for it in res_g_raw) and lb_calls == 0 and abort_calls == 0

        lb_calls = abort_calls = 0
        res_g_def = eng_b16._decode_wave_batched(
            [[5, 6], [5, 6]],
            prefix_snap=None,
            wave_suffix_ids=[[5, 6], [5, 6]],
            grammars=[gram, gram],  # type: ignore[list-item]
            schema_objs=[{}, {}],
            max_tokens=48,
            temperature=0.0,
            collect_telemetry=False,
        )
        assert all(len(it.token_ids) == 24 for it in res_g_def) and abort_calls > 0

        lb_calls = abort_calls = 0
        res_gs_raw = eng_b16._decode_single(
            [5, 6],
            prefix_snap=None,
            suffix_ids=[5, 6],
            gram=gram,  # type: ignore[arg-type]
            schema_obj={},
            max_tokens=48,
            temperature=0.0,
            thinking_budget=0,
            speculative=False,
            collect_telemetry=False,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
        )
        assert len(res_gs_raw.token_ids) == 48 and lb_calls == 0 and abort_calls == 0
    finally:
        mx.set_default_device(prev_dev)
