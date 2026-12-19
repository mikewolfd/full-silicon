"""Pure-CPU integration tests for opt-in B=1 DEER+CALM in `FastQwen3Engine` (`fs-vchs`)."""

from __future__ import annotations

import inspect
import threading
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3.engine import FastQwen3Engine
from fast_qwen3.model import GrowingKVCache, _EXACT_VERIFY_MODE
from fast_qwen3.tokenizer import QwenVocabRemapper
from fast_shared.deer_controller import DEERConfig

# Small deterministic vocabulary covering cues, punctuation, inducer, answers, and CALM stems.
_VOCAB_ITEMS: dict[int, str] = {
    0: "pad",
    1: "<|im_end|>",
    2: "<think>",
    3: "</think>",
    4: "\n\n",
    5: "Step",
    6: " calc",
    7: ".",
    8: " Wait",
    9: "The",
    10: " final",
    11: " answer",
    12: " is",
    13: " \\boxed{",
    14: "42",
    15: "}",
    16: "Done",
    17: "Hmm",
    18: " continue",
    19: " more",
    20: "?",
    21: "Hold",
    22: "So",
}
_INDUCER_IDS = [3, 4, 9, 10, 11, 12, 13]
_INDUCER_TEXT = "</think>\n\nThe final answer is \\boxed{"
_PLAIN_INDUCER_IDS = [3, 4, 9, 10, 11, 12]
_PLAIN_INDUCER_TEXT = "</think>\n\nThe final answer is "


def _make_deer_stub_engine(
    *,
    logits_fn: Callable[[list[int], int, bool], np.ndarray],
    vocab_n: int = 32,
    vocab_remap: QwenVocabRemapper | None = None,
    has_full_vocab_fallback: bool = False,
) -> tuple[FastQwen3Engine, dict[str, Any]]:
    """Build a zero-GPU `FastQwen3Engine` with an exact-history rollback-capable KV cache."""
    trace: dict[str, Any] = {
        "exact_calls": [],
        "forward_lens": [],
    }
    _vocab_n = int(vocab_n)
    _remap = vocab_remap
    _has_full = bool(has_full_vocab_fallback)

    class _StubTok:
        eos_token_id = 1
        stop_token_ids = frozenset({1})
        vocab_size = _vocab_n
        think_open_id = 2
        think_close_id = 3

        def __init__(self) -> None:
            self.backend_tokenizer = SimpleNamespace(
                get_vocab_size=lambda with_added_tokens=True: _vocab_n,
                token_to_id=lambda _tok: None,
            )

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if text == _INDUCER_TEXT:
                return list(_INDUCER_IDS)
            if text == _PLAIN_INDUCER_TEXT:
                return list(_PLAIN_INDUCER_IDS)
            by_str = {
                "\n\n": [4],
                "Wait": [8],
                " Wait": [8],
                "Hmm": [17],
                "Hold": [21],
                "Alternatively": [18, 19],
            }
            return list(by_str.get(text, [5, 6]))

        def encode_chat(
            self,
            prompt: Any,
            *,
            system_prompt: str | None = None,
            enable_thinking: bool = False,
        ) -> list[int]:
            _ = prompt, system_prompt
            return [5, 6, 2] if enable_thinking else [5, 6, 2, 3]

        def encode_think_close_suffix(self, *, trailing_newline_before_close: bool = True) -> list[int]:
            _ = trailing_newline_before_close
            return [3, 4]

        def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
            out = []
            for tid in ids:
                t = int(tid)
                if skip_special_tokens and t in (1, 2, 3):
                    continue
                out.append(_VOCAB_ITEMS.get(t, f"tok{t}"))
            return "".join(out)

    class _HistoryKVCache(GrowingKVCache):
        def __init__(self, step: int = 256) -> None:
            super().__init__(step=step)
            self.history: list[int] = []

        def rewind_to(self, new_offset: int) -> None:
            super().rewind_to(new_offset)
            self.history = self.history[: int(new_offset)]

    class _StubModel:
        vocab_remap = _remap
        has_full_vocab_fallback = _has_full
        model_dir = None
        vocab_n = _vocab_n if _remap is None else _remap.vocab_size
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

        def make_cache(self, *, kv_step: int = 256, **_kw: Any) -> list[_HistoryKVCache]:
            return [_HistoryKVCache(step=kv_step)]

        def forward_hidden(self, input_ids: mx.array, cache: list[Any], **_kw: Any) -> mx.array:
            ids_np = np.asarray(input_ids, dtype=np.int32)
            b, s = int(ids_np.shape[0]), int(ids_np.shape[1])
            in_exact = bool(_EXACT_VERIFY_MODE.get())
            trace["forward_lens"].append((s, in_exact))
            if s == len(_INDUCER_IDS) and list(ids_np[0]) == _INDUCER_IDS:
                trace["exact_calls"].append(in_exact)
            c0 = cache[0]
            if b == 1 and isinstance(c0, _HistoryKVCache):
                c0.history.extend(int(t) for t in ids_np[0])
                c0.offset = len(c0.history)
                hist_snapshot = list(c0.history)
            else:
                c0.offset = int(c0.offset) + s
                hist_snapshot = [int(t) for t in ids_np[0]]
            # Encode cache offset + last token into hidden tensor for stateless project_logits lookup
            c0._last_hist = hist_snapshot  # type: ignore[attr-defined]
            c0._last_exact = in_exact  # type: ignore[attr-defined]
            arr = np.zeros((b, s, 4), dtype=np.float32)
            for r in range(b):
                for j in range(s):
                    arr[r, j, 0] = float(len(hist_snapshot))
                    arr[r, j, 1] = float(ids_np[r, j])
                    arr[r, j, 2] = 1.0 if in_exact else 0.0
            arr_mx = mx.array(arr, dtype=mx.float32)
            self._last_cache = c0  # type: ignore[attr-defined]
            return arr_mx

        def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
            h_np = np.asarray(h.astype(mx.float32))
            squeeze = h_np.ndim == 2
            if squeeze:
                h_np = h_np[:, None, :]
            b, s, _ = h_np.shape
            c0 = getattr(self, "_last_cache", None)
            hist = list(getattr(c0, "_last_hist", [])) if c0 is not None else []
            in_exact = bool(getattr(c0, "_last_exact", False)) if c0 is not None else False
            full_out = np.empty((b, s, _vocab_n), dtype=np.float32)
            for r in range(b):
                for j in range(s):
                    full_out[r, j] = logits_fn(hist, int(round(float(h_np[r, j, 1]))), in_exact)
            if _remap is not None and not (full_vocab and has_full_vocab_fallback):
                out = full_out[:, :, _remap.new_to_old]
            else:
                out = full_out
            return mx.array(out[:, 0, :] if squeeze else out, dtype=mx.float32)

    eng = FastQwen3Engine(
        model=_StubModel(),  # type: ignore[arg-type]
        tokenizer=_StubTok(),  # type: ignore[arg-type]
        mtp_drafter=None,
        kv_i8="bf16",
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        warmup=False,
    )
    eng.default_max_b_slots = 4
    eng._is_low_ram = False
    eng._is_apple10 = False
    eng._rolling_auto_host = False
    eng._lock = threading.RLock()
    eng._memory_governor = SimpleNamespace(adapt=lambda bs, **_kw: SimpleNamespace(b_slots=bs))  # type: ignore[assignment]
    return eng, trace


def _one_hot_logits(winner: int, *, margin: float = 10.0, runner_up: int = 16, runner_logit: float = 0.0, vocab_n: int = 32) -> np.ndarray:
    z = np.full((vocab_n,), -20.0, dtype=np.float32)
    z[runner_up] = float(runner_logit)
    z[winner] = float(margin)
    return z


def test_deer_signature_defaults_strictly_opt_in_cpu() -> None:
    for method in (FastQwen3Engine.generate, FastQwen3Engine.generate_stream, FastQwen3Engine.generate_batch):
        sig = inspect.signature(method)
        assert sig.parameters["deer_early_exit"].default is False
        assert sig.parameters["deer_config"].default is None

    eng, _ = _make_deer_stub_engine(logits_fn=lambda _h, _t, _e: _one_hot_logits(1))
    with pytest.raises(TypeError, match="deer_config"):
        eng.generate("hi", enable_thinking=True, deer_early_exit=True, deer_config={"tau": 0.9})  # type: ignore[arg-type]


def test_deer_single_pass_accept_exact_verify_and_calm_mask_cpu() -> None:
    # Base trajectory without DEER:
    # prompt [5, 6, 2] -> generates 5, 6, 7 ('.'), 8 (' Wait') -> then loops 18, 19 forever until cap!
    # Inside DEER inducer probe (history ends with _INDUCER_IDS):
    #   emits '42' (14, high prob ~0.9999) then '}' (15, high prob ~0.9999) -> conf >= 0.90 -> ACCEPT!
    # During CALM window (after '}'):
    #   model tries to emit rethink token 8 (' Wait') with logit 10.0 vs legal runner-up 16 ('Done') at 9.0.
    #   CALM -1e9 bias MUST suppress 8 and select 16 ('Done'), then stop cleanly after calm_steps=2!
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            # Post-exit CALM test (NC2): adversarial rethink stem 8 beats legal token 16 unless masked!
            return _one_hot_logits(8, margin=10.0, runner_up=16, runner_logit=9.0)
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19]
        if gen_len < len(scripted):
            return _one_hot_logits(scripted[gen_len], margin=10.0)
        return _one_hot_logits(18 + (gen_len % 2), margin=10.0)

    eng, trace = _make_deer_stub_engine(logits_fn=logits_fn)
    cfg = DEERConfig(
        tau=0.90,
        min_think_tokens=4,
        cooldown_tokens=4,
        calm_steps=2,
        max_answer_tokens=6,
        reserve_tokens=16,
    )

    # 1. Baseline default (`deer_early_exit=False`): hits max_tokens=40, 0 probes
    base = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
    )
    assert base.finish_reason == "length"
    assert len(base.token_ids) == 40
    assert eng.last_deer_stats is None
    assert trace["exact_calls"] == []

    # 2. Negative control NC3 (`tau=1.01`): byte-identical to default, 0 probes
    nc3 = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=DEERConfig(tau=1.01, min_think_tokens=4, cooldown_tokens=4, reserve_tokens=16),
    )
    assert nc3.token_ids == base.token_ids
    assert nc3.finish_reason == base.finish_reason
    assert eng.last_deer_stats is None

    # 3. Non-thinking (`enable_thinking=False`): 0 probes, unaffected
    nt_base = eng.generate("solve", enable_thinking=False, max_tokens=12, repeat_penalty=False, abort_on_catastrophic_loop=False)
    nt_deer = eng.generate(
        "solve",
        enable_thinking=False,
        max_tokens=12,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert nt_deer.token_ids == nt_base.token_ids
    assert eng.last_deer_stats is None

    # 4. Active opt-in DEER (`deer_early_exit=True`):
    #    Replaces cue token 8 (' Wait') with [*_INDUCER_IDS, 14, 15], suppresses 8 -> picks 16 twice, stops cleanly!
    out = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert out.finish_reason == "stop"
    assert out.token_ids == [5, 6, 7, *_INDUCER_IDS, 14, 15, 16, 16]
    assert 8 not in out.token_ids  # replaced cue AND CALM-masked post-exit!
    assert "The final answer is \\boxed{42}DoneDone" in out.text
    assert trace["exact_calls"] == [True]  # Single-call exact_verify_context(True) verified!
    assert eng.last_deer_stats is not None
    assert eng.last_deer_stats["accepted"] is True
    assert eng.last_deer_stats["probes"] == 1
    assert eng.last_deer_stats["calm_steps_applied"] == 2

    # 5. Streaming parity: generate_stream yields exact same tokens and NEVER leaks replaced cue token 8!
    streamed: list[int] = []
    final_stream = None
    for chunk, item in eng.generate_stream(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    ):
        streamed.extend(chunk)
        if item is not None:
            final_stream = item
    assert final_stream is not None
    assert streamed == out.token_ids
    assert final_stream.token_ids == out.token_ids
    assert 8 not in streamed


def test_deer_rejected_probe_exact_rollback_and_trajectory_parity_cpu() -> None:
    # Inside DEER probe: low-confidence (logits 0.2 vs 0.0 -> p ~ 0.55 < 0.90) -> REJECTED!
    # Cache MUST roll back so post-probe generation is 100% bit-exact with deer_early_exit=False!
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=0.2, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=10.0)
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19, 1]
        # Verify cache history never retained leaked inducer tokens after rollback!
        assert 9 not in hist and 13 not in hist
        if gen_len < len(scripted):
            return _one_hot_logits(scripted[gen_len], margin=10.0)
        return _one_hot_logits(1, margin=10.0)

    eng, trace = _make_deer_stub_engine(logits_fn=logits_fn)
    cfg = DEERConfig(
        tau=0.90,
        min_think_tokens=4,
        cooldown_tokens=4,
        calm_steps=2,
        max_answer_tokens=6,
        reserve_tokens=16,
    )

    base = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
    )
    deer = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert deer.token_ids == base.token_ids == [5, 6, 7, 8, 18, 19]
    assert deer.finish_reason == base.finish_reason == "stop"
    assert trace["exact_calls"] == [True]
    assert eng.last_deer_stats is not None
    assert eng.last_deer_stats["probes"] == 1
    assert eng.last_deer_stats["accepted"] is False
    assert eng.last_deer_stats["rejected_probes"] == 1
    assert eng.last_deer_stats["wasted_probe_tokens"] == len(_INDUCER_IDS) + 1


def test_deer_two_phase_thinking_budget_accept_and_reasoning_split_cpu() -> None:
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            return _one_hot_logits(2, margin=10.0, runner_up=16, runner_logit=9.0)  # <think> blocked by CALM!
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19]
        if gen_len < len(scripted):
            return _one_hot_logits(scripted[gen_len], margin=10.0)
        return _one_hot_logits(18, margin=10.0)

    eng, trace = _make_deer_stub_engine(logits_fn=logits_fn)
    cfg = DEERConfig(
        tau=0.90,
        min_think_tokens=4,
        cooldown_tokens=4,
        calm_steps=2,
        max_answer_tokens=6,
        reserve_tokens=16,
    )
    # Default two-phase thinking (auto_answer_reserve=True -> thinking_budget=384, bound_answer_to_total=True)
    out = eng.generate(
        "solve",
        enable_thinking=True,
        max_tokens=512,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert out.finish_reason == "stop"
    assert out.reasoning == "Step calc."
    assert out.text == "The final answer is \\boxed{42}DoneDone"
    assert out.token_ids == [9, 10, 11, 12, 13, 14, 15, 16, 16]
    assert trace["exact_calls"] == [True]
    assert eng.last_deer_stats is not None
    assert eng.last_deer_stats["accepted"] is True
    assert eng.last_deer_stats["calm_steps_applied"] == 2


def test_deer_vocab_remap_and_batched_b_gt_1_bypass_cpu() -> None:
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            return _one_hot_logits(8, margin=10.0, runner_up=16, runner_logit=9.0)
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19, 1]
        return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

    # Active vocab remap (subset of full 32-token vocab without full_vocab_fallback)
    remap = QwenVocabRemapper(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19], dtype=np.int32), 32)
    eng, trace = _make_deer_stub_engine(
        logits_fn=logits_fn,
        vocab_remap=remap,
        has_full_vocab_fallback=False,
    )
    cfg = DEERConfig(tau=0.90, min_think_tokens=4, cooldown_tokens=4, calm_steps=1, max_answer_tokens=6, reserve_tokens=16)

    # B=1 remapped model works cleanly
    out = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert out.finish_reason == "stop"
    assert out.token_ids == [5, 6, 7, *_INDUCER_IDS, 14, 15, 16]
    assert trace["exact_calls"] == [True]

    # B > 1 batched free-text (`generate_batch` with batch_size=2) bypasses DEER cleanly
    trace["exact_calls"].clear()
    batched = eng.generate_batch(
        ["solve 1", "solve 2"],
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=20,
        batch_size=2,
        rolling=False,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert len(batched.items) == 2
    assert trace["exact_calls"] == []
    assert "deer" not in batched.stats


def test_deer_vocab_remap_full_vocab_fallback_trims_padding_and_avoids_cold_head_cpu() -> None:
    import math

    # Tied-embedding model with padded vocab_size=36, tok_real_vocab=32, vocab_remap active,
    # has_full_vocab_fallback=True, and huge logit on padding ID 35 (> 31).
    def logits_with_pad(_hist: list[int], _last_tok: int, _exact: bool) -> np.ndarray:
        z = np.full((36,), -20.0, dtype=np.float32)
        z[18] = 0.0
        z[14] = 12.0
        z[35] = 100.0  # out-of-vocab padding row MUST be excluded from argmax & logsumexp!
        return z

    remap = QwenVocabRemapper(np.array([1, 2, 3, 4, 5, 14, 15, 16, 18], dtype=np.int32), 36)
    eng, _ = _make_deer_stub_engine(
        logits_fn=logits_with_pad,
        vocab_n=36,
        vocab_remap=remap,
        has_full_vocab_fallback=True,
    )
    eng._tok_real_vocab = 32
    eng.tokenizer.backend_tokenizer = SimpleNamespace(
        get_vocab_size=lambda with_added_tokens=True: 32,
        token_to_id=lambda _tok: None,
    )
    tok_id, prob = eng._deer_best_token_and_prob(mx.zeros((1, 1, 4), dtype=mx.float32))
    assert tok_id == 14
    expected_p = math.exp(12.0 - math.log(math.exp(12.0) + math.exp(0.0) + 30.0 * math.exp(-20.0)))
    assert math.isclose(prob, expected_p, rel_tol=1e-4)

    # When _cold_lm_head is attached, avoid disk-streaming full_vocab=True and use pruned active remap.
    full_vocab_flags: list[bool] = []
    orig_proj = eng.model.project_logits

    def spy_proj(h: mx.array, *, full_vocab: bool = False) -> mx.array:
        full_vocab_flags.append(bool(full_vocab))
        return orig_proj(h, full_vocab=full_vocab)

    eng.model._cold_lm_head = object()  # type: ignore[attr-defined]
    eng.model.project_logits = spy_proj  # type: ignore[method-assign]
    tok_cold, prob_cold = eng._deer_best_token_and_prob(mx.zeros((1, 1, 4), dtype=mx.float32))
    assert full_vocab_flags == [False]
    assert tok_cold == 14
    assert prob_cold > 0.999


def test_deer_permuted_tied_embedding_unpermutes_and_trims_padding_cpu() -> None:
    import math
    import mlx.nn as nn
    from fast_qwen3.model import PermutedTiedEmbedding

    # Real PermutedTiedEmbedding over vocab_size=36 with tok_real_vocab=32:
    # place real token 14 at permuted slot 0 and padding token 35 at permuted slot 1!
    perm = [14, 35] + [i for i in range(36) if i not in (14, 35)]
    base_emb = nn.Embedding(36, 4)
    w = np.zeros((36, 4), dtype=np.float32)
    w[:, 0] = -20.0
    w[18, 0] = 0.0
    w[14, 0] = 12.0
    w[35, 0] = 100.0  # padding row at permuted slot 1 MUST be excluded!
    base_emb.weight = mx.array(w, dtype=mx.float32)
    perm_emb = PermutedTiedEmbedding(base_emb, np.array(perm, dtype=np.int32), leading_k=16)

    eng, _ = _make_deer_stub_engine(
        logits_fn=lambda _h, _t, _e: np.zeros((36,), dtype=np.float32),
        vocab_n=36,
        vocab_remap=None,
        has_full_vocab_fallback=True,
    )
    eng._tok_real_vocab = 32
    eng.model.embed_tokens = perm_emb  # type: ignore[attr-defined]
    eng.model.lm_head = None  # type: ignore[attr-defined]
    eng.model._cold_lm_head = None  # type: ignore[attr-defined]
    eng.model.project_logits = lambda h, *, full_vocab=False: perm_emb.as_linear(h, full_vocab=full_vocab)  # type: ignore[method-assign]

    h = mx.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=mx.float32)
    tok_id, prob = eng._deer_best_token_and_prob(h)
    assert tok_id == 14
    expected_p = math.exp(12.0 - math.log(math.exp(12.0) + math.exp(0.0) + 30.0 * math.exp(-20.0)))
    assert math.isclose(prob, expected_p, rel_tol=1e-4)


def test_deer_exact_max_tokens_clean_calm_stop_finish_reason_cpu() -> None:
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            return _one_hot_logits(8, margin=10.0, runner_up=16, runner_logit=9.0)
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19]
        return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

    eng, _ = _make_deer_stub_engine(logits_fn=logits_fn)
    # Single-pass emits [5, 6, 7] (3) + _INDUCER_IDS (7) + [14, 15] (2) + CALM [16, 16] (2) = 14 tokens.
    # Use reserve_tokens=0 with cap=14? Note should_probe requires n + max(reserve, len(ind)+max_ans) < cap,
    # so use max_answer_tokens=2, calm_steps=1, cap=13 -> [5,6,7](3) + ind(7) + [14,15](2) + calm(1) = 13 == cap!
    cfg_exact_cap = DEERConfig(
        tau=0.90,
        min_think_tokens=4,
        cooldown_tokens=4,
        calm_steps=1,
        max_answer_tokens=2,
        reserve_tokens=0,
    )
    out = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=14,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=DEERConfig(
            tau=0.90,
            min_think_tokens=4,
            cooldown_tokens=4,
            calm_steps=2,
            max_answer_tokens=2,
            reserve_tokens=0,
        ),
    )
    assert len(out.token_ids) == 14
    assert out.finish_reason == "stop"

    # Also verify calm_steps=0 at exact cap in two-phase mode
    out_tp0 = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=384,
        max_tokens=7,  # strip_inducer_think_prefix yields [9,10,11,12,13,14,15] (len 7 == max_tokens)
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=DEERConfig(
            tau=0.90,
            min_think_tokens=4,
            cooldown_tokens=4,
            calm_steps=0,
            max_answer_tokens=2,
            reserve_tokens=0,
        ),
    )
    assert len(out_tp0.token_ids) == 7
    assert out_tp0.finish_reason == "stop"
    _ = cfg_exact_cap


def test_deer_single_pass_telemetry_excludes_replaced_cue_and_multitoken_think_close_cpu() -> None:
    # 1. Verify collect_telemetry=True does NOT append telemetry for the replaced cue token on DEER accept
    def logits_accept(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            return _one_hot_logits(16, margin=10.0)
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19]
        return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

    eng, _ = _make_deer_stub_engine(logits_fn=logits_accept)
    cfg = DEERConfig(tau=0.90, min_think_tokens=4, cooldown_tokens=4, calm_steps=2, max_answer_tokens=6, reserve_tokens=16)
    out = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        collect_telemetry=True,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert out.telemetry is not None
    # Emitted pre-exit tokens: [5, 6, 7] (3 telemetry entries), cue 8 replaced (0 entries), CALM [16, 16] (2 entries)
    assert len(out.telemetry) == 5

    # 2. Verify multi-token split "</" + "think>" disarms single-pass DEER so later cues do NOT probe
    _VOCAB_ITEMS[23] = "</"
    _VOCAB_ITEMS[24] = "think>"
    try:
        def logits_multi_close(hist: list[int], _last_tok: int, _exact: bool) -> np.ndarray:
            gen_len = len(hist) - 3
            # Generates "Step", "</", "think>", ".", " Wait", <|im_end|>
            scripted = [5, 23, 24, 7, 8, 1]
            return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

        eng2, trace2 = _make_deer_stub_engine(logits_fn=logits_multi_close)
        out2 = eng2.generate(
            "solve",
            enable_thinking=True,
            thinking_budget_tokens=0,
            max_tokens=40,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
            deer_early_exit=True,
            deer_config=cfg,
        )
        assert out2.token_ids == [5, 23, 24, 7, 8]
        assert trace2["exact_calls"] == []
        assert eng2.last_deer_stats is not None and eng2.last_deer_stats["probes"] == 0
    finally:
        _VOCAB_ITEMS.pop(23, None)
        _VOCAB_ITEMS.pop(24, None)


def test_deer_quant_kv_probe_span_exceeding_page_size_rejected_cpu() -> None:
    eng, _ = _make_deer_stub_engine(logits_fn=lambda _h, _t, _e: _one_hot_logits(1))
    orig_make = eng.model.make_cache

    def make_qcache(**kw: Any) -> list[Any]:
        cs = orig_make(**kw)
        cs[0]._qcache = SimpleNamespace(
            page_size=32,
            offset=0,
            max_fused_q_len=128,
            defer_seal_active=False,
            _sparse=None,
        )
        return cs

    eng.model.make_cache = make_qcache  # type: ignore[method-assign]
    # _INDUCER_IDS has length 7; max_answer_tokens=27 -> 7 + 26 = 33 > 32 -> ValueError!
    with pytest.raises(ValueError, match="1-page rollback backup"):
        eng.generate(
            "solve",
            enable_thinking=True,
            thinking_budget_tokens=0,
            max_tokens=64,
            repeat_penalty=False,
            abort_on_catastrophic_loop=False,
            deer_early_exit=True,
            deer_config=DEERConfig(max_answer_tokens=27),
        )
    # Default max_answer_tokens=20 -> 7 + 19 = 26 <= 32 -> succeeds!
    res = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=64,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=DEERConfig(max_answer_tokens=20),
    )
    assert res.finish_reason == "stop"


def test_deer_engine_part_b_calm_blocks_think_close_no_double_close_cpu() -> None:
    """Part B: CALM suppresses think_close_id (</think>) inside FastQwen3Engine with zero double-</think>."""
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            # Adversarial live nol2k_1.log bug: model tries to emit </think> (3) during CALM!
            return _one_hot_logits(3, margin=10.0, runner_up=16, runner_logit=9.0)
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19]
        return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

    eng, _ = _make_deer_stub_engine(logits_fn=logits_fn)
    cfg = DEERConfig(tau=0.90, min_think_tokens=4, cooldown_tokens=4, calm_steps=2, max_answer_tokens=6, reserve_tokens=16)
    out = eng.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg,
    )
    assert out.finish_reason == "stop"
    # Exactly ONE think_close_id (from inducer) and ZERO duplicate </think> tokens during CALM!
    assert out.token_ids.count(3) == 1
    assert out.token_ids == [5, 6, 7, *_INDUCER_IDS, 14, 15, 16, 16]


def test_deer_engine_part_c_plain_inducer_no_boxed_leak_and_non_think_parity_cpu() -> None:
    """Part C: Plain-QA inducer eliminates \\boxed{} leaks, strips raw EOS cleanly, and preserves non-think parity."""
    # 1. Deferred bare '.' followed by newline closes cleanly; CALM suppresses </think> (3) -> picks 16 ('Done')
    def logits_fn(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_PLAIN_INDUCER_IDS) :] == _PLAIN_INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if (
            len(hist) >= len(_PLAIN_INDUCER_IDS) + 1
            and hist[-(len(_PLAIN_INDUCER_IDS) + 1) : -1] == _PLAIN_INDUCER_IDS
            and last_tok == 14
        ):
            return _one_hot_logits(7, margin=12.0, runner_up=18, runner_logit=0.0)  # bare '.' defers by 1 tok
        if (
            len(hist) >= len(_PLAIN_INDUCER_IDS) + 2
            and hist[-(len(_PLAIN_INDUCER_IDS) + 2) : -2] == _PLAIN_INDUCER_IDS
            and last_tok == 7
        ):
            return _one_hot_logits(4, margin=12.0, runner_up=18, runner_logit=0.0)  # '\n\n' closes deferred '.'
        if len(hist) > len(_PLAIN_INDUCER_IDS) + 6 and _PLAIN_INDUCER_IDS == hist[6 : 6 + len(_PLAIN_INDUCER_IDS)]:
            return _one_hot_logits(3, margin=10.0, runner_up=16, runner_logit=9.0)  # </think> blocked by CALM!
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19]
        return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

    eng, _ = _make_deer_stub_engine(logits_fn=logits_fn)
    cfg_plain = DEERConfig(
        tau=0.90,
        min_think_tokens=4,
        cooldown_tokens=4,
        calm_steps=2,
        max_answer_tokens=6,
        reserve_tokens=16,
        inducer_mode="plain",
    )
    out = eng.generate(
        "Who won?",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg_plain,
    )
    assert out.finish_reason == "stop"
    assert "\\boxed" not in out.text
    assert out.token_ids.count(3) == 1
    assert "The final answer is42.\n\nDoneDone" in out.text or "The final answer is 42.\n\nDoneDone" in out.text
    assert eng.last_deer_stats is not None and eng.last_deer_stats["inducer_mode"] == "plain"

    # 2. Single-phase generate_stream plain-mode EOS: 0 raw EOS tokens leaked, finish_reason='stop', calm_steps=0
    def logits_plain_eos(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_PLAIN_INDUCER_IDS) :] == _PLAIN_INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if (
            len(hist) >= len(_PLAIN_INDUCER_IDS) + 1
            and hist[-(len(_PLAIN_INDUCER_IDS) + 1) : -1] == _PLAIN_INDUCER_IDS
            and last_tok == 14
        ):
            return _one_hot_logits(1, margin=12.0, runner_up=18, runner_logit=0.0)  # EOS closes plain answer!
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19]
        return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

    eng_eos, _ = _make_deer_stub_engine(logits_fn=logits_plain_eos)
    streamed: list[int] = []
    final_stream = None
    for chunk, item in eng_eos.generate_stream(
        "Who won?",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg_plain,
    ):
        streamed.extend(chunk)
        if item is not None:
            final_stream = item
    assert final_stream is not None
    assert final_stream.finish_reason == "stop"
    assert 1 not in streamed and 1 not in final_stream.token_ids
    assert streamed == final_stream.token_ids == [5, 6, 7, *_PLAIN_INDUCER_IDS, 14]
    assert eng_eos.last_deer_stats is not None and eng_eos.last_deer_stats["calm_steps_applied"] == 0

    # 3. Two-phase exact-cap plain-mode EOS: strip_inducer_think_prefix yields [9, 10, 11, 12, 14] (len 5 == max_tokens)
    #    MUST report finish_reason == "stop" (NOT "length") and leak 0 raw EOS tokens!
    cfg_plain_cap = DEERConfig(
        tau=0.90,
        min_think_tokens=4,
        cooldown_tokens=4,
        calm_steps=2,
        max_answer_tokens=4,
        reserve_tokens=0,
        inducer_mode="plain",
    )
    out_tp_eos = eng_eos.generate(
        "Who won?",
        enable_thinking=True,
        thinking_budget_tokens=384,
        max_tokens=5,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg_plain_cap,
    )
    assert out_tp_eos.token_ids == [9, 10, 11, 12, 14]
    assert 1 not in out_tp_eos.token_ids
    assert out_tp_eos.finish_reason == "stop"

    # 4. Zero non-thinking regression with plain mode + budget fallback enabled
    nt_base = eng.generate("Who won?", enable_thinking=False, max_tokens=12, repeat_penalty=False, abort_on_catastrophic_loop=False)
    nt_plain = eng.generate(
        "Who won?",
        enable_thinking=False,
        max_tokens=12,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg_plain,
    )
    assert nt_plain.token_ids == nt_base.token_ids
    assert eng.last_deer_stats is None


def test_deer_engine_part_a_early_abort_and_part_c_zero_probe_budget_fallback_cpu() -> None:
    """Part A early-abort saves probe tokens on rollback; Part C 75%/88% fallback rescues zero-cue cap."""
    # 1. Part A: hopeless first token inside probe (p ~= 0.125 < 0.90**6 ~= 0.531) aborts at step 0!
    def logits_hopeless(hist: list[int], _last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            # 8 tokens tied at logit 0.0 -> top1 p = 1/8 = 0.125 < 0.90**6 (~0.5314) -> instant BnB abort!
            z = np.full((32,), -20.0, dtype=np.float32)
            for tid in (14, 16, 17, 18, 19, 20, 21, 22):
                z[tid] = 0.0
            z[14] = 0.01
            return z
        gen_len = len(hist) - 3
        scripted = [5, 6, 7, 8, 18, 19, 1]
        assert 9 not in hist and 13 not in hist
        return _one_hot_logits(scripted[min(gen_len, len(scripted) - 1)], margin=10.0)

    eng_bnb, _ = _make_deer_stub_engine(logits_fn=logits_hopeless)
    cfg_bnb = DEERConfig(tau=0.90, min_think_tokens=4, cooldown_tokens=4, calm_steps=2, max_answer_tokens=6, reserve_tokens=16)
    base_bnb = eng_bnb.generate(
        "solve", enable_thinking=True, thinking_budget_tokens=0, max_tokens=40, repeat_penalty=False, abort_on_catastrophic_loop=False
    )
    out_bnb = eng_bnb.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=40,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg_bnb,
    )
    assert out_bnb.token_ids == base_bnb.token_ids
    assert eng_bnb.last_deer_stats is not None
    assert eng_bnb.last_deer_stats["early_aborted_probes"] == 1
    assert eng_bnb.last_deer_stats["wasted_probe_tokens"] == len(_INDUCER_IDS)  # 0 extra decode steps!

    # 2. Part C: Zero-cue trajectory hitting cap=60 gets rescued at 75% (tok 45+) by budget_fallback!
    def logits_zero_cue(hist: list[int], last_tok: int, _exact: bool) -> np.ndarray:
        if hist[-len(_INDUCER_IDS) :] == _INDUCER_IDS:
            return _one_hot_logits(14, margin=12.0, runner_up=18, runner_logit=0.0)
        if len(hist) >= len(_INDUCER_IDS) + 1 and hist[-(len(_INDUCER_IDS) + 1) : -1] == _INDUCER_IDS and last_tok == 14:
            return _one_hot_logits(15, margin=12.0, runner_up=18, runner_logit=0.0)
        if 15 in hist:
            return _one_hot_logits(16, margin=10.0)
        gen_len = len(hist) - 3
        # Repeats "Step calc." with ZERO cue words ("Wait"/"So"/etc.)!
        return _one_hot_logits([5, 6, 7][gen_len % 3], margin=10.0)

    eng_fb, _ = _make_deer_stub_engine(logits_fn=logits_zero_cue)
    cfg_fb = DEERConfig(
        tau=0.90,
        min_think_tokens=10,
        cooldown_tokens=10,
        calm_steps=1,
        max_answer_tokens=4,
        reserve_tokens=12,
        budget_fallback_fractions=(0.75, 0.88),
    )
    # Without budget fallback -> hits cap=60 with 0 probes
    out_no_fb = eng_fb.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=60,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=DEERConfig(
            tau=0.90,
            min_think_tokens=10,
            cooldown_tokens=10,
            calm_steps=1,
            max_answer_tokens=4,
            reserve_tokens=12,
            budget_fallback_fractions=(),
        ),
    )
    assert out_no_fb.finish_reason == "length"
    assert eng_fb.last_deer_stats is not None and eng_fb.last_deer_stats["probes"] == 0

    # With 75%/88% budget fallback -> rescues cleanly before cap!
    out_fb = eng_fb.generate(
        "solve",
        enable_thinking=True,
        thinking_budget_tokens=0,
        max_tokens=60,
        repeat_penalty=False,
        abort_on_catastrophic_loop=False,
        deer_early_exit=True,
        deer_config=cfg_fb,
    )
    assert out_fb.finish_reason == "stop"
    assert "\\boxed{42}" in out_fb.text
    assert eng_fb.last_deer_stats is not None
    assert eng_fb.last_deer_stats["accepted"] is True
    assert eng_fb.last_deer_stats["cue_probes"] == 0
    assert eng_fb.last_deer_stats["fallback_probes"] == 1
