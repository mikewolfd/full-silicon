"""Pure-CPU regression tests for `fs-unjm` Part B (speculative top-1 `argmax_batch` fast path
under active `llguidance` grammar masks in `FastQwen4RollingEngine._run_pass`).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_qwen4 as fq4
from fast_qwen4 import engine as fq4_engine_mod
from fast_qwen4.model import ColdLMHeadWrapper
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)
from fast_shared.grammar import safe_argmax_1d


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(2026)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


class _ToyTok:
    def __init__(self, vocab_size: int, eos_id: int = 0) -> None:
        self.vocab_size = int(vocab_size)
        self.mapped_vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_id)
        self.bos_token_id = int(eos_id)
        self.endoftext_id = int(eos_id)

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        del allow_special
        return [1 + (ord(c) % max(1, self.vocab_size - 1)) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(f"w{int(i)}" for i in ids)


class _SpyHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        *,
        weight: mx.array | None = None,
        enable_argmax_batch: bool = True,
    ) -> None:
        super().__init__()
        self._vocab = int(vocab_size)
        self._weight = mx.eye(vocab_size, dtype=mx.float32) if weight is None else weight
        self.weight = None
        self.scales = None
        self.biases = None
        self.bias = None
        self.spec = {"mode": "cold_disk"}
        self.call_shapes: list[tuple[int, ...]] = []
        self.call_inputs: list[np.ndarray] = []
        self.argmax_batch_count = 0
        self.force_argmax: list[int] | None = None
        self._enable_argmax_batch = bool(enable_argmax_batch)

    @property
    def size(self) -> int:
        return self._vocab

    def __call__(self, x: mx.array) -> mx.array:
        self.call_shapes.append(tuple(int(d) for d in x.shape))
        self.call_inputs.append(np.asarray(x.astype(mx.float32)).copy())
        return x.astype(mx.float32) @ self._weight.T

    def reset_spy(self) -> None:
        self.call_shapes.clear()
        self.call_inputs.clear()
        self.argmax_batch_count = 0

    def _argmax_batch_impl(self, x: mx.array) -> mx.array:
        self.argmax_batch_count += 1
        if self.force_argmax is not None:
            return mx.array(self.force_argmax, dtype=mx.int32)
        logits = x.astype(mx.float32) @ self._weight.T
        return mx.where(
            mx.any(mx.isnan(logits), axis=-1),
            -1,
            mx.argmax(logits, axis=-1).astype(mx.int32),
        )


def _attach_argmax_batch(head: _SpyHead, enabled: bool) -> None:
    if enabled:
        head.argmax_batch = head._argmax_batch_impl  # type: ignore[attr-defined]
    elif hasattr(head, "argmax_batch"):
        delattr(head, "argmax_batch")


class _ScriptedModel(fq4.Qwen4LanguageModel):
    """Zero-layer Qwen4 model returning scripted per-(doc, step) hidden vectors."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        head: nn.Module,
        step_logits_fn: Any,
        *,
        eos_id: int = 0,
        active_vocab_size: int | None = None,
        sample_indices: np.ndarray | None = None,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        cfg = fq4.Qwen4Config(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_hidden_layers=0,
            layer_types=[],
            hc_count=1,
            hc_lowrank=hidden_size,
            ple_layer_ids=[],
            eos_token_id=eos_id,
            bos_token_id=eos_id,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
        )
        super().__init__(cfg)
        self.active_vocab_size = vocab_size if active_vocab_size is None else int(active_vocab_size)
        self.sample_indices = sample_indices
        self.lm_head = head
        self.hyper_connection_mixer = lambda h: h
        self._step_logits_fn = step_logits_fn
        self._dtype = dtype
        self._hist: dict[int, list[int]] = {}

    def make_rolling_cache(
        self,
        capacity: int,
        b_slots: int,
        *,
        gdn_state_mode: str = "int8_ef4",
        kv_mode: str = "bf16",
    ):
        self._hist = {s: [] for s in range(b_slots)}
        cache = super().make_rolling_cache(
            capacity, b_slots, gdn_state_mode=gdn_state_mode, kv_mode=kv_mode
        )
        hist = self._hist

        class _Reset:
            def reset_slots(self, slot_ids: Any) -> None:
                for s in slot_ids:
                    hist[int(s)] = []

        cache.ple_states[-1] = _Reset()  # type: ignore[assignment]
        return cache

    def forward_streams(self, inputs: Any, cache: Any = None, **kw: Any) -> mx.array:
        del cache
        host_ids = kw.get("host_token_ids")
        arr = np.asarray(inputs if host_ids is None else host_ids)
        b, t = arr.shape
        slots = tuple(range(b)) if kw.get("slot_ids") is None else tuple(kw["slot_ids"])
        lens = [t] * b if kw.get("valid_lengths") is None else list(kw["valid_lengths"])
        h_dim = int(self.config.hidden_size)
        out = np.zeros((b, t, h_dim), dtype=np.float32)
        for r, (s, w) in enumerate(zip(slots, lens)):
            h = self._hist.setdefault(s, [])
            for k in range(w):
                h.append(int(arr[r, k]))
                out[r, k] = self._step_logits_fn(h[0], len(h) - 1, list(h))
        return mx.array(out, dtype=self._dtype)


class _StrictMaskMatcher:
    """Matcher enforcing per-step boolean mask and raising if poisoned with out-of-range IDs."""

    def __init__(self, masks_by_step: list[np.ndarray], vocab_size: int) -> None:
        self._masks = [np.asarray(m, dtype=np.bool_) for m in masks_by_step]
        self._vocab_size = int(vocab_size)
        self._step = 0
        self.validated_ids: list[int] = []
        self.poisoned = False

    def current_mask(self) -> np.ndarray:
        idx = min(self._step, len(self._masks) - 1)
        return self._masks[idx]

    def is_stopped(self) -> bool:
        return False

    def is_accepting(self) -> bool:
        return False

    def validate_tokens(self, toks: Any) -> int:
        for t in toks:
            ti = int(t)
            self.validated_ids.append(ti)
            if ti < 0 or ti >= self._vocab_size:
                self.poisoned = True
                raise AssertionError(f"Matcher poisoned with out-of-range token id {ti}")
            mask = self.current_mask()
            if ti >= mask.size or not bool(mask[ti]):
                return 0
        return len(toks)

    def consume_token(self, tok_id: int) -> bool:
        del tok_id
        self._step += 1
        return True

    def try_consume_tokens(self, toks: Any) -> int:
        self._step += len(toks)
        return len(toks)

    def compute_ff_tokens(self) -> list[int]:
        return []

    def rollback(self, n: int) -> None:
        self._step = max(0, self._step - int(n))


class _MaskGrammarHelper:
    """Minimal faithful mirror of `GrammarHelper.pick_valid_token` greedy/masked behavior."""

    def __init__(
        self,
        vocab_size: int,
        *,
        eos_id: int = 0,
        new_to_old: np.ndarray | None = None,
    ) -> None:
        self.eos_token_id = int(eos_id)
        self.ltok = SimpleNamespace(vocab_size=int(vocab_size))
        self.new_to_old = (
            np.arange(vocab_size, dtype=np.int32)
            if new_to_old is None
            else np.asarray(new_to_old, dtype=np.int32)
        )

    def active_valid_mask(self, matcher: _StrictMaskMatcher) -> np.ndarray:
        m = matcher.current_mask()
        return np.array(
            [bool(0 <= int(oid) < m.size and m[int(oid)]) for oid in self.new_to_old],
            dtype=np.bool_,
        )

    def pick_valid_token(
        self,
        matcher: _StrictMaskMatcher,
        logits_1d: Any,
        argmax_idx: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: Any = None,
        fallback_to_full_vocab: bool = False,
        full_logits_1d: Any = None,
        full_candidate_logits_fn: Any = None,
        **kw: Any,
    ) -> tuple[int, bool]:
        del top_p, rng, fallback_to_full_vocab, full_logits_1d, full_candidate_logits_fn, kw
        if temperature <= 0.0 and 0 <= argmax_idx < len(self.new_to_old):
            oid = int(self.new_to_old[argmax_idx])
            if 0 <= oid < int(self.ltok.vocab_size) and matcher.validate_tokens([oid]):
                return oid, False
        allowed = self.active_valid_mask(matcher)
        if not bool(np.any(allowed)):
            return self.eos_token_id, True
        arr = np.asarray(logits_1d() if callable(logits_1d) else logits_1d, dtype=np.float32)
        if arr.size > len(self.new_to_old):
            arr = arr[self.new_to_old]
        masked = np.where(allowed, arr, -1e9)
        if temperature <= 0.0:
            best = safe_argmax_1d(masked)
            if best < 0:
                valid_pos = np.flatnonzero(allowed)
                eos_matches = np.flatnonzero(self.new_to_old == self.eos_token_id)
                if eos_matches.size > 0 and bool(allowed[int(eos_matches[0])]):
                    return self.eos_token_id, True
                return int(self.new_to_old[int(valid_pos[0])]), True
            return int(self.new_to_old[best]), True
        valid_pos = np.flatnonzero(allowed)
        return int(self.new_to_old[int(valid_pos[0])]), True


class _PerDoc:
    def __init__(self, helpers: list[Any], matchers_factory: Any) -> None:
        self._helpers = helpers
        self._factory = matchers_factory
        self.created: dict[int, Any] = {}

    def helper_for_doc(self, i: int) -> Any:
        return self._helpers[i]

    def new_matcher_for_doc(self, i: int, consume_upfront: bool = False) -> Any:
        del consume_upfront
        if self._helpers[i] is None:
            return None
        m = self._factory(i)
        self.created[i] = m
        return m

    def upfront_ff_for_doc(self, i: int) -> list[int]:
        del i
        return []

    def schema_group_for_doc(self, i: int) -> int | None:
        return 0 if self._helpers[i] is not None else None


def _run_pair(
    *,
    vocab: int,
    hidden: int,
    prompts: list[list[int]],
    max_tokens: int,
    step_fn: Any,
    helpers: list[Any],
    matchers_factory: Any,
    temperature: float = 0.0,
    collect_telemetry: bool = False,
    loop_abort: bool = False,
    weight: mx.array | None = None,
    head_vocab: int | None = None,
    active_vocab_size: int | None = None,
    sample_indices: np.ndarray | None = None,
    tok_vocab: int | None = None,
) -> tuple[list[list[int]], list[list[int]], _SpyHead, _PerDoc]:
    h_vocab = vocab if head_vocab is None else head_vocab
    t_vocab = vocab if tok_vocab is None else tok_vocab
    results: list[list[list[int]]] = []
    fast_head: _SpyHead | None = None
    fast_pd: _PerDoc | None = None
    for enabled in (False, True):
        head = _SpyHead(h_vocab, weight=weight)
        _attach_argmax_batch(head, enabled)
        model = _ScriptedModel(
            hidden,
            vocab,
            head,
            step_fn,
            active_vocab_size=active_vocab_size,
            sample_indices=sample_indices,
        )
        pd = _PerDoc(helpers, matchers_factory)
        with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(t_vocab), prefill_chunk_size=16) as eng:
            roll = fq4.FastQwen4RollingEngine(eng, b_slots=max(4, len(prompts)), capacity=64, refill_min=1)
            st = roll.generate_batch([], max_tokens=1).stats
            st["admission_order"] = []
            items = roll._run_pass(
                prompts,
                [max_tokens] * len(prompts),
                phase="answer",
                per_doc_grammar=pd,  # type: ignore[arg-type]
                stop_ids_per_doc=[frozenset((0,))] * len(prompts),
                think_close_id=None,
                temperature=temperature,
                top_p=1.0,
                seed=7,
                collect_telemetry=collect_telemetry,
                loop_abort=loop_abort,
                pass_capacity=64,
                stats=st,
            )
            results.append([list(it.token_ids) for it in items])
        if enabled:
            fast_head = head
            fast_pd = pd
    assert fast_head is not None and fast_pd is not None
    return results[0], results[1], fast_head, fast_pd


def test_rolling_grammar_fastpath_all_accepted_zero_full_calls() -> None:
    vocab = 16
    prompts = [[1], [2], [3], [4]]
    masks = np.ones(vocab, dtype=np.bool_)
    masks[15] = False  # non-winning token masked out

    def _step(doc_tag: int, step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(vocab, -5.0, dtype=np.float32)
        v[1 + ((doc_tag + step) % 12)] = 10.0
        return v

    helper = _MaskGrammarHelper(vocab)
    base, fast, head, pd = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=prompts,
        max_tokens=3,
        step_fn=_step,
        helpers=[helper] * 4,
        matchers_factory=lambda _i: _StrictMaskMatcher([masks], vocab),
    )
    assert fast == base
    assert head.argmax_batch_count == 3
    assert head.call_shapes == []
    assert all(not m.poisoned for m in pd.created.values())


def test_rolling_grammar_fastpath_mixed_accepted_rejected_scores_only_rejected() -> None:
    vocab = 16
    # Single-token prompts with distinct doc tags 1..4 so all 4 enter the same decode batch.
    prompts = [[1], [2], [3], [4]]
    # Doc 0 (tag 1): winner 5 allowed -> ACCEPT
    # Doc 1 (tag 2): winner 6 DISALLOWED, runner-up 10 allowed -> REJECT
    # Doc 2 (tag 3): helper=None (unconstrained), winner 7 -> ACCEPT (never re-scored)
    # Doc 3 (tag 4): winner 8 DISALLOWED, runner-up 11 allowed -> REJECT
    m0 = np.ones(vocab, dtype=np.bool_)
    m1 = np.ones(vocab, dtype=np.bool_)
    m1[6] = False
    m3 = np.ones(vocab, dtype=np.bool_)
    m3[8] = False
    masks_by_doc = {0: m0, 1: m1, 3: m3}

    def _step(doc_tag: int, step: int, _hist: list[int]) -> np.ndarray:
        del step
        v = np.full(vocab, -5.0, dtype=np.float32)
        v[0] = -100.0 + doc_tag  # unique tag to verify exact rows sent to lm_head
        if doc_tag == 1:
            v[5] = 20.0
        elif doc_tag == 2:
            v[6] = 20.0
            v[10] = 15.0
        elif doc_tag == 3:
            v[7] = 20.0
        elif doc_tag == 4:
            v[8] = 20.0
            v[11] = 12.0
        return v

    helper = _MaskGrammarHelper(vocab)
    base, fast, head, pd = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=prompts,
        max_tokens=2,
        step_fn=_step,
        helpers=[helper, helper, None, helper],
        matchers_factory=lambda i: _StrictMaskMatcher([masks_by_doc[i]], vocab),
    )
    assert fast == base
    assert fast == [[5, 5], [10, 10], [7, 7], [11, 11]]
    assert head.argmax_batch_count == 2
    # Rejected winner vi == orig_t_star is cleared to -1, so validate_tokens is called once/step
    # (not redundantly re-validated inside pick_valid_token).
    assert pd.created[1].validated_ids.count(6) == 2
    assert pd.created[3].validated_ids.count(8) == 2
    # Exactly 1 batched full-vocab call per step containing ONLY the 2 rejected rows (tags 2 & 4).
    assert head.call_shapes == [(2, vocab), (2, vocab)]
    for inp in head.call_inputs:
        tags = sorted(int(round(x + 100.0)) for x in inp[:, 0])
        assert tags == [2, 4]


def test_rolling_grammar_fastpath_all_rejected_single_full_batch() -> None:
    vocab = 16
    prompts = [[1], [2], [3]]
    m = np.ones(vocab, dtype=np.bool_)
    m[5] = False

    def _step(doc_tag: int, _step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(vocab, -5.0, dtype=np.float32)
        v[5] = 20.0
        v[6 + doc_tag] = 10.0
        return v

    helper = _MaskGrammarHelper(vocab)
    base, fast, head, _ = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=prompts,
        max_tokens=1,
        step_fn=_step,
        helpers=[helper] * 3,
        matchers_factory=lambda _i: _StrictMaskMatcher([m], vocab),
    )
    assert fast == base
    assert head.argmax_batch_count == 1
    assert head.call_shapes == [(3, vocab)]


def test_rolling_grammar_fastpath_bypasses_temp_telemetry_and_active_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab = 16
    prompts = [[1], [2]]
    m = np.ones(vocab, dtype=np.bool_)

    def _step(_doc_tag: int, _step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(vocab, -5.0, dtype=np.float32)
        v[5] = 20.0
        v[6] = 19.0
        return v

    helper = _MaskGrammarHelper(vocab)

    # 1) temperature > 0 bypasses argmax_batch
    _, _, head_t, _ = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=prompts,
        max_tokens=1,
        step_fn=_step,
        helpers=[helper, helper],
        matchers_factory=lambda _i: _StrictMaskMatcher([m], vocab),
        temperature=0.5,
    )
    assert head_t.argmax_batch_count == 0
    assert head_t.call_shapes == [(2, vocab)]

    # 2) collect_telemetry=True bypasses argmax_batch
    base_tel, fast_tel, head_tel, _ = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=prompts,
        max_tokens=1,
        step_fn=_step,
        helpers=[helper, helper],
        matchers_factory=lambda _i: _StrictMaskMatcher([m], vocab),
        collect_telemetry=True,
    )
    assert fast_tel == base_tel
    assert head_tel.argmax_batch_count == 0
    assert head_tel.call_shapes == [(2, vocab)]

    # 3) loop_abort=True with real 6-token repeat cycle triggers penalty -> bypasses fast path
    base_pen, fast_pen, head_pen, _ = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=prompts,
        max_tokens=7,
        step_fn=_step,
        helpers=[helper, helper],
        matchers_factory=lambda _i: _StrictMaskMatcher([m], vocab),
        loop_abort=True,
    )
    assert fast_pen == base_pen
    assert head_pen.argmax_batch_count == 6
    assert head_pen.call_shapes == [(2, vocab)]
    assert all(seq[-1] == 6 for seq in fast_pen)

    # 4) Monkeypatched non-empty penalty immediately bypasses argmax_batch (0 argmax_batch calls)
    monkeypatch.setattr(
        fq4_engine_mod, "compute_loop_breaker_penalties", lambda *a, **kw: {5: 16.0}
    )
    base_mp, fast_mp, head_mp, _ = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=prompts,
        max_tokens=1,
        step_fn=_step,
        helpers=[helper, helper],
        matchers_factory=lambda _i: _StrictMaskMatcher([m], vocab),
        loop_abort=True,
    )
    assert fast_mp == base_mp == [[6], [6]]
    assert head_mp.argmax_batch_count == 0
    assert head_mp.call_shapes == [(2, vocab)]


def test_rolling_grammar_fastpath_oob_padding_nan_and_helper_n2o_safe() -> None:
    # Active/tokenizer vocab = 12 (like V_act=248,077), padded head = 16 (like 248,320).
    v_act, v_pad = 12, 16
    prompts = [[1], [2], [3]]
    m = np.ones(v_act, dtype=np.bool_)
    m[0] = False

    def _step(doc_tag: int, _step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(v_pad, -5.0, dtype=np.float32)
        if doc_tag == 1:
            v[14] = 50.0  # padding row (>= v_act)!
            v[7] = 10.0
        elif doc_tag == 2:
            v[3] = 20.0  # valid active winner -> accepted!
        elif doc_tag == 3:
            v[:] = np.nan  # NaN -> argmax_batch returns -1 -> rejected safely!
        return v

    # Case A: engine active_vocab_size == v_act, head outputs v_pad logits.
    helper_a = _MaskGrammarHelper(v_act, eos_id=0)
    base_a, fast_a, head_a, pd_a = _run_pair(
        vocab=v_act,
        hidden=v_pad,
        prompts=prompts,
        max_tokens=1,
        step_fn=_step,
        helpers=[helper_a] * 3,
        matchers_factory=lambda _i: _StrictMaskMatcher([m], v_act),
        weight=mx.eye(v_pad, dtype=mx.float32),
        head_vocab=v_pad,
        active_vocab_size=v_act,
        tok_vocab=v_act,
    )
    assert fast_a == base_a
    # Doc 0 picks 7 (not 14!), doc 1 picks 3, doc 2 picks lowest valid token 1 (eos=0 disallowed).
    assert fast_a == [[7], [3], [1]]
    # Only rejected rows (docs 0 and 2) were sent to lm_head fallback!
    assert head_a.call_shapes == [(2, v_pad)]
    assert all(not mt.poisoned for mt in pd_a.created.values())
    assert 14 not in pd_a.created[0].validated_ids

    # Case B: engine has v_pad identity vocab while helper.new_to_old / ltok has v_act.
    base_b, fast_b, head_b, pd_b = _run_pair(
        vocab=v_pad,
        hidden=v_pad,
        prompts=prompts,
        max_tokens=1,
        step_fn=_step,
        helpers=[helper_a] * 3,
        matchers_factory=lambda _i: _StrictMaskMatcher([m], v_act),
        head_vocab=v_pad,
        active_vocab_size=v_pad,
        tok_vocab=v_pad,
    )
    assert fast_b == base_b == [[7], [3], [1]]
    assert head_b.call_shapes == [(2, v_pad)]
    assert all(not mt.poisoned for mt in pd_b.created.values())
    assert 14 not in pd_b.created[0].validated_ids


def test_rolling_grammar_fastpath_ties_and_randomized_zero_flips() -> None:
    vocab = 32
    rng = np.random.default_rng(202612)
    helper = _MaskGrammarHelper(vocab, eos_id=0)

    # 1) Explicit exact tie cases: lowest-id allowed vs lowest-id disallowed.
    m_allow_low = np.zeros(vocab, dtype=np.bool_)
    m_allow_low[[4, 9]] = True
    m_deny_low = np.zeros(vocab, dtype=np.bool_)
    m_deny_low[[9, 15]] = True

    def _tie_step(doc_tag: int, _step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(vocab, -2.0, dtype=np.float32)
        v[[4, 9, 15]] = 7.0
        v[0] = -100.0 + doc_tag
        return v

    base_t, fast_t, head_t, _ = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=[[1], [2]],
        max_tokens=1,
        step_fn=_tie_step,
        helpers=[helper, helper],
        matchers_factory=lambda i: _StrictMaskMatcher(
            [m_allow_low if i == 0 else m_deny_low], vocab
        ),
    )
    assert fast_t == base_t == [[4], [9]]
    # Doc 0 accepted lowest-id tie 4; only doc 1 hit fallback!
    assert head_t.call_shapes == [(1, vocab)]

    # 2) 64 randomized B=4 batches (256 constrained decisions) -> 0 flips!
    flips = 0
    for trial in range(64):
        logits_b = rng.standard_normal((4, vocab)).astype(np.float32)
        # Inject ties on half the trials
        if trial % 2 == 0:
            logits_b = np.round(logits_b * 2.0) / 2.0
        masks_b = rng.random((4, vocab)) < rng.uniform(0.05, 0.95, size=(4, 1))
        for r in range(4):
            if not masks_b[r].any():
                masks_b[r, int(rng.integers(1, vocab))] = True

        def _rand_step(
            doc_tag: int, _step: int, _hist: list[int], _lb: np.ndarray = logits_b
        ) -> np.ndarray:
            return _lb[doc_tag - 1].copy()

        base_r, fast_r, _, _ = _run_pair(
            vocab=vocab,
            hidden=vocab,
            prompts=[[1], [2], [3], [4]],
            max_tokens=1,
            step_fn=_rand_step,
            helpers=[helper] * 4,
            matchers_factory=lambda i, _mb=masks_b: _StrictMaskMatcher([_mb[i]], vocab),
        )
        for b_row, f_row in zip(base_r, fast_r):
            if b_row != f_row:
                flips += 1
    assert flips == 0


def test_rolling_grammar_fastpath_with_real_bitwoven_cold_wrapper(tmp_path: Path) -> None:
    vocab_full, vocab_act, dim = 256, 241, 64
    rng = np.random.default_rng(515)
    w_np = rng.standard_normal((vocab_full, dim)).astype(np.float32) * 0.08
    qw, qs, qb = mx.quantize(
        mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=8, mode="affine"
    )
    mx.eval(qw, qs, qb)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb)
    hi_p = tmp_path / "hi4_roll.safetensors"
    lo_p = tmp_path / "lo4_roll.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    h_vecs = rng.standard_normal((4, dim)).astype(np.float32)
    y_ref = np.asarray(
        mx.quantized_matmul(
            mx.array(h_vecs, dtype=mx.float32),
            qw[:vocab_act],
            qs[:vocab_act].astype(mx.float32),
            qb[:vocab_act].astype(mx.float32),
            transpose=True,
            group_size=64,
            bits=8,
            mode="affine",
        ),
        dtype=np.float32,
    )
    winners = [int(np.argmax(y_ref[i])) for i in range(4)]
    # Allow winners for docs 0 and 2, forbid winners for docs 1 and 3.
    masks = []
    for i in range(4):
        m = np.ones(vocab_act, dtype=np.bool_)
        if winners[i] != 0:
            m[0] = False
        if i in (1, 3):
            m[winners[i]] = False
        masks.append(m)
    expected = [
        [int(np.argmax(np.where(masks[i], y_ref[i], -1e9)))] for i in range(4)
    ]

    class _CountingWrapper(ColdLMHeadWrapper):
        def __init__(self, cold_head: Any) -> None:
            super().__init__(cold_head)
            self.call_shapes: list[tuple[int, ...]] = []
            self.argmax_calls = 0

        def __call__(self, x: mx.array) -> mx.array:
            self.call_shapes.append(tuple(int(d) for d in x.shape))
            return super().__call__(x)

        def argmax_batch(self, x: mx.array) -> mx.array:
            self.argmax_calls += 1
            return super().argmax_batch(x)

    helper = _MaskGrammarHelper(vocab_act, eos_id=0)
    with BitWovenQ8ColdLMHead(
        hi_p, lo_p, vocab_act, hi4_resident=True, lo4_resident=False, tile_rows=64
    ) as bw:
        wrap = _CountingWrapper(bw)
        model = _ScriptedModel(
            dim,
            vocab_act,
            wrap,
            lambda tag, _s, _h: h_vecs[tag - 1].copy(),
            active_vocab_size=vocab_act,
        )
        pd = _PerDoc(
            [helper] * 4,
            lambda i: _StrictMaskMatcher([masks[i]], vocab_act),
        )
        with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(vocab_act), prefill_chunk_size=16) as eng:
            roll = fq4.FastQwen4RollingEngine(eng, b_slots=4, capacity=64, refill_min=1)
            st = roll.generate_batch([], max_tokens=1).stats
            st["admission_order"] = []
            items = roll._run_pass(
                [[1], [2], [3], [4]],
                [1, 1, 1, 1],
                phase="answer",
                per_doc_grammar=pd,  # type: ignore[arg-type]
                stop_ids_per_doc=[frozenset((0,))] * 4,
                think_close_id=None,
                temperature=0.0,
                top_p=1.0,
                seed=None,
                collect_telemetry=False,
                loop_abort=False,
                pass_capacity=64,
                stats=st,
            )
            assert [list(it.token_ids) for it in items] == expected
            assert wrap.argmax_calls == 1
            assert wrap.call_shapes == [(2, dim)]


def test_rolling_grammar_fastpath_non_identity_sample_indices() -> None:
    vocab_full = 16
    sample_idx = np.array([7, 2, 11, 5, 14, 9, 1, 13], dtype=np.int32)
    n_act = int(sample_idx.size)
    # Doc 0: active index t*=2 -> orig_id=11 (allowed) -> ACCEPT
    # Doc 1: active index t*=4 -> orig_id=14 (disallowed, even though raw index 4 IS allowed!) -> REJECT
    #        runner-up active index 5 -> orig_id=9 (allowed)
    m0 = np.zeros(vocab_full, dtype=np.bool_)
    m0[[11, 9]] = True
    m1 = np.zeros(vocab_full, dtype=np.bool_)
    m1[[4, 9]] = True

    def _step(doc_tag: int, _step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(n_act, -5.0, dtype=np.float32)
        if doc_tag == 1:
            v[2] = 20.0
            v[5] = 10.0
        else:
            v[4] = 20.0
            v[5] = 12.0
        return v

    helper = _MaskGrammarHelper(vocab_full, eos_id=0, new_to_old=sample_idx)
    base, fast, head, pd = _run_pair(
        vocab=vocab_full,
        hidden=n_act,
        prompts=[[1], [2]],
        max_tokens=1,
        step_fn=_step,
        helpers=[helper, helper],
        matchers_factory=lambda i: _StrictMaskMatcher([m0 if i == 0 else m1], vocab_full),
        weight=mx.eye(n_act, dtype=mx.float32),
        head_vocab=n_act,
        active_vocab_size=vocab_full,
        sample_indices=sample_idx,
        tok_vocab=vocab_full,
    )
    assert fast == base == [[11], [9]]
    assert head.argmax_batch_count == 1
    assert head.call_shapes == [(1, n_act)]
    # Doc 1 validated mapped orig_id=14 (once, cleared after rejection), never raw active index 4.
    assert pd.created[1].validated_ids.count(14) == 1
    assert 4 not in pd.created[1].validated_ids


def test_rolling_grammar_fastpath_helper_n2o_mismatch_and_none_matcher() -> None:
    vocab = 12
    # Same-length reversed helper_n2o so helper_n2o[t_star] != eng_n2o[t_star].
    # Note: keep token 5 at index 5 in engine (orig_id=5), while helper_n2o[5] = 9 != 5.
    rev_n2o = np.arange(vocab, dtype=np.int32)
    rev_n2o[5], rev_n2o[9] = 9, 5

    m_all = np.ones(vocab, dtype=np.bool_)
    m_all[0] = False
    m_doc0 = np.ones(vocab, dtype=np.bool_)
    m_doc0[[0, 9]] = False  # disallow helper-mapped id 9 so fallback picks runner-up 4 (mapped to 4)

    class _NoneSafeHelper(_MaskGrammarHelper):
        def pick_valid_token(self, matcher: Any, logits_1d: Any, argmax_idx: int, **kw: Any) -> tuple[int, bool]:
            if matcher is None:
                assert argmax_idx == -1 or 0 <= argmax_idx < vocab
                arr = np.asarray(logits_1d() if callable(logits_1d) else logits_1d, dtype=np.float32)
                return int(safe_argmax_1d(arr)), False
            return super().pick_valid_token(matcher, logits_1d, argmax_idx, **kw)

    def _step(doc_tag: int, _step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(vocab, -5.0, dtype=np.float32)
        if doc_tag == 1:
            # helper_n2o[5]=9 != eng_n2o[5]=5 -> rejected without validating orig_id=5
            v[5] = 20.0
            v[4] = 15.0
        elif doc_tag == 2:
            # matching helper + valid matcher -> accepted
            v[3] = 20.0
        else:
            # helper present, matcher is None -> rejected to fallback
            v[7] = 20.0
        return v

    h_mismatch = _MaskGrammarHelper(vocab, eos_id=0, new_to_old=rev_n2o)
    h_ok = _MaskGrammarHelper(vocab, eos_id=0)
    h_none = _NoneSafeHelper(vocab, eos_id=0)

    def _factory(i: int) -> Any:
        if i == 0:
            return _StrictMaskMatcher([m_doc0], vocab)
        if i == 1:
            return _StrictMaskMatcher([m_all], vocab)
        return None

    base, fast, head, pd = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=[[1], [2], [3]],
        max_tokens=1,
        step_fn=_step,
        helpers=[h_mismatch, h_ok, h_none],
        matchers_factory=_factory,
    )
    assert fast == base == [[4], [3], [7]]
    assert head.argmax_batch_count == 1
    # Only docs 0 (helper_n2o mismatch) and 2 (matcher is None) hit fallback; doc 1 accepted!
    assert head.call_shapes == [(2, vocab)]
    assert 5 not in pd.created[0].validated_ids
    assert pd.created[2] is None


def test_rolling_grammar_fastpath_penalty_on_unconstrained_mixed_slot() -> None:
    vocab = 16
    m = np.ones(vocab, dtype=np.bool_)
    m[0] = False

    def _step(doc_tag: int, step: int, _hist: list[int]) -> np.ndarray:
        v = np.full(vocab, -5.0, dtype=np.float32)
        if doc_tag == 1:
            # Grammar slot: non-repeating sequence across steps 0..6 (never penalized).
            v[1 + (step % 7)] = 20.0
        else:
            # Unconstrained slot: repeats token 9 six times -> penalized on step 6 (7th token).
            v[9] = 20.0
            v[10] = 18.0
        return v

    helper = _MaskGrammarHelper(vocab, eos_id=0)
    base, fast, head, _ = _run_pair(
        vocab=vocab,
        hidden=vocab,
        prompts=[[1], [2]],
        max_tokens=7,
        step_fn=_step,
        helpers=[helper, None],
        matchers_factory=lambda _i: _StrictMaskMatcher([m], vocab),
        loop_abort=True,
    )
    assert fast == base
    assert fast[1] == [9, 9, 9, 9, 9, 9, 10]
    assert head.argmax_batch_count == 6
    assert head.call_shapes == [(2, vocab)]
