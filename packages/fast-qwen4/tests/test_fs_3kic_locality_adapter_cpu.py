"""Pure-CPU tests for `fs-3kic` Part A opt-in MoE batcher locality adapters.

Covers all three MoE batching engines:
- `fast_qwen4.rolling.FastQwen4RollingEngine` (`generate_batch`, `_run_pass`)
- `fast_gemma4.engine.FastGemma4Engine` (`generate_batch`, `run_rolling`)
- `fast_gpt_oss.engine.FastGptOssEngine` (`generate_batch` wave & b1 paths)
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import threading
from types import SimpleNamespace
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.batch_locality import (
    apply_batch_order,
    schedule_token_batch_locality,
)
from fast_shared.grammar import compute_rolling_doc_order

import fast_gemma4.engine as gemma4_eng_mod
from fast_gemma4.engine import FastGemma4Engine
from fast_gpt_oss.engine import FastGptOssEngine
from fast_qwen4 import (
    FastQwen4Engine,
    FastQwen4RollingEngine,
    Qwen4Config,
    Qwen4LanguageModel,
)
from fast_qwen4._head import HeadRows


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Shared Multi-Domain Token Prompt Fixtures (with >64-token Shared Prefix)
# ---------------------------------------------------------------------------


def _make_domain_prompts(
    *,
    shared_prefix_len: int = 72,
    vocab_offset: int = 10,
) -> tuple[list[list[int]], list[int]]:
    """Build 12 interleaved 3-domain prompts with varying lengths and a long shared prefix.

    Each prompt ends with a unique sentinel token ID (`tag`) so scripted models/stubs can
    emit a unique deterministic output per input document and catch any order-restoration bug.
    """
    prefix = [vocab_offset + (i % 7) for i in range(shared_prefix_len)]
    dom_vocabs = [
        [vocab_offset + 20 + k for k in range(12)],
        [vocab_offset + 50 + k for k in range(12)],
        [vocab_offset + 80 + k for k in range(12)],
    ]
    # Deliberately vary lengths across domains and place a long doc late in input order.
    spec = [
        (0, 20),
        (1, 56),
        (2, 24),
        (0, 64),
        (1, 28),
        (2, 48),
        (0, 32),
        (1, 22),
        (2, 72),
        (0, 44),
        (1, 80),
        (2, 36),
    ]
    prompts: list[list[int]] = []
    tags: list[int] = []
    for doc_idx, (dom, body_len) in enumerate(spec):
        base = dom_vocabs[dom]
        body = [base[(j + doc_idx) % len(base)] for j in range(body_len)]
        tag = vocab_offset + 120 + doc_idx
        prompts.append(prefix + body + [tag])
        tags.append(tag)
    return prompts, tags


# ---------------------------------------------------------------------------
# 1. `fast-qwen4` (`FastQwen4RollingEngine`) Adapter Tests
# ---------------------------------------------------------------------------


class _ToyQwen4Tokenizer:
    def __init__(self, vocab_size: int = 256, eos_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.mapped_vocab_size = vocab_size
        self.eos_token_id = eos_id
        self.endoftext_id = eos_id
        self.bos_token_id = eos_id

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        _ = allow_special
        return [int(tok) for tok in text.split()] if text.strip() else [1]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return ",".join(str(int(t)) for t in ids)


class _ScriptedQwen4Model(Qwen4LanguageModel):
    """Minimal zero-layer scripted Qwen4 model returning deterministic per-prompt outputs."""

    def __init__(self, vocab: int, eos_id: int = 0) -> None:
        cfg = Qwen4Config(
            hidden_size=vocab,
            vocab_size=vocab,
            num_hidden_layers=0,
            layer_types=[],
            hc_count=1,
            hc_lowrank=min(32, vocab),
            ple_layer_ids=[],
            eos_token_id=eos_id,
            bos_token_id=eos_id,
            max_position_embeddings=2048,
        )
        super().__init__(cfg)
        self.active_vocab_size = vocab
        self.lm_head = HeadRows(mx.eye(vocab, dtype=mx.bfloat16))
        self._slot_history: dict[int, list[int]] = {}
        self.hyper_connection_mixer = lambda h: h
        self._eos_id = eos_id

    def make_rolling_cache(
        self,
        capacity: int,
        b_slots: int,
        *,
        gdn_state_mode: str = "int8_ef4",
        kv_mode: str = "bf16",
    ):
        self._slot_history = {s: [] for s in range(b_slots)}
        cache = super().make_rolling_cache(
            capacity, b_slots, gdn_state_mode=gdn_state_mode, kv_mode=kv_mode
        )
        slot_history = self._slot_history

        class _ResetHook:
            def reset_slots(self, slot_ids):
                for s in slot_ids:
                    slot_history[int(s)] = []

        cache.ple_states[-1] = _ResetHook()  # type: ignore[assignment]
        return cache

    def _next_tok(self, hist: list[int]) -> int:
        # Prompt ends with tag in [130..141]; emit (tag + 40 in 170..181),
        # then (tag + 60 in 190..201), then EOS.
        last = hist[-1]
        if 130 <= last < 170:
            return last + 40
        if 170 <= last < 190:
            return last + 20
        return self._eos_id

    def forward_streams(
        self,
        inputs,
        cache=None,
        *,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        position_ids=None,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        exact=None,
    ):
        _ = (
            cache,
            ple_embeds_override,
            ple_packed_caches,
            position_ids,
            exact,
        )
        arr = np.asarray(inputs if host_token_ids is None else host_token_ids)
        b, t = arr.shape
        slots = tuple(range(b)) if slot_ids is None else tuple(slot_ids)
        lens = [t] * b if valid_lengths is None else list(valid_lengths)
        if active_mask is not None:
            lens = [val if flag else 0 for val, flag in zip(lens, active_mask)]
        out = np.full((b, t, self.active_vocab_size), -30.0, dtype=np.float32)
        for r, (s, width) in enumerate(zip(slots, lens)):
            if width <= 0:
                continue
            hist = self._slot_history.setdefault(s, [])
            for k in range(width):
                hist.append(int(arr[r, k]))
                nxt = self._next_tok(hist)
                out[r, k, nxt] = 30.0
        return mx.array(out, dtype=mx.bfloat16)

    def forward_hidden(self, inputs, cache=None, **kwargs):
        return self.forward_streams(inputs, cache, **kwargs)


def _make_qwen4_rolling_engine(b_slots: int = 3) -> tuple[FastQwen4Engine, FastQwen4RollingEngine]:
    tok = _ToyQwen4Tokenizer(vocab_size=256, eos_id=0)
    model = _ScriptedQwen4Model(vocab=256, eos_id=0)
    eng = FastQwen4Engine(model=model, tokenizer=tok)
    # Disable ambient host-UMA governor adaptation so pure-CPU unit tests stay deterministic.
    eng._memory_governor = None
    rolling = FastQwen4RollingEngine(
        eng,
        b_slots=b_slots,
        refill_min=1,
        speculative=False,
        capacity=512,
        prefix_budget_bytes=0,
        ple_cache_bytes=0,
    )
    return eng, rolling


def test_qwen4_rolling_locality_order_opt_in_default_and_fail_closed() -> None:
    eng, rolling = _make_qwen4_rolling_engine(b_slots=3)
    try:
        prompts, tags = _make_domain_prompts(shared_prefix_len=72, vocab_offset=10)
        n_docs = len(prompts)

        # 1. Default (`locality_order="off"`, `sort_by_length=True`): exact 0-diff LPT order.
        res_def = rolling.generate_batch(prompts, max_tokens=4, seed=7)
        expected_lpt = compute_rolling_doc_order(prompts, b_slots=3, sort_by_length=True)
        assert res_def.stats["admission_order"] == expected_lpt
        assert "locality_order" not in res_def.stats
        assert res_def.stats["homogeneous_domain_batching"] is False
        assert res_def.stats["slc_b_star"] is None
        assert len(res_def.items) == n_docs
        for i, (item, tag) in enumerate(zip(res_def.items, tags)):
            assert item.token_ids == [tag + 40, tag + 60], f"Doc {i} mismatch: {item.token_ids}"

        # 2. `sort_by_length=False, locality_order="off"`: preserves exact caller input order 0..N-1.
        res_nosort = rolling.generate_batch(prompts, max_tokens=4, seed=7, sort_by_length=False)
        assert res_nosort.stats["admission_order"] == list(range(n_docs))
        assert "locality_order" not in res_nosort.stats
        assert [it.token_ids for it in res_nosort.items] == [it.token_ids for it in res_def.items]

        # 3. Opt-in `locality_order="token_svd"` & `"auto"` (without `domains`):
        #    - computes schedule via tok64_svd32 + rolling_envelope_tsp (with shared LCP stripped),
        #    - skips sort_by_length re-sort,
        #    - NEVER triggers slc_b_star clamping,
        #    - restores exact original input order in returned items.
        stripped = FastQwen4RollingEngine._strip_shared_token_prefix(prompts)
        expected_loc = list(
            schedule_token_batch_locality(
                stripped,
                lengths=[len(p) for p in prompts],
                mode="rolling_envelope_tsp",
                batch_size=3,
                seed=7,
            ).order
        )
        assert expected_loc != expected_lpt
        assert expected_loc != list(range(n_docs))

        for loc_mode in ("token_svd", "auto"):
            res_loc = rolling.generate_batch(
                prompts,
                max_tokens=4,
                seed=7,
                locality_order=loc_mode,  # type: ignore[arg-type]
            )
            assert res_loc.stats["admission_order"] == expected_loc
            assert res_loc.stats["locality_order"] == loc_mode
            assert res_loc.stats["homogeneous_domain_batching"] is False
            assert res_loc.stats["slc_b_star"] is None
            assert res_loc.stats["slc_micro_batch_cap"] is None
            assert res_loc.stats["slc_clamp_reason"] is None
            assert [it.token_ids for it in res_loc.items] == [it.token_ids for it in res_def.items]
            assert [it.text for it in res_loc.items] == [it.text for it in res_def.items]
            assert [it.prompt_tokens for it in res_loc.items] == [len(p) for p in prompts]

        # 4. Fail-closed validation (including on empty batch `[]`).
        for bad_loc in ("bogus", "", True, 123, None):
            with pytest.raises(ValueError, match="locality_order"):
                rolling.generate_batch([], max_tokens=4, locality_order=bad_loc)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="locality_order"):
                rolling.generate_batch(prompts[:2], max_tokens=4, locality_order=bad_loc)  # type: ignore[arg-type]
        for bad_sbl in (1, 0, "true", None):
            with pytest.raises(ValueError, match="sort_by_length"):
                rolling.generate_batch(prompts[:2], max_tokens=4, sort_by_length=bad_sbl)  # type: ignore[arg-type]
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 2. `fast-gemma4` (`FastGemma4Engine`) Adapter Tests
# ---------------------------------------------------------------------------


def _make_stub_gemma4_engine(prompts_ids: list[list[int]], max_b_slots: int = 3) -> FastGemma4Engine:
    eng = object.__new__(FastGemma4Engine)
    eng._gpu_lock = threading.RLock()
    eng.default_mode = "gpu"
    eng.ane_available = False
    eng.default_max_b_slots = max_b_slots
    eng.profile = "auto"
    eng.speculative_mode = "auto"
    eng.cascade_hysteresis_k0 = 1
    eng.kv_sketch_k = None
    eng.kv_sketch_min_seq_len = None
    eng.mtp_drafter = None
    eng.prefix_tree = None
    eng.prefix_disk_store = None
    eng.playbook_gate = None
    eng.proud_runtime = None
    eng._memory_governor = None
    eng._b1_slot_cache_buf = None
    eng._last_prefix_stats = {"hit": False, "reused_tokens": 0}
    eng.model = SimpleNamespace(window_size=512, enable_moe=True)
    eng.tokenizer = SimpleNamespace(
        bos_token_id=1,
        stop_token_ids=frozenset({2}),
        decode=lambda ids, skip_special_tokens=True: ",".join(str(int(t)) for t in ids),
    )

    eng._clear_b1_slot_cache_buf = lambda: None  # type: ignore[method-assign]
    eng._resolve_prefix_kv = lambda sys_ids, **kw: {"l_sys": len(sys_ids)}  # type: ignore[method-assign]
    eng._maybe_get_ane_ring = lambda *a, **kw: None  # type: ignore[method-assign]
    eng.resolve_call_kv_i8 = lambda **kw: False  # type: ignore[method-assign]
    eng._engine_apple10_nax = lambda: False  # type: ignore[method-assign]
    eng._has_mtp_drafter_candidate = lambda: False  # type: ignore[method-assign]
    eng._effective_ane_ring_variant = lambda: "auto"  # type: ignore[method-assign]
    eng._loop_decode_fn = lambda: None  # type: ignore[method-assign]
    eng._maybe_reclaim_wave_memory = lambda **kw: None  # type: ignore[method-assign]
    eng.encode_prompts = lambda prompts, **kw: [list(prompts_ids[int(p)]) for p in prompts]  # type: ignore[method-assign]
    return eng


def test_gemma4_generate_batch_and_run_rolling_locality_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_ids, tags = _make_domain_prompts(shared_prefix_len=72, vocab_offset=10)
    n_docs = len(prompts_ids)
    prompt_keys = [str(i) for i in range(n_docs)]
    eng = _make_stub_gemma4_engine(prompts_ids, max_b_slots=3)

    calls: list[dict[str, Any]] = []

    def _fake_run_decode_rolling(
        model,
        stop_ids,
        gh,
        pkv,
        suf_list,
        *,
        sort_by_length: bool = True,
        per_doc_grammars=None,
        b_slots: int = 3,
        **kwargs,
    ) -> dict[str, Any]:
        _ = model, stop_ids, gh, pkv, kwargs
        calls.append(
            {
                "suf_tags": [int(s[-1]) for s in suf_list],
                "sort_by_length": sort_by_length,
                "grammars": None if per_doc_grammars is None else list(per_doc_grammars),
                "b_slots": b_slots,
            }
        )
        gen_toks = [[int(s[-1]) + 1000] for s in suf_list]
        return {
            "gen_toks": gen_toks,
            "telemetry": [[{"tag": float(s[-1])}] for s in suf_list],
            "valid_schemas": [int(s[-1]) % 2 == 0 for s in suf_list],
            "per_item_json_layout": [f"layout_{int(s[-1])}" for s in suf_list],
            "prefill_sec": 0.001,
            "decode_sec": 0.002,
            "tot_out_tok": len(suf_list),
            "ff_tokens": 0,
            "used_ane_ring": False,
            "mask_fallbacks": 0,
            "slot_kv_i8": False,
            "b_slots": b_slots,
            "peak_active_slots": min(b_slots, len(suf_list)),
            "llm_steps": 1,
            "ff_early14_steps": 0,
        }

    monkeypatch.setattr(gemma4_eng_mod, "run_decode_rolling", _fake_run_decode_rolling)

    # 1. Default (`locality_order="off"`, `sort_by_length=True`): exact 0-diff.
    res_def = eng.generate_batch(prompt_keys, max_tokens=4, seed=5, speculative=False, batch_size=3)
    assert calls[-1]["suf_tags"] == tags
    assert calls[-1]["sort_by_length"] is True
    assert "locality_order" not in res_def.stats
    assert [it.token_ids for it in res_def.items] == [[t + 1000] for t in tags]

    # 2. `sort_by_length=False, locality_order="off"`: passes sort_by_length=False & input order.
    res_nosort = eng.generate_batch(
        prompt_keys, max_tokens=4, seed=5, speculative=False, batch_size=3, sort_by_length=False
    )
    assert calls[-1]["suf_tags"] == tags
    assert calls[-1]["sort_by_length"] is False
    assert [it.token_ids for it in res_nosort.items] == [[t + 1000] for t in tags]

    # 3. Opt-in `locality_order="token_svd"` & `"auto"` with per-doc grammars & telemetry:
    #    verifies scheduled order passed with `sort_by_length=False`, grammars co-permuted,
    #    and ALL outputs/metadata restored to exact original order!
    suf_expected = [p[72:] for p in prompts_ids]
    expected_sched = schedule_token_batch_locality(
        suf_expected,
        lengths=[len(s) for s in suf_expected],
        mode="rolling_envelope_tsp",
        batch_size=3,
        seed=5,
    )
    expected_tags_order = [tags[i] for i in expected_sched.order]
    assert expected_tags_order != tags

    fake_grammars = [
        SimpleNamespace(
            upfront_ff=(),
            validate_token_sequence=lambda seq: True,
            tag=tags[i],
        )
        for i in range(n_docs)
    ]

    for loc_mode in ("token_svd", "auto"):
        res_loc = eng.generate_batch(
            prompt_keys,
            max_tokens=4,
            seed=5,
            speculative=False,
            batch_size=3,
            per_doc_grammars=fake_grammars,
            collect_telemetry=True,
            locality_order=loc_mode,  # type: ignore[arg-type]
        )
        assert calls[-1]["suf_tags"] == expected_tags_order
        assert calls[-1]["sort_by_length"] is False
        assert [g.tag for g in calls[-1]["grammars"]] == expected_tags_order
        assert res_loc.stats["locality_order"] == loc_mode
        assert [it.token_ids for it in res_loc.items] == [[t + 1000] for t in tags]
        assert [it.valid_schema for it in res_loc.items] == [t % 2 == 0 for t in tags]
        assert [it.telemetry[0]["tag"] for it in res_loc.items] == [float(t) for t in tags]  # type: ignore[index]
        assert res_loc.stats["per_item_json_layout"] == [f"layout_{t}" for t in tags]

    # 4. Direct `run_rolling(..., locality_order="token_svd")` also reorders & restores losslessly!
    rr_out = eng.run_rolling(
        sys_ids=prompts_ids[0][:72],
        suf_ids_list=suf_expected,
        max_tokens=4,
        B_slots=3,
        seed=5,
        per_doc_grammars=fake_grammars,
        locality_order="token_svd",
    )
    assert calls[-1]["suf_tags"] == expected_tags_order
    assert calls[-1]["sort_by_length"] is False
    assert rr_out["locality_order"] == "token_svd"
    assert rr_out["gen_toks"] == [[t + 1000] for t in tags]
    assert rr_out["valid_schemas"] == [t % 2 == 0 for t in tags]
    assert rr_out["per_item_json_layout"] == [f"layout_{t}" for t in tags]

    # 5. Fail-closed validation on both `generate_batch` and `run_rolling`.
    for bad_loc in ("invalid", True, 42, None):
        with pytest.raises(ValueError, match="locality_order"):
            eng.generate_batch([], locality_order=bad_loc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="locality_order"):
            eng.run_rolling(sys_ids=[1], suf_ids_list=[[2, 3]], locality_order=bad_loc)  # type: ignore[arg-type]
    for bad_sbl in (1, "yes", None):
        with pytest.raises(ValueError, match="sort_by_length"):
            eng.generate_batch([], sort_by_length=bad_sbl)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="sort_by_length"):
            eng.run_rolling(sys_ids=[1], suf_ids_list=[[2, 3]], sort_by_length=bad_sbl)  # type: ignore[arg-type]


def test_gemma4_doc_indexed_per_doc_grammar_proxy_and_run_rolling_prefix_strip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_ids, tags = _make_domain_prompts(shared_prefix_len=72, vocab_offset=10)
    n_docs = len(prompts_ids)
    prompt_keys = [str(i) for i in range(n_docs)]
    eng = _make_stub_gemma4_engine(prompts_ids, max_b_slots=3)

    class _DocIndexedGrammarStub:
        """Doc-indexed `PerDocGrammarHelper` stub keyed by ORIGINAL document index `0..N-1`."""

        def __init__(self, doc_tags: list[int]) -> None:
            self._doc_tags = list(doc_tags)
            self.custom_attr = "delegated-ok"
            self.upfront_ff: tuple[int, ...] = ()
            self.matcher_dispatches: list[int] = []
            self.upfront_dispatches: list[int] = []

        def new_matcher_for_doc(self, doc_idx: int, *, consume_upfront: bool = True) -> dict[str, Any]:
            _ = consume_upfront
            orig = int(doc_idx)
            self.matcher_dispatches.append(orig)
            return {"orig_doc": orig, "schema_tag": self._doc_tags[orig]}

        def upfront_ff_for_doc(self, doc_idx: int) -> list[int]:
            orig = int(doc_idx)
            self.upfront_dispatches.append(orig)
            return [300 + orig]

        def helper_for_doc(self, doc_idx: int) -> dict[str, Any]:
            orig = int(doc_idx)
            return {"orig_doc": orig, "schema_tag": self._doc_tags[orig]}

        def validate_token_sequence(self, full_ids: Sequence[int]) -> bool:
            _ = full_ids
            return True

    recorded_dispatches: list[list[tuple[int, int, int, list[int]]]] = []

    def _fake_run_decode_rolling_doc_indexed(
        model,
        stop_ids,
        gh,
        pkv,
        suf_list,
        *,
        sort_by_length: bool = True,
        per_doc_grammars=None,
        b_slots: int = 3,
        **kwargs,
    ) -> dict[str, Any]:
        _ = model, stop_ids, pkv, b_slots, kwargs
        assert sort_by_length is False
        batch_dispatches: list[tuple[int, int, int, list[int]]] = []
        gen_toks: list[list[int]] = []
        valid_schemas: list[bool] = []
        for sched_pos, suf in enumerate(suf_list):
            g_doc = per_doc_grammars[sched_pos] if per_doc_grammars is not None else gh
            assert g_doc is not None
            assert g_doc.custom_attr == "delegated-ok"
            matcher = g_doc.new_matcher_for_doc(sched_pos, consume_upfront=False)
            up_toks = g_doc.upfront_ff_for_doc(sched_pos)
            helper_info = g_doc.helper_for_doc(sched_pos)
            # In generate_batch, upfront `[300 + orig]` is appended after `tag`; in run_rolling, `suf[-1]` is `tag`.
            suf_tag = int(suf[-2]) if int(suf[-1]) >= 300 else int(suf[-1])
            assert matcher["schema_tag"] == suf_tag, (
                f"Misaligned doc-indexed grammar at sched_pos={sched_pos}: "
                f"matcher got tag={matcher['schema_tag']} (orig={matcher['orig_doc']}), "
                f"but suf has tag={suf_tag}"
            )
            assert helper_info["schema_tag"] == suf_tag
            batch_dispatches.append((sched_pos, matcher["orig_doc"], suf_tag, list(up_toks)))
            gen_toks.append([2000 + matcher["schema_tag"]])
            valid_schemas.append(True)
        recorded_dispatches.append(batch_dispatches)
        return {
            "gen_toks": gen_toks,
            "valid_schemas": valid_schemas,
            "per_item_json_layout": [f"doc_{m[1]}" for m in batch_dispatches],
            "prefill_sec": 0.001,
            "decode_sec": 0.002,
            "tot_out_tok": len(suf_list),
            "ff_tokens": 0,
            "used_ane_ring": False,
            "mask_fallbacks": 0,
            "slot_kv_i8": False,
            "b_slots": 3,
            "peak_active_slots": 3,
            "llm_steps": 1,
            "ff_early14_steps": 0,
        }

    monkeypatch.setattr(gemma4_eng_mod, "run_decode_rolling", _fake_run_decode_rolling_doc_indexed)

    # 1. `run_rolling` with `sys_ids=[]` and 72-token shared leading prefix inside `suf_ids_list`
    #    plus doc-indexed `gh` (`PerDocGrammarHelper` style):
    #    - Must strip shared prefix before tok64_svd32 (producing the exact same locality order
    #      as stripped suffixes, NOT collapsing to all-zero embeddings!),
    #    - Must remap `gh.new_matcher_for_doc(sched_pos)` and `gh.upfront_ff_for_doc(sched_pos)`
    #      to exact original doc indices for all 12/12 docs,
    #    - Must restore `gen_toks` and `per_item_json_layout` to original order `0..11`.
    stripped_sufs = [p[72:] for p in prompts_ids]
    expected_sched_full_lens = schedule_token_batch_locality(
        stripped_sufs,
        lengths=[len(p) for p in prompts_ids],
        mode="rolling_envelope_tsp",
        batch_size=3,
        seed=5,
    )
    # Without shared-prefix stripping, the 72-token prefix makes tok64 all-zero (pure envelope on 0..11).
    unstripped_sched = schedule_token_batch_locality(
        prompts_ids,
        lengths=[len(p) for p in prompts_ids],
        mode="rolling_envelope_tsp",
        batch_size=3,
        seed=5,
    )
    assert expected_sched_full_lens.order != unstripped_sched.order

    pdg_rr = _DocIndexedGrammarStub(tags)
    rr_out = eng.run_rolling(
        sys_ids=[],
        suf_ids_list=prompts_ids,
        max_tokens=4,
        B_slots=3,
        seed=5,
        gh=pdg_rr,
        locality_order="token_svd",
    )
    assert len(recorded_dispatches[-1]) == n_docs
    assert [d[1] for d in recorded_dispatches[-1]] == list(expected_sched_full_lens.order)
    assert pdg_rr.matcher_dispatches == list(expected_sched_full_lens.order)
    assert pdg_rr.upfront_dispatches == list(expected_sched_full_lens.order)
    assert rr_out["locality_order"] == "token_svd"
    assert rr_out["gen_toks"] == [[2000 + t] for t in tags]
    assert rr_out["per_item_json_layout"] == [f"doc_{i}" for i in range(n_docs)]

    # 2. `generate_batch` with doc-indexed `PerDocGrammarHelper` passed in `per_doc_grammars=[pdg]*N`:
    #    - `_upfront_for` must query `0..11` in original order,
    #    - `run_decode_rolling` must dispatch remapped original doc indices for all 12/12 docs,
    #    - returned `items[i].token_ids` must equal `[300 + i, 2000 + tags[i]]` for every `i in 0..11`.
    pdg_gb = _DocIndexedGrammarStub(tags)
    res_gb = eng.generate_batch(
        prompt_keys,
        max_tokens=4,
        seed=5,
        speculative=False,
        batch_size=3,
        per_doc_grammars=[pdg_gb] * n_docs,
        locality_order="token_svd",
    )
    assert len(recorded_dispatches[-1]) == n_docs
    assert pdg_gb.upfront_dispatches[:n_docs] == list(range(n_docs))
    assert pdg_gb.matcher_dispatches == [d[1] for d in recorded_dispatches[-1]]
    assert res_gb.stats["locality_order"] == "token_svd"
    assert res_gb.stats["per_item_json_layout"] == [f"doc_{i}" for i in range(n_docs)]
    assert [it.token_ids for it in res_gb.items] == [[300 + i, 2000 + tags[i]] for i in range(n_docs)]

    # 3. Cursor-remapped `new_matcher()` and `len(proxy)` on `_RemappedDocGrammarProxy` plus
    #    non-rolling `run_decode_batch` / `run_decode_session_suffix_b1` wave dispatch:
    #    ensures doc-indexed `PerDocGrammarHelper` stays aligned even on non-rolling waves.
    pdg_proxy_stub = _DocIndexedGrammarStub(tags)
    proxy_order = (5, 2, 9)
    proxy = gemma4_eng_mod._wrap_doc_indexed_grammar(pdg_proxy_stub, proxy_order)
    assert len(proxy) == 3
    m_cursor = [proxy.new_matcher(consume_upfront=False) for _ in range(3)]
    assert [m["orig_doc"] for m in m_cursor] == [5, 2, 9]
    assert [m["schema_tag"] for m in m_cursor] == [tags[5], tags[2], tags[9]]

    # Exercise `_generate_batch_inner` non-rolling `run_decode_batch` wave path with doc-indexed grammar.
    pdg_wave = _DocIndexedGrammarStub(tags)
    pdg_wave.validate_token_sequence_for_doc = lambda d, seq: seq == [300 + int(d), 4000 + tags[int(d)]]  # type: ignore[attr-defined]
    eng_wave = _make_stub_gemma4_engine(prompts_ids, max_b_slots=3)
    eng_wave.get_grammar = lambda spec, **kw: spec  # type: ignore[method-assign]
    eng_wave.model = SimpleNamespace(
        window_size=512,
        enable_moe=False,
        make_batch_cache=lambda pkv, **kw: {"kv_i8": False},
        prefill_suffix_batch=lambda sufs, cache, **kw: (None, None),
    )
    monkeypatch.setattr(gemma4_eng_mod, "should_use_speculative", lambda *a, **kw: True)
    monkeypatch.setattr(gemma4_eng_mod, "should_use_mtp_drafter", lambda *a, **kw: False)
    monkeypatch.setattr(gemma4_eng_mod, "should_use_session_suffix_b1", lambda *a, **kw: False)

    wave_matchers_seen: list[list[int]] = []

    def _fake_prompt_lookup(model, stop_ids, g_wave, lg0, ob0, cache, w_prompts, Bw, **kw):
        _ = model, stop_ids, lg0, ob0, cache, w_prompts, kw
        ms = [g_wave.new_matcher() for _ in range(Bw)]
        wave_matchers_seen.append([int(m["orig_doc"]) for m in ms])
        return {
            "gen_toks": [[4000 + int(m["schema_tag"])] for m in ms],
            "decode_sec": 0.001,
            "tot_out_tok": Bw,
            "ff_tokens": 0,
            "mask_fallbacks": 0,
        }

    monkeypatch.setattr(gemma4_eng_mod, "run_decode_prompt_lookup", _fake_prompt_lookup)
    res_wave = eng_wave.generate_batch(
        prompt_keys,
        json_schema=pdg_wave,  # type: ignore[arg-type]
        max_tokens=4,
        seed=5,
        speculative=True,
        speculative_mode="suffix",
        batch_size=3,
        locality_order="token_svd",
    )
    flat_dispatched = [d for w in wave_matchers_seen for d in w]
    assert sorted(flat_dispatched) == list(range(n_docs))
    assert flat_dispatched != list(range(n_docs))
    assert [it.token_ids for it in res_wave.items] == [[300 + i, 4000 + tags[i]] for i in range(n_docs)]
    assert all(it.valid_schema for it in res_wave.items)


# ---------------------------------------------------------------------------
# 3. `fast-gpt-oss` (`FastGptOssEngine`) Adapter Tests
# ---------------------------------------------------------------------------


def _make_stub_gpt_oss_engine(prompts_ids: list[list[int]]) -> tuple[FastGptOssEngine, list[list[int]]]:
    eng = object.__new__(FastGptOssEngine)
    eng._lock = threading.RLock()
    eng.default_mode = "auto"
    eng._host_memory_bytes = 48 << 30
    eng._model_weight_bytes = 12 << 30
    eng._effective_cache_limit_bytes = FastGptOssEngine.DEFAULT_CACHE_LIMIT_BYTES
    eng.prefix_tree = None
    eng.prefix_disk_store = None
    eng.tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens=True: ",".join(str(int(t)) for t in ids)
    )
    exec_waves: list[list[int]] = []

    eng._batch_preexisting_scope = lambda: nullcontext()  # type: ignore[method-assign]
    eng.resolve_serving_reasoning = lambda _cfg: ("skip", 0)  # type: ignore[method-assign]
    eng._get_grammar = lambda *a, **kw: None  # type: ignore[method-assign]
    eng.encode_prompts = lambda prompts, **kw: [list(prompts_ids[int(p)]) for p in prompts]  # type: ignore[method-assign]
    eng._get_or_compute_prefix = lambda prefix_ids, **kw: ({"L_sys": len(prefix_ids)}, 0.001, False)  # type: ignore[method-assign]
    eng._maybe_reclaim_wave_memory = lambda **kw: None  # type: ignore[method-assign]

    def _fake_b1_single(ids: list[int], **kw: Any) -> dict[str, Any]:
        tag = int(ids[-1])
        exec_waves.append([tag])
        return {
            "out_ids": [tag + 5000],
            "ana_ids": [],
            "finished": True,
            "ff_skipped": 0,
            "mask_hits": 0,
            "prefill_sec": 0.001,
            "decode_sec": 0.001,
            "steps": 1,
        }

    def _fake_batched_wave(sub_ids: list[list[int]], **kw: Any) -> dict[str, Any]:
        wave_tags = [int(s[-1]) for s in sub_ids]
        exec_waves.append(wave_tags)
        return {
            "out_ids": [[t + 5000] for t in wave_tags],
            "ana_ids": [[] for _ in wave_tags],
            "finished": [True for _ in wave_tags],
            "ff_skipped": [0 for _ in wave_tags],
            "mask_hits": [0 for _ in wave_tags],
            "lcp": 0,
            "prefix_sec": 0.0,
            "prefill_sec": 0.001,
            "decode_sec": 0.002,
            "steps": 1,
            "compactions": 0,
        }

    eng._run_b1_single = _fake_b1_single  # type: ignore[method-assign]
    eng._run_batched_wave = _fake_batched_wave  # type: ignore[method-assign]
    return eng, exec_waves


def test_gpt_oss_generate_batch_locality_adapter_wave_and_b1() -> None:
    prompts_ids, tags = _make_domain_prompts(shared_prefix_len=72, vocab_offset=10)
    n_docs = len(prompts_ids)
    prompt_keys = [str(i) for i in range(n_docs)]
    eng, exec_waves = _make_stub_gpt_oss_engine(prompts_ids)

    # 1. Default (`locality_order="off"`, `sort_by_length=True`): exact 0-diff length-ascending order.
    exec_waves.clear()
    res_def = eng.generate_batch(prompt_keys, max_tokens=4, seed=9, batch_size=3, use_chat_template=False)
    expected_asc = [tags[i] for i in sorted(range(n_docs), key=lambda idx: len(prompts_ids[idx]))]
    flat_def = [t for w in exec_waves for t in w]
    assert flat_def == expected_asc
    assert "locality_order" not in res_def.stats
    assert [it.token_ids for it in res_def.items] == [[t + 5000] for t in tags]
    assert [it.prompt_tokens for it in res_def.items] == [len(p) for p in prompts_ids]

    # 2. `sort_by_length=False, locality_order="off"`: preserves exact caller input order 0..N-1.
    exec_waves.clear()
    res_nosort = eng.generate_batch(
        prompt_keys,
        max_tokens=4,
        seed=9,
        batch_size=3,
        use_chat_template=False,
        sort_by_length=False,
    )
    assert [t for w in exec_waves for t in w] == tags
    assert [it.token_ids for it in res_nosort.items] == [[t + 5000] for t in tags]

    # 3. Opt-in `locality_order="token_svd"` & `"auto"` on batched-wave path:
    stripped = FastGptOssEngine._strip_shared_token_prefix(prompts_ids)
    expected_wave_sched = schedule_token_batch_locality(
        stripped,
        lengths=[len(p) for p in prompts_ids],
        mode="rolling_envelope_tsp",
        batch_size=3,
        seed=9,
    )
    expected_wave_tags = [tags[i] for i in expected_wave_sched.order]
    assert expected_wave_tags != expected_asc
    assert expected_wave_tags != tags

    for loc_mode in ("token_svd", "auto"):
        exec_waves.clear()
        res_loc = eng.generate_batch(
            prompt_keys,
            max_tokens=4,
            seed=9,
            batch_size=3,
            use_chat_template=False,
            locality_order=loc_mode,  # type: ignore[arg-type]
        )
        assert [t for w in exec_waves for t in w] == expected_wave_tags
        assert res_loc.stats["locality_order"] == loc_mode
        assert [it.token_ids for it in res_loc.items] == [[t + 5000] for t in tags]
        assert [it.text for it in res_loc.items] == [f"{t + 5000}" for t in tags]
        assert [it.prompt_tokens for it in res_loc.items] == [len(p) for p in prompts_ids]

    # 4. Opt-in `locality_order="token_svd"` on `mode="b1"` path:
    expected_b1_sched = schedule_token_batch_locality(
        stripped,
        lengths=[len(p) for p in prompts_ids],
        mode="rolling_envelope_tsp",
        batch_size=1,
        seed=9,
    )
    expected_b1_tags = [tags[i] for i in expected_b1_sched.order]
    exec_waves.clear()
    res_b1 = eng.generate_batch(
        prompt_keys,
        max_tokens=4,
        seed=9,
        mode="b1",
        use_chat_template=False,
        locality_order="token_svd",
    )
    assert [t for w in exec_waves for t in w] == expected_b1_tags
    assert res_b1.stats["locality_order"] == "token_svd"
    assert [it.token_ids for it in res_b1.items] == [[t + 5000] for t in tags]

    # 5. Fail-closed validation (even on empty prompts `[]`).
    for bad_loc in ("bogus", True, 99, None):
        with pytest.raises(ValueError, match="locality_order"):
            eng.generate_batch([], locality_order=bad_loc)  # type: ignore[arg-type]
    for bad_sbl in (1, "false", None):
        with pytest.raises(ValueError, match="sort_by_length"):
            eng.generate_batch([], sort_by_length=bad_sbl)  # type: ignore[arg-type]
