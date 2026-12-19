"""Pure-CPU verification suite for `fs-p75t` Part A (`fast-qwen3` `B=1` straggler handoff & `tail_ff_drain`)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3 import FastQwen3Engine, FastQwen3Model, Qwen3Config
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_qwen3.rolling import (
    Qwen3B1HandoffState,
    RollingDeltaSlotCache,
    RollingHybridCache,
    RollingKVCache,
    continue_qwen3_b1_from_rolling,
    forward_hidden_rolling,
    run_qwen3_decode_rolling,
)
from fast_shared.suffix_drafter import SessionSuffixTree

from test_fast_qwen3_rolling_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _sha_tokens(toks: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in toks).encode("ascii")).hexdigest()


def _build_tiny_engine(tmp_path: Path, *, seed: int = 11) -> tuple[FastQwen3Engine, FastQwen3Model, Any]:
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=seed)
    model = FastQwen3Model(cfg, w, enable_fusion=True)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
    )
    return eng, model, tok


def test_extract_b1_cache_detaches_gdn_and_kv_zero_ulp(tmp_path: Path) -> None:
    """Verify `RollingHybridCache.extract_b1_cache` extracts detached 0.0-ULP GDN (`fp32` & `int8_ef4`) + BF16 KV (with & without shared prefix)."""
    eng, model, _ = _build_tiny_engine(tmp_path, seed=13)
    try:
        for mode in ("fp32", "int8_ef4"):
            rc = RollingHybridCache(model, b_slots=3, cap=64, gdn_state_mode=mode)
            prompts = [[10, 11, 12, 13], [20, 21, 22, 23, 24, 25], [30, 31, 32]]
            rc.prefill_slots([0, 1, 2], prompts, prefill_chunk_size=16)

            # Extract slot 1 and verify exact match before clearing rolling banks
            b1_cache = rc.extract_b1_cache(1, b1_cap=64)
            assert len(b1_cache) == len(rc.layer_caches)

            for layer_c, b1_c in zip(rc.layer_caches, b1_cache):
                if isinstance(layer_c, RollingDeltaSlotCache):
                    assert isinstance(b1_c, DeltaSlotCache)
                    assert b1_c.state_mode == layer_c.state_mode
                    mx.eval(b1_c.conv_state, layer_c.conv_state)
                    assert (
                        float(
                            mx.max(
                                mx.abs(b1_c.conv_state.astype(mx.float32) - layer_c.conv_state[1:2].astype(mx.float32))
                            ).item()
                        )
                        == 0.0
                    )
                    if layer_c.state_mode == "fp32":
                        mx.eval(b1_c.rec_state, layer_c.rec_state)
                        assert (
                            float(mx.max(mx.abs(b1_c.rec_state - layer_c.rec_state[1:2])).item())
                            == 0.0
                        )
                    else:
                        assert b1_c.rec_codes is not None and layer_c.rec_codes is not None
                        mx.eval(b1_c.rec_codes, layer_c.rec_codes)
                        assert bool(mx.all(b1_c.rec_codes == layer_c.rec_codes[1:2]).item())
                else:
                    assert isinstance(layer_c, RollingKVCache)
                    assert isinstance(b1_c, GrowingKVCache)
                    assert b1_c.offset == 6
                    assert b1_c.keys is not None and b1_c.values is not None
                    mx.eval(b1_c.keys, b1_c.values, layer_c.k_buf, layer_c.v_buf)
                    exp_k = layer_c.k_buf[1:2, :6].transpose(0, 2, 1, 3)
                    exp_v = layer_c.v_buf[1:2, :6].transpose(0, 2, 1, 3)
                    assert float(mx.max(mx.abs(b1_c.keys[:, :, :6].astype(mx.float32) - exp_k.astype(mx.float32))).item()) == 0.0
                    assert float(mx.max(mx.abs(b1_c.values[:, :, :6].astype(mx.float32) - exp_v.astype(mx.float32))).item()) == 0.0

            # Mutating/clearing rolling_cache after extraction must NOT corrupt b1_cache
            rc.reset_slots([1])
            rc.layer_caches.clear()
            h_next = model.forward_hidden(mx.array([[42]], dtype=mx.int32), b1_cache, exact_order=True)
            mx.eval(h_next)
            assert not bool(mx.any(mx.isnan(h_next)).item())

        # Shared-prefix extraction preserves `_shared_prefix_bf16` + local suffix cleanly
        pfx = [5, 6, 7, 8, 9, 10]
        c_pfx = model.make_cache(kv_step=32, gdn_state_mode="fp32")
        _ = model.forward_hidden(mx.array([pfx], dtype=mx.int32), c_pfx)
        rc_sh = RollingHybridCache(model, b_slots=2, cap=48, gdn_state_mode="fp32", shared_prefix_cache=c_pfx)
        rc_sh.restore_slot_from_hybrid_cache(0, c_pfx)
        rc_sh.prefill_slots([0], [pfx + [40, 41, 42]], start_positions=[len(pfx)], prefill_chunk_size=16)
        b1_sh = rc_sh.extract_b1_cache(0, b1_cap=48)
        kv_sh = next(e for e in b1_sh if isinstance(e, GrowingKVCache))
        assert kv_sh.shared_prefix_len == len(pfx)
        assert kv_sh.offset == len(pfx) + 3
        h_sh = model.forward_hidden(mx.array([[43]], dtype=mx.int32), b1_sh, exact_order=True)
        mx.eval(h_sh)
        assert not bool(mx.any(mx.isnan(h_sh)).item())
    finally:
        eng.close()


def test_forward_hidden_rolling_multitoken_rope_and_exact_order(tmp_path: Path) -> None:
    """Verify multi-token `forward_hidden_rolling` matches step-by-step `T=1` RoPE + GDN recurrence."""
    eng, model, _ = _build_tiny_engine(tmp_path, seed=19)
    try:
        prompt = [10, 11, 12, 13, 14]
        chunk = [21, 22, 23, 24]

        # Reference: 4 separate T=1 rolling steps
        rc_ref = RollingHybridCache(model, b_slots=2, cap=32, gdn_state_mode="fp32")
        rc_ref.prefill_slots([1], [prompt])
        h_ref = None
        for idx, tok in enumerate(chunk):
            pos = len(prompt) + idx
            h_ref = forward_hidden_rolling(
                model, rc_ref, mx.array([[tok]], dtype=mx.int32), [1], [pos], [pos + 1], exact_order=True
            )
            rc_ref.slot_pos[1] = pos + 1
            rc_ref.slot_valid_len[1] = pos + 1

        # Multi-token chunk drain in 1 call (s_len=4)
        rc_chk = RollingHybridCache(model, b_slots=2, cap=32, gdn_state_mode="fp32")
        rc_chk.prefill_slots([1], [prompt])
        h_chk = forward_hidden_rolling(
            model,
            rc_chk,
            mx.array([chunk], dtype=mx.int32),
            [1],
            [len(prompt)],
            [len(prompt) + len(chunk)],
            exact_order=True,
        )
        assert h_ref is not None
        mx.eval(h_ref, h_chk)
        abs_diff = mx.abs(h_chk[0, -1].astype(mx.float32) - h_ref[0, 0].astype(mx.float32))
        diff = float(mx.max(abs_diff).item())
        mean_diff = float(mx.mean(abs_diff).item())
        # Output is BF16 with |h| ~ 3.1 (1 BF16 ULP = 0.015625); allow <= 2 BF16 ULPs across Apple9/Apple10 SME2.
        assert diff <= 0.03125, f"multi-token rolling drain drifted from T=1 by {diff}"
        assert mean_diff < 1e-2, f"multi-token rolling drain mean drift {mean_diff}"
    finally:
        eng.close()


def test_tail_ff_drain_reduces_steps_with_exact_parity(tmp_path: Path) -> None:
    """Verify `tail_ff_drain` (`tail_ff_max_b=2`) drains queued JSON FF spans in chunks with 100% SHA-256 parity."""
    eng, model, tok = _build_tiny_engine(tmp_path, seed=23)
    try:
        # Schema with long deterministic mid-generation key transitions (guaranteed len(ff) >= 4!)
        schema = {
            "type": "object",
            "properties": {
                "a": {"type": "string", "enum": ["x", "y"]},
                "very_long_deterministic_field_name_alpha": {"type": "string", "enum": ["ok", "no"]},
                "second_long_deterministic_field_beta": {"type": "boolean"},
            },
            "required": [
                "a",
                "very_long_deterministic_field_name_alpha",
                "second_long_deterministic_field_beta",
            ],
            "additionalProperties": False,
        }
        gram = eng._get_grammar_helper(schema, None)
        prompts = [
            "Short doc 1",
            "Longer doc 2 with extra details about compliance reporting",
            "Medium doc 3 audit item",
        ]
        encoded = [tok.encode_chat(p) for p in prompts]
        grams = [gram] * len(prompts)
        schs = [gram.schema_obj] * len(prompts)

        base_items, base_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            grams,
            schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=384,
            max_tokens=160,
            temperature=0.0,
            gdn_state_mode="fp32",
            tail_ff_max_b=0,
            b1_mtp_handoff=False,
            ff_coalesce_max_tokens=1,
        )
        drain_items, drain_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            grams,
            schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=384,
            max_tokens=160,
            temperature=0.0,
            gdn_state_mode="fp32",
            tail_ff_max_b=2,
            b1_mtp_handoff=False,
            ff_coalesce_max_tokens=1,
        )
        coal_items, coal_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            grams,
            schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=384,
            max_tokens=160,
            temperature=0.0,
            gdn_state_mode="fp32",
            tail_ff_max_b=2,
            b1_mtp_handoff=False,
        )

        assert drain_stats["tail_drains"] >= 1
        assert drain_stats["tail_drained_tokens"] >= 2
        assert drain_stats["llm_steps"] < base_stats["llm_steps"]
        assert coal_stats["ff_coalesced_steps"] >= 1
        assert coal_stats["tail_drains"] == 0
        assert coal_stats["llm_steps"] < drain_stats["llm_steps"]
        for i, (b_it, d_it, c_it) in enumerate(zip(base_items, drain_items, coal_items)):
            assert _sha_tokens(d_it.token_ids) == _sha_tokens(b_it.token_ids), (
                f"doc {i} parity mismatch: base={b_it.token_ids} vs drain={d_it.token_ids}"
            )
            assert _sha_tokens(c_it.token_ids) == _sha_tokens(b_it.token_ids), (
                f"doc {i} coalesced parity mismatch: base={b_it.token_ids} vs coal={c_it.token_ids}"
            )
            assert d_it.valid_schema is True
            assert c_it.valid_schema is True
    finally:
        eng.close()


class _FakeMtpDrafter:
    """Minimal CPU mock of `Qwen3MtpDrafter` for verifying B=1 MTP handoff + rollback."""

    def __init__(self, target_model: FastQwen3Model) -> None:
        self.target_model = target_model
        self.calls = 0

    def make_cache(self, *, kv_step: int = 64) -> GrowingKVCache:
        return GrowingKVCache(step=kv_step, kv_i8="bf16")

    def forward_hidden(
        self,
        next_token_ids: mx.array,
        prev_hidden: mx.array,
        target_model: FastQwen3Model,
        cache: GrowingKVCache,
        **_kw: Any,
    ) -> mx.array:
        self.calls += 1
        # Advance cache offset by sequence length and echo prev_hidden (forces mix of hits/misses + rollback)
        s_len = int(next_token_ids.shape[1])
        cache.offset = int(cache.offset) + s_len
        return prev_hidden


def test_b1_straggler_handoff_suffix_and_mtp_exact_parity_and_guards(tmp_path: Path) -> None:
    """Verify sole-slot B=1 handoff (custom fn, SessionSuffixTree, and MTP cascade) hits 100% SHA-256 parity and respects all guards."""
    eng, model, tok = _build_tiny_engine(tmp_path, seed=29)
    try:
        # Construct deterministic selector where doc 0 & 1 finish in 3 tokens and doc 2 is a 24-token straggler
        # repeating a prompt pattern so SessionSuffixTree drafts & accepts multiple tokens!
        eos_id = tok.eos_token_id
        pattern = [50, 51, 52, 53, 54, 55]
        encoded = [
            [10, 11, 12, 13],  # short doc 0
            [14, 15, 16, 17, 18],  # short doc 1
            [20, 21] + pattern * 3 + [50, 51],  # long straggler doc 2 containing pattern
        ]
        grams = [None, None, None]
        schs = [None, None, None]

        # 1. Baseline rolling (no handoff) with real model logits via eng._select_tokens_from_hidden
        base_items, base_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            grams,
            schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=256,
            max_tokens=20,
            temperature=0.0,
            gdn_state_mode="fp32",
            b1_mtp_handoff=False,
        )
        assert base_stats["b1_handoffs"] == 0

        # 2. Custom `b1_handoff_fn` spy verifying exact handoff contract & state fields
        seen_states: list[Qwen3B1HandoffState] = []

        def _spy_handoff(st: Qwen3B1HandoffState):
            seen_states.append(st)
            return continue_qwen3_b1_from_rolling(
                model,
                tok,
                st,
                eng._finalize_item,
                eng._select_tokens_from_hidden,
                select_from_logits_fn=eng._select_next_token_with_meta,
                new_to_old=eng._new_to_old,
                new_to_old_mx=eng._new_to_old_mx,
                suffix_drafter=SessionSuffixTree(adaptive_gate=True),
            )

        # Force docs 0 and 1 to hit EOS early so doc 2 becomes a sole straggler!
        call_counts = [0, 0, 0]

        def _skewed_select(h_2d, need_rows, row_count, **kw):
            tids, tels, fb = eng._select_tokens_from_hidden(h_2d, need_rows, row_count, **kw)
            recents = kw["recent_tokens_by_row"]
            for r in need_rows:
                # Identify short docs by absence of pattern token 50 in history / or by length
                # Actually use real greedy for straggler, EOS at len >= 3 for short docs by checking prompt length?
                # Even simpler: pass per-doc grammar where short docs finish in 2 tokens!
                _ = recents
            return tids, tels, fb

        _ = call_counts, _skewed_select, eos_id

        # Use a short-enum schema for docs 0 & 1 so they finish cleanly in ~4 tokens while doc 2 is free-text 28 tokens!
        short_schema = {
            "type": "object",
            "properties": {"k": {"type": "integer", "enum": [1, 2]}},
            "required": ["k"],
            "additionalProperties": False,
        }
        g_short = eng._get_grammar_helper(short_schema, None)
        mixed_grams = [g_short, g_short, None]
        mixed_schs = [g_short.schema_obj, g_short.schema_obj, None]

        ref_items, ref_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            mixed_grams,
            mixed_schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=256,
            max_tokens=28,
            temperature=0.0,
            gdn_state_mode="fp32",
            b1_mtp_handoff=False,
        )
        assert ref_stats["b1_handoffs"] == 0

        # Suffix handoff via spy callback
        spy_items, spy_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            mixed_grams,
            mixed_schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=256,
            max_tokens=28,
            temperature=0.0,
            gdn_state_mode="fp32",
            b1_handoff_fn=_spy_handoff,
            b1_mtp_handoff=True,
        )
        assert spy_stats["b1_handoffs"] == 1
        assert len(seen_states) == 1
        assert seen_states[0].doc_index == 2
        assert seen_states[0].remaining_tokens > 1
        for i in range(3):
            assert _sha_tokens(spy_items[i].token_ids) == _sha_tokens(ref_items[i].token_ids)

        # Built-in Suffix + Fake MTP cascade handoff (exercises both suffix & MTP draft + exact rollback!)
        fake_mtp = _FakeMtpDrafter(model)
        suf_dr = SessionSuffixTree(adaptive_gate=True)
        mtp_items, mtp_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            mixed_grams,
            mixed_schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=256,
            max_tokens=28,
            temperature=0.0,
            gdn_state_mode="fp32",
            mtp_drafter=fake_mtp,
            suffix_drafter=suf_dr,
            b1_mtp_handoff=True,
        )
        assert mtp_stats["b1_handoffs"] == 1
        assert mtp_stats["b1_mtp_handoffs"] == 1
        assert mtp_stats["b1_suffix_handoffs"] == 1
        assert fake_mtp.calls >= 1
        assert mtp_stats["spec_verify_calls"] >= 1
        for i in range(3):
            assert _sha_tokens(mtp_items[i].token_ids) == _sha_tokens(ref_items[i].token_ids)

        # Negative guards: temperature > 0.0, collect_telemetry=True, and b1_mtp_handoff=False must NOT hand off
        _, temp_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            mixed_grams,
            mixed_schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=256,
            max_tokens=28,
            temperature=0.7,
            slot_seeds=[1, 2, 3],
            gdn_state_mode="fp32",
            mtp_drafter=fake_mtp,
            suffix_drafter=suf_dr,
            b1_mtp_handoff=True,
        )
        assert temp_stats["b1_handoffs"] == 0

        _, tel_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            mixed_grams,
            mixed_schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=256,
            max_tokens=28,
            temperature=0.0,
            gdn_state_mode="fp32",
            collect_telemetry=True,
            mtp_drafter=fake_mtp,
            suffix_drafter=suf_dr,
            b1_mtp_handoff=True,
        )
        assert tel_stats["b1_handoffs"] == 0
    finally:
        eng.close()


def test_b1_handoff_constrained_grammar_and_loop_abort(tmp_path: Path) -> None:
    """Verify B=1 handoff handles real `llguidance` grammar rollback AND catastrophic loop abort identically."""
    eng, model, tok = _build_tiny_engine(tmp_path, seed=31)
    try:
        short_schema = {
            "type": "object",
            "properties": {"v": {"type": "boolean"}},
            "required": ["v"],
            "additionalProperties": False,
        }
        long_schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["approved", "rejected"]},
                "explanation_text_summary": {"type": "string", "minLength": 12, "maxLength": 40},
                "final_code": {"type": "integer", "enum": [10, 20]},
            },
            "required": ["status", "explanation_text_summary", "final_code"],
            "additionalProperties": False,
        }
        g_short = eng._get_grammar_helper(short_schema, None)
        g_long = eng._get_grammar_helper(long_schema, None)
        encoded = [tok.encode_chat("Short A"), tok.encode_chat("Long straggler B " * 4)]
        grams = [g_short, g_long]
        schs = [g_short.schema_obj, g_long.schema_obj]

        ref_items, _ = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            grams,
            schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=384,
            max_tokens=160,
            temperature=0.0,
            gdn_state_mode="fp32",
            b1_mtp_handoff=False,
        )
        ho_items, ho_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            grams,
            schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=384,
            max_tokens=160,
            temperature=0.0,
            gdn_state_mode="fp32",
            mtp_drafter=_FakeMtpDrafter(model),
            suffix_drafter=SessionSuffixTree(adaptive_gate=True),
            b1_mtp_handoff=True,
        )
        assert ho_stats["b1_handoffs"] == 1
        for i in range(2):
            assert _sha_tokens(ho_items[i].token_ids) == _sha_tokens(ref_items[i].token_ids)
            assert ho_items[i].valid_schema == ref_items[i].valid_schema

        # Loop abort inside B=1 handoff: short doc finishes in 3 tokens, straggler repeats token 77
        def _loop_straggler_select(h_2d, need_rows, row_count, **kw):
            gms = kw["grammars"]
            out_tids = {}
            out_tels = {r: None for r in need_rows}
            for r in need_rows:
                if gms[r] is not None:
                    tids_g, _, _ = eng._select_tokens_from_hidden(
                        h_2d[r : r + 1],
                        [0],
                        1,
                        matchers=[kw["matchers"][r]],
                        grammars=[gms[r]],
                        recent_tokens_by_row=[kw["recent_tokens_by_row"][r]],
                        rngs=[None],
                        temperature=0.0,
                        top_p=1.0,
                        repeat_penalty=True,
                        collect_telemetry=False,
                    )
                    out_tids[r] = tids_g[0]
                else:
                    out_tids[r] = 77
            return out_tids, out_tels, 0

        loop_items, loop_stats = run_qwen3_decode_rolling(
            model,
            tok,
            [tok.encode_chat("Short"), [20, 21, 77, 77, 77, 77]],
            [g_short, None],
            [g_short.schema_obj, None],
            eng._finalize_item,
            _loop_straggler_select,
            B_slots=2,
            Cap=256,
            max_tokens=64,
            temperature=0.0,
            gdn_state_mode="fp32",
            suffix_drafter=SessionSuffixTree(adaptive_gate=True),
            b1_mtp_handoff=True,
        )
        assert loop_stats["b1_handoffs"] == 1
        assert loop_stats["loop_aborts"] == 1
        assert 16 <= len(loop_items[1].token_ids) < 64
    finally:
        eng.close()


def test_engine_rolling_handoff_and_tree_uma_tightening(tmp_path: Path) -> None:
    """Verify `FastQwen3Engine.generate_batch(..., rolling=True)` wires B=1 handoff & tightens tree leaf `kv_step`/`kv_alloc`."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=37)
    model = FastQwen3Model(cfg, w, enable_fusion=True)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        max_prefix_cache_entries=8,
    )
    try:
        assert eng.prefix_tree is not None
        ct = eng.prefix_tree.chunk_tokens
        # Spy on model.make_cache kv_step calls during rolling PrefixTree materialization
        orig_make_cache = model.make_cache
        seen_kv_steps: list[int] = []

        def _spy_make_cache(*args: Any, **kwargs: Any):
            if "kv_step" in kwargs:
                seen_kv_steps.append(int(kwargs["kv_step"]))
            return orig_make_cache(*args, **kwargs)

        model.make_cache = _spy_make_cache  # type: ignore[method-assign]

        pfx_a = "Group Alpha shared template header block " * ((ct // 32) + 2)
        pfx_b = "Group Beta distinct template header block " * ((ct // 32) + 2)
        prompts = [pfx_a + "doc1", pfx_a + "doc2", pfx_b + "doc3", pfx_b + "doc4"]
        short_schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        res_roll = eng.generate_batch(
            prompts,
            per_doc_grammars=[short_schema, short_schema, short_schema, None],
            max_tokens=20,
            temperature=0.0,
            batch_size=2,
            rolling=True,
        )
        assert res_roll.stats.get("rolling") is True
        # Verify tightened tree leaf allocation: kv_step for group sub-prefix must be << eff_roll_cap (~150+)
        eff_max_pf = max(len(tok.encode_chat(p)) for p in prompts)
        eff_roll_cap = max(128, eff_max_pf + 20 + 16)
        assert any(s < eff_roll_cap for s in seen_kv_steps), (
            f"Expected tightened tree kv_step < eff_roll_cap={eff_roll_cap}, got {seen_kv_steps}"
        )
        # Verify parity vs speculative=False rolling baseline
        res_base = eng.generate_batch(
            prompts,
            per_doc_grammars=[short_schema, short_schema, short_schema, None],
            max_tokens=20,
            temperature=0.0,
            batch_size=2,
            rolling=True,
            speculative=False,
        )
        assert res_base.stats.get("b1_handoffs") == 0
        for i in range(4):
            assert _sha_tokens(res_roll.items[i].token_ids) == _sha_tokens(res_base.items[i].token_ids)
    finally:
        eng.close()


def test_b1_handoff_int8_ef4_shared_prefix_parity(tmp_path: Path) -> None:
    """Verify `int8_ef4` + `shared_prefix_cache` sole-slot B=1 handoff matches rolling baseline `100%` SHA-256."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=41)
    model = FastQwen3Model(cfg, w, enable_fusion=True)
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0, max_prefix_cache_entries=0)
    try:
        sys_p = "Shared system instructions for deterministic structured analysis."
        short_schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        g_short = eng._get_grammar_helper(short_schema, None)
        prompts = [
            "Short A",
            "Short B",
            "Long straggler alpha beta gamma alpha beta gamma alpha beta gamma " * 2,
        ]
        encoded = [tok.encode_chat(p, system_prompt=sys_p) for p in prompts]
        # Compute shared prefix length & prefill shared_prefix_cache
        lcp = min(len(e) for e in encoded)
        while lcp > 0 and any(e[:lcp] != encoded[0][:lcp] for e in encoded[1:]):
            lcp -= 1
        assert lcp >= 8
        c_pfx = model.make_cache(kv_step=max(64, lcp), gdn_state_mode="int8_ef4")
        model.forward_hidden(mx.array([encoded[0][:lcp]], dtype=mx.int32), c_pfx)

        def _restore_pfx(pids: Sequence[int], rc: RollingHybridCache, sid: int) -> int:
            return rc.restore_slot_from_hybrid_cache(sid, c_pfx)

        ref_items, ref_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            [g_short, g_short, None],
            [g_short.schema_obj, g_short.schema_obj, None],
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=3,
            Cap=320,
            max_tokens=48,
            temperature=0.0,
            gdn_state_mode="int8_ef4",
            prefix_restore_fn=_restore_pfx,
            shared_prefix_cache=c_pfx,
            b1_mtp_handoff=False,
        )
        ho_items, ho_stats = run_qwen3_decode_rolling(
            model,
            tok,
            encoded,
            [g_short, g_short, None],
            [g_short.schema_obj, g_short.schema_obj, None],
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=3,
            Cap=320,
            max_tokens=48,
            temperature=0.0,
            gdn_state_mode="int8_ef4",
            prefix_restore_fn=_restore_pfx,
            shared_prefix_cache=c_pfx,
            suffix_drafter=SessionSuffixTree(adaptive_gate=True),
            b1_mtp_handoff=True,
        )
        assert ref_stats["b1_handoffs"] == 0
        assert ho_stats["b1_handoffs"] == 1
        assert ho_stats["b1_suffix_handoffs"] == 1
        for i in range(3):
            assert _sha_tokens(ho_items[i].token_ids) == _sha_tokens(ref_items[i].token_ids)
    finally:
        eng.close()


def test_exact_verify_single_slot_tail_ff_drain_routes_exact_path(tmp_path: Path) -> None:
    """Verify `_EXACT_VERIFY_MODE` routes `b_act==1, s_len>1` through `sa.rope`, per-column `attend_slot_single`, and exact linears (`0.0 ULP`)."""
    import fast_qwen3.rolling as q3_roll
    from fast_qwen3.model import exact_verify_context

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=47)
    model = FastQwen3Model(cfg, w, enable_fusion=True)

    prompt = [10, 11, 12, 13, 14, 15]
    drain_chunk = [20, 21, 22, 23, 24]

    # Reference: sequential s_len == 1 decode steps in slot 1
    rc_seq = RollingHybridCache(model, b_slots=2, cap=64, gdn_state_mode="fp32")
    rc_seq.prefill_slots([1], [prompt], prefill_chunk_size=16)
    seq_hs: list[mx.array] = []
    pos = len(prompt)
    for t in drain_chunk:
        h_s = forward_hidden_rolling(
            model,
            rc_seq,
            mx.array([[t]], dtype=mx.int32),
            [1],
            [pos],
            [pos + 1],
            max_valid=pos + 1,
            exact_order=True,
        )
        seq_hs.append(h_s)
        pos += 1
    h_seq_all = mx.concatenate(seq_hs, axis=1)

    # Batched multi-token chunk drain inside exact_verify_context(True) on slot 1
    rc_chunk = RollingHybridCache(model, b_slots=2, cap=64, gdn_state_mode="fp32")
    rc_chunk.prefill_slots([1], [prompt], prefill_chunk_size=16)

    orig_apply_group = q3_roll._apply_maybe_exact_group
    orig_apply_linear = q3_roll._apply_maybe_exact_linear
    orig_rope_trig = q3_roll.apply_partial_rope_trig
    full_kv = next(c for c in rc_chunk.layer_caches if isinstance(c, RollingKVCache))
    orig_attend_single = full_kv.attend_slot_single
    orig_attend_roll = full_kv.attend_rolling_decode

    counters = {"exact_group": 0, "exact_linear": 0, "rope_trig": 0, "attend_single": 0, "attend_roll": 0}

    def _spy_group(grp, x):
        counters["exact_group"] += 1
        return orig_apply_group(grp, x)

    def _spy_linear(mod, x):
        counters["exact_linear"] += 1
        return orig_apply_linear(mod, x)

    def _spy_rope_trig(*args, **kwargs):
        counters["rope_trig"] += 1
        return orig_rope_trig(*args, **kwargs)

    def _spy_attend_single(*args, **kwargs):
        counters["attend_single"] += 1
        return orig_attend_single(*args, **kwargs)

    def _spy_attend_roll(*args, **kwargs):
        counters["attend_roll"] += 1
        return orig_attend_roll(*args, **kwargs)

    q3_roll._apply_maybe_exact_group = _spy_group  # type: ignore[assignment]
    q3_roll._apply_maybe_exact_linear = _spy_linear  # type: ignore[assignment]
    q3_roll.apply_partial_rope_trig = _spy_rope_trig  # type: ignore[assignment]
    full_kv.attend_slot_single = _spy_attend_single  # type: ignore[method-assign]
    full_kv.attend_rolling_decode = _spy_attend_roll  # type: ignore[method-assign]
    try:
        with exact_verify_context(True):
            h_chunk = forward_hidden_rolling(
                model,
                rc_chunk,
                mx.array([drain_chunk], dtype=mx.int32),
                [1],
                [len(prompt)],
                [len(prompt) + len(drain_chunk)],
                max_valid=len(prompt) + len(drain_chunk),
                exact_order=True,
            )
    finally:
        q3_roll._apply_maybe_exact_group = orig_apply_group  # type: ignore[assignment]
        q3_roll._apply_maybe_exact_linear = orig_apply_linear  # type: ignore[assignment]
        q3_roll.apply_partial_rope_trig = orig_rope_trig  # type: ignore[assignment]
        full_kv.attend_slot_single = orig_attend_single  # type: ignore[method-assign]
        full_kv.attend_rolling_decode = orig_attend_roll  # type: ignore[method-assign]

    mx.eval(h_seq_all, h_chunk)
    max_diff = float(mx.max(mx.abs(h_seq_all.astype(mx.float32) - h_chunk.astype(mx.float32))).item())
    assert counters["exact_group"] >= 1
    assert counters["exact_linear"] >= 1
    assert counters["rope_trig"] == 0
    assert counters["attend_single"] == len(drain_chunk)
    assert counters["attend_roll"] == 0
    assert max_diff == 0.0, f"Expected 0.0 ULP exact match for single-slot exact tail_ff_drain, got {max_diff}"


def test_engine_rolling_suffix_cascade_auto_respects_disabled_engine_policy(tmp_path: Path) -> None:
    """Verify `suffix_cascade='auto'` on a `suffix_cascade=False` engine does not accidentally enable `roll_suf_dr`."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=53)
    model = FastQwen3Model(cfg, w, enable_fusion=True)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        suffix_cascade=False,
    )
    try:
        short_schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        res = eng.generate_batch(
            ["Short A", "Longer straggler alpha beta alpha beta alpha beta"],
            per_doc_grammars=[short_schema, None],
            max_tokens=24,
            temperature=0.0,
            batch_size=2,
            rolling=True,
            suffix_cascade="auto",
        )
        assert res.stats.get("rolling") is True
        assert int(res.stats.get("b1_handoffs", 0)) == 0
        assert int((res.stats.get("rolling_stats") or {}).get("b1_suffix_handoffs", 0)) == 0
    finally:
        eng.close()
