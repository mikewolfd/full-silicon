"""Pure-CPU verification suite for `fs-p75t` Part A (`fast-gemma4` in-place `B=1` straggler handoff)."""

from __future__ import annotations

import collections
import hashlib
from pathlib import Path
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_gemma4.grammar import GrammarHelper
from fast_gemma4.speculative import (
    run_decode_rolling,
    run_decode_suffix_mtp_cascade_b1,
)
from fast_shared.suffix_drafter import SessionSuffixTree

from test_suffix_mtp_cascade_cpu import _make_tiny_llg_tokenizer


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(23)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _sha_tokens(toks: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in toks).encode("ascii")).hexdigest()


class MultiSlotMockGemma4Model:
    """Multi-slot CPU mock of `FastGemma4Model` verifying per-slot SWA/Full KV isolation, Early14, and `seed_h` provenance."""

    def __init__(
        self,
        vocab_size: int,
        predict_fn: Callable[[list[int], bool], tuple[int, dict[int, float] | None]],
        *,
        window_size: int = 16,
        hidden_dim: int = 8,
        enable_moe: bool = False,
        v_only_layers: bool = False,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.new_to_old = np.arange(self.vocab_size, dtype=np.int32)
        self.old_to_new = np.arange(self.vocab_size, dtype=np.int32)
        self.window_size = int(window_size)
        self.enable_moe = bool(enable_moe)
        self.kv_i8 = False
        self.hidden_size = int(hidden_dim)
        self.v_only_layers = bool(v_only_layers)
        self._predict_fn = predict_fn
        self._row_table: dict[int, tuple[dict[int, float], list[int]]] = {}
        self._next_tag = 1
        self.l1_calls = 0
        self.verify_calls = 0
        self.early14_calls = 0
        self.swa_corruption_events = 0
        self.swa_layers = [0]
        self.full_layers = [1]

    def prefill_prefix(self, sys_ids: Sequence[int]) -> dict[str, Any]:
        return {"l_sys": len(sys_ids), "sys_toks": [int(t) for t in sys_ids]}

    def make_slot_cache(
        self,
        prefix_kv: dict[str, Any] | None = None,
        *,
        batch_size: int = 1,
        doc_cap_full: int = 512,
        swa_ring_cap: int = 32,
        kv_i8: bool | None = False,
        drain_slack: int = 16,
        kv_sketch_k: int | None = None,
        kv_sketch_min_seq_len: int | None = None,
    ) -> dict[str, Any]:
        _ = kv_i8, kv_sketch_k, kv_sketch_min_seq_len
        b = int(batch_size)
        eff_lsys = int(prefix_kv["l_sys"]) if isinstance(prefix_kv, dict) and "l_sys" in prefix_kv else 0
        sys_toks = list(prefix_kv.get("sys_toks", [])) if isinstance(prefix_kv, dict) else []
        return {
            "batch_size": b,
            "l_sys": eff_lsys,
            "sys_toks": sys_toks,
            "swa_cap": int(swa_ring_cap),
            "full_cap": int(doc_cap_full) + int(drain_slack),
            "drain_slack": int(drain_slack),
            "swa_ring": [[None] * int(swa_ring_cap) for _ in range(b)],
            "full_kv": [[None] * (int(doc_cap_full) + int(drain_slack)) for _ in range(b)],
            "layers": [
                {"cap": int(swa_ring_cap), "ring": True, "v_only": False},
                {"cap": int(doc_cap_full) + int(drain_slack), "ring": False, "v_only": self.v_only_layers},
            ],
        }

    def _scatter(self, cache: dict[str, Any], slot: int, logical_pos: int, tok_id: int) -> None:
        priv = logical_pos - int(cache["l_sys"])
        if priv < 0:
            return
        cache["full_kv"][slot][priv] = (logical_pos, int(tok_id))
        cache["swa_ring"][slot][priv & (int(cache["swa_cap"]) - 1)] = (logical_pos, int(tok_id))

    def _reconstruct_and_check_swa(self, cache: dict[str, Any], slot: int, q_pos: int) -> tuple[list[int], bool]:
        l_sys = int(cache["l_sys"])
        win = self.window_size
        t_lo = max(l_sys, q_pos - win + 1)
        corrupted = False
        for pos in range(t_lo, q_pos + 1):
            entry = cache["swa_ring"][slot][(pos - l_sys) & (int(cache["swa_cap"]) - 1)]
            if entry is None or entry[0] != pos:
                corrupted = True
                self.swa_corruption_events += 1
        prefix: list[int] = list(cache.get("sys_toks", []))
        for pos in range(l_sys, q_pos + 1):
            fe = cache["full_kv"][slot][pos - l_sys]
            assert fe is not None and fe[0] == pos, f"slot={slot} pos={pos} missing in full_kv"
            prefix.append(int(fe[1]))
        return prefix, corrupted

    def _encode_tag_vec(self, tag: int) -> np.ndarray:
        v = np.zeros((self.hidden_size,), dtype=np.float32)
        v[0] = float(tag & 0x7F)
        v[1] = float((tag >> 7) & 0x7F)
        v[2] = float((tag >> 14) & 0x7F)
        return v

    def decode_tag_vec(self, x_1d: mx.array) -> int:
        arr = np.asarray(x_1d.reshape(-1).astype(mx.float32))
        return int(round(float(arr[0]))) | (int(round(float(arr[1]))) << 7) | (int(round(float(arr[2]))) << 14)

    def prefix_for_hidden(self, x_1d: mx.array) -> list[int]:
        tag = self.decode_tag_vec(x_1d)
        return list(self._row_table[tag][1])

    def _make_row_state(self, prefix: list[int], corrupted: bool) -> tuple[int, np.ndarray]:
        pred_tok, custom_lg = self._predict_fn(prefix, corrupted)
        tag = self._next_tag
        self._next_tag += 1
        scores = dict(custom_lg) if custom_lg is not None else {int(pred_tok): 10.0}
        self._row_table[tag] = (scores, list(prefix))
        return int(pred_tok), self._encode_tag_vec(tag)

    def _apply_lm_head(self, x_3d: mx.array, apply_softcap: bool = True) -> mx.array:
        _ = apply_softcap
        b, t, _ = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
        out = np.full((b, t, self.vocab_size), -50.0, dtype=np.float32)
        for bi in range(b):
            for ti in range(t):
                tag = self.decode_tag_vec(x_3d[bi, ti])
                scores, _ = self._row_table[tag]
                for tid, val in scores.items():
                    if 0 <= int(tid) < self.vocab_size:
                        out[bi, ti, int(tid)] = float(val)
        return mx.array(out, dtype=mx.bfloat16)

    def prefill_slots_lazy_lg(
        self,
        sufs_w: Sequence[Sequence[int]],
        slot_ids: Sequence[int],
        cache: dict[str, Any],
        *,
        group_size: int = 8,
        return_logits: bool = False,
        async_eval: bool = False,
        collect_telemetry: bool = False,
        valid_mask_u32: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, list[int]]:
        _ = group_size, async_eval, collect_telemetry, valid_mask_u32
        l_sys = int(cache["l_sys"])
        k = len(slot_ids)
        vecs = np.zeros((k, 1, self.hidden_size), dtype=np.float32)
        ams = np.zeros((k,), dtype=np.int32)
        next_offs: list[int] = []
        for r, s in enumerate(slot_ids):
            prompt_ids = [int(t) for t in sufs_w[r]]
            for idx, tid in enumerate(prompt_ids):
                self._scatter(cache, int(s), l_sys + idx, tid)
            q_pos = l_sys + len(prompt_ids) - 1
            prefix, corrupted = self._reconstruct_and_check_swa(cache, int(s), q_pos)
            pred_tok, vec = self._make_row_state(prefix, corrupted)
            vecs[r, 0] = vec
            ams[r] = pred_tok
            next_offs.append(l_sys + len(prompt_ids))
        x_mx = mx.array(vecs, dtype=mx.bfloat16)
        cache["_last_x_in"] = x_mx
        am_mx = mx.array(ams, dtype=mx.int32)
        if return_logits:
            return self._apply_lm_head(x_mx), am_mx, next_offs
        return x_mx, am_mx, next_offs

    def forward_early14_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array,
        *,
        exact: bool = True,
    ) -> None:
        _ = exact
        self.early14_calls += 1
        b, lq = int(toks.shape[0]), int(toks.shape[1])
        offs = [int(v) for v in off_cur.tolist()]
        slots = [int(v) for v in slot_idx.tolist()]
        tok_mat = toks.tolist()
        for r in range(b):
            for j in range(lq):
                self._scatter(cache, slots[r], offs[r] + j, int(tok_mat[r][j]))

    def forward_decode_step_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array,
        *,
        n_keep: int = 1,
        return_logits: bool = False,
        collect_telemetry: bool = False,
        valid_mask_u32: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        _ = collect_telemetry, valid_mask_u32
        self.l1_calls += 1
        b = int(toks.shape[0])
        offs = [int(v) for v in off_cur.tolist()]
        slots = [int(v) for v in slot_idx.tolist()]
        tok_mat = toks.tolist()
        for r in range(b):
            self._scatter(cache, slots[r], offs[r], int(tok_mat[r][0]))
        vecs = np.zeros((n_keep, 1, self.hidden_size), dtype=np.float32)
        ams = np.zeros((n_keep,), dtype=np.int32)
        for r in range(n_keep):
            prefix, corrupted = self._reconstruct_and_check_swa(cache, slots[r], offs[r])
            pred_tok, vec = self._make_row_state(prefix, corrupted)
            vecs[r, 0] = vec
            ams[r] = pred_tok
        x_mx = mx.array(vecs, dtype=mx.bfloat16)
        cache["_last_x_in"] = x_mx
        am_mx = mx.array(ams, dtype=mx.int32)
        if return_logits:
            return self._apply_lm_head(x_mx), am_mx
        return x_mx, am_mx

    def forward_verify_mtp_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array | None = None,
        *,
        return_logits: bool = False,
        keep_from_col: int = 0,
    ) -> tuple[mx.array, mx.array]:
        self.verify_calls += 1
        s = int(slot_idx[0].item()) if slot_idx is not None else 0
        base = int(off_cur[0].item())
        seq = [int(t) for t in toks[0].tolist()]
        k_len = len(seq)
        for j, tid in enumerate(seq):
            self._scatter(cache, s, base + j, tid)
        vecs = np.zeros((1, k_len - keep_from_col, self.hidden_size), dtype=np.float32)
        ams = np.zeros((1, k_len - keep_from_col), dtype=np.int32)
        for out_i, j in enumerate(range(keep_from_col, k_len)):
            prefix, corrupted = self._reconstruct_and_check_swa(cache, s, base + j)
            pred_tok, vec = self._make_row_state(prefix, corrupted)
            vecs[0, out_i] = vec
            ams[0, out_i] = pred_tok
        x_mx = mx.array(vecs, dtype=mx.bfloat16)
        cache["_last_x_in"] = x_mx
        am_mx = mx.array(ams, dtype=mx.int32)
        if return_logits:
            return self._apply_lm_head(x_mx), am_mx
        return x_mx, am_mx


class _MultiSlotMockMtpDrafter:
    """Stateless mock verifying exact `slot_idx`, `off_cur`, and `seed_h` provenance during multi-slot handoff."""

    def __init__(
        self,
        target_model: MultiSlotMockGemma4Model,
        *,
        mismatch_every: int = 0,
    ) -> None:
        self.target = target_model
        self.vocab_size = target_model.vocab_size
        self.mismatch_every = int(mismatch_every)
        self.calls = 0
        self.seen_slot_ids: list[int] = []

    def draft_k(
        self,
        anchor_tokens: mx.array,
        seed_hidden: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        self.calls += 1
        sid = int(slot_idx[0].item()) if slot_idx is not None else 0
        self.seen_slot_ids.append(sid)
        # Verify seed_hidden provenance matches exact prefix up to off_cur - 1!
        prev_prefix = self.target.prefix_for_hidden(seed_hidden[0])
        assert len(prev_prefix) == int(off_cur[0].item()), (
            f"seed_h len {len(prev_prefix)} != off_cur {int(off_cur[0].item())}"
        )
        cur = list(prev_prefix) + [int(anchor_tokens[0, 0].item())]
        out: list[int] = []
        for step_j in range(int(k)):
            pred, _ = self.target._predict_fn(cur, False)
            if self.mismatch_every > 0 and ((self.calls + step_j) % self.mismatch_every == 0):
                pred = (pred + 7) % max(2, self.vocab_size - 4)
            out.append(int(pred))
            cur.append(int(pred))
        return mx.array([out], dtype=mx.int32)

    def draft_k_candidates(
        self,
        anchor_tokens: mx.array,
        seed_hidden: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        top_m: int = 16,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        top1 = self.draft_k(anchor_tokens, seed_hidden, cache, off_cur, k, slot_idx=slot_idx)
        dr = [int(t) for t in top1[0].tolist()]
        cands = np.zeros((1, int(k), max(1, int(top_m))), dtype=np.int32)
        for j, t in enumerate(dr):
            cands[0, j, 0] = t
            for m in range(1, max(1, int(top_m))):
                cands[0, j, m] = (t + m) % self.vocab_size
        return mx.array(cands, dtype=mx.int32)


def test_cascade_b1_inplace_multi_slot_continuation_and_bounds() -> None:
    """Verify opt-in in-place continuation at `slot_id=2` in a `B=4` cache with zero sibling contamination."""
    eos = 0
    seq_target = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, eos]

    def _predict(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        gen_len = max(0, len(prefix) - 4)
        if gen_len < len(seq_target):
            return seq_target[gen_len], None
        return eos, None

    model = MultiSlotMockGemma4Model(64, _predict, window_size=16)
    pkv = model.prefill_prefix([1, 2])
    cache = model.make_slot_cache(pkv, batch_size=4, doc_cap_full=64, swa_ring_cap=32)

    # Default call on multi-slot cache MUST still fail closed
    with pytest.raises(ValueError, match="batch_size==1"):
        run_decode_suffix_mtp_cascade_b1(
            model,
            frozenset({eos}),
            None,
            mx.zeros((1, 1, 8), dtype=mx.bfloat16),
            mx.array([11], dtype=mx.int32),
            mx.array([4], dtype=mx.int32),
            cache,
            [1, 2, 3, 4],
        )

    # Out-of-bounds slot_id MUST raise ValueError
    with pytest.raises(ValueError, match="slot_id"):
        run_decode_suffix_mtp_cascade_b1(
            model,
            frozenset({eos}),
            None,
            None,  # type: ignore[arg-type]
            None,
            mx.array([4], dtype=mx.int32),
            cache,
            [1, 2, 3, 4],
            slot_id=4,
            initial_pending_tok=11,
            allow_multi_slot_cache=True,
        )

    # Poison sibling slots 0, 1, 3 and prefill slot 2
    for bad_s in (0, 1, 3):
        cache["full_kv"][bad_s][0] = (-999, -999)
        cache["swa_ring"][bad_s][0] = (-999, -999)

    x0, am0, offs = model.prefill_slots_lazy_lg([[3, 4]], [2], cache)
    mx.eval(x0, am0)
    assert int(am0[0].item()) == 11
    mtp_dr = _MultiSlotMockMtpDrafter(model, mismatch_every=4)
    res = run_decode_suffix_mtp_cascade_b1(
        model,
        frozenset({eos}),
        None,
        x0,
        None,
        mx.array([offs[0]], dtype=mx.int32),
        cache,
        [1, 2, 3, 4],
        mtp_drafter=mtp_dr,
        max_tokens=32,
        slot_id=2,
        initial_gen_toks=[11],
        initial_pending_tok=11,
        allow_multi_slot_cache=True,
    )
    assert res["gen_toks"][0] == seq_target[:-1]
    assert mtp_dr.calls >= 1
    assert all(s == 2 for s in mtp_dr.seen_slot_ids)
    assert model.swa_corruption_events == 0
    # Sibling slots 0, 1, 3 must remain completely untouched
    for bad_s in (0, 1, 3):
        assert cache["full_kv"][bad_s][0] == (-999, -999)
        assert cache["swa_ring"][bad_s][0] == (-999, -999)


def test_rolling_b1_straggler_handoff_parity_and_swa_wrap(tmp_path: Path) -> None:
    """Verify `run_decode_rolling` in-place B=1 straggler handoff achieves 100% SHA-256 parity across prose, grammar, and SWA wrap."""
    tok = _make_tiny_llg_tokenizer(tmp_path)
    eos = tok.eos_token_id

    # 3 short docs (finish at 3 tokens) + 1 long straggler (44 tokens, triggers SWA wrap on window_size=16!)
    # Prompt marker token distinguishes docs: doc 0..2 start with 101..103, doc 3 (straggler) starts with 104
    straggler_cycle = [30, 31, 32, 33, 34, 35, 36, 37]

    def _predict_prose(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        doc_tag = prefix[2]  # after 2-tok sys prefix
        gen_len = max(0, len(prefix) - 10)
        if doc_tag < 104:
            if gen_len >= 3:
                return eos, None
            return 40 + (doc_tag - 101) * 3 + gen_len, None
        # Long straggler with repeating pattern for both suffix & MTP hits!
        if gen_len >= 44:
            return eos, None
        return straggler_cycle[gen_len % len(straggler_cycle)], None

    sufs = [
        [101, 10, 11, 12, 13, 14, 15, 16],
        [102, 10, 11, 12, 13, 14, 15, 16],
        [103, 10, 11, 12, 13, 14, 15, 16],
        [104, 30, 31, 32, 33, 34, 35, 36],
    ]

    # 1. Default raised SWA ring (tail_ff_max_b=24 -> swa_ring_cap=32 >= 16+7)
    m_base = MultiSlotMockGemma4Model(tok.vocab_size, _predict_prose, window_size=16)
    pkv_b = m_base.prefill_prefix([1, 2])
    base_res = run_decode_rolling(
        m_base,
        frozenset({eos}),
        None,
        pkv_b,
        sufs,
        max_tokens=64,
        b_slots=3,
        swa_ring_cap=32,
        temperature=0.0,
        repeat_4gram_breaker=True,
        decode_fn=tok.decode,
        b1_mtp_handoff=False,
    )
    assert base_res["b1_handoffs"] == 0

    m_ho = MultiSlotMockGemma4Model(tok.vocab_size, _predict_prose, window_size=16)
    pkv_h = m_ho.prefill_prefix([1, 2])
    mtp_dr = _MultiSlotMockMtpDrafter(m_ho, mismatch_every=5)
    suf_dr = SessionSuffixTree(adaptive_gate=True)
    ho_res = run_decode_rolling(
        m_ho,
        frozenset({eos}),
        None,
        pkv_h,
        sufs,
        max_tokens=64,
        b_slots=3,
        swa_ring_cap=32,
        temperature=0.0,
        repeat_4gram_breaker=True,
        decode_fn=tok.decode,
        mtp_drafter=mtp_dr,
        suffix_drafter=suf_dr,
        b1_mtp_handoff=True,
    )
    assert ho_res["b1_handoffs"] == 1
    assert ho_res["b1_mtp_handoffs"] == 1
    assert ho_res["b1_suffix_handoffs"] == 1
    assert ho_res["used_speculative"] is True
    assert ho_res["llm_steps"] < base_res["llm_steps"]
    assert m_ho.swa_corruption_events == 0
    for d in range(len(sufs)):
        assert _sha_tokens(ho_res["gen_toks"][d]) == _sha_tokens(base_res["gen_toks"][d])

    # 2. Tight SWA ring (tail_ff_max_b=0, swa_ring_cap=16 == window_size): `_safe_extra_k` MUST prevent wrap corruption!
    m_tight = MultiSlotMockGemma4Model(tok.vocab_size, _predict_prose, window_size=16)
    pkv_t = m_tight.prefill_prefix([1, 2])
    tight_res = run_decode_rolling(
        m_tight,
        frozenset({eos}),
        None,
        pkv_t,
        sufs,
        max_tokens=64,
        b_slots=3,
        swa_ring_cap=16,
        tail_ff_max_b=0,
        temperature=0.0,
        repeat_4gram_breaker=True,
        decode_fn=tok.decode,
        mtp_drafter=_MultiSlotMockMtpDrafter(m_tight),
        suffix_drafter=SessionSuffixTree(adaptive_gate=True),
        b1_mtp_handoff=True,
    )
    assert m_tight.swa_corruption_events == 0
    for d in range(len(sufs)):
        assert _sha_tokens(tight_res["gen_toks"][d]) == _sha_tokens(base_res["gen_toks"][d])


def test_rolling_b1_handoff_constrained_grammar_and_guards(tmp_path: Path) -> None:
    """Verify constrained `llguidance` JSON grammar handoff (including post-Early14 `seed_h=None` recovery) + negative guards."""
    tok = _make_tiny_llg_tokenizer(tmp_path)
    eos = tok.eos_token_id
    short_schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    long_schema = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["alpha", "beta"]},
            "long_forced_transition_field_name": {"type": "string", "enum": ["first_value_long", "second_value"]},
            "done": {"type": "boolean"},
        },
        "required": ["kind", "long_forced_transition_field_name", "done"],
        "additionalProperties": False,
    }
    g_short = GrammarHelper(tok, short_schema)
    g_long = GrammarHelper(tok, long_schema)

    t_true = tok.encode("true")[0]
    t_alpha = tok.encode("alpha")[0]
    t_first = tok.encode("first")[0]

    def _predict_json(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        return t_alpha, {t_alpha: 9.0, t_first: 8.0, t_true: 7.0}

    sufs = [[10, 11, 12], [13, 14, 15], [16, 17, 18]]
    per_doc_g = [g_short, g_short, g_long]

    m_base = MultiSlotMockGemma4Model(tok.vocab_size, _predict_json, window_size=32)
    base_res = run_decode_rolling(
        m_base,
        frozenset({eos}),
        None,
        m_base.prefill_prefix([1, 2]),
        sufs,
        max_tokens=128,
        b_slots=3,
        swa_ring_cap=64,
        per_doc_grammars=per_doc_g,
        temperature=0.0,
        b1_mtp_handoff=False,
    )

    m_ho = MultiSlotMockGemma4Model(tok.vocab_size, _predict_json, window_size=32)
    ho_res = run_decode_rolling(
        m_ho,
        frozenset({eos}),
        None,
        m_ho.prefill_prefix([1, 2]),
        sufs,
        max_tokens=128,
        b_slots=3,
        swa_ring_cap=64,
        per_doc_grammars=per_doc_g,
        temperature=0.0,
        mtp_drafter=_MultiSlotMockMtpDrafter(m_ho, mismatch_every=3),
        suffix_drafter=SessionSuffixTree(adaptive_gate=True),
        b1_mtp_handoff=True,
    )
    assert ho_res["b1_handoffs"] == 1
    assert ho_res["valid_schemas"] == [True, True, True]
    for d in range(3):
        assert _sha_tokens(ho_res["gen_toks"][d]) == _sha_tokens(base_res["gen_toks"][d])

    # Negative guards: MoE model, temperature > 0, and v_only layers (disables MTP while keeping suffix safe)
    m_moe = MultiSlotMockGemma4Model(tok.vocab_size, _predict_json, window_size=32, enable_moe=True)
    moe_res = run_decode_rolling(
        m_moe,
        frozenset({eos}),
        None,
        m_moe.prefill_prefix([1, 2]),
        sufs,
        max_tokens=128,
        b_slots=3,
        swa_ring_cap=64,
        per_doc_grammars=per_doc_g,
        temperature=0.0,
        mtp_drafter=_MultiSlotMockMtpDrafter(m_moe),
        suffix_drafter=SessionSuffixTree(adaptive_gate=True),
        b1_mtp_handoff=True,
    )
    assert moe_res["b1_handoffs"] == 0

    m_vonly = MultiSlotMockGemma4Model(tok.vocab_size, _predict_json, window_size=32, v_only_layers=True)
    vonly_mtp = _MultiSlotMockMtpDrafter(m_vonly)
    vonly_res = run_decode_rolling(
        m_vonly,
        frozenset({eos}),
        None,
        m_vonly.prefill_prefix([1, 2]),
        sufs,
        max_tokens=128,
        b_slots=3,
        swa_ring_cap=64,
        per_doc_grammars=per_doc_g,
        temperature=0.0,
        mtp_drafter=vonly_mtp,
        suffix_drafter=SessionSuffixTree(adaptive_gate=True),
        b1_mtp_handoff=True,
    )
    assert vonly_res["b1_handoffs"] == 1
    assert vonly_res["b1_mtp_handoffs"] == 0
    assert vonly_mtp.calls == 0
    for d in range(3):
        assert _sha_tokens(vonly_res["gen_toks"][d]) == _sha_tokens(base_res["gen_toks"][d])


def test_gemma4_engine_run_rolling_wires_handoff_and_respects_moe_guard(tmp_path: Path) -> None:
    """Verify `FastGemma4Engine.run_rolling` wires MTP/suffix handoff on dense models and blocks it on MoE."""
    import threading
    from fast_gemma4.engine import FastGemma4Engine

    tok = _make_tiny_llg_tokenizer(tmp_path)
    eos = tok.eos_token_id

    def _pred(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        doc_tag = prefix[2]
        gen_len = max(0, len(prefix) - 6)
        if doc_tag == 201:
            return (eos, None) if gen_len >= 2 else (50 + gen_len, None)
        return (eos, None) if gen_len >= 12 else (60 + (gen_len % 4), None)

    for is_moe in (False, True):
        m = MultiSlotMockGemma4Model(tok.vocab_size, _pred, window_size=16, enable_moe=is_moe)
        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = m
        eng.tokenizer = tok
        eng._gpu_lock = threading.Lock()
        eng._b1_slot_cache_buf = None
        eng.default_max_b_slots = 16
        eng.mtp_drafter = _MultiSlotMockMtpDrafter(m)
        eng._mtp_drafter_auto = False
        eng._mtp_drafter_auto_attempted = True
        eng._session_drafters = collections.OrderedDict()
        eng._ephemeral_suffix_drafter = None
        eng._session_drafter_max_bytes = 4 << 20
        eng._max_drafter_sessions = 4
        eng.resolve_call_kv_i8 = lambda **_kw: False  # type: ignore[method-assign]
        eng._maybe_get_ane_ring = lambda *_a, **_kw: None  # type: ignore[method-assign]
        eng._effective_ane_ring_variant = lambda: "fp16"  # type: ignore[method-assign]
        eng._loop_decode_fn = lambda: tok.decode  # type: ignore[method-assign]
        eng._engine_apple10_nax = lambda: False  # type: ignore[method-assign]

        out = eng.run_rolling(
            sys_ids=[1, 2],
            suf_ids_list=[[201, 10, 11, 12], [202, 60, 61, 62]],
            max_tokens=32,
            B_slots=2,
            swa_ring_cap=32,
            temperature=0.0,
            cache_prefix=False,
        )
        if is_moe:
            assert out["b1_handoffs"] == 0
            assert out["b1_mtp_handoffs"] == 0
        else:
            assert out["b1_handoffs"] == 1
            assert out["b1_mtp_handoffs"] == 1


def test_lazy_mtp_drafter_fn_only_invoked_on_sole_straggler_handoff(tmp_path: Path) -> None:
    """Verify `mtp_drafter_fn` is NEVER called without a sole straggler, called once when handoff fires, and safe on `None` / `v_only`."""
    import threading
    from fast_gemma4.engine import FastGemma4Engine

    tok = _make_tiny_llg_tokenizer(tmp_path)
    eos = tok.eos_token_id

    # Case 1: matched-length batch -> both docs finish together -> no sole straggler -> resolver called 0 times
    def _pred_matched(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        gen_len = max(0, len(prefix) - 6)
        return (eos, None) if gen_len >= 4 else (50 + gen_len, None)

    m_match = MultiSlotMockGemma4Model(tok.vocab_size, _pred_matched, window_size=16)
    calls_match = 0

    def _resolve_match():
        nonlocal calls_match
        calls_match += 1
        return _MultiSlotMockMtpDrafter(m_match)

    out_match = run_decode_rolling(
        m_match,
        frozenset({eos}),
        None,
        m_match.prefill_prefix([1, 2]),
        [[201, 10, 11, 12], [202, 10, 11, 12]],
        max_tokens=32,
        b_slots=2,
        swa_ring_cap=32,
        temperature=0.0,
        mtp_drafter_fn=_resolve_match,
        suffix_drafter=None,
        b1_mtp_handoff=True,
    )
    assert calls_match == 0
    assert out_match["b1_handoffs"] == 0

    # Case 2: mixed-length batch -> sole straggler triggers handoff -> resolver called exactly once + 100% SHA-256 parity
    def _pred_mixed(prefix: list[int], corrupted: bool) -> tuple[int, dict[int, float] | None]:
        assert not corrupted
        doc_tag = prefix[2]
        gen_len = max(0, len(prefix) - 6)
        if doc_tag == 201:
            return (eos, None) if gen_len >= 2 else (50 + gen_len, None)
        return (eos, None) if gen_len >= 12 else (60 + (gen_len % 4), None)

    sufs_mixed = [[201, 10, 11, 12], [202, 60, 61, 62]]
    m_base = MultiSlotMockGemma4Model(tok.vocab_size, _pred_mixed, window_size=16)
    base_res = run_decode_rolling(
        m_base,
        frozenset({eos}),
        None,
        m_base.prefill_prefix([1, 2]),
        sufs_mixed,
        max_tokens=32,
        b_slots=2,
        swa_ring_cap=32,
        temperature=0.0,
        b1_mtp_handoff=False,
    )

    m_lazy = MultiSlotMockGemma4Model(tok.vocab_size, _pred_mixed, window_size=16)
    calls_lazy = 0

    def _resolve_lazy():
        nonlocal calls_lazy
        calls_lazy += 1
        return _MultiSlotMockMtpDrafter(m_lazy)

    lazy_res = run_decode_rolling(
        m_lazy,
        frozenset({eos}),
        None,
        m_lazy.prefill_prefix([1, 2]),
        sufs_mixed,
        max_tokens=32,
        b_slots=2,
        swa_ring_cap=32,
        temperature=0.0,
        mtp_drafter_fn=_resolve_lazy,
        suffix_drafter=None,
        b1_mtp_handoff=True,
    )
    assert calls_lazy == 1
    assert lazy_res["b1_handoffs"] == 1
    assert lazy_res["b1_mtp_handoffs"] == 1
    for d in range(2):
        assert _sha_tokens(lazy_res["gen_toks"][d]) == _sha_tokens(base_res["gen_toks"][d])

    # Case 3: resolver returns None and suffix_drafter is None -> no token dropped, exact parity, called once
    m_none = MultiSlotMockGemma4Model(tok.vocab_size, _pred_mixed, window_size=16)
    calls_none = 0

    def _resolve_none():
        nonlocal calls_none
        calls_none += 1
        return None

    none_res = run_decode_rolling(
        m_none,
        frozenset({eos}),
        None,
        m_none.prefill_prefix([1, 2]),
        sufs_mixed,
        max_tokens=32,
        b_slots=2,
        swa_ring_cap=32,
        temperature=0.0,
        mtp_drafter_fn=_resolve_none,
        suffix_drafter=None,
        b1_mtp_handoff=True,
    )
    assert calls_none == 1
    assert none_res["b1_handoffs"] == 0
    for d in range(2):
        assert _sha_tokens(none_res["gen_toks"][d]) == _sha_tokens(base_res["gen_toks"][d])

    # Case 4: v_only cache layers -> resolver is never invoked even when sole straggler exists
    m_vo = MultiSlotMockGemma4Model(tok.vocab_size, _pred_mixed, window_size=16, v_only_layers=True)
    calls_vo = 0

    def _resolve_vo():
        nonlocal calls_vo
        calls_vo += 1
        return _MultiSlotMockMtpDrafter(m_vo)

    vo_res = run_decode_rolling(
        m_vo,
        frozenset({eos}),
        None,
        m_vo.prefill_prefix([1, 2]),
        sufs_mixed,
        max_tokens=32,
        b_slots=2,
        swa_ring_cap=32,
        temperature=0.0,
        mtp_drafter_fn=_resolve_vo,
        suffix_drafter=None,
        b1_mtp_handoff=True,
    )
    assert calls_vo == 0
    assert vo_res["b1_handoffs"] == 0
    for d in range(2):
        assert _sha_tokens(vo_res["gen_toks"][d]) == _sha_tokens(base_res["gen_toks"][d])

    # Case 5: FastGemma4Engine.run_rolling respects speculative_mode ("suffix" vs "mtp") and stays lazy on B>=2
    m_eng = MultiSlotMockGemma4Model(tok.vocab_size, _pred_mixed, window_size=16)
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = m_eng
    eng.tokenizer = tok
    eng._gpu_lock = threading.Lock()
    eng._b1_slot_cache_buf = None
    eng.default_max_b_slots = 16
    eng.mtp_drafter = None
    eng._mtp_drafter_auto = True
    eng._mtp_drafter_auto_attempted = False
    eng._session_drafters = collections.OrderedDict()
    eng._ephemeral_suffix_drafter = None
    eng._session_drafter_max_bytes = 4 << 20
    eng._max_drafter_sessions = 4
    eng.resolve_call_kv_i8 = lambda **_kw: False  # type: ignore[method-assign]
    eng._maybe_get_ane_ring = lambda *_a, **_kw: None  # type: ignore[method-assign]
    eng._effective_ane_ring_variant = lambda: "fp16"  # type: ignore[method-assign]
    eng._loop_decode_fn = lambda: tok.decode  # type: ignore[method-assign]
    eng._engine_apple10_nax = lambda: False  # type: ignore[method-assign]
    ensure_calls = 0

    def _spy_ensure(**_kw):
        nonlocal ensure_calls
        ensure_calls += 1
        return _MultiSlotMockMtpDrafter(m_eng)

    eng._maybe_ensure_mtp_drafter = _spy_ensure  # type: ignore[method-assign]

    # speculative_mode="suffix" must never invoke _maybe_ensure_mtp_drafter even with a straggler
    out_suf_only = eng.run_rolling(
        sys_ids=[1, 2],
        suf_ids_list=sufs_mixed,
        max_tokens=32,
        B_slots=2,
        swa_ring_cap=32,
        temperature=0.0,
        cache_prefix=False,
        speculative_mode="suffix",
    )
    assert ensure_calls == 0
    assert out_suf_only["b1_handoffs"] == 1
    assert out_suf_only["b1_mtp_handoffs"] == 0
    assert out_suf_only["b1_suffix_handoffs"] == 1

    # speculative_mode="mtp" calls _maybe_ensure_mtp_drafter lazily once and skips suffix
    out_mtp_only = eng.run_rolling(
        sys_ids=[1, 2],
        suf_ids_list=sufs_mixed,
        max_tokens=32,
        B_slots=2,
        swa_ring_cap=32,
        temperature=0.0,
        cache_prefix=False,
        speculative_mode="mtp",
    )
    assert ensure_calls == 1
    assert out_mtp_only["b1_handoffs"] == 1
    assert out_mtp_only["b1_mtp_handoffs"] == 1
    assert out_mtp_only["b1_suffix_handoffs"] == 0


