"""Pure-CPU tests for `fs-926r` Part B (`fast-qwen3` online survival Dinkelbach + `min_rate=R_mtp`)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import types

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.mtp_breaker import MtpCircuitBreakerConfig
from fast_shared.suffix_drafter import (
    MOE_C_TGT,
    MTP_CONSTRAINED_TOPK16_STEP_DELTA,
    MTP_DEFAULT_STEP_COST_OQ4E,
    OnlineSurvivalTable,
    SessionSuffixTree,
)

from fast_qwen3 import FastQwen3Engine, FastQwen3Model
from fast_qwen3.engine import should_use_session_suffix_b1_qwen
from fast_qwen3.mtp_drafter import (
    DENSE_QWEN3_C_TGT,
    QWEN3_DENSE_MTP_GRAMMAR_STEP_DELTA,
    QWEN3_DENSE_MTP_STEP_COST,
    draft_suffix_candidates_qwen3,
    resolve_qwen3_mtp_step_cost,
    resolve_session_survival_table_qwen3,
)
from fast_qwen3.rolling import (
    Qwen3B1HandoffState,
    continue_qwen3_b1_from_rolling,
    run_qwen3_decode_rolling,
)

from test_fast_qwen3_rolling_cpu import (
    _make_synthetic_qwen3_weights,
    _small_dense_cfg,
)
from test_qwen3_suffix_mtp_cascade_cpu import (
    _ScriptedCascadeTargetModel,
    _ScriptedMtpDrafter,
    _make_byte_tokenizer,
)


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _sha256_ids(ids: list[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in ids).encode("ascii")).hexdigest()


def test_qwen3_step_cost_parameterization_and_b_gt_8_and_small_dense_guards_cpu() -> None:
    """Verify honest dense vs MoE `draft_step_cost` and `B > 8` / `<= 0.8B` hard-OFF guards."""
    m_dense_9b = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=False, num_experts=0, hidden_size=4096, num_hidden_layers=32))
    m_dense_08b = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=False, num_experts=0, hidden_size=1024, num_hidden_layers=24))
    m_moe = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=True, num_experts=128, hidden_size=2048, num_hidden_layers=48))

    # Dense 9B uses live-calibrated 1-layer MTP step cost (0.20) — never inherits Qwen4 oQ4e's 0.15!
    m_dense_4b = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=False, num_experts=0, hidden_size=2560, num_hidden_layers=36))
    m_dense_deep = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=False, num_experts=0, hidden_size=4096, num_hidden_layers=48))
    c_9b = resolve_qwen3_mtp_step_cost(m_dense_9b, is_moe=False, has_grammar=False)
    c_9b_gram = resolve_qwen3_mtp_step_cost(m_dense_9b, is_moe=False, has_grammar=True)
    c_4b = resolve_qwen3_mtp_step_cost(m_dense_4b, is_moe=False, has_grammar=False)
    c_deep = resolve_qwen3_mtp_step_cost(m_dense_deep, is_moe=False, has_grammar=False)
    c_moe = resolve_qwen3_mtp_step_cost(m_moe, is_moe=True, has_grammar=False)
    c_moe_gram = resolve_qwen3_mtp_step_cost(m_moe, is_moe=True, has_grammar=True)
    assert abs(c_9b - QWEN3_DENSE_MTP_STEP_COST) < 1e-6
    assert c_9b != MTP_DEFAULT_STEP_COST_OQ4E
    assert abs((c_9b_gram - c_9b) - QWEN3_DENSE_MTP_GRAMMAR_STEP_DELTA) < 1e-6
    assert abs(c_4b - round(QWEN3_DENSE_MTP_STEP_COST * 1.25, 4)) < 1e-6 and c_4b > c_9b
    assert abs(c_deep - round(QWEN3_DENSE_MTP_STEP_COST * 0.85, 4)) < 1e-6 and c_deep < c_9b
    assert abs(c_moe - MTP_DEFAULT_STEP_COST_OQ4E) < 1e-6
    assert abs((c_moe_gram - c_moe) - MTP_CONSTRAINED_TOPK16_STEP_DELTA) < 1e-6

    # Hard-OFF at B > 8 (B=16) and <= 0.8B dense (hidden_size < 2048)!
    assert should_use_session_suffix_b1_qwen(m_dense_9b, batch_size=16, temperature=0.0, speculative=True, has_native_mtp=True, allow_cascade=True) is False
    assert should_use_session_suffix_b1_qwen(m_dense_08b, batch_size=1, temperature=0.0, speculative=None, has_native_mtp=False, allow_cascade=False) is False


def test_qwen3_draft_suffix_survival_escapes_moe_k3_trap_and_gates_dense_against_mtp_cpu() -> None:
    """`draft_suffix_candidates_qwen3` with `OnlineSurvivalTable` escapes MoE K=3 trap & gates dense against `R_mtp`."""
    prefix = [10, 11, 12, 13, 14, 15, 16, 17]
    tail = [50, 51, 52, 53, 54, 55, 56, 57]
    sd = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=False)
    sd.add_session_tokens(prefix + tail)
    sd.begin_request(prefix)

    tbl = OnlineSurvivalTable(decay=0.995, prior_strength=2.0)
    for _ in range(25):
        tbl.update(match_len=8, top_share=1.0, drafted_k=7, accepted=7)

    # MoE with survival_table escapes K=3 local-max trap up to w=7!
    d_moe, m_moe, ts_moe, y_moe = draft_suffix_candidates_qwen3(
        sd,
        prefix,
        cap_k=7,
        is_moe=True,
        min_match_len=3,
        max_draft_k=7,
        vocab_size=200,
        survival_table=tbl,
        min_rate=1.60,
        cost_curve=MOE_C_TGT,
        return_meta=True,
    )
    assert m_moe >= 8 and ts_moe == 1.0 and y_moe is False
    assert d_moe == tail[:7]

    # Dense weak 3-gram yields cleanly when min_rate=R_mtp is strong (~2.3)!
    sd_w = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=False)
    sd_w.add_session_tokens([20, 21, 22, 70, 71, 72, 73, 74, 75, 76])
    sd_w.begin_request([20, 21, 22])
    tbl_cold = OnlineSurvivalTable()
    d_dense, m_d, ts_d, y_d = draft_suffix_candidates_qwen3(
        sd_w,
        [20, 21, 22],
        cap_k=7,
        is_moe=False,
        min_match_len=3,
        max_draft_k=7,
        vocab_size=200,
        survival_table=tbl_cold,
        min_rate=2.30,
        cost_curve=DENSE_QWEN3_C_TGT,
        return_meta=True,
    )
    assert d_dense == []
    assert m_d == 3 and ts_d == 1.0
    assert y_d is True

    # Dense qh == 0 branch that beats baseline (min_rate=None) keeps full req_k without truncating JSON tails!
    sd_b = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=False)
    sd_b.add_session_tokens([30, 31, 32, 80, 81, 82, 83, 84, 85, 86])
    sd_b.add_session_tokens([30, 31, 32, 90, 91, 92, 93, 94, 95, 96])
    sd_b.begin_request([30, 31, 32])
    d_keep, m_k, ts_k, y_k = draft_suffix_candidates_qwen3(
        sd_b,
        [30, 31, 32],
        cap_k=7,
        is_moe=False,
        min_match_len=3,
        max_draft_k=7,
        vocab_size=200,
        survival_table=OnlineSurvivalTable(),
        min_rate=None,
        cost_curve=DENSE_QWEN3_C_TGT,
        return_meta=True,
    )
    assert m_k == 3 and ts_k < 0.75 and y_k is False
    assert len(d_keep) == 7

    # Legacy is_moe (survival_table=None) adapts Sequence / 1D ndarray cost_curve cleanly & rejects bools!
    sd_seq = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=False)
    sd_seq.add_session_tokens([10, 11, 12, 13, 50, 51, 52])
    sd_seq.begin_request([10, 11, 12, 13])
    # Steep tuple curve where w=1 costs 5.0 -> legacy Dinkelbach must return [] (proving curve wasn't ignored!)
    d_steep = draft_suffix_candidates_qwen3(
        sd_seq,
        [10, 11, 12, 13],
        cap_k=3,
        is_moe=True,
        min_match_len=3,
        max_draft_k=3,
        vocab_size=200,
        survival_table=None,
        cost_curve=(1.0, 5.0, 10.0, 20.0),
    )
    assert d_steep == []
    d_flat = draft_suffix_candidates_qwen3(
        sd_seq,
        [10, 11, 12, 13],
        cap_k=3,
        is_moe=True,
        min_match_len=3,
        max_draft_k=3,
        vocab_size=200,
        survival_table=None,
        cost_curve=np.array([1.0, 1.01, 1.02, 1.03], dtype=np.float32),
    )
    assert d_flat == [50, 51, 52]
    with pytest.raises(ValueError, match="bool"):
        draft_suffix_candidates_qwen3(
            sd_seq,
            [10, 11, 12, 13],
            cap_k=3,
            is_moe=True,
            min_match_len=3,
            max_draft_k=3,
            vocab_size=200,
            survival_table=None,
            cost_curve=[1.0, True, 1.2, 1.3],  # type: ignore[list-item]
        )


def test_qwen3_engine_e2e_survival_yield_and_session_update_parity_cpu(tmp_path: Path) -> None:
    """E2E `FastQwen3Engine`: strong dense MTP suppresses decoy 3-grams; verbatim `m >= 8` fires at w=7 & updates table."""
    tok = _make_byte_tokenizer(tmp_path)
    eos = tok.eos_token_id
    safe = [t for t in range(10, 180) if t != eos]

    # Part A: Strong MTP warms up on novel prose (step 0 emits prose[0], 4 full k=3 MTP rounds
    # emit prose[1..16] -> lands right on root prose[16] with suffix prose[14:17]).
    prose = safe[0:17]
    decoy_trig = prose[-3:]
    rest = safe[30:44]
    sched_a = prose + rest + [eos]
    prompt_text = "analyze"
    prompt_len = len(tok.encode_chat(prompt_text, enable_thinking=False))

    tgt_a = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_a, hidden_size=4096)

    def _perfect_mtp_a(pos: int, _tid: int) -> int:
        # MTP cache was seeded with tail_n = prompt_len - 1 tokens, so decode anchor starts at
        # pos == prompt_len - 1 and must predict sched_a[1] (gi = pos - prompt_len + 2).
        gi = pos - prompt_len + 2
        return sched_a[gi] if 0 <= gi < len(sched_a) else eos

    mtp_a = _ScriptedMtpDrafter(_perfect_mtp_a)
    with FastQwen3Engine(model=tgt_a, tokenizer=tok, mtp_drafter=mtp_a, warmup=False, prefix_cache_mb=0) as eng_a:
        base_a = eng_a.generate_batch([prompt_text], max_tokens=64, temperature=0.0, speculative=False)
        tgt_a.seen_exact_orders.clear()
        sd_a = eng_a.get_or_create_session_drafter("s-yield")
        sd_a.add_session_tokens(decoy_trig + [safe[100], safe[101], safe[102], safe[103]])
        casc_a = eng_a.generate_batch(
            [prompt_text],
            max_tokens=64,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="s-yield",
        )
        assert _sha256_ids(casc_a.items[0].token_ids) == _sha256_ids(base_a.items[0].token_ids)
        assert casc_a.stats["suffix_survival_state_bytes"] == 784
        assert casc_a.stats["mtp_rounds"] >= 3
        assert casc_a.stats["suffix_yielded_to_mtp"] >= 1
        assert casc_a.stats["suffix_rounds"] == 0
        # exact_gdn_order(True) preserved on dense B=1!
        assert all(ex is True for _s, ex in tgt_a.seen_exact_orders)

    # Part B: Verbatim m >= 8 block beats strong MTP, runs w <= 7, and updates right-censored table!
    ver_block = safe[60:104]  # 44 verbatim tokens
    sched_b = prose + ver_block + [eos]
    tgt_b = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_b, hidden_size=4096)
    mtp_b = _ScriptedMtpDrafter(
        lambda pos, _tid: sched_b[pos - prompt_len + 2] if 0 <= pos - prompt_len + 2 < len(sched_b) else eos
    )
    with FastQwen3Engine(model=tgt_b, tokenizer=tok, mtp_drafter=mtp_b, warmup=False, prefix_cache_mb=0) as eng_b:
        base_b = eng_b.generate_batch([prompt_text], max_tokens=80, temperature=0.0, speculative=False)
        sd_b = eng_b.get_or_create_session_drafter("s-verb")
        sd_b.add_session_tokens(prose[-8:] + ver_block)
        casc_b = eng_b.generate_batch(
            [prompt_text],
            max_tokens=80,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="s-verb",
        )
        assert _sha256_ids(casc_b.items[0].token_ids) == _sha256_ids(base_b.items[0].token_ids)
        assert casc_b.stats["suffix_rounds"] >= 3
        assert casc_b.stats["max_suffix_lq_observed"] == 8  # w=7 + 1 root!
        tbl_b = sd_b.survival_table
        assert isinstance(tbl_b, OnlineSurvivalTable)
        assert not hasattr(sd_b, "_fs926r_survival_table")
        assert not hasattr(sd_b, "_fs926r_survival_gen")
        base_off = (6 * 2 + 1) * (7 * 2)  # m>=8, qh=1
        assert tbl_b._buf[base_off] >= 3.0
        assert tbl_b._buf[base_off + 1] >= 3.0


def test_qwen3_session_survival_table_isolation_and_reset_with_longer_doc_cpu() -> None:
    """Verify ephemeral isolation (`preserve_session=False`), native `SessionSuffixTree` reset, and duck-typed mock fallback."""
    sd = SessionSuffixTree(max_bytes=128 * 1024, min_ngram=3)
    sd.add_session_tokens([1, 2, 3, 4, 5])

    # Ephemeral (`preserve_session=False`) returns fresh isolated tables without attaching to `sd`.
    t_eph1 = resolve_session_survival_table_qwen3(sd, preserve_session=False)
    t_eph2 = resolve_session_survival_table_qwen3(sd, preserve_session=False)
    assert isinstance(t_eph1, OnlineSurvivalTable) and isinstance(t_eph2, OnlineSurvivalTable)
    assert t_eph1 is not t_eph2
    assert sd.survival_table is None
    assert not hasattr(sd, "_fs926r_survival_table")

    # Persistent (`preserve_session=True`) delegates to `sd.get_or_create_survival_table()` & reuses until `reset_session()`.
    t_sess = resolve_session_survival_table_qwen3(sd, preserve_session=True)
    assert isinstance(t_sess, OnlineSurvivalTable)
    assert sd.survival_table is t_sess
    assert not hasattr(sd, "_fs926r_survival_table")
    assert not hasattr(sd, "_fs926r_survival_gen")
    t_sess.update(match_len=8, top_share=1.0, drafted_k=4, accepted=4)
    off = (6 * 2 + 1) * (7 * 2)
    assert t_sess._buf[off] > 0.0
    assert resolve_session_survival_table_qwen3(sd, preserve_session=True) is t_sess
    assert t_sess._buf[off] > 0.0

    # `reset_session()` followed by a LONGER doc (`cur_streamed > prev_streamed`) auto-resets native table!
    prev_streamed = sd.total_tokens_streamed
    sd.reset_session()
    sd.add_session_tokens(list(range(10, 80)))
    assert sd.total_tokens_streamed > prev_streamed
    t_after = resolve_session_survival_table_qwen3(sd, preserve_session=True)
    assert t_after is t_sess
    assert t_after._buf[off] == 0.0 and t_after._buf[off + 1] == 0.0

    # Duck-typed mock drafter lacking `get_or_create_survival_table` AND `MagicMock` drafter fall back cleanly!
    from unittest.mock import MagicMock

    class _MinimalMockDrafter:
        __slots__ = ()

    mock_dr = _MinimalMockDrafter()
    t_mock = resolve_session_survival_table_qwen3(mock_dr, preserve_session=True)  # type: ignore[arg-type]
    assert isinstance(t_mock, OnlineSurvivalTable)
    assert t_mock.state_bytes() == 784

    magic_dr = MagicMock()
    t_magic = resolve_session_survival_table_qwen3(magic_dr, preserve_session=True)  # type: ignore[arg-type]
    assert isinstance(t_magic, OnlineSurvivalTable)
    assert not isinstance(t_magic, MagicMock)
    assert t_magic.state_bytes() == 784

    assert resolve_session_survival_table_qwen3(None, preserve_session=True) is None
    explicit = OnlineSurvivalTable(decay=0.95)
    assert resolve_session_survival_table_qwen3(sd, preserve_session=False, explicit_table=explicit) is explicit


def test_qwen3_hysteresis_k0_gt_1_never_downgrades_suffix_to_k0_cpu(tmp_path: Path) -> None:
    """With `cascade_hysteresis_k0=2`, a suffix hit immediately after a suffix round is NOT yielded into `k0`."""
    tok = _make_byte_tokenizer(tmp_path)
    eos = tok.eos_token_id
    safe = [t for t in range(10, 190) if t != eos]

    # Warm MTP for 4 rounds (prose[0..16]), then fire 1 strong verbatim suffix round (m=8, 7 drafts -> 8 tokens),
    # landing right on a 3-gram decoy match where `consec_suffix_misses == 0` and `(0 + 1) < hysteresis_k0 (2)`.
    # Without the P1-2 fix, `min_rate=R_mtp` would yield the 3-gram only for `choose_route` to downgrade it to `k0`!
    prose = safe[0:17]
    ver_round = safe[40:48]  # 1 suffix round: anchor=prose[-1]? Wait: after prose[16], root is ver_round[0]
    decoy_tail = safe[60:67]  # 7 tokens matching decoy 3-gram
    sched = prose + ver_round + decoy_tail + safe[80:90] + [eos]
    prompt_text = "hyst"
    prompt_len = len(tok.encode_chat(prompt_text, enable_thinking=False))

    tgt = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched, hidden_size=4096)
    mtp = _ScriptedMtpDrafter(
        lambda pos, _tid: sched[pos - prompt_len + 2] if 0 <= pos - prompt_len + 2 < len(sched) else eos
    )
    with FastQwen3Engine(model=tgt, tokenizer=tok, mtp_drafter=mtp, warmup=False, prefix_cache_mb=0) as eng:
        base = eng.generate_batch([prompt_text], max_tokens=80, temperature=0.0, speculative=False)
        sd = eng.get_or_create_session_drafter("s-hyst")
        # 1) Verbatim m>=8 block right after prose[-8:] -> fires 1 suffix round (sets consec_suffix_misses = 0)
        sd.add_session_tokens(prose[-8:] + ver_round)
        # 2) Weak 3-gram match right at the end of `ver_round` (ver_round[-3:] + decoy_tail):
        #    beats baseline k0 (rate > 1.0) even though cold 3-gram < R_mtp (~2.4).
        sd.add_session_tokens(ver_round[-3:] + decoy_tail)

        res = eng.generate_batch(
            [prompt_text],
            max_tokens=80,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="s-hyst",
            cascade_hysteresis_k0=2,
        )
        assert _sha256_ids(res.items[0].token_ids) == _sha256_ids(base.items[0].token_ids)
        assert res.stats["mtp_rounds"] >= 3
        # Both the verbatim suffix round AND the immediately following 3-gram round fire as suffix (no yield->k0 downgrade!)
        assert res.stats["suffix_rounds"] >= 2
        assert res.stats["suffix_yielded_to_mtp"] == 0


def test_qwen3_yield_telemetry_atomic_on_exception_and_grammar_k0_fallthrough_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`suffix_yielded_to_mtp` stays 0 on mid-MTP `BaseException` and on grammar `fell_through_to_k0`."""
    tok = _make_byte_tokenizer(tmp_path)
    eos = tok.eos_token_id
    safe = [t for t in range(10, 180) if t != eos]
    prose = safe[0:17]
    decoy_trig = prose[-3:]
    sched = prose + safe[30:44] + [eos]
    prompt_text = "atom"
    prompt_len = len(tok.encode_chat(prompt_text, enable_thinking=False))

    # A. Mid-MTP BaseException right on the yielded round MUST leave `suffix_yielded_to_mtp == 0` in last_spec_stats!
    import fast_qwen3.engine as q3_engine_mod

    orig_draft_fn = q3_engine_mod.draft_suffix_candidates_qwen3
    yield_events: list[bool] = []

    def _spy_draft(*a, **kw):
        res_d = orig_draft_fn(*a, **kw)
        if kw.get("return_meta") and isinstance(res_d, tuple) and len(res_d) == 4 and res_d[3]:
            yield_events.append(True)
        return res_d

    monkeypatch.setattr(q3_engine_mod, "draft_suffix_candidates_qwen3", _spy_draft)

    tgt_exc = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched, hidden_size=4096)

    def _boom_on_yield(pos: int, _tid: int) -> int:
        # Raise immediately once the decoy suffix round yields into MTP!
        if yield_events:
            raise KeyboardInterrupt("injected mid-MTP abort on yielded round")
        gi = pos - prompt_len + 2
        return sched[gi] if 0 <= gi < len(sched) else eos

    mtp_exc = _ScriptedMtpDrafter(_boom_on_yield)
    with FastQwen3Engine(model=tgt_exc, tokenizer=tok, mtp_drafter=mtp_exc, warmup=False, prefix_cache_mb=0) as eng_e:
        sd_e = eng_e.get_or_create_session_drafter("s-exc")
        sd_e.add_session_tokens(decoy_trig + [safe[100], safe[101], safe[102], safe[103]])
        with pytest.raises(KeyboardInterrupt, match="injected mid-MTP abort"):
            eng_e.generate(
                prompt_text,
                max_tokens=64,
                temperature=0.0,
                speculative=True,
                suffix_cascade=True,
                session_id="s-exc",
            )
        assert len(yield_events) >= 1  # Non-vacuous: suffix genuinely yielded right before BaseException!
        assert eng_e.last_spec_stats.get("suffix_yielded_to_mtp", 0) == 0

    # B. Grammar `fell_through_to_k0` after suffix yield MUST NOT increment `suffix_yielded_to_mtp`!
    yield_events.clear()
    schema = {
        "type": "object",
        "properties": {"v": {"type": "string", "minLength": 20, "maxLength": 24}},
        "required": ["v"],
        "additionalProperties": False,
    }
    # Use lowercase ASCII byte tokens ('a'..'z' = 97..122) that are valid inside JSON string `"v": "..."`
    ascii_letters = list(range(ord("a"), ord("z") + 1))
    json_str_body = [ascii_letters[i % 20] for i in range(22)]
    close_toks = [ord('"'), ord("}"), eos]
    tgt_g = _ScriptedCascadeTargetModel(tok.vocab_size, eos, json_str_body + close_toks, hidden_size=4096)

    # Warm 3+ MTP rounds with exact ref tokens, then on the yielded decoy round return EOS (invalid -> fell_through_to_k0!)
    ref_toks_holder: list[int] = []

    def _mtp_gram(pos: int, _tid: int) -> int:
        if yield_events:
            return eos  # invalid inside minLength=20 string -> drafts=[] -> fell_through_to_k0!
        gi = pos - prompt_len_g + 2
        if 0 <= gi < len(ref_toks_holder):
            return ref_toks_holder[gi]
        return eos

    prompt_len_g = len(tok.encode_chat("emit", enable_thinking=False))
    mtp_g = _ScriptedMtpDrafter(_mtp_gram)
    with FastQwen3Engine(model=tgt_g, tokenizer=tok, mtp_drafter=mtp_g, warmup=False, prefix_cache_mb=0) as eng_g:
        ref_g = eng_g.generate("emit", json_schema=schema, whitespace_flexible=False, max_tokens=40, temperature=0.0, speculative=False)
        ref_toks_holder.extend(ref_g.token_ids)
        sd_g = eng_g.get_or_create_session_drafter("s-k0fall")
        gh = eng_g._get_grammar_helper(schema, False)
        up_n = len(gh.upfront_ff)
        # Seed a decoy 3-gram matching the round boundary after 3 full k=3 MTP rounds
        for off in (up_n + 10, up_n + 11, up_n + 12):
            if off + 3 <= len(ref_g.token_ids):
                sd_g.add_session_tokens(list(ref_g.token_ids[off : off + 3]) + [ord("z"), ord("y"), ord("x")])
        cas_g = eng_g.generate(
            "emit",
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=40,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="s-k0fall",
        )
        assert _sha256_ids(cas_g.token_ids) == _sha256_ids(ref_g.token_ids)
        assert len(yield_events) >= 1  # Non-vacuous: suffix genuinely yielded right before fell_through_to_k0!
        assert eng_g.last_spec_stats["k0_steps"] >= 1
        assert eng_g.last_spec_stats["suffix_yielded_to_mtp"] == 0


def test_qwen3_breaker_trip_dense_suffix_fallback_and_json_schema_survival_parity_cpu(tmp_path: Path) -> None:
    """Verify dense post-breaker standalone suffix fallback (`min_match_len->2`) and constrained JSON survival parity."""
    tok = _make_byte_tokenizer(tmp_path)
    eos = tok.eos_token_id
    safe = [t for t in range(10, 180) if t != eos]

    # A. Dense MTP circuit breaker trips -> switches to `session_suffix_linear_fallback`, relaxes min_match_len->2,
    #    continues updating survival_table with 100% SHA-256 parity!
    intro = safe[0:6]
    ver_body = safe[40:64]  # 24 verbatim tokens preceded by a 2-gram anchor!
    sched = intro + ver_body + [eos]
    tgt_b = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched, hidden_size=4096)
    fast_trip = MtpCircuitBreakerConfig(min_rounds=2, window_size=2, min_tokens_per_round=2.5, max_zero_accept_streak=2)
    mtp_bad = _ScriptedMtpDrafter(lambda _pos, _tid: safe[120], breaker_cfg=fast_trip)
    with FastQwen3Engine(model=tgt_b, tokenizer=tok, mtp_drafter=mtp_bad, warmup=False, prefix_cache_mb=0) as eng_b:
        ref_b = eng_b.generate_batch(["cold"], max_tokens=64, temperature=0.0, speculative=False)
        sd_b = eng_b.get_or_create_session_drafter("s-brk")
        # Only a 2-gram prefix matches (`intro[-2:]`), so it ONLY fires AFTER breaker trips & relaxes min_match_len -> 2!
        sd_b.add_session_tokens(intro[-2:] + ver_body)
        # Note: adaptive circuit breaker activates under `speculative=None` (auto mode).
        cas_b = eng_b.generate_batch(
            ["cold"],
            max_tokens=64,
            temperature=0.0,
            speculative=None,
            suffix_cascade=True,
            session_id="s-brk",
        )
        assert _sha256_ids(cas_b.items[0].token_ids) == _sha256_ids(ref_b.items[0].token_ids)
        assert cas_b.stats["circuit_breaker_tripped"] is True
        assert cas_b.stats["speculative_backend"] == "session_suffix_linear_fallback"
        assert cas_b.stats["suffix_rounds"] >= 1
        assert cas_b.stats["suffix_survival_state_bytes"] == 784

    # B. Grammar-constrained `json_schema` survival cascade parity with real SessionSuffixTree + OnlineSurvivalTable
    schema = {
        "type": "object",
        "properties": {
            "service": {"type": "string", "minLength": 3, "maxLength": 16},
            "status": {"type": "string", "enum": ["ok", "warn"]},
        },
        "required": ["service", "status"],
        "additionalProperties": False,
    }
    json_bytes = [ord(c) for c in '{"service":"core","status":"ok"}'] + [eos]
    tgt_j = _ScriptedCascadeTargetModel(tok.vocab_size, eos, json_bytes, hidden_size=4096)
    mtp_j = _ScriptedMtpDrafter(lambda _pos, _tid: ord("a"))
    with FastQwen3Engine(model=tgt_j, tokenizer=tok, mtp_drafter=mtp_j, warmup=False, prefix_cache_mb=0) as eng_j:
        ref_j = eng_j.generate(
            "extract", json_schema=schema, whitespace_flexible=False, max_tokens=48, temperature=0.0, speculative=False
        )
        sd_j = eng_j.get_or_create_session_drafter("s-json")
        enc_p = tok.encode_chat("extract", enable_thinking=False)
        sd_j.add_session_tokens(enc_p[-6:] + list(ref_j.token_ids))
        cas_j = eng_j.generate(
            "extract",
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=48,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="s-json",
        )
        assert _sha256_ids(cas_j.token_ids) == _sha256_ids(ref_j.token_ids)
        assert eng_j.last_spec_stats["suffix_survival_state_bytes"] == 784
        assert eng_j.last_spec_stats["suffix_rounds"] >= 1
        tbl_j = sd_j.survival_table
        assert isinstance(tbl_j, OnlineSurvivalTable)
        assert any(v > 0.0 for v in tbl_j._buf)


def test_qwen3_engine_moe_keeps_survival_disabled_until_calibrated_cpu(tmp_path: Path) -> None:
    """`FastQwen3Engine` keeps `OnlineSurvivalTable` disabled (`survival_table=None`) for `is_moe=True`."""
    tok = _make_byte_tokenizer(tmp_path)
    eos = tok.eos_token_id
    safe = [t for t in range(10, 180) if t != eos]
    prose = safe[0:17]
    decoy_trig = prose[-3:]
    rest = safe[30:44]
    sched = prose + rest + [eos]
    prompt_text = "moe-guard"
    prompt_len = len(tok.encode_chat(prompt_text, enable_thinking=False))

    tgt_m = _ScriptedCascadeTargetModel(
        tok.vocab_size, eos, sched, hidden_size=2048, is_moe=True, num_experts=128
    )
    mtp_m = _ScriptedMtpDrafter(
        lambda pos, _tid: sched[pos - prompt_len + 2] if 0 <= pos - prompt_len + 2 < len(sched) else eos
    )
    with FastQwen3Engine(model=tgt_m, tokenizer=tok, mtp_drafter=mtp_m, warmup=False, prefix_cache_mb=0) as eng_m:
        base_m = eng_m.generate_batch([prompt_text], max_tokens=64, temperature=0.0, speculative=False)
        sd_m = eng_m.get_or_create_session_drafter("s-moe")
        sd_m.add_session_tokens(decoy_trig + [safe[100], safe[101], safe[102], safe[103]])
        res_m = eng_m.generate_batch(
            [prompt_text],
            max_tokens=64,
            temperature=0.0,
            speculative=True,
            suffix_cascade=True,
            session_id="s-moe",
        )
        assert _sha256_ids(res_m.items[0].token_ids) == _sha256_ids(base_m.items[0].token_ids)
        assert res_m.stats["suffix_survival_state_bytes"] == 0
        assert res_m.stats["suffix_yielded_to_mtp"] == 0
        assert sd_m.survival_table is None
        assert not hasattr(sd_m, "_fs926r_survival_table")
        assert not hasattr(sd_m, "_fs926r_survival_gen")
        assert res_m.stats.get("max_suffix_lq_observed", 0) <= 4


def _make_scripted_handoff_state(
    tgt: _ScriptedCascadeTargetModel,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    first_tok: int,
    gram: object | None = None,
    matcher: object | None = None,
    schema_obj: dict | None = None,
) -> Qwen3B1HandoffState:
    cache = tgt.make_cache(kv_step=256)
    h_pf = tgt.forward_hidden(mx.array([prompt_ids], dtype=mx.int32), cache)
    mx.eval(h_pf)
    cur_h_1d = h_pf[0, -1]
    return Qwen3B1HandoffState(
        doc_index=0,
        slot_id=0,
        cache=cache,
        cur_h_1d=cur_h_1d,
        prompt_ids=list(prompt_ids),
        prefill_ids=list(prompt_ids),
        answer_ids=[int(first_tok)],
        pending_token=int(first_tok),
        remaining_tokens=max_tokens - 1,
        max_tokens=max_tokens,
        position=len(prompt_ids),
        grammar=gram,
        matcher=matcher,
        schema_obj=schema_obj,
    )


def test_qwen3_rolling_b1_handoff_dense_yield_verbatim_update_and_moe_guard_cpu(tmp_path: Path) -> None:
    """`rolling.py` B=1 straggler handoff matches `engine.py`: decoy 3-gram yields, `m>=8` fires & updates, `is_moe=True` stays off."""
    tok = _make_byte_tokenizer(tmp_path)
    eos = tok.eos_token_id
    safe = [t for t in range(10, 180) if t != eos]
    prompt_ids = tok.encode_chat("rolling-handoff", enable_thinking=False)

    # 1. Decoy 3-gram yields to strong MTP in `continue_qwen3_b1_from_rolling` with 100% SHA-256 parity
    prose = safe[0:17]
    decoy_trig = prose[-3:]
    rest = safe[30:44]
    sched_a = prose + rest + [eos]
    tgt_base_a = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_a, hidden_size=4096)
    tgt_spec_a = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_a, hidden_size=4096)
    mtp_a = _ScriptedMtpDrafter(lambda pos, _tid: sched_a[pos + 1] if 0 <= pos + 1 < len(sched_a) else eos)

    with (
        FastQwen3Engine(model=tgt_base_a, tokenizer=tok, warmup=False, prefix_cache_mb=0) as eng_base_a,
        FastQwen3Engine(model=tgt_spec_a, tokenizer=tok, mtp_drafter=mtp_a, warmup=False, prefix_cache_mb=0) as eng_spec_a,
    ):
        st_base_a = _make_scripted_handoff_state(tgt_base_a, prompt_ids, max_tokens=64, first_tok=sched_a[0])
        base_item_a, base_meta_a = continue_qwen3_b1_from_rolling(
            tgt_base_a,
            tok,
            st_base_a,
            eng_base_a._finalize_item,
            eng_base_a._select_tokens_from_hidden,
            select_from_logits_fn=eng_base_a._select_next_token_with_meta,
            new_to_old=eng_base_a._new_to_old,
            new_to_old_mx=eng_base_a._new_to_old_mx,
        )
        assert base_meta_a["suffix_survival_state_bytes"] == 0

        sd_a = SessionSuffixTree(max_bytes=128 * 1024, min_ngram=3)
        sd_a.add_session_tokens(decoy_trig + [safe[100], safe[101], safe[102], safe[103]])
        st_spec_a = _make_scripted_handoff_state(tgt_spec_a, prompt_ids, max_tokens=64, first_tok=sched_a[0])
        spec_item_a, spec_meta_a = continue_qwen3_b1_from_rolling(
            tgt_spec_a,
            tok,
            st_spec_a,
            eng_spec_a._finalize_item,
            eng_spec_a._select_tokens_from_hidden,
            select_from_logits_fn=eng_spec_a._select_next_token_with_meta,
            new_to_old=eng_spec_a._new_to_old,
            new_to_old_mx=eng_spec_a._new_to_old_mx,
            mtp_drafter=mtp_a,
            suffix_drafter=sd_a,
            preserve_session=True,
        )
        assert _sha256_ids(spec_item_a.token_ids) == _sha256_ids(base_item_a.token_ids)
        assert spec_meta_a["suffix_survival_state_bytes"] == 784
        assert spec_meta_a["mtp_rounds"] >= 3
        assert spec_meta_a["suffix_yielded_to_mtp"] >= 1
        assert spec_meta_a["suffix_rounds"] == 0
        assert isinstance(sd_a.survival_table, OnlineSurvivalTable)
        assert all(ex is True for _s, ex in tgt_spec_a.seen_exact_orders)

    # 2. Verbatim m >= 8 beats strong MTP, fires at w=7 (L_q=8), and updates OnlineSurvivalTable!
    ver_block = safe[60:104]
    sched_b = prose + ver_block + [eos]
    tgt_base_b = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_b, hidden_size=4096)
    tgt_spec_b = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_b, hidden_size=4096)
    mtp_b = _ScriptedMtpDrafter(lambda pos, _tid: sched_b[pos + 1] if 0 <= pos + 1 < len(sched_b) else eos)

    with (
        FastQwen3Engine(model=tgt_base_b, tokenizer=tok, warmup=False, prefix_cache_mb=0) as eng_base_b,
        FastQwen3Engine(model=tgt_spec_b, tokenizer=tok, mtp_drafter=mtp_b, warmup=False, prefix_cache_mb=0) as eng_spec_b,
    ):
        st_base_b = _make_scripted_handoff_state(tgt_base_b, prompt_ids, max_tokens=80, first_tok=sched_b[0])
        base_item_b, _ = continue_qwen3_b1_from_rolling(
            tgt_base_b,
            tok,
            st_base_b,
            eng_base_b._finalize_item,
            eng_base_b._select_tokens_from_hidden,
            select_from_logits_fn=eng_base_b._select_next_token_with_meta,
            new_to_old=eng_base_b._new_to_old,
            new_to_old_mx=eng_base_b._new_to_old_mx,
        )

        sd_b = SessionSuffixTree(max_bytes=128 * 1024, min_ngram=3)
        sd_b.add_session_tokens(prose[-8:] + ver_block)
        st_spec_b = _make_scripted_handoff_state(tgt_spec_b, prompt_ids, max_tokens=80, first_tok=sched_b[0])
        spec_item_b, spec_meta_b = continue_qwen3_b1_from_rolling(
            tgt_spec_b,
            tok,
            st_spec_b,
            eng_spec_b._finalize_item,
            eng_spec_b._select_tokens_from_hidden,
            select_from_logits_fn=eng_spec_b._select_next_token_with_meta,
            new_to_old=eng_spec_b._new_to_old,
            new_to_old_mx=eng_spec_b._new_to_old_mx,
            mtp_drafter=mtp_b,
            suffix_drafter=sd_b,
            preserve_session=True,
        )
        assert _sha256_ids(spec_item_b.token_ids) == _sha256_ids(base_item_b.token_ids)
        assert spec_meta_b["suffix_rounds"] >= 3
        assert spec_meta_b["max_suffix_lq_observed"] == 8
        assert spec_meta_b["suffix_survival_state_bytes"] == 784
        tbl_b = sd_b.survival_table
        assert isinstance(tbl_b, OnlineSurvivalTable)
        base_off = (6 * 2 + 1) * (7 * 2)  # m>=8, qh=1
        assert tbl_b._buf[base_off] >= 3.0
        assert tbl_b._buf[base_off + 1] >= 3.0

    # 3. is_moe=True keeps survival_table strictly None in `continue_qwen3_b1_from_rolling`!
    tgt_moe = _ScriptedCascadeTargetModel(
        tok.vocab_size, eos, sched_a, hidden_size=2048, is_moe=True, num_experts=128
    )
    mtp_moe = _ScriptedMtpDrafter(lambda pos, _tid: sched_a[pos + 1] if 0 <= pos + 1 < len(sched_a) else eos)
    with FastQwen3Engine(model=tgt_moe, tokenizer=tok, mtp_drafter=mtp_moe, warmup=False, prefix_cache_mb=0) as eng_moe:
        sd_moe = SessionSuffixTree(max_bytes=128 * 1024, min_ngram=3)
        sd_moe.add_session_tokens(decoy_trig + [safe[100], safe[101], safe[102], safe[103]])
        st_moe = _make_scripted_handoff_state(tgt_moe, prompt_ids, max_tokens=64, first_tok=sched_a[0])
        moe_item, moe_meta = continue_qwen3_b1_from_rolling(
            tgt_moe,
            tok,
            st_moe,
            eng_moe._finalize_item,
            eng_moe._select_tokens_from_hidden,
            select_from_logits_fn=eng_moe._select_next_token_with_meta,
            new_to_old=eng_moe._new_to_old,
            new_to_old_mx=eng_moe._new_to_old_mx,
            mtp_drafter=mtp_moe,
            suffix_drafter=sd_moe,
            preserve_session=True,
        )
        assert _sha256_ids(moe_item.token_ids) == _sha256_ids(base_item_a.token_ids)
        assert moe_meta["used_suffix"] is False
        assert moe_meta["used_mtp"] is False
        assert moe_meta["suffix_survival_state_bytes"] == 0
        assert moe_meta["suffix_yielded_to_mtp"] == 0
        assert sd_moe.survival_table is None


def test_qwen3_rolling_b1_handoff_yield_atomic_and_b_gt_1_untouched_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify atomic `suffix_yielded_to_mtp` on grammar K=0 fall-through and that `B > 1` rolling decode never activates survival."""
    import fast_qwen3.rolling as q3_roll_mod

    tok = _make_byte_tokenizer(tmp_path)
    eos = tok.eos_token_id
    prompt_ids = tok.encode_chat("emit-roll", enable_thinking=False)

    # A. Grammar fell_through_to_k0 after suffix yield MUST NOT increment `suffix_yielded_to_mtp`!
    schema = {
        "type": "object",
        "properties": {"v": {"type": "string", "minLength": 20, "maxLength": 24}},
        "required": ["v"],
        "additionalProperties": False,
    }
    bt = tok.backend_tokenizer
    letter_ids = [int(bt.token_to_id(chr(c))) for c in range(ord("a"), ord("z") + 1)]
    json_str_body = [letter_ids[i % 20] for i in range(22)]
    close_toks = [int(bt.token_to_id('"')), int(bt.token_to_id("}")), eos]
    sched_g = json_str_body + close_toks

    tgt_ref = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_g, hidden_size=4096)
    tgt_cas = _ScriptedCascadeTargetModel(tok.vocab_size, eos, sched_g, hidden_size=4096)

    yield_events: list[bool] = []
    orig_draft = q3_roll_mod.draft_suffix_candidates_qwen3

    def _spy_roll_draft(*a, **kw):
        res_d = orig_draft(*a, **kw)
        if kw.get("return_meta") and isinstance(res_d, tuple) and len(res_d) == 4 and res_d[3]:
            yield_events.append(True)
        return res_d

    monkeypatch.setattr(q3_roll_mod, "draft_suffix_candidates_qwen3", _spy_roll_draft)

    with (
        FastQwen3Engine(model=tgt_ref, tokenizer=tok, warmup=False, prefix_cache_mb=0) as eng_ref,
        FastQwen3Engine(model=tgt_cas, tokenizer=tok, warmup=False, prefix_cache_mb=0) as eng_cas,
    ):
        gh = eng_ref._get_grammar_helper(schema, False)
        up_ff = list(gh.upfront_ff)
        pf_with_ff = list(prompt_ids) + up_ff

        m_ref = gh.new_matcher()  # consumes upfront_ff automatically
        assert m_ref.consume_token(sched_g[0])
        st_ref = _make_scripted_handoff_state(
            tgt_ref, pf_with_ff, max_tokens=40, first_tok=sched_g[0], gram=gh, matcher=m_ref, schema_obj=gh.schema_obj
        )
        st_ref.answer_ids = up_ff + [sched_g[0]]
        st_ref.remaining_tokens = 40 - len(st_ref.answer_ids)
        ref_item, _ = continue_qwen3_b1_from_rolling(
            tgt_ref,
            tok,
            st_ref,
            eng_ref._finalize_item,
            eng_ref._select_tokens_from_hidden,
            select_from_logits_fn=eng_ref._select_next_token_with_meta,
            new_to_old=eng_ref._new_to_old,
            new_to_old_mx=eng_ref._new_to_old_mx,
        )

        # Warm MTP for 3 rounds, then return EOS (illegal inside minLength=20 string -> drafts=[] -> K=0 fallthrough)
        def _mtp_gram(pos: int, _tid: int) -> int:
            if yield_events:
                return eos
            gi = pos + 1
            return sched_g[gi] if 0 <= gi < len(sched_g) else eos

        m_cas = gh.new_matcher()  # consumes upfront_ff automatically
        assert m_cas.consume_token(sched_g[0])
        sd_g = SessionSuffixTree(max_bytes=128 * 1024, min_ngram=3)
        up_n = len(up_ff)
        for off in (up_n + 10, up_n + 11, up_n + 12):
            if off + 3 <= len(ref_item.token_ids):
                sd_g.add_session_tokens(
                    list(ref_item.token_ids[off : off + 3]) + [letter_ids[25], letter_ids[24], letter_ids[23]]
                )
        st_cas = _make_scripted_handoff_state(
            tgt_cas, pf_with_ff, max_tokens=40, first_tok=sched_g[0], gram=gh, matcher=m_cas, schema_obj=gh.schema_obj
        )
        st_cas.answer_ids = up_ff + [sched_g[0]]
        st_cas.remaining_tokens = 40 - len(st_cas.answer_ids)
        cas_item, cas_meta = continue_qwen3_b1_from_rolling(
            tgt_cas,
            tok,
            st_cas,
            eng_cas._finalize_item,
            eng_cas._select_tokens_from_hidden,
            select_from_logits_fn=eng_cas._select_next_token_with_meta,
            new_to_old=eng_cas._new_to_old,
            new_to_old_mx=eng_cas._new_to_old_mx,
            mtp_drafter=_ScriptedMtpDrafter(_mtp_gram),
            suffix_drafter=sd_g,
            preserve_session=True,
        )
        assert _sha256_ids(cas_item.token_ids) == _sha256_ids(ref_item.token_ids)
        assert len(yield_events) >= 1  # Non-vacuous: suffix yielded right before grammar K=0 fallthrough!
        assert cas_meta["suffix_yielded_to_mtp"] == 0
        assert cas_meta["suffix_survival_state_bytes"] == 784

    # B. Real synthetic FastQwen3Model in `run_qwen3_decode_rolling`:
    #    1) Equal-length B=2 batch stays strictly B > 1 -> survival NEVER activates (`b1_handoffs == 0`)!
    #    2) Skewed B=2 batch triggers sole-slot B=1 handoff -> 100% SHA-256 parity & ephemeral 784 B survival!
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=53)
    model = FastQwen3Model(cfg, w, enable_fusion=True)
    with FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0) as eng_real:
        sd_b2 = SessionSuffixTree(adaptive_gate=True)
        b2_prompts = [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]]
        b2_ref_items, _ = run_qwen3_decode_rolling(
            model,
            tok,
            b2_prompts,
            [None, None],
            [None, None],
            eng_real._finalize_item,
            eng_real._select_tokens_from_hidden,
            B_slots=2,
            Cap=128,
            max_tokens=10,
            temperature=0.0,
            gdn_state_mode="fp32",
            b1_mtp_handoff=False,
            ignore_eos=True,
        )
        b2_items, b2_stats = run_qwen3_decode_rolling(
            model,
            tok,
            b2_prompts,
            [None, None],
            [None, None],
            eng_real._finalize_item,
            eng_real._select_tokens_from_hidden,
            B_slots=2,
            Cap=128,
            max_tokens=10,
            temperature=0.0,
            gdn_state_mode="fp32",
            suffix_drafter=sd_b2,
            b1_mtp_handoff=True,
            ignore_eos=True,
        )
        assert b2_stats["b1_handoffs"] == 0
        assert b2_stats["suffix_survival_state_bytes"] == 0
        assert b2_stats["suffix_yielded_to_mtp"] == 0
        assert sd_b2.survival_table is None
        for i in range(2):
            assert _sha256_ids(b2_items[i].token_ids) == _sha256_ids(b2_ref_items[i].token_ids)

        # Skewed B=2 batch: doc 0 finishes quickly via short enum schema, doc 1 hands off to B=1 straggler!
        short_schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        g_short = eng_real._get_grammar_helper(short_schema, None)
        skew_prompts = [[10, 11, 12, 13], [20, 21, 50, 51, 52, 53, 54, 55, 50, 51, 52, 53]]
        skew_ref, _ = run_qwen3_decode_rolling(
            model,
            tok,
            skew_prompts,
            [g_short, None],
            [g_short.schema_obj, None],
            eng_real._finalize_item,
            eng_real._select_tokens_from_hidden,
            B_slots=2,
            Cap=160,
            max_tokens=20,
            temperature=0.0,
            gdn_state_mode="fp32",
            b1_mtp_handoff=False,
        )
        sd_skew = SessionSuffixTree(adaptive_gate=True)
        skew_ho, skew_stats = run_qwen3_decode_rolling(
            model,
            tok,
            skew_prompts,
            [g_short, None],
            [g_short.schema_obj, None],
            eng_real._finalize_item,
            eng_real._select_tokens_from_hidden,
            B_slots=2,
            Cap=160,
            max_tokens=20,
            temperature=0.0,
            gdn_state_mode="fp32",
            suffix_drafter=sd_skew,
            b1_mtp_handoff=True,
        )
        assert skew_stats["b1_handoffs"] == 1
        assert skew_stats["b1_suffix_handoffs"] == 1
        assert skew_stats["suffix_survival_state_bytes"] == 784
        assert sd_skew.survival_table is None  # rolling uses preserve_session=False (ephemeral isolation)
        for i in range(2):
            assert _sha256_ids(skew_ho[i].token_ids) == _sha256_ids(skew_ref[i].token_ids)
