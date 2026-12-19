"""Pure-CPU unit tests for `fs-kdvh` Part A (`MtpCircuitBreaker` & `fast-qwen4/mtp.py`)."""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4.engine import FastQwen4Engine
import fast_qwen4.mtp as mtp_mod
from fast_qwen4.mtp import (
    MtpCircuitBreakerConfig as Qwen4BreakerConfig,
    _MtpDraftTracker,
    _resolve_model_codec_metadata,
    clear_mtp_probe_cache,
    recommended_mtp_breaker_config as qwen4_recommended_breaker_config,
    recommended_mtp_draft_k,
    run_decode_mtp,
)
from fast_qwen4.qsa import BatchQSAKVCache
from fast_qwen4.rolling import Qwen4B1State
from fast_shared.mtp_breaker import (
    DEFAULT_REPROBE_AFTER_TOKENS,
    MtpCircuitBreaker,
    MtpCircuitBreakerConfig,
    _horizon_adjusted_probe_threshold,
    clear_mtp_breaker_hw_cache,
    recommended_mtp_breaker_config,
)
from fast_shared.suffix_drafter import SessionSuffixTree


def _apple9_hw(*, brand: str = "Apple M4 Pro") -> dict[str, Any]:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": brand,
        "gpu_family": "Apple9",
        "mlx_architecture": "applegpu_g16s",
        "supports_apple10_nax": False,
    }


def _apple10_hw(*, brand: str = "Apple M5") -> dict[str, Any]:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": brand,
        "gpu_family": "Apple10",
        "mlx_architecture": "applegpu_g17g",
        "supports_apple10_nax": True,
    }


def _unknown_hw() -> dict[str, Any]:
    return {
        "system": "Linux",
        "machine": "x86_64",
        "brand": "Generic CPU",
        "gpu_family": None,
        "supports_apple10_nax": False,
    }


# ---------------------------------------------------------------------------
# 1. Half-open re-probe state machine
# ---------------------------------------------------------------------------


def test_permanent_latch_preserved_when_reprobe_none() -> None:
    """Direct `MtpCircuitBreakerConfig` defaults to permanent latch (`reprobe_after_tokens=None`)."""
    cfg = MtpCircuitBreakerConfig(
        min_rounds=2, window_size=2, min_tokens_per_round=2.5, max_zero_accept_streak=2
    )
    assert cfg.reprobe_after_tokens is None
    br = MtpCircuitBreaker(cfg)
    assert br.reprobe_enabled is False
    assert br.state == "closed"
    assert br.observe(3, 0) is False
    assert br.observe(3, 0) is True
    assert br.state == "open"
    assert br.tripped is True
    assert br.trip_count == 1
    assert br.current_cooldown is None
    assert br.record_skipped_tokens(10_000) is False
    assert br.state == "open"
    assert br.tripped is True
    assert br.reprobe_count == 0
    assert br.observe(3, 3) is True  # stays latched while open


def test_half_open_cooldown_recovery_and_backoff_cap() -> None:
    """Verify cooldown -> half-open -> fail backoff (capped) -> pass recovery -> backoff reset."""
    cfg = MtpCircuitBreakerConfig(
        min_rounds=2,
        window_size=4,
        min_tokens_per_round=2.2,
        max_zero_accept_streak=4,
        reprobe_after_tokens=16,
        probe_rounds=2,
        backoff_multiplier=2.0,
        max_reprobe_after_tokens=64,
    )
    br = MtpCircuitBreaker(cfg)
    assert br.reprobe_enabled is True
    assert br.current_cooldown == 16
    assert br.record_skipped_tokens(100) is False  # no-op while closed

    # Trip #1 on below_breakeven ([1, 1] -> 1.0 < 2.2).
    assert br.observe(3, 0, k_cfg=3) is False
    assert br.observe(3, 0, k_cfg=3) is True
    assert br.state == "open"
    assert br.tripped is True
    assert br.trip_count == 1
    assert br.trip_reason == "below_breakeven"
    assert br.current_cooldown == 16

    # Incremental cooldown; allow_reprobe=False holds at cap without flipping until allowed.
    assert br.record_skipped_tokens(10) is False
    assert br.cooldown_tokens == 10
    assert br.record_skipped_tokens(10, allow_reprobe=False) is False
    assert br.cooldown_tokens == 16
    assert br.state == "open" and br.tripped is True
    assert br.record_skipped_tokens(0, allow_reprobe=True) is True
    assert br.state == "half_open" and br.is_half_open is True
    assert br.tripped is False  # router admits MTP during half-open probe
    assert br.reprobe_count == 1
    assert br.record_skipped_tokens(50) is False  # no-op while half_open

    # Probe #1 fails ([1, 2] -> 1.5 < 2.2) -> backoff 16 -> 32.
    assert br.observe(3, 0, k_cfg=3) is False
    assert br.observe(3, 1, k_cfg=3) is True
    assert br.state == "open" and br.tripped is True
    assert br.trip_reason == "reprobe_failed"
    assert br.trip_count == 2
    assert br.current_cooldown == 32

    # Probe #2 fails -> backoff 32 -> 64.
    assert br.record_skipped_tokens(31) is False
    assert br.record_skipped_tokens(1) is True
    assert br.reprobe_count == 2
    assert br.observe(3, 0, k_cfg=3) is False
    assert br.observe(3, 0, k_cfg=3) is True
    assert br.trip_count == 3
    assert br.current_cooldown == 64

    # Probe #3 fails -> capped at 64 (never 128).
    assert br.record_skipped_tokens(64) is True
    assert br.reprobe_count == 3
    assert br.observe(3, 1, k_cfg=3) is False
    assert br.observe(3, 1, k_cfg=3) is True
    assert br.trip_count == 4
    assert br.current_cooldown == 64

    # Probe #4 passes ([4, 3] -> 3.5 >= 2.2) -> recovers & resets backoff to 16.
    assert br.record_skipped_tokens(64) is True
    assert br.reprobe_count == 4
    assert br.observe(3, 3, k_cfg=3) is False
    assert br.observe(3, 2, k_cfg=3, allow_trip=False) is False  # held when allow_trip=False
    assert br.state == "half_open"
    assert br.observe(3, 3, k_cfg=3, allow_trip=True) is False
    assert br.state == "closed" and br.tripped is False
    assert br.recovery_count == 1
    assert br.trip_reason is None
    assert br.last_trip_reason == "reprobe_failed"
    assert br.current_cooldown == 16

    # Subsequent trip starts back at base cooldown 16.
    for _ in range(4):
        br.observe(3, 0, k_cfg=3)
    assert br.state == "open"
    assert br.current_cooldown == 16


def test_half_open_probe_draft_k_horizon_scaling_and_early_zero_trip() -> None:
    """`probe_draft_k=1` scales threshold cleanly and clears closed window on recovery."""
    cfg = MtpCircuitBreakerConfig(
        min_rounds=2,
        window_size=4,
        min_tokens_per_round=2.15,
        max_zero_accept_streak=4,
        reprobe_after_tokens=8,
        probe_rounds=2,
        probe_draft_k=1,
        expected_draft_k=3,
    )
    br = MtpCircuitBreaker(cfg)
    assert br.active_draft_k_cap is None
    br.observe(3, 0)
    br.observe(3, 0)
    assert br.tripped is True

    assert br.record_skipped_tokens(8) is True
    assert br.active_draft_k_cap == 1
    # 1/1 twice -> avg 2.0 >= scaled K=1 break-even (~1.625) -> recovers!
    assert br.observe(1, 1) is False
    assert br.truncated_rounds_skipped == 0  # intentional probe_draft_k=1, not truncated
    assert br.observe(1, 1) is False
    assert br.state == "closed" and br.recovery_count == 1
    assert br.active_draft_k_cap is None
    # K=1 [2, 2] must NOT seed the closed K=3 window and falsely trigger a trip.
    assert br.observe(3, 3) is False
    assert br.last_trailing_tpr == 4.0

    # Unachievable threshold (10.0 > 1 + 3) must NOT be scaled down to pass 1/1.
    br_imp = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=1,
            min_tokens_per_round=10.0,
            max_zero_accept_streak=4,
            reprobe_after_tokens=4,
            probe_rounds=2,
            probe_draft_k=1,
            expected_draft_k=3,
        )
    )
    assert br_imp.observe(3, 0) is True
    assert br_imp.record_skipped_tokens(4) is True
    assert br_imp.observe(1, 1) is False
    assert br_imp.observe(1, 1) is True
    assert br_imp.trip_reason == "reprobe_failed"

    # Explicit min_probe_tokens_per_round overrides automatic scaling.
    br_exp = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=1,
            min_tokens_per_round=2.15,
            max_zero_accept_streak=4,
            reprobe_after_tokens=4,
            probe_rounds=1,
            probe_draft_k=1,
            min_probe_tokens_per_round=2.5,
            expected_draft_k=3,
        )
    )
    br_exp.observe(3, 0)
    br_exp.record_skipped_tokens(4)
    assert br_exp.observe(1, 1) is True

    # Early zero-accept streak termination during half-open & huge backoff clamping.
    br_early = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=2,
            min_tokens_per_round=1.5,
            max_zero_accept_streak=2,
            reprobe_after_tokens=4,
            probe_rounds=5,
            backoff_multiplier=1e300,
        )
    )
    br_early.observe(3, 0)
    br_early.record_skipped_tokens(4)
    assert br_early.observe(3, 0) is False
    assert br_early.observe(3, 0) is True
    assert br_early.current_cooldown == 32  # default cap = 8 * base (4)
    assert br_early.trip_reason == "reprobe_failed"


def test_backoff_multiplier_one_stays_fixed() -> None:
    br = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=1,
            min_tokens_per_round=3.0,
            max_zero_accept_streak=2,
            reprobe_after_tokens=12,
            probe_rounds=1,
            backoff_multiplier=1.0,
        )
    )
    br.observe(3, 0)
    for _ in range(3):
        assert br.current_cooldown == 12
        assert br.record_skipped_tokens(12) is True
        assert br.observe(3, 0) is True
    assert br.current_cooldown == 12


# ---------------------------------------------------------------------------
# 2. Truncated n_draft < k_cfg right-censoring guard
# ---------------------------------------------------------------------------


def test_truncated_draft_right_censoring_guard() -> None:
    """`1/1 = 2.0 < 2.15` vs `k_cfg=3` must never falsely penalize or trip; `1/0` still counts."""
    a10_cfg = recommended_mtp_breaker_config(
        has_grammar=False, single_submission=False, hw=_apple10_hw(), k_cfg=3
    )
    assert a10_cfg.min_tokens_per_round == 2.15
    assert a10_cfg.expected_draft_k == 3
    br = MtpCircuitBreaker(a10_cfg)

    # Repeated 1/1 (and 2/2) are right-censored when k_cfg=3 -> never trip or advance rounds.
    for _ in range(10):
        assert br.observe(1, 1) is False
        assert br.observe(2, 2, k_cfg=3) is False
    assert br.tripped is False
    assert br.rounds == 0
    assert br.last_trailing_tpr is None
    assert br.truncated_rounds_skipped == 20

    # 1/1 also resets zero_accept_streak so [3/0, 3/0, 3/0, 1/1, 3/0] doesn't trip streak=4.
    br_streak = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=10,
            window_size=12,
            min_tokens_per_round=1.0,
            max_zero_accept_streak=4,
            expected_draft_k=3,
        )
    )
    for _ in range(3):
        assert br_streak.observe(3, 0) is False
    assert br_streak.zero_accept_streak == 3
    assert br_streak.observe(1, 1) is False
    assert br_streak.zero_accept_streak == 0
    assert br_streak.observe(3, 0) is False
    assert br_streak.tripped is False

    # Uncensored rejection (1/0) and partial accept (2/1) still record and can trip!
    br_rej = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=2,
            window_size=4,
            min_tokens_per_round=2.15,
            max_zero_accept_streak=4,
            expected_draft_k=3,
        )
    )
    assert br_rej.observe(1, 0) is False
    assert br_rej.observe(2, 1) is True  # [1, 2] -> 1.5 < 2.15
    assert br_rej.rounds == 2
    assert br_rej.truncated_rounds_skipped == 0

    # Zero-drafted round is a clean no-op (False when closed, True when open).
    assert br_rej.observe(0, 0) is True
    assert br.observe(0, 0) is False and br.rounds == 0

    # Truncated round inside half-open with probe_draft_k=2 is also guarded.
    br_ho = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=2,
            min_tokens_per_round=2.15,
            max_zero_accept_streak=4,
            reprobe_after_tokens=4,
            probe_rounds=1,
            probe_draft_k=2,
            expected_draft_k=3,
        )
    )
    br_ho.observe(3, 0)
    br_ho.record_skipped_tokens(4)
    assert br_ho.observe(1, 1) is False
    assert br_ho.state == "half_open" and br_ho.truncated_rounds_skipped == 1
    assert br_ho.observe(2, 2) is False
    assert br_ho.state == "closed"

    # Legacy omitted expected_draft_k / k_cfg records 1/1 directly as committed=2.
    br_legacy = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=2, window_size=2, min_tokens_per_round=2.15, max_zero_accept_streak=4
        )
    )
    assert br_legacy.observe(1, 1) is False
    assert br_legacy.observe(1, 1) is True


# ---------------------------------------------------------------------------
# 3. Replay / codec / hot_format / k_cfg / dram_bw_gbs / has_grammar thresholds
# ---------------------------------------------------------------------------


def test_recommended_config_backward_compat_and_aware_thresholds() -> None:
    """Verify exact baseline compatibility and monotonic physics-grounded threshold shifts."""
    a9 = _apple9_hw()
    a10 = _apple10_hw()
    unk = _unknown_hw()

    # Exact baseline values when optional kwargs are omitted.
    assert recommended_mtp_breaker_config(hw=a9, single_submission=True).min_tokens_per_round == 1.65
    assert recommended_mtp_breaker_config(hw=a9, single_submission=False).min_tokens_per_round == 1.80
    assert recommended_mtp_breaker_config(hw=a9, has_grammar=True).min_tokens_per_round == 1.55
    assert recommended_mtp_breaker_config(hw=a10, single_submission=True).min_tokens_per_round == 1.90
    assert recommended_mtp_breaker_config(hw=a10, single_submission=False).min_tokens_per_round == 2.15
    assert recommended_mtp_breaker_config(hw=a10, has_grammar=True).min_tokens_per_round == 1.75
    assert recommended_mtp_breaker_config(hw=unk, single_submission=False).min_tokens_per_round == 1.90
    assert recommended_mtp_breaker_config(hw=unk, has_grammar=True).min_tokens_per_round == 1.60

    # Default half-open re-probe enabled on recommended config and opt-out supported.
    def_cfg = recommended_mtp_breaker_config(hw=a10)
    assert def_cfg.reprobe_after_tokens == 32
    assert def_cfg.max_reprobe_after_tokens == 256
    assert recommended_mtp_breaker_config(hw=a10, reprobe_after_tokens=None).reprobe_after_tokens is None
    assert recommended_mtp_breaker_config(hw=a10, reprobe_after_tokens=512).max_reprobe_after_tokens == 4096

    # has_grammar=True now respects single_submission on every chip class.
    for info in (a10, a9, unk):
        g_single = recommended_mtp_breaker_config(hw=info, has_grammar=True, single_submission=True)
        g_staged = recommended_mtp_breaker_config(hw=info, has_grammar=True, single_submission=False)
        p_single = recommended_mtp_breaker_config(hw=info, has_grammar=False, single_submission=True)
        p_staged = recommended_mtp_breaker_config(hw=info, has_grammar=False, single_submission=False)
        assert 1.0 < g_single.min_tokens_per_round < g_staged.min_tokens_per_round
        assert g_staged.min_tokens_per_round < p_single.min_tokens_per_round < p_staged.min_tokens_per_round

    # deferred_replay=True (int8_ef4/int8_blk32) lowers threshold vs eager commit.
    for has_g in (False, True):
        eager = recommended_mtp_breaker_config(hw=a10, has_grammar=has_g, deferred_replay=False)
        replay = recommended_mtp_breaker_config(hw=a10, has_grammar=has_g, deferred_replay=True)
        assert replay.min_tokens_per_round < eager.min_tokens_per_round

    # Codec / hot_format ordering: lower-bpw -> higher break-even TPR (fixed draft head).
    c_x2 = recommended_mtp_breaker_config(hw=a10, codec="xort_g128_v1", hot_format="none").min_tokens_per_round
    c_x3 = recommended_mtp_breaker_config(hw=a10, codec="xort3_g128", hot_format="none").min_tokens_per_round
    c_mix = recommended_mtp_breaker_config(hw=a10, codec="xort_g128_v1", hot_format="affine_q4_g64").min_tokens_per_round
    c_q4 = recommended_mtp_breaker_config(hw=a10, codec="affine_q4_g64").min_tokens_per_round
    c_mxfp4 = recommended_mtp_breaker_config(hw=a10, codec="mxfp4").min_tokens_per_round
    c_base = recommended_mtp_breaker_config(hw=a10).min_tokens_per_round
    c_q6 = recommended_mtp_breaker_config(hw=a10, codec="affine_q6_g64").min_tokens_per_round
    c_q8 = recommended_mtp_breaker_config(hw=a10, codec="q8").min_tokens_per_round
    c_fp8 = recommended_mtp_breaker_config(hw=a10, codec="fp8").min_tokens_per_round
    c_bf16 = recommended_mtp_breaker_config(hw=a10, codec="bf16").min_tokens_per_round
    c_unk = recommended_mtp_breaker_config(hw=a10, codec="future_custom_xyz").min_tokens_per_round
    assert c_x2 > c_x3 > c_mix > c_q4 == c_mxfp4 == c_base == c_unk > c_q6 > c_q8 == c_fp8 > c_bf16

    # k_cfg ordering & hard physical cap `1 + k_cfg`.
    ks = [recommended_mtp_breaker_config(hw=a10, k_cfg=k).min_tokens_per_round for k in (1, 2, 3, 4)]
    assert ks[0] < ks[1] < ks[2] == 2.15 < ks[3]
    assert ks[0] <= 2.0
    assert recommended_mtp_breaker_config(hw=a9, k_cfg=4).min_tokens_per_round == 1.80
    assert recommended_mtp_breaker_config(hw=a9, k_cfg=3).min_tokens_per_round < 1.80
    k1_hi = recommended_mtp_breaker_config(
        hw=a10, k_cfg=1, codec="xort2", dram_bw_gbs=1228.0
    ).min_tokens_per_round
    assert 1.05 <= k1_hi <= 2.0

    # DRAM BW ordering: higher BW -> higher threshold (fixed sync latency shrinks slower than DRAM read).
    bws_staged = [
        recommended_mtp_breaker_config(hw=a10, single_submission=False, dram_bw_gbs=bw).min_tokens_per_round
        for bw in (120.0, 153.0, 307.0, 614.0, 1228.0)
    ]
    bws_single = [
        recommended_mtp_breaker_config(hw=a10, single_submission=True, dram_bw_gbs=bw).min_tokens_per_round
        for bw in (120.0, 153.0, 307.0, 614.0, 1228.0)
    ]
    assert bws_staged == sorted(bws_staged) and len(set(bws_staged)) == 5
    assert bws_staged[1] == 2.15  # Base M5 calibration baseline
    assert (bws_staged[-1] - bws_staged[1]) > (bws_single[-1] - bws_single[1]) > 0.0
    m5_max = recommended_mtp_breaker_config(hw=_apple10_hw(brand="Apple M5 Max")).min_tokens_per_round
    assert m5_max > 2.15

    # fast_qwen4 wrapper forwarding & B=1-only contract intact.
    assert Qwen4BreakerConfig is MtpCircuitBreakerConfig
    w_cfg = qwen4_recommended_breaker_config(
        hw=a10, deferred_replay=True, codec="xort3_g128", hot_format="none", k_cfg=2, dram_bw_gbs=307.0
    )
    assert w_cfg == recommended_mtp_breaker_config(
        hw=a10, deferred_replay=True, codec="xort3_g128", hot_format="none", k_cfg=2, dram_bw_gbs=307.0
    )
    assert recommended_mtp_draft_k(2, hw=a10) == 0
    assert recommended_mtp_draft_k(1, hw=a10) == 3


def test_resolve_model_codec_metadata() -> None:
    """Inspect `omx_xort`, `_xort_load_stats`, `_l5_load_stats`, and `config.quantization`."""
    m_empty = SimpleNamespace(config=SimpleNamespace(omx_xort={}, quantization={}))
    assert _resolve_model_codec_metadata(m_empty) == (None, None)

    m_omx = SimpleNamespace(
        config=SimpleNamespace(omx_xort={"hot_format": "affine_q4_g64"}, quantization={}),
        _xort_load_stats={"codec": "xort_g128_v1"},
    )
    assert _resolve_model_codec_metadata(m_omx) == ("xort_g128_v1", "affine_q4_g64")

    m_unif = SimpleNamespace(
        config=SimpleNamespace(omx_xort={"hot_format": "none", "codec": "xort3_g128"}),
    )
    assert _resolve_model_codec_metadata(m_unif) == ("xort3_g128", "none")

    m_l5 = SimpleNamespace(
        config=SimpleNamespace(),
        _l5_load_stats={"loaded_l5_layer_count": 12},
    )
    assert _resolve_model_codec_metadata(m_l5) == ("l5_box_g64", None)

    m_q = SimpleNamespace(config=SimpleNamespace(quantization={"mode": "affine", "bits": 6}))
    assert _resolve_model_codec_metadata(m_q) == ("affine_q6", None)

    m_mx = SimpleNamespace(config=SimpleNamespace(quantization={"mode": "mxfp4", "bits": 4}))
    assert _resolve_model_codec_metadata(m_mx) == ("mxfp4", None)


# ---------------------------------------------------------------------------
# 4. Strict input validation (bool / np.bool_ / NaN / inf / invalid values)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_rounds": True},
        {"min_rounds": np.bool_(True)},
        {"min_rounds": 1.5},
        {"min_rounds": 0},
        {"window_size": False},
        {"window_size": 0},
        {"min_tokens_per_round": True},
        {"min_tokens_per_round": 0.99},
        {"min_tokens_per_round": float("nan")},
        {"min_tokens_per_round": float("inf")},
        {"max_zero_accept_streak": True},
        {"max_zero_accept_streak": 0},
        {"reprobe_after_tokens": True},
        {"reprobe_after_tokens": 0},
        {"reprobe_after_tokens": -4},
        {"reprobe_after_tokens": 8.5},
        {"probe_rounds": False},
        {"probe_rounds": 0},
        {"probe_draft_k": True},
        {"probe_draft_k": 0},
        {"backoff_multiplier": True},
        {"backoff_multiplier": 0.5},
        {"backoff_multiplier": float("nan")},
        {"backoff_multiplier": float("inf")},
        {"max_reprobe_after_tokens": True},
        {"max_reprobe_after_tokens": 0},
        {"reprobe_after_tokens": 32, "max_reprobe_after_tokens": 16},
        {"min_probe_tokens_per_round": True},
        {"min_probe_tokens_per_round": 0.5},
        {"min_probe_tokens_per_round": float("nan")},
        {"expected_draft_k": True},
        {"expected_draft_k": 0},
    ],
)
def test_breaker_config_strict_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        MtpCircuitBreakerConfig(**kwargs)


def test_breaker_runtime_and_factory_strict_validation() -> None:
    with pytest.raises(TypeError):
        MtpCircuitBreaker("not_a_config")  # type: ignore[arg-type]

    br = MtpCircuitBreaker(MtpCircuitBreakerConfig(reprobe_after_tokens=8))
    for bad_call in (
        lambda: br.observe(True, 0),  # type: ignore[arg-type]
        lambda: br.observe(np.bool_(True), 0),  # type: ignore[arg-type]
        lambda: br.observe(2, False),  # type: ignore[arg-type]
        lambda: br.observe(-1, 0),
        lambda: br.observe(2, -1),
        lambda: br.observe(2, 3),
        lambda: br.observe(0, 1),
        lambda: br.observe(2, 1, allow_trip=1),  # type: ignore[arg-type]
        lambda: br.observe(2, 1, k_cfg=True),  # type: ignore[arg-type]
        lambda: br.observe(2, 1, k_cfg=0),
        lambda: br.record_skipped_tokens(True),  # type: ignore[arg-type]
        lambda: br.record_skipped_tokens(np.bool_(False)),  # type: ignore[arg-type]
        lambda: br.record_skipped_tokens(-1),
        lambda: br.record_skipped_tokens(1.5),  # type: ignore[arg-type]
        lambda: br.record_skipped_tokens(1, allow_reprobe="yes"),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            bad_call()

    a10 = _apple10_hw()
    for bad_factory in (
        lambda: recommended_mtp_breaker_config(hw=a10, has_grammar=1),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, single_submission="no"),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, deferred_replay=1),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, apple10_nax=1),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw="bad"),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, codec=True),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, codec=""),
        lambda: recommended_mtp_breaker_config(hw=a10, codec="   "),
        lambda: recommended_mtp_breaker_config(hw=a10, hot_format=123),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, hot_format=""),
        lambda: recommended_mtp_breaker_config(hw=a10, k_cfg=True),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, k_cfg=0),
        lambda: recommended_mtp_breaker_config(hw=a10, dram_bw_gbs=True),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, dram_bw_gbs=0.0),
        lambda: recommended_mtp_breaker_config(hw=a10, dram_bw_gbs=-100.0),
        lambda: recommended_mtp_breaker_config(hw=a10, dram_bw_gbs=float("nan")),
        lambda: recommended_mtp_breaker_config(hw=a10, dram_bw_gbs=float("inf")),
        lambda: recommended_mtp_breaker_config(hw=a10, reprobe_after_tokens=True),  # type: ignore[arg-type]
        lambda: recommended_mtp_breaker_config(hw=a10, reprobe_after_tokens=0),
    ):
        with pytest.raises(ValueError):
            bad_factory()

    # numpy integer scalars accepted cleanly (not bool).
    assert math.isclose(
        recommended_mtp_breaker_config(hw=a10, k_cfg=np.int64(3)).min_tokens_per_round,
        2.15,
    )


# ---------------------------------------------------------------------------
# 5. End-to-end `fast-qwen4/mtp.py` integration on pure CPU
# ---------------------------------------------------------------------------


class _MiniTokenizer:
    def __init__(self, vocab_size: int = 128, eos_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.mapped_vocab_size = vocab_size
        self.eos_token_id = eos_id
        self.endoftext_id = eos_id
        self.stop_token_ids = frozenset({eos_id})
        self.sample_indices = None

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return " ".join(str(int(i)) for i in ids)


class _OneHotHead:
    def __init__(self, vocab_size: int) -> None:
        self.size = vocab_size
        self.sample_indices = None
        self.old_to_new = None
        # `lm_head_argmax_rows` expects a HeadRows-like callable; patch in fixture or encode directly.
        self.weight = mx.eye(vocab_size, dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return x


class _RotaryCheckedMtpCache:
    """Minimal B=1 MTP cache asserting strictly contiguous rotary positions (zero holes)."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.offsets = [0]
        self.rotary_positions: list[int] = []

    def trim(self, n: int, *, slot_ids: tuple[int, ...] = (0,)) -> int:
        _ = slot_ids
        drop = min(int(n), self.offsets[0])
        self.offsets[0] -= drop
        del self.rotary_positions[self.offsets[0] :]
        return drop


class _PhaseScriptedMtpModule:
    def __init__(self, vocab_size: int, draft_fn: Any) -> None:
        self.vocab_size = vocab_size
        self.draft_fn = draft_fn
        self.calls: list[int] = []

    def make_cache(self, capacity: int, batch_size: int = 1, dtype: Any = None, **_kw: Any) -> _RotaryCheckedMtpCache:
        _ = (batch_size, dtype)
        return _RotaryCheckedMtpCache(int(capacity))

    def __call__(
        self,
        emb: mx.array,
        streams: mx.array,
        *,
        cache: _RotaryCheckedMtpCache,
        position_ids: mx.array,
    ) -> tuple[mx.array, mx.array]:
        t = int(emb.shape[1])
        pos_list = [int(v) for v in np.asarray(position_ids, dtype=np.int32).reshape(-1).tolist()]
        for rp in pos_list:
            if cache.rotary_positions:
                assert rp == cache.rotary_positions[-1] + 1, (
                    f"MTP rotary hole detected: prev={cache.rotary_positions[-1]}, got={rp}"
                )
            cache.rotary_positions.append(rp)
        cache.offsets[0] += t
        self.calls.append(t)
        rows = []
        for rp in pos_list:
            tok_pred = int(self.draft_fn(rp))
            vec = np.full((self.vocab_size,), -4.0, dtype=np.float32)
            vec[tok_pred] = 8.0
            rows.append(vec)
        out = mx.array(np.stack(rows, axis=0)[None, :, :], dtype=mx.float32)
        return out, out


class _PhaseScriptedModel:
    """Deterministic `Qwen4LanguageModel` stub supporting `forward_hidden`, `forward_verify_mtp`, and `mtp`."""

    def __init__(
        self,
        *,
        prompt_len: int,
        schedule: list[int],
        draft_fn: Any,
        vocab_size: int = 128,
        eos_id: int = 0,
        omx_xort: dict[str, Any] | None = None,
        gdn_state_mode: str = "fp32",
    ) -> None:
        self.vocab_size = vocab_size
        self.active_vocab_size = vocab_size
        self.eos_id = eos_id
        self.prompt_len = prompt_len
        self.schedule = list(schedule)
        self.gdn_state_mode = gdn_state_mode
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=vocab_size,
            hc_count=1,
            layer_types=["linear_attention", "full_attention"],
            omx_xort=dict(omx_xort or {}),
            quantization={},
            num_key_value_heads=1,
            head_dim=8,
            indexer_head_dim=8,
            indexer_compress_ratio=4,
            eos_token_id=eos_id,
            eos_id=eos_id,
            bos_token_id=eos_id,
        )
        self.layers = [
            SimpleNamespace(ple=None, is_linear=True),
            SimpleNamespace(ple=None, is_linear=False),
        ]
        self.ple_embeddings: dict[int, Any] = {}
        self.sample_indices = None
        self._cold_lm_head = None
        self.lm_head = _OneHotHead(vocab_size)
        self.mtp = _PhaseScriptedMtpModule(vocab_size, draft_fn)
        self.verify_lens: list[int] = []
        self.forward_hidden_calls: int = 0

    def _activation_dtype(self) -> Any:
        return mx.float32

    def embed_tokens(self, arr: mx.array) -> mx.array:
        b, t = int(arr.shape[0]), int(arr.shape[1])
        return mx.zeros((b, t, self.vocab_size), dtype=mx.float32)

    def hyper_connection_mixer(self, streams: mx.array, exact: bool = True) -> mx.array:
        _ = exact
        return streams

    def _vec_for_abs_pos(self, abs_pos: int) -> tuple[np.ndarray, int]:
        # Feeding token at `abs_pos` predicts schedule[abs_pos + 1 - prompt_len].
        idx = abs_pos + 1 - self.prompt_len
        tok = self.schedule[idx] if 0 <= idx < len(self.schedule) else self.eos_id
        vec = np.full((self.vocab_size,), -4.0, dtype=np.float32)
        vec[tok] = 8.0
        return vec, int(tok)

    def make_cache(self, capacity: int) -> Any:
        qsa = BatchQSAKVCache(
            b_slots=1,
            cap=capacity,
            n_kv_heads=1,
            head_dim=8,
            index_head_dim=8,
            compress_ratio=4,
            dtype=mx.float32,
        )
        gdn = SimpleNamespace(state_mode=self.gdn_state_mode)
        return SimpleNamespace(layers=[gdn, qsa], ple_states={})

    def forward_hidden(
        self,
        inputs: mx.array,
        cache: Any = None,
        *,
        host_token_ids: Any = None,
        ple_embeds_override: Any = None,
        ple_packed_caches: Any = None,
        position_ids: Any = None,
        return_streams: bool = False,
    ) -> Any:
        _ = (host_token_ids, ple_embeds_override, ple_packed_caches)
        self.forward_hidden_calls += 1
        t = int(inputs.shape[1])
        qsa = cache.layers[1]
        start_pos = (
            int(np.asarray(position_ids).reshape(-1)[0])
            if position_ids is not None
            else int(qsa.offsets[0])
        )
        qsa.offsets[0] += t
        rows = [self._vec_for_abs_pos(start_pos + j)[0] for j in range(t)]
        arr = mx.array(np.stack(rows, axis=0)[None, :, :], dtype=mx.float32)
        return (arr, arr) if return_streams else arr

    def forward_verify_mtp(
        self,
        inputs: mx.array,
        cache: Any,
        *,
        position_ids: mx.array,
        host_token_ids: Any = None,
        ple_packed_caches: Any = None,
        exact_order: bool = True,
        deferred_replay: bool = False,
    ) -> Any:
        _ = (host_token_ids, ple_packed_caches, exact_order, deferred_replay)
        t = int(inputs.shape[1])
        self.verify_lens.append(t)
        qsa = cache.layers[1]
        saved_off = int(qsa.offsets[0])
        pos_list = [int(v) for v in np.asarray(position_ids, dtype=np.int32).reshape(-1).tolist()]
        rows = []
        ams = []
        for rp in pos_list:
            vec, tok = self._vec_for_abs_pos(rp)
            rows.append(vec)
            ams.append(tok)
        qsa.offsets[0] = saved_off + t
        arr = mx.array(np.stack(rows, axis=0)[None, :, :], dtype=mx.float32)
        am_mx = mx.array([ams], dtype=mx.int32)

        class _Tx:
            def commit(self, keep_count: int, committed_token_ids: Any = None) -> None:
                _ = committed_token_ids
                qsa.offsets[0] = saved_off + int(keep_count)

            def rollback(self) -> None:
                qsa.offsets[0] = saved_off

        return (arr, arr), am_mx, _Tx()

    def close(self) -> None:
        pass


def _make_state_and_tracker(
    eng: FastQwen4Engine,
    model: _PhaseScriptedModel,
    prompt: list[int],
    *,
    remaining_tokens: int,
    mtp_cap: int | None = None,
) -> tuple[Qwen4B1State, _MtpDraftTracker]:
    cap = len(prompt) + remaining_tokens + 32
    cache = model.make_cache(cap)
    cache.layers[1].offsets[0] = len(prompt)
    tr = _MtpDraftTracker(model, cap if mtp_cap is None else mtp_cap)  # type: ignore[arg-type]
    tr.cache.offsets[0] = len(prompt) - 1
    tr.cache.rotary_positions = list(range(len(prompt) - 1))
    seed_vec, _ = model._vec_for_abs_pos(len(prompt) - 1)
    seed = mx.array(seed_vec[None, None, :], dtype=mx.float32)
    st = Qwen4B1State(
        doc_index=0,
        phase="answer",
        cache=cache,
        next_position=len(prompt),
        last_streams=seed,
        context_ids=tuple(prompt),
        output_ids=(),
        remaining_tokens=remaining_tokens,
        grammar=None,
        matcher=None,
        rng=np.random.default_rng(0),
        temperature=0.0,
        top_p=1.0,
        stop_ids=eng.stop_ids,
        loop_abort=False,
        telemetry=None,
    )
    return st, tr


@pytest.mark.parametrize("min_rounds", [1, 4])
@pytest.mark.parametrize("reprobe_after", [None, 32])
def test_session_suffix_tree_survives_mtp_trip_when_suffix_verify_calls_zero(
    monkeypatch: pytest.MonkeyPatch, min_rounds: int, reprobe_after: int | None
) -> None:
    """When MTP trips with `suffix_verify_calls == 0`, `SessionSuffixTree` MUST survive for later matches."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        # Seed prompt with a verbatim body; start generation with a disjoint cold intro
        # so `suffix_verify_calls == 0` when MTP trips (both before and after `consec_suffix_misses >= 4`).
        anchor_prefix = [5, 6, 7, 8]
        verbatim_body = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
        cold_intro = [60 + i for i in range(10)]
        prompt = anchor_prefix + verbatim_body + [90, 91, 92, 93]
        schedule = cold_intro + anchor_prefix + verbatim_body + [tok.eos_token_id]

        model = _PhaseScriptedModel(
            prompt_len=len(prompt),
            schedule=schedule,
            draft_fn=lambda _rp: 120,  # always wrong -> trips MTP breaker immediately after min_rounds
        )
        cfg = MtpCircuitBreakerConfig(
            min_rounds=min_rounds,
            window_size=min_rounds,
            min_tokens_per_round=10.0,
            max_zero_accept_streak=min_rounds,
            reprobe_after_tokens=reprobe_after,
        )
        with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st, tr = _make_state_and_tracker(eng, model, prompt, remaining_tokens=64)
            sd = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=True)
            res = run_decode_mtp(
                eng,
                st,
                draft_k=3,
                mtp_tracker=tr,
                breaker_config=cfg,
                suffix_drafter=sd,
                preserve_session=False,
            )
            stats = dict(eng.last_mtp_stats)
        assert res.token_ids == cold_intro + anchor_prefix + verbatim_body
        assert res.finish_reason == "stop"
        assert stats["circuit_breaker_tripped"] is True
        assert stats["circuit_breaker_trip_round"] == min_rounds
        assert stats["suffix_rounds"] >= 1
        assert stats["suffix_accepted"] >= 1
        assert sd.total_tokens_streamed == 0  # ephemeral drafter still reset on exit
        assert tr.cache.rotary_positions == list(range(len(tr.cache.rotary_positions)))
    finally:
        mx.set_default_device(prev_dev)


def test_session_suffix_tree_still_hands_off_after_underperforming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once `suffix_verify_calls >= 1` and `consec_suffix_misses >= 4`, handoff drops to `_decode` cleanly."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        anchor_prefix = [5, 6, 7]
        prompt = anchor_prefix + [15, 16, 17, 18] + anchor_prefix[:-1]
        # Step 0 emits `anchor_prefix[-1]` so `draft_ctx` ends with `anchor_prefix`,
        # triggering suffix verification of `[15, 16, 17]` which diverges (0 accepted).
        cold_tail = [40 + i for i in range(16)]
        schedule = [anchor_prefix[-1]] + cold_tail + [tok.eos_token_id]
        model = _PhaseScriptedModel(
            prompt_len=len(prompt),
            schedule=schedule,
            draft_fn=lambda _rp: 120,
        )
        cfg = MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=1,
            min_tokens_per_round=10.0,
            max_zero_accept_streak=1,
            reprobe_after_tokens=None,
        )
        with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            decode_calls = 0
            orig_decode = eng._decode

            def _spy_decode(tid: int, c: Any) -> Any:
                nonlocal decode_calls
                decode_calls += 1
                return orig_decode(tid, c)

            eng._decode = _spy_decode  # type: ignore[method-assign]
            st, tr = _make_state_and_tracker(eng, model, prompt, remaining_tokens=64)
            sd = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=True)
            draft_calls_after_decode = 0
            orig_draft_tree = sd.draft_tree

            def _spy_draft_tree(*args: Any, **kwargs: Any) -> Any:
                nonlocal draft_calls_after_decode
                if decode_calls > 0:
                    draft_calls_after_decode += 1
                return orig_draft_tree(*args, **kwargs)

            sd.draft_tree = _spy_draft_tree  # type: ignore[method-assign]
            res = run_decode_mtp(
                eng,
                st,
                draft_k=3,
                mtp_tracker=tr,
                breaker_config=cfg,
                suffix_drafter=sd,
                preserve_session=False,
            )
            stats = dict(eng.last_mtp_stats)
        assert res.token_ids == [anchor_prefix[-1]] + cold_tail
        assert stats["suffix_rounds"] >= 1
        assert stats["circuit_breaker_tripped"] is True
        assert decode_calls >= 1
        assert draft_calls_after_decode == 0
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("probe_draft_k", [None, 1])
def test_e2e_half_open_reprobe_recovery_and_zero_rotary_holes(
    monkeypatch: pytest.MonkeyPatch, probe_draft_k: int | None
) -> None:
    """Two-phase stream: MTP trips on cold phase, cools down, re-probes, and recovers with zero rotary holes."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        prompt = [1, 2, 3, 4]
        gen_len = 48
        schedule = [10 + (i % 90) for i in range(gen_len)] + [tok.eos_token_id]

        # At MTP rotary pos `rp`, model.mtp predicts token at abs_pos `rp + 1`,
        # i.e. schedule[(rp + 1) + 1 - len(prompt)] = schedule[rp + 2 - len(prompt)].
        def _two_phase_draft(rp: int) -> int:
            idx = rp + 2 - len(prompt)
            if idx < 12 or idx >= gen_len:
                return 120  # mismatch during cold phase 1
            return schedule[idx]  # exact match during phase 2

        model = _PhaseScriptedModel(
            prompt_len=len(prompt),
            schedule=schedule,
            draft_fn=_two_phase_draft,
        )
        cfg = MtpCircuitBreakerConfig(
            min_rounds=2,
            window_size=4,
            min_tokens_per_round=2.15,
            max_zero_accept_streak=4,
            reprobe_after_tokens=10,
            probe_rounds=2,
            probe_draft_k=probe_draft_k,
            backoff_multiplier=2.0,
            max_reprobe_after_tokens=40,
            expected_draft_k=3,
        )
        with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st, tr = _make_state_and_tracker(eng, model, prompt, remaining_tokens=gen_len + 8)
            res = run_decode_mtp(
                eng,
                st,
                draft_k=3,
                mtp_tracker=tr,
                breaker_config=cfg,
                suffix_drafter=None,
            )
            stats = dict(eng.last_mtp_stats)
        assert res.token_ids == schedule[:-1]
        assert res.finish_reason == "stop"
        assert stats["circuit_breaker_trip_count"] == 1
        assert stats["circuit_breaker_reprobes"] == 1
        assert stats["circuit_breaker_recoveries"] == 1
        assert stats["circuit_breaker_state"] == "closed"
        assert stats["circuit_breaker_tripped"] is False
        assert stats["ordinary_steps"] >= 10
        assert tr.cache.rotary_positions == list(range(len(tr.cache.rotary_positions)))
        if probe_draft_k == 1:
            # First two rounds draft K=3 (verify len 4), then K=1 probe rounds (verify len 2), then K=3 again.
            assert model.verify_lens[:4] == [4, 4, 2, 2]
            assert 4 in model.verify_lens[4:]
    finally:
        mx.set_default_device(prev_dev)


def test_e2e_half_open_reprobe_failure_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Persistently wrong drafter re-trips on probe with `reprobe_failed` and bounded verify calls."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        prompt = [1, 2, 3]
        gen_len = 70
        schedule = [10 + (i % 90) for i in range(gen_len)] + [tok.eos_token_id]
        model = _PhaseScriptedModel(
            prompt_len=len(prompt),
            schedule=schedule,
            draft_fn=lambda _rp: 120,
        )
        cfg = MtpCircuitBreakerConfig(
            min_rounds=2,
            window_size=2,
            min_tokens_per_round=2.15,
            max_zero_accept_streak=4,
            reprobe_after_tokens=8,
            probe_rounds=1,
            backoff_multiplier=2.0,
            max_reprobe_after_tokens=32,
        )
        with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st, tr = _make_state_and_tracker(eng, model, prompt, remaining_tokens=gen_len + 8)
            res = run_decode_mtp(
                eng,
                st,
                draft_k=3,
                mtp_tracker=tr,
                breaker_config=cfg,
                suffix_drafter=None,
            )
            stats = dict(eng.last_mtp_stats)
        assert res.token_ids == schedule[:-1]
        assert stats["circuit_breaker_tripped"] is True
        assert stats["circuit_breaker_state"] == "open"
        assert stats["circuit_breaker_reason"] == "reprobe_failed"
        assert stats["circuit_breaker_recoveries"] == 0
        # 8 + 16 + 32 = 56 cooldown tokens -> 3 probes total across 60 tokens!
        assert stats["circuit_breaker_reprobes"] == 3
        assert stats["circuit_breaker_trip_count"] == 4
        assert stats["rounds"] == 5  # 2 initial + 3 single-round probes
        assert tr.cache.rotary_positions == list(range(len(tr.cache.rotary_positions)))
    finally:
        mx.set_default_device(prev_dev)


def test_e2e_adaptive_breaker_metadata_and_truncated_round_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto breaker pulls `deferred_replay` (`int8_ef4`) & `omx_xort` codec, and skips truncated `1/1`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    monkeypatch.setattr(mtp_mod, "probe_host_hardware", _apple10_hw)
    clear_mtp_probe_cache()
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        prompt = [1, 2, 3]
        schedule = [10, 11, 12, tok.eos_token_id]

        # A. deferred_replay (int8_ef4) vs eager fp32, and xort3_g128 vs baseline.
        thresholds: dict[str, float] = {}
        for label, gdn_mode, omx in (
            ("fp32_base", "fp32", {}),
            ("ef4_base", "int8_ef4", {}),
            ("fp32_xort3", "fp32", {"codec": "xort3_g128", "hot_format": "none"}),
        ):
            m = _PhaseScriptedModel(
                prompt_len=len(prompt),
                schedule=schedule,
                draft_fn=lambda rp: schedule[rp + 2 - len(prompt)]
                if 0 <= rp + 2 - len(prompt) < len(schedule)
                else 0,
                gdn_state_mode=gdn_mode,
                omx_xort=omx,
            )
            with FastQwen4Engine(model=m, tokenizer=tok, prefix_cache_mb=0) as eng:
                eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
                st, tr = _make_state_and_tracker(eng, m, prompt, remaining_tokens=3)
                run_decode_mtp(
                    eng,
                    st,
                    draft_k=3,
                    mtp_tracker=tr,
                    adaptive_circuit_breaker=True,
                )
                thresholds[label] = float(eng.last_mtp_stats["circuit_breaker_threshold"])
                assert eng.last_mtp_stats["deferred_replay"] is (gdn_mode == "int8_ef4")
                assert eng.last_mtp_stats["circuit_breaker_truncated_skipped"] >= 1
                assert eng.last_mtp_stats["circuit_breaker_tripped"] is False
        assert thresholds["ef4_base"] < thresholds["fp32_base"] < thresholds["fp32_xort3"]
    finally:
        clear_mtp_probe_cache()
        mx.set_default_device(prev_dev)


def test_e2e_reprobe_degrades_cleanly_without_return_streams_or_mtp_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-probe stays safe (100% parity, zero rotary holes) if `forward_hidden` lacks `return_streams` or MTP cache fills."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        prompt = [1, 2, 3]
        schedule = [10 + i for i in range(25)] + [tok.eos_token_id]
        cfg = MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=1,
            min_tokens_per_round=2.5,
            max_zero_accept_streak=1,
            reprobe_after_tokens=4,
            probe_rounds=1,
        )

        # A. Legacy `forward_hidden` without `return_streams` kwarg.
        class _NoStreamsModel(_PhaseScriptedModel):
            def forward_hidden(
                self,
                inputs: mx.array,
                cache: Any = None,
                *,
                host_token_ids: Any = None,
                ple_embeds_override: Any = None,
                ple_packed_caches: Any = None,
                position_ids: Any = None,
            ) -> Any:
                return super().forward_hidden(
                    inputs,
                    cache,
                    host_token_ids=host_token_ids,
                    ple_embeds_override=ple_embeds_override,
                    ple_packed_caches=ple_packed_caches,
                    position_ids=position_ids,
                    return_streams=False,
                )

        m_ns = _NoStreamsModel(prompt_len=len(prompt), schedule=schedule, draft_fn=lambda _rp: 120)
        with FastQwen4Engine(model=m_ns, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st, tr = _make_state_and_tracker(eng, m_ns, prompt, remaining_tokens=32)
            res_ns = run_decode_mtp(eng, st, draft_k=2, mtp_tracker=tr, breaker_config=cfg)
            st_ns = dict(eng.last_mtp_stats)
        assert res_ns.token_ids == schedule[:-1]
        assert st_ns["circuit_breaker_tripped"] is True
        assert st_ns["circuit_breaker_reprobes"] == 0
        assert tr.cache.rotary_positions == list(range(len(tr.cache.rotary_positions)))

        # B. Tight `mtp_cap` that exhausts during cooldown.
        m_tight = _PhaseScriptedModel(prompt_len=len(prompt), schedule=schedule, draft_fn=lambda _rp: 120)
        with FastQwen4Engine(model=m_tight, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st2, tr2 = _make_state_and_tracker(
                eng, m_tight, prompt, remaining_tokens=32, mtp_cap=len(prompt) + 3
            )
            res_t = run_decode_mtp(eng, st2, draft_k=2, mtp_tracker=tr2, breaker_config=cfg)
            st_t = dict(eng.last_mtp_stats)
        assert res_t.token_ids == schedule[:-1]
        assert st_t["circuit_breaker_tripped"] is True
        assert st_t["circuit_breaker_state"] == "open"
        assert 1 not in m_tight.verify_lens
        assert tr2.cache.rotary_positions == list(range(len(tr2.cache.rotary_positions)))
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 6. Blind-review regression tests (NumPy 2 bool, cross-family BW, omx_xort_v1,
#    L5 box_bits, mid-probe exhaustion, huge bpw/int overflow, p=1/3, JSON FF)
# ---------------------------------------------------------------------------


def test_numpy2_bool_rejected_on_floats_and_accepted_on_bool_flags() -> None:
    """NumPy 2 `np.bool_.__name__ == 'bool'` must be rejected for float/int fields & accepted for bool flags."""
    assert DEFAULT_REPROBE_AFTER_TOKENS == 32
    assert hasattr(mtp_mod, "DEFAULT_REPROBE_AFTER_TOKENS")
    for bval in (np.bool_(True), np.bool_(False)):
        for kw in (
            {"min_tokens_per_round": bval},
            {"backoff_multiplier": bval},
            {"min_probe_tokens_per_round": bval},
            {"min_rounds": bval},
            {"reprobe_after_tokens": bval},
            {"expected_draft_k": bval},
        ):
            with pytest.raises(ValueError):
                MtpCircuitBreakerConfig(**kw)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            recommended_mtp_breaker_config(hw=_apple10_hw(), dram_bw_gbs=bval)  # type: ignore[arg-type]

        # `hw["dram_bw_gbs"] = np.bool_` is safely ignored (falls back to baseline / brand).
        hw_bad_bw = {"system": "Darwin", "machine": "arm64", "gpu_family": "Apple9", "dram_bw_gbs": bval}
        assert recommended_mtp_breaker_config(hw=hw_bad_bw).min_tokens_per_round == 1.80

        # Bool flags accept `np.bool_`.
        cfg = recommended_mtp_breaker_config(
            hw=_apple10_hw(),
            has_grammar=bval,  # type: ignore[arg-type]
            single_submission=bval,  # type: ignore[arg-type]
            deferred_replay=bval,  # type: ignore[arg-type]
            apple10_nax=np.bool_(True),  # type: ignore[arg-type]
        )
        assert cfg.min_tokens_per_round >= 1.05
        br = MtpCircuitBreaker(MtpCircuitBreakerConfig(reprobe_after_tokens=4))
        br.observe(3, 1, allow_trip=bval)  # type: ignore[arg-type]
        br.record_skipped_tokens(1, allow_reprobe=bval)  # type: ignore[arg-type]


def test_cross_family_dram_bw_not_borrowed_on_apple10_nax_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overriding `apple10_nax` must never borrow cross-family or live-host DRAM BW."""
    import fast_shared.mtp_breaker as br_mod

    m4_pro = _apple9_hw(brand="Apple M4 Pro")
    m5 = _apple10_hw(brand="Apple M5")
    m5_max = _apple10_hw(brand="Apple M5 Max")
    monkeypatch.setattr(br_mod, "probe_host_hardware", lambda: m4_pro)
    monkeypatch.setattr(mtp_mod, "probe_host_hardware", lambda: m4_pro)
    clear_mtp_breaker_hw_cache()
    clear_mtp_probe_cache()
    try:
        # Cross-family / live-host overrides stay at exact unshifted baselines.
        assert recommended_mtp_breaker_config(apple10_nax=True).min_tokens_per_round == 2.15
        assert recommended_mtp_breaker_config(apple10_nax=True, hw=m4_pro).min_tokens_per_round == 2.15
        assert recommended_mtp_breaker_config(apple10_nax=False, hw=m5).min_tokens_per_round == 1.90
        assert qwen4_recommended_breaker_config(apple10_nax=True).min_tokens_per_round == 2.15
        assert qwen4_recommended_breaker_config(apple10_nax=True, hw=m4_pro).min_tokens_per_round == 2.15
        assert qwen4_recommended_breaker_config(apple10_nax=False, hw=m5).min_tokens_per_round == 1.90

        # Same-family explicit `hw` (and explicit `dram_bw_gbs`) still applies BW adjustment.
        assert recommended_mtp_breaker_config(apple10_nax=True, hw=m5_max).min_tokens_per_round > 2.15
        assert recommended_mtp_breaker_config(apple10_nax=True, hw=m4_pro, dram_bw_gbs=614.0).min_tokens_per_round > 2.15

        # Without `apple10_nax` override, `qwen4_recommended_breaker_config` still honors `mtp.probe_host_hardware`.
        assert qwen4_recommended_breaker_config().min_tokens_per_round == 1.80
        monkeypatch.setattr(mtp_mod, "probe_host_hardware", lambda: m5_max)
        clear_mtp_probe_cache()
        assert qwen4_recommended_breaker_config().min_tokens_per_round > 2.15
    finally:
        clear_mtp_breaker_hw_cache()
        clear_mtp_probe_cache()


def test_resolve_model_codec_metadata_omx_xort_v1_l5_box_bits_and_mocks() -> None:
    """Real `omx_xort_v1` schema (no `codec` key), `_l5_load_stats` `box_bits`, and `MagicMock`/`None`."""
    a10 = _apple10_hw()

    # Real omx_xort_v1: no `codec` key, `_xort_load_stats is None`, `config.quantization={"bits": 4}`.
    m_v1 = SimpleNamespace(
        config=SimpleNamespace(
            omx_xort={"format": "omx_xort_v1", "hot_format": "affine_q4_g64", "xort_L": 12},
            quantization={"bits": 4},
        ),
        _xort_load_stats=None,
    )
    assert _resolve_model_codec_metadata(m_v1) == ("xort_g128", "affine_q4_g64")
    t_v1 = recommended_mtp_breaker_config(hw=a10, codec="xort_g128", hot_format="affine_q4_g64").min_tokens_per_round
    t_q4 = recommended_mtp_breaker_config(hw=a10, codec="q4", hot_format="affine_q4_g64").min_tokens_per_round
    assert t_v1 > t_q4 == 2.15  # skipped quantization fallthrough (3.2 bpw vs 4.0 bpw)

    # `xort_L` alone and `cold_format` precedence.
    m_xl = SimpleNamespace(config=SimpleNamespace(omx_xort={"xort_L": 14, "hot_format": "none"}))
    assert _resolve_model_codec_metadata(m_xl) == ("xort_g128", "none")
    m_cf = SimpleNamespace(
        config=SimpleNamespace(
            omx_xort={"format": "omx_xort_v1", "cold_format": "xort3_g128", "codec": "xort2", "hot_format": "none"}
        )
    )
    assert _resolve_model_codec_metadata(m_cf) == ("xort3_g128", "none")

    # `_l5_load_stats`: explicit `codec` first, else `box_bits` -> `max(1, bb - 1)` bpw, else `l5_box_g64`.
    m_l5_codec = SimpleNamespace(config=SimpleNamespace(), _l5_load_stats={"codec": "l5_d8_g128_3bpw", "box_bits": 5})
    assert _resolve_model_codec_metadata(m_l5_codec) == ("l5_d8_g128_3bpw", None)

    m_l5_b4 = SimpleNamespace(config=SimpleNamespace(), _l5_load_stats={"box_bits": 4})
    c4, h4 = _resolve_model_codec_metadata(m_l5_b4)
    assert (c4, h4) == ("l5_box_3bpw", None)
    assert (
        recommended_mtp_breaker_config(hw=a10, codec=c4).min_tokens_per_round
        == recommended_mtp_breaker_config(hw=a10, codec="xort3_g128").min_tokens_per_round
        > 2.15
    )

    m_l5_b5 = SimpleNamespace(config=SimpleNamespace(), _l5_load_stats={"box_bits": 5})
    c5, h5 = _resolve_model_codec_metadata(m_l5_b5)
    assert (c5, h5) == ("l5_box_4bpw", None)
    assert recommended_mtp_breaker_config(hw=a10, codec=c5).min_tokens_per_round == 2.15

    # Invalid `box_bits` (bool / 0) does not produce a bogus codec or fall back to `l5_box_g64`.
    assert _resolve_model_codec_metadata(SimpleNamespace(config=SimpleNamespace(), _l5_load_stats={"box_bits": True, "loaded_l5_layer_count": 4})) == (None, None)
    assert _resolve_model_codec_metadata(SimpleNamespace(config=SimpleNamespace(), _l5_load_stats={"box_bits": 0, "loaded_l5_layer_count": 4})) == (None, None)

    # `MagicMock` and `None` return `(None, None)` cleanly.
    assert _resolve_model_codec_metadata(None) == (None, None)
    assert _resolve_model_codec_metadata(MagicMock()) == (None, None)


def test_bad_bpw_and_huge_int_overflow_guards_and_exact_one_third() -> None:
    """Zero/huge bpw degrade neutrally; `10**400` never raises `OverflowError`; exact `p=1/3` passes."""
    a10 = _apple10_hw()
    for neutral_codec in ("e8_0bpw", "l5_box_0bpw", ("9" * 310) + "bpw", "q" + ("9" * 5000)):
        assert recommended_mtp_breaker_config(hw=a10, codec=neutral_codec).min_tokens_per_round == 2.15

    huge = 10**400
    for kw in (
        {"min_tokens_per_round": huge},
        {"backoff_multiplier": huge},
        {"min_probe_tokens_per_round": huge},
    ):
        with pytest.raises(ValueError):
            MtpCircuitBreakerConfig(**kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        recommended_mtp_breaker_config(hw=a10, dram_bw_gbs=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        recommended_mtp_breaker_config(hw=a10, k_cfg=huge)

    # Huge `hw["dram_bw_gbs"]` is ignored cleanly instead of raising OverflowError.
    hw_huge = {"system": "Darwin", "machine": "arm64", "gpu_family": "Apple10", "supports_apple10_nax": True, "dram_bw_gbs": huge}
    assert recommended_mtp_breaker_config(hw=hw_huge).min_tokens_per_round == 2.15

    # Exact integer ceil backoff on `reprobe_after_tokens = 10**400` (no `OverflowError`).
    br_huge = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=1,
            min_tokens_per_round=3.0,
            max_zero_accept_streak=2,
            reprobe_after_tokens=huge,
            probe_rounds=1,
            backoff_multiplier=1.5,
            max_reprobe_after_tokens=2 * huge,
        )
    )
    assert br_huge.observe(3, 0) is True
    assert br_huge.current_cooldown == huge
    assert br_huge.record_skipped_tokens(huge) is True
    assert br_huge.observe(3, 0) is True
    assert br_huge.current_cooldown == (huge * 3 + 1) // 2
    assert br_huge.record_skipped_tokens(br_huge.current_cooldown) is True
    assert br_huge.observe(3, 0) is True
    assert br_huge.current_cooldown == 2 * huge

    # `abort_reprobe` returns to `open` without increasing backoff and validates reason.
    assert br_huge.record_skipped_tokens(2 * huge) is True
    assert br_huge.abort_reprobe("mtp_exhausted") is True
    assert br_huge.state == "open" and br_huge.tripped is True
    assert br_huge.trip_reason == "mtp_exhausted" and br_huge.last_trip_reason == "mtp_exhausted"
    assert br_huge.current_cooldown == huge  # apply_backoff=False
    assert br_huge.abort_reprobe("mtp_exhausted") is False  # no-op when already open
    with pytest.raises(ValueError):
        br_huge.abort_reprobe("")

    # Huge `k_ref` in `_horizon_adjusted_probe_threshold` completes in O(1) without overflow.
    assert 1.0 < _horizon_adjusted_probe_threshold(1.5, k_ref=huge, probe_k=1) <= 1.5

    # Exact `p = 1/3` (`E_3(1/3) = 40/27` -> `E_1(1/3) = 4/3`): probe TPR `4/3` passes cleanly!
    thr_one_third = _horizon_adjusted_probe_threshold(40.0 / 27.0, k_ref=3, probe_k=1)
    assert thr_one_third <= 4.0 / 3.0
    assert math.isclose(thr_one_third, 4.0 / 3.0, rel_tol=1e-12, abs_tol=1e-12)
    br_third = MtpCircuitBreaker(
        MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=1,
            min_tokens_per_round=40.0 / 27.0,
            max_zero_accept_streak=4,
            reprobe_after_tokens=4,
            probe_rounds=3,
            probe_draft_k=1,
            expected_draft_k=3,
        )
    )
    assert br_third.observe(3, 0) is True
    assert br_third.record_skipped_tokens(4) is True
    # `[2, 1, 1]` -> mean `4/3` -> must pass and recover to `closed`.
    assert br_third.observe(1, 1) is False
    assert br_third.observe(1, 0) is False
    assert br_third.observe(1, 0) is False
    assert br_third.state == "closed" and br_third.recovery_count == 1


def test_e2e_mid_probe_mtp_exhaustion_aborts_to_fast_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `probe_rounds=2` fills the MTP tracker on probe round 1, abort back to `open` fast decode."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        prompt = [1 + (i % 10) for i in range(20)]  # init MTP offset = 19 (> 16 min cap)
        schedule = [20 + i for i in range(20)] + [tok.eos_token_id]
        # 19 (prompt-1) + 1 (round 1) + 4 (cooldown) + 1 (probe round 1) = 25 -> exact exhaustion!
        cfg = MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=2,
            min_tokens_per_round=2.5,
            max_zero_accept_streak=4,
            reprobe_after_tokens=4,
            probe_rounds=2,
            probe_draft_k=1,
            expected_draft_k=2,
        )
        model = _PhaseScriptedModel(prompt_len=len(prompt), schedule=schedule, draft_fn=lambda _rp: 120)
        with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            decode_calls = 0
            orig_decode = eng._decode

            def _spy_decode(tid: int, c: Any) -> Any:
                nonlocal decode_calls
                decode_calls += 1
                return orig_decode(tid, c)

            eng._decode = _spy_decode  # type: ignore[method-assign]
            st, tr = _make_state_and_tracker(eng, model, prompt, remaining_tokens=32, mtp_cap=25)
            res = run_decode_mtp(eng, st, draft_k=2, mtp_tracker=tr, breaker_config=cfg)
            stats = dict(eng.last_mtp_stats)
        assert res.token_ids == schedule[:-1]
        assert stats["circuit_breaker_reprobes"] == 1
        assert stats["circuit_breaker_recoveries"] == 0
        assert stats["circuit_breaker_state"] == "open"
        assert stats["circuit_breaker_tripped"] is True
        assert stats["circuit_breaker_reason"] == "mtp_exhausted"
        assert stats["circuit_breaker_last_reason"] == "mtp_exhausted"
        assert model.verify_lens == [3, 2]  # round 1 (K=2) + probe round 1 (K=1); zero k0 spin!
        assert decode_calls >= 10
        assert tr.cache.rotary_positions == list(range(len(tr.cache.rotary_positions)))
    finally:
        mx.set_default_device(prev_dev)


class _MiniMatcher:
    def __init__(self, *, ff_schedule: dict[int, list[int]] | None = None, stop_after: int = 100) -> None:
        self.ff_schedule = dict(ff_schedule or {})
        self.stop_after = int(stop_after)
        self.consumed: list[int] = []

    def is_stopped(self) -> bool:
        return len(self.consumed) >= self.stop_after

    def is_accepting(self) -> bool:
        return self.is_stopped()

    def validate_tokens(self, tokens: list[int]) -> bool:
        return all(int(t) >= 0 for t in tokens)

    def consume_token(self, tok: int) -> bool:
        if int(tok) < 0:
            return False
        self.consumed.append(int(tok))
        return True

    def try_consume_tokens(self, tokens: list[int]) -> int:
        for tok in tokens:
            self.consumed.append(int(tok))
        return len(tokens)

    def rollback(self, count: int) -> None:
        if count > 0:
            del self.consumed[-count:]

    def compute_ff_tokens(self) -> list[int]:
        return list(self.ff_schedule.get(len(self.consumed), []))


def test_e2e_constrained_json_ff_chunk_catchup_and_suffix_standby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constrained mode preserves multi-token FF chunk catch-up across re-probe and `suffix_standby`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )

    def _fake_topk(row: mx.array, _head: Any, k: int = 16) -> mx.array:
        top = int(mx.argmax(row.reshape(-1)).item())
        return mx.array([top] + [((top + i) % 120) + 1 for i in range(1, min(k, 4))], dtype=mx.int32)

    monkeypatch.setattr(mtp_mod, "lm_head_topk_row", _fake_topk)
    helper_stub = SimpleNamespace(
        upfront_ff=(),
        pick_valid_token=lambda _m, _adj, argmax, **_kw: (int(argmax), False),
    )
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)

        # A. Multi-token FF splice (len 3) inside `breaker_handoff` with re-probe enabled -> zero rotary holes + recovery.
        prompt = [1, 2, 3, 4]
        schedule = [10 + i for i in range(30)] + [tok.eos_token_id]

        def _draft_a(rp: int) -> int:
            idx = rp + 2 - len(prompt)
            return 120 if idx < 8 or idx >= 30 else schedule[idx]

        # After step 0 consumes idx 0 (len=1) and round 1 mismatches idx 1 (len=2),
        # splice 2 forced tokens [schedule[2], schedule[3]] -> pending_tokens has length 3 in breaker_handoff.
        matcher_a = _MiniMatcher(ff_schedule={2: [schedule[2], schedule[3]]}, stop_after=24)
        m_a = _PhaseScriptedModel(prompt_len=len(prompt), schedule=schedule, draft_fn=_draft_a)
        cfg_a = MtpCircuitBreakerConfig(
            min_rounds=1,
            window_size=2,
            min_tokens_per_round=2.2,
            max_zero_accept_streak=4,
            reprobe_after_tokens=6,
            probe_rounds=1,
            expected_draft_k=2,
        )
        with FastQwen4Engine(model=m_a, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st_a, tr_a = _make_state_and_tracker(eng, m_a, prompt, remaining_tokens=40)
            st_a = replace(st_a, grammar=helper_stub, matcher=matcher_a)
            res_a = run_decode_mtp(
                eng, st_a, draft_k=2, mtp_tracker=tr_a, breaker_config=cfg_a, ff_splice=True
            )
            stats_a = dict(eng.last_mtp_stats)
        assert res_a.token_ids == schedule[:24]
        assert stats_a["ff_spliced"] >= 2
        assert stats_a["circuit_breaker_reprobes"] >= 1
        assert stats_a["circuit_breaker_recoveries"] == 1
        assert stats_a["circuit_breaker_state"] == "closed"
        assert tr_a.cache.rotary_positions == list(range(len(tr_a.cache.rotary_positions)))

        # B. Constrained mode `suffix_standby`: cold intro trips breaker (`suffix_verify_calls == 0`),
        #    then verbatim JSON span wakes `SessionSuffixTree` from `breaker_handoff`.
        anchor = [5, 6, 7, 8]
        verbatim = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
        cold = [60 + i for i in range(8)]
        prompt_b = anchor + verbatim + [90, 91, 92, 93]
        schedule_b = cold + anchor + verbatim + [tok.eos_token_id]
        matcher_b = _MiniMatcher(stop_after=len(schedule_b) - 1)
        m_b = _PhaseScriptedModel(prompt_len=len(prompt_b), schedule=schedule_b, draft_fn=lambda _rp: 120)
        cfg_b = MtpCircuitBreakerConfig(
            min_rounds=4,
            window_size=4,
            min_tokens_per_round=10.0,
            max_zero_accept_streak=4,
            reprobe_after_tokens=None,
        )
        with FastQwen4Engine(model=m_b, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st_b, tr_b = _make_state_and_tracker(eng, m_b, prompt_b, remaining_tokens=64)
            st_b = replace(st_b, grammar=helper_stub, matcher=matcher_b)
            sd_b = SessionSuffixTree(max_bytes=256 * 1024, min_ngram=3, adaptive_gate=True)
            res_b = run_decode_mtp(
                eng,
                st_b,
                draft_k=2,
                mtp_tracker=tr_b,
                breaker_config=cfg_b,
                suffix_drafter=sd_b,
                preserve_session=False,
            )
            stats_b = dict(eng.last_mtp_stats)
        assert res_b.token_ids == schedule_b[:-1]
        assert stats_b["mode"] == "constrained_walker"
        assert stats_b["circuit_breaker_tripped"] is True
        assert stats_b["suffix_rounds"] >= 1
        assert stats_b["suffix_accepted"] >= 1
        assert sd_b.total_tokens_streamed == 0
    finally:
        mx.set_default_device(prev_dev)



# ---------------------------------------------------------------------------
# 7. fs-riwi: Apple9 MoE breaker floor (>= 2.15) & K=3 draft calibration
# ---------------------------------------------------------------------------


def test_fs_riwi_is_moe_apple9_breaker_and_legacy_bit_exact() -> None:
    """`is_moe=True` raises Apple9 two_sync_staged to >= 2.15; `is_moe=False` stays bit-identical."""
    a9 = _apple9_hw()
    a10 = _apple10_hw()
    unk = _unknown_hw()

    # Apple9 MoE two_sync_staged base_tpr >= 2.15 at default/K=3 and calibrated across K in {1..4}.
    a9_moe_staged = recommended_mtp_breaker_config(
        has_grammar=False, single_submission=False, hw=a9, is_moe=True
    )
    a9_moe_single = recommended_mtp_breaker_config(
        has_grammar=False, single_submission=True, hw=a9, is_moe=True
    )
    a9_moe_json_staged = recommended_mtp_breaker_config(
        has_grammar=True, single_submission=False, hw=a9, is_moe=True
    )
    a9_moe_json_single = recommended_mtp_breaker_config(
        has_grammar=True, single_submission=True, hw=a9, is_moe=True
    )
    assert a9_moe_staged.min_tokens_per_round == 2.15
    assert a9_moe_single.min_tokens_per_round == 1.90
    assert a9_moe_json_staged.min_tokens_per_round == 1.55
    assert a9_moe_json_single.min_tokens_per_round == 1.45
    assert (
        1.0
        < a9_moe_json_single.min_tokens_per_round
        < a9_moe_json_staged.min_tokens_per_round
        < a9_moe_single.min_tokens_per_round
        < a9_moe_staged.min_tokens_per_round
    )

    # Apple9 MoE k_cfg horizon calibration (k_ref=3, k_step=0.25): K=2->1.90, K=3->2.15, K=4->2.40.
    ks_a9_moe = [
        recommended_mtp_breaker_config(
            has_grammar=False, single_submission=False, hw=a9, k_cfg=k, is_moe=True
        ).min_tokens_per_round
        for k in (1, 2, 3, 4)
    ]
    assert ks_a9_moe == [1.65, 1.90, 2.15, 2.40]

    # Legacy non-MoE (`is_moe=False` and omitted default) stays bit-identical across all modes.
    expected_legacy = {
        ("a9", False, False, None): 1.80,
        ("a9", False, True, None): 1.65,
        ("a9", False, False, 4): 1.80,
        ("a9", False, False, 3): 1.65,
        ("a9", True, False, None): 1.55,
        ("a9", True, True, None): 1.45,
        ("a10", False, False, None): 2.15,
        ("a10", False, True, None): 1.90,
        ("a10", True, False, None): 1.75,
        ("a10", True, True, None): 1.60,
        ("unk", False, False, None): 1.90,
        ("unk", False, True, None): 1.80,
        ("unk", True, False, None): 1.60,
        ("unk", True, True, None): 1.50,
    }
    hw_map = {"a9": a9, "a10": a10, "unk": unk}
    for (tag, has_g, ssub, kc), exp in expected_legacy.items():
        cfg_default = recommended_mtp_breaker_config(
            has_grammar=has_g, single_submission=ssub, hw=hw_map[tag], k_cfg=kc
        )
        cfg_false = recommended_mtp_breaker_config(
            has_grammar=has_g, single_submission=ssub, hw=hw_map[tag], k_cfg=kc, is_moe=False
        )
        assert cfg_default == cfg_false
        assert cfg_default.min_tokens_per_round == exp

    # Apple10 is already MoE-calibrated, so `is_moe=True` matches `is_moe=False`.
    for has_g in (False, True):
        for ssub in (False, True):
            for kc in (None, 2, 3, 4):
                assert recommended_mtp_breaker_config(
                    has_grammar=has_g, single_submission=ssub, hw=a10, k_cfg=kc, is_moe=True
                ) == recommended_mtp_breaker_config(
                    has_grammar=has_g, single_submission=ssub, hw=a10, k_cfg=kc, is_moe=False
                )

    # Strict bool validation for `is_moe` (accepts np.bool_, rejects ints/strings/None).
    assert (
        recommended_mtp_breaker_config(hw=a9, is_moe=np.bool_(True)).min_tokens_per_round  # type: ignore[arg-type]
        == 2.15
    )
    assert (
        recommended_mtp_breaker_config(hw=a9, is_moe=np.bool_(False)).min_tokens_per_round  # type: ignore[arg-type]
        == 1.80
    )
    for bad_moe in (1, 0, "true", None, 1.0):
        with pytest.raises(ValueError):
            recommended_mtp_breaker_config(hw=a9, is_moe=bad_moe)  # type: ignore[arg-type]

    # `fast_qwen4.mtp.recommended_mtp_breaker_config` forwards `is_moe` identically.
    assert qwen4_recommended_breaker_config(hw=a9, is_moe=True) == a9_moe_staged
    assert qwen4_recommended_breaker_config(hw=a9, is_moe=False) == recommended_mtp_breaker_config(
        hw=a9, is_moe=False
    )

    # `recommended_mtp_draft_k` selection on Apple9 vs Apple10 vs unknown vs B != 1.
    assert recommended_mtp_draft_k(1, has_grammar=False, hw=a9) == 3
    assert recommended_mtp_draft_k(1, has_grammar=True, hw=a9) == 3
    assert recommended_mtp_draft_k(1, has_grammar=False, hw=a10) == 3
    assert recommended_mtp_draft_k(1, has_grammar=True, hw=a10) == 3
    assert recommended_mtp_draft_k(1, has_grammar=False, hw=unk) == 0
    assert recommended_mtp_draft_k(2, has_grammar=False, hw=a9) == 0
    assert recommended_mtp_draft_k(16, has_grammar=False, hw=a9) == 0


def test_fs_riwi_e2e_qwen4_apple9_two_sync_staged_passes_is_moe_and_trips_prose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fast_qwen4.mtp._iter_decode_mtp` passes `is_moe=True` on Apple9 two_sync_staged (threshold=2.15)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(
        mtp_mod,
        "lm_head_argmax_rows",
        lambda rows, _head: mx.argmax(rows, axis=-1).astype(mx.int32),
    )
    monkeypatch.setattr(mtp_mod, "probe_host_hardware", _apple9_hw)
    clear_mtp_probe_cache()
    try:
        tok = _MiniTokenizer(vocab_size=128, eos_id=0)
        prompt = [1, 2, 3]
        gen_len = 36
        schedule = [10 + (i % 90) for i in range(gen_len)] + [tok.eos_token_id]

        # A. Low-accept prose drafter (~2.0 TPR: accepts 1 of 3 draft tokens per round).
        #    Previously slipped past Apple9 legacy 1.80 floor; MUST trip under is_moe=True (2.15)!
        def _prose_192_draft(rp: int) -> int:
            idx = rp + 2 - len(prompt)
            if 0 <= idx < gen_len and (idx % 2 == 1):
                return schedule[idx]
            return 120

        m_prose = _PhaseScriptedModel(
            prompt_len=len(prompt),
            schedule=schedule,
            draft_fn=_prose_192_draft,
        )
        # Attach a host-backed (non-device-readable) PLE layer so mode == "two_sync_staged".
        m_prose.layers[0].ple = object()
        m_prose.ple_embeddings = {0: SimpleNamespace(is_device_readable=False)}

        with FastQwen4Engine(model=m_prose, tokenizer=tok, prefix_cache_mb=0) as eng:
            eng._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st, tr = _make_state_and_tracker(eng, m_prose, prompt, remaining_tokens=gen_len + 4)
            res = run_decode_mtp(
                eng,
                st,
                draft_k=recommended_mtp_draft_k(1, has_grammar=False),
                mtp_tracker=tr,
                adaptive_circuit_breaker=True,
            )
            stats = dict(eng.last_mtp_stats)
        assert res.token_ids == schedule[:-1]
        assert stats["mode"] == "two_sync_staged"
        assert stats["draft_k"] == 3
        assert stats["circuit_breaker_threshold"] == 2.15
        assert stats["circuit_breaker_tripped"] is True
        assert stats["circuit_breaker_last_reason"] in ("below_breakeven", "reprobe_failed")
        assert stats["ordinary_steps"] > 0

        # B. High-accept code drafter (3/3 accept -> 4.0 TPR >= 2.15) stays closed on Apple9!
        def _code_high_draft(rp: int) -> int:
            idx = rp + 2 - len(prompt)
            return schedule[idx] if 0 <= idx < gen_len else 0

        m_code = _PhaseScriptedModel(
            prompt_len=len(prompt),
            schedule=schedule,
            draft_fn=_code_high_draft,
        )
        m_code.layers[0].ple = object()
        m_code.ple_embeddings = {0: SimpleNamespace(is_device_readable=False)}

        with FastQwen4Engine(model=m_code, tokenizer=tok, prefix_cache_mb=0) as eng_c:
            eng_c._choose = lambda h, *_a, **_kw: (int(mx.argmax(h.reshape(-1)).item()), None)  # type: ignore[method-assign]
            st_c, tr_c = _make_state_and_tracker(eng_c, m_code, prompt, remaining_tokens=gen_len + 4)
            res_c = run_decode_mtp(
                eng_c,
                st_c,
                draft_k=recommended_mtp_draft_k(1, has_grammar=False),
                mtp_tracker=tr_c,
                adaptive_circuit_breaker=True,
            )
            stats_c = dict(eng_c.last_mtp_stats)
        assert res_c.token_ids == schedule[:-1]
        assert stats_c["mode"] == "two_sync_staged"
        assert stats_c["draft_k"] == 3
        assert stats_c["circuit_breaker_threshold"] == 2.15
        assert stats_c["circuit_breaker_tripped"] is False
        assert stats_c["circuit_breaker_trip_count"] == 0
    finally:
        clear_mtp_probe_cache()
        mx.set_default_device(prev_dev)
