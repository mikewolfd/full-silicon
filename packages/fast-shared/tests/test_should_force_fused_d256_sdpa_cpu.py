"""Pure-CPU unit tests for unified `should_force_fused_d256_sdpa` and all 4 wired SDPA dispatch sites (`fs-jkxx`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

import fast_shared.hw_check as hw_check
from fast_shared.hw_check import should_force_fused_d256_sdpa
from fast_shared.kv_quant import QuantizedKVCache, _sdpa_prefill_maybe_qtiled

LQ_BOUNDARIES: tuple[int, ...] = (1, 4, 5, 8, 9, 16, 64, 128, 256, 512)


def _expected_two_regime(q_len: int, gqa: int) -> bool:
    return (q_len * gqa <= 32) or (q_len >= 128)


# ---------------------------------------------------------------------------
# 1. Core `should_force_fused_d256_sdpa` predicate boundary matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gqa", (4, 8))
@pytest.mark.parametrize("q_len", LQ_BOUNDARIES)
def test_should_force_fused_d256_sdpa_apple10_boundaries_cpu(gqa: int, q_len: int) -> None:
    expected = _expected_two_regime(q_len, gqa)
    for dev_gen in (
        "Apple10",
        "apple10",
        "Apple10+",
        "Apple M5",
        "Apple M5 Pro",
        "Apple M5 Max",
        "M5",
        "M6",
        "applegpu_g17",
        "applegpu_g17g",
        "applegpu_g17s",
        "applegpu_g17d",
        10,
        11,
        True,
    ):
        assert should_force_fused_d256_sdpa(q_len, gqa, 256, device_gen=dev_gen) is expected, (
            f"Mismatch for dev_gen={dev_gen!r} q_len={q_len} gqa={gqa}"
        )


@pytest.mark.parametrize("gqa", (4, 8))
@pytest.mark.parametrize("q_len", LQ_BOUNDARIES)
def test_should_force_fused_d256_sdpa_strict_noop_apple9_and_non_apple10_cpu(gqa: int, q_len: int) -> None:
    for dev_gen in (
        "Apple9",
        "apple9",
        "Apple8",
        "Apple M4",
        "Apple M4 Pro",
        "Apple M4 Max",
        "M4",
        "M3",
        "applegpu_g16",
        "applegpu_g16s",
        "applegpu_g16g",
        "cpu",
        "unknown",
        "",
        9,
        8,
        0,
        False,
    ):
        assert should_force_fused_d256_sdpa(q_len, gqa, 256, device_gen=dev_gen) is False, (
            f"Expected False on non-Apple10 dev_gen={dev_gen!r} q_len={q_len} gqa={gqa}"
        )


@pytest.mark.parametrize("bad_hd", (0, -256, 64, 128, 192, 255, 257, 384, 512, 1024, True))
@pytest.mark.parametrize("q_len", (1, 4, 8, 128, 256, 512))
def test_should_force_fused_d256_sdpa_strict_noop_non_256_including_d512_cpu(bad_hd: Any, q_len: int) -> None:
    for gqa in (1, 4, 8):
        assert should_force_fused_d256_sdpa(q_len, gqa, bad_hd, device_gen="Apple10") is False


def test_should_force_fused_d256_sdpa_dtype_gpu_invalid_and_auto_detect_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Dtype filtering: BF16/FP16 allowed, FP32/others rejected
    for ok_dt in (mx.bfloat16, mx.float16, "bfloat16", "float16", "bf16", "fp16", None):
        assert should_force_fused_d256_sdpa(128, 8, 256, device_gen="Apple10", dtype=ok_dt, is_gpu=True) is True
    for bad_dt in (mx.float32, "float32", "fp32", "int8", mx.int32):
        assert should_force_fused_d256_sdpa(128, 8, 256, device_gen="Apple10", dtype=bad_dt, is_gpu=True) is False
        assert should_force_fused_d256_sdpa(1, 8, 256, device_gen="Apple10", dtype=bad_dt, is_gpu=True) is False

    # CPU exclusion
    assert should_force_fused_d256_sdpa(1, 8, 256, device_gen="Apple10", dtype=mx.bfloat16, is_gpu=False) is False
    assert should_force_fused_d256_sdpa(256, 8, 256, device_gen="Apple10", dtype=mx.bfloat16, is_gpu=False) is False

    # Non-positive / bool q_len or gqa rejected
    assert should_force_fused_d256_sdpa(0, 8, 256, device_gen="Apple10") is False
    assert should_force_fused_d256_sdpa(-1, 8, 256, device_gen="Apple10") is False
    assert should_force_fused_d256_sdpa(1, 0, 256, device_gen="Apple10") is False
    assert should_force_fused_d256_sdpa(True, 8, 256, device_gen="Apple10") is False
    assert should_force_fused_d256_sdpa(1, True, 256, device_gen="Apple10") is False

    # device_gen=None delegates to detect_apple10_d256_force_fused()
    monkeypatch.setattr(hw_check, "detect_apple10_d256_force_fused", lambda: True)
    assert should_force_fused_d256_sdpa(128, 8, 256) is True
    assert should_force_fused_d256_sdpa(16, 8, 256) is False
    assert should_force_fused_d256_sdpa(128, 8, 512) is False

    monkeypatch.setattr(hw_check, "detect_apple10_d256_force_fused", lambda: False)
    assert should_force_fused_d256_sdpa(128, 8, 256) is False
    assert should_force_fused_d256_sdpa(1, 8, 256) is False


# ---------------------------------------------------------------------------
# 2. Wired call-site spies: kv_quant.py
# ---------------------------------------------------------------------------


def test_kv_quant_sdpa_prefill_and_attend_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        seen: list[tuple[int, int, int, bool]] = []

        def _spy_sdpa(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: Any = None, **kwargs: Any) -> mx.array:
            _ = v, scale, mask
            q_len = int(q.shape[2])
            gqa = int(q.shape[1]) // max(1, int(k.shape[1]))
            hd = int(q.shape[-1])
            seen.append((q_len, gqa, hd, bool(kwargs.get("force_fused", False))))
            return mx.zeros_like(q)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _spy_sdpa)
        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

        # Direct `_sdpa_prefill_maybe_qtiled` enforces two-regime guard even if force_fused_d256=True
        for gqa in (4, 8):
            h_kv = 16 // gqa
            for q_len in LQ_BOUNDARIES:
                q = mx.zeros((1, 16, q_len, 256), dtype=mx.bfloat16)
                k = mx.zeros((1, h_kv, max(q_len, 16), 256), dtype=mx.bfloat16)
                v = mx.zeros((1, h_kv, max(q_len, 16), 256), dtype=mx.bfloat16)
                seen.clear()
                _ = _sdpa_prefill_maybe_qtiled(q, k, v, scale=1.0 / 16.0, mask="causal", force_fused_d256=True)
                assert seen == [(q_len, gqa, 256, _expected_two_regime(q_len, gqa))]

        # D=512 and FP32 strictly excluded
        for hd, dt in ((512, mx.bfloat16), (256, mx.float32)):
            q = mx.zeros((1, 16, 128, hd), dtype=dt)
            k = mx.zeros((1, 2, 128, hd), dtype=dt)
            v = mx.zeros((1, 2, 128, hd), dtype=dt)
            seen.clear()
            _ = _sdpa_prefill_maybe_qtiled(q, k, v, scale=1.0 / 16.0, mask="causal", force_fused_d256=True)
            assert seen == [(128, 8, hd, False)]

        # `QuantizedKVCache.attend` (both deferred-seal and non-deferred prefill paths)
        for defer in (True, False):
            for q_len, exp_ff in ((5, False), (16, False), (64, False), (128, True), (256, True)):
                qc = QuantizedKVCache(step=64, bits=8, group_size=64, max_fused_q_len=4)
                if defer:
                    qc.begin_deferred_prefill(expected_total_tokens=q_len)
                q = mx.zeros((1, 16, q_len, 256), dtype=mx.bfloat16)
                k = mx.zeros((1, 2, q_len, 256), dtype=mx.bfloat16)
                v = mx.zeros((1, 2, q_len, 256), dtype=mx.bfloat16)
                seen.clear()
                _ = qc.attend(q, k, v, scale=1.0 / 16.0, mask="causal", use_apple10_force_fused=True)
                assert len(seen) == 1
                assert seen[0] == (q_len, 8, 256, exp_ff), f"defer={defer} q_len={q_len}: {seen}"

        # CPU device never passes force_fused
        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.cpu))
        seen.clear()
        q128 = mx.zeros((1, 16, 128, 256), dtype=mx.bfloat16)
        k128 = mx.zeros((1, 2, 128, 256), dtype=mx.bfloat16)
        _ = _sdpa_prefill_maybe_qtiled(q128, k128, k128, scale=1.0 / 16.0, mask="causal", force_fused_d256=True)
        assert seen == [(128, 8, 256, False)]
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 3. Wired call-site spies: fast_qwen4/qsa.py
# ---------------------------------------------------------------------------


def test_qwen4_qsa_sdpa_two_regime_and_d512_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_qwen4.qsa import Qwen4SparseAttention

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        attn = Qwen4SparseAttention(
            hidden_size=64,
            n_heads=16,
            n_kv_heads=2,
            head_dim=256,
            index_heads=2,
            index_head_dim=8,
            compress_ratio=4,
            block_topk=4,
        )
        attn._force_fused = True

        seen: list[tuple[int, int, int, bool]] = []

        def _spy_sdpa(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: Any = None, **kwargs: Any) -> mx.array:
            _ = v, scale, mask
            seen.append((int(q.shape[2]), int(q.shape[1]) // max(1, int(k.shape[1])), int(q.shape[-1]), bool(kwargs.get("force_fused", False))))
            return mx.zeros_like(q)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _spy_sdpa)
        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

        for gqa in (4, 8):
            h_kv = 16 // gqa
            for q_len in LQ_BOUNDARIES:
                q = mx.zeros((1, 16, q_len, 256), dtype=mx.bfloat16)
                k = mx.zeros((1, h_kv, max(q_len, 16), 256), dtype=mx.bfloat16)
                v = mx.zeros((1, h_kv, max(q_len, 16), 256), dtype=mx.bfloat16)
                seen.clear()
                _ = attn._sdpa(q, k, v, "causal")
                assert seen == [(q_len, gqa, 256, _expected_two_regime(q_len, gqa))]

        # D=512 and FP32 strictly excluded even if _force_fused=True
        for hd, dt in ((512, mx.bfloat16), (256, mx.float32)):
            q = mx.zeros((1, 16, 128, hd), dtype=dt)
            k = mx.zeros((1, 2, 128, hd), dtype=dt)
            seen.clear()
            _ = attn._sdpa(q, k, k, "causal")
            assert seen == [(128, 8, hd, False)]

        # Apple9 / _force_fused=False -> always False
        attn._force_fused = False
        q256 = mx.zeros((1, 16, 256, 256), dtype=mx.bfloat16)
        k256 = mx.zeros((1, 2, 256, 256), dtype=mx.bfloat16)
        seen.clear()
        _ = attn._sdpa(q256, k256, k256, "causal")
        assert seen == [(256, 8, 256, False)]

        # CPU device -> always False
        attn._force_fused = True
        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.cpu))
        seen.clear()
        _ = attn._sdpa(q256, k256, k256, "causal")
        assert seen == [(256, 8, 256, False)]
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 4. Wired call-site spies: fast_qwen3/model.py & fast_qwen3/rolling.py
# ---------------------------------------------------------------------------


def test_qwen3_model_and_rolling_two_regime_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_qwen3.model import GrowingKVCache, should_use_apple10_force_fused_sdpa
    from fast_qwen3.rolling import RollingKVCache

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        seen: list[tuple[int, int, int, bool]] = []

        def _spy_sdpa(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: Any = None, **kwargs: Any) -> mx.array:
            _ = v, scale, mask
            seen.append((int(q.shape[2]), int(q.shape[1]) // max(1, int(k.shape[1])), int(q.shape[-1]), bool(kwargs.get("force_fused", False))))
            return mx.zeros_like(q)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _spy_sdpa)
        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

        # 4a. `should_use_apple10_force_fused_sdpa` full boundary sweep
        for gqa in (4, 8):
            h_kv = 16 // gqa
            k_ref = mx.zeros((1, h_kv, 16, 256), dtype=mx.bfloat16)
            for q_len in LQ_BOUNDARIES:
                q = mx.zeros((1, 16, q_len, 256), dtype=mx.bfloat16)
                assert should_use_apple10_force_fused_sdpa(True, q, k_ref) is _expected_two_regime(q_len, gqa)
                assert should_use_apple10_force_fused_sdpa(False, q, k_ref) is False
        # D=512 excluded
        assert should_use_apple10_force_fused_sdpa(
            True,
            mx.zeros((1, 16, 128, 512), dtype=mx.bfloat16),
            mx.zeros((1, 2, 128, 512), dtype=mx.bfloat16),
        ) is False

        # 4b. `GrowingKVCache.attend` with shared prefix (`s_len > 8` previously unguarded!)
        for q_len, exp_ff in ((9, False), (16, False), (64, False), (128, True), (256, True)):
            pfx = GrowingKVCache(step=64, kv_i8="bf16")
            pfx.update_and_fetch(
                mx.zeros((1, 2, 32, 256), dtype=mx.bfloat16),
                mx.zeros((1, 2, 32, 256), dtype=mx.bfloat16),
            )
            kv = GrowingKVCache(step=64, kv_i8="bf16")
            kv.attach_shared_prefix(pfx)
            q = mx.zeros((1, 16, q_len, 256), dtype=mx.bfloat16)
            k = mx.zeros((1, 2, q_len, 256), dtype=mx.bfloat16)
            v = mx.zeros((1, 2, q_len, 256), dtype=mx.bfloat16)
            seen.clear()
            _ = kv.attend(q, k, v, scale=1.0 / 16.0, mask="causal", use_apple10_force_fused=True)
            assert seen == [(q_len, 8, 256, exp_ff)], f"shared_prefix q_len={q_len}: {seen}"

        # 4c. `RollingKVCache._run_sdpa` (previously unguarded 5 <= q_len < 128 speculative-verify crash band!)
        rc = RollingKVCache(b_slots=2, cap=600, n_kv=2, head_dim=256)
        for gqa in (4, 8):
            h_kv = 16 // gqa
            for q_len in LQ_BOUNDARIES:
                q = mx.zeros((1, 16, q_len, 256), dtype=mx.bfloat16)
                k = mx.zeros((1, h_kv, max(q_len, 16), 256), dtype=mx.bfloat16)
                v = mx.zeros((1, h_kv, max(q_len, 16), 256), dtype=mx.bfloat16)
                seen.clear()
                _ = rc._run_sdpa(q, k, v, scale=1.0 / 16.0, mask="causal", use_apple10_force_fused=True)
                assert seen == [(q_len, gqa, 256, _expected_two_regime(q_len, gqa))]

        # Rolling D=512, FP32, Apple9 (False), and CPU all strictly False
        for hd, dt, flag in ((512, mx.bfloat16, True), (256, mx.float32, True), (256, mx.bfloat16, False)):
            q = mx.zeros((1, 16, 128, hd), dtype=dt)
            k = mx.zeros((1, 2, 128, hd), dtype=dt)
            seen.clear()
            _ = rc._run_sdpa(q, k, k, scale=1.0 / 16.0, mask="causal", use_apple10_force_fused=flag)
            assert seen == [(128, 8, hd, False)]

        monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.cpu))
        seen.clear()
        q128 = mx.zeros((1, 16, 128, 256), dtype=mx.bfloat16)
        k128 = mx.zeros((1, 2, 128, 256), dtype=mx.bfloat16)
        _ = rc._run_sdpa(q128, k128, k128, scale=1.0 / 16.0, mask="causal", use_apple10_force_fused=True)
        assert seen == [(128, 8, 256, False)]
    finally:
        mx.set_default_device(prev_dev)
