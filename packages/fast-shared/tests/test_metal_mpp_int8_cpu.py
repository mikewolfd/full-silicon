from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.metal_mpp_int8 import (
    DEFAULT_MPP_INT8_64X128_MIN_M,
    DEFAULT_MPP_INT8_64X128_MIN_N,
    PACKS_META_ONLY,
    pack_affine_weights_for_mpp_i8,
    quantize_activations_i8_k64,
    select_mpp_int8_tile,
    should_use_mpp_int8_band16,
    should_use_mpp_int8_linear,
    should_use_mpp_w4a8,
    should_use_mpp_w8a8,
)


def test_pack_affine_weights_meta_only_and_explicit_packed_cpu() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert PACKS_META_ONLY is True
        rng = np.random.default_rng(17)
        for bits in (4, 8):
            w = mx.array(rng.normal(scale=0.05, size=(128, 192)).astype(np.float32), dtype=mx.bfloat16)
            wq, sq, bq = mx.quantize(w, group_size=64, bits=bits, mode="affine")
            mx.eval(wq, sq, bq)

            wp_def, wm_def = pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, group_size=64)
            mx.eval(wp_def, wm_def)
            assert int(wp_def.size) == 0
            assert wp_def.dtype == mx.uint32
            assert wm_def.shape == (192 // 64, 128)
            assert wm_def.dtype == mx.uint32

            wp_full, wm_full = pack_affine_weights_for_mpp_i8(
                wq, sq, bq, bits=bits, group_size=64, include_packed=True
            )
            mx.eval(wp_full, wm_full)
            assert int(wp_full.size) > 0
            assert wp_full.dtype == (mx.int8 if bits == 8 else mx.uint32)
            assert np.array_equal(np.asarray(wm_full), np.asarray(wm_def))

        with pytest.raises(ValueError, match="group_size=64"):
            pack_affine_weights_for_mpp_i8(
                mx.zeros((64, 16), dtype=mx.uint32),
                mx.ones((64, 2), dtype=mx.bfloat16),
                mx.zeros((64, 2), dtype=mx.bfloat16),
                bits=8,
                group_size=32,
            )
    finally:
        mx.set_default_device(prev_dev)


def test_quantize_activations_i8_k64_validation_cpu() -> None:
    with pytest.raises(ValueError, match="Expected 2D"):
        quantize_activations_i8_k64(mx.zeros((2, 4, 64), dtype=mx.bfloat16))
    with pytest.raises(ValueError, match="multiple of 64"):
        quantize_activations_i8_k64(mx.zeros((4, 96), dtype=mx.bfloat16))


def test_should_use_mpp_int8_gating_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_MPP_W8A8", raising=False)
    assert not should_use_mpp_int8_linear(512, 1536, 12288, bits=4, apple10_nax=False)
    assert not should_use_mpp_int8_linear(512, 1536, 12288, bits=8, apple10_nax=False)
    assert should_use_mpp_w4a8(32, 1536, 12288, apple10_nax=True)
    assert not should_use_mpp_w8a8(512, 1536, 12288, apple10_nax=True)
    monkeypatch.setenv("FAST_SILICON_MPP_W8A8", "1")
    assert should_use_mpp_w8a8(512, 1536, 12288, apple10_nax=True)
    assert not should_use_mpp_int8_linear(512, 1536, 12288, bits=6, apple10_nax=True)

    # Default min_n=1536 preserves proven fast-gemma4 shapes (e.g. E2B down_proj 6144x1536)
    assert should_use_mpp_w8a8(128, 6144, 1536, apple10_nax=True, allow_w8a8=True)
    assert should_use_mpp_w8a8(128, 2880, 5120, apple10_nax=True, allow_w8a8=True)
    assert should_use_mpp_w8a8(128, 4096, 2880, apple10_nax=True, allow_w8a8=True)
    assert should_use_mpp_w8a8(128, 2880, 2880, apple10_nax=True, allow_w8a8=True)

    # Wide-output min_n=8192 gate: Qwen4 GDN_in_fused & QSA_in_fused PASS; out_proj 4096x2048 EXCLUDED
    assert should_use_mpp_w8a8(128, 2048, 12352, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_w8a8(512, 2048, 9856, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_w8a8(128, 2048, 8192, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_w8a8(128, 2048, 8128, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_w8a8(128, 4096, 2048, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_w8a8(512, 4096, 2048, apple10_nax=True, allow_w8a8=True, min_n=8192)

    # should_use_mpp_int8_linear forwards allow_w8a8 and min_n for bits=8 without affecting bits=4
    assert should_use_mpp_int8_linear(128, 2048, 12352, bits=8, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_int8_linear(128, 2048, 9856, bits=8, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_int8_linear(128, 4096, 2048, bits=8, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_int8_linear(64, 6144, 1536, bits=4, apple10_nax=True, min_n=8192)


def test_mpp_linear_wide_output_shape_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared
    import fast_shared.metal_mpp_int8 as metal_mod
    from fast_shared.mpp_linear import (
        DEFAULT_W8A8_MIN_OUT_FEATURES,
        MppPackState,
        default_w8a8_min_out_features,
        is_wide_mpp_w8a8_shape,
    )

    assert DEFAULT_W8A8_MIN_OUT_FEATURES == 8192
    assert fast_shared.DEFAULT_W8A8_MIN_OUT_FEATURES == 8192
    assert fast_shared.is_wide_mpp_w8a8_shape is is_wide_mpp_w8a8_shape
    assert fast_shared.default_w8a8_min_out_features is default_w8a8_min_out_features

    # Under PACKS_META_ONLY=True (default): wide outputs pass, narrow >= 8M out_proj excluded
    monkeypatch.setattr(metal_mod, "PACKS_META_ONLY", True, raising=False)
    assert default_w8a8_min_out_features() == 8192
    assert is_wide_mpp_w8a8_shape(2048, 12352)
    assert is_wide_mpp_w8a8_shape(2048, 9856)
    assert is_wide_mpp_w8a8_shape(1536, 12288)
    assert is_wide_mpp_w8a8_shape(2048, 8192)
    assert not is_wide_mpp_w8a8_shape(4096, 2048)
    assert not is_wide_mpp_w8a8_shape(2048, 8128)
    assert not is_wide_mpp_w8a8_shape(2048, 8224)  # non-multiple of 64
    assert not is_wide_mpp_w8a8_shape(1024, 12288)  # k < 1536
    assert not is_wide_mpp_w8a8_shape(64, 64)
    assert not is_wide_mpp_w8a8_shape(0, 8192)

    # Explicit min_out_features override works in both directions
    assert is_wide_mpp_w8a8_shape(4096, 2048, min_out_features=2048)
    assert is_wide_mpp_w8a8_shape(6144, 1536, min_out_features=1536)
    assert not is_wide_mpp_w8a8_shape(2048, 9856, min_out_features=12288)
    assert is_wide_mpp_w8a8_shape(2048, 12352, min_out_features=12288)

    # Under PACKS_META_ONLY=False (legacy shadow packed weights), default relaxes to 1536 unless overridden
    monkeypatch.setattr(metal_mod, "PACKS_META_ONLY", False, raising=False)
    assert default_w8a8_min_out_features() == 1536
    assert is_wide_mpp_w8a8_shape(4096, 2048)
    assert not is_wide_mpp_w8a8_shape(4096, 2048, min_out_features=8192)

    # Default MppPackState.min_m_for enforces wide-output gate on bits=8 while preserving bits=4
    monkeypatch.setattr(metal_mod, "PACKS_META_ONLY", True, raising=False)
    st_default = MppPackState(apple10_nax=True, allow_w8a8=True)
    assert st_default.min_m_for(2048, 12352, 8) == 64
    assert st_default.min_m_for(2048, 9856, 8) == 64
    assert st_default.min_m_for(4096, 2048, 8) is None
    assert st_default.min_m_for(4096, 2048, 8, min_out_features=2048) == 64
    assert st_default.min_m_for(4096, 2048, 4) == 128

    st_off = MppPackState(apple10_nax=True, allow_w8a8=False)
    assert st_off.min_m_for(2048, 12352, 8) is None

    st_override = MppPackState(apple10_nax=True, allow_w8a8=True, min_out_features=2048)
    assert st_override.min_m_for(4096, 2048, 8) == 64
    assert st_override.min_m_for(2048, 1536, 8) is None


def test_mpp_linear_wrappers_wide_n_and_consumer_compat_cpu() -> None:
    import mlx.nn as nn

    from fast_shared.kv_quant import SpecBucketedLinearGroup
    from fast_shared.mpp_linear import (
        MppBucketedLinearGroup,
        MppPackState,
        MppQuantizedLinear,
        wrap_bucketed_group_if_mpp_eligible,
        wrap_linear_if_mpp_eligible,
        wrap_quantized_linears_with_mpp,
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. wrap_linear_if_mpp_eligible under default wide-N guard
        st = MppPackState(apple10_nax=True, allow_w8a8=True)
        gdn_in = nn.QuantizedLinear(2048, 12352, bias=False, group_size=64, bits=8, mode="affine")
        qsa_in = nn.QuantizedLinear(2048, 9856, bias=False, group_size=64, bits=8, mode="affine")
        out_proj = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")

        w_gdn_in = wrap_linear_if_mpp_eligible(gdn_in, st)
        w_qsa_in = wrap_linear_if_mpp_eligible(qsa_in, st)
        w_out_default = wrap_linear_if_mpp_eligible(out_proj, st)

        assert isinstance(w_gdn_in, MppQuantizedLinear)
        assert w_gdn_in._qualifies_for_m(128) is True
        assert w_gdn_in._qualifies_for_m(32) is False
        assert isinstance(w_qsa_in, MppQuantizedLinear)
        assert w_qsa_in._qualifies_for_m(128) is True
        assert w_out_default is out_proj

        # Explicit per-call min_out_features override wraps AND qualifies at runtime
        w_out_override = wrap_linear_if_mpp_eligible(out_proj, st, min_out_features=2048)
        assert isinstance(w_out_override, MppQuantizedLinear)
        assert w_out_override._qualifies_for_m(128) is True
        assert w_out_override._qualifies_for_m(32) is False

        # Tighter per-call min_out_features excludes 9856 while passing 12352
        assert wrap_linear_if_mpp_eligible(qsa_in, st, min_out_features=12288) is qsa_in
        assert isinstance(wrap_linear_if_mpp_eligible(gdn_in, st, min_out_features=12288), MppQuantizedLinear)

        # 2. wrap_quantized_linears_with_mpp default wide-N guard + explicit override
        class _Qwen4TrunkStub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gdn_in = nn.QuantizedLinear(2048, 12352, bias=False, group_size=64, bits=8, mode="affine")
                self.qsa_in = nn.QuantizedLinear(2048, 9856, bias=False, group_size=64, bits=8, mode="affine")
                self.gdn_out = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")
                self.qsa_out = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")

        trunk_def = _Qwen4TrunkStub()
        st_trunk = wrap_quantized_linears_with_mpp(trunk_def, apple10_nax=True, allow_w8a8=True)
        assert st_trunk.enabled is True
        assert isinstance(trunk_def.gdn_in, MppQuantizedLinear)
        assert isinstance(trunk_def.qsa_in, MppQuantizedLinear)
        assert isinstance(trunk_def.gdn_out, nn.QuantizedLinear)
        assert isinstance(trunk_def.qsa_out, nn.QuantizedLinear)

        trunk_override = _Qwen4TrunkStub()
        wrap_quantized_linears_with_mpp(
            trunk_override,
            apple10_nax=True,
            allow_w8a8=True,
            min_out_features=2048,
        )
        assert isinstance(trunk_override.gdn_in, MppQuantizedLinear)
        assert isinstance(trunk_override.qsa_in, MppQuantizedLinear)
        assert isinstance(trunk_override.gdn_out, MppQuantizedLinear)
        assert isinstance(trunk_override.qsa_out, MppQuantizedLinear)

        # 3. wrap_bucketed_group_if_mpp_eligible respects wide-N default and explicit override
        # Use distinct quant specs (bias=False vs bias=True) so SpecBucketedLinearGroup keeps 2 separate buckets.
        qsa_in_b = nn.QuantizedLinear(2048, 9856, bias=True, group_size=64, bits=8, mode="affine")
        wide_group = SpecBucketedLinearGroup([("gdn", gdn_in), ("qsa", qsa_in_b)])
        assert len(wide_group.buckets) == 2
        wrapped_wide_group = wrap_bucketed_group_if_mpp_eligible(wide_group, st)
        assert isinstance(wrapped_wide_group, MppBucketedLinearGroup)
        assert all(isinstance(b, MppQuantizedLinear) for b in wrapped_wide_group.buckets)

        # Mixed group (one wide 2048x12352 + one narrow 2048x2048): only the wide bucket wraps
        narrow_same_k = nn.QuantizedLinear(2048, 2048, bias=True, group_size=64, bits=8, mode="affine")
        mixed_group = SpecBucketedLinearGroup([("wide", gdn_in), ("narrow", narrow_same_k)])
        wrapped_mixed = wrap_bucketed_group_if_mpp_eligible(mixed_group, st)
        assert wrapped_mixed is mixed_group
        assert isinstance(wrapped_mixed.buckets[0], MppQuantizedLinear)
        assert isinstance(wrapped_mixed.buckets[1], nn.QuantizedLinear)

        narrow_a = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")
        narrow_b = nn.QuantizedLinear(4096, 2048, bias=True, group_size=64, bits=8, mode="affine")
        narrow_group = SpecBucketedLinearGroup([("a", narrow_a), ("b", narrow_b)])
        assert len(narrow_group.buckets) == 2
        unwrapped_narrow = wrap_bucketed_group_if_mpp_eligible(narrow_group, st)
        assert unwrapped_narrow is narrow_group
        assert all(isinstance(b, nn.QuantizedLinear) for b in unwrapped_narrow.buckets)

        wrapped_narrow_override = wrap_bucketed_group_if_mpp_eligible(narrow_group, st, min_out_features=2048)
        assert isinstance(wrapped_narrow_override, MppBucketedLinearGroup)
        assert all(isinstance(b, MppQuantizedLinear) for b in wrapped_narrow_override.buckets)
        assert all(b._qualifies_for_m(128) for b in wrapped_narrow_override.buckets)

        # 4. Consumer compatibility: calibrated min_m_fn (fast-pplx / OvisOCR2) and is_eligible_fn (fast-qwen3)
        #    keep proven narrow-output shapes (1024x7168, 3584x1024, 1024x5120) intact unless capped explicitly.
        def _medium_min_m(k: int, n: int, b: int) -> int | None:
            if b == 8 and (k % 64) == 0 and (n % 64) == 0 and min(k, n) >= 1024 and max(k, n) >= 3584 and (k * n) >= 3_600_000:
                return 128
            return None

        class _MediumConsumerStub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up = nn.QuantizedLinear(1024, 7168, bias=False, group_size=64, bits=8, mode="affine")
                self.down_proj = nn.QuantizedLinear(3584, 1024, bias=False, group_size=64, bits=8, mode="affine")
                self.qkv_proj = nn.QuantizedLinear(1024, 5120, bias=False, group_size=64, bits=8, mode="affine")

        med_blk = _MediumConsumerStub()
        st_med = wrap_quantized_linears_with_mpp(med_blk, min_m_fn=_medium_min_m, apple10_nax=True, allow_w8a8=True)
        assert isinstance(med_blk.gate_up, MppQuantizedLinear) and med_blk.gate_up._qualifies_for_m(128)
        assert isinstance(med_blk.down_proj, MppQuantizedLinear) and med_blk.down_proj._qualifies_for_m(128)
        assert isinstance(med_blk.qkv_proj, MppQuantizedLinear) and med_blk.qkv_proj._qualifies_for_m(128)
        assert st_med.min_m_for(1024, 7168, 8) == 128

        # Explicit is_eligible_fn (fast-qwen3 pattern) stays unaffected when min_out_features is omitted
        qwen_down = nn.QuantizedLinear(3584, 1024, bias=False, group_size=64, bits=8, mode="affine")
        w_qwen = wrap_linear_if_mpp_eligible(
            qwen_down,
            st_med,
            is_eligible_fn=lambda k, n, b: _medium_min_m(k, n, b) is not None,
        )
        assert isinstance(w_qwen, MppQuantizedLinear)
        # Explicit min_out_features cap still filters even with min_m_fn/is_eligible_fn
        assert wrap_linear_if_mpp_eligible(qwen_down, st_med, min_out_features=8192) is qwen_down
    finally:
        mx.set_default_device(prev_dev)


def test_select_mpp_int8_tile_regimes_and_overrides_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared

    monkeypatch.delenv("FAST_SILICON_MPP_INT8_TILE", raising=False)
    assert DEFAULT_MPP_INT8_64X128_MIN_M == 512
    assert DEFAULT_MPP_INT8_64X128_MIN_N == 128
    assert fast_shared.DEFAULT_MPP_INT8_64X128_MIN_M == 512
    assert fast_shared.DEFAULT_MPP_INT8_64X128_MIN_N == 128
    assert fast_shared.select_mpp_int8_tile is select_mpp_int8_tile

    # Wave 5b cold-DRAM M <= 16 stays gated OFF on W8A8/W4A8 linear predicates
    for m_cold in (1, 2, 4, 8, 16):
        assert not should_use_mpp_w8a8(m_cold, 4096, 8192, apple10_nax=True, allow_w8a8=True)
        assert not should_use_mpp_w4a8(m_cold, 4096, 8192, apple10_nax=True)

    # Small M < 64 routes to 32x64 sg4 in both inline and packed modes
    for m_sm in (1, 2, 8, 16, 32, 63):
        for inl in (True, False):
            assert select_mpp_int8_tile(m_sm, 4096, 8192, bits=8, inline_weight_unpack=inl) == (32, 64, 4)
            assert select_mpp_int8_tile(m_sm, 4096, 8192, bits=4, inline_weight_unpack=inl) == (32, 64, 4)

    # Mid 64 <= M < 512 stays on 64x64 sg4 (avoids M=256 64x128 wave dip)
    for m_mid in (64, 128, 256, 511):
        for inl in (True, False):
            assert select_mpp_int8_tile(m_mid, 4096, 8192, bits=8, inline_weight_unpack=inl) == (64, 64, 4)
            assert select_mpp_int8_tile(m_mid, 4096, 8192, bits=4, inline_weight_unpack=inl) == (64, 64, 4)

    # M >= 512, N >= 128: packed mode promotes to 64x128 sg8; inline PACKS_META_ONLY stays 64x64 sg4
    for m_hi in (512, 513, 1024, 2048):
        for n_w in (128, 192, 4096, 8192, 12352):
            for bits in (4, 8):
                assert select_mpp_int8_tile(m_hi, 4096, n_w, bits=bits, inline_weight_unpack=False) == (64, 128, 8)
                assert select_mpp_int8_tile(m_hi, 4096, n_w, bits=bits, inline_weight_unpack=True) == (64, 64, 4)
        # Narrow N < 128 stays on 64x64 even in packed mode
        assert select_mpp_int8_tile(m_hi, 4096, 64, bits=8, inline_weight_unpack=False) == (64, 64, 4)

    # Explicit tile_mode overrides and env var override (including tile_mode="auto" overriding env var)
    assert select_mpp_int8_tile(16, 4096, 8192, bits=8, inline_weight_unpack=True, tile_mode="64x128") == (64, 128, 8)
    assert select_mpp_int8_tile(2048, 4096, 8192, bits=8, inline_weight_unpack=False, tile_mode="64x64") == (64, 64, 4)
    assert select_mpp_int8_tile(2048, 4096, 8192, bits=8, inline_weight_unpack=False, tile_mode="32x64") == (32, 64, 4)

    monkeypatch.setenv("FAST_SILICON_MPP_INT8_TILE", "64x128")
    assert select_mpp_int8_tile(512, 4096, 8192, bits=8, inline_weight_unpack=True) == (64, 128, 8)
    assert select_mpp_int8_tile(512, 4096, 8192, bits=8, inline_weight_unpack=True, tile_mode="64x64") == (64, 64, 4)
    assert select_mpp_int8_tile(512, 4096, 8192, bits=8, inline_weight_unpack=True, tile_mode="auto") == (64, 64, 4)

    # Unrecognized non-empty env var fails closed (ValueError)
    monkeypatch.setenv("FAST_SILICON_MPP_INT8_TILE", "64x256")
    with pytest.raises(ValueError, match="FAST_SILICON_MPP_INT8_TILE"):
        select_mpp_int8_tile(512, 4096, 8192, bits=8, inline_weight_unpack=True)
    # Explicit tile_mode still succeeds even if env is invalid
    assert select_mpp_int8_tile(512, 4096, 8192, bits=8, inline_weight_unpack=True, tile_mode="64x64") == (64, 64, 4)
    monkeypatch.delenv("FAST_SILICON_MPP_INT8_TILE", raising=False)

    # Fail-closed validation against bools, floats, non-bool inline_weight_unpack, non-positive dims, bad bits, bad tile_mode
    for bad_kw in (
        {"m": True, "k": 4096, "n": 8192, "bits": 8},
        {"m": 512.9, "k": 4096, "n": 8192, "bits": 8},
        {"m": 512, "k": 4096.0, "n": 8192, "bits": 8},
        {"m": 512, "k": 4096, "n": 8192, "bits": 8, "inline_weight_unpack": "false"},
        {"m": 512, "k": 4096, "n": 8192, "bits": 8, "inline_weight_unpack": 0},
        {"m": 0, "k": 4096, "n": 8192, "bits": 8},
        {"m": -1, "k": 4096, "n": 8192, "bits": 8},
        {"m": 512, "k": 4096, "n": 8192, "bits": 6},
        {"m": 512, "k": 4096, "n": 8192, "bits": 8, "tile_mode": "128x128"},
        {"m": 512, "k": 4096, "n": 8192, "bits": 8, "tile_mode": 64},
    ):
        with pytest.raises(ValueError):
            select_mpp_int8_tile(**bad_kw)  # type: ignore[arg-type]


def test_mpp_int8_64x128_msl_and_validation_cpu() -> None:
    from unittest.mock import patch

    from fast_shared import metal_mpp_int8 as mppi

    slc_m5 = 16 * 1024 * 1024
    # Auto tn=None resolves via select_mpp_int8_tile: packed W8 M>=512 selects TN=128 -> band16=False!
    assert not should_use_mpp_int8_band16(
        2048, 4096, 12288, bits=8, slc_bytes=slc_m5, inline_weight_unpack=False
    )
    assert should_use_mpp_int8_band16(
        2048, 4096, 12288, bits=8, slc_bytes=slc_m5, inline_weight_unpack=True
    )
    # Explicit tn=64 override still honors packed W8 band16, while explicit tn=128 keeps it OFF
    assert should_use_mpp_int8_band16(
        2048, 4096, 12288, bits=8, tm=64, tn=64, slc_bytes=slc_m5, inline_weight_unpack=False
    )
    assert not should_use_mpp_int8_band16(
        2048, 4096, 12288, bits=8, tm=64, tn=128, slc_bytes=slc_m5, inline_weight_unpack=False
    )
    assert should_use_mpp_int8_band16(
        2048, 4096, 12288, bits=8, tm=64, tn=128, slc_bytes=slc_m5, inline_weight_unpack=True
    )

    # Verify band_tiles=8 (TN=128) tile-coordinate bijection across non-divisible (n_tiles, m_tiles)
    for n_tiles in (1, 3, 8, 9, 15, 16, 17, 97):
        for m_tiles in (1, 8, 16, 17, 19, 32):
            seen: set[tuple[int, int]] = set()
            for tg_x in range(n_tiles):
                for tg_y in range(m_tiles):
                    if m_tiles > 16:
                        band = tg_x // 8
                        band_w = min(8, n_tiles - band * 8)
                        lin = (tg_x % 8) * m_tiles + tg_y
                        nt = band * 8 + (lin % band_w)
                        mt = lin // band_w
                    else:
                        nt, mt = tg_x, tg_y
                    assert 0 <= nt < n_tiles and 0 <= mt < m_tiles
                    seen.add((nt, mt))
            assert len(seen) == n_tiles * m_tiles

    def _capture(**kwargs: object) -> tuple[str, str, str]:
        captured: list[dict[str, object]] = []

        def _fake(*args, **kw):
            captured.append({"args": args, "kwargs": kw})
            return object()

        saved = dict(mppi._GEMM_KERNELS)
        try:
            mppi._GEMM_KERNELS.clear()
            with patch.object(mppi.mx.fast, "metal_kernel", side_effect=_fake):
                mppi._get_gemm_kernel(**kwargs)
        finally:
            mppi._GEMM_KERNELS.clear()
            mppi._GEMM_KERNELS.update(saved)
        assert len(captured) == 1
        a, kw = captured[0]["args"], captured[0]["kwargs"]
        name = str(a[0]) if a else str(kw["name"])
        return name, str(kw.get("header", "")), str(kw["source"])

    with patch.object(mppi, "_chip_slc_bytes", return_value=slc_m5):
        # Inline W8 64x128 sg8
        nm, hdr, src = _capture(
            bits=8, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=False, inline_weight_unpack=True, use_band16=False
        )
        assert "64x128_8" in nm and not nm.endswith("_b16")
        assert "threadgroup uint4 tg_w[2][128 * 4];" in src
        assert "(tid + 256u)" in hdr
        assert "execution_simdgroups<8>" in hdr

        # Inline W4 64x128 sg8 with explicit band16 scales band width to 8 tiles (8*128 == 1024 cols)
        nm4, hdr4, src4 = _capture(
            bits=4, k=4096, n=8192, tm=64, tn=128, sgs=8, has_bias=True, inline_weight_unpack=True, use_band16=True
        )
        assert nm4.endswith("_b_b16")
        assert "threadgroup uint4 tg_w[2][128 * 2];" in src4
        assert "uint band = tg_x / 8u;" in src4
        assert "threadgroup float tg_bias[TN];" in src4
        assert "execution_simdgroups<8>" in hdr4

        # Packed W8 64x128 sg8 uses double-buffered tg_xm[2][TM] / tg_wm[2][TN] and auto-disables band16
        nmp, hdrp, srcp = _capture(
            bits=8, k=4096, n=12288, tm=64, tn=128, sgs=8, has_bias=False, inline_weight_unpack=False
        )
        assert "64x128_8" in nmp and not nmp.endswith("_b16")
        assert "threadgroup float2 tg_xm[2][TM];" in srcp
        assert "threadgroup uint tg_wm[2][TN];" in srcp
        assert "execution_simdgroups<8>" in hdrp

    # Invalid geometries fail closed with distinct divisibility, capacity, and TG-SRAM errors
    with pytest.raises(ValueError, match="not divisible"):
        mppi._get_gemm_kernel(bits=8, k=256, n=256, tm=49, tn=64, sgs=4, has_bias=False)
    with pytest.raises(ValueError, match="32 elements/thread"):
        mppi._get_gemm_kernel(bits=8, k=256, n=256, tm=64, tn=128, sgs=4, has_bias=False)
    with pytest.raises(ValueError, match="TG-SRAM"):
        mppi._get_gemm_kernel(bits=8, k=256, n=256, tm=64, tn=256, sgs=16, has_bias=False)


def test_mpp_int8_64x128_macho_zero_spill_const_device_and_advisories_cpu() -> None:
    """Verify spill_guard collection, 0 B spill, const_device=ok, <= 32 KiB TG-SRAM, and 0 hw_advisories."""
    from pathlib import Path
    from unittest.mock import patch

    from fast_shared import metal_mpp_int8 as mppi
    from fast_shared import spill_guard as sg

    # AST builder coverage AND live collector coverage must include the new 64x128 and packed variants
    repo_root = Path(__file__).resolve().parents[3]
    missing = [m for m in sg.check_registry_coverage(repo_root, packages=["fast-shared"]) if "metal_mpp_int8" in m]
    assert missing == [], f"Missing spill_guard builders for metal_mpp_int8: {missing}"
    collected = sg.collect_repo_kernels(repo_root, modules=["fast_shared.metal_mpp_int8"])
    collected_keys = {sp.key for sp in collected}
    expected_keys = {
        "fast_shared.metal_mpp_int8::mpp_qx_i8_k64_bf16_2048",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_inline_bf16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_inline_bf16_b16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_packed_64x128_bf16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_packed_64x128_bf16_bias",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w4_packed_64x128_bf16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w4_packed_64x128_bf16_b16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_inline_64x128_bf16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_inline_64x128_bf16_b16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_inline_64x128_bf16_bias",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w4_inline_64x128_bf16",
        "fast_shared.metal_mpp_int8::mpp_int8_gemm_w4_inline_64x128_bf16_b16",
    }
    assert expected_keys <= collected_keys, f"Missing collected spill_guard keys: {expected_keys - collected_keys}"
    assert all(sp.capture_error is None for sp in collected), [sp.capture_error for sp in collected if sp.capture_error]

    if not sg.is_metal_compiler_available():
        pytest.skip("macOS Metal.framework CPU compiler unavailable")

    host = sg.detect_host_metal_info()
    # On BOTH Apple9 and Apple10+, verify _get_qx_kernel (bf16 & f16) has 0 B spill & 0 advisories
    for dt_name, t_metal in (("bf16", "bfloat"), ("f16", "half")):
        captured_qx: list[dict[str, object]] = []
        orig_mk = mppi.mx.fast.metal_kernel

        def _spy_qx(*args, **kw):
            captured_qx.append({"args": args, "kwargs": kw})
            return orig_mk(*args, **kw)

        saved_qx = dict(mppi._QX_KERNELS)
        try:
            mppi._QX_KERNELS.clear()
            with patch.object(mppi.mx.fast, "metal_kernel", side_effect=_spy_qx):
                mppi._get_qx_kernel(2048, dt_name)
        finally:
            mppi._QX_KERNELS.clear()
            mppi._QX_KERNELS.update(saved_qx)
        a, kw = captured_qx[0]["args"], captured_qx[0]["kwargs"]
        kname = str(a[0]) if a else str(kw["name"])
        in_n = list(a[1]) if len(a) > 1 else list(kw["input_names"])
        out_n = list(a[2]) if len(a) > 2 else list(kw["output_names"])
        ov_qx = {"x": f"const device {t_metal}*", "x_q": "device int8_t*", "x_meta": "device uint*"}
        msl_d = sg.build_standalone_msl(kname, str(kw.get("header", "")), str(kw["source"]), in_n, out_n, t_metal=t_metal, buf_overrides=ov_qx)
        msl_c = sg.build_standalone_msl(kname, str(kw.get("header", "")), str(kw["source"]), in_n, out_n, t_metal=t_metal, buf_overrides=ov_qx, input_address_space="constant")
        res_qx = sg.compile_and_inspect_msl(msl_d, kname, const_msl_source=msl_c)
        assert res_qx.status == "ok", f"{kname}: {res_qx.compile_error}"
        assert res_qx.spill_bytes == 0, f"{kname}: spill={res_qx.spill_bytes}"
        assert res_qx.const_device_violation is False, f"{kname}: {res_qx.const_device_error}"
        assert res_qx.hw_advisories == (), f"{kname}: adv={res_qx.hw_advisories}"

    if host.gpu_generation not in ("apple10", "apple11"):
        pytest.skip("metal_mpp_int8 64x128 sg8 GEMM requires Apple10+ Metal 4 NAX compiler")

    # On Apple10+, audit ALL 64x128 sg8 variants across bits, inline/packed, bias, dtype, and band16
    for bits in (4, 8):
        for inline_unpack in (True, False):
            for has_bias in (False, True):
                for out_dt, t_metal in (("bf16", "bfloat"), ("f16", "half")):
                    for use_band16 in (False, True):
                        if out_dt == "f16" and use_band16:
                            continue  # keep pure-CPU suite fast while covering full matrix
                        captured: list[dict[str, object]] = []
                        orig_mk = mppi.mx.fast.metal_kernel

                        def _spy(*args, **kw):
                            captured.append({"args": args, "kwargs": kw})
                            return orig_mk(*args, **kw)

                        saved = dict(mppi._GEMM_KERNELS)
                        try:
                            mppi._GEMM_KERNELS.clear()
                            with patch.object(mppi.mx.fast, "metal_kernel", side_effect=_spy):
                                mppi._get_gemm_kernel(
                                    bits=bits,
                                    k=4096,
                                    n=8192,
                                    tm=64,
                                    tn=128,
                                    sgs=8,
                                    has_bias=has_bias,
                                    out_dtype_name=out_dt,
                                    inline_weight_unpack=inline_unpack,
                                    use_band16=use_band16,
                                )
                        finally:
                            mppi._GEMM_KERNELS.clear()
                            mppi._GEMM_KERNELS.update(saved)

                        assert len(captured) == 1
                        a, kw = captured[0]["args"], captured[0]["kwargs"]
                        kname = str(a[0]) if a else str(kw["name"])
                        in_n = list(a[1]) if len(a) > 1 else list(kw["input_names"])
                        out_n = list(a[2]) if len(a) > 2 else list(kw["output_names"])
                        ov = {
                            "x_q": "const device int8_t*",
                            "x_meta": "const device uint*",
                            "wq": "const device uint*",
                            "w_i8": "const device int8_t*",
                            "w_i4": "const device uint*",
                            "w_meta": "const device uint*",
                            "bias": f"const device {t_metal}*",
                            "out": f"device {t_metal}*",
                        }
                        msl_d = sg.build_standalone_msl(
                            kname, str(kw.get("header", "")), str(kw["source"]), in_n, out_n, t_metal=t_metal, buf_overrides=ov
                        )
                        msl_c = sg.build_standalone_msl(
                            kname,
                            str(kw.get("header", "")),
                            str(kw["source"]),
                            in_n,
                            out_n,
                            t_metal=t_metal,
                            buf_overrides=ov,
                            input_address_space="constant",
                        )
                        res = sg.compile_and_inspect_msl(msl_d, kname, const_msl_source=msl_c)
                        assert res.status == "ok", f"{kname}: {res.compile_error}"
                        assert res.spill_bytes == 0, f"{kname}: spill={res.spill_bytes}"
                        assert res.tg_sram_bytes is not None and res.tg_sram_bytes <= 32_768, (
                            f"{kname}: tg_sram_bytes={res.tg_sram_bytes}"
                        )
                        assert res.const_device_violation is False, f"{kname}: {res.const_device_error}"
                        assert res.hw_advisories == (), f"{kname}: hw_advisories={res.hw_advisories}"
