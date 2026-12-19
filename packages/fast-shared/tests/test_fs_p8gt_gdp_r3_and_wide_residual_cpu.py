"""Pure-CPU tests for promoted `fs-p8gt` Part A primitives in `fast_shared.gdn_kernels`.

Covers:
  1. MSL emission & offline `spill_guard` audit (`0 B` stack spill, `0` `const_device` violations,
     all 5 `fs-snqf` AIR precision contracts on `clamped_squared_relu(16)`, `no_fast_exp` on
     3-stream `wide_residual`).
  2. FP32-decay vs BF16 `g0 = 0.999999` (`1.04M`-tok half-life) long-horizon regression sentinel
     catching upstream `mlx-lm` PR `#2203` BF16 decay truncation (`g_tok -> 1.0`).
  3. 3-stream `wide_residual` FP32-logit guard honoring FMA `#140` + asymmetric stream specialization
     & zero-diff standalone vs dual-read equivalence.
  4. `clamped_squared_relu(16)` pure-CPU fallback edge cases (`-inf`, `-0.0`, `0.0`, `+inf`, `NaN`).
  5. Zero breaking changes to existing `R=1` `gdn_kernels` public API & AST builder registry hygiene.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import gdn_kernels as gdn
from fast_shared import spill_guard as sg


def test_existing_r1_gdn_api_preserved() -> None:
    expected_legacy = {
        "RMSNormGated",
        "ReplaySsmRingBuffer",
        "compute_gdn_gates",
        "fused_gdn_pre_recurrence",
        "gated_delta_update_fallback",
        "gdn_chunkwise_wy_prefill",
        "gdn_chunkwise_wy_should_auto",
        "gdn_delta_update",
        "gdn_delta_update_slot_indexed",
        "gdn_replay_ssm_flush",
        "gdn_tree_wy_verify",
        "normalize_gdn_qk",
        "normalize_gdn_qk_l2",
        "quantize_gdn_state_blk32",
        "quantize_gdn_state_ef4",
        "dequantize_gdn_state",
        "resolve_gdn_state_mode",
    }
    promoted_new = {
        "CLAMPED_SQUARED_RELU_DEFAULT_LIMIT",
        "GDP_R3_DEFAULT_PREFILL_TILE_ROWS",
        "GDP_R3_NUM_HOUSEHOLDER",
        "WIDE_RESIDUAL_DEFAULT_MAX_FORGET",
        "WIDE_RESIDUAL_NUM_STREAMS",
        "build_gdp_r3_spill_specs",
        "clamped_squared_relu",
        "gdp_r3_delta_update",
        "gdp_r3_delta_update_fallback",
        "wide_residual_read_norm",
        "wide_residual_write",
        "wide_residual_write_dual_read_norm",
    }
    exported = set(gdn.__all__)
    assert expected_legacy.issubset(exported)
    assert promoted_new.issubset(exported)
    # Confirm killed R=3 Chunkwise WY was NOT promoted
    assert not any("wy_c64" in name or "wy_c32" in name for name in exported)


def test_msl_sources_enforce_fp32_guards_and_nan_safety() -> None:
    # GDP R=3 strictly FP32 g_tok & beta_exp static_asserts
    assert 'static_assert(sizeof(*g_base) == sizeof(float), "g_tok must stay FP32 float")' in gdn._GDP_R3_VEC_TG_SOURCE
    assert 'static_assert(sizeof(*beta_base) == sizeof(float), "beta_exp must stay FP32 float")' in gdn._GDP_R3_VEC_TG_SOURCE
    assert "#pragma clang fp reassociate(off)" in gdn._GDP_R3_VEC_TG_SOURCE

    # wide_residual strictly FP32 logits honoring FMA #140
    assert 'static_assert(sizeof(*read_logit) == sizeof(float)' in gdn._WIDE_RESIDUAL_READ_NORM_SOURCE
    assert 'static_assert(sizeof(*retention_logit) == sizeof(float)' in gdn._WIDE_RESIDUAL_WRITE_SOURCE
    assert 'static_assert(sizeof(*write_logit) == sizeof(float)' in gdn._WIDE_RESIDUAL_WRITE_SOURCE
    assert 'static_assert(sizeof(*read_logit_a) == sizeof(float)' in gdn._WIDE_RESIDUAL_WRITE_DUAL_READ_NORM_SOURCE
    assert 'static_assert(sizeof(*read_logit_b) == sizeof(float)' in gdn._WIDE_RESIDUAL_WRITE_DUAL_READ_NORM_SOURCE
    assert "metal::precise::exp" in gdn._WIDE_RESIDUAL_HEADER

    # clamped_squared_relu(16) bit-level IEEE NaN guard honoring fs-snqf
    assert "0x7f800000u" in gdn._CLAMPED_SQUARED_RELU_HEADER
    assert "0x80000000u" in gdn._CLAMPED_SQUARED_RELU_HEADER
    assert "metal::precise::tanh" in gdn._CLAMPED_SQUARED_RELU_HEADER


def test_offline_spill_guard_zero_spill_and_precision_contracts() -> None:
    specs = gdn.build_gdp_r3_spill_specs()
    assert len(specs) == 20

    # Verify all 5 fs-snqf activation precision contracts are attached to every clamped_squared_relu variant
    csr_specs = [s for s in specs if "clamped_squared_relu" in s.key]
    assert len(csr_specs) == 3
    required_contracts = {"no_fast_tanh", "no_fast_exp", "no_fast_fmin", "no_fast_fmax", "no_fast_clamp"}
    for s in csr_specs:
        assert required_contracts.issubset(set(s.precision_contract))

    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        pytest.skip("Metal.framework offline CPU compiler unavailable on this host")

    results = sg.audit_kernel_specs(specs, max_workers=6, host_info=host_info)
    verdict = sg.evaluate_ratchet(results, mode="strict", gpu_generation=host_info.gpu_generation)
    assert verdict.passed and not verdict.failures, (
        f"spill_guard strict verdict failed on {host_info.gpu_generation}: {verdict.failures}"
    )
    for r in results:
        assert r.status == "ok", f"{r.key} failed: {r.compile_error}"
        assert r.spill_bytes == 0, f"{r.key} spilled {r.spill_bytes} B on {host_info.gpu_generation}"
        assert not r.const_device_violation, f"{r.key} const_device violation: {r.const_device_error}"


def test_spill_guard_repo_ast_registry_clean() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    missing = sg.check_registry_coverage(repo_root, packages=["fast-shared"])
    gdn_missing = [m for m in missing if m.startswith("fast_shared.gdn_kernels")]
    assert not gdn_missing, f"gdn_kernels AST registry regression: {gdn_missing}"


def test_gdp_r3_fp32_decay_vs_bf16_g0_999999_sentinel() -> None:
    """Catch upstream PR #2203 BF16 decay snap on learned g0=0.999999 & g0=0.99859."""
    # Real NemoChonk L0 learned baseline decays:
    # head 0: 0.9999993 (1.057M-tok half-life) -> BF16 snaps to 1.0
    # head 1: 0.9985898 (~491-tok half-life)   -> BF16 snaps to 1.0!
    g_heads = np.array([0.9999993, 0.9985898], dtype=np.float32)
    g_bf16 = np.asarray(mx.array(g_heads, dtype=mx.bfloat16).astype(mx.float32))
    assert float(g_bf16[0]) == 1.0 and float(g_bf16[1]) == 1.0, "BF16 snaps both heads to exact 1.0"

    # Over L=512 steps, write unit needle at t=0 along e_0, read at t=511 along e_0
    b_sz, t_len, h, dk, dv, r_cnt = 1, 512, 2, 16, 8, 3
    q = np.zeros((b_sz, t_len, h, dk), dtype=np.float32)
    k = np.zeros((b_sz, t_len * r_cnt, h, dk), dtype=np.float32)
    v = np.zeros((b_sz, t_len * r_cnt, h, dv), dtype=np.float32)
    k[0, 0, :, 0] = 1.0
    v[0, 0, :, 0] = 1.0
    q[0, t_len - 1, :, 0] = 1.0
    beta = np.zeros((b_sz, t_len * r_cnt, h), dtype=np.float32)
    beta[0, 0, :] = 1.0
    g_f32 = np.broadcast_to(g_heads[None, None, :], (b_sz, t_len, h)).copy()

    y_f32, st_f32 = gdn.gdp_r3_delta_update_fallback(
        mx.array(q, dtype=mx.bfloat16),
        mx.array(k, dtype=mx.bfloat16),
        mx.array(v, dtype=mx.bfloat16),
        mx.array(g_f32, dtype=mx.float32),
        mx.array(beta, dtype=mx.float32),
    )
    y_bug, _ = gdn.gdp_r3_delta_update_fallback(
        mx.array(q, dtype=mx.bfloat16),
        mx.array(k, dtype=mx.bfloat16),
        mx.array(v, dtype=mx.bfloat16),
        mx.array(g_f32, dtype=mx.bfloat16),  # simulated PR #2203 BF16 truncation bug
        mx.array(beta, dtype=mx.float32),
    )
    mx.eval(y_f32, st_f32, y_bug)

    expected = np.power(g_heads.astype(np.float64), t_len - 1)
    got_f32 = np.asarray(y_f32.astype(mx.float32))[0, t_len - 1, :, 0]
    got_bug = np.asarray(y_bug.astype(mx.float32))[0, t_len - 1, :, 0]
    assert abs(float(got_f32[1]) - float(expected[1])) < 0.005  # true ~0.4857 preserved in FP32!
    assert abs(float(got_bug[1]) - float(expected[1])) > 0.50   # BF16 bug collapses to 1.0 (+0.514 err!)
    assert st_f32.dtype == mx.float32


def test_gdp_r3_non_commuting_householder_order_and_empty_validation() -> None:
    rng = np.random.default_rng(19)
    b_sz, t_len, hk, hv, dk, dv, r_cnt = 1, 5, 2, 4, 8, 6, 3
    q = mx.array(rng.standard_normal((b_sz, t_len, hk, dk)).astype(np.float32), dtype=mx.bfloat16)
    k = mx.array(rng.standard_normal((b_sz, t_len * r_cnt, hk, dk)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((b_sz, t_len * r_cnt, hv, dv)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    g = mx.array(rng.uniform(0.9, 0.999999, size=(b_sz, t_len, hv)).astype(np.float32), dtype=mx.float32)
    beta = mx.array(rng.uniform(0.1, 0.7, size=(b_sz, t_len * r_cnt, hv)).astype(np.float32), dtype=mx.float32)

    # Comparing single full call vs chunked sequential carried-state calls verifies associative continuity
    y_full, st_full = gdn.gdp_r3_delta_update(q, k, v, g, beta, None, use_kernel=False)
    y_p1, st_p1 = gdn.gdp_r3_delta_update(q[:, :2], k[:, :6], v[:, :6], g[:, :2], beta[:, :6], None, use_kernel=False)
    y_p2, st_p2 = gdn.gdp_r3_delta_update(q[:, 2:], k[:, 6:], v[:, 6:], g[:, 2:], beta[:, 6:], st_p1, use_kernel=False)
    mx.eval(y_full, st_full, y_p1, y_p2, st_p2)
    np.testing.assert_allclose(np.asarray(st_full), np.asarray(st_p2), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(y_full.astype(mx.float32)),
        np.asarray(mx.concatenate([y_p1, y_p2], axis=1).astype(mx.float32)),
        atol=1e-6,
    )

    # Empty T=0 handling
    y0, st0 = gdn.gdp_r3_delta_update(
        mx.zeros((1, 0, hk, dk), dtype=mx.bfloat16),
        mx.zeros((1, 0, hk, dk), dtype=mx.bfloat16),
        mx.zeros((1, 0, hv, dv), dtype=mx.bfloat16),
        mx.zeros((1, 0, hv), dtype=mx.float32),
        mx.zeros((1, 0, hv), dtype=mx.float32),
        st_full,
        use_kernel=False,
    )
    mx.eval(y0, st0)
    assert y0.shape == (1, 0, hv, dv) and st0.shape == st_full.shape


def test_wide_residual_fp32_logits_and_dual_read_fallback_cpu() -> None:
    """Honors FMA #140: small asymmetric wide_residual logits stay FP32 without collapsing."""
    rng = np.random.default_rng(77)
    b, t, d = 2, 4, 64
    streams = mx.array(rng.standard_normal((b, t, 3, d)).astype(np.float32), dtype=mx.bfloat16)
    upd = mx.array(rng.standard_normal((b, t, d)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    ret_l = mx.array([0.850123, 0.900456, 1.450789], dtype=mx.float32)
    wr_l = mx.array([-3.2001, -2.5002, -4.1003], dtype=mx.float32)
    ra_l = mx.array([1.09, -5.74, -5.57], dtype=mx.float32)
    rb_l = mx.array([-2.97, 6.50, -9.80], dtype=mx.float32)
    na = mx.array((1.0 + rng.standard_normal((d,)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
    nb = mx.array((1.0 + rng.standard_normal((d,)) * 0.1).astype(np.float32), dtype=mx.bfloat16)

    s_dual, ya_dual, yb_dual = gdn.wide_residual_write_dual_read_norm(
        streams, upd, ret_l, wr_l, ra_l, na, rb_l, nb, eps=1e-5, max_forget=0.1, use_kernel=False
    )
    s_solo = gdn.wide_residual_write(streams, upd, ret_l, wr_l, max_forget=0.1, use_kernel=False)
    ya_solo = gdn.wide_residual_read_norm(s_solo, ra_l, na, eps=1e-5, use_kernel=False)
    yb_solo = gdn.wide_residual_read_norm(s_solo, rb_l, nb, eps=1e-5, use_kernel=False)
    mx.eval(s_dual, ya_dual, yb_dual, s_solo, ya_solo, yb_solo)

    np.testing.assert_array_equal(np.asarray(s_dual.astype(mx.float32)), np.asarray(s_solo.astype(mx.float32)))
    np.testing.assert_array_equal(np.asarray(ya_dual.astype(mx.float32)), np.asarray(ya_solo.astype(mx.float32)))
    np.testing.assert_array_equal(np.asarray(yb_dual.astype(mx.float32)), np.asarray(yb_solo.astype(mx.float32)))

    with pytest.raises(ValueError, match="wide_residual expects streams shape"):
        gdn.wide_residual_read_norm(mx.zeros((1, 2, 4, d)), ra_l, na, use_kernel=False)


def test_clamped_squared_relu_fallback_edge_cases_and_nan_cpu() -> None:
    vals = [
        float("-inf"), -1000.0, -16.0, -0.0, 0.0, 0.5, 4.0, 16.0, 100.0, 500.0, float("inf"), float("nan")
    ]
    for dt in (mx.float32, mx.bfloat16, mx.float16):
        x = mx.array(vals, dtype=dt)
        y = gdn.clamped_squared_relu(x, limit=16.0, use_kernel=False)
        mx.eval(y)
        yf = np.asarray(y.astype(mx.float32))
        assert np.all(yf[:5] == 0.0), f"{dt}: expected exact 0.0 for x <= 0"
        assert float(yf[-2]) == 256.0, f"{dt}: expected exact 256.0 for +inf"
        assert math.isnan(float(yf[-1])), f"{dt}: NaN must propagate"
        assert not np.any(np.isnan(yf[:-1])), f"{dt}: non-NaN entries must stay finite"

    with pytest.raises(ValueError, match="limit must be finite > 0"):
        gdn.clamped_squared_relu(mx.array([1.0]), limit=0.0, use_kernel=False)


def test_gdp_r3_and_wide_residual_strict_shape_validation() -> None:
    """Reject mismatched shapes before GPU dispatch to prevent OOB reads."""
    q = mx.zeros((1, 2, 2, 8), dtype=mx.bfloat16)
    k_ok = mx.zeros((1, 6, 2, 8), dtype=mx.bfloat16)
    v_ok = mx.zeros((1, 6, 4, 6), dtype=mx.bfloat16)
    g_ok = mx.ones((1, 2, 4), dtype=mx.float32)
    b_ok = mx.ones((1, 6, 4), dtype=mx.float32)

    with pytest.raises(ValueError, match="k_exp shape"):
        gdn.gdp_r3_delta_update(q, mx.zeros((1, 6, 4, 8), dtype=mx.bfloat16), v_ok, g_ok, b_ok, use_kernel=False)
    with pytest.raises(ValueError, match="state shape"):
        gdn.gdp_r3_delta_update(q, k_ok, v_ok, g_ok, b_ok, state=mx.zeros((1, 4, 8, 8), dtype=mx.float32), use_kernel=False)

    streams = mx.zeros((1, 2, 3, 16), dtype=mx.bfloat16)
    r3 = mx.zeros((3,), dtype=mx.float32)
    with pytest.raises(ValueError, match="norm_weight"):
        gdn.wide_residual_read_norm(streams, r3, mx.ones((8,), dtype=mx.bfloat16), use_kernel=False)
    with pytest.raises(ValueError, match="update shape"):
        gdn.wide_residual_write(streams, mx.zeros((1, 2, 8), dtype=mx.bfloat16), r3, r3, use_kernel=False)
