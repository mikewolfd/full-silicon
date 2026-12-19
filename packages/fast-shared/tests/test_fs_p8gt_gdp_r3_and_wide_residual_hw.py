"""Guarded live Metal GPU parity tests for promoted `fs-p8gt` Part A primitives.

Verifies on live Metal GPU (Base M5 / M4 Pro):
  1. `gdp_r3_delta_update` across `L in {64, 1024, 4096, 16384}` (including NemoChonk exact
     `H=24, Dk=128, Dv=64, R=3`, real learned `g0=0.999999` 1.04M-tok half-life, and `g=0.0`
     hard-reset tokens) with strictly FP32 `g_tok`/`beta_exp`/`state`.
  2. `gdp_r3_delta_update` `T=1` decode across `B in {1, 2, 4, 8, 16}` with carried FP32 state.
  3. Fused 3-stream `wide_residual_write_dual_read_norm`, `wide_residual_write`, and
     `wide_residual_read_norm` (`D=3072`, FP32 logits honoring FMA `#140`, `<= 3` BF16 ULPs).
  4. `clamped_squared_relu(16)` Metal kernel edge-case parity across `±inf`, `-0.0`, `0.0`,
     extreme magnitudes `±1000`, and honest bit-level IEEE `NaN` propagation (`fs-snqf`).
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.gdn_kernels import (
    clamped_squared_relu,
    gdp_r3_delta_update,
    gdp_r3_delta_update_fallback,
    wide_residual_read_norm,
    wide_residual_write,
    wide_residual_write_dual_read_norm,
)

pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Metal GPU device",
)


def _make_gdp_r3_inputs(
    b_sz: int,
    t_len: int,
    *,
    hk: int = 24,
    hv: int = 24,
    dk: int = 128,
    dv: int = 64,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 42,
    with_state: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None]:
    mx.random.seed(seed)
    q_r = mx.random.normal((b_sz, t_len, hk, dk), dtype=mx.float16).astype(mx.float32)  # guard: allow-fp32
    q = (q_r * mx.rsqrt(mx.sum(q_r * q_r, axis=-1, keepdims=True) + 1e-6) * (dk ** -0.5)).astype(dtype)
    k_r = mx.random.normal((b_sz, t_len * 3, hk, dk), dtype=mx.float16).astype(mx.float32)  # guard: allow-fp32
    k = (k_r * mx.rsqrt(mx.sum(k_r * k_r, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
    v = (mx.random.normal((b_sz, t_len * 3, hv, dv), dtype=mx.float16) * 0.5).astype(dtype)

    rng = np.random.default_rng(seed)
    g_np = np.empty((b_sz, t_len, hv), dtype=np.float32)
    g_np[:, :, 0] = np.float32(0.9999993)  # real NemoChonk L0 head (1.057M half-life)
    if hv > 1:
        g_np[:, :, 1] = np.float32(0.9985898)  # real NemoChonk L0 head (BF16 snaps to 1.0!)
    if hv > 2:
        g_np[:, :, 2] = np.float32(0.9999934)  # real NemoChonk L70 head (105.7K half-life)
    for hi in range(min(3, hv), hv):
        g_np[:, :, hi] = rng.uniform(0.75, 0.9995, size=(b_sz, t_len)).astype(np.float32)
    if t_len > 33 and hv > 3:
        g_np[:, 33, 3] = 0.0  # hard-reset token check

    beta_np = rng.uniform(0.05, 0.65, size=(b_sz, t_len * 3, hv)).astype(np.float32)
    st = (
        mx.array(rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.1, dtype=mx.float32)  # guard: allow-fp32
        if with_state
        else None
    )
    g = mx.array(g_np, dtype=mx.float32)  # guard: allow-fp32
    beta = mx.array(beta_np, dtype=mx.float32)  # guard: allow-fp32
    mx.eval(q, k, v, g, beta)
    if st is not None:
        mx.eval(st)
    return q, k, v, g, beta, st


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("with_state", [False, True])
def test_gdp_r3_metal_vs_numpy_fp32_ground_truth_L64_hw(dtype: mx.Dtype, with_state: bool) -> None:
    q, k, v, g, beta, st = _make_gdp_r3_inputs(
        1, 64, hk=4, hv=8, dk=128, dv=64, dtype=dtype, seed=11 + int(with_state), with_state=with_state
    )
    y_ref, st_ref = gdp_r3_delta_update_fallback(q, k, v, g, beta, st)
    y_gpu, st_gpu = gdp_r3_delta_update(q, k, v, g, beta, st, use_kernel=True)
    mx.eval(y_ref, st_ref, y_gpu, st_gpu)

    assert y_gpu.shape == y_ref.shape and y_gpu.dtype == dtype
    assert st_gpu.shape == st_ref.shape and st_gpu.dtype == mx.float32  # guard: allow-fp32
    y_err = float(np.max(np.abs(np.asarray(y_gpu.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))
    st_err = float(np.max(np.abs(np.asarray(st_gpu) - np.asarray(st_ref))))
    assert y_err <= 1e-3, f"L=64 y_err={y_err}"
    assert st_err <= 1e-5, f"L=64 st_err={st_err}"


@pytest.mark.parametrize("t_len", [64, 1024, 4096, 16384])
def test_gdp_r3_metal_long_context_g0_999999_retention_hw(t_len: int) -> None:
    """Verify exact FP32 decay retention g0^(L-1) across L in {64, 1024, 4096, 16384} (real NemoChonk dims)."""
    b_sz, h, dk, dv, r_cnt = 1, 24, 128, 64, 3
    q, k, v, g, beta, _ = _make_gdp_r3_inputs(
        b_sz, t_len, hk=h, hv=h, dk=dk, dv=dv, dtype=mx.bfloat16, seed=100 + t_len, with_state=False
    )
    # Verify single-pass prefill matches exact 2-chunk split carried-state execution (exact associative parity)
    split = t_len // 2
    y_full, st_full = gdp_r3_delta_update(q, k, v, g, beta, None, tile_rows=8, use_kernel=True)
    y_p1, st_p1 = gdp_r3_delta_update(
        q[:, :split], k[:, : split * r_cnt], v[:, : split * r_cnt], g[:, :split], beta[:, : split * r_cnt],
        None, tile_rows=8, use_kernel=True,
    )
    y_p2, st_p2 = gdp_r3_delta_update(
        q[:, split:], k[:, split * r_cnt :], v[:, split * r_cnt :], g[:, split:], beta[:, split * r_cnt :],
        st_p1, tile_rows=8, use_kernel=True,
    )
    mx.eval(y_full, st_full, y_p1, y_p2, st_p2)

    y_cat = mx.concatenate([y_p1, y_p2], axis=1)
    y_diff = float(mx.max(mx.abs(y_full.astype(mx.float32) - y_cat.astype(mx.float32))).item())
    st_diff = float(mx.max(mx.abs(st_full - st_p2)).item())
    assert np.isfinite(np.asarray(st_full)).all()
    assert y_diff <= 1e-4, f"L={t_len} split y_diff={y_diff}"
    assert st_diff <= 1e-5, f"L={t_len} split st_diff={st_diff}"

    # Verify exact analytical needle retention on real g0=0.9999993 & g0=0.9985898 (catches BF16 snap bug!)
    g_heads = np.array([0.9999993, 0.9985898] + [0.999] * (h - 2), dtype=np.float32)
    q_n = np.zeros((1, t_len, h, dk), dtype=np.float32)
    k_n = np.zeros((1, t_len * 3, h, dk), dtype=np.float32)
    v_n = np.zeros((1, t_len * 3, h, dv), dtype=np.float32)
    k_n[0, 0, :, 0] = 1.0
    v_n[0, 0, :, 0] = 1.0
    q_n[0, t_len - 1, :, 0] = 1.0
    b_n = np.zeros((1, t_len * 3, h), dtype=np.float32)
    b_n[0, 0, :] = 1.0
    g_n = np.broadcast_to(g_heads[None, None, :], (1, t_len, h)).copy()

    y_nd, st_nd = gdp_r3_delta_update(
        mx.array(q_n, dtype=mx.bfloat16),
        mx.array(k_n, dtype=mx.bfloat16),
        mx.array(v_n, dtype=mx.bfloat16),
        mx.array(g_n, dtype=mx.float32),
        mx.array(b_n, dtype=mx.float32),
        None,
        use_kernel=True,
    )
    mx.eval(y_nd, st_nd)
    got = np.asarray(st_nd)[0, :, 0, 0]
    exact = np.power(g_heads.astype(np.float64), t_len - 1)
    max_ret_err = float(np.max(np.abs(got - exact)))
    assert max_ret_err <= 1e-3, f"L={t_len} FP32 retention err={max_ret_err} (got={got[:2]}, exact={exact[:2]})"


@pytest.mark.parametrize("b_sz", [1, 2, 4, 8, 16])
def test_gdp_r3_metal_t1_decode_batches_hw(b_sz: int) -> None:
    q, k, v, g, beta, st = _make_gdp_r3_inputs(
        b_sz, 1, hk=24, hv=24, dk=128, dv=64, dtype=mx.bfloat16, seed=900 + b_sz, with_state=True
    )
    y_ref, st_ref = gdp_r3_delta_update_fallback(q, k, v, g, beta, st)
    y_gpu, st_gpu = gdp_r3_delta_update(q, k, v, g, beta, st, use_kernel=True)
    mx.eval(y_ref, st_ref, y_gpu, st_gpu)

    y_err = float(np.max(np.abs(np.asarray(y_gpu.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))
    st_err = float(np.max(np.abs(np.asarray(st_gpu) - np.asarray(st_ref))))
    assert y_err <= 1e-3, f"T=1 B={b_sz} y_err={y_err}"
    assert st_err <= 1e-5, f"T=1 B={b_sz} st_err={st_err}"


def test_wide_residual_metal_parity_hw() -> None:
    rng = np.random.default_rng(123)
    b, t, d = 2, 64, 3072
    streams = mx.array(rng.standard_normal((b, t, 3, d)).astype(np.float32) * 0.8, dtype=mx.bfloat16)
    upd = mx.array(rng.standard_normal((b, t, d)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    ret_l = mx.array([0.85, 0.90, 1.45], dtype=mx.float32)
    wr_l = mx.array([-3.2, -2.5, -4.1], dtype=mx.float32)
    ra_l = mx.array([1.09, -5.74, -5.57], dtype=mx.float32)
    rb_l = mx.array([-2.97, 6.50, -9.80], dtype=mx.float32)
    na = mx.array((1.0 + rng.standard_normal((d,)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
    nb = mx.array((1.0 + rng.standard_normal((d,)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(streams, upd, ret_l, wr_l, ra_l, rb_l, na, nb)

    s_ref, ya_ref, yb_ref = wide_residual_write_dual_read_norm(
        streams, upd, ret_l, wr_l, ra_l, na, rb_l, nb, eps=1e-5, max_forget=0.1, use_kernel=False
    )
    s_gpu, ya_gpu, yb_gpu = wide_residual_write_dual_read_norm(
        streams, upd, ret_l, wr_l, ra_l, na, rb_l, nb, eps=1e-5, max_forget=0.1, use_kernel=True
    )
    s_w = wide_residual_write(streams, upd, ret_l, wr_l, max_forget=0.1, use_kernel=True)
    ya_r = wide_residual_read_norm(s_w, ra_l, na, eps=1e-5, use_kernel=True)
    mx.eval(s_ref, ya_ref, yb_ref, s_gpu, ya_gpu, yb_gpu, s_w, ya_r)

    def _max_bf16_ulp(a: mx.array, b_arr: mx.array) -> int:
        au = np.asarray(a.view(mx.uint16), dtype=np.int32)
        bu = np.asarray(b_arr.view(mx.uint16), dtype=np.int32)
        return int(np.max(np.abs(au - bu)))

    assert _max_bf16_ulp(s_gpu, s_ref) <= 1
    assert _max_bf16_ulp(ya_gpu, ya_ref) <= 3
    assert _max_bf16_ulp(yb_gpu, yb_ref) <= 3
    assert _max_bf16_ulp(s_w, s_gpu) == 0
    assert _max_bf16_ulp(ya_r, ya_gpu) == 0


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_clamped_squared_relu_metal_extremes_and_nan_hw(dtype: mx.Dtype) -> None:
    vals = [
        float("-inf"), -1000.0, -500.0, -160.0, -16.0, -1.0, -1e-4, -0.0,
        0.0, 1e-4, 0.5, 4.0, 16.0, 32.0, 100.0, 160.0, 500.0, 1000.0,
        float("inf"), float("nan"),
    ]
    x = mx.array(vals, dtype=dtype)
    y_gpu = clamped_squared_relu(x, limit=16.0, use_kernel=True)
    y_ref = clamped_squared_relu(x, limit=16.0, use_kernel=False)
    mx.eval(y_gpu, y_ref)

    yg = np.asarray(y_gpu.astype(mx.float32))
    yr = np.asarray(y_ref.astype(mx.float32))
    assert np.all(yg[:9] == 0.0), f"{dtype}: expected exact 0.0 on x <= 0 / -inf"
    assert float(yg[-2]) == 256.0, f"{dtype}: expected exact 256.0 on +inf"
    assert math.isnan(float(yg[-1])), f"{dtype}: NaN must propagate"
    assert not np.any(np.isnan(yg[:-1])), f"{dtype}: no NaN bleed into finite entries"
    max_abs = float(np.max(np.abs(yg[:-1] - yr[:-1])))
    assert max_abs <= (1e-4 if dtype == mx.float32 else 0.0), f"{dtype}: max_abs={max_abs}"
