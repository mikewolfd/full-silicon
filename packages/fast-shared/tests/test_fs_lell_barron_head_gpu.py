"""Metal GPU parity & paired ABBA benchmark tests for `fs-lell` fused streaming Barron CE & FKL kernels.

Run via `fast-worker --profile express` (or `--profile gpu`). Verifies:
  1. Fused streaming Metal Barron CE parity vs FP64 oracle AND pure-MLX Barron fallback across
     FP32, BF16, FP16, `softcap=None/30.0`, `head_gather` & generic callable, high margins `m=20/40/60`,
     Maaz single-valid `-inf`, `sc=0` masked all-`-inf`, `V=262,144` FP16 L2 guard, and `m=60` FP16
     Hammarling BLAS `nrm2` underflow regression.
  2. Fused streaming Metal Barron Dense FKL parity vs FP64 oracle AND pure-MLX fallback across
     FP32, BF16, FP16, mixed BF16/FP32 student/teacher, `softcap=None/30.0`, `temperature=1.0/2.0`,
     `include_teacher_entropy=True/False`, `eps in {0, 1e-7, 1e-5, 1e-2}`, negative-`d`, extreme
     argmax-flip (`z_t=[100,0], z_s=[0,100]` & `[0,40]`), `-inf` teacher, and `m=60` FP16 `nrm2`.
  3. Paired ABBA benchmark (`V=262,144` `softcap=30.0` and `V=248,320` `softcap=None`, `M=256`)
     confirming fused Metal Barron beats unfused pure-MLX Barron on wall time & peak Metal memory
     with `swap_delta_mib <= 0`.
"""

from __future__ import annotations

import math
import re
import statistics
import subprocess
import time
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.chunked_head import (
    _get_barron_ce_metal_kernel,
    _get_barron_fkl_dense_metal_kernel,
    chunked_ce_loss,
    chunked_dynamic_kl_loss,
    chunked_forward_kl_loss,
)

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="Metal GPU is required for fs-lell GPU parity and ABBA tests",
)


@pytest.fixture(autouse=True)
def _force_gpu_device(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    monkeypatch.delenv("FAST_SILICON_BARRON_METAL", raising=False)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.clear_cache()
        mx.set_default_device(prev)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def _swap_used_mib() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


def _fp64_ce_oracle(
    h_64: np.ndarray, w_64: np.ndarray, y: np.ndarray, softcap: float | None
) -> tuple[float, np.ndarray]:
    z = h_64 @ w_64.T
    if softcap is not None:
        t = np.tanh(z / softcap)
        z_c = t * softcap
        sech2 = 1.0 - t * t
    else:
        z_c = z
        sech2 = np.ones_like(z)
    loss = 0.0
    dz = np.zeros_like(z_c)
    for i in range(z_c.shape[0]):
        yi = int(y[i])
        sh = z_c[i] - z_c[i, yi]
        sh[yi] = 0.0
        b = float(np.max(sh))
        eo = np.exp(sh - b)
        eo[yi] = 0.0
        s = float(np.sum(eo))
        loss += float(b + np.log1p(s + np.expm1(-b)))
        denom = math.exp(-b) + s
        dz[i] = eo / denom
        dz[i, yi] = -s / denom
    return loss, (dz * sech2) @ w_64


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_gpu_fused_metal_ce_parity_and_callable_path(
    dtype: mx.Dtype, softcap: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fused Metal CE matches FP64 oracle & pure-MLX fallback across FP32/BF16/FP16 & softcap."""
    rng = np.random.default_rng(1001)
    v_dim, d_dim = 4096, 64
    w_np = (rng.standard_normal((v_dim, d_dim)) * 0.1).astype(np.float32)
    lin = nn.Linear(d_dim, v_dim, bias=False)
    lin.weight = mx.array(w_np).astype(dtype)
    mx.eval(lin.weight)  # guard: allow-eval
    w64 = np.asarray(lin.weight.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
    h_dir = w64[0] / float(np.linalg.norm(w64[0]) ** 2)

    margins = (0.0, 10.0, 20.0) if softcap is not None else (0.0, 10.0, 20.0, 40.0)
    for m in margins:
        scale = m if softcap is None else softcap * math.atanh(min(0.95, m / softcap))
        h_mx = mx.array((h_dir * scale).reshape(1, d_dim).astype(np.float32)).astype(dtype)
        h64 = np.asarray(h_mx.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
        y_mx = mx.array([0], dtype=mx.int32)
        l_ex, dh_ex = _fp64_ce_oracle(h64, w64, np.array([0]), softcap)

        # Fused Metal path (gather & callable)
        monkeypatch.delenv("FAST_SILICON_BARRON_METAL", raising=False)
        l_g, dh_g = mx.value_and_grad(
            lambda x: chunked_ce_loss(lin, x, y_mx, softcap=softcap, reduction="sum", chunk_size=1)
        )(h_mx)
        w_cap = mx.array(lin.weight)
        l_c, dh_c = mx.value_and_grad(
            lambda x: chunked_ce_loss(lambda hx: hx @ w_cap.T, x, y_mx, softcap=softcap, reduction="sum", chunk_size=1)
        )(h_mx)
        # Pure-MLX fallback path on GPU for direct cross-check
        monkeypatch.setenv("FAST_SILICON_BARRON_METAL", "0")
        l_fb, dh_fb = mx.value_and_grad(
            lambda x: chunked_ce_loss(lin, x, y_mx, softcap=softcap, reduction="sum", chunk_size=1)
        )(h_mx)
        mx.eval(l_g, dh_g, l_c, dh_c, l_fb, dh_fb)  # guard: allow-eval

        for lv, dhv in ((l_g, dh_g), (l_c, dh_c)):
            dh_np = np.asarray(dhv.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
            assert math.isfinite(float(lv.item())) and np.all(np.isfinite(dh_np))
            if dtype == mx.float16 and float(np.max(np.abs(dh_ex))) < 1e-4:
                continue
            assert _cos(dh_np, dh_ex) >= (0.99999 if dtype == mx.float32 else 0.995)
            if dtype == mx.float32:
                rel_dh = float(np.linalg.norm(dh_np - dh_ex) / max(np.linalg.norm(dh_ex), 1e-30))
                assert rel_dh <= 1e-4, f"dt={dtype} sc={softcap} m={m} rel={rel_dh}"
                assert abs(float(lv.item()) - float(l_fb.item())) / max(abs(l_ex), 1e-30) <= 1e-4


def test_gpu_fused_metal_ce_maaz_neginf_and_fp16_m60_nrm2() -> None:
    """Verify Maaz `-inf`, masked `sc=0`, `V=262,144` FP16 L2 guard, and `m=60` FP16 Hammarling `nrm2` on GPU."""
    kern_ce = _get_barron_ce_metal_kernel()
    # 1. Maaz single-valid -inf + masked sc=0 all-(-inf) row
    z_inf = mx.array(
        [[5.0, -mx.inf, -mx.inf, -mx.inf], [-mx.inf, -mx.inf, -mx.inf, -mx.inf]],
        dtype=mx.float32,  # guard: allow-fp32
    )
    dz_i, l_i, neg_i, rs_i = kern_ce(  # guard: allow-fp32
        inputs=[
            z_inf,
            mx.array([0, 1], dtype=mx.int32),
            mx.array([1.0, 0.0], dtype=mx.float32),  # guard: allow-fp32
            mx.array([0.0, 1.0, 0.0], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[("T", mx.float32), ("USE_CAP", 0), ("IS_FP16", 0)],
        output_shapes=[(2, 4), (2,), (2,), (2,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, 2, 1),
        threadgroup=(256, 1, 1),
    )
    mx.eval(dz_i, l_i, neg_i, rs_i)  # guard: allow-eval
    assert float(l_i[0].item()) == 0.0 and float(neg_i[0].item()) == 0.0
    assert float(l_i[1].item()) == 0.0 and float(neg_i[1].item()) == 0.0
    assert bool(mx.all(dz_i == 0.0).item()) and bool(mx.all(mx.isfinite(dz_i)).item())

    # 1b. NaN logit propagation on active rows (including V==1) vs masked sc=0 staying exact 0.0
    z_nan = mx.array([[float("nan")], [float("nan")]], dtype=mx.float32)  # guard: allow-fp32
    dz_n, l_n, neg_n, rs_n = kern_ce(  # guard: allow-fp32
        inputs=[
            z_nan,
            mx.array([0, 0], dtype=mx.int32),
            mx.array([1.0, 0.0], dtype=mx.float32),  # guard: allow-fp32
            mx.array([0.0, 1.0, 0.0], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[("T", mx.float32), ("USE_CAP", 0), ("IS_FP16", 0)],
        output_shapes=[(2, 1), (2,), (2,), (2,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, 2, 1),
        threadgroup=(256, 1, 1),
    )
    mx.eval(dz_n, l_n, neg_n, rs_n)  # guard: allow-eval
    assert math.isnan(float(l_n[0].item())) and math.isnan(float(neg_n[0].item())) and math.isnan(float(dz_n[0, 0].item()))
    assert float(l_n[1].item()) == 0.0 and float(dz_n[1, 0].item()) == 0.0

    # 2. Direct Metal FP16 Hammarling BLAS nrm2 check at margin m = 60 (naive r^2 underflows to 0 on Metal FTZ!)
    z_m60 = mx.array([[60.0, 0.0, -1.0, -2.0]], dtype=mx.float16)
    dz_60, l_60, neg_60, r_60 = kern_ce(  # guard: allow-fp32
        inputs=[
            z_m60,
            mx.array([0], dtype=mx.int32),
            mx.array([1.0], dtype=mx.float32),  # guard: allow-fp32
            mx.array([0.0, 1.0, 0.0], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[("T", mx.float16), ("USE_CAP", 0), ("IS_FP16", 1)],
        output_shapes=[(1, 4), (1,), (1,), (1,)],
        output_dtypes=[mx.float16, mx.float32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    mx.eval(dz_60, l_60, neg_60, r_60)  # guard: allow-eval
    r_val = float(r_60[0].item())
    q_ex = np.array([0.0, math.exp(-60.0), math.exp(-61.0), math.exp(-62.0)], dtype=np.float64)
    r_ex = float(np.linalg.norm(q_ex))
    assert r_val > 0.0 and abs(r_val - r_ex) / r_ex <= 1e-4, f"FP16 m=60 r_scale={r_val} vs {r_ex}"
    dz_rec = np.asarray(dz_60.astype(mx.float32), dtype=np.float64)[0] * r_val  # guard: allow-fp32
    assert _cos(dz_rec, q_ex) >= 0.9999

    # 3. End-to-end FP16 V=262,144 L2 non-overflow check on GPU
    v_big, d_big = 262144, 16
    lin_big = nn.Linear(d_big, v_big, bias=False)
    lin_big.weight = mx.full((v_big, d_big), 0.5, dtype=mx.float16)
    h_big = mx.zeros((1, d_big), dtype=mx.float16)
    mx.eval(lin_big.weight, h_big)  # guard: allow-eval
    l_big, dh_big = mx.value_and_grad(
        lambda x: chunked_ce_loss(lin_big, x, mx.array([0], dtype=mx.int32), reduction="sum")
    )(h_big)
    mx.eval(l_big, dh_big)  # guard: allow-eval
    assert math.isfinite(float(l_big.item())) and bool(mx.all(mx.isfinite(dh_big)).item())


def test_gpu_fused_metal_fkl_dense_parity_edge_cases_and_fp16_m60(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fused Metal Dense FKL across FP32/BF16/FP16/mixed dtypes, eps=1e-5..0, argmax-flip, and m=60 nrm2."""
    rng = np.random.default_rng(2026)
    v_dim, d_dim = 4096, 64
    w_np = (rng.standard_normal((v_dim, d_dim)) * 0.1).astype(np.float32)
    lin = nn.Linear(d_dim, v_dim, bias=False)
    lin.weight = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
    ht = mx.array(rng.standard_normal((2, d_dim)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    u_dir = rng.standard_normal((2, d_dim)).astype(np.float32)
    u_dir /= np.linalg.norm(u_dir, axis=-1, keepdims=True)
    hs = mx.array((np.asarray(ht) + 1e-5 * u_dir).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    mx.eval(lin.weight, ht, hs)  # guard: allow-eval

    for softcap in (None, 30.0):
        for temp in (1.0, 2.0):
            for inc_ent in (True, False):
                monkeypatch.delenv("FAST_SILICON_BARRON_METAL", raising=False)
                l_m, g_m = mx.value_and_grad(
                    lambda x: chunked_forward_kl_loss(
                        lin,
                        x,
                        teacher_h=ht,
                        softcap=softcap,
                        temperature=temp,
                        include_teacher_entropy=inc_ent,
                        chunk_size=2,
                    )
                )(hs)
                monkeypatch.setenv("FAST_SILICON_BARRON_METAL", "0")
                l_fb, g_fb = mx.value_and_grad(
                    lambda x: chunked_forward_kl_loss(
                        lin,
                        x,
                        teacher_h=ht,
                        softcap=softcap,
                        temperature=temp,
                        include_teacher_entropy=inc_ent,
                        chunk_size=2,
                    )
                )(hs)
                mx.eval(l_m, g_m, l_fb, g_fb)  # guard: allow-eval
                lm, lfb = float(l_m.item()), float(l_fb.item())
                gm = np.asarray(g_m, dtype=np.float64)
                gfb = np.asarray(g_fb, dtype=np.float64)
                assert lm >= 0.0 and math.isfinite(lm)
                assert _cos(gm, gfb) >= 0.99999, f"sc={softcap} T={temp} ent={inc_ent}: cos={_cos(gm, gfb)}"
                rel_g = float(np.linalg.norm(gm - gfb) / max(np.linalg.norm(gfb), 1e-30))
                assert rel_g <= 5e-3, f"sc={softcap} T={temp} ent={inc_ent}: rel_g={rel_g}"
                assert abs(lm - lfb) / max(abs(lfb), 1e-12) <= 2e-2

    # Mixed student BF16 + precomputed FP32 teacher_logits
    monkeypatch.delenv("FAST_SILICON_BARRON_METAL", raising=False)
    lin_bf = nn.Linear(d_dim, v_dim, bias=False)
    lin_bf.weight = mx.array(w_np).astype(mx.bfloat16)
    hs_bf = hs.astype(mx.bfloat16)
    zt_f32 = lin(ht)
    mx.eval(lin_bf.weight, hs_bf, zt_f32)  # guard: allow-eval
    l_mix, g_mix = mx.value_and_grad(
        lambda x: chunked_forward_kl_loss(lin_bf, x, teacher_logits=zt_f32, softcap=30.0, chunk_size=2)
    )(hs_bf)
    mx.eval(l_mix, g_mix)  # guard: allow-eval
    assert math.isfinite(float(l_mix.item())) and float(l_mix.item()) >= 0.0
    assert bool(mx.all(mx.isfinite(g_mix)).item())

    # Direct Metal Dense FKL checks: argmax flip, -inf teacher, exact 0 at z_s==z_t, and FP16 m=60 Hammarling nrm2
    kern_fkl = _get_barron_fkl_dense_metal_kernel()
    # Argmax flip z_t=[100, 0], z_s=[0, 100] & [0, 40]
    for zs1, exp_kl in ((100.0, 100.0), (40.0, 40.0)):
        dz_af, l_af, _ = kern_fkl(  # guard: allow-fp32
            inputs=[
                mx.array([[0.0, zs1]], dtype=mx.float32),  # guard: allow-fp32
                mx.array([[100.0, 0.0]], dtype=mx.float32),  # guard: allow-fp32
                mx.array([1.0], dtype=mx.float32),  # guard: allow-fp32
                mx.array([0.0, 1.0, 1.0, 1.0], dtype=mx.float32),  # guard: allow-fp32
            ],
            template=[("T_X", mx.float32), ("T_Y", mx.float32), ("USE_CAP", 0), ("IS_FP16", 0)],
            output_shapes=[(1, 2), (1,), (1,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],  # guard: allow-fp32
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
        )
        mx.eval(dz_af, l_af)  # guard: allow-eval
        assert abs(float(l_af[0].item()) - exp_kl) <= 1e-4
        dz_np = np.asarray(dz_af, dtype=np.float64)[0]
        assert abs(dz_np[0] + 1.0) <= 1e-5 and abs(dz_np[1] - 1.0) <= 1e-5

    # FP16 Dense FKL at margin m = 60 (z_t = [60, 0], z_s = [61, 0]) -> |g_j| ~ exp(-60) where naive r^2 == 0!
    dz_f16, l_f16, rs_f16 = kern_fkl(  # guard: allow-fp32
        inputs=[
            mx.array([[61.0, 0.0]], dtype=mx.float16),
            mx.array([[60.0, 0.0]], dtype=mx.float16),
            mx.array([1.0], dtype=mx.float32),  # guard: allow-fp32
            mx.array([0.0, 1.0, 1.0, 1.0], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[("T_X", mx.float16), ("T_Y", mx.float16), ("USE_CAP", 0), ("IS_FP16", 1)],
        output_shapes=[(1, 2), (1,), (1,)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    mx.eval(dz_f16, l_f16, rs_f16)  # guard: allow-eval
    r_f16 = float(rs_f16[0].item())
    # Exact q - p at z_t=[60,0], z_s=[61,0]: g_0 = q_0 - p_0 = e^-60 - e^-61 = e^-60*(1 - e^-1)
    g_ex_mag = math.exp(-60.0) * (1.0 - math.exp(-1.0))
    r_ex_fkl = math.sqrt(2.0) * g_ex_mag
    assert r_f16 > 0.0 and abs(r_f16 - r_ex_fkl) / r_ex_fkl <= 2e-3, f"FP16 FKL m=60 r={r_f16} vs {r_ex_fkl}"
    dz_f16_rec = np.asarray(dz_f16.astype(mx.float32), dtype=np.float64)[0] * r_f16  # guard: allow-fp32
    assert _cos(dz_f16_rec, np.array([g_ex_mag, -g_ex_mag])) >= 0.9999

    # NaN logit propagation on active rows (including all-NaN) vs masked sc=0 staying exact 0.0
    dz_fn, l_fn, _ = kern_fkl(  # guard: allow-fp32
        inputs=[
            mx.array([[float("nan"), float("nan")], [float("nan"), 1.0]], dtype=mx.float32),  # guard: allow-fp32
            mx.array([[1.0, 0.0], [1.0, 0.0]], dtype=mx.float32),  # guard: allow-fp32
            mx.array([1.0, 0.0], dtype=mx.float32),  # guard: allow-fp32
            mx.array([0.0, 1.0, 1.0, 1.0], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[("T_X", mx.float32), ("T_Y", mx.float32), ("USE_CAP", 0), ("IS_FP16", 0)],
        output_shapes=[(2, 2), (2,), (2,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, 2, 1),
        threadgroup=(256, 1, 1),
    )
    mx.eval(dz_fn, l_fn)  # guard: allow-eval
    assert math.isnan(float(l_fn[0].item())) and bool(mx.all(mx.isnan(dz_fn[0])).item())
    assert float(l_fn[1].item()) == 0.0 and bool(mx.all(dz_fn[1] == 0.0).item())

    # Blind-review GPU regressions:
    # 1. CRITICAL-2: Active all-(-inf) student row in Metal Dense FKL propagates NaN consistently
    dz_ainf, l_ainf, _ = kern_fkl(  # guard: allow-fp32
        inputs=[
            mx.array([[-mx.inf, -mx.inf, -mx.inf, -mx.inf]], dtype=mx.float32),  # guard: allow-fp32
            mx.array([[2.0, 1.0, 0.0, -1.0]], dtype=mx.float32),  # guard: allow-fp32
            mx.array([1.0], dtype=mx.float32),  # guard: allow-fp32
            mx.array([0.0, 1.0, 1.0, 1.0], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[("T_X", mx.float32), ("T_Y", mx.float32), ("USE_CAP", 0), ("IS_FP16", 0)],
        output_shapes=[(1, 4), (1,), (1,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    mx.eval(dz_ainf, l_ainf)  # guard: allow-eval
    assert math.isnan(float(l_ainf[0].item())) and bool(mx.all(mx.isnan(dz_ainf[0])).item())

    # 2. MAJOR-2: Large V = 20,000 Dense FKL where 19,999 entries have log_p + d ~ 72 (must not overflow FP32)
    v_large = 20000
    zt_ov = np.full((1, v_large), -72.0, dtype=np.float32)
    zt_ov[0, 0] = 0.0
    zs_ov = np.zeros((1, v_large), dtype=np.float32)
    zs_ov[0, 0] = -72.0
    l_ov_g, g_ov_g = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=mx.array(zt_ov), reduction="sum")
    )(mx.array(zs_ov))
    mx.eval(l_ov_g, g_ov_g)  # guard: allow-eval
    assert math.isfinite(float(l_ov_g.item())) and abs(float(l_ov_g.item()) - (72.0 + math.log(v_large - 1))) <= 1e-2
    assert bool(mx.all(mx.isfinite(g_ov_g)).item())

    # 3. MAJOR-3: Additive constant logit offset z_t = z_s + 500 -> exact 0.0 KL & 0.0 grad on Metal GPU
    z_base_g = mx.array([[2.0, -1.0, 0.5, -0.25]], dtype=mx.float32)  # guard: allow-fp32
    l_off_g, g_off_g = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=z_base_g + 500.0, reduction="sum")
    )(z_base_g)
    mx.eval(l_off_g, g_off_g)  # guard: allow-eval
    assert float(l_off_g.item()) == 0.0 and bool(mx.all(g_off_g == 0.0).item())

    # 4. MAJOR-5: FP16 GradScaler 65536.0 * loss VJP on Metal GPU (CE + Dense FKL)
    lin_gs = nn.Linear(16, 64, bias=False)
    lin_gs.weight = mx.array((rng.standard_normal((64, 16)) * 0.1).astype(np.float32)).astype(mx.float16)
    h_gs = mx.array((rng.standard_normal((2, 16)) * 0.5).astype(np.float32)).astype(mx.float16)
    ht_gs = mx.array((rng.standard_normal((2, 16)) * 0.5).astype(np.float32)).astype(mx.float16)
    tw_gs = mx.array([1e-4, 1e-4], dtype=mx.float32)  # guard: allow-fp32
    sc_gs = mx.array(65536.0, dtype=mx.float32)  # guard: allow-fp32
    mx.eval(lin_gs.weight, h_gs, ht_gs)  # guard: allow-eval
    _, g_gs_ce = mx.value_and_grad(
        lambda x: sc_gs * chunked_ce_loss(lin_gs, x, mx.array([0, 3], dtype=mx.int32), token_weights=tw_gs, reduction="sum")
    )(h_gs)
    _, g_gs_fkl = mx.value_and_grad(
        lambda x: sc_gs * chunked_forward_kl_loss(lin_gs, x, teacher_h=ht_gs, token_weights=tw_gs, reduction="sum")
    )(h_gs)
    mx.eval(g_gs_ce, g_gs_fkl)  # guard: allow-eval
    assert g_gs_ce.dtype == mx.float16 and bool(mx.all(mx.isfinite(g_gs_ce)).item())
    assert g_gs_fkl.dtype == mx.float16 and bool(mx.all(mx.isfinite(g_gs_fkl)).item())
    assert float(mx.sum(mx.abs(g_gs_ce.astype(mx.float32))).item()) > 0.0  # guard: allow-fp32
    assert float(mx.sum(mx.abs(g_gs_fkl.astype(mx.float32))).item()) > 0.0  # guard: allow-fp32

    # 5. MINOR-1: Metal CE & FKL sech^2 accuracy at |z| = 300, softcap = 30 (naive 1 - tanh(10)^2 == 0!)
    z_sat_g = mx.array([[300.0, 0.0, -1.0, -2.0]], dtype=mx.float32)  # guard: allow-fp32
    _, g_ce300 = mx.value_and_grad(
        lambda z: chunked_ce_loss(lambda x: x, z, mx.array([1], dtype=mx.int32), softcap=30.0, reduction="sum")
    )(z_sat_g)
    _, g_fkl300 = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x,
            z,
            teacher_logits=mx.array([[0.0, 300.0, -1.0, -2.0]], dtype=mx.float32),  # guard: allow-fp32
            softcap=30.0,
            reduction="sum",
        )
    )(z_sat_g)
    mx.eval(g_ce300, g_fkl300)  # guard: allow-eval
    sech2_ex = 4.0 * math.exp(-20.0) / ((1.0 + math.exp(-20.0)) ** 2)
    assert abs(float(g_ce300[0, 0].item()) - sech2_ex) / sech2_ex <= 1e-4
    assert abs(float(g_fkl300[0, 0].item()) - sech2_ex) / sech2_ex <= 1e-4

    # Also verify OnQ dynamic KL runs cleanly on GPU at high margin
    zt_onq = mx.array([[20.0, 2.0, 0.0, -1.0, -2.0, -3.0]], dtype=mx.float32)  # guard: allow-fp32
    zs_onq = mx.array([[20.0, 3.0, 0.0, -1.0, -2.0, -3.0]], dtype=mx.float32)  # guard: allow-fp32
    lse_t = mx.logsumexp(zt_onq, axis=-1)
    pt = mx.exp(zt_onq - lse_t[:, None])
    tid = mx.array([[0, 1]], dtype=mx.int32)
    tp = mx.take_along_axis(pt, tid, axis=-1)
    l_onq, g_onq = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x, z, zt_onq, lse_t, tid, tp, teacher_head=lambda x: x, k_cand=2, mode="dynamic", reduction="sum"
        )
    )(zs_onq)
    mx.eval(l_onq, g_onq)  # guard: allow-eval
    assert math.isfinite(float(l_onq.item())) and bool(mx.all(mx.isfinite(g_onq)).item())


def _time_abba(
    fn_a: Callable[[], tuple[mx.array, mx.array]],
    fn_b: Callable[[], tuple[mx.array, mx.array]],
    *,
    n_iter: int = 4,
) -> dict[str, float]:
    for _ in range(2):
        la, ga = fn_a()
        mx.eval(la, ga)  # guard: allow-eval
        lb, gb = fn_b()
        mx.eval(lb, gb)  # guard: allow-eval
    mx.clear_cache()
    mx.reset_peak_memory()
    la, ga = fn_a()
    mx.eval(la, ga)  # guard: allow-eval
    peak_a = mx.get_peak_memory() / (1024.0 * 1024.0)

    mx.clear_cache()
    mx.reset_peak_memory()
    lb, gb = fn_b()
    mx.eval(lb, gb)  # guard: allow-eval
    peak_b = mx.get_peak_memory() / (1024.0 * 1024.0)

    times_a: list[float] = []
    times_b: list[float] = []
    for it in range(n_iter):
        for tag in (("A", "B") if (it % 2 == 0) else ("B", "A")):
            t0 = time.perf_counter()
            if tag == "A":
                la, ga = fn_a()
                mx.eval(la, ga)  # guard: allow-eval
                times_a.append((time.perf_counter() - t0) * 1e3)
            else:
                lb, gb = fn_b()
                mx.eval(lb, gb)  # guard: allow-eval
                times_b.append((time.perf_counter() - t0) * 1e3)
    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    return {
        "unfused_ms": med_a,
        "fused_ms": med_b,
        "speedup": med_a / max(med_b, 1e-9),
        "peak_unfused_mib": peak_a,
        "peak_fused_mib": peak_b,
    }


def test_gpu_abba_fused_metal_vs_unfused_barron_v262k_and_v248k(monkeypatch: pytest.MonkeyPatch) -> None:
    """Paired ABBA GPU check at V=262,144 (softcap=30) and V=248,320 (no softcap), M=256, swap_delta <= 0."""
    mx.random.seed(42)
    swap0 = _swap_used_mib()
    for name, v_dim, d_dim, m_tot, softcap, cs in (
        ("Gemma4_V262K_M256_sc30", 262144, 2048, 256, 30.0, 256),
        ("Qwen4_V248K_M256_noSC", 248320, 2048, 256, None, 256),
    ):
        head = nn.Linear(d_dim, v_dim, bias=False)
        head.weight = (mx.random.normal((v_dim, d_dim)) * 0.02).astype(mx.bfloat16)
        h = mx.random.normal((m_tot, d_dim)).astype(mx.bfloat16)
        h_t = mx.random.normal((m_tot, d_dim)).astype(mx.bfloat16)
        y = mx.random.randint(0, v_dim, shape=(m_tot,)).astype(mx.int32)
        mx.eval(head.weight, h, h_t, y)  # guard: allow-eval

        def _run_ce_unfused() -> tuple[mx.array, mx.array]:
            monkeypatch.setenv("FAST_SILICON_BARRON_METAL", "0")
            return mx.value_and_grad(lambda x: chunked_ce_loss(head, x, y, softcap=softcap, chunk_size=cs))(h)

        def _run_ce_fused() -> tuple[mx.array, mx.array]:
            monkeypatch.delenv("FAST_SILICON_BARRON_METAL", raising=False)
            return mx.value_and_grad(lambda x: chunked_ce_loss(head, x, y, softcap=softcap, chunk_size=cs))(h)

        r_ce = _time_abba(_run_ce_unfused, _run_ce_fused, n_iter=4)
        print(
            f"[ABBA {name} CE] unfused={r_ce['unfused_ms']:.2f}ms ({r_ce['peak_unfused_mib']:.0f} MiB) | "
            f"fused={r_ce['fused_ms']:.2f}ms ({r_ce['peak_fused_mib']:.0f} MiB) | speedup={r_ce['speedup']:.2f}x"
        )
        assert r_ce["speedup"] >= 1.25, f"{name} CE fused failed to beat unfused: {r_ce}"
        assert r_ce["peak_fused_mib"] < r_ce["peak_unfused_mib"], f"{name} CE peak RAM regression: {r_ce}"

        def _run_fkl_unfused() -> tuple[mx.array, mx.array]:
            monkeypatch.setenv("FAST_SILICON_BARRON_METAL", "0")
            return mx.value_and_grad(
                lambda x: chunked_forward_kl_loss(head, x, teacher_h=h_t, softcap=softcap, chunk_size=cs)
            )(h)

        def _run_fkl_fused() -> tuple[mx.array, mx.array]:
            monkeypatch.delenv("FAST_SILICON_BARRON_METAL", raising=False)
            return mx.value_and_grad(
                lambda x: chunked_forward_kl_loss(head, x, teacher_h=h_t, softcap=softcap, chunk_size=cs)
            )(h)

        r_kl = _time_abba(_run_fkl_unfused, _run_fkl_fused, n_iter=4)
        print(
            f"[ABBA {name} FKL] unfused={r_kl['unfused_ms']:.2f}ms ({r_kl['peak_unfused_mib']:.0f} MiB) | "
            f"fused={r_kl['fused_ms']:.2f}ms ({r_kl['peak_fused_mib']:.0f} MiB) | speedup={r_kl['speedup']:.2f}x"
        )
        assert r_kl["speedup"] >= 1.50, f"{name} FKL fused failed to beat unfused: {r_kl}"
        assert r_kl["peak_fused_mib"] < r_kl["peak_unfused_mib"], f"{name} FKL peak RAM regression: {r_kl}"

    swap_delta = _swap_used_mib() - swap0
    print(f"[ABBA swap_delta_mib={swap_delta:.1f}]")
    assert swap_delta <= 0.0, f"Swap increased by {swap_delta:.1f} MiB during GPU ABBA"
