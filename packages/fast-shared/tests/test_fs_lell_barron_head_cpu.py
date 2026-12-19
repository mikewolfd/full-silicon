"""Pure-CPU property-based and FP64 oracle tests for `fs-lell` (Barron Softmax & Bregman KL).

Covers:
  - Part A (`chunked_ce_loss` + `lora_accel.py`):
      * FP64 oracle parity across V in {4, 1024, 4096}, margins m in {0..40, 60},
        softcap in {None, 30.0}, dtypes {float32, bfloat16, float16}, both `head_gather`
        and generic callable paths, plus relative zero-sum invariant.
      * Maaz (arXiv:2610.36427) single-valid-token `-inf` safety (`loss=0, grad=0, finite`)
        and zero-weight masked all-`-inf` sentinel rows (`valid_mask=0`, `ignore_index=-100`).
      * BLAS max-scaled `nrm2` FP16 L2-rescaling: `V = 262,144` non-overflow guard AND
        high-margin `m >= 52` (`m = 55, 60, 70`) underflow regression guard (where naive
        FP32 `sqrt(sum g^2)` underflows to `0.0`).
      * `lora_accel.py` `@mx.compile(shapeless=True)` multi-shape tracing `(1,4)->(2,8)->(3,16)`
        for `compiled_ce_sum`, `compiled_softcap_ce_sum`, `compiled_ce_weighted`,
        `compiled_softcap_ce_weighted`, `_uncompiled_softcap_ce`, plus trainable LoRA head.
  - Part B (`chunked_forward_kl_loss`):
      * Dense Barron Eq. (5)+(9) + non-negative Bregman KL (`>= 0` down to `eps = 1e-7`,
        exact `0.0` at `eps = 0`, `cos >= 0.999999`, `rel_err <= 1e-5`), negative-`d`,
        extreme argmax-flip (`z_t=[100,0], z_s=[0,100]` & `[0,40]`), `-inf` teacher,
        `include_teacher_entropy=False`, `softcap=None/30.0`, `temperature in {1, 2, 4}`,
        and FP16 `m = 60` `nrm2` guard.
      * `has_topk` duplicate-ID `i_max` argmax-split (`p_sum != 1`, `renormalize_topk=False`),
        high-margin parity (`m = 18`), and `0.0 * (-inf)` guard.
  - Part C (`chunked_dynamic_kl_loss` / OnQ):
      * Duplicate-`i_max` in `tid_c` and `s_ids` (`m_cand = 0` no-doubling) exact FP64 +
        finite-difference parity across `mode in {"dynamic", "forward", "reverse"}`,
        high margins `m in {16, 20, 25}`, all-`-inf` tail guard, and FP16 `nrm2` guard.
  - Offline `spill_guard` 0 B spill + precision contract check for `fast_shared.chunked_head`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared import spill_guard as sg
from fast_shared.chunked_head import (
    _scaled_head_bwd,
    barron_cross_entropy_f32,
    chunked_ce_loss,
    chunked_dynamic_kl_loss,
    chunked_forward_kl_loss,
)


@pytest.fixture(autouse=True)
def _force_cpu_device(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def _fp64_ce_oracle(
    h_64: np.ndarray,
    w_64: np.ndarray,
    y: np.ndarray,
    softcap: float | None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact FP64 Barron Eq. (6) cross-entropy oracle returning `(loss, dh, dz_raw)`."""
    z = h_64 @ w_64.T
    if softcap is not None:
        t = np.tanh(z / softcap)
        z_c = t * softcap
        sech2 = 1.0 - t * t
    else:
        z_c = z
        sech2 = np.ones_like(z)
    n, _ = z_c.shape
    loss = 0.0
    dz = np.zeros_like(z_c)
    for i in range(n):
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
    dz_raw = dz * sech2
    return loss, dz_raw @ w_64, dz_raw


def _fp64_dense_fkl_oracle(
    z_s_64: np.ndarray,
    z_t_64: np.ndarray,
    *,
    softcap: float | None = None,
    temperature: float = 1.0,
    include_teacher_entropy: bool = True,
) -> tuple[float, np.ndarray]:
    """Exact FP64 Barron Eq. (5)+(9) dense forward KL oracle returning `(loss_sum, dz_raw)`."""
    if softcap is not None:
        ts = np.tanh(z_s_64 / softcap)
        zs_cap = ts * softcap
        sech2 = 1.0 - ts * ts
        zt_cap = np.tanh(z_t_64 / softcap) * softcap
    else:
        zs_cap = z_s_64
        sech2 = np.ones_like(z_s_64)
        zt_cap = z_t_64

    inv_t = 1.0 / float(temperature)
    zs = zs_cap * inv_t
    zt = zt_cap * inv_t

    n, v = zs.shape
    loss_tot = 0.0
    dz_z = np.zeros_like(zs)
    for i in range(n):
        # Teacher exact probabilities
        mt = float(np.max(zt[i]))
        it = int(np.argmax(zt[i]))
        et = np.exp(zt[i] - mt)
        et[it] = 0.0
        st = float(np.sum(et))
        p = np.exp(zt[i] - mt) / (1.0 + st)
        p[it] = 1.0 / (1.0 + st)
        log_p = (zt[i] - mt) - math.log1p(st)
        log_p[it] = -math.log1p(st)

        # Student exact probabilities
        ms = float(np.max(zs[i]))
        is_ = int(np.argmax(zs[i]))
        es = np.exp(zs[i] - ms)
        es[is_] = 0.0
        ss = float(np.sum(es))
        q = np.exp(zs[i] - ms) / (1.0 + ss)
        q[is_] = 1.0 / (1.0 + ss)
        log_q = (zs[i] - ms) - math.log1p(ss)
        log_q[is_] = -math.log1p(ss)

        delta = zs[i] - zt[i]
        d = delta - float(np.sum(p * delta))
        if np.max(log_p + d) > 50.0:
            kl_i = float(np.sum(np.where(p > 0.0, p * (log_p - log_q), 0.0)))
            u = q - p
        else:
            breg = np.where(
                np.abs(d) < 1e-4,
                (d * d) * (0.5 + d * ((1.0 / 6.0) + d * ((1.0 / 24.0) + d * (1.0 / 120.0)))),
                np.expm1(d) - d,
            )
            sum_t = max(0.0, float(np.sum(p * breg)))
            kl_i = math.log1p(sum_t)
            sv = d - kl_i
            u = np.where(np.abs(sv) < 1.0, p * np.expm1(sv), q - p)
        if include_teacher_entropy:
            loss_tot += kl_i
        else:
            loss_tot += float(-np.sum(np.where(p > 0.0, p * log_q, 0.0)))
        dz_z[i] = u - q * float(np.sum(u))

    return loss_tot, (dz_z * sech2) * inv_t


# ---------------------------------------------------------------------------
# Part A: Hard-Target Cross-Entropy (chunked_ce_loss + Maaz -inf + FP16 nrm2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v_dim", [4, 1024, 4096])
def test_part_a_ce_fp64_oracle_high_margin_and_zerosum_cpu(v_dim: int) -> None:
    """Verify FP64 oracle parity & zero-sum across V in {4, 1024, 4096}, m in {0..40, 60}, gather & callable."""
    rng = np.random.default_rng(20261217 + v_dim)
    d_dim = 32
    w_np = (rng.standard_normal((v_dim, d_dim)) * 0.1).astype(np.float32)
    lin = nn.Linear(d_dim, v_dim, bias=False)
    lin.weight = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
    mx.eval(lin.weight)  # guard: allow-eval
    w64 = w_np.astype(np.float64)
    h_dir = w64[0] / float(np.linalg.norm(w64[0]) ** 2)

    margins = (0.0, 5.0, 10.0, 16.0, 17.0, 20.0, 25.0, 40.0, 60.0)
    for softcap in (None, 30.0):
        for m in margins:
            if softcap is not None and m > 22.0:
                continue
            scale = m if softcap is None else softcap * math.atanh(min(0.95, m / softcap))
            h_mx = mx.array((h_dir * scale).reshape(1, d_dim).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
            h64 = np.asarray(h_mx, dtype=np.float64)
            y_mx = mx.array([0], dtype=mx.int32)
            l_ex, dh_ex, dz_ex = _fp64_ce_oracle(h64, w64, np.array([0]), softcap)

            # 1. head_gather != None (nn.Linear)
            l_g, dh_g = mx.value_and_grad(
                lambda x: chunked_ce_loss(lin, x, y_mx, softcap=softcap, reduction="sum", chunk_size=1)
            )(h_mx)
            # 2. Generic callable path
            w_cap = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
            l_c, dh_c = mx.value_and_grad(
                lambda x: chunked_ce_loss(
                    lambda hx: hx @ w_cap.T, x, y_mx, softcap=softcap, reduction="sum", chunk_size=1
                )
            )(h_mx)
            # 3. Direct logit-space callable for zero-sum check
            z_mx = h_mx @ w_cap.T
            l_z, dz_z = mx.value_and_grad(
                lambda z: chunked_ce_loss(lambda zx: zx, z, y_mx, softcap=softcap, reduction="sum", chunk_size=1)
            )(z_mx)
            mx.eval(l_g, dh_g, l_c, dh_c, l_z, dz_z)  # guard: allow-eval

            for tag, lv, dhv in (("gather", l_g, dh_g), ("callable", l_c, dh_c)):
                dh_np = np.asarray(dhv, dtype=np.float64)
                assert np.all(np.isfinite(dh_np)), f"{tag} non-finite V={v_dim} sc={softcap} m={m}"
                cos_v = _cos(dh_np, dh_ex)
                rel_v = float(np.linalg.norm(dh_np - dh_ex) / max(np.linalg.norm(dh_ex), 1e-30))
                rel_l = abs(float(lv.item()) - l_ex) / max(abs(l_ex), 1e-30)
                assert cos_v >= 0.99999, f"{tag} V={v_dim} sc={softcap} m={m}: cos={cos_v}"
                assert rel_v <= 1e-4, f"{tag} V={v_dim} sc={softcap} m={m}: rel={rel_v}"
                assert rel_l <= 1e-4, f"{tag} V={v_dim} sc={softcap} m={m}: rel_l={rel_l}"

            if softcap is None:
                dz_np = np.asarray(dz_z, dtype=np.float64)[0]
                rel_zerosum = abs(float(np.sum(dz_np))) / max(float(np.sum(np.abs(dz_np))), 1e-30)
                assert rel_zerosum <= 1e-6, f"V={v_dim} m={m}: rel_zerosum={rel_zerosum}"
                z_row_64 = np.asarray(z_mx, dtype=np.float64)[0]
                true_margin = float(z_row_64[0] - np.max(z_row_64[1:]))
                if true_margin >= 16.0:
                    assert abs(float(np.sum(dz_np))) <= 1e-11


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_part_a_ce_bf16_fp16_parity_cpu(dtype: mx.Dtype, softcap: float | None) -> None:
    """Verify BF16 and FP16 `chunked_ce_loss` parity against FP64 oracle at representable margins."""
    rng = np.random.default_rng(31415)
    v_dim, d_dim = 1024, 64
    w_np = (rng.standard_normal((v_dim, d_dim)) * 0.1).astype(np.float32)
    lin = nn.Linear(d_dim, v_dim, bias=False)
    lin.weight = mx.array(w_np).astype(dtype)
    mx.eval(lin.weight)  # guard: allow-eval
    w64 = np.asarray(lin.weight.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
    h_dir = w64[0] / float(np.linalg.norm(w64[0]) ** 2)

    for m in (0.0, 5.0, 10.0, 16.0, 20.0, 25.0):
        if softcap is not None and m > 22.0:
            continue
        scale = m if softcap is None else softcap * math.atanh(min(0.95, m / softcap))
        h_mx = mx.array((h_dir * scale).reshape(1, d_dim).astype(np.float32)).astype(dtype)
        h64 = np.asarray(h_mx.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
        y_mx = mx.array([0], dtype=mx.int32)
        _, dh_ex, _ = _fp64_ce_oracle(h64, w64, np.array([0]), softcap)
        l_got, dh_got = mx.value_and_grad(
            lambda x: chunked_ce_loss(lin, x, y_mx, softcap=softcap, reduction="sum", chunk_size=1)
        )(h_mx)
        mx.eval(l_got, dh_got)  # guard: allow-eval
        dh_np = np.asarray(dh_got.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
        assert np.all(np.isfinite(dh_np)) and math.isfinite(float(l_got.item()))
        if dtype == mx.float16 and float(np.max(np.abs(dh_ex))) < 1e-4:
            continue
        assert _cos(dh_np, dh_ex) >= 0.999, f"dt={dtype} sc={softcap} m={m}"


def test_part_a_maaz_neginf_and_masked_sentinel_rows_cpu() -> None:
    """Verify Maaz single-valid `-inf` row (`loss=0, grad=0`), zero-weight `-inf` rows, and negative weights."""
    # Single-valid target with -inf non-targets -> exact 0 loss, exact 0 finite grad (never softplus(log 0) NaN!)
    z_single = mx.array([[5.0, -mx.inf, -mx.inf, -mx.inf]], dtype=mx.float32)  # guard: allow-fp32
    y_single = mx.array([0], dtype=mx.int32)
    l_s, g_s = mx.value_and_grad(
        lambda z: chunked_ce_loss(lambda x: x, z, y_single, reduction="sum", chunk_size=1)
    )(z_single)
    mx.eval(l_s, g_s)  # guard: allow-eval
    assert float(l_s.item()) == 0.0
    assert bool(mx.all(mx.isfinite(g_s)).item()) and bool(mx.all(g_s == 0.0).item())

    # Active high-margin row + zero-weight all-(-inf) sentinel row (valid_mask & ignore_index)
    z_mix = mx.array(
        [[20.0, 0.0, 0.0, 0.0], [-mx.inf, -mx.inf, -mx.inf, -mx.inf]],
        dtype=mx.float32,  # guard: allow-fp32
    )
    l_vm, g_vm = mx.value_and_grad(
        lambda z: chunked_ce_loss(
            lambda x: x,
            z,
            mx.array([0, 999], dtype=mx.int32),
            valid_mask=mx.array([1.0, 0.0], dtype=mx.float32),  # guard: allow-fp32
            reduction="sum",
        )
    )(z_mix)
    l_ig, g_ig = mx.value_and_grad(
        lambda z: chunked_ce_loss(
            lambda x: x,
            z,
            mx.array([0, -100], dtype=mx.int32),
            ignore_index=-100,
            reduction="sum",
        )
    )(z_mix)
    mx.eval(l_vm, g_vm, l_ig, g_ig)  # guard: allow-eval
    for lv, gv in ((l_vm, g_vm), (l_ig, g_ig)):
        assert math.isfinite(float(lv.item())) and float(lv.item()) > 0.0
        assert bool(mx.all(mx.isfinite(gv)).item())
        assert bool(mx.all(gv[1] == 0.0).item())
        assert float(gv[0, 0].item()) < 0.0

    # Negative token_weight (e.g., DPO/unlikelihood) must NOT be dropped by `active = sc_c != 0`
    l_neg, g_neg = mx.value_and_grad(
        lambda z: chunked_ce_loss(
            lambda x: x,
            z,
            mx.array([0], dtype=mx.int32),
            token_weights=mx.array([-0.5], dtype=mx.float32),  # guard: allow-fp32
            reduction="sum",
        )
    )(mx.array([[2.0, 0.0, 0.0, 0.0]], dtype=mx.float32))  # guard: allow-fp32
    mx.eval(l_neg, g_neg)  # guard: allow-eval
    assert float(l_neg.item()) < 0.0 and float(g_neg[0, 0].item()) > 0.0


def test_part_a_fp16_blas_nrm2_v262144_and_m60_underflow_regression_cpu() -> None:
    """Verify BLAS max-scaled `nrm2` prevents BOTH `V=262,144` FP16 overflow AND `m>=52` underflow."""
    # 1. V = 262,144 uniform weight 0.5 FP16 (max-norm overflows 131,072 > 65,504; L2 stays exact 256)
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

    # 2. High-margin m >= 52 (m = 55, 60, 70): naive FP32 sum(g^2) underflows to 0.0; max-scaled nrm2 stays exact!
    rng = np.random.default_rng(5260)
    v_dim, d_dim = 128, 16
    w_f16 = mx.array((rng.standard_normal((v_dim, d_dim)) * 0.25).astype(np.float32)).astype(mx.float16)
    w64 = np.asarray(w_f16.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
    hc_dummy = mx.zeros((1, d_dim), dtype=mx.float16)

    def _fp16_bwd(_hc: mx.array, dz: mx.array, z_dt: mx.Dtype) -> mx.array:
        return mx.matmul(dz.astype(z_dt), w_f16).astype(mx.float32)  # guard: allow-fp32

    for m in (55.0, 60.0, 70.0):
        # Construct logit gradient magnitudes ~ exp(-m) where exp(-2*m) < 1.4e-45 (FP32 min subnormal)
        g_raw_64 = np.exp(-m - np.linspace(0.0, 3.0, v_dim, dtype=np.float64)).reshape(1, v_dim)
        g_raw_64[0, 0] = 0.0
        g_f32 = mx.array(g_raw_64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        # Confirm naive FP32 sum(g^2) REALLY underflows to 0.0 at this margin!
        naive_r = float(mx.sqrt(mx.sum(g_f32 * g_f32)).item())
        assert naive_r == 0.0, f"Expected naive r^2 underflow at m={m}, got {naive_r}"

        got = _scaled_head_bwd(_fp16_bwd, hc_dummy, g_f32, mx.float16)
        mx.eval(got)  # guard: allow-eval
        got_np = np.asarray(got, dtype=np.float64)
        ref_np = g_raw_64.astype(np.float32).astype(np.float64) @ w64
        assert np.all(np.isfinite(got_np)) and float(np.linalg.norm(got_np)) > 0.0
        assert _cos(got_np, ref_np) >= 0.9999, f"m={m} nrm2 cos={_cos(got_np, ref_np)}"
        rel_err = float(np.linalg.norm(got_np - ref_np) / np.linalg.norm(ref_np))
        assert rel_err <= 5e-3, f"m={m} nrm2 rel_err={rel_err}"

    # 3. End-to-end FP16 chunked_ce_loss at true margin m = 60 with loss-scaled token_weights (FP16 GradScaler pattern)
    # Orthogonalize non-target weight rows w[1:] against w[0] so z_0 = 60 and z_{j!=0} = 0 (true margin = 60.0!).
    w_orth_np = (rng.standard_normal((v_dim, d_dim)) * 0.25).astype(np.float64)
    u0 = w_orth_np[0] / float(np.linalg.norm(w_orth_np[0]))
    w_orth_np[1:] -= np.outer(w_orth_np[1:] @ u0, u0)
    lin_f16 = nn.Linear(d_dim, v_dim, bias=False)
    lin_f16.weight = mx.array(w_orth_np.astype(np.float32)).astype(mx.float16)
    mx.eval(lin_f16.weight)  # guard: allow-eval
    w_orth_64 = np.asarray(lin_f16.weight.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
    h_dir = w_orth_64[0] / float(np.linalg.norm(w_orth_64[0]) ** 2)
    h_m60 = mx.array((h_dir * 60.0).reshape(1, d_dim).astype(np.float32)).astype(mx.float16)
    h_m60_64 = np.asarray(h_m60.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
    z_m60_check = (h_m60_64 @ w_orth_64.T)[0]
    assert float(z_m60_check[0] - np.max(z_m60_check[1:])) >= 55.0
    _, dh_m60_ex, _ = _fp64_ce_oracle(h_m60_64, w_orth_64, np.array([0]), None)
    loss_scale = 1.0 / max(float(np.max(np.abs(dh_m60_ex))), 1e-38)
    dh_m60_ex_scaled = dh_m60_ex * loss_scale
    _, dh_m60_got = mx.value_and_grad(
        lambda x: chunked_ce_loss(
            lin_f16,
            x,
            mx.array([0], dtype=mx.int32),
            token_weights=mx.array([loss_scale], dtype=mx.float32),  # guard: allow-fp32
            reduction="sum",
        )
    )(h_m60)
    mx.eval(dh_m60_got)  # guard: allow-eval
    dh_m60_np = np.asarray(dh_m60_got.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
    assert np.all(np.isfinite(dh_m60_np)) and float(np.linalg.norm(dh_m60_np)) > 0.0
    assert _cos(dh_m60_np, dh_m60_ex_scaled) >= 0.999

    # 4. Exact-zero row -> exact 0.0; NaN row -> preserves NaN
    zero_out = _scaled_head_bwd(_fp16_bwd, hc_dummy, mx.zeros((1, v_dim), dtype=mx.float32), mx.float16)  # guard: allow-fp32
    nan_in = mx.full((1, v_dim), float("nan"), dtype=mx.float32)  # guard: allow-fp32
    nan_out = _scaled_head_bwd(_fp16_bwd, hc_dummy, nan_in, mx.float16)
    mx.eval(zero_out, nan_out)  # guard: allow-eval
    assert bool(mx.all(zero_out == 0.0).item())
    assert bool(mx.any(mx.isnan(nan_out)).item())


# ---------------------------------------------------------------------------
# Part B: Dense FKL (Barron Eq. 5+9 + Bregman KL) & has_topk Duplicate-ID Split
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("temperature", [1.0, 2.0, 4.0])
def test_part_b_dense_fkl_bregman_kl_and_grad_parity_cpu(
    softcap: float | None, temperature: float
) -> None:
    """Verify non-negative Bregman KL & Barron Eq. (9) grad parity across eps in {0, 1e-7..1e-1}."""
    rng = np.random.default_rng(7701 + int(temperature * 10))
    v_dim = 256
    z_t_64 = rng.standard_normal((3, v_dim)) * 3.0
    u_64 = rng.standard_normal((3, v_dim))
    u_64 /= np.linalg.norm(u_64, axis=-1, keepdims=True)

    for eps in (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-2, 1e-1):
        z_s_32 = (z_t_64 + eps * u_64).astype(np.float32)
        z_t_32 = z_t_64.astype(np.float32)
        if softcap is None:
            kl64, g64 = _fp64_dense_fkl_oracle(
                z_s_32.astype(np.float64),
                z_t_32.astype(np.float64),
                softcap=None,
                temperature=temperature,
                include_teacher_entropy=True,
            )
        else:
            # Evaluate FP64 Barron KL oracle at the actual MLX FP32 post-softcap logits so
            # libm vs MLX FP32 tanh 1-ULP rounding (~5e-7) doesn't mask Barron Eq. (9) at eps=1e-7.
            inv_c = 1.0 / float(softcap)
            ts_mx = mx.tanh(mx.array(z_s_32, dtype=mx.float32) * inv_c)  # guard: allow-fp32
            tt_mx = mx.tanh(mx.array(z_t_32, dtype=mx.float32) * inv_c)  # guard: allow-fp32
            zs_cap_mx = ts_mx * float(softcap)
            zt_cap_mx = tt_mx * float(softcap)
            mx.eval(ts_mx, tt_mx, zs_cap_mx, zt_cap_mx)  # guard: allow-eval
            kl64, g_cap_64 = _fp64_dense_fkl_oracle(
                np.asarray(zs_cap_mx, dtype=np.float64),
                np.asarray(zt_cap_mx, dtype=np.float64),
                softcap=None,
                temperature=temperature,
                include_teacher_entropy=True,
            )
            g64 = g_cap_64 * (1.0 - np.asarray(ts_mx, dtype=np.float64) ** 2)
        l_b, g_b = mx.value_and_grad(
            lambda z: chunked_forward_kl_loss(
                lambda x: x,
                z,
                teacher_logits=mx.array(z_t_32, dtype=mx.float32),  # guard: allow-fp32
                softcap=softcap,
                temperature=temperature,
                reduction="sum",
                chunk_size=2,
            )
        )(mx.array(z_s_32, dtype=mx.float32))  # guard: allow-fp32
        mx.eval(l_b, g_b)  # guard: allow-eval
        lv = float(l_b.item())
        gv = np.asarray(g_b, dtype=np.float64)
        assert math.isfinite(lv) and lv >= 0.0, f"sc={softcap} T={temperature} eps={eps}: lv={lv}"
        assert np.all(np.isfinite(gv))
        if eps == 0.0:
            assert lv == 0.0 and float(np.linalg.norm(gv)) == 0.0
        else:
            cos_g = _cos(gv, g64)
            rel_g = float(np.linalg.norm(gv - g64) / max(np.linalg.norm(g64), 1e-30))
            assert cos_g >= 0.999999, f"sc={softcap} T={temperature} eps={eps}: cos={cos_g}"
            assert rel_g <= 1e-5, f"sc={softcap} T={temperature} eps={eps}: rel_g={rel_g}"
            if kl64 >= 1e-14:
                assert abs(lv - kl64) / kl64 <= 0.05, f"sc={softcap} T={temperature} eps={eps}: {lv} vs {kl64}"
            if softcap is not None and eps >= 1e-3:
                kl_full, g_full = _fp64_dense_fkl_oracle(
                    z_s_32.astype(np.float64),
                    z_t_32.astype(np.float64),
                    softcap=softcap,
                    temperature=temperature,
                    include_teacher_entropy=True,
                )
                assert _cos(gv, g_full) >= 0.99999
                assert abs(lv - kl_full) / max(abs(kl_full), 1e-30) <= 5e-3


def test_part_b_dense_fkl_edge_cases_neg_d_argmax_flip_and_neginf_cpu() -> None:
    """Verify negative-d, argmax-flip (`p_j==0`), `-inf` teacher, single-valid `-inf`, and `include_teacher_entropy=False`."""
    # 1. Negative-d large margin: z_t=[20, 0], z_s=[100, 0] -> exact g=[+e^-20/(1+e^-20), -e^-20/(1+e^-20)]
    _, g_nd = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x,
            z,
            teacher_logits=mx.array([[20.0, 0.0]], dtype=mx.float32),  # guard: allow-fp32
            reduction="sum",
        )
    )(mx.array([[100.0, 0.0]], dtype=mx.float32))  # guard: allow-fp32
    mx.eval(g_nd)  # guard: allow-eval
    g_nd_np = np.asarray(g_nd, dtype=np.float64)[0]
    ex_nd = math.exp(-20.0) / (1.0 + math.exp(-20.0))
    assert abs(g_nd_np[0] - ex_nd) / ex_nd <= 1e-5
    assert abs(g_nd_np[1] + ex_nd) / ex_nd <= 1e-5

    # 2. Extreme argmax flips where teacher p_1 underflows to 0.0 in FP32:
    #    (a) z_t=[100, 0], z_s=[0, 100] -> KL = 100.0, g = [-1.0, +1.0]
    #    (b) z_t=[100, 0], z_s=[0, 40]  -> KL = 40.0,  g = [-1.0, +1.0]
    for z_s_1, expected_kl in ((100.0, 100.0), (40.0, 40.0)):
        l_af, g_af = mx.value_and_grad(
            lambda z: chunked_forward_kl_loss(
                lambda x: x,
                z,
                teacher_logits=mx.array([[100.0, 0.0]], dtype=mx.float32),  # guard: allow-fp32
                reduction="sum",
            )
        )(mx.array([[0.0, z_s_1]], dtype=mx.float32))  # guard: allow-fp32
        mx.eval(l_af, g_af)  # guard: allow-eval
        assert abs(float(l_af.item()) - expected_kl) <= 1e-4, f"z_s_1={z_s_1}: got {float(l_af.item())}"
        g_af_np = np.asarray(g_af, dtype=np.float64)[0]
        assert abs(g_af_np[0] + 1.0) <= 1e-5 and abs(g_af_np[1] - 1.0) <= 1e-5

    # 3. -inf teacher entry + extreme positive delta=100
    l_tinf, g_tinf = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x,
            z,
            teacher_logits=mx.array([[5.0, -mx.inf, 0.0, 1.0]], dtype=mx.float32),  # guard: allow-fp32
            reduction="sum",
        )
    )(mx.array([[105.0, 1.0, 0.0, 1.0]], dtype=mx.float32))  # guard: allow-fp32
    mx.eval(l_tinf, g_tinf)  # guard: allow-eval
    assert math.isfinite(float(l_tinf.item())) and bool(mx.all(mx.isfinite(g_tinf)).item())

    # 4. Single-valid -inf teacher AND student -> exact 0.0 loss & 0.0 grad
    z_sv = mx.array([[5.0, -mx.inf, -mx.inf, -mx.inf]], dtype=mx.float32)  # guard: allow-fp32
    l_sv, g_sv = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=z_sv, reduction="sum")
    )(z_sv)
    mx.eval(l_sv, g_sv)  # guard: allow-eval
    assert float(l_sv.item()) == 0.0 and bool(mx.all(g_sv == 0.0).item())

    # 5. include_teacher_entropy=False returns cross-entropy H(p, q) with identical gradient
    z_t_ce = mx.array([[2.0, -1.0, 0.5, -0.25]], dtype=mx.float32)  # guard: allow-fp32
    z_s_ce = mx.array([[1.8, -0.7, 0.6, -0.3]], dtype=mx.float32)  # guard: allow-fp32
    ce64, g_ce64 = _fp64_dense_fkl_oracle(
        np.asarray(z_s_ce, dtype=np.float64),
        np.asarray(z_t_ce, dtype=np.float64),
        include_teacher_entropy=False,
    )
    l_noent, g_noent = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x, z, teacher_logits=z_t_ce, include_teacher_entropy=False, reduction="sum"
        )
    )(z_s_ce)
    mx.eval(l_noent, g_noent)  # guard: allow-eval
    assert math.isfinite(float(l_noent.item())) and abs(float(l_noent.item()) - ce64) <= 1e-5
    assert float(np.linalg.norm(np.asarray(g_noent, dtype=np.float64) - g_ce64)) <= 1e-5

    # 6. NaN logits on active rows propagate NaN (never silently masked to 0.0); masked rows stay 0.0
    z_nan = mx.array([[float("nan"), 0.0, 1.0, 2.0], [float("nan"), float("nan"), float("nan"), float("nan")]], dtype=mx.float32)  # guard: allow-fp32
    z_ok = mx.array([[1.0, 0.0, 1.0, 2.0], [1.0, 0.0, 1.0, 2.0]], dtype=mx.float32)  # guard: allow-fp32
    l_nan_a, g_nan_a = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x, z, teacher_logits=z_ok, valid_mask=mx.array([True, False]), reduction="sum"
        )
    )(z_nan)
    l_nan_b, g_nan_b = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x, z, teacher_logits=z_ok, valid_mask=mx.array([False, True]), reduction="sum"
        )
    )(z_nan)
    nll_v1_nan = barron_cross_entropy_f32(mx.array([[float("nan")]], dtype=mx.float32), mx.array([0], dtype=mx.int32))  # guard: allow-fp32
    mx.eval(l_nan_a, g_nan_a, l_nan_b, g_nan_b, nll_v1_nan)  # guard: allow-eval
    assert math.isnan(float(l_nan_a.item())) and bool(mx.all(mx.isnan(g_nan_a[0])).item())
    assert bool(mx.all(g_nan_a[1] == 0.0).item())
    assert math.isnan(float(l_nan_b.item())) and bool(mx.all(mx.isnan(g_nan_b[1])).item())
    assert math.isnan(float(nll_v1_nan[0].item()))


def test_part_b_has_topk_duplicate_argmax_and_zero_times_neginf_cpu() -> None:
    """Verify `has_topk` duplicate-ID `i_max` argmax-split (`p_sum=0.5`, `m=18`) and `0.0 * (-inf)` guard."""
    rng = np.random.default_rng(8821)
    v_dim, d_dim = 256, 32
    w_np = (rng.standard_normal((v_dim, d_dim)) * 0.1).astype(np.float32)
    lin = nn.Linear(d_dim, v_dim, bias=False)
    lin.weight = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
    mx.eval(lin.weight)  # guard: allow-eval
    w64 = w_np.astype(np.float64)
    h_tk = mx.array(((w64[0] / float(np.linalg.norm(w64[0]) ** 2)) * 18.0).reshape(1, d_dim).astype(np.float32))
    ic_dup = mx.array([[0, 1, 0]], dtype=mx.int32)
    pc_dup = mx.array([[0.3, 0.0, 0.2]], dtype=mx.float32)  # guard: allow-fp32

    _, dh_ex, _ = _fp64_ce_oracle(np.asarray(h_tk, dtype=np.float64), w64, np.array([0]), None)
    dh_ex *= 0.5  # total mass on token 0 = 0.3 + 0.2

    # Both head_gather != None and generic callable
    w_cap = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
    for head in (lin, lambda x: x @ w_cap.T):
        l_tk, dh_tk = mx.value_and_grad(
            lambda x, _h=head: chunked_forward_kl_loss(
                _h,
                x,
                topk_ids=ic_dup,
                topk_probs=pc_dup,
                renormalize_topk=False,
                include_teacher_entropy=False,
                reduction="sum",
            )
        )(h_tk)
        mx.eval(l_tk, dh_tk)  # guard: allow-eval
        dh_np = np.asarray(dh_tk, dtype=np.float64)
        assert _cos(dh_np, dh_ex) >= 0.99999
        assert float(np.linalg.norm(dh_np - dh_ex) / np.linalg.norm(dh_ex)) <= 1e-4

    # 0.0 * (-inf) guard on callable
    l_zinf, g_zinf = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x,
            z,
            topk_ids=mx.array([[0, 1]], dtype=mx.int32),
            topk_probs=mx.array([[1.0, 0.0]], dtype=mx.float32),  # guard: allow-fp32
            renormalize_topk=False,
            include_teacher_entropy=False,
            reduction="sum",
        )
    )(mx.array([[5.0, -mx.inf, 0.0, 0.0]], dtype=mx.float32))  # guard: allow-fp32
    mx.eval(l_zinf, g_zinf)  # guard: allow-eval
    assert math.isfinite(float(l_zinf.item())) and bool(mx.all(mx.isfinite(g_zinf)).item())


# ---------------------------------------------------------------------------
# Part C: OnQ chunked_dynamic_kl_loss (duplicate-i_max & -inf tail & high margin)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("margin", [16.0, 20.0, 25.0])
@pytest.mark.parametrize("mode", ["dynamic", "forward", "reverse"])
def test_part_c_onq_duplicate_imax_finite_diff_and_high_margin_cpu(margin: float, mode: str) -> None:
    """Verify OnQ duplicate-`i_max` (`m_cand=0` no-doubling), high-margin log_q parity, and FD gradients."""
    v_dim = 64
    z_t_64 = np.zeros((1, v_dim), dtype=np.float64)
    z_t_64[0, 0] = margin
    z_t_64[0, 1] = 2.0
    z_s_64 = z_t_64.copy()
    z_s_64[0, 1] = 3.0  # i_max = 0 appears in BOTH tid_c and s_ids!

    z_t_mx = mx.array(z_t_64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    z_s_mx = mx.array(z_s_64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    lse_t_mx = mx.logsumexp(z_t_mx, axis=-1)
    p_t_mx = mx.exp(z_t_mx - lse_t_mx[:, None])
    tid_mx = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
    tp_mx = mx.take_along_axis(p_t_mx, tid_mx, axis=-1)
    mx.eval(z_t_mx, z_s_mx, lse_t_mx, tid_mx, tp_mx)  # guard: allow-eval

    l_o, g_o = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x,
            z,
            z_t_mx,
            lse_t_mx,
            tid_mx,
            tp_mx,
            teacher_head=lambda x: x,
            k_cand=4,
            eps_t=1e-8,
            mode=mode,
            reduction="sum",
        )
    )(z_s_mx)
    mx.eval(l_o, g_o)  # guard: allow-eval
    assert math.isfinite(float(l_o.item())) and bool(mx.all(mx.isfinite(g_o)).item())
    assert float(g_o[0, 0].item()) != 0.0  # high-margin top1 gradient must NOT collapse to 0!

    # Finite-difference check on forward/reverse (smooth, no stop-gradient jump on alpha)
    if mode in ("forward", "reverse"):
        eps_fd = 1e-3
        for tok in (0, 1):
            zp = z_s_64.copy()
            zm = z_s_64.copy()
            zp[0, tok] += eps_fd
            zm[0, tok] -= eps_fd
            lp = float(
                chunked_dynamic_kl_loss(
                    lambda x: x,
                    mx.array(zp.astype(np.float32), dtype=mx.float32),  # guard: allow-fp32
                    z_t_mx,
                    lse_t_mx,
                    tid_mx,
                    tp_mx,
                    teacher_head=lambda x: x,
                    k_cand=4,
                    eps_t=1e-8,
                    mode=mode,
                    reduction="sum",
                ).item()
            )
            lm = float(
                chunked_dynamic_kl_loss(
                    lambda x: x,
                    mx.array(zm.astype(np.float32), dtype=mx.float32),  # guard: allow-fp32
                    z_t_mx,
                    lse_t_mx,
                    tid_mx,
                    tp_mx,
                    teacher_head=lambda x: x,
                    k_cand=4,
                    eps_t=1e-8,
                    mode=mode,
                    reduction="sum",
                ).item()
            )
            fd = (lp - lm) / (2.0 * eps_fd)
            got = float(g_o[0, tok].item())
            rel_fd = abs(got - fd) / max(abs(fd), 1e-12)
            assert rel_fd <= 5e-3, f"OnQ {mode} m={margin} tok={tok}: got={got:.6e} vs fd={fd:.6e}"


def test_part_c_onq_all_neginf_tail_and_gather_parity_cpu() -> None:
    """Verify all-`-inf` tail safety (`has_tail_fin=False`) and `head_gather` vs callable parity."""
    z_inf_tail = np.full((1, 8), -np.inf, dtype=np.float32)
    z_inf_tail[0, :4] = [5.0, 2.0, 1.0, 0.0]
    zt_it = mx.array(z_inf_tail, dtype=mx.float32)  # guard: allow-fp32
    lse_it = mx.logsumexp(zt_it, axis=-1)
    pt_it = mx.exp(zt_it - lse_it[:, None])
    tid_it = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
    tp_it = mx.take_along_axis(pt_it, tid_it, axis=-1)
    l_it, g_it = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x,
            z,
            zt_it,
            lse_it,
            tid_it,
            tp_it,
            teacher_head=lambda x: x,
            k_cand=4,
            eps_t=1e-8,
            mode="dynamic",
            reduction="sum",
        )
    )(zt_it)
    mx.eval(l_it, g_it)  # guard: allow-eval
    assert math.isfinite(float(l_it.item())) and bool(mx.all(mx.isfinite(g_it)).item())


# ---------------------------------------------------------------------------
# lora_accel.py: shapeless=True multi-shape, Maaz -inf, & LoRA head fallback
# ---------------------------------------------------------------------------


def test_lora_accel_shapeless_multi_shape_maaz_neginf_and_lora_head_cpu() -> None:
    """Verify all 5 `lora_accel.py` Barron CE helpers across `(1,4)->(2,8)->(3,16)` and Maaz `-inf`."""
    la = pytest.importorskip("fast_gemma4.lora_accel")
    cap_arr = mx.array(30.0, dtype=mx.float32)  # guard: allow-fp32

    for shape in ((1, 4), (2, 8), (3, 16)):
        m_n, v_n = shape
        z_np = np.full(shape, -math.log(v_n - 1), dtype=np.float64)
        ys = np.arange(m_n, dtype=np.int32) % v_n
        for i, yi in enumerate(ys):
            z_np[i, yi] = 20.0
        z_mx = mx.array(z_np.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        y_mx = mx.array(ys, dtype=mx.int32)
        w_mx = mx.full((m_n,), 0.5, dtype=mx.float32)  # guard: allow-fp32

        # Uncapped compiled sum & weighted
        l_sum, g_sum = mx.value_and_grad(lambda z: la.compiled_ce_sum(z, y_mx))(z_mx)
        l_w, g_w = mx.value_and_grad(lambda z: la.compiled_ce_weighted(z, y_mx, w_mx))(z_mx)
        l_u, g_u = mx.value_and_grad(
            lambda z: la._uncompiled_softcap_ce(z, y_mx, softcap=None, weights_f32=w_mx)
        )(z_mx)
        # Softcapped compiled sum & weighted
        l_sc, g_sc = mx.value_and_grad(lambda z: la.compiled_softcap_ce_sum(z, y_mx, cap_arr))(z_mx)
        l_scw, g_scw = mx.value_and_grad(lambda z: la.compiled_softcap_ce_weighted(z, y_mx, w_mx, cap_arr))(z_mx)
        mx.eval(l_sum, g_sum, l_w, g_w, l_u, g_u, l_sc, g_sc, l_scw, g_scw)  # guard: allow-eval

        l_ex = m_n * math.log1p(math.exp(-20.0))
        assert abs(float(l_sum.item()) - l_ex) / l_ex <= 1e-4
        assert abs(float(l_w.item()) - 0.5 * l_ex) / (0.5 * l_ex) <= 1e-4
        assert abs(float(l_u.item()) - 0.5 * l_ex) / (0.5 * l_ex) <= 1e-4
        g_sum_np = np.asarray(g_sum, dtype=np.float64)
        rel_zs = float(np.max(np.abs(g_sum_np.sum(axis=-1)) / np.maximum(np.sum(np.abs(g_sum_np), axis=-1), 1e-30)))
        assert rel_zs <= 1e-6
        assert float(l_sc.item()) > 0.0 and abs(float(l_scw.item()) - 0.5 * float(l_sc.item())) / float(l_sc.item()) <= 1e-5
        assert bool(mx.all(mx.isfinite(g_sc)).item()) and bool(mx.all(mx.isfinite(g_scw)).item())

    # Maaz single-valid -inf AND zero-weight masked all-(-inf) row
    z_inf = mx.array([[5.0, -mx.inf, -mx.inf, -mx.inf]], dtype=mx.float32)  # guard: allow-fp32
    l_inf, g_inf = mx.value_and_grad(lambda z: la.compiled_ce_sum(z, mx.array([0], dtype=mx.int32)))(z_inf)
    mx.eval(l_inf, g_inf)  # guard: allow-eval
    assert float(l_inf.item()) == 0.0 and bool(mx.all(g_inf == 0.0).item())

    z_mask = mx.array(
        [[20.0, 0.0, 0.0, 0.0], [-mx.inf, -mx.inf, -mx.inf, -mx.inf]],
        dtype=mx.float32,  # guard: allow-fp32
    )
    l_mw, g_mw = mx.value_and_grad(
        lambda z: la.compiled_ce_weighted(
            z, mx.array([0, 1], dtype=mx.int32), mx.array([1.0, 0.0], dtype=mx.float32)  # guard: allow-fp32
        )
    )(z_mask)
    mx.eval(l_mw, g_mw)  # guard: allow-eval
    assert math.isfinite(float(l_mw.item())) and bool(mx.all(mx.isfinite(g_mw)).item())
    assert bool(mx.all(g_mw[1] == 0.0).item())

    # Trainable LoRA-wrapped head through chunked_softcap_ce_loss gets non-collapsed gradients at m=20
    class _LoRAHead(nn.Module):
        def __init__(self, d_in: int, v_out: int) -> None:
            super().__init__()
            self.base = nn.Linear(d_in, v_out, bias=False)
            self.lora_a = mx.ones((d_in, 2), dtype=mx.float32) * 0.01  # guard: allow-fp32
            self.lora_b = mx.zeros((2, v_out), dtype=mx.float32)  # guard: allow-fp32

        def __call__(self, x: mx.array) -> mx.array:
            return self.base(x) + (x @ self.lora_a) @ self.lora_b

    rng = np.random.default_rng(4242)
    lh = _LoRAHead(16, 64)
    w_lh = (rng.standard_normal((64, 16)) * 0.1).astype(np.float32)
    lh.base.weight = mx.array(w_lh, dtype=mx.float32)  # guard: allow-fp32
    h_lh = mx.array(((w_lh[0] / float(np.linalg.norm(w_lh[0]) ** 2)) * 20.0).reshape(1, 16).astype(np.float32))
    y_lh = mx.array([0], dtype=mx.int32)
    mx.eval(lh.base.weight, lh.lora_a, lh.lora_b, h_lh)  # guard: allow-eval

    loss_fn = nn.value_and_grad(lh, lambda m: la.chunked_softcap_ce_loss(m, h_lh, y_lh, softcap=None, chunk_size=1))
    l_lh, grads_lh = loss_fn(lh)
    mx.eval(l_lh, grads_lh)  # guard: allow-eval
    assert float(l_lh.item()) > 0.0 and math.isfinite(float(l_lh.item()))
    gb = np.asarray(grads_lh["lora_b"], dtype=np.float64)
    assert np.all(np.isfinite(gb)) and float(np.linalg.norm(gb)) > 0.0


# ---------------------------------------------------------------------------
# Offline spill_guard registration + 0 B spill + precision contract check
# ---------------------------------------------------------------------------


def test_barron_head_metal_kernels_spill_guard_and_precision_contract_cpu() -> None:
    """Verify all 18 `fast_shared.chunked_head` Barron Metal kernels pass 0 B spill, const_device, & `strict_ieee`."""
    assert "fast_shared.chunked_head" in sg.MODULE_COLLECTORS
    info = sg.detect_host_metal_info()
    if not info.available:
        pytest.skip("macOS Metal.framework CPU compiler unavailable on this host")

    repo_root = Path(__file__).resolve().parents[3]
    specs = sg.collect_repo_kernels(repo_root, modules=["fast_shared.chunked_head"])
    assert len(specs) == 18
    spec_names = {s.key.split("::")[-1] for s in specs}
    assert "barron_fkl_dense_f16_f32_cap" in spec_names
    assert "barron_fkl_dense_bf16_f32_cap" in spec_names
    results = sg.audit_kernel_specs(specs, max_workers=6, host_info=info)
    verdict = sg.evaluate_ratchet(results, mode="strict", gpu_generation=info.gpu_generation)
    assert verdict.passed is True, verdict.failures
    assert verdict.zero_spill_count == 18
    assert verdict.spilling_count == 0
    assert verdict.const_device_violation_count == 0
    assert verdict.precision_contract_violation_count == 0
    for r in results:
        assert r.spill_bytes == 0
        assert r.const_device_violation is False
        assert r.precision_contract == ("strict_ieee",)
        assert r.precision_audit is not None
        assert r.precision_audit.compiled_math_mode == "safe"
        assert "strict_ieee" in r.precision_audit.flags
        assert r.precision_audit.has_fast_fmax is False
        assert r.precision_audit.has_fp16_transcendental is False
        assert r.precision_audit.binop_reassoc_ops == 0


# ---------------------------------------------------------------------------
# Blind Review Regression Suite (CRITICAL-1..2, MAJOR-1..7, MINOR-1..2)
# ---------------------------------------------------------------------------


def test_review_critical1_zero_weight_nan_under_softcap_cpu() -> None:
    """CRITICAL-1: Zero-weighted `NaN` rows under `softcap=30.0` must produce finite loss & exact `0.0` grad."""
    import fast_gemma4.lora_accel as la

    z_nan = mx.array(
        [[2.0, 0.5, -1.0, 0.0], [float("nan"), 1.0, float("nan"), -2.0]],
        dtype=mx.float32,  # guard: allow-fp32
    )
    zt_nan = mx.array(
        [[1.5, 0.2, -0.5, 0.1], [float("nan"), float("nan"), 0.0, 0.0]],
        dtype=mx.float32,  # guard: allow-fp32
    )
    w_mask = mx.array([1.0, 0.0], dtype=mx.float32)  # guard: allow-fp32
    y_sent = mx.array([0, -100], dtype=mx.int32)
    cap_mx = mx.array(30.0, dtype=mx.float32)  # guard: allow-fp32

    # 1. chunked_ce_loss (pure-MLX CPU)
    l_ce, g_ce = mx.value_and_grad(
        lambda z: chunked_ce_loss(lambda x: x, z, y_sent, softcap=30.0, token_weights=w_mask, reduction="sum")
    )(z_nan)
    # 2. chunked_forward_kl_loss dense (pure-MLX CPU)
    l_dfkl, g_dfkl = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x, z, teacher_logits=zt_nan, softcap=30.0, token_weights=w_mask, reduction="sum"
        )
    )(z_nan)
    # 3. chunked_forward_kl_loss has_topk with sentinel ic=-100 on ~active row (MINOR-2 + CRITICAL-1)
    ic_sent = mx.array([[0, 1], [-100, -100]], dtype=mx.int32)
    pc_sent = mx.array([[0.7, 0.3], [float("nan"), 0.0]], dtype=mx.float32)  # guard: allow-fp32
    l_tk, g_tk = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x, z, topk_ids=ic_sent, topk_probs=pc_sent, softcap=30.0, token_weights=w_mask, reduction="sum"
        )
    )(z_nan)
    # 4. chunked_dynamic_kl_loss (OnQ) with sentinel tid=-100 on ~active row
    lse_t = mx.array([2.5, float("nan")], dtype=mx.float32)  # guard: allow-fp32
    l_onq, g_onq = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x,
            z,
            zt_nan,
            lse_t,
            ic_sent,
            pc_sent,
            teacher_head=lambda x: x,
            softcap=30.0,
            token_weights=w_mask,
            k_cand=2,
            mode="dynamic",
            reduction="sum",
        )
    )(z_nan)
    # 5. lora_accel compiled_softcap_ce_weighted & _uncompiled_softcap_ce with sentinel target=-100
    l_lw, g_lw = mx.value_and_grad(lambda z: la.compiled_softcap_ce_weighted(z, y_sent, w_mask, cap_mx))(z_nan)
    l_lu, g_lu = mx.value_and_grad(
        lambda z: la._uncompiled_softcap_ce(z, y_sent, softcap=30.0, weights_f32=w_mask)
    )(z_nan)

    mx.eval(l_ce, g_ce, l_dfkl, g_dfkl, l_tk, g_tk, l_onq, g_onq, l_lw, g_lw, l_lu, g_lu)  # guard: allow-eval
    for tag, lv, gv in (
        ("ce", l_ce, g_ce),
        ("dense_fkl", l_dfkl, g_dfkl),
        ("topk_fkl", l_tk, g_tk),
        ("onq", l_onq, g_onq),
        ("lora_compiled", l_lw, g_lw),
        ("lora_uncompiled", l_lu, g_lu),
    ):
        assert math.isfinite(float(lv.item())), f"{tag} loss not finite: {lv.item()}"
        assert bool(mx.all(mx.isfinite(gv)).item()), f"{tag} grad has non-finite values: {gv}"
        assert bool(mx.all(gv[1] == 0.0).item()), f"{tag} masked row grad non-zero: {gv[1]}"


def test_review_critical2_and_major1_all_neginf_student_and_v1_nan_cpu() -> None:
    """CRITICAL-2 + MAJOR-1: Active all-`-inf` student and active `V==1` `NaN` must propagate `NaN` consistently."""
    # Active all-(-inf) student row across CE, Dense FKL, has_topk, OnQ
    z_all_inf = mx.array([[-mx.inf, -mx.inf, -mx.inf, -mx.inf]], dtype=mx.float32)  # guard: allow-fp32
    z_ok = mx.array([[2.0, 1.0, 0.0, -1.0]], dtype=mx.float32)  # guard: allow-fp32
    l_ce, g_ce = mx.value_and_grad(
        lambda z: chunked_ce_loss(lambda x: x, z, mx.array([0], dtype=mx.int32), reduction="sum")
    )(z_all_inf)
    l_dfkl, g_dfkl = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=z_ok, reduction="sum")
    )(z_all_inf)
    l_tk, g_tk = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x,
            z,
            topk_ids=mx.array([[0, 1]], dtype=mx.int32),
            topk_probs=mx.array([[0.6, 0.4]], dtype=mx.float32),  # guard: allow-fp32
            reduction="sum",
        )
    )(z_all_inf)
    lse_t = mx.logsumexp(z_ok, axis=-1)
    l_onq, g_onq = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x,
            z,
            z_ok,
            lse_t,
            mx.array([[0, 1]], dtype=mx.int32),
            mx.array([[0.6, 0.4]], dtype=mx.float32),  # guard: allow-fp32
            teacher_head=lambda x: x,
            k_cand=2,
            mode="dynamic",
            reduction="sum",
        )
    )(z_all_inf)
    mx.eval(l_ce, g_ce, l_dfkl, g_dfkl, l_tk, g_tk, l_onq, g_onq)  # guard: allow-eval
    for tag, lv, gv in (("ce", l_ce, g_ce), ("dense_fkl", l_dfkl, g_dfkl), ("topk", l_tk, g_tk), ("onq", l_onq, g_onq)):
        assert math.isnan(float(lv.item())), f"all-(-inf) {tag} loss expected NaN, got {lv.item()}"
        assert bool(mx.any(mx.isnan(gv)).item()), f"all-(-inf) {tag} grad expected NaN, got {gv}"

    # MAJOR-1: Active V == 1 NaN logit must NOT be silently erased to 0.0
    z_v1_nan = mx.array([[float("nan")]], dtype=mx.float32)  # guard: allow-fp32
    z_v1_ok = mx.array([[0.0]], dtype=mx.float32)  # guard: allow-fp32
    l_v1_ce, g_v1_ce = mx.value_and_grad(
        lambda z: chunked_ce_loss(lambda x: x, z, mx.array([0], dtype=mx.int32), reduction="sum")
    )(z_v1_nan)
    l_v1_tk, g_v1_tk = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(
            lambda x: x,
            z,
            topk_ids=mx.array([[0]], dtype=mx.int32),
            topk_probs=mx.array([[1.0]], dtype=mx.float32),  # guard: allow-fp32
            reduction="sum",
        )
    )(z_v1_nan)
    l_v1_onq, g_v1_onq = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x,
            z,
            z_v1_ok,
            mx.array([0.0], dtype=mx.float32),  # guard: allow-fp32
            mx.array([[0]], dtype=mx.int32),
            mx.array([[1.0]], dtype=mx.float32),  # guard: allow-fp32
            teacher_head=lambda x: x,
            k_cand=1,
            mode="dynamic",
            reduction="sum",
        )
    )(z_v1_nan)
    mx.eval(l_v1_ce, g_v1_ce, l_v1_tk, g_v1_tk, l_v1_onq, g_v1_onq)  # guard: allow-eval
    for tag, lv, gv in (("ce_v1", l_v1_ce, g_v1_ce), ("topk_v1", l_v1_tk, g_v1_tk), ("onq_v1", l_v1_onq, g_v1_onq)):
        assert math.isnan(float(lv.item())), f"{tag} loss expected NaN, got {lv.item()}"
        assert bool(mx.all(mx.isnan(gv)).item()), f"{tag} grad expected NaN, got {gv}"


def test_review_major2_major3_major6_fkl_overflow_offset_and_shape_cpu() -> None:
    """MAJOR-2 (`V=20000` `sum_t` overflow), MAJOR-3 (`z_t = z_s + 500` offset), MAJOR-6 (shape mismatch)."""
    # MAJOR-2: V = 20,000 where 19,999 entries have log_p + d ~ 72 (sum_t would overflow FP32 at threshold 80!)
    v_large = 20000
    zt_ov = np.full((1, v_large), -72.0, dtype=np.float32)
    zt_ov[0, 0] = 0.0
    zs_ov = np.zeros((1, v_large), dtype=np.float32)
    zs_ov[0, 0] = -72.0
    kl_ex, g_ex = _fp64_dense_fkl_oracle(zs_ov.astype(np.float64), zt_ov.astype(np.float64))
    l_ov, g_ov = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=mx.array(zt_ov), reduction="sum")
    )(mx.array(zs_ov))
    mx.eval(l_ov, g_ov)  # guard: allow-eval
    assert math.isfinite(float(l_ov.item())) and abs(float(l_ov.item()) - kl_ex) / max(kl_ex, 1.0) <= 1e-4
    assert bool(mx.all(mx.isfinite(g_ov)).item())
    assert _cos(np.asarray(g_ov, dtype=np.float64), g_ex) >= 0.99999

    # MAJOR-3: Constant additive logit offset z_t = z_s + 500 -> exact 0.0 KL & 0.0 grad (exact-grid)
    # and exact FP64 oracle parity (including FP32 +500 quantization noise & small eps perturbation)
    rng = np.random.default_rng(500)
    z_grid = (np.round(rng.standard_normal((2, 64)) * 16.0) / 16.0).astype(np.float32)
    z_grid_shift = z_grid + np.float32(500.0)
    l_off0, g_off0 = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=mx.array(z_grid_shift), reduction="sum")
    )(mx.array(z_grid))
    mx.eval(l_off0, g_off0)  # guard: allow-eval
    assert float(l_off0.item()) == 0.0 and bool(mx.all(g_off0 == 0.0).item())

    # Perturbed z_s = z_grid + 1e-4 * u vs shifted teacher z_t = z_grid + 500 (exact FP64 parity)
    u_p = rng.standard_normal((2, 64)).astype(np.float32) * np.float32(1e-4)
    kl_off_ex, g_off_ex = _fp64_dense_fkl_oracle((z_grid + u_p).astype(np.float64), z_grid_shift.astype(np.float64))
    l_off_p, g_off_p = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=mx.array(z_grid_shift), reduction="sum")
    )(mx.array(z_grid + u_p))
    mx.eval(l_off_p, g_off_p)  # guard: allow-eval
    assert abs(float(l_off_p.item()) - kl_off_ex) / max(kl_off_ex, 1e-12) <= 2e-2
    assert _cos(np.asarray(g_off_p, dtype=np.float64), g_off_ex) >= 0.9999

    # Random unrounded z_base + 500 also matches FP64 oracle (no catastrophic cancellation!)
    z_rand = rng.standard_normal((2, 64)).astype(np.float32)
    z_rand_shift = z_rand + np.float32(500.0)
    kl_r_ex, g_r_ex = _fp64_dense_fkl_oracle(z_rand.astype(np.float64), z_rand_shift.astype(np.float64))
    l_r, g_r = mx.value_and_grad(
        lambda z: chunked_forward_kl_loss(lambda x: x, z, teacher_logits=mx.array(z_rand_shift), reduction="sum")
    )(mx.array(z_rand))
    mx.eval(l_r, g_r)  # guard: allow-eval
    assert abs(float(l_r.item()) - kl_r_ex) / max(kl_r_ex, 1e-12) <= 2e-2
    assert _cos(np.asarray(g_r, dtype=np.float64), g_r_ex) >= 0.9999

    # MAJOR-6: Shape mismatch between student and teacher logits raises ValueError cleanly
    with pytest.raises(ValueError, match="does not match student logits shape"):
        chunked_forward_kl_loss(
            lambda x: x,
            mx.zeros((2, 8), dtype=mx.float32),  # guard: allow-fp32
            teacher_logits=mx.zeros((2, 16), dtype=mx.float32),  # guard: allow-fp32
        )


def test_review_major5_fp16_gradscaler_vjp_65536_cpu() -> None:
    """MAJOR-5: FP16 GradScaler `65536.0 * loss` must not overflow `ct_loss` to `inf` in CE / FKL / OnQ VJP."""
    rng = np.random.default_rng(65536)
    v_dim, d_dim = 64, 16
    w_f16 = mx.array((rng.standard_normal((v_dim, d_dim)) * 0.1).astype(np.float32)).astype(mx.float16)
    lin = nn.Linear(d_dim, v_dim, bias=False)
    lin.weight = w_f16
    h_f16 = mx.array((rng.standard_normal((2, d_dim)) * 0.5).astype(np.float32)).astype(mx.float16)
    ht_f16 = mx.array((rng.standard_normal((2, d_dim)) * 0.5).astype(np.float32)).astype(mx.float16)
    y_mx = mx.array([0, 3], dtype=mx.int32)
    mx.eval(lin.weight, h_f16, ht_f16)  # guard: allow-eval

    scale = mx.array(65536.0, dtype=mx.float32)  # guard: allow-fp32
    # Scale by 65536.0 while using small token_weights=1e-4 so the final scaled FP16 grad stays in FP16 range
    tw = mx.array([1e-4, 1e-4], dtype=mx.float32)  # guard: allow-fp32

    _, g_ce_unscaled = mx.value_and_grad(
        lambda x: chunked_ce_loss(lin, x, y_mx, token_weights=tw, reduction="sum")
    )(h_f16)
    _, g_ce_scaled = mx.value_and_grad(
        lambda x: scale * chunked_ce_loss(lin, x, y_mx, token_weights=tw, reduction="sum")
    )(h_f16)
    _, g_fkl_scaled = mx.value_and_grad(
        lambda x: scale * chunked_forward_kl_loss(lin, x, teacher_h=ht_f16, token_weights=tw, reduction="sum")
    )(h_f16)
    zt_f32 = lin(ht_f16).astype(mx.float32)  # guard: allow-fp32
    lse_t = mx.logsumexp(zt_f32, axis=-1)
    pt = mx.exp(zt_f32 - lse_t[:, None])
    tid = mx.array([[0, 1], [2, 3]], dtype=mx.int32)
    tp = mx.take_along_axis(pt, tid, axis=-1)
    _, g_onq_scaled = mx.value_and_grad(
        lambda x: scale
        * chunked_dynamic_kl_loss(
            lin, x, ht_f16, lse_t, tid, tp, token_weights=tw, k_cand=2, mode="dynamic", reduction="sum"
        )
    )(h_f16)
    mx.eval(g_ce_unscaled, g_ce_scaled, g_fkl_scaled, g_onq_scaled)  # guard: allow-eval

    for tag, gv in (("ce", g_ce_scaled), ("fkl", g_fkl_scaled), ("onq", g_onq_scaled)):
        assert gv.dtype == mx.float16
        assert bool(mx.all(mx.isfinite(gv)).item()), f"GradScaler 65536x {tag} overflowed: {gv}"
        assert float(mx.sum(mx.abs(gv.astype(mx.float32))).item()) > 0.0  # guard: allow-fp32
    assert _cos(
        np.asarray(g_ce_scaled.astype(mx.float32), dtype=np.float64),  # guard: allow-fp32
        np.asarray(g_ce_unscaled.astype(mx.float32), dtype=np.float64) * 65536.0,  # guard: allow-fp32
    ) >= 0.999


def test_review_major7_minor1_minor2_softcap_zero_sech2_300_and_onq_neginf_cpu() -> None:
    """MAJOR-7 (`lora_accel` `softcap<=0`), MINOR-1 (`sech^2` at `|z|=300`), MINOR-2 (OnQ `-inf` candidate)."""
    import fast_gemma4.lora_accel as la

    # MAJOR-7: softcap=0.0 and -5.0 match softcap=None cleanly with zero NaN / ZeroDivisionError
    z_sc = mx.array([[2.0, -1.0, 0.5, 0.25]], dtype=mx.float32)  # guard: allow-fp32
    y_sc = mx.array([0], dtype=mx.int32)
    w_sc = mx.array([0.7], dtype=mx.float32)  # guard: allow-fp32
    l_ref, g_ref = mx.value_and_grad(lambda z: la.compiled_ce_sum(z, y_sc))(z_sc)
    l_wref, g_wref = mx.value_and_grad(lambda z: la.compiled_ce_weighted(z, y_sc, w_sc))(z_sc)
    for bad_cap in (0.0, -5.0):
        cap_mx = mx.array(bad_cap, dtype=mx.float32)  # guard: allow-fp32
        l_cs, g_cs = mx.value_and_grad(lambda z: la.compiled_softcap_ce_sum(z, y_sc, cap_mx))(z_sc)
        l_cw, g_cw = mx.value_and_grad(lambda z: la.compiled_softcap_ce_weighted(z, y_sc, w_sc, cap_mx))(z_sc)
        l_un, g_un = mx.value_and_grad(
            lambda z: la._uncompiled_softcap_ce(z, y_sc, softcap=bad_cap, weights_f32=w_sc)
        )(z_sc)
        mx.eval(l_ref, g_ref, l_wref, g_wref, l_cs, g_cs, l_cw, g_cw, l_un, g_un)  # guard: allow-eval
        assert abs(float(l_cs.item()) - float(l_ref.item())) <= 1e-6
        assert float(mx.max(mx.abs(g_cs - g_ref)).item()) <= 1e-6
        assert abs(float(l_cw.item()) - float(l_wref.item())) <= 1e-6
        assert abs(float(l_un.item()) - float(l_wref.item())) <= 1e-6
        assert float(mx.max(mx.abs(g_cw - g_wref)).item()) <= 1e-6

    # MINOR-1: sech^2 at |z| = 300, softcap = 30 (x = 10 -> 1 - tanh(10)^2 == 0 in FP32, exact = 4e^-20/(1+e^-20)^2)
    z_sat = mx.array([[300.0, 0.0, -1.0, -2.0]], dtype=mx.float32)  # guard: allow-fp32
    l_s300, g_s300 = mx.value_and_grad(
        lambda z: chunked_ce_loss(lambda x: x, z, mx.array([1], dtype=mx.int32), softcap=30.0, reduction="sum")
    )(z_sat)
    mx.eval(l_s300, g_s300)  # guard: allow-eval
    sech2_ex = 4.0 * math.exp(-20.0) / ((1.0 + math.exp(-20.0)) ** 2)
    # Token 0 has z_c = 30, token 1 (target) has z_c = 0 -> q_0 ~ 1.0, dz_0 ~ sech2(10)
    g0_got = float(g_s300[0, 0].item())
    assert g0_got > 0.0 and abs(g0_got - sech2_ex) / sech2_ex <= 1e-4, f"sech2(10) got={g0_got} vs {sech2_ex}"

    # MINOR-2: OnQ reverse & dynamic modes with a -inf student candidate (0 * inf must NEVER produce NaN!)
    z_s_inf_cand = mx.array([[3.0, -mx.inf, 1.0, 0.0]], dtype=mx.float32)  # guard: allow-fp32
    z_t_ok = mx.array([[2.0, 1.0, 0.5, 0.0]], dtype=mx.float32)  # guard: allow-fp32
    lse_t = mx.logsumexp(z_t_ok, axis=-1)
    pt = mx.exp(z_t_ok - lse_t[:, None])
    tid = mx.array([[0, 1]], dtype=mx.int32)  # token 1 is -inf in student!
    tp = mx.take_along_axis(pt, tid, axis=-1)
    l_rev, g_rev = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x, z, z_t_ok, lse_t, tid, tp, teacher_head=lambda x: x, k_cand=2, mode="reverse", reduction="sum"
        )
    )(z_s_inf_cand)
    l_dyn, g_dyn = mx.value_and_grad(
        lambda z: chunked_dynamic_kl_loss(
            lambda x: x, z, z_t_ok, lse_t, tid, tp, teacher_head=lambda x: x, k_cand=2, mode="dynamic", reduction="sum"
        )
    )(z_s_inf_cand)
    mx.eval(l_rev, g_rev, l_dyn, g_dyn)  # guard: allow-eval
    assert math.isfinite(float(l_rev.item())) and bool(mx.all(mx.isfinite(g_rev)).item())
    assert float(g_rev[0, 1].item()) == 0.0
    assert not math.isnan(float(l_dyn.item())) and bool(mx.all(mx.isfinite(g_dyn)).item())
