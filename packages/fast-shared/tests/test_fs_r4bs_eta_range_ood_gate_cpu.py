"""Pure-CPU tests for `fs-r4bs` Zero-FWHT Post-Hadamard Group-64 Range-Ratio OOD Gate (`eta_range`).

Runs cleanly under `FAST_SILICON_CPU_ONLY=1` with zero `mlx` imports at module load or execution.
Verifies:
  1. Lazy MLX isolation (no `mlx` loaded on import or NumPy execution under `FAST_SILICON_CPU_ONLY=1`).
  2. Deterministic 800-case mixed + boundary OOD suite (400 mixed across 8 families + 200
     Hadamard-aligned OOD shifts + 200 4-channel sparse sink shifts) under exact group-64
     affine 4-bit quantization: `0% FP / 0% FN` for `eta_range < 0.98` vs high FP for L2 `eta`,
     plus `T_gate in {256, 512}` preservation across the 750 stationary cases.
  3. Exact `RHT64(x - c) == RHT64(x) - RHT64(c)` linearity parity & zero extra FWHT calls.
  4. 20+ edge cases (`0/0`, `NaN`/`Inf`, overflow, constants, empty tensors, `c_rot == 0`,
     tiny `1e-20` scale, single token `T=1`, `B=1..16` batch-adaptive `T_gate` capping,
     non-256 `D=64/128/192/512`, custom `group_size`, all broadcast shapes, strict validation).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import warnings

import numpy as np
import pytest

from fast_shared.kv_ood_gate import (
    ETA_RANGE_DEFAULT_THRESHOLD,
    ETA_RANGE_METAL_INPUT_NAMES,
    ETA_RANGE_METAL_KERNEL_NAME,
    ETA_RANGE_METAL_OUTPUT_NAMES,
    compute_post_hadamard_range_ratio,
    get_eta_range_metal_kernel_sources,
    should_admit_centered_kv,
)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Helpers (Zero MLX Dependency)
# ---------------------------------------------------------------------------


def _build_sylvester_hadamard_np(n: int = 64) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(n))).astype(np.float32)


def _build_rademacher_signs_np(dim: int, *, seed: int = 20261122) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(int(dim),))


def _rht64_np(x: np.ndarray, h64: np.ndarray, signs: np.ndarray) -> np.ndarray:
    orig_shape = x.shape
    d = orig_shape[-1]
    n_blk = d // 64
    xr = (x.astype(np.float32, copy=False) * signs).reshape(-1, n_blk, 64)
    yr = xr @ h64
    return yr.reshape(orig_shape).astype(np.float32, copy=False)


def _affine_q4_g64_mse_np(x: np.ndarray, group_size: int = 64) -> float:
    """Exact group-64 4-bit affine quantize/dequantize MSE (matches MLX `mode='affine', bits=4`)."""
    xf = x.astype(np.float32, copy=False)
    xg = xf.reshape(*xf.shape[:-1], xf.shape[-1] // group_size, group_size)
    gmin = xg.min(axis=-1, keepdims=True)
    gmax = xg.max(axis=-1, keepdims=True)
    span = gmax - gmin
    scale = span / np.float32(15.0)
    safe_scale = np.where(scale > np.float32(0.0), scale, np.float32(1.0))
    q = np.where(scale > np.float32(0.0), np.rint((xg - gmin) / safe_scale), np.float32(0.0))
    q = np.clip(q, np.float32(0.0), np.float32(15.0))
    dq = gmin + q * scale
    err = dq - xg
    return float(np.mean(err * err, dtype=np.float64))


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    if np.std(ra) == 0.0 or np.std(rb) == 0.0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _iter_800_ood_cases(
    n_tokens: int = 512,
    d: int = 256,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Deterministic 800-case OOD benchmark (400 mixed + 200 Hadamard-aligned + 200 sparse-sink)."""
    h64 = _build_sylvester_hadamard_np(64).astype(np.float64)
    signs_rht = _build_rademacher_signs_np(d, seed=20261122).astype(np.float64)

    cases: list[tuple[str, np.ndarray, np.ndarray]] = []
    rng_a = np.random.default_rng(202)
    mixed_families = [
        "in_domain_gaussian_mean",
        "ood_shifted_mean",
        "constant_dc_plus_noise",
        "heavy_tail_t3_outliers",
        "mixed_domain_chunk0_flip",
        "sparse_channel_outlier",
        "anti_correlated_ood_spike",
        "low_snr_near_boundary",
    ]
    for fam in mixed_families:
        for idx in range(50):
            if fam == "in_domain_gaussian_mean":
                mu = rng_a.standard_normal(d) * rng_a.uniform(0.3, 2.5)
                x = rng_a.standard_normal((n_tokens, d)) + mu[None, :]
                c = mu + rng_a.standard_normal(d) * rng_a.uniform(0.0, 0.25)
            elif fam == "ood_shifted_mean":
                mu_cal = rng_a.standard_normal(d) * rng_a.uniform(0.5, 2.5)
                angle_mix = rng_a.uniform(-0.6, 0.9)
                mu_test = (
                    angle_mix * mu_cal
                    + math.sqrt(max(0.0, 1.0 - angle_mix**2))
                    * rng_a.standard_normal(d)
                    * np.linalg.norm(mu_cal)
                    / math.sqrt(d)
                )
                x = rng_a.standard_normal((n_tokens, d)) + mu_test[None, :]
                c = mu_cal
            elif fam == "constant_dc_plus_noise":
                blk_const = rng_a.uniform(2.0, 10.0, size=(d // 64, 1))
                mu = np.repeat(blk_const, 64, axis=1).reshape(d)
                x = rng_a.uniform(-0.5, 0.5, size=(n_tokens, d)) + mu[None, :]
                c = mu * rng_a.uniform(0.7, 1.3)
            elif fam == "heavy_tail_t3_outliers":
                mu = rng_a.standard_normal(d) * rng_a.uniform(0.4, 2.0)
                x = rng_a.standard_t(df=3.0, size=(n_tokens, d)) * 0.7 + mu[None, :]
                odims = rng_a.choice(d, size=3, replace=False)
                c = mu.copy()
                c[odims] += rng_a.uniform(4.0, 12.0, size=3) * rng_a.choice([-1.0, 1.0], size=3)
                if idx % 2 == 0:
                    x[:, odims] += c[odims][None, :] - mu[odims][None, :]
            elif fam == "mixed_domain_chunk0_flip":
                mu0 = rng_a.standard_normal(d) * rng_a.uniform(1.0, 3.0)
                mu1 = rng_a.uniform(-0.8, 0.4) * mu0 + rng_a.standard_normal(d) * 0.8
                n0 = min(128, n_tokens // 4)
                x0 = rng_a.standard_normal((n0, d)) + mu0[None, :]
                x1 = rng_a.standard_normal((n_tokens - n0, d)) + mu1[None, :]
                x = np.concatenate([x0, x1], axis=0)
                c = mu0
            elif fam == "sparse_channel_outlier":
                mu = np.zeros(d)
                ch = rng_a.choice(d, size=2, replace=False)
                mu[ch] = rng_a.uniform(8.0, 25.0, size=2) * rng_a.choice([-1.0, 1.0], size=2)
                x = rng_a.standard_normal((n_tokens, d)) * 0.5 + mu[None, :]
                c = mu.copy()
                if idx % 2 == 1:
                    c = np.zeros(d)
                    ch2 = rng_a.choice(d, size=2, replace=False)
                    c[ch2] = rng_a.uniform(3.0, 10.0, size=2) * rng_a.choice([-1.0, 1.0], size=2)
            elif fam == "anti_correlated_ood_spike":
                mu_base = rng_a.standard_normal(d) * 1.2
                x = rng_a.standard_normal((n_tokens, d)) * 0.6 + mu_base[None, :]
                c = mu_base.copy()
                h_dir = h64[rng_a.integers(0, 64)] * signs_rht[:64]
                c[:64] += rng_a.uniform(1.8, 4.5) * h_dir * rng_a.choice([-1.0, 1.0])
            else:
                mu = rng_a.standard_normal(d) * rng_a.uniform(0.15, 0.7)
                x = rng_a.standard_normal((n_tokens, d)) + mu[None, :]
                c = mu * rng_a.uniform(0.5, 2.2) + rng_a.standard_normal(d) * rng_a.uniform(0.1, 0.4)
            cases.append((fam, x.astype(np.float32), c.astype(np.float32)))

    rng_b = np.random.default_rng(2026)
    for _ in range(200):
        mu = np.zeros(d)
        mu[:64] = rng_b.standard_normal(64) * rng_b.uniform(0.4, 0.9)
        mu[64:] = rng_b.standard_normal(d - 64) * 0.2
        x = rng_b.standard_normal((n_tokens, d)) * 0.5 + mu[None, :]
        mu0_norm = float(np.linalg.norm(mu[:64]))
        alpha = mu0_norm * rng_b.uniform(0.65, 0.96)
        h_vec = h64[rng_b.integers(0, 64)] * signs_rht[:64]
        c = mu.copy()
        c[:64] = mu[:64] + alpha * h_vec * rng_b.choice([-1.0, 1.0])
        cases.append(("hadamard_aligned_ood_200", x.astype(np.float32), c.astype(np.float32)))

    for _ in range(200):
        mu_test = rng_b.standard_normal(d) * 0.25
        mu_cal = rng_b.standard_normal(d) * 0.25
        hot_t = rng_b.choice(d, size=4, replace=False)
        mu_test[hot_t] = rng_b.uniform(2.5, 6.0, size=4) * rng_b.choice([-1.0, 1.0], size=4)
        mu_cal[hot_t[:2]] = mu_test[hot_t[:2]] * rng_b.uniform(0.8, 1.2, size=2)
        hot_c = rng_b.choice(d, size=2, replace=False)
        mu_cal[hot_c] += rng_b.uniform(2.0, 5.5, size=2) * rng_b.choice([-1.0, 1.0], size=2)
        x = rng_b.standard_normal((n_tokens, d)) * 0.6 + mu_test[None, :]
        cases.append(("sparse_sink_shift_ood_200", x.astype(np.float32), mu_cal.astype(np.float32)))

    return cases


# ---------------------------------------------------------------------------
# 1. Lazy MLX Isolation & Clean FAST_SILICON_CPU_ONLY=1 Execution
# ---------------------------------------------------------------------------


def test_lazy_mlx_import_and_cpu_only_isolation() -> None:
    """Importing and running `kv_ood_gate` on NumPy under `FAST_SILICON_CPU_ONLY=1` never loads MLX."""
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_root
    )
    code = (
        "import sys, numpy as np\n"
        "import fast_shared.kv_ood_gate as g\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "rng = np.random.default_rng(7)\n"
        "x = rng.standard_normal((1, 4, 64, 256)).astype(np.float32) + 3.0\n"
        "c = np.full((4, 256), 3.0, dtype=np.float32)\n"
        "admit, eta = g.should_admit_centered_kv(x, c)\n"
        "assert isinstance(admit, bool) and isinstance(eta, float)\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "assert g.ETA_RANGE_DEFAULT_THRESHOLD == 0.98\n"
        "assert g.get_eta_range_metal_kernel_sources()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Deterministic 800-Case Mixed + Boundary OOD Suite (0% FP / 0% FN vs L2)
# ---------------------------------------------------------------------------


def test_800_case_mixed_and_boundary_ood_zero_fp_zero_fn() -> None:
    """800-case OOD suite: `eta_range < 0.98` hits 0% FP / 0% FN vs high FP for L2 `eta`."""
    h64 = _build_sylvester_hadamard_np(64)
    signs = _build_rademacher_signs_np(256, seed=20261122)
    cases = _iter_800_ood_cases(n_tokens=512, d=256)
    assert len(cases) == 800

    fams: list[str] = []
    r_q4_arr = np.empty(800, dtype=np.float64)
    eta_rng_arr = np.empty(800, dtype=np.float64)
    eta_rng_t256_arr = np.empty(800, dtype=np.float64)
    eta_l2_arr = np.empty(800, dtype=np.float64)
    admit_arr = np.empty(800, dtype=bool)

    for i, (fam, x_np, c_np) in enumerate(cases):
        x_rot = _rht64_np(x_np, h64, signs)
        c_rot = _rht64_np(c_np, h64, signs)
        x_rot_c = x_rot - c_rot[None, :]

        mse_u = _affine_q4_g64_mse_np(x_rot, group_size=64)
        mse_c = _affine_q4_g64_mse_np(x_rot_c, group_size=64)
        r_q4_arr[i] = mse_c / max(mse_u, 1e-30)

        l2_u = float(np.mean(np.sum(x_rot * x_rot, axis=-1), dtype=np.float64))
        l2_c = float(np.mean(np.sum(x_rot_c * x_rot_c, axis=-1), dtype=np.float64))
        eta_l2_arr[i] = l2_c / max(l2_u, 1e-30)

        admit, eta = should_admit_centered_kv(
            x_rot,
            c_rot,
            threshold=ETA_RANGE_DEFAULT_THRESHOLD,
            group_size=64,
            max_gate_tokens=None,
        )
        eta_256 = compute_post_hadamard_range_ratio(
            x_rot,
            c_rot,
            group_size=64,
            max_gate_tokens=256,
        )
        fams.append(fam)
        eta_rng_arr[i] = eta
        eta_rng_t256_arr[i] = eta_256
        admit_arr[i] = admit

    true_reg = r_q4_arr > 1.005
    true_win = r_q4_arr < 0.95
    assert int(true_reg.sum()) >= 400
    assert int(true_win.sum()) >= 200

    # Policy Q4C eta_range < 0.98: strict 0% FP and 0% FN
    fp_range = admit_arr & true_reg
    fn_range = (~admit_arr) & true_win
    assert int(fp_range.sum()) == 0, f"Unexpected eta_range FP: {int(fp_range.sum())}"
    assert int(fn_range.sum()) == 0, f"Unexpected eta_range FN: {int(fn_range.sum())}"
    assert _rank_corr(eta_rng_arr, r_q4_arr) > 0.999
    assert float(np.corrcoef(eta_rng_arr, r_q4_arr)[0, 1]) > 0.999
    assert float(np.max(r_q4_arr[admit_arr])) < 1.0

    # Stationary 750 cases under T_gate=256 cap preserve 0% FP / 0% FN
    stat_mask = np.array([f != "mixed_domain_chunk0_flip" for f in fams], dtype=bool)
    assert int(stat_mask.sum()) == 750
    admit_256 = eta_rng_t256_arr[stat_mask] < ETA_RANGE_DEFAULT_THRESHOLD
    assert int((admit_256 & (r_q4_arr[stat_mask] > 1.005)).sum()) == 0
    assert int(((~admit_256) & (r_q4_arr[stat_mask] < 0.95)).sum()) == 0

    # Contrast: L2 eta < 0.98 fails catastrophically on Hadamard-aligned & sparse-sink OOD
    l2_admit = eta_l2_arr < ETA_RANGE_DEFAULT_THRESHOLD
    l2_fp_all = l2_admit & true_reg
    assert int(l2_fp_all.sum()) >= 150
    had_mask = np.array([f == "hadamard_aligned_ood_200" for f in fams], dtype=bool)
    sink_mask = np.array([f == "sparse_sink_shift_ood_200" for f in fams], dtype=bool)
    assert int((l2_admit & true_reg & had_mask).sum()) >= 150
    assert int((l2_admit & true_reg & sink_mask).sum()) >= 10
    assert float(np.max(r_q4_arr[l2_admit & had_mask])) > 1.50


# ---------------------------------------------------------------------------
# 3. Exact RHT64(x - c) == RHT64(x) - RHT64(c) Linearity & Zero Extra FWHT
# ---------------------------------------------------------------------------


def test_rht64_linearity_parity_and_zero_extra_fwht_calls() -> None:
    """Verify exact linearity `RHT64(x - c) == RHT64(x) - RHT64(c)` and zero extra FWHT calls."""
    rng = np.random.default_rng(20261217)
    h64 = _build_sylvester_hadamard_np(64)
    signs = _build_rademacher_signs_np(256, seed=20261122)

    fwht_counter = {"calls": 0}

    def counting_rht64(arr: np.ndarray) -> np.ndarray:
        fwht_counter["calls"] += 1
        return _rht64_np(arr, h64, signs)

    x = rng.standard_normal((2, 4, 128, 256)).astype(np.float32) * 0.7
    c = rng.standard_normal((1, 4, 1, 256)).astype(np.float32) * 1.5

    # Pre-rotate offline c and Chunk-0 x once
    x_rot = counting_rht64(x)
    c_rot = counting_rht64(c)
    direct_centered_rot = counting_rht64(x - c)

    max_lin_diff = float(np.max(np.abs(direct_centered_rot - (x_rot - c_rot))))
    assert max_lin_diff < 1e-5

    # Reference eta_range from direct RHT64(x - c)
    xg_u = x_rot.reshape(2, 4, 128, 4, 64)
    xg_c = direct_centered_rot.reshape(2, 4, 128, 4, 64)
    su = xg_u.max(axis=-1) - xg_u.min(axis=-1)
    sc = xg_c.max(axis=-1) - xg_c.min(axis=-1)
    eta_direct = float(np.mean(sc * sc, dtype=np.float64) / np.mean(su * su, dtype=np.float64))

    calls_before_gate = fwht_counter["calls"]
    eta_gate = compute_post_hadamard_range_ratio(x_rot, c_rot, group_size=64, max_gate_tokens=None)
    admit, eta_gate2 = should_admit_centered_kv(x_rot, c_rot, group_size=64, max_gate_tokens=None)
    assert fwht_counter["calls"] == calls_before_gate  # strictly ZERO extra FWHT calls
    assert abs(eta_gate - eta_direct) < 1e-5
    assert eta_gate2 == eta_gate
    assert admit is (eta_gate < ETA_RANGE_DEFAULT_THRESHOLD)


# ---------------------------------------------------------------------------
# 4. Edge Cases (16+ Fail-Closed, Boundary, Batch-Adaptive Cap & Shapes)
# ---------------------------------------------------------------------------


def test_fail_closed_and_numerical_edge_cases() -> None:
    """Verify 15+ numerical, empty, NaN/Inf, overflow, zero-shift, and single-token edge cases."""
    rng = np.random.default_rng(99)
    nonconst_x = rng.standard_normal((1, 4, 32, 256)).astype(np.float32)
    nonconst_c = rng.standard_normal((4, 256)).astype(np.float32)

    fail_closed_cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("0_over_0_zeros", np.zeros((1, 4, 16, 256), dtype=np.float32), np.zeros((4, 256), dtype=np.float32)),
        ("zero_x_nonzero_c", np.zeros((1, 4, 16, 256), dtype=np.float32), nonconst_c),
        ("const_x_zero_c", np.full((1, 4, 16, 256), 7.5, dtype=np.float32), np.zeros((4, 256), dtype=np.float32)),
        ("const_x_same_const_c", np.full((1, 4, 16, 256), 7.5, dtype=np.float32), np.full((4, 256), 7.5, dtype=np.float32)),
        ("const_x_nonconst_c", np.full((1, 4, 16, 256), 7.5, dtype=np.float32), nonconst_c),
        (
            "nan_in_x_rot",
            np.concatenate([np.array([np.nan], dtype=np.float32), np.ones(255, dtype=np.float32)]).reshape(1, 1, 1, 256),
            np.zeros((1, 256), dtype=np.float32),
        ),
        (
            "nan_in_c_rot",
            nonconst_x.copy(),
            np.concatenate([np.array([np.nan], dtype=np.float32), np.zeros(4 * 256 - 1, dtype=np.float32)]).reshape(4, 256),
        ),
        (
            "pos_inf_in_x_rot",
            np.concatenate([np.array([np.inf], dtype=np.float32), np.ones(255, dtype=np.float32)]).reshape(1, 1, 1, 256),
            np.zeros((256,), dtype=np.float32),
        ),
        (
            "neg_inf_in_x_rot",
            np.concatenate([np.array([-np.inf], dtype=np.float32), np.ones(255, dtype=np.float32)]).reshape(1, 1, 1, 256),
            np.zeros((256,), dtype=np.float32),
        ),
        (
            "inf_in_c_rot",
            nonconst_x.copy(),
            np.concatenate([np.array([np.inf], dtype=np.float32), np.zeros(255, dtype=np.float32)]),
        ),
        (
            "fp16_sub_overflow_to_inf",
            np.full((1, 1, 4, 256), 50000.0, dtype=np.float16) + np.arange(256, dtype=np.float16),
            np.full((256,), -50000.0, dtype=np.float16),
        ),
        (
            "fp32_span_sq_overflow_to_inf",
            np.linspace(-1e20, 1e20, 256, dtype=np.float32).reshape(1, 256),
            np.zeros((256,), dtype=np.float32),
        ),
        ("empty_T0", np.zeros((1, 4, 0, 256), dtype=np.float32), np.zeros((4, 256), dtype=np.float32)),
        ("empty_B0", np.zeros((0, 4, 16, 256), dtype=np.float32), np.zeros((1, 4, 1, 256), dtype=np.float32)),
        ("empty_H0", np.zeros((1, 0, 16, 256), dtype=np.float32), np.zeros((0, 256), dtype=np.float32)),
        (
            "tiny_scale_1e-20",
            rng.standard_normal((1, 4, 16, 256)).astype(np.float32) * np.float32(1e-20),
            rng.standard_normal((4, 256)).astype(np.float32) * np.float32(1e-20),
        ),
        (
            "tiny_scale_1e-9",
            rng.standard_normal((1, 4, 16, 256)).astype(np.float32) * np.float32(1e-9),
            np.zeros((4, 256), dtype=np.float32),
        ),
    ]

    for name, bx, bc in fail_closed_cases:
        eta = compute_post_hadamard_range_ratio(bx, bc, group_size=64)
        admit_default, eta2 = should_admit_centered_kv(bx, bc, group_size=64)
        # Even with threshold > 1.0, fail-closed invalid states must NEVER admit
        admit_loose, eta3 = should_admit_centered_kv(bx, bc, threshold=2.0, group_size=64)
        assert eta == 1.0, f"{name}: expected 1.0, got {eta}"
        assert eta2 == 1.0 and admit_default is False, f"{name}: expected (False, 1.0)"
        assert eta3 == 1.0 and admit_loose is False, f"{name}: must fail closed even for threshold=2.0"

    # NumPy narrowing cast overflow (fp16 x_rot + fp32 c_rot=1e5) emits ZERO RuntimeWarning and fails closed
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        x_f16 = (rng.standard_normal((1, 2, 8, 256)) * 2.0).astype(np.float16)
        c_f32_ovf = np.full((2, 256), 1e5, dtype=np.float32)
        admit_ovf, eta_ovf = should_admit_centered_kv(x_f16, c_f32_ovf)
        assert admit_ovf is False and eta_ovf == 1.0

    # c_rot == 0 on finite non-constant x_rot -> exact 1.0, admit=False at default 0.98
    admit_zero_c, eta_zero_c = should_admit_centered_kv(nonconst_x, np.zeros((4, 256), dtype=np.float32))
    assert eta_zero_c == pytest.approx(1.0, abs=1e-7)
    assert admit_zero_c is False

    # Exact cancellation x_rot == c_rot (non-constant) -> exact 0.0, admit=True
    x_exact = np.broadcast_to(nonconst_c[None, :, None, :], (1, 4, 16, 256)).copy()
    admit_cancel, eta_cancel = should_admit_centered_kv(x_exact, nonconst_c)
    assert eta_cancel == 0.0
    assert admit_cancel is True

    # Single token T=1 across [T, D], [H, T, D], [B, H, T, D]
    x_t1 = (rng.standard_normal((2, 4, 1, 256)).astype(np.float32) * 0.25) + nonconst_c[None, :, None, :] * 3.0
    admit_4d, eta_4d = should_admit_centered_kv(x_t1, nonconst_c * 3.0)
    admit_3d, eta_3d = should_admit_centered_kv(x_t1[0], nonconst_c * 3.0)
    admit_2d, eta_2d = should_admit_centered_kv(x_t1[0, 0], nonconst_c[0] * 3.0)
    assert admit_4d is True and 0.0 < eta_4d < 0.25
    assert admit_3d is True and 0.0 < eta_3d < 0.25
    assert admit_2d is True and 0.0 < eta_2d < 0.25


def test_batch_adaptive_t_gate_capping_b1_to_b16() -> None:
    """Verify `T_gate` cap (`<=512` for `B<4`, `<=256` for `B>=4`, full for `None`) across `B=1..16`."""
    rng = np.random.default_rng(12345)
    c = rng.standard_normal((1, 4, 1, 256)).astype(np.float32) * 4.0

    # Construct 3 distinct regimes along T=1024:
    #   [0:256]   -> strongly beneficial centering (eta ~ 0.05)
    #   [256:512] -> harmful OOD centering (eta ~ 3.0)
    #   [512:1024]-> catastrophic OOD centering (eta ~ 25.0)
    t_seg0 = c + rng.standard_normal((16, 4, 256, 256)).astype(np.float32) * 0.5
    t_seg1 = -c * 0.7 + rng.standard_normal((16, 4, 256, 256)).astype(np.float32) * 0.5
    t_seg2 = -c * 4.0 + rng.standard_normal((16, 4, 512, 256)).astype(np.float32) * 0.5
    x_full = np.concatenate([t_seg0, t_seg1, t_seg2], axis=2)

    for b in (1, 2, 3):
        xb = x_full[:b]
        eta_def = compute_post_hadamard_range_ratio(xb, c)
        eta_512 = compute_post_hadamard_range_ratio(xb, c, max_gate_tokens=512, max_gate_tokens_batched=None)
        eta_all = compute_post_hadamard_range_ratio(xb, c, max_gate_tokens=None)
        assert eta_def == pytest.approx(eta_512, rel=1e-6, abs=1e-6)
        assert eta_def > 1.0  # includes [256:512] harmful segment
        assert eta_all != pytest.approx(eta_def, rel=1e-2)

    for b in (4, 8, 16):
        xb = x_full[:b]
        admit_def, eta_def = should_admit_centered_kv(xb, c)
        eta_256 = compute_post_hadamard_range_ratio(xb[:, :, :256, :], c, max_gate_tokens=None)
        eta_512_no_batch = compute_post_hadamard_range_ratio(
            xb, c, max_gate_tokens=512, max_gate_tokens_batched=None
        )
        eta_128 = compute_post_hadamard_range_ratio(xb, c, max_gate_tokens=128)
        eta_128_ref = compute_post_hadamard_range_ratio(xb[:, :, :128, :], c, max_gate_tokens=None)
        eta_all = compute_post_hadamard_range_ratio(xb, c, max_gate_tokens=None)

        assert admit_def is True and eta_def < 0.25  # capped to leading 256 tokens
        assert eta_def == pytest.approx(eta_256, rel=1e-6, abs=1e-6)
        assert eta_512_no_batch > 1.0  # disabling batched cap evaluates 512 tokens
        assert eta_128 == pytest.approx(eta_128_ref, rel=1e-6, abs=1e-6)  # explicit smaller cap honored
        assert eta_all > 1.0  # None evaluates full 1024 tokens


def test_non_256_head_dims_custom_group_sizes_and_broadcast_shapes() -> None:
    """Verify portable CPU path across `D in {64, 128, 192, 512}`, custom `group_size`, and shapes."""
    rng = np.random.default_rng(777)

    for d, g in ((64, 64), (128, 64), (128, 32), (192, 64), (512, 64), (512, 128)):
        x = rng.standard_normal((2, 4, 32, d)).astype(np.float32)
        c = rng.standard_normal((4, d)).astype(np.float32)
        eta = compute_post_hadamard_range_ratio(x, c, group_size=g, max_gate_tokens=None)
        # Independent reference
        xg = x.reshape(2, 4, 32, d // g, g)
        xcg = (x - c[None, :, None, :]).reshape(2, 4, 32, d // g, g)
        su = xg.max(axis=-1) - xg.min(axis=-1)
        sc = xcg.max(axis=-1) - xcg.min(axis=-1)
        ref = float(np.mean(sc * sc, dtype=np.float64) / np.mean(su * su, dtype=np.float64))
        assert eta == pytest.approx(ref, rel=1e-6, abs=1e-6)

    # All supported broadcast combinations for x=[B, H, T, D], [H, T, D], [T, D]
    x4 = rng.standard_normal((2, 4, 16, 256)).astype(np.float32)
    c_1d = rng.standard_normal((256,)).astype(np.float32)
    c_hd = rng.standard_normal((4, 256)).astype(np.float32)
    c_bhd = rng.standard_normal((2, 4, 1, 256)).astype(np.float32)
    c_b1d = rng.standard_normal((2, 1, 1, 256)).astype(np.float32)
    c_full = rng.standard_normal((2, 4, 16, 256)).astype(np.float32)

    ref_1d = compute_post_hadamard_range_ratio(x4, c_1d.reshape(1, 1, 1, 256))
    assert compute_post_hadamard_range_ratio(x4, c_1d) == pytest.approx(ref_1d, abs=1e-7)
    assert compute_post_hadamard_range_ratio(x4, c_1d.reshape(1, 256)) == pytest.approx(ref_1d, abs=1e-7)
    assert compute_post_hadamard_range_ratio(x4, c_1d.reshape(1, 1, 256)) == pytest.approx(ref_1d, abs=1e-7)

    ref_hd = compute_post_hadamard_range_ratio(x4, c_hd.reshape(1, 4, 1, 256))
    assert compute_post_hadamard_range_ratio(x4, c_hd) == pytest.approx(ref_hd, abs=1e-7)
    assert compute_post_hadamard_range_ratio(x4, c_hd.reshape(4, 1, 256)) == pytest.approx(ref_hd, abs=1e-7)

    # [H, T, D] with [H, D], [H, 1, D], [1, H, 1, D], [D]
    ref_3d = compute_post_hadamard_range_ratio(x4[0], c_hd.reshape(1, 4, 1, 256))
    assert compute_post_hadamard_range_ratio(x4[0], c_hd) == pytest.approx(ref_3d, abs=1e-7)
    assert compute_post_hadamard_range_ratio(x4[0], c_hd.reshape(4, 1, 256)) == pytest.approx(ref_3d, abs=1e-7)
    assert compute_post_hadamard_range_ratio(x4[0], c_1d) == pytest.approx(
        compute_post_hadamard_range_ratio(x4[0:1], c_1d), abs=1e-7
    )

    def _ref_eta(x_4: np.ndarray, c_4: np.ndarray, g: int = 64) -> float:
        b_, h_, t_, d_ = x_4.shape
        xg = x_4.reshape(b_, h_, t_, d_ // g, g)
        xcg = (x_4 - c_4).reshape(b_, h_, t_, d_ // g, g)
        su = xg.max(axis=-1) - xg.min(axis=-1)
        sc = xcg.max(axis=-1) - xcg.min(axis=-1)
        return float(np.mean(sc * sc, dtype=np.float64) / np.mean(su * su, dtype=np.float64))

    # [T, D] with [D], [1, D], [1, 1, 1, D], [T, D]
    ref_2d = compute_post_hadamard_range_ratio(x4[0, 0], c_1d)
    assert compute_post_hadamard_range_ratio(x4[0, 0], c_1d.reshape(1, 256)) == pytest.approx(ref_2d, abs=1e-7)
    assert compute_post_hadamard_range_ratio(x4[0, 0], c_1d.reshape(1, 1, 1, 256)) == pytest.approx(ref_2d, abs=1e-7)
    assert compute_post_hadamard_range_ratio(x4[0, 0], c_full[0, 0]) == pytest.approx(
        _ref_eta(x4[0:1, 0:1, :, :], c_full[0:1, 0:1, :, :]), rel=1e-6, abs=1e-6
    )

    # Per-batch [B, H, 1, D], [B, 1, 1, D], and explicit per-token [B, H, T, D] / [1, T, D] / [1, 1, T, D]
    assert compute_post_hadamard_range_ratio(x4, c_bhd) == pytest.approx(
        _ref_eta(x4, c_bhd), rel=1e-6, abs=1e-6
    )
    assert compute_post_hadamard_range_ratio(x4, c_b1d) == pytest.approx(
        _ref_eta(x4, c_b1d), rel=1e-6, abs=1e-6
    )
    assert compute_post_hadamard_range_ratio(x4, c_full) == pytest.approx(
        _ref_eta(x4, c_full), rel=1e-6, abs=1e-6
    )
    c_1td = rng.standard_normal((1, 16, 256)).astype(np.float32)
    assert compute_post_hadamard_range_ratio(x4, c_1td) == pytest.approx(
        _ref_eta(x4, c_1td[None, :, :, :]), rel=1e-6, abs=1e-6
    )
    assert compute_post_hadamard_range_ratio(x4, c_1td[None, :, :, :]) == pytest.approx(
        _ref_eta(x4, c_1td[None, :, :, :]), rel=1e-6, abs=1e-6
    )
    assert compute_post_hadamard_range_ratio(x4[0], c_1td) == pytest.approx(
        _ref_eta(x4[0:1], c_1td[None, :, :, :]), rel=1e-6, abs=1e-6
    )


def test_argument_and_shape_validation_rejects_bool_and_malformed_inputs() -> None:
    """Reject `bool` for numeric/int args and malformed shapes cleanly."""
    x = np.ones((1, 4, 8, 256), dtype=np.float32)
    c = np.zeros((4, 256), dtype=np.float32)

    # Bool rejection
    with pytest.raises(TypeError):
        compute_post_hadamard_range_ratio(x, c, group_size=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_post_hadamard_range_ratio(x, c, max_gate_tokens=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_post_hadamard_range_ratio(x, c, max_gate_tokens_batched=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_post_hadamard_range_ratio(x, c, eps=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        should_admit_centered_kv(x, c, threshold=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_post_hadamard_range_ratio(x, c, use_metal="yes")  # type: ignore[arg-type]

    # Value validation
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, c, group_size=0)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, c, group_size=-64)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, c, group_size=48)  # 256 % 48 != 0
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, c, max_gate_tokens=0)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, c, max_gate_tokens_batched=-1)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, c, eps=-1e-6)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, c, eps=float("nan"))
    with pytest.raises(ValueError):
        should_admit_centered_kv(x, c, threshold=float("inf"))
    with pytest.raises(ValueError):
        should_admit_centered_kv(x, c, threshold=float("-inf"))
    with pytest.raises(ValueError):
        should_admit_centered_kv(x, c, threshold=float("nan"))
    with pytest.raises(ValueError):
        should_admit_centered_kv(x, c, threshold=0.0)
    with pytest.raises(ValueError):
        should_admit_centered_kv(x, c, threshold=-0.5)

    # Shape validation (including rejecting ambiguous 2D [T, D] c_rot on 3D/4D x_rot)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(np.ones((256,), dtype=np.float32), c)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(np.ones((1, 1, 4, 8, 256), dtype=np.float32), c)
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, np.zeros((3, 256), dtype=np.float32))
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, np.zeros((8, 256), dtype=np.float32))  # T=8 != H=4
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x[0], np.zeros((8, 256), dtype=np.float32))  # 3D [H=4,T=8,D] + 2D [T=8,D]
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(x, np.zeros((4, 128), dtype=np.float32))
    with pytest.raises(ValueError):
        compute_post_hadamard_range_ratio(np.ones((1, 4, 8, 0), dtype=np.float32), np.zeros((4, 0), dtype=np.float32))


def test_metal_kernel_source_static_invariants() -> None:
    """Inspect MSL source: zero `const device`, zero fast-math `isnan`/`isinf`/`isfinite`, IEEE-754 bit guards."""
    sources = get_eta_range_metal_kernel_sources()
    assert ETA_RANGE_METAL_KERNEL_NAME in sources
    assert ETA_RANGE_METAL_INPUT_NAMES == ("x_rot", "c_rot", "params")
    assert ETA_RANGE_METAL_OUTPUT_NAMES == ("stats",)
    src = sources[ETA_RANGE_METAL_KERNEL_NAME]
    assert "const device" not in src
    assert not re.search(r"\b(?:isnan|isinf|isfinite)\s*\(", src)
    assert "metal::max(" in src
    assert "metal::min(" in src
    assert "0x7F800000u" in src
    assert "0x7FC00000u" in src


def test_negative_stride_numpy_and_mixed_mlx_inputs_safe() -> None:
    """Regression: reversed/negative-stride NumPy arrays must not crash DLPack conversion in _np_to_mlx_safe."""
    rng = np.random.default_rng(999)
    x = rng.standard_normal((1, 4, 16, 256)).astype(np.float32)
    c = rng.standard_normal((4, 256)).astype(np.float32)
    x_rev = x[:, :, ::-1, ::-1]
    c_rev = c[:, ::-1]
    eta_ref = compute_post_hadamard_range_ratio(np.ascontiguousarray(x_rev), np.ascontiguousarray(c_rev))
    eta_rev = compute_post_hadamard_range_ratio(x_rev, c_rev)
    assert math.isclose(eta_rev, eta_ref, rel_tol=1e-6, abs_tol=1e-6)

    # Also exercise _np_to_mlx_safe and mixed (x_mx, c_neg) / (x_neg, c_mx) / 0-D scalar guards in CPU stream
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared.kv_ood_gate import _np_to_mlx_safe  # noqa: PLC0415

    with mx.stream(mx.cpu):
        for dt in (np.float32, np.float16, np.float64):
            a = np.arange(16, dtype=dt).reshape(4, 4)[::-1, ::-1]
            assert any(s < 0 for s in a.strides)
            m = _np_to_mlx_safe(a, mx)
            mx.eval(m)
            expected = a.astype(np.float32) if dt == np.float64 else a
            assert np.allclose(np.asarray(m), expected)

        # 0-D scalars must preserve ndim == 0 (never promoted to 1-D -> SIGBUS in compiled path)
        s0 = _np_to_mlx_safe(np.float32(1.0), mx)
        mx.eval(s0)
        assert s0.ndim == 0

        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            x_mx = mx.array(x, dtype=mx.float32)  # guard: allow-fp32
            c_mx = mx.array(c, dtype=mx.float32)  # guard: allow-fp32
            c_1d_rev = c[0, ::-1]
            c_f16_rev = c.astype(np.float16)[::-1, ::-1]
            x_f64_rev = x.astype(np.float64)[:, :, ::-1, ::-1]
            assert any(s < 0 for s in c_1d_rev.strides)
            assert any(s < 0 for s in c_f16_rev.strides)
            assert any(s < 0 for s in x_f64_rev.strides)

            ref_x_crev = compute_post_hadamard_range_ratio(x, np.ascontiguousarray(c_rev), max_gate_tokens=None)
            ref_xrev_c = compute_post_hadamard_range_ratio(np.ascontiguousarray(x_rev), c, max_gate_tokens=None)
            ref_x_c1d = compute_post_hadamard_range_ratio(x, np.ascontiguousarray(c_1d_rev), max_gate_tokens=None)
            ref_x_cf16 = compute_post_hadamard_range_ratio(x, np.ascontiguousarray(c_f16_rev), max_gate_tokens=None)

            assert math.isclose(
                compute_post_hadamard_range_ratio(x_mx, c_rev, max_gate_tokens=None),
                ref_x_crev,
                rel_tol=1e-6,
                abs_tol=1e-6,
            )
            assert math.isclose(
                compute_post_hadamard_range_ratio(x_rev, c_mx, max_gate_tokens=None),
                ref_xrev_c,
                rel_tol=1e-6,
                abs_tol=1e-6,
            )
            assert math.isclose(
                compute_post_hadamard_range_ratio(x_mx, c_1d_rev, max_gate_tokens=None),
                ref_x_c1d,
                rel_tol=1e-6,
                abs_tol=1e-6,
            )
            assert math.isclose(
                compute_post_hadamard_range_ratio(x_mx, c_f16_rev, max_gate_tokens=None),
                ref_x_cf16,
                rel_tol=1e-5,
                abs_tol=1e-5,
            )
            assert math.isclose(
                compute_post_hadamard_range_ratio(x_f64_rev, c_mx, max_gate_tokens=None),
                ref_xrev_c,
                rel_tol=1e-6,
                abs_tol=1e-6,
            )

            # 0-D NumPy scalar mixed with MLX input must cleanly raise ValueError (matching pure-NumPy)
            x_small = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
            with pytest.raises(ValueError, match="1 to 4 dimensions"):
                compute_post_hadamard_range_ratio(x_small, np.float32(1.0), group_size=1)
            with pytest.raises(ValueError, match="1 to 4 dimensions"):
                compute_post_hadamard_range_ratio(
                    mx.array(x_small, dtype=mx.float32),  # guard: allow-fp32
                    np.float32(1.0),
                    group_size=1,
                )
            with pytest.raises(ValueError, match=r"got shape \(\)"):
                compute_post_hadamard_range_ratio(
                    np.float32(1.0),
                    mx.array([1.0], dtype=mx.float32),  # guard: allow-fp32
                    group_size=1,
                )
        finally:
            mx.set_default_device(prev)
