"""Apple Silicon Metal GPU + `spill_guard` tests for `fs-r4bs` `eta_range` OOD Gate.

Verifies:
  1. `0 B` AGX Mach-O Field-14 stack spill & `const_device_violation == False` via
     `fast_shared.spill_guard` across `bfloat16_t`, `half`, and `float`.
  2. Public API re-export identity between `fast_shared.kv_ood_gate` and `fast_shared.kv_quant`.
  3. Metal 1-pass kernel vs `@mx.compile(shapeless=True)` fallback vs CPU FP32 parity across
     `B in {1, 2, 4, 8, 16}`, `H=4`, `T in {1, 64, 512, 2048}`, `D=256`, `bf16`/`fp16`/`fp32`,
     plus broadcast centroid shapes, non-256 `D`, and `T_gate` capping.
  4. NaN/Inf/overflow/constant/empty fail-closed to exact `1.0` (`admit=False`) on live GPU
     (`0` NaN swallowing!).
  5. Live `HadamardTransformBank(256)` RHT-64 linearity parity & zero extra FWHT calls.
  6. Live MLX `mx.quantize(bits=4, group_size=64, mode="affine")` 800-case OOD suite parity
     (`0% FP / 0% FN` for `eta_range < 0.98` vs high FP for L2 `eta`).
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.kv_ood_gate as ood_gate
from fast_shared.kv_ood_gate import (
    ETA_RANGE_DEFAULT_THRESHOLD,
    ETA_RANGE_METAL_INPUT_NAMES,
    ETA_RANGE_METAL_KERNEL_NAME,
    ETA_RANGE_METAL_OUTPUT_NAMES,
    compute_post_hadamard_range_ratio,
    get_eta_range_metal_kernel_sources,
    should_admit_centered_kv,
)
import fast_shared.kv_quant as kvq
from fast_shared import spill_guard as sg


_REQUIRES_METAL_GPU = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu,
    reason="Requires Apple Silicon Metal GPU device",
)


# ---------------------------------------------------------------------------
# 1. `spill_guard` Mach-O 0 B Spill & `const_device_violation == False`
# ---------------------------------------------------------------------------


def test_spill_guard_zero_spill_and_no_const_device_violation() -> None:
    """Audit our MSL kernel across `bfloat16_t`, `half`, and `float` via `fast_shared.spill_guard`."""
    host = sg.detect_host_metal_info()
    if not host.available:
        pytest.skip("Metal.framework compiler unavailable on host")

    sources = get_eta_range_metal_kernel_sources()
    assert ETA_RANGE_METAL_KERNEL_NAME in sources
    src = sources[ETA_RANGE_METAL_KERNEL_NAME]

    specs = [
        sg.KernelAuditSpec(
            key=f"fast_shared.kv_ood_gate::{ETA_RANGE_METAL_KERNEL_NAME}_{t_metal}",
            package="fast-shared",
            module="fast_shared.kv_ood_gate",
            label=f"{ETA_RANGE_METAL_KERNEL_NAME}_{t_metal}",
            source=src,
            input_names=ETA_RANGE_METAL_INPUT_NAMES,
            output_names=ETA_RANGE_METAL_OUTPUT_NAMES,
            t_metal=t_metal,
            template_defs={"T": t_metal},
            buf_overrides={
                "x_rot": f"const device {t_metal}*",
                "c_rot": f"const device {t_metal}*",
                "params": "const device uint*",
                "stats": "device float*",
            },
            hot_path="Policy Q4C Chunk-0 eta_range OOD gate",
        )
        for t_metal in ("bfloat16_t", "half", "float")
    ]

    results = sg.audit_kernel_specs(specs, max_workers=3, host_info=host)
    assert len(results) == 3
    for res in results:
        assert res.status == "ok", f"{res.label}: {res.compile_error}"
        assert res.compile_ok is True, f"{res.label}: {res.compile_error}"
        assert res.spill_bytes == 0, f"{res.label}: expected 0 B spill, got {res.spill_bytes}"
        assert res.const_device_violation is False, f"{res.label}: {res.const_device_error}"
        assert res.tg_sram_bytes is not None and res.tg_sram_bytes <= 256
        assert res.max_threads is not None and res.max_threads >= 256


# ---------------------------------------------------------------------------
# 2. Thin Re-Export Parity (`kv_quant` <-> `kv_ood_gate`)
# ---------------------------------------------------------------------------


def test_kv_quant_reexports_identical_public_api() -> None:
    """`fast_shared.kv_quant` must cleanly re-export the exact `kv_ood_gate` public symbols."""
    assert kvq.ETA_RANGE_DEFAULT_THRESHOLD == ETA_RANGE_DEFAULT_THRESHOLD == 0.98
    assert kvq.compute_post_hadamard_range_ratio is compute_post_hadamard_range_ratio
    assert kvq.should_admit_centered_kv is should_admit_centered_kv
    assert kvq.get_eta_range_metal_kernel_sources is get_eta_range_metal_kernel_sources


# ---------------------------------------------------------------------------
# 3. Metal Kernel vs `@mx.compile` Fallback vs CPU FP32 Parity Grid
# ---------------------------------------------------------------------------


@_REQUIRES_METAL_GPU
def test_metal_vs_compiled_vs_cpu_parity_across_batches_tokens_and_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact parity across `B in {1,2,4,8,16}`, `H=4`, `T in {1,64,512,2048}`, `D=256`, `bf16/fp16/fp32`."""
    rng = np.random.default_rng(20261217)
    x_master = rng.standard_normal((16, 4, 2048, 256)).astype(np.float32) * 0.75
    c_master = rng.standard_normal((1, 4, 1, 256)).astype(np.float32) * 1.25

    metal_calls = {"count": 0}
    orig_get_kern = ood_gate._get_metal_eta_range_kernel

    def _counting_get_kern(mx_mod: Any) -> Any:
        metal_calls["count"] += 1
        return orig_get_kern(mx_mod)

    monkeypatch.setattr(ood_gate, "_get_metal_eta_range_kernel", _counting_get_kern)

    for dt_name, mx_dt, tol_cpu in (
        ("float32", mx.float32, 1e-5),
        ("float16", mx.float16, 5e-3),
        ("bfloat16", mx.bfloat16, 2e-2),
    ):
        for b in (1, 2, 4, 8, 16):
            for t in (1, 64, 512, 2048):
                # Keep full-grid runtime crisp: test all (B, T) for bf16, key coverage for f16/f32
                if dt_name != "bfloat16" and b in (2, 8) and t == 2048:
                    continue
                x_np = x_master[:b, :, :t, :]
                c_np = c_master
                x_mx = mx.array(x_np, dtype=mx_dt)
                c_mx = mx.array(c_np, dtype=mx_dt)

                before = metal_calls["count"]
                eta_metal = compute_post_hadamard_range_ratio(
                    x_mx, c_mx, group_size=64, use_metal=True
                )
                assert metal_calls["count"] == before + 1

                eta_comp = compute_post_hadamard_range_ratio(
                    x_mx, c_mx, group_size=64, use_metal=False
                )
                assert metal_calls["count"] == before + 1  # use_metal=False bypassed Metal kernel

                eta_cpu = compute_post_hadamard_range_ratio(
                    x_np, c_np, group_size=64
                )

                # Metal vs @mx.compile on the exact same MLX tensor must agree tightly
                assert math.isfinite(eta_metal) and math.isfinite(eta_comp)
                assert abs(eta_metal - eta_comp) < 1e-4, (
                    f"{dt_name} B={b} T={t}: metal={eta_metal} vs compiled={eta_comp}"
                )
                assert abs(eta_metal - eta_cpu) < tol_cpu, (
                    f"{dt_name} B={b} T={t}: metal={eta_metal} vs cpu={eta_cpu}"
                )

    # Full-window (max_gate_tokens=None) on B=4, T=2048 and broadcast shapes [H, D], [D], [B, H, 1, D], [B, 1, 1, D]
    x4_mx = mx.array(x_master[:4, :, :512, :], dtype=mx.bfloat16)
    for c_shape_np in (
        c_master[0, :, 0, :],                  # [H, D]
        c_master[0, 0, 0, :],                  # [D]
        c_master[0, :, :, :],                  # [H, 1, D]
        np.repeat(c_master, 4, axis=0),        # [B, H, 1, D]
        np.repeat(c_master[:, :1, :, :], 4, axis=0),  # [B, 1, 1, D]
    ):
        c_mx = mx.array(c_shape_np, dtype=mx.bfloat16)
        v_m = compute_post_hadamard_range_ratio(x4_mx, c_mx, max_gate_tokens=None, use_metal=True)
        v_c = compute_post_hadamard_range_ratio(x4_mx, c_mx, max_gate_tokens=None, use_metal=False)
        assert abs(v_m - v_c) < 1e-4

    # Non-256 head_dim and non-64 group_size fall back cleanly to @mx.compile without calling Metal
    before = metal_calls["count"]
    for d_alt, g_alt in ((64, 64), (128, 64), (512, 64), (256, 32)):
        xa_np = rng.standard_normal((2, 4, 32, d_alt)).astype(np.float32)
        ca_np = rng.standard_normal((4, d_alt)).astype(np.float32)
        v_gpu = compute_post_hadamard_range_ratio(
            mx.array(xa_np, dtype=mx.float32),
            mx.array(ca_np, dtype=mx.float32),
            group_size=g_alt,
            use_metal=True,
        )
        v_cpu = compute_post_hadamard_range_ratio(xa_np, ca_np, group_size=g_alt)
        assert abs(v_gpu - v_cpu) < 1e-5
    assert metal_calls["count"] == before

    # FAST_SILICON_CPU_ONLY=1 disables Metal dispatch & runs all ops on CPU stream with exact parity
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    before = metal_calls["count"]
    x_small_np = x_master[:1, :, :64, :]
    x_small = mx.array(x_small_np, dtype=mx.float32)
    c_small = mx.array(c_master, dtype=mx.float32)
    v_cpu_env = compute_post_hadamard_range_ratio(x_small, c_small, use_metal=True)
    v_cpu_ref = compute_post_hadamard_range_ratio(x_small_np, c_master)
    assert metal_calls["count"] == before
    assert abs(v_cpu_env - v_cpu_ref) < 1e-5

    # Mixed (mx.array, np.ndarray float64) under FAST_SILICON_CPU_ONLY=1 matches exact CPU reference
    v_mixed_cpu_env = compute_post_hadamard_range_ratio(
        x_small, c_master.astype(np.float64), use_metal=True
    )
    assert metal_calls["count"] == before
    assert abs(v_mixed_cpu_env - v_cpu_ref) < 1e-5


@_REQUIRES_METAL_GPU
def test_metal_noncontiguous_3d_per_token_mixed_and_fp64_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-contiguous views, 3D [H,T,D], per-token c_rot, mixed (mx, np), and mx.float64 parity."""
    rng = np.random.default_rng(20261218)
    metal_calls = {"count": 0}
    orig_get_kern = ood_gate._get_metal_eta_range_kernel

    def _counting_get_kern(mx_mod: Any) -> Any:
        metal_calls["count"] += 1
        return orig_get_kern(mx_mod)

    monkeypatch.setattr(ood_gate, "_get_metal_eta_range_kernel", _counting_get_kern)

    # 1. Transposed [B, T, H, D].transpose(0, 2, 1, 3) & non-contiguous c_rot
    x_bthd_np = rng.standard_normal((2, 96, 4, 256)).astype(np.float32)
    x_bhtd_np = np.transpose(x_bthd_np, (0, 2, 1, 3))
    c_dh_np = rng.standard_normal((256, 4)).astype(np.float32)
    c_hd_np = c_dh_np.T
    x_tr_mx = mx.transpose(mx.array(x_bthd_np, dtype=mx.float32), (0, 2, 1, 3))
    c_tr_mx = mx.transpose(mx.array(c_dh_np, dtype=mx.float32), (1, 0))
    ref_tr = compute_post_hadamard_range_ratio(x_bhtd_np, c_hd_np, max_gate_tokens=None)
    before = metal_calls["count"]
    v_tr_m = compute_post_hadamard_range_ratio(x_tr_mx, c_tr_mx, max_gate_tokens=None, use_metal=True)
    v_tr_c = compute_post_hadamard_range_ratio(x_tr_mx, c_tr_mx, max_gate_tokens=None, use_metal=False)
    assert metal_calls["count"] == before + 1
    assert abs(v_tr_m - ref_tr) < 1e-5
    assert abs(v_tr_c - ref_tr) < 1e-5

    # 2. Sliced x_big[:, :, :512, :] and strided x_big[:, :, ::2, :] + strided c_rot
    x_big_np = rng.standard_normal((2, 4, 1024, 256)).astype(np.float32)
    c_big_np = rng.standard_normal((1, 8, 1, 256)).astype(np.float32)
    x_big_mx = mx.array(x_big_np, dtype=mx.float32)
    c_big_mx = mx.array(c_big_np, dtype=mx.float32)
    c_strided_np = c_big_np[:, ::2, :, :]
    c_strided_mx = c_big_mx[:, ::2, :, :]

    for sl_np, sl_mx in (
        (x_big_np[:, :, :512, :], x_big_mx[:, :, :512, :]),
        (x_big_np[:, :, ::2, :], x_big_mx[:, :, ::2, :]),
    ):
        ref_sl = compute_post_hadamard_range_ratio(sl_np, c_strided_np, max_gate_tokens=256)
        v_sl_m = compute_post_hadamard_range_ratio(sl_mx, c_strided_mx, max_gate_tokens=256, use_metal=True)
        v_sl_c = compute_post_hadamard_range_ratio(sl_mx, c_strided_mx, max_gate_tokens=256, use_metal=False)
        assert abs(v_sl_m - ref_sl) < 1e-5
        assert abs(v_sl_c - ref_sl) < 1e-5

    # 3. 3D [H, T, D] Metal parity (must dispatch Metal kernel)
    x_3d_np = x_big_np[0, :, :128, :]
    x_3d_mx = mx.array(x_3d_np, dtype=mx.bfloat16)
    c_hd_mx = mx.array(c_hd_np, dtype=mx.bfloat16)
    before = metal_calls["count"]
    v_3d_m = compute_post_hadamard_range_ratio(x_3d_mx, c_hd_mx, use_metal=True)
    v_3d_c = compute_post_hadamard_range_ratio(x_3d_mx, c_hd_mx, use_metal=False)
    v_3d_cpu = compute_post_hadamard_range_ratio(x_3d_np, c_hd_np)
    assert metal_calls["count"] == before + 1
    assert abs(v_3d_m - v_3d_c) < 1e-4
    assert abs(v_3d_m - v_3d_cpu) < 2e-2

    # 4. Per-token [B, H, T, D] and [1, T, D] c_rot (ct > 1) GPU fallback parity (full & capped)
    x_pt_np = x_big_np[:, :, :128, :]
    c_pt_np = rng.standard_normal((2, 4, 128, 256)).astype(np.float32)
    c_1td_np = rng.standard_normal((1, 128, 256)).astype(np.float32)
    x_pt_mx = mx.array(x_pt_np, dtype=mx.float32)
    before = metal_calls["count"]
    for c_cand_np in (c_pt_np, c_1td_np, c_1td_np[None, :, :, :]):
        c_cand_mx = mx.array(c_cand_np, dtype=mx.float32)
        for cap in (None, 64):
            ref_pt = compute_post_hadamard_range_ratio(x_pt_np, c_cand_np, max_gate_tokens=cap)
            v_pt = compute_post_hadamard_range_ratio(x_pt_mx, c_cand_mx, max_gate_tokens=cap, use_metal=True)
            assert abs(v_pt - ref_pt) < 1e-5
    assert metal_calls["count"] == before  # ct > 1 uses compiled fallback

    # 5. Mixed (mx.array, np.ndarray) including np.float64 & np.float16, plus mx.float64 inputs
    ref_mix = compute_post_hadamard_range_ratio(x_pt_np, c_hd_np, max_gate_tokens=None)
    assert abs(
        compute_post_hadamard_range_ratio(x_pt_mx, c_hd_np.astype(np.float64), max_gate_tokens=None) - ref_mix
    ) < 1e-5
    assert abs(
        compute_post_hadamard_range_ratio(x_pt_np.astype(np.float64), mx.array(c_hd_np, dtype=mx.float32), max_gate_tokens=None) - ref_mix
    ) < 1e-5
    ref_f16 = compute_post_hadamard_range_ratio(x_pt_np.astype(np.float16), c_hd_np.astype(np.float16), max_gate_tokens=None)
    assert abs(
        compute_post_hadamard_range_ratio(mx.array(x_pt_np, dtype=mx.float16), c_hd_np.astype(np.float16), max_gate_tokens=None) - ref_f16
    ) < 1e-4

    with mx.stream(mx.cpu):
        x_f64_mx = mx.array(x_pt_np.astype(np.float64), dtype=mx.float64)
        c_f64_mx = mx.array(c_hd_np.astype(np.float64), dtype=mx.float64)
        x_f64_ovf = mx.array(np.full((1, 2, 4, 256), 1e200, dtype=np.float64), dtype=mx.float64)
    assert abs(
        compute_post_hadamard_range_ratio(x_f64_mx, c_f64_mx, max_gate_tokens=None, use_metal=True) - ref_mix
    ) < 1e-5
    assert abs(
        compute_post_hadamard_range_ratio(x_f64_mx, c_f64_mx, max_gate_tokens=None, use_metal=False) - ref_mix
    ) < 1e-5
    admit_f64_ovf, eta_f64_ovf = should_admit_centered_kv(x_f64_ovf, mx.zeros((2, 256), dtype=mx.float32))
    assert admit_f64_ovf is False and eta_f64_ovf == 1.0


@_REQUIRES_METAL_GPU
def test_metal_mixed_negative_stride_numpy_dlpack_parity() -> None:
    """Live Metal GPU parity for mixed `(x_mx, c_neg)` / `(x_neg, c_mx)` negative-strided views & 0-D scalar rejection."""
    rng = np.random.default_rng(20261220)
    x_np = rng.standard_normal((2, 4, 64, 256)).astype(np.float32) * 0.75 + 1.0
    c_np = rng.standard_normal((4, 256)).astype(np.float32) * 1.1

    x_neg = x_np[:, :, ::-1, ::-1]
    x_f16_neg = x_np.astype(np.float16)[:, :, ::-1, ::-1]
    c_neg = c_np[::-1, ::-1]
    c_1d_neg = c_np[0, ::-1]
    for arr in (x_neg, x_f16_neg, c_neg, c_1d_neg):
        assert not arr.flags["C_CONTIGUOUS"] and any(s < 0 for s in arr.strides)

    ref_x_cneg = compute_post_hadamard_range_ratio(
        np.ascontiguousarray(x_np), np.ascontiguousarray(c_neg), max_gate_tokens=None
    )
    ref_xneg_c = compute_post_hadamard_range_ratio(
        np.ascontiguousarray(x_neg), np.ascontiguousarray(c_np), max_gate_tokens=None
    )
    ref_x_c1dneg = compute_post_hadamard_range_ratio(
        np.ascontiguousarray(x_np), np.ascontiguousarray(c_1d_neg), max_gate_tokens=None
    )
    ref_xf16neg_c = compute_post_hadamard_range_ratio(
        np.ascontiguousarray(x_f16_neg), np.ascontiguousarray(c_np.astype(np.float16)), max_gate_tokens=None
    )

    x_mx = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
    c_mx = mx.array(c_np, dtype=mx.float32)  # guard: allow-fp32
    c_mx_f16 = mx.array(c_np, dtype=mx.float16)

    for use_metal in (True, False):
        eta_xmx_cneg = compute_post_hadamard_range_ratio(x_mx, c_neg, max_gate_tokens=None, use_metal=use_metal)
        eta_xneg_cmx = compute_post_hadamard_range_ratio(x_neg, c_mx, max_gate_tokens=None, use_metal=use_metal)
        eta_xmx_c1d = compute_post_hadamard_range_ratio(x_mx, c_1d_neg, max_gate_tokens=None, use_metal=use_metal)
        eta_xf16_cmx = compute_post_hadamard_range_ratio(x_f16_neg, c_mx_f16, max_gate_tokens=None, use_metal=use_metal)
        assert abs(eta_xmx_cneg - ref_x_cneg) < 1e-5
        assert abs(eta_xneg_cmx - ref_xneg_c) < 1e-5
        assert abs(eta_xmx_c1d - ref_x_c1dneg) < 1e-5
        assert abs(eta_xf16_cmx - ref_xf16neg_c) < 1e-3

    with pytest.raises(ValueError, match="1 to 4 dimensions"):
        compute_post_hadamard_range_ratio(x_mx, np.float32(1.0), max_gate_tokens=None)


# ---------------------------------------------------------------------------
# 4. GPU Fail-Closed Guarantees (Zero NaN Swallowing!)
# ---------------------------------------------------------------------------


@_REQUIRES_METAL_GPU
def test_gpu_nan_inf_constant_empty_fail_closed_zero_nan_swallowing() -> None:
    """Verify NaN/Inf/overflow/constant/empty fail closed to `1.0` (`admit=False`) on BOTH Metal and compiled."""
    rng = np.random.default_rng(42)
    base_x = rng.standard_normal((2, 4, 64, 256)).astype(np.float32)
    base_c = rng.standard_normal((1, 4, 1, 256)).astype(np.float32)

    for mx_dt in (mx.bfloat16, mx.float16, mx.float32):
        # Single NaN at [0,0,0,0] (u0 lane 0) and arbitrary interior lane/token/head (must NOT be swallowed!)
        x_nan_first = base_x.copy()
        x_nan_first[0, 0, 0, 0] = np.nan
        x_nan_interior = base_x.copy()
        x_nan_interior[1, 3, 37, 199] = np.nan
        x_nan_t1 = base_x[:1, :, :1, :].copy()
        x_nan_t1[0, 2, 0, 129] = np.nan
        c_nan_interior = base_c.copy()
        c_nan_interior[0, 2, 0, 131] = np.nan
        x_pinf = base_x.copy()
        x_pinf[0, 1, 19, 73] = np.inf
        x_ninf = base_x.copy()
        x_ninf[1, 0, 63, 255] = -np.inf
        c_inf = base_c.copy()
        c_inf[0, 0, 0, 64] = -np.inf

        cases = [
            ("nan_x_0000", mx.array(x_nan_first, dtype=mx_dt), mx.array(base_c, dtype=mx_dt)),
            ("nan_x_interior", mx.array(x_nan_interior, dtype=mx_dt), mx.array(base_c, dtype=mx_dt)),
            ("nan_x_t1_inactive_sg", mx.array(x_nan_t1, dtype=mx_dt), mx.array(base_c, dtype=mx_dt)),
            ("nan_c_t1_inactive_sg", mx.array(base_x[:1, :, :1, :], dtype=mx_dt), mx.array(c_nan_interior, dtype=mx_dt)),
            ("nan_c_interior", mx.array(base_x, dtype=mx_dt), mx.array(c_nan_interior, dtype=mx_dt)),
            ("pos_inf_x", mx.array(x_pinf, dtype=mx_dt), mx.array(base_c, dtype=mx_dt)),
            ("neg_inf_x", mx.array(x_ninf, dtype=mx_dt), mx.array(base_c, dtype=mx_dt)),
            ("inf_c", mx.array(base_x, dtype=mx_dt), mx.array(c_inf, dtype=mx_dt)),
            ("zeros_0_over_0", mx.zeros((1, 4, 32, 256), dtype=mx_dt), mx.zeros((1, 4, 1, 256), dtype=mx_dt)),
            ("const_x", mx.full((1, 4, 32, 256), 5.0, dtype=mx_dt), mx.array(base_c, dtype=mx_dt)),
            ("empty_T0", mx.zeros((1, 4, 0, 256), dtype=mx_dt), mx.zeros((1, 4, 1, 256), dtype=mx_dt)),
            ("empty_B0", mx.zeros((0, 4, 16, 256), dtype=mx_dt), mx.zeros((1, 4, 1, 256), dtype=mx_dt)),
            ("empty_H0", mx.zeros((1, 0, 16, 256), dtype=mx_dt), mx.zeros((0, 256), dtype=mx_dt)),
        ]
        if mx_dt == mx.float16:
            # Finite fp16 inputs whose subtraction overflows fp16 to +Inf
            x_ovf = np.full((1, 2, 8, 256), 50000.0, dtype=np.float16) + np.arange(256, dtype=np.float16)
            c_ovf = np.full((1, 2, 1, 256), -50000.0, dtype=np.float16)
            cases.append(("fp16_sub_overflow", mx.array(x_ovf, dtype=mx.float16), mx.array(c_ovf, dtype=mx.float16)))
        else:
            # 1) +-1e20 su2/sc2 overflow: su = 2e20, su^2 = 4e40 -> +Inf
            x_su2 = np.where((np.arange(256) & 1) == 0, 1e20, -1e20).astype(np.float32)
            x_su2 = np.broadcast_to(x_su2, (1, 2, 8, 256)).copy()
            cases.append(("pm_1e20_su2_overflow", mx.array(x_su2, dtype=mx_dt), mx.zeros((1, 2, 1, 256), dtype=mx_dt)))

            # 2) bf16/fp32 +-2e38 subtraction overflow: finite u=+2e38, c=-2e38, T(u - c) -> +Inf
            x_sub_ovf = np.full((1, 2, 8, 256), 2e38, dtype=np.float32)
            x_sub_ovf[:, :, :, 0] = 1e38
            c_sub_ovf = np.full((1, 2, 1, 256), -2e38, dtype=np.float32)
            cases.append(("pm_2e38_sub_overflow", mx.array(x_sub_ovf, dtype=mx_dt), mx.array(c_sub_ovf, dtype=mx_dt)))

            # 3) Multi-group tn/td accumulator overflow: per-group su^2=1e38 (finite) -> 4 groups/tok = 4e38 -> +Inf
            x_acc_4g = np.where((np.arange(256) & 1) == 0, 5e18, -5e18).astype(np.float32)
            x_acc_4g = np.broadcast_to(x_acc_4g, (1, 2, 8, 256)).copy()
            cases.append(("acc_4g_overflow", mx.array(x_acc_4g, dtype=mx_dt), mx.zeros((1, 2, 1, 256), dtype=mx_dt)))

            # 4) Multi-token / multi-TG td accumulator overflow: su^2=4e36 (finite) * 512 groups -> 2e39 -> +Inf
            x_acc_mt = np.where((np.arange(256) & 1) == 0, 1e18, -1e18).astype(np.float32)
            x_acc_mt = np.broadcast_to(x_acc_mt, (1, 4, 128, 256)).copy()
            cases.append(("acc_multi_tok_tg_overflow", mx.array(x_acc_mt, dtype=mx_dt), mx.zeros((1, 4, 1, 256), dtype=mx_dt)))

        for cname, bx, bc in cases:
            for use_metal in (True, False):
                admit, eta = should_admit_centered_kv(bx, bc, use_metal=use_metal)
                admit_loose, eta_loose = should_admit_centered_kv(
                    bx, bc, threshold=2.0, use_metal=use_metal
                )
                assert eta == 1.0, f"{mx_dt} {cname} metal={use_metal}: got {eta}"
                assert admit is False, f"{mx_dt} {cname} metal={use_metal}: admitted!"
                assert eta_loose == 1.0 and admit_loose is False

    # Verify T_gate capping on GPU: NaN at t=1500 is outside leading T_gate=512, caught by max_gate_tokens=None
    x_long = rng.standard_normal((1, 4, 2048, 256)).astype(np.float32)
    x_long[0, 2, 1500, 12] = np.nan
    x_long_mx = mx.array(x_long, dtype=mx.bfloat16)
    c_mx = mx.array(base_c, dtype=mx.bfloat16)
    eta_capped = compute_post_hadamard_range_ratio(x_long_mx, c_mx, max_gate_tokens=512, use_metal=True)
    eta_capped_comp = compute_post_hadamard_range_ratio(x_long_mx, c_mx, max_gate_tokens=512, use_metal=False)
    assert math.isfinite(eta_capped) and abs(eta_capped - eta_capped_comp) < 1e-4
    admit_full, eta_full = should_admit_centered_kv(x_long_mx, c_mx, max_gate_tokens=None, use_metal=True)
    assert admit_full is False and eta_full == 1.0


# ---------------------------------------------------------------------------
# 5. Live `HadamardTransformBank` Linearity & Zero Extra FWHT Calls
# ---------------------------------------------------------------------------


@_REQUIRES_METAL_GPU
def test_live_hadamard_bank_linearity_and_zero_extra_fwht() -> None:
    """Verify exact RHT-64 linearity and zero extra FWHT calls with live `HadamardTransformBank`."""
    rng = np.random.default_rng(20261217)
    bank = kvq.get_hadamard_bank(256, seed=20261122, use_metal=True)

    x_np = rng.standard_normal((2, 4, 128, 256)).astype(np.float32) * 0.7
    c_np = rng.standard_normal((1, 4, 1, 256)).astype(np.float32) * 1.5
    x_mx = mx.array(x_np, dtype=mx.bfloat16)
    c_mx = mx.array(c_np, dtype=mx.bfloat16)

    lhs = bank.transform(x_mx - c_mx)
    x_rot = bank.transform(x_mx)
    c_rot = bank.transform(c_mx)
    mx.eval(lhs, x_rot, c_rot)

    xg_u = x_rot.reshape(2, 4, 128, 4, 64)
    xg_l = lhs.reshape(2, 4, 128, 4, 64)
    su = mx.max(xg_u, axis=-1).astype(mx.float32) - mx.min(xg_u, axis=-1).astype(mx.float32)
    sl = mx.max(xg_l, axis=-1).astype(mx.float32) - mx.min(xg_l, axis=-1).astype(mx.float32)
    eta_direct_fwht = float((mx.mean(sl * sl) / mx.mean(su * su)).item())

    calls = {"count": 0}
    orig_transform = bank.transform

    def _counting(*args: Any, **kwargs: Any) -> mx.array:
        calls["count"] += 1
        return orig_transform(*args, **kwargs)

    bank.transform = _counting  # type: ignore[method-assign]
    try:
        admit_m, eta_m = should_admit_centered_kv(x_rot, c_rot, max_gate_tokens=None, use_metal=True)
        admit_c, eta_c = should_admit_centered_kv(x_rot, c_rot, max_gate_tokens=None, use_metal=False)
    finally:
        bank.transform = orig_transform  # type: ignore[method-assign]

    assert calls["count"] == 0
    assert abs(eta_m - eta_c) < 1e-5
    assert abs(eta_m - eta_direct_fwht) < 5e-3
    assert admit_m is admit_c


# ---------------------------------------------------------------------------
# 6. Live MLX `mx.quantize(bits=4, group_size=64, mode="affine")` OOD Parity
# ---------------------------------------------------------------------------


@_REQUIRES_METAL_GPU
def test_live_mlx_mx_quantize_q4_g64_800_case_ood_parity() -> None:
    """Verify live MLX `mx.quantize(bits=4, group_size=64, mode='affine')` 800-case `0% FP / 0% FN`."""
    h64 = kvq.build_sylvester_hadamard(64).astype(np.float64)
    signs_rht = kvq.build_rademacher_signs(256, seed=20261122).astype(np.float64)
    bank = kvq.get_hadamard_bank(256, seed=20261122, use_metal=True)

    d = 256
    n_tokens = 512
    fams: list[str] = []
    xs_list: list[np.ndarray] = []
    cs_list: list[np.ndarray] = []

    rng_a = np.random.default_rng(202)
    for fam in (
        "in_domain_gaussian_mean",
        "ood_shifted_mean",
        "constant_dc_plus_noise",
        "heavy_tail_t3_outliers",
        "mixed_domain_chunk0_flip",
        "sparse_channel_outlier",
        "anti_correlated_ood_spike",
        "low_snr_near_boundary",
    ):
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
                x0 = rng_a.standard_normal((128, d)) + mu0[None, :]
                x1 = rng_a.standard_normal((n_tokens - 128, d)) + mu1[None, :]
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
            fams.append(fam)
            xs_list.append(x.astype(np.float32))
            cs_list.append(c.astype(np.float32))

    rng_b = np.random.default_rng(2026)
    for _ in range(200):
        mu = np.zeros(d)
        mu[:64] = rng_b.standard_normal(64) * rng_b.uniform(0.4, 0.9)
        mu[64:] = rng_b.standard_normal(d - 64) * 0.2
        x = rng_b.standard_normal((n_tokens, d)) * 0.5 + mu[None, :]
        alpha = float(np.linalg.norm(mu[:64])) * rng_b.uniform(0.65, 0.96)
        h_vec = h64[rng_b.integers(0, 64)] * signs_rht[:64]
        c = mu.copy()
        c[:64] = mu[:64] + alpha * h_vec * rng_b.choice([-1.0, 1.0])
        fams.append("hadamard_aligned_ood_200")
        xs_list.append(x.astype(np.float32))
        cs_list.append(c.astype(np.float32))

    for _ in range(200):
        mu_test = rng_b.standard_normal(d) * 0.25
        mu_cal = rng_b.standard_normal(d) * 0.25
        hot_t = rng_b.choice(d, size=4, replace=False)
        mu_test[hot_t] = rng_b.uniform(2.5, 6.0, size=4) * rng_b.choice([-1.0, 1.0], size=4)
        mu_cal[hot_t[:2]] = mu_test[hot_t[:2]] * rng_b.uniform(0.8, 1.2, size=2)
        hot_c = rng_b.choice(d, size=2, replace=False)
        mu_cal[hot_c] += rng_b.uniform(2.0, 5.5, size=2) * rng_b.choice([-1.0, 1.0], size=2)
        x = rng_b.standard_normal((n_tokens, d)) * 0.6 + mu_test[None, :]
        fams.append("sparse_sink_shift_ood_200")
        xs_list.append(x.astype(np.float32))
        cs_list.append(mu_cal.astype(np.float32))

    xs_np = np.stack(xs_list, axis=0)
    cs_np = np.stack(cs_list, axis=0)
    n_total = len(fams)
    assert n_total == 800

    r_q4_list: list[float] = []
    eta_l2_list: list[float] = []
    eta_rng_list: list[float] = []
    metal_spot_max_diff = 0.0

    batch_chunk = 40
    for start in range(0, n_total, batch_chunk):
        end = min(n_total, start + batch_chunk)
        x_mx = mx.array(xs_np[start:end], dtype=mx.bfloat16)
        c_mx = mx.array(cs_np[start:end, None, :], dtype=mx.bfloat16)

        x_rot = bank.transform(x_mx)
        c_rot = bank.transform(c_mx)
        x_rot_c = x_rot - c_rot

        wu, su, bu = mx.quantize(x_rot, group_size=64, bits=4, mode="affine")
        dqu = mx.dequantize(wu, su, bu, group_size=64, bits=4, mode="affine")
        wc, sc, bc = mx.quantize(x_rot_c, group_size=64, bits=4, mode="affine")
        dqc = mx.dequantize(wc, sc, bc, group_size=64, bits=4, mode="affine")

        xr_f = x_rot.astype(mx.float32)
        xrc_f = x_rot_c.astype(mx.float32)
        mse_u = mx.mean((dqu.astype(mx.float32) - xr_f) ** 2, axis=(1, 2))
        mse_c = mx.mean((dqc.astype(mx.float32) - xrc_f) ** 2, axis=(1, 2))
        r_q4_b = mse_c / mx.maximum(mse_u, mx.array(1e-30, dtype=mx.float32))  # guard: allow-fp32

        l2_u = mx.mean(mx.sum(xr_f * xr_f, axis=-1), axis=-1)
        l2_c = mx.mean(mx.sum(xrc_f * xrc_f, axis=-1), axis=-1)
        eta_l2_b = l2_c / mx.maximum(l2_u, mx.array(1e-30, dtype=mx.float32))  # guard: allow-fp32

        m_b, n_b, d_b = x_rot.shape
        xg = x_rot.reshape(m_b, n_b, d_b // 64, 64)
        xcg = x_rot_c.reshape(m_b, n_b, d_b // 64, 64)
        su_sq = (mx.max(xg, axis=-1).astype(mx.float32) - mx.min(xg, axis=-1).astype(mx.float32)) ** 2
        sc_sq = (mx.max(xcg, axis=-1).astype(mx.float32) - mx.min(xcg, axis=-1).astype(mx.float32)) ** 2
        eps_f = mx.array(1e-12, dtype=mx.float32)  # guard: allow-fp32
        one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
        num_b = mx.mean(sc_sq, axis=(1, 2))
        den_b = mx.mean(su_sq, axis=(1, 2))
        eta_rng_b = mx.where(den_b > eps_f, num_b / mx.maximum(den_b, eps_f), one_f)

        mx.eval(r_q4_b, eta_l2_b, eta_rng_b)  # guard: allow-eval
        r_q4_list.extend(r_q4_b.tolist())
        eta_l2_list.extend(eta_l2_b.tolist())
        eta_rng_vals = eta_rng_b.tolist()
        eta_rng_list.extend(eta_rng_vals)

        # Verify production Metal gate matches batched score on spot checks across every chunk
        admit_spot, eta_spot = should_admit_centered_kv(
            x_rot[0], c_rot[0], max_gate_tokens=None, use_metal=True
        )
        metal_spot_max_diff = max(metal_spot_max_diff, abs(eta_spot - float(eta_rng_vals[0])))
        assert admit_spot is (eta_spot < ETA_RANGE_DEFAULT_THRESHOLD)

    r_q4 = np.array(r_q4_list, dtype=np.float64)
    eta_l2 = np.array(eta_l2_list, dtype=np.float64)
    eta_rng = np.array(eta_rng_list, dtype=np.float64)

    assert metal_spot_max_diff < 1e-4

    admit_rng = eta_rng < ETA_RANGE_DEFAULT_THRESHOLD
    true_reg = r_q4 > 1.005
    true_win = r_q4 < 0.95
    assert int((admit_rng & true_reg).sum()) == 0
    assert int(((~admit_rng) & true_win).sum()) == 0
    assert float(np.max(r_q4[admit_rng])) < 1.0

    # L2 baseline still suffers heavy false-positive regressions
    admit_l2 = eta_l2 < ETA_RANGE_DEFAULT_THRESHOLD
    assert int((admit_l2 & true_reg).sum()) >= 150
    assert float(np.max(r_q4[admit_l2])) > 1.50
