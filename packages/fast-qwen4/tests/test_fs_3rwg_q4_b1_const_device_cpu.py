"""Pure-CPU MSL/spill-guard and guarded GPU B=1 <=4 KiB const_device tests for fast_qwen4._decode_kernels (fs-3rwg)."""

from __future__ import annotations

import math
import os
import re

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_qwen4 import _decode_kernels as q4d


FLAGGED_Q4_B1_KERNELS = (
    "hc_down_inject",
    "hc_up_mix",
    "moe_route",
    "moe_route_fp32",
    "qsa_prep",
)

ALL_Q4_B1_KERNELS = (
    "hc_norm",
    "hc_write_norm",
    "moe_write_norm",
    "moe_write_norm_fp32",
    "moe_route_fp32",
    "moe_write_norm_t_fp32",
    "moe_write_only_t_fp32",
    "hc_down_inject",
    "hc_up_mix",
    "gdn_rms_gate",
    "moe_route",
    "qsa_prep",
    "qsa_gate",
    "hc_read_t",
    "hc_write_norm_t",
    "moe_write_norm_t",
    "moe_write_only_t",
    "qsa_build_mask",
)


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal() -> bool:
    return (not _cpu_only_requested()) and mx.metal.is_available()


def test_q4_b1_decode_kernels_zero_hardcoded_const_device_in_body_cpu() -> None:
    """Verify none of the Qwen4 B=1 decode kernel bodies cast inputs to hardcoded `const device`."""
    bodies = {
        "moe_route_fp32": q4d._MOE_ROUTE_FP32,
        "hc_down_inject": q4d._HC_DOWN,
        "hc_up_mix": q4d._HC_UP,
        "moe_route": q4d._MOE_ROUTE,
        "qsa_prep": q4d._QSA_PREP,
    }
    for name, body in bodies.items():
        assert not re.search(r"\b(?:const\s+device|device\s+const)\b", body), (
            f"Hardcoded `const device` pointer/cast found in fast_qwen4._decode_kernels.{name}"
        )

    # Header must provide symmetric device + constant overloads for vector/byte casts
    for helper in ("_q4_as_bf4", "_q4_as_u8", "_q4_as_u8x4"):
        assert f"const device" in q4d._SIGMOID and helper in q4d._SIGMOID
        assert f"const constant" in q4d._SIGMOID and helper in q4d._SIGMOID
        assert q4d._SIGMOID.count(f"{helper}(const device ") >= 1
        assert q4d._SIGMOID.count(f"{helper}(const constant ") >= 1

    # qsa_prep must not unify distinct input pointers (`q_gate` vs `k_raw`, `q_scale` vs `k_scale`)
    # via ternary pointer expressions (mixed device/constant at B=1, t=1).
    assert "is_q ? q_scale : k_scale" not in q4d._QSA_PREP


def test_q4_b1_decode_kernels_spill_guard_zero_spill_and_const_device_cpu() -> None:
    """Pure-CPU Metal.framework Mach-O audit: 0 B stack spill & 0 const_device violations across all 18 kernels."""
    from fast_shared import spill_guard as sg  # noqa: PLC0415

    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        pytest.skip("Metal.framework CPU compiler unavailable on this host")

    from pathlib import Path  # noqa: PLC0415

    repo_root = Path(q4d.__file__).resolve().parents[3]
    ctx = sg._CollectorCtx(package="fast-qwen4", module="fast_qwen4._decode_kernels", repo_root=repo_root)
    sg._collect_fast_qwen4_decode_kernels(ctx)
    assert len(ctx.specs) >= len(ALL_Q4_B1_KERNELS)

    results = sg.audit_kernel_specs(ctx.specs, max_workers=6, host_info=host_info)
    by_label = {r.label: r for r in results}
    for kname in FLAGGED_Q4_B1_KERNELS:
        lbl = f"q4_b1_{kname}"
        assert lbl in by_label, f"Missing audited kernel {lbl}"
        res = by_label[lbl]
        assert res.status == "ok", f"{lbl} audit status={res.status}: {res.compile_error}"
        assert res.spill_bytes == 0, f"{lbl} spilled {res.spill_bytes} B"
        assert res.const_device_violation is False, f"{lbl} const_device failure: {res.const_device_error}"

    for res in results:
        assert res.status == "ok", f"{res.key} failed: {res.compile_error}"
        assert res.spill_bytes == 0, f"{res.key} spilled {res.spill_bytes} B"
        assert res.const_device_violation is False, f"{res.key} const_device failure: {res.const_device_error}"


def test_q4_b1_small_buffer_le_4kib_gpu_smoke_and_parity() -> None:
    """Execute all 5 fixed q4_b1_* kernels on Metal GPU with <= 4,096 B promoted constant buffers."""
    if not _has_metal():
        pytest.skip("Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)")

    rng = np.random.default_rng(20260401)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 1. moe_route & moe_route_fp32: x=[1, 2048] bf16 == 4096 B, sg_w=[1, 2048] bf16 == 4096 B
        x = mx.array(rng.standard_normal((1, 2048)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
        sg_w = mx.array(rng.standard_normal((1, 2048)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
        lg_bf = mx.array(rng.standard_normal((1, 256)).astype(np.float32), dtype=mx.bfloat16)
        lg_f32 = lg_bf.astype(mx.float32)  # guard: allow-fp32
        assert x.nbytes == 4096 and sg_w.nbytes == 4096 and lg_bf.nbytes == 512 and lg_f32.nbytes == 1024

        idx_bf, sc_bf, shg_bf = q4d.moe_route_b1(lg_bf, x, sg_w)
        idx_f32, sc_f32, shg_f32 = q4d.moe_route_fp32(lg_f32, x, sg_w)
        mx.eval(idx_bf, sc_bf, shg_bf, idx_f32, sc_f32, shg_f32)

        lg_np = np.asarray(lg_f32)[0]
        probs = np.exp(lg_np - np.max(lg_np))
        probs = probs / np.sum(probs)
        ref_top8 = np.argsort(-probs)[:8]
        assert set(np.asarray(idx_f32)[0].tolist()) == set(ref_top8.tolist())
        assert abs(float(np.sum(np.asarray(sc_f32)[0])) - 1.0) < 1e-5
        dot_ref = float(
            np.dot(np.asarray(x.astype(mx.float32))[0], np.asarray(sg_w.astype(mx.float32))[0])
        )
        ref_sg = 1.0 / (1.0 + math.exp(-dot_ref))
        assert abs(float(shg_f32[0, 0].item()) - ref_sg) < 1e-4
        assert abs(float(shg_bf[0, 0].item()) - ref_sg) < 2e-2

        # 2. qsa_prep: mixed device q_gate (16 KiB) + constant k_raw (1 KiB), scales (1 KiB), inv_freq (128 B), pos (4 B)
        q_gate = mx.array(rng.standard_normal((1, 1, 16 * 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        k_raw = mx.array(rng.standard_normal((1, 1, 2 * 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        q_scale = mx.array(rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        k_scale = mx.array(rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        inv_freq = mx.array(
            (1.0 / (10000.0 ** (np.arange(0, 64, 2) / 64.0))).astype(np.float32),
            dtype=mx.float32,  # guard: allow-fp32
        )
        pos_arr = mx.array([9], dtype=mx.int32)
        assert k_raw.nbytes == 1024 and q_scale.nbytes == 1024 and k_scale.nbytes == 1024
        qo, go, ko = q4d.qsa_prep_b1(q_gate, k_raw, q_scale, k_scale, inv_freq, pos_arr, 1e-6)
        mx.eval(qo, go, ko)
        assert qo.shape == (1, 16, 1, 256) and go.shape == (1, 1, 4096) and ko.shape == (1, 1, 2, 256)
        assert bool(mx.all(mx.isfinite(qo)).item()) and bool(mx.all(mx.isfinite(ko)).item())
        # Verify gate slice copied verbatim from second half of q_gate
        q_gate_2d = q_gate.reshape(16, 512)[:, 256:].reshape(1, 1, 4096)
        mx.eval(q_gate_2d)
        assert np.array_equal(np.asarray(go.astype(mx.float32)), np.asarray(q_gate_2d.astype(mx.float32)))

        # 3. hc_down_inject & hc_up_mix: low=[1, 1, 256] bf16 == 512 B <= 4096 B
        lin_down = nn.Linear(8192, 260, bias=False)
        lin_down.weight = mx.array(rng.standard_normal((260, 8192)).astype(np.float32) * 0.02, dtype=mx.bfloat16)
        q_down = nn.QuantizedLinear.from_linear(lin_down, group_size=64, bits=8, mode="affine")
        lin_up = nn.Linear(256, 8192, bias=False)
        lin_up.weight = mx.array(rng.standard_normal((8192, 256)).astype(np.float32) * 0.02, dtype=mx.bfloat16)
        q_up = nn.QuantizedLinear.from_linear(lin_up, group_size=64, bits=8, mode="affine")
        normed = mx.array(rng.standard_normal((1, 1, 4, 2048)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

        low, inject = q4d.run(
            "hc_down_inject",
            [normed, q_down.weight, q_down.scales, q_down.biases],
            [(1, 1, 256), (1, 1, 4)],
            (32, 260, 1),
            (32, 1, 1),
        )
        assert low.nbytes == 512
        mixed = q4d.run(
            "hc_up_mix",
            [normed, low, q_up.weight, q_up.scales, q_up.biases],
            [(1, 1, 2048)],
            (256, 64, 1),
            (256, 1, 1),
        )[0]
        mx.eval(low, inject, mixed)
        assert low.shape == (1, 1, 256) and inject.shape == (1, 1, 4) and mixed.shape == (1, 1, 2048)
        assert bool(mx.all(mx.isfinite(low)).item()) and bool(mx.all(mx.isfinite(mixed)).item())
    finally:
        mx.set_default_device(prev)
