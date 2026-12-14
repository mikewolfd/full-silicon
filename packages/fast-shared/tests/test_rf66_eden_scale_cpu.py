"""Pure-CPU unit tests for 0-byte, 0-ms EDEN / Hessian scale restoration (fs-rf66).

Covers E8-2b WC1_C, E8-3b, and L5-R3/R4/R5 scale restoration helpers and quantizer wiring:
  1. 100% bit-exact legacy parity for ``scale_restore="none"`` and ``beta=0.0``.
  2. Zero ``wc1_c`` / ``w3[15]`` sign/mode flips and zero ``-0.0`` (``0x8000``) FP16 artifacts
     across positive, negative, zero-norm, subnormal, and extreme outlier blocks.
  3. Row-23 uniform ALL-row scaling (NEVER exempting Row 0).
  4. Mandatory audit guards: SwiGLU variance-preserving cap (``<= 0.5-1.0``, never uncapped
     ``beta=2.0``), ``q_proj``/``k_proj`` skip, ``L5-R4``/``L5-R5`` auto-skip, and fail-closed
     validation.
  5. Quantitative ``var_ratio`` / ``h_var_ratio`` restoration toward ``1.0`` on realistic
     E8-2b WC1_C, E8-3b, and L5-R3 weights with 0 extra bytes, 0 ABI change, and pure-NumPy
     zero-MLX invariance on ``l5_lattice``.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import warnings

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import e8_lattice as e8
from fast_shared.e8_lattice import (
    E8_DIM,
    E8_GROUP_SIZE,
    E8_SCALE_RESTORE_H_MAX_MULT,
    E8_SCALE_RESTORE_H_MIN_MULT,
    E8_SCALE_RESTORE_MAX_MULT,
    VALID_E8_SCALE_RESTORE_MODES,
    dequantize_e8_np,
    quantize_e8_block,
    quantize_e8_layer_weights,
    rescale_e8_scales_sign_safe,
    resolve_e8_scale_restore_spec,
    restore_e8_scales,
)
from fast_shared.l5_lattice import (
    L5_DIM,
    L5_FUSED_WORDS_PER_G64,
    L5_SCALE_RESTORE_AUTO_BOX_BITS,
    L5_SCALE_RESTORE_H_MAX_MULT,
    L5_SCALE_RESTORE_H_MIN_MULT,
    L5_SCALE_RESTORE_MAX_MULT,
    VALID_L5_SCALE_RESTORE_MODES,
    dequantize_l5_fused_g64_np,
    dequantize_l5_np,
    extract_l5_dual_grid_modes,
    fwht32_np,
    fwht64_np,
    quantize_l5_block,
    quantize_l5_fused_g64_np,
    rescale_l5_fused_scales_safe,
    rescale_l5_scales_sign_safe,
    resolve_l5_scale_restore_spec,
    restore_l5_block_scales,
    restore_l5_fused_g64_scales,
    unpack_l5_fused_g64,
)
from fast_shared.weighted_cvp import compute_esg_permutation, validate_h_diag


@pytest.fixture(autouse=True)
def _force_mlx_cpu():
    """Keep the entire test module strictly pure-CPU (zero Metal/GPU dispatch)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _var_ratio(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    app64 = approx.astype(np.float64)
    return float(np.sum(app64 * app64) / max(float(np.sum(ref64 * ref64)), 1e-30))


def _h_var_ratio(ref: np.ndarray, approx: np.ndarray, h: np.ndarray) -> float:
    r2 = ref.astype(np.float64).reshape(-1, ref.shape[-1])
    a2 = approx.astype(np.float64).reshape(-1, approx.shape[-1])
    h64 = h.astype(np.float64)
    if h64.ndim == 1:
        ew = float(np.sum((r2 * r2) * h64[None, :]))
        eh = float(np.sum((a2 * a2) * h64[None, :]))
    else:
        ew = float(np.sum(r2 * (r2 @ h64)))
        eh = float(np.sum(a2 * (a2 @ h64)))
    return eh / max(ew, 1e-30)


def _make_full_rank_hessian(rng: np.random.Generator, k_dim: int) -> np.ndarray:
    x = rng.standard_normal((k_dim * 2, k_dim))
    # Inject anisotropic channel variances + cross-channel correlations (realistic transformer X^T X / N)
    scales = np.exp(rng.standard_normal(k_dim) * 0.7)
    x = x * scales[None, :]
    return ((x.T @ x) / float(x.shape[0])).astype(np.float64)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Zero-MLX Invariance on l5_lattice
# ---------------------------------------------------------------------------


def test_l5_scale_restore_does_not_import_mlx() -> None:
    """L5 scale restoration must remain 100% pure-NumPy with zero mlx import."""
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from fast_shared.l5_lattice import (\n"
        "    quantize_l5_block, quantize_l5_fused_g64_np,\n"
        "    restore_l5_block_scales, restore_l5_fused_g64_scales,\n"
        "    rescale_l5_fused_scales_safe,\n"
        ")\n"
        "rng = np.random.default_rng(42)\n"
        "w = (rng.standard_normal((8, 128)) * 0.05).astype(np.float32)\n"
        "h = np.exp(rng.standard_normal(128) * 0.8).astype(np.float32)\n"
        "qt = quantize_l5_block(w, box_bits=3, mode='fast', scale_restore='auto')\n"
        "qt_h = restore_l5_block_scales(w, qt, scale_restore='h_energy', h_diag=h)\n"
        "f = quantize_l5_fused_g64_np(w, box_bits=3, fwht_block=64, h_diag=h, scale_restore='auto')\n"
        "f2 = restore_l5_fused_g64_scales(w, f, box_bits=3, fwht_block=64, scale_restore='cos')\n"
        "f3 = rescale_l5_fused_scales_safe(f2, np.full((8, 2), 1.05), box_bits=3, dual_grid=False)\n"
        "f4_esg = quantize_l5_fused_g64_np(\n"
        "    w, box_bits=4, fwht_block=0, dual_grid=True, h_diag=h, use_esg=True, scale_restore='h_energy'\n"
        ")\n"
        "assert f3.shape == f.shape and qt_h.nbytes == qt.nbytes and f4_esg.shape == (8, 12)\n"
        "assert 'mlx' not in sys.modules, 'l5_lattice scale restoration imported mlx!'\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 2. 100% Bit-Exact Legacy Parity (scale_restore="none" and beta=0.0)
# ---------------------------------------------------------------------------


def test_e8_scale_restore_none_and_beta_zero_bit_exact() -> None:
    """Default, scale_restore='none', and beta=0.0 must be 100% bit-exact with legacy E8."""
    rng = np.random.default_rng(1001)
    w = (rng.standard_normal((2, 16, 128)) * 0.05).astype(np.float32)
    h_diag = np.exp(rng.standard_normal(128) * 0.9).astype(np.float32)

    for bits, cmode in ((2, "none"), (2, "wc1_c"), (3, "none")):
        c_def, s_def = quantize_e8_block(w, bits=bits, symmetric=True, compand_mode=cmode)
        c_none, s_none = quantize_e8_block(
            w, bits=bits, symmetric=True, compand_mode=cmode, scale_restore="none"
        )
        c_cos0, s_cos0 = quantize_e8_block(
            w,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            scale_restore="cos",
            scale_restore_beta=0.0,
        )
        c_eden0, s_eden0 = quantize_e8_block(
            w,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            scale_restore="eden",
            scale_restore_beta=0.0,
        )
        c_auto0, s_auto0 = quantize_e8_block(
            w,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            scale_restore="auto",
            scale_restore_beta=0.0,
        )
        mx.eval(c_def, s_def, c_none, s_none, c_cos0, s_cos0, c_eden0, s_eden0, c_auto0, s_auto0)
        for c_cmp, s_cmp in (
            (c_none, s_none),
            (c_cos0, s_cos0),
            (c_eden0, s_eden0),
            (c_auto0, s_auto0),
        ):
            np.testing.assert_array_equal(np.asarray(c_def), np.asarray(c_cmp))
            np.testing.assert_array_equal(
                np.asarray(s_def).view(np.uint16), np.asarray(s_cmp).view(np.uint16)
            )

    # E8-2b WC1_C with h_diag (wCVP) & E8 layer weights (FWHT64)
    c_w_def, s_w_def = quantize_e8_block(
        w, bits=2, symmetric=True, compand_mode="wc1_c", h_diag=h_diag, damp_ratio=0.01
    )
    c_w_h0, s_w_h0 = quantize_e8_block(
        w,
        bits=2,
        symmetric=True,
        compand_mode="wc1_c",
        h_diag=h_diag,
        damp_ratio=0.01,
        scale_restore="h_energy",
        scale_restore_beta=0.0,
    )
    c_w_a0, s_w_a0 = quantize_e8_block(
        w,
        bits=2,
        symmetric=True,
        compand_mode="wc1_c",
        h_diag=h_diag,
        damp_ratio=0.01,
        scale_restore="auto",
        scale_restore_beta=0.0,
    )
    mx.eval(c_w_def, s_w_def, c_w_h0, s_w_h0, c_w_a0, s_w_a0)
    for c_cmp, s_cmp in ((c_w_h0, s_w_h0), (c_w_a0, s_w_a0)):
        np.testing.assert_array_equal(np.asarray(c_w_def), np.asarray(c_cmp))
        np.testing.assert_array_equal(
            np.asarray(s_w_def).view(np.uint16), np.asarray(s_cmp).view(np.uint16)
        )

    for bits in (2, 3):
        c_l_def, s_l_def = quantize_e8_layer_weights(w, bits=bits, apply_fwht=True, symmetric=True)
        c_l_none, s_l_none = quantize_e8_layer_weights(
            w, bits=bits, apply_fwht=True, symmetric=True, scale_restore="none"
        )
        c_l_b0, s_l_b0 = quantize_e8_layer_weights(
            w, bits=bits, apply_fwht=True, symmetric=True, scale_restore="cos", scale_restore_beta=0.0
        )
        mx.eval(c_l_def, s_l_def, c_l_none, s_l_none, c_l_b0, s_l_b0)
        for c_cmp, s_cmp in ((c_l_none, s_l_none), (c_l_b0, s_l_b0)):
            np.testing.assert_array_equal(np.asarray(c_l_def), np.asarray(c_cmp))
            np.testing.assert_array_equal(
                np.asarray(s_l_def).view(np.uint16), np.asarray(s_cmp).view(np.uint16)
            )


def test_e8_3b_gpu_single_wiring_pure_cpu_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _quantize_e8_3b_gpu_single restores scales and updates E8QuantStats on CPU via mock."""
    rng = np.random.default_rng(1002)
    w_np = (rng.standard_normal((2, 8, 128)) * 0.06).astype(np.float32)
    w_mx = mx.array(w_np, dtype=mx.float32)
    h_diag = np.exp(rng.standard_normal(128) * 0.7).astype(np.float32)

    def _fake_enc_kernel():
        def _run(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            w_flat, _alphas, _params = inputs
            mx.eval(w_flat)
            c_shape, s_shape, st_shape = output_shapes
            w_3d = np.asarray(w_flat, dtype=np.float32).reshape(c_shape[0], c_shape[1], -1)
            codes_b, scales_b = quantize_e8_block(w_3d, bits=3, symmetric=True, compand_mode="none")
            mx.eval(codes_b, scales_b)
            deq = dequantize_e8_np(np.asarray(codes_b), np.asarray(scales_b), bits=3, symmetric=True)
            wg = w_3d.astype(np.float64).reshape(-1, E8_GROUP_SIZE)
            dg = deq.astype(np.float64).reshape(-1, E8_GROUP_SIZE)
            stats_np = np.stack([np.sum(wg * wg, axis=-1), np.sum((wg - dg) ** 2, axis=-1)], axis=-1)
            return codes_b, scales_b, mx.array(stats_np.astype(np.float32), dtype=mx.float32)

        return _run

    monkeypatch.setattr(e8, "_get_e8_enc_kernel", _fake_enc_kernel)

    c_base, s_base, st_base = e8._quantize_e8_3b_gpu_single(
        w_mx,
        apply_fwht=True,
        symmetric=True,
        alpha_grid=e8.DEFAULT_E8_ALPHA_GRID_3B,
        return_stats=True,
        scale_restore="none",
    )
    c_b0, s_b0, st_b0 = e8._quantize_e8_3b_gpu_single(
        w_mx,
        apply_fwht=True,
        symmetric=True,
        alpha_grid=e8.DEFAULT_E8_ALPHA_GRID_3B,
        return_stats=True,
        scale_restore="auto",
        scale_restore_beta=0.0,
    )
    c_rest, s_rest, st_rest = e8._quantize_e8_3b_gpu_single(
        w_mx,
        apply_fwht=True,
        symmetric=True,
        alpha_grid=e8.DEFAULT_E8_ALPHA_GRID_3B,
        return_stats=True,
        scale_restore="h_energy",
        restore_hessian=h_diag,
    )
    mx.eval(c_base, s_base, c_b0, s_b0, c_rest, s_rest)

    # Bit-exact parity for beta=0.0
    np.testing.assert_array_equal(np.asarray(c_base), np.asarray(c_b0))
    np.testing.assert_array_equal(np.asarray(s_base).view(np.uint16), np.asarray(s_b0).view(np.uint16))
    assert abs(st_base.sqnr_db - st_b0.sqnr_db) < 1e-6

    # Restored keeps codes 100% identical, 0 extra bytes, restores activation-space h_var_ratio -> 1.0
    np.testing.assert_array_equal(np.asarray(c_base), np.asarray(c_rest))
    assert s_rest.nbytes == s_base.nbytes
    deq_base_orig = fwht64_np(dequantize_e8_np(np.asarray(c_base), np.asarray(s_base), bits=3))
    deq_rest_orig = fwht64_np(dequantize_e8_np(np.asarray(c_rest), np.asarray(s_rest), bits=3))
    vr_base = _h_var_ratio(w_np, deq_base_orig, h_diag)
    vr_rest = _h_var_ratio(w_np, deq_rest_orig, h_diag)
    assert abs(vr_rest - 1.0) < abs(vr_base - 1.0)
    assert abs(vr_rest - 1.0) < 0.015

    # Stats SQNR matches restored dequantized weights in FWHT domain
    w_rot = fwht64_np(w_np)
    deq_rest_dom = dequantize_e8_np(np.asarray(c_rest), np.asarray(s_rest), bits=3)
    manual_sqnr = 10.0 * np.log10(
        float(np.sum(w_rot.astype(np.float64) ** 2))
        / max(float(np.sum((w_rot.astype(np.float64) - deq_rest_dom.astype(np.float64)) ** 2)), 1e-30)
    )
    assert abs(st_rest.sqnr_db - manual_sqnr) < 1e-4


def test_l5_scale_restore_none_and_beta_zero_bit_exact() -> None:
    """Default, scale_restore='none', and beta=0.0 must be 100% bit-exact with legacy L5."""
    rng = np.random.default_rng(1003)
    w = (rng.standard_normal((8, 128)) * 0.05).astype(np.float32)
    h_diag = np.exp(rng.standard_normal(128) * 0.8).astype(np.float32)

    # quantize_l5_block
    for r in (3, 4):
        for fb in (0, 64):
            qt_def = quantize_l5_block(w, box_bits=r, fwht_block=fb, mode="fast")
            qt_none = quantize_l5_block(w, box_bits=r, fwht_block=fb, mode="fast", scale_restore="none")
            qt_cos0 = quantize_l5_block(
                w, box_bits=r, fwht_block=fb, mode="fast", scale_restore="cos", scale_restore_beta=0.0
            )
            qt_auto0 = quantize_l5_block(
                w,
                box_bits=r,
                fwht_block=fb,
                mode="fast",
                h_diag=h_diag,
                scale_restore="auto",
                scale_restore_beta=0.0,
            )
            for qt_cmp in (qt_none, qt_cos0, qt_auto0):
                np.testing.assert_array_equal(qt_def.codes, qt_cmp.codes)
                np.testing.assert_array_equal(
                    qt_def.scales.view(np.uint16), qt_cmp.scales.view(np.uint16)
                )

    # quantize_l5_fused_g64_np (R3 subgain + FWHT64, R4 dual_grid, R4 wCVP + dual_grid)
    f3_def = quantize_l5_fused_g64_np(w, box_bits=3, fwht_block=64, use_subgain=True)
    f3_none = quantize_l5_fused_g64_np(w, box_bits=3, fwht_block=64, use_subgain=True, scale_restore="none")
    f3_b0 = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=64, use_subgain=True, scale_restore="cos", scale_restore_beta=0.0
    )
    f3_a0 = quantize_l5_fused_g64_np(
        w,
        box_bits=3,
        fwht_block=64,
        use_subgain=True,
        h_diag=h_diag,
        scale_restore="auto",
        scale_restore_beta=0.0,
    )
    for f_cmp in (f3_none, f3_b0, f3_a0):
        np.testing.assert_array_equal(f3_def, f_cmp)

    f4_def = quantize_l5_fused_g64_np(w, box_bits=4, fwht_block=0, use_subgain=True, dual_grid=True)
    f4_b0 = quantize_l5_fused_g64_np(
        w, box_bits=4, fwht_block=0, use_subgain=True, dual_grid=True, scale_restore="cos", scale_restore_beta=0.0
    )
    np.testing.assert_array_equal(f4_def, f4_b0)

    f4_w_def = quantize_l5_fused_g64_np(
        w, box_bits=4, fwht_block=0, use_subgain=True, dual_grid=True, h_diag=h_diag, damp_ratio=0.01
    )
    f4_w_h0 = quantize_l5_fused_g64_np(
        w,
        box_bits=4,
        fwht_block=0,
        use_subgain=True,
        dual_grid=True,
        h_diag=h_diag,
        damp_ratio=0.01,
        scale_restore="h_energy",
        scale_restore_beta=0.0,
    )
    np.testing.assert_array_equal(f4_w_def, f4_w_h0)


# ---------------------------------------------------------------------------
# 3. Sign-Bit / w3[15] Invariance & Zero -0.0 (0x8000) Stress Tests
# ---------------------------------------------------------------------------


def test_rescale_sign_safe_edge_bit_patterns() -> None:
    """Zero sign flips, zero -0.0 (0x8000), zero Inf/NaN across extreme FP16 bit patterns."""
    raw_u16 = np.array(
        [
            0x0000,  # +0.0
            0x8000,  # -0.0 (must sanitize -> +0.0, NEVER emit 0x8000!)
            0x0001,  # +min subnormal
            0x8001,  # -min subnormal
            0x0400,  # +min normal (2^-14)
            0x8400,  # -min normal (-2^-14)
            0x3C00,  # +1.0
            0xBC00,  # -1.0
            0x7BFF,  # +65504.0 (max finite FP16)
            0xFBFF,  # -65504.0 (min finite FP16)
        ],
        dtype=np.uint16,
    )
    scales = raw_u16.view(np.float16)
    is_nonzero = (raw_u16 & np.uint16(0x7FFF)) != np.uint16(0)

    for fn in (rescale_e8_scales_sign_safe, rescale_l5_scales_sign_safe):
        for mult_val in (0.001, 0.5, 1.0, 1.08, 2.5, 100.0):
            mult = np.full(scales.shape, mult_val, dtype=np.float64)
            out = fn(scales, mult)
            assert out.dtype == np.float16
            assert out.shape == scales.shape
            assert out.nbytes == scales.nbytes
            out_u16 = out.view(np.uint16)

            # ZERO -0.0 (0x8000) EVER!
            assert int(np.sum(out_u16 == np.uint16(0x8000))) == 0
            # Exact zeros map to +0.0 (0x0000)
            assert np.all(out_u16[~is_nonzero] == np.uint16(0x0000))
            # ZERO sign-bit flips on all non-zero scales, and NEVER underflow to 0
            assert np.all((out_u16[is_nonzero] & np.uint16(0x8000)) == (raw_u16[is_nonzero] & np.uint16(0x8000)))
            assert np.all((out_u16[is_nonzero] & np.uint16(0x7FFF)) >= np.uint16(1))
            # ZERO NaN / Inf (clipped to +-65504.0)
            assert bool(np.all(np.isfinite(out)))
            # Exact identity at mult=1.0 on all non-zero scales
            if mult_val == 1.0:
                np.testing.assert_array_equal(out_u16[is_nonzero], raw_u16[is_nonzero])


def test_e8_wc1_c_sign_bits_and_zero_neg_zero_end_to_end() -> None:
    """E8-2b WC1_C restoration preserves every sign bit verbatim across zero, neg, and outlier blocks."""
    rng = np.random.default_rng(2002)
    w = (rng.standard_normal((2, 24, 256)) * 0.04).astype(np.float32)
    # Mix pathological blocks: zero row, zero group, tiny subnormal group, extreme outlier group
    w[0, 3, :] = 0.0
    w[1, 5, 64:128] = 0.0
    w[0, 7, :64] *= 1e-4
    w[1, 9, 128:192] *= 250.0
    h_diag = np.exp(rng.standard_normal(256) * 1.1).astype(np.float32)

    c_base, s_base = quantize_e8_block(w, bits=2, symmetric=True, compand_mode="wc1_c")
    mx.eval(c_base, s_base)
    s0_u16 = np.asarray(s_base, dtype=np.float16).view(np.uint16)
    nz0 = (s0_u16 & np.uint16(0x7FFF)) != np.uint16(0)
    neg_frac = float(np.mean((s0_u16[nz0] & np.uint16(0x8000)) != 0))
    assert 0.30 < neg_frac < 0.70, f"Expected both + and - WC1_C scales, got neg_frac={neg_frac:.3f}"

    for mode, hess in (
        ("cos", None),
        ("eden", None),
        ("auto", None),
        ("h_energy", h_diag),
        ("h_xcov", h_diag),
        ("h_xcov_energy", h_diag),
        ("h_eden", h_diag),
    ):
        c_r, s_r = quantize_e8_block(
            w,
            bits=2,
            symmetric=True,
            compand_mode="wc1_c",
            scale_restore=mode,
            restore_hessian=hess,
        )
        mx.eval(c_r, s_r)
        assert c_r.nbytes == c_base.nbytes
        assert s_r.nbytes == s_base.nbytes
        np.testing.assert_array_equal(np.asarray(c_base), np.asarray(c_r))
        sr_u16 = np.asarray(s_r, dtype=np.float16).view(np.uint16)
        assert int(np.sum(sr_u16 == np.uint16(0x8000))) == 0
        assert np.all((sr_u16[nz0] & np.uint16(0x8000)) == (s0_u16[nz0] & np.uint16(0x8000)))
        assert np.all(sr_u16[~nz0] == np.uint16(0x0000))
        assert bool(np.all(np.isfinite(np.asarray(s_r, dtype=np.float16))))


def test_l5_dual_grid_w3_bit15_and_metadata_preserved_verbatim() -> None:
    """L5-R4 dual_grid=True & L5-R3 restoration preserve w3[15], m0, m1, subgain_q, and codes 100%."""
    rng = np.random.default_rng(2003)
    w = (rng.standard_normal((16, 256)) * 0.05).astype(np.float32)
    w[2, :] = 0.0
    w[4, 64:128] = 0.0
    w[6, 128:192] *= 150.0
    h_diag = np.exp(rng.standard_normal(256) * 0.9).astype(np.float32)

    # 1. L5-R4 dual_grid=True (explicit opt-in cos & h_energy)
    for use_sg in (True, False):
        f_base = quantize_l5_fused_g64_np(
            w, box_bits=4, fwht_block=0, use_subgain=use_sg, dual_grid=True
        )
        modes_base = extract_l5_dual_grid_modes(f_base, box_bits=4)
        assert 0 < int(np.sum(modes_base == 1)) < modes_base.size, "Expected both dual_grid modes 0 and 1"

        _, z0, h0, m0, a0, _, q0 = unpack_l5_fused_g64(f_base, box_bits=4, dual_grid=True)
        for mode, hess in (("cos", None), ("h_energy", h_diag)):
            f_rest = quantize_l5_fused_g64_np(
                w,
                box_bits=4,
                fwht_block=0,
                use_subgain=use_sg,
                dual_grid=True,
                scale_restore=mode,
                restore_hessian=hess,
            )
            assert f_rest.shape == f_base.shape and f_rest.nbytes == f_base.nbytes
            modes_rest = extract_l5_dual_grid_modes(f_rest, box_bits=4)
            np.testing.assert_array_equal(modes_base, modes_rest)

            wpg = L5_FUSED_WORDS_PER_G64[4]
            wb = f_base.reshape(16, 4, wpg)
            wr = f_rest.reshape(16, 4, wpg)
            # Words 0, 1, 2, 4, 5 untouched
            for wi in (0, 1, 2, 4, 5):
                np.testing.assert_array_equal(wb[..., wi], wr[..., wi])
            # Upper 17 bits of w3 (w3[15] mode + w3[16..31] m0, m1, subgain_q) untouched
            np.testing.assert_array_equal(
                wb[..., 3] & np.uint32(0xFFFF8000),
                wr[..., 3] & np.uint32(0xFFFF8000),
            )
            _, zr, hr, mr, ar, sc_r, qr = unpack_l5_fused_g64(f_rest, box_bits=4, dual_grid=True)
            np.testing.assert_array_equal(z0, zr)
            np.testing.assert_array_equal(h0, hr)
            np.testing.assert_array_equal(m0, mr)
            np.testing.assert_array_equal(a0, ar)
            np.testing.assert_array_equal(q0, qr)
            assert int(np.sum(sc_r.view(np.uint16) == np.uint16(0x8000))) == 0
            assert bool(np.all(np.isfinite(sc_r)))

    # 2. L5-R3 dual_grid=False with subgain=True
    f3_base = quantize_l5_fused_g64_np(w, box_bits=3, fwht_block=64, use_subgain=True)
    f3_rest = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=64, use_subgain=True, h_diag=h_diag, scale_restore="auto"
    )
    assert f3_rest.nbytes == f3_base.nbytes
    wpg3 = L5_FUSED_WORDS_PER_G64[3]
    wb3 = f3_base.reshape(16, 4, wpg3)
    wr3 = f3_rest.reshape(16, 4, wpg3)
    for wi in (0, 1, 2):
        np.testing.assert_array_equal(wb3[..., wi], wr3[..., wi])
    np.testing.assert_array_equal(
        wb3[..., 3] & np.uint32(0xFFFF0000), wr3[..., 3] & np.uint32(0xFFFF0000)
    )
    sc3_u16 = (wr3[..., 3] & np.uint32(0xFFFF)).astype(np.uint16)
    assert int(np.sum(sc3_u16 == np.uint16(0x8000))) == 0


# ---------------------------------------------------------------------------
# 4. Uniform Row-0 Inclusion (Row 23 Audit Guard — NEVER Exempt Row 0!)
# ---------------------------------------------------------------------------


def test_uniform_row0_inclusion_e8_and_l5() -> None:
    """Row 0 MUST be scaled uniformly identically to every other row (Row 23 audit guard)."""
    rng = np.random.default_rng(3003)
    w_base = (rng.standard_normal((1, 12, 256)) * 0.05).astype(np.float32)
    # Set Row 0 identical to Row 1 so any Row-0 exemption causes immediate bit mismatch!
    w_base[0, 0, :] = w_base[0, 1, :]
    h_diag = np.exp(rng.standard_normal(256) * 1.0).astype(np.float32)

    # E8-2b WC1_C (zero-data cos & Hessian h_energy / h_eden)
    for mode, hess in (("cos", None), ("h_energy", h_diag), ("h_eden", h_diag)):
        c0, s0 = quantize_e8_block(w_base, bits=2, symmetric=True, compand_mode="wc1_c")
        cr, sr = quantize_e8_block(
            w_base,
            bits=2,
            symmetric=True,
            compand_mode="wc1_c",
            scale_restore=mode,
            restore_hessian=hess,
        )
        mx.eval(c0, s0, cr, sr)
        s0_u = np.asarray(s0).view(np.uint16)
        sr_u = np.asarray(sr).view(np.uint16)
        # Row 0 MUST actually change and MUST match Row 1 bit-for-bit!
        assert not np.array_equal(s0_u[0, 0], sr_u[0, 0]), f"Row 0 was wrongly exempted in E8 mode={mode}!"
        np.testing.assert_array_equal(sr_u[0, 0], sr_u[0, 1])

    # E8-3b
    c30, s30 = quantize_e8_block(w_base, bits=3, symmetric=True)
    c3r, s3r = quantize_e8_block(
        w_base, bits=3, symmetric=True, scale_restore="h_energy", restore_hessian=h_diag
    )
    mx.eval(c30, s30, c3r, s3r)
    assert not np.array_equal(np.asarray(s30).view(np.uint16)[0, 0], np.asarray(s3r).view(np.uint16)[0, 0])
    np.testing.assert_array_equal(np.asarray(s3r).view(np.uint16)[0, 0], np.asarray(s3r).view(np.uint16)[0, 1])

    # L5-R3 (both quantize_l5_block and quantize_l5_fused_g64_np)
    w2d = w_base[0]
    for mode, hess in (("cos", None), ("h_energy", h_diag), ("h_xcov_energy", h_diag)):
        qt0 = quantize_l5_block(w2d, box_bits=3, mode="fast")
        qtr = quantize_l5_block(
            w2d, box_bits=3, mode="fast", scale_restore=mode, restore_hessian=hess
        )
        assert not np.array_equal(qt0.scales.view(np.uint16)[0], qtr.scales.view(np.uint16)[0])
        np.testing.assert_array_equal(qtr.scales.view(np.uint16)[0], qtr.scales.view(np.uint16)[1])

        f0 = quantize_l5_fused_g64_np(w2d, box_bits=3, fwht_block=64, use_subgain=True)
        fr = quantize_l5_fused_g64_np(
            w2d, box_bits=3, fwht_block=64, use_subgain=True, scale_restore=mode, restore_hessian=hess
        )
        assert not np.array_equal(f0[0], fr[0])
        np.testing.assert_array_equal(fr[0], fr[1])


# ---------------------------------------------------------------------------
# 5. Mandatory Guards: SwiGLU Cap, q/k_proj Skip, L5-R4/R5 Auto-Skip, Fail-Closed
# ---------------------------------------------------------------------------


def test_projection_guards_swiglu_cap_qk_skip_and_l5_r4_r5_auto_skip() -> None:
    """Verify exact spec resolution & end-to-end guard enforcement across E8 and L5."""
    assert VALID_E8_SCALE_RESTORE_MODES == VALID_L5_SCALE_RESTORE_MODES
    assert L5_SCALE_RESTORE_AUTO_BOX_BITS == (3,)

    # 1. q_proj / k_proj skip (both E8 and L5)
    for qk_name in ("q_proj", "k_proj", "L15.self_attn.q_proj", "model.layers.3.self_attn.k_proj"):
        assert resolve_e8_scale_restore_spec(bits=2, scale_restore="auto", proj_name=qk_name) == ("none", 0.0)
        assert resolve_e8_scale_restore_spec(
            bits=2, scale_restore="h_energy", proj_name=qk_name, has_hessian=True
        ) == ("none", 0.0)
        assert resolve_l5_scale_restore_spec(box_bits=3, scale_restore="auto", proj_name=qk_name) == ("none", 0.0)
        assert resolve_l5_scale_restore_spec(
            box_bits=3, scale_restore="h_energy", proj_name=qk_name, has_hessian=True
        ) == ("none", 0.0)
    assert resolve_e8_scale_restore_spec(bits=2, scale_restore="eden", proj_kind="qk") == ("none", 0.0)
    assert resolve_l5_scale_restore_spec(box_bits=3, scale_restore="eden", proj_kind="q_proj") == ("none", 0.0)

    # Non-QK attention & linear_attn.qkv are NOT skipped and NOT misclassified as MLP SwiGLU
    for non_sw_name in (
        "L00.linear_attn.qkv",
        "L15.self_attn.v_proj",
        "L15.self_attn.o_proj",
        "L15.self_attn.gate_proj",
        "L00.mlp.down_proj",
    ):
        assert resolve_e8_scale_restore_spec(bits=3, scale_restore="eden", proj_name=non_sw_name) == ("eden", 2.0)
        assert resolve_e8_scale_restore_spec(
            bits=2, scale_restore="h_energy", proj_name=non_sw_name, has_hessian=True
        ) == ("h_energy", 1.0)

    # 2. SwiGLU variance-preserving cap (NEVER uncapped beta=2.0 on SwiGLU!)
    for sw_name in (
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "L00.mlp.gate_proj",
        "L00.mlp.up_proj",
        "layers.0.mlp.switch_mlp.gate_up_proj",
    ):
        # Zero-data EDEN (beta=2.0) MUST clamp to <= 1.0 on SwiGLU!
        assert resolve_e8_scale_restore_spec(bits=3, scale_restore="eden", proj_name=sw_name) == ("eden", 1.0)
        assert resolve_e8_scale_restore_spec(
            bits=2, scale_restore="cos", scale_restore_beta=2.0, proj_name=sw_name
        ) == ("cos", 1.0)
        assert resolve_e8_scale_restore_spec(
            bits=2, scale_restore="eden", proj_name=sw_name, swiglu_beta_cap=0.5
        ) == ("eden", 0.5)
        # Hessian energy & EDEN default SwiGLU cap is 0.5 (C_h_energy_lam1.0_sw0.5 / C_h_eden_sw0.5)
        assert resolve_e8_scale_restore_spec(
            bits=2, scale_restore="h_energy", proj_name=sw_name, has_hessian=True
        ) == ("h_energy", 0.5)
        assert resolve_e8_scale_restore_spec(
            bits=2, scale_restore="h_eden", proj_name=sw_name, has_hessian=True
        ) == ("h_eden", 0.5)
        assert resolve_l5_scale_restore_spec(
            box_bits=3, scale_restore="eden", proj_name=sw_name
        ) == ("eden", 1.0)
        assert resolve_l5_scale_restore_spec(
            box_bits=3, scale_restore="h_energy", proj_name=sw_name, has_hessian=True
        ) == ("h_energy", 0.5)

    # Fail-closed if someone attempts to raise swiglu_beta_cap > 1.0
    for bad_cap in (1.01, 2.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="swiglu_beta_cap"):
            resolve_e8_scale_restore_spec(bits=2, scale_restore="eden", swiglu_beta_cap=bad_cap)
        with pytest.raises(ValueError, match="swiglu_beta_cap"):
            resolve_l5_scale_restore_spec(box_bits=3, scale_restore="eden", swiglu_beta_cap=bad_cap)

    # 3. L5-R4 (KILL) & L5-R5 (audit vacuous) MUST auto-skip in scale_restore="auto"!
    for r_skip in (4, 5):
        assert resolve_l5_scale_restore_spec(box_bits=r_skip, scale_restore="auto", has_hessian=False) == ("none", 0.0)
        assert resolve_l5_scale_restore_spec(box_bits=r_skip, scale_restore="auto", has_hessian=True) == ("none", 0.0)
    # While L5-R3 auto-enables exact receipt.json winning recipes
    assert resolve_l5_scale_restore_spec(box_bits=3, scale_restore="auto", has_hessian=False) == ("cos", 0.5)
    assert resolve_l5_scale_restore_spec(box_bits=3, scale_restore="auto", has_hessian=True) == ("h_xcov_energy", 0.5)

    # E8 auto-enables exact receipt.json winning recipes
    assert resolve_e8_scale_restore_spec(bits=2, scale_restore="auto", has_hessian=False) == ("cos", 1.0)
    assert resolve_e8_scale_restore_spec(bits=3, scale_restore="auto", has_hessian=False) == ("eden", 2.0)
    assert resolve_e8_scale_restore_spec(
        bits=3, scale_restore="auto", has_hessian=False, proj_kind="swiglu"
    ) == ("eden", 1.0)
    assert resolve_e8_scale_restore_spec(bits=2, scale_restore="auto", has_hessian=True) == ("h_energy", 1.0)
    assert resolve_e8_scale_restore_spec(
        bits=2, scale_restore="auto", has_hessian=True, proj_name="mlp.gate_proj"
    ) == ("h_energy", 0.5)

    # 4. End-to-end verification of q_proj skip, L5-R4/R5 auto-skip, and SwiGLU cap effect
    rng = np.random.default_rng(4004)
    w_e8 = (rng.standard_normal((1, 12, 128)) * 0.05).astype(np.float32)
    w_l5 = w_e8[0]
    h_diag = np.exp(rng.standard_normal(128) * 0.8).astype(np.float32)

    # E8 q_proj skipped bit-exact
    c_b, s_b = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="wc1_c")
    c_q, s_q = quantize_e8_block(
        w_e8, bits=2, symmetric=True, compand_mode="wc1_c", scale_restore="auto", proj_name="L03.self_attn.q_proj"
    )
    mx.eval(c_b, s_b, c_q, s_q)
    np.testing.assert_array_equal(np.asarray(s_b).view(np.uint16), np.asarray(s_q).view(np.uint16))

    # E8 SwiGLU gate_proj gets strictly smaller scales than uncapped down_proj under scale_restore="eden"
    _, s_dn = quantize_e8_block(
        w_e8, bits=3, symmetric=True, scale_restore="eden", proj_name="L03.mlp.down_proj"
    )
    _, s_sw = quantize_e8_block(
        w_e8, bits=3, symmetric=True, scale_restore="eden", proj_name="L03.mlp.gate_proj"
    )
    _, s_sw_ref = quantize_e8_block(
        w_e8, bits=3, symmetric=True, scale_restore="cos", scale_restore_beta=1.0
    )
    mx.eval(s_dn, s_sw, s_sw_ref)
    np.testing.assert_array_equal(np.asarray(s_sw).view(np.uint16), np.asarray(s_sw_ref).view(np.uint16))
    assert float(np.mean(np.abs(np.asarray(s_sw, dtype=np.float32)))) < float(
        np.mean(np.abs(np.asarray(s_dn, dtype=np.float32)))
    )

    # L5-R4 and L5-R5 auto-skip bit-exact (both quantize_l5_block and quantize_l5_fused_g64_np)
    for r_skip in (4, 5):
        qt_base = quantize_l5_block(w_l5, box_bits=r_skip, mode="fast")
        qt_auto = quantize_l5_block(
            w_l5, box_bits=r_skip, mode="fast", h_diag=h_diag, scale_restore="auto"
        )
        np.testing.assert_array_equal(qt_base.codes, qt_auto.codes)
        np.testing.assert_array_equal(qt_base.scales.view(np.uint16), qt_auto.scales.view(np.uint16))

        f_base = quantize_l5_fused_g64_np(
            w_l5, box_bits=r_skip, fwht_block=0, dual_grid=True, h_diag=h_diag, damp_ratio=0.01
        )
        f_auto = quantize_l5_fused_g64_np(
            w_l5,
            box_bits=r_skip,
            fwht_block=0,
            dual_grid=True,
            h_diag=h_diag,
            damp_ratio=0.01,
            scale_restore="auto",
        )
        np.testing.assert_array_equal(f_base, f_auto)

    # L5-R3 q_proj skip bit-exact
    f3_base = quantize_l5_fused_g64_np(w_l5, box_bits=3, fwht_block=64, use_subgain=True)
    f3_qk = quantize_l5_fused_g64_np(
        w_l5,
        box_bits=3,
        fwht_block=64,
        use_subgain=True,
        h_diag=h_diag,
        scale_restore="auto",
        proj_name="L07.self_attn.k_proj",
    )
    np.testing.assert_array_equal(f3_base, f3_qk)


def test_fail_closed_validation_errors() -> None:
    """Invalid modes, missing Hessians, bad shapes/values, and legacy R3 wCVP guard fail closed."""
    rng = np.random.default_rng(5005)
    w_e8 = (rng.standard_normal((1, 4, 128)) * 0.05).astype(np.float32)
    w_l5 = w_e8[0]
    h_good = np.ones((128,), dtype=np.float32)

    with pytest.raises(ValueError, match="scale_restore"):
        quantize_e8_block(w_e8, bits=2, scale_restore="bogus")
    with pytest.raises(ValueError, match="scale_restore"):
        quantize_l5_block(w_l5, box_bits=3, scale_restore="bogus")
    with pytest.raises(ValueError, match="scale_restore_beta"):
        quantize_e8_block(w_e8, bits=2, scale_restore="cos", scale_restore_beta=-0.5)
    with pytest.raises(ValueError, match="requires h_diag or restore_hessian"):
        quantize_e8_block(w_e8, bits=2, scale_restore="h_energy")
    with pytest.raises(ValueError, match="requires h_diag or restore_hessian"):
        quantize_l5_fused_g64_np(w_l5, box_bits=3, scale_restore="h_eden")
    with pytest.raises(ValueError, match="non-negative"):
        quantize_e8_block(w_e8, bits=2, scale_restore="h_energy", restore_hessian=-h_good)
    with pytest.raises(ValueError, match="length K=128"):
        quantize_l5_block(w_l5, box_bits=3, scale_restore="h_energy", h_diag=np.ones((64,), dtype=np.float32))
    with pytest.raises(ValueError, match="box_bits"):
        # Legacy guard preserved: h_diag on L5-R3 without Hessian scale_restore MUST still raise!
        quantize_l5_fused_g64_np(w_l5, box_bits=3, fwht_block=0, h_diag=h_good)
    with pytest.raises(ValueError, match="strictly positive"):
        rescale_e8_scales_sign_safe(np.ones((2, 2), dtype=np.float16), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="strictly positive"):
        rescale_l5_fused_scales_safe(
            np.zeros((2, 8), dtype=np.uint32), np.full((2, 2), -1.0), box_bits=3, dual_grid=False
        )


# ---------------------------------------------------------------------------
# 6. Quantitative Variance Restoration Toward 1.0 Across All Promoted Arms
# ---------------------------------------------------------------------------


def test_e8_2b_wc1c_var_ratio_restoration_zero_data_and_hessian() -> None:
    """E8-2b WC1_C zero-data & Hessian restoration strictly restore var_ratio toward 1.0 (0 extra bytes)."""
    rng = np.random.default_rng(6001)
    w = (rng.standard_normal((2, 32, 256)) * 0.05).astype(np.float32)
    h_diag = np.exp(rng.standard_normal(256) * 1.1).astype(np.float32)
    h_full = _make_full_rank_hessian(rng, 256)

    # Arm 1: E8-2b WC1_C + FWHT64 (zero-data auto & Hessian 1D + 2D)
    c_base, s_base = quantize_e8_layer_weights(
        w, bits=2, apply_fwht=True, symmetric=True, compand_mode="wc1_c"
    )
    c_cos, s_cos = quantize_e8_layer_weights(
        w, bits=2, apply_fwht=True, symmetric=True, compand_mode="wc1_c", scale_restore="auto"
    )
    c_hd, s_hd = quantize_e8_layer_weights(
        w,
        bits=2,
        apply_fwht=True,
        symmetric=True,
        compand_mode="wc1_c",
        scale_restore="auto",
        restore_hessian=h_diag,
    )
    c_hf, s_hf = quantize_e8_layer_weights(
        w,
        bits=2,
        apply_fwht=True,
        symmetric=True,
        compand_mode="wc1_c",
        scale_restore="h_energy",
        restore_hessian=h_full,
    )
    mx.eval(c_base, s_base, c_cos, s_cos, c_hd, s_hd, c_hf, s_hf)

    for c_cmp, s_cmp in ((c_cos, s_cos), (c_hd, s_hd), (c_hf, s_hf)):
        np.testing.assert_array_equal(np.asarray(c_base), np.asarray(c_cmp))
        assert s_cmp.nbytes == s_base.nbytes

    deq_base = fwht64_np(dequantize_e8_np(np.asarray(c_base), np.asarray(s_base), bits=2, compand_mode="wc1_c"))
    deq_cos = fwht64_np(dequantize_e8_np(np.asarray(c_cos), np.asarray(s_cos), bits=2, compand_mode="wc1_c"))
    deq_hd = fwht64_np(dequantize_e8_np(np.asarray(c_hd), np.asarray(s_hd), bits=2, compand_mode="wc1_c"))
    deq_hf = fwht64_np(dequantize_e8_np(np.asarray(c_hf), np.asarray(s_hf), bits=2, compand_mode="wc1_c"))

    vr_base = _var_ratio(w, deq_base)
    vr_cos = _var_ratio(w, deq_cos)
    assert vr_base < 0.94, f"Expected baseline E8-2b shrinkage < 0.94, got {vr_base:.4f}"
    assert abs(vr_cos - 1.0) < abs(vr_base - 1.0)
    assert abs(vr_cos - 1.0) < 0.015, f"Zero-data cos beta=1.0 should restore var_ratio ~1.0, got {vr_cos:.4f}"

    hvr_d_base = _h_var_ratio(w, deq_base, h_diag)
    hvr_d_rest = _h_var_ratio(w, deq_hd, h_diag)
    assert abs(hvr_d_rest - 1.0) < abs(hvr_d_base - 1.0)
    assert abs(hvr_d_rest - 1.0) < 0.01

    hvr_f_base = _h_var_ratio(w, deq_base, h_full)
    hvr_f_rest = _h_var_ratio(w, deq_hf, h_full)
    assert abs(hvr_f_rest - 1.0) < abs(hvr_f_base - 1.0)
    assert abs(hvr_f_rest - 1.0) < 0.01

    # Arm 2: E8-2b WC1_C + wCVP (h_diag), including 2D dense tensor support
    w_2d = w[0]
    cw_b, sw_b = quantize_e8_block(
        w_2d, bits=2, symmetric=True, compand_mode="wc1_c", h_diag=h_diag, damp_ratio=0.01
    )
    cw_r, sw_r = quantize_e8_block(
        w_2d,
        bits=2,
        symmetric=True,
        compand_mode="wc1_c",
        h_diag=h_diag,
        damp_ratio=0.01,
        scale_restore="auto",
    )
    sw_eden = restore_e8_scales(
        w_2d,
        cw_b,
        sw_b,
        bits=2,
        symmetric=True,
        compand_mode="wc1_c",
        scale_restore="h_eden",
        h_diag=h_diag,
        damp_ratio=0.01,
        proj_name="mlp.gate_proj",
    )
    mx.eval(cw_b, sw_b, cw_r, sw_r, sw_eden)
    np.testing.assert_array_equal(np.asarray(cw_b), np.asarray(cw_r))
    assert sw_r.nbytes == sw_b.nbytes and sw_eden.nbytes == sw_b.nbytes

    dw_b = dequantize_e8_np(np.asarray(cw_b)[None], np.asarray(sw_b)[None], bits=2, compand_mode="wc1_c")[0]
    dw_r = dequantize_e8_np(np.asarray(cw_r)[None], np.asarray(sw_r)[None], bits=2, compand_mode="wc1_c")[0]
    dw_ed = dequantize_e8_np(np.asarray(cw_b)[None], np.asarray(sw_eden)[None], bits=2, compand_mode="wc1_c")[0]
    h_damped = h_diag.astype(np.float64) + 0.01 * float(np.mean(h_diag))
    hvr_wb = _h_var_ratio(w_2d, dw_b, h_damped)
    hvr_wr = _h_var_ratio(w_2d, dw_r, h_damped)
    hvr_wed = _h_var_ratio(w_2d, dw_ed, h_damped)
    assert abs(hvr_wr - 1.0) < abs(hvr_wb - 1.0)
    assert abs(hvr_wr - 1.0) < 0.01
    # C_h_eden_sw0.5 (beta_sw=0.5) also strictly moves SwiGLU h_var_ratio closer to 1.0 without overshooting
    assert abs(hvr_wed - 1.0) < abs(hvr_wb - 1.0)
    assert hvr_wed <= 1.02


def test_e8_3b_var_ratio_restoration_zero_data_and_hessian() -> None:
    """E8-3b zero-data cos/eden & Hessian h_energy strictly restore var_ratio toward 1.0 (0 extra bytes)."""
    rng = np.random.default_rng(6002)
    w = (rng.standard_normal((2, 24, 256)) * 0.05).astype(np.float32)
    h_diag = np.exp(rng.standard_normal(256) * 1.0).astype(np.float32)

    c_base, s_base = quantize_e8_layer_weights(w, bits=3, apply_fwht=True, symmetric=True)
    c_cos, s_cos = quantize_e8_layer_weights(
        w, bits=3, apply_fwht=True, symmetric=True, scale_restore="cos", scale_restore_beta=1.0
    )
    c_sw_auto, s_sw_auto = quantize_e8_layer_weights(
        w, bits=3, apply_fwht=True, symmetric=True, scale_restore="auto", proj_name="mlp.up_proj"
    )
    c_he, s_he = quantize_e8_layer_weights(
        w,
        bits=3,
        apply_fwht=True,
        symmetric=True,
        scale_restore="auto",
        restore_hessian=h_diag,
    )
    mx.eval(c_base, s_base, c_cos, s_cos, c_sw_auto, s_sw_auto, c_he, s_he)

    # E8-3b auto on SwiGLU resolves to eden capped at beta=1.0 -> bit-exact with cos beta=1.0
    np.testing.assert_array_equal(np.asarray(s_cos).view(np.uint16), np.asarray(s_sw_auto).view(np.uint16))
    assert s_cos.nbytes == s_base.nbytes and s_he.nbytes == s_base.nbytes

    deq_base = fwht64_np(dequantize_e8_np(np.asarray(c_base), np.asarray(s_base), bits=3))
    deq_cos = fwht64_np(dequantize_e8_np(np.asarray(c_cos), np.asarray(s_cos), bits=3))
    deq_he = fwht64_np(dequantize_e8_np(np.asarray(c_he), np.asarray(s_he), bits=3))

    vr_base = _var_ratio(w, deq_base)
    vr_cos = _var_ratio(w, deq_cos)
    assert vr_base < 0.99
    assert abs(vr_cos - 1.0) < abs(vr_base - 1.0)
    assert abs(vr_cos - 1.0) < 0.005

    hvr_base = _h_var_ratio(w, deq_base, h_diag)
    hvr_he = _h_var_ratio(w, deq_he, h_diag)
    assert abs(hvr_he - 1.0) < abs(hvr_base - 1.0)
    assert abs(hvr_he - 1.0) < 0.005


def test_l5_r3_var_ratio_restoration_zero_data_and_hessian() -> None:
    """L5-R3 (block & fused-g64 + subgain + FWHT64) strictly restore var_ratio toward 1.0 (0 extra bytes)."""
    rng = np.random.default_rng(6003)
    w = (rng.standard_normal((24, 256)) * 0.05).astype(np.float32)
    h_diag = np.exp(rng.standard_normal(256) * 1.1).astype(np.float32)
    h_full = _make_full_rank_hessian(rng, 256)

    # 1. L5-R3 fused-g64 + subgain + FWHT64 (2.000 bpw)
    f_base = quantize_l5_fused_g64_np(w, box_bits=3, fwht_block=64, use_subgain=True)
    f_auto_zd = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=64, use_subgain=True, scale_restore="auto"
    )
    f_cos1 = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=64, use_subgain=True, scale_restore="cos", scale_restore_beta=1.0
    )
    f_auto_h = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=64, use_subgain=True, h_diag=h_diag, scale_restore="auto"
    )
    f_he_full = quantize_l5_fused_g64_np(
        w,
        box_bits=3,
        fwht_block=64,
        use_subgain=True,
        restore_hessian=h_full,
        scale_restore="h_energy",
    )

    for f_cmp in (f_auto_zd, f_cos1, f_auto_h, f_he_full):
        assert f_cmp.shape == f_base.shape and f_cmp.nbytes == f_base.nbytes

    d_base = dequantize_l5_fused_g64_np(f_base, box_bits=3, use_subgain=True, fwht_block=64)
    d_auto_zd = dequantize_l5_fused_g64_np(f_auto_zd, box_bits=3, use_subgain=True, fwht_block=64)
    d_cos1 = dequantize_l5_fused_g64_np(f_cos1, box_bits=3, use_subgain=True, fwht_block=64)
    d_auto_h = dequantize_l5_fused_g64_np(f_auto_h, box_bits=3, use_subgain=True, fwht_block=64)
    d_he_full = dequantize_l5_fused_g64_np(f_he_full, box_bits=3, use_subgain=True, fwht_block=64)

    vr_base = _var_ratio(w, d_base)
    vr_auto_zd = _var_ratio(w, d_auto_zd)
    vr_cos1 = _var_ratio(w, d_cos1)
    assert vr_base < 0.90, f"Expected baseline L5-R3 shrinkage < 0.90, got {vr_base:.4f}"
    assert abs(vr_auto_zd - 1.0) < abs(vr_base - 1.0)
    assert abs(vr_cos1 - 1.0) < abs(vr_auto_zd - 1.0)
    assert abs(vr_cos1 - 1.0) < 0.015

    hvr_d_base = _h_var_ratio(w, d_base, h_diag)
    hvr_d_auto = _h_var_ratio(w, d_auto_h, h_diag)
    assert abs(hvr_d_auto - 1.0) < abs(hvr_d_base - 1.0)

    hvr_f_base = _h_var_ratio(w, d_base, h_full)
    hvr_f_he = _h_var_ratio(w, d_he_full, h_full)
    assert abs(hvr_f_he - 1.0) < abs(hvr_f_base - 1.0)
    assert abs(hvr_f_he - 1.0) < 0.015

    # 2. L5-R3 quantize_l5_block (plain L5QuantizedTensor)
    qt_base = quantize_l5_block(w, box_bits=3, fwht_block=64, mode="fast")
    qt_cos = quantize_l5_block(
        w, box_bits=3, fwht_block=64, mode="fast", scale_restore="cos", scale_restore_beta=1.0
    )
    qt_he = quantize_l5_block(
        w, box_bits=3, fwht_block=64, mode="fast", h_diag=h_diag, scale_restore="h_energy"
    )
    assert qt_cos.nbytes == qt_base.nbytes and qt_he.nbytes == qt_base.nbytes
    np.testing.assert_array_equal(qt_base.codes, qt_cos.codes)
    np.testing.assert_array_equal(qt_base.codes, qt_he.codes)

    qb_vr = _var_ratio(w, dequantize_l5_np(qt_base))
    qc_vr = _var_ratio(w, dequantize_l5_np(qt_cos))
    assert abs(qc_vr - 1.0) < abs(qb_vr - 1.0)
    assert abs(qc_vr - 1.0) < 0.015

    qb_hvr = _h_var_ratio(w, dequantize_l5_np(qt_base), h_diag)
    qh_hvr = _h_var_ratio(w, dequantize_l5_np(qt_he), h_diag)
    assert abs(qh_hvr - 1.0) < abs(qb_hvr - 1.0)
    assert abs(qh_hvr - 1.0) < 0.015


# ---------------------------------------------------------------------------
# 7. ESG Permutation Domain Alignment, FWHT-32, Log-Space Bounds & Hardening
# ---------------------------------------------------------------------------


def test_esg_permutation_domain_alignment_e8_and_l5() -> None:
    """use_esg=True + h_diag + scale_restore aligns codes/scales in true ESG-permuted space across all 3 entrypoints."""
    rng = np.random.default_rng(7001)
    k_dim = 256
    w_3d = (rng.standard_normal((2, 16, k_dim)) * 0.05).astype(np.float32)
    # Strongly anisotropic h_diag so ESG permutation differs wildly from identity!
    h_diag = np.exp(np.linspace(-2.5, 2.5, k_dim) + rng.standard_normal(k_dim) * 0.6).astype(np.float32)
    h_full = _make_full_rank_hessian(rng, k_dim)
    damp = 0.01

    h_val_e8 = validate_h_diag(h_diag, k_dim, damp_ratio=damp)
    perm_e8, inv_perm_e8 = compute_esg_permutation(h_val_e8, E8_DIM)
    assert not np.array_equal(perm_e8, np.arange(k_dim))
    w_3d_p8 = np.take(w_3d, perm_e8, axis=-1)
    h_damped = h_diag.astype(np.float64) + damp * float(np.mean(h_diag))
    h_damped_p8 = h_damped[perm_e8]
    h_full_damped = h_full + (damp * float(np.mean(np.diag(h_full)))) * np.eye(k_dim, dtype=np.float64)
    h_full_damped_p8 = h_full_damped[np.ix_(perm_e8, perm_e8)]

    # 1. quantize_e8_block (both bits=2 WC1_C and bits=3 plain) with use_esg=True
    for bits, cmode in ((2, "wc1_c"), (3, "none")):
        c_b, s_b = quantize_e8_block(
            w_3d, bits=bits, symmetric=True, compand_mode=cmode, h_diag=h_diag, use_esg=True, damp_ratio=damp
        )
        c_cos, s_cos = quantize_e8_block(
            w_3d,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="cos",
            scale_restore_beta=1.0,
        )
        c_h1, s_h1 = quantize_e8_block(
            w_3d,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_energy",
        )
        c_h2, s_h2 = quantize_e8_block(
            w_3d,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_energy",
            restore_hessian=h_full,
        )
        c_hx, s_hx = quantize_e8_block(
            w_3d,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_xcov_energy",
        )
        mx.eval(c_b, s_b, c_cos, s_cos, c_h1, s_h1, c_h2, s_h2, c_hx, s_hx)
        for c_cmp in (c_cos, c_h1, c_h2, c_hx):
            np.testing.assert_array_equal(np.asarray(c_b), np.asarray(c_cmp))

        # Verify bit-exact parity vs manual restore_e8_scales on ESG-permuted inputs
        s_manual_cos = restore_e8_scales(
            w_3d_p8,
            c_b,
            s_b,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            scale_restore="cos",
            scale_restore_beta=1.0,
            return_mlx=False,
        )
        s_manual_h1 = restore_e8_scales(
            w_3d_p8,
            c_b,
            s_b,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            scale_restore="h_energy",
            h_diag=h_diag[perm_e8],
            damp_ratio=damp,
            return_mlx=False,
        )
        s_manual_h2 = restore_e8_scales(
            w_3d_p8,
            c_b,
            s_b,
            bits=bits,
            symmetric=True,
            compand_mode=cmode,
            scale_restore="h_energy",
            restore_hessian=h_full[np.ix_(perm_e8, perm_e8)],
            damp_ratio=damp,
            return_mlx=False,
        )
        np.testing.assert_array_equal(
            np.asarray(s_cos).view(np.uint16), np.asarray(s_manual_cos).view(np.uint16)
        )
        np.testing.assert_array_equal(
            np.asarray(s_h1).view(np.uint16), np.asarray(s_manual_h1).view(np.uint16)
        )
        np.testing.assert_array_equal(
            np.asarray(s_h2).view(np.uint16), np.asarray(s_manual_h2).view(np.uint16)
        )

        db = dequantize_e8_np(np.asarray(c_b), np.asarray(s_b), bits=bits, compand_mode=cmode)
        dcos = dequantize_e8_np(np.asarray(c_cos), np.asarray(s_cos), bits=bits, compand_mode=cmode)
        dh1 = dequantize_e8_np(np.asarray(c_h1), np.asarray(s_h1), bits=bits, compand_mode=cmode)
        dh2 = dequantize_e8_np(np.asarray(c_h2), np.asarray(s_h2), bits=bits, compand_mode=cmode)
        dhx = dequantize_e8_np(np.asarray(c_hx), np.asarray(s_hx), bits=bits, compand_mode=cmode)

        assert abs(_var_ratio(w_3d_p8, dcos) - 1.0) < abs(_var_ratio(w_3d_p8, db) - 1.0)
        assert abs(_var_ratio(w_3d_p8, dcos) - 1.0) < 0.05
        assert abs(_h_var_ratio(w_3d_p8, dh1, h_damped_p8) - 1.0) < abs(_h_var_ratio(w_3d_p8, db, h_damped_p8) - 1.0)
        assert abs(_h_var_ratio(w_3d_p8, dh1, h_damped_p8) - 1.0) < 0.01
        assert abs(_h_var_ratio(w_3d_p8, dh2, h_full_damped_p8) - 1.0) < abs(_h_var_ratio(w_3d_p8, db, h_full_damped_p8) - 1.0)
        assert abs(_h_var_ratio(w_3d_p8, dh2, h_full_damped_p8) - 1.0) < 0.01
        assert abs(_h_var_ratio(w_3d_p8, dhx, h_damped_p8) - 1.0) < abs(_h_var_ratio(w_3d_p8, db, h_damped_p8) - 1.0)

    # 2. quantize_e8_layer_weights with use_esg=True for BOTH apply_fwht=False and apply_fwht=True
    for apply_fwht in (False, True):
        cl_b, sl_b, st_b = quantize_e8_layer_weights(
            w_3d,
            bits=2,
            apply_fwht=apply_fwht,
            symmetric=True,
            compand_mode="wc1_c",
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            return_stats=True,
        )
        cl_cos, sl_cos = quantize_e8_layer_weights(
            w_3d,
            bits=2,
            apply_fwht=apply_fwht,
            symmetric=True,
            compand_mode="wc1_c",
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="cos",
            scale_restore_beta=1.0,
        )
        cl_h1, sl_h1, st_h1 = quantize_e8_layer_weights(
            w_3d,
            bits=2,
            apply_fwht=apply_fwht,
            symmetric=True,
            compand_mode="wc1_c",
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_energy",
            return_stats=True,
        )
        cl_h2, sl_h2 = quantize_e8_layer_weights(
            w_3d,
            bits=2,
            apply_fwht=apply_fwht,
            symmetric=True,
            compand_mode="wc1_c",
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_energy",
            restore_hessian=h_full,
        )
        mx.eval(cl_b, sl_b, cl_cos, sl_cos, cl_h1, sl_h1, cl_h2, sl_h2)

        # Stats SQNR in true permuted quantized domain is healthy (> 9 dB)
        assert st_b.sqnr_db > 9.0 and st_h1.sqnr_db > 8.0

        db_dom = dequantize_e8_np(np.asarray(cl_b), np.asarray(sl_b), bits=2, compand_mode="wc1_c")
        dcos_dom = dequantize_e8_np(np.asarray(cl_cos), np.asarray(sl_cos), bits=2, compand_mode="wc1_c")
        dh1_dom = dequantize_e8_np(np.asarray(cl_h1), np.asarray(sl_h1), bits=2, compand_mode="wc1_c")
        dh2_dom = dequantize_e8_np(np.asarray(cl_h2), np.asarray(sl_h2), bits=2, compand_mode="wc1_c")

        w_dom_perm = np.take(fwht64_np(w_3d) if apply_fwht else w_3d, perm_e8, axis=-1)
        sl_manual_cos = restore_e8_scales(
            w_dom_perm,
            cl_b,
            sl_b,
            bits=2,
            symmetric=True,
            compand_mode="wc1_c",
            apply_fwht=False,
            scale_restore="cos",
            scale_restore_beta=1.0,
            return_mlx=False,
        )
        np.testing.assert_array_equal(
            np.asarray(sl_cos).view(np.uint16), np.asarray(sl_manual_cos).view(np.uint16)
        )
        assert abs(_var_ratio(w_dom_perm, dcos_dom) - 1.0) < abs(_var_ratio(w_dom_perm, db_dom) - 1.0)
        assert abs(_var_ratio(w_dom_perm, dcos_dom) - 1.0) < 0.08

        if apply_fwht:
            # True activation-space dequantization: inv_perm THEN inverse FWHT64
            db_act = fwht64_np(np.take(db_dom, inv_perm_e8, axis=-1))
            dh1_act = fwht64_np(np.take(dh1_dom, inv_perm_e8, axis=-1))
            dh2_act = fwht64_np(np.take(dh2_dom, inv_perm_e8, axis=-1))
            assert abs(_h_var_ratio(w_3d, dh1_act, h_damped) - 1.0) < abs(_h_var_ratio(w_3d, db_act, h_damped) - 1.0)
            assert abs(_h_var_ratio(w_3d, dh1_act, h_damped) - 1.0) < 0.015
            assert abs(_h_var_ratio(w_3d, dh2_act, h_full_damped) - 1.0) < abs(_h_var_ratio(w_3d, db_act, h_full_damped) - 1.0)
            assert abs(_h_var_ratio(w_3d, dh2_act, h_full_damped) - 1.0) < 0.015
        else:
            assert abs(_h_var_ratio(w_3d_p8, dh1_dom, h_damped_p8) - 1.0) < abs(_h_var_ratio(w_3d_p8, db_dom, h_damped_p8) - 1.0)
            assert abs(_h_var_ratio(w_3d_p8, dh1_dom, h_damped_p8) - 1.0) < 0.01
            assert abs(_h_var_ratio(w_3d_p8, dh2_dom, h_full_damped_p8) - 1.0) < abs(_h_var_ratio(w_3d_p8, db_dom, h_full_damped_p8) - 1.0)
            assert abs(_h_var_ratio(w_3d_p8, dh2_dom, h_full_damped_p8) - 1.0) < 0.01

    # 3. quantize_l5_fused_g64_np (R4 dual_grid=False & dual_grid=True) with use_esg=True
    w_2d = w_3d[0]
    h_val_l5 = validate_h_diag(h_diag, k_dim, damp_ratio=damp)
    perm_l5, _ = compute_esg_permutation(h_val_l5, L5_DIM)
    assert not np.array_equal(perm_l5, np.arange(k_dim))
    w_2d_p32 = np.take(w_2d, perm_l5, axis=-1)
    h_damped_p32 = h_damped[perm_l5]
    h_full_damped_p32 = h_full_damped[np.ix_(perm_l5, perm_l5)]

    for dg in (False, True):
        f_b = quantize_l5_fused_g64_np(
            w_2d, box_bits=4, fwht_block=0, use_subgain=True, dual_grid=dg, h_diag=h_diag, use_esg=True, damp_ratio=damp
        )
        f_cos = quantize_l5_fused_g64_np(
            w_2d,
            box_bits=4,
            fwht_block=0,
            use_subgain=True,
            dual_grid=dg,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="cos",
            scale_restore_beta=1.0,
        )
        f_h1 = quantize_l5_fused_g64_np(
            w_2d,
            box_bits=4,
            fwht_block=0,
            use_subgain=True,
            dual_grid=dg,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_energy",
        )
        f_h2 = quantize_l5_fused_g64_np(
            w_2d,
            box_bits=4,
            fwht_block=0,
            use_subgain=True,
            dual_grid=dg,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_energy",
            restore_hessian=h_full,
        )
        f_hx = quantize_l5_fused_g64_np(
            w_2d,
            box_bits=4,
            fwht_block=0,
            use_subgain=True,
            dual_grid=dg,
            h_diag=h_diag,
            use_esg=True,
            damp_ratio=damp,
            scale_restore="h_xcov_energy",
        )
        if dg:
            m_b = extract_l5_dual_grid_modes(f_b, box_bits=4)
            for f_cmp in (f_cos, f_h1, f_h2, f_hx):
                np.testing.assert_array_equal(m_b, extract_l5_dual_grid_modes(f_cmp, box_bits=4))

        db = dequantize_l5_fused_g64_np(f_b, box_bits=4, use_subgain=True, dual_grid=dg)
        dcos = dequantize_l5_fused_g64_np(f_cos, box_bits=4, use_subgain=True, dual_grid=dg)
        dh1 = dequantize_l5_fused_g64_np(f_h1, box_bits=4, use_subgain=True, dual_grid=dg)
        dh2 = dequantize_l5_fused_g64_np(f_h2, box_bits=4, use_subgain=True, dual_grid=dg)
        dhx = dequantize_l5_fused_g64_np(f_hx, box_bits=4, use_subgain=True, dual_grid=dg)

        # Bit-exact parity vs manual restore_l5_fused_g64_scales on ESG-permuted inputs
        f_manual_h1 = restore_l5_fused_g64_scales(
            w_2d_p32,
            f_b,
            box_bits=4,
            use_subgain=True,
            dual_grid=dg,
            scale_restore="h_energy",
            h_diag=h_diag[perm_l5],
            damp_ratio=damp,
        )
        np.testing.assert_array_equal(f_h1, f_manual_h1)

        assert abs(_var_ratio(w_2d_p32, dcos) - 1.0) < abs(_var_ratio(w_2d_p32, db) - 1.0)
        assert abs(_var_ratio(w_2d_p32, dcos) - 1.0) < 0.05
        assert abs(_h_var_ratio(w_2d_p32, dh1, h_damped_p32) - 1.0) < abs(_h_var_ratio(w_2d_p32, db, h_damped_p32) - 1.0)
        assert abs(_h_var_ratio(w_2d_p32, dh1, h_damped_p32) - 1.0) < 0.01
        assert abs(_h_var_ratio(w_2d_p32, dh2, h_full_damped_p32) - 1.0) < abs(_h_var_ratio(w_2d_p32, db, h_full_damped_p32) - 1.0)
        assert abs(_h_var_ratio(w_2d_p32, dh2, h_full_damped_p32) - 1.0) < 0.01
        assert abs(_h_var_ratio(w_2d_p32, dhx, h_damped_p32) - 1.0) < abs(_h_var_ratio(w_2d_p32, db, h_damped_p32) - 1.0)


def test_l5_fwht32_scale_restoration() -> None:
    """L5-R3 fwht_block=32 restores var_ratio & activation-space h_var_ratio toward 1.0."""
    rng = np.random.default_rng(7002)
    w = (rng.standard_normal((16, 256)) * 0.05).astype(np.float32)
    h_diag = np.exp(rng.standard_normal(256) * 1.0).astype(np.float32)
    h_full = _make_full_rank_hessian(rng, 256)

    # 1. quantize_l5_fused_g64_np with fwht_block=32
    f_b = quantize_l5_fused_g64_np(w, box_bits=3, fwht_block=32, use_subgain=True)
    f_c = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=32, use_subgain=True, scale_restore="cos", scale_restore_beta=1.0
    )
    f_h1 = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=32, use_subgain=True, h_diag=h_diag, scale_restore="h_energy"
    )
    f_h2 = quantize_l5_fused_g64_np(
        w, box_bits=3, fwht_block=32, use_subgain=True, restore_hessian=h_full, scale_restore="h_energy"
    )
    db = dequantize_l5_fused_g64_np(f_b, box_bits=3, use_subgain=True, fwht_block=32)
    dc = dequantize_l5_fused_g64_np(f_c, box_bits=3, use_subgain=True, fwht_block=32)
    dh1 = dequantize_l5_fused_g64_np(f_h1, box_bits=3, use_subgain=True, fwht_block=32)
    dh2 = dequantize_l5_fused_g64_np(f_h2, box_bits=3, use_subgain=True, fwht_block=32)
    assert abs(_var_ratio(w, dc) - 1.0) < abs(_var_ratio(w, db) - 1.0)
    assert abs(_var_ratio(w, dc) - 1.0) < 0.015
    assert abs(_h_var_ratio(w, dh1, h_diag) - 1.0) < abs(_h_var_ratio(w, db, h_diag) - 1.0)
    assert abs(_h_var_ratio(w, dh1, h_diag) - 1.0) < 0.015
    assert abs(_h_var_ratio(w, dh2, h_full) - 1.0) < abs(_h_var_ratio(w, db, h_full) - 1.0)
    assert abs(_h_var_ratio(w, dh2, h_full) - 1.0) < 0.015

    # 2. quantize_l5_block with fwht_block=32 (group_size=32)
    qt_b = quantize_l5_block(w, box_bits=3, group_size=32, fwht_block=32, mode="fast")
    qt_c = quantize_l5_block(
        w, box_bits=3, group_size=32, fwht_block=32, mode="fast", scale_restore="cos", scale_restore_beta=1.0
    )
    qt_h = quantize_l5_block(
        w, box_bits=3, group_size=32, fwht_block=32, mode="fast", h_diag=h_diag, scale_restore="h_energy"
    )
    assert abs(_var_ratio(w, dequantize_l5_np(qt_c)) - 1.0) < abs(_var_ratio(w, dequantize_l5_np(qt_b)) - 1.0)
    assert abs(_h_var_ratio(w, dequantize_l5_np(qt_h), h_diag) - 1.0) < abs(
        _h_var_ratio(w, dequantize_l5_np(qt_b), h_diag) - 1.0
    )
    assert abs(_h_var_ratio(w, dequantize_l5_np(qt_h), h_diag) - 1.0) < 0.015
    # Verify fwht32_np involution sanity
    assert float(np.max(np.abs(fwht32_np(fwht32_np(w)) - w))) < 1e-5


def test_large_beta_bounded_logspace_no_overflow_or_warning() -> None:
    """Large beta (e.g. 2.0, 1500.0) stays strictly within [H_MIN_MULT, H_MAX_MULT] / [1.0, MAX_MULT] with 0 warnings."""
    rng = np.random.default_rng(7003)
    w_e8 = (rng.standard_normal((1, 12, 128)) * 0.05).astype(np.float32)
    w_l5 = w_e8[0]
    h_diag = np.exp(rng.standard_normal(128) * 1.2).astype(np.float32)

    c_e8, s_e8 = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="wc1_c")
    mx.eval(c_e8, s_e8)
    s_e8_np = np.asarray(s_e8, dtype=np.float16)
    f_l5 = quantize_l5_fused_g64_np(w_l5, box_bits=3, fwht_block=0, use_subgain=True)
    _, _, _, _, _, sc_l5_0, _ = unpack_l5_fused_g64(f_l5, box_bits=3, dual_grid=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for beta_big in (2.0, 1500.0):
            for mode in ("cos", "eden", "h_xcov", "h_energy", "h_xcov_energy", "h_eden"):
                hess = h_diag if mode.startswith("h_") else None
                sr = restore_e8_scales(
                    w_e8,
                    c_e8,
                    s_e8_np,
                    bits=2,
                    symmetric=True,
                    compand_mode="wc1_c",
                    scale_restore=mode,
                    scale_restore_beta=beta_big,
                    restore_hessian=hess,
                    return_mlx=False,
                )
                assert bool(np.all(np.isfinite(sr)))
                nz = np.abs(s_e8_np.astype(np.float64)) > 1e-4
                ratios = np.abs(sr.astype(np.float64)[nz]) / np.abs(s_e8_np.astype(np.float64)[nz])
                if mode in ("cos", "eden"):
                    assert float(np.min(ratios)) >= 1.0 - 0.02
                    assert float(np.max(ratios)) <= E8_SCALE_RESTORE_MAX_MULT + 0.05
                else:
                    assert float(np.min(ratios)) >= E8_SCALE_RESTORE_H_MIN_MULT - 0.02
                    assert float(np.max(ratios)) <= E8_SCALE_RESTORE_H_MAX_MULT + 0.05

                fr = restore_l5_fused_g64_scales(
                    w_l5,
                    f_l5,
                    box_bits=3,
                    use_subgain=True,
                    scale_restore=mode,
                    scale_restore_beta=beta_big,
                    restore_hessian=hess,
                )
                _, _, _, _, _, sc_r, _ = unpack_l5_fused_g64(fr, box_bits=3, dual_grid=False)
                assert bool(np.all(np.isfinite(sc_r)))
                nz_l = np.abs(sc_l5_0.astype(np.float64)) > 1e-4
                ratios_l = np.abs(sc_r.astype(np.float64)[nz_l]) / np.abs(sc_l5_0.astype(np.float64)[nz_l])
                if mode in ("cos", "eden"):
                    assert float(np.min(ratios_l)) >= 1.0 - 0.02
                    assert float(np.max(ratios_l)) <= L5_SCALE_RESTORE_MAX_MULT + 0.05
                else:
                    assert float(np.min(ratios_l)) >= L5_SCALE_RESTORE_H_MIN_MULT - 0.02
                    assert float(np.max(ratios_l)) <= L5_SCALE_RESTORE_H_MAX_MULT + 0.05

    rt_warns = [w_msg for w_msg in caught if issubclass(w_msg.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(w_msg.message) for w_msg in rt_warns]}"


def test_nonfinite_and_huge_weights_fallback_cleanly() -> None:
    """Inf, NaN, and >1e154 weight rows fall back cleanly to 1.0 with zero RuntimeWarnings while healthy rows restore."""
    rng = np.random.default_rng(7004)
    w_e8 = (rng.standard_normal((1, 8, 128)) * 0.05).astype(np.float64)
    c_e8, s_e8 = quantize_e8_block(w_e8.astype(np.float32), bits=2, symmetric=True, compand_mode="wc1_c")
    mx.eval(c_e8, s_e8)
    s_e8_np = np.asarray(s_e8, dtype=np.float16)

    w_l5 = w_e8[0].copy()
    f_l5 = quantize_l5_fused_g64_np(w_l5.astype(np.float32), box_bits=3, fwht_block=0, use_subgain=True)
    qt_l5 = quantize_l5_block(w_l5.astype(np.float32), box_bits=3, fwht_block=0, mode="fast")

    # Corrupt rows 0..2 in the reference weight tensor passed to restore_* helpers:
    # row 0 = +inf, row 1 = NaN, row 2 = 1e160 (whose square overflows float64!)
    w_bad_e8 = w_e8.copy()
    w_bad_e8[0, 0, 0] = np.inf
    w_bad_e8[0, 1, 0] = np.nan
    w_bad_e8[0, 2, :] = 1e160
    w_bad_l5 = w_bad_e8[0]
    h_diag = np.exp(rng.standard_normal(128) * 0.8).astype(np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for mode in ("cos", "h_energy", "h_xcov", "h_xcov_energy", "h_eden"):
            hess = h_diag if mode.startswith("h_") else None
            sr = restore_e8_scales(
                w_bad_e8,
                c_e8,
                s_e8_np,
                bits=2,
                symmetric=True,
                compand_mode="wc1_c",
                scale_restore=mode,
                restore_hessian=hess,
                return_mlx=False,
            )
            assert bool(np.all(np.isfinite(sr)))
            # Corrupted rows 0, 1, 2 (group 0 for cos; full row for Hessian) fall back to multiplier 1.0
            np.testing.assert_array_equal(sr.view(np.uint16)[0, 0, 0], s_e8_np.view(np.uint16)[0, 0, 0])
            np.testing.assert_array_equal(sr.view(np.uint16)[0, 1, 0], s_e8_np.view(np.uint16)[0, 1, 0])
            np.testing.assert_array_equal(sr.view(np.uint16)[0, 2, :], s_e8_np.view(np.uint16)[0, 2, :])
            # Healthy rows 3..7 still get restored!
            assert not np.array_equal(sr.view(np.uint16)[0, 3:], s_e8_np.view(np.uint16)[0, 3:])

            fr = restore_l5_fused_g64_scales(
                w_bad_l5,
                f_l5,
                box_bits=3,
                use_subgain=True,
                scale_restore=mode,
                restore_hessian=hess,
            )
            np.testing.assert_array_equal(fr[2], f_l5[2])
            assert not np.array_equal(fr[3:], f_l5[3:])

            qtr = restore_l5_block_scales(
                w_bad_l5,
                qt_l5,
                scale_restore=mode,
                restore_hessian=hess,
            )
            np.testing.assert_array_equal(qtr.scales.view(np.uint16)[2], qt_l5.scales.view(np.uint16)[2])
            assert not np.array_equal(qtr.scales.view(np.uint16)[3:], qt_l5.scales.view(np.uint16)[3:])

    rt_warns = [w_msg for w_msg in caught if issubclass(w_msg.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(w_msg.message) for w_msg in rt_warns]}"


def test_input_validation_dot_proj_name_shape_mismatch_and_xcov_beta0() -> None:
    """Dot-only proj_name never crashes, mismatched codes/fused shapes raise ValueError, and h_xcov_energy/h_eden beta=0 matches h_xcov."""
    # 1. Dot-only proj_name edge cases (Warning 4)
    for dot_name in (".", "...", " . ", ""):
        assert resolve_e8_scale_restore_spec(bits=2, scale_restore="cos", proj_name=dot_name) == ("cos", 1.0)
        assert resolve_l5_scale_restore_spec(box_bits=3, scale_restore="cos", proj_name=dot_name) == ("cos", 1.0)

    # 2. Explicit codes / fused shape validation (Warning 4)
    rng = np.random.default_rng(7005)
    w_e8 = (rng.standard_normal((1, 4, 128)) * 0.05).astype(np.float32)
    c_e8, s_e8 = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="wc1_c")
    mx.eval(c_e8, s_e8)
    with pytest.raises(ValueError, match="codes shape"):
        restore_e8_scales(
            w_e8,
            np.zeros((1, 4, 4), dtype=np.uint32),
            s_e8,
            bits=2,
            compand_mode="wc1_c",
            scale_restore="cos",
        )
    w_l5 = w_e8[0]
    with pytest.raises(ValueError, match="fused shape"):
        restore_l5_fused_g64_scales(
            w_l5,
            np.zeros((4, 4), dtype=np.uint32),
            box_bits=3,
            scale_restore="cos",
        )

    # 3. Explicit h_xcov_energy / h_eden with beta=0.0 applies g_xcov (matches h_xcov lam=1.0)
    h_diag = np.exp(rng.standard_normal(128) * 0.9).astype(np.float32)
    assert resolve_e8_scale_restore_spec(
        bits=2, scale_restore="h_xcov_energy", scale_restore_beta=0.0, has_hessian=True
    ) == ("h_xcov_energy", 0.0)
    assert resolve_l5_scale_restore_spec(
        box_bits=3, scale_restore="h_eden", scale_restore_beta=0.0, has_hessian=True
    ) == ("h_eden", 0.0)

    s_xcov = restore_e8_scales(
        w_e8, c_e8, s_e8, bits=2, compand_mode="wc1_c", scale_restore="h_xcov", restore_hessian=h_diag, return_mlx=False
    )
    s_xe0 = restore_e8_scales(
        w_e8,
        c_e8,
        s_e8,
        bits=2,
        compand_mode="wc1_c",
        scale_restore="h_xcov_energy",
        scale_restore_beta=0.0,
        restore_hessian=h_diag,
        return_mlx=False,
    )
    s_ed0 = restore_e8_scales(
        w_e8,
        c_e8,
        s_e8,
        bits=2,
        compand_mode="wc1_c",
        scale_restore="h_eden",
        scale_restore_beta=0.0,
        restore_hessian=h_diag,
        return_mlx=False,
    )
    np.testing.assert_array_equal(s_xcov.view(np.uint16), s_xe0.view(np.uint16))
    np.testing.assert_array_equal(s_xcov.view(np.uint16), s_ed0.view(np.uint16))

    f_l5 = quantize_l5_fused_g64_np(w_l5, box_bits=3, fwht_block=0, use_subgain=True)
    f_xcov = restore_l5_fused_g64_scales(
        w_l5, f_l5, box_bits=3, use_subgain=True, scale_restore="h_xcov", restore_hessian=h_diag
    )
    f_xe0 = restore_l5_fused_g64_scales(
        w_l5,
        f_l5,
        box_bits=3,
        use_subgain=True,
        scale_restore="h_xcov_energy",
        scale_restore_beta=0.0,
        restore_hessian=h_diag,
    )
    np.testing.assert_array_equal(f_xcov, f_xe0)

