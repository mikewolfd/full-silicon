"""Pure-CPU parity, ABI, schedule, and lazy-import tests for `fast_shared.rope_q064` (`fs-dzjf`)."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fast_shared.rope_q064 import (
    ROPE_Q064_MSL_HEADER,
    build_ntk_rope_q064_table,
    build_rope_q064_table,
    build_standard_inv_freq_f64,
    build_standard_rope_q064_table,
    build_yarn_freqs_f64,
    build_yarn_rope_q064_table,
    rope_q064_cos_sin,
    rope_q064_cos_sin_cpu,
    unpack_w_u32_to_u64,
)

_PI_DEC = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923078164")
_TWO_PI_DEC = Decimal(2) * _PI_DEC


def _ulp_diff_f32(a_f32: np.ndarray, ref_f64: np.ndarray) -> np.ndarray:
    """Ordered IEEE-754 float32 ULP distance between `a_f32` and `float32(ref_f64)` (+0.0 == -0.0)."""
    a = np.asarray(a_f32, dtype=np.float32)
    r = np.asarray(ref_f64, dtype=np.float64).astype(np.float32)
    ia = a.view(np.int32).astype(np.int64)
    ir = r.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -2147483648 - ia, ia)
    ir = np.where(ir < 0, -2147483648 - ir, ir)
    return np.abs(ia - ir)


def _exact_decimal_oracle_cos_sin(
    positions: np.ndarray,
    inv_freq_f64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """High-precision 68-digit Decimal phase reduction mod 2*pi -> FP64 cos/sin oracle."""
    pos_flat = np.asarray(positions).reshape(-1)
    n_pos = len(pos_flat)
    half = len(inv_freq_f64)
    c_ex = np.empty((n_pos, half), dtype=np.float64)
    s_ex = np.empty((n_pos, half), dtype=np.float64)
    with localcontext() as ctx:
        ctx.prec = 68
        inv_dec = [Decimal.from_float(float(f)) for f in inv_freq_f64]
        one = Decimal(1)
        quarter = Decimal("0.25")
        eighth = Decimal("0.125")
        half_d = Decimal("0.5")
        for pi, p in enumerate(pos_flat):
            p_dec = Decimal(int(p))
            for fi, fd in enumerate(inv_dec):
                if fd == 0:
                    c_ex[pi, fi] = 1.0
                    s_ex[pi, fi] = 0.0
                    continue
                turns = (p_dec * fd / _TWO_PI_DEC) % one
                if turns < 0:
                    turns += one
                q = int((turns + eighth) * Decimal(4)) & 3
                rem_turns = turns - Decimal(q) * quarter
                if rem_turns >= half_d:
                    rem_turns -= one
                elif rem_turns < -half_d:
                    rem_turns += one
                ang = float(rem_turns * _TWO_PI_DEC)
                c0 = math.cos(ang)
                s0 = math.sin(ang)
                if q == 0:
                    c_ex[pi, fi], s_ex[pi, fi] = c0, s0
                elif q == 1:
                    c_ex[pi, fi], s_ex[pi, fi] = -s0, c0
                elif q == 2:
                    c_ex[pi, fi], s_ex[pi, fi] = -c0, -s0
                else:
                    c_ex[pi, fi], s_ex[pi, fi] = s0, -c0
    return c_ex.reshape(tuple(positions.shape) + (half,)), s_ex.reshape(tuple(positions.shape) + (half,))


def _exact_oracle_from_prod_u64(prod_u64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 oracle for raw Q0.64 phase registers `prod_u64`."""
    two_pi = 2.0 * math.pi
    scale = two_pi / float(1 << 64)
    with np.errstate(over="ignore"):
        biased = prod_u64 + np.uint64(1 << 61)
        quad = (biased >> np.uint64(62)) & np.uint64(3)
        rem = (biased & np.uint64((1 << 62) - 1)).astype(np.int64) - np.int64(1 << 61)
    ang = rem.astype(np.float64) * scale
    c0 = np.cos(ang)
    s0 = np.sin(ang)
    c_ex = np.where(quad == 0, c0, np.where(quad == 1, -s0, np.where(quad == 2, -c0, s0)))
    s_ex = np.where(quad == 0, s0, np.where(quad == 1, c0, np.where(quad == 2, -s0, -c0)))
    return c_ex, s_ex


def test_rope_q064_lazy_mlx_import_and_cpu_only_subprocess() -> None:
    """Importing and running pure-CPU `rope_q064` with `FAST_SILICON_CPU_ONLY=1` must never import MLX."""
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    script = (
        f"import sys; sys.path.insert(0, {src_dir!r}); "
        "import numpy as np; "
        "import fast_shared.rope_q064 as rq; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "inv, w64, w32 = rq.build_standard_rope_q064_table(64, 1_000_000.0); "
        "pos = np.array([0, 1, 131072, 1048576, -17], dtype=np.int32); "
        "c1, s1 = rq.rope_q064_cos_sin_cpu(pos, w32); "
        "c2, s2 = rq.rope_q064_cos_sin(pos, w32); "
        "assert np.array_equal(c1, c2) and np.array_equal(s1, s2); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
    )
    proc = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_rope_q064_cpu_fp64_oracle_all_schedules_and_negative_i32() -> None:
    """Verify `max_abs_err <= 1e-7`, `max_f32_ulp <= 2` across [0, 1M], negative int32, standard/NTK/YaRN."""
    pos_all = np.array(
        [
            -2_147_483_648,
            -1_048_576,
            -131_072,
            -4_096,
            -17,
            -1,
            0,
            1,
            17,
            4_096,
            32_768,
            131_072,
            262_144,
            524_288,
            1_000_000,
            1_048_575,
            1_048_576,
        ],
        dtype=np.int32,
    )

    yarn_freqs, yarn_inv, yarn_mscale = build_yarn_freqs_f64(
        dims=64, base=150000.0, factor=32.0, orig_ctx=4096, beta_fast=32.0, beta_slow=1.0
    )
    assert yarn_mscale == pytest.approx(0.1 * math.log(32.0) + 1.0, rel=1e-12)
    _, _, yarn_w32, yarn_mscale2 = build_yarn_rope_q064_table(
        dims=64, base=150000.0, factor=32.0, orig_ctx=4096, beta_fast=32.0, beta_slow=1.0
    )
    assert yarn_mscale2 == yarn_mscale

    inv_ntk, _, w32_ntk = build_ntk_rope_q064_table(128, 10_000.0, ntk_alpha=8.0, scale_factor=2.0)
    inv_lin, _, w32_lin = build_standard_rope_q064_table(128, 1_000_000.0, scale_factor=4.0)
    inv_small_theta, w64_small, w32_small = build_standard_rope_q064_table(16, 0.1)
    assert np.any(w64_small >= np.uint64(1 << 63))

    partial_inv = build_standard_inv_freq_f64(128, 1_000_000.0)
    partial_inv[32:] = 0.0
    _, w32_partial = build_rope_q064_table(partial_inv, exact_decimal=True)

    schedules = [
        ("theta_10000_d64", *build_standard_rope_q064_table(64, 10_000.0)[::2]),
        ("theta_150000_d64", *build_standard_rope_q064_table(64, 150_000.0)[::2]),
        ("theta_1m_d128", *build_standard_rope_q064_table(128, 1_000_000.0)[::2]),
        ("theta_10m_d256", *build_standard_rope_q064_table(256, 10_000_000.0)[::2]),
        ("theta_0p1_msb_d16", inv_small_theta, w32_small),
        ("linear_scale_4x_d128", inv_lin, w32_lin),
        ("ntk_alpha8_scale2_d128", inv_ntk, w32_ntk),
        ("gptoss_yarn_128k_d64", yarn_inv, yarn_w32),
        ("partial_nope_d128", partial_inv, w32_partial),
    ]

    for name, inv_f64, w_u32 in schedules:
        c_got, s_got = rope_q064_cos_sin_cpu(pos_all, w_u32, out_dtype=np.float32)
        c_ex, s_ex = _exact_decimal_oracle_cos_sin(pos_all, inv_f64)
        max_abs = float(max(np.max(np.abs(c_got.astype(np.float64) - c_ex)), np.max(np.abs(s_got.astype(np.float64) - s_ex))))
        max_ulp = int(max(np.max(_ulp_diff_f32(c_got, c_ex)), np.max(_ulp_diff_f32(s_got, s_ex))))
        assert max_abs <= 1e-7, f"{name}: max_abs={max_abs:.4e} > 1e-7"
        assert max_ulp <= 2, f"{name}: max_ulp={max_ulp} > 2"

        # Exact identity at pos == 0
        idx0 = int(np.where(pos_all == 0)[0][0])
        np.testing.assert_array_equal(c_got[idx0], np.ones_like(c_got[idx0]))
        np.testing.assert_array_equal(s_got[idx0], np.zeros_like(s_got[idx0]))

    # Partial-RoPE zero sentinel lanes must be exact identity (cos == 1, sin == 0) at all positions.
    c_p, s_p = rope_q064_cos_sin_cpu(pos_all, w32_partial)
    np.testing.assert_array_equal(c_p[:, 32:], np.ones((len(pos_all), 32), dtype=np.float32))
    np.testing.assert_array_equal(s_p[:, 32:], np.zeros((len(pos_all), 32), dtype=np.float32))


def test_rope_q064_cpu_cardinals_and_quadrant_boundaries() -> None:
    """Verify exact cardinal multiples (0, pi/2, pi, 3pi/2) have error <= 1e-15 (0 ULP) and boundaries <= 1e-7."""
    # Exact cardinal steps: w = k * 2^62 -> pos = 0, 1, 2, 3, -1, 1_048_575 hit exact cardinals.
    card_w64 = np.array([0, 1 << 62, 1 << 63, 3 << 62], dtype=np.uint64)
    card_w32 = np.empty((2 * len(card_w64),), dtype=np.uint32)
    card_w32[0::2] = (card_w64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    card_w32[1::2] = (card_w64 >> np.uint64(32)).astype(np.uint32)

    pos = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4, 131_072, 131_073, 1_048_575, 1_048_576], dtype=np.int32)
    c_got, s_got = rope_q064_cos_sin_cpu(pos, card_w32)
    with np.errstate(over="ignore"):
        prods = pos.astype(np.int64).astype(np.uint64)[:, None] * card_w64[None, :]
    c_ex, s_ex = _exact_oracle_from_prod_u64(prods)
    max_abs = float(max(np.max(np.abs(c_got.astype(np.float64) - c_ex)), np.max(np.abs(s_got.astype(np.float64) - s_ex))))
    assert max_abs == 0.0, f"exact cardinals drifted: {max_abs}"

    # Near-cardinal +/- 100 Q0.64 ULP (using pos=1 with raw prod values packed into w_u32)
    offs = np.arange(-100, 101, dtype=np.int64)
    near_card = np.concatenate([np.uint64(b) + offs.astype(np.uint64) for b in (0, 1 << 62, 1 << 63, 3 << 62)])
    nc_u32 = np.empty((2 * len(near_card),), dtype=np.uint32)
    nc_u32[0::2] = (near_card & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    nc_u32[1::2] = (near_card >> np.uint64(32)).astype(np.uint32)
    c_nc, s_nc = rope_q064_cos_sin_cpu(np.array([1], dtype=np.int32), nc_u32)
    c_nc_ex, s_nc_ex = _exact_oracle_from_prod_u64(near_card)
    nc_abs = float(max(np.max(np.abs(c_nc[0].astype(np.float64) - c_nc_ex)), np.max(np.abs(s_nc[0].astype(np.float64) - s_nc_ex))))
    nc_ulp = int(max(np.max(_ulp_diff_f32(c_nc[0], c_nc_ex)), np.max(_ulp_diff_f32(s_nc[0], s_nc_ex))))
    assert nc_abs <= 1e-15, f"near-cardinals max_abs={nc_abs:.4e} > 1e-15"
    assert nc_ulp == 0, f"near-cardinals max_ulp={nc_ulp} != 0"

    # Quadrant boundaries +/- pi/4, +/- 3pi/4 +/- 100 Q0.64 ULP
    near_bnd = np.concatenate([np.uint64(b) + offs.astype(np.uint64) for b in (1 << 61, 3 << 61, 5 << 61, 7 << 61)])
    nb_u32 = np.empty((2 * len(near_bnd),), dtype=np.uint32)
    nb_u32[0::2] = (near_bnd & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    nb_u32[1::2] = (near_bnd >> np.uint64(32)).astype(np.uint32)
    c_nb, s_nb = rope_q064_cos_sin_cpu(np.array([1], dtype=np.int32), nb_u32)
    c_nb_ex, s_nb_ex = _exact_oracle_from_prod_u64(near_bnd)
    nb_abs = float(max(np.max(np.abs(c_nb[0].astype(np.float64) - c_nb_ex)), np.max(np.abs(s_nb[0].astype(np.float64) - s_nb_ex))))
    nb_ulp = int(max(np.max(_ulp_diff_f32(c_nb[0], c_nb_ex)), np.max(_ulp_diff_f32(s_nb[0], s_nb_ex))))
    assert nb_abs <= 1e-7, f"quadrant boundaries max_abs={nb_abs:.4e} > 1e-7"
    assert nb_ulp <= 1, f"quadrant boundaries max_ulp={nb_ulp} > 1"


def test_rope_q064_w_u32_abi_compat_with_qwen4_and_header_invariants() -> None:
    """Verify 100% `w_u32` ABI compatibility with `fast_qwen4.qsa` and MSL header invariants."""
    import mlx.core as mx
    from fast_qwen4 import qsa

    for dims in (0, 2, 64, 128):
        for theta in (0.1, 10_000.0, 10_000_000.0):
            inv_q, w64_q, w32_q = qsa._rope_phase_inc_tables(dims, theta)
            inv_s, w64_s, w32_s = build_standard_rope_q064_table(dims, theta, exact_decimal=True)
            np.testing.assert_array_equal(np.array(w32_q, dtype=np.uint32), w32_s)
            np.testing.assert_array_equal(np.array(w64_q, dtype=np.uint64), w64_s)
            np.testing.assert_array_equal(unpack_w_u32_to_u64(w32_s), w64_s)
            np.testing.assert_array_equal(np.array(inv_q, dtype=np.float32), inv_s.astype(np.float32))
            rot = qsa.Qwen4RotaryEmbedding(dims, theta=theta)
            np.testing.assert_array_equal(np.array(rot._phase_inc_u32, dtype=np.uint32), w32_s)
            assert rot._phase_inc_u32.dtype == mx.uint32
            assert rot._phase_inc_u32.shape == (dims,)

    # Header must expose all 3 address spaces, exact quadrant fold, and zero SFU calls.
    for sig in (
        "rope_q064_load_w_u64(const device uint*",
        "rope_q064_load_w_u64(const constant uint*",
        "rope_q064_load_w_u64(const threadgroup uint*",
        "rope_q064_load_step2(const device uint*",
        "rope_q064_load_step2(const constant uint*",
        "rope_q064_load_step2(const threadgroup uint*",
        "rope_q064_sincos_i32",
        "rope_q064_sincos_u64",
        "as_type<long>(prod << 2) >> 2",
        "metal::precise::fma(u, ROPE_Q064_S1_HI, u * ps)",
    ):
        assert sig in ROPE_Q064_MSL_HEADER, f"Missing expected symbol in ROPE_Q064_MSL_HEADER: {sig}"
    assert "sincos(" not in ROPE_Q064_MSL_HEADER
    assert "cospi(" not in ROPE_Q064_MSL_HEADER
    assert "biased << 2" not in ROPE_Q064_MSL_HEADER


def test_rope_q064_mlx_cpu_and_migrated_site_helpers() -> None:
    """Verify MLX CPU fallback (`per_freq=False/True`, 64-bit pos, empty) and Part A site helpers on CPU."""
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        inv_f64, _, w32_np = build_standard_rope_q064_table(64, 10_000_000.0, exact_decimal=True)
        w32_mx = mx.array(w32_np, dtype=mx.uint32)

        # Broadcast int32 + int64 + uint64 (> 2^31)
        pos_i32 = np.array([[0, 131_072, 262_144, 1_048_576], [-17, -131_072, 1, 524_288]], dtype=np.int32)
        c_mx, s_mx = rope_q064_cos_sin(mx.array(pos_i32, dtype=mx.int32), w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(c_mx, s_mx)
        c_ex, s_ex = _exact_decimal_oracle_cos_sin(pos_i32, inv_f64)
        c_got = np.array(c_mx, dtype=np.float32)
        s_got = np.array(s_mx, dtype=np.float32)
        assert max(np.max(np.abs(c_got.astype(np.float64) - c_ex)), np.max(np.abs(s_got.astype(np.float64) - s_ex))) <= 1e-7
        assert max(int(np.max(_ulp_diff_f32(c_got, c_ex))), int(np.max(_ulp_diff_f32(s_got, s_ex)))) <= 2

        pos_u64 = np.array([0, 1_048_576, (1 << 31) + 777, (1 << 35) + 13], dtype=np.uint64)
        c64_mx, s64_mx = rope_q064_cos_sin(mx.array(pos_u64, dtype=mx.uint64), w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(c64_mx, s64_mx)
        c64_ex, s64_ex = _exact_decimal_oracle_cos_sin(pos_u64, inv_f64)
        assert max(
            np.max(np.abs(np.array(c64_mx, dtype=np.float64) - c64_ex)),
            np.max(np.abs(np.array(s64_mx, dtype=np.float64) - s64_ex)),
        ) <= 1e-7
        # At 2^40 (1.1T tokens), Q0.64 0.5-ULP step quantization contributes <= 0.5*2pi*2^-64*2^40 ~= 1.87e-7 rad.
        pos_1t = np.array([(1 << 40) + 13], dtype=np.uint64)
        c1t_mx, s1t_mx = rope_q064_cos_sin(mx.array(pos_1t, dtype=mx.uint64), w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(c1t_mx, s1t_mx)
        c1t_ex, s1t_ex = _exact_decimal_oracle_cos_sin(pos_1t, inv_f64)
        assert max(
            np.max(np.abs(np.array(c1t_mx, dtype=np.float64) - c1t_ex)),
            np.max(np.abs(np.array(s1t_mx, dtype=np.float64) - s1t_ex)),
        ) <= 3e-7

        # per_freq=True with T == half (32 == 32) must not confuse axes
        pf_pos = np.arange(2 * 32 * 32, dtype=np.int32).reshape(2, 32, 32) + 131_072
        c_pf, s_pf = rope_q064_cos_sin(mx.array(pf_pos), w32_mx, out_dtype=mx.float32, per_freq=True)  # guard: allow-fp32
        c_pf_np, s_pf_np = rope_q064_cos_sin_cpu(pf_pos, w32_np, out_dtype=np.float32, per_freq=True)
        mx.eval(c_pf, s_pf)
        assert c_pf.shape == (2, 32, 32)
        assert np.max(np.abs(np.array(c_pf) - c_pf_np)) <= 1e-7
        assert np.max(np.abs(np.array(s_pf) - s_pf_np)) <= 1e-7

        # Empty shapes
        c_e, s_e = rope_q064_cos_sin(mx.zeros((2, 0), dtype=mx.int32), w32_mx, out_dtype=mx.bfloat16)
        assert c_e.shape == (2, 0, 32) and c_e.dtype == mx.bfloat16 and s_e.shape == (2, 0, 32)

        # Site 3: fast-qwen3 precompute_rope_trig
        from fast_qwen3.model import FastQwen3Model

        stub = FastQwen3Model.__new__(FastQwen3Model)
        stub.cfg = SimpleNamespace(rot_dims=64, rope_theta=10_000_000.0)
        stub._inv_freq = mx.array(inv_f64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        pos_q3 = np.array([[0, 131_072, 262_144, 1_048_576]], dtype=np.int32)
        c_q3, s_q3 = stub.precompute_rope_trig(mx.array(pos_q3, dtype=mx.int32))
        mx.eval(c_q3, s_q3)
        assert c_q3.shape == (1, 1, 4, 32) and c_q3.dtype == mx.bfloat16
        c_q3_ex, s_q3_ex = _exact_decimal_oracle_cos_sin(pos_q3, inv_f64)
        want_c_bf = np.array(mx.array(c_q3_ex.astype(np.float32), dtype=mx.bfloat16).astype(mx.float32))  # guard: allow-fp32
        want_s_bf = np.array(mx.array(s_q3_ex.astype(np.float32), dtype=mx.bfloat16).astype(mx.float32))  # guard: allow-fp32
        np.testing.assert_allclose(np.array(c_q3[:, 0].astype(mx.float32)), want_c_bf, rtol=1e-2, atol=1e-2)  # guard: allow-fp32
        np.testing.assert_allclose(np.array(s_q3[:, 0].astype(mx.float32)), want_s_bf, rtol=1e-2, atol=1e-2)  # guard: allow-fp32

        # Site 4: qwen35_vision precompute_mrope_trig (integer Q0.64 + fractional float32 fallback)
        from fast_shared.qwen35_vision import compute_mrope_position_selector, precompute_mrope_trig

        pos_3d = np.stack(
            [
                np.array([[0, 131_072, 262_144, 1_048_576]], dtype=np.int32),
                np.array([[0, 131_073, 262_145, 1_048_577]], dtype=np.int32),
                np.array([[0, 131_074, 262_146, 1_048_578]], dtype=np.int32),
            ],
            axis=0,
        )
        c_v, s_v = precompute_mrope_trig(mx.array(pos_3d), rot_dims=64, rope_theta=10_000_000.0, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(c_v, s_v)
        assert c_v.shape == (1, 1, 4, 32)
        sel = np.array(compute_mrope_position_selector((11, 11, 10), 32), dtype=np.int32)
        sel_pos = pos_3d[sel].transpose(1, 2, 0)
        c_v_ref, s_v_ref = rope_q064_cos_sin_cpu(sel_pos, w32_np, per_freq=True)
        assert float(np.max(np.abs(np.array(c_v[:, 0]) - c_v_ref))) <= 1e-7
        assert float(np.max(np.abs(np.array(s_v[:, 0]) - s_v_ref))) <= 1e-7

        # Fractional float32 positions still supported verbatim
        pos_frac = np.array([[[2.0, 6.5]], [[2.0, 11.5]], [[2.0, 16.5]]], dtype=np.float32)
        c_fr, s_fr = precompute_mrope_trig(mx.array(pos_frac), rot_dims=64, rope_theta=10_000_000.0, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(c_fr, s_fr)
        assert c_fr.shape == (1, 1, 2, 32) and bool(mx.all(mx.isfinite(c_fr)).item())

        # Site 5: kev_mlx _precompute_partial_rope_trig_q064
        from fast_decision_models.kev_mlx import _precompute_partial_rope_trig_q064

        c_k, s_k = _precompute_partial_rope_trig_q064(
            mx, mx.array(pos_q3, dtype=mx.int32), w32_mx, stub._inv_freq
        )
        mx.eval(c_k, s_k)
        assert c_k.shape == (1, 1, 4, 32) and c_k.dtype == mx.bfloat16
        np.testing.assert_array_equal(np.array(c_k.view(mx.uint16)), np.array(c_q3.view(mx.uint16)))
        np.testing.assert_array_equal(np.array(s_k.view(mx.uint16)), np.array(s_q3.view(mx.uint16)))
    finally:
        mx.set_default_device(prev)


def test_rope_q064_cpu_only_env_float64_negative_stride_and_cache_coherence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression tests for CPU-only env truthiness, mx.float64 without default-device switch,
    negative-strided NumPy mixed inputs, and fast-qwen3/fast-gpt-oss cache coherence."""
    import mlx.core as mx
    import fast_shared.rope_q064 as rq

    inv_f64, _, w32_np = build_standard_rope_q064_table(64, 10_000_000.0, exact_decimal=True)
    pos_np = np.array([[0, 131_072, 262_144, 1_048_576], [-17, 1, 4_096, 524_288]], dtype=np.int32)
    c_ref, s_ref = rope_q064_cos_sin_cpu(pos_np, w32_np, out_dtype=np.float32)

    # 1. FAST_SILICON_CPU_ONLY truthy variants + MLX inputs + mx.float64 WITHOUT mx.set_default_device(mx.cpu)
    monkeypatch.delenv("MLX_DEFAULT_DEVICE", raising=False)
    for flag in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("FAST_SILICON_CPU_ONLY", flag)
        assert rq._cpu_only_env() is True

        # Ensure Metal kernel builder is never invoked under CPU-only env
        def _forbid_metal(*_a, **_kw):
            raise AssertionError("Metal kernel must not be invoked when FAST_SILICON_CPU_ONLY is truthy")

        with monkeypatch.context() as mp_inner:
            mp_inner.setattr(rq, "_cos_sin_metal_kernel", _forbid_metal)
            with mx.stream(mx.cpu):
                w32_mx = mx.array(w32_np, dtype=mx.uint32)
                pos_mx = mx.array(pos_np, dtype=mx.int32)
            c_f32, s_f32 = rope_q064_cos_sin(pos_mx, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
            c_f64, s_f64 = rope_q064_cos_sin(pos_mx, w32_mx, out_dtype=mx.float64)
            c_emp64, s_emp64 = rope_q064_cos_sin(
                mx.zeros((2, 0), dtype=mx.int32, stream=mx.cpu), w32_mx, out_dtype=mx.float64
            )
            mx.eval(c_f32, s_f32, c_f64, s_f64, c_emp64, s_emp64)
            assert c_f64.dtype == mx.float64 and s_f64.dtype == mx.float64
            assert c_emp64.shape == (2, 0, 32) and c_emp64.dtype == mx.float64
            assert float(np.max(np.abs(np.array(c_f32) - c_ref))) <= 1e-7
            assert float(np.max(np.abs(np.array(s_f32) - s_ref))) <= 1e-7
            assert float(np.max(np.abs(np.array(c_f64) - c_ref.astype(np.float64)))) <= 1e-7
            assert float(np.max(np.abs(np.array(s_f64) - s_ref.astype(np.float64)))) <= 1e-7

    # Also verify out_dtype=mx.float64 works even with FAST_SILICON_CPU_ONLY=0 and default device untouched
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "0")
    assert rq._cpu_only_env() is False
    with mx.stream(mx.cpu):
        w32_mx = mx.array(w32_np, dtype=mx.uint32)
        pos_mx = mx.array(pos_np, dtype=mx.int32)
    c64_auto, s64_auto = rope_q064_cos_sin(pos_mx, w32_mx, out_dtype=mx.float64)
    c64_emp, s64_emp = rope_q064_cos_sin(
        mx.zeros((1, 0), dtype=mx.int32, stream=mx.cpu), w32_mx, out_dtype=mx.float64
    )
    mx.eval(c64_auto, s64_auto, c64_emp, s64_emp)
    assert c64_auto.dtype == mx.float64 and c64_emp.dtype == mx.float64
    assert float(np.max(np.abs(np.array(c64_auto) - c_ref.astype(np.float64)))) <= 1e-7

    # 2. Negative-strided NumPy mixed inputs (`pos[::-1, ::2]` with MLX `w_u32` and vice versa)
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    pos_neg_stride = pos_np[::-1, ::2]
    assert not pos_neg_stride.flags["C_CONTIGUOUS"]
    c_ns, s_ns = rope_q064_cos_sin(pos_neg_stride, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
    c_ns_ref, s_ns_ref = rope_q064_cos_sin_cpu(pos_neg_stride, w32_np, out_dtype=np.float32)
    mx.eval(c_ns, s_ns)
    assert float(np.max(np.abs(np.array(c_ns) - c_ns_ref))) <= 1e-7
    assert float(np.max(np.abs(np.array(s_ns) - s_ns_ref))) <= 1e-7

    w32_strided = np.stack([w32_np, w32_np], axis=1)[:, 0]  # non-contiguous view of w32_np
    assert not w32_strided.flags["C_CONTIGUOUS"]
    c_ws, s_ws = rope_q064_cos_sin(pos_mx, w32_strided, out_dtype=mx.float32)  # guard: allow-fp32
    mx.eval(c_ws, s_ws)
    assert float(np.max(np.abs(np.array(c_ws) - c_ref))) <= 1e-7
    assert float(np.max(np.abs(np.array(s_ws) - s_ref))) <= 1e-7

    # 3. fast-qwen3 precompute_rope_trig: partial cfg guard + _inv_freq replacement cache coherence
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from fast_qwen3.model import FastQwen3Model

        # Partial cfg (missing rot_dims / rope_theta) must not raise AttributeError
        stub_partial = FastQwen3Model.__new__(FastQwen3Model)
        stub_partial.cfg = SimpleNamespace()
        stub_partial._inv_freq = mx.array(inv_f64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        p_t = mx.array([[0, 17, 131_072]], dtype=mx.int32)
        cp, sp = stub_partial.precompute_rope_trig(p_t)
        mx.eval(cp, sp)
        assert cp.shape == (1, 1, 3, 32) and cp.dtype == mx.bfloat16

        # Replacing _inv_freq after caching must invalidate _rope_w_u32
        stub_coh = FastQwen3Model.__new__(FastQwen3Model)
        stub_coh.cfg = SimpleNamespace(rot_dims=64, rope_theta=10_000_000.0)
        stub_coh._inv_freq = mx.array(inv_f64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        c_before, s_before = stub_coh.precompute_rope_trig(p_t)
        mx.eval(c_before, s_before)

        alt_inv_f64 = build_standard_inv_freq_f64(64, 10_000.0)
        stub_coh._inv_freq = mx.array(alt_inv_f64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        c_after, s_after = stub_coh.precompute_rope_trig(p_t)
        mx.eval(c_after, s_after)
        assert not np.array_equal(np.array(c_before.view(mx.uint16)), np.array(c_after.view(mx.uint16)))
        _, w32_alt = build_rope_q064_table(alt_inv_f64.astype(np.float32).astype(np.float64), exact_decimal=True)
        c_alt_ref, s_alt_ref = rope_q064_cos_sin(p_t, mx.array(w32_alt, dtype=mx.uint32), out_dtype=mx.bfloat16)
        mx.eval(c_alt_ref, s_alt_ref)
        np.testing.assert_array_equal(np.array(c_after[:, 0].view(mx.uint16)), np.array(c_alt_ref.view(mx.uint16)))
        np.testing.assert_array_equal(np.array(s_after[:, 0].view(mx.uint16)), np.array(s_alt_ref.view(mx.uint16)))

        # 4. fast-gpt-oss _get_rope_w_u32 prefers exact config-derived YaRN table over FP32 rope_freqs
        from fast_gpt_oss.model import FastGptOssModel, GptOssConfig, make_yarn_rope_q064_np

        cfg = GptOssConfig()
        _, w32_exact, _ = make_yarn_rope_q064_np(
            dims=cfg.head_dim,
            base=cfg.rope_theta,
            factor=cfg.rope_factor,
            orig_ctx=cfg.rope_orig_ctx,
            beta_fast=cfg.rope_beta_fast,
            beta_slow=cfg.rope_beta_slow,
        )
        m_cfg = FastGptOssModel.__new__(FastGptOssModel)
        m_cfg.config = cfg
        m_cfg.hd = cfg.head_dim
        m_cfg.rope_freqs = mx.ones((cfg.head_dim // 2,), dtype=mx.float32)  # guard: allow-fp32
        got_cfg_w = m_cfg._get_rope_w_u32()
        mx.eval(got_cfg_w)
        np.testing.assert_array_equal(np.array(got_cfg_w, dtype=np.uint32), w32_exact)

        # Config-less test stub still falls back to rope_freqs cleanly
        m_stub = FastGptOssModel.__new__(FastGptOssModel)
        m_stub.rope_freqs = mx.ones((32,), dtype=mx.float32)  # guard: allow-fp32
        got_stub_w = m_stub._get_rope_w_u32()
        mx.eval(got_stub_w)
        assert got_stub_w.dtype == mx.uint32 and got_stub_w.shape == (64,)
    finally:
        mx.set_default_device(prev)


def test_qwen3_precompute_rope_trig_fp64_restoration_and_none_inv_freq() -> None:
    """Mutating & restoring `FastQwen3Model._inv_freq` must recover exact FP64/Decimal `<= 1e-7` at 1M,
    and `cur_inv is None` must fall back to `cfg` cleanly or raise `ValueError` when `cfg` lacks RoPE fields."""
    import mlx.core as mx
    from fast_qwen3.model import FastQwen3Model

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rot_dims = 64
        rope_theta = 10_000_000.0
        inv_f64, _, w32_exact = build_standard_rope_q064_table(rot_dims, rope_theta, exact_decimal=True)
        pos_1m_np = np.array([[1_048_576]], dtype=np.int32)
        pos_1m_mx = mx.array(pos_1m_np, dtype=mx.int32)
        c_ex, s_ex = _exact_decimal_oracle_cos_sin(pos_1m_np, inv_f64)

        # Control: widening FP32 inv_freq to FP64 loses precision (> 1e-2 drift at pos=1_048_576)
        _, w32_f32_widened = build_rope_q064_table(inv_f64.astype(np.float32).astype(np.float64), exact_decimal=True)
        c_bad, s_bad = rope_q064_cos_sin_cpu(pos_1m_np, w32_f32_widened, out_dtype=np.float32)
        bad_err = float(max(np.max(np.abs(c_bad.astype(np.float64) - c_ex)), np.max(np.abs(s_bad.astype(np.float64) - s_ex))))
        assert bad_err > 1e-2, f"Expected > 1e-2 FP32-widened drift at 1M, got {bad_err:.4e}"

        # 1. Initial call caches exact Decimal table
        stub = FastQwen3Model.__new__(FastQwen3Model)
        stub.cfg = SimpleNamespace(rot_dims=rot_dims, rope_theta=rope_theta)
        stub._inv_freq = mx.array(inv_f64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        c_init, s_init = stub.precompute_rope_trig(pos_1m_mx)
        mx.eval(c_init, s_init, stub._rope_w_u32)
        np.testing.assert_array_equal(np.array(stub._rope_w_u32, dtype=np.uint32), w32_exact)

        # 2. Mutate _inv_freq to custom schedule (non-cfg theta)
        alt_inv = build_standard_inv_freq_f64(rot_dims, 10_000.0)
        stub._inv_freq = mx.array(alt_inv.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        c_mut, s_mut = stub.precompute_rope_trig(pos_1m_mx)
        mx.eval(c_mut, s_mut, stub._rope_w_u32)
        assert not np.array_equal(np.array(stub._rope_w_u32, dtype=np.uint32), w32_exact)

        # 3. Restore _inv_freq to a FRESH FP32 array matching standard cfg values -> must recover exact FP64/Decimal!
        stub._inv_freq = mx.array(inv_f64.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        c_rest, s_rest = stub.precompute_rope_trig(pos_1m_mx)
        mx.eval(c_rest, s_rest, stub._rope_w_u32)
        np.testing.assert_array_equal(np.array(stub._rope_w_u32, dtype=np.uint32), w32_exact)
        np.testing.assert_array_equal(np.array(c_rest.view(mx.uint16)), np.array(c_init.view(mx.uint16)))
        np.testing.assert_array_equal(np.array(s_rest.view(mx.uint16)), np.array(s_init.view(mx.uint16)))

        c_f32_rest, s_f32_rest = rope_q064_cos_sin(pos_1m_mx, stub._rope_w_u32, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(c_f32_rest, s_f32_rest)
        rest_err = float(
            max(
                np.max(np.abs(np.array(c_f32_rest, dtype=np.float64) - c_ex)),
                np.max(np.abs(np.array(s_f32_rest, dtype=np.float64) - s_ex)),
            )
        )
        assert rest_err <= 1e-7, f"Restored _inv_freq lost FP64/Decimal precision at 1M: err={rest_err:.4e}"

        # 4a. Setting _inv_freq = None AFTER caching an alternate table falls back cleanly to exact cfg FP64
        stub._inv_freq = mx.array(alt_inv.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        stub.precompute_rope_trig(pos_1m_mx)
        stub._inv_freq = None
        c_none_cfg, s_none_cfg = stub.precompute_rope_trig(pos_1m_mx)
        mx.eval(c_none_cfg, s_none_cfg, stub._rope_w_u32)
        np.testing.assert_array_equal(np.array(stub._rope_w_u32, dtype=np.uint32), w32_exact)
        np.testing.assert_array_equal(np.array(c_none_cfg.view(mx.uint16)), np.array(c_init.view(mx.uint16)))
        np.testing.assert_array_equal(np.array(s_none_cfg.view(mx.uint16)), np.array(s_init.view(mx.uint16)))

        # 4b. Fresh stub with valid cfg and no _inv_freq attribute works cleanly
        stub_no_inv = FastQwen3Model.__new__(FastQwen3Model)
        stub_no_inv.cfg = SimpleNamespace(rot_dims=rot_dims, rope_theta=rope_theta)
        c_no_inv, s_no_inv = stub_no_inv.precompute_rope_trig(pos_1m_mx)
        mx.eval(c_no_inv, s_no_inv, stub_no_inv._rope_w_u32)
        np.testing.assert_array_equal(np.array(stub_no_inv._rope_w_u32, dtype=np.uint32), w32_exact)
        np.testing.assert_array_equal(np.array(c_no_inv.view(mx.uint16)), np.array(c_init.view(mx.uint16)))

        # 4c. _inv_freq is None AND cfg is missing or lacks rot_dims/rope_theta -> clear ValueError
        for bad_cfg in (None, SimpleNamespace(), SimpleNamespace(rot_dims=None, rope_theta=10_000.0)):
            stub_bad = FastQwen3Model.__new__(FastQwen3Model)
            stub_bad.cfg = bad_cfg
            stub_bad._inv_freq = None
            with pytest.raises(ValueError, match="precompute_rope_trig"):
                stub_bad.precompute_rope_trig(pos_1m_mx)
    finally:
        mx.set_default_device(prev)


def test_rope_q064_mixed_0d_scalar_preserves_rank() -> None:
    """0-D NumPy/Python `pos` mixed with MLX `w_u32` must preserve shape `(half,)` (never promoted to `(1, half)`),
    `per_freq=True` with `half=1` must reject 0-D `pos`, and 0-D `w_u32` must report `shape=()`."""
    import mlx.core as mx

    _, _, w32 = build_standard_rope_q064_table(64, 10_000.0, exact_decimal=True)
    _, _, w32_1 = build_standard_rope_q064_table(2, 10_000.0, exact_decimal=True)
    c_cpu, s_cpu = rope_q064_cos_sin_cpu(np.int32(131_072), w32, out_dtype=np.float32)
    assert c_cpu.shape == (32,) and s_cpu.shape == (32,)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        w32_mx = mx.array(w32, dtype=mx.uint32)
        w32_1_mx = mx.array(w32_1, dtype=mx.uint32)
        for pos_0d in (np.int32(131_072), 131_072, mx.array(131_072, dtype=mx.int32)):
            c_mx, s_mx = rope_q064_cos_sin(pos_0d, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
            mx.eval(c_mx, s_mx)
            assert c_mx.shape == (32,) and s_mx.shape == (32,)
            np.testing.assert_allclose(np.array(c_mx), c_cpu, atol=1e-7, rtol=0.0)
            np.testing.assert_allclose(np.array(s_mx), s_cpu, atol=1e-7, rtol=0.0)

        with pytest.raises(ValueError, match=r"got \(\)"):
            rope_q064_cos_sin(np.int32(7), w32_1_mx, per_freq=True, out_dtype=mx.float32)  # guard: allow-fp32

        with pytest.raises(ValueError, match=r"shape=\(\)"):
            rope_q064_cos_sin(mx.array([7], dtype=mx.int32), np.uint32(0), out_dtype=mx.float32)  # guard: allow-fp32
    finally:
        mx.set_default_device(prev)


def test_rope_q064_rejects_lossy_host_w_u32_and_non_int_pos() -> None:
    """Host `w_u32` must reject non-uint32 arrays (`w_u64`, `inv_eff`, `float32`, `int32`, `bool_`)
    and out-of-range/bool Python sequences with `ValueError` (never silent truncation or raw `OverflowError`),
    while accepting valid `[0, 2^32-1]` Python lists and rejecting `bool` `pos` with `TypeError`."""
    import mlx.core as mx

    inv_eff, w_u64, w_u32 = build_standard_rope_q064_table(16, 10_000.0, exact_decimal=True)
    bad_tables: list[object] = [
        w_u64,
        inv_eff,
        np.array([float("nan"), 0.0], dtype=np.float32),
        np.array([-1, -2], dtype=np.int32),
        np.array([True, False], dtype=np.bool_),
        np.zeros((2, 2), dtype=np.uint32),
        [-1, -2],
        [0, 1 << 32],
        [0, 1 << 64],
        [True, 0],
        [1.5, 2.0],
        "ab",
    ]
    pos_np = np.array([0, 7], dtype=np.int32)
    for bad in bad_tables:
        with pytest.raises(ValueError):
            unpack_w_u32_to_u64(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rope_q064_cos_sin_cpu(pos_np, bad)

    # Valid Python list of uint32 ints works identically to ndarray
    c_list, s_list = rope_q064_cos_sin_cpu(pos_np, w_u32.tolist())
    c_arr, s_arr = rope_q064_cos_sin_cpu(pos_np, w_u32)
    np.testing.assert_array_equal(c_list, c_arr)
    np.testing.assert_array_equal(s_list, s_arr)

    # Empty Python list works cleanly
    c_emp, s_emp = rope_q064_cos_sin_cpu(pos_np, [])
    assert c_emp.shape == (2, 0) and s_emp.shape == (2, 0)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        pos_mx = mx.array(pos_np, dtype=mx.int32)
        w32_mx = mx.array(w_u32, dtype=mx.uint32)
        for bad in bad_tables:
            with pytest.raises(ValueError):
                rope_q064_cos_sin(pos_mx, bad, out_dtype=mx.float32)  # guard: allow-fp32

        # bool pos (host or MLX) must raise TypeError
        for bad_pos in (True, np.bool_(True), np.array([True, False], dtype=np.bool_), mx.array([True], dtype=mx.bool_)):
            with pytest.raises(TypeError, match="integer positions"):
                rope_q064_cos_sin(bad_pos, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32

        # Non-array mlx.* objects (e.g. mx.Dtype) must not be misclassified as MLX arrays and must raise TypeError cleanly
        with pytest.raises(TypeError, match="integer positions"):
            rope_q064_cos_sin(mx.int32, w32_mx, out_dtype=mx.float32)  # guard: allow-fp32
    finally:
        mx.set_default_device(prev)
