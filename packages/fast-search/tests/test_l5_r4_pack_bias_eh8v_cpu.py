"""Pure-CPU, zero-MLX regression tests for `fs-eh8v` Bugs 3 & 4 in `fast_search.codecs.l5`.

Covers:
  1. Zero-MLX isolation: importing and running `fast_search.codecs.l5` never loads `mlx`.
  2. Bug 3: `pack_l5_r4_codes_np` validates `L_5` parity (before dropping `z_tilde[:, :, 31] & 1`)
     and all field ranges (`z_tilde`, `half_bit`, `coset_idx`, `rm_msg`, `subgain_q6`,
     `compand_mode_bits`), failing closed with `ValueError` while keeping valid packs bit-exact.
  3. Bug 4: `encode_l5_r4` clips FP16 scale & bias to `[-65504.0, 65504.0]` in BOTH CPU paths
     and Metal MSL finalizer kernels, preventing `-inf` retrieval scores on unnormalized vectors
     with `||d|| > 362`, and fails closed with `ValueError` on non-finite input vectors.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from fast_search.codecs.l5 import (
    L5_DIM,
    L5_R4_WORDS_PER_128D,
    _l5_popcount_u32,
    _l5_vpack_tables,
    dequantize_l5_r4,
    encode_l5_r4,
    l5_r4_score_dense_cpu,
    pack_l5_r4_codes_np,
    unpack_l5_r4_codes_np,
)


def _gf32_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(5):
        if b & 1:
            res ^= a
        hi = a & 16
        a = (a << 1) & 31
        if hi:
            a ^= 0b00101
        b >>= 1
    return res


def _gf32_cube(x: int) -> int:
    return _gf32_mul(x, _gf32_mul(x, x))


_H_EBCH_11 = np.array(
    [0xFFFFFFFF]
    + [sum(((x >> b) & 1) << x for x in range(32)) for b in range(5)]
    + [sum(((_gf32_cube(x) >> b) & 1) << x for x in range(32)) for b in range(5)],
    dtype=np.uint32,
)


def _is_in_l5_gf32_oracle(pts: np.ndarray) -> np.ndarray:
    """Independent zero-LUT GF(32) `(1, x, x^3)` + `sum mod 8 == 0` `L_5` membership oracle."""
    p2 = np.asarray(pts, dtype=np.int64).reshape(-1, 32)
    low3 = (p2 & 7).astype(np.uint8)
    same_lsb = np.all((low3 & np.uint8(1)) == (low3[:, :1] & np.uint8(1)), axis=-1)
    sum_ok = (np.sum(low3, axis=-1, dtype=np.uint32) & np.uint32(7)) == np.uint32(0)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    b_mask = np.sum((((low3 >> np.uint8(1)) & np.uint8(1)).astype(np.uint32)) << shifts, axis=-1, dtype=np.uint32)
    ok = same_lsb & sum_ok
    for hk in _H_EBCH_11:
        ok &= (_l5_popcount_u32(b_mask & hk) & np.uint32(1)) == np.uint32(0)
    return ok.reshape(pts.shape[:-1])


def _make_valid_l5_fields(
    n_vecs: int,
    dim: int,
    *,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate random valid `L_5` `(z_tilde, half_bit, coset_idx, rm_msg)` fields satisfying exact parity."""
    rng = np.random.default_rng(seed)
    b = dim // L5_DIM
    z = rng.integers(0, 4, size=(n_vecs, b, L5_DIM), dtype=np.uint8)
    h = rng.integers(0, 2, size=(n_vecs, b), dtype=np.uint8)
    m = rng.integers(0, 32, size=(n_vecs, b), dtype=np.uint8)
    a = rng.integers(0, 65536, size=(n_vecs, b), dtype=np.uint16)

    tables = _l5_vpack_tables()
    a32 = a.astype(np.uint32)
    m32 = m.astype(np.uint32)
    c_mask = tables["rm_lo"][a32 & np.uint32(0xFF)] ^ tables["rm_hi"][(a32 >> np.uint32(8)) & np.uint32(0xFF)]
    u_m = tables["u_tab"][m32]
    p_mask = np.uint32(tables["p_mask"])
    t_par = ((p_mask >> m32) & np.uint32(1)) ^ (_l5_popcount_u32(c_mask & u_m) & np.uint32(1))
    shifts31 = np.arange(31, dtype=np.uint32)
    z_lsb_31 = np.sum((z[:, :, :31].astype(np.uint32) & np.uint32(1)) << shifts31, axis=-1, dtype=np.uint32)
    z31_lsb = ((_l5_popcount_u32(z_lsb_31) & np.uint32(1)) ^ t_par).astype(np.uint8)
    z[:, :, 31] = (z[:, :, 31] & np.uint8(2)) | z31_lsb
    return z, h, m, a


# ---------------------------------------------------------------------------
# 1. Zero-MLX CPU Isolation Check
# ---------------------------------------------------------------------------


def test_fast_search_l5_cpu_path_is_strictly_zero_mlx() -> None:
    """Importing and running `fast_search.codecs.l5` on CPU must never import `mlx`."""
    code = (
        "import os, sys, numpy as np\n"
        "os.environ['FAST_SILICON_CPU_ONLY'] = '1'\n"
        "os.environ['FAST_SEARCH_DISABLE_METAL'] = '1'\n"
        "from fast_search.codecs.l5 import encode_l5_r4, pack_l5_r4_codes_np, unpack_l5_r4_codes_np, l5_r4_score_dense_cpu\n"
        "rng = np.random.default_rng(9)\n"
        "d = (rng.standard_normal((4, 128)) * 40.0).astype(np.float32)\n"
        "codes, sb = encode_l5_r4(d, compand_mode='dg_55_75', use_metal=False)\n"
        "p_int, z, h, m, a, sg6 = unpack_l5_r4_codes_np(codes, dim=128)\n"
        "repacked = pack_l5_r4_codes_np(z, h, m, a, subgain_q6=(sg6 & 0x1F), compand_mode_bits=(sg6 >> 5))\n"
        "assert np.array_equal(codes, repacked)\n"
        "q = rng.standard_normal((2, 128)).astype(np.float32)\n"
        "sc = l5_r4_score_dense_cpu(q, np.zeros(2, dtype=np.float32), codes, sb, compand_mode='dg_55_75')\n"
        "assert np.all(np.isfinite(sb)) and np.all(np.isfinite(sc))\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["FAST_SEARCH_DISABLE_METAL"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Bug 3: `pack_l5_r4_codes_np` L_5 Parity & Field-Range Validation
# ---------------------------------------------------------------------------


def test_bug3_pack_l5_r4_codes_np_rejects_non_l5_parity_corruption() -> None:
    """Flipping any coordinate's LSB breaks `L_5` parity and must raise ValueError instead of silent ±4 shift."""
    z, h, m, a = _make_valid_l5_fields(4, 128, seed=301)

    # Valid pack round-trips bit-identically and passes independent GF(32) L_5 oracle
    packed = pack_l5_r4_codes_np(z, h, m, a)
    p_int, z_unp, h_unp, m_unp, a_unp, sg_unp = unpack_l5_r4_codes_np(packed, dim=128)
    np.testing.assert_array_equal(z_unp, z)
    np.testing.assert_array_equal(h_unp, h)
    np.testing.assert_array_equal(m_unp, m)
    np.testing.assert_array_equal(a_unp, a)
    np.testing.assert_array_equal(sg_unp, np.full((4, 2), 32, dtype=np.uint8))
    assert bool(np.all(_is_in_l5_gf32_oracle(p_int)))

    # Flipping lane 31 LSB (the exact dropped bit) must fail closed with ValueError
    for lane in (0, 15, 30, 31):
        z_bad = z.copy()
        z_bad[1, 2, lane] ^= np.uint8(1)
        with pytest.raises(ValueError, match="[Pp]arity"):
            pack_l5_r4_codes_np(z_bad, h, m, a)

    # Opt-out validate_l5=False still allows explicit bypass for callers that reconstruct lane 31
    z_bad31 = z.copy()
    z_bad31[0, 0, 31] ^= np.uint8(1)
    packed_bypass = pack_l5_r4_codes_np(z_bad31, h, m, a, validate_l5=False)
    np.testing.assert_array_equal(packed_bypass, packed)


def test_bug3_pack_l5_r4_codes_np_rejects_out_of_range_and_non_integer_fields() -> None:
    """Out-of-range positive, negative, or float fields must raise ValueError (zero silent bit truncation)."""
    z, h, m, a = _make_valid_l5_fields(2, 128, seed=302)
    q6_ok = np.array([[0, 63], [32, 15]], dtype=np.uint8)
    q5_ok = np.array([[0, 31], [16, 7]], dtype=np.uint8)
    mb_ok = np.array([[0, 1], [1, 0]], dtype=np.uint8)

    # Valid subgain_q6 and dual-grid packs succeed bit-identically
    p_none = pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q6_ok)
    _, z_u, h_u, m_u, a_u, sg_u = unpack_l5_r4_codes_np(p_none, dim=128)
    np.testing.assert_array_equal(z_u, z)
    np.testing.assert_array_equal(sg_u, q6_ok)

    p_dg = pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q5_ok, compand_mode_bits=mb_ok)
    _, z_dg, _, _, _, sg_dg = unpack_l5_r4_codes_np(p_dg, dim=128)
    np.testing.assert_array_equal(z_dg, z)
    np.testing.assert_array_equal(sg_dg, (mb_ok << 5) | q5_ok)

    # z_tilde out-of-range (4, 7, -1) and float dtype
    for bad_z in (4, 7, -1):
        z_oor = z.astype(np.int32).copy()
        z_oor[0, 0, 0] = bad_z
        with pytest.raises(ValueError, match="z_tilde"):
            pack_l5_r4_codes_np(z_oor, h, m, a)
        # Range validation must still apply when validate_l5=False
        with pytest.raises(ValueError, match="z_tilde"):
            pack_l5_r4_codes_np(z_oor, h, m, a, validate_l5=False)

    with pytest.raises(ValueError, match="integer dtype"):
        pack_l5_r4_codes_np(z.astype(np.float32), h, m, a)

    # half_bit out-of-range (2, -1)
    for bad_h in (2, -1):
        h_oor = h.astype(np.int32).copy()
        h_oor[0, 1] = bad_h
        with pytest.raises(ValueError, match="half_bit"):
            pack_l5_r4_codes_np(z, h_oor, m, a)

    # coset_idx out-of-range (32, -1)
    for bad_m in (32, -1):
        m_oor = m.astype(np.int32).copy()
        m_oor[1, 0] = bad_m
        with pytest.raises(ValueError, match="coset_idx"):
            pack_l5_r4_codes_np(z, h, m_oor, a)

    # rm_msg out-of-range (65536, -1)
    for bad_a in (65536, -1):
        a_oor = a.astype(np.int32).copy()
        a_oor[0, 3] = bad_a
        with pytest.raises(ValueError, match="rm_msg"):
            pack_l5_r4_codes_np(z, h, m, a_oor)

    # subgain_q6 out-of-range (64, 99, -1) when compand_mode_bits is None
    for bad_q in (64, 99, -1):
        q_oor = np.array([[bad_q, 32], [32, 32]], dtype=np.int32)
        with pytest.raises(ValueError, match="subgain_q6"):
            pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q_oor)

    # subgain_q6 out-of-range (32, -1) and compand_mode_bits out-of-range (2, -1) when dual-grid
    for bad_q5 in (32, -1):
        q5_oor = np.array([[bad_q5, 16], [16, 16]], dtype=np.int32)
        with pytest.raises(ValueError, match="\\[0, 31\\]"):
            pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q5_oor, compand_mode_bits=mb_ok)
    for bad_mb in (2, -1):
        mb_oor = np.array([[bad_mb, 0], [0, 1]], dtype=np.int32)
        with pytest.raises(ValueError, match="\\{0, 1\\}"):
            pack_l5_r4_codes_np(z, h, m, a, subgain_q6=q5_ok, compand_mode_bits=mb_oor)

    # Empty batch still works cleanly
    empty = pack_l5_r4_codes_np(z[:0], h[:0], m[:0], a[:0])
    assert empty.shape == (0, L5_R4_WORDS_PER_128D) and empty.dtype == np.uint32


# ---------------------------------------------------------------------------
# 3. Bug 4: `encode_l5_r4` FP16 Bias/Scale Clamping & Non-Finite Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compand_mode", ["none", "dg_55_75", "dg_65_75"])
@pytest.mark.parametrize("alpha_mode", ["1a", "4a"])
@pytest.mark.parametrize("dim", [128, 512])
def test_bug4_encode_l5_r4_clips_bias_and_scale_on_unnormalized_vectors(
    compand_mode: str,
    alpha_mode: str,
    dim: int,
) -> None:
    """Direct callers with `||d|| > 362` (and extreme `1e6` vectors) must get finite bias & scores (never -inf)."""
    rng = np.random.default_rng(401 + dim)
    # ||d|| ~ 450..900 -> -0.5 * ||d||^2 ~ -1e5..-4e5 < -65504 while s_f16 is small & finite!
    d_unnorm = (rng.standard_normal((6, dim)) * 40.0).astype(np.float32)
    # Row 5: extreme magnitude where BOTH s_opt > 65504 and bias < -65504
    d_unnorm[5] = (rng.standard_normal((dim,)) * 1e6).astype(np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        codes, sb = encode_l5_r4(
            d_unnorm,
            compand_mode=compand_mode,  # type: ignore[arg-type]
            alpha_mode=alpha_mode,  # type: ignore[arg-type]
            use_metal=False,
        )
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns]}"

    assert sb.shape == (6, 2) and sb.dtype == np.float16
    assert bool(np.all(np.isfinite(sb))), f"Non-finite (scale, bias) emitted: {sb}"
    # Unnormalized ||d|| > 362 rows must saturate bias cleanly at -65504.0 (never -inf)
    assert bool(np.all(sb[:, 1] >= np.float16(-65504.0)))
    assert bool(np.any(sb[:, 1] == np.float16(-65504.0)))
    assert float(sb[5, 0]) <= 65504.0 and float(sb[5, 0]) > 0.0

    # Both FastScan and NumPy dense scoring must produce finite scores (zero -inf poisoning)
    q = rng.standard_normal((3, dim)).astype(np.float32)
    q_const = np.zeros((3,), dtype=np.float32)
    sc_fs = l5_r4_score_dense_cpu(
        q, q_const, codes, sb, compand_mode=compand_mode, use_fastscan=True  # type: ignore[arg-type]
    )
    sc_np = l5_r4_score_dense_cpu(
        q, q_const, codes, sb, compand_mode=compand_mode, use_fastscan=False  # type: ignore[arg-type]
    )
    assert bool(np.all(np.isfinite(sc_fs))), f"FastScan emitted non-finite scores: {sc_fs}"
    assert bool(np.all(np.isfinite(sc_np))), f"NumPy fallback emitted non-finite scores: {sc_np}"

    # Dequantized vectors & biases must also be strictly finite
    d_hat, b_hat = dequantize_l5_r4(codes, sb, dim=dim, compand_mode=compand_mode)  # type: ignore[arg-type]
    assert bool(np.all(np.isfinite(d_hat))) and bool(np.all(np.isfinite(b_hat)))


@pytest.mark.parametrize("compand_mode", ["none", "dg_55_75", "dg_65_75"])
@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_bug4_encode_l5_r4_rejects_nonfinite_inputs(compand_mode: str, bad_val: float) -> None:
    """`encode_l5_r4` must fail closed with ValueError on NaN / ±Inf vectors."""
    rng = np.random.default_rng(402)
    d = rng.standard_normal((2, 128)).astype(np.float32)
    d[0, 3] = np.float32(bad_val)
    with pytest.raises(ValueError, match="finite"):
        encode_l5_r4(d, compand_mode=compand_mode, use_metal=False)  # type: ignore[arg-type]


def test_bug4_metal_finalize_kernels_clamp_fp16_scale_and_bias_in_msl() -> None:
    """Verify both Metal finalizer MSL kernels in `fast_search/codecs/l5.py` clamp s_h and b_h to [-65504, 65504]."""
    src_path = Path(__file__).resolve().parents[1] / "src" / "fast_search" / "codecs" / "l5.py"
    src = src_path.read_text(encoding="utf-8")
    assert src.count("half s_h = half(clamp(s_opt, -65504.0f, 65504.0f));") == 2
    assert src.count("half b_h = half(clamp(-0.5f * sf * sf * sum_g2yy, -65504.0f, 65504.0f));") == 2
    assert "half s_h = half(s_opt);" not in src
    assert "half b_h = half(-0.5f * sf * sf * sum_g2yy);" not in src
