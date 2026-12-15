"""Pure-CPU regression tests for `fs-ficg`: dead-channel (`H_ii <= 1e-12`) Viterbi floor (Part A),
wCVP L5-R4 / E8-2b dead-channel floor & alive-only mean (Part B), and sparseup / e8 / l5
alive-only damping & Cholesky resilience (Part C).
"""

from __future__ import annotations

import os
from typing import Iterator

import numpy as np
import pytest

from fast_shared import e8_lattice as e8l
from fast_shared import l5_lattice as l5l
from fast_shared import sparseup as sp
from fast_shared import weighted_cvp as wcvp
from fast_shared import xor_trellis_metal as xtm


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Part A: xor_trellis_metal.py — Mixed Active+Dead 128-Block Viterbi Floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dead_frac", [0.015625, 0.0625, 0.25])
def test_part_a_xort2_viterbi_dead_channel_floor_cuts_error_ge_95pct_cpu(dead_frac: float) -> None:
    """Mixed active+dead 128-blocks at mean_alive=8e-4 cut dead_rel_mse >=95% (<=0.15) at <=1.005x active H-MSE."""
    rng = np.random.default_rng(42)
    n_rows, k_dim = 64, 512
    w = (rng.standard_normal((n_rows, k_dim)) * 0.025).astype(np.float32)
    h_base = np.exp(rng.normal(np.log(4.2e-4), 0.7, size=k_dim)).astype(np.float64)

    dead_mask = np.zeros(k_dim, dtype=bool)
    per_blk = max(1, int(round(128 * dead_frac)))
    for b in range(k_dim // 128):
        dead_mask[b * 128 : b * 128 + per_blk] = True
    alive_mask = ~dead_mask

    h_dead = h_base.copy()
    h_dead[dead_mask] = 0.0

    # Verify _prepare_h_diag_blocks_np floors dead cols to dead_floor_frac * mean_alive (no 0.0 slots)
    om_vit, om_prob = xtm._prepare_h_diag_blocks_np(
        h_dead, orig_prefix=(n_rows,), k_dim=k_dim, n_g128=k_dim // 128
    )
    assert np.all(om_vit[0].reshape(-1)[dead_mask] > 0.0)
    assert np.allclose(np.sum(om_prob, axis=-1), 1.0, atol=1e-12)

    # Legacy behavior (dead_floor_frac=0.0) vs fixed default (dead_floor_frac=0.10)
    p_leg, m_leg = xtm.quantize_xor_trellis_weights(w, h_diag=h_dead, L=12, n_alpha=1, dead_floor_frac=0.0)
    w_leg = np.asarray(xtm.dequantize_xor_trellis_np(np.asarray(p_leg), np.asarray(m_leg), K=k_dim, L=12), dtype=np.float64)

    p_fix, m_fix = xtm.quantize_xor_trellis_weights(w, h_diag=h_dead, L=12, n_alpha=1)
    w_fix = np.asarray(xtm.dequantize_xor_trellis_np(np.asarray(p_fix), np.asarray(m_fix), K=k_dim, L=12), dtype=np.float64)

    w64 = w.astype(np.float64)
    dead_var = float(np.mean(w64[:, dead_mask] ** 2))
    dead_rel_leg = float(np.mean((w64[:, dead_mask] - w_leg[:, dead_mask]) ** 2)) / dead_var
    dead_rel_fix = float(np.mean((w64[:, dead_mask] - w_fix[:, dead_mask]) ** 2)) / dead_var
    drop_frac = 1.0 - dead_rel_fix / max(dead_rel_leg, 1e-30)

    alive_leg = float(np.mean(((w64[:, alive_mask] - w_leg[:, alive_mask]) ** 2) * h_base[alive_mask]))
    alive_fix = float(np.mean(((w64[:, alive_mask] - w_fix[:, alive_mask]) ** 2) * h_base[alive_mask]))
    alive_ratio = alive_fix / max(alive_leg, 1e-30)

    assert dead_rel_leg > 2.0, f"Expected legacy Viterbi garbage dump >2.0, got {dead_rel_leg:.4f}"
    assert dead_rel_fix <= 0.15, f"Fixed dead_rel_mse={dead_rel_fix:.4f} > 0.15"
    assert drop_frac >= 0.95, f"Dead rel-MSE drop={drop_frac:.4f} < 0.95"
    assert alive_ratio <= 1.005, f"Active H-MSE ratio={alive_ratio:.5f} > 1.005"


def test_part_a_xort2_all_dead_block_remains_uniform_and_pad_cols_stay_zero_cpu() -> None:
    """All-dead 128-block falls back cleanly to uniform 1.0 on valid cols while keeping tail pad cols 0.0."""
    # K=192 -> 2 blocks: block 0 has 128 valid cols (all dead); block 1 has 64 valid cols (all dead) + 64 pad cols
    h_all_dead = np.zeros((192,), dtype=np.float64)
    om_vit, om_prob = xtm._prepare_h_diag_blocks_np(h_all_dead, orig_prefix=(2,), k_dim=192, n_g128=2)
    assert np.all(om_vit[:, 0, :] == 1.0)
    assert np.all(om_vit[:, 1, :64] == 1.0)
    assert np.all(om_vit[:, 1, 64:] == 0.0)
    assert np.allclose(om_prob[:, 0, :], 1.0 / 128.0)
    assert np.allclose(om_prob[:, 1, :64], 1.0 / 64.0)
    assert np.all(om_prob[:, 1, 64:] == 0.0)

    # Mixed block 0 + all-dead block 1 (non-aligned K=192): pad cols remain strictly 0.0
    h_mix = np.zeros((192,), dtype=np.float64)
    h_mix[16:128] = 8e-4
    om_v2, om_p2 = xtm._prepare_h_diag_blocks_np(h_mix, orig_prefix=(2,), k_dim=192, n_g128=2)
    assert np.allclose(om_v2[:, 0, :16], xtm.DEFAULT_XORT_DEAD_FLOOR_FRAC * 8e-4)
    assert np.all(om_v2[:, 1, :64] == 1.0)
    assert np.all(om_v2[:, 1, 64:] == 0.0)
    assert np.all(om_p2[:, 1, 64:] == 0.0)

    with pytest.raises(ValueError, match="dead_floor_frac"):
        xtm._prepare_h_diag_blocks_np(h_mix, orig_prefix=(2,), k_dim=192, n_g128=2, dead_floor_frac=-0.1)


# ---------------------------------------------------------------------------
# Part B: weighted_cvp.py — Alive-Only Mean & Dead-Channel Floor
# ---------------------------------------------------------------------------


def test_part_b_validate_h_diag_alive_only_mean_and_dead_floor_cpu() -> None:
    """validate_h_diag computes alive-only mean_h (no dilution) and floors dead entries to 0.20*mean_alive."""
    h_raw = np.array([0.0, 1e-15, 2.0, 6.0], dtype=np.float64)  # alive = [2.0, 6.0], mean_alive = 4.0
    h_out = wcvp.validate_h_diag(h_raw, 4)
    assert h_out.dtype == np.float32
    expected_dead = wcvp.DEFAULT_H_DIAG_DEAD_FLOOR_FRAC * 4.0  # 0.20 * 4.0 = 0.8
    np.testing.assert_allclose(h_out, np.array([expected_dead, expected_dead, 2.0, 6.0], dtype=np.float32), rtol=1e-6)

    # Damping uses alive-only mean_h=4.0 (NOT diluted 2.0!)
    h_damped = wcvp.validate_h_diag(h_raw, 4, damp_ratio=0.05)
    np.testing.assert_allclose(h_damped[2:], np.array([2.0 + 0.2, 6.0 + 0.2], dtype=np.float32), rtol=1e-6)
    np.testing.assert_allclose(h_damped[:2], np.array([expected_dead, expected_dead], dtype=np.float32), rtol=1e-6)

    # All-dead falls back uniformly to eps
    h_zero = wcvp.validate_h_diag(np.zeros((16,), dtype=np.float32), 16)
    assert np.all(h_zero == np.float32(wcvp.DEFAULT_H_DIAG_EPS))

    # Rejects negative dead_floor_frac
    with pytest.raises(ValueError, match="dead_floor_frac"):
        wcvp.validate_h_diag(h_raw, 4, dead_floor_frac=-0.05)


def test_part_b_wcvp_l5_and_e8_dead_channel_parity_dump_eliminated_cpu() -> None:
    """wCVP L5-R4 drops dead_rel_mse >=60% and E8-2b drops >=40% with active H-MSE ratio <=1.02x."""
    rng = np.random.default_rng(123)
    n_rows, k_dim = 64, 512
    w = (rng.standard_normal((n_rows, k_dim)) * 0.025).astype(np.float32)
    h_base = np.exp(rng.normal(np.log(8.0e-4), 0.7, size=k_dim)).astype(np.float64)
    w64 = w.astype(np.float64)

    # 3.125% scattered dead channels (16/512)
    dead_3 = np.zeros(k_dim, dtype=bool)
    dead_3[rng.choice(k_dim, size=16, replace=False)] = True
    alive_3 = ~dead_3
    h_dead3 = h_base.copy()
    h_dead3[dead_3] = 0.0

    # E8-2b legacy (dead_floor_frac=0.0) vs fixed default (0.20)
    re_leg = wcvp.quantize_e8_weighted_cvp(
        w, h_dead3, bits=2, symmetric=True, use_esg=False, use_gpu=False, return_mlx=False, dead_floor_frac=0.0
    )
    re_fix = wcvp.quantize_e8_weighted_cvp(
        w, h_dead3, bits=2, symmetric=True, use_esg=False, use_gpu=False, return_mlx=False
    )
    we_leg = np.asarray(e8l.dequantize_e8_np(np.asarray(re_leg[0])[None, ...], np.asarray(re_leg[1])[None, ...], bits=2, symmetric=True), dtype=np.float64)[0]
    we_fix = np.asarray(e8l.dequantize_e8_np(np.asarray(re_fix[0])[None, ...], np.asarray(re_fix[1])[None, ...], bits=2, symmetric=True), dtype=np.float64)[0]

    e8_drop = 1.0 - float(np.mean((w64[:, dead_3] - we_fix[:, dead_3]) ** 2)) / float(np.mean((w64[:, dead_3] - we_leg[:, dead_3]) ** 2))
    e8_active_ratio = float(np.mean(((w64[:, alive_3] - we_fix[:, alive_3]) ** 2) * h_base[alive_3])) / float(np.mean(((w64[:, alive_3] - we_leg[:, alive_3]) ** 2) * h_base[alive_3]))
    assert e8_drop >= 0.40, f"E8-2b 3.125% dead MSE drop={e8_drop:.4f} < 0.40"
    assert e8_active_ratio <= 1.02, f"E8-2b 3.125% active H-MSE ratio={e8_active_ratio:.4f} > 1.02"

    # L5-R4 legacy (dead_floor_frac=0.0) vs fixed default (0.20)
    rl_leg = wcvp.quantize_l5_r4_weighted_cvp(
        w, h_dead3, symmetric=True, use_esg=False, use_gpu=False, return_mlx=False, dead_floor_frac=0.0
    )
    rl_fix = wcvp.quantize_l5_r4_weighted_cvp(
        w, h_dead3, symmetric=True, use_esg=False, use_gpu=False, return_mlx=False
    )
    wl_leg = np.asarray(l5l.dequantize_l5_fused_g64_np(np.asarray(rl_leg), box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)
    wl_fix = np.asarray(l5l.dequantize_l5_fused_g64_np(np.asarray(rl_fix), box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)

    l5_drop = 1.0 - float(np.mean((w64[:, dead_3] - wl_fix[:, dead_3]) ** 2)) / float(np.mean((w64[:, dead_3] - wl_leg[:, dead_3]) ** 2))
    l5_active_ratio = float(np.mean(((w64[:, alive_3] - wl_fix[:, alive_3]) ** 2) * h_base[alive_3])) / float(np.mean(((w64[:, alive_3] - wl_leg[:, alive_3]) ** 2) * h_base[alive_3]))
    assert l5_drop >= 0.60, f"L5-R4 3.125% dead MSE drop={l5_drop:.4f} < 0.60"
    assert l5_active_ratio <= 1.02, f"L5-R4 3.125% active H-MSE ratio={l5_active_ratio:.4f} > 1.02"

    # 12.5% scattered dead channels (64/512): E8-2b drops >=40% at <=1.02x active; L5-R4 cuts dead error substantially
    dead_12 = np.zeros(k_dim, dtype=bool)
    dead_12[rng.choice(k_dim, size=64, replace=False)] = True
    alive_12 = ~dead_12
    h_dead12 = h_base.copy()
    h_dead12[dead_12] = 0.0

    re12_leg = wcvp.quantize_e8_weighted_cvp(
        w, h_dead12, bits=2, symmetric=True, use_esg=False, use_gpu=False, return_mlx=False, dead_floor_frac=0.0
    )
    re12_fix = wcvp.quantize_e8_weighted_cvp(
        w, h_dead12, bits=2, symmetric=True, use_esg=False, use_gpu=False, return_mlx=False
    )
    we12_leg = np.asarray(e8l.dequantize_e8_np(np.asarray(re12_leg[0])[None, ...], np.asarray(re12_leg[1])[None, ...], bits=2, symmetric=True), dtype=np.float64)[0]
    we12_fix = np.asarray(e8l.dequantize_e8_np(np.asarray(re12_fix[0])[None, ...], np.asarray(re12_fix[1])[None, ...], bits=2, symmetric=True), dtype=np.float64)[0]
    e8_drop12 = 1.0 - float(np.mean((w64[:, dead_12] - we12_fix[:, dead_12]) ** 2)) / float(np.mean((w64[:, dead_12] - we12_leg[:, dead_12]) ** 2))
    e8_act12 = float(np.mean(((w64[:, alive_12] - we12_fix[:, alive_12]) ** 2) * h_base[alive_12])) / float(np.mean(((w64[:, alive_12] - we12_leg[:, alive_12]) ** 2) * h_base[alive_12]))
    assert e8_drop12 >= 0.40, f"E8-2b 12.5% dead MSE drop={e8_drop12:.4f} < 0.40"
    assert e8_act12 <= 1.02, f"E8-2b 12.5% active H-MSE ratio={e8_act12:.4f} > 1.02"


# ---------------------------------------------------------------------------
# Part C: sparseup.py, e8_lattice.py & l5_lattice.py Alive-Only Damping & Cholesky Resilience
# ---------------------------------------------------------------------------


def test_part_c_sparseup_pack_e8_block8_ldlq_resilient_to_zero_dead_and_indefinite_h_cpu() -> None:
    """sparseup.pack_e8_block8_ldlq succeeds with finite output on all-zero, 25% dead, and indefinite H_rot."""
    rng = np.random.default_rng(777)
    n_rows, k_dim = 32, 128
    w = (rng.standard_normal((n_rows, k_dim)) * 0.15).astype(np.float32)

    # 1. All-zero H_rot -> falls back to exact identity RTN (bit-identical to H_rot=None, no LinAlgError!)
    c_rtn, s_rtn = sp.pack_e8_block8_ldlq(w, None, bits=3, compand=False)
    c_zero, s_zero = sp.pack_e8_block8_ldlq(w, np.zeros((k_dim, k_dim), dtype=np.float64), bits=3, compand=False)
    assert np.array_equal(c_zero, c_rtn)
    assert np.array_equal(s_zero, s_rtn)
    assert np.all(np.isfinite(s_zero))

    # 2. 25% dead H_rot (32/128 zeroed channels) -> finite output, zero LinAlgError
    x = rng.standard_normal((256, k_dim)) * np.sqrt(4.0e-4)
    h_full = (2.0 / 256.0) * (x.T @ x)
    h_dead25 = h_full.copy()
    h_dead25[:32, :] = 0.0
    h_dead25[:, :32] = 0.0
    c_d25, s_d25 = sp.pack_e8_block8_ldlq(w, h_dead25, bits=2, compand=True, damp=0.05)
    assert c_d25.shape == (1, n_rows, k_dim // 16)
    assert np.all(np.isfinite(s_d25))
    wh_d25 = sp._dequantize_e8_np(c_d25, s_d25, bits=2, compand_mode="wc1_c")
    assert np.all(np.isfinite(wh_d25))

    # 3. Slightly indefinite H_rot (-1e-4 diagonal perturbation) -> succeeds without LinAlgError
    h_indef_small = h_full.copy()
    h_indef_small[0, 0] = -1e-4
    c_is, s_is = sp.pack_e8_block8_ldlq(w, h_indef_small, bits=3, compand=False, damp=0.05)
    assert np.all(np.isfinite(s_is))
    assert np.all(np.isfinite(sp._dequantize_e8_np(c_is, s_is, bits=3, compand_mode="none")))

    # 4. Strongly indefinite H_rot (off-diagonal numerical spike 10.0) -> spectral shift rescues without LinAlgError
    h_indef_big = h_full.copy()
    h_indef_big[0, 1] = 10.0
    h_indef_big[1, 0] = 10.0
    c_ib, s_ib = sp.pack_e8_block8_ldlq(w, h_indef_big, bits=3, compand=False, damp=0.05)
    assert np.all(np.isfinite(s_ib))
    assert np.all(np.isfinite(sp._dequantize_e8_np(c_ib, s_ib, bits=3, compand_mode="none")))


def test_part_c_e8_and_l5_validate_restore_hessian_alive_only_damping_cpu() -> None:
    """_e8_validate_restore_hessian & _l5_validate_restore_hessian use alive-only mean_h / mean_d (no dilution)."""
    k_dim = 64
    # 25% dead (16 zeros, 48 alive with mean_alive = 4.0; naive mean_all would be 3.0 -> 0.75x diluted!)
    h1d = np.zeros((k_dim,), dtype=np.float64)
    h1d[16:] = 4.0
    h2d = np.diag(h1d).copy()
    damp = 0.10
    expected_shift = damp * 4.0  # 0.40 (NOT 0.30!)

    for fn in (e8l._e8_validate_restore_hessian, l5l._l5_validate_restore_hessian):
        out1d = fn(h1d, k_dim, damp_ratio=damp)
        np.testing.assert_allclose(out1d[:16], expected_shift, rtol=1e-12)
        np.testing.assert_allclose(out1d[16:], 4.0 + expected_shift, rtol=1e-12)

        out2d = fn(h2d, k_dim, damp_ratio=damp)
        np.testing.assert_allclose(np.diag(out2d)[:16], expected_shift, rtol=1e-12)
        np.testing.assert_allclose(np.diag(out2d)[16:], 4.0 + expected_shift, rtol=1e-12)

        # All-zero input remains finite zeros
        out_z1 = fn(np.zeros((k_dim,), dtype=np.float64), k_dim, damp_ratio=damp)
        assert np.all(out_z1 == 0.0)
        out_z2 = fn(np.zeros((k_dim, k_dim), dtype=np.float64), k_dim, damp_ratio=damp)
        assert np.all(out_z2 == 0.0)


def test_part_c_xort3_cholesky_tiny_indefinite_scale_relative_shift_cpu() -> None:
    """xort3_metal._cholesky_damped_f64 uses scale-relative jitter on tiny indefinite Hessians (no 1.0 floor)."""
    from fast_shared import xort3_metal as x3m

    h_tiny = np.diag([1e-8, 1e-8, 1e-8, 1e-8]).astype(np.float64)
    h_tiny[0, 1] = 2e-8
    h_tiny[1, 0] = 2e-8
    Lc, h_diag_eff = x3m._cholesky_damped_f64(h_tiny, damp_frac=0.05)
    assert np.all(np.isfinite(Lc))
    assert np.max(h_diag_eff) < 1e-7, f"Expected scale-relative shift, got diag={h_diag_eff}"
