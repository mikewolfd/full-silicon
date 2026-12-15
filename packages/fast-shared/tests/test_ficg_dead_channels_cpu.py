"""Pure-CPU regression suite for `fs-ficg`: dead-channel (`H_ii <= 1e-12`) quantization fixes.

Covers all three independent sub-gates strictly on CPU (`FAST_SILICON_CPU_ONLY=1`, `mx.cpu`):
  - Part A: `xor_trellis_metal._prepare_h_diag_blocks_np` (and `xort3_metal._prepare_h_diag_blocks_np`)
    dead-channel floor eliminating the 59.9x-106.7x Viterbi garbage-dump in mixed 128-blocks.
  - Part B: `weighted_cvp.validate_h_diag` alive-only mean & dead-channel floor eliminating the
    8.34x `L5-R4` and 2.49x `E8-2b` parity-fix dumping cliff, plus caller contracts
    (`weighted_h_error`, `WeightedHDiagAccumulator.finalize`, `compute_esg_permutation`,
    `apply_swiglu_esg_permutation`).
  - Part C: `xort3_metal._cholesky_damped_f64` alive-only damping, dead-channel decoupling,
    scale-relative jitter (fixing 2.51x tiny-scale `8e-6` over-damping), and per-block
    Schur-complement dead-channel scaling (eliminating the rank-deficient `N_cal < K` weight
    inversion); `sparseup.pack_e8_block8_ldlq` all-zero / dead / indefinite `H_rot` resilience
    and Schur-complement `d8` scaling; and `e8_lattice` / `l5_lattice` `_validate_restore_hessian`
    alive-only means.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_shared import e8_lattice as e8l
from fast_shared import l5_lattice as l5l
from fast_shared import sparseup as sp
from fast_shared import weighted_cvp as wcvp
from fast_shared import xor_trellis_metal as xtm
from fast_shared import xort3_metal as x3m

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FAST_SHARED_SRC = str(_REPO_ROOT / "packages" / "fast-shared" / "src")
_FAST_SEARCH_SRC = str(_REPO_ROOT / "packages" / "fast-search" / "src")


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep all MLX operations strictly on CPU without touching Metal GPU."""
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Import Hygiene: Zero Eager MLX Import on Pure-NumPy-Importable Seams
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "fast_shared.xor_trellis_metal",
        "fast_shared.xort3_metal",
        "fast_shared.weighted_cvp",
        "fast_shared.sparseup",
    ],
)
def test_fs_ficg_zero_mlx_import_hygiene_cpu(module_name: str) -> None:
    """Bare module imports must not eagerly load `mlx`."""
    env = dict(os.environ)
    prior_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_FAST_SHARED_SRC, _FAST_SEARCH_SRC, prior_pp) if p)
    code = (
        f"import sys, {module_name}\n"
        "loaded = [k for k in sys.modules if k == 'mlx' or k.startswith('mlx.')]\n"
        "assert not loaded, f'Unexpected eager mlx import: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{module_name} failed zero-MLX import check: {proc.stderr}"


# ---------------------------------------------------------------------------
# Part A: `xor_trellis_metal` (& `xort3_metal` diagonal) Viterbi Dead Floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dead_frac", "min_legacy_rel_mse"),
    [
        (0.015625, 2.5),  # 2/128 -> ~2.72 legacy (~59.9x over unweighted/fixed)
        (0.0625, 4.0),  # 8/128 -> ~4.61 legacy (~89.0x over unweighted/fixed)
        (0.25, 6.0),  # 32/128 -> ~6.87 legacy (~106.7x over unweighted/fixed)
    ],
)
def test_part_a_xort2_viterbi_dead_channel_floor_cuts_error_ge_95pct_cpu(
    dead_frac: float, min_legacy_rel_mse: float
) -> None:
    """Mixed active+dead 128-blocks at L01 scale cut dead_rel_mse >=95% (<=0.15) at <=1.005x active H-MSE."""
    rng = np.random.default_rng(42)
    n_rows, k_dim = 64, 512
    w = (rng.standard_normal((n_rows, k_dim)) * 0.025).astype(np.float32)
    w64 = w.astype(np.float64)
    h_base = np.exp(rng.normal(np.log(4.2e-4), 0.7, size=k_dim)).astype(np.float64)

    dead_mask = np.zeros(k_dim, dtype=bool)
    per_blk = max(1, int(round(128 * dead_frac)))
    for b in range(k_dim // 128):
        dead_mask[b * 128 : b * 128 + per_blk] = True
    alive_mask = ~dead_mask

    h_dead = h_base.copy()
    h_dead[dead_mask] = 0.0

    om_vit, om_prob = xtm._prepare_h_diag_blocks_np(h_dead, orig_prefix=(n_rows,), k_dim=k_dim, n_g128=k_dim // 128)
    assert np.all(om_vit[0].reshape(-1)[dead_mask] > 0.0)
    assert np.allclose(np.sum(om_prob, axis=-1), 1.0, atol=1e-12)

    p_leg, m_leg = xtm.quantize_xor_trellis_weights(w, h_diag=h_dead, L=12, n_alpha=1, dead_floor_frac=0.0)
    p_fix, m_fix = xtm.quantize_xor_trellis_weights(w, h_diag=h_dead, L=12, n_alpha=1)
    assert tuple(p_leg.shape) == tuple(p_fix.shape) and p_leg.dtype == p_fix.dtype
    assert tuple(m_leg.shape) == tuple(m_fix.shape) and m_leg.dtype == m_fix.dtype

    w_leg = np.asarray(xtm.dequantize_xor_trellis_np(np.asarray(p_leg), np.asarray(m_leg), K=k_dim, L=12), dtype=np.float64)
    w_fix = np.asarray(xtm.dequantize_xor_trellis_np(np.asarray(p_fix), np.asarray(m_fix), K=k_dim, L=12), dtype=np.float64)

    dead_var = float(np.mean(w64[:, dead_mask] ** 2))
    dead_rel_leg = float(np.mean((w64[:, dead_mask] - w_leg[:, dead_mask]) ** 2)) / dead_var
    dead_rel_fix = float(np.mean((w64[:, dead_mask] - w_fix[:, dead_mask]) ** 2)) / dead_var
    drop_frac = 1.0 - dead_rel_fix / max(dead_rel_leg, 1e-30)

    alive_leg = float(np.mean(((w64[:, alive_mask] - w_leg[:, alive_mask]) ** 2) * h_base[alive_mask]))
    alive_fix = float(np.mean(((w64[:, alive_mask] - w_fix[:, alive_mask]) ** 2) * h_base[alive_mask]))
    alive_ratio = alive_fix / max(alive_leg, 1e-30)

    sign_flip_leg = float(np.mean(np.sign(w64[:, dead_mask]) != np.sign(w_leg[:, dead_mask])))
    sign_flip_fix = float(np.mean(np.sign(w64[:, dead_mask]) != np.sign(w_fix[:, dead_mask])))

    assert dead_rel_leg >= min_legacy_rel_mse, f"Expected legacy blowup >= {min_legacy_rel_mse}, got {dead_rel_leg:.4f}"
    assert dead_rel_fix <= 0.15, f"Fixed dead_rel_mse={dead_rel_fix:.4f} > 0.15"
    assert drop_frac >= 0.95, f"Dead rel-MSE drop={drop_frac:.4f} < 0.95"
    assert alive_ratio <= 1.005, f"Active H-MSE ratio={alive_ratio:.5f} > 1.005"
    assert sign_flip_fix < sign_flip_leg * 0.5


def test_part_a_prepare_h_diag_blocks_contracts_edges_and_3d_cpu() -> None:
    """Verify alive-only floor, boundary `1e-12`, all-dead fallback, pad=0, 3D `(E, K)`, and fail-closed."""
    for mod, default_dff in (
        (xtm, xtm.DEFAULT_XORT_DEAD_FLOOR_FRAC),
        (x3m, x3m.DEFAULT_XORT3_DEAD_FLOOR_FRAC),
    ):
        assert default_dff == pytest.approx(0.10)

        # Mixed block 0 (0.0, 1e-12 boundary, 1e-15 all dead) + all-dead block 1 (K=192 -> 64 pad cols)
        h_mix = np.zeros((192,), dtype=np.float64)
        h_mix[1] = 1e-12
        h_mix[2] = 1e-15
        h_mix[16:128] = np.linspace(4.0e-4, 1.2e-3, 112)
        h_mix[128:192] = 1e-15
        h_snap = h_mix.copy()
        expected_mean = float(np.mean(h_mix[16:128]))

        om_vit, om_prob = mod._prepare_h_diag_blocks_np(h_mix, orig_prefix=(2,), k_dim=192, n_g128=2)
        assert np.array_equal(h_mix, h_snap), "Input h_diag must not be mutated"
        np.testing.assert_allclose(om_vit[:, 0, :16], default_dff * expected_mean, rtol=1e-12)
        np.testing.assert_allclose(
            om_vit[:, 0, 16:128], np.broadcast_to(h_mix[16:128][None, :], (2, 112)), rtol=1e-12
        )
        assert np.all(om_vit[:, 1, :64] == 1.0)
        assert np.all(om_vit[:, 1, 64:] == 0.0)
        np.testing.assert_allclose(om_prob[:, 0].sum(axis=-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(om_prob[:, 1, :64], 1.0 / 64.0, rtol=1e-12)
        assert np.all(om_prob[:, 1, 64:] == 0.0)

        # Exact all-zero K=192 block
        om_vz, om_pz = mod._prepare_h_diag_blocks_np(np.zeros((192,)), orig_prefix=(1,), k_dim=192, n_g128=2)
        assert np.all(om_vz[0, 0, :] == 1.0) and np.all(om_vz[0, 1, :64] == 1.0) and np.all(om_vz[0, 1, 64:] == 0.0)
        np.testing.assert_allclose(om_pz[0, 0, :], 1.0 / 128.0)

        # 3D (E=3, N=2, K=128) with (E, K) h_diag: expert 0 mixed, expert 1 all-dead, expert 2 all-alive
        h_ek = np.zeros((3, 128), dtype=np.float64)
        h_ek[0, 32:] = 2.0e-3
        h_ek[1, :] = 1e-15
        h_ek[2, :] = np.linspace(1e-4, 5e-4, 128)
        ov_e, op_e = mod._prepare_h_diag_blocks_np(h_ek, orig_prefix=(3, 2), k_dim=128, n_g128=1)
        assert ov_e.shape == (6, 1, 128)
        np.testing.assert_allclose(ov_e[0:2, 0, :32], default_dff * 2.0e-3, rtol=1e-12)
        np.testing.assert_allclose(ov_e[0:2, 0, 32:], 2.0e-3, rtol=1e-12)
        assert np.all(ov_e[2:4, 0, :] == 1.0)
        np.testing.assert_allclose(op_e[2:4, 0, :], 1.0 / 128.0, rtol=1e-12)
        np.testing.assert_allclose(ov_e[4:6, 0, :], np.broadcast_to(h_ek[2][None, :], (2, 128)), rtol=1e-12)

        # Monotonicity near 1e-12 threshold: floor must never shrink an existing entry
        h_tiny = np.full((128,), 1.0001e-12, dtype=np.float64)
        h_tiny[0] = 1e-12
        om_vt, _ = mod._prepare_h_diag_blocks_np(h_tiny, orig_prefix=(1,), k_dim=128, n_g128=1)
        assert float(om_vt[0, 0, 0]) == 1e-12

        # All-alive bit-exact parity vs dead_floor_frac=0.0
        h_alive = np.linspace(1e-4, 2e-3, 128, dtype=np.float64)
        ov_def, op_def = mod._prepare_h_diag_blocks_np(h_alive, orig_prefix=(3,), k_dim=128, n_g128=1)
        ov_z, op_z = mod._prepare_h_diag_blocks_np(
            h_alive, orig_prefix=(3,), k_dim=128, n_g128=1, dead_floor_frac=0.0
        )
        assert np.array_equal(ov_def, ov_z) and np.array_equal(op_def, op_z)

        # Fail-closed on negative / NaN / Inf / bool dead_floor_frac and bad h_diag
        for bad_dff in (-1e-6, float("nan"), float("inf"), True, False):
            with pytest.raises(ValueError, match="dead_floor_frac"):
                mod._prepare_h_diag_blocks_np(h_alive, orig_prefix=(1,), k_dim=128, n_g128=1, dead_floor_frac=bad_dff)  # type: ignore[arg-type]
        for bad_val in (float("nan"), float("inf"), -1e-9):
            h_bad = h_alive.copy()
            h_bad[3] = bad_val
            with pytest.raises(ValueError):
                mod._prepare_h_diag_blocks_np(h_bad, orig_prefix=(1,), k_dim=128, n_g128=1)

    # Empty n_rows == 0 must STILL validate dead_floor_frac before returning
    w_empty = np.zeros((0, 128), dtype=np.float32)
    for bad_dff in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="dead_floor_frac"):
            xtm.quantize_xor_trellis_weights(w_empty, L=12, n_alpha=1, dead_floor_frac=bad_dff)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dead_floor_frac"):
            x3m.quantize_xort3_weights(w_empty, n_alpha=1, dead_floor_frac=bad_dff)  # type: ignore[arg-type]


def test_part_a_xort2_and_xort3_all_alive_parity_and_xort3_diag_floor_cpu() -> None:
    """All-alive inputs remain bit-exact; `quantize_xort3_weights(h_diag=...)` forwards `dead_floor_frac`."""
    rng = np.random.default_rng(9)
    w = (rng.standard_normal((16, 256)) * 0.03).astype(np.float32)
    h_alive = np.exp(rng.normal(np.log(8e-4), 0.5, size=256)).astype(np.float64)

    p2_a, m2_a = xtm.quantize_xor_trellis_weights(w, h_diag=h_alive, L=12, n_alpha=1)
    p2_b, m2_b = xtm.quantize_xor_trellis_weights(w, h_diag=h_alive, L=12, n_alpha=1, dead_floor_frac=0.0)
    assert np.array_equal(np.asarray(p2_a), np.asarray(p2_b))
    assert np.array_equal(np.asarray(m2_a), np.asarray(m2_b))

    p3_a, m3_a = x3m.quantize_xort3_weights(w, h_diag=h_alive, n_alpha=1)
    p3_b, m3_b = x3m.quantize_xort3_weights(w, h_diag=h_alive, n_alpha=1, dead_floor_frac=0.0)
    assert np.array_equal(np.asarray(p3_a), np.asarray(p3_b))
    assert np.array_equal(np.asarray(m3_a), np.asarray(m3_b))

    h_dead = h_alive.copy()
    dead = np.zeros(256, dtype=bool)
    dead[:8] = True
    dead[128:136] = True
    h_dead[dead] = 0.0
    p3_leg, m3_leg = x3m.quantize_xort3_weights(w, h_diag=h_dead, n_alpha=1, dead_floor_frac=0.0)
    p3_fix, m3_fix = x3m.quantize_xort3_weights(w, h_diag=h_dead, n_alpha=1)
    w3_leg = np.asarray(x3m.dequantize_xort3_g128_np(np.asarray(p3_leg), np.asarray(m3_leg), K=256), dtype=np.float64)
    w3_fix = np.asarray(x3m.dequantize_xort3_g128_np(np.asarray(p3_fix), np.asarray(m3_fix), K=256), dtype=np.float64)
    w64 = w.astype(np.float64)
    assert float(np.mean((w64[:, dead] - w3_fix[:, dead]) ** 2)) < float(np.mean((w64[:, dead] - w3_leg[:, dead]) ** 2)) * 0.1


# ---------------------------------------------------------------------------
# Part B: `weighted_cvp` Alive-Only Mean, Dead Floor & Caller Contracts
# ---------------------------------------------------------------------------


def test_part_b_validate_h_diag_and_caller_contracts_cpu() -> None:
    """Verify `validate_h_diag`, `weighted_h_error`, `finalize`, and 2-pass ESG zero-dilution."""
    assert wcvp.DEFAULT_H_DIAG_DEAD_FLOOR_FRAC == pytest.approx(0.20)
    h_raw = np.array([0.0, 1e-12, 2.0, 6.0], dtype=np.float64)  # alive mean = 4.0 (naive = 2.0)
    h_snap = h_raw.copy()

    h_out = wcvp.validate_h_diag(h_raw, 4)
    assert np.array_equal(h_raw, h_snap)
    assert h_out.dtype == np.float32 and h_out.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(h_out, np.array([0.8, 0.8, 2.0, 6.0], dtype=np.float32), rtol=1e-6)

    # Damping uses alive-only mean (0.05 * 4.0 = 0.2), dead floor raises to 0.8; large damp never shrunk
    np.testing.assert_allclose(wcvp.validate_h_diag(h_raw, 4, damp_ratio=0.05), np.array([0.8, 0.8, 2.2, 6.2], dtype=np.float32), rtol=1e-6)
    np.testing.assert_allclose(wcvp.validate_h_diag(h_raw, 4, damp_ratio=0.50), np.array([2.0, 2.0, 4.0, 8.0], dtype=np.float32), rtol=1e-6)

    # All-dead (zeros and sub-threshold 1e-15) -> uniform eps (when eps >= 1e-12)
    for h_dead in (np.zeros((16,), dtype=np.float64), np.full((16,), 1e-15, dtype=np.float64)):
        assert np.all(wcvp.validate_h_diag(h_dead, 16) == np.float32(wcvp.DEFAULT_H_DIAG_EPS))

    # All-alive bit-exact parity vs dead_floor_frac=0.0
    h_alive = np.array([0.5, 1.5, 3.0, 7.0], dtype=np.float64)
    assert np.array_equal(
        wcvp.validate_h_diag(h_alive, 4, damp_ratio=0.05),
        wcvp.validate_h_diag(h_alive, 4, damp_ratio=0.05, dead_floor_frac=0.0),
    )

    # Explicit dead_floor_frac=0.05 respected without re-flooring in normalize_h_diag_blocks
    h_64 = np.full((64,), 1.0, dtype=np.float64)
    h_64[0] = 0.0
    om_cvp, _ = wcvp.normalize_h_diag_blocks(h_64, group_size=64, vec_dim=8, dead_floor_frac=0.05)
    assert float(om_cvp[0, 0, 0] / om_cvp[0, 0, 1]) == pytest.approx(0.05, rel=1e-5)

    # BLOCKER 2a: weighted_h_error defaults to dead_floor_frac=0.0 (exact raw weighting on dead channels)
    w_ref = np.zeros((4,), dtype=np.float64)
    w_hat = np.array([10.0, 0.0, 1.0, 0.0], dtype=np.float64)
    assert wcvp.weighted_h_error(w_ref, w_hat, h_raw) == pytest.approx(2.0, rel=1e-6)
    assert wcvp.weighted_h_error(w_ref, w_hat, h_raw, dead_floor_frac=0.20) == pytest.approx(2.0 + 0.8 * 100.0, rel=1e-5)

    # BLOCKER 2b: WeightedHDiagAccumulator.finalize defaults to dead_floor_frac=0.0 -> zero 2-pass damp dilution
    acc = wcvp.WeightedHDiagAccumulator(64)
    x_act = np.zeros((8, 64), dtype=np.float32)
    x_act[:, 32:] = 2.0  # mean(x^2) = 4.0 on 32 alive cols, 0.0 on 32 dead cols
    acc.update(x_act)
    h_acc = acc.finalize()
    assert np.all(h_acc[:32].astype(np.float64) <= 1e-12)
    h_pass2 = wcvp.validate_h_diag(h_acc, 64, damp_ratio=0.10, dead_floor_frac=0.0)
    np.testing.assert_allclose(h_pass2[32:], 4.4, rtol=1e-5)  # undiluted 0.10 * 4.0 (NOT diluted 4.24!)

    # BLOCKER 2c: compute_esg_permutation respects dead_floor_frac=0.0 and quantizers do not double-floor
    h_esg = np.concatenate([np.zeros(8), np.full(48, 0.01), np.full(8, 100.0)])
    perm_raw, _ = wcvp.compute_esg_permutation(h_esg, 8, dead_floor_frac=0.0)
    perm_flr, _ = wcvp.compute_esg_permutation(h_esg, 8)
    assert not np.array_equal(perm_raw, perm_flr)  # floored dead (0.20*mean~2.86) sorts above 0.01 alive
    rng = np.random.default_rng(55)
    w_esg = (rng.standard_normal((8, 64)) * 0.05).astype(np.float32)
    c_e_a, s_e_a = wcvp.quantize_e8_weighted_cvp(w_esg, h_esg, bits=2, use_esg=True, dead_floor_frac=0.0, use_gpu=False, return_mlx=False)
    c_e_b, s_e_b = wcvp.quantize_e8_weighted_cvp(w_esg[:, perm_raw], h_esg[perm_raw], bits=2, use_esg=False, dead_floor_frac=0.0, use_gpu=False, return_mlx=False)
    assert np.array_equal(c_e_a, c_e_b) and np.array_equal(s_e_a, s_e_b)

    # BLOCKER 2d: apply_swiglu_esg_permutation keeps h_perm unfloored so 2-pass damp_ratio has zero dilution
    wg = rng.standard_normal((64, 16)).astype(np.float32)
    wu = rng.standard_normal((64, 16)).astype(np.float32)
    wd = rng.standard_normal((16, 64)).astype(np.float32)
    h_dn = np.zeros((64,), dtype=np.float64)
    h_dn[32:] = 4.0  # 50% dead, mean_alive = 4.0
    _, _, _, h_perm = wcvp.apply_swiglu_esg_permutation(wg, wu, wd, h_dn, block_dim=8)
    assert int(np.count_nonzero(h_perm.astype(np.float64) <= 1e-12)) == 32
    h_dn_pass2 = wcvp.validate_h_diag(h_perm, 64, damp_ratio=0.10, dead_floor_frac=0.0)
    alive_p = h_perm.astype(np.float64) > 1e-12
    np.testing.assert_allclose(h_dn_pass2[alive_p], 4.4, rtol=1e-5)

    # Fail-closed validation (including bool rejection)
    for bad_dff in (-0.01, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="dead_floor_frac"):
            wcvp.validate_h_diag(h_raw, 4, dead_floor_frac=bad_dff)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="damp_ratio"):
        wcvp.validate_h_diag(h_raw, 4, damp_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eps"):
        wcvp.validate_h_diag(h_raw, 4, eps=True)  # type: ignore[arg-type]
    for bad_val in (float("nan"), float("inf"), -1e-6):
        hb = h_alive.copy()
        hb[1] = bad_val
        with pytest.raises(ValueError):
            wcvp.validate_h_diag(hb, 4)


def test_part_b_wcvp_l5_and_e8_dead_channel_parity_dump_eliminated_cpu() -> None:
    """`L5-R4` drops >=60% & `E8-2b` drops >=40% at 3.125% dead (<=1.02x active); 12.5% & stacked checked."""
    rng = np.random.default_rng(123)
    n_rows, k_dim = 64, 512
    w = (rng.standard_normal((n_rows, k_dim)) * 0.025).astype(np.float32)
    h_base = np.exp(rng.normal(np.log(8.0e-4), 0.7, size=k_dim)).astype(np.float64)
    w64 = w.astype(np.float64)

    # All-alive bit-exact parity
    ce0, se0 = wcvp.quantize_e8_weighted_cvp(w[:8], h_base, bits=2, symmetric=True, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    ce1, se1 = wcvp.quantize_e8_weighted_cvp(w[:8], h_base, bits=2, symmetric=True, use_gpu=False, return_mlx=False)
    assert np.array_equal(ce0, ce1) and np.array_equal(se0, se1)
    pl0 = wcvp.quantize_l5_r4_weighted_cvp(w[:8], h_base, symmetric=True, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    pl1 = wcvp.quantize_l5_r4_weighted_cvp(w[:8], h_base, symmetric=True, use_gpu=False, return_mlx=False)
    assert np.array_equal(pl0, pl1)

    # 3.125% scattered dead (16/512)
    dead_3 = np.zeros(k_dim, dtype=bool)
    dead_3[rng.choice(k_dim, size=16, replace=False)] = True
    alive_3 = ~dead_3
    h_dead3 = h_base.copy()
    h_dead3[dead_3] = 0.0

    re_leg = wcvp.quantize_e8_weighted_cvp(w, h_dead3, bits=2, symmetric=True, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    re_fix = wcvp.quantize_e8_weighted_cvp(w, h_dead3, bits=2, symmetric=True, use_gpu=False, return_mlx=False)
    assert re_leg[0].shape == re_fix[0].shape and re_leg[1].shape == re_fix[1].shape
    we_leg = np.asarray(e8l.dequantize_e8_np(re_leg[0][None], re_leg[1][None], bits=2, symmetric=True), dtype=np.float64)[0]
    we_fix = np.asarray(e8l.dequantize_e8_np(re_fix[0][None], re_fix[1][None], bits=2, symmetric=True), dtype=np.float64)[0]
    e8_drop = 1.0 - float(np.mean((w64[:, dead_3] - we_fix[:, dead_3]) ** 2)) / float(np.mean((w64[:, dead_3] - we_leg[:, dead_3]) ** 2))
    e8_act = float(np.mean(((w64[:, alive_3] - we_fix[:, alive_3]) ** 2) * h_base[alive_3])) / float(np.mean(((w64[:, alive_3] - we_leg[:, alive_3]) ** 2) * h_base[alive_3]))
    assert e8_drop >= 0.40, f"E8-2b 3.125% drop={e8_drop:.4f} < 0.40"
    assert e8_act <= 1.02, f"E8-2b 3.125% active ratio={e8_act:.4f} > 1.02"

    rl_leg = wcvp.quantize_l5_r4_weighted_cvp(w, h_dead3, symmetric=True, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    rl_fix = wcvp.quantize_l5_r4_weighted_cvp(w, h_dead3, symmetric=True, use_gpu=False, return_mlx=False)
    assert rl_leg.shape == rl_fix.shape
    wl_leg = np.asarray(l5l.dequantize_l5_fused_g64_np(rl_leg, box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)
    wl_fix = np.asarray(l5l.dequantize_l5_fused_g64_np(rl_fix, box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)
    l5_drop = 1.0 - float(np.mean((w64[:, dead_3] - wl_fix[:, dead_3]) ** 2)) / float(np.mean((w64[:, dead_3] - wl_leg[:, dead_3]) ** 2))
    l5_act = float(np.mean(((w64[:, alive_3] - wl_fix[:, alive_3]) ** 2) * h_base[alive_3])) / float(np.mean(((w64[:, alive_3] - wl_leg[:, alive_3]) ** 2) * h_base[alive_3]))
    assert l5_drop >= 0.60, f"L5-R4 3.125% drop={l5_drop:.4f} < 0.60"
    assert l5_act <= 1.02, f"L5-R4 3.125% active ratio={l5_act:.4f} > 1.02"

    # 12.5% scattered dead (64/512)
    dead_12 = np.zeros(k_dim, dtype=bool)
    dead_12[rng.choice(k_dim, size=64, replace=False)] = True
    alive_12 = ~dead_12
    h_dead12 = h_base.copy()
    h_dead12[dead_12] = 0.0

    re12_leg = wcvp.quantize_e8_weighted_cvp(w, h_dead12, bits=2, symmetric=True, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    re12_fix = wcvp.quantize_e8_weighted_cvp(w, h_dead12, bits=2, symmetric=True, use_gpu=False, return_mlx=False)
    we12_leg = np.asarray(e8l.dequantize_e8_np(re12_leg[0][None], re12_leg[1][None], bits=2, symmetric=True), dtype=np.float64)[0]
    we12_fix = np.asarray(e8l.dequantize_e8_np(re12_fix[0][None], re12_fix[1][None], bits=2, symmetric=True), dtype=np.float64)[0]
    assert 1.0 - float(np.mean((w64[:, dead_12] - we12_fix[:, dead_12]) ** 2)) / float(np.mean((w64[:, dead_12] - we12_leg[:, dead_12]) ** 2)) >= 0.40
    assert float(np.mean(((w64[:, alive_12] - we12_fix[:, alive_12]) ** 2) * h_base[alive_12])) / float(np.mean(((w64[:, alive_12] - we12_leg[:, alive_12]) ** 2) * h_base[alive_12])) <= 1.02

    rl12_leg = wcvp.quantize_l5_r4_weighted_cvp(w, h_dead12, symmetric=True, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    rl12_fix = wcvp.quantize_l5_r4_weighted_cvp(w, h_dead12, symmetric=True, use_gpu=False, return_mlx=False)
    wl12_leg = np.asarray(l5l.dequantize_l5_fused_g64_np(rl12_leg, box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)
    wl12_fix = np.asarray(l5l.dequantize_l5_fused_g64_np(rl12_fix, box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)
    l5_drop12 = 1.0 - float(np.mean((w64[:, dead_12] - wl12_fix[:, dead_12]) ** 2)) / float(np.mean((w64[:, dead_12] - wl12_leg[:, dead_12]) ** 2))
    l5_act12 = float(np.mean(((w64[:, alive_12] - wl12_fix[:, alive_12]) ** 2) * h_base[alive_12])) / float(np.mean(((w64[:, alive_12] - wl12_leg[:, alive_12]) ** 2) * h_base[alive_12]))
    assert l5_drop12 >= 0.40, f"L5-R4 12.5% scattered drop={l5_drop12:.4f} < 0.40"
    assert l5_act12 <= 1.05, f"L5-R4 12.5% scattered active ratio={l5_act12:.4f} > 1.05"

    # 12.5% contiguous dead (8/64): L5-R4 active H-MSE stays <= 1.02x while cutting dead error
    dead_12c = np.zeros(k_dim, dtype=bool)
    for b in range(k_dim // 64):
        dead_12c[b * 64 : b * 64 + 8] = True
    alive_12c = ~dead_12c
    h_dead12c = h_base.copy()
    h_dead12c[dead_12c] = 0.0
    rl12c_leg = wcvp.quantize_l5_r4_weighted_cvp(w, h_dead12c, symmetric=True, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    rl12c_fix = wcvp.quantize_l5_r4_weighted_cvp(w, h_dead12c, symmetric=True, use_gpu=False, return_mlx=False)
    wl12c_leg = np.asarray(l5l.dequantize_l5_fused_g64_np(rl12c_leg, box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)
    wl12c_fix = np.asarray(l5l.dequantize_l5_fused_g64_np(rl12c_fix, box_bits=4, symmetric=True, use_subgain=True, fwht_block=0), dtype=np.float64)
    l5_act12c = float(np.mean(((w64[:, alive_12c] - wl12c_fix[:, alive_12c]) ** 2) * h_base[alive_12c])) / float(np.mean(((w64[:, alive_12c] - wl12c_leg[:, alive_12c]) ** 2) * h_base[alive_12c]))
    assert l5_act12c <= 1.02, f"L5-R4 12.5% contiguous active ratio={l5_act12c:.4f} > 1.02"

    # ESG-enabled wc1_c and stacked L5-R4 paths run cleanly and cut dead error
    ce_wc, se_wc = wcvp.quantize_e8_2b_wc1_c_weighted(w[:16], h_dead3, use_esg=True, use_gpu=False, return_mlx=False)
    assert np.all(np.isfinite(se_wc)) and ce_wc.shape[0] == 16
    rs_leg = wcvp.quantize_l5_weighted_cvp_stacked(w[:32], h_dead3, box_bits=4, dual_grid=True, use_esg=False, use_gpu=False, return_mlx=False, dead_floor_frac=0.0)
    rs_fix = wcvp.quantize_l5_weighted_cvp_stacked(w[:32], h_dead3, box_bits=4, dual_grid=True, use_esg=False, use_gpu=False, return_mlx=False)
    assert rs_leg.shape == rs_fix.shape
    ws_leg = np.asarray(l5l.dequantize_l5_fused_g64_np(rs_leg, box_bits=4, symmetric=True, use_subgain=True, dual_grid=True, fwht_block=0), dtype=np.float64)
    ws_fix = np.asarray(l5l.dequantize_l5_fused_g64_np(rs_fix, box_bits=4, symmetric=True, use_subgain=True, dual_grid=True, fwht_block=0), dtype=np.float64)
    assert float(np.mean((w64[:32, dead_3] - ws_fix[:, dead_3]) ** 2)) < float(np.mean((w64[:32, dead_3] - ws_leg[:, dead_3]) ** 2)) * 0.6


# ---------------------------------------------------------------------------
# Part C: `xort3_metal`, `sparseup`, `e8_lattice` & `l5_lattice`
# ---------------------------------------------------------------------------


def test_part_c_xort3_cholesky_alive_only_decoupled_and_scale_relative_cpu() -> None:
    """Zero damping dilution at 25% dead, exact decoupling, and scale-relative tiny `8e-6` jitter."""
    rng = np.random.default_rng(314)
    k_dim = 128
    x = rng.standard_normal((512, k_dim)) * np.sqrt(4.0e-4)
    h_full = (2.0 / 512.0) * (x.T @ x)

    dead = np.zeros(k_dim, dtype=bool)
    dead[:16] = True
    dead[64:80] = True
    alive = ~dead
    h_dead = h_full.copy()
    h_dead[dead, :] = 1e-7
    h_dead[:, dead] = 1e-7
    h_dead[dead, dead] = 0.0
    h_dead[0, 0] = 1e-12
    h_dead[1, 1] = -1e-6
    h_snap = h_dead.copy()

    damp_frac = 0.05
    mean_alive = float(np.mean(np.diag(h_dead)[alive]))
    expected_damp = damp_frac * mean_alive

    lc, hd = x3m._cholesky_damped_f64(h_dead, damp_frac=damp_frac)
    assert np.array_equal(h_dead, h_snap), "Input H_in must not be mutated"
    assert np.all(np.isfinite(lc)) and np.all(np.diag(lc) > 0.0)
    np.testing.assert_allclose(hd[alive] - np.diag(h_dead)[alive], expected_damp, rtol=1e-12)
    np.testing.assert_allclose(hd[dead], mean_alive + expected_damp, rtol=1e-12)
    assert np.all(lc[np.ix_(dead, alive)] == 0.0)
    assert np.all(lc[np.ix_(alive, dead)] == 0.0)
    h_exp = h_full.copy()
    h_exp[dead, :] = 0.0
    h_exp[:, dead] = 0.0
    h_exp[dead, dead] = mean_alive
    h_exp[np.diag_indices(k_dim)] += expected_damp
    np.testing.assert_allclose(lc @ lc.T, h_exp, rtol=1e-11, atol=1e-18)

    # Tiny-scale mean_d = 8e-6 (legacy max(..., 1e-6) over-damped 2.51x -> now exact 1.0x)
    h_tiny = np.diag(np.full((k_dim,), 8.0e-6, dtype=np.float64))
    _, hd_tiny = x3m._cholesky_damped_f64(h_tiny, damp_frac=0.05)
    assert 0.999 <= float(np.mean(hd_tiny - np.diag(h_tiny))) / (0.05 * 8.0e-6) <= 1.05

    # All-dead (zeros, 1e-15, negative) -> isotropic identity; empty -> empty
    for h_all_dead in (np.zeros((16, 16)), np.full((16, 16), 1e-15), -1e-4 * np.eye(16)):
        lc_z, hd_z = x3m._cholesky_damped_f64(h_all_dead, damp_frac=0.05)
        assert np.array_equal(lc_z, np.eye(16)) and np.array_equal(hd_z, np.ones((16,)))
    lc_e, hd_e = x3m._cholesky_damped_f64(np.empty((0, 0)), damp_frac=0.05)
    assert lc_e.shape == (0, 0) and hd_e.shape == (0,)

    # All-alive normal-scale exact parity & fail-closed validation
    h_norm = np.eye(32, dtype=np.float64) * 2.0
    lc_n, hd_n = x3m._cholesky_damped_f64(h_norm, damp_frac=0.05)
    np.testing.assert_allclose(hd_n, 2.1, rtol=1e-14)
    np.testing.assert_allclose(lc_n @ lc_n.T, np.eye(32) * 2.1, rtol=1e-14)
    for bad_val in (float("nan"), float("inf")):
        hb = h_norm.copy()
        hb[0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            x3m._cholesky_damped_f64(hb, damp_frac=0.05)
    for bad_df in (-0.01, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="damp_frac"):
            x3m._cholesky_damped_f64(h_norm, damp_frac=bad_df)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="square"):
        x3m._cholesky_damped_f64(np.zeros((4, 8)), damp_frac=0.05)


def test_part_c_xort3_cholesky_tiny_indefinite_scale_relative_shift_cpu() -> None:
    """`xort3_metal._cholesky_damped_f64` uses scale-relative jitter on tiny indefinite Hessians (no 1.0 floor)."""
    h_tiny = np.diag([1e-8, 1e-8, 1e-8, 1e-8]).astype(np.float64)
    h_tiny[0, 1] = 2e-8
    h_tiny[1, 0] = 2e-8
    lc, h_diag_eff = x3m._cholesky_damped_f64(h_tiny, damp_frac=0.05)
    assert np.all(np.isfinite(lc)) and np.all(np.diag(lc) > 0.0)
    assert np.max(h_diag_eff) < 1e-7, f"Expected scale-relative shift, got diag={h_diag_eff}"


def test_part_c_xort3_block_ldlq_dead_mse_and_rank_deficient_schur_cpu() -> None:
    """Full-rank cuts dead MSE >=40%; rank-deficient `N_cal < K` avoids Schur-complement inversion."""
    rng = np.random.default_rng(7)
    n_rows, k_dim = 32, 256
    w = (rng.standard_normal((n_rows, k_dim)) * 0.025).astype(np.float32)
    w64 = w.astype(np.float64)
    x = rng.standard_normal((1024, k_dim)) * np.sqrt(4.0e-4)
    h_full = (2.0 / 1024.0) * (x.T @ x)

    dead = np.zeros(k_dim, dtype=bool)
    dead[:16] = True
    dead[128:144] = True  # 12.5% dead
    h_dead = h_full.copy()
    h_dead[dead, :] = 0.0
    h_dead[:, dead] = 0.0

    # Emulate legacy diluted non-decoupled H_d
    h_leg = h_dead.copy()
    h_leg[np.diag_indices(k_dim)] += 0.05 * float(np.mean(np.diag(h_dead)))
    p_leg, m_leg = x3m.quantize_xort3_weights(w, H=h_leg, damp_frac=0.0, n_alpha=1)
    p_fix, m_fix = x3m.quantize_xort3_weights(w, H=h_dead, damp_frac=0.05, n_alpha=1)
    assert tuple(p_leg.shape) == tuple(p_fix.shape) and tuple(m_leg.shape) == tuple(m_fix.shape)
    w_leg = np.asarray(x3m.dequantize_xort3_g128_np(np.asarray(p_leg), np.asarray(m_leg), K=k_dim), dtype=np.float64)
    w_fix = np.asarray(x3m.dequantize_xort3_g128_np(np.asarray(p_fix), np.asarray(m_fix), K=k_dim), dtype=np.float64)
    drop = 1.0 - float(np.mean((w64[:, dead] - w_fix[:, dead]) ** 2)) / float(np.mean((w64[:, dead] - w_leg[:, dead]) ** 2))
    assert drop >= 0.40, f"Expected >=40% full-rank xort3 dead MSE reduction, got {drop:.4f}"

    # Default dead_floor_frac for H is 1.0 (Schur-complement mean), and explicit kwarg is honored (2D & 3D)
    p_eq, m_eq = x3m.quantize_xort3_weights(w, H=h_dead, damp_frac=0.05, n_alpha=1, dead_floor_frac=1.0)
    assert np.array_equal(np.asarray(p_fix), np.asarray(p_eq)) and np.array_equal(np.asarray(m_fix), np.asarray(m_eq))
    p_zero_dff, _ = x3m.quantize_xort3_weights(w, H=h_dead, damp_frac=0.05, n_alpha=1, dead_floor_frac=0.0)
    assert not np.array_equal(np.asarray(p_fix), np.asarray(p_zero_dff))
    w3d = np.stack([w[:8], w[8:16]], axis=0)
    p3_1, _ = x3m.quantize_xort3_weights(w3d, H=h_dead, damp_frac=0.05, n_alpha=1, dead_floor_frac=1.0)
    p3_0, _ = x3m.quantize_xort3_weights(w3d, H=h_dead, damp_frac=0.05, n_alpha=1, dead_floor_frac=0.0)
    assert not np.array_equal(np.asarray(p3_1), np.asarray(p3_0))

    # All-dead first 128-block inside K=256 stays finite & matches uniform RTN on block 0
    h_blk0_dead = h_full.copy()
    h_blk0_dead[:128, :] = 0.0
    h_blk0_dead[:, :128] = 0.0
    pb_d, mb_d = x3m.quantize_xort3_weights(w[:8], H=h_blk0_dead, damp_frac=0.05, n_alpha=1)
    assert np.all(np.isfinite(x3m.dequantize_xort3_g128_np(np.asarray(pb_d), np.asarray(mb_d), K=k_dim)))

    # Rank-deficient N_cal=64 << K=512: Schur-complement scaling prevents active W-MSE regression
    k_rd = 512
    w_rd = (rng.standard_normal((64, k_rd)) * 0.025).astype(np.float32)
    w_rd64 = w_rd.astype(np.float64)
    x_rd = (rng.standard_normal((64, 32)) @ rng.standard_normal((32, k_rd)) / np.sqrt(32) + 0.3 * rng.standard_normal((64, k_rd))) * np.sqrt(4e-4)
    x_in = (rng.standard_normal((256, 32)) @ rng.standard_normal((32, k_rd)) / np.sqrt(32) + 0.3 * rng.standard_normal((256, k_rd))) * np.sqrt(4e-4)
    dead_rd = np.zeros(k_rd, dtype=bool)
    dead_rd[rng.choice(k_rd, size=10, replace=False)] = True
    alive_rd = ~dead_rd
    x_rd_c = x_rd.copy()
    x_rd_c[:, dead_rd] = 0.0
    h_rd = (2.0 / 64.0) * (x_rd_c.T @ x_rd_c)
    h_rd_leg = h_rd.copy()
    h_rd_leg[np.diag_indices(k_rd)] += 0.05 * float(np.mean(np.diag(h_rd)))
    pr_l, mr_l = x3m.quantize_xort3_weights(w_rd, H=h_rd_leg, damp_frac=0.0, n_alpha=1)
    pr_f, mr_f = x3m.quantize_xort3_weights(w_rd, H=h_rd, damp_frac=0.05, n_alpha=1)
    wr_l = np.asarray(x3m.dequantize_xort3_g128_np(np.asarray(pr_l), np.asarray(mr_l), K=k_rd), dtype=np.float64)
    wr_f = np.asarray(x3m.dequantize_xort3_g128_np(np.asarray(pr_f), np.asarray(mr_f), K=k_rd), dtype=np.float64)
    act_l = float(np.mean((x_in[:, alive_rd] @ (w_rd64[:, alive_rd] - wr_l[:, alive_rd]).T) ** 2))
    act_f = float(np.mean((x_in[:, alive_rd] @ (w_rd64[:, alive_rd] - wr_f[:, alive_rd]).T) ** 2))
    assert act_f / act_l <= 1.02, f"Rank-deficient xort3 active W-MSE regressed: {act_f/act_l:.4f}x"
    assert float(np.mean((w_rd64[:, dead_rd] - wr_f[:, dead_rd]) ** 2)) <= float(np.mean((w_rd64[:, dead_rd] - wr_l[:, dead_rd]) ** 2))


def test_part_c_sparseup_pack_e8_block8_ldlq_resilient_to_zero_dead_and_indefinite_h_cpu() -> None:
    """`pack_e8_block8_ldlq` handles all-zero, dead, rank-deficient, and indefinite `H_rot` safely."""
    rng = np.random.default_rng(777)
    n_rows, k_dim = 16, 128
    w = (rng.standard_normal((n_rows, k_dim)) * 0.15).astype(np.float32)

    # 1. All-zero & all-sub-threshold (1e-15) H_rot -> bit-identical to H_rot=None RTN
    c_rtn, s_rtn = sp.pack_e8_block8_ldlq(w, None, bits=3, compand=False)
    for h_dead_all in (np.zeros((k_dim, k_dim)), np.full((k_dim, k_dim), 1e-15)):
        c_z, s_z = sp.pack_e8_block8_ldlq(w, h_dead_all, bits=3, compand=False)
        assert np.array_equal(c_z, c_rtn) and np.array_equal(s_z, s_rtn) and np.all(np.isfinite(s_z))

    # 2. Invalid damp rejected even on H_rot=None and all-zero H_rot early returns (including bool)
    for h_early in (None, np.zeros((k_dim, k_dim))):
        for bad_damp in (-0.01, float("nan"), float("inf"), True, False):
            with pytest.raises(ValueError, match="damp"):
                sp.pack_e8_block8_ldlq(w, h_early, bits=3, compand=False, damp=bad_damp)  # type: ignore[arg-type]

    # 3. 25% dead + rank-deficient H_rot -> finite, input unmutated, 0 B delta
    x_rd = rng.standard_normal((16, k_dim)) * np.sqrt(4.0e-4)
    h_rd = (2.0 / 16.0) * (x_rd.T @ x_rd)
    h_rd[:32, :] = 1e-7
    h_rd[:, :32] = 1e-7
    h_rd[:32, :32] = 0.0
    h_snap = h_rd.copy()
    c_d25, s_d25 = sp.pack_e8_block8_ldlq(w, h_rd, bits=2, compand=True, damp=0.05)
    assert np.array_equal(h_rd, h_snap)
    assert c_d25.shape == (1, n_rows, k_dim // 16) and np.all(np.isfinite(s_d25))
    assert np.all(np.isfinite(sp._dequantize_e8_np(c_d25, s_d25, bits=2, compand_mode="wc1_c")))

    # 4. Decoupling WITH spurious 1e-7 off-diagonals: perturbing dead 64-col group leaves active group identical
    x = rng.standard_normal((256, k_dim)) * np.sqrt(4.0e-4)
    h_full = (2.0 / 256.0) * (x.T @ x)
    h_g0_dead = h_full.copy()
    h_g0_dead[:64, 64:] = 1e-7
    h_g0_dead[64:, :64] = 1e-7
    h_g0_dead[:64, :64] = 0.0
    w_pert = w.copy()
    w_pert[:, :64] += 1.5
    c_p0, s_p0 = sp.pack_e8_block8_ldlq(w, h_g0_dead, bits=3, compand=False, damp=0.05)
    c_p1, s_p1 = sp.pack_e8_block8_ldlq(w_pert, h_g0_dead, bits=3, compand=False, damp=0.05)
    half_words = c_p0.shape[-1] // 2
    assert np.array_equal(c_p0[:, :, half_words:], c_p1[:, :, half_words:])
    assert np.array_equal(s_p0[:, :, 1:], s_p1[:, :, 1:])

    # 5. Indefinite H_rot: negative diag (-1e-4), off-diag eig_min=-1e-4, and strong spike 10.0
    h_indef_diag = h_full.copy()
    h_indef_diag[0, 0] = -1e-4
    h_indef_eig = np.diag(np.full((k_dim,), 8.0e-4, dtype=np.float64))
    h_indef_eig[0, 1] = h_indef_eig[1, 0] = 9.0e-4
    h_indef_big = h_full.copy()
    h_indef_big[0, 1] = h_indef_big[1, 0] = 10.0
    for h_bad in (h_indef_diag, h_indef_eig, h_indef_big):
        ci, si = sp.pack_e8_block8_ldlq(w, h_bad, bits=3, compand=False, damp=0.05)
        assert ci.nbytes == c_rtn.nbytes and si.nbytes == s_rtn.nbytes
        assert np.all(np.isfinite(si)) and np.all(np.isfinite(sp._dequantize_e8_np(ci, si, bits=3, compand_mode="none")))

    # 6. Fail-closed NaN / Inf / wrong shape
    for bad_val in (float("nan"), float("inf")):
        hb = h_full.copy()
        hb[2, 2] = bad_val
        with pytest.raises(ValueError, match="finite"):
            sp.pack_e8_block8_ldlq(w, hb, bits=3, compand=False)
    with pytest.raises(ValueError, match="shape"):
        sp.pack_e8_block8_ldlq(w, np.eye(64), bits=3, compand=False)


def test_part_c_e8_and_l5_validate_restore_hessian_alive_only_damping_cpu() -> None:
    """`_e8_validate_restore_hessian` & `_l5_validate_restore_hessian` use alive-only means."""
    k_dim = 64
    h1d = np.zeros((k_dim,), dtype=np.float64)
    h1d[0] = 1e-12
    h1d[16:] = 4.0  # mean_alive = 4.0 (naive = 3.0)
    h2d = np.diag(h1d).copy()
    h1d_snap, h2d_snap = h1d.copy(), h2d.copy()
    damp = 0.10
    shift = damp * 4.0

    for fn in (e8l._e8_validate_restore_hessian, l5l._l5_validate_restore_hessian):
        o1 = fn(h1d, k_dim, damp_ratio=damp)
        o2 = fn(h2d, k_dim, damp_ratio=damp)
        assert np.array_equal(h1d, h1d_snap) and np.array_equal(h2d, h2d_snap)
        np.testing.assert_allclose(o1[:16], h1d[:16] + shift, rtol=1e-12)
        np.testing.assert_allclose(o1[16:], 4.0 + shift, rtol=1e-12)
        np.testing.assert_allclose(np.diag(o2)[:16], h1d[:16] + shift, rtol=1e-12)
        np.testing.assert_allclose(np.diag(o2)[16:], 4.0 + shift, rtol=1e-12)

        # Single-alive channel (rest dead) -> mean_alive == that single value
        h_one = np.zeros((k_dim,), dtype=np.float64)
        h_one[7] = 5.0
        np.testing.assert_allclose(fn(h_one, k_dim, damp_ratio=0.10)[0], 0.5, rtol=1e-12)

        # All-zero & all-1e-15 (all-dead) remain finite unchanged
        assert np.all(fn(np.zeros((k_dim,)), k_dim, damp_ratio=damp) == 0.0)
        assert np.all(fn(np.full((k_dim,), 1e-15), k_dim, damp_ratio=damp) == 1e-15)
        assert np.all(fn(np.zeros((k_dim, k_dim)), k_dim, damp_ratio=damp) == 0.0)

        # 2D negative diagonal is excluded from alive mean
        h2d_neg = np.diag(np.full((k_dim,), 4.0, dtype=np.float64))
        h2d_neg[0, 0] = -1e-4
        o2_neg = fn(h2d_neg, k_dim, damp_ratio=0.10)
        np.testing.assert_allclose(o2_neg[1, 1], 4.4, rtol=1e-12)
        np.testing.assert_allclose(o2_neg[0, 0], -1e-4 + 0.4, rtol=1e-12)

        # Fail-closed NaN / Inf / negative 1D / invalid or bool damp_ratio
        for bad_val in (float("nan"), float("inf"), -1.0):
            with pytest.raises(ValueError):
                fn(np.array([bad_val] + [1.0] * (k_dim - 1)), k_dim, damp_ratio=damp)
        for bad_dr in (-0.1, float("nan"), float("inf"), True, False):
            with pytest.raises(ValueError):
                fn(h1d, k_dim, damp_ratio=bad_dr)  # type: ignore[arg-type]
