"""Pure-CPU unit tests for `fs-168g`: preserve quiet/dead calibration channels in `gptq_mlx_packer`."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.gptq_mlx_packer import (
    DEFAULT_GPTQ_DAMP_RATIO,
    compute_gptq_cholesky_hinv,
    compute_mixquant_qep_target,
    pack_gptq_layer,
    quantize_gptq_arrays,
    quantize_gptq_linear,
    quantize_model_gptq_sequential,
)


def _dequantize_ql_f32(ql, *, group_size: int, bits: int) -> np.ndarray:
    w_hat = mx.dequantize(
        ql.weight,
        ql.scales.astype(mx.float32),
        ql.biases.astype(mx.float32),
        group_size=group_size,
        bits=bits,
        mode="affine",
        dtype=mx.float32,
    )
    mx.eval(w_hat)
    return np.asarray(w_hat, dtype=np.float32)


@pytest.mark.parametrize("act_scale", [1e-2, 1.0, 50.0])
@pytest.mark.parametrize("drq_beta", [0.0, 0.05])
@pytest.mark.parametrize("use_woodbury", [False, True])
@pytest.mark.parametrize("tiny_dead_noise", [0.0, 1e-7])
def test_hinv_strictly_spd_zero_cross_coupling_and_mean_diag_scaling_cpu(
    act_scale: float,
    drq_beta: float,
    use_woodbury: bool,
    tiny_dead_noise: float,
) -> None:
    """`H_hat` stays strictly SPD with exact zero dead/active cross-coupling and `H[dead,dead] = mean_diag(alive)`."""
    rng = np.random.default_rng(1680 + int(use_woodbury) * 10 + int(drq_beta > 0) * 3)
    in_d = 128
    dead_cols = np.array([0, 1, 17, 63, 64, 65, 111, 127], dtype=np.int64)
    dead_expected = np.zeros(in_d, dtype=np.bool_)
    dead_expected[dead_cols] = True
    alive_cols = np.flatnonzero(~dead_expected)

    n_tok = 32 if use_woodbury else 256
    x = rng.normal(0.0, act_scale, size=(n_tok, in_d)).astype(np.float32)
    # Correlate active columns so off-diagonal Hessian structure is nontrivial
    x[:, alive_cols[1::2]] = 0.7 * x[:, alive_cols[0::2]] + 0.3 * x[:, alive_cols[1::2]]
    if tiny_dead_noise > 0.0:
        # Keep H_cal_ii <= 1e-12 while producing nonzero raw cross-terms H[dead, active] before decoupling
        dead_amp = min(tiny_dead_noise, 5e-7)
        x[:, dead_cols] = rng.uniform(-dead_amp, dead_amp, size=(n_tok, dead_cols.size)).astype(np.float32)
    else:
        x[:, dead_cols] = 0.0

    damp_ratio = DEFAULT_GPTQ_DAMP_RATIO
    U, dead = compute_gptq_cholesky_hinv(
        x,
        damp_ratio=damp_ratio,
        drq_beta=drq_beta,
        warn_underdetermined=False,
    )
    assert np.array_equal(dead, dead_expected)
    assert np.all(np.isfinite(U))
    assert float(np.min(np.diag(U))) > 1e-6
    # Strictly upper triangular
    assert float(np.max(np.abs(np.tril(U, k=-1)))) == 0.0

    # Exact zero cross-coupling in U and Hinv = U^T U
    Hinv = U.astype(np.float64).T @ U.astype(np.float64)
    assert float(np.max(np.abs(U[np.ix_(dead_cols, alive_cols)]))) == 0.0
    assert float(np.max(np.abs(U[np.ix_(alive_cols, dead_cols)]))) == 0.0
    assert float(np.max(np.abs(Hinv[np.ix_(dead_cols, alive_cols)]))) == 0.0
    assert float(np.max(np.abs(Hinv[np.ix_(alive_cols, dead_cols)]))) == 0.0
    # Zero coupling among distinct dead columns too
    U_dd = U[np.ix_(dead_cols, dead_cols)]
    assert float(np.max(np.abs(U_dd - np.diag(np.diag(U_dd))))) == 0.0

    # Reconstructed H_hat_reg_damped = Hinv^{-1} is strictly SPD with exact active mean_diag on dead diagonal
    H_hat_eff = np.linalg.inv(Hinv)
    eigs = np.linalg.eigvalsh(0.5 * (H_hat_eff + H_hat_eff.T))
    assert float(np.min(eigs)) > 0.0

    scale = 2.0 / float(n_tok)
    H_alive_raw = scale * (x[:, alive_cols].T @ x[:, alive_cols])
    mean_diag_alive = float(np.mean(np.diag(H_alive_raw)))
    expected_lam = max(damp_ratio * mean_diag_alive, 1e-6)
    expected_dead_diag = mean_diag_alive + expected_lam
    np.testing.assert_allclose(
        np.diag(H_hat_eff)[dead_cols],
        np.full(dead_cols.size, expected_dead_diag, dtype=np.float64),
        rtol=1e-5,
        atol=1e-6,
    )

    # Active block U[alive, alive] must be bit-identical to solving active-only subproblem
    U_alive_ref, dead_ref = compute_gptq_cholesky_hinv(
        x[:, alive_cols],
        damp_ratio=damp_ratio,
        drq_beta=drq_beta,
        warn_underdetermined=False,
    )
    assert not bool(dead_ref.any())
    assert np.array_equal(U[np.ix_(alive_cols, alive_cols)], U_alive_ref)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("scale_dtype", ["bfloat16", "float16"])
def test_dead_channels_retain_rtn_weights_and_active_groups_bit_identical_cpu(
    bits: int,
    group_size: int,
    scale_dtype: str,
) -> None:
    """Separate dead groups match pure RTN bit-for-bit; active groups stay bit-identical to active-only GPTQ."""
    rng = np.random.default_rng(2680 + bits * 17 + group_size)
    out_d, in_d = 32, 128
    w = rng.normal(0.0, 0.12, size=(out_d, in_d)).astype(np.float32)

    # First group_size columns are active; second block has one dead group and (for gs=32) mixed active/dead groups
    x_full = rng.normal(0.0, 1.0, size=(256, in_d)).astype(np.float32)
    x_full[:, 1::2] = 0.8 * x_full[:, 0::2] + 0.2 * x_full[:, 1::2]
    # Make the second group [group_size : 2*group_size] completely dead
    dead_slice = slice(group_size, 2 * group_size)
    x_full[:, dead_slice] = 0.0

    ql_full, st_full = pack_gptq_layer(
        w,
        x_full,
        bits=bits,
        group_size=group_size,
        scale_dtype=scale_dtype,
        warn_underdetermined=False,
    )
    assert st_full["repack_max_err"] == 0.0
    assert st_full["used_rtn_fallback"] is False
    w_hat_full = _dequantize_ql_f32(ql_full, group_size=group_size, bits=bits)

    # Reference pure RTN on the entire weight matrix (no calibration erasure)
    ql_rtn, st_rtn = pack_gptq_layer(
        w,
        None,
        bits=bits,
        group_size=group_size,
        scale_dtype=scale_dtype,
    )
    assert st_rtn["repack_max_err"] == 0.0
    w_hat_rtn = _dequantize_ql_f32(ql_rtn, group_size=group_size, bits=bits)

    # Dead group must be BIT-IDENTICAL to pure RTN (never zeroed!)
    assert np.array_equal(w_hat_full[:, dead_slice], w_hat_rtn[:, dead_slice])
    assert float(np.linalg.norm(w_hat_full[:, dead_slice])) > 0.5 * float(np.linalg.norm(w[:, dead_slice]))

    # OOD activation MSE on dead channels must drop dramatically vs erased-to-zero baseline
    x_ood_dead = np.zeros((128, in_d), dtype=np.float32)
    x_ood_dead[:, dead_slice] = rng.normal(0.0, 1.0, size=(128, group_size)).astype(np.float32)
    y_true = x_ood_dead @ w.T
    err_preserved = float(np.mean((x_ood_dead @ w_hat_full.T - y_true) ** 2))
    err_erased = float(np.mean((0.0 - y_true) ** 2))
    assert err_preserved < err_erased * 0.25

    # Active-only columns (excluding the dead group) must produce bit-identical GPTQ weights
    alive_idx = np.concatenate([np.arange(0, group_size), np.arange(2 * group_size, in_d)])
    ql_alive_only, st_alive = pack_gptq_layer(
        w[:, alive_idx],
        x_full[:, alive_idx],
        bits=bits,
        group_size=group_size,
        scale_dtype=scale_dtype,
        warn_underdetermined=False,
    )
    assert st_alive["repack_max_err"] == 0.0
    w_hat_alive_only = _dequantize_ql_f32(ql_alive_only, group_size=group_size, bits=bits)
    assert np.array_equal(w_hat_full[:, alive_idx], w_hat_alive_only)

    # Packed footprint is identically zero extra bytes vs RTN
    assert ql_full.weight.shape == ql_rtn.weight.shape
    assert ql_full.scales.shape == ql_rtn.scales.shape
    assert ql_full.biases.shape == ql_rtn.biases.shape
    assert ql_full.weight.dtype == ql_rtn.weight.dtype
    assert ql_full.scales.dtype == ql_rtn.scales.dtype
    assert ql_full.biases.dtype == ql_rtn.biases.dtype


def test_mixed_dead_and_active_in_same_group_and_cross_block_isolation_cpu() -> None:
    """Mixed dead + active columns inside every group get exact RTN on dead cols with zero cross-talk."""
    rng = np.random.default_rng(3680)
    out_d, in_d, gs, bits = 32, 128, 64, 4
    w = rng.normal(0.0, 0.15, size=(out_d, in_d)).astype(np.float32)
    # Give dead columns distinct non-zero weights (including values outside active range to verify no clipping)
    dead_cols = np.array([0, 5, 31, 63, 64, 70, 95, 127], dtype=np.int64)
    w[:, dead_cols] = rng.uniform(0.25, 0.45, size=(out_d, dead_cols.size)).astype(np.float32)

    x = rng.normal(0.0, 1.0, size=(256, in_d)).astype(np.float32)
    x[:, 1::2] = 0.85 * x[:, 0::2] + 0.15 * x[:, 1::2]
    x[:, dead_cols] = 0.0

    U, dead = compute_gptq_cholesky_hinv(x, warn_underdetermined=False)
    q_int, scales, biases, q_val = quantize_gptq_arrays(w, U, dead, bits=bits, group_size=gs)

    # Calling with dead=None using U from compute_gptq_cholesky_hinv must be bit-identical
    q_int_nd, scales_nd, biases_nd, q_val_nd = quantize_gptq_arrays(w, U, None, bits=bits, group_size=gs)
    assert np.array_equal(q_int, q_int_nd)
    assert np.array_equal(scales, scales_nd)
    assert np.array_equal(biases, biases_nd)
    assert np.array_equal(q_val, q_val_nd)

    # Every dead column in both group 0 and group 1 must match exact RTN on its group's (scale, bias)
    maxq = float((1 << bits) - 1)
    for col in dead_cols:
        g = int(col // gs)
        sc = scales[:, g]
        bi = biases[:, g]
        q_expected = np.clip(np.round((w[:, col] - bi) / sc), 0.0, maxq).astype(np.uint32)
        v_expected = bi + sc * q_expected.astype(np.float32)
        assert np.array_equal(q_int[:, col], q_expected)
        assert np.array_equal(q_val[:, col], v_expected)
        # No silent erasure to 0.0
        assert float(np.max(np.abs(q_val[:, col] - w[:, col]))) < float(np.max(sc)) * 0.5001

    # Perturbing dead columns far away in group 1 must have ZERO effect on group 0 active outputs,
    # and perturbing dead columns in group 0 (while keeping group 0 min/max invariant) must not leak via Err1.
    w_shifted = w.copy()
    w_shifted[:, 127] = 0.35  # inside [0.25, 0.45]
    q_int_s, _, _, q_val_s = quantize_gptq_arrays(w_shifted, U, dead, bits=bits, group_size=gs)
    assert np.array_equal(q_int_s[:, :64], q_int[:, :64])
    assert np.array_equal(q_val_s[:, :64], q_val[:, :64])

    # Defense-in-depth: even with a noisy custom U, passing `dead` keeps dead columns intact & non-propagating
    U_noisy = U.copy()
    U_noisy[0, 1:64] = 0.25  # dirty row on dead col 0
    U_noisy[1, 64] = 0.25    # dirty col targeting dead col 64 from active col 1
    q_int_d, scales_d, biases_d, q_val_d = quantize_gptq_arrays(w, U_noisy, dead, bits=bits, group_size=gs)
    for col in dead_cols:
        g = int(col // gs)
        q_exp = np.clip(np.round((w[:, col] - biases_d[:, g]) / scales_d[:, g]), 0.0, maxq).astype(np.uint32)
        assert np.array_equal(q_int_d[:, col], q_exp)
    # Active columns in group 0 remain identical because dead col 0 emits Err1[:, 0] == 0
    alive_g0 = [c for c in range(64) if not bool(dead[c])]
    assert np.array_equal(q_val_d[:, alive_g0], q_val[:, alive_g0])


@pytest.mark.parametrize("all_dead_mode", ["zeros", "sub_threshold", "mx_zeros"])
def test_all_dead_matrix_falls_back_to_exact_rtn_and_spd_identity_cpu(all_dead_mode: str) -> None:
    """All-dead calibration matrix produces SPD diagonal `U` (fallback `mean_diag=1.0`) and exact RTN weights."""
    rng = np.random.default_rng(4680)
    out_d, in_d, gs, bits = 24, 128, 64, 4
    w = rng.normal(0.0, 0.1, size=(out_d, in_d)).astype(np.float32)

    if all_dead_mode == "zeros":
        x_cal: np.ndarray | mx.array = np.zeros((32, in_d), dtype=np.float32)
    elif all_dead_mode == "sub_threshold":
        x_cal = rng.uniform(-1e-8, 1e-8, size=(32, in_d)).astype(np.float32)
    else:
        x_cal = mx.zeros((32, in_d), dtype=mx.float32)

    U, dead = compute_gptq_cholesky_hinv(x_cal, damp_ratio=0.20, warn_underdetermined=False)
    assert bool(dead.all())
    assert np.all(np.isfinite(U))
    expected_u_diag = np.float32(1.0 / np.sqrt(1.0 + 0.20))
    np.testing.assert_allclose(np.diag(U), np.full(in_d, expected_u_diag, dtype=np.float32), rtol=1e-6, atol=1e-7)
    assert float(np.max(np.abs(U - np.diag(np.diag(U))))) == 0.0

    ql_dead, st_dead = quantize_gptq_linear(w, x_cal, bits=bits, group_size=gs, warn_underdetermined=False)
    ql_rtn, st_rtn = quantize_gptq_linear(w, None, bits=bits, group_size=gs)
    assert st_dead["repack_max_err"] == 0.0
    assert st_rtn["repack_max_err"] == 0.0
    assert st_dead["used_rtn_fallback"] is False

    w_dead = _dequantize_ql_f32(ql_dead, group_size=gs, bits=bits)
    w_rtn = _dequantize_ql_f32(ql_rtn, group_size=gs, bits=bits)
    assert np.array_equal(w_dead, w_rtn)
    assert float(np.linalg.norm(w_dead)) > 0.0


def test_zero_dead_and_single_active_channel_edge_cases_cpu() -> None:
    """Zero-dead path stays unchanged; single-active-channel (63/64 dead) stays SPD and RTN-exact on dead cols."""
    rng = np.random.default_rng(5680)
    out_d, in_d = 16, 64
    w = rng.normal(0.0, 0.1, size=(out_d, in_d)).astype(np.float32)

    # 1. Zero dead channels (both numpy and mx.array)
    x_full = rng.normal(0.0, 1.0, size=(128, in_d)).astype(np.float32)
    U_np, dead_np = compute_gptq_cholesky_hinv(x_full, warn_underdetermined=False)
    U_mx, dead_mx = compute_gptq_cholesky_hinv(mx.array(x_full), warn_underdetermined=False)
    assert not bool(dead_np.any())
    assert not bool(dead_mx.any())
    np.testing.assert_allclose(U_np, U_mx, rtol=1e-5, atol=1e-6)

    # 2. Single active channel (channel 37 active, 63 dead)
    x_one = np.zeros((64, in_d), dtype=np.float32)
    x_one[:, 37] = rng.normal(0.0, 2.5, size=(64,)).astype(np.float32)
    U_one, dead_one = compute_gptq_cholesky_hinv(x_one, warn_underdetermined=False)
    assert int(np.count_nonzero(~dead_one)) == 1
    assert not bool(dead_one[37])
    assert np.all(np.isfinite(U_one))
    assert float(np.max(np.abs(U_one - np.diag(np.diag(U_one))))) == 0.0

    ql_one, st_one = quantize_gptq_linear(w, x_one, bits=4, group_size=64, warn_underdetermined=False)
    ql_rtn, _ = quantize_gptq_linear(w, None, bits=4, group_size=64)
    assert st_one["repack_max_err"] == 0.0
    w_one = _dequantize_ql_f32(ql_one, group_size=64, bits=4)
    w_rtn = _dequantize_ql_f32(ql_rtn, group_size=64, bits=4)
    # With only 1 active column and 0 cross-coupling anywhere, U is strictly diagonal -> exact RTN everywhere!
    assert np.array_equal(w_one, w_rtn)


@pytest.mark.parametrize("use_woodbury", [False, True])
def test_mixquant_qep_and_sequential_preserve_dead_channels_cpu(use_woodbury: bool) -> None:
    """`compute_mixquant_qep_target` and `quantize_model_gptq_sequential` preserve dead columns untouched."""
    rng = np.random.default_rng(6680 + int(use_woodbury))
    out_d, in_d = 32, 128
    n_tok = 32 if use_woodbury else 160
    dead_cols = np.array([0, 7, 63, 64, 120, 127], dtype=np.int64)
    alive_cols = np.array([c for c in range(in_d) if c not in set(dead_cols.tolist())], dtype=np.int64)

    w0 = rng.normal(0.0, 0.1, size=(out_d, in_d)).astype(np.float32)
    x_fp = rng.normal(0.0, 1.0, size=(n_tok, in_d)).astype(np.float32)
    x_hat = x_fp + 0.15 * x_fp + rng.normal(0.0, 0.03, size=(n_tok, in_d)).astype(np.float32)
    x_hat[:, dead_cols] = 0.0

    w_opt, info = compute_mixquant_qep_target(w0, x_hat, x_fp, alpha=0.25, qep_damp_ratio=0.05)
    assert info["qep_applied"] == 1.0
    assert np.all(np.isfinite(w_opt))
    # Dead columns must remain bit-identical to w0 (zero QEP perturbation)
    assert np.array_equal(w_opt[:, dead_cols], w0[:, dead_cols])
    # Active columns still receive QEP drift compensation
    assert float(np.linalg.norm(w_opt[:, alive_cols] - w0[:, alive_cols])) > 0.0

    # All-dead QEP edge case returns w0 unchanged
    w_opt_zero, info_zero = compute_mixquant_qep_target(
        w0, np.zeros_like(x_hat), x_fp, alpha=0.25, qep_damp_ratio=0.05
    )
    assert np.array_equal(w_opt_zero, w0)
    assert info_zero["rel_weight_shift"] == 0.0

    # End-to-end sequential GPTQ preserves dead columns cleanly
    seq_mods: list = []

    def _run_fp(i: int, st_fp: np.ndarray):
        return st_fp, {"proj": st_fp}

    def _q_adv(i: int, st_hat: np.ndarray, cap_fp, q_fn):
        ql, st = q_fn(f"layers.{i}.proj", w0, st_hat, cap_fp["proj"])
        seq_mods.append(ql)
        return st_hat, {f"layers.{i}.proj": st}

    summary = quantize_model_gptq_sequential(
        [{"idx": 0}],
        init_state=x_hat,
        run_layer_fp=_run_fp,
        quantize_and_advance_layer=_q_adv,
        default_bits=4,
        group_size=64,
        qep_alpha=0.25,
        warn_underdetermined=False,
    )
    assert summary["max_repack_err"] == 0.0
    w_seq = _dequantize_ql_f32(seq_mods[0], group_size=64, bits=4)
    assert float(np.linalg.norm(w_seq[:, dead_cols])) > 0.5 * float(np.linalg.norm(w0[:, dead_cols]))


def test_dead_mask_integer_index_arrays_and_invalid_bool_shapes_cpu() -> None:
    """`quantize_gptq_arrays` accepts integer index arrays/`np.where` and rejects malformed bool masks."""
    rng = np.random.default_rng(7680)
    out_d, in_d, gs, bits = 16, 64, 64, 4
    w = rng.normal(0.0, 0.12, size=(out_d, in_d)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(128, in_d)).astype(np.float32)
    U, _ = compute_gptq_cholesky_hinv(x, warn_underdetermined=False)

    # Dirty U so we verify dead_mask actively blocks cross-talk on every integer-index form
    U_dirty = U.copy()
    U_dirty[0, 1:] = 0.2
    U_dirty[1, 5] = 0.2
    U_dirty[1, 63] = 0.2

    for idx_spec in (np.array([0]), np.array([0, 5, 63])):
        bool_mask = np.zeros(in_d, dtype=np.bool_)
        bool_mask[idx_spec] = True
        ref_q, ref_s, ref_b, ref_v = quantize_gptq_arrays(w, U_dirty, bool_mask, bits=bits, group_size=gs)
        got_q, got_s, got_b, got_v = quantize_gptq_arrays(w, U_dirty, idx_spec, bits=bits, group_size=gs)
        assert np.array_equal(got_q, ref_q)
        assert np.array_equal(got_s, ref_s)
        assert np.array_equal(got_b, ref_b)
        assert np.array_equal(got_v, ref_v)

        # `np.where(bool_mask)` returns a 1-tuple of 1D int64 indices
        w_q, w_s, w_b, w_v = quantize_gptq_arrays(w, U_dirty, np.where(bool_mask), bits=bits, group_size=gs)
        assert np.array_equal(w_q, ref_q)
        assert np.array_equal(w_v, ref_v)

    # Empty integer index array matches `dead=None`
    q_none, s_none, b_none, v_none = quantize_gptq_arrays(w, U, None, bits=bits, group_size=gs)
    for empty_dead in (np.array([], dtype=np.int64), np.where(np.zeros(in_d, dtype=np.bool_))):
        q_e, s_e, b_e, v_e = quantize_gptq_arrays(w, U, empty_dead, bits=bits, group_size=gs)
        assert np.array_equal(q_e, q_none)
        assert np.array_equal(s_e, s_none)
        assert np.array_equal(b_e, b_none)
        assert np.array_equal(v_e, v_none)

    # Scalar bools (`True`/`False`) and wrong-shape bool masks MUST fail closed with ValueError
    for bad_bool in (True, False, np.bool_(True), np.zeros(in_d // 2, dtype=np.bool_), np.ones((1, in_d), dtype=np.bool_)):
        with pytest.raises(ValueError, match="Boolean dead mask"):
            quantize_gptq_arrays(w, U, bad_bool, bits=bits, group_size=gs)


@pytest.mark.parametrize("use_woodbury", [False, True])
def test_partial_dead_mx_array_inputs_with_tiny_dead_noise_cpu(use_woodbury: bool) -> None:
    """Partial-dead `mx.array` inputs with `1e-7` dead noise decouple cleanly in GPTQ and MixQuant/QEP."""
    rng = np.random.default_rng(8680 + int(use_woodbury))
    out_d, in_d = 24, 128
    n_tok = 32 if use_woodbury else 160
    dead_cols = np.array([0, 9, 63, 64, 100, 127], dtype=np.int64)
    alive_cols = np.array([c for c in range(in_d) if c not in set(dead_cols.tolist())], dtype=np.int64)

    w0 = rng.normal(0.0, 0.1, size=(out_d, in_d)).astype(np.float32)
    x_fp_np = rng.normal(0.0, 5.0, size=(n_tok, in_d)).astype(np.float32)
    x_hat_np = x_fp_np + 0.15 * x_fp_np + rng.normal(0.0, 0.1, size=(n_tok, in_d)).astype(np.float32)
    # Tiny nonzero noise (`<= 1e-7`) -> H_cal_ii <= 1e-12 with nonzero raw off-diagonals before decoupling
    x_hat_np[:, dead_cols] = rng.uniform(-1e-7, 1e-7, size=(n_tok, dead_cols.size)).astype(np.float32)

    x_hat_mx = mx.array(x_hat_np, dtype=mx.float32)
    x_fp_mx = mx.array(x_fp_np, dtype=mx.float32)

    U_mx, dead_mx = compute_gptq_cholesky_hinv(x_hat_mx, warn_underdetermined=False)
    U_np, dead_np = compute_gptq_cholesky_hinv(x_hat_np, warn_underdetermined=False)
    assert np.array_equal(dead_mx, dead_np)
    assert bool(np.all(dead_mx[dead_cols]))
    assert not bool(np.any(dead_mx[alive_cols]))
    assert float(np.max(np.abs(U_mx[np.ix_(dead_cols, alive_cols)]))) == 0.0
    assert float(np.max(np.abs(U_mx[np.ix_(alive_cols, dead_cols)]))) == 0.0
    np.testing.assert_allclose(U_mx, U_np, rtol=1e-5, atol=1e-6)

    w_opt_mx, info_mx = compute_mixquant_qep_target(w0, x_hat_mx, x_fp_mx, alpha=0.25, qep_damp_ratio=0.05)
    w_opt_np, info_np = compute_mixquant_qep_target(w0, x_hat_np, x_fp_np, alpha=0.25, qep_damp_ratio=0.05)
    assert info_mx["qep_applied"] == 1.0
    assert info_np["qep_applied"] == 1.0
    assert np.array_equal(w_opt_mx[:, dead_cols], w0[:, dead_cols])
    assert np.array_equal(w_opt_np[:, dead_cols], w0[:, dead_cols])
    np.testing.assert_allclose(w_opt_mx, w_opt_np, rtol=1e-4, atol=1e-5)


def test_nan_inf_and_extreme_mean_diag_fail_closed_to_rtn_fallback_cpu() -> None:
    """`NaN`/`Inf` activations and `mean_diag >= 1e12` (`dead_u_f32 <= 1e-6`) fail closed to exact RTN fallback."""
    rng = np.random.default_rng(9680)
    out_d, in_d, gs, bits = 16, 64, 64, 4
    w = rng.normal(0.0, 0.1, size=(out_d, in_d)).astype(np.float32)
    ql_rtn, _ = quantize_gptq_linear(w, None, bits=bits, group_size=gs)
    w_rtn = _dequantize_ql_f32(ql_rtn, group_size=gs, bits=bits)

    # 1. NaN activation
    x_nan = rng.normal(0.0, 1.0, size=(64, in_d)).astype(np.float32)
    x_nan[0, 3] = np.float32("nan")
    # 2. Inf activation
    x_inf = rng.normal(0.0, 1.0, size=(64, in_d)).astype(np.float32)
    x_inf[0, 7] = np.float32("inf")
    # 3. Extreme active scale (`mean_diag >= 1e12`) with a dead column -> dead_u_f32 <= 1e-6
    x_huge = rng.normal(0.0, 1.5e6, size=(64, in_d)).astype(np.float32)
    x_huge[:, 0] = 0.0

    for x_bad in (x_nan, x_inf, x_huge):
        with pytest.raises(np.linalg.LinAlgError):
            compute_gptq_cholesky_hinv(x_bad, warn_underdetermined=False)
        ql_fb, st_fb = quantize_gptq_linear(w, x_bad, bits=bits, group_size=gs, warn_underdetermined=False)
        assert st_fb["used_rtn_fallback"] is True
        assert st_fb["repack_max_err"] == 0.0
        w_fb = _dequantize_ql_f32(ql_fb, group_size=gs, bits=bits)
        assert np.all(np.isfinite(w_fb))
        assert np.array_equal(w_fb, w_rtn)

    # 4. All-dead with extreme damp_ratio -> dead_u_f32 <= 1e-6 fails closed to RTN fallback
    x_zero = np.zeros((16, in_d), dtype=np.float32)
    with pytest.raises(np.linalg.LinAlgError):
        compute_gptq_cholesky_hinv(x_zero, damp_ratio=1e13, warn_underdetermined=False)
    ql_zd, st_zd = quantize_gptq_linear(w, x_zero, bits=bits, group_size=gs, damp_ratio=1e13, warn_underdetermined=False)
    assert st_zd["used_rtn_fallback"] is True
    assert st_zd["repack_max_err"] == 0.0
    assert np.array_equal(_dequantize_ql_f32(ql_zd, group_size=gs, bits=bits), w_rtn)

