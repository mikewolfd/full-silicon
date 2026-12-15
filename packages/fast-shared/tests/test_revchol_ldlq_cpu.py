"""Pure-CPU unit tests for Wave 2B (`fs-e0dm`): 0-byte 2-way `min(J_fwd, J_bwd)` Reverse-Cholesky Block-LDLQ(128).

Strictly forces `FAST_SILICON_CPU_ONLY=1` and `mx.set_default_device(mx.cpu)` across every MLX
test and verifies zero eager/runtime `mlx` imports in pure-NumPy paths.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import fast_shared.l5_d8 as d8
import fast_shared.xort3_metal as x3m
from fast_shared.l5_d8 import (
    L5_D8_WORDS_PER_G128,
    L5D8QuantStats,
    dequantize_l5_d8_g128_np,
    quantize_l5_d8_g128_metal,
    quantize_l5_d8_g128_np,
    quantize_l5_d8_layer_weights,
)
from fast_shared.xort3_metal import (
    DEFAULT_XORT3_LDLQ_DIRECTION,
    VALID_LDLQ_DIRECTIONS,
    XORT3_G128_FORMAT_ID,
    XORT3_G128_FORMAT_VERSION,
    XORT3_GROUP_SIZE,
    Xort3QuantStats,
    dequantize_xort3_g128_np,
    pack_xort3_g128_np,
    quantize_xort3_weights,
    select_ldlq_direction_f64,
    xort3_g128_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _force_cpu_device(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure every test runs strictly on CPU without touching Metal GPU."""
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_skewed_correlated_hessian(
    rng: np.random.Generator,
    k_dim: int,
    *,
    regime: str,
    rank: int = 24,
    spike_scale: float = 10.0,
) -> np.ndarray:
    """Build an SPD Hessian with strong cross-block correlation and controlled block-energy skew."""
    d = np.ones((k_dim,), dtype=np.float64)
    z = rng.standard_normal((k_dim, rank)).astype(np.float64) / np.sqrt(float(rank))
    if regime == "front":
        d[:128] = spike_scale
        z[:128, :] *= 2.5
    elif regime == "back":
        tail = min(128, k_dim)
        d[k_dim - tail :] = spike_scale
        z[k_dim - tail :, :] *= 2.5
    elif regime == "symmetric":
        half = k_dim // 2
        d[:128] = spike_scale
        d[k_dim - 128 :] = spike_scale
        z[half:, :] = z[: k_dim - half, :][::-1]
        z[:128, :] *= 2.0
        z[k_dim - 128 :, :] *= 2.0
    elif regime != "balanced":
        raise ValueError(f"Unknown regime {regime!r}")
    a = z * np.sqrt(d)[:, None]
    h = a @ a.T + np.diag(0.15 * d)
    return 0.5 * (h + h.T)


def _weighted_mse(w_ref: np.ndarray, w_hat: np.ndarray, h_mat: np.ndarray) -> float:
    err = w_ref.astype(np.float64) - w_hat.astype(np.float64)
    return float(np.sum((err @ h_mat) * err))


def _naive_block_schur_diag(h_d: np.ndarray, block_size: int, *, direction: str) -> list[np.ndarray]:
    """Compute exact per-block Schur-complement diagonals directly via repeated Cholesky solves."""
    k_dim = int(h_d.shape[0])
    diags: list[np.ndarray] = []
    for s0 in range(0, k_dim, block_size):
        s1 = min(s0 + block_size, k_dim)
        h_bb = h_d[s0:s1, s0:s1]
        if direction == "fwd" and s1 < k_dim:
            h_bt = h_d[s0:s1, s1:]
            lt = np.linalg.cholesky(h_d[s1:, s1:])
            z = np.linalg.solve(lt, h_bt.T)
            s_b = h_bb - z.T @ z
        elif direction == "bwd" and s0 > 0:
            h_bp = h_d[s0:s1, :s0]
            lp = np.linalg.cholesky(h_d[:s0, :s0])
            z = np.linalg.solve(lp, h_bp.T)
            s_b = h_bb - z.T @ z
        else:
            s_b = h_bb
        diags.append(np.diag(s_b))
    return diags


# ---------------------------------------------------------------------------
# 1. Zero-MLX Import Isolation & Algebraic Reverse-Cholesky Identities
# ---------------------------------------------------------------------------


def test_pure_numpy_revchol_and_l5_ldlq_do_not_import_mlx() -> None:
    src_dir = str(REPO_ROOT / "packages" / "fast-shared" / "src")
    code = (
        "import sys, numpy as np\n"
        "import fast_shared.xort3_metal as x3m\n"
        "import fast_shared.l5_d8 as d8\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "rng = np.random.default_rng(11)\n"
        "W = (rng.standard_normal((2, 256)) * 0.08).astype(np.float32)\n"
        "X = rng.standard_normal((64, 256))\n"
        "H = (X.T @ X) / 64.0\n"
        "h_d, lc, hd = x3m._damp_hessian_f64(H, damp_frac=0.05)\n"
        "lr = x3m._reverse_cholesky_f64(h_d)\n"
        "d, jf, jb = x3m.select_ldlq_direction_f64(W, lc, lr)\n"
        "assert d in ('bwd', 'fwd') and jf > 0.0 and jb > 0.0\n"
        "pk, st = d8.quantize_l5_d8_g128_np(W, bpw=3, fwht_block=64, H=H, ldlq_direction='auto', return_stats=True)\n"
        "assert pk.shape == (2, 24) and st['used_ldlq'] is True and st['ldlq_direction'] in ('bwd', 'fwd')\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


@pytest.mark.parametrize("k_dim", [384, 320])
def test_reverse_cholesky_matches_naive_schur_and_does_not_mutate_input(k_dim: int) -> None:
    rng = np.random.default_rng(100 + k_dim)
    h_raw = _make_skewed_correlated_hessian(rng, k_dim, regime="front")
    # Inject slight asymmetry to verify symmetrization without mutating caller buffer.
    h_raw[0, -1] += 1e-3
    h_orig = h_raw.copy()

    h_d, lc_bwd, hd = x3m._damp_hessian_f64(h_raw, damp_frac=0.05)
    np.testing.assert_array_equal(h_raw, h_orig)

    lc_wrap, hd_wrap = x3m._cholesky_damped_f64(h_raw, damp_frac=0.05)
    np.testing.assert_array_equal(lc_wrap, lc_bwd)
    np.testing.assert_array_equal(hd_wrap, hd)

    l_rev = x3m._reverse_cholesky_f64(h_d)
    h_d_rev, l_rev_direct, hd_rev = x3m._damp_hessian_f64(h_raw, damp_frac=0.05, reverse=True)
    np.testing.assert_array_equal(h_d_rev, h_d)
    np.testing.assert_array_equal(hd_rev, hd)
    np.testing.assert_allclose(l_rev_direct, l_rev, rtol=1e-14, atol=1e-14)

    # Lower-triangularity and exact factorization H_d = Lc Lc^T = L_rev^T L_rev.
    assert np.all(np.triu(lc_bwd, k=1) == 0.0)
    assert np.all(np.triu(l_rev, k=1) == 0.0)
    assert float(np.max(np.abs(lc_bwd @ lc_bwd.T - h_d))) < 1e-11
    assert float(np.max(np.abs(l_rev.T @ l_rev - h_d))) < 1e-11

    naive_fwd = _naive_block_schur_diag(h_d, XORT3_GROUP_SIZE, direction="fwd")
    naive_bwd = _naive_block_schur_diag(h_d, XORT3_GROUP_SIZE, direction="bwd")
    for jb, (nf, nb) in enumerate(zip(naive_fwd, naive_bwd)):
        s0 = jb * XORT3_GROUP_SIZE
        s1 = min(s0 + XORT3_GROUP_SIZE, k_dim)
        sf_diag = np.sum(l_rev[s0:s1, s0:s1] ** 2, axis=0)
        sb_diag = np.sum(lc_bwd[s0:s1, s0:s1] ** 2, axis=1)
        assert float(np.max(np.abs(sf_diag - nf))) < 1e-11
        assert float(np.max(np.abs(sb_diag - nb))) < 1e-11


@pytest.mark.parametrize("k_dim", [384, 320])
@pytest.mark.parametrize("direction", ["fwd", "bwd"])
def test_exact_quadratic_loss_identity(k_dim: int, direction: str) -> None:
    """Verify tr((W - Q) H_d (W - Q)^T) == sum_b ||(tgt_b - Q_b) M_b||_F^2 to < 1e-11 rel err."""
    rng = np.random.default_rng(200 + k_dim)
    h_raw = _make_skewed_correlated_hessian(rng, k_dim, regime="front" if direction == "fwd" else "back")
    h_d, lc_bwd, _ = x3m._damp_hessian_f64(h_raw, damp_frac=0.05)
    factor = x3m._reverse_cholesky_f64(h_d) if direction == "fwd" else lc_bwd

    w = rng.standard_normal((12, k_dim)).astype(np.float64) * 0.25
    q = np.zeros_like(w)
    n_g128 = (k_dim + XORT3_GROUP_SIZE - 1) // XORT3_GROUP_SIZE
    is_fwd = direction == "fwd"
    block_iter = range(n_g128) if is_fwd else range(n_g128 - 1, -1, -1)

    step_loss_sum = 0.0
    for jb in block_iter:
        s0 = jb * XORT3_GROUP_SIZE
        s1 = min(s0 + XORT3_GROUP_SIZE, k_dim)
        has_prev = (jb > 0) if is_fwd else (jb < n_g128 - 1)
        tgt, _ = x3m._ldlq_block_target_and_diag_f64(
            w, q, factor, s0, s1, is_fwd=is_fwd, has_prev=has_prev, compute_diag=True
        )
        # Arbitrary non-trivial per-block quantizer (3-bit uniform rounding).
        q_b = np.round(tgt * 10.0) / 10.0
        q[:, s0:s1] = q_b
        l_bb = factor[s0:s1, s0:s1]
        m_b = l_bb.T if is_fwd else l_bb
        diff_m = (tgt - q_b) @ m_b
        step_loss_sum += float(np.sum(diff_m * diff_m))

    full_loss = _weighted_mse(w, q, h_d)
    assert full_loss > 0.0
    rel_err = abs(full_loss - step_loss_sum) / full_loss
    assert rel_err < 1e-11, f"direction={direction} K={k_dim}: rel_err={rel_err}"


# ---------------------------------------------------------------------------
# 2. 0-Byte 2-Way min(J_fwd, J_bwd) Selector
# ---------------------------------------------------------------------------


def test_select_ldlq_direction_skews_ties_tails_and_chunking() -> None:
    rng = np.random.default_rng(303)
    w = rng.standard_normal((16, 384)).astype(np.float32) * 0.1

    h_front = _make_skewed_correlated_hessian(rng, 384, regime="front", spike_scale=10.0)
    hd_f, lc_f, _ = x3m._damp_hessian_f64(h_front, damp_frac=0.05)
    lr_f = x3m._reverse_cholesky_f64(hd_f)
    d_f, jf_f, jb_f = select_ldlq_direction_f64(w, lc_f, lr_f)
    assert d_f == "fwd" and jf_f < jb_f

    h_back = _make_skewed_correlated_hessian(rng, 384, regime="back", spike_scale=10.0)
    hd_b, lc_b, _ = x3m._damp_hessian_f64(h_back, damp_frac=0.05)
    lr_b = x3m._reverse_cholesky_f64(hd_b)
    d_b, jf_b, jb_b = select_ldlq_direction_f64(w, lc_b, lr_b)
    assert d_b == "bwd" and jb_b < jf_b

    # Isotropic H = I -> exact tie -> deterministic "bwd".
    eye = np.eye(384, dtype=np.float64)
    d_iso, jf_iso, jb_iso = select_ldlq_direction_f64(w, eye, eye)
    assert d_iso == "bwd" and jf_iso == jb_iso

    # Non-multiple tail K=320 and large N > 1024 (exercises row-chunked col_var).
    w_big = rng.standard_normal((1300, 320)).astype(np.float32) * 0.05
    h_tail = _make_skewed_correlated_hessian(rng, 320, regime="front", spike_scale=10.0)
    hd_t, lc_t, _ = x3m._damp_hessian_f64(h_tail, damp_frac=0.05)
    lr_t = x3m._reverse_cholesky_f64(hd_t)
    d_t, jf_t, jb_t = select_ldlq_direction_f64(w_big, lc_t, lr_t)
    assert d_t == "fwd" and jf_t < jb_t

    # Exact parity against unchunked formula.
    col_var_ref = np.mean(w_big.astype(np.float64) ** 2, axis=0)
    jf_ref = sum(
        float(np.sum(lr_t[s0 : min(s0 + 128, 320), s0 : min(s0 + 128, 320)] ** 2))
        * float(np.mean(col_var_ref[s0 : min(s0 + 128, 320)]))
        for s0 in range(0, 320, 128)
    )
    assert abs(jf_t - jf_ref) / jf_ref < 1e-13

    # Empty & zero-weight matrices tie deterministically to "bwd".
    assert select_ldlq_direction_f64(np.zeros((0, 128)), np.eye(128), np.eye(128)) == ("bwd", 0.0, 0.0)
    assert select_ldlq_direction_f64(np.zeros((4, 0)), np.empty((0, 0)), np.empty((0, 0))) == ("bwd", 0.0, 0.0)
    assert select_ldlq_direction_f64(np.zeros((4, 128)), np.eye(128), np.eye(128)) == ("bwd", 0.0, 0.0)

    # Validation checks.
    with pytest.raises(ValueError, match="2D"):
        select_ldlq_direction_f64(np.zeros((2, 2, 128)), np.eye(128), np.eye(128))
    with pytest.raises(ValueError, match="Lc_bwd"):
        select_ldlq_direction_f64(w, np.eye(128), eye)
    with pytest.raises(ValueError, match="block_size"):
        select_ldlq_direction_f64(w, eye, eye, block_size=0)


# ---------------------------------------------------------------------------
# 3. xort3_metal: Bit-Exact Backward, Auto Selector, 3D Hoist, Dead Channels
# ---------------------------------------------------------------------------


def _ref_bwd_xort3_encode(w_f32: np.ndarray, h_in: np.ndarray, *, damp_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Independent reference backward Block-LDLQ(128) matching pre-edit xort3_metal."""
    import mlx.core as mx

    w = w_f32.astype(np.float64)
    n_rows, k_dim = w.shape
    n_g128 = (k_dim + 127) // 128
    lc, _ = x3m._cholesky_damped_f64(h_in, damp_frac=damp_frac)
    codes = np.zeros((n_rows, n_g128, 128), dtype=np.uint8)
    bnd = np.zeros((n_rows, n_g128), dtype=np.uint32)
    sc = np.zeros((n_rows, n_g128), dtype=np.float16)
    w_rec = np.zeros_like(w)
    for jb in range(n_g128 - 1, -1, -1):
        s0, s1 = jb * 128, min((jb + 1) * 128, k_dim)
        blk_len = s1 - s0
        ljj = lc[s0:s1, s0:s1]
        hd = np.sum(ljj * ljj, axis=1)
        if jb < n_g128 - 1:
            rhs = (w[:, s1:] - w_rec[:, s1:]) @ lc[s1:, s0:s1]
            tgt = w[:, s0:s1] + np.linalg.solve(ljj.T, rhs.T).T
        else:
            tgt = w[:, s0:s1]
        tgt_pad = np.zeros((n_rows, 128), dtype=np.float32)
        om_pad = np.zeros((n_rows, 128), dtype=np.float64)
        tgt_pad[:, :blk_len] = tgt.astype(np.float32)
        om_pad[:, :blk_len] = hd[None, :]
        rec_b, c_b, b_b, s_b = x3m._quantize_xort3_blocks(
            mx, tgt_pad, om_pad, eff_alphas=(0.80,), normalize_omega=True, chunk_blocks=2048, use_gpu=False
        )
        codes[:, jb, :] = c_b
        bnd[:, jb] = b_b
        sc[:, jb] = s_b
        w_rec[:, s0:s1] = rec_b[:, :blk_len].astype(np.float64)
    return pack_xort3_g128_np(codes, bnd, sc)


def test_xort3_bwd_bit_exact_and_direction_wins_on_skews(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    assert VALID_LDLQ_DIRECTIONS == ("bwd", "fwd", "auto")
    assert DEFAULT_XORT3_LDLQ_DIRECTION == "auto"

    rng = np.random.default_rng(404)
    w = (rng.standard_normal((6, 384)) * 0.08).astype(np.float32)

    # Front-heavy Hessian: "fwd" beats "bwd", "auto" selects "fwd" and matches "fwd" bit-for-bit.
    h_front = _make_skewed_correlated_hessian(rng, 384, regime="front", spike_scale=12.0)
    hd_f, _, _ = x3m._damp_hessian_f64(h_front, damp_frac=0.05)

    pk_ref, mt_ref = _ref_bwd_xort3_encode(w, h_front, damp_frac=0.05)
    pk_def, mt_def, st_def = quantize_xort3_weights(w, H=h_front, damp_frac=0.05, n_alpha=1, return_stats=True)
    pk_bwd, mt_bwd, st_bwd = quantize_xort3_weights(
        w, H=h_front, damp_frac=0.05, n_alpha=1, ldlq_direction="bwd", return_stats=True
    )
    pk_fwd, mt_fwd, st_fwd = quantize_xort3_weights(
        w, H=h_front, damp_frac=0.05, n_alpha=1, ldlq_direction="fwd", return_stats=True
    )
    pk_auto, mt_auto, st_auto = quantize_xort3_weights(
        w, H=h_front, damp_frac=0.05, n_alpha=1, ldlq_direction="auto", return_stats=True
    )
    mx.eval(pk_def, mt_def, pk_bwd, mt_bwd, pk_fwd, mt_fwd, pk_auto, mt_auto)

    # Default (`DEFAULT_XORT3_LDLQ_DIRECTION == "auto"`) matches explicit "auto" (here "fwd");
    # explicit "bwd" remains 100% bit-identical to the legacy backward reference.
    np.testing.assert_array_equal(np.asarray(pk_def), np.asarray(pk_auto))
    np.testing.assert_array_equal(np.asarray(mt_def), np.asarray(mt_auto))
    np.testing.assert_array_equal(np.asarray(pk_bwd), pk_ref)
    np.testing.assert_array_equal(np.asarray(mt_bwd), mt_ref)
    assert st_def.ldlq_direction == "fwd" and st_def.ldlq_fwd_frac == 1.0
    assert st_bwd.ldlq_direction == "bwd" and st_bwd.ldlq_fwd_frac == 0.0
    assert st_fwd.ldlq_direction == "fwd" and st_fwd.ldlq_fwd_frac == 1.0
    assert st_auto.ldlq_direction == "fwd" and st_auto.ldlq_fwd_frac == 1.0
    np.testing.assert_array_equal(np.asarray(pk_auto), np.asarray(pk_fwd))
    np.testing.assert_array_equal(np.asarray(mt_auto), np.asarray(mt_fwd))

    mse_bwd_f = _weighted_mse(w, dequantize_xort3_g128_np(np.asarray(pk_bwd), np.asarray(mt_bwd), K=384), hd_f)
    mse_fwd_f = _weighted_mse(w, dequantize_xort3_g128_np(np.asarray(pk_fwd), np.asarray(mt_fwd), K=384), hd_f)
    assert mse_fwd_f < mse_bwd_f * 0.85, f"Expected fwd to beat bwd on front skew: {mse_fwd_f} vs {mse_bwd_f}"

    # Back-heavy Hessian: "bwd" beats "fwd", "auto" selects "bwd" and matches "bwd" bit-for-bit.
    h_back = _make_skewed_correlated_hessian(rng, 384, regime="back", spike_scale=12.0)
    hd_b, _, _ = x3m._damp_hessian_f64(h_back, damp_frac=0.05)
    pk_bb, mt_bb = quantize_xort3_weights(w, H=h_back, damp_frac=0.05, n_alpha=1, ldlq_direction="bwd")
    pk_fb, mt_fb = quantize_xort3_weights(w, H=h_back, damp_frac=0.05, n_alpha=1, ldlq_direction="fwd")
    pk_db, mt_db, st_db = quantize_xort3_weights(w, H=h_back, damp_frac=0.05, n_alpha=1, return_stats=True)
    pk_ab, mt_ab, st_ab = quantize_xort3_weights(
        w, H=h_back, damp_frac=0.05, n_alpha=1, ldlq_direction="auto", return_stats=True
    )
    mx.eval(pk_bb, mt_bb, pk_fb, mt_fb, pk_db, mt_db, pk_ab, mt_ab)
    assert st_db.ldlq_direction == "bwd" and st_db.ldlq_fwd_frac == 0.0
    assert st_ab.ldlq_direction == "bwd" and st_ab.ldlq_fwd_frac == 0.0
    np.testing.assert_array_equal(np.asarray(pk_db), np.asarray(pk_bb))
    np.testing.assert_array_equal(np.asarray(mt_db), np.asarray(mt_bb))
    np.testing.assert_array_equal(np.asarray(pk_ab), np.asarray(pk_bb))
    mse_bwd_b = _weighted_mse(w, dequantize_xort3_g128_np(np.asarray(pk_bb), np.asarray(mt_bb), K=384), hd_b)
    mse_fwd_b = _weighted_mse(w, dequantize_xort3_g128_np(np.asarray(pk_fb), np.asarray(mt_fb), K=384), hd_b)
    assert mse_bwd_b < mse_fwd_b * 0.85, f"Expected bwd to beat fwd on back skew: {mse_bwd_b} vs {mse_fwd_b}"

    # Verify exact Cholesky factorization count: 1 for bwd, 1 for fwd, 2 for auto (never 3).
    orig_chol = np.linalg.cholesky
    calls = 0

    def _spy_chol(a: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_chol(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "cholesky", _spy_chol)
    w_sm = w[:2]
    for direction, expected in (("bwd", 1), ("fwd", 1), ("auto", 2)):
        calls = 0
        quantize_xort3_weights(w_sm, H=h_front, n_alpha=1, ldlq_direction=direction)
        assert calls == expected, f"direction={direction}: expected {expected} cholesky calls, got {calls}"
    calls = 0
    quantize_xort3_weights(w_sm, H=h_front, n_alpha=1)
    assert calls == 2, f"default direction ('auto'): expected 2 cholesky calls, got {calls}"


def test_xort3_unaligned_tail_3d_shared_hoist_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(505)
    # Non-aligned K=320 tail (K % 128 == 64).
    w_tail = (rng.standard_normal((3, 320)) * 0.07).astype(np.float32)
    h_tail = _make_skewed_correlated_hessian(rng, 320, regime="front", spike_scale=10.0)
    pk_ref_t, mt_ref_t = _ref_bwd_xort3_encode(w_tail, h_tail, damp_frac=0.05)
    for direction in ("bwd", "fwd", "auto"):
        pk, mt, st = quantize_xort3_weights(w_tail, H=h_tail, n_alpha=1, ldlq_direction=direction, return_stats=True)
        mx.eval(pk, mt)
        assert pk.shape == (3, 36) and mt.shape == (3, 3) and st.used_ldlq is True
        if direction == "bwd":
            np.testing.assert_array_equal(np.asarray(pk), pk_ref_t)
            np.testing.assert_array_equal(np.asarray(mt), mt_ref_t)

    # 3D MoE shared 2D H: _damp_hessian_f64 called ONCE outside expert loop, and "auto" picks per expert.
    h_sym = _make_skewed_correlated_hessian(rng, 256, regime="balanced")
    # Make expert 0 front-weighted (prefers fwd so block 0 gets compensated) and expert 1 back-weighted.
    w3 = (rng.standard_normal((2, 3, 256)) * 0.05).astype(np.float32)
    w3[0, :, :128] *= 8.0
    w3[1, :, 128:] *= 8.0

    orig_damp = x3m._damp_hessian_f64
    damp_calls = 0

    def _spy_damp(*args: Any, **kwargs: Any) -> Any:
        nonlocal damp_calls
        damp_calls += 1
        return orig_damp(*args, **kwargs)

    monkeypatch.setattr(x3m, "_damp_hessian_f64", _spy_damp)
    for direction in ("bwd", "fwd", "auto"):
        damp_calls = 0
        pk3, mt3, st3 = quantize_xort3_weights(w3, H=h_sym, n_alpha=1, ldlq_direction=direction, return_stats=True)
        mx.eval(pk3, mt3)
        assert damp_calls == 1, f"3D shared H ({direction}) called _damp_hessian_f64 {damp_calls} times"
        assert pk3.shape == (2, 3, 24) and mt3.shape == (2, 3, 2)
        if direction == "auto":
            assert st3.ldlq_direction == "mixed"
            assert st3.ldlq_fwd_frac == 0.5

    # 3D per-expert (E, K, K) H with opposite skews.
    h_pair = np.stack(
        [
            _make_skewed_correlated_hessian(rng, 256, regime="front", spike_scale=10.0),
            _make_skewed_correlated_hessian(rng, 256, regime="back", spike_scale=10.0),
        ],
        axis=0,
    )
    damp_calls = 0
    _, _, st_pe = quantize_xort3_weights(
        (rng.standard_normal((2, 2, 256)) * 0.05).astype(np.float32),
        H=h_pair,
        n_alpha=1,
        ldlq_direction="auto",
        return_stats=True,
    )
    assert damp_calls == 2
    assert st_pe.ldlq_direction == "mixed" and st_pe.ldlq_fwd_frac == 0.5

    # Direct _block_ldlq_128_encode_2d with precomputed_factors skips _damp_hessian_f64 & returns 5-tuple.
    _, lc_p, hd_p = orig_damp(h_sym, damp_frac=0.05)
    damp_calls = 0
    res5 = x3m._block_ldlq_128_encode_2d(
        mx,
        w3[0],
        None,
        damp_frac=0.05,
        eff_alphas=(0.80,),
        normalize_omega=True,
        chunk_blocks=2048,
        use_gpu=False,
        ldlq_direction="bwd",
        precomputed_factors=(lc_p, None, hd_p),
    )
    assert damp_calls == 0 and len(res5) == 5

    # Positional 9-arg Xort3QuantStats compatibility & H=None / n_rows=0 stats.
    st_pos = Xort3QuantStats(1.0, 2.0, 3.25, 12, 2, False, 0.05, 0.1, 128)
    assert st_pos.ldlq_direction == "none" and st_pos.ldlq_fwd_frac == 0.0
    _, _, st_none = quantize_xort3_weights(w_tail[:1, :128], n_alpha=1, return_stats=True)
    assert st_none.ldlq_direction == "none" and st_none.ldlq_fwd_frac == 0.0
    _, _, st_empty = quantize_xort3_weights(np.zeros((0, 128), dtype=np.float32), H=np.eye(128), return_stats=True)
    assert st_empty.ldlq_direction == "none" and st_empty.ldlq_fwd_frac == 0.0

    # Metadata ABI version unchanged; ldlq_direction omitted unless supplied.
    meta_default = xort3_g128_metadata(K=256, N=128, ldlq=True)
    assert meta_default["format_version"] == XORT3_G128_FORMAT_VERSION == 1
    assert meta_default["format_id"] == XORT3_G128_FORMAT_ID == "xort3_g128_v1"
    assert "ldlq_direction" not in meta_default
    for tag in ("bwd", "fwd", "auto", "mixed", "none"):
        meta_dir = xort3_g128_metadata(K=256, N=128, ldlq=True, ldlq_direction=tag)
        assert meta_dir["ldlq_direction"] == tag
    with pytest.raises(ValueError, match="ldlq_direction"):
        xort3_g128_metadata(K=256, N=128, ldlq_direction="sideways")

    # Fail-closed validation of ldlq_direction even when H is None or n_rows == 0.
    with pytest.raises(ValueError, match="ldlq_direction"):
        quantize_xort3_weights(w_tail[:1, :128], ldlq_direction="invalid")
    with pytest.raises(ValueError, match="ldlq_direction"):
        quantize_xort3_weights(np.zeros((0, 128), dtype=np.float32), ldlq_direction="invalid")


def test_xort3_dead_channels_tiny_scale_and_all_dead() -> None:
    rng = np.random.default_rng(606)
    k_dim = 256
    h_tiny = _make_skewed_correlated_hessian(rng, k_dim, regime="front", spike_scale=4.0) * 1e-10
    dead_idx = np.array([3, 17, 130, 250])
    # Add non-zero off-diagonals on dead rows/cols to verify decoupling clears them.
    h_tiny[dead_idx, :] = 1e-9
    h_tiny[:, dead_idx] = 1e-9
    h_tiny[dead_idx, dead_idx] = 0.0

    h_d, lc_bwd, hd = x3m._damp_hessian_f64(h_tiny, damp_frac=0.05)
    l_rev = x3m._reverse_cholesky_f64(h_d)
    assert np.all(np.isfinite(lc_bwd)) and np.all(np.isfinite(l_rev)) and np.all(np.isfinite(hd))
    assert float(np.max(hd)) < 1e-7  # scale-relative (no fixed 1.0 or 1e-6 floor)
    for idx in dead_idx:
        row_b = lc_bwd[idx].copy()
        col_b = lc_bwd[:, idx].copy()
        row_f = l_rev[idx].copy()
        col_f = l_rev[:, idx].copy()
        row_b[idx] = col_b[idx] = row_f[idx] = col_f[idx] = 0.0
        assert float(np.max(np.abs(row_b))) == 0.0
        assert float(np.max(np.abs(col_b))) == 0.0
        assert float(np.max(np.abs(row_f))) == 0.0
        assert float(np.max(np.abs(col_f))) == 0.0

    # Quantize with fwd and bwd on dead-channel tiny Hessian -> finite, no NaN/Inf.
    w = (rng.standard_normal((2, k_dim)) * 0.08).astype(np.float32)
    for direction in ("bwd", "fwd", "auto"):
        pk, mt = quantize_xort3_weights(w, H=h_tiny, n_alpha=1, ldlq_direction=direction)
        deq = dequantize_xort3_g128_np(np.asarray(pk), np.asarray(mt), K=k_dim)
        assert np.all(np.isfinite(deq))

    # All-dead Hessian -> exact identity factors.
    h_dead = np.zeros((16, 16), dtype=np.float64)
    hd_0, lc_0, diag_0 = x3m._damp_hessian_f64(h_dead, damp_frac=0.05)
    np.testing.assert_array_equal(hd_0, np.eye(16))
    np.testing.assert_array_equal(lc_0, np.eye(16))
    np.testing.assert_array_equal(diag_0, np.ones(16))


# ---------------------------------------------------------------------------
# 4. l5_d8: Cross-Block Block-LDLQ(128), FWHT Rotation, rht4096 Fail-Closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bpw", [3, 4])
@pytest.mark.parametrize("fwht_block", [0, 64])
def test_l5_d8_np_ldlq_cuts_mse_and_preserves_none_path(bpw: int, fwht_block: int) -> None:
    rng = np.random.default_rng(700 + bpw * 100 + fwht_block)
    n_rows, k_dim = 4, 384
    w = (rng.standard_normal((n_rows, k_dim)) * 0.08).astype(np.float32)

    # H=None fast path is bit-exact and ignores valid ldlq_direction.
    pk_rtn, st_rtn = quantize_l5_d8_g128_np(w, bpw=bpw, fwht_block=fwht_block, return_stats=True)
    pk_rtn_auto = quantize_l5_d8_g128_np(w, bpw=bpw, fwht_block=fwht_block, ldlq_direction="auto")
    np.testing.assert_array_equal(pk_rtn, pk_rtn_auto)
    assert "used_ldlq" not in st_rtn

    h_bal = _make_skewed_correlated_hessian(rng, k_dim, regime="balanced")
    h_bal_d, _, _ = x3m._damp_hessian_f64(h_bal, damp_frac=0.05)
    pk_bal_b = quantize_l5_d8_g128_np(w, bpw=bpw, fwht_block=fwht_block, H=h_bal, damp_frac=0.05, ldlq_direction="bwd")
    pk_bal_f = quantize_l5_d8_g128_np(w, bpw=bpw, fwht_block=fwht_block, H=h_bal, damp_frac=0.05, ldlq_direction="fwd")
    mse_bal_rtn = _weighted_mse(w, dequantize_l5_d8_g128_np(pk_rtn, bpw=bpw, fwht_block=fwht_block), h_bal_d)
    assert _weighted_mse(w, dequantize_l5_d8_g128_np(pk_bal_b, bpw=bpw, fwht_block=fwht_block), h_bal_d) < mse_bal_rtn
    assert _weighted_mse(w, dequantize_l5_d8_g128_np(pk_bal_f, bpw=bpw, fwht_block=fwht_block), h_bal_d) < mse_bal_rtn

    w_rtn = dequantize_l5_d8_g128_np(pk_rtn, bpw=bpw, fwht_block=fwht_block)
    for regime, expected_dir in (("front", "fwd"), ("back", "bwd")):
        h_skew = _make_skewed_correlated_hessian(rng, k_dim, regime=regime, spike_scale=10.0)
        h_d, _, _ = x3m._damp_hessian_f64(h_skew, damp_frac=0.05)

        pk_bwd, st_bwd = quantize_l5_d8_g128_np(
            w, bpw=bpw, fwht_block=fwht_block, H=h_skew, damp_frac=0.05, ldlq_direction="bwd", return_stats=True
        )
        pk_fwd, st_fwd = quantize_l5_d8_g128_np(
            w, bpw=bpw, fwht_block=fwht_block, H=h_skew, damp_frac=0.05, ldlq_direction="fwd", return_stats=True
        )
        pk_auto, st_auto = quantize_l5_d8_g128_np(
            w, bpw=bpw, fwht_block=fwht_block, H=h_skew, damp_frac=0.05, ldlq_direction="auto", return_stats=True
        )
        assert pk_auto.shape == (n_rows, (k_dim // 128) * L5_D8_WORDS_PER_G128[bpw])
        assert pk_auto.dtype == np.uint32
        assert st_bwd["used_ldlq"] is True and st_bwd["ldlq_direction"] == "bwd"
        assert st_fwd["used_ldlq"] is True and st_fwd["ldlq_direction"] == "fwd"
        assert st_auto["used_ldlq"] is True and st_auto["ldlq_direction"] == expected_dir
        np.testing.assert_array_equal(pk_auto, pk_fwd if expected_dir == "fwd" else pk_bwd)

        mse_rtn = _weighted_mse(w, w_rtn, h_d)
        mse_bwd = _weighted_mse(w, dequantize_l5_d8_g128_np(pk_bwd, bpw=bpw, fwht_block=fwht_block), h_d)
        mse_fwd = _weighted_mse(w, dequantize_l5_d8_g128_np(pk_fwd, bpw=bpw, fwht_block=fwht_block), h_d)
        mse_win = mse_fwd if expected_dir == "fwd" else mse_bwd
        mse_lose = mse_bwd if expected_dir == "fwd" else mse_fwd
        assert mse_win < mse_rtn * 0.5, f"bpw={bpw} fb={fwht_block} {regime}: win={mse_win:.4e} vs rtn={mse_rtn:.4e}"
        assert mse_win < mse_lose * 0.5, f"bpw={bpw} fb={fwht_block} {regime}: win={mse_win:.4e} vs lose={mse_lose:.4e}"


@pytest.mark.parametrize("fwht_block", [32, 64, 128])
def test_l5_d8_fwht_rotation_equivalence_exact_bits(fwht_block: int) -> None:
    rng = np.random.default_rng(900 + fwht_block)
    w = (rng.standard_normal((3, 256)) * 0.08).astype(np.float32)
    h = _make_skewed_correlated_hessian(rng, 256, regime="front")
    h_rot = d8._apply_fwht_np(d8._apply_fwht_np(h, fwht_block).T, fwht_block).T

    pk_unrot = quantize_l5_d8_g128_np(
        w, bpw=3, fwht_block=fwht_block, H=h, ldlq_direction="auto", h_is_rotated=False
    )
    pk_prerot = quantize_l5_d8_g128_np(
        w, bpw=3, fwht_block=fwht_block, H=h_rot, ldlq_direction="auto", h_is_rotated=True
    )
    np.testing.assert_array_equal(pk_unrot, pk_prerot)


def test_l5_d8_metal_cpu_fallback_rht4096_and_mocked_gpu_orchestration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlx.core as mx
    from fast_shared.l5_metal import _rht_cpu, make_rht_sign_bits

    assert d8._VALID_L5_D8_LDLQ_DIRECTIONS == VALID_LDLQ_DIRECTIONS

    rng = np.random.default_rng(1001)
    w = (rng.standard_normal((5, 256)) * 0.08).astype(np.float32)
    h = _make_skewed_correlated_hessian(rng, 256, regime="front")

    # CPU fallback matches quantize_l5_d8_g128_np bit-for-bit.
    pk_np, st_np = quantize_l5_d8_g128_np(
        w, bpw=3, fwht_block=64, H=h, ldlq_direction="auto", return_stats=True
    )
    pk_m, st_m = quantize_l5_d8_layer_weights(
        mx.array(w), bpw=3, input_transform="fwht64", H=h, ldlq_direction="auto", return_stats=True
    )
    mx.eval(pk_m)
    np.testing.assert_array_equal(np.asarray(pk_m), pk_np)
    assert isinstance(st_m, L5D8QuantStats)
    assert st_m.used_ldlq is True and st_m.ldlq_direction == st_np["ldlq_direction"]

    # Also accept H as mx.array (preserving mx.float64 without FP32 downcast) and reject non-finite inputs.
    pk_mx_h = quantize_l5_d8_g128_metal(
        mx.array(w[:2]), bpw=3, input_transform="none", H=mx.array(h, dtype=mx.float64), ldlq_direction="fwd"
    )
    pk_np_h = quantize_l5_d8_g128_np(w[:2], bpw=3, fwht_block=0, H=h, ldlq_direction="fwd")
    mx.eval(pk_mx_h)
    np.testing.assert_array_equal(np.asarray(pk_mx_h), pk_np_h)

    # Confirm tiny 1e-10 FP64-only perturbation in mx.float64 H is preserved rather than truncated to FP32.
    seen_h_dtype: list[np.dtype[Any]] = []
    seen_h_val: list[float] = []
    orig_val_h = d8._validate_d8_hessian_np

    def _spy_val_h(h_raw: Any, kd: int) -> np.ndarray:
        out_h = orig_val_h(h_raw, kd)
        seen_h_dtype.append(out_h.dtype)
        seen_h_val.append(float(out_h[0, 0]))
        return out_h

    h_f64_precise = np.eye(128, dtype=np.float64)
    h_f64_precise[0, 0] = 1.0 + 1e-10
    with monkeypatch.context() as mp:
        mp.setattr(d8, "_validate_d8_hessian_np", _spy_val_h)
        quantize_l5_d8_g128_metal(
            mx.zeros((0, 128), dtype=mx.float32), bpw=3, H=mx.array(h_f64_precise, dtype=mx.float64)
        )
    assert seen_h_dtype == [np.dtype(np.float64)]
    assert seen_h_val[0] == 1.0 + 1e-10

    w_nan = w[:2].copy()
    w_nan[0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        quantize_l5_d8_g128_metal(mx.array(w_nan), bpw=3, H=h)
    w_inf = w[:2].copy()
    w_inf[1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        quantize_l5_d8_g128_metal(mx.array(w_inf), bpw=3, H=h)
    with pytest.raises(ValueError, match="finite"):
        select_ldlq_direction_f64(w_nan, np.eye(256), np.eye(256))
    with pytest.raises(ValueError, match="finite"):
        select_ldlq_direction_f64(w_inf, np.eye(256), np.eye(256))
    lc_nan = np.eye(256, dtype=np.float64)
    lc_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        select_ldlq_direction_f64(w[:2], lc_nan, np.eye(256))
    lr_inf = np.eye(256, dtype=np.float64)
    lr_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        select_ldlq_direction_f64(w[:2], np.eye(256), lr_inf)

    # Positional 8-arg L5D8QuantStats compatibility + n_rows=0 / H=None telemetry.
    st_pos = L5D8QuantStats("l5_d8_g128_3bpw", 3.0, 1.0, 0.1, 10.0, 0.0, 0.0, 0.01)
    assert st_pos.used_ldlq is False and st_pos.ldlq_direction == "none"
    _, st_none = quantize_l5_d8_g128_metal(mx.array(w), bpw=3, return_stats=True)
    assert st_none.used_ldlq is False and st_none.ldlq_direction == "none"
    _, st_empty = quantize_l5_d8_g128_metal(
        mx.zeros((0, 256), dtype=mx.float32), bpw=3, H=h, return_stats=True
    )
    assert st_empty.used_ldlq is True and st_empty.ldlq_direction == "none"

    # rht4096 fail-closed unless h_is_rotated=True.
    with pytest.raises(ValueError, match="h_is_rotated=True"):
        quantize_l5_d8_g128_metal(
            mx.array(w), bpw=3, input_transform="rht4096", rht_block_size=128, H=h, h_is_rotated=False
        )
    sb = make_rht_sign_bits(128, seed=42)
    h_r1 = _rht_cpu(mx.array(h.astype(np.float32)), sb, block_size=128, inverse=False, out_dtype=mx.float32)
    h_r2 = _rht_cpu(h_r1.T, sb, block_size=128, inverse=False, out_dtype=mx.float32).T
    mx.eval(h_r2)
    pk_rht, st_rht = quantize_l5_d8_g128_metal(
        mx.array(w),
        bpw=3,
        input_transform="rht4096",
        rht_block_size=128,
        rht_sign_bits=sb,
        H=np.asarray(h_r2, dtype=np.float64),
        h_is_rotated=True,
        ldlq_direction="auto",
        return_stats=True,
    )
    mx.eval(pk_rht)
    assert pk_rht.shape == (5, 24) and st_rht.used_ldlq is True

    # Mocked GPU-path LDLQ orchestration: chunking parity, input_transform="none", mx.clear_cache().
    seen_tfs: list[str] = []
    clear_calls = 0
    orig_clear = mx.clear_cache

    def _fake_gpu_chunk(w_2d: Any, **kw: Any) -> tuple[Any, float, float, float, float, int]:
        seen_tfs.append(str(kw["input_transform"]))
        arr = np.asarray(w_2d, dtype=np.float32)
        pk_b, st_b = quantize_l5_d8_g128_np(
            arr,
            bpw=int(kw["bpw"]),
            fwht_block=0,
            mode=str(kw["encoder_mode"]),
            enable_coarse_bit=bool(kw["enable_coarse_bit"]),
            schedule=kw["schedule"],
            return_stats=True,
        )
        n_g = int(arr.shape[0]) * (int(arr.shape[1]) // 128)
        return mx.array(pk_b, dtype=mx.uint32), 0.0, 0.0, float(st_b["wrap_rate"]) * n_g, float(st_b["coarse_frac"]) * n_g, n_g

    def _spy_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1
        orig_clear()

    monkeypatch.setattr(d8, "_metal_active", lambda: True)
    monkeypatch.setattr(d8, "_quantize_l5_d8_gpu_chunk", _fake_gpu_chunk)
    monkeypatch.setattr(mx, "clear_cache", _spy_clear)

    pk_g_full, st_g_full = quantize_l5_d8_g128_metal(
        mx.array(w), bpw=3, input_transform="fwht64", H=h, ldlq_direction="auto", chunk_rows=0, return_stats=True
    )
    pk_g_chunk, st_g_chunk = quantize_l5_d8_g128_metal(
        mx.array(w), bpw=3, input_transform="fwht64", H=h, ldlq_direction="auto", chunk_rows=2, return_stats=True
    )
    mx.eval(pk_g_full, pk_g_chunk)
    np.testing.assert_array_equal(np.asarray(pk_g_full), np.asarray(pk_g_chunk))
    assert set(seen_tfs) == {"none"}
    assert clear_calls == 4  # 2 blocks per call x 2 calls
    assert st_g_full.used_ldlq is True and st_g_chunk.ldlq_direction == st_g_full.ldlq_direction

    # Fail-closed validation checks.
    with pytest.raises(ValueError, match="ldlq_direction"):
        quantize_l5_d8_g128_np(w, ldlq_direction="nope")
    with pytest.raises(ValueError, match="damp_frac"):
        quantize_l5_d8_g128_np(w, damp_frac=-0.01)
    with pytest.raises(ValueError, match="h_is_rotated"):
        quantize_l5_d8_g128_np(w, h_is_rotated="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2D"):
        quantize_l5_d8_g128_np(w[None, :, :], H=h)
    with pytest.raises(ValueError, match="Expected H shape"):
        quantize_l5_d8_g128_np(w, H=np.eye(128))
    h_nan = h.copy()
    h_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        quantize_l5_d8_g128_np(w, H=h_nan)
