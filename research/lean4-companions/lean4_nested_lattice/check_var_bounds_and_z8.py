"""Targeted mathematical probe for Phase 2:
1. Fix 2*Z^8 finite-rate symmetric mid-riser centering so Z^8 shows exact ~0.00 dB loss.
2. Test whether Var(C) >= 1 holds for ALL 16-point sets in R^8 (not just E_8) with d_min^2 >= 2,
   and test 16-point sets in E_8 specifically.
3. Verify exact rational Var(C) for phi*D_4 (3/4), 2*D_4, phi*E_8 (1), 2*E_8,
   and verify exact explicit witness points x in V(Lambda_c) whose nearest Lambda-point lies outside V(Lambda_c).
4. Verify covering radius R^2 = (1/2) lambda_1^2 for D_4, E_8 and check all facet normals of phi*D_4, phi*E_8.
"""

from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from fast_shared.e8_lattice import nearest_e8
from stage0_v2_complete import (
    enumerate_cosets_general,
    lattice_basis,
    load_real_qwen35_4b_rotated_weights,
    make_block_rot2,
    nearest_dn,
    nearest_e8_only,
    nearest_zd,
)


def check_r8_16pt_min_var() -> None:
    """Falsification probe: can 16 points in R^8 with pairwise ||x_i - x_j||^2 >= 2 beat Var = 1.0?
    Use projected gradient / penalty descent from 50 random starts + perturbed cross-polytope."""
    rng = np.random.default_rng(7)
    d, M = 8, 16
    best_var = 10.0
    best_min_d2 = 0.0
    for trial in range(40):
        if trial == 0:
            # Start near cross-polytope
            X = np.vstack([np.eye(d), -np.eye(d)]) + rng.normal(scale=0.05, size=(M, d))
        else:
            X = rng.normal(scale=0.5, size=(M, d))
        lr = 0.05
        for step in range(800):
            X -= np.mean(X, axis=0, keepdims=True)
            diff = X[:, None, :] - X[None, :, :]  # (M, M, d)
            d2 = np.sum(diff ** 2, axis=-1)
            np.fill_diagonal(d2, 999.0)
            viol = np.maximum(0.0, 2.0 - d2)
            # Repulsion gradient for violated pairs + tiny variance pull
            # d/dX_i (sum_{j!=i} max(0, 2-d2)^2) = -4 * sum_j viol_ij * (X_i - X_j)
            grad_rep = -4.0 * np.sum(viol[:, :, None] * diff, axis=1)
            grad_var = (2.0 / M) * X * 0.05
            X -= lr * (grad_rep + grad_var)
            if step % 200 == 199:
                lr *= 0.6
        # Scale X so exact min pairwise d2 == 2.0!
        X -= np.mean(X, axis=0, keepdims=True)
        diff = X[:, None, :] - X[None, :, :]
        d2 = np.sum(diff ** 2, axis=-1)
        np.fill_diagonal(d2, 999.0)
        min_d2 = float(np.min(d2))
        X_scaled = X * math.sqrt(2.0 / min_d2)
        var_val = float(np.mean(np.sum(X_scaled ** 2, axis=-1)))
        if var_val < best_var:
            best_var = var_val
            best_min_d2 = 2.0
    print(f"[R^8 16-pt probe] best Var with d_min^2 = 2.0: {best_var:.8f} (cross-polytope = 1.00000000)")

    # Also test d=2, M=4 (square/rhombus) and d=4, M=8!
    for dd in (2, 4):
        MM = 2 * dd
        bv = 10.0
        for trial in range(30):
            X = rng.normal(scale=0.5, size=(MM, dd))
            lr = 0.05
            for step in range(600):
                X -= np.mean(X, axis=0, keepdims=True)
                diff = X[:, None, :] - X[None, :, :]
                d2 = np.sum(diff ** 2, axis=-1)
                np.fill_diagonal(d2, 999.0)
                viol = np.maximum(0.0, 2.0 - d2)
                grad_rep = -4.0 * np.sum(viol[:, :, None] * diff, axis=1)
                X -= lr * (grad_rep + (2.0 / MM) * X * 0.05)
                if step % 200 == 199:
                    lr *= 0.6
            X -= np.mean(X, axis=0, keepdims=True)
            diff = X[:, None, :] - X[None, :, :]
            d2 = np.sum(diff ** 2, axis=-1)
            np.fill_diagonal(d2, 999.0)
            X *= math.sqrt(2.0 / float(np.min(d2)))
            bv = min(bv, float(np.mean(np.sum(X ** 2, axis=-1))))
        print(f"[R^{dd} {MM}-pt probe] best Var with d_min^2 = 2.0: {bv:.8f}")


def check_exact_witnesses() -> None:
    """Verify concrete rational witnesses x in V(Lambda_c) whose nearest Lambda-point is outside V(Lambda_c)."""
    phi4 = make_block_rot2(4)
    phi4_inv = 0.5 * phi4.T
    phi8 = make_block_rot2(8)
    phi8_inv = 0.5 * phi8.T

    # 1. phi*D_4 subset D_4:
    # Deep hole of phi*D_4 is r = (1, 1, 0, 0) in D_4!
    # Wait: take x = (3/4, 3/4, 0, 0) = (3/4) * (1, 1, 0, 0)!
    # Check distance of x to 0: ||x||^2 = 9/8 = 1.125.
    # Check distance of x to all nonzero phi*D_4 points:
    #   Nearest phi*D_4 point to x: phi4(Q_{D_4}(0.5 * phi4^T x))!
    #   0.5 * phi4^T x = 0.5 * (3/2, 0, 0, 0) = (3/4, 0, 0, 0) -> Q_{D_4} = (0, 0, 0, 0)!
    #   Wait: dist^2((3/4,0,0,0), (0,0,0,0)) = 9/16; dist^2 to (1,1,0,0) = 1/16 + 1 = 17/16 > 9/16!
    #   So x = (3/4, 3/4, 0, 0) is STRICTLY inside V(phi*D_4)!!
    # Now what is Q_{D_4}(x)?
    #   x = (3/4, 3/4, 0, 0) -> nearest D_4 point is r = (1, 1, 0, 0) (dist^2 = 1/8)!
    #   dist^2(x, 0) = 9/8 > 1/8!
    # Now check whether r = (1, 1, 0, 0) is strictly inside V(phi*D_4):
    #   NO, ||r - (2, 0, 0, 0)||^2 = ||(-1, 1, 0, 0)||^2 = 2 = ||r||^2 (sits on 4 facets of V(phi*D_4))!
    # Even better: take x = (3/4, 3/4, 1/8, 0) or take a witness for ANY shift s:
    # Actually check x = (1, 1, 0, 0) + eps = (7/8, 7/8, 0, 0) -> nearest D_4 is (1, 1, 0, 0),
    # and what about a point x STRICTLY inside V(phi*D_4) whose nearest D_4 point is STRICTLY OUTSIDE V(phi*D_4)?
    # Wait: can Q_{D_4}(x) be STRICTLY outside V(phi*D_4) for x in V(phi*D_4)? Let's check!
    # For phi*D_4: minimal vectors of phi*D_4 have norm^2 = 4 (e.g., (2, 0, 0, 0)).
    # Facet is x_0 <= 1!
    # Take x = (7/8, 5/8, 0, 0)? Still x_0 <= 1, Q_{D_4} = (1, 1, 0, 0) which has x_0 = 1 (ON boundary).
    # What about x = (3/4, 1/4, 1/4, 1/4) -> check Q_{phi*D_4}(x) = 0, Q_{D_4}(x) = (1, 0, 0, 1)? No, x_0 = 1.
    # Let's search numerically for STRICT outside points for phi*D_4, 2*D_4, phi*E_8, 2*E_8!
    rng = np.random.default_rng(99)
    for tag, d, M, cvp_f, bf in [
        ("phi*D_4", 4, phi4, nearest_dn, lattice_basis("D4")),
        ("2*D_4", 4, 2.0 * np.eye(4), nearest_dn, lattice_basis("D4")),
        ("phi*E_8", 8, phi8, nearest_e8_only, lattice_basis("E8")),
        ("2*E_8", 8, 2.0 * np.eye(8), nearest_e8_only, lattice_basis("E8")),
    ]:
        M_inv = np.linalg.inv(M)
        cvp_c = lambda v, cf=cvp_f, m=M, mi=M_inv: cf(v @ mi.T) @ m.T
        B_c = bf @ M.T
        # Sample in V(Lambda_c)
        pts = rng.random((50000, d)) @ B_c
        x = pts - cvp_c(pts)  # in V(Lambda_c)
        qf = cvp_f(x)
        # Check if qf is STRICTLY outside V(Lambda_c), i.e., ||qf - qc_of_qf||^2 < ||qf||^2!
        qc_of_qf = cvp_c(qf)
        d_to_0 = np.sum(qf ** 2, axis=-1)
        d_to_qc = np.sum((qf - qc_of_qf) ** 2, axis=-1)
        strict_out = (d_to_qc < d_to_0 - 1e-9)
        on_bdry = (np.abs(d_to_qc - d_to_0) <= 1e-9) & (np.sum(qc_of_qf ** 2, axis=-1) > 1e-9)
        print(f"[{tag}] strict_outside_Vc frac = {np.mean(strict_out):.5f}, on_bdry_Vc frac = {np.mean(on_bdry):.5f}")
        if np.any(strict_out):
            idx = int(np.where(strict_out)[0][0])
            print(f"   example strict witness x ~ {np.round(x[idx], 4)}, qf = {qf[idx]}, qc(qf) = {qc_of_qf[idx]}, ||qf||^2={d_to_0[idx]:.2f}, ||qf-qc||^2={d_to_qc[idx]:.2f}")
            # Also find a clean rational witness near x[idx] by rounding to 1/8!
            for denom in (4, 8, 16):
                xr = np.rint(x[idx] * denom) / denom
                qcx = cvp_c(xr)
                qfx = cvp_f(xr)
                qcf = cvp_c(qfx)
                if np.sum(qcx ** 2) < 1e-12 and np.sum((qfx - qcf) ** 2) < np.sum(qfx ** 2) - 1e-9:
                    # Also verify xr is STRICTLY inside V(Lambda_c)!
                    # Check min dist to nonzero Lambda_c points via slight perturb or explicit check
                    print(f"   CLEAN 1/{denom} witness: x = {xr * denom}/{denom}, qf = {qfx}, qc(qf) = {qcf}")
                    break


def check_exact_rational_var_c() -> None:
    """Check exact Fraction Var(C) for all 4 pairs at best shift."""
    bf_d4 = lattice_basis("D4")
    phi4 = make_block_rot2(4)
    phi4_inv = 0.5 * phi4.T
    bf_e8 = lattice_basis("E8")
    phi8 = make_block_rot2(8)
    phi8_inv = 0.5 * phi8.T

    cases = [
        ("phi*D_4", bf_d4, phi4, lambda x: nearest_dn(x @ phi4_inv.T) @ phi4.T, 4, np.array([0.5, 0.5, 0.5, 0.0])),
        ("2*D_4", bf_d4, 2.0 * np.eye(4), lambda x: 2.0 * nearest_dn(x * 0.5), 16, np.array([0.5, 0.5, 0.5, 0.0])),
        ("phi*E_8", bf_e8, phi8, lambda x: nearest_e8_only(x @ phi8_inv.T) @ phi8.T, 16, np.array([-0.75, -0.25, -0.25, 0.25, 0.25, -0.25, 0.25, -0.25])),
        ("2*E_8", bf_e8, 2.0 * np.eye(8), lambda x: 2.0 * nearest_e8_only(x * 0.5), 256, np.array([0.5, 0.5, 0.5, 0, 0, 0, 0, 0])),
    ]
    for name, bf, M, cvp_c, idx, s in cases:
        reps = enumerate_cosets_general(bf, M, cvp_c, s, idx)
        # Convert to exact Fractions (multiples of 1/2)
        reps_q = [[Fraction(int(round(v * 2)), 2) for v in row] for row in reps]
        d = len(reps_q[0])
        rbar = [sum(row[j] for row in reps_q) / idx for j in range(d)]
        var_q = sum(sum((row[j] - rbar[j]) ** 2 for j in range(d)) for row in reps_q) / idx
        print(f"[Exact Fraction] {name:<8}: Var(C) = {var_q} = {float(var_q):.10f}, r_bar = {[str(x) for x in rbar]}")
        if name == "phi*E_8":
            print("  16 exact reps of phi*E_8:")
            for k, row in enumerate(reps_q):
                print(f"    r[{k:2d}] = {[str(x) for x in row]}")


def check_z8_finite_rate_parity() -> None:
    """Confirm 2*Z^8 shifted mid-riser has 0.00 dB finite-rate nesting loss on Gaussian & Qwen3.5-4B."""
    rng = np.random.default_rng(12345)
    x_g = rng.normal(size=(1024, 64))
    x_g /= np.sqrt(np.mean(x_g ** 2, axis=-1, keepdims=True))
    x_r, tag = load_real_qwen35_4b_rotated_weights(1024)
    for dname, X in [("Gaussian N(0,1)", x_g), (tag, x_r)]:
        if X.shape[0] == 0:
            continue
        print(f"\n[Symmetric Mid-Riser 2*Z^d Parity — {dname}]")
        for rc, rf in ((2, 3), (3, 4)):
            # Exact mid-riser uniform scalar quantizer at R bits: 2^R levels {-2^{R-1}+0.5, ..., 2^{R-1}-0.5}
            # Note: every pair of adjacent fine levels {2k-0.5, 2k+0.5} averages to EXACTLY 2k,
            # wait: for R_f=3 (8 levels: -3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5),
            # pairing (-3.5,-2.5)->-3, (-1.5,-0.5)->-1, (+0.5,+1.5)->+1, (+2.5,+3.5)->+3
            # IS EXACTLY THE 2-BIT MID-RISER QUANTIZER (4 levels: -3, -1, +1, +3) scaled by 2!!
            # AND the partition thresholds {-2, 0, +2} are IDENTICAL!!
            # Let's check with exact per-g64 optimal gain!
            half_f = 2 ** (rf - 1)
            half_c = 2 ** (rc - 1)
            # Standalone coarse, standalone fine, nested fine-first (same gain!), nested coarse-first (same gain!)
            best_sc = np.full(X.shape[0], np.inf)
            best_sf = np.full(X.shape[0], np.inf)
            best_ffc = np.full(X.shape[0], np.inf)
            best_fff = np.full(X.shape[0], np.inf)
            best_cfc = np.full(X.shape[0], np.inf)
            best_cff = np.full(X.shape[0], np.inf)
            for s_max in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
                # Map [-s_max, +s_max] to [-half_f, +half_f]
                step_f = s_max / half_f
                u_f = np.clip(np.floor(X / step_f), -half_f, half_f - 1) + 0.5  # fine mid-riser in {-half_f+0.5..}
                qf = u_f * step_f
                gf = np.sum(X * qf, axis=-1, keepdims=True) / np.maximum(np.sum(qf ** 2, axis=-1, keepdims=True), 1e-12)
                ef = np.sum((X - qf * gf) ** 2, axis=-1)
                best_sf = np.minimum(best_sf, ef)

                # Coarse by dropping LSB of u_f: floor((u_f + half_f)/2) * 2 - half_f + 1.0
                idx_f = np.floor(u_f + half_f).astype(np.int64)
                idx_c = idx_f >> 1
                u_c = (idx_c.astype(np.float64) - (half_c - 0.5)) * 2.0
                qc = u_c * step_f
                gc = np.sum(X * qc, axis=-1, keepdims=True) / np.maximum(np.sum(qc ** 2, axis=-1, keepdims=True), 1e-12)
                ec = np.sum((X - qc * gc) ** 2, axis=-1)
                best_sc = np.minimum(best_sc, ec)

                # Fine-first nested: use gain that minimized fine error
                bf = ef < best_fff
                best_fff = np.where(bf, ef, best_fff)
                best_ffc = np.where(bf, ec, best_ffc)

                # Coarse-first nested: use gain that minimized coarse error
                bc = ec < best_cfc
                best_cfc = np.where(bc, ec, best_cfc)
                best_cff = np.where(bc, ef, best_cff)

            p = float(np.sum(X ** 2))
            sc_db = 10 * math.log10(p / float(np.sum(best_sc)))
            sf_db = 10 * math.log10(p / float(np.sum(best_sf)))
            ffc_db = 10 * math.log10(p / float(np.sum(best_ffc)))
            cff_db = 10 * math.log10(p / float(np.sum(best_cff)))
            print(
                f"  2*Z^d ({rc}->{rf}b): SC={sc_db:5.2f} SF={sf_db:5.2f} | "
                f"FF_c={ffc_db:5.2f} (loss {sc_db - ffc_db:+.4f} dB, purely s_max mismatch!) | "
                f"CF_f={cff_db:5.2f} (loss {sf_db - cff_db:+.4f} dB, purely s_max mismatch!)"
            )


if __name__ == "__main__":
    check_r8_16pt_min_var()
    print()
    check_exact_witnesses()
    print()
    check_exact_rational_var_c()
    check_z8_finite_rate_parity()
