#!/usr/bin/env python3
"""Exact algebraic identification, DomainMatrix certification, KKT Farkas duals,
and outward-rounded interval sharpness certificates for Q5, Q7, and Q9.

Verification tiers:
- Tier 1 (exact zero-float symbolic DomainMatrix + integer-square checks):
  * Q5_circ = circ(-6, 3, 2, 6, 6)/11 in SO(5): exact QQ orthogonality, det = 1,
    exact inactive strictness (|Q_ij| < 6/11), full rank 10/10, exact integer KKT
    Farkas dual (104, 51, 43) on C5 orbits.
  * Q7_exact in SO(7) over Q(sqrt(7)): exact sp.solve root M_7 = (5 + 7*sqrt(7))/53,
    exact DomainMatrix orthogonality, det = 1, exact integer-square inactive strictness
    (0 < a, b, c, d < M_7), full rank 21/21, zero-float integer-square positivity check
    for an exact Q(sqrt(7)) strictly positive KKT Farkas dual (plus exact proof that no
    pure-Q strictly positive dual exists).
  * Q9_exact in SO(9) over Q(b) (18 b^4 + 6 b^2 - 1 = 0, M_9 = (3 + sqrt(3))/12):
    exact DomainMatrix orthogonality, det = 1, exact integer-square inactive strictness
    (0 < a < s < b < M_9), full rank 36/36, exact pure-integer {2, 3} strictly positive
    KKT Farkas dual (w = 2 on 24 +M entries, w = 3 on 16 -M entries).
  Note: Q7_dr.npy and Q9_dr.npy are loaded strictly as discrete sign/magnitude pattern
  seeds before exact symbolic snapping; all orthogonality and KKT assertions are proved
  on the exact symbolic matrices in DomainMatrix(K7) / DomainMatrix(K9).
- Tier 2 (50-dps mpmath.iv outward-rounded Cholesky-preconditioned Gershgorin certificate):
  * Rigorous lower bounds on sigma_min(A), first-order sharpness c_F, and curved-manifold
    exp(Omega) strict local-minimality Frobenius ball radius on O(r).
- Read-only by default: checks on-disk Q7_exact.npy / Q9_exact.npy against the exact
  symbolic matrices without mutating tracked files (pass --write-exact-npy to regenerate).
- Section 4 is an informal numerical circulant O(7) probe for comparison only.
"""

from __future__ import annotations

import argparse
import fractions
import math
from pathlib import Path

import mpmath
import numpy as np
import sympy as sp

BASE_DIR = Path(__file__).resolve().parent


def build_so_basis_pairs(r: int) -> list[tuple[int, int]]:
    return [(a, b) for a in range(r) for b in range(a + 1, r)]


def build_active_jacobian_sympy(
    Q: sp.Matrix,
    active: list[tuple[int, int]],
    active_signs: list[sp.Integer],
) -> sp.Matrix:
    """Build exact symbolic active Jacobian A (dim so(r) x |active|) using exact signs."""
    assert len(active) == len(active_signs)
    r = Q.rows
    pairs = build_so_basis_pairs(r)
    cols = []
    for (i, j), s in zip(active, active_signs):
        assert s in (sp.Integer(1), sp.Integer(-1))
        col = []
        for (a, b) in pairs:
            val = sp.Integer(0)
            if i == a:
                val += Q[b, j]
            if i == b:
                val -= Q[a, j]
            col.append(s * val)
        cols.append(col)
    return sp.Matrix(cols).T


def _frac_to_iv(fr: fractions.Fraction) -> mpmath.iv.mpf:
    return mpmath.iv.mpf(fr.numerator) / mpmath.iv.mpf(fr.denominator)


def _float_to_exact_iv(x: float) -> mpmath.iv.mpf:
    return _frac_to_iv(fractions.Fraction(float(x)))


def _sym_qq_to_iv(expr: sp.Expr) -> mpmath.iv.mpf:
    num, den = sp.fraction(sp.together(expr))
    return mpmath.iv.mpf(int(num)) / mpmath.iv.mpf(int(den))


def _sym_sqrt7_to_iv(expr: sp.Expr, s7_iv: mpmath.iv.mpf) -> mpmath.iv.mpf:
    s7 = sp.sqrt(7)
    expanded = sp.expand(sp.together(expr))
    q = sp.together(expanded.coeff(s7))
    p = sp.together(sp.expand(expanded - q * s7))
    assert sp.expand(expanded - (p + q * s7)) == 0, f"Not in Q(sqrt(7)): {expr}"
    return _sym_qq_to_iv(p) + _sym_qq_to_iv(q) * s7_iv


def _domain_k9_to_iv(dm: sp.polys.matrices.DomainMatrix, b_iv: mpmath.iv.mpf) -> list[list[mpmath.iv.mpf]]:
    """Convert an exact DomainMatrix over K9 = Q(b) to 50-dps mpmath.iv enclosures."""
    rows, cols = dm.shape
    out: list[list[mpmath.iv.mpf]] = []
    for i in range(rows):
        row_iv: list[mpmath.iv.mpf] = []
        for j in range(cols):
            elem = dm[i, j].element
            # elem.rep is descending-power list [c_d, ..., c_0] in QQ
            acc = mpmath.iv.mpf(0)
            for coeff in elem.rep:
                c_iv = mpmath.iv.mpf(int(coeff.numerator)) / mpmath.iv.mpf(int(coeff.denominator))
                acc = acc * b_iv + c_iv
            row_iv.append(acc)
        out.append(row_iv)
    return out


def certify_analytic_sharpness_iv(
    A_iv: list[list[mpmath.iv.mpf]],
    w_iv: list[mpmath.iv.mpf],
    A_np: np.ndarray,
) -> tuple[float, float, float, float]:
    """Rigorous 50-dps mpmath.iv lower bound on sigma_min(A), c_F, and curved-manifold ball.

    For any nonzero Omega = sum_p x_p E_p in so(r), ||Omega||_F = sqrt(2) * ||x||_2.
    Given A w = 0 with w_e > 0 and full row rank A:
        max_e (A^T x)_e >= (w_min / (2 * sum(w))) * sigma_min(A) * ||x||_2 = c_F * ||Omega||_F.
    Along exp(Omega) Q on O(r), ||(exp(Omega) - I - Omega) Q||_inf <= ||exp(Omega) - I - Omega||_2
    <= (e/2) ||Omega||_F^2 for ||Omega||_F <= 1, so max|Q(Omega)| > M strictly whenever
    0 < ||Omega||_F < min(1, 2 * c_F / e).

    Certification of sigma_min(A) > sqrt(lam_lb):
      1. Propose lam_lb < sigma_min(A_np)^2 and float64 Cholesky inverse R ≈ L^{-1} (untrusted).
      2. Compute G_iv = A_iv * A_iv^T - lam_lb * I and M_iv = R_iv * G_iv * R_iv^T in 50-dps iv.
      3. Verify strict Gershgorin diagonal dominance of symmetric M_iv:
         min_i (M_iv[i,i] - sum_{j != i} |M_iv[i,j]|).a > 0.
      4. Then M = R G R^T is strictly positive definite, which simultaneously proves R is
         nonsingular and G = A A^T - lam_lb I > 0, hence sigma_min(A) > sqrt(lam_lb).
    """
    d = len(A_iv)
    m = len(A_iv[0])
    assert len(w_iv) == m and A_np.shape == (d, m)

    # Untrusted float64 proposal for preconditioner R and rational lower-bound target lam_lb
    svals = np.linalg.svd(A_np, compute_uv=False)
    sigma_est = float(svals[-1])
    lam_est = sigma_est * sigma_est
    lam_num = int(math.floor(0.999 * lam_est * 1_000_000))
    assert lam_num > 0, f"Estimated lambda_min too small: {lam_est}"
    lam_lb = fractions.Fraction(lam_num, 1_000_000)

    G_f = A_np @ A_np.T - float(lam_lb) * np.eye(d)
    L_f = np.linalg.cholesky(G_f)
    R_f = np.linalg.inv(L_f)

    # Rigorous outward-rounded interval verification
    lam_iv = _frac_to_iv(lam_lb)
    R_iv = [[_float_to_exact_iv(R_f[i, j]) for j in range(d)] for i in range(d)]

    # G_iv = A_iv * A_iv^T - lam_iv * I (symmetric)
    G_iv = [[mpmath.iv.mpf(0) for _ in range(d)] for _ in range(d)]
    for i in range(d):
        Ai = A_iv[i]
        for j in range(i, d):
            Aj = A_iv[j]
            s = mpmath.iv.mpf(0)
            for k in range(m):
                s += Ai[k] * Aj[k]
            if i == j:
                s -= lam_iv
            G_iv[i][j] = s
            G_iv[j][i] = s

    # T_iv = R_iv * G_iv
    T_iv = [[mpmath.iv.mpf(0) for _ in range(d)] for _ in range(d)]
    for i in range(d):
        Ri = R_iv[i]
        for j in range(d):
            s = mpmath.iv.mpf(0)
            for k in range(d):
                s += Ri[k] * G_iv[k][j]
            T_iv[i][j] = s

    # M_iv = T_iv * R_iv^T (symmetric) and Gershgorin lower bound
    min_gersh_lb = mpmath.mpf("inf")
    for i in range(d):
        Ti = T_iv[i]
        diag_iv = mpmath.iv.mpf(0)
        off_iv = mpmath.iv.mpf(0)
        for j in range(d):
            Rj = R_iv[j]
            s = mpmath.iv.mpf(0)
            for k in range(d):
                s += Ti[k] * Rj[k]
            if i == j:
                diag_iv = s
            else:
                off_iv += abs(s)
        margin_iv = diag_iv - off_iv
        assert margin_iv.a > 0, f"Gershgorin SPD certificate failed at row {i}: margin={margin_iv}"
        if margin_iv.a < min_gersh_lb:
            min_gersh_lb = margin_iv.a

    sigma_lb_iv = mpmath.iv.sqrt(lam_iv)
    w_min_lb = min(wi.a for wi in w_iv)
    assert w_min_lb > 0
    w_sum_iv = mpmath.iv.mpf(0)
    for wi in w_iv:
        w_sum_iv += wi

    c_f_iv = (mpmath.iv.mpf(w_min_lb) / (mpmath.iv.mpf(2) * w_sum_iv)) * (
        sigma_lb_iv / mpmath.iv.sqrt(2)
    )
    ball_iv = (mpmath.iv.mpf(2) * c_f_iv) / mpmath.iv.exp(1)

    # Floor displayed scalars strictly below verified interval lower bounds
    sigma_lb = math.floor(float(sigma_lb_iv.a) * 1e8) / 1e8
    c_f_lb = math.floor(float(c_f_iv.a) * 1e8) / 1e8
    ball_lb = min(1.0, math.floor(float(ball_iv.a) * 1e6) / 1e6)
    assert mpmath.iv.mpf(sigma_lb) <= sigma_lb_iv.a
    assert mpmath.iv.mpf(c_f_lb) <= c_f_iv.a
    assert mpmath.iv.mpf(ball_lb) <= ball_iv.a
    return sigma_lb, c_f_lb, ball_lb, float(min_gersh_lb)


def is_pos_quad_sqrt_exact(expr: sp.Expr, rad: int) -> bool:
    """Zero-float exact positivity certificate for p + q*sqrt(rad) in Q(sqrt(rad))."""
    sr = sp.sqrt(rad)
    expanded = sp.expand(sp.together(expr))
    q = sp.together(expanded.coeff(sr))
    p = sp.together(sp.expand(expanded - q * sr))
    assert sp.expand(expanded - (p + q * sr)) == 0, f"Not in Q(sqrt({rad})): {expr}"
    p_num, p_den = sp.fraction(p)
    q_num, q_den = sp.fraction(q)
    p_f = fractions.Fraction(int(p_num), int(p_den))
    q_f = fractions.Fraction(int(q_num), int(q_den))
    if p_f >= 0 and q_f >= 0:
        return (p_f > 0) or (q_f > 0)
    if p_f <= 0 and q_f <= 0:
        return False
    if p_f > 0 and q_f < 0:
        return (p_f * p_f) > rad * (q_f * q_f)
    # p_f < 0 and q_f > 0
    return rad * (q_f * q_f) > (p_f * p_f)


def is_pos_quad_sqrt7_exact(expr: sp.Expr) -> bool:
    """Zero-float exact positivity certificate for p + q*sqrt(7) in Q(sqrt(7))."""
    return is_pos_quad_sqrt_exact(expr, 7)


def verify_or_write_exact_npy(path: Path, computed: np.ndarray, write: bool) -> None:
    """Verify existing tracked .npy artifact read-only, or write if explicitly requested."""
    if write:
        np.save(path, computed)
        print(f"  [WRITE] Saved {path.name} ({computed.shape})")
        return
    assert path.is_file(), f"Missing tracked artifact {path.name}; re-run with --write-exact-npy"
    on_disk = np.load(path)
    assert on_disk.shape == computed.shape and on_disk.dtype == computed.dtype, (
        f"{path.name} shape/dtype mismatch: on_disk=({on_disk.shape}, {on_disk.dtype}) "
        f"vs computed=({computed.shape}, {computed.dtype})"
    )
    max_diff = float(np.max(np.abs(on_disk - computed)))
    assert max_diff <= 1e-15, f"{path.name} drift vs exact symbolic matrix: max_diff={max_diff:.3e}"
    print(f"  [READ-ONLY CHECK] On-disk {path.name} matches exact matrix (max_diff = {max_diff:.3e})")


def check_kkt_farkas_exact_Q5() -> None:
    """Certify Q5_circ is a sharp first-order local minimizer on O(5) via exact Q Farkas dual."""
    print("=== 1. Exact Q5_circ Certification & Rational KKT Farkas Dual on O(5) ===")
    M5 = sp.Rational(6, 11)
    c = [sp.Rational(-6, 11), sp.Rational(3, 11), sp.Rational(2, 11), sp.Rational(6, 11), sp.Rational(6, 11)]
    Q = sp.Matrix(5, 5, lambda i, j: c[(j - i) % 5])
    orth_r = Q * Q.T - sp.eye(5)
    orth_c = Q.T * Q - sp.eye(5)
    detQ = Q.det()
    print(f"  Q5_circ*Q5_circ^T = I? {orth_r == sp.zeros(5, 5)}, Q5_circ^T*Q5_circ = I? {orth_c == sp.zeros(5, 5)}, det = {detQ}")
    assert orth_r == sp.zeros(5, 5) and orth_c == sp.zeros(5, 5) and detQ == 1

    active = [(i, j) for i in range(5) for j in range(5) if abs(Q[i, j]) == M5]
    for i in range(5):
        for j in range(5):
            if (i, j) not in active:
                assert abs(Q[i, j]) < M5
    active_signs = [sp.Integer(1) if Q[i, j] == M5 else sp.Integer(-1) for (i, j) in active]
    print(f"  Active entries |Q_ij| = 6/11: count = {len(active)} (manifold dim so(5) = 10; inactive strictly < 6/11)")

    A = build_active_jacobian_sympy(Q, active, active_signs)
    A_dm = sp.polys.matrices.DomainMatrix.from_Matrix(A).convert_to(sp.QQ)
    _, piv5 = A_dm.rref()
    print(f"  Exact Q-rank of active gradients A (10 x 15): {len(piv5)} (full rank = 10)")
    assert len(piv5) == 10

    w0, w3, w4 = sp.symbols("w0 w3 w4")
    w_vec = [w0 if (j - i) % 5 == 0 else (w3 if (j - i) % 5 == 3 else w4) for (i, j) in active]
    sol = sp.solve(list(A * sp.Matrix(w_vec)), [w0, w3, w4])
    print(f"  Cyclic-symmetric KKT dual weights (w0, w3, w4): {sol}")
    subs_sol = {w0: sol[w0].subs(w4, 1), w3: sol[w3].subs(w4, 1), w4: sp.Integer(1)}
    lcm_d = sp.ilcm(*[sp.fraction(v)[1] for v in subs_sol.values()])
    w_int = {k: int(v * lcm_d) for k, v in subs_sol.items()}
    print(f"  Integer KKT dual weights (w0, w3, w4) = {w_int}")

    w_full = sp.Matrix([w_int[w0] if (j - i) % 5 == 0 else (w_int[w3] if (j - i) % 5 == 3 else w_int[w4]) for (i, j) in active])
    w_dm = sp.polys.matrices.DomainMatrix.from_Matrix(w_full).convert_to(sp.QQ)
    assert (A_dm * w_dm).is_zero_matrix and all(int(x) > 0 for x in w_full)
    print("  *** CERTIFIED: Q5_circ IS A SHARP STRICT LOCAL MINIMIZER ON O(5) (exact QQ DomainMatrix)! ***")

    A_f = np.array(A.tolist(), dtype=np.float64)
    A5_iv = [[_sym_qq_to_iv(A[r_i, c_i]) for c_i in range(A.cols)] for r_i in range(A.rows)]
    w5_iv = [mpmath.iv.mpf(int(x)) for x in w_full]
    sigma_lb, c_f_lb, ball_lb, gersh = certify_analytic_sharpness_iv(A5_iv, w5_iv, A_f)
    print(f"  Certified 50-dps iv sharpness: sigma_min(A5) >= {sigma_lb:.8f} (Gershgorin margin {gersh:.4f}), c_F >= {c_f_lb:.8f} > 0")
    print(f"  Certified 50-dps iv curved-manifold exp(Omega) strict local-min ball: ||Omega||_F < {ball_lb:.6f}")

    # Empirical Monte Carlo check (upper bound on true sharpness c_F, NOT a lower bound!)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 200_000))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    sample_min_slope = float(np.min(np.max(A_f.T @ X, axis=0))) / math.sqrt(2.0)
    print(f"  Monte Carlo 200k-dir sanity upper bound on true c_F: c_F <= {sample_min_slope:.6f} (consistent with c_F >= {c_f_lb:.6f})")
    assert sample_min_slope >= c_f_lb


def solve_exact_Q9(write_exact_npy: bool = False) -> None:
    """Certify exact symbolic O(9) matrix (max = (3 + sqrt(3))/12) and pure-integer {2, 3} KKT dual."""
    print("\n=== 2. Exact Symbolic O(9) Construction & Pure-Integer {2, 3} KKT Dual ===")
    Q9 = np.load(BASE_DIR / "Q9_dr.npy")
    r_idx = int(np.argmin(np.max(np.abs(Q9), axis=1)))
    c_idx = int(np.argmin(np.max(np.abs(Q9), axis=0)))
    r_perm = [r_idx] + [i for i in range(9) if i != r_idx]
    c_perm = [c_idx] + [j for j in range(9) if j != c_idx]
    P = Q9[np.ix_(r_perm, c_perm)].copy()
    if P[0, 0] < 0:
        P[0, :] *= -1
    for i in range(1, 9):
        if P[i, 0] < 0:
            P[i, :] *= -1
    for j in range(1, 9):
        if P[0, j] < 0:
            P[:, j] *= -1

    # Represent strictly in Q(b) where 18 b^4 + 6 b^2 - 1 = 0, sqrt(3) = 6 b^2 + 1!
    b_val = sp.sqrt((sp.sqrt(3) - 1) / 6)
    K9 = sp.QQ.algebraic_field(b_val)
    M_poly = sp.Rational(1, 3) + sp.Rational(1, 2) * b_val**2   # (3 + sqrt(3))/12
    s_poly = sp.Rational(3, 2) * b_val**2                       # (sqrt(3) - 1)/4
    a_poly = 4 * b_val**2 - sp.Rational(1, 3)                   # (2*sqrt(3) - 3)/3
    M_rad = (3 + sp.sqrt(3)) / 12
    s_rad = (sp.sqrt(3) - 1) / 4
    a_rad = (2 * sp.sqrt(3) - 3) / 3
    b_sq_rad = (sp.sqrt(3) - 1) / 6
    assert sp.simplify(M_poly - M_rad) == 0
    assert sp.simplify(s_poly - s_rad) == 0
    assert sp.simplify(a_poly - a_rad) == 0
    assert sp.simplify(b_val**2 - b_sq_rad) == 0

    # Zero-float exact integer-square proof of strict ordering: 0 < a < s < b < M
    assert is_pos_quad_sqrt_exact(a_rad, 3)
    assert is_pos_quad_sqrt_exact(s_rad - a_rad, 3)
    assert is_pos_quad_sqrt_exact(b_sq_rad - s_rad**2, 3)
    assert is_pos_quad_sqrt_exact(M_rad**2 - b_sq_rad, 3)
    assert is_pos_quad_sqrt_exact(M_rad, 3)

    B = P[1:, 1:]
    M_f, s_f = float(M_poly.evalf(30)), float(s_poly.evalf(30))
    B_sym = sp.zeros(8, 8)
    max_snap_err = 0.0
    for i in range(8):
        for j in range(8):
            v = B[i, j]
            cands = [(M_f, M_poly), (-M_f, -M_poly), (s_f, s_poly), (-s_f, -s_poly)]
            best_f, best_s = min(cands, key=lambda pair: abs(v - pair[0]))
            max_snap_err = max(max_snap_err, abs(v - best_f))
            B_sym[i, j] = best_s
    print(f"  Max snap error of 8x8 interior block to {{±(3+√3)/12, ±(√3-1)/4}}: {max_snap_err:.3e}")

    P_sym = sp.zeros(9, 9)
    for k in range(1, 9):
        P_sym[0, k] = b_val
        P_sym[k, 0] = b_val
    for i in range(8):
        for j in range(8):
            P_sym[i + 1, j + 1] = B_sym[i, j]

    verified = False
    for sgn in (1, -1):
        P_sym[0, 0] = sgn * a_poly
        P_dm = sp.polys.matrices.DomainMatrix.from_Matrix(P_sym).convert_to(K9)
        I9_dm = sp.polys.matrices.DomainMatrix.eye(9, K9)
        if (P_dm * P_dm.transpose() - I9_dm).is_zero_matrix and (P_dm.transpose() * P_dm - I9_dm).is_zero_matrix:
            det9 = sp.simplify(P_sym.det())
            print(f"  *** EXACT Q(b) DomainMatrix Q9*Q9^T = Q9^T*Q9 = I_9 VERIFIED (det = {det9})! ***")
            print(f"  max|Q9_ij| = (3 + √3)/12 = {M_f:.15f} (vs Q3⊗Q3 = 4/9 = {4/9:.15f}, -{(1 - M_f/(4/9))*100:.2f}%)")
            verified = True
            break
    assert verified, "Exact Q9 orthogonality verification failed"

    # Verify (read-only) or optionally export exact 64-bit representation
    Q9_exact_np = np.array(P_sym.evalf(30).tolist(), dtype=np.float64)
    verify_or_write_exact_npy(BASE_DIR / "Q9_exact.npy", Q9_exact_np, write=write_exact_npy)

    # Exact symbolic active-set & inactive-strictness partition in K9 (zero float!)
    inactive_allowed = {a_poly, -a_poly, s_poly, -s_poly, b_val, -b_val}
    active: list[tuple[int, int]] = []
    active_signs: list[sp.Integer] = []
    for i in range(9):
        for j in range(9):
            entry = P_sym[i, j]
            if entry == M_poly:
                active.append((i, j))
                active_signs.append(sp.Integer(1))
            elif entry == -M_poly:
                active.append((i, j))
                active_signs.append(sp.Integer(-1))
            else:
                assert entry in inactive_allowed, f"Unexpected Q9 entry at ({i},{j}): {entry}"
    pos_cnt = sum(1 for s in active_signs if s == 1)
    neg_cnt = sum(1 for s in active_signs if s == -1)
    print(f"  Active entries |Q9_ij| = (3+√3)/12: total = {len(active)} (+M: {pos_cnt}, -M: {neg_cnt}; dim so(9) = 36; inactive strictly < M_9)")

    A9_sym = build_active_jacobian_sympy(P_sym, active, active_signs)
    A9_dm = sp.polys.matrices.DomainMatrix.from_Matrix(A9_sym).convert_to(K9)
    _, piv9 = A9_dm.rref()
    print(f"  Exact Q(b) rank(A9) = {len(piv9)} (full rank = 36)")
    assert len(piv9) == 36

    w9_int = [2 if s == 1 else 3 for s in active_signs]
    w9_dm = sp.polys.matrices.DomainMatrix.from_Matrix(sp.Matrix(w9_int)).convert_to(K9)
    assert (A9_dm * w9_dm).is_zero_matrix
    print("  *** EXACT PURE-INTEGER KKT FARKAS DUAL CERTIFIED IN Q(b): w = 2 (+M), w = 3 (-M), A9*w == 0! ***")

    b_iv = mpmath.iv.sqrt((mpmath.iv.sqrt(3) - 1) / 6)
    A9_iv = _domain_k9_to_iv(A9_dm, b_iv)
    w9_iv = [mpmath.iv.mpf(x) for x in w9_int]
    A9_np = np.array(A9_sym.evalf(30).tolist(), dtype=np.float64)
    sigma_lb, c_f_lb, ball_lb, gersh = certify_analytic_sharpness_iv(A9_iv, w9_iv, A9_np)
    print(f"  Certified 50-dps iv sharpness: sigma_min(A9) >= {sigma_lb:.8f} (Gershgorin margin {gersh:.4f}), c_F >= {c_f_lb:.8f} > 0")
    print(f"  Certified 50-dps iv curved-manifold exp(Omega) strict local-min ball: ||Omega||_F < {ball_lb:.6f}")


def solve_exact_Q7(write_exact_npy: bool = False) -> None:
    """Certify exact symbolic O(7) matrix over Q(sqrt(7)) and zero-float Q(sqrt(7)) KKT Farkas dual."""
    print("\n=== 3. Exact Symbolic O(7) over Q(sqrt(7)) & Zero-Float KKT Farkas Dual ===")
    Q7 = np.load(BASE_DIR / "Q7_dr.npy")
    a, b, c = sp.symbols("a b c", real=True)
    d = b + c
    M = a + b + c
    eq1 = 5 * M**2 + a**2 + b**2 - 1
    eq2 = 4 * M**2 + d**2 + c**2 + a**2 - 1
    eq3 = 3 * M**2 + 3 * d**2 + b**2 - 1

    # Exact symbolic solve (zero nsolve / zero nroots!)
    sols = sp.solve([eq1, eq2, eq3], [a, b, c], dict=True)
    pos_sols = []
    for s in sols:
        av, bv, cv = [sp.simplify(s[v]) for v in (a, b, c)]
        if av.is_real and bv.is_real and cv.is_real:
            if is_pos_quad_sqrt7_exact(av) and is_pos_quad_sqrt7_exact(bv) and is_pos_quad_sqrt7_exact(cv):
                pos_sols.append((av, bv, cv))
    assert len(pos_sols) == 1, f"Expected unique positive solution, found {len(pos_sols)}"
    a_s, b_s, c_s = pos_sols[0]
    d_s = sp.simplify(b_s + c_s)
    M_s = sp.simplify(a_s + d_s)

    s7 = sp.sqrt(7)
    assert sp.simplify(a_s - (-17 + 8 * s7) / 53) == 0
    assert sp.simplify(b_s - (13 - 3 * s7) / 53) == 0
    assert sp.simplify(c_s - (9 + 2 * s7) / 53) == 0
    assert sp.simplify(d_s - (22 - s7) / 53) == 0
    assert sp.simplify(M_s - (5 + 7 * s7) / 53) == 0
    # Zero-float exact inactive strictness: 0 < a_s, b_s, c_s, d_s < M_s
    for v_s in (a_s, b_s, c_s, d_s):
        assert is_pos_quad_sqrt7_exact(v_s) and is_pos_quad_sqrt7_exact(M_s - v_s)

    print("  Unique exact positive symbolic solution in Q(sqrt(7)):")
    print(f"    a = {a_s} = {float(a_s.evalf(25)):.15f}")
    print(f"    b = {b_s} = {float(b_s.evalf(25)):.15f}")
    print(f"    c = {c_s} = {float(c_s.evalf(25)):.15f}")
    print(f"    d = {d_s} = {float(d_s.evalf(25)):.15f}")
    print(f"    M = {M_s} = {float(M_s.evalf(25)):.15f}  (minimal poly: 53 M^2 - 10 M - 6 = 0)")

    sym_vals = [a_s, b_s, c_s, d_s, M_s]
    flt_vals = [float(v.evalf(30)) for v in sym_vals]

    Q7_sym = sp.zeros(7, 7)
    Q7_exact_np = np.zeros((7, 7), dtype=np.float64)
    snap_err = 0.0
    for i in range(7):
        for j in range(7):
            v = Q7[i, j]
            sgn = 1 if v >= 0 else -1
            idx = min(range(5), key=lambda k: abs(abs(v) - flt_vals[k]))
            snap_err = max(snap_err, abs(abs(v) - flt_vals[idx]))
            Q7_sym[i, j] = sgn * sym_vals[idx]
            Q7_exact_np[i, j] = sgn * flt_vals[idx]

    K7 = sp.QQ.algebraic_field(s7)
    Q7_dm = sp.polys.matrices.DomainMatrix.from_Matrix(Q7_sym).convert_to(K7)
    I7_dm = sp.polys.matrices.DomainMatrix.eye(7, K7)
    assert (Q7_dm * Q7_dm.transpose() - I7_dm).is_zero_matrix
    assert (Q7_dm.transpose() * Q7_dm - I7_dm).is_zero_matrix
    det7 = sp.simplify(Q7_sym.det())
    print(f"  Max snap err = {snap_err:.3e}; EXACT Q(sqrt(7)) Q7*Q7^T = Q7^T*Q7 = I_7 VERIFIED (det = {det7})!")
    verify_or_write_exact_npy(BASE_DIR / "Q7_exact.npy", Q7_exact_np, write=write_exact_npy)

    # Exact symbolic active-set & inactive-strictness partition in K7 (zero float!)
    inactive_allowed = {v for mag in (a_s, b_s, c_s, d_s) for v in (mag, -mag)}
    active: list[tuple[int, int]] = []
    active_signs: list[sp.Integer] = []
    for i in range(7):
        for j in range(7):
            entry = Q7_sym[i, j]
            if sp.expand(entry - M_s) == 0:
                active.append((i, j))
                active_signs.append(sp.Integer(1))
            elif sp.expand(entry + M_s) == 0:
                active.append((i, j))
                active_signs.append(sp.Integer(-1))
            else:
                assert any(sp.expand(entry - allow) == 0 for allow in inactive_allowed), (
                    f"Unexpected Q7 entry at ({i},{j}): {entry}"
                )
    print(f"  Active entries |Q7_ij| = M_7: count = {len(active)} (dim so(7) = 21; inactive strictly < M_7)")

    A7_sym = build_active_jacobian_sympy(Q7_sym, active, active_signs)
    A7_dm = sp.polys.matrices.DomainMatrix.from_Matrix(A7_sym).convert_to(K7)
    _, piv7 = A7_dm.rref()
    null7_dm = A7_dm.nullspace()
    print(f"  Exact Q(sqrt(7)) rank(A7) = {len(piv7)} (full rank = 21), nullspace dim = {null7_dm.shape[0]}")
    assert len(piv7) == 21

    # Check pure-Q nullspace obstruction (proving no pure-Q strictly positive dual exists)
    B0 = sp.zeros(21, len(active))
    B1 = sp.zeros(21, len(active))
    for r_i in range(21):
        for c_i in range(len(active)):
            expr = sp.expand(A7_sym[r_i, c_i])
            c1 = expr.coeff(s7)
            c0 = sp.simplify(expr - c1 * s7)
            B0[r_i, c_i] = c0
            B1[r_i, c_i] = c1
    B_stack = sp.Matrix.vstack(B0, B1)
    B_dm = sp.polys.matrices.DomainMatrix.from_Matrix(B_stack).convert_to(sp.QQ)
    null_q = B_dm.nullspace().to_Matrix()
    forced_zero = [j for j in range(len(active)) if all(null_q[i, j] == 0 for i in range(null_q.rows))]
    print(f"  Pure-Q stacked [B0; B1] nullspace dim = {null_q.rows}; identically zero active coords = {len(forced_zero)}/{len(active)} => NO pure-Q positive dual exists")
    assert len(forced_zero) > 0

    # Construct an exact strictly positive Q(sqrt(7)) dual vector from nullspace basis
    # Project uniform ones vector onto nullspace (then snap rational coefficients) -> zero-float verified!
    null7_M = null7_dm.to_Matrix()
    N7_np = np.array(null7_M.evalf(30).tolist(), dtype=np.float64)
    c_ls, _, _, _ = np.linalg.lstsq(N7_np.T, np.ones(len(active)), rcond=None)
    w_est = N7_np.T @ c_ls
    if float(np.min(w_est)) <= 0.0:
        w_cur = np.ones(len(active), dtype=np.float64)
        Q_null, _ = np.linalg.qr(N7_np.T)
        for _ in range(500):
            w_cur = Q_null @ (Q_null.T @ w_cur)
            if float(np.min(w_cur)) > 0.05:
                break
            w_cur = np.maximum(w_cur, 0.1)
        c_ls, _, _, _ = np.linalg.lstsq(N7_np.T, w_cur, rcond=None)

    w7_exact = None
    used_den = None
    for max_den in (10, 50, 200, 1000, 10000):
        c_rat = [fractions.Fraction(float(v)).limit_denominator(max_den) for v in c_ls]
        c_sp = sp.Matrix([sp.Rational(fr.numerator, fr.denominator) for fr in c_rat])
        cand = sp.Matrix([sp.simplify(x) for x in (null7_M.T * c_sp)])
        if all(is_pos_quad_sqrt7_exact(cand[idx]) for idx in range(len(active))):
            w7_dm = sp.polys.matrices.DomainMatrix.from_Matrix(cand).convert_to(K7)
            assert (A7_dm * w7_dm).is_zero_matrix
            w7_exact = cand
            used_den = max_den
            break
    assert w7_exact is not None, "Failed to certify strictly positive Q(sqrt(7)) KKT dual for Q7"

    w7_flt = [float(w7_exact[idx].evalf(30)) for idx in range(len(active))]
    print(f"  *** EXACT Q(sqrt(7)) STRICTLY POSITIVE KKT FARKAS DUAL CERTIFIED (max_den={used_den}, zero-float integer-square check)! ***")
    print(f"    min(w7) = {min(w7_flt):.8f} > 0, max(w7) = {max(w7_flt):.8f}, A7_dm * w7_dm == 0: True")

    s7_iv = mpmath.iv.sqrt(7)
    A7_iv = [[_sym_sqrt7_to_iv(A7_sym[r_i, c_i], s7_iv) for c_i in range(A7_sym.cols)] for r_i in range(A7_sym.rows)]
    w7_iv = [_sym_sqrt7_to_iv(w7_exact[idx], s7_iv) for idx in range(len(active))]
    A7_np = np.array(A7_sym.evalf(30).tolist(), dtype=np.float64)
    sigma_lb, c_f_lb, ball_lb, gersh = certify_analytic_sharpness_iv(A7_iv, w7_iv, A7_np)
    print(f"  Certified 50-dps iv sharpness: sigma_min(A7) >= {sigma_lb:.8f} (Gershgorin margin {gersh:.4f}), c_F >= {c_f_lb:.8f} > 0")
    print(f"  Certified 50-dps iv curved-manifold exp(Omega) strict local-min ball: ||Omega||_F < {ball_lb:.6f}")


def check_circulant_O7() -> None:
    """Informal numerical comparison probe for best 7x7 real circulant orthogonal matrix (3 angles t1, t2, t3)."""
    print("\n=== 4. Circulant O(7) Heuristic Probe (informal comparison, random + coordinate refinement) ===")
    rng = np.random.default_rng(777)
    ks = np.arange(7)
    t = rng.uniform(0.0, 2.0 * math.pi, size=(300_000, 3))
    ang1 = t[:, 0:1] + 2.0 * math.pi * ks[None, :] / 7.0
    ang2 = t[:, 1:2] + 4.0 * math.pi * ks[None, :] / 7.0
    ang3 = t[:, 2:3] + 6.0 * math.pi * ks[None, :] / 7.0
    C = (1.0 + 2.0 * np.cos(ang1) + 2.0 * np.cos(ang2) + 2.0 * np.cos(ang3)) / 7.0
    ms = np.max(np.abs(C), axis=1)
    idx = int(np.argmin(ms))
    t0 = t[idx].copy()
    best = float(ms[idx])
    span = 0.05
    for _ in range(25):
        cand = t0[None, :] + rng.uniform(-span, span, size=(2000, 3))
        a1 = cand[:, 0:1] + 2.0 * math.pi * ks[None, :] / 7.0
        a2 = cand[:, 1:2] + 4.0 * math.pi * ks[None, :] / 7.0
        a3 = cand[:, 2:3] + 6.0 * math.pi * ks[None, :] / 7.0
        Cc = (1.0 + 2.0 * np.cos(a1) + 2.0 * np.cos(a2) + 2.0 * np.cos(a3)) / 7.0
        msc = np.max(np.abs(Cc), axis=1)
        i2 = int(np.argmin(msc))
        if msc[i2] < best:
            best = float(msc[i2])
            t0 = cand[i2].copy()
        span *= 0.65
    c_best = (
        1.0
        + 2.0 * np.cos(t0[0] + 2.0 * math.pi * ks / 7.0)
        + 2.0 * np.cos(t0[1] + 4.0 * math.pi * ks / 7.0)
        + 2.0 * np.cos(t0[2] + 6.0 * math.pi * ks / 7.0)
    ) / 7.0
    print(f"  Best Circulant O(7): max|c_k| = {best:.12f} (vs full O(7) exact (5+7√7)/53 = {(5+7*math.sqrt(7))/53:.12f})")
    print(f"  c_best = {np.round(c_best, 8)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify exact algebraic O(5)/O(7)/O(9) flat orthogonal matrices.")
    parser.add_argument(
        "--write-exact-npy",
        action="store_true",
        help="Overwrite Q7_exact.npy and Q9_exact.npy (default is strictly read-only verification).",
    )
    args = parser.parse_args()
    mpmath.iv.dps = 50
    check_kkt_farkas_exact_Q5()
    solve_exact_Q9(write_exact_npy=args.write_exact_npy)
    solve_exact_Q7(write_exact_npy=args.write_exact_npy)
    check_circulant_O7()


if __name__ == "__main__":
    main()
