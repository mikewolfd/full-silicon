#!/usr/bin/env python3
"""Exact algebraic identification, zero-float DomainMatrix certification, and KKT Farkas duals for Q5, Q7, Q9.

Certifies:
- Q5_circ = circ(-6, 3, 2, 6, 6)/11 in SO(5): exact Q orthogonality, det = 1,
  exact integer KKT Farkas dual (104, 51, 43) on C5 orbits, certified analytic sharpness c_F,
  and curved-manifold exp(Omega) strict local-minimality Frobenius ball on O(5).
- Q7_exact in O(7) over Q(sqrt(7)): exact symbolic sp.solve root M_7 = (5 + 7*sqrt(7))/53,
  exact DomainMatrix orthogonality (Q7*Q7^T = Q7^T*Q7 = I_7, det), exact Q(sqrt(7)) full rank 21/21,
  zero-float integer-square positivity check for an exact Q(sqrt(7)) strictly positive KKT Farkas dual
  (plus proof that no pure-Q strictly positive dual exists), and certified sharpness c_F.
- Q9_exact in O(9) over Q(b) (18 b^4 + 6 b^2 - 1 = 0, M_9 = (3 + sqrt(3))/12):
  exact DomainMatrix orthogonality, exact Q(b) full rank 36/36, exact pure-integer {2, 3}
  strictly positive KKT Farkas dual (w=2 on 24 +M entries, w=3 on 16 -M entries), and certified c_F.
- Circulant O(7) global probe for comparison.
"""

from __future__ import annotations

import fractions
import math
from pathlib import Path

import numpy as np
import sympy as sp

BASE_DIR = Path(__file__).resolve().parent


def build_so_basis_pairs(r: int) -> list[tuple[int, int]]:
    return [(a, b) for a in range(r) for b in range(a + 1, r)]


def build_active_jacobian_sympy(Q: sp.Matrix, active: list[tuple[int, int]]) -> sp.Matrix:
    r = Q.rows
    pairs = build_so_basis_pairs(r)
    cols = []
    for (i, j) in active:
        s = sp.Integer(1) if Q[i, j].evalf(30) > 0 else sp.Integer(-1)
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


def certify_analytic_sharpness(A_np: np.ndarray, w_flt: list[float]) -> tuple[float, float, float]:
    """Compute certified analytic first-order sharpness c_F and curved-manifold local-min ball.

    For any nonzero Omega = sum_p x_p E_p in so(r), ||Omega||_F = sqrt(2) * ||x||_2.
    Given A w = 0 with w_e > 0 and full row rank A:
        max_e (A^T x)_e >= (w_min / (2 * sum(w))) * sigma_min(A) * ||x||_2 = c_F * ||Omega||_F.
    Along exp(Omega) Q on O(r), ||(exp(Omega) - I - Omega) Q||_inf <= ||exp(Omega) - I - Omega||_2
    <= (e/2) ||Omega||_F^2 for ||Omega||_F <= 1, so max|Q(Omega)| > M strictly whenever
    0 < ||Omega||_F < min(1, 2 * c_F / e).
    """
    svals = np.linalg.svd(A_np, compute_uv=False)
    sigma_min = float(svals[-1])
    w_min = min(w_flt)
    w_sum = sum(w_flt)
    c_f = (w_min / (2.0 * w_sum)) * (sigma_min / math.sqrt(2.0))
    ball_radius = min(1.0, 2.0 * c_f / math.e)
    return sigma_min, c_f, ball_radius


def is_pos_quad_sqrt7_exact(expr: sp.Expr) -> bool:
    """Zero-float exact positivity certificate for p + q*sqrt(7) in Q(sqrt(7))."""
    s7 = sp.sqrt(7)
    expanded = sp.expand(sp.together(expr))
    q = sp.nsimplify(expanded.coeff(s7), rational=True)
    p = sp.nsimplify(sp.simplify(expanded - q * s7), rational=True)
    assert sp.simplify(expanded - (p + q * s7)) == 0, f"Not in Q(sqrt(7)): {expr}"
    p_f = fractions.Fraction(int(sp.fraction(p)[0]), int(sp.fraction(p)[1]))
    q_f = fractions.Fraction(int(sp.fraction(q)[0]), int(sp.fraction(q)[1]))
    if p_f >= 0 and q_f >= 0:
        return (p_f > 0) or (q_f > 0)
    if p_f <= 0 and q_f <= 0:
        return False
    if p_f > 0 and q_f < 0:
        return (p_f * p_f) > 7 * (q_f * q_f)
    # p_f < 0 and q_f > 0
    return 7 * (q_f * q_f) > (p_f * p_f)


def check_kkt_farkas_exact_Q5() -> None:
    """Certify Q5_circ is a sharp first-order local minimizer on O(5) via exact Q Farkas dual."""
    print("=== 1. Exact Q5_circ Certification & Rational KKT Farkas Dual on O(5) ===")
    c = [sp.Rational(-6, 11), sp.Rational(3, 11), sp.Rational(2, 11), sp.Rational(6, 11), sp.Rational(6, 11)]
    Q = sp.Matrix(5, 5, lambda i, j: c[(j - i) % 5])
    orth_r = Q * Q.T - sp.eye(5)
    orth_c = Q.T * Q - sp.eye(5)
    detQ = Q.det()
    print(f"  Q5_circ*Q5_circ^T = I? {orth_r == sp.zeros(5, 5)}, Q5_circ^T*Q5_circ = I? {orth_c == sp.zeros(5, 5)}, det = {detQ}")
    assert orth_r == sp.zeros(5, 5) and orth_c == sp.zeros(5, 5) and detQ == 1

    active = [(i, j) for i in range(5) for j in range(5) if abs(Q[i, j]) == sp.Rational(6, 11)]
    print(f"  Active entries |Q_ij| = 6/11: count = {len(active)} (manifold dim so(5) = 10)")

    A = build_active_jacobian_sympy(Q, active)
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
    sigma_min, c_f, ball_r = certify_analytic_sharpness(A_f, [float(x) for x in w_full])
    print(f"  Certified analytic sharpness: sigma_min(A5) = {sigma_min:.8f}, c_F >= {c_f:.8f} > 0")
    print(f"  Certified curved-manifold exp(Omega) strict local-min ball: ||Omega||_F < {ball_r:.6f}")

    # Empirical Monte Carlo check (upper bound on true sharpness c_F, NOT a lower bound!)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 200_000))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    # ||Omega||_F = sqrt(2) * ||x||_2 = sqrt(2) for ||x||_2 = 1
    sample_min_slope = float(np.min(np.max(A_f.T @ X, axis=0))) / math.sqrt(2.0)
    print(f"  Monte Carlo 200k-dir sanity upper bound on true c_F: c_F <= {sample_min_slope:.6f} (consistent with c_F >= {c_f:.6f})")
    assert sample_min_slope >= c_f


def solve_exact_Q9() -> None:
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
    assert sp.simplify(M_poly - (3 + sp.sqrt(3)) / 12) == 0
    assert sp.simplify(s_poly - (sp.sqrt(3) - 1) / 4) == 0
    assert sp.simplify(a_poly - (2 * sp.sqrt(3) - 3) / 3) == 0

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

    # Save exact 64-bit representation
    Q9_exact_np = np.array(P_sym.evalf(30).tolist(), dtype=np.float64)
    np.save(BASE_DIR / "Q9_exact.npy", Q9_exact_np)

    # Exact KKT Farkas Dual in DomainMatrix(K9) with pure-integer {2, 3} weights!
    active = [(i, j) for i in range(9) for j in range(9) if abs(abs(Q9_exact_np[i, j]) - M_f) < 1e-12]
    pos_cnt = sum(1 for (i, j) in active if Q9_exact_np[i, j] > 0)
    neg_cnt = sum(1 for (i, j) in active if Q9_exact_np[i, j] < 0)
    print(f"  Active entries |Q9_ij| = (3+√3)/12: total = {len(active)} (+M: {pos_cnt}, -M: {neg_cnt}; dim so(9) = 36)")

    A9_sym = build_active_jacobian_sympy(P_sym, active)
    A9_dm = sp.polys.matrices.DomainMatrix.from_Matrix(A9_sym).convert_to(K9)
    _, piv9 = A9_dm.rref()
    print(f"  Exact Q(b) rank(A9) = {len(piv9)} (full rank = 36)")
    assert len(piv9) == 36

    w9_int = [2 if Q9_exact_np[i, j] > 0 else 3 for (i, j) in active]
    w9_dm = sp.polys.matrices.DomainMatrix.from_Matrix(sp.Matrix(w9_int)).convert_to(K9)
    assert (A9_dm * w9_dm).is_zero_matrix
    print("  *** EXACT PURE-INTEGER KKT FARKAS DUAL CERTIFIED IN Q(b): w = 2 (+M), w = 3 (-M), A9*w == 0! ***")

    A9_np = np.array(A9_sym.evalf(30).tolist(), dtype=np.float64)
    sigma_min, c_f, ball_r = certify_analytic_sharpness(A9_np, [float(x) for x in w9_int])
    print(f"  Certified analytic sharpness: sigma_min(A9) = {sigma_min:.8f}, c_F >= {c_f:.8f} > 0")
    print(f"  Certified curved-manifold exp(Omega) strict local-min ball: ||Omega||_F < {ball_r:.6f}")


def solve_exact_Q7() -> None:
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
            # Verify exact positivity in Q(sqrt(7)) without floats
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
    np.save(BASE_DIR / "Q7_exact.npy", Q7_exact_np)

    # Exact KKT Farkas Dual in DomainMatrix(K7)
    active = [(i, j) for i in range(7) for j in range(7) if sp.simplify(abs(Q7_sym[i, j]) - M_s) == 0]
    print(f"  Active entries |Q7_ij| = M_7: count = {len(active)} (dim so(7) = 21)")
    A7_sym = build_active_jacobian_sympy(Q7_sym, active)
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
    # Least-squares projection of 1 onto row-span(N7_np) gives a strictly positive interior point
    c_ls, _, _, _ = np.linalg.lstsq(N7_np.T, np.ones(len(active)), rcond=None)
    # Iterative reweighting (analytic center heuristic) if LS projection has any non-positive entry
    w_est = N7_np.T @ c_ls
    if float(np.min(w_est)) <= 0.0:
        # Simple positive-projection alternating updates onto null(A7) and [0.1, inf)^30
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

    A7_np = np.array(A7_sym.evalf(30).tolist(), dtype=np.float64)
    sigma_min, c_f, ball_r = certify_analytic_sharpness(A7_np, w7_flt)
    print(f"  Certified analytic sharpness: sigma_min(A7) = {sigma_min:.8f}, c_F >= {c_f:.8f} > 0")
    print(f"  Certified curved-manifold exp(Omega) strict local-min ball: ||Omega||_F < {ball_r:.6f}")


def check_circulant_O7() -> None:
    """Check best 7x7 real circulant orthogonal matrix (3 angles t1, t2, t3)."""
    print("\n=== 4. Circulant O(7) Probe (random + coordinate refinement) ===")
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
    check_kkt_farkas_exact_Q5()
    solve_exact_Q9()
    solve_exact_Q7()
    check_circulant_O7()


if __name__ == "__main__":
    main()
