#!/usr/bin/env python3
"""
verify_bfbm_exact_q.py
======================
Pure-stdlib, zero-float exact-Q independent verifier for `lean4_bfbm_landmarks`:
  - `FlatOrthGlobalSpec.lean` / `FlatOrthGlobalProofs.lean` (fs-bfbm Item 6a)
  - `NestedLatticeRealSpec.lean` / `NestedLatticeRealProofs.lean` (fs-bfbm Item 6b)

Run with:
  python3 -S -B research/lean4-companions/lean4_bfbm_landmarks/verify_bfbm_exact_q.py

Guarantees:
  - Pure Python stdlib only (`ast`, `fractions`, `itertools`, `pathlib`, `sys`).
  - Zero `float` literals or float arithmetic anywhere (verified by AST self-audit).
  - Includes explicit negative controls that must be rejected.
"""

import ast
from fractions import Fraction
import itertools
from pathlib import Path
import sys


def audit_no_floats_or_third_party() -> None:
    """Self-audit AST: unconditionally zero float/complex literals or names, zero `/`, zero `pow`/`**=` or negative/non-const `**`, stdlib-only."""
    allowed_imports = {"ast", "fractions", "itertools", "pathlib", "sys"}
    forbidden_type_names = {"float", "complex"}
    forbidden_names = {"float", "complex", "pow"}
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ in forbidden_type_names:
            raise AssertionError(f"Forbidden numeric literal found: {node.value!r}")
        if isinstance(node, ast.Div):
            raise AssertionError("Forbidden true-division `/` operator (use Fraction or integer `//`)")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Pow):
            raise AssertionError(f"Forbidden augmented exponentiation `**=` at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not (
                isinstance(node.right, ast.Constant)
                and type(node.right.value) is int
                and node.right.value >= 0
            ):
                raise AssertionError(f"Forbidden non-constant or negative exponent `**` at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            raise AssertionError(f"Forbidden reference to `{node.id}` at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_imports:
                    raise AssertionError(f"Forbidden import: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            if node.module not in allowed_imports:
                raise AssertionError(f"Forbidden from-import: {node.module}")


# ---------------------------------------------------------------------------
# Part 1: Exact-Q verification for FlatOrthGlobal (Item 6a)
# ---------------------------------------------------------------------------

def q5_circ_entry(i: int, j: int) -> Fraction:
    r = (j + 5 - i) % 5
    if r == 0:
        return Fraction(-6, 11)
    if r == 1:
        return Fraction(3, 11)
    if r == 2:
        return Fraction(2, 11)
    return Fraction(6, 11)


def verify_flat_orth_o5() -> None:
    # 1. Q5_circ orthogonality and exact coherence 6/11
    Q = [[q5_circ_entry(i, j) for j in range(5)] for i in range(5)]
    for i in range(5):
        for k in range(5):
            rdot = sum(Q[i][j] * Q[k][j] for j in range(5))
            cdot = sum(Q[j][i] * Q[j][k] for j in range(5))
            expected = Fraction(1) if i == k else Fraction(0)
            assert rdot == expected, f"Row dot mismatch at ({i},{k}): {rdot}"
            assert cdot == expected, f"Col dot mismatch at ({i},{k}): {cdot}"
    max_abs = max(abs(Q[i][j]) for i in range(5) for j in range(5))
    assert max_abs == Fraction(6, 11), f"Unexpected max_abs: {max_abs}"

    # 2. (4, 1) sign-split exact sharpness witness: M^2 = 4/13 > (6/11)^2
    u = [-2, 0, 2, 2, 1]
    v = [2, 2, 0, 1, 2]
    assert sum(x * x for x in u) == 13
    assert sum(x * x for x in v) == 13
    assert sum(x * y for x, y in zip(u, v)) == 0
    assert u[0] * v[0] < 0 and all(u[j] * v[j] >= 0 for j in range(1, 5))
    assert Fraction(max(abs(x) for x in u) ** 2, 13) == Fraction(4, 13)
    assert Fraction(6, 11) ** 2 < Fraction(4, 13)

    # 3. Exact SOS identity for (4, 1) bound over exact Fraction grid in (5/12, 1]
    grid = [Fraction(k, 24) for k in range(11, 25)]
    for p in grid:
        for q in grid:
            lhs = 4 * p * q * (Fraction(5, 4) - p) * (Fraction(5, 4) - q) - (
                1 - (p * (Fraction(5, 4) - q) + q * (Fraction(5, 4) - p))
            ) ** 2
            rhs = (
                (1 - p) * (Fraction(3, 2) - 2 * (1 - p))
                + (1 - q) * (Fraction(3, 2) - 2 * (1 - q))
                + Fraction(7, 16) * (p - q) ** 2
            )
            assert lhs == rhs and rhs >= 0

    # 4. Exact integer classification of 5x5 Star matrices with row 0 = (-6, 3, 2, 6, 6)
    def star_row(i: int, p3: int, p2: int) -> list[int]:
        return [-6 if j == i else (3 if j == p3 else (2 if j == p2 else 6)) for j in range(5)]

    def dot_int(r1: list[int], r2: list[int]) -> int:
        return sum(a * b for a, b in zip(r1, r2))

    r0 = star_row(0, 1, 2)
    cands = []
    for i in range(1, 5):
        row_c = []
        for p3 in range(5):
            for p2 in range(5):
                if p3 != i and p2 != i and p3 != p2:
                    if dot_int(r0, star_row(i, p3, p2)) == 0:
                        row_c.append((p3, p2))
        assert len(row_c) == 2, f"Row {i} should have exactly 2 candidates, got {row_c}"
        cands.append(row_c)

    solutions = []
    for p1, p2, p3, p4 in itertools.product(*cands):
        rows = [r0, star_row(1, *p1), star_row(2, *p2), star_row(3, *p3), star_row(4, *p4)]
        if all(dot_int(rows[a], rows[b]) == 0 for a in range(5) for b in range(a + 1, 5)):
            solutions.append((p1, p2, p3, p4))
    assert solutions == [
        ((2, 3), (3, 4), (4, 0), (0, 1)),
        ((2, 4), (4, 3), (0, 1), (3, 0)),
    ], f"Unexpected uniqueness solutions: {solutions}"

    # 5. All-odd-r Stiefel integrality obstruction: k = 1 is unique in [1, 5000]
    integrable_k = []
    for k in range(1, 5001):
        val = 8 * k + 1
        m = 0
        # Pure-integer binary search isqrt
        lo, hi = 1, val
        while lo <= hi:
            mid = (lo + hi) // 2
            sq = mid * mid
            if sq == val:
                m = mid
                break
            if sq < val:
                lo = mid + 1
            else:
                hi = mid - 1
        if m * m == val:
            proj_trace = Fraction((m + 1) * (2 * k + 1), 2 * m)
            if proj_trace.denominator == 1:
                integrable_k.append((k, m, int(proj_trace)))
    assert integrable_k == [(1, 3, 2)], f"Unexpected odd-r Stiefel solutions: {integrable_k}"

    # 5b. Elementary k = 1 (O(3)) Stiefel attainment witness: Q3 = (3*I_3 - 2*J_3) / 3, M = 2/3
    Q3 = [[Fraction(1, 3) if i == j else Fraction(-2, 3) for j in range(3)] for i in range(3)]
    for i in range(3):
        for k in range(3):
            expected = Fraction(1) if i == k else Fraction(0)
            assert sum(Q3[i][j] * Q3[k][j] for j in range(3)) == expected
    assert max(abs(Q3[i][j]) for i in range(3) for j in range(3)) == Fraction(2, 3)

    # 6. Negative controls (must fail)
    # 6a. Perturbing Q5_circ breaks orthogonality
    Q_bad = [row[:] for row in Q]
    Q_bad[0][2] = Fraction(1, 11)
    assert sum(Q_bad[0][j] * Q_bad[0][j] for j in range(5)) != Fraction(1)
    # 6b. k=3 (O(7), 8*3+1=25=5^2) has non-integer idempotent projector trace 21/5
    tr_k3 = Fraction((5 + 1) * (2 * 3 + 1), 2 * 5)
    assert tr_k3 == Fraction(21, 5) and tr_k3.denominator != 1


# ---------------------------------------------------------------------------
# Part 2: Exact-Q verification for NestedLatticeReal (Item 6b)
# ---------------------------------------------------------------------------

def gf32_mul(a: int, b: int) -> int:
    r = 0
    for shift in range(5):
        if b & (1 << shift):
            r ^= a << shift
    for deg in (8, 7, 6, 5):
        if r & (1 << deg):
            r ^= 37 << (deg - 5)
    return r & 31


def gf32_cube(a: int) -> int:
    return gf32_mul(a, gf32_mul(a, a))


def gf32_pow(a: int, exp: int) -> int:
    res = 1
    base = a
    while exp > 0:
        if exp & 1:
            res = gf32_mul(res, base)
        base = gf32_mul(base, base)
        exp >>= 1
    return res


def gf32_trace(a: int) -> int:
    t = a
    acc = a
    for _ in range(4):
        t = gf32_mul(t, t)
        acc ^= t
    return acc & 1


def gf2_rank(rows: list[list[int]]) -> int:
    """Exact F_2 Gaussian elimination rank over bitmasks (zero floats)."""
    basis: list[int] = []
    for row in rows:
        mask = 0
        for j, bit in enumerate(row):
            if bit & 1:
                mask |= 1 << j
        for b in basis:
            lsb = b & -b
            if mask & lsb:
                mask ^= b
        if mask:
            basis.append(mask)
    return len(basis)


def popcount5(n: int) -> int:
    return ((n & 1) + ((n >> 1) & 1) + ((n >> 2) & 1) + ((n >> 3) & 1) + ((n >> 4) & 1))


def anf32(bits: list[int], mask: int) -> int:
    acc = 0
    for x in range(32):
        if (x & mask) == x:
            acc ^= bits[x]
    return acc


def in_ebch32(bits: list[int]) -> bool:
    s0 = 0
    s1 = 0
    s3 = 0
    for x in range(32):
        if bits[x]:
            s0 ^= 1
            s1 ^= x
            s3 ^= gf32_cube(x)
    return s0 == 0 and s1 == 0 and s3 == 0


def in_rm25(bits: list[int]) -> bool:
    return all(anf32(bits, m) == 0 for m in range(32) if popcount5(m) >= 3)


def verify_nested_lattice_a2_and_gf32() -> None:
    # 1. A_2 hyperplane model exact checks
    def phiA2(x: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
        return (x[0] - x[1], x[1] - x[2], x[2] - x[0])

    def norm_sq(x: tuple[Fraction, ...]) -> Fraction:
        return sum(v * v for v in x)

    triple = [
        (Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(-1), Fraction(0)),
        (Fraction(1), Fraction(0), Fraction(-1)),
    ]
    for v in triple:
        assert sum(v) == 0
        assert norm_sq(phiA2(v)) == 3 * norm_sq(v)
    mu = tuple(sum(triple[i][j] for i in range(3)) * Fraction(1, 3) for j in range(3))
    var = sum(norm_sq(tuple(triple[i][j] - mu[j] for j in range(3))) for i in range(3)) * Fraction(1, 3)
    assert var == Fraction(2, 3), f"Expected A_2 3-pt variance 2/3, got {var}"

    # Deep holes and non-rep-tile vertex-vs-edge witness
    hA = (Fraction(2, 3), Fraction(-1, 3), Fraction(-1, 3))
    hB = (Fraction(1, 3), Fraction(-2, 3), Fraction(1, 3))
    for h in (hA, hB):
        assert sum(h) == 0
        assert abs(h[0] - h[1]) <= 1 and abs(h[1] - h[2]) <= 1 and abs(h[2] - h[0]) <= 1
    assert phiA2(hB) == (Fraction(1), Fraction(-1), Fraction(0))

    # Real-scale alpha > 1 inward step delta = 1/6 strict overlap check (explicit ptE(tR) -> q)
    for alpha in (Fraction(101, 100), Fraction(3, 2), Fraction(2), Fraction(7, 3)):
        # Top edge of alpha * V(A_2): ptE(t) = (alpha/2 + t, -alpha/2 + t, -2*t) for t in [-alpha/6, alpha/6].
        # Leftmost covering tile r1 reaches tR = -alpha/6 + 1/3 < alpha/6, centered at
        # r1 = (alpha/2 - 1/2 + (-alpha/6 + 1/6), -alpha/2 + 1/2 + (-alpha/6 + 1/6), -2*(-alpha/6 + 1/6))
        # and adjacent tile r2 covers tR with offset d = tR - (r2_0 + r2_1)/2 in [-1/6, 1/6].
        tR = -alpha * Fraction(1, 6) + Fraction(1, 3)
        assert -alpha * Fraction(1, 6) < tR < alpha * Fraction(1, 6)
        ptE_tR = (alpha * Fraction(1, 2) + tR, -alpha * Fraction(1, 2) + tR, -2 * tR)
        assert sum(ptE_tR) == 0
        q = (ptE_tR[0] - Fraction(1, 6), ptE_tR[1] + Fraction(1, 6), ptE_tR[2])
        assert sum(q) == 0
        for d in (Fraction(-1, 6), Fraction(0), Fraction(1, 6)):
            c = tR - d
            r_tile = (
                alpha * Fraction(1, 2) - Fraction(1, 2) + c,
                -alpha * Fraction(1, 2) + Fraction(1, 2) + c,
                -2 * c,
            )
            assert sum(r_tile) == 0
            u = (q[0] - r_tile[0], q[1] - r_tile[1], q[2] - r_tile[2])
            assert abs(u[0] - u[1]) < 1 and abs(u[1] - u[2]) < 1 and abs(u[2] - u[0]) < 1

    # 2. GF(32) field laws & eBCH[32,21,6] exact distance >= 6
    for a in range(32):
        for b in range(32):
            assert gf32_mul(a, b) == gf32_mul(b, a)
            assert gf32_mul(a ^ b, a ^ b) == (gf32_mul(a, a) ^ gf32_mul(b, b))
    for k in range(16):
        e0, e1 = 2 * k, 2 * k + 1
        lhs = gf32_cube(e0) ^ gf32_cube(e1)
        assert lhs == (gf32_mul(e0, e0) ^ e0 ^ 1)
        assert lhs == (gf32_mul(e1, e1) ^ e1 ^ 1)
    odd_x = 0
    odd_x3 = 0
    for k in range(16):
        odd_x ^= 2 * k + 1
        odd_x3 ^= gf32_cube(2 * k + 1)
    assert odd_x == 0 and odd_x3 == 0

    # All distinct triples (a, b, c): a^3 + b^3 + c^3 + (a+b+c)^3 != 0
    for a in range(32):
        for b in range(a + 1, 32):
            for c in range(b + 1, 32):
                s = gf32_cube(a) ^ gf32_cube(b) ^ gf32_cube(c) ^ gf32_cube(a ^ b ^ c)
                assert s != 0, f"Weight-4 codeword found at ({a},{b},{c},{a^b^c})"

    # 3. Exact F_2-linear equivalence: 16 RM(2,5) generators + 5 Tr(t^j * x^{11}) coset generators
    #    span the exact 21D kernel of the 11-row (1, x, x^3) parity-check matrix InEBCH32!
    rm_basis = []
    for mask in range(32):
        if popcount5(mask) <= 2:
            vec = [1 if (x & mask) == mask else 0 for x in range(32)]
            assert in_rm25(vec), f"RM basis mask {mask} failed InRM25"
            assert in_ebch32(vec), f"RM basis mask {mask} failed InEBCH32"
            rm_basis.append(vec)
    assert len(rm_basis) == 16 and gf2_rank(rm_basis) == 16

    ebch_coset_gens = []
    for j in range(5):
        tj = 1 << j  # t^j in GF(32) = F_2[t]/(t^5 + t^2 + 1)
        vec = [gf32_trace(gf32_mul(tj, gf32_pow(x, 11))) for x in range(32)]
        assert in_ebch32(vec), f"Coset generator j={j} failed InEBCH32"
        assert not in_rm25(vec), f"Coset generator j={j} unexpectedly lies in RM(2,5)"
        ebch_coset_gens.append(vec)
    full_ebch_basis = rm_basis + ebch_coset_gens
    assert len(full_ebch_basis) == 21 and gf2_rank(full_ebch_basis) == 21

    # Verify parity-check matrix H (11 rows: 1, bits of x, bits of x^3) has exact rank 11
    # (so ker(H) has dim 32 - 11 = 21 == rank(full_ebch_basis), proving exact equality of subspaces!)
    parity_rows = [[1] * 32]
    for bit in range(5):
        parity_rows.append([(x >> bit) & 1 for x in range(32)])
    for bit in range(5):
        parity_rows.append([(gf32_cube(x) >> bit) & 1 for x in range(32)])
    assert gf2_rank(parity_rows) == 11

    # 4. phi32 preservation on ALL 16 RM(2,5) generators AND ALL 5 eBCH coset generators + h in {0, 1}
    for idx, vec in enumerate(full_ebch_basis):
        for h in (0, 1):
            bp = [0] * 32
            for k in range(16):
                d = vec[2 * k] ^ vec[2 * k + 1]
                bp[2 * k] = d
                bp[2 * k + 1] = d ^ h
            assert in_ebch32(bp), f"phi32 failed to preserve eBCH[32,21,6] for gen {idx}, h={h}"
            if idx < 16:
                assert in_rm25(bp), f"phi32 failed to preserve RM(2,5) for gen {idx}, h={h}"
            # Also verify exact integer L_5 sum-mod-8 parity: z = h + 2*vec (+ 4*e_0 if needed) -> sum(phi32(z)) % 8 == 0
            z = [h + 2 * b for b in vec]
            if sum(z) % 8 != 0:
                assert sum(z) % 4 == 0
                z[0] += 4
            assert sum(z) % 8 == 0
            zp = [0] * 32
            for k in range(16):
                zp[2 * k] = z[2 * k] - z[2 * k + 1]
                zp[2 * k + 1] = z[2 * k] + z[2 * k + 1]
            assert sum(zp) % 8 == 0, f"phi32 broke sum mod 8 for gen {idx}, h={h}"

    # 5. Negative controls (must fail)
    # 5a. Weight-4 vector (0, 1, 2, 3) passes parity + linear check but MUST fail cubic eBCH check
    w4 = [1 if x in (0, 1, 2, 3) else 0 for x in range(32)]
    assert (sum(w4) % 2) == 0 and (0 ^ 1 ^ 2 ^ 3) == 0
    assert not in_ebch32(w4), "Weight-4 negative control unexpectedly passed InEBCH32!"
    # 5b. Degree-3 monomial x_0*x_1*x_2 MUST fail InRM25
    deg3 = [1 if (x & 7) == 7 else 0 for x in range(32)]
    assert not in_rm25(deg3), "Degree-3 monomial unexpectedly passed InRM25!"


def main() -> None:
    audit_no_floats_or_third_party()
    verify_flat_orth_o5()
    verify_nested_lattice_a2_and_gf32()
    print("[PASS] verify_bfbm_exact_q: ALL exact-Q checks + negative controls + AST zero-float audit PASSED.")


if __name__ == "__main__":
    main()
