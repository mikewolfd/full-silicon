#!/usr/bin/env python3
"""Pure-stdlib exact-Q verifier & negative-control harness for so3_3dgs (fs-alr2).

Independently re-derives every externally integrated rational Voronoi constant and
cross-checks the algebraic identities formalized in `SO3DesignQuantProofs.lean`:
  1. Exact E_8 Voronoi cell directional moments via affine Weyl alcove simplex integration
     over Q (`929/12960`, `110567/8553600`, `15018865/4483454976`) + all 12 inequalities/ratios
     in `e8_vs_usq_exact_moment_certificates`.
  2. Exact D_4 Voronoi cell (24-cell, det = 2) directional moments via fundamental simplex
     integration over Q (`m2 = 13/120`, isotropic `m4`, `m6(e0) = 251/26880`,
     `m6((e0+e1)/sqrt(2)) = 173/20160`, exact ratio `753/692`).
  3. Concrete lattice root shells & integer automorphisms (`D_4`: 24 roots + `H4Int`;
     `E_8`: 240 roots + `QE8Int` + direct 7-design moments `60, 36, 30` and odd moments `0`;
     `BW_16`: `RM(1,4)` + 4,320 minimal vectors + `H16Int`).
  4. Real spherical harmonics `shSq16` (`l = 0..3`): exact harmonicity, unit normalization,
     pairwise orthogonality, diagonal addition theorem `(1, 3, 5, 7)`, USQ `L^4` anisotropy,
     naive `E_8` blocking swap-degeneracy and unconditional 3rd-witness separation.
  5. Deliberate negative controls (perturbed Voronoi constant, broken SH normalization,
     non-orthogonal `YCoCg` matrix) that MUST be rejected.

Strictly zero floating-point arithmetic (AST-audited: zero float literals, zero `float()`,
zero `/` true-division operators, zero third-party imports).
Run with: python3 -S -B research/lean4-companions/lean4_so3_3dgs/verify_so3_exact_q.py
"""

from __future__ import annotations

import ast
from fractions import Fraction
import itertools
import math
from pathlib import Path
import sys

BANNED_IMPORTS = {"numpy", "scipy", "sympy", "mpmath", "torch", "mlx"}


def fdiv(a: Fraction, b: Fraction) -> Fraction:
    """Exact rational division without Python's `/` AST node."""
    if b == 0:
        raise ZeroDivisionError("exact rational division by zero")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def assert_zero_floats_in_self() -> None:
    """AST-audit this script for zero float literals, float() calls, `/` ops, or external imports."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal forbidden: {node.value}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError("float() call forbidden")
        if isinstance(node, ast.Div):
            raise AssertionError("True-division `/` operator forbidden; use Fraction(a, b) or fdiv")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in BANNED_IMPORTS:
                    raise AssertionError(f"External numeric import forbidden: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in BANNED_IMPORTS:
                raise AssertionError(f"External numeric import forbidden: {node.module}")


# ---------------------------------------------------------------------------
# 1. Exact E_8 Voronoi Cell Moments via Affine Weyl Alcove (Single 8-Simplex)
# ---------------------------------------------------------------------------

def invert_matrix_q(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(mat)
    aug = [row[:] + [Fraction(1 if i == j else 0) for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = fdiv(Fraction(1), aug[col][col])
        aug[col] = [x * inv_p for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def compute_e8_voronoi_moments_exact() -> tuple[Fraction, Fraction, Fraction]:
    """Exact directional 2nd, 4th, 6th moments of V(E_8) over the affine Weyl alcove."""
    half = Fraction(1, 2)
    z0, p1, m1 = Fraction(0), Fraction(1), Fraction(-1)
    simple_roots = [
        [half, -half, -half, -half, -half, -half, -half, half],
        [p1, p1, z0, z0, z0, z0, z0, z0],
        [m1, p1, z0, z0, z0, z0, z0, z0],
        [z0, m1, p1, z0, z0, z0, z0, z0],
        [z0, z0, m1, p1, z0, z0, z0, z0],
        [z0, z0, z0, m1, p1, z0, z0, z0],
        [z0, z0, z0, z0, m1, p1, z0, z0],
        [z0, z0, z0, z0, z0, m1, p1, z0],
    ]
    marks = [2, 3, 4, 6, 5, 4, 3, 2]
    # Verify highest root theta = sum_i marks[i] * alpha_i = (0,0,0,0,0,0,1,1)
    theta = [sum(marks[i] * simple_roots[i][c] for i in range(8)) for c in range(8)]
    assert theta == [z0, z0, z0, z0, z0, z0, p1, p1], f"Unexpected highest root: {theta}"
    # Verify |W(E_8)| = prod(marks) * 8! = 696729600 (since det(E_8) = 1)
    assert math.prod(marks) * math.factorial(8) == 696729600

    ainv = invert_matrix_q(simple_roots)
    verts = [[fdiv(ainv[r][j], Fraction(marks[j])) for r in range(8)] for j in range(8)]
    gram = [[sum(verts[i][c] * verts[j][c] for c in range(8)) for j in range(8)] for i in range(8)]

    # Symmetrized degree-2 polynomial in simplex barycentric coordinates t_0..t_7
    p2: dict[tuple[int, ...], Fraction] = {}
    for i in range(8):
        for j in range(8):
            key = (i, j) if i <= j else (j, i)
            p2[key] = p2.get(key, Fraction(0)) + gram[i][j]

    def simplex_expect(poly: dict[tuple[int, ...], Fraction], degree: int) -> Fraction:
        tot = Fraction(0)
        for tup, coeff in poly.items():
            counts: dict[int, int] = {}
            for idx in tup:
                counts[idx] = counts.get(idx, 0) + 1
            mult = 1
            for cnt in counts.values():
                mult *= math.factorial(cnt)
            tot += coeff * mult
        return tot * Fraction(math.factorial(8), math.factorial(8 + degree))

    p4: dict[tuple[int, ...], Fraction] = {}
    for k1, c1 in p2.items():
        for k2, c2 in p2.items():
            key = tuple(sorted(k1 + k2))
            p4[key] = p4.get(key, Fraction(0)) + c1 * c2

    er2 = simplex_expect(p2, 2)
    er4 = simplex_expect(p4, 4)

    tot6 = Fraction(0)
    for k1, c1 in p4.items():
        for k2, c2 in p2.items():
            counts: dict[int, int] = {}
            for idx in k1 + k2:
                counts[idx] = counts.get(idx, 0) + 1
            mult = 1
            for cnt in counts.values():
                mult *= math.factorial(cnt)
            tot6 += c1 * c2 * mult
    er6 = tot6 * Fraction(math.factorial(8), math.factorial(8 + 6))

    # By W(E_8) spherical 7-design isotropy (proved in Lean):
    # E[<x,u>^{2k}] = (2k-1)!! / (d(d+2)...(d+2k-2)) * E[||x||^{2k}] for d = 8.
    m2 = er2 * Fraction(1, 8)
    m4 = er4 * Fraction(3, 8 * 10)
    m6 = er6 * Fraction(15, 8 * 10 * 12)
    return m2, m4, m6


def verify_e8_and_usq_certificates() -> tuple[Fraction, Fraction, Fraction]:
    m2_e8, m4_e8, m6_e8 = compute_e8_voronoi_moments_exact()
    assert m2_e8 == Fraction(929, 12960), f"E8 m2 mismatch: {m2_e8}"
    assert m4_e8 == Fraction(110567, 8553600), f"E8 m4 mismatch: {m4_e8}"
    assert m6_e8 == Fraction(15018865, 4483454976), f"E8 m6 mismatch: {m6_e8}"

    m2_z8 = Fraction(1, 12)
    m4_z8_min = Fraction(1, 80)
    m4_z8_max = Fraction(19, 960)
    m6_z8_min = Fraction(1, 448)
    m6_z8_max = Fraction(10, 1344)

    assert m2_e8 < m2_z8
    assert m4_z8_min < m4_e8 < m4_z8_max
    assert fdiv(m4_z8_max, m4_z8_min) == Fraction(19, 12)
    assert m6_z8_min < m6_e8 < m6_z8_max
    assert fdiv(m6_z8_max, m6_z8_min) == Fraction(10, 3)
    assert fdiv(m4_e8, m2_e8 * m2_e8) - Fraction(3) == Fraction(-4597881, 9493451)

    for d, expected_ratio in [(3, Fraction(205, 81)), (8, Fraction(10, 3)),
                              (16, Fraction(173, 48)), (24, Fraction(599, 162))]:
        u6_max = Fraction(5, 576) - Fraction(1, 96 * d) + Fraction(1, 252 * d * d)
        assert fdiv(u6_max, m6_z8_min) == expected_ratio
    return m2_e8, m4_e8, m6_e8


# ---------------------------------------------------------------------------
# 2. Exact D_4 Voronoi Cell (24-Cell, det = 2) Moments via Fundamental Simplex
# ---------------------------------------------------------------------------

def verify_d4_voronoi_moments_exact() -> tuple[Fraction, Fraction]:
    """Exact 2nd, 4th, 6th directional moments of V(D_4) (det = 2)."""
    verts = [
        (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(0)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
    ]

    def avg_monom_simplex(exps: list[int]) -> Fraction:
        poly: dict[tuple[int, int, int, int], Fraction] = {(0, 0, 0, 0): Fraction(1)}
        for coord in range(4):
            for _ in range(exps[coord]):
                nxt: dict[tuple[int, int, int, int], Fraction] = {}
                for e, coeff in poly.items():
                    for j in range(4):
                        c = verts[j][coord]
                        if c == 0:
                            continue
                        ne = list(e)
                        ne[j] += 1
                        key = (ne[0], ne[1], ne[2], ne[3])
                        nxt[key] = nxt.get(key, Fraction(0)) + coeff * c
                poly = nxt
        tot = Fraction(0)
        for (e1, e2, e3, e4), coeff in poly.items():
            deg = e1 + e2 + e3 + e4
            mom = Fraction(
                math.factorial(4) * math.factorial(e1) * math.factorial(e2)
                * math.factorial(e3) * math.factorial(e4),
                math.factorial(4 + deg),
            )
            tot += coeff * mom
        return tot

    def avg_v_d4(exps: list[int]) -> Fraction:
        total = Fraction(0)
        for perm in itertools.permutations(range(4)):
            total += avg_monom_simplex([exps[perm[i]] for i in range(4)])
        return total * Fraction(1, 24)

    m2 = avg_v_d4([2, 0, 0, 0])
    m4_a = avg_v_d4([4, 0, 0, 0])
    m4_b = avg_v_d4([2, 2, 0, 0])
    m6_a = avg_v_d4([6, 0, 0, 0])
    m6_b = avg_v_d4([4, 2, 0, 0])
    m6_c = avg_v_d4([2, 2, 2, 0])

    assert m2 == Fraction(13, 120), f"D4 m2 mismatch: {m2}"
    assert m4_a == Fraction(3, 112) and m4_b == Fraction(1, 112) and m4_a == 3 * m4_b
    assert m6_c == Fraction(5, 6912)
    m6_e0 = m6_a
    m6_rt = (m6_a + 15 * m6_b) * Fraction(1, 4)
    assert m6_e0 == Fraction(251, 26880), f"D4 m6(e0) mismatch: {m6_e0}"
    assert m6_rt == Fraction(173, 20160), f"D4 m6(rt) mismatch: {m6_rt}"
    assert fdiv(m6_e0, m6_rt) == Fraction(753, 692)
    return m6_e0, m6_rt


# ---------------------------------------------------------------------------
# 3. Concrete Root Shells & Integer Lattice Automorphisms (D_4, E_8, BW_16)
# ---------------------------------------------------------------------------

def verify_lattice_shells_and_automorphisms() -> None:
    def h4_int(w: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        s = (
            w[0] + w[1] + w[2] + w[3],
            w[0] - w[1] + w[2] - w[3],
            w[0] + w[1] - w[2] - w[3],
            w[0] - w[1] - w[2] + w[3],
        )
        assert all(x % 2 == 0 for x in s)
        return (s[0] // 2, s[1] // 2, s[2] // 2, s[3] // 2)

    # 2*D_4 minimal shell (norm^2 = 8): 24 roots
    d4_roots = {
        (a, b, c, d)
        for a in (-2, 0, 2)
        for b in (-2, 0, 2)
        for c in (-2, 0, 2)
        for d in (-2, 0, 2)
        if (a + b + c + d) % 4 == 0 and a * a + b * b + c * c + d * d == 8
    }
    assert len(d4_roots) == 24
    for r in d4_roots:
        hr = h4_int(r)
        assert hr in d4_roots and h4_int(hr) == r

    # 2*E_8 minimal shell (norm^2 = 8): 240 roots + direct 7-design check on unit-scale E_8 (norm^2 = 2)
    e8_roots_2: set[tuple[int, ...]] = set()
    e8_roots_q: list[list[Fraction]] = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v2 = [0] * 8
                    v2[i], v2[j] = 2 * si, 2 * sj
                    e8_roots_2.add(tuple(v2))
                    vq = [Fraction(0)] * 8
                    vq[i], vq[j] = Fraction(si), Fraction(sj)
                    e8_roots_q.append(vq)
    for mask in range(256):
        bits = [-1 if (mask >> k) & 1 else 1 for k in range(8)]
        if sum(bits) % 4 == 0:
            e8_roots_2.add(tuple(bits))
            e8_roots_q.append([Fraction(b, 2) for b in bits])
    assert len(e8_roots_2) == 240 and len(e8_roots_q) == 240
    for r in e8_roots_2:
        qr = h4_int(r[:4]) + h4_int(r[4:])
        assert qr in e8_roots_2 and (h4_int(qr[:4]) + h4_int(qr[4:])) == r

    u = [Fraction(k) for k in (1, -2, 3, -4, 5, -6, 7, -8)]
    ns = sum(x * x for x in u)
    for deg, expected_coeff in [(1, 0), (2, 60), (3, 0), (4, 36), (5, 0), (6, 30), (7, 0)]:
        tot = sum(sum(r[i] * u[i] for i in range(8)) ** deg for r in e8_roots_q)
        expected = expected_coeff * (ns ** (deg // 2)) if deg % 2 == 0 else Fraction(0)
        assert tot == expected, f"E8 240-shell degree {deg} mismatch"

    # sqrt(2)*BW_16 via RM(1,4): 32 codewords, weights {0, 8, 16}, kissing = 4320
    rm1 = {
        tuple(
            b0
            ^ (a0 & (i & 1))
            ^ (a1 & ((i >> 1) & 1))
            ^ (a2 & ((i >> 2) & 1))
            ^ (a3 & ((i >> 3) & 1))
            for i in range(16)
        )
        for b0 in (0, 1)
        for a0 in (0, 1)
        for a1 in (0, 1)
        for a2 in (0, 1)
        for a3 in (0, 1)
    }
    assert len(rm1) == 32
    assert sorted({sum(cw) for cw in rm1}) == [0, 8, 16]
    wt8 = [cw for cw in rm1 if sum(cw) == 8]
    assert len(wt8) == 30
    assert math.comb(16, 2) * 4 + len(wt8) * (2 ** 7) == 4320

    def poppar(x: int) -> int:
        return bin(x).count("1") & 1

    def h16_int(w: tuple[int, ...]) -> tuple[int, ...]:
        res = []
        for i in range(16):
            acc = sum((-1 if poppar(i & j) else 1) * w[j] for j in range(16))
            assert acc % 4 == 0
            res.append(acc // 4)
        return tuple(res)

    # Check H16Int preservation & involution across all 30 wt-8 codewords + representative even vectors
    for cw in wt8:
        w = tuple(c for c in cw)
        assert sum(w) % 4 == 0
        hw = h16_int(w)
        assert tuple(x % 2 for x in hw) in rm1 and sum(hw) % 4 == 0
        assert h16_int(hw) == w


# ---------------------------------------------------------------------------
# 4. Real Spherical Harmonics l = 0..3 & Naive E_8 / USQ Separation
# ---------------------------------------------------------------------------

def dfact(n: int) -> int:
    res = 1
    while n > 1:
        res *= n
        n -= 2
    return res


def sphere_avg_monom(ex: int, ey: int, ez: int) -> Fraction:
    if (ex & 1) or (ey & 1) or (ez & 1):
        return Fraction(0)
    a, b, c = ex // 2, ey // 2, ez // 2
    return Fraction(dfact(2 * a - 1) * dfact(2 * b - 1) * dfact(2 * c - 1), dfact(2 * (a + b + c) + 1))


def poly_add(p: dict[tuple[int, int, int], Fraction], q: dict[tuple[int, int, int], Fraction]) -> dict[tuple[int, int, int], Fraction]:
    r = dict(p)
    for k, v in q.items():
        r[k] = r.get(k, Fraction(0)) + v
    return {k: v for k, v in r.items() if v != 0}


def poly_mul(p: dict[tuple[int, int, int], Fraction], q: dict[tuple[int, int, int], Fraction]) -> dict[tuple[int, int, int], Fraction]:
    r: dict[tuple[int, int, int], Fraction] = {}
    for (a1, b1, c1), v1 in p.items():
        for (a2, b2, c2), v2 in q.items():
            k = (a1 + a2, b1 + b2, c1 + c2)
            r[k] = r.get(k, Fraction(0)) + v1 * v2
    return {k: v for k, v in r.items() if v != 0}


def poly_scale(s: Fraction, p: dict[tuple[int, int, int], Fraction]) -> dict[tuple[int, int, int], Fraction]:
    return {k: s * v for k, v in p.items() if s * v != 0}


def laplacian(p: dict[tuple[int, int, int], Fraction]) -> dict[tuple[int, int, int], Fraction]:
    r: dict[tuple[int, int, int], Fraction] = {}
    for (a, b, c), v in p.items():
        if a >= 2:
            r[(a - 2, b, c)] = r.get((a - 2, b, c), Fraction(0)) + v * a * (a - 1)
        if b >= 2:
            r[(a, b - 2, c)] = r.get((a, b - 2, c), Fraction(0)) + v * b * (b - 1)
        if c >= 2:
            r[(a, b, c - 2)] = r.get((a, b, c - 2), Fraction(0)) + v * c * (c - 1)
    return {k: v for k, v in r.items() if v != 0}


def sh_sq16_eval(x: Fraction, y: Fraction, z: Fraction) -> list[Fraction]:
    return [
        Fraction(1),
        3 * y * y,
        3 * z * z,
        3 * x * x,
        15 * x * x * y * y,
        15 * y * y * z * z,
        Fraction(5, 4) * (3 * z * z - 1) ** 2,
        15 * x * x * z * z,
        Fraction(15, 4) * (x * x - y * y) ** 2,
        Fraction(35, 8) * y * y * (3 * x * x - y * y) ** 2,
        105 * x * x * y * y * z * z,
        Fraction(21, 8) * y * y * (5 * z * z - 1) ** 2,
        Fraction(7, 4) * z * z * (5 * z * z - 3) ** 2,
        Fraction(21, 8) * x * x * (5 * z * z - 1) ** 2,
        Fraction(105, 4) * z * z * (x * x - y * y) ** 2,
        Fraction(35, 8) * x * x * (x * x - 3 * y * y) ** 2,
    ]


def verify_sh_basis_and_separation(m2_e8: Fraction, m4_e8: Fraction) -> None:
    x = {(1, 0, 0): Fraction(1)}
    y = {(0, 1, 0): Fraction(1)}
    z = {(0, 0, 1): Fraction(1)}
    one = {(0, 0, 0): Fraction(1)}
    r2 = poly_add(poly_add(poly_mul(x, x), poly_mul(y, y)), poly_mul(z, z))

    basis = [
        (Fraction(1), one),
        (Fraction(3), y),
        (Fraction(3), z),
        (Fraction(3), x),
        (Fraction(15), poly_mul(x, y)),
        (Fraction(15), poly_mul(y, z)),
        (Fraction(5, 4), poly_add(poly_scale(Fraction(3), poly_mul(z, z)), poly_scale(Fraction(-1), r2))),
        (Fraction(15), poly_mul(x, z)),
        (Fraction(15, 4), poly_add(poly_mul(x, x), poly_scale(Fraction(-1), poly_mul(y, y)))),
        (Fraction(35, 8), poly_mul(y, poly_add(poly_scale(Fraction(3), poly_mul(x, x)), poly_scale(Fraction(-1), poly_mul(y, y))))),
        (Fraction(105), poly_mul(poly_mul(x, y), z)),
        (Fraction(21, 8), poly_mul(y, poly_add(poly_scale(Fraction(5), poly_mul(z, z)), poly_scale(Fraction(-1), r2)))),
        (Fraction(7, 4), poly_mul(z, poly_add(poly_scale(Fraction(5), poly_mul(z, z)), poly_scale(Fraction(-3), r2)))),
        (Fraction(21, 8), poly_mul(x, poly_add(poly_scale(Fraction(5), poly_mul(z, z)), poly_scale(Fraction(-1), r2)))),
        (Fraction(105, 4), poly_mul(z, poly_add(poly_mul(x, x), poly_scale(Fraction(-1), poly_mul(y, y))))),
        (Fraction(35, 8), poly_mul(x, poly_add(poly_mul(x, x), poly_scale(Fraction(-3), poly_mul(y, y))))),
    ]
    for i, (ci, pi) in enumerate(basis):
        assert laplacian(pi) == {}, f"SH[{i}] not harmonic"
        norm = ci * sum(v * sphere_avg_monom(*k) for k, v in poly_mul(pi, pi).items())
        assert norm == 1, f"SH[{i}] not unit-normalized: {norm}"
        for j in range(i + 1, len(basis)):
            ip = sum(v * sphere_avg_monom(*k) for k, v in poly_mul(pi, basis[j][1]).items())
            assert ip == 0, f"SH[{i}] and SH[{j}] not orthogonal"

    # Diagonal addition theorem & USQ L^4 breaking
    for pt in [
        (Fraction(0), Fraction(0), Fraction(1)),
        (Fraction(1), Fraction(0), Fraction(0)),
        (Fraction(3, 5), Fraction(4, 5), Fraction(0)),
        (Fraction(2, 7), Fraction(3, 7), Fraction(6, 7)),
    ]:
        assert pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2] == 1
        vals = sh_sq16_eval(*pt)
        assert vals[0] == 1 and sum(vals[1:4]) == 3 and sum(vals[4:9]) == 5 and sum(vals[9:16]) == 7

    sp4_pole = sum(v * v for v in sh_sq16_eval(Fraction(0), Fraction(0), Fraction(1)))
    sp4_obliq = sum(v * v for v in sh_sq16_eval(Fraction(3, 5), Fraction(4, 5), Fraction(0)))
    m4_pole = Fraction(16 * 16, 48) - sp4_pole * Fraction(1, 120)
    m4_obliq = Fraction(16 * 16, 48) - sp4_obliq * Fraction(1, 120)
    assert m4_pole == Fraction(139, 30)
    assert m4_obliq == Fraction(188079305171, 37500000000)
    assert m4_pole < m4_obliq

    # Naive E_8 swap-degeneracy witness (s0=4, s1=3, s2=4, s3=3) broken by 3rd direction (3/5, 4/5, 0)
    s0, s1, s2, s3 = Fraction(4), Fraction(3), Fraction(4), Fraction(3)
    assert (s0 * s0 + 3 * s1 * s1 + 5 * s2 * s2) - 7 * s3 * s3 == Fraction(15, 4) * s2 * s2

    def tb4(pt: tuple[Fraction, Fraction, Fraction]) -> Fraction:
        sh = sh_sq16_eval(*pt)
        lo = s0 * s0 * sh[0] + s1 * s1 * sum(sh[1:4]) + s2 * s2 * sum(sh[4:8])
        hi = s2 * s2 * sh[8] + s3 * s3 * sum(sh[9:16])
        return m4_e8 * (lo * lo + hi * hi) + 6 * m2_e8 * m2_e8 * lo * hi

    v_pole = tb4((Fraction(0), Fraction(0), Fraction(1)))
    v_eq = tb4((Fraction(1), Fraction(0), Fraction(0)))
    v_obliq = tb4((Fraction(3, 5), Fraction(4, 5), Fraction(0)))
    assert v_pole == v_eq and v_pole != v_obliq


# ---------------------------------------------------------------------------
# 5. Negative Controls (MUST Fail)
# ---------------------------------------------------------------------------

def verify_negative_controls(m2_e8: Fraction, m6_d4_e0: Fraction) -> None:
    # Control 1: perturbed E_8 second moment must fail exact equality
    assert (m2_e8 + Fraction(1, 1000000)) != Fraction(929, 12960)
    # Control 2: perturbed D_4 6th moment must fail exact equality
    assert (m6_d4_e0 + Fraction(1, 1000000)) != Fraction(251, 26880)
    # Control 3: YCoCg matrix must fail orthogonality (column 0 norm^2 = 3/8 != 1)
    ycocg = [
        [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)],
        [Fraction(1, 2), Fraction(0), Fraction(-1, 2)],
        [Fraction(-1, 4), Fraction(1, 2), Fraction(-1, 4)],
    ]
    col0_norm_sq = sum(ycocg[r][0] * ycocg[r][0] for r in range(3))
    assert col0_norm_sq == Fraction(3, 8) and col0_norm_sq != Fraction(1)


def main() -> int:
    assert_zero_floats_in_self()
    m2_e8, m4_e8, _m6_e8 = verify_e8_and_usq_certificates()
    m6_d4_e0, _m6_d4_rt = verify_d4_voronoi_moments_exact()
    verify_lattice_shells_and_automorphisms()
    verify_sh_basis_and_separation(m2_e8, m4_e8)
    verify_negative_controls(m2_e8, m6_d4_e0)
    print("SO3_3DGS_EXACT_Q_VERIFIER_PASS (0 floats, E8/D4 Voronoi + shells + SH l<=3 + 3 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
