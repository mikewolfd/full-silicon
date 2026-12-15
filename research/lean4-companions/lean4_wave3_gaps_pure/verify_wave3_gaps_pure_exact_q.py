#!/usr/bin/env python3
"""Zero-float exact-rational (Q) verifier and negative-control suite for
`lean4_wave3_gaps_pure` (all 11 theorem groups / 32 frozen Lean 4.36 theorems, fs-7pa9).

Runs purely on Python 3 stdlib under `python3 -S -B` with ZERO floating-point
arithmetic, enforced by an AST self-audit on startup.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys


# ---------------------------------------------------------------------------
# AST Zero-Float Self-Audit
# ---------------------------------------------------------------------------


def audit_zero_float_self() -> None:
    """Reject any float literal, float() call, or math/numpy import in this file."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__).name))
    banned_modules = {"math", "cmath", "statistics", "numpy", "scipy", "torch", "mlx"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal forbidden at line {node.lineno}: {node.value!r}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_modules:
                    raise AssertionError(f"Banned float module import at line {node.lineno}: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in banned_modules:
                raise AssertionError(f"Banned float module import at line {node.lineno}: {node.module}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError(f"float() call forbidden at line {node.lineno}")


# ---------------------------------------------------------------------------
# Exact Rational Helpers Mirroring Wave3GapsPureDefs.lean
# ---------------------------------------------------------------------------


def q(num: int, den: int = 1) -> Fraction:
    return Fraction(num, den)


def rabs(x: Fraction) -> Fraction:
    return -x if x < 0 else x


def rmin(x: Fraction, y: Fraction) -> Fraction:
    return x if x <= y else y


def rmax(x: Fraction, y: Fraction) -> Fraction:
    return x if y <= x else y


def rclamp(x: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    return rmax(lo, rmin(x, hi))


def q_floor(x: Fraction) -> int:
    return x.numerator // x.denominator


def q_round_even(x: Fraction) -> int:
    fl = q_floor(x)
    frac = x - Fraction(fl)
    half = Fraction(1, 2)
    if frac < half:
        return fl
    if frac > half:
        return fl + 1
    return fl if (fl % 2 == 0) else fl + 1


def quant_grid(u: Fraction, x: Fraction) -> Fraction:
    return Fraction(q_round_even(x / u)) * u


def gray_encode(k: int) -> int:
    return k ^ (k >> 1)


def dot(x: list[Fraction], y: list[Fraction]) -> Fraction:
    assert len(x) == len(y)
    return sum((a * b for a, b in zip(x, y)), Fraction(0))


def norm_sq(x: list[Fraction]) -> Fraction:
    return dot(x, x)


# ---------------------------------------------------------------------------
# Group 1 (W3-2A + W3-2B): PrefixCode b_hi* & Adaptive Q4 Bulk-LB Impossibility
# ---------------------------------------------------------------------------


def verify_group1() -> None:
    # G1.1: PrefixCode soundness + exact b_hi* wall at D_eff=2048, c_64=75/16, gamma=32/5
    x = [q(3, 2), q(-1, 4), q(2), q(-5, 3)]
    w = [q(7, 8), q(-3, 5), q(5, 4), q(1, 2)]
    w_hi = [q(1), q(-1, 2), q(1), q(1, 2)]
    r = [wi - whi for wi, whi in zip(w, w_hi)]
    assert dot(x, r) ** 2 <= norm_sq(x) * norm_sq(r)
    x_norm = q(4)
    r_hat = q(1)
    assert norm_sq(x) <= x_norm * x_norm
    assert norm_sq(r) <= r_hat * r_hat
    delta = q(1, 10)
    tau = dot(x, w_hi) + (1 + delta) * x_norm * r_hat + q(1, 100)
    assert dot(x, w) < tau

    D_eff = q(2048)
    c_64 = q(75, 16)
    gamma = q(32, 5)
    lhs = D_eff * c_64 * c_64
    rhs = lambda b_hi: 4 * gamma * gamma * (Fraction(4) ** b_hi)
    assert 17 * rhs(2) < lhs, "b_hi=2 must fail by >17x"
    assert rhs(4) < lhs, "b_hi=4 must still fail"
    assert lhs < rhs(5), "b_hi=5 must clear the wall"

    # G1.2: Gray-code prefix invariance over all b_lo in 0..4, k1,k2 in 0..63
    for b_lo in range(5):
        max_diff = (1 << b_lo) - 1
        attained = False
        for k1 in range(64):
            for k2 in range(64):
                lhs_eq = (k1 >> b_lo) == (k2 >> b_lo)
                rhs_eq = (gray_encode(k1) >> b_lo) == (gray_encode(k2) >> b_lo)
                assert lhs_eq == rhs_eq
                if lhs_eq:
                    assert abs(k1 - k2) <= max_diff
                    if abs(k1 - k2) == max_diff:
                        attained = True
        assert attained

    # G1.3 & G1.4: Finite AM-GM and 8D [1x6, 64x2] sum(b)<=16 -> E > 1/8
    v8 = [q(1)] * 6 + [q(64)] * 2
    # Check AM-GM lower bound for every integer allocation with sum(b)<=16
    # On S={0..5} (6 bulk cols), sum(b_S) <= 16 => (6*1)^6 = 46656 > (1/8)^6 * 4^16 = 4^16 / 8^6 = 16384!
    assert (q(6) ** 6) > (q(1, 8) ** 6) * (q(4) ** 16)
    # Also check an explicit candidate allocation with sum(b)=16:
    b_bad = [2, 2, 2, 2, 2, 2, 2, 2]
    assert sum(b_bad) == 16
    e_bad = sum((v8[j] / (Fraction(4) ** b_bad[j]) for j in range(8)), Fraction(0))
    assert e_bad > q(1, 8)

    # Negative control (Group 1): full 8D AM-GM forbids 24 bits (2^36 > (1/8)^8 * 4^24 = 2^24),
    # whereas relaxing the budget to the exact 8D AM-GM threshold of 30 bits (6*3b bulk + 2*6b outlier) clears E <= 1/8!
    assert (q(8) ** 8) * (q(64) ** 2) > (q(1, 8) ** 8) * (q(4) ** 24)
    b_relaxed = [3, 3, 3, 3, 3, 3, 6, 6]
    assert sum(b_relaxed) == 30 and sum(b_relaxed) > 16
    e_relaxed = sum((v8[j] / (Fraction(4) ** b_relaxed[j]) for j in range(8)), Fraction(0))
    assert e_relaxed <= q(1, 8), "Negative control: relaxed 30-bit budget must achieve E <= 1/8"


# ---------------------------------------------------------------------------
# Group 2 (W3-11B + P9A-2): 2D M-RoPE Alpha Crit, VarB1 Shear, Clamping, Nyquist
# ---------------------------------------------------------------------------


def varb1_width(gh1: Fraction, gw1: Fraction, gw2: Fraction, sep: Fraction, u: Fraction) -> Fraction:
    return rmax(gh1, gw1) + sep + u * (gw2 - gw1)


def verify_group2() -> None:
    # G2.1: Exact 32nd-power brackets for OvisOCR3 omega0 = 10^(-7/32)
    pi_half_lo = q(15707, 10000)
    pi_half_hi = q(3927, 2500)
    alpha_lo = q(129, 50)
    alpha_hi = q(13, 5)
    ten7 = Fraction(10**7)
    # omega0 = 10^(-7/32), so alpha_crit = (pi/2) * 10^(7/32).
    # Certify exact 32nd-power brackets: 129/50 < (pi/2) * 10^(7/32) < 13/5.
    assert (pi_half_hi**32) < (alpha_hi**32) / ten7
    assert (alpha_lo**32) / ten7 < (pi_half_lo**32)

    # G2.2: Repaired VarB1 shear + negative control refuting naive g_w1 bound
    for gh1, gw1, gw2, sep in [(q(10), q(20), q(8), q(1)), (q(15), q(12), q(20), q(0))]:
        for u in [q(0), q(1, 4), q(1, 2), q(1)]:
            assert varb1_width(gh1, gw1, gw2, sep, u) >= rmin(gw1, gw2) + sep
    # Negative control: naive g_w1 bound fails at (10, 20, 8, 0, u=1) -> 8 < 20
    assert varb1_width(q(10), q(20), q(8), q(0), q(1)) == q(8)
    assert varb1_width(q(10), q(20), q(8), q(0), q(1)) < q(20)

    # G2.3: Clamping curvature catch-22 mirroring geomSum & clampedCurvatureFrac in Lean
    def geom_sum(qv: Fraction, n: int) -> Fraction:
        acc = Fraction(0)
        p = Fraction(1)
        for _ in range(n):
            acc += p
            p *= qv
        return acc

    def clamped_curvature_frac(qv: Fraction, M: int, m: int) -> Fraction:
        return (qv**m * geom_sum(qv, M - m)) / geom_sum(qv, M)

    assert 20**16 < 10**21
    assert 421**8 < 10**21
    q_ovis = q(1, 21)
    assert q_ovis <= q(1, 20) and q_ovis * q_ovis <= q(1, 421)
    for n in range(1, 12):
        assert (q(1) - q_ovis) * geom_sum(q_ovis, n) == q(1) - (q_ovis**n)
    assert clamped_curvature_frac(q_ovis, 11, 1) < q(1, 20)
    assert clamped_curvature_frac(q_ovis, 11, 2) < q(1, 417)
    assert clamped_curvature_frac(q_ovis, 11, 4) < q(1, 160000)
    assert q(1) - clamped_curvature_frac(q_ovis, 11, 2) > q(416, 417)
    # Negative control (G2.3): slow frequency decay q = 1/2 fails the < 1/20 drop bound!
    assert clamped_curvature_frac(q(1, 2), 11, 1) > q(1, 20)

    # G2.4: Hard-Nyquist step-utility vs smooth KKT
    A = [q(4), q(3)]
    v = [q(100), q(1)]
    h = [q(2), q(1)]
    h_nyq = q(2)
    P_max = q(4)
    s_smooth = [q(1) / hk for hk in h]
    s_disc = [q(1), q(0)]
    cost = lambda s: sum((A[k] * s[k] * s[k] for k in range(2)), Fraction(0))
    util = lambda s: sum((v[k] if s[k] * h[k] >= h_nyq else Fraction(0) for k in range(2)), Fraction(0))
    assert cost(s_smooth) == P_max
    assert util(s_smooth) == q(0)  # Negative control: smooth KKT gets ZERO utility!
    assert cost(s_disc) == P_max
    assert util(s_disc) == q(100)


# ---------------------------------------------------------------------------
# Group 3 (W3-5A): Top-K Superlevel Closure Trie & Distinct-Sibling Guard
# ---------------------------------------------------------------------------


def verify_group3() -> None:
    # G3.1: Rooted tree with monotone survival q_u <= q_{parent(u)}
    parent = [None, 0, 0, 1, 1, 2]
    q_vals = [q(1), q(7, 10), q(6, 10), q(5, 10), q(2, 10), q(4, 10)]
    for u, p in enumerate(parent):
        if p is not None:
            assert q_vals[u] <= q_vals[p]
    # Top-K prefix closure for every K in 0..6
    order = sorted(range(len(q_vals)), key=lambda u: (-q_vals[u], u))
    for K in range(len(q_vals) + 1):
        topK = set(order[:K])
        for u in topK:
            if parent[u] is not None:
                assert parent[u] in topK
        # Check greedy optimality over all subsets of size K
        top_sum = sum((q_vals[u] for u in topK), Fraction(0))
        for mask in range(1 << len(q_vals)):
            if bin(mask).count("1") == K:
                sub_sum = sum((q_vals[u] for u in range(len(q_vals)) if (mask >> u) & 1), Fraction(0))
                assert sub_sum <= top_sum

    # G3.2: Distinct-sibling guard + negative control duplicate-sibling trie
    paths_ok = [[], [1], [2], [1, 3], [1, 4], [2, 1]]
    for d in range(3):
        for omega in ([1, 3], [1, 4], [2, 1], [9, 9]):
            matches = sum(1 for p in paths_ok if len(p) == d and omega[: len(p)] == p)
            assert matches <= 1
    # Negative control: duplicate sibling path [7], [7] breaks <= 1 and exceeds prob 1
    paths_dup = [[7], [7]]
    q_dup = [q(3, 5), q(3, 5)]
    dup_matches = sum(1 for p in paths_dup if len(p) == 1 and [7][:1] == p)
    assert dup_matches == 2 and sum(q_dup, Fraction(0)) > 1

    # G3.3: Undiscounted Dinkelbach numerator guard + negative control reversal
    gamma = q(23, 25)
    q0, q1, q2 = q(1), q(3, 10), q(1, 5)
    C1, C2 = q(1), q(8, 7)
    R1_true, R2_true = q0 + q1, q0 + q1 + q2
    R1_disc = q0 + gamma * q1
    R2_disc = q0 + gamma * q1 + (gamma**2) * q2
    assert R1_true / C1 < R2_true / C2
    assert R2_disc / C2 < R1_disc / C1  # Discounted numerator reverses optimal choice!


# ---------------------------------------------------------------------------
# Group 4 (W3-9A): LogScaleIsometry & Direct log2_g Bypass Cancellation Wall
# ---------------------------------------------------------------------------


def gdn_direct_step(g: Fraction, beta: Fraction, k: list[Fraction], v: list[Fraction], S: list[list[Fraction]]) -> list[list[Fraction]]:
    d = len(k)
    return [
        [g * (S[i][j] - beta * dot(S[i], k) * k[j]) + beta * v[i] * k[j] for j in range(d)]
        for i in range(d)
    ]


def gdn_absorbed_step(
    g: Fraction, beta: Fraction, k: list[Fraction], v: list[Fraction], G: Fraction, St: list[list[Fraction]]
) -> tuple[Fraction, list[list[Fraction]]]:
    assert g > 0 and G > 0, "gdn_absorbed_step requires strictly positive g and G (use hard-flush on g=0)"
    d = len(k)
    G_next = g * G
    St_next = [
        [St[i][j] - beta * dot(St[i], k) * k[j] + beta * (v[i] / G_next) * k[j] for j in range(d)]
        for i in range(d)
    ]
    return (G_next, St_next)


def gdn_reset_flush_step(
    beta: Fraction, k: list[Fraction], v: list[Fraction]
) -> tuple[Fraction, list[list[Fraction]]]:
    d = len(k)
    return (q(1), [[beta * v[i] * k[j] for j in range(d)] for i in range(d)])


def verify_group4() -> None:
    # G4.1: Multi-step LogScaleIsometry + base-2 renorm + beta=0 invariance
    S = [[q(1, 2), q(-1, 3)], [q(2, 5), q(3, 4)]]
    G = q(2)
    St = [[S[i][j] / G for j in range(2)] for i in range(2)]
    trace = [
        (q(9, 10), q(1, 4), [q(1, 2), q(-1, 3)], [q(2), q(-1)]),
        (q(4, 5), q(0), [q(3, 4), q(1, 5)], [q(5), q(7)]),
        (q(7, 8), q(1, 2), [q(-1, 3), q(2, 3)], [q(-3, 2), q(4, 5)]),
    ]
    for g_t, beta_t, k_t, v_t in trace:
        St_prev = [row[:] for row in St]
        S = gdn_direct_step(g_t, beta_t, k_t, v_t, S)
        G, St = gdn_absorbed_step(g_t, beta_t, k_t, v_t, G, St)
        if beta_t == 0:
            assert St == St_prev
        # Power-of-2 renorm (+m shift) invariance
        G_ren = G * q(8)
        St_ren = [[St[i][j] / q(8) for j in range(2)] for i in range(2)]
        for i in range(2):
            for j in range(2):
                assert G * St[i][j] == S[i][j]
                assert G_ren * St_ren[i][j] == S[i][j]

    # G4.2: Division-free reset hard-flush necessity (0 * G = 0 cannot represent beta*v*k^T != 0)
    S0 = [[q(0)]]
    direct_reset = gdn_direct_step(q(0), q(1), [q(1)], [q(1)], S0)
    assert direct_reset[0][0] == q(1)
    # No finite absorbed matrix St' can represent direct_reset under scale G' = 0 * G = 0:
    for st_cand in (q(0), q(1), q(10**9), q(-7, 3)):
        assert (q(0) * q(1)) * st_cand == q(0) != direct_reset[0][0]
    G_flush, St_flush = gdn_reset_flush_step(q(1), [q(1)], [q(1)])
    assert G_flush == q(1) and G_flush * St_flush[0][0] == direct_reset[0][0]

    # G4.3: Direct log2_g bypass cancellation wall:
    # (i) absorption regime (0 < eta <= u/2, k >= 1): quantGrid = 1, 100% relative error
    for k_bits in (1, 7, 10, 23):
        u = Fraction(1, 2**k_bits)
        for eta in (u / 2, u / 4, u / 10):
            qg = quant_grid(u, q(1) - eta)
            assert qg == q(1)
            assert rabs(qg - (q(1) - eta)) / eta == q(1)
        # (ii) unabsorbed midpoint regime (u/2 <= eta < 1/2): exact half-ULP error u/2 -> (u/2)/eta = u * 1/(2*eta)
        for m in (1, 2, 3):
            eta_mid = Fraction(2 * m - 1) * (u / 2)
            if eta_mid < q(1, 2):
                qg_mid = quant_grid(u, q(1) - eta_mid)
                err_mid = rabs(qg_mid - (q(1) - eta_mid))
                assert err_mid == u / 2
                assert (err_mid / eta_mid) / u == q(1) / (2 * eta_mid)
    assert Fraction(1) / (2 * Fraction(1, 10**7)) == Fraction(5_000_000)
    # Negative control: k=0, eta=1/2 -> qRoundEven(1/2) = 0 != 1 (proving k >= 1 is necessary!)
    assert quant_grid(q(1), q(1) - q(1, 2)) == q(0) != q(1)


# ---------------------------------------------------------------------------
# Group 5 (W3-1B): Roofline_C_bw Scalar Self-Cancellation & s_bw Separation
# ---------------------------------------------------------------------------


def dense_roofline_power(B: Fraction, s_bw: Fraction, s_comp: Fraction, a: Fraction, b: Fraction) -> Fraction:
    return B / ((s_bw * a) ** 2 + (s_comp * b * B) ** 2)


def verify_group5() -> None:
    # G5.1: Scalar bw_scale self-cancellation for p in {1, 2, 3}
    for p in (1, 2, 3):
        for c in (q(1, 3), q(7, 5), q(10)):
            B1, T1 = q(8), q(5, 2)
            B2, T2 = q(16), q(7, 2)
            lhs = (B1 / ((c * T1) ** p)) < (B2 / ((c * T2) ** p))
            rhs = (B1 / (T1**p)) < (B2 / (T2**p))
            assert lhs == rhs

    # G5.2: Dense hypot knee + non-degenerate (s_bw, s_comp) reversal + 2-point Cramer
    s_bw, s_comp, a, b = q(4), q(1), q(16), q(1)
    B_star = (s_bw * a) / (s_comp * b)
    peak = q(1) / (2 * s_bw * s_comp * a * b)
    assert dense_roofline_power(B_star, s_bw, s_comp, a, b) == peak
    for B_try in (q(1), q(8), q(32), q(128)):
        assert dense_roofline_power(B_try, s_bw, s_comp, a, b) < peak

    # Reversal witness: B=64 beats B=8 at (4,1), B=8 beats B=64 at (1,2)
    assert dense_roofline_power(q(8), q(4), q(1), q(16), q(1)) < dense_roofline_power(q(64), q(4), q(1), q(16), q(1))
    assert dense_roofline_power(q(64), q(1), q(2), q(16), q(1)) < dense_roofline_power(q(8), q(1), q(2), q(16), q(1))

    # 2-point identifiability + negative control collinear det=0
    tb1, tc1, tb2, tc2 = q(10), q(2), q(10), q(8)
    s_bw2_true, s_comp2_true = q(9, 4), q(5, 3)
    det = tb1 * tc2 - tb2 * tc1
    assert det != 0
    y1 = s_bw2_true * tb1 + s_comp2_true * tc1
    y2 = s_bw2_true * tb2 + s_comp2_true * tc2
    assert (y1 * tc2 - y2 * tc1) / det == s_bw2_true
    assert (tb1 * y2 - tb2 * y1) / det == s_comp2_true
    # Negative control: collinear probes give det == 0 and distinct (s_bw^2, s_comp^2) produce identical (y1, y2)
    tb2_bad, tc2_bad = 2 * tb1, 2 * tc1
    assert tb1 * tc2_bad - tb2_bad * tc1 == 0
    assert (s_bw2_true + tc1) * tb1 + (s_comp2_true - tb1) * tc1 == y1
    assert (s_bw2_true + tc1) * tb2_bad + (s_comp2_true - tb1) * tc2_bad == 2 * y1


# ---------------------------------------------------------------------------
# Group 6 (W3-12B + W3-6A): D16CW/RM(2,4), Free True E8 Parity, H4 600-Cell
# ---------------------------------------------------------------------------


def golden_mul(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    return (x[0] * y[0] + x[1] * y[1], x[0] * y[1] + x[1] * y[0] + x[1] * y[1])


def golden_add(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    return (x[0] + y[0], x[1] + y[1])


def golden_norm_sq4(v: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    acc = (0, 0)
    for c in v:
        acc = golden_add(acc, golden_mul(c, c))
    return acc


def verify_group6() -> None:
    # G6.1: Flat mask LUT refutation
    lut_bytes = lambda d, b_tot, k_sign: (d // 8) * (1 << (b_tot - k_sign))
    assert lut_bytes(8, 12, 7) == 32
    assert lut_bytes(8, 13, 7) == 64
    for k_sign in range(16):
        assert lut_bytes(16, 24, k_sign) >= 1024
        assert lut_bytes(16, 26, k_sign) >= 4096
    assert lut_bytes(16, 24, 11) == 16384
    for k_mask in range(7):
        assert Fraction(11 + k_mask, 16) < Fraction(3, 2)
    assert 1 + 28 == 29 and 29 + 35 == 64 and 24 + 8 == 32

    # G6.2: Exhaustive check over all 2^16 = 65,536 (s, m) pairs for E8CW parity!
    parity_count = 0
    for s_mask in range(256):
        s_par = bin(s_mask).count("1") & 1
        for m_mask in range(256):
            m_par = bin(m_mask).count("1") & 1
            vec = [
                (1 - 2 * ((s_mask >> i) & 1)) * (1 + 2 * ((m_mask >> i) & 1))
                for i in range(8)
            ]
            assert (sum(vec) % 4 == 0) == (s_par == m_par)
            if s_par == m_par:
                parity_count += 1
    assert parity_count == 32768
    # Check exact minimum distance from origin-adjacent codeword (1,1,...,1)
    y0 = [1] * 8
    dmin_parity = 10**9
    dmin_unconstrained = 10**9
    for s_mask in range(256):
        s_par = bin(s_mask).count("1") & 1
        for m_mask in range(256):
            if s_mask == 0 and m_mask == 0:
                continue
            m_par = bin(m_mask).count("1") & 1
            vec = [
                (1 - 2 * ((s_mask >> i) & 1)) * (1 + 2 * ((m_mask >> i) & 1))
                for i in range(8)
            ]
            d2 = sum((a - b) * (a - b) for a, b in zip(y0, vec))
            if d2 < dmin_unconstrained:
                dmin_unconstrained = d2
            if s_par == m_par and d2 < dmin_parity:
                dmin_parity = d2
    assert dmin_parity == 8, "Parity-locked E8CW must achieve exact d_min^2 = 8"
    assert dmin_unconstrained == 4, "Negative control: unconstrained E8CW collapses to d_min^2 = 4"

    # G6.3: Exact 120-vertex 600-cell Z[phi] enumeration + unique 3-shell (16, 120, 120)
    g0, g1, g2, gphi, gphi_inv = (0, 0), (1, 0), (2, 0), (0, 1), (-1, 1)
    neg = lambda x: (-x[0], -x[1])
    verts: set[tuple[tuple[int, int], ...]] = set()
    # 8 axis vertices
    for pos in range(4):
        for sgn in (g2, neg(g2)):
            v = [g0, g0, g0, g0]
            v[pos] = sgn
            verts.add(tuple(v))
    # 16 hypercube vertices
    for mask in range(16):
        verts.add(tuple(neg(g1) if (mask >> i) & 1 else g1 for i in range(4)))
    # 96 even-permutation golden vertices
    even_perms = [
        (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2),
        (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0),
        (2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1),
        (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0),
    ]
    base_golden = (gphi, g1, gphi_inv, g0)
    for perm in even_perms:
        for mask in range(8):
            signed = [
                neg(base_golden[0]) if (mask & 1) else base_golden[0],
                neg(base_golden[1]) if (mask & 2) else base_golden[1],
                neg(base_golden[2]) if (mask & 4) else base_golden[2],
                g0,
            ]
            verts.add(tuple(signed[p] for p in perm))
    assert len(verts) == 120
    for v in verts:
        assert golden_norm_sq4(v) == (4, 0)
    # Unique sorted 3-shell decomposition of 256 from {8, 16, 24, 120}
    shells = [8, 16, 24, 120]
    sols = [(a, b, c) for a in shells for b in shells for c in shells if a <= b <= c and a + b + c == 256]
    assert sols == [(16, 120, 120)]
    assert 30 * 4 + 8 == 128 and 30 * 128 * 4 == 15360 <= 16384 < 30 * 128 * 8


# ---------------------------------------------------------------------------
# Group 7 (P4A-1b): GDN-Fovea Fast-Head Floor, Forget-Faster & Crossover
# ---------------------------------------------------------------------------


def verify_group7() -> None:
    steady = lambda c, g, b: (c / (Fraction(4) ** b)) / (1 - g * g)
    assert steady(q(3), q(0), 8) == q(3) / (Fraction(4) ** 8)
    assert steady(q(3), q(0), 8) < steady(q(3), q(9, 10), 8)
    assert steady(q(3), q(9, 10), 4) == 256 * steady(q(3), q(9, 10), 8)
    # Forget-Faster collapse
    assert (q(9, 10) ** 10) < q(2, 5)
    assert (q(9, 10) ** 20) < q(2, 5) * (q(9, 10) ** 10)
    # Exact crossovers: Qwen3.5-4B (6400/3) and Qwen4-35B (12800/3)
    B_4b = Fraction(24 * 32 * 128 * 128) * q(25, 16)
    kv_4b = Fraction(8 * 2 * 4 * 256) * q(9, 16)
    B_35b = Fraction(30 * 32 * 128 * 128) * q(25, 16)
    kv_35b = Fraction(10 * 2 * 2 * 256) * q(9, 16)
    assert B_4b / kv_4b == q(6400, 3)
    assert B_35b / kv_35b == q(12800, 3)
    # Negative control: L > m* drops GDN share strictly below 1/2
    L_over = q(6401, 3)
    assert B_4b / (B_4b + L_over * kv_4b) < q(1, 2)


# ---------------------------------------------------------------------------
# Group 8 (P5B-1): Localized-Burst Blindness vs Sliding min_window_margin
# ---------------------------------------------------------------------------


def order_stat(m: list[Fraction], k: int) -> Fraction:
    return sorted(m)[k]


def min_window_margin(m: list[Fraction], w: int) -> Fraction:
    means = [sum(m[t : t + w], Fraction(0)) / Fraction(w) for t in range(len(m) - w + 1)]
    return min(means)


def verify_group8() -> None:
    assert q(16, 1500) < q(1, 20) and 16 <= 75
    m_clean = [q(10)] * 20
    m_corr = [q(-100) if 5 <= i < 7 else q(10) for i in range(20)]
    for k in range(20):
        for theta in (q(-101), q(-100), q(0), q(10), q(11)):
            lhs = theta <= order_stat(m_corr, k)
            rhs = sum(1 for x in m_corr if x < theta) <= k
            assert lhs == rhs
    assert order_stat(m_corr, 2) == q(10) == order_stat(m_clean, 2)
    assert min_window_margin(m_corr, 2) == q(-100) < q(10) == min_window_margin(m_clean, 2)

    # Non-constant clean-vs-corrupted (k - |I|)-th order-statistic shift bound (G8.1 Conj 2)
    m_nonconst_clean = [q(i + 1) for i in range(20)]
    m_nonconst_corr = [q(-100) if 5 <= i < 7 else m_nonconst_clean[i] for i in range(20)]
    for k in range(2, 20):
        assert order_stat(m_nonconst_clean, k - 2) <= order_stat(m_nonconst_corr, k)

    # Negative control: scattered-error dilution raises min_window_margin from 0 to 5
    m_burst = [q(0) if i < 2 else q(10) for i in range(6)]
    m_scat = [q(0) if i in (0, 3) else q(10) for i in range(6)]
    assert min_window_margin(m_burst, 2) == q(0)
    assert min_window_margin(m_scat, 2) == q(5)
    assert min_window_margin(m_burst, 2) < min_window_margin(m_scat, 2)


# ---------------------------------------------------------------------------
# Group 9 (P5B-3): PoTAS Exceedance-Quantile Affine Equivariance
# ---------------------------------------------------------------------------


def interp_tail_quantile(S: list[Fraction], N: Fraction, u: Fraction) -> Fraction:
    M = len(S) - 1
    pos = rclamp(u * N - q(1, 2), q(0), Fraction(M))
    lo = min(max(0, q_floor(pos)), M)
    hi = min(lo + 1, M)
    frac = pos - Fraction(lo)
    return (1 - frac) * S[lo] + frac * S[hi]


def wls_fit(w: list[Fraction], x: list[Fraction], y: list[Fraction]) -> tuple[Fraction, Fraction]:
    sw = sum(w, Fraction(0))
    mx = sum((wi * xi for wi, xi in zip(w, x)), Fraction(0)) / sw
    my = sum((wi * yi for wi, yi in zip(w, y)), Fraction(0)) / sw
    var_x = sum((wi * (xi - mx) * (xi - mx) for wi, xi in zip(w, x)), Fraction(0))
    cov_xy = sum((wi * (xi - mx) * (yi - my) for wi, xi, yi in zip(w, x, y)), Fraction(0))
    slope = cov_xy / var_x
    intercept = my - slope * mx
    return (slope, intercept)


def verify_group9() -> None:
    w = [q(1)] * 4
    x_raw = [q(1) - (Fraction(r) + q(1, 2)) / 1000 for r in range(4)]
    y_raw = [q(1) - (Fraction(r) + q(1, 2)) / 100 for r in range(4)]
    # Negative control 1: raw equal-rank matching fits spurious (10, -9)!
    assert wls_fit(w, x_raw, y_raw) == (q(10), q(-9))

    # PoTAS shared exceedance grid recovers exact (1, 0) on Fin 41 & Fin 10
    u_grid = [q(m + 1, 100) for m in range(4)]
    S_A = [q(1) - (Fraction(r) + q(1, 2)) / 1000 for r in range(41)]
    S_B = [q(1) - (Fraction(r) + q(1, 2)) / 100 for r in range(10)]
    x_potas = [interp_tail_quantile(S_A, q(1000), u) for u in u_grid]
    y_potas = [interp_tail_quantile(S_B, q(100), u) for u in u_grid]
    assert wls_fit(w, x_potas, y_potas) == (q(1), q(0))

    # Affine equivariance check (a = 7/3, b = -5/4)
    a_true, b_true = q(7, 3), q(-5, 4)
    S_B_aff = [a_true * s + b_true for s in S_B]
    y_aff = [interp_tail_quantile(S_B_aff, q(100), u) for u in u_grid]
    assert wls_fit(w, x_potas, y_aff) == (a_true, b_true)

    # Negative control 2: truncated Fin 40 buffer clamps u=0.04 on N=1000 and breaks exact slope=1!
    S_A_trunc = S_A[:40]
    x_trunc = [interp_tail_quantile(S_A_trunc, q(1000), u) for u in u_grid]
    slope_trunc, _ = wls_fit(w, x_trunc, y_potas)
    assert slope_trunc != q(1), "Truncated Fin 40 tail buffer must distort PoTAS slope at u=0.04"


# ---------------------------------------------------------------------------
# Group 10 (P6B): Hyperbolic-Aging BoPF & Hetero Comparative-Advantage Makespan
# ---------------------------------------------------------------------------


def verify_group10() -> None:
    # G10.1: Clamped linear aging collapse vs hyperbolic aging strict ordering + overtaking
    lin_age = lambda e, emin, alpha, w: rmax(emin, e - alpha * w)
    hyp_age = lambda e, T, w: e / (1 + w / T)
    assert lin_age(q(10), q(1), q(2), q(10)) == q(1) == lin_age(q(20), q(1), q(2), q(10))
    assert q(0) < hyp_age(q(10), q(30), q(1000)) < hyp_age(q(20), q(30), q(1000))
    # Overtaking threshold: e_small=10, e_big=40, T=30 => threshold = 30*(4-1) = 90
    assert hyp_age(q(40), q(30), q(90)) == hyp_age(q(10), q(30), q(0))
    assert hyp_age(q(40), q(30), q(91)) < hyp_age(q(10), q(30), q(0))

    # BoPF promotion band mirroring bopfBand in Lean: both jump & wait triggers + fresh/disabled controls
    def bopf_band(jumps: int, max_jumps: int, w: Fraction, max_wait: Fraction) -> int:
        if (0 < max_jumps and max_jumps <= jumps) or (0 < max_wait and max_wait <= w):
            return 0
        return 1

    # Jump trigger (w = 0 < max_wait)
    assert bopf_band(3, 3, q(0), q(60)) == 0 < bopf_band(2, 3, q(59), q(60)) == 1
    # Wait-time trigger (jumps = 0 < max_jumps)
    assert bopf_band(0, 3, q(60), q(60)) == 0 < bopf_band(2, 3, q(59), q(60)) == 1
    # Negative control: disabled caps (max_jumps=0 or max_wait=0) never trigger promotion on their own
    assert bopf_band(10, 0, q(100), q(0)) == 1
    assert bopf_band(0, 0, q(60), q(60)) == 0 and bopf_band(10, 0, q(59), q(60)) == 1

    # G10.2 & G10.3: 3-job discrete bin-packing counterexample vs fractional prefix optimality!
    cA = [q(22), q(29), q(24)]
    cG = [q(35), q(38), q(6)]
    ratios = [cG[i] / cA[i] for i in range(3)]
    assert ratios[0] > ratios[1] > ratios[2]

    def makespan(x: list[Fraction]) -> Fraction:
        return rmax(
            sum((x[i] * cA[i] for i in range(3)), Fraction(0)),
            sum(((1 - x[i]) * cG[i] for i in range(3)), Fraction(0)),
        )

    # Non-prefix discrete schedule {1} -> A, {0,2} -> G gives makespan 41
    ms_nonpref = makespan([q(0), q(1), q(0)])
    assert ms_nonpref == q(41)
    # All 4 discrete prefix splits achieve >= 44!
    prefix_ms = [makespan([q(1) if i < k else q(0) for i in range(3)]) for k in range(4)]
    assert prefix_ms == [q(79), q(44), q(51), q(75)]
    assert min(prefix_ms) == q(44) > ms_nonpref
    # Fractional prefix split: x = [1, x1, 0] balancing 22 + 29*x1 = 38*(1-x1) + 6 => 67*x1 = 22 => x1 = 22/67
    x_frac = [q(1), q(22, 67), q(0)]
    ms_frac = makespan(x_frac)
    assert ms_frac == q(2112, 67)  # ~31.52 < 41 < 44
    assert ms_frac < ms_nonpref
    # 1-item rounding bound holds: min(prefix(1)=44, prefix(2)=51) = 44 <= ms_frac + min(29, 38) = 2112/67 + 29
    assert min(prefix_ms[1], prefix_ms[2]) <= ms_frac + rmin(cA[1], cG[1])


# ---------------------------------------------------------------------------
# Group 11 (Notes L1-L3): int8_ef4 Moments, Sticky-Error Monad, 2-Way Block-LDLQ
# ---------------------------------------------------------------------------


def ef4_lo(d: int, k: int) -> Fraction:
    if k == -7:
        return q(-1, 2)
    return rmax(q(-1, 2), q(2 * k - 1, 2 * d))


def ef4_hi(d: int, k: int) -> Fraction:
    if k == 7:
        return q(1, 2)
    return rmin(q(1, 2), q(2 * k + 1, 2 * d))


def ef4_alpha(gamma: Fraction, d: int) -> Fraction:
    cross = Fraction(0)
    for k in range(-7, 8):
        a, b = ef4_lo(d, k), ef4_hi(d, k)
        if a < b:
            cross += (gamma * q(k, d)) * ((b * b - a * a) / 2)
    return 12 * cross


def ef4_mse(gamma: Fraction, d: int) -> Fraction:
    mse = Fraction(0)
    for k in range(-7, 8):
        a, b = ef4_lo(d, k), ef4_hi(d, k)
        if a < b:
            rhat = gamma * q(k, d)
            da, db = a - rhat, b - rhat
            mse += (db**3 - da**3) / 3
    return mse


def verify_group11() -> None:
    # L1: Exact int8_ef4 moments + strict MSE dominance + negative control gamma=19/20
    assert ef4_alpha(q(1), 14) == q(393, 392) > q(1)
    assert ef4_alpha(q(1), 15) == q(224, 225) < q(1)
    m15 = ef4_mse(q(1), 15)
    m14_opt = ef4_mse(q(131, 132), 14)
    m14_1 = ef4_mse(q(1), 14)
    m14_95 = ef4_mse(q(19, 20), 14)
    assert m15 == q(1, 2700)
    assert m14_opt == q(29, 68992)
    assert m14_1 == q(1, 2352)
    assert m14_95 == q(269, 470400)
    assert m15 < m14_opt < m14_1 < m14_95
    # Verify global quadratic optimality over dense rational grid
    for num in range(80, 121):
        g = q(num, 100)
        assert m14_opt <= ef4_mse(g, 14)
        assert m15 <= ef4_mse(g, 15)

    # L2: Sticky-error monad reversibility + negative control unsafeConsume poisoning
    accept = lambda state, tok: (tok % 2 == 0)
    step = lambda state, tok: state + tok

    def unsafe_consume(st: tuple[str, int, tuple[int, ...]], tok: int) -> tuple[str, int, tuple[int, ...]]:
        if st[0] == "poisoned":
            return st
        if accept(st[1], tok):
            return ("ok", step(st[1], tok), (st[1],) + st[2])
        return ("poisoned", 0, ())

    def rollback_n(k: int, st: tuple[str, int, tuple[int, ...]]) -> tuple[str, int, tuple[int, ...]]:
        for _ in range(k):
            if st[0] == "poisoned":
                return st
            if st[2]:
                st = ("ok", st[2][0], st[2][1:])
        return st

    init_st = ("ok", 10, (5,))
    # Safe try sequence with mixed valid/invalid tokens
    st = init_st
    accepted = 0
    for tok in (2, 3, 4, 7, 6, 1):
        if accept(st[1], tok):
            st = ("ok", step(st[1], tok), (st[1],) + st[2])
            accepted += 1
    assert accepted == 3
    assert rollback_n(accepted, st) == init_st
    # Negative control: unsafe_consume on invalid token 3 transitions into absorbing poisoned state
    st_bad = unsafe_consume(init_st, 3)
    assert st_bad[0] == "poisoned"
    for k in range(10):
        assert rollback_n(k, st_bad) == st_bad != init_st

    # L3: 2-way Block-LDLQ exact Schur difference + negative control witnesses
    j_fwd = lambda h0, h1, c, v0, v1: v0 * (h0 - c * c / h1) + v1 * h1
    j_bwd = lambda h0, h1, c, v0, v1: v0 * h0 + v1 * (h1 - c * c / h0)
    j_2w = lambda h0, h1, c, v0, v1: rmin(j_fwd(h0, h1, c, v0, v1), j_bwd(h0, h1, c, v0, v1))
    for args in [(q(4), q(1), q(1), q(4), q(1)), (q(1), q(4), q(1), q(1), q(4)), (q(3), q(5), q(2), q(7), q(2))]:
        h0, h1, c, v0, v1 = args
        assert j_fwd(*args) - j_bwd(*args) == (c * c / (h0 * h1)) * (v1 * h1 - v0 * h0)
        assert j_2w(*args) <= j_fwd(*args) and j_2w(*args) <= j_bwd(*args)
    assert j_2w(q(4), q(1), q(1), q(4), q(1)) < j_bwd(q(4), q(1), q(1), q(4), q(1))
    assert j_2w(q(1), q(4), q(1), q(1), q(4)) < j_fwd(q(1), q(4), q(1), q(1), q(4))


def main() -> int:
    audit_zero_float_self()
    checks = [
        ("Group 1 (W3-2A+2B PrefixCode & Q4 Bulk-LB)", verify_group1),
        ("Group 2 (W3-11B+P9A-2 M-RoPE, VarB1, Clamping, Nyquist)", verify_group2),
        ("Group 3 (W3-5A Superlevel Trie & Distinct-Sibling Guard)", verify_group3),
        ("Group 4 (W3-9A LogScaleIsometry & Direct log2_g Bypass)", verify_group4),
        ("Group 5 (W3-1B Roofline_C_bw Cancellation & s_bw Separation)", verify_group5),
        ("Group 6 (W3-12B+6A D16CW, Free True E8 Parity, H4 600-Cell)", verify_group6),
        ("Group 7 (P4A-1b GDN-Fovea Floor, Forget-Faster & Crossover)", verify_group7),
        ("Group 8 (P5B-1 Global Quantile Blindness vs min_window_margin)", verify_group8),
        ("Group 9 (P5B-3 PoTAS Exceedance Affine Equivariance)", verify_group9),
        ("Group 10 (P6B Hyperbolic BoPF & Hetero Makespan)", verify_group10),
        ("Group 11 (Notes L1-L3 int8_ef4, Sticky Monad, 2-Way Block-LDLQ)", verify_group11),
    ]
    for label, fn in checks:
        fn()
        print(f"[PASS] {label}")
    print("ALL 11 GROUPS + NEGATIVE CONTROLS PASSED (ZERO-FLOAT EXACT Q)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
