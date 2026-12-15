#!/usr/bin/env python3
"""Pure-stdlib exact-Q verifier & negative-control harness for `lean4_steal_pivots` (fs-eb77).

Strictly zero floating-point arithmetic (self-audited via Python AST + exact Fraction/int math).
Run with:
    python3 -S -B research/lean4-companions/lean4_steal_pivots/verify_steal_pivots_exact_q.py
"""
from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys


def assert_zero_floats_in_self() -> None:
    """AST-check that this verifier contains zero float literals, float() calls, or float imports."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_modules = {"math", "numpy", "scipy", "sympy", "mpmath", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal forbidden: {node.value}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError("float() call forbidden")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_modules:
                    raise AssertionError(f"Forbidden import: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_modules:
                raise AssertionError(f"Forbidden import-from: {node.module}")


def vdot(a: list[Fraction], b: list[Fraction]) -> Fraction:
    assert len(a) == len(b)
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def vnorm2(a: list[Fraction]) -> Fraction:
    return vdot(a, a)


def vsum4(a: list[Fraction]) -> Fraction:
    return sum((x * x * x * x for x in a), Fraction(0))


# ---------------------------------------------------------------------------
# Family 1: TurboQuant (Q3_LM + 1b QJL) vs 0-Bit gamma_K* (fs-59y2)
# ---------------------------------------------------------------------------

def var_bare0(d: int, D: Fraction, sig2: Fraction) -> Fraction:
    return (D * (1 - D) - sig2) / Fraction(d - 1)


def var_gamma_star0(d: int, D: Fraction, sig2: Fraction) -> Fraction:
    return (D * (1 - D) - sig2) / (((1 - D) ** 2) * Fraction(d - 1))


def var_tq0(d: int, D: Fraction, sig2: Fraction, c_qjl: Fraction) -> Fraction:
    return (c_qjl * D - var_bare0(d, D, sig2)) / Fraction(d)


def mse_bare(d: int, D: Fraction, sig2: Fraction, s2: Fraction) -> Fraction:
    return s2 * (D * D + sig2) + (1 - s2) * var_bare0(d, D, sig2)


def mse_gamma_star(d: int, D: Fraction, sig2: Fraction, s2: Fraction) -> Fraction:
    return s2 * (sig2 / ((1 - D) ** 2)) + (1 - s2) * var_gamma_star0(d, D, sig2)


def mse_tq(d: int, D: Fraction, sig2: Fraction, s2: Fraction, c_qjl: Fraction) -> Fraction:
    return (c_qjl * D - mse_bare(d, D, sig2, s2)) / Fraction(d)


def verify_family1() -> int:
    # 1a. Exact rational Lloyd-Max orthogonal decomposition witness:
    # k = [1, 0], k_hat = [16/25, 12/25] -> D = 9/25, <k_hat, k - k_hat> = 0
    k = [Fraction(1), Fraction(0)]
    k_hat = [Fraction(16, 25), Fraction(12, 25)]
    res = [a - b for a, b in zip(k, k_hat)]
    D = vnorm2(res)
    assert vnorm2(k) == 1
    assert vdot(k_hat, res) == 0
    assert D == Fraction(9, 25)
    assert vnorm2(k_hat) == 1 - D
    assert vdot(k, k_hat) == 1 - D
    e_perp = [b - (1 - D) * a for a, b in zip(k, k_hat)]
    assert vdot(k, e_perp) == 0
    assert vnorm2(e_perp) == D * (1 - D)
    gk = Fraction(1, 1) / (1 - D)
    k_deb = [gk * b for b in k_hat]
    assert vdot(k, k_deb) == 1
    assert vnorm2([b - a for a, b in zip(k, k_deb)]) == D / (1 - D)

    # 1b & 1c. Exact Q3_LM / Q4_LM distractor variance inflation & iso-bit Q4 dominance
    D3 = Fraction(34542, 1_000_000)
    D4 = Fraction(9497, 1_000_000)
    c_lo = Fraction(223, 142)  # Archimedes lower bound on pi/2
    c_hi = Fraction(11, 7)     # Archimedes upper bound on pi/2

    for d in (64, 128, 256):
        for D_val in (Fraction(1, 100), D4, D3, Fraction(3, 10)):
            for frac in (Fraction(0), Fraction(1, 4), Fraction(1, 2)):
                s2 = frac * D_val * (1 - D_val)
                assert var_gamma_star0(d, D_val, s2) < var_tq0(d, D_val, s2, c_lo)

    assert Fraction(149, 100) * var_gamma_star0(128, D3, Fraction(0)) < var_tq0(128, D3, Fraction(0), c_lo)
    assert Fraction(160, 100) * var_bare0(128, D3, Fraction(0)) < var_tq0(128, D3, Fraction(0), c_lo)
    assert Fraction(558, 100) * var_gamma_star0(128, D4, Fraction(0)) < var_tq0(128, D3, Fraction(0), c_lo)

    # Needle (s2 = 1) mseTQ checks matching thm1c: s2=0 link, positivity, iff crossover, >2.16x kill
    for sig3 in (Fraction(0), Fraction(586, 1_000_000), Fraction(1, 1000), D3 * (1 - D3)):
        assert mse_tq(128, D3, sig3, Fraction(0), c_lo) == var_tq0(128, D3, sig3, c_lo)
        assert mse_tq(128, D3, sig3, Fraction(1), c_lo) > 0
    for sig3, sig4 in (
        (Fraction(1, 1000), Fraction(18, 100_000)),
        (Fraction(586, 1_000_000), Fraction(180, 1_000_000)),
    ):
        assert Fraction(216, 100) * mse_gamma_star(128, D4, sig4, Fraction(1)) < mse_tq(
            128, D3, sig3, Fraction(1), c_lo
        )
        assert (mse_gamma_star(128, D4, sig4, Fraction(1)) < mse_tq(128, D3, sig3, Fraction(1), c_lo)) == (
            128 * sig4 < ((1 - D4) ** 2) * (c_lo * D3 - (D3 * D3 + sig3))
        )

    # Needle crossover check at s2 = 1 (gamma_K* vs bare Q3_LM)
    sig2_win = Fraction(586, 1_000_000)
    assert sig2_win * (2 - D3) < D3 * ((1 - D3) ** 2)
    assert mse_gamma_star(128, D3, sig2_win, Fraction(1)) < mse_bare(128, D3, sig2_win, Fraction(1))

    # NEGATIVE CONTROL 1a: High distortion D = 2/5 > 1 - 2/pi -> 1b QJL beats 0b gamma_K*
    assert var_tq0(128, Fraction(2, 5), Fraction(0), c_hi) < var_gamma_star0(128, Fraction(2, 5), Fraction(0))

    # NEGATIVE CONTROL 1b: On orthogonal distractors (s2 = 0), bare Q_b beats gamma_K* (variance slightly inflated)
    assert mse_bare(128, D3, Fraction(0), Fraction(0)) < mse_gamma_star(128, D3, Fraction(0), Fraction(0))

    return 2


# ---------------------------------------------------------------------------
# Family 2: Positive SplitZip-Top15-Sentinel (fs-8mfo / fs-ppfk)
# ---------------------------------------------------------------------------

def sz15_encode(dict15: list[int], w: int) -> tuple[int, int, int | None]:
    assert len(dict15) == 15
    exp = (w // 128) % 256
    sm = ((w // 32768) % 2) * 128 + (w % 128)
    for idx, val in enumerate(dict15):
        if val == exp:
            return (idx, sm, None)
    return (15, sm, exp)


def sz15_decode(dict15: list[int], rec: tuple[int, int, int | None]) -> int:
    nib, sm, esc = rec
    exp = dict15[nib] if nib < 15 else (esc if esc is not None else 0)
    return (sm // 128) * 32768 + exp * 128 + (sm % 128)


def sz15_bits(c_esc: Fraction, eps15: Fraction) -> Fraction:
    return Fraction(12) + c_esc * eps15


def verify_family2() -> int:
    # 2a. Exhaustive 0.0 ULP bit-exact round-trip across ALL 65,536 BF16 words!
    dict_with_zero = [0, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 255]
    for w in range(65536):
        rec = sz15_encode(dict_with_zero, w)
        assert 0 <= rec[0] <= 15 and 0 <= rec[1] < 256
        assert rec[2] is None or (0 <= rec[2] < 256)
        assert sz15_decode(dict_with_zero, rec) == w
        if ((w // 128) % 256) == 0:
            assert rec[0] < 15 and rec[2] is None
    # Explicit +0.0 and -0.0 checks
    assert sz15_encode(dict_with_zero, 0)[0] == 0
    assert sz15_encode(dict_with_zero, 32768)[0] == 0

    # 2b. Zero-immunity across p0 in [0, 1] and 1.30x preservation at top15_cov >= 98.5%
    eps_nz = Fraction(3, 200)
    for p0 in (Fraction(0), Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(1)):
        bits = sz15_bits(Fraction(16), (1 - p0) * eps_nz)
        assert Fraction(16) / bits > Fraction(13, 10)
        assert Fraction(16) / sz15_bits(Fraction(16), Fraction(0)) == Fraction(4, 3)

    # 2c. Exact storage crossovers vs LoomKV v1 (11 + 8*e7) and SplitZip Top-16 (12 + 24*e16)
    for e7, e15, e16 in (
        (Fraction(2, 10), Fraction(1, 100), Fraction(1, 200)),
        (Fraction(5, 100), Fraction(2, 100), Fraction(1, 100)),
    ):
        lhs_loom = sz15_bits(Fraction(16), e15) < Fraction(11) + 8 * e7
        rhs_loom = Fraction(1, 8) < e7 - 2 * e15
        assert lhs_loom == rhs_loom
        lhs_sz16 = sz15_bits(Fraction(16), e15) < Fraction(12) + 24 * e16
        rhs_sz16 = 2 * e15 < 3 * e16
        assert lhs_sz16 == rhs_sz16

    # NEGATIVE CONTROL 2: Excluding 0x00 from dict[0..14] breaks 1.30x at p0 = 10%
    dict_no_zero = [120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134]
    rec0 = sz15_encode(dict_no_zero, 0)
    assert rec0[0] == 15 and rec0[2] == 0
    ratio_no_zero = Fraction(16) / sz15_bits(Fraction(16), Fraction(1, 10))
    assert ratio_no_zero == Fraction(20, 17)
    assert ratio_no_zero < Fraction(13, 10)

    return 1


# ---------------------------------------------------------------------------
# Family 3: Zero-LUT Progressive OSQ-(4+4+2) 2-Term SDOT & Rep-Tile (fs-sh6e)
# ---------------------------------------------------------------------------

def osq_mid(R: Fraction, b: int, u: int) -> Fraction:
    w = (2 * R) / Fraction(1 << b)
    return -R + Fraction(2 * u + 1) * (w / 2)


def verify_family3() -> int:
    # 3a. Exhaustive 1024-level bit-plane identity & int8 bounds
    for c0 in range(16):
        for c1 in range(16):
            u8 = 16 * c0 + c1
            b_hi = u8 - 128
            assert -128 <= b_hi <= 127
            for c2 in range(4):
                u10 = 4 * u8 + c2
                assert 2 * u10 - 1023 == 8 * b_hi + 2 * c2 + 1

    # Exact 2-term split-query SDOT inner-product check across sample vectors
    R = Fraction(7, 3)
    s_hi = Fraction(1, 127)
    s_lo = Fraction(1, 32258)
    q_hi = [120, -85, 42, -127, 0, 63, -19, 99]
    q_lo = [-64, 127, -127, 15, 88, -33, 102, -45]
    planes = [(0, 0, 0), (15, 15, 3), (7, 8, 2), (12, 3, 1), (3, 14, 0), (9, 9, 3), (1, 0, 1), (14, 7, 2)]
    q = [s_hi * a + s_lo * b for a, b in zip(q_hi, q_lo)]
    x8 = [osq_mid(R, 8, 16 * c0 + c1) for (c0, c1, _) in planes]
    x10 = [osq_mid(R, 10, 4 * (16 * c0 + c1) + c2) for (c0, c1, c2) in planes]
    bhi = [16 * c0 + c1 - 128 for (c0, c1, _) in planes]
    pc2 = [c2 for (_, _, c2) in planes]
    dot_qh_bhi = sum(a * b for a, b in zip(q_hi, bhi))
    dot_ql_bhi = sum(a * b for a, b in zip(q_lo, bhi))
    dot_qh_c2 = sum(a * b for a, b in zip(q_hi, pc2))
    dot_ql_c2 = sum(a * b for a, b in zip(q_lo, pc2))
    q_sum = sum(q, Fraction(0))
    assert vdot(q, x8) == (R / 256) * (2 * (s_hi * dot_qh_bhi + s_lo * dot_ql_bhi) + q_sum)
    assert vdot(q, x10) == (R / 1024) * (
        8 * (s_hi * dot_qh_bhi + s_lo * dot_ql_bhi)
        + 2 * (s_hi * dot_qh_c2 + s_lo * dot_ql_c2)
        + q_sum
    )

    # 3b. Scale separation 1/64516 < 1/1024 < 1/254
    assert 63 * Fraction(1, 64516) < Fraction(1, 1024)
    assert 4 * Fraction(1, 1024) < Fraction(1, 254)
    assert 254 * Fraction(1, 64516) == Fraction(1, 254)

    # 3c. Exact rep-tile centroid conservation across 4 -> 8 -> 10
    for u4 in range(16):
        mids8 = [osq_mid(R, 8, 16 * u4 + k) for k in range(16)]
        assert sum(mids8, Fraction(0)) / 16 == osq_mid(R, 4, u4)
        mids10 = [osq_mid(R, 10, 64 * u4 + k) for k in range(64)]
        assert sum(mids10, Fraction(0)) / 64 == osq_mid(R, 4, u4)

    # NEGATIVE CONTROL 3: Pointwise error is NOT monotone at a coarse 4-bit midpoint (all 256 8-bit cells!)
    x_mid = osq_mid(R, 4, 5)
    err4 = abs(x_mid - osq_mid(R, 4, 5))
    err8_lo = abs(x_mid - osq_mid(R, 8, 16 * 5 + 7))
    err8_hi = abs(x_mid - osq_mid(R, 8, 16 * 5 + 8))
    assert err4 == 0 and err8_lo == R / 256 and err8_hi == R / 256 and err4 < err8_hi
    for k in range(256):
        assert abs(x_mid - osq_mid(R, 8, k)) >= R / 256 > err4

    return 1


# ---------------------------------------------------------------------------
# Family 4: BM25 Per-Block min(EF128, OptPFD128) Crossover (fs-u9va)
# ---------------------------------------------------------------------------

def ef128_bits(h_ef: int, l: int, q: int) -> int:
    return h_ef + 128 * (l + 1) + q


def optpfd128_bits(b: int, b_exc: int, e: int) -> int:
    return 16 + 128 * b + e * (8 + b_exc)


def verify_family4() -> int:
    # 4a. Span sandwich across l = 0..10
    for l in range(11):
        lo = 128 << l
        hi = (256 << l) - 1
        for U in (lo, (lo + hi) // 2, hi):
            q = U >> l
            assert 128 <= q <= 255
            for h_ef in (0, 8, 16):
                bits = ef128_bits(h_ef, l, q)
                assert h_ef + 128 * (l + 2) <= bits <= h_ef + 128 * (l + 3) - 1

    # 4b. Spread vs jump dominance
    for h_ef in (0, 8, 16):
        for l in range(6):
            for q in (128, 200, 255):
                assert ef128_bits(h_ef, l, q) < optpfd128_bits(l + 3, 0, 0)
                assert ef128_bits(h_ef, l, q) < optpfd128_bits(l + 1, 8, 16)
                for b in range(l + 1):
                    for b_exc in (8, 16, 32):
                        assert optpfd128_bits(b, b_exc, 1) + (128 * (l - b) + 200) <= ef128_bits(h_ef, l, q)

    # 4c. Finite-corpus 1-bit selector conservation + FiQA illustrative 1-byte break-even check
    blocks = [
        (ef128_bits(8, 3, 200), optpfd128_bits(6, 0, 0)),
        (ef128_bits(8, 3, 200), optpfd128_bits(4, 16, 20)),
        (ef128_bits(8, 5, 220), optpfd128_bits(3, 16, 1)),
        (ef128_bits(0, 3, 240), optpfd128_bits(4, 0, 0)),
    ]
    sum_ef = sum(ef for ef, _ in blocks)
    sum_pfd = sum(pfd for _, pfd in blocks)
    sum_sel = sum(1 + min(ef, pfd) for ef, pfd in blocks)
    ef_wins = sum(pfd - ef for ef, pfd in blocks if ef < pfd)
    pfd_wins = sum(ef - pfd for ef, pfd in blocks if pfd < ef)
    assert sum_sel + ef_wins == sum_pfd + len(blocks)
    assert sum_sel + pfd_wins == sum_ef + len(blocks)
    assert sum_sel < sum_pfd and sum_sel < sum_ef
    assert Fraction(1) < Fraction(865, 1000) * 8
    assert Fraction(1) < Fraction(130, 1000) * 8

    # NEGATIVE CONTROL 4: Tight zero-variance constant-gap block (g_i = 15, b = 4, e = 0, U = 1920)
    assert 128 * (1 << 3) <= 1920 < 256 * (1 << 3)
    assert (1920 >> 3) == 240
    assert optpfd128_bits(4, 0, 0) == 528
    assert ef128_bits(0, 3, 240) == 752
    assert optpfd128_bits(4, 0, 0) + 224 == ef128_bits(0, 3, 240)

    return 1


# ---------------------------------------------------------------------------
# Family 5: CELT Excess (1-s)^2, Layer-1 PLE Neg-Ctrl, & FP32 Cap (fs-8mfo / fs-5s1e)
# ---------------------------------------------------------------------------

def rel_mse_lm(eps: Fraction, gamma: Fraction) -> Fraction:
    return (1 - gamma * (1 - eps)) ** 2 + (gamma ** 2) * eps * (1 - eps)


def fp32_exp_only_bits(b_exp: Fraction, c_esc: Fraction, eps: Fraction) -> Fraction:
    return Fraction(24) + b_exp + c_esc * eps


def bf16_exp_only_bits(b_exp: Fraction, c_esc: Fraction, eps: Fraction) -> Fraction:
    return Fraction(8) + b_exp + c_esc * eps


def verify_family5() -> int:
    # 5a & 5b. Rational witnesses for CELT closed-form excess & Layer-1 PLE amplification
    for s in (Fraction(3, 5), Fraction(4, 5), Fraction(9, 10), Fraction(15, 16)):
        eps = 1 - s * s
        rel_c = rel_mse_lm(eps, Fraction(1) / s)
        assert rel_c == 2 * (1 - s)
        assert rel_c - eps == (1 - s) ** 2
        assert Fraction(1, 4) * eps * eps < (1 - s) ** 2 < eps * eps
        assert rel_c / eps == Fraction(2) / (1 + s)
        assert 1 < Fraction(2) / (1 + s) < 2

    # Explicit rational vector witness for Layer-1 PLE & cosine invariance (s = 3/5 -> eps = 16/25)
    s = Fraction(3, 5)
    eps = 1 - s * s
    e = [Fraction(5), Fraction(0)]
    eta = [Fraction(0), Fraction(12, 5)]
    assert vdot(e, eta) == 0
    assert vnorm2(eta) == eps * (s * s) * vnorm2(e)
    e_hat = [(1 - eps) * a + b for a, b in zip(e, eta)]
    e_celt = [(Fraction(1) / s) * x for x in e_hat]
    err_mmse = vnorm2([a - b for a, b in zip(e_hat, e)])
    err_celt = vnorm2([a - b for a, b in zip(e_celt, e)])
    assert err_celt - err_mmse == ((1 - s) ** 2) * vnorm2(e)
    assert err_mmse < err_celt
    # Perpendicular noise energy amplification 1 / (1 - eps) > 1 (thm5b)
    eta_celt = [(Fraction(1) / s) * x for x in eta]
    assert vnorm2(eta_celt) / vnorm2(eta) == Fraction(1) / (1 - eps) > 1
    # Cosine invariance across gamma in {1/2, 1, 1/s, 3}
    for gamma in (Fraction(1, 2), Fraction(1), Fraction(1) / s, Fraction(3)):
        w_sc = [gamma * x for x in e_hat]
        cos2 = (vdot(e, w_sc) ** 2) / (vnorm2(e) * vnorm2(w_sc))
        assert cos2 == s * s

    # Row-wide g128 vs 4x g32 sub-block peak amplification
    assert Fraction(4 * 4, 4 + 1 + 1 + 1) == Fraction(16, 7) > Fraction(228, 100)

    # 5c. FP32 8->4b cap = 32/28 = 8/7 via fp32_exp_only_bits / bf16_exp_only_bits
    assert Fraction(32) / fp32_exp_only_bits(Fraction(4), Fraction(0), Fraction(0)) == Fraction(8, 7) < Fraction(1143, 1000) < Fraction(6, 5)
    assert Fraction(16) / bf16_exp_only_bits(Fraction(4), Fraction(0), Fraction(0)) == Fraction(4, 3) > Fraction(13, 10)
    assert Fraction(32, Fraction(17, 2)) == Fraction(64, 17) > Fraction(329, 100) * Fraction(8, 7)

    # NEGATIVE CONTROL 5: Even 3-bit FP32 exponent coding (0% escapes) fails 1.20x!
    assert Fraction(32) / fp32_exp_only_bits(Fraction(3), Fraction(0), Fraction(0)) == Fraction(32, 27) < Fraction(6, 5)

    return 1


# ---------------------------------------------------------------------------
# Family 6: 1-Pass Odd-r Orthogonal Rotations & Paley H_12 (fs-tae7 / fs-8ah3 / fs-e3gd)
# ---------------------------------------------------------------------------

def paley_h12_int() -> list[list[int]]:
    qr11 = {1, 3, 4, 5, 9}
    H = []
    for i in range(12):
        row = []
        for j in range(12):
            if i == 0 or j == 0:
                row.append(1)
            else:
                diff = (j - i) % 11
                if diff == 0:
                    row.append(-1)
                elif diff in qr11:
                    row.append(1)
                else:
                    row.append(-1)
        H.append(row)
    return H


def q3_mat() -> list[list[Fraction]]:
    return [
        [Fraction(1, 3) if i == j else Fraction(-2, 3) for j in range(3)]
        for i in range(3)
    ]


def q5_circ_mat() -> list[list[Fraction]]:
    row0 = [Fraction(-6, 11), Fraction(3, 11), Fraction(2, 11), Fraction(6, 11), Fraction(6, 11)]
    return [[row0[(j - i) % 5] for j in range(5)] for i in range(5)]


def q5_hh_mat() -> list[list[Fraction]]:
    return [
        [Fraction(3, 5) if i == j else Fraction(-2, 5) for j in range(5)]
        for i in range(5)
    ]


def factorized_kurtosis(Qsq: list[list[Fraction]], E: list[Fraction], F: list[Fraction]) -> Fraction:
    r = len(Qsq)
    term1 = Fraction(0)
    for a in range(r):
        p = sum((Qsq[a][b] * E[b] for b in range(r)), Fraction(0))
        term1 += p * p
    term2 = Fraction(0)
    for b in range(r):
        rho4_b = sum((Qsq[a][b] * Qsq[a][b] for a in range(r)), Fraction(0))
        term2 += rho4_b * F[b]
    return 3 * r * term1 - 2 * r * term2


def brute_force_rademacher_kurtosis(
    Q_num: list[list[Fraction]],
    sqQ: Fraction,
    H_int: list[list[int]],
    x_blk: list[list[Fraction]],
) -> Fraction:
    """Exact 2^(r*n)-sign hypercube enumeration in pure Fraction (zero approximation)."""
    r = len(Q_num)
    n = len(H_int)
    d = r * n
    norm_sq = sqQ / Fraction(n)
    norm_4 = norm_sq * norm_sq
    total = Fraction(0)
    for mask in range(1 << d):
        # Compute y_(a,u)^4 summed over all (a, u)
        l4 = Fraction(0)
        for a in range(r):
            for u in range(n):
                val = Fraction(0)
                for b in range(r):
                    for v in range(n):
                        bit_idx = b * n + v
                        sgn = 1 if ((mask >> bit_idx) & 1) else -1
                        val += Q_num[a][b] * H_int[u][v] * sgn * x_blk[b][v]
                v2 = val * val
                l4 += norm_4 * v2 * v2
        total += l4
    return Fraction(d) * total / Fraction(1 << d)


def verify_family6() -> int:
    # 6a. Exact Paley H_12 orthogonality & +/-1 flatness
    H12 = paley_h12_int()
    for i in range(12):
        for j in range(12):
            assert H12[i][j] * H12[i][j] == 1
            row_dot = sum(H12[i][k] * H12[j][k] for k in range(12))
            col_dot = sum(H12[k][i] * H12[k][j] for k in range(12))
            assert row_dot == (12 if i == j else 0)
            assert col_dot == (12 if i == j else 0)

    # 6b. Exact 2^d-sign hypercube enumeration vs factorized_kurtosis master identity!
    # Test 1: Q3 x H4 (d = 12, 2^12 = 4096 signs)
    Q3 = q3_mat()
    H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    x_q3 = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(1, 5), Fraction(0)],
        [Fraction(2, 7), Fraction(0), Fraction(-1, 4), Fraction(1, 6)],
        [Fraction(-1, 2), Fraction(1, 7), Fraction(0), Fraction(3, 8)],
    ]
    Q3sq = [[c * c for c in row] for row in Q3]
    E3 = [vnorm2(row) for row in x_q3]
    F3 = [vsum4(row) for row in x_q3]
    bf_q3 = brute_force_rademacher_kurtosis(Q3, Fraction(1), H4, x_q3)
    fm_q3 = factorized_kurtosis(Q3sq, E3, F3)
    assert bf_q3 == fm_q3

    # Test 2: Q5_circ x H2 (d = 10, 2^10 = 1024 signs)
    Q5c = q5_circ_mat()
    H2 = [[1, 1], [1, -1]]
    x_q5 = [
        [Fraction(1, 2), Fraction(-1, 4)],
        [Fraction(0), Fraction(1, 3)],
        [Fraction(-2, 5), Fraction(1, 5)],
        [Fraction(1, 7), Fraction(0)],
        [Fraction(3, 8), Fraction(-1, 6)],
    ]
    Q5csq = [[c * c for c in row] for row in Q5c]
    E5 = [vnorm2(row) for row in x_q5]
    F5 = [vsum4(row) for row in x_q5]
    bf_q5 = brute_force_rademacher_kurtosis(Q5c, Fraction(1), H2, x_q5)
    fm_q5 = factorized_kurtosis(Q5csq, E5, F5)
    assert bf_q5 == fm_q5

    # Test 3: Paley H_12 x I_1 (d = 12, 2^12 = 4096 signs)
    H12_rat = [[Fraction(v) for v in row] for row in H12]
    H1 = [[1]]
    x_h12 = [[Fraction(i + 1, 10) if i % 2 == 0 else Fraction(-(i + 1), 15)] for i in range(12)]
    H12sq = [[Fraction(1, 12) for _ in range(12)] for _ in range(12)]
    E12 = [vnorm2(row) for row in x_h12]
    F12 = [vsum4(row) for row in x_h12]
    bf_h12 = brute_force_rademacher_kurtosis(H12_rat, Fraction(1, 12), H1, x_h12)
    fm_h12 = factorized_kurtosis(H12sq, E12, F12)
    assert bf_h12 == fm_h12

    # 6c. Exact Q5_hh orthogonality, 1-sparse kurtosis ordering, unmixed attainment, & Haar crossover
    Q5h = q5_hh_mat()
    for i in range(5):
        for j in range(5):
            dot_hh = sum((Q5h[i][m] * Q5h[j][m] for m in range(5)), Fraction(0))
            assert dot_hh == (Fraction(1) if i == j else Fraction(0))
    # Verify exact Kronecker l2 norm preservation on (Q3 x H4) S
    def factorized_apply(Q: list[list[Fraction]], H: list[list[int]], S: list[list[int]], x: list[list[Fraction]]) -> list[list[Fraction]]:
        rr, nn = len(Q), len(H)
        return [
            [
                sum(
                    (
                        Q[a][b] * H[u][v] * S[b][v] * x[b][v]
                        for b in range(rr)
                        for v in range(nn)
                    ),
                    Fraction(0),
                )
                for u in range(nn)
            ]
            for a in range(rr)
        ]

    S_q3 = [[1, -1, 1, -1], [-1, 1, 1, -1], [1, 1, -1, 1]]
    y_q3 = factorized_apply(Q3, H4, S_q3, x_q3)
    norm_y_q3 = sum((v * v / Fraction(4) for row in y_q3 for v in row), Fraction(0))
    assert norm_y_q3 == sum(E3, Fraction(0))

    rho_q3 = sum(Q3[a][0] ** 4 for a in range(3))
    rho_q5c = sum(Q5c[a][0] ** 4 for a in range(5))
    rho_q5h = sum(Q5h[a][0] ** 4 for a in range(5))
    assert rho_q3 == Fraction(11, 27)
    assert rho_q5c == Fraction(3985, 14641)
    assert rho_q5h == Fraction(29, 125)
    assert Fraction(1) < 5 * rho_q5h < 3 * rho_q3 < 5 * rho_q5c < Fraction(3) < Fraction(5)
    # Explicit 1-sparse attainment for unmixed idMat 3 (= 3) and idMat 5 (= 5)
    I3 = [[Fraction(1) if i == j else Fraction(0) for j in range(3)] for i in range(3)]
    I5 = [[Fraction(1) if i == j else Fraction(0) for j in range(5)] for i in range(5)]
    I3sq = [[c * c for c in row] for row in I3]
    I5sq = [[c * c for c in row] for row in I5]
    assert factorized_kurtosis(I3sq, [Fraction(1), Fraction(0), Fraction(0)], [Fraction(1), Fraction(0), Fraction(0)]) == 3
    assert factorized_kurtosis(I5sq, [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)], [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)]) == 5

    # 6d. Exact peak-energy inflation factors (computed directly from matrices) & explicit 1-sparse sharpness witness
    m_h12_sq = max(Fraction(v * v, 12) for row in H12 for v in row)
    m_q5c_sq = max(c * c for row in Q5c for c in row)
    m_q5h_sq = max(c * c for row in Q5h for c in row)
    m_i5_sq = max(c * c for row in I5 for c in row)
    assert Fraction(12) * m_h12_sq == Fraction(1)
    assert Fraction(5) * m_q5c_sq == Fraction(180, 121) < Fraction(5) * m_q5h_sq < Fraction(5) * m_i5_sq
    assert (Fraction(5) * m_i5_sq) / (Fraction(5) * m_q5c_sq) == Fraction(121, 36) > Fraction(336, 100)
    x1_5x4 = [[Fraction(1) if (b == 0 and v == 0) else Fraction(0) for v in range(4)] for b in range(5)]
    assert sum(1 for row in x1_5x4 for val in row if val != 0) == 1
    assert sum((val * val for row in x1_5x4 for val in row), Fraction(0)) == 1
    S1_5x4 = [[1] * 4 for _ in range(5)]
    y_q5c_w = factorized_apply(Q5c, H4, S1_5x4, x1_5x4)
    y_i5_w = factorized_apply(I5, H4, S1_5x4, x1_5x4)
    assert (y_q5c_w[0][0] ** 2) / Fraction(4) == Fraction(180, 121) * Fraction(1, 20)
    assert (y_i5_w[0][0] ** 2) / Fraction(4) == Fraction(5) * Fraction(1, 20)

    # NEGATIVE CONTROL 6a: SGHAQuant unsigned S = +1 DC-spike collapse via explicit matrix-vector apply
    n = 4
    S1_3 = [[1] * n for _ in range(3)]
    x1_3 = [[Fraction(1)] * n for _ in range(3)]
    y_q3_dc = factorized_apply(Q3, H4, S1_3, x1_3)
    for a in range(3):
        assert y_q3_dc[a][0] == -Fraction(n)
        assert (Fraction(1, n) * (y_q3_dc[a][0] ** 2)) / Fraction(3 * n) == Fraction(1, 3)
    S1_12 = [[1] * n for _ in range(12)]
    x1_12 = [[Fraction(1)] * n for _ in range(12)]
    y_h12_dc = factorized_apply(H12_rat, H4, S1_12, x1_12)
    assert y_h12_dc[0][0] == Fraction(12 * n)
    assert (Fraction(1, 12 * n) * (y_h12_dc[0][0] ** 2)) / Fraction(12 * n) == Fraction(1)
    # Contrast: signed Rademacher restores sub-Gaussian kurtosis < 3
    assert factorized_kurtosis(H12sq, [Fraction(1, 12)] * 12, [Fraction(1, 144 * n)] * 12) == 3 - Fraction(2, 12 * n)
    assert factorized_kurtosis(Q3sq, [Fraction(1, 3)] * 3, [Fraction(1, 9 * n)] * 3) == 3 - Fraction(22, 27 * n)

    # NEGATIVE CONTROL 6b: Q3 at k = 3 (evaluated via factorized_kurtosis) beats Haar O(d) iff d >= 39 (d = 38 FAILS!)
    q3_k3 = factorized_kurtosis(Q3sq, [Fraction(1), Fraction(0), Fraction(0)], [Fraction(1, 3), Fraction(0), Fraction(0)])
    haar_38 = Fraction(3 * 38, 38 + 2)
    haar_39 = Fraction(3 * 39, 39 + 2)
    assert q3_k3 == Fraction(77, 27)
    assert q3_k3 > haar_38  # d = 38 fails!
    assert q3_k3 < haar_39  # d = 39 succeeds!

    # NEGATIVE CONTROL 6c: Q5_circ vs Q5_hh metric inversion (computed directly from Q5c and Q5h)
    linf_q5c = max(abs(c) for row in Q5c for c in row)
    linf_q5h = max(abs(c) for row in Q5h for c in row)
    assert linf_q5c == Fraction(6, 11) and linf_q5h == Fraction(3, 5)
    assert linf_q5c < linf_q5h  # Q5_circ wins l_inf coherence
    assert 5 * rho_q5h < 5 * rho_q5c  # Q5_hh wins 4th-moment kurtosis!

    return 3


def main() -> int:
    assert_zero_floats_in_self()
    neg_counts = [
        ("Family 1 (TurboQuant QJL vs 0b gamma_K*)", verify_family1()),
        ("Family 2 (SplitZip-Top15-Sentinel)", verify_family2()),
        ("Family 3 (OSQ-(4+4+2) 2-Term SDOT & Rep-Tile)", verify_family3()),
        ("Family 4 (BM25 min(EF128, OptPFD128))", verify_family4()),
        ("Family 5 (CELT Excess & FP32 Cap)", verify_family5()),
        ("Family 6 (1-Pass R_{r,l} Kurtosis & Paley H_12)", verify_family6()),
    ]
    total_neg = sum(n for _, n in neg_counts)
    assert total_neg >= 6
    print("EXACT-Q REPLAY PASSED (0 floats, AST-verified):")
    for label, n_neg in neg_counts:
        print(f"  [PASS] {label} ({n_neg} negative control(s))")
    print(f"Total negative controls verified: {total_neg} (>= 6 required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
