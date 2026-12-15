#!/usr/bin/env python3
"""Zero-Float Pure-Stdlib Exact-Q Replay Checker for Package 1 (fs-ihlv).

Runs under `python3 -S -B` with ZERO float/complex literals, ZERO `/` operators
(all rational division via exact `qdiv`), ZERO `float()`/`round()`/`from_float` calls,
and ZERO third-party imports (self-audited via Python `ast` before execution).

Verifies:
  1. Finite-sample plug-in collision ceiling at M = 327,680 vs i.i.d. Gaussian Shannon RD at 15.24 dB.
  2. Direct pure-integer E8 lattice shell-enumeration DP for k = 0..6 verifying exact parity with
     Jacobi theta-series N_E8(2k) = 240 * sigma_3(k), plus k = 0..45 cubic bounds.
  3. Exact outward-rounded rational intervals [LB, UB] for real Qwen3.5-4B
     layers.3.self_attn.q_proj.weight[:1024] (M = 327,680 8D vectors) shell+index bitrates
     at g = 64 and g = 128, proving both fail the 2.70 bpw (>= 0.30 bpw savings) kill gate.
  4. Exact Part B Pair-tANS (L = 512) binary-partition KL lower bound (> +0.13 bpw on Qwen3.5-4B
     K_rare = 130, P_u = 96.704%; > +0.15 bpw at K_rare = 150, P_u >= 96%), KKT-certified global
     integer optimum over ALL F_i >= 1 allocations (> +0.158 bpw waste), and optimal-escape lower
     bound failing the 0.30 bpw Stage-0 gate.
  5. Five deliberate negative controls (including non-binding P_u counterexample) that MUST fail.
"""
from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys


ALLOWED_IMPORTS = {"__future__", "ast", "fractions", "pathlib", "sys"}


def audit_self_zero_float_and_stdlib() -> None:
    """AST-audit this script: reject floats, complex, `/`, float/round/from_float, and non-stdlib imports."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__).name))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(f"Forbidden float/complex literal {node.value!r} at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(f"Forbidden `/` operator at line {node.lineno}; use qdiv() or Fraction()")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            raise AssertionError(f"Forbidden `/=` operator at line {node.lineno}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "round", "complex"):
                raise AssertionError(f"Forbidden call {node.func.id}() at line {node.lineno}")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "from_float":
                raise AssertionError(f"Forbidden call .from_float() at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    raise AssertionError(f"Forbidden import {alias.name!r} at line {node.lineno}")
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                raise AssertionError(f"Forbidden import-from {node.module!r} at line {node.lineno}")


def qdiv(a: Fraction, b: Fraction) -> Fraction:
    """Exact rational division without `/` syntax (guaranteed zero float coercion)."""
    assert type(a) is Fraction and type(b) is Fraction and b != 0
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def fmt_dec(x: Fraction, digits: int = 6) -> str:
    """Format an exact Fraction to a decimal string using pure integer arithmetic (zero floats)."""
    assert type(x) is Fraction
    neg = x < 0
    ax = -x if neg else x
    scale = 10 ** digits
    scaled = (ax.numerator * scale) // ax.denominator
    whole = scaled // scale
    frac = scaled % scale
    sign = "-" if neg else ""
    return f"{sign}{whole}.{frac:0{digits}d}"


def log2_bracket(x: Fraction, q: int = 512) -> tuple[Fraction, Fraction]:
    """Return an exact machine-checked outward-rounded interval [lb, ub] containing log2(x)."""
    assert type(x) is Fraction and x > 0
    assert type(q) is int and q > 0
    p = x.numerator
    r = x.denominator
    pq = p ** q
    rq = r ** q
    if pq == rq:
        return Fraction(0, 1), Fraction(0, 1)
    if pq > rq:
        m = pq.bit_length() - rq.bit_length()
        while (rq << m) > pq:
            m -= 1
        while (rq << (m + 1)) <= pq:
            m += 1
        lhs = rq << m
        rhs = rq << (m + 1)
        assert lhs <= pq < rhs, "log2_bracket positive invariant failed"
        if lhs == pq:
            exact = Fraction(m, q)
            return exact, exact
        return Fraction(m, q), Fraction(m + 1, q)
    else:
        k = rq.bit_length() - pq.bit_length()
        if k < 1:
            k = 1
        while (pq << k) < rq:
            k += 1
        while k > 1 and (pq << (k - 1)) >= rq:
            k -= 1
        lo_cmp = pq << (k - 1)
        hi_cmp = pq << k
        assert lo_cmp < rq <= hi_cmp, "log2_bracket negative invariant failed"
        m = -k
        if hi_cmp == rq:
            exact = Fraction(m, q)
            return exact, exact
        return Fraction(m, q), Fraction(m + 1, q)


def sigma3(k: int) -> int:
    """Exact divisor cube sum sigma_3(k) = sum_{d | k} d^3."""
    assert k >= 0
    if k == 0:
        return 0
    total = 0
    d = 1
    while d * d <= k:
        if k % d == 0:
            total += d ** 3
            if d * d != k:
                total += (k // d) ** 3
        d += 1
    return total


def e8_shell_count(k: int) -> int:
    """Classical Jacobi theta-series shell cardinality N_E8(2k) = 240 * sigma_3(k) (k >= 1)."""
    assert k >= 0
    return 1 if k == 0 else 240 * sigma3(k)


def e8_shell_counts_lattice_dp(max_k: int = 6) -> list[int]:
    """Direct pure-integer DP enumerating |{v in E8 : ||v||^2 = 2k}| from E8 = D8 U (D8 + (1/2)^8).

    Uses scaled integer coordinates u = 2*v in Z^8 with ||u||^2 = 8*k:
      - D8 coset: each u_i even (2*z_i), sum(u_i) == 0 (mod 4)  <=> sum(z_i) even, sum(z_i^2) = 2*k
      - Half-int coset: each u_i odd (2*z_i + 1), sum(u_i) == 0 (mod 4), sum(u_i^2) = 8*k.
    """
    max_s8 = 8 * max_k
    # DP state: (sum_sq, sum_mod_4) -> count
    # Coset 0 (even u_i = 2*z_i, step 2)
    even_vals = [2 * z for z in range(-max_k, max_k + 1) if (2 * z) ** 2 <= max_s8]
    dp_even: dict[tuple[int, int], int] = {(0, 0): 1}
    for _ in range(8):
        nxt: dict[tuple[int, int], int] = {}
        for (sq, rem), cnt in dp_even.items():
            for u in even_vals:
                nsq = sq + u * u
                if nsq <= max_s8:
                    key = (nsq, (rem + u) % 4)
                    nxt[key] = nxt.get(key, 0) + cnt
        dp_even = nxt

    # Coset 1 (odd u_i = 2*z_i + 1)
    odd_vals = [2 * z + 1 for z in range(-max_k - 1, max_k + 1) if (2 * z + 1) ** 2 <= max_s8]
    dp_odd: dict[tuple[int, int], int] = {(0, 0): 1}
    for _ in range(8):
        nxt = {}
        for (sq, rem), cnt in dp_odd.items():
            for u in odd_vals:
                nsq = sq + u * u
                if nsq <= max_s8:
                    key = (nsq, (rem + u) % 4)
                    nxt[key] = nxt.get(key, 0) + cnt
        dp_odd = nxt

    return [dp_even.get((8 * k, 0), 0) + dp_odd.get((8 * k, 0), 0) for k in range(max_k + 1)]


def exact_shell_index_rate_bracket(
    hist_n2: dict[int, int], q: int = 512
) -> tuple[int, Fraction, Fraction]:
    """Return (M, raw_bpw_lb, raw_bpw_ub) for symmetry-quotiented EC-E8 shell+index coding."""
    total = sum(hist_n2.values())
    assert total > 0
    h8_lb = Fraction(0, 1)
    h8_ub = Fraction(0, 1)
    for n2, cnt in hist_n2.items():
        assert n2 >= 0 and n2 % 2 == 0 and cnt > 0
        p_i = Fraction(cnt, total)
        l_sh_lo, l_sh_hi = log2_bracket(Fraction(total, cnt), q=q)
        n_shell = e8_shell_count(n2 // 2)
        l_idx_lo, l_idx_hi = log2_bracket(Fraction(n_shell, 1), q=q)
        h8_lb += p_i * (l_sh_lo + l_idx_lo)
        h8_ub += p_i * (l_sh_hi + l_idx_hi)
    return total, h8_lb * Fraction(1, 8), h8_ub * Fraction(1, 8)


def exact_entropy_bracket(counts: list[int], q: int = 2048) -> tuple[int, Fraction, Fraction]:
    """Return (total, H_lb, H_ub) in bits/symbol using zero-float exact rational brackets."""
    total = sum(counts)
    assert total > 0
    h_lb = Fraction(0, 1)
    h_ub = Fraction(0, 1)
    for cnt in counts:
        assert cnt > 0
        p_i = Fraction(cnt, total)
        lo, hi = log2_bracket(Fraction(total, cnt), q=q)
        h_lb += p_i * lo
        h_ub += p_i * hi
    return total, h_lb, h_ub


def _int_gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _le_clog2_ratio(c1: int, n1: int, d1: int, c2: int, n2: int, d2: int) -> bool:
    """Exact zero-float test for c1 * log2(n1 / d1) <= c2 * log2(n2 / d2) (n_i >= d_i > 0, c_i > 0).

    Uses fast outward-rounded log2_bracket first, falling back to exact integer exponentiation
    n1^(c1/g) * d2^(c2/g) <= n2^(c2/g) * d1^(c1/g) ONLY on overlapping boundary pairs (handles exact ties!).
    """
    lo1, hi1 = log2_bracket(Fraction(n1, d1), q=2048)
    lo2, hi2 = log2_bracket(Fraction(n2, d2), q=2048)
    if Fraction(c1, 1) * hi1 <= Fraction(c2, 1) * lo2:
        return True
    if Fraction(c1, 1) * lo1 > Fraction(c2, 1) * hi2:
        return False
    # Exact tie / ultra-close boundary: reduce exponents by gcd and check exact big-int power
    g = _int_gcd(c1, c2)
    e1 = c1 // g
    e2 = c2 // g
    return (n1 ** e1) * (d2 ** e2) <= (n2 ** e2) * (d1 ** e1)


def exact_global_optimal_floor_tans(counts: list[int], L: int) -> list[int]:
    """Compute and KKT-certify the EXACT global integer minimum of sum_i c_i log2(L / F_i)
    over ALL integer allocations F_i >= 1 with sum(F_i) = L.

    Because f_i(F) = -c_i * log2(F) has strictly decreasing marginal gains
    Delta_i(F) = c_i * log2((F+1)/F), starting from F_i = 1 and greedily incrementing the index
    maximizing Delta_i(F_i) produces the global integer optimum; we then verify the exact discrete
    KKT condition Delta_i(F_i) <= Delta_j(F_j - 1) across EVERY (i, j) with F_j > 1 using exact
    zero-float big-integer arithmetic (resolving exact ties without rounding error).
    """
    k = len(counts)
    assert 0 < k < L
    F = [1] * k
    gains: list[tuple[Fraction, Fraction]] = [
        (Fraction(c, 1) * lo, Fraction(c, 1) * hi)
        for c, (lo, hi) in ((c, log2_bracket(Fraction(2, 1), q=1024)) for c in counts)
    ]
    for _ in range(L - k):
        best = max(range(k), key=lambda idx: (gains[idx][1], gains[idx][0], -idx))
        overlaps = [j for j in range(k) if j != best and gains[j][1] >= gains[best][0]]
        for j in overlaps:
            if not _le_clog2_ratio(counts[j], F[j] + 1, F[j], counts[best], F[best] + 1, F[best]):
                best = j
        F[best] += 1
        lo, hi = log2_bracket(Fraction(F[best] + 1, F[best]), q=1024)
        gains[best] = (Fraction(counts[best], 1) * lo, Fraction(counts[best], 1) * hi)

    assert sum(F) == L and all(f >= 1 for f in F)

    # Exact global KKT optimality certificate across ALL pairs (i, j) with F[j] > 1:
    # Find exact argmax_i Delta_i(F_i) and exact argmin_{j: F_j > 1} Delta_j(F_j - 1), then certify!
    best_add = 0
    for i in range(1, k):
        if not _le_clog2_ratio(counts[i], F[i] + 1, F[i], counts[best_add], F[best_add] + 1, F[best_add]):
            best_add = i
    rem_cands = [j for j in range(k) if F[j] > 1]
    assert rem_cands
    worst_rem = rem_cands[0]
    for j in rem_cands[1:]:
        if not _le_clog2_ratio(counts[worst_rem], F[worst_rem], F[worst_rem] - 1, counts[j], F[j], F[j] - 1):
            worst_rem = j
    assert _le_clog2_ratio(
        counts[best_add], F[best_add] + 1, F[best_add],
        counts[worst_rem], F[worst_rem], F[worst_rem] - 1,
    ), "Exact global integer KKT optimality certificate failed!"
    return F


def exact_tans_rate_bracket(
    counts: list[int], F: list[int], L: int, q: int = 2048
) -> tuple[Fraction, Fraction]:
    """Return exact [lb, ub] for sum_i (c_i / total) * log2(L / F_i) in bits/symbol."""
    total = sum(counts)
    assert sum(F) == L and len(counts) == len(F)
    r_lb = Fraction(0, 1)
    r_ub = Fraction(0, 1)
    for c_i, f_i in zip(counts, F):
        assert c_i > 0 and f_i > 0
        p_i = Fraction(c_i, total)
        lo, hi = log2_bracket(Fraction(L, f_i), q=q)
        r_lb += p_i * lo
        r_ub += p_i * hi
    return r_lb, r_ub


def exact_binary_kl_bracket(
    p_u: Fraction, q_u: Fraction, q: int = 2048
) -> tuple[Fraction, Fraction]:
    """Return exact [lb, ub] for D_KL(Bern(p_u) || Bern(q_u)) in bits."""
    p_r = Fraction(1, 1) - p_u
    q_r = Fraction(1, 1) - q_u
    assert Fraction(0, 1) < p_u < Fraction(1, 1)
    assert Fraction(0, 1) < q_u < Fraction(1, 1)
    lo1, hi1 = log2_bracket(qdiv(p_u, q_u), q=q)
    lo2, hi2 = log2_bracket(qdiv(p_r, q_r), q=q)
    return p_u * lo1 + p_r * lo2, p_u * hi1 + p_r * hi2


# Exact integer histograms extracted from real Qwen/Qwen3.5-4B
# `model.language_model.layers.3.self_attn.q_proj.weight[:1024]` (shape 1024x2560, iso-15.24 dB SQNR)
QWEN35_L3_QPROJ_E8_G64_HIST: dict[int, int] = {
    0: 7, 2: 723, 4: 4516, 6: 9830, 8: 17544, 10: 21140, 12: 29252, 14: 27616,
    16: 31874, 18: 28075, 20: 28483, 22: 22920, 24: 23259, 26: 16873, 28: 15625,
    30: 11636, 32: 10205, 34: 6884, 36: 6122, 38: 4012, 40: 3484, 42: 2276,
    44: 1692, 46: 1038, 48: 903, 50: 542, 52: 403, 54: 254, 56: 181, 58: 101,
    60: 87, 62: 36, 64: 34, 66: 23, 68: 12, 70: 7, 72: 4, 74: 4, 76: 1, 80: 2,
}

QWEN35_L3_QPROJ_E8_G128_HIST: dict[int, int] = {
    0: 5, 2: 851, 4: 5131, 6: 10637, 8: 18534, 10: 21935, 12: 29898, 14: 27711,
    16: 31243, 18: 27072, 20: 27546, 22: 21883, 24: 22211, 26: 16157, 28: 15062,
    30: 11273, 32: 10023, 34: 6966, 36: 6161, 38: 4182, 40: 3713, 42: 2456,
    44: 2013, 46: 1276, 48: 1145, 50: 706, 52: 596, 54: 367, 56: 277, 58: 181,
    60: 154, 62: 89, 64: 76, 66: 35, 68: 43, 70: 21, 72: 18, 74: 7, 76: 9,
    78: 4, 80: 5, 82: 2, 84: 2, 86: 1, 88: 1, 90: 2,
}

QWEN35_L3_QPROJ_PAIR_COUNTS: list[int] = [
    71727, 60707, 60368, 60244, 60235, 51310, 51234, 51041, 50852, 36523,
    36366, 36282, 36083, 30944, 30882, 30806, 30599, 30579, 30508, 30496,
    30157, 18469, 18343, 18295, 17948, 15445, 15379, 15289, 15275, 12964,
    12959, 12927, 12866, 12861, 12809, 12754, 12593, 7729, 7711, 7656,
    7648, 7610, 7568, 7545, 7472, 4612, 4562, 4521, 4471, 3873, 3831,
    3818, 3816, 3816, 3806, 3749, 3708, 3276, 3272, 3238, 3088, 2313,
    2312, 2296, 2222, 2206, 2191, 2172, 2131, 950, 945, 924, 913, 911,
    907, 904, 898, 887, 884, 856, 846, 777, 763, 760, 759, 745, 740,
    721, 699, 455, 455, 449, 441, 441, 438, 430, 419, 261, 248, 244,
    242, 198, 197, 191, 181, 177, 162, 160, 143, 137, 136, 116, 114,
    113, 112, 100, 99, 96, 93, 88, 87, 65, 65, 65, 63, 60, 60, 60, 58,
    55, 53, 51, 51, 50, 48, 47, 40, 32, 32, 27, 25, 24, 20, 20, 19, 18,
    13, 13, 12, 12, 11, 10, 9, 9, 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 6, 6,
    6, 6, 6, 6, 5, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1,
]


def run_positive_checks() -> None:
    # Check 1: Finite-sample plug-in ceiling at M = 327,680 vs i.i.d. Gaussian Shannon RD at 15.24 dB
    M = (1024 * 2560) // 8
    assert M == 327680
    assert M ** 3 < 2 ** 55
    assert 2 ** 93 < 10 ** 28
    ceil_lo, ceil_hi = log2_bracket(Fraction(M, 1), q=1024)
    ceil_bpw_lo = ceil_lo * Fraction(1, 8)
    ceil_bpw_hi = ceil_hi * Fraction(1, 8)
    assert ceil_bpw_hi < Fraction(55, 24)
    shannon_rd_lb = Fraction(381, 500) * Fraction(93, 28)
    assert shannon_rd_lb == Fraction(35433, 14000)
    assert Fraction(55, 24) < Fraction(253, 100) < shannon_rd_lb
    print(
        f"[PASS 1/5] Plug-in ceiling M={M}: log2(M)/8 in "
        f"[{fmt_dec(ceil_bpw_lo)}, {fmt_dec(ceil_bpw_hi)}] < 55/24={fmt_dec(Fraction(55, 24))} "
        f"< 2.53 < R_Gaussian(15.24dB) >= {fmt_dec(shannon_rd_lb)}"
    )

    # Check 2: Direct E8 lattice DP cross-check (k = 0..6) + theta-series k = 0..10 & cubic k = 1..45
    dp_counts = e8_shell_counts_lattice_dp(max_k=6)
    expected_shells = [1, 240, 2160, 6720, 17520, 30240, 60480, 82560, 140400, 181680, 272160]
    expected_pow2_lb = [None, 7, 11, 12, 14, 14, 15, 16, 17, 17, 18]
    for k in range(7):
        assert dp_counts[k] == e8_shell_count(k) == expected_shells[k]
    for k, exp_val in enumerate(expected_shells):
        got = e8_shell_count(k)
        assert got == exp_val
        if expected_pow2_lb[k] is not None:
            assert (2 ** expected_pow2_lb[k]) < got
    for k in range(1, 46):
        assert 240 * (k ** 3) <= e8_shell_count(k)
        if k >= 2:
            assert 240 * (k ** 3 + 1) <= e8_shell_count(k)
    print(
        f"[PASS 2/5] Direct E8 lattice DP parity verified k=0..6 ({dp_counts}), "
        f"Jacobi theta-series k=0..10 & cubic bounds k=1..45 verified"
    )

    # Check 3: Real Qwen3.5-4B shell+index bitrates (g = 64 & g = 128) in exact Q
    m64, raw64_lo, raw64_hi = exact_shell_index_rate_bracket(QWEN35_L3_QPROJ_E8_G64_HIST, q=512)
    m128, raw128_lo, raw128_hi = exact_shell_index_rate_bracket(QWEN35_L3_QPROJ_E8_G128_HIST, q=512)
    assert m64 == 327680 and m128 == 327680
    assert raw64_lo > Fraction(269, 100) and raw128_lo > Fraction(269, 100)

    scale64 = Fraction(16, 64)
    scale128 = Fraction(16, 128)
    hdr_2560 = Fraction(320, 2560)
    hdr_9216 = Fraction(320, 9216)

    net64_2560_lo = raw64_lo + scale64 + hdr_2560
    net64_2560_hi = raw64_hi + scale64 + hdr_2560
    net64_9216_lo = raw64_lo + scale64 + hdr_9216
    net128_2560_lo = raw128_lo + scale128 + hdr_2560
    net128_2560_hi = raw128_hi + scale128 + hdr_2560
    net128_9216_lo = raw128_lo + scale128 + hdr_9216
    net128_9216_hi = raw128_hi + scale128 + hdr_9216

    assert net64_2560_lo > Fraction(3, 1)
    assert net64_9216_lo > Fraction(298, 100)
    assert net128_2560_lo > Fraction(27, 10)
    assert net128_9216_lo > Fraction(27, 10)
    assert Fraction(3, 1) - net128_9216_lo < Fraction(3, 10)
    print(
        f"[PASS 3/5] Real Qwen3.5-4B E8 shell+index exact Q:\n"
        f"  g=64 : raw in [{fmt_dec(raw64_lo)}, {fmt_dec(raw64_hi)}], "
        f"net(K=2560) in [{fmt_dec(net64_2560_lo)}, {fmt_dec(net64_2560_hi)}] > 3.00 bpw\n"
        f"  g=128: raw in [{fmt_dec(raw128_lo)}, {fmt_dec(raw128_hi)}], "
        f"net(K=2560) in [{fmt_dec(net128_2560_lo)}, {fmt_dec(net128_2560_hi)}], "
        f"net(K=9216) in [{fmt_dec(net128_9216_lo)}, {fmt_dec(net128_9216_hi)}] > 2.70 bpw KILL GATE"
    )

    # Check 4: Real Qwen3.5-4B Part B Pair-tANS L=512 true full-alphabet KL & global-opt waste
    n_pairs, h_pair_lo, h_pair_hi = exact_entropy_bracket(QWEN35_L3_QPROJ_PAIR_COUNTS, q=2048)
    assert n_pairs == 1310720 and len(QWEN35_L3_QPROJ_PAIR_COUNTS) == 191
    L = 512
    rare_counts = [c for c in QWEN35_L3_QPROJ_PAIR_COUNTS if c * L < n_pairs]
    k_rare = len(rare_counts)
    assert k_rare == 130
    c_r = sum(rare_counts)
    c_u = n_pairs - c_r
    p_u = Fraction(c_u, n_pairs)
    q_u_130 = Fraction(L - k_rare, L)
    assert p_u > q_u_130  # Binding condition satisfied: 0.967037 > 382/512 = 0.746094
    assert 29 * n_pairs <= 30 * c_u  # Matches Lean theorem `pair_tans_L512_K130_qwen35_waste_gt_0p13`

    # Binary-partition KL lower bound (from Lean theorem `pair_tans_floor_waste`)
    kl_130_lo, kl_130_hi = exact_binary_kl_bracket(p_u, q_u_130, q=2048)
    kl_130_bpw_lo = kl_130_lo * Fraction(1, 2)
    kl_130_bpw_hi = kl_130_hi * Fraction(1, 2)
    assert kl_130_bpw_lo > Fraction(13, 100)  # > +0.13 bpw from binary KL alone!

    # Also verify K_rare = 150, P_u = 24/25 = 96% theorem point (> +0.15 bpw from binary KL alone!)
    kl_150_lo, kl_150_hi = exact_binary_kl_bracket(Fraction(24, 25), Fraction(512 - 150, 512), q=2048)
    assert kl_150_lo * Fraction(1, 2) > Fraction(15, 100)

    # Global KKT-certified integer optimum over ALL F_i >= 1 allocations on real Qwen3.5-4B
    F_opt = exact_global_optimal_floor_tans(QWEN35_L3_QPROJ_PAIR_COUNTS, L=L)
    useful_states = sum(f for c, f in zip(QWEN35_L3_QPROJ_PAIR_COUNTS, F_opt) if c * L >= n_pairs)
    assert useful_states <= L - k_rare
    tans_lo, tans_hi = exact_tans_rate_bracket(QWEN35_L3_QPROJ_PAIR_COUNTS, F_opt, L=L, q=2048)
    h_bpw_lo = h_pair_lo * Fraction(1, 2)
    h_bpw_hi = h_pair_hi * Fraction(1, 2)
    tans_bpw_lo = tans_lo * Fraction(1, 2)
    tans_bpw_hi = tans_hi * Fraction(1, 2)
    global_waste_lo = tans_bpw_lo - h_bpw_hi
    assert global_waste_lo > Fraction(15, 100)  # Global integer opt STILL wastes > +0.158 bpw!
    assert kl_130_bpw_lo <= global_waste_lo  # Binary KL strictly lower-bounds true total waste!

    # Optimal-escape lower bound (zero waste, zero header, g=128 scales):
    opt_net_lb = h_bpw_lo + scale128
    assert h_bpw_lo > Fraction(2807, 1000)
    assert opt_net_lb > Fraction(293, 100) > Fraction(27, 10)
    assert Fraction(3, 1) - opt_net_lb < Fraction(3, 10)
    print(
        f"[PASS 4/5] Real Qwen3.5-4B Pair-tANS L=512 exact Q:\n"
        f"  K_rare={k_rare}, P_u={fmt_dec(p_u)} > (L-K)/L={fmt_dec(q_u_130)}, useful_states={useful_states}\n"
        f"  Binary-KL LB in [{fmt_dec(kl_130_bpw_lo)}, {fmt_dec(kl_130_bpw_hi)}] bpw (> 0.13 bpw); "
        f"K_rare=150 @ P_u=0.96 KL LB >= {fmt_dec(kl_150_lo * Fraction(1, 2))} bpw (> 0.15 bpw)\n"
        f"  KKT-certified GLOBAL integer opt F_i>=1 rate in [{fmt_dec(tans_bpw_lo)}, {fmt_dec(tans_bpw_hi)}] "
        f"vs H/2 in [{fmt_dec(h_bpw_lo)}, {fmt_dec(h_bpw_hi)}] -> global waste >= +{fmt_dec(global_waste_lo)} bpw\n"
        f"  Optimal-escape net >= {fmt_dec(opt_net_lb)} bpw > 2.70 bpw KILL GATE"
    )


def run_negative_controls() -> None:
    """Deliberate negative controls: EVERY check below MUST raise AssertionError."""
    controls_failed_as_expected = 0

    # Negative Control 1: Compute log2_bracket(327680)/8 and falsely claim it clears Gaussian RD 2.53
    try:
        _, ceil_hi = log2_bracket(Fraction(327680, 1), q=1024)
        assert ceil_hi * Fraction(1, 8) >= Fraction(253, 100), "NegCtrl1 rejected false plug-in >= Gaussian RD"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 1 unexpectedly PASSED!")

    # Negative Control 2: Falsely claim EC-E8 g=128 at K=9216 clears the 2.70 bpw kill gate
    try:
        _, raw128_lo, _ = exact_shell_index_rate_bracket(QWEN35_L3_QPROJ_E8_G128_HIST, q=256)
        net128_lo = raw128_lo + Fraction(16, 128) + Fraction(320, 9216)
        assert net128_lo <= Fraction(27, 10), "NegCtrl2 rejected false EC-E8 <= 2.70 bpw claim"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 2 unexpectedly PASSED!")

    # Negative Control 3: Corrupt E8 shell count N_E8(8) = 17520 -> 17519 against direct lattice DP
    try:
        dp = e8_shell_counts_lattice_dp(max_k=4)
        assert dp[4] == 17519, "NegCtrl3 rejected corrupted E8 shell count"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 3 unexpectedly PASSED!")

    # Negative Control 4: Falsely claim optimal-escape Pair-tANS saves >= 0.30 bpw vs 3.00 bpw L5-D8
    try:
        _, h_lo, _ = exact_entropy_bracket(QWEN35_L3_QPROJ_PAIR_COUNTS, q=256)
        opt_net_lb = h_lo * Fraction(1, 2) + Fraction(16, 128)
        assert Fraction(3, 1) - opt_net_lb >= Fraction(3, 10), "NegCtrl4 rejected false Pair-tANS >= 0.30 bpw"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 4 unexpectedly PASSED!")

    # Negative Control 5: Non-binding P_u = 308/512 < 362/512 counterexample (0 waste) fails binding guard
    try:
        L_c, K_c, M_c, C_u_c = 512, 150, 512, 308
        assert M_c * (L_c - K_c) <= C_u_c * L_c, "NegCtrl5 rejected non-binding P_u = 308/512"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 5 unexpectedly PASSED!")

    assert controls_failed_as_expected == 5
    print(f"[PASS 5/5] All {controls_failed_as_expected}/5 deliberate negative controls FAILED as expected")


def main() -> int:
    audit_self_zero_float_and_stdlib()
    print("[PASS 0/5] Self-AST audit: 0 float/complex literals, 0 `/` ops, 0 float/round/from_float calls, pure stdlib")
    run_positive_checks()
    run_negative_controls()
    print("ALL PACKAGE 1 (EC-E8 & Pair-tANS) EXACT-Q CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
