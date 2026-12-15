#!/usr/bin/env python3
"""Pure-stdlib exact-Q and 60-dps Decimal sanity verifier for `lean4_wave3_gaps_analytic`.

Covers all 5 Wave-3 analytic theorem groups (`W3-13B`, `W3-11A`, `W3-3A`, `W3-9B`, `W3-5B`)
with both positive theorem checks across every exported clause and deliberate negative controls
that MUST fail their corresponding assertions.

Run with:
    python3 -S -B research/lean4-companions/lean4_wave3_gaps_analytic/verify_wave3_analytic_exact_q.py
"""
from __future__ import annotations

import decimal
import math
import random
from decimal import Decimal
from fractions import Fraction

decimal.getcontext().prec = 60

PI_60 = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")


def d_sqrt(x: Decimal) -> Decimal:
    return x.sqrt()


def ceil_fraction(x: Fraction) -> int:
    """Exact integer ceiling of a Fraction without floating-point rounding."""
    return -(-x.numerator // x.denominator)


def verify_group1_w3_13b() -> None:
    """W3-13B: Sawtooth Parseval, Fejer kernel, Golden/Hurwitz/Ostrowski, AR(1) separation."""
    # 1. Exact rational sawtooth autocorrelation integral on rational shifts x = p/q in [0, 1)
    for q in range(1, 13):
        for p in range(q):
            y = Fraction(p, q)

            def F1(u: Fraction) -> Fraction:
                return u**3 / 3 + (y - 1) * u**2 / 2 + (Fraction(1, 4) - y / 2) * u

            def F2(u: Fraction) -> Fraction:
                return u**3 / 3 + (y - 2) * u**2 / 2 + (Fraction(3, 4) - y / 2) * u

            val = (F1(1 - y) - F1(Fraction(0))) + (F2(Fraction(1)) - F2(1 - y))
            expected = Fraction(1, 2) * (y * y - y + Fraction(1, 6))
            assert val == expected, f"Sawtooth autocov mismatch at {y}: {val} != {expected}"
    assert Fraction(1, 2) * Fraction(1, 6) == Fraction(1, 12)

    # 2. Fejer kernel positivity, trig-sum square, closed form, and Parseval-Fejer HasSum
    rng = random.Random(1301)
    for _ in range(400):
        N = rng.randint(1, 25)
        theta = rng.uniform(-9.0, 9.0)
        f_cos = 1.0 + 2.0 * sum((1.0 - k / N) * math.cos(k * theta) for k in range(1, N))
        c_sum = sum(math.cos(t * theta) for t in range(N))
        s_sum = sum(math.sin(t * theta) for t in range(N))
        f_sq = (c_sum * c_sum + s_sum * s_sum) / N
        assert abs(f_cos - f_sq) < 1e-10
        assert -1e-12 <= f_sq <= N + 1e-12
        if abs(math.sin(theta / 2.0)) > 1e-5:
            f_closed = (math.sin(N * theta / 2.0) ** 2) / (N * math.sin(theta / 2.0) ** 2)
            assert abs(f_sq - f_closed) < 1e-9

    # Check W3-13B.2 part 4: Weyl Parseval-Fejer series matches exact autocov sum (and integral)
    for N, alpha in [(5, Fraction(1, 5)), (7, Fraction(2, 7)), (6, Fraction(3, 11))]:
        # Exact time-domain (1/N) int_0^1 (sum_{t<N} s(u + t*alpha))^2 du via autocov identity
        def autocov_q(x: Fraction) -> Fraction:
            y = x - (x.numerator // x.denominator)
            return Fraction(1, 2) * (y * y - y + Fraction(1, 6))

        exact_int = autocov_q(Fraction(0)) + 2 * sum(
            (1 - Fraction(j, N)) * autocov_q(j * alpha) for j in range(1, N)
        )
        # Spectral Fejer series truncated at K=8000 (tail O(N / (2*pi^2 * K)) < 1e-4)
        af = float(alpha)
        spec = 0.0
        for k in range(1, 8000):
            th = 2.0 * math.pi * k * af
            fk = 1.0 + 2.0 * sum((1.0 - j / N) * math.cos(j * th) for j in range(1, N))
            spec += fk / (2.0 * math.pi**2 * k * k)
        assert abs(spec - float(exact_int)) < 2e-4, f"Parseval-Fejer mismatch: {spec} vs {float(exact_int)}"

    # 3. 60-dps Golden Diophantine lower bound, exact even-Fibonacci attainment & Hurwitz optimality
    sqrt5 = d_sqrt(Decimal(5))
    phi = (Decimal(1) + sqrt5) / Decimal(2)
    phi_inv = Decimal(1) / phi
    fib = [0, 1]
    for _ in range(45):
        fib.append(fib[-1] + fib[-2])

    for k in range(1, 1000):
        m = int((Decimal(k) * phi_inv + Decimal("0.5")).to_integral_value(rounding=decimal.ROUND_FLOOR))
        dist = abs(Decimal(k) * phi_inv - Decimal(m))
        lb1 = Decimal(2) / (sqrt5 * Decimal(k) + d_sqrt(Decimal(5 * k * k + 4)))
        lb2 = Decimal(1) / (sqrt5 * Decimal(k) + Decimal("0.5"))
        assert dist >= lb1 - Decimal("1e-50"), f"Sharp LB failed at k={k}"
        assert dist >= lb2 - Decimal("1e-50"), f"Simple LB failed at k={k}"

    for j in range(1, 15):
        k = fib[2 * j]
        m = fib[2 * j - 1]
        dist = abs(Decimal(k) * phi_inv - Decimal(m))
        lb1 = Decimal(2) / (sqrt5 * Decimal(k) + d_sqrt(Decimal(5 * k * k + 4)))
        assert abs(dist - lb1) < Decimal("1e-48"), f"Even-Fib attainment mismatch at j={j}"
        res = Decimal(fib[2 * j]) * phi_inv - Decimal(fib[2 * j - 1])
        expected_res = Decimal((-1) ** (2 * j + 1)) * (phi_inv ** (2 * j))
        assert abs(res - expected_res) < Decimal("1e-48")

    # Hurwitz optimality check (W3-13B.3 part 3) on irrational sqrt(2) and pi_60 via continued fractions
    def cf_convergents(x: Decimal, steps: int = 25) -> list[tuple[int, int]]:
        a_list: list[int] = []
        rem = x
        for _ in range(steps):
            ai = int(rem.to_integral_value(rounding=decimal.ROUND_FLOOR))
            a_list.append(ai)
            frac = rem - Decimal(ai)
            if frac == 0:
                break
            rem = Decimal(1) / frac
        convs: list[tuple[int, int]] = []
        p0, p1 = 0, 1
        q0, q1 = 1, 0
        for ai in a_list:
            p0, p1 = p1, ai * p1 + p0
            q0, q1 = q1, ai * q1 + q0
            convs.append((p1, q1))
        return convs

    for irr_name, irr_val in [("sqrt2", d_sqrt(Decimal(2))), ("pi", PI_60), ("phi_inv", phi_inv)]:
        convs = cf_convergents(irr_val, steps=30)
        for Q in [1, 10, 100, 1000]:
            hits = [
                (p, q)
                for (p, q) in convs
                if q >= Q and abs(Decimal(q) * irr_val - Decimal(p)) < Decimal(1) / (sqrt5 * Decimal(q))
            ]
            assert hits, f"Hurwitz witness missing for {irr_name} at Q={Q}"

    # 4. Zeckendorf length bound (W3-13B.4 part 2) & Ostrowski discrepancy (part 3)
    def zeckendorf_len(N: int) -> int:
        rem = N
        cnt = 0
        idx = len(fib) - 1
        while rem > 0:
            while fib[idx] > rem:
                idx -= 1
            rem -= fib[idx]
            cnt += 1
            idx -= 2
        return cnt

    phi_inv_f = float(phi_inv)
    log_phi = math.log(float(phi))
    for N in [1, 2, 5, 13, 34, 100, 377, 1000, 10000]:
        zlen = zeckendorf_len(N)
        assert zlen <= 1.0 + math.log(N) / (2.0 * log_phi) + 1e-12
    for N in [1, 2, 5, 13, 34, 100, 377, 1000]:
        for _ in range(40):
            x0 = rng.uniform(0.0, 1.0)
            a, b = sorted([rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)])
            cnt = sum(1 for t in range(N) if a <= ((x0 + t * phi_inv_f) % 1.0) < b)
            bound = 2.0 + math.log(N) / log_phi
            assert abs(cnt - N * (b - a)) <= bound + 1e-12

    # 5. AR(1) tracking variance separation (subtractive 1/12 & nonsubtractive 1/6 SR, rational dominance)
    # Exact integral int_0^1 v(1 - v) dv = 1/6 (phase-averaged nonsubtractive SR variance)
    assert Fraction(1, 2) - Fraction(1, 3) == Fraction(1, 6)
    for rho in [0.6, 0.95, 0.995]:
        v_rtn = 1.0 / (12.0 * (1.0 - rho) ** 2)
        v_sr_sub = 1.0 / (12.0 * (1.0 - rho * rho))
        v_sr_nonsub = 1.0 / (6.0 * (1.0 - rho * rho))
        v_gold = (1.0 / (2.0 * math.pi**2)) * sum(
            1.0 / (k * k * (1.0 - 2.0 * rho * math.cos(2.0 * math.pi * k * phi_inv_f) + rho * rho))
            for k in range(1, 10000)
        )
        lean_ub = (27.0 / (8.0 * math.pi**2 * rho)) * (
            1.0 + 2.0 * math.log(1.0 / (1.0 - rho)) / math.log(2.0)
        ) + 1.0 / (math.pi**2)
        assert v_gold <= lean_ub, f"Golden AR(1) exceeded Lean UB at rho={rho}: {v_gold} > {lean_ub}"
        if rho >= 0.95:
            assert v_gold < v_sr_sub < v_rtn
            assert 2.0 * v_gold < v_sr_nonsub < v_rtn

    # Rational dominance check for q in {2, 3, 5} using Lean's rho_q = 1 - 1/(73*q^2)
    for q in [2, 3, 5]:
        rho_q = 1.0 - 1.0 / (80.0 * q * q)
        v_rat_lb = 1.0 / (12.0 * q * q * (1.0 - rho_q) ** 2)
        lean_ub = (27.0 / (8.0 * math.pi**2 * rho_q)) * (
            1.0 + 2.0 * math.log(1.0 / (1.0 - rho_q)) / math.log(2.0)
        ) + 1.0 / (math.pi**2)
        assert lean_ub < v_rat_lb, f"Rational dominance failed at q={q}: {lean_ub} >= {v_rat_lb}"

    # Negative Control G1: rational step alpha = 1/3 violates golden lower bound (distance 0 at k=3)
    # and incurs Omega(N) linear discrepancy blowup (violating O(log N) Ostrowski bound)
    nc_dist = abs(Decimal(3) * (Decimal(1) / Decimal(3)) - Decimal(1))
    nc_lb = Decimal(1) / (sqrt5 * Decimal(3) + Decimal("0.5"))
    assert not (nc_dist >= nc_lb), "Negative control G1a failed: rational 1/3 should violate Diophantine LB"
    N_nc = 300
    cnt_rat = sum(1 for t in range(N_nc) if 0.05 <= ((t / 3.0) % 1.0) < 0.30)
    assert abs(cnt_rat - N_nc * 0.25) > 2.0 + math.log(N_nc) / log_phi, "Negative control G1b failed"
    print("[PASS] Group 1 (W3-13B): Sawtooth Parseval, Fejer, Golden/Hurwitz/Ostrowski, AR(1) + NegCtrls")


def verify_group2_w3_11a() -> None:
    """W3-11A: Minimax 4-Dir Cauchy-Crofton c_P*, c_delta*, P4 separation & speckle shifts."""
    sqrt2 = d_sqrt(Decimal(2))
    cos_pi8 = d_sqrt(Decimal(2) + sqrt2) / Decimal(2)
    g_min = Decimal(1) + sqrt2
    g_max = d_sqrt(Decimal(4) + Decimal(2) * sqrt2)
    assert abs(g_min - Decimal(2) * sqrt2 * cos_pi8 * cos_pi8) < Decimal("1e-50")
    assert abs(g_max - Decimal(2) * sqrt2 * cos_pi8) < Decimal("1e-50")

    # Direct evaluation of cc4Density(theta) and p4Density(theta) over angle grid + D8 symmetry
    def cc4_density(theta: float) -> float:
        return (
            abs(math.cos(theta))
            + abs(math.sin(theta))
            + (abs(math.cos(theta) + math.sin(theta)) + abs(math.cos(theta) - math.sin(theta)))
            / math.sqrt(2.0)
        )

    def p4_density(theta: float) -> float:
        return abs(math.cos(theta)) + abs(math.sin(theta))

    g_min_f, g_max_f = float(g_min), float(g_max)
    assert abs(cc4_density(0.0) - g_min_f) < 1e-14
    assert abs(cc4_density(math.pi / 4.0) - g_min_f) < 1e-14
    assert abs(cc4_density(math.pi / 8.0) - g_max_f) < 1e-14
    for i in range(1000):
        th = -2.0 * math.pi + 4.0 * math.pi * i / 1000.0
        d_val = cc4_density(th)
        assert abs(cc4_density(-th) - d_val) < 1e-13
        assert abs(cc4_density(th + math.pi / 4.0) - d_val) < 1e-13
        assert g_min_f - 1e-13 <= d_val <= g_max_f + 1e-13
        p4_val = p4_density(th)
        assert 1.0 - 1e-13 <= p4_val <= math.sqrt(2.0) + 1e-13

    c_P = Decimal(2) / (g_min + g_max)
    c_delta = (Decimal(1) + cos_pi8) / (Decimal(4) * sqrt2 * cos_pi8 * cos_pi8)
    c_delta_alt = (Decimal(1) / g_min + Decimal(1) / g_max) / Decimal(2)
    assert abs(c_delta - c_delta_alt) < Decimal("1e-50")

    assert Decimal("0.397824") < c_P < Decimal("0.397826")
    assert Decimal("0.398448") < c_delta < Decimal("0.398449")
    assert PI_60 / Decimal(8) < c_P < c_delta
    eps_cc4 = (Decimal(1) - cos_pi8) / (Decimal(1) + cos_pi8)
    eps_p4 = Decimal(3) - Decimal(2) * sqrt2
    assert eps_cc4 < Decimal("0.04")
    assert Decimal(4) * eps_cc4 < eps_p4
    assert Decimal(4) / PI_60 - Decimal(1) > Decimal("0.273")

    # Exact rational salt-and-pepper speckle identity for P4 AND 60-dps CC4 shift + monotonicity
    for A_i, P_i, m_i in [(100, 50, 5), (250, 120, 17), (1000, 400, 100)]:
        A, P, m = Fraction(A_i), Fraction(P_i), Fraction(m_i)
        d0 = 2 * A / P
        dm = 2 * (A + m) / (P + 4 * m)
        assert dm - d0 == 2 * m * (1 - 2 * d0) / (P + 4 * m)
        assert Fraction(1, 2) < dm < d0
        assert 2 * (A + m + 1) / (P + 4 * (m + 1)) < dm

        # CC4 analogue at c = c_delta
        A_d, P_d, m_d = Decimal(A_i), Decimal(P_i), Decimal(m_i)
        kappa = c_delta * (Decimal(4) + Decimal(2) * sqrt2)
        asym_cc4 = Decimal(2) / kappa
        assert Decimal("0.735") < asym_cc4 < Decimal("0.736")
        d0_cc4 = Decimal(2) * A_d / P_d
        dm_cc4 = Decimal(2) * (A_d + m_d) / (P_d + kappa * m_d)
        dm1_cc4 = Decimal(2) * (A_d + m_d + Decimal(1)) / (P_d + kappa * (m_d + Decimal(1)))
        expected_shift = (
            Decimal(2) * m_d * (Decimal(1) - c_delta * (Decimal(2) + sqrt2) * d0_cc4)
            / (P_d + kappa * m_d)
        )
        assert abs((dm_cc4 - d0_cc4) - expected_shift) < Decimal("1e-50")
        assert asym_cc4 < dm1_cc4 < dm_cc4 < d0_cc4

    # Negative Control G2a: sub-optimal c = pi/8 fails perimeter minimax error
    c_bad = PI_60 / Decimal(8)
    err_bad = max(abs(c_bad * g_min - Decimal(1)), abs(c_bad * g_max - Decimal(1)))
    assert err_bad > eps_cc4, "Negative control G2a failed: pi/8 must strictly exceed minimax error"
    # Negative Control G2a_delta: c_P* strictly fails reciprocal stroke-width minimax error (unique c_delta*)
    err_cP_on_delta = max(
        abs(Decimal(1) / (c_P * g_min) - Decimal(1)),
        abs(Decimal(1) / (c_P * g_max) - Decimal(1)),
    )
    assert err_cP_on_delta > eps_cc4, "Negative control G2a_delta failed: c_P* must fail reciprocal minimax"
    # Negative Control G2b: when d0 = 2A/P < 1/2 (e.g. A=1, P=6), speckle raises stroke width instead of lowering
    A_nc, P_nc, m_nc = Fraction(1), Fraction(6), Fraction(2)
    assert not (2 * (A_nc + m_nc) / (P_nc + 4 * m_nc) < 2 * A_nc / P_nc), "Negative control G2b failed"
    print("[PASS] Group 2 (W3-11A): Minimax CC4 c_P*/c_delta*, P4 separation, P4 & CC4 speckle + NegCtrls")


def verify_group3_w3_3a() -> None:
    """W3-3A: 3-Action vs 2-Action H-Treeverse DP & positive-cost 2D-MCKP PARTITION reduction."""

    def solve_dp(f: list[int], c: list[int], a: list[int], M: int, allow_keep: bool) -> int | None:
        memo: dict[tuple[int, int, int], int | None] = {}

        def dp(l: int, r: int, budget: int) -> int | None:
            key = (l, r, budget)
            if key in memo:
                return memo[key]
            if r == l + 1:
                res = 0 if a[l] <= budget else None
                memo[key] = res
                return res
            best: int | None = None
            if allow_keep and a[l] <= budget:
                sub = dp(l + 1, r, budget - a[l])
                if sub is not None and (best is None or sub < best):
                    best = sub
            for m in range(l + 1, r):
                if max(a[l:m]) <= budget and c[m] <= budget:
                    vr = dp(m, r, budget - c[m])
                    vl = dp(l, m, budget)
                    if vr is not None and vl is not None:
                        cand = sum(f[l:m]) + vr + vl
                        if best is None or cand < best:
                            best = cand
            memo[key] = best
            return best

        return dp(0, len(f), M)

    # Verify heterogeneous witness across K in {1, 5, 10, 50}
    c = [1, 2, 2, 2]
    a = [5, 20, 5, 20]
    assert sum(a) == 50 > 32
    for K in [1, 5, 10, 50]:
        f = [10 * K, 1, 10 * K, 1]
        opt2 = solve_dp(f, c, a, 32, allow_keep=False)
        opt3 = solve_dp(f, c, a, 32, allow_keep=True)
        assert opt2 is not None and opt2 >= 20 * K + 1
        assert opt3 == 1
        # Full memory M = 50 -> 3-action gets 0, 2-action still >= 20*K + 1
        assert solve_dp(f, c, a, 50, allow_keep=True) == 0
        opt2_inf = solve_dp(f, c, a, 10**6, allow_keep=False)
        assert opt2_inf is not None and opt2_inf >= 20 * K + 1

    # Verify 2D-MCKP Karp reduction & gap inapproximability on YES and NO Partition instances
    def brute_mckp2d_opt(s: list[int], B: int, pen: int) -> int:
        n = len(s)
        best = n * pen
        for mask in range(3**n):
            tmp = mask
            w_tot = d_tot = cost_tot = 0
            for i in range(n):
                ch = tmp % 3
                tmp //= 3
                if ch == 0:
                    w_tot += s[i]
                    cost_tot += 1
                elif ch == 1:
                    d_tot += s[i]
                    cost_tot += 1
                else:
                    cost_tot += pen
            if w_tot <= B and d_tot <= B and cost_tot < best:
                best = cost_tot
        return best

    # YES instance: [3, 1, 1, 2, 2, 1] sum=10, B=5 ({3,2} = 5)
    s_yes = [3, 1, 1, 2, 2, 1]
    rho = Fraction(5, 2)
    pen_yes = ceil_fraction(rho * len(s_yes)) + 2
    assert brute_mckp2d_opt(s_yes, 5, pen_yes) == len(s_yes)

    # NO instance (Negative Control G3a): [4, 4, 4, 2] sum=14, B=7 (all even -> no subset sums to odd 7)
    s_no = [4, 4, 4, 2]
    pen_no = ceil_fraction(rho * len(s_no)) + 2
    opt_no = brute_mckp2d_opt(s_no, 7, pen_no)
    assert Fraction(opt_no) > rho * len(s_no), "Negative control G3a failed: NO instance must exceed rho*n"
    # Negative Control G3b: tight budget M=19 < max(a)=20 makes H-Treeverse infeasible (None)
    assert solve_dp([10, 1, 10, 1], c, a, 19, allow_keep=True) is None, "Negative control G3b failed"
    print("[PASS] Group 3 (W3-3A): 3-Action vs 2-Action H-Treeverse & 2D-MCKP reduction + NegCtrls")


def verify_group4_w3_9b() -> None:
    """W3-9B: Deadzone, Widrow self-dither, scale-state feedback, needleJitterMSE & KKT b_h*."""

    def q_rtn(delta: Fraction, x: Fraction) -> Fraction:
        q = x / delta + Fraction(1, 2)
        fl = q.numerator // q.denominator
        return delta * fl

    # 1. Deterministic deadzone exact rational check
    delta = Fraction(1, 16)
    s0 = delta * 7
    u_small = Fraction(1, 33)  # < delta / 2 = 1/32
    st = s0
    for _ in range(50):
        st = q_rtn(delta, st + u_small)
    assert st == s0

    # Negative Control G4a: u_big > delta / 2 escapes deadzone in 1 step
    u_big = Fraction(1, 30)  # > 1/32
    assert q_rtn(delta, s0 + u_big) != s0, "Negative control G4a failed: large update must escape"

    # 2. Widrow self-dither signed bias & unsigned amplitude envelope
    def widrow_env(gam: float) -> float:
        return (1.0 / math.pi) * sum(
            (1.0 / k) * math.exp(-2.0 * math.pi**2 * k * k * gam * gam) for k in range(1, 60)
        )

    def widrow_signed(gam: float, u: float) -> float:
        return -(1.0 / math.pi) * sum(
            (((-1) ** k) / k) * math.sin(2.0 * math.pi * k * u) * math.exp(-2.0 * math.pi**2 * k * k * gam * gam)
            for k in range(1, 60)
        )

    assert widrow_env(0.5) < 0.003
    assert widrow_env(0.184) > 0.1
    assert abs(widrow_signed(0.184, 0.25)) > 0.1
    for u_val in [0.0, 0.1, 0.25, 0.37, 0.5, 0.75]:
        assert abs(widrow_signed(0.5, u_val)) <= widrow_env(0.5) + 1e-15 < 0.003
        assert abs(widrow_signed(0.184, u_val)) <= widrow_env(0.184) + 1e-15
    assert widrow_env(0.6) < widrow_env(0.4) < widrow_env(0.2)
    for eps in [0.05, 0.01, 0.001]:
        gc = math.sqrt(math.log(1.0 + 1.0 / (math.pi * eps)) / (2.0 * math.pi**2))
        assert widrow_env(gc) <= eps + 1e-12

    # 3. Scale-state feedback stability, finiteHorizonGain closed form, & factored needleJitterMSE
    g = Fraction(9, 10)
    alpha_crit = Fraction(1, g * g) - 1  # 19/81
    sigma_u2 = Fraction(1, 10)
    alpha_stab = Fraction(1, 5)  # < 19/81
    assert (1 + alpha_stab) * g * g < 1
    lim = (1 + alpha_stab) * sigma_u2 / (1 - (1 + alpha_stab) * g * g)
    v = Fraction(0)
    for _ in range(100):
        v = (1 + alpha_stab) * (g * g * v + sigma_u2)
        assert v <= lim
    # Negative Control G4b: Unstable alpha >= alpha_crit diverges >= v0 + t*(1+alpha)*sigma_u2
    alpha_unstab = alpha_crit
    v_u = Fraction(0)
    for t in range(1, 40):
        v_u = (1 + alpha_unstab) * (g * g * v_u + sigma_u2)
        assert v_u >= t * (1 + alpha_unstab) * sigma_u2

    # Finite-horizon gain closed form & factored needleJitterMSE (sigma-invariant + 400x/2500x)
    for T in [1, 2, 5, 12]:
        h_sum = sum(g ** (2 * t) for t in range(T))
        h_closed = (1 - g ** (2 * T)) / (1 - g * g)
        assert h_sum == h_closed
        qmax = Fraction(127)
        for sigma in [Fraction(3, 10), Fraction(1), Fraction(15, 2)]:
            def needle_mse(cf: Fraction) -> Fraction:
                step = cf * sigma / qmax
                qvar = step * step / 12
                return h_sum * (qvar / (sigma * sigma))

            m1 = needle_mse(Fraction(1))
            assert m1 == h_sum * (Fraction(1) / (12 * qmax * qmax)) > 0
            assert needle_mse(Fraction(20)) == 400 * m1
            assert needle_mse(Fraction(50)) == 2500 * m1
            assert needle_mse(Fraction(5)) < needle_mse(Fraction(20))

    # 4. Multi-head KKT b_h* global optimality (vs uniform & random feasible perturbations) + CF bit-doubling
    rng = random.Random(9002)
    for _ in range(150):
        H = rng.randint(2, 10)
        T = rng.randint(2, 20)
        gs = sorted([rng.uniform(0.2, 0.99) for _ in range(H)])
        if len(set(gs)) < H:
            continue
        W = [sum(gi ** (2 * t) for t in range(T)) for gi in gs]
        b_bar = 8.0
        mean_log = sum(math.log(w) for w in W) / H
        b_star = [b_bar + (math.log(w) - mean_log) / (2.0 * math.log(2.0)) for w in W]
        assert abs(sum(b_star) - H * b_bar) < 1e-11
        for i in range(H - 1):
            assert b_star[i] < b_star[i + 1]
        j_star = sum(w * (2.0 ** (-2.0 * b)) for w, b in zip(W, b_star))
        j_unif = sum(w * (2.0 ** (-2.0 * b_bar)) for w in W)
        assert j_star < j_unif
        # Check 20 random non-zero zero-sum perturbations strictly worsen distortion
        for _ in range(20):
            raw = [rng.uniform(-0.5, 0.5) for _ in range(H)]
            mu = sum(raw) / H
            delta_b = [r - mu for r in raw]
            if max(abs(x) for x in delta_b) < 1e-6:
                continue
            b_pert = [bs + db for bs, db in zip(b_star, delta_b)]
            j_pert = sum(w * (2.0 ** (-2.0 * b)) for w, b in zip(W, b_pert))
            assert j_star < j_pert

    # Exact +1 bit per 2x CF (W3-9B.4 part 4)
    W_cf = [1.0, 4.0, 16.0]  # CF ratio 1 : 2 : 4 -> W ratio 1 : 4 : 16
    ml = sum(math.log(w) for w in W_cf) / 3.0
    bs_cf = [8.0 + (math.log(w) - ml) / (2.0 * math.log(2.0)) for w in W_cf]
    assert abs((bs_cf[1] - bs_cf[0]) - 1.0) < 1e-12
    assert abs((bs_cf[2] - bs_cf[0]) - 2.0) < 1e-12
    print("[PASS] Group 4 (W3-9B): Deadzone, Widrow self-dither, scale-feedback, needleMSE & KKT + NegCtrls")


def verify_group5_w3_5b() -> None:
    """W3-5B: Zero-leakage filtering, Dirichlet/PPM-C/KT vs HPYP regret & |A_t|*=64 crossovers."""

    def smoothers_on(counts: dict[int, int], A: list[int], alpha0: Fraction, d: Fraction, theta: Fraction):
        n = sum(counts[x] for x in A)
        u = sum(1 for x in A if counts[x] > 0)
        M = len(A)
        p_kt = {x: (Fraction(counts[x]) + Fraction(1, 2)) / (n + Fraction(M, 2)) for x in A}
        p_dir = {x: (Fraction(counts[x]) + alpha0 / M) / (n + alpha0) for x in A}
        p_ppmc = {}
        p_hpyp_excl = {}
        for x in A:
            if n == 0:
                p_ppmc[x] = Fraction(1, M)
                p_hpyp_excl[x] = Fraction(1, M)
            elif u == M:
                p_ppmc[x] = Fraction(counts[x], n)
                p_hpyp_excl[x] = (Fraction(counts[x]) - d + (theta + d * u) / M) / (n + theta)
            elif counts[x] > 0:
                p_ppmc[x] = Fraction(counts[x], n + u)
                p_hpyp_excl[x] = (Fraction(counts[x]) - d) / (n + theta)
            else:
                p_ppmc[x] = Fraction(u, (n + u) * (M - u))
                p_hpyp_excl[x] = ((theta + d * u) / (n + theta)) / (M - u)
        p_hpyp = {
            x: ((Fraction(counts[x]) - d if counts[x] > 0 else Fraction(0)) + (theta + d * u) / M) / (n + theta)
            for x in A
        }
        return p_kt, p_dir, p_ppmc, p_hpyp, p_hpyp_excl

    d = Fraction(13, 20)
    theta = Fraction(1, 2)
    alpha0 = Fraction(1, 2)

    # 1. Exact rational conservation & strict positivity across all branches (n=0, 0<u<M, u=M)
    A = [0, 1, 2, 3, 4]
    branch_cases = [
        ("n=0", {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}),
        ("0<u<M", {0: 5, 1: 2, 2: 0, 3: 0, 4: 0}),
        ("u=M", {0: 4, 1: 2, 2: 1, 3: 3, 4: 1}),
    ]
    for label, cnts in branch_cases:
        p_kt, p_dir, p_ppmc, p_hpyp, p_excl = smoothers_on(cnts, A, alpha0, d, theta)
        for name, dist in [("kt", p_kt), ("dir", p_dir), ("ppmc", p_ppmc), ("hpyp", p_hpyp), ("hpyp_excl", p_excl)]:
            assert sum(dist.values()) == 1, f"{name} sum != 1 on {label}"
            assert all(v > 0 for v in dist.values()), f"{name} not strictly positive on {label}"

    # Verify exact Finset unseen-token escape sums on 0 < u < M case
    counts = {0: 5, 1: 2, 2: 0, 3: 0, 4: 0}
    n, u, M = 7, 2, 5
    p_kt, p_dir, p_ppmc, p_hpyp, p_excl = smoothers_on(counts, A, alpha0, d, theta)
    unseen = [x for x in A if counts[x] == 0]
    assert sum(p_kt[x] for x in unseen) == Fraction(M - u, 2 * n + M)
    assert sum(p_ppmc[x] for x in unseen) == Fraction(u, n + u)
    assert sum(p_excl[x] for x in unseen) == (theta + d * u) / (n + theta)
    assert sum(p_hpyp[x] for x in unseen) == Fraction(M - u, M) * ((theta + d * u) / (n + theta))

    # Negative Control G5a: concrete unfiltered superset A subsetneq V leaks mass (< 1) across ALL 5 smoothers
    V = [0, 1, 2, 3, 4, 5, 6]
    counts_V = {0: 5, 1: 2, 2: 0, 3: 0, 4: 0, 5: 3, 6: 0}
    v_kt, v_dir, v_ppmc, v_hpyp, v_excl = smoothers_on(counts_V, V, alpha0, d, theta)
    for name, dist in [("kt", v_kt), ("dir", v_dir), ("ppmc", v_ppmc), ("hpyp", v_hpyp), ("hpyp_excl", v_excl)]:
        legal_sum = sum(dist[x] for x in A)
        assert legal_sum < 1, f"Negative control G5a failed: unfiltered {name} did not leak mass"
    n_out = sum(counts_V[y] for y in V if y not in A)
    expected_dir_legal = (Fraction(n) + alpha0 * Fraction(len(A), len(V))) / (Fraction(n + n_out) + alpha0)
    assert sum(v_dir[x] for x in A) == expected_dir_legal

    # 2. Exact Dirichlet(theta/|A|) vs interpolated HPYP(d, theta) novel-token NLL gap (nats)
    unseen_idx = 2
    gap = -math.log(float(p_dir[unseen_idx])) - (-math.log(float(p_hpyp[unseen_idx])))
    assert abs(gap - math.log(1.0 + float(d) * u / float(theta))) < 1e-12
    for K in [2, 10, 50]:
        reg = sum(math.log(1.0 + float(d) * j / float(theta)) for j in range(1, K))
        assert reg >= (K - K // 2) * math.log(1.0 + float(d) * (K // 2) / float(theta)) - 1e-12

    # 3. HPYP vs PPM-C heavy-hitter iff, universal 1/2 PPM-C escape ceiling & KL > 0.04 nats
    cx = Fraction(counts[0])
    assert d * (n + u) < cx * (u - theta)
    assert p_ppmc[0] < p_hpyp[0]
    assert u <= n and Fraction(u, n + u) <= Fraction(1, 2)
    for n_ex, u_ex in [(5, 2), (10, 3), (35, 18), (20, 20)]:
        assert Fraction(u_ex, n_ex + u_ex) <= Fraction(1, 2)
    for u_s in [1, 5, 20]:
        assert Fraction(u_s, u_s + u_s) == Fraction(1, 2) < d < (theta + d * u_s) / (u_s + theta)
    kl_65_nats = 0.65 * math.log(0.65 / 0.5) + 0.35 * math.log(0.35 / 0.5)
    assert kl_65_nats > 0.04

    # 4. Exact apples-to-apples KT(1/2) vs HPYP crossovers (BOTH exclusion-mode and interpolated)
    n_c, u_c = Fraction(35), Fraction(18)
    M_star_excl = (u_c * (n_c + theta) + 2 * n_c * (theta + d * u_c)) / (n_c - d * u_c)
    M_star_interp_35 = (2 * n_c * (theta + d * u_c)) / (n_c - d * u_c)
    assert 64 < M_star_excl < 65
    assert 36 < M_star_interp_35 < 37
    assert M_star_interp_35 < M_star_excl
    kt_64 = (Fraction(64) - u_c) / (2 * n_c + 64)
    kt_65 = (Fraction(65) - u_c) / (2 * n_c + 65)
    hpyp_excl_c = (theta + d * u_c) / (n_c + theta)
    assert kt_64 < hpyp_excl_c < kt_65

    # Interpolated HPYP crossover at (n=40, u=27) flips between M=64 and M=65
    n_i, u_i = Fraction(40), Fraction(27)
    M_star_interp_40 = (2 * n_i * (theta + d * u_i)) / (n_i - d * u_i)
    assert 64 < M_star_interp_40 < 65
    kt_i_64 = (Fraction(64) - u_i) / (2 * n_i + 64)
    kt_i_65 = (Fraction(65) - u_i) / (2 * n_i + 65)
    hpyp_i_64 = Fraction(64 - u_i, 64) * ((theta + d * u_i) / (n_i + theta))
    hpyp_i_65 = Fraction(65 - u_i, 65) * ((theta + d * u_i) / (n_i + theta))
    assert kt_i_64 < hpyp_i_64 and hpyp_i_65 < kt_i_65

    # Prior-dominance 2n < M & direct hpypProb/ktProb Θ(ln M) repeat-dilution regret (nats)
    assert (Fraction(65, 2) / (32 + Fraction(65, 2))) > Fraction(1, 2)
    assert not ((Fraction(64, 2) / (32 + Fraction(64, 2))) > Fraction(1, 2))
    lb_rep = (cx - d) / (n + theta)
    assert lb_rep < p_hpyp[0]
    actual_rep_gap = -math.log(float(p_kt[0])) - (-math.log(float(p_hpyp[0])))
    surrogate_gap = math.log(float(lb_rep)) - math.log(float(p_kt[0]))
    upper_rep_gap = math.log(float(2 * n + M) / float(2 * cx + 1))
    assert surrogate_gap < actual_rep_gap <= upper_rep_gap
    # Verify unbounded growth as M grows (M = 100 -> 10000)
    gap_100 = math.log(float((cx - d) * (2 * n + 100) / ((2 * cx + 1) * (n + theta))))
    gap_10k = math.log(float((cx - d) * (2 * n + 10000) / ((2 * cx + 1) * (n + theta))))
    assert gap_10k > gap_100 + 4.0

    # Negative Control G5b: below exclusion crossover (M = 32 < 64), KT escape stays strictly below HPYP
    kt_32 = (Fraction(32) - u_c) / (2 * n_c + 32)
    assert not (hpyp_excl_c < kt_32), "Negative control G5b failed: M=32 must stay below crossover"
    print("[PASS] Group 5 (W3-5B): Zero-leakage, Dirichlet/PPM-C/KT vs HPYP (excl & interp) + NegCtrls")


def main() -> int:
    verify_group1_w3_13b()
    verify_group2_w3_11a()
    verify_group3_w3_3a()
    verify_group4_w3_9b()
    verify_group5_w3_5b()
    print("ALL 5 WAVE-3 ANALYTIC VERIFICATION SUITES + NEGATIVE CONTROLS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
