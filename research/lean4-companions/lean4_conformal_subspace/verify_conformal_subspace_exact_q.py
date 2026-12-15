#!/usr/bin/env python3
"""Pure-stdlib exact-Q + transcendental sanity & negative-control verifier for `lean4_conformal_subspace`.

Run with `python3 -S -B research/lean4-companions/lean4_conformal_subspace/verify_conformal_subspace_exact_q.py`.
Zero third-party imports (stdlib `fractions` and `math` only). Verifies every algebraic theorem
family in `ConformalSubspaceSpec.lean` in exact `Fraction` arithmetic, plus stdlib `math`
transcendental sanity checks (`log`/`atan`/`tan`/`exp`) and explicit negative controls that must
fail when safety guards are violated.
"""

from __future__ import annotations

from fractions import Fraction
import math


def _dot_q(u: list[Fraction], v: list[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def _matmul_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(a), len(a[0]), len(b[0])
    return [
        [sum((a[i][t] * b[t][j] for t in range(k)), Fraction(0)) for j in range(n)]
        for i in range(m)
    ]


def _matvec_q(a: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [_dot_q(row, x) for row in a]


def _transpose_q(a: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def _trace_q(a: list[list[Fraction]]) -> Fraction:
    return sum((a[i][i] for i in range(len(a))), Fraction(0))


def _solve_linear_q(a_in: list[list[Fraction]], b_in: list[Fraction]) -> list[Fraction]:
    """Exact Gauss-Jordan linear solver over Q."""
    n = len(b_in)
    aug = [list(a_in[i]) + [b_in[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), -1)
        assert piv >= 0, "Singular matrix in exact Q solver"
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(n + 1)]
    return [aug[i][n] for i in range(n)]


def verify_family1_conformal_pid_and_batch_lag() -> None:
    """Verify F1.1-F1.4: Conformal PID horizon/tan thresholds, telescoping, B>8 lag & DtACI."""
    c_sat = Fraction(3, 10)
    alpha = Fraction(1, 20)
    k_i = Fraction(3, 4)
    k_d = Fraction(7, 20)
    r_max = Fraction(99, 100)

    # F1.1: Exact rational brackets for BOTH smooth tan thresholds (r_+* < 3/4 < 99/100 and r_-* < 99/100)
    arg_up = (1 + k_d) / k_i
    arg_lo = (1 - alpha + k_d * alpha) / (k_i * alpha)
    assert arg_up == Fraction(9, 5)
    assert arg_lo == Fraction(129, 5)
    assert Fraction(7, 5) ** 2 < 2 and Fraction(12, 5) > arg_up  # tan(3*pi/8) = sqrt(2)+1 > 12/5 > 9/5
    # Lean F1.1 certificate via 5x angle-doubling: tan(pi/128) < 1/32 -> cot(pi/128) = tan(63*pi/128) > 32 > 129/5
    assert Fraction(32, 1) > arg_lo and Fraction(63, 64) < r_max
    assert 1.0 / math.tan(math.pi / 128.0) > 32.0 > float(arg_lo)
    r_plus_float = (2.0 / math.pi) * math.atan(float(arg_up))
    r_minus_float = (2.0 / math.pi) * math.atan(float(arg_lo))
    assert 0.0 < r_plus_float < 0.75 < 0.99
    assert 0.0 < r_minus_float < 0.99
    # Verify smooth tan crossing inequalities at worst-case |u_D| = k_d * alpha
    u_d_max = float(k_d * alpha)
    r_test_up = 0.5 * (r_plus_float + 0.99)
    r_test_lo = -0.5 * (r_minus_float + 0.99)
    assert float(alpha) - float(k_i * alpha) * math.tan(0.5 * math.pi * r_test_up) - (-u_d_max) <= 0.0
    assert float(alpha) - float(k_i * alpha) * math.tan(0.5 * math.pi * r_test_lo) - u_d_max >= 1.0

    # F1.2: Online (B=1) and Batched (B=16, B=32) Conformal PID exact telescoping & finite-horizon bound
    # Exercise both high-miss (upper wall) and zero-miss (lower wall) regimes so both branches fire.
    for b_sz in (1, 16, 32):
        t0 = max(40, 2 * b_sz)
        r_pos, r_neg = Fraction(3, 4), Fraction(99, 100)
        up_hits, lo_hits = 0, 0
        for regime, n_steps in (("high_miss", 60), ("zero_miss", 650 if b_sz == 1 else 60)):
            excess = Fraction(0)
            total_err = Fraction(0)
            for m in range(n_steps):
                t_eff = m * b_sz + t0
                h_val = float(c_sat) * t_eff / math.log(t_eff + 1.0)
                if float(excess) >= float(r_pos) * h_val:
                    errs = [Fraction(0)] * b_sz
                    up_hits += 1
                elif float(excess) <= -float(r_neg) * h_val:
                    errs = [Fraction(1)] * b_sz
                    lo_hits += 1
                elif regime == "high_miss":
                    k_miss = min(b_sz, (b_sz // 2) + 1) if (m % 3 == 0) else 0
                    errs = [Fraction(1)] * k_miss + [Fraction(0)] * (b_sz - k_miss)
                else:
                    errs = [Fraction(0)] * b_sz
                batch_sum = sum(errs, Fraction(0))
                total_err += batch_sum
                excess += batch_sum - b_sz * alpha
                t_next = (m + 1) * b_sz + t0
                h_next = float(c_sat) * t_next / math.log(t_next + 1.0)
                # Exact Q telescoping identity (zero float cast)
                assert total_err - (m + 1) * b_sz * alpha == excess
                assert -(float(r_neg) * h_next + b_sz * float(alpha)) <= float(excess) + 1e-12
                assert float(excess) <= float(r_pos) * h_next + b_sz * float(1 - alpha) + 1e-12
                avg_err = float(total_err) / float((m + 1) * b_sz)
                bound = (
                    float(max(r_pos, r_neg))
                    * float(c_sat)
                    * (1.0 + t0 / float((m + 1) * b_sz))
                    / math.log((m + 1) * b_sz + t0 + 1.0)
                    + float(max(alpha, 1 - alpha)) / float(m + 1)
                )
                assert abs(avg_err - float(alpha)) <= bound + 1e-12
        assert up_hits > 0 and lo_hits > 0

    # F1.3 Negative Control 1: unguarded pid_t0 = 40 < 2*B at B=32 breaches r_1 > 99/100,
    # while guarded pid_t0 = max(40, 2*B) = 64 stays strictly < 99/100!
    assert Fraction(68, 25) ** 17 < Fraction(73) ** 4
    assert Fraction(97) < Fraction(27, 10) ** 5
    r1_unguarded_lb = Fraction(32, 135) * Fraction(17, 4)
    r1_guarded_ub = Fraction(8, 45) * Fraction(5, 1)
    assert r1_unguarded_lb > r_max  # NEGATIVE CONTROL: unguarded t0=40 MUST breach 99/100!
    assert r1_guarded_ub < r_max    # GUARDED t0=64 MUST stay < 99/100!
    r1_unguarded_exact = (32.0 * 0.16) / (0.30 * 72.0 / math.log(73.0))
    r1_guarded_exact = (32.0 * 0.16) / (0.30 * 96.0 / math.log(97.0))
    assert r1_unguarded_exact > 0.99 and r1_guarded_exact < 0.99

    # F1.3 Part 3: Two-sided single-step non-oscillation check across saturation walls (B=4, t0=40)
    b_noosc, t0_noosc = 4, 40
    h_b = float(c_sat) * (b_noosc + t0_noosc) / math.log(b_noosc + t0_noosc + 1.0)
    r_pos_f, r_neg_f = 0.75, 0.99
    assert b_noosc * max(float(alpha), float(1 - alpha)) < (r_pos_f + r_neg_f) * h_b
    for m_step in (1, 2, 5):
        h_m = float(c_sat) * (m_step * b_noosc + t0_noosc) / math.log(m_step * b_noosc + t0_noosc + 1.0)
        h_m1 = float(c_sat) * ((m_step + 1) * b_noosc + t0_noosc) / math.log((m_step + 1) * b_noosc + t0_noosc + 1.0)
        assert -r_neg_f * h_m + b_noosc * float(1 - alpha) < r_pos_f * h_m1
        assert r_pos_f * h_m - b_noosc * float(alpha) > -r_neg_f * h_m1

    # F1.3 Negative Control 2: mid-batch sequential q_i >= q_0 strictly under-counts vs pre-batch q_0
    q0 = Fraction(1, 2)
    scores = [Fraction(3, 5), Fraction(7, 10), Fraction(4, 5)]
    q_seq = [Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)]
    pre_misses = sum(1 for s in scores if s > q0)
    seq_misses = sum(1 for s, qi in zip(scores, q_seq) if s > qi)
    assert seq_misses < pre_misses  # 1 < 3 (strict under-counting negative control!)

    # F1.4: Batched ACI + tau-delayed ACI exact rational telescoping + DtACI simplex/convex-hull/pinball
    gamma = Fraction(1, 20)
    b_aci = 16
    aci_lo_hits, aci_hi_hits = 0, 0
    for regime, n_steps in (("high_miss", 25), ("zero_miss", 35)):
        a_cur = alpha
        tot_e = Fraction(0)
        for m in range(n_steps):
            if a_cur <= 0:
                es = [Fraction(0)] * b_aci
                aci_lo_hits += 1
            elif a_cur >= 1:
                es = [Fraction(1)] * b_aci
                aci_hi_hits += 1
            elif regime == "high_miss":
                es = [Fraction(1)] * (4 if m % 2 == 0 else 0) + [Fraction(0)] * (
                    b_aci - (4 if m % 2 == 0 else 0)
                )
            else:
                es = [Fraction(0)] * b_aci
            tot_e += sum(es, Fraction(0))
            a_cur = a_cur + gamma * sum((alpha - ei for ei in es), Fraction(0))
            assert -(gamma * b_aci * (1 - alpha)) <= a_cur <= 1 + gamma * b_aci * alpha
        assert abs(tot_e / (n_steps * b_aci) - alpha) <= (
            1 + gamma * b_aci * max(alpha, 1 - alpha)
        ) / (gamma * n_steps * b_aci)
    assert aci_lo_hits > 0 and aci_hi_hits > 0

    tau_delay = 5
    e_stream = [Fraction(1 if t % 4 == 0 else 0) for t in range(30)]
    a_del = alpha
    for t in range(30):
        if t >= tau_delay:
            a_del = a_del + gamma * (alpha - e_stream[t - tau_delay])
    assert a_del - alpha == gamma * sum((alpha - e_stream[s] for s in range(30 - tau_delay)), Fraction(0))

    # DtACI Fixed-Share simplex, floor, and convex-combination range
    w = [Fraction(1, 5)] * 5
    losses = [0.01, 0.04, 0.02, 0.08, 0.03]
    expert_a = [-0.4, 0.02, 0.05, 0.12, 0.6]
    eta, sigma = 2.0, 0.01
    unnorm = [float(wk) * math.exp(-eta * (lk - min(losses))) for wk, lk in zip(w, losses)]
    z_sum = sum(unnorm)
    w_new = [(1.0 - sigma) * (u / z_sum) + sigma / 5.0 for u in unnorm]
    assert abs(sum(w_new) - 1.0) <= 1e-12
    assert all(wk >= sigma / 5.0 - 1e-15 for wk in w_new)
    a_mix = sum(wk * ak for wk, ak in zip(w_new, expert_a))
    assert min(expert_a) <= a_mix <= max(expert_a)

    # F1.4 Part 4: Pinball non-negativity & zero-iff in exact Q
    def pb_alpha(r: Fraction) -> Fraction:
        return alpha * r if r >= 0 else (alpha - 1) * r

    for beta_q in (Fraction(0), Fraction(1, 10), Fraction(1, 2)):
        for a_q in (Fraction(-1, 5), Fraction(0), Fraction(1, 10), Fraction(1, 2), Fraction(1)):
            v = pb_alpha(beta_q - a_q)
            assert v >= 0
            assert (v == 0) == (a_q == beta_q)


def verify_family2_hunter_lange_mm_and_batch_mvp() -> None:
    """Verify F2.1-F2.3: Exact-Q Hunter-Lange MM descent, KKT fixed point & BatchMVP patching."""
    eps = Fraction(1, 10)
    tau = Fraction(4, 5)

    def pinball_q(r: Fraction) -> Fraction:
        return tau * r if r >= 0 else (tau - 1) * r

    def huber_q(r: Fraction) -> Fraction:
        ar = abs(r)
        return (r * r) / (2 * eps) + eps / 2 if ar <= eps else ar

    def huber_deriv_q(r: Fraction) -> Fraction:
        return r / max(abs(r), eps)

    def quad_maj_q(r0: Fraction, r: Fraction) -> Fraction:
        return huber_q(r0) + (r * r - r0 * r0) / (2 * max(abs(r0), eps))

    def smooth_pinball_q(r: Fraction) -> Fraction:
        return Fraction(1, 2) * huber_q(r) + (tau - Fraction(1, 2)) * r

    # F2.1: Exact Q grid verification of Huber majorizer & envelopes
    grid = [Fraction(k, 20) for k in range(-10, 11)]
    for r0 in grid:
        assert quad_maj_q(r0, r0) == huber_q(r0)
        assert abs(r0) <= huber_q(r0) <= abs(r0) + eps / 2
        assert pinball_q(r0) <= smooth_pinball_q(r0) <= pinball_q(r0) + eps / 4
        lo_i = Fraction(1) if r0 > eps else Fraction(0)
        hi_i = Fraction(1) if r0 >= -eps else Fraction(0)
        assert lo_i <= (huber_deriv_q(r0) + 1) / 2 <= hi_i
        for r in grid:
            assert huber_q(r) <= quad_maj_q(r0, r)

    # F2.2: Exact-Q multi-step Hunter-Lange MM on 8x3 binary-group design matrix
    phi = [
        [Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]
    y = [Fraction(k, 4) for k in (1, 3, 5, 7, 2, 6, 4, 8)]
    lam = [Fraction(1, 100), Fraction(1, 2), Fraction(1, 2)]

    def f_smooth(th: list[Fraction]) -> Fraction:
        r = [y[i] - _dot_q(phi[i], th) for i in range(len(y))]
        return sum((smooth_pinball_q(ri) for ri in r), Fraction(0)) + Fraction(1, 2) * sum(
            (lam[j] * th[j] * th[j] for j in range(3)), Fraction(0)
        )

    def f_exact(th: list[Fraction]) -> Fraction:
        r = [y[i] - _dot_q(phi[i], th) for i in range(len(y))]
        return sum((pinball_q(ri) for ri in r), Fraction(0)) + Fraction(1, 2) * sum(
            (lam[j] * th[j] * th[j] for j in range(3)), Fraction(0)
        )

    theta = [Fraction(0), Fraction(0), Fraction(0)]
    phi_t = _transpose_q(phi)
    for _ in range(3):
        res = [y[i] - _dot_q(phi[i], theta) for i in range(len(y))]
        a = [Fraction(1, 2) / max(abs(ri), eps) for ri in res]
        a_mat = [
            [
                sum((phi_t[r][i] * a[i] * phi[i][c] for i in range(len(y))), Fraction(0))
                + (lam[r] if r == c else Fraction(0))
                for c in range(3)
            ]
            for r in range(3)
        ]
        rhs = [
            sum((phi_t[r][i] * (a[i] * y[i] + tau - Fraction(1, 2)) for i in range(len(y))), Fraction(0))
            for r in range(3)
        ]
        theta_new = _solve_linear_q(a_mat, rhs)
        dth = [theta_new[j] - theta[j] for j in range(3)]
        quad_drop = Fraction(1, 2) * _dot_q(dth, _matvec_q(a_mat, dth))
        assert f_smooth(theta) - f_smooth(theta_new) >= quad_drop
        if theta_new != theta:
            assert f_smooth(theta_new) < f_smooth(theta)
        assert f_exact(theta_new) <= f_smooth(theta_new) <= f_exact(theta_new) + len(y) * eps / 4
        theta = theta_new

    # Exact-Q BatchGCP KKT fixed-point check with strictly positive lam_star > 0 and exact A(th*) th* == rhs(th*)
    th_star = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
    res_s = [y[i] - _dot_q(phi[i], th_star) for i in range(len(y))]
    kkt_vals = [
        sum(
            (phi[i][j] * (Fraction(1, 2) * huber_deriv_q(res_s[i]) + (tau - Fraction(1, 2))) for i in range(len(y))),
            Fraction(0),
        )
        for j in range(3)
    ]
    lam_star = [kkt_vals[j] / th_star[j] for j in range(3)]
    assert all(lj > 0 for lj in lam_star), f"Expected strictly positive lam_star, got {lam_star}"
    a_star = [Fraction(1, 2) / max(abs(ri), eps) for ri in res_s]
    a_mat_star = [
        [
            sum((phi_t[r][i] * a_star[i] * phi[i][c] for i in range(len(y))), Fraction(0))
            + (lam_star[r] if r == c else Fraction(0))
            for c in range(3)
        ]
        for r in range(3)
    ]
    rhs_star = [
        sum((phi_t[r][i] * (a_star[i] * y[i] + tau - Fraction(1, 2)) for i in range(len(y))), Fraction(0))
        for r in range(3)
    ]
    assert _matvec_q(a_mat_star, th_star) == rhs_star  # Exact Q fixed-point verification!
    for j in range(3):
        g_idx = [i for i in range(len(y)) if phi[i][j] == 1]
        nj = Fraction(len(g_idx))
        cov_j = Fraction(sum(1 for i in g_idx if res_s[i] <= 0), len(g_idx))
        cov_hi = Fraction(sum(1 for i in g_idx if res_s[i] <= eps), len(g_idx))
        cov_lo = Fraction(sum(1 for i in g_idx if res_s[i] < -eps), len(g_idx))
        band_j = Fraction(sum(1 for i in g_idx if abs(res_s[i]) <= eps))
        assert cov_lo <= tau - lam_star[j] * th_star[j] / nj <= cov_hi
        assert abs(cov_j - tau) <= (band_j + abs(lam_star[j] * th_star[j])) / nj

    # F2.3: Exact-Q BatchMVP damped shift descent, clipping contraction & Delta=0 optimality iff
    r_sub = [Fraction(k, 5) for k in (-2, -1, 1, 2, 3, 4, 6, 7, 8, 9)]
    delta_star = Fraction(7, 5)
    assert sum(1 for ri in r_sub if ri < delta_star) <= tau * len(r_sub)
    assert tau * len(r_sub) <= sum(1 for ri in r_sub if ri <= delta_star)
    g0 = sum((pinball_q(ri) for ri in r_sub), Fraction(0))
    g_star = sum((pinball_q(ri - delta_star) for ri in r_sub), Fraction(0))
    for d_test in [Fraction(k, 5) for k in range(-5, 15)]:
        assert g_star <= sum((pinball_q(ri - d_test) for ri in r_sub), Fraction(0))
    eta_damp = Fraction(3, 10)
    delta_damped = eta_damp * delta_star
    g_damped = sum((pinball_q(ri - delta_damped) for ri in r_sub), Fraction(0))
    assert g_damped <= (1 - eta_damp) * g0 + eta_damp * g_star <= g0
    cov_after = Fraction(sum(1 for ri in r_sub if ri <= delta_damped), len(r_sub))
    gap_after = tau - cov_after
    assert gap_after > 0
    assert g0 - g_damped >= gap_after * len(r_sub) * delta_damped
    assert pinball_q(Fraction(1, 2) - min(Fraction(1), max(Fraction(0), Fraction(3)))) <= pinball_q(
        Fraction(1, 2) - Fraction(3)
    )
    # F2.3 Part 5: Delta = 0 exact optimality iff empirical quantile bracket (with & without zero ties)
    r_opt = [ri - delta_star for ri in r_sub]  # shifted so 0 is optimal (8/10 <= 0, 7/10 < 0)
    assert sum(1 for ri in r_opt if ri < 0) <= tau * len(r_opt) <= sum(1 for ri in r_opt if ri <= 0)
    g_opt0 = sum((pinball_q(ri) for ri in r_opt), Fraction(0))
    for d_test in [Fraction(k, 10) for k in range(-10, 11)]:
        assert g_opt0 <= sum((pinball_q(ri - d_test) for ri in r_opt), Fraction(0))
    assert Fraction(sum(1 for ri in r_opt if ri <= 0), len(r_opt)) >= tau
    # No-ties case: 4 negative, 1 positive at tau = 4/5 -> exact coverage == tau
    r_notie = [Fraction(-4), Fraction(-3), Fraction(-2), Fraction(-1), Fraction(1)]
    assert sum(1 for ri in r_notie if ri < 0) == tau * len(r_notie) == sum(1 for ri in r_notie if ri <= 0)
    assert Fraction(sum(1 for ri in r_notie if ri <= 0), len(r_notie)) == tau


def verify_family3_p_perp_escape_and_rms_clamp() -> None:
    """Verify F3.1-F3.3: P_perp OOD escape negative control & L-layer (1+eta)^L RMS-clamp."""
    # F3.1 Negative Control: P_perp gives 0 clean drift on unit on-manifold xClean yet 100% OOD pass-through
    u_mat = [[Fraction(1)], [Fraction(0)]]
    u_t = _transpose_q(u_mat)
    assert _matmul_q(u_t, u_mat) == [[Fraction(1)]]
    p_par = _matmul_q(u_mat, u_t)
    p_perp = [[(Fraction(1) if i == j else Fraction(0)) - p_par[i][j] for j in range(2)] for i in range(2)]
    m_scale = Fraction(7, 2)
    dw = [[Fraction(0), m_scale]]
    dw_proj = _matmul_q(dw, p_perp)
    x_clean = [Fraction(1), Fraction(0)]
    x_ood = [Fraction(0), Fraction(1)]
    assert _dot_q(x_clean, x_clean) == 1 and _matvec_q(p_par, x_clean) == x_clean
    assert _dot_q(x_ood, x_ood) == 1
    assert _matvec_q(dw_proj, x_clean) == [Fraction(0)]
    assert _matvec_q(dw_proj, x_ood) == [m_scale]  # gamma = 1 -> full M pass-through!
    x_mix = [Fraction(3, 5), Fraction(4, 5)]
    assert _dot_q(x_mix, x_mix) == Fraction(1)
    assert _matvec_q(dw_proj, x_mix) == [Fraction(4, 5) * m_scale]

    # F3.2 Exact-Q production clamp check (D=4, h=(0,0,0,0), Delta=(1,1,1,0), eps=1/4 -> exact rational sqrts!)
    # vecRmsEps(1/4, h) = sqrt(0 + 1/4) = 1/2, vecRmsEps(1/4, Delta) = sqrt(3/4 + 1/4) = 1
    eta_q = Fraction(1, 2)
    eps_q = Fraction(1, 4)
    sqrt_eps_q = Fraction(1, 2)
    h_rms_eps_q = Fraction(1, 2)
    d_rms_eps_q = Fraction(1, 1)
    scale_eps_q = min(Fraction(1), (eta_q * h_rms_eps_q) / (d_rms_eps_q + eps_q))
    assert scale_eps_q == Fraction(1, 5) and Fraction(0) < scale_eps_q <= Fraction(1)
    # Check squared RMS bound in exact Q: (scale_eps_q^2 * 3/4) <= (eta_q * h_rms_eps_q)^2
    assert (scale_eps_q ** 2) * Fraction(3, 4) <= (eta_q * h_rms_eps_q) ** 2
    assert eta_q * h_rms_eps_q <= eta_q * Fraction(0) + eta_q * sqrt_eps_q

    # F3.3: Exact-Q L-layer RMS-clamp envelope (ideal + eps>0) & unclamped rollout attainment
    eta = Fraction(3, 20)
    clamped_8 = (1 + eta) ** 8
    unclamped_8 = Fraction(1 + 2) ** 8
    assert clamped_8 < Fraction(306, 100)
    assert unclamped_8 == Fraction(6561)
    assert 2140 * clamped_8 < unclamped_8
    assert (1 - eta) == Fraction(17, 20) and (1 + eta) == Fraction(23, 20)

    # Exact-Q L-layer production rollout (D=1, h_0 = 1, sqrt(eps) = 1/2, Delta_l = eta * (h_l + sqrt_eps))
    h_cur = Fraction(1)
    for l_idx in range(1, 9):
        h_cur = h_cur + eta * (h_cur + sqrt_eps_q)
        expected_ub = (1 + eta) ** l_idx * Fraction(1) + ((1 + eta) ** l_idx - 1) * sqrt_eps_q
        assert h_cur == expected_ub
    # Exact-Q unclamped aligned rollout attainment: h_{l+1} = (I + M_l I) h_l -> exact product prod(1 + M_l)
    m_seq = [Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)]
    h_unclamped = Fraction(3, 4)
    prod_m = Fraction(1)
    for ml in m_seq:
        h_unclamped = (1 + ml) * h_unclamped
        prod_m *= 1 + ml
    assert h_unclamped == prod_m * Fraction(3, 4)


def verify_family4_thin_qr_mrl_and_modality_split() -> None:
    """Verify F4.1-F4.4: Canonical thin-QR isometry, MRL sign-flip negative control, Law of Total Cov."""
    # F4.1-F4.3: Exact rational 3x2 canonical thin-QR + MRL sign-flipping counterexample
    q_mat = [
        [Fraction(3, 5), Fraction(-4, 5)],
        [Fraction(4, 5), Fraction(3, 5)],
        [Fraction(0), Fraction(0)],
    ]
    r_mat = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    w_mat = _matmul_q(q_mat, r_mat)
    q_t = _transpose_q(q_mat)
    assert _matmul_q(q_t, q_mat) == [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]

    h1 = [Fraction(3, 5), Fraction(-4, 5)]
    h2 = [Fraction(7, 25), Fraction(24, 25)]
    x1 = _matvec_q(w_mat, h1)
    x2 = _matvec_q(w_mat, h2)
    assert x1 == [Fraction(1), Fraction(0), Fraction(0)]
    assert x2 == [Fraction(-3, 5), Fraction(4, 5), Fraction(0)]
    assert _dot_q(x1, x1) == 1 and _dot_q(x2, x2) == 1

    y1 = _matvec_q(q_t, x1)
    y2 = _matvec_q(q_t, x2)
    assert y1 == _matvec_q(r_mat, h1) and y2 == _matvec_q(r_mat, h2)
    assert _dot_q(x1, x2) == _dot_q(y1, y2) == Fraction(-3, 5)
    x1_rec = _matvec_q(q_mat, y1)
    x2_rec = _matvec_q(q_mat, y2)
    assert x1_rec == x1 and x2_rec == x2
    assert x1_rec[0] * x2_rec[0] == Fraction(-3, 5)
    # NEGATIVE CONTROL: Direct 1D MRL slice on Q^T x FLIPS SIGN (-3/5 -> +21/125)!
    true_mrl1 = x1[0] * x2[0]
    direct_slice_mrl1 = y1[0] * y2[0]
    assert true_mrl1 == Fraction(-3, 5) < 0
    assert direct_slice_mrl1 == Fraction(21, 125) > 0
    assert direct_slice_mrl1 != true_mrl1

    # F4.4: Exact-Q Law of Total Covariance, Modality-Split + Defl240 iff thresholds & Rayleigh dominance
    vis = [[Fraction(2), Fraction(1)], [Fraction(4), Fraction(3)]]
    txt = [[Fraction(-1), Fraction(1)], [Fraction(1), Fraction(-1)], [Fraction(0), Fraction(0)]]
    all_pts = vis + txt
    w1, w2 = Fraction(len(vis)), Fraction(len(txt))
    pi1, pi2 = w1 / (w1 + w2), w2 / (w1 + w2)
    assert pi1 + pi2 == 1

    def mean_q(pts: list[list[Fraction]]) -> list[Fraction]:
        return [sum((p[d] for p in pts), Fraction(0)) / len(pts) for d in range(2)]

    def cov_q(pts: list[list[Fraction]], mu: list[Fraction]) -> list[list[Fraction]]:
        out = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
        for p in pts:
            d = [p[0] - mu[0], p[1] - mu[1]]
            for a in range(2):
                for b in range(2):
                    out[a][b] += d[a] * d[b] / len(pts)
        return out

    mu1, mu2, mu_all = mean_q(vis), mean_q(txt), mean_q(all_pts)
    assert mu_all == [pi1 * mu1[d] + pi2 * mu2[d] for d in range(2)]
    c1, c2, c_all = cov_q(vis, mu1), cov_q(txt, mu2), cov_q(all_pts, mu_all)
    c_within = [[pi1 * c1[a][b] + pi2 * c2[a][b] for b in range(2)] for a in range(2)]
    dmu = [mu1[0] - mu2[0], mu1[1] - mu2[1]]
    c_rhs = [[c_within[a][b] + pi1 * pi2 * dmu[a] * dmu[b] for b in range(2)] for a in range(2)]
    assert c_all == c_rhs
    assert _trace_q(c_all) == _trace_q(c_within) + pi1 * pi2 * _dot_q(dmu, dmu)

    # Exact iff thresholds for D2 beating D1 (r=0) and D0 (single-mean Defl1)
    k0, k1, eps_ax = Fraction(1, 1), Fraction(256, 240), Fraction(1, 20)
    e_within = _trace_q(c_within)
    lam2 = Fraction(3, 5) * e_within
    lam0 = lam2 + Fraction(1, 4) * pi1 * pi2 * _dot_q(dmu, dmu)
    e_tot = _trace_q(c_all)
    mse_d1 = k0 * e_within
    mse_d0 = eps_ax * lam0 + k1 * (e_tot - lam0)
    mse_d2 = eps_ax * lam2 + k1 * (e_within - lam2)
    assert (mse_d2 < mse_d1) == ((k1 - k0) / (k1 - eps_ax) < lam2 / e_within)
    assert (mse_d2 < mse_d0) == ((1 - eps_ax / k1) * (lam0 - lam2) < pi1 * pi2 * _dot_q(dmu, dmu))
    assert mse_d2 < mse_d1 and mse_d2 < mse_d0

    # F4.4 Part 3: Exact-Q isotropic deflation MSE dominance, both strictness branches,
    # collinear eps_ax=0 equality boundary, and non-tautological unimodal (pi1=0) equality
    def iso_defl_mse_q(sigma_q2: Fraction, e_ax: Fraction, kap1: Fraction, tr_c: Fraction, lam: Fraction) -> Fraction:
        return sigma_q2 * (e_ax * lam + kap1 * (tr_c - lam))

    sigma_q2 = Fraction(1, 1)
    u0 = [Fraction(3, 5), Fraction(4, 5)]  # unit vector: 9/25 + 16/25 = 1
    assert _dot_q(u0, u0) == Fraction(1)
    u2 = u0  # satisfies u0^T c_within u0 <= u2^T c_within u2 (equality)
    lam2_ray = _dot_q(u2, _matvec_q(c_within, u2))
    lam0_ray = _dot_q(u0, _matvec_q(c_all, u0))
    orth_energy = _dot_q(dmu, dmu) - _dot_q(u0, dmu) ** 2  # 13 - (17/5)^2 = 36/25 > 0
    assert orth_energy == Fraction(36, 25) > 0
    # Strictness branch 1: eps_ax = 0, nonzero orthogonal component -> strict '<'
    assert iso_defl_mse_q(sigma_q2, Fraction(0), k1, _trace_q(c_within), lam2_ray) < iso_defl_mse_q(
        sigma_q2, Fraction(0), k1, _trace_q(c_all), lam0_ray
    )
    # Strictness branch 2: collinear dmu_par = u0 (orth_energy == 0) with eps_ax > 0 -> strict '<'
    dmu_par = list(u0)
    assert _dot_q(dmu_par, dmu_par) - _dot_q(u0, dmu_par) ** 2 == Fraction(0)
    c_all_par = [[c_within[a][b] + pi1 * pi2 * dmu_par[a] * dmu_par[b] for b in range(2)] for a in range(2)]
    lam0_par = _dot_q(u0, _matvec_q(c_all_par, u0))
    assert iso_defl_mse_q(sigma_q2, eps_ax, k1, _trace_q(c_within), lam2_ray) < iso_defl_mse_q(
        sigma_q2, eps_ax, k1, _trace_q(c_all_par), lam0_par
    )
    # Boundary negative control: collinear dmu_par with eps_ax == 0 gives exact equality (strict '<' fails!)
    assert iso_defl_mse_q(sigma_q2, Fraction(0), k1, _trace_q(c_within), lam2_ray) == iso_defl_mse_q(
        sigma_q2, Fraction(0), k1, _trace_q(c_all_par), lam0_par
    )
    # Unimodal text (pi1 = 0, pi2 = 1): explicitly reconstruct covAll & lam0 and verify exact equality
    pi1_u, pi2_u = Fraction(0), Fraction(1)
    c_all_uni = [[c_within[a][b] + pi1_u * pi2_u * dmu[a] * dmu[b] for b in range(2)] for a in range(2)]
    lam0_uni = _dot_q(u0, _matvec_q(c_all_uni, u0))
    assert pi1_u * pi2_u * _dot_q(dmu, dmu) == Fraction(0)
    assert c_all_uni == c_within
    assert iso_defl_mse_q(sigma_q2, eps_ax, k1, _trace_q(c_within), lam2_ray) == iso_defl_mse_q(
        sigma_q2, eps_ax, k1, _trace_q(c_all_uni), lam0_uni
    )


def verify_family5_hessian_nullspace_optimism() -> None:
    """Verify F5.1-F5.4: N < K nullspace optimism, 0 in-sample / >0 OOS negative control, fs-3lq8 ratios."""
    # F5.1-F5.2 & F5.4 Negative Control: N=1 < K=2
    x_mat = [[Fraction(1), Fraction(0)]]
    h_hat = _matmul_q(_transpose_q(x_mat), x_mat)  # diag(1, 0)
    h_true = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    dw_null = [[Fraction(0), Fraction(1)]]
    in_loss = _trace_q(_matmul_q(_matmul_q(dw_null, h_hat), _transpose_q(dw_null)))
    oos_loss = _trace_q(_matmul_q(_matmul_q(dw_null, h_true), _transpose_q(dw_null)))
    assert in_loss == Fraction(0)
    assert oos_loss == Fraction(1)
    assert _trace_q(h_true) / Fraction(1) == Fraction(2)

    # F5.3: Projector trace & exact ridge-damped OBS/LDLQ explosion
    for k_dim, n_obs in ((4, 2), (6, 2)):
        p_r = [[Fraction(1 if (i == j and i < n_obs) else 0) for j in range(k_dim)] for i in range(k_dim)]
        p_perp = [[Fraction(1 if i == j else 0) - p_r[i][j] for j in range(k_dim)] for i in range(k_dim)]
        assert _trace_q(p_r) == n_obs and _trace_q(p_perp) == k_dim - n_obs
        assert Fraction(k_dim) / _trace_q(p_perp) == Fraction(k_dim, k_dim - n_obs)
        assert Fraction(k_dim) / _trace_q(p_r) == Fraction(k_dim, n_obs)
        mu, d = Fraction(2, 1), Fraction(1, 10)
        h_r = [[mu * p_r[i][j] for j in range(k_dim)] for i in range(k_dim)]
        hd = [[h_r[i][j] + (d if i == j else 0) for j in range(k_dim)] for i in range(k_dim)]
        hd_inv = [
            [(Fraction(1) / (mu + d)) * p_r[i][j] + (Fraction(1) / d) * p_perp[i][j] for j in range(k_dim)]
            for i in range(k_dim)
        ]
        eye_k = [[Fraction(1 if i == j else 0) for j in range(k_dim)] for i in range(k_dim)]
        assert _matmul_q(hd, hd_inv) == eye_k
        tr_in = _trace_q(_matmul_q(_matmul_q(hd_inv, h_r), hd_inv))
        tr_oos = _trace_q(_matmul_q(hd_inv, hd_inv))
        expected_ratio = (Fraction(1) / mu) * (1 + Fraction(k_dim - n_obs, n_obs) * (1 + mu / d) ** 2)
        assert tr_oos / tr_in == expected_ratio

    # Exact fs-3lq8 & fs-u0nb ratios
    assert Fraction(9216 - 2048, 9216) == Fraction(7, 9)
    assert Fraction(2560 - 2048, 2560) == Fraction(1, 5)
    assert Fraction(9216, 2560) == Fraction(18, 5)
    assert Fraction(9216 - 2048, 2048) / Fraction(2560 - 2048, 2048) == Fraction(14, 1)
    # fs-u0nb asymptotic Marchenko-Pastur guard: N >= 2K iff N/(N-K) <= 2
    for k_dim in (1, 8, 64):
        for n_obs in range(k_dim + 1, 3 * k_dim + 1):
            assert (Fraction(n_obs, n_obs - k_dim) <= 2) == (2 * k_dim <= n_obs)


def main() -> None:
    verify_family1_conformal_pid_and_batch_lag()
    verify_family2_hunter_lange_mm_and_batch_mvp()
    verify_family3_p_perp_escape_and_rms_clamp()
    verify_family4_thin_qr_mrl_and_modality_split()
    verify_family5_hessian_nullspace_optimism()
    print(
        "OK: all 5 theorem families + negative controls verified "
        "(pure-stdlib exact Q + math transcendental sanity)."
    )


if __name__ == "__main__":
    main()
