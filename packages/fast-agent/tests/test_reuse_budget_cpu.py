"""Exhaustive pure-CPU tests for combinatorial adaptive holdout REUSE budgets and `SealedHoldoutVault` caps."""

from __future__ import annotations

import decimal
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import pytest

from fast_agent.tournament import (
    CertifiedReuseBudget,
    ReuseBudgetExhaustedError,
    SealedHoldoutVault,
    _log_queried_nodes_b_bits,
    _log_sum_comb_1_to_m,
    _log_sum_lower_half,
    bennett_rate,
    bernstein_rate,
    certified_reuse_budget,
    hoeffding_rate,
    n_adapt_histories,
    queried_nodes_b_bits,
    queried_nodes_cont,
    queried_nodes_halt,
    trinomial_exact_rate,
)

# ------------------------------------------------------------------ Helpers


def _exact_trinomial_tail_prob(n: int, p_plus: float, p_minus: float, delta: float) -> float:
    """Exact pure-stdlib multinomial tail P(sum_{i=1}^n d_i >= ceil(n * delta)) for d_i in {-1, 0, +1}."""
    p_flip = p_plus + p_minus
    p_zero = 1.0 - p_flip
    assert p_plus >= 0.0 and p_minus >= 0.0 and p_zero >= -1e-15
    p_zero = max(0.0, p_zero)
    s_min = math.ceil(n * delta - 1e-12)
    if s_min > n:
        return 0.0
    if s_min <= -n:
        return 1.0
    if p_flip == 0.0:
        return 1.0 if s_min <= 0 else 0.0
    q_plus = p_plus / p_flip
    q_minus = p_minus / p_flip

    lg_n1 = math.lgamma(n + 1)
    log_pflip = math.log(p_flip)
    log_pzero = math.log(p_zero) if p_zero > 0.0 else -math.inf
    log_qp = math.log(q_plus) if q_plus > 0.0 else -math.inf
    log_qm = math.log(q_minus) if q_minus > 0.0 else -math.inf

    total = 0.0
    for m in range(max(0, s_min), n + 1):
        if p_zero == 0.0 and m < n:
            continue
        if p_zero == 0.0 and m == n:
            log_pm = 0.0
        else:
            log_pm = lg_n1 - math.lgamma(m + 1) - math.lgamma(n - m + 1) + m * log_pflip + (n - m) * log_pzero
        k_start = (m + s_min + 1) // 2
        if k_start > m:
            continue
        lg_m1 = math.lgamma(m + 1)
        sub = 0.0
        for k in range(max(0, k_start), m + 1):
            if q_plus == 0.0 and k > 0:
                continue
            if q_minus == 0.0 and k < m:
                continue
            lp_cond = lg_m1 - math.lgamma(k + 1) - math.lgamma(m - k + 1)
            if k > 0:
                lp_cond += k * log_qp
            if m - k > 0:
                lp_cond += (m - k) * log_qm
            lp = log_pm + lp_cond
            if lp > -740.0:
                sub += math.exp(lp)
        total += sub
    return total


def _assert_exact_inversion(
    *,
    t_star: int,
    n_items: int,
    rate: float,
    prefactor: float,
    alpha: float,
    q_fn,
    label: str,
) -> None:
    """Verify exact log-space inversion: T* satisfies the tail bound and T* + 1 strictly violates it."""
    log_pref_over_alpha = math.log(prefactor / alpha)
    if t_star >= 1:
        q_ok = q_fn(t_star)
        assert q_ok >= 1, f"{label}: Q(T*)={q_ok} < 1"
        req_ok = (math.log(q_ok) + log_pref_over_alpha) / float(n_items)
        assert req_ok <= rate + 1e-15, f"{label}: T*={t_star} violated bound: req={req_ok} > rate={rate}"
    q_bad = q_fn(t_star + 1)
    req_bad = (math.log(q_bad) + log_pref_over_alpha) / float(n_items)
    assert req_bad > rate, f"{label}: T*+1={t_star + 1} did NOT violate bound: req={req_bad} <= rate={rate}"


# ------------------------------------------------------------------ 1. Exact Combinatorial Node Counts


def test_combinatorial_node_counts_exact_and_tree_enumeration() -> None:
    for t in range(0, 20):
        for k in range(0, 20):
            expected_n = sum(math.comb(t, j) for j in range(0, min(t, k) + 1))
            assert n_adapt_histories(t, k) == expected_n
            expected_cont = sum(math.comb(t, r) for r in range(1, min(t, k + 1) + 1))
            assert queried_nodes_cont(t, k) == expected_cont
            assert queried_nodes_cont(t, k) == n_adapt_histories(t, k + 1) - 1
            if k >= 1:
                expected_halt = sum(math.comb(t, r) for r in range(1, min(t, k) + 1))
                assert queried_nodes_halt(t, k) == expected_halt
                assert queried_nodes_halt(t, k) == n_adapt_histories(t, k) - 1
                assert queried_nodes_halt(t, k) == queried_nodes_cont(t, k - 1)

    # Brute-force binary decision tree node count verification for T <= 9.
    for t in range(1, 10):
        for k in range(1, 6):
            halt_nodes = sum(
                1
                for step in range(t)
                for prefix in itertools.product((0, 1), repeat=step)
                if sum(prefix) < k
            )
            assert queried_nodes_halt(t, k) == halt_nodes

        for k in range(0, 5):
            cont_nodes = sum(
                1
                for step in range(t)
                for prefix in itertools.product((0, 1), repeat=step)
                if sum(prefix) <= k
            )
            assert queried_nodes_cont(t, k) == cont_nodes

    # Reject-only K=0 under continue_after_k has exactly T queried nodes (1 per step).
    for t in range(0, 25):
        assert queried_nodes_cont(t, 0) == t
        assert queried_nodes_halt(t, 1) == t

    # b-bit channel exact integer arithmetic and Q_b(1) == 1 invariant.
    for b in (1, 2, 4, 8, 16, 64, 256, 1024):
        assert queried_nodes_b_bits(0, b) == 0
        assert queried_nodes_b_bits(1, b) == 1
        assert queried_nodes_b_bits(2, b) == 1 + (1 << b)
        assert queried_nodes_b_bits(3, b) == 1 + (1 << b) + (1 << (2 * b))
    for t in range(0, 20):
        assert queried_nodes_b_bits(t, 1) == (1 << t) - 1
    assert queried_nodes_b_bits(10, 16) == (2 ** (16 * 10) - 1) // (2**16 - 1)
    assert isinstance(queried_nodes_b_bits(10, 16), int)

    # Log-space helpers match exact integer logs across small, medium, and large (> 4096) regimes.
    for t, m in ((50, 3), (50, 25), (50, 49), (50, 50), (10000, 4097), (10000, 5000), (10000, 5900), (10000, 9999)):
        c = 1
        exact_sum = 0
        for r in range(1, min(t, m) + 1):
            c = (c * (t - r + 1)) // r
            exact_sum += c
        approx_log = _log_sum_comb_1_to_m(t, m)
        exact_log = math.log(exact_sum)
        assert approx_log >= exact_log - 1e-15
        assert abs(approx_log - exact_log) / max(1.0, exact_log) < 2e-12

    for t, b in ((1, 16), (2, 16), (10, 16), (100, 16), (5, 2000)):
        approx_log = _log_queried_nodes_b_bits(t, b)
        exact_log = math.log(queried_nodes_b_bits(t, b))
        assert abs(approx_log - exact_log) / max(1.0, abs(exact_log)) < 1e-14


# ------------------------------------------------------------------ 2. Exact Rate Functions & Identities


def test_rate_functions_ordering_stability_and_kl_identity() -> None:
    # R=2 paired Hoeffding rate is exactly 4x looser than R=1 single-score Hoeffding.
    for d in (0.01, 0.05, 0.10, 0.25):
        assert math.isclose(hoeffding_rate(d, 1.0), 4.0 * hoeffding_rate(d, 2.0), rel_tol=1e-15)

    # Bennett strictly dominates Bernstein across all regimes, including tiny delta (Taylor branch).
    for m in (1.0, 2.0):
        for v in (1e-3, 0.05, 0.25, (m / 2.0) ** 2):
            for d in (1e-8, 1e-5, 1e-4, 1e-3, 0.05, 0.10, 0.50):
                rbenn = bennett_rate(d, v, m)
                rbern = bernstein_rate(d, v, m)
                assert rbenn > rbern > 0.0, f"Expected Bennett > Bernstein for d={d}, v={v}, m={m}"

    # Verify continuity of Bennett across the Taylor threshold u = 1e-4.
    r_below = bennett_rate(0.999999e-4 * 0.05 / 2.0, 0.05, 2.0)
    r_above = bennett_rate(1.000001e-4 * 0.05 / 2.0, 0.05, 2.0)
    assert abs(r_above - r_below) / r_above < 1e-5

    # Trinomial exact rate: matches textbook quadratic root formula, Rademacher KL at v=1, and dominates M=2 Bennett & R=2 Hoeffding.
    for v in (0.01, 0.05, 0.10, 0.25, 0.50, 1.0):
        for d in (1e-6, 0.01, 0.05, 0.08, 0.10, 0.25, 0.50, 0.90):
            rt = trinomial_exact_rate(d, v)
            assert rt > hoeffding_rate(d, 2.0)
            assert rt > bennett_rate(d, v, 2.0)
            assert rt > bernstein_rate(d, v, 2.0)
            if d >= 1e-3:
                disc = (d * (1.0 - v)) ** 2 + (v * v) * (1.0 - d * d)
                u_star = (d * (1.0 - v) + math.sqrt(disc)) / (v * (1.0 - d))
                ref = d * math.log(u_star) - math.log(1.0 + v * (0.5 * (u_star + 1.0 / u_star) - 1.0))
                assert math.isclose(rt, ref, rel_tol=1e-12, abs_tol=1e-14)

    # Exact Rademacher binary KL divergence at v = 1.0.
    for d in (0.01, 0.10, 0.50, 0.90, 0.99):
        kl = 0.5 * (1.0 + d) * math.log(1.0 + d) + 0.5 * (1.0 - d) * math.log(1.0 - d)
        assert math.isclose(trinomial_exact_rate(d, 1.0), kl, rel_tol=1e-13, abs_tol=1e-15)

    # Cancellation-free accuracy at tiny delta = 1e-8 (asymptotic rate ~ delta^2 / (2*v)).
    rt_tiny = trinomial_exact_rate(1e-8, 0.05)
    asymp = (1e-8) ** 2 / (2.0 * 0.05)
    assert math.isclose(rt_tiny, asymp, rel_tol=1e-6)


# ------------------------------------------------------------------ 3. Exact Inversion & Verification Table


def test_certified_reuse_budget_table_and_exact_inversion() -> None:
    # Paired R=2, v=0.05, K=3, alpha=0.05 (Protocol A halt_on_k, 1-bit vs 16-bit, General vs Binary Paired One-Sided).
    expected_paired = [
        # (n, delta, T_bennett_2s, T_bernstein_2s, T_16bit_2s, T_tri_1s, T_16bit_tri_1s)
        (200, 0.10, 15, 9, 1, 188, 2),
        (400, 0.08, 59, 32, 1, 1268, 2),
        (400, 0.10, 451, 161, 2, 52807, 3),
        (1000, 0.05, 117, 78, 2, 1733, 2),
    ]
    for n, delta, exp_benn, exp_bern, exp_16_gen, exp_tri, exp_16_tri in expected_paired:
        b_gen = certified_reuse_budget(
            n, 3, delta, alpha=0.05, score_range=2.0, feedback_bits=1, paired_variance=0.05, protocol="halt_on_k"
        )
        assert b_gen.certified_max_queries_bennett == exp_benn
        assert b_gen.certified_max_queries_bernstein == exp_bern
        assert b_gen.certified_max_queries_trinomial is None
        assert b_gen.certified_max_queries == exp_benn
        assert b_gen.winning_bound == "bennett"
        assert b_gen.channel_leakage_alarm is False
        assert b_gen.cell_summary_max_queries is None
        assert b_gen.one_bit_max_queries == exp_benn

        q_halt = lambda t: queried_nodes_halt(t, 3)  # noqa: E731
        _assert_exact_inversion(
            t_star=b_gen.certified_max_queries_hoeffding,
            n_items=n,
            rate=hoeffding_rate(delta, 2.0),
            prefactor=2.0,
            alpha=0.05,
            q_fn=q_halt,
            label=f"hoeff_r2 n={n} d={delta}",
        )
        _assert_exact_inversion(
            t_star=b_gen.certified_max_queries_bernstein,
            n_items=n,
            rate=bernstein_rate(delta, 0.05, 2.0),
            prefactor=2.0,
            alpha=0.05,
            q_fn=q_halt,
            label=f"bern_r2 n={n} d={delta}",
        )
        _assert_exact_inversion(
            t_star=b_gen.certified_max_queries_bennett,
            n_items=n,
            rate=bennett_rate(delta, 0.05, 2.0),
            prefactor=2.0,
            alpha=0.05,
            q_fn=q_halt,
            label=f"benn_r2 n={n} d={delta}",
        )
        assert b_gen.certified_margin_at_queries(exp_benn) <= delta + 1e-12
        assert b_gen.certified_margin_at_queries(exp_benn + 1) > delta
        assert b_gen.tail_probability_bound(exp_benn) <= 0.05 + 1e-15
        assert b_gen.tail_probability_bound(exp_benn + 1) > 0.05

        # 16-bit channel collapse (General Bennett M=2).
        b_16 = certified_reuse_budget(
            n, 3, delta, alpha=0.05, score_range=2.0, feedback_bits=16, paired_variance=0.05, protocol="halt_on_k"
        )
        assert b_16.certified_max_queries == exp_16_gen
        assert b_16.cell_summary_max_queries == exp_16_gen
        assert b_16.one_bit_max_queries == exp_benn
        assert b_16.channel_leakage_alarm is True
        assert b_16.channel_leakage_warning is not None and "CHANNEL LEAKAGE ALARM" in b_16.channel_leakage_warning
        _assert_exact_inversion(
            t_star=b_16.certified_max_queries_bennett,
            n_items=n,
            rate=bennett_rate(delta, 0.05, 2.0),
            prefactor=2.0,
            alpha=0.05,
            q_fn=lambda t: queried_nodes_b_bits(t, 16),
            label=f"benn_16bit n={n} d={delta}",
        )

        # Opt-in exact one-sided binary paired trinomial mode.
        b_tri = certified_reuse_budget(
            n,
            3,
            delta,
            alpha=0.05,
            score_range=2.0,
            feedback_bits=1,
            paired_variance=0.05,
            protocol="halt_on_k",
            mode="binary_paired_one_sided",
        )
        assert b_tri.certified_max_queries_trinomial == exp_tri
        assert b_tri.certified_max_queries == exp_tri
        assert b_tri.winning_bound == "trinomial_exact"
        assert b_tri.two_sided is False and b_tri.prefactor == 1.0
        _assert_exact_inversion(
            t_star=exp_tri,
            n_items=n,
            rate=trinomial_exact_rate(delta, 0.05),
            prefactor=1.0,
            alpha=0.05,
            q_fn=q_halt,
            label=f"tri_1s n={n} d={delta}",
        )
        assert b_tri.certified_margin_at_queries(exp_tri) <= delta + 1e-12
        assert b_tri.certified_margin_at_queries(exp_tri + 1) > delta

        b_tri_16 = certified_reuse_budget(
            n,
            3,
            delta,
            alpha=0.05,
            score_range=2.0,
            feedback_bits=16,
            paired_variance=0.05,
            protocol="halt_on_k",
            mode="binary_paired_one_sided",
        )
        assert b_tri_16.certified_max_queries == exp_16_tri
        assert b_tri_16.cell_summary_max_queries == exp_16_tri
        assert b_tri_16.one_bit_max_queries == exp_tri
        assert b_tri_16.channel_leakage_alarm is True

    # Single-score R=1 Hoeffding, K=3, alpha=0.05 (1-bit vs 16-bit) + explicit closed-form gate check.
    for n, delta, exp_1bit, exp_16bit in ((1000, 0.08, 37, 1), (1000, 0.10, 417, 2)):
        bh = certified_reuse_budget(n, 3, delta, alpha=0.05, score_range=1.0, feedback_bits=1)
        assert bh.certified_max_queries_hoeffding == exp_1bit
        assert bh.certified_max_queries == exp_1bit
        assert bh.certified_max_queries_bennett is None
        assert bh.certified_max_queries_bernstein is None
        assert bh.winning_bound == "hoeffding"
        q_ok = queried_nodes_halt(exp_1bit, 3)
        q_bad = queried_nodes_halt(exp_1bit + 1, 3)
        assert math.sqrt((1.0**2) * math.log(2.0 * q_ok / 0.05) / (2.0 * n)) <= delta
        assert math.sqrt((1.0**2) * math.log(2.0 * q_bad / 0.05) / (2.0 * n)) > delta
        assert bh.certified_margin_at_queries(exp_1bit) <= delta + 1e-12
        assert bh.certified_margin_at_queries(exp_1bit + 1) > delta

        bh_16 = certified_reuse_budget(n, 3, delta, alpha=0.05, score_range=1.0, feedback_bits=16)
        assert bh_16.certified_max_queries == exp_16bit
        assert bh_16.cell_summary_max_queries == exp_16bit
        assert bh_16.one_bit_max_queries == exp_1bit
        assert bh_16.channel_leakage_alarm is True

    # Large-variance crossover: when v = (R/2)^2, Hoeffding strictly beats Bennett M=R and wins `max(...)`.
    b_cross = certified_reuse_budget(
        n_items=200, max_promotions=3, min_margin=0.40, alpha=0.05, score_range=2.0, paired_variance=1.0
    )
    assert b_cross.certified_max_queries_hoeffding > b_cross.certified_max_queries_bennett
    assert b_cross.certified_max_queries == b_cross.certified_max_queries_hoeffding
    assert b_cross.winning_bound == "hoeffding"

    # Protocol B (`continue_after_k`), including K=0 reject-only queries and equivalence I_cont(T, K) == I_halt(T, K+1).
    b_cont_k0 = certified_reuse_budget(
        n_items=400, max_promotions=0, min_margin=0.10, alpha=0.05, score_range=2.0, paired_variance=0.05,
        protocol="continue_after_k",
    )
    b_halt_k1 = certified_reuse_budget(
        n_items=400, max_promotions=1, min_margin=0.10, alpha=0.05, score_range=2.0, paired_variance=0.05,
        protocol="halt_on_k",
    )
    assert b_cont_k0.certified_max_queries == b_halt_k1.certified_max_queries
    assert b_cont_k0.certified_max_queries > 0
    _assert_exact_inversion(
        t_star=b_cont_k0.certified_max_queries_bennett,
        n_items=400,
        rate=bennett_rate(0.10, 0.05, 2.0),
        prefactor=2.0,
        alpha=0.05,
        q_fn=lambda t: queried_nodes_cont(t, 0),
        label="continue_after_k K=0",
    )

    # Insufficient holdout size -> T* == 0 cleanly (T=1 violates bound).
    b_tiny = certified_reuse_budget(n_items=5, max_promotions=1, min_margin=0.10, alpha=0.05, score_range=2.0)
    assert b_tiny.certified_max_queries == 0
    assert b_tiny.certified_margin_at_queries(1) > 0.10

    # Frozen immutability, margin breakdown ordering, one-sided general mode, and strict JSON serialization.
    b_tri_ref = certified_reuse_budget(
        400, 3, 0.08, alpha=0.05, score_range=2.0, paired_variance=0.05, mode="binary_paired_one_sided"
    )
    assert isinstance(b_tri_ref, CertifiedReuseBudget)
    assert b_tri_ref == certified_reuse_budget(
        400, 3, 0.08, alpha=0.05, score_range=2.0, paired_variance=0.05, mode="binary_paired_one_sided"
    )
    assert "CertifiedReuseBudget(" in repr(b_tri_ref)
    bd = b_tri_ref.certified_margin_breakdown(100)
    assert set(bd.keys()) == {"hoeffding", "bernstein", "bennett", "trinomial_exact"}
    assert bd["trinomial_exact"] < bd["bennett"] < bd["bernstein"]
    assert b_tri_ref.certified_margin_at_queries(100) == min(bd.values())
    assert b_tri_ref.queried_nodes(100) == queried_nodes_halt(100, 3)
    with pytest.raises(ValueError):
        b_tri_ref.certified_margin_at_queries(0)
    with pytest.raises(ValueError):
        b_tri_ref.certified_margin_at_queries(True)  # type: ignore[arg-type]

    b_gen_1s = certified_reuse_budget(
        400, 3, 0.08, alpha=0.05, score_range=2.0, paired_variance=0.05, mode="general", two_sided=False
    )
    assert b_gen_1s.prefactor == 1.0 and b_gen_1s.two_sided is False
    _assert_exact_inversion(
        t_star=b_gen_1s.certified_max_queries_bennett,
        n_items=400,
        rate=bennett_rate(0.08, 0.05, 2.0),
        prefactor=1.0,
        alpha=0.05,
        q_fn=lambda t: queried_nodes_halt(t, 3),
        label="general one-sided bennett",
    )

    with pytest.raises(AttributeError):
        b_tiny.certified_max_queries = 99  # type: ignore[misc]
    with pytest.raises(AttributeError):
        delattr(b_tiny, "n_items")
    encoded = json.dumps(b_tiny.to_dict(), allow_nan=False)
    assert json.loads(encoded)["certified_max_queries"] == 0


# ------------------------------------------------------------------ 4. Exact Finite-n Multinomial Tail & Counterexamples


def test_exact_multinomial_finite_n_tail_and_continuous_counterexample() -> None:
    checked = 0
    for n in (50, 200, 400):
        for v in (0.05, 0.25):
            q_var = 0.5 * (1.0 - math.sqrt(1.0 - v))
            distributions = (
                ("symmetric", 0.5 * v, 0.5 * v),
                ("asymmetric_flip", 0.3 * v, 0.7 * v),
                ("high_flip_var_ceiling", q_var, 1.0 - q_var),
            )
            for delta in (0.04, 0.08, 0.10, 0.20, 0.40):
                rate = trinomial_exact_rate(delta, v)
                bound = math.exp(-n * rate)
                for name, p_plus, p_minus in distributions:
                    exact_p = _exact_trinomial_tail_prob(n, p_plus, p_minus, delta)
                    assert exact_p <= bound + 1e-15, (
                        f"Finite-n violation ({name}): n={n}, v={v}, delta={delta}, "
                        f"P={exact_p:.6e} > exp(-n*I)={bound:.6e}"
                    )
                    checked += 1
    assert checked == 3 * 2 * 5 * 3

    # Continuous counterexample on [-1, 1]: d = +1 w.p. 1/21, d = -1/20 w.p. 20/21 -> mu = 0, Var(d) = 0.05.
    p_c = 1.0 / 21.0
    a_c = 1.0 / 20.0
    t_test = 2.0
    mu_c = p_c * 1.0 + (1.0 - p_c) * (-a_c)
    var_c = p_c * 1.0 + (1.0 - p_c) * (a_c * a_c)
    assert abs(mu_c) < 1e-15 and math.isclose(var_c, 0.05, rel_tol=1e-15)
    mgf_cont = p_c * math.exp(t_test) + (1.0 - p_c) * math.exp(-t_test * a_c)
    tri_mgf_bound = 1.0 + 0.05 * (math.cosh(t_test) - 1.0)
    assert mgf_cont > tri_mgf_bound

    # Centered estimation counterexample on {-1, +1} with Var = 0.05, mu < 0: M=1 Bennett FAILS, M=2 Bennett HOLDS.
    q_ex = 0.5 * (1.0 - math.sqrt(1.0 - 0.05))
    mu_ex = 2.0 * q_ex - 1.0
    mgf_centered = math.exp(-t_test * mu_ex) * (q_ex * math.exp(t_test) + (1.0 - q_ex) * math.exp(-t_test))
    bennett_m1 = math.exp(0.05 * (math.exp(t_test) - 1.0 - t_test))
    bennett_m2 = math.exp((0.05 / 4.0) * (math.exp(2.0 * t_test) - 1.0 - 2.0 * t_test))
    assert mgf_centered > bennett_m1
    assert mgf_centered <= bennett_m2


# ------------------------------------------------------------------ 5. Fail-Closed Input Validation


def test_fail_closed_validation_and_binary_paired_guard() -> None:
    with pytest.raises(ValueError, match="K"):
        queried_nodes_halt(10, 0)
    with pytest.raises(ValueError, match="halt_on_k"):
        certified_reuse_budget(400, 0, 0.10, protocol="halt_on_k")

    for bad_int in (True, False, 0, -1, 1.5, "10", None):
        with pytest.raises(ValueError):
            certified_reuse_budget(bad_int, 3, 0.10)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            certified_reuse_budget(400, 3, 0.10, feedback_bits=bad_int)  # type: ignore[arg-type]
    for bad_k in (True, False, -1, 1.5, None):
        with pytest.raises(ValueError):
            certified_reuse_budget(400, bad_k, 0.10, protocol="continue_after_k")  # type: ignore[arg-type]
    for bad_float in (True, False, 0.0, -0.1, float("nan"), float("inf"), float("-inf"), "0.1"):
        with pytest.raises(ValueError):
            certified_reuse_budget(400, 3, bad_float)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            certified_reuse_budget(400, 3, 0.10, alpha=bad_float)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            certified_reuse_budget(400, 3, 0.10, score_range=bad_float)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            certified_reuse_budget(400, 3, 0.10, paired_variance=bad_float)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="alpha"):
        certified_reuse_budget(400, 3, 0.10, alpha=1.0)
    with pytest.raises(ValueError, match="min_margin"):
        certified_reuse_budget(400, 3, 2.5, score_range=2.0)
    with pytest.raises(ValueError, match="protocol"):
        certified_reuse_budget(400, 3, 0.10, protocol="invalid")
    with pytest.raises(ValueError, match="mode"):
        certified_reuse_budget(400, 3, 0.10, mode="invalid")

    assert certified_reuse_budget(400, 3, 0.10, score_range=1.0, paired_variance=0.25).paired_variance == 0.25
    assert certified_reuse_budget(400, 3, 0.10, score_range=2.0, paired_variance=1.0).paired_variance == 1.0
    with pytest.raises(ValueError, match="paired_variance"):
        certified_reuse_budget(400, 3, 0.10, score_range=1.0, paired_variance=0.250001)
    with pytest.raises(ValueError, match="paired_variance"):
        certified_reuse_budget(400, 3, 0.10, score_range=2.0, paired_variance=1.000001)
    with pytest.raises(ValueError, match="paired_variance"):
        certified_reuse_budget(400, 3, 0.10, score_range=2.0, paired_variance=0.0)

    with pytest.raises(ValueError, match="score_range == 2.0"):
        certified_reuse_budget(
            400, 3, 0.10, score_range=1.0, paired_variance=0.05, mode="binary_paired_one_sided"
        )
    with pytest.raises(ValueError, match="paired_variance"):
        certified_reuse_budget(
            400, 3, 0.10, score_range=2.0, paired_variance=None, mode="binary_paired_one_sided"
        )
    with pytest.raises(ValueError, match="0 < min_margin < 1.0"):
        certified_reuse_budget(
            400, 3, 1.0, score_range=2.0, paired_variance=0.05, mode="binary_paired_one_sided"
        )
    with pytest.raises(ValueError, match="two-sided"):
        certified_reuse_budget(
            400, 3, 0.10, score_range=2.0, paired_variance=0.05, mode="binary_paired_one_sided", two_sided=True
        )
    with pytest.raises(ValueError, match="continuous"):
        certified_reuse_budget(
            400,
            3,
            0.10,
            score_range=2.0,
            paired_variance=0.05,
            mode="binary_paired_one_sided",
            continuous_scores=True,
        )

    with pytest.raises(ValueError):
        trinomial_exact_rate(0.0, 0.05)
    with pytest.raises(ValueError):
        trinomial_exact_rate(1.0, 0.05)
    with pytest.raises(ValueError):
        trinomial_exact_rate(0.1, 1.01)
    with pytest.raises(ValueError):
        trinomial_exact_rate(True, 0.05)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bennett_rate(float("nan"), 0.05, 2.0)
    with pytest.raises(ValueError):
        bernstein_rate(0.1, 0.0, 2.0)
    with pytest.raises(ValueError):
        hoeffding_rate(0.1, float("inf"))
    with pytest.raises(ValueError):
        n_adapt_histories(True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        queried_nodes_b_bits(1, 0)


# ------------------------------------------------------------------ 6. SealedHoldoutVault In-Place Extension & Legacy Compat


def test_vault_backward_compat_parity_with_legacy_contract(tmp_path: Path) -> None:
    """Replays the full legacy `reuse_budget_status` contract against in-place extended `SealedHoldoutVault`."""
    vdir = tmp_path / "reuse_compat_vault"
    vault = SealedHoldoutVault(vdir)
    vault.seal("anc1", b"anchor", partition="holdout", is_anchor=True)
    vault.seal("ev1", b"evolve", partition="holdout", is_anchor=False)
    vault.seal("res1", b"reserve", partition="reserve", is_anchor=False)

    for bad_p in (None, "", "   ", 123):
        with pytest.raises(ValueError, match="partition"):
            vault.record_promotion_query(bad_p, delta_queries=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="partition"):
        vault.reuse_budget_status(5, partition="   ")
    with pytest.raises(ValueError, match="warn_ratio"):
        vault.reuse_budget_status(5, warn_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warn_ratio"):
        vault.reuse_budget_status(5, warn_ratio=0.0)

    rec_h = vault.record_promotion_query(" holdout ", delta_queries=3, note="w1-3")
    assert rec_h["partition"] == "holdout"
    assert rec_h["queries_spent"] == 3
    assert rec_h["promotions_spent"] == 0
    assert rec_h["active_anchor_fixtures"] == 1
    assert rec_h["active_unexposed_anchor_fixtures"] == 1
    vault.record_promotion_query("reserve", delta_queries=3, note="r1-3")

    st_all_ok = vault.reuse_budget_status(5)
    assert st_all_ok["status"] == "OK" and st_all_ok["halt_promotion"] is False
    assert "message" in st_all_ok and st_all_ok["message"] is None

    st_global_halt = vault.reuse_budget_status(5, global_max_queries=6)
    assert st_global_halt["status"] == "HALT" and st_global_halt["halt_promotion"] is True
    assert st_global_halt["message"] and "global cap exhausted" in st_global_halt["message"]

    st_part_global_exc = vault.reuse_budget_status(max_queries=10, partition="holdout", global_max_queries=5)
    assert st_part_global_exc["status"] == "HALT"
    assert st_part_global_exc["exhausted"] is True and st_part_global_exc["exceeded"] is True
    assert st_part_global_exc["warning"] is True
    assert st_part_global_exc["halt_promotion"] is True and st_part_global_exc["can_promote"] is False
    assert st_part_global_exc["queries_spent"] == 3 and st_part_global_exc["total_queries_spent"] == 6
    assert st_part_global_exc["global_max_queries"] == 5 and st_part_global_exc["remaining_queries"] == 0
    assert st_part_global_exc["message"] and "global cap exceeded" in st_part_global_exc["message"]

    st_part_global_warn = vault.reuse_budget_status(max_queries=10, partition="holdout", global_max_queries=7)
    assert st_part_global_warn["status"] == "WARNING" and st_part_global_warn["warning"] is True
    assert st_part_global_warn["halt_promotion"] is False and st_part_global_warn["can_promote"] is True
    assert st_part_global_warn["remaining_queries"] == 1
    assert st_part_global_warn["message"] and "global usage nearing cap" in st_part_global_warn["message"]

    st_part_global_ok = vault.reuse_budget_status(max_queries=10, partition="holdout", global_max_queries=10)
    assert st_part_global_ok["status"] == "OK" and st_part_global_ok["warning"] is False
    assert st_part_global_ok["exhausted"] is False and st_part_global_ok["exceeded"] is False
    assert st_part_global_ok["halt_promotion"] is False and st_part_global_ok["can_promote"] is True
    assert st_part_global_ok["total_queries_spent"] == 6 and st_part_global_ok["global_max_queries"] == 10
    assert st_part_global_ok["remaining_queries"] == 4 and st_part_global_ok["message"] is None

    assert vault.reuse_budget_status(5, partition="holdout", warn_ratio=0.60)["status"] == "WARNING"
    assert vault.reuse_budget_status(5, partition="holdout", warn_fraction=0.60)["status"] == "WARNING"

    vault.record_promotion_query("holdout", delta_queries=1)
    st4 = vault.reuse_budget_status(5, partition="holdout")
    assert st4["status"] == "WARNING" and st4["warning"] is True and st4["halt_promotion"] is False

    vault.record_promotion_query("holdout", delta_queries=1)
    st5 = vault.reuse_budget_status(5, partition="holdout")
    assert st5["status"] == "HALT" and st5["exhausted"] is True and st5["halt_promotion"] is True
    assert st5["can_promote"] is False

    vault.mark_exposed("anc1")
    st5_post = vault.reuse_budget_status(5, partition="holdout")
    assert st5_post["active_anchor_fixtures"] == 1
    assert st5_post["active_unexposed_anchor_fixtures"] == 0

    vault.record_promotion_query("holdout", delta_queries=1)
    reopened = SealedHoldoutVault(vdir)
    st6 = reopened.reuse_budget_status(5, partition="holdout")
    assert st6["status"] == "HALT" and st6["exceeded"] is True and st6["queries_spent"] == 6
    assert reopened.reuse_budget_status(5)["status"] == "HALT"


def test_vault_legacy_manifest_reload_without_promotion_fields(tmp_path: Path) -> None:
    """Legacy manifests lacking `promotions_spent` and `total_promotions_spent` reload and upgrade cleanly."""
    vdir = tmp_path / "legacy_vault"
    vault = SealedHoldoutVault(vdir)
    vault.seal("f1", b"payload-1", partition="holdout")
    vault.record_promotion_query("holdout", delta_queries=2, note="legacy-q")

    # Strip new promotion fields to simulate a pre-existing on-disk legacy manifest.
    manifest_path = vdir / "vault_manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["reuse_budget"].pop("total_promotions_spent", None)
    raw["reuse_budget"]["by_partition"]["holdout"].pop("promotions_spent", None)
    manifest_path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    reopened = SealedHoldoutVault(vdir)
    st_init = reopened.reuse_budget_status(max_queries=10, max_promotions=3, partition="holdout")
    assert st_init["queries_spent"] == 2
    assert st_init["promotions_spent"] == 0
    assert st_init["total_promotions_spent"] == 0
    assert st_init["remaining_promotions"] == 3
    assert st_init["status"] == "OK"

    # Record promoted query -> persisted cleanly across reopen and unseal stays intact.
    rec = reopened.record_promotion_query("holdout", delta_queries=1, promoted=True)
    assert rec["queries_spent"] == 3 and rec["promotions_spent"] == 1 and rec["total_promotions_spent"] == 1

    reopened2 = SealedHoldoutVault(vdir)
    st_after = reopened2.reuse_budget_status(10, partition="holdout")
    assert st_after["queries_spent"] == 3 and st_after["promotions_spent"] == 1 and st_after["status"] == "OK"
    assert reopened2.unseal("f1") == b"payload-1"


def test_vault_promotions_spent_hard_halt_variance_alarm_and_channel_alarm(tmp_path: Path) -> None:
    vdir = tmp_path / "certified_vault"
    vault = SealedHoldoutVault(vdir)
    vault.seal("h1", b"item-1", partition="holdout")

    # Protocol A (halt_on_k): n=200, K=3, delta=0.10, v=0.05 -> Bennett T*=15.
    budget = certified_reuse_budget(
        200, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="halt_on_k"
    )
    assert budget.certified_max_queries == 15

    # 4 reject queries + 2 promoted queries -> 6/15 queries, 2/3 promotions -> OK (below 0.80 warn_ratio).
    # (Counter-only test with 1 placeholder fixture vs n_items=200: disable shrinking-n pool guard explicitly.)
    for _ in range(4):
        vault.record_promotion_query(
            "holdout", promoted=False, certified_budget=budget, enforce_partition_size=False
        )
    for _ in range(2):
        vault.record_promotion_query(
            "holdout", promoted=True, certified_budget=budget, enforce_partition_size=False
        )

    st_mid = vault.reuse_budget_status(
        partition="holdout",
        certified_budget=budget,
        observed_paired_variance=0.04,
        enforce_partition_size=False,
    )
    assert st_mid["status"] == "OK"
    assert st_mid["queries_spent"] == 6 and st_mid["promotions_spent"] == 2
    assert st_mid["remaining_queries"] == 9 and st_mid["remaining_promotions"] == 1
    assert st_mid["can_promote"] is True and st_mid["halt_promotion"] is False
    assert st_mid["variance_ceiling_violated"] is False
    assert st_mid["popoviciu_violated"] is False
    assert st_mid["variance_invalidation_warning"] is None
    assert st_mid["hoeffding_fallback_exhausted"] is False

    # observed_paired_variance > paired_variance emits explicit INVALIDATION ALARM and fails closed
    # to HALT whenever the variance-free Hoeffding fallback cap is exhausted (here T*_hoeff=0 <= spent).
    st_var_alarm = vault.reuse_budget_status(
        partition="holdout",
        certified_budget=budget,
        observed_paired_variance=0.09,
        enforce_partition_size=False,
    )
    assert st_var_alarm["variance_ceiling_violated"] is True
    assert st_var_alarm["popoviciu_violated"] is False
    assert st_var_alarm["warning"] is True
    assert st_var_alarm["status"] == "HALT"
    assert st_var_alarm["can_promote"] is False
    assert st_var_alarm["remaining_queries"] == 0
    assert st_var_alarm["variance_invalidation_warning"] is not None
    assert "INVALIDATION ALARM" in st_var_alarm["variance_invalidation_warning"]
    assert st_var_alarm["message"] and "INVALIDATION ALARM" in st_var_alarm["message"]
    assert st_var_alarm["hoeffding_fallback_max_queries"] == budget.certified_max_queries_hoeffding
    assert st_var_alarm["hoeffding_fallback_exhausted"] is True

    # All-partition status at 0 spent on a fresh vault with T*_hoeff=0 fails closed to HALT without saying "nearing cap".
    fresh_vault = SealedHoldoutVault(tmp_path / "fresh_var_alarm")
    fresh_vault.seal("x1", b"x", partition="holdout")
    st_fresh_var = fresh_vault.reuse_budget_status(
        certified_budget=budget, observed_paired_variance=0.08, enforce_partition_size=False
    )
    assert st_fresh_var["status"] == "HALT"
    assert st_fresh_var["can_promote"] is False
    assert st_fresh_var["remaining_queries"] == 0
    assert st_fresh_var["variance_ceiling_violated"] is True
    assert st_fresh_var["hoeffding_fallback_exhausted"] is True
    assert st_fresh_var["message"] and "nearing cap" not in st_fresh_var["message"]

    # When Hoeffding fallback still has remaining headroom (spent < T*_hoeff), status stays WARNING
    # with remaining_queries clamped to T*_hoeff - spent.
    large_budget = certified_reuse_budget(
        10000, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="halt_on_k"
    )
    assert large_budget.certified_max_queries_hoeffding is not None and large_budget.certified_max_queries_hoeffding > 0
    st_large_var = fresh_vault.reuse_budget_status(
        certified_budget=large_budget, observed_paired_variance=0.08, enforce_partition_size=False
    )
    assert st_large_var["variance_ceiling_violated"] is True
    assert st_large_var["hoeffding_fallback_exhausted"] is False
    assert st_large_var["status"] == "WARNING"
    assert st_large_var["remaining_queries"] == large_budget.certified_max_queries_hoeffding

    # Invalid observed_paired_variance rejected fail-closed.
    for bad_v in (True, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="observed_paired_variance"):
            vault.reuse_budget_status(
                partition="holdout", certified_budget=budget, observed_paired_variance=bad_v  # type: ignore[arg-type]
            )

    # 3rd promotion hits K=3 -> IMMEDIATE HARD-HALT even though queries_spent == 7 < 15!
    vault.record_promotion_query(
        "holdout", promoted=True, certified_budget=budget, enforce_partition_size=False
    )
    st_halt = vault.reuse_budget_status(
        partition="holdout", certified_budget=budget, enforce_partition_size=False
    )
    assert st_halt["status"] == "HALT"
    assert st_halt["promotion_exhausted"] is True
    assert st_halt["exhausted"] is True
    assert st_halt["halt_promotion"] is True
    assert st_halt["can_promote"] is False
    assert st_halt["queries_spent"] == 7 and st_halt["promotions_spent"] == 3
    assert st_halt["remaining_promotions"] == 0
    assert st_halt["remaining_queries"] == 0
    assert st_halt["message"] and "promotion cap exhausted" in st_halt["message"]

    # All-partition summary accurately reports promotion exhaustion without falsely claiming query cap exhaustion.
    st_halt_all = vault.reuse_budget_status(certified_budget=budget, enforce_partition_size=False)
    assert st_halt_all["status"] == "HALT" and st_halt_all["promotion_exhausted"] is True
    assert st_halt_all["message"] and "promotion cap exhausted" in st_halt_all["message"]
    assert "per-partition cap=" not in st_halt_all["message"]

    # Atomic flock pre-write guard refuses ANY further query (even promoted=False) under Protocol A!
    with pytest.raises(ReuseBudgetExhaustedError, match="halt_on_k"):
        vault.record_promotion_query(
            "holdout", promoted=False, certified_budget=budget, enforce_partition_size=False
        )
    with pytest.raises(ReuseBudgetExhaustedError, match="halt_on_k"):
        vault.record_promotion_query(
            "holdout", promoted=True, certified_budget=budget, enforce_partition_size=False
        )
    assert (
        vault.reuse_budget_status(
            partition="holdout", certified_budget=budget, enforce_partition_size=False
        )["queries_spent"]
        == 7
    )

    # Protocol B (continue_after_k): after K promotions, promoted=True is refused but promoted=False continues to T*.
    v_cont = SealedHoldoutVault(tmp_path / "cont_vault")
    b_cont = certified_reuse_budget(
        200, 1, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="continue_after_k"
    )
    v_cont.record_promotion_query("holdout", promoted=True, certified_budget=b_cont)
    st_c = v_cont.reuse_budget_status(partition="holdout", certified_budget=b_cont)
    assert st_c["promotion_exhausted"] is True and st_c["can_promote"] is False and st_c["remaining_queries"] > 0
    with pytest.raises(ReuseBudgetExhaustedError, match="max_promotions"):
        v_cont.record_promotion_query("holdout", promoted=True, certified_budget=b_cont)
    rec_rej = v_cont.record_promotion_query("holdout", promoted=False, certified_budget=b_cont)
    assert rec_rej["queries_spent"] == 2 and rec_rej["promotions_spent"] == 1

    # Multi-bit channel-leakage alarm + collapsed cap enforcement inside reuse_budget_status.
    v_leak = SealedHoldoutVault(tmp_path / "leak_vault")
    b_16 = certified_reuse_budget(
        400, 3, 0.10, alpha=0.05, score_range=2.0, feedback_bits=16, paired_variance=0.05
    )
    assert b_16.certified_max_queries == 2
    st_leak0 = v_leak.reuse_budget_status(partition="holdout", certified_budget=b_16)
    assert st_leak0["channel_leakage_alarm"] is True
    assert st_leak0["status"] == "WARNING"
    assert st_leak0["max_queries"] == 2
    assert st_leak0["message"] and "CHANNEL LEAKAGE ALARM" in st_leak0["message"]
    v_leak.record_promotion_query("holdout", delta_queries=2, certified_budget=b_16)
    with pytest.raises(ReuseBudgetExhaustedError, match="max_queries"):
        v_leak.record_promotion_query("holdout", delta_queries=1, certified_budget=b_16)

    # Zero certified budget (insufficient holdout size) fails closed even on empty vault without ZeroDivisionError.
    v_zero = SealedHoldoutVault(tmp_path / "zero_vault")
    b_zero = certified_reuse_budget(5, 1, 0.10, alpha=0.05, score_range=2.0)
    assert b_zero.certified_max_queries == 0
    st_z_all = v_zero.reuse_budget_status(certified_budget=b_zero)
    assert st_z_all["status"] == "HALT" and st_z_all["can_promote"] is False and st_z_all["remaining_queries"] == 0
    st_z_global = v_zero.reuse_budget_status(certified_budget=b_zero, global_max_queries=10)
    assert st_z_global["status"] == "HALT" and st_z_global["remaining_queries"] == 0
    st_z_part = v_zero.reuse_budget_status(partition="holdout", certified_budget=b_zero)
    assert st_z_part["status"] == "HALT" and st_z_part["can_promote"] is False and st_z_part["remaining_queries"] == 0
    with pytest.raises(ReuseBudgetExhaustedError, match="max_queries"):
        v_zero.record_promotion_query("holdout", certified_budget=b_zero)

    # Protocol B K=0 reject-only vault + global_max_promotions + min(max_queries, certified_budget) + Popoviciu alarm.
    v_k0 = SealedHoldoutVault(tmp_path / "k0_vault")
    b_k0 = certified_reuse_budget(
        200, 0, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="continue_after_k"
    )
    assert b_k0.certified_max_queries >= 2
    st_k0 = v_k0.reuse_budget_status(partition="holdout", certified_budget=b_k0, global_max_promotions=0)
    assert st_k0["status"] == "HALT" and st_k0["can_promote"] is False and st_k0["remaining_promotions"] == 0
    with pytest.raises(ReuseBudgetExhaustedError, match="max_promotions"):
        v_k0.record_promotion_query("holdout", promoted=True, certified_budget=b_k0)
    rec_k0 = v_k0.record_promotion_query("holdout", promoted=False, certified_budget=b_k0)
    assert rec_k0["queries_spent"] == 1 and rec_k0["promotions_spent"] == 0

    # Global promotion cap enforcement across multiple partitions.
    v_gp = SealedHoldoutVault(tmp_path / "global_promo_vault")
    v_gp.record_promotion_query("holdout", promoted=True)
    v_gp.record_promotion_query("reserve", promoted=True)
    st_gp_single = v_gp.reuse_budget_status(
        max_queries=10, max_promotions=5, partition="holdout", global_max_promotions=2
    )
    assert st_gp_single["status"] == "HALT" and st_gp_single["promotion_exhausted"] is True
    assert st_gp_single["remaining_promotions"] == 0 and st_gp_single["remaining_queries"] == 0
    assert st_gp_single["message"] and "global promotion cap exhausted" in st_gp_single["message"]
    st_gp_all = v_gp.reuse_budget_status(max_queries=10, max_promotions=5, global_max_promotions=2)
    assert st_gp_all["status"] == "HALT" and st_gp_all["promotion_exhausted"] is True

    # Combining explicit max_queries + certified_budget enforces tighter min(...) fail-closed.
    st_min = v_gp.reuse_budget_status(max_queries=4, partition="holdout", certified_budget=budget)
    assert st_min["max_queries"] == 4

    # Popoviciu variance invalidation alarm on Hoeffding-only budget (score_range=1.0 -> max var = 0.25) -> fail-closed HALT.
    b_hoeff_only = certified_reuse_budget(1000, 3, 0.10, alpha=0.05, score_range=1.0)
    st_pop = v_gp.reuse_budget_status(
        partition="holdout", certified_budget=b_hoeff_only, observed_paired_variance=0.30
    )
    assert st_pop["variance_ceiling_violated"] is True
    assert st_pop["popoviciu_violated"] is True
    assert st_pop["status"] == "HALT"
    assert st_pop["exhausted"] is True
    assert st_pop["halt_promotion"] is True
    assert st_pop["can_promote"] is False
    assert st_pop["remaining_queries"] == 0
    assert st_pop["variance_invalidation_warning"] and "Popoviciu" in st_pop["variance_invalidation_warning"]
    st_pop_all = v_gp.reuse_budget_status(certified_budget=b_hoeff_only, observed_paired_variance=0.30)
    assert st_pop_all["popoviciu_violated"] is True
    assert st_pop_all["status"] == "HALT"
    assert st_pop_all["exhausted"] is True
    assert st_pop_all["halt_promotion"] is True
    assert st_pop_all["can_promote"] is False
    assert st_pop_all["remaining_queries"] == 0

    # Fail-closed validation on vault arguments.
    with pytest.raises(ValueError, match="Either max_queries or certified_budget"):
        v_gp.reuse_budget_status()
    with pytest.raises(ValueError, match="promoted"):
        v_gp.record_promotion_query("holdout", promoted="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contradicts"):
        v_gp.record_promotion_query("holdout", delta_queries=2, promoted=True, delta_promotions=0)
    with pytest.raises(ValueError, match="cannot exceed"):
        v_gp.record_promotion_query("holdout", delta_queries=2, delta_promotions=3)


# ------------------------------------------------------------------ 7. Pure-Stdlib & Bare Import Latency (< 10 ms)


def test_pure_stdlib_and_bare_import_latency_under_10ms() -> None:
    """Verify `fast_agent` and `fast_agent.tournament` load zero non-stdlib modules in < 10 ms under `python3 -S`."""
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    for target_mod in ("fast_agent", "fast_agent.tournament"):
        probe = (
            "import json, sys, time\n"
            f"sys.path.insert(0, {pkg_src!r})\n"
            "t0 = time.perf_counter()\n"
            f"import {target_mod}\n"
            "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
            "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'__main__', 'builtins'}\n"
            "non_stdlib = sorted(\n"
            "    m for m in sys.modules\n"
            "    if m.split('.')[0] not in stdlib\n"
            "    and m.split('.')[0] != 'fast_agent'\n"
            "    and not m.startswith('_frozen_')\n"
            ")\n"
            "print(json.dumps({'dt_ms': dt_ms, 'non_stdlib': non_stdlib, 'typing_loaded': 'typing' in sys.modules}))\n"
        )
        timings: list[float] = []
        for _ in range(7):
            proc = subprocess.run([sys.executable, "-S", "-c", probe], capture_output=True, text=True, check=True)
            rec = json.loads(proc.stdout.strip())
            assert rec["non_stdlib"] == [], f"{target_mod} loaded non-stdlib modules: {rec['non_stdlib']}"
            assert rec["typing_loaded"] is False, f"{target_mod} eagerly imported typing"
            timings.append(float(rec["dt_ms"]))
        assert statistics.median(timings) < 10.0, f"{target_mod} bare import median >= 10 ms: {timings}"


# ------------------------------------------------------------------ 8. Numerical Edge Cases, P0/P1 & NIT Regressions


def test_cancellation_overflow_and_large_k_latency() -> None:
    # Exact union-bound satisfaction on large (n, K=4097) where lgamma(t+1)-lgamma(t-u+1) would cancel.
    b_p01 = certified_reuse_budget(1118556, 4097, 0.5, alpha=0.05, score_range=2.0)
    t_star = b_p01.certified_max_queries
    assert t_star > 0 and b_p01.search_capped is False
    peak = sum(math.log(t_star - j) for j in range(4097)) - sum(math.log(j) for j in range(1, 4098))
    term, acc = 1.0, 1.0
    for r in range(4097, 1, -1):
        term *= r / (t_star - r + 1)
        acc += term
        if term < 1e-18 * acc:
            break
    true_log_q = peak + math.log(acc)
    log_cap = 1118556 * hoeffding_rate(0.5, 2.0) - math.log(2.0 / 0.05)
    assert true_log_q <= log_cap, f"Hoeffding union bound violated: {true_log_q} > {log_cap}"

    # Monotonicity across 10^12..10^15 and zero underestimation across approximation crossovers.
    for base in (10**12, 10**13, 10**15):
        prev = _log_sum_comb_1_to_m(base, 4097)
        for step in (1, 10, 100, 1000, 10**6):
            cur = _log_sum_comb_1_to_m(base + step, 4097)
            assert cur >= prev
            prev = cur
        assert _log_sum_comb_1_to_m(base + max(1, base // 10**12), 4097) > _log_sum_comb_1_to_m(base, 4097)
    for u in (251, 300, 435, 436, 499):
        approx = _log_sum_comb_1_to_m(500, u)
        exact = math.log(sum(math.comb(500, r) for r in range(1, u + 1)))
        assert approx >= exact and abs(approx - exact) / exact < 1e-11

    # Zero OverflowError on large n, large K, huge b-bit shift, and JSON-safe huge collapse ratio.
    assert _log_queried_nodes_b_bits(1 << 1050, 2) == math.inf
    for kw in (
        dict(n_items=10**6, max_promotions=3, min_margin=0.1, feedback_bits=16, paired_variance=0.05),
        dict(n_items=10**6, max_promotions=5000, min_margin=0.5, paired_variance=0.05),
        dict(
            n_items=10**6,
            max_promotions=10**5,
            min_margin=0.999999,
            paired_variance=1e-9,
            mode="binary_paired_one_sided",
        ),
        dict(n_items=10**12, max_promotions=3, min_margin=0.5, feedback_bits=64, paired_variance=0.05),
    ):
        b = certified_reuse_budget(**kw)  # type: ignore[arg-type]
        assert b.certified_max_queries > 0
        raw_json = json.dumps(b.to_dict(), allow_nan=False)
        parsed = json.loads(raw_json)
        assert parsed["certified_max_queries"] == b.certified_max_queries
        if kw.get("feedback_bits", 1) > 1:
            assert b.channel_leakage_collapse_ratio is None
            assert b.channel_leakage_warning and "~2^" in b.channel_leakage_warning

    # search_capped=True exposed accurately when T* hits _MAX_SEARCH_T.
    b_capped = certified_reuse_budget(10**8, 1, 0.5, alpha=0.05, score_range=1.0)
    assert b_capped.search_capped is True and b_capped.to_dict()["search_capped"] is True

    # Large K=4096 and K ~ T/2 finish rapidly (< 20 ms, no O(sqrt(t)) or bigint stall).
    t0 = time.perf_counter()
    b_k4096 = certified_reuse_budget(10**7, 4096, 0.5, paired_variance=0.05)
    dt_k4096_ms = (time.perf_counter() - t0) * 1000.0
    assert b_k4096.certified_max_queries > 0 and dt_k4096_ms < 20.0, f"K=4096 took {dt_k4096_ms:.2f} ms"

    t0 = time.perf_counter()
    b_half = certified_reuse_budget(10**6, 500_000, 0.5, paired_variance=0.05)
    dt_half_ms = (time.perf_counter() - t0) * 1000.0
    assert b_half.certified_max_queries > 0 and dt_half_ms < 20.0, f"K~T/2 took {dt_half_ms:.2f} ms"


def test_trinomial_uncertifiable_inf_and_tiny_v_rates() -> None:
    # n=2, K=1, v=0.5, alpha=0.05 has P(d_bar >= 1.0) = (0.5/2)^2 = 0.0625 > 0.05.
    b_p03 = certified_reuse_budget(
        2, 1, 0.5, alpha=0.05, score_range=2.0, paired_variance=0.5, mode="binary_paired_one_sided"
    )
    bd = b_p03.certified_margin_breakdown(1)
    assert bd["trinomial_exact"] == math.inf
    margin = b_p03.certified_margin_at_queries(1)
    assert math.isfinite(margin) and margin > 1.0

    # Exact boundary equality alpha == (v/2)^n == 0.0625 certifies delta == 1.0 exactly.
    b_exact_eq = certified_reuse_budget(
        2, 1, 0.5, alpha=0.0625, score_range=2.0, paired_variance=0.5, mode="binary_paired_one_sided"
    )
    assert b_exact_eq.certified_margin_breakdown(1)["trinomial_exact"] == 1.0

    # Tiny-v overflow-free trinomial and Bennett rates + inversion.
    r_tri_1 = trinomial_exact_rate(0.5, 1e-200)
    r_tri_2 = trinomial_exact_rate(1.0 - 1e-12, 1e-150)
    r_tri_3 = trinomial_exact_rate(0.5, 1e-320)
    r_benn = bennett_rate(0.5, 1e-320, 2.0)
    for r_val in (r_tri_1, r_tri_2, r_tri_3, r_benn):
        assert math.isfinite(r_val) and r_val > 0.0
    assert math.isclose(r_benn, (0.5 / 2.0) * (math.log(2.0) + math.log(0.5) - math.log(1e-320) - 1.0), rel_tol=1e-14)
    b_tiny_v = certified_reuse_budget(
        200, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=1e-320, mode="binary_paired_one_sided"
    )
    m_tiny = b_tiny_v.certified_margin_at_queries(10)
    assert math.isfinite(m_tiny) and 0.0 < m_tiny < 1.0


def test_popoviciu_priority_atomic_global_caps_and_continue_wording(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "p13_p15_vault")
    budget_pv = certified_reuse_budget(
        200, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="halt_on_k"
    )

    # observed_paired_variance without certified_budget raises ValueError fail-closed.
    with pytest.raises(ValueError, match="observed_paired_variance requires certified_budget"):
        vault.reuse_budget_status(10, observed_paired_variance=0.10)

    # obs_var > (R/2)^2 checked BEFORE obs_var > paired_variance (never masked by paired_variance!) and fails closed HALT.
    st_pop = vault.reuse_budget_status(
        partition="holdout", certified_budget=budget_pv, observed_paired_variance=1.5
    )
    assert st_pop["variance_ceiling_violated"] is True
    assert st_pop["popoviciu_violated"] is True
    assert st_pop["status"] == "HALT"
    assert st_pop["exhausted"] is True
    assert st_pop["halt_promotion"] is True
    assert st_pop["can_promote"] is False
    assert st_pop["remaining_queries"] == 0
    assert st_pop["remaining_promotions"] == 0
    assert st_pop["hoeffding_fallback_max_queries"] is None
    assert st_pop["hoeffding_fallback_exhausted"] is None
    assert st_pop["variance_invalidation_warning"] and "Popoviciu" in st_pop["variance_invalidation_warning"]
    assert "Hoeffding bounds are invalid" in st_pop["variance_invalidation_warning"]
    # All-partition mode on empty vault ALSO fails closed to HALT on Popoviciu violation.
    st_pop_empty_all = vault.reuse_budget_status(certified_budget=budget_pv, observed_paired_variance=1.5)
    assert st_pop_empty_all["popoviciu_violated"] is True
    assert st_pop_empty_all["status"] == "HALT"
    assert st_pop_empty_all["exhausted"] is True
    assert st_pop_empty_all["halt_promotion"] is True
    assert st_pop_empty_all["can_promote"] is False
    assert st_pop_empty_all["remaining_queries"] == 0
    assert st_pop_empty_all["remaining_promotions"] == 0

    # Atomic global_max_queries & global_max_promotions inside record_promotion_query.
    v_glob = SealedHoldoutVault(tmp_path / "p15_global_vault")
    v_glob.record_promotion_query("holdout", promoted=True, global_max_queries=3, global_max_promotions=2)
    v_glob.record_promotion_query("reserve", promoted=True, global_max_queries=3, global_max_promotions=2)
    with pytest.raises(ReuseBudgetExhaustedError, match="global promotion cap"):
        v_glob.record_promotion_query("extra", promoted=False, global_max_queries=3, global_max_promotions=2)
    assert v_glob.reuse_budget_status(10)["total_queries_spent"] == 2

    v_gq = SealedHoldoutVault(tmp_path / "p15_gq_vault")
    v_gq.record_promotion_query("holdout", delta_queries=2, global_max_queries=3)
    with pytest.raises(ReuseBudgetExhaustedError, match="global_max_queries"):
        v_gq.record_promotion_query("reserve", delta_queries=2, global_max_queries=3)
    assert v_gq.reuse_budget_status(10)["total_queries_spent"] == 2

    # continue_after_k promotion-cap message explicitly distinguishes reject-only queries remaining.
    v_cont = SealedHoldoutVault(tmp_path / "p15_cont_vault")
    b_cont = certified_reuse_budget(
        200, 1, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="continue_after_k"
    )
    v_cont.record_promotion_query("holdout", promoted=True, certified_budget=b_cont, global_max_promotions=1)
    with pytest.raises(ReuseBudgetExhaustedError, match="global_max_promotions"):
        v_cont.record_promotion_query("reserve", promoted=True, certified_budget=b_cont, global_max_promotions=1)
    v_cont.record_promotion_query("reserve", promoted=False, certified_budget=b_cont, global_max_promotions=1)
    st_c_part = v_cont.reuse_budget_status(partition="holdout", certified_budget=b_cont)
    assert st_c_part["message"]
    assert "further promotions halted; reject-only queries remain per continue_after_k" in st_c_part["message"]
    st_c_all = v_cont.reuse_budget_status(certified_budget=b_cont)
    assert st_c_all["message"]
    assert "further promotions halted; reject-only queries remain per continue_after_k" in st_c_all["message"]


def test_blind_review_nits_huge_int_bracket_trinomial_near_one_and_ulp_complement() -> None:
    """Regression verification for NIT-A (huge int bracket), NIT-B (v -> 1 precision), and NIT-C (1-ULP complement)."""
    # NIT-A: Huge feedback_bits and max_promotions with bit_length() > 1020 never raise OverflowError.
    huge_bits = 1 << 1030
    b_huge_bits = certified_reuse_budget(
        n_items=1000, max_promotions=3, min_margin=0.10, alpha=0.05, score_range=1.0, feedback_bits=huge_bits
    )
    assert b_huge_bits.certified_max_queries == 1
    assert b_huge_bits.channel_leakage_alarm is True
    assert json.loads(json.dumps(b_huge_bits.to_dict(), allow_nan=False))["certified_max_queries"] == 1

    huge_k = 1 << 1030
    b_huge_k = certified_reuse_budget(
        n_items=1000, max_promotions=huge_k, min_margin=0.10, alpha=0.05, score_range=1.0, feedback_bits=1
    )
    assert b_huge_k.certified_max_queries == 23
    # Exact check: for K >= T, Q(T) = 2^T - 1; verify T=23 holds and T=24 fails.
    _assert_exact_inversion(
        t_star=b_huge_k.certified_max_queries,
        n_items=1000,
        rate=hoeffding_rate(0.10, 1.0),
        prefactor=2.0,
        alpha=0.05,
        q_fn=lambda t: (1 << t) - 1,
        label="huge_k_nit_a",
    )

    b_huge_k_cont = certified_reuse_budget(
        n_items=1000,
        max_promotions=huge_k,
        min_margin=0.10,
        alpha=0.05,
        score_range=1.0,
        protocol="continue_after_k",
    )
    assert b_huge_k_cont.certified_max_queries == 23

    # NIT-B: trinomial_exact_rate(d, v) achieves ~1e-15 relative precision in d > v near v -> 1.
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        for d_f, v_f in (
            (1.0 - 1e-15, 1.0 - 1e-14),
            (1.0 - 1e-14, 1.0 - 1e-12),
            (1.0 - 1e-12, 1.0 - 1e-10),
            (0.99999999, 0.9999999),
            (0.75, 0.50),
        ):
            d_dec = decimal.Decimal.from_float(d_f)
            v_dec = decimal.Decimal.from_float(v_f)
            a_dec = d_dec * (1 - v_dec)
            root_dec = (a_dec * a_dec + v_dec * v_dec * (1 - d_dec * d_dec)).sqrt()
            u_dec = (a_dec + root_dec) / (v_dec * (1 - d_dec))
            ref_dec = d_dec * u_dec.ln() - (1 + v_dec * ((u_dec + 1 / u_dec) / 2 - 1)).ln()
            got = trinomial_exact_rate(d_f, v_f)
            rel_err = abs(decimal.Decimal.from_float(got) - ref_dec) / ref_dec
            assert rel_err < decimal.Decimal("5e-15"), f"NIT-B precision loss at d={d_f}, v={v_f}: rel_err={rel_err}"

    # NIT-C: _log_sum_comb_1_to_m exact-complement rem <= 64 branch is strictly >= true log Q even at 1-ULP resolution
    # and stays monotonic into upper == t.
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        d_ln2 = decimal.Decimal(2).ln()
        for t in (129, 130, 150, 200, 255, 500, 1000, 1024, 1025, 2048):
            prev = -math.inf
            for rem in (64, 32, 10, 3, 2, 1):
                upper = t - rem
                if upper <= 64 or rem * t.bit_length() > 4096:
                    continue
                c = 1
                tail_sum = 1
                for r in range(1, rem):
                    c = (c * (t - r + 1)) // r
                    tail_sum += c
                ratio = decimal.Decimal(1 + tail_sum) / decimal.Decimal(1 << t)
                true_lq = decimal.Decimal(t) * d_ln2 + (decimal.Decimal(1) - ratio).ln()
                got_lq = _log_sum_comb_1_to_m(t, upper)
                assert decimal.Decimal.from_float(got_lq) >= true_lq, (
                    f"NIT-C 1-ULP underestimation at t={t}, upper={upper}: got={got_lq} < true={true_lq}"
                )
                assert got_lq >= prev, f"Monotonicity regression at t={t}, upper={upper}"
                prev = got_lq
            assert _log_sum_comb_1_to_m(t, t) >= prev, f"Monotonicity regression at upper=t for t={t}"


def test_production_blind_review_central_binomial_and_huge_cap_vault_regressions(tmp_path: Path) -> None:
    """Regressions for P1-3a (`2*u == t` cancellation/overflow) and P1-3b (`reuse_budget_status` huge cap)."""
    # Finding 3a: 60-digit Decimal check of 2*u == t for t = 66..10^18 (+ power-of-2 boundaries up to 2^1020 - 2).
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        d_ln2 = decimal.Decimal(2).ln()
        d_pi = decimal.Decimal("3.141592653589793238462643383279502884197169399375105820974944")

        def _true_log_q_even(t_val: int) -> decimal.Decimal:
            if t_val <= 2000:
                q_exact = (1 << (t_val - 1)) + (math.comb(t_val, t_val // 2) // 2) - 1
                return decimal.Decimal(q_exact).ln()
            td = decimal.Decimal(t_val)
            lr = (
                -decimal.Decimal("0.5") * ((d_pi / 2).ln() + td.ln())
                - decimal.Decimal(1) / (4 * td)
                + decimal.Decimal(1) / (24 * td**3)
                - decimal.Decimal(1) / (20 * td**5)
                + decimal.Decimal(17) / (112 * td**7)
            )
            return decimal.Decimal(t_val - 1) * d_ln2 + (decimal.Decimal(1) + lr.exp()).ln()

        even_ts = (
            list(range(66, 140, 2))
            + [
                500,
                1000,
                10_000,
                99_998,
                100_000,
                10**6,
                10**9,
                10**12,
                10**15,
                10**15 + 2,
                10**16,
                (1 << 53) - 2,
                1 << 53,
                (1 << 53) + 2,
                10**18,
                2 * 10**18,
                2 * (1 << 64),
                1 << 100,
                (1 << 1020) - 2,
            ]
        )
        for t_val in even_ts:
            u_val = t_val // 2
            got = _log_sum_lower_half(t_val, u_val, conservative_up=True)
            true_lq = _true_log_q_even(t_val)
            assert math.isfinite(got), f"Expected finite log Q at t={t_val}"
            assert decimal.Decimal.from_float(got) >= true_lq, (
                f"2*u==t underestimation at t={t_val}: got={got} < true={true_lq}"
            )
            rel_err = abs(decimal.Decimal.from_float(got) - true_lq) / true_lq
            assert rel_err < decimal.Decimal("1e-12"), f"2*u==t precision loss at t={t_val}: rel_err={rel_err}"
            # Monotonic into odd t+1 (2*u+1 == t+1) and into full upper == t.
            assert got <= _log_sum_lower_half(t_val + 1, u_val, conservative_up=True)
            assert got <= _log_sum_comb_1_to_m(t_val, t_val)

    # Overflow-safe >1020-bit central-binomial calls return inf cleanly (zero OverflowError).
    assert _log_sum_lower_half(1 << 1020, 1 << 1019, conservative_up=True) == math.inf
    assert _log_sum_lower_half(1 << 4096, 1 << 4095, conservative_up=True) == math.inf

    # All 3 exact Finding 3a reproducers succeed cleanly without OverflowError.
    n_repro1 = int(2 * (1 << 64) * math.log(2) / (2 * (0.05 / 2) ** 2)) + 100
    b_repro1 = certified_reuse_budget(n_repro1, 1 << 64, 0.05)
    assert b_repro1.certified_max_queries > 0 and b_repro1.search_capped is False
    assert b_repro1.tail_probability_bound(b_repro1.certified_max_queries) <= 0.05 + 1e-12

    b_repro2 = certified_reuse_budget(10**12, 10**18, 0.05)
    m_repro2 = b_repro2.certified_margin_at_queries(2 * 10**18)
    assert math.isfinite(m_repro2) and m_repro2 > 0.0
    p_repro3 = b_repro2.tail_probability_bound(2 * 10**18)
    assert p_repro3 == 1.0

    # Finding 3b: Large-holdout CertifiedReuseBudget (>1024-bit certified_max_queries) in reuse_budget_status.
    vault = SealedHoldoutVault(tmp_path / "huge_cap_vault")
    vault.seal("h1", b"payload", partition="holdout")
    vault.record_promotion_query("holdout", delta_queries=3, promoted=False)

    b_huge = certified_reuse_budget(10**8, 1, 0.5, score_range=1.0)
    assert b_huge.search_capped is True
    assert b_huge.certified_max_queries.bit_length() > 1024

    huge_global_cap = 1 << 2048
    st_part = vault.reuse_budget_status(
        partition="holdout",
        certified_budget=b_huge,
        global_max_queries=huge_global_cap,
        global_max_promotions=huge_global_cap,
        enforce_partition_size=False,
    )
    assert st_part["status"] == "OK"
    assert st_part["utilization"] == 0.0
    assert st_part["global_utilization"] == 0.0
    assert st_part["can_promote"] is True
    assert json.loads(json.dumps(st_part, allow_nan=False))["max_queries"] == b_huge.certified_max_queries

    st_all = vault.reuse_budget_status(
        certified_budget=b_huge,
        global_max_queries=huge_global_cap,
        global_max_promotions=huge_global_cap,
        enforce_partition_size=False,
    )
    assert st_all["status"] == "OK"
    assert st_all["utilization"] == 0.0
    assert st_all["max_partition_utilization"] == 0.0
    assert st_all["can_promote"] is True
    assert json.loads(json.dumps(st_all, allow_nan=False))["max_queries"] == b_huge.certified_max_queries

    # Huge max_promotions (>1024 bits) without certified_budget also computes utilization overflow-free.
    st_huge_promo = vault.reuse_budget_status(
        max_queries=huge_global_cap,
        max_promotions=huge_global_cap,
        partition="holdout",
    )
    assert st_huge_promo["status"] == "OK" and st_huge_promo["utilization"] == 0.0
    assert json.loads(json.dumps(st_huge_promo, allow_nan=False))["max_promotions"] == huge_global_cap


# ------------------------------------------------------------------ 9. Blind-Review Findings 4, 5, 7, 9 Regressions


def test_review_f4_all_partition_remaining_min_and_halt_on_k(tmp_path: Path) -> None:
    """Finding 4: partition=None takes min(global_remaining, min_partition_remaining) & halts rem_q on halt_on_k."""
    # (a) Per-partition query cap exhausted (5/5) while global_max_queries=100 -> remaining_queries == 0.
    v_q = SealedHoldoutVault(tmp_path / "f4_q_vault")
    v_q.record_promotion_query("holdout", delta_queries=5, promoted=False)
    v_q.record_promotion_query("reserve", delta_queries=1, promoted=False)
    st_q = v_q.reuse_budget_status(max_queries=5, global_max_queries=100)
    assert st_q["status"] == "HALT"
    assert st_q["halt_promotion"] is True
    assert st_q["can_promote"] is False
    assert st_q["remaining_queries"] == 0

    # Global exceeded wording consistency in all-partition mode (total=6 > global_max_queries=4).
    st_q_exc = v_q.reuse_budget_status(max_queries=10, global_max_queries=4)
    assert st_q_exc["status"] == "HALT" and st_q_exc["exceeded"] is True
    assert st_q_exc["remaining_queries"] == 0
    assert st_q_exc["message"] and "global cap exceeded" in st_q_exc["message"]

    # (b) Per-partition promotion cap exhausted (2/2) while global_max_promotions=6 -> remaining_promotions == 0.
    v_p = SealedHoldoutVault(tmp_path / "f4_p_vault")
    v_p.record_promotion_query("holdout", promoted=True)
    v_p.record_promotion_query("holdout", promoted=True)
    v_p.record_promotion_query("reserve", promoted=False)

    # Under default halt_on_k (without certified_budget), promo-exhausted partition forces remaining_queries == 0
    # AND remaining_promotions == 0 even when global caps have abundant headroom.
    st_p_halt = v_p.reuse_budget_status(
        max_queries=10,
        max_promotions=2,
        global_max_queries=100,
        global_max_promotions=6,
    )
    assert st_p_halt["status"] == "HALT"
    assert st_p_halt["promotion_exhausted"] is True
    assert st_p_halt["remaining_promotions"] == 0
    assert st_p_halt["remaining_queries"] == 0

    # Under explicit certified_budget with protocol="continue_after_k", remaining_promotions == 0
    # while reject-only remaining_queries stays positive and bounded by min(global_rem, min_part_rem).
    b_cont = certified_reuse_budget(
        400, 2, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="continue_after_k"
    )
    assert b_cont.certified_max_queries >= 10
    st_p_cont = v_p.reuse_budget_status(
        max_queries=10,
        max_promotions=2,
        global_max_queries=100,
        global_max_promotions=6,
        certified_budget=b_cont,
    )
    assert st_p_cont["status"] == "HALT"
    assert st_p_cont["promotion_exhausted"] is True
    assert st_p_cont["can_promote"] is False
    assert st_p_cont["remaining_promotions"] == 0
    assert st_p_cont["remaining_queries"] == 8  # min(100-3=97, min(10-2=8, 10-1=9)) == 8

    # Global promotion exceeded wording consistency in all-partition mode (total_promos=2 > global_max_promotions=1).
    st_gp_exc = v_p.reuse_budget_status(max_queries=10, max_promotions=5, global_max_promotions=1)
    assert st_gp_exc["status"] == "HALT" and st_gp_exc["promotion_exceeded"] is True
    assert st_gp_exc["remaining_promotions"] == 0
    assert st_gp_exc["message"] and "global promotion cap exceeded" in st_gp_exc["message"]


def test_review_f7_lugannani_rice_branch_conservativeness_accuracy_and_monotonicity() -> None:
    """Finding 7: Lugannani-Rice O(1/t) cushion stays strictly conservative, <1e-9 rel err, and strictly monotonic."""
    t = 100_000

    def _exact_log_sum_ref(n: int, u: int) -> float:
        # Exact reference anchored at exact math.log(math.comb(n, peak)) + exact log-sum-exp ratio terms
        # (avoids ~4e-11 lgamma(100001) rounding bias while remaining exact to ~1 ULP).
        if u <= n // 2:
            peak = math.log(math.comb(n, u))
            lg_n1 = math.lgamma(n + 1)
            lg_peak = lg_n1 - math.lgamma(u + 1) - math.lgamma(n - u + 1)
            # Keep every contributing term within ~45 nats of peak (exp(-45) < 3e-20).
            lo_r = max(1, u - 4000)
            terms = [
                math.exp((lg_n1 - math.lgamma(r + 1) - math.lgamma(n - r + 1)) - lg_peak)
                for r in range(lo_r, u + 1)
            ]
            return peak + math.log(math.fsum(terms))
        comp_u = n - u - 1
        peak = math.log(math.comb(n, comp_u))
        lg_n1 = math.lgamma(n + 1)
        lg_peak = lg_n1 - math.lgamma(comp_u + 1) - math.lgamma(n - comp_u + 1)
        lo_r = max(0, comp_u - 4000)
        terms = [
            math.exp((lg_n1 - math.lgamma(r + 1) - math.lgamma(n - r + 1)) - lg_peak)
            for r in range(lo_r, comp_u + 1)
        ]
        log_tail = peak + math.log(math.fsum(terms))
        t_ln2 = math.log(1 << n)
        if log_tail - t_ln2 < -60.0:
            return t_ln2
        return t_ln2 + math.log1p(-math.exp(log_tail - t_ln2))

    for u in (45_001, 48_000, 49_900, 50_100, 52_000, 54_999):
        true_log_q = _exact_log_sum_ref(t, u)
        got = _log_sum_comb_1_to_m(t, u)
        assert got >= true_log_q, f"LR underestimation at t={t}, u={u}: got={got} < true={true_log_q}"
        rel_err = abs(got - true_log_q) / true_log_q
        assert rel_err < 1e-9, f"LR relative error >= 1e-9 at t={t}, u={u}: rel_err={rel_err}"

    # Strict monotonicity across the exact-series -> LR crossover (45_000 -> 45_001) and midpoint (49_999 -> 50_000 -> 50_001).
    assert _log_sum_comb_1_to_m(t, 45_000) < _log_sum_comb_1_to_m(t, 45_001)
    assert _log_sum_comb_1_to_m(t, 49_999) < _log_sum_comb_1_to_m(t, 50_000) < _log_sum_comb_1_to_m(t, 50_001)


def test_review_f9_certified_reuse_budget_hashable() -> None:
    """Finding 9: immutable CertifiedReuseBudget implements __hash__ consistent with __eq__."""
    b1 = certified_reuse_budget(400, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05)
    b2 = certified_reuse_budget(400, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05)
    b3 = certified_reuse_budget(400, 4, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05)
    assert b1 == b2
    assert hash(b1) == hash(b2)
    assert {b1, b2} == {b1}
    assert b2 in {b1}
    assert len({b1, b2, b3}) == 2
    assert {b1: "certified"}[b2] == "certified"
    # Direct construction with list assumptions coerces to tuple and stays hashable.
    b_from_list = CertifiedReuseBudget(
        **{slot: (list(getattr(b1, slot)) if slot == "assumptions" else getattr(b1, slot)) for slot in b1.__slots__}
    )
    assert isinstance(b_from_list.assumptions, tuple)
    assert b_from_list == b1 and hash(b_from_list) == hash(b1)


# ------------------------------------------------------------------ 10. fs-s75a Hardening: Variance Latch, Shrinking-n, Anchor-Safe Rotation & n_metrics


def test_fs_s75a_variance_invalidation_persistent_flock_latching(tmp_path: Path) -> None:
    """Part A.1: observed_paired_variance persistently latches in vault_manifest.json across reopen & omitted args."""
    # Case 1: Variance exceeds paired_variance but Hoeffding fallback still has headroom (T*_hoeff > 0).
    vdir = tmp_path / "var_latch_hoeff"
    vault = SealedHoldoutVault(vdir)
    budget = certified_reuse_budget(
        10_000, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, protocol="halt_on_k"
    )
    t_hoeff = budget.certified_max_queries_hoeffding
    assert t_hoeff >= 2 and budget.certified_max_queries > t_hoeff

    # First query observes variance > 0.05 (<= Popoviciu 1.0) -> succeeds under Hoeffding cap (1 <= t_hoeff)
    # AND persistently latches variance_invalidated=True in vault_manifest.json!
    rec1 = vault.record_promotion_query("holdout", delta_queries=1, certified_budget=budget, observed_paired_variance=0.12)
    assert rec1["queries_spent"] == 1
    assert rec1["variance_invalidated"] is True

    # Reopen fresh handle and OMIT observed_paired_variance: latch MUST still clamp remaining_queries to t_hoeff!
    reopened = SealedHoldoutVault(vdir)
    st_latched = reopened.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_latched["variance_ceiling_violated"] is True
    assert st_latched["variance_invalidated_latched"] is True
    assert st_latched["popoviciu_violated"] is False
    assert st_latched["hoeffding_fallback_max_queries"] == t_hoeff
    assert st_latched["remaining_queries"] == t_hoeff - 1
    assert st_latched["status"] == "WARNING"

    # Attempting to exceed t_hoeff WITHOUT passing observed_paired_variance MUST fail closed!
    with pytest.raises(ReuseBudgetExhaustedError, match="max_queries"):
        reopened.record_promotion_query("holdout", delta_queries=t_hoeff, certified_budget=budget)

    # Spending up to exact t_hoeff succeeds, then next query fails closed and status becomes HALT.
    reopened.record_promotion_query("holdout", delta_queries=t_hoeff - 1, certified_budget=budget)
    st_exhausted = reopened.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_exhausted["status"] == "HALT"
    assert st_exhausted["hoeffding_fallback_exhausted"] is True
    assert st_exhausted["exhausted"] is True
    assert st_exhausted["halt_promotion"] is True
    assert st_exhausted["can_promote"] is False
    assert st_exhausted["remaining_queries"] == 0
    assert st_exhausted["remaining_promotions"] == 0
    with pytest.raises(ReuseBudgetExhaustedError, match="max_queries"):
        reopened.record_promotion_query("holdout", delta_queries=1, certified_budget=budget)

    # Case 2: Popoviciu violation (> (R/2)^2 = 1.0) latches persistently even though the call raises!
    vdir_pop = tmp_path / "var_latch_pop"
    v_pop = SealedHoldoutVault(vdir_pop)
    with pytest.raises(ReuseBudgetExhaustedError, match="Popoviciu"):
        v_pop.record_promotion_query("holdout", delta_queries=1, certified_budget=budget, observed_paired_variance=1.25)
    v_pop_reopened = SealedHoldoutVault(vdir_pop)
    assert v_pop_reopened.verify_integrity()["ok"] is True
    st_pop_latched = v_pop_reopened.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_pop_latched["popoviciu_violated"] is True
    assert st_pop_latched["variance_invalidated_latched"] is True
    assert st_pop_latched["status"] == "HALT"
    assert st_pop_latched["can_promote"] is False
    assert st_pop_latched["remaining_queries"] == 0
    assert st_pop_latched["remaining_promotions"] == 0
    # Even a subsequent caller omitting observed_paired_variance is permanently halted on Popoviciu latch!
    with pytest.raises(ReuseBudgetExhaustedError, match="Popoviciu"):
        v_pop_reopened.record_promotion_query("holdout", delta_queries=1, certified_budget=budget)
    # All-partition status also surfaces latched Popoviciu HALT!
    st_pop_all = v_pop_reopened.reuse_budget_status(certified_budget=budget)
    assert st_pop_all["status"] == "HALT" and st_pop_all["popoviciu_violated"] is True and st_pop_all["can_promote"] is False


def test_fs_s75a_shrinking_partition_size_guard_fail_closed(tmp_path: Path) -> None:
    """Part A.2: retiring or exposing fixtures below certified_budget.n_items fails closed to HALT."""
    vdir = tmp_path / "shrink_vault"
    vault = SealedHoldoutVault(vdir)
    # Certified budget for n_items=10 (large margin delta=0.80, v=0.05 -> T* > 0).
    budget = certified_reuse_budget(10, 2, 0.80, alpha=0.05, score_range=2.0, paired_variance=0.05)
    assert budget.certified_max_queries >= 3

    # Empty vault (0 sealed fixtures): backward-compatible counter-only mode passes by default,
    # while explicit enforce_partition_size=True fails closed!
    st_empty_default = vault.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_empty_default["status"] == "OK" and st_empty_default["partition_size_shrunk"] is False
    st_empty_strict = vault.reuse_budget_status(
        partition="holdout", certified_budget=budget, enforce_partition_size=True
    )
    assert st_empty_strict["status"] == "HALT"
    assert st_empty_strict["partition_size_shrunk"] is True
    assert st_empty_strict["can_promote"] is False
    assert st_empty_strict["exhausted"] is True
    assert st_empty_strict["halt_promotion"] is True
    assert st_empty_strict["remaining_queries"] == 0
    with pytest.raises(ReuseBudgetExhaustedError, match="shrunk below"):
        vault.record_promotion_query("holdout", certified_budget=budget, enforce_partition_size=True)

    # Seed exact n_items=10 active unexposed fixtures -> OK & query allowed!
    for idx in range(10):
        vault.seal(f"item_{idx:02d}", f"payload-{idx}".encode("utf-8"), partition="holdout")
    st_full = vault.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_full["status"] == "OK"
    assert st_full["partition_size_shrunk"] is False
    assert st_full["active_unexposed_fixtures"] == 10
    rec = vault.record_promotion_query("holdout", promoted=False, certified_budget=budget)
    assert rec["queries_spent"] == 1

    # Retire 1 fixture -> active unexposed pool shrinks to 9 < n_items=10 -> FAIL CLOSED HALT!
    vault.retire("item_09", reason="stale")
    st_shrunk = vault.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_shrunk["partition_size_shrunk"] is True
    assert st_shrunk["status"] == "HALT"
    assert st_shrunk["can_promote"] is False
    assert st_shrunk["exhausted"] is True
    assert st_shrunk["halt_promotion"] is True
    assert st_shrunk["remaining_queries"] == 0
    assert st_shrunk["remaining_promotions"] == 0
    assert st_shrunk["message"] and "SHRUNK" in st_shrunk["message"]
    st_shrunk_all = vault.reuse_budget_status(certified_budget=budget)
    assert st_shrunk_all["partition_size_shrunk"] is True
    assert st_shrunk_all["status"] == "HALT"
    assert st_shrunk_all["can_promote"] is False
    assert st_shrunk_all["remaining_queries"] == 0
    with pytest.raises(ReuseBudgetExhaustedError, match="shrunk below"):
        vault.record_promotion_query("holdout", promoted=False, certified_budget=budget)

    # Replenish 1 fixture -> 10 fresh unexposed again -> OK, then expose 1 fixture -> 9 < 10 -> HALT again!
    vault.seal("item_10", b"payload-10", partition="holdout")
    assert vault.reuse_budget_status(partition="holdout", certified_budget=budget)["status"] == "OK"
    vault.mark_exposed("item_00")
    st_exp_shrunk = vault.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_exp_shrunk["partition_size_shrunk"] is True and st_exp_shrunk["status"] == "HALT"
    with pytest.raises(ReuseBudgetExhaustedError, match="shrunk below"):
        vault.record_promotion_query("holdout", promoted=False, certified_budget=budget)


def test_fs_s75a_anchor_safe_rotate_partition(tmp_path: Path) -> None:
    """Part B.1: rotate_partition retires evolving fixtures, resets evolving counters & variance latch, preserves anchor exposure."""
    vdir = tmp_path / "rotate_vault"
    vault = SealedHoldoutVault(vdir)

    # Mixed partition: 4 immutable anchors + 6 evolving fixtures = 10 fresh unexposed items.
    for idx in range(4):
        vault.seal(f"anc_{idx}", f"anchor-{idx}".encode("utf-8"), partition="holdout", is_anchor=True, release_version="v1")
    for idx in range(6):
        vault.seal(f"ev_{idx}", f"evolve-{idx}".encode("utf-8"), partition="holdout", is_anchor=False, release_version="v1")
    # Reserve partition fixture must remain completely untouched by rotating 'holdout'.
    vault.seal("res_0", b"reserve-0", partition="reserve", is_anchor=False, release_version="v1")

    budget = certified_reuse_budget(10, 2, 0.80, alpha=0.05, score_range=2.0, paired_variance=0.05)
    assert budget.certified_max_queries >= 4

    # Spend 2 queries + 1 promotion, then trigger variance invalidation latch in gen 0 (T*_hoeff=0 -> raises & latches).
    vault.record_promotion_query("holdout", delta_queries=1, promoted=True, certified_budget=budget)
    vault.record_promotion_query("holdout", delta_queries=1, promoted=False, certified_budget=budget)
    with pytest.raises(ReuseBudgetExhaustedError, match="max_queries"):
        vault.record_promotion_query(
            "holdout", delta_queries=1, promoted=False, certified_budget=budget, observed_paired_variance=0.20
        )
    st_pre = vault.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_pre["queries_spent"] == 2 and st_pre["promotions_spent"] == 1
    assert st_pre["anchor_queries_spent"] == 2 and st_pre["anchor_promotions_spent"] == 1
    assert st_pre["variance_invalidated_latched"] is True
    assert st_pre["status"] == "HALT"

    # Rotate partition to v2!
    rot = vault.rotate_partition("holdout", new_release_version="v2", reason="gen1 refresh")
    assert rot["partition"] == "holdout"
    assert rot["generation"] == 1
    assert rot["release_version"] == "v2"
    assert rot["retired_count"] == 6
    assert sorted(rot["retired_fixtures"]) == [f"ev_{idx}" for idx in range(6)]
    assert sorted(rot["preserved_anchors"]) == [f"anc_{idx}" for idx in range(4)]
    assert sorted(rot["previously_queried_anchors"]) == [f"anc_{idx}" for idx in range(4)]
    assert rot["queries_spent"] == 0 and rot["promotions_spent"] == 0
    assert rot["anchor_queries_spent"] == 2 and rot["anchor_promotions_spent"] == 1

    # Verify manifest invariants: reserve untouched, anchors unretired & marked anchor_previously_queried=True,
    # variance latch cleared, anchor counters preserved!
    assert vault.verify_integrity()["ok"] is True
    assert "res_0" in vault.unexposed_fixtures(partition="reserve")
    assert vault.unexposed_fixtures(partition="holdout") == [f"anc_{idx}" for idx in range(4)]

    # CRITICAL INVARIANT: adding only 6 fresh v2 evolving fixtures MUST NOT satisfy n_items=10 because
    # the 4 previously-queried immutable anchors are NOT counted as fresh i.i.d. items!
    for idx in range(6):
        vault.seal(f"ev_v2_{idx}", f"evolve-v2-{idx}".encode("utf-8"), partition="holdout", release_version="v2")
    st_partial = vault.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_partial["active_unexposed_fixtures"] == 10  # 4 stale anchors + 6 fresh evolving
    assert st_partial["fresh_unexposed_fixtures"] == 6    # ONLY the 6 fresh evolving items!
    assert st_partial["partition_size_shrunk"] is True
    assert st_partial["status"] == "HALT"
    assert st_partial["can_promote"] is False
    assert st_partial["variance_invalidated_latched"] is False
    assert st_partial["anchor_queries_spent"] == 2 and st_partial["anchor_promotions_spent"] == 1
    with pytest.raises(ReuseBudgetExhaustedError, match="shrunk below"):
        vault.record_promotion_query("holdout", promoted=False, certified_budget=budget)

    # Adding 4 more fresh v2 evolving fixtures brings fresh_unexposed_fixtures == 10 -> OK & anchor exposure accumulates!
    for idx in range(6, 10):
        vault.seal(f"ev_v2_{idx}", f"evolve-v2-{idx}".encode("utf-8"), partition="holdout", release_version="v2")
    st_replenished = vault.reuse_budget_status(partition="holdout", certified_budget=budget)
    assert st_replenished["fresh_unexposed_fixtures"] == 10
    assert st_replenished["partition_size_shrunk"] is False
    assert st_replenished["status"] == "OK"
    assert st_replenished["queries_spent"] == 0
    assert st_replenished["anchor_queries_spent"] == 2

    rec_gen1 = vault.record_promotion_query("holdout", delta_queries=1, promoted=True, certified_budget=budget)
    assert rec_gen1["generation"] == 1
    assert rec_gen1["queries_spent"] == 1 and rec_gen1["promotions_spent"] == 1
    assert rec_gen1["anchor_queries_spent"] == 3 and rec_gen1["anchor_promotions_spent"] == 2

    # Invalid rotate_partition inputs fail closed.
    with pytest.raises(ValueError, match="new_release_version"):
        vault.rotate_partition("holdout", new_release_version="   ")
    with pytest.raises(ValueError, match="partition"):
        vault.rotate_partition("", new_release_version="v3")


def test_fs_s75a_n_metrics_conjunctive_reuse_and_cli_manifest_wiring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Part B.2: n_metrics scales prefactor -> prefactor * n_metrics, bit-exact at n_metrics=1, wired to manifest/CLI."""
    from fast_agent.cli import main as cli_main
    from fast_agent.evidence import input_digest
    from fast_agent.models import DagValidationError, load_dag_spec

    # 1. Exact bit-for-bit identity at n_metrics=1 vs omitted.
    b_default = certified_reuse_budget(400, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05)
    b_m1 = certified_reuse_budget(400, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, n_metrics=1)
    assert b_m1 == b_default
    assert b_m1.n_metrics == 1 and b_m1.prefactor == 2.0

    # 2. n_metrics=m produces exact equivalence to alpha -> alpha / m across all bounds & protocols.
    for m in (2, 4, 8):
        b_m = certified_reuse_budget(400, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, n_metrics=m)
        b_scaled = certified_reuse_budget(400, 3, 0.10, alpha=0.05 / m, score_range=2.0, paired_variance=0.05)
        assert b_m.n_metrics == m
        assert b_m.prefactor == 2.0 * m
        assert b_m.certified_max_queries == b_scaled.certified_max_queries
        assert b_m.certified_max_queries_hoeffding == b_scaled.certified_max_queries_hoeffding
        assert b_m.certified_max_queries_bernstein == b_scaled.certified_max_queries_bernstein
        assert b_m.certified_max_queries_bennett == b_scaled.certified_max_queries_bennett
        assert b_m.certified_max_queries <= b_default.certified_max_queries
        # Exact union-bound satisfaction: tail_probability_bound(T*) <= alpha = 0.05.
        assert b_m.tail_probability_bound(b_m.certified_max_queries) <= 0.05 + 1e-12
        assert b_m.tail_probability_bound(b_m.certified_max_queries + 1) > 0.05
        # Margin inversion scales identically with alpha/m.
        assert math.isclose(
            b_m.certified_margin_at_queries(10),
            b_scaled.certified_margin_at_queries(10),
            rel_tol=1e-14,
        )
        assert any(f"n_metrics={m}" in a for a in b_m.assumptions)

    # One-sided binary paired mode: base prefactor 1.0 -> 1.0 * m.
    b_tri_m5 = certified_reuse_budget(
        400, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, mode="binary_paired_one_sided", n_metrics=5
    )
    b_tri_a5 = certified_reuse_budget(
        400, 3, 0.10, alpha=0.01, score_range=2.0, paired_variance=0.05, mode="binary_paired_one_sided"
    )
    assert b_tri_m5.prefactor == 5.0
    assert b_tri_m5.certified_max_queries == b_tri_a5.certified_max_queries

    # Strict validation: rejects bool, <= 0, float, str.
    for bad_m in (True, False, 0, -2, 1.5, "3"):
        with pytest.raises(ValueError, match="n_metrics"):
            certified_reuse_budget(400, 3, 0.10, n_metrics=bad_m)  # type: ignore[arg-type]

    # 3. Manifest ReuseBudgetConfig + input_digest preservation when n_metrics == 1.
    repo = tmp_path / "repo"
    repo.mkdir()
    vdir = tmp_path / "v_metrics"
    vdir.mkdir()
    base_doc = {
        "name": "metrics-dag",
        "repo_dir": str(repo),
        "run_dir": str(tmp_path / "run_m"),
        "models": {"executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []}},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "p", "review_enabled": False}],
        "holdout_vault": {
            "vault_dir": str(vdir),
            "reuse_budget": {"n_items": 400, "eps": 0.10, "sigma2": 0.05, "max_promotions": 3},
        },
    }
    doc_m1 = json.loads(json.dumps(base_doc))
    doc_m1["holdout_vault"]["reuse_budget"]["n_metrics"] = 1
    doc_m4 = json.loads(json.dumps(base_doc))
    doc_m4["holdout_vault"]["reuse_budget"]["n_metrics"] = 4

    spec_base = load_dag_spec(base_doc, base_dir=tmp_path)
    spec_m1 = load_dag_spec(doc_m1, base_dir=tmp_path)
    spec_m4 = load_dag_spec(doc_m4, base_dir=tmp_path)
    assert input_digest(spec_base) == input_digest(spec_m1)
    assert input_digest(spec_m4) != input_digest(spec_base)
    assert spec_m4.reuse_budget is not None
    assert spec_m4.reuse_budget.compute_certified_budget().n_metrics == 4
    assert spec_m4.reuse_budget.compute_certified_budget().certified_max_queries < (
        spec_base.reuse_budget.compute_certified_budget().certified_max_queries  # type: ignore[union-attr]
    )
    # Reject invalid n_metrics in manifest (bool, 0, or without certified triple).
    for bad_rb in (
        {"n_items": 400, "eps": 0.10, "max_promotions": 3, "n_metrics": True},
        {"n_items": 400, "eps": 0.10, "max_promotions": 3, "n_metrics": 0},
        {"n_metrics": 4},
    ):
        bad_doc = json.loads(json.dumps(base_doc))
        bad_doc["holdout_vault"]["reuse_budget"] = bad_rb
        with pytest.raises(DagValidationError):
            load_dag_spec(bad_doc, base_dir=tmp_path)

    # 4. CLI `fast-agent vault budget --n-metrics 4 --json`.
    rc = cli_main(
        [
            "vault",
            "budget",
            str(vdir),
            "--n-items",
            "400",
            "--eps",
            "0.10",
            "--sigma2",
            "0.05",
            "--max-promotions",
            "3",
            "--n-metrics",
            "4",
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    b4_ref = certified_reuse_budget(400, 3, 0.10, alpha=0.05, score_range=2.0, paired_variance=0.05, n_metrics=4)
    assert cli_out["budget"]["max_queries"] == b4_ref.certified_max_queries
    assert cli_out["budget"]["certified_budget"]["n_metrics"] == 4
    assert cli_out["budget"]["certified_budget"]["prefactor"] == 8.0


def test_blind_review_p1_1_n_metrics_overflow_free_and_rfc8259_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-1: Huge n_metrics (10**400, 10**308, 10**307 with alpha=1e-10) never overflow, emit valid RFC-8259 JSON,
    and keep exact consistent T*, margins, and tail probability bounds."""
    from fast_agent.cli import main as cli_main
    from fast_agent.models import load_dag_spec

    # 1. Exact float at n_metrics=1, finite float at 10**307, exact int at 10**308 and 10**400.
    b1 = certified_reuse_budget(24_000, 2, 0.25, alpha=0.05, score_range=2.0, n_metrics=1)
    assert isinstance(b1.prefactor, float) and b1.prefactor == 2.0

    # Choose n_items=24_000 so T* is strictly positive and <= 2^64 (exact single-integer T* vs T*+1 convergence).
    b307 = certified_reuse_budget(24_000, 2, 0.25, alpha=1e-10, score_range=2.0, n_metrics=10**307)
    assert isinstance(b307.prefactor, float) and math.isfinite(b307.prefactor)
    assert 0 < b307.certified_max_queries < (1 << 64)
    assert b307.tail_probability_bound(b307.certified_max_queries) <= 1e-10 + 1e-22
    assert b307.tail_probability_bound(b307.certified_max_queries + 1) > 1e-10
    margins_307 = b307.certified_margin_breakdown(1)
    assert math.isfinite(margins_307["hoeffding"]) and margins_307["hoeffding"] > 0.0
    assert json.dumps(b307.to_dict(), allow_nan=False)

    for huge_m, n_huge in ((10**308, 24_000), (10**400, 30_000)):
        b_huge = certified_reuse_budget(
            n_huge, 2, 0.25, alpha=0.05, score_range=2.0, paired_variance=0.05, n_metrics=huge_m
        )
        assert isinstance(b_huge.prefactor, int) and b_huge.prefactor == 2 * huge_m
        assert b_huge.certified_max_queries > 0
        assert b_huge.tail_probability_bound(b_huge.certified_max_queries) <= 0.05 + 1e-12
        if b_huge.certified_max_queries < (1 << 64):
            assert b_huge.tail_probability_bound(b_huge.certified_max_queries + 1) > 0.05
        margins_h = b_huge.certified_margin_breakdown(1)
        assert all(math.isfinite(v) and v > 0.0 for v in margins_h.values())
        serialized = json.dumps(b_huge.to_dict(), allow_nan=False)
        parsed = json.loads(serialized)
        assert parsed["prefactor"] == 2 * huge_m
        assert parsed["n_metrics"] == huge_m

    # One-sided binary paired mode with huge n_metrics=10**400.
    b_tri_huge = certified_reuse_budget(
        200_000, 2, 0.25, alpha=0.05, score_range=2.0, paired_variance=0.05, mode="binary_paired_one_sided", n_metrics=10**400
    )
    assert isinstance(b_tri_huge.prefactor, int) and b_tri_huge.prefactor == 10**400
    assert b_tri_huge.certified_max_queries > 0
    assert json.dumps(b_tri_huge.to_dict(), allow_nan=False)

    # Small n_items where T* == 0 is consistent with tail_probability_bound(1) > alpha and finite margins.
    b_zero = certified_reuse_budget(100, 2, 0.10, alpha=0.05, score_range=2.0, n_metrics=10**400)
    assert b_zero.certified_max_queries == 0
    assert b_zero.tail_probability_bound(1) == 1.0
    assert math.isfinite(b_zero.certified_margin_at_queries(1))

    # 2. Manifest loading and CLI `vault budget --n-metrics` succeed cleanly with RFC-8259 JSON for 10**400.
    repo = tmp_path / "repo_p11"
    repo.mkdir()
    vdir = tmp_path / "vault_p11"
    vdir.mkdir()
    doc = {
        "name": "p11-huge-metrics",
        "repo_dir": str(repo),
        "run_dir": str(tmp_path / "run_p11"),
        "models": {"executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []}},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "p", "review_enabled": False}],
        "holdout_vault": {
            "vault_dir": str(vdir),
            "reuse_budget": {"n_items": 200_000, "eps": 0.25, "max_promotions": 2, "n_metrics": 10**400},
        },
    }
    spec = load_dag_spec(doc, base_dir=tmp_path)
    assert spec.reuse_budget is not None
    assert spec.reuse_budget.compute_certified_budget().prefactor == 2 * (10**400)

    rc = cli_main(
        [
            "vault",
            "budget",
            str(vdir),
            "--n-items",
            "200000",
            "--eps",
            "0.25",
            "--max-promotions",
            "2",
            "--n-metrics",
            str(10**400),
            "--json",
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["budget"]["certified_budget"]["prefactor"] == 2 * (10**400)
    assert cli_payload["budget"]["max_queries"] > 0


def test_blind_review_p1_2_persisted_latches_honored_without_certified_budget_and_popoviciu_no_clobber(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-2: Persisted Popoviciu & variance-invalidation latches are enforced even when callers omit certified_budget;
    subsequent lower variance never clobbers Popoviciu's hoeffding_fallback_cap=None; partition=None exposes latch."""
    from fast_agent.cli import main as cli_main
    from fast_agent.tournament import evaluate_holdout_budget

    # Choose parameters with 0 < T*_hoeff < 40 < 50 < T*_best so Hoeffding cap is strictly positive and tighter than max_queries=50.
    budget = certified_reuse_budget(1_000, 2, 0.14, alpha=0.05, score_range=2.0, paired_variance=0.02)
    t_hoeff = budget.certified_max_queries_hoeffding
    assert 2 <= t_hoeff < 40 < 50 < budget.certified_max_queries

    # Case A: Variance-invalidation latch honored by callers passing max_queries=50 or uncapped without certified_budget.
    vdir_a = tmp_path / "vault_latch_var"
    vault_a = SealedHoldoutVault(vdir_a)
    vault_a.record_promotion_query(
        "holdout",
        delta_queries=1,
        promoted=False,
        certified_budget=budget,
        observed_paired_variance=0.08,  # > 0.02, <= Popoviciu 1.0 -> latches hoeffding_fallback_cap=t_hoeff
        enforce_partition_size=False,
    )

    st_part = vault_a.reuse_budget_status(max_queries=50, partition="holdout")
    assert st_part["variance_ceiling_violated"] is True
    assert st_part["variance_invalidated_latched"] is True
    assert st_part["popoviciu_violated"] is False
    assert st_part["hoeffding_fallback_max_queries"] == t_hoeff
    assert st_part["remaining_queries"] == t_hoeff - 1
    assert st_part["status"] == "WARNING"

    st_all = vault_a.reuse_budget_status(max_queries=50)
    assert st_all["variance_invalidated_latched"] is True
    assert st_all["variance_ceiling_violated"] is True
    assert st_all["hoeffding_fallback_max_queries"] == t_hoeff
    assert st_all["remaining_queries"] == t_hoeff - 1

    st_uncapped = evaluate_holdout_budget(vault_a, partition="holdout")
    assert st_uncapped["variance_invalidated_latched"] is True
    assert st_uncapped["variance_ceiling_violated"] is True
    assert st_uncapped["remaining_queries"] == t_hoeff - 1

    # CLI `vault budget --max-queries 50` must also enforce the latched Hoeffding fallback cap.
    assert cli_main(["vault", "budget", str(vdir_a), "--partition", "holdout", "--max-queries", "50", "--json"]) == 0
    cli_var = json.loads(capsys.readouterr().out)["budget"]
    assert cli_var["variance_invalidated_latched"] is True
    assert cli_var["remaining_queries"] == t_hoeff - 1

    # Spend remaining queries up to t_hoeff without certified_budget, then next query MUST fail closed!
    if t_hoeff > 1:
        vault_a.record_promotion_query("holdout", delta_queries=t_hoeff - 1, max_queries=50)
    with pytest.raises(ReuseBudgetExhaustedError, match="max_queries"):
        vault_a.record_promotion_query("holdout", delta_queries=1, max_queries=50)
    with pytest.raises(ReuseBudgetExhaustedError, match="max_queries"):
        vault_a.record_promotion_query("holdout", delta_queries=1)  # even uncapped!
    st_halted = vault_a.reuse_budget_status(max_queries=50, partition="holdout")
    assert st_halted["status"] == "HALT" and st_halted["can_promote"] is False and st_halted["remaining_queries"] == 0
    st_halted_all = vault_a.reuse_budget_status(max_queries=50)
    assert st_halted_all["status"] == "HALT" and st_halted_all["variance_invalidated_latched"] is True

    # Case B: Popoviciu latch cannot be bypassed when certified_budget=None AND cannot be clobbered by lower obs_var.
    vdir_b = tmp_path / "vault_latch_pop"
    vault_b = SealedHoldoutVault(vdir_b)
    with pytest.raises(ReuseBudgetExhaustedError, match="Popoviciu"):
        vault_b.record_promotion_query(
            "holdout",
            delta_queries=1,
            certified_budget=budget,
            observed_paired_variance=1.5,  # > Popoviciu 1.0
            enforce_partition_size=False,
        )
    # Subsequent call with lower obs_var (between paired_variance and Popoviciu) MUST NOT overwrite hoeffding_fallback_cap=None!
    with pytest.raises(ReuseBudgetExhaustedError, match="Popoviciu"):
        vault_b.record_promotion_query(
            "holdout",
            delta_queries=1,
            certified_budget=budget,
            observed_paired_variance=0.08,
            enforce_partition_size=False,
        )
    raw_manifest = json.loads((vdir_b / "vault_manifest.json").read_text(encoding="utf-8"))
    part_rec = raw_manifest["reuse_budget"]["by_partition"]["holdout"]
    assert part_rec["popoviciu_invalidated"] is True
    assert part_rec["hoeffding_fallback_cap"] is None

    # Callers omitting certified_budget MUST STILL fail closed with Popoviciu HALT!
    with pytest.raises(ReuseBudgetExhaustedError, match="Popoviciu"):
        vault_b.record_promotion_query("holdout", delta_queries=1, max_queries=50)
    with pytest.raises(ReuseBudgetExhaustedError, match="Popoviciu"):
        vault_b.record_promotion_query("holdout", delta_queries=1)

    for st in (
        vault_b.reuse_budget_status(max_queries=50, partition="holdout"),
        vault_b.reuse_budget_status(max_queries=50),
        evaluate_holdout_budget(vault_b, partition="holdout"),
        evaluate_holdout_budget(vault_b, partition=None),
    ):
        assert st["popoviciu_violated"] is True
        assert st["variance_invalidated_latched"] is True
        assert st["status"] == "HALT"
        assert st["can_promote"] is False
        assert st["remaining_queries"] == 0

    assert cli_main(["vault", "budget", str(vdir_b), "--max-queries", "50", "--json"]) == 0
    cli_pop = json.loads(capsys.readouterr().out)["budget"]
    assert cli_pop["popoviciu_violated"] is True and cli_pop["status"] == "HALT" and cli_pop["remaining_queries"] == 0


def test_blind_review_nit_1_prestaged_anchor_stays_fresh_across_rotate_partition(tmp_path: Path) -> None:
    """NIT-1: Anchors pre-staged AFTER gen-0 queries (anchor_queried_since_seal=False) stay fresh across rotate_partition,
    while anchors present during queries are marked anchor_previously_queried=True."""
    vdir = tmp_path / "vault_nit1"
    vault = SealedHoldoutVault(vdir)

    vault.seal("anc_queried", b"anchor-0", partition="holdout", is_anchor=True, release_version="v1")
    vault.seal("ev_0", b"evolve-0", partition="holdout", is_anchor=False, release_version="v1")
    vault.record_promotion_query("holdout", delta_queries=2, promoted=True)

    # Pre-stage a brand-new anchor AFTER gen-0 queries were spent, right before rotation!
    vault.seal("anc_prestaged", b"anchor-1", partition="holdout", is_anchor=True, release_version="v2")

    rot = vault.rotate_partition("holdout", new_release_version="v2")
    assert sorted(rot["preserved_anchors"]) == ["anc_prestaged", "anc_queried"]
    assert rot["previously_queried_anchors"] == ["anc_queried"]
    assert rot["anchor_queries_spent"] == 2
    assert rot["anchor_promotions_spent"] == 1

    st = vault.reuse_budget_status(max_queries=10, partition="holdout")
    assert st["active_unexposed_fixtures"] == 2
    assert st["fresh_unexposed_fixtures"] == 1  # anc_prestaged stays fresh; anc_queried is stale!

    # Second case: queries ran with NO anchors, then anchor pre-staged, then rotated -> anchor_queries_spent stays 0!
    vdir2 = tmp_path / "vault_nit1_no_prior_anchor"
    vault2 = SealedHoldoutVault(vdir2)
    vault2.seal("ev_0", b"evolve-0", partition="holdout", is_anchor=False, release_version="v1")
    vault2.record_promotion_query("holdout", delta_queries=3, promoted=True)
    vault2.seal("anc_fresh", b"anchor-fresh", partition="holdout", is_anchor=True, release_version="v2")
    rot2 = vault2.rotate_partition("holdout", new_release_version="v2")
    assert rot2["previously_queried_anchors"] == []
    assert rot2["anchor_queries_spent"] == 0
    assert rot2["anchor_promotions_spent"] == 0
    st2 = vault2.reuse_budget_status(max_queries=10, partition="holdout")
    assert st2["fresh_unexposed_fixtures"] == 1

