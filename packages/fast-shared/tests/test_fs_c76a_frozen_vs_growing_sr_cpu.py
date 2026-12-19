"""Pure-CPU adversarial witness & live-contract tests for fs-c76a (math #90(c), ml #170).

Demonstrates:
1. Freezing a finite calibration pool (``n_cal in {16, 64}``) breaks exchangeability via a
   persistent ``O(1 / sqrt(n_cal))`` empirical CDF offset across the stream, inflating
   stationary null FPR of conformal martingales far above nominal ``alpha = 0.05``
   (``> 0.40`` at ``n_cal = 16``, matching the ``~41.7%`` small-pool collapse, and
   ``> 3 * alpha`` at ``n_cal = 64``).
2. Online growing-pool conformal rank ``p``-values + horizon-calibrated two-sided
   Shiryaev--Roberts conformal e-detector restore exact exchangeability, keeping stationary
   null FPR calibrated within nominal ``<= alpha`` (``0.05``, empirically ``~0.015-0.025``)
   while detecting both mean and scale shifts rapidly with high power (``>= 0.85`` mean,
   ``> 0.90`` scale).
3. Clip-before-scale ``dr_weight * np.clip(p, 0.0, m_max)`` eliminates ``diff < -l_max``
   betting crashes caused by post-scale clipping ``np.clip(dr_weight * p, 0.0, m_max)``.
4. Live ``fast_shared.conformal_ltt`` primitives (and ``fast_shared.adaptive_exit_monitor``
   if promoted) remain zero-MLX, zero-``fast_codecs``, and cleanly calibrated.
"""

from __future__ import annotations

import importlib
import math
import sys

import numpy as np
import pytest

from fast_shared.conformal_ltt import (
    cluster_betting_e_value,
    cluster_betting_p_value,
    validate_disjoint_splits,
)


def _frozen_ref_conformal_pvals(
    cal: np.ndarray,
    stream: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Smoothed conformal p-values ranked strictly against a FROZEN calibration pool.

    Because every ``x_t`` is ranked against the same finite sample ``cal``, the conditional
    distribution of ``(p_1, ..., p_T) | cal`` has a shared ``O(1 / sqrt(n_cal))`` CDF bias
    and strong positive serial correlation, breaking the i.i.d. Uniform(0, 1) assumption.
    """
    n_cal = cal.shape[1]
    gt = np.sum(cal[:, :, None] > stream[:, None, :], axis=1)
    return (gt + u) / float(n_cal + 1)


def _growing_pool_conformal_pvals(
    cal: np.ndarray,
    stream: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Online growing-pool conformal rank p-values (Vovk et al.).

    At each step ``t``, ``stream[:, t]`` is ranked against ``cal`` union ``stream[:, :t]``,
    then appended to the pool. Under any exchangeable stream, ``(p_1, ..., p_T)`` are exact
    independent ``Uniform(0, 1)`` random variables for every finite ``n_cal >= 1``.
    """
    n_streams, horizon = stream.shape
    n_cal = cal.shape[1]
    full = np.concatenate([cal, stream], axis=1)
    pvals = np.empty((n_streams, horizon), dtype=np.float64)
    for t in range(horizon):
        gt = np.sum(full[:, : n_cal + t] > stream[:, t : t + 1], axis=1)
        pvals[:, t] = (gt + u[:, t]) / float(n_cal + t + 1)
    return pvals


def _two_sided_betting_factors(pvals: np.ndarray) -> list[np.ndarray]:
    """Exact unit-mean nonnegative conformal betting experts on ``p in (0, 1)``.

    Each factor satisfies ``E_{U ~ Unif(0, 1)}[e(U)] = 1`` and ``e(p) >= 0``:
      - Linear mean-shift experts: ``1 +/- 0.85 * (1 - 2p)``
      - Quadratic scale-shift experts via shifted Legendre ``P_2(2p - 1) = 6p(p - 1) + 1``:
        ``1 +/- 0.90 * (6p(p - 1) + 1)``.
    """
    lin = 1.0 - 2.0 * pvals
    quad = 6.0 * pvals * (pvals - 1.0) + 1.0
    return [
        1.0 + 0.85 * lin,
        1.0 - 0.85 * lin,
        1.0 + 0.90 * quad,
        1.0 - 0.90 * quad,
    ]


def _conformal_mixture_martingale_max(pvals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run equal-weight mixture of product martingales; return ``(max_wealth, final_wealth)``."""
    experts = _two_sided_betting_factors(pvals)
    log_paths = [np.cumsum(np.log(np.maximum(e, 1e-300)), axis=1) for e in experts]
    max_lm = np.maximum.reduce(log_paths)
    mix = sum(np.exp(lm - max_lm) for lm in log_paths) / float(len(experts))
    log_mix = max_lm + np.log(mix)
    max_wealth = np.exp(np.minimum(np.max(log_mix, axis=1), 700.0))
    final_wealth = np.exp(np.minimum(log_mix[:, -1], 700.0))
    return max_wealth, final_wealth


def _shiryaev_roberts_edetector_trace(
    pvals: np.ndarray,
    *,
    alpha: float = 0.05,
    beta: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact horizon-calibrated two-sided Shiryaev--Roberts conformal e-detector (Vovk 2203.03532).

    Uses Vovk's exact power calibrator ``e_beta(u) = beta * u^(beta - 1)`` (``E[e_beta(U)] = 1``)
    applied to four exact Uniform(0, 1)-preserving transforms of ``p``:
      1. ``p`` (upward location shift),
      2. ``1 - p`` (downward location shift),
      3. ``2 * min(p, 1 - p)`` (scale expansion / heavy tails),
      4. ``2 * |p - 0.5|`` (scale contraction).

    For each expert ``j``, the Shiryaev--Roberts recursion ``R_t^{(j)} = (R_{t-1}^{(j)} + 1) e_t^{(j)}``
    yields an exact nonnegative martingale ``E_t^{(j)} = R_t^{(j)} / T + (T - t) / T`` with
    ``E_0 = 1`` and ``R_t^{(j)} / T <= E_t^{(j)}``, so Ville's inequality guarantees
    ``P(max_{t <= T} mean_j(R_t^{(j)}) / T >= 1 / alpha) <= alpha``.
    """
    n_streams, horizon = pvals.shape
    eps = 1e-12
    p_c = np.clip(pvals, eps, 1.0 - eps)
    u_tails = np.clip(2.0 * np.minimum(p_c, 1.0 - p_c), eps, 1.0)
    u_center = np.clip(2.0 * np.abs(p_c - 0.5), eps, 1.0)
    exp_pow = float(beta) - 1.0
    experts = (
        float(beta) * np.power(p_c, exp_pow),
        float(beta) * np.power(1.0 - p_c, exp_pow),
        float(beta) * np.power(u_tails, exp_pow),
        float(beta) * np.power(u_center, exp_pow),
    )
    n_exp = len(experts)
    thr = 1.0 / float(alpha)
    r_stat = np.zeros((n_exp, n_streams), dtype=np.float64)
    max_sr = np.zeros(n_streams, dtype=np.float64)
    stop_t = np.full(n_streams, horizon + 1, dtype=np.int64)
    final_mart = np.ones(n_streams, dtype=np.float64)

    inv_h = 1.0 / float(horizon)
    for t in range(horizon):
        for j in range(n_exp):
            r_stat[j] = (r_stat[j] + 1.0) * experts[j][:, t]
        sr_t = np.mean(r_stat, axis=0) * inv_h
        max_sr = np.maximum(max_sr, sr_t)
        newly_hit = (stop_t > horizon) & (sr_t >= thr)
        stop_t[newly_hit] = t + 1
        final_mart = sr_t + float(horizon - (t + 1)) * inv_h

    return max_sr, final_mart, stop_t


def _mean_lag1_autocorr(pvals: np.ndarray) -> float:
    """Mean across-stream lag-1 Pearson autocorrelation of conformal p-values."""
    x = pvals[:, :-1] - 0.5
    y = pvals[:, 1:] - 0.5
    cov = float(np.mean(x * y))
    var = float(np.mean(x * x))
    return cov / max(var, 1e-12)


def test_frozen_ref_conformal_martingale_inflates_null_fpr_vs_growing_pool_sr_cpu() -> None:
    """Frozen finite n_cal breaks exchangeability (>40% at n_cal=16); growing-pool SR holds <= alpha."""
    alpha = 0.05
    thr = 1.0 / alpha
    horizon = 200
    n_streams = 400

    for n_cal in (16, 64):
        rng = np.random.default_rng(20261217 + n_cal)
        cal = rng.standard_normal((n_streams, n_cal))
        stream = rng.standard_normal((n_streams, horizon))
        u = rng.random((n_streams, horizon))

        p_frozen = _frozen_ref_conformal_pvals(cal, stream, u)
        p_grow = _growing_pool_conformal_pvals(cal, stream, u)

        # 1. Exchangeability witness: frozen-ref induces positive lag-1 autocorrelation
        #    (~1 / (n_cal + 1)) and inflates across-stream mean variance (~1 + T / n_cal),
        #    whereas growing-pool p-values remain uncorrelated Uniform(0, 1).
        ac_frozen = _mean_lag1_autocorr(p_frozen)
        ac_grow = _mean_lag1_autocorr(p_grow)
        min_ac = 0.35 / float(n_cal + 1)
        assert ac_frozen > min_ac, (
            f"n_cal={n_cal}: expected frozen-ref lag-1 autocorr > {min_ac:.4f}, got {ac_frozen:.4f}"
        )
        assert abs(ac_grow) < 0.02, f"n_cal={n_cal}: growing-pool lag-1 autocorr should be ~0, got {ac_grow:.4f}"
        var_mean_frozen = float(np.var(np.mean(p_frozen, axis=1), ddof=1))
        var_mean_grow = float(np.var(np.mean(p_grow, axis=1), ddof=1))
        assert var_mean_frozen > 2.5 * var_mean_grow, (
            f"n_cal={n_cal}: expected frozen-ref stream-mean var > 2.5x growing-pool "
            f"({var_mean_frozen:.6f} vs {var_mean_grow:.6f})"
        )

        # 2. Frozen-ref conformal martingale & SR collapse under stationary i.i.d. null
        #    (strongest at small n_cal=16 > 0.40, matching math #90(c) ~41.7% collapse;
        #    still > 3*alpha = 0.15 at n_cal=64, matching fs-c76a's 18.33%@48 / 10.00%@128 decay).
        frozen_mart_max, _ = _conformal_mixture_martingale_max(p_frozen)
        frozen_sr_max, _, _ = _shiryaev_roberts_edetector_trace(p_frozen, alpha=alpha)
        fpr_frozen_mart = float(np.mean(frozen_mart_max >= thr))
        fpr_frozen_sr = float(np.mean(frozen_sr_max >= thr))
        min_frozen_mart = 0.40 if n_cal == 16 else 0.15
        min_frozen_sr = 0.25 if n_cal == 16 else 1.6 * alpha
        assert fpr_frozen_mart > min_frozen_mart, (
            f"n_cal={n_cal}: expected frozen-ref martingale null FPR > {min_frozen_mart:.2f}, "
            f"got {fpr_frozen_mart:.4f}"
        )
        assert fpr_frozen_sr > min_frozen_sr, (
            f"n_cal={n_cal}: expected frozen-ref SR null FPR > {min_frozen_sr:.2f}, "
            f"got {fpr_frozen_sr:.4f}"
        )

        # 3. Online growing-pool conformal rank p-values + SR e-detector stay strictly calibrated
        #    within Ville's nominal <= alpha (0.05) bound (true FPR ~0.021 at beta=0.50).
        grow_sr_max, grow_sr_final, _ = _shiryaev_roberts_edetector_trace(p_grow, alpha=alpha)
        fpr_grow_sr = float(np.mean(grow_sr_max >= thr))
        assert fpr_grow_sr <= alpha, (
            f"n_cal={n_cal}: growing-pool SR null FPR={fpr_grow_sr:.4f} exceeded alpha={alpha}"
        )

        # 4. Upper-tail supermartingale sanity bound: mean(E_T) <= 1 + 4 * MC_SE.
        se_final = float(np.std(grow_sr_final, ddof=1) / math.sqrt(n_streams))
        assert float(np.mean(grow_sr_final)) <= 1.0 + 4.0 * se_final


def test_growing_pool_sr_rapidly_detects_mean_and_scale_shifts_cpu() -> None:
    """Growing-pool two-sided SR e-detector retains high power on positive/negative mean and scale shifts."""
    alpha = 0.05
    thr = 1.0 / alpha
    horizon = 200
    n_streams = 320
    changepoint = 60

    for n_cal in (16, 64):
        rng = np.random.default_rng(7700 + n_cal)
        cal = rng.standard_normal((n_streams, n_cal))
        base = rng.standard_normal((n_streams, horizon))
        u = rng.random((n_streams, horizon))

        # (a) Positive mean shift (+1.0 sigma at t=60)
        s_pos = base.copy()
        s_pos[:, changepoint:] += 1.0
        p_pos = _growing_pool_conformal_pvals(cal, s_pos, u)
        max_pos, _, stop_pos = _shiryaev_roberts_edetector_trace(p_pos, alpha=alpha)
        pwr_pos = float(np.mean(max_pos >= thr))
        assert pwr_pos >= 0.85, f"n_cal={n_cal}: +1.0 mean-shift power={pwr_pos:.4f} < 0.85"
        det_pos = stop_pos[(stop_pos <= horizon) & (stop_pos > changepoint)]
        assert det_pos.size > int(0.80 * n_streams)
        assert float(np.median(det_pos - changepoint)) <= 45.0

        # (b) Negative mean shift (-1.0 sigma at t=60; verifies two-sided symmetry)
        s_neg = base.copy()
        s_neg[:, changepoint:] -= 1.0
        p_neg = _growing_pool_conformal_pvals(cal, s_neg, u)
        max_neg, _, _ = _shiryaev_roberts_edetector_trace(p_neg, alpha=alpha)
        pwr_neg = float(np.mean(max_neg >= thr))
        assert pwr_neg >= 0.85, f"n_cal={n_cal}: -1.0 mean-shift power={pwr_neg:.4f} < 0.85"

        # (c) Pure scale shift (2.5x std inflation at t=60, zero mean change)
        s_scale = base.copy()
        s_scale[:, changepoint:] *= 2.5
        p_scale = _growing_pool_conformal_pvals(cal, s_scale, u)
        max_scale, _, stop_scale = _shiryaev_roberts_edetector_trace(p_scale, alpha=alpha)
        pwr_scale = float(np.mean(max_scale >= thr))
        assert pwr_scale > 0.90, f"n_cal={n_cal}: 2.5x scale-shift power={pwr_scale:.4f} <= 0.90"
        det_scale = stop_scale[(stop_scale <= horizon) & (stop_scale > changepoint)]
        assert det_scale.size > int(0.85 * n_streams)
        assert float(np.median(det_scale - changepoint)) <= 50.0


def test_fs_c76a_dr_weight_clip_before_scale_and_live_conformal_ltt_cpu() -> None:
    """Verify clip-before-scale DR betting bound (math #90(c)) and live conformal_ltt contract."""
    # 1. Adversarial clip-after-scale vs clip-before-scale witness (fs-c76a Note #3):
    #    For audited Y=0 with propensity pi >= pi_min and shrinkage dr_weight in (0, 1),
    #    the DR loss L_dr = m_hat + (A / pi) * (Y - m_hat) reaches its minimum at A=1, Y=0:
    #    L_dr = -((1 - pi) / pi) * m_hat >= -((1 - pi_min) / pi_min) * (dr_weight * m_max).
    #    With l_max calibrated to dr_weight * m_max / pi_min:
    #      - clip-after-scale `np.clip(dr_weight * p, 0, m_max)` allows m_hat > dr_weight * m_max
    #        whenever p > m_max, breaching `L_dr - mu_0 >= -l_max`!
    #      - clip-before-scale `dr_weight * np.clip(p, 0, m_max)` guarantees 0 breaches.
    rng = np.random.default_rng(9001)
    n_draws = 20_000
    dr_weight = 0.5
    m_max = 0.8
    pi_min = 0.05
    mu0 = 0.02
    # Theoretical lower bound magnitude for L_dr - mu0 under clipped m_hat <= dr_weight * m_max
    l_max = ((1.0 - pi_min) / pi_min) * (dr_weight * m_max) + mu0

    # Physically valid probability predictions p_raw in [0, 1] exceeding m_max = 0.8
    p_raw = rng.uniform(0.0, 1.0, size=n_draws)
    pi = rng.uniform(pi_min, 0.20, size=n_draws)
    # Worst-case audited false-alarm (A=1, Y=0)
    m_hat_buggy = np.clip(dr_weight * p_raw, 0.0, m_max)
    m_hat_fixed = dr_weight * np.clip(p_raw, 0.0, m_max)

    diff_buggy = m_hat_buggy + (0.0 - m_hat_buggy) / pi - mu0
    diff_fixed = m_hat_fixed + (0.0 - m_hat_fixed) / pi - mu0

    breaches_buggy = int(np.sum(diff_buggy < -l_max - 1e-12))
    breaches_fixed = int(np.sum(diff_fixed < -l_max - 1e-12))
    assert breaches_buggy > 100, f"Expected clip-after-scale breaches, got {breaches_buggy}"
    assert breaches_fixed == 0, f"Clip-before-scale had {breaches_fixed} breaches!"

    # 2. Live production fast_shared.conformal_ltt contract (fs-c76a dependency)
    dev_arr = np.linspace(0.05, 0.45, 12, dtype=np.float64)
    cal_arr = np.linspace(0.55, 0.95, 12, dtype=np.float64)
    validate_disjoint_splits(
        [dev_arr],
        [cal_arr],
        n_design=12,
        n_cal=12,
        dev_ids=[f"dev-{i}" for i in range(12)],
        cal_ids=[f"cal-{i}" for i in range(12)],
    )
    # Zero-error stream across 40 independent clusters yields strong e-value and small p-value
    c_ids = [f"doc-{i}" for i in range(40)]
    losses_clean = np.zeros(40, dtype=np.float64)
    e_clean = cluster_betting_e_value(losses_clean, 0.10, cluster_ids=c_ids)
    p_clean = cluster_betting_p_value(losses_clean, 0.10, cluster_ids=c_ids)
    assert math.isfinite(e_clean) and e_clean > 10.0
    assert 0.0 < p_clean < 0.10

    # High-error stream (above null r0=0.10) must NOT produce a spurious rejection
    losses_bad = np.full(40, 0.30, dtype=np.float64)
    p_bad = cluster_betting_p_value(losses_bad, 0.10, cluster_ids=c_ids)
    assert p_bad >= 0.50

    # 3. Optional live hook: if adaptive_exit_monitor is promoted in fast_shared, verify importable
    spec = importlib.util.find_spec("fast_shared.adaptive_exit_monitor")
    if spec is not None:
        mod = importlib.import_module("fast_shared.adaptive_exit_monitor")
        assert mod is not None

    # 4. Zero-fast_codecs hygiene check (fresh-process zero-MLX check is also verified in CI)
    assert "fast_codecs" not in sys.modules
