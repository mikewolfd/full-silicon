"""Pure-CPU regression tests for fs-jo23 (DtACI B=1 clip, BatchMVP higher quantile,
_FastWeightedScoreWindow push_batch B > window_size) and fs-ug22 (BatchGCP capped
sublinear regularization and high-accuracy aps_det/raps_det non-collapsing score scale).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

import fast_shared.croq as croq_mod
from fast_shared.croq import (
    BatchGroupConformalRouter,
    OnlineConformalConfig,
    OnlineConformalController,
    _FastWeightedScoreWindow,
    compute_nonconformity_scores,
    solve_pinball_regression_mm,
    split_conformal_quantile,
)


def _run_legacy_dtaci_b1_clip0(
    cal_scores: np.ndarray,
    stream: np.ndarray,
    *,
    alpha: float = 0.05,
    dtaci_gammas: tuple[float, ...] | None = None,
) -> tuple[list[float], list[float]]:
    """Counterfactual pre-fix B=1 DtACI identical to croq.py except [0.0, 1.0] expert clip."""
    cfg = (
        OnlineConformalConfig(alpha=alpha, mode="dtaci", dtaci_gammas=dtaci_gammas)
        if dtaci_gammas is not None
        else OnlineConformalConfig(alpha=alpha, mode="dtaci")
    )
    ctrl = OnlineConformalController(cfg).fit_initial(cal_scores)
    errs: list[float] = []
    a_effs: list[float] = []
    for s_raw in stream.tolist():
        s_t = float(s_raw)
        q_t = ctrl.predict_threshold()
        a_effs.append(ctrl.alpha_eff)
        errs.append(1.0 if (s_t > q_t + 1e-12) else 0.0)
        beta_t = ctrl._window.upper_tail_mass(s_t, bound=cfg.loss_bound_b)
        n_exp = len(cfg.dtaci_gammas)
        losses_k = [croq_mod._pinball_loss_dtaci(beta_t, a_k, cfg.alpha) for a_k in ctrl._dtaci_alphas]
        min_l = min(losses_k)
        eta = ctrl._dtaci_eta
        w_bar = [w * math.exp(-eta * (lk - min_l)) for w, lk in zip(ctrl._dtaci_weights, losses_k)]
        w_sum = sum(w_bar)
        if w_sum <= 1e-300:
            w_bar = [1.0 / float(n_exp)] * n_exp
        else:
            inv_s = 1.0 / w_sum
            w_bar = [w * inv_s for w in w_bar]
        sig = ctrl._dtaci_sigma
        mix = sig / float(n_exp)
        keep = 1.0 - sig
        ctrl._dtaci_weights = [keep * w + mix for w in w_bar]
        for k, gamma_k in enumerate(cfg.dtaci_gammas):
            a_k = ctrl._dtaci_alphas[k]
            err_k = 1.0 if a_k > beta_t + 1e-12 else 0.0
            a_new = a_k + gamma_k * (cfg.alpha - err_k)
            ctrl._dtaci_alphas[k] = 0.0 if a_new < 0.0 else (1.0 if a_new > 1.0 else a_new)
        ctrl._window.push(s_t)
        ctrl._compute_current_threshold()
    return errs, a_effs


def _run_live_dtaci_b1(
    cal_scores: np.ndarray,
    stream: np.ndarray,
    *,
    alpha: float = 0.05,
    dtaci_gammas: tuple[float, ...] | None = None,
) -> tuple[list[float], list[float], OnlineConformalController]:
    cfg = (
        OnlineConformalConfig(alpha=alpha, mode="dtaci", dtaci_gammas=dtaci_gammas)
        if dtaci_gammas is not None
        else OnlineConformalConfig(alpha=alpha, mode="dtaci")
    )
    ctrl = OnlineConformalController(cfg).fit_initial(cal_scores)
    errs: list[float] = []
    a_effs: list[float] = []
    for s_raw in stream.tolist():
        rec = ctrl.update_with_receipt(float(s_raw))
        errs.append(rec.err_t)
        a_effs.append(rec.alpha_eff)
    return errs, a_effs, ctrl


# ---------------------------------------------------------------------------
# 1. fs-jo23 Part A: B=1 DtACI [-1.0, 1.0] Expert Clip
# ---------------------------------------------------------------------------


def test_fs_jo23_part_a_dtaci_b1_clip_neg1_drift_and_stationary_cpu() -> None:
    """Verify B=1 DtACI [-1.0, 1.0] clip cuts drift miscoverage (>=4 pp ramp, >=2 pp step) at <=0.2 pp stationary cost."""
    rng = np.random.default_rng(20261215)
    cal = rng.normal(0.0, 1.0, size=300)

    # 1. Monotone ramp drift (0.05 * t, 250 steps): old [0, 1] clip traps a_eff > 0.
    ramp_stream = 0.05 * np.arange(1, 251, dtype=np.float64) + rng.normal(0.0, 0.25, size=250)
    old_ramp_errs, old_ramp_a = _run_legacy_dtaci_b1_clip0(cal, ramp_stream, alpha=0.05)
    new_ramp_errs, new_ramp_a, ctrl_ramp = _run_live_dtaci_b1(cal, ramp_stream, alpha=0.05)
    ramp_reduction = float(np.mean(old_ramp_errs) - np.mean(new_ramp_errs))
    assert min(old_ramp_a) > 0.0, "Expected legacy [0, 1] clip to trap a_eff > 0"
    assert min(new_ramp_a) <= 0.0, "Expected live [-1, 1] clip to reach a_eff <= 0 under persistent drift"
    assert any(a < 0.0 for a in ctrl_ramp._dtaci_alphas)
    assert all(-1.0 <= a <= 1.0 for a in ctrl_ramp._dtaci_alphas)
    assert ramp_reduction >= 0.04, (
        f"Expected >= 4 pp ramp miscoverage reduction, got {100.0 * ramp_reduction:+.2f} pp "
        f"(old={100.0 * np.mean(old_ramp_errs):.2f}%, new={100.0 * np.mean(new_ramp_errs):.2f}%)"
    )

    # 2. Abrupt 5-sigma step shift: N(0, 1) -> N(5.0, 0.5).
    step_stream = np.concatenate(
        [
            rng.normal(0.0, 1.0, size=100),
            rng.normal(5.0, 0.5, size=100),
        ]
    )
    old_step_errs, _ = _run_legacy_dtaci_b1_clip0(cal, step_stream, alpha=0.05)
    new_step_errs, _, _ = _run_live_dtaci_b1(cal, step_stream, alpha=0.05)
    step_reduction = float(np.mean(old_step_errs) - np.mean(new_step_errs))
    assert step_reduction >= 0.02, (
        f"Expected >= 2 pp step-shift miscoverage reduction, got {100.0 * step_reduction:+.2f} pp "
        f"(old={100.0 * np.mean(old_step_errs):.2f}%, new={100.0 * np.mean(new_step_errs):.2f}%)"
    )

    # 3. Stationary stream (multi-seed average over 20 x 300 = 6000 steps):
    # - On default gammas, removing the upward [0,1] bias eliminates stationary over-miscoverage (no degradation <= 0.2 pp).
    # - On standard Gibbs & Candes gammas (0.005..0.08), absolute stationary change <= 0.2 pp.
    old_stat_def, new_stat_def = [], []
    old_stat_gc, new_stat_gc = [], []
    gc_gammas = (0.005, 0.01, 0.02, 0.04, 0.08)
    for seed in range(20):
        s_rng = np.random.default_rng(1000 + seed)
        cal_s = s_rng.normal(0.0, 1.0, size=300)
        stat_stream = s_rng.normal(0.0, 1.0, size=300)
        oe, _ = _run_legacy_dtaci_b1_clip0(cal_s, stat_stream, alpha=0.05)
        ne, _, _ = _run_live_dtaci_b1(cal_s, stat_stream, alpha=0.05)
        old_stat_def.extend(oe)
        new_stat_def.extend(ne)
        oe_g, _ = _run_legacy_dtaci_b1_clip0(cal_s, stat_stream, alpha=0.05, dtaci_gammas=gc_gammas)
        ne_g, _, _ = _run_live_dtaci_b1(cal_s, stat_stream, alpha=0.05, dtaci_gammas=gc_gammas)
        old_stat_gc.extend(oe_g)
        new_stat_gc.extend(ne_g)
    assert float(np.mean(new_stat_def) - np.mean(old_stat_def)) <= 0.002
    assert abs(float(np.mean(new_stat_def)) - 0.05) <= 0.005
    assert abs(float(np.mean(new_stat_gc) - np.mean(old_stat_gc))) <= 0.002, (
        f"Expected <= 0.2 pp stationary change on GC gammas, got "
        f"{100.0 * abs(np.mean(new_stat_gc) - np.mean(old_stat_gc)):.3f} pp"
    )

    # 4. B=1 update_with_receipt and update_batch_with_receipts([s]) parity + lower bound -1.0 clamp.
    cfg = OnlineConformalConfig(alpha=0.05, mode="dtaci")
    c_scalar = OnlineConformalController(cfg).fit_initial(cal)
    c_batch1 = OnlineConformalController(cfg).fit_initial(cal)
    for s_val in [10.0 + float(i) for i in range(10)]:
        r1 = c_scalar.update_with_receipt(s_val)
        r2 = c_batch1.update_batch_with_receipts([s_val])[0]
        assert r1.q_t == r2.q_t or (math.isinf(r1.q_t) and math.isinf(r2.q_t))
        assert r1.alpha_eff == pytest.approx(r2.alpha_eff, abs=1e-12)
    assert c_scalar._dtaci_alphas == pytest.approx(c_batch1._dtaci_alphas, abs=1e-12)
    assert min(c_scalar._dtaci_alphas) < 0.0
    # Explicit -1.0 lower clamp verification (0.05 + 1.5*(0.05 - 1.0) = -1.375 -> -1.0).
    c_clamp = OnlineConformalController(
        OnlineConformalConfig(alpha=0.05, mode="dtaci", dtaci_gammas=(1.5,))
    ).fit_initial(cal)
    c_clamp.update_with_receipt(10.0)
    assert c_clamp._dtaci_alphas[0] == pytest.approx(-1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. fs-jo23 Part B: BatchMVP method="higher" Order-Statistic Quantiles
# ---------------------------------------------------------------------------


def test_fs_jo23_part_b_batch_mvp_higher_quantile_and_downward_shift_cpu() -> None:
    """Verify BatchMVP uses method='higher', lifts worst-group coverage with <=2.5% width overhead, and keeps downward marginal_shift_."""
    # 1. Direct order-statistic check on discrete residuals where 'linear' < 'higher'.
    # 20 samples in hard group, alpha=0.05 -> q_level_target=0.95.
    # For sorted residuals [0..0 (18), 0.10, 1.00]:
    #   linear(0.95) = 0.10 + 0.05 * 0.90 = 0.145
    #   higher(0.95) = 1.00 (index ceil(0.95 * 19) = 19)
    res_example = np.array([0.0] * 18 + [0.10, 1.00], dtype=np.float64)
    q_lin = float(np.quantile(res_example, 0.95, method="linear"))
    q_hi = float(np.quantile(res_example, 0.95, method="higher"))
    assert q_hi > q_lin + 0.80

    # Verify live BatchMVP matches exact method='higher' patch step (not 'linear').
    y_cal = np.concatenate([np.zeros(80, dtype=np.float64), res_example])
    phi_cal = np.zeros((100, 3), dtype=np.float64)
    phi_cal[:, 0] = 1.0
    phi_cal[:80, 1] = 1.0
    phi_cal[80:, 2] = 1.0
    # Force strong L2 so initial BatchGCP leaves hard group near 0.0 and BatchMVP patches it in round 1.
    router = BatchGroupConformalRouter(
        ["c0", "c1"],
        alpha=0.05,
        mode="batch_mvp",
        score_mode="aps_det",
        l2_reg=10.0,
        min_group_size=10,
        mvp_n_bins=0,
        mvp_max_rounds=1,
        mvp_step_damp=0.30,
        mvp_tol=0.025,
    ).fit_scores(y_cal, phi_cal)
    assert len(router.mvp_patches_) == 1
    g_col, b_idx, step = router.mvp_patches_[0]
    assert g_col == 2 and b_idx == -1
    q_init_hard = np.clip((phi_cal @ router.theta_)[80:], router.bounds_[0], router.bounds_[1])
    res_g = y_cal[80:] - q_init_hard
    expected_hi = float(np.quantile(res_g, 0.95, method="higher"))
    expected_lin = float(np.quantile(res_g, 0.95, method="linear"))
    err_g = 0.95 - float(np.mean(y_cal[80:] <= q_init_hard + 1e-12))
    eff_damp = max(0.30, 0.70) if err_g > 0.10 else 0.30
    assert expected_hi > expected_lin + 0.5
    assert step == pytest.approx(eff_damp * expected_hi, abs=1e-9)

    # 2. 60-trial overlapping-group benchmark comparing live BatchMVP (method='higher')
    # against counterfactual method='linear' on identical fitted BatchGCP theta_.
    rng = np.random.default_rng(7)
    alpha = 0.05
    target = 1.0 - alpha
    n_cal, n_test = 240, 1200
    worst_hi, worst_lin = [], []
    width_hi, width_lin = [], []
    saw_negative_marginal_shift = False

    for _ in range(60):
        def _sample(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            g1 = rng.random(m) < 0.35
            g2 = rng.random(m) < 0.30
            g3 = rng.random(m) < 0.25
            g4 = rng.random(m) < 0.10
            phi = np.column_stack([np.ones(m), g1, g2, g3, g4]).astype(np.float64)
            noise_scale = 1.0 + 1.2 * g1 + 1.2 * g2 + 0.8 * (g1 & g2) + 0.9 * g4
            y = np.abs(rng.normal(0.0, noise_scale))
            return phi, y, g1 & g2

        phi_c, y_c, _ = _sample(n_cal)
        phi_t, y_t, inter_t = _sample(n_test)

        # Live BatchGroupConformalRouter(mode='batch_mvp') with strong overlap reg so MVP patches fire actively.
        r_hi = BatchGroupConformalRouter(
            ["c0", "c1"],
            alpha=alpha,
            mode="batch_mvp",
            score_mode="aps_det",
            l2_reg=0.25,
            min_group_size=10,
        ).fit_scores(y_c, phi_c)
        if r_hi.marginal_shift_ < 0.0:
            saw_negative_marginal_shift = True
        q_te_hi = r_hi.predict_thresholds(phi_t, include_online=False)

        # Counterfactual method='linear' sharing exact same theta_, bounds_, and mvp_bin_edges_.
        assert r_hi.theta_ is not None and r_hi.mvp_bin_edges_ is not None
        s_lo, s_hi = r_hi.bounds_
        tau_fs = min(1.0 - 1e-6, float(math.ceil((n_cal + 1) * target)) / float(n_cal))
        q_work = np.clip(phi_c @ r_hi.theta_, s_lo, s_hi)
        bin_edges = r_hi.mvp_bin_edges_
        min_cnt = max(10, min(18, int(round(0.05 * n_cal))))
        q_level_target = min(1.0 - 1e-6, target)
        patches_lin: list[tuple[int, int, float]] = []
        for _rd in range(r_hi.mvp_max_rounds):
            best_err = r_hi.mvp_tol
            best_patch: tuple[int, int, float] | None = None
            for j in range(1, phi_c.shape[1]):
                mask = phi_c[:, j] > 0.5
                if int(np.sum(mask)) < min_cnt:
                    continue
                cov_g = float(np.mean(y_c[mask] <= q_work[mask] + 1e-12))
                err_g = target - cov_g
                if err_g > best_err:
                    res_g = y_c[mask] - q_work[mask]
                    q_del = float(np.quantile(res_g, q_level_target, method="linear"))
                    eff_damp = max(r_hi.mvp_step_damp, 0.70) if err_g > 0.10 else r_hi.mvp_step_damp
                    step = eff_damp * max(0.0, q_del)
                    if step > 1e-6:
                        q_cand = np.clip(np.where(mask, q_work + step, q_work), s_lo, s_hi)
                        if float(np.max(np.abs(q_cand - q_work))) > 1e-6:
                            best_err = err_g
                            best_patch = (j, -1, step)
            if bin_edges.size > 0:
                bins = np.digitize(q_work, bin_edges)
                for b in range(int(bin_edges.size) + 1):
                    mask = bins == b
                    if int(np.sum(mask)) < min_cnt:
                        continue
                    cov_b = float(np.mean(y_c[mask] <= q_work[mask] + 1e-12))
                    err_b = target - cov_b
                    if err_b > best_err + 0.01:
                        res_b = y_c[mask] - q_work[mask]
                        q_del = float(np.quantile(res_b, q_level_target, method="linear"))
                        step = r_hi.mvp_step_damp * max(0.0, q_del)
                        if step > 1e-6:
                            q_cand = np.clip(np.where(mask, q_work + step, q_work), s_lo, s_hi)
                            if float(np.max(np.abs(q_cand - q_work))) > 1e-6:
                                best_err = err_b
                                best_patch = (-1, b, step)
            if best_patch is None:
                break
            g_c, b_i, dlt = best_patch
            if g_c >= 0:
                q_work = np.clip(np.where(phi_c[:, g_c] > 0.5, q_work + dlt, q_work), s_lo, s_hi)
            else:
                bins = np.digitize(q_work, bin_edges)
                q_work = np.clip(np.where(bins == b_i, q_work + dlt, q_work), s_lo, s_hi)
            patches_lin.append(best_patch)
        cal_cov = float(np.mean(y_c <= q_work + 1e-12))
        m_shift = 0.0
        if cal_cov > tau_fs + 0.008:
            q_res = float(np.quantile(y_c - q_work, tau_fs, method="linear"))
            if q_res < 0.0:
                m_shift = 0.65 * q_res
        elif cal_cov < tau_fs - 0.005:
            q_res = float(np.quantile(y_c - q_work, tau_fs, method="linear"))
            if q_res > 0.0:
                m_shift = 0.65 * q_res
        q_te_lin = np.clip(phi_t @ r_hi.theta_, s_lo, s_hi)
        for g_c, b_i, dlt in patches_lin:
            if g_c >= 0:
                q_te_lin = np.clip(np.where(phi_t[:, g_c] > 0.5, q_te_lin + dlt, q_te_lin), s_lo, s_hi)
            else:
                bins = np.digitize(q_te_lin, bin_edges)
                q_te_lin = np.clip(np.where(bins == b_i, q_te_lin + dlt, q_te_lin), s_lo, s_hi)
        if m_shift != 0.0:
            q_te_lin = np.clip(q_te_lin + m_shift, s_lo, s_hi)

        def _worst(q_vec: np.ndarray) -> float:
            covs = [float(np.mean(y_t[phi_t[:, j] > 0.5] <= q_vec[phi_t[:, j] > 0.5] + 1e-12)) for j in range(1, 5)]
            covs.append(float(np.mean(y_t[inter_t] <= q_vec[inter_t] + 1e-12)))
            return min(covs)

        worst_hi.append(_worst(q_te_hi))
        worst_lin.append(_worst(q_te_lin))
        width_hi.append(float(np.mean(q_te_hi)))
        width_lin.append(float(np.mean(q_te_lin)))

    mean_worst_gain = float(np.mean(worst_hi) - np.mean(worst_lin))
    width_overhead = float((np.mean(width_hi) - np.mean(width_lin)) / np.mean(width_lin))
    assert mean_worst_gain > 0.003, (
        f"Expected method='higher' to improve worst-group coverage, got {100.0 * mean_worst_gain:+.2f} pp"
    )
    assert width_overhead <= 0.025, f"Expected <= 2.5% width overhead, got {100.0 * width_overhead:+.2f}%"
    assert saw_negative_marginal_shift, "Expected downward marginal_shift_ to remain active by default"


# ---------------------------------------------------------------------------
# 3. fs-jo23 Part C: _FastWeightedScoreWindow.push_batch When b_sz > window_size
# ---------------------------------------------------------------------------


def test_fs_jo23_part_c_push_batch_exceeding_window_size_preserves_mass_cpu() -> None:
    """Verify push_batch slices eff_scores before computing w_each so b_sz > window_size preserves exact mass."""
    rng = np.random.default_rng(303)
    win_sz = 256
    rho = 0.99
    cal = rng.uniform(0.0, 0.5, size=100)

    for use_cal in (False, True):
        for b_sz in (1, 16, 128, 256, 512, 1024, 2048):
            scores_b = rng.uniform(0.0, 0.5, size=b_sz).tolist()
            w_batch = _FastWeightedScoreWindow(rho=rho, window_size=win_sz, use_recency=True)
            w_seq = _FastWeightedScoreWindow(rho=rho, window_size=win_sz, use_recency=True)
            if use_cal:
                w_batch.init_from_cal(cal)
                w_seq.init_from_cal(cal)
                # Also pre-populate with 40 online scores to verify eviction parity.
                pre = rng.uniform(0.0, 0.5, size=40).tolist()
                for s in pre:
                    w_batch.push(s)
                    w_seq.push(s)

            w_batch.push_batch(scores_b)
            for s in scores_b:
                w_seq.push(s)

            wt_b = w_batch.total_weight()
            wt_s = w_seq.total_weight()
            assert abs(wt_b - wt_s) < 1e-9, (
                f"use_cal={use_cal} b_sz={b_sz}: batch_W={wt_b:.6f} != seq_W={wt_s:.6f}"
            )

            q05_b = w_batch.quantile(0.05)
            q05_s = w_seq.quantile(0.05)
            if math.isfinite(q05_s):
                assert math.isfinite(q05_b), f"use_cal={use_cal} b_sz={b_sz}: q(0.05) collapsed to {q05_b}!"
                assert abs(q05_b - q05_s) <= 0.05, f"b_sz={b_sz}: q05_b={q05_b:.4f} vs q05_s={q05_s:.4f}"

    # Underflow stress test: rho ** b_sz underflows to 0.0 while eff_n = window_size stays exact.
    # At rho=0.5, W = (1 - 0.5^16) / 0.5 ~= 2.0, so alpha=0.40 gives budget = 0.4*(2+1)-1 = 0.2 > 0.
    w_under = _FastWeightedScoreWindow(rho=0.5, window_size=16, use_recency=True)
    w_under.init_from_cal(np.linspace(0.0, 1.0, 32))
    w_under.push_batch([0.25] * 2000)
    expected_w = (1.0 - (0.5 ** 16)) / (1.0 - 0.5)
    assert w_under.total_weight() == pytest.approx(expected_w, abs=1e-12)
    assert w_under.quantile(0.40) == pytest.approx(0.25, abs=1e-12)

    # End-to-end OnlineConformalController bulk feedback B > window_size stays finite.
    for mode in ("weighted_crc", "conformal_pid", "dtaci"):
        ctrl = OnlineConformalController(
            OnlineConformalConfig(alpha=0.05, mode=mode, rho=0.99, window_size=64)  # type: ignore[arg-type]
        ).fit_initial(np.linspace(0.0, 0.5, 64))
        q_after = ctrl.observe_feedback(rng.uniform(0.0, 0.5, size=256).tolist())
        assert math.isfinite(q_after), f"mode={mode} collapsed to {q_after} after B > window_size update"
        assert ctrl._window.total_weight() == pytest.approx(
            (1.0 - (0.99 ** 64)) / (1.0 - 0.99) + ctrl._window._cal_decay * ctrl._window._cal_base_w * 64.0
            if ctrl._window._cal_active
            else (1.0 - (0.99 ** 64)) / (1.0 - 0.99),
            abs=1e-9,
        )


# ---------------------------------------------------------------------------
# 4. fs-jo23 RIND Hard-Kill Guards (R1, R2, K1b, K2)
# ---------------------------------------------------------------------------


def test_fs_jo23_rind_hard_kills_preserved_cpu() -> None:
    """Guard against implementing rejected RIND changes: R1 tie-flip, R2 unaveraged Hedge, 1/B scaling, inflated pid_t0."""
    # R1 guard: at a_k == 1.0 and beta_t == 1.0 (aps_det zero-score tie), err_k MUST stay 0.0 (NOT flipped to 1.0).
    cfg_r1 = OnlineConformalConfig(alpha=0.10, mode="dtaci", dtaci_gammas=(0.10,))
    ctrl_r1 = OnlineConformalController(cfg_r1).fit_initial(np.zeros(100, dtype=np.float64))
    ctrl_r1._dtaci_alphas = [1.0]
    ctrl_r1.update_with_receipt(0.0)
    assert ctrl_r1._dtaci_alphas[0] == pytest.approx(1.0, abs=1e-12), (
        "R1 hard-kill violated: a_k==1.0 must not flip err_k=1.0 on beta_t==1.0 ties"
    )

    # R2 guard: B > 1 DtACI Hedge weights divide batch loss by b_sz (repeated identical score matches B=1 weights).
    cal = np.linspace(0.0, 1.0, 120)
    cfg_r2 = OnlineConformalConfig(alpha=0.10, mode="dtaci")
    c_b1 = OnlineConformalController(cfg_r2).fit_initial(cal)
    c_b16 = OnlineConformalController(cfg_r2).fit_initial(cal)
    c_b1.update_with_receipt(0.95)
    c_b16.update_batch_with_receipts([0.95] * 16)
    assert c_b16._dtaci_weights == pytest.approx(c_b1._dtaci_weights, abs=1e-12), (
        "R2 hard-kill violated: B > 1 DtACI Hedge loss must remain averaged by / b_sz"
    )

    # K1b guard: B > 1 DtACI step scales by 1 / sqrt(B), NOT 1 / B.
    # For 16 consecutive misses (err_sum_k = 16) on initial a_k = 0.10, gamma = 0.02:
    # delta = gamma * (16 * 0.10 - 16) / sqrt(16) = 0.02 * (-14.4) / 4 = -0.072 -> a_new = 0.028.
    cfg_k1b = OnlineConformalConfig(alpha=0.10, mode="dtaci", dtaci_gammas=(0.02,))
    c_k1b = OnlineConformalController(cfg_k1b).fit_initial(cal)
    c_k1b.update_batch_with_receipts([5.0] * 16)
    expected_inv_sqrt_b = 0.10 + 0.02 * (16.0 * 0.10 - 16.0) / math.sqrt(16.0)
    assert c_k1b._dtaci_alphas[0] == pytest.approx(expected_inv_sqrt_b, abs=1e-12)

    # K2 guard: pid_t0 remains max(40, 2 * B) and is NOT inflated past that bound.
    for b_sz in (16, 32):
        c_pid = OnlineConformalController(OnlineConformalConfig(alpha=0.05, mode="conformal_pid")).fit_initial(cal)
        c_pid.update_batch_with_receipts([0.5] * b_sz)
        assert c_pid.pid_t0 == pytest.approx(float(max(40, 2 * b_sz)), abs=1e-12)


# ---------------------------------------------------------------------------
# 5. fs-ug22: Rare-Group >= +20 pp Lift, 95%-Acc aps_det/raps_det 2x2, d=10 n=80 Guard
# ---------------------------------------------------------------------------


def test_fs_ug22_rare_group_sublinear_reg_lift_cpu() -> None:
    """Verify capped sublinear regularization lifts 5% rare-group worst-group coverage >= +20 pp at n >= 1000."""
    alpha = 0.10
    n_test = 20_000

    for n_cal in (1000, 5000):
        lin_worst, sub_worst = [], []
        lin_q, sub_q = [], []
        router_worst = []

        for seed in range(10):
            rng = np.random.default_rng(1000 * n_cal + seed)

            def _gen(m: int) -> tuple[np.ndarray, np.ndarray]:
                q_id = rng.integers(0, 4, size=m)
                is_rare = rng.random(m) < 0.05
                s = np.clip(rng.beta(1.2, 8.0, size=m) + 0.04 * q_id + 0.35 * is_rare, 0.0, 1.0)
                phi = np.zeros((m, 6), dtype=np.float64)
                phi[:, 0] = 1.0
                for g in range(4):
                    phi[:, 1 + g] = (q_id == g).astype(np.float64)
                phi[:, 5] = is_rare.astype(np.float64)
                return s, phi

            s_cal, phi_cal = _gen(n_cal)
            s_te, phi_te = _gen(n_test)
            tau_fs = min(1.0 - 1e-6, float(math.ceil((n_cal + 1) * (1.0 - alpha))) / float(n_cal))
            s_lo, s_hi = float(np.min(s_cal)), float(np.max(s_cal))

            th_lin = solve_pinball_regression_mm(phi_cal, s_cal, tau_fs, l2_reg=0.07, reg_scaling="linear_n")
            th_sub = solve_pinball_regression_mm(phi_cal, s_cal, tau_fs, l2_reg=0.07)

            q_lin = np.clip(phi_te @ th_lin, s_lo, s_hi)
            q_sub = np.clip(phi_te @ th_sub, s_lo, s_hi)
            cov_lin = (s_te <= q_lin + 1e-12).astype(np.float64)
            cov_sub = (s_te <= q_sub + 1e-12).astype(np.float64)

            lin_worst.append(min(float(np.mean(cov_lin[phi_te[:, j] > 0.5])) for j in range(1, 6)))
            sub_worst.append(min(float(np.mean(cov_sub[phi_te[:, j] > 0.5])) for j in range(1, 6)))
            lin_q.append(float(np.mean(q_lin)))
            sub_q.append(float(np.mean(q_sub)))

            if n_cal == 1000:
                router = BatchGroupConformalRouter(
                    ["c0", "c1"],
                    alpha=alpha,
                    mode="batch_gcp",
                    score_mode="aps_det",
                    l2_reg=0.07,
                ).fit_scores(s_cal, phi_cal)
                q_r = router.predict_thresholds(phi_te, include_online=False)
                cov_r = (s_te <= q_r + 1e-12).astype(np.float64)
                router_worst.append(min(float(np.mean(cov_r[phi_te[:, j] > 0.5])) for j in range(1, 6)))

        lift = float(np.mean(sub_worst) - np.mean(lin_worst))
        assert lift >= 0.20, (
            f"n_cal={n_cal}: expected >= +20 pp worst-group lift, got {100.0 * lift:+.2f} pp "
            f"(linear_n={100.0 * np.mean(lin_worst):.2f}%, sqrt_nj={100.0 * np.mean(sub_worst):.2f}%)"
        )
        assert float(np.mean(sub_q)) <= float(np.mean(lin_q)) * 1.01, (
            f"n_cal={n_cal}: mean threshold inflated ({np.mean(sub_q):.4f} vs {np.mean(lin_q):.4f})"
        )
        if n_cal == 1000:
            router_lift = float(np.mean(router_worst) - np.mean(lin_worst))
            assert router_lift >= 0.20, (
                f"BatchGroupConformalRouter lift={100.0 * router_lift:+.2f} pp < +20 pp"
            )


def _solve_legacy_collapsed_scale(
    phi: np.ndarray,
    scores: np.ndarray,
    tau: float,
    *,
    l2_reg: float = 0.07,
    reg_scaling: str = "linear_n",
) -> np.ndarray:
    """Reference solver reproducing legacy `scale = max(1e-3, q95 - q05)` for 2x2 factorial proof."""
    x = np.asarray(phi, dtype=np.float64)
    y_raw = np.asarray(scores, dtype=np.float64).reshape(-1)
    n, d = x.shape
    q05, q95 = np.quantile(y_raw, [0.05, 0.95])
    scale = max(1e-3, float(q95 - q05))
    y = y_raw / scale
    theta = np.zeros(d, dtype=np.float64)
    theta[0] = float(np.quantile(y, float(tau)))
    if reg_scaling == "sqrt_nj":
        nj = np.maximum(np.sum(x * x, axis=0), 1.0)
        reg_diag = float(l2_reg) * np.minimum(float(n), np.sqrt(200.0 * nj))
    else:
        reg_diag = np.full(d, float(l2_reg) * float(n), dtype=np.float64)
    reg_diag[0] = 1e-8
    reg_mat = np.diag(reg_diag)
    rhs_const = x.T @ np.full(n, float(tau) - 0.5, dtype=np.float64)
    for eps in (5e-2, 1e-2, 2e-3, 4e-4):
        for _ in range(18):
            res = y - x @ theta
            a = 0.5 / np.maximum(np.abs(res), eps)
            xa = x * a[:, None]
            lhs = xa.T @ x + reg_mat
            rhs = xa.T @ y + rhs_const
            theta_new = np.linalg.solve(lhs, rhs)
            delta = float(np.max(np.abs(theta_new - theta)))
            theta = theta_new
            if delta < 1e-6:
                break
    return theta * scale


@pytest.mark.parametrize("score_mode", ["aps_det", "raps_det"])
def test_fs_ug22_high_accuracy_aps_raps_det_2x2_factorial_cpu(score_mode: str) -> None:
    """Verify 2x2 factorial proof on >=95%-accurate aps_det/raps_det: BOTH fixes jointly yield >= +10 pp lift."""
    alpha = 0.10
    shipped_covs: list[float] = []
    rob_only_covs: list[float] = []
    sub_only_covs: list[float] = []
    live_both_covs: list[float] = []
    live_set_sizes: list[float] = []

    for seed in range(10):
        rng = np.random.default_rng(7700 + seed)

        def _gen_probs_y(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            is_hard = rng.random(m) < 0.10
            logits = np.zeros((m, 5), dtype=np.float64)
            y_true = rng.integers(0, 5, size=m)
            for i in range(m):
                if not is_hard[i]:
                    if rng.random() < 0.99:
                        logits[i] = rng.normal(-2.0, 0.3, size=5)
                        logits[i, y_true[i]] = 3.5
                    else:
                        logits[i] = rng.normal(0.0, 0.6, size=5)
                else:
                    if rng.random() < 0.68:
                        logits[i] = rng.normal(-0.4, 0.4, size=5)
                        logits[i, y_true[i]] = 1.6
                    else:
                        logits[i] = rng.normal(0.0, 0.5, size=5)
                        logits[i, (y_true[i] + 1) % 5] = 1.3
                        logits[i, y_true[i]] = 0.5
            ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            return ex / np.sum(ex, axis=1, keepdims=True), y_true, is_hard

        p_cal, y_cal, h_cal = _gen_probs_y(1000)
        p_te, y_te, h_te = _gen_probs_y(10_000)

        s_mat_cal = compute_nonconformity_scores(p_cal, score_mode=score_mode)  # type: ignore[arg-type]
        s_mat_te = compute_nonconformity_scores(p_te, score_mode=score_mode)  # type: ignore[arg-type]
        s_cal = s_mat_cal[np.arange(len(y_cal)), y_cal]
        s_te = s_mat_te[np.arange(len(y_te)), y_te]
        # Confirm q95 - q05 actually collapsed to 0.0 on this >=95%-accurate dataset!
        q05, q95 = np.quantile(s_cal, [0.05, 0.95])
        assert float(q95 - q05) == pytest.approx(0.0, abs=1e-12)

        phi_cal = np.column_stack([np.ones(len(s_cal)), h_cal.astype(np.float64)])
        phi_te = np.column_stack([np.ones(len(s_te)), h_te.astype(np.float64)])
        tau_fs = min(1.0 - 1e-6, float(math.ceil(1001 * (1.0 - alpha))) / 1000.0)
        s_lo, s_hi = float(np.min(s_cal)), float(np.max(s_cal))

        # Cell (0, 0): legacy linear_n + collapsed q95-q05
        th_00 = _solve_legacy_collapsed_scale(phi_cal, s_cal, tau_fs, l2_reg=0.07, reg_scaling="linear_n")
        q_00 = np.clip(phi_te @ th_00, s_lo, s_hi)
        shipped_covs.append(float(np.mean(s_te[h_te] <= q_00[h_te] + 1e-12)))

        # Cell (1, 0): robust scale ONLY + linear_n
        th_10 = solve_pinball_regression_mm(phi_cal, s_cal, tau_fs, l2_reg=0.07, reg_scaling="linear_n")
        q_10 = np.clip(phi_te @ th_10, s_lo, s_hi)
        rob_only_covs.append(float(np.mean(s_te[h_te] <= q_10[h_te] + 1e-12)))

        # Cell (0, 1): sqrt_nj ONLY + collapsed q95-q05
        th_01 = _solve_legacy_collapsed_scale(phi_cal, s_cal, tau_fs, l2_reg=0.07, reg_scaling="sqrt_nj")
        q_01 = np.clip(phi_te @ th_01, s_lo, s_hi)
        sub_only_covs.append(float(np.mean(s_te[h_te] <= q_01[h_te] + 1e-12)))

        # Cell (1, 1): live BatchGroupConformalRouter (BOTH fixes jointly)
        router = BatchGroupConformalRouter(
            [f"c{i}" for i in range(5)],
            alpha=alpha,
            mode="batch_gcp",
            score_mode=score_mode,  # type: ignore[arg-type]
            l2_reg=0.07,
        ).fit_scores(s_cal, phi_cal)
        q_11 = router.predict_thresholds(phi_te, include_online=False)
        live_both_covs.append(float(np.mean(s_te[h_te] <= q_11[h_te] + 1e-12)))
        live_set_sizes.append(float(np.mean(np.sum(s_mat_te <= q_11[:, None] + 1e-12, axis=1))))

    base_cov = float(np.mean(shipped_covs))
    both_cov = float(np.mean(live_both_covs))
    lift = both_cov - base_cov
    assert lift >= 0.10, (
        f"score_mode={score_mode}: expected >= +10 pp hard-group lift, got {100.0 * lift:+.2f} pp "
        f"(shipped={100.0 * base_cov:.2f}%, rob_only={100.0 * np.mean(rob_only_covs):.2f}%, "
        f"sub_only={100.0 * np.mean(sub_only_covs):.2f}%, both={100.0 * both_cov:.2f}%)"
    )
    # Neither single fix alone suffices when q95 - q05 == 0.
    assert float(np.mean(rob_only_covs)) - base_cov < 0.02
    assert float(np.mean(sub_only_covs)) - base_cov < 0.02
    assert float(np.mean(live_set_sizes)) <= 1.10


def test_fs_ug22_null_signal_d10_n80_overfit_guard_and_validation_cpu() -> None:
    """Verify <=3 pp worst-group regression on d=10 pure-noise n=80/120 stress test, plus edge-case scale & validation."""
    alpha = 0.10
    n_test = 20_000

    for n_cal in (80, 120):
        lin_worst, sub_worst = [], []
        for seed in range(15):
            rng = np.random.default_rng(42000 + 100 * n_cal + seed)

            def _gen_null(m: int) -> tuple[np.ndarray, np.ndarray]:
                s = rng.beta(1.2, 8.0, size=m)
                phi = np.zeros((m, 10), dtype=np.float64)
                phi[:, 0] = 1.0
                q = rng.integers(0, 4, size=m)
                for g in range(4):
                    phi[:, 1 + g] = (q == g).astype(np.float64)
                for g, p in enumerate((0.5, 0.35, 0.25, 0.15, 0.10)):
                    phi[:, 5 + g] = (rng.random(m) < p).astype(np.float64)
                return s, phi

            s_cal, phi_cal = _gen_null(n_cal)
            s_te, phi_te = _gen_null(n_test)
            tau_fs = min(1.0 - 1e-6, float(math.ceil((n_cal + 1) * (1.0 - alpha))) / float(n_cal))
            s_lo, s_hi = float(np.min(s_cal)), float(np.max(s_cal))

            th_lin = solve_pinball_regression_mm(phi_cal, s_cal, tau_fs, l2_reg=0.07, reg_scaling="linear_n")
            th_sub = solve_pinball_regression_mm(phi_cal, s_cal, tau_fs, l2_reg=0.07)

            cov_lin = (s_te <= np.clip(phi_te @ th_lin, s_lo, s_hi) + 1e-12).astype(np.float64)
            cov_sub = (s_te <= np.clip(phi_te @ th_sub, s_lo, s_hi) + 1e-12).astype(np.float64)
            lin_worst.append(min(float(np.mean(cov_lin[phi_te[:, j] > 0.5])) for j in range(1, 10)))
            sub_worst.append(min(float(np.mean(cov_sub[phi_te[:, j] > 0.5])) for j in range(1, 10)))

        regression = float(np.mean(lin_worst) - np.mean(sub_worst))
        assert regression <= 0.03, (
            f"n_cal={n_cal}: null-signal regression={100.0 * regression:.2f} pp > 3.0 pp "
            f"(linear_n={100.0 * np.mean(lin_worst):.2f}%, sqrt_nj={100.0 * np.mean(sub_worst):.2f}%)"
        )

    # Edge case 1: 99.5% zeros (even q99 - q01 == 0) still avoids 1e-3 scale collapse via 0.25 * range fallback.
    s_ultra = np.zeros(1000, dtype=np.float64)
    s_ultra[-5:] = 0.80
    phi_ultra = np.column_stack([np.ones(1000), np.concatenate([np.zeros(980), np.ones(20)])])
    th_ultra = solve_pinball_regression_mm(phi_ultra, s_ultra, 0.90, l2_reg=0.07)
    assert np.all(np.isfinite(th_ultra)) and th_ultra[1] > 0.05

    # Edge case 2: single extreme outlier on a normal distribution does not blow up scale.
    rng_o = np.random.default_rng(11)
    s_norm = rng_o.beta(1.2, 8.0, size=200)
    s_out = s_norm.copy()
    s_out[0] = 1000.0
    phi_o = np.column_stack([np.ones(200), (rng_o.random(200) < 0.3).astype(np.float64)])
    th_clean = solve_pinball_regression_mm(phi_o, s_norm, 0.90, l2_reg=0.07)
    th_out = solve_pinball_regression_mm(phi_o, s_out, 0.90, l2_reg=0.07)
    assert np.all(np.isfinite(th_out))
    assert abs(float(th_out[0] - th_clean[0])) < 0.15

    # Edge case 3: parameter validation & zero MLX/scipy imports.
    with pytest.raises(ValueError, match="reg_scaling"):
        solve_pinball_regression_mm(np.ones((5, 1)), np.ones(5), 0.9, reg_scaling="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reg_n_ref"):
        solve_pinball_regression_mm(np.ones((5, 1)), np.ones(5), 0.9, reg_n_ref=0.0)
    with pytest.raises(ValueError, match="reg_n_ref"):
        solve_pinball_regression_mm(np.ones((5, 1)), np.ones(5), 0.9, reg_n_ref=True)  # type: ignore[arg-type]

    # Static AST check: croq.py itself must have zero mlx or scipy imports (safe even when sibling tests load mlx).
    croq_src = Path(croq_mod.__file__).read_text(encoding="utf-8")  # type: ignore[arg-type]
    tree = ast.parse(croq_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (
                    alias.name in ("mlx", "scipy")
                    or alias.name.startswith("mlx.")
                    or alias.name.startswith("scipy.")
                ), f"Unexpected import in croq.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            assert not (
                base in ("mlx", "scipy") or base.startswith("mlx.") or base.startswith("scipy.")
            ), f"Unexpected from-import in croq.py: {base}"
    assert not any(m == "scipy" or m.startswith("scipy.") for m in sys.modules)
