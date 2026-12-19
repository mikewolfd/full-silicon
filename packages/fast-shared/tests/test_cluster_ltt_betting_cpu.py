"""Pure-CPU tests for `fs-7wh6` + `[U1]`: order-invariant cluster betting e-value,
hedged disjoint-`D_design` mixture weighting, and multi-page document grouping in
`fast_shared.conformal_ltt` and `fast_ocr.ocr_cascade_calibration`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from fast_ocr.ocr_cascade_calibration import (
    Ocr3DCalibrationResult,
    Ocr3DGridSpec,
    _evaluate_ocr_3d_grid_clustered,
    calibrate_ocr_3d_split_crc,
    evaluate_ocr_3d_grid,
    select_ocr_3d_calibration_route,
    should_auto_accept_ocr_page,
    should_escalate_ocr_page,
)
from fast_shared.conformal_ltt import (
    DEFAULT_CLUSTER_BETTING_GAMMAS,
    MIN_DESIGN_BETTING_UNIFORM_HEDGE,
    ExactBinomialPValueTable,
    _compute_design_betting_weights_matrix,
    calibrate_cascade_fwer,
    clopper_pearson_upper,
    cluster_betting_e_value,
    cluster_betting_min_clusters_zero_error,
    cluster_betting_p_value,
    cluster_betting_p_value_matrix,
    cluster_betting_ucb,
    compute_design_betting_weights,
    evaluate_cascade_grid,
    exact_binom_cdf,
    pareto_ltt_fst,
    validate_disjoint_clusters,
)


def _sample_beta_binom_cluster_counts(
    rng: np.random.Generator,
    *,
    n_trials: int,
    n_clusters: int,
    pages_per_cluster: int,
    mu: float,
    rho: float,
) -> np.ndarray:
    """Draw integer error counts of shape `(n_clusters, n_trials)` in `{0, ..., m}` with mean `m*mu` and corr `rho`."""
    if rho <= 1e-12:
        return rng.binomial(pages_per_cluster, mu, size=(n_clusters, n_trials)).astype(np.int64)
    if rho >= 1.0 - 1e-9:
        doc_bad = rng.binomial(1, mu, size=(n_clusters, n_trials)).astype(np.int64)
        return doc_bad * int(pages_per_cluster)
    conc = (1.0 - rho) / rho
    a = max(mu * conc, 1e-9)
    b = max((1.0 - mu) * conc, 1e-9)
    p = rng.beta(a, b, size=(n_clusters, n_trials))
    return rng.binomial(pages_per_cluster, p).astype(np.int64)


def _sample_clustered_ocr_pages(
    rng: np.random.Generator,
    *,
    n_docs: int,
    pages_per_doc: int,
    doc_prefix: str = "pdf",
    null_r0: float | None = None,
    rho: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Generate multi-page PDF data with realistic or sharp-null intra-document correlation."""
    n_pages = n_docs * pages_per_doc
    doc_ids = [f"{doc_prefix}_{d}" for d in range(n_docs) for _ in range(pages_per_doc)]
    if null_r0 is not None:
        margin = rng.normal(4.8, 1.3, size=n_pages).clip(0.5, 9.0)
        d_clust = rng.exponential(0.02, size=n_pages).clip(0.0, 0.50)
        t_drift = rng.random(n_pages) < 0.05
        conc = (1.0 - rho) / max(rho, 1e-9)
        p_doc = rng.beta(max(null_r0 * conc, 1e-9), max((1.0 - null_r0) * conc, 1e-9), size=n_docs)
        p_page = np.repeat(p_doc, pages_per_doc)
        page_ok = rng.random(n_pages) >= p_page
        return margin, d_clust, t_drift, page_ok, doc_ids

    # Realistic multi-page PDF corpus: clean documents vs degraded scanned documents
    doc_bad = rng.random(n_docs) < 0.18
    page_bad_prob = np.where(np.repeat(doc_bad, pages_per_doc), 0.72, 0.008)
    is_bad = rng.random(n_pages) < page_bad_prob
    margin = np.where(is_bad, rng.uniform(0.3, 2.3, size=n_pages), rng.normal(5.0, 1.0, size=n_pages).clip(1.2, 9.0))
    d_clust = np.where(is_bad, rng.uniform(0.08, 0.45, size=n_pages), rng.exponential(0.012, size=n_pages).clip(0.0, 0.14))
    t_drift = np.where(is_bad, rng.random(n_pages) < 0.65, rng.random(n_pages) < 0.01)
    return margin, d_clust, t_drift, ~is_bad, doc_ids


def _sample_clustered_cascade(
    rng: np.random.Generator,
    *,
    n_clusters: int,
    items_per_cluster: int,
    prefix: str = "doc",
    null_r0: float | None = None,
    rho: float = 0.90,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    list[str],
]:
    """Generate 3-stage cascade data grouped into correlated clusters."""
    n = n_clusters * items_per_cluster
    cids = [f"{prefix}_{d}" for d in range(n_clusters) for _ in range(items_per_cluster)]
    s1 = rng.uniform(0.25, 0.98, size=n)
    s2 = rng.uniform(0.25, 0.98, size=n)
    s3 = rng.uniform(0.25, 0.98, size=n)
    if null_r0 is not None:
        conc = (1.0 - rho) / max(rho, 1e-9)
        p_doc = rng.beta(max(null_r0 * conc, 1e-9), max((1.0 - null_r0) * conc, 1e-9), size=n_clusters)
        p_item = np.repeat(p_doc, items_per_cluster)
        # Same latent failure indicator across stages -> sharp null everywhere regardless of thresholds
        bad = rng.random(n) < p_item
        ok = ~bad
        return (s1, s2, s3), (ok.copy(), ok.copy(), ok.copy()), cids

    doc_hard = np.repeat(rng.random(n_clusters) < 0.20, items_per_cluster)
    s1 = np.where(doc_hard, rng.uniform(0.15, 0.62, size=n), rng.uniform(0.55, 0.99, size=n))
    s2 = np.where(doc_hard, rng.uniform(0.20, 0.72, size=n), rng.uniform(0.60, 0.99, size=n))
    s3 = np.where(doc_hard, rng.uniform(0.25, 0.85, size=n), rng.uniform(0.65, 0.99, size=n))
    ok1 = rng.random(n) >= np.where(s1 >= 0.75, 0.008, 0.24)
    ok2 = rng.random(n) >= np.where(s2 >= 0.72, 0.010, 0.20)
    ok3 = rng.random(n) >= np.where(s3 >= 0.70, 0.012, 0.18)
    return (s1, s2, s3), (ok1, ok2, ok3), cids


def test_2000_trial_mc_fwer_across_rho_and_iid_collapse() -> None:
    """2,000-trial MC across rho in [0, 0.99]: cluster betting holds FWER <= 0.05 while i.i.d. binomial collapses."""
    rng = np.random.default_rng(2026121701)
    n_trials = 2000
    alpha = 0.05
    m_pages = 10
    rhos = (0.0, 0.2, 0.5, 0.8, 0.99)

    max_bet_fwer = 0.0
    max_iid_fwer = 0.0

    for d_cnt, r0 in ((50, 0.10), (60, 0.10), (80, 0.05), (100, 0.05)):
        # Non-vacuity guard: zero-error p-value MUST be <= alpha so every cell can genuinely reject!
        min_possible_p = cluster_betting_p_value([0.0] * d_cnt, r0)
        assert min_possible_p <= alpha, (
            f"Vacuous sharp-null cell D={d_cnt}, r0={r0}: min_possible_p={min_possible_p:.5f} > {alpha}"
        )
        binom_tbl = ExactBinomialPValueTable(d_cnt * m_pages, r0)
        acc_dm = np.full((d_cnt, n_trials), m_pages, dtype=np.int64)
        n_pages_vec = np.full(n_trials, d_cnt * m_pages, dtype=np.int64)
        for rho in rhos:
            err_dm = _sample_beta_binom_cluster_counts(
                rng,
                n_trials=n_trials,
                n_clusters=d_cnt,
                pages_per_cluster=m_pages,
                mu=r0,
                rho=rho,
            )
            p_bet = cluster_betting_p_value_matrix(err_dm, acc_dm, r0)
            p_iid = binom_tbl.pvalue_vec(np.sum(err_dm, axis=0), n_pages_vec)

            fwer_bet = float(np.mean(p_bet <= alpha))
            fwer_iid = float(np.mean(p_iid <= alpha))
            max_bet_fwer = max(max_bet_fwer, fwer_bet)
            max_iid_fwer = max(max_iid_fwer, fwer_iid)

            assert fwer_bet <= alpha, (
                f"Cluster betting FWER violation at D={d_cnt}, r0={r0}, rho={rho}: {fwer_bet:.4f} > {alpha}"
            )
            if rho >= 0.8:
                # Demonstrate the live i.i.d. binomial FWER collapse under intra-cluster correlation
                assert fwer_iid >= 0.20, f"Expected severe i.i.d. binomial collapse at rho={rho}, got {fwer_iid:.4f}"

    assert max_bet_fwer <= 0.05
    assert max_iid_fwer >= 0.25

    # Scalar vs matrix parity check on a sample column
    sample_losses = [float(x) / float(m_pages) for x in err_dm[:, 0].tolist()]
    p_scalar = cluster_betting_p_value(sample_losses, 0.05)
    assert abs(p_scalar - float(p_bet[0])) < 1e-14

    # Degenerate point-mass null L_d == r0 identically must never reject
    assert cluster_betting_p_value([0.10] * 50, 0.10) == 1.0

    # Non-trivial power under the alternative (D=50, r0=0.10, mu=0.02)
    acc_50 = np.full((50, n_trials), m_pages, dtype=np.int64)
    err_alt_0 = _sample_beta_binom_cluster_counts(
        rng, n_trials=n_trials, n_clusters=50, pages_per_cluster=m_pages, mu=0.02, rho=0.0
    )
    err_alt_99 = _sample_beta_binom_cluster_counts(
        rng, n_trials=n_trials, n_clusters=50, pages_per_cluster=m_pages, mu=0.02, rho=0.99
    )
    power_0 = float(np.mean(cluster_betting_p_value_matrix(err_alt_0, acc_50, 0.10) <= alpha))
    power_99 = float(np.mean(cluster_betting_p_value_matrix(err_alt_99, acc_50, 0.10) <= alpha))
    assert power_0 >= 0.78, f"Expected >= 78% power at D=50, rho=0, got {power_0:.4f}"
    assert power_99 >= 0.35, f"Expected >= 35% power at D=50, rho=0.99, got {power_99:.4f}"


def test_u1_design_weighted_betting_power_lift_and_null_safety() -> None:
    """[U1]: Disjoint `D_design` hedged weights lift power on rho <= 0.5 while holding FWER <= 0.05 across all rho."""
    rng = np.random.default_rng(2026121702)
    n_trials = 2000
    alpha = 0.05
    m_pages = 10

    # 1. Scalar vs matrix parity + simplex & hedge-floor invariants
    err_d = _sample_beta_binom_cluster_counts(
        rng, n_trials=8, n_clusters=40, pages_per_cluster=m_pages, mu=0.02, rho=0.2
    )
    acc_d = np.full_like(err_d, m_pages)
    w_mat = _compute_design_betting_weights_matrix(err_d, acc_d, 0.10)
    assert w_mat.shape == (len(DEFAULT_CLUSTER_BETTING_GAMMAS), 8)
    hedge_min = MIN_DESIGN_BETTING_UNIFORM_HEDGE / float(len(DEFAULT_CLUSTER_BETTING_GAMMAS))
    for col in range(8):
        losses_col = (err_d[:, col] / float(m_pages)).tolist()
        w_sc = compute_design_betting_weights(losses_col, 0.10)
        assert abs(math.fsum(w_sc) - 1.0) < 1e-12
        assert min(w_sc) >= hedge_min - 1e-12
        assert float(np.max(np.abs(np.asarray(w_sc) - w_mat[:, col]))) < 1e-13

    # Fallbacks: None, empty, or 1 cluster -> exact uniform 1/G
    unif_expected = tuple(1.0 / float(len(DEFAULT_CLUSTER_BETTING_GAMMAS)) for _ in DEFAULT_CLUSTER_BETTING_GAMMAS)
    assert compute_design_betting_weights(None, 0.10) == unif_expected
    assert compute_design_betting_weights([], 0.10) == unif_expected
    assert compute_design_betting_weights([0.0], 0.10) == unif_expected

    # 2. 2,000-trial non-vacuous sharp null across (50, 0.10), (80, 0.05), (100, 0.05) and rho in {0.0, 0.5, 0.8, 0.99}
    for d_cnt, r0 in ((50, 0.10), (80, 0.05), (100, 0.05)):
        min_p_unif = cluster_betting_p_value([0.0] * d_cnt, r0)
        w_zero = compute_design_betting_weights([0.0] * d_cnt, r0)
        min_p_u1 = cluster_betting_p_value([0.0] * d_cnt, r0, weights=w_zero)
        assert min_p_unif <= alpha and min_p_u1 <= alpha, (
            f"Vacuous [U1] sharp-null cell D={d_cnt}, r0={r0}: min_p_unif={min_p_unif:.5f}, min_p_u1={min_p_u1:.5f}"
        )
        acc_dm = np.full((d_cnt, n_trials), m_pages, dtype=np.int64)
        for rho in (0.0, 0.5, 0.8, 0.99):
            err_des = _sample_beta_binom_cluster_counts(
                rng, n_trials=n_trials, n_clusters=d_cnt, pages_per_cluster=m_pages, mu=r0, rho=rho
            )
            err_cal = _sample_beta_binom_cluster_counts(
                rng, n_trials=n_trials, n_clusters=d_cnt, pages_per_cluster=m_pages, mu=r0, rho=rho
            )
            w_des = _compute_design_betting_weights_matrix(err_des, acc_dm, r0)
            p_dmix = cluster_betting_p_value_matrix(err_cal, acc_dm, r0, weights=w_des)
            fwer = float(np.mean(p_dmix <= alpha))
            assert fwer <= alpha, f"[U1] sharp-null FWER breach at D={d_cnt}, r0={r0}, rho={rho}: {fwer:.4f}"

    # Degenerate point-mass null
    w_deg = compute_design_betting_weights([0.10] * 50, 0.10)
    assert cluster_betting_p_value([0.10] * 50, 0.10, weights=w_deg) == 1.0

    # 3. 2,000-trial power lift vs uniform & rho=0.99 non-regression KILL gate (<= 1.0 pp drop)
    for d_cnt, r0, mu, min_lift_rho0, min_lift_rho05 in (
        (50, 0.10, 0.02, 0.05, 0.03),
        (100, 0.05, 0.01, 0.08, 0.03),
    ):
        acc_dm = np.full((d_cnt, n_trials), m_pages, dtype=np.int64)
        for rho in (0.0, 0.5, 0.8, 0.99):
            err_des = _sample_beta_binom_cluster_counts(
                rng, n_trials=n_trials, n_clusters=d_cnt, pages_per_cluster=m_pages, mu=mu, rho=rho
            )
            err_cal = _sample_beta_binom_cluster_counts(
                rng, n_trials=n_trials, n_clusters=d_cnt, pages_per_cluster=m_pages, mu=mu, rho=rho
            )
            w_des = _compute_design_betting_weights_matrix(err_des, acc_dm, r0)
            pow_unif = float(np.mean(cluster_betting_p_value_matrix(err_cal, acc_dm, r0) <= alpha))
            pow_dmix = float(np.mean(cluster_betting_p_value_matrix(err_cal, acc_dm, r0, weights=w_des) <= alpha))
            if rho == 0.0:
                assert (pow_dmix - pow_unif) >= min_lift_rho0, (
                    f"Expected >= +{min_lift_rho0*100:.1f} pp lift at D={d_cnt}, rho=0: "
                    f"dmix={pow_dmix:.4f} vs unif={pow_unif:.4f}"
                )
            elif rho == 0.5:
                assert (pow_dmix - pow_unif) >= min_lift_rho05, (
                    f"Expected >= +{min_lift_rho05*100:.1f} pp lift at D={d_cnt}, rho=0.5: "
                    f"dmix={pow_dmix:.4f} vs unif={pow_unif:.4f}"
                )
            elif rho == 0.99:
                # Explicit [U1] KILL gate: rho=0.99 must not drop > 1.0 pp vs uniform
                assert (pow_unif - pow_dmix) <= 0.010, (
                    f"[U1] rho=0.99 regression exceeded 1.0 pp: dmix={pow_dmix:.4f} vs unif={pow_unif:.4f}"
                )


def test_exact_zero_shuffle_diff_permutation_invariance() -> None:
    """Exact 0.0 float64 difference across 10 random cluster & page permutations on all APIs."""
    rng = np.random.default_rng(2026121703)
    losses = rng.uniform(0.0, 0.25, size=60).tolist()
    des_losses = rng.uniform(0.0, 0.20, size=35).tolist()
    des_w = compute_design_betting_weights(des_losses, 0.15)

    p_ref = cluster_betting_p_value(losses, 0.15)
    p_ref_w = cluster_betting_p_value(losses, 0.15, weights=des_w)
    e_ref = cluster_betting_e_value(losses, 0.15)
    ucb_ref = cluster_betting_ucb(losses, 0.05)

    # Page-level aggregation invariance
    page_losses = rng.uniform(0.0, 0.30, size=180).tolist()
    page_cids = [f"doc_{i // 6}" for i in range(180)]
    p_page_ref = cluster_betting_p_value(page_losses, 0.18, cluster_ids=page_cids)
    w_page_ref = compute_design_betting_weights(
        page_losses, 0.18, design_cluster_ids=page_cids, cal_cluster_ids=["cal_other"]
    )

    # Matrix invariance
    err_mat = rng.integers(0, 4, size=(45, 12))
    acc_mat = rng.integers(4, 11, size=(45, 12))
    acc_mat[0, 3] = 0
    err_mat[0, 3] = 0
    m_ref = cluster_betting_p_value_matrix(err_mat, acc_mat, 0.25)

    for _ in range(10):
        p_idx = rng.permutation(len(losses))
        shuf = [losses[int(i)] for i in p_idx]
        assert abs(cluster_betting_p_value(shuf, 0.15) - p_ref) == 0.0
        assert abs(cluster_betting_p_value(shuf, 0.15, weights=des_w) - p_ref_w) == 0.0
        assert abs(cluster_betting_e_value(shuf, 0.15) - e_ref) == 0.0
        assert abs(cluster_betting_ucb(shuf, 0.05) - ucb_ref) == 0.0

        d_idx = rng.permutation(len(des_losses))
        assert compute_design_betting_weights([des_losses[int(i)] for i in d_idx], 0.15) == des_w

        pg_idx = rng.permutation(len(page_losses))
        shuf_pl = [page_losses[int(i)] for i in pg_idx]
        shuf_pc = [page_cids[int(i)] for i in pg_idx]
        assert abs(cluster_betting_p_value(shuf_pl, 0.18, cluster_ids=shuf_pc) - p_page_ref) == 0.0
        assert compute_design_betting_weights(
            shuf_pl, 0.18, design_cluster_ids=shuf_pc, cal_cluster_ids=["cal_other"]
        ) == w_page_ref

        r_idx = rng.permutation(err_mat.shape[0])
        m_shuf = cluster_betting_p_value_matrix(err_mat[r_idx], acc_mat[r_idx], 0.25)
        assert float(np.max(np.abs(m_shuf - m_ref))) == 0.0

    # End-to-end cascade & OCR permutation invariance (both uniform and [U1] design-weighted, non-vacuous certified!)
    sc, ok, cids = _sample_clustered_cascade(rng, n_clusters=96, items_per_cluster=5)
    grids = (np.array([0.65, 0.78, 0.86]), np.array([0.65, 0.78]), np.array([0.65, 0.80]))
    ref_cas_u = calibrate_cascade_fwer(sc, ok, grids, r_e2e=0.10, alpha=0.05, cal_cluster_ids=cids, split_seed=77)
    ref_cas_w = calibrate_cascade_fwer(
        sc, ok, grids, r_e2e=0.10, alpha=0.05, cal_cluster_ids=cids, use_design_betting_weights=True, split_seed=77
    )
    assert ref_cas_u.certified is True and ref_cas_u.thresholds is not None and ref_cas_u.error_ucb is not None
    assert ref_cas_w.certified is True and ref_cas_w.thresholds is not None and ref_cas_w.error_ucb is not None

    m_ocr, d_ocr, dr_ocr, ok_ocr, doc_ids = _sample_clustered_ocr_pages(rng, n_docs=80, pages_per_doc=5)
    spec_small = Ocr3DGridSpec(
        margin_grid=(2.0, 2.8, 3.6), d_clust_grid=(0.08, 0.15), use_table_drift_grid=(True, False)
    )
    ref_ocr_u = calibrate_ocr_3d_split_crc(
        m_ocr, d_ocr, dr_ocr, ok_ocr, r_target=0.10, alpha=0.05, grid_spec=spec_small, cal_doc_ids=doc_ids, split_seed=91
    )
    ref_ocr_w = calibrate_ocr_3d_split_crc(
        m_ocr,
        d_ocr,
        dr_ocr,
        ok_ocr,
        r_target=0.10,
        alpha=0.05,
        grid_spec=spec_small,
        cal_doc_ids=doc_ids,
        use_design_betting_weights=True,
        split_seed=91,
    )
    assert ref_ocr_u.certified is True and ref_ocr_u.thresholds is not None and ref_ocr_u.cal_error_ucb is not None
    assert ref_ocr_w.certified is True and ref_ocr_w.thresholds is not None and ref_ocr_w.cal_error_ucb is not None

    for _ in range(5):
        p_c = rng.permutation(len(cids))
        sc_p = tuple(a[p_c] for a in sc)
        ok_p = tuple(a[p_c] for a in ok)
        cids_p = [cids[int(i)] for i in p_c]
        got_u = calibrate_cascade_fwer(sc_p, ok_p, grids, r_e2e=0.10, alpha=0.05, cal_cluster_ids=cids_p, split_seed=77)
        got_w = calibrate_cascade_fwer(
            sc_p, ok_p, grids, r_e2e=0.10, alpha=0.05, cal_cluster_ids=cids_p, use_design_betting_weights=True, split_seed=77
        )
        assert got_u.certified == ref_cas_u.certified
        assert got_u.thresholds == ref_cas_u.thresholds
        assert got_u.error_ucb == ref_cas_u.error_ucb
        assert got_w.certified == ref_cas_w.certified
        assert got_w.thresholds == ref_cas_w.thresholds
        assert got_w.error_ucb == ref_cas_w.error_ucb

        p_o = rng.permutation(len(doc_ids))
        docs_p = [doc_ids[int(i)] for i in p_o]
        got_ou = calibrate_ocr_3d_split_crc(
            m_ocr[p_o], d_ocr[p_o], dr_ocr[p_o], ok_ocr[p_o],
            r_target=0.10, alpha=0.05, grid_spec=spec_small, cal_doc_ids=docs_p, split_seed=91,
        )
        got_ow = calibrate_ocr_3d_split_crc(
            m_ocr[p_o], d_ocr[p_o], dr_ocr[p_o], ok_ocr[p_o],
            r_target=0.10, alpha=0.05, grid_spec=spec_small, cal_doc_ids=docs_p,
            use_design_betting_weights=True, split_seed=91,
        )
        assert got_ou == ref_ocr_u
        assert got_ow == ref_ocr_w


def test_log_space_numerical_stability_d10000() -> None:
    """Log-space stability at D=10,000 clusters: zero overflow/underflow/NaN/warnings and matrix/scalar parity."""
    d_big = 10_000
    rng = np.random.default_rng(2026121704)
    scenarios: dict[str, list[float]] = {
        "all_zero": [0.0] * d_big,
        "all_one": [1.0] * d_big,
        "near_one": [1.0 - 1e-12] * d_big,
        "near_zero": [1e-12] * d_big,
        "alt_0_09": rng.binomial(10, 0.09, size=d_big).astype(np.float64).__truediv__(10.0).tolist(),
        "null_0_10": rng.binomial(10, 0.10, size=d_big).astype(np.float64).__truediv__(10.0).tolist(),
    }
    cols_err = np.column_stack([np.asarray(v, dtype=np.float64) for v in scenarios.values()])
    cols_acc = np.ones_like(cols_err)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for r0 in (0.10, 0.50):
            p_mat = cluster_betting_p_value_matrix(cols_err, cols_acc, r0)
            for j, (name, losses) in enumerate(scenarios.items()):
                pv = cluster_betting_p_value(losses, r0)
                ev = cluster_betting_e_value(losses, r0)
                assert math.isfinite(pv) and 0.0 <= pv <= 1.0, f"Bad p-value for {name} @ r0={r0}: {pv}"
                assert (math.isfinite(ev) and ev >= 0.0) or math.isinf(ev), f"Bad e-value for {name}: {ev}"
                assert abs(pv - float(p_mat[j])) < 1e-12, f"Matrix/scalar drift at D=10k {name}: {pv} vs {p_mat[j]}"
                if name in ("all_zero", "near_zero"):
                    assert pv == 0.0 and math.isinf(ev)
                if name in ("all_one", "near_one"):
                    assert pv == 1.0
                if name == "alt_0_09" and r0 == 0.10:
                    assert pv < 1e-6

            # [U1] weights also numerically clean at D=10,000 and under huge tempering
            w_big = compute_design_betting_weights(scenarios["alt_0_09"], r0)
            assert all(math.isfinite(w) and w > 0.0 for w in w_big)
            assert abs(math.fsum(w_big) - 1.0) < 1e-12
            w_huge_temp = compute_design_betting_weights(scenarios["alt_0_09"][:100], r0, tempering=1e300)
            assert all(math.isfinite(w) and w > 0.0 for w in w_huge_temp)
            assert abs(math.fsum(w_huge_temp) - 1.0) < 1e-12
            w_mat_huge = _compute_design_betting_weights_matrix(
                cols_err[:100, :], cols_acc[:100, :], r0, tempering=1e300
            )
            assert bool(np.all(np.isfinite(w_mat_huge)))
            assert float(np.max(np.abs(np.sum(w_mat_huge, axis=0) - 1.0))) < 1e-12

        # Exact boundary r0 in {0.0, 1.0}, including degenerate gammas=(0.0,)
        assert cluster_betting_p_value([0.0, 0.0], 0.0) == 1.0
        assert cluster_betting_p_value([0.2, 0.3], 0.0) == 1.0
        assert cluster_betting_e_value([0.2, 0.3], 0.0) <= 1.0
        assert cluster_betting_p_value([0.5, 1.0], 1.0) == 0.0
        assert cluster_betting_p_value([1.0, 1.0], 1.0) == 1.0
        assert cluster_betting_p_value([0.5, 1.0], 1.0, gammas=(0.0,)) == 1.0
        assert float(cluster_betting_p_value_matrix(np.array([[0.5], [1.0]]), np.ones((2, 1)), 1.0, gammas=(0.0,))[0]) == 1.0

    assert not caught, f"Unexpected warnings at D=10,000: {[str(w.message) for w in caught]}"


def test_fail_closed_validation_and_cluster_disjointness() -> None:
    """Fail-closed ValueError checks across betting primitives, [U1] hedge/overlap, FST, cascade, and OCR."""
    # 1. Empty, NaN, Inf, bool, out-of-range, wrong dim, string
    for bad_losses in (
        [],
        [0.1, float("nan")],
        [0.1, float("inf")],
        [0.1, float("-inf")],
        [-1e-9, 0.2],
        [0.2, 1.0 + 1e-9],
        [True, 0.2],
        np.array([True, False], dtype=bool),
        "0.1",
        np.zeros((2, 2), dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            cluster_betting_p_value(bad_losses, 0.10)
        with pytest.raises(ValueError):
            cluster_betting_e_value(bad_losses, 0.10)
        with pytest.raises(ValueError):
            cluster_betting_ucb(bad_losses, 0.05)

    # Bad losses still rejected even at boundary r0 = 0.0 or r0 = 1.0
    with pytest.raises(ValueError):
        cluster_betting_p_value([float("nan")], 0.0)
    with pytest.raises(ValueError):
        cluster_betting_p_value([1.5], 1.0)

    # 2. Invalid r0, alpha, gammas, weights (negative, non-summing, wrong length, NaN, bool)
    for bad_r0 in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            cluster_betting_p_value([0.05, 0.10], bad_r0)
    for bad_alpha in (0.0, 1.0, -0.05, float("nan"), True):
        with pytest.raises(ValueError):
            cluster_betting_ucb([0.05, 0.10], bad_alpha)
    for bad_gammas in ([], [-0.1, 0.5], [0.5, 1.1], [float("nan")], "0.5", np.ones((2, 2))):
        with pytest.raises(ValueError):
            cluster_betting_p_value([0.05, 0.10], 0.10, gammas=bad_gammas)
    for bad_weights in (
        [-0.1, 1.1],
        [0.5, 0.2],       # sum != 1.0
        [0.6, 0.6],       # sum != 1.0
        [0.0, 0.0],       # sum == 0
        [1.0],            # length mismatch
        [float("nan"), 1.0],
        [True, False],
    ):
        with pytest.raises(ValueError):
            cluster_betting_p_value([0.05, 0.10], 0.10, gammas=(0.2, 0.8), weights=bad_weights)

    # cluster_ids length mismatch / None / NaN / unhashable
    with pytest.raises(ValueError):
        cluster_betting_p_value([0.1, 0.2], 0.2, cluster_ids=["a"])
    with pytest.raises(ValueError):
        cluster_betting_p_value([0.1, 0.2], 0.2, cluster_ids=["a", None])
    with pytest.raises(ValueError):
        cluster_betting_p_value([0.1, 0.2], 0.2, cluster_ids=["a", float("nan")])
    with pytest.raises(ValueError):
        cluster_betting_p_value([0.1, 0.2], 0.2, cluster_ids=["a", ["unhashable"]])

    # 3. [U1] compute_design_betting_weights: mandatory >= 0.10 uniform hedge floor + D_design ∩ D_cal overlap
    for bad_hedge in (0.0, 0.05, 0.0999, -0.1, 1.01, float("nan"), True):
        with pytest.raises(ValueError, match="uniform_hedge"):
            compute_design_betting_weights([0.01, 0.02, 0.03], 0.10, uniform_hedge=bad_hedge)
    for bad_temp in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="tempering"):
            compute_design_betting_weights([0.01, 0.02], 0.10, tempering=bad_temp)
    with pytest.raises(ValueError, match="cluster-disjoint"):
        compute_design_betting_weights(
            [0.01, 0.02], 0.10, design_cluster_ids=["d1", "shared"], cal_cluster_ids=["shared", "c1"]
        )
    with pytest.raises(ValueError, match="together"):
        compute_design_betting_weights([0.01, 0.02], 0.10, design_cluster_ids=["d1", "d2"])
    with pytest.raises(ValueError, match="length"):
        compute_design_betting_weights(
            [0.01, 0.02, 0.03], 0.10, design_cluster_ids=["d1", "d2"], cal_cluster_ids=["c1", "c2"]
        )
    with pytest.raises(ValueError):
        compute_design_betting_weights([float("nan")], 0.10)

    # 4. pareto_ltt_fst cluster overlap, one-sided, and both dev_cluster_ids & design_cluster_ids
    dp = np.array([0.01, 0.05, 0.20])
    du = np.array([0.4, 0.7, 0.9])
    cp = np.array([0.02, 0.04, 0.30])
    cu = np.array([0.42, 0.71, 0.88])
    with pytest.raises(ValueError, match="cluster-disjoint"):
        pareto_ltt_fst(dp, du, cp, cu, dev_cluster_ids=["d0", "shared"], cal_cluster_ids=["shared", "c1"])
    with pytest.raises(ValueError, match="cluster-disjoint"):
        pareto_ltt_fst(dp, du, cp, cu, design_cluster_ids=["d0", "shared"], cal_cluster_ids=["shared", "c1"])
    with pytest.raises(ValueError, match="together"):
        pareto_ltt_fst(dp, du, cp, cu, cal_cluster_ids=["c0", "c1"])
    with pytest.raises(ValueError, match="only one"):
        pareto_ltt_fst(
            dp, du, cp, cu, dev_cluster_ids=["d0"], design_cluster_ids=["d0"], cal_cluster_ids=["c0"]
        )

    # Boolean matrix inputs strictly rejected in vectorized helpers (matches scalar strictness)
    bool_mat = np.array([[True, False], [False, True]], dtype=bool)
    one_mat = np.ones((2, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="boolean"):
        cluster_betting_p_value_matrix(bool_mat, one_mat, 0.10)
    with pytest.raises(ValueError, match="boolean"):
        cluster_betting_p_value_matrix(one_mat, bool_mat, 0.10)
    with pytest.raises(ValueError, match="boolean"):
        _compute_design_betting_weights_matrix(bool_mat, one_mat, 0.10)
    with pytest.raises(ValueError, match="boolean"):
        _compute_design_betting_weights_matrix(one_mat, bool_mat, 0.10)

    # 5. calibrate_cascade_fwer & calibrate_ocr_3d_split_crc fail-closed checks
    rng = np.random.default_rng(2026121705)
    sc_d, ok_d, cid_d = _sample_clustered_cascade(rng, n_clusters=8, items_per_cluster=4, prefix="dev")
    sc_c, ok_c, cid_c = _sample_clustered_cascade(rng, n_clusters=10, items_per_cluster=4, prefix="cal")
    grids = (np.array([0.5, 0.8]), np.array([0.5, 0.8]), np.array([0.5, 0.8]))
    cid_c_overlap = [cid_d[0]] + cid_c[1:]
    with pytest.raises(ValueError, match="sum to 1.0"):
        calibrate_cascade_fwer(
            sc_c, ok_c, grids, cal_cluster_ids=cid_c, betting_weights=[0.5] * len(DEFAULT_CLUSTER_BETTING_GAMMAS)
        )
    with pytest.raises(ValueError, match="cluster-disjoint"):
        calibrate_cascade_fwer(
            sc_c, ok_c, grids,
            dev_proxy_scores=sc_d, dev_proxy_correct=ok_d,
            dev_cluster_ids=cid_d, cal_cluster_ids=cid_c_overlap,
        )
    with pytest.raises(ValueError, match="together"):
        calibrate_cascade_fwer(
            sc_c, ok_c, grids,
            dev_proxy_scores=sc_d, dev_proxy_correct=ok_d,
            cal_cluster_ids=cid_c,
        )
    with pytest.raises(ValueError, match="at least 2 distinct clusters"):
        calibrate_cascade_fwer(sc_c, ok_c, grids, cal_cluster_ids=["only_one"] * len(cid_c))
    with pytest.raises(ValueError, match="require cal_cluster_ids"):
        calibrate_cascade_fwer(sc_c, ok_c, grids, use_design_betting_weights=True)
    with pytest.raises(ValueError, match="uniform_hedge"):
        calibrate_cascade_fwer(
            sc_c, ok_c, grids, cal_cluster_ids=cid_c, use_design_betting_weights=True, design_betting_uniform_hedge=0.0
        )

    dm, dd, ddr, dok, d_docs = _sample_clustered_ocr_pages(rng, n_docs=8, pages_per_doc=4, doc_prefix="dpdf")
    cm, cd, cdr, cok, c_docs = _sample_clustered_ocr_pages(rng, n_docs=10, pages_per_doc=4, doc_prefix="cpdf")
    c_docs_overlap = [d_docs[0]] + c_docs[1:]
    with pytest.raises(ValueError, match="sum to 1.0"):
        calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok, cal_doc_ids=c_docs, betting_weights=[0.5] * len(DEFAULT_CLUSTER_BETTING_GAMMAS)
        )
    with pytest.raises(ValueError, match="cluster-disjoint"):
        calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok,
            dev_min_window_margins=dm, dev_d_clust_scores=dd, dev_table_drift_flags=ddr, dev_page_ok=dok,
            dev_doc_ids=d_docs, cal_doc_ids=c_docs_overlap,
        )
    with pytest.raises(ValueError, match="together"):
        calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok,
            dev_min_window_margins=dm, dev_d_clust_scores=dd, dev_table_drift_flags=ddr, dev_page_ok=dok,
            cal_doc_ids=c_docs,
        )
    with pytest.raises(ValueError, match="at least 2 distinct clusters"):
        calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok, cal_doc_ids=["single_pdf"] * len(c_docs), route_method="pareto_ltt_fst"
        )
    with pytest.raises(ValueError, match="require cal_doc_ids"):
        calibrate_ocr_3d_split_crc(cm, cd, cdr, cok, use_design_betting_weights=True)
    with pytest.raises(ValueError, match="validate_disjoint_clusters|cluster-disjoint"):
        validate_disjoint_clusters(["a", "b"], ["b", "c"], context="validate_disjoint_clusters")


def test_end_to_end_cascade_and_ocr_3d_clustered_fwer_and_roundtrip() -> None:
    """End-to-end multi-page PDF OCR & 3-stage cascade clustered FWER control, [U1] wiring, and JSON round-trip."""
    rng = np.random.default_rng(2026121706)
    alpha = 0.05
    n_trials = 300
    se = math.sqrt(alpha * (1.0 - alpha) / float(n_trials))
    fwer_cap = alpha + 2.0 * se

    # 1. End-to-end 3-stage cascade sharp null at rho=0.95 (50 docs x 10 pages)
    cas_grids = (np.array([0.45, 0.70]), np.array([0.45, 0.70]), np.array([0.45, 0.70]))
    fp_cas_shipped = fp_cas_clust = fp_cas_u1 = 0
    for t in range(n_trials):
        sc, ok, cids = _sample_clustered_cascade(rng, n_clusters=50, items_per_cluster=10, null_r0=0.10, rho=0.95)
        r_ship = calibrate_cascade_fwer(sc, ok, cas_grids, r_e2e=0.10, alpha=alpha, split_seed=100 + t)
        r_cl = calibrate_cascade_fwer(
            sc, ok, cas_grids, r_e2e=0.10, alpha=alpha, cal_cluster_ids=cids, split_seed=100 + t
        )
        r_u1 = calibrate_cascade_fwer(
            sc, ok, cas_grids, r_e2e=0.10, alpha=alpha, cal_cluster_ids=cids,
            use_design_betting_weights=True, split_seed=100 + t,
        )
        fp_cas_shipped += int(r_ship.certified)
        fp_cas_clust += int(r_cl.certified)
        fp_cas_u1 += int(r_u1.certified)
    assert (fp_cas_shipped / float(n_trials)) >= 0.15
    assert (fp_cas_clust / float(n_trials)) <= fwer_cap
    assert (fp_cas_u1 / float(n_trials)) <= fwer_cap

    # 2. End-to-end multi-page PDF OCR sharp null at rho=0.90 (50 docs x 10 pages)
    ocr_spec = Ocr3DGridSpec(
        margin_grid=(2.5, 3.5, 4.5), d_clust_grid=(0.08, 0.15, 0.30), use_table_drift_grid=(True, False)
    )
    fp_ocr_shipped = fp_ocr_clust = fp_ocr_u1 = 0
    for t in range(n_trials):
        cm, cd, cdr, cok, c_docs = _sample_clustered_ocr_pages(
            rng, n_docs=50, pages_per_doc=10, null_r0=0.10, rho=0.90
        )
        r_ship = calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok, r_target=0.10, alpha=alpha, grid_spec=ocr_spec, split_seed=500 + t
        )
        r_cl = calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok, r_target=0.10, alpha=alpha, grid_spec=ocr_spec, cal_doc_ids=c_docs, split_seed=500 + t
        )
        r_u1 = calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok, r_target=0.10, alpha=alpha, grid_spec=ocr_spec,
            cal_doc_ids=c_docs, use_design_betting_weights=True, split_seed=500 + t,
        )
        fp_ocr_shipped += int(r_ship.certified)
        fp_ocr_clust += int(r_cl.certified)
        fp_ocr_u1 += int(r_u1.certified)
    assert (fp_ocr_shipped / float(n_trials)) >= 0.10
    assert (fp_ocr_clust / float(n_trials)) <= fwer_cap
    assert (fp_ocr_u1 / float(n_trials)) <= fwer_cap

    # 3. Verify _evaluate_ocr_3d_grid_clustered matches evaluate_ocr_3d_grid totals bit-for-bit
    dm, dd, ddr, dok, d_docs = _sample_clustered_ocr_pages(rng, n_docs=40, pages_per_doc=6, doc_prefix="devpdf")
    cm, cd, cdr, cok, c_docs = _sample_clustered_ocr_pages(rng, n_docs=80, pages_per_doc=6, doc_prefix="calpdf")
    n_acc_u, n_err_u, cov_u = evaluate_ocr_3d_grid(cm, cd, cdr, cok, ocr_spec)
    n_acc_c, n_err_c, cov_c, c_acc, c_err = _evaluate_ocr_3d_grid_clustered(cm, cd, cdr, cok, c_docs, ocr_spec)
    assert np.array_equal(n_acc_c, n_acc_u)
    assert np.array_equal(n_err_c, n_err_u)
    assert np.array_equal(cov_c, cov_u)
    assert c_acc.shape == (80, ocr_spec.grid_size)
    assert c_err.shape == (80, ocr_spec.grid_size)

    # 4. Realistic multi-page PDF certification, doc-count pre-data routing, RFC 8259 JSON round-trip
    res_ocr_dev = calibrate_ocr_3d_split_crc(
        cm, cd, cdr, cok,
        r_target=0.10, alpha=0.05, grid_spec=ocr_spec,
        dev_min_window_margins=dm, dev_d_clust_scores=dd, dev_table_drift_flags=ddr, dev_page_ok=dok,
        dev_doc_ids=d_docs, cal_doc_ids=c_docs, use_design_betting_weights=True,
    )
    assert res_ocr_dev.certified is True
    assert res_ocr_dev.executed_branch == "pareto_ltt_fst_devproxy_clustered"
    assert res_ocr_dev.n_design_used == 40
    assert res_ocr_dev.n_cal_used == 80
    assert res_ocr_dev.cal_auto_accept_coverage >= 0.70
    assert res_ocr_dev.cal_error_ucb is not None and res_ocr_dev.cal_error_ucb <= 0.10 + 1e-12

    # Pre-data routing uses distinct doc count (80 docs), NOT inflated page count (480 pages)!
    res_ocr_single = calibrate_ocr_3d_split_crc(
        cm, cd, cdr, cok, r_target=0.10, alpha=0.05, grid_spec=Ocr3DGridSpec(), cal_doc_ids=c_docs
    )
    expected_route = select_ocr_3d_calibration_route(n_cal=80, grid_size=256, r_target=0.10, alpha=0.05)
    assert res_ocr_single.route == expected_route.route == "pareto_ltt_fst"
    assert res_ocr_single.diagnostics.n_total == 80

    # Strict RFC 8259 JSON round-trip & fail-closed runtime helpers
    raw_json = json.dumps(res_ocr_dev.to_dict(), allow_nan=False)
    restored = Ocr3DCalibrationResult.from_dict(json.loads(raw_json))
    assert restored == res_ocr_dev
    assert restored.thresholds is not None
    assert should_auto_accept_ocr_page(
        restored, min_window_margin=restored.thresholds.tau_margin + 1.0, d_clust=0.0, table_drift=False
    ) is True
    assert should_auto_accept_ocr_page(restored, min_window_margin=float("nan"), d_clust=0.0, table_drift=False) is False
    assert should_escalate_ocr_page(restored, min_window_margin=None, d_clust=0.0, table_drift=False) is True

    # 5. Multi-risk Berger IUT & alpha_split_fallback with cal_cluster_ids
    sc_r, ok_r, cid_r = _sample_clustered_cascade(rng, n_clusters=80, items_per_cluster=5)
    real_cas_grids = (np.array([0.65, 0.78]), np.array([0.65, 0.78]), np.array([0.65, 0.78]))
    res_iut = calibrate_cascade_fwer(
        sc_r, ok_r, real_cas_grids, r_e2e=0.10, r_s1=0.10, alpha=0.05,
        cal_cluster_ids=cid_r, use_design_betting_weights=True, split_seed=33,
    )
    assert res_iut.certified is True
    assert res_iut.error_ucb is not None and res_iut.error_ucb <= 0.10 + 1e-12
    assert res_iut.stage1_error_ucb is not None and res_iut.stage1_error_ucb <= 0.10 + 1e-12

    # tau1 = +inf -> 0 active Stage-1 clusters -> IUT MUST refuse to certify
    res_iut_empty_s1 = calibrate_cascade_fwer(
        sc_r, ok_r, (np.array([math.inf]), np.array([0.5]), np.array([0.5])),
        r_e2e=0.10, r_s1=0.10, alpha=0.05, cal_cluster_ids=cid_r,
    )
    assert res_iut_empty_s1.certified is False

    # Grid-Holm & alpha_split_fallback clustered routes
    res_gh = calibrate_cascade_fwer(
        sc_r, ok_r, (np.array([0.78]), np.array([0.78]), np.array([0.78])),
        r_e2e=0.10, alpha=0.05, cal_cluster_ids=cid_r,
    )
    assert res_gh.executed_branch == "grid_holm"
    assert res_gh.n_cal_used == 80
    res_fb = calibrate_cascade_fwer(
        sc_r, ok_r, real_cas_grids, r_e2e=0.10, alpha=0.05,
        cal_cluster_ids=cid_r, routing="alpha_split_fallback", split_seed=34,
    )
    assert res_fb.executed_branch in ("grid_holm_alpha_split", "pareto_ltt_fst_fallback")


def test_exact_none_backward_parity_and_zero_eager_mlx_numpy() -> None:
    """Exact backward parity when cluster/doc IDs are None, plus zero eager `mlx`/`numpy` imports."""
    rng = np.random.default_rng(2026121707)

    # 1. pareto_ltt_fst None parity (exact Clopper-Pearson UCB preserved)
    dp = np.array([0.005, 0.02, 0.15, 0.40])
    du = np.array([0.40, 0.72, 0.85, 0.95])
    cp = np.array([0.008, 0.03, 0.25, 0.50])
    cu = np.array([0.42, 0.75, 0.84, 0.93])
    fst = pareto_ltt_fst(
        dp, du, cp, cu, alpha=0.05, r_target=0.10, n_design=60, n_cal=100,
        cal_n_ans=[80, 90, 95, 100], cal_n_err=[1, 2, 12, 20],
    )
    assert fst.certified is True
    assert fst.chosen_index == 1
    assert fst.chosen_error_ucb == clopper_pearson_upper(2, 90, 0.05)

    # When clustered, page-level Clopper-Pearson UCB is suppressed (None)
    fst_c = pareto_ltt_fst(
        dp, du, cp, cu, alpha=0.05, r_target=0.10,
        cal_n_ans=[80, 90, 95, 100], cal_n_err=[1, 2, 12, 20],
        dev_cluster_ids=[f"d{i}" for i in range(60)],
        cal_cluster_ids=[f"c{i}" for i in range(100)],
    )
    assert fst_c.certified is True
    assert fst_c.chosen_index == 1
    assert fst_c.chosen_error_ucb is None

    # 2. calibrate_cascade_fwer None parity matches exact binom_cdf_le + clopper_pearson_upper
    s1 = rng.uniform(0.4, 0.99, size=120)
    s2 = rng.uniform(0.4, 0.99, size=120)
    s3 = rng.uniform(0.4, 0.99, size=120)
    ok = rng.random(120) >= 0.015
    one_grid = (np.array([0.70]), np.array([0.70]), np.array([0.70]))
    cas_none = calibrate_cascade_fwer((s1, s2, s3), (ok, ok, ok), one_grid, r_e2e=0.10, alpha=0.05)
    assert cas_none.executed_branch == "grid_holm"
    assert cas_none.certified is True
    stats = evaluate_cascade_grid((s1, s2, s3), (ok, ok, ok), one_grid)
    exp_p = exact_binom_cdf(int(stats["n_err"][0]), int(stats["n_ans"][0]), 0.10)
    assert exp_p <= 0.05
    assert cas_none.error_ucb == clopper_pearson_upper(int(stats["n_err"][0]), int(stats["n_ans"][0]), 0.05)

    # 3. calibrate_ocr_3d_split_crc None parity matches exact binom_cdf_le + clopper_pearson_upper
    m = rng.normal(5.0, 0.8, size=120).clip(1.0, 9.0)
    d = rng.exponential(0.01, size=120)
    dr = np.zeros(120, dtype=bool)
    ok_p = rng.random(120) >= 0.01
    one_ocr = Ocr3DGridSpec(margin_grid=(2.0,), d_clust_grid=(0.20,), use_table_drift_grid=(True,))
    ocr_none = calibrate_ocr_3d_split_crc(m, d, dr, ok_p, r_target=0.10, alpha=0.05, grid_spec=one_ocr)
    assert ocr_none.executed_branch == "grid_bonf"
    assert ocr_none.certified is True
    n_acc, n_err, _ = evaluate_ocr_3d_grid(m, d, dr, ok_p, one_ocr)
    assert ocr_none.cal_error_ucb == clopper_pearson_upper(int(n_err[0]), int(n_acc[0]), 0.05)

    # 4a. Zero eager `mlx` AND zero eager `numpy` in `fast_shared.conformal_ltt` (pure-stdlib scalar betting)
    repo_root = Path(__file__).resolve().parents[3]
    shared_src = repo_root / "packages" / "fast-shared" / "src"
    ocr_src = repo_root / "packages" / "fast-ocr" / "src"
    code_stdlib = (
        "import sys\n"
        "class _BlockHeavy:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix in ('mlx', 'numpy'):\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                raise ImportError(f'{fullname} blocked by test')\n"
        "sys.meta_path.insert(0, _BlockHeavy())\n"
        f"sys.path.insert(0, {str(shared_src)!r})\n"
        "import fast_shared.conformal_ltt as cltt\n"
        "w = cltt.compute_design_betting_weights([0.0, 0.02, 0.01, 0.0], 0.10)\n"
        "p = cltt.cluster_betting_p_value([0.0, 0.0, 0.02, 0.0] * 12, 0.10, weights=w)\n"
        "e = cltt.cluster_betting_e_value([0.0, 0.0, 0.02, 0.0] * 12, 0.10, weights=w)\n"
        "u = cltt.cluster_betting_ucb([0.0, 0.0, 0.02, 0.0] * 12, 0.05, weights=w)\n"
        "assert 0.0 <= p <= 1.0 and e >= 1.0 and 0.0 <= u <= 1.0\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
        "assert not any(k == 'numpy' or k.startswith('numpy.') for k in sys.modules)\n"
        "print('PURE_STDLIB_OK')\n"
    )
    proc_std = subprocess.run([sys.executable, "-B", "-c", code_stdlib], capture_output=True, text=True, check=True)
    assert proc_std.stdout.strip() == "PURE_STDLIB_OK"

    # 4b. Zero eager `mlx` (and zero `fast_decision_models`) across both `conformal_ltt` and `ocr_cascade_calibration`
    code_no_mlx = (
        "import sys\n"
        "class _BlockMlx:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix in ('mlx', 'fast_decision_models'):\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                raise ImportError(f'{fullname} blocked by test')\n"
        "sys.meta_path.insert(0, _BlockMlx())\n"
        f"sys.path.insert(0, {str(shared_src)!r})\n"
        f"sys.path.insert(0, {str(ocr_src)!r})\n"
        "import fast_shared.conformal_ltt as cltt\n"
        "import fast_ocr.ocr_cascade_calibration as ocal\n"
        "assert hasattr(cltt, 'cluster_betting_p_value') and hasattr(cltt, 'compute_design_betting_weights')\n"
        "assert hasattr(ocal, 'calibrate_ocr_3d_split_crc')\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
        "assert not any(k == 'fast_decision_models' or k.startswith('fast_decision_models.') for k in sys.modules)\n"
        "print('ZERO_MLX_OK')\n"
    )
    proc_mlx = subprocess.run([sys.executable, "-B", "-c", code_no_mlx], capture_output=True, text=True, check=True)
    assert proc_mlx.stdout.strip() == "ZERO_MLX_OK"


def test_conservative_ieee754_log_weights_point_mass_null() -> None:
    """P1-2: Exact IEEE-754 conservative log-weight normalization yields p == 1.0 strictly on point-mass nulls."""
    r0 = 0.10
    d_cnt = 40
    point_losses = [r0] * d_cnt
    err_1 = np.full((d_cnt, 1), r0, dtype=np.float64)
    acc_1 = np.ones((d_cnt, 1), dtype=np.float64)

    # 1. All uniform grid sizes k in 1..200 (weights=None): scalar AND matrix MUST return exact 1.0
    for k in range(1, 201):
        gammas_k = tuple(float(i + 1) / float(k) for i in range(k))
        p_sc = cluster_betting_p_value(point_losses, r0, gammas=gammas_k, weights=None)
        p_mat = float(cluster_betting_p_value_matrix(err_1, acc_1, r0, gammas=gammas_k, weights=None)[0])
        assert p_sc == 1.0, f"Anti-conservative scalar uniform point-mass null at k={k}: p={p_sc!r}"
        assert p_mat == 1.0, f"Anti-conservative matrix uniform point-mass null at k={k}: p={p_mat!r}"

    # 2. 500 random Dirichlet simplex weights across scalar, 1D matrix, and 2D matrix
    rng = np.random.default_rng(2026121708)
    g_cnt = len(DEFAULT_CLUSTER_BETTING_GAMMAS)
    n_dir = 500
    w_dir = rng.dirichlet(np.full(g_cnt, 0.7), size=n_dir)  # (500, 22)
    err_500 = np.full((d_cnt, n_dir), r0, dtype=np.float64)
    acc_500 = np.ones((d_cnt, n_dir), dtype=np.float64)

    p_2d = cluster_betting_p_value_matrix(err_500, acc_500, r0, weights=w_dir.T)
    assert bool(np.all(p_2d == 1.0)), f"2D Dirichlet point-mass null had {int(np.sum(p_2d < 1.0))}/{n_dir} < 1.0"

    for i in range(n_dir):
        w_i = w_dir[i].tolist()
        p_sc = cluster_betting_p_value(point_losses, r0, weights=w_i)
        p_1d = float(cluster_betting_p_value_matrix(err_1, acc_1, r0, weights=w_i)[0])
        assert p_sc == 1.0, f"Scalar Dirichlet trial {i} returned {p_sc!r} < 1.0"
        assert p_1d == 1.0, f"1D matrix Dirichlet trial {i} returned {p_1d!r} < 1.0"


def test_variable_cluster_size_estimand_and_receipt_alignment() -> None:
    """P1-1: Variable cluster sizes preserve macro-cluster FWER <= 0.05 and cal_empirical_error <= cal_error_ucb."""
    # 1. Deliberately imbalanced doc sizes: 90 clean 1-page docs (0% err) + 6 large 20-page docs (50% err).
    #    Macro-doc mean = (90*0 + 6*0.5) / 96 = 0.03125 << r_target=0.15,
    #    whereas raw page-weighted error = 60 / 210 = 0.2857 > r_target=0.15!
    #    Clustered calibration certifies active-document-mean risk and MUST align cal_empirical_error <= cal_error_ucb.
    margins: list[float] = []
    d_clusts: list[float] = []
    drifts: list[bool] = []
    ok_pages: list[bool] = []
    doc_ids: list[str] = []

    for d in range(90):
        margins.append(6.0)
        d_clusts.append(0.01)
        drifts.append(False)
        ok_pages.append(True)
        doc_ids.append(f"clean_1p_{d}")
    for d in range(6):
        for p in range(20):
            margins.append(6.0)
            d_clusts.append(0.01)
            drifts.append(False)
            ok_pages.append(p < 10)  # 10 ok, 10 bad -> doc loss = 0.50
            doc_ids.append(f"noisy_20p_{d}")

    one_spec = Ocr3DGridSpec(margin_grid=(2.0,), d_clust_grid=(0.20,), use_table_drift_grid=(True,))
    for route_m in ("grid_bonf", "grid_holm"):
        res_ocr = calibrate_ocr_3d_split_crc(
            margins, d_clusts, drifts, ok_pages,
            r_target=0.15, alpha=0.05, grid_spec=one_spec, cal_doc_ids=doc_ids, route_method=route_m,
        )
        assert res_ocr.certified is True
        assert res_ocr.cal_empirical_error is not None and res_ocr.cal_error_ucb is not None
        assert res_ocr.cal_empirical_error == pytest.approx(3.0 / 96.0, abs=1e-12)
        assert res_ocr.cal_empirical_error <= res_ocr.cal_error_ucb <= 0.15 + 1e-12

    # External dev proxy FST path with the same imbalanced calibration pool
    dev_m = [6.0] * 20
    dev_d = [0.01] * 20
    dev_dr = [False] * 20
    dev_ok = [True] * 20
    dev_docs = [f"dev_{i}" for i in range(20)]
    res_ocr_fst = calibrate_ocr_3d_split_crc(
        margins, d_clusts, drifts, ok_pages,
        r_target=0.15, alpha=0.05, grid_spec=one_spec,
        dev_min_window_margins=dev_m, dev_d_clust_scores=dev_d,
        dev_table_drift_flags=dev_dr, dev_page_ok=dev_ok,
        dev_doc_ids=dev_docs, cal_doc_ids=doc_ids,
    )
    assert res_ocr_fst.certified is True
    assert res_ocr_fst.cal_empirical_error is not None and res_ocr_fst.cal_error_ucb is not None
    assert res_ocr_fst.cal_empirical_error == pytest.approx(3.0 / 96.0, abs=1e-12)
    assert res_ocr_fst.cal_empirical_error <= res_ocr_fst.cal_error_ucb <= 0.15 + 1e-12

    # Same imbalanced cluster pool on calibrate_cascade_fwer (both grid_holm and devproxy FST with r_s1)
    n_p = len(doc_ids)
    s_hi = np.full(n_p, 0.90, dtype=np.float64)
    ok_arr = np.asarray(ok_pages, dtype=bool)
    one_cas_grid = (np.array([0.50]), np.array([0.50]), np.array([0.50]))
    res_cas_gh = calibrate_cascade_fwer(
        (s_hi, s_hi, s_hi), (ok_arr, ok_arr, ok_arr), one_cas_grid,
        r_e2e=0.15, r_s1=0.15, alpha=0.05, cal_cluster_ids=doc_ids,
    )
    assert res_cas_gh.certified is True
    assert res_cas_gh.cal_summary is not None
    assert res_cas_gh.error_ucb is not None and res_cas_gh.stage1_error_ucb is not None
    assert res_cas_gh.cal_summary["sel_risk"] == pytest.approx(3.0 / 96.0, abs=1e-12)
    assert res_cas_gh.cal_summary["sel_risk"] <= res_cas_gh.error_ucb <= 0.15 + 1e-12
    assert res_cas_gh.cal_summary["s1_risk"] <= res_cas_gh.stage1_error_ucb <= 0.15 + 1e-12
    assert res_cas_gh.cal_summary["page_sel_risk"] == pytest.approx(60.0 / 210.0, abs=1e-12)

    s_dev = np.full(20, 0.90, dtype=np.float64)
    ok_dev = np.ones(20, dtype=bool)
    res_cas_fst = calibrate_cascade_fwer(
        (s_hi, s_hi, s_hi), (ok_arr, ok_arr, ok_arr), one_cas_grid,
        r_e2e=0.15, r_s1=0.15, alpha=0.05,
        dev_proxy_scores=(s_dev, s_dev, s_dev), dev_proxy_correct=(ok_dev, ok_dev, ok_dev),
        dev_cluster_ids=dev_docs, cal_cluster_ids=doc_ids,
    )
    assert res_cas_fst.certified is True
    assert res_cas_fst.cal_summary is not None and res_cas_fst.error_ucb is not None
    assert res_cas_fst.cal_summary["sel_risk"] <= res_cas_fst.error_ucb <= 0.15 + 1e-12

    # 2. 2,000-trial MC with heterogeneous cluster sizes m_d in {1, 2, 5, 10, 25} under macro-cluster sharp null
    rng = np.random.default_rng(2026121709)
    n_trials = 2000
    d_cnt = 60
    r0 = 0.10
    alpha = 0.05
    assert cluster_betting_p_value([0.0] * d_cnt, r0) <= alpha  # non-vacuity guard
    sizes = np.asarray([1, 2, 5, 10, 25] * (d_cnt // 5), dtype=np.int64)[:, None]  # (60, 1)
    acc_het = np.broadcast_to(sizes, (d_cnt, n_trials)).copy()
    # Strong correlation rho=0.90 with exact marginal E[E_d / m_d] == r0 for every cluster d
    conc = (1.0 - 0.90) / 0.90
    p_doc = rng.beta(r0 * conc, (1.0 - r0) * conc, size=(d_cnt, n_trials))
    err_het = rng.binomial(acc_het, p_doc).astype(np.int64)
    p_het = cluster_betting_p_value_matrix(err_het, acc_het, r0)
    assert float(np.mean(p_het <= alpha)) <= alpha


def test_cluster_betting_zero_error_floor_and_feasibility() -> None:
    """P1-4: Exact pre-data zero-error cluster floor `D_min0` governs `min_n_required` and `feasible`."""
    alpha = 0.05
    expected_floors = {0.01: 382, 0.05: 75, 0.10: 37, 0.20: 18}
    for r0, exp_d in expected_floors.items():
        got = cluster_betting_min_clusters_zero_error(r0, alpha)
        assert got == exp_d, f"r0={r0}: expected D_min0={exp_d}, got {got}"
        assert cluster_betting_p_value([0.0] * (exp_d - 1), r0) > alpha
        assert cluster_betting_p_value([0.0] * exp_d, r0) <= alpha

    # Degenerate gamma=(0.0,) grid raises ValueError (certification impossible at any D)
    with pytest.raises(ValueError, match="gamma > 0"):
        cluster_betting_min_clusters_zero_error(0.05, 0.05, gammas=(0.0,))

    # D=60, r0=0.05, alpha=0.05 with uniform 22-pt grid: Binomial said 59 (feasible!),
    # but exact cluster betting requires 75 -> MUST report feasible=False, min_n_required=75, certified=False!
    dp = np.array([0.01, 0.20])
    du = np.array([0.5, 0.9])
    cp = np.array([0.08, 0.50])
    cu = np.array([0.5, 0.9])
    fst_60 = pareto_ltt_fst(
        dp, du, cp, cu, alpha=alpha, r_target=0.05,
        dev_cluster_ids=[f"d{i}" for i in range(20)],
        cal_cluster_ids=[f"c{i}" for i in range(60)],
    )
    assert fst_60.min_n_required == 75
    assert fst_60.feasible is False

    # End-to-end OCR & cascade at D=60 zero-error docs vs D=75 zero-error docs (external dev proxy)
    one_ocr = Ocr3DGridSpec(margin_grid=(2.0,), d_clust_grid=(0.20,), use_table_drift_grid=(True,))
    dm, dd, ddr, dok = np.full(20, 6.0), np.zeros(20), np.zeros(20, dtype=bool), np.ones(20, dtype=bool)
    d_docs = [f"dev_{i}" for i in range(20)]

    for n_docs, exp_ok in ((60, False), (75, True)):
        cm, cd, cdr, cok = (
            np.full(n_docs, 6.0), np.zeros(n_docs), np.zeros(n_docs, dtype=bool), np.ones(n_docs, dtype=bool)
        )
        c_docs = [f"cal_{i}" for i in range(n_docs)]
        r_ocr = calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok, r_target=0.05, alpha=alpha, grid_spec=one_ocr,
            dev_min_window_margins=dm, dev_d_clust_scores=dd, dev_table_drift_flags=ddr, dev_page_ok=dok,
            dev_doc_ids=d_docs, cal_doc_ids=c_docs,
        )
        assert r_ocr.min_n_required == 75
        assert r_ocr.feasible is exp_ok
        assert r_ocr.certified is exp_ok

        s_cal = np.full(n_docs, 0.90)
        ok_cal = np.ones(n_docs, dtype=bool)
        s_dev = np.full(20, 0.90)
        ok_dev = np.ones(20, dtype=bool)
        r_cas = calibrate_cascade_fwer(
            (s_cal, s_cal, s_cal), (ok_cal, ok_cal, ok_cal),
            (np.array([0.5]), np.array([0.5]), np.array([0.5])),
            r_e2e=0.05, alpha=alpha,
            dev_proxy_scores=(s_dev, s_dev, s_dev), dev_proxy_correct=(ok_dev, ok_dev, ok_dev),
            dev_cluster_ids=d_docs, cal_cluster_ids=c_docs,
        )
        assert r_cas.min_n_required == 75
        assert r_cas.feasible is exp_ok
        assert r_cas.certified is exp_ok

    # Single-pool FST split at r0=0.05, design_frac=0.25: ceil(75 / 0.75) = 100 docs required
    for n_docs, exp_ok in ((99, False), (100, True)):
        cm, cd, cdr, cok = (
            np.full(n_docs, 6.0), np.zeros(n_docs), np.zeros(n_docs, dtype=bool), np.ones(n_docs, dtype=bool)
        )
        c_docs = [f"sp_{i}" for i in range(n_docs)]
        r_sp = calibrate_ocr_3d_split_crc(
            cm, cd, cdr, cok, r_target=0.05, alpha=alpha, design_frac=0.25,
            grid_spec=one_ocr, cal_doc_ids=c_docs, route_method="pareto_ltt_fst",
        )
        assert r_sp.min_n_required == 100
        assert r_sp.feasible is exp_ok
        assert r_sp.certified is exp_ok

    # [U1] use_design_betting_weights=True at r0=0.05 (external dev proxy):
    # pre-data best-case hedged impossibility floor is 60 (< 75 uniform floor!).
    # D=59 is mathematically infeasible (certified=False); D=65 (< 75!) certifies with clean D_design!
    dm400 = np.full(400, 6.0)
    dd400 = np.zeros(400)
    ddr400 = np.zeros(400, dtype=bool)
    dok400 = np.ones(400, dtype=bool)
    d_docs400 = [f"dev400_{i}" for i in range(400)]
    for n_docs, exp_ok in ((59, False), (65, True)):
        cm_u = np.full(n_docs, 6.0)
        cd_u = np.zeros(n_docs)
        cdr_u = np.zeros(n_docs, dtype=bool)
        cok_u = np.ones(n_docs, dtype=bool)
        r_u1 = calibrate_ocr_3d_split_crc(
            cm_u, cd_u, cdr_u, cok_u, r_target=0.05, alpha=alpha, grid_spec=one_ocr,
            dev_min_window_margins=dm400, dev_d_clust_scores=dd400,
            dev_table_drift_flags=ddr400, dev_page_ok=dok400,
            dev_doc_ids=d_docs400, cal_doc_ids=[f"u1_{n_docs}_{i}" for i in range(n_docs)],
            use_design_betting_weights=True,
        )
        assert r_u1.min_n_required == 60
        assert r_u1.feasible is exp_ok
        assert r_u1.certified is exp_ok
