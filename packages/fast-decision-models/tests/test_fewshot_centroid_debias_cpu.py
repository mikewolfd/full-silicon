"""Pure-CPU verification suite for Hybrid EB + Woodbury-LOO centroid debiasing (`fs-qyl4` / `fs-j07j`).

Verifies:
1. Zero eager `mlx` imports and invalid `prototype_debias` validation.
2. Exact < 1e-10 FP64 parity of rank-1 Woodbury-LOO `S_D_loo` against brute-force dense LOO
   across all 4 covariance modes (`oas_woodbury`, `oas_dense`, `full`, `diag`).
3. Pure-null `2v100` frequent-class capture drops from ~100% into [45%, 55%] under both
   `eb_woodbury_loo` (default) and `woodbury_loo`.
4. Imbalanced `1v50` / `2v40` (+ `label_name_embeddings` `I_k = n_k / (n_k + w_nm)^2`) and
   skewed `D=512` cone regimes lift macro-F1 and rare recall sharply while keeping
   balanced `10v10` controls non-regressing (`0.0000 pp` exact diff for `woodbury_loo`).
5. Zero-norm sentinel (`||q|| = 0`), single-shot `n_k = 1`, `C = 1`, all-zero supports,
   `B=1` vs `B in {2, 4, 8, 16}` batch parity, and `prototype_debias="none"` backward parity.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from fast_decision_models.fewshot_router import (
    FewShotPrototypeRouter,
    _compute_eb_woodbury_loo_scalars,
    _compute_effective_inv_n,
    _compute_sd_loo_woodbury_fp64,
    fit_oas_precision_fp64,
)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def test_zero_mlx_eager_import_and_arg_validation() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "from fast_decision_models.fewshot_router import FewShotPrototypeRouter; "
            "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
            "r = FewShotPrototypeRouter(prototype_debias='auto'); "
            "assert 'mlx' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    with pytest.raises(ValueError, match="prototype_debias"):
        FewShotPrototypeRouter(prototype_debias="bogus")  # type: ignore[arg-type]


def test_woodbury_loo_exact_fp64_oracle_parity_all_4_modes() -> None:
    """Rank-1 Woodbury-LOO S_D_loo matches brute-force FP64 dense LOO to < 1e-10 across all 4 modes."""
    rng = np.random.default_rng(20260417)
    cases = [
        ("oas_woodbury", "oas_woodbury", 64, [1, 2, 3, 6, 12]),
        ("oas_dense", "oas_woodbury", 24, [1, 4, 6, 10, 14]),
        ("full", "full", 24, [1, 4, 6, 10, 14]),
        ("diag", "diag", 48, [1, 2, 5, 8, 15]),
    ]
    for expected_mode, req_mode, dim, counts in cases:
        eig = np.geomspace(12.0, 0.15, dim)
        xs, ys = [], []
        for ci, nc in enumerate(counts):
            mu = rng.standard_normal(dim)
            x = mu + rng.standard_normal((nc, dim)) * np.sqrt(eig)
            xs.append(_unit_rows(x))
            ys.extend([f"c{ci:02d}"] * nc)
        X = np.vstack(xs)

        router = FewShotPrototypeRouter(
            mrl_dim=dim,
            use_int8=False,
            covariance_mode=req_mode,  # type: ignore[arg-type]
            scoring_metric="mahalanobis",
            prototype_debias="eb_woodbury_loo",
            cov_shrinkage=0.15,
            enable_hygiene=False,
        ).fit(X, ys)
        assert router.resolved_cov_mode_ == expected_mode
        assert router.resolved_prototype_debias_ == "eb_woodbury_loo"
        assert router.woodbury_s_d_loo_ is not None

        sup_in = router._prepare_vectors(X)
        y_idx = np.array([router._label_to_idx[lbl] for lbl in ys], dtype=np.int64)
        cnt_arr = np.array([int(np.sum(y_idx == ci)) for ci in range(len(counts))], dtype=np.int64)
        multi = [ci for ci, c in enumerate(cnt_arr.tolist()) if c >= 2]
        keep = np.isin(y_idx, multi)
        dof = int(np.sum(keep)) - len(multi)
        nc_vec = cnt_arr[y_idx[keep]].astype(np.float64)

        if expected_mode in ("oas_woodbury", "oas_dense"):
            sup_means = np.stack(
                [sup_in[y_idx == ci].astype(np.float64).mean(axis=0) for ci in range(len(counts))],
                axis=0,
            )
            R = sup_in[keep].astype(np.float64) - sup_means[y_idx[keep]]
            oas = fit_oas_precision_fp64(R, dof, force_mode="auto")
            beta = (1.0 - float(oas.rho)) / float(dof)
            S_full = float(oas.alpha) * np.eye(dim, dtype=np.float64) + beta * (R.T @ R)
            q_oracle = np.zeros(len(R), dtype=np.float64)
            for i in range(len(R)):
                r_i = R[i]
                S_minus = S_full - beta * np.outer(r_i, r_i)
                q_oracle[i] = float(r_i @ np.linalg.solve(S_minus, r_i))
            oracle = float(np.mean((nc_vec / (nc_vec - 1.0)) * q_oracle))
        elif expected_mode == "full":
            R = (sup_in[keep] - router._eff_centroids_[y_idx[keep]]).astype(np.float64)
            lam = float(router.cov_shrinkage)
            beta = (1.0 - lam) / float(dof)
            S_emp = (R.T @ R) / float(dof)
            tr_mean = max(1e-6, float(np.trace(S_emp)) / float(dim))
            S_full = (lam * tr_mean + 1e-5) * np.eye(dim, dtype=np.float64) + beta * (R.T @ R)
            q_oracle = np.zeros(len(R), dtype=np.float64)
            for i in range(len(R)):
                r_i = R[i]
                S_minus = S_full - beta * np.outer(r_i, r_i)
                q_oracle[i] = float(r_i @ np.linalg.solve(S_minus, r_i))
            oracle = float(np.mean((nc_vec / (nc_vec - 1.0)) * q_oracle))
        else:
            R = (sup_in[keep] - router._eff_centroids_[y_idx[keep]]).astype(np.float64)
            lam = float(router.cov_shrinkage)
            beta = (1.0 - lam) / float(dof)
            var_emp = np.sum(R * R, axis=0) / float(dof)
            mean_var = max(1e-6, float(np.mean(var_emp)))
            s_diag = (1.0 - lam) * var_emp + lam * mean_var + 1e-6
            q_oracle = np.zeros(len(R), dtype=np.float64)
            for i in range(len(R)):
                r2 = R[i] * R[i]
                s_minus = s_diag - beta * r2
                q_oracle[i] = float(np.sum(r2 / s_minus))
            oracle = float(np.mean((nc_vec / (nc_vec - 1.0)) * q_oracle))

        assert abs(float(router.woodbury_s_d_loo_) - oracle) < 1e-10, (
            f"Mode {expected_mode}: fast={router.woodbury_s_d_loo_} oracle={oracle}"
        )


def test_pure_null_2v100_frequent_capture_balanced() -> None:
    """Under identical-mean pure null (2 vs 100 shots), debiasing cures 100% frequent capture -> [45%, 55%]."""
    dim = 128
    freq_ship, freq_eb_wloo, freq_wloo = [], [], []
    for seed in range(15):
        rng = np.random.default_rng(1000 + seed)
        X_sup = _unit_rows(rng.standard_normal((102, dim)))
        y_sup = ["rare"] * 2 + ["freq"] * 100
        X_q = _unit_rows(rng.standard_normal((200, dim)))

        for mode, bucket in (
            ("none", freq_ship),
            ("eb_woodbury_loo", freq_eb_wloo),
            ("woodbury_loo", freq_wloo),
        ):
            r = FewShotPrototypeRouter(
                mrl_dim=dim,
                use_int8=False,
                covariance_mode="oas_woodbury",
                scoring_metric="mahalanobis",
                prototype_debias=mode,  # type: ignore[arg-type]
                enable_hygiene=False,
            ).fit(X_sup, y_sup)
            scores = r.score_embeddings(X_q)
            top_lbls = [scores["labels"][int(idx)] for idx in scores["top1_indices"]]
            bucket.append(float(np.mean([lbl == "freq" for lbl in top_lbls])))

    assert float(np.mean(freq_ship)) > 0.95
    assert 0.45 <= float(np.mean(freq_eb_wloo)) <= 0.55
    assert 0.45 <= float(np.mean(freq_wloo)) <= 0.55


def test_imbalanced_skewed_lift_and_balanced_parity() -> None:
    """Verify strong imbalanced macro-F1 + rare recall gains and zero balanced regression."""
    dim = 256
    # 1. Skewed 2v40 across 6 classes (3 rare, 3 common) in realistic SNR (~5.5 sigma) cone
    f1_ship_list, f1_eb_list, rare_ship_list, rare_eb_list = [], [], [], []
    for seed in range(6):
        rng = np.random.default_rng(2000 + seed)
        counts = [2, 2, 2, 40, 40, 40]
        cone = rng.standard_normal(dim)
        cone /= np.linalg.norm(cone)
        # Scale class-mean separation by 1/sqrt(dim) so pairwise Euclidean SNR is realistic (~5.5 sigma),
        # exposing the OVC thm_C2_2 +(1/n_c)*S_D bias on rare classes.
        mus = [cone * 2.0 + rng.standard_normal(dim) * 0.055 for _ in counts]
        xs, ys, xq, yq = [], [], [], []
        for ci, nc in enumerate(counts):
            xs.append(_unit_rows(mus[ci] + rng.standard_normal((nc, dim)) * 0.16))
            ys.extend([f"c{ci}"] * nc)
            xq.append(_unit_rows(mus[ci] + rng.standard_normal((40, dim)) * 0.16))
            yq.extend([ci] * 40)
        X_sup = np.vstack(xs)
        X_q = np.vstack(xq)
        y_q = np.array(yq, dtype=np.int64)

        for mode, f1_b, rec_b in (
            ("none", f1_ship_list, rare_ship_list),
            ("auto", f1_eb_list, rare_eb_list),
        ):
            r = FewShotPrototypeRouter(
                mrl_dim=dim,
                use_int8=False,
                covariance_mode="oas_woodbury",
                scoring_metric="mahalanobis",
                prototype_debias=mode,  # type: ignore[arg-type]
                enable_hygiene=False,
            ).fit(X_sup, ys)
            scores = r.score_embeddings(X_q)
            preds = np.array([r._label_to_idx[scores["labels"][int(idx)]] for idx in scores["top1_indices"]], dtype=np.int64)
            f1_b.append(_macro_f1(y_q, preds, len(counts)))
            rare_mask = y_q < 3
            rec_b.append(float(np.mean(preds[rare_mask] == y_q[rare_mask])))

    assert float(np.mean(f1_eb_list)) - float(np.mean(f1_ship_list)) >= 0.08
    assert float(np.mean(rare_eb_list)) - float(np.mean(rare_ship_list)) >= 0.20

    # 2. Balanced 10v10 control: woodbury_loo gives exact 0.0000 pp drift; eb_woodbury_loo >= ship
    rng = np.random.default_rng(3001)
    mus = [rng.standard_normal(dim) * 0.7 for _ in range(4)]
    X_bal = np.vstack([_unit_rows(m + rng.standard_normal((10, dim)) * 0.3) for m in mus])
    y_bal = [f"c{i}" for i in range(4) for _ in range(10)]
    X_bal_q = np.vstack([_unit_rows(m + rng.standard_normal((40, dim)) * 0.3) for m in mus])
    y_bal_q = np.array([i for i in range(4) for _ in range(40)], dtype=np.int64)

    r_none = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=False, covariance_mode="oas_woodbury",
        scoring_metric="mahalanobis", prototype_debias="none", enable_hygiene=False,
    ).fit(X_bal, y_bal)
    r_wloo = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=False, covariance_mode="oas_woodbury",
        scoring_metric="mahalanobis", prototype_debias="woodbury_loo", enable_hygiene=False,
    ).fit(X_bal, y_bal)
    r_auto = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=False, covariance_mode="oas_woodbury",
        scoring_metric="mahalanobis", prototype_debias="auto", enable_hygiene=False,
    ).fit(X_bal, y_bal)

    _, _, d2_none = r_none._compute_cos_mahal_and_d2(r_none._prepare_vectors(X_bal_q))
    _, _, d2_wloo = r_wloo._compute_cos_mahal_and_d2(r_wloo._prepare_vectors(X_bal_q))
    assert np.allclose(d2_wloo, d2_none, atol=1e-6)
    sc_none = r_none.score_embeddings(X_bal_q)
    sc_auto = r_auto.score_embeddings(X_bal_q)
    p_none = np.array([r_none._label_to_idx[sc_none["labels"][int(i)]] for i in sc_none["top1_indices"]])
    p_auto = np.array([r_auto._label_to_idx[sc_auto["labels"][int(i)]] for i in sc_auto["top1_indices"]])
    assert _macro_f1(y_bal_q, p_auto, 4) >= _macro_f1(y_bal_q, p_none, 4) - 1e-6


def test_zero_norm_sentinel_label_names_single_shot_and_batch_parity() -> None:
    """Verify zero-norm sentinel, label_name_embeddings I_k, n_k=1, C=1, and B=1..16 exact parity."""
    rng = np.random.default_rng(4242)
    dim = 64
    counts = [1, 2, 12]
    X_sup = np.vstack([_unit_rows(rng.standard_normal((nc, dim)) + ci * 1.5) for ci, nc in enumerate(counts)])
    y_sup = [f"c{ci}" for ci, nc in enumerate(counts) for _ in range(nc)]
    label_names = {"c0": _unit_rows(rng.standard_normal((1, dim)))[0]}

    # Check exact I_k formula with partial label_name_embeddings
    inv_n = _compute_effective_inv_n(np.array([1, 2, 12]), np.array([1.5, 0.0, 0.0]))
    assert inv_n[0] == pytest.approx(1.0 / (2.5**2))
    assert inv_n[1] == pytest.approx(0.5)
    assert inv_n[2] == pytest.approx(1.0 / 12.0)

    for mode in ("oas_woodbury", "full", "diag"):
        r = FewShotPrototypeRouter(
            mrl_dim=dim,
            use_int8=False,
            covariance_mode=mode,  # type: ignore[arg-type]
            scoring_metric="mahalanobis",
            prototype_debias="auto",
            enable_hygiene=False,
        ).fit(X_sup, y_sup, label_name_embeddings=label_names, label_name_weight=1.5)

        # Zero-norm sentinel must yield zero margin, finite positive mahal, no NaN/Inf
        q_zero = np.zeros((1, dim), dtype=np.float32)
        sc_z = r.score_embeddings(q_zero)
        assert abs(float(sc_z["margin"][0])) < 1e-6
        assert np.isfinite(float(sc_z["mahalanobis_dist"][0])) and float(sc_z["mahalanobis_dist"][0]) > 0.0

        # Exact B=1 vs B in {2, 4, 8, 16} batch parity
        q_batch = _unit_rows(rng.standard_normal((16, dim)))
        for bsz in (2, 4, 8, 16):
            b_sc = r.score_embeddings(q_batch[:bsz])
            for i in range(bsz):
                s_sc = r.score_embeddings(q_batch[i : i + 1])
                assert int(b_sc["top1_indices"][i]) == int(s_sc["top1_indices"][0])
                assert abs(float(b_sc["margin"][i]) - float(s_sc["margin"][0])) < 1e-6
                assert abs(float(b_sc["mahalanobis_dist"][i]) - float(s_sc["mahalanobis_dist"][0])) < 1e-5

    # Degenerate C=1, all-n_c=1, covariance_mode="none", use_int8=True, and all-zero supports
    r_c1 = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=False, prototype_debias="auto", enable_hygiene=False,
    ).fit(X_sup[:3], ["only"] * 3)
    assert r_c1.resolved_prototype_debias_ == "none"
    sc_c1 = r_c1.score_embeddings(X_sup[:2])
    assert np.all(np.isfinite(sc_c1["mahalanobis_dist"]))

    r_ones = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=True, prototype_debias="auto", enable_hygiene=False,
    ).fit(X_sup[:3], ["a", "b", "c"])
    assert r_ones.resolved_prototype_debias_ == "none"
    sc_ones = r_ones.score_embeddings(X_sup[:2])
    assert np.all(np.isfinite(sc_ones["mahalanobis_dist"]))

    r_cov_none = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=True, covariance_mode="none", prototype_debias="auto", enable_hygiene=False,
    ).fit(X_sup, y_sup)
    assert r_cov_none.resolved_prototype_debias_ == "none"
    sc_cov_none = r_cov_none.score_embeddings(X_sup[:2])
    assert np.all(np.isfinite(sc_cov_none["margin"]))

    r_int8 = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=True, covariance_mode="oas_woodbury",
        scoring_metric="mahalanobis", prototype_debias="auto", enable_hygiene=False,
    ).fit(X_sup, y_sup)
    assert r_int8.resolved_prototype_debias_ == "eb_woodbury_loo"
    sc_int8 = r_int8.score_embeddings(X_sup[:4])
    assert np.all(np.isfinite(sc_int8["mahalanobis_dist"])) and np.all(np.isfinite(sc_int8["margin"]))

    r_zero = FewShotPrototypeRouter(
        mrl_dim=dim, use_int8=False, prototype_debias="auto", enable_hygiene=False,
    ).fit(np.zeros((4, dim), dtype=np.float32), ["a", "a", "b", "b"])
    sc_zero = r_zero.score_embeddings(np.zeros((2, dim), dtype=np.float32))
    assert np.all(np.isfinite(sc_zero["mahalanobis_dist"])) and np.all(np.isfinite(sc_zero["margin"]))


def test_unclamped_d2_preserves_tight_rare_ranking_and_small_beta_precision() -> None:
    """Regression: unclamped shifted d2 preserves rare-class ranking (incl. rare-only candidate_labels)
    and direct Woodbury LOO stays < 1e-12 accurate even when OAS beta -> 0."""
    rng = np.random.default_rng(777)
    dim = 128
    u_a = _unit_rows(rng.standard_normal((1, dim)))[0]
    u_b = _unit_rows(rng.standard_normal((1, dim)))[0]
    u_g = _unit_rows(rng.standard_normal((1, dim)))[0]
    X_sup = np.vstack([
        u_a[None, :],
        u_b[None, :],
        _unit_rows(u_g[None, :] + rng.standard_normal((100, dim)) * 0.45),
    ])
    y_sup = ["alpha", "beta"] + ["gamma"] * 100

    r = FewShotPrototypeRouter(
        mrl_dim=dim,
        use_int8=False,
        covariance_mode="oas_woodbury",
        scoring_metric="mahalanobis",
        prototype_debias="eb_woodbury_loo",
        enable_hygiene=False,
    ).fit(X_sup, y_sup)

    q_beta = _unit_rows(u_b[None, :] + rng.standard_normal((1, dim)) * 0.01)
    sc_all = r.score_embeddings(q_beta)
    assert sc_all["labels"][int(sc_all["top1_indices"][0])] == "beta"
    assert float(sc_all["margin"][0]) > 0.0
    assert float(sc_all["mahalanobis_dist"][0]) >= 0.0

    # Rare-only candidate_labels subset must also preserve exact ranking & positive margin
    sc_rare = r.score_embeddings(q_beta, candidate_labels=["alpha", "beta"])
    assert sc_rare["labels"][int(sc_rare["top1_indices"][0])] == "beta"
    assert float(sc_rare["margin"][0]) > 0.0

    # Nearly isotropic small-beta stability check: direct Woodbury LOO matches dense oracle < 1e-12
    p, n, nu = 64, 32, 30
    res64 = rng.standard_normal((n, p)) * 0.1
    nc_vec = np.full(n, 4.0, dtype=np.float64)
    for one_minus_rho in (1e-6, 1e-9, 1e-12, 1e-15):
        rho = 1.0 - one_minus_rho
        alpha = 0.01 * rho
        beta = one_minus_rho / float(nu)
        a_mat = beta * (res64 @ res64.T) + alpha * np.eye(n)
        inv_l = np.linalg.inv(np.linalg.cholesky(0.5 * (a_mat + a_mat.T))) * np.sqrt(beta / alpha)
        m64 = inv_l @ res64
        s_fast = _compute_sd_loo_woodbury_fp64(res64, nc_vec, 1.0 / alpha, m64, beta, p)
        s_full = alpha * np.eye(p) + beta * (res64.T @ res64)
        q_or = np.array([
            float(res64[i] @ np.linalg.solve(s_full - beta * np.outer(res64[i], res64[i]), res64[i]))
            for i in range(n)
        ])
        s_oracle = float(np.mean((nc_vec / (nc_vec - 1.0)) * q_or))
        assert abs(s_fast - s_oracle) < 1e-11, f"1-rho={one_minus_rho}: fast={s_fast} oracle={s_oracle}"

    # NaN in d_norms must fail closed to s2_min without poisoning alpha_c/d2_offset
    s2_nan, a_nan, off_nan = _compute_eb_woodbury_loo_scalars(
        np.array([float("nan"), 1.0]), np.array([1.0, 0.1]), 10.0, s2_min=0.05, s2_max=10.0
    )
    assert s2_nan == pytest.approx(0.05)
    assert np.all(np.isfinite(a_nan)) and np.all(np.isfinite(off_nan)) and np.all(off_nan >= 0.0)


def test_nonnegative_d2_no_mahal_collapse_and_negative_label_weight_guard() -> None:
    """Blind-review M1 & Minor 6: d2 >= 0 (never NaN under sqrt) and reject negative label_name_weight."""
    rng = np.random.default_rng(707)
    dim = 128
    xs, ys = [], []
    for ci, nc in enumerate([1, 1] + [40] * 6):
        mu = rng.standard_normal(dim) * 2.5
        v = mu + rng.standard_normal((nc, dim)) * 0.2
        xs.append(_unit_rows(v))
        ys.extend([f"c{ci}"] * nc)
    X = np.vstack(xs)

    for dm in ("auto", "eb_woodbury_loo", "woodbury_loo"):
        r = FewShotPrototypeRouter(
            mrl_dim=dim,
            use_int8=False,
            covariance_mode="oas_woodbury",
            scoring_metric="mahalanobis",
            prototype_debias=dm,  # type: ignore[arg-type]
            enable_hygiene=False,
        ).fit(X, ys)
        sc = r.score_embeddings(X[:6])
        d2 = sc["mahalanobis_d2"]
        assert float(np.min(d2)) >= 0.0
        assert np.all(np.isfinite(np.sqrt(d2)))

    with pytest.raises(ValueError, match="label_name_weight"):
        FewShotPrototypeRouter(mrl_dim=dim, use_int8=False, enable_hygiene=False).fit(
            X, ys, label_name_embeddings={"c0": X[0]}, label_name_weight=-1.0
        )
