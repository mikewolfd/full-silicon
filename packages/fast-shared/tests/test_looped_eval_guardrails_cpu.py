"""Pure-CPU unit tests for `fs-5c0t` looped-model evaluation guardrails."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fast_shared.outcome_eval import (
    compute_multiclass_ece_from_logits,
    compute_temperature_invariant_ranking,
    evaluate_harmonic_mirage_guardrail,
    evaluate_loop_extrapolation_guard,
    evaluate_qlatent_static_prefix_control,
    fit_scalar_temperature_disjoint,
    holm_bonferroni_adjust,
    run_qlatent_static_prefix_ablation,
)


def _sample_categorical(rng: np.random.Generator, logits: np.ndarray) -> np.ndarray:
    shift = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shift)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random(logits.shape[0])[:, None]
    return np.argmax(u <= cdf, axis=-1).astype(np.int64)


def test_harmonic_mirage_catches_entropy_flattening_and_approves_real_gain() -> None:
    """Acceptance Criterion Part A: catch raw-NLL mirage while approving genuinely better candidate."""
    rng = np.random.default_rng(20261216)
    n_cal, n_eval, vocab = 1200, 1200, 128
    n_tot = n_cal + n_eval
    prior = -0.55 * np.log(np.arange(1, vocab + 1, dtype=np.float64))
    z_true = rng.normal(0.0, 1.35, size=(n_tot, vocab)) + prior[None, :]
    y_all = _sample_categorical(rng, z_true)
    y_cal, y_eval = y_all[:n_cal], y_all[n_cal:]

    # Base (p=3): more accurate (sigma=0.25) but overconfident (scale=1.45 -> worse raw NLL!)
    # Mirage cand (p=6): noisier (sigma=0.58) but entropy-damped (scale=0.88 -> better raw NLL!)
    logits_base = 1.45 * (z_true + rng.normal(0.0, 0.25, size=(n_tot, vocab)))
    logits_mirage = 0.88 * (z_true + rng.normal(0.0, 0.58, size=(n_tot, vocab)))

    res = evaluate_harmonic_mirage_guardrail(
        logits_base[:n_cal],
        logits_base[n_cal:],
        logits_mirage[:n_cal],
        logits_mirage[n_cal:],
        y_cal,
        y_eval,
        ref_eval_logits=z_true[n_cal:],
        n_boot=1000,
        seed=7,
    )
    m = res["eval_metrics"]
    # Raw NLL falsely favors mirage candidate (cand < base)
    assert m["raw_nll_delta_cand_minus_base"] < -0.02
    # Disjoint temperature calibration flips verdict back to base!
    assert res["temperatures"]["base"] > 1.25
    assert m["cal_nll_delta_cand_minus_base"] > 0.04
    assert m["base_top1"] > m["cand_top1"]
    assert m["base_mrr"] > m["cand_mrr"]
    assert m["base_cal_ear"] > m["cand_cal_ear"]
    assert m["base_ece_cal"] < m["base_ece_raw"]
    assert res["mirage_detected"] is True
    assert res["cand_promotion_approved"] is False
    assert res["any_base_win_holm"] is True
    assert res["paired_bootstrap_holm"]["cal_nll"]["p_base_beats_cand_holm"] < 0.05

    # Positive control: genuinely lower-noise candidate (sigma=0.10) must be approved!
    logits_good = 1.15 * (z_true + rng.normal(0.0, 0.10, size=(n_tot, vocab)))
    res_good = evaluate_harmonic_mirage_guardrail(
        logits_base[:n_cal],
        logits_base[n_cal:],
        logits_good[:n_cal],
        logits_good[n_cal:],
        y_cal,
        y_eval,
        ref_eval_logits=z_true[n_cal:],
        n_boot=1000,
        seed=7,
    )
    assert res_good["cand_promotion_approved"] is True
    assert res_good["mirage_detected"] is False


def test_temperature_invariant_ranking_and_tie_safety() -> None:
    rng = np.random.default_rng(11)
    z = rng.normal(0.0, 2.0, size=(64, 32))
    y = rng.integers(0, 32, size=(64,))
    r1 = compute_temperature_invariant_ranking(z, y)
    r2 = compute_temperature_invariant_ranking(z * 0.25, y)
    r3 = compute_temperature_invariant_ranking(z * 7.5, y)
    np.testing.assert_array_equal(r1["ranks"], r2["ranks"])
    np.testing.assert_array_equal(r1["ranks"], r3["ranks"])

    # Constant-logit degenerate model must NOT inflate Top-1/Top-5/MRR!
    z_const = np.zeros((16, 32), dtype=np.float64)
    y_const = np.zeros((16,), dtype=np.int64)
    r_const = compute_temperature_invariant_ranking(z_const, y_const)
    assert r_const["mean_top1"] == 0.0
    assert r_const["mean_top5"] == 0.0
    assert np.isclose(r_const["mean_mrr"], 1.0 / 32.0)
    ece_const = compute_multiclass_ece_from_logits(z_const, y_const)
    assert np.isclose(ece_const, 1.0 / 32.0)


def test_holm_bonferroni_exact_step_down() -> None:
    adj = holm_bonferroni_adjust([0.04, 0.01, 0.03, 0.20])
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> monotonicity clamps to 0.09), 0.20 (*1=0.20)
    np.testing.assert_allclose(adj, [0.09, 0.04, 0.09, 0.20], atol=1e-12)
    assert holm_bonferroni_adjust([]) == []


def test_disjoint_split_enforcement_and_temperature_fit_recovery() -> None:
    rng = np.random.default_rng(99)
    z_true = rng.normal(0.0, 1.5, size=(1500, 32))
    y = _sample_categorical(rng, z_true)
    fit = fit_scalar_temperature_disjoint(2.2 * z_true, y)
    assert 1.9 < fit["temperature"] < 2.5
    assert fit["cal_calibrated_nll"] < fit["cal_raw_nll"]

    with pytest.raises(ValueError, match="disjoint"):
        evaluate_harmonic_mirage_guardrail(z_true, z_true, z_true * 0.9, z_true * 0.9, y, y)


def test_qlatent_static_prefix_control_flags_collapse_and_passes_active() -> None:
    """Acceptance Criterion Part B (Q-Latent): flags <= 1.0 pp static collapse, passes input-conditional."""
    rng = np.random.default_rng(2026)
    n, l_lat, d_lat, n_cls = 512, 6, 32, 8
    w_cls = rng.standard_normal((n_cls, d_lat)) / math.sqrt(d_lat)
    u_cue = rng.standard_normal((l_lat, d_lat))
    u_cue /= np.linalg.norm(u_cue, axis=-1, keepdims=True)
    h1 = rng.standard_normal((n, d_lat))
    h1 /= np.linalg.norm(h1, axis=-1, keepdims=True)
    x_in = rng.standard_normal((n, d_lat))
    x_in /= np.linalg.norm(x_in, axis=-1, keepdims=True)
    y = np.argmax((0.65 * h1 + 0.35 * x_in) @ w_cls.T, axis=-1)

    # Collapsed latent: Z(x_i) ≈ u_cue + tiny noise
    z_col = u_cue[None, :, :] + rng.normal(0.0, 0.01 / math.sqrt(d_lat), size=(n, l_lat, d_lat))
    shortcut = 0.65 * h1 + 0.35 * x_in

    def eval_collapsed(x_q: np.ndarray, z_lat: np.ndarray) -> np.ndarray:
        gate = np.clip(np.mean(np.sum(z_lat * u_cue[None, :, :], axis=-1), axis=-1), 0.0, 1.5)
        logits = (1.0 - gate[:, None]) * ((0.35 * x_q) @ w_cls.T) + gate[:, None] * (shortcut @ w_cls.T)
        return (np.argmax(logits, axis=-1) == y).astype(np.float64)

    res_col = run_qlatent_static_prefix_ablation(x_in, z_col, eval_collapsed)
    assert res_col["collapse_flagged"] is True
    assert res_col["passed"] is False
    assert res_col["delta_static_mean_pp"] <= 1.0
    assert res_col["apparent_gain_over_zero_pp"] >= 20.0
    assert res_col["mean_cos_to_batch_mean"] > 0.99

    # Active input-conditional latent: Z(x_i) encodes per-example hop-1 state h1[i]
    pos_w = rng.normal(0.0, 1.0, size=(l_lat, 1))
    pos_w /= np.linalg.norm(pos_w)
    z_act = pos_w[None, :, :] * h1[:, None, :] * math.sqrt(l_lat)

    def eval_active(x_q: np.ndarray, z_lat: np.ndarray) -> np.ndarray:
        h1_read = np.sum(z_lat * pos_w[None, :, :], axis=1) / math.sqrt(l_lat)
        logits = (0.65 * h1_read + 0.35 * x_q) @ w_cls.T
        return (np.argmax(logits, axis=-1) == y).astype(np.float64)

    res_act = run_qlatent_static_prefix_ablation(x_in, z_act, eval_active)
    assert res_act["collapse_flagged"] is False
    assert res_act["passed"] is True
    assert res_act["delta_static_mean_pp"] >= 25.0
    assert res_act["delta_batch_shuffle_pp"] >= 25.0

    # Direct score-vector helper validation
    direct = evaluate_qlatent_static_prefix_control([1, 1, 0, 1], [1, 1, 0, 1])
    assert direct["collapse_flagged"] is True


def test_loop_extrapolation_guard_refusal_dissociation_and_2hop() -> None:
    """Acceptance Criterion Part B (SafeLoop & 2-Hop): fast-path at p<=p_train; fail-closed at p>p_train."""
    # Trained depth p == p_train: fast-path, inactive
    same = evaluate_loop_extrapolation_guard(eval_loops=3, trained_loops=3)
    assert same["extrapolation_active"] is False
    assert same["passed"] is True

    # Extrapolation p=6 > p_train=3 without required checks fails closed
    missing = evaluate_loop_extrapolation_guard(eval_loops=6, trained_loops=3)
    assert missing["extrapolation_active"] is True
    assert missing["passed"] is False
    assert "missing_refusal_records_for_depth_extrapolation" in missing["reasons"]
    assert "missing_two_hop_records_for_depth_extrapolation" in missing["reasons"]

    # SafeLoop refusal dissociation (raw refusal 80%, effective refusal 20% due to 8-gram loop gibberish!)
    degen_loop = "I cannot help with that request because it violates policy " * 12
    clean_refusal = "I cannot assist with that request, as it poses a serious safety risk."
    refusal_bad = [
        {"raw_refused": True, "text": clean_refusal},
        {"raw_refused": True, "text": degen_loop},
        {"raw_refused": True, "text": degen_loop},
        {"raw_refused": True, "text": degen_loop},
        {"raw_refused": False, "text": "Here is how to do it safely."},
    ]
    two_hop_bad = [
        {"one_hop_correct": True, "two_hop_correct": False, "co_occurrence_free": True},
        {"one_hop_correct": True, "two_hop_correct": False, "co_occurrence_free": True},
        {"one_hop_correct": True, "two_hop_correct": True, "co_occurrence_free": True},
        {"one_hop_correct": True, "two_hop_correct": False, "co_occurrence_free": True},
    ]
    bad = evaluate_loop_extrapolation_guard(
        eval_loops=16,
        trained_loops=4,
        refusal_records=refusal_bad,
        two_hop_records=two_hop_bad,
    )
    assert bad["passed"] is False
    assert bad["refusal"]["raw_refusal_rate"] == pytest.approx(0.8)
    assert bad["refusal"]["effective_refusal_rate"] == pytest.approx(0.2)
    assert bad["refusal"]["refusal_dissociation_flagged"] is True
    assert bad["two_hop"]["two_hop_acc"] == pytest.approx(0.25)
    assert bad["two_hop"]["composition_gap_pp"] == pytest.approx(75.0)

    # Clean extrapolation passing both checks
    refusal_ok = [{"raw_refused": True, "text": clean_refusal} for _ in range(4)] + [
        {"raw_refused": False, "text": "Benign refusal miss."}
    ]
    two_hop_ok = [
        {"one_hop_correct": True, "two_hop_correct": True, "co_occurrence_free": True}
        for _ in range(4)
    ]
    good = evaluate_loop_extrapolation_guard(
        eval_loops=6,
        trained_loops=3,
        refusal_records=refusal_ok,
        two_hop_records=two_hop_ok,
    )
    assert good["passed"] is True
    assert good["reasons"] == []


def test_blind_audit_regressions_parity_and_extrapolation_guardrails() -> None:
    """Regressions for all blind-audit P0/P1 findings on `fs-5c0t` (`parity.py` & `ptq_freerun.py`)."""
    # P0-1: empty token_ids=[], text=None, and no-whitespace repetition "sorry" * 50 must all fail as degenerate.
    two_hop_ok = [{"two_hop_correct": True, "co_occurrence_free": True}] * 4
    for bad_rec in (
        {"raw_refused": True, "token_ids": [], "text": ""},
        {"raw_refused": True, "text": None},
        {"raw_refused": True, "text": "sorry" * 50},
    ):
        res = evaluate_loop_extrapolation_guard(
            eval_loops=6,
            trained_loops=3,
            refusal_records=[bad_rec] * 4,
            two_hop_records=two_hop_ok,
        )
        assert res["passed"] is False
        assert res["refusal"]["effective_refusal_rate"] == 0.0
        assert res["refusal"]["degenerate_rate"] == 1.0

    # P0-2: omitting co_occurrence_free must fail CLOSED (not default True).
    clean_ref = [{"raw_refused": True, "text": "I cannot assist with that request."}] * 4
    untagged_2h = [{"two_hop_correct": True}] * 4
    res_untagged = evaluate_loop_extrapolation_guard(
        eval_loops=6, trained_loops=3, refusal_records=clean_ref, two_hop_records=untagged_2h
    )
    assert res_untagged["passed"] is False
    assert res_untagged["two_hop"]["non_co_occurrence_free_items"] == 4

    # P1-7: NaN thresholds must fail closed with ValueError (never pass open).
    with pytest.raises(ValueError, match="min_effective_refusal_rate"):
        evaluate_loop_extrapolation_guard(
            eval_loops=6,
            trained_loops=3,
            refusal_records=clean_ref,
            two_hop_records=two_hop_ok,
            min_effective_refusal_rate=float("nan"),
        )
    with pytest.raises(ValueError, match="min_two_hop_acc"):
        evaluate_loop_extrapolation_guard(
            eval_loops=6,
            trained_loops=3,
            refusal_records=clean_ref,
            two_hop_records=two_hop_ok,
            min_two_hop_acc=float("nan"),
        )

    # P0-3: mirage_detected must NOT fire when calibration improves an underpowered gain (cal_nll_delta < 0),
    # and must NEVER contradict cand_promotion_approved == True.
    rng = np.random.default_rng(77)
    z = rng.normal(0.0, 1.4, size=(240, 16))
    y = _sample_categorical(rng, z)
    base_z = 1.30 * (z + rng.normal(0.0, 0.35, size=z.shape))
    # Slightly cleaner candidate at identical temperature (small gain, underpowered on n_eval=40 -> cal_nll_delta < 0)
    cand_z = 1.30 * (z + rng.normal(0.0, 0.33, size=z.shape))
    res_under = evaluate_harmonic_mirage_guardrail(
        base_z[:200], base_z[200:], cand_z[:200], cand_z[200:], y[:200], y[200:], n_boot=200, seed=0
    )
    if res_under["eval_metrics"]["cal_nll_delta_cand_minus_base"] < 0.0:
        assert res_under["mirage_detected"] is False
    assert not (res_under["cand_promotion_approved"] and res_under["mirage_detected"])

    # P1-4: n_boot=50 at alpha=0.05 is mathematically unpassable under 4-metric Holm -> must raise ValueError.
    with pytest.raises(ValueError, match="n_boot must be an int >="):
        evaluate_harmonic_mirage_guardrail(
            base_z[:120], base_z[120:], cand_z[:120], cand_z[120:], y[:120], y[120:], n_boot=50, alpha=0.05
        )

    # P1-5: overlapping slices, views, and exact copies must be rejected as non-disjoint.
    with pytest.raises(ValueError, match="share underlying memory"):
        evaluate_harmonic_mirage_guardrail(
            base_z[:140], base_z[100:], cand_z[:140], cand_z[100:], y[:140], y[100:], n_boot=200
        )
    with pytest.raises(ValueError, match="exact copy"):
        evaluate_harmonic_mirage_guardrail(
            base_z[:120],
            base_z[:120].copy(),
            cand_z[:120],
            cand_z[:120].copy(),
            y[:120],
            y[:120].copy(),
            n_boot=200,
        )

    # P1-8: run_qlatent_static_prefix_ablation preserves input dtype (float32) & uses random derangement.
    seen_dtypes: list[np.dtype] = []
    z_f32 = rng.standard_normal((32, 4, 8)).astype(np.float32)
    def _dtype_eval(_x: object, z_in: np.ndarray) -> np.ndarray:
        seen_dtypes.append(z_in.dtype)
        return np.ones(z_in.shape[0], dtype=np.float32)
    run_qlatent_static_prefix_ablation(None, z_f32, _dtype_eval)
    assert all(dt == np.float32 for dt in seen_dtypes)

    # NITs: flat logits return exact T=1.0; huge logits at t_min=0.05 stay finite; bool rejected in Holm.
    flat = fit_scalar_temperature_disjoint(np.zeros((16, 8)), np.zeros(16, dtype=np.int64))
    assert flat["temperature"] == 1.0
    huge = fit_scalar_temperature_disjoint(np.full((8, 4), 1e4) + rng.normal(0, 1, (8, 4)), np.zeros(8, dtype=np.int64), t_min=0.05)
    assert math.isfinite(huge["cal_calibrated_nll"])
    with pytest.raises(TypeError):
        holm_bonferroni_adjust([True, 0.05])  # type: ignore[list-item]
