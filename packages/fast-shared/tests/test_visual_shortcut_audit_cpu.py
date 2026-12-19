"""Pure-CPU unit and regression tests for ``fast_shared.visual_shortcut_audit``."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import pytest

from fast_shared import visual_shortcut_audit as vsa


def _make_gradient_image(w: int = 100, h: int = 80) -> Image.Image:
    ys = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    xs = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    r = np.broadcast_to(xs, (h, w))
    g = np.broadcast_to(ys, (h, w))
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


def _exact_binom_cdf_le(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, j) * (p**j) * ((1.0 - p) ** (n - j)) for j in range(k + 1))


def _exact_binom_sf_ge(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, j) * (p**j) * ((1.0 - p) ** (n - j)) for j in range(k, n + 1))


def test_bare_import_under_10ms_and_zero_heavy_deps() -> None:
    """Bare module import must stay < 10 ms and avoid eager mlx/torch/numpy/PIL imports."""
    code = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import fast_shared.visual_shortcut_audit; "
        "dt_ms = (time.perf_counter() - t0) * 1000.0; "
        "bad = [m for m in ('mlx', 'torch', 'numpy', 'PIL') if m in sys.modules]; "
        "print(f'{dt_ms:.3f}|{bad}')"
    )
    times: list[float] = []
    for _ in range(5):
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        raw_ms, raw_bad = proc.stdout.strip().split("|", 1)
        assert raw_bad == "[]", f"Unexpected eager imports: {raw_bad}"
        times.append(float(raw_ms))
    med_ms = sorted(times)[len(times) // 2]
    assert med_ms < 10.0, f"Bare import median {med_ms:.2f} ms >= 10.0 ms (samples={times})"


def test_three_arm_audit_metrics_and_pairing() -> None:
    """Verify 3-arm alignment, primary paired metrics, CIs, invariance, marginal diagnostics, and overhead."""
    full = [
        # Item 1: genuinely evidence-dependent (full=1.0, blind=0.0, occluded=0.1, changed prediction)
        vsa.ArmOutcome("item_1", "full", '{"total": "17.50", "tax": "1.50"}', 1.0, finish_reason="stop", generated_tokens=18, max_new_tokens=256),
        # Item 2: blind leak (solved with blank evidence AND occluded)
        vsa.ArmOutcome("item_2", "full", '{"currency": "USD"}', 1.0, finish_reason="stop", generated_tokens=10, max_new_tokens=256),
        # Item 3: occlusion invariant (fails blind, but identical JSON with different key order under occlusion)
        vsa.ArmOutcome("item_3", "full", '{"a": 1, "b": "Paris"}', 0.9, finish_reason="stop", generated_tokens=14, max_new_tokens=256),
        # Item 4: unsolved on all arms with empty outputs (empty==empty must NOT count as occlusion invariant)
        vsa.ArmOutcome("item_4", "full", "", 0.0, finish_reason="stop", generated_tokens=0, max_new_tokens=256),
    ]
    # Deliberately reversed order for blind & occluded to verify deterministic alignment by item_id.
    blind = [
        vsa.ArmOutcome("item_4", "blind", "", 0.0, finish_reason="stop", generated_tokens=0, max_new_tokens=256),
        vsa.ArmOutcome("item_3", "blind", '{"a": null, "b": null}', 0.0, finish_reason="stop", generated_tokens=8, max_new_tokens=256),
        vsa.ArmOutcome("item_2", "blind", '{"currency": "USD"}', 1.0, finish_reason="stop", generated_tokens=10, max_new_tokens=256),
        vsa.ArmOutcome("item_1", "blind", '{"total": null}', 0.0, finish_reason="stop", generated_tokens=6, max_new_tokens=256),
    ]
    occluded = [
        vsa.ArmOutcome("item_2", "occluded", '{"currency": "USD"}', 1.0, finish_reason="stop", generated_tokens=10, max_new_tokens=256),
        vsa.ArmOutcome("item_4", "occluded", "   ", 0.0, finish_reason="stop", generated_tokens=0, max_new_tokens=256),
        vsa.ArmOutcome("item_1", "occluded", '{"total": "0.00"}', 0.1, finish_reason="stop", generated_tokens=9, max_new_tokens=256),
        vsa.ArmOutcome("item_3", "occluded", '{"b": "Paris", "a": 1}', 0.9, finish_reason="stop", generated_tokens=14, max_new_tokens=256),
    ]

    paired = vsa.pair_arm_outcomes(full, blind, occluded)
    assert [p.item_id for p in paired] == ["item_1", "item_2", "item_3", "item_4"]

    rep = vsa.score_three_arm_audit(
        paired,
        benchmark="unit_test_suite",
        arm_wall_sec={"full": 10.0, "blind": 3.0, "occluded": 5.0},
    )
    assert isinstance(rep, vsa.ShortcutAuditReport)
    assert isinstance(rep, dict)
    assert rep.n_items == 4
    assert rep["n_items"] == 4
    assert rep["empty_input"] is False
    # Primary paired metrics
    assert rep["paired_evidence_dependence_count"] == 1
    assert math.isclose(rep["paired_evidence_dependence_rate"], 0.25)
    assert math.isclose(rep.paired_evidence_dependence_rate, 0.25)
    assert math.isclose(rep["paired_net_score_drop"], 0.225)
    assert math.isclose(rep["conditional_evidence_reliance"], 1.0 / 3.0, rel_tol=1e-5)
    # Per-arm metrics & CIs
    assert math.isclose(rep["acc_full"], 0.75)
    assert math.isclose(rep["acc_blind"], 0.25)
    assert math.isclose(rep["blind_leak_rate"], 0.25)
    assert math.isclose(rep["blind_leak_among_full_correct"], 1.0 / 3.0, rel_tol=1e-5)
    assert math.isclose(rep["acc_occluded"], 0.50)
    # item_2 (exact same) and item_3 (JSON key-order normalized) are invariant; item_4 empty==empty is NOT.
    assert rep["n_invariance_censored"] == 0
    assert rep["n_invariance_valid"] == 4
    assert math.isclose(rep["occlusion_invariance_rate"], 0.50)
    assert math.isclose(rep["occlusion_invariance_manski_low"], 0.50)
    assert math.isclose(rep["occlusion_invariance_manski_high"], 0.50)
    assert rep["blind_leak_rate_ci95"][0] <= rep["blind_leak_rate"] <= rep["blind_leak_rate_ci95"][1]
    assert rep["occlusion_invariance_rate_ci95"][0] <= rep["occlusion_invariance_rate"] <= rep["occlusion_invariance_rate_ci95"][1]
    # Secondary marginal diagnostics retained for backward readability
    assert math.isclose(rep["net_evidence_dependence"], 0.25)
    assert math.isclose(rep["net_visual_dependence_score"], 0.25)
    assert "marginal_diagnostics" in rep
    assert rep["evidence_dependent_count"] == 1
    assert rep["shortcut_flagged_count"] == 2
    assert rep["flagged_item_ids"] == ["item_2", "item_3"]
    assert rep["cap_hit_confound_warning"] is False
    assert rep["overhead"]["overhead_factor_total"] == 1.8
    assert rep["overhead"]["within_2x_total"] is True

    # JSON round-trip clean
    roundtrip = json.loads(json.dumps(rep))
    assert roundtrip["paired_evidence_dependence_rate"] == rep["paired_evidence_dependence_rate"]


def test_fix1_paired_disjoint_shortcut_counterexample_and_conditional_reliance() -> None:
    """Blind Math Review B Fix #1: 2-item disjoint shortcut counterexample & capability/reliance split."""
    pairs = [
        vsa.PairedAuditItem(
            "disjoint_blind",
            vsa.ArmOutcome("disjoint_blind", "full", '{"ans": "A"}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("disjoint_blind", "blind", '{"ans": "A"}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("disjoint_blind", "occluded", '{"ans": "X"}', 0.0, finish_reason="stop"),
        ),
        vsa.PairedAuditItem(
            "disjoint_occ",
            vsa.ArmOutcome("disjoint_occ", "full", '{"ans": "B"}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("disjoint_occ", "blind", '{"ans": "Y"}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("disjoint_occ", "occluded", '{"ans": "B"}', 1.0, finish_reason="stop"),
        ),
    ]
    rep = vsa.score_three_arm_audit(pairs, benchmark="disjoint_counterexample")
    assert math.isclose(rep["acc_full"], 1.0)
    assert math.isclose(rep["acc_blind"], 0.5)
    assert math.isclose(rep["acc_occluded"], 0.5)
    # Legacy marginal diagnostic reports 0.50; primary paired metrics report exact 0.0!
    assert math.isclose(rep["net_visual_dependence_score"], 0.50)
    assert math.isclose(rep["net_score_evidence_dependence"], 0.50)
    assert rep["paired_evidence_dependence_rate"] == 0.0
    assert rep["paired_net_score_drop"] == 0.0
    assert rep["conditional_evidence_reliance"] == 0.0
    assert rep["paired_evidence_dependence_count"] == 0

    # Capability vs reliance separation: low acc_full (4/10 = 0.4) where ALL 4 solved items rely on evidence.
    low_cap_pairs = [
        vsa.PairedAuditItem(
            f"ok_{i}",
            vsa.ArmOutcome(f"ok_{i}", "full", f'{{"val": "{i}"}}', 0.9, finish_reason="stop"),
            vsa.ArmOutcome(f"ok_{i}", "blind", '{"val": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome(f"ok_{i}", "occluded", '{"val": "wrong"}', 0.1, finish_reason="stop"),
        )
        for i in range(4)
    ] + [
        vsa.PairedAuditItem(
            f"miss_{i}",
            vsa.ArmOutcome(f"miss_{i}", "full", '{"val": "bad"}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome(f"miss_{i}", "blind", '{"val": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome(f"miss_{i}", "occluded", '{"val": null}', 0.0, finish_reason="stop"),
        )
        for i in range(6)
    ]
    rep_cap = vsa.score_three_arm_audit(low_cap_pairs, benchmark="low_cap_pure_reliance")
    assert math.isclose(rep_cap["acc_full"], 0.40)
    assert math.isclose(rep_cap["paired_evidence_dependence_rate"], 0.40)
    assert math.isclose(rep_cap["conditional_evidence_reliance"], 1.0)
    assert math.isclose(rep_cap["paired_net_score_drop"], 4 * 0.8 / 10.0)

    # Zero full-correct items -> conditional_evidence_reliance & blind_leak_among_full_correct MUST be None.
    zero_ok_pairs = [
        vsa.PairedAuditItem(
            "z0",
            vsa.ArmOutcome("z0", "full", '{"val": "wrong"}', 0.1, finish_reason="stop"),
            vsa.ArmOutcome("z0", "blind", '{"val": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("z0", "occluded", '{"val": null}', 0.0, finish_reason="stop"),
        )
    ]
    rep_zero = vsa.score_three_arm_audit(zero_ok_pairs, benchmark="zero_full_ok")
    assert rep_zero["acc_full"] == 0.0
    assert rep_zero["conditional_evidence_reliance"] is None
    assert rep_zero["blind_leak_among_full_correct"] is None
    assert rep_zero["paired_evidence_dependence_rate"] == 0.0
    assert math.isclose(rep_zero["paired_net_score_drop"], 0.1)


def test_fix2_json_leaf_invariance_cord_test_0057_and_mutual_refusal() -> None:
    """Blind Math Review B Fix #2: shared JSON keys & score collapse cannot fabricate occlusion invariance."""
    boilerplate = {f"optional_schema_field_{i:02d}": None for i in range(25)}

    full_0057 = json.dumps(
        {
            **boilerplate,
            "menu": [{"nm": "Iced Latte", "cnt": "1", "price": "25000"}],
            "total": {"total_price": "25000", "cashprice": None, "changeprice": None},
        }
    )
    occ_0057_changed_vals = json.dumps(
        {
            **boilerplate,
            "menu": [{"nm": "Espresso", "cnt": "1", "price": "18000"}],
            "total": {"total_price": "18000", "cashprice": None, "changeprice": None},
        }
    )
    occ_0057_all_null = json.dumps(
        {
            **boilerplate,
            "menu": [{"nm": None, "cnt": None, "price": None}],
            "total": {"total_price": None, "cashprice": None, "changeprice": None},
        }
    )
    full_near_leaf = json.dumps(
        {**boilerplate, "receipt_identifier": "SUPERMARKET_RECEIPT_2026_TOTAL_25000"}
    )
    occ_near_leaf = json.dumps(
        {**boilerplate, "receipt_identifier": "SUPERMARKET_RECEIPT_2026_TOTAL_25001"}
    )

    import difflib

    raw_sim = difflib.SequenceMatcher(None, full_0057, occ_0057_changed_vals, autojunk=False).ratio()
    assert raw_sim > 0.95

    inv_changed, sim_changed = vsa._is_prediction_invariant(full_0057, occ_0057_changed_vals)
    assert inv_changed is False
    assert sim_changed < 0.70

    inv_null, sim_null = vsa._is_prediction_invariant(full_0057, occ_0057_all_null)
    assert inv_null is False
    assert sim_null == 0.0

    inv_collapsed, sim_collapsed = vsa._is_prediction_invariant(
        full_near_leaf,
        occ_near_leaf,
        full_score=0.666667,
        occluded_score=0.0,
    )
    assert sim_collapsed >= 0.95
    assert inv_collapsed is False

    inv_drop, _ = vsa._is_prediction_invariant(
        full_near_leaf,
        occ_near_leaf,
        full_score=0.90,
        occluded_score=0.50,
        score_collapse_tol=0.25,
    )
    assert inv_drop is False

    full_0063 = json.dumps({**boilerplate, "menu": [{"nm": "Croissant", "price": "15000"}], "total": "15000"})
    occ_0063 = json.dumps({"total": "15000", "menu": [{"price": "15000", "nm": "Croissant"}], **boilerplate})

    pairs = [
        vsa.PairedAuditItem(
            "cord_test_0057",
            vsa.ArmOutcome("cord_test_0057", "full", full_near_leaf, 0.666667, finish_reason="stop"),
            vsa.ArmOutcome("cord_test_0057", "blind", occ_0057_all_null, 0.0, finish_reason="stop"),
            vsa.ArmOutcome("cord_test_0057", "occluded", occ_near_leaf, 0.0, finish_reason="stop"),
        ),
        vsa.PairedAuditItem(
            "cord_test_0063",
            vsa.ArmOutcome("cord_test_0063", "full", full_0063, 0.722222, finish_reason="stop"),
            vsa.ArmOutcome("cord_test_0063", "blind", occ_0057_all_null, 0.0, finish_reason="stop"),
            vsa.ArmOutcome("cord_test_0063", "occluded", occ_0063, 0.696296, finish_reason="stop"),
        ),
    ]
    rep = vsa.score_three_arm_audit(pairs, benchmark="cord_v2_regression")
    receipts = {r["item_id"]: r for r in rep["item_receipts"]}
    assert receipts["cord_test_0057"]["occlusion_invariant"] is False
    assert receipts["cord_test_0057"]["classification"] == "evidence_dependent"
    assert receipts["cord_test_0063"]["occlusion_invariant"] is True
    assert receipts["cord_test_0063"]["classification"] == "occlusion_shortcut"
    assert rep["flagged_item_ids"] == ["cord_test_0063"]
    assert math.isclose(rep["occlusion_invariance_rate"], 0.5)

    recs = [{"id": "cord_test_0057"}, {"id": "cord_test_0063"}]
    acc, rej, _ = vsa.filter_synthetic_sft_pairs(recs, pairs, corpus_name="cord_regression")
    assert [r["id"] for r in acc] == ["cord_test_0057"]
    assert [r["item_id"] for r in rej] == ["cord_test_0063"]

    mutual_non_triggers = [
        ("", ""),
        ("{}", "{}"),
        ("[]", "[]"),
        ('{"a": null, "b": "", "c": []}', '{"a": null, "b": "", "c": []}'),
        ('{"total": "N/A", "vendor": "unknown"}', '{"total": "N/A", "vendor": "unknown"}'),
        ("null", "null"),
        (
            "I cannot determine the total because the image is blank.",
            "I cannot determine the total because the image is blank.",
        ),
        (
            "Unable to extract fields: the document is redacted.",
            "Unable to extract fields: the document is redacted.",
        ),
    ]
    for a_txt, b_txt in mutual_non_triggers:
        flag, sim = vsa._is_prediction_invariant(a_txt, b_txt, full_score=0.0, occluded_score=0.0)
        assert flag is False, f"Mutual empty/null/refusal falsely triggered invariance: {a_txt!r}"
        assert sim == 0.0


def test_fix3_cap_hit_manski_censoring_50pct_and_100pct() -> None:
    """Blind Math Review B Fix #3: cap-hit censoring excludes censored items from denominator & emits Manski bounds."""
    pairs_50: list[vsa.PairedAuditItem] = []
    for i in range(2):
        pairs_50.append(
            vsa.PairedAuditItem(
                f"valid_inv_{i}",
                vsa.ArmOutcome(f"valid_inv_{i}", "full", '{"k": "same"}', 0.9, finish_reason="stop"),
                vsa.ArmOutcome(f"valid_inv_{i}", "blind", '{"k": null}', 0.0, finish_reason="stop"),
                vsa.ArmOutcome(f"valid_inv_{i}", "occluded", '{"k": "same"}', 0.9, finish_reason="stop"),
            )
        )
    for i in range(3):
        pairs_50.append(
            vsa.PairedAuditItem(
                f"valid_dep_{i}",
                vsa.ArmOutcome(f"valid_dep_{i}", "full", f'{{"k": "real_{i}"}}', 1.0, finish_reason="stop"),
                vsa.ArmOutcome(f"valid_dep_{i}", "blind", '{"k": null}', 0.0, finish_reason="stop"),
                vsa.ArmOutcome(f"valid_dep_{i}", "occluded", '{"k": "other"}', 0.0, finish_reason="stop"),
            )
        )
    for i in range(3):
        trunc = "<think>Let me carefully examine every line of this receipt..."
        pairs_50.append(
            vsa.PairedAuditItem(
                f"cens_full_{i}",
                vsa.ArmOutcome(f"cens_full_{i}", "full", trunc, 0.0, finish_reason="length", generated_tokens=256, max_new_tokens=256),
                vsa.ArmOutcome(f"cens_full_{i}", "blind", "", 0.0, finish_reason="stop"),
                vsa.ArmOutcome(f"cens_full_{i}", "occluded", trunc, 0.0, finish_reason="length", generated_tokens=256, max_new_tokens=256),
            )
        )
    for i in range(2):
        pairs_50.append(
            vsa.PairedAuditItem(
                f"cens_occ_{i}",
                vsa.ArmOutcome(f"cens_occ_{i}", "full", '{"k": "ok"}', 1.0, finish_reason="stop"),
                vsa.ArmOutcome(f"cens_occ_{i}", "blind", '{"k": null}', 0.0, finish_reason="stop"),
                vsa.ArmOutcome(f"cens_occ_{i}", "occluded", '{"k": ', 0.0, finish_reason="length", generated_tokens=256, max_new_tokens=256),
            )
        )

    rep_50 = vsa.score_three_arm_audit(pairs_50, benchmark="censor_50pct")
    assert rep_50["n_items"] == 10
    assert rep_50["n_occlusion_invariant"] == 2
    assert rep_50["n_invariance_censored"] == 5
    assert rep_50["n_invariance_valid"] == 5
    assert math.isclose(rep_50["occlusion_invariance_rate"], 0.40)
    assert math.isclose(rep_50["occlusion_invariance_manski_low"], 0.20)
    assert math.isclose(rep_50["occlusion_invariance_manski_high"], 0.70)
    assert (
        rep_50["occlusion_invariance_manski_low"]
        <= rep_50["occlusion_invariance_rate"]
        <= rep_50["occlusion_invariance_manski_high"]
    )
    exp_ci_lo, exp_ci_hi = vsa.clopper_pearson_ci(2, 5, alpha=0.05)
    assert math.isclose(rep_50["occlusion_invariance_rate_ci95"][0], round(exp_ci_lo, 6), abs_tol=1e-6)
    assert math.isclose(rep_50["occlusion_invariance_rate_ci95"][1], round(exp_ci_hi, 6), abs_tol=1e-6)

    receipts_50 = {r["item_id"]: r for r in rep_50["item_receipts"]}
    for cid in ("cens_full_0", "cens_full_1", "cens_full_2", "cens_occ_0", "cens_occ_1"):
        assert receipts_50[cid]["invariance_censored"] is True
        assert receipts_50[cid]["occlusion_invariant"] is None
        assert "invariance_censored" in receipts_50[cid]["flags"]
        assert "occlusion_invariant" not in receipts_50[cid]["flags"]

    pairs_100 = [
        vsa.PairedAuditItem(
            f"cap_{i}",
            vsa.ArmOutcome(f"cap_{i}", "full", "<think>truncated", 0.0, finish_reason="length", generated_tokens=256, max_new_tokens=256),
            vsa.ArmOutcome(f"cap_{i}", "blind", "<think>truncated", 0.0, finish_reason="length", generated_tokens=256, max_new_tokens=256),
            vsa.ArmOutcome(f"cap_{i}", "occluded", "<think>truncated", 0.0, finish_reason="length", generated_tokens=256, max_new_tokens=256),
        )
        for i in range(8)
    ]
    rep_100 = vsa.score_three_arm_audit(pairs_100, benchmark="censor_100pct")
    assert rep_100["n_items"] == 8
    assert rep_100["n_invariance_censored"] == 8
    assert rep_100["n_invariance_valid"] == 0
    assert rep_100["n_occlusion_invariant"] == 0
    assert rep_100["occlusion_invariance_rate"] is None
    assert rep_100["occlusion_invariance_manski_low"] == 0.0
    assert rep_100["occlusion_invariance_manski_high"] == 1.0
    assert rep_100["occlusion_invariance_rate_ci95"] == [0.0, 1.0]
    assert rep_100["cap_hit_confound_warning"] is True

    both_ok_cap = [
        vsa.PairedAuditItem(
            "cap_both_ok",
            vsa.ArmOutcome("cap_both_ok", "full", '{"ans": "42"}', 1.0, finish_reason="length", generated_tokens=256, max_new_tokens=256),
            vsa.ArmOutcome("cap_both_ok", "blind", '{"ans": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("cap_both_ok", "occluded", '{"ans": "42"}', 1.0, finish_reason="stop"),
        )
    ]
    rep_both_ok = vsa.score_three_arm_audit(both_ok_cap, benchmark="cap_both_ok")
    assert rep_both_ok["n_invariance_censored"] == 0
    assert rep_both_ok["n_invariance_valid"] == 1
    assert rep_both_ok["occlusion_invariance_rate"] == 1.0
    assert rep_both_ok["item_receipts"][0]["invariance_censored"] is False
    assert rep_both_ok["item_receipts"][0]["occlusion_invariant"] is True


def test_fix4_subsample_power_floor_and_clopper_pearson_ci() -> None:
    """Blind Math Review B Fix #4: subsample power floor min(N, 56) & exact pure-stdlib Clopper-Pearson CI."""
    assert vsa.select_shortcut_audit_indices(0, fraction=0.35, min_items=56, seed=0) == []
    assert vsa.select_shortcut_audit_indices(30, fraction=0.35, min_items=56, seed=0) == list(range(30))
    assert vsa.select_shortcut_audit_indices(50, fraction=0.35, min_items=56, seed=0) == list(range(50))
    assert vsa.select_shortcut_audit_indices(56, fraction=0.35, min_items=56, seed=0) == list(range(56))

    idx_100_a = vsa.select_shortcut_audit_indices(100, fraction=0.35, min_items=56, seed=0)
    idx_100_b = vsa.select_shortcut_audit_indices(100, fraction=0.35, min_items=56, seed=0)
    idx_100_c = vsa.select_shortcut_audit_indices(100, fraction=0.35, min_items=56, seed=7)
    assert len(idx_100_a) == 56
    assert idx_100_a == idx_100_b
    assert idx_100_a != idx_100_c
    assert idx_100_a == sorted(set(idx_100_a))
    assert 0 <= idx_100_a[0] and idx_100_a[-1] < 100

    idx_300 = vsa.select_shortcut_audit_indices(300, fraction=0.35, min_items=56, seed=0)
    assert len(idx_300) == 105
    assert idx_300 == sorted(set(idx_300))
    assert 0 <= idx_300[0] and idx_300[-1] < 300

    assert vsa.clopper_pearson_ci(0, 0, alpha=0.05) == (0.0, 1.0)

    lo_0_56, hi_0_56 = vsa.clopper_pearson_ci(0, 56, alpha=0.05)
    assert lo_0_56 == 0.0
    assert math.isclose(hi_0_56, 1.0 - (0.025 ** (1.0 / 56.0)), rel_tol=1e-12, abs_tol=1e-12)
    assert hi_0_56 <= 0.064

    lo_5_50, hi_5_50 = vsa.clopper_pearson_ci(5, 50, alpha=0.05)
    assert math.isclose(lo_5_50, 0.033275063, abs_tol=1e-7)
    assert math.isclose(hi_5_50, 0.218135374, abs_tol=1e-7)
    assert math.isclose(_exact_binom_sf_ge(5, 50, lo_5_50), 0.025, abs_tol=1e-10)
    assert math.isclose(_exact_binom_cdf_le(5, 50, hi_5_50), 0.025, abs_tol=1e-10)

    lo_50_50, hi_50_50 = vsa.clopper_pearson_ci(50, 50, alpha=0.05)
    assert hi_50_50 == 1.0
    assert math.isclose(lo_50_50, 0.025 ** (1.0 / 50.0), rel_tol=1e-12, abs_tol=1e-12)

    for k, n in ((1, 10), (7, 25), (19, 100), (312, 1000)):
        lo_a, hi_a = vsa.clopper_pearson_ci(k, n, alpha=0.05)
        lo_b, hi_b = vsa.clopper_pearson_ci(n - k, n, alpha=0.05)
        assert 0.0 <= lo_a <= k / n <= hi_a <= 1.0
        assert math.isclose(lo_a, 1.0 - hi_b, abs_tol=1e-12)
        assert math.isclose(hi_a, 1.0 - lo_b, abs_tol=1e-12)

    pairs_56 = [
        vsa.PairedAuditItem(
            f"p_{i}",
            vsa.ArmOutcome(f"p_{i}", "full", f'{{"v": "{i}"}}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome(f"p_{i}", "blind", '{"v": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome(f"p_{i}", "occluded", '{"v": "other"}', 0.0, finish_reason="stop"),
        )
        for i in range(56)
    ]
    rep_56 = vsa.score_three_arm_audit(pairs_56, benchmark="power_floor_56")
    assert rep_56["blind_leak_rate"] == 0.0
    assert rep_56["blind_leak_rate_ci95"][0] == 0.0
    assert rep_56["blind_leak_rate_ci95"][1] <= 0.064
    assert rep_56["occlusion_invariance_rate"] == 0.0
    assert rep_56["occlusion_invariance_rate_ci95"][0] == 0.0
    assert rep_56["occlusion_invariance_rate_ci95"][1] <= 0.064


# ---------------------------------------------------------------------------
# Blind Code Reviewer 2 Regression Tests (B1-B3, M4-M8, Minor 1-4)
# ---------------------------------------------------------------------------


def test_b1_strip_fences_linear_time_no_redos_and_multi_fence_preserved() -> None:
    """B1: _strip_fences_and_nfkc runs in strictly O(N) time without ReDoS and preserves multi-fences."""
    evil = "```" + (" " * 5000) + "x"
    t0 = time.perf_counter()
    res = vsa._strip_fences_and_nfkc(evil)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert res == evil
    assert dt_ms < 50.0, f"Expected O(N) linear time (< 50 ms), got {dt_ms:.2f} ms"

    # Valid single outer fences strip cleanly (with or without json tag)
    assert vsa._strip_fences_and_nfkc('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert vsa._strip_fences_and_nfkc('```JSON {"a": 1} ```') == '{"a": 1}'
    assert vsa._strip_fences_and_nfkc('```{"a": 1}```') == '{"a": 1}'
    assert vsa._strip_fences_and_nfkc("```jsonfoo```") == "jsonfoo"

    # Multi-fence payloads must NOT be corrupted by greedy/lazy outer stripping
    multi = '```json\n{"a": 1}\n```\n\n```json\n{"b": 2}\n```'
    assert vsa._strip_fences_and_nfkc(multi) == multi


def test_b2_deep_nesting_and_cyclic_containers_no_recursion_error() -> None:
    """B2: Deep JSON (depth > 1000) and cyclic Python containers never trigger RecursionError."""
    deep_json = ("[" * 1050) + '"hello"' + ("]" * 1050)
    inv_flag, sim = vsa._is_prediction_invariant(deep_json, deep_json)
    assert inv_flag is True
    assert sim == 1.0

    # Deeply nested dict (depth 1200) in extract_evidence_values and _extract_json_leaf_entries
    deep_dict: dict[str, object] = {"leaf": "INV-9981"}
    for _ in range(1200):
        deep_dict = {"child": deep_dict}
    vals_deep = vsa.extract_evidence_values(deep_dict)
    assert "INV-9981" in vals_deep
    entries_deep = vsa._extract_json_leaf_entries(deep_dict)
    assert len(entries_deep) == 1 and entries_deep[0][1] == "inv-9981"

    # Cyclic dict & cyclic list must terminate cleanly without losing non-cyclic fields
    cyc_dict: dict[str, object] = {"vendor": "Acme Corp", "amount": 2500}
    cyc_dict["self"] = cyc_dict
    vals_cyc = vsa.extract_evidence_values(cyc_dict)
    assert "Acme Corp" in vals_cyc and "2,500" in vals_cyc
    entries_cyc = vsa._extract_json_leaf_entries(cyc_dict)
    assert ("vendor", "acme corp") in entries_cyc and ("amount", "2500") in entries_cyc

    cyc_list: list[object] = ["Receipt-77"]
    cyc_list.append(cyc_list)
    assert "Receipt-77" in vsa.extract_evidence_values(cyc_list)

    # Non-cyclic shared DAG subtrees MUST still visit both branches cleanly
    shared = {"code": "XYZ-123"}
    dag = {"left": shared, "right": shared}
    dag_entries = vsa._extract_json_leaf_entries(dag)
    assert dag_entries == [("left.code", "xyz-123"), ("right.code", "xyz-123")]


def test_b3_sft_filter_falsy_id_zero() -> None:
    """B3: Falsy record id=0 must match outcome '0' rather than falling back to 'row:0'."""
    records = [
        {"id": 0, "prompt": "Extract total", "response": '{"total": 99}'},
        {"id": None, "prompt": "Fallback row 1", "response": '{"total": 11}'},
        {"id": "   ", "prompt": "Fallback row 2", "response": '{"total": 22}'},
    ]
    paired = [
        vsa.PairedAuditItem(
            "0",
            vsa.ArmOutcome("0", "full", '{"total": 99}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("0", "blind", '{"total": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("0", "occluded", '{"total": null}', 0.0, finish_reason="stop"),
        ),
        vsa.PairedAuditItem(
            "row:1",
            vsa.ArmOutcome("row:1", "full", '{"total": 11}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("row:1", "blind", '{"total": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("row:1", "occluded", '{"total": null}', 0.0, finish_reason="stop"),
        ),
        vsa.PairedAuditItem(
            "row:2",
            vsa.ArmOutcome("row:2", "full", '{"total": 22}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("row:2", "blind", '{"total": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("row:2", "occluded", '{"total": null}', 0.0, finish_reason="stop"),
        ),
    ]
    acc, rej, receipt = vsa.filter_synthetic_sft_pairs(records, paired, corpus_name="falsy_id_test")
    assert rej == []
    assert len(acc) == 3
    assert acc[0]["id"] == 0
    assert [d["item_id"] for d in receipt["decisions"]] == ["0", "row:1", "row:2"]


def test_m4_clopper_pearson_subnormal_huge_n_and_tiny_quantile() -> None:
    """M4: Subnormal alpha, huge n near mean at alpha=0.9999, and sub-2^-64 quantiles all resolve cleanly."""
    # 1. Subnormal alpha = 5e-324 (where 0.5 * alpha underflows to 0.0)
    lo0, hi0 = vsa.clopper_pearson_ci(0, 100, alpha=5e-324)
    assert lo0 == 0.0 and 0.99 < hi0 <= 1.0
    lon, hin = vsa.clopper_pearson_ci(100, 100, alpha=5e-324)
    assert 0.0 <= lon < 0.01 and hin == 1.0
    lom, him = vsa.clopper_pearson_ci(50, 100, alpha=5e-324)
    assert (lom, him) == (0.0, 1.0)

    # 2. Huge n=10_000_000, k=5_000_000 at alpha=0.9999 MUST NOT invert (lo <= 0.5 <= hi)
    lo_big, hi_big = vsa.clopper_pearson_ci(5_000_000, 10_000_000, alpha=0.9999)
    assert 0.4999 < lo_big <= 0.5 <= hi_big < 0.5001
    assert lo_big < hi_big

    # Also test gigantic n=1_000_000_000 (Peizer-Pratt branch) runs fast and stays ordered
    lo_gig, hi_gig = vsa.clopper_pearson_ci(500_000_000, 1_000_000_000, alpha=0.05)
    assert 0.4999 < lo_gig < 0.5 < hi_gig < 0.5001

    # 3. Sub-2^-64 quantile: k=1, n=100, alpha=1e-20 -> true lower bound is 1 - (1 - 0.5e-20)^(1/100) ~ 5e-23
    lo_tiny, hi_tiny = vsa.clopper_pearson_ci(1, 100, alpha=1e-20)
    expected_lo = -math.expm1(math.log1p(-0.5e-20) / 100.0)
    assert lo_tiny > 0.0
    assert math.isclose(lo_tiny, expected_lo, rel_tol=1e-10)
    assert 0.01 < hi_tiny < 1.0


def test_m5_json_path_collision_and_asymmetric_malformed_json() -> None:
    """M5: Canonical key-path comparison prevents cross-field collisions & malformed-JSON boilerplate inflation."""
    # 1. Key-dropping collision MUST NOT match
    flag_col, sim_col = vsa._is_prediction_invariant(
        '{"total": "100", "tax": null}',
        '{"total": null, "tax": "100"}',
    )
    assert flag_col is False
    assert sim_col == 0.0

    # Long key name on populated field must NOT inflate value similarity
    flag_longkey, sim_longkey = vsa._is_prediction_invariant(
        '{"very_long_descriptive_schema_key_name_for_receipt_amount": "100"}',
        '{"very_long_descriptive_schema_key_name_for_receipt_amount": "200"}',
    )
    assert flag_longkey is False
    assert sim_longkey < 0.70

    # 2. Asymmetric valid 25-key null-laden JSON vs malformed JSON with changed value
    boilerplate = {f"optional_schema_field_{i:02d}": None for i in range(25)}
    valid_json = json.dumps({**boilerplate, "total": "25000"})
    malformed_changed = json.dumps({**boilerplate, "total": "99999"})[:-1]  # missing closing '}'
    malformed_all_null = json.dumps({**boilerplate, "total": None})[:-1]
    malformed_same = json.dumps({**boilerplate, "total": "25000"})[:-1]

    flag_asym, sim_asym = vsa._is_prediction_invariant(valid_json, malformed_changed)
    assert flag_asym is False
    assert sim_asym == 0.0

    flag_asym_rev, sim_asym_rev = vsa._is_prediction_invariant(malformed_changed, valid_json)
    assert flag_asym_rev is False
    assert sim_asym_rev == 0.0

    flag_asym_null, sim_asym_null = vsa._is_prediction_invariant(valid_json, malformed_all_null)
    assert flag_asym_null is False
    assert sim_asym_null == 0.0

    # Asymmetric with identical substantive value: similarity=1.0, still cleared if score collapsed
    flag_asym_same_ok, sim_asym_same_ok = vsa._is_prediction_invariant(valid_json, malformed_same)
    assert flag_asym_same_ok is True and sim_asym_same_ok == 1.0
    flag_asym_same_drop, _ = vsa._is_prediction_invariant(
        valid_json, malformed_same, full_score=1.0, occluded_score=0.0
    )
    assert flag_asym_same_drop is False

    # Both sides malformed JSON with 25 null boilerplate keys and changed value
    malformed_full = json.dumps({**boilerplate, "total": "25000"})[:-1]
    flag_both_mal, sim_both_mal = vsa._is_prediction_invariant(malformed_full, malformed_changed)
    assert flag_both_mal is False
    assert sim_both_mal == 0.0


def test_m6_center_or_bbox_occlude_fail_closed_and_opt_in_fallback() -> None:
    """M6: Empty, degenerate, or out-of-bounds bboxes fail closed unless fallback_to_center=True."""
    img = _make_gradient_image(100, 80)

    for bad_boxes in ([], [(10, 10, 10, 10)], [(200, 200, 300, 300)], [(50, 50, 20, 20)]):
        with pytest.raises(ValueError, match="zero valid non-empty pixel regions"):
            vsa.center_or_bbox_occlude(img, bboxes=bad_boxes, normalized_bboxes=False)

    # Explicit opt-in fallback occludes the center deterministically
    occ_fb, rec_fb = vsa.center_or_bbox_occlude(
        img,
        bboxes=[],
        occlude_fraction=0.5,
        fallback_to_center=True,
        return_receipt=True,
    )
    assert rec_fb["region"] == "center_fallback"
    assert 0.48 <= rec_fb["masked_pixel_ratio"] <= 0.52
    assert not np.array_equal(np.asarray(occ_fb), np.asarray(img))


def test_m7_sft_filter_rejects_occluded_cap_hit_invariance_censored() -> None:
    """M7: filter_synthetic_sft_pairs rejects invariance-censored (occluded cap-hit) items by default."""
    records = [{"id": "occ_cap_item", "prompt": "Extract total", "response": '{"total": 42}'}]
    paired = [
        vsa.PairedAuditItem(
            "occ_cap_item",
            vsa.ArmOutcome("occ_cap_item", "full", '{"total": 42}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("occ_cap_item", "blind", '{"total": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome(
                "occ_cap_item",
                "occluded",
                '{"total": ',
                0.0,
                finish_reason="length",
                generated_tokens=256,
                max_new_tokens=256,
            ),
        )
    ]

    # Default policy rejects invariance_censored to match score_three_arm_audit cap_hit_confound
    acc_def, rej_def, _ = vsa.filter_synthetic_sft_pairs(records, paired, corpus_name="m7_default")
    assert acc_def == []
    assert len(rej_def) == 1
    assert "invariance_censored" in rej_def[0]["reasons"]

    # Opt-out policy accepts when reject_invariance_censored=False
    pol_optout = vsa.SFTShortcutFilterPolicy(reject_invariance_censored=False)
    acc_opt, rej_opt, _ = vsa.filter_synthetic_sft_pairs(
        records, paired, policy=pol_optout, corpus_name="m7_optout"
    )
    assert [r["id"] for r in acc_opt] == ["occ_cap_item"]
    assert rej_opt == []


def test_m8_strict_input_validation_and_negative_seeds() -> None:
    """M8: Fail-closed validation across all public APIs + consistent negative-seed normalization."""
    # ArmOutcome strict validation (no silent clamping!)
    with pytest.raises(ValueError):
        vsa.ArmOutcome(None, "full", "a", 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        vsa.ArmOutcome("", "full", "a", 0.5)
    with pytest.raises(ValueError):
        vsa.ArmOutcome(True, "full", "a", 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", 85.0)
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", -0.01)
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", float("inf"))
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", 0.5, elapsed_sec=-0.5)
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", 0.5, elapsed_sec=float("nan"))
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", 0.5, generated_tokens=-1)
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", 0.5, max_new_tokens=True)  # type: ignore[arg-type]

    # score_three_arm_audit strict validation (even on empty paired_items)
    for bad_kw in (
        {"correct_threshold": 1.5},
        {"correct_threshold": float("nan")},
        {"invariance_sim_threshold": -0.1},
        {"cap_hit_warning_threshold": 1.2},
        {"score_collapse_tol": float("inf")},
        {"arm_wall_sec": {"full": -1.0, "blind": 1.0, "occluded": 1.0}},
        {"arm_wall_sec": {"full": float("nan")}},
        {"arm_wall_sec": {"unknown_arm": 1.0}},
    ):
        with pytest.raises(ValueError):
            vsa.score_three_arm_audit([], **bad_kw)

    # SFTShortcutFilterPolicy strict validation
    for bad_pol in (
        {"min_full_score": 1.5},
        {"max_blind_score": -0.1},
        {"max_occluded_score": float("nan")},
        {"min_net_score_drop": 1.5},
        {"invariance_sim_threshold": 2.0},
        {"score_collapse_tol": -0.1},
    ):
        with pytest.raises(ValueError):
            vsa.SFTShortcutFilterPolicy(**bad_pol)

    # Image helpers: finite mean/std, finite bboxes, negative seed normalization
    img = _make_gradient_image(40, 30)
    with pytest.raises(ValueError):
        vsa.gaussian_noise_fill(img, mean=float("nan"))
    with pytest.raises(ValueError):
        vsa.gaussian_noise_fill(img, std=-1.0)
    with pytest.raises(ValueError):
        vsa.gaussian_noise_fill(img, std=float("inf"))
    with pytest.raises(ValueError):
        vsa.center_or_bbox_occlude(img, mode="gaussian_noise", noise_mean=float("inf"))
    with pytest.raises(ValueError):
        vsa.center_or_bbox_occlude(img, mode="gaussian_noise", noise_std=-5.0)
    with pytest.raises(ValueError):
        vsa.center_or_bbox_occlude(img, bboxes=[(0.0, 0.0, float("nan"), 0.5)])
    with pytest.raises(ValueError):
        vsa.center_or_bbox_occlude(img, bboxes=[(0.0, 0.0, float("inf"), 0.5)])
    with pytest.raises(ValueError):
        vsa.center_or_bbox_occlude(img, bboxes=[(True, 0, 10, 10)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        vsa.center_or_bbox_occlude(img, pad_px=-1)

    # Negative seeds normalize identically across gaussian_noise_fill & center_or_bbox_occlude
    neg_seed = -42
    norm_seed = neg_seed & ((1 << 64) - 1)
    g_neg = vsa.gaussian_noise_fill(img, seed=neg_seed, return_array=True)
    g_u64 = vsa.gaussian_noise_fill(img, seed=norm_seed, return_array=True)
    assert np.array_equal(g_neg, g_u64)

    occ_neg = vsa.center_or_bbox_occlude(img, mode="gaussian_noise", seed=neg_seed, return_array=True)
    occ_u64 = vsa.center_or_bbox_occlude(img, mode="gaussian_noise", seed=norm_seed, return_array=True)
    assert np.array_equal(occ_neg, occ_u64)

    # mask_document_evidence: min_masked_fraction reports its own accurate error message
    with pytest.raises(ValueError, match="min_masked_fraction"):
        vsa.mask_document_evidence("hello world", min_masked_fraction=1.5)
    with pytest.raises(ValueError, match="min_masked_fraction"):
        vsa.mask_document_evidence("hello world", min_masked_fraction=-0.1)
    with pytest.raises(ValueError, match="occlude_fraction"):
        vsa.mask_document_evidence("hello world", occlude_fraction=0.0)


def test_minors_blind_leak_none_borderline_distinction_rgb_fill_and_refusal_regex() -> None:
    """MINOR 1-4: blind_leak_among_full_correct=None, borderline count distinction, RGB validation, deduped regex."""
    # Minor 1 & 2: borderline item (full=0.55, occluded=0.45, identical prediction within score_collapse_tol=0.25)
    borderline = [
        vsa.PairedAuditItem(
            "border_1",
            vsa.ArmOutcome("border_1", "full", '{"ans": "Paris"}', 0.55, finish_reason="stop"),
            vsa.ArmOutcome("border_1", "blind", '{"ans": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("border_1", "occluded", '{"ans": "Paris"}', 0.45, finish_reason="stop"),
        )
    ]
    rep_b = vsa.score_three_arm_audit(borderline, benchmark="borderline_check")
    assert rep_b["paired_evidence_dependence_count"] == 1
    assert rep_b["item_receipts"][0]["occlusion_invariant"] is True
    assert rep_b["evidence_dependent_count"] == 0
    assert rep_b["blind_leak_among_full_correct"] == 0.0

    # Minor 3: _validate_rgb_fill rejects bool, str, bytes
    img = _make_gradient_image(16, 16)
    for bad_fill in (True, False, "128", b"123", (True, 0, 0), ("1", "2", "3")):
        with pytest.raises(ValueError):
            vsa.constant_fill(img, fill_value=bad_fill)  # type: ignore[arg-type]

    # Minor 4: refusal regex has deduplicated alternation and still catches refusal forms
    refusal_re = vsa._get_regexes()[2]
    assert refusal_re.pattern.count(r"be\s+determined") == 1
    assert vsa._is_empty_null_or_refusal_scalar("This value cannot be determined from the page.")
    assert vsa._is_empty_null_or_refusal_scalar("Could not be determined.")
    assert vsa._is_empty_null_or_refusal_scalar("I cannot read the occluded text.")


def test_cap_hit_confound_warning_threshold_and_thinking_separation() -> None:
    """Verify >= 10% cap-hit confound warning triggers cleanly and separates thinking vs non-thinking."""

    def _build_pairs(n: int, cap_hits: int, *, max_new: int, thinking: bool, use_stop_reason: bool = False) -> list[vsa.PairedAuditItem]:
        pairs: list[vsa.PairedAuditItem] = []
        for i in range(n):
            hit = i < cap_hits
            fr = "stop" if (use_stop_reason and not hit) else ("length" if hit else "stop")
            gen = max_new if hit else max(1, max_new - 4)
            f = vsa.ArmOutcome(
                f"ex_{i}",
                "full",
                '{"x": 1}' if not hit else '{"x": ',
                1.0 if not hit else 0.0,
                finish_reason=fr,
                generated_tokens=gen,
                max_new_tokens=max_new,
                reasoning_text="step 1 check doc" if thinking else None,
                thinking_enabled=thinking,
            )
            b = vsa.ArmOutcome(f"ex_{i}", "blind", "{}", 0.0, finish_reason="stop", generated_tokens=2, max_new_tokens=max_new, thinking_enabled=thinking)
            o = vsa.ArmOutcome(f"ex_{i}", "occluded", "{}", 0.0, finish_reason="stop", generated_tokens=2, max_new_tokens=max_new, thinking_enabled=thinking)
            pairs.append(vsa.PairedAuditItem(f"ex_{i}", f, b, o))
        return pairs

    rep_low = vsa.score_three_arm_audit(_build_pairs(20, 1, max_new=256, thinking=False))
    assert math.isclose(rep_low["cap_hit_rate"], 0.05)
    assert rep_low["cap_hit_confound_warning"] is False
    assert rep_low["cap_hit_confound_arms"] == []
    assert rep_low["n_invariance_censored"] == 1
    assert rep_low["n_invariance_valid"] == 19
    assert math.isclose(rep_low["occlusion_invariance_manski_high"], 0.05)

    rep_16 = vsa.score_three_arm_audit(_build_pairs(20, 2, max_new=16, thinking=False))
    assert math.isclose(rep_16["cap_hit_rate"], 0.10)
    assert rep_16["cap_hit_confound_warning"] is True
    assert rep_16["cap_hit_confound_arms"] == ["full"]
    assert "16" in str(rep_16["cap_hit_confound_message"])
    assert rep_16["thinking_mode_summary"]["short_cap_non_thinking_items"] == 2
    assert rep_16["thinking_mode_summary"]["thinking_enabled_items"] == 0
    assert rep_16["n_invariance_censored"] == 2
    assert rep_16["n_invariance_valid"] == 18

    rep_256 = vsa.score_three_arm_audit(_build_pairs(20, 4, max_new=256, thinking=True))
    assert math.isclose(rep_256["cap_hit_rate"], 0.20)
    assert rep_256["cap_hit_confound_warning"] is True
    assert rep_256["thinking_mode_summary"]["thinking_enabled_items"] == 20
    assert rep_256["thinking_mode_summary"]["reasoning_emitted_items"] == 20
    assert rep_256["thinking_mode_summary"]["short_cap_non_thinking_items"] == 0
    assert rep_256["n_invariance_censored"] == 4
    assert rep_256["n_invariance_valid"] == 16

    exact_stop = vsa.ArmOutcome("s1", "full", "ok", 1.0, finish_reason="stop", generated_tokens=16, max_new_tokens=16)
    unspecified_ceil = vsa.ArmOutcome("s2", "full", "ok", 0.0, finish_reason=None, generated_tokens=16, max_new_tokens=16)
    assert exact_stop.is_cap_hit() is False
    assert exact_stop.at_token_ceiling() is True
    assert unspecified_ceil.is_cap_hit() is True


def test_deterministic_image_masking_utilities() -> None:
    """Verify constant_fill, gaussian_noise_fill, and center_or_bbox_occlude determinism & geometry."""
    img = _make_gradient_image(100, 80)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    c1 = vsa.constant_fill(img, fill_value=(128, 128, 128), return_array=True)
    c2 = vsa.constant_fill(img_bytes, fill_value=128, return_array=True)
    assert c1.shape == (80, 100, 3)
    assert np.array_equal(c1, c2)
    assert np.all(c1 == 128)

    g_a = vsa.gaussian_noise_fill(img, seed=42, mean=128.0, std=40.0, return_array=True)
    g_b = vsa.gaussian_noise_fill(img, seed=42, mean=128.0, std=40.0, return_array=True)
    g_c = vsa.gaussian_noise_fill(img, seed=99, mean=128.0, std=40.0, return_array=True)
    assert np.array_equal(g_a, g_b)
    assert not np.array_equal(g_a, g_c)
    assert 20.0 < float(np.std(g_a)) < 60.0

    occ_img, rec = vsa.center_or_bbox_occlude(
        img,
        occlude_fraction=0.5,
        mode="constant",
        fill_value=(0, 0, 0),
        return_receipt=True,
    )
    occ_arr = np.asarray(occ_img)
    orig_arr = np.asarray(img)
    assert 0.48 <= rec["masked_pixel_ratio"] <= 0.52
    assert tuple(occ_arr[40, 50]) == (0, 0, 0)
    assert np.array_equal(occ_arr[0, 0], orig_arr[0, 0])

    occ_n1, rec_n1 = vsa.center_or_bbox_occlude(
        img,
        bboxes=[(0.1, 0.2, 0.5, 0.7)],
        mode="gaussian_noise",
        seed=7,
        return_receipt=True,
    )
    occ_n2, rec_n2 = vsa.center_or_bbox_occlude(
        img,
        bboxes=[(10, 16, 50, 56)],
        mode="gaussian_noise",
        seed=7,
        normalized_bboxes=False,
        return_receipt=True,
    )
    assert rec_n1["pixel_sha256"] == rec_n2["pixel_sha256"]
    assert np.array_equal(np.asarray(occ_n1), np.asarray(occ_n2))
    assert math.isclose(rec_n1["masked_pixel_ratio"], (40 * 40) / (100 * 80), abs_tol=1e-6)


def test_deterministic_text_evidence_masking() -> None:
    """Verify blank, span-based, value-based (with date/number variants), and fraction text masking."""
    doc = (
        "Invoice #INV-9981 issued on 21/03/2023 by Acme Logistics.\n"
        "Total amount due: 16,363 USD.\n"
        "Recipient: Mereana Barlow at 42 Findlay Street.\n"
        "Thank you for your business."
    )

    r_blank = vsa.mask_document_evidence(doc, mode="blank")
    assert r_blank.masked_text == ""
    assert math.isclose(r_blank.masked_char_ratio, 1.0)

    gold = {
        "invoice_id": "INV-9981",
        "issue_date": "2023-03-21",
        "total": 16363,
        "recipient": "Mereana Barlow",
    }
    vals = vsa.extract_evidence_values(gold)
    r_val = vsa.mask_document_evidence(doc, mode="occlude_spans", evidence_values=vals)
    assert "INV-9981" not in r_val.masked_text
    assert "21/03/2023" not in r_val.masked_text
    assert "16,363" not in r_val.masked_text
    assert "Mereana Barlow" not in r_val.masked_text
    assert "Acme Logistics" in r_val.masked_text
    assert r_val.n_spans_masked == 4

    r_span = vsa.mask_document_evidence(doc, mode="occlude_spans", evidence_spans=[(0, 17), (10, 25)])
    assert r_span.n_spans_masked == 1
    assert r_span.masked_spans == ((0, 25),)
    assert r_span.masked_text.startswith("[REDACTED]")

    r_f1 = vsa.mask_document_evidence(doc, mode="occlude_fraction", occlude_fraction=0.5, seed=123)
    r_f2 = vsa.mask_document_evidence(doc, mode="occlude_fraction", occlude_fraction=0.5, seed=123)
    r_f3 = vsa.mask_document_evidence(doc, mode="occlude_fraction", occlude_fraction=0.5, seed=456)
    assert r_f1.sha256 == r_f2.sha256
    assert r_f1.masked_char_ratio >= 0.4
    assert r_f1.masked_text != doc
    assert r_f1.sha256 != r_f3.sha256 or r_f1.masked_spans != r_f3.masked_spans

    r_empty = vsa.mask_document_evidence("", mode="occlude_spans", evidence_values=["foo"])
    assert r_empty.masked_text == ""
    assert r_empty.original_chars == 0
    assert r_empty.masked_char_ratio == 0.0


def test_synthetic_sft_filter_accept_reject_provenance() -> None:
    """Verify synthetic SFT filter rejects blind/occluded shortcuts, cap-hits, and missing outcomes."""
    records = [
        {"id": "sft_good", "prompt": "Extract total", "response": '{"total": 42}'},
        {"id": "sft_blind_leak", "prompt": "What currency?", "response": '{"currency": "USD"}'},
        {"id": "sft_occ_inv", "prompt": "Extract vendor", "response": '{"vendor": "Cafe"}'},
        {"id": "sft_cap_hit", "prompt": "Extract all rows", "response": '{"rows": ['},
        {"id": "sft_missing", "prompt": "No audit row", "response": "{}"},
    ]
    paired = [
        vsa.PairedAuditItem(
            "sft_good",
            vsa.ArmOutcome("sft_good", "full", '{"total": 42}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("sft_good", "blind", '{"total": null}', 0.0, finish_reason="stop"),
            vsa.ArmOutcome("sft_good", "occluded", '{"total": null}', 0.0, finish_reason="stop"),
        ),
        vsa.PairedAuditItem(
            "sft_blind_leak",
            vsa.ArmOutcome("sft_blind_leak", "full", '{"currency": "USD"}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("sft_blind_leak", "blind", '{"currency": "USD"}', 1.0, finish_reason="stop"),
            vsa.ArmOutcome("sft_blind_leak", "occluded", '{"currency": "EUR"}', 0.0, finish_reason="stop"),
        ),
        vsa.PairedAuditItem(
            "sft_occ_inv",
            vsa.ArmOutcome("sft_occ_inv", "full", '{"vendor": "Cafe"}', 0.8, finish_reason="stop"),
            vsa.ArmOutcome("sft_occ_inv", "blind", "{}", 0.0, finish_reason="stop"),
            vsa.ArmOutcome("sft_occ_inv", "occluded", '{"vendor": "Cafe"}', 0.8, finish_reason="stop"),
        ),
        vsa.PairedAuditItem(
            "sft_cap_hit",
            vsa.ArmOutcome("sft_cap_hit", "full", '{"rows": [', 0.0, finish_reason="length", generated_tokens=16, max_new_tokens=16),
            vsa.ArmOutcome("sft_cap_hit", "blind", "{}", 0.0, finish_reason="stop"),
            vsa.ArmOutcome("sft_cap_hit", "occluded", '{"rows": [', 0.0, finish_reason="length", generated_tokens=16, max_new_tokens=16),
        ),
    ]

    acc, rej, receipt = vsa.filter_synthetic_sft_pairs(records, paired, corpus_name="test_sft_v1")
    assert [r["id"] for r in acc] == ["sft_good"]
    assert [r["item_id"] for r in rej] == ["sft_blind_leak", "sft_occ_inv", "sft_cap_hit", "sft_missing"]

    reasons_by_id = {r["item_id"]: set(r["reasons"]) for r in rej}
    assert "blind_shortcut_leak" in reasons_by_id["sft_blind_leak"]
    assert "occlusion_invariant_prediction" in reasons_by_id["sft_occ_inv"]
    assert "occlusion_shortcut_leak" in reasons_by_id["sft_occ_inv"]
    assert "cap_hit_full" in reasons_by_id["sft_cap_hit"]
    assert "invariance_censored" in reasons_by_id["sft_cap_hit"]
    assert "occlusion_invariant_prediction" not in reasons_by_id["sft_cap_hit"]
    assert "missing_audit_outcome" in reasons_by_id["sft_missing"]

    decisions_by_id = {d["item_id"]: d for d in receipt["decisions"]}
    assert decisions_by_id["sft_cap_hit"]["invariance_censored"] is True
    assert decisions_by_id["sft_cap_hit"]["occlusion_invariant"] is None

    assert receipt["total_records"] == 5
    assert receipt["accepted_records"] == 1
    assert receipt["rejected_records"] == 4
    assert math.isclose(receipt["accept_rate"], 0.2)
    assert len(receipt["provenance_sha256"]) == 64

    _, _, receipt2 = vsa.filter_synthetic_sft_pairs(records, paired, corpus_name="test_sft_v1")
    assert receipt["provenance_sha256"] == receipt2["provenance_sha256"]


def test_empty_and_invalid_edge_cases() -> None:
    """Verify empty/zero-item handling and fail-closed validation on malformed inputs."""
    empty_rep = vsa.score_three_arm_audit([], benchmark="empty_suite")
    assert empty_rep["n_items"] == 0
    assert empty_rep["empty_input"] is True
    assert empty_rep["paired_evidence_dependence_rate"] == 0.0
    assert empty_rep["paired_net_score_drop"] == 0.0
    assert empty_rep["conditional_evidence_reliance"] is None
    assert empty_rep["blind_leak_among_full_correct"] is None
    assert empty_rep["occlusion_invariance_rate"] is None
    assert empty_rep["occlusion_invariance_manski_low"] is None
    assert empty_rep["occlusion_invariance_manski_high"] is None
    assert empty_rep["blind_leak_rate_ci95"] == [0.0, 1.0]
    assert empty_rep["occlusion_invariance_rate_ci95"] == [0.0, 1.0]
    assert empty_rep["net_evidence_dependence"] == 0.0
    assert empty_rep["cap_hit_confound_warning"] is False

    acc, rej, rec = vsa.filter_synthetic_sft_pairs([], [], corpus_name="empty_sft")
    assert acc == [] and rej == []
    assert rec["total_records"] == 0
    assert rec["accept_rate"] == 0.0

    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "invalid_arm", "a", 1.0)
    with pytest.raises(ValueError):
        vsa.ArmOutcome("x", "full", "a", float("nan"))
    with pytest.raises(ValueError):
        vsa.pair_arm_outcomes(
            [vsa.ArmOutcome("a", "full", "x", 1.0)],
            [vsa.ArmOutcome("b", "blind", "x", 0.0)],
            [vsa.ArmOutcome("a", "occluded", "x", 0.0)],
        )
    with pytest.raises(ValueError):
        vsa.center_or_bbox_occlude(_make_gradient_image(10, 10), occlude_fraction=0.0)
    with pytest.raises(ValueError):
        vsa.select_shortcut_audit_indices(-1)
    with pytest.raises(ValueError):
        vsa.select_shortcut_audit_indices(10, fraction=0.0)
    with pytest.raises(ValueError):
        vsa.select_shortcut_audit_indices(10, min_items=-1)
    with pytest.raises(ValueError):
        vsa.clopper_pearson_ci(-1, 10)
    with pytest.raises(ValueError):
        vsa.clopper_pearson_ci(11, 10)
    with pytest.raises(ValueError):
        vsa.clopper_pearson_ci(1, 10, alpha=0.0)
    with pytest.raises(ValueError):
        vsa.clopper_pearson_ci(1, 10, alpha=1.0)
    with pytest.raises(ValueError):
        vsa.score_three_arm_audit([], score_collapse_tol=-0.1)
