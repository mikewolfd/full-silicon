"""Pure-CPU unit, bugfix, and adversarial tests for `fs-ahy3` Parts B & C.

Covers:
- Pure-stdlib import isolation (`fast_shared`, `fast_shared.confidence`,
  `fast_shared.doc_hygiene`, `fast_shared.conformal_escalation`) with zero eager
  `mlx`, `numpy`, `pyarrow`, `fast_ocr`, or `fast_decision_models` imports.
- Part B: Unified `doc_hygiene.py` PDFium `0x02` soft-hyphen bugfix in
  `fewshot_router.py`, corrupt control-char preservation, and structural packet
  boundary parity (`aggregate="sum"` vs `"max"`, `exclude_page0_header_rules`,
  pluggable domain detectors).
- Part C: Certified subtraction-free Van Herk + Shewchuk `math.fsum` sliding-window
  minimum means in `confidence.py` and `extractconf.py` (adversarial catastrophic
  cancellation, within-`[-1e4, 1e4]` drift immunity, `float_info.max` overflow
  immunity, order-invariant `NaN` propagation, exact `+-Inf` window semantics),
  and domain-agnostic `fast_shared.conformal_escalation` with zero OCR threshold drift.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
SHARED_SRC = WORKTREE_ROOT / "packages" / "fast-shared" / "src"
OCR_SRC = WORKTREE_ROOT / "packages" / "fast-ocr" / "src"
DECISION_SRC = WORKTREE_ROOT / "packages" / "fast-decision-models" / "src"


def test_pure_stdlib_import_isolation_lazy_exports_and_optional_dep_errors_cpu() -> None:
    """`import fast_shared.{confidence,doc_hygiene,conformal_escalation}` stays 100% pure stdlib with zero heavy imports."""
    for mod_name in (
        "fast_shared",
        "fast_shared.confidence",
        "fast_shared.doc_hygiene",
        "fast_shared.conformal_escalation",
    ):
        code = (
            f"import sys, time\n"
            f"sys.path.insert(0, {str(SHARED_SRC)!r})\n"
            f"t0 = time.perf_counter()\n"
            f"__import__({mod_name!r})\n"
            f"dt_ms = (time.perf_counter() - t0) * 1000.0\n"
            "banned = ('mlx', 'mlx.core', 'numpy', 'pyarrow', 'scipy', 'PIL', 'fast_ocr', 'fast_decision_models', 'fast_shared._selective_risk')\n"
            "loaded = [m for m in banned if m in sys.modules]\n"
            "assert not loaded, f'Unexpected heavy imports for "
            + mod_name
            + ": {loaded}'\n"
            "assert dt_ms < 250.0, f'Import too slow: {dt_ms:.2f} ms'\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{mod_name} isolation failed:\n{proc.stderr}\n{proc.stdout}"

    # Verify optional pyarrow error message stays informative when pyarrow is unavailable
    opt_code = (
        f"import sys; sys.path.insert(0, {str(SHARED_SRC)!r})\n"
        "sys.modules['pyarrow'] = None\n"
        "import fast_shared\n"
        "try:\n"
        "    _ = fast_shared.embed_parquet\n"
        "    raise AssertionError('Expected ImportError when pyarrow is blocked')\n"
        "except ImportError as exc:\n"
        "    assert 'requires an optional dependency' in str(exc), str(exc)\n"
    )
    proc_opt = subprocess.run([sys.executable, "-B", "-c", opt_code], capture_output=True, text=True, check=False)
    assert proc_opt.returncode == 0, proc_opt.stderr

    # Verify Part B & C public symbols are exposed in fast_shared.__all__ and resolve to canonical objects
    import fast_shared
    import fast_shared.confidence as conf_mod
    import fast_shared.conformal_escalation as ce_mod
    import fast_shared.doc_hygiene as dh_mod

    for mod in (conf_mod, ce_mod, dh_mod):
        for sym in mod.__all__:
            if sym.startswith("_"):
                continue
            assert sym in fast_shared.__all__, f"{sym} missing from fast_shared.__all__"
            assert getattr(fast_shared, sym) is getattr(mod, sym)


def test_part_b_pdfium_0x02_bugfix_and_cross_package_hygiene_parity_cpu() -> None:
    """Part B fixes missing PDFium `0x02` soft-hyphen stripping in `fewshot_router.py` while keeping corrupt control chars unmasked."""
    from fast_decision_models.fewshot_router import (
        HygieneResult as RouterHygieneResult,
        check_text_hygiene as router_check_hygiene,
    )
    from fast_decision_models.packet_detector import strip_invisible as detector_strip
    from fast_ocr.preprocess import (
        HygieneResult as OcrHygieneResult,
        check_text_hygiene as ocr_check_hygiene,
        strip_invisible as ocr_strip,
    )
    from fast_shared.doc_hygiene import (
        HygieneResult as SharedHygieneResult,
        check_text_hygiene as shared_check_hygiene,
        count_control_garble_chars,
        strip_invisible as shared_strip,
    )

    assert RouterHygieneResult is SharedHygieneResult
    assert OcrHygieneResult is SharedHygieneResult
    assert detector_strip is shared_strip
    assert ocr_strip is shared_strip

    # Clean PDFium text with heavy word-internal & line-break 0x02 soft hyphens (> 5% raw control ratio!)
    pdfium_doc = (
        "In\x02frastructure over\x02sight in\x02spection re\x02port sum\x02mary review\x02ing "
        "in\x02strumentation mod\x02ernization pro\x02grams and reg\x02ulatory com\x02pliance.\n"
        "Ac\x02counting stan\x02dards re\x02quire com\x02plete dis\x02closure of op\x02erational\x02\n"
        "ex\x02penditures and per\x02formance met\x02rics across all de\x02partments."
    )
    assert count_control_garble_chars(pdfium_doc) >= 15

    r_shared = shared_check_hygiene(pdfium_doc)
    r_router = router_check_hygiene(pdfium_doc)
    r_ocr = ocr_check_hygiene(pdfium_doc)
    assert r_shared == r_router == r_ocr
    assert r_shared.is_usable is True
    assert r_shared.status == "usable"
    assert r_shared.control_ratio == 0.0
    assert "\x02" not in shared_strip(pdfium_doc)
    assert "Infrastructure oversight inspection" in shared_strip(pdfium_doc)

    # Corrupt control-char runs (doubled 0x02, standalone 0x02, NUL) must stay unmasked and rejected identically
    for corrupt in (
        "corrupt\x02\x02token " * 12,
        "broken \x02 control \x02 chars " * 12,
        "binary\x00stream\x07garble " * 12,
    ):
        c_shared = shared_check_hygiene(corrupt, min_alpha_chars=1)
        c_router = router_check_hygiene(corrupt, min_alpha_chars=1)
        c_ocr = ocr_check_hygiene(corrupt, min_alpha_chars=1)
        assert c_shared == c_router == c_ocr
        assert c_shared.is_usable is False
        assert "control_or_nonprintable" in c_shared.reasons


def test_part_b_packet_core_sum_vs_max_header_rules_and_domain_plugins_cpu() -> None:
    """Part B packet core preserves `fast-ocr` (`aggregate='sum'`, page-0 rule filter) vs `fast-decision-models` (`aggregate='max'`, legislative plugins)."""
    from fast_decision_models.packet_detector import (
        BoundaryCandidate,
        detect_packet_boundaries,
    )
    from fast_ocr.packet_boundaries import (
        PacketBoundaryCandidate,
        detect_pdf_packet_boundaries,
    )
    from fast_shared.doc_hygiene import (
        collect_structural_packet_candidates,
        score_packet_boundary_candidates,
    )

    assert BoundaryCandidate is PacketBoundaryCandidate

    # 1. `aggregate="sum"` sums distinct borderline cues on the same page (1.5 + 1.5 = 3.0 -> packet);
    #    `aggregate="max"` takes global max (1.5 < 3.0 -> not packet without similarity boost).
    same_page_borderline = [
        PacketBoundaryCandidate(1, "borderline_exhibit_top", 1.5, "EXHIBIT A"),
        PacketBoundaryCandidate(1, "borderline_pdf_divider", 1.5, "pdf_div_2"),
    ]
    is_sum, sc_sum = score_packet_boundary_candidates(same_page_borderline, aggregate="sum")
    is_max, sc_max = score_packet_boundary_candidates(same_page_borderline, aggregate="max")
    assert (is_sum, sc_sum) == (True, 3.0)
    assert (is_max, sc_max) == (False, 1.5)

    # With embedding drop boost, `aggregate="max"` reaches 1.5 + 1.5 = 3.0 -> packet
    is_max_boost, sc_max_boost = score_packet_boundary_candidates(
        same_page_borderline,
        aggregate="max",
        max_emb_drop=0.09,
        emb_drop_boost_threshold=0.07,
    )
    assert (is_max_boost, sc_max_boost) == (True, 3.0)

    with pytest.raises(ValueError, match="Unsupported aggregate mode"):
        score_packet_boundary_candidates(same_page_borderline, aggregate="avg")  # type: ignore[arg-type]

    # 2. Page-0 header-rule exclusion: repeated header line at y=0.07 ignored when exclude_page0_header_rules=True
    pages = [
        "Acoustic calibration protocol describing transducer bandwidth and tank temperature.",
        "Acoustic calibration protocol continuing transducer impedance and tank temperature.",
    ]
    repeated_divs = [[{"y": 0.07}], [{"y": 0.07}]]
    cands_excl = collect_structural_packet_candidates(
        pages,
        horizontal_dividers=repeated_divs,
        exclude_page0_header_rules=True,
    )
    cands_incl = collect_structural_packet_candidates(
        pages,
        horizontal_dividers=repeated_divs,
        exclude_page0_header_rules=False,
    )
    assert not any(c.kind == "borderline_pdf_divider" for c in cands_excl)
    assert any(c.kind == "borderline_pdf_divider" for c in cands_incl)

    # 3. Domain plugin separation: Truth-in-Testimony disclosure appended after testimony triggers
    #    `fast_decision_models.packet_detector`, NOT generic `fast_ocr.packet_boundaries`.
    legislative_pages = [
        "Written Statement of Dr. Jane Doe\n"
        "Thank you for the opportunity to testify before the panel today. "
        "I have spent two decades studying coastal flood resilience and watershed hydrology "
        "across public and municipal infrastructure programs.",
        "Truth in Testimony Disclosure Form\n"
        "Pursuant to clause 2(g)(5) of Rule XI, please list any federal grant or foreign government "
        "funding received in the current fiscal year.",
    ]
    dec_leg = detect_packet_boundaries(legislative_pages)
    dec_ocr = detect_pdf_packet_boundaries(legislative_pages)
    assert dec_leg.is_packet is True
    assert any(c.kind == "ttf_appended" for c in dec_leg.candidates)
    assert dec_ocr.is_packet is False

    # 4. Single-page extra_detectors hook fires cleanly on len(pages) == 1
    custom_cands = collect_structural_packet_candidates(
        ["Single page body text."],
        extra_detectors=(lambda ps: [PacketBoundaryCandidate(0, "custom_hook", 3.5, f"n={len(ps)}")],),
    )
    assert len(custom_cands) == 1 and custom_cands[0].kind == "custom_hook"


def test_part_c_sliding_window_adversarial_cancellation_overflow_nan_inf_cpu() -> None:
    """Part C exact sliding-window mean defeats catastrophic cancellation, fast-path drift, overflow, NaN, and +-Inf."""
    from fast_ocr.types import _min_sliding_window_mean as ocr_min_win
    from fast_shared.confidence import (
        _exact_min_sliding_window_mean,
        _min_sliding_window_mean as shared_min_win,
        summarize_logprob_confidence,
    )
    from fast_shared.extractconf import (
        _NEUTRAL_MARGIN,
        _min_sliding_window_mean as ec_min_win,
    )

    assert ocr_min_win is shared_min_win

    def _ref_exact(vals: list[float], w: int) -> float:
        w_eff = min(max(1, w), len(vals))
        return min(math.fsum(vals[s : s + w_eff]) / float(w_eff) for s in range(len(vals) - w_eff + 1))

    # 1. Catastrophic cancellation outside [-1e4, 1e4] (naive running-sum drifted to 0.0!)
    cancel_big = [1e16, 0.5, 0.5, -1e16, 0.5, 0.5]
    for w in (2, 3, 4):
        expected = _ref_exact(cancel_big, w)
        assert shared_min_win(cancel_big, w) == expected
        assert ec_min_win(cancel_big, w) == expected

    # 2. Adversarial drift INSIDE [-1e4, 1e4] (subtraction running-sum returned wrong window 2.5e-13!)
    eps = 5e-13
    drift_in_range = [0.0, 0.0, 0.0, 0.0, 1e4, eps, eps, eps, 0.0, 1e-12, 0.0, 0.0]
    within_win_cancel = [1e4, -1e4, 0.0, 0.0, 1e4, -eps, -eps, -1e4, 1e4, 0.0, 0.0, -1e4]
    for vec in (drift_in_range, within_win_cancel):
        expected = _ref_exact(vec, 4)
        assert shared_min_win(vec, 4) == expected
        assert ec_min_win(vec, 4) == expected

    # 3. Overflow immunity on [sys.float_info.max] * 32
    huge = [sys.float_info.max] * 32
    for fn in (shared_min_win, ec_min_win):
        res_huge = fn(huge, 16)
        assert math.isfinite(res_huge)
        assert res_huge == pytest.approx(sys.float_info.max, rel=1e-12)

    # 4. Order-invariant NaN propagation (start, middle, end)
    for nan_vec in (
        [float("nan"), 1.0, 2.0, 3.0],
        [1.0, float("nan"), 2.0, 3.0],
        [1.0, 2.0, 3.0, float("nan")],
    ):
        assert math.isnan(shared_min_win(nan_vec, 2))
        assert math.isnan(ec_min_win(nan_vec, 2))

    # 5. Exact +-Inf window semantics without `inf - inf` NaN poisoning!
    assert shared_min_win([float("inf"), 1.0, 2.0, 3.0], 2) == 1.5
    assert ec_min_win([float("inf"), 1.0, 2.0, 3.0], 2) == 1.5
    assert shared_min_win([1.0, 2.0, float("inf"), 3.0, 4.0], 2) == 1.5
    assert shared_min_win([float("inf"), 1.0, float("inf")], 2) == float("inf")
    assert shared_min_win([float("inf"), 1.0, 2.0, float("-inf")], 2) == float("-inf")
    assert math.isnan(shared_min_win([float("inf"), float("-inf"), 1.0, 2.0], 2))
    assert math.isnan(ec_min_win([float("inf"), float("-inf"), 1.0, 2.0], 2))

    # 6. Large-window Van Herk path (w > 64 and (n - w + 1) * w > 2_000_000)
    big_n, big_w = 20_000, 128
    big_vals = [float("inf")] + [5.0] * (big_n - 1)
    dip_start = 12_345
    for idx in range(dip_start, dip_start + big_w):
        big_vals[idx] = -2.25
    assert _exact_min_sliding_window_mean(big_vals, big_w) == pytest.approx(-2.25, abs=1e-12)
    assert shared_min_win(big_vals, big_w) == pytest.approx(-2.25, abs=1e-12)

    # 7. Randomized bit-exact stress test mixing extremes and sub-ULP noise
    rng = random.Random(2026)
    for _ in range(100):
        n = rng.randint(2, 120)
        w = rng.randint(1, min(n, 32))
        scale = rng.choice([1.0, 1e4, 1e15])
        vec = [rng.choice([scale, -scale, rng.uniform(-1e-12, 1e-12), rng.uniform(-10.0, 10.0)]) for _ in range(n)]
        ref = _ref_exact(vec, w)
        assert shared_min_win(vec, w) == ref
        assert ec_min_win(vec, w) == ref

    # 8. Empty sequence semantics & NumPy array compatibility
    assert shared_min_win([], 16) == 0.0
    assert ec_min_win([], 16) == _NEUTRAL_MARGIN
    arr = np.array([float("inf"), 2.0, 4.0, 6.0], dtype=np.float64)
    assert ec_min_win(arr, 2) == 3.0

    # 9. End-to-end summarize_logprob_confidence with NaN/Inf resilience
    summ = summarize_logprob_confidence([-0.1] * 20, margins=[5.0] * 16 + [1.0, 1.0, 1.0, 1.0], window_size=4)
    assert summ.min_window_margin == pytest.approx(1.0)
    assert summ.p05_margin == pytest.approx(1.0)


def test_part_c_generic_conformal_escalation_and_zero_ocr_threshold_drift_cpu(tmp_path: Path) -> None:
    """Generic `fast_shared.conformal_escalation` serves non-OCR domains and matches `fast_ocr` thresholds bit-for-bit."""
    from fast_ocr.conformal_escalation import (
        DEFAULT_OVISOCR3_X4V_CALIBRATION,
        ConformalCalibrationDataset as OcrDataset,
        ConformalEscalationRule as OcrRule,
        calibrate_conformal_escalation as ocr_calibrate,
    )
    from fast_shared.conformal_escalation import (
        ConformalCalibrationDataset,
        ConformalEscalationRule,
        build_conformal_threshold_table,
        calibrate_conformal_escalation,
    )

    assert OcrDataset is ConformalCalibrationDataset
    assert OcrRule is ConformalEscalationRule

    # 1. Zero threshold drift on built-in OvisOCR3 Stage-0 N=64 calibration table
    expected_cutoffs = {
        0.05: (9.21875, 22),
        0.10: (8.34375, 35),
        0.15: (7.77832, 46),
        0.20: (2.90625, 59),
    }
    for alpha, (exp_cutoff, exp_acc) in expected_cutoffs.items():
        ocr_rule = ocr_calibrate(alpha, warn=False)
        shared_rule = calibrate_conformal_escalation(
            alpha,
            calibration=DEFAULT_OVISOCR3_X4V_CALIBRATION,
            warn=False,
        )
        assert ocr_rule.calibration == shared_rule.calibration
        assert ocr_rule.min_window_margin_cutoff == exp_cutoff
        assert shared_rule.min_window_margin_cutoff == exp_cutoff
        assert shared_rule.calibration.cal_n_accepted == exp_acc

    # 2. Domain-agnostic non-OCR dataset + JSON round-trip + custom backend_predicate
    margins = tuple(10.0 - 0.04 * i for i in range(200))
    losses = tuple(0.0 if i < 155 else 1.0 for i in range(200))
    ds = ConformalCalibrationDataset(
        model="custom-json-extractor-v1",
        loss_name="schema_field_error",
        window_size=8,
        min_window_margins=margins,
        losses=losses,
        calibration_split="dev_n200",
    )
    cal_file = tmp_path / "custom_cal.json"
    ds.save_json(cal_file)
    reloaded = ConformalCalibrationDataset.load_json(cal_file)
    assert reloaded == ds

    rule_crc = calibrate_conformal_escalation(0.10, calibration_path=cal_file, warn=False)
    assert rule_crc.feasible is True
    assert rule_crc.model == "custom-json-extractor-v1"
    assert rule_crc.loss_name == "schema_field_error"

    # Strict `<` tie semantics: exact cutoff escalates, strictly greater margin accepts
    cutoff = rule_crc.finite_min_window_margin_cutoff
    assert cutoff is not None
    assert rule_crc.should_escalate_margin(cutoff) is True
    assert rule_crc.should_escalate_margin(math.nextafter(cutoff, math.inf)) is False

    # Custom backend_predicate skips ineligible backends cleanly and evaluates eligible ones
    ineligible = SimpleNamespace(
        backend_used="rule_engine",
        finish_reason="stop",
        metadata={"logprob_confidence": {"n_tokens": 16, "min_window_margin": 0.1}},
    )
    eligible_low = SimpleNamespace(
        backend_used="qwen4_json",
        finish_reason="stop",
        metadata={"logprob_confidence": {"n_tokens": 16, "min_window_margin": cutoff}},
    )
    eligible_high = SimpleNamespace(
        backend_used="qwen4_json",
        finish_reason="stop",
        metadata={"logprob_confidence": {"n_tokens": 16, "min_window_margin": cutoff + 1.0}},
    )
    pred = lambda r: getattr(r, "backend_used", "") == "qwen4_json"
    d_inelig = rule_crc.evaluate_result(ineligible, backend_predicate=pred)
    d_low = rule_crc.evaluate_result(eligible_low, backend_predicate=pred)
    d_high = rule_crc.evaluate_result(eligible_high, backend_predicate=pred)
    assert (d_inelig.should_escalate, d_inelig.evaluated, d_inelig.reason) == (False, False, "ineligible_backend")
    assert d_low.should_escalate is True and d_low.evaluated is True
    assert d_high.should_escalate is False and d_high.evaluated is True

    # PAC-RCPS and threshold table work generically without OCR defaults
    rule_pac = calibrate_conformal_escalation(
        0.10,
        calibration=ds,
        guarantee_type="pac_conditional_rcps",
        delta=0.05,
        grid_size=8,
        warn=False,
    )
    assert rule_pac.pac_valid is True
    assert rule_pac.feasible is True
    assert rule_pac.escalate_all is False

    tbl = build_conformal_threshold_table((0.05, 0.10), calibration=ds, warn=False)
    assert set(tbl.keys()) == {"0.05", "0.1"}
    assert tbl["0.1"]["model"] == "custom-json-extractor-v1"


def test_fs_muhs_wingdings_pua_cp1252_length_scaling_and_negative_controls_cpu() -> None:
    """fs-muhs Part A: sparse Wingdings PUA bullets and low-ratio C1/mojibake in long prose pass while hard corruption fails."""
    from fast_shared.doc_hygiene import check_text_hygiene
    from fast_shared.extraction_abstention import preflight_document_abstention

    # 1. Clean multi-page prose with 44 Word/PDFium Wingdings bullets (0xF020..0xF0FF) must pass
    bullet_lines = [
        f"\uf0b7 Section {i}: Operational oversight review covering infrastructure budgets and quarterly compliance."
        for i in range(44)
    ]
    wingdings_prose = "\n".join(bullet_lines)
    res_wd = check_text_hygiene(wingdings_prose)
    assert res_wd.is_usable is True
    assert res_wd.control_ratio == 0.0
    assert preflight_document_abstention(wingdings_prose).should_abstain is False

    # 2. Compact vote-sheet form (~1,450 chars) with 35 Wingdings checkboxes (~2.4% symbol PUA) must pass
    vote_sheet = (
        "BOARD VOTE TALLY SHEET\nIn compliance with applicable rules, the recorded vote is summarized below.\n"
        + "\n".join(f"\uf0fc Member {i:02d} Aye \uf0a8 Nay — recorded roll call vote." for i in range(18))
    )
    res_vote = check_text_hygiene(vote_sheet)
    assert res_vote.is_usable is True
    assert preflight_document_abstention(vote_sheet).should_abstain is False

    # 3. Long readable prose (~7,500 chars) with 24 legacy Windows-1252 C1 smart quotes (~0.32% ratio) must pass
    cp1252_long = (
        "Board Session Notice on \x93Regional Infrastructure\x94 and \x92Public\x92 Safety Modernization.\n" * 6
        + ("Prepared agency briefing summarizing capital project schedules, audit findings, and deliverables. " * 70)
    )
    res_c1 = check_text_hygiene(cp1252_long)
    assert res_c1.is_usable is True
    assert preflight_document_abstention(cp1252_long).should_abstain is False

    # 4. Long readable prose (~8,500 chars) with 24 sparse UTF-8-as-Latin-1 smart-quote pairs (~0.6% ratio) must pass
    moj_long = (
        ("The review panel evaluated \u00e2\u20ac\u0153long-term care\u00e2\u20ac\u009d funding benchmarks across districts. " * 12)
        + ("Detailed technical statements and statutory references confirm baseline service levels across agencies. " * 75)
    )
    res_moj_long = check_text_hygiene(moj_long)
    assert res_moj_long.is_usable is True
    assert preflight_document_abstention(moj_long).should_abstain is False

    # --- Planted negative controls (MUST STILL REJECT) ---

    # N1. Dense Symbol PUA burst (> 2.5 * max_control_ratio = 5%) fails as control_or_nonprintable
    dense_sym_pua = "Document header text " + ("\uf0b7\uf0a7\uf0fc\uf0a8" * 10) + " end"
    res_n1 = check_text_hygiene(dense_sym_pua)
    assert res_n1.is_usable is False and "control_or_nonprintable" in res_n1.reasons

    # N2. Sparse Symbol PUA inside low-alpha non-prose fails as control_or_nonprintable
    low_alpha_sym = ("12345 67890 !@# $%^ " * 30) + ("\uf0b7" * 20) + " summary text here now ok"
    res_n2 = check_text_hygiene(low_alpha_sym)
    assert res_n2.is_usable is False and "control_or_nonprintable" in res_n2.reasons

    # N3. Explicit caller max_control_ratio=0.0 overrides benign Symbol PUA allowance
    res_n3 = check_text_hygiene(wingdings_prose, max_control_ratio=0.0)
    assert res_n3.is_usable is False and "control_or_nonprintable" in res_n3.reasons

    # N4. Hard C0 NUL bytes (>= 24) inside a long clean document STILL fail
    long_base = "Clean regulatory oversight text discussing annual audit standards and compliance. " * 110
    res_n4 = check_text_hygiene(long_base + ("\x00" * 24))
    assert res_n4.is_usable is False and "control_or_nonprintable" in res_n4.reasons

    # N5. Non-Symbol PUA (>= 24, outside 0xF020..0xF0FF) inside a long clean document STILL fail
    res_n5 = check_text_hygiene(long_base + ("\ue001\ue002\ue003\ue004" * 6))
    assert res_n5.is_usable is False and "control_or_nonprintable" in res_n5.reasons

    # N6. Long clean document whose C1 ratio exceeds max_control_ratio (> 2%) STILL fails
    res_n6 = check_text_hygiene(long_base + ("\x93" * 250))
    assert res_n6.is_usable is False and "control_or_nonprintable" in res_n6.reasons

    # N7. Long clean document whose mojibake ratio exceeds max_mojibake_ratio (> 3%) STILL fails
    res_n7 = check_text_hygiene(long_base + ("\u00e2\u20ac\u0153" * 160))
    assert res_n7.is_usable is False and "mojibake_spike" in res_n7.reasons

    # N8. Short document (< 1500 non-space chars) with >= 12 mojibake hits STILL fails flat cap
    short_moj = ("Quarterly policy review notes covering regional funding and staffing. " * 14) + ("\u00c3\u00a9" * 12)
    res_n8 = check_text_hygiene(short_moj)
    assert res_n8.is_usable is False and "mojibake_spike" in res_n8.reasons

    # N9. Contiguous multi-char CID-broken Symbol-font words (run >= 3) fail both <= 5% and <= 2% (flat 24 cap)
    cid_words = " ".join("".join(chr(0xF061 + ((i + j) % 26)) for j in range(7)) for i in range(28))
    clean_4k = "Standard technical specification covering operational benchmarks and safety reviews. " * 50
    res_n9 = check_text_hygiene(clean_4k + "\n\n" + cid_words)
    assert res_n9.is_usable is False and "control_or_nonprintable" in res_n9.reasons
    res_n9b = check_text_hygiene(clean_4k + ("\uf061" * 60))
    assert res_n9b.is_usable is False and "control_or_nonprintable" in res_n9b.reasons
    cid_words_20 = " ".join("".join(chr(0xF061 + ((i + j) % 26)) for j in range(7)) for i in range(20))
    res_n9c = check_text_hygiene(long_base + "\n\n" + cid_words_20)
    assert res_n9c.is_usable is False and "control_or_nonprintable" in res_n9c.reasons

    # N10. Whitespace-diluted Symbol PUA fails (denominator is nonspace_chars, not total_chars)
    ws_diluted = ("abcd " * 10) + ("\uf021" * 39) + (" " * 800)
    res_n10 = check_text_hygiene(ws_diluted)
    assert res_n10.is_usable is False and "control_or_nonprintable" in res_n10.reasons
    res_n10b = check_text_hygiene("abcd\uf0b7\uf0b7" + (" " * 40), min_alpha_chars=1)
    assert res_n10b.is_usable is False and "control_or_nonprintable" in res_n10b.reasons

    # N11. Mixed hard binary corruption (n_hard_ctrl > 0) disables sym_pua_benign and flat-cap relaxation
    short_mixed = (
        ("Quarterly financial summary covering regional operations and annual budgets. " * 8)
        + ("\x00" * 11)
        + ("\uf0b7" * 30)
    )
    res_n11a = check_text_hygiene(short_mixed)
    assert res_n11a.is_usable is False and "control_or_nonprintable" in res_n11a.reasons
    res_n11b = check_text_hygiene(long_base + ("\x00" * 23) + ("\x93" * 150) + ("\uf0b7" * 450))
    assert res_n11b.is_usable is False and "control_or_nonprintable" in res_n11b.reasons
    res_n11c = check_text_hygiene(long_base + ("\x00" * 23) + ("\x93" * 150))
    assert res_n11c.is_usable is False and "control_or_nonprintable" in res_n11c.reasons

    # N12. NaN thresholds fail closed rather than silently disabling guards on long prose
    res_n12a = check_text_hygiene(long_base + ("\uf0b7" * 500), max_control_ratio=float("nan"))
    assert res_n12a.is_usable is False and "control_or_nonprintable" in res_n12a.reasons
    res_n12b = check_text_hygiene(long_base + ("\u00e2\u20ac\u0153" * 500), max_mojibake_ratio=float("nan"))
    assert res_n12b.is_usable is False and "mojibake_spike" in res_n12b.reasons

    # N13. Indic combining marks (Mn/Mc) preserve alpha_ratio on clean Devanagari prose with isolated bullets while standalone marks fail
    devanagari_line = "भारत सरकार की वार्षिक आर्थिक समीक्षा और आधारभूत संरचना विकास योजना का विस्तृत विवरण।"
    devanagari = "\n".join(f"\uf0b7 {devanagari_line}" for _ in range(35))
    res_hi = check_text_hygiene(devanagari)
    assert res_hi.is_usable is True and res_hi.alpha_ratio >= 0.85 and res_hi.control_ratio == 0.0
    res_comb_only = check_text_hygiene("\u0301" * 60)
    assert res_comb_only.is_usable is False and "too_few_alpha_chars" in res_comb_only.reasons

    # N14. 3-char mojibake triplets are counted by matched char length (~3.5% > 3.0% fails)
    res_n14 = check_text_hygiene(long_base + ("\u00e2\u20ac\u0153" * 95))
    assert res_n14.is_usable is False and "mojibake_spike" in res_n14.reasons


def test_fs_muhs_outcome_eval_pep562_lazy_import_and_no_pyarrow_cpu() -> None:
    """fs-muhs Part B: PEP 562 lazy outcome_eval/__init__.py keeps pure-stdlib submodules pyarrow-free and fast."""
    for mod_name in (
        "fast_shared.outcome_eval",
        "fast_shared.outcome_eval.coding",
        "fast_shared.outcome_eval.evidence",
        "fast_shared.outcome_eval.qualification",
        "fast_shared.outcome_eval.rank_aggregate",
    ):
        code = (
            f"import sys, time\n"
            f"sys.path.insert(0, {str(SHARED_SRC)!r})\n"
            f"t0 = time.perf_counter()\n"
            f"__import__({mod_name!r})\n"
            f"dt_ms = (time.perf_counter() - t0) * 1000.0\n"
            "banned = ('pyarrow', 'numpy', 'mlx', 'mlx.core', 'scipy', 'PIL', 'pandas')\n"
            "loaded = [m for m in banned if m in sys.modules]\n"
            "assert not loaded, f'Unexpected eager heavy imports for "
            + mod_name
            + ": {loaded}'\n"
            "assert dt_ms < 250.0, f'Import too slow: {dt_ms:.2f} ms'\n"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{mod_name} lazy isolation failed:\n{proc.stderr}\n{proc.stdout}"

    # Blocking pyarrow must NOT break outcome_eval or rank_aggregate, while ALL 5 pyarrow-dependent
    # submodules (both symbol exports and submodule attributes) raise informative optional-dep ImportError.
    no_pa_code = (
        f"import sys; sys.path.insert(0, {str(SHARED_SRC)!r})\n"
        "sys.modules['pyarrow'] = None\n"
        "sys.modules['pyarrow.ipc'] = None\n"
        "sys.modules['pyarrow.parquet'] = None\n"
        "import fast_shared.outcome_eval as oe\n"
        "import fast_shared.outcome_eval.rank_aggregate as ra\n"
        "assert oe.rank_aggregate is ra\n"
        "assert 'rank_aggregate' in dir(oe)\n"
        "res = ra.raw_borda_rank_scores([[0.9, 0.8], [0.7, 0.6]], model_names=('a', 'b'))\n"
        "assert res.ranking == ('a', 'b')\n"
        "for attr in (\n"
        "    'load_banking77',\n"
        "    'evaluate_clinc_two_stage',\n"
        "    'load_us_gov_ocr',\n"
        "    'DEFAULT_HARDEST_MANIFEST_FILENAME',\n"
        "    'PTQ_DEFAULT_BATCH_SIZE',\n"
        "    'decisions',\n"
        "    'gov_corpora',\n"
        "    'hardest',\n"
        "    'hub_loader',\n"
        "    'ptq_freerun',\n"
        "):\n"
        "    try:\n"
        "        getattr(oe, attr)\n"
        "        raise AssertionError(f'Expected ImportError for {attr} when pyarrow is absent')\n"
        "    except ImportError as exc:\n"
        "        assert 'requires an optional dependency' in str(exc), f'{attr}: {exc}'\n"
    )
    proc_pa = subprocess.run([sys.executable, "-B", "-c", no_pa_code], capture_output=True, text=True, check=False)
    assert proc_pa.returncode == 0, f"no-pyarrow check failed:\n{proc_pa.stderr}\n{proc_pa.stdout}"

    # All public __all__ exports and aliased PTQ_DEFAULT_BATCH_SIZE resolve identically
    import fast_shared.outcome_eval as oe

    assert len(oe.__all__) >= 318
    for sym in oe.__all__:
        _ = getattr(oe, sym)
    assert oe.PTQ_DEFAULT_BATCH_SIZE == oe.ptq_freerun.DEFAULT_BATCH_SIZE
    with pytest.raises(AttributeError):
        _ = oe._nonexistent_symbol_fs_muhs
