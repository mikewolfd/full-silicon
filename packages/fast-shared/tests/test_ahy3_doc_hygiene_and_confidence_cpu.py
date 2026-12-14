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
