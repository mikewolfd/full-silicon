"""Pure-CPU unit tests for `fs-m03c` Split-Conformal Risk Control (`Split-CRC`) OvisOCR3 escalation."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Sequence

from PIL import Image
import pytest

from fast_ocr.cli import _build_ocr_from_args, build_parser, main as cli_main
from fast_ocr.conformal_escalation import (
    CONFORMAL_CALIBRATION_SCHEMA_VERSION,
    CONFORMAL_SCORE_NAME,
    DEFAULT_CONFORMAL_CALIBRATION_SOURCE,
    DEFAULT_CONFORMAL_DELTA,
    DEFAULT_CONFORMAL_GRID_SIZE,
    DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    DEFAULT_CONFORMAL_LOSS_NAME,
    DEFAULT_CONFORMAL_MODEL,
    DEFAULT_CONFORMAL_WINDOW_SIZE,
    DEFAULT_OVISOCR3_X4V_CALIBRATION,
    VALID_CONFORMAL_GUARANTEE_TYPES,
    ConformalCalibrationDataset,
    build_conformal_rcps_candidate_thresholds,
    build_conformal_threshold_table,
    calibrate_conformal_escalation,
    validate_conformal_delta,
    validate_conformal_grid_size,
    validate_conformal_guarantee_type,
    validate_target_unescalated_risk,
)
from fast_ocr.pipeline import (
    DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
    AutoOCRPipeline,
    FastOCR,
    ocr_parquet,
)
from fast_ocr.types import OCRResult, OCRTimings
from fast_shared.croq import calibrate_scrc_pac, calibrate_scrc_pac_dkw, calibrate_split_crc


def _make_result(
    page_index: int,
    text: str,
    *,
    min_window_margin: float | None = 9.0,
    mean_margin: float = 10.5,
    low_conf_frac: float = 0.01,
    mean_logprob: float = -0.02,
    n_tokens: int = 128,
    backend_used: str = "ovis:ovisocr3_x4v",
    finish_reason: str = "stop",
    include_conf: bool = True,
    rotation_applied_cw: int = 0,
) -> OCRResult:
    meta: dict[str, Any] = {}
    if include_conf:
        conf: dict[str, Any] = {
            "n_tokens": int(n_tokens),
            "mean_logprob": float(mean_logprob),
            "low_conf_frac": float(low_conf_frac),
            "mean_margin": float(mean_margin),
            "window_size": 16,
        }
        if min_window_margin is not None:
            conf["min_window_margin"] = min_window_margin
        meta["logprob_confidence"] = conf
    return OCRResult(
        text=text,
        raw_text=text,
        backend_used=backend_used,
        page_index=int(page_index),
        output_format="markdown",
        table_mode="hybrid",
        rotation_applied_cw=int(rotation_applied_cw),
        timings=OCRTimings(decode_ms=4.0, total_ms=8.0, generated_tokens=max(0, int(n_tokens))),
        finish_reason=finish_reason,
        metadata=meta,
    )


def test_shipped_stage0_table_provenance_and_exact_split_crc_parity_cpu() -> None:
    """Built-in Stage-0 N=64 calibration table matches `fast_shared.croq.calibrate_split_crc` bit-for-bit."""
    ds = DEFAULT_OVISOCR3_X4V_CALIBRATION
    assert ds.model == DEFAULT_CONFORMAL_MODEL == "OvisOCR3-x4v"
    assert ds.score_name == CONFORMAL_SCORE_NAME == "neg_min_window_margin"
    assert ds.loss_name == DEFAULT_CONFORMAL_LOSS_NAME == "binary_err_lt_085"
    assert ds.window_size == DEFAULT_CONFORMAL_WINDOW_SIZE == 16
    assert ds.bound_b == 1.0
    assert ds.strict_lt is True
    assert ds.n_cal == 64
    assert int(round(sum(ds.losses))) == 16
    assert ds.empirical_loss_rate == pytest.approx(0.25)

    expected = {
        0.05: (-9.21875, 9.21875, 22),
        0.10: (-8.34375, 8.34375, 35),
        0.15: (-7.77832, 7.77832, 46),
        0.20: (-2.90625, 2.90625, 59),
    }
    for alpha, (exp_lam, exp_cutoff, exp_acc) in expected.items():
        t0 = time.perf_counter()
        rule = calibrate_conformal_escalation(alpha)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        direct = calibrate_split_crc(ds.cal_scores, ds.losses, alpha=alpha, bound_b=1.0)
        assert rule.calibration == direct
        assert rule.threshold_kind == "finite"
        assert rule.threshold == exp_lam
        assert rule.min_window_margin_cutoff == exp_cutoff
        assert rule.finite_min_window_margin_cutoff == exp_cutoff
        assert rule.calibration.cal_n_accepted == exp_acc
        assert rule.feasible is True
        assert rule.calibration_source == DEFAULT_CONFORMAL_CALIBRATION_SOURCE
        assert elapsed_ms < 50.0
        # RFC 8259 strict JSON audit payload
        encoded = json.dumps(rule.summary_dict(), allow_nan=False)
        assert json.loads(encoded)["min_window_margin_cutoff"] == exp_cutoff

    # Arbitrary alpha grid parity against calibrate_split_crc
    for a_pct in (1, 2, 7, 12, 18, 25, 30, 50, 99):
        alpha = a_pct / 100.0
        rule = calibrate_conformal_escalation(alpha)
        direct = calibrate_split_crc(ds.cal_scores, ds.losses, alpha=alpha, bound_b=1.0)
        assert rule.calibration == direct

    table = build_conformal_threshold_table((0.05, 0.10, 0.15, 0.20))
    assert set(table.keys()) == {"0.05", "0.1", "0.15", "0.2"}
    assert table["0.1"]["threshold"] == -8.34375
    assert table["0.1"]["min_window_margin_cutoff"] == 8.34375

    # P2 #4: `str(rule.alpha)` prevents 6-sig-fig key collision (0.1 vs 0.10000001)
    fine_table = build_conformal_threshold_table((0.1, 0.10000001))
    assert set(fine_table.keys()) == {"0.1", "0.10000001"}


def test_exact_strict_lt_tie_sign_flip_semantics_cpu() -> None:
    """Exact ties at `-min_window_margin == hat_lam` MUST escalate; +1 ULP above cutoff MUST accept."""
    # Real Stage-0 tie: 8.34375 appears twice (one 0, one 1) and is the exact alpha=0.10 cutoff.
    rule_10 = calibrate_conformal_escalation(0.10)
    assert rule_10.threshold == -8.34375
    assert rule_10.min_window_margin_cutoff == 8.34375

    tie_mwm = 8.34375
    just_above = math.nextafter(tie_mwm, math.inf)
    just_below = math.nextafter(tie_mwm, -math.inf)

    assert rule_10.should_escalate_margin(tie_mwm) is True
    assert rule_10.should_escalate_margin(just_below) is True
    assert rule_10.should_escalate_margin(just_above) is False

    dec_tie = rule_10.evaluate_result(_make_result(0, "tie", min_window_margin=tie_mwm))
    assert dec_tie.should_escalate is True
    assert dec_tie.evaluated is True
    assert "<=" in dec_tie.reason
    assert dec_tie.score == -tie_mwm

    dec_above = rule_10.evaluate_result(_make_result(1, "above", min_window_margin=just_above))
    assert dec_above.should_escalate is False
    assert dec_above.evaluated is True

    # Signed zero boundary: calibration threshold lam_hat == 0.0 -> mwm in {0.0, -0.0} MUST escalate!
    ds_zero = ConformalCalibrationDataset(
        model="synthetic",
        min_window_margins=(2.0, 1.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0),
        losses=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    # n=10, B=1 -> (0 + 1)/11 = 0.0909 <= 0.15 < (1 + 1)/11 = 0.1818 => hat_lam = 0.0 (normalized +0.0)
    rule_zero = ds_zero.calibrate(0.15)
    assert rule_zero.threshold_kind == "finite"
    assert rule_zero.threshold == 0.0
    assert math.copysign(1.0, rule_zero.threshold) == 1.0
    assert rule_zero.min_window_margin_cutoff == 0.0
    assert math.copysign(1.0, rule_zero.min_window_margin_cutoff) == 1.0
    assert "-0.0" not in json.dumps(rule_zero.summary_dict(), allow_nan=False)
    assert rule_zero.should_escalate_margin(0.0) is True
    assert rule_zero.should_escalate_margin(-0.0) is True
    assert rule_zero.should_escalate_margin(math.nextafter(0.0, math.inf)) is False
    assert rule_zero.should_escalate_margin(math.nextafter(0.0, -math.inf)) is True

    # Exact +B/(n+1) boundary feasibility: n=9, B=1.0 -> 1/(9+1) = 0.10
    ds_n9 = ConformalCalibrationDataset(
        model="synthetic",
        min_window_margins=(5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.4, 0.3, 0.2),
        losses=(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
    )
    rule_feas = ds_n9.calibrate(0.10)
    assert rule_feas.feasible is True
    assert rule_feas.threshold_kind == "finite"
    assert rule_feas.min_window_margin_cutoff == 0.5
    assert rule_feas.should_escalate_margin(0.5) is True
    assert rule_feas.should_escalate_margin(math.nextafter(0.5, math.inf)) is False

    rule_infeas = ds_n9.calibrate(math.nextafter(0.10, 0.0))
    assert rule_infeas.feasible is False
    assert rule_infeas.threshold_kind == "neg_inf"
    assert rule_infeas.escalate_all is True
    assert rule_infeas.should_escalate_margin(100.0) is True


def test_infeasible_alpha_fail_closed_and_pos_inf_and_edge_cases_cpu() -> None:
    """`alpha < B/(n+1)` fails closed (`neg_inf` escalate-all); `pos_inf` accepts finite; NaN/missing fail closed."""
    # alpha = 0.01 < 1/65 -> infeasible -> fail-closed escalate-all
    rule_infeas = calibrate_conformal_escalation(0.01)
    assert rule_infeas.feasible is False
    assert rule_infeas.min_n_required == 99
    assert rule_infeas.threshold_kind == "neg_inf"
    assert rule_infeas.threshold is None
    assert rule_infeas.escalate_all is True
    assert rule_infeas.escalate_none is False
    assert rule_infeas.min_window_margin_cutoff == float("inf")
    assert rule_infeas.finite_min_window_margin_cutoff is None
    assert rule_infeas.should_escalate_margin(1000.0) is True
    assert rule_infeas.should_escalate_margin(float("inf")) is True
    assert rule_infeas.should_escalate_margin(None) is True
    # P2 #3: bool rejection runs even under `neg_inf` escalate_all
    with pytest.raises(ValueError, match="bool"):
        rule_infeas.should_escalate_margin(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        rule_infeas.should_escalate_margin(False)  # type: ignore[arg-type]

    # Even a super-confident Ovis page or 0-token Ovis page escalates when escalate_all is active,
    # while native/apple-vision pages are NOT evaluated or escalated.
    dec_ovis = rule_infeas.evaluate_result(_make_result(0, "clean", min_window_margin=15.0))
    assert dec_ovis.evaluated is True and dec_ovis.should_escalate is True
    dec_empty_infeas = rule_infeas.evaluate_result(_make_result(1, "", min_window_margin=0.0, n_tokens=0))
    assert dec_empty_infeas.evaluated is True and dec_empty_infeas.should_escalate is True
    dec_native = rule_infeas.evaluate_result(_make_result(2, "native", backend_used="native"))
    assert dec_native.evaluated is False and dec_native.should_escalate is False
    dec_vision = rule_infeas.evaluate_result(_make_result(3, "vision", backend_used="apple-vision:accurate:b1"))
    assert dec_vision.evaluated is False and dec_vision.should_escalate is False
    # Strict RFC 8259 JSON serializability under neg_inf
    json.dumps(rule_infeas.summary_dict(), allow_nan=False)
    json.dumps(dec_ovis.to_dict(), allow_nan=False)

    # alpha = 0.30 >= (16 + 1) / 65 -> pos_inf (escalate none for finite margins)
    rule_pos = calibrate_conformal_escalation(0.30)
    assert rule_pos.feasible is True
    assert rule_pos.threshold_kind == "pos_inf"
    assert rule_pos.threshold is None
    assert rule_pos.escalate_none is True
    assert rule_pos.min_window_margin_cutoff == float("-inf")
    assert rule_pos.finite_min_window_margin_cutoff is None
    assert rule_pos.should_escalate_margin(0.001) is False
    assert rule_pos.should_escalate_margin(-10.0) is False
    assert rule_pos.should_escalate_margin(float("nan")) is True
    assert rule_pos.should_escalate_margin(None) is True
    json.dumps(rule_pos.summary_dict(), allow_nan=False)

    # Finite rule edge cases: NaN, missing metadata, missing min_window_margin, truncation, empty n_tokens=0
    rule_15 = calibrate_conformal_escalation(0.15)
    assert rule_15.evaluate_result(_make_result(0, "nan", min_window_margin=float("nan"))).should_escalate is True
    assert rule_15.evaluate_result(_make_result(1, "no_conf", include_conf=False)).should_escalate is True
    assert rule_15.evaluate_result(_make_result(2, "no_mwm", min_window_margin=None)).should_escalate is True
    assert rule_15.evaluate_result(_make_result(3, "trunc", min_window_margin=12.0, finish_reason="length")).should_escalate is True
    assert rule_15.evaluate_result(_make_result(4, "loop", min_window_margin=12.0, finish_reason="loop")).should_escalate is True
    assert rule_15.evaluate_result(_make_result(5, "", min_window_margin=0.0, n_tokens=0)).should_escalate is False
    assert rule_15.evaluate_result(_make_result(6, "neg_inf", min_window_margin=float("-inf"))).should_escalate is True
    assert rule_15.evaluate_result(_make_result(7, "pos_inf", min_window_margin=float("inf"))).should_escalate is False
    with pytest.raises(ValueError, match="bool"):
        rule_15.should_escalate_margin(True)  # type: ignore[arg-type]

    # P1 #1: `n_tokens` guard only exempts genuine non-bool integer <= 0; malformed values fail CLOSED
    def _make_raw_nt_result(raw_nt: Any) -> OCRResult:
        return OCRResult(
            text="sample",
            raw_text="sample",
            backend_used="ovis:ovisocr3_x4v",
            page_index=0,
            metadata={"logprob_confidence": {"n_tokens": raw_nt, "min_window_margin": 11.0}},
        )

    dec_nt_zero = rule_15.evaluate_result(_make_raw_nt_result(0))
    assert dec_nt_zero.should_escalate is False and dec_nt_zero.reason == "empty_confidence_metadata"
    dec_nt_zero_f = rule_15.evaluate_result(_make_raw_nt_result(0.0))
    assert dec_nt_zero_f.should_escalate is False and dec_nt_zero_f.reason == "empty_confidence_metadata"
    dec_nt_pos_f = rule_15.evaluate_result(_make_raw_nt_result(64.0))
    assert dec_nt_pos_f.should_escalate is False and dec_nt_pos_f.reason.startswith("conformal_split_crc_accepted")

    for bad_nt in (None, False, True, "abc", "0", float("nan"), float("inf"), float("-inf"), 1.5, -0.5):
        dec_bad = rule_15.evaluate_result(_make_raw_nt_result(bad_nt))
        assert dec_bad.evaluated is True
        assert dec_bad.should_escalate is True
        assert dec_bad.reason == "conformal_invalid_n_tokens"


def test_custom_calibration_json_roundtrip_and_validation_cpu(tmp_path: Path) -> None:
    """Custom calibration JSON supports lossless round-trip, `cal_scores` alias, and strict validation."""
    dst = tmp_path / "stage0_copy.json"
    DEFAULT_OVISOCR3_X4V_CALIBRATION.save_json(dst)
    loaded = ConformalCalibrationDataset.load_json(dst)
    assert loaded == DEFAULT_OVISOCR3_X4V_CALIBRATION
    assert calibrate_conformal_escalation(0.10, calibration_path=dst).threshold == -8.34375

    # Custom JSON using `cal_scores` + `cal_losses` with non-unit bound_b=2.0
    custom_path = tmp_path / "custom_scores.json"
    custom_payload = {
        "schema_version": CONFORMAL_CALIBRATION_SCHEMA_VERSION,
        "model": "custom-ovis-model",
        "score_name": CONFORMAL_SCORE_NAME,
        "loss_name": "weighted_err",
        "window_size": 16,
        "bound_b": 2.0,
        "strict_lt": True,
        "n_cal": 10,
        "cal_scores": [-9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, -0.5],
        "cal_losses": [0.0, 0.0, 0.0, 0.5, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0],
    }
    custom_path.write_text(json.dumps(custom_payload), encoding="utf-8")
    rule = calibrate_conformal_escalation(0.25, calibration_path=custom_path)
    # (sum_lt + 2.0) / 11 <= 0.25 => sum_lt <= 0.75 -> accepts up to score -5.0 (sum=0.5), stops at -4.0!
    assert rule.threshold_kind == "finite"
    assert rule.threshold == -4.0
    assert rule.min_window_margin_cutoff == 4.0
    assert rule.model == "custom-ovis-model"
    assert rule.bound_b == 2.0
    assert rule.should_escalate_margin(4.0) is True
    assert rule.should_escalate_margin(4.0001) is False

    # Validation error checks
    with pytest.raises(FileNotFoundError):
        ConformalCalibrationDataset.load_json(tmp_path / "missing.json")
    with pytest.raises(ValueError, match="schema_version"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "schema_version": 2})
    with pytest.raises(ValueError, match="strict_lt"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "strict_lt": False})
    with pytest.raises(ValueError, match="score_name"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "score_name": "p05_margin"})
    with pytest.raises(ValueError, match="n_cal"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "n_cal": 99})
    with pytest.raises(ValueError, match="outside"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "cal_losses": [3.0] + [0.0] * 9})
    with pytest.raises(ValueError, match="Inconsistent"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "min_window_margins": [1.0] * 10})
    with pytest.raises(ValueError, match="both"):
        calibrate_conformal_escalation(0.10, calibration=loaded, calibration_path=dst)

    # P2 #5: reject non-int / bool / float for int fields and non-str (e.g. None) for str fields
    for bad_ver in (1.0, 1.5, True, False, "1", None):
        with pytest.raises(ValueError, match="schema_version"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "schema_version": bad_ver})
    for bad_ncal in (10.0, 10.5, True, False, "10", None):
        with pytest.raises(ValueError, match="n_cal"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "n_cal": bad_ncal})
    for bad_win in (16.0, 16.5, True, False, "16", None, 0):
        with pytest.raises(ValueError, match="window_size"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "window_size": bad_win})
    for bad_bound in (True, False, None, "1.0", 0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="bound_b"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "bound_b": bad_bound})
    for str_field in ("model", "loss_name", "score_name", "calibration_split", "notes", "prompt_mode", "source"):
        for bad_str in (None, 123, True, ["x"]):
            with pytest.raises(ValueError, match=str_field):
                ConformalCalibrationDataset.from_dict({**custom_payload, str_field: bad_str})

    for bad_alpha in (0.0, -0.05, 1.0, 1.2, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            validate_target_unescalated_risk(bad_alpha)  # type: ignore[arg-type]


def test_backward_compatibility_when_target_unescalated_risk_unset_cpu() -> None:
    """When `target_unescalated_risk=None`, pipeline & CLI defaults are 100% unchanged and zero MLX is imported."""
    sig = inspect.signature(AutoOCRPipeline.__init__).parameters
    assert sig["target_unescalated_risk"].default is None
    assert sig["conformal_calibration_path"].default is None

    default_ocr = FastOCR()
    assert default_ocr.target_unescalated_risk is None
    assert default_ocr.conformal_calibration_path is None
    assert default_ocr.conformal_escalation_rule is None
    assert default_ocr.last_conformal_escalation_summary is None
    assert default_ocr.qwen4_min_window_margin_threshold == pytest.approx(
        DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN
    )
    assert default_ocr.confidence_escalate_min_window_margin == pytest.approx(
        DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN
    )

    seen_kw: list[dict[str, Any]] = []

    class _FakeOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            seen_kw.append(dict(kw))
            return [
                _make_result(0, "p0", min_window_margin=5.0),
                _make_result(1, "p1", min_window_margin=1.5),
            ]

    imgs = [Image.new("RGB", (32, 32), "white") for _ in range(2)]
    ocr = FastOCR(backend="ovis", ovis_engine=_FakeOvis())
    outs = ocr.ocr_images(imgs)
    assert [r.text for r in outs] == ["p0", "p1"]
    assert all("conformal_escalation" not in r.metadata for r in outs)
    assert "collect_logprob_confidence" not in seen_kw[0]
    assert ocr.last_conformal_escalation_summary is None
    assert ocr.last_qwen4_escalation_summary is None

    # Standalone `import fast_ocr` + calibration must NOT eagerly import `mlx`
    src_dir = Path(__file__).resolve().parents[1] / "src"
    sub_code = (
        "import sys\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        "import fast_ocr\n"
        "r = fast_ocr.calibrate_conformal_escalation(0.10)\n"
        "assert r.threshold == -8.34375\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", sub_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_cli_flags_max_error_rate_and_conformal_calibration_cpu(tmp_path: Path) -> None:
    """CLI parses `--max-error-rate` and `--conformal-calibration`, rejects invalid alphas, and wires `FastOCR`."""
    parser = build_parser()

    # Unset -> 100% legacy default
    args_def = parser.parse_args(["run", "doc.png", "--escalate-qwen4"])
    assert args_def.max_error_rate is None
    assert args_def.conformal_calibration is None
    ocr_def = _build_ocr_from_args(args_def)
    assert ocr_def.conformal_escalation_rule is None
    assert ocr_def.qwen4_min_window_margin_threshold == pytest.approx(2.5)

    # Valid --max-error-rate on run, bench, and parquet
    for argv in (
        ["run", "doc.png", "--escalate-qwen4", "--max-error-rate", "0.10"],
        ["bench", "doc.png", "--max-error-rate", "0.10"],
        ["parquet", "in.parquet", "out.parquet", "--max-error-rate", "0.10"],
    ):
        parsed = parser.parse_args(argv)
        assert parsed.max_error_rate == pytest.approx(0.10)
        built = _build_ocr_from_args(parsed)
        assert built.conformal_escalation_rule is not None
        assert built.conformal_escalation_rule.threshold == -8.34375
        assert built.qwen4_min_window_margin_threshold == pytest.approx(8.34375)

    # Custom calibration JSON via CLI
    custom_path = tmp_path / "custom_cal.json"
    ConformalCalibrationDataset(
        model="custom-cli",
        min_window_margins=(10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0),
        losses=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
    ).save_json(custom_path)
    args_custom = parser.parse_args(
        ["run", "doc.png", "--escalate-qwen4", "--max-error-rate", "0.15", "--conformal-calibration", str(custom_path)]
    )
    ocr_custom = _build_ocr_from_args(args_custom)
    assert ocr_custom.conformal_escalation_rule is not None
    assert ocr_custom.conformal_escalation_rule.model == "custom-cli"
    # n=10, alpha=0.15 -> (0 + 1)/11 = 0.0909 <= 0.15 < 2/11 => lam = -4.0, cutoff = 4.0
    assert ocr_custom.conformal_escalation_rule.threshold == -4.0
    assert ocr_custom.conformal_escalation_rule.min_window_margin_cutoff == 4.0

    # Non-positive / non-finite / malformed --max-error-rate values rejected at parse time with SystemExit(2)
    for bad in ("0", "0.0", "-0.05", "nan", "inf", "-inf", "abc"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["run", "doc.png", "--max-error-rate", bad])
        assert exc_info.value.code == 2

    # Values >= 1.0 without --conformal-calibration (built-in bound_b=1.0) rejected by cli_main / _build_ocr_from_args
    for bad_unit in ("1", "1.0", "1.5"):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["run", "doc.png", "--max-error-rate", bad_unit])
        assert exc_info.value.code == 2
        with pytest.raises(ValueError, match="--max-error-rate"):
            _build_ocr_from_args(parser.parse_args(["run", "doc.png", "--max-error-rate", bad_unit]))

    # Dimensional --max-error-rate in (1.0, bound_b) passes cleanly with custom --conformal-calibration JSON
    dim_path = tmp_path / "custom_b25.json"
    ConformalCalibrationDataset(
        model="custom-b25",
        bound_b=2.5,
        min_window_margins=tuple(12.0 - 0.1 * i for i in range(40)),
        losses=tuple(0.0 if i < 30 else 2.5 for i in range(40)),
    ).save_json(dim_path)
    args_dim = parser.parse_args(
        [
            "run",
            "doc.png",
            "--max-error-rate",
            "1.5",
            "--conformal-calibration",
            str(dim_path),
            "--conformal-guarantee",
            "score_sdr_ebh",
        ]
    )
    ocr_dim = _build_ocr_from_args(args_dim)
    assert ocr_dim.conformal_escalation_rule is not None
    assert ocr_dim.conformal_escalation_rule.guarantee_type == "score_sdr_ebh"
    assert ocr_dim.conformal_escalation_rule.alpha == pytest.approx(1.5)
    assert ocr_dim.conformal_escalation_rule.bound_b == pytest.approx(2.5)
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        _build_ocr_from_args(
            parser.parse_args(
                [
                    "run",
                    "doc.png",
                    "--max-error-rate",
                    "2.5",
                    "--conformal-calibration",
                    str(dim_path),
                    "--conformal-guarantee",
                    "score_sdr_ebh",
                ]
            )
        )

    # --conformal-calibration without --max-error-rate rejected cleanly
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["run", "doc.png", "--conformal-calibration", str(custom_path)])
    assert exc_info.value.code == 2
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        FastOCR(conformal_calibration_path=custom_path)


def test_end_to_end_pipeline_conformal_qwen4_and_dpi_escalation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `FastOCR` conformal escalation honors exact ties, sequential handoff, `neg_inf`, `pos_inf`, and DPI retry."""
    events: list[str] = []
    seen_ovis_kw: list[dict[str, Any]] = []

    class _FakeOvis:
        def __init__(self, margins: Sequence[float]) -> None:
            self._margins = list(margins)

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            events.append("ovis_run")
            seen_ovis_kw.append(dict(kw))
            return [
                _make_result(i, f"ovis_p{i}", min_window_margin=m)
                for i, m in enumerate(self._margins)
            ]

        def close(self) -> None:
            events.append("ovis_closed")

    class _FakeQwen4:
        model_name = "Qwen4-35B-A3B-test"
        last_mtp_stats = None

        def __init__(self, model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events.append("qwen4_loaded")

        def __enter__(self) -> _FakeQwen4:
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("qwen4_closed")

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            events.append("qwen4_ocr_single")
            return SimpleNamespace(text="QWEN4_SINGLE", prompt_tokens=64, completion_tokens=12, finish_reason="stop")

        def ocr_images_batch(self, imgs: Sequence[Any], **_kw: Any) -> list[Any]:
            events.append(f"qwen4_ocr_batch_{len(imgs)}")
            return [
                SimpleNamespace(
                    text=f"QWEN4_FIXED_{j}",
                    prompt_tokens=64,
                    completion_tokens=16,
                    finish_reason="stop",
                )
                for j in range(len(imgs))
            ]

    imgs = [Image.new("RGB", (32, 32), "white") for _ in range(3)]

    # 1. alpha=0.10 (cutoff=8.34375): p0=math.nextafter(8.34375,+inf) accepted; p1=8.34375 exact tie & p2=2.0 escalated!
    ocr = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([math.nextafter(8.34375, math.inf), 8.34375, 2.0]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.10,
    )
    outs = ocr.ocr_images(imgs)
    assert seen_ovis_kw[-1].get("collect_logprob_confidence") is True
    assert events.index("ovis_closed") < events.index("qwen4_loaded")
    assert outs[0].text == "ovis_p0" and outs[0].backend_used.startswith("ovis:")
    assert outs[0].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs[1].text == "QWEN4_FIXED_0" and outs[1].backend_used == "qwen4_vlm:Qwen4-35B-A3B-test"
    assert outs[1].metadata["conformal_escalation"]["should_escalate"] is True
    assert outs[1].metadata["qwen4_vlm_escalation"]["escalated"] is True
    assert outs[2].text == "QWEN4_FIXED_1" and outs[2].backend_used == "qwen4_vlm:Qwen4-35B-A3B-test"
    assert ocr.last_qwen4_escalation_summary is not None
    assert ocr.last_qwen4_escalation_summary["escalated_indices"] == [1, 2]
    assert ocr.last_qwen4_escalation_summary["conformal"]["threshold"] == -8.34375
    json.dumps(ocr.last_qwen4_escalation_summary, allow_nan=False)

    # 2. alpha=0.30 (pos_inf): zero pages escalated -> NEVER releases Ovis and NEVER loads Qwen4!
    events.clear()
    ocr_pos = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([1.0, 2.0, 3.0]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.30,
    )
    outs_pos = ocr_pos.ocr_images(imgs)
    assert [r.text for r in outs_pos] == ["ovis_p0", "ovis_p1", "ovis_p2"]
    assert "ovis_closed" not in events and "qwen4_loaded" not in events
    assert ocr_pos.last_qwen4_escalation_summary is not None
    assert ocr_pos.last_qwen4_escalation_summary["escalated_count"] == 0

    # 3. alpha=0.01 (neg_inf infeasible): fail-closed escalates ALL 3 Ovis pages even with huge margins!
    events.clear()
    ocr_infeas = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([12.0, 11.5, 10.9]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.01,
    )
    outs_infeas = ocr_infeas.ocr_images(imgs)
    assert [r.text for r in outs_infeas] == ["QWEN4_FIXED_0", "QWEN4_FIXED_1", "QWEN4_FIXED_2"]
    assert ocr_infeas.last_qwen4_escalation_summary is not None
    assert ocr_infeas.last_qwen4_escalation_summary["escalated_indices"] == [0, 1, 2]
    assert ocr_infeas.last_qwen4_escalation_summary["conformal"]["threshold_kind"] == "neg_inf"

    # 4. Metadata-only mode (`escalate_qwen4=False`, `target_unescalated_risk=0.10`): tags decisions without Qwen4
    events.clear()
    ocr_meta = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([9.5, 8.34375, 4.0]),
        escalate_qwen4=False,
        target_unescalated_risk=0.10,
    )
    outs_meta = ocr_meta.ocr_images(imgs)
    assert [r.text for r in outs_meta] == ["ovis_p0", "ovis_p1", "ovis_p2"]
    assert [r.metadata["conformal_escalation"]["should_escalate"] for r in outs_meta] == [False, True, True]
    assert ocr_meta.last_conformal_escalation_summary is not None
    assert ocr_meta.last_conformal_escalation_summary["escalated_indices"] == [1, 2]
    assert ocr_meta.last_qwen4_escalation_summary is None

    # 5. PDF confidence DPI escalation (`confidence_escalate_dpi=300` + `target_unescalated_risk=0.10`)
    render_calls: list[list[int]] = []

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [int(i) for i in (page_indices or [])]
        render_calls.append(idxs)
        return [Image.new("RGB", (32, 32), "white") for _ in idxs], idxs, 1.0

    class _FakeRetryOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [_make_result(int(idx), f"DPI_RETRIED_{idx}", min_window_margin=11.0) for idx in kw["page_indices"]]

    pipe_dpi = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeRetryOvis(),
    )
    monkeypatch.setattr(pipe_dpi, "_render_pdf_subset", _fake_render)
    dpi_outs = pipe_dpi._maybe_escalate_low_confidence_pdf_pages(
        tmp_path / "dummy.pdf",
        [
            _make_result(0, "p0_ok", min_window_margin=9.0),
            _make_result(1, "p1_tie", min_window_margin=8.34375),
            _make_result(2, "p2_native", min_window_margin=0.5, backend_used="native"),
        ],
        base_dpi=180,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert render_calls == [[1]]
    assert dpi_outs[0].text == "p0_ok"
    assert dpi_outs[1].text == "DPI_RETRIED_1"
    conf_esc_meta = dpi_outs[1].metadata["confidence_escalation"]
    assert conf_esc_meta["conformal_escalation"]["should_escalate"] is True
    assert conf_esc_meta["conformal_target_unescalated_risk"] == pytest.approx(0.10)
    assert conf_esc_meta["conformal_min_window_margin_cutoff"] == pytest.approx(8.34375)
    assert conf_esc_meta["conformal_threshold_kind"] == "finite"
    assert "threshold_mean_logprob" not in conf_esc_meta
    assert dpi_outs[2].text == "p2_native"


def test_pdf_raster_dpi_retry_precedes_conformal_and_qwen4_escalation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #2: `_run_raster_pdf_pages` runs 300-DPI retry BEFORE conformal/Qwen4 across `ovis` and `auto` (`adaptive_resolution=False`)."""
    dummy_pdf = tmp_path / "scan.pdf"

    # Case A: `backend="ovis"`, `escalate_qwen4=True` — page 1 recovers at 300 DPI (must NOT hit Qwen4),
    # page 2 stays below cutoff at 300 DPI (escalates to Qwen4 AFTER 300-DPI retry).
    events: list[str] = []

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [0, 1, 2] if page_indices is None else [int(i) for i in page_indices]
        events.append(f"render_{dpi}:{idxs}")
        return [Image.new("RGB", (32, 32), "white") for _ in idxs], idxs, 1.0

    class _FakeTwoStageOvis:
        def __init__(self) -> None:
            self.call_num = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.call_num += 1
            idxs = [int(i) for i in kw["page_indices"]]
            events.append(f"ovis_{self.call_num}:{idxs}")
            if self.call_num == 1:
                margins = {0: 10.0, 1: 5.0, 2: 4.0}
                return [_make_result(i, f"ovis180_p{i}", min_window_margin=margins[i]) for i in idxs]
            # 300-DPI retry: page 1 clears cutoff (>8.34375), page 2 remains below cutoff
            retry_margins = {1: 10.5, 2: 6.0}
            return [_make_result(i, f"ovis300_p{i}", min_window_margin=retry_margins[i]) for i in idxs]

        def close(self) -> None:
            events.append("ovis_closed")

    class _FakeQwen4:
        model_name = "Qwen4-35B-A3B-test"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events.append("qwen4_loaded")

        def __enter__(self) -> _FakeQwen4:
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("qwen4_closed")

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            events.append("qwen4_ocr_single")
            return SimpleNamespace(text="QWEN4_P2", prompt_tokens=64, completion_tokens=10, finish_reason="stop")

    pipe_a = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        escalate_qwen4=True,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeTwoStageOvis(),
        qwen4_engine_factory=_FakeQwen4,
    )
    monkeypatch.setattr(pipe_a, "_render_pdf_subset", _fake_render)
    outs_a = pipe_a._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert events.index("render_300:[1, 2]") < events.index("ovis_closed") < events.index("qwen4_loaded")
    assert outs_a[0].text == "ovis180_p0" and outs_a[0].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs_a[1].text == "ovis300_p1"
    assert outs_a[1].metadata["confidence_escalation"]["triggered"] is True
    assert "threshold_mean_logprob" not in outs_a[1].metadata["confidence_escalation"]
    assert outs_a[1].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs_a[1].metadata["conformal_escalation"]["min_window_margin"] == pytest.approx(10.5)
    assert outs_a[2].text == "QWEN4_P2" and outs_a[2].backend_used == "qwen4_vlm:Qwen4-35B-A3B-test"
    assert outs_a[2].initial_raw_text == "ovis180_p2"
    superseded = outs_a[2].attempts[0]
    assert superseded["raw_text"] == "ovis300_p2"
    assert superseded["attempts"][0]["raw_text"] == "ovis180_p2"
    assert pipe_a.last_qwen4_escalation_summary is not None
    assert pipe_a.last_qwen4_escalation_summary["escalated_indices"] == [2]

    # Case B: `backend="ovis"`, `escalate_qwen4=True`, ALL flagged pages recover at 300 DPI -> Qwen4 NEVER loads!
    events.clear()

    class _FakeFullRecoveryOvis:
        def __init__(self) -> None:
            self.call_num = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.call_num += 1
            idxs = [int(i) for i in kw["page_indices"]]
            if self.call_num == 1:
                return [_make_result(i, f"ovis180_p{i}", min_window_margin=10.0 if i == 0 else 4.0) for i in idxs]
            return [_make_result(i, f"ovis300_p{i}", min_window_margin=10.5) for i in idxs]

        def close(self) -> None:
            events.append("ovis_closed")

    pipe_b = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        escalate_qwen4=True,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeFullRecoveryOvis(),
        qwen4_engine_factory=_FakeQwen4,
    )
    monkeypatch.setattr(pipe_b, "_render_pdf_subset", _fake_render)
    outs_b = pipe_b._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert "ovis_closed" not in events and "qwen4_loaded" not in events
    assert [r.text for r in outs_b] == ["ovis180_p0", "ovis300_p1", "ovis300_p2"]
    assert all(r.metadata["conformal_escalation"]["should_escalate"] is False for r in outs_b)
    assert pipe_b.last_qwen4_escalation_summary is not None
    assert pipe_b.last_qwen4_escalation_summary["escalated_count"] == 0

    # Case C: `backend="ovis"`, `escalate_qwen4=False` -> post-300-DPI conformal metadata & summary are fresh!
    pipe_c = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        escalate_qwen4=False,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeFullRecoveryOvis(),
    )
    monkeypatch.setattr(pipe_c, "_render_pdf_subset", _fake_render)
    outs_c = pipe_c._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert outs_c[1].text == "ovis300_p1"
    assert outs_c[1].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs_c[1].metadata["conformal_escalation"]["min_window_margin"] == pytest.approx(10.5)
    assert pipe_c.last_conformal_escalation_summary is not None
    assert pipe_c.last_conformal_escalation_summary["escalated_count"] == 0
    assert pipe_c.last_qwen4_escalation_summary is None

    # Case D: `backend="auto"`, `adaptive_resolution=False`, `triage_dpi=None` shares identical 1->2->3 ordering!
    events.clear()

    class _FakeVisionNeedsVlm:
        def recognize_image(self, _src: Any, *, page_index: int = 0, **_kw: Any) -> OCRResult:
            from fast_ocr.types import PageAnalysis

            an = PageAnalysis(
                width=32,
                height=32,
                line_count=1,
                char_count=10,
                digit_ratio=0.0,
                currency_hits=0,
                mean_confidence=0.9,
                low_conf_line_ratio=0.0,
                median_line_height=0.05,
                inferred_rotation_cw=0,
                ink_crop_box_px=None,
                ink_area_ratio=0.5,
                estimated_columns=1,
                table_score=0.9,
                needs_vlm=True,
            )
            return OCRResult(
                text=f"vis_{page_index}",
                raw_text=f"vis_{page_index}",
                backend_used="apple-vision:accurate:b1",
                page_index=page_index,
                analysis=an,
            )

    pipe_d = AutoOCRPipeline(
        backend="auto",
        adaptive_resolution=False,
        deskew="off",
        normalize_faded_scans=False,
        confidence_escalate_dpi=300,
        escalate_qwen4=True,
        target_unescalated_risk=0.10,
        vision_ocr=_FakeVisionNeedsVlm(),
        ovis_engine=_FakeTwoStageOvis(),
        qwen4_engine_factory=_FakeQwen4,
    )
    monkeypatch.setattr(pipe_d, "_render_pdf_subset", _fake_render)
    outs_d = pipe_d._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert events.index("render_300:[1, 2]") < events.index("ovis_closed") < events.index("qwen4_loaded")
    assert outs_d[1].text == "ovis300_p1"
    assert outs_d[2].text == "QWEN4_P2"
    assert pipe_d.last_qwen4_escalation_summary is not None
    assert pipe_d.last_qwen4_escalation_summary["escalated_indices"] == [2]


def test_parquet_resume_run_config_and_cli_help_conformal_hardening_cpu(tmp_path: Path) -> None:
    """P2 #7: Parquet manifest omits conformal keys when unset, records & invalidates on conformal changes, and CLI help is accurate."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    img_p = tmp_path / "p0.png"
    Image.new("RGB", (32, 32), "white").save(img_p)
    in_pq = tmp_path / "input.parquet"
    pq.write_table(pa.table({"image_path": [str(img_p)]}), in_pq)

    class _CountingOvis:
        def __init__(self) -> None:
            self.calls = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.calls += 1
            return [_make_result(0, f"run_{self.calls}", min_window_margin=9.0)]

    # 1. Default (`target_unescalated_risk=None`) -> zero conformal keys in manifest.json
    out_def = tmp_path / "out_default"
    eng_def = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_def) as ocr_def:
        ocr_def.ocr_parquet(in_pq, out_def, shard_rows=1, batch_size=1)
    man_def = json.loads((out_def / "manifest.json").read_text(encoding="utf-8"))
    assert "target_unescalated_risk" not in man_def["config"]
    assert "conformal_calibration_sha256" not in man_def["config"]

    # 2. Conformal enabled -> manifest records conformal config, resumes on identical alpha, invalidates on changed alpha
    out_conf = tmp_path / "out_conformal"
    eng_10 = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_10, target_unescalated_risk=0.10) as ocr_10:
        s1 = ocr_10.ocr_parquet(in_pq, out_conf, shard_rows=1, batch_size=1, resume=True)
    assert s1["processed_rows"] == 1 and eng_10.calls == 1
    man_10 = json.loads((out_conf / "manifest.json").read_text(encoding="utf-8"))
    assert man_10["config"]["target_unescalated_risk"] == pytest.approx(0.10)
    assert man_10["config"]["conformal_threshold"] == -8.34375
    assert isinstance(man_10["config"]["conformal_calibration_sha256"], str)
    assert len(man_10["config"]["conformal_calibration_sha256"]) == 64

    # Same alpha resumes without reprocessing
    eng_10_resume = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_10_resume, target_unescalated_risk=0.10) as ocr_10r:
        s2 = ocr_10r.ocr_parquet(in_pq, out_conf, shard_rows=1, batch_size=1, resume=True)
    assert s2["skipped_rows"] == 1 and eng_10_resume.calls == 0

    # Different alpha invalidates stale shards and reprocesses!
    eng_05 = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_05, target_unescalated_risk=0.05) as ocr_05:
        s3 = ocr_05.ocr_parquet(in_pq, out_conf, shard_rows=1, batch_size=1, resume=True)
    assert s3["processed_rows"] == 1 and eng_05.calls == 1
    man_05 = json.loads((out_conf / "manifest.json").read_text(encoding="utf-8"))
    assert man_05["config"]["target_unescalated_risk"] == pytest.approx(0.05)
    assert man_05["config"]["conformal_threshold"] == -9.21875

    # 3. CLI `--max-error-rate` help accurately documents superseded heuristic triggers
    parser = build_parser()
    run_help = " ".join(parser._subparsers._group_actions[0].choices["run"].format_help().split())  # type: ignore[union-attr]
    assert "supersedes heuristic escalation thresholds" in run_help
    assert "low_conf_frac" in run_help and "mean_margin" in run_help and "word_disagree" in run_help and "mean_logprob" in run_help


def test_pac_parity_with_fast_shared_croq_and_n64_fail_closed_warnings_cpu() -> None:
    """`fs-dm3b`: PAC RCPS/DKW match `fast_shared.croq` bit-for-bit, expose `risk_semantics`/`empirical_conditional_risk`, and fail closed on N=64."""
    import random

    ds = DEFAULT_OVISOCR3_X4V_CALIBRATION
    expected_marginal_emp = {
        0.05: 2.0 / 22.0,
        0.10: 5.0 / 35.0,
        0.15: 8.0 / 46.0,
        0.20: 12.0 / 59.0,
    }
    expected_dkw_min_n = {0.05: 814, 0.10: 224, 0.15: 109, 0.20: 67}
    expected_rcps_min_n = {0.05: 99, 0.10: 49, 0.15: 32, 0.20: 23}

    cands_n64 = build_conformal_rcps_candidate_thresholds(ds.cal_scores, grid_size=8)
    assert len(cands_n64) == 8
    assert cands_n64[0] == ("pos_inf", None)

    for alpha in (0.05, 0.10, 0.15, 0.20):
        # 1. Marginal Split-CRC emits structured warning because empirical conditional risk > alpha
        with pytest.warns(UserWarning, match="marginal_split_crc"):
            rule_m = calibrate_conformal_escalation(alpha)
        s_m = rule_m.summary_dict()
        assert s_m["guarantee_type"] == "marginal_split_crc"
        assert s_m["risk_semantics"] == "expected_unconditional_risk_le_alpha"
        assert s_m["pac_valid"] is False
        assert s_m["delta"] is None
        assert s_m["grid_size"] is None
        assert s_m["empirical_conditional_risk"] == pytest.approx(expected_marginal_emp[alpha])
        assert s_m["empirical_conditional_risk"] == s_m["cal_empirical_selective_risk"]
        assert any(w["code"] == "marginal_conditional_risk_exceeds_alpha" for w in s_m["warnings"])
        json.dumps(s_m, allow_nan=False)

        # 2. PAC-DKW matches fast_shared.croq.calibrate_scrc_pac_dkw bit-for-bit & fails closed on N=64
        with pytest.warns(UserWarning, match="min_n_required"):
            rule_d = calibrate_conformal_escalation(alpha, guarantee_type="pac_conditional_dkw", delta=0.05)
        direct_d = calibrate_scrc_pac_dkw(ds.cal_scores, ds.losses, alpha=alpha, delta=0.05, bound_b=1.0)
        assert rule_d.calibration == direct_d
        assert rule_d.feasible is False
        assert rule_d.min_n_required == expected_dkw_min_n[alpha]
        assert rule_d.escalate_all is True
        assert rule_d.calibration.cal_n_accepted == 0
        assert rule_d.pac_valid is True
        assert rule_d.delta == pytest.approx(0.05)
        assert rule_d.should_escalate_margin(999.0) is True
        s_d = rule_d.summary_dict()
        assert s_d["method"] == "scrc_pac_dkw"
        assert s_d["guarantee_type"] == "pac_conditional_dkw"
        assert s_d["risk_semantics"] == "pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta"
        assert s_d["empirical_conditional_risk"] is None
        assert any(w["code"] == "insufficient_calibration_samples" for w in s_d["warnings"])
        json.dumps(s_d, allow_nan=False)

        # 3. PAC-RCPS (G=8) matches fast_shared.croq.calibrate_scrc_pac bit-for-bit & fails closed (0/64) on N=64
        with pytest.warns(UserWarning, match="pac_conditional_rcps"):
            rule_r = calibrate_conformal_escalation(
                alpha, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=8
            )
        direct_r = calibrate_scrc_pac(
            ds.cal_scores, ds.losses, candidate_thresholds=cands_n64, alpha=alpha, delta=0.05, bound_b=1.0
        )
        assert rule_r.calibration == direct_r
        assert rule_r.min_n_required == expected_rcps_min_n[alpha]
        assert rule_r.escalate_all is True
        assert rule_r.calibration.cal_n_accepted == 0
        assert rule_r.pac_valid is True
        assert rule_r.grid_size == 8
        s_r = rule_r.summary_dict()
        assert s_r["method"] == "scrc_pac_rcps"
        assert s_r["guarantee_type"] == "pac_conditional_rcps"
        assert s_r["risk_semantics"] == "pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta"
        exp_warn_code = "insufficient_calibration_samples" if alpha == 0.05 else "pac_no_certified_threshold"
        assert any(w["code"] == exp_warn_code for w in s_r["warnings"])
        json.dumps(s_r, allow_nan=False)

    # 4. Explicit Fit-frozen candidate_margins parity (binary Clopper-Pearson + bounded Hoeffding-KL)
    rng = random.Random(20261210)
    n_big = 260
    mwms_big = tuple(rng.uniform(0.0, 12.0) for _ in range(n_big))
    losses_bin = tuple(1.0 if (m < 5.0 and rng.random() < 0.70) else (1.0 if rng.random() < 0.01 else 0.0) for m in mwms_big)
    ds_bin = ConformalCalibrationDataset(model="synth-ovis", min_window_margins=mwms_big, losses=losses_bin)
    cand_margins = (10.0, 8.0, 6.0, 4.0, 2.0)
    rule_cand = ds_bin.calibrate(
        0.10, guarantee_type="pac_conditional_rcps", delta=0.05, candidate_margins=cand_margins, warn=False
    )
    direct_cand = calibrate_scrc_pac(
        ds_bin.cal_scores, ds_bin.losses, candidate_thresholds=[-m for m in cand_margins], alpha=0.10, delta=0.05
    )
    assert rule_cand.calibration == direct_cand
    assert rule_cand.escalate_all is False
    assert rule_cand.grid_size == len(cand_margins)
    assert rule_cand.empirical_conditional_risk is not None
    assert rule_cand.empirical_conditional_risk <= 0.10
    assert rule_cand.warnings == ()

    # Bounded continuous losses with bound_b=2.0 -> Hoeffding-KL UCB parity
    losses_cont = tuple(0.0 if m > 6.0 else rng.uniform(0.5, 2.0) for m in mwms_big)
    ds_cont = ConformalCalibrationDataset(
        model="synth-cont", min_window_margins=mwms_big, losses=losses_cont, bound_b=2.0
    )
    rule_cont = ds_cont.calibrate(
        0.20, guarantee_type="pac_conditional_rcps", delta=0.05, candidate_margins=cand_margins, warn=False
    )
    direct_cont = calibrate_scrc_pac(
        ds_cont.cal_scores,
        ds_cont.losses,
        candidate_thresholds=[-m for m in cand_margins],
        alpha=0.20,
        delta=0.05,
        bound_b=2.0,
    )
    assert rule_cont.calibration == direct_cont
    assert rule_cont.calibration.ucb_bound == "hoeffding_kl"

    # build_conformal_threshold_table forwards guarantee_type and delta cleanly
    pac_table = build_conformal_threshold_table(
        (0.10, 0.20), calibration=ds_bin, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=8, warn=False
    )
    assert set(pac_table.keys()) == {"0.1", "0.2"}
    assert pac_table["0.1"]["guarantee_type"] == "pac_conditional_rcps"
    assert pac_table["0.1"]["delta"] == pytest.approx(0.05)

    # Latency gate: < 1 ms per calibration & < 0.05 ms per page decision
    t0 = time.perf_counter()
    for _ in range(50):
        r_lat = calibrate_conformal_escalation(
            0.10, calibration=ds_bin, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=8, warn=False
        )
    cal_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert cal_ms < 2.0, f"PAC-RCPS calibration too slow: {cal_ms:.3f} ms"
    t1 = time.perf_counter()
    for _ in range(50):
        calibrate_conformal_escalation(
            0.20, calibration=ds_bin, guarantee_type="pac_conditional_dkw", delta=0.05, warn=False
        )
    dkw_ms = ((time.perf_counter() - t1) * 1000.0) / 50.0
    assert dkw_ms < 2.0, f"PAC-DKW calibration too slow: {dkw_ms:.3f} ms"
    t2 = time.perf_counter()
    for m in mwms_big:
        r_lat.should_escalate_margin(m)
    page_ms = ((time.perf_counter() - t2) * 1000.0) / len(mwms_big)
    assert page_ms < 0.05, f"Per-page decision too slow: {page_ms:.4f} ms"


def test_pac_fail_closed_non_finite_monotonicity_and_validation_cpu() -> None:
    """PAC modes NEVER fail open on non-finite margins, enforce monotonicity in alpha/delta, and reject invalid/extreme inputs cleanly."""
    import numpy as np

    # Clean N=260 dataset where BOTH PAC-RCPS (alpha=0.10) and PAC-DKW (alpha=0.20) certify pos_inf AND finite thresholds
    mwms_clean = tuple(12.0 - 0.03 * i for i in range(260))
    losses_all_ok = tuple(0.0 for _ in range(260))
    losses_mixed = tuple(0.0 if i < 180 else 1.0 for i in range(260))
    ds_all_ok = ConformalCalibrationDataset(model="clean", min_window_margins=mwms_clean, losses=losses_all_ok)
    ds_mixed = ConformalCalibrationDataset(model="mixed", min_window_margins=mwms_clean, losses=losses_mixed)

    for gt, ds_cur, alpha in (
        ("pac_conditional_rcps", ds_all_ok, 0.10),
        ("pac_conditional_dkw", ds_all_ok, 0.20),
        ("pac_conditional_rcps", ds_mixed, 0.10),
        ("pac_conditional_dkw", ds_mixed, 0.25),
    ):
        rule = ds_cur.calibrate(alpha, guarantee_type=gt, delta=0.05, grid_size=8, warn=False)
        assert rule.escalate_all is False
        # Non-finite margins MUST fail closed even when threshold_kind == "pos_inf"!
        for bad_m in (None, float("nan"), float("inf"), float("-inf")):
            assert rule.should_escalate_margin(bad_m) is True
            dec = rule.evaluate_result(_make_result(0, "x", min_window_margin=bad_m))
            assert dec.evaluated is True and dec.should_escalate is True
        # Missing confidence metadata & n_tokens=0 with NaN/+inf MUST fail closed!
        assert rule.evaluate_result(_make_result(1, "no_conf", include_conf=False)).should_escalate is True
        assert rule.evaluate_result(_make_result(2, "", min_window_margin=float("nan"), n_tokens=0)).should_escalate is True
        assert rule.evaluate_result(_make_result(3, "", min_window_margin=float("inf"), n_tokens=0)).should_escalate is True
        # bool & np.bool_ rejected strictly
        with pytest.raises(ValueError, match="bool"):
            rule.should_escalate_margin(True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            rule.should_escalate_margin(np.bool_(True))  # type: ignore[arg-type]
        # Exact tie at finite cutoff escalates; +1 ULP accepts
        if rule.finite_min_window_margin_cutoff is not None:
            cut = rule.finite_min_window_margin_cutoff
            assert rule.should_escalate_margin(cut) is True
            assert rule.should_escalate_margin(math.nextafter(cut, math.inf)) is False

    # Monotonicity in alpha across all 3 guarantee types (cutoff non-increasing as alpha increases)
    alphas = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
    for gt in VALID_CONFORMAL_GUARANTEE_TYPES:
        cutoffs = [
            ds_mixed.calibrate(a, guarantee_type=gt, delta=0.05, grid_size=8, warn=False).min_window_margin_cutoff
            for a in alphas
        ]
        for prev_c, nxt_c in zip(cutoffs, cutoffs[1:]):
            assert prev_c >= nxt_c, f"Non-monotone cutoff for {gt}: {cutoffs}"

    # Monotonicity in delta across both PAC modes (cutoff non-increasing as delta increases)
    deltas = (0.005, 0.01, 0.05, 0.10, 0.20)
    for gt in ("pac_conditional_rcps", "pac_conditional_dkw"):
        cutoffs_d = [
            ds_mixed.calibrate(0.20, guarantee_type=gt, delta=d, grid_size=8, warn=False).min_window_margin_cutoff
            for d in deltas
        ]
        for prev_c, nxt_c in zip(cutoffs_d, cutoffs_d[1:]):
            assert prev_c >= nxt_c, f"Non-monotone delta cutoff for {gt}: {cutoffs_d}"

    # Heavy ties & small n < grid_size preserve fixed Bonferroni divisor `delta / grid_size` and fixed `min_n_required`
    ds_tied = ConformalCalibrationDataset(
        model="tied",
        min_window_margins=tuple([8.0] * 100 + [2.0] * 100),
        losses=tuple([0.0] * 100 + [1.0] * 100),
    )
    r_tied = ds_tied.calibrate(0.10, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=8, warn=False)
    assert r_tied.delta == pytest.approx(0.05)
    assert r_tied.grid_size == 8
    assert r_tied.min_n_required == 49
    assert r_tied.calibration.details["delta_per_grid"] <= 0.05 / 8.0 + 1e-15
    assert r_tied.calibration.details.get("tie_adjusted_bonferroni") is True

    ds_tiny = ConformalCalibrationDataset(model="tiny", min_window_margins=(9.0, 8.0, 7.0), losses=(0.0, 0.0, 0.0))
    r_tiny = ds_tiny.calibrate(0.20, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=8, warn=False)
    assert r_tiny.feasible is False and r_tiny.min_n_required == 23 and r_tiny.escalate_all is True

    # Subnormal alpha & delta fail closed cleanly without crashing and serialize to strict RFC 8259 JSON
    sub = math.nextafter(0.0, 1.0)
    for gt in VALID_CONFORMAL_GUARANTEE_TYPES:
        for a_ext, d_ext in ((sub, 0.05), (0.10, sub), (1e-308, 1e-308)):
            r_ext = ds_tiny.calibrate(a_ext, guarantee_type=gt, delta=d_ext, grid_size=8, warn=False)
            assert r_ext.feasible is False and r_ext.escalate_all is True
            assert r_ext.min_n_required is not None and r_ext.min_n_required > ds_tiny.n_cal
            json.dumps(r_ext.summary_dict(), allow_nan=False)

    # Strict parameter validation
    for bad_gt in ("bogus", "", None, 123, True):
        with pytest.raises(ValueError, match="guarantee_type"):
            validate_conformal_guarantee_type(bad_gt)  # type: ignore[arg-type]
    for bad_d in (0.0, -0.05, 1.0, 1.5, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "abc"):
        with pytest.raises(ValueError):
            validate_conformal_delta(bad_d)  # type: ignore[arg-type]
    for bad_g in (0, -2, 1.5, True, False, np.bool_(True), "8", None):
        with pytest.raises(ValueError, match="grid_size"):
            validate_conformal_grid_size(bad_g)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="candidate_margins"):
        ds_tiny.calibrate(0.10, guarantee_type="pac_conditional_dkw", candidate_margins=(8.0, 6.0), warn=False)
    with pytest.raises(ValueError, match="candidate_margins"):
        ds_tiny.calibrate(0.10, guarantee_type="pac_conditional_rcps", candidate_margins=(), warn=False)
    with pytest.raises(ValueError, match="candidate_margins"):
        ds_tiny.calibrate(0.10, guarantee_type="pac_conditional_rcps", candidate_margins=(float("nan"),), warn=False)


def test_pac_monte_carlo_conditional_coverage_and_gap_closure_cpu() -> None:
    """Monte Carlo & held-out split verification (`N >= 150`): PAC modes hold `P(bad | accept) <= alpha` with prob `>= 1 - delta` and close the Split-CRC conditional gap."""
    import random

    rng = random.Random(20261210)
    delta = 0.05

    # 1. Regime reproducing Split-CRC's ~24 pp conditional-risk gap (marginal Split-CRC accepts ~47% of pages
    #    at alpha=0.20 with ~42% conditional bad-page rate, violating alpha=0.20 on >95% of splits; PAC-RCPS
    #    and PAC-DKW control conditional risk <= alpha with prob >= 1 - delta).
    n_gap_trials = 400
    n_cal_gap = 200
    alpha_gap = 0.20
    # Margin ~ Uniform(0, 12): p_bad = 0.02 on (9, 12] (25% clean pages), 0.88 on [0, 9] (75% hard pages)
    # Marginal E[L * 1[m > 6.3]] ~= 0.20, yet conditional P(bad | m > 6.3) ~= 0.42!
    gap_segments = ((0.0, 9.0, 0.88), (9.0, 12.0, 0.02))

    def _true_cond_risk_and_cov(rule: Any, segs: tuple[tuple[float, float, float], ...]) -> tuple[float, float]:
        if rule.escalate_all:
            return 0.0, 0.0
        lo_dom = segs[0][0]
        hi_dom = segs[-1][1]
        cut = lo_dom if rule.escalate_none else max(lo_dom, min(hi_dom, float(rule.min_window_margin_cutoff)))
        cov = (hi_dom - cut) / (hi_dom - lo_dom)
        if cov <= 0.0:
            return 0.0, 0.0
        num = sum(max(0.0, b - max(a, cut)) * p for a, b, p in segs)
        return num / (hi_dom - cut), cov

    v_crc = v_rcps = v_dkw = 0
    crc_cond_risks: list[float] = []
    rcps_covs: list[float] = []
    for _ in range(n_gap_trials):
        mwms = [rng.uniform(0.0, 12.0) for _ in range(n_cal_gap)]
        losses = [1.0 if rng.random() < (0.02 if m > 9.0 else 0.88) else 0.0 for m in mwms]
        ds_t = ConformalCalibrationDataset(model="mc", min_window_margins=mwms, losses=losses)
        r_crc = ds_t.calibrate(alpha_gap, guarantee_type="marginal_split_crc", warn=False)
        r_rcps = ds_t.calibrate(alpha_gap, guarantee_type="pac_conditional_rcps", delta=delta, grid_size=8, warn=False)
        r_dkw = ds_t.calibrate(alpha_gap, guarantee_type="pac_conditional_dkw", delta=delta, warn=False)
        cr, _ = _true_cond_risk_and_cov(r_crc, gap_segments)
        rr, rcov = _true_cond_risk_and_cov(r_rcps, gap_segments)
        dr, _ = _true_cond_risk_and_cov(r_dkw, gap_segments)
        crc_cond_risks.append(cr)
        rcps_covs.append(rcov)
        if cr > alpha_gap + 1e-12:
            v_crc += 1
        if rr > alpha_gap + 1e-12:
            v_rcps += 1
        if dr > alpha_gap + 1e-12:
            v_dkw += 1

    limit_gap = delta + 2.5 * math.sqrt(delta * (1.0 - delta) / n_gap_trials)
    assert v_crc / n_gap_trials >= 0.90, f"Expected marginal Split-CRC conditional violation >= 0.90, got {v_crc/n_gap_trials:.3f}"
    assert (sum(crc_cond_risks) / len(crc_cond_risks)) >= 0.38
    assert v_rcps / n_gap_trials <= limit_gap, f"PAC-RCPS conditional violation={v_rcps/n_gap_trials:.4f} > {limit_gap:.4f}"
    assert v_dkw / n_gap_trials <= limit_gap, f"PAC-DKW conditional violation={v_dkw/n_gap_trials:.4f} > {limit_gap:.4f}"
    assert (sum(rcps_covs) / len(rcps_covs)) >= 0.15

    # 2. Adversarial null, heavy discrete ties, and non-monotone risk trap (500 trials each at alpha=0.10, delta=0.05)
    n_adv = 500
    alpha_adv = 0.10
    limit_adv = delta + 2.5 * math.sqrt(delta * (1.0 - delta) / n_adv)

    # 2a. Null continuous (N=200, p=0.105 > 0.10)
    v_null_r = v_null_d = 0
    for _ in range(n_adv):
        mwms = [rng.random() for _ in range(200)]
        losses = [1.0 if rng.random() < 0.105 else 0.0 for _ in range(200)]
        ds_t = ConformalCalibrationDataset(model="null", min_window_margins=mwms, losses=losses)
        if not ds_t.calibrate(alpha_adv, guarantee_type="pac_conditional_rcps", delta=delta, grid_size=8, warn=False).escalate_all:
            v_null_r += 1
        if not ds_t.calibrate(alpha_adv, guarantee_type="pac_conditional_dkw", delta=delta, warn=False).escalate_all:
            v_null_d += 1
    assert v_null_r / n_adv <= limit_adv
    assert v_null_d / n_adv <= limit_adv

    # 2b. Heavy discrete ties (N=200, mwm in {1.0, 5.0, 9.0}, p=0.105 > 0.10)
    v_tie_r = v_tie_d = 0
    for _ in range(n_adv):
        mwms = [rng.choice((1.0, 5.0, 9.0)) for _ in range(200)]
        losses = [1.0 if rng.random() < 0.105 else 0.0 for _ in range(200)]
        ds_t = ConformalCalibrationDataset(model="ties", min_window_margins=mwms, losses=losses)
        if not ds_t.calibrate(alpha_adv, guarantee_type="pac_conditional_rcps", delta=delta, grid_size=8, warn=False).escalate_all:
            v_tie_r += 1
        if not ds_t.calibrate(alpha_adv, guarantee_type="pac_conditional_dkw", delta=delta, warn=False).escalate_all:
            v_tie_d += 1
    assert v_tie_r / n_adv <= limit_adv
    assert v_tie_d / n_adv <= limit_adv

    # 2c. Non-monotone trap (N=240: 0.25 err on m>0.7 and m<=0.3, 0.0 on (0.3,0.7] -> true R > 0.10 everywhere)
    nm_segs = ((0.0, 0.3, 0.25), (0.3, 0.7, 0.0), (0.7, 1.0, 0.25))
    v_nm_r = v_nm_d = 0
    for _ in range(n_adv):
        mwms = [rng.random() for _ in range(240)]
        losses = [1.0 if rng.random() < (0.25 if (m > 0.7 or m <= 0.3) else 0.0) else 0.0 for m in mwms]
        ds_t = ConformalCalibrationDataset(model="nm", min_window_margins=mwms, losses=losses)
        rr, _ = _true_cond_risk_and_cov(
            ds_t.calibrate(alpha_adv, guarantee_type="pac_conditional_rcps", delta=delta, grid_size=8, warn=False), nm_segs
        )
        dr, _ = _true_cond_risk_and_cov(
            ds_t.calibrate(alpha_adv, guarantee_type="pac_conditional_dkw", delta=delta, warn=False), nm_segs
        )
        if rr > alpha_adv + 1e-12:
            v_nm_r += 1
        if dr > alpha_adv + 1e-12:
            v_nm_d += 1
    assert v_nm_r / n_adv <= limit_adv
    assert v_nm_d / n_adv <= limit_adv

    # 3. Held-out calibration/test split verification on N_cal=150 (RCPS) and N_cal=360 (DKW)
    n_splits = 250
    heldout_pass_rcps = 0
    heldout_cov_rcps = 0.0
    for _ in range(n_splits):
        cal_m = [rng.uniform(0.0, 12.0) for _ in range(150)]
        cal_l = [1.0 if rng.random() < (0.01 if m > 6.5 else 0.65) else 0.0 for m in cal_m]
        test_m = [rng.uniform(0.0, 12.0) for _ in range(250)]
        test_l = [1.0 if rng.random() < (0.01 if m > 6.5 else 0.65) else 0.0 for m in test_m]
        rule = ConformalCalibrationDataset(model="ho", min_window_margins=cal_m, losses=cal_l).calibrate(
            0.20, guarantee_type="pac_conditional_rcps", delta=delta, grid_size=8, warn=False
        )
        acc_losses = [lv for m, lv in zip(test_m, test_l) if not rule.should_escalate_margin(m)]
        emp_err = (sum(acc_losses) / len(acc_losses)) if acc_losses else 0.0
        if emp_err <= 0.20 + 1e-12:
            heldout_pass_rcps += 1
        heldout_cov_rcps += len(acc_losses) / len(test_m)
    assert heldout_pass_rcps / n_splits >= 1.0 - delta
    assert heldout_cov_rcps / n_splits >= 0.35

    heldout_pass_dkw = 0
    heldout_cov_dkw = 0.0
    for _ in range(n_splits):
        cal_m = [rng.uniform(0.0, 12.0) for _ in range(360)]
        cal_l = [1.0 if rng.random() < (0.01 if m > 4.0 else 0.70) else 0.0 for m in cal_m]
        test_m = [rng.uniform(0.0, 12.0) for _ in range(250)]
        test_l = [1.0 if rng.random() < (0.01 if m > 4.0 else 0.70) else 0.0 for m in test_m]
        rule = ConformalCalibrationDataset(model="ho-dkw", min_window_margins=cal_m, losses=cal_l).calibrate(
            0.20, guarantee_type="pac_conditional_dkw", delta=delta, warn=False
        )
        acc_losses = [lv for m, lv in zip(test_m, test_l) if not rule.should_escalate_margin(m)]
        emp_err = (sum(acc_losses) / len(acc_losses)) if acc_losses else 0.0
        if emp_err <= 0.20 + 1e-12:
            heldout_pass_dkw += 1
        heldout_cov_dkw += len(acc_losses) / len(test_m)
    assert heldout_pass_dkw / n_splits >= 1.0 - delta
    assert heldout_cov_dkw / n_splits >= 0.40


def test_cli_and_pipeline_conformal_guarantee_and_delta_wiring_cpu(tmp_path: Path) -> None:
    """CLI/FastOCR thread `--conformal-guarantee` and `--conformal-delta`, fail closed without `--max-error-rate`, invalidate Parquet resume, and stay MLX-free."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = build_parser()

    # 1. Defaults preserved (CLI flags default to None so explicit flag combinations can be validated fail-closed)
    args_def = parser.parse_args(["run", "doc.png"])
    assert args_def.conformal_guarantee is None
    assert args_def.conformal_delta is None
    ocr_def = _build_ocr_from_args(args_def)
    assert ocr_def.conformal_guarantee == DEFAULT_CONFORMAL_GUARANTEE_TYPE == "marginal_split_crc"
    assert ocr_def.conformal_delta == pytest.approx(DEFAULT_CONFORMAL_DELTA)
    assert ocr_def.conformal_escalation_rule is None
    sig = inspect.signature(AutoOCRPipeline.__init__).parameters
    assert sig["conformal_guarantee"].default == "marginal_split_crc"
    assert sig["conformal_delta"].default == pytest.approx(0.05)
    assert sig["conformal_grid_size"].default == DEFAULT_CONFORMAL_GRID_SIZE == 8
    run_help = " ".join(parser._subparsers._group_actions[0].choices["run"].format_help().split())  # type: ignore[union-attr]
    assert "--conformal-guarantee" in run_help

    # 2. Valid CLI flags across run, bench, and parquet
    for argv in (
        ["run", "doc.png", "--max-error-rate", "0.10", "--conformal-guarantee", "pac_conditional_dkw", "--conformal-delta", "0.02"],
        ["bench", "doc.png", "--max-error-rate", "0.10", "--conformal-guarantee", "pac_conditional_rcps", "--conformal-delta", "0.01"],
        ["parquet", "in.parquet", "out.parquet", "--max-error-rate", "0.15", "--conformal-guarantee", "pac_conditional_dkw", "--conformal-delta", "0.05"],
        ["run", "doc.png", "--max-error-rate", "0.10", "--conformal-guarantee", "marginal_split_crc"],
    ):
        parsed = parser.parse_args(argv)
        built = _build_ocr_from_args(parsed)
        assert built.conformal_escalation_rule is not None
        assert built.conformal_escalation_rule.guarantee_type == parsed.conformal_guarantee
        if parsed.conformal_guarantee == "marginal_split_crc":
            assert built.conformal_escalation_rule.delta is None
            assert built.conformal_escalation_rule.pac_valid is False
        else:
            assert built.conformal_escalation_rule.delta == pytest.approx(parsed.conformal_delta)
            assert built.conformal_escalation_rule.pac_valid is True

    # 3. Invalid CLI flags & incompatible mode/delta/grid_size combinations rejected fail-closed across run/bench/parquet
    for bad_delta in ("0", "0.0", "-0.05", "1", "1.0", "1.5", "nan", "inf", "-inf", "abc"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["run", "doc.png", "--max-error-rate", "0.10", "--conformal-delta", bad_delta])
        assert exc_info.value.code == 2
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["run", "doc.png", "--max-error-rate", "0.10", "--conformal-guarantee", "bogus"])
    assert exc_info.value.code == 2

    invalid_cli_argvs = (
        # Missing --max-error-rate (even with default values explicitly passed!)
        ["run", "doc.png", "--conformal-guarantee", "marginal_split_crc"],
        ["run", "doc.png", "--conformal-guarantee", "pac_conditional_dkw"],
        ["run", "doc.png", "--conformal-delta", "0.05"],
        ["run", "doc.png", "--conformal-delta", "0.01"],
        ["bench", "doc.png", "--conformal-guarantee", "pac_conditional_rcps"],
        ["bench", "doc.png", "--conformal-delta", "0.05"],
        ["parquet", "in.parquet", "out.parquet", "--conformal-guarantee", "pac_conditional_dkw"],
        ["parquet", "in.parquet", "out.parquet", "--conformal-delta", "0.01"],
        # --conformal-delta with marginal_split_crc (implicit or explicit)
        ["run", "doc.png", "--max-error-rate", "0.10", "--conformal-delta", "0.05"],
        ["run", "doc.png", "--max-error-rate", "0.10", "--conformal-guarantee", "marginal_split_crc", "--conformal-delta", "0.01"],
        ["bench", "doc.png", "--max-error-rate", "0.10", "--conformal-delta", "0.02"],
        ["parquet", "in.parquet", "out.parquet", "--max-error-rate", "0.10", "--conformal-guarantee", "marginal_split_crc", "--conformal-delta", "0.05"],
    )
    for bad_argv in invalid_cli_argvs:
        with pytest.raises(SystemExit) as exc_info:
            cli_main(bad_argv)
        assert exc_info.value.code == 2, f"Expected SystemExit(2) for {bad_argv!r}"
        with pytest.raises(ValueError):
            _build_ocr_from_args(parser.parse_args(bad_argv))

    with pytest.raises(ValueError, match="target_unescalated_risk"):
        FastOCR(conformal_guarantee="pac_conditional_rcps")
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        FastOCR(conformal_delta=0.01)
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        FastOCR(conformal_grid_size=4)
    with pytest.raises(ValueError, match="conformal_delta"):
        FastOCR(target_unescalated_risk=0.10, conformal_delta=0.01)
    with pytest.raises(ValueError, match="conformal_delta"):
        FastOCR(target_unescalated_risk=0.10, conformal_guarantee="marginal_split_crc", conformal_delta=0.01)
    with pytest.raises(ValueError, match="conformal_grid_size"):
        FastOCR(target_unescalated_risk=0.10, conformal_grid_size=12)
    with pytest.raises(ValueError, match="conformal_grid_size"):
        FastOCR(target_unescalated_risk=0.10, conformal_guarantee="pac_conditional_dkw", conformal_grid_size=12)

    # 4. End-to-end FastOCR PAC-DKW on N=64 (infeasible -> escalates all pages safely with warning)
    class _FakeOvis:
        def __init__(self, margins: Sequence[float]) -> None:
            self._margins = list(margins)

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [_make_result(i, f"ovis_p{i}", min_window_margin=m) for i, m in enumerate(self._margins)]

        def close(self) -> None:
            pass

    class _FakeQwen4:
        model_name = "Qwen4-test"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _FakeQwen4:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            return SimpleNamespace(text="Q4_SINGLE", prompt_tokens=32, completion_tokens=8, finish_reason="stop")

        def ocr_images_batch(self, imgs: Sequence[Any], **_kw: Any) -> list[Any]:
            return [
                SimpleNamespace(text=f"Q4_{j}", prompt_tokens=32, completion_tokens=8, finish_reason="stop")
                for j in range(len(imgs))
            ]

    imgs = [Image.new("RGB", (32, 32), "white") for _ in range(3)]
    ocr_dkw_n64 = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([12.0, 11.5, 11.0]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.10,
        conformal_guarantee="pac_conditional_dkw",
        conformal_delta=0.05,
    )
    outs_n64 = ocr_dkw_n64.ocr_images(imgs)
    assert [r.text for r in outs_n64] == ["Q4_0", "Q4_1", "Q4_2"]
    assert outs_n64[0].metadata["conformal_escalation"]["method"] == "scrc_pac_dkw"
    assert outs_n64[0].metadata["conformal_escalation"]["guarantee_type"] == "pac_conditional_dkw"
    assert outs_n64[0].metadata["conformal_escalation"]["delta"] == pytest.approx(0.05)
    assert ocr_dkw_n64.last_qwen4_escalation_summary is not None
    conf_sum = ocr_dkw_n64.last_qwen4_escalation_summary["conformal"]
    assert conf_sum["min_n_required"] == 224
    assert any(w["code"] == "insufficient_calibration_samples" for w in conf_sum["warnings"])
    json.dumps(ocr_dkw_n64.last_qwen4_escalation_summary, allow_nan=False)

    # 5. End-to-end FastOCR PAC-RCPS on custom N=200 calibration JSON accepts confident pages & escalates low/non-finite
    cal_path = tmp_path / "cal_n200.json"
    ConformalCalibrationDataset(
        model="ovis-n200",
        min_window_margins=tuple(12.0 - 0.05 * i for i in range(200)),
        losses=tuple(0.0 if i < 140 else 1.0 for i in range(200)),
    ).save_json(cal_path)
    ocr_rcps = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([11.5, 3.0, float("inf")]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.10,
        conformal_calibration_path=cal_path,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.05,
    )
    assert ocr_rcps.conformal_escalation_rule is not None
    assert ocr_rcps.conformal_escalation_rule.escalate_all is False
    outs_rcps = ocr_rcps.ocr_images(imgs)
    assert outs_rcps[0].text == "ovis_p0" and outs_rcps[0].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs_rcps[1].text == "Q4_0" and outs_rcps[1].metadata["conformal_escalation"]["should_escalate"] is True
    # +inf margin MUST fail closed in PAC mode!
    assert outs_rcps[2].text == "Q4_1" and outs_rcps[2].metadata["conformal_escalation"]["should_escalate"] is True

    # 6. Parquet resume: legacy 9353565 manifests resume cleanly under default marginal_split_crc,
    #    while changing conformal_guarantee, conformal_delta, OR conformal_grid_size invalidates cleanly!
    img_p = tmp_path / "p0.png"
    Image.new("RGB", (32, 32), "white").save(img_p)
    in_pq = tmp_path / "in.parquet"
    pq.write_table(pa.table({"image_path": [str(img_p)]}), in_pq)

    class _CountOvis:
        def __init__(self) -> None:
            self.calls = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.calls += 1
            return [_make_result(0, f"run_{self.calls}", min_window_margin=10.5)]

    # 6a. Legacy 9353565 manifest parity: default marginal_split_crc writes NO conformal_guarantee/delta/grid_size keys
    out_legacy = tmp_path / "out_legacy_crc"
    eng_l1 = _CountOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_l1, target_unescalated_risk=0.10) as o_l1:
        s_l1 = o_l1.ocr_parquet(in_pq, out_legacy, shard_rows=1, batch_size=1, resume=True)
    assert s_l1["processed_rows"] == 1 and eng_l1.calls == 1
    man_leg = json.loads((out_legacy / "manifest.json").read_text(encoding="utf-8"))
    assert "conformal_guarantee" not in man_leg["config"]
    assert "conformal_delta" not in man_leg["config"]
    assert "conformal_grid_size" not in man_leg["config"]
    assert man_leg["config"]["target_unescalated_risk"] == pytest.approx(0.10)

    # Resuming with default marginal_split_crc against that legacy manifest skips cleanly (0 reprocessing)
    eng_l2 = _CountOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_l2, target_unescalated_risk=0.10) as o_l2:
        s_l2 = o_l2.ocr_parquet(in_pq, out_legacy, shard_rows=1, batch_size=1, resume=True)
    assert s_l2["skipped_rows"] == 1 and eng_l2.calls == 0

    # Switching from default marginal_split_crc -> pac_conditional_dkw invalidates legacy checkpoint!
    eng_l3 = _CountOvis()
    with FastOCR(
        backend="ovis",
        ovis_engine=eng_l3,
        target_unescalated_risk=0.10,
        conformal_guarantee="pac_conditional_dkw",
    ) as o_l3:
        s_l3 = o_l3.ocr_parquet(in_pq, out_legacy, shard_rows=1, batch_size=1, resume=True)
    assert s_l3["processed_rows"] == 1 and eng_l3.calls == 1

    # 6b. PAC checkpoint resume + invalidation on delta, grid_size, and guarantee change
    out_pq = tmp_path / "out_pac"
    eng1 = _CountOvis()
    with FastOCR(
        backend="ovis",
        ovis_engine=eng1,
        target_unescalated_risk=0.10,
        conformal_calibration_path=cal_path,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.05,
    ) as o1:
        s1 = o1.ocr_parquet(in_pq, out_pq, shard_rows=1, batch_size=1, resume=True)
    assert s1["processed_rows"] == 1 and eng1.calls == 1
    man1 = json.loads((out_pq / "manifest.json").read_text(encoding="utf-8"))
    assert man1["config"]["conformal_guarantee"] == "pac_conditional_rcps"
    assert man1["config"]["conformal_delta"] == pytest.approx(0.05)
    assert man1["config"]["conformal_grid_size"] == 8

    # Same PAC config resumes cleanly
    eng2 = _CountOvis()
    with FastOCR(
        backend="ovis",
        ovis_engine=eng2,
        target_unescalated_risk=0.10,
        conformal_calibration_path=cal_path,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.05,
    ) as o2:
        s2 = o2.ocr_parquet(in_pq, out_pq, shard_rows=1, batch_size=1, resume=True)
    assert s2["skipped_rows"] == 1 and eng2.calls == 0

    # Changing delta invalidates and reprocesses!
    eng3 = _CountOvis()
    with FastOCR(
        backend="ovis",
        ovis_engine=eng3,
        target_unescalated_risk=0.10,
        conformal_calibration_path=cal_path,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.01,
    ) as o3:
        s3 = o3.ocr_parquet(in_pq, out_pq, shard_rows=1, batch_size=1, resume=True)
    assert s3["processed_rows"] == 1 and eng3.calls == 1

    # Changing grid_size invalidates and reprocesses!
    eng4 = _CountOvis()
    with FastOCR(
        backend="ovis",
        ovis_engine=eng4,
        target_unescalated_risk=0.10,
        conformal_calibration_path=cal_path,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.01,
        conformal_grid_size=12,
    ) as o4:
        s4 = o4.ocr_parquet(in_pq, out_pq, shard_rows=1, batch_size=1, resume=True)
    assert s4["processed_rows"] == 1 and eng4.calls == 1
    man4 = json.loads((out_pq / "manifest.json").read_text(encoding="utf-8"))
    assert man4["config"]["conformal_grid_size"] == 12

    # 7. Pure-stdlib lazy isolation: importing `conformal_escalation.py` loads ZERO `mlx`/`numpy`/`fast_shared`,
    #    its source imports directly from `fast_shared._selective_risk` (not `fast_shared.croq`), and calibrating
    #    all 3 guarantee modes stays 100% `mlx`-free!
    src_dir = Path(__file__).resolve().parents[1] / "src"
    ce_path = src_dir / "fast_ocr" / "conformal_escalation.py"
    ce_source = ce_path.read_text(encoding="utf-8")
    assert "from fast_shared._selective_risk import" in ce_source
    assert "from fast_shared.croq import" not in ce_source
    shared_src = Path(__file__).resolve().parents[2] / "fast-shared" / "src"
    sub_code = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(shared_src)!r})\n"
        f"spec = importlib.util.spec_from_file_location('_ce_probe', {str(ce_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['_ce_probe'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'mlx' not in sys.modules and 'numpy' not in sys.modules and 'fast_shared' not in sys.modules\n"
        "for gt in ('marginal_split_crc', 'pac_conditional_rcps', 'pac_conditional_dkw', 'score_sdr_ebh'):\n"
        "    r_mod = mod.calibrate_conformal_escalation(0.10, guarantee_type=gt, delta=0.05, warn=False)\n"
        "    if gt == 'score_sdr_ebh':\n"
        "        r_mod.evaluate_batch_margins([10.5, 9.8, 3.0, None])\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        "from fast_ocr.conformal_escalation import calibrate_conformal_escalation\n"
        "for gt in ('marginal_split_crc', 'pac_conditional_rcps', 'pac_conditional_dkw', 'score_sdr_ebh'):\n"
        "    r_ocr = calibrate_conformal_escalation(0.10, guarantee_type=gt, delta=0.05, warn=False)\n"
        "    if gt == 'score_sdr_ebh':\n"
        "        r_ocr.evaluate_batch_margins([10.5, 9.8, 3.0, None])\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", sub_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_round1_review_p2_hardening_is_binary_subnormal_neg_ntokens_and_dpi_pac_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-1 P2 regressions: `is_binary` override, dedicated `subnormal_delta_underflow` warning, negative `n_tokens` fail-closed, defensive `delta=None`, and PAC PDF DPI metadata."""
    from dataclasses import replace as dc_replace

    # P2-1: Explicit `is_binary=False` forces Hoeffding-KL / 20-slice DKW even on {0, 1} data;
    # `is_binary=True` rejects continuous losses cleanly across all modes.
    ds_bin = ConformalCalibrationDataset(
        model="bin-override",
        min_window_margins=tuple(12.0 - 0.04 * i for i in range(250)),
        losses=tuple(0.0 if i < 180 else 1.0 for i in range(250)),
    )
    r_rcps_cont = ds_bin.calibrate(0.10, guarantee_type="pac_conditional_rcps", delta=0.05, is_binary=False, warn=False)
    assert r_rcps_cont.calibration.ucb_bound == "hoeffding_kl"
    assert r_rcps_cont.calibration.details["is_binary"] is False

    r_dkw_cont = ds_bin.calibrate(0.20, guarantee_type="pac_conditional_dkw", delta=0.05, is_binary=False, warn=False)
    assert r_dkw_cont.calibration.ucb_bound == "simultaneous_massart_dkw_20slice"
    assert r_dkw_cont.calibration.details["is_binary"] is False

    tbl_cont = build_conformal_threshold_table(
        (0.10,), calibration=ds_bin, guarantee_type="pac_conditional_rcps", delta=0.05, is_binary=False, warn=False
    )
    assert tbl_cont["0.1"]["guarantee_type"] == "pac_conditional_rcps"

    ds_cont = ConformalCalibrationDataset(
        model="cont-loss",
        min_window_margins=(10.0, 9.0, 8.0, 7.0),
        losses=(0.0, 0.25, 0.5, 1.0),
    )
    for gt in VALID_CONFORMAL_GUARANTEE_TYPES:
        with pytest.raises(ValueError, match="is_binary=True"):
            ds_cont.calibrate(0.10, guarantee_type=gt, is_binary=True, warn=False)
    with pytest.raises(ValueError, match="is_binary"):
        ds_bin.calibrate(0.10, guarantee_type="pac_conditional_rcps", is_binary=1, warn=False)  # type: ignore[arg-type]

    # P2-2: Dedicated `subnormal_delta_underflow` warning (even when valid 0 < alpha < bound_b yields min_n_required <= n_cal!)
    sub = math.nextafter(0.0, 1.0)
    ds_small_b = ConformalCalibrationDataset(
        model="small-b",
        min_window_margins=tuple(10.0 - 0.1 * i for i in range(25)),
        losses=tuple(0.0 for _ in range(25)),
        bound_b=0.05,
    )
    # Dimensional alpha >= bound_b MUST be rejected fail-closed!
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        ds_small_b.calibrate(
            0.10, guarantee_type="pac_conditional_rcps", delta=sub, grid_size=8, is_binary=False, warn=True
        )
    alpha_near_b = math.nextafter(0.05, 0.0)
    with pytest.warns(UserWarning, match="underflowed"):
        r_sub = ds_small_b.calibrate(
            alpha_near_b, guarantee_type="pac_conditional_rcps", delta=sub, grid_size=8, is_binary=False, warn=True
        )
    assert r_sub.feasible is False and r_sub.escalate_all is True
    assert r_sub.min_n_required is not None and r_sub.min_n_required <= ds_small_b.n_cal
    assert r_sub.calibration.ucb_bound == "hoeffding_kl"
    assert [w["code"] for w in r_sub.warnings] == ["subnormal_delta_underflow"]
    assert "requires at least min_n_required=" not in r_sub.warnings[0]["message"]
    json.dumps(r_sub.summary_dict(), allow_nan=False)

    # Subnormal underflow with is_binary=True on continuous losses still fails closed with ValueError
    with pytest.raises(ValueError, match="is_binary=True"):
        ds_cont.calibrate(0.10, guarantee_type="pac_conditional_rcps", delta=sub, grid_size=8, is_binary=True, warn=False)

    # P2-3: Negative `n_tokens` fails closed (`conformal_invalid_n_tokens`); only `n_tokens == 0` is exempt
    rule_crc = calibrate_conformal_escalation(0.15, warn=False)
    rule_pac = ds_bin.calibrate(0.10, guarantee_type="pac_conditional_rcps", delta=0.05, warn=False)
    for r_cur in (rule_crc, rule_pac):
        for neg_nt in (-1, -5, -1.0):
            res_neg = OCRResult(
                text="sample",
                raw_text="sample",
                backend_used="ovis:ovisocr3_x4v",
                page_index=0,
                metadata={"logprob_confidence": {"n_tokens": neg_nt, "min_window_margin": 11.5}},
            )
            dec_neg = r_cur.evaluate_result(res_neg)
            assert dec_neg.evaluated is True
            assert dec_neg.should_escalate is True
            assert dec_neg.reason == "conformal_invalid_n_tokens"
        res_zero = OCRResult(
            text="",
            raw_text="",
            backend_used="ovis:ovisocr3_x4v",
            page_index=0,
            metadata={"logprob_confidence": {"n_tokens": 0, "min_window_margin": 0.0}},
        )
        dec_zero = r_cur.evaluate_result(res_zero)
        assert dec_zero.evaluated is True and dec_zero.should_escalate is False and dec_zero.reason == "empty_confidence_metadata"

    # Defensive `delta=None` formatting in evaluate_result never raises TypeError
    rule_pac_nodelta = dc_replace(rule_pac, calibration=dc_replace(rule_pac.calibration, delta=None))
    dec_acc_nd = rule_pac_nodelta.evaluate_result(_make_result(0, "hi", min_window_margin=11.9))
    dec_esc_nd = rule_pac_nodelta.evaluate_result(_make_result(1, "lo", min_window_margin=1.0))
    assert "delta=none" in dec_acc_nd.reason and "delta=none" in dec_esc_nd.reason

    # P2-4: PDF DPI retry (`_maybe_escalate_low_confidence_pdf_pages`) records PAC metadata fields cleanly
    cal_p = tmp_path / "cal_dpi_pac.json"
    ds_bin.save_json(cal_p)

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [int(i) for i in (page_indices or [])]
        return [Image.new("RGB", (32, 32), "white") for _ in idxs], idxs, 1.0

    class _FakeRetryOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [_make_result(int(idx), f"DPI_PAC_{idx}", min_window_margin=11.5) for idx in kw["page_indices"]]

    pipe_dpi_pac = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        target_unescalated_risk=0.10,
        conformal_calibration_path=cal_p,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.05,
        ovis_engine=_FakeRetryOvis(),
    )
    monkeypatch.setattr(pipe_dpi_pac, "_render_pdf_subset", _fake_render)
    dpi_pac_outs = pipe_dpi_pac._maybe_escalate_low_confidence_pdf_pages(
        tmp_path / "dummy.pdf",
        [
            _make_result(0, "p0_hi", min_window_margin=11.5),
            _make_result(1, "p1_lo", min_window_margin=2.0),
        ],
        base_dpi=180,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert dpi_pac_outs[0].text == "p0_hi"
    assert dpi_pac_outs[1].text == "DPI_PAC_1"
    ce = dpi_pac_outs[1].metadata["confidence_escalation"]
    assert ce["conformal_guarantee"] == "pac_conditional_rcps"
    assert ce["conformal_risk_semantics"] == "pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta"
    assert ce["conformal_delta"] == pytest.approx(0.05)
    assert ce["conformal_escalation"]["method"] == "scrc_pac_rcps"
    assert ce["conformal_escalation"]["should_escalate"] is True


def test_round2_review_edge_cases_huge_grid_size1_is_binary_and_ocr_parquet_helper_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-2 regressions: O(n) huge `grid_size`, `grid_size=1`, `is_binary` string/np.bool_, and top-level `ocr_parquet` forwarding."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = DEFAULT_OVISOCR3_X4V_CALIBRATION

    # 1. Huge `grid_size` (`10**7`, `10**309`, `10**400`) on `n >= 2` finishes in O(n) (< 0.1s), never hangs/overflows,
    #    and emits exact RFC 8259 JSON (`subnormal_delta_underflow` on `10**309`/`10**400`; `insufficient_calibration_samples` on `10**7`).
    for g_huge, exp_warn in (
        (10**7, "insufficient_calibration_samples"),
        (10**309, "subnormal_delta_underflow"),
        (10**400, "subnormal_delta_underflow"),
    ):
        t0 = time.perf_counter()
        r_huge = calibrate_conformal_escalation(
            0.10,
            calibration=ds,
            guarantee_type="pac_conditional_rcps",
            delta=0.05,
            grid_size=g_huge,
            warn=False,
        )
        elapsed_s = time.perf_counter() - t0
        assert elapsed_s < 0.1, f"grid_size={g_huge} took {elapsed_s:.3f}s"
        assert r_huge.feasible is False and r_huge.escalate_all is True
        assert r_huge.min_n_required is not None and r_huge.min_n_required > ds.n_cal
        assert [w["code"] for w in r_huge.warnings] == [exp_warn]
        encoded = json.dumps(r_huge.summary_dict(), allow_nan=False)
        assert json.loads(encoded)["grid_size"] == g_huge

    # Verify mathematical identity: g >= n produces identical rank set to brute-force for small n=11, g=11..25
    scores_11 = tuple(-float(i) for i in range(11))
    for g_eq in (11, 12, 17, 25):
        fast_grid = build_conformal_rcps_candidate_thresholds(scores_11, grid_size=g_eq)
        sorted_s = sorted(scores_11)
        brute_ranks = sorted({(j * 11) // g_eq for j in range(1, g_eq) if 1 <= (j * 11) // g_eq < 11}, reverse=True)
        brute_grid = (("pos_inf", None),) + tuple(("finite", 0.0 if sorted_s[i] == 0.0 else sorted_s[i]) for i in brute_ranks)
        assert fast_grid == brute_grid

    # 2. `grid_size=1` boundary -> single `("pos_inf", None)` candidate with exact `delta / 1`
    cands_g1 = build_conformal_rcps_candidate_thresholds(ds.cal_scores, grid_size=1)
    assert cands_g1 == (("pos_inf", None),)
    ds_g1 = ConformalCalibrationDataset(
        model="g1",
        min_window_margins=tuple(10.0 - 0.05 * i for i in range(80)),
        losses=tuple(0.0 for _ in range(80)),
    )
    r_g1 = ds_g1.calibrate(0.10, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=1, warn=False)
    direct_g1 = calibrate_scrc_pac(ds_g1.cal_scores, ds_g1.losses, candidate_thresholds=[("pos_inf", None)], alpha=0.10, delta=0.05)
    assert r_g1.calibration == direct_g1
    assert r_g1.grid_size == 1
    assert r_g1.threshold_kind == "pos_inf"
    assert r_g1.calibration.details["delta_per_grid"] == pytest.approx(0.05)

    # 3. `is_binary="true"` rejected with ValueError; `is_binary=np.bool_(False)` accepted as False
    with pytest.raises(ValueError, match="is_binary"):
        ds_g1.calibrate(0.10, guarantee_type="pac_conditional_rcps", is_binary="true", warn=False)  # type: ignore[arg-type]
    r_np_false = ds_g1.calibrate(
        0.10, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=1, is_binary=np.bool_(False), warn=False  # type: ignore[arg-type]
    )
    assert r_np_false.calibration.ucb_bound == "hoeffding_kl"
    assert r_np_false.calibration.details["is_binary"] is False

    # 4. Module-level `fast_ocr.pipeline.ocr_parquet(...)` forwards `conformal_guarantee`, `conformal_delta`, `conformal_grid_size`
    captured_init: dict[str, Any] = {}
    orig_init = AutoOCRPipeline.__init__

    class _DummyOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [_make_result(0, "ok", min_window_margin=10.5) for _ in sources]

        def close(self) -> None:
            pass

    def _spy_init(self: Any, *args: Any, **kwargs: Any) -> None:
        captured_init.update(
            {
                "target_unescalated_risk": kwargs.get("target_unescalated_risk"),
                "conformal_calibration_path": kwargs.get("conformal_calibration_path"),
                "conformal_guarantee": kwargs.get("conformal_guarantee"),
                "conformal_delta": kwargs.get("conformal_delta"),
                "conformal_grid_size": kwargs.get("conformal_grid_size"),
            }
        )
        kwargs["ovis_engine"] = _DummyOvis()
        orig_init(self, *args, **kwargs)

    cal_p = tmp_path / "cal_helper.json"
    ds_g1.save_json(cal_p)
    img_p = tmp_path / "p0.png"
    Image.new("RGB", (32, 32), "white").save(img_p)
    in_pq = tmp_path / "in_helper.parquet"
    out_pq = tmp_path / "out_helper"
    pq.write_table(pa.table({"image_path": [str(img_p)]}), in_pq)

    monkeypatch.setattr(AutoOCRPipeline, "__init__", _spy_init)
    summary = ocr_parquet(
        in_pq,
        out_pq,
        backend="ovis",
        shard_rows=1,
        batch_size=1,
        target_unescalated_risk=0.10,
        conformal_calibration_path=cal_p,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.02,
        conformal_grid_size=4,
    )
    assert summary["processed_rows"] == 1
    assert captured_init["target_unescalated_risk"] == pytest.approx(0.10)
    assert captured_init["conformal_guarantee"] == "pac_conditional_rcps"
    assert captured_init["conformal_delta"] == pytest.approx(0.02)
    assert captured_init["conformal_grid_size"] == 4
    man = json.loads((out_pq / "manifest.json").read_text(encoding="utf-8"))
    assert man["config"]["conformal_guarantee"] == "pac_conditional_rcps"
    assert man["config"]["conformal_delta"] == pytest.approx(0.02)
    assert man["config"]["conformal_grid_size"] == 4


def test_dimensional_alpha_bound_b_validation_and_scale_invariance_cpu() -> None:
    """`fs-f47d` Part B: `validate_target_unescalated_risk` enforces exact `0 < alpha < bound_b` with subnormal `Fraction` fallback."""
    # Direct dimensional validation
    assert validate_target_unescalated_risk(1.5, bound_b=2.5) == pytest.approx(1.5)
    assert validate_target_unescalated_risk(0.10) == pytest.approx(0.10)
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        validate_target_unescalated_risk(2.5, bound_b=2.5)
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        validate_target_unescalated_risk(2.6, bound_b=2.5)
    # Default bound_b=1.0 stays 100% backward compatible
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        validate_target_unescalated_risk(1.5)

    # Subnormal < 1e-290 exact Fraction fallback
    assert validate_target_unescalated_risk(5e-321, bound_b=1e-320) == 5e-321
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        validate_target_unescalated_risk(1e-320, bound_b=1e-320)
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        validate_target_unescalated_risk(2e-320, bound_b=1e-320)
    for bad_b in (0.0, -1.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="bound_b"):
            validate_target_unescalated_risk(0.1, bound_b=bad_b)  # type: ignore[arg-type]

    # Calibration against dataset.bound_b across all 4 guarantee modes
    mwms = tuple(12.0 - 0.1 * i for i in range(60))
    unit_losses = tuple(0.0 if i < 45 else 1.0 for i in range(60))
    scaled_losses = tuple(2.5 * lv for lv in unit_losses)
    ds_unit = ConformalCalibrationDataset(model="dim-unit", min_window_margins=mwms, losses=unit_losses, bound_b=1.0)
    ds_scaled = ConformalCalibrationDataset(
        model="dim-scaled", min_window_margins=mwms, losses=scaled_losses, bound_b=2.5
    )

    for gt in VALID_CONFORMAL_GUARANTEE_TYPES:
        r_ok = ds_scaled.calibrate(1.5, guarantee_type=gt, warn=False)
        assert r_ok.alpha == pytest.approx(1.5)
        assert r_ok.bound_b == pytest.approx(2.5)
        with pytest.raises(ValueError, match="target_unescalated_risk"):
            ds_scaled.calibrate(2.5, guarantee_type=gt, warn=False)
        with pytest.raises(ValueError, match="target_unescalated_risk"):
            ds_scaled.calibrate(3.0, guarantee_type=gt, warn=False)

    # Scale invariance for score_sdr_ebh: (alpha=0.15, B=1.0) == (alpha=0.375, B=2.5)
    test_mwms = [11.2, 10.4, 9.6, 8.8, 7.9, 6.5, 5.2, 3.0]
    r_u = ds_unit.calibrate(0.15, guarantee_type="score_sdr_ebh", warn=False)
    r_s = ds_scaled.calibrate(0.375, guarantee_type="score_sdr_ebh", warn=False)
    esc_u, sdr_u = r_u.evaluate_batch_margins(test_mwms)
    esc_s, sdr_s = r_s.evaluate_batch_margins(test_mwms)
    assert sdr_u is not None and sdr_s is not None
    assert esc_u == esc_s
    assert sdr_u.selected_indices == sdr_s.selected_indices
    assert sdr_s.n_selected > 0


def test_score_sdr_ebh_roundtrip_aliases_fail_closed_m1_and_cli_rejection_cpu() -> None:
    """`fs-f47d` Part B: `score_sdr_ebh` JSON round-trip, aliases, fail-closed edges, `m = 1` parity, and pipeline/CLI delta rejection."""
    import numpy as np
    from fast_ocr.conformal_escalation import ConformalEscalationRule, ScoreSDRCalibration
    from fast_shared._selective_risk import select_batch_score_sdr

    # 1. Guarantee aliases normalize cleanly
    assert validate_conformal_guarantee_type("score_sdr_ebh") == "score_sdr_ebh"
    assert validate_conformal_guarantee_type("score_sdr") == "score_sdr_ebh"
    assert validate_conformal_guarantee_type("ebh") == "score_sdr_ebh"
    assert validate_conformal_guarantee_type("split_crc") == "marginal_split_crc"

    ds = DEFAULT_OVISOCR3_X4V_CALIBRATION
    rule = calibrate_conformal_escalation(0.15, calibration=ds, guarantee_type="score_sdr", warn=False)
    assert rule.guarantee_type == "score_sdr_ebh"
    assert isinstance(rule.calibration, ScoreSDRCalibration)
    assert rule.delta is None
    assert rule.grid_size is None
    assert rule.pac_valid is False
    assert rule.feasible is True
    assert rule.threshold_kind == "batch_adaptive"
    assert rule.threshold is None
    assert rule.finite_min_window_margin_cutoff is None
    assert rule.escalate_all is False
    assert rule.escalate_none is False
    assert rule.risk_semantics == "expected_batch_selective_deployment_risk_le_alpha"

    # 2. Lossless RFC 8259 JSON round-trip (to_dict / from_dict / to_json / from_json) across ALL 4 modes
    for gt in VALID_CONFORMAL_GUARANTEE_TYPES:
        r_gt = ds.calibrate(0.15, guarantee_type=gt, delta=0.05, grid_size=8, warn=False)
        raw_json = r_gt.to_json()
        assert "NaN" not in raw_json and "Infinity" not in raw_json
        reloaded = ConformalEscalationRule.from_json(raw_json)
        assert reloaded == r_gt
        assert ConformalEscalationRule.from_dict(r_gt.to_dict()) == r_gt

    # Infeasible score_sdr_ebh also round-trips cleanly and escalates all
    r_infeas = ds.calibrate(0.01, guarantee_type="score_sdr_ebh", warn=False)
    assert r_infeas.feasible is False and r_infeas.escalate_all is True
    assert r_infeas.threshold_kind == "neg_inf" and r_infeas.min_window_margin_cutoff == float("inf")
    assert ConformalEscalationRule.from_json(r_infeas.to_json()) == r_infeas
    assert r_infeas.should_escalate_margin(12.0) is True
    dec_inf = r_infeas.evaluate_result(_make_result(0, "p0", min_window_margin=12.0))
    assert dec_inf.evaluated is True and dec_inf.should_escalate is True
    assert "escalate_all" in dec_inf.reason
    json.dumps(dec_inf.to_dict(), allow_nan=False)

    # Tampered ScoreSDRCalibration JSON rejected fail-closed
    bad_payload = r_infeas.to_dict()
    bad_payload["calibration"]["feasible"] = True
    with pytest.raises(ValueError, match="feasible"):
        ConformalEscalationRule.from_dict(bad_payload)

    # 3. Fail-closed on None / NaN / +inf / -inf / missing metadata / invalid n_tokens / truncation / bool
    for bad_m in (None, float("nan"), float("inf"), float("-inf")):
        assert rule.should_escalate_margin(bad_m) is True
        dec = rule.evaluate_result(_make_result(0, "bad", min_window_margin=bad_m))
        assert dec.evaluated is True and dec.should_escalate is True
        assert dec.e_value == 0.0
        json.dumps(dec.to_dict(), allow_nan=False)
    for bool_v in (True, False, np.bool_(True)):
        with pytest.raises(ValueError, match="bool"):
            rule.should_escalate_margin(bool_v)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            rule.evaluate_batch_margins([10.5, bool_v])  # type: ignore[list-item]
    assert rule.evaluate_result(_make_result(0, "no_conf", include_conf=False)).should_escalate is True
    assert rule.evaluate_result(_make_result(1, "len", min_window_margin=11.5, finish_reason="length")).should_escalate is True
    assert rule.evaluate_result(_make_result(2, "loop", min_window_margin=11.5, finish_reason="loop")).should_escalate is True
    assert rule.evaluate_result(_make_result(3, "", min_window_margin=0.0, n_tokens=0)).should_escalate is False
    assert rule.evaluate_result(_make_result(4, "", min_window_margin=float("nan"), n_tokens=0)).should_escalate is True

    # 4. m = 1 single-page consistency: should_escalate_margin == evaluate_result == evaluate_batch([1]) == direct select_batch_score_sdr
    for m_val in (11.5, 10.5, 9.5, 9.21875, 8.34375, 7.77832, 5.0, 1.0, 0.0):
        direct = select_batch_score_sdr(ds.cal_scores, ds.losses, [-m_val], alpha=0.15, loss_upper_bound=1.0)
        exp_esc = not direct.selected_mask[0]
        assert rule.should_escalate_margin(m_val) is exp_esc
        dec_1 = rule.evaluate_result(_make_result(0, "m1", min_window_margin=m_val))
        assert dec_1.should_escalate is exp_esc
        assert dec_1.batch_size == 1
        assert dec_1.e_value == pytest.approx(direct.e_values[0])
        decs_b, sdr_b = rule.evaluate_batch([_make_result(0, "m1", min_window_margin=m_val)])
        assert sdr_b == direct
        assert decs_b[0] == dec_1

    # Mixed-backend batch: native & apple-vision pages do NOT inflate SCoRE-SDR batch size m
    mixed_pages = [
        _make_result(0, "nat", backend_used="native"),
        _make_result(1, "ovis_hi", min_window_margin=10.8),
        _make_result(2, "vis", backend_used="apple-vision:accurate:b1"),
        _make_result(3, "ovis_lo", min_window_margin=2.0),
    ]
    mixed_decs, mixed_sdr = rule.evaluate_batch(mixed_pages)
    assert mixed_sdr is not None and mixed_sdr.n_test == 2
    assert mixed_decs[0].evaluated is False and mixed_decs[0].should_escalate is False
    assert mixed_decs[2].evaluated is False and mixed_decs[2].should_escalate is False
    assert mixed_decs[1].evaluated is True and mixed_decs[1].batch_size == 2
    assert mixed_decs[3].evaluated is True and mixed_decs[3].batch_size == 2

    # 5. pipeline.py & cli.py validation for score_sdr_ebh
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        FastOCR(conformal_guarantee="score_sdr_ebh")
    with pytest.raises(ValueError, match="conformal_delta"):
        FastOCR(target_unescalated_risk=0.10, conformal_guarantee="score_sdr_ebh", conformal_delta=0.01)
    with pytest.raises(ValueError, match="conformal_grid_size"):
        FastOCR(target_unescalated_risk=0.10, conformal_guarantee="score_sdr_ebh", conformal_grid_size=12)

    parser = build_parser()
    run_help = " ".join(parser._subparsers._group_actions[0].choices["run"].format_help().split())  # type: ignore[union-attr]
    assert "score_sdr_ebh" in run_help
    for argv in (
        ["run", "doc.png", "--max-error-rate", "0.15", "--conformal-guarantee", "score_sdr_ebh"],
        ["bench", "doc.png", "--max-error-rate", "0.15", "--conformal-guarantee", "score_sdr_ebh"],
        ["parquet", "in.parquet", "out.parquet", "--max-error-rate", "0.15", "--conformal-guarantee", "score_sdr_ebh"],
    ):
        parsed = parser.parse_args(argv)
        built = _build_ocr_from_args(parsed)
        assert built.conformal_escalation_rule is not None
        assert built.conformal_escalation_rule.guarantee_type == "score_sdr_ebh"
        assert built.conformal_escalation_rule.delta is None
        assert built.conformal_escalation_rule.pac_valid is False

    for bad_argv in (
        ["run", "doc.png", "--conformal-guarantee", "score_sdr_ebh"],
        ["run", "doc.png", "--max-error-rate", "0.15", "--conformal-guarantee", "score_sdr_ebh", "--conformal-delta", "0.05"],
        ["run", "doc.png", "--max-error-rate", "0.15", "--conformal-guarantee", "score_sdr_ebh", "--conformal-delta", "0.01"],
        ["parquet", "in.parquet", "out.parquet", "--max-error-rate", "0.15", "--conformal-guarantee", "score_sdr_ebh", "--conformal-delta", "0.05"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(bad_argv)
        assert exc_info.value.code == 2
        with pytest.raises(ValueError):
            _build_ocr_from_args(parser.parse_args(bad_argv))


def test_score_sdr_ebh_multipage_pdf_packet_acceptance_gate_cpu() -> None:
    """`fs-f47d` Multi-Page PDF Packet Gate: `m in {16, 64}`, `N in {64, 100}`, SDR <= alpha + 2.5*SE, >=25% escalation cut vs PAC-RCPS, <10 ms/64-pg, 0 MLX, 0 Split-CRC m=1 drift."""
    import random

    rng = random.Random(20261217)
    alpha = 0.15
    n_trials = 300

    for n_cal in (64, 100):
        for m_pages in (16, 64):
            sdrs: list[float] = []
            esc_rates_sdr: list[float] = []
            esc_rates_rcps: list[float] = []
            for _ in range(n_trials):
                # Exchangeable split drawn from identical OvisOCR3-like clean/hard mixture (~24% base err)
                def _draw(k: int) -> tuple[list[float], list[float]]:
                    ms: list[float] = []
                    ls: list[float] = []
                    for _ in range(k):
                        if rng.random() < 0.65:
                            ms.append(rng.uniform(7.5, 11.5))
                            ls.append(1.0 if rng.random() < 0.02 else 0.0)
                        else:
                            ms.append(rng.uniform(1.5, 7.5))
                            ls.append(1.0 if rng.random() < 0.65 else 0.0)
                    return ms, ls

                cal_m, cal_l = _draw(n_cal)
                test_m, test_l = _draw(m_pages)
                ds_t = ConformalCalibrationDataset(model="ovis-pkt", min_window_margins=cal_m, losses=cal_l)
                r_sdr = ds_t.calibrate(alpha, guarantee_type="score_sdr_ebh", warn=False)
                r_rcps = ds_t.calibrate(alpha, guarantee_type="pac_conditional_rcps", delta=0.05, grid_size=8, warn=False)

                esc_sdr, sdr_res = r_sdr.evaluate_batch_margins(test_m)
                esc_rcps, _ = r_rcps.evaluate_batch_margins(test_m)
                assert sdr_res is not None and sdr_res.n_test == m_pages

                sel_losses = [lv for esc, lv in zip(esc_sdr, test_l) if not esc]
                sdrs.append((sum(sel_losses) / len(sel_losses)) if sel_losses else 0.0)
                esc_rates_sdr.append(sum(esc_sdr) / m_pages)
                esc_rates_rcps.append(sum(esc_rcps) / m_pages)

            mean_sdr = sum(sdrs) / n_trials
            var_sdr = sum((x - mean_sdr) ** 2 for x in sdrs) / max(1, n_trials - 1)
            se_sdr = math.sqrt(var_sdr / n_trials)
            assert mean_sdr <= alpha + 2.5 * se_sdr, (
                f"SDR violation at N={n_cal}, m={m_pages}: mean_sdr={mean_sdr:.4f} > {alpha + 2.5 * se_sdr:.4f}"
            )

            mean_esc_sdr = sum(esc_rates_sdr) / n_trials
            mean_esc_rcps = sum(esc_rates_rcps) / n_trials
            reduction = (mean_esc_rcps - mean_esc_sdr) / max(1e-12, mean_esc_rcps)
            assert reduction >= 0.25, (
                f"Escalation reduction < 25% at N={n_cal}, m={m_pages}: "
                f"RCPS={mean_esc_rcps:.3f}, SDR={mean_esc_sdr:.3f} (cut={reduction * 100:.1f}%)"
            )

    # Latency gate: < 10 ms per 64-page packet via full evaluate_batch
    ds_stage0 = DEFAULT_OVISOCR3_X4V_CALIBRATION
    rule_64 = calibrate_conformal_escalation(0.15, calibration=ds_stage0, guarantee_type="score_sdr_ebh", warn=False)
    packet_64 = [_make_result(i, f"pg_{i}", min_window_margin=10.8 - 0.12 * i) for i in range(64)]
    lat_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        decs_64, sdr_64 = rule_64.evaluate_batch(packet_64)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_ms.sort()
    median_ms = lat_ms[len(lat_ms) // 2]
    assert median_ms < 10.0, f"64-page evaluate_batch median latency {median_ms:.3f} ms >= 10 ms"
    assert sdr_64 is not None and sdr_64.n_test == 64 and len(decs_64) == 64

    # Zero regression on m = 1 marginal_split_crc exact Stage-0 cutoffs
    for a_ref, exp_cut in ((0.05, 9.21875), (0.10, 8.34375), (0.15, 7.77832), (0.20, 2.90625)):
        r_m1 = calibrate_conformal_escalation(a_ref, warn=False)
        assert r_m1.guarantee_type == "marginal_split_crc"
        assert r_m1.min_window_margin_cutoff == exp_cut
        assert r_m1.should_escalate_margin(exp_cut) is True
        assert r_m1.should_escalate_margin(math.nextafter(exp_cut, math.inf)) is False


def test_score_sdr_ebh_end_to_end_pipeline_batch_streaming_dpi_and_parquet_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `FastOCR` multi-page batch, streaming chunked Qwen4, DPI retry, and Parquet resume for `score_sdr_ebh`."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from fast_ocr.preprocess import PDFiumRenderOwner

    # 16-page calibrated packet on built-in Stage-0 N=64 at alpha=0.15:
    # PAC-RCPS fails closed (16/16 escalated to Qwen4), while SCoRE-SDR + e-BH evaluates the packet jointly
    # and auto-accepts confident pages (strictly fewer Qwen4 escalations!).
    packet_margins = [
        10.9, 10.8, 10.7, 10.6, 10.5, 10.4, 10.3, 10.2,
        10.1, 10.0, 9.9, 9.8, 6.0, 5.0, 3.0, 2.0,
    ]
    imgs = [Image.new("RGB", (24, 24), "white") for _ in packet_margins]

    class _FakeBatchOvis:
        def __init__(self, margins: Sequence[float]) -> None:
            self._margins = list(margins)

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [_make_result(i, f"ovis_p{i}", min_window_margin=m) for i, m in enumerate(self._margins)]

        def close(self) -> None:
            pass

    qwen4_escalated_counts: list[int] = []

    class _FakeQwen4:
        model_name = "Qwen4-35B-A3B-test"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _FakeQwen4:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            qwen4_escalated_counts.append(1)
            return SimpleNamespace(text="Q4_SINGLE", prompt_tokens=32, completion_tokens=8, finish_reason="stop")

        def ocr_images_batch(self, batch_imgs: Sequence[Any], **_kw: Any) -> list[Any]:
            qwen4_escalated_counts.append(len(batch_imgs))
            return [
                SimpleNamespace(text=f"Q4_BATCH_{j}", prompt_tokens=32, completion_tokens=8, finish_reason="stop")
                for j in range(len(batch_imgs))
            ]

    ocr_rcps = FastOCR(
        backend="ovis",
        ovis_engine=_FakeBatchOvis(packet_margins),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.15,
        conformal_guarantee="pac_conditional_rcps",
        conformal_delta=0.05,
    )
    outs_rcps = ocr_rcps.ocr_images(imgs)
    assert ocr_rcps.last_qwen4_escalation_summary is not None
    rcps_esc_count = ocr_rcps.last_qwen4_escalation_summary["escalated_count"]
    assert rcps_esc_count == 16
    assert all(r.backend_used.startswith("qwen4_vlm:") for r in outs_rcps)

    qwen4_escalated_counts.clear()
    ocr_sdr = FastOCR(
        backend="ovis",
        ovis_engine=_FakeBatchOvis(packet_margins),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.15,
        conformal_guarantee="score_sdr_ebh",
    )
    outs_sdr = ocr_sdr.ocr_images(imgs)
    assert ocr_sdr.last_conformal_escalation_summary is not None
    assert ocr_sdr.last_qwen4_escalation_summary is not None
    sdr_esc_count = ocr_sdr.last_qwen4_escalation_summary["escalated_count"]
    assert sdr_esc_count < rcps_esc_count
    assert (rcps_esc_count - sdr_esc_count) / rcps_esc_count >= 0.50
    assert sum(qwen4_escalated_counts) == sdr_esc_count
    assert "score_sdr_batch" in ocr_sdr.last_conformal_escalation_summary
    assert ocr_sdr.last_conformal_escalation_summary["score_sdr_batch"]["n_test"] == 16
    assert ocr_sdr.last_conformal_escalation_summary["score_sdr_batch"]["n_selected"] == 16 - sdr_esc_count
    json.dumps(ocr_sdr.last_qwen4_escalation_summary, allow_nan=False)

    # Check per-page telemetry on accepted vs escalated pages
    acc_meta = outs_sdr[0].metadata["conformal_escalation"]
    assert acc_meta["guarantee_type"] == "score_sdr_ebh"
    assert acc_meta["should_escalate"] is False
    assert acc_meta["batch_size"] == 16
    assert acc_meta["n_selected"] == 16 - sdr_esc_count
    assert acc_meta["batch_selection_rate"] == pytest.approx((16 - sdr_esc_count) / 16.0)
    assert acc_meta["e_value"] is not None and acc_meta["e_value"] > 0.0
    assert acc_meta["ebh_threshold"] is not None and acc_meta["ebh_threshold"] > 0.0
    assert outs_sdr[0].backend_used.startswith("ovis:")
    esc_meta = outs_sdr[-1].metadata["conformal_escalation"]
    assert esc_meta["should_escalate"] is True
    assert outs_sdr[-1].backend_used.startswith("qwen4_vlm:")

    # Non-isolated chunked streaming path (`_finalize_stream_qwen4` with batch_size=2 < escalated_count)
    # MUST preserve exact full-packet SCoRE-SDR decisions (identical escalated_indices & batch_size=16)!
    dummy_pdf = tmp_path / "packet16.pdf"
    imgs[0].save(dummy_pdf, format="PDF", save_all=True, append_images=imgs[1:])
    pipe_stream = AutoOCRPipeline(
        backend="ovis",
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        qwen4_subprocess_isolate=False,
        target_unescalated_risk=0.15,
        conformal_guarantee="score_sdr_ebh",
    )
    raw_results = [_make_result(i, f"ovis_p{i}", min_window_margin=m) for i, m in enumerate(packet_margins)]
    with PDFiumRenderOwner(dummy_pdf) as owner:
        stream_outs = pipe_stream._finalize_stream_qwen4(
            owner,
            raw_results,
            dpi=72,
            max_pixels=None,
            upscale_dpis={},
            apply_pre_filters=False,
            vision_texts=None,
            batch_size=2,
        )
    assert pipe_stream.last_conformal_escalation_summary is not None
    assert pipe_stream.last_qwen4_escalation_summary is not None
    assert (
        pipe_stream.last_qwen4_escalation_summary["escalated_indices"]
        == ocr_sdr.last_qwen4_escalation_summary["escalated_indices"]
    )
    assert pipe_stream.last_qwen4_escalation_summary["score_sdr_batch"]["n_test"] == 16
    assert all(r.metadata["conformal_escalation"]["batch_size"] == 16 for r in stream_outs)
    json.dumps(pipe_stream.last_qwen4_escalation_summary, allow_nan=False)

    # PDF DPI retry uses joint batch evaluate_batch under score_sdr_ebh
    render_calls: list[list[int]] = []

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [int(i) for i in (page_indices or [])]
        render_calls.append(idxs)
        return [Image.new("RGB", (24, 24), "white") for _ in idxs], idxs, 1.0

    class _FakeRetryOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [_make_result(int(idx), f"DPI_SDR_{idx}", min_window_margin=10.9) for idx in kw["page_indices"]]

    pipe_dpi = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        target_unescalated_risk=0.15,
        conformal_guarantee="score_sdr_ebh",
        ovis_engine=_FakeRetryOvis(),
    )
    monkeypatch.setattr(pipe_dpi, "_render_pdf_subset", _fake_render)
    dpi_outs = pipe_dpi._maybe_escalate_low_confidence_pdf_pages(
        dummy_pdf,
        raw_results,
        base_dpi=180,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert render_calls == [ocr_sdr.last_qwen4_escalation_summary["escalated_indices"]]
    assert dpi_outs[0].text == "ovis_p0"
    assert dpi_outs[-1].text == "DPI_SDR_15"
    assert dpi_outs[-1].metadata["confidence_escalation"]["conformal_guarantee"] == "score_sdr_ebh"

    # Parquet checkpoint manifest records score_sdr_ebh and invalidates on guarantee switch
    img_p = tmp_path / "pq0.png"
    Image.new("RGB", (24, 24), "white").save(img_p)
    in_pq = tmp_path / "in_sdr.parquet"
    out_pq = tmp_path / "out_sdr"
    pq.write_table(pa.table({"image_path": [str(img_p)]}), in_pq)

    class _CountOvis:
        def __init__(self) -> None:
            self.calls = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.calls += 1
            return [_make_result(0, f"run_{self.calls}", min_window_margin=10.8)]

    c1 = _CountOvis()
    with FastOCR(backend="ovis", ovis_engine=c1, target_unescalated_risk=0.15, conformal_guarantee="score_sdr_ebh") as o1:
        s1 = o1.ocr_parquet(in_pq, out_pq, shard_rows=1, batch_size=1, resume=True)
    assert s1["processed_rows"] == 1 and c1.calls == 1
    man_sdr = json.loads((out_pq / "manifest.json").read_text(encoding="utf-8"))
    assert man_sdr["config"]["conformal_guarantee"] == "score_sdr_ebh"
    assert man_sdr["config"]["conformal_threshold_kind"] == "batch_adaptive"
    assert man_sdr["config"]["conformal_threshold"] is None

    # Resumes cleanly on identical score_sdr_ebh config
    c2 = _CountOvis()
    with FastOCR(backend="ovis", ovis_engine=c2, target_unescalated_risk=0.15, conformal_guarantee="score_sdr_ebh") as o2:
        s2 = o2.ocr_parquet(in_pq, out_pq, shard_rows=1, batch_size=1, resume=True)
    assert s2["skipped_rows"] == 1 and c2.calls == 0

    # Switching to marginal_split_crc invalidates cleanly
    c3 = _CountOvis()
    with FastOCR(backend="ovis", ovis_engine=c3, target_unescalated_risk=0.15, conformal_guarantee="marginal_split_crc") as o3:
        s3 = o3.ocr_parquet(in_pq, out_pq, shard_rows=1, batch_size=1, resume=True)
    assert s3["processed_rows"] == 1 and c3.calls == 1


def test_blind_review_a2_p1_p2_regressions_cpu(tmp_path: Path) -> None:
    """Blind-review A2 regressions: CLI dimensional alpha (P1-1), ScoreSDRCalibration exports (P1-2), from_dict hardening (P2-1), and batch_infeasible propagation (P2-2)."""
    import copy
    import fast_ocr
    import fast_ocr.conformal_escalation as ocr_ce
    import fast_shared
    import fast_shared.conformal_escalation as shared_ce
    from fast_ocr import ScoreSDRCalibration as OcrTopScoreSDR
    from fast_ocr.conformal_escalation import ConformalEscalationRule, ScoreSDRCalibration as OcrSubScoreSDR
    from fast_shared import ScoreSDRCalibration as SharedTopScoreSDR
    from fast_shared.conformal_escalation import ScoreSDRCalibration as SharedSubScoreSDR

    # P1-2: Consistent ScoreSDRCalibration exports across fast_shared and fast_ocr (__all__ + identity)
    assert SharedTopScoreSDR is SharedSubScoreSDR
    assert OcrTopScoreSDR is SharedTopScoreSDR
    assert OcrSubScoreSDR is SharedTopScoreSDR
    for mod in (fast_shared, shared_ce, fast_ocr, ocr_ce):
        assert "ScoreSDRCalibration" in mod.__all__

    # Verify importing ScoreSDRCalibration from fast_shared / fast_ocr loads zero mlx or numpy
    src_ocr = Path(__file__).resolve().parents[1] / "src"
    src_shared = Path(__file__).resolve().parents[2] / "fast-shared" / "src"
    sub_code = (
        "import sys\n"
        f"sys.path.insert(0, {str(src_shared)!r})\n"
        f"sys.path.insert(0, {str(src_ocr)!r})\n"
        "from fast_shared import ScoreSDRCalibration as S1\n"
        "assert 'mlx' not in sys.modules and 'numpy' not in sys.modules\n"
        "from fast_ocr import ScoreSDRCalibration as S2\n"
        "assert S1 is S2\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", sub_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # P1-1: CLI dimensional alpha < bound_b works across run/bench/parquet and rejects >= bound_b or >= 1 without calibration
    b25_path = tmp_path / "b25.json"
    ConformalCalibrationDataset(
        model="b25-cli",
        bound_b=2.5,
        min_window_margins=tuple(11.0 - 0.1 * i for i in range(40)),
        losses=tuple(0.0 if i < 28 else 2.5 for i in range(40)),
    ).save_json(b25_path)
    parser = build_parser()
    for sub_argv in (
        ["run", "doc.png", "--max-error-rate", "1.5", "--conformal-calibration", str(b25_path), "--conformal-guarantee", "score_sdr_ebh"],
        ["bench", "doc.png", "--max-error-rate", "1.5", "--conformal-calibration", str(b25_path), "--conformal-guarantee", "marginal_split_crc"],
        ["parquet", "in.parquet", "out.parquet", "--max-error-rate", "1.5", "--conformal-calibration", str(b25_path), "--conformal-guarantee", "score_sdr_ebh"],
    ):
        parsed = parser.parse_args(sub_argv)
        built = _build_ocr_from_args(parsed)
        assert built.conformal_escalation_rule is not None
        assert built.conformal_escalation_rule.alpha == pytest.approx(1.5)
        assert built.conformal_escalation_rule.bound_b == pytest.approx(2.5)
    for bad_no_cal in ("1", "1.0", "1.5"):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["run", "doc.png", "--max-error-rate", bad_no_cal, "--conformal-guarantee", "score_sdr_ebh"])
        assert exc_info.value.code == 2

    # P2-1: Harden ScoreSDRCalibration.from_dict and ConformalEscalationRule.from_dict
    base_rule = DEFAULT_OVISOCR3_X4V_CALIBRATION.calibrate(0.15, guarantee_type="score_sdr_ebh", warn=False)
    base_dict = base_rule.to_dict()
    assert ConformalEscalationRule.from_dict(base_dict) == base_rule

    # coverage_gate_passed mismatch or non-bool rejected
    for bad_cgp in (False, 1, "true", None):
        p = copy.deepcopy(base_dict)
        p["calibration"]["coverage_gate_passed"] = bad_cgp
        with pytest.raises(ValueError, match="coverage_gate_passed"):
            ConformalEscalationRule.from_dict(p)

    # cal_n_accepted out-of-range, bool, or float rejected
    for bad_n_acc in (-1, 65, True, False, 1.0, "0", None):
        p = copy.deepcopy(base_dict)
        p["calibration"]["cal_n_accepted"] = bad_n_acc
        with pytest.raises(ValueError, match="cal_n_accepted"):
            ConformalEscalationRule.from_dict(p)

    # cal_coverage out-of-range, non-finite, or bool rejected
    for bad_cov in (-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.5", None):
        p = copy.deepcopy(base_dict)
        p["calibration"]["cal_coverage"] = bad_cov
        with pytest.raises(ValueError, match="cal_coverage"):
            ConformalEscalationRule.from_dict(p)

    # Non-finite floats nested inside details rejected recursively
    for bad_details in (
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": float("-inf")},
        {"nested": {"inner": [1, {"bad": float("nan")}]}},
        {"nested_list": [0.5, float("inf")]},
    ):
        p = copy.deepcopy(base_dict)
        p["calibration"]["details"] = bad_details
        with pytest.raises(ValueError, match="details"):
            ConformalEscalationRule.from_dict(p)

    # ConformalEscalationRule.from_dict rejects bad window_size and blank model/loss_name
    for bad_win in (0, -4, True, False, 16.0, "16", None):
        p = copy.deepcopy(base_dict)
        p["window_size"] = bad_win
        with pytest.raises(ValueError, match="window_size"):
            ConformalEscalationRule.from_dict(p)
    for field_name in ("model", "loss_name"):
        for bad_str in ("", "   ", "\t\n"):
            p = copy.deepcopy(base_dict)
            p[field_name] = bad_str
            with pytest.raises(ValueError, match=field_name):
                ConformalEscalationRule.from_dict(p)

    # P2-2: Propagate batch infeasibility (`not sdr_res.feasible`) to per-page decision.feasible & reason
    # Case A: Continuous losses (`is_binary=False`) with n_cal=9, alpha=0.10, B=1.0:
    #   m=1 uses gamma=alpha -> 1.0 <= 0.10*10 (feasible=True),
    #   m=2 uses gamma=0.9*alpha -> 1.0*2 > 0.09*10*2=1.8 (batch_infeasible: sdr_res.feasible=False!)
    ds_cont_9 = ConformalCalibrationDataset(
        model="cont-n9",
        min_window_margins=tuple(10.0 - 0.5 * i for i in range(9)),
        losses=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.5),
    )
    r_cont_9 = ds_cont_9.calibrate(0.10, guarantee_type="score_sdr_ebh", is_binary=False, warn=False)
    assert r_cont_9.feasible is True
    decs_m1, sdr_m1 = r_cont_9.evaluate_batch([_make_result(0, "ok1", min_window_margin=10.5)])
    assert sdr_m1 is not None and sdr_m1.feasible is True
    assert decs_m1[0].feasible is True
    assert decs_m1[0].should_escalate is False

    decs_m2, sdr_m2 = r_cont_9.evaluate_batch(
        [_make_result(0, "ok1", min_window_margin=10.5), _make_result(1, "ok2", min_window_margin=10.4)]
    )
    assert sdr_m2 is not None and sdr_m2.feasible is False and sdr_m2.n_selected == 0
    for d in decs_m2:
        assert d.evaluated is True
        assert d.should_escalate is True
        assert d.feasible is False
        assert d.reason.endswith(":batch_infeasible")
        json.dumps(d.to_dict(), allow_nan=False)

    # Case B: Binary rule feasible for all-finite batch, but missing/NaN pages drop m_finite so B*m > alpha*(n+1)*m_finite
    ds_bin_15 = ConformalCalibrationDataset(
        model="bin-n15",
        min_window_margins=tuple(11.0 - 0.3 * i for i in range(15)),
        losses=tuple(0.0 for _ in range(15)),
    )
    r_bin_15 = ds_bin_15.calibrate(0.10, guarantee_type="score_sdr_ebh", warn=False)
    assert r_bin_15.feasible is True
    # m=4, m_finite=1 -> B*m = 4 > alpha*(n+1)*m_finite = 0.10 * 16 * 1 = 1.6 -> sdr_res.feasible is False!
    mixed_infeas = [
        _make_result(0, "valid_hi", min_window_margin=11.5),
        _make_result(1, "nan_pg", min_window_margin=float("nan")),
        _make_result(2, "missing_pg", min_window_margin=None),
        _make_result(3, "trunc_pg", min_window_margin=11.5, finish_reason="length"),
    ]
    decs_mix, sdr_mix = r_bin_15.evaluate_batch(mixed_infeas)
    assert sdr_mix is not None and sdr_mix.feasible is False and sdr_mix.n_selected == 0
    assert decs_mix[0].should_escalate is True
    assert decs_mix[0].feasible is False
    assert decs_mix[0].reason.endswith(":batch_infeasible")
    assert decs_mix[1].reason == "conformal_nan_min_window_margin" and decs_mix[1].feasible is False
    assert decs_mix[2].reason == "conformal_missing_min_window_margin" and decs_mix[2].feasible is False
    assert decs_mix[3].reason == "finish_reason=length" and decs_mix[3].feasible is False
    for d in decs_mix:
        json.dumps(d.to_dict(), allow_nan=False)
