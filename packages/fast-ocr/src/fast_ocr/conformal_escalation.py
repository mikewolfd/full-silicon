"""`OvisOCR3` Conformal Risk Control defaults and compatibility façade (`fs-m03c`, `fs-dm3b`, `fs-ahy3`, `fs-f47d`).

Keeps the OvisOCR3-x4v Stage-0 N=64 calibration table and OCR defaults locally while
delegating all generic `ConformalCalibrationDataset`, `ConformalEscalationRule`, and
`Split-CRC` / `SCRC-PAC-RCPS` / `SCRC-PAC-DKW` / `SCoRE-SDR + e-BH` calibration logic lazily to
`fast_shared.conformal_escalation` (preserving zero top-level `mlx` / `numpy` / `fast_shared`
imports on bare module load).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from fast_shared.conformal_escalation import (
        ConformalCalibrationDataset,
        ConformalEscalationDecision,
        ConformalEscalationRule,
        ScoreSDRCalibration,
    )

ConformalGuaranteeType = Literal[
    "marginal_split_crc",
    "pac_conditional_rcps",
    "pac_conditional_dkw",
    "score_sdr_ebh",
]
VALID_CONFORMAL_GUARANTEE_TYPES: tuple[ConformalGuaranteeType, ...] = (
    "marginal_split_crc",
    "pac_conditional_rcps",
    "pac_conditional_dkw",
    "score_sdr_ebh",
)
DEFAULT_CONFORMAL_GUARANTEE_TYPE: ConformalGuaranteeType = "marginal_split_crc"
DEFAULT_CONFORMAL_DELTA: float = 0.05
DEFAULT_CONFORMAL_GRID_SIZE: int = 8

CONFORMAL_CALIBRATION_SCHEMA_VERSION: int = 1
CONFORMAL_SCORE_NAME: Literal["neg_min_window_margin"] = "neg_min_window_margin"
DEFAULT_CONFORMAL_WINDOW_SIZE: int = 16
DEFAULT_CONFORMAL_MODEL: str = "OvisOCR3-x4v"
DEFAULT_CONFORMAL_LOSS_NAME: str = "binary_err_lt_085"
DEFAULT_CONFORMAL_CALIBRATION_SOURCE: str = "builtin:ovisocr3-x4v-stage0-n64"
DEFAULT_CONFORMAL_REFERENCE_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)

# Independent Stage-0 N=64 Markdown calibration pages for OvisOCR3-x4v (16/64 binary errors under
# `primary_score < 0.85 or not valid`, window_size=16; strictly disjoint from held-out evaluation).
_STAGE0_OVISOCR3_X4V_MIN_WINDOW_MARGINS: tuple[float, ...] = (
    10.953125, 10.87207, 10.847656, 10.84375, 10.8125, 10.75, 10.644531, 10.59375,
    10.550781, 10.336914, 10.224609, 10.208984, 10.191406, 10.091797, 9.810547, 9.770752,
    9.599609, 9.586914, 9.548828, 9.50293, 9.421875, 9.403931, 9.21875, 9.151184,
    9.108521, 8.983887, 8.924805, 8.868896, 8.782715, 8.78125, 8.708984, 8.617676,
    8.564453, 8.373047, 8.37207, 8.34375, 8.34375, 8.332031, 8.23645, 8.193542,
    8.064453, 7.938477, 7.915771, 7.890625, 7.886719, 7.816406, 7.77832, 7.581543,
    7.425781, 7.220947, 7.046875, 6.990845, 6.609375, 6.30542, 6.265625, 6.165039,
    6.125, 5.203125, 4.671875, 2.90625, 2.609375, 2.070312, 1.695312, 1.546875,
)

_STAGE0_OVISOCR3_X4V_BINARY_LOSSES: tuple[float, ...] = (
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
)

_SHARED_LAZY_EXPORTS: frozenset[str] = frozenset({
    "ConformalCalibrationDataset",
    "ConformalEscalationDecision",
    "ConformalEscalationRule",
    "ScoreSDRCalibration",
    "build_conformal_rcps_candidate_thresholds",
    "validate_conformal_delta",
    "validate_conformal_grid_size",
    "validate_conformal_guarantee_type",
    "validate_target_unescalated_risk",
})

_DEFAULT_OVIS_CAL_CACHE: ConformalCalibrationDataset | None = None


def _get_default_ovis_calibration() -> ConformalCalibrationDataset:
    global _DEFAULT_OVIS_CAL_CACHE
    if _DEFAULT_OVIS_CAL_CACHE is None:
        from fast_shared.conformal_escalation import (
            ConformalCalibrationDataset as _Dataset,
            register_calibration_source as _register_source,
        )

        ds = _Dataset(
            model=DEFAULT_CONFORMAL_MODEL,
            score_name=CONFORMAL_SCORE_NAME,
            loss_name=DEFAULT_CONFORMAL_LOSS_NAME,
            window_size=DEFAULT_CONFORMAL_WINDOW_SIZE,
            bound_b=1.0,
            strict_lt=True,
            min_window_margins=_STAGE0_OVISOCR3_X4V_MIN_WINDOW_MARGINS,
            losses=_STAGE0_OVISOCR3_X4V_BINARY_LOSSES,
            calibration_split="stage0_markdown_n64",
            notes=(
                "Independent Stage-0 N=64 OvisOCR3-x4v Markdown calibration split "
                "(16/64 binary errors under primary_score < 0.85 or not valid; w=16 min_window_margin)."
            ),
        )
        _register_source(ds, DEFAULT_CONFORMAL_CALIBRATION_SOURCE)
        _DEFAULT_OVIS_CAL_CACHE = ds
    return _DEFAULT_OVIS_CAL_CACHE


def load_conformal_calibration(
    path: str | Path | None = None,
) -> tuple[ConformalCalibrationDataset, str]:
    """Load a custom conformal calibration JSON or return the built-in OvisOCR3-x4v Stage-0 table."""
    from fast_shared.conformal_escalation import load_conformal_calibration as _shared_load

    return _shared_load(
        path,
        default_calibration=_get_default_ovis_calibration(),
        default_source=DEFAULT_CONFORMAL_CALIBRATION_SOURCE,
    )


def calibrate_conformal_escalation(
    target_unescalated_risk: float,
    *,
    calibration: ConformalCalibrationDataset | None = None,
    calibration_path: str | Path | None = None,
    guarantee_type: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    delta: float = DEFAULT_CONFORMAL_DELTA,
    grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
    candidate_margins: Sequence[float] | None = None,
    is_binary: bool | None = None,
    warn: bool = True,
    _calibration_source: str | None = None,
) -> ConformalEscalationRule:
    """Calibrate an exact conformal escalation rule for `OvisOCR3` `min_window_margin`."""
    from fast_shared._selective_risk import SelectiveRiskCalibration as _SelectiveRiskCalibration  # noqa: F401
    from fast_shared.conformal_escalation import calibrate_conformal_escalation as _shared_calibrate

    return _shared_calibrate(
        target_unescalated_risk,
        calibration=calibration,
        calibration_path=calibration_path,
        default_calibration=_get_default_ovis_calibration(),
        default_calibration_source=DEFAULT_CONFORMAL_CALIBRATION_SOURCE,
        guarantee_type=guarantee_type,
        delta=delta,
        grid_size=grid_size,
        candidate_margins=candidate_margins,
        is_binary=is_binary,
        warn=warn,
        _calibration_source=_calibration_source,
    )


def build_conformal_threshold_table(
    alphas: Sequence[float] = DEFAULT_CONFORMAL_REFERENCE_ALPHAS,
    *,
    calibration: ConformalCalibrationDataset | None = None,
    calibration_path: str | Path | None = None,
    guarantee_type: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    delta: float = DEFAULT_CONFORMAL_DELTA,
    grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
    candidate_margins: Sequence[float] | None = None,
    is_binary: bool | None = None,
    warn: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build a JSON-serializable conformal threshold table across target risk levels `alphas`."""
    from fast_shared.conformal_escalation import build_conformal_threshold_table as _shared_table

    return _shared_table(
        alphas,
        calibration=calibration,
        calibration_path=calibration_path,
        default_calibration=_get_default_ovis_calibration(),
        default_calibration_source=DEFAULT_CONFORMAL_CALIBRATION_SOURCE,
        guarantee_type=guarantee_type,
        delta=delta,
        grid_size=grid_size,
        candidate_margins=candidate_margins,
        is_binary=is_binary,
        warn=warn,
    )


def __getattr__(name: str) -> Any:
    if name == "DEFAULT_OVISOCR3_X4V_CALIBRATION":
        val = _get_default_ovis_calibration()
        globals()[name] = val
        return val
    if name in _SHARED_LAZY_EXPORTS:
        import fast_shared.conformal_escalation as _shared_mod

        val = getattr(_shared_mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONFORMAL_CALIBRATION_SCHEMA_VERSION",
    "CONFORMAL_SCORE_NAME",
    "ConformalCalibrationDataset",
    "ConformalEscalationDecision",
    "ConformalEscalationRule",
    "ConformalGuaranteeType",
    "DEFAULT_CONFORMAL_CALIBRATION_SOURCE",
    "DEFAULT_CONFORMAL_DELTA",
    "DEFAULT_CONFORMAL_GRID_SIZE",
    "DEFAULT_CONFORMAL_GUARANTEE_TYPE",
    "DEFAULT_CONFORMAL_LOSS_NAME",
    "DEFAULT_CONFORMAL_MODEL",
    "DEFAULT_CONFORMAL_REFERENCE_ALPHAS",
    "DEFAULT_CONFORMAL_WINDOW_SIZE",
    "DEFAULT_OVISOCR3_X4V_CALIBRATION",
    "ScoreSDRCalibration",
    "VALID_CONFORMAL_GUARANTEE_TYPES",
    "build_conformal_rcps_candidate_thresholds",
    "build_conformal_threshold_table",
    "calibrate_conformal_escalation",
    "load_conformal_calibration",
    "validate_conformal_delta",
    "validate_conformal_grid_size",
    "validate_conformal_guarantee_type",
    "validate_target_unescalated_risk",
]
