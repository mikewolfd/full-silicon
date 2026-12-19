"""Pure-stdlib 2D tabular cross-footing Hodge verifier & CORD-v2 receipt verifier.

Imports only `math` at module load time (zero `numpy`, `mlx`, `scipy`, `dataclasses`,
`typing`; cold `-B -S` import < 5 ms). Lazily loads `_hodge_2d_table_detail` and
`fast_shared.hodge_cycle_verifier` on first verification call while keeping runtime
100% pure Python stdlib.

Provides:
  - `parse_numeric_cell`: fail-closed scalar/financial cell parser (rejects `bool`,
    `NaN`, `Inf`, and high-d containers; parses currency, thousands commas, accounting
    parentheses, unicode minus, optional `%`, dashes/blanks -> `None`).
  - `discover_table_equations` & `verify_2d_table_consistency`: zero-leakage
    sibling-consensus vertical + horizontal equation discovery, cycle-safe interlocking
    1D graphs (preserving DAG diamonds and overlapping horizontal equations), strict
    leave-one-column-out / leave-one-row-out sibling sign bounds, all-violated-cycles
    signed-delta 2D Hodge matching with line conservation, and explicit alternating-C4
    kernel ambiguity flagging (`c4_kernel_ambiguous`).
  - `verify_receipt_consistency`: pure-stdlib receipt / CORD-v2 verifier supporting
    raw or normalized dicts (including priced `menu[].sub` modifiers), `cnt`/`unitprice`
    coupling, cycle-gated domain inequalities, and a principled 3-way VAT-inclusive guard
    requiring independent menu-sum confirmation before relaxing `subtotal == total`.
"""

from __future__ import annotations

import math

_ISFINITE = math.isfinite
_DETAIL_MOD: object | None = None


def _get_detail() -> object:
    global _DETAIL_MOD
    if _DETAIL_MOD is None:
        if __package__:
            from . import _hodge_2d_table_detail as _mod
        else:
            import _hodge_2d_table_detail as _mod  # type: ignore[no-redef]
        _DETAIL_MOD = _mod
    return _DETAIL_MOD


class _SlotRecord:
    __slots__ = ()

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={getattr(self, k)!r}" for k in self.__slots__)
        return f"{type(self).__name__}({fields})"

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(getattr(self, k) == getattr(other, k) for k in self.__slots__)


class TableEquation(_SlotRecord):
    """Discovered or explicit 1D linear equation `target = sum(sign * src)` along a table axis."""

    __slots__ = ("axis", "target_index", "terms", "kind", "agree_count", "eligible_count", "eligible_lines")

    def __init__(
        self,
        axis: str,
        target_index: int,
        terms: tuple[tuple[int, int], ...],
        kind: str = "explicit",
        agree_count: int = 0,
        eligible_count: int = 0,
        eligible_lines: tuple[int, ...] = (),
    ) -> None:
        self.axis = axis
        self.target_index = target_index
        self.terms = terms
        self.kind = kind
        self.agree_count = agree_count
        self.eligible_count = eligible_count
        self.eligible_lines = eligible_lines

    def to_dict(self) -> dict[str, object]:
        return {
            "axis": str(self.axis),
            "target_index": int(self.target_index),
            "terms": [[int(idx), int(sg)] for idx, sg in self.terms],
            "kind": str(self.kind),
            "agree_count": int(self.agree_count),
            "eligible_count": int(self.eligible_count),
            "eligible_lines": [int(x) for x in self.eligible_lines],
        }


class TableCellSuspect(_SlotRecord):
    """Suspect table cell `(row, col)` localized by Signed-Delta Product 2D Hodge."""

    __slots__ = ("row", "col", "label", "value", "delta_v", "delta_h", "estimated_delta", "match_source")

    def __init__(
        self,
        row: int,
        col: int,
        label: str,
        value: float | None,
        delta_v: float | None,
        delta_h: float | None,
        estimated_delta: float,
        match_source: str,
    ) -> None:
        self.row = row
        self.col = col
        self.label = label
        self.value = value
        self.delta_v = delta_v
        self.delta_h = delta_h
        self.estimated_delta = estimated_delta
        self.match_source = match_source

    def to_dict(self) -> dict[str, object]:
        return {
            "row": int(self.row),
            "col": int(self.col),
            "label": str(self.label),
            "value": None if self.value is None else float(self.value),
            "delta_v": None if self.delta_v is None else float(self.delta_v),
            "delta_h": None if self.delta_h is None else float(self.delta_h),
            "estimated_delta": float(self.estimated_delta),
            "match_source": str(self.match_source),
        }


class Table2DVerificationResult(_SlotRecord):
    """Result of 2D tabular cross-footing verification and Signed-Delta Product 2D localization."""

    __slots__ = (
        "is_consistent",
        "n_rows",
        "n_cols",
        "header_rows",
        "numeric_cols",
        "n_vertical_cycles",
        "n_horizontal_cycles",
        "suspect_cells",
        "is_uniquely_localized",
        "c4_kernel_ambiguous",
        "vertical_result",
        "horizontal_result",
        "discovered_vertical_equations",
        "discovered_horizontal_equations",
    )

    def __init__(
        self,
        is_consistent: bool,
        n_rows: int,
        n_cols: int,
        header_rows: int,
        numeric_cols: tuple[int, ...],
        n_vertical_cycles: int,
        n_horizontal_cycles: int,
        suspect_cells: tuple[TableCellSuspect, ...],
        is_uniquely_localized: bool,
        c4_kernel_ambiguous: bool,
        vertical_result: object,
        horizontal_result: object,
        discovered_vertical_equations: tuple[TableEquation, ...],
        discovered_horizontal_equations: tuple[TableEquation, ...],
    ) -> None:
        self.is_consistent = is_consistent
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.header_rows = header_rows
        self.numeric_cols = numeric_cols
        self.n_vertical_cycles = n_vertical_cycles
        self.n_horizontal_cycles = n_horizontal_cycles
        self.suspect_cells = suspect_cells
        self.is_uniquely_localized = is_uniquely_localized
        self.c4_kernel_ambiguous = c4_kernel_ambiguous
        self.vertical_result = vertical_result
        self.horizontal_result = horizontal_result
        self.discovered_vertical_equations = discovered_vertical_equations
        self.discovered_horizontal_equations = discovered_horizontal_equations

    def to_dict(self) -> dict[str, object]:
        return {
            "is_consistent": bool(self.is_consistent),
            "n_rows": int(self.n_rows),
            "n_cols": int(self.n_cols),
            "header_rows": int(self.header_rows),
            "numeric_cols": [int(c) for c in self.numeric_cols],
            "n_vertical_cycles": int(self.n_vertical_cycles),
            "n_horizontal_cycles": int(self.n_horizontal_cycles),
            "suspect_cells": [s.to_dict() for s in self.suspect_cells],
            "is_uniquely_localized": bool(self.is_uniquely_localized),
            "c4_kernel_ambiguous": bool(self.c4_kernel_ambiguous),
            "vertical_result": self.vertical_result.to_dict(),  # type: ignore[union-attr]
            "horizontal_result": self.horizontal_result.to_dict(),  # type: ignore[union-attr]
            "discovered_vertical_equations": [eq.to_dict() for eq in self.discovered_vertical_equations],
            "discovered_horizontal_equations": [eq.to_dict() for eq in self.discovered_horizontal_equations],
        }


class ReceiptVerificationResult(_SlotRecord):
    """Result of pure-stdlib 1D Hodge receipt / CORD-v2 consistency verification."""

    __slots__ = (
        "is_consistent",
        "n_fundamental_cycles",
        "n_violated_cycles",
        "max_abs_curl",
        "suspect_fields",
        "refined_fields",
        "is_uniquely_localized",
        "vat_inclusive_applied",
        "vat_inclusive_mode",
        "cycle_result",
        "refinement_result",
    )

    def __init__(
        self,
        is_consistent: bool,
        n_fundamental_cycles: int,
        n_violated_cycles: int,
        max_abs_curl: float,
        suspect_fields: tuple[str, ...],
        refined_fields: tuple[str, ...],
        is_uniquely_localized: bool,
        vat_inclusive_applied: bool,
        vat_inclusive_mode: str,
        cycle_result: object,
        refinement_result: object,
    ) -> None:
        self.is_consistent = is_consistent
        self.n_fundamental_cycles = n_fundamental_cycles
        self.n_violated_cycles = n_violated_cycles
        self.max_abs_curl = max_abs_curl
        self.suspect_fields = suspect_fields
        self.refined_fields = refined_fields
        self.is_uniquely_localized = is_uniquely_localized
        self.vat_inclusive_applied = vat_inclusive_applied
        self.vat_inclusive_mode = vat_inclusive_mode
        self.cycle_result = cycle_result
        self.refinement_result = refinement_result

    def to_dict(self) -> dict[str, object]:
        return {
            "is_consistent": bool(self.is_consistent),
            "n_fundamental_cycles": int(self.n_fundamental_cycles),
            "n_violated_cycles": int(self.n_violated_cycles),
            "max_abs_curl": float(self.max_abs_curl),
            "suspect_fields": list(self.suspect_fields),
            "refined_fields": list(self.refined_fields),
            "is_uniquely_localized": bool(self.is_uniquely_localized),
            "vat_inclusive_applied": bool(self.vat_inclusive_applied),
            "vat_inclusive_mode": str(self.vat_inclusive_mode),
            "cycle_result": self.cycle_result.to_dict(),  # type: ignore[union-attr]
            "refinement_result": self.refinement_result.to_dict(),  # type: ignore[union-attr]
        }


# ---------------------------------------------------------------------------
# Fail-Closed Scalar Validators & Public Entrypoints
# ---------------------------------------------------------------------------


def _is_bool(val: object) -> bool:
    if isinstance(val, bool):
        return True
    if type(val).__module__ == "numpy":
        if type(val).__name__ in ("bool", "bool_"):
            return True
        dt = getattr(val, "dtype", None)
        if dt is not None and getattr(dt, "kind", None) == "b":
            return True
    return False


def _val_bool(val: object, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {type(val).__name__}.")
    return val


def _val_nonneg(val: object, name: str) -> float:
    if _is_bool(val):
        raise ValueError(f"{name} must be a non-negative 1D scalar float, got bool.")
    ndim = getattr(val, "ndim", None)
    if ndim is not None:
        if ndim != 0:
            raise ValueError(f"{name} must be a 1D scalar float, got ndim={ndim}.")
    elif isinstance(val, (str, bytes, bytearray, list, tuple, dict, set)) or hasattr(val, "__len__"):
        raise ValueError(f"{name} must be a non-negative 1D scalar float, got {type(val).__name__}.")
    try:
        fv = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar float, got {val!r}.") from exc
    if not _ISFINITE(fv) or fv < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}.")
    return fv


def _val_pos(val: object, name: str) -> float:
    fv = _val_nonneg(val, name)
    if fv <= 0.0:
        raise ValueError(f"{name} must be strictly > 0.0, got {val!r}.")
    return fv


def _val_pos_int(val: object, name: str, minimum: int = 1) -> int:
    if _is_bool(val) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}.")
    iv = int(val)
    if iv < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}.")
    return iv


def parse_numeric_cell(
    cell: object,
    *,
    allow_percent: bool = False,
    dash_as_zero: bool = False,
) -> float | None:
    """Parse a scalar numeric or financial table cell fail-closed.

    Accepts `None`, finite `int`/`float` (or 0-d scalar numerics), and financial strings
    (currency prefixes, thousands commas, accounting parentheses `(123.45) -> -123.45`,
    unicode minus `−`, optional trailing `%`). Rejects `bool`, `NaN`, `Inf`, and
    high-dimensional containers (`list`, `tuple`, `dict`, `ndarray`, etc.) fail-closed.
    """
    _val_bool(allow_percent, "allow_percent")
    _val_bool(dash_as_zero, "dash_as_zero")
    if cell is None:
        return None
    if _is_bool(cell):
        raise ValueError(f"cell cannot be bool, got {cell!r}.")
    t = type(cell)
    if t is int or t is float:
        try:
            fv = float(cell)  # type: ignore[arg-type]
        except OverflowError as exc:
            raise ValueError(f"cell numeric value overflowed float64: {cell!r}.") from exc
        if not _ISFINITE(fv):
            raise ValueError(f"cell numeric value must be finite (no NaN or Inf), got {cell!r}.")
        return fv
    if t is str:
        val, _dec, is_pct, is_dash = _get_detail().parse_cell_str_meta(cell)  # type: ignore[attr-defined]
        if is_dash:
            return 0.0 if dash_as_zero else None
        if val is None:
            return None
        if is_pct and not allow_percent:
            return None
        return val
    ndim = getattr(cell, "ndim", None)
    if ndim is not None:
        if ndim != 0:
            raise ValueError(f"cell must be a 1D scalar or string (high-d containers forbidden), got ndim={ndim}.")
    elif isinstance(cell, (bytes, bytearray, list, tuple, dict, set)) or hasattr(cell, "__len__"):
        raise ValueError(f"cell must be a 1D scalar or string (high-d containers forbidden), got {t.__name__}.")
    try:
        fv = float(cell)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"cell must be a finite scalar number, string, or None, got {t.__name__}.") from exc
    if not _ISFINITE(fv):
        raise ValueError(f"cell numeric value must be finite (no NaN or Inf), got {cell!r}.")
    return fv


def discover_table_equations(
    table: object,
    *,
    header_rows: int | None = None,
    row_labels: object = None,
    col_headers: object = None,
    numeric_cols: object = None,
    tol_mode: str = "half_k",
    abs_tol: float | None = None,
    rel_tol: float = 1e-9,
    min_col_consensus: int = 3,
    min_row_consensus: int = 3,
    allow_hybrid_2col: bool = False,
    min_2col_consensus: int = 1,
    allow_percent: bool = False,
    dash_as_zero: bool = True,
) -> tuple[tuple[TableEquation, ...], tuple[TableEquation, ...]]:
    """Discover zero-leakage vertical and horizontal equations via sibling consensus."""
    if tol_mode not in ("half_k", "unit1"):
        raise ValueError(f"Unsupported tol_mode={tol_mode!r}; expected 'half_k' or 'unit1'.")
    if header_rows is not None:
        _val_pos_int(header_rows, "header_rows", minimum=0)
    at = None if abs_tol is None else _val_nonneg(abs_tol, "abs_tol")
    rt = _val_nonneg(rel_tol, "rel_tol")
    mcc = _val_pos_int(min_col_consensus, "min_col_consensus", minimum=2)
    mrc = _val_pos_int(min_row_consensus, "min_row_consensus", minimum=2)
    _val_bool(allow_hybrid_2col, "allow_hybrid_2col")
    m2c = _val_pos_int(min_2col_consensus, "min_2col_consensus", minimum=1)
    _val_bool(allow_percent, "allow_percent")
    _val_bool(dash_as_zero, "dash_as_zero")
    return _get_detail().discover_table_equations_impl(  # type: ignore[attr-defined]
        table,
        header_rows=header_rows,
        row_labels=row_labels,
        col_headers=col_headers,
        numeric_cols=numeric_cols,
        tol_mode=tol_mode,
        abs_tol=at,
        rel_tol=rt,
        min_col_consensus=mcc,
        min_row_consensus=mrc,
        allow_hybrid_2col=allow_hybrid_2col,
        min_2col_consensus=m2c,
        allow_percent=allow_percent,
        dash_as_zero=dash_as_zero,
    )


def verify_2d_table_consistency(
    table: object,
    *,
    header_rows: int | None = None,
    row_labels: object = None,
    col_headers: object = None,
    numeric_cols: object = None,
    vertical_equations: object = None,
    horizontal_equations: object = None,
    tol_mode: str = "half_k",
    abs_tol: float | None = None,
    rel_tol: float = 1e-9,
    min_col_consensus: int = 3,
    min_row_consensus: int = 3,
    allow_hybrid_2col: bool = False,
    min_2col_consensus: int = 1,
    allow_percent: bool = False,
    dash_as_zero: bool = True,
    signed_delta_matching: bool = True,
    line_conservation: bool = True,
) -> Table2DVerificationResult:
    """Verify 2D tabular cross-footing consistency and localize faults via Signed-Delta 2D Hodge."""
    if tol_mode not in ("half_k", "unit1"):
        raise ValueError(f"Unsupported tol_mode={tol_mode!r}; expected 'half_k' or 'unit1'.")
    if header_rows is not None:
        _val_pos_int(header_rows, "header_rows", minimum=0)
    at = None if abs_tol is None else _val_nonneg(abs_tol, "abs_tol")
    rt = _val_nonneg(rel_tol, "rel_tol")
    mcc = _val_pos_int(min_col_consensus, "min_col_consensus", minimum=2)
    mrc = _val_pos_int(min_row_consensus, "min_row_consensus", minimum=2)
    _val_bool(allow_hybrid_2col, "allow_hybrid_2col")
    m2c = _val_pos_int(min_2col_consensus, "min_2col_consensus", minimum=1)
    _val_bool(allow_percent, "allow_percent")
    _val_bool(dash_as_zero, "dash_as_zero")
    _val_bool(signed_delta_matching, "signed_delta_matching")
    _val_bool(line_conservation, "line_conservation")
    return _get_detail().verify_2d_table_consistency_impl(  # type: ignore[attr-defined]
        table,
        header_rows=header_rows,
        row_labels=row_labels,
        col_headers=col_headers,
        numeric_cols=numeric_cols,
        vertical_equations=vertical_equations,
        horizontal_equations=horizontal_equations,
        tol_mode=tol_mode,
        abs_tol=at,
        rel_tol=rt,
        min_col_consensus=mcc,
        min_row_consensus=mrc,
        allow_hybrid_2col=allow_hybrid_2col,
        min_2col_consensus=m2c,
        allow_percent=allow_percent,
        dash_as_zero=dash_as_zero,
        signed_delta_matching=signed_delta_matching,
        line_conservation=line_conservation,
    )


def verify_receipt_consistency(
    receipt: object,
    *,
    abs_tol: float = 1.0,
    rel_tol: float = 5e-4,
    vat_inclusive: bool | None = None,
    vat_rate: float = 0.10,
    vat_rate_rel_tol: float = 0.02,
    include_unitprice_and_qty: bool = True,
) -> ReceiptVerificationResult:
    """Verify receipt / CORD-v2 arithmetic consistency with principled 3-way VAT-inclusive guard."""
    at = _val_nonneg(abs_tol, "abs_tol")
    rt = _val_nonneg(rel_tol, "rel_tol")
    if vat_inclusive is not None:
        _val_bool(vat_inclusive, "vat_inclusive")
    vr = _val_pos(vat_rate, "vat_rate")
    vrrt = _val_nonneg(vat_rate_rel_tol, "vat_rate_rel_tol")
    _val_bool(include_unitprice_and_qty, "include_unitprice_and_qty")
    return _get_detail().verify_receipt_consistency_impl(  # type: ignore[attr-defined]
        receipt,
        abs_tol=at,
        rel_tol=rt,
        vat_inclusive=vat_inclusive,
        vat_rate=vr,
        vat_rate_rel_tol=vrrt,
        include_unitprice_and_qty=include_unitprice_and_qty,
    )


__all__ = [
    "ReceiptVerificationResult",
    "Table2DVerificationResult",
    "TableCellSuspect",
    "TableEquation",
    "discover_table_equations",
    "parse_numeric_cell",
    "verify_2d_table_consistency",
    "verify_receipt_consistency",
]
