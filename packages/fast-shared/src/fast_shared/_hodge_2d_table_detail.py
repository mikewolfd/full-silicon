"""Internal pure-stdlib implementation for `fast_shared.hodge_2d_table`.

Loaded lazily on first call to `parse_numeric_cell` (string path),
`discover_table_equations`, `verify_2d_table_consistency`, or
`verify_receipt_consistency` so bare `import fast_shared.hodge_2d_table` stays
< 5 ms under cold `python -B -S` with zero heavy dependencies.

Imports ONLY stdlib `math` and `re` plus `fast_shared.hodge_cycle_verifier`
(zero `numpy`, `mlx`, `scipy`, `dataclasses`, `typing`).
"""

from __future__ import annotations

import math
import re

if __package__:
    from . import hodge_2d_table as _pub
    from . import hodge_cycle_verifier as _hcv
else:
    import hodge_2d_table as _pub  # type: ignore[no-redef]
    import hodge_cycle_verifier as _hcv  # type: ignore[no-redef]

_ISFINITE = math.isfinite
_FSUM = math.fsum

# ---------------------------------------------------------------------------
# Financial Table Regexes & Pure-Stdlib Cell Parser
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"</?(?:i|b|u|em|strong|sup|sub|span|font)\b[^>]*>", re.IGNORECASE)
_SUP_RE = re.compile(r"<sup\b[^>]*>.*?</sup>", re.IGNORECASE | re.DOTALL)
_FOOTNOTE_RE = re.compile(r"(?<=\d)\s+(?:\([a-z0-9]\)|[*†‡§]+)$", re.IGNORECASE)
_EXCEPT_NOTE_RE = re.compile(r"\bexcept\b[^)]*", re.IGNORECASE)
_NUM_RE = re.compile(
    r"^(?P<neg_lead>[-+−–])?\s*(?P<cur>(?:Rp\.?|IDR|USD|EUR|GBP|[\$€£¥₹]))?\s*"
    r"(?P<paren>\()?\s*(?P<cur2>(?:Rp\.?|IDR|USD|EUR|GBP|[\$€£¥₹]))?\s*"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?|\.(?P<frac_only>\d+))\s*"
    r"(?P<paren_end>\))?\s*(?P<pct>%)?$",
    re.IGNORECASE,
)
_DASH_TOKENS = frozenset({
    "-", "--", "---", "—", "–", "−",
    "$-", "$ -", "$—", "$ —", "$–", "$ –", "$−", "$ −",
    "€-", "€ -", "€—", "€ —", "€–", "€ –", "€−", "€ −",
    "£-", "£ -", "£—", "£ —", "£–", "£ –", "£−", "£ −",
    "¥-", "¥ -", "¥—", "¥ —", "¥–", "¥ –", "¥−", "¥ −",
})
_NON_ADD_HDR_RE = re.compile(
    r"average|avg\b|per\s*share|\brate\b|\bratio\b|\byield\b|\bmargin\b|%|percent|weighted|"
    r"price|basis\s*points?|\bbps\b|\bmultiple\b|\bmaximum\b|\bminimum\b|\bmay\s+yet\s+be\b",
    re.IGNORECASE,
)
_NON_ADD_ROW_RE = re.compile(
    r"per\s*(?:common\s*)?share|earnings\s+per|\beps\b|\bbasic\b|\bdiluted\b|weighted|average|"
    r"\brate\b|\bratio\b|\bmargin\b|\byield\b|percent(?:age)?|%|book\s*value|closing\s*price|"
    r"market\s*price|common\s*stock\s*prices|employees|shareholders|\bhigh\b|\blow\b",
    re.IGNORECASE,
)
_TOTAL_ROW_RE = re.compile(r"\b(?:sub)?totals?\b", re.IGNORECASE)
_H_TOTAL_HDR_RE = re.compile(r"\b(?:(?:sub)?totals?|consolidated|year)\b", re.IGNORECASE)
_SIGNED_COL_RE = re.compile(
    r"\b(?:variance|change|diff(?:erence)?|elimination|adjustments?)\b",
    re.IGNORECASE,
)
_SIGNED_ROW_RE = re.compile(
    r"\b(?:loss|expense|other\s+income|elimination|net\s+change|discount|provision|tax|gain|adjustment|cash\s+paid)\b",
    re.IGNORECASE,
)
_CELL_LABEL_RE = re.compile(r"^r(\d+)c(\d+)$")


def _clean_cell_text(s: str) -> str:
    if "<" in s:
        s = _TAG_RE.sub("", _SUP_RE.sub("", s))
    return " ".join(s.split()).strip()


def parse_cell_str_meta(raw: str) -> tuple[float | None, int, bool, bool]:
    """Parse financial table string -> `(value, decimals, is_pct, is_dash_zero)`."""
    s = _clean_cell_text(raw)
    if not s:
        return None, 0, False, False
    s_nofn = _FOOTNOTE_RE.sub("", s)
    if s_nofn in _DASH_TOKENS:
        return 0.0, 0, False, True
    m = _NUM_RE.match(s_nofn)
    if not m:
        return None, 0, False, False
    has_paren = bool(m.group("paren"))
    if has_paren != bool(m.group("paren_end")):
        return None, 0, False, False
    if m.group("cur") and m.group("cur2"):
        return None, 0, False, False
    neg_lead = m.group("neg_lead")
    if has_paren and neg_lead:
        return None, 0, False, False
    is_pct = bool(m.group("pct"))
    num_s = m.group("num").replace(",", "")
    frac = m.group("frac") or m.group("frac_only") or ""
    val = float(num_s)
    if not _ISFINITE(val):
        raise ValueError(f"Numeric cell literal overflowed float64: {raw!r}.")
    if neg_lead in ("-", "−", "–") or has_paren:
        val = -val
    return val, len(frac), is_pct, False


def _infer_float_decimals(val: float) -> int:
    av = abs(val)
    if av == 0.0:
        return 0
    if av >= 1e-6 and abs(val - round(val)) < 1e-12:
        return 0
    s = f"{av:.12g}"
    if "e" in s or "E" in s:
        mant, exp_s = s.lower().split("e")
        exp = int(exp_s)
        frac_len = len(mant.split(".")[1]) if "." in mant else 0
        return max(0, frac_len - exp)
    dot = s.find(".")
    return 0 if dot < 0 else len(s) - dot - 1


def _parse_cell_meta(
    cell: object,
    *,
    allow_percent: bool,
    dash_as_zero: bool,
) -> tuple[float | None, int, bool, bool, str, bool]:
    """Fail-closed cell metadata -> `(val, decimals, is_pct, is_dash, raw_text, is_str)`."""
    if cell is None:
        return None, 0, False, False, "", False
    if _pub._is_bool(cell):
        raise ValueError(f"Table cell cannot be bool, got {cell!r}.")
    t = type(cell)
    if t is int:
        try:
            fv = float(cell)  # type: ignore[arg-type]
        except OverflowError as exc:
            raise ValueError(f"Table cell int overflowed float64: {cell!r}.") from exc
        if not _ISFINITE(fv):
            raise ValueError(f"Table cell must be finite, got {cell!r}.")
        return fv, 0, False, False, str(cell), False
    if t is float:
        if not _ISFINITE(cell):  # type: ignore[arg-type]
            raise ValueError(f"Table cell must be finite (no NaN or Inf), got {cell!r}.")
        return cell, _infer_float_decimals(cell), False, False, str(cell), False  # type: ignore[return-value,arg-type]
    if t is str:
        txt = _clean_cell_text(cell)  # type: ignore[arg-type]
        val, dec, is_pct, is_dash = parse_cell_str_meta(cell)  # type: ignore[arg-type]
        if is_dash:
            return (0.0 if dash_as_zero else None), 0, False, True, txt, True
        if val is not None and is_pct and not allow_percent:
            return None, dec, True, False, txt, True
        return val, dec, is_pct, False, txt, True
    ndim = getattr(cell, "ndim", None)
    if ndim is not None:
        if ndim != 0:
            raise ValueError(f"Table cell must be a 1D scalar or string (high-d containers forbidden), got ndim={ndim}.")
    elif isinstance(cell, (bytes, bytearray, list, tuple, dict, set)) or hasattr(cell, "__len__"):
        raise ValueError(f"Table cell must be a 1D scalar or string (high-d containers forbidden), got {t.__name__}.")
    try:
        fv = float(cell)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Table cell must be finite scalar, string, or None, got {t.__name__}.") from exc
    if not _ISFINITE(fv):
        raise ValueError(f"Table cell must be finite (no NaN or Inf), got {cell!r}.")
    return fv, _infer_float_decimals(fv), False, False, str(cell), False


def _is_year_label(val: float, dec: int, raw_text: str, is_str: bool) -> bool:
    return (
        is_str
        and dec == 0
        and 1990.0 <= val <= 2035.0
        and "," not in raw_text
        and "$" not in raw_text
        and "(" not in raw_text
    )


def _parse_table_grid(
    table: object,
    *,
    header_rows: int | None,
    row_labels: object,
    col_headers: object,
    numeric_cols: object,
    allow_percent: bool,
    dash_as_zero: bool,
) -> tuple[
    int,
    int,
    list[list[tuple[float | None, int, bool, bool]]],
    int,
    list[str],
    list[str],
    list[int],
]:
    """Validate and parse a 2D rectangular table into grid, headers, row labels, and numeric cols."""
    if isinstance(table, (str, bytes, bytearray, dict, set)) or not hasattr(table, "__iter__"):
        raise ValueError(f"table must be a 2D sequence of rows, got {type(table).__name__}.")
    raw_rows = table if type(table) is list else list(table)  # type: ignore[arg-type]
    n_rows = len(raw_rows)
    if n_rows == 0:
        return 0, 0, [], 0, [], [], []

    n_cols: int | None = None
    grid: list[list[tuple[float | None, int, bool, bool]]] = []
    raw_texts: list[list[str]] = []
    is_strs: list[list[bool]] = []
    for r_idx, row in enumerate(raw_rows):
        if isinstance(row, (str, bytes, bytearray, dict, set)) or not hasattr(row, "__iter__"):
            raise ValueError(f"table[{r_idx}] must be a sequence of cells, got {type(row).__name__}.")
        row_seq = row if type(row) is list else list(row)  # type: ignore[arg-type]
        if n_cols is None:
            n_cols = len(row_seq)
        elif len(row_seq) != n_cols:
            raise ValueError(f"table must be rectangular: row 0 has {n_cols} cols, row {r_idx} has {len(row_seq)}.")
        g_row: list[tuple[float | None, int, bool, bool]] = []
        t_row: list[str] = []
        s_row: list[bool] = []
        for cell in row_seq:
            val, dec, is_pct, is_dash, txt, is_s = _parse_cell_meta(
                cell, allow_percent=allow_percent, dash_as_zero=dash_as_zero
            )
            g_row.append((val, dec, is_pct, is_dash))
            t_row.append(txt)
            s_row.append(is_s)
        grid.append(g_row)
        raw_texts.append(t_row)
        is_strs.append(s_row)

    assert n_cols is not None
    if n_cols == 0:
        return n_rows, 0, grid, 0, [""] * n_rows, [], []

    if col_headers is not None:
        if isinstance(col_headers, (str, bytes, bytearray, dict, set)) or not hasattr(col_headers, "__iter__"):
            raise ValueError("col_headers must be a sequence of strings.")
        hdr_list = [str(h) for h in col_headers]  # type: ignore[union-attr]
        if len(hdr_list) != n_cols:
            raise ValueError(f"col_headers length ({len(hdr_list)}) != n_cols ({n_cols}).")
    else:
        hdr_list = None

    if row_labels is not None:
        if isinstance(row_labels, (str, bytes, bytearray, dict, set)) or not hasattr(row_labels, "__iter__"):
            raise ValueError("row_labels must be a sequence of strings.")
        rlbl_list = [str(lb) for lb in row_labels]  # type: ignore[union-attr]
        if len(rlbl_list) != n_rows:
            raise ValueError(f"row_labels length ({len(rlbl_list)}) != n_rows ({n_rows}).")
    else:
        rlbl_list = None

    if header_rows is not None:
        if header_rows > n_rows:
            raise ValueError(f"header_rows ({header_rows}) > n_rows ({n_rows}).")
        hdr_end = header_rows
    elif hdr_list is not None:
        hdr_end = 0
    else:
        def _is_hdr_row(r: int) -> bool:
            non_yr = 0
            for c in range(n_cols):
                v, dec, _, is_dash = grid[r][c]
                if v is not None and not is_dash:
                    if not _is_year_label(v, dec, raw_texts[r][c], is_strs[r][c]):
                        non_yr += 1
            return non_yr == 0

        hdr_end = 0
        while hdr_end < min(4, n_rows) and _is_hdr_row(hdr_end):
            hdr_end += 1

    hdr_text = hdr_list if hdr_list is not None else [
        " ".join(raw_texts[r][c] for r in range(hdr_end)) for c in range(n_cols)
    ]

    if numeric_cols is not None:
        if isinstance(numeric_cols, (str, bytes, bytearray, dict, set)) or not hasattr(numeric_cols, "__iter__"):
            raise ValueError("numeric_cols must be a sequence of column indices.")
        num_cols: list[int] = []
        seen_nc: set[int] = set()
        for ci in numeric_cols:  # type: ignore[union-attr]
            if _pub._is_bool(ci) or not isinstance(ci, int) or ci < 0 or ci >= n_cols:
                raise ValueError(f"numeric_cols entry {ci!r} out of range [0, {n_cols}).")
            if ci not in seen_nc:
                seen_nc.add(ci)
                num_cols.append(ci)
        r_labels = rlbl_list if rlbl_list is not None else [
            (raw_texts[r][0] if 0 not in seen_nc else "") for r in range(n_rows)
        ]
    else:
        if rlbl_list is not None:
            start_col = 0
            r_labels = rlbl_list
        else:
            c0_text = sum(
                1 for r in range(hdr_end, n_rows) if raw_texts[r][0] and grid[r][0][0] is None and not grid[r][0][3]
            )
            c0_num_nonyr = sum(
                1
                for r in range(hdr_end, n_rows)
                if grid[r][0][0] is not None
                and not grid[r][0][3]
                and not _is_year_label(grid[r][0][0], grid[r][0][1], raw_texts[r][0], is_strs[r][0])  # type: ignore[arg-type]
            )
            if n_cols >= 2 and (c0_text > 0 or c0_num_nonyr == 0):
                start_col = 1
                r_labels = [raw_texts[r][0] for r in range(n_rows)]
            else:
                start_col = 0
                r_labels = [""] * n_rows

        num_cols = []
        for c in range(start_col, n_cols):
            hdr_clean = _EXCEPT_NOTE_RE.sub("", hdr_text[c])
            if _NON_ADD_HDR_RE.search(hdr_clean):
                continue
            cnt = sum(
                1
                for r in range(hdr_end, n_rows)
                if grid[r][c][0] is not None and (allow_percent or not grid[r][c][2]) and not grid[r][c][3]
            )
            dash_cnt = sum(1 for r in range(hdr_end, n_rows) if grid[r][c][3])
            pct_cnt = sum(1 for r in range(hdr_end, n_rows) if grid[r][c][2])
            if (cnt >= 2 and (allow_percent or pct_cnt < 0.25 * cnt)) or (
                cnt >= 1 and dash_cnt >= 3 and (allow_percent or pct_cnt == 0)
            ):
                num_cols.append(c)

    return n_rows, n_cols, grid, hdr_end, r_labels, hdr_text, num_cols


# ---------------------------------------------------------------------------
# Tolerance Helpers & Zero-Leakage Sibling-Consensus Equation Discovery
# ---------------------------------------------------------------------------


def _safe_fsum(vals: object, context: str) -> float:
    try:
        res = _FSUM(vals)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise ValueError(f"{context} overflowed float64 range.") from exc
    if not _ISFINITE(res):
        raise ValueError(f"{context} produced non-finite float64.")
    return res


def _compute_eq_tol(
    vals_and_decs: list[tuple[float, int]],
    tol_mode: str,
    abs_tol: float | None,
    rel_tol: float,
) -> float:
    scale = _safe_fsum((abs(v) for v, _ in vals_and_decs), "equation scale")
    if abs_tol is not None:
        tol = abs_tol * float(len(vals_and_decs)) + rel_tol * scale
        if not _ISFINITE(tol):
            raise ValueError("equation tolerance overflowed float64 range.")
        return tol
    max_d = max((d for _, d in vals_and_decs), default=0)
    u = 10.0 ** (-max_d)
    if tol_mode == "unit1":
        tol = 1.0 * u + rel_tol * scale
    else:
        k = max(1, len(vals_and_decs) - 1)
        tol = max(1.0, 0.5 * k) * u + rel_tol * scale
    if not _ISFINITE(tol):
        raise ValueError("equation tolerance overflowed float64 range.")
    return tol


def _discover_equations_from_parsed(
    n_rows: int,
    grid: list[list[tuple[float | None, int, bool, bool]]],
    hdr_end: int,
    r_labels: list[str],
    hdr_text: list[str],
    num_cols: list[int],
    *,
    tol_mode: str,
    abs_tol: float | None,
    rel_tol: float,
    min_col_consensus: int,
    min_row_consensus: int,
    allow_hybrid_2col: bool,
    min_2col_consensus: int,
    allow_percent: bool,
) -> tuple[tuple[_pub.TableEquation, ...], tuple[_pub.TableEquation, ...]]:
    row_non_add = [False] * n_rows
    in_non_add_sec = False
    for r in range(hdr_end, n_rows):
        lbl = r_labels[r]
        has_num = any(grid[r][c][0] is not None for c in num_cols)
        if not has_num and lbl:
            in_non_add_sec = bool(_NON_ADD_ROW_RE.search(lbl))
            row_non_add[r] = in_non_add_sec
        else:
            row_non_add[r] = in_non_add_sec or bool(_NON_ADD_ROW_RE.search(lbl))

    # 1. Vertical equations via sibling-column consensus
    v_eqs: list[_pub.TableEquation] = []
    subtotal_spans: dict[int, set[int]] = {}
    if len(num_cols) >= 2:
        for r in range(hdr_end + 1, n_rows):
            if row_non_add[r]:
                continue
            pop_cols = [
                c for c in num_cols if grid[r][c][0] is not None and (allow_percent or not grid[r][c][2])
            ]
            if len(pop_cols) < 2:
                continue
            if all(abs(float(grid[r][c][0])) < 1e-9 for c in pop_cols):  # type: ignore[arg-type]
                continue

            cands: list[tuple[str, list[tuple[int, int]]]] = []
            # (A) Contiguous vertical block stopping at blank / non-add / prior subtotal
            block: list[tuple[int, int]] = []
            for rr in range(r - 1, hdr_end - 1, -1):
                if all(grid[rr][c][0] is None for c in num_cols) or row_non_add[rr] or rr in subtotal_spans:
                    break
                block.append((rr, 1))
                if len(block) >= 2:
                    cands.append(("vert_sum", list(reversed(block))))
            # (B) Nested vertical block jumping over prior subtotal spans
            nested: list[tuple[int, int]] = []
            rr = r - 1
            used_sub = False
            while rr >= hdr_end:
                if all(grid[rr][c][0] is None for c in num_cols):
                    if not used_sub:
                        break
                    rr -= 1
                    continue
                if row_non_add[rr]:
                    break
                if rr in subtotal_spans:
                    nested.append((rr, 1))
                    used_sub = True
                    rr = min(subtotal_spans[rr]) - 1
                else:
                    nested.append((rr, 1))
                    rr -= 1
                if used_sub and len(nested) >= 2:
                    cands.append(("vert_nested", list(reversed(nested))))
            # (C) Strictly adjacent 2-term signed diff (income-statement cascade)
            if r - 2 >= hdr_end:
                a, b = r - 2, r - 1
                if (
                    any(grid[a][c][0] is not None for c in num_cols)
                    and any(grid[b][c][0] is not None for c in num_cols)
                    and not row_non_add[a]
                    and not row_non_add[b]
                ):
                    cands.append(("vert_diff", [(a, 1), (b, -1)]))

            best_cand: tuple[tuple[float, int, int, int], str, list[tuple[int, int]], int, int, list[int]] | None = None
            is_explicit_total = bool(_TOTAL_ROW_RE.search(r_labels[r]))
            for kind, terms in cands:
                agree = elig = nz_target_agree = nontrivial = 0
                elig_cols: list[int] = []
                for c in pop_cols:
                    tv, tdec, _, _ = grid[r][c]
                    assert tv is not None
                    tvals = [(grid[sr][c][0], grid[sr][c][1], sg) for sr, sg in terms]
                    if any(x[0] is None for x in tvals):
                        continue
                    elig += 1
                    elig_cols.append(c)
                    tol = _compute_eq_tol(
                        [(tv, tdec)] + [(float(v), d) for v, d, _ in tvals],  # type: ignore[arg-type]
                        tol_mode,
                        abs_tol,
                        rel_tol,
                    )
                    resid = _safe_fsum([*(sg * float(v) for v, _, sg in tvals), -tv], "vertical equation sum")  # type: ignore[arg-type]
                    slack = min(1e-9, 1e-6 * tol) if abs_tol is None else 0.0
                    if abs(resid) <= tol + slack:
                        agree += 1
                        if abs(tv) > tol:
                            nz_target_agree += 1
                        if sum(1 for v, _, _ in tvals if abs(float(v)) > tol) >= 2:  # type: ignore[arg-type]
                            nontrivial += 1

                req_agree = max(2, math.ceil(0.60 * elig))
                ok_strict = (
                    elig >= min_col_consensus
                    and agree >= req_agree
                    and nz_target_agree >= min(2, req_agree)
                    and nontrivial >= 1
                )
                ok_2col = (
                    allow_hybrid_2col
                    and elig == 2
                    and is_explicit_total
                    and kind in ("vert_sum", "vert_nested")
                    and agree >= min_2col_consensus
                    and nz_target_agree >= 1
                    and nontrivial >= 1
                )
                if ok_strict or ok_2col:
                    score = (
                        agree / float(elig),
                        agree,
                        1 if kind == "vert_nested" else (0 if kind == "vert_sum" else -1),
                        len(terms),
                    )
                    if best_cand is None or score > best_cand[0]:
                        best_cand = (score, kind, terms, agree, elig, elig_cols)

            if best_cand is not None:
                _, kind, terms, agree, elig, elig_cols = best_cand
                v_eqs.append(
                    _pub.TableEquation(
                        axis="vertical",
                        target_index=r,
                        terms=tuple((sr, sg) for sr, sg in terms),
                        kind=kind,
                        agree_count=agree,
                        eligible_count=elig,
                        eligible_lines=tuple(elig_cols),
                    )
                )
                cov: set[int] = set()
                for sr, _ in terms:
                    cov.add(sr)
                    if sr in subtotal_spans:
                        cov.update(subtotal_spans[sr])
                subtotal_spans[r] = cov

    # 2. Horizontal equations via sibling-row consensus (supports nested horizontal subtotals!)
    h_eqs: list[_pub.TableEquation] = []
    if len(num_cols) >= 3:
        used_targets: set[int] = set()
        seen_col_sets: set[frozenset[int]] = set()
        h_sub_spans: dict[int, set[int]] = {}  # col position in num_cols -> covered positions

        def _eval_h_cand(
            kind: str,
            tc: int,
            terms: list[tuple[int, int]],
        ) -> tuple[int, int, list[int]] | None:
            cset = frozenset([tc] + [sc for sc, _ in terms])
            if tc in used_targets or cset in seen_col_sets:
                return None
            agree = elig = nz_target_agree = nontrivial = 0
            elig_rows: list[int] = []
            for r in range(hdr_end, n_rows):
                if row_non_add[r]:
                    continue
                tv, tdec, tpct, _ = grid[r][tc]
                if tv is None or (tpct and not allow_percent):
                    continue
                tvals = [(grid[r][sc][0], grid[r][sc][1], sg) for sc, sg in terms]
                if any(x[0] is None for x in tvals):
                    continue
                if abs(tv) < 1e-9 and all(abs(float(x[0])) < 1e-9 for x in tvals):  # type: ignore[arg-type]
                    continue
                elig += 1
                elig_rows.append(r)
                tol = _compute_eq_tol(
                    [(tv, tdec)] + [(float(v), d) for v, d, _ in tvals],  # type: ignore[arg-type]
                    tol_mode,
                    abs_tol,
                    rel_tol,
                )
                resid = _safe_fsum([*(sg * float(v) for v, _, sg in tvals), -tv], "horizontal equation sum")  # type: ignore[arg-type]
                slack = min(1e-9, 1e-6 * tol) if abs_tol is None else 0.0
                if abs(resid) <= tol + slack:
                    agree += 1
                    if abs(tv) > tol:
                        nz_target_agree += 1
                    if sum(1 for v, _, _ in tvals if abs(float(v)) > tol) >= 2:  # type: ignore[arg-type]
                        nontrivial += 1
            req_agree = 2 if elig == 3 else max(2, math.ceil(0.75 * elig))
            if (
                elig >= min_row_consensus
                and agree >= req_agree
                and nz_target_agree >= min(2, req_agree)
                and nontrivial >= min(2, req_agree)
            ):
                return agree, elig, elig_rows
            return None

        # (a) First check full-table sum (last or first col) and adjacent 2-col diffs
        base_cands: list[tuple[str, int, list[tuple[int, int]]]] = [
            ("h_last_sum", num_cols[-1], [(c, 1) for c in num_cols[:-1]]),
            ("h_first_sum", num_cols[0], [(c, 1) for c in num_cols[1:]]),
        ]
        for k in range(2, len(num_cols)):
            base_cands.append(("h_diff_ab", num_cols[k], [(num_cols[k - 2], 1), (num_cols[k - 1], -1)]))
            base_cands.append(("h_diff_ba", num_cols[k], [(num_cols[k - 1], 1), (num_cols[k - 2], -1)]))
        for kind, tc, terms in base_cands:
            ev = _eval_h_cand(kind, tc, terms)
            if ev is not None:
                agree, elig, elig_rows = ev
                h_eqs.append(
                    _pub.TableEquation(
                        axis="horizontal",
                        target_index=tc,
                        terms=tuple(terms),
                        kind=kind,
                        agree_count=agree,
                        eligible_count=elig,
                        eligible_lines=tuple(elig_rows),
                    )
                )
                used_targets.add(tc)
                seen_col_sets.add(frozenset([tc] + [sc for sc, _ in terms]))

        # (b) Left-to-right explicit subtotal / total / consolidated blocks & nested horizontal sums
        for k in range(2, len(num_cols)):
            tc = num_cols[k]
            if tc in used_targets or not _H_TOTAL_HDR_RE.search(hdr_text[tc]):
                continue
            cand_list: list[tuple[str, list[tuple[int, int]]]] = []
            # Contiguous block stopping at prior horizontal subtotal
            blk: list[tuple[int, int]] = []
            for j in range(k - 1, -1, -1):
                if j in h_sub_spans:
                    break
                blk.append((num_cols[j], 1))
                if len(blk) >= 2:
                    cand_list.append(("h_block_sum", list(reversed(blk))))
            # Nested jump over prior horizontal subtotals (e.g., H1 + H2 = Total)
            nst: list[tuple[int, int]] = []
            j = k - 1
            used_hsub = False
            while j >= 0:
                if j in h_sub_spans:
                    nst.append((num_cols[j], 1))
                    used_hsub = True
                    j = min(h_sub_spans[j]) - 1
                else:
                    nst.append((num_cols[j], 1))
                    j -= 1
                if used_hsub and len(nst) >= 2:
                    cand_list.append(("h_nested_sum", list(reversed(nst))))
            # Also full prefix blocks (for tables with non-nested subtotal headers)
            for s_idx in range(0, k - 1):
                cand_list.append(("h_block_sum", [(num_cols[j2], 1) for j2 in range(s_idx, k)]))

            best_h: tuple[tuple[float, int, int, int], str, list[tuple[int, int]], int, int, list[int]] | None = None
            for kind, terms in cand_list:
                ev = _eval_h_cand(kind, tc, terms)
                if ev is not None:
                    agree, elig, elig_rows = ev
                    sc_key = (agree / float(elig), agree, 1 if kind == "h_nested_sum" else 0, len(terms))
                    if best_h is None or sc_key > best_h[0]:
                        best_h = (sc_key, kind, terms, agree, elig, elig_rows)
            if best_h is not None:
                _, kind, terms, agree, elig, elig_rows = best_h
                h_eqs.append(
                    _pub.TableEquation(
                        axis="horizontal",
                        target_index=tc,
                        terms=tuple(terms),
                        kind=kind,
                        agree_count=agree,
                        eligible_count=elig,
                        eligible_lines=tuple(elig_rows),
                    )
                )
                used_targets.add(tc)
                seen_col_sets.add(frozenset([tc] + [sc for sc, _ in terms]))
                pos_by_col = {col_i: pos_i for pos_i, col_i in enumerate(num_cols)}
                cov_h: set[int] = set()
                for sc, _ in terms:
                    p_sc = pos_by_col[sc]
                    cov_h.add(p_sc)
                    if p_sc in h_sub_spans:
                        cov_h.update(h_sub_spans[p_sc])
                h_sub_spans[k] = cov_h

    return tuple(v_eqs), tuple(h_eqs)


def discover_table_equations_impl(
    table: object,
    *,
    header_rows: int | None,
    row_labels: object,
    col_headers: object,
    numeric_cols: object,
    tol_mode: str,
    abs_tol: float | None,
    rel_tol: float,
    min_col_consensus: int,
    min_row_consensus: int,
    allow_hybrid_2col: bool,
    min_2col_consensus: int,
    allow_percent: bool,
    dash_as_zero: bool,
) -> tuple[tuple[_pub.TableEquation, ...], tuple[_pub.TableEquation, ...]]:
    n_rows, _n_cols, grid, hdr_end, r_labels, hdr_text, num_cols = _parse_table_grid(
        table,
        header_rows=header_rows,
        row_labels=row_labels,
        col_headers=col_headers,
        numeric_cols=numeric_cols,
        allow_percent=allow_percent,
        dash_as_zero=dash_as_zero,
    )
    if n_rows == 0 or not num_cols:
        return (), ()
    return _discover_equations_from_parsed(
        n_rows,
        grid,
        hdr_end,
        r_labels,
        hdr_text,
        num_cols,
        tol_mode=tol_mode,
        abs_tol=abs_tol,
        rel_tol=rel_tol,
        min_col_consensus=min_col_consensus,
        min_row_consensus=min_row_consensus,
        allow_hybrid_2col=allow_hybrid_2col,
        min_2col_consensus=min_2col_consensus,
        allow_percent=allow_percent,
    )


# ---------------------------------------------------------------------------
# Unified Cycle-Safe Interlocking 1D Graph Builder (Vertical & Horizontal)
# ---------------------------------------------------------------------------


def _build_interlocking_1d_graph(
    line_tag: str,
    pop_eqs: list[tuple[int, tuple[tuple[int, int], ...], str]],
    vals_by_idx: dict[int, float],
    decs_by_idx: dict[int, int],
    labels_by_idx: dict[int, str],
    nonneg_indices: set[int],
    *,
    tol_mode: str,
    abs_tol: float | None,
) -> tuple[list[_hcv.CycleEdge], list[_hcv.EdgeBound]]:
    """Build a canonical shared-node 1D additive Hodge graph preserving DAG diamonds, overlaps, & dup targets.

    Guarantees:
      1. Every valid equation in `pop_eqs` (including duplicate explicit targets) contributes
         exactly +1 fundamental cycle matching `sum(sign_i * val_i) - val_target == 0` with
         summed cycle tolerance >= `req_cycle_tol` (ZERO dropped DAG diamonds and ZERO false
         positives from inherited tighter tolerances on shared edges!).
      2. Overlapping subtotals and shared terms share canonical edges whenever the 1D
         graphic matroid allows, falling back cleanly to a non-colliding auxiliary cycle on
         non-graphic coefficient-2 diamonds.
      3. Cycle-safe per-path `visiting_eqs` + `emitted_eqs` eliminates infinite recursion on
         cyclic custom equation specifications.
      4. `EdgeBound`s reference exact integer edge indices (immune to duplicate labels in
         auxiliary diamond cycles).
    """
    edges: list[_hcv.CycleEdge] = []
    edge_bounds: list[_hcv.EdgeBound] = []
    placed_span: dict[int, tuple[str, str]] = {}
    placed_edge_idx: dict[int, int] = {}
    placed_eq_dec: dict[int, int] = {}
    emitted_eqs: set[int] = set()
    visiting_eqs: set[int] = set()
    node_seq = 0

    eq_ids_by_target: dict[int, list[int]] = {}
    for eid, (tr, _terms, _kind) in enumerate(pop_eqs):
        eq_ids_by_target.setdefault(tr, []).append(eid)

    def new_node(tag: str) -> str:
        nonlocal node_seq
        node_seq += 1
        return f"{line_tag}_{tag}_{node_seq}"

    def eq_tol_params(tr: int, terms: tuple[tuple[int, int], ...]) -> tuple[float, float, int]:
        n_edges_cyc = float(len(terms) + 1)
        max_d = max([decs_by_idx[tr]] + [decs_by_idx[sr] for sr, _ in terms])
        if abs_tol is not None:
            return abs_tol * n_edges_cyc, abs_tol, max_d
        u_unit = 10.0 ** (-max_d)
        if tol_mode == "unit1":
            return u_unit, u_unit / n_edges_cyc, max_d
        return 0.5 * n_edges_cyc * u_unit, 0.5 * u_unit, max_d

    def _can_reuse(idx: int, cur_max_d: int) -> bool:
        if idx not in placed_span:
            return False
        return abs_tol is not None or placed_eq_dec.get(idx) == cur_max_d

    def calc_new_edge_tol(req_cyc_tol: float, reused_eids: list[int], n_new: int, base_ptol: float) -> float:
        sum_reused = _FSUM(float(edges[ei].tol or 0.0) for ei in reused_eids)
        shortfall = req_cyc_tol - sum_reused
        if n_new <= 0:
            if shortfall > 0.0 and reused_eids:
                bump = math.nextafter(shortfall / float(len(reused_eids)), math.inf)
                for ei in reused_eids:
                    ed = edges[ei]
                    edges[ei] = _hcv.CycleEdge(ed.u, ed.v, ed.value, tol=float(ed.tol or 0.0) + bump, label=ed.label)
            return base_ptol
        cand = max(base_ptol, shortfall / float(n_new))
        return math.nextafter(cand, math.inf) if cand > 0.0 else 0.0

    def add_cell_edge(u: str, v: str, idx: int, ptol: float, eq_dec: int, *, record_primary: bool = True) -> int:
        eidx = len(edges)
        edges.append(_hcv.CycleEdge(u, v, vals_by_idx[idx], tol=ptol, label=labels_by_idx[idx]))
        if record_primary and idx not in placed_span:
            placed_span[idx] = (u, v)
            placed_edge_idx[idx] = eidx
            placed_eq_dec[idx] = eq_dec
        if idx in nonneg_indices:
            edge_bounds.append(_hcv.EdgeBound(eidx, min_value=0.0))
        return eidx

    def emit_chain(u_start: str, v_end: str, chain_terms: list[tuple[int, int]], ptol: float, eq_dec: int, tag: str, *, record_primary: bool = True) -> None:
        cur = u_start
        last_i = len(chain_terms) - 1
        for i, (sr, sg) in enumerate(chain_terms):
            nxt = v_end if i == last_i else new_node(f"{tag}_{i}")
            if sg == 1:
                add_cell_edge(cur, nxt, sr, ptol, eq_dec, record_primary=record_primary)
            else:
                add_cell_edge(nxt, cur, sr, ptol, eq_dec, record_primary=record_primary)
            cur = nxt

    def emit_auxiliary_eq(eid: int, tr: int, terms: tuple[tuple[int, int], ...], req_cyc_tol: float, base_ptol: float, eq_dec: int) -> None:
        ptol = calc_new_edge_tol(req_cyc_tol, [], len(terms) + 1, base_ptol)
        u0, v0 = new_node(f"aux0_{eid}_{tr}"), new_node(f"aux1_{eid}_{tr}")
        add_cell_edge(u0, v0, tr, ptol, eq_dec, record_primary=(tr not in placed_span))
        emit_chain(u0, v0, list(terms), ptol, eq_dec, f"auxs_{eid}_{tr}", record_primary=False)

    def _find_longest_placed_chain(
        terms: tuple[tuple[int, int], ...],
        cur_max_d: int,
    ) -> tuple[str, str, set[int]] | None:
        """Find longest directed path among precision-compatible already-placed terms."""
        placed_items: list[tuple[int, int, str, str]] = []
        for idx_t, (sr, sg) in enumerate(terms):
            if _can_reuse(sr, cur_max_d):
                sp = placed_span[sr]
                a_s, b_s = sp if sg == 1 else (sp[1], sp[0])
                placed_items.append((idx_t, sr, a_s, b_s))
        if not placed_items:
            return None
        best: tuple[str, str, set[int]] | None = None
        for idx0, sr0, a0, b0 in placed_items:
            used = {idx0}
            used_srs = {sr0}
            start_n, end_n = a0, b0
            changed = True
            while changed:
                changed = False
                for idx1, sr1, a1, b1 in placed_items:
                    if idx1 in used or sr1 in used_srs:
                        continue
                    if a1 == end_n and b1 != start_n:
                        end_n = b1
                        used.add(idx1)
                        used_srs.add(sr1)
                        changed = True
                    elif b1 == start_n and a1 != end_n:
                        start_n = a1
                        used.add(idx1)
                        used_srs.add(sr1)
                        changed = True
            if best is None or len(used) > len(best[2]):
                best = (start_n, end_n, used)
        return best

    def expand_eq(eid: int) -> None:
        if eid in emitted_eqs or eid in visiting_eqs:
            return
        visiting_eqs.add(eid)
        try:
            tr, terms, _kind = pop_eqs[eid]
            req_cyc_tol, base_ptol, cur_max_d = eq_tol_params(tr, terms)
            emitted_eqs.add(eid)

            if _can_reuse(tr, cur_max_d):
                u_t, v_t = placed_span[tr]
                tr_eidx = placed_edge_idx[tr]
                placed_idxs = [i for i, (sr, _) in enumerate(terms) if sr in placed_span]
                if not placed_idxs:
                    ptol = calc_new_edge_tol(req_cyc_tol, [tr_eidx], len(terms), base_ptol)
                    emit_chain(u_t, v_t, list(terms), ptol, cur_max_d, f"s{eid}_{tr}", record_primary=True)
                elif len(placed_idxs) == 1 and _can_reuse(terms[placed_idxs[0]][0], cur_max_d):
                    pi = placed_idxs[0]
                    sr0, sg0 = terms[pi]
                    u_s, v_s = placed_span[sr0]
                    a_s, b_s = (u_s, v_s) if sg0 == 1 else (v_s, u_s)
                    rem = [terms[i] for i in range(len(terms)) if i != pi]
                    if a_s == u_t and b_s != v_t and rem:
                        ptol = calc_new_edge_tol(req_cyc_tol, [tr_eidx, placed_edge_idx[sr0]], len(rem), base_ptol)
                        emit_chain(b_s, v_t, rem, ptol, cur_max_d, f"sp{eid}_{tr}", record_primary=True)
                    elif b_s == v_t and a_s != u_t and rem:
                        ptol = calc_new_edge_tol(req_cyc_tol, [tr_eidx, placed_edge_idx[sr0]], len(rem), base_ptol)
                        emit_chain(u_t, a_s, rem, ptol, cur_max_d, f"sp{eid}_{tr}", record_primary=True)
                    else:
                        emit_auxiliary_eq(eid, tr, terms, req_cyc_tol, base_ptol, cur_max_d)
                else:
                    chain = _find_longest_placed_chain(terms, cur_max_d)
                    if chain is not None:
                        c_start, c_end, cov = chain
                        rem = [terms[i] for i in range(len(terms)) if i not in cov]
                        reused = [tr_eidx] + [placed_edge_idx[terms[i][0]] for i in cov]
                        if not rem and c_start == u_t and c_end == v_t:
                            calc_new_edge_tol(req_cyc_tol, reused, 0, base_ptol)
                        elif rem and c_start == u_t and c_end != v_t and all(sr not in placed_span for sr, _ in rem):
                            ptol = calc_new_edge_tol(req_cyc_tol, reused, len(rem), base_ptol)
                            emit_chain(c_end, v_t, rem, ptol, cur_max_d, f"sp{eid}_{tr}", record_primary=True)
                        elif rem and c_end == v_t and c_start != u_t and all(sr not in placed_span for sr, _ in rem):
                            ptol = calc_new_edge_tol(req_cyc_tol, reused, len(rem), base_ptol)
                            emit_chain(u_t, c_start, rem, ptol, cur_max_d, f"sp{eid}_{tr}", record_primary=True)
                        else:
                            emit_auxiliary_eq(eid, tr, terms, req_cyc_tol, base_ptol, cur_max_d)
                    else:
                        emit_auxiliary_eq(eid, tr, terms, req_cyc_tol, base_ptol, cur_max_d)
            elif tr in placed_span:
                # Target was placed at a different rounding precision -> emit independent cycle at own precision
                emit_auxiliary_eq(eid, tr, terms, req_cyc_tol, base_ptol, cur_max_d)
            else:
                chain = _find_longest_placed_chain(terms, cur_max_d)
                if chain is None:
                    if any(sr in placed_span for sr, _ in terms):
                        emit_auxiliary_eq(eid, tr, terms, req_cyc_tol, base_ptol, cur_max_d)
                    else:
                        ptol = calc_new_edge_tol(req_cyc_tol, [], len(terms) + 1, base_ptol)
                        u0, v0 = new_node(f"r0_{eid}_{tr}"), new_node(f"r1_{eid}_{tr}")
                        add_cell_edge(u0, v0, tr, ptol, cur_max_d, record_primary=True)
                        emit_chain(u0, v0, list(terms), ptol, cur_max_d, f"s{eid}_{tr}", record_primary=True)
                else:
                    c_start, c_end, cov = chain
                    rem = [terms[i] for i in range(len(terms)) if i not in cov]
                    reused = [placed_edge_idx[terms[i][0]] for i in cov]
                    if not rem:
                        ptol = calc_new_edge_tol(req_cyc_tol, reused, 1, base_ptol)
                        add_cell_edge(c_start, c_end, tr, ptol, cur_max_d, record_primary=True)
                    else:
                        ptol = calc_new_edge_tol(req_cyc_tol, reused, len(rem) + 1, base_ptol)
                        v_end = new_node(f"re_{eid}_{tr}")
                        cur = c_end
                        last_i = len(rem) - 1
                        for i, (sr, sg) in enumerate(rem):
                            nxt = v_end if i == last_i else new_node(f"sm{eid}_{tr}_{i}")
                            rec_p = sr not in placed_span
                            if sg == 1:
                                add_cell_edge(cur, nxt, sr, ptol, cur_max_d, record_primary=rec_p)
                            else:
                                add_cell_edge(nxt, cur, sr, ptol, cur_max_d, record_primary=rec_p)
                            cur = nxt
                        add_cell_edge(c_start, v_end, tr, ptol, cur_max_d, record_primary=True)

            for sr, _ in terms:
                for child_eid in eq_ids_by_target.get(sr, ()):
                    if child_eid not in emitted_eqs:
                        expand_eq(child_eid)
        finally:
            visiting_eqs.discard(eid)

    pop_used_as_child = {sr for _tr, terms, _kind in pop_eqs for sr, _ in terms}
    root_eids = [eid for eid, (tr, _terms, _kind) in enumerate(pop_eqs) if tr not in pop_used_as_child]
    for eid in root_eids:
        expand_eq(eid)
    for eid in range(len(pop_eqs)):
        if eid not in emitted_eqs:
            expand_eq(eid)

    return edges, edge_bounds


# ---------------------------------------------------------------------------
# Signed-Delta Cycle Extraction & 2D Product Hodge Localization
# ---------------------------------------------------------------------------


def _extract_cycle_edge_deltas(
    edges: list[_hcv.CycleEdge],
    res: _hcv.CycleVerificationResult,
    rel_tol: float,
) -> list[dict[str, object]]:
    """Extract orientation-invariant per-cell signed deltas across ALL violated cycles."""
    out: list[dict[str, object]] = []
    if res.is_consistent or not res.violated_cycles:
        return out

    for ci, vc in enumerate(res.violated_cycles):
        eids = vc.edge_indices
        chord_idx = vc.chord_index
        other_eids = [ei for ei in eids if ei != chord_idx]
        adj: dict[object, list[tuple[object, int, int]]] = {}
        for ei in other_eids:
            ed = edges[ei]
            adj.setdefault(ed.u, []).append((ed.v, ei, 1))
            adj.setdefault(ed.v, []).append((ed.u, ei, -1))

        ch = edges[chord_idx]
        signed_edges: list[tuple[int, int]] = [(chord_idx, 1)]
        if ch.u != ch.v and other_eids:
            visited: set[object] = {ch.v}
            parent: dict[object, tuple[object, int, int]] = {}
            q: list[object] = [ch.v]
            qi = 0
            found = False
            while qi < len(q) and not found:
                cur = q[qi]
                qi += 1
                for nxt, ei, sg in adj.get(cur, ()):
                    if nxt in visited:
                        continue
                    visited.add(nxt)
                    parent[nxt] = (cur, ei, sg)
                    if nxt == ch.u:
                        found = True
                        break
                    q.append(nxt)
            if found:
                cur_n = ch.u
                while cur_n != ch.v:
                    prev_n, ei, sg = parent[cur_n]
                    signed_edges.append((ei, sg))
                    cur_n = prev_n

        recomp = _FSUM(sg * float(edges[ei].value) for ei, sg in signed_edges)
        if abs(recomp - vc.curl) > abs(-recomp - vc.curl):
            signed_edges = [(ei, -sg) for ei, sg in signed_edges]

        scale = _FSUM(abs(float(edges[ei].value)) for ei, _ in signed_edges)
        eff_tol = float(vc.tolerance) + rel_tol * scale
        cell_deltas: dict[str, tuple[float, int, float]] = {}
        for ei, sg in signed_edges:
            lbl = edges[ei].label
            if lbl:
                cell_deltas[lbl] = (sg * float(vc.curl), sg, eff_tol)

        out.append({
            "cycle_idx": ci,
            "curl": float(vc.curl),
            "tol": eff_tol,
            "scale": scale,
            "signed_edges": signed_edges,
            "cell_deltas": cell_deltas,
        })
    return out


def _refine_all_violated_cycles_1d(
    res: _hcv.CycleVerificationResult,
    edges: list[_hcv.CycleEdge],
    edge_bounds: list[_hcv.EdgeBound],
    rel_tol: float,
) -> set[str]:
    """Refine every violated cycle's best covering ambiguity class (no `class_index=0` drop!)."""
    if res.is_consistent or not res.ambiguity_classes:
        return set()

    n_vc = len(res.violated_cycles)
    covered_vc: set[int] = set()
    refined: set[str] = set()

    # Always refine top ambiguity class(es) first (matches single-fault [U2] tie-breaking)
    ref0 = _hcv.refine_suspects_with_inequalities(
        res, edges, edge_bounds=edge_bounds, tol=0.0, rtol=rel_tol, class_index=0, include_tied_top_classes=True
    )
    top_k = res.ambiguity_classes[0].rank_key()
    for ac in res.ambiguity_classes:
        if ac.rank_key() == top_k:
            covered_vc.update(ac.violated_cycle_indices)
    if ref0.refined_labels:
        refined.update(lb for lb in ref0.refined_labels if lb)
    else:
        for ac in res.ambiguity_classes:
            if ac.rank_key() == top_k:
                refined.update(lb for lb in ac.labels if lb)

    # Cover any remaining violated cycles (e.g., 2nd fault in a disjoint block of the same column/row)
    if len(covered_vc) < n_vc:
        for ci in range(n_vc):
            if ci in covered_vc:
                continue
            cov_idxs = [ai for ai, ac in enumerate(res.ambiguity_classes) if ci in ac.violated_cycle_indices]
            if not cov_idxs:
                continue
            min_cc = min(res.ambiguity_classes[ai].clean_cycle_count for ai in cov_idxs)
            best_ais = [ai for ai in cov_idxs if res.ambiguity_classes[ai].clean_cycle_count == min_cc]
            for ai in best_ais:
                covered_vc.update(res.ambiguity_classes[ai].violated_cycle_indices)
                ref_i = _hcv.refine_suspects_with_inequalities(
                    res, edges, edge_bounds=edge_bounds, tol=0.0, rtol=rel_tol, class_index=ai, include_tied_top_classes=False
                )
                if ref_i.refined_labels:
                    refined.update(lb for lb in ref_i.refined_labels if lb)
                else:
                    refined.update(lb for lb in res.ambiguity_classes[ai].labels if lb)
    return refined


def _validate_explicit_equations(
    eqs: object,
    axis: str,
    limit: int,
    line_limit: int,
) -> tuple[_pub.TableEquation, ...]:
    if isinstance(eqs, (str, bytes, bytearray, dict, set)) or not hasattr(eqs, "__iter__"):
        raise ValueError(f"{axis}_equations must be a sequence of TableEquation.")
    out: list[_pub.TableEquation] = []
    for i, eq in enumerate(eqs):  # type: ignore[union-attr]
        if not isinstance(eq, _pub.TableEquation):
            raise ValueError(f"{axis}_equations[{i}] must be TableEquation, got {type(eq).__name__}.")
        if eq.axis != axis:
            raise ValueError(f"{axis}_equations[{i}].axis must be {axis!r}, got {eq.axis!r}.")
        if _pub._is_bool(eq.target_index) or not isinstance(eq.target_index, int) or not (0 <= eq.target_index < limit):
            raise ValueError(f"{axis}_equations[{i}].target_index {eq.target_index!r} out of range [0, {limit}).")
        if not eq.terms:
            raise ValueError(f"{axis}_equations[{i}].terms cannot be empty.")
        clean_terms: list[tuple[int, int]] = []
        for sr, sg in eq.terms:
            if _pub._is_bool(sr) or not isinstance(sr, int) or not (0 <= sr < limit):
                raise ValueError(f"{axis}_equations[{i}] term index {sr!r} out of range [0, {limit}).")
            if _pub._is_bool(sg) or sg not in (1, -1):
                raise ValueError(f"{axis}_equations[{i}] term sign must be +1 or -1, got {sg!r}.")
            clean_terms.append((sr, int(sg)))
        if isinstance(eq.eligible_lines, (str, bytes, bytearray, dict, set)) or not hasattr(eq.eligible_lines, "__iter__"):
            raise ValueError(f"{axis}_equations[{i}].eligible_lines must be a sequence of ints.")
        clean_lines: list[int] = []
        for li in eq.eligible_lines:
            if _pub._is_bool(li) or not isinstance(li, int) or not (0 <= li < line_limit):
                raise ValueError(f"{axis}_equations[{i}].eligible_lines entry {li!r} out of range [0, {line_limit}).")
            clean_lines.append(int(li))
        out.append(
            _pub.TableEquation(
                axis=axis,
                target_index=eq.target_index,
                terms=tuple(clean_terms),
                kind=eq.kind,
                agree_count=eq.agree_count,
                eligible_count=eq.eligible_count,
                eligible_lines=tuple(clean_lines),
            )
        )
    return tuple(out)


def _detect_c4_kernel_ambiguity(
    matched_pairs: dict[tuple[int, int], list[tuple[int, int, int, int, float, int, int, float]]],
) -> bool:
    """Detect genuine alternating-C4 in ker(B_H) across 4 matched corners of a 2x2 sub-rectangle."""
    if len(matched_pairs) < 4:
        return False
    rows_to_cols: dict[int, set[int]] = {}
    for r, c in matched_pairs:
        rows_to_cols.setdefault(r, set()).add(c)
    cand_rows = sorted(r for r, cols in rows_to_cols.items() if len(cols) >= 2)
    if len(cand_rows) < 2:
        return False

    for ri in range(len(cand_rows)):
        r1 = cand_rows[ri]
        cols1 = rows_to_cols[r1]
        for rj in range(ri + 1, len(cand_rows)):
            r2 = cand_rows[rj]
            common_cols = sorted(cols1 & rows_to_cols[r2])
            if len(common_cols) < 2:
                continue
            for ci in range(len(common_cols)):
                c1 = common_cols[ci]
                for cj in range(ci + 1, len(common_cols)):
                    c2 = common_cols[cj]
                    m11 = matched_pairs[(r1, c1)]
                    m12 = matched_pairs[(r1, c2)]
                    m21 = matched_pairs[(r2, c1)]
                    m22 = matched_pairs[(r2, c2)]
                    for _c1a, vc1a, _r1a, hc1a, d11, sv11, sh11, t11 in m11:
                        for _c2a, vc2a, _r1b, hc1b, d12, sv12, sh12, t12 in m12:
                            if hc1a != hc1b:
                                continue
                            for _c1b, vc1b, _r2a, hc2a, d21, sv21, sh21, t21 in m21:
                                if vc1a != vc1b:
                                    continue
                                for _c2b, vc2b, _r2b, hc2b, d22, sv22, sh22, t22 in m22:
                                    if vc2a != vc2b or hc2a != hc2b:
                                        continue
                                    # Exact C4 in ker(B_H): both diagonals induce identical curls on
                                    # cols (c1, c2) and rows (r1, r2), so H1 - H2 lies in ker(B_H)!
                                    tol_k = (t11 + t12 + t21 + t22) + 1e-6 * (
                                        abs(d11) + abs(d12) + abs(d21) + abs(d22)
                                    )
                                    if (
                                        abs(sv11 * d11 - sv21 * d21) <= tol_k
                                        and abs(sv12 * d12 - sv22 * d22) <= tol_k
                                        and abs(sh11 * d11 - sh12 * d12) <= tol_k
                                        and abs(sh21 * d21 - sh22 * d22) <= tol_k
                                    ):
                                        return True
    return False


def verify_2d_table_consistency_impl(
    table: object,
    *,
    header_rows: int | None,
    row_labels: object,
    col_headers: object,
    numeric_cols: object,
    vertical_equations: object,
    horizontal_equations: object,
    tol_mode: str,
    abs_tol: float | None,
    rel_tol: float,
    min_col_consensus: int,
    min_row_consensus: int,
    allow_hybrid_2col: bool,
    min_2col_consensus: int,
    allow_percent: bool,
    dash_as_zero: bool,
    signed_delta_matching: bool,
    line_conservation: bool,
) -> _pub.Table2DVerificationResult:
    n_rows, n_cols, grid, hdr_end, r_labels, hdr_text, num_cols = _parse_table_grid(
        table,
        header_rows=header_rows,
        row_labels=row_labels,
        col_headers=col_headers,
        numeric_cols=numeric_cols,
        allow_percent=allow_percent,
        dash_as_zero=dash_as_zero,
    )
    empty_cyc = _hcv.verify_additive_cycle_consistency([], abs_tol=0.0, rel_tol=rel_tol)
    if n_rows == 0 or n_cols == 0:
        return _pub.Table2DVerificationResult(
            is_consistent=True,
            n_rows=n_rows,
            n_cols=n_cols,
            header_rows=hdr_end,
            numeric_cols=tuple(num_cols),
            n_vertical_cycles=0,
            n_horizontal_cycles=0,
            suspect_cells=(),
            is_uniquely_localized=False,
            c4_kernel_ambiguous=False,
            vertical_result=empty_cyc,
            horizontal_result=empty_cyc,
            discovered_vertical_equations=(),
            discovered_horizontal_equations=(),
        )

    disc_v: tuple[_pub.TableEquation, ...]
    disc_h: tuple[_pub.TableEquation, ...]
    if vertical_equations is None or horizontal_equations is None:
        auto_v, auto_h = _discover_equations_from_parsed(
            n_rows,
            grid,
            hdr_end,
            r_labels,
            hdr_text,
            num_cols,
            tol_mode=tol_mode,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            min_col_consensus=min_col_consensus,
            min_row_consensus=min_row_consensus,
            allow_hybrid_2col=allow_hybrid_2col,
            min_2col_consensus=min_2col_consensus,
            allow_percent=allow_percent,
        )
        disc_v = auto_v if vertical_equations is None else _validate_explicit_equations(vertical_equations, "vertical", n_rows, n_cols)
        disc_h = auto_h if horizontal_equations is None else _validate_explicit_equations(horizontal_equations, "horizontal", n_cols, n_rows)
    else:
        disc_v = _validate_explicit_equations(vertical_equations, "vertical", n_rows, n_cols)
        disc_h = _validate_explicit_equations(horizontal_equations, "horizontal", n_cols, n_rows)

    data_rows = list(range(hdr_end, n_rows))
    # Ensure explicit equation columns/rows are covered even if num_cols was auto-filtered
    active_cols = list(num_cols)
    if not active_cols and (disc_v or disc_h):
        active_cols = list(range(n_cols))
    elif disc_h:
        ac_set = set(active_cols)
        for eq in disc_h:
            for ci in (eq.target_index, *[sc for sc, _ in eq.terms]):
                if ci not in ac_set:
                    ac_set.add(ci)
                    active_cols.append(ci)
        active_cols.sort()

    # Precompute leave-one-column-out (`oc != c`) and leave-one-row-out (`orow != r`) sign metadata
    col_hdr_signed = {c: bool(_SIGNED_COL_RE.search(hdr_text[c])) for c in active_cols}
    col_has_neg = {
        c: any(grid[rr][c][0] is not None and float(grid[rr][c][0]) < 0.0 for rr in data_rows)
        for c in active_cols
    }
    row_lbl_signed = {r: bool(_SIGNED_ROW_RE.search(r_labels[r])) for r in data_rows}
    unsigned_cols = [c for c in active_cols if not col_hdr_signed[c]]
    row_has_neg = {
        r: any(grid[r][cc][0] is not None and float(grid[r][cc][0]) < 0.0 for cc in (unsigned_cols or active_cols))
        for r in data_rows
    }

    # 1. Vertical interlocking 1D Hodge per column (preserving duplicate explicit targets!)
    v_eq_list: list[tuple[int, tuple[tuple[int, int], ...], str, set[int] | None]] = [
        (eq.target_index, eq.terms, eq.kind, set(eq.eligible_lines) if eq.eligible_lines else None)
        for eq in disc_v
    ]
    col_results: dict[int, dict[str, object]] = {}
    all_v_edges: list[_hcv.CycleEdge] = []

    for c in active_cols:
        pop_eqs: list[tuple[int, tuple[tuple[int, int], ...], str]] = []
        for tr, terms, kind, ecols in v_eq_list:
            if ecols is not None and c not in ecols:
                continue
            if grid[tr][c][0] is not None and all(grid[sr][c][0] is not None for sr, _ in terms):
                pop_eqs.append((tr, terms, kind))
        if not pop_eqs:
            continue

        # Strict leave-one-column-out (`oc != c`) sibling-only `col_is_signed`!
        other_cols = [oc for oc in active_cols if oc != c]
        n_other_neg = sum(1 for oc in other_cols if col_has_neg[oc] or col_hdr_signed[oc])
        col_is_signed = col_hdr_signed[c] or (len(other_cols) > 0 and n_other_neg * 2 >= len(other_cols))

        involved_rows: set[int] = set()
        for tr, terms, _ in pop_eqs:
            involved_rows.add(tr)
            for sr, _ in terms:
                involved_rows.add(sr)

        nonneg_rows: set[int] = set()
        if not col_is_signed:
            for r_i in involved_rows:
                if row_lbl_signed.get(r_i, False):
                    continue
                sib_vals = [
                    float(grid[r_i][oc][0])  # type: ignore[arg-type]
                    for oc in other_cols
                    if grid[r_i][oc][0] is not None
                ]
                if len(sib_vals) >= 2 and all(sv >= 0.0 for sv in sib_vals) and sum(1 for sv in sib_vals if sv > 0.0) >= 2:
                    nonneg_rows.add(r_i)

        vals_r = {r_i: float(grid[r_i][c][0]) for r_i in involved_rows}  # type: ignore[arg-type]
        decs_r = {r_i: grid[r_i][c][1] for r_i in involved_rows}
        lbls_r = {r_i: f"r{r_i}c{c}" for r_i in involved_rows}

        edges, ebounds = _build_interlocking_1d_graph(
            f"c{c}",
            pop_eqs,
            vals_r,
            decs_r,
            lbls_r,
            nonneg_rows,
            tol_mode=tol_mode,
            abs_tol=abs_tol,
        )
        if not edges:
            continue
        all_v_edges.extend(edges)
        res = _hcv.verify_additive_cycle_consistency(edges, abs_tol=0.0, rel_tol=rel_tol)
        col_results[c] = {"edges": edges, "edge_bounds": ebounds, "result": res}

    # 2. Horizontal interlocking 1D Hodge per row (shared canonical nodes + duplicate target support + double LOO sign bounds!)
    h_eq_list: list[tuple[int, tuple[tuple[int, int], ...], str, set[int] | None]] = [
        (eq.target_index, eq.terms, eq.kind, set(eq.eligible_lines) if eq.eligible_lines else None)
        for eq in disc_h
    ]
    row_results: dict[int, dict[str, object]] = {}
    all_h_edges: list[_hcv.CycleEdge] = []

    if h_eq_list:
        cand_h_rows: set[int] = set()
        for _tc, _terms, _kind, erows in h_eq_list:
            if erows is not None:
                cand_h_rows.update(erows)
            else:
                cand_h_rows.update(data_rows)

        for r in sorted(cand_h_rows):
            pop_h_eqs: list[tuple[int, tuple[tuple[int, int], ...], str]] = []
            for tc, terms, kind, erows in h_eq_list:
                if erows is not None and r not in erows:
                    continue
                if grid[r][tc][0] is not None and all(grid[r][sc][0] is not None for sc, _ in terms):
                    pop_h_eqs.append((tc, terms, kind))
            if not pop_h_eqs:
                continue

            # Strict leave-one-row-out (`orow != r`) sibling-only `row_is_signed`!
            other_rows = [orow for orow in data_rows if orow != r]
            n_other_rneg = sum(1 for orow in other_rows if row_has_neg.get(orow, False) or row_lbl_signed.get(orow, False))
            row_is_signed = row_lbl_signed.get(r, False) or (len(other_rows) > 0 and n_other_rneg * 2 >= len(other_rows))

            involved_cols: set[int] = set()
            for tc, terms, _ in pop_h_eqs:
                involved_cols.add(tc)
                for sc, _ in terms:
                    involved_cols.add(sc)

            nonneg_cols: set[int] = set()
            if not row_is_signed:
                for c_i in involved_cols:
                    if col_hdr_signed.get(c_i, False):
                        continue
                    # Double leave-one-out: sibling rows (`orow != r`) in col `c_i` must be non-negative,
                    # AND sibling non-signed cols (`oc != c_i`) in this same row `r` must not be negative
                    # (so a legitimately all-negative line item like "Net interest (costs)" never gets false >=0 bounds,
                    # while a single sign-flip in a positive row still gets its exact >=0 bound!).
                    row_sib_vals = [
                        float(grid[r][oc][0])  # type: ignore[arg-type]
                        for oc in involved_cols
                        if oc != c_i and not col_hdr_signed.get(oc, False) and grid[r][oc][0] is not None
                    ]
                    if row_sib_vals and any(rv < 0.0 for rv in row_sib_vals):
                        continue
                    sib_vals = [
                        float(grid[orow][c_i][0])  # type: ignore[arg-type]
                        for orow in other_rows
                        if grid[orow][c_i][0] is not None
                    ]
                    if len(sib_vals) >= 2 and all(sv >= 0.0 for sv in sib_vals) and sum(1 for sv in sib_vals if sv > 0.0) >= 2:
                        nonneg_cols.add(c_i)

            vals_c = {c_i: float(grid[r][c_i][0]) for c_i in involved_cols}  # type: ignore[arg-type]
            decs_c = {c_i: grid[r][c_i][1] for c_i in involved_cols}
            lbls_c = {c_i: f"r{r}c{c_i}" for c_i in involved_cols}

            edges, ebounds = _build_interlocking_1d_graph(
                f"r{r}",
                pop_h_eqs,
                vals_c,
                decs_c,
                lbls_c,
                nonneg_cols,
                tol_mode=tol_mode,
                abs_tol=abs_tol,
            )
            if not edges:
                continue
            all_h_edges.extend(edges)
            res = _hcv.verify_additive_cycle_consistency(edges, abs_tol=0.0, rel_tol=rel_tol)
            row_results[r] = {"edges": edges, "edge_bounds": ebounds, "result": res}

    v_combined = _hcv.verify_additive_cycle_consistency(all_v_edges, abs_tol=0.0, rel_tol=rel_tol) if all_v_edges else empty_cyc
    h_combined = _hcv.verify_additive_cycle_consistency(all_h_edges, abs_tol=0.0, rel_tol=rel_tol) if all_h_edges else empty_cyc
    is_consistent = bool(v_combined.is_consistent and h_combined.is_consistent)

    if is_consistent:
        return _pub.Table2DVerificationResult(
            is_consistent=True,
            n_rows=n_rows,
            n_cols=n_cols,
            header_rows=hdr_end,
            numeric_cols=tuple(active_cols),
            n_vertical_cycles=v_combined.n_fundamental_cycles,
            n_horizontal_cycles=h_combined.n_fundamental_cycles,
            suspect_cells=(),
            is_uniquely_localized=False,
            c4_kernel_ambiguous=False,
            vertical_result=v_combined,
            horizontal_result=h_combined,
            discovered_vertical_equations=disc_v,
            discovered_horizontal_equations=disc_h,
        )

    # 3. All-Violated-Cycles suspect & signed-delta extraction (NEVER truncate to ambiguity_classes[0]!)
    v_cand: set[str] = set()
    v_ref_cells: set[str] = set()
    v_cell_obs: dict[str, list[tuple[int, int, float, int, float, float]]] = {}
    v_viols_by_col: dict[int, list[dict[str, object]]] = {}

    for c, cr in col_results.items():
        res_c = cr["result"]  # type: ignore[assignment]
        edges_c = cr["edges"]  # type: ignore[assignment]
        eb_c = cr["edge_bounds"]  # type: ignore[assignment]
        if res_c.is_consistent or not res_c.ambiguity_classes:  # type: ignore[attr-defined]
            continue
        vds = _extract_cycle_edge_deltas(edges_c, res_c, rel_tol)  # type: ignore[arg-type]
        v_viols_by_col[c] = vds
        for vd in vds:
            ci = int(vd["cycle_idx"])  # type: ignore[arg-type]
            cd: dict[str, tuple[float, int, float]] = vd["cell_deltas"]  # type: ignore[assignment]
            cov_acs = [ac for ac in res_c.ambiguity_classes if ci in ac.violated_cycle_indices]  # type: ignore[attr-defined]
            if cov_acs:
                min_cc = min(ac.clean_cycle_count for ac in cov_acs)
                allowed = {lb for ac in cov_acs if ac.clean_cycle_count == min_cc for lb in ac.labels if lb}
            else:
                allowed = set(cd.keys())
            for lbl in allowed:
                if lbl in cd:
                    dh, sg, ctol = cd[lbl]
                    v_cand.add(lbl)
                    v_cell_obs.setdefault(lbl, []).append((c, ci, dh, sg, ctol, float(vd["curl"])))  # type: ignore[arg-type]
        v_ref_cells.update(_refine_all_violated_cycles_1d(res_c, edges_c, eb_c, rel_tol))  # type: ignore[arg-type]

    h_cand: set[str] = set()
    h_ref_cells: set[str] = set()
    h_cell_obs: dict[str, list[tuple[int, int, float, int, float, float]]] = {}
    h_viols_by_row: dict[int, list[dict[str, object]]] = {}

    for r, rr in row_results.items():
        res_r = rr["result"]  # type: ignore[assignment]
        edges_r = rr["edges"]  # type: ignore[assignment]
        eb_r = rr["edge_bounds"]  # type: ignore[assignment]
        if res_r.is_consistent or not res_r.ambiguity_classes:  # type: ignore[attr-defined]
            continue
        vds = _extract_cycle_edge_deltas(edges_r, res_r, rel_tol)  # type: ignore[arg-type]
        h_viols_by_row[r] = vds
        for vd in vds:
            ci = int(vd["cycle_idx"])  # type: ignore[arg-type]
            cd = vd["cell_deltas"]  # type: ignore[assignment]
            cov_acs = [ac for ac in res_r.ambiguity_classes if ci in ac.violated_cycle_indices]  # type: ignore[attr-defined]
            if cov_acs:
                min_cc = min(ac.clean_cycle_count for ac in cov_acs)
                allowed = {lb for ac in cov_acs if ac.clean_cycle_count == min_cc for lb in ac.labels if lb}
            else:
                allowed = set(cd.keys())
            for lbl in allowed:
                if lbl in cd:
                    dh, sg, ctol = cd[lbl]
                    h_cand.add(lbl)
                    h_cell_obs.setdefault(lbl, []).append((r, ci, dh, sg, ctol, float(vd["curl"])))  # type: ignore[arg-type]
        h_ref_cells.update(_refine_all_violated_cycles_1d(res_r, edges_r, eb_r, rel_tol))  # type: ignore[arg-type]

    def _parse_rc(lbl: str) -> tuple[int, int]:
        m = _CELL_LABEL_RE.match(lbl)
        assert m is not None
        return int(m.group(1)), int(m.group(2))

    def _mean_delta(obs: list[tuple[int, int, float, int, float, float]]) -> float | None:
        if not obs:
            return None
        return _FSUM(x[2] for x in obs) / float(len(obs))

    def _build_suspect(
        lbl: str,
        src: str,
        dv_override: float | None = None,
        dh_override: float | None = None,
        est_override: float | None = None,
    ) -> _pub.TableCellSuspect:
        r_i, c_i = _parse_rc(lbl)
        dv = dv_override if dv_override is not None else _mean_delta(v_cell_obs.get(lbl, []))
        dh = dh_override if dh_override is not None else _mean_delta(h_cell_obs.get(lbl, []))
        if est_override is not None:
            est = est_override
        elif dv is not None and dh is not None:
            est = 0.5 * (dv + dh)
        elif dv is not None:
            est = dv
        elif dh is not None:
            est = dh
        else:
            est = 0.0
        val = grid[r_i][c_i][0]
        return _pub.TableCellSuspect(
            row=r_i,
            col=c_i,
            label=lbl,
            value=None if val is None else float(val),
            delta_v=dv,
            delta_h=dh,
            estimated_delta=est,
            match_source=src,
        )

    c4_ambig = False
    suspect_map: dict[str, _pub.TableCellSuspect] = {}

    if v_cand and not h_cand:
        chosen = v_ref_cells if (v_ref_cells and len(v_ref_cells) <= len(v_cand)) else v_cand
        for lbl in sorted(chosen):
            suspect_map[lbl] = _build_suspect(lbl, "vertical_only")
    elif h_cand and not v_cand:
        chosen = h_ref_cells if (h_ref_cells and len(h_ref_cells) <= len(h_cand)) else h_cand
        for lbl in sorted(chosen):
            suspect_map[lbl] = _build_suspect(lbl, "horizontal_only")
    elif v_cand and h_cand:
        inter = v_cand & h_cand
        if not signed_delta_matching:
            chosen = inter if inter else (v_cand | h_cand)
            for lbl in sorted(chosen):
                suspect_map[lbl] = _build_suspect(lbl, "set_intersection_2d" if inter else "fallback_2d")
        else:
            # Stage 1: Orientation-invariant signed-delta congruence `|delta_V - delta_H| <= tol_V + tol_H`
            explained_v: set[tuple[int, int]] = set()
            explained_h: set[tuple[int, int]] = set()
            matched_pairs: dict[tuple[int, int], list[tuple[int, int, int, int, float, int, int, float]]] = {}
            matched_dvs: dict[str, list[float]] = {}
            matched_dhs: dict[str, list[float]] = {}

            for lbl in sorted(inter):
                rc = _parse_rc(lbl)
                for c, vci, dv, sv, tv, _cv in v_cell_obs.get(lbl, ()):
                    for r, hci, dh, sh, th, _ch in h_cell_obs.get(lbl, ()):
                        tol_pair = tv + th + 1e-6 * (abs(dv) + abs(dh))
                        if abs(dv - dh) <= tol_pair:
                            d_avg = 0.5 * (dv + dh)
                            matched_pairs.setdefault(rc, []).append((c, vci, r, hci, d_avg, sv, sh, tol_pair))
                            matched_dvs.setdefault(lbl, []).append(dv)
                            matched_dhs.setdefault(lbl, []).append(dh)
                            explained_v.add((c, vci))
                            explained_h.add((r, hci))

            for lbl in sorted(matched_dvs):
                dv_m = _FSUM(matched_dvs[lbl]) / float(len(matched_dvs[lbl]))
                dh_m = _FSUM(matched_dhs[lbl]) / float(len(matched_dhs[lbl]))
                suspect_map[lbl] = _build_suspect(lbl, "signed_delta_2d", dv_override=dv_m, dh_override=dh_m)

            c4_ambig = _detect_c4_kernel_ambiguity(matched_pairs)

            # Stage 2: Line-level additive multi-fault conservation (deduplicated per cell label!)
            if line_conservation:
                # 2a. Unexplained violated vertical cycles explained by >=2 unexplained horizontal deltas
                for c, vds in v_viols_by_col.items():
                    for vd in vds:
                        vci = int(vd["cycle_idx"])  # type: ignore[arg-type]
                        if (c, vci) in explained_v:
                            continue
                        cd: dict[str, tuple[float, int, float]] = vd["cell_deltas"]  # type: ignore[assignment]
                        # Deduplicate per cell label so overlapping horizontal cycles cannot double-count a cell
                        h_terms: list[tuple[str, list[tuple[int, int]], float, int, float]] = []
                        for lbl, (_dv, sv, _tv) in cd.items():
                            unexp = [
                                (r, hci, dh, th)
                                for (r, hci, dh, _sh, th, _ch) in h_cell_obs.get(lbl, ())
                                if (r, hci) not in explained_h
                            ]
                            if not unexp:
                                continue
                            dh_rep = _FSUM(x[2] for x in unexp) / float(len(unexp))
                            th_rep = max(x[3] for x in unexp)
                            h_terms.append((lbl, [(x[0], x[1]) for x in unexp], dh_rep, sv, th_rep))

                        v_curl = float(vd["curl"])  # type: ignore[arg-type]
                        v_tol = float(vd["tol"])  # type: ignore[arg-type]
                        if len(h_terms) >= 2:
                            pred_curl = _FSUM(sv * dh for _, _, dh, sv, _ in h_terms)
                            sum_tol = v_tol + _FSUM(th for _, _, _, _, th in h_terms) + 1e-6 * (
                                abs(v_curl) + abs(pred_curl)
                            )
                            if abs(pred_curl - v_curl) <= sum_tol:
                                for lbl, rh_list, dh_rep, _, _ in h_terms:
                                    if lbl not in suspect_map:
                                        suspect_map[lbl] = _build_suspect(
                                            lbl, "line_conservation_2d", dh_override=dh_rep, est_override=dh_rep
                                        )
                                    for rh in rh_list:
                                        explained_h.add(rh)
                                explained_v.add((c, vci))
                            elif len(h_terms) <= 12:
                                found_pair = False
                                for i in range(len(h_terms)):
                                    for j in range(i + 1, len(h_terms)):
                                        t1, t2 = h_terms[i], h_terms[j]
                                        pc = t1[3] * t1[2] + t2[3] * t2[2]
                                        st = v_tol + t1[4] + t2[4] + 1e-6 * (abs(v_curl) + abs(pc))
                                        if abs(pc - v_curl) <= st:
                                            for t_m in (t1, t2):
                                                if t_m[0] not in suspect_map:
                                                    suspect_map[t_m[0]] = _build_suspect(
                                                        t_m[0],
                                                        "line_conservation_2d",
                                                        dh_override=t_m[2],
                                                        est_override=t_m[2],
                                                    )
                                                for rh in t_m[1]:
                                                    explained_h.add(rh)
                                            explained_v.add((c, vci))
                                            found_pair = True
                                            break
                                    if found_pair:
                                        break

                # 2b. Unexplained violated horizontal cycles explained by >=2 unexplained vertical deltas
                for r, vds in h_viols_by_row.items():
                    for vd in vds:
                        hci = int(vd["cycle_idx"])  # type: ignore[arg-type]
                        if (r, hci) in explained_h:
                            continue
                        cd = vd["cell_deltas"]  # type: ignore[assignment]
                        v_terms: list[tuple[str, list[tuple[int, int]], float, int, float]] = []
                        for lbl, (_dh, sh, _th) in cd.items():
                            unexp = [
                                (c, vci, dv, tv)
                                for (c, vci, dv, _sv, tv, _cv) in v_cell_obs.get(lbl, ())
                                if (c, vci) not in explained_v
                            ]
                            if not unexp:
                                continue
                            dv_rep = _FSUM(x[2] for x in unexp) / float(len(unexp))
                            tv_rep = max(x[3] for x in unexp)
                            v_terms.append((lbl, [(x[0], x[1]) for x in unexp], dv_rep, sh, tv_rep))

                        h_curl = float(vd["curl"])  # type: ignore[arg-type]
                        h_tol = float(vd["tol"])  # type: ignore[arg-type]
                        if len(v_terms) >= 2:
                            pred_curl = _FSUM(sh * dv for _, _, dv, sh, _ in v_terms)
                            sum_tol = h_tol + _FSUM(tv for _, _, _, _, tv in v_terms) + 1e-6 * (
                                abs(h_curl) + abs(pred_curl)
                            )
                            if abs(pred_curl - h_curl) <= sum_tol:
                                for lbl, cv_list, dv_rep, _, _ in v_terms:
                                    if lbl not in suspect_map:
                                        suspect_map[lbl] = _build_suspect(
                                            lbl, "line_conservation_2d", dv_override=dv_rep, est_override=dv_rep
                                        )
                                    for cv in cv_list:
                                        explained_v.add(cv)
                                explained_h.add((r, hci))
                            elif len(v_terms) <= 12:
                                found_pair = False
                                for i in range(len(v_terms)):
                                    for j in range(i + 1, len(v_terms)):
                                        t1, t2 = v_terms[i], v_terms[j]
                                        pc = t1[3] * t1[2] + t2[3] * t2[2]
                                        st = h_tol + t1[4] + t2[4] + 1e-6 * (abs(h_curl) + abs(pc))
                                        if abs(pc - h_curl) <= st:
                                            for t_m in (t1, t2):
                                                if t_m[0] not in suspect_map:
                                                    suspect_map[t_m[0]] = _build_suspect(
                                                        t_m[0],
                                                        "line_conservation_2d",
                                                        dv_override=t_m[2],
                                                        est_override=t_m[2],
                                                    )
                                                for cv in t_m[1]:
                                                    explained_v.add(cv)
                                            explained_h.add((r, hci))
                                            found_pair = True
                                            break
                                    if found_pair:
                                        break

            # Stage 3: Fallback for any still-unexplained violated cycle
            fallback_cells: set[str] = set()
            for c, vds in v_viols_by_col.items():
                for vd in vds:
                    if (c, int(vd["cycle_idx"])) not in explained_v:  # type: ignore[arg-type]
                        cd = vd["cell_deltas"]  # type: ignore[assignment]
                        cyc_cells = {lbl for lbl in cd if lbl in v_cand}
                        ci_inter = cyc_cells & h_cand
                        fallback_cells.update(ci_inter if ci_inter else cyc_cells)
            for r, vds in h_viols_by_row.items():
                for vd in vds:
                    if (r, int(vd["cycle_idx"])) not in explained_h:  # type: ignore[arg-type]
                        cd = vd["cell_deltas"]  # type: ignore[assignment]
                        cyc_cells = {lbl for lbl in cd if lbl in h_cand}
                        ri_inter = cyc_cells & v_cand
                        fallback_cells.update(ri_inter if ri_inter else cyc_cells)

            for lbl in sorted(fallback_cells):
                if lbl not in suspect_map:
                    suspect_map[lbl] = _build_suspect(lbl, "fallback_2d")

            if not suspect_map:
                for lbl in sorted(inter if inter else (v_cand | h_cand)):
                    suspect_map[lbl] = _build_suspect(lbl, "fallback_2d")

    suspects = tuple(sorted(suspect_map.values(), key=lambda s: (s.row, s.col)))
    is_unique = (not is_consistent) and (len(suspects) == 1) and (not c4_ambig)
    return _pub.Table2DVerificationResult(
        is_consistent=False,
        n_rows=n_rows,
        n_cols=n_cols,
        header_rows=hdr_end,
        numeric_cols=tuple(active_cols),
        n_vertical_cycles=v_combined.n_fundamental_cycles,
        n_horizontal_cycles=h_combined.n_fundamental_cycles,
        suspect_cells=suspects,
        is_uniquely_localized=is_unique,
        c4_kernel_ambiguous=c4_ambig,
        vertical_result=v_combined,
        horizontal_result=h_combined,
        discovered_vertical_equations=disc_v,
        discovered_horizontal_equations=disc_h,
    )


# ---------------------------------------------------------------------------
# Receipt / CORD-v2 Verifier with Principled 3-Way VAT-Inclusive Guard
# ---------------------------------------------------------------------------

_CORD_CUR_PREFIX_RE = re.compile(r"^(?:Rp\.?|IDR|USD|EUR|GBP|[\$€£¥₹@*])\s*", re.IGNORECASE)
_CORD_SPACE_THOUS_RE = re.compile(r"(?<=\d)\s+(?=\d{3}\b)")
_CORD_NUM_FULL_RE = re.compile(r"^\d+(?:\.\d+)?$")
_CORD_THOUS_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_CORD_THOUS_DOT_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_CORD_QTY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[xX×]\s*)?(?P<neg>[-−])?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
)
_CORD_DASH_TOKENS = frozenset({"-", "--", "---", "—", "–", "−"})


def _is_mapping(obj: object) -> bool:
    return isinstance(obj, dict) or (hasattr(obj, "keys") and hasattr(obj, "__getitem__") and hasattr(obj, "get"))


def _parse_cord_amount(raw: object, *, allow_slash_sum: bool = False) -> float | None:
    """Parse IDR / general receipt monetary field fail-closed on bool/NaN/Inf/high-d containers."""
    if raw is None:
        return None
    if _pub._is_bool(raw):
        raise ValueError(f"Receipt amount cannot be bool, got {raw!r}.")
    t = type(raw)
    if t is int or t is float:
        try:
            fv = float(raw)  # type: ignore[arg-type]
        except OverflowError as exc:
            raise ValueError(f"Receipt amount overflowed float64: {raw!r}.") from exc
        if not _ISFINITE(fv):
            raise ValueError(f"Receipt amount must be finite (no NaN or Inf), got {raw!r}.")
        return fv
    if t is list:
        # Raw CORD-v2 allows flat lists of printed string lines (e.g., ["6,818", "0"] or ["80.000"]).
        # Reject numeric vectors / high-d containers fail-closed.
        if not raw:
            return None
        parsed_parts: list[float] = []
        for el in raw:  # type: ignore[union-attr]
            if type(el) is not str:
                raise ValueError(
                    f"List receipt amount must contain strings only (numeric vectors/containers forbidden), got {type(el).__name__}."
                )
            pv = _parse_cord_amount(el, allow_slash_sum=allow_slash_sum)
            if pv is None:
                return None
            parsed_parts.append(pv)
        if len(set(parsed_parts)) == 1:
            return parsed_parts[0]
        if allow_slash_sum:
            return _safe_fsum(parsed_parts, "receipt amount list sum")
        return None
    if t is not str:
        ndim = getattr(raw, "ndim", None)
        if ndim is not None:
            if ndim != 0:
                raise ValueError(f"Receipt amount must be scalar or string (high-d containers forbidden), got ndim={ndim}.")
        elif isinstance(raw, (bytes, bytearray, tuple, dict, set)) or hasattr(raw, "__len__"):
            raise ValueError(f"Receipt amount must be scalar or string (high-d containers forbidden), got {t.__name__}.")
        try:
            fv = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid receipt amount type {t.__name__}.") from exc
        if not _ISFINITE(fv):
            raise ValueError(f"Receipt amount must be finite (no NaN or Inf), got {raw!r}.")
        return fv

    s = raw.strip()  # type: ignore[union-attr]
    if not s or s in _CORD_DASH_TOKENS:
        return None
    if "%" in s:
        return None
    if " / " in s:
        parts = [_parse_cord_amount(p) for p in s.split(" / ")]
        if any(p is None for p in parts):
            return None
        p_floats = [float(p) for p in parts if p is not None]
        if len(set(p_floats)) == 1:
            return p_floats[0]
        if allow_slash_sum:
            return _safe_fsum(p_floats, "receipt slash amount sum")
        return None

    # Strip balanced outer brackets/decorative stars only (never strip unbalanced parens!).
    while len(s) >= 2 and s[0] == "[" and s[-1] == "]":
        s = s[1:-1].strip()
    s = s.strip("*").strip()
    if not s or s in _CORD_DASH_TOKENS:
        return None

    neg = False
    had_lead_sign = False
    if s[0] in ("-", "−", "–"):
        neg = True
        had_lead_sign = True
        s = s[1:].strip()
    elif s[0] == "+":
        had_lead_sign = True
        s = s[1:].strip()

    # Strip leading currency prefix BEFORE checking balanced parentheses so `$(10,000)` / `Rp (10,000)` -> `-10000.0`!
    s_no_cur = _CORD_CUR_PREFIX_RE.sub("", s, count=1).strip()
    had_cur = s_no_cur != s
    s = s_no_cur
    if not s or s in _CORD_DASH_TOKENS:
        return None

    # Check balanced parentheses (reject unbalanced `(100` / `100)` and signed `-(100)` / `+(100)`)
    if "(" in s or ")" in s:
        if had_lead_sign or not (s.startswith("(") and s.endswith(")")):
            return None
        inner = s[1:-1].strip()
        if "(" in inner or ")" in inner or not inner:
            return None
        neg = True
        s = inner
        if not had_cur:
            s_no_cur2 = _CORD_CUR_PREFIX_RE.sub("", s, count=1).strip()
            had_cur = s_no_cur2 != s
            s = s_no_cur2
        if not s or s in _CORD_DASH_TOKENS:
            return None
        if s[0] in ("-", "−", "–", "+"):
            return None
    elif not had_lead_sign and s and s[0] in ("-", "−", "–", "+"):
        if s[0] in ("-", "−", "–"):
            neg = True
        had_lead_sign = True
        s = s[1:].strip()

    if s and s[-1] in ("-", "−", "–"):
        if neg or had_lead_sign:
            return None
        neg = True
        s = s[:-1].strip()

    s = _CORD_SPACE_THOUS_RE.sub("", s)
    if not s:
        return None

    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            left, right = s.rsplit(",", 1)
            if not _CORD_THOUS_DOT_RE.match(left) or not right.isdigit():
                return None
            s_clean = left.replace(".", "") + "." + right
        else:
            left, right = s.rsplit(".", 1)
            if not _CORD_THOUS_COMMA_RE.match(left) or not right.isdigit():
                return None
            s_clean = left.replace(",", "") + "." + right
    elif "." in s:
        sparts = s.split(".")
        if (
            len(sparts) >= 2
            and all(len(p) == 3 and p.isdigit() for p in sparts[1:])
            and 1 <= len(sparts[0]) <= 3
            and sparts[0].isdigit()
            and not (len(sparts) == 2 and sparts[0] == "0")
        ):
            s_clean = "".join(sparts)
        elif len(sparts) == 2 and (sparts[0].isdigit() or sparts[0] == "") and sparts[1].isdigit():
            s_clean = ("0" + s) if sparts[0] == "" else s
        else:
            return None
    elif "," in s:
        sparts = s.split(",")
        if len(sparts) >= 2 and all(len(p) == 3 and p.isdigit() for p in sparts[1:]) and 1 <= len(sparts[0]) <= 3 and sparts[0].isdigit():
            s_clean = "".join(sparts)
        elif len(sparts) == 2 and len(sparts[1]) == 2 and sparts[0].isdigit() and sparts[1].isdigit():
            s_clean = sparts[0] + "." + sparts[1]
        else:
            return None
    else:
        s_clean = s

    if not _CORD_NUM_FULL_RE.match(s_clean):
        return None
    try:
        val = float(s_clean)
    except OverflowError as exc:
        raise ValueError(f"Receipt amount overflowed float64: {raw!r}.") from exc
    if not _ISFINITE(val):
        raise ValueError(f"Receipt amount overflowed float64: {raw!r}.")
    return -val if neg else val


def _parse_cord_qty(raw: object) -> float | None:
    if raw is None:
        return None
    if _pub._is_bool(raw):
        raise ValueError(f"Receipt quantity cannot be bool, got {raw!r}.")
    t = type(raw)
    if t is int or t is float:
        try:
            fv = float(raw)  # type: ignore[arg-type]
        except OverflowError as exc:
            raise ValueError(f"Receipt quantity overflowed float64: {raw!r}.") from exc
        if not _ISFINITE(fv):
            raise ValueError(f"Receipt quantity must be finite (no NaN or Inf), got {raw!r}.")
        return fv
    if t is list:
        if len(raw) == 1 and type(raw[0]) is str:  # type: ignore[arg-type,index]
            return _parse_cord_qty(raw[0])  # type: ignore[index]
        if any(type(el) is not str for el in raw):  # type: ignore[union-attr]
            raise ValueError("List receipt quantity must contain strings only (numeric vectors forbidden).")
        return None
    if t is not str:
        ndim = getattr(raw, "ndim", None)
        if ndim is not None:
            if ndim != 0:
                raise ValueError(f"Receipt quantity must be scalar or string, got ndim={ndim}.")
        elif isinstance(raw, (bytes, bytearray, tuple, dict, set)) or hasattr(raw, "__len__"):
            raise ValueError(f"Receipt quantity must be scalar or string, got {t.__name__}.")
        try:
            fv = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid receipt quantity type {t.__name__}.") from exc
        if not _ISFINITE(fv):
            raise ValueError(f"Receipt quantity must be finite, got {raw!r}.")
        return fv
    m = _CORD_QTY_RE.search(raw.strip())  # type: ignore[union-attr]
    if not m:
        return None
    num_s = m.group("num").replace(",", "")
    try:
        val = float(num_s)
    except OverflowError as exc:
        raise ValueError(f"Receipt quantity overflowed float64: {raw!r}.") from exc
    if not _ISFINITE(val):
        raise ValueError(f"Receipt quantity overflowed float64: {raw!r}.")
    return -val if m.group("neg") else val


def _flatten_sub_items(raw_sub: object, *, _depth: int = 0) -> list[dict[str, object]]:
    if raw_sub is None or _depth > 8:
        return []
    seq = [raw_sub] if _is_mapping(raw_sub) else (raw_sub if type(raw_sub) is list else [])
    out: list[dict[str, object]] = []
    for entry in seq:
        if not _is_mapping(entry):
            continue
        out.append(entry)  # type: ignore[arg-type]
        nested = entry.get("sub")  # type: ignore[union-attr]
        if nested is not None:
            out.extend(_flatten_sub_items(nested, _depth=_depth + 1))
    return out


def verify_receipt_consistency_impl(
    receipt: object,
    *,
    abs_tol: float,
    rel_tol: float,
    vat_inclusive: bool | None,
    vat_rate: float,
    vat_rate_rel_tol: float,
    include_unitprice_and_qty: bool,
) -> _pub.ReceiptVerificationResult:
    if not _is_mapping(receipt):
        raise ValueError(f"receipt must be a dict/mapping, got {type(receipt).__name__}.")

    raw_menu = receipt.get("menu")  # type: ignore[union-attr]
    if raw_menu is None:
        menu_seq: list[object] = []
    elif _is_mapping(raw_menu):
        menu_seq = [raw_menu]
    elif type(raw_menu) is list:
        menu_seq = raw_menu
    else:
        raise ValueError(f"receipt['menu'] must be a list or dict, got {type(raw_menu).__name__}.")

    raw_sub = receipt.get("sub_total")  # type: ignore[union-attr]
    if raw_sub is None:
        sub: dict[str, object] = {}
    elif _is_mapping(raw_sub):
        sub = raw_sub  # type: ignore[assignment]
    else:
        raise ValueError(f"receipt['sub_total'] must be a dict or None, got {type(raw_sub).__name__}.")

    raw_tot = receipt.get("total")  # type: ignore[union-attr]
    if raw_tot is None:
        tot: dict[str, object] = {}
    elif _is_mapping(raw_tot):
        tot = raw_tot  # type: ignore[assignment]
    else:
        raise ValueError(f"receipt['total'] must be a dict or None, got {type(raw_tot).__name__}.")

    sub_p = _parse_cord_amount(sub.get("subtotal_price"))
    tax_p = _parse_cord_amount(sub.get("tax_price"), allow_slash_sum=True)
    svc_p = _parse_cord_amount(sub.get("service_price"))
    disc_p = _parse_cord_amount(sub.get("discount_price"))

    sub_etc_raw = sub.get("etc")
    sub_etc_round: float | None = None
    if sub_etc_raw is not None:
        if type(sub_etc_raw) is list:
            parts = [_parse_cord_amount(p) for p in sub_etc_raw]
            if parts and all(p is not None for p in parts):
                sm = _safe_fsum((float(p) for p in parts if p is not None), "receipt sub_total.etc sum")
                if 0.0 < abs(sm) <= 100.0:
                    sub_etc_round = sm
        elif isinstance(sub_etc_raw, str) and " / " in sub_etc_raw:
            parts = [_parse_cord_amount(p) for p in sub_etc_raw.split(" / ")]
            if parts and all(p is not None for p in parts):
                sm = _safe_fsum((float(p) for p in parts if p is not None), "receipt sub_total.etc sum")
                if 0.0 < abs(sm) <= 100.0:
                    sub_etc_round = sm
        else:
            v_etc = _parse_cord_amount(sub_etc_raw)
            if v_etc is not None and 0.0 < abs(v_etc) <= 100.0:
                sub_etc_round = v_etc

    tot_p = _parse_cord_amount(tot.get("total_price"))
    cash_p = _parse_cord_amount(tot.get("cashprice"))
    chg_p = _parse_cord_amount(tot.get("changeprice"))
    cc_p = _parse_cord_amount(tot.get("creditcardprice"))
    em_p = _parse_cord_amount(tot.get("emoneyprice"))
    tot_etc = _parse_cord_amount(tot.get("total_etc"))

    edges: list[_hcv.CycleEdge] = []
    edge_bounds: list[_hcv.EdgeBound] = []
    edge_ineqs: list[_hcv.EdgeInequality] = []
    node_ineqs: list[_hcv.NodeInequality] = []

    valid_menu = [m for m in menu_seq if _is_mapping(m)]
    priced_parent_menu = [m for m in valid_menu if _parse_cord_amount(m.get("price")) is not None]  # type: ignore[union-attr]
    all_have_itemsub = bool(priced_parent_menu) and all(
        _parse_cord_amount(m.get("itemsubtotal")) is not None  # type: ignore[union-attr]
        for m in priced_parent_menu
    )

    # (label, val, up_prod, up_label)
    menu_terms: list[tuple[str, float, float | None, str | None]] = []
    # Standalone per-item unitprice*cnt pairs emitted when item is NOT attached inline to the menu sum chain
    standalone_up_pairs: list[tuple[str, str, float, str, float]] = []
    all_menu_ok = bool(valid_menu) and (len(valid_menu) == len(menu_seq))
    for mi, m in enumerate(valid_menu):
        pr = _parse_cord_amount(m.get("price"))  # type: ignore[union-attr]
        isub = _parse_cord_amount(m.get("itemsubtotal"))  # type: ignore[union-attr]
        mdisc = _parse_cord_amount(m.get("discountprice"))  # type: ignore[union-attr]
        up = _parse_cord_amount(m.get("unitprice"))  # type: ignore[union-attr]
        ct = _parse_cord_qty(m.get("cnt"))  # type: ignore[union-attr]
        up_prod: float | None = None
        if up is not None and ct is not None:
            up_prod = up * ct
            if not _ISFINITE(up_prod):
                raise ValueError(f"menu[{mi}] unitprice * cnt overflowed float64.")

        # Parse priced `menu[i].sub` modifiers / sub-items first so sub-only combo items count as priced!
        sub_items = _flatten_sub_items(m.get("sub"))  # type: ignore[union-attr]
        item_sub_terms: list[tuple[str, float, float | None, str | None]] = []
        for si, sitem in enumerate(sub_items):
            sp = _parse_cord_amount(sitem.get("price"))
            sup = _parse_cord_amount(sitem.get("unitprice"))
            sct = _parse_cord_qty(sitem.get("cnt"))
            sup_prod: float | None = None
            if sup is not None and sct is not None:
                sup_prod = sup * sct
                if not _ISFINITE(sup_prod):
                    raise ValueError(f"menu[{mi}].sub[{si}] unitprice * cnt overflowed float64.")
            if sp is not None and abs(sp) > 1e-9:
                item_sub_terms.append(
                    (f"menu[{mi}].sub[{si}].price", sp, sup_prod, f"menu[{mi}].sub[{si}].unitprice*cnt")
                )
            elif sp is not None and sup_prod is not None:
                standalone_up_pairs.append(
                    (f"sup_{mi}_{si}", f"menu[{mi}].sub[{si}].price", sp, f"menu[{mi}].sub[{si}].unitprice*cnt", sup_prod)
                )

        if all_have_itemsub and isub is not None:
            menu_terms.append((f"menu[{mi}].itemsubtotal", isub, None, None))
            if pr is not None and up_prod is not None:
                standalone_up_pairs.append((f"up_{mi}", f"menu[{mi}].price", pr, f"menu[{mi}].unitprice*cnt", up_prod))
        elif pr is not None:
            menu_terms.append((f"menu[{mi}].price", pr, up_prod, f"menu[{mi}].unitprice*cnt"))
            if mdisc is not None and abs(mdisc) > 1e-9:
                menu_terms.append((f"menu[{mi}].discountprice", -abs(mdisc), None, None))
        elif item_sub_terms:
            # Sub-only combo item: priced via its `sub` modifiers even without parent `price`
            pass
        else:
            all_menu_ok = False

        menu_terms.extend(item_sub_terms)

    # Principled 3-Way VAT-Inclusive Guard (ZERO pre_applied_disc overfit, ZERO no-menu inference!)
    vat_incl_in_subtotal = False
    vat_incl_in_menu = False
    vat_mode = "none"

    if vat_inclusive is True:
        vat_mode = "explicit"
        if all_menu_ok and menu_terms and sub_p is not None and tot_p is not None and tax_p is not None and tot_p > 0.0:
            msum = _safe_fsum((x[1] for x in menu_terms), "receipt menu sum")
            tol_st = abs_tol + rel_tol * (abs(sub_p) + abs(tax_p) + abs(tot_p))
            tol_mt = abs_tol + rel_tol * (abs(msum) + abs(tot_p))
            if abs(msum - tot_p) <= tol_mt and abs((sub_p + tax_p) - tot_p) <= tol_st and abs(sub_p - tot_p) > tol_st:
                vat_incl_in_menu = True
            else:
                vat_incl_in_subtotal = True
        else:
            vat_incl_in_subtotal = True
    elif vat_inclusive is None:
        # Auto 3-way guard: REQUIRES all 3 independent confirmations:
        #   (1) menu items present AND menu_sum agrees with total_price within tolerance,
        #   (2) subtotal_price agrees with total_price (or sub + tax == total for menu-inclusive),
        #   (3) tax_price present AND agrees with vat_expected = total_price * vat_rate / (1 + vat_rate)
        #       within `vat_rate_rel_tol * vat_expected + abs_tol`.
        if (
            all_menu_ok
            and menu_terms
            and sub_p is not None
            and tot_p is not None
            and tax_p is not None
            and tot_p > 0.0
            and tax_p > 0.0
        ):
            msum = _safe_fsum((x[1] for x in menu_terms), "receipt menu sum")
            vat_expected = tot_p * vat_rate / (1.0 + vat_rate)
            vat_ok = abs(tax_p - vat_expected) <= vat_rate_rel_tol * vat_expected + abs_tol
            tol_mt = abs_tol + rel_tol * (abs(msum) + abs(tot_p))
            if vat_ok and abs(msum - tot_p) <= tol_mt:
                tol_st = abs_tol + rel_tol * (abs(sub_p) + abs(tot_p))
                tol_stt = abs_tol + rel_tol * (abs(sub_p) + abs(tax_p) + abs(tot_p))
                if abs(sub_p - tot_p) <= tol_st:
                    vat_incl_in_subtotal = True
                    vat_mode = "subtotal_inclusive_3way"
                elif abs((sub_p + tax_p) - tot_p) <= tol_stt:
                    vat_incl_in_menu = True
                    vat_mode = "menu_inclusive_3way"

    vat_applied = bool(vat_incl_in_subtotal or vat_incl_in_menu)

    eff_tax = None if vat_incl_in_subtotal else tax_p
    eff_disc = -abs(disc_p) if (disc_p is not None and abs(disc_p) > 1e-9) else None
    eff_svc = svc_p if (svc_p is not None and abs(svc_p) > 1e-9) else None
    eff_tot_round = tot_etc if (tot_etc is not None and tot_etc < 0.0 and abs(tot_etc) <= 500.0) else None
    eff_sub_round = sub_etc_round

    has_sub_layer = (sub_p is not None) or (eff_tax is not None) or (eff_svc is not None) or (eff_disc is not None)
    menu_target = "total" if (vat_incl_in_menu or not has_sub_layer) else "sub"

    # Menu chain (0 -> menu_target), plus per-item `cnt * unitprice == price` even when menu is partial!
    if all_menu_ok and menu_terms:
        cur = "0"
        last_m = len(menu_terms) - 1
        for idx_k, (lbl, val, up_prod, up_lbl) in enumerate(menu_terms):
            nxt = menu_target if idx_k == last_m else f"m_{idx_k}"
            edges.append(_hcv.CycleEdge(cur, nxt, val, label=lbl))
            if "discountprice" in lbl:
                edge_bounds.append(_hcv.EdgeBound(lbl, max_value=0.0))
            else:
                edge_bounds.append(_hcv.EdgeBound(lbl, min_value=0.0))
                if include_unitprice_and_qty and up_prod is not None and up_lbl is not None:
                    edges.append(_hcv.CycleEdge(cur, nxt, up_prod, label=up_lbl))
                    edge_bounds.append(_hcv.EdgeBound(up_lbl, min_value=0.0))
            cur = nxt
    elif include_unitprice_and_qty:
        for idx_k, (lbl, val, up_prod, up_lbl) in enumerate(menu_terms):
            if up_prod is not None and up_lbl is not None:
                standalone_up_pairs.append((f"pm_{idx_k}", lbl, val, up_lbl, up_prod))

    if include_unitprice_and_qty:
        for tag, plbl, pval, uplbl, upval in standalone_up_pairs:
            edges.append(_hcv.CycleEdge(f"{tag}_0", f"{tag}_1", pval, label=plbl))
            edges.append(_hcv.CycleEdge(f"{tag}_0", f"{tag}_1", upval, label=uplbl))
            edge_bounds.append(_hcv.EdgeBound(plbl, min_value=0.0))
            edge_bounds.append(_hcv.EdgeBound(uplbl, min_value=0.0))

    if sub_p is not None:
        edges.append(_hcv.CycleEdge("0", "sub", sub_p, label="sub_total.subtotal_price"))
        edge_bounds.append(_hcv.EdgeBound("sub_total.subtotal_price", min_value=0.0))

    # Sub -> total chain
    if has_sub_layer:
        adjs: list[tuple[str, float, str]] = []
        if eff_svc is not None:
            adjs.append(("sub_total.service_price", eff_svc, "svc"))
        if eff_tax is not None and abs(eff_tax) > 1e-9:
            adjs.append(("sub_total.tax_price", eff_tax, "tax"))
        if eff_disc is not None:
            adjs.append(("sub_total.discount_price", eff_disc, "disc"))
        if eff_sub_round is not None:
            adjs.append(("sub_total.etc_round", eff_sub_round, "round"))
        if eff_tot_round is not None:
            adjs.append(("total.total_etc_round", eff_tot_round, "round"))

        if adjs:
            cur = "sub"
            last_a = len(adjs) - 1
            for k, (lbl, val, kind) in enumerate(adjs):
                nxt = "total" if k == last_a else f"adj_{k}"
                edges.append(_hcv.CycleEdge(cur, nxt, val, label=lbl))
                if kind == "disc":
                    edge_bounds.append(_hcv.EdgeBound(lbl, max_value=0.0))
                elif kind in ("tax", "svc"):
                    edge_bounds.append(_hcv.EdgeBound(lbl, min_value=0.0))
                    if sub_p is not None:
                        cap = 0.50 if kind == "tax" else 0.35
                        edge_ineqs.append(
                            _hcv.EdgeInequality(lbl, "sub_total.subtotal_price", rhs_scale=cap, sense="<=")
                        )
                cur = nxt
        else:
            edges.append(_hcv.CycleEdge("sub", "total", 0.0, tol=0.0, label="__eq_sub_total__"))
            edge_bounds.append(_hcv.EdgeBound("__eq_sub_total__", min_value=0.0, max_value=0.0))

    if tot_p is not None:
        edges.append(_hcv.CycleEdge("0", "total", tot_p, label="total.total_price"))
        edge_bounds.append(_hcv.EdgeBound("total.total_price", min_value=0.0))

    # Tender layer (unified: NEVER silently drop zero/negative tenders or split tenders without changeprice!)
    if tot_p is None and tot_etc is not None and tot_etc > 0.0:
        edges.append(_hcv.CycleEdge("0", "total", tot_etc, label="total.total_etc"))
        edge_bounds.append(_hcv.EdgeBound("total.total_etc", min_value=0.0))
        split_etc_tender: float | None = None
    else:
        split_etc_tender = (
            tot_etc
            if (tot_p is not None and tot_etc is not None and tot_etc > 0.0 and cash_p is not None and chg_p is not None)
            else None
        )

    tender_parts: list[tuple[str, float]] = []
    if cash_p is not None:
        tender_parts.append(("total.cashprice", cash_p))
    if split_etc_tender is not None:
        tender_parts.append(("total.total_etc", split_etc_tender))
    if cc_p is not None:
        tender_parts.append(("total.creditcardprice", cc_p))
    if em_p is not None:
        tender_parts.append(("total.emoneyprice", em_p))

    if tender_parts:
        if chg_p is not None:
            cur = "0"
            last_tp = len(tender_parts) - 1
            for k, (lbl, val) in enumerate(tender_parts):
                nxt = "tender" if k == last_tp else f"tnd_{k}"
                edges.append(_hcv.CycleEdge(cur, nxt, val, label=lbl))
                edge_bounds.append(_hcv.EdgeBound(lbl, min_value=0.0))
                cur = nxt
            edges.append(_hcv.CycleEdge("total", "tender", chg_p, label="total.changeprice"))
            edge_bounds.append(_hcv.EdgeBound("total.changeprice", min_value=0.0))
            if len(tender_parts) == 1:
                edge_ineqs.append(_hcv.EdgeInequality("total.changeprice", tender_parts[0][0], sense="<="))
                if tot_p is not None:
                    edge_ineqs.append(_hcv.EdgeInequality("total.total_price", tender_parts[0][0], sense="<="))
            node_ineqs.append(_hcv.NodeInequality("total", "tender", min_diff=0.0))
            node_ineqs.append(_hcv.NodeInequality("0", "total", min_diff=0.0))
            node_ineqs.append(_hcv.NodeInequality("0", "tender", min_diff=0.0))
        else:
            cur = "0"
            last_tp = len(tender_parts) - 1
            for k, (lbl, val) in enumerate(tender_parts):
                nxt = "total" if k == last_tp else f"tnd_{k}"
                edges.append(_hcv.CycleEdge(cur, nxt, val, label=lbl))
                edge_bounds.append(_hcv.EdgeBound(lbl, min_value=0.0))
                cur = nxt

    if has_sub_layer:
        node_ineqs.append(_hcv.NodeInequality("0", "sub", min_diff=0.0))
        if eff_disc is None and eff_tot_round is None:
            node_ineqs.append(_hcv.NodeInequality("sub", "total", min_diff=0.0))

    # Quantity conservation component: sum(menu[i].cnt) == total.menuqty_cnt (exact tol=0.0)
    if include_unitprice_and_qty:
        mq = _parse_cord_qty(tot.get("menuqty_cnt"))
        if mq is not None and valid_menu and len(valid_menu) == len(menu_seq):
            cts = [_parse_cord_qty(m.get("cnt")) for m in valid_menu]  # type: ignore[union-attr]
            if all(c is not None for c in cts):
                cur = "q0"
                last_q = len(cts) - 1
                for mi, cval in enumerate(cts):
                    nxt = "q_tot" if mi == last_q else f"q_{mi}"
                    lbl = f"menu[{mi}].cnt"
                    edges.append(_hcv.CycleEdge(cur, nxt, float(cval), tol=0.0, label=lbl))  # type: ignore[arg-type]
                    edge_bounds.append(_hcv.EdgeBound(lbl, min_value=0.0))
                    cur = nxt
                edges.append(_hcv.CycleEdge("q0", "q_tot", mq, tol=0.0, label="total.menuqty_cnt"))
                edge_bounds.append(_hcv.EdgeBound("total.menuqty_cnt", min_value=0.0))

    res = _hcv.verify_additive_cycle_consistency(edges, abs_tol=abs_tol, rel_tol=rel_tol)
    ref = _hcv.refine_suspects_with_inequalities(
        res,
        edges,
        edge_bounds=edge_bounds,
        inequalities=edge_ineqs,
        node_inequalities=node_ineqs,
        tol=abs_tol,
        rtol=rel_tol,
    )

    if res.is_consistent:
        suspect_fields: tuple[str, ...] = ()
        refined_fields: tuple[str, ...] = ()
    else:
        seen_s: list[str] = []
        seen_set: set[str] = set()
        covered_vc: set[int] = set()
        if res.ambiguity_classes:
            top_k = res.ambiguity_classes[0].rank_key()
            for ac in res.ambiguity_classes:
                if ac.rank_key() == top_k:
                    covered_vc.update(ac.violated_cycle_indices)
                    for lb in ac.labels:
                        if lb and not lb.startswith("__") and lb not in seen_set:
                            seen_set.add(lb)
                            seen_s.append(lb)
            # Include covering minimal-clean-cycle classes for any additional violated cycles
            for ci in range(len(res.violated_cycles)):
                if ci in covered_vc:
                    continue
                cov_acs = [ac for ac in res.ambiguity_classes if ci in ac.violated_cycle_indices]
                if not cov_acs:
                    continue
                min_cc = min(ac.clean_cycle_count for ac in cov_acs)
                for ac in cov_acs:
                    if ac.clean_cycle_count == min_cc:
                        covered_vc.update(ac.violated_cycle_indices)
                        for lb in ac.labels:
                            if lb and not lb.startswith("__") and lb not in seen_set:
                                seen_set.add(lb)
                                seen_s.append(lb)
        suspect_fields = tuple(seen_s)
        if ref.refined_labels:
            rf = [lb for lb in ref.refined_labels if lb and not lb.startswith("__")]
            # Append refined labels for any uncovered violated cycles on multi-fault receipts
            if len(res.violated_cycles) > 1 and res.ambiguity_classes:
                cov0 = set()
                top_k = res.ambiguity_classes[0].rank_key()
                for ac in res.ambiguity_classes:
                    if ac.rank_key() == top_k:
                        cov0.update(ac.violated_cycle_indices)
                for ci in range(len(res.violated_cycles)):
                    if ci in cov0:
                        continue
                    cov_ais = [ai for ai, ac in enumerate(res.ambiguity_classes) if ci in ac.violated_cycle_indices]
                    if not cov_ais:
                        continue
                    min_cc = min(res.ambiguity_classes[ai].clean_cycle_count for ai in cov_ais)
                    for ai in cov_ais:
                        if res.ambiguity_classes[ai].clean_cycle_count == min_cc:
                            cov0.update(res.ambiguity_classes[ai].violated_cycle_indices)
                            ref_i = _hcv.refine_suspects_with_inequalities(
                                res,
                                edges,
                                edge_bounds=edge_bounds,
                                inequalities=edge_ineqs,
                                node_inequalities=node_ineqs,
                                class_index=ai,
                                tol=abs_tol,
                                rtol=rel_tol,
                                include_tied_top_classes=False,
                            )
                            extra_lbs = ref_i.refined_labels if ref_i.refined_labels else res.ambiguity_classes[ai].labels
                            for lb in extra_lbs:
                                if lb and not lb.startswith("__"):
                                    rf.append(lb)
            refined_fields = tuple(dict.fromkeys(rf)) if rf else suspect_fields
        else:
            refined_fields = suspect_fields

    return _pub.ReceiptVerificationResult(
        is_consistent=bool(res.is_consistent),
        n_fundamental_cycles=res.n_fundamental_cycles,
        n_violated_cycles=res.n_violated_cycles,
        max_abs_curl=res.max_abs_curl,
        suspect_fields=suspect_fields,
        refined_fields=refined_fields,
        is_uniquely_localized=(not res.is_consistent) and (len(refined_fields) == 1),
        vat_inclusive_applied=vat_applied,
        vat_inclusive_mode=vat_mode,
        cycle_result=res,
        refinement_result=ref,
    )
