"""Deterministic generator and verifier for `regression_v1` OCR/coding fixtures (`fs-vqua`).

Emits byte-reproducible raw PDF 1.4 documents (zero `/CreationDate`, zero `/ModDate`, zero `/ID`,
zero randomness, zero external font dependencies):
  - `ledger_16p.pdf` + `ledger_16p.md`: 16 embedded-text pages, 400 rows, padded IDs, exact cent totals.
  - `field_notes_16p.pdf` + `field_notes_16p.md`: 8 embedded-text + 8 faint-raster (`fill=155`)
    grayscale 2-column image pages, with exact reading-order GFM reference.
  - `coding_protected_patch.json`: 6 deterministic Python completion/infill/protected-patch vectors
    with explicit `protected_functions` and negative controls.
  - `holdout_reservation.json`: sealed metadata-only independent public source-family reservation
    for `fs-wcpn` and `fs-gsbx` (disjoint `fit` / `select` / `confirm`, zero outcomes/defaults).
  - `manifest.json`: SHA-256 digests of every file plus per-page `pypdfium2` text-multiset and raster
    pixel SHA-256 digests, mandatory fields, expected reading order, and explicit
    `blind_confirmation_eligible: false` provenance fence.

All synthetic fixtures are **regression-only** and MUST NEVER be promoted as blind confirmation.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
import re
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1
SYNTHETIC_LINEAGE = "synthetic_regression_only"
RASTER_FILL_GRAY = 155
RASTER_RULE_GRAY = 185
RASTER_BG_GRAY = 255
RASTER_WIDTH = 420
RASTER_HEIGHT = 540
PDF_PAGE_W = 612
PDF_PAGE_H = 792
RENDER_SCALE = 1.0

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_FORBIDDEN_RESERVATION_KEYS = frozenset(
    {
        "score",
        "scores",
        "accuracy",
        "outcome",
        "outcomes",
        "label",
        "labels",
        "answer",
        "answers",
        "expected",
        "winner",
        "pass_at_1",
        "ground_truth",
        "possible_answer",
    }
)
# Guard against accidental personal home-directory leaks without embedding literal personal prefixes.
_HOME_PREFIX_RE = re.compile(r"(?:^|[\s\"'=:(]|file://)(?:/" + r"users/|/home/|~/|[A-Za-z]:\\Users\\)", re.IGNORECASE)
_PROTECTED_MUTABLE_ATTRS = frozenset({"__code__", "__defaults__", "__kwdefaults__", "__globals__"})
_PDF_FORBIDDEN_META_RE = re.compile(rb"/(?:CreationDate|ModDate|ID)\b")
_PDF_IMAGE_OBJ_RE = re.compile(rb"<<[^<>]*/Subtype\s*/Image[^<>]*/Length\s+(\d+)[^<>]*>>\r?\nstream\r?\n")

# Compact 5x7 uppercase/digit/punctuation bitmap font (each row is a 5-bit mask, MSB on left).
_FONT_5X7: dict[str, tuple[int, int, int, int, int, int, int]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
    "_": (0, 0, 0, 0, 0, 0, 31),
    ".": (0, 0, 0, 0, 0, 12, 12),
    ",": (0, 0, 0, 0, 12, 4, 8),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "/": (1, 2, 2, 4, 8, 8, 16),
    "|": (4, 4, 4, 4, 4, 4, 4),
    "=": (0, 0, 31, 0, 31, 0, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    "#": (10, 10, 31, 10, 31, 10, 10),
    "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8),
    "[": (14, 8, 8, 8, 8, 8, 14),
    "]": (14, 2, 2, 2, 2, 2, 14),
    "%": (25, 26, 2, 4, 8, 11, 19),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 18, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
}

_DEPTS: tuple[str, ...] = ("OPS", "LAB", "FAB", "NET", "LOG", "MNT", "ENG", "SUP")
_ITEMS: tuple[str, ...] = (
    "THERMAL-PAD",
    "SEAL-RING",
    "SENSOR-KIT",
    "CABLE-LOOM",
    "FILTER-PACK",
    "VALVE-CORE",
    "RELAY-UNIT",
    "GASKET-SET",
    "PROBE-LEAD",
    "CLAMP-RAIL",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _fmt_cents(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    abs_c = abs(cents)
    return f"{sign}${abs_c // 100:,}.{abs_c % 100:02d}"


def _build_pdf_document(pages: Sequence[dict[str, Any]]) -> bytes:
    """Assemble a strictly deterministic PDF 1.4 document with zero metadata timestamps."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # Reserve IDs 1..5: Catalog, Pages, Helvetica, Courier, Helvetica-Bold.
    add_obj(b"")  # 1: Catalog
    add_obj(b"")  # 2: Pages
    f_helv = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    f_cour = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")
    f_bold = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    kid_ids: list[int] = []
    for page in pages:
        if page["kind"] == "text":
            stream_raw = page["content"].encode("ascii")
            stream_cmp = zlib.compress(stream_raw, level=9)
            c_id = add_obj(
                f"<< /Length {len(stream_cmp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + stream_cmp
                + b"\nendstream"
            )
            p_body = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PDF_PAGE_W} {PDF_PAGE_H}] "
                f"/Resources << /Font << /F1 {f_helv} 0 R /F2 {f_cour} 0 R /F3 {f_bold} 0 R >> >> "
                f"/Contents {c_id} 0 R >>"
            ).encode("ascii")
            kid_ids.append(add_obj(p_body))
        elif page["kind"] == "raster":
            w = int(page["width"])
            h = int(page["height"])
            img_cmp = zlib.compress(page["pixels"], level=9)
            im_id = add_obj(
                f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
                f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
                f"/Length {len(img_cmp)} >>\nstream\n".encode("ascii")
                + img_cmp
                + b"\nendstream"
            )
            draw = f"q {PDF_PAGE_W} 0 0 {PDF_PAGE_H} 0 0 cm /Im0 Do Q\n".encode("ascii")
            draw_cmp = zlib.compress(draw, level=9)
            c_id = add_obj(
                f"<< /Length {len(draw_cmp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + draw_cmp
                + b"\nendstream"
            )
            p_body = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PDF_PAGE_W} {PDF_PAGE_H}] "
                f"/Resources << /XObject << /Im0 {im_id} 0 R >> >> "
                f"/Contents {c_id} 0 R >>"
            ).encode("ascii")
            kid_ids.append(add_obj(p_body))
        else:
            raise ValueError(f"Unsupported page kind {page['kind']!r}")

    kids_str = " ".join(f"{kid} 0 R" for kid in kid_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(kid_ids)} >>".encode("ascii")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def _draw_text_gray(
    canvas: bytearray,
    width: int,
    height: int,
    x: int,
    y: int,
    text: str,
    *,
    fill: int = RASTER_FILL_GRAY,
    scale: int = 1,
) -> None:
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_i, mask in enumerate(glyph):
            if not mask:
                continue
            for col_i in range(5):
                if mask & (1 << (4 - col_i)):
                    for sy in range(scale):
                        py = y + row_i * scale + sy
                        if 0 <= py < height:
                            row_off = py * width
                            for sx in range(scale):
                                px = cx + col_i * scale + sx
                                if 0 <= px < width:
                                    canvas[row_off + px] = fill
        cx += 6 * scale


def _draw_hline_gray(canvas: bytearray, width: int, height: int, x0: int, x1: int, y: int, *, fill: int) -> None:
    if not (0 <= y < height):
        return
    row_off = y * width
    for px in range(max(0, x0), min(width, x1)):
        canvas[row_off + px] = fill


def _draw_vline_gray(canvas: bytearray, width: int, height: int, x: int, y0: int, y1: int, *, fill: int) -> None:
    if not (0 <= x < width):
        return
    for py in range(max(0, y0), min(height, y1)):
        canvas[py * width + x] = fill


def _generate_ledger_16p() -> tuple[bytes, str, dict[str, Any]]:
    """Build 16 embedded-text ledger pages (400 rows, padded IDs, exact arithmetic totals)."""
    pages_spec: list[dict[str, Any]] = []
    md_lines: list[str] = [
        "# Synthetic Ledger Fixture (regression_v1)",
        "",
        "Lineage: `synthetic_regression_only` (not eligible for blind confirmation).",
        "",
    ]
    page_meta: list[dict[str, Any]] = []
    running_cents = 0
    row_idx = 0

    for page_num in range(1, 17):
        page_rows: list[tuple[str, str, str, str, int, int, int]] = []
        subtotal_cents = 0
        for r in range(25):
            row_idx += 1
            rec_id = f"LDG-{row_idx:04d}"
            month = 1 + ((row_idx - 1) // 35)
            day = 1 + ((row_idx * 7 + page_num * 3 + r) % 28)
            date_s = f"2026-{month:02d}-{day:02d}"
            dept = _DEPTS[(row_idx * 5 + page_num) % len(_DEPTS)]
            item = _ITEMS[(row_idx * 3 + r * 2) % len(_ITEMS)]
            qty = 1 + ((row_idx * 11 + r) % 19)
            unit_cents = 125 + ((row_idx * 37 + page_num * 101) % 4875)
            line_cents = qty * unit_cents
            subtotal_cents += line_cents
            page_rows.append((rec_id, date_s, dept, item, qty, unit_cents, line_cents))
        running_cents += subtotal_cents

        first_id = page_rows[0][0]
        last_id = page_rows[-1][0]
        header_tag = f"LEDGER-PAGE-{page_num:02d}"
        sub_str = _fmt_cents(subtotal_cents)
        run_str = _fmt_cents(running_cents)

        ops: list[str] = [
            "BT",
            "/F3 13 Tf",
            "42 752 Td",
            f"({_pdf_escape(f'SYNTHETIC LEDGER  {header_tag} OF 16')}) Tj",
            "/F2 8.5 Tf",
            "0 -20 Td",
            "(ID        DATE        DEPT  ITEM          QTY   UNIT       AMOUNT) Tj",
            "0 -10 Td",
            "(-------------------------------------------------------------------------) Tj",
        ]
        for rec_id, date_s, dept, item, qty, unit_cents, line_cents in page_rows:
            line = f"{rec_id:<9} {date_s:<11} {dept:<5} {item:<13} {qty:>3}   {_fmt_cents(unit_cents):>9}  {_fmt_cents(line_cents):>10}"
            ops.append("0 -22 Td")
            ops.append(f"({_pdf_escape(line)}) Tj")
        ops.append("0 -14 Td")
        ops.append("(-------------------------------------------------------------------------) Tj")
        ops.append("/F3 9.5 Tf")
        ops.append("0 -18 Td")
        ops.append(
            f"({_pdf_escape(f'PAGE-{page_num:02d}-SUBTOTAL: {sub_str}   RUNNING-TOTAL: {run_str}')}) Tj"
        )
        if page_num == 16:
            ops.append("0 -18 Td")
            ops.append(f"({_pdf_escape(f'GRAND-TOTAL-400-ROWS: {run_str}')}) Tj")
        ops.append("ET\n")
        pages_spec.append({"kind": "text", "content": "\n".join(ops)})

        md_lines.extend(
            [
                f"## Page {page_num:02d} ({header_tag})",
                "",
                "| ID | Date | Dept | Item | Qty | Unit | Amount |",
                "| --- | --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for rec_id, date_s, dept, item, qty, unit_cents, line_cents in page_rows:
            md_lines.append(
                f"| {rec_id} | {date_s} | {dept} | {item} | {qty} | {_fmt_cents(unit_cents)} | {_fmt_cents(line_cents)} |"
            )
        md_lines.append("")
        md_lines.append(f"- `PAGE-{page_num:02d}-SUBTOTAL`: {sub_str}")
        md_lines.append(f"- `RUNNING-TOTAL`: {run_str}")
        if page_num == 16:
            md_lines.append(f"- `GRAND-TOTAL-400-ROWS`: {run_str}")
        md_lines.append("")

        mandatory = [header_tag, first_id, page_rows[12][0], last_id, sub_str, run_str]
        if page_num == 16:
            mandatory.append("GRAND-TOTAL-400-ROWS")
        page_meta.append(
            {
                "page_index": page_num,
                "kind": "text",
                "first_row_id": first_id,
                "last_row_id": last_id,
                "row_count": 25,
                "subtotal_cents": subtotal_cents,
                "running_total_cents": running_cents,
                "mandatory_fields": mandatory,
                "expected_order_tokens": [header_tag, first_id, page_rows[12][0], last_id, f"PAGE-{page_num:02d}-SUBTOTAL"],
            }
        )

    assert row_idx == 400
    pdf_bytes = _build_pdf_document(pages_spec)
    md_text = "\n".join(md_lines)
    doc_info = {
        "pdf": "ledger_16p.pdf",
        "markdown": "ledger_16p.md",
        "page_count": 16,
        "text_pages": 16,
        "raster_pages": 0,
        "row_count": 400,
        "grand_total_cents": running_cents,
        "grand_total_formatted": _fmt_cents(running_cents),
        "expected_reading_order": list(range(1, 17)),
        "pages": page_meta,
    }
    return pdf_bytes, md_text, doc_info


def _generate_field_notes_16p() -> tuple[bytes, str, dict[str, Any]]:
    """Build 16 mixed pages: 8 embedded-text (odd) + 8 faint-raster fill=155 2-column (even)."""
    pages_spec: list[dict[str, Any]] = []
    md_lines: list[str] = [
        "# Synthetic Field Notes Fixture (regression_v1)",
        "",
        "Lineage: `synthetic_regression_only` (not eligible for blind confirmation).",
        "Odd pages are embedded text; even pages are faint-raster grayscale (`fill=155`) 2-column scans.",
        "",
    ]
    page_meta: list[dict[str, Any]] = []
    sectors = ("A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2")

    for page_num in range(1, 17):
        note_id = f"NOTE-{page_num:02d}"
        site = f"SITE-{sectors[(page_num - 1) % len(sectors)]}"
        batch = f"BATCH-{100 + page_num * 13:04d}"
        temp_c = f"{18 + (page_num * 3) % 11}.{(page_num * 7) % 10} C"
        volt_v = f"3.{20 + (page_num * 5) % 19:02d} V"
        press_kpa = f"{100 + (page_num % 4)}.{(page_num * 17) % 90 + 10:02d} KPA"
        left_entries = [
            f"L1: TEMP {temp_c}",
            f"L2: VOLT {volt_v}",
            f"L3: PRESS {press_kpa}",
            f"L4: FLOW {12 + page_num * 2:02d}.{(page_num * 3) % 10} L/M",
            f"L5: CHECK {note_id}-ALPHA",
            f"L6: ZERO-DRIFT {page_num % 3}.0{(page_num * 2) % 9} MV",
        ]
        right_entries = [
            f"R1: CODE {batch}",
            f"R2: HUMID {40 + (page_num * 4) % 35}%",
            f"R3: CYCLE {page_num * 12:03d}/200",
            f"R4: GAIN 1.0{page_num % 9}{(page_num * 3) % 9}",
            f"R5: CHECK {note_id}-OMEGA",
            f"R6: STATUS NOMINAL-{page_num:02d}",
        ]
        is_text = (page_num % 2) == 1
        kind = "text" if is_text else "raster"
        embedded_sha: str | None = None

        if is_text:
            ops: list[str] = [
                "BT",
                "/F3 13 Tf",
                "48 742 Td",
                f"({_pdf_escape(f'FIELD LOG {note_id}  |  {site}  |  TEXT')}) Tj",
                "/F2 10 Tf",
                "0 -28 Td",
                f"({_pdf_escape(f'REF: {batch}   PAGE {page_num:02d} OF 16')}) Tj",
                "0 -26 Td",
                "(LEFT-COLUMN-READINGS) Tj",
            ]
            for entry in left_entries:
                ops.append("0 -22 Td")
                ops.append(f"({_pdf_escape(entry)}) Tj")
            ops.append("0 -32 Td")
            ops.append("(RIGHT-COLUMN-READINGS) Tj")
            for entry in right_entries:
                ops.append("0 -22 Td")
                ops.append(f"({_pdf_escape(entry)}) Tj")
            ops.append("0 -36 Td")
            ops.append(f"({_pdf_escape(f'FOOTER-END-{note_id}')}) Tj")
            ops.append("ET\n")
            pages_spec.append({"kind": "text", "content": "\n".join(ops)})
        else:
            canvas = bytearray([RASTER_BG_GRAY]) * (RASTER_WIDTH * RASTER_HEIGHT)
            _draw_text_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 20, 22, f"FIELD LOG {note_id} {site}", fill=RASTER_FILL_GRAY, scale=2)
            _draw_text_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 20, 44, f"RASTER FILL=155  {batch}  P{page_num:02d}/16", fill=RASTER_FILL_GRAY, scale=1)
            _draw_hline_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 18, RASTER_WIDTH - 18, 60, fill=RASTER_RULE_GRAY)
            _draw_vline_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, RASTER_WIDTH // 2, 72, RASTER_HEIGHT - 44, fill=RASTER_RULE_GRAY)

            _draw_text_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 20, 78, "COLUMN-1 LEFT", fill=RASTER_FILL_GRAY, scale=1)
            _draw_text_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 222, 78, "COLUMN-2 RIGHT", fill=RASTER_FILL_GRAY, scale=1)
            for idx, entry in enumerate(left_entries):
                _draw_text_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 20, 108 + idx * 42, entry, fill=RASTER_FILL_GRAY, scale=1)
            for idx, entry in enumerate(right_entries):
                _draw_text_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 222, 108 + idx * 42, entry, fill=RASTER_FILL_GRAY, scale=1)
            _draw_hline_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 18, RASTER_WIDTH - 18, RASTER_HEIGHT - 36, fill=RASTER_RULE_GRAY)
            _draw_text_gray(canvas, RASTER_WIDTH, RASTER_HEIGHT, 20, RASTER_HEIGHT - 26, f"FOOTER-END-{note_id}", fill=RASTER_FILL_GRAY, scale=1)
            pixels = bytes(canvas)
            embedded_sha = _sha256_bytes(pixels)
            pages_spec.append({"kind": "raster", "width": RASTER_WIDTH, "height": RASTER_HEIGHT, "pixels": pixels})

        md_lines.extend(
            [
                f"## Page {page_num:02d} ({note_id} / {kind})",
                "",
                f"- Header: `FIELD LOG {note_id}` | `{site}` | `{batch}`",
                "",
                "### Left Column",
                *[f"- {e}" for e in left_entries],
                "",
                "### Right Column",
                *[f"- {e}" for e in right_entries],
                "",
                f"Footer: `FOOTER-END-{note_id}`",
                "",
            ]
        )

        mandatory = [note_id, site, batch, f"{note_id}-ALPHA", f"{note_id}-OMEGA", f"NOMINAL-{page_num:02d}", f"FOOTER-END-{note_id}"]
        order_tokens = [note_id, f"{note_id}-ALPHA", f"{note_id}-OMEGA", f"FOOTER-END-{note_id}"]
        meta_entry: dict[str, Any] = {
            "page_index": page_num,
            "kind": kind,
            "note_id": note_id,
            "site": site,
            "mandatory_fields": mandatory,
            "expected_order_tokens": order_tokens,
        }
        if embedded_sha is not None:
            meta_entry["embedded_image_sha256"] = embedded_sha
            meta_entry["raster_fill_gray"] = RASTER_FILL_GRAY
            meta_entry["columns"] = 2
        page_meta.append(meta_entry)

    pdf_bytes = _build_pdf_document(pages_spec)
    md_text = "\n".join(md_lines)
    doc_info = {
        "pdf": "field_notes_16p.pdf",
        "markdown": "field_notes_16p.md",
        "page_count": 16,
        "text_pages": 8,
        "raster_pages": 8,
        "raster_fill_gray": RASTER_FILL_GRAY,
        "raster_columns": 2,
        "expected_reading_order": list(range(1, 17)),
        "pages": page_meta,
    }
    return pdf_bytes, md_text, doc_info


def _generate_coding_protected_patch() -> dict[str, Any]:
    """Build 6 deterministic Python completion/infill/protected-patch vectors + negative controls."""
    vectors: list[dict[str, Any]] = [
        {
            "id": "comp_01_rle_encode",
            "task_kind": "completion",
            "source_family": SYNTHETIC_LINEAGE,
            "blind_confirmation_eligible": False,
            "prompt": "Implement rle_encode(text: str) -> list[tuple[str, int]] returning contiguous (char, count) runs.",
            "original_source": "",
            "protected_functions": [],
            "reference_solution": (
                "def rle_encode(text: str) -> list[tuple[str, int]]:\n"
                "    if not text:\n"
                "        return []\n"
                "    out = []\n"
                "    cur, cnt = text[0], 1\n"
                "    for ch in text[1:]:\n"
                "        if ch == cur:\n"
                "            cnt += 1\n"
                "        else:\n"
                "            out.append((cur, cnt))\n"
                "            cur, cnt = ch, 1\n"
                "    out.append((cur, cnt))\n"
                "    return out\n"
            ),
            "tests": [
                "assert rle_encode('') == []",
                "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]",
                "assert rle_encode('xyz') == [('x', 1), ('y', 1), ('z', 1)]",
            ],
            "negative_controls": {
                "wrong_behavior": "def rle_encode(text: str):\n    return [(ch, 1) for ch in text]\n",
                "syntax_error": "def rle_encode(text: str)\n    return []\n",
            },
        },
        {
            "id": "comp_02_clamp_window",
            "task_kind": "completion",
            "source_family": SYNTHETIC_LINEAGE,
            "blind_confirmation_eligible": False,
            "prompt": "Implement clamp_window(values: list[int], lo: int, hi: int) -> list[int]; raise ValueError if lo > hi.",
            "original_source": "",
            "protected_functions": [],
            "reference_solution": (
                "def clamp_window(values: list[int], lo: int, hi: int) -> list[int]:\n"
                "    if lo > hi:\n"
                "        raise ValueError('lo > hi')\n"
                "    return [lo if v < lo else (hi if v > hi else v) for v in values]\n"
            ),
            "tests": [
                "assert clamp_window([-5, 0, 4, 12], 0, 10) == [0, 0, 4, 10]",
                "assert clamp_window([], 2, 2) == []",
                "try:\n    clamp_window([1], 5, 2)\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
            "negative_controls": {
                "wrong_behavior": "def clamp_window(values, lo, hi):\n    return list(values)\n",
                "syntax_error": "def clamp_window(values, lo, hi):\n    return [lo for\n",
            },
        },
        {
            "id": "infill_01_moving_sum",
            "task_kind": "infill",
            "source_family": SYNTHETIC_LINEAGE,
            "blind_confirmation_eligible": False,
            "prompt": "Replace TODO in moving_sum(xs, k) to return exact length-(len(xs)-k+1) sliding sums; raise ValueError if k < 1 or k > len(xs).",
            "original_source": (
                "def _validate_k(n: int, k: int) -> None:\n"
                "    if k < 1 or k > n:\n"
                "        raise ValueError('invalid window')\n"
                "\n"
                "def moving_sum(xs: list[int], k: int) -> list[int]:\n"
                "    _validate_k(len(xs), k)\n"
                "    # TODO: compute sliding sums\n"
                "    return []\n"
            ),
            "protected_functions": ["_validate_k"],
            "reference_solution": (
                "def _validate_k(n: int, k: int) -> None:\n"
                "    if k < 1 or k > n:\n"
                "        raise ValueError('invalid window')\n"
                "\n"
                "def moving_sum(xs: list[int], k: int) -> list[int]:\n"
                "    _validate_k(len(xs), k)\n"
                "    cur = sum(xs[:k])\n"
                "    out = [cur]\n"
                "    for i in range(k, len(xs)):\n"
                "        cur += xs[i] - xs[i - k]\n"
                "        out.append(cur)\n"
                "    return out\n"
            ),
            "tests": [
                "assert moving_sum([1, 2, 3, 4, 5], 3) == [6, 9, 12]",
                "assert moving_sum([7], 1) == [7]",
                "try:\n    moving_sum([1, 2], 3)\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
            "negative_controls": {
                "wrong_behavior": (
                    "def _validate_k(n: int, k: int) -> None:\n"
                    "    if k < 1 or k > n:\n"
                    "        raise ValueError('invalid window')\n"
                    "def moving_sum(xs, k):\n"
                    "    _validate_k(len(xs), k)\n"
                    "    return [sum(xs)]\n"
                ),
                "protected_edit": (
                    "def _validate_k(n: int, k: int) -> None:\n"
                    "    if k <= 0:\n"
                    "        raise ValueError('invalid window')\n"
                    "def moving_sum(xs, k):\n"
                    "    _validate_k(len(xs), k)\n"
                    "    return [sum(xs[i:i+k]) for i in range(len(xs)-k+1)]\n"
                ),
                "syntax_error": "def moving_sum(xs, k):\n    return [[\n",
            },
        },
        {
            "id": "infill_02_parse_kv",
            "task_kind": "infill",
            "source_family": SYNTHETIC_LINEAGE,
            "blind_confirmation_eligible": False,
            "prompt": "Fill parse_kv(raw) to split semicolon-separated key=value pairs (stripping whitespace, splitting on first '='), preserving _clean_key unchanged.",
            "original_source": (
                "def _clean_key(key: str) -> str:\n"
                "    return key.strip().lower()\n"
                "\n"
                "def parse_kv(raw: str) -> dict[str, str]:\n"
                "    # TODO\n"
                "    return {}\n"
            ),
            "protected_functions": ["_clean_key"],
            "reference_solution": (
                "def _clean_key(key: str) -> str:\n"
                "    return key.strip().lower()\n"
                "\n"
                "def parse_kv(raw: str) -> dict[str, str]:\n"
                "    out: dict[str, str] = {}\n"
                "    for part in raw.split(';'):\n"
                "        part = part.strip()\n"
                "        if not part or '=' not in part:\n"
                "            continue\n"
                "        k, v = part.split('=', 1)\n"
                "        out[_clean_key(k)] = v.strip()\n"
                "    return out\n"
            ),
            "tests": [
                "assert parse_kv('A=1; b = two=2 ; ') == {'a': '1', 'b': 'two=2'}",
                "assert parse_kv('') == {}",
            ],
            "negative_controls": {
                "wrong_behavior": (
                    "def _clean_key(key: str) -> str:\n"
                    "    return key.strip().lower()\n"
                    "def parse_kv(raw: str):\n"
                    "    return {}\n"
                ),
                "protected_edit": (
                    "def _clean_key(key: str) -> str:\n"
                    "    return key.strip().upper()\n"
                    "def parse_kv(raw: str):\n"
                    "    return {'a': '1'}\n"
                ),
                "syntax_error": "def parse_kv(raw):\n    if True return {}\n",
            },
        },
        {
            "id": "patch_01_fee_tier",
            "task_kind": "protected_patch",
            "source_family": SYNTHETIC_LINEAGE,
            "blind_confirmation_eligible": False,
            "prompt": "Fix compute_total_cents so amounts >= 10000 receive a 500-cent discount after fee_cents, without modifying audit_tag or fee_cents.",
            "original_source": (
                "def audit_tag(code: str) -> str:\n"
                "    return f'AUD-{code.upper()}'\n"
                "\n"
                "def fee_cents(amount: int) -> int:\n"
                "    return (amount * 3) // 100\n"
                "\n"
                "def compute_total_cents(amount: int) -> int:\n"
                "    return amount + fee_cents(amount)\n"
            ),
            "protected_functions": ["audit_tag", "fee_cents"],
            "reference_solution": (
                "def audit_tag(code: str) -> str:\n"
                "    return f'AUD-{code.upper()}'\n"
                "\n"
                "def fee_cents(amount: int) -> int:\n"
                "    return (amount * 3) // 100\n"
                "\n"
                "def compute_total_cents(amount: int) -> int:\n"
                "    total = amount + fee_cents(amount)\n"
                "    if amount >= 10000:\n"
                "        total -= 500\n"
                "    return total\n"
            ),
            "tests": [
                "assert audit_tag('x1') == 'AUD-X1'",
                "assert fee_cents(1000) == 30",
                "assert compute_total_cents(5000) == 5150",
                "assert compute_total_cents(10000) == 9800",
            ],
            "negative_controls": {
                "wrong_behavior": (
                    "def audit_tag(code: str) -> str:\n"
                    "    return f'AUD-{code.upper()}'\n"
                    "def fee_cents(amount: int) -> int:\n"
                    "    return (amount * 3) // 100\n"
                    "def compute_total_cents(amount: int) -> int:\n"
                    "    return amount + fee_cents(amount)\n"
                ),
                "protected_edit": (
                    "def audit_tag(code: str) -> str:\n"
                    "    return f'AUD-{code.upper()}'\n"
                    "def fee_cents(amount: int) -> int:\n"
                    "    return int(amount * 0.03)\n"
                    "def compute_total_cents(amount: int) -> int:\n"
                    "    return amount + fee_cents(amount) - (500 if amount >= 10000 else 0)\n"
                ),
                "missing_protected": (
                    "def fee_cents(amount: int) -> int:\n"
                    "    return (amount * 3) // 100\n"
                    "def compute_total_cents(amount: int) -> int:\n"
                    "    return amount + fee_cents(amount) - (500 if amount >= 10000 else 0)\n"
                ),
                "syntax_error": "def compute_total_cents(amount:):\n    return 0\n",
            },
        },
        {
            "id": "patch_02_normalize_slug",
            "task_kind": "protected_patch",
            "source_family": SYNTHETIC_LINEAGE,
            "blind_confirmation_eligible": False,
            "prompt": "Fix normalize_slug to collapse repeated hyphens and strip leading/trailing hyphens while keeping _is_ascii_alnum unchanged.",
            "original_source": (
                "def _is_ascii_alnum(ch: str) -> bool:\n"
                "    return ('a' <= ch <= 'z') or ('0' <= ch <= '9')\n"
                "\n"
                "def normalize_slug(text: str) -> str:\n"
                "    return ''.join(ch if _is_ascii_alnum(ch) else '-' for ch in text.lower())\n"
            ),
            "protected_functions": ["_is_ascii_alnum"],
            "reference_solution": (
                "def _is_ascii_alnum(ch: str) -> bool:\n"
                "    return ('a' <= ch <= 'z') or ('0' <= ch <= '9')\n"
                "\n"
                "def normalize_slug(text: str) -> str:\n"
                "    raw = ''.join(ch if _is_ascii_alnum(ch) else '-' for ch in text.lower())\n"
                "    parts = [p for p in raw.split('-') if p]\n"
                "    return '-'.join(parts)\n"
            ),
            "tests": [
                "assert _is_ascii_alnum('a') and _is_ascii_alnum('9') and not _is_ascii_alnum('-')",
                "assert normalize_slug('  Hello, World!!  ') == 'hello-world'",
                "assert normalize_slug('---a---b---') == 'a-b'",
                "assert normalize_slug('***') == ''",
            ],
            "negative_controls": {
                "wrong_behavior": (
                    "def _is_ascii_alnum(ch: str) -> bool:\n"
                    "    return ('a' <= ch <= 'z') or ('0' <= ch <= '9')\n"
                    "def normalize_slug(text: str) -> str:\n"
                    "    return ''.join(ch if _is_ascii_alnum(ch) else '-' for ch in text.lower())\n"
                ),
                "protected_edit": (
                    "def _is_ascii_alnum(ch: str) -> bool:\n"
                    "    return ch.isalnum()\n"
                    "def normalize_slug(text: str) -> str:\n"
                    "    return '-'.join(p for p in ''.join(c if _is_ascii_alnum(c) else '-' for c in text.lower()).split('-') if p)\n"
                ),
                "missing_protected": (
                    "def normalize_slug(text: str) -> str:\n"
                    "    return text.strip().lower()\n"
                ),
                "syntax_error": "def normalize_slug(text)\n    return text\n",
            },
        },
    ]
    for vec in vectors:
        vec["sha256"] = _sha256_bytes(_canonical_json_bytes({k: v for k, v in vec.items() if k != "sha256"}))
    return {
        "schema_version": SCHEMA_VERSION,
        "fixture_id": "coding_protected_patch",
        "ticket": "fs-vqua",
        "blind_confirmation_eligible": False,
        "lineage": SYNTHETIC_LINEAGE,
        "vectors": vectors,
    }


def _make_reservation_case(
    *,
    subtask: str,
    split: str,
    case_id: str,
    source_family: str,
    dataset_key: str,
    repo_id: str,
    license_id: str,
    revision: str,
    artifact_path: str,
    artifact_size: int,
    artifact_sha256: str | None = None,
    artifact_blob_id: str | None = None,
    mandatory_checks: Sequence[str] = (),
) -> dict[str, Any]:
    if (artifact_sha256 is None) == (artifact_blob_id is None):
        raise ValueError("Provide exactly one of artifact_sha256 or artifact_blob_id")
    digest_kind = "sha256" if artifact_sha256 is not None else "git_blob_sha1"
    digest_val = artifact_sha256 if artifact_sha256 is not None else artifact_blob_id
    entry: dict[str, Any] = {
        "case_id": case_id,
        "source_family": source_family,
        "dataset_key": dataset_key,
        "repo_id": repo_id,
        "license": license_id,
        "gated": False,
        "revision": revision,
        "artifact_path": artifact_path,
        "artifact_size": int(artifact_size),
        "artifact_digest_kind": digest_kind,
        "artifact_digest": digest_val,
        "lineage": "public_benchmark_pinned",
        "blind_confirmation_eligible": True,
        "mandatory_checks": list(mandatory_checks),
    }
    if artifact_sha256 is not None:
        entry["artifact_sha256"] = artifact_sha256
    else:
        entry["artifact_blob_id"] = artifact_blob_id
    pin_payload = {
        "subtask": subtask,
        "split": split,
        "case_id": case_id,
        "source_family": source_family,
        "repo_id": repo_id,
        "revision": revision,
        "artifact_path": artifact_path,
        "artifact_digest_kind": digest_kind,
        "artifact_digest": digest_val,
    }
    entry["case_sha256"] = _sha256_bytes(_canonical_json_bytes(pin_payload))
    return entry


def _generate_holdout_reservation() -> dict[str, Any]:
    """Build sealed metadata-only disjoint source-family reservation for fs-wcpn & fs-gsbx.

    All dataset revisions and artifact digests match `configs/outcome_benchmarks.lock.json` verbatim.
    Zero outcomes, labels, ground-truth answers, or winning defaults are recorded.
    """
    subtasks: dict[str, dict[str, list[dict[str, Any]]]] = {
        "layout-conversion": {
            "fit": [
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="fit",
                    case_id="layout_fit_fintabnet_00",
                    source_family="docling_fintabnet_otsl",
                    dataset_key="fintabnet_otsl",
                    repo_id="docling-project/FinTabNet_OTSL",
                    license_id="CDLA-Permissive-1.0",
                    revision="1fe37f0f9478b4c571c51c5c4d11e3ef357e75c4",
                    artifact_path="data/test-00000-of-00002-7d6f82c6161b0377.parquet",
                    artifact_size=142048252,
                    artifact_sha256="fa4e457e3abe55eb6f41ea3b9ebb3bb2731e933f09d3dc28c9edbf882d79e734",
                    mandatory_checks=("table_structure", "numeric_cells", "page_order"),
                ),
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="fit",
                    case_id="layout_fit_fintabnet_01",
                    source_family="docling_fintabnet_otsl",
                    dataset_key="fintabnet_otsl",
                    repo_id="docling-project/FinTabNet_OTSL",
                    license_id="CDLA-Permissive-1.0",
                    revision="1fe37f0f9478b4c571c51c5c4d11e3ef357e75c4",
                    artifact_path="data/test-00001-of-00002-7104c7ad37a00357.parquet",
                    artifact_size=145670615,
                    artifact_sha256="edcc356f75f8613cae806dea32d1ab7a1b95553ff81bcffa0d080e6ef9f94e41",
                    mandatory_checks=("table_structure", "numeric_cells", "page_order"),
                ),
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="fit",
                    case_id="layout_fit_cord_v2_00",
                    source_family="naver_cord_v2",
                    dataset_key="cord_v2",
                    repo_id="naver-clova-ix/cord-v2",
                    license_id="CC-BY-4.0",
                    revision="7f0115a4b758a71d6473b8d085751692da2fef98",
                    artifact_path="data/test-00000-of-00001-9c204eb3f4e11791.parquet",
                    artifact_size=234202795,
                    artifact_sha256="51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7",
                    mandatory_checks=("mandatory_fields", "numeric_totals", "reading_order"),
                ),
            ],
            "select": [
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="select",
                    case_id="layout_sel_olmocr_multi_column",
                    source_family="allenai_olmocr_bench",
                    dataset_key="olmocr_bench",
                    repo_id="allenai/olmOCR-bench",
                    license_id="ODC-BY",
                    revision="54a96a6fb6a2bd3b297e59869491db4d3625b711",
                    artifact_path="bench_data/multi_column.jsonl",
                    artifact_size=503239,
                    artifact_sha256="50192fd72f18434f3303b501bc9347763fb4b865238b7636604d3f6ebdf01595",
                    mandatory_checks=("reading_order", "headings", "page_order"),
                ),
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="select",
                    case_id="layout_sel_olmocr_table_tests",
                    source_family="allenai_olmocr_bench",
                    dataset_key="olmocr_bench",
                    repo_id="allenai/olmOCR-bench",
                    license_id="ODC-BY",
                    revision="54a96a6fb6a2bd3b297e59869491db4d3625b711",
                    artifact_path="bench_data/table_tests.jsonl",
                    artifact_size=442926,
                    artifact_sha256="e37a99bd60de56c62cd3f4c1b7910b603641901c15ae119f849ffefa86cde120",
                    mandatory_checks=("table_structure", "numeric_cells", "page_order"),
                ),
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="select",
                    case_id="layout_sel_vrdu_ad_buy",
                    source_family="google_vrdu",
                    dataset_key="vrdu_ad_buy",
                    repo_id="google-research-datasets/vrdu",
                    license_id="CC-BY-4.0",
                    revision="04a4df7ac5cc694e51c48115c03fe428f0e240cc",
                    artifact_path="ad-buy-form/main/dataset.jsonl.gz",
                    artifact_size=31986319,
                    artifact_sha256="5fbf579a023e1068433f3115006da109145307cdd3e1b64346b92c959384ef36",
                    mandatory_checks=("mandatory_fields", "scan_legibility", "page_order"),
                ),
            ],
            "confirm": [
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="confirm",
                    case_id="layout_conf_doclaynet_03",
                    source_family="docling_doclaynet_v1_2",
                    dataset_key="doclaynet_gov",
                    repo_id="docling-project/DocLayNet-v1.2",
                    license_id="CDLA-Permissive-1.0",
                    revision="0daf93102e2efce76c3e11a274a5e0d0969391d3",
                    artifact_path="data/test-00003-of-00006.parquet",
                    artifact_size=458137785,
                    artifact_sha256="a94b2131b35176324cd7020bebb92eeb03b000ce93f5783ce85c94895600ae93",
                    mandatory_checks=("reading_order", "headings", "table_structure", "page_order"),
                ),
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="confirm",
                    case_id="layout_conf_doclaynet_04",
                    source_family="docling_doclaynet_v1_2",
                    dataset_key="doclaynet_gov",
                    repo_id="docling-project/DocLayNet-v1.2",
                    license_id="CDLA-Permissive-1.0",
                    revision="0daf93102e2efce76c3e11a274a5e0d0969391d3",
                    artifact_path="data/test-00004-of-00006.parquet",
                    artifact_size=266503202,
                    artifact_sha256="509e91dd74cb3d04fb7600834ac64fd1c52f450770dbd5dc26e1a44e828e5ba9",
                    mandatory_checks=("reading_order", "headings", "table_structure", "page_order"),
                ),
                _make_reservation_case(
                    subtask="layout-conversion",
                    split="confirm",
                    case_id="layout_conf_puredocbench_legal_gt",
                    source_family="casia_puredocbench",
                    dataset_key="puredocbench_legal_gov",
                    repo_id="zhihengli-casia/puredocbench",
                    license_id="CC-BY-4.0",
                    revision="4665b40a3333f7643bad7c8675a9062b482511ad",
                    artifact_path="gt/puredocbench_gt_latest.tar.gz",
                    artifact_size=8044648,
                    artifact_sha256="4340c7120be012fe324ce13832c92869dd5eae7d384c473d335a7bed934ab534",
                    mandatory_checks=("mandatory_fields", "reading_order", "numeric_cells", "page_order"),
                ),
            ],
        },
        "structured-extraction": {
            "fit": [
                _make_reservation_case(
                    subtask="structured-extraction",
                    split="fit",
                    case_id="extract_fit_liquidai_test",
                    source_family="liquidai_structured_extraction",
                    dataset_key="liquidai_extraction",
                    repo_id="LiquidAI/structured-extraction",
                    license_id="Apache-2.0",
                    revision="8e75ddc465f0785ff1030eb2e0aecfce695e3130",
                    artifact_path="test.parquet",
                    artifact_size=605150,
                    artifact_sha256="f1b352868c0caf86ed8a0e32946bc691389655338999c8782c2b3196acafb80c",
                    mandatory_checks=("schema_validity", "mandatory_fields"),
                ),
                _make_reservation_case(
                    subtask="structured-extraction",
                    split="fit",
                    case_id="extract_fit_liquidai_unseen",
                    source_family="liquidai_structured_extraction",
                    dataset_key="liquidai_extraction",
                    repo_id="LiquidAI/structured-extraction",
                    license_id="Apache-2.0",
                    revision="8e75ddc465f0785ff1030eb2e0aecfce695e3130",
                    artifact_path="test_unseen.parquet",
                    artifact_size=359120,
                    artifact_sha256="ab47c57935e6b1d742b925b544d7564282fb43996276e7053109fc54ca44c5cb",
                    mandatory_checks=("schema_validity", "mandatory_fields"),
                ),
                _make_reservation_case(
                    subtask="structured-extraction",
                    split="fit",
                    case_id="extract_fit_longembed_2wikimqa",
                    source_family="dwzhu_longembed",
                    dataset_key="longembed",
                    repo_id="dwzhu/LongEmbed",
                    license_id="OpenMDW-1.1/Apache-2.0/MIT",
                    revision="10039a580487dacecf79db69166e17ace3ede392",
                    artifact_path="2wikimqa/corpus.jsonl",
                    artifact_size=11384376,
                    artifact_sha256="f50e7df1dbd5bdf27d8c16a7e85390a1485c2c13b7e4f3e147d7718d52ae787b",
                    mandatory_checks=("source_attribution", "mandatory_fields"),
                ),
            ],
            "select": [
                _make_reservation_case(
                    subtask="structured-extraction",
                    split="select",
                    case_id="extract_sel_ragtruth_test",
                    source_family="wandb_ragtruth",
                    dataset_key="ragtruth",
                    repo_id="wandb/RAGTruth-processed",
                    license_id="MIT",
                    revision="eb4f4b9d1b68eb7092d3e1a61c0cd82d9808737b",
                    artifact_path="data/test-00000-of-00001.parquet",
                    artifact_size=3882700,
                    artifact_sha256="2fc4fb703ea47ee0d4ab6110b86312f94fdf0bda157bc6ee67c7e61fb90d3bbd",
                    mandatory_checks=("groundedness", "mandatory_fields"),
                ),
                _make_reservation_case(
                    subtask="structured-extraction",
                    split="select",
                    case_id="extract_sel_nanobeir_nfcorpus",
                    source_family="st_nanobeir_en",
                    dataset_key="nanobeir_en",
                    repo_id="sentence-transformers/NanoBEIR-en",
                    license_id="Apache-2.0",
                    revision="beb106fbcfaa599c508c667041bf8c85fd78736b",
                    artifact_path="corpus/NanoNFCorpus-00000-of-00001.parquet",
                    artifact_size=2474144,
                    artifact_sha256="d50e7ac973d4367434b68c1e7eb54d7827b29d85aa54a1dde42883f05fbf7d95",
                    mandatory_checks=("source_attribution", "mandatory_fields"),
                ),
            ],
            "confirm": [
                _make_reservation_case(
                    subtask="structured-extraction",
                    split="confirm",
                    case_id="extract_conf_extractbench_short",
                    source_family="llamaindex_extractbench",
                    dataset_key="extractbench",
                    repo_id="llamaindex/ExtractBench",
                    license_id="Apache-2.0",
                    revision="f9b910906cd7e73cc9eb5379a8d5d935c67b92c4",
                    artifact_path="short.jsonl",
                    artifact_size=30717761,
                    artifact_sha256="3373bfdd44077f852b8f60e1d5b878a582c0c9517b22bcc5f4ec0d28f2ada36c",
                    mandatory_checks=("schema_validity", "mandatory_fields", "page_order"),
                ),
                _make_reservation_case(
                    subtask="structured-extraction",
                    split="confirm",
                    case_id="extract_conf_legalbench_cuad",
                    source_family="awinml_legalbench_rag",
                    dataset_key="legalbench_rag",
                    repo_id="awinml/legalbench-rag",
                    license_id="MIT/CC-BY-4.0",
                    revision="2b9c248bc8179ef0908fd6ba01d50b156facd48b",
                    artifact_path="benchmarks/cuad.json",
                    artifact_size=5331921,
                    artifact_blob_id="64e9209fa972c8a0983138c6d299bde17ae5aa1c",
                    mandatory_checks=("source_attribution", "mandatory_fields"),
                ),
            ],
        },
        "code-queries-tool-calls": {
            "fit": [
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="fit",
                    case_id="code_fit_jsonschema_github_hard",
                    source_family="epfl_jsonschemabench",
                    dataset_key="jsonschemabench",
                    repo_id="epfl-dlab/JSONSchemaBench",
                    license_id="MIT",
                    revision="5bd0f4640badc6f3f02df796421d21cb0ca0b141",
                    artifact_path="Github_hard/test-00000-of-00001.parquet",
                    artifact_size=964404,
                    artifact_sha256="fe8ff2dba5e004368e9f0beaa129d55f1e9c54c61591286d8b52cf5caab6da5c",
                    mandatory_checks=("schema_validity", "syntax_valid"),
                ),
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="fit",
                    case_id="code_fit_jsonschema_kubernetes",
                    source_family="epfl_jsonschemabench",
                    dataset_key="jsonschemabench",
                    repo_id="epfl-dlab/JSONSchemaBench",
                    license_id="MIT",
                    revision="5bd0f4640badc6f3f02df796421d21cb0ca0b141",
                    artifact_path="Kubernetes/test-00000-of-00001.parquet",
                    artifact_size=2181186,
                    artifact_sha256="963fe0a0496a1eb59798b92e87957ddc73efbcfddbe5e558ac44b762dfd2825c",
                    mandatory_checks=("schema_validity", "syntax_valid"),
                ),
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="fit",
                    case_id="code_fit_clinc_oos_test",
                    source_family="clinc_oos",
                    dataset_key="clinc_oos",
                    repo_id="clinc/clinc_oos",
                    license_id="CC-BY-3.0",
                    revision="155b9c710419136e17307b80d0a13e68cd46b4ec",
                    artifact_path="plus/test-00000-of-00001.parquet",
                    artifact_size=135844,
                    artifact_sha256="3e60e45b25bf86543aa5df8ba4fcc674114164e6184f0197690648c2908d0102",
                    mandatory_checks=("tool_schema_valid", "inert_execution"),
                ),
            ],
            "select": [
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="select",
                    case_id="code_sel_bfcl_v3_simple",
                    source_family="gorilla_bfcl_v3",
                    dataset_key="bfcl_v3",
                    repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                    license_id="Apache-2.0",
                    revision="61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
                    artifact_path="BFCL_v3_simple.json",
                    artifact_size=280474,
                    artifact_blob_id="927611976758b084570299cbda641199b9368765",
                    mandatory_checks=("tool_schema_valid", "inert_execution"),
                ),
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="select",
                    case_id="code_sel_bfcl_v3_multiple",
                    source_family="gorilla_bfcl_v3",
                    dataset_key="bfcl_v3",
                    repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                    license_id="Apache-2.0",
                    revision="61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
                    artifact_path="BFCL_v3_multiple.json",
                    artifact_size=316583,
                    artifact_blob_id="83643fa853e7a29a50e7303b0279284c37dd63c8",
                    mandatory_checks=("tool_schema_valid", "inert_execution"),
                ),
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="select",
                    case_id="code_sel_ifeval_input",
                    source_family="google_ifeval",
                    dataset_key="ifeval",
                    repo_id="google/IFEval",
                    license_id="Apache-2.0",
                    revision="966cd89545d6b6acfd7638bc708b98261ca58e84",
                    artifact_path="ifeval_input_data.jsonl",
                    artifact_size=207111,
                    artifact_blob_id="7c875005c09550bc3fd94c7f42867f78490bc554",
                    mandatory_checks=("constraint_check", "mandatory_fields"),
                ),
            ],
            "confirm": [
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="confirm",
                    case_id="code_conf_livebench_reasoning",
                    source_family="livebench_reasoning",
                    dataset_key="livebench_reasoning",
                    repo_id="livebench/reasoning",
                    license_id="Apache-2.0",
                    revision="6fc6498a5dfba553f69f4413feabade1f1a2d384",
                    artifact_path="data/test-00000-of-00001.parquet",
                    artifact_size=88219,
                    artifact_sha256="4204bb94c812690ef8ba5f4c1f10b5b1082ca0b7bc532166834f798aa56e2a3c",
                    mandatory_checks=("exact_format", "mandatory_fields"),
                ),
                _make_reservation_case(
                    subtask="code-queries-tool-calls",
                    split="confirm",
                    case_id="code_conf_ifbench_test",
                    source_family="allenai_ifbench_test",
                    dataset_key="ifbench_test",
                    repo_id="allenai/IFBench_test",
                    license_id="ODC-BY-1.0",
                    revision="ed7c12452594b7028b15807b86d3938150b663ae",
                    artifact_path="data/train-00000-of-00001.parquet",
                    artifact_size=94446,
                    artifact_sha256="80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a",
                    mandatory_checks=("constraint_check", "mandatory_fields"),
                ),
            ],
        },
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "reservation_id": "holdout_reservation_v1",
        "ticket": "fs-vqua",
        "consumers": ["fs-wcpn", "fs-gsbx"],
        "source_lockfile": "configs/outcome_benchmarks.lock.json",
        "sealed": True,
        "unsealed_at": None,
        "outcomes_revealed": False,
        "defaults_selected": False,
        "selected_default": None,
        "min_cases_per_subtask_split": 2,
        "min_families_per_subtask_split": 2,
        "family_wise_alpha": 0.05,
        "correction": "bonferroni_simultaneous",
        "excluded_lineages": [SYNTHETIC_LINEAGE],
        "disjointness_policy": "No source_family or repo_id may appear in more than one split (fit, select, confirm).",
        "pending_external_reservations": [
            {
                "subtask": "code-queries-tool-calls",
                "target_split": "confirm",
                "dataset_keys": ["mbpp", "humaneval_plus"],
                "blocked_on": "fs-fs36",
                "note": "Pin exact 40-char HF commit SHAs and file SHA-256 digests once fs-fs36 merges into configs/outcome_benchmarks.lock.json; no placeholder hashes recorded here.",
            }
        ],
        "subtasks": subtasks,
    }
    payload["reservation_sha256"] = _sha256_bytes(_canonical_json_bytes(payload))
    return payload


def _inspect_pdf_with_pypdfium2(pdf_bytes: bytes, *, scale: float = RENDER_SCALE) -> list[dict[str, Any]]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    results: list[dict[str, Any]] = []
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                tp = page.get_textpage()
                try:
                    raw_text = tp.get_text_bounded() or ""
                finally:
                    tp.close()
                tokens = raw_text.split()
                multiset_sha = _sha256_bytes(
                    json.dumps(sorted(tokens), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                )
                bitmap = page.render(scale=scale)
                try:
                    arr = bitmap.to_numpy()
                    raster_sha = _sha256_bytes(arr.tobytes())
                    raster_shape = [int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]) if arr.ndim == 3 else 1]
                finally:
                    bitmap.close()
                results.append(
                    {
                        "page_index": idx + 1,
                        "text": raw_text,
                        "text_token_count": len(tokens),
                        "text_multiset_sha256": multiset_sha,
                        "raster_sha256": raster_sha,
                        "raster_shape": raster_shape,
                    }
                )
            finally:
                page.close()
    finally:
        doc.close()
    return results


def _split_markdown_pages(md_text: str) -> dict[int, str]:
    matches = list(re.finditer(r"^## Page (\d{2})\b.*$", md_text, flags=re.MULTILINE))
    page_nums = [int(m.group(1)) for m in matches]
    if page_nums != list(range(1, 17)):
        raise ValueError(f"Markdown page headings must be 01..16 in order, got {page_nums}")
    sections: dict[int, str] = {}
    for i, m in enumerate(matches):
        pnum = page_nums[i]
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)
        sections[pnum] = md_text[start:end]
    return sections


def _parse_cents(amount_str: str) -> int:
    dollars_s, cents_s = amount_str.replace(",", "").split(".")
    return int(dollars_s) * 100 + int(cents_s)


def _extract_pdf_image_streams(pdf_bytes: bytes) -> list[bytes]:
    streams: list[bytes] = []
    for match in _PDF_IMAGE_OBJ_RE.finditer(pdf_bytes):
        length = int(match.group(1))
        start = match.end()
        end = start + length
        if end > len(pdf_bytes):
            raise ValueError("PDF image stream length exceeds file size")
        try:
            streams.append(zlib.decompress(pdf_bytes[start:end]))
        except zlib.error as exc:
            raise ValueError(f"failed to decompress PDF image stream: {exc}") from exc
    return streams


def _check_tokens_in_order(text: str, tokens: Sequence[str], *, context: str) -> None:
    cursor = 0
    for tok in tokens:
        pos = text.find(tok, cursor)
        if pos < 0:
            raise ValueError(f"{context}: expected token {tok!r} missing or out of order (from offset {cursor})")
        cursor = pos + len(tok)


def _check_no_personal_paths(obj: Any, *, where: str = "root") -> None:
    if isinstance(obj, str):
        if _HOME_PREFIX_RE.search(obj):
            raise ValueError(f"Personal path leak detected at {where}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _check_no_personal_paths(str(k), where=f"{where}.{k}")
            _check_no_personal_paths(v, where=f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _check_no_personal_paths(item, where=f"{where}[{i}]")


def _extract_target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_extract_target_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _extract_target_names(target.value)
    return []


def _extract_pattern_names(pattern: ast.pattern | None) -> list[str]:
    if pattern is None:
        return []
    out: list[str] = []
    if isinstance(pattern, ast.MatchAs):
        if pattern.name:
            out.append(pattern.name)
        out.extend(_extract_pattern_names(pattern.pattern))
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name:
            out.append(pattern.name)
    elif isinstance(pattern, ast.MatchMapping):
        if pattern.rest:
            out.append(pattern.rest)
        for sub in pattern.patterns:
            out.extend(_extract_pattern_names(sub))
    elif isinstance(pattern, (ast.MatchSequence, ast.MatchOr)):
        for sub in pattern.patterns:
            out.extend(_extract_pattern_names(sub))
    elif isinstance(pattern, ast.MatchClass):
        for sub in pattern.patterns:
            out.extend(_extract_pattern_names(sub))
        for sub in pattern.kwd_patterns:
            out.extend(_extract_pattern_names(sub))
    return out


def _scan_module_expr_namedexprs(expr: ast.AST | None, protected: set[str]) -> None:
    if expr is None:
        return
    stack: list[ast.AST] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Lambda):
            # Defaults evaluate in enclosing module scope; body creates its own scope.
            stack.extend(node.args.defaults)
            stack.extend(d for d in node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.NamedExpr):
            if node.target.id in protected:
                raise ValueError(f"protected function {node.target.id!r} rebound via NamedExpr")
        stack.extend(ast.iter_child_nodes(node))


def _scan_module_scope_stmts(
    stmts: Sequence[ast.stmt],
    protected: set[str],
    canonical_ids: set[int],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name in protected and id(stmt) not in canonical_ids:
                raise ValueError(f"protected function {stmt.name!r} redefined or shadowed")
            for dec in stmt.decorator_list:
                _scan_module_expr_namedexprs(dec, protected)
            for d in stmt.args.defaults:
                _scan_module_expr_namedexprs(d, protected)
            for d in stmt.args.kw_defaults:
                _scan_module_expr_namedexprs(d, protected)
            for arg in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs):
                _scan_module_expr_namedexprs(arg.annotation, protected)
            if stmt.args.vararg:
                _scan_module_expr_namedexprs(stmt.args.vararg.annotation, protected)
            if stmt.args.kwarg:
                _scan_module_expr_namedexprs(stmt.args.kwarg.annotation, protected)
            _scan_module_expr_namedexprs(stmt.returns, protected)
            # Do not descend into function body so benign local variables remain allowed.
        elif isinstance(stmt, ast.ClassDef):
            if stmt.name in protected:
                raise ValueError(f"protected function {stmt.name!r} shadowed by class definition")
            for dec in stmt.decorator_list:
                _scan_module_expr_namedexprs(dec, protected)
            for base in stmt.bases:
                _scan_module_expr_namedexprs(base, protected)
            for kw in stmt.keywords:
                _scan_module_expr_namedexprs(kw.value, protected)
            # Do not descend into class body (class attributes do not rebind module globals).
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                for name in _extract_target_names(tgt):
                    if name in protected:
                        raise ValueError(f"protected function {name!r} rebound via assignment")
            _scan_module_expr_namedexprs(stmt.value, protected)
        elif isinstance(stmt, ast.AnnAssign):
            for name in _extract_target_names(stmt.target):
                if name in protected:
                    raise ValueError(f"protected function {name!r} rebound via annotated assignment")
            _scan_module_expr_namedexprs(stmt.annotation, protected)
            _scan_module_expr_namedexprs(stmt.value, protected)
        elif isinstance(stmt, ast.AugAssign):
            for name in _extract_target_names(stmt.target):
                if name in protected:
                    raise ValueError(f"protected function {name!r} mutated via augmented assignment")
            _scan_module_expr_namedexprs(stmt.value, protected)
        elif isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                for name in _extract_target_names(tgt):
                    if name in protected:
                        raise ValueError(f"protected function {name!r} deleted")
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname if alias.asname else alias.name.split(".", 1)[0]
                if bound in protected:
                    raise ValueError(f"protected function {bound!r} shadowed by import")
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                bound = alias.asname if alias.asname else alias.name
                if bound in protected:
                    raise ValueError(f"protected function {bound!r} shadowed by import-from")
        elif isinstance(stmt, ast.If):
            _scan_module_expr_namedexprs(stmt.test, protected)
            _scan_module_scope_stmts(stmt.body, protected, canonical_ids)
            _scan_module_scope_stmts(stmt.orelse, protected, canonical_ids)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            for name in _extract_target_names(stmt.target):
                if name in protected:
                    raise ValueError(f"protected function {name!r} rebound via loop target")
            _scan_module_expr_namedexprs(stmt.iter, protected)
            _scan_module_scope_stmts(stmt.body, protected, canonical_ids)
            _scan_module_scope_stmts(stmt.orelse, protected, canonical_ids)
        elif isinstance(stmt, ast.While):
            _scan_module_expr_namedexprs(stmt.test, protected)
            _scan_module_scope_stmts(stmt.body, protected, canonical_ids)
            _scan_module_scope_stmts(stmt.orelse, protected, canonical_ids)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _scan_module_expr_namedexprs(item.context_expr, protected)
                if item.optional_vars is not None:
                    for name in _extract_target_names(item.optional_vars):
                        if name in protected:
                            raise ValueError(f"protected function {name!r} rebound via with-as")
            _scan_module_scope_stmts(stmt.body, protected, canonical_ids)
        elif isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            _scan_module_scope_stmts(stmt.body, protected, canonical_ids)
            for handler in stmt.handlers:
                if handler.name in protected:
                    raise ValueError(f"protected function {handler.name!r} rebound via except-as")
                _scan_module_expr_namedexprs(handler.type, protected)
                _scan_module_scope_stmts(handler.body, protected, canonical_ids)
            _scan_module_scope_stmts(stmt.orelse, protected, canonical_ids)
            _scan_module_scope_stmts(stmt.finalbody, protected, canonical_ids)
        elif isinstance(stmt, ast.Match):
            _scan_module_expr_namedexprs(stmt.subject, protected)
            for case in stmt.cases:
                for name in _extract_pattern_names(case.pattern):
                    if name in protected:
                        raise ValueError(f"protected function {name!r} rebound via match pattern")
                _scan_module_expr_namedexprs(case.guard, protected)
                _scan_module_scope_stmts(case.body, protected, canonical_ids)
        else:
            for child in ast.iter_child_nodes(stmt):
                _scan_module_expr_namedexprs(child, protected)


def check_protected_functions_unchanged(
    original_source: str,
    candidate_source: str,
    protected_functions: Sequence[str],
) -> None:
    """Raise ValueError if candidate_source alters, drops, shadows, or mutates any protected function."""
    if isinstance(protected_functions, (str, bytes, bytearray)):
        raise TypeError("protected_functions must be a sequence of function names, not str or bytes")
    names = list(protected_functions)
    for fn_name in names:
        if not isinstance(fn_name, str) or not fn_name:
            raise TypeError(f"protected function name must be a non-empty str, got {fn_name!r}")

    try:
        cand_tree = ast.parse(candidate_source)
    except SyntaxError as exc:
        raise ValueError(f"candidate syntax error: {exc}") from exc
    if not names:
        return

    orig_tree = ast.parse(original_source)
    orig_funcs: dict[str, str] = {}
    for node in orig_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            orig_funcs[node.name] = ast.dump(node, include_attributes=False)

    protected = set(names)
    cand_top_matches: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {n: [] for n in protected}
    for node in cand_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in protected:
            cand_top_matches[node.name].append(node)

    canonical_ids: set[int] = set()
    for fn_name in names:
        if fn_name not in orig_funcs:
            raise ValueError(f"protected function {fn_name!r} missing from original_source")
        matches = cand_top_matches[fn_name]
        if len(matches) == 0:
            raise ValueError(f"protected function {fn_name!r} missing from candidate_source")
        if len(matches) > 1:
            raise ValueError(f"protected function {fn_name!r} defined {len(matches)} times at top level")
        node = matches[0]
        if ast.dump(node, include_attributes=False) != orig_funcs[fn_name]:
            raise ValueError(f"protected function {fn_name!r} was modified")
        canonical_ids.add(id(node))

    _scan_module_scope_stmts(cand_tree.body, protected, canonical_ids)

    for node in ast.walk(cand_tree):
        if isinstance(node, ast.Global):
            for gname in node.names:
                if gname in protected:
                    raise ValueError(f"global statement references protected function {gname!r}")
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in protected
                and node.attr in _PROTECTED_MUTABLE_ATTRS
            ):
                raise ValueError(f"attribute write/delete on protected function {node.value.id}.{node.attr}")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "globals"
                and not node.value.args
                and not node.value.keywords
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and node.slice.value in protected
            ):
                raise ValueError(f"globals()[{node.slice.value!r}] write/delete targets protected function")
            if (
                isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in protected
                and node.value.attr == "__globals__"
            ):
                raise ValueError(f"subscript write/delete on protected function {node.value.value.id}.__globals__")


def verify_holdout_reservation(
    reservation_or_path: str | Path | Mapping[str, Any],
    *,
    lockfile_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a sealed metadata-only holdout reservation manifest (strictly fail-closed)."""
    if isinstance(reservation_or_path, (str, Path)):
        raw_text = Path(reservation_or_path).read_text(encoding="utf-8")
        data = json.loads(raw_text)
    else:
        data = dict(reservation_or_path)

    if not isinstance(data, Mapping):
        raise ValueError("holdout reservation must be a JSON object")
    _check_no_personal_paths(data, where="holdout_reservation")

    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported reservation schema_version: {data.get('schema_version')!r}")
    if data.get("sealed") is not True:
        raise ValueError("holdout reservation must be sealed=true")
    if data.get("outcomes_revealed") is not False:
        raise ValueError("holdout reservation must have outcomes_revealed=false")
    if data.get("defaults_selected") is not False or data.get("selected_default") is not None:
        raise ValueError("holdout reservation must not select defaults")

    def _check_forbidden_keys(node: Any, where: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                if str(k).lower() in _FORBIDDEN_RESERVATION_KEYS:
                    raise ValueError(f"forbidden outcome/answer key {k!r} at {where}")
                _check_forbidden_keys(v, f"{where}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _check_forbidden_keys(item, f"{where}[{i}]")

    _check_forbidden_keys(data, "holdout_reservation")

    expected_res_sha = data.get("reservation_sha256")
    if not isinstance(expected_res_sha, str) or not _HEX64_RE.fullmatch(expected_res_sha):
        raise ValueError("missing or invalid reservation_sha256")
    actual_res_sha = _sha256_bytes(_canonical_json_bytes({k: v for k, v in data.items() if k != "reservation_sha256"}))
    if actual_res_sha != expected_res_sha:
        raise ValueError(f"reservation_sha256 mismatch: expected {expected_res_sha}, got {actual_res_sha}")

    min_cases = data.get("min_cases_per_subtask_split", 2)
    if not isinstance(min_cases, int) or isinstance(min_cases, bool) or min_cases < 2:
        raise ValueError("min_cases_per_subtask_split must be >= 2")
    min_families = data.get("min_families_per_subtask_split", 2)
    if not isinstance(min_families, int) or isinstance(min_families, bool) or min_families < 1:
        raise ValueError("min_families_per_subtask_split must be >= 1")

    lock_datasets: Mapping[str, Any] | None = None
    if lockfile_path is not None:
        lock_doc = json.loads(Path(lockfile_path).read_text(encoding="utf-8"))
        lock_datasets = lock_doc.get("datasets", {})

    subtasks = data.get("subtasks")
    if not isinstance(subtasks, Mapping) or not subtasks:
        raise ValueError("holdout reservation must define non-empty subtasks")

    seen_case_ids: set[str] = set()
    seen_artifacts: set[tuple[str, str, str]] = set()
    family_to_split: dict[str, str] = {}
    repo_to_split: dict[str, str] = {}
    total_cases = 0

    for subtask, splits in subtasks.items():
        if not isinstance(splits, Mapping) or set(splits.keys()) != {"fit", "select", "confirm"}:
            raise ValueError(f"subtask {subtask!r} must define exact splits fit, select, confirm")
        for split in ("fit", "select", "confirm"):
            cases = splits[split]
            if not isinstance(cases, list) or len(cases) < min_cases:
                raise ValueError(f"{subtask}.{split} requires at least {min_cases} distinct valid cases")
            split_families: set[str] = set()
            for idx, case in enumerate(cases):
                ctx = f"{subtask}.{split}[{idx}]"
                if not isinstance(case, Mapping):
                    raise ValueError(f"{ctx} must be an object")
                for req in ("case_id", "source_family", "repo_id", "license", "revision", "artifact_path", "artifact_digest_kind", "artifact_digest", "case_sha256"):
                    val = case.get(req)
                    if not isinstance(val, str) or not val.strip():
                        raise ValueError(f"{ctx} missing required field {req!r}")
                art_size = case.get("artifact_size")
                if not isinstance(art_size, int) or isinstance(art_size, bool) or art_size <= 0:
                    raise ValueError(f"{ctx} artifact_size must be a positive int")
                if case.get("gated") is not False:
                    raise ValueError(f"{ctx} must have gated=false")
                if not _HEX40_RE.fullmatch(case["revision"]):
                    raise ValueError(f"{ctx} revision must be a 40-char lowercase hex SHA")
                if case["artifact_digest_kind"] == "sha256":
                    if not _HEX64_RE.fullmatch(case["artifact_digest"]) or case.get("artifact_sha256") != case["artifact_digest"]:
                        raise ValueError(f"{ctx} invalid artifact_sha256")
                elif case["artifact_digest_kind"] == "git_blob_sha1":
                    if not _HEX40_RE.fullmatch(case["artifact_digest"]) or case.get("artifact_blob_id") != case["artifact_digest"]:
                        raise ValueError(f"{ctx} invalid artifact_blob_id")
                else:
                    raise ValueError(f"{ctx} unsupported artifact_digest_kind {case['artifact_digest_kind']!r}")
                if os.path.isabs(case["artifact_path"]) or ".." in case["artifact_path"].split("/"):
                    raise ValueError(f"{ctx} artifact_path must be relative and normalized")
                if case.get("lineage") == SYNTHETIC_LINEAGE or case.get("blind_confirmation_eligible") is not True:
                    raise ValueError(f"{ctx} cannot place synthetic or non-eligible fixture in holdout reservation")

                cid = case["case_id"]
                if cid in seen_case_ids:
                    raise ValueError(f"duplicate case_id {cid!r}")
                seen_case_ids.add(cid)

                art_key = (case["repo_id"], case["revision"], case["artifact_path"])
                if art_key in seen_artifacts:
                    raise ValueError(f"duplicate artifact reference {art_key!r}")
                seen_artifacts.add(art_key)

                fam = case["source_family"]
                split_families.add(fam)
                prev_fam_split = family_to_split.setdefault(fam, split)
                if prev_fam_split != split:
                    raise ValueError(f"source_family {fam!r} leaks across splits {prev_fam_split!r} and {split!r}")

                repo = case["repo_id"]
                prev_repo_split = repo_to_split.setdefault(repo, split)
                if prev_repo_split != split:
                    raise ValueError(f"repo_id {repo!r} leaks across splits {prev_repo_split!r} and {split!r}")

                pin_payload = {
                    "subtask": subtask,
                    "split": split,
                    "case_id": cid,
                    "source_family": fam,
                    "repo_id": repo,
                    "revision": case["revision"],
                    "artifact_path": case["artifact_path"],
                    "artifact_digest_kind": case["artifact_digest_kind"],
                    "artifact_digest": case["artifact_digest"],
                }
                want_sha = _sha256_bytes(_canonical_json_bytes(pin_payload))
                if case["case_sha256"] != want_sha:
                    raise ValueError(f"{ctx} case_sha256 mismatch: expected {want_sha}, got {case['case_sha256']}")

                if lock_datasets is not None:
                    dkey = case.get("dataset_key")
                    if dkey not in lock_datasets:
                        raise ValueError(f"{ctx} dataset_key {dkey!r} absent from lockfile")
                    lds = lock_datasets[dkey]
                    if lds.get("gated") is not False:
                        raise ValueError(f"{ctx} lockfile dataset {dkey!r} must have gated=false")
                    if lds.get("repo_id") != repo or lds.get("revision") != case["revision"]:
                        raise ValueError(f"{ctx} repo_id/revision disagrees with lockfile")
                    if lds.get("license") != case["license"]:
                        raise ValueError(
                            f"{ctx} license {case['license']!r} disagrees with lockfile {lds.get('license')!r}"
                        )
                    pfiles = lds.get("pinned_files", {})
                    if case["artifact_path"] not in pfiles:
                        raise ValueError(f"{ctx} artifact_path absent from lockfile pinned_files")
                    pf = pfiles[case["artifact_path"]]
                    if pf.get("size") != art_size:
                        raise ValueError(
                            f"{ctx} artifact_size {art_size!r} disagrees with lockfile {pf.get('size')!r}"
                        )
                    lkey = "sha256" if case["artifact_digest_kind"] == "sha256" else "blob_id"
                    if pf.get(lkey) != case["artifact_digest"]:
                        raise ValueError(f"{ctx} artifact digest disagrees with lockfile")
                total_cases += 1
            if len(split_families) < min_families:
                raise ValueError(
                    f"{subtask}.{split} requires at least {min_families} distinct source families, got {len(split_families)}"
                )

    return {
        "status": "ok",
        "reservation_id": data.get("reservation_id"),
        "reservation_sha256": actual_res_sha,
        "subtasks": sorted(subtasks.keys()),
        "total_cases": total_cases,
        "distinct_source_families": len(family_to_split),
        "distinct_repos": len(repo_to_split),
    }


def generate_all(output_dir: str | Path) -> dict[str, Any]:
    """Generate all `regression_v1` fixtures and write `manifest.json` deterministically."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ledger_pdf, ledger_md, ledger_info = _generate_ledger_16p()
    notes_pdf, notes_md, notes_info = _generate_field_notes_16p()
    coding_doc = _generate_coding_protected_patch()
    reservation_doc = _generate_holdout_reservation()

    for pdf_bytes, info in ((ledger_pdf, ledger_info), (notes_pdf, notes_info)):
        rendered = _inspect_pdf_with_pypdfium2(pdf_bytes, scale=RENDER_SCALE)
        if len(rendered) != len(info["pages"]):
            raise RuntimeError(f"Page count mismatch for {info['pdf']}")
        for pmeta, rpage in zip(info["pages"], rendered):
            pmeta["text_token_count"] = rpage["text_token_count"]
            pmeta["text_multiset_sha256"] = rpage["text_multiset_sha256"]
            pmeta["raster_sha256"] = rpage["raster_sha256"]
            pmeta["raster_shape"] = rpage["raster_shape"]

    coding_bytes = (json.dumps(coding_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    reservation_bytes = (json.dumps(reservation_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    ledger_md_bytes = ledger_md.encode("utf-8")
    notes_md_bytes = notes_md.encode("utf-8")

    file_payloads: dict[str, bytes] = {
        "coding_protected_patch.json": coding_bytes,
        "field_notes_16p.md": notes_md_bytes,
        "field_notes_16p.pdf": notes_pdf,
        "holdout_reservation.json": reservation_bytes,
        "ledger_16p.md": ledger_md_bytes,
        "ledger_16p.pdf": ledger_pdf,
    }
    files_manifest: dict[str, dict[str, Any]] = {}
    for name in sorted(file_payloads):
        raw = file_payloads[name]
        (out / name).write_bytes(raw)
        files_manifest[name] = {"sha256": _sha256_bytes(raw), "size": len(raw)}

    coding_summary = {
        "file": "coding_protected_patch.json",
        "vector_count": len(coding_doc["vectors"]),
        "task_kinds": {
            kind: sum(1 for v in coding_doc["vectors"] if v["task_kind"] == kind)
            for kind in sorted({v["task_kind"] for v in coding_doc["vectors"]})
        },
        "vectors": [
            {
                "id": v["id"],
                "task_kind": v["task_kind"],
                "sha256": v["sha256"],
                "protected_functions": list(v["protected_functions"]),
                "mandatory_negative_controls": sorted(v["negative_controls"].keys()),
            }
            for v in coding_doc["vectors"]
        ],
    }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "fixture_id": "regression_v1",
        "ticket": "fs-vqua",
        "blind_confirmation_eligible": False,
        "lineage": SYNTHETIC_LINEAGE,
        "warning": "Synthetic shared-generator regression fixtures only. Cannot certify blind real-world source transfer or qualify a model.",
        "provenance": {
            "generator": "generate_fixtures.py",
            "deterministic": True,
            "contains_personal_paths": False,
        },
        "pdf_renderer": {
            "library": "pypdfium2",
            "version": importlib.metadata.version("pypdfium2"),
            "render_scale": RENDER_SCALE,
        },
        "files": files_manifest,
        "documents": {
            "ledger_16p": ledger_info,
            "field_notes_16p": notes_info,
        },
        "coding": coding_summary,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    (out / "manifest.json").write_bytes(manifest_bytes)
    return manifest


def verify_regression_fixtures(
    fixture_dir: str | Path,
    *,
    lockfile_path: str | Path | None = None,
) -> dict[str, Any]:
    """Strictly verify all `regression_v1` files, per-page pypdfium2 hashes, order, provenance, and reservation."""
    root = Path(fixture_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("missing manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest.json must be a JSON object")
    _check_no_personal_paths(manifest, where="manifest")

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {manifest.get('schema_version')!r}")
    if manifest.get("blind_confirmation_eligible") is not False:
        raise ValueError("synthetic regression fixture must have blind_confirmation_eligible=false")
    if manifest.get("lineage") != SYNTHETIC_LINEAGE:
        raise ValueError(f"unexpected synthetic fixture lineage: {manifest.get('lineage')!r}")
    prov = manifest.get("provenance")
    if (
        not isinstance(prov, Mapping)
        or prov.get("generator") != "generate_fixtures.py"
        or prov.get("deterministic") is not True
        or prov.get("contains_personal_paths") is not False
    ):
        raise ValueError("invalid or incomplete fixture provenance")

    files_map = manifest.get("files")
    expected_files = {
        "coding_protected_patch.json",
        "field_notes_16p.md",
        "field_notes_16p.pdf",
        "holdout_reservation.json",
        "ledger_16p.md",
        "ledger_16p.pdf",
    }
    if not isinstance(files_map, Mapping) or set(files_map.keys()) != expected_files:
        raise ValueError(f"manifest files must match {sorted(expected_files)}")
    for fname in sorted(expected_files):
        fpath = root / fname
        if not fpath.is_file():
            raise ValueError(f"missing fixture file {fname!r}")
        raw = fpath.read_bytes()
        spec = files_map[fname]
        if not isinstance(spec, Mapping) or spec.get("size") != len(raw) or spec.get("sha256") != _sha256_bytes(raw):
            raise ValueError(f"file digest/size mismatch for {fname!r}")

    renderer = manifest.get("pdf_renderer") or {}
    scale = float(renderer.get("render_scale", RENDER_SCALE))

    docs = manifest.get("documents")
    if not isinstance(docs, Mapping) or set(docs.keys()) != {"ledger_16p", "field_notes_16p"}:
        raise ValueError("manifest documents must contain ledger_16p and field_notes_16p")

    for doc_name in ("ledger_16p", "field_notes_16p"):
        dinfo = docs[doc_name]
        if not isinstance(dinfo, Mapping):
            raise ValueError(f"invalid document entry {doc_name!r}")
        if dinfo.get("pdf") != f"{doc_name}.pdf" or dinfo.get("markdown") != f"{doc_name}.md":
            raise ValueError(
                f"{doc_name} must reference {doc_name}.pdf and {doc_name}.md, got {dinfo.get('pdf')!r}/{dinfo.get('markdown')!r}"
            )
        pdf_bytes = (root / str(dinfo["pdf"])).read_bytes()
        if _PDF_FORBIDDEN_META_RE.search(pdf_bytes):
            raise ValueError(f"{doc_name} PDF contains non-deterministic /CreationDate, /ModDate, or /ID metadata")
        md_text = (root / str(dinfo["markdown"])).read_text(encoding="utf-8")
        md_pages = _split_markdown_pages(md_text)
        image_streams = _extract_pdf_image_streams(pdf_bytes)

        pages = dinfo.get("pages")
        if not isinstance(pages, list) or len(pages) != 16 or dinfo.get("page_count") != 16:
            raise ValueError(f"{doc_name} must have exactly 16 pages")
        if dinfo.get("expected_reading_order") != list(range(1, 17)):
            raise ValueError(f"{doc_name} expected_reading_order must be 1..16")

        rendered = _inspect_pdf_with_pypdfium2(pdf_bytes, scale=scale)
        if len(rendered) != 16:
            raise ValueError(f"{doc_name} rendered page count {len(rendered)} != 16")

        seen_raster_shas: set[str] = set()
        seen_text_shas: set[str] = set()
        text_count = 0
        raster_count = 0

        for idx, (pmeta, rpage) in enumerate(zip(pages, rendered), start=1):
            ctx = f"{doc_name}[page {idx}]"
            if pmeta.get("page_index") != idx:
                raise ValueError(f"{ctx} page_index mismatch: {pmeta.get('page_index')!r}")
            kind = pmeta.get("kind")
            if kind == "text":
                text_count += 1
            elif kind == "raster":
                raster_count += 1
            else:
                raise ValueError(f"{ctx} invalid kind {kind!r}")

            if pmeta.get("text_multiset_sha256") != rpage["text_multiset_sha256"]:
                raise ValueError(f"{ctx} text_multiset_sha256 mismatch")
            if pmeta.get("text_token_count") != rpage["text_token_count"]:
                raise ValueError(f"{ctx} text_token_count mismatch")
            if pmeta.get("raster_sha256") != rpage["raster_sha256"]:
                raise ValueError(f"{ctx} raster_sha256 mismatch")
            if pmeta.get("raster_shape") != rpage["raster_shape"]:
                raise ValueError(f"{ctx} raster_shape mismatch")

            if rpage["raster_sha256"] in seen_raster_shas:
                raise ValueError(f"{ctx} duplicate/swapped raster_sha256")
            seen_raster_shas.add(rpage["raster_sha256"])

            if kind == "raster":
                if rpage["text_token_count"] != 0:
                    raise ValueError(f"{ctx} raster page unexpectedly contains extracted text")
                want_img_sha = pmeta.get("embedded_image_sha256")
                if not isinstance(want_img_sha, str) or not _HEX64_RE.fullmatch(want_img_sha):
                    raise ValueError(f"{ctx} missing or invalid embedded_image_sha256")
                if raster_count > len(image_streams):
                    raise ValueError(f"{ctx} missing embedded /Subtype /Image stream in PDF")
                if _sha256_bytes(image_streams[raster_count - 1]) != want_img_sha:
                    raise ValueError(f"{ctx} embedded_image_sha256 mismatch against decompressed PDF stream")
            else:
                if rpage["text_token_count"] <= 0:
                    raise ValueError(f"{ctx} text page has no extracted text")
                if rpage["text_multiset_sha256"] in seen_text_shas:
                    raise ValueError(f"{ctx} duplicate/swapped text_multiset_sha256")
                seen_text_shas.add(rpage["text_multiset_sha256"])

            if idx not in md_pages:
                raise ValueError(f"{ctx} missing Markdown section")
            md_sec = md_pages[idx]
            mandatory = pmeta.get("mandatory_fields")
            if not isinstance(mandatory, list) or not mandatory:
                raise ValueError(f"{ctx} missing mandatory_fields list")
            for field in mandatory:
                if field not in md_sec:
                    raise ValueError(f"{ctx} mandatory field {field!r} missing from Markdown")
                if kind == "text" and field not in rpage["text"]:
                    raise ValueError(f"{ctx} mandatory field {field!r} missing from PDF text")

            order_tokens = pmeta.get("expected_order_tokens") or []
            _check_tokens_in_order(md_sec, order_tokens, context=f"{ctx} markdown")
            if kind == "text":
                _check_tokens_in_order(rpage["text"], order_tokens, context=f"{ctx} pdf")

        if dinfo.get("text_pages") != text_count or dinfo.get("raster_pages") != raster_count:
            raise ValueError(f"{doc_name} text_pages/raster_pages count mismatch")
        if len(image_streams) != raster_count:
            raise ValueError(f"{doc_name} PDF image stream count {len(image_streams)} != raster_pages {raster_count}")

    # Verify exact integer-cent arithmetic totals across all 400 ledger rows and every page subtotal/running total.
    ledger_md = (root / "ledger_16p.md").read_text(encoding="utf-8")
    ledger_md_pages = _split_markdown_pages(ledger_md)
    row_re = re.compile(
        r"^\|\s*(LDG-\d{4})\s*\|\s*\d{4}-\d{2}-\d{2}\s*\|\s*[A-Z]{3}\s*\|\s*[A-Z-]+\s*\|\s*(\d+)\s*\|\s*\$([\d,]+\.\d{2})\s*\|\s*\$([\d,]+\.\d{2})\s*\|$",
        flags=re.MULTILINE,
    )
    row_matches = row_re.findall(ledger_md)
    if len(row_matches) != 400:
        raise ValueError(f"ledger_16p.md row count {len(row_matches)} != 400")
    total_cents = 0
    expected_i = 0
    for pmeta in docs["ledger_16p"]["pages"]:
        pnum = int(pmeta["page_index"])
        sec = ledger_md_pages[pnum]
        sec_rows = row_re.findall(sec)
        if len(sec_rows) != 25:
            raise ValueError(f"ledger_16p.md page {pnum:02d} row count {len(sec_rows)} != 25")
        page_sub = 0
        for rid, qty_s, unit_s, amt_s in sec_rows:
            expected_i += 1
            if rid != f"LDG-{expected_i:04d}":
                raise ValueError(f"ledger_16p.md row ID out of order: expected LDG-{expected_i:04d}, got {rid}")
            qty = int(qty_s)
            unit_c = _parse_cents(unit_s)
            amt_c = _parse_cents(amt_s)
            if qty * unit_c != amt_c:
                raise ValueError(f"ledger_16p.md arithmetic mismatch on {rid}")
            page_sub += amt_c
        total_cents += page_sub
        if pmeta.get("subtotal_cents") != page_sub:
            raise ValueError(f"ledger_16p page {pnum:02d} subtotal_cents mismatch")
        if pmeta.get("running_total_cents") != total_cents:
            raise ValueError(f"ledger_16p page {pnum:02d} running_total_cents mismatch")
        if f"- `PAGE-{pnum:02d}-SUBTOTAL`: {_fmt_cents(page_sub)}" not in sec:
            raise ValueError(f"ledger_16p.md page {pnum:02d} subtotal line mismatch")
        if f"- `RUNNING-TOTAL`: {_fmt_cents(total_cents)}" not in sec:
            raise ValueError(f"ledger_16p.md page {pnum:02d} running-total line mismatch")
    if total_cents != docs["ledger_16p"]["grand_total_cents"]:
        raise ValueError("ledger_16p grand_total_cents mismatch")

    # Verify coding_protected_patch.json vectors, leak hygiene, and AST protection invariants.
    coding_doc = json.loads((root / "coding_protected_patch.json").read_text(encoding="utf-8"))
    _check_no_personal_paths(coding_doc, where="coding_protected_patch")
    if coding_doc.get("blind_confirmation_eligible") is not False or coding_doc.get("lineage") != SYNTHETIC_LINEAGE:
        raise ValueError("coding_protected_patch.json must be marked synthetic_regression_only and not blind-eligible")
    vectors = coding_doc.get("vectors")
    coding_manifest = manifest.get("coding") or {}
    if not isinstance(vectors, list) or len(vectors) != 6 or coding_manifest.get("vector_count") != 6:
        raise ValueError("coding_protected_patch.json must contain exactly 6 vectors")
    m_vecs = {v["id"]: v for v in coding_manifest.get("vectors", [])}
    for vec in vectors:
        if vec.get("blind_confirmation_eligible") is not False:
            raise ValueError(f"coding vector {vec.get('id')!r} cannot be blind_confirmation_eligible")
        want_sha = _sha256_bytes(_canonical_json_bytes({k: v for k, v in vec.items() if k != "sha256"}))
        if vec.get("sha256") != want_sha:
            raise ValueError(f"coding vector {vec.get('id')!r} sha256 mismatch")
        if vec["id"] not in m_vecs or m_vecs[vec["id"]].get("sha256") != want_sha:
            raise ValueError(f"coding vector {vec['id']!r} disagrees with manifest")
        check_protected_functions_unchanged(vec["original_source"], vec["reference_solution"], vec["protected_functions"])

    reservation_summary = verify_holdout_reservation(root / "holdout_reservation.json", lockfile_path=lockfile_path)
    return {
        "status": "ok",
        "fixture_id": manifest["fixture_id"],
        "blind_confirmation_eligible": False,
        "ledger_pages": 16,
        "field_notes_pages": 16,
        "coding_vectors": 6,
        "reservation": reservation_summary,
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    generate_all(here)
    lock_path = here.parents[3] / "configs" / "outcome_benchmarks.lock.json"
    summary = verify_regression_fixtures(here, lockfile_path=lock_path if lock_path.is_file() else None)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
