"""Thin re-export shim delegating structured Markdown synthesis/canonicalization/validation to ``fast_shared.markdown_struct`` (`fs-ahy3` Part A)."""

from __future__ import annotations

from fast_shared.markdown_struct import (
    DEFAULT_TABLE_MODE,
    DynamicTableRowGrammar,
    MarkdownTableMode,
    _HtmlTableParser,
    _band_delimited_two_column_order,
    _canonicalize_gfm_tables_in_lines,
    _ends_with_unescaped_pipe,
    _escape_gfm_cell,
    _extract_table_block,
    _format_gfm_table,
    _group_visual_rows,
    _merge_banner_split_gfm_tables,
    _merge_banner_split_html_tables,
    _peel_margin_three_cell_edge_rows,
    _render_html_table_grid,
    _row_separated_cell_count,
    _sanitize_lines_for_order,
    _split_gfm_row_cells,
    _xy_cut_order,
    build_gfm_table_lock_lark,
    canonicalize_markdown,
    extract_and_strip_bbox_img_tags,
    synthesize_markdown_from_lines,
    validate_markdown as _shared_validate_markdown,
)

from .types import MarkdownValidation


def validate_markdown(text: str, *, allow_html_tables: bool = True) -> MarkdownValidation:
    """Verify structural Markdown validity and return a ``fast_ocr.types.MarkdownValidation`` receipt."""
    return _shared_validate_markdown(
        text,
        allow_html_tables=allow_html_tables,
        validation_cls=MarkdownValidation,
    )


__all__ = [
    "DEFAULT_TABLE_MODE",
    "DynamicTableRowGrammar",
    "MarkdownTableMode",
    "MarkdownValidation",
    "build_gfm_table_lock_lark",
    "canonicalize_markdown",
    "extract_and_strip_bbox_img_tags",
    "synthesize_markdown_from_lines",
    "validate_markdown",
]
