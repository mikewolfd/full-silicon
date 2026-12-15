"""Core data structures for `fast-ocr`."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

from fast_shared.confidence import (
    DEFAULT_CONFIDENCE_WINDOW,
    DEFAULT_LOW_LOGPROB_THRESHOLD,
    DEFAULT_LOW_MARGIN_THRESHOLD,
    LogprobConfidence,
    _exact_min_sliding_window_mean,
    _min_sliding_window_mean,
    _min_sliding_window_mean_floats,
    _p05_and_low_frac,
    summarize_logprob_confidence,
)

OCRBackend = Literal["apple-vision", "ovis", "auto"]
OutputFormat = Literal["markdown", "raw", "text"]
MarkdownTableMode = Literal["gfm", "html", "hybrid"]
# Default table rendering (fs-i1hm, 2026-12-04): GFM pipe tables, except tables with real colspan/rowspan,
# which stay HTML because GFM cannot express a spanned cell. Paired ABBA vs gfm on the base M5 (152 pages):
# table TEDS +3.1 pp (36 up, 2 down by <= 0.014), no text/order/formula change, wall 0.996x. Generation is
# identical across modes; only rendering and the HTML-only vertical-split retry (never fired) differ.
DEFAULT_TABLE_MODE: MarkdownTableMode = "hybrid"
SpeculativeMode = Literal["auto", "off", "self", "vision+self"]
ZoomRecoverMode = bool | Literal["metadata", "append", "auto", "confidence"]


def normalize_zoom_recover_mode(mode: ZoomRecoverMode | str | None) -> Literal["off", "append", "metadata", "auto"]:
    """Normalize `zoom_recover` (`False`/`True`/`'off'`/`'append'`/`'metadata'`/`'auto'`/`'confidence'`) to canonical literal."""
    if mode is None or isinstance(mode, bool):
        return "append" if mode else "off"
    low = str(mode).strip().lower()
    if low in ("off", "false", "0", "none"):
        return "off"
    if low in ("on", "true", "1", "append"):
        return "append"
    if low == "metadata":
        return "metadata"
    if low in ("auto", "confidence"):
        return "auto"
    raise ValueError(
        f"Unsupported zoom_recover mode {mode!r}; expected False, True, 'off', 'append', 'metadata', or 'auto'"
    )


def coerce_zoom_recover_setting(mode: ZoomRecoverMode | str | None) -> ZoomRecoverMode:
    """Validate and preserve `ZoomRecoverMode` setting semantics (`False`, `True`, `'append'`, `'metadata'`, `'auto'`)."""
    if mode is None or isinstance(mode, bool):
        return bool(mode)
    low = str(mode).strip().lower()
    if low in ("off", "false", "0", "none"):
        return False
    if low in ("on", "true", "1"):
        return True
    if low == "append":
        return "append"
    if low == "metadata":
        return "metadata"
    if low in ("auto", "confidence"):
        return "auto"
    raise ValueError(
        f"Unsupported zoom_recover mode {mode!r}; expected False, True, 'off', 'append', 'metadata', or 'auto'"
    )


@dataclass(frozen=True)
class OCRBox:
    """Normalized top-left image bounding box in `[0.0, 1.0]`."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class OCRLine:
    """Single recognized line of text with confidence and top-left bounding box."""

    text: str
    confidence: float
    box: OCRBox


@dataclass(frozen=True)
class PageAnalysis:
    """Lightweight layout, orientation, ink-crop, and complexity summary derived from Apple Vision."""

    width: int
    height: int
    line_count: int
    char_count: int
    digit_ratio: float
    currency_hits: int
    mean_confidence: float
    low_conf_line_ratio: float
    median_line_height: float
    inferred_rotation_cw: int  # 0, 90, 180, 270
    ink_crop_box_px: tuple[int, int, int, int] | None  # (left, top, right, bottom)
    ink_area_ratio: float
    estimated_columns: int
    table_score: float
    needs_vlm: bool
    escalation_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarkdownValidation:
    """Deterministic structural validation receipt for Markdown/HTML OCR output."""

    valid: bool
    table_count: int
    gfm_table_count: int
    html_table_count: int
    fence_balanced: bool
    math_balanced: bool
    html_tables_balanced: bool
    gfm_tables_rectangular: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class OCRTimings:
    """Stage-by-stage timing and throughput breakdown for one OCR page."""

    preprocess_ms: float = 0.0
    apple_vision_ms: float = 0.0
    vit_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0
    decode_tps: float = 0.0
    prompt_tokens: int = 0
    visual_tokens: int = 0
    generated_tokens: int = 0
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    verify_passes: int = 0
    peak_memory_gb: float = 0.0


@dataclass(frozen=True)
class OCRResult:
    """A page's selected rendering and evidence. Keep document text out of telemetry.

    `raw_text` retains the selected backend's legacy output, which may include
    continuations. `initial_raw_text` preserves the first decode before recovery.
    Extra attempts belong to this page, including crops and discarded retries.
    """

    text: str
    raw_text: str
    backend_used: str
    page_index: int = 0
    output_format: OutputFormat = "markdown"
    table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE
    rotation_applied_cw: int = 0
    cropped_box_px: tuple[int, int, int, int] | None = None
    lines: tuple[OCRLine, ...] = ()
    analysis: PageAnalysis | None = None
    markdown_validation: MarkdownValidation | None = None
    timings: OCRTimings = field(default_factory=OCRTimings)
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)
    initial_raw_text: str | None = None
    attempts: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.initial_raw_text is None:
            object.__setattr__(self, "initial_raw_text", self.raw_text)

    @property
    def incomplete_reason(self) -> str | None:
        """Keep decoder status separate from structural failure of the chosen rendering."""
        if self.finish_reason != "stop":
            return self.finish_reason
        if self.metadata.get("loop_trim"):
            return "loop"
        val = self.markdown_validation
        if self.output_format == "markdown" and val is not None and not (
            val.fence_balanced and val.math_balanced and val.html_tables_balanced and val.gfm_tables_rectangular
        ):
            return "invalid_markdown"
        return None

    @property
    def complete(self) -> bool:
        return self.incomplete_reason is None

    def attempt(self, action: str, *, selected: bool, **details: Any) -> dict[str, Any]:
        """Retain an additional decode without copying timings, logits or image buffers."""
        record = {
            "action": action,
            "selected": selected,
            "page_index": self.page_index,
            "backend_used": self.backend_used,
            "raw_text": self.raw_text,
            "finish_reason": self.finish_reason,
            "complete": self.complete,
            "incomplete_reason": self.incomplete_reason,
            "rotation_applied_cw": self.rotation_applied_cw,
            "cropped_box_px": self.cropped_box_px,
            **details,
        }
        if self.raw_text != self.initial_raw_text:
            record["initial_raw_text"] = self.initial_raw_text
        if self.text != self.raw_text:
            record["text"] = self.text
        if self.attempts:
            record["attempts"] = self.attempts
        for key in ("loop_trim", "zoom_recovery", "table_qa_recovery", "truncation_continuation",
                    "stripped_furniture", "plain_text", "empty_read", "selected_initial_raw_text"):
            if key in self.metadata:
                record[key] = self.metadata[key]
        return record

    def replaced_by(self, retry: OCRResult, action: str) -> OCRResult:
        """Keep the discarded page and any nested attempts when a retry wins."""
        metadata = retry.metadata
        if retry.initial_raw_text != retry.raw_text and not any(
            item["raw_text"] == retry.initial_raw_text for item in retry.attempts
        ):
            # The winning decode may itself have appended a continuation or a zoom crop.
            metadata = {**metadata, "selected_initial_raw_text": retry.initial_raw_text}
        return replace(
            retry,
            initial_raw_text=self.initial_raw_text,
            metadata=metadata,
            attempts=(self.attempt(action, selected=False), *retry.attempts),
        )


__all__ = [
    "DEFAULT_CONFIDENCE_WINDOW",
    "DEFAULT_LOW_LOGPROB_THRESHOLD",
    "DEFAULT_LOW_MARGIN_THRESHOLD",
    "DEFAULT_TABLE_MODE",
    "LogprobConfidence",
    "MarkdownTableMode",
    "MarkdownValidation",
    "OCRBackend",
    "OCRBox",
    "OCRLine",
    "OCRResult",
    "OCRTimings",
    "OutputFormat",
    "PageAnalysis",
    "SpeculativeMode",
    "ZoomRecoverMode",
    "_exact_min_sliding_window_mean",
    "_min_sliding_window_mean",
    "_min_sliding_window_mean_floats",
    "_p05_and_low_frac",
    "coerce_zoom_recover_setting",
    "normalize_zoom_recover_mode",
    "summarize_logprob_confidence",
]
