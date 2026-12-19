"""Unified zero-training OCR pipeline (`AutoOCRPipeline` + `FastOCR`) routing native PDF, ANE Apple Vision, and Qwen3.5 VLM."""

from __future__ import annotations

import atexit
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
import inspect
import io
import json
import math
import multiprocessing
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps

from .apple_vision import (
    AppleVisionOCR,
    _NativeVisionRunner,
    analyze_page_from_lines,
    deskew_document_image,
    normalize_deskew_mode,
)
from .conformal_escalation import (
    ConformalEscalationRule,
    ConformalGuaranteeType,
    DEFAULT_CONFORMAL_DELTA,
    DEFAULT_CONFORMAL_GRID_SIZE,
    DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    calibrate_conformal_escalation,
    validate_conformal_delta,
    validate_conformal_grid_size,
    validate_conformal_guarantee_type,
)
from .markdown_struct import (
    _band_delimited_two_column_order,
    _group_visual_rows,
    _peel_margin_three_cell_edge_rows,
    _row_separated_cell_count,
    _sanitize_lines_for_order,
    _xy_cut_order,
    canonicalize_markdown,
    validate_markdown,
)
from .packet_boundaries import detect_pdf_packet_boundaries
from .preprocess import (
    DEFAULT_MAX_PDF_PIXELS,
    PDFiumRenderOwner,
    RenderedPDFPage,
    _is_standalone_page_number_line,
    check_text_hygiene,
    ensure_rgb_white_background,
    extract_native_pdf_text,
    extract_pdf_horizontal_dividers,
    load_image,
    normalize_faded_scan_image,
    render_pdf_pages,
    rotate_image_cw,
    strip_invisible,
    strip_multipage_headers_footers,
    strip_running_headers_footers,
)

_DEFAULT_RENDER_PDF_PAGES = render_pdf_pages
from .region_router import (
    REGION_CROP_MIN_PIXELS,
    PageSegment,
    RegionKind,
    _find_vertical_gutter,
    _is_narrative_prose_line,
    _normalize_escalation_reasons,
    _row_is_formula_like,
    _row_is_table_like,
    analyze_digital_pdf_splice,
    compute_adaptive_upscale_dpi,
    extract_escalation_regions,
    merge_region_markdown,
)
from .table_qa import render_plain_tables
from .types import (
    DEFAULT_TABLE_MODE,
    MarkdownTableMode,
    OCRBackend,
    OCRLine,
    OCRResult,
    OCRTimings,
    OutputFormat,
    PageAnalysis,
    SpeculativeMode,
    ZoomRecoverMode,
    coerce_zoom_recover_setting,
)

_VALID_BACKENDS = frozenset({"apple-vision", "ovis", "auto"})
_VALID_OUTPUT_FORMATS = frozenset({"markdown", "raw", "text"})
_VALID_TABLE_MODES = frozenset({"gfm", "html", "hybrid"})
_VALID_SPECULATIVE_MODES = frozenset({"auto", "off", "self", "vision+self"})
_VALID_LEVELS = frozenset({"accurate", "fast"})

_NONE_SCHEMA_SUFFIX_KEY: str = "__none__"
_DEFAULT_BATCH_SUFFIX_MAX_SLOTS: int = 4
_MAX_BATCH_SUFFIX_SLOTS: int = 8
_DEFAULT_BATCH_SUFFIX_MAX_BYTES_PER_TREE: int = 4 * 1024 * 1024  # 4 MiB hard cap per tree
_DEFAULT_BATCH_SUFFIX_MAX_BYTES_TOTAL: int = 16 * 1024 * 1024  # 16 MiB hard cap across pool


def _validate_tenant_id(tenant_id: Any) -> str:
    """Validate an explicit single-tenant identifier (fail closed on None/empty/whitespace/non-str)."""
    if not isinstance(tenant_id, str):
        raise ValueError(
            f"tenant_id must be a non-empty, non-whitespace str, got {type(tenant_id).__name__}"
        )
    norm = tenant_id.strip()
    if not norm:
        raise ValueError("tenant_id must be a non-empty, non-whitespace str")
    return norm


def _validate_batch_suffix_limits(
    *,
    max_slots: int,
    max_bytes_per_tree: int | None = None,
) -> tuple[int, int | None]:
    """Validate bounded LRU pool limits (`1 <= max_slots <= 8`, positive int `max_bytes_per_tree`)."""
    if isinstance(max_slots, bool) or not isinstance(max_slots, int) or not (1 <= max_slots <= _MAX_BATCH_SUFFIX_SLOTS):
        raise ValueError(
            f"max_slots must be an int in [1, {_MAX_BATCH_SUFFIX_SLOTS}], got {max_slots!r}"
        )
    if max_bytes_per_tree is not None:
        if (
            isinstance(max_bytes_per_tree, bool)
            or not isinstance(max_bytes_per_tree, int)
            or max_bytes_per_tree <= 0
        ):
            raise ValueError(
                f"max_bytes_per_tree must be a positive int, got {max_bytes_per_tree!r}"
            )
    return max_slots, max_bytes_per_tree


def _json_schema_default(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(
        f"Schema value of type {type(obj).__name__} is not canonical JSON-serializable"
    )


def _canonical_schema_sha256(schema: Any) -> str:
    """Return `'__none__'` for `None` or canonical SHA-256 hex digest for JSON/dict/Pydantic schemas."""
    if schema is None:
        return _NONE_SCHEMA_SUFFIX_KEY
    schema_obj: Any
    if isinstance(schema, str):
        if not schema.strip():
            raise ValueError("schema JSON string must be non-empty")
        schema_obj = json.loads(schema)
    elif isinstance(schema, dict):
        schema_obj = schema
    elif isinstance(schema, Mapping):
        schema_obj = dict(schema)
    elif isinstance(schema, type):
        mjs = getattr(schema, "model_json_schema", None)
        if callable(mjs):
            schema_obj = mjs()
        else:
            v1_schema = getattr(schema, "schema", None)
            if callable(v1_schema):
                schema_obj = v1_schema()
            else:
                raise TypeError(
                    f"Schema class {schema.__name__!r} is not JSON-schema serializable"
                )
    else:
        mjs = getattr(schema, "model_json_schema", None)
        if callable(mjs):
            schema_obj = mjs()
        else:
            v1_schema = getattr(schema, "schema", None)
            if callable(v1_schema):
                schema_obj = v1_schema()
            elif isinstance(schema, (bool, int, float, list, tuple)):
                schema_obj = schema
            else:
                raise TypeError(
                    f"Unsupported schema of type {type(schema).__name__}; expected None, Mapping, JSON str, or Pydantic model"
                )
    canonical = json.dumps(
        schema_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=_json_schema_default,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def structured_suffix_cache_key(
    *,
    tenant_id: str,
    schema: Any,
    output_format: str,
    table_mode: str,
    strict_markdown_grammar: bool,
) -> tuple[str, str, str, str, bool]:
    """Build a canonical single-tenant `(tenant_id, schema_sha256, output_format, table_mode, strict_md)` key (`fs-0a77`).

    Pure stdlib (`< 10 us`, zero MLX import). Fails closed with `ValueError`/`TypeError` on
    empty/whitespace/non-`str` `tenant_id` or uncanonicalizable schemas instead of silently colliding.
    """
    norm_tenant = _validate_tenant_id(tenant_id)
    if not isinstance(output_format, str) or not output_format.strip():
        raise ValueError(f"output_format must be a non-empty str, got {output_format!r}")
    if not isinstance(table_mode, str) or not table_mode.strip():
        raise ValueError(f"table_mode must be a non-empty str, got {table_mode!r}")
    if not isinstance(strict_markdown_grammar, bool):
        raise ValueError(
            f"strict_markdown_grammar must be a bool, got {strict_markdown_grammar!r}"
        )
    return (
        norm_tenant,
        _canonical_schema_sha256(schema),
        output_format.strip().lower(),
        table_mode.strip().lower(),
        strict_markdown_grammar,
    )


def order_batch_by_structured_suffix_key(
    *,
    tenant_id: str,
    schemas: Sequence[Any] | None = None,
    output_formats: str | Sequence[str] = "markdown",
    table_modes: str | Sequence[str] = DEFAULT_TABLE_MODE,
    strict_markdown_grammars: bool | Sequence[bool] = False,
) -> tuple[list[int], list[int]]:
    """Stably group single-tenant batch indices by `(schema_sha256, output_format, table_mode, strict_md)`.

    Returns `(order, inverse_order)` where:
      - `grouped = [items[i] for i in order]` places identical structured suffix keys contiguously
        in first-appearance bucket order while preserving exact relative order within each bucket.
      - `restored = [grouped_outputs[pos] for pos in inverse_order]` restores exact original input order.
    """
    norm_tenant = _validate_tenant_id(tenant_id)
    if schemas is not None and isinstance(schemas, (str, bytes, Mapping)):
        raise TypeError("schemas must be a Sequence of per-item schemas, not a single schema object")

    seq_lengths: list[int] = []
    if schemas is not None:
        seq_lengths.append(len(schemas))
    fmt_is_seq = not isinstance(output_formats, str)
    if fmt_is_seq:
        if isinstance(output_formats, bytes):
            raise TypeError("output_formats must be a str or Sequence[str], not bytes")
        seq_lengths.append(len(output_formats))
    tmode_is_seq = not isinstance(table_modes, str)
    if tmode_is_seq:
        if isinstance(table_modes, bytes):
            raise TypeError("table_modes must be a str or Sequence[str], not bytes")
        seq_lengths.append(len(table_modes))
    strict_is_seq = not isinstance(strict_markdown_grammars, bool)
    if strict_is_seq:
        if isinstance(strict_markdown_grammars, (str, bytes)) or not isinstance(strict_markdown_grammars, Sequence):
            raise TypeError("strict_markdown_grammars must be a bool or Sequence[bool]")
        seq_lengths.append(len(strict_markdown_grammars))

    if not seq_lengths:
        raise ValueError(
            "Provide at least one sequence argument (schemas, output_formats, table_modes, or strict_markdown_grammars)"
        )
    n = seq_lengths[0]
    if any(length != n for length in seq_lengths[1:]):
        raise ValueError(f"Mismatched per-item sequence lengths: {seq_lengths}")
    if n == 0:
        return [], []

    buckets: dict[tuple[str, str, str, str, bool], list[int]] = {}
    for idx in range(n):
        sc_i = schemas[idx] if schemas is not None else None
        fmt_i = output_formats[idx] if fmt_is_seq else output_formats  # type: ignore[index]
        tmode_i = table_modes[idx] if tmode_is_seq else table_modes  # type: ignore[index]
        strict_i = strict_markdown_grammars[idx] if strict_is_seq else strict_markdown_grammars  # type: ignore[index]
        key_i = structured_suffix_cache_key(
            tenant_id=norm_tenant,
            schema=sc_i,
            output_format=fmt_i,
            table_mode=tmode_i,
            strict_markdown_grammar=strict_i,
        )
        buckets.setdefault(key_i, []).append(idx)

    order: list[int] = [orig_idx for grp in buckets.values() for orig_idx in grp]
    inverse: list[int] = [0] * n
    for grouped_pos, orig_idx in enumerate(order):
        inverse[orig_idx] = grouped_pos
    return order, inverse

_NATIVE_MIN_CHARS = 80
_NATIVE_OUTLINED_TEXT_MAX_PATHS = 200
_NATIVE_OUTLINED_DENSE_MIN_PATHS = 500
_NATIVE_OUTLINED_DENSE_PATH_PER_CHAR = 4
_NATIVE_MAX_GARBLED_RATIO = 0.02
_NATIVE_SCAN_IMAGE_AREA_RATIO = 0.70

_NATIVE_BULLET_RE = re.compile(r"^(?:[-*•·]|(?:\d{1,3}|[a-zA-Z])[.)])\s+")
_NATIVE_ATX_RE = re.compile(r"^#{1,6}\s+")
_ESCALATION_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_ALLOWED_TWO_COL_NATIVE_REASONS = frozenset({"two_column_layout", "multi_column_table", "tiny_font_scan"})
_ALLOWED_SINGLE_COL_CLEAN_REASONS = frozenset({"two_column_layout", "multi_column_table"})
_ALLOWED_DIGITAL_SPLICE_REASONS = frozenset(
    {"two_column_layout", "multi_column_table", "financial_table", "high_digit_density"}
)
_DOT_LEADER_RE = re.compile(r"\.{4,}|(?:\.\s+){4,}")

from fast_shared.runtime_lessons import LiveMemoryGovernor, WaveMemoryReclaimer
from fast_shared.vlm_escalation import (
    DEFAULT_OCR_MIN_VISION_WORDS as DEFAULT_CONFIDENCE_ESCALATE_MIN_VISION_WORDS,
    DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD as DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
    DEFAULT_QWEN4_FACTORY_SPEC,
    DEFAULT_VLM_OCR_PROMPT as _DEFAULT_QWEN4_OCR_PROMPT,
    compute_ocr_word_disagreement as _compute_vision_ovis_word_disagreement,
    escalate_flagged_vlm_pages,
    execute_vlm_escalation_wave,
    should_escalate_ocr_result,
)


def _filter_accepted_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Return only keyword arguments accepted by `fn`, preserving all if `**kwargs` is present."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in candidates.items() if v is not None}

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


_STDLIB_PROCESS_POOL_EXECUTOR = ProcessPoolExecutor
_DEFAULT_PROCESS_POOL_EXECUTOR = ProcessPoolExecutor
_VISION_POOL_LOCK = threading.Lock()
_VISION_POOL: ProcessPoolExecutor | None = None
_VISION_POOL_WORKERS: int = 0
_VISION_SHM_SLOTS: list[shared_memory.SharedMemory | None] = []
_VISION_SHM_SLOTS_IN_USE: bool = False
_VISION_SHM_STALE_NAMES: dict[str, int] = {}
_VISION_SHM_BYTES_INLINE_LIMIT = 4 * 1024 * 1024
_WORKER_OCR_CACHE: dict[tuple[str, int, bool, tuple[str, ...], bool, int], AppleVisionOCR] = {}
_WORKER_SHM_CACHE: dict[str, shared_memory.SharedMemory] = {}
_WORKER_SHM_CACHE_MAX = 16


def _destroy_shm(shm: shared_memory.SharedMemory | None) -> None:
    if shm is None:
        return
    try:
        shm.close()
    except Exception:
        pass
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


def _destroy_shm_slots(slots: list[shared_memory.SharedMemory | None]) -> None:
    for idx, shm in enumerate(slots):
        if shm is not None:
            slots[idx] = None
            _destroy_shm(shm)


def _close_worker_shm_cache() -> None:
    for name in list(_WORKER_SHM_CACHE.keys()):
        shm = _WORKER_SHM_CACHE.pop(name, None)
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


atexit.register(_close_worker_shm_cache)


def _open_worker_shm(name: str) -> shared_memory.SharedMemory:
    shm = _WORKER_SHM_CACHE.get(name)
    if shm is not None:
        return shm
    try:
        shm = shared_memory.SharedMemory(name=name, create=False, track=False)
    except TypeError:
        shm = shared_memory.SharedMemory(name=name, create=False)
    while len(_WORKER_SHM_CACHE) >= _WORKER_SHM_CACHE_MAX:
        old_name = next(iter(_WORKER_SHM_CACHE))
        old_shm = _WORKER_SHM_CACHE.pop(old_name, None)
        if old_shm is not None:
            try:
                old_shm.close()
            except Exception:
                pass
    _WORKER_SHM_CACHE[name] = shm
    return shm


def _close_worker_shm_names(names: Sequence[str]) -> None:
    for name in names:
        shm = _WORKER_SHM_CACHE.pop(name, None)
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


def _shutdown_vision_pool() -> None:
    global _VISION_POOL, _VISION_POOL_WORKERS, _VISION_SHM_SLOTS_IN_USE
    with _VISION_POOL_LOCK:
        proc_pool = _VISION_POOL
        _VISION_POOL = None
        _VISION_POOL_WORKERS = 0
        slots = list(_VISION_SHM_SLOTS)
        _VISION_SHM_SLOTS.clear()
        _VISION_SHM_STALE_NAMES.clear()
        _VISION_SHM_SLOTS_IN_USE = False
    if proc_pool is not None:
        try:
            proc_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    _destroy_shm_slots(slots)


atexit.register(_shutdown_vision_pool)


def _spawn_process_pool(pool_cls: Any, max_workers: int) -> Any:
    """Create a fork-safe `spawn` `ProcessPoolExecutor` for stdlib pools (`AGENTS.md` Invariant #3)."""
    if pool_cls is _STDLIB_PROCESS_POOL_EXECUTOR:
        return pool_cls(max_workers=max_workers, mp_context=multiprocessing.get_context("spawn"))
    return pool_cls(max_workers=max_workers)


def _get_or_create_vision_pool(max_workers: int) -> ProcessPoolExecutor:
    global _VISION_POOL, _VISION_POOL_WORKERS
    req = max(1, int(max_workers))
    with _VISION_POOL_LOCK:
        pool = _VISION_POOL
        if (
            pool is not None
            and _VISION_POOL_WORKERS >= req
            and not bool(getattr(pool, "_broken", False))
            and not bool(getattr(pool, "_shutdown_thread", False))
        ):
            return pool
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        pool = _spawn_process_pool(_DEFAULT_PROCESS_POOL_EXECUTOR, req)
        _VISION_POOL = pool
        _VISION_POOL_WORKERS = req
        return pool


def _ensure_shm_slot(
    slots: list[shared_memory.SharedMemory | None],
    slot_idx: int,
    min_size: int,
    stale_names: dict[str, int],
    n_workers: int,
) -> shared_memory.SharedMemory:
    needed = max(int(min_size), 1_048_576)
    cur = slots[slot_idx]
    if cur is not None and cur.size >= needed:
        return cur
    if cur is not None:
        stale_names[cur.name] = max(2, int(n_workers) * 2)
        slots[slot_idx] = None
        _destroy_shm(cur)
    shm = shared_memory.SharedMemory(create=True, size=needed)
    slots[slot_idx] = shm
    return shm


def _write_source_to_shm_slot(
    src: Any,
    slots: list[shared_memory.SharedMemory | None],
    slot_idx: int,
    stale_names: dict[str, int],
    n_workers: int,
) -> tuple[Any, bool]:
    """Serialize one source into a bounded `SharedMemory` slot (or tiny inline descriptor)."""
    if isinstance(src, (str, Path)):
        return ("path", str(Path(src).expanduser())), False
    if isinstance(src, (bytes, bytearray, memoryview)):
        nbytes = len(src)
        if nbytes <= _VISION_SHM_BYTES_INLINE_LIMIT:
            return ("bytes", bytes(src)), False
        shm = _ensure_shm_slot(slots, slot_idx, nbytes, stale_names, n_workers)
        mv = shm.buf[:nbytes]
        try:
            mv[:] = src
        finally:
            mv.release()
            del mv
        return ("shm_bytes", shm.name, nbytes), True
    if isinstance(src, np.ndarray):
        arr = np.asarray(src)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        nbytes = h * w * 3
        shm = _ensure_shm_slot(slots, slot_idx, nbytes, stale_names, n_workers)
        dst = np.ndarray((h, w, 3), dtype=np.uint8, buffer=shm.buf)
        try:
            np.copyto(dst, arr)
        finally:
            del dst
        return ("shm_rgb", shm.name, nbytes, w, h), True
    if isinstance(src, Image.Image):
        exif_orient = 1
        try:
            exif_orient = int(src.getexif().get(274, 1) or 1)
        except Exception:
            exif_orient = 1
        transposed = ImageOps.exif_transpose(src) if exif_orient != 1 else src
        rgb_im = ensure_rgb_white_background(transposed)
        try:
            w, h = int(rgb_im.width), int(rgb_im.height)
            nbytes = w * h * 3
            shm = _ensure_shm_slot(slots, slot_idx, nbytes, stale_names, n_workers)
            raw_rgb = rgb_im.tobytes()
            mv = shm.buf[:nbytes]
            try:
                mv[:] = raw_rgb
            finally:
                mv.release()
                del mv, raw_rgb
            return ("shm_rgb", shm.name, nbytes, w, h), True
        finally:
            if rgb_im is not transposed:
                rgb_im.close()
            if transposed is not src:
                transposed.close()
    raise TypeError(f"Unsupported Vision source type: {type(src).__name__}")


def _get_worker_ocr(
    level: str,
    bands: int,
    language_correction: bool,
    languages: tuple[str, ...],
    auto_orient: bool,
    min_long_edge: int,
) -> AppleVisionOCR:
    key = (str(level), int(bands), bool(language_correction), tuple(languages), bool(auto_orient), int(min_long_edge))
    ocr = _WORKER_OCR_CACHE.get(key)
    if ocr is None:
        ocr = AppleVisionOCR(
            level=level,
            bands=bands,
            language_correction=language_correction,
            languages=languages,
            auto_orient=auto_orient,
            min_long_edge=min_long_edge,
        )
        _WORKER_OCR_CACHE[key] = ocr
    return ocr


def _decode_bytes_to_rgb_white(raw_bytes: bytes) -> Image.Image:
    """Decode encoded image bytes with EXIF orientation and white-background transparency compositing."""
    with io.BytesIO(raw_bytes) as bio, Image.open(bio) as opened:
        transposed = ImageOps.exif_transpose(opened)
        rgb = ensure_rgb_white_background(transposed)
        out = rgb.copy() if rgb is opened else rgb
        if transposed is not opened and transposed is not rgb:
            transposed.close()
        return out


def _open_bytes_for_vision(
    ocr: AppleVisionOCR,
    raw_bytes: bytes,
    *,
    page_index: int,
    output_format: OutputFormat,
) -> OCRResult:
    with io.BytesIO(raw_bytes) as bio, Image.open(bio) as opened:
        transposed = ImageOps.exif_transpose(opened)
        pil_im = ensure_rgb_white_background(transposed)
        try:
            return ocr.recognize_image(pil_im, page_index=int(page_index), output_format=output_format)
        finally:
            if pil_im is not transposed:
                pil_im.close()
            if transposed is not opened:
                transposed.close()


def _recognize_vision_shm_item(
    args: tuple[str, int, bool, tuple[str, ...], bool, int, OutputFormat, int, Any, tuple[str, ...]],
) -> OCRResult:
    """Top-level picklable worker reading one page from `SharedMemory` with zero RGB pickling."""
    (
        level,
        bands,
        language_correction,
        languages,
        auto_orient,
        min_long_edge,
        output_format,
        page_idx,
        item,
        stale_names,
    ) = args
    if stale_names:
        _close_worker_shm_names(stale_names)
    ocr = _get_worker_ocr(level, bands, language_correction, languages, auto_orient, min_long_edge)
    kind = item[0]
    if kind == "shm_rgb":
        _, shm_name, nbytes, w, h = item
        shm = _open_worker_shm(shm_name)
        mv = shm.buf[: int(nbytes)]
        try:
            return ocr.recognize_rgb_buffer(mv, int(w), int(h), page_index=int(page_idx), output_format=output_format)
        finally:
            mv.release()
            del mv
    if kind == "shm_bytes":
        _, shm_name, nbytes = item
        shm = _open_worker_shm(shm_name)
        mv = shm.buf[: int(nbytes)]
        try:
            raw = bytes(mv)
        finally:
            mv.release()
            del mv
        return _open_bytes_for_vision(ocr, raw, page_index=int(page_idx), output_format=output_format)
    if kind == "bytes":
        _, raw = item
        return _open_bytes_for_vision(ocr, raw, page_index=int(page_idx), output_format=output_format)
    if kind == "path":
        _, path_str = item
        return ocr.recognize_image(path_str, page_index=int(page_idx), output_format=output_format)
    raise ValueError(f"Unsupported shared-memory Vision item kind: {kind!r}")


def _run_vision_batch_shm(
    pool: Any,
    vision: AppleVisionOCR,
    sources: Sequence[Any],
    page_indices: Sequence[int],
    *,
    output_format: OutputFormat,
    n_workers: int,
    persistent_slots: bool = True,
) -> list[OCRResult]:
    """Stream sources through `n_workers` bounded `SharedMemory` slots using `FIRST_COMPLETED`."""
    global _VISION_SHM_SLOTS_IN_USE
    use_global_slots = False
    if persistent_slots:
        with _VISION_POOL_LOCK:
            if not _VISION_SHM_SLOTS_IN_USE:
                _VISION_SHM_SLOTS_IN_USE = True
                use_global_slots = True
                while len(_VISION_SHM_SLOTS) < n_workers:
                    _VISION_SHM_SLOTS.append(None)
                slots = _VISION_SHM_SLOTS
                stale_names = _VISION_SHM_STALE_NAMES
            else:
                slots = [None] * n_workers
                stale_names = {}
    else:
        slots = [None] * n_workers
        stale_names = {}

    cfg = (
        str(vision.level),
        int(vision.bands),
        bool(vision.language_correction),
        tuple(vision.languages),
        bool(vision.auto_orient),
        int(vision.min_long_edge),
        output_format,
    )
    n_total = len(sources)
    ordered: list[OCRResult | None] = [None] * n_total
    free_slots = list(range(n_workers))
    in_flight: dict[Future[OCRResult], tuple[int, int | None]] = {}
    next_pos = 0

    try:
        while next_pos < n_total or in_flight:
            while next_pos < n_total and len(in_flight) < n_workers:
                slot_idx = free_slots.pop(0)
                item_desc, used_slot = _write_source_to_shm_slot(
                    sources[next_pos],
                    slots,
                    slot_idx,
                    stale_names,
                    n_workers,
                )
                if not used_slot:
                    free_slots.append(slot_idx)
                    bound_slot: int | None = None
                else:
                    bound_slot = slot_idx

                stale_tuple: tuple[str, ...] = ()
                if stale_names:
                    stale_tuple = tuple(stale_names.keys())
                    for sname in stale_tuple:
                        rem = stale_names[sname] - 1
                        if rem <= 0:
                            stale_names.pop(sname, None)
                        else:
                            stale_names[sname] = rem

                task = (*cfg, int(page_indices[next_pos]), item_desc, stale_tuple)
                fut = pool.submit(_recognize_vision_shm_item, task)
                in_flight[fut] = (next_pos, bound_slot)
                next_pos += 1

            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                orig_pos, bound_slot = in_flight.pop(fut)
                ordered[orig_pos] = fut.result()
                if bound_slot is not None:
                    free_slots.append(bound_slot)
    except BaseException:
        for fut in in_flight:
            fut.cancel()
        if in_flight:
            try:
                wait(in_flight.keys(), timeout=5.0)
            except Exception:
                pass
        _destroy_shm_slots(slots)
        if use_global_slots:
            with _VISION_POOL_LOCK:
                _VISION_SHM_SLOTS.clear()
                _VISION_SHM_STALE_NAMES.clear()
        raise
    finally:
        if use_global_slots:
            with _VISION_POOL_LOCK:
                _VISION_SHM_SLOTS_IN_USE = False
        else:
            _destroy_shm_slots(slots)

    return [r for r in ordered if r is not None]


def _estimate_source_pixels(src: Any) -> int:
    """Cheaply estimate pixel count (`W * H`) for parallel ANE triage routing."""
    if isinstance(src, Image.Image):
        return int(src.width) * int(src.height)
    if isinstance(src, np.ndarray):
        return (int(src.shape[0]) * int(src.shape[1])) if src.ndim >= 2 else 0
    if isinstance(src, (bytes, bytearray, memoryview)):
        try:
            with io.BytesIO(bytes(src)) as bio, Image.open(bio) as im:
                return int(im.width) * int(im.height)
        except Exception:
            return 0
    if isinstance(src, (str, Path)):
        try:
            with Image.open(Path(src).expanduser()) as im:
                return int(im.width) * int(im.height)
        except Exception:
            return 0
    return 0


def _recognize_vision_worker_chunk(
    args: tuple[str, int, bool, tuple[str, ...], bool, int, OutputFormat, list[tuple[int, Any]]],
) -> list[OCRResult]:
    """Top-level picklable worker running full `AppleVisionOCR.recognize_image` (no MLX import)."""
    level, bands, language_correction, languages, auto_orient, min_long_edge, output_format, chunk = args
    key = (str(level), int(bands), bool(language_correction), tuple(languages), bool(auto_orient), int(min_long_edge))
    ocr = _WORKER_OCR_CACHE.get(key)
    if ocr is None:
        ocr = AppleVisionOCR(
            level=level,
            bands=bands,
            language_correction=language_correction,
            languages=languages,
            auto_orient=auto_orient,
            min_long_edge=min_long_edge,
        )
        _WORKER_OCR_CACHE[key] = ocr
    results: list[OCRResult] = []
    for page_idx, item in chunk:
        if isinstance(item, tuple) and len(item) == 4 and item[0] == "rgb":
            _, raw_rgb, w, h = item
            pil_im = Image.frombytes("RGB", (int(w), int(h)), raw_rgb)
            try:
                results.append(ocr.recognize_image(pil_im, page_index=page_idx, output_format=output_format))
            finally:
                pil_im.close()
        elif isinstance(item, (bytes, bytearray, memoryview)):
            results.append(_open_bytes_for_vision(ocr, bytes(item), page_index=page_idx, output_format=output_format))
        else:
            results.append(ocr.recognize_image(item, page_index=page_idx, output_format=output_format))
    return results


def _default_vision_workers() -> int:
    """Cap ANE multiprocessing workers to `2` on <=28 GB Macs and `4` on >=36 GB hosts."""
    try:
        from fast_shared.hw_check import probe_host_hardware

        mem_gb = float(probe_host_hardware().get("mem_gb") or 24.0)
        return 2 if mem_gb <= 28.0 else 4
    except Exception:
        return 2


def run_vision_batch_parallel(
    vision: Any,
    sources: Sequence[str | Path | Image.Image | np.ndarray | bytes | bytearray | memoryview],
    page_indices: Sequence[int],
    *,
    output_format: OutputFormat,
    workers: int | None = None,
    min_batch: int = 4,
    min_total_pixels: int = 2_000_000,
    ipc_mode: Literal["shm", "pickle"] = "shm",
) -> list[OCRResult] | None:
    """Dispatch `>= min_batch` full-page Apple Vision requests across a reusable `ProcessPoolExecutor` using bounded `SharedMemory` slots, else `None`."""
    if ipc_mode not in ("shm", "pickle"):
        raise ValueError(f"Unsupported vision batch ipc_mode {ipc_mode!r}; expected 'shm' or 'pickle'")
    if len(sources) < min_batch:
        return None
    if not isinstance(vision, AppleVisionOCR):
        return None
    injected_engine = getattr(vision, "_engine", None)
    if injected_engine is not None and not isinstance(injected_engine, _NativeVisionRunner):
        return None
    if sum(_estimate_source_pixels(src) for src in sources) < min_total_pixels:
        return None

    for src in sources:
        if not isinstance(src, (str, Path, bytes, bytearray, memoryview, np.ndarray, Image.Image)):
            return None

    eff_workers = _default_vision_workers() if workers is None else int(workers)
    n_workers = max(1, min(eff_workers, len(sources)))
    if n_workers <= 1:
        return None

    use_legacy_pickle = (
        ipc_mode == "pickle"
        or ProcessPoolExecutor is not _STDLIB_PROCESS_POOL_EXECUTOR
        or _DEFAULT_PROCESS_POOL_EXECUTOR is not _STDLIB_PROCESS_POOL_EXECUTOR
    )

    if not use_legacy_pickle:
        try:
            pool = _get_or_create_vision_pool(n_workers)
            return _run_vision_batch_shm(
                pool,
                vision,
                sources,
                page_indices,
                output_format=output_format,
                n_workers=n_workers,
                persistent_slots=True,
            )
        except (OSError, PermissionError, RuntimeError):
            _shutdown_vision_pool()
            return None

    payloads: list[Any] = []
    for src in sources:
        if isinstance(src, (str, Path)):
            payloads.append(str(Path(src).expanduser()))
        elif isinstance(src, (bytes, bytearray, memoryview)):
            payloads.append(bytes(src))
        elif isinstance(src, np.ndarray):
            pil_im = load_image(src)
            try:
                payloads.append(("rgb", pil_im.tobytes(), int(pil_im.width), int(pil_im.height)))
            finally:
                pil_im.close()
        elif isinstance(src, Image.Image):
            transposed = ImageOps.exif_transpose(src)
            rgb_im = ensure_rgb_white_background(transposed)
            try:
                payloads.append(("rgb", rgb_im.tobytes(), int(rgb_im.width), int(rgb_im.height)))
            finally:
                if rgb_im is not transposed:
                    rgb_im.close()
                if transposed is not src:
                    transposed.close()
        else:
            return None

    indexed = list(zip((int(i) for i in page_indices), payloads))
    chunks = [indexed[w::n_workers] for w in range(n_workers)]
    tasks = [
        (
            str(vision.level),
            int(vision.bands),
            bool(vision.language_correction),
            tuple(vision.languages),
            bool(vision.auto_orient),
            int(vision.min_long_edge),
            output_format,
            chunk,
        )
        for chunk in chunks
        if chunk
    ]
    try:
        if ProcessPoolExecutor is not _DEFAULT_PROCESS_POOL_EXECUTOR:
            with _spawn_process_pool(ProcessPoolExecutor, len(tasks)) as pool:
                chunk_results = list(pool.map(_recognize_vision_worker_chunk, tasks))
        else:
            pool = _get_or_create_vision_pool(len(tasks))
            chunk_results = list(pool.map(_recognize_vision_worker_chunk, tasks))
    except (OSError, PermissionError, RuntimeError):
        _shutdown_vision_pool()
        return None

    ordered: list[OCRResult | None] = [None] * len(payloads)
    for worker_idx, res_list in enumerate(chunk_results):
        for local_i, res in enumerate(res_list):
            orig_pos = worker_idx + local_i * n_workers
            ordered[orig_pos] = res
    return [r for r in ordered if r is not None]


def _is_likely_native_heading(line: str, *, prev_blank: bool, next_blank: bool) -> bool:
    if not line or len(line) > 80 or line[-1] in ".,;":
        return False
    if _NATIVE_BULLET_RE.match(line) or _NATIVE_ATX_RE.match(line):
        return False
    alpha_count = sum(1 for c in line if c.isalpha())
    if alpha_count < 3:
        return False
    is_all_caps = line.isupper() and alpha_count >= 4
    if is_all_caps and (prev_blank or next_blank):
        return True
    if prev_blank and next_blank and len(line) <= 65:
        words = line.split()
        if 1 <= len(words) <= 9:
            return True
    return False


def _format_native_pdf_markdown(
    raw_text: str, *, table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE, retained_edges: Sequence[str] = (),
) -> str:
    """Apply lightweight heading, list, de-hyphenation, and paragraph preservation to native PDF text."""
    text = strip_invisible(raw_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""

    raw_lines = [ln.rstrip() for ln in text.split("\n")]
    blocks: list[list[str]] = []
    para_buf: list[str] = []
    heading_count = 0

    def _flush_para() -> None:
        if not para_buf:
            return
        joined = ""
        for frag in para_buf:
            if joined.endswith("-") and frag and frag[0].islower():
                joined = joined[:-1] + frag
            elif joined:
                joined = joined + " " + frag
            else:
                joined = frag
        blocks.append([joined])
        para_buf.clear()

    n = len(raw_lines)
    for idx, raw_ln in enumerate(raw_lines):
        stripped = " ".join(raw_ln.split())
        if not stripped:
            _flush_para()
            continue

        prev_blank = idx == 0 or not raw_lines[idx - 1].strip()
        next_blank = idx + 1 == n or not raw_lines[idx + 1].strip()

        if raw_ln.strip() in retained_edges:
            _flush_para()
            blocks.append([raw_ln.strip()])
        elif _NATIVE_ATX_RE.match(stripped):
            _flush_para()
            blocks.append([stripped])
            heading_count += 1
        elif _NATIVE_BULLET_RE.match(stripped):
            _flush_para()
            norm_item = re.sub(r"^[•·*]\s+", "- ", stripped)
            blocks.append([norm_item])
        elif _is_standalone_page_number_line(stripped):
            _flush_para()
            blocks.append([stripped])
        elif _is_likely_native_heading(stripped, prev_blank=prev_blank, next_blank=next_blank):
            _flush_para()
            prefix = "#" if heading_count == 0 and not blocks else "##"
            blocks.append([f"{prefix} {stripped}"])
            heading_count += 1
        else:
            para_buf.append(stripped)

    _flush_para()

    out_lines: list[str] = []
    for idx, blk in enumerate(blocks):
        if idx > 0:
            if (
                len(blk) == 1
                and len(blocks[idx - 1]) == 1
                and _NATIVE_BULLET_RE.match(blk[0])
                and _NATIVE_BULLET_RE.match(blocks[idx - 1][0])
            ):
                pass
            else:
                out_lines.append("")
        out_lines.extend(blk)
    return canonicalize_markdown("\n".join(out_lines), table_mode=table_mode)


def _has_multi_column_native_lines(lines: Sequence[OCRLine]) -> bool:
    """Return True when sanitized native lines exhibit a genuine multi-column layout."""
    if len(lines) < 4:
        return False
    heights = [ln.box.height for ln in lines if ln.box.height > 0.0]
    med_h = float(np.median(heights)) if heights else 0.015
    if _band_delimited_two_column_order(lines, med_h) is not None:
        return True
    split_x = _find_vertical_gutter(lines, min_gutter=0.03)
    if split_x is not None:
        left = [ln for ln in lines if ln.box.x1 <= split_x + 0.005]
        right = [ln for ln in lines if ln.box.x0 >= split_x - 0.005]
        if len(left) >= 2 and len(right) >= 2 and len(left) + len(right) == len(lines):
            return True
    return False


def _reconstruct_ordered_native_text(lines: Sequence[OCRLine]) -> str:
    """Join already reading-ordered native lines with blank breaks on column jumps, spanning transitions, and gaps."""
    ordered = list(lines)
    if not ordered:
        return ""
    heights = [ln.box.height for ln in ordered if ln.box.height > 0.0]
    med_h = float(np.median(heights)) if heights else 0.015
    out_lines: list[str] = []
    prev: OCRLine | None = None
    for ln in ordered:
        txt = " ".join(strip_invisible(ln.text).split())
        if not txt:
            continue
        if prev is not None:
            jumped_col = (ln.box.y0 + 0.05 < prev.box.y0) or (
                (prev.box.x1 <= 0.53 and ln.box.x0 >= 0.47)
                or (prev.box.x0 >= 0.47 and ln.box.x1 <= 0.53)
            )
            prev_span = prev.box.x0 < 0.47 and prev.box.x1 > 0.53
            cur_span = ln.box.x0 < 0.47 and ln.box.x1 > 0.53
            gap_y = ln.box.y0 - prev.box.y1
            if jumped_col or prev_span != cur_span or gap_y > max(0.012, med_h * 1.15):
                out_lines.append("")
        out_lines.append(txt)
        prev = ln
    return "\n".join(out_lines)


def _is_clean_two_column_native_prose(
    page: RenderedPDFPage,
    native_pa: PageAnalysis | None,
    *,
    native_reasons: frozenset[str] | None = None,
) -> bool:
    """Return True iff a born-digital page is clean 2-column narrative prose safe for Tier-0 native bypass."""
    if page.image_count != 0 or native_pa is None or not page.lines:
        return False
    if int(getattr(page, "form_widget_count", 0) or 0) != 0:
        return False
    reasons = (
        _normalize_escalation_reasons(getattr(native_pa, "escalation_reasons", None))
        if native_reasons is None
        else native_reasons
    )
    if not reasons or not reasons.issubset(_ALLOWED_TWO_COL_NATIVE_REASONS):
        return False
    if native_pa.digit_ratio >= 0.15:
        return False
    if not check_text_hygiene(page.native_text, min_alpha_chars=1).is_usable:
        return False

    clean_lines = _sanitize_lines_for_order(page.lines)
    if len(clean_lines) < 6:
        return False
    if sum(1 for ln in clean_lines if _DOT_LEADER_RE.search(ln.text)) >= 3:
        return False
    heights = [ln.box.height for ln in clean_lines if ln.box.height > 0.0]
    med_h = float(np.median(heights)) if heights else 0.015
    if _band_delimited_two_column_order(clean_lines, med_h) is None:
        return False

    rows = _group_visual_rows(clean_lines, med_h)
    if any(_row_is_formula_like(row) for row in rows):
        return False

    _top_hdr, body_lines, _bot_ftr = _peel_margin_three_cell_edge_rows(clean_lines, med_h)
    left = [ln for ln in body_lines if ln.box.x1 <= 0.53 and ln.box.x0 < 0.47]
    right = [ln for ln in body_lines if ln.box.x0 >= 0.47 and ln.box.x1 > 0.53]
    left_prose = sum(1 for ln in left if _is_narrative_prose_line(ln))
    right_prose = sum(1 for ln in right if _is_narrative_prose_line(ln))

    # Preserve existing compact 2-column born-digital prose bypass (strictly `two_column_layout`).
    if reasons == {"two_column_layout"} and native_pa.currency_hits <= 2:
        table_rows = sum(1 for row in rows if _row_is_table_like(row))
        if (
            table_rows < 2
            and len(left) >= 3
            and len(right) >= 3
            and left_prose >= 3
            and right_prose >= 3
            and left_prose * 2 >= len(left)
            and right_prose * 2 >= len(right)
        ):
            return True

    # Body-band 2-column born-digital prose path (fs-42jv): handles clean vector-free 2-col prose
    # where a 3-part running header/footer inflates `estimated_columns` to 3 (`multi_column_table`)
    # and/or small born-digital typography triggers `tiny_font_scan`.
    if page.path_count > 10 or native_pa.currency_hits > 4:
        return False
    if len(clean_lines) < 16 or len(rows) < 10:
        return False
    if _row_separated_cell_count(rows[0]) >= 3 and max(ln.box.y1 for ln in rows[0]) > 0.15:
        return False
    if _row_separated_cell_count(rows[-1]) >= 3 and min(ln.box.y0 for ln in rows[-1]) < 0.85:
        return False
    interior_rows = rows[1:-1]
    if not interior_rows or any(_row_separated_cell_count(row) >= 3 for row in interior_rows):
        return False
    if sum(1 for row in interior_rows if _row_separated_cell_count(row) == 2) < 10:
        return False
    interior_table_rows = sum(1 for row in interior_rows if _row_is_table_like(row))
    if interior_table_rows > 4 or (interior_table_rows / float(len(interior_rows))) > 0.25:
        return False
    if len(left) < 8 or len(right) < 8 or left_prose < 6 or right_prose < 6:
        return False
    return (left_prose / float(len(left))) >= 0.65 and (right_prose / float(len(right))) >= 0.65


def _finish_ovis_result(result: OCRResult, vision_result: OCRResult | None) -> OCRResult:
    """Render injected engines consistently and retain the Vision prepass with its timing."""
    result = render_plain_tables(result)
    if vision_result is None:
        return result
    prepass = vision_result.attempt("vision_prepass", selected=False, page_index=result.page_index)
    result = replace(result, attempts=(prepass, *result.attempts))
    vis_ms = float(vision_result.timings.apple_vision_ms)
    if vis_ms <= 0.0 or result.timings.apple_vision_ms > 0.0:
        return result
    updated_timings = replace(
        result.timings,
        apple_vision_ms=vis_ms,
        total_ms=float(result.timings.total_ms) + vis_ms,
    )
    return replace(result, timings=updated_timings)


def _region_attempts(
    segments: Sequence[PageSegment], crops: Sequence[OCRResult], page_index: int,
) -> tuple[dict[str, Any], ...]:
    regions = (seg for seg in segments if seg.kind != "prose" and seg.crop_box_px is not None)
    return tuple(
        crop.attempt("region", selected=True, page_index=page_index, region=seg.kind, crop_box_px=seg.crop_box_px)
        for seg, crop in zip(regions, crops, strict=True)
    )


def _crop_finish(crops: Sequence[OCRResult]) -> str:
    return next((reason for r in crops if (reason := r.incomplete_reason)), "stop")


def _keep_escalated_pages(previous: list[OCRResult], merged: list[OCRResult]) -> list[OCRResult]:
    """The shared escalation helper replaces both text fields and carries forward the old metadata."""
    for i, (original, new) in enumerate(zip(previous, merged, strict=True)):
        if new.backend_used != original.backend_used and "qwen4_vlm_escalation" in new.metadata:
            metadata = dict(new.metadata)
            for key in ("loop_trim", "plain_text", "zoom_recovery", "table_qa_recovery", "truncation_continuation",
                        "selected_initial_raw_text", "empty_read", "stripped_furniture"):
                metadata.pop(key, None)
            chosen = replace(new, attempts=(), initial_raw_text=new.raw_text, metadata=metadata)
            merged[i] = original.replaced_by(render_plain_tables(chosen), "qwen4_vlm_escalation")
    return merged


class AutoOCRPipeline:
    """Hybrid OCR router combining native PDF text bypass, ANE Apple Vision, and lazy Qwen3.5 VLM escalation."""

    def __init__(
        self,
        backend: OCRBackend = "auto",
        output_format: OutputFormat = "markdown",
        table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE,
        strict_markdown_grammar: bool = False,
        zoom_recover: ZoomRecoverMode = False,
        model_path: str | Path | None = None,
        bands: int | None = None,
        level: str = "accurate",
        language_correction: bool | None = None,
        crop_margins: bool = True,
        auto_orient: bool = True,
        adaptive_resolution: bool = True,
        deskew: bool | str = "auto",
        region_routing: bool = False,
        speculative: SpeculativeMode = "auto",
        vocab_size: int | None = None,
        vit_quant_bits: int | None = None,
        vision_ocr: Any | None = None,
        ovis_engine: Any | None = None,
        draft_k: int = 4,
        cross_page_suffix: bool = False,
        languages: tuple[str, ...] = ("en-US",),
        max_tokens: int = 8192,
        loop_breaker: bool = False,
        auto_loop_recover: bool = True,
        strip_headers_footers: bool = True,
        normalize_faded_scans: bool = True,
        continue_on_truncation: bool = False,
        memory_limit_gb: float | None = None,
        cache_limit_gb: float | None = None,
        kv_i8: bool | str | None = None,
        gdn_state_mode: str | None = None,
        drop_white_patches: bool | None = None,
        latin_only: bool | None = None,
        low_confidence_escape: bool | None = None,
        confidence_escalate_dpi: int | None = None,
        confidence_escalate_threshold: float = -0.15,
        confidence_escalate_min_window_margin: float | None = DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
        confidence_escalate_word_disagree: float | None = None,
        detect_packets: bool = False,
        escalate_qwen4: bool = False,
        qwen4_model_dir: str | Path | None = None,
        qwen4_low_conf_threshold: float = 0.08,
        qwen4_mean_margin_threshold: float = 7.0,
        qwen4_min_window_margin_threshold: float | None = DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
        qwen4_word_disagree_threshold: float | None = None,
        qwen4_engine_factory: Any | None = None,
        qwen4_subprocess_isolate: bool | None = None,
        target_unescalated_risk: float | None = None,
        conformal_calibration_path: str | Path | None = None,
        conformal_guarantee: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
        conformal_delta: float = DEFAULT_CONFORMAL_DELTA,
        conformal_grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
        prompt_first: bool = False,
    ) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}")
        if output_format not in _VALID_OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output_format {output_format!r}; expected one of {sorted(_VALID_OUTPUT_FORMATS)}")
        if table_mode not in _VALID_TABLE_MODES:
            raise ValueError(f"Unsupported table_mode {table_mode!r}; expected one of {sorted(_VALID_TABLE_MODES)}")
        if speculative not in _VALID_SPECULATIVE_MODES:
            raise ValueError(f"Unsupported speculative mode {speculative!r}; expected one of {sorted(_VALID_SPECULATIVE_MODES)}")
        if level not in _VALID_LEVELS:
            raise ValueError(f"Unsupported Apple Vision level {level!r}; expected one of {sorted(_VALID_LEVELS)}")

        # P3 receipt: `bands=3` + `language_correction=False` catches tight/multi-column tables & gives 98.6% rotated ledger tokens for auto escalation;
        # standalone `apple-vision` keeps `bands=1` + `language_correction=True` for fast clean reading.
        eff_bands = (3 if backend == "auto" else 1) if bands is None else max(1, int(bands))
        eff_lc = (False if backend == "auto" else True) if language_correction is None else bool(language_correction)

        self.backend: OCRBackend = backend
        self.output_format: OutputFormat = output_format
        self.table_mode: MarkdownTableMode = table_mode
        self.strict_markdown_grammar: bool = bool(strict_markdown_grammar)
        self.zoom_recover: ZoomRecoverMode = coerce_zoom_recover_setting(zoom_recover)
        self.model_path: str | Path | None = model_path
        self.bands: int = eff_bands
        self.level: str = level
        self.language_correction: bool = eff_lc
        self.crop_margins: bool = bool(crop_margins)
        self.auto_orient: bool = bool(auto_orient)
        self.adaptive_resolution: bool = bool(adaptive_resolution)
        self.deskew: str = normalize_deskew_mode(deskew)
        self.region_routing: bool = bool(region_routing)
        self.speculative: SpeculativeMode = speculative
        self.vocab_size: int | None = vocab_size
        self.vit_quant_bits: int | None = vit_quant_bits
        self.draft_k: int = max(1, int(draft_k))
        self.cross_page_suffix: bool = bool(cross_page_suffix)
        self._active_pdf_doc_scope: bool = False
        self._active_batch_suffix_tenant_id: str | None = None
        self._active_batch_suffix_depth: int = 0
        self._active_batch_suffix_max_slots: int = _DEFAULT_BATCH_SUFFIX_MAX_SLOTS
        self._active_batch_suffix_max_bytes_per_tree: int | None = None
        self._batch_suffix_ovis_stack: ExitStack | None = None
        self._batch_suffix_attached_ovis_id: int | None = None
        self.languages: tuple[str, ...] = tuple(languages)
        self.max_tokens: int = max(1, int(max_tokens))
        self.loop_breaker: bool = bool(loop_breaker)
        self.auto_loop_recover: bool = bool(auto_loop_recover)
        self.strip_headers_footers: bool = bool(strip_headers_footers)
        self.normalize_faded_scans: bool = bool(normalize_faded_scans)
        self.continue_on_truncation: bool = bool(continue_on_truncation)
        self.memory_limit_gb: float | None = memory_limit_gb
        self.cache_limit_gb: float | None = cache_limit_gb
        self.kv_i8: bool | str | None = kv_i8
        self.gdn_state_mode: str | None = gdn_state_mode
        self.drop_white_patches: bool | None = drop_white_patches
        self.latin_only: bool | None = latin_only
        self.low_confidence_escape: bool | None = low_confidence_escape
        self.confidence_escalate_dpi: int | None = (
            int(confidence_escalate_dpi)
            if (confidence_escalate_dpi is not None and int(confidence_escalate_dpi) > 0)
            else None
        )
        self.confidence_escalate_threshold: float = float(confidence_escalate_threshold)
        self.confidence_escalate_min_window_margin: float | None = (
            float(confidence_escalate_min_window_margin)
            if confidence_escalate_min_window_margin is not None
            else None
        )
        self.confidence_escalate_word_disagree: float | None = (
            float(confidence_escalate_word_disagree)
            if confidence_escalate_word_disagree is not None
            else None
        )
        self.detect_packets: bool = bool(detect_packets)
        self.escalate_qwen4: bool = bool(escalate_qwen4)
        self.qwen4_model_dir: str | Path | None = qwen4_model_dir
        self.qwen4_low_conf_threshold: float = float(qwen4_low_conf_threshold)
        self.qwen4_mean_margin_threshold: float = float(qwen4_mean_margin_threshold)
        self.qwen4_min_window_margin_threshold: float | None = (
            float(qwen4_min_window_margin_threshold)
            if qwen4_min_window_margin_threshold is not None
            else None
        )
        self.qwen4_word_disagree_threshold: float | None = (
            float(qwen4_word_disagree_threshold)
            if qwen4_word_disagree_threshold is not None
            else None
        )
        self._qwen4_engine_factory: Any | None = qwen4_engine_factory
        self.qwen4_subprocess_isolate: bool | None = qwen4_subprocess_isolate
        eff_conformal_guarantee = validate_conformal_guarantee_type(conformal_guarantee)
        eff_conformal_delta = validate_conformal_delta(conformal_delta)
        eff_conformal_grid_size = validate_conformal_grid_size(conformal_grid_size)
        if conformal_calibration_path is not None and target_unescalated_risk is None:
            raise ValueError(
                "conformal_calibration_path requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_guarantee != DEFAULT_CONFORMAL_GUARANTEE_TYPE and target_unescalated_risk is None:
            raise ValueError(
                "conformal_guarantee requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_delta != DEFAULT_CONFORMAL_DELTA and target_unescalated_risk is None:
            raise ValueError(
                "conformal_delta requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_grid_size != DEFAULT_CONFORMAL_GRID_SIZE and target_unescalated_risk is None:
            raise ValueError(
                "conformal_grid_size requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_delta != DEFAULT_CONFORMAL_DELTA and eff_conformal_guarantee in (
            "marginal_split_crc",
            "score_sdr_ebh",
        ):
            raise ValueError(
                "conformal_delta requires conformal_guarantee='pac_conditional_rcps' or 'pac_conditional_dkw'."
            )
        if eff_conformal_grid_size != DEFAULT_CONFORMAL_GRID_SIZE and eff_conformal_guarantee != "pac_conditional_rcps":
            raise ValueError(
                "conformal_grid_size is only valid when conformal_guarantee='pac_conditional_rcps'."
            )
        self.target_unescalated_risk: float | None = None
        self.conformal_calibration_path: Path | None = (
            Path(conformal_calibration_path).expanduser() if conformal_calibration_path is not None else None
        )
        self.conformal_guarantee: ConformalGuaranteeType = eff_conformal_guarantee
        self.conformal_delta: float = eff_conformal_delta
        self.conformal_grid_size: int = eff_conformal_grid_size
        self.conformal_escalation_rule: ConformalEscalationRule | None = None
        if target_unescalated_risk is not None:
            rule = calibrate_conformal_escalation(
                target_unescalated_risk,
                calibration_path=self.conformal_calibration_path,
                guarantee_type=self.conformal_guarantee,
                delta=self.conformal_delta,
                grid_size=self.conformal_grid_size,
            )
            self.target_unescalated_risk = rule.alpha
            self.conformal_escalation_rule = rule
            self.qwen4_min_window_margin_threshold = rule.min_window_margin_cutoff
            self.confidence_escalate_min_window_margin = rule.min_window_margin_cutoff
        self.prompt_first: bool = bool(prompt_first)
        self.last_qwen4_escalation_summary: dict[str, Any] | None = None
        self.last_conformal_escalation_summary: dict[str, Any] | None = None
        self.last_pdf_stream_stats: dict[str, Any] | None = None

        self._vision: Any | None = vision_ocr
        self._ovis: Any | None = ovis_engine

    def _detach_batch_suffix_from_ovis(self, *, recreate_if_active: bool = True) -> None:
        """Exit and drop the current `ExitStack` so released Ovis engines are immediately GC-eligible."""
        stack = getattr(self, "_batch_suffix_ovis_stack", None)
        self._batch_suffix_ovis_stack = None
        self._batch_suffix_attached_ovis_id = None
        if stack is not None:
            try:
                stack.close()
            except Exception:
                pass
        if recreate_if_active and getattr(self, "_active_batch_suffix_tenant_id", None) is not None:
            self._batch_suffix_ovis_stack = ExitStack()

    def _release_ovis_engine(self) -> None:
        """Close and drop the cached OvisOCR engine before sequential Qwen4 VLM handoff (24 GB safe)."""
        self._detach_batch_suffix_from_ovis(recreate_if_active=True)
        ovis = getattr(self, "_ovis", None)
        if ovis is not None:
            close_fn = getattr(ovis, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._ovis = None

    def _maybe_clear_mlx_cache(self) -> None:
        if self._qwen4_engine_factory is None or "mlx.core" in sys.modules:
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass

    @staticmethod
    def _evaluate_conformal_rule_batch(
        rule: Any,
        results: Sequence[OCRResult],
    ) -> tuple[list[Any], Any | None]:
        eval_batch = getattr(rule, "evaluate_batch", None)
        if callable(eval_batch):
            return eval_batch(results)
        return [rule.evaluate_result(res) for res in results], None

    def _run_conformal_escalation_and_qwen4(
        self,
        results: list[OCRResult],
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        vision_texts: Sequence[str | None] | None = None,
        _precomputed_decisions: Sequence[Any] | None = None,
        _precomputed_sdr: Any | None = None,
    ) -> list[OCRResult]:
        """Evaluate conformal (`Split-CRC`, `PAC`, or batch `SCoRE-SDR + e-BH`) decisions and optionally hand off flagged pages to Qwen4 (`fs-xtav`)."""
        rule = self.conformal_escalation_rule
        if rule is None or not results:
            return results

        if self.escalate_qwen4 and len(results) != len(sources):
            raise ValueError(
                f"results ({len(results)}) and sources ({len(sources)}) must have the same length"
            )
        if vision_texts is not None and len(vision_texts) != len(results):
            raise ValueError(
                f"vision_texts ({len(vision_texts)}) and results ({len(results)}) must have the same length"
            )

        # Evaluate conformal rule across the batch (`score_sdr_ebh` runs joint batch e-BH;
        # `region_routing` / `hybrid_native` results lacking page-level `logprob_confidence`
        # fail closed by design to preserve finite-sample risk control).
        if _precomputed_decisions is not None:
            decisions = list(_precomputed_decisions)
            sdr_result = _precomputed_sdr
        else:
            decisions, sdr_result = self._evaluate_conformal_rule_batch(rule, results)
        annotated: list[OCRResult] = []
        flagged: list[tuple[int, str]] = []
        ovis_pages = 0
        for idx, (res, dec) in enumerate(zip(results, decisions)):
            if dec.evaluated:
                ovis_pages += 1
                meta = dict(res.metadata)
                meta["conformal_escalation"] = dec.to_dict()
                res = replace(res, metadata=meta)
            annotated.append(res)
            if dec.should_escalate:
                flagged.append((idx, dec.reason))

        summary: dict[str, Any] = {
            "total_pages": len(annotated),
            "ovis_pages": ovis_pages,
            "escalated_count": len(flagged),
            "escalated_indices": [i for i, _ in flagged],
            "reasons": {i: r for i, r in flagged},
            "conformal": rule.summary_dict(),
        }
        if sdr_result is not None:
            summary["score_sdr_batch"] = sdr_result.to_dict()
        self.last_conformal_escalation_summary = summary

        if not self.escalate_qwen4:
            return annotated

        if not flagged:
            self.last_qwen4_escalation_summary = dict(summary)
            return annotated

        if self._qwen4_engine_factory is None or "fast_qwen4.vision" in sys.modules:
            try:
                from fast_qwen4.vision import QWEN4_OCR_PROMPT

                prompt = QWEN4_OCR_PROMPT
            except ImportError:
                prompt = _DEFAULT_QWEN4_OCR_PROMPT
        else:
            prompt = _DEFAULT_QWEN4_OCR_PROMPT

        from .types import MarkdownValidation as _OCRMarkdownValidation

        merged, wave_summary = execute_vlm_escalation_wave(
            annotated,
            sources,
            flagged,
            model_dir=self.qwen4_model_dir,
            release_ovis_fn=self._release_ovis_engine,
            engine_factory=self._qwen4_engine_factory,
            factory_spec=DEFAULT_QWEN4_FACTORY_SPEC,
            subprocess_isolate=self.qwen4_subprocess_isolate,
            max_tokens=min(self.max_tokens, 4096),
            max_pixels=2_097_152,
            speculative=False,
            loop_abort=False,
            prompt=prompt,
            batch_size=4,
            prompt_first=True,
            validation_cls=_OCRMarkdownValidation,
        )
        for k, v in wave_summary.items():
            if k not in summary:
                summary[k] = v

        self.last_qwen4_escalation_summary = dict(summary)
        return _keep_escalated_pages(annotated, merged)

    def _maybe_escalate_qwen4_pages(
        self,
        results: list[OCRResult],
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        vision_texts: Sequence[str | None] | None = None,
    ) -> list[OCRResult]:
        """Opt-in sequential hard-page escalation via `fast_shared.vlm_escalation` (`fs-xtav` / `fs-ahy3`)."""
        if not results:
            return results
        if self.conformal_escalation_rule is not None:
            return self._run_conformal_escalation_and_qwen4(
                results,
                sources,
                vision_texts=vision_texts,
            )
        if not self.escalate_qwen4:
            return results

        from .types import MarkdownValidation as _OCRMarkdownValidation

        merged, summary = escalate_flagged_vlm_pages(
            results,
            sources,
            model_dir=self.qwen4_model_dir,
            release_ovis_fn=self._release_ovis_engine,
            engine_factory=self._qwen4_engine_factory,
            factory_spec=DEFAULT_QWEN4_FACTORY_SPEC,
            subprocess_isolate=self.qwen4_subprocess_isolate,
            low_conf_threshold=self.qwen4_low_conf_threshold,
            mean_margin_threshold=self.qwen4_mean_margin_threshold,
            min_window_margin_threshold=self.qwen4_min_window_margin_threshold,
            vision_texts=vision_texts,
            word_disagree_threshold=self.qwen4_word_disagree_threshold,
            max_tokens=min(self.max_tokens, 4096),
            validation_cls=_OCRMarkdownValidation,
        )
        self.last_qwen4_escalation_summary = summary
        return _keep_escalated_pages(results, merged)

    def _get_vision_ocr(self) -> Any:
        if self._vision is None:
            self._vision = AppleVisionOCR(
                level=self.level,
                bands=self.bands,
                language_correction=self.language_correction,
                languages=self.languages,
                auto_orient=self.auto_orient,
            )
        return self._vision

    def _get_ovis_engine(self) -> Any:
        if self._ovis is None:
            from .ovis_engine import FastOvisOCREngine

            sig = inspect.signature(FastOvisOCREngine.__init__)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            candidates: dict[str, Any] = {
                "model_path": self.model_path,
                "output_format": self.output_format,
                "table_mode": self.table_mode,
                "strict_markdown_grammar": self.strict_markdown_grammar,
                "zoom_recover": self.zoom_recover,
                "crop_margins": self.crop_margins,
                "auto_orient": self.auto_orient,
                "adaptive_resolution": self.adaptive_resolution,
                "deskew": self.deskew,
                "speculative": self.speculative,
                "vocab_size": self.vocab_size,
                "vit_quant_bits": self.vit_quant_bits,
                "draft_k": self.draft_k,
                "cross_page_suffix": self.cross_page_suffix,
                "max_tokens": self.max_tokens,
                "loop_breaker": self.loop_breaker,
                "auto_loop_recover": self.auto_loop_recover,
                "strip_headers_footers": self.strip_headers_footers,
                "normalize_faded_scans": self.normalize_faded_scans,
                "continue_on_truncation": self.continue_on_truncation,
                "memory_limit_gb": self.memory_limit_gb,
                "cache_limit_gb": self.cache_limit_gb,
                "kv_i8": self.kv_i8,
                "gdn_state_mode": self.gdn_state_mode,
                "drop_white_patches": self.drop_white_patches,
                "latin_only": self.latin_only,
                "low_confidence_escape": self.low_confidence_escape,
                "prompt_first": self.prompt_first,
            }
            if not has_var_kw:
                if "model_path" not in params and "model_dir" in params:
                    candidates["model_dir"] = candidates.pop("model_path")
                if "draft_k" not in params and "max_draft_k" in params:
                    candidates["max_draft_k"] = candidates.pop("draft_k")
                if "speculative" not in params and "speculative_mode" in params:
                    candidates["speculative_mode"] = candidates.pop("speculative")
                filtered = {k: v for k, v in candidates.items() if k in params and (v is not None or params[k].default is inspect.Parameter.empty)}
            else:
                filtered = {k: v for k, v in candidates.items() if v is not None}
            self._ovis = FastOvisOCREngine(**filtered)
            if getattr(self, "_active_batch_suffix_tenant_id", None) is not None:
                self._attach_batch_suffix_to_ovis(self._ovis)
            elif getattr(self, "_active_pdf_doc_scope", False) and self.cross_page_suffix:
                begin_fn = getattr(self._ovis, "begin_document", None)
                if callable(begin_fn):
                    begin_fn(reset=True)
        return self._ovis

    def _attach_batch_suffix_to_ovis(self, ovis: Any) -> None:
        """Attach an already-open single-tenant structured batch suffix scope to `ovis` without eager loading."""
        tenant_id = getattr(self, "_active_batch_suffix_tenant_id", None)
        stack = getattr(self, "_batch_suffix_ovis_stack", None)
        if tenant_id is None or stack is None:
            return
        if getattr(self, "_batch_suffix_attached_ovis_id", None) == id(ovis):
            return
        scope_fn = getattr(ovis, "structured_batch_suffix_scope", None)
        if not callable(scope_fn):
            return
        candidates: dict[str, Any] = {
            "tenant_id": tenant_id,
            "max_slots": int(getattr(self, "_active_batch_suffix_max_slots", _DEFAULT_BATCH_SUFFIX_MAX_SLOTS)),
        }
        max_b = getattr(self, "_active_batch_suffix_max_bytes_per_tree", None)
        if max_b is not None:
            candidates["max_bytes_per_tree"] = int(max_b)
        kw = _filter_accepted_kwargs(scope_fn, candidates)
        stack.enter_context(scope_fn(**kw))
        self._batch_suffix_attached_ovis_id = id(ovis)

    @contextmanager
    def structured_batch_suffix_scope(
        self,
        *,
        tenant_id: str,
        max_slots: int = _DEFAULT_BATCH_SUFFIX_MAX_SLOTS,
        max_bytes_per_tree: int | None = None,
    ) -> Iterator[None]:
        """Single-tenant `(schema_hash, mode)` bounded `SessionSuffixTree` reuse scope (`fs-0a77`).

        Lazy-safe: never eagerly constructs `FastOvisOCREngine` or imports MLX when `_ovis` is not
        loaded yet. Re-entrant strictly for the identical `tenant_id` (nested mismatched tenants
        fail closed with `ValueError`). All pooled trees are deterministically wiped on outer exit.
        """
        norm_tenant = _validate_tenant_id(tenant_id)
        eff_slots, eff_max_b = _validate_batch_suffix_limits(
            max_slots=max_slots,
            max_bytes_per_tree=max_bytes_per_tree,
        )
        active_tenant = getattr(self, "_active_batch_suffix_tenant_id", None)
        depth = int(getattr(self, "_active_batch_suffix_depth", 0))
        if active_tenant is not None or depth > 0:
            if active_tenant != norm_tenant:
                raise ValueError(
                    f"Cannot nest structured_batch_suffix_scope for tenant {norm_tenant!r} "
                    f"inside active tenant {active_tenant!r}"
                )
            self._active_batch_suffix_depth = depth + 1
            try:
                yield
            finally:
                self._active_batch_suffix_depth = max(0, int(getattr(self, "_active_batch_suffix_depth", 1)) - 1)
            return

        self._active_batch_suffix_tenant_id = norm_tenant
        self._active_batch_suffix_depth = 1
        self._active_batch_suffix_max_slots = eff_slots
        self._active_batch_suffix_max_bytes_per_tree = eff_max_b
        self._batch_suffix_ovis_stack = ExitStack()
        self._batch_suffix_attached_ovis_id = None
        try:
            if getattr(self, "_ovis", None) is not None:
                self._attach_batch_suffix_to_ovis(self._ovis)
            yield
        finally:
            try:
                self._detach_batch_suffix_from_ovis(recreate_if_active=False)
            finally:
                self._batch_suffix_ovis_stack = None
                self._batch_suffix_attached_ovis_id = None
                self._active_batch_suffix_tenant_id = None
                self._active_batch_suffix_depth = 0
                self._active_batch_suffix_max_slots = _DEFAULT_BATCH_SUFFIX_MAX_SLOTS
                self._active_batch_suffix_max_bytes_per_tree = None

    @contextmanager
    def _ovis_document_suffix_scope(self) -> Iterator[None]:
        """Per-PDF document suffix-tree scope (zero eager VLM load; always resets on PDF exit)."""
        if not getattr(self, "cross_page_suffix", False):
            yield
            return
        if getattr(self, "_active_batch_suffix_tenant_id", None) is not None:
            yield
            return
        if getattr(self, "_active_pdf_doc_scope", False):
            yield
            return
        self._active_pdf_doc_scope = True
        ovis = getattr(self, "_ovis", None)
        if ovis is not None:
            begin_fn = getattr(ovis, "begin_document", None)
            if callable(begin_fn):
                begin_fn(reset=True)
        try:
            yield
        finally:
            self._active_pdf_doc_scope = False
            ovis_end = getattr(self, "_ovis", None)
            if ovis_end is not None:
                reset_fn = getattr(ovis_end, "reset_document_suffix_tree", None)
                if callable(reset_fn):
                    reset_fn()

    def _maybe_deskew_source(
        self,
        source: str | Path | Image.Image | np.ndarray,
    ) -> tuple[str | Path | Image.Image | np.ndarray, dict[str, Any] | None]:
        if self.deskew == "off":
            return source, None
        try:
            warped, info = deskew_document_image(source, mode=self.deskew)
            if info.get("applied"):
                return warped, info
            return (source, info) if self.deskew == "on" else (source, None)
        except Exception:
            return (source, {"applied": False, "reason": "deskew_error"}) if self.deskew == "on" else (source, None)

    def _maybe_normalize_faded_source(
        self,
        source: str | Path | Image.Image | np.ndarray,
    ) -> tuple[str | Path | Image.Image | np.ndarray, dict[str, Any] | None]:
        if not self.normalize_faded_scans:
            return source, None
        try:
            norm_img, info = normalize_faded_scan_image(source)
            if info is not None and info.get("applied"):
                return norm_img, info
            return source, None
        except Exception:
            return source, None

    def _run_vision_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int,
        output_format: OutputFormat,
        apply_deskew: bool = True,
        apply_faded_norm: bool = True,
    ) -> OCRResult:
        eff_src, deskew_info = self._maybe_deskew_source(source) if apply_deskew else (source, None)
        eff_src, norm_info = (
            self._maybe_normalize_faded_source(eff_src) if apply_faded_norm else (eff_src, None)
        )
        vision = self._get_vision_ocr()
        fn = getattr(vision, "recognize_image", None)
        if fn is None:
            fn = getattr(vision, "ocr_image", None)
        if fn is None:
            raise TypeError("Injected `vision_ocr` must provide `recognize_image` or `ocr_image`")
        kw = _filter_accepted_kwargs(
            fn,
            {
                "page_index": int(page_index),
                "output_format": output_format,
            },
        )
        res = fn(eff_src, **kw)
        if deskew_info is not None or norm_info is not None:
            meta = dict(res.metadata)
            if deskew_info is not None:
                meta["deskew"] = deskew_info
            if norm_info is not None:
                meta["faded_scan_normalized"] = norm_info
            res = replace(res, metadata=meta)
        return res

    def _run_ovis_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        pre_analysis: OCRResult | None = None,
        native_pdf_text: str | None = None,
        deskew_override: bool | None = None,
        crop_margins_override: bool | None = None,
        adaptive_resolution_override: bool | None = None,
    ) -> OCRResult:
        ovis = self._get_ovis_engine()
        fn = getattr(ovis, "ocr_image", None)
        if fn is None:
            fn = getattr(ovis, "recognize_image", None)
        if fn is None:
            raise TypeError("`ovis_engine` must provide `ocr_image` or `recognize_image`")
        candidates: dict[str, Any] = {
            "page_index": int(page_index),
            "output_format": output_format,
            "table_mode": table_mode,
            "strict_markdown_grammar": self.strict_markdown_grammar,
            "zoom_recover": self.zoom_recover,
            "crop_margins": self.crop_margins if crop_margins_override is None else bool(crop_margins_override),
            "auto_orient": self.auto_orient,
            "adaptive_resolution": (
                self.adaptive_resolution
                if adaptive_resolution_override is None
                else bool(adaptive_resolution_override)
            ),
            "deskew": self.deskew if deskew_override is None else bool(deskew_override),
            "speculative": self.speculative,
            "draft_k": self.draft_k,
            "max_tokens": self.max_tokens,
            "strip_headers_footers": self.strip_headers_footers,
            "normalize_faded_scans": self.normalize_faded_scans,
            "continue_on_truncation": self.continue_on_truncation,
        }
        if (
            self.confidence_escalate_dpi is not None
            or self.escalate_qwen4
            or self.conformal_escalation_rule is not None
        ):
            candidates["collect_logprob_confidence"] = True
        if pre_analysis is not None:
            candidates["pre_analysis"] = pre_analysis
        if native_pdf_text:
            candidates["native_pdf_text"] = native_pdf_text
        kw = _filter_accepted_kwargs(fn, candidates)
        res = fn(source, **kw)
        return _finish_ovis_result(res, pre_analysis)

    def _run_vision_batch(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        page_indices: Sequence[int],
        *,
        output_format: OutputFormat,
        apply_deskew: bool = True,
        apply_faded_norm: bool = True,
    ) -> list[OCRResult]:
        eff_sources: Sequence[Any] = sources
        deskew_metas: list[dict[str, Any] | None] | None = None
        norm_metas: list[dict[str, Any] | None] | None = None
        owned_temps: list[Image.Image] = []
        try:
            if apply_deskew and self.deskew != "off":
                eff_list: list[Any] = []
                meta_list: list[dict[str, Any] | None] = []
                for src in eff_sources:
                    ds, dinfo = self._maybe_deskew_source(src)
                    if ds is not src and isinstance(ds, Image.Image):
                        owned_temps.append(ds)
                    eff_list.append(ds)
                    meta_list.append(dinfo)
                eff_sources = eff_list
                if any(m is not None for m in meta_list):
                    deskew_metas = meta_list
            if apply_faded_norm and self.normalize_faded_scans:
                eff_list2: list[Any] = []
                nmeta_list: list[dict[str, Any] | None] = []
                for src in eff_sources:
                    ns, ninfo = self._maybe_normalize_faded_source(src)
                    if ns is not src and isinstance(ns, Image.Image):
                        owned_temps.append(ns)
                    eff_list2.append(ns)
                    nmeta_list.append(ninfo)
                eff_sources = eff_list2
                if any(m is not None for m in nmeta_list):
                    norm_metas = nmeta_list
            par = run_vision_batch_parallel(
                self._get_vision_ocr(),
                eff_sources,
                page_indices,
                output_format=output_format,
                workers=None,
            )
            if par is not None:
                if deskew_metas is None and norm_metas is None:
                    return par
                out_par: list[OCRResult] = []
                for pos, r in enumerate(par):
                    dm = deskew_metas[pos] if deskew_metas is not None else None
                    nm = norm_metas[pos] if norm_metas is not None else None
                    if dm is not None or nm is not None:
                        meta = dict(r.metadata)
                        if dm is not None:
                            meta["deskew"] = dm
                        if nm is not None:
                            meta["faded_scan_normalized"] = nm
                        r = replace(r, metadata=meta)
                    out_par.append(r)
                return out_par
            out_seq: list[OCRResult] = []
            for pos, (src, idx) in enumerate(zip(eff_sources, page_indices)):
                r = self._run_vision_image(
                    src,
                    page_index=int(idx),
                    output_format=output_format,
                    apply_deskew=False,
                    apply_faded_norm=False,
                )
                dm = deskew_metas[pos] if deskew_metas is not None else None
                nm = norm_metas[pos] if norm_metas is not None else None
                if dm is not None or nm is not None:
                    meta = dict(r.metadata)
                    if dm is not None:
                        meta["deskew"] = dm
                    if nm is not None:
                        meta["faded_scan_normalized"] = nm
                    r = replace(r, metadata=meta)
                out_seq.append(r)
            return out_seq
        finally:
            self._close_images_safe(owned_temps)

    def _run_ovis_batch(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        page_indices: Sequence[int],
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        pre_analyses: Sequence[OCRResult | None] | None = None,
        native_pdf_texts: Sequence[str | None] | None = None,
        batch_size: int | None = None,
        deskew_override: bool | None = None,
        crop_margins_override: bool | None = None,
        adaptive_resolution_override: bool | None = None,
    ) -> list[OCRResult]:
        if not sources:
            return []
        ovis = self._get_ovis_engine()
        batch_fn = getattr(ovis, "ocr_images", None)
        has_pre = pre_analyses is not None and any(p is not None for p in pre_analyses)
        if callable(batch_fn) and (not has_pre or _supports_kwarg(batch_fn, "pre_analyses")):
            candidates: dict[str, Any] = {
                "page_indices": list(page_indices),
                "output_format": output_format,
                "table_mode": table_mode,
                "strict_markdown_grammar": self.strict_markdown_grammar,
                "zoom_recover": self.zoom_recover,
                "crop_margins": self.crop_margins if crop_margins_override is None else bool(crop_margins_override),
                "auto_orient": self.auto_orient,
                "adaptive_resolution": (
                    self.adaptive_resolution
                    if adaptive_resolution_override is None
                    else bool(adaptive_resolution_override)
                ),
                "deskew": self.deskew if deskew_override is None else bool(deskew_override),
                "speculative": self.speculative,
                "draft_k": self.draft_k,
                "cross_page_suffix": self.cross_page_suffix,
                "max_tokens": self.max_tokens,
                "strip_headers_footers": self.strip_headers_footers,
                "normalize_faded_scans": self.normalize_faded_scans,
                "continue_on_truncation": self.continue_on_truncation,
            }
            if (
                self.confidence_escalate_dpi is not None
                or self.escalate_qwen4
                or self.conformal_escalation_rule is not None
            ):
                candidates["collect_logprob_confidence"] = True
            if batch_size is not None:
                candidates["batch_size"] = int(batch_size)
            if pre_analyses is not None:
                candidates["pre_analyses"] = list(pre_analyses)
            if native_pdf_texts is not None and any(native_pdf_texts):
                candidates["native_pdf_texts"] = list(native_pdf_texts)
            kw = _filter_accepted_kwargs(batch_fn, candidates)
            results = list(batch_fn(list(sources), **kw))
            pre = pre_analyses if pre_analyses is not None else [None] * len(sources)
            return [_finish_ovis_result(r, p) for r, p in zip(results, pre, strict=True)]

        out: list[OCRResult] = []
        pre_seq: Sequence[OCRResult | None] = pre_analyses if pre_analyses is not None else [None] * len(sources)
        nat_seq: Sequence[str | None] = native_pdf_texts if native_pdf_texts is not None else [None] * len(sources)
        for src, idx, pre, nat in zip(sources, page_indices, pre_seq, nat_seq):
            out.append(
                self._run_ovis_image(
                    src,
                    page_index=idx,
                    output_format=output_format,
                    table_mode=table_mode,
                    pre_analysis=pre,
                    native_pdf_text=nat,
                    deskew_override=deskew_override,
                    crop_margins_override=crop_margins_override,
                    adaptive_resolution_override=adaptive_resolution_override,
                )
            )
        return out

    def _run_ovis_region_crops(
        self,
        all_crops: Sequence[Image.Image],
        all_prompts: Sequence[str | None],
        *,
        page_indices: Sequence[int],
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
    ) -> list[OCRResult]:
        if not all_crops:
            return []
        ovis = self._get_ovis_engine()
        crop_tok_cap = min(1024, self.max_tokens)
        crop_spec: SpeculativeMode = "off" if self.speculative == "off" else "self"
        batch_fn = getattr(ovis, "ocr_images", None)
        if len(all_crops) >= 2 and callable(batch_fn) and _supports_kwarg(batch_fn, "prompts"):
            batch_kw = _filter_accepted_kwargs(
                batch_fn,
                {
                    "prompts": list(all_prompts),
                    "page_indices": list(page_indices),
                    "output_format": "raw",
                    "table_mode": table_mode,
                    "strict_markdown_grammar": False,
                    "zoom_recover": False,
                    "crop_margins": False,
                    "auto_orient": False,
                    "adaptive_resolution": False,
                    "deskew": False,
                    "min_pixels": REGION_CROP_MIN_PIXELS,
                    "speculative": crop_spec,
                    "draft_k": self.draft_k,
                    "max_tokens": crop_tok_cap,
                    "batch_size": (
                        max(2, len(all_crops))
                        if batch_size is None
                        else max(1, min(int(batch_size), len(all_crops)))
                    ),
                },
            )
            results = list(batch_fn(list(all_crops), **batch_kw))
            if len(results) != len(all_crops):
                raise ValueError(f"Expected {len(all_crops)} OCR regions, received {len(results)}")
            return results
        img_fn = getattr(ovis, "ocr_image", None) or getattr(ovis, "recognize_image", None)
        if img_fn is None:
            return []
        crop_results: list[OCRResult] = []
        for crop_im, crop_pr, idx in zip(all_crops, all_prompts, page_indices, strict=True):
            kw = _filter_accepted_kwargs(
                img_fn,
                {
                    "prompt": crop_pr,
                    "page_index": idx,
                    "output_format": "raw",
                    "table_mode": table_mode,
                    "strict_markdown_grammar": False,
                    "zoom_recover": False,
                    "crop_margins": False,
                    "auto_orient": False,
                    "adaptive_resolution": False,
                    "deskew": False,
                    "min_pixels": REGION_CROP_MIN_PIXELS,
                    "speculative": crop_spec,
                    "draft_k": self.draft_k,
                    "max_tokens": crop_tok_cap,
                },
            )
            crop_results.append(img_fn(crop_im, **kw))
        return crop_results

    def _try_region_route_pages(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        page_indices: Sequence[int],
        vision_results: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
    ) -> dict[int, OCRResult]:
        """Opt-in prose+table region-only VLM escalation (`region_routing=True`, formula pages excluded)."""
        if not self.region_routing or output_format != "markdown" or not sources:
            return {}

        page_plans: list[tuple[int, int, OCRResult, int, list[PageSegment], int, int]] = []
        all_crops: list[Image.Image] = []
        all_prompts: list[str | None] = []

        for pos, (src, idx, v_res) in enumerate(zip(sources, page_indices, vision_results)):
            if not v_res.lines:
                continue
            img = load_image(src)
            rot_cw = 0
            if self.auto_orient:
                applied = int(v_res.rotation_applied_cw) % 360
                if applied != 0:
                    rot_cw = applied
                elif v_res.analysis is not None:
                    rot_cw = int(v_res.analysis.inferred_rotation_cw) % 360
            oriented = rotate_image_cw(img, rot_cw) if rot_cw != 0 else img
            line_rot = (rot_cw - int(v_res.rotation_applied_cw)) % 360
            segs, ok = extract_escalation_regions(
                v_res,
                oriented.size,
                rotation_cw=line_rot,
                allow_formula_regions=False,
            )
            if not ok:
                continue
            start_c = len(all_crops)
            for seg in segs:
                if seg.kind != "prose" and seg.crop_box_px is not None:
                    all_crops.append(oriented.crop(seg.crop_box_px))
                    all_prompts.append(seg.prompt)
            end_c = len(all_crops)
            if end_c > start_c:
                page_plans.append((pos, int(idx), v_res, rot_cw, segs, start_c, end_c))

        if not page_plans:
            return {}

        crop_results = self._run_ovis_region_crops(
            all_crops,
            all_prompts,
            page_indices=[idx for _, idx, _, _, _, start, end in page_plans for _ in range(start, end)],
            table_mode=table_mode,
            batch_size=batch_size,
        )
        if not crop_results:
            return {}

        routed: dict[int, OCRResult] = {}
        for pos, page_idx, v_res, rot_cw, segs, start_c, end_c in page_plans:
            sub = crop_results[start_c:end_c]
            merged = merge_region_markdown(segs, [r.text for r in sub], table_mode=table_mode)
            validation = validate_markdown(merged, allow_html_tables=(table_mode in ("html", "hybrid")))
            vis_ms = float(v_res.timings.apple_vision_ms)
            prep_ms = sum(float(r.timings.preprocess_ms) for r in sub)
            vit_ms = sum(float(r.timings.vit_ms) for r in sub)
            prefill_ms = sum(float(r.timings.prefill_ms) for r in sub)
            dec_ms = sum(float(r.timings.decode_ms) for r in sub)
            post_ms = sum(float(r.timings.postprocess_ms) for r in sub)
            gen_toks = sum(int(r.timings.generated_tokens) for r in sub)
            tot_ms = vis_ms + sum(float(r.timings.total_ms) for r in sub)
            dec_tps = (gen_toks / (dec_ms / 1000.0)) if dec_ms > 0.0 else 0.0
            meta = dict(v_res.metadata)
            meta["region_routing"] = {
                "enabled": True,
                "crops": len(sub),
                "min_pixels": REGION_CROP_MIN_PIXELS,
                "segment_kinds": [s.kind for s in segs],
            }
            routed[pos] = OCRResult(
                text=merged,
                raw_text=merged,
                initial_raw_text=v_res.initial_raw_text,
                attempts=(*v_res.attempts, *_region_attempts(segs, sub, page_idx)),
                backend_used=f"{sub[0].backend_used}+ane-regions",
                page_index=page_idx,
                output_format=output_format,
                table_mode=table_mode,
                rotation_applied_cw=rot_cw,
                lines=v_res.lines,
                analysis=v_res.analysis,
                markdown_validation=validation,
                timings=OCRTimings(
                    preprocess_ms=round(prep_ms, 3),
                    apple_vision_ms=round(vis_ms, 3),
                    vit_ms=round(vit_ms, 3),
                    prefill_ms=round(prefill_ms, 3),
                    decode_ms=round(dec_ms, 3),
                    postprocess_ms=round(post_ms, 3),
                    total_ms=round(tot_ms, 3),
                    decode_tps=round(dec_tps, 2),
                    prompt_tokens=sum(int(r.timings.prompt_tokens) for r in sub),
                    visual_tokens=sum(int(r.timings.visual_tokens) for r in sub),
                    generated_tokens=gen_toks,
                    peak_memory_gb=max((float(r.timings.peak_memory_gb) for r in sub), default=0.0),
                ),
                finish_reason=_crop_finish(sub),
                metadata=meta,
            )
        return routed

    def _try_hybrid_native_pdf_pages(
        self,
        pdf_path: str | Path,
        hybrid_entries: Sequence[
            tuple[
                RenderedPDFPage,
                PageAnalysis | None,
                list[tuple[RegionKind, str | None, tuple[float, float, float, float] | None, str | None, int]],
            ]
        ],
        *,
        dpi: int,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None,
        max_pixels: int | None,
        inspect_ms_per_page: float,
    ) -> dict[int, OCRResult]:
        """Keep verified clean native prose and splice `min_pixels=4096` VLM table crops on digital PDFs."""
        if not self.region_routing or output_format != "markdown" or not hybrid_entries:
            return {}

        page_indices = [p.page_index for p, _pa, _specs in hybrid_entries]
        imgs, idxs, per_page_render = self._render_pdf_subset(
            pdf_path,
            dpi=int(dpi),
            page_indices=page_indices,
            max_pixels=max_pixels,
        )
        img_by_idx = {int(idx): im for idx, im in zip(idxs, imgs)}

        page_plans: list[tuple[RenderedPDFPage, PageAnalysis | None, list[PageSegment], int, int]] = []
        all_crops: list[Image.Image] = []
        all_prompts: list[str | None] = []
        for page, native_pa, specs in hybrid_entries:
            im = img_by_idx.get(page.page_index)
            if im is None:
                continue
            w, h = im.size
            if w <= 0 or h <= 0:
                continue
            segs: list[PageSegment] = []
            start_c = len(all_crops)
            valid_page = True
            for kind, md, nbox, prompt, lc in specs:
                if kind == "prose":
                    segs.append(PageSegment(kind="prose", markdown=md, line_count=lc))
                else:
                    assert nbox is not None
                    x0 = max(0, int(round(nbox[0] * w)))
                    y0 = max(0, int(round(nbox[1] * h)))
                    x1 = min(w, int(round(nbox[2] * w)))
                    y1 = min(h, int(round(nbox[3] * h)))
                    if x1 - x0 < 24 or y1 - y0 < 16:
                        valid_page = False
                        break
                    px_box = (x0, y0, x1, y1)
                    segs.append(PageSegment(kind=kind, crop_box_px=px_box, prompt=prompt, line_count=lc))
                    all_crops.append(im.crop(px_box))
                    all_prompts.append(prompt)
            end_c = len(all_crops)
            if valid_page and end_c > start_c:
                page_plans.append((page, native_pa, segs, start_c, end_c))
            elif end_c > start_c:
                del all_crops[start_c:]
                del all_prompts[start_c:]

        if not page_plans:
            return {}

        crop_results = self._run_ovis_region_crops(
            all_crops,
            all_prompts,
            page_indices=[page.page_index for page, _, _, start, end in page_plans for _ in range(start, end)],
            table_mode=table_mode,
            batch_size=batch_size,
        )
        if not crop_results:
            return {}

        spliced: dict[int, OCRResult] = {}
        for page, native_pa, segs, start_c, end_c in page_plans:
            sub = crop_results[start_c:end_c]
            t_post0 = time.perf_counter()
            merged = merge_region_markdown(segs, [r.text for r in sub], table_mode=table_mode)
            validation = validate_markdown(merged, allow_html_tables=(table_mode in ("html", "hybrid")))
            post_ms = (time.perf_counter() - t_post0) * 1000.0 + sum(float(r.timings.postprocess_ms) for r in sub)
            prep_ms = inspect_ms_per_page + per_page_render + sum(float(r.timings.preprocess_ms) for r in sub)
            vit_ms = sum(float(r.timings.vit_ms) for r in sub)
            prefill_ms = sum(float(r.timings.prefill_ms) for r in sub)
            dec_ms = sum(float(r.timings.decode_ms) for r in sub)
            gen_toks = sum(int(r.timings.generated_tokens) for r in sub)
            tot_ms = inspect_ms_per_page + per_page_render + sum(float(r.timings.total_ms) for r in sub)
            dec_tps = (gen_toks / (dec_ms / 1000.0)) if dec_ms > 0.0 else 0.0
            meta: dict[str, Any] = {
                "native_char_count": page.native_char_count,
                "native_body_char_count": (
                    page.native_body_char_count
                    if page.native_body_char_count is not None
                    else page.native_char_count
                ),
                "native_control_char_count": page.native_control_char_count,
                "image_count": page.image_count,
                "path_count": page.path_count,
                "native_garbled_ratio": page.native_garbled_ratio,
                "width_pt": page.width_pt,
                "height_pt": page.height_pt,
                "region_routing": {
                    "enabled": True,
                    "mode": "digital_pdf_splice",
                    "crops": len(sub),
                    "min_pixels": REGION_CROP_MIN_PIXELS,
                    "segment_kinds": [s.kind for s in segs],
                },
            }
            if native_pa is not None:
                meta["native_estimated_columns"] = int(native_pa.estimated_columns)
                meta["native_table_score"] = float(native_pa.table_score)
            spliced[page.page_index] = OCRResult(
                text=merged,
                raw_text=merged,
                initial_raw_text=page.native_text,
                attempts=_region_attempts(segs, sub, page.page_index),
                backend_used=f"{sub[0].backend_used}+native-splice",
                page_index=page.page_index,
                output_format=output_format,
                table_mode=table_mode,
                lines=page.lines,
                analysis=native_pa,
                markdown_validation=validation,
                timings=OCRTimings(
                    preprocess_ms=round(prep_ms, 3),
                    vit_ms=round(vit_ms, 3),
                    prefill_ms=round(prefill_ms, 3),
                    decode_ms=round(dec_ms, 3),
                    postprocess_ms=round(post_ms, 3),
                    total_ms=round(tot_ms, 3),
                    decode_tps=round(dec_tps, 2),
                    prompt_tokens=sum(int(r.timings.prompt_tokens) for r in sub),
                    visual_tokens=sum(int(r.timings.visual_tokens) for r in sub),
                    generated_tokens=gen_toks,
                    peak_memory_gb=max((float(r.timings.peak_memory_gb) for r in sub), default=0.0),
                ),
                finish_reason=_crop_finish(sub),
                metadata=meta,
            )
        return spliced

    def ocr_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int = 0,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        pre_analysis: OCRResult | None = None,
    ) -> OCRResult:
        """Run OCR on a single image using the configured backend (`apple-vision`, `ovis`, or `auto`)."""
        fmt = output_format or self.output_format
        tmode = table_mode or self.table_mode

        if self.backend == "apple-vision":
            return self._run_vision_image(source, page_index=page_index, output_format=fmt)

        if self.backend == "ovis":
            res = self._run_ovis_image(
                source,
                page_index=page_index,
                output_format=fmt,
                table_mode=tmode,
                pre_analysis=pre_analysis,
            )
            return self._maybe_escalate_qwen4_pages(
                [res],
                [source],
                vision_texts=([getattr(pre_analysis, "text", None)] if pre_analysis is not None else None),
            )[0]

        eff_src, deskew_info = self._maybe_deskew_source(source) if pre_analysis is None else (source, None)
        eff_src, norm_info = self._maybe_normalize_faded_source(eff_src)
        if pre_analysis is not None:
            vision_res = pre_analysis
        else:
            vision = self._get_vision_ocr()
            fn = getattr(vision, "recognize_image", None) or getattr(vision, "ocr_image", None)
            if fn is None:
                raise TypeError("Injected `vision_ocr` must provide `recognize_image` or `ocr_image`")
            kw = _filter_accepted_kwargs(fn, {"page_index": int(page_index), "output_format": fmt})
            vision_res = fn(eff_src, **kw)
            if deskew_info is not None or norm_info is not None:
                meta = dict(vision_res.metadata)
                if deskew_info is not None:
                    meta["deskew"] = deskew_info
                if norm_info is not None:
                    meta["faded_scan_normalized"] = norm_info
                vision_res = replace(vision_res, metadata=meta)

        if vision_res.analysis is not None and vision_res.analysis.needs_vlm:
            if self.region_routing and fmt == "markdown":
                routed = self._try_region_route_pages(
                    [eff_src],
                    [page_index],
                    [vision_res],
                    output_format=fmt,
                    table_mode=tmode,
                )
                if 0 in routed:
                    return self._maybe_escalate_qwen4_pages(
                        [routed[0]],
                        [eff_src],
                        vision_texts=[getattr(vision_res, "text", None)],
                    )[0]
            res = self._run_ovis_image(
                eff_src,
                page_index=page_index,
                output_format=fmt,
                table_mode=tmode,
                pre_analysis=vision_res,
                deskew_override=False if (self.deskew != "off" and pre_analysis is None) else None,
            )
            return self._maybe_escalate_qwen4_pages(
                [res],
                [eff_src],
                vision_texts=[getattr(vision_res, "text", None)],
            )[0]
        return vision_res

    def _ocr_images_core(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        page_indices: Sequence[int] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        batch_size: int = 16,
        native_pdf_texts: Mapping[int, str] | None = None,
    ) -> tuple[list[OCRResult], Sequence[Any], list[str | None] | None]:
        """Run batched OCR before post-OCR conformal/Qwen4 escalation, returning `(results, eff_sources, vision_texts)`."""
        if not sources:
            return [], sources, None
        indices = list(range(len(sources))) if page_indices is None else [int(i) for i in page_indices]
        if len(indices) != len(sources):
            raise ValueError(f"Expected {len(sources)} page_indices, got {len(indices)}")

        fmt = output_format or self.output_format
        tmode = table_mode or self.table_mode
        bs = max(1, int(batch_size))

        if self.backend == "apple-vision":
            return self._run_vision_batch(sources, indices, output_format=fmt), sources, None

        if self.backend == "ovis":
            nat_list = [native_pdf_texts.get(int(idx)) for idx in indices] if native_pdf_texts else None
            outs = self._run_ovis_batch(
                sources,
                page_indices=indices,
                output_format=fmt,
                table_mode=tmode,
                native_pdf_texts=nat_list,
                batch_size=bs,
            )
            return outs, sources, None

        # If deskew is active (`auto` or `on`) in `auto` mode, run once upfront so ANE Vision and VLM share identical coordinates.
        eff_sources, deskew_active = self._prepare_auto_images(sources)

        # `auto` mode: pipeline ANE Vision pre-analysis of batch `k + 1` while VLM runs escalated pages of batch `k`
        batches: list[tuple[Sequence[Any], list[int]]] = [
            (eff_sources[start : start + bs], indices[start : start + bs])
            for start in range(0, len(eff_sources), bs)
        ]

        def _vision_batch(
            batch_srcs: Sequence[str | Path | Image.Image | np.ndarray],
            batch_idxs: list[int],
        ) -> list[OCRResult]:
            return self._run_vision_batch(batch_srcs, batch_idxs, output_format=fmt, apply_deskew=False)

        results: list[OCRResult] = []
        vis_texts_all: list[str | None] = []
        if len(batches) == 1:
            vis_batch = _vision_batch(batches[0][0], batches[0][1])
            vis_texts_all.extend(getattr(v, "text", None) for v in vis_batch)
            results = self._resolve_auto_batch(
                batches[0][0],
                batches[0][1],
                vis_batch,
                output_format=fmt,
                table_mode=tmode,
                batch_size=bs,
                native_pdf_texts=native_pdf_texts,
                deskew_already_applied=deskew_active,
            )
            return results, eff_sources, vis_texts_all

        with ThreadPoolExecutor(max_workers=1) as pool:
            cur_vis = _vision_batch(batches[0][0], batches[0][1])
            for b_idx, (b_srcs, b_idxs) in enumerate(batches):
                next_future: Future[list[OCRResult]] | None = None
                if b_idx + 1 < len(batches):
                    nb_srcs, nb_idxs = batches[b_idx + 1]
                    next_future = pool.submit(_vision_batch, nb_srcs, nb_idxs)
                vis_texts_all.extend(getattr(v, "text", None) for v in cur_vis)
                results.extend(
                    self._resolve_auto_batch(
                        b_srcs,
                        b_idxs,
                        cur_vis,
                        output_format=fmt,
                        table_mode=tmode,
                        batch_size=bs,
                        native_pdf_texts=native_pdf_texts,
                        deskew_already_applied=deskew_active,
                    )
                )
                if next_future is not None:
                    cur_vis = next_future.result()
        return results, eff_sources, vis_texts_all

    def ocr_images(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        page_indices: Sequence[int] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        batch_size: int = 16,
        native_pdf_texts: Mapping[int, str] | None = None,
        _run_qwen4_escalation: bool = True,
    ) -> list[OCRResult]:
        """Run OCR across multiple images, parallelizing ANE pre-analysis and batching VLM escalation."""
        results, eff_sources, vis_texts_all = self._ocr_images_core(
            sources,
            page_indices=page_indices,
            output_format=output_format,
            table_mode=table_mode,
            batch_size=batch_size,
            native_pdf_texts=native_pdf_texts,
        )
        if not results or self.backend == "apple-vision" or not _run_qwen4_escalation:
            return results
        return self._maybe_escalate_qwen4_pages(results, eff_sources, vision_texts=vis_texts_all)

    def _dispatch_escalated_vlm(
        self,
        esc_srcs: Sequence[str | Path | Image.Image | np.ndarray],
        esc_idxs: Sequence[int],
        esc_vis: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
        native_pdf_texts: Mapping[int, str] | None = None,
        deskew_override: bool | None = None,
    ) -> list[OCRResult]:
        """Run opt-in region routing on mixed prose+table pages, then batch remaining pages through Ovis."""
        if not esc_srcs:
            return []
        eff_bs = max(1, int(batch_size)) if batch_size is not None else max(1, len(esc_srcs))
        out: list[OCRResult | None] = [None] * len(esc_srcs)
        rem_pos: list[int] = list(range(len(esc_srcs)))
        rem_srcs: list[str | Path | Image.Image | np.ndarray] = list(esc_srcs)
        rem_idxs: list[int] = [int(i) for i in esc_idxs]
        rem_vis: list[OCRResult] = list(esc_vis)

        if self.region_routing and output_format == "markdown":
            routed_map = self._try_region_route_pages(
                rem_srcs,
                rem_idxs,
                rem_vis,
                output_format=output_format,
                table_mode=table_mode,
                batch_size=eff_bs,
            )
            if routed_map:
                next_pos: list[int] = []
                next_srcs: list[str | Path | Image.Image | np.ndarray] = []
                next_idxs: list[int] = []
                next_vis: list[OCRResult] = []
                for local_i, (orig_pos, src, idx, v_res) in enumerate(
                    zip(rem_pos, rem_srcs, rem_idxs, rem_vis)
                ):
                    if local_i in routed_map:
                        out[orig_pos] = routed_map[local_i]
                    else:
                        next_pos.append(orig_pos)
                        next_srcs.append(src)
                        next_idxs.append(idx)
                        next_vis.append(v_res)
                rem_pos, rem_srcs, rem_idxs, rem_vis = next_pos, next_srcs, next_idxs, next_vis

        if rem_srcs:
            esc_nat = [native_pdf_texts.get(int(idx)) for idx in rem_idxs] if native_pdf_texts else None
            vlm_results = self._run_ovis_batch(
                rem_srcs,
                page_indices=rem_idxs,
                output_format=output_format,
                table_mode=table_mode,
                pre_analyses=rem_vis,
                native_pdf_texts=esc_nat,
                batch_size=min(eff_bs, len(rem_srcs)),
                deskew_override=deskew_override,
            )
            for orig_pos, vlm_res in zip(rem_pos, vlm_results):
                out[orig_pos] = vlm_res

        return [r for r in out if r is not None]

    def _resolve_auto_batch(
        self,
        batch_srcs: Sequence[str | Path | Image.Image | np.ndarray],
        batch_idxs: Sequence[int],
        vision_results: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
        native_pdf_texts: Mapping[int, str] | None = None,
        deskew_already_applied: bool = False,
    ) -> list[OCRResult]:
        resolved: list[OCRResult | None] = [None] * len(batch_srcs)
        esc_pos: list[int] = []
        esc_srcs: list[str | Path | Image.Image | np.ndarray] = []
        esc_idxs: list[int] = []
        esc_vis: list[OCRResult] = []

        for pos, (src, idx, v_res) in enumerate(zip(batch_srcs, batch_idxs, vision_results)):
            if v_res.analysis is not None and v_res.analysis.needs_vlm:
                esc_pos.append(pos)
                esc_srcs.append(src)
                esc_idxs.append(idx)
                esc_vis.append(v_res)
            else:
                resolved[pos] = v_res

        if esc_srcs:
            esc_outs = self._dispatch_escalated_vlm(
                esc_srcs,
                esc_idxs,
                esc_vis,
                output_format=output_format,
                table_mode=table_mode,
                batch_size=batch_size,
                native_pdf_texts=native_pdf_texts,
                deskew_override=False if deskew_already_applied else None,
            )
            for pos, vlm_res in zip(esc_pos, esc_outs):
                resolved[pos] = vlm_res

        return [r for r in resolved if r is not None]

    def _build_native_result(
        self,
        page: RenderedPDFPage,
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        inspect_ms: float,
        native_analysis: PageAnalysis | None = None,
    ) -> OCRResult:
        t0 = time.perf_counter()
        sanitized_lines = _sanitize_lines_for_order(page.lines) if page.lines else []
        use_ordered_lines = bool(sanitized_lines) and (
            (native_analysis is not None and native_analysis.estimated_columns >= 2)
            or _has_multi_column_native_lines(sanitized_lines)
        )
        if use_ordered_lines:
            ordered_lines = tuple(_xy_cut_order(sanitized_lines))
            raw_text = _reconstruct_ordered_native_text(ordered_lines)
        else:
            ordered_lines = tuple(sanitized_lines)
            raw_text = strip_invisible(page.native_text)
        hygiene = check_text_hygiene(raw_text, min_alpha_chars=1)
        validation = None
        native_furniture: list[str] = []
        if output_format == "markdown":
            text_for_md = raw_text
            retained_edges: list[str] = []
            if len([ln for ln in text_for_md.splitlines() if ln.strip()]) >= 2:
                body = strip_running_headers_footers(
                    text_for_md,
                    vision_lines=ordered_lines,
                    dropped=native_furniture if self.strip_headers_footers else retained_edges,
                    pre_reflow=True,
                )
                if self.strip_headers_footers:
                    text_for_md = body
            rendered = _format_native_pdf_markdown(text_for_md, table_mode=table_mode, retained_edges=retained_edges)
            validation = validate_markdown(rendered, allow_html_tables=(table_mode in ("html", "hybrid")))
        else:
            rendered = raw_text
        post_ms = (time.perf_counter() - t0) * 1000.0
        meta: dict[str, Any] = {
            "native_char_count": page.native_char_count,
            "native_body_char_count": (
                page.native_body_char_count
                if page.native_body_char_count is not None
                else page.native_char_count
            ),
            "native_control_char_count": page.native_control_char_count,
            "image_count": page.image_count,
            "path_count": page.path_count,
            "native_garbled_ratio": page.native_garbled_ratio,
            "native_hygiene_usable": hygiene.is_usable,
            "native_reading_order_reordered": use_ordered_lines,
            "width_pt": page.width_pt,
            "height_pt": page.height_pt,
        }
        if native_furniture:
            meta["stripped_furniture"] = native_furniture
        if not hygiene.is_usable and hygiene.reason is not None:
            meta["native_hygiene_reason"] = hygiene.reason
        if native_analysis is not None:
            meta["native_estimated_columns"] = int(native_analysis.estimated_columns)
            meta["native_table_score"] = float(native_analysis.table_score)
        return OCRResult(
            text=rendered,
            raw_text=raw_text,
            initial_raw_text=page.native_text,
            backend_used="native",
            page_index=page.page_index,
            output_format=output_format,
            table_mode=table_mode,
            lines=ordered_lines,
            markdown_validation=validation,
            timings=OCRTimings(
                preprocess_ms=inspect_ms,
                postprocess_ms=post_ms,
                total_ms=inspect_ms + post_ms,
            ),
            metadata=meta,
        )

    def _render_pdf_subset(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        page_indices: Sequence[int] | None,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
    ) -> tuple[list[Image.Image], list[int], float]:
        """Rasterize selected PDF pages at `dpi` (capped by `max_pixels`) and return `(images, page_indices, per_page_ms)`."""
        t_ren0 = time.perf_counter()
        render_kw: dict[str, Any] = {
            "dpi": int(dpi),
            "page_indices": page_indices,
            "include_native_text": False,
        }
        if max_pixels != DEFAULT_MAX_PDF_PIXELS:
            render_kw["max_pixels"] = max_pixels
        rendered_pages = render_pdf_pages(pdf_path, **render_kw)
        ren_ms = (time.perf_counter() - t_ren0) * 1000.0
        if not rendered_pages:
            return [], [], 0.0
        per_page_ren = ren_ms / len(rendered_pages)
        imgs: list[Image.Image] = []
        img_idxs: list[int] = []
        for rp in rendered_pages:
            if rp.image is None:
                raise RuntimeError(f"Failed to rasterize page {rp.page_index} of {pdf_path}")
            imgs.append(rp.image)
            img_idxs.append(rp.page_index)
        return imgs, img_idxs, per_page_ren

    @staticmethod
    def _fold_pdf_overhead(
        result: OCRResult,
        *,
        preprocess_extra_ms: float = 0.0,
        triage_dpi: int | None = None,
    ) -> OCRResult:
        extra = float(preprocess_extra_ms)
        updated_timings = (
            replace(
                result.timings,
                preprocess_ms=float(result.timings.preprocess_ms) + extra,
                total_ms=float(result.timings.total_ms) + extra,
            )
            if extra != 0.0
            else result.timings
        )
        if triage_dpi is None:
            return replace(result, timings=updated_timings)
        updated_meta = dict(result.metadata)
        updated_meta["triage_dpi"] = int(triage_dpi)
        return replace(result, timings=updated_timings, metadata=updated_meta)

    def _maybe_escalate_low_confidence_pdf_pages(
        self,
        pdf_path: str | Path,
        results: Sequence[OCRResult],
        *,
        base_dpi: int,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        max_pixels: int | None,
        native_pdf_texts: Mapping[int, str] | None = None,
        vision_texts: Mapping[int, str] | None = None,
        pdf_owner: PDFiumRenderOwner | None = None,
    ) -> list[OCRResult]:
        """Opt-in (`confidence_escalate_dpi` set): re-render flagged low-confidence VLM pages at higher DPI.

        Uses `mean_logprob < confidence_escalate_threshold` plus zero-overhead localized
        `min_window_margin < confidence_escalate_min_window_margin` (`fs-iz0d`: `+18.2 pp`
        all-error recall and `+50.0 pp` confident-error recall on disjoint `N=68` at `0/40` new
        clean FPs), plus strictly opt-in `confidence_escalate_word_disagree` (default `None`).
        """
        esc_dpi = getattr(self, "confidence_escalate_dpi", None)
        if esc_dpi is None or int(esc_dpi) <= int(base_dpi) or not results:
            return list(results)
        thresh = float(getattr(self, "confidence_escalate_threshold", -0.15))
        min_wm_thresh_raw = getattr(
            self,
            "confidence_escalate_min_window_margin",
            DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
        )
        min_wm_thresh = float(min_wm_thresh_raw) if min_wm_thresh_raw is not None else None
        wd_thresh_raw = getattr(self, "confidence_escalate_word_disagree", None)
        wd_thresh = float(wd_thresh_raw) if wd_thresh_raw is not None else None

        conformal_rule = getattr(self, "conformal_escalation_rule", None)
        conformal_decisions = (
            self._evaluate_conformal_rule_batch(conformal_rule, results)[0]
            if conformal_rule is not None
            else None
        )
        flagged_pos: list[int] = []
        flagged_idxs: list[int] = []
        prior_info: dict[int, dict[str, Any]] = {}
        for pos, r in enumerate(results):
            if conformal_rule is not None:
                assert conformal_decisions is not None
                dec = conformal_decisions[pos]
                if not dec.evaluated or not dec.should_escalate:
                    continue
                conf = r.metadata.get("logprob_confidence")
                mean_lp = (
                    float(conf.get("mean_logprob", 0.0))
                    if isinstance(conf, Mapping) and conf.get("mean_logprob") is not None
                    else 0.0
                )
                flagged_pos.append(pos)
                flagged_idxs.append(int(r.page_index))
                info_i: dict[str, Any] = {
                    "reason": dec.reason,
                    "prior_mean_logprob": mean_lp,
                    "conformal_escalation": dec.to_dict(),
                }
                if dec.min_window_margin is not None:
                    info_i["prior_min_window_margin"] = dec.min_window_margin
                if dec.min_window_margin_cutoff is not None:
                    info_i["threshold_min_window_margin"] = dec.min_window_margin_cutoff
                prior_info[pos] = info_i
                continue
            conf = r.metadata.get("logprob_confidence")
            if not (
                str(r.backend_used).startswith("ovis:")
                and isinstance(conf, Mapping)
                and int(conf.get("n_tokens", 0)) > 0
            ):
                continue
            mean_lp = float(conf.get("mean_logprob", 0.0))
            min_wm_raw = conf.get("min_window_margin")
            min_wm = float(min_wm_raw) if min_wm_raw is not None else None

            reason: str | None = None
            prior_wd: float | None = None
            if math.isfinite(mean_lp) and mean_lp < thresh:
                reason = f"mean_logprob={mean_lp:.4f}<{thresh:.2f}"
            elif (
                min_wm_thresh is not None
                and min_wm is not None
                and math.isfinite(min_wm)
                and min_wm < min_wm_thresh
            ):
                reason = f"min_window_margin={min_wm:.2f}<{min_wm_thresh:.2f}"
            elif wd_thresh is not None:
                v_txt = vision_texts.get(int(r.page_index)) if vision_texts is not None else None
                if v_txt is None and r.lines:
                    v_txt = "\n".join(str(ln.text) for ln in r.lines if ln.text)
                prior_wd = _compute_vision_ovis_word_disagreement(v_txt, r.text)
                if prior_wd is not None and math.isfinite(prior_wd) and prior_wd > wd_thresh:
                    reason = f"word_disagree={prior_wd:.4f}>{wd_thresh:.2f}"

            if reason is not None:
                flagged_pos.append(pos)
                flagged_idxs.append(int(r.page_index))
                info_i: dict[str, Any] = {
                    "reason": reason,
                    "prior_mean_logprob": mean_lp,
                }
                if min_wm is not None and math.isfinite(min_wm):
                    info_i["prior_min_window_margin"] = min_wm
                if min_wm_thresh is not None:
                    info_i["threshold_min_window_margin"] = min_wm_thresh
                if prior_wd is not None:
                    info_i["prior_word_disagree"] = round(prior_wd, 6)
                if wd_thresh is not None:
                    info_i["threshold_word_disagree"] = wd_thresh
                prior_info[pos] = info_i
        if not flagged_pos:
            return list(results)

        if pdf_owner is not None:
            hi_imgs, hi_idxs, total_hi_ms = pdf_owner.render_pages(
                flagged_idxs,
                dpi=int(esc_dpi),
                max_pixels=max_pixels,
            )
            per_page_hi = total_hi_ms / max(1, len(hi_imgs))
        else:
            hi_imgs, hi_idxs, per_page_hi = self._render_pdf_subset(
                pdf_path,
                dpi=int(esc_dpi),
                page_indices=flagged_idxs,
                max_pixels=max_pixels,
            )
        try:
            nat_seq = [native_pdf_texts.get(idx) for idx in hi_idxs] if native_pdf_texts is not None else None
            retried = self._run_ovis_batch(
                hi_imgs,
                page_indices=hi_idxs,
                output_format=output_format,
                table_mode=table_mode,
                native_pdf_texts=nat_seq,
                batch_size=max(1, int(batch_size)),
                crop_margins_override=False,
                adaptive_resolution_override=False,
            )
        finally:
            self._close_images_safe(hi_imgs)
        out = list(results)
        retry_by_idx = {int(r.page_index): r for r in retried}
        for pos, idx in zip(flagged_pos, flagged_idxs):
            new_r = retry_by_idx.get(idx)
            if new_r is None:
                continue
            prev_r = out[pos]
            merged_timings = replace(
                new_r.timings,
                preprocess_ms=round(float(prev_r.timings.preprocess_ms) + float(new_r.timings.preprocess_ms) + per_page_hi, 3),
                apple_vision_ms=round(float(prev_r.timings.apple_vision_ms), 3),
                vit_ms=round(float(prev_r.timings.vit_ms) + float(new_r.timings.vit_ms), 3),
                prefill_ms=round(float(prev_r.timings.prefill_ms) + float(new_r.timings.prefill_ms), 3),
                decode_ms=round(float(prev_r.timings.decode_ms) + float(new_r.timings.decode_ms), 3),
                total_ms=round(float(prev_r.timings.total_ms) + float(new_r.timings.total_ms) + per_page_hi, 3),
                peak_memory_gb=round(max(float(prev_r.timings.peak_memory_gb), float(new_r.timings.peak_memory_gb)), 4),
            )
            meta = dict(new_r.metadata)
            if conformal_rule is not None:
                meta["confidence_escalation"] = {
                    "triggered": True,
                    "base_dpi": int(base_dpi),
                    "escalate_dpi": int(esc_dpi),
                    "conformal_target_unescalated_risk": conformal_rule.alpha,
                    "conformal_guarantee": conformal_rule.guarantee_type,
                    "conformal_risk_semantics": conformal_rule.risk_semantics,
                    "conformal_delta": conformal_rule.delta,
                    "conformal_min_window_margin_cutoff": conformal_rule.finite_min_window_margin_cutoff,
                    "conformal_threshold_kind": conformal_rule.threshold_kind,
                    **prior_info[pos],
                }
            else:
                meta["confidence_escalation"] = {
                    "triggered": True,
                    "base_dpi": int(base_dpi),
                    "escalate_dpi": int(esc_dpi),
                    "threshold_mean_logprob": thresh,
                    **prior_info[pos],
                }
            out[pos] = prev_r.replaced_by(replace(new_r, timings=merged_timings, metadata=meta), "confidence_escalation")
        return out

    def _prepare_auto_images(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
    ) -> tuple[list[str | Path | Image.Image | np.ndarray], bool]:
        """Apply configured upfront deskew and faded-scan normalization once before Vision/VLM."""
        deskew_active = self.deskew != "off"
        eff: list[Any] = (
            [self._maybe_deskew_source(src)[0] for src in sources] if deskew_active else list(sources)
        )
        if self.normalize_faded_scans:
            eff = [self._maybe_normalize_faded_source(src)[0] for src in eff]
        return eff, deskew_active

    def _apply_adaptive_pdf_upscale(
        self,
        pdf_path: str | Path,
        imgs: list[Any],
        idxs: Sequence[int],
        vis_results: list[OCRResult],
        *,
        base_dpi: int,
        output_format: OutputFormat,
        max_pixels: int | None,
        apply_pre_filters: bool,
        pdf_owner: PDFiumRenderOwner | None = None,
    ) -> tuple[list[Any], list[OCRResult], dict[int, int], dict[int, float]]:
        """Re-render only escalated tiny-print dense PDF pages at adaptive high DPI and refresh Vision."""
        out_imgs = list(imgs)
        out_vis = list(vis_results)
        upscale_dpis: dict[int, int] = {}
        extra_ms_by_idx: dict[int, float] = {}
        if not self.adaptive_resolution:
            return out_imgs, out_vis, upscale_dpis, extra_ms_by_idx

        px_budget = min(int(max_pixels), 3_145_728) if max_pixels is not None else 3_145_728
        for pos, (im, idx, v_res) in enumerate(zip(out_imgs, idxs, out_vis)):
            an = getattr(v_res, "analysis", None)
            if an is None or not getattr(an, "needs_vlm", False):
                continue
            if not hasattr(im, "size"):
                continue
            up_dpi = compute_adaptive_upscale_dpi(
                an,
                im.size,
                base_dpi=int(base_dpi),
                max_pixels=px_budget,
            )
            if up_dpi is None:
                continue
            if pdf_owner is not None:
                hi_im_list, _hi_idxs, up_ren_ms = pdf_owner.render_pages(
                    [int(idx)],
                    dpi=int(up_dpi),
                    max_pixels=max_pixels,
                )
            else:
                hi_im_list, _hi_idxs, up_ren_ms = self._render_pdf_subset(
                    pdf_path,
                    dpi=int(up_dpi),
                    page_indices=[int(idx)],
                    max_pixels=max_pixels,
                )
            if not hi_im_list:
                continue
            hi_im = hi_im_list[0]
            if apply_pre_filters:
                hi_list, _ = self._prepare_auto_images([hi_im])
                if hi_list[0] is not hi_im and isinstance(hi_im, Image.Image):
                    hi_im.close()
                hi_im = hi_list[0]
            refreshed = self._run_vision_batch(
                [hi_im],
                [int(idx)],
                output_format=output_format,
                apply_deskew=False if apply_pre_filters else True,
                apply_faded_norm=False if apply_pre_filters else True,
            )
            old_im = out_imgs[pos]
            if pdf_owner is not None and old_im is not hi_im and isinstance(old_im, Image.Image):
                old_im.close()
            out_imgs[pos] = hi_im
            if refreshed:
                out_vis[pos] = v_res.replaced_by(refreshed[0], "adaptive_upscale")
            upscale_dpis[int(idx)] = int(up_dpi)
            extra_ms_by_idx[int(idx)] = float(up_ren_ms)
        return out_imgs, out_vis, upscale_dpis, extra_ms_by_idx

    def _should_stream_raster_pdf(
        self,
        pdf_path: str | Path,
        *,
        stream_pdf: bool,
        page_indices: Sequence[int] | None,
        eff_triage: int | None,
        batch_size: int,
    ) -> bool:
        """Gate bounded 3-stage PDF streaming (`fs-hrag`), preserving test monkeypatches and single-wave bypass."""
        if not stream_pdf:
            return False
        # Gate low-DPI triage off streaming: serial low-DPI triage is already ~9x smaller in RAM and
        # avoids cross-wave adaptive-resolution batch regrouping / E2E overhead.
        if eff_triage is not None:
            return False
        env_flag = os.environ.get("FAST_OCR_STREAM_PDF", "").strip().lower()
        if env_flag in ("0", "false", "no", "off"):
            return False
        if "_render_pdf_subset" in self.__dict__:
            return False
        if type(self)._render_pdf_subset is not AutoOCRPipeline._render_pdf_subset:
            return False
        if render_pdf_pages is not _DEFAULT_RENDER_PDF_PAGES:
            return False
        if not Path(pdf_path).expanduser().is_file():
            return False
        if page_indices is not None:
            n_req = len(page_indices)
            if n_req <= 1:
                return False
            if n_req <= max(1, min(int(batch_size), 4)):
                return False
        return True

    @staticmethod
    def _attach_page_text_hygiene(res: OCRResult) -> OCRResult:
        if "text_hygiene" in res.metadata:
            return res
        meta = dict(res.metadata)
        meta["text_hygiene"] = check_text_hygiene(res.text, min_alpha_chars=1).to_dict()
        return replace(res, metadata=meta)

    def _has_deferred_pdf_escalation(self, base_dpi: int) -> bool:
        esc_dpi = getattr(self, "confidence_escalate_dpi", None)
        has_conf_esc = esc_dpi is not None and int(esc_dpi) > int(base_dpi)
        return bool(has_conf_esc or self.escalate_qwen4 or self.conformal_escalation_rule is not None)

    @staticmethod
    def _close_images_safe(imgs: Sequence[Any]) -> None:
        for im in imgs:
            if isinstance(im, Image.Image):
                try:
                    im.close()
                except Exception:
                    pass

    def _finalize_stream_qwen4(
        self,
        owner: PDFiumRenderOwner,
        results: list[OCRResult],
        *,
        dpi: int,
        max_pixels: int | None,
        upscale_dpis: Mapping[int, int],
        apply_pre_filters: bool,
        vision_texts: Sequence[str | None] | None,
        batch_size: int = 8,
    ) -> list[OCRResult]:
        """Run optional conformal annotation or bounded `O(B)` on-demand Qwen4 re-render without holding full-doc images."""
        if not results or self.backend == "apple-vision":
            return results
        if not self.escalate_qwen4:
            if self.conformal_escalation_rule is None:
                return results
            return self._maybe_escalate_qwen4_pages(results, [], vision_texts=vision_texts)

        flagged_positions: list[int] = []
        pre_decisions: list[Any] | None = None
        pre_sdr: Any | None = None
        if self.conformal_escalation_rule is not None:
            pre_decisions, pre_sdr = self._evaluate_conformal_rule_batch(
                self.conformal_escalation_rule, results
            )
            for pos, dec in enumerate(pre_decisions):
                if dec.should_escalate:
                    flagged_positions.append(pos)
        else:
            for pos, res in enumerate(results):
                v_txt = vision_texts[pos] if (vision_texts is not None and pos < len(vision_texts)) else None
                do_esc, _reason = should_escalate_ocr_result(
                    res,
                    low_conf_threshold=self.qwen4_low_conf_threshold,
                    mean_margin_threshold=self.qwen4_mean_margin_threshold,
                    min_window_margin_threshold=self.qwen4_min_window_margin_threshold,
                    vision_text=v_txt,
                    word_disagree_threshold=self.qwen4_word_disagree_threshold,
                )
                if do_esc:
                    flagged_positions.append(pos)

        if not flagged_positions:
            return self._maybe_escalate_qwen4_pages(
                results,
                [None] * len(results),  # type: ignore[arg-type]
                vision_texts=vision_texts,
            )

        wave_cap = max(1, int(batch_size))

        def _render_flagged_page(pos: int) -> Any:
            pg_idx = int(results[pos].page_index)
            pg_dpi = int(upscale_dpis.get(pg_idx, dpi))
            imgs_i, _idxs_i, _ms_i = owner.render_pages([pg_idx], dpi=pg_dpi, max_pixels=max_pixels)
            im: Any = imgs_i[0] if imgs_i else None
            if im is not None and apply_pre_filters:
                prep_i, _ = self._prepare_auto_images([im])
                if prep_i[0] is not im and isinstance(im, Image.Image):
                    im.close()
                im = prep_i[0]
            return im

        if len(flagged_positions) <= wave_cap:
            re_sources: list[Any] = [None] * len(results)
            opened: list[Image.Image] = []
            try:
                for pos in flagged_positions:
                    im = _render_flagged_page(pos)
                    if isinstance(im, Image.Image):
                        opened.append(im)
                    re_sources[pos] = im
                return self._maybe_escalate_qwen4_pages(results, re_sources, vision_texts=vision_texts)
            finally:
                self._close_images_safe(opened)

        # Match `execute_vlm_escalation_wave` subprocess-isolation resolution (`vlm_escalation.py`):
        # when isolated, stage flagged pages as PNGs in a TemporaryDirectory (closing each PIL image
        # immediately -> O(1) parent RAM) so Qwen4-35B-A3B loads once instead of once per chunk, and
        # full-document summaries/indices remain exact without chunk remapping.
        if self._qwen4_engine_factory is None or isinstance(self._qwen4_engine_factory, str):
            eff_isolate = True if self.qwen4_subprocess_isolate is None else bool(self.qwen4_subprocess_isolate)
        else:
            eff_isolate = self.qwen4_subprocess_isolate is True

        if eff_isolate:
            with tempfile.TemporaryDirectory(prefix="fast_ocr_qwen4_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                re_sources = [None] * len(results)
                for pos in flagged_positions:
                    im = _render_flagged_page(pos)
                    if im is None:
                        continue
                    pil_to_close: list[Image.Image] = []
                    try:
                        if isinstance(im, Image.Image):
                            pil_to_close.append(im)
                            pil_im = im
                        elif isinstance(im, np.ndarray):
                            pil_im = Image.fromarray(im)
                            pil_to_close.append(pil_im)
                        else:
                            re_sources[pos] = im
                            continue
                        png_path = tmp_root / f"page_{pos:05d}.png"
                        pil_im.save(png_path, format="PNG")
                        re_sources[pos] = png_path
                    finally:
                        self._close_images_safe(pil_to_close)
                return self._maybe_escalate_qwen4_pages(results, re_sources, vision_texts=vision_texts)

        # Non-isolated fallback when > batch_size pages are flagged: keep strictly <= wave_cap PIL
        # images in memory per chunk (note: `_maybe_escalate_qwen4_pages` may reload an in-process
        # Qwen4 engine per chunk; use `qwen4_subprocess_isolate=True` for single-load PNG staging),
        # and aggregate summaries with chunk-local-to-document index remapping.
        sum_time_keys = ("worker_wall_sec", "worker_load_sec", "worker_infer_sec", "spawn_ipc_overhead_sec")
        max_mem_keys = ("worker_peak_phys_mb", "worker_phys_mb", "worker_rss_mb")

        def _merge_summary(
            acc: dict[str, Any] | None,
            sub: Mapping[str, Any] | None,
            pos_map: Sequence[int],
            total_pages: int,
        ) -> dict[str, Any] | None:
            if not isinstance(sub, Mapping):
                return acc
            cur: dict[str, Any] = {} if acc is None else dict(acc)
            cur["total_pages"] = int(total_pages)
            if "ovis_pages" in sub and sub["ovis_pages"] is not None:
                cur["ovis_pages"] = int(cur.get("ovis_pages", 0)) + int(sub["ovis_pages"])
            if "escalated_indices" in sub and sub["escalated_indices"] is not None:
                prev_idxs = {int(i) for i in cur.get("escalated_indices", ())}
                for local_i in sub["escalated_indices"]:
                    li = int(local_i)
                    prev_idxs.add(int(pos_map[li]) if 0 <= li < len(pos_map) else li)
                cur["escalated_indices"] = sorted(prev_idxs)
                cur["escalated_count"] = len(cur["escalated_indices"])
            elif "escalated_count" in sub and sub["escalated_count"] is not None:
                cur["escalated_count"] = int(cur.get("escalated_count", 0)) + int(sub["escalated_count"])
            if "reasons" in sub and isinstance(sub["reasons"], Mapping):
                prev_reasons: dict[int, Any] = dict(cur.get("reasons", {}))
                for local_k, reason_val in sub["reasons"].items():
                    li = int(local_k)
                    doc_i = int(pos_map[li]) if 0 <= li < len(pos_map) else li
                    prev_reasons[doc_i] = reason_val
                cur["reasons"] = prev_reasons
            if "conformal" in sub and sub["conformal"] is not None:
                cur["conformal"] = sub["conformal"]
            for tk in sum_time_keys:
                if tk in sub and sub[tk] is not None:
                    cur[tk] = round(float(cur.get(tk, 0.0)) + float(sub[tk]), 4)
            for mk in max_mem_keys:
                if mk in sub and sub[mk] is not None:
                    cur[mk] = max(float(cur.get(mk, 0.0)), float(sub[mk]))
            if "batched" in sub:
                cur["batched"] = bool(cur.get("batched", False)) or bool(sub["batched"])
            if "batch_size" in sub and sub["batch_size"] is not None:
                cur["batch_size"] = max(int(cur.get("batch_size", 0)), int(sub["batch_size"]))
            handled = {
                "total_pages", "ovis_pages", "escalated_indices", "escalated_count",
                "reasons", "conformal", "batched", "batch_size", *sum_time_keys, *max_mem_keys,
            }
            for k, v in sub.items():
                if k not in handled:
                    cur[k] = v
            return cur

        out = list(results)
        total_pages = len(out)
        flagged_set = set(flagged_positions)
        merged_conf: dict[str, Any] | None = None
        merged_qwen: dict[str, Any] | None = None
        is_batch_score_sdr = (
            self.conformal_escalation_rule is not None
            and getattr(self.conformal_escalation_rule, "guarantee_type", None) == "score_sdr_ebh"
            and pre_decisions is not None
        )
        # First annotate unflagged pages if conformal rule is active.
        unflagged = [p for p in range(total_pages) if p not in flagged_set]
        if unflagged and self.conformal_escalation_rule is not None:
            if is_batch_score_sdr:
                assert pre_decisions is not None
                un_ovis = 0
                for p in unflagged:
                    dec_p = pre_decisions[p]
                    if dec_p.evaluated:
                        un_ovis += 1
                        meta_p = dict(out[p].metadata)
                        meta_p["conformal_escalation"] = dec_p.to_dict()
                        out[p] = replace(out[p], metadata=meta_p)
                un_summary: dict[str, Any] = {
                    "total_pages": len(unflagged),
                    "ovis_pages": un_ovis,
                    "escalated_count": 0,
                    "escalated_indices": [],
                    "reasons": {},
                    "conformal": self.conformal_escalation_rule.summary_dict(),
                }
                merged_conf = _merge_summary(merged_conf, un_summary, unflagged, total_pages)
                merged_qwen = _merge_summary(merged_qwen, un_summary, unflagged, total_pages)
            else:
                un_res = [out[p] for p in unflagged]
                un_vis = [vision_texts[p] for p in unflagged] if vision_texts is not None else None
                self.last_conformal_escalation_summary = None
                self.last_qwen4_escalation_summary = None
                ann_un = self._maybe_escalate_qwen4_pages(un_res, [None] * len(un_res), vision_texts=un_vis)  # type: ignore[arg-type]
                merged_conf = _merge_summary(merged_conf, self.last_conformal_escalation_summary, unflagged, total_pages)
                merged_qwen = _merge_summary(merged_qwen, self.last_qwen4_escalation_summary, unflagged, total_pages)
                for p, r in zip(unflagged, ann_un):
                    out[p] = r
        for start in range(0, len(flagged_positions), wave_cap):
            chunk_pos = flagged_positions[start : start + wave_cap]
            chunk_res = [out[p] for p in chunk_pos]
            chunk_vis = [vision_texts[p] for p in chunk_pos] if vision_texts is not None else None
            chunk_srcs: list[Any] = []
            opened = []
            try:
                for p in chunk_pos:
                    im = _render_flagged_page(p)
                    if isinstance(im, Image.Image):
                        opened.append(im)
                    chunk_srcs.append(im)
                self.last_conformal_escalation_summary = None
                self.last_qwen4_escalation_summary = None
                if is_batch_score_sdr:
                    assert pre_decisions is not None
                    upd = self._run_conformal_escalation_and_qwen4(
                        chunk_res,
                        chunk_srcs,
                        vision_texts=chunk_vis,
                        _precomputed_decisions=[pre_decisions[p] for p in chunk_pos],
                        _precomputed_sdr=None,
                    )
                else:
                    upd = self._maybe_escalate_qwen4_pages(chunk_res, chunk_srcs, vision_texts=chunk_vis)
                merged_conf = _merge_summary(merged_conf, self.last_conformal_escalation_summary, chunk_pos, total_pages)
                merged_qwen = _merge_summary(merged_qwen, self.last_qwen4_escalation_summary, chunk_pos, total_pages)
                for p, r in zip(chunk_pos, upd):
                    out[p] = r
            finally:
                self._close_images_safe(opened)
        if is_batch_score_sdr and pre_sdr is not None:
            sdr_dict = pre_sdr.to_dict()
            if merged_conf is not None:
                merged_conf["score_sdr_batch"] = sdr_dict
            if merged_qwen is not None:
                merged_qwen["score_sdr_batch"] = sdr_dict
        if merged_conf is not None:
            self.last_conformal_escalation_summary = merged_conf
        if merged_qwen is not None:
            self.last_qwen4_escalation_summary = merged_qwen
        return out

    def _run_raster_pdf_streaming(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        page_indices: Sequence[int] | None,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        max_pixels: int | None,
        native_pdf_texts: Mapping[int, str] | None,
        on_page_done: Callable[[OCRResult], None] | None,
    ) -> list[OCRResult]:
        """Bounded 3-stage token-capped streaming PDF pipeline (`eff_triage is None`, `fs-hrag`).

        Stage-0 (single-owner PDFium + concurrent vImage prep) ->
        Stage-1 (ANE Vision ProcessPool micro-waves, immediately freeing non-escalated images) ->
        Stage-2 (GPU VLM in exact sequential `batch_size` waves preserving `SessionSuffixTree` parity).
        """
        t_start = time.perf_counter()
        bs = max(1, int(batch_size))

        with PDFiumRenderOwner(pdf_path) as owner:
            n_doc = owner.page_count()
            indices = list(range(n_doc)) if page_indices is None else [int(i) for i in page_indices]
            n_total = len(indices)
            if n_total == 0:
                self.last_pdf_stream_stats = {
                    "streamed": False,
                    "reason": "empty",
                    "triage_dpi": None,
                    "n_pages": 0,
                    "batch_size": bs,
                    "token_cap": 0,
                    "peak_live_images": 0,
                    "owner_thread_id": owner.owner_thread_id,
                    "first_page_ready_ms": 0.0,
                    "escalated_pages": 0,
                }
                return []

            # Single small-wave bypass: zero thread/queue overhead on single-page or <= min(bs, 4) PDFs.
            if n_total <= max(1, min(bs, 4)):
                imgs, img_idxs, total_ren_ms = owner.render_pages(indices, dpi=int(dpi), max_pixels=max_pixels)
                per_page_ren = total_ren_ms / max(1, len(imgs))
                peak_live = len(imgs)
                upscale_dpis: dict[int, int] = {}
                extra_ms: dict[int, float] = {}
                vis_texts: list[str | None] | None = None
                try:
                    if self.backend == "apple-vision":
                        ocr_outs = self._run_vision_batch(imgs, img_idxs, output_format=output_format)
                    elif self.backend == "ovis":
                        nat_seq = [native_pdf_texts.get(int(idx)) for idx in img_idxs] if native_pdf_texts else None
                        ocr_outs = self._run_ovis_batch(
                            imgs,
                            page_indices=img_idxs,
                            output_format=output_format,
                            table_mode=table_mode,
                            native_pdf_texts=nat_seq,
                            batch_size=bs,
                        )
                    else:
                        eff_imgs, deskew_active = self._prepare_auto_images(imgs)
                        for raw_im, eff_im in zip(imgs, eff_imgs):
                            if eff_im is not raw_im and isinstance(raw_im, Image.Image):
                                raw_im.close()
                        imgs = eff_imgs
                        vis_results = self._run_vision_batch(
                            imgs, img_idxs, output_format=output_format, apply_deskew=False, apply_faded_norm=False,
                        )
                        if self.adaptive_resolution:
                            imgs, vis_results, upscale_dpis, extra_ms = self._apply_adaptive_pdf_upscale(
                                pdf_path, imgs, img_idxs, vis_results,
                                base_dpi=int(dpi), output_format=output_format,
                                max_pixels=max_pixels, apply_pre_filters=True, pdf_owner=owner,
                            )
                        vis_texts = [getattr(v, "text", None) for v in vis_results]
                        ocr_outs = self._resolve_auto_batch(
                            imgs, img_idxs, vis_results,
                            output_format=output_format, table_mode=table_mode,
                            batch_size=bs, native_pdf_texts=native_pdf_texts,
                            deskew_already_applied=deskew_active,
                        )
                        ocr_outs = self._attach_upscale_metadata(ocr_outs, base_dpi=int(dpi), upscale_dpis=upscale_dpis)
                finally:
                    self._close_images_safe(imgs)

                ocr_outs = self._maybe_escalate_low_confidence_pdf_pages(
                    pdf_path, ocr_outs, base_dpi=int(dpi), output_format=output_format,
                    table_mode=table_mode, batch_size=bs, max_pixels=max_pixels,
                    native_pdf_texts=native_pdf_texts, pdf_owner=owner,
                )
                ocr_outs = self._finalize_stream_qwen4(
                    owner, ocr_outs, dpi=int(dpi), max_pixels=max_pixels,
                    upscale_dpis=upscale_dpis, apply_pre_filters=(self.backend == "auto"),
                    vision_texts=vis_texts, batch_size=bs,
                )
                folded = [
                    self._fold_pdf_overhead(r, preprocess_extra_ms=per_page_ren + extra_ms.get(int(r.page_index), 0.0))
                    for r in ocr_outs
                ]
                first_ms = (time.perf_counter() - t_start) * 1000.0
                if on_page_done is not None:
                    for r in folded:
                        on_page_done(self._attach_page_text_hygiene(r))
                self.last_pdf_stream_stats = {
                    "streamed": False,
                    "reason": "single_wave_bypass",
                    "triage_dpi": None,
                    "n_pages": n_total,
                    "batch_size": bs,
                    "token_cap": peak_live,
                    "peak_live_images": peak_live,
                    "owner_thread_id": owner.owner_thread_id,
                    "first_page_ready_ms": round(first_ms, 3),
                    "escalated_pages": sum(1 for r in folded if str(r.backend_used).startswith("ovis:")),
                }
                return folded

            # Determine whether Stage-1 can use barrier-free continuous `FIRST_COMPLETED` SharedMemory ANE streaming.
            use_vision_stage = self.backend in ("auto", "apple-vision")
            deskew_active = self.deskew != "off"
            use_continuous_shm = False
            n_vis_workers = 1
            if use_vision_stage and n_total >= 4:
                vis_inst = self._get_vision_ocr()
                inj_eng = getattr(vis_inst, "_engine", None)
                if (
                    isinstance(vis_inst, AppleVisionOCR)
                    and (inj_eng is None or isinstance(inj_eng, _NativeVisionRunner))
                    and ProcessPoolExecutor is _STDLIB_PROCESS_POOL_EXECUTOR
                    and _DEFAULT_PROCESS_POOL_EXECUTOR is _STDLIB_PROCESS_POOL_EXECUTOR
                ):
                    n_vis_workers = max(1, min(_default_vision_workers(), n_total))
                    use_continuous_shm = n_vis_workers >= 2

            # Partition indices into Vision-friendly micro-waves (`<= 4` pages) for fallback / `ovis` mode.
            micro_waves: list[list[int]] = []
            if bs >= 4:
                for start in range(0, n_total, bs):
                    wave_idxs = indices[start : start + bs]
                    for mw_start in range(0, len(wave_idxs), 4):
                        micro_waves.append(wave_idxs[mw_start : mw_start + 4])
            else:
                mw_size = 4 if (4 % bs == 0) else bs
                for mw_start in range(0, n_total, mw_size):
                    micro_waves.append(indices[mw_start : mw_start + mw_size])

            # Deadlock-free bounded image token cap:
            # - `apple-vision` closes every image inside Stage-1 -> Stage-2 holds 0 images (`token_cap = 6` or `8`).
            # - `auto` / `ovis` keeps `token_cap = max(bs, 4) + 4` so Stage-0 can assemble one full `bs`-wave
            #   AND keep all 4 ANE workers saturated concurrently with zero deadlock even at 100% escalation.
            if self.backend == "apple-vision":
                token_cap = (n_vis_workers + 2) if use_continuous_shm else 8
            elif use_continuous_shm:
                token_cap = max(bs, n_vis_workers) + max(2, n_vis_workers)
            else:
                token_cap = max(bs, 4) + 4
            sem = threading.Semaphore(token_cap)
            live_lock = threading.Lock()
            live_count = 0
            peak_live = 0
            abort = threading.Event()
            err_lock = threading.Lock()
            err_box: list[BaseException] = []

            def _record_error(exc: BaseException) -> None:
                with err_lock:
                    if not err_box:
                        err_box.append(exc)
                abort.set()

            def _acquire_tokens(count: int) -> bool:
                nonlocal live_count, peak_live
                got = 0
                while got < count:
                    if abort.is_set():
                        for _ in range(got):
                            sem.release()
                        return False
                    if sem.acquire(timeout=0.05):
                        got += 1
                with live_lock:
                    live_count += count
                    if live_count > peak_live:
                        peak_live = live_count
                return True

            def _release_tokens(count: int) -> None:
                nonlocal live_count
                if count <= 0:
                    return
                with live_lock:
                    live_count = max(0, live_count - count)
                for _ in range(count):
                    sem.release()

            def _put_bounded(q: queue.Queue[Any], item: Any) -> bool:
                while not abort.is_set():
                    try:
                        q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def _get_bounded(q: queue.Queue[Any]) -> tuple[bool, Any]:
                while not abort.is_set():
                    try:
                        return True, q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                return False, None

            q_s0_s1: queue.Queue[Any] = queue.Queue(maxsize=(n_vis_workers if use_continuous_shm else 1))
            q_s1_s2: queue.Queue[Any] = queue.Queue(maxsize=max(bs + 4, 16))

            def _stage0_worker() -> None:
                try:
                    if use_continuous_shm:
                        for seq_pos, pg_idx in enumerate(indices):
                            if abort.is_set():
                                return
                            if not _acquire_tokens(1):
                                return
                            raw_imgs: list[Image.Image] = []
                            prep_im: Any = None
                            deskew_meta: dict[str, Any] | None = None
                            norm_meta: dict[str, Any] | None = None
                            try:
                                raw_imgs, got_idxs, ren_ms = owner.render_pages(
                                    [pg_idx], dpi=int(dpi), max_pixels=max_pixels,
                                )
                                raw_im = raw_imgs[0]
                                if self.backend == "auto":
                                    prep_list, _ = self._prepare_auto_images([raw_im])
                                    prep_im = prep_list[0]
                                    if prep_im is not raw_im and isinstance(raw_im, Image.Image):
                                        raw_im.close()
                                else:
                                    cur_im: Any = raw_im
                                    if deskew_active:
                                        ds_im, deskew_meta = self._maybe_deskew_source(cur_im)
                                        if ds_im is not cur_im and isinstance(cur_im, Image.Image):
                                            cur_im.close()
                                        cur_im = ds_im
                                    if self.normalize_faded_scans:
                                        ns_im, norm_meta = self._maybe_normalize_faded_source(cur_im)
                                        if ns_im is not cur_im and isinstance(cur_im, Image.Image):
                                            cur_im.close()
                                        cur_im = ns_im
                                    prep_im = cur_im
                            except BaseException as exc:
                                self._close_images_safe([prep_im] if prep_im is not None else raw_imgs)
                                _release_tokens(1)
                                _record_error(exc)
                                return

                            if not _put_bounded(q_s0_s1, (seq_pos, got_idxs[0], prep_im, ren_ms, deskew_meta, norm_meta)):
                                self._close_images_safe([prep_im])
                                _release_tokens(1)
                                return
                        _put_bounded(q_s0_s1, None)
                        return

                    for mw_idxs in micro_waves:
                        if abort.is_set():
                            return
                        if not _acquire_tokens(len(mw_idxs)):
                            return
                        raw_imgs = []
                        prep_imgs: list[Any] = []
                        try:
                            raw_imgs, got_idxs, ren_ms = owner.render_pages(
                                mw_idxs, dpi=int(dpi), max_pixels=max_pixels,
                            )
                            per_pg_ms = ren_ms / max(1, len(got_idxs))
                            if self.backend == "auto":
                                prep_imgs, _ = self._prepare_auto_images(raw_imgs)
                                for r_im, p_im in zip(raw_imgs, prep_imgs):
                                    if p_im is not r_im and isinstance(r_im, Image.Image):
                                        r_im.close()
                            else:
                                prep_imgs = list(raw_imgs)
                        except BaseException as exc:
                            self._close_images_safe(prep_imgs or raw_imgs)
                            _release_tokens(len(mw_idxs))
                            _record_error(exc)
                            return

                        target_q = q_s0_s1 if use_vision_stage else q_s1_s2
                        if not _put_bounded(target_q, (got_idxs, prep_imgs, per_pg_ms)):
                            self._close_images_safe(prep_imgs)
                            _release_tokens(len(got_idxs))
                            return
                    _put_bounded(q_s0_s1 if use_vision_stage else q_s1_s2, None)
                except BaseException as exc:
                    _record_error(exc)

            def _stage1_vision_worker() -> None:
                global _VISION_POOL, _VISION_POOL_WORKERS, _VISION_SHM_SLOTS_IN_USE
                try:
                    if use_continuous_shm:
                        vision = self._get_vision_ocr()
                        pool = _get_or_create_vision_pool(n_vis_workers)
                        use_global_slots = False
                        with _VISION_POOL_LOCK:
                            if not _VISION_SHM_SLOTS_IN_USE:
                                _VISION_SHM_SLOTS_IN_USE = True
                                use_global_slots = True
                                while len(_VISION_SHM_SLOTS) < n_vis_workers:
                                    _VISION_SHM_SLOTS.append(None)
                                slots = _VISION_SHM_SLOTS
                                stale_names = _VISION_SHM_STALE_NAMES
                            else:
                                slots = [None] * n_vis_workers
                                stale_names = {}

                        cfg = (
                            str(vision.level),
                            int(vision.bands),
                            bool(vision.language_correction),
                            tuple(vision.languages),
                            bool(vision.auto_orient),
                            int(vision.min_long_edge),
                            output_format,
                        )
                        free_slots = list(range(n_vis_workers))
                        # fut -> (seq_pos, page_idx, prep_im, ren_ms, deskew_meta, norm_meta, bound_slot)
                        in_flight: dict[
                            Future[OCRResult],
                            tuple[int, int, Any, float, dict[str, Any] | None, dict[str, Any] | None, int | None],
                        ] = {}
                        ready: dict[int, tuple[int, Any, OCRResult, float, dict[int, int], dict[int, float]]] = {}
                        next_seq = 0
                        eof = False
                        had_exc = False

                        def _drain_ready_prefix() -> bool:
                            nonlocal next_seq
                            while next_seq in ready:
                                pg_i, kept_im, v_r, r_ms, up_d, up_m = ready.pop(next_seq)
                                next_seq += 1
                                pkt = ([pg_i], [kept_im], [v_r], r_ms, up_d, up_m)
                                if not _put_bounded(q_s1_s2, pkt):
                                    if kept_im is not None:
                                        self._close_images_safe([kept_im])
                                        _release_tokens(1)
                                    return False
                            return True

                        try:
                            while (not eof or in_flight) and not abort.is_set():
                                # Continuously keep all ANE worker slots saturated (zero micro-wave barriers!)
                                while not eof and len(in_flight) < n_vis_workers and not abort.is_set():
                                    try:
                                        item = q_s0_s1.get_nowait() if in_flight else q_s0_s1.get(timeout=0.05)
                                    except queue.Empty:
                                        break
                                    if item is None:
                                        eof = True
                                        break
                                    seq_pos, pg_idx, prep_im, ren_ms, d_meta, n_meta = item
                                    slot_idx = free_slots.pop(0)
                                    try:
                                        item_desc, used_slot = _write_source_to_shm_slot(
                                            prep_im, slots, slot_idx, stale_names, n_vis_workers,
                                        )
                                    except BaseException:
                                        free_slots.append(slot_idx)
                                        self._close_images_safe([prep_im])
                                        _release_tokens(1)
                                        raise
                                    if not used_slot:
                                        free_slots.append(slot_idx)
                                        bound_slot: int | None = None
                                    else:
                                        bound_slot = slot_idx
                                    stale_tuple: tuple[str, ...] = ()
                                    if stale_names:
                                        stale_tuple = tuple(stale_names.keys())
                                        for sname in stale_tuple:
                                            rem = stale_names[sname] - 1
                                            if rem <= 0:
                                                stale_names.pop(sname, None)
                                            else:
                                                stale_names[sname] = rem
                                    task = (*cfg, int(pg_idx), item_desc, stale_tuple)
                                    try:
                                        fut = pool.submit(_recognize_vision_shm_item, task)
                                    except BaseException:
                                        if bound_slot is not None:
                                            free_slots.append(bound_slot)
                                        self._close_images_safe([prep_im])
                                        _release_tokens(1)
                                        raise
                                    in_flight[fut] = (seq_pos, pg_idx, prep_im, ren_ms, d_meta, n_meta, bound_slot)

                                if not in_flight:
                                    continue
                                done, _ = wait(in_flight.keys(), timeout=0.05, return_when=FIRST_COMPLETED)
                                for fut in done:
                                    seq_pos, pg_idx, prep_im, ren_ms, d_meta, n_meta, bound_slot = in_flight.pop(fut)
                                    if bound_slot is not None:
                                        free_slots.append(bound_slot)
                                    try:
                                        v_res = fut.result()
                                        if d_meta is not None or n_meta is not None:
                                            meta = dict(v_res.metadata)
                                            if d_meta is not None:
                                                meta["deskew"] = d_meta
                                            if n_meta is not None:
                                                meta["faded_scan_normalized"] = n_meta
                                            v_res = replace(v_res, metadata=meta)

                                        up_dpis: dict[int, int] = {}
                                        up_extra_ms: dict[int, float] = {}
                                        if self.backend == "auto" and self.adaptive_resolution:
                                            u_imgs, u_vis, up_dpis, up_extra_ms = self._apply_adaptive_pdf_upscale(
                                                pdf_path,
                                                [prep_im],
                                                [pg_idx],
                                                [v_res],
                                                base_dpi=int(dpi),
                                                output_format=output_format,
                                                max_pixels=max_pixels,
                                                apply_pre_filters=True,
                                                pdf_owner=owner,
                                            )
                                            prep_im = u_imgs[0]
                                            v_res = u_vis[0]
                                    except BaseException:
                                        self._close_images_safe([prep_im])
                                        _release_tokens(1)
                                        raise

                                    needs_vlm = (
                                        self.backend == "auto"
                                        and v_res.analysis is not None
                                        and v_res.analysis.needs_vlm
                                    )
                                    if needs_vlm:
                                        kept_im = prep_im
                                    else:
                                        self._close_images_safe([prep_im])
                                        kept_im = None
                                        _release_tokens(1)

                                    ready[seq_pos] = (pg_idx, kept_im, v_res, ren_ms, up_dpis, up_extra_ms)
                                    if not _drain_ready_prefix():
                                        return

                            if not abort.is_set():
                                _drain_ready_prefix()
                                _put_bounded(q_s1_s2, None)
                        except BaseException as exc:
                            had_exc = True
                            _record_error(exc)
                        finally:
                            # Unified teardown covering BOTH `abort.is_set()` AND exceptions:
                            # Wait for every in-flight worker future BEFORE freeing or releasing
                            # any SharedMemory slot so no Vision worker ever reads freed SHM!
                            stuck_not_done: set[Future[OCRResult]] = set()
                            if in_flight:
                                for fut in in_flight:
                                    fut.cancel()
                                _done_td, stuck_not_done = wait(in_flight.keys(), timeout=5.0)
                                for _sp, _pi, p_im, _rm, _dm, _nm, _bs in in_flight.values():
                                    self._close_images_safe([p_im])
                                    _release_tokens(1)
                                in_flight.clear()
                            if ready:
                                for _pi, k_im, _vr, _rm, _ud, _um in ready.values():
                                    if k_im is not None:
                                        self._close_images_safe([k_im])
                                        _release_tokens(1)
                                ready.clear()

                            if stuck_not_done:
                                # At least one child worker still holds a reference to an active SHM
                                # slot after 5s. Detach the broken pool & slots cleanly rather than
                                # handing live SHM slots to the next caller or unlinking under a worker.
                                # The pool may be shared even when this call owns private slots.
                                with _VISION_POOL_LOCK:
                                    if _VISION_POOL is pool:
                                        _VISION_POOL = None
                                        _VISION_POOL_WORKERS = 0
                                    if use_global_slots and _VISION_SHM_SLOTS is slots:
                                        _VISION_SHM_SLOTS.clear()
                                        _VISION_SHM_STALE_NAMES.clear()
                                        _VISION_SHM_SLOTS_IN_USE = False
                                try:
                                    pool.shutdown(wait=False, cancel_futures=True)
                                except Exception:
                                    pass
                            else:
                                if had_exc:
                                    _destroy_shm_slots(slots)
                                    if use_global_slots:
                                        with _VISION_POOL_LOCK:
                                            _VISION_SHM_SLOTS.clear()
                                            _VISION_SHM_STALE_NAMES.clear()
                                if use_global_slots:
                                    with _VISION_POOL_LOCK:
                                        _VISION_SHM_SLOTS_IN_USE = False
                                else:
                                    _destroy_shm_slots(slots)
                        return

                    while True:
                        ok, item = _get_bounded(q_s0_s1)
                        if not ok:
                            return
                        if item is None:
                            _put_bounded(q_s1_s2, None)
                            return
                        mw_idxs, prep_imgs, per_pg_ms = item
                        try:
                            vis_results = self._run_vision_batch(
                                prep_imgs,
                                mw_idxs,
                                output_format=output_format,
                                apply_deskew=(self.backend != "auto"),
                                apply_faded_norm=(self.backend != "auto"),
                            )
                            up_dpis = {}
                            up_extra_ms = {}
                            if self.backend == "auto" and self.adaptive_resolution:
                                prep_imgs, vis_results, up_dpis, up_extra_ms = self._apply_adaptive_pdf_upscale(
                                    pdf_path,
                                    prep_imgs,
                                    mw_idxs,
                                    vis_results,
                                    base_dpi=int(dpi),
                                    output_format=output_format,
                                    max_pixels=max_pixels,
                                    apply_pre_filters=True,
                                    pdf_owner=owner,
                                )
                            # Immediately close & release tokens for every non-escalated image!
                            kept_imgs: list[Any] = []
                            freed = 0
                            for im, v_res in zip(prep_imgs, vis_results):
                                needs_vlm = (
                                    self.backend == "auto"
                                    and v_res.analysis is not None
                                    and v_res.analysis.needs_vlm
                                )
                                if needs_vlm:
                                    kept_imgs.append(im)
                                else:
                                    if isinstance(im, Image.Image):
                                        im.close()
                                    kept_imgs.append(None)
                                    freed += 1
                            if freed > 0:
                                _release_tokens(freed)
                        except BaseException as exc:
                            self._close_images_safe(prep_imgs)
                            _release_tokens(len(mw_idxs))
                            _record_error(exc)
                            return

                        if not _put_bounded(q_s1_s2, (mw_idxs, kept_imgs, vis_results, per_pg_ms, up_dpis, up_extra_ms)):
                            n_held = sum(1 for im in kept_imgs if im is not None)
                            self._close_images_safe(kept_imgs)
                            _release_tokens(n_held)
                            return
                except BaseException as exc:
                    _record_error(exc)

            t0 = threading.Thread(target=_stage0_worker, name="ocr-pdf-stage0", daemon=True)
            t1 = (
                threading.Thread(target=_stage1_vision_worker, name="ocr-pdf-stage1", daemon=True)
                if use_vision_stage
                else None
            )
            t0.start()
            if t1 is not None:
                t1.start()

            all_results: list[OCRResult] = []
            all_vis_texts: list[str | None] = []
            all_upscale_dpis: dict[int, int] = {}
            first_page_ready_ms: float | None = None
            escalated_count = 0

            # Pending sequential buffers for Stage-2 exact `bs`-wave assembly.
            pend_idxs: list[int] = []
            pend_imgs: list[Any] = []
            pend_vis: list[OCRResult] = []
            pend_ren_ms: list[float] = []
            pend_up_dpis: dict[int, int] = {}
            pend_up_ms: dict[int, float] = {}
            wave_pos = 0
            wave_has_escalated = False

            defer_on_page_done = self._has_deferred_pdf_escalation(int(dpi))

            def _emit_clean_auto_page(v_p: OCRResult, ren_ms: float) -> None:
                nonlocal first_page_ready_ms
                all_vis_texts.append(getattr(v_p, "text", None))
                pg_p = int(v_p.page_index)
                up_d = pend_up_dpis.pop(pg_p, None)
                if up_d is not None:
                    all_upscale_dpis[pg_p] = up_d
                    v_p = self._attach_upscale_metadata([v_p], base_dpi=int(dpi), upscale_dpis={pg_p: up_d})[0]
                extra_up = pend_up_ms.pop(pg_p, 0.0)
                folded_p = self._fold_pdf_overhead(v_p, preprocess_extra_ms=ren_ms + extra_up)
                all_results.append(folded_p)
                if first_page_ready_ms is None:
                    first_page_ready_ms = (time.perf_counter() - t_start) * 1000.0
                if on_page_done is not None and not defer_on_page_done:
                    on_page_done(self._attach_page_text_hygiene(folded_p))

            def _flush_stage2_wave(count: int) -> None:
                nonlocal first_page_ready_ms, escalated_count
                w_idxs = pend_idxs[:count]
                w_imgs = pend_imgs[:count]
                w_ren = pend_ren_ms[:count]
                del pend_idxs[:count], pend_imgs[:count], pend_ren_ms[:count]

                w_vis: list[OCRResult] = []
                if use_vision_stage:
                    w_vis = pend_vis[:count]
                    del pend_vis[:count]

                n_held = sum(1 for im in w_imgs if im is not None)
                pre_emitted = 0
                try:
                    if self.backend == "auto":
                        # Leading non-escalated pages are already final after Stage-1; emit them in strict
                        # sequential order before Stage-2 GPU VLM runs on later escalated pages in this wave.
                        for pos_p, (im_p, v_p) in enumerate(zip(w_imgs, w_vis)):
                            if im_p is not None or (v_p.analysis is not None and v_p.analysis.needs_vlm):
                                break
                            _emit_clean_auto_page(v_p, w_ren[pos_p])
                            pre_emitted = pos_p + 1
                    if self.backend == "apple-vision":
                        wave_outs = w_vis
                    elif self.backend == "ovis":
                        nat_seq = [native_pdf_texts.get(int(idx)) for idx in w_idxs] if native_pdf_texts else None
                        wave_outs = self._run_ovis_batch(
                            w_imgs,
                            page_indices=w_idxs,
                            output_format=output_format,
                            table_mode=table_mode,
                            native_pdf_texts=nat_seq,
                            batch_size=bs,
                        )
                    else:
                        rem_vis = w_vis[pre_emitted:]
                        all_vis_texts.extend(getattr(v, "text", None) for v in rem_vis)
                        escalated_count += sum(
                            1 for v in rem_vis if v.analysis is not None and v.analysis.needs_vlm
                        )
                        if pre_emitted < len(w_idxs):
                            wave_outs = self._resolve_auto_batch(
                                w_imgs[pre_emitted:],
                                w_idxs[pre_emitted:],
                                rem_vis,
                                output_format=output_format,
                                table_mode=table_mode,
                                batch_size=bs,
                                native_pdf_texts=native_pdf_texts,
                                deskew_already_applied=deskew_active,
                            )
                        else:
                            wave_outs = []
                finally:
                    self._close_images_safe(w_imgs)
                    if n_held > 0:
                        _release_tokens(n_held)

                rem_idxs = w_idxs[pre_emitted:]
                rem_ren = w_ren[pre_emitted:]
                wave_up = {idx: pend_up_dpis.pop(idx) for idx in rem_idxs if idx in pend_up_dpis}
                if wave_up:
                    all_upscale_dpis.update(wave_up)
                    wave_outs = self._attach_upscale_metadata(wave_outs, base_dpi=int(dpi), upscale_dpis=wave_up)

                for r, r_ms in zip(wave_outs, rem_ren):
                    extra_up = pend_up_ms.pop(int(r.page_index), 0.0)
                    folded_r = self._fold_pdf_overhead(r, preprocess_extra_ms=r_ms + extra_up)
                    all_results.append(folded_r)
                    if first_page_ready_ms is None:
                        first_page_ready_ms = (time.perf_counter() - t_start) * 1000.0
                    if on_page_done is not None and not defer_on_page_done:
                        on_page_done(self._attach_page_text_hygiene(folded_r))

            try:
                while True:
                    ok, pkt = _get_bounded(q_s1_s2)
                    if not ok:
                        break
                    if pkt is None:
                        while pend_idxs:
                            flush_n = (bs - wave_pos) if self.backend == "auto" else bs
                            _flush_stage2_wave(min(flush_n, len(pend_idxs)))
                            wave_pos = 0
                            wave_has_escalated = False
                        break
                    if use_vision_stage:
                        mw_idxs, kept_imgs, vis_results, per_pg_ms, up_dpis, up_extra_ms = pkt
                        pend_idxs.extend(mw_idxs)
                        pend_imgs.extend(kept_imgs)
                        pend_vis.extend(vis_results)
                        pend_ren_ms.extend([per_pg_ms] * len(mw_idxs))
                        pend_up_dpis.update(up_dpis)
                        pend_up_ms.update(up_extra_ms)
                    else:
                        mw_idxs, prep_imgs, per_pg_ms = pkt
                        pend_idxs.extend(mw_idxs)
                        pend_imgs.extend(prep_imgs)
                        pend_ren_ms.extend([per_pg_ms] * len(mw_idxs))

                    if self.backend == "auto":
                        # Emit leading clean pages immediately while no escalated page is pending in the
                        # current `bs`-page wave, preserving 100% identical VLM slices & SessionSuffixTree order.
                        while pend_idxs:
                            if not wave_has_escalated:
                                front_im = pend_imgs[0]
                                front_vis = pend_vis[0]
                                if front_im is None and not (
                                    front_vis.analysis is not None and front_vis.analysis.needs_vlm
                                ):
                                    pend_idxs.pop(0)
                                    pend_imgs.pop(0)
                                    v_front = pend_vis.pop(0)
                                    r_ms_front = pend_ren_ms.pop(0)
                                    _emit_clean_auto_page(v_front, r_ms_front)
                                    wave_pos += 1
                                    if wave_pos >= bs:
                                        wave_pos = 0
                                    continue
                                wave_has_escalated = True
                            wave_rem = bs - wave_pos
                            if len(pend_idxs) < wave_rem:
                                break
                            _flush_stage2_wave(wave_rem)
                            wave_pos = 0
                            wave_has_escalated = False
                    else:
                        emit_chunk = 1 if self.backend == "apple-vision" else bs
                        while len(pend_idxs) >= emit_chunk:
                            _flush_stage2_wave(emit_chunk)
            except BaseException as exc:
                _record_error(exc)
            finally:
                if pend_imgs:
                    n_pend = sum(1 for im in pend_imgs if im is not None)
                    self._close_images_safe(pend_imgs)
                    pend_imgs.clear()
                    _release_tokens(n_pend)
                # Always join producer/Stage-1 threads BEFORE draining queues so no thread can
                # push an unclosed image into a queue after draining finishes.
                t0.join(timeout=30.0)
                if t1 is not None:
                    t1.join(timeout=30.0)
                for q_drain in (q_s0_s1, q_s1_s2):
                    while True:
                        try:
                            d_item = q_drain.get_nowait()
                        except queue.Empty:
                            break
                        if d_item is None:
                            continue
                        if q_drain is q_s0_s1 and use_continuous_shm:
                            d_imgs = [d_item[2]]
                        else:
                            d_imgs = d_item[1]
                        n_d = sum(1 for im in d_imgs if im is not None)
                        self._close_images_safe(d_imgs)
                        _release_tokens(n_d)

            if err_box:
                raise err_box[0]

            all_results = self._maybe_escalate_low_confidence_pdf_pages(
                pdf_path,
                all_results,
                base_dpi=int(dpi),
                output_format=output_format,
                table_mode=table_mode,
                batch_size=bs,
                max_pixels=max_pixels,
                native_pdf_texts=native_pdf_texts,
                pdf_owner=owner,
            )
            all_results = self._finalize_stream_qwen4(
                owner,
                all_results,
                dpi=int(dpi),
                max_pixels=max_pixels,
                upscale_dpis=all_upscale_dpis,
                apply_pre_filters=(self.backend == "auto"),
                vision_texts=all_vis_texts if self.backend == "auto" else None,
                batch_size=bs,
            )
            if on_page_done is not None and defer_on_page_done:
                for r_fin in all_results:
                    on_page_done(self._attach_page_text_hygiene(r_fin))

            self.last_pdf_stream_stats = {
                "streamed": True,
                "triage_dpi": None,
                "n_pages": n_total,
                "batch_size": bs,
                "token_cap": token_cap,
                "peak_live_images": peak_live,
                "owner_thread_id": owner.owner_thread_id,
                "first_page_ready_ms": round(first_page_ready_ms or ((time.perf_counter() - t_start) * 1000.0), 3),
                "escalated_pages": (
                    escalated_count
                    if self.backend == "auto"
                    else (n_total if self.backend == "ovis" else 0)
                ),
            }
            return all_results

    def _run_raster_pdf_triage_streaming(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        eff_triage: int,
        page_indices: Sequence[int] | None,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        max_pixels: int | None,
        native_pdf_texts: Mapping[int, str] | None,
        on_page_done: Callable[[OCRResult], None] | None,
    ) -> list[OCRResult]:
        """Bounded 3-stage streaming PDF pipeline with low-DPI ANE triage and bounded `batch_size` hi-DPI flushes (`fs-hrag`)."""
        t_start = time.perf_counter()
        bs = max(1, int(batch_size))

        with PDFiumRenderOwner(pdf_path) as owner:
            n_doc = owner.page_count()
            indices = list(range(n_doc)) if page_indices is None else [int(i) for i in page_indices]
            n_total = len(indices)
            if n_total == 0:
                self.last_pdf_stream_stats = {
                    "streamed": False,
                    "reason": "empty",
                    "triage_dpi": int(eff_triage),
                    "n_pages": 0,
                    "batch_size": bs,
                    "token_cap": 0,
                    "peak_live_images": 0,
                    "owner_thread_id": owner.owner_thread_id,
                    "first_page_ready_ms": 0.0,
                    "escalated_pages": 0,
                }
                return []
            if n_total <= 1:
                low_imgs, low_idxs, total_low_ms = owner.render_pages(indices, dpi=int(eff_triage), max_pixels=max_pixels)
                per_page_low = total_low_ms / max(1, len(low_imgs))
                try:
                    low_vis = self._run_vision_batch(low_imgs, low_idxs, output_format=output_format)
                finally:
                    self._close_images_safe(low_imgs)
                v_res = low_vis[0]
                if v_res.analysis is not None and v_res.analysis.needs_vlm:
                    hi_imgs, hi_idxs, total_hi_ms = owner.render_pages(indices, dpi=int(dpi), max_pixels=max_pixels)
                    per_page_hi = total_hi_ms / max(1, len(hi_imgs))
                    up_dpis_1: dict[int, int] = {}
                    extra_hi_1: dict[int, float] = {}
                    try:
                        if self.adaptive_resolution:
                            hi_imgs, esc_v_list, up_dpis_1, extra_hi_1 = self._apply_adaptive_pdf_upscale(
                                pdf_path, hi_imgs, hi_idxs, [v_res],
                                base_dpi=int(dpi), output_format=output_format,
                                max_pixels=max_pixels, apply_pre_filters=False, pdf_owner=owner,
                            )
                            v_res = esc_v_list[0]
                        nat_seq = [native_pdf_texts.get(int(hi_idxs[0]))] if native_pdf_texts else None
                        out_1 = self._run_ovis_batch(
                            hi_imgs, page_indices=hi_idxs, output_format=output_format,
                            table_mode=table_mode, pre_analyses=[v_res], native_pdf_texts=nat_seq, batch_size=bs,
                        )
                    finally:
                        self._close_images_safe(hi_imgs)
                    out_1 = self._attach_upscale_metadata(out_1, base_dpi=int(dpi), upscale_dpis=up_dpis_1)
                    out_1 = self._maybe_escalate_low_confidence_pdf_pages(
                        pdf_path, out_1, base_dpi=int(dpi), output_format=output_format,
                        table_mode=table_mode, batch_size=bs, max_pixels=max_pixels,
                        native_pdf_texts=native_pdf_texts, pdf_owner=owner,
                    )
                    out_1 = self._finalize_stream_qwen4(
                        owner, out_1, dpi=int(dpi), max_pixels=max_pixels,
                        upscale_dpis=up_dpis_1, apply_pre_filters=False,
                        vision_texts=[getattr(v_res, "text", None)], batch_size=bs,
                    )
                    folded_1 = [
                        self._fold_pdf_overhead(
                            out_1[0],
                            preprocess_extra_ms=per_page_low + per_page_hi + extra_hi_1.get(int(indices[0]), 0.0),
                            triage_dpi=eff_triage,
                        )
                    ]
                    esc_cnt_1 = 1
                else:
                    folded_1 = [self._fold_pdf_overhead(v_res, preprocess_extra_ms=per_page_low, triage_dpi=eff_triage)]
                    esc_cnt_1 = 0
                first_ms = (time.perf_counter() - t_start) * 1000.0
                if on_page_done is not None:
                    on_page_done(self._attach_page_text_hygiene(folded_1[0]))
                self.last_pdf_stream_stats = {
                    "streamed": False,
                    "reason": "single_page_bypass",
                    "triage_dpi": int(eff_triage),
                    "n_pages": 1,
                    "batch_size": bs,
                    "token_cap": 1,
                    "peak_live_images": 1,
                    "owner_thread_id": owner.owner_thread_id,
                    "first_page_ready_ms": round(first_ms, 3),
                    "escalated_pages": esc_cnt_1,
                }
                return folded_1

            triage_wave = max(4, min(bs, 8))
            low_waves = [indices[i : i + triage_wave] for i in range(0, n_total, triage_wave)]

            # Separate low-DPI image cap (`2 * triage_wave`) and exact live image counter across low + hi-DPI.
            low_cap = 2 * triage_wave
            low_sem = threading.Semaphore(low_cap)
            live_lock = threading.Lock()
            live_count = 0
            peak_live = 0
            abort = threading.Event()
            err_lock = threading.Lock()
            err_box: list[BaseException] = []

            def _record_error(exc: BaseException) -> None:
                with err_lock:
                    if not err_box:
                        err_box.append(exc)
                abort.set()

            def _inc_live(n: int) -> None:
                nonlocal live_count, peak_live
                with live_lock:
                    live_count += n
                    if live_count > peak_live:
                        peak_live = live_count

            def _dec_live(n: int) -> None:
                nonlocal live_count
                with live_lock:
                    live_count = max(0, live_count - n)

            def _acquire_low(n: int) -> bool:
                got = 0
                while got < n:
                    if abort.is_set():
                        for _ in range(got):
                            low_sem.release()
                        return False
                    if low_sem.acquire(timeout=0.05):
                        got += 1
                _inc_live(n)
                return True

            def _release_low(n: int) -> None:
                if n <= 0:
                    return
                _dec_live(n)
                for _ in range(n):
                    low_sem.release()

            def _put_q(q: queue.Queue[Any], item: Any) -> bool:
                while not abort.is_set():
                    try:
                        q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def _get_q(q: queue.Queue[Any]) -> tuple[bool, Any]:
                while not abort.is_set():
                    try:
                        return True, q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                return False, None

            q_low_ren: queue.Queue[Any] = queue.Queue(maxsize=2)
            q_low_vis: queue.Queue[Any] = queue.Queue(maxsize=4)

            def _low_render_worker() -> None:
                try:
                    for lw_idxs in low_waves:
                        if abort.is_set():
                            return
                        if not _acquire_low(len(lw_idxs)):
                            return
                        try:
                            l_imgs, got_idxs, ren_ms = owner.render_pages(
                                lw_idxs, dpi=int(eff_triage), max_pixels=max_pixels,
                            )
                        except BaseException as exc:
                            _release_low(len(lw_idxs))
                            _record_error(exc)
                            return
                        per_pg_low = ren_ms / max(1, len(got_idxs))
                        if not _put_q(q_low_ren, (got_idxs, l_imgs, per_pg_low)):
                            self._close_images_safe(l_imgs)
                            _release_low(len(got_idxs))
                            return
                    _put_q(q_low_ren, None)
                except BaseException as exc:
                    _record_error(exc)

            def _low_vision_worker() -> None:
                try:
                    while True:
                        ok, item = _get_q(q_low_ren)
                        if not ok:
                            return
                        if item is None:
                            _put_q(q_low_vis, None)
                            return
                        lw_idxs, l_imgs, per_pg_low = item
                        try:
                            low_sizes = [im.size for im in l_imgs]
                            l_vis = self._run_vision_batch(l_imgs, lw_idxs, output_format=output_format)
                        except BaseException as exc:
                            self._close_images_safe(l_imgs)
                            _release_low(len(lw_idxs))
                            _record_error(exc)
                            return
                        # Close EVERY low-DPI image immediately after Vision triage!
                        self._close_images_safe(l_imgs)
                        _release_low(len(lw_idxs))
                        if not _put_q(q_low_vis, (lw_idxs, low_sizes, l_vis, per_pg_low)):
                            return
                except BaseException as exc:
                    _record_error(exc)

            t0 = threading.Thread(target=_low_render_worker, name="ocr-triage-stage0", daemon=True)
            t1 = threading.Thread(target=_low_vision_worker, name="ocr-triage-stage1", daemon=True)
            t0.start()
            t1.start()

            by_page: dict[int, OCRResult] = {}
            esc_buf: list[tuple[int, OCRResult, tuple[int, int], float]] = []
            esc_vis_by_idx: dict[int, OCRResult] = {}
            all_upscale_dpis: dict[int, int] = {}
            escalated_idxs_all: list[int] = []
            next_emit_pos = 0
            first_page_ready_ms: float | None = None

            def _emit_ready_prefix() -> None:
                nonlocal next_emit_pos, first_page_ready_ms
                while next_emit_pos < n_total and indices[next_emit_pos] in by_page:
                    res = by_page[indices[next_emit_pos]]
                    if first_page_ready_ms is None:
                        first_page_ready_ms = (time.perf_counter() - t_start) * 1000.0
                    if on_page_done is not None:
                        on_page_done(res)
                    next_emit_pos += 1

            def _flush_esc_batch(count: int) -> None:
                chunk = esc_buf[:count]
                del esc_buf[:count]
                if not chunk:
                    return
                f_idxs = [c[0] for c in chunk]
                f_vis = [c[1] for c in chunk]
                f_low_szs = [c[2] for c in chunk]
                f_low_ms = [c[3] for c in chunk]

                hi_imgs, hi_idxs, hi_ren_ms = owner.render_pages(
                    f_idxs, dpi=int(dpi), max_pixels=max_pixels,
                )
                _inc_live(len(hi_imgs))
                per_page_hi = hi_ren_ms / max(1, len(hi_imgs))
                upscale_dpis: dict[int, int] = {}
                extra_hi_ms: dict[int, float] = {}
                try:
                    refresh_pos: list[int] = []
                    for pos_e, (v_res, low_sz) in enumerate(zip(f_vis, f_low_szs)):
                        an = getattr(v_res, "analysis", None)
                        reasons = (
                            _normalize_escalation_reasons(getattr(an, "escalation_reasons", None))
                            if an is not None
                            else frozenset()
                        )
                        if (
                            an is None
                            or int(an.inferred_rotation_cw) % 360 != 0
                            or "rotated_page" in reasons
                            or "low_vision_confidence" in reasons
                            or min(low_sz) < 160
                        ):
                            refresh_pos.append(pos_e)
                    if refresh_pos:
                        refreshed = self._run_vision_batch(
                            [hi_imgs[p] for p in refresh_pos],
                            [hi_idxs[p] for p in refresh_pos],
                            output_format=output_format,
                        )
                        for p_e, hi_r in zip(refresh_pos, refreshed):
                            f_vis[p_e] = f_vis[p_e].replaced_by(hi_r, "triage_refresh")
                    hi_imgs, f_vis, upscale_dpis, extra_hi_ms = self._apply_adaptive_pdf_upscale(
                        pdf_path,
                        hi_imgs,
                        hi_idxs,
                        f_vis,
                        base_dpi=int(dpi),
                        output_format=output_format,
                        max_pixels=max_pixels,
                        apply_pre_filters=False,
                        pdf_owner=owner,
                    )
                    all_upscale_dpis.update(upscale_dpis)
                    for idx_e, v_e in zip(hi_idxs, f_vis):
                        esc_vis_by_idx[int(idx_e)] = v_e
                        escalated_idxs_all.append(int(idx_e))

                    chunk_outs = self._dispatch_escalated_vlm(
                        hi_imgs,
                        hi_idxs,
                        f_vis,
                        output_format=output_format,
                        table_mode=table_mode,
                        batch_size=bs,
                        native_pdf_texts=native_pdf_texts,
                    )
                    chunk_outs = self._attach_upscale_metadata(
                        chunk_outs, base_dpi=int(dpi), upscale_dpis=upscale_dpis,
                    )
                finally:
                    n_hi = len(hi_imgs)
                    self._close_images_safe(hi_imgs)
                    _dec_live(n_hi)

                low_ms_by_idx = dict(zip(f_idxs, f_low_ms))
                for res in chunk_outs:
                    pg_i = int(res.page_index)
                    by_page[pg_i] = self._fold_pdf_overhead(
                        res,
                        preprocess_extra_ms=(
                            low_ms_by_idx.get(pg_i, 0.0)
                            + per_page_hi
                            + extra_hi_ms.get(pg_i, 0.0)
                        ),
                        triage_dpi=eff_triage,
                    )
                _emit_ready_prefix()

            try:
                while True:
                    ok, pkt = _get_q(q_low_vis)
                    if not ok:
                        break
                    if pkt is None:
                        while esc_buf:
                            _flush_esc_batch(min(bs, len(esc_buf)))
                        break
                    lw_idxs, low_sizes, l_vis, per_pg_low = pkt
                    for idx, low_sz, v_res in zip(lw_idxs, low_sizes, l_vis):
                        if v_res.analysis is not None and v_res.analysis.needs_vlm:
                            esc_buf.append((int(idx), v_res, low_sz, float(per_pg_low)))
                        else:
                            by_page[int(idx)] = self._fold_pdf_overhead(
                                v_res,
                                preprocess_extra_ms=per_pg_low,
                                triage_dpi=eff_triage,
                            )
                    _emit_ready_prefix()
                    while len(esc_buf) >= bs:
                        _flush_esc_batch(bs)
            except BaseException as exc:
                _record_error(exc)
            finally:
                t0.join(timeout=30.0)
                t1.join(timeout=30.0)
                while True:
                    try:
                        d_item = q_low_ren.get_nowait()
                    except queue.Empty:
                        break
                    if d_item is not None:
                        self._close_images_safe(d_item[1])
                        _release_low(len(d_item[1]))

            if err_box:
                raise err_box[0]

            if escalated_idxs_all:
                esc_results = [by_page[i] for i in escalated_idxs_all]
                esc_results = self._maybe_escalate_low_confidence_pdf_pages(
                    pdf_path,
                    esc_results,
                    base_dpi=int(dpi),
                    output_format=output_format,
                    table_mode=table_mode,
                    batch_size=bs,
                    max_pixels=max_pixels,
                    native_pdf_texts=native_pdf_texts,
                    pdf_owner=owner,
                )
                esc_results = self._finalize_stream_qwen4(
                    owner,
                    esc_results,
                    dpi=int(dpi),
                    max_pixels=max_pixels,
                    upscale_dpis=all_upscale_dpis,
                    apply_pre_filters=False,
                    vision_texts=[getattr(esc_vis_by_idx.get(i), "text", None) for i in escalated_idxs_all],
                    batch_size=bs,
                )
                for r in esc_results:
                    by_page[int(r.page_index)] = r

            _emit_ready_prefix()
            self.last_pdf_stream_stats = {
                "streamed": True,
                "triage_dpi": int(eff_triage),
                "n_pages": n_total,
                "batch_size": bs,
                "token_cap": low_cap + bs,
                "peak_live_images": peak_live,
                "owner_thread_id": owner.owner_thread_id,
                "first_page_ready_ms": round(first_page_ready_ms or ((time.perf_counter() - t_start) * 1000.0), 3),
                "escalated_pages": len(escalated_idxs_all),
            }
            return [by_page[idx] for idx in indices]

    @staticmethod
    def _attach_upscale_metadata(
        results: Sequence[OCRResult],
        *,
        base_dpi: int,
        upscale_dpis: Mapping[int, int],
    ) -> list[OCRResult]:
        if not upscale_dpis:
            return list(results)
        out: list[OCRResult] = []
        for r in results:
            up = upscale_dpis.get(int(r.page_index))
            if up is None:
                out.append(r)
                continue
            meta = dict(r.metadata)
            meta["adaptive_upscale_dpi"] = int(up)
            meta["adaptive_base_dpi"] = int(base_dpi)
            out.append(replace(r, metadata=meta))
        return out

    def _run_raster_pdf_pages(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        triage_dpi: int | None,
        page_indices: Sequence[int] | None,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
        native_pdf_texts: Mapping[int, str] | None = None,
        stream_pdf: bool = True,
        on_page_done: Callable[[OCRResult], None] | None = None,
    ) -> list[OCRResult]:
        eff_triage = (
            int(triage_dpi)
            if (self.backend == "auto" and triage_dpi is not None and 0 < int(triage_dpi) < int(dpi))
            else None
        )
        if self._should_stream_raster_pdf(
            pdf_path,
            stream_pdf=stream_pdf,
            page_indices=page_indices,
            eff_triage=eff_triage,
            batch_size=batch_size,
        ):
            if eff_triage is None:
                return self._run_raster_pdf_streaming(
                    pdf_path,
                    dpi=int(dpi),
                    page_indices=page_indices,
                    output_format=output_format,
                    table_mode=table_mode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    native_pdf_texts=native_pdf_texts,
                    on_page_done=on_page_done,
                )
            return self._run_raster_pdf_triage_streaming(
                pdf_path,
                dpi=int(dpi),
                eff_triage=eff_triage,
                page_indices=page_indices,
                output_format=output_format,
                table_mode=table_mode,
                batch_size=batch_size,
                max_pixels=max_pixels,
                native_pdf_texts=native_pdf_texts,
                on_page_done=on_page_done,
            )

        t_serial0 = time.perf_counter()
        if eff_triage is None:
            imgs, img_idxs, per_page_ren = self._render_pdf_subset(
                pdf_path,
                dpi=int(dpi),
                page_indices=page_indices,
                max_pixels=max_pixels,
            )
            if not imgs:
                return []
            if self.backend == "auto" and self.adaptive_resolution:
                eff_imgs, deskew_active = self._prepare_auto_images(imgs)
                vis_results = self._run_vision_batch(
                    eff_imgs,
                    img_idxs,
                    output_format=output_format,
                    apply_deskew=False,
                    apply_faded_norm=False,
                )
                eff_imgs, vis_results, upscale_dpis, extra_ms = self._apply_adaptive_pdf_upscale(
                    pdf_path,
                    eff_imgs,
                    img_idxs,
                    vis_results,
                    base_dpi=int(dpi),
                    output_format=output_format,
                    max_pixels=max_pixels,
                    apply_pre_filters=True,
                )
                bs = max(1, int(batch_size))
                ocr_outs: list[OCRResult] = []
                for start in range(0, len(eff_imgs), bs):
                    ocr_outs.extend(
                        self._resolve_auto_batch(
                            eff_imgs[start : start + bs],
                            img_idxs[start : start + bs],
                            vis_results[start : start + bs],
                            output_format=output_format,
                            table_mode=table_mode,
                            batch_size=bs,
                            native_pdf_texts=native_pdf_texts,
                            deskew_already_applied=deskew_active,
                        )
                    )
                ocr_outs = self._attach_upscale_metadata(ocr_outs, base_dpi=int(dpi), upscale_dpis=upscale_dpis)
                ocr_outs = self._maybe_escalate_low_confidence_pdf_pages(
                    pdf_path,
                    ocr_outs,
                    base_dpi=int(dpi),
                    output_format=output_format,
                    table_mode=table_mode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    native_pdf_texts=native_pdf_texts,
                )
                ocr_outs = self._maybe_escalate_qwen4_pages(
                    ocr_outs,
                    eff_imgs,
                    vision_texts=[getattr(v, "text", None) for v in vis_results],
                )
            else:
                extra_ms = {}
                if self.backend == "auto":
                    ocr_outs, esc_imgs, esc_vis_texts = self._ocr_images_core(
                        imgs,
                        page_indices=img_idxs,
                        output_format=output_format,
                        table_mode=table_mode,
                        batch_size=batch_size,
                        native_pdf_texts=native_pdf_texts,
                    )
                else:
                    ocr_outs = self.ocr_images(
                        imgs,
                        page_indices=img_idxs,
                        output_format=output_format,
                        table_mode=table_mode,
                        batch_size=batch_size,
                        native_pdf_texts=native_pdf_texts,
                        _run_qwen4_escalation=False,
                    )
                    esc_imgs = imgs
                    esc_vis_texts = None
                ocr_outs = self._maybe_escalate_low_confidence_pdf_pages(
                    pdf_path,
                    ocr_outs,
                    base_dpi=int(dpi),
                    output_format=output_format,
                    table_mode=table_mode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    native_pdf_texts=native_pdf_texts,
                )
                if self.backend != "apple-vision":
                    ocr_outs = self._maybe_escalate_qwen4_pages(
                        ocr_outs,
                        esc_imgs,
                        vision_texts=esc_vis_texts,
                    )
            serial_out = [
                self._fold_pdf_overhead(r, preprocess_extra_ms=per_page_ren + extra_ms.get(int(r.page_index), 0.0))
                for r in ocr_outs
            ]
            first_ms = (time.perf_counter() - t_serial0) * 1000.0
            if on_page_done is not None:
                for r in serial_out:
                    on_page_done(self._attach_page_text_hygiene(r))
            self.last_pdf_stream_stats = {
                "streamed": False,
                "triage_dpi": None,
                "n_pages": len(serial_out),
                "batch_size": max(1, int(batch_size)),
                "token_cap": len(imgs),
                "peak_live_images": len(imgs),
                "owner_thread_id": threading.get_ident(),
                "first_page_ready_ms": round(first_ms, 3),
                "escalated_pages": sum(1 for r in serial_out if str(r.backend_used).startswith("ovis:")),
            }
            return serial_out

        # Two-stage ANE triage: render non-native pages at `triage_dpi` first, and re-render only escalated pages at `dpi`.
        low_imgs, low_idxs, per_page_low = self._render_pdf_subset(
            pdf_path,
            dpi=eff_triage,
            page_indices=page_indices,
            max_pixels=max_pixels,
        )
        if not low_imgs:
            return []

        low_vis = self._run_vision_batch(low_imgs, low_idxs, output_format=output_format)
        by_page: dict[int, OCRResult] = {}
        esc_idxs: list[int] = []
        esc_vis: list[OCRResult] = []
        esc_low_sizes: list[tuple[int, int]] = []
        for low_im, idx, v_res in zip(low_imgs, low_idxs, low_vis):
            if v_res.analysis is not None and v_res.analysis.needs_vlm:
                esc_idxs.append(idx)
                esc_vis.append(v_res)
                esc_low_sizes.append(low_im.size)
            else:
                by_page[idx] = self._fold_pdf_overhead(
                    v_res,
                    preprocess_extra_ms=per_page_low,
                    triage_dpi=eff_triage,
                )

        if esc_idxs:
            hi_imgs, hi_idxs, per_page_hi = self._render_pdf_subset(
                pdf_path,
                dpi=int(dpi),
                page_indices=esc_idxs,
                max_pixels=max_pixels,
            )
            # Blurry low-DPI triage can hallucinate rotation or lose fine lines on small/dense pages
            # (e.g., 254x62 at 100 DPI -> spurious 90deg rotation -> 8192-tok loop). Re-run Vision at hi DPI
            # only on escalated pages whose triage detection looks rotated, low-confidence, or sub-160px.
            refresh_pos: list[int] = []
            for pos_e, (v_res, low_sz) in enumerate(zip(esc_vis, esc_low_sizes)):
                an = getattr(v_res, "analysis", None)
                reasons = (
                    _normalize_escalation_reasons(getattr(an, "escalation_reasons", None))
                    if an is not None
                    else frozenset()
                )
                if (
                    an is None
                    or int(an.inferred_rotation_cw) % 360 != 0
                    or "rotated_page" in reasons
                    or "low_vision_confidence" in reasons
                    or min(low_sz) < 160
                ):
                    refresh_pos.append(pos_e)
            if refresh_pos:
                refreshed = self._run_vision_batch(
                    [hi_imgs[p] for p in refresh_pos],
                    [hi_idxs[p] for p in refresh_pos],
                    output_format=output_format,
                )
                for p_e, hi_r in zip(refresh_pos, refreshed):
                    esc_vis[p_e] = esc_vis[p_e].replaced_by(hi_r, "triage_refresh")
            hi_imgs, esc_vis, upscale_dpis, extra_hi_ms = self._apply_adaptive_pdf_upscale(
                pdf_path,
                hi_imgs,
                hi_idxs,
                esc_vis,
                base_dpi=int(dpi),
                output_format=output_format,
                max_pixels=max_pixels,
                apply_pre_filters=False,
            )
            bs = max(1, int(batch_size))
            chunk_outs = self._dispatch_escalated_vlm(
                hi_imgs,
                hi_idxs,
                esc_vis,
                output_format=output_format,
                table_mode=table_mode,
                batch_size=bs,
                native_pdf_texts=native_pdf_texts,
            )
            chunk_outs = self._attach_upscale_metadata(chunk_outs, base_dpi=int(dpi), upscale_dpis=upscale_dpis)
            chunk_outs = self._maybe_escalate_low_confidence_pdf_pages(
                pdf_path,
                chunk_outs,
                base_dpi=int(dpi),
                output_format=output_format,
                table_mode=table_mode,
                batch_size=bs,
                max_pixels=max_pixels,
                native_pdf_texts=native_pdf_texts,
            )
            chunk_outs = self._maybe_escalate_qwen4_pages(
                chunk_outs,
                hi_imgs,
                vision_texts=[getattr(v, "text", None) for v in esc_vis],
            )
            for res in chunk_outs:
                by_page[res.page_index] = self._fold_pdf_overhead(
                    res,
                    preprocess_extra_ms=per_page_low + per_page_hi + extra_hi_ms.get(int(res.page_index), 0.0),
                    triage_dpi=eff_triage,
                )

        serial_triage_out = [by_page[idx] for idx in low_idxs]
        first_ms = (time.perf_counter() - t_serial0) * 1000.0
        if on_page_done is not None:
            for r in serial_triage_out:
                on_page_done(self._attach_page_text_hygiene(r))
        self.last_pdf_stream_stats = {
            "streamed": False,
            "triage_dpi": int(eff_triage),
            "n_pages": len(serial_triage_out),
            "batch_size": max(1, int(batch_size)),
            "token_cap": len(low_imgs) + len(esc_idxs),
            "peak_live_images": len(low_imgs) + len(esc_idxs),
            "owner_thread_id": threading.get_ident(),
            "first_page_ready_ms": round(first_ms, 3),
            "escalated_pages": len(esc_idxs),
        }
        return serial_triage_out

    def _postprocess_pdf_results(
        self,
        pdf_path: str | Path,
        results: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        detect_packets: bool,
    ) -> list[OCRResult]:
        """Apply document-level cross-page header/footer stripping, per-page hygiene, and opt-in packet metadata."""
        if not results:
            return []

        out = list(results)
        # Preserve pre-stripped text for packet page-number reset detection even when headers/footers are stripped.
        pre_stripped_pages = [r.raw_text or r.text for r in out]

        # 1. Cross-page running header/footer stripping (strictly skipped when strip_headers_footers=False)
        if self.strip_headers_footers and output_format == "markdown" and len(out) >= 3:
            mp_dropped: list[list[str]] = []
            stripped_texts = strip_multipage_headers_footers(
                [r.text for r in out],
                vision_lines_by_page=[r.lines if r.lines else None for r in out],
                dropped_by_page=mp_dropped,
            )
            for pos, (res, new_txt) in enumerate(zip(out, stripped_texts)):
                if new_txt != res.text:
                    meta = dict(res.metadata)
                    meta["multipage_hf_stripped"] = True
                    if pos < len(mp_dropped) and mp_dropped[pos]:
                        meta["stripped_furniture"] = list(meta.get("stripped_furniture") or []) + mp_dropped[pos]
                    val = validate_markdown(new_txt, allow_html_tables=(table_mode in ("html", "hybrid")))
                    out[pos] = replace(res, text=new_txt, markdown_validation=val, metadata=meta)

        # 2. Opt-in structural PDF packet boundary detection (zero MLX, fail-safe PDFium divider scan)
        packet_meta_by_pos: list[dict[str, Any]] | None = None
        if detect_packets:
            req_indices = [int(r.page_index) for r in out]
            divs = extract_pdf_horizontal_dividers(pdf_path, page_indices=req_indices)
            if len(divs) != len(out):
                divs = [[] for _ in out]
            decision = detect_pdf_packet_boundaries(pre_stripped_pages, horizontal_dividers=divs)
            mapped_cands = [
                {
                    "page_index": int(out[c.page_index].page_index) if 0 <= c.page_index < len(out) else int(c.page_index),
                    "kind": c.kind,
                    "score": round(float(c.score), 4),
                    "detail": c.detail,
                }
                for c in decision.candidates
            ]
            boundary_pages = sorted({int(c["page_index"]) for c in mapped_cands})
            packet_meta_by_pos = []
            for pos, res in enumerate(out):
                pg_idx = int(res.page_index)
                pg_cands = [c for c in mapped_cands if int(c["page_index"]) == pg_idx]
                packet_meta_by_pos.append(
                    {
                        "is_packet": bool(decision.is_packet),
                        "score": round(float(decision.score), 4),
                        "cohesive_guard": decision.cohesive_guard,
                        "candidates": mapped_cands,
                        "boundary_pages": boundary_pages,
                        "is_boundary_page": bool(pg_cands),
                        "page_candidates": pg_cands,
                        "horizontal_dividers": divs[pos],
                        "min_lex_cos": decision.min_lex_cos,
                        "max_lex_drop": decision.max_lex_drop,
                    }
                )

        # 3. Attach per-page text_hygiene status (and packet_detection when requested)
        final_out: list[OCRResult] = []
        for pos, res in enumerate(out):
            meta = dict(res.metadata)
            meta["text_hygiene"] = check_text_hygiene(res.text, min_alpha_chars=1).to_dict()
            if packet_meta_by_pos is not None:
                meta["packet_detection"] = packet_meta_by_pos[pos]
            final_out.append(replace(res, metadata=meta))
        return final_out

    def ocr_pdf(
        self,
        pdf_path: str | Path,
        *,
        dpi: int = 300,
        triage_dpi: int | None = None,
        page_indices: Sequence[int] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        batch_size: int = 16,
        use_native_text: bool | None = None,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
        detect_packets: bool | None = None,
        stream_pdf: bool = True,
        on_page_done: Callable[[OCRResult], None] | None = None,
    ) -> list[OCRResult]:
        """OCR a PDF: emit clean native digital pages without rasterizing, then route remaining pages.

        Args:
            pdf_path: Path to the PDF document.
            dpi: Target rasterization DPI for visual OCR pages.
            triage_dpi: Optional lower DPI for initial Apple Vision layout triage.
            page_indices: Optional subset of 0-based page indices to process.
            output_format: Output format override (`"markdown"`, `"raw"`, or `"text"`).
            table_mode: Markdown table rendering mode (`"hybrid"`, `"gfm"` or `"html"`).
            batch_size: VLM batch size for escalated raster pages.
            use_native_text: Controls Tier-0 native PDF text bypass. When `None` (default),
                enabled only when `self.backend == "auto"`. Clean born-digital pages (including
                pages with small inline logos or charts) stay on Tier-0, whereas full-page or
                strip-tiled scanned pages with raster image coverage >= 70% are disqualified so
                hidden scanner OCR layers never bypass visual OCR. Pass `use_native_text=False`
                to explicitly disable Tier-0 native bypass and force visual OCR even on clean
                born-digital PDFs.
            max_pixels: Optional adaptive render pixel budget cap per page.
            detect_packets: Optional override for opt-in structural PDF packet boundary detection
                (defaults to `self.detect_packets`).
            stream_pdf: Enable bounded 3-stage ring-buffered raster PDF streaming (`True` by default).
            on_page_done: Optional streaming callback invoked once per page in strict document order
                (covering native, hybrid, and raster pages) with per-page `text_hygiene` attached and
                deferred past confidence/Qwen4 escalation when enabled. Cross-page document passes
                (`strip_headers_footers`, `detect_packets`) are applied to the full returned list.
        """
        fmt = output_format or self.output_format
        tmode = table_mode or self.table_mode
        check_native = (self.backend == "auto") if use_native_text is None else bool(use_native_text)
        eff_detect_packets = self.detect_packets if detect_packets is None else bool(detect_packets)

        with self._ovis_document_suffix_scope():
            return self._ocr_pdf_scoped(
                pdf_path,
                dpi=dpi,
                triage_dpi=triage_dpi,
                page_indices=page_indices,
                output_format=fmt,
                table_mode=tmode,
                batch_size=batch_size,
                check_native=check_native,
                max_pixels=max_pixels,
                eff_detect_packets=eff_detect_packets,
                stream_pdf=stream_pdf,
                on_page_done=on_page_done,
            )

    def _ocr_pdf_scoped(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        triage_dpi: int | None,
        page_indices: Sequence[int] | None,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        check_native: bool,
        max_pixels: int | None,
        eff_detect_packets: bool,
        stream_pdf: bool = True,
        on_page_done: Callable[[OCRResult], None] | None = None,
    ) -> list[OCRResult]:
        fmt = output_format
        tmode = table_mode

        if check_native:
            t0 = time.perf_counter()
            native_pages = extract_native_pdf_text(pdf_path, page_indices=page_indices)
            inspect_ms = (time.perf_counter() - t0) * 1000.0
            per_page_inspect = inspect_ms / max(1, len(native_pages))

            ordered_results: dict[int, OCRResult] = {}
            ordered_indices = [p.page_index for p in native_pages]
            raster_indices: list[int] = []
            raster_native_hints: dict[int, str] = {}
            hybrid_entries: list[
                tuple[
                    RenderedPDFPage,
                    PageAnalysis | None,
                    list[tuple[RegionKind, str | None, tuple[float, float, float, float] | None, str | None, int]],
                ]
            ] = []
            for p in native_pages:
                eff_chars = p.native_body_char_count if p.native_body_char_count is not None else p.native_char_count
                hygiene = check_text_hygiene(p.native_text, min_alpha_chars=1) if eff_chars > 0 else None
                is_clean = (
                    p.native_control_char_count == 0
                    and p.native_garbled_ratio < _NATIVE_MAX_GARBLED_RATIO
                    and (hygiene is not None and hygiene.is_usable)
                )
                native_pa = (
                    analyze_page_from_lines(
                        p.lines,
                        None,
                        int(round(p.width_pt)),
                        int(round(p.height_pt)),
                        native_text=True,
                    )
                    if (is_clean and p.lines)
                    else None
                )
                native_reasons = (
                    _normalize_escalation_reasons(getattr(native_pa, "escalation_reasons", None))
                    if native_pa is not None
                    else frozenset()
                )
                layout_needs_vlm = bool(native_pa is not None and native_pa.needs_vlm)
                two_col_bypassed = bool(
                    layout_needs_vlm
                    and is_clean
                    and _is_clean_two_column_native_prose(p, native_pa, native_reasons=native_reasons)
                )
                if two_col_bypassed:
                    layout_needs_vlm = False
                is_dense_outlined_vector = (
                    p.image_count == 0
                    and p.path_count >= _NATIVE_OUTLINED_DENSE_MIN_PATHS
                    and p.path_count > eff_chars * _NATIVE_OUTLINED_DENSE_PATH_PER_CHAR
                )
                is_full_page_scan = p.image_count >= 1 and (
                    p.image_area_ratio >= _NATIVE_SCAN_IMAGE_AREA_RATIO
                    or p.max_image_area_ratio >= _NATIVE_SCAN_IMAGE_AREA_RATIO
                )
                has_form_widgets = int(getattr(p, "form_widget_count", 0) or 0) > 0
                can_native_eligible = (
                    is_clean
                    and not is_dense_outlined_vector
                    and not is_full_page_scan
                    and not has_form_widgets
                    and (
                        eff_chars >= _NATIVE_MIN_CHARS
                        or (eff_chars > 0 and p.image_count == 0 and p.path_count < _NATIVE_OUTLINED_TEXT_MAX_PATHS)
                    )
                )
                splice_handled = False
                if (
                    self.region_routing
                    and fmt == "markdown"
                    and can_native_eligible
                    and not two_col_bypassed
                    and (not layout_needs_vlm or bool(native_reasons))
                    and native_reasons.issubset(_ALLOWED_DIGITAL_SPLICE_REASONS)
                    and p.lines
                    and p.image_count == 0
                ):
                    specs, disp = analyze_digital_pdf_splice(p)
                    # Fail closed: allow `single_column_clean` to override only non-empty benign
                    # column-count false positives (`two_column_layout` / `multi_column_table`),
                    # never `financial_table`, `high_digit_density`, `formula_or_math`, empty/missing
                    # reasons when `needs_vlm=True`, or any future escalation reason.
                    if (
                        disp == "single_column_clean"
                        and native_reasons
                        and native_reasons.issubset(_ALLOWED_SINGLE_COL_CLEAN_REASONS)
                    ):
                        layout_needs_vlm = False
                    elif disp == "splice_tables" and specs:
                        hybrid_entries.append((p, native_pa, specs))
                        splice_handled = True

                if splice_handled:
                    continue
                if can_native_eligible and (not layout_needs_vlm):
                    ordered_results[p.page_index] = self._build_native_result(
                        p,
                        output_format=fmt,
                        table_mode=tmode,
                        inspect_ms=per_page_inspect,
                        native_analysis=native_pa,
                    )
                else:
                    raster_indices.append(p.page_index)
                    if is_clean and (not is_full_page_scan) and p.native_text and len(p.native_text.strip()) >= 20:
                        raster_native_hints[p.page_index] = p.native_text.strip()

            if hybrid_entries:
                spliced = self._try_hybrid_native_pdf_pages(
                    pdf_path,
                    hybrid_entries,
                    dpi=int(dpi),
                    output_format=fmt,
                    table_mode=tmode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    inspect_ms_per_page=per_page_inspect,
                )
                for p_h, _pa_h, _sp_h in hybrid_entries:
                    if p_h.page_index in spliced:
                        ordered_results[p_h.page_index] = spliced[p_h.page_index]
                    else:
                        raster_indices.append(p_h.page_index)
                        if p_h.native_text and len(p_h.native_text.strip()) >= 20:
                            raster_native_hints[p_h.page_index] = p_h.native_text.strip()

            emit_pos = 0

            def _emit_ordered_prefix() -> None:
                nonlocal emit_pos
                if on_page_done is None:
                    return
                while emit_pos < len(ordered_indices):
                    pg_idx_e = ordered_indices[emit_pos]
                    if pg_idx_e not in ordered_results:
                        break
                    on_page_done(self._attach_page_text_hygiene(ordered_results[pg_idx_e]))
                    emit_pos += 1

            _emit_ordered_prefix()

            def _on_raster_page_done(res: OCRResult) -> None:
                ordered_results[res.page_index] = res
                _emit_ordered_prefix()

            if raster_indices:
                for res in self._run_raster_pdf_pages(
                    pdf_path,
                    dpi=int(dpi),
                    triage_dpi=triage_dpi,
                    page_indices=raster_indices,
                    output_format=fmt,
                    table_mode=tmode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    native_pdf_texts=raster_native_hints or None,
                    stream_pdf=stream_pdf,
                    on_page_done=(_on_raster_page_done if on_page_done is not None else None),
                ):
                    ordered_results[res.page_index] = res
                _emit_ordered_prefix()

            return self._postprocess_pdf_results(
                pdf_path,
                [ordered_results[idx] for idx in ordered_indices],
                output_format=fmt,
                table_mode=tmode,
                detect_packets=eff_detect_packets,
            )

        raster_results = self._run_raster_pdf_pages(
            pdf_path,
            dpi=int(dpi),
            triage_dpi=triage_dpi,
            page_indices=page_indices,
            output_format=fmt,
            table_mode=tmode,
            batch_size=batch_size,
            max_pixels=max_pixels,
            stream_pdf=stream_pdf,
            on_page_done=on_page_done,
        )
        return self._postprocess_pdf_results(
            pdf_path,
            raster_results,
            output_format=fmt,
            table_mode=tmode,
            detect_packets=eff_detect_packets,
        )

    def ocr_parquet(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        input_col: str | None = None,
        shard_rows: int = 64,
        limit: int | None = None,
        resume: bool = True,
        compression: str = "zstd",
        dpi: int = 180,
        triage_dpi: int = 72,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
        batch_size: int = 16,
        prompt: str | None = None,
        schema: str | dict[str, Any] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        skip_errors: bool = False,
    ) -> dict[str, Any]:
        """Stream PDF/image rows from Parquet file(s) with atomic sharded checkpoints and resume."""
        import io
        import json
        import os

        import pyarrow as pa
        import pyarrow.parquet as pq
        from fast_shared.parquet_pipeline import (
            _load_manifest,
            _resolve_parquet_compression,
            _save_manifest,
            resolve_input_files,
        )

        files = resolve_input_files(input_path)
        out_raw = str(output_path).strip()
        single_file_target = out_raw.lower().endswith(".parquet")
        out_target = Path(out_raw).expanduser().resolve()
        shard_dir = (
            out_target.parent / f".{out_target.stem}_shards"
            if single_file_target
            else out_target
        )
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = shard_dir / "manifest.json"
        if single_file_target:
            out_target.parent.mkdir(parents=True, exist_ok=True)

        step = max(1, int(shard_rows))
        eff_bs = max(1, int(batch_size))
        row_budget = None if limit is None else max(0, int(limit))
        fmt: OutputFormat = output_format or self.output_format
        tmode: MarkdownTableMode = table_mode or self.table_mode
        schema_cfg = (
            None
            if schema is None
            else (schema if isinstance(schema, str) else json.dumps(schema, sort_keys=True, ensure_ascii=False))
        )
        run_config: dict[str, Any] = {
            "backend": self.backend,
            "output_format": fmt,
            "table_mode": tmode,
            "strict_markdown_grammar": bool(self.strict_markdown_grammar),
            "dpi": int(dpi),
            "triage_dpi": int(triage_dpi),
            "max_pixels": None if max_pixels is None else int(max_pixels),
            "prompt": prompt,
            "schema": schema_cfg,
            "input_col": input_col,
            "shard_rows": step,
            "input_files": [[f.name, int(f.stat().st_size)] for f in files],
        }
        if self.conformal_escalation_rule is not None:
            run_config["target_unescalated_risk"] = self.conformal_escalation_rule.alpha
            if self.conformal_escalation_rule.guarantee_type != DEFAULT_CONFORMAL_GUARANTEE_TYPE:
                run_config["conformal_guarantee"] = self.conformal_escalation_rule.guarantee_type
            if self.conformal_escalation_rule.delta is not None:
                run_config["conformal_delta"] = self.conformal_escalation_rule.delta
            if self.conformal_escalation_rule.grid_size is not None:
                run_config["conformal_grid_size"] = self.conformal_escalation_rule.grid_size
            run_config["conformal_threshold_kind"] = self.conformal_escalation_rule.threshold_kind
            run_config["conformal_threshold"] = self.conformal_escalation_rule.threshold
            run_config["conformal_calibration_sha256"] = self.conformal_escalation_rule.calibration_sha256

        prev_manifest: dict[str, Any] = _load_manifest(manifest_path) if resume else {}
        config_matches = (
            bool(prev_manifest)
            and isinstance(prev_manifest.get("config"), dict)
            and prev_manifest.get("config") == run_config
        )
        if not resume or (prev_manifest and not config_matches):
            completed_shards: dict[str, dict[str, Any]] = {}
            for stale in shard_dir.glob("part-*.parquet"):
                stale.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
        else:
            completed_raw = prev_manifest.get("completed_shards")
            completed_shards = dict(completed_raw) if isinstance(completed_raw, dict) else {}

        manifest: dict[str, Any] = {
            "version": 2,
            "input_path": str(input_path),
            "backend": self.backend,
            "output_format": fmt,
            "table_mode": tmode,
            "shard_rows": step,
            "config": run_config,
            "completed_shards": completed_shards,
        }

        total_rows = 0
        processed_rows = 0
        skipped_rows = 0
        valid_rows = 0
        completed_count = 0
        skipped_count = 0
        total_ms = 0.0
        shard_files: list[Path] = []
        global_shard_idx = 0

        def _is_valid_json_text(txt: str) -> bool:
            try:
                json.loads(txt)
                return True
            except Exception:
                return False

        def _resolve_rel_path(raw_val: str, base_file: Path) -> Path:
            p = Path(raw_val).expanduser()
            if not p.is_file():
                rel = base_file.parent / p
                if rel.is_file():
                    return rel
            return p

        def _page_evidence(res: OCRResult) -> dict[str, Any]:
            # The row already contains the joined text. Record boundaries and only distinct raw reads.
            record = {
                "page_index": res.page_index, "backend_used": res.backend_used, "text_length": len(res.text),
                "complete": res.complete, "finish_reason": res.finish_reason, "attempts": res.attempts,
                "incomplete_reason": res.incomplete_reason,
                "rotation_applied_cw": res.rotation_applied_cw, "cropped_box_px": res.cropped_box_px,
            }
            if res.raw_text != res.text:
                record["raw_text"] = res.raw_text
            if res.initial_raw_text != res.raw_text:
                record["initial_raw_text"] = res.initial_raw_text
            return record

        def _valid_page(res: OCRResult) -> bool:
            if not res.complete:
                return False
            if schema is not None:
                return _is_valid_json_text(res.text)
            if res.metadata.get("empty_read") == "blank":
                return True
            return res.markdown_validation.valid if res.markdown_validation is not None else bool(res.text.strip())

        def _format_image_outcome(res: OCRResult) -> tuple[str, str, bool, float, dict[str, Any]]:
            meta = {
                "page_count": 1,
                "page_evidence": [_page_evidence(res)],
                "page_index": int(res.page_index),
                "output_format": res.output_format,
                "table_mode": res.table_mode,
                "rotation_applied_cw": int(res.rotation_applied_cw),
                "finish_reason": res.finish_reason,
                "generated_tokens": int(res.timings.generated_tokens),
                "decode_tps": float(res.timings.decode_tps),
                "metadata": res.metadata,
            }
            return res.text, res.backend_used, _valid_page(res), float(res.timings.total_ms), meta

        def _ocr_pdf_row(
            pdf_p: Path,
            page_idxs: list[int] | None,
        ) -> tuple[str, str, bool, float, dict[str, Any]]:
            if schema is not None or prompt is not None:
                if self.backend == "apple-vision":
                    raise ValueError("Parquet `schema`/`prompt` extraction requires backend 'ovis' or 'auto'.")
                rendered_pages = render_pdf_pages(
                    pdf_p,
                    dpi=int(dpi),
                    page_indices=page_idxs,
                    include_native_text=False,
                    max_pixels=max_pixels,
                )
                ovis = self._get_ovis_engine()
                valid_rp = [rp for rp in rendered_pages if rp.image is not None]
                imgs_rp = [rp.image for rp in valid_rp if rp.image is not None]
                idxs_rp = [rp.page_index for rp in valid_rp]
                try:
                    pages = ovis.ocr_images(
                        imgs_rp,
                        page_indices=idxs_rp,
                        prompt=prompt,
                        schema=schema,
                        output_format=fmt,
                        table_mode=tmode,
                        batch_size=eff_bs,
                    )
                finally:
                    for im_rp in imgs_rp:
                        im_rp.close()
            else:
                pages = self.ocr_pdf(
                    pdf_p,
                    dpi=int(dpi),
                    triage_dpi=int(triage_dpi),
                    page_indices=page_idxs,
                    output_format=fmt,
                    table_mode=tmode,
                    batch_size=eff_bs,
                    max_pixels=max_pixels,
                )
            ocr_txt = "\n\n".join(r.text for r in pages)
            backends = ",".join(dict.fromkeys(r.backend_used for r in pages)) if pages else self.backend
            is_valid = bool(pages) and all(_valid_page(r) for r in pages)
            row_ms = sum(float(r.timings.total_ms) for r in pages)
            meta = {
                "page_count": len(pages),
                "page_evidence": [_page_evidence(r) for r in pages],
                "page_indices": [int(r.page_index) for r in pages],
                "output_format": pages[0].output_format if pages else fmt,
                "table_mode": pages[0].table_mode if pages else tmode,
                "finish_reasons": [r.finish_reason for r in pages],
                "generated_tokens": sum(int(r.timings.generated_tokens) for r in pages),
                "metadata": pages[0].metadata if len(pages) == 1 else [r.metadata for r in pages],
            }
            return ocr_txt, backends, is_valid, row_ms, meta

        parquet_governor = LiveMemoryGovernor(min_b_slots=1)
        parquet_reclaimer = WaveMemoryReclaimer()

        def _process_shard_table(
            slice_table: pa.Table,
            src_file: Path,
            shard_path: Path,
            shard_key: str,
            row_start: int,
            row_end: int,
        ) -> None:
            nonlocal completed_count, processed_rows, total_rows, valid_rows, total_ms
            shard_len = int(slice_table.num_rows)
            cols = slice_table.to_pydict()
            row_outcomes: list[tuple[str, str, bool, float, dict[str, Any]] | None] = [None] * shard_len
            pending_image_rows: list[tuple[int, Any]] = []

            for r_idx in range(shard_len):
                try:
                    cand_cols = (
                        [input_col]
                        if input_col is not None
                        else [c for c in ("pdf_path", "image_path", "image_bytes", "image") if c in cols]
                    )
                    chosen_col: str | None = None
                    raw_val: Any = None
                    for col_name in cand_cols:
                        if col_name not in cols:
                            raise KeyError(
                                f"Column {col_name!r} not found in {src_file.name}; available={list(cols)}"
                            )
                        val = cols[col_name][r_idx]
                        if val is not None:
                            chosen_col = col_name
                            raw_val = val
                            break
                    if chosen_col is None:
                        raise ValueError(f"No non-null OCR source found at row {r_idx} of {src_file.name}")

                    if chosen_col == "pdf_path" or (
                        isinstance(raw_val, (str, Path)) and str(raw_val).lower().endswith(".pdf")
                    ):
                        pdf_p = _resolve_rel_path(str(raw_val), src_file)
                        page_idxs: list[int] | None = None
                        if "page_index" in cols and cols["page_index"][r_idx] is not None:
                            page_idxs = [int(cols["page_index"][r_idx])]
                        row_outcomes[r_idx] = _ocr_pdf_row(pdf_p, page_idxs)
                    else:
                        pending_image_rows.append((r_idx, raw_val))
                except Exception as exc:
                    if not skip_errors:
                        raise
                    row_outcomes[r_idx] = (
                        "",
                        f"error:{self.backend}",
                        False,
                        0.0,
                        {"error": f"{type(exc).__name__}: {exc}"},
                    )

            has_mlx_loaded = "mlx.core" in sys.modules
            shard_bs = eff_bs
            try:
                shard_bs = max(
                    1,
                    int(
                        parquet_governor.adapt(
                            eff_bs,
                            apply_mlx=has_mlx_loaded,
                        ).b_slots
                    ),
                )
            except Exception:
                shard_bs = eff_bs

            for c0 in range(0, len(pending_image_rows), shard_bs):
                chunk = pending_image_rows[c0 : c0 + shard_bs]
                opened_images: list[Image.Image] = []
                batch_items: list[tuple[int, Image.Image | Path]] = []
                try:
                    for r_idx, raw_val in chunk:
                        try:
                            if isinstance(raw_val, dict):
                                if raw_val.get("bytes") is not None:
                                    rgb = _decode_bytes_to_rgb_white(bytes(raw_val["bytes"]))
                                    opened_images.append(rgb)
                                    img_src: Image.Image | Path = rgb
                                elif raw_val.get("path"):
                                    img_src = _resolve_rel_path(str(raw_val["path"]), src_file)
                                else:
                                    raise ValueError(f"Unsupported image dict at row {r_idx}: keys={list(raw_val)}")
                            elif isinstance(raw_val, (bytes, bytearray, memoryview)):
                                rgb = _decode_bytes_to_rgb_white(bytes(raw_val))
                                opened_images.append(rgb)
                                img_src = rgb
                            else:
                                img_src = _resolve_rel_path(str(raw_val), src_file)
                            batch_items.append((r_idx, img_src))
                        except Exception as exc:
                            if not skip_errors:
                                raise
                            row_outcomes[r_idx] = (
                                "",
                                f"error:{self.backend}",
                                False,
                                0.0,
                                {"error": f"{type(exc).__name__}: {exc}"},
                            )

                    if batch_items:
                        batch_srcs = [src for _, src in batch_items]
                        try:
                            if schema is not None or prompt is not None:
                                if self.backend == "apple-vision":
                                    raise ValueError(
                                        "Parquet `schema`/`prompt` extraction requires backend 'ovis' or 'auto'."
                                    )
                                ovis = self._get_ovis_engine()
                                ovis_batch_fn = getattr(ovis, "ocr_images", None)
                                if callable(ovis_batch_fn):
                                    kw = _filter_accepted_kwargs(
                                        ovis_batch_fn,
                                        {
                                            "prompt": prompt,
                                            "schema": schema,
                                            "output_format": fmt,
                                            "table_mode": tmode,
                                            "batch_size": shard_bs,
                                        },
                                    )
                                    batch_res = list(ovis_batch_fn(batch_srcs, **kw))
                                else:
                                    batch_res = [
                                        ovis.ocr_image(
                                            src,
                                            prompt=prompt,
                                            schema=schema,
                                            output_format=fmt,
                                            table_mode=tmode,
                                        )
                                        for src in batch_srcs
                                    ]
                            else:
                                batch_res = self.ocr_images(
                                    batch_srcs,
                                    output_format=fmt,
                                    table_mode=tmode,
                                    batch_size=shard_bs,
                                )
                            if len(batch_res) != len(batch_items):
                                raise RuntimeError(
                                    f"ocr_images returned {len(batch_res)} results for {len(batch_items)} rows"
                                )
                            for (r_idx, _), res in zip(batch_items, batch_res):
                                row_outcomes[r_idx] = _format_image_outcome(res)
                        except Exception:
                            if not skip_errors:
                                raise
                            for r_idx, src in batch_items:
                                try:
                                    if schema is not None or prompt is not None:
                                        if self.backend == "apple-vision":
                                            raise ValueError(
                                                "Parquet `schema`/`prompt` extraction requires backend 'ovis' or 'auto'."
                                            )
                                        res = self._get_ovis_engine().ocr_image(
                                            src,
                                            prompt=prompt,
                                            schema=schema,
                                            output_format=fmt,
                                            table_mode=tmode,
                                        )
                                    else:
                                        res = self.ocr_image(
                                            src,
                                            output_format=fmt,
                                            table_mode=tmode,
                                        )
                                    row_outcomes[r_idx] = _format_image_outcome(res)
                                except Exception as row_exc:
                                    row_outcomes[r_idx] = (
                                        "",
                                        f"error:{self.backend}",
                                        False,
                                        0.0,
                                        {"error": f"{type(row_exc).__name__}: {row_exc}"},
                                    )
                finally:
                    for opened_rgb in opened_images:
                        opened_rgb.close()

            ocr_texts: list[str] = []
            backends: list[str] = []
            valids: list[bool] = []
            row_times: list[float] = []
            meta_jsons: list[str] = []
            shard_valid = 0
            shard_ms = 0.0
            for outcome in row_outcomes:
                assert outcome is not None
                txt, b_used, ok, r_ms, meta = outcome
                ocr_texts.append(txt)
                backends.append(b_used)
                valids.append(bool(ok))
                row_times.append(round(float(r_ms), 3))
                meta_jsons.append(json.dumps(meta, ensure_ascii=False))
                if ok:
                    shard_valid += 1
                shard_ms += float(r_ms)

            out_cols = {
                name: slice_table.column(name)
                for name in slice_table.column_names
                if name not in ("ocr_text", "backend_used", "ocr_valid", "total_ms", "metadata_json")
            }
            out_cols["ocr_text"] = pa.array(ocr_texts, type=pa.string())
            out_cols["backend_used"] = pa.array(backends, type=pa.string())
            out_cols["ocr_valid"] = pa.array(valids, type=pa.bool_())
            out_cols["total_ms"] = pa.array(row_times, type=pa.float64())
            out_cols["metadata_json"] = pa.array(meta_jsons, type=pa.string())
            out_table = pa.table(out_cols)

            tmp_shard = shard_path.with_name(f".{shard_path.name}.tmp.{os.getpid()}")
            try:
                pq.write_table(
                    out_table,
                    str(tmp_shard),
                    compression=_resolve_parquet_compression(out_table.schema, compression),
                )
                os.replace(tmp_shard, shard_path)
            except BaseException:
                tmp_shard.unlink(missing_ok=True)
                raise

            completed_shards[shard_key] = {
                "file": shard_path.name,
                "source_file": str(src_file),
                "row_start": int(row_start),
                "row_end": int(row_end),
                "rows": int(shard_len),
                "valid_rows": int(shard_valid),
                "total_ms": round(shard_ms, 3),
            }
            _save_manifest(manifest_path, manifest)

            shard_files.append(shard_path)
            completed_count += 1
            processed_rows += shard_len
            total_rows += shard_len
            valid_rows += shard_valid
            total_ms += shard_ms
            loaded_mx = sys.modules.get("mlx.core")
            if loaded_mx is not None:
                parquet_reclaimer.reclaim(batch_w=shard_bs, n_docs=shard_len, mx_mod=loaded_mx)

        for file_idx, src_file in enumerate(files):
            pf = pq.ParquetFile(src_file)
            file_rows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
            if file_rows <= 0:
                continue
            remaining_for_file = file_rows if row_budget is None else min(file_rows, max(0, row_budget - total_rows))
            if remaining_for_file <= 0:
                break

            pending_shards: list[tuple[int, int, str, Path]] = []
            for row_start in range(0, remaining_for_file, step):
                row_end = min(remaining_for_file, row_start + step)
                shard_len = row_end - row_start
                shard_key = f"{file_idx:04d}:{src_file.name}:{row_start}:{row_end}"
                shard_name = f"part-{global_shard_idx:05d}.parquet"
                shard_path = shard_dir / shard_name
                global_shard_idx += 1

                prev_entry = completed_shards.get(shard_key) if resume else None
                if prev_entry is not None:
                    prev_file = shard_dir / str(prev_entry.get("file", shard_name))
                    if (
                        prev_file.is_file()
                        and prev_file.stat().st_size > 0
                        and int(prev_entry.get("rows", shard_len)) == shard_len
                    ):
                        shard_files.append(prev_file)
                        skipped_count += 1
                        skipped_rows += shard_len
                        total_rows += shard_len
                        valid_rows += int(prev_entry.get("valid_rows", 0))
                        total_ms += float(prev_entry.get("total_ms", 0.0))
                        continue

                pending_shards.append((row_start, row_end, shard_key, shard_path))

            if not pending_shards:
                continue

            rg_bounds: list[tuple[int, int, int]] = []
            cur_rg_row = 0
            for rg_idx in range(pf.num_row_groups):
                rg_rows = int(pf.metadata.row_group(rg_idx).num_rows)
                rg_bounds.append((rg_idx, cur_rg_row, cur_rg_row + rg_rows))
                cur_rg_row += rg_rows

            p_idx = 0
            accum_batches: list[pa.RecordBatch] = []
            accum_rows = 0
            for rg_idx, rg_start, rg_end in rg_bounds:
                if p_idx >= len(pending_shards):
                    break
                if not any(s0 < rg_end and s1 > rg_start for s0, s1, _, _ in pending_shards[p_idx:]):
                    continue
                cur_rb_row = rg_start
                for rb in pf.iter_batches(batch_size=step, row_groups=[rg_idx]):
                    rb_start = cur_rb_row
                    rb_end = rb_start + int(rb.num_rows)
                    cur_rb_row = rb_end
                    while p_idx < len(pending_shards):
                        s0, s1, shard_key, shard_path = pending_shards[p_idx]
                        if s0 >= rb_end:
                            break
                        if s1 <= rb_start:
                            p_idx += 1
                            continue
                        ov_start = max(s0, rb_start)
                        ov_end = min(s1, rb_end)
                        need_start = s0 + accum_rows
                        if ov_end > need_start:
                            slice_start = max(0, max(ov_start, need_start) - rb_start)
                            slice_len = ov_end - max(ov_start, need_start)
                            if slice_len > 0:
                                accum_batches.append(rb.slice(slice_start, slice_len))
                                accum_rows += slice_len
                        if accum_rows == (s1 - s0):
                            slice_table = pa.Table.from_batches(accum_batches, schema=rb.schema)
                            accum_batches.clear()
                            accum_rows = 0
                            _process_shard_table(slice_table, src_file, shard_path, shard_key, s0, s1)
                            p_idx += 1
                        else:
                            break

        final_output: Path = out_target if single_file_target else shard_dir
        if single_file_target:
            tmp_final = out_target.with_name(f".{out_target.name}.tmp.{os.getpid()}")
            writer: pq.ParquetWriter | None = None
            try:
                if shard_files:
                    for sp in shard_files:
                        tbl = pq.read_table(sp)
                        if writer is None:
                            writer = pq.ParquetWriter(
                                str(tmp_final),
                                tbl.schema,
                                compression=_resolve_parquet_compression(tbl.schema, compression),
                            )
                        writer.write_table(tbl)
                else:
                    empty_tbl = pa.table(
                        {
                            "ocr_text": pa.array([], type=pa.string()),
                            "backend_used": pa.array([], type=pa.string()),
                            "ocr_valid": pa.array([], type=pa.bool_()),
                            "total_ms": pa.array([], type=pa.float64()),
                            "metadata_json": pa.array([], type=pa.string()),
                        }
                    )
                    pq.write_table(empty_tbl, str(tmp_final))
                if writer is not None:
                    writer.close()
                    writer = None
                os.replace(tmp_final, out_target)
            except BaseException:
                if writer is not None:
                    writer.close()
                tmp_final.unlink(missing_ok=True)
                raise
            shutil.rmtree(shard_dir, ignore_errors=True)

        return {
            "input_files": [str(f) for f in files],
            "output_path": str(final_output),
            "shard_dir": str(shard_dir),
            "manifest_path": str(manifest_path),
            "total_rows": int(total_rows),
            "processed_rows": int(processed_rows),
            "skipped_rows": int(skipped_rows),
            "completed_shards": int(completed_count),
            "skipped_shards": int(skipped_count),
            "valid_rows": int(valid_rows),
            "total_ms": round(total_ms, 3),
            "shard_files": [] if single_file_target else [str(p) for p in shard_files],
        }

    def close(self) -> None:
        """Release the lazily initialized VLM engine if loaded."""
        self._detach_batch_suffix_from_ovis(recreate_if_active=True)
        if self._ovis is not None:
            close_fn = getattr(self._ovis, "close", None)
            if callable(close_fn):
                close_fn()
            self._ovis = None

    def __enter__(self) -> AutoOCRPipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class FastOCR(AutoOCRPipeline):
    """High-level facade for zero-training Apple Silicon OCR (`apple-vision`, `ovis`, or `auto`)."""

    @property
    def pipeline(self) -> AutoOCRPipeline:
        return self


def ocr_parquet(
    input_path: str | Path,
    output_path: str | Path,
    *,
    backend: OCRBackend = "auto",
    model_path: str | Path | None = None,
    input_col: str | None = None,
    shard_rows: int = 64,
    limit: int | None = None,
    resume: bool = True,
    compression: str = "zstd",
    dpi: int = 180,
    triage_dpi: int = 72,
    max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
    batch_size: int = 16,
    prompt: str | None = None,
    schema: str | dict[str, Any] | None = None,
    output_format: OutputFormat = "markdown",
    table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE,
    strict_markdown_grammar: bool = False,
    zoom_recover: ZoomRecoverMode = False,
    adaptive_resolution: bool = True,
    deskew: bool | str = "auto",
    region_routing: bool = False,
    speculative: SpeculativeMode = "auto",
    kv_i8: bool | str | None = None,
    gdn_state_mode: str | None = None,
    drop_white_patches: bool | None = None,
    latin_only: bool | None = None,
    low_confidence_escape: bool | None = None,
    prompt_first: bool = False,
    target_unescalated_risk: float | None = None,
    conformal_calibration_path: str | Path | None = None,
    conformal_guarantee: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    conformal_delta: float = DEFAULT_CONFORMAL_DELTA,
    conformal_grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
    memory_limit_gb: float | None = None,
    cache_limit_gb: float | None = None,
    skip_errors: bool = False,
    pipeline: AutoOCRPipeline | None = None,
) -> dict[str, Any]:
    """Stream OCR across Parquet document/image rows with sharded checkpoints and resume."""
    if pipeline is not None:
        return pipeline.ocr_parquet(
            input_path,
            output_path,
            input_col=input_col,
            shard_rows=shard_rows,
            limit=limit,
            resume=resume,
            compression=compression,
            dpi=dpi,
            triage_dpi=triage_dpi,
            max_pixels=max_pixels,
            batch_size=batch_size,
            prompt=prompt,
            schema=schema,
            output_format=output_format,
            table_mode=table_mode,
            skip_errors=skip_errors,
        )
    with AutoOCRPipeline(
        backend=backend,
        output_format=output_format,
        table_mode=table_mode,
        strict_markdown_grammar=strict_markdown_grammar,
        zoom_recover=zoom_recover,
        model_path=model_path,
        adaptive_resolution=adaptive_resolution,
        deskew=deskew,
        region_routing=region_routing,
        speculative=speculative,
        kv_i8=kv_i8,
        gdn_state_mode=gdn_state_mode,
        drop_white_patches=drop_white_patches,
        latin_only=latin_only,
        low_confidence_escape=low_confidence_escape,
        prompt_first=prompt_first,
        target_unescalated_risk=target_unescalated_risk,
        conformal_calibration_path=conformal_calibration_path,
        conformal_guarantee=conformal_guarantee,
        conformal_delta=conformal_delta,
        conformal_grid_size=conformal_grid_size,
        memory_limit_gb=memory_limit_gb,
        cache_limit_gb=cache_limit_gb,
    ) as pipe:
        return pipe.ocr_parquet(
            input_path,
            output_path,
            input_col=input_col,
            shard_rows=shard_rows,
            limit=limit,
            resume=resume,
            compression=compression,
            dpi=dpi,
            triage_dpi=triage_dpi,
            max_pixels=max_pixels,
            batch_size=batch_size,
            prompt=prompt,
            schema=schema,
            output_format=output_format,
            table_mode=table_mode,
            skip_errors=skip_errors,
        )


__all__ = [
    "AutoOCRPipeline",
    "FastOCR",
    "ocr_parquet",
    "order_batch_by_structured_suffix_key",
    "structured_suffix_cache_key",
]
