"""Exact SHA-256 verbatim span store and deterministic `FSTX0001` scans (NumPy-only).

Clean-room production implementation of the retained `fs-3n29` / `fs-b2ob` storage layer:
  1. Bounded exact source-span bookmarks (`ContextBookmarkIndex`, `SourceSpanBookmark`,
     `ChunkSpanRecord`) wrapping `fast_search.seekable_text` (`FSTX0001`),
     `fast_search.vpack` (`e8_2b`), and `fast_search.hybrid` (`BM25Index`, `tmm_cc_fuse`
     with production default weights `(1.0, 0.25)`).
  2. Strict fail-closed verification on every span lookup: rejects stale/wrong source or
     chunk SHA-256 digests, cross-document handle mismatches, tampered `FSTX0001` frames,
     out-of-range or mid-codepoint UTF-8 byte/char spans, and byte/token budget overflows.
  3. Deterministic pure-CPU full-document `FSTX0001` scans (`count_matches`, `section_scan`)
     that stream and SHA-256-verify every chunk with cross-chunk contiguous matching and
     conditional word boundaries (0 GPU bytes).
  4. Optional bounded zero-neural structural TOC helper (`build_structural_toc`) honoring a
     hard `max_tokens` cap without building the killed static ~4K K-means/DPCM symbolic map.

Strictly NumPy + Python stdlib only: ZERO `mlx` or `fast_shared` imports.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import struct
import tempfile
import time
from typing import Any

import numpy as np

from .bm25_wire import FSBM2Index, open_bm25_wire, pack_bm25_from_index, pack_bm25_wire
from .hybrid import BM25Index, tmm_cc_fuse, tokenize_lexical
from .seekable_text import (
    DictTrainer,
    FrameCodec,
    SeekableTextStore,
    open_seekable_text_store,
    pack_seekable_text_store,
)
from .vpack import VPackV3Codec, VPackV3MmapHandle, open_vpack_v3, write_vpack_v3

BOOKMARK_MANIFEST_MAGIC: str = "fast_search.context_bookmarks.v1"
BOOKMARK_MANIFEST_SCHEMA_VERSION: str = "1"
DEFAULT_HYBRID_WEIGHTS: tuple[float, float] = (1.0, 0.25)
DEFAULT_HYBRID_THEORETICAL_MINS: tuple[float | None, float | None] = (None, 0.0)
DEFAULT_VPACK_CODEC: VPackV3Codec = "e8_2b"

_SPAN_RECORD_STRUCT = struct.Struct("<QQQQI")  # byte_start, byte_end, char_start, char_end, token_estimate
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)

_HEADING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[(?:Article|Contract|Policy|Section|Exhibit|Schedule)\s*:\s*([^\]]+)\]", re.IGNORECASE),
    re.compile(r"(?m)^\s*#{1,6}\s+([^\r\n]+)$"),
    re.compile(r"(?m)^\s*(?:ARTICLE|SECTION|CHAPTER|CLAUSE|EXHIBIT)\s+[A-Z0-9IVX]+(?:[.\-:)\s]+([^\r\n]*))?$", re.IGNORECASE),
    re.compile(r"(?m)^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
)
_HEADING_CONT_SUFFIX_RE = re.compile(r"\s*\((?:cont\.|clause\s+\d+|key\s+clause)\)\s*$", re.IGNORECASE)


class ContextBookmarkError(ValueError):
    """Base exception for context bookmark validation and recovery errors."""


class BookmarkIntegrityError(ContextBookmarkError):
    """Raised on SHA-256 mismatch, tampered FSTX0001 frame, cross-doc mismatch, or corrupt manifest."""


class BookmarkSpanError(ContextBookmarkError):
    """Raised on invalid chunk ID, out-of-range offsets, non-UTF-8 input, or mid-codepoint byte split."""


class BookmarkBudgetError(ContextBookmarkError):
    """Raised when a requested recovery or TOC exceeds configured byte or token budgets."""


def _validate_sha256_hex(digest: str, label: str) -> str:
    if not isinstance(digest, str):
        raise BookmarkIntegrityError(f"{label} must be a 64-char hex SHA-256 string")
    norm = digest.strip().lower()
    if not _SHA256_HEX_RE.match(norm):
        raise BookmarkIntegrityError(f"Invalid {label} SHA-256 hex digest: {digest!r}")
    return norm


def _validate_nonneg_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise BookmarkSpanError(f"{label} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < 0:
        raise BookmarkSpanError(f"{label} must be >= 0, got {out}")
    return out


def _validate_hybrid_weights(
    weights: Any,
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[float, float]:
    if isinstance(weights, (str, bytes)) or not isinstance(weights, Sequence) or len(weights) != 2:
        raise error_cls(f"hybrid_weights must be a 2-tuple of finite non-negative floats, got {weights!r}")
    out: list[float] = []
    for idx, val in enumerate(weights):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
            raise error_cls(f"hybrid_weights[{idx}] must be numeric, got {type(val).__name__}")
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise error_cls(f"hybrid_weights[{idx}] must be finite and >= 0, got {val!r}")
        out.append(fval)
    if out[0] + out[1] <= 0.0:
        raise error_cls(f"hybrid_weights must have positive sum, got {tuple(out)!r}")
    return (out[0], out[1])


def _validate_hybrid_tmins(
    tmins: Any,
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[float | None, float | None]:
    if isinstance(tmins, (str, bytes)) or not isinstance(tmins, Sequence) or len(tmins) != 2:
        raise error_cls(f"hybrid_theoretical_mins must be a 2-tuple of float | None, got {tmins!r}")
    out: list[float | None] = []
    for idx, val in enumerate(tmins):
        if val is None:
            out.append(None)
            continue
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
            raise error_cls(f"hybrid_theoretical_mins[{idx}] must be float | None, got {type(val).__name__}")
        fval = float(val)
        if not math.isfinite(fval):
            raise error_cls(f"hybrid_theoretical_mins[{idx}] must be finite, got {val!r}")
        out.append(fval)
    return (out[0], out[1])


def _encode_strict_utf8(value: str | bytes, label: str) -> tuple[str, bytes]:
    """Validate and convert `str | bytes` into strict UTF-8 `(text, utf8_bytes)`."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise BookmarkSpanError(f"Invalid UTF-8 bytes in {label}: {exc}") from exc
        return text, raw
    if isinstance(value, str):
        try:
            raw = value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise BookmarkSpanError(f"Invalid non-UTF-8 Unicode scalar in {label}: {exc}") from exc
        return value, raw
    raise BookmarkSpanError(f"{label} must be str or bytes, got {type(value).__name__}")


def estimate_tokens(text: str | bytes) -> int:
    """Deterministic zero-tokenizer token estimate (`ceil(utf8_bytes / 4)` for non-empty text)."""
    if isinstance(text, (bytes, bytearray, memoryview)):
        n_bytes = len(text)
    else:
        _, raw = _encode_strict_utf8(text, "estimate_tokens")
        n_bytes = len(raw)
    if n_bytes == 0:
        return 0
    return max(1, (n_bytes + 3) // 4)


def sanitize_vectors_unit_norm(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize 2D float32 vectors while preserving zero-norm rows cleanly (zero NaNs/Infs)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array [N, D], got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embeddings contain NaN or Inf values")
    if arr.shape[0] == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr.astype(np.float64), axis=1, keepdims=True)
    out = np.zeros_like(arr, dtype=np.float32)
    nonzero = norms[:, 0] > 0.0
    if np.any(nonzero):
        out[nonzero] = (arr[nonzero].astype(np.float64) / norms[nonzero]).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


@dataclass(frozen=True)
class ChunkSpanRecord:
    """Exact immutable UTF-8 byte, char, and SHA-256 record for one indexed document chunk."""

    doc_id: str
    chunk_id: int
    source_sha256: str
    chunk_sha256: str
    byte_start: int
    byte_end: int
    char_start: int
    char_end: int
    token_estimate: int

    def __post_init__(self) -> None:
        if not isinstance(self.doc_id, str) or not self.doc_id:
            raise BookmarkSpanError("doc_id must be a non-empty string")
        cid = _validate_nonneg_int(self.chunk_id, "chunk_id")
        src_sha = _validate_sha256_hex(self.source_sha256, "source_sha256")
        chk_sha = _validate_sha256_hex(self.chunk_sha256, "chunk_sha256")
        b0 = _validate_nonneg_int(self.byte_start, "byte_start")
        b1 = _validate_nonneg_int(self.byte_end, "byte_end")
        c0 = _validate_nonneg_int(self.char_start, "char_start")
        c1 = _validate_nonneg_int(self.char_end, "char_end")
        tok = _validate_nonneg_int(self.token_estimate, "token_estimate")
        if b1 < b0:
            raise BookmarkSpanError(f"byte_end ({b1}) < byte_start ({b0})")
        if c1 < c0:
            raise BookmarkSpanError(f"char_end ({c1}) < char_start ({c0})")
        if (b1 - b0) < (c1 - c0):
            raise BookmarkSpanError(
                f"UTF-8 byte length ({b1 - b0}) cannot be smaller than char length ({c1 - c0})"
            )
        object.__setattr__(self, "chunk_id", cid)
        object.__setattr__(self, "source_sha256", src_sha)
        object.__setattr__(self, "chunk_sha256", chk_sha)
        object.__setattr__(self, "byte_start", b0)
        object.__setattr__(self, "byte_end", b1)
        object.__setattr__(self, "char_start", c0)
        object.__setattr__(self, "char_end", c1)
        object.__setattr__(self, "token_estimate", tok)

    @property
    def byte_length(self) -> int:
        return self.byte_end - self.byte_start

    @property
    def char_length(self) -> int:
        return self.char_end - self.char_start

    def to_bookmark(self, *, include_chunk_digest: bool = True) -> SourceSpanBookmark:
        return SourceSpanBookmark(
            source_sha256=self.source_sha256,
            doc_id=self.doc_id,
            chunk_id=self.chunk_id,
            byte_start=self.byte_start,
            byte_end=self.byte_end,
            char_start=self.char_start,
            char_end=self.char_end,
            token_estimate=self.token_estimate,
            chunk_sha256=self.chunk_sha256 if include_chunk_digest else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "source_sha256": self.source_sha256,
            "chunk_sha256": self.chunk_sha256,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "token_estimate": self.token_estimate,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChunkSpanRecord:
        if not isinstance(data, Mapping):
            raise BookmarkSpanError("ChunkSpanRecord.from_dict expects a mapping")
        return cls(
            doc_id=str(data["doc_id"]),
            chunk_id=_validate_nonneg_int(data["chunk_id"], "chunk_id"),
            source_sha256=str(data["source_sha256"]),
            chunk_sha256=str(data["chunk_sha256"]),
            byte_start=_validate_nonneg_int(data["byte_start"], "byte_start"),
            byte_end=_validate_nonneg_int(data["byte_end"], "byte_end"),
            char_start=_validate_nonneg_int(data["char_start"], "char_start"),
            char_end=_validate_nonneg_int(data["char_end"], "char_end"),
            token_estimate=_validate_nonneg_int(data["token_estimate"], "token_estimate"),
        )


@dataclass(frozen=True)
class SourceSpanBookmark:
    """Compact reversible pointer to a verified chunk or exact UTF-8 sub-span."""

    source_sha256: str
    doc_id: str
    chunk_id: int
    byte_start: int
    byte_end: int
    char_start: int
    char_end: int
    token_estimate: int
    chunk_sha256: str | None = None
    span_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.doc_id, str) or not self.doc_id:
            raise BookmarkSpanError("doc_id must be a non-empty string")
        src_sha = _validate_sha256_hex(self.source_sha256, "source_sha256")
        cid = _validate_nonneg_int(self.chunk_id, "chunk_id")
        b0 = _validate_nonneg_int(self.byte_start, "byte_start")
        b1 = _validate_nonneg_int(self.byte_end, "byte_end")
        c0 = _validate_nonneg_int(self.char_start, "char_start")
        c1 = _validate_nonneg_int(self.char_end, "char_end")
        tok = _validate_nonneg_int(self.token_estimate, "token_estimate")
        if b1 < b0:
            raise BookmarkSpanError(f"byte_end ({b1}) < byte_start ({b0})")
        if c1 < c0:
            raise BookmarkSpanError(f"char_end ({c1}) < char_start ({c0})")
        chk_sha = _validate_sha256_hex(self.chunk_sha256, "chunk_sha256") if self.chunk_sha256 is not None else None
        spn_sha = _validate_sha256_hex(self.span_sha256, "span_sha256") if self.span_sha256 is not None else None

        object.__setattr__(self, "source_sha256", src_sha)
        object.__setattr__(self, "chunk_id", cid)
        object.__setattr__(self, "byte_start", b0)
        object.__setattr__(self, "byte_end", b1)
        object.__setattr__(self, "char_start", c0)
        object.__setattr__(self, "char_end", c1)
        object.__setattr__(self, "token_estimate", tok)
        object.__setattr__(self, "chunk_sha256", chk_sha)
        object.__setattr__(self, "span_sha256", spn_sha)

    @property
    def byte_length(self) -> int:
        return self.byte_end - self.byte_start

    @property
    def char_length(self) -> int:
        return self.char_end - self.char_start

    def to_handle(self) -> str:
        return f"{self.doc_id}:c{self.chunk_id}[{self.byte_start}:{self.byte_end}]"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_sha256": self.source_sha256,
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "token_estimate": self.token_estimate,
        }
        if self.chunk_sha256 is not None:
            out["chunk_sha256"] = self.chunk_sha256
        if self.span_sha256 is not None:
            out["span_sha256"] = self.span_sha256
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SourceSpanBookmark:
        if not isinstance(data, Mapping):
            raise BookmarkSpanError("SourceSpanBookmark.from_dict expects a mapping")
        return cls(
            source_sha256=str(data["source_sha256"]),
            doc_id=str(data["doc_id"]),
            chunk_id=_validate_nonneg_int(data["chunk_id"], "chunk_id"),
            byte_start=_validate_nonneg_int(data["byte_start"], "byte_start"),
            byte_end=_validate_nonneg_int(data["byte_end"], "byte_end"),
            char_start=_validate_nonneg_int(data["char_start"], "char_start"),
            char_end=_validate_nonneg_int(data["char_end"], "char_end"),
            token_estimate=_validate_nonneg_int(data["token_estimate"], "token_estimate"),
            chunk_sha256=str(data["chunk_sha256"]) if data.get("chunk_sha256") is not None else None,
            span_sha256=str(data["span_sha256"]) if data.get("span_sha256") is not None else None,
        )


@dataclass(frozen=True)
class VerifiedSpan:
    """Verbatim source text recovered and SHA-256-verified from `FSTX0001`."""

    bookmark: SourceSpanBookmark
    text: str
    chunk_text: str
    chunk_sha256: str
    span_sha256: str
    verified_digest: bool = True


@dataclass(frozen=True)
class ScanMatch:
    """Single verified match from a deterministic full-document `FSTX0001` scan."""

    doc_id: str
    chunk_id: int
    match_text: str
    chunk_char_start: int
    chunk_char_end: int
    bookmark: SourceSpanBookmark
    context_excerpt: str
    spans_multiple_chunks: bool = False
    end_chunk_id: int | None = None


@dataclass(frozen=True)
class FullDocScanResult:
    """Deterministic SHA-256-verified full-document literal/regex scan result."""

    doc_id: str
    source_sha256: str
    pattern: str
    regex: bool
    case_sensitive: bool
    whole_word: bool
    chunks_scanned: int
    chunks_verified: int
    total_matches: int
    matching_chunk_ids: tuple[int, ...]
    matches: tuple[ScanMatch, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class SectionScanEntry:
    """One verified section match emitted by `ContextBookmarkIndex.section_scan`."""

    doc_id: str
    chunk_id: int
    heading: str
    match_count: int
    bookmark: SourceSpanBookmark
    snippet: str


@dataclass(frozen=True)
class SectionScanResult:
    """Deterministic SHA-256-verified full-document section scan result."""

    doc_id: str
    source_sha256: str
    chunks_scanned: int
    chunks_verified: int
    total_sections: int
    entries: tuple[SectionScanEntry, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class ManifestSizeComparison:
    """Serialized size comparison of the bookmark manifest and bundle vs direct offset tables."""

    num_chunks: int
    raw_utf8_bytes: int
    direct_u64_offsets_bytes: int
    direct_span_digest_table_bytes: int
    manifest_json_bytes: int
    spans_bin_bytes: int
    digests_bin_bytes: int
    manifest_total_bytes: int
    fstx_bytes: int
    vpack_bytes: int
    bm25_bytes: int
    total_bundle_bytes: int
    manifest_bytes_per_chunk: float
    manifest_vs_direct_offsets_ratio: float
    fstx_compression_ratio: float


@dataclass(frozen=True)
class StructuralTocEntry:
    """Single contiguous span entry in an optional zero-neural structural TOC."""

    chunk_start: int
    chunk_end: int
    label: str
    byte_start: int
    byte_end: int
    token_estimate: int


@dataclass(frozen=True)
class StructuralToc:
    """Optional zero-neural structural TOC capped strictly to `max_tokens` (NO K-means/DPCM)."""

    doc_id: str
    source_sha256: str
    num_chunks: int
    entries: tuple[StructuralTocEntry, ...]
    text: str
    token_estimate: int
    max_tokens: int
    heading_density: float
    coverage_chunks: int
    truncated: bool
    build_ms: float


def chunk_document_exact(
    source: str | bytes,
    *,
    doc_id: str,
    max_chunk_chars: int = 1024,
    separator_priority: Sequence[str] = ("\n\n", "\n", ". ", " "),
) -> tuple[list[str], list[ChunkSpanRecord], str]:
    """Split a document into exact contiguous UTF-8 chunks with zero dropped bytes or characters."""
    if not isinstance(doc_id, str) or not doc_id:
        raise BookmarkSpanError("doc_id must be a non-empty string")
    if isinstance(max_chunk_chars, (bool, np.bool_)) or not isinstance(max_chunk_chars, (int, np.integer)):
        raise BookmarkSpanError("max_chunk_chars must be a positive integer")
    max_chars = int(max_chunk_chars)
    if max_chars <= 0:
        raise BookmarkSpanError(f"max_chunk_chars must be > 0, got {max_chars}")

    text, raw_bytes = _encode_strict_utf8(source, "source")
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    n_chars = len(text)
    if n_chars == 0:
        return [], [], source_sha256

    chunks: list[str] = []
    records: list[ChunkSpanRecord] = []
    c_pos = 0
    b_pos = 0
    chunk_id = 0
    min_split = max(1, max_chars // 2)

    while c_pos < n_chars:
        limit = min(n_chars, c_pos + max_chars)
        if limit == n_chars:
            c_end = n_chars
        else:
            c_end = limit
            window = text[c_pos:limit]
            for sep in separator_priority:
                idx = window.rfind(sep)
                if idx >= min_split:
                    c_end = c_pos + idx + len(sep)
                    break
            if c_end <= c_pos:
                c_end = limit
        piece = text[c_pos:c_end]
        piece_bytes = piece.encode("utf-8")
        b_end = b_pos + len(piece_bytes)
        records.append(
            ChunkSpanRecord(
                doc_id=doc_id,
                chunk_id=chunk_id,
                source_sha256=source_sha256,
                chunk_sha256=hashlib.sha256(piece_bytes).hexdigest(),
                byte_start=b_pos,
                byte_end=b_end,
                char_start=c_pos,
                char_end=c_end,
                token_estimate=estimate_tokens(piece_bytes),
            )
        )
        chunks.append(piece)
        c_pos = c_end
        b_pos = b_end
        chunk_id += 1

    return chunks, records, source_sha256


def _extract_headings_from_chunk(chunk: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for pat in _HEADING_PATTERNS:
        for m in pat.finditer(chunk):
            raw = (m.group(1) if m.lastindex and m.group(1) else m.group(0)).strip()
            clean = _HEADING_CONT_SUFFIX_RE.sub("", raw).strip()
            clean = re.sub(r"\s+", " ", clean)
            if clean and clean not in seen:
                seen.add(clean)
                found.append(clean)
    return found


def build_structural_toc(
    chunks: Sequence[str | bytes],
    *,
    doc_id: str = "doc",
    source_sha256: str = "",
    records: Sequence[ChunkSpanRecord] | None = None,
    max_tokens: int = 1024,
    heading_density_threshold: float = 0.30,
    fallback_stride: int = 8,
    embeddings: np.ndarray | None = None,
) -> StructuralToc:
    """Build an optional zero-neural structural TOC bounded strictly by `max_tokens`.

    Explicitly does NOT build the killed static ~4K K-means RLE + DPCM `z>=2.0` symbolic map.
    Handles empty documents, empty/duplicate/all-identical chunks, non-UTF-8 sentinels, and
    optional zero-norm embedding sentinels safely without producing NaNs.
    """
    t0 = time.perf_counter()
    if isinstance(max_tokens, (bool, np.bool_)) or not isinstance(max_tokens, (int, np.integer)) or int(max_tokens) <= 0:
        raise BookmarkBudgetError(f"max_tokens must be a positive integer, got {max_tokens!r}")
    eff_max_tokens = int(max_tokens)
    stride_base = max(1, int(fallback_stride))

    if embeddings is not None:
        emb = sanitize_vectors_unit_norm(embeddings)
        if emb.shape[0] != len(chunks):
            raise ValueError(f"embeddings rows ({emb.shape[0]}) != len(chunks) ({len(chunks)})")

    norm_chunks: list[str] = []
    chunk_bytes_list: list[bytes] = []
    for idx, ch in enumerate(chunks):
        txt, raw = _encode_strict_utf8(ch, f"chunks[{idx}]")
        norm_chunks.append(txt)
        chunk_bytes_list.append(raw)

    n = len(norm_chunks)
    if records is not None and len(records) != n:
        raise BookmarkSpanError(f"records length ({len(records)}) != chunks length ({n})")

    eff_sha = source_sha256
    if not eff_sha:
        if records:
            eff_sha = records[0].source_sha256
        else:
            eff_sha = hashlib.sha256(b"".join(chunk_bytes_list)).hexdigest()
    else:
        eff_sha = _validate_sha256_hex(eff_sha, "source_sha256")

    if n == 0:
        return StructuralToc(
            doc_id=doc_id,
            source_sha256=eff_sha,
            num_chunks=0,
            entries=(),
            text="",
            token_estimate=0,
            max_tokens=eff_max_tokens,
            heading_density=0.0,
            coverage_chunks=0,
            truncated=False,
            build_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if records is not None:
        b_starts = [r.byte_start for r in records]
        b_ends = [r.byte_end for r in records]
    else:
        b_starts = []
        b_ends = []
        cur = 0
        for raw in chunk_bytes_list:
            b_starts.append(cur)
            cur += len(raw)
            b_ends.append(cur)

    hdrs_per_chunk = [_extract_headings_from_chunk(ch) for ch in norm_chunks]
    heading_density = sum(1 for h in hdrs_per_chunk if h) / float(n)

    raw_runs: list[tuple[int, int, str]] = []
    if heading_density >= float(heading_density_threshold):
        cur_h = hdrs_per_chunk[0][0] if hdrs_per_chunk[0] else ""
        cur_a = 0
        for i in range(1, n):
            next_h = hdrs_per_chunk[i][0] if hdrs_per_chunk[i] else cur_h
            if next_h != cur_h:
                raw_runs.append((cur_a, i, cur_h))
                cur_a = i
                cur_h = next_h
        raw_runs.append((cur_a, n, cur_h))
    else:
        for a in range(0, n, stride_base):
            raw_runs.append((a, min(n, a + stride_base), ""))

    df_counts: Counter[str] = Counter()
    tok_per_chunk: list[list[str]] = []
    if heading_density < float(heading_density_threshold):
        for ch in norm_chunks:
            toks = [t for t in tokenize_lexical(ch, lowercase=True, min_token_len=3) if not t.isdigit()]
            tok_per_chunk.append(toks)
            for t in set(toks):
                df_counts[t] += 1

    def _label_for_run(a: int, b: int, seed_h: str, max_label_chars: int) -> str:
        if seed_h:
            all_h: list[str] = []
            seen_h: set[str] = set()
            for j in range(a, b):
                for h in hdrs_per_chunk[j]:
                    if h not in seen_h:
                        seen_h.add(h)
                        all_h.append(h)
            lbl = "; ".join(all_h) if all_h else seed_h
        elif tok_per_chunk:
            tf: Counter[str] = Counter()
            for j in range(a, b):
                tf.update(tok_per_chunk[j])
            if tf:
                scored = [
                    (cnt * math.log((n + 1.0) / (df_counts[w] + 1.0) + 1.0), w)
                    for w, cnt in tf.items()
                ]
                scored.sort(key=lambda item: (-item[0], item[1]))
                lbl = ", ".join(w for _, w in scored[:5])
            else:
                lbl = "empty"
        else:
            lbl = "section"
        lbl = re.sub(r"\s+", " ", lbl).strip()
        if len(lbl) > max_label_chars:
            lbl = lbl[: max(1, max_label_chars)].rstrip()
        return lbl or "section"

    def _merge_runs(runs: list[tuple[int, int, str]], group_size: int) -> list[tuple[int, int, str]]:
        if group_size <= 1:
            return runs
        merged: list[tuple[int, int, str]] = []
        for i in range(0, len(runs), group_size):
            sl = runs[i : i + group_size]
            a = sl[0][0]
            b = sl[-1][1]
            seed = next((x[2] for x in sl if x[2]), "")
            merged.append((a, b, seed))
        return merged

    def _format_line(a: int, b_end_inclusive: int, lbl: str) -> str:
        prefix = f"[c{a}-c{b_end_inclusive}]" if b_end_inclusive > a else f"[c{a}]"
        return f"{prefix} {lbl}" if lbl else prefix

    def _render(runs: list[tuple[int, int, str]], max_label_chars: int) -> tuple[list[StructuralTocEntry], str, int]:
        entries_out: list[StructuralTocEntry] = []
        lines: list[str] = []
        for a, b, seed_h in runs:
            lbl = _label_for_run(a, b, seed_h, max_label_chars)
            line = _format_line(a, b - 1, lbl)
            lines.append(line)
            entries_out.append(
                StructuralTocEntry(
                    chunk_start=a,
                    chunk_end=b - 1,
                    label=lbl,
                    byte_start=b_starts[a],
                    byte_end=b_ends[b - 1],
                    token_estimate=estimate_tokens(line),
                )
            )
        rendered = "\n".join(lines)
        return entries_out, rendered, estimate_tokens(rendered)

    cur_runs = raw_runs
    cur_label_chars = 72
    entries, toc_text, tok_est = _render(cur_runs, max_label_chars=cur_label_chars)
    truncated = False

    if tok_est > eff_max_tokens:
        for max_lbl in (48, 28, 16):
            cur_label_chars = max_lbl
            entries, toc_text, tok_est = _render(cur_runs, max_label_chars=cur_label_chars)
            if tok_est <= eff_max_tokens:
                break
        while tok_est > eff_max_tokens and len(cur_runs) > 1:
            cur_runs = _merge_runs(cur_runs, 2)
            entries, toc_text, tok_est = _render(cur_runs, max_label_chars=cur_label_chars)
        if tok_est > eff_max_tokens:
            truncated = True
            kept_entries: list[StructuralTocEntry] = []
            kept_lines: list[str] = []
            for e in entries:
                cand_line = _format_line(e.chunk_start, e.chunk_end, e.label)
                cand_text = "\n".join(kept_lines + [cand_line])
                if estimate_tokens(cand_text) <= eff_max_tokens:
                    kept_lines.append(cand_line)
                    kept_entries.append(e)
                else:
                    if not kept_lines:
                        budget_bytes = eff_max_tokens * 4
                        prefix = f"[c{e.chunk_start}-c{e.chunk_end}]" if e.chunk_end > e.chunk_start else f"[c{e.chunk_start}]"
                        prefix_bytes = prefix.encode("utf-8")
                        if len(prefix_bytes) + 1 < budget_bytes:
                            rem = budget_bytes - len(prefix_bytes) - 1
                            clipped_lbl = e.label.encode("utf-8")[:rem].decode("utf-8", errors="ignore").strip()
                            clipped_line = f"{prefix} {clipped_lbl}".strip()
                        else:
                            clipped_lbl = ""
                            clipped_line = prefix_bytes[:budget_bytes].decode("utf-8", errors="ignore").strip()
                        if clipped_line:
                            kept_lines.append(clipped_line)
                            kept_entries.append(
                                StructuralTocEntry(
                                    chunk_start=e.chunk_start,
                                    chunk_end=e.chunk_end,
                                    label=clipped_lbl,
                                    byte_start=e.byte_start,
                                    byte_end=e.byte_end,
                                    token_estimate=estimate_tokens(clipped_line),
                                )
                            )
                    break
            entries = kept_entries
            toc_text = "\n".join(kept_lines)
            tok_est = estimate_tokens(toc_text)

    covered = sum((e.chunk_end - e.chunk_start + 1) for e in entries)
    return StructuralToc(
        doc_id=doc_id,
        source_sha256=eff_sha,
        num_chunks=n,
        entries=tuple(entries),
        text=toc_text,
        token_estimate=tok_est,
        max_tokens=eff_max_tokens,
        heading_density=round(heading_density, 4),
        coverage_chunks=min(n, covered),
        truncated=truncated,
        build_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def _locate_chunk_spans_in_source(
    chunks: Sequence[str],
    chunk_bytes: Sequence[bytes],
    *,
    doc_id: str,
    source_text: str,
    source_bytes: bytes,
    source_sha256: str,
    chunk_spans: Sequence[tuple[int, int, int, int]] | None,
) -> list[ChunkSpanRecord]:
    records: list[ChunkSpanRecord] = []
    if chunk_spans is not None:
        if len(chunk_spans) != len(chunks):
            raise BookmarkSpanError(
                f"chunk_spans length ({len(chunk_spans)}) != chunks length ({len(chunks)})"
            )
        for cid, (ch, ch_b, sp) in enumerate(zip(chunks, chunk_bytes, chunk_spans, strict=True)):
            if isinstance(sp, (str, bytes)) or not isinstance(sp, Sequence) or len(sp) != 4:
                raise BookmarkSpanError(
                    f"chunk {cid} span must be a 4-tuple (byte_start, byte_end, char_start, char_end), got {sp!r}"
                )
            b0 = _validate_nonneg_int(sp[0], f"chunk_spans[{cid}].byte_start")
            b1 = _validate_nonneg_int(sp[1], f"chunk_spans[{cid}].byte_end")
            c0 = _validate_nonneg_int(sp[2], f"chunk_spans[{cid}].char_start")
            c1 = _validate_nonneg_int(sp[3], f"chunk_spans[{cid}].char_end")
            if b1 < b0 or c1 < c0 or b1 > len(source_bytes) or c1 > len(source_text):
                raise BookmarkSpanError(f"chunk {cid} span ({b0}:{b1}, {c0}:{c1}) exceeds source bounds")
            expected_b0 = len(source_text[:c0].encode("utf-8"))
            if b0 != expected_b0:
                raise BookmarkSpanError(
                    f"chunk {cid} byte_start ({b0}) does not match UTF-8 byte prefix of char_start ({c0} -> {expected_b0} B)"
                )
            if b1 != b0 + len(ch_b):
                raise BookmarkSpanError(
                    f"chunk {cid} byte_end ({b1}) != byte_start + len(chunk_utf8) ({b0 + len(ch_b)})"
                )
            if source_text[c0:c1] != ch or source_bytes[b0:b1] != ch_b:
                raise BookmarkSpanError(
                    f"chunk {cid} text does not match source_text at provided offsets ({b0}:{b1}, {c0}:{c1})"
                )
            records.append(
                ChunkSpanRecord(
                    doc_id=doc_id,
                    chunk_id=cid,
                    source_sha256=source_sha256,
                    chunk_sha256=hashlib.sha256(ch_b).hexdigest(),
                    byte_start=b0,
                    byte_end=b1,
                    char_start=c0,
                    char_end=c1,
                    token_estimate=estimate_tokens(ch_b),
                )
            )
        return records

    c_cursor = 0
    b_cursor = 0
    for cid, (ch, ch_b) in enumerate(zip(chunks, chunk_bytes, strict=True)):
        found_c = source_text.find(ch, c_cursor)
        if found_c < 0:
            raise BookmarkSpanError(
                f"chunk {cid} not found verbatim in order inside source_text starting at char {c_cursor}"
            )
        if found_c > c_cursor:
            b_cursor += len(source_text[c_cursor:found_c].encode("utf-8"))
        b0 = b_cursor
        b1 = b0 + len(ch_b)
        c0 = found_c
        c1 = c0 + len(ch)
        if source_bytes[b0:b1] != ch_b:
            raise BookmarkSpanError(f"UTF-8 byte alignment mismatch for chunk {cid} at [{b0}:{b1})")
        records.append(
            ChunkSpanRecord(
                doc_id=doc_id,
                chunk_id=cid,
                source_sha256=source_sha256,
                chunk_sha256=hashlib.sha256(ch_b).hexdigest(),
                byte_start=b0,
                byte_end=b1,
                char_start=c0,
                char_end=c1,
                token_estimate=estimate_tokens(ch_b),
            )
        )
        c_cursor = c1
        b_cursor = b1
    return records


def _pack_spans_binary(records: Sequence[ChunkSpanRecord]) -> bytes:
    buf = bytearray(len(records) * _SPAN_RECORD_STRUCT.size)
    for i, r in enumerate(records):
        _SPAN_RECORD_STRUCT.pack_into(
            buf,
            i * _SPAN_RECORD_STRUCT.size,
            r.byte_start,
            r.byte_end,
            r.char_start,
            r.char_end,
            r.token_estimate,
        )
    return bytes(buf)


def _unpack_spans_binary(
    spans_bytes: bytes,
    digests_bytes: bytes,
    *,
    doc_id: str,
    source_sha256: str,
    num_chunks: int,
    raw_utf8_bytes: int,
    raw_char_len: int,
) -> tuple[ChunkSpanRecord, ...]:
    expected_spans_len = num_chunks * _SPAN_RECORD_STRUCT.size
    if len(spans_bytes) != expected_spans_len:
        raise BookmarkIntegrityError(
            f"Corrupt spans.bin length: {len(spans_bytes)} != expected {expected_spans_len}"
        )
    if len(digests_bytes) != num_chunks * 32:
        raise BookmarkIntegrityError(
            f"Corrupt digests.bin length: {len(digests_bytes)} != expected {num_chunks * 32}"
        )
    records: list[ChunkSpanRecord] = []
    for cid in range(num_chunks):
        b0, b1, c0, c1, tok = _SPAN_RECORD_STRUCT.unpack_from(spans_bytes, cid * _SPAN_RECORD_STRUCT.size)
        if b1 > raw_utf8_bytes or c1 > raw_char_len:
            raise BookmarkIntegrityError(
                f"Corrupt span record for chunk {cid}: [{b0}:{b1}) / [{c0}:{c1}) exceeds document bounds "
                f"({raw_utf8_bytes} B / {raw_char_len} chars)"
            )
        chunk_sha = digests_bytes[cid * 32 : (cid + 1) * 32].hex()
        try:
            rec = ChunkSpanRecord(
                doc_id=doc_id,
                chunk_id=cid,
                source_sha256=source_sha256,
                chunk_sha256=chunk_sha,
                byte_start=b0,
                byte_end=b1,
                char_start=c0,
                char_end=c1,
                token_estimate=tok,
            )
        except BookmarkSpanError as exc:
            raise BookmarkIntegrityError(f"Corrupt span record for chunk {cid}: {exc}") from exc
        records.append(rec)
    return tuple(records)


def _build_scan_regex(
    pattern: str,
    *,
    regex: bool,
    case_sensitive: bool,
    whole_word: bool,
) -> re.Pattern[str]:
    """Compile scan pattern with conditional word boundaries for non-word literal prefixes/suffixes."""
    flags = 0 if case_sensitive else re.IGNORECASE
    if not whole_word:
        expr = pattern if regex else re.escape(pattern)
        return re.compile(expr, flags=flags)

    if regex:
        return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", flags=flags)

    esc = re.escape(pattern)
    prefix = r"(?<!\w)" if _WORD_CHAR_RE.match(pattern[0]) else ""
    suffix = r"(?!\w)" if _WORD_CHAR_RE.match(pattern[-1]) else ""
    return re.compile(f"{prefix}{esc}{suffix}", flags=flags)


class ContextBookmarkIndex:
    """Warm-handle SHA-256-verified verbatim span store, hybrid index, and `FSTX0001` scanner.

    Combines:
      - `SeekableTextStore` (`FSTX0001`) + per-chunk SHA-256 digests (`digests.bin`) + packed
        exact UTF-8 byte/char span table (`spans.bin`).
      - Optional `VPackV3MmapHandle` (`e8_2b` default) for compressed dense vector search.
      - Optional `FSBM2Index` / `BM25Index` for lexical search and `TMM+CC` `(1.0, 0.25)` hybrid fusion.
    """

    def __init__(
        self,
        *,
        bundle_dir: Path,
        doc_id: str,
        source_sha256: str,
        raw_utf8_bytes: int,
        raw_char_len: int,
        separator: str,
        records: tuple[ChunkSpanRecord, ...],
        digests_bytes: bytes,
        fstx: SeekableTextStore,
        vpack: VPackV3MmapHandle | None = None,
        vpack_codec: str | None = None,
        bm25_wire: FSBM2Index | None = None,
        bm25_index: BM25Index | None = None,
        hybrid_weights: tuple[float, float] = DEFAULT_HYBRID_WEIGHTS,
        hybrid_theoretical_mins: tuple[float | None, float | None] = DEFAULT_HYBRID_THEORETICAL_MINS,
        _owned_tmpdir: tempfile.TemporaryDirectory[str] | None = None,
    ) -> None:
        self.bundle_dir: Path = Path(bundle_dir)
        self.doc_id: str = doc_id
        self.source_sha256: str = _validate_sha256_hex(source_sha256, "source_sha256")
        self.raw_utf8_bytes: int = int(raw_utf8_bytes)
        self.raw_char_len: int = int(raw_char_len)
        self.separator: str = separator
        self.records: tuple[ChunkSpanRecord, ...] = records
        self._digests: bytes = digests_bytes
        self._fstx: SeekableTextStore | None = fstx
        self._vpack: VPackV3MmapHandle | None = vpack
        self.vpack_codec: str | None = vpack_codec
        self._bm25_wire: FSBM2Index | None = bm25_wire
        self._bm25_index: BM25Index | None = bm25_index
        self.hybrid_weights: tuple[float, float] = _validate_hybrid_weights(hybrid_weights)
        self.hybrid_theoretical_mins: tuple[float | None, float | None] = _validate_hybrid_tmins(
            hybrid_theoretical_mins
        )
        self._owned_tmpdir = _owned_tmpdir
        self._closed: bool = False
        self.digest_mismatches: int = 0
        self.total_token_estimate: int = sum(r.token_estimate for r in records)

    @property
    def num_chunks(self) -> int:
        return len(self.records)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def has_vpack(self) -> bool:
        return self._vpack is not None

    @property
    def has_bm25(self) -> bool:
        return self._bm25_wire is not None or self._bm25_index is not None

    def _ensure_open(self) -> SeekableTextStore:
        if self._closed or self._fstx is None:
            raise ValueError("I/O operation on closed ContextBookmarkIndex")
        return self._fstx

    def _records_losslessly_cover_source(self) -> bool:
        """Return True iff `records` partition `[0, raw_utf8_bytes)` / `[0, raw_char_len)` with `self.separator`."""
        if self.num_chunks == 0:
            return self.raw_utf8_bytes == 0 and self.raw_char_len == 0
        sep_b_len = len(self.separator.encode("utf-8"))
        sep_c_len = len(self.separator)
        exp_b = 0
        exp_c = 0
        for cid, rec in enumerate(self.records):
            if cid > 0:
                exp_b += sep_b_len
                exp_c += sep_c_len
            if rec.byte_start != exp_b or rec.char_start != exp_c:
                return False
            exp_b = rec.byte_end
            exp_c = rec.char_end
        return exp_b == self.raw_utf8_bytes and exp_c == self.raw_char_len

    def _verify_and_join_lossless_full_text(
        self,
        verified_rows: list[tuple[int, str, bytes, str]],
        *,
        op_name: str,
    ) -> str | None:
        """Verify `source_sha256` and return joined full text when chunks losslessly cover the document.

        Returns `None` for non-contiguous custom spans (caller uses per-chunk scanning).
        Fails closed with `BookmarkIntegrityError` if chunks claim lossless coverage yet
        `sha256(separator.join(chunks)) != self.source_sha256`.
        """
        if not self._records_losslessly_cover_source():
            return None
        sep_bytes = self.separator.encode("utf-8")
        full_hasher = hashlib.sha256()
        total_bytes = 0
        for cid, _, chunk_raw, _ in verified_rows:
            if cid > 0 and sep_bytes:
                full_hasher.update(sep_bytes)
                total_bytes += len(sep_bytes)
            full_hasher.update(chunk_raw)
            total_bytes += len(chunk_raw)
        if len(verified_rows) != self.num_chunks or total_bytes != self.raw_utf8_bytes:
            self.digest_mismatches += 1
            raise BookmarkIntegrityError(
                f"Reconstructed byte length ({total_bytes}) != raw_utf8_bytes ({self.raw_utf8_bytes}) "
                f"during {op_name} for {self.doc_id}"
            )
        got_src = full_hasher.hexdigest()
        if not hmac.compare_digest(got_src, self.source_sha256):
            self.digest_mismatches += 1
            raise BookmarkIntegrityError(
                f"Reconstructed full-document SHA-256 mismatch during {op_name} for {self.doc_id}: "
                f"expected {self.source_sha256}, got {got_src}"
            )
        return self.separator.join(row[1] for row in verified_rows)

    def close(self) -> None:
        """Close all underlying mmap handles cleanly (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._fstx is not None:
            try:
                self._fstx.close()
            finally:
                self._fstx = None
        if self._vpack is not None:
            try:
                self._vpack.close()
            finally:
                self._vpack = None
        if self._bm25_wire is not None:
            try:
                self._bm25_wire.close()
            finally:
                self._bm25_wire = None
        self._bm25_index = None
        if self._owned_tmpdir is not None:
            try:
                self._owned_tmpdir.cleanup()
            finally:
                self._owned_tmpdir = None

    def __enter__(self) -> ContextBookmarkIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def build(
        cls,
        chunks_or_text: str | bytes | Sequence[str | bytes],
        *,
        doc_id: str,
        out_dir: str | Path | None = None,
        source_text: str | bytes | None = None,
        separator: str = "",
        chunk_spans: Sequence[tuple[int, int, int, int]] | None = None,
        max_chunk_chars: int = 1024,
        embeddings: np.ndarray | None = None,
        vpack_codec: VPackV3Codec = DEFAULT_VPACK_CODEC,
        include_rerank_fp16: bool = True,
        build_bm25: bool = True,
        persist_bm25_wire: bool = True,
        frame_codec: FrameCodec = "deflate-raw-zdict",
        docs_per_frame: int = 8,
        dict_trainer: DictTrainer = "python",
        hybrid_weights: tuple[float, float] = DEFAULT_HYBRID_WEIGHTS,
        hybrid_theoretical_mins: tuple[float | None, float | None] = DEFAULT_HYBRID_THEORETICAL_MINS,
        mmap: bool = True,
    ) -> ContextBookmarkIndex:
        """Build a SHA-256-verified bookmark bundle (`FSTX0001` + optional `e8_2b` `.vpack` + BM25)."""
        if not isinstance(doc_id, str) or not doc_id:
            raise BookmarkSpanError("doc_id must be a non-empty string")
        eff_weights = _validate_hybrid_weights(hybrid_weights)
        eff_tmins = _validate_hybrid_tmins(hybrid_theoretical_mins)
        sep_str, sep_bytes = _encode_strict_utf8(separator, "separator")

        owned_tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if out_dir is None:
            owned_tmpdir = tempfile.TemporaryDirectory(prefix="fast_search_ctxbm_")
            bundle_path = Path(owned_tmpdir.name)
        else:
            bundle_path = Path(out_dir)
            bundle_path.mkdir(parents=True, exist_ok=True)

        fstx_handle: SeekableTextStore | None = None
        vpack_handle: VPackV3MmapHandle | None = None
        bm25_wire_handle: FSBM2Index | None = None
        try:
            if isinstance(chunks_or_text, (str, bytes, bytearray, memoryview)):
                src_text, src_bytes = _encode_strict_utf8(chunks_or_text, "source")
                chunks_list, records_list, source_sha256 = chunk_document_exact(
                    src_text, doc_id=doc_id, max_chunk_chars=max_chunk_chars
                )
                chunk_bytes_list = [c.encode("utf-8") for c in chunks_list]
                raw_utf8_bytes = len(src_bytes)
                raw_char_len = len(src_text)
                eff_separator = ""
            else:
                chunks_list = []
                chunk_bytes_list = []
                for idx, item in enumerate(chunks_or_text):
                    txt, raw = _encode_strict_utf8(item, f"chunks[{idx}]")
                    chunks_list.append(txt)
                    chunk_bytes_list.append(raw)

                if source_text is not None:
                    src_text, src_bytes = _encode_strict_utf8(source_text, "source_text")
                    source_sha256 = hashlib.sha256(src_bytes).hexdigest()
                    records_list = _locate_chunk_spans_in_source(
                        chunks_list,
                        chunk_bytes_list,
                        doc_id=doc_id,
                        source_text=src_text,
                        source_bytes=src_bytes,
                        source_sha256=source_sha256,
                        chunk_spans=chunk_spans,
                    )
                    raw_utf8_bytes = len(src_bytes)
                    raw_char_len = len(src_text)
                    # Derive the true uniform separator from `source_text` so heterogeneous or
                    # contradictory `separator` args can never fabricate a bogus joined stream.
                    eff_separator = ""
                    if (
                        len(records_list) >= 2
                        and records_list[0].byte_start == 0
                        and records_list[0].char_start == 0
                        and records_list[-1].byte_end == len(src_bytes)
                        and records_list[-1].char_end == len(src_text)
                        and all(
                            records_list[i].byte_start >= records_list[i - 1].byte_end
                            and records_list[i].char_start >= records_list[i - 1].char_end
                            for i in range(1, len(records_list))
                        )
                    ):
                        gaps = {
                            src_text[records_list[i - 1].char_end : records_list[i].char_start]
                            for i in range(1, len(records_list))
                        }
                        if len(gaps) == 1:
                            cand_gap = next(iter(gaps))
                            is_bounded_ws_delim = len(cand_gap) <= 16 and cand_gap.strip() == ""
                            if (
                                (cand_gap == sep_str or is_bounded_ws_delim)
                                and cand_gap.encode("utf-8").join(chunk_bytes_list) == src_bytes
                            ):
                                eff_separator = cand_gap
                else:
                    if chunk_spans is not None:
                        raise BookmarkSpanError("chunk_spans requires explicit source_text")
                    joined_text = sep_str.join(chunks_list)
                    joined_bytes = sep_bytes.join(chunk_bytes_list)
                    source_sha256 = hashlib.sha256(joined_bytes).hexdigest()
                    records_list = []
                    b_pos = 0
                    c_pos = 0
                    for cid, (ch, ch_b) in enumerate(zip(chunks_list, chunk_bytes_list, strict=True)):
                        if cid > 0:
                            b_pos += len(sep_bytes)
                            c_pos += len(sep_str)
                        b_end = b_pos + len(ch_b)
                        c_end = c_pos + len(ch)
                        records_list.append(
                            ChunkSpanRecord(
                                doc_id=doc_id,
                                chunk_id=cid,
                                source_sha256=source_sha256,
                                chunk_sha256=hashlib.sha256(ch_b).hexdigest(),
                                byte_start=b_pos,
                                byte_end=b_end,
                                char_start=c_pos,
                                char_end=c_end,
                                token_estimate=estimate_tokens(ch_b),
                            )
                        )
                        b_pos = b_end
                        c_pos = c_end
                    raw_utf8_bytes = len(joined_bytes)
                    raw_char_len = len(joined_text)
                    eff_separator = sep_str

            num_chunks = len(chunks_list)
            digests_bytes = b"".join(hashlib.sha256(b).digest() for b in chunk_bytes_list)
            spans_bytes = _pack_spans_binary(records_list)

            fstx_path = bundle_path / "text.fstx"
            eff_codec: FrameCodec = frame_codec if num_chunks > 0 else "deflate-raw"
            pack_seekable_text_store(
                chunks_list,
                fstx_path,
                frame_codec=eff_codec,
                docs_per_frame=max(1, int(docs_per_frame)),
                dict_trainer=dict_trainer,
            )

            has_vpack = False
            eff_vpack_codec: str | None = None
            vpack_path = bundle_path / "vectors.vpack"
            if embeddings is not None:
                emb_norm = sanitize_vectors_unit_norm(embeddings)
                if emb_norm.shape[0] != num_chunks:
                    raise ValueError(
                        f"embeddings row count ({emb_norm.shape[0]}) != num_chunks ({num_chunks})"
                    )
                if num_chunks > 0:
                    write_vpack_v3(
                        vpack_path,
                        emb_norm,
                        codec=vpack_codec,
                        include_rerank_fp16=bool(include_rerank_fp16),
                        use_metal=False,
                    )
                    has_vpack = True
                    eff_vpack_codec = str(vpack_codec)

            bm25_idx: BM25Index | None = None
            has_bm25_wire = False
            bm25_path = bundle_path / "terms.fsbm"
            if build_bm25:
                bm25_idx = BM25Index(chunks_list)
                if persist_bm25_wire:
                    if num_chunks > 0:
                        pack_bm25_from_index(bm25_idx, chunks_list, bm25_path)
                    else:
                        pack_bm25_wire([], bm25_path)
                    has_bm25_wire = True

            (bundle_path / "spans.bin").write_bytes(spans_bytes)
            (bundle_path / "digests.bin").write_bytes(digests_bytes)
            manifest = {
                "magic": BOOKMARK_MANIFEST_MAGIC,
                "schema_version": BOOKMARK_MANIFEST_SCHEMA_VERSION,
                "doc_id": doc_id,
                "source_sha256": source_sha256,
                "num_chunks": num_chunks,
                "raw_utf8_bytes": raw_utf8_bytes,
                "raw_char_len": raw_char_len,
                "total_token_estimate": sum(r.token_estimate for r in records_list),
                "separator": eff_separator,
                "spans_sha256": hashlib.sha256(spans_bytes).hexdigest(),
                "digests_sha256": hashlib.sha256(digests_bytes).hexdigest(),
                "has_vpack": has_vpack,
                "vpack_codec": eff_vpack_codec,
                "has_bm25_wire": has_bm25_wire,
                "hybrid_weights": [eff_weights[0], eff_weights[1]],
                "hybrid_theoretical_mins": [eff_tmins[0], eff_tmins[1]],
            }
            (bundle_path / "manifest.json").write_text(
                json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n",
                encoding="utf-8",
            )

            fstx_handle = open_seekable_text_store(fstx_path, mmap=mmap)
            vpack_handle = open_vpack_v3(vpack_path) if has_vpack else None
            if has_bm25_wire:
                bm25_wire_handle = open_bm25_wire(bm25_path, mmap=mmap)

            return cls(
                bundle_dir=bundle_path,
                doc_id=doc_id,
                source_sha256=source_sha256,
                raw_utf8_bytes=raw_utf8_bytes,
                raw_char_len=raw_char_len,
                separator=eff_separator,
                records=tuple(records_list),
                digests_bytes=digests_bytes,
                fstx=fstx_handle,
                vpack=vpack_handle,
                vpack_codec=eff_vpack_codec,
                bm25_wire=bm25_wire_handle,
                bm25_index=bm25_idx,
                hybrid_weights=eff_weights,
                hybrid_theoretical_mins=eff_tmins,
                _owned_tmpdir=owned_tmpdir,
            )
        except BaseException:
            if bm25_wire_handle is not None:
                try:
                    bm25_wire_handle.close()
                except Exception:
                    pass
            if vpack_handle is not None:
                try:
                    vpack_handle.close()
                except Exception:
                    pass
            if fstx_handle is not None:
                try:
                    fstx_handle.close()
                except Exception:
                    pass
            if owned_tmpdir is not None:
                owned_tmpdir.cleanup()
            raise

    @classmethod
    def open(
        cls,
        bundle_dir: str | Path,
        *,
        mmap: bool = True,
        verify_manifest_digests: bool = True,
        load_vpack: bool = True,
        load_bm25: bool = True,
    ) -> ContextBookmarkIndex:
        """Reopen a persisted bookmark bundle with warm handles and strict manifest checks."""
        bdir = Path(bundle_dir)
        manifest_path = bdir / "manifest.json"
        if not manifest_path.is_file():
            raise BookmarkIntegrityError(f"Missing bookmark manifest: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BookmarkIntegrityError(f"Corrupt bookmark manifest JSON in {manifest_path}: {exc}") from exc

        if not isinstance(manifest, dict):
            raise BookmarkIntegrityError("Bookmark manifest must be a JSON object")
        if manifest.get("magic") != BOOKMARK_MANIFEST_MAGIC:
            raise BookmarkIntegrityError(f"Unsupported bookmark manifest magic: {manifest.get('magic')!r}")
        if str(manifest.get("schema_version")) != BOOKMARK_MANIFEST_SCHEMA_VERSION:
            raise BookmarkIntegrityError(
                f"Unsupported bookmark manifest schema_version: {manifest.get('schema_version')!r}"
            )

        raw_doc_id = manifest.get("doc_id")
        if not isinstance(raw_doc_id, str) or not raw_doc_id:
            raise BookmarkIntegrityError("Bookmark manifest missing non-empty string doc_id")
        doc_id = raw_doc_id
        source_sha256 = _validate_sha256_hex(str(manifest.get("source_sha256") or ""), "source_sha256")
        try:
            num_chunks = _validate_nonneg_int(manifest.get("num_chunks"), "num_chunks")
            raw_utf8_bytes = _validate_nonneg_int(manifest.get("raw_utf8_bytes"), "raw_utf8_bytes")
            raw_char_len = _validate_nonneg_int(manifest.get("raw_char_len"), "raw_char_len")
        except BookmarkSpanError as exc:
            raise BookmarkIntegrityError(f"Corrupt manifest integer field in {manifest_path}: {exc}") from exc
        raw_sep = manifest.get("separator", "")
        if not isinstance(raw_sep, str):
            raise BookmarkIntegrityError(
                f"Bookmark manifest separator must be a string, got {type(raw_sep).__name__}"
            )
        try:
            separator, _ = _encode_strict_utf8(raw_sep, "manifest.separator")
        except BookmarkSpanError as exc:
            raise BookmarkIntegrityError(f"Corrupt manifest separator in {manifest_path}: {exc}") from exc

        raw_w = manifest.get("hybrid_weights", list(DEFAULT_HYBRID_WEIGHTS))
        raw_tm = manifest.get("hybrid_theoretical_mins", list(DEFAULT_HYBRID_THEORETICAL_MINS))
        weights = _validate_hybrid_weights(raw_w, error_cls=BookmarkIntegrityError)
        tmins = _validate_hybrid_tmins(raw_tm, error_cls=BookmarkIntegrityError)

        spans_path = bdir / "spans.bin"
        digests_path = bdir / "digests.bin"
        fstx_path = bdir / "text.fstx"
        for req_p in (spans_path, digests_path, fstx_path):
            if not req_p.is_file():
                raise BookmarkIntegrityError(f"Missing required bookmark bundle file: {req_p}")

        spans_bytes = spans_path.read_bytes()
        digests_bytes = digests_path.read_bytes()

        if verify_manifest_digests:
            exp_spans_sha = _validate_sha256_hex(str(manifest.get("spans_sha256") or ""), "spans_sha256")
            got_spans_sha = hashlib.sha256(spans_bytes).hexdigest()
            if not hmac.compare_digest(got_spans_sha, exp_spans_sha):
                raise BookmarkIntegrityError(
                    f"spans.bin SHA-256 mismatch for {doc_id}: expected {exp_spans_sha}, got {got_spans_sha}"
                )
            exp_dig_sha = _validate_sha256_hex(str(manifest.get("digests_sha256") or ""), "digests_sha256")
            got_dig_sha = hashlib.sha256(digests_bytes).hexdigest()
            if not hmac.compare_digest(got_dig_sha, exp_dig_sha):
                raise BookmarkIntegrityError(
                    f"digests.bin SHA-256 mismatch for {doc_id}: expected {exp_dig_sha}, got {got_dig_sha}"
                )

        records = _unpack_spans_binary(
            spans_bytes,
            digests_bytes,
            doc_id=doc_id,
            source_sha256=source_sha256,
            num_chunks=num_chunks,
            raw_utf8_bytes=raw_utf8_bytes,
            raw_char_len=raw_char_len,
        )

        fstx_handle: SeekableTextStore | None = None
        vpack_handle: VPackV3MmapHandle | None = None
        bm25_wire_handle: FSBM2Index | None = None
        try:
            try:
                fstx_handle = open_seekable_text_store(fstx_path, mmap=mmap)
            except Exception as exc:
                raise BookmarkIntegrityError(f"Failed to open FSTX0001 store {fstx_path}: {exc}") from exc
            if fstx_handle.num_docs != num_chunks:
                raise BookmarkIntegrityError(
                    f"FSTX0001 num_docs ({fstx_handle.num_docs}) != manifest num_chunks ({num_chunks})"
                )

            vpack_codec = manifest.get("vpack_codec")
            if load_vpack and bool(manifest.get("has_vpack", False)):
                vpack_path = bdir / "vectors.vpack"
                if not vpack_path.is_file():
                    raise BookmarkIntegrityError(f"Manifest declares has_vpack=True but missing {vpack_path}")
                try:
                    vpack_handle = open_vpack_v3(vpack_path)
                except Exception as exc:
                    raise BookmarkIntegrityError(f"Failed to open vpack store {vpack_path}: {exc}") from exc
                if int(vpack_handle.index.num_vectors) != num_chunks:
                    raise BookmarkIntegrityError(
                        f"vpack num_vectors ({vpack_handle.index.num_vectors}) != manifest num_chunks ({num_chunks})"
                    )

            if load_bm25 and bool(manifest.get("has_bm25_wire", False)):
                bm25_path = bdir / "terms.fsbm"
                if not bm25_path.is_file():
                    raise BookmarkIntegrityError(f"Manifest declares has_bm25_wire=True but missing {bm25_path}")
                try:
                    bm25_wire_handle = open_bm25_wire(bm25_path, mmap=mmap)
                except Exception as exc:
                    raise BookmarkIntegrityError(f"Failed to open BM25 wire store {bm25_path}: {exc}") from exc
                if int(bm25_wire_handle.num_docs) != num_chunks:
                    raise BookmarkIntegrityError(
                        f"FSBM2 num_docs ({bm25_wire_handle.num_docs}) != manifest num_chunks ({num_chunks})"
                    )

            return cls(
                bundle_dir=bdir,
                doc_id=doc_id,
                source_sha256=source_sha256,
                raw_utf8_bytes=raw_utf8_bytes,
                raw_char_len=raw_char_len,
                separator=separator,
                records=records,
                digests_bytes=digests_bytes,
                fstx=fstx_handle,
                vpack=vpack_handle,
                vpack_codec=str(vpack_codec) if vpack_codec is not None else None,
                bm25_wire=bm25_wire_handle,
                bm25_index=None,
                hybrid_weights=weights,
                hybrid_theoretical_mins=tmins,
            )
        except BaseException:
            if bm25_wire_handle is not None:
                bm25_wire_handle.close()
            if vpack_handle is not None:
                vpack_handle.close()
            if fstx_handle is not None:
                fstx_handle.close()
            raise

    def get_record(self, chunk_id: int) -> ChunkSpanRecord:
        cid = _validate_nonneg_int(chunk_id, "chunk_id")
        if cid >= self.num_chunks:
            raise BookmarkSpanError(f"chunk_id {cid} out of range [0, {self.num_chunks})")
        return self.records[cid]

    def _verify_chunk_text(self, cid: int, text: str) -> tuple[str, bytes, str]:
        rec = self.records[cid]
        try:
            raw = text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            self.digest_mismatches += 1
            raise BookmarkIntegrityError(f"Non-UTF-8 chunk decoded on {self.doc_id} chunk {cid}: {exc}") from exc
        got_digest = hashlib.sha256(raw).digest()
        exp_digest = self._digests[cid * 32 : (cid + 1) * 32]
        if not hmac.compare_digest(got_digest, exp_digest):
            self.digest_mismatches += 1
            raise BookmarkIntegrityError(
                f"FSTX0001 SHA-256 mismatch on {self.doc_id} chunk {cid}: "
                f"expected {exp_digest.hex()}, got {got_digest.hex()}"
            )
        if len(raw) != rec.byte_length or len(text) != rec.char_length:
            self.digest_mismatches += 1
            raise BookmarkIntegrityError(
                f"Chunk span length mismatch on {self.doc_id} chunk {cid}: "
                f"got ({len(raw)} B, {len(text)} chars) != expected ({rec.byte_length} B, {rec.char_length} chars)"
            )
        return text, raw, got_digest.hex()

    def _read_verified_chunk(self, cid: int) -> tuple[str, bytes, str]:
        fstx = self._ensure_open()
        if cid < 0 or cid >= self.num_chunks:
            raise BookmarkSpanError(f"chunk_id {cid} out of range [0, {self.num_chunks})")
        try:
            txt = fstx.get_doc(cid)
        except Exception as exc:
            self.digest_mismatches += 1
            raise BookmarkIntegrityError(
                f"Tampered or unreadable FSTX0001 frame on {self.doc_id} chunk {cid}: {exc}"
            ) from exc
        return self._verify_chunk_text(cid, txt)

    def _iter_all_verified_chunks(self) -> Iterable[tuple[int, str, bytes, str]]:
        """Stream every `FSTX0001` frame once in document order, SHA-256-verifying every chunk."""
        fstx = self._ensure_open()
        if self.num_chunks == 0:
            return
        dpf = fstx.docs_per_frame
        perm = fstx.doc_id_perm
        if perm is None:
            for fi in range(fstx.num_frames):
                try:
                    frame_docs = fstx.read_frame(fi)
                except Exception as exc:
                    self.digest_mismatches += 1
                    raise BookmarkIntegrityError(
                        f"Tampered or unreadable FSTX0001 frame {fi} on {self.doc_id}: {exc}"
                    ) from exc
                base = fi * dpf
                for offset, txt in enumerate(frame_docs):
                    cid = base + offset
                    v_txt, v_raw, v_hex = self._verify_chunk_text(cid, txt)
                    yield cid, v_txt, v_raw, v_hex
        else:
            decoded: list[str | None] = [None] * self.num_chunks
            for fi in range(fstx.num_frames):
                try:
                    frame_docs = fstx.read_frame(fi)
                except Exception as exc:
                    self.digest_mismatches += 1
                    raise BookmarkIntegrityError(
                        f"Tampered or unreadable FSTX0001 frame {fi} on {self.doc_id}: {exc}"
                    ) from exc
                base = fi * dpf
                for offset, txt in enumerate(frame_docs):
                    ext_cid = int(perm[base + offset])
                    decoded[ext_cid] = txt
            for cid in range(self.num_chunks):
                txt_opt = decoded[cid]
                if txt_opt is None:
                    self.digest_mismatches += 1
                    raise BookmarkIntegrityError(f"Missing chunk {cid} in permuted FSTX0001 store {self.doc_id}")
                v_txt, v_raw, v_hex = self._verify_chunk_text(cid, txt_opt)
                yield cid, v_txt, v_raw, v_hex

    def make_bookmark(
        self,
        chunk_id: int,
        *,
        local_char_start: int | None = None,
        local_char_end: int | None = None,
        local_byte_start: int | None = None,
        local_byte_end: int | None = None,
        include_span_digest: bool = False,
    ) -> SourceSpanBookmark:
        """Create an exact `SourceSpanBookmark` for a full chunk or a validated UTF-8 sub-span."""
        rec = self.get_record(chunk_id)
        has_char = local_char_start is not None or local_char_end is not None
        has_byte = local_byte_start is not None or local_byte_end is not None
        if has_char and has_byte:
            raise BookmarkSpanError("Specify either local_char_* or local_byte_*, not both")
        if not has_char and not has_byte and not include_span_digest:
            return rec.to_bookmark(include_chunk_digest=True)

        chunk_text, chunk_bytes, chunk_hex = self._read_verified_chunk(rec.chunk_id)
        if has_char:
            c0 = 0 if local_char_start is None else _validate_nonneg_int(local_char_start, "local_char_start")
            c1 = len(chunk_text) if local_char_end is None else _validate_nonneg_int(local_char_end, "local_char_end")
            if c0 > c1 or c1 > len(chunk_text):
                raise BookmarkSpanError(
                    f"local char span [{c0}:{c1}) out of bounds for chunk {rec.chunk_id} (len={len(chunk_text)})"
                )
            prefix_b = len(chunk_text[:c0].encode("utf-8"))
            sub_text = chunk_text[c0:c1]
            sub_bytes = sub_text.encode("utf-8")
            b0 = prefix_b
            b1 = b0 + len(sub_bytes)
        elif has_byte:
            b0 = 0 if local_byte_start is None else _validate_nonneg_int(local_byte_start, "local_byte_start")
            b1 = len(chunk_bytes) if local_byte_end is None else _validate_nonneg_int(local_byte_end, "local_byte_end")
            if b0 > b1 or b1 > len(chunk_bytes):
                raise BookmarkSpanError(
                    f"local byte span [{b0}:{b1}) out of bounds for chunk {rec.chunk_id} (len={len(chunk_bytes)})"
                )
            try:
                prefix_text = chunk_bytes[:b0].decode("utf-8", errors="strict")
                sub_text = chunk_bytes[b0:b1].decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise BookmarkSpanError(
                    f"local byte span [{b0}:{b1}) splits a multi-byte UTF-8 codepoint on chunk {rec.chunk_id}: {exc}"
                ) from exc
            sub_bytes = chunk_bytes[b0:b1]
            c0 = len(prefix_text)
            c1 = c0 + len(sub_text)
        else:
            b0, b1 = 0, len(chunk_bytes)
            c0, c1 = 0, len(chunk_text)
            sub_bytes = chunk_bytes

        return SourceSpanBookmark(
            source_sha256=self.source_sha256,
            doc_id=self.doc_id,
            chunk_id=rec.chunk_id,
            byte_start=rec.byte_start + b0,
            byte_end=rec.byte_start + b1,
            char_start=rec.char_start + c0,
            char_end=rec.char_start + c1,
            token_estimate=estimate_tokens(sub_bytes),
            chunk_sha256=chunk_hex,
            span_sha256=hashlib.sha256(sub_bytes).hexdigest() if include_span_digest else None,
        )

    def _validate_bookmark_metadata(
        self,
        bookmark: SourceSpanBookmark,
        *,
        max_bytes: int | None = None,
        max_tokens: int | None = None,
    ) -> ChunkSpanRecord:
        if bookmark.doc_id != self.doc_id:
            raise BookmarkIntegrityError(
                f"Cross-document bookmark mismatch: bookmark.doc_id={bookmark.doc_id!r} != index.doc_id={self.doc_id!r}"
            )
        if not hmac.compare_digest(bookmark.source_sha256, self.source_sha256):
            raise BookmarkIntegrityError(
                f"Stale/wrong source_sha256 for {self.doc_id}: "
                f"bookmark={bookmark.source_sha256} != index={self.source_sha256}"
            )
        rec = self.get_record(bookmark.chunk_id)
        if bookmark.chunk_sha256 is not None and not hmac.compare_digest(bookmark.chunk_sha256, rec.chunk_sha256):
            raise BookmarkIntegrityError(
                f"Stale/wrong chunk_sha256 on {self.doc_id} chunk {rec.chunk_id}: "
                f"bookmark={bookmark.chunk_sha256} != index={rec.chunk_sha256}"
            )
        if bookmark.byte_start < rec.byte_start or bookmark.byte_end > rec.byte_end:
            raise BookmarkSpanError(
                f"Bookmark byte span [{bookmark.byte_start}:{bookmark.byte_end}) outside chunk {rec.chunk_id} "
                f"[{rec.byte_start}:{rec.byte_end})"
            )
        if bookmark.char_start < rec.char_start or bookmark.char_end > rec.char_end:
            raise BookmarkSpanError(
                f"Bookmark char span [{bookmark.char_start}:{bookmark.char_end}) outside chunk {rec.chunk_id} "
                f"[{rec.char_start}:{rec.char_end})"
            )
        span_bytes = bookmark.byte_length
        if max_bytes is not None:
            mb = _validate_nonneg_int(max_bytes, "max_bytes")
            if span_bytes > mb:
                raise BookmarkBudgetError(f"Bookmark byte span {span_bytes} exceeds max_bytes={mb}")
        if max_tokens is not None:
            mt = _validate_nonneg_int(max_tokens, "max_tokens")
            if bookmark.token_estimate > mt:
                raise BookmarkBudgetError(
                    f"Bookmark token_estimate {bookmark.token_estimate} exceeds max_tokens={mt}"
                )
        return rec

    def _extract_verified_subspan(
        self,
        bookmark: SourceSpanBookmark,
        rec: ChunkSpanRecord,
        chunk_text: str,
        chunk_bytes: bytes,
        chunk_hex: str,
        *,
        max_tokens: int | None = None,
    ) -> VerifiedSpan:
        rel_b0 = bookmark.byte_start - rec.byte_start
        rel_b1 = bookmark.byte_end - rec.byte_start
        rel_c0 = bookmark.char_start - rec.char_start
        rel_c1 = bookmark.char_end - rec.char_start

        span_raw = chunk_bytes[rel_b0:rel_b1]
        try:
            span_from_bytes = span_raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise BookmarkSpanError(
                f"Bookmark byte offsets [{bookmark.byte_start}:{bookmark.byte_end}) split a UTF-8 codepoint "
                f"on {self.doc_id} chunk {rec.chunk_id}: {exc}"
            ) from exc

        span_from_chars = chunk_text[rel_c0:rel_c1]
        if span_from_bytes != span_from_chars:
            raise BookmarkSpanError(
                f"Bookmark byte span [{bookmark.byte_start}:{bookmark.byte_end}) does not match "
                f"char span [{bookmark.char_start}:{bookmark.char_end}) on {self.doc_id} chunk {rec.chunk_id}"
            )
        try:
            prefix_from_bytes = chunk_bytes[:rel_b0].decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise BookmarkSpanError(
                f"Bookmark byte_start {bookmark.byte_start} is not on a UTF-8 boundary on {self.doc_id} chunk {rec.chunk_id}"
            ) from exc
        if len(prefix_from_bytes) != rel_c0:
            raise BookmarkSpanError(
                f"Bookmark byte_start {bookmark.byte_start} maps to char {rec.char_start + len(prefix_from_bytes)}, "
                f"not char_start {bookmark.char_start} on {self.doc_id} chunk {rec.chunk_id}"
            )

        actual_toks = estimate_tokens(span_raw)
        if max_tokens is not None and actual_toks > int(max_tokens):
            raise BookmarkBudgetError(
                f"Verified span token estimate ({actual_toks}) exceeds max_tokens={int(max_tokens)}"
            )

        span_hex = hashlib.sha256(span_raw).hexdigest()
        if bookmark.span_sha256 is not None and not hmac.compare_digest(bookmark.span_sha256, span_hex):
            raise BookmarkIntegrityError(
                f"Bookmark span_sha256 mismatch on {self.doc_id} chunk {rec.chunk_id}: "
                f"expected {bookmark.span_sha256}, got {span_hex}"
            )

        return VerifiedSpan(
            bookmark=bookmark,
            text=span_from_bytes,
            chunk_text=chunk_text,
            chunk_sha256=chunk_hex,
            span_sha256=span_hex,
            verified_digest=True,
        )

    def resolve_bookmark(
        self,
        bookmark: SourceSpanBookmark,
        *,
        max_bytes: int | None = None,
        max_tokens: int | None = None,
    ) -> VerifiedSpan:
        """Fail-closed exact recovery of a single `SourceSpanBookmark` from `FSTX0001`."""
        self._ensure_open()
        rec = self._validate_bookmark_metadata(bookmark, max_bytes=max_bytes, max_tokens=max_tokens)
        chunk_text, chunk_bytes, chunk_hex = self._read_verified_chunk(rec.chunk_id)
        return self._extract_verified_subspan(
            bookmark, rec, chunk_text, chunk_bytes, chunk_hex, max_tokens=max_tokens
        )

    def resolve_bookmarks(
        self,
        bookmarks: Sequence[SourceSpanBookmark],
        *,
        max_total_bytes: int | None = None,
        max_total_tokens: int | None = None,
    ) -> list[VerifiedSpan]:
        """Batch-resolve bookmarks with frame coalescing and cumulative fail-closed budget enforcement."""
        fstx = self._ensure_open()
        if not bookmarks:
            return []

        eff_max_bytes = _validate_nonneg_int(max_total_bytes, "max_total_bytes") if max_total_bytes is not None else None
        eff_max_tokens = _validate_nonneg_int(max_total_tokens, "max_total_tokens") if max_total_tokens is not None else None

        recs: list[ChunkSpanRecord] = []
        cum_bytes = 0
        cum_est_tokens = 0
        for bm in bookmarks:
            rec = self._validate_bookmark_metadata(bm)
            cum_bytes += bm.byte_length
            cum_est_tokens += bm.token_estimate
            if eff_max_bytes is not None and cum_bytes > eff_max_bytes:
                raise BookmarkBudgetError(
                    f"Total requested bookmark bytes ({cum_bytes}) exceeds max_total_bytes={eff_max_bytes}"
                )
            if eff_max_tokens is not None and cum_est_tokens > eff_max_tokens:
                raise BookmarkBudgetError(
                    f"Total requested bookmark tokens ({cum_est_tokens}) exceeds max_total_tokens={eff_max_tokens}"
                )
            recs.append(rec)

        unique_cids = list(dict.fromkeys(r.chunk_id for r in recs))
        try:
            raw_texts = fstx.get_docs(unique_cids)
        except Exception as exc:
            self.digest_mismatches += 1
            raise BookmarkIntegrityError(
                f"Tampered or unreadable FSTX0001 frame while resolving batch on {self.doc_id}: {exc}"
            ) from exc

        verified_chunks: dict[int, tuple[str, bytes, str]] = {}
        for cid, txt in zip(unique_cids, raw_texts, strict=True):
            verified_chunks[cid] = self._verify_chunk_text(cid, txt)

        out: list[VerifiedSpan] = []
        actual_tok_total = 0
        for bm, rec in zip(bookmarks, recs, strict=True):
            c_txt, c_raw, c_hex = verified_chunks[rec.chunk_id]
            vspan = self._extract_verified_subspan(bm, rec, c_txt, c_raw, c_hex)
            actual_tok_total += estimate_tokens(vspan.text)
            if eff_max_tokens is not None and actual_tok_total > eff_max_tokens:
                raise BookmarkBudgetError(
                    f"Total verified span tokens ({actual_tok_total}) exceeds max_total_tokens={eff_max_tokens}"
                )
            out.append(vspan)
        return out

    def fetch_verified_chunks(
        self,
        chunk_ids: Sequence[int],
        *,
        max_total_bytes: int | None = None,
        max_total_tokens: int | None = None,
    ) -> list[VerifiedSpan]:
        """Fetch full chunks by ID with strict SHA-256 verification and optional budget caps."""
        bookmarks = [self.get_record(cid).to_bookmark(include_chunk_digest=True) for cid in chunk_ids]
        return self.resolve_bookmarks(
            bookmarks, max_total_bytes=max_total_bytes, max_total_tokens=max_total_tokens
        )

    def reconstruct_verified_source(self) -> tuple[str, list[VerifiedSpan]]:
        """Reconstruct full document text from `FSTX0001`, failing closed on non-contiguous spans or digest mismatch."""
        self._ensure_open()
        if not self._records_losslessly_cover_source():
            raise BookmarkIntegrityError(
                f"Cannot losslessly reconstruct full document {self.doc_id!r}: "
                f"chunks do not contiguously cover [0, {self.raw_utf8_bytes}) with separator={self.separator!r}"
            )
        sep_bytes = self.separator.encode("utf-8")
        full_hasher = hashlib.sha256()
        texts: list[str] = []
        spans: list[VerifiedSpan] = []
        total_bytes = 0
        for cid, txt, raw, chk_hex in self._iter_all_verified_chunks():
            if cid > 0 and sep_bytes:
                full_hasher.update(sep_bytes)
                total_bytes += len(sep_bytes)
            full_hasher.update(raw)
            total_bytes += len(raw)
            texts.append(txt)
            bm = self.records[cid].to_bookmark(include_chunk_digest=True)
            spans.append(
                VerifiedSpan(
                    bookmark=bm,
                    text=txt,
                    chunk_text=txt,
                    chunk_sha256=chk_hex,
                    span_sha256=chk_hex,
                    verified_digest=True,
                )
            )
        if len(spans) != self.num_chunks or total_bytes != self.raw_utf8_bytes:
            raise BookmarkIntegrityError(
                f"Reconstructed byte length ({total_bytes}) != raw_utf8_bytes ({self.raw_utf8_bytes}) for {self.doc_id}"
            )
        got_src = full_hasher.hexdigest()
        if not hmac.compare_digest(got_src, self.source_sha256):
            raise BookmarkIntegrityError(
                f"Reconstructed full-document SHA-256 mismatch for {self.doc_id}: "
                f"expected {self.source_sha256}, got {got_src}"
            )
        return self.separator.join(texts), spans

    def verify_all(self, *, verify_source_sha256: bool = True) -> dict[str, Any]:
        """Stream and SHA-256-verify every chunk (failing closed if `verify_source_sha256=True` cannot verify source)."""
        t0 = time.perf_counter()
        sep_bytes = self.separator.encode("utf-8")
        full_hasher = hashlib.sha256()
        count = 0
        total_bytes = 0
        for cid, _, raw, _ in self._iter_all_verified_chunks():
            if cid > 0 and sep_bytes:
                full_hasher.update(sep_bytes)
                total_bytes += len(sep_bytes)
            full_hasher.update(raw)
            total_bytes += len(raw)
            count += 1
        if count != self.num_chunks:
            raise BookmarkIntegrityError(f"Verified {count} chunks != expected {self.num_chunks}")

        source_checked = False
        if verify_source_sha256:
            if not self._records_losslessly_cover_source() or total_bytes != self.raw_utf8_bytes:
                raise BookmarkIntegrityError(
                    f"Cannot verify full-document source_sha256 for {self.doc_id}: reconstructed "
                    f"{total_bytes} B vs manifest raw_utf8_bytes={self.raw_utf8_bytes} B (or non-contiguous spans)"
                )
            got_src = full_hasher.hexdigest()
            if not hmac.compare_digest(got_src, self.source_sha256):
                raise BookmarkIntegrityError(
                    f"Reconstructed full-document SHA-256 mismatch for {self.doc_id}: "
                    f"expected {self.source_sha256}, got {got_src}"
                )
            source_checked = True

        return {
            "doc_id": self.doc_id,
            "source_sha256": self.source_sha256,
            "chunks_verified": count,
            "source_sha256_verified": source_checked,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def _search_bm25_raw(self, query_text: str, cand_k: int, *, positive_only: bool) -> tuple[np.ndarray, np.ndarray]:
        if self._bm25_wire is not None:
            bi, bs = self._bm25_wire.search([query_text], cand_k, positive_only=positive_only)
            return np.asarray(bi[0], dtype=np.int32), np.asarray(bs[0], dtype=np.float32)
        if self._bm25_index is not None:
            bi, bs = self._bm25_index.search([query_text], cand_k, positive_only=positive_only)
            return np.asarray(bi[0], dtype=np.int32), np.asarray(bs[0], dtype=np.float32)
        raise ValueError(f"ContextBookmarkIndex {self.doc_id!r} was opened without a BM25 index")

    def search_bm25(
        self,
        query_text: str,
        *,
        top_k: int = 4,
        exclude: set[int] | frozenset[int] | None = None,
        positive_only: bool = True,
    ) -> list[tuple[SourceSpanBookmark, float]]:
        """Warm pure-CPU lexical BM25 lookup returning exact `SourceSpanBookmark` hits."""
        self._ensure_open()
        k = _validate_nonneg_int(top_k, "top_k")
        if k == 0 or self.num_chunks == 0:
            return []
        excl = exclude or set()
        cand_k = min(self.num_chunks, max(16, k + len(excl) + 8))
        ids, scores = self._search_bm25_raw(query_text, cand_k, positive_only=positive_only)
        out: list[tuple[SourceSpanBookmark, float]] = []
        for raw_cid, raw_sc in zip(ids.tolist(), scores.tolist(), strict=True):
            cid = int(raw_cid)
            sc = float(raw_sc)
            if cid < 0 or cid >= self.num_chunks or cid in excl:
                continue
            if not math.isfinite(sc) or (positive_only and sc <= 0.0):
                continue
            out.append((self.records[cid].to_bookmark(include_chunk_digest=True), sc))
            if len(out) >= k:
                break
        return out

    def search_dense(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 6,
        exclude: set[int] | frozenset[int] | None = None,
        rerank_top_r: int = 100,
        use_rerank: bool = True,
        max_threads: int = 1,
    ) -> list[tuple[SourceSpanBookmark, float]]:
        """Warm pure-CPU `.vpack` (`e8_2b`) dense vector search returning exact `SourceSpanBookmark` hits."""
        self._ensure_open()
        if self._vpack is None:
            raise ValueError(f"ContextBookmarkIndex {self.doc_id!r} does not contain a .vpack vector index")
        k = _validate_nonneg_int(top_k, "top_k")
        if k == 0 or self.num_chunks == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = sanitize_vectors_unit_norm(q)
        if q.shape[0] != 1:
            raise ValueError(f"Expected single query vector [D] or [1, D], got {q.shape}")
        if float(np.linalg.norm(q[0])) == 0.0:
            return []

        excl = exclude or set()
        cand_k = min(self.num_chunks, max(24, k + len(excl) + 8))
        vi, vs = self._vpack.index.search_dense(
            q,
            k=cand_k,
            rerank_top_r=int(rerank_top_r),
            use_rerank=bool(use_rerank),
            use_metal=False,
            max_threads=int(max_threads),
        )
        out: list[tuple[SourceSpanBookmark, float]] = []
        for raw_cid, raw_sc in zip(vi[0].tolist(), vs[0].tolist(), strict=True):
            cid = int(raw_cid)
            sc = float(raw_sc)
            if cid < 0 or cid >= self.num_chunks or cid in excl or not math.isfinite(sc):
                continue
            out.append((self.records[cid].to_bookmark(include_chunk_digest=True), sc))
            if len(out) >= k:
                break
        return out

    def search_hybrid(
        self,
        query_text: str,
        query_vec: np.ndarray | None = None,
        *,
        top_k: int = 6,
        exclude: set[int] | frozenset[int] | None = None,
        weights: tuple[float, float] | None = None,
        theoretical_mins: tuple[float | None, float | None] | None = None,
        rerank_top_r: int = 100,
        use_rerank: bool = True,
        max_threads: int = 1,
    ) -> list[tuple[SourceSpanBookmark, float]]:
        """Warm hybrid dense + BM25 search via `tmm_cc_fuse` with production default weights `(1.0, 0.25)`."""
        self._ensure_open()
        k = _validate_nonneg_int(top_k, "top_k")
        if k == 0 or self.num_chunks == 0:
            return []
        if query_vec is None or self._vpack is None:
            return self.search_bm25(query_text, top_k=k, exclude=exclude, positive_only=True)

        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = sanitize_vectors_unit_norm(q)
        if q.shape[0] != 1:
            raise ValueError(f"Expected single query vector [D] or [1, D], got {q.shape}")
        if float(np.linalg.norm(q[0])) == 0.0:
            if not self.has_bm25:
                return []
            return self.search_bm25(query_text, top_k=k, exclude=exclude, positive_only=True)

        if not self.has_bm25:
            return self.search_dense(
                q,
                top_k=k,
                exclude=exclude,
                rerank_top_r=rerank_top_r,
                use_rerank=use_rerank,
                max_threads=max_threads,
            )

        excl = exclude or set()
        cand_k = min(self.num_chunks, max(24, k + len(excl) + 8))
        bi, bs = self._search_bm25_raw(query_text, cand_k, positive_only=False)
        vi, vs = self._vpack.index.search_dense(
            q,
            k=cand_k,
            rerank_top_r=int(rerank_top_r),
            use_rerank=bool(use_rerank),
            use_metal=False,
            max_threads=int(max_threads),
        )
        eff_weights = self.hybrid_weights if weights is None else _validate_hybrid_weights(weights)
        eff_tmins = self.hybrid_theoretical_mins if theoretical_mins is None else _validate_hybrid_tmins(theoretical_mins)
        fused = tmm_cc_fuse(
            [(vi[0], vs[0]), (bi, bs)],
            weights=eff_weights,
            theoretical_mins=eff_tmins,
            top_k=cand_k,
        )
        out: list[tuple[SourceSpanBookmark, float]] = []
        for raw_cid, fused_sc in fused:
            cid = int(raw_cid)
            if cid < 0 or cid >= self.num_chunks or cid in excl:
                continue
            out.append((self.records[cid].to_bookmark(include_chunk_digest=True), float(fused_sc)))
            if len(out) >= k:
                break
        return out

    def count_matches(
        self,
        pattern: str,
        *,
        regex: bool = False,
        case_sensitive: bool = False,
        whole_word: bool = False,
        max_matches: int | None = None,
        context_chars: int = 48,
    ) -> FullDocScanResult:
        """Deterministic pure-CPU full-doc `FSTX0001` scan with per-chunk SHA-256 verification.

        Streams and SHA-256-verifies every chunk once. When chunks contiguously partition the
        document, scans across the joined verified stream so cross-chunk phrases are found and
        mid-word chunk splits never trigger false word-boundary matches.
        """
        t0 = time.perf_counter()
        self._ensure_open()
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("pattern must be a non-empty string")
        eff_max = None if max_matches is None else _validate_nonneg_int(max_matches, "max_matches")
        ctx_c = _validate_nonneg_int(context_chars, "context_chars")
        compiled = _build_scan_regex(
            pattern, regex=regex, case_sensitive=case_sensitive, whole_word=whole_word
        )

        verified_rows: list[tuple[int, str, bytes, str]] = []
        for cid, chunk_text, chunk_raw, chunk_hex in self._iter_all_verified_chunks():
            verified_rows.append((cid, chunk_text, chunk_raw, chunk_hex))
        scanned = len(verified_rows)

        total_matches = 0
        matching_cids_seen: set[int] = set()
        matching_cids: list[int] = []
        matches_out: list[ScanMatch] = []

        full_text = self._verify_and_join_lossless_full_text(verified_rows, op_name="count_matches")
        if scanned > 0 and full_text is not None:
            chunk_texts = [row[1] for row in verified_rows]
            chunk_hexes = [row[3] for row in verified_rows]
            char_starts = [r.char_start for r in self.records]

            for m in compiled.finditer(full_text):
                if m.start() == m.end():
                    continue
                total_matches += 1
                m_c0, m_c1 = m.start(), m.end()
                start_cid = max(0, bisect_right(char_starts, m_c0) - 1)
                # If match begins inside a separator between chunks, snap start_cid to the next chunk if possible
                if m_c0 >= self.records[start_cid].char_end and start_cid + 1 < self.num_chunks:
                    start_cid += 1
                end_cid = max(start_cid, bisect_right(char_starts, max(m_c0, m_c1 - 1)) - 1)
                for touched in range(start_cid, end_cid + 1):
                    if touched not in matching_cids_seen:
                        matching_cids_seen.add(touched)
                        matching_cids.append(touched)

                if eff_max is None or len(matches_out) < eff_max:
                    rec = self.records[start_cid]
                    c_txt = chunk_texts[start_cid]
                    local_c0 = max(0, min(len(c_txt), m_c0 - rec.char_start))
                    local_c1 = max(local_c0, min(len(c_txt), m_c1 - rec.char_start))
                    prefix_b = len(c_txt[:local_c0].encode("utf-8"))
                    span_txt = c_txt[local_c0:local_c1]
                    span_bytes = span_txt.encode("utf-8")
                    bm = SourceSpanBookmark(
                        source_sha256=self.source_sha256,
                        doc_id=self.doc_id,
                        chunk_id=start_cid,
                        byte_start=rec.byte_start + prefix_b,
                        byte_end=rec.byte_start + prefix_b + len(span_bytes),
                        char_start=rec.char_start + local_c0,
                        char_end=rec.char_start + local_c1,
                        token_estimate=estimate_tokens(span_bytes),
                        chunk_sha256=chunk_hexes[start_cid],
                        span_sha256=hashlib.sha256(span_bytes).hexdigest(),
                    )
                    ex0 = max(0, m_c0 - ctx_c)
                    ex1 = min(len(full_text), m_c1 + ctx_c)
                    multi = end_cid > start_cid or m_c0 < rec.char_start or m_c1 > rec.char_end
                    matches_out.append(
                        ScanMatch(
                            doc_id=self.doc_id,
                            chunk_id=start_cid,
                            match_text=m.group(0),
                            chunk_char_start=local_c0,
                            chunk_char_end=local_c1,
                            bookmark=bm,
                            context_excerpt=full_text[ex0:ex1],
                            spans_multiple_chunks=multi,
                            end_chunk_id=(end_cid if multi else None),
                        )
                    )
        else:
            for cid, chunk_text, _, chunk_hex in verified_rows:
                rec = self.records[cid]
                last_c = 0
                last_b = 0
                for m in compiled.finditer(chunk_text):
                    if m.start() == m.end():
                        continue
                    total_matches += 1
                    if cid not in matching_cids_seen:
                        matching_cids_seen.add(cid)
                        matching_cids.append(cid)
                    if eff_max is None or len(matches_out) < eff_max:
                        c0, c1 = m.start(), m.end()
                        last_b += len(chunk_text[last_c:c0].encode("utf-8"))
                        m_text = m.group(0)
                        m_bytes = m_text.encode("utf-8")
                        b0 = last_b
                        b1 = b0 + len(m_bytes)
                        last_c = c1
                        last_b = b1
                        bm = SourceSpanBookmark(
                            source_sha256=self.source_sha256,
                            doc_id=self.doc_id,
                            chunk_id=cid,
                            byte_start=rec.byte_start + b0,
                            byte_end=rec.byte_start + b1,
                            char_start=rec.char_start + c0,
                            char_end=rec.char_start + c1,
                            token_estimate=estimate_tokens(m_bytes),
                            chunk_sha256=chunk_hex,
                            span_sha256=hashlib.sha256(m_bytes).hexdigest(),
                        )
                        ex0 = max(0, c0 - ctx_c)
                        ex1 = min(len(chunk_text), c1 + ctx_c)
                        matches_out.append(
                            ScanMatch(
                                doc_id=self.doc_id,
                                chunk_id=cid,
                                match_text=m_text,
                                chunk_char_start=c0,
                                chunk_char_end=c1,
                                bookmark=bm,
                                context_excerpt=chunk_text[ex0:ex1],
                            )
                        )

        return FullDocScanResult(
            doc_id=self.doc_id,
            source_sha256=self.source_sha256,
            pattern=pattern,
            regex=bool(regex),
            case_sensitive=bool(case_sensitive),
            whole_word=bool(whole_word),
            chunks_scanned=scanned,
            chunks_verified=scanned,
            total_matches=total_matches,
            matching_chunk_ids=tuple(matching_cids),
            matches=tuple(matches_out),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def section_scan(
        self,
        heading_pattern: str | None = None,
        *,
        filter_pattern: str | None = None,
        regex: bool = False,
        case_sensitive: bool = False,
        max_entries: int | None = None,
        snippet_chars: int = 120,
    ) -> SectionScanResult:
        """Stream and SHA-256-verify every `FSTX0001` chunk to enumerate and filter structural sections."""
        t0 = time.perf_counter()
        self._ensure_open()
        eff_max = None if max_entries is None else _validate_nonneg_int(max_entries, "max_entries")
        snip_c = _validate_nonneg_int(snippet_chars, "snippet_chars")
        flags = 0 if case_sensitive else re.IGNORECASE

        custom_heading_re = re.compile(heading_pattern, flags=flags) if heading_pattern is not None else None
        filter_re: re.Pattern[str] | None = None
        if filter_pattern is not None:
            f_expr = filter_pattern if regex else re.escape(filter_pattern)
            filter_re = re.compile(f_expr, flags=flags)

        verified_rows = list(self._iter_all_verified_chunks())
        scanned = len(verified_rows)
        total_sections = 0
        entries: list[SectionScanEntry] = []

        full_text = self._verify_and_join_lossless_full_text(verified_rows, op_name="section_scan")
        if scanned > 0 and full_text is not None:
            chunk_texts = [row[1] for row in verified_rows]
            chunk_hexes = [row[3] for row in verified_rows]
            char_starts = [r.char_start for r in self.records]
            if custom_heading_re is not None:
                raw_matches = list(custom_heading_re.finditer(full_text))
            else:
                raw_matches = []
                for pat in _HEADING_PATTERNS:
                    raw_matches.extend(pat.finditer(full_text))
                raw_matches.sort(key=lambda m: (m.start(), -m.end()))

            dedup_matches: list[re.Match[str]] = []
            last_end = -1
            for m in raw_matches:
                if m.start() >= last_end:
                    dedup_matches.append(m)
                    last_end = m.end()

            for m in dedup_matches:
                heading_txt = (m.group(1) if m.lastindex and m.group(1) else m.group(0)).strip()
                heading_txt = re.sub(r"\s+", " ", heading_txt)
                if not heading_txt:
                    continue
                if filter_re is not None:
                    f_hits = list(filter_re.finditer(heading_txt))
                    if not f_hits:
                        continue
                    match_cnt = len(f_hits)
                else:
                    match_cnt = 1
                total_sections += 1
                if eff_max is None or len(entries) < eff_max:
                    m_c0, m_c1 = m.start(), m.end()
                    start_cid = max(0, bisect_right(char_starts, m_c0) - 1)
                    if m_c0 >= self.records[start_cid].char_end and start_cid + 1 < self.num_chunks:
                        start_cid += 1
                    rec = self.records[start_cid]
                    c_txt = chunk_texts[start_cid]
                    local_c0 = max(0, min(len(c_txt), m_c0 - rec.char_start))
                    local_c1 = max(local_c0, min(len(c_txt), m_c1 - rec.char_start))
                    prefix_b = len(c_txt[:local_c0].encode("utf-8"))
                    span_txt = c_txt[local_c0:local_c1]
                    span_bytes = span_txt.encode("utf-8")
                    bm = SourceSpanBookmark(
                        source_sha256=self.source_sha256,
                        doc_id=self.doc_id,
                        chunk_id=start_cid,
                        byte_start=rec.byte_start + prefix_b,
                        byte_end=rec.byte_start + prefix_b + len(span_bytes),
                        char_start=rec.char_start + local_c0,
                        char_end=rec.char_start + local_c1,
                        token_estimate=estimate_tokens(span_bytes),
                        chunk_sha256=chunk_hexes[start_cid],
                        span_sha256=hashlib.sha256(span_bytes).hexdigest(),
                    )
                    snip = full_text[m_c0 : min(len(full_text), m_c0 + snip_c)].strip()
                    entries.append(
                        SectionScanEntry(
                            doc_id=self.doc_id,
                            chunk_id=start_cid,
                            heading=heading_txt,
                            match_count=match_cnt,
                            bookmark=bm,
                            snippet=snip,
                        )
                    )
        else:
            for cid, chunk_text, _, chunk_hex in verified_rows:
                rec = self.records[cid]
                if custom_heading_re is not None:
                    raw_matches = list(custom_heading_re.finditer(chunk_text))
                else:
                    raw_matches = []
                    for pat in _HEADING_PATTERNS:
                        raw_matches.extend(pat.finditer(chunk_text))
                    raw_matches.sort(key=lambda m: (m.start(), -m.end()))

                dedup_matches = []
                last_end = -1
                for m in raw_matches:
                    if m.start() >= last_end:
                        dedup_matches.append(m)
                        last_end = m.end()

                last_c = 0
                last_b = 0
                for m in dedup_matches:
                    heading_txt = (m.group(1) if m.lastindex and m.group(1) else m.group(0)).strip()
                    heading_txt = re.sub(r"\s+", " ", heading_txt)
                    if not heading_txt:
                        continue
                    if filter_re is not None:
                        f_hits = list(filter_re.finditer(heading_txt))
                        if not f_hits:
                            continue
                        match_cnt = len(f_hits)
                    else:
                        match_cnt = 1
                    total_sections += 1
                    if eff_max is None or len(entries) < eff_max:
                        c0, c1 = m.start(), m.end()
                        last_b += len(chunk_text[last_c:c0].encode("utf-8"))
                        m_bytes = m.group(0).encode("utf-8")
                        b0 = last_b
                        b1 = b0 + len(m_bytes)
                        last_c = c1
                        last_b = b1
                        bm = SourceSpanBookmark(
                            source_sha256=self.source_sha256,
                            doc_id=self.doc_id,
                            chunk_id=cid,
                            byte_start=rec.byte_start + b0,
                            byte_end=rec.byte_start + b1,
                            char_start=rec.char_start + c0,
                            char_end=rec.char_start + c1,
                            token_estimate=estimate_tokens(m_bytes),
                            chunk_sha256=chunk_hex,
                            span_sha256=hashlib.sha256(m_bytes).hexdigest(),
                        )
                        snip = chunk_text[c0 : min(len(chunk_text), c0 + snip_c)].strip()
                        entries.append(
                            SectionScanEntry(
                                doc_id=self.doc_id,
                                chunk_id=cid,
                                heading=heading_txt,
                                match_count=match_cnt,
                                bookmark=bm,
                                snippet=snip,
                            )
                        )

        return SectionScanResult(
            doc_id=self.doc_id,
            source_sha256=self.source_sha256,
            chunks_scanned=scanned,
            chunks_verified=scanned,
            total_sections=total_sections,
            entries=tuple(entries),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def build_structural_toc(
        self,
        *,
        max_tokens: int = 1024,
        heading_density_threshold: float = 0.30,
        fallback_stride: int = 8,
    ) -> StructuralToc:
        """Build an optional zero-neural structural TOC directly from SHA-256-verified chunks."""
        self._ensure_open()
        verified_rows = list(self._iter_all_verified_chunks())
        self._verify_and_join_lossless_full_text(verified_rows, op_name="build_structural_toc")
        verified_texts = [txt for _, txt, _, _ in verified_rows]
        return build_structural_toc(
            verified_texts,
            doc_id=self.doc_id,
            source_sha256=self.source_sha256,
            records=self.records,
            max_tokens=max_tokens,
            heading_density_threshold=heading_density_threshold,
            fallback_stride=fallback_stride,
        )

    def compare_serialized_size(self) -> ManifestSizeComparison:
        """Compare on-disk bookmark manifest and bundle sizes against direct offset tables."""
        self._ensure_open()

        def _fsize(name: str) -> int:
            p = self.bundle_dir / name
            return int(p.stat().st_size) if p.is_file() else 0

        manifest_json_bytes = _fsize("manifest.json")
        spans_bin_bytes = _fsize("spans.bin")
        digests_bin_bytes = _fsize("digests.bin")
        manifest_total = manifest_json_bytes + spans_bin_bytes + digests_bin_bytes
        fstx_bytes = _fsize("text.fstx")
        vpack_bytes = (_fsize("vectors.vpack") + _fsize("vectors.rerank.f16")) if self.has_vpack else 0
        bm25_bytes = _fsize("terms.fsbm") if self._bm25_wire is not None else 0
        total_bundle = manifest_total + fstx_bytes + vpack_bytes + bm25_bytes

        direct_u64 = (self.num_chunks + 1) * 8
        direct_span_digest = self.num_chunks * (_SPAN_RECORD_STRUCT.size + 32)
        per_chunk = (manifest_total / float(self.num_chunks)) if self.num_chunks > 0 else float(manifest_total)
        ratio_vs_offsets = manifest_total / float(max(1, direct_u64))
        fstx_ratio = self.raw_utf8_bytes / float(max(1, fstx_bytes))

        return ManifestSizeComparison(
            num_chunks=self.num_chunks,
            raw_utf8_bytes=self.raw_utf8_bytes,
            direct_u64_offsets_bytes=direct_u64,
            direct_span_digest_table_bytes=direct_span_digest,
            manifest_json_bytes=manifest_json_bytes,
            spans_bin_bytes=spans_bin_bytes,
            digests_bin_bytes=digests_bin_bytes,
            manifest_total_bytes=manifest_total,
            fstx_bytes=fstx_bytes,
            vpack_bytes=vpack_bytes,
            bm25_bytes=bm25_bytes,
            total_bundle_bytes=total_bundle,
            manifest_bytes_per_chunk=round(per_chunk, 2),
            manifest_vs_direct_offsets_ratio=round(ratio_vs_offsets, 3),
            fstx_compression_ratio=round(fstx_ratio, 3),
        )


__all__ = [
    "BOOKMARK_MANIFEST_MAGIC",
    "BOOKMARK_MANIFEST_SCHEMA_VERSION",
    "DEFAULT_HYBRID_THEORETICAL_MINS",
    "DEFAULT_HYBRID_WEIGHTS",
    "DEFAULT_VPACK_CODEC",
    "BookmarkBudgetError",
    "BookmarkIntegrityError",
    "BookmarkSpanError",
    "ChunkSpanRecord",
    "ContextBookmarkError",
    "ContextBookmarkIndex",
    "FullDocScanResult",
    "ManifestSizeComparison",
    "ScanMatch",
    "SectionScanEntry",
    "SectionScanResult",
    "SourceSpanBookmark",
    "StructuralToc",
    "StructuralTocEntry",
    "VerifiedSpan",
    "build_structural_toc",
    "chunk_document_exact",
    "estimate_tokens",
    "sanitize_vectors_unit_norm",
]
