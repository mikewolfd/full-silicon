"""Exact source-span recovery from compact context bookmarks (`fs-3n29`).

A :class:`ContextMap` records, for every source document, its id, character and UTF-8 byte lengths
and a 16-byte BLAKE2b digest, and for every sub-chunk row its character and byte span plus an 8-byte
BLAKE2b digest of the span's UTF-8 bytes. Rows follow :func:`subchunk_char_spans`, the same chunker
behind :func:`fast_search.hybrid.split_subchunk_spans`, so row ``w`` of a contextual sub-chunk index
maps to bookmark ``w``.

A bookmark handle ``"w{row}~{tag}"`` carries a 64-bit BLAKE2b tag over the document id, the document
digest, the row number, its spans and its span digest, so a handle from another map fails closed even
when the span text is identical (another document id, or another version of the document).
:meth:`ContextMap.resolve` fails closed with :class:`StaleContextError` when the handle's tag, the
source length, the span's UTF-8 byte offsets in the supplied source, the span digest or (by default)
the whole-document digest disagree with the map. Serialized maps carry their own digest and an
optional byte budget (:class:`ContextBudgetError`). NumPy + stdlib only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import hashlib
import mmap
import re
import struct
from typing import Any, Literal

import numpy as np

_MAGIC = b"FSCM0001"
_HEADER = struct.Struct("<8sQQQ16s")  # magic, num_docs, num_rows, id_bytes, body digest
_HANDLE_RE = re.compile(r"^w(\d+)~([0-9a-f]{16})$")
_TAG_ROW = struct.Struct("<Q4IQ")  # row, char start/end, byte start/end, span digest
_PAIR_U64 = struct.Struct("<QQ")

VerifyMode = Literal["document", "span", "byte_span"]
TextSource = Sequence[str] | Callable[[int], str]


class StaleContextError(ValueError):
    """A bookmark no longer matches its source text or map."""


class ContextBudgetError(ValueError):
    """A context map exceeds its serialized byte budget."""


def _iter_subchunk_char_spans(text: str, sub_chunk_chars: int = 256) -> Iterator[tuple[int, int]]:
    width = max(32, int(sub_chunk_chars))
    n = len(text)
    if n == 0:
        yield (0, 0)
        return
    emitted = False
    pos = 0
    while pos < n:
        end = min(n, pos + width)
        if end < n:
            floor_snap = pos + int(width * 0.85)
            snap = max(text.rfind(" ", floor_snap, end), text.rfind("\n", floor_snap, end))
            if snap > pos:
                end = snap + 1
        if text[pos:end].strip():
            emitted = True
            yield (pos, end)
        if end >= n:
            break
        pos = end
    if not emitted:
        yield (0, n)


def subchunk_char_spans(text: str, sub_chunk_chars: int = 256) -> list[tuple[int, int]]:
    """Whitespace-snapped ``[start, end)`` character spans; whitespace-only pieces are dropped.

    An empty text yields ``[(0, 0)]`` and a text whose pieces are all whitespace yields one full span,
    so every document owns at least one row.
    """
    return list(_iter_subchunk_char_spans(text, sub_chunk_chars))


def _body_size(num_docs: int, num_rows: int, id_bytes: int) -> int:
    # Per doc: char length, byte length, 16-byte digest, row offset, id offset (+1 sentinel each
    # for the two offset tables). Per row: four u32 span bounds and an 8-byte digest.
    return num_docs * (8 + 8 + 16 + 8 + 8) + 16 + num_rows * 24 + id_bytes


def _digest(data: bytes, size: int) -> bytes:
    return hashlib.blake2b(data, digest_size=size).digest()


def read_text(source: TextSource, i: int) -> str | None:
    """Text ``i`` from a sequence (list, ``MmapTextStore``) or a callable (``SeekableTextStore.get_doc``)."""
    raw = source(i) if callable(source) and not isinstance(source, Sequence) else source[i]
    return None if raw is None else str(raw)


def _text_at(source: TextSource, i: int) -> str:
    text = read_text(source, i)
    if text is None:
        raise StaleContextError(f"source has no text for document {i}")
    return text


def _mmap_doc_bounds(source: Any, doc: int) -> tuple[mmap.mmap, int, int] | None:
    """Return ``(mm, abs_data_start, doc_byte_len)`` for an exact ``MmapTextStore``, else ``None``."""
    cls = type(source)
    if cls.__name__ != "MmapTextStore" or cls.__module__ != "fast_search.hybrid":
        return None
    mm: mmap.mmap | None = getattr(source, "_mm", None)
    if mm is None:
        raise ValueError("I/O operation on closed MmapTextStore")
    n_docs = int(source._num_docs)
    if doc < 0 or doc >= n_docs:
        raise IndexError(f"MmapTextStore index {doc} out of range for {n_docs} documents")
    start, end = _PAIR_U64.unpack_from(mm, int(source._offsets_offset) + (doc << 3))
    data_bytes = int(source._data_bytes)
    if end < start or end > data_bytes:
        raise ValueError(
            f"Corrupt MmapTextStore offsets for doc {doc}: [{start}, {end}) "
            f"outside [0, {data_bytes}]"
        )
    return mm, int(source._data_offset) + start, end - start


@dataclass(frozen=True)
class ResolvedSpan:
    """A verified bookmark: ``text == source[doc_idx][char_start:char_end]`` and its UTF-8 bytes sit at ``[byte_start, byte_end)``."""

    handle: str
    row: int
    doc_idx: int
    doc_id: str
    chunk_idx: int
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    text: str


class ContextMap:
    """Bounded bookmark table over a document collection (see the module docstring)."""

    def __init__(
        self,
        *,
        doc_ids: Sequence[str],
        doc_chars: np.ndarray,
        doc_bytes: np.ndarray,
        doc_digest: np.ndarray,
        row_offsets: np.ndarray,
        spans: np.ndarray,
        row_digest: np.ndarray,
    ) -> None:
        n_docs = len(doc_ids)
        self.doc_ids: tuple[str, ...] = tuple(str(d) for d in doc_ids)
        self.doc_chars = np.ascontiguousarray(doc_chars, dtype="<u8")
        self.doc_bytes = np.ascontiguousarray(doc_bytes, dtype="<u8")
        self.doc_digest = np.ascontiguousarray(doc_digest, dtype=np.uint8).reshape(n_docs, 16)
        self.row_offsets = np.ascontiguousarray(row_offsets, dtype="<u8")
        self.spans = np.ascontiguousarray(spans, dtype="<u4").reshape(-1, 4)
        self.row_digest = np.ascontiguousarray(row_digest, dtype="<u8")
        n_rows = int(self.spans.shape[0])
        if (
            self.doc_chars.shape != (n_docs,)
            or self.doc_bytes.shape != (n_docs,)
            or self.row_offsets.shape != (n_docs + 1,)
            or self.row_digest.shape != (n_rows,)
            or int(self.row_offsets[0]) != 0
            or int(self.row_offsets[-1]) != n_rows
            or bool(np.any(np.diff(self.row_offsets.astype(np.int64)) < 0))
        ):
            raise ValueError("inconsistent ContextMap arrays")
        self._row_doc = np.repeat(
            np.arange(n_docs, dtype=np.int64), np.diff(self.row_offsets.astype(np.int64))
        )

    # -- construction -----------------------------------------------------------------

    @classmethod
    def build(
        cls,
        texts: TextSource,
        *,
        num_docs: int | None = None,
        doc_ids: Sequence[str] | None = None,
        sub_chunk_chars: int = 256,
        max_map_bytes: int | None = None,
    ) -> ContextMap:
        """Chunk and digest every document; raise :class:`ContextBudgetError` past ``max_map_bytes``."""
        if num_docs is None:
            if not isinstance(texts, Sequence):
                raise ValueError("num_docs is required when texts is a callable")
            num_docs = len(texts)
        n = int(num_docs)
        if doc_ids is not None and len(doc_ids) != n:
            raise ValueError(f"doc_ids has {len(doc_ids)} entries, expected {n}")
        budget = None if max_map_bytes is None else int(max_map_bytes)
        if budget is not None:
            min_header_and_docs = _HEADER.size + _body_size(n, 0, 0)
            if min_header_and_docs > budget:
                raise ContextBudgetError(
                    f"context map needs at least {min_header_and_docs} bytes, over the {budget}-byte budget"
                )
        ids = [str(i) for i in range(n)] if doc_ids is None else [str(d) for d in doc_ids]
        id_bytes = sum(len(d.encode("utf-8")) for d in ids)
        base_size = _HEADER.size + _body_size(n, 0, id_bytes)
        max_rows: int | None = None
        if budget is not None:
            if base_size > budget:
                raise ContextBudgetError(
                    f"context map needs at least {base_size} bytes, over the {budget}-byte budget"
                )
            max_rows = (budget - base_size) // 24
        doc_chars = np.zeros(n, dtype="<u8")
        doc_bytes = np.zeros(n, dtype="<u8")
        doc_digest = np.zeros((n, 16), dtype=np.uint8)
        row_offsets = np.zeros(n + 1, dtype="<u8")
        spans: list[tuple[int, int, int, int]] = []
        row_digest: list[int] = []
        for i in range(n):
            text = _text_at(texts, i)
            raw = text.encode("utf-8")
            if len(raw) >= 1 << 32:
                raise ValueError(f"document {i} exceeds the 4 GiB span limit")
            doc_chars[i] = len(text)
            doc_bytes[i] = len(raw)
            doc_digest[i] = np.frombuffer(_digest(raw, 16), dtype=np.uint8)
            if text.isascii():
                for cs, ce in _iter_subchunk_char_spans(text, sub_chunk_chars):
                    piece = raw[cs:ce]
                    spans.append((cs, ce, cs, ce))
                    row_digest.append(int.from_bytes(_digest(piece, 8), "little"))
                    if max_rows is not None and len(spans) > max_rows:
                        needed = base_size + len(spans) * 24
                        raise ContextBudgetError(
                            f"context map needs at least {needed} bytes, over the {budget}-byte budget"
                        )
            else:
                byte_pos = 0
                char_pos = 0
                for cs, ce in _iter_subchunk_char_spans(text, sub_chunk_chars):
                    byte_pos += len(text[char_pos:cs].encode("utf-8"))
                    piece = text[cs:ce].encode("utf-8")
                    spans.append((cs, ce, byte_pos, byte_pos + len(piece)))
                    row_digest.append(int.from_bytes(_digest(piece, 8), "little"))
                    byte_pos += len(piece)
                    char_pos = ce
                    if max_rows is not None and len(spans) > max_rows:
                        needed = base_size + len(spans) * 24
                        raise ContextBudgetError(
                            f"context map needs at least {needed} bytes, over the {budget}-byte budget"
                        )
            row_offsets[i + 1] = len(spans)
        cmap = cls(
            doc_ids=ids,
            doc_chars=doc_chars,
            doc_bytes=doc_bytes,
            doc_digest=doc_digest,
            row_offsets=row_offsets,
            spans=np.asarray(spans, dtype="<u4").reshape(-1, 4),
            row_digest=np.asarray(row_digest, dtype="<u8"),
        )
        cmap._check_budget(max_map_bytes)
        return cmap

    def _check_budget(self, max_map_bytes: int | None) -> None:
        if max_map_bytes is not None and self.nbytes > int(max_map_bytes):
            raise ContextBudgetError(
                f"context map needs {self.nbytes} bytes, over the {int(max_map_bytes)}-byte budget"
            )

    # -- shape --------------------------------------------------------------------------

    @property
    def num_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def num_rows(self) -> int:
        return int(self.spans.shape[0])

    @property
    def nbytes(self) -> int:
        """Serialized size of :meth:`to_bytes`."""
        id_bytes = sum(len(d.encode("utf-8")) for d in self.doc_ids)
        return _HEADER.size + _body_size(self.num_docs, self.num_rows, id_bytes)

    def rows_for_doc(self, doc_idx: int) -> range:
        return range(int(self.row_offsets[doc_idx]), int(self.row_offsets[doc_idx + 1]))

    def _tag(self, row: int) -> int:
        """64-bit tag binding document id, document digest, row location, spans and span digest."""
        doc = int(self._row_doc[row])
        cs, ce, bs, be = (int(v) for v in self.spans[row])
        h = hashlib.blake2b(digest_size=8, person=b"fs-ctxmap-tag")
        h.update(self.doc_ids[doc].encode("utf-8"))
        h.update(b"\x00")
        h.update(self.doc_digest[doc].tobytes())
        h.update(_TAG_ROW.pack(row, cs, ce, bs, be, int(self.row_digest[row])))
        return int.from_bytes(h.digest(), "little")

    def handle(self, row: int) -> str:
        """Bookmark handle for ``row``: ``w{row}~{64-bit source-bound tag}``."""
        r = int(row)
        if r < 0 or r >= self.num_rows:
            raise IndexError(f"row {row} out of range for {self.num_rows} rows")
        return f"w{r}~{self._tag(r):016x}"

    # -- recovery -----------------------------------------------------------------------

    def resolve(self, handle: str, source: TextSource, *, verify: VerifyMode = "document") -> ResolvedSpan:
        """Recover and verify the exact source span named by ``handle``.

        * ``verify="document"`` hashes the whole source document against the map (zero-copy over
          ``MmapTextStore`` bytes when available), so an edit anywhere in it fails.
        * ``verify="span"`` checks the character length, proves the span's UTF-8 byte offsets
          (in ``O(1)`` via ``str.isascii()`` for ASCII strings, else ``O(prefix)`` UTF-8 encoding),
          and checks the span digest, rejecting shifted character or byte offsets.
        * ``verify="byte_span"`` checks ``doc_bytes`` and hashes the raw UTF-8 slice ``[bs:be]``
          directly in ``O(span)`` (zero whole-document decode on ``MmapTextStore`` for both ASCII
          and UTF-8 documents). It guarantees exact byte offsets and span text, but unlike
          ``"span"`` does not detect a same-byte-length multi-byte prefix edit (e.g. ``"aa" -> "é"``)
          that shifts ``char_start`` without changing ``doc_bytes`` or ``[bs:be]``.
        """
        if verify not in ("document", "span", "byte_span"):
            raise ValueError(f"verify must be 'document', 'span', or 'byte_span', got {verify!r}")
        m = _HANDLE_RE.match(str(handle))
        if m is None:
            raise ValueError(f"malformed context bookmark {handle!r}")
        row = int(m.group(1))
        if row >= self.num_rows:
            raise StaleContextError(f"bookmark {handle!r} names row {row} of {self.num_rows}")
        if self._tag(row) != int(m.group(2), 16):
            raise StaleContextError(f"bookmark {handle!r} was issued for a different document, version or map")
        digest = int(self.row_digest[row])
        doc = int(self._row_doc[row])
        cs, ce, bs, be = (int(v) for v in self.spans[row])
        if verify == "document":
            mm_bounds = _mmap_doc_bounds(source, doc)
            if mm_bounds is not None:
                mm, d0, doc_len_b = mm_bounds
                if doc_len_b != int(self.doc_bytes[doc]):
                    raise StaleContextError(f"document {self.doc_ids[doc]!r} digest changed")
                with memoryview(mm) as mv:
                    with mv[d0 : d0 + doc_len_b] as doc_mv:
                        actual_digest = hashlib.blake2b(doc_mv, digest_size=16).digest()
                if actual_digest != self.doc_digest[doc].tobytes():
                    raise StaleContextError(f"document {self.doc_ids[doc]!r} digest changed")
                if bs > be or be > doc_len_b:
                    raise StaleContextError(f"bookmark {handle!r} byte offsets moved in the source")
                piece_bytes = mm[d0 + bs : d0 + be]
                if len(piece_bytes) != be - bs or int.from_bytes(_digest(piece_bytes, 8), "little") != digest:
                    raise StaleContextError(f"bookmark {handle!r} span digest changed")
                try:
                    span_text = piece_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise StaleContextError(f"bookmark {handle!r} span is not valid UTF-8") from exc
            else:
                text = _text_at(source, doc)
                if len(text) != int(self.doc_chars[doc]):
                    raise StaleContextError(f"document {self.doc_ids[doc]!r} length changed")
                raw = text.encode("utf-8")
                if len(raw) != int(self.doc_bytes[doc]) or _digest(raw, 16) != self.doc_digest[doc].tobytes():
                    raise StaleContextError(f"document {self.doc_ids[doc]!r} digest changed")
                piece_bytes = raw[bs:be]
                if len(piece_bytes) != be - bs or int.from_bytes(_digest(piece_bytes, 8), "little") != digest:
                    raise StaleContextError(f"bookmark {handle!r} span digest changed")
                span_text = text[cs:ce]
        elif verify == "span":
            text = _text_at(source, doc)
            if len(text) != int(self.doc_chars[doc]):
                raise StaleContextError(f"document {self.doc_ids[doc]!r} length changed")
            if text.isascii():
                if cs != bs:
                    raise StaleContextError(f"bookmark {handle!r} byte offsets moved in the source")
                span_text = text[cs:ce]
                piece_bytes = span_text.encode("ascii")
            else:
                if len(text[:cs].encode("utf-8")) != bs:
                    raise StaleContextError(f"bookmark {handle!r} byte offsets moved in the source")
                span_text = text[cs:ce]
                piece_bytes = span_text.encode("utf-8")
            if len(piece_bytes) != be - bs or int.from_bytes(_digest(piece_bytes, 8), "little") != digest:
                raise StaleContextError(f"bookmark {handle!r} span digest changed")
        else:
            mm_bounds = _mmap_doc_bounds(source, doc)
            if mm_bounds is not None:
                mm, d0, doc_len_b = mm_bounds
                if doc_len_b != int(self.doc_bytes[doc]):
                    raise StaleContextError(f"document {self.doc_ids[doc]!r} byte length changed")
                if bs > be or be > doc_len_b:
                    raise StaleContextError(f"bookmark {handle!r} byte offsets moved in the source")
                piece_bytes = mm[d0 + bs : d0 + be]
                if len(piece_bytes) != be - bs or int.from_bytes(_digest(piece_bytes, 8), "little") != digest:
                    raise StaleContextError(f"bookmark {handle!r} span digest changed")
                try:
                    span_text = piece_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise StaleContextError(f"bookmark {handle!r} span is not valid UTF-8") from exc
            else:
                text = _text_at(source, doc)
                if text.isascii():
                    if len(text) != int(self.doc_bytes[doc]):
                        raise StaleContextError(f"document {self.doc_ids[doc]!r} byte length changed")
                    if bs > be or be > len(text):
                        raise StaleContextError(f"bookmark {handle!r} byte offsets moved in the source")
                    span_text = text[bs:be]
                    piece_bytes = span_text.encode("ascii")
                    if len(piece_bytes) != be - bs or int.from_bytes(_digest(piece_bytes, 8), "little") != digest:
                        raise StaleContextError(f"bookmark {handle!r} span digest changed")
                else:
                    raw = text.encode("utf-8")
                    if len(raw) != int(self.doc_bytes[doc]):
                        raise StaleContextError(f"document {self.doc_ids[doc]!r} byte length changed")
                    if bs > be or be > len(raw):
                        raise StaleContextError(f"bookmark {handle!r} byte offsets moved in the source")
                    piece_bytes = raw[bs:be]
                    if len(piece_bytes) != be - bs or int.from_bytes(_digest(piece_bytes, 8), "little") != digest:
                        raise StaleContextError(f"bookmark {handle!r} span digest changed")
                    try:
                        span_text = piece_bytes.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise StaleContextError(f"bookmark {handle!r} span is not valid UTF-8") from exc
        return ResolvedSpan(
            handle=str(handle),
            row=row,
            doc_idx=doc,
            doc_id=self.doc_ids[doc],
            chunk_idx=row - int(self.row_offsets[doc]),
            char_start=cs,
            char_end=ce,
            byte_start=bs,
            byte_end=be,
            text=span_text,
        )

    def resolve_many(
        self, handles: Sequence[str], source: TextSource, *, verify: VerifyMode = "document"
    ) -> list[ResolvedSpan]:
        return [self.resolve(h, source, verify=verify) for h in handles]

    # -- serialization ------------------------------------------------------------------

    def _body(self) -> bytes:
        ids = [d.encode("utf-8") for d in self.doc_ids]
        id_offsets = np.zeros(self.num_docs + 1, dtype="<u8")
        id_offsets[1:] = np.cumsum([len(b) for b in ids], dtype=np.uint64)
        return b"".join(
            (
                self.doc_chars.tobytes(),
                self.doc_bytes.tobytes(),
                self.doc_digest.tobytes(),
                self.row_offsets.tobytes(),
                id_offsets.tobytes(),
                self.spans.tobytes(),
                self.row_digest.tobytes(),
                b"".join(ids),
            )
        )

    def to_bytes(self) -> bytes:
        body = self._body()
        id_bytes = sum(len(d.encode("utf-8")) for d in self.doc_ids)
        header = _HEADER.pack(_MAGIC, self.num_docs, self.num_rows, id_bytes, _digest(body, 16))
        return header + body

    @classmethod
    def from_bytes(cls, data: bytes, *, max_map_bytes: int | None = None) -> ContextMap:
        """Parse :meth:`to_bytes` output, rejecting bad magic, sizes, digests or budget overruns."""
        buf = memoryview(data)
        if max_map_bytes is not None and len(buf) > int(max_map_bytes):
            raise ContextBudgetError(f"context map has {len(buf)} bytes, over {int(max_map_bytes)}")
        if len(buf) < _HEADER.size:
            raise ValueError("truncated context map header")
        magic, n_docs, n_rows, id_bytes, body_digest = _HEADER.unpack_from(buf, 0)
        if magic != _MAGIC:
            raise ValueError("not a context map (bad magic)")
        expected = _body_size(n_docs, n_rows, id_bytes)
        body = buf[_HEADER.size :]
        if len(body) != expected:
            raise ValueError(f"context map body has {len(body)} bytes, expected {expected}")
        if _digest(body.tobytes(), 16) != body_digest:
            raise StaleContextError("context map digest mismatch")
        off = 0

        def take(count: int, dtype: str) -> np.ndarray:
            nonlocal off
            arr = np.frombuffer(body, dtype=dtype, count=count, offset=off)
            off += arr.nbytes
            return arr

        doc_chars = take(n_docs, "<u8")
        doc_bytes = take(n_docs, "<u8")
        doc_digest = take(n_docs * 16, np.uint8)
        row_offsets = take(n_docs + 1, "<u8")
        id_offsets = take(n_docs + 1, "<u8").astype(np.int64)
        spans = take(n_rows * 4, "<u4")
        row_digest = take(n_rows, "<u8")
        if id_offsets[0] != 0 or id_offsets[-1] != id_bytes or bool(np.any(np.diff(id_offsets) < 0)):
            raise ValueError("corrupt context map id table")
        raw_ids = body[off : off + id_bytes].tobytes()
        ids = [raw_ids[id_offsets[i] : id_offsets[i + 1]].decode("utf-8") for i in range(n_docs)]
        return cls(
            doc_ids=ids,
            doc_chars=doc_chars,
            doc_bytes=doc_bytes,
            doc_digest=doc_digest,
            row_offsets=row_offsets,
            spans=spans,
            row_digest=row_digest,
        )


__all__ = [
    "ContextBudgetError",
    "ContextMap",
    "ResolvedSpan",
    "StaleContextError",
    "subchunk_char_spans",
]
