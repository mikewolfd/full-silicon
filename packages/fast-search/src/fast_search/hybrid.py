"""Pure-NumPy BM25 lexical index, Reciprocal Rank Fusion (RRF), and hybrid retrieval + Laya reranking."""

from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence, Sized
from dataclasses import dataclass
import heapq
import inspect
import math
import mmap
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
import threading
from typing import Any, Literal, TypeVar

import numpy as np

from fast_search.backends.bm25_cpp import (
    build_bm25_maxscore_blocks,
    get_bm25_maxscore_lib,
)
from fast_search.backends.cpu import (
    CpuBackendMode,
    get_cpu_bm25_lib,
    resolve_cpu_backend,
)
from fast_search._math import truncate_and_normalize
from .rerank import LayaRerankFusion
from fast_search.index import (
    VALID_WINDOW_AGGS,
    CompactRetrievalIndex,
    IndexMode,
    WindowAgg,
    _fn_accepts_kwarg,
    _resolve_allow_filter,
    pack_allow_bitset,
    score_document_windows,
    validate_vector_space,
)

RetrievalMode = Literal[
    "auto",
    "dense",
    "bm25",
    "hybrid",
    "dense_rerank",
    "hybrid_rerank",
    "maxsim",
    "margin_maxsim",
    "maxsim_rerank",
    "margin_maxsim_rerank",
]
VALID_RETRIEVAL_MODES: frozenset[str] = frozenset(
    {
        "auto",
        "dense",
        "bm25",
        "hybrid",
        "dense_rerank",
        "hybrid_rerank",
        "maxsim",
        "margin_maxsim",
        "maxsim_rerank",
        "margin_maxsim_rerank",
    }
)
FusionMode = Literal["rrf", "tmm_cc"]
VALID_FUSION_MODES: frozenset[str] = frozenset({"rrf", "tmm_cc"})
GenRMMode = Literal["pointwise", "choice"]
VALID_GENRM_MODES: frozenset[str] = frozenset({"pointwise", "choice"})

# High-frequency function words only; deliberately retains negation and modal terms
# ("no", "not", "without", "unless", "shall", "must") that govern legal/argument polarity.
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "you",
        "your",
        "yours",
    }
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_DocKey = TypeVar("_DocKey")


def tokenize_lexical(
    text: str,
    *,
    lowercase: bool = True,
    stopwords: frozenset[str] | None = None,
    min_token_len: int = 1,
) -> list[str]:
    """Tokenize text into alphanumeric terms for BM25 lexical matching."""
    raw = str(text or "")
    if not raw:
        return []
    prepared = raw.lower() if lowercase else raw
    tokens = _TOKEN_RE.findall(prepared)
    if stopwords is None and min_token_len <= 1:
        return tokens
    eff_min = max(1, int(min_token_len))
    if stopwords is None:
        return [tok for tok in tokens if len(tok) >= eff_min]
    return [tok for tok in tokens if len(tok) >= eff_min and tok not in stopwords]


def _validate_finite_nonneg(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _validate_positive_int(value: Any, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _normalize_doc_key(raw: Any) -> Any:
    if isinstance(raw, np.integer) and not isinstance(raw, (bool, np.bool_)):
        return int(raw)
    if isinstance(raw, np.str_):
        return str(raw)
    return raw


_BM25_AGG_MODE_TO_ID: dict[str, int] = {
    "maxsim": 0,
    "hybrid": 1,
    "top2_mean": 2,
    "mean": 3,
}

_MMAP_TEXT_MAGIC: bytes = b"FSTXT001"
_MMAP_TEXT_VERSION: int = 1
_MMAP_TEXT_HEADER_STRUCT = struct.Struct("<8sIIQQQQ16s")
_MMAP_TEXT_U64_STRUCT = struct.Struct("<Q")
_MMAP_TEXT_PAIR_U64_STRUCT = struct.Struct("<QQ")
_MMAP_TEXT_ALIGN: int = 64


def _align64(offset: int) -> int:
    return (offset + (_MMAP_TEXT_ALIGN - 1)) & ~(_MMAP_TEXT_ALIGN - 1)


class MmapTextStore(Sequence[str]):
    """Zero-dependency, 64-byte-aligned memory-mapped UTF-8 document text store.

    Stores concatenated UTF-8 text payloads and a ``uint64[N + 1]`` byte-offset
    table in a single binary file so retrieval pipelines can lazily hydrate only
    the top-``k`` winners in O(1) without holding all ``N`` Python strings in RAM.

    Binary layout (little-endian, 64-byte aligned):
      - ``[0..64)``: fixed 64-byte header (magic ``FSTXT001``, version ``1``,
        flags ``0``, ``num_docs``, ``offsets_offset``, ``data_offset``,
        ``data_bytes``, 16 zero bytes)
      - ``[data_offset .. data_offset + data_bytes)``: concatenated UTF-8 bytes
      - ``[offsets_offset .. offsets_offset + (num_docs + 1) * 8)``: ``uint64``
        byte offsets relative to ``data_offset``
    """

    def __init__(
        self,
        *,
        path: Path,
        fd: int,
        mm: mmap.mmap,
        num_docs: int,
        offsets_offset: int,
        data_offset: int,
        data_bytes: int,
    ) -> None:
        self._path: Path = path
        self._fd: int | None = fd
        self._mm: mmap.mmap | None = mm
        self._num_docs: int = num_docs
        self._offsets_offset: int = offsets_offset
        self._data_offset: int = data_offset
        self._data_bytes: int = data_bytes

    @classmethod
    def write(cls, path: str | Path, texts: Iterable[str]) -> Path:
        """Stream ``texts`` into a 64-byte-aligned binary file atomically."""
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError(
                f"MmapTextStore.write expects an iterable of strings, got {type(texts).__name__}"
            )
        raw_path = Path(path).expanduser()
        if raw_path.is_symlink():
            raise ValueError(f"MmapTextStore path must not be a symlink: {path}")
        if raw_path.exists() and raw_path.is_dir():
            raise ValueError(f"MmapTextStore path is a directory: {path}")
        raw_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".tmp_mmap_text_",
                suffix=".bin",
                dir=str(raw_path.parent),
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                data_offset = _MMAP_TEXT_HEADER_STRUCT.size  # 64 bytes
                fh.write(b"\x00" * data_offset)

                offsets = array("Q", [0])
                cur_off = 0
                for raw_text in texts:
                    encoded = str(raw_text).encode("utf-8")
                    if encoded:
                        fh.write(encoded)
                        cur_off += len(encoded)
                    offsets.append(cur_off)

                num_docs = len(offsets) - 1
                data_bytes = cur_off
                data_end = data_offset + data_bytes
                offsets_offset = _align64(data_end)
                if offsets_offset > data_end:
                    fh.write(b"\x00" * (offsets_offset - data_end))

                if sys.byteorder != "little":
                    offsets.byteswap()
                fh.write(offsets.tobytes())

                file_end = offsets_offset + (num_docs + 1) * 8
                aligned_end = _align64(file_end)
                if aligned_end > file_end:
                    fh.write(b"\x00" * (aligned_end - file_end))

                fh.seek(0)
                fh.write(
                    _MMAP_TEXT_HEADER_STRUCT.pack(
                        _MMAP_TEXT_MAGIC,
                        _MMAP_TEXT_VERSION,
                        0,
                        num_docs,
                        offsets_offset,
                        data_offset,
                        data_bytes,
                        b"\x00" * 16,
                    )
                )
                fh.flush()
            if raw_path.is_symlink():
                raise ValueError(f"MmapTextStore path must not be a symlink: {path}")
            os.replace(tmp_path, raw_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return raw_path

    @classmethod
    def open(cls, path: str | Path) -> MmapTextStore:
        """Open a binary text store with symlink rejection and strict bounds checks."""
        raw_path = Path(path).expanduser()
        if raw_path.is_symlink():
            raise ValueError(f"MmapTextStore path must not be a symlink: {path}")

        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(raw_path), open_flags)
        except OSError as exc:
            if getattr(exc, "errno", None) == getattr(os, "ELOOP", 62):
                raise ValueError(
                    f"MmapTextStore path must not be a symlink: {path}"
                ) from exc
            raise

        mm: mmap.mmap | None = None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"MmapTextStore path is not a regular file: {path}")
            file_size = int(st.st_size)
            if file_size < _MMAP_TEXT_HEADER_STRUCT.size:
                raise ValueError(
                    f"MmapTextStore file is truncated ({file_size} bytes): {path}"
                )

            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            madv_random = getattr(mmap, "MADV_RANDOM", None)
            madvise_fn = getattr(mm, "madvise", None)
            if madv_random is not None and callable(madvise_fn):
                try:
                    madvise_fn(madv_random)
                except (OSError, ValueError):
                    pass

            mm_len = len(mm)
            (
                magic,
                version,
                flags,
                num_docs,
                offsets_offset,
                data_offset,
                data_bytes,
                reserved,
            ) = _MMAP_TEXT_HEADER_STRUCT.unpack_from(mm, 0)

            if magic != _MMAP_TEXT_MAGIC:
                raise ValueError(f"Invalid MmapTextStore magic header in {path}")
            if version != _MMAP_TEXT_VERSION:
                raise ValueError(
                    f"Unsupported MmapTextStore version {version} (expected {_MMAP_TEXT_VERSION})"
                )
            if flags != 0 or reserved != b"\x00" * 16:
                raise ValueError(
                    f"Invalid MmapTextStore header flags/reserved bytes in {path}"
                )
            if (
                offsets_offset < _MMAP_TEXT_HEADER_STRUCT.size
                or (offsets_offset % _MMAP_TEXT_ALIGN) != 0
            ):
                raise ValueError(
                    f"MmapTextStore offsets_offset ({offsets_offset}) must be >= 64 and 64-byte aligned"
                )
            if (
                data_offset < _MMAP_TEXT_HEADER_STRUCT.size
                or (data_offset % _MMAP_TEXT_ALIGN) != 0
            ):
                raise ValueError(
                    f"MmapTextStore data_offset ({data_offset}) must be >= 64 and 64-byte aligned"
                )

            offsets_bytes = (num_docs + 1) * 8
            if data_offset + data_bytes > mm_len:
                raise ValueError(
                    f"MmapTextStore payload range [{data_offset}, {data_offset + data_bytes}) "
                    f"exceeds file size {mm_len}"
                )
            if offsets_offset + offsets_bytes > mm_len:
                raise ValueError(
                    f"MmapTextStore offset table [{offsets_offset}, {offsets_offset + offsets_bytes}) "
                    f"exceeds file size {mm_len}"
                )
            if not (
                (data_offset + data_bytes <= offsets_offset)
                or (offsets_offset + offsets_bytes <= data_offset)
            ):
                raise ValueError(
                    "MmapTextStore payload and offset table sections overlap"
                )

            first_off = _MMAP_TEXT_U64_STRUCT.unpack_from(mm, offsets_offset)[0]
            last_off = _MMAP_TEXT_U64_STRUCT.unpack_from(
                mm, offsets_offset + num_docs * 8
            )[0]
            if first_off != 0 or last_off != data_bytes:
                raise ValueError(
                    f"Corrupt MmapTextStore offset sentinels (first={first_off}, last={last_off}, "
                    f"expected 0..{data_bytes})"
                )

            return cls(
                path=raw_path,
                fd=fd,
                mm=mm,
                num_docs=int(num_docs),
                offsets_offset=int(offsets_offset),
                data_offset=int(data_offset),
                data_bytes=int(data_bytes),
            )
        except Exception:
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    @property
    def path(self) -> Path:
        return self._path

    @property
    def closed(self) -> bool:
        return self._mm is None

    def __len__(self) -> int:
        return self._num_docs

    def __getitem__(self, idx: int | slice) -> Any:
        mm = self._mm
        if mm is None:
            raise ValueError("I/O operation on closed MmapTextStore")
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._num_docs))]
        if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)):
            raise TypeError(
                f"MmapTextStore indices must be integers or slices, got {type(idx).__name__}"
            )
        i = int(idx)
        if i < 0:
            i += self._num_docs
        if i < 0 or i >= self._num_docs:
            raise IndexError(
                f"MmapTextStore index {idx} out of range for {self._num_docs} documents"
            )
        start, end = _MMAP_TEXT_PAIR_U64_STRUCT.unpack_from(
            mm, self._offsets_offset + (i << 3)
        )
        if end < start or end > self._data_bytes:
            raise ValueError(
                f"Corrupt MmapTextStore offsets for doc {i}: [{start}, {end}) "
                f"outside [0, {self._data_bytes}]"
            )
        if start == end:
            return ""
        return mm[self._data_offset + start : self._data_offset + end].decode("utf-8")

    def close(self) -> None:
        """Close the underlying mmap and file descriptor (idempotent)."""
        mm = self._mm
        fd = self._fd
        self._mm = None
        self._fd = None
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> MmapTextStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return f"MmapTextStore(path={str(self._path)!r}, num_docs={self._num_docs}, state={state!r})"


class _DefaultDocIds(Sequence[str]):
    """Zero-RAM lazy default ``doc_ids`` sequence yielding ``str(i)`` on demand."""

    __slots__ = ("_num_docs",)

    def __init__(self, num_docs: int) -> None:
        self._num_docs = int(num_docs)

    def __len__(self) -> int:
        return self._num_docs

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            return tuple(str(i) for i in range(*idx.indices(self._num_docs)))
        if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)):
            raise TypeError(
                f"doc_ids indices must be integers or slices, got {type(idx).__name__}"
            )
        i = int(idx)
        if i < 0:
            i += self._num_docs
        if i < 0 or i >= self._num_docs:
            raise IndexError(
                f"doc_ids index {idx} out of range for {self._num_docs} documents"
            )
        return str(i)


def _resolve_bm25_allow_bitset(
    *,
    allow_bitset: np.ndarray | None,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
    allow_mask: np.ndarray | None,
    num_docs: int,
) -> np.ndarray | None:
    n_spec = sum(x is not None for x in (allow_bitset, allow_ids, allow_mask))
    if n_spec > 1:
        raise ValueError(
            "Specify at most one of allow_bitset, allow_ids, or allow_mask"
        )
    if allow_ids is not None or allow_mask is not None:
        words, _ = _resolve_allow_filter(allow_ids, allow_mask, num_docs)
        return words
    if allow_bitset is None:
        return None
    arr = np.asarray(allow_bitset)
    if arr.ndim != 1 or arr.dtype != np.uint64:
        raise ValueError(
            f"allow_bitset must be a 1D uint64 array, got shape={arr.shape}, dtype={arr.dtype}"
        )
    return np.ascontiguousarray(arr, dtype=np.uint64)


def _unpack_bm25_allow_bitset(bitset: np.ndarray, num_docs: int) -> np.ndarray:
    if num_docs <= 0 or bitset.size == 0:
        return np.zeros((max(0, num_docs),), dtype=np.bool_)
    needed_words = (num_docs + 63) // 64
    take_words = min(int(bitset.size), needed_words)
    raw_bytes = np.ascontiguousarray(bitset[:take_words], dtype="<u8").view(np.uint8)
    bits = np.unpackbits(raw_bytes, bitorder="little")
    if bits.size >= num_docs:
        return bits[:num_docs].astype(np.bool_, copy=False)
    mask = np.zeros((num_docs,), dtype=np.bool_)
    mask[: bits.size] = bits.astype(np.bool_, copy=False)
    return mask


class BM25Index:
    """Fast CSR-packed Okapi/Lucene BM25 lexical index with C++ sparse/Block-Max WAND and multi-window kernels."""

    def __init__(
        self,
        documents: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        agg: WindowAgg = "maxsim",
        hybrid_alpha: float = 0.7,
        tokenizer: Callable[[str], Sequence[str]] | None = None,
        lowercase: bool = True,
        stopwords: Iterable[str] | None = None,
        min_token_len: int = 1,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> None:
        eff_k1 = _validate_finite_nonneg(k1, "k1")
        eff_b = _validate_finite_nonneg(b, "b")
        if eff_b > 1.0:
            raise ValueError(f"b must be in [0.0, 1.0], got {b!r}")
        if agg not in VALID_WINDOW_AGGS:
            raise ValueError(
                f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {agg!r}"
            )
        eff_alpha = float(hybrid_alpha)
        if not math.isfinite(eff_alpha):
            raise ValueError(f"hybrid_alpha must be finite, got {hybrid_alpha!r}")
        eff_min_len = _validate_positive_int(min_token_len, "min_token_len")

        self.k1: float = eff_k1
        self.b: float = eff_b
        self.default_agg: WindowAgg = agg
        self.default_hybrid_alpha: float = eff_alpha
        self.lowercase: bool = bool(lowercase)
        self.min_token_len: int = eff_min_len
        self.stopwords: frozenset[str] | None = (
            frozenset((str(w).lower() if self.lowercase else str(w)) for w in stopwords)
            if stopwords is not None
            else None
        )
        self._custom_tokenizer = tokenizer
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.max_threads: int = int(max_threads)
        self.resolved_cpu_backend: str = resolve_cpu_backend(cpu_backend)
        self._block_size: int = 128
        self._window_to_doc: np.ndarray | None = None
        self._term_blk_offsets: np.ndarray | None = None
        self._blk_max_doc: np.ndarray | None = None
        self._blk_max_score: np.ndarray | None = None
        self._term_max_score: np.ndarray | None = None

        n_windows = len(documents)
        self.num_windows: int = n_windows

        if doc_offsets is not None:
            off_arr = np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if (
                off_arr.ndim != 1
                or off_arr.size < 1
                or int(off_arr[0]) != 0
                or int(off_arr[-1]) != n_windows
                or bool(np.any(np.diff(off_arr) < 0))
            ):
                raise ValueError(
                    f"doc_offsets must be 1D, non-decreasing, start at 0, and end at num_windows={n_windows}"
                )
            self.doc_offsets: np.ndarray | None = off_arr
            self._window_to_doc = np.ascontiguousarray(
                np.repeat(
                    np.arange(off_arr.size - 1, dtype=np.int32), np.diff(off_arr)
                ),
                dtype=np.int32,
            )
            self.num_docs: int = int(off_arr.size) - 1
        else:
            self.doc_offsets = None
            self.num_docs = n_windows

        doc_lengths = np.zeros((n_windows,), dtype=np.int32)
        term_to_id: dict[str, int] = {}
        postings_doc: list[list[int]] = []
        postings_tf: list[list[int]] = []

        for win_idx, text in enumerate(documents):
            tokens = self.tokenize(text)
            doc_lengths[win_idx] = len(tokens)
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                tid = term_to_id.get(term)
                if tid is None:
                    tid = len(term_to_id)
                    term_to_id[term] = tid
                    postings_doc.append([win_idx])
                    postings_tf.append([tf])
                else:
                    postings_doc[tid].append(win_idx)
                    postings_tf[tid].append(tf)

        self.doc_lengths: np.ndarray = doc_lengths
        self.avgdl: float = float(doc_lengths.mean()) if n_windows > 0 else 0.0
        self.vocab_size: int = len(term_to_id)
        self._term_to_id: dict[str, int] = term_to_id

        if self.vocab_size == 0 or n_windows == 0:
            self._term_offsets = np.zeros((self.vocab_size + 1,), dtype=np.int64)
            self._posting_doc_ids = np.empty((0,), dtype=np.int32)
            self._posting_scores = np.empty((0,), dtype=np.float32)
            self.idf = np.empty((0,), dtype=np.float32)
            return

        dfs = np.empty((self.vocab_size,), dtype=np.int32)
        term_offsets = np.zeros((self.vocab_size + 1,), dtype=np.int64)
        for tid in range(self.vocab_size):
            df = len(postings_doc[tid])
            dfs[tid] = df
            term_offsets[tid + 1] = term_offsets[tid] + df

        nnz = int(term_offsets[-1])
        flat_docs = np.empty((nnz,), dtype=np.int32)
        flat_tfs = np.empty((nnz,), dtype=np.float32)
        for tid in range(self.vocab_size):
            s0 = int(term_offsets[tid])
            s1 = int(term_offsets[tid + 1])
            flat_docs[s0:s1] = postings_doc[tid]
            flat_tfs[s0:s1] = postings_tf[tid]

        # Lucene BM25 non-negative IDF: log(1 + (N - df + 0.5) / (df + 0.5)).
        dfs_f64 = dfs.astype(np.float64)
        idf = np.log1p((float(n_windows) - dfs_f64 + 0.5) / (dfs_f64 + 0.5)).astype(
            np.float32
        )

        if self.avgdl > 0.0:
            dl_norm = (
                np.float32(1.0 - eff_b)
                + np.float32(eff_b)
                * (doc_lengths.astype(np.float32) / np.float32(self.avgdl))
            ).astype(np.float32)
        else:
            dl_norm = np.ones((n_windows,), dtype=np.float32)

        denom = flat_tfs + np.float32(eff_k1) * dl_norm[flat_docs]
        tf_norm = np.where(
            denom > np.float32(0.0),
            (flat_tfs * np.float32(eff_k1 + 1.0)) / denom,
            np.float32(0.0),
        ).astype(np.float32)
        term_ids_per_posting = np.repeat(
            np.arange(self.vocab_size, dtype=np.int32), dfs
        )

        self._term_offsets = np.ascontiguousarray(term_offsets, dtype=np.int64)
        self._posting_doc_ids = np.ascontiguousarray(flat_docs, dtype=np.int32)
        self._posting_scores = np.ascontiguousarray(
            (idf[term_ids_per_posting] * tf_norm).astype(np.float32),
            dtype=np.float32,
        )
        self.idf = idf

        if self.vocab_size > 0 and n_windows > 0:
            eff_be, ms_lib = get_bm25_maxscore_lib(cpu_backend=self.cpu_backend)
            if ms_lib is not None:
                self.resolved_cpu_backend = eff_be
                (
                    self._term_blk_offsets,
                    self._blk_max_doc,
                    self._blk_max_score,
                    self._term_max_score,
                ) = build_bm25_maxscore_blocks(
                    ms_lib,
                    self._term_offsets,
                    self._posting_doc_ids,
                    self._posting_scores,
                    block_size=self._block_size,
                )
            elif self.cpu_backend != "numpy":
                eff_be, legacy_lib = get_cpu_bm25_lib(cpu_backend=self.cpu_backend)
                self.resolved_cpu_backend = eff_be
                if legacy_lib is not None and self.doc_offsets is None:
                    n_blocks = int(
                        np.sum(
                            (dfs.astype(np.int64) + self._block_size - 1)
                            // self._block_size
                        )
                    )
                    term_blk_offsets = np.empty((self.vocab_size + 1,), dtype=np.int64)
                    blk_max_doc = np.empty((max(1, n_blocks),), dtype=np.int32)
                    blk_max_score = np.empty((max(1, n_blocks),), dtype=np.float32)
                    term_max_score = np.empty((self.vocab_size,), dtype=np.float32)
                    legacy_lib.fast_cpu_bm25_build_blocks(
                        self._term_offsets.ctypes.data,
                        self._posting_doc_ids.ctypes.data,
                        self._posting_scores.ctypes.data,
                        int(self.vocab_size),
                        int(self._block_size),
                        term_blk_offsets.ctypes.data,
                        blk_max_doc.ctypes.data,
                        blk_max_score.ctypes.data,
                        term_max_score.ctypes.data,
                    )
                    self._term_blk_offsets = term_blk_offsets
                    self._blk_max_doc = blk_max_doc
                    self._blk_max_score = blk_max_score
                    self._term_max_score = term_max_score
            else:
                self.resolved_cpu_backend = eff_be

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a single string using the configured tokenizer and filters."""
        if self._custom_tokenizer is None:
            return tokenize_lexical(
                text,
                lowercase=self.lowercase,
                stopwords=self.stopwords,
                min_token_len=self.min_token_len,
            )
        raw_tokens = [str(tok) for tok in self._custom_tokenizer(str(text or ""))]
        if not raw_tokens:
            return []
        if self.lowercase:
            raw_tokens = [tok.lower() for tok in raw_tokens]
        if self.stopwords is None and self.min_token_len <= 1:
            return raw_tokens
        if self.stopwords is None:
            return [tok for tok in raw_tokens if len(tok) >= self.min_token_len]
        return [
            tok
            for tok in raw_tokens
            if len(tok) >= self.min_token_len and tok not in self.stopwords
        ]

    def get_idf(self, term: str) -> float:
        """Return the BM25 IDF weight for ``term`` (0.0 if absent from vocabulary)."""
        key = str(term)
        tid = self._term_to_id.get(key)
        if tid is None and self.lowercase:
            tid = self._term_to_id.get(key.lower())
        if tid is None:
            return 0.0
        return float(self.idf[tid])

    def _score_windows_single(self, query: str) -> np.ndarray:
        scores = np.zeros((self.num_windows,), dtype=np.float32)
        if self.num_windows == 0 or self.vocab_size == 0:
            return scores
        q_tokens = self.tokenize(query)
        if not q_tokens:
            return scores
        q_counts = Counter(q_tokens)
        for term, q_tf in q_counts.items():
            tid = self._term_to_id.get(term)
            if tid is None:
                continue
            s0 = int(self._term_offsets[tid])
            s1 = int(self._term_offsets[tid + 1])
            docs = self._posting_doc_ids[s0:s1]
            vals = self._posting_scores[s0:s1]
            if q_tf == 1:
                scores[docs] += vals
            else:
                scores[docs] += np.float32(q_tf) * vals
        return scores

    def score_all(
        self,
        queries: str | Sequence[str],
        *,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
    ) -> np.ndarray:
        """Compute exact BM25 scores `[Q, N_docs]` (`[N_docs]` when ``queries`` is a single string)."""
        was_single = isinstance(queries, str)
        q_list = [queries] if was_single else list(queries)
        q_n = len(q_list)
        if q_n == 0 or self.num_docs == 0:
            empty = np.zeros((q_n, self.num_docs), dtype=np.float32)
            return empty[0] if was_single else empty

        win_scores = np.empty((q_n, self.num_windows), dtype=np.float32)
        for qi, q_str in enumerate(q_list):
            win_scores[qi] = self._score_windows_single(q_str)

        if self.doc_offsets is not None:
            doc_scores = score_document_windows(
                win_scores,
                self.doc_offsets,
                agg=agg or self.default_agg,
                hybrid_alpha=self.default_hybrid_alpha
                if hybrid_alpha is None
                else float(hybrid_alpha),
            )
        else:
            doc_scores = win_scores
        return doc_scores[0] if was_single else doc_scores

    def search(
        self,
        queries: str | Sequence[str],
        k: int = 10,
        *,
        positive_only: bool = False,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
        allow_bitset: np.ndarray | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(top_indices, top_scores)`` of shape ``[Q, k]`` (``[k]`` for single string)."""
        eff_k_req = _validate_positive_int(k, "k")
        eff_agg = agg or self.default_agg
        if eff_agg not in _BM25_AGG_MODE_TO_ID:
            raise ValueError(
                f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {eff_agg!r}"
            )
        eff_alpha = (
            self.default_hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha)
        )
        if not math.isfinite(eff_alpha):
            raise ValueError(f"hybrid_alpha must be finite, got {eff_alpha!r}")

        eff_bitset = _resolve_bm25_allow_bitset(
            allow_bitset=allow_bitset,
            allow_ids=allow_ids,
            allow_mask=allow_mask,
            num_docs=self.num_docs,
        )

        was_single = isinstance(queries, str)
        q_list = [queries] if was_single else list(queries)
        q_n = len(q_list)

        if (
            q_n == 0
            or self.num_docs == 0
            or (eff_bitset is not None and eff_bitset.size == 0)
        ):
            empty_i = np.full((q_n, eff_k_req), -1, dtype=np.int32)
            empty_s = np.full((q_n, eff_k_req), -1e30, dtype=np.float32)
            return (empty_i[0], empty_s[0]) if was_single else (empty_i, empty_s)

        if (
            self.vocab_size > 0
            and self.num_windows > 0
            and self.cpu_backend != "numpy"
            and type(self).score_all is BM25Index.score_all
        ):
            eff_be, ms_lib = get_bm25_maxscore_lib(cpu_backend=self.cpu_backend)
            ms_fn = getattr(ms_lib, "fast_cpu_bm25_maxscore_topk_filtered", None)
            legacy_fn = None
            if ms_fn is None:
                eff_be, legacy_lib = get_cpu_bm25_lib(cpu_backend=self.cpu_backend)
                legacy_fn = getattr(legacy_lib, "fast_cpu_bm25_topk_filtered", None)
            self.resolved_cpu_backend = eff_be
            if ms_fn is not None or legacy_fn is not None:
                q_offsets = np.zeros((q_n + 1,), dtype=np.int64)
                tids_list: list[int] = []
                tfs_list: list[float] = []
                term_to_id = self._term_to_id
                for qi, q_str in enumerate(q_list):
                    tokens = self.tokenize(q_str)
                    if tokens:
                        counts = Counter(tokens)
                        for term, tf in counts.items():
                            tid = term_to_id.get(term)
                            if tid is not None:
                                tids_list.append(tid)
                                tfs_list.append(float(tf))
                    q_offsets[qi + 1] = len(tids_list)

                q_tids = (
                    np.asarray(tids_list, dtype=np.int32)
                    if tids_list
                    else np.empty((0,), dtype=np.int32)
                )
                q_tfs = (
                    np.asarray(tfs_list, dtype=np.float32)
                    if tfs_list
                    else np.empty((0,), dtype=np.float32)
                )
                out_idx = np.empty((q_n, eff_k_req), dtype=np.int32)
                out_sc = np.empty((q_n, eff_k_req), dtype=np.float32)
                has_blocks = (
                    self._term_blk_offsets is not None
                    and self._blk_max_doc is not None
                    and self._blk_max_score is not None
                    and self._term_max_score is not None
                )
                bs_ptr = eff_bitset.ctypes.data if eff_bitset is not None else 0
                bs_words = int(eff_bitset.size) if eff_bitset is not None else 0
                if ms_fn is not None:
                    ms_fn(
                        self._term_offsets.ctypes.data,
                        self._posting_doc_ids.ctypes.data,
                        self._posting_scores.ctypes.data,
                        self._term_blk_offsets.ctypes.data if has_blocks else 0,
                        self._blk_max_doc.ctypes.data if has_blocks else 0,
                        self._blk_max_score.ctypes.data if has_blocks else 0,
                        self._term_max_score.ctypes.data if has_blocks else 0,
                        self.doc_offsets.ctypes.data
                        if self.doc_offsets is not None
                        else 0,
                        self._window_to_doc.ctypes.data
                        if self._window_to_doc is not None
                        else 0,
                        int(self.num_windows),
                        int(self.num_docs),
                        int(self._block_size),
                        int(_BM25_AGG_MODE_TO_ID[eff_agg]),
                        float(eff_alpha),
                        1 if positive_only else 0,
                        int(q_n),
                        q_offsets.ctypes.data,
                        q_tids.ctypes.data if q_tids.size else 0,
                        q_tfs.ctypes.data if q_tfs.size else 0,
                        int(eff_k_req),
                        int(self.max_threads),
                        bs_ptr,
                        bs_words,
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                else:
                    assert legacy_fn is not None
                    has_flat_blocks = has_blocks and self.doc_offsets is None
                    legacy_fn(
                        self._term_offsets.ctypes.data,
                        self._posting_doc_ids.ctypes.data,
                        self._posting_scores.ctypes.data,
                        self._term_blk_offsets.ctypes.data if has_flat_blocks else 0,
                        self._blk_max_doc.ctypes.data if has_flat_blocks else 0,
                        self._blk_max_score.ctypes.data if has_flat_blocks else 0,
                        self._term_max_score.ctypes.data if has_flat_blocks else 0,
                        self.doc_offsets.ctypes.data
                        if self.doc_offsets is not None
                        else 0,
                        self._window_to_doc.ctypes.data
                        if self._window_to_doc is not None
                        else 0,
                        int(self.num_windows),
                        int(self.num_docs),
                        int(self._block_size),
                        int(_BM25_AGG_MODE_TO_ID[eff_agg]),
                        float(eff_alpha),
                        1 if positive_only else 0,
                        int(q_n),
                        q_offsets.ctypes.data,
                        q_tids.ctypes.data if q_tids.size else 0,
                        q_tfs.ctypes.data if q_tfs.size else 0,
                        int(eff_k_req),
                        int(self.max_threads),
                        bs_ptr,
                        bs_words,
                        out_idx.ctypes.data,
                        out_sc.ctypes.data,
                    )
                return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        scores = self.score_all(q_list, agg=agg, hybrid_alpha=hybrid_alpha)
        out_idx = np.full((q_n, eff_k_req), -1, dtype=np.int32)
        out_sc = np.full((q_n, eff_k_req), -1e30, dtype=np.float32)
        doc_ids = np.arange(self.num_docs, dtype=np.int32)
        eff_k = min(eff_k_req, self.num_docs)
        allow_bool = (
            _unpack_bm25_allow_bitset(eff_bitset, self.num_docs)
            if eff_bitset is not None
            else None
        )

        for qi in range(q_n):
            row = scores[qi]
            if positive_only or allow_bool is not None:
                mask = (
                    allow_bool.copy()
                    if allow_bool is not None
                    else np.ones((self.num_docs,), dtype=np.bool_)
                )
                if positive_only:
                    mask &= row > np.float32(0.0)
                cand_ids = doc_ids[mask]
                if cand_ids.size == 0:
                    continue
                cand_sc = row[mask]
                take = min(eff_k, int(cand_ids.size))
                order = np.lexsort((cand_ids, -cand_sc))[:take]
                out_idx[qi, :take] = cand_ids[order]
                out_sc[qi, :take] = cand_sc[order]
                continue

            order = np.lexsort((doc_ids, -row))[:eff_k]
            out_idx[qi, :eff_k] = doc_ids[order]
            out_sc[qi, :eff_k] = row[order]

        return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

    def search_filtered(
        self,
        queries: str | Sequence[str],
        k: int = 10,
        *,
        allow_bitset: np.ndarray | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        positive_only: bool = False,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filtered top-``k`` BM25 search with bitset word-skipping."""
        return self.search(
            queries,
            k=k,
            positive_only=positive_only,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            allow_bitset=allow_bitset,
            allow_ids=allow_ids,
            allow_mask=allow_mask,
        )


def rrf_fuse(
    rankings: Sequence[Sequence[_DocKey] | np.ndarray],
    *,
    rrf_k: float = 60.0,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[tuple[_DocKey, float]]:
    """Fuse multiple ranked candidate lists via weighted Reciprocal Rank Fusion.

    Each unique document in list ``r`` at 1-based position ``rank`` receives
    ``weights[r] / (rrf_k + rank)``. Negative integer sentinels (such as ``-1`` padding
    from ``CompactRetrievalIndex.search``) are ignored, duplicate entries inside a single
    ranking keep their first (best) rank, and ties break deterministically by
    ``(-fused_score, best_rank, doc_id)``.
    """
    eff_rrf_k = float(rrf_k)
    if not math.isfinite(eff_rrf_k) or eff_rrf_k <= 0.0:
        raise ValueError(f"rrf_k must be finite and > 0, got {rrf_k!r}")
    if top_k is not None:
        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer))
            or int(top_k) < 0
        ):
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
        if int(top_k) == 0:
            return []
    if not rankings:
        return []

    if weights is not None:
        if len(weights) != len(rankings):
            raise ValueError(
                f"weights length ({len(weights)}) must match rankings length ({len(rankings)})"
            )
        eff_weights = [
            _validate_finite_nonneg(w, f"weights[{i}]") for i, w in enumerate(weights)
        ]
    else:
        eff_weights = [1.0] * len(rankings)

    scores: dict[Any, float] = {}
    best_ranks: dict[Any, int] = {}
    first_seen: dict[Any, int] = {}

    for ranking, weight in zip(rankings, eff_weights, strict=True):
        seq = ranking.tolist() if isinstance(ranking, np.ndarray) else ranking
        seen_in_list: set[Any] = set()
        rank = 0
        for raw_id in seq:
            doc_id = _normalize_doc_key(raw_id)
            if isinstance(doc_id, int) and not isinstance(doc_id, bool) and doc_id < 0:
                continue
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            rank += 1
            contrib = weight / (eff_rrf_k + float(rank)) if weight > 0.0 else 0.0
            if doc_id not in scores:
                scores[doc_id] = contrib
                best_ranks[doc_id] = rank
                first_seen[doc_id] = len(first_seen)
            else:
                scores[doc_id] += contrib
                if rank < best_ranks[doc_id]:
                    best_ranks[doc_id] = rank

    if not scores:
        return []

    keys = list(scores.keys())
    all_ints = all(isinstance(k, int) and not isinstance(k, bool) for k in keys)
    all_strs = all(isinstance(k, str) for k in keys)
    if all_ints or all_strs:
        ordered = sorted(
            keys,
            key=lambda doc_id: (-scores[doc_id], best_ranks[doc_id], doc_id),
        )
    else:
        ordered = sorted(
            keys,
            key=lambda doc_id: (
                -scores[doc_id],
                best_ranks[doc_id],
                first_seen[doc_id],
            ),
        )

    limit = len(ordered) if top_k is None else min(int(top_k), len(ordered))
    return [(doc_id, float(scores[doc_id])) for doc_id in ordered[:limit]]


def rrf_fuse_batch(
    rankings_per_retriever: Sequence[
        Sequence[Sequence[_DocKey] | np.ndarray] | np.ndarray
    ],
    *,
    rrf_k: float = 60.0,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[list[tuple[_DocKey, float]]]:
    """Batch wrapper over :func:`rrf_fuse` across ``Q`` queries."""
    if not rankings_per_retriever:
        return []
    n_queries = len(rankings_per_retriever[0])
    for idx, batch in enumerate(rankings_per_retriever):
        if len(batch) != n_queries:
            raise ValueError(
                f"Retriever {idx} has {len(batch)} queries, expected {n_queries}"
            )
    return [
        rrf_fuse(
            [batch[qi] for batch in rankings_per_retriever],
            rrf_k=rrf_k,
            weights=weights,
            top_k=top_k,
        )
        for qi in range(n_queries)
    ]


def _validate_tmm_cc_params(
    n_rankings: int,
    *,
    weights: Sequence[float] | None,
    top_k: int | None,
    theoretical_mins: Sequence[float | None] | None,
    eps: float,
) -> tuple[list[float], tuple[float | None, ...], int | None, float]:
    eff_eps = _validate_finite_nonneg(eps, "eps")
    eff_top_k: int | None = None
    if top_k is not None:
        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer))
            or int(top_k) < 0
        ):
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
        eff_top_k = int(top_k)

    if weights is not None:
        if len(weights) != n_rankings:
            raise ValueError(
                f"weights length ({len(weights)}) must match rankings length ({n_rankings})"
            )
        raw_weights = [
            _validate_finite_nonneg(w, f"weights[{i}]") for i, w in enumerate(weights)
        ]
        if n_rankings > 0:
            w_sum = math.fsum(raw_weights)
            if not math.isfinite(w_sum) or w_sum <= 0.0:
                raise ValueError(
                    "weights must contain at least one positive finite value"
                )
            norm_weights = [w / w_sum for w in raw_weights]
        else:
            norm_weights = []
    else:
        norm_weights = [1.0 / float(n_rankings)] * n_rankings if n_rankings > 0 else []

    if theoretical_mins is not None:
        if len(theoretical_mins) != n_rankings:
            raise ValueError(
                f"theoretical_mins length ({len(theoretical_mins)}) must match rankings length ({n_rankings})"
            )
        parsed_tmins: list[float | None] = []
        for i, tm in enumerate(theoretical_mins):
            if tm is None:
                parsed_tmins.append(None)
            elif isinstance(tm, (bool, np.bool_)) or not isinstance(
                tm, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"theoretical_mins[{i}] must be a finite number or None, got {tm!r}"
                )
            else:
                tm_f = float(tm)
                if not math.isfinite(tm_f):
                    raise ValueError(
                        f"theoretical_mins[{i}] must be finite or None, got {tm!r}"
                    )
                parsed_tmins.append(tm_f)
        eff_tmins = tuple(parsed_tmins)
    elif n_rankings == 2:
        # Hybrid dense + lexical default (Bruch et al., arXiv:2210.11934v2; verified in Probe 2A):
        # empirical min-max for dense cosine/IP top-k (ranking 0) + theoretical 0.0 floor for BM25 (ranking 1).
        eff_tmins = (None, 0.0)
    else:
        eff_tmins = tuple(None for _ in range(n_rankings))

    return norm_weights, eff_tmins, eff_top_k, eff_eps


def _tmm_cc_fuse_validated(
    rankings_with_scores: Sequence[
        tuple[Sequence[_DocKey] | np.ndarray, Sequence[float] | np.ndarray]
    ],
    *,
    norm_weights: Sequence[float],
    eff_tmins: Sequence[float | None],
    eff_top_k: int | None,
    eff_eps: float,
) -> list[tuple[_DocKey, float]]:
    if not rankings_with_scores or eff_top_k == 0:
        return []

    fused_scores: dict[Any, float] = {}
    all_ints = True
    all_strs = True
    isfinite = math.isfinite

    for r_idx, (entry, weight, tmin_r) in enumerate(
        zip(rankings_with_scores, norm_weights, eff_tmins, strict=True)
    ):
        if (
            isinstance(entry, (str, bytes))
            or not isinstance(entry, Sequence)
            or len(entry) != 2
        ):
            raise ValueError(
                f"rankings_with_scores[{r_idx}] must be a (doc_ids, scores) 2-tuple"
            )
        raw_ids, raw_scs = entry
        if (
            isinstance(raw_ids, (str, bytes))
            or isinstance(raw_scs, (str, bytes))
            or not isinstance(raw_ids, (Sequence, np.ndarray))
            or not isinstance(raw_scs, (Sequence, np.ndarray))
        ):
            raise ValueError(
                f"rankings_with_scores[{r_idx}] doc_ids and scores must be sequences or 1D arrays, not str/bytes"
            )
        if isinstance(raw_ids, np.ndarray) and raw_ids.ndim != 1:
            raise ValueError(
                f"rankings_with_scores[{r_idx}] doc_ids array must be 1D, got shape {raw_ids.shape}"
            )
        if isinstance(raw_scs, np.ndarray) and raw_scs.ndim != 1:
            raise ValueError(
                f"rankings_with_scores[{r_idx}] scores array must be 1D, got shape {raw_scs.shape}"
            )
        if len(raw_ids) != len(raw_scs):
            raise ValueError(
                f"rankings_with_scores[{r_idx}] doc_ids length ({len(raw_ids)}) != scores length ({len(raw_scs)})"
            )
        if len(raw_ids) == 0:
            continue

        dedup: dict[Any, float] = {}
        if (
            isinstance(raw_ids, np.ndarray)
            and isinstance(raw_scs, np.ndarray)
            and raw_ids.dtype.kind in ("i", "u")
            and raw_scs.dtype.kind in ("i", "u", "f")
        ):
            all_strs = False
            for doc_id, sc in zip(raw_ids.tolist(), raw_scs.tolist(), strict=True):
                if doc_id < 0:
                    continue
                if not isfinite(sc):
                    raise ValueError(
                        f"rankings_with_scores[{r_idx}] contains non-finite scores"
                    )
                prev = dedup.get(doc_id)
                if prev is None or sc > prev:
                    dedup[doc_id] = float(sc)
        else:
            id_seq = raw_ids.tolist() if isinstance(raw_ids, np.ndarray) else raw_ids
            sc_seq = raw_scs.tolist() if isinstance(raw_scs, np.ndarray) else raw_scs
            for raw_id, raw_sc in zip(id_seq, sc_seq, strict=True):
                doc_id = _normalize_doc_key(raw_id)
                is_int = isinstance(doc_id, int) and not isinstance(doc_id, bool)
                if is_int and doc_id < 0:
                    continue
                if not is_int:
                    all_ints = False
                if not isinstance(doc_id, str):
                    all_strs = False
                if isinstance(raw_sc, (bool, np.bool_)) or not isinstance(
                    raw_sc, (int, float, np.integer, np.floating)
                ):
                    raise ValueError(
                        f"rankings_with_scores[{r_idx}] score must be a finite number, got {raw_sc!r}"
                    )
                sc = float(raw_sc)
                if not isfinite(sc):
                    raise ValueError(
                        f"rankings_with_scores[{r_idx}] contains non-finite score {raw_sc!r}"
                    )
                prev = dedup.get(doc_id)
                if prev is None or sc > prev:
                    dedup[doc_id] = sc

        if not dedup:
            continue

        vals = dedup.values()
        s_min = min(vals)
        s_max = max(vals)
        m_r = s_min if tmin_r is None else (tmin_r if tmin_r < s_min else s_min)
        span = s_max - m_r

        if span <= eff_eps or weight == 0.0:
            if weight == 0.0:
                contrib = 0.0
            else:
                const_norm = (
                    (1.0 if s_max > 0.0 else 0.0)
                    if tmin_r is None
                    else (1.0 if s_max > m_r else 0.0)
                )
                contrib = weight * const_norm
            if not fused_scores:
                fused_scores = {doc_id: contrib for doc_id in dedup}
            else:
                for doc_id in dedup:
                    fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + contrib
        else:
            scale = weight / span
            if not fused_scores:
                fused_scores = {
                    doc_id: (
                        0.0
                        if (val := (sc - m_r) * scale) < 0.0
                        else (weight if val > weight else val)
                    )
                    for doc_id, sc in dedup.items()
                }
            else:
                for doc_id, sc in dedup.items():
                    val = (sc - m_r) * scale
                    if val < 0.0:
                        val = 0.0
                    elif val > weight:
                        val = weight
                    fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + val

    if not fused_scores:
        return []

    limit = (
        len(fused_scores) if eff_top_k is None else min(eff_top_k, len(fused_scores))
    )
    if all_ints or all_strs:
        if limit < len(fused_scores):
            return heapq.nsmallest(
                limit, fused_scores.items(), key=lambda kv: (-kv[1], kv[0])
            )
        return sorted(fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted(fused_scores.items(), key=lambda kv: -kv[1])[:limit]


def tmm_cc_fuse(
    rankings_with_scores: Sequence[
        tuple[Sequence[_DocKey] | np.ndarray, Sequence[float] | np.ndarray]
    ],
    *,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
    theoretical_mins: Sequence[float | None] | None = None,
    eps: float = 1e-12,
) -> list[tuple[_DocKey, float]]:
    """Fuse multiple scored rankings via Theoretical-Min-Max Convex Combination (TMM+CC).

    Implements score-aware convex combination (Bruch et al., ``arXiv:2210.11934v2``):
    each ranking ``r`` is normalized to ``[0, 1]`` using effective floor
    ``m_r = min(tmin_r, min(s))`` (or empirical ``min(s)`` when ``tmin_r is None``)
    and empirical ceiling ``M_r = max(s)``, then combined with normalized convex
    weights ``w_r = weights[r] / sum(weights)`` over the union of non-sentinel doc IDs
    (absent docs contribute ``0.0``).

    When ``theoretical_mins is None``:
    - For 2 rankings (standard dense + lexical hybrid), defaults to ``(None, 0.0)``
      (empirical min-max on dense cosine/IP top-k and theoretical ``0.0`` floor on BM25).
    - For ``M != 2`` rankings, defaults to per-ranking empirical min-max ``(None, ...)``.

    Negative integer sentinels (such as ``-1`` padding) are ignored, duplicate doc IDs
    within a single ranking retain their maximum score, and ties break deterministically
    by ``(-fused_score, doc_id)``.
    """
    norm_weights, eff_tmins, eff_top_k, eff_eps = _validate_tmm_cc_params(
        len(rankings_with_scores),
        weights=weights,
        top_k=top_k,
        theoretical_mins=theoretical_mins,
        eps=eps,
    )
    return _tmm_cc_fuse_validated(
        rankings_with_scores,
        norm_weights=norm_weights,
        eff_tmins=eff_tmins,
        eff_top_k=eff_top_k,
        eff_eps=eff_eps,
    )


def tmm_cc_fuse_batch(
    rankings_with_scores_per_retriever: Sequence[
        tuple[
            Sequence[Sequence[_DocKey] | np.ndarray] | np.ndarray,
            Sequence[Sequence[float] | np.ndarray] | np.ndarray,
        ]
    ],
    *,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
    theoretical_mins: Sequence[float | None] | None = None,
    eps: float = 1e-12,
) -> list[list[tuple[_DocKey, float]]]:
    """Batch wrapper over :func:`tmm_cc_fuse` across ``Q`` queries."""
    norm_weights, eff_tmins, eff_top_k, eff_eps = _validate_tmm_cc_params(
        len(rankings_with_scores_per_retriever),
        weights=weights,
        top_k=top_k,
        theoretical_mins=theoretical_mins,
        eps=eps,
    )
    if not rankings_with_scores_per_retriever:
        return []

    validated_batches: list[tuple[Any, Any]] = []
    n_queries: int | None = None
    for idx, entry in enumerate(rankings_with_scores_per_retriever):
        if (
            isinstance(entry, (str, bytes))
            or not isinstance(entry, Sequence)
            or len(entry) != 2
        ):
            raise ValueError(
                f"Retriever {idx} entry must be a (doc_ids_batch, scores_batch) 2-tuple"
            )
        ids_batch, sc_batch = entry
        if (
            isinstance(ids_batch, (str, bytes))
            or isinstance(sc_batch, (str, bytes))
            or not isinstance(ids_batch, (Sequence, np.ndarray))
            or not isinstance(sc_batch, (Sequence, np.ndarray))
        ):
            raise ValueError(
                f"Retriever {idx} batch doc_ids and scores must be sequences or 2D arrays"
            )
        if isinstance(ids_batch, np.ndarray) and ids_batch.ndim != 2:
            raise ValueError(
                f"Retriever {idx} doc_ids ndarray batch must be 2D [Q, K], got shape {ids_batch.shape}"
            )
        if isinstance(sc_batch, np.ndarray) and sc_batch.ndim != 2:
            raise ValueError(
                f"Retriever {idx} scores ndarray batch must be 2D [Q, K], got shape {sc_batch.shape}"
            )
        if len(ids_batch) != len(sc_batch):
            raise ValueError(
                f"Retriever {idx} doc_ids batch length ({len(ids_batch)}) != scores batch length ({len(sc_batch)})"
            )
        if n_queries is None:
            n_queries = len(ids_batch)
        elif len(ids_batch) != n_queries:
            raise ValueError(
                f"Retriever {idx} has {len(ids_batch)} queries, expected {n_queries}"
            )
        validated_batches.append((ids_batch, sc_batch))

    assert n_queries is not None
    return [
        _tmm_cc_fuse_validated(
            [(ids_b[qi], sc_b[qi]) for ids_b, sc_b in validated_batches],
            norm_weights=norm_weights,
            eff_tmins=eff_tmins,
            eff_top_k=eff_top_k,
            eff_eps=eff_eps,
        )
        for qi in range(n_queries)
    ]


def _compute_rrf_score_from_ranks(
    doc_idx: int,
    d_rank_map: Mapping[int, tuple[int, float]],
    b_rank_map: Mapping[int, tuple[int, float]],
    *,
    rrf_k: float,
    dense_weight: float,
    bm25_weight: float,
) -> float:
    total = 0.0
    d_info = d_rank_map.get(doc_idx)
    if d_info is not None and dense_weight > 0.0:
        total += dense_weight / (rrf_k + float(d_info[0]))
    b_info = b_rank_map.get(doc_idx)
    if b_info is not None and bm25_weight > 0.0:
        total += bm25_weight / (rrf_k + float(b_info[0]))
    return float(total)


@dataclass(frozen=True)
class HybridSearchHit:
    """Detailed per-hit provenance from :meth:`HybridRetrievalPipeline.search_detailed`."""

    doc_idx: int
    doc_id: str
    score: float
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    laya_score: float | None = None
    rerank_decision: str | None = None
    fusion_mode: str | None = None


def _is_laya_reranker_instance(obj: Any) -> bool:
    return isinstance(obj, (LayaRerankFusion, GenRMRerankFusion)) or (
        callable(getattr(obj, "rerank", None))
        and not callable(getattr(obj, "score_noul_batch", None))
        and not callable(getattr(obj, "score_choice_batch", None))
    )


def split_subchunk_spans(
    doc_texts: Sequence[str],
    *,
    sub_chunk_chars: int = 256,
) -> tuple[list[str], np.ndarray]:
    """Split each document/chunk into whitespace-snapped sub-chunks and cumulative ``doc_offsets``."""
    width = max(32, int(sub_chunk_chars))
    sub_texts: list[str] = []
    offsets: list[int] = [0]
    for raw_text in doc_texts:
        txt = str(raw_text or "")
        n = len(txt)
        if n == 0:
            sub_texts.append("")
            offsets.append(len(sub_texts))
            continue
        pos = 0
        count_before = len(sub_texts)
        while pos < n:
            end = min(n, pos + width)
            if end < n:
                floor_snap = pos + int(width * 0.85)
                ws = txt.rfind(" ", floor_snap, end)
                nl = txt.rfind("\n", floor_snap, end)
                snap = max(ws, nl)
                if snap > pos:
                    end = snap + 1
            piece = txt[pos:end]
            if piece.strip():
                sub_texts.append(piece)
            if end >= n:
                break
            pos = end
        if len(sub_texts) == count_before:
            sub_texts.append(txt)
        offsets.append(len(sub_texts))
    return sub_texts, np.asarray(offsets, dtype=np.int32)


def _group_doc_indices_for_contextual(
    n_docs: int,
    doc_titles: Sequence[str] | None,
    doc_ids: Sequence[str] | None,
) -> list[list[int]]:
    """Group parent chunks belonging to the same source document in contiguous order."""
    if n_docs == 0:
        return []
    groups: list[list[int]] = []
    cur_key: str | None = None
    for idx in range(n_docs):
        if doc_titles is not None:
            key = str(doc_titles[idx])
        elif doc_ids is not None:
            raw_id = str(doc_ids[idx])
            key = raw_id.split("#", 1)[0] if "#" in raw_id else raw_id
        else:
            key = str(idx)
        if not groups or key != cur_key:
            groups.append([idx])
            cur_key = key
        else:
            groups[-1].append(idx)
    return groups


def encode_contextual_subchunks(
    encoder: Any,
    doc_texts: Sequence[str],
    *,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
    sub_chunk_chars: int = 256,
    context_tokens: int = 4096,
    repeat_header_tokens: int = 128,
    dimensions: int | None = None,
    encode_mode: str | None = None,
    batch_size: int = 4,
    vector_space: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode sub-chunks (`sub_chunk_chars=256`) returning `(vecs [W, D], parent_offsets [N+1])`."""
    if vector_space is not None:
        if (
            isinstance(vector_space, (bool, np.bool_))
            or not isinstance(vector_space, str)
            or not vector_space.strip()
            or vector_space != vector_space.strip()
        ):
            raise ValueError(
                f"vector_space must be a non-empty string or None, got {vector_space!r}"
            )
    eff_vs = "mrl" if vector_space is None else vector_space

    n_docs = len(doc_texts)
    sub_texts, parent_offsets = split_subchunk_spans(
        doc_texts, sub_chunk_chars=sub_chunk_chars
    )

    tok = getattr(encoder, "tokenizer", None)
    has_contextual = (
        tok is not None
        and callable(getattr(tok, "_pack_context_windows", None))
        and callable(getattr(encoder, "encode_contextual_chunks", None))
    )
    if has_contextual:
        ctx_enc_fn = encoder.encode_contextual_chunks
        ctx_accepts_vs = _fn_accepts_kwarg(ctx_enc_fn, "vector_space")
        if eff_vs != "mrl" and not ctx_accepts_vs:
            raise ValueError(
                f"Encoder {type(encoder).__name__!r}.encode_contextual_chunks does not support "
                f"explicit vector_space={eff_vs!r}"
            )
    else:
        if callable(getattr(encoder, "encode_documents", None)):
            fallback_enc_fn = encoder.encode_documents
        elif callable(getattr(encoder, "encode_corpus", None)):
            fallback_enc_fn = encoder.encode_corpus
        elif callable(getattr(encoder, "encode_texts", None)):
            fallback_enc_fn = encoder.encode_texts
        else:
            fallback_enc_fn = None
            if n_docs > 0:
                raise TypeError(
                    f"Encoder {type(encoder).__name__!r} must implement encode_documents, encode_corpus, or encode_texts"
                )
        fallback_accepts_vs = (
            _fn_accepts_kwarg(fallback_enc_fn, "vector_space")
            if fallback_enc_fn is not None
            else False
        )
        if eff_vs != "mrl" and not fallback_accepts_vs:
            raise ValueError(
                f"Encoder {type(encoder).__name__!r} does not support explicit vector_space={eff_vs!r}"
            )

    if n_docs == 0:
        dim = int(
            dimensions
            if dimensions is not None
            else getattr(encoder, "dim", getattr(encoder, "max_dim", 1))
        )
        return np.empty((0, dim), dtype=np.float32), parent_offsets

    if has_contextual:
        str_titles = (
            ["" if t is None else str(t) for t in doc_titles]
            if doc_titles is not None
            else None
        )
        groups = _group_doc_indices_for_contextual(n_docs, str_titles, doc_ids)
        win_chunks: list[list[str]] = []
        win_meta: list[tuple[int, int]] = []
        for grp in groups:
            grp_subs: list[str] = []
            for p_idx in grp:
                s0 = int(parent_offsets[p_idx])
                s1 = int(parent_offsets[p_idx + 1])
                grp_subs.extend(sub_texts[s0:s1])
            rep_arg: int | list[int] = int(repeat_header_tokens)
            raw_tok = getattr(tok, "_tokenizer", None)
            if (
                raw_tok is not None
                and int(repeat_header_tokens) > 0
                and doc_texts[grp[0]]
            ):
                rep_arg = list(
                    raw_tok.encode(
                        str(doc_texts[grp[0]]), add_special_tokens=False
                    ).ids[: int(repeat_header_tokens)]
                )
            packed = tok._pack_context_windows(
                grp_subs,
                context_tokens=int(context_tokens),
                repeat_header_tokens=rep_arg,
            )
            for w in packed:
                win_chunks.append(list(w.chunks))
                win_meta.append((int(w.emit_start), len(w.spans)))

        ctx_kw: dict[str, Any] = {
            "batch_size": max(1, int(batch_size)),
            "max_length": int(context_tokens),
            "output_dtype": "float32",
            "normalize": True,
        }
        if dimensions is not None:
            ctx_kw["dimensions"] = int(dimensions)
        if encode_mode is not None:
            ctx_kw["mode"] = encode_mode
        if ctx_accepts_vs:
            ctx_kw["vector_space"] = eff_vs
        mats = ctx_enc_fn(win_chunks, **ctx_kw)
        parts: list[np.ndarray] = []
        for mat, (emit_start, n_body) in zip(mats, win_meta, strict=True):
            arr = np.asarray(mat, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            parts.append(arr[emit_start : emit_start + n_body])
        vecs = np.vstack(parts)
    else:
        assert fallback_enc_fn is not None
        kw: dict[str, Any] = {}
        if encode_mode is not None:
            kw["mode"] = encode_mode
        if dimensions is not None and getattr(encoder, "is_mrl_trained", False):
            kw["dimensions"] = int(dimensions)
        if fallback_accepts_vs:
            kw["vector_space"] = eff_vs
        vecs = fallback_enc_fn(sub_texts, **kw)
        if dimensions is not None and vecs.shape[1] != int(dimensions):
            if eff_vs != "mrl":
                raise ValueError(
                    f"Cannot truncate vector_space={eff_vs!r} vectors from dim {vecs.shape[1]} to "
                    f"{int(dimensions)} (MRL prefix truncation is disallowed for non-MRL subspaces)"
                )
            vecs = truncate_and_normalize(
                vecs.astype(np.float32, copy=False), int(dimensions)
            )
    return np.ascontiguousarray(vecs, dtype=np.float32), parent_offsets


def build_contextual_subchunk_index(
    encoder: Any,
    doc_texts: Sequence[str],
    *,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
    sub_chunk_chars: int = 256,
    context_tokens: int = 4096,
    repeat_header_tokens: int = 128,
    index_mode: IndexMode = "int8",
    mrl_dim: int | None = None,
    binary_bits: int | None = None,
    agg: WindowAgg = "maxsim",
    hybrid_alpha: float = 0.7,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    encode_mode: str | None = None,
    batch_size: int = 4,
    include_rerank_fp16: bool = False,
    vector_space: str | None = None,
) -> CompactRetrievalIndex:
    """Encode sub-chunks (`sub_chunk_chars=256`) into a multi-vector ``CompactRetrievalIndex``."""
    if vector_space in (None, "mrl"):
        enc_vs = "mrl"
        abi_vs: str | None = None
    else:
        abi_vs = validate_vector_space(vector_space)
        if mrl_dim is not None:
            validate_vector_space(abi_vs, dim=int(mrl_dim))
        enc_vs = abi_vs

    vecs, parent_offsets = encode_contextual_subchunks(
        encoder,
        doc_texts,
        doc_ids=doc_ids,
        doc_titles=doc_titles,
        sub_chunk_chars=sub_chunk_chars,
        context_tokens=context_tokens,
        repeat_header_tokens=repeat_header_tokens,
        dimensions=None,
        encode_mode=encode_mode,
        batch_size=batch_size,
        vector_space=enc_vs,
    )

    return CompactRetrievalIndex(
        vecs,
        doc_offsets=parent_offsets,
        mode=index_mode,
        is_mrl_trained=bool(getattr(encoder, "is_mrl_trained", False)),
        mrl_dim=mrl_dim,
        binary_bits=binary_bits,
        agg=agg,
        hybrid_alpha=hybrid_alpha,
        use_neon=use_neon,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
        vector_space=abi_vs,
        include_rerank_fp16=include_rerank_fp16,
    )


def compute_margin_escalation_mask(
    scores: np.ndarray,
    *,
    margin_threshold: float = 0.04,
    margin_gap_rank: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(escalate_mask, margins)`` where ``margin = top1 - top(1 + margin_gap_rank)``."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    q_n = int(arr.shape[0])
    if q_n == 0 or int(arr.shape[1]) <= 1:
        zeros = np.zeros((q_n,), dtype=np.float64)
        return np.zeros((q_n,), dtype=bool), zeros

    thr = float(margin_threshold)
    gap = max(1, int(margin_gap_rank))
    valid_mask = np.isfinite(arr) & (arr > -1e20)
    if np.all(valid_mask):
        eff_gap = min(gap, int(arr.shape[1]) - 1)
        desc = np.sort(arr, axis=1)[:, ::-1]
        margins = desc[:, 0] - desc[:, eff_gap]
        return margins <= thr, margins

    margins = np.zeros((q_n,), dtype=np.float64)
    mask = np.zeros((q_n,), dtype=bool)
    for qi in range(q_n):
        row = arr[qi]
        if np.isnan(row).any():
            margins[qi] = 0.0
            mask[qi] = True
            continue
        valid = row[valid_mask[qi]]
        if valid.size < 2:
            margins[qi] = 0.0
            mask[qi] = True
            continue
        desc_row = np.sort(valid)[::-1]
        eff_r = min(gap, int(valid.size) - 1)
        m_val = float(desc_row[0] - desc_row[eff_r])
        margins[qi] = m_val
        mask[qi] = m_val <= thr
    return mask, margins


DEFAULT_GENRM_RERANK_SYSTEM = (
    "You are a precision legal and scientific evidence verifier. "
    "Determine whether the TARGET PASSAGE (interpreted using its document header and surrounding context) "
    "contains direct evidence, facts, rules, or clauses that answer, support, refute, or directly address the query."
)

DEFAULT_GENRM_CHOICE_RERANK_SYSTEM = (
    "You are a precision multi-document reranker. "
    "Given a user query and labeled candidate passages (preserving each candidate's document header and surrounding context), "
    "select the single uppercase option letter that best answers or provides direct evidence for the query."
)

DEFAULT_GENRM_CHOICE_MAX_CAND_CHARS: int = 1200


def _inspect_choice_fn_kwargs(fn: Any) -> tuple[frozenset[str] | None, bool]:
    """Inspect keyword-bindable parameter names and ``**kwargs`` support without caching bound methods.

    Calling ``inspect.signature`` directly avoids pinning bound ``GenRMScorer`` instances (and their
    multi-GB MLX engines) inside a global ``lru_cache``. Returns ``(None, False)`` if signature
    introspection is unavailable (e.g. C extensions), otherwise ``(explicit_kw_names, has_varkw)``
    strictly filtered to ``POSITIONAL_OR_KEYWORD`` / ``KEYWORD_ONLY`` parameters.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None, False
    explicit_kw: set[str] = set()
    has_varkw = False
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            explicit_kw.add(name)
        elif param.kind is inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
    return frozenset(explicit_kw), has_varkw


class GenRMRerankFusion:
    """Context-preserving Generative Reward Model candidate reranker via 1-pass calibrated logprobs.

    Accepts a ``GenRMScorer`` (or compatible scorer implementing ``score_yes_no_logprob`` /
    ``rerank_passages_choice``), a ``FastQwen3Engine`` (wrapped automatically in ``GenRMScorer``),
    a lazy ``scorer_factory``, or a simple callable ``scorer(query, candidates) -> Sequence[float]``.

    Supports two scoring modes via ``genrm_mode``:
      - ``"pointwise"`` (default): scores each candidate independently via ``score_yes_no_logprob``
        preserving document header anchor plus preceding/following context around ``[TARGET PASSAGE]``.
        Recommended when strict ``>= 90%`` No-Gold abstention AUROC (via ``-max P(Yes)``) is primary.
      - ``"choice"`` (opt-in): scores up to ``K = 2..8`` candidates in a single listwise uppercase
        ``A..H`` (+ optional null-anchor ``None``) pass via ``rerank_passages_choice``, with optional
        two-order swap averaging (``two_order=True``) and full ``B > 8`` batching via ``rerank_batch``.
    """

    def __init__(
        self,
        scorer: Any | None = None,
        *,
        scorer_factory: Callable[[], Any] | None = None,
        max_rerank: int = 12,
        prior_weight: float | None = None,
        choice_prior_weight: float = 0.10,
        deduplicate_labels: bool = False,
        attach_score: bool = True,
        attach_confidence: bool = True,
        max_passage_chars: int = 1600,
        max_header_chars: int = 450,
        max_neighbor_chars: int = 300,
        high_confidence_threshold: float = 0.70,
        low_confidence_threshold: float = 0.35,
        system_prompt: str | None = None,
        verdict_suffix: str | None = None,
        fallback_on_error: bool = False,
        genrm_mode: GenRMMode = "pointwise",
        include_none: bool = True,
        two_order: bool = False,
        batch_size: int | None = None,
        max_choice_cand_chars: int | None = None,
        choice_max_cand_chars: int | None = None,
        choice_dedup_headers: bool = True,
        choice_passage_budget: int | None = None,
        abstain_none_tau: float | None = None,
        rubric: str | None = None,
    ) -> None:
        if scorer is not None and scorer_factory is not None:
            raise ValueError("Provide at most one of `scorer` or `scorer_factory`")
        if scorer_factory is not None and not callable(scorer_factory):
            raise TypeError("`scorer_factory` must be callable")
        if genrm_mode not in VALID_GENRM_MODES:
            raise ValueError(
                f"genrm_mode must be one of {sorted(VALID_GENRM_MODES)}, got {genrm_mode!r}"
            )
        if batch_size is not None:
            _validate_positive_int(batch_size, "batch_size")
        if max_choice_cand_chars is not None and (
            isinstance(max_choice_cand_chars, (bool, np.bool_))
            or not isinstance(max_choice_cand_chars, (int, np.integer))
            or int(max_choice_cand_chars) < 0
        ):
            raise ValueError(
                f"max_choice_cand_chars must be a non-negative integer, got {max_choice_cand_chars!r}"
            )
        if choice_max_cand_chars is not None and (
            isinstance(choice_max_cand_chars, (bool, np.bool_))
            or not isinstance(choice_max_cand_chars, (int, np.integer))
            or int(choice_max_cand_chars) < 0
        ):
            raise ValueError(
                f"choice_max_cand_chars must be a non-negative integer, got {choice_max_cand_chars!r}"
            )
        if (
            max_choice_cand_chars is not None
            and choice_max_cand_chars is not None
            and int(max_choice_cand_chars) != int(choice_max_cand_chars)
        ):
            raise ValueError(
                f"Conflicting max_choice_cand_chars ({max_choice_cand_chars!r}) and "
                f"choice_max_cand_chars ({choice_max_cand_chars!r})"
            )
        eff_choice_max_cand_chars: int | None = (
            int(choice_max_cand_chars)
            if choice_max_cand_chars is not None
            else (
                int(max_choice_cand_chars)
                if max_choice_cand_chars is not None
                else None
            )
        )
        eff_choice_passage_budget: int | None = (
            _validate_positive_int(choice_passage_budget, "choice_passage_budget")
            if choice_passage_budget is not None
            else None
        )
        eff_abstain_none_tau: float | None = None
        if abstain_none_tau is not None:
            if isinstance(abstain_none_tau, (bool, np.bool_)):
                raise ValueError(
                    f"abstain_none_tau must be a finite probability in [0.0, 1.0], got {abstain_none_tau!r}"
                )
            try:
                tau_f = float(abstain_none_tau)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"abstain_none_tau must be a finite probability in [0.0, 1.0], got {abstain_none_tau!r}"
                ) from exc
            if not math.isfinite(tau_f) or tau_f < 0.0 or tau_f > 1.0:
                raise ValueError(
                    f"abstain_none_tau must be finite and in [0.0, 1.0], got {abstain_none_tau!r}"
                )
            if not include_none:
                raise ValueError("abstain_none_tau requires include_none=True")
            eff_abstain_none_tau = tau_f
        choice_prior_w = _validate_finite_nonneg(
            choice_prior_weight, "choice_prior_weight"
        )
        if choice_prior_w > 1.0:
            raise ValueError(
                f"choice_prior_weight must be in [0.0, 1.0], got {choice_prior_weight!r}"
            )
        raw_prior_w = (
            choice_prior_w
            if (prior_weight is None and genrm_mode == "choice")
            else (0.35 if prior_weight is None else prior_weight)
        )
        prior_w = _validate_finite_nonneg(raw_prior_w, "prior_weight")
        if prior_w > 1.0:
            raise ValueError(
                f"prior_weight must be in [0.0, 1.0], got {prior_weight!r}"
            )
        hi_thr = _validate_finite_nonneg(
            high_confidence_threshold, "high_confidence_threshold"
        )
        lo_thr = _validate_finite_nonneg(
            low_confidence_threshold, "low_confidence_threshold"
        )
        if lo_thr > hi_thr or hi_thr > 1.0:
            raise ValueError(
                f"thresholds must satisfy 0.0 <= low <= high <= 1.0, got ({lo_thr!r}, {hi_thr!r})"
            )

        self._scorer: Any | None = scorer
        self._scorer_factory: Callable[[], Any] | None = scorer_factory
        self._owns_scorer: bool = False
        self._lock = threading.Lock()

        self.genrm_mode: GenRMMode = genrm_mode
        self.include_none: bool = bool(include_none)
        self.two_order: bool = bool(two_order)
        self.batch_size: int | None = (
            int(batch_size) if batch_size is not None else None
        )
        self.choice_max_cand_chars: int | None = eff_choice_max_cand_chars
        self.choice_dedup_headers: bool = bool(choice_dedup_headers)
        self.choice_passage_budget: int | None = eff_choice_passage_budget
        self.abstain_none_tau: float | None = eff_abstain_none_tau
        self.rubric: str | None = str(rubric) if rubric is not None else None
        self.last_choice_telemetry: list[dict[str, Any]] = []

        self.max_rerank: int = _validate_positive_int(max_rerank, "max_rerank")
        self.prior_weight: float = prior_w
        self.choice_prior_weight: float = choice_prior_w
        self.deduplicate_labels: bool = bool(deduplicate_labels)
        self.attach_score: bool = bool(attach_score)
        self.attach_confidence: bool = bool(attach_confidence)
        self.max_passage_chars: int = max(0, int(max_passage_chars))
        self.max_header_chars: int = max(0, int(max_header_chars))
        self.max_neighbor_chars: int = max(0, int(max_neighbor_chars))
        self.high_confidence_threshold: float = hi_thr
        self.low_confidence_threshold: float = lo_thr
        if system_prompt is None:
            self.system_prompt: str = (
                DEFAULT_GENRM_CHOICE_RERANK_SYSTEM
                if genrm_mode == "choice"
                else DEFAULT_GENRM_RERANK_SYSTEM
            )
        else:
            self.system_prompt = str(system_prompt)
        if verdict_suffix is None:
            self.verdict_suffix: str = (
                "Answer:" if genrm_mode == "choice" else "Relevant (Yes or No):"
            )
        else:
            self.verdict_suffix = str(verdict_suffix)
        self.fallback_on_error: bool = bool(fallback_on_error)

    @property
    def max_choice_cand_chars(self) -> int | None:
        return self.choice_max_cand_chars

    @max_choice_cand_chars.setter
    def max_choice_cand_chars(self, value: int | None) -> None:
        if value is not None and (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or int(value) < 0
        ):
            raise ValueError(
                f"max_choice_cand_chars must be a non-negative integer, got {value!r}"
            )
        self.choice_max_cand_chars = int(value) if value is not None else None

    @property
    def is_initialized(self) -> bool:
        return self._scorer is not None

    def _get_scorer(self) -> Any:
        sc = self._scorer
        if sc is not None:
            return sc
        with self._lock:
            sc = self._scorer
            if sc is not None:
                return sc
            if self._scorer_factory is not None:
                created = self._scorer_factory()
                sc = self._wrap_if_engine(created, batch_size=self.batch_size)
                self._scorer = sc
                self._owns_scorer = True
                return sc
            from fast_decision_models.genrm import GenRMScorer

            sc = GenRMScorer(
                batch_size=8 if self.batch_size is None else self.batch_size
            )
            self._scorer = sc
            self._owns_scorer = True
            return sc

    @staticmethod
    def _wrap_if_engine(obj: Any, *, batch_size: int | None = None) -> Any:
        if (
            callable(getattr(obj, "score_yes_no_logprob", None))
            or callable(getattr(obj, "rerank_passages_choice", None))
            or (callable(obj) and not hasattr(obj, "encode_chat"))
        ):
            return obj
        tok = getattr(obj, "tokenizer", None)
        if (
            tok is not None
            and hasattr(obj, "model")
            and callable(getattr(tok, "encode_chat", None))
        ):
            if "channel_open_id" in getattr(tok, "__dict__", {}) or type(
                tok
            ).__name__.startswith("FastGemma4"):
                raise TypeError(
                    f"GenRMScorer requires a chat/logprob Qwen-compatible engine, got {type(obj).__name__!r}"
                )
            from fast_decision_models.genrm import GenRMScorer

            return GenRMScorer(
                engine=obj, batch_size=8 if batch_size is None else batch_size
            )
        if tok is not None and hasattr(obj, "model"):
            raise TypeError(
                f"GenRMRerankFusion engine wrapper requires tokenizer.encode_chat, got {type(obj).__name__!r}"
            )
        return obj

    def _classify_decision(
        self, score: float
    ) -> Literal["high_confidence", "disambiguate", "low_confidence"]:
        if score >= self.high_confidence_threshold:
            return "high_confidence"
        if score < self.low_confidence_threshold:
            return "low_confidence"
        return "disambiguate"

    def _dedup_head_labels(
        self, head: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not self.deduplicate_labels or len(head) <= 1:
            return list(head)
        counts: dict[str, int] = {}
        for c in head:
            lbl = str(c.get("label") or c.get("id") or "document")
            counts[lbl] = counts.get(lbl, 0) + 1
        if not any(cnt > 1 for cnt in counts.values()):
            return list(head)
        prompt_head: list[dict[str, Any]] = []
        for pos, c in enumerate(head):
            lbl = str(c.get("label") or c.get("id") or "document")
            if counts[lbl] > 1:
                c_copy = dict(c)
                suffix = c.get("doc_idx", c.get("id", pos))
                c_copy["label"] = f"{lbl} [#{suffix}]"
                prompt_head.append(c_copy)
            else:
                prompt_head.append(c)
        return prompt_head

    def format_candidate_prompt(self, query: str, cand: Mapping[str, Any]) -> str:
        """Build a context-preserving verification prompt with document header and neighbors."""
        doc_label = str(cand.get("label") or cand.get("id") or "document")
        header = (
            str(cand.get("header") or "").strip()
            or str(cand.get("doc_header") or "").strip()
        )
        if self.max_header_chars > 0 and len(header) > self.max_header_chars:
            header = header[: self.max_header_chars].strip()
        prev_ctx = str(cand.get("prev_text") or "").strip()
        if self.max_neighbor_chars > 0 and len(prev_ctx) > self.max_neighbor_chars:
            prev_ctx = prev_ctx[-self.max_neighbor_chars :].strip()
        next_ctx = str(cand.get("next_text") or "").strip()
        if self.max_neighbor_chars > 0 and len(next_ctx) > self.max_neighbor_chars:
            next_ctx = next_ctx[: self.max_neighbor_chars].strip()
        passage = (
            str(cand.get("definition") or "").strip()
            or str(cand.get("text") or "").strip()
        )
        if self.max_passage_chars > 0 and len(passage) > self.max_passage_chars:
            passage = passage[: self.max_passage_chars].strip()

        parts = [f"Query: {str(query or '').strip()}", f"Document: {doc_label}"]
        if header and header != passage[: len(header)]:
            parts.append(f"Document Header Anchor:\n{header}")
        if prev_ctx:
            parts.append(f"Context Immediately Before Target:\n{prev_ctx}")
        parts.append(f"[TARGET PASSAGE]\n{passage}\n[/TARGET PASSAGE]")
        if next_ctx:
            parts.append(f"Context Immediately After Target:\n{next_ctx}")
        parts.append(
            "Question: Does [TARGET PASSAGE] directly answer, support, refute, or provide key evidence for the Query?"
        )
        return "\n\n".join(parts)

    def format_choice_candidate(self, cand: Mapping[str, Any]) -> str:
        """Build a compact context-preserving candidate block for 1-pass choice reranking."""
        doc_label = str(cand.get("label") or cand.get("id") or "document")
        if self.choice_passage_budget is not None:
            if self.choice_max_cand_chars is None:
                eff_budget = self.choice_passage_budget
            elif self.choice_max_cand_chars == 0:
                eff_budget = 0
            else:
                eff_budget = max(self.choice_max_cand_chars, self.choice_passage_budget)
        elif self.choice_max_cand_chars is not None:
            eff_budget = self.choice_max_cand_chars
        else:
            eff_budget = (
                min(self.max_passage_chars, 800) if self.max_passage_chars > 0 else 800
            )
        header = (
            str(cand.get("header") or "").strip()
            or str(cand.get("doc_header") or "").strip()
        )
        hdr_cap = (
            min(self.max_header_chars, max(120, eff_budget // 4))
            if self.max_header_chars > 0 and eff_budget > 0
            else self.max_header_chars
        )
        if hdr_cap > 0 and len(header) > hdr_cap:
            header = header[:hdr_cap].strip()
        nbr_cap = (
            min(self.max_neighbor_chars, max(80, eff_budget // 6))
            if self.max_neighbor_chars > 0 and eff_budget > 0
            else self.max_neighbor_chars
        )
        prev_ctx = str(cand.get("prev_text") or "").strip()
        if nbr_cap > 0 and len(prev_ctx) > nbr_cap:
            prev_ctx = prev_ctx[-nbr_cap:].strip()
        next_ctx = str(cand.get("next_text") or "").strip()
        if nbr_cap > 0 and len(next_ctx) > nbr_cap:
            next_ctx = next_ctx[:nbr_cap].strip()
        passage = (
            str(cand.get("definition") or "").strip()
            or str(cand.get("text") or "").strip()
        )
        if eff_budget > 0 and len(passage) > eff_budget:
            head_n = int(eff_budget * 0.65)
            tail_n = eff_budget - head_n - 15
            if tail_n > 0:
                passage = f"{passage[:head_n]}\n[...truncated...]\n{passage[-tail_n:]}"
            else:
                passage = passage[:eff_budget].strip()

        parts = [f"Document: {doc_label}"]
        if header and header != passage[: len(header)]:
            parts.append(f"Header: {header}")
        if prev_ctx:
            parts.append(f"Before: {prev_ctx}")
        parts.append(passage if passage else "(empty candidate)")
        if next_ctx:
            parts.append(f"After: {next_ctx}")
        return "\n".join(parts)

    @staticmethod
    def _normalize_choice_candidate(cand: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize a candidate mapping into raw dict fields for choice rerankers.

        Starts from a shallow non-mutating copy to preserve caller metadata (e.g. ``citation``,
        ``title``, ``section``), preserves full untruncated passage text, maps ``doc_header`` ->
        ``header`` and ``definition`` -> ``text``, and drops ``definition`` so a whitespace-only
        ``definition`` cannot shadow ``text`` in ``fast_decision_models.genrm``.
        """
        out: dict[str, Any] = dict(cand)
        raw_header = cand.get("header")
        if raw_header is None or not str(raw_header).strip():
            raw_header = cand.get("doc_header")
        if raw_header is not None and str(raw_header).strip():
            out["header"] = str(raw_header)
        else:
            out.pop("header", None)

        raw_def = cand.get("definition")
        raw_txt = cand.get("text")
        if raw_def is not None and str(raw_def).strip():
            out["text"] = str(raw_def)
        elif raw_txt is not None:
            out["text"] = str(raw_txt)
        else:
            out["text"] = ""
        out.pop("definition", None)

        for key in ("label", "doc_id", "id", "prev_text", "next_text"):
            val = out.get(key)
            if val is None or not str(val).strip():
                out.pop(key, None)
            else:
                out[key] = str(val)
        return out

    @staticmethod
    def _choice_effective_confidence(
        prob: float, *, n_candidates: int, none_prob: float | None
    ) -> float:
        """Map a (K+1)-way simplex choice probability onto pointwise-equivalent [0, 1] confidence.

        Computes the 2-way odds-equivalent probability against the mean alternative on the
        M-way simplex (exact identity at M=2, exact 0.50 at uniform 1/M) and caps by
        ``prob / (prob + none_prob)`` when a None anchor is present.
        """
        p = float(min(1.0, max(0.0, prob)))
        m_opts = max(2, int(n_candidates) + (1 if none_prob is not None else 0))
        denom = 1.0 + float(m_opts - 2) * p
        p_simplex = (float(m_opts - 1) * p) / denom if denom > 1e-12 else 0.0
        if none_prob is not None:
            np_val = float(min(1.0, max(0.0, none_prob)))
            pair_sum = p + np_val
            p_vs_none = (p / pair_sum) if pair_sum > 1e-12 else 0.0
            return float(min(p_simplex, p_vs_none))
        return float(p_simplex)

    def _finalize_scored_query(
        self,
        head: Sequence[dict[str, Any]],
        tail: Sequence[dict[str, Any]],
        probs: Sequence[float],
        *,
        eff_limit: int,
        none_prob: float | None = None,
        fwd_rev_agree: bool | None = None,
        is_choice_simplex: bool | None = None,
        abstain: bool | None = None,
        abstain_reason: str | None = None,
        calibrated_none_prob: float | None = None,
        none_log_odds: float | None = None,
    ) -> list[dict[str, Any]]:
        rerank_n = len(head)
        use_choice_simplex = (
            (self.genrm_mode == "choice" and rerank_n >= 2)
            if is_choice_simplex is None
            else bool(is_choice_simplex)
        )
        w_g = 1.0 - self.prior_weight
        choice_scale = 1.0
        if use_choice_simplex:
            max_prob = max((float(p) for p in probs), default=0.0)
            choice_scale = max(
                max_prob, float(none_prob) if none_prob is not None else 0.0
            )

        scored_head: list[tuple[float, float, int, dict[str, Any]]] = []
        for pos, (card, prob) in enumerate(zip(head, probs, strict=True)):
            prior = 1.0 - (float(pos) / float(max(1, rerank_n)))
            score_for_blend = (
                (prob / choice_scale if choice_scale > 1e-12 else 0.0)
                if use_choice_simplex
                else prob
            )
            blended = w_g * score_for_blend + self.prior_weight * prior
            if self.attach_score:
                card["layaScore"] = prob
                card["genrmScore"] = prob
            if self.attach_confidence:
                conf = (
                    self._choice_effective_confidence(
                        prob, n_candidates=rerank_n, none_prob=none_prob
                    )
                    if use_choice_simplex
                    else prob
                )
                card["rerankConfidence"] = conf
                card["rerankDecision"] = (
                    "abstain" if abstain is True else self._classify_decision(conf)
                )
                if none_prob is not None:
                    card["genrmNoneProb"] = float(none_prob)
                if fwd_rev_agree is not None:
                    card["genrmFwdRevAgree"] = bool(fwd_rev_agree)
            elif abstain is True:
                card["rerankDecision"] = "abstain"
            if abstain is not None:
                card["genrmAbstain"] = bool(abstain)
                card["genrmAbstainReason"] = (
                    str(abstain_reason) if abstain_reason is not None else None
                )
            if calibrated_none_prob is not None and math.isfinite(
                float(calibrated_none_prob)
            ):
                card["genrmCalibratedNoneProb"] = float(calibrated_none_prob)
            if none_log_odds is not None and math.isfinite(float(none_log_odds)):
                card["genrmNoneLogOdds"] = float(none_log_odds)
            scored_head.append((blended, prob, -pos, card))

        scored_head.sort(key=lambda tup: (-tup[0], -tup[1], -tup[2]))
        ordered = [tup[3] for tup in scored_head] + list(tail)
        return ordered[:eff_limit]

    def _score_yes_no_compat(
        self,
        scorer: Any,
        prompts: Sequence[str],
        *,
        system_prompt: str,
        verdict_suffix: str,
    ) -> list[float]:
        extra: dict[str, Any] = {}
        if self.batch_size is not None:
            extra["batch_size"] = self.batch_size
        raw_scores = scorer.score_yes_no_logprob(
            prompts,
            system_prompt=system_prompt,
            verdict_suffix=verdict_suffix,
            **extra,
        )
        return [
            float(min(1.0, max(0.0, s))) if math.isfinite(float(s)) else 0.5
            for s in raw_scores
        ]

    def rerank_batch(
        self,
        *,
        queries: Sequence[str],
        candidate_lists: Sequence[Sequence[Mapping[str, Any]]],
        limit: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Batch-rerank multiple queries together (enabling ``B > 8`` waves in choice & pointwise modes)."""
        if len(queries) != len(candidate_lists):
            raise ValueError(
                f"queries length ({len(queries)}) != candidate_lists length ({len(candidate_lists)})"
            )
        if not queries:
            if self.genrm_mode == "choice":
                self.last_choice_telemetry = []
            return []
        if self.genrm_mode == "pointwise" and len(queries) == 1:
            return [
                self.rerank(
                    query=queries[0], candidates=candidate_lists[0], limit=limit
                )
            ]

        q_n = len(queries)
        prepared: list[
            tuple[list[dict[str, Any]], list[dict[str, Any]], int, list[dict[str, Any]]]
        ] = []
        max_k = (
            min(self.max_rerank, 8) if self.genrm_mode == "choice" else self.max_rerank
        )
        for raw_cands in candidate_lists:
            cand_list = [dict(c) for c in raw_cands]
            eff_limit = (
                len(cand_list)
                if limit is None
                else max(0, min(int(limit), len(cand_list)))
            )
            if not cand_list or eff_limit == 0:
                prepared.append(([], [], 0, []))
                continue
            rerank_n = min(max_k, len(cand_list))
            head = cand_list[:rerank_n]
            tail = cand_list[rerank_n:]
            prepared.append((head, tail, eff_limit, cand_list))

        active_indices = [
            qi
            for qi, (head, _tail, eff_limit, _full) in enumerate(prepared)
            if head and eff_limit > 0
        ]
        outputs: list[list[dict[str, Any]]] = [[] for _ in range(q_n)]
        choice_telemetry: list[dict[str, Any]] = [
            {
                "abstain": False,
                "abstain_reason": None,
                "none_prob": None,
                "calibrated_none_prob": None,
                "none_log_odds": None,
                "fwd_rev_top1_agree": None,
                "used_dict_candidates": False,
            }
            for _ in range(q_n)
        ]
        if not active_indices:
            if self.genrm_mode == "choice":
                self.last_choice_telemetry = choice_telemetry
            return outputs

        try:
            scorer = self._wrap_if_engine(
                self._get_scorer(), batch_size=self.batch_size
            )
            if self.genrm_mode == "choice":
                rerank_choice_fn = getattr(scorer, "rerank_passages_choice", None)
                if callable(rerank_choice_fn):
                    explicit_kw, has_varkw = _inspect_choice_fn_kwargs(rerank_choice_fn)
                    use_e6tn_dicts = (
                        explicit_kw is not None and "dedup_headers" in explicit_kw
                    )
                    choice_q_indices: list[int] = []
                    choice_queries: list[str] = []
                    choice_cand_blocks: list[list[Any]] = []
                    singleton_indices: list[int] = []
                    singleton_prompts: list[str] = []

                    for qi in active_indices:
                        head = prepared[qi][0]
                        prompt_head = self._dedup_head_labels(head)
                        if len(head) == 1 and callable(
                            getattr(scorer, "score_yes_no_logprob", None)
                        ):
                            singleton_indices.append(qi)
                            singleton_prompts.append(
                                self.format_candidate_prompt(
                                    queries[qi], prompt_head[0]
                                )
                            )
                        else:
                            choice_q_indices.append(qi)
                            choice_queries.append(str(queries[qi]))
                            if use_e6tn_dicts:
                                choice_cand_blocks.append(
                                    [
                                        self._normalize_choice_candidate(c)
                                        for c in prompt_head
                                    ]
                                )
                            else:
                                choice_cand_blocks.append(
                                    [
                                        self.format_choice_candidate(c)
                                        for c in prompt_head
                                    ]
                                )

                    if choice_q_indices:
                        forwarded_abstain_tau = False
                        if use_e6tn_dicts:
                            assert explicit_kw is not None
                            eff_max_cand_chars = (
                                DEFAULT_GENRM_CHOICE_MAX_CAND_CHARS
                                if self.choice_max_cand_chars is None
                                else self.choice_max_cand_chars
                            )
                            choice_kwargs: dict[str, Any] = {
                                "dedup_headers": self.choice_dedup_headers,
                            }
                            optional_choice_kwargs: list[tuple[str, Any]] = [
                                ("include_none", self.include_none),
                                ("two_order", self.two_order),
                                ("batch_size", self.batch_size),
                                ("max_cand_chars", eff_max_cand_chars),
                                ("system_prompt", self.system_prompt),
                                ("verdict_suffix", self.verdict_suffix),
                                ("rubric", self.rubric),
                            ]
                            if self.choice_passage_budget is not None:
                                optional_choice_kwargs.append(
                                    ("passage_budget", self.choice_passage_budget)
                                )
                            if self.abstain_none_tau is not None:
                                optional_choice_kwargs.append(
                                    ("abstain_none_tau", self.abstain_none_tau)
                                )
                            for kw_name, kw_val in optional_choice_kwargs:
                                if has_varkw or kw_name in explicit_kw:
                                    choice_kwargs[kw_name] = kw_val
                                    if kw_name == "abstain_none_tau":
                                        forwarded_abstain_tau = True
                            choice_results = rerank_choice_fn(
                                choice_queries,
                                choice_cand_blocks,
                                **choice_kwargs,
                            )
                        else:
                            legacy_choice_kwargs: list[tuple[str, Any]] = [
                                ("include_none", self.include_none),
                                ("two_order", self.two_order),
                                ("batch_size", self.batch_size),
                                ("max_cand_chars", 0),
                                ("system_prompt", self.system_prompt),
                                ("verdict_suffix", self.verdict_suffix),
                                ("rubric", self.rubric),
                            ]
                            if explicit_kw is None or has_varkw:
                                legacy_kw = dict(legacy_choice_kwargs)
                            else:
                                legacy_kw = {
                                    kw_name: kw_val
                                    for kw_name, kw_val in legacy_choice_kwargs
                                    if kw_name in explicit_kw
                                }
                            choice_results = rerank_choice_fn(
                                choice_queries,
                                choice_cand_blocks,
                                **legacy_kw,
                            )
                        if len(choice_results) != len(choice_q_indices):
                            raise ValueError(
                                f"GenRM choice reranker returned {len(choice_results)} results for {len(choice_q_indices)} queries"
                            )
                        for qi, res in zip(
                            choice_q_indices, choice_results, strict=True
                        ):
                            head, tail, eff_limit, _full = prepared[qi]
                            if len(res.scores) != len(head):
                                raise ValueError(
                                    f"GenRM returned {len(res.scores)} scores for {len(head)} candidates"
                                )
                            probs = [
                                float(min(1.0, max(0.0, s)))
                                if math.isfinite(float(s))
                                else 0.5
                                for s in res.scores
                            ]
                            raw_abstain = getattr(res, "abstain", None)
                            eff_abstain: bool | None = (
                                bool(raw_abstain) if raw_abstain is not None else None
                            )
                            raw_reason = getattr(res, "abstain_reason", None)
                            eff_reason: str | None = (
                                str(raw_reason) if raw_reason is not None else None
                            )
                            raw_cal_none = getattr(res, "calibrated_none_prob", None)
                            eff_cal_none: float | None = (
                                float(raw_cal_none)
                                if raw_cal_none is not None
                                and math.isfinite(float(raw_cal_none))
                                else None
                            )
                            raw_log_odds = getattr(res, "none_log_odds", None)
                            eff_log_odds: float | None = (
                                float(raw_log_odds)
                                if raw_log_odds is not None
                                and math.isfinite(float(raw_log_odds))
                                else None
                            )
                            raw_none_prob = getattr(res, "none_prob", None)
                            eff_none_prob: float | None = (
                                float(raw_none_prob)
                                if raw_none_prob is not None
                                and math.isfinite(float(raw_none_prob))
                                else None
                            )
                            raw_agree = getattr(res, "fwd_rev_top1_agree", None)
                            eff_agree: bool | None = (
                                bool(raw_agree) if raw_agree is not None else None
                            )
                            if self.abstain_none_tau is not None and (
                                eff_abstain is None or not forwarded_abstain_tau
                            ):
                                eff_cal_val = (
                                    eff_cal_none
                                    if eff_cal_none is not None
                                    else eff_none_prob
                                )
                                if eff_cal_val is not None:
                                    eff_cal_none = float(eff_cal_val)
                                    eff_abstain = bool(
                                        eff_cal_none >= self.abstain_none_tau
                                    )
                                    eff_reason = (
                                        "high_none_prob" if eff_abstain else None
                                    )
                            choice_telemetry[qi] = {
                                "abstain": bool(eff_abstain)
                                if eff_abstain is not None
                                else False,
                                "abstain_reason": eff_reason,
                                "none_prob": eff_none_prob,
                                "calibrated_none_prob": eff_cal_none,
                                "none_log_odds": eff_log_odds,
                                "fwd_rev_top1_agree": eff_agree,
                                "used_dict_candidates": use_e6tn_dicts,
                            }
                            outputs[qi] = self._finalize_scored_query(
                                head,
                                tail,
                                probs,
                                eff_limit=eff_limit,
                                none_prob=eff_none_prob,
                                fwd_rev_agree=eff_agree,
                                is_choice_simplex=True,
                                abstain=eff_abstain,
                                abstain_reason=eff_reason,
                                calibrated_none_prob=eff_cal_none,
                                none_log_odds=eff_log_odds,
                            )

                    if singleton_indices:
                        s_probs = self._score_yes_no_compat(
                            scorer,
                            singleton_prompts,
                            system_prompt=DEFAULT_GENRM_RERANK_SYSTEM,
                            verdict_suffix="Relevant (Yes or No):",
                        )
                        for qi, prob in zip(singleton_indices, s_probs, strict=True):
                            head, tail, eff_limit, _full = prepared[qi]
                            s_none_prob: float | None = None
                            s_cal_none: float | None = None
                            s_log_odds: float | None = None
                            s_abstain: bool | None = None
                            s_reason: str | None = None
                            if self.abstain_none_tau is not None:
                                s_none_prob = float(
                                    min(1.0, max(0.0, 1.0 - float(prob)))
                                )
                                s_cal_none = s_none_prob
                                p_clamped = min(1.0 - 1e-12, max(1e-12, s_none_prob))
                                s_log_odds = math.log(p_clamped / (1.0 - p_clamped))
                                s_abstain = bool(s_none_prob >= self.abstain_none_tau)
                                s_reason = "high_none_prob" if s_abstain else None
                            choice_telemetry[qi] = {
                                "abstain": bool(s_abstain)
                                if s_abstain is not None
                                else False,
                                "abstain_reason": s_reason,
                                "none_prob": s_none_prob,
                                "calibrated_none_prob": s_cal_none,
                                "none_log_odds": s_log_odds,
                                "fwd_rev_top1_agree": None,
                                "used_dict_candidates": False,
                            }
                            outputs[qi] = self._finalize_scored_query(
                                head,
                                tail,
                                [prob],
                                eff_limit=eff_limit,
                                none_prob=s_none_prob,
                                is_choice_simplex=False,
                                abstain=s_abstain,
                                abstain_reason=s_reason,
                                calibrated_none_prob=s_cal_none,
                                none_log_odds=s_log_odds,
                            )
                    self.last_choice_telemetry = choice_telemetry
                elif callable(scorer):
                    for qi in active_indices:
                        head, tail, eff_limit, _full = prepared[qi]
                        prompt_head = self._dedup_head_labels(head)
                        raw_scores = scorer(queries[qi], prompt_head)
                        if len(raw_scores) != len(head):
                            raise ValueError(
                                f"GenRM returned {len(raw_scores)} scores for {len(head)} candidates"
                            )
                        probs = [
                            float(min(1.0, max(0.0, s)))
                            if math.isfinite(float(s))
                            else 0.5
                            for s in raw_scores
                        ]
                        outputs[qi] = self._finalize_scored_query(
                            head, tail, probs, eff_limit=eff_limit
                        )
                    self.last_choice_telemetry = choice_telemetry
                else:
                    raise TypeError(
                        f"GenRMScorer (rerank_passages_choice) / callable expected for genrm_mode='choice', "
                        f"got {type(scorer).__name__!r}"
                    )
            else:
                if callable(getattr(scorer, "score_yes_no_logprob", None)):
                    flat_prompts: list[str] = []
                    spans: list[tuple[int, int, int]] = []
                    for qi in active_indices:
                        head = prepared[qi][0]
                        prompt_head = self._dedup_head_labels(head)
                        p0 = len(flat_prompts)
                        flat_prompts.extend(
                            self.format_candidate_prompt(queries[qi], c)
                            for c in prompt_head
                        )
                        spans.append((qi, p0, len(flat_prompts)))
                    flat_probs = self._score_yes_no_compat(
                        scorer,
                        flat_prompts,
                        system_prompt=self.system_prompt,
                        verdict_suffix=self.verdict_suffix,
                    )
                    if len(flat_probs) != len(flat_prompts):
                        raise ValueError(
                            f"GenRM returned {len(flat_probs)} scores for {len(flat_prompts)} prompts"
                        )
                    for qi, p0, p1 in spans:
                        head, tail, eff_limit, _full = prepared[qi]
                        outputs[qi] = self._finalize_scored_query(
                            head, tail, flat_probs[p0:p1], eff_limit=eff_limit
                        )
                elif callable(scorer):
                    for qi in active_indices:
                        head, tail, eff_limit, _full = prepared[qi]
                        prompt_head = self._dedup_head_labels(head)
                        raw_scores = scorer(queries[qi], prompt_head)
                        if len(raw_scores) != len(head):
                            raise ValueError(
                                f"GenRM returned {len(raw_scores)} scores for {len(head)} candidates"
                            )
                        probs = [
                            float(min(1.0, max(0.0, s)))
                            if math.isfinite(float(s))
                            else 0.5
                            for s in raw_scores
                        ]
                        outputs[qi] = self._finalize_scored_query(
                            head, tail, probs, eff_limit=eff_limit
                        )
                else:
                    raise TypeError(
                        f"GenRMScorer / callable expected for GenRMRerankFusion, got {type(scorer).__name__!r}"
                    )
        except Exception:
            if self.genrm_mode == "choice":
                self.last_choice_telemetry = []
            if not self.fallback_on_error:
                raise
            for qi in active_indices:
                _head, _tail, eff_limit, full = prepared[qi]
                outputs[qi] = full[:eff_limit]
            return outputs

        return outputs

    def rerank(
        self,
        *,
        query: str,
        candidates: Sequence[Mapping[str, Any]],
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score up to ``max_rerank`` candidates with GenRM and return cards sorted descending."""
        if self.genrm_mode == "choice":
            return self.rerank_batch(
                queries=[query], candidate_lists=[candidates], limit=limit
            )[0]

        cand_list = [dict(c) for c in candidates]
        if not cand_list:
            return []
        eff_limit = (
            len(cand_list) if limit is None else max(0, min(int(limit), len(cand_list)))
        )
        if eff_limit == 0:
            return []

        rerank_n = min(self.max_rerank, len(cand_list))
        head = cand_list[:rerank_n]
        tail = cand_list[rerank_n:]

        try:
            scorer = self._wrap_if_engine(
                self._get_scorer(), batch_size=self.batch_size
            )
            prompt_head = self._dedup_head_labels(head)
            if callable(getattr(scorer, "score_yes_no_logprob", None)):
                prompts = [self.format_candidate_prompt(query, c) for c in prompt_head]
                probs = self._score_yes_no_compat(
                    scorer,
                    prompts,
                    system_prompt=self.system_prompt,
                    verdict_suffix=self.verdict_suffix,
                )
            elif callable(scorer):
                raw_scores = scorer(query, prompt_head)
                probs = [
                    float(min(1.0, max(0.0, s))) if math.isfinite(float(s)) else 0.5
                    for s in raw_scores
                ]
            else:
                raise TypeError(
                    f"GenRMScorer / callable expected for GenRMRerankFusion, got {type(scorer).__name__!r}"
                )
            if len(probs) != len(head):
                raise ValueError(
                    f"GenRM returned {len(probs)} scores for {len(head)} candidates"
                )
        except Exception:
            if not self.fallback_on_error:
                raise
            return cand_list[:eff_limit]

        return self._finalize_scored_query(head, tail, probs, eff_limit=eff_limit)

    def close(self) -> None:
        sc = self._scorer
        owns = self._owns_scorer
        self._scorer = None
        self._owns_scorer = False
        if owns and sc is not None:
            close_fn = getattr(sc, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> GenRMRerankFusion:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class HybridRetrievalPipeline:
    """Combine lexical and dense hits with optional passage reranking."""

    def __init__(
        self,
        *,
        dense_index,
        bm25_index,
        doc_texts=None,
        doc_ids=None,
        doc_titles=None,
        doc_headers=None,
        reranker=None,
        reranker_factory=None,
        fusion_mode="tmm_cc",
        rerank_margin_threshold=None,
        genrm_mode="pointwise",
        genrm_include_none=True,
        genrm_two_order=False,
        genrm_batch_size=8,
        rerank_prior_weight=0.25,
        rerank_fallback_on_error=False,
        max_passage_chars=1024,
        query_vector_space=None,
        rerank_top_k=16,
        neighbor_context_chars=0,
        allow_hybrid_r1_agree_bypass=False,
    ):
        self._num_docs = dense_index.num_docs
        if bm25_index.num_docs != self._num_docs:
            raise ValueError("Document counts differ")
        for key, value in (
            ("doc_texts", doc_texts),
            ("doc_ids", doc_ids),
            ("doc_titles", doc_titles),
            ("doc_headers", doc_headers),
        ):
            if isinstance(value, Sized) and len(value) != self._num_docs:
                raise ValueError(f"{key} length must match index")
        self.dense_index, self.bm25_index = dense_index, bm25_index
        self.doc_texts = tuple(doc_texts) if isinstance(doc_texts, list) else doc_texts
        self.doc_ids = (
            doc_ids if doc_ids is not None else _DefaultDocIds(self._num_docs)
        )
        self.doc_titles, self.doc_headers = doc_titles, doc_headers
        self.fusion_mode = fusion_mode
        self.query_vector_space = query_vector_space
        self.rerank_top_k = _validate_positive_int(rerank_top_k, "rerank_top_k")
        self.neighbor_context_chars = neighbor_context_chars
        self.rerank_margin_threshold = rerank_margin_threshold
        self.allow_hybrid_r1_agree_bypass = allow_hybrid_r1_agree_bypass
        if genrm_mode not in VALID_GENRM_MODES:
            raise ValueError(f"Unsupported genrm_mode {genrm_mode!r}")
        self.genrm_mode = genrm_mode
        self.rerank_prior_weight = _validate_finite_nonneg(rerank_prior_weight, "rerank_prior_weight")
        if self.rerank_prior_weight > 1:
            raise ValueError("rerank_prior_weight must be in [0, 1]")
        self.rerank_fallback_on_error = bool(rerank_fallback_on_error)
        self.genrm_include_none = bool(genrm_include_none)
        self.genrm_two_order = bool(genrm_two_order)
        self.genrm_batch_size = _validate_positive_int(genrm_batch_size, "genrm_batch_size")
        self.max_passage_chars = _validate_positive_int(max_passage_chars, "max_passage_chars")
        self._reranker_factory = reranker_factory
        self._owns_reranker = False
        self._reranker = self._wrap_reranker(reranker) if reranker is not None else None

    @classmethod
    def from_corpus(
        cls,
        doc_texts,
        *,
        dense_index=None,
        vectors=None,
        bm25_index=None,
        cpu_backend="auto",
        **kwargs,
    ):
        if dense_index is None:
            dense_index = (
                vectors
                if isinstance(vectors, CompactRetrievalIndex)
                else CompactRetrievalIndex(vectors, cpu_backend=cpu_backend)
            )
        if bm25_index is None:
            bm25_index = BM25Index(doc_texts, cpu_backend=cpu_backend)
        return cls(
            dense_index=dense_index,
            bm25_index=bm25_index,
            doc_texts=doc_texts,
            **kwargs,
        )

    def search_detailed(
        self,
        queries,
        query_vecs=None,
        *,
        k=10,
        mode="auto",
        fusion_mode=None,
        query_vector_space=None,
        dense_top_k=None,
        bm25_top_k=None,
        allow_mask=None,
        allow_ids=None,
        rerank_top_k=None,
    ):
        k = _validate_positive_int(k, "k")
        single = isinstance(queries, str)
        texts = [queries] if single else list(queries)
        if mode == "auto":
            mode = "bm25" if query_vecs is None else "hybrid"
        if mode not in (
            "dense",
            "bm25",
            "hybrid",
            "dense_rerank",
            "hybrid_rerank",
            "maxsim",
        ):
            raise ValueError("Unknown retrieval mode")
        fm = fusion_mode or self.fusion_mode
        if fm not in VALID_FUSION_MODES:
            raise ValueError("Unknown fusion mode")
        rr_k = rerank_top_k or self.rerank_top_k
        pool_size = max(k, rr_k if mode.endswith("_rerank") else k)
        words, allowed = _resolve_allow_filter(allow_ids, allow_mask, self.num_docs)
        mask = (
            _unpack_bm25_allow_bitset(words, self.num_docs)
            if words is not None
            else None
        )
        dense, lexical = None, None
        if mode != "bm25":
            qs = np.atleast_2d(query_vecs)
            if query_vecs is None or len(qs) != len(texts):
                raise ValueError("One query vector is required per query.")
            dense = self.dense_index.search(
                qs,
                k=dense_top_k or max(pool_size, 64),
                query_vector_space=query_vector_space or self.query_vector_space,
                allow_ids=allowed,
            )
        if mode == "bm25" or mode.startswith("hybrid"):
            lexical = self._search_bm25_stage(
                texts,
                k=bm25_top_k or max(pool_size, 64),
                positive_only=mode != "bm25",
                agg=None,
                hybrid_alpha=None,
                allowed_docs=allowed,
                allow_bitset=words,
            )
        results = []
        pending = []
        for i, text in enumerate(texts):

            def ranks(pair):
                if pair is None:
                    return {}
                return {
                    int(doc): (rank, float(sc))
                    for rank, (doc, sc) in enumerate(zip(pair[0][i], pair[1][i]), 1)
                    if doc >= 0
                }

            dr, br = ranks(dense), ranks(lexical)
            if dense is not None and lexical is not None:
                pairs = [(ids[i], scores[i]) for ids, scores in (dense, lexical)]
                pool = (
                    rrf_fuse([ids for ids, _ in pairs])
                    if fm == "rrf"
                    else tmm_cc_fuse(pairs)
                )
            else:
                pool = [(doc, val[1]) for doc, val in (dr or br).items()]
            bypass = (
                self.allow_hybrid_r1_agree_bypass
                and dr
                and br
                and next(iter(dr)) == next(iter(br))
            )
            if self.rerank_margin_threshold is not None and len(pool) > 1:
                bypass = (
                    bypass or pool[0][1] - pool[1][1] >= self.rerank_margin_threshold
                )
            if mode.endswith("_rerank") and pool and not bypass:
                rr = self._get_reranker()
                if rr is None or self.doc_texts is None:
                    raise ValueError("Passage reranking requires text and a reranker.")
                pending.append((i, text, pool, dr, br))
                hits = []
            else:
                hits = [
                    HybridSearchHit(
                        doc_idx=int(di),
                        doc_id=self.doc_ids[di],
                        score=float(sc),
                        rrf_score=float(sc),
                        dense_score=dr[di][1] if di in dr else None,
                        dense_rank=dr[di][0] if di in dr else None,
                        bm25_score=br[di][1] if di in br else None,
                        bm25_rank=br[di][0] if di in br else None,
                        fusion_mode=fm if mode.startswith("hybrid") else None,
                    )
                    for di, sc in pool[:k]
                ]
            results.append(hits)
        if pending:
            # Submit only the rows that need reranking and restore the original request order.
            candidate_lists = [
                self._build_laya_candidates(
                    [int(doc) for doc, _ in pool[:rr_k]],
                    deduplicate_labels=False,
                    global_bool_mask=mask,
                )
                for _, _, pool, _, _ in pending
            ]
            queries = [text for _, text, _, _, _ in pending]
            if isinstance(rr, GenRMRerankFusion):
                batches = rr.rerank_batch(queries=queries, candidate_lists=candidate_lists, limit=rr_k)
            else:
                batches = [
                    rr.rerank(query=query, candidates=cards, limit=len(cards))
                    for query, cards in zip(queries, candidate_lists, strict=True)
                ]
            for (i, _, pool, dr, br), cards in zip(pending, batches, strict=True):
                _, _, results[i] = self._finalize_reranked_cards(
                    reranked_cards=cards, restricted=mask is not None, pool_scores=pool,
                    eff_k=k, eff_rr_k=rr_k, reranker=rr,
                    w_laya=1.0 - self.rerank_prior_weight, w_prior=self.rerank_prior_weight,
                    d_rank_map=dr, b_rank_map=br, collect_details=True,
                )
        return results[0] if single else results

    def search(self, queries, query_vecs=None, *, k=10, **kwargs):
        single = isinstance(queries, str)
        rows = self.search_detailed(
            [queries] if single else queries, query_vecs, k=k, **kwargs
        )
        ids = np.full((len(rows), k), -1, np.int32)
        scores = np.full((len(rows), k), -np.inf, np.float32)
        for i, row in enumerate(rows):
            for j, hit in enumerate(row):
                ids[i, j], scores[i, j] = hit.doc_idx, hit.score
        return (ids[0], scores[0]) if single else (ids, scores)

    def _wrap_reranker(self, obj: Any, *, owns_backend: bool = False) -> Any:
        if _is_laya_reranker_instance(obj):
            return obj
        if (
            (
                callable(getattr(obj, "rerank_passages_choice", None))
                or callable(getattr(obj, "score_yes_no_logprob", None))
            )
            and not callable(getattr(obj, "score_noul_batch", None))
            and not callable(getattr(obj, "score_choice_batch", None))
        ):
            genrm_kwargs: dict[str, Any] = {
                "max_rerank": min(self.rerank_top_k, 8)
                if self.genrm_mode == "choice"
                else self.rerank_top_k,
                "prior_weight": (
                    min(self.rerank_prior_weight, 0.10)
                    if self.genrm_mode == "choice"
                    else self.rerank_prior_weight
                ),
                "deduplicate_labels": False,
                "attach_score": True,
                "attach_confidence": True,
                "fallback_on_error": self.rerank_fallback_on_error,
                "genrm_mode": self.genrm_mode,
                "include_none": self.genrm_include_none,
                "two_order": self.genrm_two_order,
                "batch_size": self.genrm_batch_size,
            }
            if owns_backend:
                return GenRMRerankFusion(scorer_factory=lambda: obj, **genrm_kwargs)
            return GenRMRerankFusion(obj, **genrm_kwargs)
        kwargs: dict[str, Any] = {
            "max_rerank": self.rerank_top_k,
            "prior_weight": self.rerank_prior_weight,
            "deduplicate_labels": False,
            "attach_score": True,
            "max_definition_chars": self.max_passage_chars,
            "max_broader": 0,
            "max_label_chars": 80,
            "fallback_on_error": self.rerank_fallback_on_error,
            "attach_confidence": True,
        }
        if owns_backend:
            return LayaRerankFusion(backend_factory=lambda: obj, **kwargs)
        return LayaRerankFusion(obj, **kwargs)

    def _get_reranker(self) -> Any | None:
        if self._reranker is not None:
            return self._reranker
        if self._reranker_factory is None:
            return None
        created = self._reranker_factory()
        wrapped = self._wrap_reranker(created, owns_backend=True)
        self._reranker = wrapped
        self._owns_reranker = True
        return wrapped

    @property
    def num_docs(self) -> int:
        return self._num_docs

    def _search_bm25_stage(
        self,
        q_list: list[str],
        *,
        k: int,
        positive_only: bool,
        agg: WindowAgg | None,
        hybrid_alpha: float | None,
        allowed_docs: np.ndarray | None,
        allow_bitset: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if allowed_docs is None or int(allowed_docs.size) == self.num_docs:
            return self.bm25_index.search(
                q_list,
                k=k,
                positive_only=positive_only,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
            )
        q_n = len(q_list)
        if q_n == 0 or int(allowed_docs.size) == 0:
            return (
                np.full((q_n, k), -1, dtype=np.int32),
                np.full((q_n, k), np.float32(-1e30), dtype=np.float32),
            )
        eff_bitset = (
            allow_bitset
            if allow_bitset is not None
            else pack_allow_bitset(allowed_docs, self.num_docs)
        )
        return self.bm25_index.search(
            q_list,
            k=k,
            positive_only=positive_only,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            allow_bitset=eff_bitset,
        )

    def _get_doc_text(self, doc_idx: int) -> str:
        texts = self.doc_texts
        assert texts is not None
        idx = int(doc_idx)
        if isinstance(texts, MmapTextStore):
            return texts[idx]
        if callable(texts):
            return str(texts(idx))
        return texts[idx]

    def _build_laya_candidates(
        self,
        doc_indices: Sequence[int],
        *,
        deduplicate_labels: bool,
        global_bool_mask: np.ndarray | None,
    ) -> list[dict[str, Any]]:
        assert self.doc_texts is not None
        n_docs = self._num_docs

        def can_attach(target: int, neighbor: int) -> bool:
            if global_bool_mask is None:
                if self.doc_titles is not None:
                    return self.doc_titles[neighbor] == self.doc_titles[target]
                return (
                    self.doc_ids[neighbor].partition("#")[0]
                    == self.doc_ids[target].partition("#")[0]
                )

            if not global_bool_mask[neighbor]:
                return False
            if (
                self.doc_titles is not None
                and self.doc_titles[neighbor] != self.doc_titles[target]
            ):
                return False
            # Only strip a final numeric chunk number. Keep versions such as report#v2.
            doc_id = self.doc_ids[target]
            other_id = self.doc_ids[neighbor]
            if doc_id == other_id:
                return bool(doc_id.strip())
            source, _, chunk = doc_id.rpartition("#")
            other_source, _, other_chunk = other_id.rpartition("#")
            return (
                bool(source.strip())
                and source == other_source
                and chunk.isdecimal()
                and other_chunk.isdecimal()
            )

        candidates: list[dict[str, Any]] = []
        for doc_idx in doc_indices:
            if global_bool_mask is not None and not global_bool_mask[doc_idx]:
                raise ValueError("Rerank candidate outside the allowed document set")
            doc_id = self.doc_ids[doc_idx]
            title = self.doc_titles[doc_idx] if self.doc_titles is not None else doc_id
            if deduplicate_labels:
                label = f"{title} [#{doc_idx}]"
            else:
                label = title
            card: dict[str, Any] = {
                "id": doc_id,
                "doc_idx": int(doc_idx),
                "label": label,
                "definition": self._get_doc_text(doc_idx),
            }
            if self.doc_headers is not None:
                card["header"] = self.doc_headers[doc_idx]
            if self.neighbor_context_chars > 0:
                if doc_idx > 0 and can_attach(doc_idx, doc_idx - 1):
                    card["prev_text"] = self._get_doc_text(doc_idx - 1)[
                        -self.neighbor_context_chars :
                    ]
                if doc_idx + 1 < n_docs and can_attach(doc_idx, doc_idx + 1):
                    card["next_text"] = self._get_doc_text(doc_idx + 1)[
                        : self.neighbor_context_chars
                    ]
            candidates.append(card)
        return candidates

    def _finalize_reranked_cards(
        self,
        *,
        reranked_cards: Sequence[Mapping[str, Any]],
        restricted: bool,
        pool_scores: Sequence[tuple[int, float]],
        eff_k: int,
        eff_rr_k: int,
        reranker: Any,
        w_laya: float,
        w_prior: float,
        d_rank_map: Mapping[int, tuple[int, float]],
        b_rank_map: Mapping[int, tuple[int, float]],
        collect_details: bool,
    ) -> tuple[list[int], list[float], list[HybridSearchHit]]:
        rerank_pool = [int(di) for di, _ in pool_scores[:eff_rr_k]]
        tail_pool = [int(di) for di, _ in pool_scores[eff_rr_k:]]
        base_score_map = {int(di): float(sc) for di, sc in pool_scores}
        pos_by_doc = {di: pos for pos, di in enumerate(rerank_pool)}
        m = len(rerank_pool)

        seen_docs: set[int] = set()
        reranked_head: list[tuple[int, float | None, str | None, float]] = []
        max_tail_sc = max((base_score_map[di] for di in tail_pool), default=0.0)
        head_offset = max_tail_sc + 1.0
        is_genrm = isinstance(reranker, GenRMRerankFusion)
        is_genrm_choice = (
            is_genrm and getattr(reranker, "genrm_mode", "pointwise") == "choice"
        )
        has_any_scored = any(
            card.get("layaScore") is not None for card in reranked_cards
        )
        choice_scale = 1.0
        if is_genrm_choice:
            max_choice_p = max(
                (
                    float(card["layaScore"])
                    for card in reranked_cards
                    if card.get("layaScore") is not None
                ),
                default=0.0,
            )
            max_none_p = max(
                (
                    float(card["genrmNoneProb"])
                    for card in reranked_cards
                    if card.get("genrmNoneProb") is not None
                ),
                default=0.0,
            )
            choice_scale = max(max_choice_p, max_none_p)
        s1_vals = [float(sc) for _, sc in pool_scores[:eff_rr_k]]
        s1_min = min(s1_vals, default=0.0)
        s1_span = max(1e-6, max(s1_vals, default=0.0) - s1_min)

        for card in reranked_cards:
            di = int(card["doc_idx"])
            if restricted and di not in pos_by_doc:
                raise ValueError(
                    "Reranker returned an ID outside the rerank candidate pool"
                )
            if di in seen_docs:
                continue
            seen_docs.add(di)
            laya_sc_raw = card.get("layaScore")
            laya_sc = float(laya_sc_raw) if laya_sc_raw is not None else None
            decision = card.get("rerankDecision")
            if decision == "exact":
                mono_sc = head_offset + 2.0
            elif laya_sc is not None:
                orig_pos = pos_by_doc.get(di, m)
                if is_genrm:
                    prior = (base_score_map[di] - s1_min) / s1_span
                else:
                    prior = 1.0 - (float(orig_pos) / float(max(1, m)))
                score_term = (
                    (laya_sc / choice_scale if choice_scale > 1e-12 else 0.0)
                    if is_genrm_choice
                    else laya_sc
                )
                blended = w_laya * score_term + w_prior * prior
                mono_sc = head_offset + blended
            elif is_genrm and has_any_scored:
                mono_sc = base_score_map[di]
            else:
                mono_sc = head_offset + (1.0 / float(1 + len(reranked_head)))
            reranked_head.append(
                (di, laya_sc, str(decision) if decision is not None else None, mono_sc)
            )
        if is_genrm:
            reranked_head.sort(
                key=lambda tup: (-tup[3], -(tup[1] if tup[1] is not None else -1.0))
            )

        for di in rerank_pool:
            if di not in seen_docs:
                seen_docs.add(di)
                reranked_head.append((di, None, None, base_score_map[di]))

        combined: list[tuple[int, float | None, str | None, float]] = list(
            reranked_head
        )
        for di in tail_pool:
            if di not in seen_docs:
                seen_docs.add(di)
                combined.append((di, None, None, base_score_map[di]))

        take = min(eff_k, len(combined))
        out_ids: list[int] = []
        out_scs: list[float] = []
        hits: list[HybridSearchHit] = []
        prev_sc = float("inf")
        for pos in range(take):
            di, laya_sc, decision, mono_sc = combined[pos]
            safe_sc = min(prev_sc, mono_sc)
            prev_sc = safe_sc
            out_ids.append(di)
            out_scs.append(safe_sc)
            if collect_details:
                d_info = d_rank_map.get(di)
                b_info = b_rank_map.get(di)
                hits.append(
                    HybridSearchHit(
                        doc_idx=di,
                        doc_id=self.doc_ids[di],
                        score=float(safe_sc),
                        rrf_score=base_score_map[di],
                        dense_score=d_info[1] if d_info is not None else None,
                        dense_rank=d_info[0] if d_info is not None else None,
                        bm25_score=b_info[1] if b_info is not None else None,
                        bm25_rank=b_info[0] if b_info is not None else None,
                        laya_score=laya_sc,
                        rerank_decision=decision,
                    )
                )
        return out_ids, out_scs, hits

    def close(self) -> None:
        """Close any lazily instantiated reranker owned by this pipeline."""
        reranker = self._reranker
        owns = self._owns_reranker
        self._reranker = None
        self._owns_reranker = False
        if owns and reranker is not None:
            close_fn = getattr(reranker, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> HybridRetrievalPipeline:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
