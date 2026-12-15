"""Numpy-only CSR learned-sparse inverted index and candidate rerank fusion (`SparseInvertedIndex`, `SparseRerankFusion`).

Designed for SPLADE / SPARSEUP-v2 learned-sparse postings (e.g., 50,370-term vocabulary,
256 doc terms / 64 query terms), reusing `fast_search.backends.cpu`'s native C++17 CSR
postings scorer (`fast_cpu_bm25_topk_filtered`) with an exact pure-NumPy fallback.

Zero `mlx`, `torch`, `tokenizers`, or `fast_shared` dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
import stat
import struct
from typing import Any

import numpy as np

from .backends.cpu import get_cpu_bm25_lib, pack_allow_bitset

_SPARSE_FILE_MAGIC = b"FSSP0001"
_SPARSE_HEADER_STRUCT = struct.Struct("<8sIIIQQ")  # 36 bytes -> padded to 64 bytes
_SPARSE_HEADER_BYTES = 64
_SPARSE_FORMAT_VERSION = 1


def _open_regular_nofollow(path: str | Path) -> tuple[Any, int]:
    """Open a regular file read-only while rejecting symlinks (`O_NOFOLLOW`) and non-regular files."""
    in_path = Path(path)
    if in_path.is_symlink():
        raise ValueError(f"Refusing to open symlink sparse index path: {in_path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(in_path), flags)
    except OSError as exc:
        if in_path.is_symlink():
            raise ValueError(f"Refusing to open symlink sparse index path: {in_path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing to open non-regular sparse index path: {in_path}")
        fp = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    return fp, int(st.st_size)


def _canonicalize_terms(
    terms: Sequence[tuple[int, float]] | Mapping[int, float],
    *,
    vocab_size: int | None = None,
    max_terms: int | None = None,
) -> list[tuple[int, float]]:
    """Validate and canonicalize `(term_id, weight)` pairs.

    Keeps strictly positive finite weights, deduplicates by keeping the maximum weight per
    `term_id`, caps to `max_terms` by `(-weight, term_id)`, and returns sorted by `term_id`.
    """
    items = terms.items() if isinstance(terms, Mapping) else terms
    dedup: dict[int, float] = {}
    for raw_tid, raw_w in items:
        if isinstance(raw_tid, (bool, np.bool_)):
            raise ValueError(f"term_id must be an integer, got {raw_tid!r}")
        tid = int(raw_tid)
        w = float(raw_w)
        if not math.isfinite(w):
            raise ValueError(f"Sparse term weight must be finite, got {raw_w!r} for term {tid}")
        if w <= 0.0:
            continue
        if tid < 0:
            raise ValueError(f"term_id must be non-negative, got {tid}")
        if vocab_size is not None and tid >= vocab_size:
            continue
        prev = dedup.get(tid)
        if prev is None or w > prev:
            dedup[tid] = w
    if not dedup:
        return []
    pairs = list(dedup.items())
    if max_terms is not None:
        if max_terms <= 0:
            return []
        if len(pairs) > max_terms:
            pairs.sort(key=lambda item: (-item[1], item[0]))
            pairs = pairs[:max_terms]
    pairs.sort(key=lambda item: item[0])
    return pairs


def _pack_query_csr(
    queries: Sequence[Sequence[tuple[int, float]] | Mapping[int, float]],
    *,
    vocab_size: int,
    max_terms_per_query: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_count = len(queries)
    offsets = np.zeros(q_count + 1, dtype=np.int64)
    tids_list: list[int] = []
    weights_list: list[float] = []
    pos = 0
    for qi, q_terms in enumerate(queries):
        canon = _canonicalize_terms(q_terms, vocab_size=vocab_size, max_terms=max_terms_per_query)
        for tid, w in canon:
            tids_list.append(tid)
            weights_list.append(w)
        pos += len(canon)
        offsets[qi + 1] = pos
    q_tids = np.asarray(tids_list, dtype=np.int32)
    q_weights = np.asarray(weights_list, dtype=np.float32)
    return offsets, q_tids, q_weights


@dataclass
class SparseInvertedIndex:
    """Compact CSR inverted index for learned-sparse (SPLADE / SPARSEUP-v2) scoring & reranking."""

    term_offsets: np.ndarray  # int64[vocab_size + 1]
    posting_doc_ids: np.ndarray  # int32[nnz]
    posting_weights: np.ndarray  # float32[nnz]
    num_docs: int
    vocab_size: int
    _mmap_buf: Any | None = None

    def __post_init__(self) -> None:
        self.term_offsets = np.ascontiguousarray(self.term_offsets, dtype=np.int64)
        self.posting_doc_ids = np.ascontiguousarray(self.posting_doc_ids, dtype=np.int32)
        self.posting_weights = np.ascontiguousarray(self.posting_weights, dtype=np.float32)
        self.num_docs = int(self.num_docs)
        self.vocab_size = int(self.vocab_size)
        if self.num_docs < 0 or self.vocab_size < 0:
            raise ValueError(f"num_docs ({self.num_docs}) and vocab_size ({self.vocab_size}) must be >= 0")
        if self.term_offsets.ndim != 1 or self.term_offsets.shape[0] != self.vocab_size + 1:
            raise ValueError(
                f"term_offsets shape {self.term_offsets.shape} does not match vocab_size+1 ({self.vocab_size + 1})"
            )
        nnz = int(self.term_offsets[-1]) if self.vocab_size > 0 else 0
        if self.posting_doc_ids.shape != (nnz,) or self.posting_weights.shape != (nnz,):
            raise ValueError(
                f"posting arrays shape mismatch: expected ({nnz},), got doc_ids={self.posting_doc_ids.shape}, weights={self.posting_weights.shape}"
            )

    @property
    def nnz(self) -> int:
        return int(self.posting_doc_ids.shape[0])

    @property
    def index_bytes(self) -> int:
        return int(self.term_offsets.nbytes + self.posting_doc_ids.nbytes + self.posting_weights.nbytes)

    @classmethod
    def build(
        cls,
        doc_terms: Sequence[Sequence[tuple[int, float]] | Mapping[int, float]],
        *,
        vocab_size: int | None = None,
        max_terms_per_doc: int | None = 256,
    ) -> SparseInvertedIndex:
        """Build a CSR sparse postings index from per-document `(term_id, weight)` sequences."""
        num_docs = len(doc_terms)
        canon_docs: list[list[tuple[int, float]]] = []
        max_tid = -1
        for row in doc_terms:
            canon = _canonicalize_terms(row, vocab_size=vocab_size, max_terms=max_terms_per_doc)
            if canon:
                max_tid = max(max_tid, canon[-1][0])
            canon_docs.append(canon)

        resolved_vocab = int(vocab_size) if vocab_size is not None else max(max_tid + 1, 0)
        if resolved_vocab == 0:
            return cls(
                term_offsets=np.zeros(1, dtype=np.int64),
                posting_doc_ids=np.zeros(0, dtype=np.int32),
                posting_weights=np.zeros(0, dtype=np.float32),
                num_docs=num_docs,
                vocab_size=0,
            )

        counts = np.zeros(resolved_vocab, dtype=np.int64)
        for canon in canon_docs:
            for tid, _ in canon:
                counts[tid] += 1

        offsets = np.zeros(resolved_vocab + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        nnz = int(offsets[-1])
        doc_ids = np.empty(nnz, dtype=np.int32)
        weights = np.empty(nnz, dtype=np.float32)
        cursors = offsets[:-1].copy()

        for doc_idx, canon in enumerate(canon_docs):
            for tid, w in canon:
                pos = int(cursors[tid])
                doc_ids[pos] = doc_idx
                weights[pos] = np.float32(w)
                cursors[tid] = pos + 1

        return cls(
            term_offsets=offsets,
            posting_doc_ids=doc_ids,
            posting_weights=weights,
            num_docs=num_docs,
            vocab_size=resolved_vocab,
        )

    def _score_single_numpy(
        self,
        q_tids: np.ndarray,
        q_weights: np.ndarray,
        *,
        top_k: int,
        candidate_ids: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.num_docs == 0 or top_k <= 0 or q_tids.size == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

        scores = np.zeros(self.num_docs, dtype=np.float32)
        offsets = self.term_offsets
        p_docs = self.posting_doc_ids
        p_weights = self.posting_weights

        for tid_val, qw_val in zip(q_tids.tolist(), q_weights.tolist()):
            start = int(offsets[tid_val])
            end = int(offsets[tid_val + 1])
            if end > start:
                scores[p_docs[start:end]] += np.float32(qw_val) * p_weights[start:end]

        if candidate_ids is not None:
            cand = np.asarray(candidate_ids, dtype=np.int64)
            cand = cand[(cand >= 0) & (cand < self.num_docs)]
            if cand.size == 0:
                return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
            # Deduplicate candidates while keeping ascending doc_id tie-break semantics
            cand_u = np.unique(cand)
            c_scores = scores[cand_u]
            pos_mask = c_scores > 0.0
            if not np.any(pos_mask):
                return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
            pos_ids = cand_u[pos_mask]
            pos_sc = c_scores[pos_mask]
        else:
            pos_ids = np.flatnonzero(scores > 0.0)
            if pos_ids.size == 0:
                return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
            pos_sc = scores[pos_ids]

        # Deterministic tie-break: descending score, ascending doc_id
        order = np.lexsort((pos_ids, -pos_sc))
        k = min(int(top_k), order.size)
        sel = order[:k]
        return pos_ids[sel].astype(np.int32, copy=False), pos_sc[sel].astype(np.float32, copy=False)

    def _score_native(
        self,
        q_offsets: np.ndarray,
        q_tids: np.ndarray,
        q_weights: np.ndarray,
        *,
        top_k: int,
        allow_bitset: np.ndarray | None,
        max_threads: int,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        _, lib = get_cpu_bm25_lib()
        if lib is None:
            return None
        q_count = int(q_offsets.shape[0] - 1)
        out_ids = np.full((q_count, top_k), -1, dtype=np.int32)
        out_scores = np.zeros((q_count, top_k), dtype=np.float32)
        bs_ptr = allow_bitset.ctypes.data if allow_bitset is not None else None
        bs_words = int(allow_bitset.shape[0]) if allow_bitset is not None else 0
        # Ensure non-empty pointers for empty arrays
        p_docs_ptr = self.posting_doc_ids.ctypes.data if self.posting_doc_ids.size else 0
        p_wts_ptr = self.posting_weights.ctypes.data if self.posting_weights.size else 0
        qt_ptr = q_tids.ctypes.data if q_tids.size else 0
        qw_ptr = q_weights.ctypes.data if q_weights.size else 0
        lib.fast_cpu_bm25_topk_filtered(
            self.term_offsets.ctypes.data,
            p_docs_ptr,
            p_wts_ptr,
            None,
            None,
            None,
            None,
            None,
            None,
            self.num_docs,
            self.num_docs,
            0,
            0,
            0.0,
            1,  # positive_only=1
            q_count,
            q_offsets.ctypes.data,
            qt_ptr,
            qw_ptr,
            int(top_k),
            int(max_threads),
            bs_ptr,
            bs_words,
            out_ids.ctypes.data,
            out_scores.ctypes.data,
        )
        return out_ids, out_scores

    @staticmethod
    def _complete_with_fallback(
        hit_ids: np.ndarray,
        hit_scores: np.ndarray,
        *,
        top_k: int,
        fallback_ids: Sequence[int] | np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if fallback_ids is None or hit_ids.size >= top_k:
            return hit_ids[:top_k], hit_scores[:top_k]
        seen = set(hit_ids.tolist())
        extra_ids: list[int] = []
        for raw_id in fallback_ids:
            doc_id = int(raw_id)
            if doc_id >= 0 and doc_id not in seen:
                seen.add(doc_id)
                extra_ids.append(doc_id)
                if hit_ids.size + len(extra_ids) >= top_k:
                    break
        if not extra_ids:
            return hit_ids, hit_scores
        merged_ids = np.concatenate([hit_ids, np.asarray(extra_ids, dtype=np.int32)])
        merged_scores = np.concatenate([hit_scores, np.zeros(len(extra_ids), dtype=np.float32)])
        return merged_ids, merged_scores

    def score(
        self,
        query_terms: Sequence[tuple[int, float]] | Mapping[int, float],
        *,
        top_k: int = 10,
        candidate_ids: Sequence[int] | np.ndarray | None = None,
        fallback_ids: Sequence[int] | np.ndarray | None = None,
        max_terms_per_query: int | None = 64,
        max_threads: int = 1,
        backend: str = "auto",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score a single sparse query (full-corpus or restricted to `candidate_ids`).

        Returns `(doc_ids [<=top_k] int32, scores [<=top_k] float32)`. If `fallback_ids` is
        provided and fewer than `top_k` documents have a positive sparse dot product, remaining
        slots are filled from `fallback_ids` with score `0.0`.
        """
        if backend not in ("auto", "native", "numpy"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'native', or 'numpy'")
        top_k_i = int(top_k)
        if top_k_i <= 0 or self.num_docs == 0 or self.vocab_size == 0:
            return self._complete_with_fallback(
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
                top_k=max(top_k_i, 0),
                fallback_ids=fallback_ids,
            )

        q_offsets, q_tids, q_weights = _pack_query_csr(
            [query_terms], vocab_size=self.vocab_size, max_terms_per_query=max_terms_per_query
        )
        if q_tids.size == 0:
            return self._complete_with_fallback(
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
                top_k=top_k_i,
                fallback_ids=fallback_ids,
            )

        cand_arr: np.ndarray | None = None
        if candidate_ids is not None:
            cand_arr = np.asarray(candidate_ids, dtype=np.int32).ravel()
            if cand_arr.size == 0:
                return self._complete_with_fallback(
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float32),
                    top_k=top_k_i,
                    fallback_ids=fallback_ids,
                )

        if backend != "numpy":
            bitset = pack_allow_bitset(cand_arr, self.num_docs) if cand_arr is not None else None
            native_res = self._score_native(
                q_offsets,
                q_tids,
                q_weights,
                top_k=top_k_i,
                allow_bitset=bitset,
                max_threads=max_threads,
            )
            if native_res is not None:
                ids_row, sc_row = native_res[0][0], native_res[1][0]
                valid = ids_row >= 0
                return self._complete_with_fallback(
                    ids_row[valid],
                    sc_row[valid],
                    top_k=top_k_i,
                    fallback_ids=fallback_ids,
                )
            if backend == "native":
                raise RuntimeError("Native C++ sparse postings library is unavailable")

        hit_ids, hit_scores = self._score_single_numpy(
            q_tids, q_weights, top_k=top_k_i, candidate_ids=cand_arr
        )
        return self._complete_with_fallback(
            hit_ids, hit_scores, top_k=top_k_i, fallback_ids=fallback_ids
        )

    def score_batch(
        self,
        queries_terms: Sequence[Sequence[tuple[int, float]] | Mapping[int, float]],
        *,
        top_k: int = 10,
        candidate_ids_batch: Sequence[Sequence[int] | np.ndarray | None] | None = None,
        fallback_ids_batch: Sequence[Sequence[int] | np.ndarray | None] | None = None,
        max_terms_per_query: int | None = 64,
        max_threads: int = 0,
        backend: str = "auto",
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Score a batch of sparse queries (uses multi-threaded C++ path for full-corpus batches)."""
        if backend not in ("auto", "native", "numpy"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'native', or 'numpy'")
        q_count = len(queries_terms)
        if q_count == 0:
            return []
        top_k_i = int(top_k)

        # Per-query candidate pools differ per query, so dispatch per query (C++ call is <0.07 ms)
        if candidate_ids_batch is not None:
            if len(candidate_ids_batch) != q_count:
                raise ValueError("candidate_ids_batch length must match queries_terms")
            if fallback_ids_batch is not None and len(fallback_ids_batch) != q_count:
                raise ValueError("fallback_ids_batch length must match queries_terms")
            return [
                self.score(
                    queries_terms[qi],
                    top_k=top_k_i,
                    candidate_ids=candidate_ids_batch[qi],
                    fallback_ids=fallback_ids_batch[qi] if fallback_ids_batch is not None else None,
                    max_terms_per_query=max_terms_per_query,
                    max_threads=1,
                    backend=backend,
                )
                for qi in range(q_count)
            ]

        if fallback_ids_batch is not None and len(fallback_ids_batch) != q_count:
            raise ValueError("fallback_ids_batch length must match queries_terms")

        if top_k_i <= 0 or self.num_docs == 0 or self.vocab_size == 0:
            return [
                self._complete_with_fallback(
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float32),
                    top_k=max(top_k_i, 0),
                    fallback_ids=fallback_ids_batch[qi] if fallback_ids_batch is not None else None,
                )
                for qi in range(q_count)
            ]

        q_offsets, q_tids, q_weights = _pack_query_csr(
            queries_terms, vocab_size=self.vocab_size, max_terms_per_query=max_terms_per_query
        )
        if backend != "numpy":
            native_res = self._score_native(
                q_offsets,
                q_tids,
                q_weights,
                top_k=top_k_i,
                allow_bitset=None,
                max_threads=max_threads,
            )
            if native_res is not None:
                ids_mat, sc_mat = native_res
                out: list[tuple[np.ndarray, np.ndarray]] = []
                for qi in range(q_count):
                    valid = ids_mat[qi] >= 0
                    out.append(
                        self._complete_with_fallback(
                            ids_mat[qi][valid],
                            sc_mat[qi][valid],
                            top_k=top_k_i,
                            fallback_ids=fallback_ids_batch[qi] if fallback_ids_batch is not None else None,
                        )
                    )
                return out
            if backend == "native":
                raise RuntimeError("Native C++ sparse postings library is unavailable")

        out_np: list[tuple[np.ndarray, np.ndarray]] = []
        for qi in range(q_count):
            s0, s1 = int(q_offsets[qi]), int(q_offsets[qi + 1])
            hit_ids, hit_scores = self._score_single_numpy(
                q_tids[s0:s1], q_weights[s0:s1], top_k=top_k_i, candidate_ids=None
            )
            out_np.append(
                self._complete_with_fallback(
                    hit_ids,
                    hit_scores,
                    top_k=top_k_i,
                    fallback_ids=fallback_ids_batch[qi] if fallback_ids_batch is not None else None,
                )
            )
        return out_np

    def save(self, path: str | Path) -> Path:
        """Write index to a single 64-byte-aligned mmap-friendly binary file (`FSSP0001`)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        header_raw = _SPARSE_HEADER_STRUCT.pack(
            _SPARSE_FILE_MAGIC,
            _SPARSE_FORMAT_VERSION,
            self.num_docs,
            self.vocab_size,
            self.nnz,
            0,
        )
        header = header_raw + b"\x00" * (_SPARSE_HEADER_BYTES - len(header_raw))
        off_bytes = np.ascontiguousarray(self.term_offsets, dtype="<i8").tobytes()
        doc_bytes = np.ascontiguousarray(self.posting_doc_ids, dtype="<i4").tobytes()
        wt_bytes = np.ascontiguousarray(self.posting_weights, dtype="<f4").tobytes()
        with open(out_path, "wb") as fp:
            fp.write(header)
            fp.write(off_bytes)
            fp.write(doc_bytes)
            fp.write(wt_bytes)
        return out_path

    @classmethod
    def open(cls, path: str | Path, *, mmap: bool = True) -> SparseInvertedIndex:
        """Open a saved `FSSP0001` sparse postings index (zero-copy mmap by default)."""
        in_path = Path(path)
        fp, actual_size = _open_regular_nofollow(in_path)
        try:
            header = fp.read(_SPARSE_HEADER_BYTES)
            if len(header) < _SPARSE_HEADER_BYTES:
                raise ValueError(f"Truncated sparse index header in {in_path}")
            magic, version, num_docs, vocab_size, nnz, _ = _SPARSE_HEADER_STRUCT.unpack(
                header[: _SPARSE_HEADER_STRUCT.size]
            )
            if magic != _SPARSE_FILE_MAGIC:
                raise ValueError(f"Invalid sparse index magic in {in_path}: {magic!r}")
            if version != _SPARSE_FORMAT_VERSION:
                raise ValueError(f"Unsupported sparse index version {version} in {in_path}")

            off_start = _SPARSE_HEADER_BYTES
            off_bytes = (vocab_size + 1) * 8
            doc_start = off_start + off_bytes
            doc_bytes = nnz * 4
            wt_start = doc_start + doc_bytes
            wt_bytes = nnz * 4
            expected_size = wt_start + wt_bytes
            if actual_size != expected_size:
                raise ValueError(
                    f"Corrupt sparse index size in {in_path}: expected {expected_size} B, got {actual_size} B"
                )

            if mmap:
                fp.seek(0)
                mm = np.memmap(fp, dtype=np.uint8, mode="r")
                offsets = np.frombuffer(mm, dtype="<i8", count=vocab_size + 1, offset=off_start)
                doc_ids = np.frombuffer(mm, dtype="<i4", count=nnz, offset=doc_start)
                weights = np.frombuffer(mm, dtype="<f4", count=nnz, offset=wt_start)
                return cls(
                    term_offsets=offsets,
                    posting_doc_ids=doc_ids,
                    posting_weights=weights,
                    num_docs=num_docs,
                    vocab_size=vocab_size,
                    _mmap_buf=mm,
                )

            fp.seek(0)
            raw = fp.read()
        finally:
            fp.close()

        offsets = np.frombuffer(raw, dtype="<i8", count=vocab_size + 1, offset=off_start).copy()
        doc_ids = np.frombuffer(raw, dtype="<i4", count=nnz, offset=doc_start).copy()
        weights = np.frombuffer(raw, dtype="<f4", count=nnz, offset=wt_start).copy()
        return cls(
            term_offsets=offsets,
            posting_doc_ids=doc_ids,
            posting_weights=weights,
            num_docs=num_docs,
            vocab_size=vocab_size,
        )


class SparseRerankFusion:
    """Duck-typed learned-sparse candidate reranker over a `SparseInvertedIndex`.

    Wraps any sparse encoder exposing `encode_queries(texts, ...) -> list[list[tuple[int, float]]]`
    (or a plain callable `texts -> list[list[tuple[int, float]]]`) to rerank dense/hybrid
    candidate pools with deterministic fallback when fewer than `top_k` candidates match.
    """

    def __init__(
        self,
        index: SparseInvertedIndex,
        encoder: Any,
        *,
        max_terms_per_query: int = 64,
        backend: str = "auto",
    ) -> None:
        self.index = index
        self.encoder = encoder
        self.max_terms_per_query = int(max_terms_per_query)
        self.backend = backend

    def _encode_queries(self, queries: Sequence[str]) -> list[Sequence[tuple[int, float]] | Mapping[int, float]]:
        if hasattr(self.encoder, "encode_queries"):
            return self.encoder.encode_queries(list(queries))
        if hasattr(self.encoder, "encode_sparse"):
            return self.encoder.encode_sparse(list(queries), kind="query", max_terms=self.max_terms_per_query)
        if callable(self.encoder):
            return self.encoder(list(queries))
        raise TypeError(
            "encoder must expose encode_queries(texts), encode_sparse(texts, kind='query'), or be callable"
        )

    def rerank(
        self,
        query: str,
        candidate_ids: Sequence[int] | np.ndarray,
        *,
        top_k: int = 10,
        fallback_ids: Sequence[int] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_terms = self._encode_queries([query])[0]
        fb = candidate_ids if fallback_ids is None else fallback_ids
        return self.index.score(
            q_terms,
            top_k=top_k,
            candidate_ids=candidate_ids,
            fallback_ids=fb,
            max_terms_per_query=self.max_terms_per_query,
            backend=self.backend,
        )

    def rerank_batch(
        self,
        queries: Sequence[str],
        candidate_ids_batch: Sequence[Sequence[int] | np.ndarray],
        *,
        top_k: int = 10,
        fallback_ids_batch: Sequence[Sequence[int] | np.ndarray | None] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        if len(queries) != len(candidate_ids_batch):
            raise ValueError("queries and candidate_ids_batch must have the same length")
        q_terms_batch = self._encode_queries(queries)
        fb_batch = candidate_ids_batch if fallback_ids_batch is None else fallback_ids_batch
        return self.index.score_batch(
            q_terms_batch,
            top_k=top_k,
            candidate_ids_batch=candidate_ids_batch,
            fallback_ids_batch=fb_batch,
            max_terms_per_query=self.max_terms_per_query,
            backend=self.backend,
        )


class HybridSparsePipeline:
    """Pure-NumPy 2-way (Dense + Sparse) or 3-way (Dense + BM25 + Sparse) hybrid search pipeline.

    Combines any dense vpack/compact index (``search_dense`` or ``search``), an optional
    ``BM25Index``, and a ``SparseInvertedIndex`` (e.g. SPARSEUP-v2 ``.fssp``) using ``tmm_cc``
    (min-max score normalization, default M5 FiQA winner: dense=1.0, bm25=0.25, sparse=0.5)
    or ``rrf``. Accepts either precomputed sparse query terms or a live ``sparse_encoder``.
    """

    def __init__(
        self,
        dense_index: Any,
        sparse_index: SparseInvertedIndex,
        *,
        bm25_index: Any | None = None,
        sparse_encoder: Any | None = None,
        fusion_mode: str = "tmm_cc",
        dense_weight: float = 1.0,
        bm25_weight: float = 0.25,
        sparse_weight: float = 0.5,
        rrf_k: int = 60,
        dense_top_k: int = 100,
        bm25_top_k: int = 100,
        sparse_top_k: int = 100,
        dense_rerank_top_r: int | None = 384,
        dense_use_metal: bool | None = False,
        dense_metal_min_batch: int | None = None,
        dense_max_threads: int = 0,
        max_terms_per_query: int = 64,
        sparse_backend: str = "auto",
    ) -> None:
        if fusion_mode not in ("tmm_cc", "rrf"):
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected 'tmm_cc' or 'rrf'")
        self.dense_index = dense_index
        self.sparse_index = sparse_index
        self.bm25_index = bm25_index
        self.sparse_encoder = sparse_encoder
        self.fusion_mode = fusion_mode
        self.dense_weight = float(dense_weight)
        self.bm25_weight = float(bm25_weight)
        self.sparse_weight = float(sparse_weight)
        self.rrf_k = int(rrf_k)
        self.dense_top_k = int(dense_top_k)
        self.bm25_top_k = int(bm25_top_k)
        self.sparse_top_k = int(sparse_top_k)
        self.dense_rerank_top_r = dense_rerank_top_r
        self.dense_use_metal = dense_use_metal
        self.dense_metal_min_batch = dense_metal_min_batch
        self.dense_max_threads = int(dense_max_threads)
        self.max_terms_per_query = int(max_terms_per_query)
        self.sparse_backend = sparse_backend

    def _encode_sparse_queries(
        self, texts: Sequence[str]
    ) -> list[Sequence[tuple[int, float]] | Mapping[int, float]]:
        if self.sparse_encoder is None:
            raise ValueError(
                "Pass sparse_terms explicitly or construct HybridSparsePipeline with sparse_encoder"
            )
        if hasattr(self.sparse_encoder, "encode_queries"):
            return self.sparse_encoder.encode_queries(texts, max_terms=self.max_terms_per_query)
        if hasattr(self.sparse_encoder, "encode_sparse"):
            return self.sparse_encoder.encode_sparse(
                texts, kind="query", max_terms=self.max_terms_per_query
            )
        if callable(self.sparse_encoder):
            return self.sparse_encoder(list(texts))
        raise TypeError("sparse_encoder must expose encode_queries, encode_sparse, or be callable")

    def _dense_search(
        self, q_2d: np.ndarray, *, top_k: int, allow_ids: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        use_metal = self.dense_use_metal
        if use_metal is None:
            min_b = self.dense_metal_min_batch or 8
            use_metal = q_2d.shape[0] >= min_b
            if use_metal:
                try:
                    from fast_search.vpack import metal_available

                    use_metal = bool(metal_available())
                except Exception:
                    use_metal = False
        kw: dict[str, Any] = {}
        if self.dense_rerank_top_r is not None:
            kw["rerank_top_r"] = int(self.dense_rerank_top_r)
        if allow_ids is not None:
            kw["allow_ids"] = allow_ids
        if hasattr(self.dense_index, "search_dense"):
            if self.dense_max_threads > 0:
                kw["max_threads"] = self.dense_max_threads
            ids, scs = self.dense_index.search_dense(q_2d, k=top_k, use_metal=bool(use_metal), **kw)
        else:
            ids, scs = self.dense_index.search(q_2d, k=top_k, **kw)
        return np.atleast_2d(ids), np.atleast_2d(scs)

    def _fuse_one(
        self,
        channels: list[tuple[np.ndarray, np.ndarray, float]],
        *,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        totals: dict[int, float] = {}
        for ids, scs, weight in channels:
            if weight <= 0.0:
                continue
            ids_a = np.asarray(ids, dtype=np.int64).ravel()
            scs_a = np.asarray(scs, dtype=np.float64).ravel()
            valid = ids_a >= 0
            ids_a = ids_a[valid]
            scs_a = scs_a[valid]
            if ids_a.size == 0:
                continue
            if self.fusion_mode == "rrf":
                for rank, did in enumerate(ids_a.tolist()):
                    totals[did] = totals.get(did, 0.0) + weight / float(self.rrf_k + rank + 1)
            else:
                s_min = float(np.min(scs_a))
                s_max = float(np.max(scs_a))
                denom = s_max - s_min
                for did, val in zip(ids_a.tolist(), scs_a.tolist(), strict=True):
                    norm = (val - s_min) / denom if denom > 1e-12 else 1.0
                    totals[did] = totals.get(did, 0.0) + weight * norm
        ordered = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        out_ids = np.full((k,), -1, dtype=np.int32)
        out_scs = np.full((k,), -np.inf, dtype=np.float32)
        for pos, (did, val) in enumerate(ordered):
            out_ids[pos] = int(did)
            out_scs[pos] = np.float32(val)
        return out_ids, out_scs

    def search(
        self,
        queries: str | Sequence[str] | None,
        query_vecs: np.ndarray | Sequence[np.ndarray],
        *,
        k: int = 10,
        sparse_terms: Sequence[tuple[int, float]]
        | Mapping[int, float]
        | Sequence[Sequence[tuple[int, float]] | Mapping[int, float]]
        | None = None,
        allow_ids: Sequence[int] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search 1 query (returns 1D ``(ids, scores)``) or a batch (returns 2D ``(ids, scores)``)."""
        q_arr = np.asarray(query_vecs, dtype=np.float32)
        single = q_arr.ndim == 1
        q_2d = q_arr[None, :] if single else q_arr
        n_q = int(q_2d.shape[0])

        texts: list[str] | None = None
        if queries is not None:
            texts = [queries] if isinstance(queries, str) else list(queries)
            if len(texts) != n_q:
                raise ValueError(f"Expected {n_q} query texts matching query_vecs, got {len(texts)}")

        if sparse_terms is None:
            if texts is None:
                raise ValueError("Provide either query texts (with sparse_encoder) or precomputed sparse_terms")
            q_sparse_list = self._encode_sparse_queries(texts)
        elif single and (isinstance(sparse_terms, Mapping) or (len(sparse_terms) == 0) or isinstance(sparse_terms[0], tuple)):  # type: ignore[index]
            q_sparse_list = [sparse_terms]  # type: ignore[list-item]
        else:
            q_sparse_list = list(sparse_terms)  # type: ignore[arg-type]
            if len(q_sparse_list) != n_q:
                raise ValueError(f"Expected {n_q} sparse_terms entries, got {len(q_sparse_list)}")

        cand_arr = (
            np.asarray(allow_ids, dtype=np.int32).ravel() if allow_ids is not None else None
        )
        n_docs = int(self.sparse_index.num_docs)
        eff_dense_k = min(max(self.dense_top_k, k), n_docs)
        eff_sparse_k = min(max(self.sparse_top_k, k), n_docs)
        d_ids_all, d_scs_all = self._dense_search(q_2d, top_k=eff_dense_k, allow_ids=cand_arr)

        b_ids_all = b_scs_all = None
        if self.bm25_index is not None and texts is not None and self.bm25_weight > 0.0:
            eff_bm25_k = min(max(self.bm25_top_k, k), n_docs)
            bm25_kw: dict[str, Any] = {}
            if cand_arr is not None:
                bm25_kw["allow_ids"] = cand_arr
            b_ids_raw, b_scs_raw = self.bm25_index.search(texts, k=eff_bm25_k, **bm25_kw)
            b_ids_all = np.atleast_2d(b_ids_raw)
            b_scs_all = np.atleast_2d(b_scs_raw)

        cand_batch = [cand_arr] * n_q if cand_arr is not None else None
        sp_results = self.sparse_index.score_batch(
            q_sparse_list,
            top_k=eff_sparse_k,
            candidate_ids_batch=cand_batch,
            max_terms_per_query=self.max_terms_per_query,
            max_threads=max(1, self.dense_max_threads) if self.dense_max_threads > 0 else 4,
            backend=self.sparse_backend,
        )

        out_ids = np.empty((n_q, k), dtype=np.int32)
        out_scs = np.empty((n_q, k), dtype=np.float32)
        for qi in range(n_q):
            ch: list[tuple[np.ndarray, np.ndarray, float]] = [
                (d_ids_all[qi], d_scs_all[qi], self.dense_weight),
                (sp_results[qi][0], sp_results[qi][1], self.sparse_weight),
            ]
            if b_ids_all is not None and b_scs_all is not None:
                ch.append((b_ids_all[qi], b_scs_all[qi], self.bm25_weight))
            out_ids[qi], out_scs[qi] = self._fuse_one(ch, k=k)
        if single:
            return out_ids[0], out_scs[0]
        return out_ids, out_scs


def build_sparse_index(
    doc_terms: Sequence[Sequence[tuple[int, float]] | Mapping[int, float]],
    *,
    vocab_size: int | None = None,
    max_terms_per_doc: int | None = 256,
) -> SparseInvertedIndex:
    """Convenience constructor for `SparseInvertedIndex.build`."""
    return SparseInvertedIndex.build(
        doc_terms, vocab_size=vocab_size, max_terms_per_doc=max_terms_per_doc
    )


def open_sparse_index(path: str | Path, *, mmap: bool = True) -> Any:
    """Open a learned-sparse index via magic dispatch (`FSSP0001` or `FSSP0002`)."""
    in_path = Path(path)
    fp, _ = _open_regular_nofollow(in_path)
    try:
        magic = fp.read(8)
    finally:
        fp.close()
    if magic == _SPARSE_FILE_MAGIC:
        return SparseInvertedIndex.open(in_path, mmap=mmap)
    if magic == b"FSSP0002":
        from .sparse_v2 import open_sparse_index_v2

        return open_sparse_index_v2(in_path, mmap=mmap)
    raise ValueError(f"Invalid sparse index magic in {in_path}: {magic!r}")


__all__ = [
    "HybridSparsePipeline",
    "SparseInvertedIndex",
    "SparseRerankFusion",
    "build_sparse_index",
    "open_sparse_index",
]
