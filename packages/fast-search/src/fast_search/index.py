"""Dense cosine retrieval with optional multi-vector documents."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache
import inspect
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ._math import truncate_and_normalize
from .backends.isa import CpuBackendMode

IndexMode = Literal["auto", "float32", "int8", "mrl_int8"]
WindowAgg = Literal["maxsim", "hybrid", "top2_mean", "mean"]
EMB2_Q512_QR_VECTOR_SPACE: str = "emb2_q512_qr_v1"
VALID_VECTOR_SPACES: frozenset[str] = frozenset({EMB2_Q512_QR_VECTOR_SPACE})
VectorSpace = Literal["emb2_q512_qr_v1"]
_VECTOR_SPACE_EXPECTED_DIM: dict[str, int] = {
    EMB2_Q512_QR_VECTOR_SPACE: 512,
}
VALID_WINDOW_AGGS: frozenset[str] = frozenset({"maxsim", "hybrid", "top2_mean", "mean"})


def _exact_topk_row(
    row: np.ndarray,
    doc_ids: np.ndarray,
    eff_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to `eff_k` non-NaN hits sorted by descending score then ascending doc ID.

    Matches C++ `FlatTopK::push` NaN-skipping and deterministic smallest-doc-ID tie-breaking.
    `doc_ids` must be sorted in strictly ascending order.
    """
    n = int(row.size)
    if eff_k <= 0 or n == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)

    if bool(np.isnan(row).any()):
        finite_mask = ~np.isnan(row)
        row = row[finite_mask]
        doc_ids = doc_ids[finite_mask]
        n = int(row.size)
        if n == 0:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)

    take = min(int(eff_k), n)
    if take < n:
        thresh = np.partition(row, n - take)[n - take]
        gt_pos = np.flatnonzero(row > thresh)
        eq_pos = np.flatnonzero(row == thresh)
        need_eq = take - int(gt_pos.size)
        sel_pos = (
            np.concatenate((gt_pos, eq_pos[:need_eq])) if need_eq > 0 else gt_pos[:take]
        )
        sub_ids = doc_ids[sel_pos].astype(np.int32, copy=False)
        sub_vals = row[sel_pos].astype(np.float32, copy=False)
    else:
        sub_ids = doc_ids.astype(np.int32, copy=False)
        sub_vals = row.astype(np.float32, copy=False)

    order = np.lexsort((sub_ids, -sub_vals))
    return sub_ids[order], sub_vals[order]


@lru_cache(maxsize=128)
def _fn_accepts_kwarg_cached(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters


def _fn_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Feature-detect optional keyword arguments on sibling kernel wrappers via cached `inspect.signature`."""
    if fn is None:
        return False
    target = getattr(fn, "__func__", fn)
    try:
        return _fn_accepts_kwarg_cached(target, kwarg)
    except TypeError:
        try:
            return kwarg in inspect.signature(target).parameters
        except (TypeError, ValueError):
            return False


def pack_allow_bitset(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | Iterable[int] | np.ndarray,
    n_docs: int,
) -> np.ndarray:
    """Pack integer doc IDs or a boolean `allow_mask` of length `n_docs` into `uint64[(n_docs + 63) // 64]`.

    Bit `(doc_id % 64)` of word `(doc_id // 64)` is `1` iff `doc_id` is allowed.
    Integer IDs outside `[0, n_docs)` are ignored; duplicates are idempotent.
    """
    words, _ = _pack_allow_filter(allow_ids, n_docs, include_ids=False)
    assert words is not None
    return words


def _pack_allow_filter(
    allow_ids: Iterable[int] | np.ndarray,
    n_docs: int,
    *,
    include_ids: bool,
    skip_sparse_words: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Pack membership and optionally enumerate it from the same validated input."""
    if (
        isinstance(n_docs, (bool, np.bool_))
        or not isinstance(n_docs, (int, np.integer))
        or int(n_docs) < 0
    ):
        raise ValueError(f"n_docs must be a non-negative integer, got {n_docs!r}")
    n = int(n_docs)
    n_words = (n + 63) // 64
    if n == 0:
        ids = np.empty(0, dtype=np.int32) if include_ids else None
        return np.empty(0, dtype=np.uint64), ids

    if isinstance(allow_ids, np.ndarray):
        arr = allow_ids
    elif isinstance(allow_ids, Sequence) and not isinstance(
        allow_ids, (str, bytes, bytearray)
    ):
        arr = np.asarray(allow_ids)
    elif isinstance(allow_ids, Iterable) and not isinstance(
        allow_ids, (str, bytes, bytearray)
    ):
        arr = np.asarray(list(allow_ids))
    else:
        raise TypeError(
            f"allow_ids must be an iterable of integer doc IDs or boolean ndarray, got {type(allow_ids).__name__}"
        )

    if arr.dtype == np.bool_:
        if arr.ndim != 1 or int(arr.shape[0]) != n:
            raise ValueError(
                f"Boolean allow_mask must be 1D of length n_docs={n}, got shape {arr.shape}"
            )
        mask = arr
    else:
        if arr.ndim > 1:
            raise ValueError(f"allow_ids must be 1D, got shape {arr.shape}")
        if arr.size == 0:
            ids = np.empty(0, dtype=np.int32) if include_ids else None
            words = None if skip_sparse_words else np.zeros(n_words, dtype=np.uint64)
            return words, ids
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"allow_ids must contain integers or booleans, got dtype={arr.dtype}"
            )
        valid = arr[(arr >= 0) & (arr < n)].astype(np.int64, copy=False)
        if valid.size * 16 < n:
            ids = np.unique(valid).astype(np.int32) if include_ids else None
            if skip_sparse_words:
                return None, ids
            words = np.zeros(n_words, dtype=np.uint64)
            if valid.size:
                bits = np.uint64(1) << (valid & 63).astype(np.uint64)
                np.bitwise_or.at(words, valid >> 6, bits)
            return words, ids
        mask = np.zeros(n, dtype=np.bool_)
        mask[valid] = True

    packed = np.packbits(mask, bitorder="little")
    tail_bytes = (-packed.size) % 8
    if tail_bytes:
        packed = np.pad(packed, (0, tail_bytes))
    words = packed.view("<u8").astype(np.uint64, copy=False)
    ids = np.flatnonzero(mask).astype(np.int32) if include_ids else None
    return words, ids


def _resolve_allow_filter(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
    allow_mask: np.ndarray | None,
    n_docs: int,
    *,
    skip_sparse_words: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return sorted IDs and packed words. ID-driven scans can omit sparse words."""
    if allow_mask is not None:
        if allow_ids is not None:
            raise ValueError("Specify at most one of allow_ids or allow_mask, not both")
        mask = np.asarray(allow_mask)
        if mask.dtype != np.bool_ or mask.ndim != 1 or mask.size != n_docs:
            raise ValueError(
                f"allow_mask must be a 1D bool array of length {n_docs}, "
                f"got shape={mask.shape}, dtype={mask.dtype}"
            )
        return _pack_allow_filter(mask, n_docs, include_ids=True)
    if allow_ids is None:
        return None, None
    if isinstance(allow_ids, np.ndarray) and allow_ids.dtype == np.bool_:
        if allow_ids.ndim != 1 or allow_ids.size != n_docs:
            raise ValueError(
                f"Boolean allow_ids must be 1D of length {n_docs}, got shape {allow_ids.shape}"
            )
    return _pack_allow_filter(
        allow_ids, n_docs, include_ids=True, skip_sparse_words=skip_sparse_words
    )


def validate_vector_space(
    vector_space: str | None,
    *,
    dim: int | None = None,
) -> str | None:
    """Validate an optional retrieval index vector space tag (fail-closed)."""
    if vector_space is None:
        return None
    if isinstance(vector_space, (bool, np.bool_)) or not isinstance(vector_space, str):
        raise ValueError(
            f"vector_space must be a non-empty string or None, got {vector_space!r}"
        )
    if (
        not vector_space
        or not vector_space.strip()
        or vector_space != vector_space.strip()
    ):
        raise ValueError(
            f"vector_space must be a non-empty string without surrounding whitespace, got {vector_space!r}"
        )
    if vector_space not in VALID_VECTOR_SPACES:
        raise ValueError(
            f"Unsupported vector_space {vector_space!r}; expected None or one of {sorted(VALID_VECTOR_SPACES)}"
        )
    if dim is not None:
        exp_dim = _VECTOR_SPACE_EXPECTED_DIM.get(vector_space)
        if exp_dim is not None and int(dim) != exp_dim:
            raise ValueError(
                f"vector_space={vector_space!r} requires dim={exp_dim}, got dim={int(dim)}"
            )
    return vector_space


def validate_vector_space_match(
    index_vector_space: str | None,
    query_vector_space: str | None,
    *,
    context: str = "index",
) -> None:
    """Fail closed whenever index and query vector spaces disagree (prevents silent recall collapse)."""
    idx_vs = validate_vector_space(index_vector_space)
    qry_vs = validate_vector_space(query_vector_space)
    if idx_vs != qry_vs:
        raise ValueError(
            f"Vector space mismatch in {context}: index vector_space={idx_vs!r} != "
            f"query_vector_space={qry_vs!r}. Project queries into the index's vector space "
            f"to prevent silent similarity collapse."
        )


def quantize_int8_symmetric(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize 2D embeddings `[N, D]` to L2-normalized symmetric `int8` + per-row `float16` scale."""
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}")
    if arr.dtype == np.int8:
        q = np.ascontiguousarray(arr, dtype=np.int8)
        scales = np.full((q.shape[0],), np.float16(1.0 / 127.0), dtype=np.float16)
        return q, scales
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.shape[0] == 0:
        return np.empty(f32.shape, dtype=np.int8), np.empty((0,), dtype=np.float16)
    norms = np.linalg.norm(f32, axis=-1, keepdims=True)
    normed = np.where(norms > 1e-12, f32 / np.maximum(norms, 1e-12), np.float32(0.0))
    absmax = np.max(np.abs(normed), axis=-1)
    raw_scale = np.where(
        absmax > 1e-12, absmax / np.float32(127.0), np.float32(1.0 / 127.0)
    )
    scales_f16 = np.ascontiguousarray(raw_scale.astype(np.float16), dtype=np.float16)
    eff_scale = np.where(
        scales_f16.astype(np.float32) > 1e-12,
        scales_f16.astype(np.float32),
        np.float32(1.0 / 127.0),
    )
    q_i8 = np.clip(np.rint(normed / eff_scale[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q_i8, dtype=np.int8), scales_f16


def dequantize_int8_symmetric(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize symmetric `int8` codes `[N, D]` + `float16` scales `[N]` back to `float32`."""
    c = np.asarray(codes, dtype=np.float32)
    s = np.asarray(scales, dtype=np.float32).reshape(-1, 1)
    return np.ascontiguousarray(c * s, dtype=np.float32)


def pack_binary_bits(vecs: np.ndarray, bits: int | None = None) -> np.ndarray:
    """Pack sign bits (`x > 0`) of `[N, D]` embeddings into `[N, ceil(bits / 8)]` `uint8` bytes."""
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr[None, :]
    if bits is not None:
        if bits <= 0 or bits > arr.shape[1]:
            raise ValueError(f"bits must be in [1, {arr.shape[1]}], got {bits}")
        arr = arr[:, :bits]
    if arr.shape[0] == 0:
        n_bytes = (arr.shape[1] + 7) // 8
        return np.empty((0, n_bytes), dtype=np.uint8)
    return np.ascontiguousarray(np.packbits(arr > 0, axis=-1), dtype=np.uint8)


def score_document_windows(
    window_scores: np.ndarray,
    doc_offsets: np.ndarray | list[int] | tuple[int, ...],
    *,
    agg: WindowAgg = "maxsim",
    hybrid_alpha: float = 0.7,
) -> np.ndarray:
    """Aggregate `[Q, W]` window similarity scores into `[Q, N_docs]` using ragged `doc_offsets`."""
    if agg not in VALID_WINDOW_AGGS:
        raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {agg!r}")
    ws = np.asarray(window_scores, dtype=np.float32)
    was_1d = ws.ndim == 1
    if was_1d:
        ws = ws[None, :]
    offsets = np.asarray(doc_offsets, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size < 1:
        raise ValueError(
            "doc_offsets must be a 1D cumulative offset array of length N_docs + 1"
        )
    n_docs = int(offsets.size) - 1
    q_n = int(ws.shape[0])
    if n_docs <= 0 or q_n == 0:
        res = np.empty((q_n, max(0, n_docs)), dtype=np.float32)
        return res[0] if was_1d else res
    if (
        int(offsets[0]) != 0
        or int(offsets[-1]) != int(ws.shape[1])
        or np.any(np.diff(offsets) < 0)
    ):
        raise ValueError(
            f"doc_offsets must start at 0, be non-decreasing, and end at W={ws.shape[1]} "
            f"(got start={offsets[0]}, end={offsets[-1]})"
        )

    counts = np.diff(offsets)
    non_empty = counts > 0
    if np.all(non_empty) and agg in ("maxsim", "mean", "hybrid"):
        starts = offsets[:-1]
        max_s = np.maximum.reduceat(ws, starts, axis=1)
        if agg == "maxsim":
            return max_s[0] if was_1d else max_s
        mean_s = (
            np.add.reduceat(ws, starts, axis=1) / counts.astype(np.float32)[None, :]
        )
        if agg == "mean":
            return mean_s[0] if was_1d else mean_s
        alpha = float(hybrid_alpha)
        hyb = alpha * max_s + (1.0 - alpha) * mean_s
        return hyb[0] if was_1d else hyb

    out = np.full((q_n, n_docs), -1e30, dtype=np.float32)
    alpha = float(hybrid_alpha)
    for d_idx in range(n_docs):
        w0 = int(offsets[d_idx])
        w1 = int(offsets[d_idx + 1])
        if w1 <= w0:
            continue
        sl = ws[:, w0:w1]
        if agg == "maxsim":
            out[:, d_idx] = np.max(sl, axis=1)
        elif agg == "mean":
            out[:, d_idx] = np.mean(sl, axis=1)
        elif agg == "hybrid":
            out[:, d_idx] = alpha * np.max(sl, axis=1) + (1.0 - alpha) * np.mean(
                sl, axis=1
            )
        else:
            if (w1 - w0) == 1:
                out[:, d_idx] = sl[:, 0]
            else:
                part = np.partition(sl, (w1 - w0) - 2, axis=1)[:, -2:]
                out[:, d_idx] = 0.5 * (part[:, 0] + part[:, 1])
    return out[0] if was_1d else out


def build_engine_index(
    engine: Any,
    corpus: Any,
    *,
    doc_offsets: np.ndarray | list[int] | tuple[int, ...] | None = None,
    mode: IndexMode = "auto",
    mrl_dim: int | None = None,
    binary_bits: int | None = None,
    agg: WindowAgg = "maxsim",
    hybrid_alpha: float = 0.7,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    encode_mode: str | None = None,
    vector_space: str | None = None,
    include_rerank_fp16: bool = False,
    **encode_kwargs: Any,
) -> CompactRetrievalIndex:
    """DRY helper that encodes `corpus` (or accepts pre-encoded `np.ndarray`) and builds `CompactRetrievalIndex`."""
    is_mrl = bool(getattr(engine, "is_mrl_trained", False))
    if isinstance(corpus, np.ndarray):
        vecs = corpus
    else:
        kw = dict(encode_kwargs)
        if encode_mode is not None:
            kw["mode"] = encode_mode
        if hasattr(engine, "encode_documents"):
            vecs = engine.encode_documents(corpus, **kw)
        else:
            vecs = engine.encode_corpus(corpus, **kw)
    return CompactRetrievalIndex(
        vecs,
        doc_offsets=doc_offsets,
        mode=mode,
        is_mrl_trained=is_mrl,
        mrl_dim=mrl_dim,
        binary_bits=binary_bits,
        agg=agg,
        hybrid_alpha=hybrid_alpha,
        use_neon=use_neon,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
        vector_space=vector_space,
        include_rerank_fp16=include_rerank_fp16,
    )


def _int8_dot_scores(
    q_i8, q_sc, d_i8, d_sc, *, use_neon=True, cpu_backend="auto", max_threads=0
):
    q = dequantize_int8_symmetric(q_i8, q_sc)
    docs = dequantize_int8_symmetric(d_i8, d_sc)
    return q @ docs.T


class CompactRetrievalIndex:
    """Cosine index. Persisted vectors are ordinary, pickle-free NumPy arrays."""

    def __init__(
        self,
        vectors,
        *,
        mode="auto",
        doc_offsets=None,
        mrl_dim=None,
        is_mrl_trained=False,
        agg="maxsim",
        hybrid_alpha=0.7,
        cpu_backend="auto",
        max_threads=0,
        use_neon=True,
        vector_space=None,
        binary_bits=None,
        include_rerank_fp16=False,
    ):
        if (
            mode not in ("auto", "float32", "fp32", "fp16", "int8", "mrl_int8")
            or binary_bits is not None
        ):
            raise ValueError("Unsupported index mode. Select fp32, fp16 or int8.")
        if include_rerank_fp16:
            raise ValueError("Select fp16 directly for full-resolution scoring.")
        source = np.asarray(vectors)
        if source.ndim != 2 or not source.shape[1] or not np.isfinite(source).all():
            raise ValueError("Expected a finite 2D matrix with positive width.")
        if mrl_dim is not None and mrl_dim != source.shape[1] and not is_mrl_trained:
            raise ValueError("Truncation requires an encoder trained for it.")
        normalized = truncate_and_normalize(source, mrl_dim)
        self.mode = "fp32" if mode in ("auto", "float32") else mode
        self.scales = None
        if self.mode in ("int8", "mrl_int8"):
            self.vectors, self.scales = quantize_int8_symmetric(normalized)
        else:
            self.vectors = normalized.astype(
                np.float16 if self.mode == "fp16" else np.float32, copy=False
            )
        self._setup(doc_offsets, vector_space, agg, hybrid_alpha)

    def _setup(self, offsets, vector_space, agg, alpha):
        self.num_windows, self.dim = self.vectors.shape
        self.vector_space = validate_vector_space(vector_space, dim=self.dim)
        if agg not in VALID_WINDOW_AGGS or not 0 <= alpha <= 1:
            raise ValueError("Invalid aggregation or mixing parameter")
        self.default_agg = agg
        self.default_hybrid_alpha = alpha
        self.doc_offsets = None
        if offsets is not None:
            o = np.asarray(offsets)
            if (
                o.ndim != 1
                or not len(o)
                or o.dtype.kind not in "iu"
                or o[0] != 0
                or o[-1] != self.num_windows
                or np.any(o[1:] <= o[:-1])
                or self.num_windows > 2**31 - 1
            ):
                raise ValueError("doc_offsets must delimit nonempty contiguous windows")
            self.doc_offsets = o.astype(np.int32)
        self.doc_offsets_i32 = self.doc_offsets
        self.is_multi_vector = offsets is not None
        self.num_docs = (
            len(self.doc_offsets) - 1 if self.is_multi_vector else self.num_windows
        )
        self.nbytes = self.vectors.nbytes + (
            self.scales.nbytes if self.scales is not None else 0
        )
        self.compression_ratio_vs_fp32 = 4 * self.vectors.size / max(1, self.nbytes)

    def _scores(self, query, start, end):
        docs = self.vectors[start:end]
        if self.scales is not None:
            docs = dequantize_int8_symmetric(docs, self.scales[start:end])
        return query @ docs.T

    def _query(self, vectors, query_vector_space):
        validate_vector_space_match(self.vector_space, query_vector_space)
        q = np.asarray(vectors)
        if q.ndim not in (1, 2) or q.shape[-1] < self.dim or not np.isfinite(q).all():
            raise ValueError("Query width or values do not match the index")
        return truncate_and_normalize(np.atleast_2d(q), self.dim), q.ndim == 1

    def score_all(
        self, query_vecs, *, query_vector_space=None, agg=None, hybrid_alpha=None
    ):
        q, single = self._query(query_vecs, query_vector_space)
        out = self._scores(q, 0, self.num_windows)
        if self.is_multi_vector:
            out = score_document_windows(
                out,
                self.doc_offsets,
                agg=agg or self.default_agg,
                hybrid_alpha=self.default_hybrid_alpha
                if hybrid_alpha is None
                else hybrid_alpha,
            )
        return out[0] if single else out

    def search(
        self,
        query_vecs,
        k=10,
        *,
        query_vector_space=None,
        agg=None,
        hybrid_alpha=None,
        allow_ids=None,
        allow_mask=None,
        rerank_top_r=None,
    ):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be positive")
        q, single = self._query(query_vecs, query_vector_space)
        _, allowed = _resolve_allow_filter(allow_ids, allow_mask, self.num_docs)
        ids = np.full((len(q), k), -1, np.int32)
        scores = np.full((len(q), k), -np.inf, np.float32)
        step = max(1, min(16384, 8_388_608 // max(1, len(q))))
        for a in range(0, self.num_docs, step):
            b = min(self.num_docs, a + step)
            if self.is_multi_vector:
                off = self.doc_offsets[a : b + 1]
                chunk = score_document_windows(
                    self._scores(q, off[0], off[-1]),
                    off - off[0],
                    agg=agg or self.default_agg,
                    hybrid_alpha=self.default_hybrid_alpha
                    if hybrid_alpha is None
                    else hybrid_alpha,
                )
            else:
                chunk = self._scores(q, a, b)
            doc = np.arange(a, b, dtype=np.int32)
            if allowed is not None:
                doc = allowed[np.searchsorted(allowed, a) : np.searchsorted(allowed, b)]
                chunk = chunk[:, doc - a]
            for row, values in enumerate(chunk):
                valid = ids[row] >= 0
                candidate = np.concatenate([ids[row, valid], doc])
                merged = np.concatenate([scores[row, valid], values])
                order = np.argsort(candidate)
                di, sc = _exact_topk_row(merged[order], candidate[order], k)
                ids[row, : len(di)], scores[row, : len(sc)] = di, sc
        return (ids[0], scores[0]) if single else (ids, scores)

    def append(self, vectors, *, doc_offsets=None, vector_space=None):
        validate_vector_space_match(self.vector_space, vector_space)
        if self.is_multi_vector != (doc_offsets is not None):
            raise ValueError("Provide offsets only for multi-vector documents")
        extra = type(self)(
            vectors, mode=self.mode, doc_offsets=doc_offsets, vector_space=vector_space
        )
        offsets = None
        if self.is_multi_vector:
            offsets = np.concatenate(
                [
                    self.doc_offsets,
                    self.num_windows + extra.doc_offsets[1:].astype(np.int64),
                ]
            )
        self.vectors = np.concatenate([self.vectors, extra.vectors])
        if self.scales is not None:
            self.scales = np.concatenate([self.scales, extra.scales])
        self._setup(
            offsets, self.vector_space, self.default_agg, self.default_hybrid_alpha
        )

    def save_mmap(self, dir_path):
        root = Path(dir_path)
        root.mkdir(parents=True, exist_ok=False)
        np.save(root / "vectors.npy", self.vectors, allow_pickle=False)
        if self.scales is not None:
            np.save(root / "scales.npy", self.scales, allow_pickle=False)
        if self.is_multi_vector:
            np.save(root / "offsets.npy", self.doc_offsets, allow_pickle=False)
        meta = dict(
            format="numpy-cosine-v1",
            mode=self.mode,
            vector_space=self.vector_space,
            agg=self.default_agg,
            alpha=self.default_hybrid_alpha,
            multi=self.is_multi_vector,
        )
        (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        return root

    @classmethod
    def load_mmap(cls, dir_path):
        root = Path(dir_path)
        path = root / "manifest.json"
        error = "Unsupported index. Rebuild a NumPy directory from the original corpus."
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 4096:
            raise ValueError(error)
        meta = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") != "numpy-cosine-v1":
            raise ValueError(error)
        dtype = {
            "fp32": "float32",
            "fp16": "float16",
            "int8": "int8",
            "mrl_int8": "int8",
        }.get(meta.get("mode"))
        if not dtype or type(meta.get("multi")) is not bool:
            raise ValueError(error)

        def load(name):
            f = root / (name + ".npy")
            if not f.is_file() or f.is_symlink():
                raise ValueError(error)
            array = np.load(f, allow_pickle=False, mmap_mode="r")
            if not isinstance(array, np.memmap):
                raise ValueError(error)
            return array

        idx = cls.__new__(cls)
        idx.mode = meta["mode"]
        idx.vectors = load("vectors")
        if (
            idx.vectors.ndim != 2
            or idx.vectors.dtype != dtype
            or not idx.vectors.shape[1]
        ):
            raise ValueError(error)
        idx.scales = load("scales") if dtype == "int8" else None
        if idx.scales is not None and (
            idx.scales.shape != (len(idx.vectors),) or idx.scales.dtype != np.float16
        ):
            raise ValueError(error)
        idx._setup(
            load("offsets") if meta["multi"] else None,
            meta["vector_space"],
            meta["agg"],
            meta["alpha"],
        )
        return idx

    def close(self):
        for a in (self.vectors, self.scales):
            if isinstance(a, np.memmap):
                a._mmap.close()
