"""Pure-NumPy hierarchical BGE-TSP and (Length-Quartile, BGE-TSP) offline batch locality scheduler.

This module provides fast, deterministic, zero-MLX offline batch ordering for document and
page workloads using precomputed embeddings (such as `fast-bge-small` ANE 384-D vectors):

1. **Level-1 PDF-Atomic Pooling + Global Mean Centering (`pool_document_centroids`):**
   Groups items strictly by `doc_ids` so multi-page PDFs remain 100% contiguous in their
   original relative page order (`0%` fragmentation vs `91-100%` for flat page sorting).
   Global mean centering (`norm(mu - mean(mu))`) removes narrow-cone embedding anisotropy
   (e.g., BGE's `+0.55` all-pairs cone, doubling same-family separation).
2. **Centered Spherical K-Means + 2-Opt TSP + Bridge Sort (`centered_spherical_kmeans_tsp_order`):**
   Deterministic seeded k-means++ initialization on centered unit document centroids,
   spherical K-Means with Pigeonhole-safe empty-cluster recovery, multi-start nearest-neighbor
   + 2-opt open Hamiltonian path refinement over cluster centroids, and intra-cluster bridge
   projection along `centers[next] - centers[prev]`.
3. **Length-Straggler Control (`schedule_offline_batch_locality`):**
   - `"bge_tsp"`: pure hierarchical Centered SKMeans + 2-Opt TSP + bridge sort (best for
     rolling/continuous decode where static padding does not exist; measured `-16.55%` sync /
     `-14.32%` desync real 40-layer Qwen4-35B-A3B `U(16)` compression and `23-36%`
     `expert_offload.py` miss-byte reduction).
   - `"length_quartile_bge_tsp"`: partitions documents into `n_length_buckets` (default `4`
     quartiles) by document length, then runs Centered SKMeans + 2-Opt TSP independently inside
     each length bucket (cuts static `B=16` padding waste `60.5% -> 29.7%` while retaining
     `-12.0%` `U(16)` compression).
   - `"cluster_length"`: runs Centered SKMeans + 2-Opt TSP, then orders documents within each
     cluster by length.
   - `"auto"`: selects `"length_quartile_bge_tsp"` when `lengths is not None` and
     `num_items >= 2 * batch_size`, else `"bge_tsp"`.

Calibration & Tenant Safety Guardrails
--------------------------------------
- **NEVER slice locality-sorted batches sequentially into `D_design` / `D_cal` calibration
  splits:** Offline batch-locality scheduling intentionally *maximizes* adjacent semantic
  correlation (`rho -> 1`) and places semantically distant regions at opposite ends of the
  TSP tour. Passing a sorted sequence directly into conformal prediction or Learn-then-Test
  (`fast_shared.conformal_ltt`, `fs-7wh6`) without **cluster-level shuffling** and disjoint
  cluster partitioning breaks exchangeability and invalidates finite-sample FWER/risk bounds.
  Use `assert_calibration_split_safe(...)` before constructing calibration splits from any
  `BatchLocalitySchedule`.
- **Single-tenant boundary:** Never enable cross-document session carryover (such as shared
  suffix-tree or KV state) across mutually untrusted tenants even when batching by locality.
"""

from __future__ import annotations

import array
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, islice
import math
from typing import Any, Literal, TypeVar, overload

import numpy as np

__all__ = [
    "BatchLocalitySchedule",
    "VALID_LOCALITY_MODES",
    "apply_batch_order",
    "apply_rolling_lpt_envelope",
    "assert_calibration_split_safe",
    "centered_spherical_kmeans_tsp_order",
    "embed_texts_for_batch_locality",
    "embed_token_sequences_tfidf_svd",
    "pool_document_centroids",
    "restore_batch_order",
    "schedule_offline_batch_locality",
    "schedule_token_batch_locality",
]

LocalityMode = Literal[
    "auto",
    "bge_tsp",
    "length_quartile_bge_tsp",
    "cluster_length",
    "rolling_envelope_tsp",
]
ResolvedLocalityMode = Literal[
    "bge_tsp",
    "length_quartile_bge_tsp",
    "cluster_length",
    "rolling_envelope_tsp",
]

VALID_LOCALITY_MODES: frozenset[str] = frozenset(
    {
        "auto",
        "bge_tsp",
        "length_quartile_bge_tsp",
        "cluster_length",
        "rolling_envelope_tsp",
    }
)
_NORM_EPS: float = 1e-12
_ONEHOT_MATMUL_ELEM_LIMIT: int = 2_000_000
_EXACT_GRAM_MAX_DOCS: int = 400
_EXACT_GRAM_DENSE_ELEM_LIMIT: int = 32_000_000
_MIN_SVD_SKETCH_DIM: int = 1024

_T = TypeVar("_T")


@dataclass(frozen=True)
class BatchLocalitySchedule:
    """Immutable result of offline batch-locality scheduling.

    Attributes
    ----------
    order:
        Length-`N` permutation of `0..N-1` mapping scheduled position `k` to original item index
        `order[k]`. Applying `scheduled = [items[i] for i in schedule.order]` yields the
        locality-scheduled batch stream.
    inverse_order:
        Length-`N` inverse permutation such that `scheduled[inverse_order[i]] == original[i]`
        for every `i in range(N)` (equivalently `restore_batch_order(scheduled, schedule)`
        reconstructs the original input order losslessly).
    mode:
        Resolved concrete scheduling mode: `"bge_tsp"`, `"length_quartile_bge_tsp"`,
        `"cluster_length"`, or `"rolling_envelope_tsp"`.
    doc_order:
        Level-1 document tour (unique document IDs in scheduled order, length `num_docs`).
        Every item belonging to `doc_order[d]` appears contiguously in `order` in its exact
        original relative page order (`0%` multi-page PDF fragmentation).
    cluster_ids:
        Per-item semantic cluster ID in *scheduled* order (length `num_items`), taking values
        in `0..num_clusters - 1`. Under pure tour modes (`"bge_tsp"`, `"length_quartile_bge_tsp"`,
        `"cluster_length"`), clusters form contiguous runs; under `"rolling_envelope_tsp"`,
        Graham-Envelope LPT preemptions can interleave semantic cluster IDs across
        non-contiguous positions while keeping every multi-page document contiguous within its
        cluster.
    adjacent_jumps:
        Length-`max(0, num_docs - 1)` tuple of centered angular jumps
        `1 - cos(u_{t-1}, u_t) in [0.0, 2.0]` between consecutive scheduled documents in the
        global centered document coordinate frame (for diagnostics only; explicit changepoint
        cache resets are empirically dominated by bounded circular/LRU caches).
    num_clusters:
        Number of active non-empty clusters in the schedule.
    num_docs:
        Number of distinct Level-1 atomic documents.
    num_items:
        Number of Level-2 items (pages/requests).
    mean_intra_batch_cos:
        Mean pairwise centered cosine similarity across scheduled item batches of size
        `batch_size` (chunks with `>= 2` items; `0.0` when `batch_size == 1` or `num_items < 2`).
    estimated_pad_waste_ratio:
        Estimated static-batch padding waste fraction in `[0.0, 1.0)`, defined as
        `(sum_b |B_b| * max(L_b) - sum_i L_i) / sum_b |B_b| * max(L_b)` over scheduled batches
        of size `batch_size`, or `None` when `lengths` was not supplied.

    Warning
    -------
    The scheduled order intentionally maximizes adjacent correlation (`rho -> 1`). Never slice
    a scheduled stream sequentially into `D_design` / `D_cal` calibration splits for
    conformal/LTT (`fs-7wh6`) without cluster-level shuffling and disjoint cluster partitioning.
    """

    order: tuple[int, ...]
    inverse_order: tuple[int, ...]
    mode: str
    doc_order: tuple[Any, ...]
    cluster_ids: tuple[int, ...]
    adjacent_jumps: tuple[float, ...]
    num_clusters: int
    num_docs: int
    num_items: int
    mean_intra_batch_cos: float
    estimated_pad_waste_ratio: float | None


# ---------------------------------------------------------------------------
# Fail-Closed Validation Helpers
# ---------------------------------------------------------------------------


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    allow_none: bool = False,
) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be an integer, got None")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (not bool/float), got {value!r}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _validate_embeddings(embeddings: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Validate and convert `embeddings` to contiguous float64 `[N, D]` without NaN/Inf."""
    if isinstance(embeddings, (str, bytes, bytearray)):
        raise ValueError("embeddings must be a 2D numeric array, not str/bytes")
    if isinstance(embeddings, np.ndarray):
        if embeddings.dtype == np.bool_ or not (
            np.issubdtype(embeddings.dtype, np.floating)
            or np.issubdtype(embeddings.dtype, np.integer)
        ):
            raise ValueError(
                f"embeddings must have floating or integer dtype (not bool/object), got {embeddings.dtype}"
            )
        raw = embeddings
    else:
        try:
            raw = np.asarray(embeddings)
        except Exception as exc:
            raise ValueError(f"embeddings could not be converted to a 2D numeric array: {exc}") from exc
        if raw.dtype == np.bool_ or not (
            np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
        ):
            raise ValueError(
                f"embeddings must have floating or integer dtype (not bool/object), got {raw.dtype}"
            )
    if raw.ndim != 2:
        raise ValueError(f"embeddings must be 2D [N, D], got shape {raw.shape}")
    n_items, dim = int(raw.shape[0]), int(raw.shape[1])
    if n_items > 0 and dim < 1:
        raise ValueError(f"embeddings feature dimension D must be >= 1, got shape {raw.shape}")
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("embeddings must not contain NaN or Inf values")
    return arr


def _validate_doc_ids(doc_ids: Sequence[Any] | None, expected_len: int) -> list[Any] | None:
    if doc_ids is None:
        return None
    if isinstance(doc_ids, (str, bytes, bytearray)):
        raise ValueError("doc_ids must be a 1D sequence of document identifiers, not str/bytes")
    if isinstance(doc_ids, np.ndarray):
        if doc_ids.ndim != 1:
            raise ValueError(f"doc_ids must be 1D, got shape {doc_ids.shape}")
        items = doc_ids.tolist()
    else:
        try:
            items = list(doc_ids)
        except TypeError as exc:
            raise ValueError(f"doc_ids must be an iterable sequence: {exc}") from exc
    if len(items) != expected_len:
        raise ValueError(f"doc_ids length ({len(items)}) must match embeddings rows ({expected_len})")
    for idx, val in enumerate(items):
        if val is None or isinstance(val, (bool, np.bool_)):
            raise ValueError(f"doc_ids[{idx}] must not be None or bool")
        if isinstance(val, (float, np.floating)) and math.isnan(float(val)):
            raise ValueError(f"doc_ids[{idx}] must not be NaN")
        try:
            hash(val)
        except TypeError as exc:
            raise ValueError(f"doc_ids[{idx}] must be hashable, got {type(val).__name__}") from exc
    return items


def _require_positive_float(
    value: Any,
    name: str,
    *,
    max_value: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite positive number (not bool), got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return out


def _validate_lengths(
    lengths: Sequence[int | float] | np.ndarray | None,
    expected_len: int,
    *,
    ref_name: str = "embeddings rows",
) -> np.ndarray | None:
    if lengths is None:
        return None
    if isinstance(lengths, (str, bytes, bytearray)):
        raise ValueError("lengths must be a 1D sequence of non-negative numbers, not str/bytes")
    if isinstance(lengths, np.ndarray):
        if lengths.ndim != 1:
            raise ValueError(f"lengths must be 1D, got shape {lengths.shape}")
        if lengths.dtype == np.bool_ or not (
            np.issubdtype(lengths.dtype, np.floating)
            or np.issubdtype(lengths.dtype, np.integer)
        ):
            raise ValueError(
                f"lengths must have numeric dtype (not bool/object), got {lengths.dtype}"
            )
        arr = np.ascontiguousarray(lengths, dtype=np.float64)
    else:
        try:
            seq = list(lengths)
        except TypeError as exc:
            raise ValueError(f"lengths must be an iterable sequence: {exc}") from exc
        for idx, val in enumerate(seq):
            if isinstance(val, (bool, np.bool_)) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"lengths[{idx}] must be a finite non-negative number (not bool), got {val!r}"
                )
        arr = np.asarray(seq, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"lengths must be 1D, got shape {arr.shape}")
    if int(arr.shape[0]) != expected_len:
        raise ValueError(
            f"lengths length ({int(arr.shape[0])}) must match {ref_name} ({expected_len})"
        )
    if arr.size > 0:
        if not np.all(np.isfinite(arr)):
            raise ValueError("lengths must not contain NaN or Inf values")
        if np.any(arr < 0.0):
            raise ValueError("lengths must be non-negative (>= 0)")
    return arr


# ---------------------------------------------------------------------------
# Pure-NumPy Geometry & Clustering Primitives
# ---------------------------------------------------------------------------


def _safe_l2_normalize(x: np.ndarray, eps: float = _NORM_EPS) -> np.ndarray:
    """L2-normalize rows of 2D array `x` safely; zero-norm rows remain exact 0.0 (zero NaNs)."""
    if x.shape[0] == 0:
        return np.empty_like(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    valid = norms > eps
    safe_norms = np.where(valid, norms, 1.0)
    return np.where(valid, x / safe_norms, 0.0)


def _center_unit_vectors(unit_vecs: np.ndarray) -> np.ndarray:
    """Apply global mean centering and safe L2 renormalization over non-zero unit rows `[M, D]`.

    Zero-norm rows (e.g., all-blank pages or PDFs) are excluded from the global mean and remain
    exact `0.0` so blank inputs never shrink the mean or become phantom antipodal unit vectors.
    """
    if unit_vecs.shape[0] == 0:
        return np.empty_like(unit_vecs, dtype=np.float64)
    norms = np.linalg.norm(unit_vecs, axis=1)
    valid = norms > _NORM_EPS
    if not np.any(valid):
        return np.zeros_like(unit_vecs, dtype=np.float64)
    mean_vec = unit_vecs[valid].mean(axis=0, keepdims=True)
    out = np.zeros_like(unit_vecs, dtype=np.float64)
    out[valid] = _safe_l2_normalize(unit_vecs[valid] - mean_vec)
    return out


def _pool_document_centroids_internal(
    x: np.ndarray,
    validated_doc_ids: list[Any] | None,
) -> tuple[list[Any], np.ndarray, np.ndarray, list[list[int]], np.ndarray]:
    """Return `(unique_doc_ids, raw_unit_centroids, centered_unit_centroids, doc_pages, item_unit)`."""
    n_items, dim = int(x.shape[0]), int(x.shape[1])
    if n_items == 0:
        empty = np.empty((0, dim), dtype=np.float64)
        return [], empty, empty.copy(), [], empty.copy()

    item_unit = _safe_l2_normalize(x)
    if validated_doc_ids is None:
        unique_doc_ids: list[Any] = list(range(n_items))
        doc_item_indices: list[list[int]] = [[i] for i in range(n_items)]
        raw_centroids = item_unit.copy()
    else:
        doc_to_idx: dict[Any, int] = {}
        unique_doc_ids = []
        doc_item_indices = []
        item_doc_idx = np.empty(n_items, dtype=np.intp)
        for i, did in enumerate(validated_doc_ids):
            key = (type(did), did)
            d = doc_to_idx.get(key)
            if d is None:
                d = len(unique_doc_ids)
                doc_to_idx[key] = d
                unique_doc_ids.append(did)
                doc_item_indices.append([i])
            else:
                doc_item_indices[d].append(i)
            item_doc_idx[i] = d
        n_docs = len(unique_doc_ids)
        if n_docs == n_items:
            raw_centroids = item_unit.copy()
        else:
            sums = np.zeros((n_docs, dim), dtype=np.float64)
            np.add.at(sums, item_doc_idx, item_unit)
            raw_centroids = _safe_l2_normalize(sums)

    centered_centroids = _center_unit_vectors(raw_centroids)
    return unique_doc_ids, raw_centroids, centered_centroids, doc_item_indices, item_unit


def pool_document_centroids(
    embeddings: np.ndarray | Sequence[Sequence[float]],
    doc_ids: Sequence[Any] | None = None,
    *,
    center: bool = True,
) -> tuple[list[Any], np.ndarray, list[list[int]]]:
    """Pool item embeddings into Level-1 atomic document centroids with optional cone centering.

    Parameters
    ----------
    embeddings:
        2D numeric array `[N, D]` of item (e.g., page) embeddings. Must contain no `NaN`/`Inf`.
        Zero-norm rows are handled safely without `NaN` or divide-by-zero warnings.
    doc_ids:
        Optional length-`N` sequence of hashable document IDs. Items sharing a `doc_id` are
        grouped strictly into one atomic Level-1 document (preserving first-seen document order
        and exact relative item/page order within each document -> `0%` PDF fragmentation).
        When `None`, each item `i` is its own document (`doc_id = i`).
    center:
        If `True` (default), subtract the global document-centroid mean and renormalize each
        centroid to unit norm (`norm(mu - mean(mu))`), removing narrow-cone anisotropy such as
        BGE's `+0.55` global cone. Identical/degenerate vectors cleanly yield exact zero rows.

    Returns
    -------
    tuple[list[Any], np.ndarray, list[list[int]]]
        `(unique_doc_ids, doc_centroids_f64, doc_item_indices)` where `doc_centroids_f64` has
        shape `[N_docs, D]` and `doc_item_indices[d]` lists the original item indices for
        `unique_doc_ids[d]` in strictly ascending original order.
    """
    x = _validate_embeddings(embeddings)
    validated_doc_ids = _validate_doc_ids(doc_ids, int(x.shape[0]))
    unique_doc_ids, raw_centroids, centered_centroids, doc_item_indices, _ = (
        _pool_document_centroids_internal(x, validated_doc_ids)
    )
    return unique_doc_ids, (centered_centroids if center else raw_centroids), doc_item_indices


def _default_cluster_count(n_docs: int, n_clusters: int | None) -> int:
    if n_docs <= 0:
        return 0
    if n_clusters is not None:
        return min(n_clusters, n_docs)
    if n_docs <= 2:
        return n_docs
    return min(n_docs, max(2, min(32, int(round(math.sqrt(n_docs))))))


def _compute_cluster_sums(
    x: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cluster vector sums `[C, D]` and counts `[C]` using BLAS when small."""
    n_docs, dim = int(x.shape[0]), int(x.shape[1])
    counts = np.bincount(labels, minlength=n_clusters)
    if n_clusters * n_docs <= _ONEHOT_MATMUL_ELEM_LIMIT:
        indicator = np.zeros((n_clusters, n_docs), dtype=np.float64)
        indicator[labels, np.arange(n_docs)] = 1.0
        sums = indicator @ x
        return sums, counts

    sums = np.zeros((n_clusters, dim), dtype=np.float64)
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    uniq, first_idx = np.unique(sorted_labels, return_index=True)
    reduced = np.add.reduceat(x[order], first_idx, axis=0)
    sums[uniq] = reduced
    return sums, counts


def _spherical_kmeans_nonzero(
    x: np.ndarray,
    n_clusters: int,
    *,
    seed: int = 0,
    n_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Core spherical k-means++ on strictly non-zero unit rows `[N_nz, D]`."""
    n_docs, dim = int(x.shape[0]), int(x.shape[1])
    c = min(n_clusters, n_docs)
    if c <= 1:
        center0 = _safe_l2_normalize(x.sum(axis=0, keepdims=True))
        return np.zeros(n_docs, dtype=np.int64), center0

    rng = np.random.default_rng(seed)

    # Seeded k-means++ initialization on angular distance 1 - cos(u, c).
    first = int(rng.integers(0, n_docs))
    centers = np.empty((c, dim), dtype=np.float64)
    centers[0] = x[first]
    chosen = np.zeros(n_docs, dtype=np.bool_)
    chosen[first] = True

    min_dist = np.maximum(0.0, 1.0 - (x @ centers[0]))
    min_dist[chosen] = 0.0
    for k in range(1, c):
        weights = min_dist * min_dist
        weights[chosen] = 0.0
        total = float(weights.sum())
        if total > 1e-15:
            probs = weights / total
            nxt = int(rng.choice(n_docs, p=probs))
        else:
            remaining = np.flatnonzero(~chosen)
            if remaining.size == 0:
                nxt = int(rng.integers(0, n_docs))
            else:
                nxt = int(remaining[int(rng.integers(0, remaining.size))])
        chosen[nxt] = True
        centers[k] = x[nxt]
        d_new = np.maximum(0.0, 1.0 - (x @ centers[k]))
        min_dist = np.minimum(min_dist, d_new)
        min_dist[chosen] = 0.0

    labels = np.full(n_docs, -1, dtype=np.int64)
    row_idx = np.arange(n_docs)
    for _ in range(n_iter):
        sims = x @ centers.T
        new_labels = np.argmax(sims, axis=1).astype(np.int64)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        sums, counts = _compute_cluster_sums(x, labels, c)
        empty_clusters = np.flatnonzero(counts == 0)
        if empty_clusters.size > 0:
            assigned_sim = sims[row_idx, labels].copy()
            for k_empty in empty_clusters:
                # Only steal from clusters with >= 2 members (Pigeonhole-safe) whose worst
                # member is not already an exact duplicate of its centroid.
                donor_mask = (counts[labels] > 1) & (assigned_sim < 1.0 - 1e-12)
                if not np.any(donor_mask):
                    break
                candidate_scores = np.where(donor_mask, assigned_sim, 2.0)
                farthest = int(np.argmin(candidate_scores))
                old_cid = int(labels[farthest])
                sums[old_cid] -= x[farthest]
                counts[old_cid] -= 1
                labels[farthest] = int(k_empty)
                sums[int(k_empty)] = x[farthest]
                counts[int(k_empty)] = 1
                assigned_sim[farthest] = 2.0

        non_empty = counts > 0
        if np.any(non_empty):
            centers[non_empty] = _safe_l2_normalize(sums[non_empty])

    # Compact active non-empty clusters so degenerate duplicate inputs never leak empty clusters.
    active = np.unique(labels)
    if active.size < c:
        remap = np.full(c, -1, dtype=np.int64)
        remap[active] = np.arange(active.size, dtype=np.int64)
        labels = remap[labels]
        centers = centers[active]
    return labels, centers


def _spherical_kmeans(
    x: np.ndarray,
    n_clusters: int,
    *,
    seed: int = 0,
    n_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic seeded spherical k-means++ with Pigeonhole-safe empty-cluster recovery.

    Zero-norm rows are excluded from k-means++ initialization, centroid updates, and empty-cluster
    recovery, and are placed cleanly into a dedicated final cluster (when `n_clusters >= 2`) so
    blank documents never oscillate or corrupt valid centroids.

    Returns compacted `(labels, centers)` containing only active non-empty clusters with
    contiguous cluster IDs `0..K_active - 1`.
    """
    n_docs, dim = int(x.shape[0]), int(x.shape[1])
    if n_docs == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, dim), dtype=np.float64)

    norms = np.linalg.norm(x, axis=1)
    nonzero_mask = norms > _NORM_EPS
    if not np.any(nonzero_mask):
        # Degenerate all-zero centered vectors (e.g., identical embeddings): single trivial cluster.
        return np.zeros(n_docs, dtype=np.int64), np.zeros((1, dim), dtype=np.float64)

    c = min(n_clusters, n_docs)
    if c <= 1:
        center0 = _safe_l2_normalize(x[nonzero_mask].sum(axis=0, keepdims=True))
        return np.zeros(n_docs, dtype=np.int64), center0

    if np.all(nonzero_mask):
        return _spherical_kmeans_nonzero(x, c, seed=seed, n_iter=n_iter)

    nonzero_idx = np.flatnonzero(nonzero_mask)
    zero_idx = np.flatnonzero(~nonzero_mask)
    c_nz = min(max(1, c - 1), int(nonzero_idx.size))
    nz_labels, nz_centers = _spherical_kmeans_nonzero(
        x[nonzero_idx], c_nz, seed=seed, n_iter=n_iter
    )
    blank_cid = int(nz_centers.shape[0])
    labels = np.empty(n_docs, dtype=np.int64)
    labels[nonzero_idx] = nz_labels
    labels[zero_idx] = blank_cid
    centers = np.vstack([nz_centers, np.zeros((1, dim), dtype=np.float64)])
    return labels, centers


def _two_opt_open_path(
    centers: np.ndarray,
    *,
    max_two_opt_passes: int = 50,
) -> list[int]:
    """Multi-start nearest-neighbor + 2-opt open Hamiltonian path on angular centroid distances."""
    c = int(centers.shape[0])
    if c <= 2:
        return list(range(c))

    sim = centers @ centers.T
    dist_arr = np.clip(1.0 - sim, 0.0, 2.0)
    norms = np.linalg.norm(centers, axis=1)
    zero_mask = norms <= _NORM_EPS
    if np.any(zero_mask):
        # Zero-norm to zero-norm distance is 0.0.
        both_zero = zero_mask[:, None] & zero_mask[None, :]
        dist_arr = np.where(both_zero, 0.0, dist_arr)
    np.fill_diagonal(dist_arr, 0.0)
    dist = dist_arr.tolist()

    # Build candidate starts deterministically (all starts for C <= 32, bounded subset if C > 32).
    if c <= 32:
        starts = list(range(c))
    else:
        starts = sorted(set(int(v) for v in np.linspace(0, c - 1, 16, dtype=np.int64)))

    greedy_tours: list[tuple[float, list[int]]] = []
    for start in starts:
        unvisited = set(range(c))
        unvisited.remove(start)
        path = [start]
        cur = start
        cost = 0.0
        while unvisited:
            row = dist[cur]
            nxt = min(unvisited, key=lambda j: (row[j], j))
            cost += row[nxt]
            path.append(nxt)
            unvisited.remove(nxt)
            cur = nxt
        greedy_tours.append((cost, path))

    # Refine every start when C <= 16, top-6 greedy tours when 16 < C <= 64, top-1 otherwise.
    greedy_tours.sort(key=lambda item: (item[0], item[1]))
    n_refine = len(greedy_tours) if c <= 16 else (min(6, len(greedy_tours)) if c <= 64 else 1)

    best_path = greedy_tours[0][1]
    best_cost = greedy_tours[0][0]

    for _, init_path in greedy_tours[:n_refine]:
        path = list(init_path)
        for _ in range(max_two_opt_passes):
            improved = False
            for i in range(c - 1):
                for j in range(i + 1, c):
                    if i == 0 and j == c - 1:
                        continue
                    old_e = 0.0
                    new_e = 0.0
                    if i > 0:
                        pi_prev = path[i - 1]
                        old_e += dist[pi_prev][path[i]]
                        new_e += dist[pi_prev][path[j]]
                    if j < c - 1:
                        pj_next = path[j + 1]
                        old_e += dist[path[j]][pj_next]
                        new_e += dist[path[i]][pj_next]
                    if new_e + 1e-12 < old_e:
                        path[i : j + 1] = reversed(path[i : j + 1])
                        improved = True
            if not improved:
                break
        cost = sum(dist[path[k]][path[k + 1]] for k in range(c - 1))
        if cost + 1e-12 < best_cost:
            best_cost = cost
            best_path = path

    return best_path


def _single_cluster_axis(sub_x: np.ndarray) -> np.ndarray:
    """Return a deterministic 1D ordering projection for a single-cluster document set."""
    m = int(sub_x.shape[0])
    if m <= 1:
        return np.zeros(m, dtype=np.float64)
    centered = sub_x - sub_x.mean(axis=0, keepdims=True)
    if not np.any(np.linalg.norm(centered, axis=1) > _NORM_EPS):
        return np.zeros(m, dtype=np.float64)
    # Leading right singular vector via fast Gram eigendecomposition or SVD.
    if m <= int(centered.shape[1]):
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        v = vt[0].copy()
    else:
        gram = centered.T @ centered
        _, eigvecs = np.linalg.eigh(gram)
        v = eigvecs[:, -1].copy()
    j = int(np.argmax(np.abs(v)))
    if v[j] < 0.0:
        v = -v
    return centered @ v


def _order_docs_with_skmeans_tsp(
    centered_docs: np.ndarray,
    *,
    n_clusters: int | None,
    seed: int,
    n_iter: int,
    use_bridge_sort: bool,
    max_two_opt_passes: int,
) -> tuple[list[int], list[int], int]:
    """Run Centered SKMeans + 2-Opt TSP + optional bridge sort on `[N_docs, D]` centered vectors.

    Returns `(doc_idx_order, doc_cluster_ids_in_order, num_clusters)` where cluster IDs are
    contiguous `0..num_clusters - 1` along the final tour order.
    """
    n_docs = int(centered_docs.shape[0])
    if n_docs == 0:
        return [], [], 0
    if n_docs == 1:
        return [0], [0], 1

    norms = np.linalg.norm(centered_docs, axis=1)
    if not np.any(norms > _NORM_EPS):
        return list(range(n_docs)), [0] * n_docs, 1

    eff_c = _default_cluster_count(n_docs, n_clusters)
    if n_docs == 2:
        if eff_c <= 1:
            return [0, 1], [0, 0], 1
        both_nz = norms[0] > _NORM_EPS and norms[1] > _NORM_EPS
        if both_nz and float(np.dot(centered_docs[0], centered_docs[1])) >= 1.0 - 1e-12:
            # Compact two identical non-zero vectors (e.g., inside a 2-doc quartile bucket) into 1 cluster.
            return [0, 1], [0, 0], 1
        if norms[0] <= _NORM_EPS and norms[1] > _NORM_EPS:
            # Place valid doc first and zero-norm blank doc cleanly in trailing cluster 1.
            return [1, 0], [0, 1], 2
        return [0, 1], [0, 1], 2

    nonzero_mask = norms > _NORM_EPS
    if np.all(nonzero_mask):
        labels, centers = _spherical_kmeans_nonzero(
            centered_docs,
            eff_c,
            seed=seed,
            n_iter=n_iter,
        )
        tour = _two_opt_open_path(centers, max_two_opt_passes=max_two_opt_passes)
        nz_to_global: np.ndarray | None = None
        zero_idx_list: list[int] = []
        active_vecs = centered_docs
    else:
        nonzero_idx = np.flatnonzero(nonzero_mask)
        zero_idx_list = np.flatnonzero(~nonzero_mask).tolist()
        if eff_c <= 1:
            ordered_nz = nonzero_idx
            if use_bridge_sort and ordered_nz.size > 1:
                scores = _single_cluster_axis(centered_docs[ordered_nz])
                ordered_nz = ordered_nz[np.argsort(scores, kind="mergesort")]
            combined = ordered_nz.tolist() + zero_idx_list
            return combined, [0] * len(combined), 1

        # Cluster strictly non-zero docs and place all zero-norm blank docs in a dedicated final
        # cluster so blank PDFs never perturb k-means centroids, TSP distances, or bridge axes.
        if n_clusters is not None:
            c_nz = min(max(1, eff_c - 1), int(nonzero_idx.size))
        else:
            c_nz = min(eff_c, 31, int(nonzero_idx.size))
        active_vecs = centered_docs[nonzero_idx]
        labels, centers = _spherical_kmeans_nonzero(
            active_vecs,
            c_nz,
            seed=seed,
            n_iter=n_iter,
        )
        tour = _two_opt_open_path(centers, max_two_opt_passes=max_two_opt_passes)
        nz_to_global = nonzero_idx

    doc_order: list[int] = []
    doc_clusters: list[int] = []
    c_len = len(tour)
    for pos, cid in enumerate(tour):
        members = np.flatnonzero(labels == cid)
        if members.size == 0:
            continue
        if members.size == 1 or not use_bridge_sort:
            ordered_members = members
        elif c_len == 1:
            scores = _single_cluster_axis(active_vecs[members])
            ordered_members = members[np.argsort(scores, kind="mergesort")]
        elif pos == 0:
            # Place items closest to the next cluster at the end of cluster 0.
            scores = active_vecs[members] @ centers[tour[1]]
            ordered_members = members[np.argsort(scores, kind="mergesort")]
        elif pos == c_len - 1:
            # Place items closest to the previous cluster at the start of the last cluster.
            scores = -(active_vecs[members] @ centers[tour[pos - 1]])
            ordered_members = members[np.argsort(scores, kind="mergesort")]
        else:
            bridge = centers[tour[pos + 1]] - centers[tour[pos - 1]]
            bn = float(np.linalg.norm(bridge))
            if bn > _NORM_EPS:
                scores = active_vecs[members] @ (bridge / bn)
            else:
                scores = active_vecs[members] @ centers[tour[pos + 1]]
            ordered_members = members[np.argsort(scores, kind="mergesort")]

        new_cid = 0 if not doc_clusters else (doc_clusters[-1] + 1)
        if nz_to_global is not None:
            mapped_members = nz_to_global[ordered_members].tolist()
        else:
            mapped_members = ordered_members.tolist()
        for d_idx in mapped_members:
            doc_order.append(int(d_idx))
            doc_clusters.append(new_cid)

    if zero_idx_list:
        blank_cid = 0 if not doc_clusters else (doc_clusters[-1] + 1)
        for d_idx in zero_idx_list:
            doc_order.append(int(d_idx))
            doc_clusters.append(blank_cid)

    num_clusters = (doc_clusters[-1] + 1) if doc_clusters else 0
    return doc_order, doc_clusters, num_clusters


# ---------------------------------------------------------------------------
# Diagnostics & Schedule Assembly
# ---------------------------------------------------------------------------


def _compute_adjacent_jumps(
    centered_docs: np.ndarray,
    doc_idx_order: Sequence[int],
) -> tuple[float, ...]:
    n_docs = len(doc_idx_order)
    if n_docs <= 1:
        return ()
    ordered = centered_docs[np.asarray(doc_idx_order, dtype=np.intp)]
    norms = np.linalg.norm(ordered, axis=1)
    dots = np.sum(ordered[:-1] * ordered[1:], axis=1)
    both_zero = (norms[:-1] <= _NORM_EPS) & (norms[1:] <= _NORM_EPS)
    jumps = np.where(both_zero, 0.0, np.clip(1.0 - np.clip(dots, -1.0, 1.0), 0.0, 2.0))
    return tuple(float(v) for v in jumps)


def _compute_mean_intra_batch_cos(
    item_unit: np.ndarray,
    order_arr: np.ndarray,
    batch_size: int,
) -> float:
    n_items = int(order_arr.size)
    if n_items < 2 or batch_size < 2:
        return 0.0
    item_centered = _center_unit_vectors(item_unit)
    ordered = item_centered[order_arr]
    batch_means: list[float] = []
    for start in range(0, n_items, batch_size):
        chunk = ordered[start : start + batch_size]
        m = int(chunk.shape[0])
        if m < 2:
            continue
        # O(m * D) exact mean off-diagonal dot product: (||sum v_i||^2 - sum ||v_i||^2) / (m*(m-1)).
        sum_vec = chunk.sum(axis=0)
        sq_sum_vec = float(np.dot(sum_vec, sum_vec))
        sum_sq_norms = float(np.sum(chunk * chunk))
        mean_cos = (sq_sum_vec - sum_sq_norms) / float(m * (m - 1))
        batch_means.append(float(np.clip(mean_cos, -1.0, 1.0)))
    return float(np.mean(batch_means)) if batch_means else 0.0


def _compute_pad_waste_ratio(
    lengths: np.ndarray | None,
    order_arr: np.ndarray,
    batch_size: int,
) -> float | None:
    if lengths is None:
        return None
    n_items = int(order_arr.size)
    if n_items == 0 or batch_size <= 1:
        return 0.0
    scheduled_lens = lengths[order_arr]
    total_real = 0.0
    total_padded = 0.0
    for start in range(0, n_items, batch_size):
        chunk = scheduled_lens[start : start + batch_size]
        if chunk.size == 0:
            continue
        total_real += float(chunk.sum())
        total_padded += float(chunk.size) * float(chunk.max())
    if total_padded <= 0.0:
        return 0.0
    return float(max(0.0, (total_padded - total_real) / total_padded))


def _build_schedule(
    *,
    mode: ResolvedLocalityMode,
    unique_doc_ids: list[Any],
    doc_item_indices: list[list[int]],
    centered_docs: np.ndarray,
    item_unit: np.ndarray,
    doc_idx_order: list[int],
    doc_cluster_ids_in_order: list[int],
    num_clusters: int,
    batch_size: int,
    lengths: np.ndarray | None,
) -> BatchLocalitySchedule:
    n_items = int(item_unit.shape[0])
    n_docs = len(unique_doc_ids)

    item_order_list: list[int] = []
    item_clusters_list: list[int] = []
    doc_id_tour: list[Any] = []
    for d_idx, cid in zip(doc_idx_order, doc_cluster_ids_in_order):
        doc_id_tour.append(unique_doc_ids[d_idx])
        pages = doc_item_indices[d_idx]
        item_order_list.extend(pages)
        item_clusters_list.extend([cid] * len(pages))

    order_arr = np.asarray(item_order_list, dtype=np.int64)
    inv_arr = np.empty(n_items, dtype=np.int64)
    if n_items > 0:
        inv_arr[order_arr] = np.arange(n_items, dtype=np.int64)

    adjacent_jumps = _compute_adjacent_jumps(centered_docs, doc_idx_order)
    mean_cos = _compute_mean_intra_batch_cos(item_unit, order_arr, batch_size)
    pad_waste = _compute_pad_waste_ratio(lengths, order_arr, batch_size)

    return BatchLocalitySchedule(
        order=tuple(int(i) for i in order_arr.tolist()),
        inverse_order=tuple(int(i) for i in inv_arr.tolist()),
        mode=mode,
        doc_order=tuple(doc_id_tour),
        cluster_ids=tuple(int(c) for c in item_clusters_list),
        adjacent_jumps=adjacent_jumps,
        num_clusters=int(num_clusters),
        num_docs=int(n_docs),
        num_items=int(n_items),
        mean_intra_batch_cos=mean_cos,
        estimated_pad_waste_ratio=pad_waste,
    )


# ---------------------------------------------------------------------------
# Public Scheduling & Helper API
# ---------------------------------------------------------------------------


def centered_spherical_kmeans_tsp_order(
    embeddings: np.ndarray | Sequence[Sequence[float]],
    *,
    doc_ids: Sequence[Any] | None = None,
    n_clusters: int | None = None,
    seed: int = 0,
    n_iter: int = 15,
    use_bridge_sort: bool = True,
    max_two_opt_passes: int = 50,
    batch_size: int = 16,
) -> BatchLocalitySchedule:
    """Compute a hierarchical PDF-atomic Centered Spherical K-Means + 2-Opt TSP + Bridge schedule.

    Level-1 groups items strictly by `doc_ids`, pools unit document centroids, applies global
    mean centering to remove narrow-cone anisotropy, partitions documents via deterministic
    seeded spherical k-means++ (`C = clip(round(sqrt(N_docs)), 2, 32)` clamped to `N_docs`),
    orders clusters via multi-start nearest-neighbor + 2-opt open-path TSP, and orders documents
    inside each cluster along the bridge axis `centers[next] - centers[prev]`. Level-2 expands
    each document's items contiguously in original relative order (`0%` PDF fragmentation).

    Warning
    -------
    Sorted batches maximize adjacent correlation (`rho -> 1`) and MUST NEVER be sliced
    sequentially into `D_design` / `D_cal` calibration splits for conformal/LTT (`fs-7wh6`)
    without cluster-level shuffling.
    """
    eff_n_clusters = _require_int(n_clusters, "n_clusters", min_value=1, allow_none=True)
    eff_seed = _require_int(seed, "seed", min_value=0)
    eff_n_iter = _require_int(n_iter, "n_iter", min_value=1)
    eff_passes = _require_int(max_two_opt_passes, "max_two_opt_passes", min_value=0)
    eff_batch_size = _require_int(batch_size, "batch_size", min_value=1)
    assert eff_seed is not None and eff_n_iter is not None and eff_passes is not None and eff_batch_size is not None

    x = _validate_embeddings(embeddings)
    validated_doc_ids = _validate_doc_ids(doc_ids, int(x.shape[0]))
    unique_doc_ids, _raw_centroids, centered_docs, doc_item_indices, item_unit = (
        _pool_document_centroids_internal(x, validated_doc_ids)
    )

    doc_idx_order, doc_clusters, num_clusters = _order_docs_with_skmeans_tsp(
        centered_docs,
        n_clusters=eff_n_clusters,
        seed=eff_seed,
        n_iter=eff_n_iter,
        use_bridge_sort=bool(use_bridge_sort),
        max_two_opt_passes=eff_passes,
    )
    return _build_schedule(
        mode="bge_tsp",
        unique_doc_ids=unique_doc_ids,
        doc_item_indices=doc_item_indices,
        centered_docs=centered_docs,
        item_unit=item_unit,
        doc_idx_order=doc_idx_order,
        doc_cluster_ids_in_order=doc_clusters,
        num_clusters=num_clusters,
        batch_size=eff_batch_size,
        lengths=None,
    )


def apply_rolling_lpt_envelope(
    order: Sequence[int] | np.ndarray,
    lengths: Sequence[int | float] | np.ndarray,
    *,
    batch_size: int,
    alpha: float = 0.90,
) -> np.ndarray:
    """Guard a locality-ordered stream against continuous-rolling tail-drain stragglers.

    Given a locality-ordered index permutation `order` of `0..N-1` and per-item finite
    non-negative durations `lengths`, iteratively dispatches items as follows:
    - Let `rem_work` be the sum of lengths of all remaining (unlaunched) items and let
      `L_max_rem` be the length of the longest remaining item (breaking length ties in
      favor of `order` to preserve locality on equal-length items).
    - Whenever `L_max_rem > alpha * (rem_work / batch_size)`, launch the longest remaining
      item immediately (LPT preemption); otherwise pop the next unlaunched item from `order`.

    Inductive Graham List-Scheduling Makespan Bound
    -----------------------------------------------
    On `B = batch_size >= 1` identical parallel rolling slots, let `j*` be the job finishing
    last at makespan `C_max = s_{j*} + L_{j*}` when launched at step `k*`. Because all `B`
    slots remain continuously busy throughout `[0, s_{j*}]`, the work launched prior to `k*`
    satisfies `B * s_{j*} <= sum(L) - W_rem(k*)`, so:

        C_max <= (1/B) * sum(L) + (L_{j*} - W_rem(k*) / B).

    By induction over the envelope guard:
    - If `j*` is launched via the locality branch (`L_{j*} <= alpha * W_rem(k*) / B`), then for
      `alpha <= 1` we have `L_{j*} - W_rem(k*) / B <= (alpha - 1) * W_rem(k*) / B <= 0`.
    - If `j*` is launched via the LPT branch, either `j*` is an irreducible giant job launched
      at `k* = 0` (`delta = max(0, L_max - (1/B) * sum(L))`) or `j*` lies in the LPT-protected
      tail (`L_tail = L_{j*}` with `W_rem(k*) >= L_tail`), yielding the exact Graham bound:

        C_max <= (1/B) * sum(L) + max(delta, ((B - 1) / B) * L_tail),

      where `delta = max(0, L_max - (1/B) * sum(L))` for `alpha <= 1` and every non-giant
      straggler is preemptively launched as soon as `W_rem < (B / alpha) * L`, preventing
      long items from being trapped in the final tail drain.

    For `N <= 1` or `batch_size == 1`, returns `order` unchanged (`C_max == sum(L)` with zero
    tail drain).
    """
    if isinstance(order, (str, bytes, bytearray)):
        raise ValueError("order must be a 1D integer permutation of 0..N-1, not str/bytes")
    if isinstance(order, np.ndarray):
        if order.ndim != 1:
            raise ValueError(f"order must be 1D, got shape {order.shape}")
        if order.dtype == np.bool_ or not np.issubdtype(order.dtype, np.integer):
            raise ValueError(
                f"order must have integer dtype (not bool/float/object), got {order.dtype}"
            )
        n_arr = int(order.size)
        if n_arr > 0 and (int(order.min()) < 0 or int(order.max()) >= n_arr):
            raise ValueError(f"order must be a permutation of 0..{n_arr - 1}")
        order_arr = np.ascontiguousarray(order, dtype=np.int64)
    else:
        try:
            order_seq = list(order)
        except TypeError as exc:
            raise ValueError(f"order must be an iterable sequence: {exc}") from exc
        n_seq = len(order_seq)
        validated_order: list[int] = []
        for idx, val in enumerate(order_seq):
            iv = _require_int(val, f"order[{idx}]", min_value=0)
            assert iv is not None
            if iv >= n_seq:
                raise ValueError(f"order must be a permutation of 0..{n_seq - 1}, got {iv}")
            validated_order.append(iv)
        order_arr = np.asarray(validated_order, dtype=np.int64)

    n = int(order_arr.size)
    if n > 0:
        if int(order_arr.min()) < 0 or int(order_arr.max()) >= n:
            raise ValueError(f"order must be a permutation of 0..{n - 1}")
        seen = np.zeros(n, dtype=np.bool_)
        seen[order_arr] = True
        if not bool(seen.all()):
            raise ValueError(f"order must be a permutation of 0..{n - 1} without duplicates")

    if lengths is None:
        raise ValueError("lengths must be provided")
    lens_arr = _validate_lengths(lengths, n, ref_name="order length")
    assert lens_arr is not None

    eff_b = _require_int(batch_size, "batch_size", min_value=1)
    assert eff_b is not None
    eff_alpha = _require_positive_float(alpha, "alpha")

    if n <= 1 or eff_b == 1:
        return order_arr.copy()

    # Stable mergesort over -lengths[order_arr] breaks length ties in favor of `order`.
    lpt_order = order_arr[np.argsort(-lens_arr[order_arr], kind="mergesort")]
    used = np.zeros(n, dtype=np.bool_)
    out = np.empty(n, dtype=np.int64)
    loc_ptr = 0
    lpt_ptr = 0
    rem_work = float(lens_arr.sum())
    inv_b_alpha = eff_alpha / float(eff_b)

    for step in range(n):
        while used[lpt_order[lpt_ptr]]:
            lpt_ptr += 1
        while used[order_arr[loc_ptr]]:
            loc_ptr += 1
        cand_lpt = int(lpt_order[lpt_ptr])
        cand_loc = int(order_arr[loc_ptr])
        if float(lens_arr[cand_lpt]) > inv_b_alpha * rem_work:
            pick = cand_lpt
            lpt_ptr += 1
        else:
            pick = cand_loc
            loc_ptr += 1
        used[pick] = True
        rem_work = max(0.0, rem_work - float(lens_arr[pick]))
        out[step] = pick

    return out


def _canonicalize_svd_columns(u_scaled: np.ndarray) -> np.ndarray:
    """Flip each column sign deterministically so its largest-magnitude entry is non-negative."""
    if u_scaled.size == 0:
        return u_scaled
    pivots = np.argmax(np.abs(u_scaled), axis=0)
    col_idx = np.arange(u_scaled.shape[1])
    signs = np.where(u_scaled[pivots, col_idx] < 0.0, -1.0, 1.0)
    return u_scaled * signs[None, :]


def _fast_orthonormalize_f32(y: np.ndarray) -> np.ndarray:
    """Orthonormalize tall `[N, r]` float32 matrix via float64 `[r, r]` Gram eigendecomposition."""
    if y.shape[1] == 0:
        return y
    y64 = np.asarray(y, dtype=np.float64)
    gram = y64.T @ y64
    eigvals, eigvecs = np.linalg.eigh(gram)
    max_ev = float(eigvals[-1]) if eigvals.size else 0.0
    if max_ev <= 1e-24:
        return np.zeros((y.shape[0], 0), dtype=np.float32)
    keep = eigvals > max(1e-24, max_ev * 1e-12)
    if not np.any(keep):
        return np.zeros((y.shape[0], 0), dtype=np.float32)
    inv_sqrt = 1.0 / np.sqrt(eigvals[keep])
    return (y64 @ (eigvecs[:, keep] * inv_sqrt[None, :])).astype(np.float32)


def _extract_truncated_token_heads(
    token_sequences: Sequence[Sequence[int]],
    max_tokens: int,
) -> tuple[int, np.ndarray | None, np.ndarray | None, list[list[int]] | None]:
    """Validate `token_sequences` strictly and extract up to `max_tokens` integer IDs per doc.

    Returns `(n_docs, flat_toks, lens_i32, fallback_heads)`. `flat_toks` has dtype `uint32`
    when all Python integer IDs fit in `[0, 2^32 - 1]`, or `int64` for signed 64-bit IDs;
    for arbitrary-precision Python ints exceeding `int64`, `fallback_heads` holds validated lists.
    """
    if isinstance(token_sequences, (str, bytes, bytearray)):
        raise ValueError("token_sequences must be a sequence of integer sequences, not str/bytes")

    # Fast path for dense 2D integer ndarray [N, L].
    if isinstance(token_sequences, np.ndarray):
        if token_sequences.ndim == 2 and token_sequences.dtype != np.bool_ and np.issubdtype(
            token_sequences.dtype, np.integer
        ):
            n_docs = int(token_sequences.shape[0])
            eff_len = min(int(token_sequences.shape[1]), max_tokens)
            if n_docs == 0 or eff_len == 0:
                return (
                    n_docs,
                    np.empty(0, dtype=np.int64),
                    np.zeros(n_docs, dtype=np.int32),
                    None,
                )
            sub = np.ascontiguousarray(token_sequences[:, :eff_len])
            if sub.dtype == np.uint64 and int(sub.max()) >= (1 << 63):
                heads_big = [[int(v) for v in row] for row in sub.tolist()]
                return n_docs, None, None, heads_big
            flat = sub.astype(np.int64, copy=False).reshape(-1)
            lens = np.full(n_docs, eff_len, dtype=np.int32)
            return n_docs, flat, lens, None
        if token_sequences.ndim != 1 or token_sequences.dtype != np.object_:
            raise ValueError(
                "token_sequences ndarray must be 2D integer (not bool) or 1D object of sequences, "
                f"got shape={token_sequences.shape}, dtype={token_sequences.dtype}"
            )
        seq_list = token_sequences.tolist()
    else:
        try:
            seq_list = list(token_sequences)
        except TypeError as exc:
            raise ValueError(f"token_sequences must be an iterable sequence: {exc}") from exc

    n_docs = len(seq_list)
    if n_docs == 0:
        return 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), None

    heads: list[Any] = []
    lens_list: list[int] = []
    all_python_seq = True
    for i, seq in enumerate(seq_list):
        if isinstance(seq, (str, bytes, bytearray)):
            raise ValueError(
                f"token_sequences[{i}] must be a sequence of integers, not str/bytes"
            )
        if isinstance(seq, np.ndarray):
            if seq.ndim != 1:
                raise ValueError(f"token_sequences[{i}] must be 1D, got shape {seq.shape}")
            if seq.dtype == np.bool_ or not np.issubdtype(seq.dtype, np.integer):
                raise ValueError(
                    f"token_sequences[{i}] must have integer dtype (not bool/float), got {seq.dtype}"
                )
            h_arr = seq[:max_tokens]
            all_python_seq = False
            heads.append(h_arr)
            lens_list.append(int(h_arr.size))
        elif isinstance(seq, Sequence):
            h = seq[:max_tokens]
            heads.append(h)
            lens_list.append(len(h))
        else:
            try:
                h = list(islice(seq, max_tokens))
            except TypeError as exc:
                raise ValueError(
                    f"token_sequences[{i}] must be an iterable of integers: {exc}"
                ) from exc
            heads.append(h)
            lens_list.append(len(h))

    lens = np.asarray(lens_list, dtype=np.int32)
    tot_u = int(lens.sum())
    if tot_u == 0:
        return n_docs, np.empty(0, dtype=np.int64), lens, None

    if all_python_seq:
        # Materialize flat list once, then C-speed type validation: strictly accepts
        # int/np.integer, strictly rejects bool/np.bool_/float/str/None.
        flat_list = list(chain.from_iterable(heads))
        types_seen = set(map(type, flat_list))
        if types_seen == {int}:
            # Fast C-level conversion via stdlib array('I') -> uint32 (validates 0 <= t < 2^32).
            try:
                buf_u32 = array.array("I", flat_list)
                return n_docs, np.frombuffer(buf_u32, dtype=np.uint32), lens, None
            except OverflowError:
                pass
            try:
                buf_i64 = array.array("q", flat_list)
                return n_docs, np.frombuffer(buf_i64, dtype=np.int64), lens, None
            except OverflowError:
                py_heads = [[int(t) for t in h] for h in heads]
                return n_docs, None, None, py_heads
        valid_types = all(
            issubclass(tp, (int, np.integer)) and not issubclass(tp, (bool, np.bool_))
            for tp in types_seen
        )
        if not valid_types:
            for i, h in enumerate(heads):
                for j, tok in enumerate(h):
                    if isinstance(tok, (bool, np.bool_)) or not isinstance(
                        tok, (int, np.integer)
                    ):
                        raise ValueError(
                            f"token_sequences[{i}][{j}] must be an integer (not bool/float), "
                            f"got {tok!r}"
                        )
        try:
            flat_i64 = np.fromiter(flat_list, dtype=np.int64, count=tot_u)
            return n_docs, flat_i64, lens, None
        except OverflowError:
            py_heads = [[int(t) for t in h] for h in heads]
            return n_docs, None, None, py_heads

    # Mixed ndarray / Python sequence path.
    flat_chunks: list[np.ndarray] = []
    overflowed = False
    for i, h in enumerate(heads):
        if isinstance(h, np.ndarray):
            if h.size == 0:
                continue
            if not overflowed:
                if h.dtype == np.uint64 and int(h.max()) >= (1 << 63):
                    overflowed = True
                else:
                    flat_chunks.append(h.astype(np.int64, copy=False))
        else:
            if not h:
                continue
            types_h = set(map(type, h))
            if types_h != {int}:
                valid_h = all(
                    issubclass(tp, (int, np.integer)) and not issubclass(tp, (bool, np.bool_))
                    for tp in types_h
                )
                if not valid_h:
                    for j, tok in enumerate(h):
                        if isinstance(tok, (bool, np.bool_)) or not isinstance(
                            tok, (int, np.integer)
                        ):
                            raise ValueError(
                                f"token_sequences[{i}][{j}] must be an integer (not bool/float), "
                                f"got {tok!r}"
                            )
            if not overflowed:
                try:
                    flat_chunks.append(np.fromiter(h, dtype=np.int64, count=len(h)))
                except OverflowError:
                    overflowed = True
    if overflowed:
        py_heads = [
            (h.tolist() if isinstance(h, np.ndarray) else [int(t) for t in h]) for h in heads
        ]
        return n_docs, None, None, py_heads
    flat_i64 = np.concatenate(flat_chunks) if flat_chunks else np.empty(0, dtype=np.int64)
    return n_docs, flat_i64, lens, None


def _build_tfidf_coo_from_packed(
    packed: np.ndarray,
    *,
    n_docs: int,
    doc_bits: int,
    min_df: int,
    max_df: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute DF-filtered, L2-row-normalized TF-IDF COO `(rows, cols, vals, n_terms)`."""
    if packed.size == 0 or min_df > max_df:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32), 0

    packed.sort()
    pair_starts = np.flatnonzero(np.concatenate(([True], packed[1:] != packed[:-1])))
    u_packed = packed[pair_starts]
    tf = np.empty(pair_starts.size, dtype=np.int32)
    tf[:-1] = pair_starts[1:] - pair_starts[:-1]
    tf[-1] = packed.size - pair_starts[-1]

    shift = packed.dtype.type(doc_bits)
    doc_mask = packed.dtype.type((1 << doc_bits) - 1)
    terms = u_packed >> shift

    term_starts = np.flatnonzero(np.concatenate(([True], terms[1:] != terms[:-1])))
    df = np.empty(term_starts.size, dtype=np.int32)
    df[:-1] = term_starts[1:] - term_starts[:-1]
    df[-1] = terms.size - term_starts[-1]

    keep_term = (df >= min_df) & (df <= max_df)
    n_terms = int(keep_term.sum())
    if n_terms == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32), 0

    keep_pair = np.repeat(keep_term, df)
    kept_df = df[keep_term]
    cols = np.repeat(np.arange(n_terms, dtype=np.int32), kept_df)
    rows = (u_packed[keep_pair] & doc_mask).astype(np.int32)
    idf = (
        np.log(np.float32(float(n_docs) + 1.0) / (kept_df.astype(np.float32) + np.float32(1.0)))
        + np.float32(1.0)
    )
    vals = np.repeat(idf, kept_df)
    tf_kept = tf[keep_pair]
    gt1 = tf_kept > 1
    if np.any(gt1):
        vals[gt1] *= np.float32(1.0) + np.log(tf_kept[gt1].astype(np.float32))

    row_sq = np.bincount(rows, weights=vals * vals, minlength=n_docs)
    row_inv = np.where(row_sq > 1e-24, 1.0 / np.sqrt(np.maximum(row_sq, 1e-24)), 0.0).astype(
        np.float32
    )
    vals *= row_inv[rows]
    return rows, cols, vals, n_terms


def _build_tfidf_coo_general(
    heads: list[list[int]],
    *,
    include_bigrams: bool,
    min_df: int,
    max_df: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact dictionary fallback for negative/huge token IDs or `N >= 2^21`."""
    n_docs = len(heads)
    if n_docs == 0 or min_df > max_df:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32), 0

    df_counts: dict[Any, int] = {}
    doc_tfs: list[dict[Any, int]] = []
    for h in heads:
        tf_map: dict[Any, int] = {}
        for tok in h:
            key: Any = tok
            tf_map[key] = tf_map.get(key, 0) + 1
        if include_bigrams and len(h) >= 2:
            for a, b in zip(h[:-1], h[1:]):
                bkey: Any = (a, b)
                tf_map[bkey] = tf_map.get(bkey, 0) + 1
        for k in tf_map:
            df_counts[k] = df_counts.get(k, 0) + 1
        doc_tfs.append(tf_map)

    vocab: dict[Any, int] = {}
    kept_dfs: list[int] = []
    for k, cnt in df_counts.items():
        if min_df <= cnt <= max_df:
            vocab[k] = len(vocab)
            kept_dfs.append(cnt)
    n_terms = len(vocab)
    if n_terms == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32), 0

    idf = (
        np.log((float(n_docs) + 1.0) / (np.asarray(kept_dfs, dtype=np.float64) + 1.0)) + 1.0
    ).astype(np.float32)

    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    for doc_i, tf_map in enumerate(doc_tfs):
        sq = 0.0
        doc_entries: list[tuple[int, float]] = []
        for k, cnt in tf_map.items():
            col = vocab.get(k)
            if col is None:
                continue
            w = (1.0 + math.log(float(cnt))) * float(idf[col])
            doc_entries.append((col, w))
            sq += w * w
        if sq > 1e-24:
            inv = 1.0 / math.sqrt(sq)
            for col, w in doc_entries:
                rows_l.append(doc_i)
                cols_l.append(col)
                vals_l.append(w * inv)

    if not rows_l:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32), 0

    return (
        np.asarray(rows_l, dtype=np.int32),
        np.asarray(cols_l, dtype=np.int32),
        np.asarray(vals_l, dtype=np.float32),
        n_terms,
    )


def embed_token_sequences_tfidf_svd(
    token_sequences: Sequence[Sequence[int]],
    *,
    max_tokens: int = 64,
    n_components: int = 32,
    include_bigrams: bool = True,
    min_df: int = 2,
    max_df_ratio: float = 0.85,
    n_power_iter: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """Zero-ANE, pure-NumPy token-prefix TF-IDF + truncated SVD (`tok64_svd32`) embeddings.

    Constructs deterministic unit-sphere document embeddings directly from already-tokenized
    integer ID sequences with zero MLX, ANE, Core ML, sklearn, or scipy dependencies:

    1. Truncates each sequence to its first `max_tokens` integer token IDs.
    2. Builds DF-filtered unigram (+ optional exact/hashed bigram) sublinear TF-IDF keeping
       only terms with `min_df <= df <= floor(max_df_ratio * N)` and L2-normalizing non-zero
       document rows. When `N == 0`, `min_df > max_df`, or the filtered vocabulary is empty,
       returns finite zero vectors cleanly without crashing or producing `NaN`.
    3. Projects onto the top `n_components` latent singular axes using:
       - Exact Gram eigendecomposition (`np.linalg.eigh(X @ X.T)`) for `N <= 400`, and
       - Deterministic `n_power_iter`-iteration randomized subspace SVD for `N > 400`.
    4. L2-normalizes non-zero output rows to the unit sphere (zero rows remain exact `0.0`).

    Returns
    -------
    np.ndarray
        Contiguous `float32` array of shape `(len(token_sequences), n_components)`.
    """
    eff_max_tokens = _require_int(max_tokens, "max_tokens", min_value=1)
    eff_n_components = _require_int(n_components, "n_components", min_value=1)
    if not isinstance(include_bigrams, bool):
        raise ValueError(f"include_bigrams must be a bool, got {include_bigrams!r}")
    eff_min_df = _require_int(min_df, "min_df", min_value=1)
    eff_max_df_ratio = _require_positive_float(max_df_ratio, "max_df_ratio", max_value=1.0)
    eff_n_power_iter = _require_int(n_power_iter, "n_power_iter", min_value=0)
    eff_seed = _require_int(seed, "seed", min_value=0)
    assert (
        eff_max_tokens is not None
        and eff_n_components is not None
        and eff_min_df is not None
        and eff_n_power_iter is not None
        and eff_seed is not None
    )

    n_docs, flat_toks, lens, fallback_heads = _extract_truncated_token_heads(
        token_sequences, eff_max_tokens
    )
    if n_docs == 0:
        return np.empty((0, eff_n_components), dtype=np.float32)

    max_df = int(math.floor(eff_max_df_ratio * float(n_docs)))
    if eff_min_df > max_df:
        return np.zeros((n_docs, eff_n_components), dtype=np.float32)

    if fallback_heads is not None:
        rows, cols, vals, n_terms = _build_tfidf_coo_general(
            fallback_heads,
            include_bigrams=include_bigrams,
            min_df=eff_min_df,
            max_df=max_df,
        )
    else:
        assert flat_toks is not None and lens is not None
        tot_u = int(flat_toks.size)
        if tot_u == 0:
            return np.zeros((n_docs, eff_n_components), dtype=np.float32)
        min_tok = int(flat_toks.min())
        max_tok = int(flat_toks.max())
        if (
            n_docs > _EXACT_GRAM_MAX_DOCS
            and n_docs <= 8192
            and min_tok >= 0
            and max_tok < (1 << 18)
        ):
            # Ultra-fast uint32 packing: 1-bit tag | 18-bit exact unigram / hashed bigram | 13-bit doc.
            u_toks_u32 = flat_toks.astype(np.uint32, copy=False)
            u_docs_u32 = np.repeat(np.arange(n_docs, dtype=np.uint32), lens)
            doc_bits_u32 = np.uint32(13)
            u_pack = (u_toks_u32 << doc_bits_u32) | u_docs_u32
            if include_bigrams and tot_u >= 2:
                same_doc = u_docs_u32[1:] == u_docs_u32[:-1]
                a = u_toks_u32[:-1][same_doc]
                b = u_toks_u32[1:][same_doc]
                bh = (a * np.uint32(0x9E3779B1)) ^ (b * np.uint32(0x85EBCA77))
                bh ^= bh >> np.uint32(15)
                bh = (bh & np.uint32(0x3FFFF)) | np.uint32(0x40000)
                b_pack = (bh << doc_bits_u32) | u_docs_u32[:-1][same_doc]
                packed_u32 = np.empty(u_pack.size + b_pack.size, dtype=np.uint32)
                packed_u32[: u_pack.size] = u_pack
                packed_u32[u_pack.size :] = b_pack
            else:
                packed_u32 = u_pack
            rows, cols, vals, n_terms = _build_tfidf_coo_from_packed(
                packed_u32,
                n_docs=n_docs,
                doc_bits=13,
                min_df=eff_min_df,
                max_df=max_df,
            )
        elif min_tok >= 0 and max_tok < (1 << 21) and n_docs < (1 << 21):
            # Exact collision-free uint64 packing: 1-bit tag | 42-bit unigram/bigram | 21-bit doc.
            u_toks_u64 = flat_toks.astype(np.uint64, copy=False)
            u_docs_u64 = np.repeat(np.arange(n_docs, dtype=np.uint64), lens)
            doc_bits_u64 = np.uint64(21)
            u_pack64 = (u_toks_u64 << doc_bits_u64) | u_docs_u64
            if include_bigrams and tot_u >= 2:
                same_doc = u_docs_u64[1:] == u_docs_u64[:-1]
                b_pack64 = (
                    (np.uint64(1) << np.uint64(63))
                    | (u_toks_u64[:-1][same_doc] << np.uint64(42))
                    | (u_toks_u64[1:][same_doc] << doc_bits_u64)
                    | u_docs_u64[:-1][same_doc]
                )
                packed_u64 = np.empty(u_pack64.size + b_pack64.size, dtype=np.uint64)
                packed_u64[: u_pack64.size] = u_pack64
                packed_u64[u_pack64.size :] = b_pack64
            else:
                packed_u64 = u_pack64
            rows, cols, vals, n_terms = _build_tfidf_coo_from_packed(
                packed_u64,
                n_docs=n_docs,
                doc_bits=21,
                min_df=eff_min_df,
                max_df=max_df,
            )
        else:
            # General fallback for negative or >21-bit integer token IDs.
            py_heads: list[list[int]] = []
            pos = 0
            for m_len in lens.tolist():
                py_heads.append(flat_toks[pos : pos + m_len].tolist())
                pos += m_len
            rows, cols, vals, n_terms = _build_tfidf_coo_general(
                py_heads,
                include_bigrams=include_bigrams,
                min_df=eff_min_df,
                max_df=max_df,
            )

    if n_terms == 0 or vals.size == 0:
        return np.zeros((n_docs, eff_n_components), dtype=np.float32)

    k = min(eff_n_components, n_docs, n_terms)

    if n_docs <= _EXACT_GRAM_MAX_DOCS:
        # Exact Gram matrix G = X @ X.T (column-blocked if V is extraordinarily large).
        if n_docs * n_terms <= _EXACT_GRAM_DENSE_ELEM_LIMIT:
            x_dense = np.zeros((n_docs, n_terms), dtype=np.float32)
            x_dense[rows, cols] = vals
            gram = (x_dense @ x_dense.T).astype(np.float64)
        else:
            gram = np.zeros((n_docs, n_docs), dtype=np.float64)
            col_chunk = max(1, _EXACT_GRAM_DENSE_ELEM_LIMIT // max(1, n_docs))
            for c0 in range(0, n_terms, col_chunk):
                c1 = min(n_terms, c0 + col_chunk)
                mask = (cols >= c0) & (cols < c1)
                if not np.any(mask):
                    continue
                x_blk = np.zeros((n_docs, c1 - c0), dtype=np.float32)
                x_blk[rows[mask], cols[mask] - c0] = vals[mask]
                gram += (x_blk @ x_blk.T).astype(np.float64)
        eigvals, eigvecs = np.linalg.eigh(gram)
        idx_desc = np.argsort(eigvals)[::-1][:k]
        top_w = np.maximum(eigvals[idx_desc], 0.0)
        max_w = float(top_w[0]) if top_w.size else 0.0
        if max_w <= 1e-24:
            return np.zeros((n_docs, eff_n_components), dtype=np.float32)
        s_vals = np.where(top_w > max_w * 1e-12, np.sqrt(top_w), 0.0)
        u_scaled = _canonicalize_svd_columns(eigvecs[:, idx_desc] * s_vals[None, :])
    else:
        # Deterministic randomized subspace SVD (default n_power_iter=2).
        # When filtered vocab exceeds sketch_dim, project the ALREADY DF-filtered & L2-normalized
        # TF-IDF rows via a deterministic signed-hash subspace embedding (power-of-2 width >= 16*k).
        target_sketch = max(_MIN_SVD_SKETCH_DIM, 16 * eff_n_components)
        sketch_dim = 1 << (target_sketch - 1).bit_length()
        if n_terms > sketch_dim:
            h = (
                np.arange(n_terms, dtype=np.uint64)
                + np.uint64((eff_seed * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF)
            ) * np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(31)
            h *= np.uint64(0x94D049BB133111EB)
            buckets = (h & np.uint64(sketch_dim - 1)).astype(np.int32)
            signs = np.where((h >> np.uint64(63)) == 0, np.float32(1.0), np.float32(-1.0))
            flat_idx = rows.astype(np.int64) * sketch_dim + buckets[cols].astype(np.int64)
            x_mat = (
                np.bincount(flat_idx, weights=(vals * signs[cols]), minlength=n_docs * sketch_dim)
                .astype(np.float32)
                .reshape(n_docs, sketch_dim)
            )
            eff_v = sketch_dim
        else:
            x_mat = np.zeros((n_docs, n_terms), dtype=np.float32)
            x_mat[rows, cols] = vals
            eff_v = n_terms

        k = min(eff_n_components, n_docs, eff_v)
        r = min(k + 4, n_docs, eff_v)
        rng = np.random.default_rng(eff_seed)
        if eff_v <= n_docs and eff_n_power_iter >= 1:
            # V-side randomized subspace iteration: orthonormalizing [eff_v, r] is 2x-4x
            # faster than [n_docs, r] when eff_v <= n_docs (e.g., 1024 <= 2000).
            z_mat = rng.standard_normal((eff_v, r)).astype(np.float32)
            for _ in range(eff_n_power_iter):
                if z_mat.shape[1] == 0:
                    break
                y_mat = x_mat @ z_mat
                z_mat = _fast_orthonormalize_f32(x_mat.T @ y_mat)
            if z_mat.shape[1] == 0:
                return np.zeros((n_docs, eff_n_components), dtype=np.float32)
            y_proj = x_mat @ z_mat  # (n_docs, r_eff) = X @ Z
            y_proj64 = y_proj.astype(np.float64)
            gram_y = y_proj64.T @ y_proj64
            eigvals, eigvecs = np.linalg.eigh(gram_y)
            eff_k = min(k, int(eigvals.size))
            idx_desc = np.argsort(eigvals)[::-1][:eff_k]
            top_w = np.maximum(eigvals[idx_desc], 0.0)
            max_w = float(top_w[0]) if top_w.size else 0.0
            if max_w <= 1e-24:
                return np.zeros((n_docs, eff_n_components), dtype=np.float32)
            keep_mask = top_w > max_w * 1e-12
            v_sel = eigvecs[:, idx_desc] * np.where(keep_mask, 1.0, 0.0)[None, :]
            u_scaled = _canonicalize_svd_columns(y_proj64 @ v_sel)
        else:
            if eff_n_power_iter == 0:
                omega = rng.standard_normal((eff_v, r)).astype(np.float32)
                q_mat = _fast_orthonormalize_f32(x_mat @ omega)
            else:
                q_mat = rng.standard_normal((n_docs, r)).astype(np.float32)
                for _ in range(eff_n_power_iter):
                    if q_mat.shape[1] == 0:
                        break
                    z_mat = x_mat.T @ q_mat
                    q_mat = _fast_orthonormalize_f32(x_mat @ z_mat)

            if q_mat.shape[1] == 0:
                return np.zeros((n_docs, eff_n_components), dtype=np.float32)

            b_mat64 = (x_mat.T @ q_mat).T.astype(np.float64)
            gram_b = b_mat64 @ b_mat64.T
            eigvals, eigvecs = np.linalg.eigh(gram_b)
            eff_k = min(k, int(eigvals.size))
            idx_desc = np.argsort(eigvals)[::-1][:eff_k]
            top_w = np.maximum(eigvals[idx_desc], 0.0)
            max_w = float(top_w[0]) if top_w.size else 0.0
            if max_w <= 1e-24:
                return np.zeros((n_docs, eff_n_components), dtype=np.float32)
            s_vals = np.where(top_w > max_w * 1e-12, np.sqrt(top_w), 0.0)
            u_scaled = _canonicalize_svd_columns(
                (q_mat.astype(np.float64) @ eigvecs[:, idx_desc]) * s_vals[None, :]
            )

    u_norm = _safe_l2_normalize(u_scaled)
    if u_norm.shape[1] < eff_n_components:
        out = np.zeros((n_docs, eff_n_components), dtype=np.float32)
        out[:, : u_norm.shape[1]] = u_norm.astype(np.float32, copy=False)
        return out
    return np.ascontiguousarray(u_norm, dtype=np.float32)


def schedule_offline_batch_locality(
    embeddings: np.ndarray | Sequence[Sequence[float]],
    *,
    doc_ids: Sequence[Any] | None = None,
    lengths: Sequence[int | float] | np.ndarray | None = None,
    mode: LocalityMode = "auto",
    batch_size: int = 16,
    n_clusters: int | None = None,
    n_length_buckets: int = 4,
    envelope_alpha: float = 0.90,
    descending_buckets: bool = False,
    seed: int = 0,
    n_iter: int = 15,
    use_bridge_sort: bool = True,
    max_two_opt_passes: int = 50,
) -> BatchLocalitySchedule:
    """Schedule an offline batch for semantic locality, PDF contiguity, and length-straggler control.

    Parameters
    ----------
    embeddings:
        2D numeric array `[N, D]` of item embeddings (finite, no `NaN`/`Inf`).
    doc_ids:
        Optional length-`N` document identifiers. Items with the same `doc_id` stay strictly
        contiguous in their original relative page order (`0%` multi-page PDF fragmentation).
    lengths:
        Optional length-`N` non-negative sequence of item lengths (e.g., token counts or page
        char counts). Required for `"length_quartile_bge_tsp"`, `"cluster_length"`, and
        `"rolling_envelope_tsp"`. For multi-page documents, quartile/cluster-length ordering
        uses each document's maximum page length (ties broken by total document length), while
        `"rolling_envelope_tsp"` uses total document length (`sum`) at the atomic document level.
    mode:
        - `"auto"`: selects `"length_quartile_bge_tsp"` when `lengths is not None` and
          `num_docs >= 2 * batch_size`, else `"bge_tsp"`.
        - `"bge_tsp"`: pure hierarchical Centered SKMeans + 2-Opt TSP + bridge sort.
        - `"length_quartile_bge_tsp"`: partitions documents into `n_length_buckets` rank
          quartiles by length (ascending by default, or descending when `descending_buckets=True`)
          and runs Centered SKMeans + 2-Opt TSP independently per bucket.
        - `"cluster_length"`: runs Centered SKMeans + 2-Opt TSP, then orders documents within
          each cluster ascending by length.
        - `"rolling_envelope_tsp"`: runs PDF-atomic Centered SKMeans + 2-Opt TSP + bridge sort
          and then applies `apply_rolling_lpt_envelope(..., batch_size=batch_size, alpha=envelope_alpha)`
          at the document level so continuous-rolling tail drain stays bounded while multi-page
          PDF fragmentation remains `0.0%`.
    batch_size:
        Target micro-batch size `B >= 1` used for `"auto"` mode selection, Graham-Envelope LPT
        guarding (`"rolling_envelope_tsp"`), and diagnostic `mean_intra_batch_cos` /
        `estimated_pad_waste_ratio` reporting.
    n_clusters:
        Optional positive cluster count override (clamped to `N_docs` or per-bucket doc count).
    n_length_buckets:
        Number of length buckets for `"length_quartile_bge_tsp"` (default `4` quartiles).
    envelope_alpha:
        Positive Graham-Envelope LPT trigger coefficient `alpha > 0` for
        `"rolling_envelope_tsp"` (default `0.90`).
    descending_buckets:
        If `True`, order `"length_quartile_bge_tsp"` buckets longest-quartile-first instead of
        shortest-quartile-first (default `False`).
    seed:
        Deterministic RNG seed for spherical k-means++ initialization.
    n_iter:
        Maximum spherical K-Means iterations (default `15`).
    use_bridge_sort:
        If `True` (default), order documents inside each cluster along the centroid bridge
        vector `centers[next] - centers[prev]`.
    max_two_opt_passes:
        Maximum 2-opt refinement passes per candidate cluster tour (default `50`).

    Warning
    -------
    Sorted batches maximize adjacent correlation (`rho -> 1`) and MUST NEVER be passed
    sequentially as `D_design` / `D_cal` calibration splits to conformal/LTT (`fs-7wh6`)
    without cluster-level shuffling and disjoint cluster partitioning.
    """
    if not isinstance(mode, str) or mode not in VALID_LOCALITY_MODES:
        raise ValueError(
            f"mode must be one of {sorted(VALID_LOCALITY_MODES)}, got {mode!r}"
        )
    if not isinstance(descending_buckets, bool):
        raise ValueError(f"descending_buckets must be a bool, got {descending_buckets!r}")
    eff_batch_size = _require_int(batch_size, "batch_size", min_value=1)
    eff_n_clusters = _require_int(n_clusters, "n_clusters", min_value=1, allow_none=True)
    eff_n_buckets = _require_int(n_length_buckets, "n_length_buckets", min_value=1)
    eff_envelope_alpha = _require_positive_float(envelope_alpha, "envelope_alpha")
    eff_seed = _require_int(seed, "seed", min_value=0)
    eff_n_iter = _require_int(n_iter, "n_iter", min_value=1)
    eff_passes = _require_int(max_two_opt_passes, "max_two_opt_passes", min_value=0)
    assert (
        eff_batch_size is not None
        and eff_n_buckets is not None
        and eff_seed is not None
        and eff_n_iter is not None
        and eff_passes is not None
    )

    x = _validate_embeddings(embeddings)
    n_items = int(x.shape[0])
    validated_doc_ids = _validate_doc_ids(doc_ids, n_items)
    validated_lengths = _validate_lengths(lengths, n_items)

    unique_doc_ids, _raw_centroids, centered_docs, doc_item_indices, item_unit = (
        _pool_document_centroids_internal(x, validated_doc_ids)
    )
    n_docs = len(unique_doc_ids)

    resolved_mode: ResolvedLocalityMode
    if mode == "auto":
        resolved_mode = (
            "length_quartile_bge_tsp"
            if (validated_lengths is not None and n_docs >= 2 * eff_batch_size)
            else "bge_tsp"
        )
    else:
        resolved_mode = mode  # type: ignore[assignment]

    if (
        resolved_mode in ("length_quartile_bge_tsp", "cluster_length", "rolling_envelope_tsp")
        and validated_lengths is None
    ):
        raise ValueError(f"lengths must be provided when mode={resolved_mode!r}")

    if n_docs == 0:
        return _build_schedule(
            mode=resolved_mode,
            unique_doc_ids=unique_doc_ids,
            doc_item_indices=doc_item_indices,
            centered_docs=centered_docs,
            item_unit=item_unit,
            doc_idx_order=[],
            doc_cluster_ids_in_order=[],
            num_clusters=0,
            batch_size=eff_batch_size,
            lengths=validated_lengths,
        )

    if resolved_mode == "bge_tsp":
        doc_idx_order, doc_clusters, num_clusters = _order_docs_with_skmeans_tsp(
            centered_docs,
            n_clusters=eff_n_clusters,
            seed=eff_seed,
            n_iter=eff_n_iter,
            use_bridge_sort=bool(use_bridge_sort),
            max_two_opt_passes=eff_passes,
        )
        return _build_schedule(
            mode="bge_tsp",
            unique_doc_ids=unique_doc_ids,
            doc_item_indices=doc_item_indices,
            centered_docs=centered_docs,
            item_unit=item_unit,
            doc_idx_order=doc_idx_order,
            doc_cluster_ids_in_order=doc_clusters,
            num_clusters=num_clusters,
            batch_size=eff_batch_size,
            lengths=validated_lengths,
        )

    assert validated_lengths is not None
    doc_max_len = [float(validated_lengths[pages].max()) for pages in doc_item_indices]
    doc_sum_len = [float(validated_lengths[pages].sum()) for pages in doc_item_indices]

    if resolved_mode == "rolling_envelope_tsp":
        base_doc_order, base_doc_clusters, num_clusters = _order_docs_with_skmeans_tsp(
            centered_docs,
            n_clusters=eff_n_clusters,
            seed=eff_seed,
            n_iter=eff_n_iter,
            use_bridge_sort=bool(use_bridge_sort),
            max_two_opt_passes=eff_passes,
        )
        doc_to_cluster = {
            d_idx: cid for d_idx, cid in zip(base_doc_order, base_doc_clusters)
        }
        env_doc_arr = apply_rolling_lpt_envelope(
            base_doc_order,
            doc_sum_len,
            batch_size=eff_batch_size,
            alpha=eff_envelope_alpha,
        )
        doc_idx_order = env_doc_arr.tolist()
        doc_clusters = [doc_to_cluster[d_idx] for d_idx in doc_idx_order]
        return _build_schedule(
            mode="rolling_envelope_tsp",
            unique_doc_ids=unique_doc_ids,
            doc_item_indices=doc_item_indices,
            centered_docs=centered_docs,
            item_unit=item_unit,
            doc_idx_order=doc_idx_order,
            doc_cluster_ids_in_order=doc_clusters,
            num_clusters=num_clusters,
            batch_size=eff_batch_size,
            lengths=validated_lengths,
        )

    if resolved_mode == "cluster_length":
        base_doc_order, base_doc_clusters, num_clusters = _order_docs_with_skmeans_tsp(
            centered_docs,
            n_clusters=eff_n_clusters,
            seed=eff_seed,
            n_iter=eff_n_iter,
            use_bridge_sort=False,
            max_two_opt_passes=eff_passes,
        )
        # Keep the TSP cluster tour fixed, sorting documents ascending by length inside each cluster.
        grouped: list[tuple[int, list[int]]] = []
        for d_idx, cid in zip(base_doc_order, base_doc_clusters):
            if not grouped or grouped[-1][0] != cid:
                grouped.append((cid, [d_idx]))
            else:
                grouped[-1][1].append(d_idx)
        doc_idx_order = []
        doc_clusters = []
        for cid, members in grouped:
            members.sort(key=lambda d: (doc_max_len[d], doc_sum_len[d], d))
            doc_idx_order.extend(members)
            doc_clusters.extend([cid] * len(members))
        return _build_schedule(
            mode="cluster_length",
            unique_doc_ids=unique_doc_ids,
            doc_item_indices=doc_item_indices,
            centered_docs=centered_docs,
            item_unit=item_unit,
            doc_idx_order=doc_idx_order,
            doc_cluster_ids_in_order=doc_clusters,
            num_clusters=num_clusters,
            batch_size=eff_batch_size,
            lengths=validated_lengths,
        )

    # resolved_mode == "length_quartile_bge_tsp"
    if descending_buckets:
        len_sorted_docs = sorted(
            range(n_docs), key=lambda d: (-doc_max_len[d], -doc_sum_len[d], d)
        )
    else:
        len_sorted_docs = sorted(
            range(n_docs), key=lambda d: (doc_max_len[d], doc_sum_len[d], d)
        )
    k_buckets = min(eff_n_buckets, n_docs)
    bucket_splits = np.array_split(np.asarray(len_sorted_docs, dtype=np.int64), k_buckets)

    doc_idx_order = []
    doc_clusters = []
    cluster_offset = 0
    for b_idx, bucket_arr in enumerate(bucket_splits):
        if bucket_arr.size == 0:
            continue
        bucket_docs = bucket_arr.tolist()
        # Use globally centered unit centroids so BGE cone anisotropy is stripped without
        # distorting length-skewed quartiles dominated by one document family.
        sub_centered = centered_docs[bucket_arr]
        local_order, local_clusters, local_num_clusters = _order_docs_with_skmeans_tsp(
            sub_centered,
            n_clusters=eff_n_clusters,
            seed=eff_seed + b_idx,
            n_iter=eff_n_iter,
            use_bridge_sort=bool(use_bridge_sort),
            max_two_opt_passes=eff_passes,
        )
        mapped_docs = [bucket_docs[i] for i in local_order]
        mapped_clusters = list(local_clusters)

        # Orient bucket tour (forward vs reversed) to smooth the quartile seam without changing
        # length bucket monotonicity, internal tour cost, or cluster contiguity.
        if doc_idx_order and len(mapped_docs) > 1:
            prev_vec = centered_docs[doc_idx_order[-1]]
            end_vec = centered_docs[mapped_docs[-1]]
            if (
                float(np.linalg.norm(prev_vec)) > _NORM_EPS
                and float(np.linalg.norm(end_vec)) > _NORM_EPS
            ):
                sim_fwd = float(np.dot(prev_vec, centered_docs[mapped_docs[0]]))
                sim_rev = float(np.dot(prev_vec, end_vec))
                if sim_rev > sim_fwd + 1e-12:
                    mapped_docs.reverse()
                    mapped_clusters.reverse()
                    # Re-number reversed local clusters cleanly to 0..local_num_clusters-1 in tour order.
                    remap_local: dict[int, int] = {}
                    reindexed: list[int] = []
                    for cid in mapped_clusters:
                        new_id = remap_local.get(cid)
                        if new_id is None:
                            new_id = len(remap_local)
                            remap_local[cid] = new_id
                        reindexed.append(new_id)
                    mapped_clusters = reindexed

        doc_idx_order.extend(mapped_docs)
        doc_clusters.extend([cluster_offset + cid for cid in mapped_clusters])
        cluster_offset += local_num_clusters

    return _build_schedule(
        mode="length_quartile_bge_tsp",
        unique_doc_ids=unique_doc_ids,
        doc_item_indices=doc_item_indices,
        centered_docs=centered_docs,
        item_unit=item_unit,
        doc_idx_order=doc_idx_order,
        doc_cluster_ids_in_order=doc_clusters,
        num_clusters=cluster_offset,
        batch_size=eff_batch_size,
        lengths=validated_lengths,
    )


def schedule_token_batch_locality(
    token_sequences: Sequence[Sequence[int]],
    *,
    lengths: Sequence[int | float] | np.ndarray | None = None,
    doc_ids: Sequence[Any] | None = None,
    mode: LocalityMode = "rolling_envelope_tsp",
    batch_size: int = 16,
    max_tokens: int = 64,
    n_components: int = 32,
    include_bigrams: bool = True,
    min_df: int = 2,
    max_df_ratio: float = 0.85,
    n_power_iter: int = 2,
    n_clusters: int | None = None,
    n_length_buckets: int = 4,
    envelope_alpha: float = 0.90,
    descending_buckets: bool = False,
    seed: int = 0,
    n_iter: int = 15,
    use_bridge_sort: bool = True,
    max_two_opt_passes: int = 50,
) -> BatchLocalitySchedule:
    """One-call zero-ANE `tok64_svd32` + offline batch locality scheduler for rolling MoE engines.

    Embeds already-tokenized `token_sequences` via `embed_token_sequences_tfidf_svd(...)` and
    schedules them via `schedule_offline_batch_locality(...)` (defaulting to
    `mode="rolling_envelope_tsp"` with Graham-Envelope LPT tail-drain protection).

    When `lengths is None` and `mode != "bge_tsp"`, automatically derives per-item lengths from
    `len(seq)` of each input token sequence.
    """
    if not isinstance(mode, str) or mode not in VALID_LOCALITY_MODES:
        raise ValueError(
            f"mode must be one of {sorted(VALID_LOCALITY_MODES)}, got {mode!r}"
        )
    if isinstance(token_sequences, (str, bytes, bytearray)):
        raise ValueError("token_sequences must be a sequence of integer sequences, not str/bytes")

    if isinstance(token_sequences, np.ndarray) and token_sequences.ndim == 2:
        seq_input: Any = token_sequences
        derived_lengths: np.ndarray | None = (
            np.full(int(token_sequences.shape[0]), int(token_sequences.shape[1]), dtype=np.int64)
            if (lengths is None and mode != "bge_tsp")
            else None
        )
    elif isinstance(token_sequences, np.ndarray):
        if token_sequences.ndim != 1 or token_sequences.dtype != np.object_:
            raise ValueError(
                "token_sequences ndarray must be 2D integer (not bool) or 1D object of sequences, "
                f"got shape={token_sequences.shape}, dtype={token_sequences.dtype}"
            )
        seq_list = token_sequences.tolist()
        if lengths is None and mode != "bge_tsp":
            materialized: list[Any] = []
            lens_derived: list[int] = []
            for idx, s in enumerate(seq_list):
                if isinstance(s, (str, bytes, bytearray)):
                    raise ValueError(
                        f"token_sequences[{idx}] must be a sequence of integers, not str/bytes"
                    )
                if isinstance(s, np.ndarray):
                    if s.ndim != 1:
                        raise ValueError(f"token_sequences[{idx}] must be 1D, got shape {s.shape}")
                    materialized.append(s)
                    lens_derived.append(int(s.size))
                elif isinstance(s, Sequence):
                    materialized.append(s)
                    lens_derived.append(len(s))
                else:
                    try:
                        s_list = list(s)
                    except TypeError as exc:
                        raise ValueError(
                            f"token_sequences[{idx}] must be an iterable of integers: {exc}"
                        ) from exc
                    materialized.append(s_list)
                    lens_derived.append(len(s_list))
            seq_input = materialized
            derived_lengths = np.asarray(lens_derived, dtype=np.int64)
        else:
            seq_input = seq_list
            derived_lengths = None
    else:
        try:
            seq_list = list(token_sequences)
        except TypeError as exc:
            raise ValueError(f"token_sequences must be an iterable sequence: {exc}") from exc
        if lengths is None and mode != "bge_tsp":
            # Materialize any non-sized iterables once so both embedding and length work cleanly.
            materialized = []
            lens_derived = []
            for idx, s in enumerate(seq_list):
                if isinstance(s, (str, bytes, bytearray)):
                    raise ValueError(
                        f"token_sequences[{idx}] must be a sequence of integers, not str/bytes"
                    )
                if isinstance(s, np.ndarray):
                    if s.ndim != 1:
                        raise ValueError(f"token_sequences[{idx}] must be 1D, got shape {s.shape}")
                    materialized.append(s)
                    lens_derived.append(int(s.size))
                elif isinstance(s, Sequence):
                    materialized.append(s)
                    lens_derived.append(len(s))
                else:
                    try:
                        s_list = list(s)
                    except TypeError as exc:
                        raise ValueError(
                            f"token_sequences[{idx}] must be an iterable of integers: {exc}"
                        ) from exc
                    materialized.append(s_list)
                    lens_derived.append(len(s_list))
            seq_input = materialized
            derived_lengths = np.asarray(lens_derived, dtype=np.int64)
        else:
            seq_input = seq_list
            derived_lengths = None

    embs = embed_token_sequences_tfidf_svd(
        seq_input,
        max_tokens=max_tokens,
        n_components=n_components,
        include_bigrams=include_bigrams,
        min_df=min_df,
        max_df_ratio=max_df_ratio,
        n_power_iter=n_power_iter,
        seed=seed,
    )

    eff_lengths: Sequence[int | float] | np.ndarray | None = (
        lengths if lengths is not None else derived_lengths
    )

    return schedule_offline_batch_locality(
        embs,
        doc_ids=doc_ids,
        lengths=eff_lengths,
        mode=mode,
        batch_size=batch_size,
        n_clusters=n_clusters,
        n_length_buckets=n_length_buckets,
        envelope_alpha=envelope_alpha,
        descending_buckets=descending_buckets,
        seed=seed,
        n_iter=n_iter,
        use_bridge_sort=use_bridge_sort,
        max_two_opt_passes=max_two_opt_passes,
    )


@overload
def apply_batch_order(items: np.ndarray, schedule: BatchLocalitySchedule) -> np.ndarray: ...


@overload
def apply_batch_order(items: tuple[_T, ...], schedule: BatchLocalitySchedule) -> tuple[_T, ...]: ...


@overload
def apply_batch_order(items: Sequence[_T], schedule: BatchLocalitySchedule) -> list[_T]: ...


def apply_batch_order(
    items: Sequence[_T] | np.ndarray,
    schedule: BatchLocalitySchedule,
) -> list[_T] | tuple[_T, ...] | np.ndarray:
    """Reorder `items` into the locality-scheduled order defined by `schedule.order`."""
    if not isinstance(schedule, BatchLocalitySchedule):
        raise ValueError(f"schedule must be a BatchLocalitySchedule, got {type(schedule).__name__}")
    if isinstance(items, (str, bytes, bytearray)):
        raise ValueError("items must be a sequence or ndarray of batch elements, not str/bytes")
    n_expected = len(schedule.order)
    if len(items) != n_expected:
        raise ValueError(
            f"items length ({len(items)}) must match schedule.num_items ({n_expected})"
        )
    if isinstance(items, np.ndarray):
        return items[np.asarray(schedule.order, dtype=np.intp)]
    if isinstance(items, tuple):
        return tuple(items[i] for i in schedule.order)
    return [items[i] for i in schedule.order]


@overload
def restore_batch_order(items: np.ndarray, schedule: BatchLocalitySchedule) -> np.ndarray: ...


@overload
def restore_batch_order(items: tuple[_T, ...], schedule: BatchLocalitySchedule) -> tuple[_T, ...]: ...


@overload
def restore_batch_order(items: Sequence[_T], schedule: BatchLocalitySchedule) -> list[_T]: ...


def restore_batch_order(
    items: Sequence[_T] | np.ndarray,
    schedule: BatchLocalitySchedule,
) -> list[_T] | tuple[_T, ...] | np.ndarray:
    """Restore scheduled `items` back to original submission order via `schedule.inverse_order`.

    Guarantees `restore_batch_order(apply_batch_order(orig, sched), sched) == orig` losslessly
    for `list`, `tuple`, generic `Sequence`, and `np.ndarray` inputs.
    """
    if not isinstance(schedule, BatchLocalitySchedule):
        raise ValueError(f"schedule must be a BatchLocalitySchedule, got {type(schedule).__name__}")
    if isinstance(items, (str, bytes, bytearray)):
        raise ValueError("items must be a sequence or ndarray of batch elements, not str/bytes")
    n_expected = len(schedule.inverse_order)
    if len(items) != n_expected:
        raise ValueError(
            f"items length ({len(items)}) must match schedule.num_items ({n_expected})"
        )
    if isinstance(items, np.ndarray):
        return items[np.asarray(schedule.inverse_order, dtype=np.intp)]
    if isinstance(items, tuple):
        return tuple(items[i] for i in schedule.inverse_order)
    return [items[i] for i in schedule.inverse_order]


def assert_calibration_split_safe(
    schedule: BatchLocalitySchedule,
    design_positions: Sequence[int],
    cal_positions: Sequence[int],
    *,
    require_non_contiguous_clusters: bool = True,
) -> None:
    """Fail-closed guard preventing leaky/non-exchangeable `D_design`/`D_cal` calibration splits.

    Locality-scheduled batches intentionally maximize adjacent correlation (`rho -> 1`) along a
    TSP tour. Slicing a scheduled stream sequentially into `D_design` and `D_cal` violates both
    cluster disjointness (if a cluster straddles the boundary) and cluster exchangeability
    (if `D_design` and `D_cal` occupy disjoint semantic ends of the TSP tour) for conformal/LTT
    calibration (`fs-7wh6`).

    Parameters
    ----------
    schedule:
        The `BatchLocalitySchedule` whose scheduled positions `0..num_items - 1` are being split.
    design_positions:
        Scheduled positions assigned to `D_design`.
    cal_positions:
        Scheduled positions assigned to `D_cal`.
    require_non_contiguous_clusters:
        When `True` (default) and `schedule.num_clusters >= 8` with at least 3 distinct clusters
        in each split (`min(len(d_clusters), len(c_clusters)) >= 3`), rejects splits where all
        design cluster IDs lie strictly below (or strictly above) all calibration cluster IDs — a
        diagnostic signature of sequential slicing of the TSP tour without cluster-level
        shuffling.
    """
    if not isinstance(schedule, BatchLocalitySchedule):
        raise ValueError(f"schedule must be a BatchLocalitySchedule, got {type(schedule).__name__}")
    n = schedule.num_items

    def _validate_positions(positions: Sequence[int], name: str) -> list[int]:
        if isinstance(positions, (str, bytes, bytearray)):
            raise ValueError(f"{name} must be a sequence of integer positions, not str/bytes")
        out: list[int] = []
        for idx, pos in enumerate(positions):
            p = _require_int(pos, f"{name}[{idx}]", min_value=0)
            assert p is not None
            if p >= n:
                raise ValueError(f"{name}[{idx}]={p} out of range for num_items={n}")
            out.append(p)
        if not out:
            raise ValueError(f"{name} must be non-empty")
        if len(set(out)) != len(out):
            raise ValueError(f"{name} must not contain duplicate positions")
        return out

    d_pos = _validate_positions(design_positions, "design_positions")
    c_pos = _validate_positions(cal_positions, "cal_positions")

    overlap_pos = set(d_pos) & set(c_pos)
    if overlap_pos:
        raise ValueError(
            f"Calibration split leakage: design_positions and cal_positions overlap on "
            f"{len(overlap_pos)} position(s)"
        )

    d_clusters = {schedule.cluster_ids[p] for p in d_pos}
    c_clusters = {schedule.cluster_ids[p] for p in c_pos}
    overlap_clusters = d_clusters & c_clusters
    if overlap_clusters:
        raise ValueError(
            "Calibration split leakage: design and calibration splits share locality cluster(s) "
            f"{sorted(overlap_clusters)[:5]}; shuffle and partition strictly at the cluster level "
            "before passing to conformal/LTT (fs-7wh6)"
        )

    if (
        require_non_contiguous_clusters
        and schedule.num_clusters >= 8
        and min(len(d_clusters), len(c_clusters)) >= 3
    ):
        if max(d_clusters) < min(c_clusters) or max(c_clusters) < min(d_clusters):
            raise ValueError(
                "Unsafe contiguous TSP-tour calibration split detected: D_design and D_cal occupy "
                "contiguous opposite halves of the locality tour without cluster-level shuffling "
                "(violates exchangeability for conformal/LTT fs-7wh6)"
            )


def embed_texts_for_batch_locality(
    texts: Sequence[str],
    *,
    engine: Any | None = None,
    mode: str | None = None,
    max_chars: int | None = 2048,
) -> np.ndarray:
    """Lazily embed texts via `fast_bge_small.FastBgeSmall` for offline batch-locality sorting.

    Imports `fast_bge_small` ONLY inside this function when `engine is None` so importing
    `fast_shared.batch_locality` has zero MLX, Core ML, or `fast_bge_small` startup overhead.

    Parameters
    ----------
    texts:
        Sequence of document/page strings.
    engine:
        Optional pre-initialized `FastBgeSmall`-compatible engine exposing
        `encode_documents(texts, mode=...)`. Caller retains ownership (never closed here).
    mode:
        Optional backend mode override (`"ane"`, `"cpu"`, `"gpu"`, `"hetero"`, etc.). When `None`
        (default), instantiating a lazy `FastBgeSmall` defaults to `"ane"`, whereas a caller-supplied
        `engine` receives `mode=None` so its configured `default_mode` is respected.
    max_chars:
        Optional prefix character truncation limit (default `2048`, matching BGE-small's
        512-token window while bounding tokenization time on huge pages). Pass `None` to disable.

    Returns
    -------
    np.ndarray
        Float32 embedding matrix `[len(texts), D]` with `D >= 1` (or `(0, dim)` when empty).
    """
    if isinstance(texts, (str, bytes, bytearray)):
        raise ValueError("texts must be a sequence of strings, not a bare str/bytes")
    if mode is not None and (not isinstance(mode, str) or not mode.strip()):
        raise ValueError(f"mode must be a non-empty string or None, got {mode!r}")
    eff_max_chars = _require_int(max_chars, "max_chars", min_value=1, allow_none=True)

    text_list = list(texts)
    for idx, item in enumerate(text_list):
        if not isinstance(item, str):
            raise ValueError(f"texts[{idx}] must be str, got {type(item).__name__}")

    if not text_list:
        dim = int(getattr(engine, "dim", 384)) if engine is not None else 384
        return np.empty((0, dim), dtype=np.float32)

    clipped = [t[:eff_max_chars] for t in text_list] if eff_max_chars is not None else text_list

    if engine is not None:
        embs = engine.encode_documents(clipped, mode=mode)
    else:
        from fast_bge_small import FastBgeSmall  # noqa: PLC0415

        eff_mode = "ane" if mode is None else mode
        with FastBgeSmall(
            default_mode=eff_mode,
            warmup=False,
            set_wired_limit=False,
        ) as owned_engine:
            embs = owned_engine.encode_documents(clipped, mode=eff_mode)

    out = np.ascontiguousarray(np.asarray(embs, dtype=np.float32))
    if out.ndim != 2 or int(out.shape[0]) != len(text_list) or int(out.shape[1]) < 1:
        raise ValueError(
            f"Expected 2D embeddings with shape ({len(text_list)}, D>=1), got shape {out.shape}"
        )
    if not np.all(np.isfinite(out)):
        raise ValueError("Embedding backend returned NaN or Inf values")
    return out
