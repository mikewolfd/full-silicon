"""Static-CDN Progressive HTTP Range Bundle Packer & Simulator (`fs-j9sa`, `fs-uwa1`, `fs-wjvp`, `fs-kfdo`).

Emits and verifies the frozen Wave-2 static-CDN Range bundle layout (`range_manifest.json` §5.3):
  - `ivf_rslm.meta.bin` (`b"FSRSLM01"`, `<= 4 MiB` whole-GET startup asset) +
    `ivf_rslm.clusters.bin` (unframed 64B-aligned `IVF-RSLM` `osq_2b`/`osq_4b`/`pq4d_c16` cluster
    shards with `SuperKMeans` 1-bit centroid build, `fs-uwa1` `delta_rad` in `sb[:, 1]`,
    zero-norm sentinel `(0.0, +4.0)`, intra-cluster radial sort + 32-doc early-stop sub-blocks,
    and optional `slot_sigma_u8` for cross-shard `fs-gwr8` Stage-2 pooling).
  - `sparse.meta.bin` (`wholeGetShortcut: true`) + `sparse.postings.bin` (pre-encoded
    `wirePlane="tiered_range"` `FSBM0002` or `FSSP0002` postings).
  - `text.meta.bin` (`FSTX0001 v2` `deflate-raw-zdict` carrying `zdict_32k`, `docsPerFrame=8` default
    or `1`, `wholeGetShortcut: true`) + `text.frames.bin` (HTTP Range frames).
  - `range_manifest.json` with SHA-256 strong ETags (`"sha256:..."`), `wholeGetShortcut` flags
    (`<= 4 MiB`), `pinClass` metadata pin floor flags, single-Range-only coalescing (`< 16 KB` gap,
    `<= 12-16` parallel single-Range GETs — NEVER `multipart/byteranges`), and auto-`nprobe`.

Strictly NumPy + Python stdlib only (zero `mlx`, `fast_shared`, or third-party hard imports).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import mmap as mmap_mod
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Literal

import numpy as np

from .bm25_wire import (
    DEFAULT_BLOCK_SIZE,
    FSBM_V2_MAGIC,
    _compute_bm25_posting_scores_f32,
    _decode_vocab_table,
    _unpack_u16_with_overflow,
    align64,
    decode_tiered_doc_list,
    decode_tiered_tf_block,
    open_regular_file_nofollow,
    pack_bm25_wire,
    read_sectioned_container_header,
    require_header_nonneg_int,
    require_strict_int,
    unpack_bit_flag,
    validate_doc_id_perm,
    write_sectioned_container,
)
from .archive_seal import ArchiveAdmission, ArchiveInputError, ArchiveIntegrityError, coerce_public_texts
from .codecs.adaptive_rescore import close_handles
from .codecs.common import (
    DEFAULT_FWHT_SEED,
    QUANT_MODE_ECSQ_4B,
    QUANT_MODE_NTQ_4B,
    QUANT_MODE_OSQ_UNIFORM,
    ROT_MODE_FWHT128X2,
    ROT_MODE_H12_PALEY_FWHT,
    ROT_MODE_Q3_FWHT,
    _is_power_of_two,
    l2_normalize_f32,
    rotate_v3_vectors,
    validate_quant_mode,
    validate_rot_mode,
    validate_v3_dim,
)
from .codecs.osq import (
    NTQ_4B_CENTROIDS_I8,
    NTQ_4B_I8_SCALE,
    encode_osq_2b,
    encode_osq_4b,
    fit_pca_rot_matrix,
    unpack_osq_2b_fastscan_blocks,
    unpack_osq_4b_sdot_codes,
)
from .codecs.pq4d import encode_pq4d_c16_with_codebook, fit_and_encode_pq4d_c16, quantize_sigma_u8
from .backends.cpu import pack_pq4d_c16_fastscan_blocks
from .hybrid import tmm_cc_fuse, tokenize_lexical
from .ivf import (
    _AUTO_NPROBE_COEFF,
    _DELTA_RAD_CLIP,
    _ZERO_NORM_SENTINEL_RADIAL_F16,
    compute_auto_nprobe,
)
from .seekable_text import (
    DEFAULT_ZDICT_BYTES,
    DEFAULT_ZDICT_DOCS_PER_FRAME,
    DictTrainer,
    FrameCodec,
    OffsetEncoding,
    SeekableTextStore,
    open_seekable_text_store,
    pack_seekable_text_split,
)
from .sparse import SparseInvertedIndex, _canonicalize_terms
from .sparse_v2 import (
    FSSP_V2_MAGIC,
    pack_sparse_v2_from_index,
    unpack_u4_nibbles,
)

FSRSLM_V1_MAGIC: bytes = b"FSRSLM01"
FSRSLM_V1_SCHEMA_VERSION: str = "1"
RANGE_MANIFEST_SCHEMA_VERSION: str = "1"
DEFAULT_SUBBLOCK_SIZE: int = 32
DEFAULT_WHOLE_GET_THRESHOLD_BYTES: int = 4 * 1024 * 1024  # 4 MiB (fs-kfdo Part A)
DEFAULT_RANGE_GAP_MERGE_BYTES: int = 16 * 1024  # 16 KiB
DEFAULT_MAX_PARALLEL_RANGES: int = 16
DEFAULT_COLD_START_LIMIT_BYTES: int = 15_000_000  # 15 MB decimal (fs-j9sa gate)
DEFAULT_RTT1_RANGE_BUDGET_P95: int = 430_080  # 420 KiB p95 @ 1M 256D

RslmCodec = Literal["osq_2b", "osq_4b", "pq4d_c16"]
SparseLegKind = Literal["fsbm0002", "fssp0002"]

_POPCNT_U8_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _query_int(value: Any, name: str) -> int:
    """Strict int query argument; a bad value is the caller's fault (`ArchiveInputError`, still a ValueError)."""
    try:
        return require_strict_int(value, name)
    except ValueError as exc:
        raise ArchiveInputError(str(exc)) from exc


def _sealed_entry(admission: ArchiveAdmission, name: str) -> tuple[str, int]:
    try:
        return admission.files[name]
    except KeyError:
        raise ArchiveIntegrityError(f"{name!r} is not part of the sealed archive {admission.root.name}") from None


def _read_regular_bytes_nofollow(path: str | Path) -> bytes:
    """Read a regular non-symlink file atomically via `O_NOFOLLOW`."""
    fp, _ = open_regular_file_nofollow(path)
    try:
        return fp.read()
    finally:
        fp.close()


def _resolve_local_bundle_file(bundle_dir: Path, url: Any, label: str) -> Path:
    """Resolve a manifest asset filename strictly within `bundle_dir` (no path traversal or slashes)."""
    if not isinstance(url, str) or not url or "/" in url or "\\" in url or "\x00" in url or url in (".", ".."):
        raise ValueError(f"Unsafe non-local bundle asset url {url!r} for {label!r}")
    return bundle_dir / url


def sha256_strong_etag(path: str | Path) -> tuple[str, int]:
    """Compute RFC 9110 strong quoted SHA-256 ETag (`\"sha256:...\"`) and exact byte size of a regular file."""
    h = hashlib.sha256()
    nbytes = 0
    fp, _ = open_regular_file_nofollow(path)
    try:
        while True:
            chunk = fp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            nbytes += len(chunk)
    finally:
        fp.close()
    return f'"sha256:{h.hexdigest()}"', nbytes


def default_rot_mode_for_dim(dim: int) -> int:
    """Pick the canonical `.vpack v3` rotation mode for `dim` (`0` for %128, `2` for %96, `1` for Q3)."""
    d = int(dim)
    if d > 0 and d % 128 == 0:
        return ROT_MODE_FWHT128X2
    if d > 0 and d % 96 == 0 and (d // 12) >= 8 and _is_power_of_two(d // 12):
        return ROT_MODE_H12_PALEY_FWHT
    if d > 0 and d % 32 == 0 and d % 3 == 0 and _is_power_of_two(d // 3):
        return ROT_MODE_Q3_FWHT
    raise ValueError(
        f"Unsupported IVF-RSLM dimension {d}; expected dim divisible by 128, 96*(2^k>=8), or 3*(2^k>=32)"
    )


def coalesce_byte_ranges(
    ranges: Sequence[tuple[int, int]],
    *,
    gap_merge_bytes: int = DEFAULT_RANGE_GAP_MERGE_BYTES,
    max_ranges: int = DEFAULT_MAX_PARALLEL_RANGES,
    max_bridge_bytes: int | None = None,
) -> list[tuple[int, int]]:
    """Coalesce byte spans `(start, end)` with gap `< gap_merge_bytes` into single-Range GETs.

    NEVER uses HTTP `multipart/byteranges`: returns sorted, non-overlapping `(start, end)` half-open
    intervals suitable for parallel single-Range `Range: bytes=start-(end-1)` requests.

    To avoid downloading megabytes of unrelated bytes when `len(merged) > max_ranges`, greedy count
    reduction only bridges adjacent gaps `<= max_bridge_bytes` (default `gap_merge_bytes`, i.e. never
    silently bridging gaps `>= gap_merge_bytes` unless the caller explicitly raises `max_bridge_bytes`).
    """
    gap = max(0, int(gap_merge_bytes))
    cap = max(1, int(max_ranges))
    bridge_lim = gap if max_bridge_bytes is None else max(0, int(max_bridge_bytes))
    clean = sorted((int(a), int(b)) for a, b in ranges if int(b) > int(a))
    if not clean:
        return []
    merged: list[list[int]] = [[clean[0][0], clean[0][1]]]
    for a, b in clean[1:]:
        if a - merged[-1][1] < gap:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])

    # Optionally bridge only small gaps (<= bridge_lim) when reducing request count toward cap.
    while len(merged) > cap:
        best_idx = -1
        best_gap = bridge_lim + 1
        for i in range(len(merged) - 1):
            g = merged[i + 1][0] - merged[i][1]
            if g <= bridge_lim and g < best_gap:
                best_gap = g
                best_idx = i
        if best_idx < 0:
            break
        merged[best_idx][1] = max(merged[best_idx][1], merged[best_idx + 1][1])
        del merged[best_idx + 1]

    return [(a, b) for a, b in merged]


def fuse_tmm_cc(
    dense_ids: np.ndarray,
    dense_scores: np.ndarray,
    sparse_ids: np.ndarray,
    sparse_scores: np.ndarray,
    *,
    sparse_weight: float = 0.25,
    top_k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Convex TMM+CC hybrid fusion matching production `fast_search.hybrid.tmm_cc_fuse` (`theoretical_mins=(None, 0.0)`)."""
    w_s = float(sparse_weight)
    if not math.isfinite(w_s) or w_s < 0.0 or w_s > 1.0:
        raise ValueError(f"sparse_weight must be in [0.0, 1.0], got {sparse_weight!r}")
    w_d = 1.0 - w_s
    k = require_strict_int(top_k, "top_k")
    if k <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    d_ids_clean: list[int] = []
    d_sc_clean: list[float] = []
    for did, sc in zip(np.asarray(dense_ids).tolist(), np.asarray(dense_scores).tolist()):
        if int(did) >= 0 and math.isfinite(float(sc)):
            d_ids_clean.append(int(did))
            d_sc_clean.append(float(sc))

    s_ids_clean: list[int] = []
    s_sc_clean: list[float] = []
    for did, sc in zip(np.asarray(sparse_ids).tolist(), np.asarray(sparse_scores).tolist()):
        if int(did) >= 0 and math.isfinite(float(sc)):
            s_ids_clean.append(int(did))
            s_sc_clean.append(float(sc))

    fused = tmm_cc_fuse(
        [(d_ids_clean, d_sc_clean), (s_ids_clean, s_sc_clean)],
        weights=(w_d, w_s),
        top_k=k,
        theoretical_mins=(None, 0.0),
    )
    out_ids = np.full(k, -1, dtype=np.int32)
    out_sc = np.full(k, -1e30, dtype=np.float32)
    for idx, (did, sc) in enumerate(fused):
        out_ids[idx] = np.int32(did)
        out_sc[idx] = np.float32(sc)
    return out_ids, out_sc


# ---------------------------------------------------------------------------
# 1. SuperKMeans 1-Bit Accelerated Spherical Centroid Build (arXiv:2608.14648v1)
# ---------------------------------------------------------------------------


def train_superkmeans_centroids(
    normed: np.ndarray,
    nlist: int,
    *,
    iters: int = 12,
    max_train_samples: int = 32768,
    prefilter_shortlist: int = 32,
    seed: int = DEFAULT_FWHT_SEED + 7,
) -> np.ndarray:
    """Train L2-normalized spherical centroids using 1-bit sign-prefiltered SuperKMeans (`arXiv:2608.14648v1`).

    Uses 1-bit sign vectors (`{-1, +1}`) to accelerate centroid seeding & candidate shortlisting
    when `nlist >= 2 * prefilter_shortlist`, followed by exact FP32 dot verification over the
    shortlisted centroids and spherical Lloyd updates.
    """
    arr = np.ascontiguousarray(normed, dtype=np.float32)
    n_vecs, dim = int(arr.shape[0]), int(arr.shape[1])
    if n_vecs == 0:
        return np.empty((0, dim), dtype=np.float32)
    eff_nlist = max(1, min(int(nlist), n_vecs))
    rng = np.random.default_rng(int(seed))

    n_samp = min(n_vecs, max(int(max_train_samples), eff_nlist * 32))
    if n_samp < n_vecs:
        samp_idx = rng.choice(n_vecs, size=n_samp, replace=False)
        samp = np.ascontiguousarray(arr[samp_idx], dtype=np.float32)
    else:
        samp = arr
        n_samp = n_vecs

    if eff_nlist == 1:
        mean_v = np.mean(samp, axis=0, dtype=np.float64).astype(np.float32)
        nm = float(np.linalg.norm(mean_v))
        if nm > 1e-12:
            return np.ascontiguousarray((mean_v / np.float32(nm))[None, :], dtype=np.float32)
        out = np.zeros((1, dim), dtype=np.float32)
        out[0, 0] = 1.0
        return out

    # Spherical k-means++ seeding
    centroids = np.empty((eff_nlist, dim), dtype=np.float32)
    first = int(rng.integers(0, n_samp))
    centroids[0] = samp[first]
    max_sim = samp @ centroids[0]
    for ci in range(1, eff_nlist):
        d2 = np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * max_sim)
        tot = float(np.sum(d2, dtype=np.float64))
        if tot > 1e-12:
            pick = int(rng.choice(n_samp, p=d2.astype(np.float64) / tot))
        else:
            pick = int(rng.integers(0, n_samp))
        centroids[ci] = samp[pick]
        max_sim = np.maximum(max_sim, samp @ centroids[ci])
    centroids = l2_normalize_f32(centroids)

    # 1-bit sign representation of sample vectors (bounded shortlist_k <= 64 and chunk <= 2048
    # keeps working RAM <= ~130 MB even at nlist=4096, D=256 instead of multi-GB gather temporaries).
    use_1bit = eff_nlist >= max(64, int(prefilter_shortlist) * 2)
    shortlist_k = min(eff_nlist, max(int(prefilter_shortlist), 64))
    samp_sign = np.where(samp >= np.float32(0.0), np.float32(1.0), np.float32(-1.0)) if use_1bit else None

    chunk = 2048 if use_1bit else 8192
    assign = np.empty((n_samp,), dtype=np.int32)
    best_sim = np.empty((n_samp,), dtype=np.float32)
    n_iters = max(1, int(iters))
    for it in range(n_iters):
        # Use 1-bit sign prefilter during early/middle Lloyd passes, exact FP32 on final 2 passes!
        do_prefilter = use_1bit and (it < n_iters - 2)
        cent_t = np.ascontiguousarray(centroids.T, dtype=np.float32)
        cent_sign_t = (
            np.ascontiguousarray(
                np.where(centroids >= np.float32(0.0), np.float32(1.0), np.float32(-1.0)).T,
                dtype=np.float32,
            )
            if do_prefilter
            else None
        )
        for st in range(0, n_samp, chunk):
            ed = min(st + chunk, n_samp)
            m = ed - st
            if do_prefilter and samp_sign is not None and cent_sign_t is not None:
                # SuperKMeans 1-bit coarse prefilter -> shortlist_k exact FP32 verify
                approx = samp_sign[st:ed] @ cent_sign_t
                top_c = np.argpartition(-approx, shortlist_k - 1, axis=1)[:, :shortlist_k]
                # Gather candidate centroids and score exact FP32 inner product
                cand_cents = centroids[top_c]  # [m, shortlist_k, dim]
                exact_s = np.einsum("md,mkd->mk", samp[st:ed], cand_cents, optimize=True)
                best_loc = np.argmax(exact_s, axis=1)
                rows = np.arange(m)
                assign[st:ed] = top_c[rows, best_loc].astype(np.int32)
                best_sim[st:ed] = exact_s[rows, best_loc]
            else:
                sims = samp[st:ed] @ cent_t
                a_blk = np.argmax(sims, axis=1).astype(np.int32)
                assign[st:ed] = a_blk
                best_sim[st:ed] = sims[np.arange(m), a_blk]

        counts = np.bincount(assign, minlength=eff_nlist)
        order = np.argsort(assign, kind="mergesort")
        non_empty = np.flatnonzero(counts > 0)
        if non_empty.size > 0:
            starts = np.zeros((non_empty.size,), dtype=np.int64)
            if non_empty.size > 1:
                np.cumsum(counts[non_empty[:-1]], out=starts[1:])
            sums = np.add.reduceat(samp[order], starts, axis=0)
            centroids[non_empty] = l2_normalize_f32(sums)

        empty_c = np.flatnonzero(counts == 0)
        if empty_c.size > 0:
            worst_idx = np.argpartition(best_sim, min(empty_c.size, n_samp - 1))[: empty_c.size]
            centroids[empty_c] = l2_normalize_f32(samp[worst_idx])

    return np.ascontiguousarray(centroids, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. IVF-RSLM Cluster Shard Layout & Packer (`FSRSLM01`)
# ---------------------------------------------------------------------------


def rslm_cluster_section_offsets(
    sz: int,
    dim: int,
    codec: RslmCodec,
    *,
    has_slot_sigma: bool = True,
) -> dict[str, tuple[int, int]]:
    """Deterministic 64B-aligned byte `(offset, nbytes)` table inside one `ivf_rslm.clusters.bin` blob."""
    if sz <= 0:
        return {"codes": (0, 0), "sb": (0, 0), "ids": (0, 0), "sigma": (0, 0), "total": (0, 0)}
    n_blk = (sz + 31) // 32
    if codec == "osq_2b":
        codes_nb = n_blk * (dim // 4) * 32
    elif codec == "osq_4b":
        codes_nb = sz * (dim // 2)
    elif codec == "pq4d_c16":
        codes_nb = n_blk * (dim // 8) * 32
    else:
        raise ValueError(f"Unsupported IVF-RSLM codec={codec!r}")
    off_sb = align64(codes_nb)
    sb_nb = sz * 4
    off_ids = align64(off_sb + sb_nb)
    ids_nb = sz * 4
    if has_slot_sigma:
        off_sig = align64(off_ids + ids_nb)
        sig_nb = sz
        total = align64(off_sig + sig_nb)
    else:
        off_sig = align64(off_ids + ids_nb)
        sig_nb = 0
        total = off_sig
    return {
        "codes": (0, codes_nb),
        "sb": (off_sb, sb_nb),
        "ids": (off_ids, ids_nb),
        "sigma": (off_sig, sig_nb),
        "total": (0, total),
    }


def _reconstruct_rslm_u_hat(
    codes_raw: np.ndarray,
    sz: int,
    dim: int,
    codec: RslmCodec,
    *,
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
    codebook_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct unscaled quantized rotated residual `u_hat [sz, dim]` float32 for `delta_rad` & `sigma`."""
    if sz == 0:
        return np.empty((0, dim), dtype=np.float32)
    if codec == "osq_2b":
        q_idx = unpack_osq_2b_fastscan_blocks(codes_raw, sz)
        return (np.float32(2.0) * q_idx.astype(np.float32) - np.float32(3.0)).astype(np.float32)
    if codec == "osq_4b":
        q_idx = unpack_osq_4b_sdot_codes(codes_raw)
        if quant_mode == QUANT_MODE_OSQ_UNIFORM:
            return (np.float32(2.0) * q_idx.astype(np.float32) - np.float32(15.0)).astype(np.float32)
        if quant_mode == QUANT_MODE_NTQ_4B:
            return (NTQ_4B_CENTROIDS_I8[q_idx].astype(np.float32) * np.float32(NTQ_4B_I8_SCALE)).astype(
                np.float32
            )
        if quant_mode == QUANT_MODE_ECSQ_4B:
            return (q_idx.astype(np.float32) - np.float32(8.0)).astype(np.float32)
        raise ValueError(f"Unsupported quant_mode={quant_mode}")
    if codec == "pq4d_c16":
        assert codebook_f32 is not None
        n_bytes = dim // 8
        n_blk = (sz + 31) // 32
        codes_u8 = np.transpose(codes_raw[:n_blk], (0, 2, 1)).reshape(n_blk * 32, n_bytes)[:sz]
        nibs = np.empty((sz, 2 * n_bytes), dtype=np.uint8)
        nibs[:, 0::2] = codes_u8 & np.uint8(0x0F)
        nibs[:, 1::2] = codes_u8 >> np.uint8(4)
        return codebook_f32[nibs].reshape(sz, dim).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported codec={codec!r}")


@dataclass
class IvfRslmBuildStats:
    """Build diagnostics for `pack_ivf_rslm_shards`."""

    num_docs: int
    input_dim: int
    dim: int
    nlist: int
    codec: RslmCodec
    rot_mode: int
    quant_mode: int
    meta_bytes: int
    clusters_bytes: int
    mean_cluster_bytes: float
    p95_cluster_bytes: float
    zero_norm_docs: int
    residual_variance_ratio: float
    sigma_scale: float


def pack_ivf_rslm_shards(
    vectors: np.ndarray,
    meta_out_path: str | Path,
    clusters_out_path: str | Path,
    *,
    nlist: int = 1024,
    codec: RslmCodec = "osq_2b",
    target_dim: int | None = None,
    rot_mode: int | None = None,
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    kmeans_iters: int = 12,
    pq_iters: int = 10,
    radial_comp: bool = True,
    radial_sort: bool = True,
    sub_block_size: int = DEFAULT_SUBBLOCK_SIZE,
    include_slot_sigma: bool = True,
    pca_centered: bool = False,
    pca_l2_normalize: bool = True,
    pca_mean_f32: np.ndarray | None = None,
    pca_proj_f16: np.ndarray | None = None,
) -> IvfRslmBuildStats:
    """Build static-CDN `ivf_rslm.meta.bin` (`FSRSLM01`) + `ivf_rslm.clusters.bin` shards.

    Uses Wave 1C canonical uncentered Orthogonal `PCA-256D (L2)` when `target_dim < input_dim`
    (never L2-normalizing after mean-centering), `SuperKMeans` 1-bit centroid build, exact
    spherical M-step (`mu_c[c] == ||mu_c|| * c_unit`), intra-cluster radial descending sort
    (`subBlockSize=32`), `osq_2b`/`osq_4b`/`pq4d_c16` residual quantization, `fs-uwa1` zero-byte
    `delta_rad` in `sb[:, 1]` (zero-norm sentinel `(0.0, +4.0)`), and `1 B/vec` `slot_sigma_u8`
    for cross-shard `fs-gwr8` Stage-2 pooling.
    """
    if codec not in ("osq_2b", "osq_4b", "pq4d_c16"):
        raise ValueError(f"Unsupported IVF-RSLM codec={codec!r}")
    qm = validate_quant_mode(quant_mode) if codec == "osq_4b" else QUANT_MODE_OSQ_UNIFORM
    sb_sz = require_strict_int(sub_block_size, "sub_block_size")
    if sb_sz <= 0 or (sb_sz & 31) != 0:
        raise ValueError(f"sub_block_size must be a positive multiple of 32, got {sb_sz}")
    nl_req = require_strict_int(nlist, "nlist")
    if nl_req <= 0:
        raise ValueError(f"nlist must be positive, got {nl_req}")

    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"vectors must be 2D [N, D], got shape {arr.shape}")
    num_docs, input_dim = int(arr.shape[0]), int(arr.shape[1])
    raw_norms = np.linalg.norm(arr, axis=-1) if num_docs > 0 else np.empty(0, dtype=np.float32)
    zero_mask = raw_norms <= np.float32(1e-12)
    normed_in = l2_normalize_f32(arr)

    # Optional Orthogonal PCA-Rot projection to canonical target_dim (e.g., 256D).
    # Wave 1C lock: default to UNCENTERED Orthogonal PCA + L2 normalize (`pca_mean_f32 == 0`);
    # NEVER L2-normalize after mean-centering (-11.2 pp FiQA trap!).
    has_pca = target_dim is not None and int(target_dim) < input_dim
    if has_pca:
        dim = int(target_dim)  # type: ignore[arg-type]
        if pca_proj_f16 is not None:
            p_proj = np.ascontiguousarray(pca_proj_f16, dtype=np.float16).reshape(input_dim, dim)
            if pca_mean_f32 is not None:
                p_mean = np.ascontiguousarray(pca_mean_f32, dtype=np.float32).reshape(input_dim)
            else:
                p_mean = np.zeros((input_dim,), dtype=np.float32)
            eff_centered = bool(np.any(p_mean != np.float32(0.0)))
            if eff_centered and pca_l2_normalize:
                raise ValueError(
                    "Cannot combine non-zero pca_mean_f32 with pca_l2_normalize=True "
                    "(Wave 1C lock: L2-normalizing after mean-centering collapses retrieval recall)"
                )
        else:
            if pca_centered and pca_l2_normalize:
                raise ValueError(
                    "Cannot combine pca_centered=True with pca_l2_normalize=True "
                    "(Wave 1C lock: use uncentered Orthogonal PCA with L2 normalization)"
                )
            eff_centered = bool(pca_centered)
            if eff_centered and bool(np.any(~zero_mask)):
                p_mean = np.mean(normed_in[~zero_mask], axis=0, dtype=np.float64).astype(np.float32)
            else:
                p_mean = np.zeros((input_dim,), dtype=np.float32)
            p_proj = fit_pca_rot_matrix(normed_in, p_mean, dim, zero_mask=zero_mask, seed=int(fwht_seed))
        p_proj_f32 = np.ascontiguousarray(p_proj.astype(np.float32), dtype=np.float32)
        projected = (normed_in - p_mean[None, :]) @ p_proj_f32 if eff_centered else (normed_in @ p_proj_f32)
        work = l2_normalize_f32(projected) if pca_l2_normalize else np.ascontiguousarray(projected, dtype=np.float32)
        if bool(np.any(zero_mask)):
            work[zero_mask] = np.float32(0.0)
    else:
        dim = input_dim
        p_mean = None
        p_proj = None
        eff_centered = False
        work = normed_in

    eff_rot = default_rot_mode_for_dim(dim) if rot_mode is None else validate_rot_mode(rot_mode)
    validate_v3_dim(dim, rot_mode=eff_rot, has_pca=False)

    mu_f32 = (
        np.mean(work[~zero_mask], axis=0, dtype=np.float64).astype(np.float32)
        if bool(np.any(~zero_mask))
        else np.zeros((dim,), dtype=np.float32)
    )
    global_var = float(np.mean(np.sum((work[~zero_mask] - mu_f32[None, :]) ** 2, axis=1))) if bool(np.any(~zero_mask)) else 1.0

    if num_docs == 0:
        eff_nlist = 0
        centroids_f32 = np.empty((0, dim), dtype=np.float32)
        centroids_f16 = np.empty((0, dim), dtype="<f2")
        mu_c_norms_f32 = np.empty((0,), dtype=np.float32)
        cluster_offsets_u64 = np.zeros((1,), dtype="<u8")
        cluster_sizes_u32 = np.empty((0,), dtype="<u4")
        codebook_f32 = np.zeros((16, 4), dtype=np.float32) if codec == "pq4d_c16" else None
        clusters_blob = b""
        sigma_scale = 0.0
        res_var_ratio = 0.0
    else:
        nz_work = work[~zero_mask]
        if nz_work.shape[0] == 0:
            eff_nlist = 1
            centroids_f32 = np.zeros((1, dim), dtype=np.float32)
            centroids_f32[0, 0] = 1.0
        else:
            centroids_f32 = train_superkmeans_centroids(
                nz_work, nlist=nl_req, iters=kmeans_iters, seed=int(fwht_seed) + 7
            )
            eff_nlist = int(centroids_f32.shape[0])

        # Assign ALL docs to nearest centroid in chunks and compute exact spherical M-step mu_c
        assign = np.empty((num_docs,), dtype=np.int32)
        cent_t = np.ascontiguousarray(centroids_f32.T, dtype=np.float32)
        for st in range(0, num_docs, 16384):
            ed = min(st + 16384, num_docs)
            assign[st:ed] = np.argmax(work[st:ed] @ cent_t, axis=1).astype(np.int32)

        order = np.argsort(assign, kind="stable").astype(np.int32)
        counts = np.bincount(assign, minlength=eff_nlist).astype(np.int32)

        mu_c_f32 = np.zeros((eff_nlist, dim), dtype=np.float32)
        mu_c_norms_f32 = np.zeros((eff_nlist,), dtype=np.float32)
        cursor = 0
        for cid in range(eff_nlist):
            sz = int(counts[cid])
            if sz <= 0:
                continue
            dids = order[cursor : cursor + sz]
            cursor += sz
            nz_d = dids[~zero_mask[dids]]
            if nz_d.size > 0:
                m_vec = np.mean(work[nz_d], axis=0, dtype=np.float64).astype(np.float32)
                nm = float(np.linalg.norm(m_vec))
                mu_c_norms_f32[cid] = np.float32(nm)
                mu_c_f32[cid] = m_vec
                if nm > 1e-12:
                    centroids_f32[cid] = m_vec / np.float32(nm)

        # Quantize centroids to FP16 for compact wire storage, then re-derive exact unit FP32 centroids
        # from the stored FP16 centroids so encoder & browser/WASM decoder share IDENTICAL c_unit!
        centroids_f16 = np.ascontiguousarray(centroids_f32.astype(np.float16), dtype="<f2")
        centroids_f32 = l2_normalize_f32(centroids_f16.astype(np.float32))
        mu_c_f32 = centroids_f32 * mu_c_norms_f32[:, None]
        c_unit_rot = rotate_v3_vectors(centroids_f32, rot_mode=eff_rot, seed=int(fwht_seed))

        codebook_f32: np.ndarray | None = None
        if codec == "pq4d_c16":
            rng_cb = np.random.default_rng(int(fwht_seed) + 1)
            samp_n = min(num_docs, 32768)
            s_idx = rng_cb.choice(num_docs, size=samp_n, replace=False) if samp_n < num_docs else np.arange(num_docs)
            s_res = work[s_idx] - mu_c_f32[assign[s_idx]]
            s_rot = rotate_v3_vectors(s_res, rot_mode=eff_rot, seed=int(fwht_seed))
            codebook_f32, _, _ = fit_and_encode_pq4d_c16(
                s_rot, iters=pq_iters, seed=int(fwht_seed) + 1, use_metal=False, return_scale_bias=True
            )

        # Pass 1: encode each cluster (radial sort, quantize residuals, delta_rad, raw sigma_f32)
        cluster_payloads: list[tuple[bytes, np.ndarray, np.ndarray, np.ndarray]] = []
        inv_sqrt_dm1 = np.float32(1.0 / math.sqrt(max(1, dim - 1)))
        res_var_sum = 0.0
        res_var_cnt = 0
        sigma_max = 0.0

        cursor = 0
        for cid in range(eff_nlist):
            sz = int(counts[cid])
            if sz <= 0:
                cluster_payloads.append(
                    (b"", np.empty((0, 2), dtype="<f2"), np.empty((0,), dtype="<u4"), np.empty((0,), dtype=np.float32))
                )
                continue
            dids = order[cursor : cursor + sz]
            cursor += sz
            x_c = work[dids]
            zm_c = zero_mask[dids]
            c_u = centroids_f32[cid]
            mu_nm = float(mu_c_norms_f32[cid])

            # Intra-cluster radial sort: descending (x @ c_unit) puts highest-alignment docs in early 32-doc sub-blocks
            if radial_sort and sz > 1:
                rad_proj = x_c @ c_u
                rad_key = np.where(zm_c, np.float32(-1e30), rad_proj)
                r_ord = np.lexsort((dids, -rad_key))
                dids = dids[r_ord]
                x_c = x_c[r_ord]
                zm_c = zm_c[r_ord]

            r_c = x_c - mu_c_f32[cid][None, :]
            nz_m = ~zm_c
            if bool(np.any(nz_m)):
                res_var_sum += float(np.sum(r_c[nz_m].astype(np.float64) ** 2))
                res_var_cnt += int(np.sum(nz_m))

            r_rot = rotate_v3_vectors(r_c, rot_mode=eff_rot, seed=int(fwht_seed))
            if codec == "osq_2b":
                codes_arr, sb_c = encode_osq_2b(r_rot, unbiased=True, rot_mode=eff_rot)
                codes_bytes = np.ascontiguousarray(codes_arr, dtype=np.uint8).tobytes()
            elif codec == "osq_4b":
                codes_arr, sb_c = encode_osq_4b(r_rot, unbiased=True, rot_mode=eff_rot, quant_mode=qm)
                codes_bytes = np.ascontiguousarray(codes_arr, dtype=np.uint8).tobytes()
            else:
                assert codebook_f32 is not None
                codes_u32, sb_c = encode_pq4d_c16_with_codebook(
                    r_rot, codebook_f32, mu_f32=None, normalize=False, apply_fwht=False, return_scale_bias=True, use_metal=False
                )
                codes_arr = pack_pq4d_c16_fastscan_blocks(codes_u32)
                codes_bytes = np.ascontiguousarray(codes_arr, dtype=np.uint8).tobytes()

            u_hat = _reconstruct_rslm_u_hat(codes_arr, sz, dim, codec, quant_mode=qm, codebook_f32=codebook_f32)
            s_f32 = sb_c[:, 0].astype(np.float32)

            if radial_comp:
                rad_true = (x_c @ c_u) - np.float32(mu_nm)
                rad_hat = s_f32 * (u_hat @ c_unit_rot[cid])
                delta_rad_f16 = np.clip(rad_true - rad_hat, -_DELTA_RAD_CLIP, _DELTA_RAD_CLIP).astype(np.float16)
                sb_c[:, 1] = delta_rad_f16
                err = r_rot - s_f32[:, None] * u_hat - delta_rad_f16.astype(np.float32)[:, None] * c_unit_rot[cid][None, :]
            else:
                sb_c[:, 1] = np.float16(0.0)
                err = r_rot - s_f32[:, None] * u_hat

            sig_c = np.linalg.norm(err, axis=1).astype(np.float32) * inv_sqrt_dm1
            if bool(np.any(zm_c)):
                sb_c[zm_c, 0] = np.float16(0.0)
                sb_c[zm_c, 1] = _ZERO_NORM_SENTINEL_RADIAL_F16 if radial_comp else np.float16(1.0)
                sig_c[zm_c] = np.float32(0.0)
            if sig_c.size > 0:
                sigma_max = max(sigma_max, float(np.max(sig_c)))

            cluster_payloads.append(
                (codes_bytes, np.ascontiguousarray(sb_c, dtype="<f2"), np.ascontiguousarray(dids, dtype="<u4"), sig_c)
            )

        res_var = (res_var_sum / float(res_var_cnt)) if res_var_cnt > 0 else 0.0
        res_var_ratio = (res_var / global_var) if global_var > 1e-12 else 0.0
        sigma_scale = (sigma_max / 255.0) if (include_slot_sigma and sigma_max > 0.0) else 0.0

        # Pass 2: materialize 64B-aligned contiguous cluster blobs
        cluster_offsets_u64 = np.zeros((eff_nlist + 1,), dtype="<u8")
        cluster_sizes_u32 = counts.astype("<u4", copy=False)
        blob_parts: list[bytes] = []
        cursor_bytes = 0
        for cid, (codes_bytes, sb_c, dids_u32, sig_c) in enumerate(cluster_payloads):
            sz = int(dids_u32.size)
            if sz == 0:
                cluster_offsets_u64[cid + 1] = cursor_bytes
                continue
            layout = rslm_cluster_section_offsets(sz, dim, codec, has_slot_sigma=include_slot_sigma)
            buf = bytearray(layout["total"][1])
            c_off, c_nb = layout["codes"]
            sb_off, sb_nb = layout["sb"]
            id_off, id_nb = layout["ids"]
            buf[c_off : c_off + c_nb] = codes_bytes
            buf[sb_off : sb_off + sb_nb] = sb_c.tobytes()
            buf[id_off : id_off + id_nb] = dids_u32.tobytes()
            if include_slot_sigma:
                sig_off, sig_nb = layout["sigma"]
                if sigma_scale > 0.0:
                    sig_u8 = np.clip(np.ceil(sig_c.astype(np.float64) / sigma_scale), 0.0, 255.0).astype(np.uint8)
                else:
                    sig_u8 = np.zeros(sz, dtype=np.uint8)
                buf[sig_off : sig_off + sig_nb] = sig_u8.tobytes()
            blob_parts.append(bytes(buf))
            cursor_bytes += len(buf)
            cluster_offsets_u64[cid + 1] = cursor_bytes
        clusters_blob = b"".join(blob_parts)

    # Atomic write of ivf_rslm.clusters.bin
    c_target = Path(clusters_out_path)
    c_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{c_target.name}.", dir=str(c_target.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(clusters_blob)
        os.chmod(tmp_p, 0o644)
        os.replace(tmp_p, c_target)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise

    # Build ivf_rslm.meta.bin (`FSRSLM01`)
    meta_sections: dict[str, bytes | np.ndarray] = {
        "centroids_f16": centroids_f16,
        "mu_f32": np.ascontiguousarray(mu_f32, dtype="<f4"),
        "mu_c_norms_f32": np.ascontiguousarray(mu_c_norms_f32, dtype="<f4"),
        "cluster_offsets_u64": cluster_offsets_u64,
        "cluster_sizes_u32": cluster_sizes_u32,
    }
    meta_header: dict[str, Any] = {
        "schemaVersion": FSRSLM_V1_SCHEMA_VERSION,
        "dim": dim,
        "inputDim": input_dim,
        "numDocs": num_docs,
        "nlist": eff_nlist,
        "codec": codec,
        "rotMode": int(eff_rot),
        "quantMode": int(qm),
        "fwhtSeed": int(fwht_seed),
        "residualMuC": True,
        "radialComp": bool(radial_comp),
        "radialSort": bool(radial_sort),
        "subBlockSize": sb_sz,
        "hasSlotSigma": bool(include_slot_sigma),
        "sigmaScale": float(sigma_scale),
        "clustersFile": c_target.name,
        "clustersBytes": len(clusters_blob),
    }
    if has_pca and p_mean is not None and p_proj is not None:
        meta_sections["pca_mean_f32"] = np.ascontiguousarray(p_mean, dtype="<f4")
        meta_sections["pca_proj_f16"] = np.ascontiguousarray(p_proj, dtype="<f2")
        meta_header["pcaProjection"] = {
            "inputDim": input_dim,
            "outputDim": dim,
            "centered": bool(eff_centered),
            "l2Normalize": bool(pca_l2_normalize),
            "meanSection": "pca_mean_f32",
            "projSection": "pca_proj_f16",
        }
    if codebook_f32 is not None:
        meta_sections["codebook_f32"] = np.ascontiguousarray(codebook_f32, dtype="<f4")

    meta_file = write_sectioned_container(meta_out_path, FSRSLM_V1_MAGIC, meta_header, meta_sections)
    cl_lens = np.diff(cluster_offsets_u64).astype(np.int64) if eff_nlist > 0 else np.zeros(1, dtype=np.int64)
    return IvfRslmBuildStats(
        num_docs=num_docs,
        input_dim=input_dim,
        dim=dim,
        nlist=eff_nlist,
        codec=codec,
        rot_mode=int(eff_rot),
        quant_mode=int(qm),
        meta_bytes=meta_file.stat().st_size,
        clusters_bytes=len(clusters_blob),
        mean_cluster_bytes=float(np.mean(cl_lens)),
        p95_cluster_bytes=float(np.percentile(cl_lens, 95)),
        zero_norm_docs=int(np.sum(zero_mask)),
        residual_variance_ratio=float(res_var_ratio),
        sigma_scale=float(sigma_scale),
    )


# ---------------------------------------------------------------------------
# 3. Tiered-Range Sparse Splitter (`FSBM0002` / `FSSP0002` -> meta + postings)
# ---------------------------------------------------------------------------


def split_tiered_sparse_container(
    combined_path: str | Path,
    meta_out_path: str | Path,
    postings_out_path: str | Path,
) -> dict[str, Any]:
    """Split a `wirePlane='tiered_range'` `FSBM0002` or `FSSP0002` file into `(sparse.meta.bin, sparse.postings.bin)`."""
    in_p = Path(combined_path)
    magic, header, _ = read_sectioned_container_header(in_p)
    if magic not in (FSBM_V2_MAGIC, FSSP_V2_MAGIC):
        raise ValueError(f"Expected FSBM0002 or FSSP0002 magic, got {magic!r}")
    if header.get("wirePlane") != "tiered_range":
        raise ValueError(f"Expected wirePlane='tiered_range', got {header.get('wirePlane')!r}")

    val_sec_name = "postings_tf" if magic == FSBM_V2_MAGIC else "postings_val"
    secs = header["sections"]
    raw_bytes = in_p.read_bytes()

    d_meta = secs["postings_doc"]
    v_meta = secs[val_sec_name]
    postings_doc_bytes = raw_bytes[int(d_meta["offset"]) : int(d_meta["offset"]) + int(d_meta["nbytes"])]
    postings_val_bytes = raw_bytes[int(v_meta["offset"]) : int(v_meta["offset"]) + int(v_meta["nbytes"])]

    val_ext_off = align64(len(postings_doc_bytes))
    postings_blob = bytearray(val_ext_off + len(postings_val_bytes))
    postings_blob[: len(postings_doc_bytes)] = postings_doc_bytes
    postings_blob[val_ext_off : val_ext_off + len(postings_val_bytes)] = postings_val_bytes

    p_target = Path(postings_out_path)
    p_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p_target.name}.", dir=str(p_target.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(postings_blob)
        os.chmod(tmp_p, 0o644)
        os.replace(tmp_p, p_target)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise

    meta_secs: dict[str, bytes] = {}
    for sname, smeta in secs.items():
        if sname in ("postings_doc", val_sec_name):
            meta_secs[sname] = b""
        else:
            off, nb = int(smeta["offset"]), int(smeta["nbytes"])
            meta_secs[sname] = raw_bytes[off : off + nb]

    new_header = {k: v for k, v in header.items() if k != "sections"}
    new_header["postingsExternal"] = p_target.name
    new_header["externalPostingsDocOffset"] = 0
    new_header["externalPostingsDocBytes"] = len(postings_doc_bytes)
    new_header["externalPostingsValOffset"] = val_ext_off
    new_header["externalPostingsValBytes"] = len(postings_val_bytes)

    meta_file = write_sectioned_container(meta_out_path, magic, new_header, meta_secs)
    return {
        "magic": magic.decode("ascii"),
        "meta_bytes": meta_file.stat().st_size,
        "postings_bytes": len(postings_blob),
        "postings_doc_bytes": len(postings_doc_bytes),
        "postings_val_bytes": len(postings_val_bytes),
        "doc_id_perm": (
            np.frombuffer(meta_secs["doc_id_perm_u32"], dtype="<u4").copy()
            if "doc_id_perm_u32" in meta_secs and len(meta_secs["doc_id_perm_u32"]) > 0
            else None
        ),
    }


# ---------------------------------------------------------------------------
# 4. Complete Static-CDN Range Bundle Packer (`range_manifest.json` §5.3)
# ---------------------------------------------------------------------------


@dataclass
class RangeBundleBuildStats:
    """End-to-end summary returned by `pack_range_bundle`."""

    bundle_dir: Path
    manifest_path: Path
    bundle_id: str
    num_docs: int
    canonical_dim: int
    sparse_leg: SparseLegKind
    ivf_stats: IvfRslmBuildStats
    sparse_meta_bytes: int
    sparse_postings_bytes: int
    text_meta_bytes: int
    text_frames_bytes: int
    cold_start_bytes: int
    projected_149m_cold_start_mb: float
    total_bundle_bytes: int
    manifest: dict[str, Any]


def project_149m_cold_start_bytes(
    *,
    nlist: int,
    dim: int,
    num_docs_sample: int,
    sparse_meta_bytes: int,
    text_dict_bytes: int,
    docs_per_frame: int,
    sparse_leg: SparseLegKind = "fsbm0002",
    offset_encoding: OffsetEncoding = "u64",
    tokenizer_bytes: int = 250_000,
    tier0_lut_bytes: int = 212_000,
    tier0_starse_bytes: int = 0,
    wasm_bytes: int = 180_000,
    target_docs: int = 1_490_000,
) -> int:
    """Estimate 1.49M-scale cold-start startup payload (centroids + lexicon/doclen + text offsets/zdict + WASM).

    Reflects Wave 1C locks: Tier-0 `StaRSE` is KILLED (`tier0_starse_bytes=0`), Dual Tokenizer is
    `~250 KB` (`160.3 KB` ModernBERT BPE + `89.7 KB` BGE WordPiece), SAFE-QE `FSLUT001` is `~212 KB`,
    and `vpack-core.wasm` is `< 200 KB` gzip.
    """
    # 1. IVF meta: FP16 centroids + mu_f32 + mu_c_norms_f32 + cluster offsets/sizes
    ivf_meta_est = nlist * dim * 2 + dim * 4 + nlist * 4 + (nlist + 1) * 8 + nlist * 4 + 4096
    # 2. Sparse meta:
    #    - FSSP0002 has fixed tokenizer vocabulary (~50K terms, zero doclen_u16): term tables are O(V),
    #      block-max summaries scale weakly with postings density (~2.4 MB @ 1.49M).
    #    - FSBM0002 has open vocab (Heaps' law ~N^0.55) + 2 B/doc doclen_u16.
    n_s = max(1, int(num_docs_sample))
    if sparse_leg == "fssp0002":
        # Fixed vocab (~1.3 MB) + block_max summaries scaling gently with N
        fixed_vocab = min(sparse_meta_bytes, 1_300_000)
        blk_sample = max(0, sparse_meta_bytes - fixed_vocab)
        sparse_meta_est = int(round(fixed_vocab + blk_sample * (float(target_docs) / float(n_s)) ** 0.65))
    else:
        doclen_sample = n_s * 2
        vocab_meta_sample = max(0, sparse_meta_bytes - doclen_sample)
        heaps_scale = (
            (float(target_docs) / float(n_s)) ** 0.55 if target_docs > n_s else (float(target_docs) / float(n_s))
        )
        sparse_meta_est = int(round(target_docs * 2 + vocab_meta_sample * heaps_scale))
    # 3. Text meta: zdict + frame offsets
    n_frames_149m = (target_docs + max(1, docs_per_frame) - 1) // max(1, docs_per_frame)
    if offset_encoding == "chunked_u32_u16":
        off_bytes = ((n_frames_149m + 63) // 64 + 1) * 8 + n_frames_149m * 2
    else:
        off_bytes = (n_frames_149m + 1) * 8
    text_meta_est = text_dict_bytes + off_bytes + 4096
    return (
        ivf_meta_est
        + sparse_meta_est
        + text_meta_est
        + tokenizer_bytes
        + tier0_lut_bytes
        + tier0_starse_bytes
        + wasm_bytes
    )


def pack_range_bundle(
    vectors: np.ndarray,
    texts: Sequence[str] | Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    *,
    bundle_id: str = "fast-silicon-range-v1",
    nlist: int = 1024,
    codec: RslmCodec = "osq_2b",
    target_dim: int | None = None,
    rot_mode: int | None = None,
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    kmeans_iters: int = 12,
    radial_comp: bool = True,
    radial_sort: bool = True,
    include_slot_sigma: bool = True,
    pca_centered: bool = False,
    pca_l2_normalize: bool = True,
    pca_mean_f32: np.ndarray | None = None,
    pca_proj_f16: np.ndarray | None = None,
    sparse_leg: SparseLegKind = "fsbm0002",
    sparse_index: SparseInvertedIndex | None = None,
    sparse_w_min: float = 0.65,
    sparse_doc_order: Literal["rgp", "bp", "identity"] = "rgp",
    text_codec: FrameCodec = "deflate-raw-zdict",
    text_docs_per_frame: int | None = None,
    text_dict_size: int = DEFAULT_ZDICT_BYTES,
    text_dict_trainer: DictTrainer = "auto",
    text_offset_encoding: OffsetEncoding = "u64",
    max_nprobe: int = 12,
    sparse_weight: float = 0.25,
    whole_get_threshold_bytes: int = DEFAULT_WHOLE_GET_THRESHOLD_BYTES,
    range_gap_merge_bytes: int = DEFAULT_RANGE_GAP_MERGE_BYTES,
    max_parallel_ranges: int = DEFAULT_MAX_PARALLEL_RANGES,
    extra_assets: Mapping[str, tuple[Path | str, dict[str, Any]]] | None = None,
    max_workers: int = 4,
    allowed_public_columns: Sequence[str] | None = None,
    private_enclave: bool = False,
) -> RangeBundleBuildStats:
    """Pack a complete static-CDN Range bundle + canonical `range_manifest.json` (§5.3).

    `texts` may be records (mappings): only `allowed_public_columns` are published, PII-like columns
    are refused unless `private_enclave`, and the projection is recorded as `publicProjection`.
    """
    texts, public_projection = coerce_public_texts(
        texts, allowed_public_columns=allowed_public_columns, private_enclave=private_enclave
    )
    bundle_path = Path(out_dir).expanduser().resolve()
    bundle_path.mkdir(parents=True, exist_ok=True)
    num_docs = int(np.asarray(vectors).shape[0])
    if len(texts) != num_docs:
        raise ValueError(f"len(texts)={len(texts)} != vectors.shape[0]={num_docs}")
    if sparse_leg not in ("fsbm0002", "fssp0002"):
        raise ValueError(f"Unsupported sparse_leg={sparse_leg!r}")

    # 1. Pack IVF-RSLM dense shards
    ivf_meta_p = bundle_path / "ivf_rslm.meta.bin"
    ivf_clusters_p = bundle_path / "ivf_rslm.clusters.bin"
    ivf_stats = pack_ivf_rslm_shards(
        vectors,
        ivf_meta_p,
        ivf_clusters_p,
        nlist=nlist,
        codec=codec,
        target_dim=target_dim,
        rot_mode=rot_mode,
        quant_mode=quant_mode,
        fwht_seed=fwht_seed,
        kmeans_iters=kmeans_iters,
        radial_comp=radial_comp,
        radial_sort=radial_sort,
        include_slot_sigma=include_slot_sigma,
        pca_centered=pca_centered,
        pca_l2_normalize=pca_l2_normalize,
        pca_mean_f32=pca_mean_f32,
        pca_proj_f16=pca_proj_f16,
    )

    # 2. Pack pre-encoded tiered_range sparse leg & split into sparse.meta.bin + sparse.postings.bin
    sparse_meta_p = bundle_path / "sparse.meta.bin"
    sparse_post_p = bundle_path / "sparse.postings.bin"
    eff_sparse_order: Literal["rgp", "bp", "identity"] = (
        ("rgp" if sparse_doc_order != "identity" else "identity")
        if sparse_leg == "fssp0002"
        else sparse_doc_order
    )
    with tempfile.TemporaryDirectory(prefix="fs_range_sparse_") as td:
        tmp_sparse = Path(td) / "sparse_combined.bin"
        if sparse_leg == "fsbm0002":
            pack_bm25_wire(
                texts,
                tmp_sparse,
                wire_plane="tiered_range",
                doc_order=eff_sparse_order,
                block_size=DEFAULT_BLOCK_SIZE,
                seed=fwht_seed,
            )
        else:
            if sparse_index is None:
                raise ValueError("sparse_leg='fssp0002' requires passing a SparseInvertedIndex via sparse_index=")
            pack_sparse_v2_from_index(
                sparse_index,
                tmp_sparse,
                w_min=sparse_w_min,
                doc_order="rgp" if eff_sparse_order != "identity" else "identity",
                wire_plane="tiered_range",
                block_size=DEFAULT_BLOCK_SIZE,
                seed=fwht_seed,
            )
        sp_split = split_tiered_sparse_container(tmp_sparse, sparse_meta_p, sparse_post_p)

    # 3. Pack FSTX0001 v2 split text store (reusing sparse RGP/BP permutation for better frame locality!)
    text_meta_p = bundle_path / "text.meta.bin"
    text_frames_p = bundle_path / "text.frames.bin"
    text_perm = sp_split["doc_id_perm"]
    text_order: Any = eff_sparse_order if text_perm is not None else "identity"
    text_stats = pack_seekable_text_split(
        texts,
        text_meta_p,
        text_frames_p,
        frame_codec=text_codec,
        docs_per_frame=text_docs_per_frame,
        doc_order=text_order,
        doc_id_perm=text_perm,
        max_workers=max_workers,
        dict_size=text_dict_size,
        dict_trainer=text_dict_trainer,
        offset_encoding=text_offset_encoding,
    )

    # 4. Compute SHA-256 strong ETags & assemble canonical §5.3 range_manifest.json
    def _asset_entry(
        file_id: str,
        file_path: Path,
        *,
        pin_class: str,
        allow_whole_get: bool,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        etag, nb = sha256_strong_etag(file_path)
        entry: dict[str, Any] = {
            "fileId": file_id,
            "url": file_path.name,
            "etag": etag,
            "nbytes": nb,
            "wholeGetShortcut": bool(allow_whole_get and nb <= int(whole_get_threshold_bytes)),
            "pinClass": pin_class,
        }
        if extra:
            entry.update(extra)
        return entry

    assets: dict[str, dict[str, Any]] = {
        "ivfMeta": _asset_entry("ivf_meta", ivf_meta_p, pin_class="pinned_meta", allow_whole_get=True),
        "ivfClusters": _asset_entry(
            "ivf_clusters",
            ivf_clusters_p,
            pin_class="lru_shard",
            allow_whole_get=False,
            extra={"blockBytes": 65536},
        ),
        "sparseMeta": _asset_entry("sparse_meta", sparse_meta_p, pin_class="pinned_meta", allow_whole_get=True),
        "sparsePostings": _asset_entry(
            "sparse_post",
            sparse_post_p,
            pin_class="lru_shard",
            allow_whole_get=False,
            extra={"blockBytes": 65536},
        ),
        "textMeta": _asset_entry(
            "text_meta",
            text_meta_p,
            pin_class="pinned_meta",
            allow_whole_get=True,
            extra={
                "frameCodec": text_stats.frame_codec,
                "docsPerFrame": text_stats.docs_per_frame,
                "dictBytes": text_stats.dict_bytes,
            },
        ),
        "textFrames": _asset_entry(
            "text_frames",
            text_frames_p,
            pin_class="lru_text",
            allow_whole_get=False,
            extra={"blockBytes": 32768},
        ),
    }

    if extra_assets:
        for asset_key, (src_p, meta_extra) in extra_assets.items():
            src = Path(src_p)
            dst = bundle_path / src.name
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            os.chmod(dst, 0o644)
            pin_cls = str(meta_extra.get("pinClass", "pinned_meta"))
            allow_wg = bool(meta_extra.get("wholeGetShortcut", pin_cls != "lru_shard"))
            fid = str(meta_extra.get("fileId", asset_key))
            rem_extra = {
                k: v for k, v in meta_extra.items() if k not in ("fileId", "url", "etag", "nbytes", "wholeGetShortcut", "pinClass")
            }
            assets[asset_key] = _asset_entry(fid, dst, pin_class=pin_cls, allow_whole_get=allow_wg, extra=rem_extra)

    manifest: dict[str, Any] = {
        "schemaVersion": RANGE_MANIFEST_SCHEMA_VERSION,
        "bundleId": str(bundle_id),
        "numDocs": num_docs,
        "canonicalDim": ivf_stats.dim,
        "sparseLeg": sparse_leg,
        "cachePolicy": {
            "opfsKeyTuple": ["fileId", "etag", "blockIdx"],
            "unversionedFallback": "ram_only",
            "opfsMaxBytes": 33_554_432,
            "ramFallbackMaxBytes": 33_554_432,
            "wholeGetThresholdBytes": int(whole_get_threshold_bytes),
            "metadataPinFloorPct": 10,
            "stitchedSpanEvictFirst": True,
            "rangeGapMergeBytes": int(range_gap_merge_bytes),
            "maxParallelRanges": int(max_parallel_ranges),
            "timeoutBaseMs": 3000,
            "timeoutMsPerMiB": 1000,
            "shortTailBlockGuard": True,
            "emitTelemetry": True,
        },
        "searchDefaults": {
            "nprobeMode": "auto",
            "autoNprobeCoeff": float(_AUTO_NPROBE_COEFF),
            "maxNprobe": int(max_nprobe),
            "rtt1RangeBudgetBytesP95": int(DEFAULT_RTT1_RANGE_BUDGET_P95),
            "fusionMode": "tmm_cc",
            "sparseWeight": float(sparse_weight),
            "crossShardStage2Pooling": bool(include_slot_sigma),
        },
        "assets": assets,
    }
    if public_projection is not None:
        manifest["publicProjection"] = public_projection

    manifest_path = bundle_path / "range_manifest.json"
    raw_man = json.dumps(manifest, indent=2, sort_keys=False).encode("utf-8") + b"\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".range_manifest.", suffix=".tmp", dir=str(bundle_path))
    tmp_m = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(raw_man)
        os.chmod(tmp_m, 0o644)
        os.replace(tmp_m, manifest_path)
    except BaseException:
        tmp_m.unlink(missing_ok=True)
        raise

    cold_start_bytes = sum(
        int(a["nbytes"]) for a in assets.values() if a.get("wholeGetShortcut") and not a.get("asyncLoad")
    )
    proj_149m_bytes = project_149m_cold_start_bytes(
        nlist=max(1024, ivf_stats.nlist),
        dim=ivf_stats.dim,
        num_docs_sample=num_docs,
        sparse_meta_bytes=int(sp_split["meta_bytes"]),
        text_dict_bytes=text_stats.dict_bytes,
        docs_per_frame=text_stats.docs_per_frame,
        sparse_leg=sparse_leg,
        offset_encoding=text_stats.offset_encoding,
    )
    total_bundle_bytes = sum(int(a["nbytes"]) for a in assets.values()) + manifest_path.stat().st_size

    return RangeBundleBuildStats(
        bundle_dir=bundle_path,
        manifest_path=manifest_path,
        bundle_id=str(bundle_id),
        num_docs=num_docs,
        canonical_dim=ivf_stats.dim,
        sparse_leg=sparse_leg,
        ivf_stats=ivf_stats,
        sparse_meta_bytes=int(sp_split["meta_bytes"]),
        sparse_postings_bytes=int(sp_split["postings_bytes"]),
        text_meta_bytes=text_stats.meta_file_bytes,
        text_frames_bytes=text_stats.compressed_frames_bytes,
        cold_start_bytes=cold_start_bytes,
        projected_149m_cold_start_mb=proj_149m_bytes / 1_000_000.0,
        total_bundle_bytes=total_bundle_bytes,
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# 5. Static-CDN Range Bundle Reader & End-to-End Query Simulator
# ---------------------------------------------------------------------------


@dataclass
class RangeQueryTelemetry:
    """Exact byte-range & single-GET request telemetry for one query."""

    nprobe_used: int
    dense_ranges: list[tuple[int, int]] = field(default_factory=list)
    sparse_ranges: list[tuple[int, int]] = field(default_factory=list)
    text_ranges: list[tuple[int, int]] = field(default_factory=list)
    rtt1_dense_bytes: int = 0
    rtt1_sparse_bytes: int = 0
    rtt1_total_bytes: int = 0
    rtt1_single_range_gets: int = 0
    rtt2_text_bytes: int = 0
    rtt2_single_range_gets: int = 0
    subblocks_scanned: int = 0
    subblocks_total: int = 0
    sim_50mbps_30ms_ms: float = 0.0


@dataclass
class RangeQueryResult:
    """Result of an end-to-end simulated static-CDN Range hybrid query."""

    doc_ids: np.ndarray
    scores: np.ndarray
    texts: list[str]
    telemetry: RangeQueryTelemetry


class _SplitRangeSparseReader:
    """Exact Range-slice decoder & scorer over `(sparse.meta.bin, sparse.postings.bin)` (`FSBM0002` & `FSSP0002`)."""

    def __init__(self, meta_path: Path, postings_path: Path) -> None:
        self._postings_path = postings_path
        self._postings_fp: Any | None = None
        self._postings_size = 0
        self._postings_mm: mmap_mod.mmap | None = None
        self._postings_mv: memoryview = memoryview(b"")
        try:
            magic, header, _ = read_sectioned_container_header(meta_path)
            if magic not in (FSBM_V2_MAGIC, FSSP_V2_MAGIC):
                raise ValueError(f"Unsupported sparse meta magic {magic!r}")
            self.magic = magic
            self.kind: SparseLegKind = "fsbm0002" if magic == FSBM_V2_MAGIC else "fssp0002"
            self.header = header
            self.num_docs = require_header_nonneg_int(header, "numDocs")
            self.vocab_size = require_header_nonneg_int(header, "vocabSize")
            self.block_size = require_header_nonneg_int(header, "blockSize")
            self.doc_ext_offset = require_header_nonneg_int(header, "externalPostingsDocOffset") if "externalPostingsDocOffset" in header else 0
            self.val_ext_offset = require_header_nonneg_int(header, "externalPostingsValOffset") if "externalPostingsValOffset" in header else 0
            self._postings_fp, self._postings_size = open_regular_file_nofollow(postings_path)
            self._postings_mm = (
                mmap_mod.mmap(self._postings_fp.fileno(), 0, access=mmap_mod.ACCESS_READ)
                if self._postings_size > 0
                else None
            )
            self._postings_mv = memoryview(self._postings_mm) if self._postings_mm is not None else memoryview(b"")

            raw = _read_regular_bytes_nofollow(meta_path)
            secs = header["sections"]

            def _arr(name: str, dtype: Any) -> np.ndarray:
                m = secs[name]
                off, nb = int(m["offset"]), int(m["nbytes"])
                if off < 0 or nb < 0 or off + nb > len(raw):
                    raise ValueError(f"Sparse meta section {name!r} out of bounds in {meta_path}")
                return np.frombuffer(raw, dtype=dtype, count=nb // np.dtype(dtype).itemsize, offset=off).copy()

            def _bytes(name: str) -> bytes:
                m = secs[name]
                off, nb = int(m["offset"]), int(m["nbytes"])
                if off < 0 or nb < 0 or off + nb > len(raw):
                    raise ValueError(f"Sparse meta section {name!r} out of bounds in {meta_path}")
                return raw[off : off + nb]

            self.term_df = _arr("term_df_u32", "<u4")
            self.term_doc_offsets = _arr("term_doc_offsets_u64", "<u8")
            self.term_block_offsets = _arr("term_block_offsets_u32", "<u4")
            self.doc_id_perm = (
                validate_doc_id_perm(_arr("doc_id_perm_u32", "<u4"), self.num_docs)
                if ("doc_id_perm_u32" in secs and int(secs["doc_id_perm_u32"]["nbytes"]) > 0)
                else None
            )

            if self.kind == "fsbm0002":
                self.k1 = float(header["k1"])
                self.b = float(header["b"])
                self.avgdl = float(header["avgdl"])
                self.lowercase = bool(header["lowercase"])
                self.min_token_len = int(header["minTokenLen"])
                dl_u16 = _arr("doclen_u16", "<u2")
                dl_ov = _arr("doclen_overflow_u32", "<u4") if "doclen_overflow_u32" in secs and int(secs["doclen_overflow_u32"]["nbytes"]) > 0 else None
                self.doclen_u32 = _unpack_u16_with_overflow(dl_u16, dl_ov)
                self._dl_norm = (
                    (np.float32(1.0 - self.b) + np.float32(self.b) * (self.doclen_u32.astype(np.float32) / np.float32(self.avgdl))).astype(np.float32)
                    if self.avgdl > 0.0 and self.num_docs > 0
                    else np.ones(self.num_docs, dtype=np.float32)
                )
                df_f = self.term_df.astype(np.float64)
                self.idf = np.log(1.0 + (float(self.num_docs) - df_f + 0.5) / (df_f + 0.5)).astype(np.float32)
                self.vocab, self.term_to_id = _decode_vocab_table(_arr("vocab_offsets_u32", "<u4"), _bytes("vocab_utf8"))
                self.term_val_offsets = _arr("term_tf_offsets_u64", "<u8")
                self.block_all_tf_eq_1_bits = _bytes("block_all_tf_eq_1_bits")
            else:
                self.term_scales_f32 = _arr("term_scales_f16", "<f2").astype(np.float32)
                self.term_val_offsets = _arr("term_val_offsets_u64", "<u8")
                self.block_max_u8 = (
                    _arr("block_max_u8", np.uint8)
                    if ("block_max_u8" in secs and int(secs["block_max_u8"]["nbytes"]) > 0)
                    else None
                )

            if self.term_doc_offsets.size != self.vocab_size + 1 or self.term_val_offsets.size != self.vocab_size + 1:
                raise ValueError(f"Corrupt sparse term offset array lengths in {meta_path}")
            if (
                int(self.term_doc_offsets[0]) != 0
                or int(self.term_val_offsets[0]) != 0
                or (self.vocab_size > 0 and (bool(np.any(self.term_doc_offsets[1:] < self.term_doc_offsets[:-1])) or bool(np.any(self.term_val_offsets[1:] < self.term_val_offsets[:-1]))))
                or self.doc_ext_offset + int(self.term_doc_offsets[-1]) > self._postings_size
                or self.val_ext_offset + int(self.term_val_offsets[-1]) > self._postings_size
            ):
                raise ValueError(f"Sparse postings offsets exceed postings file size ({self._postings_size} B)")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close view, mapping and file; idempotent, and safe to retry after an interrupted close."""
        close_handles(self._postings_mv, self._postings_mm, self._postings_fp)
        self._postings_mv = memoryview(b"")
        self._postings_mm = self._postings_fp = None

    def plan_bm25_query(
        self,
        query_text: str,
        *,
        max_terms: int | None = None,
        max_df_frac: float = 1.0,
    ) -> list[tuple[int, float]]:
        if self.kind != "fsbm0002":
            raise ValueError("plan_bm25_query requires sparseLeg='fsbm0002'")
        toks = tokenize_lexical(query_text, lowercase=self.lowercase, min_token_len=self.min_token_len)
        df_lim = int(math.ceil(float(max_df_frac) * self.num_docs)) if (0.0 < max_df_frac < 1.0 and self.num_docs > 0) else self.num_docs
        cands: list[tuple[float, int, float]] = []
        for term, q_tf in Counter(toks).items():
            tid = self.term_to_id.get(term)
            if tid is not None:
                df = int(self.term_df[tid])
                if 0 < df <= df_lim:
                    cands.append((float(q_tf) * float(self.idf[tid]), int(tid), float(q_tf)))
        if max_terms is not None and len(cands) > int(max_terms):
            cands.sort(key=lambda item: (-item[0], item[1]))
            cands = cands[: max(1, int(max_terms))]
        return [(tid, q_tf) for _, tid, q_tf in cands]

    def term_file_ranges(self, term_ids: Sequence[int]) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        for tid in term_ids:
            d0 = self.doc_ext_offset + int(self.term_doc_offsets[tid])
            d1 = self.doc_ext_offset + int(self.term_doc_offsets[tid + 1])
            if d1 > d0:
                ranges.append((d0, d1))
            v0 = self.val_ext_offset + int(self.term_val_offsets[tid])
            v1 = self.val_ext_offset + int(self.term_val_offsets[tid + 1])
            if v1 > v0:
                ranges.append((v0, v1))
        return ranges

    def score_terms(
        self,
        term_weights: Sequence[tuple[int, float]],
        *,
        top_k: int = 100,
        gap_merge_bytes: int = DEFAULT_RANGE_GAP_MERGE_BYTES,
        max_ranges: int = DEFAULT_MAX_PARALLEL_RANGES,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        if self.num_docs == 0 or not term_weights:
            return np.full(top_k, -1, dtype=np.int32), np.full(top_k, -1e30, dtype=np.float32), []
        valid_terms = [(int(t), float(w)) for t, w in term_weights if 0 <= int(t) < self.vocab_size and int(self.term_df[int(t)]) > 0]
        if not valid_terms:
            return np.full(top_k, -1, dtype=np.int32), np.full(top_k, -1e30, dtype=np.float32), []

        raw_ranges = self.term_file_ranges([t for t, _ in valid_terms])
        coalesced = coalesce_byte_ranges(raw_ranges, gap_merge_bytes=gap_merge_bytes, max_ranges=max_ranges)

        scores = np.zeros(self.num_docs, dtype=np.float32)
        for tid, qw in valid_terms:
            df = int(self.term_df[tid])
            d0 = self.doc_ext_offset + int(self.term_doc_offsets[tid])
            d1 = self.doc_ext_offset + int(self.term_doc_offsets[tid + 1])
            doc_slice = self._postings_mv[d0:d1]
            internal_docs, _ = decode_tiered_doc_list(doc_slice, df, offset=0, block_size=self.block_size)

            v0 = self.val_ext_offset + int(self.term_val_offsets[tid])
            v1 = self.val_ext_offset + int(self.term_val_offsets[tid + 1])
            val_slice = self._postings_mv[v0:v1]

            if self.kind == "fsbm0002":
                blk0 = int(self.term_block_offsets[tid])
                tfs = np.empty(df, dtype=np.uint32)
                tf_pos = 0
                bi = 0
                for s in range(0, df, self.block_size):
                    m = min(self.block_size, df - s)
                    all1 = unpack_bit_flag(self.block_all_tf_eq_1_bits, blk0 + bi)
                    blk_tf, tf_pos = decode_tiered_tf_block(val_slice, m, all1, tf_pos)
                    tfs[s : s + m] = blk_tf
                    bi += 1
                vals = _compute_bm25_posting_scores_f32(float(self.idf[tid]), tfs, internal_docs, self._dl_norm, self.k1)
                scores[internal_docs] += np.float32(qw) * vals
            else:
                q4 = unpack_u4_nibbles(val_slice, df, offset=0)
                eff_scale = np.float32(qw) * self.term_scales_f32[tid]
                scores[internal_docs] += eff_scale * q4.astype(np.float32)

        if self.doc_id_perm is not None:
            ext_scores = np.zeros(self.num_docs, dtype=np.float32)
            ext_scores[self.doc_id_perm] = scores
            scores = ext_scores

        pos = np.flatnonzero(scores > 0.0)
        out_ids = np.full(top_k, -1, dtype=np.int32)
        out_sc = np.full(top_k, -1e30, dtype=np.float32)
        if pos.size == 0:
            return out_ids, out_sc, coalesced
        sc_pos = scores[pos]
        take = min(int(top_k), int(pos.size))
        if pos.size > take:
            thresh = np.partition(sc_pos, int(pos.size) - take)[int(pos.size) - take]
            cand = np.flatnonzero(sc_pos >= thresh)
            ord_i = np.lexsort((pos[cand], -sc_pos[cand]))[:take]
            sel = cand[ord_i]
        else:
            sel = np.lexsort((pos, -sc_pos))[:take]
        out_ids[:take] = pos[sel].astype(np.int32)
        out_sc[:take] = sc_pos[sel]
        return out_ids, out_sc, coalesced


class RangeBundleReader:
    """Static-CDN `Range` bundle verifier & end-to-end hybrid query engine."""

    def __init__(
        self, bundle_dir: str | Path, *, verify_etags: bool = True, admission: ArchiveAdmission | None = None
    ) -> None:
        """Open a bundle. With an `admission` from `archive_seal.admit_archive` for this directory, the
        manifest and every asset are checked against the sealed digests instead of being re-hashed;
        a mismatch raises `ArchiveIntegrityError`. Query argument errors raise `ArchiveInputError`."""
        self.bundle_dir = Path(bundle_dir).expanduser().resolve()
        self.manifest_path = self.bundle_dir / "range_manifest.json"
        self._clusters_fp: Any | None = None
        self._clusters_size = 0
        self._clusters_mm: mmap_mod.mmap | None = None
        self._clusters_mv: memoryview = memoryview(b"")
        self.sparse: _SplitRangeSparseReader | None = None
        self.text: SeekableTextStore | None = None
        try:
            if admission is not None and (
                not isinstance(admission, ArchiveAdmission) or admission.root.resolve() != self.bundle_dir
            ):
                raise ArchiveInputError(f"admission does not belong to bundle {self.bundle_dir}")
            try:
                manifest_raw = _read_regular_bytes_nofollow(self.manifest_path)
            except FileNotFoundError as exc:
                raise ValueError(f"Missing range_manifest.json in {self.bundle_dir}") from exc
            if admission is not None:
                sealed_manifest, _ = _sealed_entry(admission, self.manifest_path.name)
                if hashlib.sha256(manifest_raw).hexdigest() != sealed_manifest:
                    raise ArchiveIntegrityError(f"range_manifest.json changed since {self.bundle_dir.name} was admitted")
            self.manifest: dict[str, Any] = json.loads(manifest_raw.decode("utf-8"))
            if not isinstance(self.manifest, dict):
                raise ValueError(f"Expected JSON object in range_manifest.json, got {type(self.manifest).__name__}")
            if self.manifest.get("schemaVersion") != RANGE_MANIFEST_SCHEMA_VERSION:
                raise ValueError(f"Unsupported range_manifest schemaVersion={self.manifest.get('schemaVersion')!r}")

            self.assets: dict[str, dict[str, Any]] = self.manifest["assets"]
            self.cache_policy: dict[str, Any] = self.manifest["cachePolicy"]
            self.search_defaults: dict[str, Any] = self.manifest["searchDefaults"]

            resolved_paths: dict[str, Path] = {}
            for key, a in self.assets.items():
                p = _resolve_local_bundle_file(self.bundle_dir, a.get("url"), key)
                resolved_paths[key] = p
                if admission is not None:
                    digest, nb = _sealed_entry(admission, p.name)
                    if nb != int(a["nbytes"]) or f'"sha256:{digest}"' != str(a["etag"]):
                        raise ArchiveIntegrityError(f"manifest asset {key!r} disagrees with the archive seal")
                elif verify_etags:
                    try:
                        etag, nb = sha256_strong_etag(p)
                    except FileNotFoundError as exc:
                        raise ValueError(f"Missing bundle asset {key!r}: {p}") from exc
                    if nb != int(a["nbytes"]) or etag != str(a["etag"]):
                        raise ValueError(
                            f"ETag/size mismatch for {key!r}: manifest=({a['etag']}, {a['nbytes']}) vs actual=({etag}, {nb})"
                        )

            for req_key in ("ivfMeta", "ivfClusters", "sparseMeta", "sparsePostings", "textMeta", "textFrames"):
                if req_key not in resolved_paths:
                    raise ValueError(f"Missing required manifest asset {req_key!r} in {self.manifest_path}")

            # Open IVF-RSLM metadata & clusters via O_NOFOLLOW
            ivf_meta_p = resolved_paths["ivfMeta"]
            ivf_clusters_p = resolved_paths["ivfClusters"]
            _, self.ivf_header, _ = read_sectioned_container_header(ivf_meta_p, expected_magic=FSRSLM_V1_MAGIC)
            ivf_raw = _read_regular_bytes_nofollow(ivf_meta_p)
            isecs = self.ivf_header["sections"]

            def _iarr(name: str, dtype: Any) -> np.ndarray:
                m = isecs[name]
                off, nb = int(m["offset"]), int(m["nbytes"])
                if off < 0 or nb < 0 or off + nb > len(ivf_raw):
                    raise ValueError(f"IVF meta section {name!r} out of bounds in {ivf_meta_p}")
                return np.frombuffer(ivf_raw, dtype=dtype, count=nb // np.dtype(dtype).itemsize, offset=off).copy()

            self.dim = require_header_nonneg_int(self.ivf_header, "dim")
            self.input_dim = require_header_nonneg_int(self.ivf_header, "inputDim")
            self.num_docs = require_header_nonneg_int(self.ivf_header, "numDocs")
            self.nlist = require_header_nonneg_int(self.ivf_header, "nlist")
            self.codec: RslmCodec = self.ivf_header["codec"]
            if self.codec not in ("osq_2b", "osq_4b", "pq4d_c16"):
                raise ValueError(f"Unsupported IVF-RSLM codec={self.codec!r}")
            self.rot_mode = int(self.ivf_header["rotMode"])
            self.quant_mode = int(self.ivf_header["quantMode"])
            self.fwht_seed = int(self.ivf_header["fwhtSeed"])
            self.radial_comp = bool(self.ivf_header.get("radialComp", True))
            self.radial_sort = bool(self.ivf_header.get("radialSort", True))
            self.sub_block_size = int(self.ivf_header.get("subBlockSize", DEFAULT_SUBBLOCK_SIZE))
            if self.sub_block_size <= 0 or (self.sub_block_size & 31) != 0:
                raise ValueError(f"Invalid subBlockSize={self.sub_block_size} in {ivf_meta_p}")
            self.has_slot_sigma = bool(self.ivf_header.get("hasSlotSigma", False))
            self.sigma_scale = float(self.ivf_header.get("sigmaScale", 0.0))

            self.centroids_f32 = (
                l2_normalize_f32(_iarr("centroids_f16", "<f2").reshape(self.nlist, self.dim).astype(np.float32))
                if self.nlist > 0
                else np.empty((0, self.dim), dtype=np.float32)
            )
            self.mu_f32 = _iarr("mu_f32", "<f4").reshape(self.dim)
            self.mu_c_norms_f32 = _iarr("mu_c_norms_f32", "<f4").reshape(self.nlist)
            self.cluster_offsets_u64 = _iarr("cluster_offsets_u64", "<u8").reshape(self.nlist + 1)
            self.cluster_sizes_u32 = _iarr("cluster_sizes_u32", "<u4").reshape(self.nlist)
            self.codebook_f32 = _iarr("codebook_f32", "<f4").reshape(16, 4) if "codebook_f32" in isecs else None
            if "pcaProjection" in self.ivf_header and self.ivf_header["pcaProjection"]:
                pca_hdr = self.ivf_header["pcaProjection"]
                self.pca_mean_f32: np.ndarray | None = _iarr("pca_mean_f32", "<f4").reshape(self.input_dim)
                self.pca_proj_f32: np.ndarray | None = (
                    _iarr("pca_proj_f16", "<f2").reshape(self.input_dim, self.dim).astype(np.float32)
                )
                self.pca_l2_normalize = bool(pca_hdr.get("l2Normalize", True))
                pca_centered_flag = bool(pca_hdr.get("centered", False)) or bool(
                    np.any(self.pca_mean_f32 != np.float32(0.0))
                )
                if pca_centered_flag and self.pca_l2_normalize:
                    raise ValueError(
                        "Invalid ivf_rslm.meta.bin pcaProjection: centered=True (or non-zero pca_mean_f32) "
                        "cannot be combined with l2Normalize=True (Wave 1C -11.2 pp trap)"
                    )
            else:
                self.pca_mean_f32 = None
                self.pca_proj_f32 = None
                self.pca_l2_normalize = False

            self._clusters_fp, self._clusters_size = open_regular_file_nofollow(ivf_clusters_p)
            # Validate cluster_offsets_u64 and cluster_sizes_u32 bounds against _clusters_size on open
            if (
                int(self.cluster_offsets_u64[0]) != 0
                or int(self.cluster_offsets_u64[-1]) > self._clusters_size
                or (
                    self.nlist > 0
                    and bool(np.any(self.cluster_offsets_u64[1:] < self.cluster_offsets_u64[:-1]))
                )
            ):
                raise ValueError(
                    f"Corrupt cluster_offsets_u64 in {ivf_meta_p}: exceeds clusters file size {self._clusters_size}"
                )
            for cid in range(self.nlist):
                sz = int(self.cluster_sizes_u32[cid])
                blob_len = int(self.cluster_offsets_u64[cid + 1]) - int(self.cluster_offsets_u64[cid])
                req_len = rslm_cluster_section_offsets(
                    sz, self.dim, self.codec, has_slot_sigma=self.has_slot_sigma
                )["total"][1]
                if blob_len < req_len:
                    raise ValueError(
                        f"Cluster {cid} blob truncated in {ivf_clusters_p}: len={blob_len} < required={req_len} for sz={sz}"
                    )

            self._clusters_mm = (
                mmap_mod.mmap(self._clusters_fp.fileno(), 0, access=mmap_mod.ACCESS_READ)
                if self._clusters_size > 0
                else None
            )
            self._clusters_mv = memoryview(self._clusters_mm) if self._clusters_mm is not None else memoryview(b"")

            # Open split sparse & split text stores
            self.sparse = _SplitRangeSparseReader(
                resolved_paths["sparseMeta"],
                resolved_paths["sparsePostings"],
            )
            self.text = open_seekable_text_store(
                resolved_paths["textMeta"],
                frames_path=resolved_paths["textFrames"],
                mmap=True,
            )
        except BaseException as exc:
            self.close()
            if (
                admission is not None
                and isinstance(exc, (ValueError, OSError, KeyError, TypeError, AttributeError))
                and not isinstance(exc, ArchiveInputError)
            ):
                # Under a sealed admission anything that stops the bundle opening is a pack fault (503).
                raise ArchiveIntegrityError(f"sealed bundle {self.bundle_dir.name} failed to open: {exc}") from exc
            raise

    def close(self) -> None:
        """Close cluster view/mapping/file and child readers; idempotent, and safe to retry."""
        close_handles(self._clusters_mv, self._clusters_mm, self._clusters_fp, self.sparse, self.text)
        self._clusters_mv = memoryview(b"")
        self._clusters_mm = self._clusters_fp = self.sparse = self.text = None

    def __enter__(self) -> RangeBundleReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _project_query(self, query_vec: np.ndarray) -> np.ndarray:
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if not bool(np.all(np.isfinite(q))):
            return np.full((self.dim,), np.nan, dtype=np.float32)
        if q.size == self.input_dim and self.pca_proj_f32 is not None and self.pca_mean_f32 is not None:
            qn = l2_normalize_f32(q[None, :])[0]
            qp = (qn - self.pca_mean_f32) @ self.pca_proj_f32
            return l2_normalize_f32(qp[None, :])[0] if self.pca_l2_normalize else qp.astype(np.float32)
        if q.size == self.dim:
            return l2_normalize_f32(q[None, :])[0]
        raise ArchiveInputError(f"Query vector dim {q.size} matches neither inputDim={self.input_dim} nor dim={self.dim}")

    def select_probes(
        self,
        query_vec: np.ndarray,
        *,
        nprobe: int | Literal["auto"] = "auto",
        top_k: int = 10,
        max_nprobe: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(probed_cids, coarse_sims_probed, q_proj_unit)` matching Wave 2A `selectProbes`."""
        k_int = _query_int(top_k, "top_k")
        if k_int <= 0:
            raise ArchiveInputError(f"top_k must be a positive integer, got {top_k!r}")
        if isinstance(nprobe, str):
            if nprobe != "auto":
                raise ArchiveInputError(f"nprobe must be a positive int or 'auto', got {nprobe!r}")
        else:
            np_int = _query_int(nprobe, "nprobe")
            if np_int <= 0:
                raise ArchiveInputError(f"nprobe must be a positive int or 'auto', got {nprobe!r}")
        q_proj = self._project_query(query_vec)
        if self.nlist == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), q_proj
        eff_cap = int(self.search_defaults.get("maxNprobe", self.nlist)) if max_nprobe is None else _query_int(max_nprobe, "max_nprobe")
        if nprobe == "auto":
            coeff = float(self.search_defaults.get("autoNprobeCoeff", _AUTO_NPROBE_COEFF))
            eff_np = compute_auto_nprobe(self.nlist, k_int, coeff=coeff, max_nprobe=eff_cap)
        else:
            eff_np = max(1, min(self.nlist, int(nprobe)))
        sims = (self.centroids_f32 @ q_proj).astype(np.float32)
        if eff_np < self.nlist:
            top_c = np.argpartition(-sims, eff_np - 1)[:eff_np]
            order = top_c[np.argsort(-sims[top_c], kind="stable")]
        else:
            order = np.argsort(-sims, kind="stable")
        return order.astype(np.int32), sims[order].astype(np.float32), q_proj

    def search_dense(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 10,
        nprobe: int | Literal["auto"] = "auto",
        max_nprobe: int | None = None,
        radial_early_stop_frac: float = 1.0,
        gap_merge_bytes: int | None = None,
        max_ranges: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, RangeQueryTelemetry]:
        """Execute simulated static-CDN Range dense search over `ivf_rslm.clusters.bin`."""
        k_int = _query_int(top_k, "top_k")
        if k_int <= 0:
            raise ArchiveInputError(f"top_k must be a positive integer, got {top_k!r}")
        gap_b = int(self.cache_policy.get("rangeGapMergeBytes", DEFAULT_RANGE_GAP_MERGE_BYTES)) if gap_merge_bytes is None else int(gap_merge_bytes)
        max_r = int(self.cache_policy.get("maxParallelRanges", DEFAULT_MAX_PARALLEL_RANGES)) if max_ranges is None else int(max_ranges)
        probed_cids, coarse_sims, q_proj = self.select_probes(
            query_vec, nprobe=nprobe, top_k=k_int, max_nprobe=max_nprobe
        )
        tel = RangeQueryTelemetry(nprobe_used=int(probed_cids.size))
        if probed_cids.size == 0 or not bool(np.all(np.isfinite(q_proj))):
            return np.full(k_int, -1, dtype=np.int32), np.full(k_int, -1e30, dtype=np.float32), tel

        raw_ranges: list[tuple[int, int]] = []
        for cid in probed_cids.tolist():
            b0 = int(self.cluster_offsets_u64[cid])
            b1 = int(self.cluster_offsets_u64[cid + 1])
            if b1 > b0:
                raw_ranges.append((b0, b1))
        coalesced = coalesce_byte_ranges(raw_ranges, gap_merge_bytes=gap_b, max_ranges=max_r)
        tel.dense_ranges = coalesced
        tel.rtt1_dense_bytes = sum(b - a for a, b in coalesced)
        tel.rtt1_total_bytes = tel.rtt1_dense_bytes
        tel.rtt1_single_range_gets = len(coalesced)

        q_rot = rotate_v3_vectors(q_proj[None, :], rot_mode=self.rot_mode, seed=self.fwht_seed)[0]
        frac = min(1.0, max(0.05, float(radial_early_stop_frac)))

        cand_ids_list: list[np.ndarray] = []
        cand_sc_list: list[np.ndarray] = []

        for cid, qdc in zip(probed_cids.tolist(), coarse_sims.tolist()):
            sz = int(self.cluster_sizes_u32[cid])
            if sz <= 0:
                continue
            b0 = int(self.cluster_offsets_u64[cid])
            b1 = int(self.cluster_offsets_u64[cid + 1])
            blob = self._clusters_mv[b0:b1]
            layout = rslm_cluster_section_offsets(sz, self.dim, self.codec, has_slot_sigma=self.has_slot_sigma)

            n_sub = (sz + self.sub_block_size - 1) // self.sub_block_size
            scan_sub = n_sub if frac >= 0.999999 else max(1, int(math.ceil(n_sub * frac)))
            scan_sz = min(sz, scan_sub * self.sub_block_size)
            tel.subblocks_total += n_sub
            tel.subblocks_scanned += scan_sub

            c_off, c_nb = layout["codes"]
            sb_off, _ = layout["sb"]
            id_off, _ = layout["ids"]

            if self.codec == "osq_2b":
                n_blk_all = (sz + 31) // 32
                codes_arr = np.frombuffer(blob[c_off : c_off + c_nb], dtype=np.uint8).reshape(n_blk_all, self.dim // 4, 32)
                codes_sub = codes_arr[: (scan_sz + 31) // 32]
            elif self.codec == "osq_4b":
                codes_arr = np.frombuffer(blob[c_off : c_off + c_nb], dtype=np.uint8).reshape(sz, self.dim // 2)
                codes_sub = codes_arr[:scan_sz]
            else:
                n_blk_all = (sz + 31) // 32
                codes_arr = np.frombuffer(blob[c_off : c_off + c_nb], dtype=np.uint8).reshape(n_blk_all, self.dim // 8, 32)
                codes_sub = codes_arr[: (scan_sz + 31) // 32]

            u_hat = _reconstruct_rslm_u_hat(
                codes_sub, scan_sz, self.dim, self.codec, quant_mode=self.quant_mode, codebook_f32=self.codebook_f32
            )
            dots = (u_hat @ q_rot).astype(np.float32)
            sb_sub = np.frombuffer(blob[sb_off : sb_off + scan_sz * 4], dtype="<f2").reshape(scan_sz, 2).astype(np.float32)
            ids_sub = np.frombuffer(blob[id_off : id_off + scan_sz * 4], dtype="<u4").astype(np.int32, copy=False)

            lb = np.float32(qdc * float(self.mu_c_norms_f32[cid]))
            if self.radial_comp:
                sc_sub = np.where(
                    sb_sub[:, 1] >= np.float32(4.0),
                    np.float32(0.0),
                    (lb + np.float32(qdc) * sb_sub[:, 1]) + sb_sub[:, 0] * dots,
                )
            else:
                sc_sub = np.where(
                    sb_sub[:, 1] > np.float32(0.0),
                    np.float32(0.0),
                    (lb + sb_sub[:, 1]) + sb_sub[:, 0] * dots,
                )
            cand_ids_list.append(ids_sub)
            cand_sc_list.append(sc_sub.astype(np.float32, copy=False))

        out_ids = np.full(top_k, -1, dtype=np.int32)
        out_sc = np.full(top_k, -1e30, dtype=np.float32)
        if not cand_ids_list:
            return out_ids, out_sc, tel
        all_ids = np.concatenate(cand_ids_list)
        all_sc = np.concatenate(cand_sc_list)
        take = min(int(top_k), int(all_ids.size))
        if all_ids.size > take:
            thresh = np.partition(all_sc, int(all_ids.size) - take)[int(all_ids.size) - take]
            cand = np.flatnonzero(all_sc >= thresh)
            ord_i = np.lexsort((all_ids[cand], -all_sc[cand]))[:take]
            sel = cand[ord_i]
        else:
            sel = np.lexsort((all_ids, -all_sc))[:take]
        out_ids[:take] = all_ids[sel]
        out_sc[:take] = all_sc[sel]
        return out_ids, out_sc, tel

    def search_hybrid(
        self,
        query_vec: np.ndarray,
        query_text: str | None = None,
        *,
        sparse_terms: Sequence[tuple[int, float]] | None = None,
        top_k: int = 10,
        dense_cand_k: int = 100,
        sparse_cand_k: int = 100,
        nprobe: int | Literal["auto"] = "auto",
        max_nprobe: int | None = None,
        radial_early_stop_frac: float = 1.0,
        sparse_weight: float | None = None,
        sparse_max_terms: int | None = 8,
        sparse_max_df_frac: float = 0.25,
        fetch_texts: bool = True,
    ) -> RangeQueryResult:
        """Execute end-to-end RTT #1 (Dense + Sparse Range) -> TMM+CC Fusion -> RTT #2 (FSTX0001 v2 Text Range)."""
        k_int = _query_int(top_k, "top_k")
        if k_int <= 0:
            raise ArchiveInputError(f"top_k must be a positive integer, got {top_k!r}")
        assert self.sparse is not None and self.text is not None
        gap_b = int(self.cache_policy.get("rangeGapMergeBytes", DEFAULT_RANGE_GAP_MERGE_BYTES))
        max_r = int(self.cache_policy.get("maxParallelRanges", DEFAULT_MAX_PARALLEL_RANGES))
        eff_sw = float(self.search_defaults.get("sparseWeight", 0.25)) if sparse_weight is None else float(sparse_weight)

        # Coalesce dense cluster ranges and sparse posting ranges independently per file using strict
        # `< rangeGapMergeBytes` gap coalescing (never bridging multi-MB gaps or using multipart/byteranges);
        # browser clients dispatch the resulting single-Range GETs through an HTTP/2 concurrency pool of `maxParallelRanges`.
        d_ids, d_sc, tel = self.search_dense(
            query_vec,
            top_k=max(k_int, int(dense_cand_k)),
            nprobe=nprobe,
            max_nprobe=max_nprobe,
            radial_early_stop_frac=radial_early_stop_frac,
            gap_merge_bytes=gap_b,
            max_ranges=max_r,
        )

        s_terms: list[tuple[int, float]] = []
        if sparse_terms is not None:
            s_terms = list(sparse_terms)
        elif query_text is not None and self.sparse.kind == "fsbm0002":
            s_terms = self.sparse.plan_bm25_query(
                query_text, max_terms=sparse_max_terms, max_df_frac=sparse_max_df_frac
            )
            if not s_terms and sparse_max_df_frac < 1.0:
                s_terms = self.sparse.plan_bm25_query(query_text, max_terms=sparse_max_terms, max_df_frac=1.0)

        if s_terms:
            s_ids, s_sc, s_ranges = self.sparse.score_terms(
                s_terms, top_k=max(int(top_k), int(sparse_cand_k)), gap_merge_bytes=gap_b, max_ranges=max_r
            )
            tel.sparse_ranges = s_ranges
            tel.rtt1_sparse_bytes = sum(b - a for a, b in s_ranges)
            tel.rtt1_total_bytes = tel.rtt1_dense_bytes + tel.rtt1_sparse_bytes
            tel.rtt1_single_range_gets += len(s_ranges)
            fused_ids, fused_sc = fuse_tmm_cc(d_ids, d_sc, s_ids, s_sc, sparse_weight=eff_sw, top_k=top_k)
        else:
            fused_ids = d_ids[:top_k].copy()
            fused_sc = d_sc[:top_k].copy()

        snippets: list[str] = []
        if fetch_texts:
            valid_ids = [int(did) for did in fused_ids.tolist() if int(did) >= 0]
            raw_t_ranges: list[tuple[int, int]] = []
            seen_frames: set[int] = set()
            for did in valid_ids:
                fi, b0, b1 = self.text.doc_frame_range(did)
                if fi not in seen_frames:
                    seen_frames.add(fi)
                    raw_t_ranges.append((b0, b1))
            t_coalesced = coalesce_byte_ranges(raw_t_ranges, gap_merge_bytes=gap_b, max_ranges=max_r)
            tel.text_ranges = t_coalesced
            tel.rtt2_text_bytes = sum(b - a for a, b in t_coalesced)
            tel.rtt2_single_range_gets = len(t_coalesced)
            snippets = self.text.get_docs(valid_ids)

        # Simulated 50 Mbps (6.25 MB/s) / 30 ms RTT latency (RTT#1 + RTT#2)
        bw_bps = 50_000_000.0 / 8.0
        rtt1_ms = 30.0 + (tel.rtt1_total_bytes / bw_bps) * 1000.0
        rtt2_ms = (30.0 + (tel.rtt2_text_bytes / bw_bps) * 1000.0) if fetch_texts else 0.0
        tel.sim_50mbps_30ms_ms = rtt1_ms + rtt2_ms

        return RangeQueryResult(doc_ids=fused_ids, scores=fused_sc, texts=snippets, telemetry=tel)


__all__ = [
    "DEFAULT_COLD_START_LIMIT_BYTES",
    "DEFAULT_MAX_PARALLEL_RANGES",
    "DEFAULT_RANGE_GAP_MERGE_BYTES",
    "DEFAULT_RTT1_RANGE_BUDGET_P95",
    "DEFAULT_SUBBLOCK_SIZE",
    "DEFAULT_WHOLE_GET_THRESHOLD_BYTES",
    "FSRSLM_V1_MAGIC",
    "FSRSLM_V1_SCHEMA_VERSION",
    "RANGE_MANIFEST_SCHEMA_VERSION",
    "IvfRslmBuildStats",
    "RangeBundleBuildStats",
    "RangeBundleReader",
    "RangeQueryResult",
    "RangeQueryTelemetry",
    "coalesce_byte_ranges",
    "default_rot_mode_for_dim",
    "fuse_tmm_cc",
    "pack_ivf_rslm_shards",
    "pack_range_bundle",
    "project_149m_cold_start_bytes",
    "rslm_cluster_section_offsets",
    "sha256_strong_etag",
    "split_tiered_sparse_container",
    "train_superkmeans_centroids",
]
