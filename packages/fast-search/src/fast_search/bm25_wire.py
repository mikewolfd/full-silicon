"""2-Plane RGP-Reordered Lossless BM25 (`FSBM0002`) and shared posting-list codecs.

Implements the Lean 4.36 verified (`BM25_PerList_Dominance.lean`) 2-plane architecture:
  - **Offline Wire Plane (`wirePlane="transposed_offline"`):**
    GINGER 4-pass RGP docID reordering + Gap-Byte-Transposed doc gaps + `tf_m1_u8`
    (with lossless `255` overflow escape) + `doclen_u16` (with lossless `65535`
    overflow escape). Designed for whole-file HTTPS Brotli (`br`) or native `Zstd-19`
    (`<= 7.35 b/posting`, `~7.31 b/p` on real 57.6K FiQA) and fast transcoding to Tiered
    RAM on load.
  - **Range / RAM Query Plane (`wirePlane="tiered_range"`):**
    Pre-encoded self-contained per-term posting lists safe for unframed HTTP `206` Range
    requests (zero outer `br`, avoiding raw `32 b/p` transposed blowup):
      * `df < 16`         -> scalar VByte (zero padding bloat)
      * `16 <= df < 128`  -> OptPFD partial block
      * `df >= 128`       -> per-block (`B=128`) 1-bit `min(EF128, OptPFD128)` + tail
      * `tf - 1`          -> `OptPFD128(tf - 1)` with 1-bit `all_tf_eq_1` flag (0 payload
                             bytes for all-ones blocks)

Strictly NumPy + Python stdlib only (zero `mlx`, `fast_shared`, `tokenizers`, `zstandard`,
or `brotli` hard imports; optional CLI subprocess helpers for offline `zstd`/`brotli`
compression checks).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import dataclass
import errno
import json
import math
import mmap as mmap_mod
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import tempfile
from typing import Any, Literal

import numpy as np

from .codecs.adaptive_rescore import close_handles
from .hybrid import BM25Index, tokenize_lexical

FSBM_V2_MAGIC: bytes = b"FSBM0002"
FSBM_V2_SCHEMA_VERSION: str = "2"
DEFAULT_BLOCK_SIZE: int = 128

WirePlane = Literal["transposed_offline", "tiered_range"]
DocOrderMode = Literal["identity", "rgp", "bp", "custom"]


# ---------------------------------------------------------------------------
# Shared 64-byte-aligned container & validation helpers (matches `.vpack v3` RFVP0001)
# ---------------------------------------------------------------------------


def align64(offset: int) -> int:
    """Round byte offset up to the next 64-byte boundary."""
    return (int(offset) + 63) & ~63


def require_strict_int(value: Any, name: str) -> int:
    """Validate that `value` is a strict non-bool Python/NumPy integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-bool integer, got {value!r}")
    return int(value)


def require_header_nonneg_int(header: Mapping[str, Any], key: str) -> int:
    """Extract a required non-negative non-bool integer from a container JSON header."""
    if key not in header:
        raise ValueError(f"Missing required container header key {key!r}")
    val = require_strict_int(header[key], key)
    if val < 0:
        raise ValueError(f"Container header key {key!r} must be >= 0, got {val}")
    return val


def validate_block_size(block_size: int) -> int:
    """Validate tiered block size: must be an even integer in `[16, 128]`."""
    bs = require_strict_int(block_size, "block_size")
    if bs < 16 or bs > 128 or (bs & 1) != 0:
        raise ValueError(f"block_size must be an even integer in 16..128, got {bs}")
    return bs


def validate_doc_id_perm(doc_id_perm: np.ndarray, num_docs: int) -> np.ndarray:
    """Validate `doc_id_perm` is a 1D exact bijection over `0..num_docs-1`."""
    raw = np.asarray(doc_id_perm)
    if raw.ndim != 1 or raw.shape != (num_docs,):
        raise ValueError(f"doc_id_perm shape {raw.shape} != ({num_docs},)")
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"doc_id_perm must have integer dtype, got {raw.dtype}")
    if num_docs == 0:
        return np.empty(0, dtype=np.uint32)
    if int(raw.min()) < 0 or int(raw.max()) >= num_docs:
        raise ValueError(f"doc_id_perm values must be in [0, {num_docs - 1}]")
    perm = np.ascontiguousarray(raw, dtype=np.uint32)
    seen = np.zeros(num_docs, dtype=np.bool_)
    seen[perm] = True
    if not bool(np.all(seen)):
        raise ValueError(f"doc_id_perm is not a bijection over 0..{num_docs - 1}")
    return perm


def resolve_doc_order_for_header(
    doc_order: str, perm: np.ndarray | None, num_docs: int
) -> str:
    """Return `'custom'` if an explicit non-identity `perm` was supplied with `doc_order='identity'`."""
    if doc_order == "identity" and perm is not None and num_docs > 0:
        if not np.array_equal(perm, np.arange(num_docs, dtype=np.uint32)):
            return "custom"
    return doc_order


_O_NOFOLLOW: int = int(getattr(os, "O_NOFOLLOW", 0))


class _NoFollowOpenFlags(ctypes.c_int):
    """``ctypes`` arg converter adding ``O_NOFOLLOW`` before libc ``open(2)`` is called."""

    @classmethod
    def from_param(cls, value: int) -> int:
        return int(value) | _O_NOFOLLOW


def _build_c_open_nofollow() -> Any | None:
    """Return a C-level ``(path_bytes, flags) -> fd`` opener for ``open(..., opener=...)``.

    Passing a C ``_FuncPtr`` directly to CPython's ``FileIO`` avoids any Python frame between
    ``open(2)`` returning an ``int`` descriptor and ``FileIO`` storing ``self->fd``, eliminating
    the ``os.open`` ``c_return`` interrupt leak window while preserving atomic ``O_NOFOLLOW``.
    """
    if _O_NOFOLLOW == 0:
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        c_open = libc.open
        c_open.argtypes = (ctypes.c_char_p, _NoFollowOpenFlags)
        c_open.restype = ctypes.c_int
        return c_open
    except (AttributeError, OSError):
        return None


_C_OPEN_NOFOLLOW: Any | None = _build_c_open_nofollow()


def open_regular_file_nofollow(path: str | Path) -> tuple[Any, int]:
    """Open an existing regular file read-only while rejecting symlinks (`O_NOFOLLOW`) and non-regular files."""
    in_path = Path(path)
    if in_path.is_symlink():
        raise ValueError(f"Refusing to open symlink container path: {in_path}")
    raw_path = os.fsencode(in_path)
    if b"\x00" in raw_path:
        raise ValueError("embedded null byte")
    fp: Any | None = None
    try:
        if _O_NOFOLLOW == 0:
            try:
                fp = open(in_path, "rb")
            except IsADirectoryError as exc:
                raise ValueError(f"Refusing to open non-regular file: {in_path}") from exc
        elif _C_OPEN_NOFOLLOW is not None:
            while True:
                ctypes.set_errno(0)
                try:
                    fp = open(raw_path, "rb", opener=_C_OPEN_NOFOLLOW)
                    break
                except ctypes.ArgumentError as exc:
                    # _ctypes wraps BaseException raised inside _NoFollowOpenFlags.from_param
                    # (before libc open(2) runs, so 0 fds were opened); restore KeyboardInterrupt.
                    if "KeyboardInterrupt" in str(exc):
                        raise KeyboardInterrupt(str(exc)) from None
                    raise
                except ValueError:
                    err = ctypes.get_errno()
                    if err == errno.EINTR:
                        continue
                    if err != 0:
                        os_exc = OSError(err, os.strerror(err), os.fspath(in_path))
                        if err == getattr(errno, "ELOOP", -1) or in_path.is_symlink():
                            raise ValueError(
                                f"Refusing to open symlink container path: {in_path}"
                            ) from os_exc
                        raise os_exc from None
                    raise
                except IsADirectoryError as exc:
                    raise ValueError(f"Refusing to open non-regular file: {in_path}") from exc
        else:
            try:
                fp = open(in_path, "rb", opener=lambda p, flags: os.open(p, flags | _O_NOFOLLOW))
            except IsADirectoryError as exc:
                raise ValueError(f"Refusing to open non-regular file: {in_path}") from exc
            except OSError as exc:
                if getattr(exc, "errno", None) == getattr(errno, "ELOOP", -1) or in_path.is_symlink():
                    raise ValueError(f"Refusing to open symlink container path: {in_path}") from exc
                raise

        st = os.fstat(fp.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing to open non-regular file: {in_path}")
        return fp, int(st.st_size)
    except BaseException:
        close_handles(fp)
        raise


def write_sectioned_container(
    out_path: str | Path,
    magic: bytes,
    base_header: Mapping[str, Any],
    sections: Mapping[str, bytes | bytearray | memoryview | np.ndarray],
) -> Path:
    """Write an 8B-magic + `<Q` JSON header + 64B-aligned sectioned binary container."""
    if len(magic) != 8:
        raise ValueError(f"Container magic must be 8 bytes, got {magic!r}")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    section_views: dict[str, memoryview] = {}
    section_sizes: dict[str, int] = {}
    for name, payload in sections.items():
        if isinstance(payload, np.ndarray):
            arr = np.ascontiguousarray(payload).reshape(-1)
            mv = memoryview(arr).cast("B")
        elif isinstance(payload, (bytes, bytearray)):
            mv = memoryview(payload).cast("B")
        elif isinstance(payload, memoryview):
            mv = payload.cast("B")
        else:
            raise TypeError(f"Unsupported section payload type for {name!r}: {type(payload)!r}")
        section_views[name] = mv
        section_sizes[name] = len(mv)

    sec_meta: dict[str, dict[str, int]] = {}
    header_bytes = b""
    for _ in range(10):
        cand = dict(base_header)
        cand["sections"] = sec_meta
        header_bytes = json.dumps(cand, sort_keys=True, separators=(",", ":")).encode("utf-8")
        cursor = align64(8 + 8 + len(header_bytes))
        new_meta: dict[str, dict[str, int]] = {}
        for name, size in section_sizes.items():
            off = align64(cursor)
            new_meta[name] = {"offset": off, "nbytes": size}
            cursor = off + size
        if new_meta == sec_meta:
            break
        sec_meta = new_meta
    else:
        raise RuntimeError("Container header offset fixpoint failed to converge within 10 iterations")

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(magic)
            fp.write(struct.pack("<Q", len(header_bytes)))
            fp.write(header_bytes)
            for name, mv in section_views.items():
                pad = sec_meta[name]["offset"] - fp.tell()
                if pad > 0:
                    fp.write(b"\x00" * pad)
                if len(mv) > 0:
                    fp.write(mv)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_sectioned_container_header(
    path: str | Path,
    *,
    expected_magic: bytes | None = None,
) -> tuple[bytes, dict[str, Any], int]:
    """Read magic, parsed JSON header, and file size from a 64B-aligned container."""
    in_path = Path(path)
    fp, file_size = open_regular_file_nofollow(in_path)
    try:
        if file_size < 16:
            raise ValueError(f"Truncated container file {in_path} ({file_size} B)")
        prefix = fp.read(16)
        magic = prefix[:8]
        if expected_magic is not None and magic != expected_magic:
            raise ValueError(
                f"Invalid container magic in {in_path}: expected {expected_magic!r}, got {magic!r}"
            )
        hdr_len = int(struct.unpack("<Q", prefix[8:16])[0])
        if 16 + hdr_len > file_size:
            raise ValueError(
                f"Corrupt container header length {hdr_len} in {in_path} (file_size={file_size})"
            )
        hdr_raw = fp.read(hdr_len)
    finally:
        fp.close()
    header = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(header, dict) or not isinstance(header.get("sections"), dict):
        raise ValueError(f"Malformed JSON header in {in_path}")
    spans: list[tuple[int, int, str]] = []
    for name, meta in header["sections"].items():
        if not isinstance(name, str) or not isinstance(meta, dict):
            raise ValueError(f"Malformed section metadata for {name!r} in {in_path}")
        if "offset" not in meta or "nbytes" not in meta:
            raise ValueError(f"Missing offset/nbytes for section {name!r} in {in_path}")
        off = require_strict_int(meta["offset"], f"sections[{name!r}].offset")
        nb = require_strict_int(meta["nbytes"], f"sections[{name!r}].nbytes")
        if off < 16 + hdr_len or nb < 0 or off + nb > file_size or (off & 63) != 0:
            raise ValueError(
                f"Invalid section bounds for {name!r} in {in_path}: offset={off}, nbytes={nb}, file={file_size}"
            )
        spans.append((off, off + nb, name))
    # Reject pairwise overlapping sections
    spans.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(spans)):
        prev_off, prev_end, prev_name = spans[idx - 1]
        cur_off, cur_end, cur_name = spans[idx]
        if cur_off < prev_end:
            raise ValueError(
                f"Overlapping sections in {in_path}: {prev_name!r} [{prev_off},{prev_end}) "
                f"overlaps {cur_name!r} [{cur_off},{cur_end})"
            )
    return magic, header, file_size


# ---------------------------------------------------------------------------
# Optional CLI subprocess compression helpers (zero hard third-party deps)
# ---------------------------------------------------------------------------


def find_cli_binary(name: str) -> str | None:
    """Locate an optional CLI binary (e.g., `zstd`, `brotli`) without failing if absent."""
    found = shutil.which(name)
    if found:
        return found
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"):
        cand = Path(prefix) / name
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def compress_zstd_cli(data: bytes, *, level: int = 19, threads: int = 4) -> bytes:
    """Compress bytes using optional `zstd` CLI (or `zstandard` if installed)."""
    zbin = find_cli_binary("zstd")
    if zbin is not None:
        args = [zbin, f"-{int(level)}", "-c", "--quiet"]
        if threads > 1 and len(data) >= 262_144:
            args.append(f"-T{int(threads)}")
        proc = subprocess.run(args, input=data, capture_output=True, check=True)
        return proc.stdout
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdCompressor(level=int(level)).compress(data)
    except ImportError as exc:
        raise RuntimeError(
            "zstd compression requires the `zstd` CLI (e.g. /opt/homebrew/bin/zstd) or `zstandard`"
        ) from exc


def decompress_zstd_cli(data: bytes) -> bytes:
    """Decompress zstd bytes using optional `zstd` CLI (or `zstandard` if installed)."""
    zbin = find_cli_binary("zstd")
    if zbin is not None:
        proc = subprocess.run([zbin, "-d", "-c", "--quiet"], input=data, capture_output=True, check=True)
        return proc.stdout
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdDecompressor().decompress(data)
    except ImportError as exc:
        raise RuntimeError(
            "zstd decompression requires the `zstd` CLI (e.g. /opt/homebrew/bin/zstd) or `zstandard`"
        ) from exc


def compress_brotli_cli(data: bytes, *, quality: int = 11) -> bytes:
    """Compress bytes using optional `brotli` CLI (or `brotli` package if installed)."""
    bbin = find_cli_binary("brotli")
    if bbin is not None:
        proc = subprocess.run(
            [bbin, "-q", str(int(quality)), "-c"], input=data, capture_output=True, check=True
        )
        return proc.stdout
    try:
        import brotli  # type: ignore[import-not-found]

        return brotli.compress(data, quality=int(quality))
    except ImportError as exc:
        raise RuntimeError(
            "brotli compression requires the `brotli` CLI (e.g. /opt/homebrew/bin/brotli) or `brotli`"
        ) from exc


def decompress_brotli_cli(data: bytes) -> bytes:
    """Decompress brotli bytes using optional `brotli` CLI (or `brotli` package if installed)."""
    bbin = find_cli_binary("brotli")
    if bbin is not None:
        proc = subprocess.run([bbin, "-d", "-c"], input=data, capture_output=True, check=True)
        return proc.stdout
    try:
        import brotli  # type: ignore[import-not-found]

        return brotli.decompress(data)
    except ImportError as exc:
        raise RuntimeError(
            "brotli decompression requires the `brotli` CLI (e.g. /opt/homebrew/bin/brotli) or `brotli`"
        ) from exc


# ---------------------------------------------------------------------------
# Pure-NumPy GINGER 4-pass RGP & Dhulipala BP Doc-ID Reordering
# ---------------------------------------------------------------------------


def _build_bipartite_doc_csr(
    term_offsets: np.ndarray,
    posting_doc_ids: np.ndarray,
    num_docs: int,
    *,
    min_df: int = 2,
    max_df_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build filtered forward `doc -> terms` CSR preserving all `num_docs` rows (including 0-posting docs)."""
    dfs = np.diff(term_offsets)
    max_df = max(min_df, int(max_df_frac * num_docs))
    keep_t = np.flatnonzero((dfs >= min_df) & (dfs <= max_df))
    if keep_t.size == 0 or num_docs <= 1:
        return (
            np.zeros(num_docs + 1, dtype=np.int64),
            np.zeros(num_docs, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            0,
        )

    sel_lens = dfs[keep_t]
    total_edges = int(np.sum(sel_lens))
    edge_docs = np.empty(total_edges, dtype=np.int32)
    edge_terms = np.empty(total_edges, dtype=np.int32)
    pos = 0
    for new_tid, old_tid in enumerate(keep_t.tolist()):
        a = int(term_offsets[old_tid])
        b = int(term_offsets[old_tid + 1])
        m = b - a
        edge_docs[pos : pos + m] = posting_doc_ids[a:b]
        edge_terms[pos : pos + m] = new_tid
        pos += m

    ord_d = np.argsort(edge_docs, kind="stable")
    edge_docs = edge_docs[ord_d]
    edge_terms = edge_terms[ord_d]
    doc_counts = np.bincount(edge_docs, minlength=num_docs).astype(np.int64, copy=False)
    doc_indptr = np.zeros(num_docs + 1, dtype=np.int64)
    np.cumsum(doc_counts, out=doc_indptr[1:])
    return doc_indptr, doc_counts, edge_terms, int(keep_t.size)


def _compute_log_gain_tables(max_deg: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `g(d+1) - g(d)` and `g(d-1) - g(d)` for `g(d) = d * log2(d + 1)`.

    Minimizing BP/RGP log-gap cost `dL*log2(nL/(dL+1)) + dR*log2(nR/(dR+1))` for balanced
    halves `nL == nR` is algebraically identical to maximizing `sum_t (g(dL) + g(dR))`.
    """
    n = max(4, int(max_deg) + 4)
    xs = np.arange(n, dtype=np.float64)
    g_tbl = xs * np.log2(xs + 1.0)
    g_inc = g_tbl[1:] - g_tbl[:-1]
    g_dec = np.zeros_like(g_inc)
    g_dec[1:] = g_tbl[:-2] - g_tbl[1:-1]
    return g_inc, g_dec


def rgp_reorder_docs(
    term_offsets: np.ndarray,
    posting_doc_ids: np.ndarray,
    num_docs: int,
    *,
    max_passes: int = 4,
    min_leaf: int = 64,
    max_depth: int = 12,
    min_df: int = 2,
    max_df_frac: float = 0.10,
    seed: int = 2026,
) -> np.ndarray:
    """GINGER 4-pass Randomized Greedy Partitioning (RGP) docID reordering in pure NumPy.

    Returns `perm` (`uint32[num_docs]`) where `perm[new_doc_id] = old_doc_id`.
    Strictly preserves all `num_docs` entries as a bijection (including 0-posting docs).
    """
    num_docs = int(num_docs)
    perm = np.arange(num_docs, dtype=np.uint32)
    if num_docs <= 1 or len(posting_doc_ids) == 0:
        return perm

    doc_indptr, doc_counts, edge_terms, n_kept = _build_bipartite_doc_csr(
        term_offsets, posting_doc_ids, num_docs, min_df=min_df, max_df_frac=max_df_frac
    )
    if n_kept == 0 or edge_terms.size == 0:
        return perm

    max_deg = int(np.max(np.diff(term_offsets)))
    g_inc, g_dec = _compute_log_gain_tables(max_deg)
    rng = np.random.default_rng(int(seed))

    stack: list[tuple[int, int, int]] = [(0, num_docs, 0)]
    while stack:
        start, end, depth = stack.pop()
        m = end - start
        if m <= min_leaf or depth >= max_depth:
            continue
        sub = perm[start:end]
        half = m // 2
        lens_d = doc_counts[sub]
        tot_e = int(np.sum(lens_d))
        if tot_e == 0:
            continue

        starts_d = doc_indptr[sub]
        local_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(lens_d, out=local_offsets[1:])
        base_idx = np.repeat(starts_d, lens_d)
        within_idx = np.arange(tot_e, dtype=np.int64) - np.repeat(local_offsets[:-1], lens_d)
        sub_terms = edge_terms[base_idx + within_idx]

        uniq_t, inv_t = np.unique(sub_terms, return_inverse=True)
        n_loc_t = int(uniq_t.size)
        doc_of_edge = np.repeat(np.arange(m, dtype=np.int32), lens_d)

        side = np.zeros(m, dtype=np.int8)
        side[half:] = 1
        e_side = side[doc_of_edge]
        dL = np.bincount(inv_t[e_side == 0], minlength=n_loc_t)
        dR = np.bincount(inv_t[e_side == 1], minlength=n_loc_t)

        ne_idx = np.flatnonzero(lens_d > 0)
        ne_offs = local_offsets[ne_idx]

        # GINGER RGP: up to `max_passes` randomized greedy pair sweeps (zero O(N log N) sort!)
        # Split each pass into a few micro-chunks so degree counts refresh online like GINGER §5.1.
        n_chunks = 4 if m >= 512 else 2
        for _ in range(int(max_passes)):
            left_docs = np.flatnonzero(side == 0)
            right_docs = np.flatnonzero(side == 1)
            rng.shuffle(left_docs)
            rng.shuffle(right_docs)
            lim = min(left_docs.size, right_docs.size)
            if lim == 0:
                break
            total_swaps = 0
            chunk_sz = max(1, (lim + n_chunks - 1) // n_chunks)
            for c0 in range(0, lim, chunk_sz):
                c1 = min(lim, c0 + chunk_sz)
                term_gain_l2r = g_dec[dL] + g_inc[dR]
                term_gain_r2l = g_dec[dR] + g_inc[dL]
                e_gains = np.where(e_side == 0, term_gain_l2r[inv_t], term_gain_r2l[inv_t])
                doc_gains = np.zeros(m, dtype=np.float64)
                doc_gains[ne_idx] = np.add.reduceat(e_gains, ne_offs)

                lc = left_docs[c0:c1]
                rc = right_docs[c0:c1]
                pos_mask = (doc_gains[lc] + doc_gains[rc]) > 1e-6
                k_swap = int(np.count_nonzero(pos_mask))
                if k_swap == 0:
                    continue
                swap_l = lc[pos_mask]
                swap_r = rc[pos_mask]
                side[swap_l] = 1
                side[swap_r] = 0
                e_side = side[doc_of_edge]
                dL = np.bincount(inv_t[e_side == 0], minlength=n_loc_t)
                dR = np.bincount(inv_t[e_side == 1], minlength=n_loc_t)
                total_swaps += k_swap
            if total_swaps * 100 < lim:
                break

        left_sub = sub[side == 0]
        right_sub = sub[side == 1]
        mid = start + int(left_sub.size)
        perm[start:mid] = left_sub
        perm[mid:end] = right_sub
        stack.append((mid, end, depth + 1))
        stack.append((start, mid, depth + 1))

    return perm


def bp_reorder_docs(
    term_offsets: np.ndarray,
    posting_doc_ids: np.ndarray,
    num_docs: int,
    *,
    n_iters: int = 8,
    min_leaf: int = 64,
    max_depth: int = 12,
    min_df: int = 2,
    max_df_frac: float = 0.10,
) -> np.ndarray:
    """Dhulipala Recursive Graph Bisection (BP/RGB) docID reordering in pure NumPy.

    Returns `perm` (`uint32[num_docs]`) where `perm[new_doc_id] = old_doc_id`.
    """
    num_docs = int(num_docs)
    perm = np.arange(num_docs, dtype=np.uint32)
    if num_docs <= 1 or len(posting_doc_ids) == 0:
        return perm

    doc_indptr, doc_counts, edge_terms, n_kept = _build_bipartite_doc_csr(
        term_offsets, posting_doc_ids, num_docs, min_df=min_df, max_df_frac=max_df_frac
    )
    if n_kept == 0 or edge_terms.size == 0:
        return perm

    max_deg = int(np.max(np.diff(term_offsets)))
    g_inc, g_dec = _compute_log_gain_tables(max_deg)

    stack: list[tuple[int, int, int]] = [(0, num_docs, 0)]
    while stack:
        start, end, depth = stack.pop()
        m = end - start
        if m <= min_leaf or depth >= max_depth:
            continue
        sub = perm[start:end]
        half = m // 2
        lens_d = doc_counts[sub]
        tot_e = int(np.sum(lens_d))
        if tot_e == 0:
            continue

        starts_d = doc_indptr[sub]
        local_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(lens_d, out=local_offsets[1:])
        base_idx = np.repeat(starts_d, lens_d)
        within_idx = np.arange(tot_e, dtype=np.int64) - np.repeat(local_offsets[:-1], lens_d)
        sub_terms = edge_terms[base_idx + within_idx]

        uniq_t, inv_t = np.unique(sub_terms, return_inverse=True)
        n_loc_t = int(uniq_t.size)
        doc_of_edge = np.repeat(np.arange(m, dtype=np.int32), lens_d)

        side = np.zeros(m, dtype=np.int8)
        side[half:] = 1
        e_side = side[doc_of_edge]
        dL = np.bincount(inv_t[e_side == 0], minlength=n_loc_t)
        dR = np.bincount(inv_t[e_side == 1], minlength=n_loc_t)

        ne_idx = np.flatnonzero(lens_d > 0)
        ne_offs = local_offsets[ne_idx]

        for _ in range(int(n_iters)):
            term_gain_l2r = g_dec[dL] + g_inc[dR]
            term_gain_r2l = g_dec[dR] + g_inc[dL]
            e_gains = np.where(e_side == 0, term_gain_l2r[inv_t], term_gain_r2l[inv_t])
            doc_gains = np.zeros(m, dtype=np.float64)
            doc_gains[ne_idx] = np.add.reduceat(e_gains, ne_offs)

            left_docs = np.flatnonzero(side == 0)
            right_docs = np.flatnonzero(side == 1)
            lo = left_docs[np.argsort(-doc_gains[left_docs], kind="stable")]
            ro = right_docs[np.argsort(-doc_gains[right_docs], kind="stable")]
            n_pair = min(lo.size, ro.size)
            pair_sum = doc_gains[lo[:n_pair]] + doc_gains[ro[:n_pair]]
            k_swap = int(np.count_nonzero(pair_sum > 1e-6))
            if k_swap == 0:
                break
            k_swap = min(k_swap, max(1, half // 4))
            side[lo[:k_swap]] = 1
            side[ro[:k_swap]] = 0
            e_side = side[doc_of_edge]
            dL = np.bincount(inv_t[e_side == 0], minlength=n_loc_t)
            dR = np.bincount(inv_t[e_side == 1], minlength=n_loc_t)

        left_sub = sub[side == 0]
        right_sub = sub[side == 1]
        mid = start + int(left_sub.size)
        perm[start:mid] = left_sub
        perm[mid:end] = right_sub
        stack.append((mid, end, depth + 1))
        stack.append((start, mid, depth + 1))

    return perm


# ---------------------------------------------------------------------------
# Exact Bit-Packed Integer Codecs: VByte, OptPFD, EF128, Gap-Byte-Transposed
# ---------------------------------------------------------------------------


def encode_vbyte(vals: np.ndarray | Sequence[int]) -> bytes:
    """Encode unsigned integers using 7-bit little-endian VByte (LEB128)."""
    out = bytearray()
    seq = vals.tolist() if isinstance(vals, np.ndarray) else vals
    for raw in seq:
        v = int(raw)
        if v < 0:
            raise ValueError(f"VByte requires non-negative integers, got {v}")
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def decode_vbyte(buf: bytes | memoryview, count: int, offset: int = 0) -> tuple[np.ndarray, int]:
    """Decode `count` VByte unsigned 32-bit integers starting at `offset`."""
    out = np.empty(count, dtype=np.uint32)
    pos = int(offset)
    n = len(buf)
    for i in range(count):
        val = 0
        shift = 0
        while True:
            if pos >= n:
                raise ValueError("Truncated VByte stream")
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
            if shift > 35:
                raise ValueError("Corrupt VByte stream (>35 bit shift)")
        out[i] = val
    return out, pos


def _pack_fixed_bits_le(vals: np.ndarray, bitwidth: int) -> bytes:
    """Pack `m` unsigned integers at exact `bitwidth` bits each (LSB-first little-endian)."""
    m = int(vals.size)
    if m == 0 or bitwidth == 0:
        return b""
    n_bytes = (m * bitwidth + 7) // 8
    if bitwidth == 8:
        return vals.astype(np.uint8, copy=False).tobytes()
    if bitwidth == 16:
        return vals.astype("<u2", copy=False).tobytes()
    if bitwidth == 32:
        return vals.astype("<u4", copy=False).tobytes()
    if bitwidth == 4 and (m & 1) == 0:
        v = vals.astype(np.uint8, copy=False)
        return (v[0::2] | (v[1::2] << 4)).tobytes()
    # General exact LSB-first bit-pack via Python arbitrary-precision int (very fast for m <= 128!)
    acc = 0
    shift = 0
    for v in vals.tolist():
        acc |= int(v) << shift
        shift += bitwidth
    return acc.to_bytes(n_bytes, "little")


def _unpack_fixed_bits_le(
    buf: bytes | memoryview, count: int, bitwidth: int, offset: int = 0
) -> tuple[np.ndarray, int]:
    """Unpack `count` unsigned 32-bit integers packed at `bitwidth` bits each (LSB-first)."""
    if count == 0 or bitwidth == 0:
        return np.zeros(count, dtype=np.uint32), offset
    n_bytes = (count * bitwidth + 7) // 8
    end = offset + n_bytes
    if end > len(buf):
        raise ValueError(f"Truncated bit-packed block: need {end} B, have {len(buf)} B")
    raw = buf[offset:end]
    if bitwidth == 8:
        return np.frombuffer(raw, dtype=np.uint8).astype(np.uint32), end
    if bitwidth == 16:
        return np.frombuffer(raw, dtype="<u2").astype(np.uint32), end
    if bitwidth == 32:
        return np.frombuffer(raw, dtype="<u4").copy(), end
    if bitwidth == 4 and (count & 1) == 0:
        arr = np.frombuffer(raw, dtype=np.uint8)
        out = np.empty(count, dtype=np.uint32)
        out[0::2] = arr & 0x0F
        out[1::2] = arr >> 4
        return out, end
    acc = int.from_bytes(raw, "little")
    mask = (1 << bitwidth) - 1
    out = np.empty(count, dtype=np.uint32)
    for i in range(count):
        out[i] = acc & mask
        acc >>= bitwidth
    return out, end


def encode_optpfd_block(vals: np.ndarray) -> bytes:
    """Encode a block (`1 <= m <= 128`) of unsigned uint32 values with `OptPFD`.

    Binary layout (matching Lean 4.36 `optpfd128Bits` 2-byte packed header):
      - Byte 0: `bit 7 = 0` (OptPFD mode), `bits 6..5 = hi_bytes_code` (`0..3`), `bits 4..0 = b` (`0..31`)
        * Special raw-32 escape: `(b=31, hi_bytes_code=3, n_exc=0)` -> `b_eff = 32, n_exc = 0`.
      - Byte 1: `n_exc` (`0..127`)
      - Base payload: `(m * b_eff + 7) // 8` bytes (LSB-first `b_eff`-bit low parts)
      - Exceptions (`n_exc > 0`):
        * `uint8[n_exc]` slot positions (`0..m-1`)
        * `n_exc * hi_bytes` little-endian high parts (`val >> b_eff`), where `hi_bytes = hi_bytes_code + 1`.
    """
    arr = np.asarray(vals, dtype=np.uint32)
    m = int(arr.size)
    if m == 0 or m > 128:
        raise ValueError(f"OptPFD block size must be in 1..128, got {m}")
    mx = int(arr.max())
    if mx == 0:
        return b"\x00\x00"

    max_b = mx.bit_length()
    if max_b == 32:
        # Check if raw-32 escape or OptPFD with exceptions is smaller
        best_b = 32
        best_hi_bytes = 0
        best_n_exc = 0
        best_bytes = 2 + m * 4
    else:
        best_b = max_b
        best_hi_bytes = 0
        best_n_exc = 0
        best_bytes = 2 + (m * max_b + 7) // 8

    # Compute exact bit-length histogram in O(m) vectorized NumPy (no Python loop over m!)
    # Use integer frexp-free floor(log2) via float64 (exact for all uint32 since 53-bit mantissa!)
    bws = np.zeros(m, dtype=np.int32)
    nz = arr > 0
    if np.any(nz):
        # Exact bit_length for every uint32 in [1, 2^32 - 1]
        _, exp = np.frexp(arr[nz].astype(np.float64))
        bws[nz] = exp.astype(np.int32)
    hist = np.bincount(bws, minlength=33)
    # suffix_exc[b] = count of elements with bw > b
    suffix_exc = np.cumsum(hist[::-1])[::-1]

    max_exc = min(127, m // 4)
    for b in range(0, min(max_b, 32)):
        n_exc = int(suffix_exc[b + 1]) if b + 1 <= 32 else 0
        if n_exc == 0 or n_exc > max_exc:
            continue
        hi_bytes = (max_b - b + 7) // 8
        if hi_bytes > 4:
            continue
        cand_bytes = 2 + (m * b + 7) // 8 + n_exc * (1 + hi_bytes)
        if cand_bytes < best_bytes:
            best_bytes = cand_bytes
            best_b = b
            best_hi_bytes = hi_bytes
            best_n_exc = n_exc

    if best_b == 32:
        # Special raw-32 escape: b=31, hi_bytes_code=3, n_exc=0
        hdr = bytes([(3 << 5) | 31, 0])
        return hdr + arr.astype("<u4", copy=False).tobytes()

    if best_n_exc == 0:
        hdr = bytes([best_b & 0x1F, 0])
        return hdr + _pack_fixed_bits_le(arr, best_b)

    hi_code = best_hi_bytes - 1
    hdr = bytes([((hi_code & 0x03) << 5) | (best_b & 0x1F), best_n_exc])
    if best_b > 0:
        lo_mask = np.uint32((1 << best_b) - 1)
        lo_vals = arr & lo_mask
        base_payload = _pack_fixed_bits_le(lo_vals, best_b)
    else:
        base_payload = b""

    exc_pos = np.flatnonzero(bws > best_b).astype(np.uint8)
    exc_hi = (arr[exc_pos] >> np.uint32(best_b)).tolist()
    exc_bytes = bytearray()
    for hv in exc_hi:
        exc_bytes.extend(int(hv).to_bytes(best_hi_bytes, "little"))
    return hdr + base_payload + exc_pos.tobytes() + bytes(exc_bytes)


def decode_optpfd_block(
    buf: bytes | memoryview, count: int, offset: int = 0
) -> tuple[np.ndarray, int]:
    """Decode an `OptPFD` block of `count` (`1..128`) unsigned uint32 values."""
    if offset + 2 > len(buf):
        raise ValueError("Truncated OptPFD block header")
    b0 = int(buf[offset])
    n_exc = int(buf[offset + 1])
    if (b0 & 0x80) != 0:
        raise ValueError(f"Expected OptPFD header (bit 7 == 0), got 0x{b0:02x}")
    hi_code = (b0 >> 5) & 0x03
    b = b0 & 0x1F
    pos = offset + 2

    if b == 31 and hi_code == 3 and n_exc == 0:
        return _unpack_fixed_bits_le(buf, count, 32, pos)

    out, pos = _unpack_fixed_bits_le(buf, count, b, pos)
    if n_exc > 0:
        hi_bytes = hi_code + 1
        if pos + n_exc * (1 + hi_bytes) > len(buf):
            raise ValueError("Truncated OptPFD exceptions")
        exc_pos = np.frombuffer(buf[pos : pos + n_exc], dtype=np.uint8)
        pos += n_exc
        for i in range(n_exc):
            hv = int.from_bytes(buf[pos : pos + hi_bytes], "little")
            pos += hi_bytes
            out[int(exc_pos[i])] |= np.uint32(hv << b)
    return out, pos


def encode_ef128_block(doc_ids: np.ndarray, base: int) -> bytes:
    """Encode a full strictly increasing block (`m = 128`) of docIDs >= `base` with `EF128`.

    Binary layout (2-byte self-contained header):
      - Byte 0: `0x80 | lo_b` (bit 7 = `1` identifies `EF128`; `lo_b` in `0..32`)
      - Byte 1: `hi_nbytes` (`1..48` — mathematically `<= 48` for `m=128`)
      - Upper unary bitmap: `hi_nbytes` bytes (bit `k + (v[k] >> lo_b)` set to 1)
      - Lower packed bits: `(m * lo_b + 7) // 8` bytes (LSB-first `lo_b`-bit values).
    """
    arr = np.asarray(doc_ids, dtype=np.uint64)
    m = int(arr.size)
    if m == 0 or m > 128:
        raise ValueError(f"EF128 block size must be in 1..128, got {m}")
    rel = arr - np.uint64(base)
    u_span = int(rel[-1])
    if u_span < m:
        lo_b = 0
    else:
        lo_b = int((u_span // m).bit_length() - 1)
    hi_vals = (rel >> np.uint64(lo_b)).astype(np.int64)
    hi_total_bits = m + int(hi_vals[-1]) + 1
    hi_nbytes = (hi_total_bits + 7) // 8
    assert hi_nbytes <= 255

    hi_buf = bytearray(hi_nbytes)
    for k, hv in enumerate(hi_vals.tolist()):
        bit_pos = k + hv
        hi_buf[bit_pos >> 3] |= 1 << (bit_pos & 7)

    if lo_b > 0:
        lo_vals = (rel & np.uint64((1 << lo_b) - 1)).astype(np.uint32)
        lo_payload = _pack_fixed_bits_le(lo_vals, lo_b)
    else:
        lo_payload = b""
    return bytes([0x80 | (lo_b & 0x3F), hi_nbytes]) + bytes(hi_buf) + lo_payload


def decode_ef128_block(
    buf: bytes | memoryview, count: int, base: int, offset: int = 0
) -> tuple[np.ndarray, int]:
    """Decode an `EF128` block of `count` strictly increasing docIDs relative to `base`."""
    if offset + 2 > len(buf):
        raise ValueError("Truncated EF128 block header")
    b0 = int(buf[offset])
    if (b0 & 0x80) == 0:
        raise ValueError(f"Expected EF128 header (bit 7 == 1), got 0x{b0:02x}")
    lo_b = b0 & 0x3F
    hi_nbytes = int(buf[offset + 1])
    pos = offset + 2
    if pos + hi_nbytes > len(buf):
        raise ValueError("Truncated EF128 upper unary bitmap")
    hi_slice = buf[pos : pos + hi_nbytes]
    pos += hi_nbytes

    lo_vals, pos = _unpack_fixed_bits_le(buf, count, lo_b, pos)
    out = np.empty(count, dtype=np.uint32)
    k = 0
    for byte_idx in range(hi_nbytes):
        byte_val = int(hi_slice[byte_idx])
        while byte_val:
            lsb = byte_val & -byte_val
            bit_in_byte = lsb.bit_length() - 1
            bit_pos = (byte_idx << 3) + bit_in_byte
            hi_v = bit_pos - k
            out[k] = np.uint32(base + ((hi_v << lo_b) | int(lo_vals[k])))
            k += 1
            if k == count:
                return out, pos
            byte_val ^= lsb
    if k != count:
        raise ValueError(f"Corrupt EF128 block: decoded {k} < {count} docIDs")
    return out, pos


def docs_to_gaps(sorted_docs: np.ndarray) -> np.ndarray:
    """Convert strictly increasing docIDs to d-gaps minus 1 (`gaps[0]=d[0], gaps[i]=d[i]-d[i-1]-1`)."""
    arr = np.asarray(sorted_docs, dtype=np.uint32)
    if arr.size == 0:
        return np.empty(0, dtype=np.uint32)
    gaps = np.empty_like(arr)
    gaps[0] = arr[0]
    if arr.size > 1:
        diffs = arr[1:].astype(np.int64) - arr[:-1].astype(np.int64)
        if np.any(diffs <= 0):
            raise ValueError("Posting docIDs must be strictly increasing")
        gaps[1:] = (diffs - 1).astype(np.uint32)
    return gaps


def gaps_to_docs(gaps: np.ndarray, *, base: int = 0) -> np.ndarray:
    """Reconstruct strictly increasing docIDs from d-gaps minus 1 starting from `base`."""
    arr = np.asarray(gaps, dtype=np.uint64)
    if arr.size == 0:
        return np.empty(0, dtype=np.uint32)
    out = np.empty(arr.size, dtype=np.uint64)
    out[0] = np.uint64(base) + arr[0]
    if arr.size > 1:
        # d[i] = d[i-1] + 1 + gaps[i] => cumsum(gaps + 1) shifted!
        out[1:] = out[0] + np.cumsum(arr[1:] + np.uint64(1))
    return out.astype(np.uint32)


def encode_gap_byte_transposed(gaps: np.ndarray, *, gap_bytes: int | None = None) -> tuple[bytes, int]:
    """Encode `gaps` (`uint32[nnz]`) as `gap_bytes` contiguous byte planes (`b0 || b1 [|| b2 [|| b3]]`)."""
    arr = np.asarray(gaps, dtype=np.uint32)
    if arr.size == 0:
        eff_gb = 1 if gap_bytes is None else int(gap_bytes)
        return b"", eff_gb
    mx = int(arr.max())
    min_gb = 1 if mx < 256 else (2 if mx < 65536 else (3 if mx < (1 << 24) else 4))
    eff_gb = min_gb if gap_bytes is None else max(min_gb, int(gap_bytes))
    if eff_gb not in (1, 2, 3, 4):
        raise ValueError(f"gap_bytes must be in 1..4, got {eff_gb}")
    planes = [((arr >> np.uint32(8 * k)) & np.uint32(0xFF)).astype(np.uint8).tobytes() for k in range(eff_gb)]
    return b"".join(planes), eff_gb


def decode_gap_byte_transposed(buf: bytes | memoryview, nnz: int, gap_bytes: int) -> np.ndarray:
    """Decode `nnz` uint32 gaps from `gap_bytes` contiguous byte planes."""
    if nnz == 0:
        return np.empty(0, dtype=np.uint32)
    if gap_bytes not in (1, 2, 3, 4):
        raise ValueError(f"gap_bytes must be in 1..4, got {gap_bytes}")
    expected = nnz * gap_bytes
    if len(buf) != expected:
        raise ValueError(f"Transposed gap plane length mismatch: expected {expected} B, got {len(buf)} B")
    out = np.frombuffer(buf[:nnz], dtype=np.uint8).astype(np.uint32)
    for k in range(1, gap_bytes):
        plane = np.frombuffer(buf[k * nnz : (k + 1) * nnz], dtype=np.uint8).astype(np.uint32)
        out |= plane << np.uint32(8 * k)
    return out


def encode_tiered_doc_list(
    sorted_docs: np.ndarray,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[bytes, list[int], list[int], dict[str, int]]:
    """Encode one term's strictly increasing docIDs into self-contained Tiered RAM blocks.

    Rules (matching `BM25_PerList_Dominance.lean` + `wave0_schema_freeze.md`):
      - `df < 16`        -> scalar VByte on d-gaps minus 1
      - `16 <= df < 128` -> single OptPFD partial block on d-gaps minus 1
      - `df >= 128`      -> full `B=128` blocks choosing `min(EF128, OptPFD128)` + tail
                            (`rem < 16` VByte, `16 <= rem < 128` OptPFD partial).

    Returns `(encoded_bytes, block_rel_offsets, block_max_docs, block_stats)`.
    """
    arr = np.asarray(sorted_docs, dtype=np.uint32)
    L = int(arr.size)
    stats = {"ef128": 0, "optpfd128": 0, "optpfd_partial": 0, "vbyte": 0}
    if L == 0:
        return b"", [], [], stats

    gaps = docs_to_gaps(arr)
    if L < 16:
        stats["vbyte"] += 1
        return encode_vbyte(gaps), [0], [int(arr[-1])], stats

    if L < block_size:
        stats["optpfd_partial"] += 1
        return encode_optpfd_block(gaps), [0], [int(arr[-1])], stats

    out = bytearray()
    rel_offsets: list[int] = []
    max_docs: list[int] = []
    base = 0
    for s in range(0, L, block_size):
        e = min(L, s + block_size)
        m = e - s
        rel_offsets.append(len(out))
        blk_docs = arr[s:e]
        max_docs.append(int(blk_docs[-1]))
        # Block-local gaps relative to `base` (so every block decodes independently!)
        blk_gaps = np.empty(m, dtype=np.uint32)
        blk_gaps[0] = np.uint32(int(blk_docs[0]) - base)
        if m > 1:
            blk_gaps[1:] = gaps[s + 1 : e]
        if m == block_size:
            cand_pfd = encode_optpfd_block(blk_gaps)
            cand_ef = encode_ef128_block(blk_docs, base)
            if len(cand_ef) <= len(cand_pfd):
                out.extend(cand_ef)
                stats["ef128"] += 1
            else:
                out.extend(cand_pfd)
                stats["optpfd128"] += 1
        elif m < 16:
            out.extend(encode_vbyte(blk_gaps))
            stats["vbyte"] += 1
        else:
            out.extend(encode_optpfd_block(blk_gaps))
            stats["optpfd_partial"] += 1
        base = int(blk_docs[-1]) + 1
    return bytes(out), rel_offsets, max_docs, stats


def decode_tiered_doc_block(
    buf: bytes | memoryview,
    count: int,
    base: int,
    offset: int = 0,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[np.ndarray, int]:
    """Decode one block (`1..block_size` postings) from a Tiered RAM docID stream."""
    if count <= 0:
        return np.empty(0, dtype=np.uint32), offset
    if count < 16:
        gaps, next_pos = decode_vbyte(buf, count, offset)
        return gaps_to_docs(gaps, base=base), next_pos
    if count == block_size and (int(buf[offset]) & 0x80) != 0:
        return decode_ef128_block(buf, count, base, offset)
    gaps, next_pos = decode_optpfd_block(buf, count, offset)
    return gaps_to_docs(gaps, base=base), next_pos


def decode_tiered_doc_list(
    buf: bytes | memoryview,
    df: int,
    offset: int = 0,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[np.ndarray, int]:
    """Decode an entire Tiered RAM posting list of length `df` starting at `offset`."""
    if df <= 0:
        return np.empty(0, dtype=np.uint32), offset
    if df < block_size:
        return decode_tiered_doc_block(buf, df, 0, offset, block_size=block_size)
    out = np.empty(df, dtype=np.uint32)
    pos = offset
    base = 0
    for s in range(0, df, block_size):
        m = min(block_size, df - s)
        blk, pos = decode_tiered_doc_block(buf, m, base, pos, block_size=block_size)
        out[s : s + m] = blk
        base = int(blk[-1]) + 1
    return out, pos


def encode_tiered_tf_list(
    tfs_m1: np.ndarray,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[bytes, list[int], list[int]]:
    """Encode one term's `tf - 1` values with `OptPFD128(tf - 1)` + 1-bit `all_tf_eq_1` flag.

    Returns `(encoded_bytes, block_rel_offsets, all_tf_eq_1_flags)` where each flag is `0` or `1`.
    Blocks with `all_tf_eq_1 == 1` emit ZERO payload bytes!
    """
    arr = np.asarray(tfs_m1, dtype=np.uint32)
    L = int(arr.size)
    if L == 0:
        return b"", [], []
    out = bytearray()
    rel_offsets: list[int] = []
    all1_flags: list[int] = []
    for s in range(0, L, block_size):
        e = min(L, s + block_size)
        blk = arr[s:e]
        m = e - s
        rel_offsets.append(len(out))
        if int(blk.max()) == 0:
            all1_flags.append(1)
            continue
        all1_flags.append(0)
        if m < 16:
            out.extend(encode_vbyte(blk))
        else:
            out.extend(encode_optpfd_block(blk))
    return bytes(out), rel_offsets, all1_flags


def decode_tiered_tf_block(
    buf: bytes | memoryview,
    count: int,
    all_tf_eq_1: bool,
    offset: int = 0,
) -> tuple[np.ndarray, int]:
    """Decode one `tf - 1` block (`1..128` values), returning `tf` (`>= 1`, uint32)."""
    if count <= 0:
        return np.empty(0, dtype=np.uint32), offset
    if all_tf_eq_1:
        return np.ones(count, dtype=np.uint32), offset
    if count < 16:
        tfs_m1, next_pos = decode_vbyte(buf, count, offset)
    else:
        tfs_m1, next_pos = decode_optpfd_block(buf, count, offset)
    return (tfs_m1 + np.uint32(1)).astype(np.uint32, copy=False), next_pos


def pack_bit_flags(flags: Sequence[int]) -> bytes:
    """Pack a sequence of `0`/`1` flags LSB-first into bytes."""
    n = len(flags)
    if n == 0:
        return b""
    out = bytearray((n + 7) // 8)
    for i, f in enumerate(flags):
        if f:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def unpack_bit_flag(packed: bytes | memoryview, index: int) -> bool:
    """Read a single LSB-first bit flag at `index`."""
    return bool((int(packed[index >> 3]) >> (index & 7)) & 1)


# ---------------------------------------------------------------------------
# FSBM0002 Container: Packer, Transcoder, and Lossless Reference Reader
# ---------------------------------------------------------------------------


@dataclass
class BM25WireBuildStats:
    """Build & compression diagnostics returned by `build_bm25_wire` / `FSBM2Index`."""

    num_docs: int
    vocab_size: int
    nnz: int
    wire_plane: WirePlane
    doc_order: DocOrderMode
    raw_file_bytes: int
    raw_postings_bytes: int
    raw_bits_per_posting: float
    mean_log2_gap: float
    ef128_blocks: int = 0
    optpfd128_blocks: int = 0
    optpfd_partial_blocks: int = 0
    vbyte_blocks: int = 0
    all_tf_eq_1_blocks: int = 0
    total_blocks: int = 0


def _extract_bm25_integer_postings(
    documents: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    lowercase: bool = True,
    min_token_len: int = 1,
    stopwords: Sequence[str] | frozenset[str] | None = None,
    dehyphenate_linebreaks: bool = False,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Tokenize documents identically to `BM25Index` and return exact integer postings `(docs, tfs)`."""
    sw = (
        frozenset((str(w).lower() if lowercase else str(w)) for w in stopwords)
        if stopwords is not None
        else None
    )
    n_docs = len(documents)
    doc_lengths = np.zeros(n_docs, dtype=np.uint32)
    term_to_id: dict[str, int] = {}
    vocab: list[str] = []
    postings_doc: list[list[int]] = []
    postings_tf: list[list[int]] = []

    for did, text in enumerate(documents):
        toks = tokenize_lexical(
            text,
            lowercase=lowercase,
            stopwords=sw,
            min_token_len=min_token_len,
            dehyphenate_linebreaks=dehyphenate_linebreaks,
        )
        doc_lengths[did] = len(toks)
        if not toks:
            continue
        for term, tf in Counter(toks).items():
            tid = term_to_id.get(term)
            if tid is None:
                tid = len(vocab)
                term_to_id[term] = tid
                vocab.append(term)
                postings_doc.append([did])
                postings_tf.append([tf])
            else:
                postings_doc[tid].append(did)
                postings_tf[tid].append(tf)

    vocab_size = len(vocab)
    term_offsets = np.zeros(vocab_size + 1, dtype=np.int64)
    for tid in range(vocab_size):
        term_offsets[tid + 1] = term_offsets[tid] + len(postings_doc[tid])
    nnz = int(term_offsets[-1])
    flat_docs = np.empty(nnz, dtype=np.int32)
    flat_tfs = np.empty(nnz, dtype=np.uint32)
    for tid in range(vocab_size):
        s0, s1 = int(term_offsets[tid]), int(term_offsets[tid + 1])
        flat_docs[s0:s1] = postings_doc[tid]
        flat_tfs[s0:s1] = postings_tf[tid]
    avgdl = float(doc_lengths.astype(np.float64).mean()) if n_docs > 0 else 0.0
    return vocab, term_offsets, flat_docs, flat_tfs, doc_lengths, avgdl


def _encode_vocab_table(vocab: Sequence[str]) -> tuple[np.ndarray, bytes]:
    offsets = np.zeros(len(vocab) + 1, dtype=np.uint32)
    raw = bytearray()
    for i, term in enumerate(vocab):
        b = term.encode("utf-8")
        raw.extend(b)
        offsets[i + 1] = len(raw)
    return offsets, bytes(raw)


def _decode_vocab_table(offsets: np.ndarray, raw: bytes | memoryview) -> tuple[list[str], dict[str, int]]:
    n = max(0, int(offsets.size) - 1)
    raw_b = bytes(raw)
    vocab: list[str] = []
    t2i: dict[str, int] = {}
    for i in range(n):
        s = raw_b[int(offsets[i]) : int(offsets[i + 1])].decode("utf-8")
        vocab.append(s)
        t2i[s] = i
    return vocab, t2i


def _pack_u16_with_overflow(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(arr, dtype=np.uint32)
    over = vals >= 65535
    packed = np.where(over, 65535, vals).astype("<u2")
    overflow = vals[over].astype("<u4")
    return packed, overflow


def _unpack_u16_with_overflow(packed: np.ndarray, overflow: np.ndarray | None) -> np.ndarray:
    out = np.asarray(packed, dtype=np.uint32).copy()
    if overflow is not None and overflow.size > 0:
        mask = out == 65535
        if int(np.count_nonzero(mask)) != int(overflow.size):
            raise ValueError("doclen overflow count mismatch")
        out[mask] = overflow.astype(np.uint32, copy=False)
    return out


def _pack_u8_with_overflow(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(arr, dtype=np.uint32)
    over = vals >= 255
    packed = np.where(over, 255, vals).astype(np.uint8)
    overflow = vals[over].astype("<u4")
    return packed, overflow


def _unpack_u8_with_overflow(packed: np.ndarray, overflow: np.ndarray | None) -> np.ndarray:
    out = np.asarray(packed, dtype=np.uint32).copy()
    if overflow is not None and overflow.size > 0:
        mask = out == 255
        if int(np.count_nonzero(mask)) != int(overflow.size):
            raise ValueError("tf overflow count mismatch")
        out[mask] = overflow.astype(np.uint32, copy=False)
    return out


def _compute_bm25_posting_scores_f32(
    idf: float,
    tfs: np.ndarray,
    doc_ids: np.ndarray,
    dl_norm: np.ndarray,
    k1: float,
) -> np.ndarray:
    """Compute exact `BM25Index`-compatible float32 posting scores (bit-for-bit identical)."""
    tf_f = tfs.astype(np.float32)
    denom = tf_f + np.float32(k1) * dl_norm[doc_ids]
    tf_norm = np.where(
        denom > np.float32(0.0),
        (tf_f * np.float32(k1 + 1.0)) / denom,
        np.float32(0.0),
    ).astype(np.float32)
    return (np.float32(idf) * tf_norm).astype(np.float32)


def pack_bm25_wire(
    documents: Sequence[str],
    out_path: str | Path,
    *,
    wire_plane: WirePlane = "transposed_offline",
    doc_order: DocOrderMode = "rgp",
    doc_id_perm: np.ndarray | None = None,
    k1: float = 1.5,
    b: float = 0.75,
    lowercase: bool = True,
    min_token_len: int = 1,
    stopwords: Sequence[str] | frozenset[str] | None = None,
    dehyphenate_linebreaks: bool = False,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rgp_passes: int = 4,
    seed: int = 2026,
) -> BM25WireBuildStats:
    """Pack a lossless `FSBM0002` 2-plane RGP-reordered BM25 container from raw documents."""
    if wire_plane not in ("transposed_offline", "tiered_range"):
        raise ValueError(f"Unsupported wire_plane={wire_plane!r}")
    if doc_order not in ("identity", "rgp", "bp", "custom"):
        raise ValueError(f"Unsupported doc_order={doc_order!r}")
    block_size = validate_block_size(block_size)

    vocab, term_offsets, flat_docs, flat_tfs, doc_lengths, avgdl = _extract_bm25_integer_postings(
        documents,
        k1=k1,
        b=b,
        lowercase=lowercase,
        min_token_len=min_token_len,
        stopwords=stopwords,
        dehyphenate_linebreaks=dehyphenate_linebreaks,
    )
    return pack_bm25_wire_from_csr(
        vocab=vocab,
        term_offsets=term_offsets,
        posting_doc_ids=flat_docs,
        posting_tfs=flat_tfs,
        doc_lengths=doc_lengths,
        out_path=out_path,
        wire_plane=wire_plane,
        doc_order=doc_order,
        doc_id_perm=doc_id_perm,
        k1=k1,
        b=b,
        avgdl=avgdl,
        lowercase=lowercase,
        min_token_len=min_token_len,
        dehyphenate_linebreaks=dehyphenate_linebreaks,
        block_size=block_size,
        rgp_passes=rgp_passes,
        seed=seed,
    )


def pack_bm25_wire_from_csr(
    *,
    vocab: Sequence[str],
    term_offsets: np.ndarray,
    posting_doc_ids: np.ndarray,
    posting_tfs: np.ndarray,
    doc_lengths: np.ndarray,
    out_path: str | Path,
    wire_plane: WirePlane = "transposed_offline",
    doc_order: DocOrderMode = "rgp",
    doc_id_perm: np.ndarray | None = None,
    k1: float = 1.5,
    b: float = 0.75,
    avgdl: float | None = None,
    lowercase: bool = True,
    min_token_len: int = 1,
    dehyphenate_linebreaks: bool = False,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rgp_passes: int = 4,
    seed: int = 2026,
) -> BM25WireBuildStats:
    """Pack a lossless `FSBM0002` container from pre-tokenized CSR integer postings."""
    if wire_plane not in ("transposed_offline", "tiered_range"):
        raise ValueError(f"Unsupported wire_plane={wire_plane!r}")
    if doc_order not in ("identity", "rgp", "bp", "custom"):
        raise ValueError(f"Unsupported doc_order={doc_order!r}")
    block_size = validate_block_size(block_size)

    term_offsets_i64 = np.ascontiguousarray(term_offsets, dtype=np.int64)
    flat_docs = np.ascontiguousarray(posting_doc_ids, dtype=np.int32)
    raw_tfs = np.asarray(posting_tfs)
    if raw_tfs.size > 0 and (
        raw_tfs.dtype == np.bool_
        or not np.issubdtype(raw_tfs.dtype, np.integer)
        or int(raw_tfs.min()) < 1
    ):
        raise ValueError("posting_tfs must contain strictly positive integers (>= 1)")
    flat_tfs = np.ascontiguousarray(raw_tfs, dtype=np.uint32)
    doc_lengths_u32 = np.ascontiguousarray(doc_lengths, dtype=np.uint32)
    num_docs = int(doc_lengths_u32.size)
    vocab_size = len(vocab)
    nnz = int(flat_docs.size)
    if flat_tfs.size != nnz:
        raise ValueError(f"posting_tfs size ({flat_tfs.size}) != posting_doc_ids size ({nnz})")
    if term_offsets_i64.ndim != 1 or term_offsets_i64.size != vocab_size + 1:
        raise ValueError(f"term_offsets shape {term_offsets_i64.shape} != ({vocab_size + 1},)")
    eff_avgdl = float(doc_lengths_u32.astype(np.float64).mean()) if (avgdl is None and num_docs > 0) else float(avgdl or 0.0)

    # Determine docID permutation `perm[internal_id] = external_id`
    if doc_id_perm is not None:
        perm = validate_doc_id_perm(doc_id_perm, num_docs)
    elif doc_order == "rgp":
        perm = rgp_reorder_docs(
            term_offsets_i64, flat_docs, num_docs, max_passes=rgp_passes, seed=seed
        )
    elif doc_order == "bp":
        perm = bp_reorder_docs(term_offsets_i64, flat_docs, num_docs)
    elif doc_order == "custom":
        raise ValueError("doc_order='custom' requires an explicit doc_id_perm array")
    else:
        perm = np.arange(num_docs, dtype=np.uint32)

    eff_doc_order = resolve_doc_order_for_header(doc_order, perm if doc_id_perm is not None else None, num_docs)

    inv_perm = np.empty(num_docs, dtype=np.uint32)
    if num_docs > 0:
        inv_perm[perm] = np.arange(num_docs, dtype=np.uint32)
        reordered_doclens = doc_lengths_u32[perm]
    else:
        reordered_doclens = doc_lengths_u32

    # Compute exact BM25 dl_norm & idf (for lossless block-max upper bounds in tiered_range)
    if eff_avgdl > 0.0 and num_docs > 0:
        dl_norm = (
            np.float32(1.0 - b)
            + np.float32(b) * (reordered_doclens.astype(np.float32) / np.float32(eff_avgdl))
        ).astype(np.float32)
    else:
        dl_norm = np.ones(num_docs, dtype=np.float32)

    term_dfs = np.diff(term_offsets_i64).astype(np.uint32)
    dfs_f64 = term_dfs.astype(np.float64)
    idfs = (
        np.log1p((float(num_docs) - dfs_f64 + 0.5) / (dfs_f64 + 0.5)).astype(np.float32)
        if vocab_size > 0 and num_docs > 0
        else np.empty(0, dtype=np.float32)
    )

    # Remap and sort each posting list by internal docID; collect gap stats
    remapped_docs = np.empty(nnz, dtype=np.uint32)
    remapped_tfs = np.empty(nnz, dtype=np.uint32)
    all_gaps = np.empty(nnz, dtype=np.uint32)

    for tid in range(vocab_size):
        s0, s1 = int(term_offsets_i64[tid]), int(term_offsets_i64[tid + 1])
        if s1 <= s0:
            continue
        nd = inv_perm[flat_docs[s0:s1]]
        tfs = flat_tfs[s0:s1]
        if s1 - s0 > 1:
            order = np.argsort(nd, kind="stable")
            nd = nd[order]
            tfs = tfs[order]
        remapped_docs[s0:s1] = nd
        remapped_tfs[s0:s1] = tfs
        all_gaps[s0:s1] = docs_to_gaps(nd)

    mean_log2_gap = (
        float(np.mean(np.log2(all_gaps.astype(np.float64) + 1.0))) if nnz > 0 else 0.0
    )

    doclen_u16, doclen_over = _pack_u16_with_overflow(reordered_doclens)
    vocab_offsets_u32, vocab_utf8 = _encode_vocab_table(vocab)

    sections: dict[str, bytes | np.ndarray] = {
        "term_df_u32": term_dfs.astype("<u4", copy=False),
        "doclen_u16": doclen_u16,
        "vocab_offsets_u32": vocab_offsets_u32.astype("<u4", copy=False),
        "vocab_utf8": vocab_utf8,
    }
    if doclen_over.size > 0:
        sections["doclen_overflow_u32"] = doclen_over
    if eff_doc_order != "identity" or doc_id_perm is not None:
        sections["doc_id_perm_u32"] = perm.astype("<u4", copy=False)

    base_header: dict[str, Any] = {
        "schemaVersion": FSBM_V2_SCHEMA_VERSION,
        "numDocs": num_docs,
        "vocabSize": vocab_size,
        "nnz": nnz,
        "k1": float(k1),
        "b": float(b),
        "avgdl": float(eff_avgdl),
        "lowercase": bool(lowercase),
        "minTokenLen": int(min_token_len),
        "blockSize": int(block_size),
        "docOrder": eff_doc_order,
        "wirePlane": wire_plane,
    }
    if dehyphenate_linebreaks:
        # Additive optional key: omitted when False so legacy/default wire artifacts stay byte-identical.
        base_header["dehyphenateLinebreaks"] = True

    stats_ef = stats_pfd = stats_partial = stats_vb = stats_all1 = stats_total_blk = 0

    if wire_plane == "transposed_offline":
        doc_bytes, gap_bytes = encode_gap_byte_transposed(all_gaps)
        tfs_m1 = (remapped_tfs - np.uint32(1)) if nnz > 0 else np.empty(0, dtype=np.uint32)
        tf_u8, tf_over = _pack_u8_with_overflow(tfs_m1)
        sections["postings_doc"] = doc_bytes
        sections["postings_tf"] = tf_u8
        if tf_over.size > 0:
            sections["tf_overflow_u32"] = tf_over
        base_header["gapBytes"] = int(gap_bytes)
        raw_postings_bytes = len(doc_bytes) + int(tf_u8.nbytes) + int(tf_over.nbytes)
    else:
        term_doc_offsets = np.zeros(vocab_size + 1, dtype="<u8")
        term_tf_offsets = np.zeros(vocab_size + 1, dtype="<u8")
        term_blk_offsets = np.zeros(vocab_size + 1, dtype="<u4")
        doc_stream = bytearray()
        tf_stream = bytearray()
        blk_doc_rel_offs: list[int] = []
        blk_tf_rel_offs: list[int] = []
        blk_max_docs: list[int] = []
        blk_max_scores: list[float] = []
        all1_flags: list[int] = []

        for tid in range(vocab_size):
            s0, s1 = int(term_offsets_i64[tid]), int(term_offsets_i64[tid + 1])
            df = s1 - s0
            if df > 0:
                docs_t = remapped_docs[s0:s1]
                tfs_t = remapped_tfs[s0:s1]
                tfs_m1_t = (tfs_t - np.uint32(1)).astype(np.uint32, copy=False)
                enc_d, d_offs, m_docs, st = encode_tiered_doc_list(docs_t, block_size=block_size)
                enc_tf, tf_offs, flags = encode_tiered_tf_list(tfs_m1_t, block_size=block_size)
                doc_stream.extend(enc_d)
                tf_stream.extend(enc_tf)
                blk_doc_rel_offs.extend(d_offs)
                blk_tf_rel_offs.extend(tf_offs)
                blk_max_docs.extend(m_docs)
                all1_flags.extend(flags)
                stats_ef += st["ef128"]
                stats_pfd += st["optpfd128"]
                stats_partial += st["optpfd_partial"]
                stats_vb += st["vbyte"]
                stats_all1 += sum(flags)
                stats_total_blk += len(flags)

                # Exact block max BM25 score for lossless Block-Max / MaxScore skipping
                scores_t = _compute_bm25_posting_scores_f32(
                    float(idfs[tid]), tfs_t, docs_t, dl_norm, k1
                )
                for bs in range(0, df, block_size):
                    blk_max_scores.append(float(np.max(scores_t[bs : bs + block_size])))

            term_doc_offsets[tid + 1] = len(doc_stream)
            term_tf_offsets[tid + 1] = len(tf_stream)
            term_blk_offsets[tid + 1] = len(blk_max_docs)

        all1_bytes = pack_bit_flags(all1_flags)
        sections["term_doc_offsets_u64"] = term_doc_offsets
        sections["term_tf_offsets_u64"] = term_tf_offsets
        sections["term_block_offsets_u32"] = term_blk_offsets
        sections["block_doc_offsets_u32"] = np.asarray(blk_doc_rel_offs, dtype="<u4")
        sections["block_tf_offsets_u32"] = np.asarray(blk_tf_rel_offs, dtype="<u4")
        sections["block_max_doc_u32"] = np.asarray(blk_max_docs, dtype="<u4")
        sections["block_max_score_f32"] = np.asarray(blk_max_scores, dtype="<f4")
        sections["block_all_tf_eq_1_bits"] = all1_bytes
        sections["postings_doc"] = bytes(doc_stream)
        sections["postings_tf"] = bytes(tf_stream)
        raw_postings_bytes = len(doc_stream) + len(tf_stream) + len(all1_bytes)

    out_file = write_sectioned_container(out_path, FSBM_V2_MAGIC, base_header, sections)
    raw_file_bytes = out_file.stat().st_size
    return BM25WireBuildStats(
        num_docs=num_docs,
        vocab_size=vocab_size,
        nnz=nnz,
        wire_plane=wire_plane,
        doc_order=eff_doc_order,  # type: ignore[arg-type]
        raw_file_bytes=raw_file_bytes,
        raw_postings_bytes=raw_postings_bytes,
        raw_bits_per_posting=(8.0 * raw_postings_bytes / nnz) if nnz > 0 else 0.0,
        mean_log2_gap=mean_log2_gap,
        ef128_blocks=stats_ef,
        optpfd128_blocks=stats_pfd,
        optpfd_partial_blocks=stats_partial,
        vbyte_blocks=stats_vb,
        all_tf_eq_1_blocks=stats_all1,
        total_blocks=stats_total_blk,
    )


class FSBM2Index:
    """Reference reader & exact lossless scorer for `FSBM0002` (both `transposed_offline` and `tiered_range`)."""

    def __init__(
        self,
        *,
        header: dict[str, Any],
        term_df: np.ndarray,
        doclen_u32: np.ndarray,
        doc_id_perm: np.ndarray | None,
        vocab: list[str],
        term_to_id: dict[str, int],
        postings_doc: bytes | memoryview,
        postings_tf: bytes | memoryview,
        tf_overflow: np.ndarray | None = None,
        term_doc_offsets: np.ndarray | None = None,
        term_tf_offsets: np.ndarray | None = None,
        term_block_offsets: np.ndarray | None = None,
        block_doc_offsets: np.ndarray | None = None,
        block_tf_offsets: np.ndarray | None = None,
        block_max_doc: np.ndarray | None = None,
        block_max_score: np.ndarray | None = None,
        block_all_tf_eq_1_bits: bytes | memoryview | None = None,
        _mm: mmap_mod.mmap | None = None,
        _file: Any | None = None,
    ) -> None:
        self.header = header
        self.num_docs = int(header["numDocs"])
        self.vocab_size = int(header["vocabSize"])
        self.nnz = int(header["nnz"])
        self.k1 = float(header["k1"])
        self.b = float(header["b"])
        self.avgdl = float(header["avgdl"])
        self.lowercase = bool(header.get("lowercase", True))
        self.min_token_len = int(header.get("minTokenLen", 1))
        self.dehyphenate_linebreaks = bool(header.get("dehyphenateLinebreaks", False))
        self.block_size = int(header.get("blockSize", DEFAULT_BLOCK_SIZE))
        self.doc_order: str = str(header["docOrder"])
        self.wire_plane: str = str(header["wirePlane"])
        self.gap_bytes = int(header.get("gapBytes", 0))

        self.term_df = np.ascontiguousarray(term_df, dtype=np.uint32)
        self.term_offsets = np.zeros(self.vocab_size + 1, dtype=np.int64)
        if self.vocab_size > 0:
            np.cumsum(self.term_df, dtype=np.int64, out=self.term_offsets[1:])
        self.doclen_u32 = np.ascontiguousarray(doclen_u32, dtype=np.uint32)
        self.doc_id_perm = doc_id_perm
        self.vocab = vocab
        self._term_to_id = term_to_id

        self._postings_doc = postings_doc
        self._postings_tf = postings_tf
        self._tf_overflow = tf_overflow
        self._term_doc_offsets = term_doc_offsets
        self._term_tf_offsets = term_tf_offsets
        self._term_block_offsets = term_block_offsets
        self._block_doc_offsets = block_doc_offsets
        self._block_tf_offsets = block_tf_offsets
        self._block_max_doc = block_max_doc
        self._block_max_score = block_max_score
        self._block_all_tf_eq_1_bits = block_all_tf_eq_1_bits
        self._mm = _mm
        self._file = _file

        # Precompute exact Lucene BM25 IDF and per-internal-doc dl_norm
        dfs_f64 = self.term_df.astype(np.float64)
        self.idf = (
            np.log1p((float(self.num_docs) - dfs_f64 + 0.5) / (dfs_f64 + 0.5)).astype(np.float32)
            if self.vocab_size > 0 and self.num_docs > 0
            else np.empty(0, dtype=np.float32)
        )
        if self.avgdl > 0.0 and self.num_docs > 0:
            self._dl_norm = (
                np.float32(1.0 - self.b)
                + np.float32(self.b) * (self.doclen_u32.astype(np.float32) / np.float32(self.avgdl))
            ).astype(np.float32)
        else:
            self._dl_norm = np.ones(self.num_docs, dtype=np.float32)

        # Decode offline plane lazily (cached on first access)
        self._offline_gaps: np.ndarray | None = None
        self._offline_tfs: np.ndarray | None = None

    def close(self) -> None:
        """Close views, mapping and file; idempotent, and safe to retry after an interrupted close."""
        close_handles(self._postings_doc, self._postings_tf, self._block_all_tf_eq_1_bits, self._mm, self._file)
        self._postings_doc = self._postings_tf = self._block_all_tf_eq_1_bits = b""
        self._mm = self._file = None

    def __enter__(self) -> FSBM2Index:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def open(cls, path: str | Path, *, mmap: bool = True) -> FSBM2Index:
        """Open a saved `FSBM0002` container with strict header, section, and resource validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSBM_V2_MAGIC)
        if header.get("schemaVersion") != FSBM_V2_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FSBM0002 schemaVersion={header.get('schemaVersion')!r} in {in_path}"
            )
        wire_plane = header.get("wirePlane")
        if wire_plane not in ("transposed_offline", "tiered_range"):
            raise ValueError(f"Unsupported FSBM0002 wirePlane={wire_plane!r} in {in_path}")
        doc_order = header.get("docOrder")
        if doc_order not in ("identity", "rgp", "bp", "custom"):
            raise ValueError(f"Unsupported FSBM0002 docOrder={doc_order!r} in {in_path}")
        num_docs = require_header_nonneg_int(header, "numDocs")
        vocab_size = require_header_nonneg_int(header, "vocabSize")
        nnz = require_header_nonneg_int(header, "nnz")
        block_size = validate_block_size(header.get("blockSize", DEFAULT_BLOCK_SIZE))
        for fkey in ("k1", "b", "avgdl"):
            val = header.get(fkey)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Invalid FSBM0002 header field {fkey!r}={val!r} in {in_path}")
        deh_val = header.get("dehyphenateLinebreaks", False)
        if not isinstance(deh_val, bool):
            raise ValueError(
                f"Invalid FSBM0002 header field 'dehyphenateLinebreaks'={deh_val!r} in {in_path}"
            )

        secs = header["sections"]
        required_secs = ["term_df_u32", "doclen_u16", "vocab_offsets_u32", "vocab_utf8", "postings_doc", "postings_tf"]
        if wire_plane == "tiered_range":
            required_secs.extend(
                [
                    "term_doc_offsets_u64",
                    "term_tf_offsets_u64",
                    "term_block_offsets_u32",
                    "block_doc_offsets_u32",
                    "block_tf_offsets_u32",
                    "block_max_doc_u32",
                    "block_max_score_f32",
                    "block_all_tf_eq_1_bits",
                ]
            )
        for req_name in required_secs:
            if req_name not in secs:
                raise ValueError(f"Missing required FSBM0002 section {req_name!r} in {in_path}")

        mm: mmap_mod.mmap | None = None
        fp: Any | None = None
        fp_handle: Any | None = None
        raw_mv: memoryview | None = None
        held_views: list[memoryview] = []
        try:
            fp_handle, file_size = open_regular_file_nofollow(in_path)
            for sname, meta in secs.items():
                if int(meta["offset"]) + int(meta["nbytes"]) > file_size:
                    raise ValueError(f"Section {sname!r} exceeds file size in {in_path}")
            if mmap:
                fp = fp_handle
                mm = mmap_mod.mmap(fp.fileno(), 0, access=mmap_mod.ACCESS_READ)
                raw_mv = memoryview(mm)
                raw_buf: bytes | memoryview = raw_mv
            else:
                try:
                    raw_buf = fp_handle.read()
                finally:
                    fp_handle.close()

            def slice_sec(name: str) -> memoryview:
                if name not in secs:
                    raise ValueError(f"Missing FSBM0002 section {name!r} in {in_path}")
                m = secs[name]
                off, nb = int(m["offset"]), int(m["nbytes"])
                return memoryview(raw_buf)[off : off + nb]

            def arr_sec(name: str, dtype: Any, expected_count: int | None = None) -> np.ndarray:
                dt = np.dtype(dtype)
                mv = slice_sec(name)
                try:
                    if len(mv) % dt.itemsize != 0:
                        raise ValueError(
                            f"Section {name!r} byte length {len(mv)} not divisible by {dt.itemsize}"
                        )
                    arr = np.frombuffer(mv, dtype=dt).copy()
                finally:
                    mv.release()
                if expected_count is not None and arr.size != expected_count:
                    raise ValueError(
                        f"Section {name!r} length {arr.size} != expected {expected_count} in {in_path}"
                    )
                return arr

            term_df = arr_sec("term_df_u32", "<u4", expected_count=vocab_size)
            if int(np.sum(term_df, dtype=np.int64)) != nnz:
                raise ValueError(
                    f"FSBM0002 sum(term_df_u32)={int(np.sum(term_df, dtype=np.int64))} != header nnz={nnz}"
                )
            doclen_u16 = arr_sec("doclen_u16", "<u2", expected_count=num_docs)
            doclen_over = arr_sec("doclen_overflow_u32", "<u4") if "doclen_overflow_u32" in secs else None
            doclen_u32 = _unpack_u16_with_overflow(doclen_u16, doclen_over)
            doc_id_perm = (
                validate_doc_id_perm(arr_sec("doc_id_perm_u32", "<u4", expected_count=num_docs), num_docs)
                if "doc_id_perm_u32" in secs
                else None
            )
            vocab_offs = arr_sec("vocab_offsets_u32", "<u4", expected_count=vocab_size + 1)
            v_mv = slice_sec("vocab_utf8")
            try:
                if vocab_offs.size > 0 and (
                    int(vocab_offs[0]) != 0
                    or int(vocab_offs[-1]) > len(v_mv)
                    or bool(np.any(np.diff(vocab_offs.astype(np.int64)) < 0))
                ):
                    raise ValueError(f"Invalid vocab_offsets_u32 in {in_path}")
                vocab, t2i = _decode_vocab_table(vocab_offs, v_mv)
            finally:
                v_mv.release()

            p_doc_mv = slice_sec("postings_doc")
            held_views.append(p_doc_mv)
            p_tf_mv = slice_sec("postings_tf")
            held_views.append(p_tf_mv)
            tf_over = arr_sec("tf_overflow_u32", "<u4") if "tf_overflow_u32" in secs else None

            kw: dict[str, Any] = {}
            if wire_plane == "transposed_offline":
                gb = require_strict_int(header.get("gapBytes", 0), "gapBytes")
                if gb not in (1, 2, 3, 4):
                    raise ValueError(f"Invalid FSBM0002 gapBytes={gb} in {in_path}")
                if len(p_doc_mv) != nnz * gb:
                    raise ValueError(
                        f"FSBM0002 postings_doc length {len(p_doc_mv)} != nnz*gapBytes ({nnz * gb})"
                    )
                if len(p_tf_mv) != nnz:
                    raise ValueError(f"FSBM0002 postings_tf length {len(p_tf_mv)} != nnz ({nnz})")
            else:
                term_doc_offsets = arr_sec("term_doc_offsets_u64", "<u8", expected_count=vocab_size + 1)
                term_tf_offsets = arr_sec("term_tf_offsets_u64", "<u8", expected_count=vocab_size + 1)
                term_block_offsets = arr_sec("term_block_offsets_u32", "<u4", expected_count=vocab_size + 1)
                expected_blk_offs = np.zeros(vocab_size + 1, dtype=np.int64)
                if vocab_size > 0:
                    np.cumsum(
                        (term_df.astype(np.int64) + block_size - 1) // block_size,
                        out=expected_blk_offs[1:],
                    )
                if not np.array_equal(term_block_offsets.astype(np.int64), expected_blk_offs):
                    raise ValueError(
                        f"FSBM0002 term_block_offsets_u32 inconsistent with term_df in {in_path}"
                    )
                expected_blocks = int(expected_blk_offs[-1])
                if (
                    int(term_doc_offsets[0]) != 0
                    or int(term_tf_offsets[0]) != 0
                    or bool(np.any(term_doc_offsets[1:] < term_doc_offsets[:-1]))
                    or bool(np.any(term_tf_offsets[1:] < term_tf_offsets[:-1]))
                    or int(term_doc_offsets[-1]) > len(p_doc_mv)
                    or int(term_tf_offsets[-1]) > len(p_tf_mv)
                ):
                    raise ValueError(f"FSBM0002 invalid tiered term posting offsets in {in_path}")
                kw["term_doc_offsets"] = term_doc_offsets
                kw["term_tf_offsets"] = term_tf_offsets
                kw["term_block_offsets"] = term_block_offsets
                kw["block_doc_offsets"] = arr_sec("block_doc_offsets_u32", "<u4", expected_count=expected_blocks)
                kw["block_tf_offsets"] = arr_sec("block_tf_offsets_u32", "<u4", expected_count=expected_blocks)
                kw["block_max_doc"] = arr_sec("block_max_doc_u32", "<u4", expected_count=expected_blocks)
                kw["block_max_score"] = arr_sec("block_max_score_f32", "<f4", expected_count=expected_blocks)
                all1_mv = slice_sec("block_all_tf_eq_1_bits")
                held_views.append(all1_mv)
                if len(all1_mv) < (expected_blocks + 7) // 8:
                    raise ValueError(f"Truncated block_all_tf_eq_1_bits in {in_path}")
                if mmap:
                    kw["block_all_tf_eq_1_bits"] = all1_mv
                else:
                    kw["block_all_tf_eq_1_bits"] = bytes(all1_mv)
                    all1_mv.release()
                    held_views.remove(all1_mv)

            if mmap:
                p_doc: bytes | memoryview = p_doc_mv
                p_tf: bytes | memoryview = p_tf_mv
            else:
                p_doc = bytes(p_doc_mv)
                p_tf = bytes(p_tf_mv)
                p_doc_mv.release()
                p_tf_mv.release()
                held_views.clear()

            if raw_mv is not None:
                raw_mv.release()
                raw_mv = None

            return cls(
                header=header,
                term_df=term_df,
                doclen_u32=doclen_u32,
                doc_id_perm=doc_id_perm,
                vocab=vocab,
                term_to_id=t2i,
                postings_doc=p_doc,
                postings_tf=p_tf,
                tf_overflow=tf_over,
                _mm=mm,
                _file=fp,
                **kw,
            )
        except BaseException:
            close_handles(*held_views, raw_mv, mm, fp_handle)
            raise

    def _ensure_offline_decoded(self) -> tuple[np.ndarray, np.ndarray]:
        if self._offline_gaps is None or self._offline_tfs is None:
            self._offline_gaps = decode_gap_byte_transposed(
                self._postings_doc, self.nnz, self.gap_bytes
            )
            tf_u8 = np.frombuffer(self._postings_tf, dtype=np.uint8)
            tfs_m1 = _unpack_u8_with_overflow(tf_u8, self._tf_overflow)
            self._offline_tfs = (tfs_m1 + np.uint32(1)).astype(np.uint32, copy=False)
        return self._offline_gaps, self._offline_tfs

    def decode_term_postings(self, tid: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode `(internal_doc_ids, tfs)` for term `tid` (both wire planes supported)."""
        df = int(self.term_df[tid])
        if df == 0:
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)

        if self.wire_plane == "transposed_offline":
            gaps_all, tfs_all = self._ensure_offline_decoded()
            s0, s1 = int(self.term_offsets[tid]), int(self.term_offsets[tid + 1])
            return gaps_to_docs(gaps_all[s0:s1], base=0), tfs_all[s0:s1].copy()

        assert self._term_doc_offsets is not None
        assert self._term_tf_offsets is not None
        assert self._term_block_offsets is not None
        assert self._block_all_tf_eq_1_bits is not None

        d_start = int(self._term_doc_offsets[tid])
        docs, _ = decode_tiered_doc_list(
            self._postings_doc, df, offset=d_start, block_size=self.block_size
        )

        tf_pos = int(self._term_tf_offsets[tid])
        blk0 = int(self._term_block_offsets[tid])
        tfs = np.empty(df, dtype=np.uint32)
        bi = 0
        for s in range(0, df, self.block_size):
            m = min(self.block_size, df - s)
            all1 = unpack_bit_flag(self._block_all_tf_eq_1_bits, blk0 + bi)
            blk_tf, tf_pos = decode_tiered_tf_block(self._postings_tf, m, all1, tf_pos)
            tfs[s : s + m] = blk_tf
            bi += 1
        return docs, tfs

    def term_byte_ranges(self, tid: int) -> dict[str, tuple[int, int]]:
        """Return exact file byte ranges `(start, end)` for a single term in `tiered_range` mode."""
        if self.wire_plane != "tiered_range":
            raise ValueError("term_byte_ranges() requires wirePlane='tiered_range'")
        tid_i = require_strict_int(tid, "tid")
        if tid_i < 0 or tid_i >= self.vocab_size:
            raise IndexError(f"tid {tid_i} out of range [0, {self.vocab_size})")
        assert self._term_doc_offsets is not None and self._term_tf_offsets is not None
        secs = self.header["sections"]
        d_base = int(secs["postings_doc"]["offset"])
        t_base = int(secs["postings_tf"]["offset"])
        return {
            "postings_doc": (
                d_base + int(self._term_doc_offsets[tid_i]),
                d_base + int(self._term_doc_offsets[tid_i + 1]),
            ),
            "postings_tf": (
                t_base + int(self._term_tf_offsets[tid_i]),
                t_base + int(self._term_tf_offsets[tid_i + 1]),
            ),
        }

    def transcode_to_tiered_range(self, out_path: str | Path) -> BM25WireBuildStats:
        """Transcode an offline `transposed_offline` container into a `tiered_range` container."""
        if self.wire_plane != "transposed_offline":
            raise ValueError("transcode_to_tiered_range() expects a transposed_offline index")
        gaps_all, tfs_all = self._ensure_offline_decoded()
        flat_docs = np.empty(self.nnz, dtype=np.int32)
        for tid in range(self.vocab_size):
            s0, s1 = int(self.term_offsets[tid]), int(self.term_offsets[tid + 1])
            if s1 > s0:
                internal = gaps_to_docs(gaps_all[s0:s1], base=0)
                flat_docs[s0:s1] = (
                    self.doc_id_perm[internal].astype(np.int32)
                    if self.doc_id_perm is not None
                    else internal.astype(np.int32)
                )
        # Restore external doc_lengths for pack_bm25_wire_from_csr with identical perm
        if self.doc_id_perm is not None and self.num_docs > 0:
            ext_doclens = np.empty(self.num_docs, dtype=np.uint32)
            ext_doclens[self.doc_id_perm] = self.doclen_u32
        else:
            ext_doclens = self.doclen_u32
        return pack_bm25_wire_from_csr(
            vocab=self.vocab,
            term_offsets=self.term_offsets,
            posting_doc_ids=flat_docs,
            posting_tfs=tfs_all,
            doc_lengths=ext_doclens,
            out_path=out_path,
            wire_plane="tiered_range",
            doc_order=self.doc_order,  # type: ignore[arg-type]
            doc_id_perm=self.doc_id_perm,
            k1=self.k1,
            b=self.b,
            avgdl=self.avgdl,
            lowercase=self.lowercase,
            min_token_len=self.min_token_len,
            dehyphenate_linebreaks=self.dehyphenate_linebreaks,
            block_size=self.block_size,
        )

    def score_all_single(self, query: str) -> np.ndarray:
        """Compute exact lossless float32 BM25 scores `[num_docs]` in external docID order."""
        scores = np.zeros(self.num_docs, dtype=np.float32)
        if self.num_docs == 0 or self.vocab_size == 0:
            return scores
        toks = tokenize_lexical(
            query,
            lowercase=self.lowercase,
            min_token_len=self.min_token_len,
            dehyphenate_linebreaks=self.dehyphenate_linebreaks,
        )
        if not toks:
            return scores
        for term, q_tf in Counter(toks).items():
            tid = self._term_to_id.get(term)
            if tid is None:
                continue
            internal_docs, tfs = self.decode_term_postings(tid)
            if internal_docs.size == 0:
                continue
            vals = _compute_bm25_posting_scores_f32(
                float(self.idf[tid]), tfs, internal_docs, self._dl_norm, self.k1
            )
            ext_docs = self.doc_id_perm[internal_docs] if self.doc_id_perm is not None else internal_docs
            if q_tf == 1:
                scores[ext_docs] += vals
            else:
                scores[ext_docs] += np.float32(q_tf) * vals
        return scores

    def search(
        self,
        queries: str | Sequence[str],
        k: int = 10,
        *,
        positive_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search 1 query or a batch of queries with exact `BM25Index` tie-break semantics."""
        single = isinstance(queries, str)
        q_list = [queries] if single else list(queries)
        q_n = len(q_list)
        k_i = int(k)
        out_ids = np.full((q_n, k_i), -1, dtype=np.int32)
        out_scs = np.full((q_n, k_i), -1e30, dtype=np.float32)
        if q_n == 0 or self.num_docs == 0 or k_i <= 0:
            return (out_ids[0], out_scs[0]) if single else (out_ids, out_scs)

        all_ids = np.arange(self.num_docs, dtype=np.int32)
        for qi, q_str in enumerate(q_list):
            sc = self.score_all_single(q_str)
            if positive_only:
                mask = sc > np.float32(0.0)
                cand_ids = all_ids[mask]
                cand_sc = sc[mask]
            else:
                cand_ids = all_ids
                cand_sc = sc
            if cand_ids.size == 0:
                continue
            order = np.lexsort((cand_ids, -cand_sc))
            take = min(k_i, order.size)
            sel = order[:take]
            out_ids[qi, :take] = cand_ids[sel]
            out_scs[qi, :take] = cand_sc[sel]
        return (out_ids[0], out_scs[0]) if single else (out_ids, out_scs)


def open_bm25_wire(path: str | Path, *, mmap: bool = True) -> FSBM2Index:
    """Convenience loader for `FSBM0002`."""
    return FSBM2Index.open(path, mmap=mmap)


def pack_bm25_from_index(
    bm25_index: BM25Index,
    documents: Sequence[str],
    out_path: str | Path,
    *,
    wire_plane: WirePlane = "transposed_offline",
    doc_order: DocOrderMode = "rgp",
    doc_id_perm: np.ndarray | None = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rgp_passes: int = 4,
    seed: int = 2026,
) -> BM25WireBuildStats:
    """Pack a `FSBM0002` file matching an existing `BM25Index`'s exact parameters."""
    if bm25_index.doc_offsets is not None:
        raise ValueError("pack_bm25_from_index supports single-window document BM25Index only")
    if getattr(bm25_index, "_custom_tokenizer", None) is not None:
        raise ValueError(
            "pack_bm25_from_index does not support custom tokenizers (FSBM0002 uses standard lexical tokenization)"
        )
    return pack_bm25_wire(
        documents,
        out_path,
        wire_plane=wire_plane,
        doc_order=doc_order,
        doc_id_perm=doc_id_perm,
        k1=bm25_index.k1,
        b=bm25_index.b,
        lowercase=bm25_index.lowercase,
        min_token_len=bm25_index.min_token_len,
        stopwords=bm25_index.stopwords,
        dehyphenate_linebreaks=bm25_index.dehyphenate_linebreaks,
        block_size=block_size,
        rgp_passes=rgp_passes,
        seed=seed,
    )


__all__ = [
    "BM25WireBuildStats",
    "DEFAULT_BLOCK_SIZE",
    "FSBM2Index",
    "FSBM_V2_MAGIC",
    "FSBM_V2_SCHEMA_VERSION",
    "align64",
    "bp_reorder_docs",
    "compress_brotli_cli",
    "compress_zstd_cli",
    "decode_ef128_block",
    "decode_gap_byte_transposed",
    "decode_optpfd_block",
    "decode_tiered_doc_block",
    "decode_tiered_doc_list",
    "decode_tiered_tf_block",
    "decode_vbyte",
    "decompress_brotli_cli",
    "decompress_zstd_cli",
    "docs_to_gaps",
    "encode_ef128_block",
    "encode_gap_byte_transposed",
    "encode_optpfd_block",
    "encode_tiered_doc_list",
    "encode_tiered_tf_list",
    "encode_vbyte",
    "find_cli_binary",
    "gaps_to_docs",
    "open_bm25_wire",
    "open_regular_file_nofollow",
    "pack_bit_flags",
    "pack_bm25_from_index",
    "pack_bm25_wire",
    "pack_bm25_wire_from_csr",
    "read_sectioned_container_header",
    "require_header_nonneg_int",
    "require_strict_int",
    "resolve_doc_order_for_header",
    "rgp_reorder_docs",
    "unpack_bit_flag",
    "validate_block_size",
    "validate_doc_id_perm",
    "write_sectioned_container",
]
