"""Compressed learned-sparse (`FSSP0002`), implicit-merge binary BPE (`FSBPE001`), and SAFE-QE `SPARSEUP-Doc`/`LUT-max`.

Strictly NumPy + Python stdlib only (zero `mlx`, `torch`, `tokenizers`, `safetensors`,
`fast_shared`, `zstandard`, or `brotli` hard imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import mmap as mmap_mod
from pathlib import Path
import re
import struct
from typing import Any, Literal
import unicodedata

import numpy as np

from .bm25_wire import (
    DEFAULT_BLOCK_SIZE,
    decode_gap_byte_transposed,
    decode_tiered_doc_block,
    decode_tiered_doc_list,
    decode_vbyte,
    docs_to_gaps,
    encode_gap_byte_transposed,
    encode_tiered_doc_list,
    encode_vbyte,
    gaps_to_docs,
    open_regular_file_nofollow,
    read_sectioned_container_header,
    require_header_nonneg_int,
    require_strict_int,
    resolve_doc_order_for_header,
    rgp_reorder_docs,
    validate_block_size,
    validate_doc_id_perm,
    write_sectioned_container,
)
from .codecs.adaptive_rescore import close_handles
from .sparse import SparseInvertedIndex, _canonicalize_terms

FSSP_V2_MAGIC: bytes = b"FSSP0002"
FSSP_V2_SCHEMA_VERSION: str = "2"
FSBPE_V1_MAGIC: bytes = b"FSBPE001"
FSBPE_V1_SCHEMA_VERSION: str = "1"
FSLUT_V1_MAGIC: bytes = b"FSLUT001"
FSLUT_V1_SCHEMA_VERSION: str = "1"

SparseV2WirePlane = Literal["transposed_offline", "tiered_range"]
SparseV2DocOrder = Literal["identity", "rgp", "eg2_rec_bisect", "custom"]


# ---------------------------------------------------------------------------
# Packed u4 nibble helpers (even index -> low nibble, odd index -> high nibble)
# ---------------------------------------------------------------------------


def pack_u4_nibbles(vals: np.ndarray) -> bytes:
    """Pack `uint8` values in `0..15` at 2 nibbles/byte (low nibble = even, high nibble = odd)."""
    arr = np.asarray(vals, dtype=np.uint8)
    n = int(arr.size)
    if n == 0:
        return b""
    out = np.empty((n + 1) // 2, dtype=np.uint8)
    even = arr[0::2] & np.uint8(0x0F)
    if (n & 1) == 0:
        out[:] = even | ((arr[1::2] & np.uint8(0x0F)) << np.uint8(4))
    else:
        out[:-1] = even[:-1] | ((arr[1::2] & np.uint8(0x0F)) << np.uint8(4))
        out[-1] = even[-1]
    return out.tobytes()


def unpack_u4_nibbles(buf: bytes | memoryview, count: int, offset: int = 0) -> np.ndarray:
    """Unpack `count` 4-bit unsigned impacts from `offset` (byte-aligned slice)."""
    if count <= 0:
        return np.empty(0, dtype=np.uint8)
    n_bytes = (count + 1) // 2
    end = offset + n_bytes
    if end > len(buf):
        raise ValueError(f"Truncated packed u4 slice: need {end} B, have {len(buf)} B")
    raw = np.frombuffer(buf[offset:end], dtype=np.uint8)
    out = np.empty(count, dtype=np.uint8)
    out[0::2] = raw & np.uint8(0x0F)
    if count > 1:
        out[1::2] = (raw[: count // 2] >> np.uint8(4)) & np.uint8(0x0F)
    return out


def unpack_u4_nibble_slice(buf: bytes | memoryview, start_idx: int, count: int) -> np.ndarray:
    """Unpack `count` 4-bit values starting at element index `start_idx` (even or odd)."""
    if count <= 0:
        return np.empty(0, dtype=np.uint8)
    byte_start = start_idx >> 1
    byte_end = (start_idx + count + 1) >> 1
    if byte_end > len(buf):
        raise ValueError(f"Truncated packed u4 stream: need {byte_end} B, have {len(buf)} B")
    raw = np.frombuffer(buf[byte_start:byte_end], dtype=np.uint8)
    expanded = np.empty(raw.size * 2, dtype=np.uint8)
    expanded[0::2] = raw & np.uint8(0x0F)
    expanded[1::2] = raw >> np.uint8(4)
    lead = start_idx & 1
    return expanded[lead : lead + count].copy()


# ---------------------------------------------------------------------------
# FSSP0002 Compressed Learned-Sparse Format
# ---------------------------------------------------------------------------


@dataclass
class SparseV2BuildStats:
    """Diagnostics returned by `pack_sparse_v2` / `pack_sparse_v2_from_index`."""

    num_docs: int
    vocab_size: int
    nnz_before_prune: int
    nnz: int
    empty_doc_count: int
    w_min: float
    doc_order: SparseV2DocOrder
    wire_plane: SparseV2WirePlane
    raw_file_bytes: int
    raw_postings_bytes: int
    raw_bits_per_posting: float
    mean_log2_gap: float
    ef128_blocks: int = 0
    optpfd128_blocks: int = 0
    optpfd_partial_blocks: int = 0
    vbyte_blocks: int = 0
    total_blocks: int = 0


def pack_sparse_v2_from_index(
    index: SparseInvertedIndex,
    out_path: str | Path,
    *,
    w_min: float = 1.0,
    doc_order: SparseV2DocOrder = "rgp",
    doc_id_perm: np.ndarray | None = None,
    wire_plane: SparseV2WirePlane = "transposed_offline",
    block_size: int = DEFAULT_BLOCK_SIZE,
    rgp_passes: int = 4,
    seed: int = 2026,
) -> SparseV2BuildStats:
    """Compress a `SparseInvertedIndex` (`FSSP0001`) into `FSSP0002` (`w >= w_min`, `u4_pt`, RGP).

    Explicitly preserves ALL `num_docs` external docIDs — including documents whose postings
    all fall below `w_min` (0-posting empty-doc sentinel) — without corrupting gap decoding.
    """
    if wire_plane not in ("transposed_offline", "tiered_range"):
        raise ValueError(f"Unsupported wire_plane={wire_plane!r}")
    if doc_order not in ("identity", "rgp", "eg2_rec_bisect", "custom"):
        raise ValueError(f"Unsupported doc_order={doc_order!r}")
    if isinstance(w_min, bool) or not math.isfinite(w_min) or w_min < 0.0:
        raise ValueError(f"w_min must be finite and >= 0, got {w_min!r}")
    bs = validate_block_size(block_size)

    num_docs = int(index.num_docs)
    vocab_size = int(index.vocab_size)
    nnz_before = int(index.nnz)
    offsets_in = index.term_offsets
    docs_in = index.posting_doc_ids
    wts_in = index.posting_weights

    # 1. Prune weights < w_min cleanly in vectorized NumPy
    keep_mask = wts_in >= np.float32(w_min) if nnz_before > 0 else np.empty(0, dtype=np.bool_)
    pruned_docs = docs_in[keep_mask]
    pruned_wts = wts_in[keep_mask]
    nnz = int(pruned_docs.size)

    # Compute pruned term_offsets in O(V + nnz_before) via prefix sum on keep_mask
    pruned_offsets = np.zeros(vocab_size + 1, dtype=np.int64)
    if nnz_before > 0 and vocab_size > 0:
        keep_cs = np.zeros(nnz_before + 1, dtype=np.int64)
        np.cumsum(keep_mask, dtype=np.int64, out=keep_cs[1:])
        pruned_offsets[:] = keep_cs[offsets_in]
    term_df = np.diff(pruned_offsets).astype(np.uint32)

    # Count 0-posting empty docs after pruning (for explicit sentinel tracking)
    if num_docs > 0:
        doc_has_posting = np.zeros(num_docs, dtype=np.bool_)
        if nnz > 0:
            doc_has_posting[pruned_docs] = True
        empty_doc_count = int(num_docs - np.count_nonzero(doc_has_posting))
    else:
        empty_doc_count = 0

    # 2. DocID permutation `perm[internal_id] = external_id` (bijection over ALL 0..num_docs-1!)
    if doc_id_perm is not None:
        perm = validate_doc_id_perm(doc_id_perm, num_docs)
    elif doc_order == "rgp":
        perm = rgp_reorder_docs(
            pruned_offsets, pruned_docs, num_docs, max_passes=rgp_passes, seed=seed
        )
    elif doc_order in ("eg2_rec_bisect", "custom"):
        raise ValueError(f"doc_order={doc_order!r} requires an explicit doc_id_perm array")
    else:
        perm = np.arange(num_docs, dtype=np.uint32)

    eff_doc_order: Any = resolve_doc_order_for_header(
        doc_order, perm if doc_id_perm is not None else None, num_docs
    )

    inv_perm = np.empty(num_docs, dtype=np.uint32)
    if num_docs > 0:
        inv_perm[perm] = np.arange(num_docs, dtype=np.uint32)

    # 3. Per-term u4_pt quantization (`1..15`), docID remapping, sorting, and Block-Max metadata
    term_scales_f16 = np.zeros(vocab_size, dtype="<f2")
    remapped_docs = np.empty(nnz, dtype=np.uint32)
    remapped_q4 = np.empty(nnz, dtype=np.uint8)
    all_gaps = np.empty(nnz, dtype=np.uint32)

    term_blk_offsets = np.zeros(vocab_size + 1, dtype="<u4")
    block_max_u8_list: list[int] = []
    block_max_doc_list: list[int] = []

    for tid in range(vocab_size):
        s0, s1 = int(pruned_offsets[tid]), int(pruned_offsets[tid + 1])
        df = s1 - s0
        if df == 0:
            term_blk_offsets[tid + 1] = len(block_max_u8_list)
            continue
        nd = inv_perm[pruned_docs[s0:s1]]
        w_t = pruned_wts[s0:s1]
        if df > 1:
            order = np.argsort(nd, kind="stable")
            nd = nd[order]
            w_t = w_t[order]

        max_w = float(np.max(w_t))
        if max_w > 0.0:
            scale_f16 = np.float16(max_w / 15.0)
            if float(scale_f16) == 0.0:
                scale_f16 = np.float16(np.finfo(np.float16).tiny)
            term_scales_f16[tid] = scale_f16
            inv_scale = 1.0 / float(scale_f16)
            q4 = np.clip(np.rint(w_t.astype(np.float64) * inv_scale), 1.0, 15.0).astype(np.uint8)
        else:
            term_scales_f16[tid] = np.float16(0.0)
            q4 = np.ones(df, dtype=np.uint8)

        remapped_docs[s0:s1] = nd
        remapped_q4[s0:s1] = q4
        all_gaps[s0:s1] = docs_to_gaps(nd)

        for bs0 in range(0, df, bs):
            bs1 = min(df, bs0 + bs)
            block_max_u8_list.append(int(np.max(q4[bs0:bs1])))
            block_max_doc_list.append(int(nd[bs1 - 1]))
        term_blk_offsets[tid + 1] = len(block_max_u8_list)

    mean_log2_gap = (
        float(np.mean(np.log2(all_gaps.astype(np.float64) + 1.0))) if nnz > 0 else 0.0
    )

    sections: dict[str, bytes | np.ndarray] = {
        "term_scales_f16": term_scales_f16,
        "term_df_u32": term_df.astype("<u4", copy=False),
        "term_block_offsets_u32": term_blk_offsets,
        "block_max_u8": np.asarray(block_max_u8_list, dtype=np.uint8),
        "block_max_doc_u32": np.asarray(block_max_doc_list, dtype="<u4"),
    }
    if eff_doc_order != "identity" or doc_id_perm is not None:
        sections["doc_id_perm_u32"] = perm.astype("<u4", copy=False)

    base_header: dict[str, Any] = {
        "schemaVersion": FSSP_V2_SCHEMA_VERSION,
        "numDocs": num_docs,
        "vocabSize": vocab_size,
        "nnz": nnz,
        "wMin": float(w_min),
        "quantMode": "u4_pt",
        "blockSize": bs,
        "docOrder": eff_doc_order,
        "wirePlane": wire_plane,
        "emptyDocCount": empty_doc_count,
    }

    stats_ef = stats_pfd = stats_partial = stats_vb = 0
    if wire_plane == "transposed_offline":
        doc_bytes, gap_bytes = encode_gap_byte_transposed(all_gaps)
        val_bytes = pack_u4_nibbles(remapped_q4)
        sections["postings_doc"] = doc_bytes
        sections["postings_val"] = val_bytes
        base_header["gapBytes"] = int(gap_bytes)
        raw_postings_bytes = len(doc_bytes) + len(val_bytes)
    else:
        term_doc_offsets = np.zeros(vocab_size + 1, dtype="<u8")
        term_val_offsets = np.zeros(vocab_size + 1, dtype="<u8")
        doc_stream = bytearray()
        val_stream = bytearray()
        blk_doc_rel_offs: list[int] = []

        for tid in range(vocab_size):
            s0, s1 = int(pruned_offsets[tid]), int(pruned_offsets[tid + 1])
            df = s1 - s0
            if df > 0:
                enc_d, d_offs, _, st = encode_tiered_doc_list(
                    remapped_docs[s0:s1], block_size=bs
                )
                doc_stream.extend(enc_d)
                blk_doc_rel_offs.extend(d_offs)
                # Per-term byte-aligned u4 nibble packing so single-term Range GETs need no bit shift!
                val_stream.extend(pack_u4_nibbles(remapped_q4[s0:s1]))
                stats_ef += st["ef128"]
                stats_pfd += st["optpfd128"]
                stats_partial += st["optpfd_partial"]
                stats_vb += st["vbyte"]
            term_doc_offsets[tid + 1] = len(doc_stream)
            term_val_offsets[tid + 1] = len(val_stream)

        sections["term_doc_offsets_u64"] = term_doc_offsets
        sections["term_val_offsets_u64"] = term_val_offsets
        sections["block_doc_offsets_u32"] = np.asarray(blk_doc_rel_offs, dtype="<u4")
        sections["postings_doc"] = bytes(doc_stream)
        sections["postings_val"] = bytes(val_stream)
        raw_postings_bytes = len(doc_stream) + len(val_stream)

    out_file = write_sectioned_container(out_path, FSSP_V2_MAGIC, base_header, sections)
    raw_file_bytes = out_file.stat().st_size
    return SparseV2BuildStats(
        num_docs=num_docs,
        vocab_size=vocab_size,
        nnz_before_prune=nnz_before,
        nnz=nnz,
        empty_doc_count=empty_doc_count,
        w_min=float(w_min),
        doc_order=eff_doc_order,
        wire_plane=wire_plane,
        raw_file_bytes=raw_file_bytes,
        raw_postings_bytes=raw_postings_bytes,
        raw_bits_per_posting=(8.0 * raw_postings_bytes / nnz) if nnz > 0 else 0.0,
        mean_log2_gap=mean_log2_gap,
        ef128_blocks=stats_ef,
        optpfd128_blocks=stats_pfd,
        optpfd_partial_blocks=stats_partial,
        vbyte_blocks=stats_vb,
        total_blocks=len(block_max_u8_list),
    )


def pack_sparse_v2(
    doc_terms: Sequence[Sequence[tuple[int, float]] | Mapping[int, float]],
    out_path: str | Path,
    *,
    vocab_size: int | None = None,
    max_terms_per_doc: int | None = 256,
    w_min: float = 1.0,
    doc_order: SparseV2DocOrder = "rgp",
    doc_id_perm: np.ndarray | None = None,
    wire_plane: SparseV2WirePlane = "transposed_offline",
    block_size: int = DEFAULT_BLOCK_SIZE,
    rgp_passes: int = 4,
    seed: int = 2026,
) -> SparseV2BuildStats:
    """Build and pack a `FSSP0002` compressed learned-sparse index from per-doc `(tid, weight)` rows."""
    idx_v1 = SparseInvertedIndex.build(
        doc_terms, vocab_size=vocab_size, max_terms_per_doc=max_terms_per_doc
    )
    return pack_sparse_v2_from_index(
        idx_v1,
        out_path,
        w_min=w_min,
        doc_order=doc_order,
        doc_id_perm=doc_id_perm,
        wire_plane=wire_plane,
        block_size=block_size,
        rgp_passes=rgp_passes,
        seed=seed,
    )


class SparseIndexV2:
    """Reference reader and scorer for `FSSP0002` (`transposed_offline` and `tiered_range`).

    Duck-type compatible with `SparseInvertedIndex` (`num_docs`, `vocab_size`, `nnz`,
    `score`, `score_batch`), plus `abc`/Block-Max TAAT skipping via `block_max_u8`.
    """

    def __init__(
        self,
        *,
        header: dict[str, Any],
        term_scales_f16: np.ndarray,
        term_df: np.ndarray,
        term_block_offsets: np.ndarray,
        block_max_u8: np.ndarray,
        block_max_doc: np.ndarray,
        doc_id_perm: np.ndarray | None,
        postings_doc: bytes | memoryview,
        postings_val: bytes | memoryview,
        term_doc_offsets: np.ndarray | None = None,
        term_val_offsets: np.ndarray | None = None,
        block_doc_offsets: np.ndarray | None = None,
        _mm: mmap_mod.mmap | None = None,
        _file: Any | None = None,
    ) -> None:
        self.header = header
        self.num_docs = int(header["numDocs"])
        self.vocab_size = int(header["vocabSize"])
        self.nnz = int(header["nnz"])
        self.w_min = float(header["wMin"])
        self.quant_mode = str(header["quantMode"])
        self.block_size = int(header.get("blockSize", DEFAULT_BLOCK_SIZE))
        self.doc_order = str(header["docOrder"])
        self.wire_plane = str(header["wirePlane"])
        self.gap_bytes = int(header.get("gapBytes", 0))
        self.empty_doc_count = int(header.get("emptyDocCount", 0))

        self.term_scales_f16 = np.ascontiguousarray(term_scales_f16, dtype=np.float16)
        self.term_scales_f32 = self.term_scales_f16.astype(np.float32)
        self.term_df = np.ascontiguousarray(term_df, dtype=np.uint32)
        self.term_offsets = np.zeros(self.vocab_size + 1, dtype=np.int64)
        if self.vocab_size > 0:
            np.cumsum(self.term_df, dtype=np.int64, out=self.term_offsets[1:])
        self.term_block_offsets = np.ascontiguousarray(term_block_offsets, dtype=np.uint32)
        self.block_max_u8 = np.ascontiguousarray(block_max_u8, dtype=np.uint8)
        self.block_max_doc = np.ascontiguousarray(block_max_doc, dtype=np.uint32)
        self.doc_id_perm = doc_id_perm

        self._postings_doc = postings_doc
        self._postings_val = postings_val
        self._term_doc_offsets = term_doc_offsets
        self._term_val_offsets = term_val_offsets
        self._block_doc_offsets = block_doc_offsets
        self._mm = _mm
        self._file = _file
        self._offline_gaps: np.ndarray | None = None

    @property
    def index_bytes(self) -> int:
        base = (
            int(self.term_scales_f16.nbytes)
            + int(self.term_df.nbytes)
            + int(self.term_block_offsets.nbytes)
            + int(self.block_max_u8.nbytes)
            + int(self.block_max_doc.nbytes)
            + len(self._postings_doc)
            + len(self._postings_val)
        )
        if self.doc_id_perm is not None:
            base += int(self.doc_id_perm.nbytes)
        if self._term_doc_offsets is not None:
            base += int(self._term_doc_offsets.nbytes)
        if self._term_val_offsets is not None:
            base += int(self._term_val_offsets.nbytes)
        if self._block_doc_offsets is not None:
            base += int(self._block_doc_offsets.nbytes)
        return base

    def close(self) -> None:
        """Close views, mapping and file; idempotent, and safe to retry after an interrupted close."""
        close_handles(self._postings_doc, self._postings_val, self._mm, self._file)
        self._postings_doc = self._postings_val = b""
        self._mm = self._file = None

    def __enter__(self) -> SparseIndexV2:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def open(cls, path: str | Path, *, mmap: bool = True) -> SparseIndexV2:
        """Open a `FSSP0002` compressed learned-sparse container with strict validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSSP_V2_MAGIC)
        if header.get("schemaVersion") != FSSP_V2_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FSSP0002 schemaVersion={header.get('schemaVersion')!r} in {in_path}"
            )
        wire_plane = header.get("wirePlane")
        if wire_plane not in ("transposed_offline", "tiered_range"):
            raise ValueError(f"Unsupported FSSP0002 wirePlane={wire_plane!r} in {in_path}")
        doc_order = header.get("docOrder")
        if doc_order not in ("identity", "rgp", "eg2_rec_bisect", "custom"):
            raise ValueError(f"Unsupported FSSP0002 docOrder={doc_order!r} in {in_path}")
        quant_mode = header.get("quantMode")
        if quant_mode != "u4_pt":
            raise ValueError(f"Unsupported FSSP0002 quantMode={quant_mode!r} in {in_path}")
        num_docs = require_header_nonneg_int(header, "numDocs")
        vocab_size = require_header_nonneg_int(header, "vocabSize")
        nnz = require_header_nonneg_int(header, "nnz")
        block_size = validate_block_size(header.get("blockSize", DEFAULT_BLOCK_SIZE))
        w_min_raw = header.get("wMin")
        if (
            isinstance(w_min_raw, bool)
            or not isinstance(w_min_raw, (int, float))
            or not math.isfinite(float(w_min_raw))
            or float(w_min_raw) < 0.0
        ):
            raise ValueError(f"Invalid FSSP0002 header field 'wMin'={w_min_raw!r} in {in_path}")
        if "emptyDocCount" in header:
            empty_doc_count = require_header_nonneg_int(header, "emptyDocCount")
            if empty_doc_count > num_docs:
                raise ValueError(
                    f"FSSP0002 emptyDocCount={empty_doc_count} > numDocs={num_docs} in {in_path}"
                )

        secs = header["sections"]
        required_secs = [
            "term_scales_f16",
            "term_df_u32",
            "term_block_offsets_u32",
            "block_max_u8",
            "block_max_doc_u32",
            "postings_doc",
            "postings_val",
        ]
        if wire_plane == "tiered_range":
            required_secs.extend(
                ["term_doc_offsets_u64", "term_val_offsets_u64", "block_doc_offsets_u32"]
            )
        for req_name in required_secs:
            if req_name not in secs:
                raise ValueError(f"Missing required FSSP0002 section {req_name!r} in {in_path}")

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
                    raise ValueError(f"Missing FSSP0002 section {name!r} in {in_path}")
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

            term_scales_f16 = arr_sec("term_scales_f16", "<f2", expected_count=vocab_size)
            term_df = arr_sec("term_df_u32", "<u4", expected_count=vocab_size)
            if int(np.sum(term_df, dtype=np.int64)) != nnz:
                raise ValueError(
                    f"FSSP0002 sum(term_df_u32)={int(np.sum(term_df, dtype=np.int64))} != header nnz={nnz}"
                )
            term_block_offsets = arr_sec(
                "term_block_offsets_u32", "<u4", expected_count=vocab_size + 1
            )
            expected_blk_offs = np.zeros(vocab_size + 1, dtype=np.int64)
            if vocab_size > 0:
                np.cumsum(
                    (term_df.astype(np.int64) + block_size - 1) // block_size,
                    out=expected_blk_offs[1:],
                )
            if not np.array_equal(term_block_offsets.astype(np.int64), expected_blk_offs):
                raise ValueError(f"FSSP0002 term_block_offsets_u32 inconsistent with term_df in {in_path}")
            expected_blocks = int(expected_blk_offs[-1])
            block_max_u8 = arr_sec("block_max_u8", np.uint8, expected_count=expected_blocks)
            block_max_doc = arr_sec("block_max_doc_u32", "<u4", expected_count=expected_blocks)
            doc_id_perm = (
                validate_doc_id_perm(
                    arr_sec("doc_id_perm_u32", "<u4", expected_count=num_docs), num_docs
                )
                if "doc_id_perm_u32" in secs
                else None
            )

            p_doc_mv = slice_sec("postings_doc")
            held_views.append(p_doc_mv)
            p_val_mv = slice_sec("postings_val")
            held_views.append(p_val_mv)

            kw: dict[str, Any] = {}
            if wire_plane == "transposed_offline":
                gb = require_strict_int(header.get("gapBytes", 0), "gapBytes")
                if gb not in (1, 2, 3, 4):
                    raise ValueError(f"Invalid FSSP0002 gapBytes={gb} in {in_path}")
                if len(p_doc_mv) != nnz * gb:
                    raise ValueError(
                        f"FSSP0002 postings_doc length {len(p_doc_mv)} != nnz*gapBytes ({nnz * gb})"
                    )
                expected_val_bytes = (nnz + 1) // 2
                if len(p_val_mv) != expected_val_bytes:
                    raise ValueError(
                        f"FSSP0002 postings_val length {len(p_val_mv)} != (nnz+1)//2 ({expected_val_bytes})"
                    )
            else:
                term_doc_offsets = arr_sec("term_doc_offsets_u64", "<u8", expected_count=vocab_size + 1)
                term_val_offsets = arr_sec("term_val_offsets_u64", "<u8", expected_count=vocab_size + 1)
                if (
                    int(term_doc_offsets[0]) != 0
                    or int(term_val_offsets[0]) != 0
                    or bool(np.any(term_doc_offsets[1:] < term_doc_offsets[:-1]))
                    or bool(np.any(term_val_offsets[1:] < term_val_offsets[:-1]))
                    or int(term_doc_offsets[-1]) > len(p_doc_mv)
                    or int(term_val_offsets[-1]) > len(p_val_mv)
                ):
                    raise ValueError(f"FSSP0002 invalid tiered term offsets in {in_path}")
                kw["term_doc_offsets"] = term_doc_offsets
                kw["term_val_offsets"] = term_val_offsets
                kw["block_doc_offsets"] = arr_sec(
                    "block_doc_offsets_u32", "<u4", expected_count=expected_blocks
                )

            if mmap:
                p_doc: bytes | memoryview = p_doc_mv
                p_val: bytes | memoryview = p_val_mv
            else:
                p_doc = bytes(p_doc_mv)
                p_val = bytes(p_val_mv)
                p_doc_mv.release()
                p_val_mv.release()
                held_views.clear()

            if raw_mv is not None:
                raw_mv.release()
                raw_mv = None

            return cls(
                header=header,
                term_scales_f16=term_scales_f16,
                term_df=term_df,
                term_block_offsets=term_block_offsets,
                block_max_u8=block_max_u8,
                block_max_doc=block_max_doc,
                doc_id_perm=doc_id_perm,
                postings_doc=p_doc,
                postings_val=p_val,
                _mm=mm,
                _file=fp,
                **kw,
            )
        except BaseException:
            close_handles(*held_views, raw_mv, mm, fp_handle)
            raise

    def _ensure_offline_gaps(self) -> np.ndarray:
        if self._offline_gaps is None:
            self._offline_gaps = decode_gap_byte_transposed(
                self._postings_doc, self.nnz, self.gap_bytes
            )
        return self._offline_gaps

    def decode_term_postings(self, tid: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode `(internal_doc_ids [uint32], q4_impacts [uint8])` for term `tid`."""
        tid_i = require_strict_int(tid, "tid")
        if tid_i < 0 or tid_i >= self.vocab_size:
            raise IndexError(f"tid {tid_i} out of range [0, {self.vocab_size})")
        df = int(self.term_df[tid_i])
        if df == 0:
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint8)
        if self.wire_plane == "transposed_offline":
            gaps_all = self._ensure_offline_gaps()
            s0, s1 = int(self.term_offsets[tid_i]), int(self.term_offsets[tid_i + 1])
            docs = gaps_to_docs(gaps_all[s0:s1], base=0)
            q4 = unpack_u4_nibble_slice(self._postings_val, s0, df)
            return docs, q4

        assert self._term_doc_offsets is not None and self._term_val_offsets is not None
        d_start = int(self._term_doc_offsets[tid_i])
        v_start = int(self._term_val_offsets[tid_i])
        docs, _ = decode_tiered_doc_list(
            self._postings_doc, df, offset=d_start, block_size=self.block_size
        )
        q4 = unpack_u4_nibbles(self._postings_val, df, offset=v_start)
        return docs, q4

    def decode_term_block(self, tid: int, block_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode a single `B=128` block (`internal_doc_ids`, `q4_impacts`) for Range / `abc` skipping."""
        tid_i = require_strict_int(tid, "tid")
        if tid_i < 0 or tid_i >= self.vocab_size:
            raise IndexError(f"tid {tid_i} out of range [0, {self.vocab_size})")
        df = int(self.term_df[tid_i])
        b0 = int(self.term_block_offsets[tid_i])
        b1 = int(self.term_block_offsets[tid_i + 1])
        n_blks = b1 - b0
        if block_idx < 0 or block_idx >= n_blks:
            raise IndexError(f"block_idx {block_idx} out of range [0, {n_blks}) for term {tid_i}")
        start_el = block_idx * self.block_size
        count = min(self.block_size, df - start_el)
        if self.wire_plane == "transposed_offline":
            docs, q4 = self.decode_term_postings(tid_i)
            return docs[start_el : start_el + count], q4[start_el : start_el + count]

        assert self._term_doc_offsets is not None
        assert self._term_val_offsets is not None
        assert self._block_doc_offsets is not None
        d_off = int(self._term_doc_offsets[tid_i]) + int(self._block_doc_offsets[b0 + block_idx])
        base = 0 if block_idx == 0 else int(self.block_max_doc[b0 + block_idx - 1]) + 1
        docs, _ = decode_tiered_doc_block(
            self._postings_doc, count, base, offset=d_off, block_size=self.block_size
        )
        # Since block_size=128 is even, start_el is ALWAYS even -> byte-aligned in term's u4 slice!
        v_off = int(self._term_val_offsets[tid_i]) + (start_el >> 1)
        q4 = unpack_u4_nibbles(self._postings_val, count, offset=v_off)
        return docs, q4

    def term_byte_ranges(self, tid: int) -> dict[str, tuple[int, int]]:
        """Return exact file byte ranges `(start, end)` for a single term in `tiered_range` mode."""
        if self.wire_plane != "tiered_range":
            raise ValueError("term_byte_ranges() requires wirePlane='tiered_range'")
        tid_i = require_strict_int(tid, "tid")
        if tid_i < 0 or tid_i >= self.vocab_size:
            raise IndexError(f"tid {tid_i} out of range [0, {self.vocab_size})")
        assert self._term_doc_offsets is not None and self._term_val_offsets is not None
        secs = self.header["sections"]
        d_base = int(secs["postings_doc"]["offset"])
        v_base = int(secs["postings_val"]["offset"])
        return {
            "postings_doc": (
                d_base + int(self._term_doc_offsets[tid_i]),
                d_base + int(self._term_doc_offsets[tid_i + 1]),
            ),
            "postings_val": (
                v_base + int(self._term_val_offsets[tid_i]),
                v_base + int(self._term_val_offsets[tid_i + 1]),
            ),
        }

    def to_sparse_v1(self) -> SparseInvertedIndex:
        """Materialize a dequantized `SparseInvertedIndex` in external docID order (for inspection/tests)."""
        offsets = np.zeros(self.vocab_size + 1, dtype=np.int64)
        np.cumsum(self.term_df, dtype=np.int64, out=offsets[1:])
        nnz = int(offsets[-1])
        out_docs = np.empty(nnz, dtype=np.int32)
        out_wts = np.empty(nnz, dtype=np.float32)
        for tid in range(self.vocab_size):
            s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
            if s1 <= s0:
                continue
            internal_docs, q4 = self.decode_term_postings(tid)
            ext_docs = (
                self.doc_id_perm[internal_docs].astype(np.int32)
                if self.doc_id_perm is not None
                else internal_docs.astype(np.int32)
            )
            wts = q4.astype(np.float32) * self.term_scales_f32[tid]
            if s1 - s0 > 1:
                order = np.argsort(ext_docs, kind="stable")
                ext_docs = ext_docs[order]
                wts = wts[order]
            out_docs[s0:s1] = ext_docs
            out_wts[s0:s1] = wts
        return SparseInvertedIndex(
            term_offsets=offsets,
            posting_doc_ids=out_docs,
            posting_weights=out_wts,
            num_docs=self.num_docs,
            vocab_size=self.vocab_size,
        )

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
        block_max_budget_frac: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score a single sparse query using `u4_pt` impacts (+ optional `abc` Block-Max budget)."""
        _ = (max_threads, backend)
        top_k_i = int(top_k)
        if top_k_i <= 0 or self.num_docs == 0 or self.vocab_size == 0:
            return SparseInvertedIndex._complete_with_fallback(
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
                top_k=max(top_k_i, 0),
                fallback_ids=fallback_ids,
            )

        canon = _canonicalize_terms(
            query_terms, vocab_size=self.vocab_size, max_terms=max_terms_per_query
        )
        if not canon:
            return SparseInvertedIndex._complete_with_fallback(
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
                top_k=top_k_i,
                fallback_ids=fallback_ids,
            )

        scores = np.zeros(self.num_docs, dtype=np.float32)
        if block_max_budget_frac is not None and 0.0 < float(block_max_budget_frac) < 1.0:
            # `abc` / Block-Max TAAT: rank all active (term, block) pairs by upper bound
            # `q_w * term_scale * block_max_u8` and evaluate top `budget_frac` blocks!
            cand_blocks: list[tuple[float, int, int, float]] = []
            for tid, qw in canon:
                if int(self.term_df[tid]) == 0:
                    continue
                eff_scale = float(np.float32(qw) * self.term_scales_f32[tid])
                b0 = int(self.term_block_offsets[tid])
                b1 = int(self.term_block_offsets[tid + 1])
                bmax = self.block_max_u8[b0:b1]
                for bi in range(b1 - b0):
                    ub = eff_scale * float(bmax[bi])
                    cand_blocks.append((ub, tid, bi, eff_scale))
            cand_blocks.sort(key=lambda item: -item[0])
            keep_n = max(1, int(math.ceil(len(cand_blocks) * float(block_max_budget_frac))))
            for _, tid, bi, eff_scale in cand_blocks[:keep_n]:
                internal_docs, q4 = self.decode_term_block(tid, bi)
                scores[internal_docs] += np.float32(eff_scale) * q4.astype(np.float32)
        else:
            for tid, qw in canon:
                if int(self.term_df[tid]) == 0:
                    continue
                eff_scale = np.float32(qw) * self.term_scales_f32[tid]
                internal_docs, q4 = self.decode_term_postings(tid)
                scores[internal_docs] += eff_scale * q4.astype(np.float32)

        # Remap scores from internal order to external docIDs
        if self.doc_id_perm is not None:
            ext_scores = np.zeros(self.num_docs, dtype=np.float32)
            ext_scores[self.doc_id_perm] = scores
            scores = ext_scores

        if candidate_ids is not None:
            cand = np.asarray(candidate_ids, dtype=np.int64).ravel()
            cand = cand[(cand >= 0) & (cand < self.num_docs)]
            if cand.size == 0:
                return SparseInvertedIndex._complete_with_fallback(
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float32),
                    top_k=top_k_i,
                    fallback_ids=fallback_ids,
                )
            cand_u = np.unique(cand)
            c_sc = scores[cand_u]
            pos_mask = c_sc > 0.0
            if not np.any(pos_mask):
                return SparseInvertedIndex._complete_with_fallback(
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float32),
                    top_k=top_k_i,
                    fallback_ids=fallback_ids,
                )
            pos_ids = cand_u[pos_mask]
            pos_sc = c_sc[pos_mask]
        else:
            pos_ids = np.flatnonzero(scores > 0.0)
            if pos_ids.size == 0:
                return SparseInvertedIndex._complete_with_fallback(
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float32),
                    top_k=top_k_i,
                    fallback_ids=fallback_ids,
                )
            pos_sc = scores[pos_ids]

        order = np.lexsort((pos_ids, -pos_sc))
        k = min(top_k_i, order.size)
        sel = order[:k]
        return SparseInvertedIndex._complete_with_fallback(
            pos_ids[sel].astype(np.int32, copy=False),
            pos_sc[sel].astype(np.float32, copy=False),
            top_k=top_k_i,
            fallback_ids=fallback_ids,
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
        block_max_budget_frac: float | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Score a batch of sparse queries."""
        q_count = len(queries_terms)
        if candidate_ids_batch is not None and len(candidate_ids_batch) != q_count:
            raise ValueError("candidate_ids_batch length must match queries_terms")
        if fallback_ids_batch is not None and len(fallback_ids_batch) != q_count:
            raise ValueError("fallback_ids_batch length must match queries_terms")
        return [
            self.score(
                queries_terms[qi],
                top_k=top_k,
                candidate_ids=candidate_ids_batch[qi] if candidate_ids_batch is not None else None,
                fallback_ids=fallback_ids_batch[qi] if fallback_ids_batch is not None else None,
                max_terms_per_query=max_terms_per_query,
                max_threads=max_threads,
                backend=backend,
                block_max_budget_frac=block_max_budget_frac,
            )
            for qi in range(q_count)
        ]


def open_sparse_index_v2(path: str | Path, *, mmap: bool = True) -> SparseIndexV2:
    """Open a `FSSP0002` compressed learned-sparse container."""
    return SparseIndexV2.open(path, mmap=mmap)


# ---------------------------------------------------------------------------
# Compact Binary Implicit-Merge BPE (`FSBPE001`, ~158-160 KB br11)
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _is_unicode_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_unicode_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_unicode_whitespace(ch: str) -> bool:
    """Match Rust `regex` `\\s` (`White_Space`), excluding ASCII C0 separators 0x1C..0x1F."""
    return ch.isspace() and ord(ch) not in (0x1C, 0x1D, 0x1E, 0x1F)


def gpt2_bytelevel_pretokenize_dfa(text: str) -> list[str]:
    """Zero-regex deterministic UTF-8 state machine matching GPT-2 ByteLevel pre-tokenization.

    Equivalent to the regex:
      `'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+`
    Designed for 1:1 `#![no_std]` Rust porting in Wave 2A (`vpack-enc-wasm`).
    """
    n = len(text)
    i = 0
    out: list[str] = []
    while i < n:
        ch = text[i]
        # 1. English contractions
        if ch == "'" and i + 1 < n:
            c1 = text[i + 1]
            if c1 in ("s", "t", "m", "d"):
                out.append(text[i : i + 2])
                i += 2
                continue
            if i + 2 < n and text[i + 1 : i + 3] in ("re", "ve", "ll"):
                out.append(text[i : i + 3])
                i += 3
                continue
        # 2. Optional single ASCII space followed by letter / number / non-ws-alnum run
        if ch == " " and i + 1 < n:
            nxt = text[i + 1]
            if _is_unicode_letter(nxt):
                j = i + 2
                while j < n and _is_unicode_letter(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if _is_unicode_number(nxt):
                j = i + 2
                while j < n and _is_unicode_number(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if not _is_unicode_whitespace(nxt):
                j = i + 2
                while (
                    j < n
                    and not _is_unicode_whitespace(text[j])
                    and not _is_unicode_letter(text[j])
                    and not _is_unicode_number(text[j])
                ):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
        # 3. Unspaced letter / number / punctuation run
        if _is_unicode_letter(ch):
            j = i + 1
            while j < n and _is_unicode_letter(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if _is_unicode_number(ch):
            j = i + 1
            while j < n and _is_unicode_number(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if not _is_unicode_whitespace(ch):
            j = i + 1
            while (
                j < n
                and not _is_unicode_whitespace(text[j])
                and not _is_unicode_letter(text[j])
                and not _is_unicode_number(text[j])
            ):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 4. Whitespace: `\s+(?!\S) | \s+`
        j = i + 1
        while j < n and _is_unicode_whitespace(text[j]):
            j += 1
        if j < n and (j - i) > 1:
            out.append(text[i : j - 1])
            i = j - 1
        else:
            out.append(text[i:j])
            i = j
    return out


def encode_vocab_fold_diff(vocab_fold_index: np.ndarray) -> bytes:
    """Diff-code a `vocab_fold_index` (`int[V]`) into compact `(src_deltas_vbyte, dst_lo, dst_hi)`.

    For ModernBERT / SPARSEUP-v2 (`V = 50,370`, `16,347` non-identity entries), compresses
    from `403 KB` int64 to `~49 KB` raw (`~36 KB` br11).
    """
    arr = np.asarray(vocab_fold_index, dtype=np.int64).ravel()
    v_size = int(arr.size)
    if v_size > 65535:
        raise ValueError(f"vocab_fold_index size {v_size} exceeds uint16 limit 65535")
    diffs = np.flatnonzero(arr != np.arange(v_size, dtype=np.int64))
    n_diffs = int(diffs.size)
    if n_diffs == 0:
        return struct.pack("<III", v_size, 0, 0)
    src_deltas = np.empty(n_diffs, dtype=np.uint32)
    src_deltas[0] = np.uint32(diffs[0])
    if n_diffs > 1:
        src_deltas[1:] = (diffs[1:] - diffs[:-1]).astype(np.uint32)
    src_vb = encode_vbyte(src_deltas)
    dst = arr[diffs].astype(np.uint16)
    dst_lo = (dst & np.uint16(0xFF)).astype(np.uint8).tobytes()
    dst_hi = (dst >> np.uint16(8)).astype(np.uint8).tobytes()
    return struct.pack("<III", v_size, n_diffs, len(src_vb)) + src_vb + dst_lo + dst_hi


def decode_vocab_fold_diff(buf: bytes | memoryview) -> np.ndarray:
    """Decode a diff-coded `vocab_fold_index` back into `uint32[vocab_size]`."""
    raw = bytes(buf)
    if len(raw) < 12:
        raise ValueError("Truncated vocab_fold_diff section")
    v_size, n_diffs, src_vb_len = struct.unpack_from("<III", raw, 0)
    out = np.arange(v_size, dtype=np.uint32)
    if n_diffs == 0:
        return out
    src_deltas, end_pos = decode_vbyte(raw, n_diffs, offset=12)
    if end_pos - 12 != src_vb_len:
        raise ValueError("Corrupt vocab_fold_diff src_deltas length")
    if end_pos + 2 * n_diffs != len(raw):
        raise ValueError("Corrupt vocab_fold_diff dst length")
    srcs = np.cumsum(src_deltas, dtype=np.uint64).astype(np.uint32)
    dst_lo = np.frombuffer(raw, dtype=np.uint8, count=n_diffs, offset=end_pos).astype(np.uint32)
    dst_hi = np.frombuffer(raw, dtype=np.uint8, count=n_diffs, offset=end_pos + n_diffs).astype(
        np.uint32
    )
    out[srcs] = dst_lo | (dst_hi << np.uint32(8))
    return out


def read_safetensors_tensor_numpy(safetensors_path: str | Path, tensor_name: str) -> np.ndarray:
    """Read a single 1D/ND integer or float tensor from a `.safetensors` file using stdlib only."""
    dtype_map = {
        "I64": "<i8",
        "I32": "<i4",
        "U32": "<u4",
        "I16": "<i2",
        "U16": "<u2",
        "U8": "u1",
        "F32": "<f4",
        "F16": "<f2",
    }
    fp, _ = open_regular_file_nofollow(safetensors_path)
    try:
        hdr_len = int(struct.unpack("<Q", fp.read(8))[0])
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
        if tensor_name not in hdr:
            raise KeyError(f"Tensor {tensor_name!r} not found in {safetensors_path}")
        info = hdr[tensor_name]
        dt = dtype_map[info["dtype"]]
        s0, s1 = info["data_offsets"]
        fp.seek(8 + hdr_len + int(s0))
        raw = fp.read(int(s1) - int(s0))
    finally:
        fp.close()
    return np.frombuffer(raw, dtype=dt).reshape(info["shape"]).copy()


@dataclass(frozen=True)
class AddedTokenSpec:
    token_id: int
    content: str
    special: bool
    normalized: bool


class ImplicitMergeBPE:
    """Zero-dependency compact implicit-merge binary BPE tokenizer (`FSBPE001`).

    Exploits ModernBERT's strictly contiguous monotonic merge ID invariant (`245..50253`)
    so zero explicit merge rules are serialized (`~158 KB` Brotli-11 vs `3.58 MB` raw
    `tokenizer.json`), while remaining 100% bit-exact vs HuggingFace `tokenizers`.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        single_byte_start_id: int,
        single_bytes: bytes,
        merge_start_id: int,
        merge_tokens: list[bytes],
        added_tokens: list[AddedTokenSpec],
        cls_token_id: int = 50281,
        sep_token_id: int = 50282,
        pad_token_id: int = 50283,
        unk_token_id: int = 50280,
        add_prefix_space: bool = True,
        query_prefix: str = "[Q]",
        document_prefix: str = "[D]",
        vocab_fold_index: np.ndarray | None = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.single_byte_start_id = int(single_byte_start_id)
        self.single_bytes = bytes(single_bytes)
        self.merge_start_id = int(merge_start_id)
        self.merge_tokens = list(merge_tokens)
        self.merge_end_id = self.merge_start_id + len(self.merge_tokens) - 1
        self.added_tokens = list(added_tokens)
        self.cls_token_id = int(cls_token_id)
        self.sep_token_id = int(sep_token_id)
        self.pad_token_id = int(pad_token_id)
        self.unk_token_id = int(unk_token_id)
        self.add_prefix_space = bool(add_prefix_space)
        self.query_prefix = str(query_prefix)
        self.document_prefix = str(document_prefix)
        self.vocab_fold_index: np.ndarray | None = (
            np.ascontiguousarray(vocab_fold_index, dtype=np.uint32)
            if vocab_fold_index is not None
            else None
        )

        # Build fast lookup maps
        self._bytes_to_id: dict[bytes, int] = {}
        self._id_to_bytes: dict[int, bytes] = {}
        for idx, bval in enumerate(self.single_bytes):
            tid = self.single_byte_start_id + idx
            raw = bytes([bval])
            self._bytes_to_id[raw] = tid
            self._id_to_bytes[tid] = raw
        for idx, raw in enumerate(self.merge_tokens):
            tid = self.merge_start_id + idx
            self._bytes_to_id[raw] = tid
            self._id_to_bytes[tid] = raw
        for spec in self.added_tokens:
            self._id_to_bytes[spec.token_id] = spec.content.encode("utf-8")

        self._special_by_first: dict[str, list[tuple[str, int]]] = {}
        self._normal_by_first: dict[str, list[tuple[str, int]]] = {}
        for spec in self.added_tokens:
            if not spec.content:
                continue
            bucket = self._special_by_first if spec.special else self._normal_by_first
            bucket.setdefault(spec.content[0], []).append((spec.content, spec.token_id))
        for mp in (self._special_by_first, self._normal_by_first):
            for k in mp:
                mp[k].sort(key=lambda x: (-len(x[0]), x[1]))

    @classmethod
    def from_tokenizer_json(
        cls,
        tokenizer_json_path: str | Path,
        *,
        config_json_path: str | Path | None = None,
        safetensors_path: str | Path | None = None,
        vocab_fold_index: np.ndarray | None = None,
    ) -> ImplicitMergeBPE:
        """Build `ImplicitMergeBPE` directly from ModernBERT `tokenizer.json` (verifying monotonic merges)."""
        tok_path = Path(tokenizer_json_path)
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        model = data["model"]
        if model.get("type") != "BPE":
            raise ValueError(f"Expected BPE tokenizer model, got {model.get('type')!r}")
        vocab: dict[str, int] = model["vocab"]
        merges = model["merges"]
        if not merges:
            raise ValueError("Tokenizer has no BPE merges")

        u2b = {v: k for k, v in _gpt2_bytes_to_unicode().items()}
        inv_vocab = {int(tid): tok for tok, tid in vocab.items()}

        # Verify strict contiguous monotonic merge IDs (`245..50253` on ModernBERT!)
        first_m = merges[0]
        fa, fb = first_m if isinstance(first_m, list) else first_m.split(" ")
        merge_start_id = int(vocab[fa + fb])
        merge_tokens: list[bytes] = []
        for idx, m in enumerate(merges):
            a, b = m if isinstance(m, list) else m.split(" ")
            ab = a + b
            tid = int(vocab[ab])
            expected_tid = merge_start_id + idx
            if tid != expected_tid:
                raise ValueError(
                    f"Non-monotonic BPE merge at index {idx}: token {ab!r} has id={tid}, expected {expected_tid}"
                )
            merge_tokens.append(bytes(u2b[ch] for ch in ab))

        # Locate contiguous single-byte block immediately preceding `merge_start_id`
        single_ids = sorted(
            tid
            for tid in range(merge_start_id)
            if tid in inv_vocab and len(inv_vocab[tid]) == 1 and inv_vocab[tid] in u2b
        )
        if not single_ids:
            raise ValueError("No single-byte ByteLevel tokens found before merge_start_id")
        single_start = single_ids[0]
        if single_ids != list(range(single_start, merge_start_id)):
            raise ValueError("Single-byte tokens are not contiguous up to merge_start_id")
        single_bytes = bytes(u2b[inv_vocab[tid]] for tid in single_ids)

        added_specs = [
            AddedTokenSpec(
                token_id=int(a["id"]),
                content=str(a["content"]),
                special=bool(a.get("special", False)),
                normalized=bool(a.get("normalized", False)),
            )
            for a in data.get("added_tokens", [])
        ]

        cfg_path = Path(config_json_path) if config_json_path is not None else tok_path.parent / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        def _cfg_int(key: str, default: int) -> int:
            val = cfg.get(key)
            if val is None:
                return default
            return require_strict_int(val, key)

        def _cfg_str(key: str, default: str) -> str:
            val = cfg.get(key)
            return default if val is None else str(val)

        def _cfg_bool(key: str, default: bool) -> bool:
            val = cfg.get(key)
            return default if val is None else bool(val)

        max_id = max(
            [max(inv_vocab.keys())] + [a.token_id for a in added_specs]
        )
        vocab_size = max(_cfg_int("vocab_size", 0), max_id + 1)

        eff_fold = vocab_fold_index
        if eff_fold is None:
            st_path = (
                Path(safetensors_path)
                if safetensors_path is not None
                else tok_path.parent / "model.safetensors"
            )
            if st_path.exists():
                try:
                    eff_fold = read_safetensors_tensor_numpy(st_path, "vocab_fold_index")
                except KeyError:
                    eff_fold = None

        return cls(
            vocab_size=vocab_size,
            single_byte_start_id=single_start,
            single_bytes=single_bytes,
            merge_start_id=merge_start_id,
            merge_tokens=merge_tokens,
            added_tokens=added_specs,
            cls_token_id=_cfg_int("cls_token_id", 50281),
            sep_token_id=_cfg_int("sep_token_id", 50282),
            pad_token_id=_cfg_int("pad_token_id", 50283),
            unk_token_id=_cfg_int("unk_token_id", 50280),
            add_prefix_space=_cfg_bool("add_prefix_space", True),
            query_prefix=_cfg_str("query_prefix", "[Q]"),
            document_prefix=_cfg_str("document_prefix", "[D]"),
            vocab_fold_index=eff_fold,
        )

    def save(self, out_path: str | Path, *, include_vocab_fold: bool = True) -> Path:
        """Write compact binary `FSBPE001` container (no explicit merge pairs!)."""
        has_nul = any(b"\x00" in tok for tok in self.merge_tokens)
        if not has_nul:
            merge_enc = "nul_delim"
            merge_payload = b"\x00".join(self.merge_tokens)
            merge_lens_sec = b""
        else:
            merge_enc = "vbyte_len"
            merge_lens_sec = encode_vbyte([len(t) for t in self.merge_tokens])
            merge_payload = b"".join(self.merge_tokens)

        added_buf = bytearray()
        added_buf.extend(struct.pack("<I", len(self.added_tokens)))
        for spec in self.added_tokens:
            raw_c = spec.content.encode("utf-8")
            flags = (1 if spec.special else 0) | (2 if spec.normalized else 0)
            added_buf.extend(struct.pack("<IBH", spec.token_id, flags, len(raw_c)))
            added_buf.extend(raw_c)

        sections: dict[str, bytes] = {
            "single_bytes": self.single_bytes,
            "merge_bytes": merge_payload,
            "added_tokens": bytes(added_buf),
        }
        if merge_enc == "vbyte_len":
            sections["merge_lens_vbyte"] = merge_lens_sec
        has_fold = bool(include_vocab_fold and self.vocab_fold_index is not None)
        if has_fold:
            assert self.vocab_fold_index is not None
            sections["vocab_fold_diff"] = encode_vocab_fold_diff(self.vocab_fold_index)

        header: dict[str, Any] = {
            "schemaVersion": FSBPE_V1_SCHEMA_VERSION,
            "vocabSize": self.vocab_size,
            "singleByteStartId": self.single_byte_start_id,
            "singleByteCount": len(self.single_bytes),
            "mergeStartId": self.merge_start_id,
            "mergeCount": len(self.merge_tokens),
            "mergeEncoding": merge_enc,
            "clsTokenId": self.cls_token_id,
            "sepTokenId": self.sep_token_id,
            "padTokenId": self.pad_token_id,
            "unkTokenId": self.unk_token_id,
            "addPrefixSpace": self.add_prefix_space,
            "queryPrefix": self.query_prefix,
            "documentPrefix": self.document_prefix,
            "hasVocabFold": has_fold,
        }
        return write_sectioned_container(out_path, FSBPE_V1_MAGIC, header, sections)

    @classmethod
    def open(cls, path: str | Path) -> ImplicitMergeBPE:
        """Load a `FSBPE001` compact implicit-merge binary BPE tokenizer with strict validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSBPE_V1_MAGIC)
        if header.get("schemaVersion") != FSBPE_V1_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FSBPE001 schemaVersion={header.get('schemaVersion')!r} in {in_path}"
            )
        vocab_size = require_header_nonneg_int(header, "vocabSize")
        single_byte_start_id = require_header_nonneg_int(header, "singleByteStartId")
        merge_start_id = require_header_nonneg_int(header, "mergeStartId")
        merge_count = require_header_nonneg_int(header, "mergeCount")
        merge_enc = header.get("mergeEncoding", "nul_delim")
        if merge_enc not in ("nul_delim", "vbyte_len"):
            raise ValueError(f"Unknown mergeEncoding={merge_enc!r} in {in_path}")

        secs = header["sections"]
        required_secs = ["single_bytes", "merge_bytes", "added_tokens"]
        if merge_enc == "vbyte_len":
            required_secs.append("merge_lens_vbyte")
        for req_name in required_secs:
            if req_name not in secs:
                raise ValueError(f"Missing required FSBPE001 section {req_name!r} in {in_path}")

        fp_handle, file_size = open_regular_file_nofollow(in_path)
        try:
            raw = fp_handle.read()
        finally:
            fp_handle.close()
        if len(raw) < file_size:
            raise ValueError(f"Truncated FSBPE001 file {in_path}")

        def get_sec(name: str) -> bytes:
            if name not in secs:
                raise ValueError(f"Missing FSBPE001 section {name!r} in {in_path}")
            m = secs[name]
            off, nb = int(m["offset"]), int(m["nbytes"])
            if off + nb > len(raw):
                raise ValueError(f"Section {name!r} exceeds file size in {in_path}")
            return raw[off : off + nb]

        single_bytes = get_sec("single_bytes")
        if "singleByteCount" in header:
            sb_cnt = require_header_nonneg_int(header, "singleByteCount")
            if len(single_bytes) != sb_cnt:
                raise ValueError(
                    f"FSBPE001 single_bytes length {len(single_bytes)} != singleByteCount {sb_cnt}"
                )
        merge_raw = get_sec("merge_bytes")
        if merge_enc == "nul_delim":
            merge_tokens = merge_raw.split(b"\x00") if merge_count > 0 else []
            if len(merge_tokens) != merge_count:
                raise ValueError(
                    f"merge_bytes NUL split count {len(merge_tokens)} != mergeCount {merge_count}"
                )
        else:
            lens_arr, _ = decode_vbyte(get_sec("merge_lens_vbyte"), merge_count, offset=0)
            merge_tokens = []
            pos = 0
            for ln in lens_arr.tolist():
                if pos + ln > len(merge_raw):
                    raise ValueError(f"Truncated FSBPE001 merge_bytes in {in_path}")
                merge_tokens.append(merge_raw[pos : pos + ln])
                pos += ln

        added_raw = get_sec("added_tokens")
        if len(added_raw) < 4:
            raise ValueError(f"Truncated FSBPE001 added_tokens section in {in_path}")
        n_added = int(struct.unpack_from("<I", added_raw, 0)[0])
        pos = 4
        added_specs: list[AddedTokenSpec] = []
        for _ in range(n_added):
            if pos + 7 > len(added_raw):
                raise ValueError(f"Truncated FSBPE001 added_tokens header in {in_path}")
            tid, flags, clen = struct.unpack_from("<IBH", added_raw, pos)
            pos += 7
            if pos + clen > len(added_raw):
                raise ValueError(f"Truncated FSBPE001 added_tokens content in {in_path}")
            content = added_raw[pos : pos + clen].decode("utf-8")
            pos += clen
            added_specs.append(
                AddedTokenSpec(
                    token_id=int(tid),
                    content=content,
                    special=bool(flags & 1),
                    normalized=bool(flags & 2),
                )
            )

        vocab_fold = (
            decode_vocab_fold_diff(get_sec("vocab_fold_diff"))
            if "vocab_fold_diff" in secs
            else None
        )

        def _opt_nonneg(key: str, default: int) -> int:
            if key not in header or header[key] is None:
                return default
            return require_header_nonneg_int(header, key)

        return cls(
            vocab_size=vocab_size,
            single_byte_start_id=single_byte_start_id,
            single_bytes=single_bytes,
            merge_start_id=merge_start_id,
            merge_tokens=merge_tokens,
            added_tokens=added_specs,
            cls_token_id=_opt_nonneg("clsTokenId", 50281),
            sep_token_id=_opt_nonneg("sepTokenId", 50282),
            pad_token_id=_opt_nonneg("padTokenId", 50283),
            unk_token_id=_opt_nonneg("unkTokenId", 50280),
            add_prefix_space=bool(header.get("addPrefixSpace", True)),
            query_prefix=str(header.get("queryPrefix", "[Q]")),
            document_prefix=str(header.get("documentPrefix", "[D]")),
            vocab_fold_index=vocab_fold,
        )

    @staticmethod
    def _split_added(
        text: str, by_first: dict[str, list[tuple[str, int]]]
    ) -> list[tuple[bool, str | int]]:
        if not text or not by_first:
            return [(False, text)] if text else []
        out: list[tuple[bool, str | int]] = []
        buf: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            cands = by_first.get(text[i])
            matched: tuple[str, int] | None = None
            if cands is not None:
                for s, tid in cands:
                    if text.startswith(s, i):
                        matched = (s, tid)
                        break
            if matched is not None:
                if buf:
                    out.append((False, "".join(buf)))
                    buf.clear()
                out.append((True, matched[1]))
                i += len(matched[0])
            else:
                buf.append(text[i])
                i += 1
        if buf:
            out.append((False, "".join(buf)))
        return out

    def _bpe_piece(self, piece: bytes) -> list[int]:
        if not piece:
            return []
        b2i = self._bytes_to_id
        lo_m = self.merge_start_id
        hi_m = self.merge_end_id
        parts = [piece[i : i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best_tid = hi_m + 1
            best_i = -1
            for i in range(len(parts) - 1):
                tid = b2i.get(parts[i] + parts[i + 1])
                if tid is not None and lo_m <= tid <= hi_m and tid < best_tid:
                    best_tid = tid
                    best_i = i
            if best_i < 0:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return [b2i[p] for p in parts]

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        """Encode `text` bit-identically to ModernBERT `tokenizers.Tokenizer`."""
        ids: list[int] = []
        if add_special_tokens:
            ids.append(self.cls_token_id)
        for is_spec, seg in self._split_added(text, self._special_by_first):
            if is_spec:
                ids.append(int(seg))
                continue
            seg_norm = unicodedata.normalize("NFC", str(seg))
            for is_norm, sub in self._split_added(seg_norm, self._normal_by_first):
                if is_norm:
                    ids.append(int(sub))
                    continue
                for piece in gpt2_bytelevel_pretokenize_dfa(str(sub)):
                    ids.extend(self._bpe_piece(piece.encode("utf-8")))
        if add_special_tokens:
            ids.append(self.sep_token_id)
        return ids

    def fold_token_id(self, tid: int) -> int:
        """Map a token ID through `vocab_fold_index` (identity if absent)."""
        if self.vocab_fold_index is None:
            return int(tid)
        if 0 <= tid < self.vocab_fold_index.size:
            return int(self.vocab_fold_index[tid])
        return int(tid)

    def decode_token_bytes(self, tid: int) -> bytes:
        """Return raw UTF-8/byte representation of `tid`."""
        return self._id_to_bytes.get(int(tid), b"")

    def encode_query_terms(
        self, text: str, *, apply_fold: bool = True, add_prefix_space: bool | None = None
    ) -> list[int]:
        """Encode a query matching SPARSEUP-v2 (`add_prefix_space` + optional `vocab_fold_index`)."""
        use_space = self.add_prefix_space if add_prefix_space is None else bool(add_prefix_space)
        q = str(text)
        if not q:
            return []
        if use_space and not q.startswith(" "):
            q = " " + q
        raw_ids = self.encode(q, add_special_tokens=False)
        if apply_fold and self.vocab_fold_index is not None:
            return [self.fold_token_id(t) for t in raw_ids]
        return raw_ids


# ---------------------------------------------------------------------------
# SAFE-QE Guards (`fs-qtsb`) + `SPARSEUP-Doc` + `Static LUT-max`
# ---------------------------------------------------------------------------

DEFAULT_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "doing", "for", "from", "had", "has",
        "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i",
        "if", "in", "into", "is", "it", "its", "just", "me", "more", "most", "my",
        "no", "not", "of", "on", "or", "our", "out", "over", "own", "s", "same",
        "she", "should", "so", "some", "such", "t", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "through", "to",
        "too", "under", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your",
    }
)

_CODE_ID_TOKEN_RE = re.compile(
    r"^(?:"
    r"[+-]?\d[\d.,:/_-]*$"  # pure numbers, dates, SSNs, versions, ratios
    r"|0[xX][0-9a-fA-F]+$"  # hex literals
    r"|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"  # UUID
    r"|[A-Za-z]{1,6}[-_:]\d[\w.-]*$"  # IDs like RFC-9110, FS-1234, ISO-8601, K-1
    r"|\d+[A-Za-z]+(?:[-_]\w+)*$"  # 401k, 1099-MISC, 529b
    r"|[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+$"  # snake_case code symbols
    r"|[A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)+$"  # C++/Rust qualified symbols
    r"|[A-Z]{2,5}-[A-Z0-9]{2,8}$"  # ticket / product codes like FS-U9VA, IRA-2026
    r")$"
)


def is_exact_identifier_query(query: str) -> bool:
    """`fs-qtsb` SAFE-QE exact numeric/code/ID pass-through sentinel.

    Returns `True` when a non-empty query consists exclusively of numeric values,
    hex/UUID literals, hyphenated IDs/codes (`RFC-9110`, `FS-U9VA`, `401(k)`, `1040`),
    or code identifiers (`snake_case`, `foo::bar`) so expansion is strictly bypassed.
    """
    stripped = str(query or "").strip()
    if not stripped:
        return True
    pairs = [(raw, raw.strip("()[]{}.,;?!\"'")) for raw in stripped.split()]
    pairs = [(raw, tok) for raw, tok in pairs if tok]
    if not pairs:
        return True
    # Also treat `401(k)` / `501(c)(3)` style compact parenthesized codes as identifiers
    for raw_tok, tok in pairs:
        compact = re.sub(r"[()]", "", raw_tok).strip("[]{}.,;?!\"'")
        if _CODE_ID_TOKEN_RE.match(tok) or _CODE_ID_TOKEN_RE.match(compact):
            continue
        return False
    return True


def _is_stop_or_punct_token_bytes(raw: bytes, stopwords: frozenset[str]) -> bool:
    if not raw:
        return True
    try:
        s = raw.decode("utf-8").strip().lower()
    except UnicodeDecodeError:
        return True
    if not s:
        return True
    if s in stopwords:
        return True
    if all(not ch.isalnum() for ch in s):
        return True
    return False


class SparseUpDocEncoder:
    """Inference-free Tier-0 `SPARSEUP-Doc` query encoder (`0 MB` neural weights, `~34 KB` u8 `mean_dw`).

    Tokenizes with `ImplicitMergeBPE` (`add_prefix_space=True`), folds via `vocab_fold_index`,
    filters stop/punctuation tokens (fail-open if all tokens filtered), and weights each
    unique folded term by its precomputed corpus `mean_dw` (`u8 * scale`).
    """

    def __init__(
        self,
        bpe: ImplicitMergeBPE,
        *,
        term_mean_dw_u8: np.ndarray | None = None,
        mean_dw_scale: float = 1.0,
        term_df: np.ndarray | None = None,
        num_docs: int = 0,
        stopwords: frozenset[str] = DEFAULT_ENGLISH_STOPWORDS,
        max_query_df_ratio: float | None = None,
    ) -> None:
        self.bpe = bpe
        self.vocab_size = int(bpe.vocab_size)
        if term_mean_dw_u8 is not None:
            arr = np.ascontiguousarray(term_mean_dw_u8, dtype=np.uint8)
            if arr.shape != (self.vocab_size,):
                raise ValueError(f"term_mean_dw_u8 shape {arr.shape} != ({self.vocab_size},)")
            self.term_mean_dw_u8: np.ndarray | None = arr
        else:
            self.term_mean_dw_u8 = None
        self.mean_dw_scale = float(mean_dw_scale)
        self.term_df = np.ascontiguousarray(term_df, dtype=np.uint32) if term_df is not None else None
        self.num_docs = int(num_docs)
        self.stopwords = frozenset(stopwords)
        self.max_query_df_ratio = max_query_df_ratio

        # Precompute stop-token mask for O(1) query-time lookup
        self._stop_mask = np.zeros(self.vocab_size, dtype=np.bool_)
        for tid in range(self.vocab_size):
            raw = bpe.decode_token_bytes(tid)
            if _is_stop_or_punct_token_bytes(raw, self.stopwords):
                self._stop_mask[tid] = True

    @classmethod
    def from_sparse_index(
        cls,
        bpe: ImplicitMergeBPE,
        index: SparseInvertedIndex | SparseIndexV2,
        *,
        stopwords: frozenset[str] = DEFAULT_ENGLISH_STOPWORDS,
    ) -> SparseUpDocEncoder:
        """Compute static `u8` `mean_dw` per-term weights directly from a corpus sparse index."""
        vs = int(index.vocab_size)
        mean_dw = np.zeros(vs, dtype=np.float32)
        term_df = np.zeros(vs, dtype=np.uint32)
        if isinstance(index, SparseInvertedIndex):
            offs = index.term_offsets
            wts = index.posting_weights
            for tid in range(vs):
                s0, s1 = int(offs[tid]), int(offs[tid + 1])
                df = s1 - s0
                term_df[tid] = df
                if df > 0:
                    mean_dw[tid] = float(np.mean(wts[s0:s1]))
        else:
            term_df[:] = index.term_df
            for tid in range(vs):
                df = int(index.term_df[tid])
                if df > 0:
                    _, q4 = index.decode_term_postings(tid)
                    mean_dw[tid] = float(np.mean(q4.astype(np.float32))) * float(index.term_scales_f32[tid])

        mx = float(np.max(mean_dw)) if mean_dw.size > 0 else 0.0
        scale = (mx / 255.0) if mx > 0.0 else 1.0
        q_u8 = (
            np.where(mean_dw > 0.0, np.clip(np.rint(mean_dw / scale), 1.0, 255.0), 0.0).astype(
                np.uint8
            )
            if mx > 0.0
            else np.zeros(vs, dtype=np.uint8)
        )
        return cls(
            bpe,
            term_mean_dw_u8=q_u8,
            mean_dw_scale=scale,
            term_df=term_df,
            num_docs=index.num_docs,
            stopwords=stopwords,
        )

    def _weight_for(self, tid: int) -> float:
        if self.term_mean_dw_u8 is None:
            return 1.0
        qv = int(self.term_mean_dw_u8[tid])
        if qv == 0:
            return 0.0
        return float(qv) * self.mean_dw_scale

    def encode_query(self, query: str, *, max_terms: int = 64) -> list[tuple[int, float]]:
        """Encode a single query into canonical sorted `(term_id, weight)` pairs."""
        q_str = str(query or "").strip()
        if not q_str:
            return []
        folded = self.bpe.encode_query_terms(q_str, apply_fold=True)
        if not folded:
            return []

        kept: dict[int, float] = {}
        fallback: dict[int, float] = {}
        for tid in folded:
            if tid < 0 or tid >= self.vocab_size:
                continue
            if self.term_df is not None and int(self.term_df[tid]) == 0:
                continue
            w = self._weight_for(tid)
            if w <= 0.0:
                w = 1.0
            prev_fb = fallback.get(tid)
            if prev_fb is None or w > prev_fb:
                fallback[tid] = w
            if self._stop_mask[tid]:
                continue
            if (
                self.max_query_df_ratio is not None
                and self.term_df is not None
                and self.num_docs > 0
                and (int(self.term_df[tid]) / float(self.num_docs)) > self.max_query_df_ratio
            ):
                continue
            prev = kept.get(tid)
            if prev is None or w > prev:
                kept[tid] = w

        chosen = kept if kept else fallback
        return _canonicalize_terms(chosen, vocab_size=self.vocab_size, max_terms=max_terms)

    def encode_queries(self, queries: Sequence[str], *, max_terms: int = 64) -> list[list[tuple[int, float]]]:
        return [self.encode_query(q, max_terms=max_terms) for q in queries]


class StaticLutExpander:
    """SAFE-QE-guarded Static `LUT-max` query expander (`fs-qtsb` guards + `max`-only aggregation).

    Enforces ALL mandatory anti-drift and Block-Max safety invariants:
      1. `agg == "max"` ONLY (`agg="sum"` raises `ValueError` — prevents catastrophic nDCG collapse!)
      2. Strict index-vocab grounding (`0 <= tid < vocab_size` and `term_df[tid] > 0`)
      3. `max_df_ratio <= 0.05` Block-Max guard (rejects high-DF stopwords)
      4. `max_exp_terms <= 8` breadth cap
      5. `w_orig >= 0.60` original-query weight floor
      6. Exact numeric/code/ID pass-through sentinel + empty-query sentinel.
    """

    MAX_ALLOWED_DF_RATIO: float = 0.05
    MAX_ALLOWED_EXP_TERMS: int = 8
    MIN_ALLOWED_W_ORIG: float = 0.60

    def __init__(
        self,
        *,
        vocab_size: int,
        num_docs: int,
        term_df: np.ndarray,
        lut_offsets: np.ndarray,
        lut_tids: np.ndarray,
        lut_weights_u8: np.ndarray,
        weight_scale: float,
        agg: str = "max",
        max_df_ratio: float = 0.05,
        max_exp_terms: int = 8,
        w_orig: float = 0.70,
    ) -> None:
        if agg != "max":
            raise ValueError(
                f"StaticLutExpander strictly requires agg='max' (got agg={agg!r}); "
                "additive ('sum') aggregation collapses retrieval nDCG and is forbidden"
            )
        if (
            isinstance(max_df_ratio, bool)
            or not math.isfinite(max_df_ratio)
            or max_df_ratio <= 0.0
            or max_df_ratio > self.MAX_ALLOWED_DF_RATIO
        ):
            raise ValueError(
                f"SAFE-QE Block-Max guard requires 0 < max_df_ratio <= {self.MAX_ALLOWED_DF_RATIO}, got {max_df_ratio!r}"
            )
        max_exp_i = require_strict_int(max_exp_terms, "max_exp_terms")
        if max_exp_i < 0 or max_exp_i > self.MAX_ALLOWED_EXP_TERMS:
            raise ValueError(
                f"SAFE-QE breadth guard requires 0 <= max_exp_terms <= {self.MAX_ALLOWED_EXP_TERMS}, got {max_exp_terms!r}"
            )
        if (
            isinstance(w_orig, bool)
            or not math.isfinite(w_orig)
            or w_orig < self.MIN_ALLOWED_W_ORIG
            or w_orig > 1.0
        ):
            raise ValueError(
                f"SAFE-QE weight floor requires {self.MIN_ALLOWED_W_ORIG} <= w_orig <= 1.0, got {w_orig!r}"
            )
        if isinstance(weight_scale, bool) or not math.isfinite(weight_scale) or weight_scale < 0.0:
            raise ValueError(f"weight_scale must be finite and >= 0, got {weight_scale!r}")

        vs = require_strict_int(vocab_size, "vocab_size")
        nd = require_strict_int(num_docs, "num_docs")
        if vs < 0 or nd < 0:
            raise ValueError(f"vocab_size and num_docs must be >= 0, got ({vs}, {nd})")
        self.vocab_size = vs
        self.num_docs = nd
        self.term_df = np.ascontiguousarray(term_df, dtype=np.uint32)
        if self.term_df.shape != (self.vocab_size,):
            raise ValueError(f"term_df shape {self.term_df.shape} != ({self.vocab_size},)")
        self.lut_offsets = np.ascontiguousarray(lut_offsets, dtype=np.uint32)
        if self.lut_offsets.shape != (self.vocab_size + 1,):
            raise ValueError(f"lut_offsets shape {self.lut_offsets.shape} != ({self.vocab_size + 1},)")
        if int(self.lut_offsets[0]) != 0 or bool(
            np.any(np.diff(self.lut_offsets.astype(np.int64)) < 0)
        ):
            raise ValueError("lut_offsets must start at 0 and be non-decreasing")
        n_ent = int(self.lut_offsets[-1])
        raw_tids = np.asarray(lut_tids)
        if raw_tids.ndim != 1 or raw_tids.shape != (n_ent,):
            raise ValueError("LUT payload shape mismatch with lut_offsets[-1]")
        if raw_tids.size > 0:
            if raw_tids.dtype == np.bool_ or not np.issubdtype(raw_tids.dtype, np.integer):
                raise ValueError(f"lut_tids must have integer dtype, got {raw_tids.dtype}")
            if int(raw_tids.min()) < 0 or int(raw_tids.max()) >= self.vocab_size:
                raise ValueError(
                    f"lut_tids contains out-of-range tid outside [0, {self.vocab_size - 1}]"
                )
        self.lut_tids = np.ascontiguousarray(raw_tids, dtype=np.uint32)
        self.lut_weights_u8 = np.ascontiguousarray(lut_weights_u8, dtype=np.uint8)
        if self.lut_weights_u8.shape != (n_ent,):
            raise ValueError("LUT payload shape mismatch with lut_offsets[-1]")
        self.weight_scale = float(weight_scale)
        self.agg = "max"
        self.max_df_ratio = float(max_df_ratio)
        self.max_exp_terms = max_exp_i
        self.w_orig = float(w_orig)

    @property
    def table_bytes(self) -> int:
        # Compact CSR size using u16 tids when vocab_size <= 65535
        tid_b = 2 if self.vocab_size <= 65535 else 4
        return int(self.lut_offsets.nbytes + self.lut_tids.size * tid_b + self.lut_weights_u8.nbytes)

    @classmethod
    def from_mapping(
        cls,
        expansions: Mapping[int, Sequence[tuple[int, float]]],
        *,
        vocab_size: int,
        num_docs: int,
        term_df: np.ndarray,
        agg: str = "max",
        max_df_ratio: float = 0.05,
        max_exp_terms: int = 8,
        w_orig: float = 0.70,
    ) -> StaticLutExpander:
        """Build a compact CSR `StaticLutExpander` from `{src_tid: [(exp_tid, weight), ...]}`."""
        vs = require_strict_int(vocab_size, "vocab_size")
        nd = require_strict_int(num_docs, "num_docs")
        if vs < 0 or nd < 0:
            raise ValueError(f"vocab_size and num_docs must be >= 0, got ({vs}, {nd})")
        offsets = np.zeros(vs + 1, dtype=np.uint32)
        tids_list: list[int] = []
        wts_list: list[float] = []
        max_w = 0.0
        for src in range(vs):
            rows = expansions.get(src)
            if rows:
                for tid, w in rows:
                    if isinstance(tid, (bool, np.bool_)) or not isinstance(tid, (int, np.integer)):
                        continue
                    tid_i = int(tid)
                    if tid_i < 0 or tid_i >= vs:
                        continue
                    wf = float(w)
                    if wf > 0.0 and math.isfinite(wf):
                        tids_list.append(tid_i)
                        wts_list.append(wf)
                        if wf > max_w:
                            max_w = wf
            offsets[src + 1] = len(tids_list)
        scale = (max_w / 255.0) if max_w > 0.0 else 1.0
        q_u8 = (
            np.clip(np.rint(np.asarray(wts_list, dtype=np.float64) / scale), 1.0, 255.0).astype(
                np.uint8
            )
            if tids_list
            else np.empty(0, dtype=np.uint8)
        )
        return cls(
            vocab_size=vs,
            num_docs=nd,
            term_df=term_df,
            lut_offsets=offsets,
            lut_tids=np.asarray(tids_list, dtype=np.uint32),
            lut_weights_u8=q_u8,
            weight_scale=scale,
            agg=agg,
            max_df_ratio=max_df_ratio,
            max_exp_terms=max_exp_terms,
            w_orig=w_orig,
        )

    def expand(
        self,
        query: str,
        base_terms: Sequence[tuple[int, float]] | Mapping[int, float],
        *,
        max_terms: int | None = 64,
    ) -> list[tuple[int, float]]:
        """Expand `base_terms` with `LUT-max` subject to ALL 5 `fs-qtsb` SAFE-QE guards.

        Never evicts original query terms: all valid canonical `base_terms` are preserved
        verbatim (even when `len(base_terms) > max_terms` or on exact-identifier queries),
        and only remaining budget up to `max_terms` (or up to `max_exp_terms` when
        `max_terms is None`) is filled with top-weighted expansions.
        """
        if max_terms is not None:
            mt = require_strict_int(max_terms, "max_terms")
            if mt < 0:
                raise ValueError(f"max_terms must be >= 0 or None, got {max_terms!r}")
        else:
            mt = None
        canon_orig = _canonicalize_terms(base_terms, vocab_size=self.vocab_size, max_terms=None)
        if not canon_orig or not str(query or "").strip():
            return canon_orig
        # Guard 5: Exact numeric / code / ID pass-through sentinel
        if is_exact_identifier_query(query):
            return canon_orig
        if self.max_exp_terms == 0 or self.w_orig >= 1.0:
            return canon_orig

        orig_map: dict[int, float] = {tid: w for tid, w in canon_orig}
        exp_cap = (
            self.max_exp_terms
            if mt is None
            else min(self.max_exp_terms, max(0, mt - len(orig_map)))
        )
        if exp_cap == 0:
            return canon_orig
        max_df_abs = (self.max_df_ratio * float(self.num_docs)) if self.num_docs > 0 else 0.0

        # `max` aggregation ONLY across query tokens (NEVER `sum`!)
        exp_pool: dict[int, float] = {}
        for src_tid, src_w in canon_orig:
            if src_tid < 0 or src_tid >= self.vocab_size:
                continue
            s0 = int(self.lut_offsets[src_tid])
            s1 = int(self.lut_offsets[src_tid + 1])
            for pos in range(s0, s1):
                exp_tid = int(self.lut_tids[pos])
                # Guard 1: Strict index-vocab grounding
                if exp_tid < 0 or exp_tid >= self.vocab_size:
                    continue
                if exp_tid in orig_map:
                    continue
                df = int(self.term_df[exp_tid])
                if df <= 0:
                    continue
                # Guard 2: Block-Max DF-ratio ceiling (`df / N <= max_df_ratio <= 0.05`)
                if float(df) > max_df_abs:
                    continue
                ew = float(int(self.lut_weights_u8[pos])) * self.weight_scale * min(float(src_w), 1.0)
                if ew <= 0.0:
                    continue
                prev = exp_pool.get(exp_tid)
                if prev is None or ew > prev:
                    exp_pool[exp_tid] = ew

        if not exp_pool:
            return canon_orig

        # Guard 3: Breadth cap `max_exp_terms <= 8` without ever evicting original query terms
        top_exp = sorted(exp_pool.items(), key=lambda kv: (-kv[1], kv[0]))[:exp_cap]

        # Guard 4: Original-query weight floor `orig_mass / (orig_mass + exp_mass) >= w_orig`
        orig_mass = sum(orig_map.values())
        exp_mass = sum(w for _, w in top_exp)
        max_exp_mass = orig_mass * ((1.0 - self.w_orig) / self.w_orig)
        scale_exp = (max_exp_mass / exp_mass) if (exp_mass > max_exp_mass and exp_mass > 0.0) else 1.0

        merged: dict[int, float] = dict(orig_map)
        for tid, ew in top_exp:
            w_final = ew * scale_exp
            if w_final > 0.0:
                merged[tid] = w_final
        return _canonicalize_terms(merged, vocab_size=self.vocab_size, max_terms=None)

    def save(self, out_path: str | Path) -> Path:
        """Persist `StaticLutExpander` as a compact 64B-aligned `FSLUT001` binary file."""
        use_u16 = self.vocab_size <= 65535
        raw_tids = np.asarray(self.lut_tids)
        if raw_tids.size > 0:
            if raw_tids.dtype == np.bool_ or not np.issubdtype(raw_tids.dtype, np.integer):
                raise ValueError(f"lut_tids must have integer dtype, got {raw_tids.dtype}")
            if int(raw_tids.min()) < 0 or int(raw_tids.max()) >= self.vocab_size:
                raise ValueError(
                    f"lut_tids contains out-of-range tid outside [0, {self.vocab_size - 1}]"
                )
            if use_u16 and int(raw_tids.max()) > 65535:
                raise ValueError(f"lut_tids max value {int(raw_tids.max())} exceeds uint16 limit 65535")
        sections: dict[str, bytes | np.ndarray] = {
            "term_df_u32": self.term_df.astype("<u4", copy=False),
            "lut_offsets_u32": self.lut_offsets.astype("<u4", copy=False),
            "lut_tids": raw_tids.astype("<u2" if use_u16 else "<u4", copy=False),
            "lut_weights_u8": self.lut_weights_u8,
        }
        header: dict[str, Any] = {
            "schemaVersion": FSLUT_V1_SCHEMA_VERSION,
            "vocabSize": self.vocab_size,
            "numDocs": self.num_docs,
            "tidBytes": 2 if use_u16 else 4,
            "weightScale": self.weight_scale,
            "agg": self.agg,
            "maxDfRatio": self.max_df_ratio,
            "maxExpTerms": self.max_exp_terms,
            "wOrig": self.w_orig,
        }
        return write_sectioned_container(out_path, FSLUT_V1_MAGIC, header, sections)

    @classmethod
    def open(cls, path: str | Path) -> StaticLutExpander:
        """Load a `FSLUT001` static expansion table with strict validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSLUT_V1_MAGIC)
        if header.get("schemaVersion") != FSLUT_V1_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FSLUT001 schemaVersion={header.get('schemaVersion')!r} in {in_path}"
            )
        vocab_size = require_header_nonneg_int(header, "vocabSize")
        num_docs = require_header_nonneg_int(header, "numDocs")
        tid_bytes = require_strict_int(header.get("tidBytes", 2), "tidBytes")
        if tid_bytes not in (2, 4):
            raise ValueError(f"Unsupported FSLUT001 tidBytes={tid_bytes!r} in {in_path}")
        if "weightScale" not in header:
            raise ValueError(f"Missing required FSLUT001 header field 'weightScale' in {in_path}")
        weight_scale = header["weightScale"]
        if isinstance(weight_scale, bool) or not isinstance(weight_scale, (int, float)):
            raise ValueError(f"Invalid FSLUT001 weightScale={weight_scale!r} in {in_path}")
        max_df_ratio = header.get("maxDfRatio", 0.05)
        if isinstance(max_df_ratio, bool) or not isinstance(max_df_ratio, (int, float)):
            raise ValueError(f"Invalid FSLUT001 maxDfRatio={max_df_ratio!r} in {in_path}")
        w_orig = header.get("wOrig", 0.70)
        if isinstance(w_orig, bool) or not isinstance(w_orig, (int, float)):
            raise ValueError(f"Invalid FSLUT001 wOrig={w_orig!r} in {in_path}")
        max_exp_terms = require_strict_int(header.get("maxExpTerms", 8), "maxExpTerms")

        secs = header["sections"]
        for req_name in ("term_df_u32", "lut_offsets_u32", "lut_tids", "lut_weights_u8"):
            if req_name not in secs:
                raise ValueError(f"Missing required FSLUT001 section {req_name!r} in {in_path}")

        fp_handle, file_size = open_regular_file_nofollow(in_path)
        try:
            raw = fp_handle.read()
        finally:
            fp_handle.close()
        if len(raw) < file_size:
            raise ValueError(f"Truncated FSLUT001 file {in_path}")

        def arr_sec(name: str, dtype: Any) -> np.ndarray:
            dt = np.dtype(dtype)
            m = secs[name]
            off, nb = int(m["offset"]), int(m["nbytes"])
            if off + nb > len(raw):
                raise ValueError(f"Section {name!r} exceeds file size in {in_path}")
            if nb % dt.itemsize != 0:
                raise ValueError(
                    f"Section {name!r} byte length {nb} not divisible by {dt.itemsize} in {in_path}"
                )
            return np.frombuffer(raw, dtype=dt, count=nb // dt.itemsize, offset=off).copy()

        tid_dt = "<u2" if tid_bytes == 2 else "<u4"
        return cls(
            vocab_size=vocab_size,
            num_docs=num_docs,
            term_df=arr_sec("term_df_u32", "<u4"),
            lut_offsets=arr_sec("lut_offsets_u32", "<u4"),
            lut_tids=arr_sec("lut_tids", tid_dt).astype(np.uint32, copy=False),
            lut_weights_u8=arr_sec("lut_weights_u8", np.uint8),
            weight_scale=float(weight_scale),
            agg=str(header.get("agg", "max")),
            max_df_ratio=float(max_df_ratio),
            max_exp_terms=max_exp_terms,
            w_orig=float(w_orig),
        )


__all__ = [
    "AddedTokenSpec",
    "DEFAULT_ENGLISH_STOPWORDS",
    "FSBPE_V1_MAGIC",
    "FSBPE_V1_SCHEMA_VERSION",
    "FSLUT_V1_MAGIC",
    "FSLUT_V1_SCHEMA_VERSION",
    "FSSP_V2_MAGIC",
    "FSSP_V2_SCHEMA_VERSION",
    "ImplicitMergeBPE",
    "SparseIndexV2",
    "SparseUpDocEncoder",
    "SparseV2BuildStats",
    "StaticLutExpander",
    "decode_vocab_fold_diff",
    "encode_vocab_fold_diff",
    "gpt2_bytelevel_pretokenize_dfa",
    "is_exact_identifier_query",
    "open_sparse_index_v2",
    "pack_sparse_v2",
    "pack_sparse_v2_from_index",
    "pack_u4_nibbles",
    "read_safetensors_tensor_numpy",
    "unpack_u4_nibble_slice",
    "unpack_u4_nibbles",
]
