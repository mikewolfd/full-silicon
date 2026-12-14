"""64-doc RGP-reordered seekable text store (`FSTX0001`) with `deflate-raw` and `zstd-19` frames.

Matches the frozen Wave-0 container contract (`8B magic + <Q JSON len + JSON + 64B-aligned sections`):
  - Magic: `b"FSTX0001"`
  - Header: `"schemaVersion": "1"`, `"frameCodec": "deflate-raw" | "zstd-19"`,
    `"docsPerFrame": 64`, `"numDocs": int`, `"numFrames": int`,
    `"docOrder": "rgp" | "bp" | "identity"`, `"sections": {...}`
  - Sections:
    * `"frame_offsets_u64"`: `uint64[numFrames + 1]` byte offsets into `"frames"`
    * `"frames"`: contiguous compressed frames (each frame encodes `<= docsPerFrame`
      length-prefixed UTF-8 strings: `<I byte_len + utf8_bytes`)
    * `"doc_id_perm_u32"` (present when `docOrder != "identity"` or custom perm):
      `uint32[numDocs]` mapping internal slot -> external docID.

`deflate-raw` uses Python stdlib `zlib` (`wbits=-15`), 100% compatible with browser-native
`DecompressionStream("deflate-raw")` (`0 B` WASM, Safari `16.4+`).
`zstd-19` uses optional `zstd` CLI (or `zstandard` if installed) with zero hard dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import mmap as mmap_mod
from pathlib import Path
import struct
from typing import Any, Literal
import zlib

import numpy as np

from .bm25_wire import (
    compress_zstd_cli,
    decompress_zstd_cli,
    open_regular_file_nofollow,
    read_sectioned_container_header,
    require_header_nonneg_int,
    require_strict_int,
    resolve_doc_order_for_header,
    validate_doc_id_perm,
    write_sectioned_container,
)

FSTX_V1_MAGIC: bytes = b"FSTX0001"
FSTX_V1_SCHEMA_VERSION: str = "1"
DEFAULT_DOCS_PER_FRAME: int = 64

FrameCodec = Literal["deflate-raw", "zstd-19"]
TextDocOrder = Literal["identity", "rgp", "bp", "custom"]


@dataclass
class SeekableTextBuildStats:
    """Compression statistics returned by `pack_seekable_text_store`."""

    num_docs: int
    num_frames: int
    docs_per_frame: int
    frame_codec: FrameCodec
    doc_order: TextDocOrder
    raw_utf8_bytes: int
    raw_framed_bytes: int
    compressed_frames_bytes: int
    total_file_bytes: int
    mean_frame_bytes: float
    compression_ratio: float


def encode_text_frame_payload(texts: Sequence[str]) -> bytes:
    """Encode `<= docsPerFrame` UTF-8 strings as length-prefixed `<I len + utf8_bytes`."""
    parts: list[bytes] = []
    for text in texts:
        raw = str(text).encode("utf-8")
        parts.append(struct.pack("<I", len(raw)))
        parts.append(raw)
    return b"".join(parts)


def decode_text_frame_payload(payload: bytes | memoryview, expected_count: int | None = None) -> list[str]:
    """Decode length-prefixed `<I len + utf8_bytes` strings from a decompressed frame."""
    buf = bytes(payload)
    n = len(buf)
    pos = 0
    out: list[str] = []
    while pos < n:
        if pos + 4 > n:
            raise ValueError(f"Truncated string length header at byte {pos} of frame ({n} B)")
        slen = int(struct.unpack_from("<I", buf, pos)[0])
        pos += 4
        end = pos + slen
        if end > n:
            raise ValueError(f"Truncated string payload at byte {pos} (need {slen} B, have {n - pos} B)")
        out.append(buf[pos:end].decode("utf-8"))
        pos = end
    if expected_count is not None and len(out) != expected_count:
        raise ValueError(f"Frame doc count mismatch: expected {expected_count}, decoded {len(out)}")
    return out


def compress_frame_bytes(raw: bytes, frame_codec: FrameCodec, *, deflate_level: int = 9) -> bytes:
    """Compress a single frame payload with `deflate-raw` (`wbits=-15`) or `zstd-19`."""
    if frame_codec == "deflate-raw":
        comp = zlib.compressobj(level=int(deflate_level), method=zlib.DEFLATED, wbits=-15)
        return comp.compress(raw) + comp.flush()
    if frame_codec == "zstd-19":
        return compress_zstd_cli(raw, level=19, threads=1)
    raise ValueError(f"Unsupported frame_codec={frame_codec!r}; expected 'deflate-raw' or 'zstd-19'")


def decompress_frame_bytes(comp: bytes | memoryview, frame_codec: FrameCodec) -> bytes:
    """Decompress a single frame payload with `deflate-raw` (`wbits=-15`) or `zstd-19`."""
    if frame_codec == "deflate-raw":
        return zlib.decompress(bytes(comp), -15)
    if frame_codec == "zstd-19":
        return decompress_zstd_cli(bytes(comp))
    raise ValueError(f"Unsupported frame_codec={frame_codec!r}; expected 'deflate-raw' or 'zstd-19'")


def pack_seekable_text_store(
    texts: Sequence[str],
    out_path: str | Path,
    *,
    frame_codec: FrameCodec = "deflate-raw",
    docs_per_frame: int = DEFAULT_DOCS_PER_FRAME,
    doc_order: TextDocOrder = "identity",
    doc_id_perm: np.ndarray | None = None,
    deflate_level: int = 9,
    max_workers: int = 1,
) -> SeekableTextBuildStats:
    """Pack documents into a `FSTX0001` 64-doc seekable frame container.

    Parameters
    ----------
    texts:
        External-ID-ordered document strings (`texts[external_doc_id]`).
    doc_id_perm:
        Optional permutation `perm[internal_slot] = external_doc_id` (e.g. from GINGER RGP
        or BP). When provided, documents are grouped into frames in internal order so
        topically similar documents share frame dictionaries, while `SeekableTextStore.get_doc`
        transparently maps external docIDs back to exact strings.
    """
    if frame_codec not in ("deflate-raw", "zstd-19"):
        raise ValueError(f"Unsupported frame_codec={frame_codec!r}")
    if doc_order not in ("identity", "rgp", "bp", "custom"):
        raise ValueError(f"Unsupported doc_order={doc_order!r}")
    dpf = require_strict_int(docs_per_frame, "docs_per_frame")
    if dpf <= 0:
        raise ValueError(f"docs_per_frame must be positive, got {docs_per_frame}")

    num_docs = len(texts)
    perm: np.ndarray | None = None
    if doc_id_perm is not None:
        perm = validate_doc_id_perm(doc_id_perm, num_docs)
    elif doc_order != "identity" and num_docs > 0:
        raise ValueError(f"doc_order={doc_order!r} requires an explicit doc_id_perm")
    eff_doc_order = resolve_doc_order_for_header(doc_order, perm, num_docs)

    ordered_texts = [str(texts[int(i)]) for i in perm.tolist()] if perm is not None else [str(t) for t in texts]
    num_frames = (num_docs + dpf - 1) // dpf if num_docs > 0 else 0

    raw_frames: list[bytes] = []
    raw_utf8_bytes = 0
    for fi in range(num_frames):
        chunk = ordered_texts[fi * dpf : (fi + 1) * dpf]
        raw_utf8_bytes += sum(len(s.encode("utf-8")) for s in chunk)
        raw_frames.append(encode_text_frame_payload(chunk))
    raw_framed_bytes = sum(len(f) for f in raw_frames)

    if num_frames == 0:
        comp_frames: list[bytes] = []
    elif int(max_workers) > 1 and num_frames >= 8:
        def _comp_one(raw: bytes) -> bytes:
            return compress_frame_bytes(raw, frame_codec, deflate_level=deflate_level)

        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            comp_frames = list(pool.map(_comp_one, raw_frames))
    else:
        comp_frames = [
            compress_frame_bytes(raw, frame_codec, deflate_level=deflate_level) for raw in raw_frames
        ]

    frame_offsets = np.zeros(num_frames + 1, dtype="<u8")
    cursor = 0
    for fi, cf in enumerate(comp_frames):
        cursor += len(cf)
        frame_offsets[fi + 1] = cursor
    frames_blob = b"".join(comp_frames)

    sections: dict[str, bytes | np.ndarray] = {
        "frame_offsets_u64": frame_offsets,
        "frames": frames_blob,
    }
    if perm is not None:
        sections["doc_id_perm_u32"] = perm.astype("<u4", copy=False)

    base_header: dict[str, Any] = {
        "schemaVersion": FSTX_V1_SCHEMA_VERSION,
        "frameCodec": frame_codec,
        "docsPerFrame": dpf,
        "numDocs": num_docs,
        "numFrames": num_frames,
        "docOrder": eff_doc_order,
    }
    out_file = write_sectioned_container(out_path, FSTX_V1_MAGIC, base_header, sections)
    total_file_bytes = out_file.stat().st_size
    comp_bytes = len(frames_blob)
    mean_frame = (comp_bytes / float(num_frames)) if num_frames > 0 else 0.0
    ratio = (raw_utf8_bytes / float(comp_bytes)) if comp_bytes > 0 else 0.0
    return SeekableTextBuildStats(
        num_docs=num_docs,
        num_frames=num_frames,
        docs_per_frame=dpf,
        frame_codec=frame_codec,
        doc_order=eff_doc_order,  # type: ignore[arg-type]
        raw_utf8_bytes=raw_utf8_bytes,
        raw_framed_bytes=raw_framed_bytes,
        compressed_frames_bytes=comp_bytes,
        total_file_bytes=total_file_bytes,
        mean_frame_bytes=mean_frame,
        compression_ratio=ratio,
    )


class SeekableTextStore:
    """Random-access reader for `FSTX0001` 64-doc seekable text frame stores."""

    def __init__(
        self,
        *,
        header: dict[str, Any],
        frame_offsets: np.ndarray,
        frames_buf: bytes | memoryview,
        doc_id_perm: np.ndarray | None,
        _mm: mmap_mod.mmap | None = None,
        _file: Any | None = None,
    ) -> None:
        self.header = header
        self.frame_codec: FrameCodec = header["frameCodec"]
        self.docs_per_frame: int = int(header["docsPerFrame"])
        self.num_docs: int = int(header["numDocs"])
        self.num_frames: int = int(header["numFrames"])
        self.doc_order: str = str(header["docOrder"])
        self.frame_offsets = np.ascontiguousarray(frame_offsets, dtype=np.uint64)
        self._frames_buf = frames_buf
        self.doc_id_perm = doc_id_perm
        self._ext_to_internal: np.ndarray | None = None
        if doc_id_perm is not None and self.num_docs > 0:
            inv = np.empty(self.num_docs, dtype=np.uint32)
            inv[doc_id_perm] = np.arange(self.num_docs, dtype=np.uint32)
            self._ext_to_internal = inv
        self._mm = _mm
        self._file = _file

    def close(self) -> None:
        if isinstance(self._frames_buf, memoryview):
            self._frames_buf.release()
        self._frames_buf = b""
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> SeekableTextStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def open(cls, path: str | Path, *, mmap: bool = True) -> SeekableTextStore:
        """Open a `FSTX0001` seekable text store with strict header, section, and resource validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSTX_V1_MAGIC)
        if header.get("schemaVersion") != FSTX_V1_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FSTX0001 schemaVersion={header.get('schemaVersion')!r} in {in_path}"
            )
        frame_codec = header.get("frameCodec")
        if frame_codec not in ("deflate-raw", "zstd-19"):
            raise ValueError(f"Unsupported FSTX0001 frameCodec={frame_codec!r} in {in_path}")
        doc_order = header.get("docOrder")
        if doc_order not in ("identity", "rgp", "bp", "custom"):
            raise ValueError(f"Unsupported FSTX0001 docOrder={doc_order!r} in {in_path}")
        dpf = require_header_nonneg_int(header, "docsPerFrame")
        if dpf <= 0:
            raise ValueError(f"FSTX0001 docsPerFrame must be > 0, got {dpf} in {in_path}")
        num_docs = require_header_nonneg_int(header, "numDocs")
        num_frames = require_header_nonneg_int(header, "numFrames")
        expected_frames = (num_docs + dpf - 1) // dpf if num_docs > 0 else 0
        if num_frames != expected_frames:
            raise ValueError(
                f"FSTX0001 numFrames={num_frames} != expected {expected_frames} for numDocs={num_docs}, docsPerFrame={dpf}"
            )

        secs = header["sections"]
        for req_name in ("frame_offsets_u64", "frames"):
            if req_name not in secs:
                raise ValueError(f"Missing required FSTX0001 section {req_name!r} in {in_path}")

        mm: mmap_mod.mmap | None = None
        fp: Any | None = None
        raw_mv: memoryview | None = None
        held_views: list[memoryview] = []
        fp_handle, file_size = open_regular_file_nofollow(in_path)
        try:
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
                    raise ValueError(f"Missing FSTX0001 section {name!r} in {in_path}")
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

            frame_offsets = arr_sec("frame_offsets_u64", "<u8", expected_count=num_frames + 1)
            doc_id_perm = (
                validate_doc_id_perm(arr_sec("doc_id_perm_u32", "<u4", expected_count=num_docs), num_docs)
                if "doc_id_perm_u32" in secs
                else None
            )
            f_mv = slice_sec("frames")
            held_views.append(f_mv)
            if (
                int(frame_offsets[0]) != 0
                or int(frame_offsets[-1]) > len(f_mv)
                or (num_frames > 0 and bool(np.any(frame_offsets[1:] < frame_offsets[:-1])))
            ):
                raise ValueError(f"Corrupt FSTX0001 frame_offsets_u64 in {in_path}")

            if mmap:
                frames_buf: bytes | memoryview = f_mv
            else:
                frames_buf = bytes(f_mv)
                f_mv.release()
                held_views.clear()

            if raw_mv is not None:
                raw_mv.release()
                raw_mv = None

            return cls(
                header=header,
                frame_offsets=frame_offsets,
                frames_buf=frames_buf,
                doc_id_perm=doc_id_perm,
                _mm=mm,
                _file=fp,
            )
        except BaseException:
            for mv in held_views:
                try:
                    mv.release()
                except Exception:
                    pass
            if raw_mv is not None:
                try:
                    raw_mv.release()
                except Exception:
                    pass
            if mm is not None:
                mm.close()
            if fp is not None:
                fp.close()
            elif not fp_handle.closed:
                fp_handle.close()
            raise

    def frame_byte_range(self, frame_idx: int) -> tuple[int, int]:
        """Return exact file byte range `(start, end)` for HTTP `206` Range fetch of `frame_idx`."""
        fi = int(frame_idx)
        if fi < 0 or fi >= self.num_frames:
            raise IndexError(f"frame_idx {fi} out of range [0, {self.num_frames})")
        base = int(self.header["sections"]["frames"]["offset"])
        return base + int(self.frame_offsets[fi]), base + int(self.frame_offsets[fi + 1])

    def doc_frame_range(self, doc_id: int) -> tuple[int, int, int]:
        """Return `(frame_idx, file_byte_start, file_byte_end)` for external `doc_id`."""
        did = int(doc_id)
        if did < 0 or did >= self.num_docs:
            raise IndexError(f"doc_id {did} out of range [0, {self.num_docs})")
        internal_id = int(self._ext_to_internal[did]) if self._ext_to_internal is not None else did
        fi = internal_id // self.docs_per_frame
        b0, b1 = self.frame_byte_range(fi)
        return fi, b0, b1

    def read_frame(self, frame_idx: int) -> list[str]:
        """Decompress and decode all strings inside `frame_idx`."""
        fi = int(frame_idx)
        if fi < 0 or fi >= self.num_frames:
            raise IndexError(f"frame_idx {fi} out of range [0, {self.num_frames})")
        s0 = int(self.frame_offsets[fi])
        s1 = int(self.frame_offsets[fi + 1])
        expected = min(self.docs_per_frame, self.num_docs - fi * self.docs_per_frame)
        raw = decompress_frame_bytes(self._frames_buf[s0:s1], self.frame_codec)
        return decode_text_frame_payload(raw, expected_count=expected)

    def get_doc(self, doc_id: int) -> str:
        """Retrieve a single document by external `doc_id`, decompressing only its 64-doc frame."""
        did = int(doc_id)
        if did < 0 or did >= self.num_docs:
            raise IndexError(f"doc_id {did} out of range [0, {self.num_docs})")
        internal_id = int(self._ext_to_internal[did]) if self._ext_to_internal is not None else did
        fi = internal_id // self.docs_per_frame
        slot = internal_id - fi * self.docs_per_frame
        return self.read_frame(fi)[slot]

    def get_docs(self, doc_ids: Sequence[int]) -> list[str]:
        """Retrieve multiple documents by external `doc_id`, decompressing each touched frame once."""
        frame_cache: dict[int, list[str]] = {}
        out: list[str] = []
        for raw_id in doc_ids:
            did = int(raw_id)
            if did < 0 or did >= self.num_docs:
                raise IndexError(f"doc_id {did} out of range [0, {self.num_docs})")
            internal_id = int(self._ext_to_internal[did]) if self._ext_to_internal is not None else did
            fi = internal_id // self.docs_per_frame
            slot = internal_id - fi * self.docs_per_frame
            frame_docs = frame_cache.get(fi)
            if frame_docs is None:
                frame_docs = self.read_frame(fi)
                frame_cache[fi] = frame_docs
            out.append(frame_docs[slot])
        return out


def open_seekable_text_store(path: str | Path, *, mmap: bool = True) -> SeekableTextStore:
    """Convenience loader for `FSTX0001`."""
    return SeekableTextStore.open(path, mmap=mmap)


__all__ = [
    "DEFAULT_DOCS_PER_FRAME",
    "FSTX_V1_MAGIC",
    "FSTX_V1_SCHEMA_VERSION",
    "SeekableTextBuildStats",
    "SeekableTextStore",
    "compress_frame_bytes",
    "decode_text_frame_payload",
    "decompress_frame_bytes",
    "encode_text_frame_payload",
    "open_seekable_text_store",
    "pack_seekable_text_store",
]
