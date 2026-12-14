"""Seekable text frame store (`FSTX0001` v1 & v2) with `deflate-raw`, `zstd-19`, and zero-WASM `deflate-raw-zdict`.

Matches the frozen Wave-0 / Wave-2 container contract (`8B magic + <Q JSON len + JSON + 64B-aligned sections`):
  - Magic: `b"FSTX0001"`
  - `schemaVersion`:
    * `"1"`: v1 single-file (`frameCodec` in `{"deflate-raw", "zstd-19"}`, `offsetEncoding="u64"`).
    * `"2"`: v2 (`fs-wjvp` Part A) adding zero-WASM RFC-1951 `frameCodec="deflate-raw-zdict"` with
      `"dictSection": "zdict_32k"`, `"dictBytes"` (`1..=32768`), default `docsPerFrame=8` (plus
      optional `docsPerFrame=1` O(1) mode), optional `"offsetEncoding": "chunked_u32_u16"`
      (`chunk_base_u64` + `frame_lens_u16` every `chunkFrames=64` frames), and optional split-file
      `text.meta.bin` + `text.frames.bin` emission for static-CDN `Range` bundles.

Zero-WASM Browser Decode Protocol (`deflate-raw-zdict`, `0 B` WASM, Safari `16.4+` / Chrome / Node v22):
  1. Prepend the 5-byte RFC-1951 stored-block header (`0x00, n_lo, n_hi, ~n_lo, ~n_hi`) + `zdict_32k`.
  2. Stream `prefix || frame_bytes` into `new DecompressionStream("deflate-raw")` and slice `[zdict.length:]`.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import mmap as mmap_mod
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any, Literal
import zlib

import numpy as np

from .bm25_wire import (
    compress_zstd_cli,
    decompress_zstd_cli,
    find_cli_binary,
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
FSTX_V2_SCHEMA_VERSION: str = "2"
DEFAULT_DOCS_PER_FRAME: int = 64
DEFAULT_ZDICT_DOCS_PER_FRAME: int = 8
DEFAULT_ZDICT_BYTES: int = 32768
MAX_ZDICT_BYTES: int = 32768
DEFAULT_CHUNK_FRAMES: int = 64
ZDICT_SECTION_NAME: str = "zdict_32k"

FrameCodec = Literal["deflate-raw", "deflate-raw-zdict", "zstd-19"]
OffsetEncoding = Literal["u64", "chunked_u32_u16"]
DictTrainer = Literal["auto", "zstd", "python"]
TextDocOrder = Literal["identity", "rgp", "bp", "custom"]

_WORD_TOKEN_RE = re.compile(rb"[A-Za-z0-9_'$-]{2,24}|[^A-Za-z0-9_'$-]{1,4}")


@dataclass
class SeekableTextBuildStats:
    """Compression statistics returned by `pack_seekable_text_store` / `pack_seekable_text_split`."""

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
    schema_version: str = FSTX_V1_SCHEMA_VERSION
    dict_bytes: int = 0
    dict_trainer_used: str = "none"
    offset_encoding: OffsetEncoding = "u64"
    meta_file_bytes: int = 0


def rfc1951_stored_block_prefix(zdict: bytes | memoryview) -> bytes:
    """Build 5B RFC-1951 stored-block header (`BFINAL=0, BTYPE=00`) + raw `zdict` (`1..=32768 B`).

    Prepending this prefix to any `zlib(wbits=-15, zdict=zdict)` frame enables 100% bit-exact
    decoding via standard browser WHATWG `DecompressionStream("deflate-raw")` with `0 B` WASM:
    simply discard the first `len(zdict)` decompressed bytes.
    """
    raw = bytes(zdict)
    n = len(raw)
    if n < 1 or n > MAX_ZDICT_BYTES:
        raise ValueError(f"zdict length must be in 1..{MAX_ZDICT_BYTES}, got {n}")
    nlen = (~n) & 0xFFFF
    return struct.pack("<BHH", 0x00, n, nlen) + raw


def train_deflate_zdict_python(
    docs_utf8: Sequence[bytes],
    *,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    max_sample_docs: int = 4000,
) -> bytes:
    """Zero-dependency pure-Python frequency-sorted `<= 32 KiB` DEFLATE preset dictionary trainer.

    Places highest-value repeated bigrams/words at the END of the buffer so RFC-1951 LZ77
    back-reference distance codes are minimal (distance 1 = end of preset dictionary).
    """
    ds = require_strict_int(dict_size, "dict_size")
    if ds < 1 or ds > MAX_ZDICT_BYTES:
        raise ValueError(f"dict_size must be in 1..{MAX_ZDICT_BYTES}, got {ds}")
    if not docs_utf8:
        return b" "

    step = max(1, len(docs_utf8) // max(1, int(max_sample_docs)))
    sample = docs_utf8[::step]
    word_counts: collections.Counter[bytes] = collections.Counter()
    bigram_counts: collections.Counter[bytes] = collections.Counter()
    for d in sample:
        if not d:
            continue
        toks = _WORD_TOKEN_RE.findall(d)
        for tok in toks:
            if len(tok) >= 3:
                word_counts[tok] += 1
        for a, b in zip(toks, toks[1:]):
            bg = a + b
            if 5 <= len(bg) <= 28:
                bigram_counts[bg] += 1

    candidates: list[tuple[int, bytes]] = []
    seen: set[bytes] = set()
    for gram, cnt in bigram_counts.most_common(4000):
        if cnt >= 2 and gram not in seen:
            seen.add(gram)
            candidates.append((cnt * (len(gram) - 2), gram))
    for w, cnt in word_counts.most_common(6000):
        if cnt >= 2 and w not in seen:
            seen.add(w)
            candidates.append((cnt * (len(w) - 2), w))

    # Deterministic tie-break: (-score, token_bytes) so dictionary is reproducible across runs
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[bytes] = []
    total = 0
    for _, tok in candidates:
        tlen = len(tok)
        if total + tlen > ds:
            continue
        chosen.append(tok)
        total += tlen
        if total >= ds - 8:
            break
    # Highest-frequency tokens go LAST (closest to distance 1 in LZ77 window!)
    chosen.reverse()
    buf = b"".join(chosen)
    if len(buf) < ds:
        need = ds - len(buf)
        pad_parts: list[bytes] = []
        pad_len = 0
        for d in sample:
            if not d:
                continue
            pad_parts.append(d)
            pad_len += len(d) + 1
            if pad_len >= need:
                break
        pad = b" ".join(pad_parts)[:need]
        buf = pad + buf
    out = buf[-ds:]
    return out if out else b" "


def train_deflate_zdict_zstd_cli(
    docs_utf8: Sequence[bytes],
    *,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    max_sample_docs: int = 2500,
) -> bytes | None:
    """Train a `<= 32 KiB` raw preset dictionary via optional `zstd --train` CLI (returns `None` if unavailable)."""
    ds = require_strict_int(dict_size, "dict_size")
    if ds < 1 or ds > MAX_ZDICT_BYTES:
        raise ValueError(f"dict_size must be in 1..{MAX_ZDICT_BYTES}, got {ds}")
    zstd_bin = find_cli_binary("zstd")
    if zstd_bin is None:
        return None
    step = max(1, len(docs_utf8) // max(1, int(max_sample_docs)))
    usable = [d for d in docs_utf8[::step][:max_sample_docs] if len(d) >= 32]
    if len(usable) < 16 or sum(len(d) for d in usable) < 4096:
        return None

    with tempfile.TemporaryDirectory(prefix="fstx_zdict_") as td:
        td_p = Path(td)
        sample_dir = td_p / "samples"
        sample_dir.mkdir()
        for idx, d in enumerate(usable):
            (sample_dir / f"d{idx:05d}.txt").write_bytes(d)
        dict_path = td_p / "corpus.zdict"
        res = subprocess.run(
            [zstd_bin, "--train", f"--maxdict={ds}", "-r", str(sample_dir), "-o", str(dict_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not dict_path.is_file():
            return None
        raw = dict_path.read_bytes()
        if not raw:
            return None
        # Zstd dictionary stores raw frequency-ordered corpus tail at the end of the buffer
        tail = raw[-ds:] if len(raw) >= ds else raw
        return tail if tail else None


def train_deflate_zdict(
    texts: Sequence[str],
    *,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    trainer: DictTrainer = "auto",
) -> tuple[bytes, str]:
    """Train a `1..=32768 B` preset dictionary for `deflate-raw-zdict`, returning `(zdict_bytes, trainer_used)`."""
    if trainer not in ("auto", "zstd", "python"):
        raise ValueError(f"Unsupported dict trainer={trainer!r}; expected 'auto', 'zstd', or 'python'")
    ds = require_strict_int(dict_size, "dict_size")
    if ds < 1 or ds > MAX_ZDICT_BYTES:
        raise ValueError(f"dict_size must be in 1..{MAX_ZDICT_BYTES}, got {ds}")

    docs_utf8 = [str(t).encode("utf-8") for t in texts]
    if trainer == "zstd":
        zd = train_deflate_zdict_zstd_cli(docs_utf8, dict_size=ds)
        if zd is None:
            raise RuntimeError("zstd --train failed or zstd CLI unavailable (or corpus too small)")
        return zd, "zstd"
    if trainer == "auto":
        zd = train_deflate_zdict_zstd_cli(docs_utf8, dict_size=ds)
        if zd is not None:
            return zd, "zstd"
    return train_deflate_zdict_python(docs_utf8, dict_size=ds), "python"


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


def compress_frame_bytes(
    raw: bytes,
    frame_codec: FrameCodec,
    *,
    deflate_level: int = 9,
    zdict: bytes | None = None,
) -> bytes:
    """Compress a single frame payload with `deflate-raw`, `deflate-raw-zdict`, or `zstd-19`."""
    if frame_codec == "deflate-raw":
        comp = zlib.compressobj(level=int(deflate_level), method=zlib.DEFLATED, wbits=-15)
        return comp.compress(raw) + comp.flush()
    if frame_codec == "deflate-raw-zdict":
        if zdict is None or not (1 <= len(zdict) <= MAX_ZDICT_BYTES):
            raise ValueError(
                f"frame_codec='deflate-raw-zdict' requires zdict of 1..{MAX_ZDICT_BYTES} bytes"
            )
        comp = zlib.compressobj(level=int(deflate_level), method=zlib.DEFLATED, wbits=-15, zdict=zdict)
        return comp.compress(raw) + comp.flush()
    if frame_codec == "zstd-19":
        return compress_zstd_cli(raw, level=19, threads=1)
    raise ValueError(
        f"Unsupported frame_codec={frame_codec!r}; expected 'deflate-raw', 'deflate-raw-zdict', or 'zstd-19'"
    )


def decompress_frame_bytes(
    comp: bytes | memoryview,
    frame_codec: FrameCodec,
    *,
    zdict: bytes | None = None,
) -> bytes:
    """Decompress a single frame payload with `deflate-raw`, `deflate-raw-zdict`, or `zstd-19`."""
    if frame_codec == "deflate-raw":
        return zlib.decompress(bytes(comp), -15)
    if frame_codec == "deflate-raw-zdict":
        if zdict is None or not (1 <= len(zdict) <= MAX_ZDICT_BYTES):
            raise ValueError(
                f"frame_codec='deflate-raw-zdict' requires zdict of 1..{MAX_ZDICT_BYTES} bytes"
            )
        dec = zlib.decompressobj(wbits=-15, zdict=zdict)
        return dec.decompress(bytes(comp)) + dec.flush()
    if frame_codec == "zstd-19":
        return decompress_zstd_cli(bytes(comp))
    raise ValueError(
        f"Unsupported frame_codec={frame_codec!r}; expected 'deflate-raw', 'deflate-raw-zdict', or 'zstd-19'"
    )


def _encode_chunked_u32_u16_offsets(
    frame_lens: Sequence[int],
    *,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode per-frame lengths as `(chunk_base_u64, frame_lens_u16)` every `chunk_frames` frames."""
    cf = require_strict_int(chunk_frames, "chunk_frames")
    if cf <= 0:
        raise ValueError(f"chunk_frames must be positive, got {cf}")
    num_frames = len(frame_lens)
    max_len = max(frame_lens, default=0)
    if max_len > 0xFFFF:
        raise ValueError(
            f"offset_encoding='chunked_u32_u16' cannot encode frame of {max_len} B (> 65535 B); use 'u64'"
        )
    lens_u16 = np.asarray(frame_lens, dtype="<u2")
    num_chunks = (num_frames + cf - 1) // cf if num_frames > 0 else 0
    chunk_base = np.zeros(num_chunks + 1, dtype="<u8")
    cursor = 0
    for ci in range(num_chunks):
        s0 = ci * cf
        s1 = min(num_frames, s0 + cf)
        cursor += int(np.sum(lens_u16[s0:s1], dtype=np.uint64))
        chunk_base[ci + 1] = cursor
    return chunk_base, lens_u16


def _reconstruct_offsets_from_chunked(
    chunk_base_u64: np.ndarray,
    frame_lens_u16: np.ndarray,
    *,
    num_frames: int,
    chunk_frames: int,
) -> np.ndarray:
    """Expand `(chunk_base_u64, frame_lens_u16)` into contiguous `frame_offsets_u64[num_frames + 1]`."""
    out = np.zeros(num_frames + 1, dtype=np.uint64)
    if num_frames == 0:
        return out
    num_chunks = (num_frames + chunk_frames - 1) // chunk_frames
    if chunk_base_u64.size != num_chunks + 1:
        raise ValueError(
            f"chunk_base_u64 length {chunk_base_u64.size} != expected {num_chunks + 1}"
        )
    if frame_lens_u16.size != num_frames:
        raise ValueError(f"frame_lens_u16 length {frame_lens_u16.size} != expected {num_frames}")
    if int(chunk_base_u64[0]) != 0:
        raise ValueError("Corrupt chunk_base_u64: first element must be 0")
    for ci in range(num_chunks):
        s0 = ci * chunk_frames
        s1 = min(num_frames, s0 + chunk_frames)
        base = int(chunk_base_u64[ci])
        csum = np.cumsum(frame_lens_u16[s0:s1].astype(np.uint64))
        out[s0 + 1 : s1 + 1] = np.uint64(base) + csum
        if int(out[s1]) != int(chunk_base_u64[ci + 1]):
            raise ValueError(
                f"Corrupt chunk_base_u64 at chunk {ci}: cumulative {int(out[s1])} != {int(chunk_base_u64[ci + 1])}"
            )
    return out


def _prepare_text_frames_and_metadata(
    texts: Sequence[str],
    *,
    frame_codec: FrameCodec,
    docs_per_frame: int | None,
    doc_order: TextDocOrder,
    doc_id_perm: np.ndarray | None,
    deflate_level: int,
    max_workers: int,
    zdict: bytes | None,
    dict_size: int,
    dict_trainer: DictTrainer,
    offset_encoding: OffsetEncoding,
    chunk_frames: int,
) -> tuple[dict[str, Any], dict[str, bytes | np.ndarray], bytes, dict[str, Any]]:
    """Shared encoder producing `(base_header, meta_sections, frames_blob, build_metrics)`."""
    if frame_codec not in ("deflate-raw", "deflate-raw-zdict", "zstd-19"):
        raise ValueError(f"Unsupported frame_codec={frame_codec!r}")
    if doc_order not in ("identity", "rgp", "bp", "custom"):
        raise ValueError(f"Unsupported doc_order={doc_order!r}")
    if offset_encoding not in ("u64", "chunked_u32_u16"):
        raise ValueError(f"Unsupported offset_encoding={offset_encoding!r}")

    eff_dpf = (
        DEFAULT_ZDICT_DOCS_PER_FRAME
        if (docs_per_frame is None and frame_codec == "deflate-raw-zdict")
        else (DEFAULT_DOCS_PER_FRAME if docs_per_frame is None else docs_per_frame)
    )
    dpf = require_strict_int(eff_dpf, "docs_per_frame")
    if dpf <= 0:
        raise ValueError(f"docs_per_frame must be positive, got {docs_per_frame}")
    cf = require_strict_int(chunk_frames, "chunk_frames")
    if cf <= 0:
        raise ValueError(f"chunk_frames must be positive, got {chunk_frames}")

    num_docs = len(texts)
    perm: np.ndarray | None = None
    if doc_id_perm is not None:
        perm = validate_doc_id_perm(doc_id_perm, num_docs)
    elif doc_order != "identity" and num_docs > 0:
        raise ValueError(f"doc_order={doc_order!r} requires an explicit doc_id_perm")
    eff_doc_order = resolve_doc_order_for_header(doc_order, perm, num_docs)

    ordered_texts = [str(texts[int(i)]) for i in perm.tolist()] if perm is not None else [str(t) for t in texts]
    num_frames = (num_docs + dpf - 1) // dpf if num_docs > 0 else 0

    eff_zdict: bytes | None = None
    trainer_used = "none"
    if frame_codec == "deflate-raw-zdict":
        if zdict is not None:
            eff_zdict = bytes(zdict)
            if not (1 <= len(eff_zdict) <= MAX_ZDICT_BYTES):
                raise ValueError(
                    f"Explicit zdict must be 1..{MAX_ZDICT_BYTES} bytes, got {len(eff_zdict)}"
                )
            trainer_used = "explicit"
        else:
            eff_zdict, trainer_used = train_deflate_zdict(
                ordered_texts, dict_size=dict_size, trainer=dict_trainer
            )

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
            return compress_frame_bytes(raw, frame_codec, deflate_level=deflate_level, zdict=eff_zdict)

        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            comp_frames = list(pool.map(_comp_one, raw_frames))
    else:
        comp_frames = [
            compress_frame_bytes(raw, frame_codec, deflate_level=deflate_level, zdict=eff_zdict)
            for raw in raw_frames
        ]

    frame_lens = [len(cf_bytes) for cf_bytes in comp_frames]
    frames_blob = b"".join(comp_frames)

    use_v2 = frame_codec == "deflate-raw-zdict" or offset_encoding != "u64"
    schema_version = FSTX_V2_SCHEMA_VERSION if use_v2 else FSTX_V1_SCHEMA_VERSION

    meta_sections: dict[str, bytes | np.ndarray] = {}
    if eff_zdict is not None:
        meta_sections[ZDICT_SECTION_NAME] = eff_zdict
    if offset_encoding == "chunked_u32_u16":
        chunk_base_u64, frame_lens_u16 = _encode_chunked_u32_u16_offsets(frame_lens, chunk_frames=cf)
        meta_sections["chunk_base_u64"] = chunk_base_u64
        meta_sections["frame_lens_u16"] = frame_lens_u16
    else:
        frame_offsets = np.zeros(num_frames + 1, dtype="<u8")
        cursor = 0
        for fi, flen in enumerate(frame_lens):
            cursor += flen
            frame_offsets[fi + 1] = cursor
        meta_sections["frame_offsets_u64"] = frame_offsets
    if perm is not None:
        meta_sections["doc_id_perm_u32"] = perm.astype("<u4", copy=False)

    base_header: dict[str, Any] = {
        "schemaVersion": schema_version,
        "frameCodec": frame_codec,
        "docsPerFrame": dpf,
        "numDocs": num_docs,
        "numFrames": num_frames,
        "docOrder": eff_doc_order,
    }
    if use_v2:
        base_header["offsetEncoding"] = offset_encoding
        if offset_encoding == "chunked_u32_u16":
            base_header["chunkFrames"] = cf
    if eff_zdict is not None:
        base_header["dictSection"] = ZDICT_SECTION_NAME
        base_header["dictBytes"] = len(eff_zdict)

    metrics = {
        "num_docs": num_docs,
        "num_frames": num_frames,
        "docs_per_frame": dpf,
        "doc_order": eff_doc_order,
        "raw_utf8_bytes": raw_utf8_bytes,
        "raw_framed_bytes": raw_framed_bytes,
        "compressed_frames_bytes": len(frames_blob),
        "schema_version": schema_version,
        "dict_bytes": len(eff_zdict) if eff_zdict is not None else 0,
        "dict_trainer_used": trainer_used,
        "offset_encoding": offset_encoding,
    }
    return base_header, meta_sections, frames_blob, metrics


def pack_seekable_text_store(
    texts: Sequence[str],
    out_path: str | Path,
    *,
    frame_codec: FrameCodec = "deflate-raw",
    docs_per_frame: int | None = None,
    doc_order: TextDocOrder = "identity",
    doc_id_perm: np.ndarray | None = None,
    deflate_level: int = 9,
    max_workers: int = 1,
    zdict: bytes | None = None,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    dict_trainer: DictTrainer = "auto",
    offset_encoding: OffsetEncoding = "u64",
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
) -> SeekableTextBuildStats:
    """Pack documents into a single-file `FSTX0001` (v1 or v2) seekable frame container.

    Parameters
    ----------
    texts:
        External-ID-ordered document strings (`texts[external_doc_id]`).
    frame_codec:
        `"deflate-raw"` (v1, default 64 docs/frame), `"deflate-raw-zdict"` (v2, default 8 docs/frame
        with 32 KiB RFC-1951 preset dictionary, `0 B` WASM), or `"zstd-19"` (v1).
    docs_per_frame:
        Documents per compressed frame. Defaults to `8` for `"deflate-raw-zdict"` and `64` otherwise.
    offset_encoding:
        `"u64"` (default) or `"chunked_u32_u16"` (v2 compact offsets for `docs_per_frame=1`).
    """
    base_header, meta_sections, frames_blob, m = _prepare_text_frames_and_metadata(
        texts,
        frame_codec=frame_codec,
        docs_per_frame=docs_per_frame,
        doc_order=doc_order,
        doc_id_perm=doc_id_perm,
        deflate_level=deflate_level,
        max_workers=max_workers,
        zdict=zdict,
        dict_size=dict_size,
        dict_trainer=dict_trainer,
        offset_encoding=offset_encoding,
        chunk_frames=chunk_frames,
    )
    sections: dict[str, bytes | np.ndarray] = dict(meta_sections)
    sections["frames"] = frames_blob

    out_file = write_sectioned_container(out_path, FSTX_V1_MAGIC, base_header, sections)
    total_file_bytes = out_file.stat().st_size
    comp_bytes = int(m["compressed_frames_bytes"])
    num_frames = int(m["num_frames"])
    mean_frame = (comp_bytes / float(num_frames)) if num_frames > 0 else 0.0
    ratio = (int(m["raw_utf8_bytes"]) / float(comp_bytes)) if comp_bytes > 0 else 0.0
    return SeekableTextBuildStats(
        num_docs=int(m["num_docs"]),
        num_frames=num_frames,
        docs_per_frame=int(m["docs_per_frame"]),
        frame_codec=frame_codec,
        doc_order=m["doc_order"],
        raw_utf8_bytes=int(m["raw_utf8_bytes"]),
        raw_framed_bytes=int(m["raw_framed_bytes"]),
        compressed_frames_bytes=comp_bytes,
        total_file_bytes=total_file_bytes,
        mean_frame_bytes=mean_frame,
        compression_ratio=ratio,
        schema_version=str(m["schema_version"]),
        dict_bytes=int(m["dict_bytes"]),
        dict_trainer_used=str(m["dict_trainer_used"]),
        offset_encoding=m["offset_encoding"],
        meta_file_bytes=total_file_bytes - comp_bytes,
    )


def pack_seekable_text_split(
    texts: Sequence[str],
    meta_out_path: str | Path,
    frames_out_path: str | Path,
    *,
    frame_codec: FrameCodec = "deflate-raw-zdict",
    docs_per_frame: int | None = None,
    doc_order: TextDocOrder = "identity",
    doc_id_perm: np.ndarray | None = None,
    deflate_level: int = 9,
    max_workers: int = 1,
    zdict: bytes | None = None,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    dict_trainer: DictTrainer = "auto",
    offset_encoding: OffsetEncoding = "u64",
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
) -> SeekableTextBuildStats:
    """Pack a split static-CDN `FSTX0001 v2` pair (`text.meta.bin` whole-GET + `text.frames.bin` HTTP Range)."""
    base_header, meta_sections, frames_blob, m = _prepare_text_frames_and_metadata(
        texts,
        frame_codec=frame_codec,
        docs_per_frame=docs_per_frame,
        doc_order=doc_order,
        doc_id_perm=doc_id_perm,
        deflate_level=deflate_level,
        max_workers=max_workers,
        zdict=zdict,
        dict_size=dict_size,
        dict_trainer=dict_trainer,
        offset_encoding=offset_encoding,
        chunk_frames=chunk_frames,
    )
    frames_target = Path(frames_out_path)
    frames_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{frames_target.name}.", dir=str(frames_target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(frames_blob)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, frames_target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    base_header["schemaVersion"] = FSTX_V2_SCHEMA_VERSION
    base_header["offsetEncoding"] = offset_encoding
    base_header["framesExternal"] = frames_target.name
    base_header["externalFramesBytes"] = len(frames_blob)
    meta_sections_out: dict[str, bytes | np.ndarray] = dict(meta_sections)
    meta_sections_out["frames"] = b""

    meta_file = write_sectioned_container(meta_out_path, FSTX_V1_MAGIC, base_header, meta_sections_out)
    meta_bytes = meta_file.stat().st_size
    comp_bytes = len(frames_blob)
    total_file_bytes = meta_bytes + comp_bytes
    num_frames = int(m["num_frames"])
    mean_frame = (comp_bytes / float(num_frames)) if num_frames > 0 else 0.0
    ratio = (int(m["raw_utf8_bytes"]) / float(comp_bytes)) if comp_bytes > 0 else 0.0
    return SeekableTextBuildStats(
        num_docs=int(m["num_docs"]),
        num_frames=num_frames,
        docs_per_frame=int(m["docs_per_frame"]),
        frame_codec=frame_codec,
        doc_order=m["doc_order"],
        raw_utf8_bytes=int(m["raw_utf8_bytes"]),
        raw_framed_bytes=int(m["raw_framed_bytes"]),
        compressed_frames_bytes=comp_bytes,
        total_file_bytes=total_file_bytes,
        mean_frame_bytes=mean_frame,
        compression_ratio=ratio,
        schema_version=FSTX_V2_SCHEMA_VERSION,
        dict_bytes=int(m["dict_bytes"]),
        dict_trainer_used=str(m["dict_trainer_used"]),
        offset_encoding=m["offset_encoding"],
        meta_file_bytes=meta_bytes,
    )


class SeekableTextStore:
    """Random-access reader for `FSTX0001` (v1 & v2) seekable text frame stores (single or split)."""

    def __init__(
        self,
        *,
        header: dict[str, Any],
        frame_offsets: np.ndarray,
        frames_buf: bytes | memoryview,
        doc_id_perm: np.ndarray | None,
        zdict: bytes | None = None,
        frames_base_offset: int = 0,
        _mm: mmap_mod.mmap | None = None,
        _file: Any | None = None,
        _frames_mm: mmap_mod.mmap | None = None,
        _frames_file: Any | None = None,
    ) -> None:
        self.header = header
        self.schema_version: str = str(header["schemaVersion"])
        self.frame_codec: FrameCodec = header["frameCodec"]
        self.docs_per_frame: int = int(header["docsPerFrame"])
        self.num_docs: int = int(header["numDocs"])
        self.num_frames: int = int(header["numFrames"])
        self.doc_order: str = str(header["docOrder"])
        self.offset_encoding: OffsetEncoding = header.get("offsetEncoding", "u64")
        self.zdict: bytes | None = zdict
        self.frame_offsets = np.ascontiguousarray(frame_offsets, dtype=np.uint64)
        self._frames_buf = frames_buf
        self._frames_base_offset: int = int(frames_base_offset)
        self.doc_id_perm = doc_id_perm
        self._ext_to_internal: np.ndarray | None = None
        if doc_id_perm is not None and self.num_docs > 0:
            inv = np.empty(self.num_docs, dtype=np.uint32)
            inv[doc_id_perm] = np.arange(self.num_docs, dtype=np.uint32)
            self._ext_to_internal = inv
        self._mm = _mm
        self._file = _file
        self._frames_mm = _frames_mm
        self._frames_file = _frames_file

    def close(self) -> None:
        if isinstance(self._frames_buf, memoryview):
            self._frames_buf.release()
        self._frames_buf = b""
        if self._frames_mm is not None:
            self._frames_mm.close()
            self._frames_mm = None
        if self._frames_file is not None:
            self._frames_file.close()
            self._frames_file = None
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

    def stored_block_prefix(self) -> bytes:
        """Return 5B RFC-1951 stored-block header + `zdict` for browser `DecompressionStream('deflate-raw')`."""
        if self.zdict is None:
            raise ValueError(f"Store with frameCodec={self.frame_codec!r} does not carry a preset zdict")
        return rfc1951_stored_block_prefix(self.zdict)

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        frames_path: str | Path | None = None,
        mmap: bool = True,
    ) -> SeekableTextStore:
        """Open a `FSTX0001` (v1 or v2) seekable text store with strict header and section validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSTX_V1_MAGIC)
        schema_ver = header.get("schemaVersion")
        if schema_ver not in (FSTX_V1_SCHEMA_VERSION, FSTX_V2_SCHEMA_VERSION):
            raise ValueError(f"Unsupported FSTX0001 schemaVersion={schema_ver!r} in {in_path}")
        frame_codec = header.get("frameCodec")
        if frame_codec not in ("deflate-raw", "deflate-raw-zdict", "zstd-19"):
            raise ValueError(f"Unsupported FSTX0001 frameCodec={frame_codec!r} in {in_path}")
        if frame_codec == "deflate-raw-zdict" and schema_ver != FSTX_V2_SCHEMA_VERSION:
            raise ValueError(
                f"frameCodec='deflate-raw-zdict' requires schemaVersion='2', got {schema_ver!r} in {in_path}"
            )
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
        offset_enc = header.get("offsetEncoding", "u64")
        if offset_enc not in ("u64", "chunked_u32_u16"):
            raise ValueError(f"Unsupported FSTX0001 offsetEncoding={offset_enc!r} in {in_path}")
        if offset_enc == "chunked_u32_u16" and schema_ver != FSTX_V2_SCHEMA_VERSION:
            raise ValueError(
                f"offsetEncoding='chunked_u32_u16' requires schemaVersion='2', got {schema_ver!r} in {in_path}"
            )
        chunk_frames = DEFAULT_CHUNK_FRAMES
        if offset_enc == "chunked_u32_u16":
            chunk_frames = require_header_nonneg_int(header, "chunkFrames")
            if chunk_frames <= 0:
                raise ValueError(f"FSTX0001 chunkFrames must be > 0, got {chunk_frames} in {in_path}")

        secs = header["sections"]
        if offset_enc == "u64":
            req_secs: tuple[str, ...] = ("frame_offsets_u64", "frames")
        else:
            req_secs = ("chunk_base_u64", "frame_lens_u16", "frames")
        for req_name in req_secs:
            if req_name not in secs:
                raise ValueError(f"Missing required FSTX0001 section {req_name!r} in {in_path}")

        dict_sec_name: str | None = None
        expected_dict_bytes = 0
        if frame_codec == "deflate-raw-zdict":
            dict_sec_name = header.get("dictSection")
            if dict_sec_name != ZDICT_SECTION_NAME or dict_sec_name not in secs:
                raise ValueError(
                    f"FSTX0001 deflate-raw-zdict requires dictSection={ZDICT_SECTION_NAME!r}, got {dict_sec_name!r} in {in_path}"
                )
            expected_dict_bytes = require_header_nonneg_int(header, "dictBytes")
            if expected_dict_bytes < 1 or expected_dict_bytes > MAX_ZDICT_BYTES:
                raise ValueError(
                    f"FSTX0001 dictBytes must be in 1..{MAX_ZDICT_BYTES}, got {expected_dict_bytes} in {in_path}"
                )

        ext_frames_name = header.get("framesExternal")
        if ext_frames_name is not None and schema_ver != FSTX_V2_SCHEMA_VERSION:
            raise ValueError(
                f"framesExternal requires schemaVersion='2', got {schema_ver!r} in {in_path}"
            )
        ext_frames_path: Path | None = None
        if frames_path is not None:
            ext_frames_path = Path(frames_path)
        elif isinstance(ext_frames_name, str) and ext_frames_name:
            if "/" in ext_frames_name or "\\" in ext_frames_name or ext_frames_name in (".", ".."):
                raise ValueError(f"Unsafe framesExternal name {ext_frames_name!r} in {in_path}")
            ext_frames_path = in_path.parent / ext_frames_name
        elif ext_frames_name is not None:
            raise ValueError(f"Invalid framesExternal value {ext_frames_name!r} in {in_path}")

        mm: mmap_mod.mmap | None = None
        fp: Any | None = None
        f_mm: mmap_mod.mmap | None = None
        f_fp: Any | None = None
        raw_mv: memoryview | None = None
        held_views: list[memoryview] = []
        fp_handle, file_size = open_regular_file_nofollow(in_path)
        try:
            for sname, meta in secs.items():
                if int(meta["offset"]) + int(meta["nbytes"]) > file_size:
                    raise ValueError(f"Section {sname!r} exceeds file size in {in_path}")
            if mmap and file_size > 0:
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

            if offset_enc == "u64":
                frame_offsets = arr_sec("frame_offsets_u64", "<u8", expected_count=num_frames + 1)
            else:
                num_chunks = (num_frames + chunk_frames - 1) // chunk_frames if num_frames > 0 else 0
                chunk_base = arr_sec("chunk_base_u64", "<u8", expected_count=num_chunks + 1)
                frame_lens = arr_sec("frame_lens_u16", "<u2", expected_count=num_frames)
                frame_offsets = _reconstruct_offsets_from_chunked(
                    chunk_base, frame_lens, num_frames=num_frames, chunk_frames=chunk_frames
                )

            zdict_bytes: bytes | None = None
            if dict_sec_name is not None:
                d_mv = slice_sec(dict_sec_name)
                try:
                    if len(d_mv) != expected_dict_bytes:
                        raise ValueError(
                            f"Section {dict_sec_name!r} length {len(d_mv)} != dictBytes={expected_dict_bytes}"
                        )
                    zdict_bytes = bytes(d_mv)
                finally:
                    d_mv.release()

            doc_id_perm = (
                validate_doc_id_perm(arr_sec("doc_id_perm_u32", "<u4", expected_count=num_docs), num_docs)
                if "doc_id_perm_u32" in secs
                else None
            )

            if ext_frames_path is not None:
                ext_fp, ext_size = open_regular_file_nofollow(ext_frames_path)
                try:
                    if "externalFramesBytes" in header:
                        expected_ext_bytes = require_header_nonneg_int(header, "externalFramesBytes")
                        if ext_size != expected_ext_bytes:
                            raise ValueError(
                                f"FSTX0001 externalFramesBytes={expected_ext_bytes} != actual {ext_size} for {ext_frames_path}"
                            )
                    if mmap and ext_size > 0:
                        f_fp = ext_fp
                        f_mm = mmap_mod.mmap(f_fp.fileno(), 0, access=mmap_mod.ACCESS_READ)
                        f_mv = memoryview(f_mm)
                        held_views.append(f_mv)
                        frames_buf: bytes | memoryview = f_mv
                    else:
                        frames_buf = ext_fp.read()
                        ext_fp.close()
                except BaseException:
                    if f_fp is None and not ext_fp.closed:
                        ext_fp.close()
                    raise
                frames_len = ext_size
                frames_base_offset = 0
                # Release meta mmap if no view points into it anymore
                if raw_mv is not None:
                    raw_mv.release()
                    raw_mv = None
                if mm is not None:
                    mm.close()
                    mm = None
                if fp is not None:
                    fp.close()
                    fp = None
            else:
                f_mv = slice_sec("frames")
                held_views.append(f_mv)
                frames_len = len(f_mv)
                frames_base_offset = int(secs["frames"]["offset"])
                if mmap:
                    frames_buf = f_mv
                else:
                    frames_buf = bytes(f_mv)
                    f_mv.release()
                    held_views.clear()

            if (
                int(frame_offsets[0]) != 0
                or int(frame_offsets[-1]) > frames_len
                or (num_frames > 0 and bool(np.any(frame_offsets[1:] < frame_offsets[:-1])))
            ):
                raise ValueError(f"Corrupt FSTX0001 frame offsets in {in_path}")

            if raw_mv is not None:
                raw_mv.release()
                raw_mv = None

            return cls(
                header=header,
                frame_offsets=frame_offsets,
                frames_buf=frames_buf,
                doc_id_perm=doc_id_perm,
                zdict=zdict_bytes,
                frames_base_offset=frames_base_offset,
                _mm=mm,
                _file=fp,
                _frames_mm=f_mm,
                _frames_file=f_fp,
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
            if f_mm is not None:
                f_mm.close()
            if f_fp is not None:
                f_fp.close()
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
        base = self._frames_base_offset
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
        raw = decompress_frame_bytes(self._frames_buf[s0:s1], self.frame_codec, zdict=self.zdict)
        return decode_text_frame_payload(raw, expected_count=expected)

    def get_doc(self, doc_id: int) -> str:
        """Retrieve a single document by external `doc_id`, decompressing only its frame."""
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


def open_seekable_text_store(
    path: str | Path,
    *,
    frames_path: str | Path | None = None,
    mmap: bool = True,
) -> SeekableTextStore:
    """Convenience loader for `FSTX0001` (v1 or v2, single-file or split-CDN)."""
    return SeekableTextStore.open(path, frames_path=frames_path, mmap=mmap)


__all__ = [
    "DEFAULT_CHUNK_FRAMES",
    "DEFAULT_DOCS_PER_FRAME",
    "DEFAULT_ZDICT_BYTES",
    "DEFAULT_ZDICT_DOCS_PER_FRAME",
    "FSTX_V1_MAGIC",
    "FSTX_V1_SCHEMA_VERSION",
    "FSTX_V2_SCHEMA_VERSION",
    "MAX_ZDICT_BYTES",
    "ZDICT_SECTION_NAME",
    "SeekableTextBuildStats",
    "SeekableTextStore",
    "compress_frame_bytes",
    "decode_text_frame_payload",
    "decompress_frame_bytes",
    "encode_text_frame_payload",
    "open_seekable_text_store",
    "pack_seekable_text_split",
    "pack_seekable_text_store",
    "rfc1951_stored_block_prefix",
    "train_deflate_zdict",
    "train_deflate_zdict_python",
    "train_deflate_zdict_zstd_cli",
]
