"""Shared Streaming Safetensors I/O, Direct HTTP Shard Streaming & Fail-Closed Resume Manifest.

Pure Python stdlib + NumPy at import time (zero eager ``mlx`` import):
  1. **Streaming Safetensors Reader/Writer:** Header inspection, byte-offset tensor scanning
     (`TensorLocation`), `RawTensor` wire representation, `BF16` IEEE-754 RNE conversion,
     single/multi-shard directory I/O, and bounded-RAM `StreamingSafetensorsWriter` shared by
     `fast-qwen4`, `fast-gemma4`, and `fast-gpt-oss` packagers.
  2. **`DirectHttpShardStreamer`:** Streams HuggingFace Hub (or explicit HTTP URL) shards directly
     into a dedicated private temporary directory via `urllib.request` with explicit `User-Agent`
     and optional `Authorization: Bearer $HF_TOKEN` — NEVER touching `$HF_HOME/hub/.../blobs/` —
     and strictly unlinks the real regular file in `try/finally` + `atexit` so disk space is
     genuinely freed between shards (preventing 60+ GiB blob leaks on 120B packing).
  3. **Fail-Closed `PackManifest` (`pack_manifest.json`) + `--resume`:** Atomic temp+fsync+replace
     checkpointing with strict schema, preset, source repo/revision, option fingerprint, and
     per-layer shard byte-size + SHA-256 verification.
"""

from __future__ import annotations

import atexit
import bisect
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings

import numpy as np

DEFAULT_MAX_SHARD_BYTES: int = 4 * 1024 * 1024 * 1024
DEFAULT_HTTP_CHUNK_BYTES: int = 8 * 1024 * 1024
_STREAM_WRITE_CHUNK_BYTES: int = 8 * 1024 * 1024
_STREAM_FILE_COPY_CHUNK_BYTES: int = 4 * 1024 * 1024
DEFAULT_HTTP_TIMEOUT_SEC: float = 120.0
DEFAULT_HTTP_USER_AGENT: str = "fast-silicon/1.0 (DirectHttpShardStreamer; python-urllib)"

PACK_MANIFEST_FILENAME: str = "pack_manifest.json"
PACK_MANIFEST_SCHEMA_VERSION: int = 1

SAFETENSORS_FLOAT_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32", "F64"})

SAFETENSORS_DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

SAFETENSORS_NP_DTYPES: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "F8_E4M3": np.dtype("<u1"),
    "F8_E5M2": np.dtype("<u1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F64": np.dtype("<f8"),
}

_SIMPLE_NP_DTYPES: dict[str, np.dtype[Any]] = {
    k: v for k, v in SAFETENSORS_NP_DTYPES.items() if k != "BF16"
}


# ---------------------------------------------------------------------------
# 1. BF16 Conversion & RawTensor / TensorLocation
# ---------------------------------------------------------------------------


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Bit-exact `<u2` BF16 bit-patterns -> `float32`."""
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even `float32 -> uint16` BF16 bit-patterns."""
    arr = np.ascontiguousarray(f32, dtype=np.float32)
    u32 = arr.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def np_f32_to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    """IEEE-754 round-to-nearest-even `float32` NumPy array -> little-endian `BF16` wire bytes."""
    return f32_to_bf16_u16(arr_f32).astype(np.dtype("<u2"), copy=False).tobytes(order="C")


@dataclass(frozen=True)
class TensorLocation:
    """Byte-offset pointer to a single tensor inside a `.safetensors` shard."""

    shard: Path
    key: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return int(self.data_end - self.data_start)


@dataclass
class RawTensor:
    """In-memory raw tensor holding exact wire dtype (`BF16` stored as `<u2` bit-patterns)."""

    dtype: str
    shape: tuple[int, ...]
    array: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(math.prod(self.shape)) * SAFETENSORS_DTYPE_ITEMSIZE[self.dtype]

    def to_float32(self) -> np.ndarray:
        if self.dtype == "BF16":
            return bf16_u16_to_f32(self.array).reshape(self.shape)
        if self.dtype in ("F16", "F32", "F64"):
            return np.asarray(self.array, dtype=np.float32).reshape(self.shape)
        raise TypeError(
            f"Refusing implicit cast from non-float dtype {self.dtype!r} to float32 "
            "(packed/quantized integer tensors must not be decoded via to_float32)."
        )

    def to_bf16_u16(self) -> np.ndarray:
        if self.dtype == "BF16":
            return np.ascontiguousarray(self.array, dtype=np.dtype("<u2")).reshape(self.shape)
        return f32_to_bf16_u16(self.to_float32()).reshape(self.shape)

    def to_bytes(self) -> bytes:
        arr = np.ascontiguousarray(self.array)
        if self.dtype == "BF16":
            arr = arr.astype(np.dtype("<u2"), copy=False)
        elif self.dtype in _SIMPLE_NP_DTYPES:
            arr = arr.astype(_SIMPLE_NP_DTYPES[self.dtype], copy=False)
        return arr.tobytes(order="C")


def array_to_raw_tensor(arr: np.ndarray, dtype: str) -> RawTensor:
    if dtype == "BF16":
        if arr.dtype == np.uint16:
            u16 = np.ascontiguousarray(arr, dtype=np.dtype("<u2"))
        else:
            u16 = f32_to_bf16_u16(arr.astype(np.float32)).astype(np.dtype("<u2"), copy=False)
        return RawTensor(dtype="BF16", shape=tuple(int(d) for d in arr.shape), array=u16)
    if dtype not in _SIMPLE_NP_DTYPES:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r}")
    casted = np.ascontiguousarray(arr, dtype=_SIMPLE_NP_DTYPES[dtype])
    return RawTensor(dtype=dtype, shape=tuple(int(d) for d in casted.shape), array=casted)


# ---------------------------------------------------------------------------
# 2. Pure Python + NumPy Safetensors Scanning, Reading & Writing
# ---------------------------------------------------------------------------


def _validate_rel_shard_name(name: str) -> str:
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        raise ValueError(f"Invalid shard name: {name!r}")
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or p.suffix != ".safetensors" or p.name in ("", ".safetensors"):
        raise ValueError(f"Invalid shard name in index: {name!r}")
    return name


def list_shard_names(model_dir: str | Path) -> list[str]:
    """Return ordered deduplicated `.safetensors` shard filenames for `model_dir`."""
    mdir = Path(model_dir)
    index_path = mdir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map") or {}
        if not weight_map:
            raise ValueError(f"Empty weight_map in {index_path}")
        seen: dict[str, None] = {}
        for sname in weight_map.values():
            clean = _validate_rel_shard_name(str(sname))
            seen.setdefault(clean, None)
        shard_names = list(seen.keys())
    else:
        shard_names = [p.name for p in sorted(mdir.glob("model*.safetensors"))]
        if not shard_names:
            shard_names = [p.name for p in sorted(mdir.glob("*.safetensors"))]
    if not shard_names:
        raise FileNotFoundError(f"No .safetensors files found in {mdir}")
    return shard_names


def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Read `<Q` 8-byte header length + JSON index from a `.safetensors` file."""
    p = Path(path)
    with p.open("rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {p}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = fp.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {p}")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
    return hdr, 8 + int(hdr_len)


def inspect_safetensors_headers(model_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Inspect all tensor metadata (`dtype`, `shape`, `nbytes`, `shard`) without loading payloads."""
    mdir = Path(model_dir)
    index_path = mdir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted({_validate_rel_shard_name(str(s)) for s in idx["weight_map"].values()})
    else:
        shard_names = [p.name for p in sorted(mdir.glob("*.safetensors"))]
    if not shard_names:
        raise FileNotFoundError(f"No .safetensors files found in {mdir}")

    out: dict[str, dict[str, Any]] = {}
    for sname in shard_names:
        hdr, _ = read_safetensors_header(mdir / sname)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            b0, b1 = v["data_offsets"]
            out[k] = {
                "dtype": v["dtype"],
                "shape": list(v["shape"]),
                "nbytes": int(b1 - b0),
                "shard": sname,
            }
    return out


def scan_safetensors_file(path: str | Path) -> tuple[dict[str, TensorLocation], dict[str, str]]:
    """Index all tensor byte offsets in a single `.safetensors` file without reading payloads."""
    sp = Path(path)
    hdr, base = read_safetensors_header(sp)
    metadata: dict[str, str] = {}
    raw_meta = hdr.get("__metadata__")
    if isinstance(raw_meta, Mapping):
        for mk, mv in raw_meta.items():
            metadata[str(mk)] = str(mv)
    locations: dict[str, TensorLocation] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        dt = str(info["dtype"])
        if dt not in SAFETENSORS_DTYPE_ITEMSIZE:
            raise ValueError(f"Unsupported safetensors dtype {dt!r} for {k!r} in {sp}")
        shape = tuple(int(d) for d in info["shape"])
        b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        expected = int(math.prod(shape)) * SAFETENSORS_DTYPE_ITEMSIZE[dt]
        if (b1 - b0) != expected:
            raise ValueError(f"Byte size mismatch for {k!r} in {sp}: {b1 - b0} != {expected}")
        locations[k] = TensorLocation(
            shard=sp,
            key=k,
            dtype=dt,
            shape=shape,
            data_start=base + b0,
            data_end=base + b1,
        )
    return locations, metadata


def scan_checkpoint_tensors(
    source_dir: str | Path,
) -> tuple[dict[str, TensorLocation], dict[str, str]]:
    """Index all source tensor byte offsets across a checkpoint directory without reading payloads."""
    sdir = Path(source_dir)
    shard_names = list_shard_names(sdir)
    locations: dict[str, TensorLocation] = {}
    metadata: dict[str, str] = {}
    for sname in shard_names:
        file_locs, file_meta = scan_safetensors_file(sdir / sname)
        metadata.update(file_meta)
        for k, loc in file_locs.items():
            if k in locations:
                raise ValueError(f"Duplicate tensor key {k!r} across shards in {sdir}")
            locations[k] = loc
    return locations, metadata


def read_raw_tensor_bytes(
    loc: TensorLocation,
    fp_cache: dict[Path, Any] | None = None,
) -> bytes:
    """Read exact contiguous payload bytes for `loc` from disk."""
    if fp_cache is not None and loc.shard in fp_cache:
        fp = fp_cache[loc.shard]
        fp.seek(loc.data_start)
        buf = fp.read(loc.nbytes)
    else:
        with loc.shard.open("rb") as fp:
            fp.seek(loc.data_start)
            buf = fp.read(loc.nbytes)
    if len(buf) != loc.nbytes:
        raise ValueError(f"Truncated tensor payload for {loc.key!r} in {loc.shard}")
    return buf


def _read_exact_into_u8(
    fp: Any,
    offset: int,
    dst_u8: np.ndarray,
    *,
    err_ctx: str,
) -> None:
    """Read exact `dst_u8.nbytes` bytes from `fp` at `offset` directly into 1-D uint8 `dst_u8`."""
    nbytes = int(dst_u8.nbytes)
    if nbytes == 0:
        return
    fp.seek(offset)
    readinto = getattr(fp, "readinto", None)
    if callable(readinto):
        got = 0
        while got < nbytes:
            n = readinto(dst_u8 if got == 0 else dst_u8[got:])
            if n is None or int(n) <= 0:
                raise ValueError(f"Truncated {err_ctx}")
            got += int(n)
        return
    buf = fp.read(nbytes)
    if len(buf) != nbytes:
        raise ValueError(f"Truncated {err_ctx}")
    dst_u8[:] = np.frombuffer(buf, dtype=np.uint8)


def _read_location_into_u8(
    loc: TensorLocation,
    dst_u8: np.ndarray,
    fp_cache: dict[Path, Any] | None = None,
) -> None:
    """Read exact payload bytes for `loc` into 1-D writable uint8 view `dst_u8`."""
    err_ctx = f"tensor payload for {loc.key!r} in {loc.shard}"
    if fp_cache is not None and loc.shard in fp_cache:
        _read_exact_into_u8(fp_cache[loc.shard], loc.data_start, dst_u8, err_ctx=err_ctx)
    else:
        with loc.shard.open("rb") as fp:
            _read_exact_into_u8(fp, loc.data_start, dst_u8, err_ctx=err_ctx)


def read_tensor_np(
    loc: TensorLocation,
    fp_cache: dict[Path, Any] | None = None,
) -> RawTensor:
    """Read a single `RawTensor` from disk by byte offset via single-copy `readinto`."""
    if loc.dtype not in SAFETENSORS_NP_DTYPES:
        raise ValueError(f"Unsupported safetensors dtype {loc.dtype!r} for {loc.key!r}")
    expected_bytes = int(math.prod(loc.shape)) * SAFETENSORS_DTYPE_ITEMSIZE[loc.dtype]
    if loc.nbytes != expected_bytes:
        raise ValueError(
            f"Byte size mismatch for {loc.key!r} in {loc.shard}: {loc.nbytes} != {expected_bytes}"
        )
    np_dt = SAFETENSORS_NP_DTYPES[loc.dtype]
    arr = np.empty(loc.shape, dtype=np_dt)
    if loc.nbytes > 0:
        dst_u8 = arr.reshape(-1).view(np.uint8)
        _read_location_into_u8(loc, dst_u8, fp_cache)
    return RawTensor(dtype=loc.dtype, shape=loc.shape, array=arr)


def read_tensor_mx(
    loc: TensorLocation,
    fp_cache: dict[Path, Any] | None = None,
) -> Any:
    """Read a single `mx.array` from disk directly into MLX CPU storage (lazy MLX import)."""
    import mlx.core as mx

    # Intentionally excludes "F64": MLX Metal GPU does not support float64 (use read_tensor_np for FP64).
    mx_dtypes: dict[str, Any] = {
        "BF16": mx.uint16,
        "F16": mx.float16,
        "F32": mx.float32,  # guard: allow-fp32
        "U32": mx.uint32,
        "I32": mx.int32,
        "U16": mx.uint16,
        "I16": mx.int16,
        "U8": mx.uint8,
        "F8_E4M3": mx.uint8,
        "F8_E5M2": mx.uint8,
        "I8": mx.int8,
        "U64": mx.uint64,
        "I64": mx.int64,
        "BOOL": mx.bool_,
    }
    mx_dt = mx_dtypes.get(loc.dtype)
    if mx_dt is None:
        raise ValueError(f"Unsupported MLX decode dtype {loc.dtype!r} for {loc.key!r}")
    expected_bytes = int(math.prod(loc.shape)) * SAFETENSORS_DTYPE_ITEMSIZE[loc.dtype]
    if loc.nbytes != expected_bytes:
        raise ValueError(
            f"Byte size mismatch for {loc.key!r} in {loc.shard}: {loc.nbytes} != {expected_bytes}"
        )

    dst = mx.zeros(loc.shape, dtype=mx_dt, stream=mx.cpu)
    mx.eval(dst)  # guard: allow-eval
    if loc.nbytes == 0:
        return dst.view(mx.bfloat16) if loc.dtype == "BF16" else dst

    direct_ok = False
    if sys.byteorder == "little":
        mv: memoryview | None = None
        u8: np.ndarray | None = None
        try:
            mv = memoryview(dst)
            if (
                not mv.readonly
                and mv.c_contiguous
                and (mv.ndim == 0 or all(s > 0 for s in mv.strides))
            ):
                u8 = np.frombuffer(mv, dtype=np.uint8)
                if (
                    u8.flags.writeable
                    and not u8.flags.owndata
                    and u8.base is not None
                    and u8.nbytes == loc.nbytes
                ):
                    direct_ok = True
                    _read_location_into_u8(loc, u8, fp_cache)
        except (TypeError, BufferError):
            if direct_ok:
                raise
            direct_ok = False
        finally:
            if u8 is not None:
                del u8
            if mv is not None:
                mv.release()
    if direct_ok:
        return dst.view(mx.bfloat16) if loc.dtype == "BF16" else dst
    del dst
    arr = read_tensor_np(loc, fp_cache).array
    out = mx.array(arr, dtype=mx_dt)
    del arr
    return out.view(mx.bfloat16) if loc.dtype == "BF16" else out


def _mlx_wire_dtype_info(mx: Any, dt: Any) -> tuple[str, np.dtype[Any], bool]:
    """Map an MLX dtype to `(safetensors_dtype, numpy_le_dtype, view_as_u16)`."""
    if dt == mx.bfloat16:
        return "BF16", np.dtype("<u2"), True
    if dt == mx.float16:
        return "F16", np.dtype("<f2"), False
    if dt == mx.float32:
        return "F32", np.dtype("<f4"), False
    if dt == mx.uint32:
        return "U32", np.dtype("<u4"), False
    if dt == mx.int32:
        return "I32", np.dtype("<i4"), False
    if dt == mx.uint16:
        return "U16", np.dtype("<u2"), False
    if dt == mx.int16:
        return "I16", np.dtype("<i2"), False
    if dt == mx.uint8:
        return "U8", np.dtype("<u1"), False
    if dt == mx.int8:
        return "I8", np.dtype("<i1"), False
    if dt == mx.uint64:
        return "U64", np.dtype("<u8"), False
    if dt == mx.int64:
        return "I64", np.dtype("<i8"), False
    if dt == mx.bool_:
        return "BOOL", np.dtype(np.bool_), False
    f64 = getattr(mx, "float64", None)
    if f64 is not None and dt == f64:
        return "F64", np.dtype("<f8"), False
    raise ValueError(f"Unsupported MLX wire dtype {dt!r}")


def _raw_tensor_wire_array(t: RawTensor) -> np.ndarray:
    """Return a C-contiguous little-endian NumPy view of `t` without copying when already aligned."""
    if t.dtype not in SAFETENSORS_DTYPE_ITEMSIZE:
        raise ValueError(f"Unsupported safetensors dtype {t.dtype!r}")
    target_dt = np.dtype("<u2") if t.dtype == "BF16" else _SIMPLE_NP_DTYPES[t.dtype]
    arr = t.array
    if arr.dtype != target_dt:
        arr = arr.astype(target_dt, copy=False)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr


def _ndarray_wire_array(arr: np.ndarray, dt: str) -> np.ndarray:
    """Return a C-contiguous little-endian NumPy wire array for `dt` (zero-copy when already matching)."""
    if dt not in SAFETENSORS_DTYPE_ITEMSIZE:
        raise ValueError(f"Unsupported safetensors dtype {dt!r}")
    target_dt = np.dtype("<u2") if dt == "BF16" else _SIMPLE_NP_DTYPES[dt]
    out = arr
    if out.dtype == np.uint8:
        return out if out.flags.c_contiguous else np.ascontiguousarray(out)
    if (out.dtype.kind, out.dtype.itemsize) != (target_dt.kind, target_dt.itemsize):
        if dt == "BF16":
            raise ValueError(
                f"BF16 ndarray payload must have uint16 or uint8 dtype, got {out.dtype!r}"
            )
        raise ValueError(
            f"{dt} ndarray payload dtype {out.dtype!r} incompatible with wire dtype {dt!r} "
            f"(expected {target_dt!r} or raw uint8)"
        )
    if out.dtype != target_dt:
        out = out.astype(target_dt, copy=False)
    if not out.flags.c_contiguous:
        out = np.ascontiguousarray(out)
    return out


def _stream_memoryview_to_file(
    fp: Any,
    raw_mv: memoryview,
    *,
    hasher: Any | None = None,
    chunk_bytes: int = _STREAM_WRITE_CHUNK_BYTES,
) -> int:
    """Write a C-contiguous `memoryview` in bounded zero-copy slices, updating `hasher` if provided."""
    if raw_mv.nbytes == 0:
        return 0
    if raw_mv.ndim == 0 or not raw_mv.c_contiguous:
        raw_b = raw_mv.tobytes()
        fp.write(raw_b)
        if hasher is not None:
            hasher.update(raw_b)
        return len(raw_b)
    byte_mv = raw_mv.cast("B")
    total = len(byte_mv)
    try:
        for off in range(0, total, chunk_bytes):
            sub = byte_mv[off : off + chunk_bytes]
            try:
                fp.write(sub)
                if hasher is not None:
                    hasher.update(sub)
            finally:
                sub.release()
    finally:
        byte_mv.release()
    return total


def _stream_ndarray_to_file(
    fp: Any,
    arr: np.ndarray,
    *,
    hasher: Any | None = None,
    chunk_bytes: int = _STREAM_WRITE_CHUNK_BYTES,
) -> int:
    """Write a C-contiguous `np.ndarray` via zero-copy 1-D `memoryview` slices (handles 0-D scalars)."""
    if arr.nbytes == 0:
        return 0
    flat = arr.reshape(-1)
    raw_mv = memoryview(flat)
    try:
        return _stream_memoryview_to_file(fp, raw_mv, hasher=hasher, chunk_bytes=chunk_bytes)
    finally:
        raw_mv.release()


def _stream_file_range_to_file(
    fp: Any,
    src_path: Path,
    offset: int,
    nbytes: int,
    *,
    key: str,
    fp_cache: dict[Path, Any],
    buf: bytearray,
    hasher: Any | None = None,
) -> int:
    """Stream `[offset, offset + nbytes)` from `src_path` into `fp` using reusable `buf`."""
    rem = int(nbytes)
    if rem == 0:
        return 0
    src_fp = fp_cache.get(src_path)
    if src_fp is None:
        src_fp = src_path.open("rb")
        fp_cache[src_path] = src_fp
    src_fp.seek(int(offset))
    mv_buf = memoryview(buf)
    written = 0
    try:
        while rem > 0:
            step = min(rem, len(buf))
            sub = mv_buf[:step]
            try:
                got = 0
                while got < step:
                    dst_slice = sub[got:step]
                    try:
                        n = src_fp.readinto(dst_slice)
                    finally:
                        dst_slice.release()
                    if not n:
                        raise ValueError(
                            f"Truncated tensor payload for {key!r} in {src_path}: "
                            f"got {written + got} B != {nbytes} B"
                        )
                    got += int(n)
                fp.write(sub)
                if hasher is not None:
                    hasher.update(sub)
                written += step
                rem -= step
            finally:
                sub.release()
    finally:
        mv_buf.release()
    return written


def mx_to_wire(arr: Any) -> tuple[str, tuple[int, ...], bytes]:
    """Serialize an `mx.array` to safetensors `(dtype_str, shape, raw_bytes)` (lazy MLX import)."""
    import mlx.core as mx

    mx.eval(arr)  # guard: allow-eval
    shape = tuple(int(d) for d in arr.shape)
    st_dt, np_le_dt, view_u16 = _mlx_wire_dtype_info(mx, arr.dtype)
    raw_mx = arr.view(mx.uint16) if view_u16 else arr
    raw = np.ascontiguousarray(np.asarray(raw_mx), dtype=np_le_dt).tobytes(order="C")
    return st_dt, shape, raw


def load_safetensors_file(path: str | Path) -> tuple[dict[str, RawTensor], dict[str, str]]:
    """Load all tensors from a single `.safetensors` file as `RawTensor`s."""
    p = Path(path)
    hdr, base = read_safetensors_header(p)
    meta = dict(hdr.get("__metadata__") or {})
    tensors: dict[str, RawTensor] = {}
    with p.open("rb") as fp:
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            dt = str(info["dtype"])
            if dt not in SAFETENSORS_DTYPE_ITEMSIZE:
                raise ValueError(f"Unsupported safetensors dtype {dt!r} for {k!r}")
            shape = tuple(int(d) for d in info["shape"])
            b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            expected_bytes = int(math.prod(shape)) * SAFETENSORS_DTYPE_ITEMSIZE[dt]
            if (b1 - b0) != expected_bytes:
                raise ValueError(
                    f"Tensor {k!r} byte length mismatch in {p}: got {b1 - b0}, expected {expected_bytes}"
                )
            np_dt = SAFETENSORS_NP_DTYPES[dt]
            arr = np.empty(shape, dtype=np_dt)
            if expected_bytes > 0:
                dst_u8 = arr.reshape(-1).view(np.uint8)
                _read_exact_into_u8(fp, base + b0, dst_u8, err_ctx=f"payload for {k!r} in {p}")
            tensors[k] = RawTensor(dtype=dt, shape=shape, array=arr)
    return tensors, meta


def write_safetensors_file(
    path: str | Path,
    tensors: Mapping[str, RawTensor],
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write a single `.safetensors` file via zero-copy `memoryview` streaming (8-byte `<Q` header + JSON + payload)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    keys = sorted(tensors.keys())
    wire_arrays: list[np.ndarray] = []
    offset = 0
    for k in keys:
        t = tensors[k]
        arr = _raw_tensor_wire_array(t)
        n = int(arr.nbytes)
        expected = t.nbytes
        if n != expected:
            raise ValueError(f"Tensor {k!r} payload length {n} != expected {expected}")
        header[k] = {
            "dtype": t.dtype,
            "shape": [int(d) for d in t.shape],
            "data_offsets": [offset, offset + n],
        }
        wire_arrays.append(arr)
        offset += n

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes = hdr_bytes + (b" " * pad)

    with p.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for arr in wire_arrays:
            _stream_ndarray_to_file(fp, arr)
    return offset


def _stream_mlx_array_to_file(
    fp: Any,
    arr: Any,
    expected_dt: str,
    *,
    hasher: Any | None = None,
) -> int:
    import mlx.core as mx

    mx.eval(arr)  # guard: allow-eval
    st_dt, np_le_dt, view_u16 = _mlx_wire_dtype_info(mx, arr.dtype)
    if st_dt != expected_dt and {st_dt, expected_dt} not in ({"U8", "F8_E4M3"}, {"U8", "F8_E5M2"}, {"U16", "BF16"}):
        raise ValueError(f"MLX tensor dtype {st_dt!r} incompatible with wire dtype {expected_dt!r}")
    raw_mx = arr.view(mx.uint16) if view_u16 else arr
    if sys.byteorder == "little":
        raw_mv: memoryview | None = None
        try:
            raw_mv = memoryview(raw_mx)
            if raw_mv.c_contiguous and (
                raw_mv.nbytes == 0 or all(s > 0 for s in raw_mv.strides)
            ):
                if raw_mv.ndim == 0:
                    raw_mv.release()
                    raw_mv = None
                    flat_mx = raw_mx.reshape(-1)
                    mx.eval(flat_mx)  # guard: allow-eval
                    raw_mv = memoryview(flat_mx)
                return _stream_memoryview_to_file(fp, raw_mv, hasher=hasher)
        except (TypeError, BufferError):
            pass
        finally:
            if raw_mv is not None:
                raw_mv.release()
    arr_np = np.ascontiguousarray(np.asarray(raw_mx), dtype=np_le_dt)
    return _stream_ndarray_to_file(fp, arr_np, hasher=hasher)


def write_safetensors_raw_atomic(
    path: str | Path,
    tensors: Mapping[str, Any],
    metadata: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """Atomically stream tensor entries to `path` via zero-copy `memoryview` / file-range I/O and return `(file_bytes, sha256)`.

    Each mapping value may be:
      - `(dtype, shape, payload)` where `payload` is `bytes`, `bytearray`, `memoryview`,
        `np.ndarray`, `RawTensor`, `TensorLocation`, `(src_path, byte_offset, byte_length)`,
        or an `mx.array`;
      - a `RawTensor` directly; or
      - a `TensorLocation` directly (streamed in bounded `4 MiB` chunks).
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    keys = sorted(tensors.keys())
    offset = 0
    # Normalized write plan items: (kind, key, dt, payload_obj)
    # kind in {"buf", "ndarray", "file_range", "mlx"}
    plan: list[tuple[str, str, str, Any]] = []
    has_file_range = False
    for k in keys:
        entry = tensors[k]
        if isinstance(entry, TensorLocation):
            dt = entry.dtype
            shape = tuple(int(d) for d in entry.shape)
            payload: Any = entry
        elif isinstance(entry, RawTensor):
            dt = entry.dtype
            shape = tuple(int(d) for d in entry.shape)
            payload = entry
        else:
            dt, shape, payload = entry
            shape = tuple(int(d) for d in shape)
        if dt not in SAFETENSORS_DTYPE_ITEMSIZE:
            raise ValueError(f"Unsupported safetensors dtype {dt!r} for {k!r}")
        expected = int(math.prod(shape)) * SAFETENSORS_DTYPE_ITEMSIZE[dt]

        if isinstance(payload, (bytes, bytearray)):
            n_bytes = len(payload)
            if n_bytes != expected:
                raise ValueError(f"Tensor {k!r} payload length {n_bytes} != expected {expected}")
            plan.append(("buf", k, dt, payload))
        elif isinstance(payload, memoryview):
            n_bytes = int(payload.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {k!r} payload length {n_bytes} != expected {expected}")
            plan.append(("buf", k, dt, payload))
        elif isinstance(payload, RawTensor):
            if not _dtypes_compatible(dt, payload.dtype):
                raise ValueError(
                    f"Tensor {k!r} RawTensor dtype {payload.dtype!r} incompatible with {dt!r}"
                )
            arr = _raw_tensor_wire_array(payload)
            n_bytes = int(arr.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {k!r} payload length {n_bytes} != expected {expected}")
            plan.append(("ndarray", k, dt, arr))
        elif isinstance(payload, np.ndarray):
            arr = _ndarray_wire_array(payload, dt)
            n_bytes = int(arr.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {k!r} payload length {n_bytes} != expected {expected}")
            plan.append(("ndarray", k, dt, arr))
        elif isinstance(payload, TensorLocation):
            if not _dtypes_compatible(dt, payload.dtype):
                raise ValueError(
                    f"Tensor {k!r} TensorLocation dtype {payload.dtype!r} incompatible with {dt!r}"
                )
            n_bytes = int(payload.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {k!r} payload length {n_bytes} != expected {expected}")
            plan.append(("file_range", k, dt, (Path(payload.shard), int(payload.data_start), n_bytes)))
            has_file_range = True
        elif (
            isinstance(payload, tuple)
            and len(payload) == 3
            and isinstance(payload[0], (str, Path, os.PathLike))
        ):
            src_path = Path(payload[0])
            src_off = int(payload[1])
            src_len = int(payload[2])
            if src_off < 0 or src_len < 0:
                raise ValueError(f"Tensor {k!r} file range ({src_off}, {src_len}) must be non-negative")
            if src_len != expected:
                raise ValueError(f"Tensor {k!r} payload length {src_len} != expected {expected}")
            plan.append(("file_range", k, dt, (src_path, src_off, src_len)))
            has_file_range = True
        elif _is_mlx_obj(payload):
            n_bytes = int(payload.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {k!r} payload length {n_bytes} != expected {expected}")
            plan.append(("mlx", k, dt, payload))
        else:
            raise TypeError(
                f"Unsupported payload type {type(payload).__name__!r} for tensor {k!r}"
            )

        header[k] = {
            "dtype": dt,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + expected],
        }
        offset += expected

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    len_prefix = struct.pack("<Q", len(hdr_bytes))

    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    hasher = hashlib.sha256()
    total_written = 0
    fp_cache: dict[Path, Any] = {}
    file_buf = bytearray(_STREAM_FILE_COPY_CHUNK_BYTES) if has_file_range else None
    try:
        with tmp.open("wb") as fp:
            for part in (len_prefix, hdr_bytes):
                fp.write(part)
                hasher.update(part)
                total_written += len(part)
            for kind, k, dt, payload in plan:
                if kind == "buf":
                    if isinstance(payload, memoryview):
                        total_written += _stream_memoryview_to_file(fp, payload, hasher=hasher)
                    else:
                        mv = memoryview(payload)
                        try:
                            total_written += _stream_memoryview_to_file(fp, mv, hasher=hasher)
                        finally:
                            mv.release()
                elif kind == "ndarray":
                    total_written += _stream_ndarray_to_file(fp, payload, hasher=hasher)
                elif kind == "file_range":
                    assert file_buf is not None
                    src_path, src_off, src_len = payload
                    total_written += _stream_file_range_to_file(
                        fp,
                        src_path,
                        src_off,
                        src_len,
                        key=k,
                        fp_cache=fp_cache,
                        buf=file_buf,
                        hasher=hasher,
                    )
                elif kind == "mlx":
                    total_written += _stream_mlx_array_to_file(fp, payload, dt, hasher=hasher)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dst)
    finally:
        for src_fp in fp_cache.values():
            try:
                src_fp.close()
            except OSError:
                pass
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return total_written, hasher.hexdigest()


def load_safetensors_dir(
    model_dir: str | Path,
) -> tuple[dict[str, RawTensor], dict[str, str], dict[str, Any] | None]:
    """Load all `.safetensors` shards from `model_dir`."""
    mdir = Path(model_dir)
    index_path = mdir / "model.safetensors.index.json"
    idx_data: dict[str, Any] | None = None
    if index_path.exists():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted({_validate_rel_shard_name(str(s)) for s in idx_data["weight_map"].values()})
    else:
        shard_names = list_shard_names(mdir)

    all_tensors: dict[str, RawTensor] = {}
    merged_meta: dict[str, str] = {}
    for sname in shard_names:
        tmap, meta = load_safetensors_file(mdir / sname)
        all_tensors.update(tmap)
        merged_meta.update(meta)
    return all_tensors, merged_meta, idx_data


def write_safetensors_dir(
    out_dir: str | Path,
    tensors: Mapping[str, RawTensor],
    *,
    metadata: Mapping[str, str] | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    write_index: bool = True,
) -> tuple[list[str], int]:
    """Write single or sharded `.safetensors` plus `model.safetensors.index.json`."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    keys = sorted(tensors.keys())
    total_bytes = sum(tensors[k].nbytes for k in keys)

    shards: list[dict[str, RawTensor]] = []
    if total_bytes <= max_shard_bytes or len(keys) <= 1:
        shards.append({k: tensors[k] for k in keys})
    else:
        cur: dict[str, RawTensor] = {}
        cur_bytes = 0
        for k in keys:
            kb = tensors[k].nbytes
            if cur and (cur_bytes + kb) > max_shard_bytes:
                shards.append(cur)
                cur = {}
                cur_bytes = 0
            cur[k] = tensors[k]
            cur_bytes += kb
        if cur:
            shards.append(cur)

    weight_map: dict[str, str] = {}
    shard_files: list[str] = []
    n_shards = len(shards)
    for i, smap in enumerate(shards, start=1):
        fname = "model.safetensors" if n_shards == 1 else f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        write_safetensors_file(odir / fname, smap, metadata=metadata)
        shard_files.append(fname)
        for k in smap:
            weight_map[k] = fname

    if write_index:
        write_safetensors_index(odir, weight_map, total_bytes=int(total_bytes))
    return shard_files, int(total_bytes)


def write_safetensors_index(
    out_dir: str | Path,
    weight_map: Mapping[str, str],
    *,
    total_bytes: int,
) -> Path:
    """Atomically write `model.safetensors.index.json`."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    idx_obj = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": {k: str(weight_map[k]) for k in sorted(weight_map.keys())},
    }
    dst = odir / "model.safetensors.index.json"
    tmp = odir / f".model.safetensors.index.{uuid.uuid4().hex}.tmp"
    payload = json.dumps(idx_obj, indent=2, ensure_ascii=False) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return dst


class StreamingSafetensorsWriter:
    """Bounded-RAM multi-shard `.safetensors` writer emitting `model.safetensors.index.json`."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        if int(max_shard_bytes) <= 0:
            raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self.metadata = {str(k): str(v) for k, v in (metadata or {}).items()}
        # Buffered entries: key -> (kind, dtype, shape, n_bytes, payload)
        # kind in {"buf", "ndarray", "file_range", "mlx"}
        self._buf: dict[str, tuple[str, str, tuple[int, ...], int, Any]] = {}
        self._buf_bytes: int = 0
        self._temp_shards: list[tuple[Path, list[str]]] = []
        self.total_bytes: int = 0
        self._seen_keys: set[str] = set()

    def add_raw(self, key: str, dtype: str, shape: tuple[int, ...], data: Any) -> None:
        if key in self._seen_keys:
            raise ValueError(f"Duplicate output tensor key {key!r}")
        if dtype not in SAFETENSORS_DTYPE_ITEMSIZE:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key!r}")
        shape_t = tuple(int(d) for d in shape)
        expected = int(math.prod(shape_t)) * SAFETENSORS_DTYPE_ITEMSIZE[dtype]

        kind: str
        payload: Any
        if isinstance(data, (bytes, bytearray)):
            n_bytes = len(data)
            if n_bytes != expected:
                raise ValueError(f"Tensor {key!r} payload length {n_bytes} != expected {expected}")
            kind, payload = "buf", data
        elif isinstance(data, memoryview):
            n_bytes = int(data.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {key!r} payload length {n_bytes} != expected {expected}")
            kind, payload = "buf", data
        elif isinstance(data, RawTensor):
            if not _dtypes_compatible(dtype, data.dtype):
                raise ValueError(
                    f"Tensor {key!r} RawTensor dtype {data.dtype!r} incompatible with {dtype!r}"
                )
            arr = _raw_tensor_wire_array(data)
            n_bytes = int(arr.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {key!r} payload length {n_bytes} != expected {expected}")
            kind, payload = "ndarray", arr
        elif isinstance(data, np.ndarray):
            arr = _ndarray_wire_array(data, dtype)
            n_bytes = int(arr.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {key!r} payload length {n_bytes} != expected {expected}")
            kind, payload = "ndarray", arr
        elif isinstance(data, TensorLocation):
            if not _dtypes_compatible(dtype, data.dtype):
                raise ValueError(
                    f"Tensor {key!r} TensorLocation dtype {data.dtype!r} incompatible with {dtype!r}"
                )
            n_bytes = int(data.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {key!r} payload length {n_bytes} != expected {expected}")
            kind, payload = "file_range", (Path(data.shard), int(data.data_start), n_bytes)
        elif (
            isinstance(data, tuple)
            and len(data) == 3
            and isinstance(data[0], (str, Path, os.PathLike))
        ):
            src_path = Path(data[0])
            src_off = int(data[1])
            src_len = int(data[2])
            if src_off < 0 or src_len < 0:
                raise ValueError(
                    f"Tensor {key!r} file range ({src_off}, {src_len}) must be non-negative"
                )
            if src_len != expected:
                raise ValueError(f"Tensor {key!r} payload length {src_len} != expected {expected}")
            n_bytes = src_len
            kind, payload = "file_range", (src_path, src_off, src_len)
        elif _is_mlx_obj(data):
            import mlx.core as mx

            st_dt, _, _ = _mlx_wire_dtype_info(mx, data.dtype)
            if not _dtypes_compatible(dtype, st_dt):
                raise ValueError(
                    f"MLX tensor dtype {st_dt!r} incompatible with wire dtype {dtype!r}"
                )
            n_bytes = int(data.nbytes)
            if n_bytes != expected:
                raise ValueError(f"Tensor {key!r} payload length {n_bytes} != expected {expected}")
            kind, payload = "mlx", data
        else:
            raise TypeError(
                f"Unsupported payload type {type(data).__name__!r} for tensor {key!r}"
            )

        if self._buf and (self._buf_bytes + n_bytes) > self.max_shard_bytes:
            self._flush_shard()
        self._seen_keys.add(key)
        self._buf[key] = (kind, dtype, shape_t, n_bytes, payload)
        self._buf_bytes += n_bytes
        self.total_bytes += n_bytes

    def add_raw_tensor(self, key: str, tensor: RawTensor) -> None:
        self.add_raw(key, tensor.dtype, tensor.shape, tensor)

    def add_tensor_location(self, key: str, loc: TensorLocation) -> None:
        self.add_raw(key, loc.dtype, loc.shape, loc)

    def add_mx(self, key: str, arr: Any) -> None:
        import mlx.core as mx

        mx.eval(arr)  # guard: allow-eval
        st_dt, _, _ = _mlx_wire_dtype_info(mx, arr.dtype)
        shape = tuple(int(d) for d in arr.shape)
        self.add_raw(key, st_dt, shape, arr)

    def _flush_shard(self) -> None:
        if not self._buf:
            return
        idx = len(self._temp_shards) + 1
        tmp_path = self.output_dir / f".shard-{idx:05d}.tmp.safetensors"
        header: dict[str, Any] = {}
        if self.metadata:
            header["__metadata__"] = dict(self.metadata)
        keys = sorted(self._buf.keys())
        offset = 0
        plan: list[tuple[str, str, str, Any]] = []
        max_range_bytes = 0
        for k in keys:
            kind, dt, shape, n, payload = self._buf[k]
            header[k] = {
                "dtype": dt,
                "shape": list(shape),
                "data_offsets": [offset, offset + n],
            }
            plan.append((kind, k, dt, payload))
            if kind == "file_range" and n > max_range_bytes:
                max_range_bytes = n
            offset += n
        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad
        fp_cache: dict[Path, Any] = {}
        file_buf = (
            bytearray(min(_STREAM_FILE_COPY_CHUNK_BYTES, max_range_bytes))
            if max_range_bytes > 0
            else None
        )
        try:
            with tmp_path.open("wb") as fp:
                fp.write(struct.pack("<Q", len(hdr_bytes)))
                fp.write(hdr_bytes)
                for kind, k, dt, payload in plan:
                    if kind == "buf":
                        if isinstance(payload, memoryview):
                            _stream_memoryview_to_file(fp, payload)
                        else:
                            mv = memoryview(payload)
                            try:
                                _stream_memoryview_to_file(fp, mv)
                            finally:
                                mv.release()
                    elif kind == "ndarray":
                        _stream_ndarray_to_file(fp, payload)
                    elif kind == "file_range":
                        src_path, src_off, src_len = payload
                        if src_len > 0:
                            assert file_buf is not None
                            _stream_file_range_to_file(
                                fp,
                                src_path,
                                src_off,
                                src_len,
                                key=k,
                                fp_cache=fp_cache,
                                buf=file_buf,
                            )
                    elif kind == "mlx":
                        _stream_mlx_array_to_file(fp, payload, dt)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            for src_fp in fp_cache.values():
                try:
                    src_fp.close()
                except OSError:
                    pass
        self._temp_shards.append((tmp_path, keys))
        self._buf.clear()
        self._buf_bytes = 0

    def cleanup(self) -> None:
        """Remove any uncommitted temporary shard files after an aborted write."""
        for tmp_path, _ in self._temp_shards:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._temp_shards.clear()
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> tuple[list[str], dict[str, str], int]:
        self._flush_shard()
        n_shards = len(self._temp_shards)
        if n_shards == 0:
            raise ValueError("Cannot finalize an empty checkpoint with zero tensors")

        shard_names: list[str] = []
        weight_map: dict[str, str] = {}
        for i, (tmp_path, keys) in enumerate(self._temp_shards, start=1):
            fname = (
                "model.safetensors"
                if n_shards == 1
                else f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            )
            dst = self.output_dir / fname
            tmp_path.replace(dst)
            shard_names.append(fname)
            for k in keys:
                weight_map[k] = fname

        write_safetensors_index(self.output_dir, weight_map, total_bytes=int(self.total_bytes))
        self._temp_shards.clear()
        return shard_names, weight_map, int(self.total_bytes)


# ---------------------------------------------------------------------------
# 3. DirectHttpShardStreamer (Zero HF_HOME Blob Leaks, Real-File Unlink)
# ---------------------------------------------------------------------------


def compute_file_sha256(path: str | Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file without loading it into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        while True:
            buf = fp.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class _CrossOriginStripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip `Authorization` headers across host/port redirects or HTTPS->HTTP downgrades."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_p = urllib.parse.urlparse(req.full_url)
        new_p = urllib.parse.urlparse(new_req.full_url)
        cross_host = old_p.netloc.lower() != new_p.netloc.lower()
        scheme_downgrade = old_p.scheme.lower() == "https" and new_p.scheme.lower() != "https"
        if cross_host or scheme_downgrade:
            for attr in ("headers", "unredirected_hdrs"):
                hdr_dict = getattr(new_req, attr, None)
                if isinstance(hdr_dict, dict):
                    for k in [hk for hk in hdr_dict if hk.lower() == "authorization"]:
                        del hdr_dict[k]
        return new_req


class DirectHttpShardStreamer:
    """Stream remote HF / HTTP checkpoint shards into an ephemeral temp dir with guaranteed unlink.

    Unlike `huggingface_hub.hf_hub_download` (which writes immutable blobs into
    `$HF_HOME/hub/.../blobs/` and returns a symlink whose unlink leaks 60+ GiB), this streamer
    downloads directly via `urllib.request` into a dedicated `tempfile.mkdtemp` regular file and
    unlinks the real file inside `try/finally` + `atexit`.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        *,
        revision: str = "main",
        endpoint: str | None = None,
        base_url: str | None = None,
        url_map: Mapping[str, str] | None = None,
        token: str | None = None,
        user_agent: str = DEFAULT_HTTP_USER_AGENT,
        temp_parent: str | Path | None = None,
        chunk_bytes: int = DEFAULT_HTTP_CHUNK_BYTES,
        timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
    ) -> None:
        if not repo_id and not base_url and not url_map:
            raise ValueError("Provide at least one of repo_id, base_url, or url_map")
        self.repo_id = repo_id
        self.revision = str(revision)
        self.endpoint = endpoint
        self.base_url = base_url.rstrip("/") if base_url else None
        self.url_map = dict(url_map) if url_map else {}
        self.token = (
            token
            if token is not None
            else (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        )
        self.user_agent = str(user_agent)
        self.chunk_bytes = max(4096, int(chunk_bytes))
        self.timeout_sec = float(timeout_sec)

        parent_str = str(Path(temp_parent).expanduser().resolve()) if temp_parent is not None else None
        if parent_str is not None:
            Path(parent_str).mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fs_direct_http_shard_", dir=parent_str))
        self._closed = False
        self._active_files: set[Path] = set()

        # Observability telemetry
        self.files_streamed: int = 0
        self.total_bytes_downloaded: int = 0
        self.total_bytes_unlinked: int = 0

        self._opener = urllib.request.build_opener(_CrossOriginStripAuthRedirectHandler)
        atexit.register(self.close)

    def resolve_url(self, filename: str) -> str:
        """Resolve download URL for `filename` via explicit `url_map`, `base_url`, or `hf_hub_url`."""
        clean = str(filename).lstrip("/")
        if not clean or ".." in Path(clean).parts:
            raise ValueError(f"Unsafe remote filename: {filename!r}")
        if clean in self.url_map:
            return self.url_map[clean]
        if self.base_url is not None:
            return f"{self.base_url}/{clean}"
        assert self.repo_id is not None
        try:
            from huggingface_hub import hf_hub_url  # noqa: PLC0415

            kwargs: dict[str, Any] = {
                "repo_id": self.repo_id,
                "filename": clean,
                "revision": self.revision,
            }
            if self.endpoint is not None:
                kwargs["endpoint"] = self.endpoint
            return str(hf_hub_url(**kwargs))
        except ImportError:
            ep = (self.endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
            return f"{ep}/{self.repo_id}/resolve/{self.revision}/{clean}"

    def _build_request(self, url: str) -> urllib.request.Request:
        headers: dict[str, str] = {"User-Agent": self.user_agent}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return urllib.request.Request(url, headers=headers, method="GET")

    def fetch_bytes(self, filename: str, *, max_bytes: int = 64 * 1024 * 1024) -> bytes:
        """Fetch a small metadata file (`config.json`, `index.json`, `tokenizer.json`) into memory."""
        if self._closed:
            raise RuntimeError("DirectHttpShardStreamer is closed")
        url = self.resolve_url(filename)
        req = self._build_request(url)
        with self._opener.open(req, timeout=self.timeout_sec) as resp:
            content_len_raw = resp.headers.get("Content-Length")
            expected_len = int(content_len_raw) if (content_len_raw and content_len_raw.isdigit()) else None
            if expected_len is not None and expected_len > int(max_bytes):
                raise ValueError(
                    f"Metadata file {filename!r} Content-Length={expected_len} exceeded max_bytes={max_bytes}"
                )
            chunks: list[bytes] = []
            total = 0
            while True:
                blk = resp.read(min(self.chunk_bytes, 1024 * 1024))
                if not blk:
                    break
                total += len(blk)
                if total > int(max_bytes):
                    raise ValueError(f"Metadata file {filename!r} exceeded max_bytes={max_bytes}")
                chunks.append(blk)
        if expected_len is not None and total != expected_len:
            raise IOError(
                f"Truncated HTTP metadata download for {filename!r}: got {total} B, expected Content-Length={expected_len} B"
            )
        return b"".join(chunks)

    def fetch_json(self, filename: str) -> Any:
        return json.loads(self.fetch_bytes(filename).decode("utf-8"))

    def download_to_path(self, filename: str, dst: str | Path) -> tuple[int, str]:
        """Stream a remote file atomically to `dst` and return `(nbytes, sha256)`."""
        if self._closed:
            raise RuntimeError("DirectHttpShardStreamer is closed")
        target = Path(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        url = self.resolve_url(filename)
        req = self._build_request(url)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        hasher = hashlib.sha256()
        nbytes = 0
        try:
            with self._opener.open(req, timeout=self.timeout_sec) as resp:
                content_len_raw = resp.headers.get("Content-Length")
                expected_len = int(content_len_raw) if (content_len_raw and content_len_raw.isdigit()) else None
                with tmp.open("wb") as fp:
                    while True:
                        blk = resp.read(self.chunk_bytes)
                        if not blk:
                            break
                        fp.write(blk)
                        hasher.update(blk)
                        nbytes += len(blk)
            if expected_len is not None and nbytes != expected_len:
                raise IOError(
                    f"Truncated HTTP download for {filename!r}: got {nbytes} B, expected Content-Length={expected_len} B"
                )
            os.replace(tmp, target)
            return nbytes, hasher.hexdigest()
        finally:
            if tmp.exists():
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    @contextmanager
    def stream_shard(self, filename: str) -> Iterator[Path]:
        """Download `filename` to a real ephemeral file in `self.temp_dir` and unlink it on exit."""
        if self._closed:
            raise RuntimeError("DirectHttpShardStreamer is closed")
        safe_name = Path(filename).name
        local_path = self.temp_dir / f"{uuid.uuid4().hex}_{safe_name}"
        self._active_files.add(local_path)
        nbytes = 0
        try:
            nbytes, _sha = self.download_to_path(filename, local_path)
            if local_path.is_symlink():
                raise RuntimeError(f"Refusing symlink in DirectHttpShardStreamer: {local_path}")
            self.files_streamed += 1
            self.total_bytes_downloaded += nbytes
            yield local_path
        finally:
            self._active_files.discard(local_path)
            if local_path.exists() or local_path.is_symlink():
                try:
                    sz = local_path.stat().st_size if not local_path.is_symlink() else 0
                except OSError:
                    sz = 0
                try:
                    os.unlink(local_path)
                    self.total_bytes_unlinked += sz
                except OSError:
                    pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        for p in list(self._active_files):
            try:
                if p.exists() or p.is_symlink():
                    sz = p.stat().st_size if not p.is_symlink() else 0
                    os.unlink(p)
                    self.total_bytes_unlinked += sz
            except OSError:
                pass
        self._active_files.clear()
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def __enter__(self) -> DirectHttpShardStreamer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 4. Fail-Closed `pack_manifest.json` Atomic Checkpoint + `--resume`
# ---------------------------------------------------------------------------


class PackResumeMismatchError(ValueError):
    """Raised when `--resume` detects incompatible schema, preset, source, or pack options."""


class PackResumeIntegrityError(ValueError):
    """Raised when `--resume` detects a missing, resized, or SHA-256 corrupted shard."""


@dataclass
class PackShardRecord:
    """Verified on-disk record for a single completed checkpoint section/layer shard."""

    shard_file: str
    byte_size: int
    sha256: str
    tensor_keys: list[str] = field(default_factory=list)
    tensor_payload_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_file": self.shard_file,
            "byte_size": int(self.byte_size),
            "sha256": self.sha256,
            "tensor_keys": list(self.tensor_keys),
            "tensor_payload_bytes": int(self.tensor_payload_bytes),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PackShardRecord:
        if not isinstance(raw, Mapping):
            raise PackResumeMismatchError(f"Malformed shard record in manifest: {raw!r}")
        for req in ("shard_file", "byte_size", "sha256", "tensor_keys"):
            if req not in raw:
                raise PackResumeMismatchError(f"Missing required field {req!r} in shard record")
        sf = _validate_rel_shard_name(str(raw["shard_file"]))
        bs = int(raw["byte_size"])
        sha = str(raw["sha256"])
        if bs <= 0 or len(sha) != 64:
            raise PackResumeIntegrityError(
                f"Invalid byte_size ({bs}) or sha256 ({sha!r}) for shard {sf!r}"
            )
        tkeys = [str(k) for k in raw["tensor_keys"]]
        return cls(
            shard_file=sf,
            byte_size=bs,
            sha256=sha,
            tensor_keys=tkeys,
            tensor_payload_bytes=int(raw.get("tensor_payload_bytes", 0)),
        )


@dataclass
class PackManifest:
    """Fail-closed resumable checkpoint manifest persisted atomically as `pack_manifest.json`."""

    schema_version: int
    preset: str
    source_repo: str
    source_revision: str
    config_sha256: str
    num_layers: int
    pack_options: dict[str, Any] = field(default_factory=dict)
    completed_layers: dict[int, PackShardRecord] = field(default_factory=dict)
    completed_aux: dict[str, PackShardRecord] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    finalized: bool = False
    updated_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "preset": str(self.preset),
            "source_repo": str(self.source_repo),
            "source_revision": str(self.source_revision),
            "config_sha256": str(self.config_sha256),
            "num_layers": int(self.num_layers),
            "pack_options": dict(self.pack_options),
            "completed_layers": {
                str(li): rec.to_dict() for li, rec in sorted(self.completed_layers.items())
            },
            "completed_aux": {
                k: rec.to_dict() for k, rec in sorted(self.completed_aux.items())
            },
            "extra": dict(self.extra),
            "finalized": bool(self.finalized),
            "updated_at_utc": self.updated_at_utc or datetime.now(timezone.utc).isoformat(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PackManifest:
        if not isinstance(raw, Mapping):
            raise PackResumeMismatchError("pack_manifest.json must contain a JSON object")
        sv = raw.get("schema_version")
        if sv != PACK_MANIFEST_SCHEMA_VERSION:
            raise PackResumeMismatchError(
                f"Unsupported pack_manifest schema_version={sv!r}; expected {PACK_MANIFEST_SCHEMA_VERSION}"
            )
        for req in ("preset", "source_repo", "source_revision", "config_sha256", "num_layers", "pack_options"):
            if req not in raw:
                raise PackResumeMismatchError(f"pack_manifest.json missing required field {req!r}")
        if not isinstance(raw["pack_options"], Mapping):
            raise PackResumeMismatchError("pack_manifest.json pack_options must be an object")

        layers_raw = raw.get("completed_layers") or {}
        if not isinstance(layers_raw, Mapping):
            raise PackResumeMismatchError("pack_manifest.json completed_layers must be an object")
        layers: dict[int, PackShardRecord] = {}
        for k, v in layers_raw.items():
            layers[int(k)] = PackShardRecord.from_dict(v)

        aux_raw = raw.get("completed_aux") or {}
        if not isinstance(aux_raw, Mapping):
            raise PackResumeMismatchError("pack_manifest.json completed_aux must be an object")
        aux: dict[str, PackShardRecord] = {}
        for k, v in aux_raw.items():
            aux[str(k)] = PackShardRecord.from_dict(v)

        return cls(
            schema_version=int(sv),
            preset=str(raw["preset"]),
            source_repo=str(raw["source_repo"]),
            source_revision=str(raw["source_revision"]),
            config_sha256=str(raw["config_sha256"]),
            num_layers=int(raw["num_layers"]),
            pack_options=dict(raw["pack_options"]),
            completed_layers=layers,
            completed_aux=aux,
            extra=dict(raw.get("extra") or {}),
            finalized=bool(raw.get("finalized", False)),
            updated_at_utc=str(raw.get("updated_at_utc", "")),
        )


def save_pack_manifest_atomic(output_dir: str | Path, manifest: PackManifest) -> Path:
    """Atomically persist `pack_manifest.json` using temp file + fsync + `os.replace`."""
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    manifest.updated_at_utc = datetime.now(timezone.utc).isoformat()
    dst = odir / PACK_MANIFEST_FILENAME
    tmp = odir / f".{PACK_MANIFEST_FILENAME}.{uuid.uuid4().hex}.tmp"
    payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return dst


def verify_shard_record(output_dir: str | Path, rec: PackShardRecord) -> None:
    """Fail closed if a recorded shard is missing, escapes `output_dir`, resized, or corrupted."""
    odir = Path(output_dir).resolve()
    clean_name = _validate_rel_shard_name(rec.shard_file)
    p = (odir / clean_name).resolve()
    if os.path.commonpath([str(odir), str(p)]) != str(odir):
        raise PackResumeIntegrityError(f"Shard path escapes output_dir: {rec.shard_file!r}")
    if not p.is_file():
        raise PackResumeIntegrityError(f"Missing resumed shard file: {p}")
    actual_size = int(p.stat().st_size)
    if actual_size != int(rec.byte_size):
        raise PackResumeIntegrityError(
            f"Byte-size mismatch for resumed shard {clean_name}: got {actual_size}, expected {rec.byte_size}"
        )
    actual_sha = compute_file_sha256(p)
    if actual_sha != rec.sha256:
        raise PackResumeIntegrityError(
            f"SHA-256 mismatch for resumed shard {clean_name}: got {actual_sha}, expected {rec.sha256}"
        )


def load_and_validate_pack_manifest_for_resume(
    output_dir: str | Path,
    *,
    expected_preset: str,
    expected_source_repo: str,
    expected_source_revision: str,
    expected_config_sha256: str,
    expected_num_layers: int,
    expected_pack_options: Mapping[str, Any],
) -> PackManifest:
    """Load `pack_manifest.json` and fail closed on ANY metadata mismatch or shard corruption."""
    odir = Path(output_dir)
    mp = odir / PACK_MANIFEST_FILENAME
    if not mp.is_file():
        raise FileNotFoundError(f"Cannot --resume: missing {mp}")
    try:
        raw = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PackResumeMismatchError(f"Corrupt JSON in {mp}: {exc}") from exc

    manifest = PackManifest.from_dict(raw)

    checks = (
        ("preset", manifest.preset, str(expected_preset)),
        ("source_repo", manifest.source_repo, str(expected_source_repo)),
        ("source_revision", manifest.source_revision, str(expected_source_revision)),
        ("config_sha256", manifest.config_sha256, str(expected_config_sha256)),
        ("num_layers", manifest.num_layers, int(expected_num_layers)),
        ("pack_options", manifest.pack_options, dict(expected_pack_options)),
    )
    for field_name, got_val, exp_val in checks:
        if got_val != exp_val:
            raise PackResumeMismatchError(
                f"Cannot --resume: {field_name} mismatch (manifest={got_val!r} != requested={exp_val!r})"
            )

    for li, rec in sorted(manifest.completed_layers.items()):
        if li < 0 or li >= int(expected_num_layers):
            raise PackResumeMismatchError(
                f"Manifest layer index {li} out of bounds for num_layers={expected_num_layers}"
            )
        verify_shard_record(odir, rec)
    for _aux_k, rec in sorted(manifest.completed_aux.items()):
        verify_shard_record(odir, rec)

    return manifest


# ---------------------------------------------------------------------------
# 5. Family Split Hooks, Safetensors-to-Module Bijection, Reversible
#    Zero-Probe & <= 16 MiB Streaming BF16 Max-Abs (`fs-2d07`)
# ---------------------------------------------------------------------------

DEFAULT_BF16_SCAN_CHUNK_BYTES: int = 4 * 1024 * 1024
MAX_BF16_SCAN_CHUNK_BYTES: int = 4 * 1024 * 1024  # keeps peak scratch + mask <= 16 MiB (even on NaN/Inf)
MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024

_LAYER_INDEX_RE = re.compile(r"^(?:(?:model\.language_model|language_model\.model|language_model|model)\.)?layers\.(\d+)\.")
_MTP_LAYER_INDEX_RE = re.compile(r"^(?:(?:model|language_model)\.)?mtp\.layers\.(\d+)\.")
_QWEN3_Q_PROJ_RE = re.compile(
    r"^((?:(?:mtp\.)?layers\.\d+\.)?self_attn)\.q_proj(?:\.(weight|bias|scales|biases|weight_scale_inv))?$"
)
_EXPERTS_UNFUSED_RE = re.compile(
    r"^((?:mtp\.)?layers\.\d+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)"
    r"(?:\.(weight|scales|biases|weight_scale_inv|bias))?$"
)
_EXPERTS_FUSED_RE = re.compile(
    r"^((?:mtp\.)?layers\.\d+\.mlp)\.experts\.(gate_up_proj|down_proj)"
    r"(?:\.(weight|scales|biases|weight_scale_inv|bias))?$"
)
_SWITCH_FUSED_GU_RE = re.compile(
    r"^((?:mtp\.)?layers\.\d+\.mlp)\.switch_mlp\.gate_up_proj"
    r"(?:\.(weight|scales|biases|weight_scale_inv|bias))?$"
)
_DENSE_FUSED_GU_RE = re.compile(
    r"^((?:mtp\.)?layers\.\d+\.mlp)\.gate_up_proj"
    r"(?:\.(weight|scales|biases|weight_scale_inv|bias))?$"
)
_VALID_SPLIT_KINDS: frozenset[str] = frozenset(
    {
        "identity",
        "slice",
        "slice_first_half",
        "slice_second_half",
        "head_interleaved_query",
        "head_interleaved_gate",
        "expert_slice",
    }
)
_NP_TO_ST_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype(np.bool_): "BOOL",
    np.dtype("<u1"): "U8",
    np.dtype("<i1"): "I8",
    np.dtype("<u2"): "U16",
    np.dtype("<i2"): "I16",
    np.dtype("<f2"): "F16",
    np.dtype("<u4"): "U32",
    np.dtype("<i4"): "I32",
    np.dtype("<f4"): "F32",
    np.dtype("<u8"): "U64",
    np.dtype("<i8"): "I64",
    np.dtype("<f8"): "F64",
}


@dataclass(frozen=True)
class SplitRule:
    """Declarative mapping from one source tensor slice to one runtime target key."""

    target_key: str
    shape: tuple[int, ...] | None = None
    kind: str = "identity"
    axis: int = 0
    start: int | None = None
    stop: int | None = None
    head_dim: int | None = None
    expert_index: int | None = None
    schema: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target_key, str) or not self.target_key:
            raise ValueError(f"SplitRule.target_key must be a non-empty string, got {self.target_key!r}")
        if self.kind not in _VALID_SPLIT_KINDS:
            raise ValueError(f"Unsupported SplitRule.kind {self.kind!r}; expected one of {sorted(_VALID_SPLIT_KINDS)}")
        if self.kind == "expert_slice":
            if isinstance(self.expert_index, bool) or not isinstance(self.expert_index, int) or self.expert_index < 0:
                raise ValueError(
                    f"expert_slice SplitRule requires non-negative int expert_index, got {self.expert_index!r}"
                )
        if self.kind in ("head_interleaved_query", "head_interleaved_gate"):
            if isinstance(self.head_dim, bool) or not isinstance(self.head_dim, int) or self.head_dim <= 0:
                raise ValueError(
                    f"{self.kind} SplitRule requires positive int head_dim, got {self.head_dim!r}"
                )


FamilySplitHook = Callable[[str, tuple[int, ...] | None, str | None], Sequence[SplitRule] | None]


def _strip_common_model_prefixes(key: str) -> str:
    """Strip standard HF/MLX wrapper prefixes while preserving ``mtp.`` and unifying ``visual.``."""
    out = key
    while out.startswith(("model.language_model.", "language_model.model.", "language_model.", "model.")):
        if out.startswith("model.language_model."):
            out = out[len("model.language_model.") :]
        elif out.startswith("language_model.model."):
            out = out[len("language_model.model.") :]
        elif out.startswith("language_model."):
            out = out[len("language_model.") :]
        else:
            out = out[len("model.") :]
    if out.startswith("vision_tower."):
        out = "visual." + out[len("vision_tower.") :]
    return out


def _half_split_shapes(
    key: str,
    shape: tuple[int, ...] | None,
    axis: int,
    *,
    required_ndim: int | None = None,
) -> tuple[tuple[int, ...] | None, int | None]:
    if shape is None:
        return None, None
    if required_ndim is not None and len(shape) != required_ndim:
        raise ValueError(f"Expected {required_ndim}D tensor for {key!r}, got shape {shape}")
    if axis < 0:
        axis += len(shape)
    if axis < 0 or axis >= len(shape):
        raise ValueError(f"Split axis {axis} out of bounds for {key!r} shape {shape}")
    dim = int(shape[axis])
    if dim % 2 != 0:
        raise ValueError(f"Cannot bisect odd axis {axis} (size={dim}) of {key!r} shape {shape}")
    half = dim // 2
    out_shape = tuple(half if i == axis else int(d) for i, d in enumerate(shape))
    return out_shape, half


def make_qwen3_split_hook(*, head_dim: int | None = None) -> FamilySplitHook:
    """Create a Qwen3/Qwen3.5 split hook splitting ``self_attn.q_proj`` into query & gate.

    When ``head_dim`` is ``None``, splits contiguously along axis 0 (``[0:N/2]``,
    ``[N/2:N]``). When ``head_dim`` is given, splits Qwen3.5's interleaved
    ``[num_q_heads, 2, head_dim, ...]`` row layout (matching ``permute_q_proj_rows_to_q_gate``).
    """
    if head_dim is not None:
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError(f"head_dim must be a positive int, got {head_dim!r}")

    def _hook(
        key: str,
        shape: tuple[int, ...] | None,
        _dtype: str | None,
    ) -> tuple[SplitRule, ...]:
        canon = _strip_common_model_prefixes(key)
        m = _QWEN3_Q_PROJ_RE.match(canon)
        if not m:
            return (SplitRule(target_key=canon, shape=shape, kind="identity", schema="qwen3"),)
        stem, field_name = m.group(1), m.group(2)
        suf = f".{field_name}" if field_name else ""
        half_shape, half = _half_split_shapes(key, shape, axis=0)
        if head_dim is not None:
            if shape is not None and (shape[0] % (2 * head_dim) != 0):
                raise ValueError(
                    f"q_proj {key!r} leading dim {shape[0]} is not divisible by 2*head_dim={2 * head_dim}"
                )
            return (
                SplitRule(
                    target_key=f"{stem}.q_proj_query{suf}",
                    shape=half_shape,
                    kind="head_interleaved_query",
                    axis=0,
                    head_dim=head_dim,
                    schema="qwen3_q_gate_interleaved",
                ),
                SplitRule(
                    target_key=f"{stem}.q_proj_gate{suf}",
                    shape=half_shape,
                    kind="head_interleaved_gate",
                    axis=0,
                    head_dim=head_dim,
                    schema="qwen3_q_gate_interleaved",
                ),
            )
        return (
            SplitRule(
                target_key=f"{stem}.q_proj_query{suf}",
                shape=half_shape,
                kind="slice_first_half" if half is None else "slice",
                axis=0,
                start=0 if half is not None else None,
                stop=half,
                schema="qwen3_q_gate_chunked",
            ),
            SplitRule(
                target_key=f"{stem}.q_proj_gate{suf}",
                shape=half_shape,
                kind="slice_second_half" if half is None else "slice",
                axis=0,
                start=half,
                stop=(2 * half) if half is not None else None,
                schema="qwen3_q_gate_chunked",
            ),
        )

    return _hook


def make_qwen4_split_hook(*, stack_unfused_experts: bool = True) -> FamilySplitHook:
    """Create a Qwen4 split hook unifying all 3 incompatible checkpoint key schemas.

    1. **BF16 fused** (Wave 0B verified, no ``.weight`` suffix, no transpose):
       - ``...mlp.experts.gate_up_proj`` ``(E, 2*I, H)`` -> ``...mlp.switch_mlp.gate_proj.weight``
         (``[:, 0:I, :]``) and ``...mlp.switch_mlp.up_proj.weight`` (``[:, I:2*I, :]``).
       - ``...mlp.experts.down_proj`` ``(E, H, I)`` -> ``...mlp.switch_mlp.down_proj.weight`` as-is.
    2. **FP8 unfused**:
       - ``...mlp.experts.{e}.{gate,up,down}_proj.{weight,weight_scale_inv,...}`` ->
         stacked ``...mlp.switch_mlp.{proj}.{field}`` (with contiguous ``0..E-1`` check when
         ``stack_unfused_experts=True``), or 1:1 normalized per-expert key when ``False``.
    3. **MLX ``oQ4e-mtp``**:
       - ``language_model.model.layers.{i}.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}``
         -> ``layers.{i}.mlp.switch_mlp.{proj}.{field}`` (and strips ``model.language_model.``,
         ``language_model.model.``, ``language_model.``, ``model.``, mapping ``vision_tower.``
         -> ``visual.`` while preserving ``mtp.``).
    """

    def _hook(
        key: str,
        shape: tuple[int, ...] | None,
        _dtype: str | None,
    ) -> tuple[SplitRule, ...]:
        canon = _strip_common_model_prefixes(key)
        is_mtp = canon.startswith("mtp.")
        schema_pfx = "qwen4_mtp_" if is_mtp else "qwen4_"

        m_fused = _EXPERTS_FUSED_RE.match(canon)
        if m_fused:
            stem, proj, field_name = m_fused.group(1), m_fused.group(2), m_fused.group(3)
            field = field_name or "weight"
            if proj == "down_proj":
                if shape is not None and len(shape) != 3:
                    raise ValueError(f"Expected 3D (E, H, I) for {key!r}, got shape {shape}")
                return (
                    SplitRule(
                        target_key=f"{stem}.switch_mlp.down_proj.{field}",
                        shape=shape,
                        kind="identity",
                        schema=f"{schema_pfx}bf16_fused",
                    ),
                )
            half_shape, half = _half_split_shapes(key, shape, axis=1, required_ndim=3)
            return (
                SplitRule(
                    target_key=f"{stem}.switch_mlp.gate_proj.{field}",
                    shape=half_shape,
                    kind="slice_first_half" if half is None else "slice",
                    axis=1,
                    start=0 if half is not None else None,
                    stop=half,
                    schema=f"{schema_pfx}bf16_fused",
                ),
                SplitRule(
                    target_key=f"{stem}.switch_mlp.up_proj.{field}",
                    shape=half_shape,
                    kind="slice_second_half" if half is None else "slice",
                    axis=1,
                    start=half,
                    stop=(2 * half) if half is not None else None,
                    schema=f"{schema_pfx}bf16_fused",
                ),
            )

        m_sw_gu = _SWITCH_FUSED_GU_RE.match(canon)
        if m_sw_gu:
            stem, field_name = m_sw_gu.group(1), m_sw_gu.group(2)
            field = field_name or "weight"
            half_shape, half = _half_split_shapes(key, shape, axis=1, required_ndim=3)
            return (
                SplitRule(
                    target_key=f"{stem}.switch_mlp.gate_proj.{field}",
                    shape=half_shape,
                    kind="slice_first_half" if half is None else "slice",
                    axis=1,
                    start=0 if half is not None else None,
                    stop=half,
                    schema=f"{schema_pfx}switch_mlp_fused",
                ),
                SplitRule(
                    target_key=f"{stem}.switch_mlp.up_proj.{field}",
                    shape=half_shape,
                    kind="slice_second_half" if half is None else "slice",
                    axis=1,
                    start=half,
                    stop=(2 * half) if half is not None else None,
                    schema=f"{schema_pfx}switch_mlp_fused",
                ),
            )

        m_unfused = _EXPERTS_UNFUSED_RE.match(canon)
        if m_unfused:
            stem, eid_s, proj, field_name = (
                m_unfused.group(1),
                m_unfused.group(2),
                m_unfused.group(3),
                m_unfused.group(4),
            )
            field = field_name or "weight"
            if stack_unfused_experts:
                return (
                    SplitRule(
                        target_key=f"{stem}.switch_mlp.{proj}.{field}",
                        shape=shape,
                        kind="expert_slice",
                        axis=0,
                        expert_index=int(eid_s),
                        schema=f"{schema_pfx}fp8_unfused",
                    ),
                )
            return (
                SplitRule(
                    target_key=f"{stem}.experts.{int(eid_s)}.{proj}.{field}",
                    shape=shape,
                    kind="identity",
                    schema=f"{schema_pfx}fp8_unfused",
                ),
            )

        if canon.startswith(("visual.", "vision_model.")):
            schema = "qwen4_visual"
        elif ".mlp.switch_mlp." in canon and (canon.startswith("layers.") or is_mtp):
            schema = f"{schema_pfx}mlx_switch_mlp"
        else:
            schema = f"{schema_pfx}common"
        return (SplitRule(target_key=canon, shape=shape, kind="identity", schema=schema),)

    return _hook


def _gemma4_split_hook(
    key: str,
    shape: tuple[int, ...] | None,
    _dtype: str | None,
) -> tuple[SplitRule, ...]:
    """Normalize Gemma-4 ``switch_mlp`` / ``gate_up_proj`` / ``q_proj`` checkpoint keys."""
    canon = _strip_common_model_prefixes(key)

    m_fused = _EXPERTS_FUSED_RE.match(canon)
    if m_fused:
        stem, proj, field_name = m_fused.group(1), m_fused.group(2), m_fused.group(3)
        field = field_name or "weight"
        if proj == "down_proj":
            return (
                SplitRule(
                    target_key=f"{stem}.switch_mlp.down_proj.{field}",
                    shape=shape,
                    kind="identity",
                    schema="gemma4_switch_mlp",
                ),
            )
        half_shape, half = _half_split_shapes(key, shape, axis=1, required_ndim=3)
        return (
            SplitRule(
                target_key=f"{stem}.switch_mlp.gate_proj.{field}",
                shape=half_shape,
                kind="slice_first_half" if half is None else "slice",
                axis=1,
                start=0 if half is not None else None,
                stop=half,
                schema="gemma4_switch_mlp",
            ),
            SplitRule(
                target_key=f"{stem}.switch_mlp.up_proj.{field}",
                shape=half_shape,
                kind="slice_second_half" if half is None else "slice",
                axis=1,
                start=half,
                stop=(2 * half) if half is not None else None,
                schema="gemma4_switch_mlp",
            ),
        )

    m_sw_gu = _SWITCH_FUSED_GU_RE.match(canon)
    if m_sw_gu:
        stem, field_name = m_sw_gu.group(1), m_sw_gu.group(2)
        field = field_name or "weight"
        half_shape, half = _half_split_shapes(key, shape, axis=1, required_ndim=3)
        return (
            SplitRule(
                target_key=f"{stem}.switch_mlp.gate_proj.{field}",
                shape=half_shape,
                kind="slice_first_half" if half is None else "slice",
                axis=1,
                start=0 if half is not None else None,
                stop=half,
                schema="gemma4_switch_mlp",
            ),
            SplitRule(
                target_key=f"{stem}.switch_mlp.up_proj.{field}",
                shape=half_shape,
                kind="slice_second_half" if half is None else "slice",
                axis=1,
                start=half,
                stop=(2 * half) if half is not None else None,
                schema="gemma4_switch_mlp",
            ),
        )

    m_dense_gu = _DENSE_FUSED_GU_RE.match(canon)
    if m_dense_gu:
        stem, field_name = m_dense_gu.group(1), m_dense_gu.group(2)
        field = field_name or "weight"
        half_shape, half = _half_split_shapes(key, shape, axis=0)
        return (
            SplitRule(
                target_key=f"{stem}.gate_proj.{field}",
                shape=half_shape,
                kind="slice_first_half" if half is None else "slice",
                axis=0,
                start=0 if half is not None else None,
                stop=half,
                schema="gemma4_dense_gate_up",
            ),
            SplitRule(
                target_key=f"{stem}.up_proj.{field}",
                shape=half_shape,
                kind="slice_second_half" if half is None else "slice",
                axis=0,
                start=half,
                stop=(2 * half) if half is not None else None,
                schema="gemma4_dense_gate_up",
            ),
        )

    m_unfused = _EXPERTS_UNFUSED_RE.match(canon)
    if m_unfused:
        stem, eid_s, proj, field_name = (
            m_unfused.group(1),
            m_unfused.group(2),
            m_unfused.group(3),
            m_unfused.group(4),
        )
        field = field_name or "weight"
        return (
            SplitRule(
                target_key=f"{stem}.switch_mlp.{proj}.{field}",
                shape=shape,
                kind="expert_slice",
                axis=0,
                expert_index=int(eid_s),
                schema="gemma4_experts_unfused",
            ),
        )

    return (SplitRule(target_key=canon, shape=shape, kind="identity", schema="gemma4"),)


_FAMILY_SPLIT_HOOKS: dict[str, FamilySplitHook] = {
    "qwen3": make_qwen3_split_hook(head_dim=None),
    "qwen4": make_qwen4_split_hook(stack_unfused_experts=True),
    "gemma4": _gemma4_split_hook,
}


def register_family_split_hook(
    family: str,
    hook: FamilySplitHook,
    *,
    overwrite: bool = False,
) -> None:
    """Register a model-family safetensors split/normalization hook by normalized name."""
    if not isinstance(family, str) or not family.strip():
        raise ValueError(f"family must be a non-empty string, got {family!r}")
    if not callable(hook):
        raise TypeError(f"hook must be callable, got {type(hook).__name__}")
    key = family.strip().lower()
    if key in _FAMILY_SPLIT_HOOKS and not overwrite:
        raise ValueError(
            f"Split hook for family {key!r} is already registered; pass overwrite=True to replace"
        )
    _FAMILY_SPLIT_HOOKS[key] = hook


def default_family_split_hook(family: str) -> FamilySplitHook | None:
    """Look up the registered split hook for ``family``, returning ``None`` if absent."""
    if not isinstance(family, str) or not family.strip():
        return None
    return _FAMILY_SPLIT_HOOKS.get(family.strip().lower())


def _is_mlx_obj(obj: Any) -> bool:
    return type(obj).__module__.startswith("mlx.")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`json.loads` `object_pairs_hook` rejecting duplicate keys in headers/manifests."""
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key {k!r}")
        obj[k] = v
    return obj


def _scan_safetensors_file_strict(path: Path) -> dict[str, TensorLocation]:
    """Scan one `.safetensors` shard, rejecting malformed JSON, bounds, or overlapping ranges."""
    if not path.is_file():
        raise ValueError(f"Missing safetensors shard file: {path}")
    file_size = int(path.stat().st_size)
    if file_size < 8:
        raise ValueError(f"Truncated safetensors file ({file_size} B): {path}")
    try:
        with path.open("rb") as fp:
            raw_len = fp.read(8)
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
                raise ValueError(
                    f"Malformed safetensors header length {hdr_len} exceeds "
                    f"max {MAX_SAFETENSORS_HEADER_BYTES} B in {path}"
                )
            if hdr_len == 0 or (8 + hdr_len) > file_size:
                raise ValueError(
                    f"Malformed safetensors header length {hdr_len} for {file_size} B file {path}"
                )
            hdr_bytes = fp.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise ValueError(f"Truncated safetensors header in {path}")
            hdr = json.loads(
                hdr_bytes.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_json_keys,
            )
    except (json.JSONDecodeError, UnicodeDecodeError, struct.error, OSError) as exc:
        raise ValueError(f"Malformed safetensors header in {path}: {exc}") from exc
    except ValueError:
        raise

    if not isinstance(hdr, dict):
        raise ValueError(f"Malformed safetensors header in {path}: root must be a JSON object")
    base = 8 + int(hdr_len)
    payload_size = file_size - base
    locations: dict[str, TensorLocation] = {}
    intervals: list[tuple[int, int, str]] = []
    zero_offsets: list[tuple[int, str]] = []
    for k, info in hdr.items():
        if k == "__metadata__":
            if info is not None and not isinstance(info, Mapping):
                raise ValueError(f"Malformed __metadata__ in {path}: must be a JSON object")
            continue
        if not isinstance(k, str) or not k or not isinstance(info, Mapping):
            raise ValueError(f"Malformed tensor entry {k!r} in {path}")
        for req in ("dtype", "shape", "data_offsets"):
            if req not in info:
                raise ValueError(f"Tensor entry {k!r} missing required field {req!r} in {path}")
        dt = str(info["dtype"])
        if dt not in SAFETENSORS_DTYPE_ITEMSIZE:
            raise ValueError(f"Unsupported safetensors dtype {dt!r} for {k!r} in {path}")
        raw_shape = info["shape"]
        if not isinstance(raw_shape, list) or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in raw_shape
        ):
            raise ValueError(f"Malformed shape {raw_shape!r} for {k!r} in {path}")
        shape = tuple(int(d) for d in raw_shape)
        raw_off = info["data_offsets"]
        if (
            not isinstance(raw_off, list)
            or len(raw_off) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in raw_off)
        ):
            raise ValueError(f"Malformed data_offsets {raw_off!r} for {k!r} in {path}")
        b0, b1 = int(raw_off[0]), int(raw_off[1])
        if b0 < 0 or b1 < b0 or b1 > payload_size:
            raise ValueError(
                f"Out-of-bounds data_offsets [{b0}, {b1}] (payload={payload_size}) for {k!r} in {path}"
            )
        expected = int(math.prod(shape)) * SAFETENSORS_DTYPE_ITEMSIZE[dt]
        if (b1 - b0) != expected:
            raise ValueError(f"Byte size mismatch for {k!r} in {path}: {b1 - b0} != {expected}")
        if b1 > b0:
            intervals.append((b0, b1, k))
        else:
            zero_offsets.append((b0, k))
        locations[k] = TensorLocation(
            shard=path,
            key=k,
            dtype=dt,
            shape=shape,
            data_start=base + b0,
            data_end=base + b1,
        )

    intervals.sort(key=lambda item: (item[0], item[1]))
    for i in range(1, len(intervals)):
        prev_b0, prev_b1, prev_k = intervals[i - 1]
        cur_b0, cur_b1, cur_k = intervals[i]
        if cur_b0 < prev_b1:
            raise ValueError(
                f"Overlapping data_offsets in {path}: {prev_k!r} [{prev_b0},{prev_b1}] "
                f"vs {cur_k!r} [{cur_b0},{cur_b1}]"
            )
    if zero_offsets and intervals:
        starts = [iv[0] for iv in intervals]
        for zoff, zk in zero_offsets:
            pos = bisect.bisect_right(starts, zoff) - 1
            if pos >= 0:
                eb0, eb1, ek = intervals[pos]
                if eb0 < zoff < eb1:
                    raise ValueError(
                        f"Zero-length tensor {zk!r} offset [{zoff},{zoff}] lies strictly inside "
                        f"{ek!r} [{eb0},{eb1}] in {path}"
                    )
    if not locations:
        raise ValueError(f"Malformed safetensors shard {path}: contains zero tensors")
    return locations


def _load_bijection_sources(
    source_tensors: Mapping[str, Any] | str | Path,
) -> dict[str, tuple[tuple[int, ...] | None, str | None, Any]]:
    """Normalize bijection sources to ``{key: (shape_or_None, dtype_or_None, payload_or_None)}``."""
    if isinstance(source_tensors, (str, Path)):
        p = Path(source_tensors)
        if not p.exists():
            raise ValueError(f"Source path does not exist: {p}")
        if p.is_file():
            if p.suffix == ".json":
                try:
                    raw_idx = json.loads(
                        p.read_text(encoding="utf-8"),
                        object_pairs_hook=_reject_duplicate_json_keys,
                    )
                except Exception as exc:
                    raise ValueError(f"Malformed index JSON {p}: {exc}") from exc
                if not isinstance(raw_idx, Mapping) or not isinstance(raw_idx.get("weight_map"), Mapping):
                    raise ValueError(f"Malformed index JSON {p}: missing weight_map object")
                wm = raw_idx["weight_map"]
                if not wm:
                    raise ValueError(f"Malformed index JSON {p}: empty weight_map")
                out: dict[str, tuple[tuple[int, ...] | None, str | None, Any]] = {}
                for k, sname in wm.items():
                    if not isinstance(k, str) or not k:
                        raise ValueError(f"Malformed tensor key {k!r} in {p}")
                    _validate_rel_shard_name(str(sname))
                    out[k] = (None, None, None)
                return out
            locs = _scan_safetensors_file_strict(p)
            return {k: (loc.shape, loc.dtype, loc) for k, loc in locs.items()}
        index_path = p / "model.safetensors.index.json"
        if index_path.exists():
            try:
                raw_idx = json.loads(
                    index_path.read_text(encoding="utf-8"),
                    object_pairs_hook=_reject_duplicate_json_keys,
                )
            except Exception as exc:
                raise ValueError(f"Malformed index JSON {index_path}: {exc}") from exc
            if not isinstance(raw_idx, Mapping) or not isinstance(raw_idx.get("weight_map"), Mapping):
                raise ValueError(f"Malformed index JSON {index_path}: missing weight_map object")
            wm = raw_idx["weight_map"]
            if not wm:
                raise ValueError(f"Malformed index JSON {index_path}: empty weight_map")
            clean_wm: dict[str, str] = {}
            shard_names: list[str] = []
            seen_shards: set[str] = set()
            for k, sname in wm.items():
                if not isinstance(k, str) or not k or not isinstance(sname, str):
                    raise ValueError(f"Malformed weight_map entry ({k!r}: {sname!r}) in {index_path}")
                cs = _validate_rel_shard_name(sname)
                clean_wm[k] = cs
                if cs not in seen_shards:
                    seen_shards.add(cs)
                    shard_names.append(cs)
            all_locs: dict[str, tuple[tuple[int, ...] | None, str | None, Any]] = {}
            for sname in shard_names:
                shard_locs = _scan_safetensors_file_strict(p / sname)
                for k, loc in shard_locs.items():
                    if k in all_locs:
                        raise ValueError(f"Duplicate tensor key {k!r} across shards in {p}")
                    if k not in clean_wm:
                        raise ValueError(f"Unindexed tensor key {k!r} found in shard {sname!r}")
                    if clean_wm[k] != sname:
                        raise ValueError(
                            f"Index weight_map mismatch for {k!r}: listed in {clean_wm[k]!r}, found in {sname!r}"
                        )
                    all_locs[k] = (loc.shape, loc.dtype, loc)
            missing_indexed = sorted(set(clean_wm.keys()) - set(all_locs.keys()))
            if missing_indexed:
                raise ValueError(
                    f"Index weight_map references tensors absent from shards: {missing_indexed[:10]}"
                )
            return all_locs
        shard_files = sorted(p.glob("*.safetensors"))
        if not shard_files:
            raise ValueError(f"No .safetensors files found in {p}")
        all_locs = {}
        for sf in shard_files:
            for k, loc in _scan_safetensors_file_strict(sf).items():
                if k in all_locs:
                    raise ValueError(f"Duplicate tensor key {k!r} across shards in {p}")
                all_locs[k] = (loc.shape, loc.dtype, loc)
        return all_locs

    if not isinstance(source_tensors, Mapping):
        raise TypeError(f"source_tensors must be a Mapping or path, got {type(source_tensors).__name__}")
    if len(source_tensors) == 0:
        raise ValueError("Malformed source_tensors: mapping is empty")
    out = {}
    for k, val in source_tensors.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"Malformed source tensor key: {k!r}")
        if isinstance(val, TensorLocation):
            out[k] = (tuple(int(d) for d in val.shape), val.dtype, val)
        elif isinstance(val, RawTensor):
            out[k] = (tuple(int(d) for d in val.shape), val.dtype, val)
        elif isinstance(val, np.ndarray):
            dt = _NP_TO_ST_DTYPE.get(val.dtype.newbyteorder("<"))
            out[k] = (tuple(int(d) for d in val.shape), dt, val)
        elif isinstance(val, Mapping):
            raw_sh = val.get("shape")
            sh = tuple(int(d) for d in raw_sh) if raw_sh is not None else None
            dt = str(val["dtype"]) if val.get("dtype") is not None else None
            out[k] = (sh, dt, None)
        elif val is None:
            out[k] = (None, None, None)
        else:
            raise ValueError(f"Unsupported source tensor value for {k!r}: {type(val).__name__}")
    return out


def _inspect_runtime_entry(
    key: str,
    val: Any,
) -> tuple[tuple[int, ...] | None, str | None, Any, str | None]:
    """Return ``(shape, dtype, tensor_obj_or_None, declared_sha256_or_None)`` for a runtime entry."""
    if val is None:
        return None, None, None, None
    # Check `.weight` before `Mapping` so `mlx.nn.Module` (a `dict` subclass, including user
    # subclasses outside `mlx.*`) unwraps as a module, while descriptor `Mapping`s carrying
    # `shape`/`dtype`/`sha256` keys (e.g. `AttrDict`) still parse as metadata mappings.
    is_descriptor_mapping = isinstance(val, Mapping) and any(
        k in val for k in ("shape", "dtype", "sha256")
    )
    if (
        not is_descriptor_mapping
        and hasattr(val, "weight")
        and not isinstance(val, (np.ndarray, RawTensor, TensorLocation))
    ):
        val = val.weight
    if isinstance(val, Mapping):
        raw_sh = val.get("shape")
        sh = tuple(int(d) for d in raw_sh) if raw_sh is not None else None
        dt = str(val["dtype"]) if val.get("dtype") is not None else None
        sha = str(val["sha256"]) if val.get("sha256") is not None else None
        return sh, dt, None, sha
    if isinstance(val, TensorLocation):
        return tuple(int(d) for d in val.shape), val.dtype, val, None
    if isinstance(val, RawTensor):
        return tuple(int(d) for d in val.shape), val.dtype, val, None
    if isinstance(val, np.ndarray):
        dt = _NP_TO_ST_DTYPE.get(val.dtype.newbyteorder("<"))
        return tuple(int(d) for d in val.shape), dt, val, None
    if _is_mlx_obj(val):
        return tuple(int(d) for d in val.shape), None, val, None
    raise ValueError(f"Unsupported runtime module value for {key!r}: {type(val).__name__}")


def _read_exact(fp: Any, nbytes: int, context: str) -> bytes:
    buf = fp.read(nbytes)
    if len(buf) != nbytes:
        raise ValueError(f"Truncated tensor payload for {context}: got {len(buf)} B != {nbytes} B")
    return buf


def _update_hash_from_file_range(
    hasher: Any,
    fp: Any,
    offset: int,
    nbytes: int,
    context: str,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> None:
    fp.seek(offset)
    rem = int(nbytes)
    while rem > 0:
        step = min(rem, chunk_bytes)
        blk = _read_exact(fp, step, context)
        hasher.update(blk)
        rem -= step


def _as_le_item_array(payload: RawTensor | np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, str | None]:
    if isinstance(payload, RawTensor):
        np_dt = np.dtype("<u2") if payload.dtype == "BF16" else SAFETENSORS_NP_DTYPES[payload.dtype]
        arr = np.ascontiguousarray(payload.array.astype(np_dt, copy=False)).reshape(shape)
        return arr, payload.dtype
    le_dt = payload.dtype.newbyteorder("<") if payload.dtype.byteorder == ">" else payload.dtype
    arr = np.ascontiguousarray(payload.astype(le_dt, copy=False)).reshape(shape)
    return arr, _NP_TO_ST_DTYPE.get(arr.dtype.newbyteorder("<"))


def _resolve_rule_slice(rule: SplitRule, shape: tuple[int, ...]) -> tuple[int, int, int]:
    axis = rule.axis if rule.axis >= 0 else rule.axis + len(shape)
    dim = shape[axis]
    if rule.kind == "slice_first_half":
        return axis, 0, dim // 2
    if rule.kind == "slice_second_half":
        return axis, dim // 2, dim
    start = 0 if rule.start is None else int(rule.start)
    stop = dim if rule.stop is None else int(rule.stop)
    if start < 0 or stop < start or stop > dim:
        raise ValueError(f"Slice [{start}:{stop}] out of bounds for axis {axis} dim {dim}")
    return axis, start, stop


def _update_hash_source_rule(
    hasher: Any,
    payload: TensorLocation | RawTensor | np.ndarray,
    shape: tuple[int, ...],
    rule: SplitRule,
    fp_cache: dict[Path, Any],
) -> None:
    """Feed exact little-endian wire bytes of ``payload`` selected by ``rule`` into ``hasher``."""
    if isinstance(payload, TensorLocation):
        itemsize = SAFETENSORS_DTYPE_ITEMSIZE[payload.dtype]
        fp = fp_cache.get(payload.shard)
        if fp is None:
            fp = payload.shard.open("rb")
            fp_cache[payload.shard] = fp
        if rule.kind in ("identity", "expert_slice"):
            _update_hash_from_file_range(hasher, fp, payload.data_start, payload.nbytes, payload.key)
            return
        if rule.kind in ("slice", "slice_first_half", "slice_second_half"):
            axis, start, stop = _resolve_rule_slice(rule, shape)
            outer = int(math.prod(shape[:axis])) if axis > 0 else 1
            inner_bytes = (int(math.prod(shape[axis + 1 :])) if axis + 1 < len(shape) else 1) * itemsize
            stride_bytes = shape[axis] * inner_bytes
            span_bytes = (stop - start) * inner_bytes
            for o in range(outer):
                off = payload.data_start + o * stride_bytes + start * inner_bytes
                _update_hash_from_file_range(hasher, fp, off, span_bytes, payload.key)
            return
        if rule.kind in ("head_interleaved_query", "head_interleaved_gate"):
            assert rule.head_dim is not None
            hd = rule.head_dim
            if shape[0] % (2 * hd) != 0:
                raise ValueError(f"Shape {shape} not divisible by 2*head_dim={2 * hd}")
            n_heads = shape[0] // (2 * hd)
            row_bytes = (int(math.prod(shape[1:])) if len(shape) > 1 else 1) * itemsize
            slab_bytes = hd * row_bytes
            slot = 0 if rule.kind == "head_interleaved_query" else 1
            for h_idx in range(n_heads):
                off = payload.data_start + (2 * h_idx + slot) * slab_bytes
                _update_hash_from_file_range(hasher, fp, off, slab_bytes, payload.key)
            return
        raise ValueError(f"Unsupported SplitRule.kind {rule.kind!r}")

    arr, _ = _as_le_item_array(payload, shape)
    if rule.kind in ("identity", "expert_slice"):
        hasher.update(memoryview(arr))
        return
    if rule.kind in ("slice", "slice_first_half", "slice_second_half"):
        axis, start, stop = _resolve_rule_slice(rule, shape)
        idx = [slice(None)] * arr.ndim
        idx[axis] = slice(start, stop)
        sub = np.ascontiguousarray(arr[tuple(idx)])
        hasher.update(memoryview(sub))
        return
    if rule.kind in ("head_interleaved_query", "head_interleaved_gate"):
        assert rule.head_dim is not None
        hd = rule.head_dim
        if shape[0] % (2 * hd) != 0:
            raise ValueError(f"Shape {shape} not divisible by 2*head_dim={2 * hd}")
        n_heads = shape[0] // (2 * hd)
        reshaped = arr.reshape((n_heads, 2, hd, *shape[1:]))
        slot = 0 if rule.kind == "head_interleaved_query" else 1
        sub = np.ascontiguousarray(reshaped[:, slot].reshape((n_heads * hd, *shape[1:])))
        hasher.update(memoryview(sub))
        return
    raise ValueError(f"Unsupported SplitRule.kind {rule.kind!r}")


def _hash_mlx_array(arr: Any) -> tuple[str, str]:
    """Zero-copy SHA-256 of an `mx.array` via direct `memoryview(raw_mx)` (lazy MLX import)."""
    import mlx.core as mx

    mx.eval(arr)  # guard: allow-eval
    st_dt, np_le_dt, view_u16 = _mlx_wire_dtype_info(mx, arr.dtype)
    raw_mx = arr.view(mx.uint16) if view_u16 else arr
    if sys.byteorder == "little":
        h = hashlib.sha256()
        raw_mv: memoryview | None = None
        byte_mv: memoryview | None = None
        try:
            raw_mv = memoryview(raw_mx)
            if raw_mv.c_contiguous and (
                raw_mv.nbytes == 0 or all(s > 0 for s in raw_mv.strides)
            ):
                if raw_mv.ndim == 0:
                    raw_mv.release()
                    raw_mv = None
                    flat_mx = raw_mx.reshape(-1)
                    mx.eval(flat_mx)  # guard: allow-eval
                    raw_mv = memoryview(flat_mx)
                byte_mv = raw_mv.cast("B")
                h.update(byte_mv)
                return h.hexdigest(), st_dt
        except (TypeError, BufferError):
            pass
        finally:
            if byte_mv is not None:
                byte_mv.release()
            if raw_mv is not None:
                raw_mv.release()
    arr_np = np.ascontiguousarray(np.asarray(raw_mx), dtype=np_le_dt)
    raw_mv2 = memoryview(arr_np.reshape(-1))
    try:
        byte_mv2 = raw_mv2.cast("B")
        try:
            return hashlib.sha256(byte_mv2).hexdigest(), st_dt
        finally:
            byte_mv2.release()
    finally:
        raw_mv2.release()


def _hash_runtime_tensor(
    obj: Any,
    shape: tuple[int, ...] | None,
    fp_cache: dict[Path, Any],
) -> tuple[str, str | None]:
    if isinstance(obj, TensorLocation):
        h = hashlib.sha256()
        fp = fp_cache.get(obj.shard)
        if fp is None:
            fp = obj.shard.open("rb")
            fp_cache[obj.shard] = fp
        _update_hash_from_file_range(h, fp, obj.data_start, obj.nbytes, obj.key)
        return h.hexdigest(), obj.dtype
    if isinstance(obj, (RawTensor, np.ndarray)):
        eff_shape = shape if shape is not None else tuple(int(d) for d in obj.shape)
        arr, dt = _as_le_item_array(obj, eff_shape)
        raw_mv = memoryview(arr.reshape(-1))
        try:
            byte_mv = raw_mv.cast("B")
            try:
                return hashlib.sha256(byte_mv).hexdigest(), dt
            finally:
                byte_mv.release()
        finally:
            raw_mv.release()
    if _is_mlx_obj(obj):
        return _hash_mlx_array(obj)
    raise TypeError(f"Cannot hash runtime object of type {type(obj).__name__}")


def _dtypes_compatible(src_dt: str | None, rt_dt: str | None) -> bool:
    if src_dt is None or rt_dt is None or src_dt == rt_dt:
        return True
    # NumPy has no native BF16/FP8 dtype; callers represent raw wire bit-patterns as U16/U8.
    pair = {src_dt, rt_dt}
    return pair in ({"BF16", "U16"}, {"F8_E4M3", "U8"}, {"F8_E5M2", "U8"})


def _extract_trunk_layer_index(canon_key: str) -> int | None:
    if canon_key.startswith(("mtp.", "visual.", "vision_tower.", "vision_model.")):
        return None
    m = _LAYER_INDEX_RE.match(canon_key)
    return int(m.group(1)) if m else None


def _extract_mtp_layer_index(canon_key: str) -> int | None:
    m = _MTP_LAYER_INDEX_RE.match(canon_key)
    return int(m.group(1)) if m else None


def verify_safetensors_module_bijection(
    source_tensors: Mapping[str, TensorLocation | RawTensor | np.ndarray] | str | Path,
    runtime_modules: Mapping[str, Any],
    *,
    family: str | None = None,
    split_hook: FamilySplitHook | None = None,
    expected_layers: int | None = None,
    excluded_keys: Sequence[str] = (),
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Verify exact 100% safetensors-to-runtime-module bijection with optional SHA-256 check.

    Rejects malformed manifests, missing/unexpected layers (when ``expected_layers`` is set),
    duplicate runtime targets, sparse/non-contiguous unfused expert stacks, silent uncovered
    source tensors, silent uncovered runtime modules, shape mismatches, and byte/SHA-256
    mismatches by raising ``ValueError`` with explicit sorted diff lists.
    """
    if isinstance(excluded_keys, (str, bytes, bytearray)):
        raise TypeError("excluded_keys must be a sequence of strings, not a bare string/bytes")
    if not isinstance(runtime_modules, Mapping):
        raise TypeError(f"runtime_modules must be a Mapping, got {type(runtime_modules).__name__}")
    for rk in runtime_modules:
        if not isinstance(rk, str) or not rk:
            raise ValueError(f"Malformed runtime module key: {rk!r}")
    if expected_layers is not None:
        if isinstance(expected_layers, bool) or not isinstance(expected_layers, int) or expected_layers < 0:
            raise ValueError(f"expected_layers must be a non-negative int, got {expected_layers!r}")

    hook: FamilySplitHook
    if split_hook is not None:
        if not callable(split_hook):
            raise TypeError(f"split_hook must be callable, got {type(split_hook).__name__}")
        hook = split_hook
    elif family is not None:
        resolved = default_family_split_hook(family)
        if resolved is None:
            raise ValueError(
                f"Unknown model family {family!r}; registered families: {sorted(_FAMILY_SPLIT_HOOKS)}"
            )
        hook = resolved
    else:
        hook = lambda k, sh, _dt: (SplitRule(target_key=k, shape=sh, kind="identity"),)

    sources = _load_bijection_sources(source_tensors)
    excluded_set = {str(k) for k in excluded_keys}
    excluded_matched: list[str] = []
    active_keys: list[str] = []

    single_targets: dict[str, tuple[str, tuple[int, ...] | None, str | None, Any, SplitRule]] = {}
    expert_groups: dict[
        str, dict[int, tuple[str, tuple[int, ...] | None, str | None, Any, SplitRule]]
    ] = {}
    duplicate_targets: list[str] = []
    schemas_seen: set[str] = set()
    n_splits = 0

    for sk in sorted(sources.keys()):
        if sk in excluded_set:
            excluded_matched.append(sk)
            continue
        active_keys.append(sk)
        src_shape, src_dtype, src_payload = sources[sk]
        rules = hook(sk, src_shape, src_dtype)
        if rules is None:
            rules = (SplitRule(target_key=sk, shape=src_shape, kind="identity"),)
        rule_list = list(rules)
        if not rule_list:
            raise ValueError(
                f"Split hook silently dropped source tensor {sk!r}; pass excluded_keys instead"
            )
        if len(rule_list) > 1:
            n_splits += 1
        for rule in rule_list:
            if not isinstance(rule, SplitRule):
                raise TypeError(f"Split hook must yield SplitRule objects, got {type(rule).__name__}")
            if rule.schema:
                schemas_seen.add(rule.schema)
            tk = rule.target_key
            if rule.kind == "expert_slice":
                assert rule.expert_index is not None
                if tk in single_targets:
                    duplicate_targets.append(f"{tk} (conflicts with {single_targets[tk][0]})")
                    continue
                grp = expert_groups.setdefault(tk, {})
                if rule.expert_index in grp:
                    duplicate_targets.append(
                        f"{tk}[expert={rule.expert_index}] ({grp[rule.expert_index][0]} vs {sk})"
                    )
                    continue
                grp[rule.expert_index] = (sk, src_shape, src_dtype, src_payload, rule)
            else:
                if tk in single_targets:
                    duplicate_targets.append(f"{tk} ({single_targets[tk][0]} vs {sk})")
                    continue
                if tk in expert_groups:
                    duplicate_targets.append(f"{tk} (conflicts with unfused expert stack)")
                    continue
                single_targets[tk] = (sk, src_shape, src_dtype, src_payload, rule)

    mapped_target_keys = set(single_targets.keys()) | set(expert_groups.keys())
    runtime_keys = set(runtime_modules.keys())

    uncovered_source = sorted(mapped_target_keys - runtime_keys)
    uncovered_runtime = sorted(runtime_keys - mapped_target_keys)
    sparse_experts: list[str] = []
    shape_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    dtype_mismatches: list[str] = []

    observed_layers: set[int] = set()
    observed_mtp_layers: set[int] = set()
    for tk in mapped_target_keys:
        li = _extract_trunk_layer_index(tk)
        if li is not None:
            observed_layers.add(li)
        else:
            mi = _extract_mtp_layer_index(tk)
            if mi is not None:
                observed_mtp_layers.add(mi)
    missing_layers: list[int] = []
    unexpected_layers: list[int] = []
    if expected_layers is not None:
        exp_set = set(range(expected_layers))
        missing_layers = sorted(exp_set - observed_layers)
        unexpected_layers = sorted(observed_layers - exp_set)

    mappings: dict[str, dict[str, Any]] = {}
    fp_cache: dict[Path, Any] = {}
    try:
        # Validate single-source (1:1 and 1:K split) targets.
        for tk in sorted(single_targets.keys()):
            if tk not in runtime_modules:
                continue
            sk, src_shape, src_dtype, src_payload, rule = single_targets[tk]
            rt_shape, rt_dtype, rt_obj, rt_decl_sha = _inspect_runtime_entry(tk, runtime_modules[tk])
            exp_shape = rule.shape if rule.shape is not None else src_shape
            if exp_shape is not None and rt_shape is not None and exp_shape != rt_shape:
                shape_mismatches.append(f"{tk}: expected {exp_shape} from {sk}, got {rt_shape}")
                continue
            if not _dtypes_compatible(src_dtype, rt_dtype):
                dtype_mismatches.append(f"{tk}: source {src_dtype} != runtime {rt_dtype}")
                continue
            verified_sha: str | None = None
            if verify_hashes:
                if src_payload is None or src_shape is None:
                    hash_mismatches.append(f"{tk}: source {sk} has no payload bytes for verify_hashes=True")
                    continue
                if rt_obj is None and rt_decl_sha is None:
                    hash_mismatches.append(f"{tk}: runtime module has no payload/sha256 for verify_hashes=True")
                    continue
                h_src = hashlib.sha256()
                _update_hash_source_rule(h_src, src_payload, src_shape, rule, fp_cache)
                src_sha = h_src.hexdigest()
                if rt_obj is not None:
                    rt_sha, resolved_rt_dt = _hash_runtime_tensor(rt_obj, rt_shape, fp_cache)
                    eff_rt_dt = rt_dtype or resolved_rt_dt
                else:
                    assert rt_decl_sha is not None
                    rt_sha = rt_decl_sha
                    eff_rt_dt = rt_dtype
                if not _dtypes_compatible(src_dtype, eff_rt_dt):
                    dtype_mismatches.append(f"{tk}: source {src_dtype} != runtime {eff_rt_dt}")
                elif src_sha != rt_sha:
                    hash_mismatches.append(f"{tk}: source {src_sha[:16]} != runtime {rt_sha[:16]}")
                else:
                    verified_sha = src_sha
            mappings[tk] = {
                "source_keys": [sk],
                "kind": rule.kind,
                "schema": rule.schema,
                "shape": list(exp_shape) if exp_shape is not None else None,
                "sha256": verified_sha,
            }

        # Validate stacked unfused expert groups (E -> 1, contiguous 0..E-1).
        for tk in sorted(expert_groups.keys()):
            grp = expert_groups[tk]
            eids = sorted(grp.keys())
            n_exp = len(eids)
            if eids != list(range(n_exp)):
                max_e = eids[-1]
                eid_set = set(eids)
                missing_e: list[int] = []
                for cand in range(max_e + 1):
                    if cand not in eid_set:
                        missing_e.append(cand)
                        if len(missing_e) == 8:
                            break
                sparse_experts.append(
                    f"{tk}: non-contiguous expert IDs (got {n_exp} IDs in [{eids[0]}..{max_e}], missing {missing_e})"
                )
                continue
            if tk not in runtime_modules:
                continue
            rt_shape, rt_dtype, rt_obj, rt_decl_sha = _inspect_runtime_entry(tk, runtime_modules[tk])
            first_shape = grp[0][1]
            first_dtype = grp[0][2]
            inconsistent = False
            for e in eids[1:]:
                if grp[e][1] != first_shape or grp[e][2] != first_dtype:
                    shape_mismatches.append(
                        f"{tk}: expert {e} ({grp[e][2]} {grp[e][1]}) != expert 0 ({first_dtype} {first_shape})"
                    )
                    inconsistent = True
                    break
            if inconsistent:
                continue
            exp_shape = (n_exp, *first_shape) if first_shape is not None else None
            if exp_shape is not None and rt_shape is not None and exp_shape != rt_shape:
                shape_mismatches.append(f"{tk}: expected stacked {exp_shape}, got {rt_shape}")
                continue
            if exp_shape is None and rt_shape is not None and len(rt_shape) >= 1 and rt_shape[0] != n_exp:
                shape_mismatches.append(f"{tk}: expected {n_exp} experts, runtime leading dim {rt_shape[0]}")
                continue
            if not _dtypes_compatible(first_dtype, rt_dtype):
                dtype_mismatches.append(f"{tk}: source {first_dtype} != runtime {rt_dtype}")
                continue
            verified_sha = None
            if verify_hashes:
                if any(grp[e][3] is None or grp[e][1] is None for e in eids):
                    hash_mismatches.append(f"{tk}: unfused experts lack payload bytes for verify_hashes=True")
                    continue
                if rt_obj is None and rt_decl_sha is None:
                    hash_mismatches.append(f"{tk}: runtime module lacks payload/sha256 for verify_hashes=True")
                    continue
                h_src = hashlib.sha256()
                for e in eids:
                    _sk, s_sh, _s_dt, s_pl, s_rule = grp[e]
                    assert s_sh is not None
                    _update_hash_source_rule(h_src, s_pl, s_sh, s_rule, fp_cache)
                src_sha = h_src.hexdigest()
                if rt_obj is not None:
                    rt_sha, resolved_rt_dt = _hash_runtime_tensor(rt_obj, rt_shape, fp_cache)
                    eff_rt_dt = rt_dtype or resolved_rt_dt
                else:
                    assert rt_decl_sha is not None
                    rt_sha = rt_decl_sha
                    eff_rt_dt = rt_dtype
                if not _dtypes_compatible(first_dtype, eff_rt_dt):
                    dtype_mismatches.append(f"{tk}: source {first_dtype} != runtime {eff_rt_dt}")
                elif src_sha != rt_sha:
                    hash_mismatches.append(f"{tk}: stacked source {src_sha[:16]} != runtime {rt_sha[:16]}")
                else:
                    verified_sha = src_sha
            mappings[tk] = {
                "source_keys": [grp[e][0] for e in eids],
                "kind": "expert_stack",
                "num_experts": n_exp,
                "schema": grp[0][4].schema,
                "shape": list(exp_shape) if exp_shape is not None else None,
                "sha256": verified_sha,
            }
    finally:
        for fp in fp_cache.values():
            try:
                fp.close()
            except OSError:
                pass

    errors: list[str] = []
    if duplicate_targets:
        errors.append(f"duplicate_targets={sorted(duplicate_targets)}")
    if sparse_experts:
        errors.append(f"sparse_expert_targets={sorted(sparse_experts)}")
    if missing_layers:
        errors.append(f"missing_layers={missing_layers}")
    if unexpected_layers:
        errors.append(f"unexpected_layers={unexpected_layers}")
    if uncovered_source:
        errors.append(f"uncovered_source_targets={uncovered_source}")
    if uncovered_runtime:
        errors.append(f"uncovered_runtime_modules={uncovered_runtime}")
    if shape_mismatches:
        errors.append(f"shape_mismatches={sorted(shape_mismatches)}")
    if dtype_mismatches:
        errors.append(f"dtype_mismatches={sorted(dtype_mismatches)}")
    if hash_mismatches:
        errors.append(f"hash_mismatches={sorted(hash_mismatches)}")
    if errors:
        raise ValueError("Safetensors-to-module bijection failed: " + "; ".join(errors))

    return {
        "ok": True,
        "family": family,
        "verify_hashes": bool(verify_hashes),
        "n_source_tensors": len(sources),
        "n_active_source_tensors": len(active_keys),
        "n_excluded_source_tensors": len(excluded_matched),
        "n_runtime_modules": len(runtime_modules),
        "n_mappings": len(mappings),
        "n_splits": n_splits,
        "n_expert_stacks": len(expert_groups),
        "observed_layers": sorted(observed_layers),
        "observed_mtp_layers": sorted(observed_mtp_layers),
        "expected_layers": expected_layers,
        "schemas_seen": sorted(schemas_seen),
        "excluded_source_keys": sorted(excluded_matched),
        "unused_excluded_keys": sorted(excluded_set - set(excluded_matched)),
        "mappings": mappings,
    }


def _probe_output_to_f64(out: Any) -> np.ndarray:
    if _is_mlx_obj(out):
        import mlx.core as mx

        arr = out.astype(mx.float32) if out.dtype == mx.bfloat16 else out  # guard: allow-fp32
        mx.eval(arr)  # guard: allow-eval
        return np.array(arr, dtype=np.float64, copy=True)
    return np.array(out, dtype=np.float64, copy=True)


def _is_mmap_backed(arr: np.ndarray) -> bool:
    """Return True if ``arr`` or any ancestor in its ``.base``/``.obj`` chain is mmap-backed."""
    seen: set[int] = set()
    cur: Any = arr
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (np.memmap, mmap.mmap)):
            return True
        nxt = getattr(cur, "base", None)
        cur = nxt if nxt is not None else getattr(cur, "obj", None)
    return False


def _hash_ndarray_c_bytes(arr: np.ndarray) -> str:
    """Zero-copy SHA-256 of C-contiguous raw bytes of an `np.ndarray`."""
    c_arr = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
    raw_mv = memoryview(c_arr.reshape(-1))
    try:
        byte_mv = raw_mv.cast("B")
        try:
            return hashlib.sha256(byte_mv).hexdigest()
        finally:
            byte_mv.release()
    finally:
        raw_mv.release()


def _alloc_demand_zero_ndarray(
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
    *,
    readonly: bool,
) -> tuple[np.ndarray, mmap.mmap | None]:
    """Allocate a C-contiguous demand-zeroed array backed by anonymous `mmap` (O(1) heap/RSS)."""
    nbytes = int(math.prod(shape)) * int(dtype.itemsize)
    if nbytes == 0:
        arr = np.empty(shape, dtype=dtype)
        if readonly:
            arr.setflags(write=False)
        return arr, None
    mm = mmap.mmap(-1, nbytes, access=mmap.ACCESS_WRITE)
    try:
        arr = np.frombuffer(mm, dtype=dtype).reshape(shape)
        if readonly:
            arr.setflags(write=False)
        return arr, mm
    except BaseException:
        try:
            mm.close()
        except BufferError:
            pass
        raise


def _close_demand_zero_mmap(mm: mmap.mmap | None) -> None:
    if mm is not None:
        try:
            mm.close()
        except BufferError:
            pass


def _snapshot_and_zero_target(
    name: str,
    modules: Mapping[str, Any],
) -> tuple[str, Callable[[], str]]:
    """Save original bytes, zero ``modules[name]`` in place (or via rebind), return ``(sha_before, restore_fn)``."""
    target = modules[name]
    has_weight_attr = hasattr(target, "weight") and not isinstance(target, (np.ndarray, RawTensor))
    weight_obj = target.weight if has_weight_attr else target

    if isinstance(weight_obj, np.ndarray):
        sha_before = _hash_ndarray_c_bytes(weight_obj)
        dt = weight_obj.dtype
        sh = weight_obj.shape
        if weight_obj.flags.writeable and not _is_mmap_backed(weight_obj):
            orig_copy = np.array(weight_obj, copy=True, order="C")
            weight_obj.fill(0)

            def _restore_np_inplace() -> str:
                cur = target.weight if has_weight_attr else modules[name]
                cur[...] = orig_copy
                return _hash_ndarray_c_bytes(cur)

            return sha_before, _restore_np_inplace
        if has_weight_attr:
            orig_ref = weight_obj
            zero_arr, zero_mm = _alloc_demand_zero_ndarray(
                sh, dt, readonly=not weight_obj.flags.writeable
            )
            try:
                target.weight = zero_arr
            except BaseException:
                del zero_arr
                _close_demand_zero_mmap(zero_mm)
                raise
            del zero_arr

            def _restore_np_attr() -> str:
                try:
                    target.weight = orig_ref
                finally:
                    _close_demand_zero_mmap(zero_mm)
                return _hash_ndarray_c_bytes(target.weight)

            return sha_before, _restore_np_attr
        if isinstance(modules, MutableMapping):
            orig_ref = weight_obj
            zero_arr, zero_mm = _alloc_demand_zero_ndarray(
                sh, dt, readonly=not weight_obj.flags.writeable
            )
            try:
                modules[name] = zero_arr
            except BaseException:
                del zero_arr
                _close_demand_zero_mmap(zero_mm)
                raise
            del zero_arr

            def _restore_np_map() -> str:
                try:
                    modules[name] = orig_ref
                finally:
                    _close_demand_zero_mmap(zero_mm)
                return _hash_ndarray_c_bytes(modules[name])

            return sha_before, _restore_np_map
        raise TypeError(
            f"Read-only or mmap-backed ndarray target {name!r} inside immutable mapping cannot be zeroed"
        )

    if isinstance(weight_obj, RawTensor):
        orig_arr = weight_obj.array
        sha_before, _ = _hash_runtime_tensor(weight_obj, None, {})
        # Swap with a C-contiguous demand-zeroed anonymous mmap array so mmap-backed or read-only
        # backing storage, writeable flag, dtype, and exact raw bytes are never mutated in place.
        zero_arr, zero_mm = _alloc_demand_zero_ndarray(
            orig_arr.shape, orig_arr.dtype, readonly=not orig_arr.flags.writeable
        )
        try:
            weight_obj.array = zero_arr
        except BaseException:
            del zero_arr
            _close_demand_zero_mmap(zero_mm)
            raise
        del zero_arr

        def _restore_rt() -> str:
            try:
                weight_obj.array = orig_arr
            finally:
                _close_demand_zero_mmap(zero_mm)
            sha_after, _ = _hash_runtime_tensor(weight_obj, None, {})
            return sha_after

        return sha_before, _restore_rt

    if _is_mlx_obj(weight_obj):
        import mlx.core as mx

        sha_before, _ = _hash_mlx_array(weight_obj)
        orig_mx = weight_obj
        zeros_mx = mx.broadcast_to(mx.zeros((), dtype=weight_obj.dtype), weight_obj.shape)
        mx.eval(zeros_mx)  # guard: allow-eval
        if has_weight_attr:
            target.weight = zeros_mx

            def _restore_mx_attr() -> str:
                target.weight = orig_mx
                sha_after, _ = _hash_mlx_array(target.weight)
                mx.clear_cache()
                return sha_after

            return sha_before, _restore_mx_attr
        if isinstance(modules, MutableMapping):
            modules[name] = zeros_mx

            def _restore_mx_map() -> str:
                modules[name] = orig_mx
                sha_after, _ = _hash_mlx_array(modules[name])
                mx.clear_cache()
                return sha_after

            return sha_before, _restore_mx_map
        raise TypeError(f"Immutable mx.array target {name!r} inside immutable mapping cannot be zeroed")

    raise TypeError(f"Unsupported zero-probe target {name!r}: {type(target).__name__}")


def run_reversible_zero_probe(
    forward_fn: Callable[[], np.ndarray],
    modules: Mapping[str, Any],
    *,
    target_names: Sequence[str] | None = None,
    check_swap: bool = True,
) -> dict[str, Any]:
    """Zero each target module in turn, measure output delta, and restore exact weight bytes.

    Supports ``np.ndarray``, ``RawTensor``, ``mx.array`` (lazy import), and module objects
    exposing a ``.weight`` attribute. Read-only/mmap ``np.ndarray`` and ``RawTensor`` targets
    swap in a C-contiguous demand-zeroed anonymous ``mmap`` view (preserving ``writeable`` and
    closed on restore); ``mx.array`` targets swap in an ``O(1)`` broadcast zero view
    (``mx.broadcast_to(mx.zeros((), dtype=...), shape)``) so multi-GiB weights incur zero
    device copy overhead. Always restores inside ``finally:`` and raises ``RuntimeError`` if
    ``sha256_after != sha256_before``. Checks ``swap_delta_mib <= 0`` via lazy
    ``fast_shared.bench.read_host_swap_used_mib`` when ``check_swap=True``.
    """
    if target_names is not None:
        if isinstance(target_names, (str, bytes, bytearray)):
            raise TypeError("target_names must be a sequence of strings, not a bare string/bytes")
        targets = [str(t) for t in target_names]
        unknown = [t for t in targets if t not in modules]
        if unknown:
            raise ValueError(f"Unknown zero-probe target module(s): {sorted(unknown)}")
    else:
        targets = sorted(modules.keys())

    swap_before: float | None = None
    if check_swap:
        from .bench import read_host_swap_used_mib

        swap_before = float(read_host_swap_used_mib())

    base_out = _probe_output_to_f64(forward_fn())
    results: list[dict[str, Any]] = []
    for name in targets:
        sha_before, restore_fn = _snapshot_and_zero_target(name, modules)
        probe_out: np.ndarray | None = None
        fwd_exc: BaseException | None = None
        try:
            probe_out = _probe_output_to_f64(forward_fn())
        except BaseException as exc:  # noqa: BLE001
            fwd_exc = exc
            raise
        finally:
            sha_after = restore_fn()
            if sha_after != sha_before:
                err = RuntimeError(
                    f"Reversible zero-probe restore mismatch for {name!r}: "
                    f"sha256_after={sha_after} != sha256_before={sha_before}"
                )
                if fwd_exc is not None:
                    raise err from fwd_exc
                raise err

        assert probe_out is not None
        if probe_out.shape != base_out.shape:
            raise ValueError(
                f"Zero-probe forward_fn changed output shape for {name!r}: "
                f"{probe_out.shape} != {base_out.shape}"
            )
        with np.errstate(invalid="ignore"):
            diff = np.abs(probe_out - base_out)
        both_nan = np.isnan(probe_out) & np.isnan(base_out)
        changed_mask = (probe_out != base_out) & (~both_nan)
        n_changed = int(np.count_nonzero(changed_mask))
        if n_changed == 0:
            max_abs_delta = 0.0
            mean_abs_delta = 0.0
        else:
            changed_diff = diff[changed_mask]
            max_abs_delta = float(np.max(changed_diff)) if not np.any(np.isnan(changed_diff)) else float("nan")
            mean_abs_delta = float(np.mean(np.where(changed_mask, diff, 0.0)))
        results.append(
            {
                "name": name,
                "sha256_before": sha_before,
                "sha256_after": sha_after,
                "restored": True,
                "n_output_elements": int(base_out.size),
                "n_changed": n_changed,
                "changed": bool(n_changed > 0),
                "max_abs_delta": max_abs_delta,
                "mean_abs_delta": mean_abs_delta,
            }
        )

    swap_after: float | None = None
    swap_delta_mib = 0.0
    swap_ok = True
    if check_swap:
        from .bench import read_host_swap_used_mib

        swap_after = float(read_host_swap_used_mib())
        assert swap_before is not None
        swap_delta_mib = float(swap_after - swap_before)
        swap_ok = bool(swap_delta_mib <= 0.0)
        if not swap_ok:
            warnings.warn(
                f"Reversible zero-probe observed host swap growth: "
                f"swap_delta_mib={swap_delta_mib:+.2f} MiB "
                f"({swap_before:.2f} -> {swap_after:.2f} MiB).",
                RuntimeWarning,
                stacklevel=2,
            )

    changed_targets = [r["name"] for r in results if r["changed"]]
    unchanged_targets = [r["name"] for r in results if not r["changed"]]
    return {
        "ok": bool(swap_ok if check_swap else True),
        "n_targets": len(results),
        "all_restored": True,
        "all_changed": len(unchanged_targets) == 0,
        "changed_targets": changed_targets,
        "unchanged_targets": unchanged_targets,
        "check_swap": bool(check_swap),
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta_mib,
        "swap_ok": swap_ok,
        "results": results,
    }


def _bf16_mag_u16_to_float(mag_u16: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", (int(mag_u16) & 0xFFFF) << 16))[0])


def stream_bf16_max_abs(
    source: TensorLocation | str | Path,
    *,
    key: str | None = None,
    chunk_bytes: int = DEFAULT_BF16_SCAN_CHUNK_BYTES,
) -> dict[str, Any]:
    """Stream exact ``0.0``-ULP ``max(|W|)`` of a ``BF16`` tensor with ``<= 16 MiB`` buffer.

    Reads directly from disk into a single reusable ``bytearray`` (rounded down to an even
    number of bytes and clamped to ``MAX_BF16_SCAN_CHUNK_BYTES = 4 MiB``) and uses IEEE-754
    BF16 unsigned magnitude ordering ``mag = u16 & 0x7FFF`` in-place without allocating any
    full FP32 tensor or retaining multiple boolean masks.
    """
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 2:
        raise ValueError(f"chunk_bytes must be an int >= 2, got {chunk_bytes!r}")
    eff_chunk = min((chunk_bytes // 2) * 2, MAX_BF16_SCAN_CHUNK_BYTES)

    if isinstance(source, TensorLocation):
        if key is not None and key != source.key:
            raise ValueError(f"key {key!r} does not match TensorLocation.key {source.key!r}")
        loc = source
    else:
        p = Path(source)
        if p.is_file() and p.suffix == ".json":
            raise ValueError(f"stream_bf16_max_abs requires a .safetensors file or checkpoint dir, got {p}")
        raw_sources = _load_bijection_sources(p)
        locs = {k: payload for k, (_sh, _dt, payload) in raw_sources.items() if isinstance(payload, TensorLocation)}
        if key is None:
            if len(locs) != 1:
                raise ValueError(f"key is required when {p} contains {len(locs)} tensors")
            loc = next(iter(locs.values()))
        else:
            if key not in locs:
                raise ValueError(f"Tensor key {key!r} not found in {p}")
            loc = locs[key]

    if loc.dtype != "BF16":
        raise ValueError(f"stream_bf16_max_abs requires dtype 'BF16', got {loc.dtype!r} for {loc.key!r}")
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in loc.shape):
        raise ValueError(f"Invalid BF16 tensor shape {loc.shape!r} for {loc.key!r}")
    total_bytes = int(loc.nbytes)
    expected_bytes = int(math.prod(loc.shape)) * SAFETENSORS_DTYPE_ITEMSIZE["BF16"]
    if loc.data_start < 0 or loc.data_end < loc.data_start or total_bytes != expected_bytes or (total_bytes % 2) != 0:
        raise ValueError(
            f"Invalid BF16 tensor span [{loc.data_start}, {loc.data_end}] "
            f"(nbytes={total_bytes}, expected={expected_bytes}) for {loc.key!r}"
        )
    if not loc.shard.is_file():
        raise ValueError(f"Missing safetensors shard file: {loc.shard}")
    if loc.data_end > int(loc.shard.stat().st_size):
        raise ValueError(
            f"Truncated BF16 payload for {loc.key!r} in {loc.shard}: "
            f"data_end={loc.data_end} > file_size={loc.shard.stat().st_size}"
        )

    n_elements = total_bytes // 2
    if n_elements == 0:
        return {
            "max_abs": 0.0,
            "max_abs_u16": 0,
            "max_finite_abs": 0.0,
            "n_elements": 0,
            "n_nan": 0,
            "n_inf": 0,
            "has_nan": False,
            "has_inf": False,
        }

    scratch = bytearray(min(eff_chunk, total_bytes))
    mv = memoryview(scratch)
    max_finite_u16 = 0
    max_nan_u16 = 0
    n_nan = 0
    n_inf = 0
    rem = total_bytes

    with loc.shard.open("rb") as fp:
        fp.seek(loc.data_start)
        while rem > 0:
            want = min(rem, len(scratch))
            got = 0
            while got < want:
                nread = fp.readinto(mv[got:want])
                if not nread:
                    raise ValueError(
                        f"Truncated BF16 payload for {loc.key!r} in {loc.shard} "
                        f"({total_bytes - rem + got}/{total_bytes} B read)"
                    )
                got += nread
            rem -= want

            u16 = np.frombuffer(mv[:want], dtype=np.dtype("<u2"))
            # In-place magnitude clear on private scratch buffer (0 B extra allocation).
            u16 &= np.uint16(0x7FFF)
            chunk_max = int(u16.max())
            if chunk_max <= 0x7F7F:
                if chunk_max > max_finite_u16:
                    max_finite_u16 = chunk_max
            else:
                if chunk_max > 0x7F80:
                    if chunk_max > max_nan_u16:
                        max_nan_u16 = chunk_max
                    n_nan += int(np.count_nonzero(u16 > np.uint16(0x7F80)))
                n_inf += int(np.count_nonzero(u16 == np.uint16(0x7F80)))
                # Zero non-finite lanes in place so no filtered value copy is allocated.
                u16[u16 >= np.uint16(0x7F80)] = 0
                cf_max = int(u16.max())
                if cf_max > max_finite_u16:
                    max_finite_u16 = cf_max

    max_finite_abs = _bf16_mag_u16_to_float(max_finite_u16)
    if n_nan > 0:
        max_abs = float("nan")
        max_abs_u16 = max_nan_u16
    elif n_inf > 0:
        max_abs = float("inf")
        max_abs_u16 = 0x7F80
    else:
        max_abs = max_finite_abs
        max_abs_u16 = max_finite_u16

    return {
        "max_abs": max_abs,
        "max_abs_u16": int(max_abs_u16),
        "max_finite_abs": max_finite_abs,
        "n_elements": int(n_elements),
        "n_nan": int(n_nan),
        "n_inf": int(n_inf),
        "has_nan": bool(n_nan > 0),
        "has_inf": bool(n_inf > 0),
    }


__all__ = [
    "DEFAULT_BF16_SCAN_CHUNK_BYTES",
    "DEFAULT_HTTP_CHUNK_BYTES",
    "DEFAULT_HTTP_TIMEOUT_SEC",
    "DEFAULT_HTTP_USER_AGENT",
    "DEFAULT_MAX_SHARD_BYTES",
    "DirectHttpShardStreamer",
    "FamilySplitHook",
    "MAX_BF16_SCAN_CHUNK_BYTES",
    "MAX_SAFETENSORS_HEADER_BYTES",
    "PACK_MANIFEST_FILENAME",
    "PACK_MANIFEST_SCHEMA_VERSION",
    "PackManifest",
    "PackResumeIntegrityError",
    "PackResumeMismatchError",
    "PackShardRecord",
    "RawTensor",
    "SAFETENSORS_DTYPE_ITEMSIZE",
    "SAFETENSORS_FLOAT_DTYPES",
    "SAFETENSORS_NP_DTYPES",
    "SplitRule",
    "StreamingSafetensorsWriter",
    "TensorLocation",
    "array_to_raw_tensor",
    "bf16_u16_to_f32",
    "compute_file_sha256",
    "default_family_split_hook",
    "f32_to_bf16_u16",
    "inspect_safetensors_headers",
    "list_shard_names",
    "load_and_validate_pack_manifest_for_resume",
    "load_safetensors_dir",
    "load_safetensors_file",
    "make_qwen3_split_hook",
    "make_qwen4_split_hook",
    "mx_to_wire",
    "np_f32_to_bf16_bytes",
    "read_raw_tensor_bytes",
    "read_safetensors_header",
    "read_tensor_mx",
    "read_tensor_np",
    "register_family_split_hook",
    "run_reversible_zero_probe",
    "save_pack_manifest_atomic",
    "scan_checkpoint_tensors",
    "scan_safetensors_file",
    "stream_bf16_max_abs",
    "verify_safetensors_module_bijection",
    "verify_shard_record",
    "write_safetensors_dir",
    "write_safetensors_file",
    "write_safetensors_index",
    "write_safetensors_raw_atomic",
]
