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
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np

DEFAULT_MAX_SHARD_BYTES: int = 4 * 1024 * 1024 * 1024
DEFAULT_HTTP_CHUNK_BYTES: int = 8 * 1024 * 1024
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


def read_tensor_np(
    loc: TensorLocation,
    fp_cache: dict[Path, Any] | None = None,
) -> RawTensor:
    """Read a single `RawTensor` from disk by byte offset."""
    buf = read_raw_tensor_bytes(loc, fp_cache)
    np_dt = SAFETENSORS_NP_DTYPES[loc.dtype]
    arr = np.frombuffer(buf, dtype=np_dt).reshape(loc.shape).copy()
    return RawTensor(dtype=loc.dtype, shape=loc.shape, array=arr)


def read_tensor_mx(
    loc: TensorLocation,
    fp_cache: dict[Path, Any] | None = None,
) -> Any:
    """Read a single `mx.array` from disk by byte offset (lazy MLX import)."""
    import mlx.core as mx

    buf = read_raw_tensor_bytes(loc, fp_cache)
    np_dt = SAFETENSORS_NP_DTYPES[loc.dtype]
    arr = np.frombuffer(buf, dtype=np_dt).reshape(loc.shape).copy()
    if loc.dtype == "BF16":
        return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
    if loc.dtype == "F16":
        return mx.array(arr, dtype=mx.float16)
    if loc.dtype == "F32":
        return mx.array(arr, dtype=mx.float32)  # guard: allow-fp32
    if loc.dtype == "U32":
        return mx.array(arr, dtype=mx.uint32)
    if loc.dtype == "I32":
        return mx.array(arr, dtype=mx.int32)
    if loc.dtype == "U16":
        return mx.array(arr, dtype=mx.uint16)
    if loc.dtype == "I16":
        return mx.array(arr, dtype=mx.int16)
    if loc.dtype in ("U8", "F8_E4M3", "F8_E5M2"):
        return mx.array(arr, dtype=mx.uint8)
    if loc.dtype == "I8":
        return mx.array(arr, dtype=mx.int8)
    if loc.dtype == "U64":
        return mx.array(arr, dtype=mx.uint64)
    if loc.dtype == "I64":
        return mx.array(arr, dtype=mx.int64)
    if loc.dtype == "BOOL":
        return mx.array(arr, dtype=mx.bool_)
    raise ValueError(f"Unsupported MLX decode dtype {loc.dtype!r} for {loc.key!r}")


def mx_to_wire(arr: Any) -> tuple[str, tuple[int, ...], bytes]:
    """Serialize an `mx.array` to safetensors `(dtype_str, shape, raw_bytes)` (lazy MLX import)."""
    import mlx.core as mx

    mx.eval(arr)  # guard: allow-eval
    shape = tuple(int(d) for d in arr.shape)
    dt = arr.dtype
    if dt == mx.bfloat16:
        raw = np.ascontiguousarray(np.asarray(arr.view(mx.uint16)), dtype=np.dtype("<u2")).tobytes(order="C")
        return "BF16", shape, raw
    if dt == mx.float16:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<f2")).tobytes(order="C")
        return "F16", shape, raw
    if dt == mx.float32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<f4")).tobytes(order="C")
        return "F32", shape, raw
    if dt == mx.uint32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<u4")).tobytes(order="C")
        return "U32", shape, raw
    if dt == mx.int32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<i4")).tobytes(order="C")
        return "I32", shape, raw
    if dt == mx.uint16:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<u2")).tobytes(order="C")
        return "U16", shape, raw
    if dt == mx.uint8:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<u1")).tobytes(order="C")
        return "U8", shape, raw
    if dt == mx.int8:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<i1")).tobytes(order="C")
        return "I8", shape, raw
    raise ValueError(f"Unsupported MLX wire dtype {dt!r}")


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
            fp.seek(base + b0)
            buf = fp.read(b1 - b0)
            if len(buf) != b1 - b0:
                raise ValueError(f"Truncated payload for {k!r} in {p}")
            if dt == "BF16":
                arr = np.frombuffer(buf, dtype=np.dtype("<u2")).reshape(shape).copy()
            elif dt in _SIMPLE_NP_DTYPES:
                arr = np.frombuffer(buf, dtype=_SIMPLE_NP_DTYPES[dt]).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt!r} for {k!r}")
            tensors[k] = RawTensor(dtype=dt, shape=shape, array=arr)
    return tensors, meta


def write_safetensors_file(
    path: str | Path,
    tensors: Mapping[str, RawTensor],
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write a single `.safetensors` file with 8-byte `<Q` header length + JSON + tensor bytes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    payload_chunks: list[bytes] = []
    offset = 0
    for k in sorted(tensors.keys()):
        t = tensors[k]
        raw = t.to_bytes()
        n = len(raw)
        header[k] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + n],
        }
        payload_chunks.append(raw)
        offset += n

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes = hdr_bytes + (b" " * pad)

    with p.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for chunk in payload_chunks:
            fp.write(chunk)
    return offset


def write_safetensors_raw_atomic(
    path: str | Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """Atomically write `(dtype, shape, raw_bytes)` entries to `path` and return `(file_bytes, sha256)`."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    keys = sorted(tensors.keys())
    offset = 0
    chunks: list[bytes] = []
    for k in keys:
        dt, shape, raw = tensors[k]
        expected = int(math.prod(shape)) * SAFETENSORS_DTYPE_ITEMSIZE[dt]
        if len(raw) != expected:
            raise ValueError(f"Tensor {k!r} payload length {len(raw)} != expected {expected}")
        header[k] = {
            "dtype": dt,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    len_prefix = struct.pack("<Q", len(hdr_bytes))

    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    hasher = hashlib.sha256()
    total_written = 0
    try:
        with tmp.open("wb") as fp:
            for part in (len_prefix, hdr_bytes, *chunks):
                fp.write(part)
                hasher.update(part)
                total_written += len(part)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dst)
    finally:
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
        self._buf: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        self._buf_bytes: int = 0
        self._temp_shards: list[tuple[Path, list[str]]] = []
        self.total_bytes: int = 0
        self._seen_keys: set[str] = set()

    def add_raw(self, key: str, dtype: str, shape: tuple[int, ...], data: bytes) -> None:
        if key in self._seen_keys:
            raise ValueError(f"Duplicate output tensor key {key!r}")
        expected = int(math.prod(shape)) * SAFETENSORS_DTYPE_ITEMSIZE[dtype]
        if len(data) != expected:
            raise ValueError(f"Tensor {key!r} payload length {len(data)} != expected {expected}")
        if self._buf and (self._buf_bytes + len(data)) > self.max_shard_bytes:
            self._flush_shard()
        self._seen_keys.add(key)
        self._buf[key] = (dtype, tuple(int(d) for d in shape), data)
        self._buf_bytes += len(data)
        self.total_bytes += len(data)

    def add_raw_tensor(self, key: str, tensor: RawTensor) -> None:
        self.add_raw(key, tensor.dtype, tensor.shape, tensor.to_bytes())

    def add_mx(self, key: str, arr: Any) -> None:
        dtype, shape, raw = mx_to_wire(arr)
        self.add_raw(key, dtype, shape, raw)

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
        chunks: list[bytes] = []
        for k in keys:
            dt, shape, raw = self._buf[k]
            n = len(raw)
            header[k] = {
                "dtype": dt,
                "shape": list(shape),
                "data_offsets": [offset, offset + n],
            }
            chunks.append(raw)
            offset += n
        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad
        with tmp_path.open("wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            for chunk in chunks:
                fp.write(chunk)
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


__all__ = [
    "DEFAULT_HTTP_CHUNK_BYTES",
    "DEFAULT_HTTP_TIMEOUT_SEC",
    "DEFAULT_HTTP_USER_AGENT",
    "DEFAULT_MAX_SHARD_BYTES",
    "DirectHttpShardStreamer",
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
    "StreamingSafetensorsWriter",
    "TensorLocation",
    "array_to_raw_tensor",
    "bf16_u16_to_f32",
    "compute_file_sha256",
    "f32_to_bf16_u16",
    "inspect_safetensors_headers",
    "list_shard_names",
    "load_and_validate_pack_manifest_for_resume",
    "load_safetensors_dir",
    "load_safetensors_file",
    "mx_to_wire",
    "np_f32_to_bf16_bytes",
    "read_raw_tensor_bytes",
    "read_safetensors_header",
    "read_tensor_mx",
    "read_tensor_np",
    "save_pack_manifest_atomic",
    "scan_checkpoint_tensors",
    "scan_safetensors_file",
    "verify_shard_record",
    "write_safetensors_dir",
    "write_safetensors_file",
    "write_safetensors_index",
    "write_safetensors_raw_atomic",
]
