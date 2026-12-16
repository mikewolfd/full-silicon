"""Read and verify safetensors metadata and tensor payloads."""

from __future__ import annotations
import bisect
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any
import numpy as np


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


MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024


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
