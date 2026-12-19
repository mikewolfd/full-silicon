"""Shared zero-VRAM mmap safetensors reader, aligned `HeadRows`, and disk-backed `ColdLMHead` (`fs-ag7o`)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from contextlib import ExitStack, nullcontext
import ctypes
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:  # pragma: no cover - allows pure-NumPy helpers without MLX
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
import numpy as np

if mx is not None:
    from .exact_linear_kernels import (
        multi_row_gemv_exact_bf16,
        multi_row_qmv_exact_bf16,
    )
else:  # pragma: no cover
    multi_row_gemv_exact_bf16 = None  # type: ignore[assignment]
    multi_row_qmv_exact_bf16 = None  # type: ignore[assignment]
from ._tensor_utils import _fp16_ceil

SAFETENSORS_DTYPES: dict[str, str] = {
    "U32": "<u4",
    "I32": "<i4",
    "U16": "<u2",
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "I8": "i1",
    "U8": "u1",
    "F8_E4M3": "u1",
}
_SAFETENSORS_MX_DTYPES: dict[str, Any] = (
    {
        "U32": mx.uint32,
        "I32": mx.int32,
        "U16": mx.uint16,
        "BF16": mx.uint16,
        "F16": mx.float16,
        "F32": mx.float32,  # guard: allow-fp32
        "I8": mx.int8,
        "U8": mx.uint8,
        "F8_E4M3": mx.uint8,
    }
    if mx is not None
    else {}
)
_TILE_ROWS = 4096
UMA_CANDIDATE_MAX_K = 64
_DARWIN_F_RDAHEAD = 45
_DARWIN_F_NOCACHE = 48
_DARWIN_NOCACHE_ALIGN = 16384  # 16 KiB Apple Silicon VM page / APFS block alignment
# XNU `cluster_read_ext` requires a 16 KiB page-aligned user buffer for `F_NOCACHE` DMA > 1 MiB;
# unaligned `os.pread` (`PyBytesObject` payload at +32 B) spills > 1 MiB tails into UBC, whereas
# page-aligned `libc.pread` hits 5.1-5.9 GB/s with 0.00 MiB UBC up to 12 MiB chunks.
_DARWIN_NOCACHE_MAX_CHUNK = 1 << 20
_DARWIN_NOCACHE_ALIGNED_BUF_CHUNK = 12 << 20
_BUFFERED_PREAD_CHUNK_BYTES = 4 << 20
_PREADV_MAX_CHUNK_BYTES = 1 << 30  # 1 GiB (< INT_MAX so Darwin preadv never returns EINVAL)
BITWOVEN_DEFAULT_UNION_GATE_MAX_FRAC = 0.35
BITWOVEN_FP32_DOT_MARGIN = 1e-3
BITWOVEN_DEFAULT_PAGE_AMP_MAX_FRAC = 0.65
_BITWOVEN_DIRECT_LOAD_CHUNK_ROWS = 16384
_BITWOVEN_DIRECT_LOAD_CHUNK_BYTES = _DARWIN_NOCACHE_ALIGNED_BUF_CHUNK  # 12 MiB; avoids 16 -> 12+4 split
_BITWOVEN_SEQ_KEPT_MAX_BYTES = 32 << 20
_ORIG_OS_PREAD = os.pread

def _io_worker_qos() -> None:
    if sys.platform == "darwin":
        try:
            fn = ctypes.CDLL(None).pthread_set_qos_class_self_np
            fn.argtypes = [ctypes.c_uint, ctypes.c_int]
            fn.restype = ctypes.c_int
            fn(0x19, 0)  # QOS_CLASS_USER_INITIATED
        except (OSError, AttributeError):
            pass


_DARWIN_LIBC_PREAD = None
if sys.platform == "darwin":
    try:
        _darwin_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        _darwin_libc.pread.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
        ]
        _darwin_libc.pread.restype = ctypes.c_ssize_t
        _DARWIN_LIBC_PREAD = _darwin_libc.pread
    except OSError:
        _DARWIN_LIBC_PREAD = None


class _PageAlignedScratch:
    """Thread-local 16 KiB page-aligned anonymous mmap buffer for Darwin `F_NOCACHE` DMA."""

    __slots__ = ("mm", "cap", "addr")

    def __init__(self, cap: int) -> None:
        self.cap = int(cap)
        self.mm: mmap.mmap | None = mmap.mmap(-1, self.cap, access=mmap.ACCESS_WRITE)
        arr = np.frombuffer(self.mm, dtype=np.uint8)
        self.addr = int(arr.ctypes.data)
        del arr

    def close(self) -> None:
        if self.mm is not None:
            self.mm.close()
            self.mm = None
            self.addr = 0
            self.cap = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_THREAD_ALIGNED_SCRATCH = threading.local()


def _get_page_aligned_scratch(min_bytes: int) -> _PageAlignedScratch:
    need = ((int(min_bytes) + _DARWIN_NOCACHE_ALIGN - 1) & ~(_DARWIN_NOCACHE_ALIGN - 1))
    need = max(need, 64 << 10)
    buf: _PageAlignedScratch | None = getattr(_THREAD_ALIGNED_SCRATCH, "buf", None)
    if buf is not None and buf.mm is not None and buf.cap >= need:
        return buf
    if buf is not None:
        buf.close()
    buf = _PageAlignedScratch(need)
    _THREAD_ALIGNED_SCRATCH.buf = buf
    return buf


def _darwin_pread_into_addr(fd: int, addr: int, size: int, offset: int) -> None:
    assert _DARWIN_LIBC_PREAD is not None
    if offset < 0:
        raise ValueError(f"negative read offset {offset}")
    if size < 0:
        raise ValueError(f"negative read size {size}")
    if size == 0:
        return
    got = 0
    while got < size:
        take = min(_PREADV_MAX_CHUNK_BYTES, size - got)
        n = int(_DARWIN_LIBC_PREAD(fd, ctypes.c_void_p(addr + got), take, offset + got))
        if n > 0:
            got += n
            continue
        if n == 0:
            raise OSError("short safetensors read")
        err = ctypes.get_errno()
        if err == errno.EINTR:
            continue
        raise OSError(err, os.strerror(err))


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly `size` bytes from `fd` at `offset` via positional `os.pread`."""
    if offset < 0:
        raise ValueError(f"negative read offset {offset}")
    if size < 0:
        raise ValueError(f"negative read size {size}")
    if size == 0:
        return b""
    first_take = min(_PREADV_MAX_CHUNK_BYTES, size)
    while True:
        try:
            data = os.pread(fd, first_take, offset)
            break
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            raise
    if len(data) == size:
        return data
    if not data:
        raise OSError("short safetensors read")
    chunks = [data]
    got = len(data)
    while got < size:
        take = min(_PREADV_MAX_CHUNK_BYTES, size - got)
        try:
            chunk = os.pread(fd, take, offset + got)
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            raise
        if not chunk:
            raise OSError("short safetensors read")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _pread_exact_into(fd: int, size: int, offset: int, dst_mv: memoryview) -> None:
    """Read exactly `size` bytes at `offset` directly into `dst_mv` (`os.preadv` + 4 MiB fallback)."""
    if offset < 0:
        raise ValueError(f"negative read offset {offset}")
    if size < 0:
        raise ValueError(f"negative read size {size}")
    if dst_mv.readonly:
        raise TypeError("cannot modify read-only memory")
    if dst_mv.nbytes < size:
        raise ValueError(f"destination byte length {dst_mv.nbytes} < {size}")
    need_cast = dst_mv.ndim != 1 or dst_mv.format != "B"
    if need_cast and not dst_mv.c_contiguous:
        raise ValueError("destination memoryview must be C-contiguous")
    if size == 0:
        return
    byte_mv = dst_mv.cast("B") if need_cast else dst_mv
    try:
        got = 0
        preadv = getattr(os, "preadv", None)
        if (
            callable(preadv)
            and os.pread is _ORIG_OS_PREAD
            and byte_mv.c_contiguous
            and not byte_mv.readonly
        ):
            unsupported_errnos = (
                errno.ENOSYS,
                errno.ENOTSUP,
                getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
            )
            while got < size:
                take = min(_PREADV_MAX_CHUNK_BYTES, size - got)
                sliced = got > 0 or take != len(byte_mv)
                part = byte_mv[got : got + take] if sliced else byte_mv
                try:
                    n = int(preadv(fd, [part], offset + got))
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        continue
                    if exc.errno in unsupported_errnos:
                        break
                    raise
                finally:
                    if sliced:
                        part.release()
                if n <= 0:
                    raise OSError("short safetensors read")
                got += n
            if got == size:
                return
        while got < size:
            take = min(_BUFFERED_PREAD_CHUNK_BYTES, size - got)
            chunk = _pread_exact(fd, take, offset + got)
            byte_mv[got : got + take] = chunk
            del chunk
            got += take
    finally:
        if need_cast:
            byte_mv.release()


def _pread_aligned_into(
    fd: int,
    offset: int,
    size: int,
    file_size: int,
    dst_mv: memoryview,
    *,
    align: int = _DARWIN_NOCACHE_ALIGN,
    max_chunk: int = _DARWIN_NOCACHE_MAX_CHUNK,
) -> None:
    """16 KiB-aligned `pread` directly into `dst_mv` (0 UBC bloat, never uses `F_RDADVISE`)."""
    if offset < 0:
        raise ValueError(f"negative read offset {offset}")
    if size < 0:
        raise ValueError(f"negative read size {size}")
    if file_size < 0:
        raise ValueError(f"negative file size {file_size}")
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be a positive power of two, got {align}")
    if max_chunk <= 0:
        raise ValueError(f"max_chunk must be positive, got {max_chunk}")
    if dst_mv.readonly:
        raise TypeError("cannot modify read-only memory")
    if dst_mv.nbytes < size:
        raise ValueError(f"destination byte length {dst_mv.nbytes} < {size}")
    need_cast = dst_mv.ndim != 1 or dst_mv.format != "B"
    if need_cast and not dst_mv.c_contiguous:
        raise ValueError("destination memoryview must be C-contiguous")
    if offset + size > file_size:
        raise OSError("short safetensors read")
    if size == 0:
        return
    mask = align - 1
    aligned_off = offset & ~mask
    end = offset + size
    aligned_end = min(file_size, (end + mask) & ~mask)
    aligned_len = aligned_end - aligned_off

    byte_mv = dst_mv.cast("B") if need_cast else dst_mv
    try:
        if (
            _DARWIN_LIBC_PREAD is not None
            and os.pread is _ORIG_OS_PREAD
            and align == _DARWIN_NOCACHE_ALIGN
        ):
            chunk_cap = min(aligned_len, _DARWIN_NOCACHE_ALIGNED_BUF_CHUNK)
            scratch = _get_page_aligned_scratch(chunk_cap)
            assert scratch.mm is not None
            scratch_mv = memoryview(scratch.mm)
            try:
                pos = aligned_off
                written = 0
                while pos < aligned_end:
                    take = min(_DARWIN_NOCACHE_ALIGNED_BUF_CHUNK, aligned_end - pos)
                    _darwin_pread_into_addr(fd, scratch.addr, take, pos)
                    c_start = max(offset, pos) - pos
                    c_end = min(end, pos + take) - pos
                    n_copy = c_end - c_start
                    if n_copy > 0:
                        sub = scratch_mv[c_start:c_end]
                        try:
                            byte_mv[written : written + n_copy] = sub
                        finally:
                            sub.release()
                        written += n_copy
                    pos += take
            finally:
                scratch_mv.release()
            if written != size:
                raise OSError("short safetensors read")
            return

        pos = aligned_off
        written = 0
        while pos < aligned_end:
            take = min(max_chunk, aligned_end - pos)
            raw = _pread_exact(fd, take, pos)
            c_start = max(offset, pos) - pos
            c_end = min(end, pos + take) - pos
            n_copy = c_end - c_start
            if n_copy > 0:
                raw_mv = memoryview(raw)
                try:
                    sub = raw_mv[c_start:c_end]
                    try:
                        byte_mv[written : written + n_copy] = sub
                    finally:
                        sub.release()
                finally:
                    raw_mv.release()
                written += n_copy
            pos += take
        if written != size:
            raise OSError("short safetensors read")
    finally:
        if need_cast:
            byte_mv.release()


def _pread_aligned(
    fd: int,
    offset: int,
    size: int,
    file_size: int,
    *,
    align: int = _DARWIN_NOCACHE_ALIGN,
    max_chunk: int = _DARWIN_NOCACHE_MAX_CHUNK,
) -> bytes:
    """16 KiB-aligned `pread` for Darwin `F_NOCACHE` (0 UBC bloat, never uses `F_RDADVISE`)."""
    if offset < 0:
        raise ValueError(f"negative read offset {offset}")
    if size < 0:
        raise ValueError(f"negative read size {size}")
    if file_size < 0:
        raise ValueError(f"negative file size {file_size}")
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be a positive power of two, got {align}")
    if max_chunk <= 0:
        raise ValueError(f"max_chunk must be positive, got {max_chunk}")
    if offset + size > file_size:
        raise OSError("short safetensors read")
    if size == 0:
        return b""
    mask = align - 1
    aligned_off = offset & ~mask
    lead = offset - aligned_off
    end = offset + size
    aligned_end = min(file_size, (end + mask) & ~mask)
    aligned_len = aligned_end - aligned_off
    if (
        _DARWIN_LIBC_PREAD is None
        or os.pread is not _ORIG_OS_PREAD
        or align != _DARWIN_NOCACHE_ALIGN
    ) and aligned_len <= max_chunk:
        raw = _pread_exact(fd, aligned_len, aligned_off)
        return raw if (lead == 0 and len(raw) == size) else raw[lead : lead + size]
    out = bytearray(size)
    mv = memoryview(out)
    try:
        _pread_aligned_into(
            fd,
            offset,
            size,
            file_size,
            mv,
            align=align,
            max_chunk=max_chunk,
        )
    finally:
        mv.release()
    return bytes(out)

_U8_F32 = np.arange(256, dtype=np.float32)
_U8_LO_F32 = (np.arange(256, dtype=np.uint8) & np.uint8(0x0F)).astype(np.float32)
_U8_HI_F32 = (np.arange(256, dtype=np.uint8) >> np.uint8(4)).astype(np.float32)
_U8_LOW6_F32 = (np.arange(256, dtype=np.uint8) & np.uint8(0x3F)).astype(np.float32)
_U8_HI6_F32 = (np.arange(256, dtype=np.uint8) >> np.uint8(2)).astype(np.float32)


def _decode_mx_to_f32(arr_mx: object) -> np.ndarray:
    """Zero-copy read of an MLX tensor (`bf16`/`fp16`/`fp32`) or NumPy array into `float32`."""
    if isinstance(arr_mx, np.ndarray):
        return np.asarray(arr_mx, dtype=np.float32)
    x_c = mx.contiguous(arr_mx)
    mx.eval(x_c)  # guard: allow-eval (rare cold-vocab candidate fallback)
    dt = x_c.dtype
    mv = memoryview(x_c)
    if dt == mx.bfloat16:
        view = np.frombuffer(mv, dtype=np.uint16).reshape(x_c.shape)
        return (view.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dt == mx.float16:
        view = np.frombuffer(mv, dtype=np.float16).reshape(x_c.shape)
        return view.astype(np.float32)
    if dt == mx.float32:
        return np.frombuffer(mv, dtype=np.float32).reshape(x_c.shape).copy()
    raise TypeError(f"Unsupported UMA candidate dtype: {dt}")


def _round_f32_to_bf16_f32(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u | np.uint32(0x00400000), u + rounding)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def _effective_softcap(softcap: float | None) -> float | None:
    """Return positive finite softcap value, or `None` when disabled / non-finite / bool."""
    if softcap is None or isinstance(softcap, bool):
        return None
    sc = float(softcap)
    if not math.isfinite(sc) or sc <= 0.0:
        return None
    return sc


def _zero_copy_np_view(arr: object, np_dt: object, shape: tuple[int, ...]) -> np.ndarray | None:
    """Return a zero-copy C-contiguous NumPy view over an MLX array, or `None` if strided/incompatible."""
    mv = memoryview(arr)  # type: ignore[arg-type]
    if not mv.c_contiguous:
        return None
    view = np.frombuffer(mv, dtype=np_dt)
    if view.size != math.prod(shape):
        return None
    return view.reshape(shape)


def _is_exact_mpp_linear(obj: object) -> bool:
    t = type(obj)
    return t.__name__ == "MppQuantizedLinear" and t.__module__ in (
        "fast_shared.mpp_linear",
        "fast_qwen3._mpp_linear",
    )


def _is_permuted_tied_embedding(obj: object) -> bool:
    return (
        type(obj).__name__ == "PermutedTiedEmbedding"
        and hasattr(obj, "old_to_perm")
        and hasattr(obj, "full_vocab")
        and hasattr(obj, "is_quantized")
    )


def _resolve_uma_target(mod: object) -> object | None:
    """Return the exact-type head target safe for direct UMA weight reading, else `None`."""
    if isinstance(mod, ColdLMHead):
        return None
    if isinstance(mod, HeadRows):
        return mod if type(mod) is HeadRows else None
    if _is_exact_mpp_linear(mod):
        inner = getattr(mod, "linear", None)
        return inner if type(inner) is nn.QuantizedLinear else None
    if isinstance(mod, nn.Module):
        if type(mod) in (nn.Embedding, nn.Linear, nn.QuantizedEmbedding, nn.QuantizedLinear):
            return mod
        if _is_permuted_tied_embedding(mod):
            return mod
        return None
    # Allow plain non-callable attribute structs (e.g. SimpleNamespace in unit tests)
    return None if callable(mod) else mod


class UmaCandidateHeadView:
    """Zero-byte-copy UMA pointer view for `O(K)` small-`K` (`<= 64`) candidate logit scoring (`fs-9pxn`, `fs-6n66`).

    Eliminates Metal command-buffer round-trip overhead (`~0.20–0.35 ms`) on active-vocab and
    pruned-vocab grammar fallbacks over contiguous unified-memory affine (`4`/`6`/`8`-bit) or
    dense (`bf16`/`fp16`/`fp32`) unbiased heads (`HeadRows`, `nn.Embedding`, `nn.Linear`,
    `nn.QuantizedEmbedding`, `nn.QuantizedLinear`, `PermutedTiedEmbedding`, `MppQuantizedLinear`).
    Honors `HeadRows.size` (ignoring `pad_for_qmv(8)` padding rows) and rejects custom `nn.Module`
    subclasses cleanly so callers fall back to exact GPU MLX.
    """

    def __init__(self, mod: object) -> None:
        self.mod = mod
        self.supported = False
        self.is_quant = False
        self.bits = 0
        self.group_size = 0
        self.vocab_size = 0
        self.in_dim = 0
        self.w_view: np.ndarray | None = None
        self.w_dtype: object | None = None
        self.s_view: np.ndarray | None = None
        self.b_view: np.ndarray | None = None
        self.s_is_bf16 = False
        self.s_is_f16 = False
        self.b_is_bf16 = False
        self.b_is_f16 = False
        self.old_to_perm: np.ndarray | None = None

        target = _resolve_uma_target(mod)
        if target is None or getattr(target, "bias", None) is not None:
            return
        try:
            is_head_rows = type(target) is HeadRows
            if is_head_rows:
                spec = target.spec
                if spec is not None:
                    if not isinstance(spec, Mapping):
                        return
                    is_q = True
                    bits = int(spec.get("bits", 0))
                    gs = int(spec.get("group_size", 0))
                    mode = str(spec.get("mode", ""))
                else:
                    is_q = False
                    bits = 0
                    gs = 0
                    mode = ""
                active_vocab = int(target.size)
            else:
                is_q = type(target) in (nn.QuantizedEmbedding, nn.QuantizedLinear) or bool(
                    getattr(target, "is_quantized", False)
                )
                bits = int(getattr(target, "bits", 0)) if is_q else 0
                gs = int(getattr(target, "group_size", 0)) if is_q else 0
                mode = str(getattr(target, "mode", "")) if is_q else ""
                w_probe = getattr(target, "weight")
                if getattr(w_probe, "ndim", 0) != 2:
                    return
                active_vocab = int(getattr(target, "full_vocab", w_probe.shape[0]))

            if active_vocab < 0:
                return

            raw_perm = getattr(target, "old_to_perm", None)
            perm_np: np.ndarray | None = None
            if raw_perm is not None:
                perm_np = np.asarray(raw_perm, dtype=np.int64)
                if perm_np.ndim != 1 or perm_np.size < active_vocab:
                    return

            if is_q:
                if bits not in (4, 6, 8) or mode != "affine" or gs <= 0:
                    return
                if (bits == 4 and gs % 2 != 0) or (bits == 6 and gs % 4 != 0):
                    return
                w_arr = getattr(target, "weight")
                s_arr = getattr(target, "scales")
                b_raw = getattr(target, "biases", None)
                if w_arr is None or s_arr is None:
                    return
                if w_arr.dtype != mx.uint32 or w_arr.ndim != 2 or s_arr.ndim != 2:
                    return
                if s_arr.dtype not in (mx.bfloat16, mx.float16, mx.float32):
                    return
                if b_raw is not None and (
                    b_raw.ndim != 2
                    or b_raw.shape != s_arr.shape
                    or b_raw.dtype not in (mx.bfloat16, mx.float16, mx.float32)
                ):
                    return
                phys_rows = int(w_arr.shape[0])
                if active_vocab > phys_rows or int(s_arr.shape[0]) < active_vocab:
                    return
                if perm_np is not None and active_vocab > 0:
                    p_slice = perm_np[:active_vocab]
                    if int(p_slice.min()) < 0 or int(p_slice.max()) >= phys_rows:
                        return
                    if int(p_slice.max()) >= int(s_arr.shape[0]):
                        return
                in_dim = int(s_arr.shape[1]) * gs
                if in_dim <= 0 or (in_dim * bits) % 32 != 0 or int(w_arr.shape[1]) != (in_dim * bits) // 32:
                    return

                w_view = _zero_copy_np_view(w_arr, np.uint32, tuple(int(d) for d in w_arr.shape))
                self.s_is_bf16 = s_arr.dtype == mx.bfloat16
                self.s_is_f16 = s_arr.dtype == mx.float16
                s_np_dt = np.uint16 if self.s_is_bf16 else (np.float16 if self.s_is_f16 else np.float32)
                s_view = _zero_copy_np_view(s_arr, s_np_dt, tuple(int(d) for d in s_arr.shape))
                b_view: np.ndarray | None = None
                if b_raw is not None:
                    self.b_is_bf16 = b_raw.dtype == mx.bfloat16
                    self.b_is_f16 = b_raw.dtype == mx.float16
                    b_np_dt = np.uint16 if self.b_is_bf16 else (np.float16 if self.b_is_f16 else np.float32)
                    b_view = _zero_copy_np_view(b_raw, b_np_dt, tuple(int(d) for d in b_raw.shape))
                    if b_view is None:
                        return
                if w_view is None or s_view is None:
                    return
                self.w_view = w_view
                self.s_view = s_view
                self.b_view = b_view
                self.old_to_perm = perm_np
                self.is_quant = True
                self.bits = bits
                self.group_size = gs
                self.vocab_size = active_vocab
                self.in_dim = in_dim
                self.supported = True
            elif hasattr(target, "weight") and getattr(target, "weight").dtype in (
                mx.bfloat16,
                mx.float16,
                mx.float32,
            ):
                w_arr = getattr(target, "weight")
                if w_arr.ndim != 2:
                    return
                phys_rows = int(w_arr.shape[0])
                if active_vocab > phys_rows:
                    return
                if perm_np is not None and active_vocab > 0:
                    p_slice = perm_np[:active_vocab]
                    if int(p_slice.min()) < 0 or int(p_slice.max()) >= phys_rows:
                        return
                self.w_dtype = w_arr.dtype
                w_np_dt = (
                    np.uint16
                    if self.w_dtype == mx.bfloat16
                    else (np.float16 if self.w_dtype == mx.float16 else np.float32)
                )
                w_view = _zero_copy_np_view(w_arr, w_np_dt, tuple(int(d) for d in w_arr.shape))
                if w_view is None:
                    return
                self.w_view = w_view
                self.old_to_perm = perm_np
                self.vocab_size = active_vocab
                self.in_dim = int(w_arr.shape[1])
                self.supported = True
        except (AttributeError, BufferError, IndexError, ValueError, TypeError):
            self.supported = False

    def score_1d(
        self,
        x_row: object,
        valid_ids: np.ndarray,
        *,
        softcap: float | None = None,
        round_to_bf16: bool = False,
        max_k: int = UMA_CANDIDATE_MAX_K,
    ) -> np.ndarray | None:
        """Score `valid_ids` rows directly in UMA CPU memory; return `None` to defer to GPU MLX."""
        if not self.supported or self.w_view is None:
            return None
        cids = np.asarray(valid_ids, dtype=np.int64).reshape(-1)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        in_bounds = (cids >= 0) & (cids < self.vocab_size)
        if not bool(np.any(in_bounds)):
            return np.full(cids.size, -np.inf, dtype=np.float32)

        ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
        uniq_ids, inv = np.unique(ids_in, return_inverse=True)
        if uniq_ids.size > int(max_k):
            return None
        has_dups = uniq_ids.size != ids_in.size
        score_ids = uniq_ids if has_dups else ids_in
        row_idx = self.old_to_perm[score_ids] if self.old_to_perm is not None else score_ids

        try:
            x_f32 = _decode_mx_to_f32(x_row).reshape(-1)
        except (BufferError, ValueError, TypeError):
            return None
        if x_f32.size != self.in_dim:
            return None

        if self.is_quant:
            assert self.s_view is not None
            w_sub = self.w_view[row_idx]
            s_raw = self.s_view[row_idx]
            s_sub = (
                (s_raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
                if self.s_is_bf16
                else s_raw.astype(np.float32)
            )
            b_sub: np.ndarray | None = None
            if self.b_view is not None:
                b_raw = self.b_view[row_idx]
                b_sub = (
                    (b_raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    if self.b_is_bf16
                    else b_raw.astype(np.float32)
                )

            k_rows, n_groups = s_sub.shape
            gs = self.group_size
            xg = x_f32.reshape(n_groups, gs)
            if self.bits == 4:
                bu = w_sub.view(np.uint8).reshape(k_rows, n_groups, gs // 2)
                bu_t = bu.transpose(1, 0, 2)
                xe = xg[:, 0::2, None]
                xo = xg[:, 1::2, None]
                qx = (_U8_LO_F32[bu_t] @ xe + _U8_HI_F32[bu_t] @ xo)[..., 0].T
            elif self.bits == 6:
                # MLX 6-bit affine packs 4 six-bit codes per 3 little-endian bytes (16 codes / 3 uint32).
                bu = w_sub.view(np.uint8).reshape(k_rows, n_groups, gs // 4, 3)
                bt = bu.transpose(1, 0, 2, 3)
                b0 = bt[..., 0]
                b1 = bt[..., 1]
                b2 = bt[..., 2]
                c0 = _U8_LOW6_F32[b0]
                c1 = _U8_F32[(b0 >> np.uint8(6)) | ((b1 & np.uint8(0x0F)) << np.uint8(2))]
                c2 = _U8_F32[(b1 >> np.uint8(4)) | ((b2 & np.uint8(0x03)) << np.uint8(4))]
                c3 = _U8_HI6_F32[b2]
                qx = (
                    c0 @ xg[:, 0::4, None]
                    + c1 @ xg[:, 1::4, None]
                    + c2 @ xg[:, 2::4, None]
                    + c3 @ xg[:, 3::4, None]
                )[..., 0].T
            else:
                bu = w_sub.view(np.uint8).reshape(k_rows, n_groups, gs)
                qx = (_U8_F32[bu.transpose(1, 0, 2)] @ xg[:, :, None])[..., 0].T
            group_term = qx * s_sub
            if b_sub is not None:
                group_term = group_term + b_sub * xg.sum(axis=1)[None, :]
            lg = np.sum(group_term, axis=1, dtype=np.float32)
        else:
            w_raw = self.w_view[row_idx]
            w_f32 = (
                (w_raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
                if self.w_dtype == mx.bfloat16
                else w_raw.astype(np.float32)
            )
            lg = w_f32 @ x_f32

        if round_to_bf16:
            lg = _round_f32_to_bf16_f32(lg)
        eff_sc = _effective_softcap(softcap)
        if eff_sc is not None:
            lg = (np.tanh(lg.astype(np.float32) * (1.0 / eff_sc)) * eff_sc).astype(np.float32)
        else:
            lg = lg.astype(np.float32, copy=False)

        if has_dups:
            lg = lg[inv]
        if bool(np.all(in_bounds)):
            return lg
        out = np.full(cids.size, -np.inf, dtype=np.float32)
        out[in_bounds] = lg
        return out


def _score_sliced_head_rows_1d(
    sub: "HeadRows",
    x_1d: mx.array,
    *,
    round_to_bf16: bool,
    eff_sc: float | None,
) -> np.ndarray:
    """Score a pre-sliced `HeadRows` subset in BF16 or FP32 with zero-bias synthesis for unbiased affine."""
    is_affine = sub.spec is not None and str(sub.spec.get("mode", "")) == "affine"
    if round_to_bf16:
        eval_sub = (
            HeadRows(
                sub.weight,
                sub.scales,
                mx.zeros_like(sub.scales),
                spec=sub.spec,
                bias=sub.bias,
            )
            if (is_affine and sub.biases is None and sub.scales is not None)
            else sub
        )
        y_mx = eval_sub.exact_row(x_1d)
        if y_mx.dtype != mx.bfloat16:
            y_mx = y_mx.astype(mx.bfloat16)
    else:
        x_f32_mx = x_1d.astype(mx.float32)  # guard: allow-fp32
        if sub.spec is not None:
            s_arg = (
                sub.scales.astype(mx.float32)  # guard: allow-fp32
                if (is_affine and sub.scales is not None)
                else sub.scales
            )
            if is_affine and sub.biases is None and s_arg is not None:
                b_arg = mx.zeros_like(s_arg)
            elif is_affine and sub.biases is not None:
                b_arg = sub.biases.astype(mx.float32)  # guard: allow-fp32
            else:
                b_arg = sub.biases
            w_f32 = mx.dequantize(
                sub.weight,
                s_arg,
                b_arg,
                **sub.spec,
                dtype=mx.float32,  # guard: allow-fp32
            )
        else:
            w_f32 = sub.weight.astype(mx.float32)  # guard: allow-fp32
        y_mx = w_f32 @ x_f32_mx
        if sub.bias is not None:
            y_mx = y_mx + sub.bias.astype(mx.float32)  # guard: allow-fp32
    lg = _decode_mx_to_f32(y_mx).reshape(-1)
    if eff_sc is not None:
        lg = (np.tanh(lg * (1.0 / eff_sc)) * eff_sc).astype(np.float32)
    return lg


def score_candidate_rows_1d(
    head: object,
    x_row: object,
    valid_ids: object,
    *,
    uma_view: UmaCandidateHeadView | None = None,
    softcap: float | None = None,
    round_to_bf16: bool = False,
    max_uma_k: int = UMA_CANDIDATE_MAX_K,
) -> np.ndarray | None:
    """Score `O(K)` candidate logits using zero-copy UMA (`K <= max_uma_k`) with exact MLX row-slice fallback (`fs-6n66`).

    Returns `float32 [K]` (with `-inf` for out-of-bounds token IDs), or `None` when `head` is a
    custom/unrecognized subclass or `x_row` is dimension-incompatible so callers fall back to full `head(x)`.
    """
    cids = np.asarray(valid_ids, dtype=np.int64).reshape(-1)
    if cids.size == 0:
        return np.empty(0, dtype=np.float32)

    eff_sc = _effective_softcap(softcap)
    view = uma_view if uma_view is not None else UmaCandidateHeadView(head)
    if view.supported:
        uma_out = view.score_1d(
            x_row,
            cids,
            softcap=eff_sc,
            round_to_bf16=round_to_bf16,
            max_k=max_uma_k,
        )
        if uma_out is not None:
            return uma_out

    if type(head) is HeadRows:
        v_size = int(head.size)
        in_bounds = (cids >= 0) & (cids < v_size)
        if not bool(np.any(in_bounds)):
            return np.full(cids.size, -np.inf, dtype=np.float32)
        ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
        uniq_ids, inv = np.unique(ids_in, return_inverse=True)
        has_dups = uniq_ids.size != ids_in.size
        score_ids = uniq_ids if has_dups else ids_in
        x_mx = (
            x_row
            if isinstance(x_row, mx.array)
            else mx.array(np.asarray(x_row, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        )
        x_1d = x_mx.reshape(-1)
        expected_in = (
            int(head.scales.shape[1]) * int(head.spec["group_size"])
            if head.spec is not None and head.scales is not None
            else int(head.weight.shape[1])
        )
        if int(x_1d.size) != expected_in:
            return None
        sub = head.select(score_ids.astype(np.int32))
        lg = _score_sliced_head_rows_1d(
            sub, x_1d, round_to_bf16=round_to_bf16, eff_sc=eff_sc
        )
        if has_dups:
            lg = lg[inv]
        if bool(np.all(in_bounds)):
            return lg
        out = np.full(cids.size, -np.inf, dtype=np.float32)
        out[in_bounds] = lg
        return out

    # Fallback to exact O(K) MLX slicing for standard sliceable heads (nn.Linear/Embedding/Quantized/Permuted/Cold/MPP)
    from .chunked_head import _resolve_head, project_candidate_head_rows

    spec_h = _resolve_head(head, allow_callable=False)
    if spec_h is None:
        return None
    vocab_size: int | None = (
        int(view.vocab_size)
        if view.supported
        else (int(spec_h.vocab_size) if spec_h.vocab_size is not None else None)
    )

    x_mx = (
        x_row
        if isinstance(x_row, mx.array)
        else mx.array(np.asarray(x_row, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    )
    x_1d = x_mx.reshape(-1)

    # Handle unbiased affine (`biases=None`) non-HeadRows quantized heads cleanly at K > max_uma_k
    if (
        spec_h.kind == "quantized"
        and spec_h.mode == "affine"
        and spec_h.biases is None
        and spec_h.weight is not None
        and spec_h.scales is not None
    ):
        v_sz = int(vocab_size) if vocab_size is not None else int(spec_h.weight.shape[0])
        in_bounds = (cids >= 0) & (cids < v_sz)
        if not bool(np.any(in_bounds)):
            return np.full(cids.size, -np.inf, dtype=np.float32)
        expected_in = int(spec_h.scales.shape[1]) * int(spec_h.group_size)
        if int(x_1d.size) != expected_in:
            return None
        ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
        uniq_ids, inv = np.unique(ids_in, return_inverse=True)
        has_dups = uniq_ids.size != ids_in.size
        score_ids = uniq_ids if has_dups else ids_in
        score_ids_mx = mx.array(score_ids.astype(np.int32), dtype=mx.int32)
        row_ids_mx = (
            mx.take(spec_h.old_to_perm_mx, score_ids_mx, axis=0)
            if spec_h.old_to_perm_mx is not None
            else score_ids_mx
        )
        sub_bias = mx.take(spec_h.bias, score_ids_mx, axis=0) if spec_h.bias is not None else None
        sub = HeadRows(
            mx.take(spec_h.weight, row_ids_mx, axis=0),
            mx.take(spec_h.scales, row_ids_mx, axis=0),
            None,
            spec={"group_size": int(spec_h.group_size), "bits": int(spec_h.bits), "mode": "affine"},
            bias=sub_bias,
        )
        lg = _score_sliced_head_rows_1d(
            sub, x_1d, round_to_bf16=round_to_bf16, eff_sc=eff_sc
        )
        if has_dups:
            lg = lg[inv]
        if bool(np.all(in_bounds)):
            return lg
        out = np.full(cids.size, -np.inf, dtype=np.float32)
        out[in_bounds] = lg
        return out

    try:
        sliced = project_candidate_head_rows(
            head,
            x_1d.reshape(1, -1),
            cids,
            precision=("native" if round_to_bf16 else "fp32"),
            softcap=(None if (round_to_bf16 and eff_sc is not None) else eff_sc),
        )
    except ValueError:
        return None
    if sliced is None:
        return None
    if round_to_bf16 and eff_sc is not None:
        lg = _decode_mx_to_f32(sliced).reshape(-1)
        lg = _round_f32_to_bf16_f32(lg)
        lg = (np.tanh(lg * (1.0 / eff_sc)) * eff_sc).astype(np.float32)
        if vocab_size is not None:
            oob_mask = (cids < 0) | (cids >= vocab_size)
            if bool(np.any(oob_mask)):
                lg = np.where(oob_mask, np.float32(-np.inf), lg)
        return lg
    if round_to_bf16 and sliced.dtype != mx.bfloat16:
        sliced = sliced.astype(mx.bfloat16)
    return _decode_mx_to_f32(sliced).reshape(-1)


def _empty_mx_for_kind(shape: tuple[int, ...], kind: str) -> Any:
    """Allocate an empty MLX CPU array matching safetensors `kind` (with BF16 uint16 view)."""
    mx_dt = _SAFETENSORS_MX_DTYPES.get(kind) if sys.byteorder == "little" else None
    if mx_dt is not None:
        empty = mx.zeros(shape, dtype=mx_dt, stream=mx.cpu)
        return empty.view(mx.bfloat16) if kind == "BF16" else empty
    arr = mx.array(np.empty(shape, dtype=np.dtype(SAFETENSORS_DTYPES[kind])))
    return arr.view(mx.bfloat16) if kind == "BF16" else arr


def _try_alloc_zero_copy_mx_view(
    shape: tuple[int, ...], kind: str
) -> tuple[Any | None, np.ndarray | None]:
    """Allocate an MLX CPU array + zero-copy writable NumPy view, or `(None, None)` on fallback."""
    if mx is None or sys.byteorder != "little":
        return None, None
    mx_dt = _SAFETENSORS_MX_DTYPES.get(kind)
    if mx_dt is None:
        return None, None
    dt = np.dtype(SAFETENSORS_DTYPES[kind])
    dst = mx.zeros(shape, dtype=mx_dt, stream=mx.cpu)
    mx.eval(dst)  # guard: allow-eval
    try:
        view = np.array(dst, copy=False)
    except (TypeError, ValueError, BufferError):
        del dst
        return None, None
    if (
        view.dtype == dt
        and view.shape == shape
        and view.flags.c_contiguous
        and view.flags.writeable
        and (
            view.nbytes == 0
            or (
                not view.flags.owndata
                and view.base is not None
                and all(s > 0 for s in view.strides)
            )
        )
    ):
        return dst, view
    del view, dst
    return None, None


@dataclass(frozen=True)
class SafeTensorRange:
    """Typed row-addressable slice view into a `SafeTensorMMap` file."""

    file: "SafeTensorMMap"
    offset: int
    shape: tuple[int, ...]
    kind: str

    @property
    def row_bytes(self) -> int:
        return math.prod(self.shape[1:]) * np.dtype(SAFETENSORS_DTYPES[self.kind]).itemsize

    def read(self, row: int = 0, count: int = 1) -> bytes:
        if (
            isinstance(row, (bool, np.bool_))
            or not isinstance(row, (int, np.integer))
            or isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
        ):
            raise ValueError("row and count must be integers, not bool")
        row_i = int(row)
        cnt_i = int(count)
        if row_i < 0 or cnt_i < 0 or row_i + cnt_i > (self.shape[0] if self.shape else 1):
            raise ValueError("row range outside safetensors tensor")
        return self.file.read(self.offset + row_i * self.row_bytes, cnt_i * self.row_bytes)

    def read_row_into(self, row: int, dst: np.ndarray) -> None:
        if isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, np.integer)):
            raise ValueError("row must be an integer, not bool")
        row_i = int(row)
        if row_i < 0 or row_i >= (self.shape[0] if self.shape else 1):
            raise ValueError("row index outside safetensors tensor")
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        row_shape = self.shape[1:]
        if dst.dtype != dt or dst.shape != row_shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {row_shape}/{dt}"
            )
        byte_off = self.offset + row_i * self.row_bytes
        mm = self.file._map
        if mm is not None:
            view = np.frombuffer(
                mm, dtype=dt, count=math.prod(row_shape), offset=byte_off
            ).reshape(row_shape)
            np.copyto(dst, view)
            del view
            return
        if dst.flags.c_contiguous and dst.flags.writeable:
            raw_mv = memoryview(dst)
            try:
                byte_mv = raw_mv.cast("B")
                try:
                    self.file.read_into(byte_off, self.row_bytes, byte_mv)
                finally:
                    byte_mv.release()
            finally:
                raw_mv.release()
            return
        raw = self.file.read(byte_off, self.row_bytes)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(row_shape))

    def read_rows_into(self, start_row: int, count: int, dst: np.ndarray) -> None:
        """Read `count` contiguous rows starting at `start_row` directly into `dst` (zero-copy)."""
        if (
            isinstance(start_row, (bool, np.bool_))
            or not isinstance(start_row, (int, np.integer))
            or isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
        ):
            raise ValueError("start_row and count must be integers, not bool")
        row0 = int(start_row)
        n_rows = int(count)
        total_rows = self.shape[0] if self.shape else 1
        if row0 < 0 or n_rows < 0 or row0 + n_rows > total_rows:
            raise ValueError("row range outside safetensors tensor")
        if self.file._fd is None and self.file._map is None:
            raise RuntimeError("SafeTensorMMap is closed")
        if not isinstance(dst, np.ndarray):
            raise ValueError(f"destination must be a numpy ndarray, got {type(dst)!r}")
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        expected_shape = (n_rows, *self.shape[1:])
        if dst.dtype != dt or dst.shape != expected_shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {expected_shape}/{dt}"
            )
        if not dst.flags.c_contiguous or not dst.flags.writeable:
            raise ValueError(
                "destination array must be C-contiguous and writeable for read_rows_into"
            )
        nbytes = n_rows * self.row_bytes
        if nbytes == 0:
            return
        byte_off = self.offset + row0 * self.row_bytes
        mv = memoryview(dst)
        try:
            byte_mv = mv.cast("B")
            try:
                self.file.read_into(byte_off, nbytes, byte_mv)
            finally:
                byte_mv.release()
        finally:
            mv.release()

    def read_all_into(self, dst: np.ndarray) -> None:
        if self.file._fd is None and self.file._map is None:
            raise RuntimeError("SafeTensorMMap is closed")
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        if dst.dtype != dt or dst.shape != self.shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {self.shape}/{dt}"
            )
        n_elem = math.prod(self.shape)
        if n_elem == 0:
            return
        mm = self.file._map
        if mm is not None:
            view = np.frombuffer(
                mm, dtype=dt, count=n_elem, offset=self.offset
            ).reshape(self.shape)
            np.copyto(dst, view)
            del view
            return
        nbytes = n_elem * dt.itemsize
        if dst.flags.c_contiguous and dst.flags.writeable:
            mv = memoryview(dst)
            try:
                byte_mv = mv.cast("B")
                try:
                    self.file.read_into(self.offset, nbytes, byte_mv)
                finally:
                    byte_mv.release()
            finally:
                mv.release()
            return
        raw = self.file.read(self.offset, nbytes)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(self.shape))

    def read_rows_to_mx(self, start_row: int, count: int) -> Any:
        """Read `count` contiguous rows starting at `start_row` directly into a zero-copy MLX array."""
        if mx is None:
            raise ImportError("mlx is required for SafeTensorRange.read_rows_to_mx")
        if (
            isinstance(start_row, (bool, np.bool_))
            or not isinstance(start_row, (int, np.integer))
            or isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
        ):
            raise ValueError("start_row and count must be integers, not bool")
        row0 = int(start_row)
        n_rows = int(count)
        total_rows = self.shape[0] if self.shape else 1
        if row0 < 0 or n_rows < 0 or row0 + n_rows > total_rows:
            raise ValueError("row range outside safetensors tensor")
        if self.file._fd is None and self.file._map is None:
            raise RuntimeError("SafeTensorMMap is closed")
        out_shape = (n_rows, *self.shape[1:])
        if n_rows == 0 or math.prod(out_shape) == 0:
            return _empty_mx_for_kind(out_shape, self.kind)
        dst, view = _try_alloc_zero_copy_mx_view(out_shape, self.kind)
        if dst is not None and view is not None:
            self.read_rows_into(row0, n_rows, view)
            del view
            return dst.view(mx.bfloat16) if self.kind == "BF16" else dst
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        buf = np.empty(out_shape, dtype=dt)
        self.read_rows_into(row0, n_rows, buf)
        arr = mx.array(buf)
        del buf
        return arr.view(mx.bfloat16) if self.kind == "BF16" else arr

    def read_all_to_mx(self) -> Any:
        """Read the full tensor directly into a zero-copy MLX array without NumPy staging."""
        if mx is None:
            raise ImportError("mlx is required for SafeTensorRange.read_all_to_mx")
        if self.file._fd is None and self.file._map is None:
            raise RuntimeError("SafeTensorMMap is closed")
        out_shape = self.shape
        if math.prod(out_shape) == 0:
            return _empty_mx_for_kind(out_shape, self.kind)
        dst, view = _try_alloc_zero_copy_mx_view(out_shape, self.kind)
        if dst is not None and view is not None:
            self.read_all_into(view)
            del view
            return dst.view(mx.bfloat16) if self.kind == "BF16" else dst
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        buf = np.empty(out_shape, dtype=dt)
        self.read_all_into(buf)
        arr = mx.array(buf)
        del buf
        return arr.view(mx.bfloat16) if self.kind == "BF16" else arr


class SafeTensorMMap:
    """Read only the safetensors header and requested byte ranges. Positional reads share no cursor."""

    def __init__(
        self,
        path: str | Path,
        *,
        use_mmap: bool | None = None,
        nocache: bool = False,
    ) -> None:
        self.path = Path(path)
        self._fd: int | None = os.open(self.path, os.O_RDONLY)
        self.rdahead_disabled: bool = False
        self.nocache: bool = False
        self._nocache_requested: bool = bool(nocache)
        # On Darwin, `F_NOCACHE` has no effect on `mmap` demand page faults (16 KiB vm_fault cliff
        # + UBC bloat), so default `use_mmap=False` whenever `nocache=True` unless caller opts in.
        self.use_mmap: bool = (not self._nocache_requested) if use_mmap is None else bool(use_mmap)
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(self._fd, _DARWIN_F_RDAHEAD, 0)  # F_RDAHEAD = 0 for random row reads
                self.rdahead_disabled = True
            except OSError:
                pass
            if self._nocache_requested:
                # Never pair `F_RDADVISE` with `F_NOCACHE` (2.58x slower on Darwin NVMe).
                self.set_nocache(True)
        self._map: mmap.mmap | None = None
        try:
            st = os.fstat(self._fd)
            self.size = st.st_size
            self.identity = self._identity(st)
            (header_size,) = struct.unpack("<Q", self.read(0, 8))
            if not 0 < header_size <= min(self.size - 8, 100_000_000):
                raise ValueError("invalid safetensors header size")
            header = self.read(8, header_size)
            self.header_digest = hashlib.sha256(header).hexdigest()
            self.tensors = json.loads(header)
            if not isinstance(self.tensors, dict):
                raise ValueError("invalid safetensors header")
            self.data_offset = 8 + header_size
            if self.use_mmap:
                self.map()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def unchanged(self) -> bool:
        if self._fd is None:
            raise RuntimeError("SafeTensorMMap is closed")
        return self.identity == self._identity(os.fstat(self._fd))

    def read(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("safetensors byte range outside file")
        if self._map is None and self._fd is None:
            raise RuntimeError("SafeTensorMMap is closed")
        if size == 0:
            return b""
        if self._map is not None:
            return self._map[offset : offset + size]
        if self._fd is None:
            raise RuntimeError("SafeTensorMMap is closed")
        if self.nocache or self._nocache_requested:
            return _pread_aligned(self._fd, offset, size, self.size)
        return _pread_exact(self._fd, size, offset)

    def read_into(self, offset: int, size: int, dst_mv: memoryview) -> None:
        """Read `size` bytes at `offset` directly into writable byte `memoryview` `dst_mv`."""
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("safetensors byte range outside file")
        if len(dst_mv) != size:
            raise ValueError(f"destination byte length {len(dst_mv)} != {size}")
        if dst_mv.readonly:
            raise TypeError("cannot modify read-only memory")
        if self._map is None and self._fd is None:
            raise RuntimeError("SafeTensorMMap is closed")
        if size == 0:
            return
        if self._map is not None:
            mm_mv = memoryview(self._map)
            try:
                src_mv = mm_mv[offset : offset + size]
                try:
                    dst_mv[:] = src_mv
                finally:
                    src_mv.release()
            finally:
                mm_mv.release()
            return
        if self._fd is None:
            raise RuntimeError("SafeTensorMMap is closed")
        if self.nocache or self._nocache_requested:
            _pread_aligned_into(self._fd, offset, size, self.size, dst_mv)
            return
        _pread_exact_into(self._fd, size, offset, dst_mv)

    def set_nocache(self, enabled: bool) -> bool:
        """Toggle Darwin `F_NOCACHE` on the open descriptor to spare UBC/UMA."""
        self._nocache_requested = bool(enabled)
        if sys.platform != "darwin" or self._fd is None:
            self.nocache = False
            return False
        try:
            fcntl.fcntl(self._fd, _DARWIN_F_NOCACHE, 1 if enabled else 0)  # F_NOCACHE
            self.nocache = bool(enabled)
            return self.nocache
        except OSError:
            return False

    def map(self) -> "SafeTensorMMap":
        """Use read-only mmap instead of pread for this file."""
        if self._map is None:
            if self._fd is None:
                raise RuntimeError("SafeTensorMMap is closed")
            self._map = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        return self

    def tensor(self, name: str) -> SafeTensorRange:
        info = self.tensors[name]
        kind = info["dtype"]
        shape = tuple(info["shape"])
        lo, hi = info["data_offsets"]
        if (
            kind not in SAFETENSORS_DTYPES
            or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape)
            or lo < 0
            or hi - lo != math.prod(shape) * np.dtype(SAFETENSORS_DTYPES[kind]).itemsize
            or self.data_offset + hi > self.size
        ):
            raise ValueError(f"unsupported or invalid safetensors range for {name}")
        return SafeTensorRange(self, self.data_offset + lo, shape, kind)

    def close(self) -> None:
        mm = getattr(self, "_map", None)
        self._map = None
        fd = getattr(self, "_fd", None)
        self._fd = None
        first_exc: BaseException | None = None
        try:
            if mm is not None:
                try:
                    mm.close()
                except BaseException as exc:
                    first_exc = exc
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> "SafeTensorMMap":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_NN_MODULE_BASE: type[Any] = nn.Module if nn is not None else object


class HeadRows(_NN_MODULE_BASE):
    """Subset-selectable, QMV-8-aligned LM head supporting affine quantized & BF16 exact_row."""

    def __init__(self, weight, scales=None, biases=None, *, spec=None, bias=None):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.spec = spec
        self.bias = bias
        self._active_size = weight.shape[0]

    @property
    def size(self) -> int:
        return self._active_size

    def pad_for_qmv(self, multiple: int = 8) -> "HeadRows":
        """Align affine weights to the fast QMV kernel without adding logical token IDs."""
        if multiple < 1:
            raise ValueError("row alignment must be positive")
        count = (-self.size) % multiple
        if self.spec is None or self.spec["mode"] != "affine" or not count:
            return self
        if self.weight.shape[0] == self.size + count:
            return self

        def pad(x):
            if x is None:
                return None
            return mx.pad(x[: self.size], [(0, count), *[(0, 0)] * (x.ndim - 1)])

        head = HeadRows(
            pad(self.weight),
            pad(self.scales),
            pad(self.biases),
            spec=self.spec,
            bias=pad(self.bias),
        )
        head._active_size = self.size
        return head

    def select(self, indices) -> "HeadRows":
        if not isinstance(indices, (slice, mx.array)):
            indices = mx.array(np.asarray(indices, dtype=np.int32))

        def rows(x):
            return None if x is None else x[: self.size][indices]

        return HeadRows(
            rows(self.weight),
            rows(self.scales),
            rows(self.biases),
            spec=self.spec,
            bias=rows(self.bias),
        )

    def __call__(self, x):
        if self.spec is not None:
            y = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                **self.spec,
            )
        else:
            y = x @ self.weight.T
        y = y if self.bias is None else y + self.bias
        return y[..., : self.size]

    def exact_row(self, x):
        """Use shared decode kernels on the native formats they support."""
        row = x.reshape(1, 1, -1)
        result = None
        if self.spec is None:
            result = multi_row_gemv_exact_bf16(row, self.weight)
        elif self.spec["mode"] == "affine" and self.biases is not None:
            result = multi_row_qmv_exact_bf16(
                row,
                self.weight,
                self.scales,
                self.biases,
                group_size=self.spec["group_size"],
                bits=self.spec["bits"],
            )
        if result is None:
            return self(x)
        result = result.reshape(-1)
        if self.bias is not None:
            result = result + self.bias
        return result[: self.size]


def _mlx_tensor(payload: bytes, kind: str, shape: tuple[int, ...]) -> mx.array:
    values = mx.array(np.frombuffer(payload, dtype=SAFETENSORS_DTYPES[kind]).reshape(shape))
    return values.view(mx.bfloat16) if kind == "BF16" else values


def restore_fp8(weight, scale, block_size, row_ids=None):
    br, bc = block_size
    r = (
        mx.arange(weight.shape[-2])
        if row_ids is None
        else mx.array(np.asarray(row_ids, dtype=np.int32))
    )
    c = mx.arange(weight.shape[-1])
    return (
        mx.from_fp8(weight, dtype=mx.bfloat16)
        * scale[..., (r // br)[:, None], (c // bc)[None, :]]
    ).astype(mx.bfloat16)


class ColdLMHead:
    """Zero-wired-RAM mmap LM head holding only file mappings until fallback needs output rows."""

    wired_bytes = 0

    def __init__(
        self,
        sources,
        active_vocab_size: int,
        *,
        spec=None,
        fp8_block_size=None,
        nocache: bool = True,
        use_mmap: bool | None = None,
    ):
        self.size = active_vocab_size
        self.spec = spec
        self.fp8_block_size = fp8_block_size
        self.nocache = bool(nocache)
        self.use_mmap = (not self.nocache) if use_mmap is None else bool(use_mmap)
        self._files = ExitStack()
        self._closed: bool = False
        files: dict[Path, SafeTensorMMap] = {}
        self._tensors: dict[str, SafeTensorRange] = {}
        try:
            for field, (path, key) in sources.items():
                p = Path(path)
                if p not in files:
                    files[p] = self._files.enter_context(
                        SafeTensorMMap(p, use_mmap=self.use_mmap, nocache=self.nocache)
                    )
                self._tensors[field] = files[p].tensor(key)
        except BaseException:
            self.close()
            raise

    def _read_fields(self, runs):
        if self._closed:
            raise RuntimeError("ColdLMHead is closed")
        fields = {}
        non_empty_runs = [(int(run[0]), len(run)) for run in runs if len(run) > 0]
        count = sum(cnt for _, cnt in non_empty_runs)
        for name, t in self._tensors.items():
            if name != "weight_scale_inv":
                if count == 0:
                    fields[name] = t.read_rows_to_mx(0, 0)
                elif len(non_empty_runs) == 1:
                    start_row, cnt = non_empty_runs[0]
                    fields[name] = t.read_rows_to_mx(start_row, cnt)
                else:
                    out_shape = (count, *t.shape[1:])
                    dst, view = _try_alloc_zero_copy_mx_view(out_shape, t.kind)
                    if dst is not None and view is not None:
                        cursor = 0
                        for start_row, cnt in non_empty_runs:
                            t.read_rows_into(start_row, cnt, view[cursor : cursor + cnt])
                            cursor += cnt
                        del view
                        fields[name] = dst.view(mx.bfloat16) if t.kind == "BF16" else dst
                    else:
                        dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
                        buf = np.empty(out_shape, dtype=dt)
                        cursor = 0
                        for start_row, cnt in non_empty_runs:
                            t.read_rows_into(start_row, cnt, buf[cursor : cursor + cnt])
                            cursor += cnt
                        arr = mx.array(buf)
                        del buf
                        fields[name] = arr.view(mx.bfloat16) if t.kind == "BF16" else arr
        return fields

    def _restore(self, fields, ordered):
        if self._closed:
            raise RuntimeError("ColdLMHead is closed")
        if self.fp8_block_size is not None:
            scale = self._tensors["weight_scale_inv"]
            values = scale.read_all_to_mx()
            fields["weight"] = restore_fp8(
                fields["weight"], values, self.fp8_block_size, ordered
            )
        return HeadRows(**fields, spec=self.spec)

    def rows(self, indices) -> HeadRows:
        if self._closed:
            raise RuntimeError("ColdLMHead is closed")
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.size)
            if step == 1:
                run = range(start, stop)
                return self._restore(self._read_fields([run]), run)
            indices = range(start, stop, step)
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or np.any((idx < 0) | (idx >= self.size)):
            raise IndexError("LM head row outside the active vocabulary")
        if idx.size == 0:
            return self.rows(slice(0, 0))
        ordered, inverse = np.unique(idx, return_inverse=True)
        runs = np.split(ordered, np.flatnonzero(np.diff(ordered) != 1) + 1)
        head = self._restore(self._read_fields(runs), ordered)
        return head if np.array_equal(ordered, idx) else head.select(inverse)

    def compute_full_logits_1d(self, hidden) -> mx.array:
        if self._closed:
            raise RuntimeError("ColdLMHead is closed")
        x = hidden.reshape(-1)
        tiles = []
        for start in range(0, self.size, _TILE_ROWS):
            y = self.rows(slice(start, start + _TILE_ROWS)).exact_row(x)
            mx.eval(y)  # guard: allow-eval
            tiles.append(y)
        return mx.concatenate(tiles)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        files = getattr(self, "_files", None)
        if files is not None:
            files.close()

    def __enter__(self) -> "ColdLMHead":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Exact `Q8_g64 -> hi4 + lo4` Vertical Bit-Weaving (`fs-l7rs` Part B)
#
# Guardrails (Wave-3 audited):
#   - NEVER apply `W^perp` row-centering on 248K `lm_head` (KILLED).
#   - NEVER duplicate resident Q6/Q8 + `ceil_f16` polish on tied embeddings (KILLED):
#     strictly scoped to SSD-backed `ColdLMHead` and untied `lm_head` models.
#   - Mandatory upward-rounded `ceil_f16` (`mesc_pruner._fp16_ceil`, `np.nextafter`
#     toward `+inf`) +2 B/row residual l2 norm + `(1 + 1e-3)` FP32 dot margin.
#   - Mandatory `< 5 us` Pass-1 runtime union-fraction gate `|S_union(B)| / V <= 0.35`
#     failing closed to sequential `lo4` when the union expands.
# ---------------------------------------------------------------------------


def ceil_f16_norms(norms: np.ndarray) -> np.ndarray:
    """Upward-rounded `float16` residual l2 norms (`0` underestimates; non-finite -> `+inf`)."""
    from ._tensor_utils import to_numpy_bf16_safe

    arr = to_numpy_bf16_safe(norms, dtype=np.float64)
    with np.errstate(over="ignore"):
        c16 = _fp16_ceil(arr)
    return np.where(np.isfinite(arr), c16, np.float16(np.inf)).astype(np.float16, copy=False)


def should_use_sparse_lo4(
    n_union: int,
    vocab_size: int,
    max_union_frac: float = BITWOVEN_DEFAULT_UNION_GATE_MAX_FRAC,
) -> bool:
    """Sub-5-us Pass-1 runtime batch-union gate: allow sparse `lo4` iff `|S_union(B)| / V <= max_union_frac`."""
    return 0 <= n_union <= vocab_size and vocab_size > 0 and (n_union / vocab_size) <= max_union_frac


def reweave_hi4_lo4_to_q8_np(w_hi4_u32: np.ndarray, w_lo4_u32: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy inverse re-weaving `[M, D//8] u32` `hi4` + `lo4` into `[M, D//4] u32` `q8`."""
    hi_b = np.ascontiguousarray(w_hi4_u32, dtype=np.uint32).view(np.uint8)
    lo_b = np.ascontiguousarray(w_lo4_u32, dtype=np.uint32).view(np.uint8)
    if hi_b.shape != lo_b.shape or hi_b.ndim != 2:
        raise ValueError(f"Mismatched hi4/lo4 shapes: {w_hi4_u32.shape} vs {w_lo4_u32.shape}")
    out = np.empty((hi_b.shape[0], hi_b.shape[1] * 2), dtype=np.uint8)
    out[:, 0::2] = ((hi_b & np.uint8(0x0F)) << np.uint8(4)) | (lo_b & np.uint8(0x0F))
    out[:, 1::2] = (hi_b & np.uint8(0xF0)) | (lo_b >> np.uint8(4))
    return np.ascontiguousarray(out).view(np.uint32)


def reweave_hi4_lo4_to_q8_mx(w_hi4: mx.array, w_lo4: mx.array) -> mx.array:
    """Bit-exact MLX inverse re-weaving `[M, D//8] u32` `hi4` + `lo4` into `[M, D//4] u32` `q8`."""
    if w_hi4.shape != w_lo4.shape or w_hi4.ndim != 2:
        raise ValueError(f"Mismatched hi4/lo4 shapes: {w_hi4.shape} vs {w_lo4.shape}")

    def _expand4(h16: mx.array, l16: mx.array) -> mx.array:
        b0 = ((h16 & 0x000F) << 4) | (l16 & 0x000F)
        b1 = ((h16 & 0x00F0) << 8) | ((l16 & 0x00F0) << 4)
        b2 = ((h16 & 0x0F00) << 12) | ((l16 & 0x0F00) << 8)
        b3 = ((h16 & 0xF000) << 16) | ((l16 & 0xF000) << 12)
        return b0 | b1 | b2 | b3

    u_lo = _expand4(w_hi4 & 0xFFFF, w_lo4 & 0xFFFF)
    u_hi = _expand4(w_hi4 >> 16, w_lo4 >> 16)
    return mx.stack([u_lo, u_hi], axis=-1).reshape(w_hi4.shape[0], w_hi4.shape[1] * 2)


def _array_to_st_payload(arr: np.ndarray | mx.array, *, kind_hint: str | None = None) -> tuple[np.ndarray, str]:
    """Normalize an MLX or NumPy scale/bias tensor to `(np_raw, safetensors_kind)`."""
    if isinstance(arr, mx.array):
        xc = mx.contiguous(arr)
        mx.eval(xc)  # guard: allow-eval
        if xc.dtype == mx.bfloat16:
            return np.asarray(xc.view(mx.uint16), dtype=np.uint16).copy(), "BF16"
        if xc.dtype == mx.float16:
            return np.asarray(xc, dtype=np.float16).copy(), "F16"
        if xc.dtype == mx.float32:
            return np.asarray(xc, dtype=np.float32).copy(), "F32"
        raise TypeError(f"Unsupported bit-woven scale/bias dtype: {xc.dtype}")
    np_arr = np.ascontiguousarray(arr)
    if kind_hint == "BF16" or np_arr.dtype == np.uint16:
        return np_arr.astype(np.uint16, copy=False), "BF16"
    if np_arr.dtype == np.float16:
        return np_arr, "F16"
    if np_arr.dtype == np.float32:
        return np_arr, "F32"
    raise TypeError(f"Unsupported bit-woven NumPy scale/bias dtype: {np_arr.dtype}")


def _st_payload_to_f32(raw: np.ndarray, kind: str) -> np.ndarray:
    if kind == "BF16":
        return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return raw.astype(np.float32, copy=False)


def _f32_to_st_payload(f32: np.ndarray, kind: str) -> np.ndarray:
    if kind == "BF16":
        return (_round_f32_to_bf16_f32(f32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    if kind == "F16":
        with np.errstate(over="ignore", invalid="ignore"):
            return f32.astype(np.float16)
    if kind == "F32":
        return f32.astype(np.float32, copy=False)
    raise ValueError(f"Unsupported scale kind: {kind!r}")


def _validate_perm_i32(perm: Any, vocab_size: int, *, name: str = "inv_perm") -> np.ndarray:
    """Validate a 1D integer bijection of `0..vocab_size-1` in `O(V)` and return contiguous `int32`."""
    if vocab_size < 0 or vocab_size > int(np.iinfo(np.int32).max):
        raise ValueError(f"Invalid {name} vocab_size={vocab_size}; must fit in int32")
    arr = np.asarray(perm)
    if arr.ndim != 1 or arr.shape != (vocab_size,):
        raise ValueError(f"Invalid {name} shape {arr.shape}; expected ({vocab_size},)")
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"Invalid {name} dtype {arr.dtype}; expected integer dtype")
    if vocab_size == 0:
        return np.empty((0,), dtype=np.int32)
    min_v = int(arr.min())
    max_v = int(arr.max())
    if min_v < 0 or max_v >= vocab_size:
        raise ValueError(
            f"Invalid {name}: values must be in [0, {vocab_size}), got [{min_v}, {max_v}]"
        )
    arr_i32 = np.array(arr, dtype=np.int32, copy=True, order="C")
    seen = np.zeros(vocab_size, dtype=np.bool_)
    seen[arr_i32] = True
    if not bool(seen.all()):
        raise ValueError(
            f"Invalid {name}: duplicate entries (not a bijection of 0..{vocab_size - 1})"
        )
    return arr_i32


def _as_f64_array(values: Any) -> np.ndarray:
    """Convert NumPy/sequence/MLX (including `bfloat16`) values to a `float64` NumPy array."""
    if isinstance(values, mx.array):
        arr_mx = values.astype(mx.float32) if values.dtype == mx.bfloat16 else values  # guard: allow-fp32
        mx.eval(arr_mx)  # guard: allow-eval
        return np.asarray(arr_mx, dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _validate_cal_surv_counts(cal_surv_counts: Any, vocab_size: int) -> np.ndarray:
    """Validate 1D finite non-negative calibration survival counts of length `vocab_size`."""
    cal = _as_f64_array(cal_surv_counts)
    if cal.ndim != 1 or cal.shape != (vocab_size,):
        raise ValueError(
            f"Invalid cal_surv_counts shape {cal.shape}; expected ({vocab_size},)"
        )
    if vocab_size > 0 and (not bool(np.all(np.isfinite(cal))) or bool(np.any(cal < 0.0))):
        raise ValueError("cal_surv_counts must contain finite non-negative values")
    return cal


def compute_perm_surv(
    r_norm: np.ndarray | Sequence[float] | mx.array,
    cal_surv_counts: np.ndarray | Sequence[int | float] | mx.array | None = None,
) -> np.ndarray:
    """Compute offline survival-norm gather permutation `perm_surv[V]` (`int32`).

    Returns `perm_surv` mapping `new_stored_row -> orig_vocab_id` (so `w_perm = w[perm_surv]`
    places the most frequently surviving / largest residual-norm rows first on 16 KiB APFS
    pages, and at runtime `orig_id = inv_perm[stored_row]` with `inv_perm == perm_surv`):
      - When `cal_surv_counts` is given: `lexsort((orig_ids, -r_norm, -cal_surv_counts))`.
      - Otherwise: descending `r_norm` with deterministic lowest-original-ID tie-break
        (`lexsort((orig_ids, -r_norm))`).

    Empirical scope (`fs-rypq`, M4 Pro cold NVMe paired ABBA, `0` flips):
      - Strictly opt-in (`cal_surv_counts + r_norm`) for **untied Hybrid**
        (`hi4_resident=True, lo4_resident=False`) with `D >= 2048` (`gpt-oss-20B` `201,088x2,880`:
        `7.15x` `B=1`, `3.78x` `B=2` [`1.56x` vs unperm], `2.80x` `B=4` [`1.21x` vs unperm],
        `2.37x` `B=8`, `1.79x` `B=16`; `Qwen4-35B` live ABBA deferred per `fs-juzb`).
      - **KILLED** on `Qwen3.5-0.8B` Pure-SSD (`D=1024`) `B >= 4` (`1.061x < 1.20x` median
        `B=4..16` vs unpermuted).
      - **Avoid `perm_rnorm`-only (`cal_surv_counts=None`):** on live `Qwen3.5-0.8B` decode states,
        held-out `corr(surv, r_norm) = 0.3921` (vs `0.7819` for `cal_surv`), so sorting by `r_norm`
        alone disrupts native BPE merge-order locality and increases coalesced spans across `B=1..16`.
      - English-only `cal_surv_counts` leaves polyglot/OOD fail-closed sequential scans
        unaccelerated (always keep `page_amp_max_frac` enabled).
    """
    r_f64 = _as_f64_array(r_norm)
    if r_f64.ndim != 1 or r_f64.shape[0] <= 0:
        raise ValueError(f"Expected 1D non-empty r_norm, got shape {r_f64.shape}")
    v_dim = int(r_f64.shape[0])
    if v_dim > int(np.iinfo(np.int32).max):
        raise ValueError(f"r_norm length {v_dim} exceeds int32 vocab limit")
    if bool(np.any(np.isnan(r_f64))) or bool(np.any(r_f64 < 0.0)):
        raise ValueError("r_norm must contain non-negative non-NaN values (+inf allowed)")
    orig_ids = np.arange(v_dim, dtype=np.int32)
    if cal_surv_counts is None:
        order = np.lexsort((orig_ids, -r_f64))
    else:
        cal_f64 = _validate_cal_surv_counts(cal_surv_counts, v_dim)
        order = np.lexsort((orig_ids, -r_f64, -cal_f64))
    return np.ascontiguousarray(order, dtype=np.int32)


def pack_q8_g64_to_hi4_lo4(
    weight_u32: np.ndarray | mx.array,
    scales: np.ndarray | mx.array,
    biases: np.ndarray | mx.array,
    *,
    group_size: int = 64,
    scale_kind: str | None = None,
    chunk_rows: int = 4096,
    perm_surv: np.ndarray | Sequence[int] | None = None,
    cal_surv_counts: np.ndarray | Sequence[int | float] | mx.array | None = None,
    permute_by_survival: bool = False,
) -> dict[str, Any]:
    """Split MLX affine `Q8_g64` head into bit-exact `hi4` + `lo4` + upward-rounded `ceil_f16` l2 norms.

    Midpoint-centers `b_hi4 = biases + 7.5 * scales` (cutting residual l2 norm ~1.88x at 0 extra
    bytes; never applies `W^perp` row-centering) and computes exact FP64 residual l2 norms against
    the ACTUAL stored `(s_hi4, b_hi4)` rounded strictly upward with `mesc_pruner._fp16_ceil`.

    Optional offline row permutation (`fs-rypq`, default disabled for backward compatibility;
    recommended **only** as `cal_surv_counts + r_norm` on untied Hybrid `hi4_resident=True` heads
    with `D >= 2048` — `gpt-oss-20B`: `7.15x B=1`, `3.78x B=2` [`1.56x` vs unperm], `2.80x B=4`,
    `1.79x B=16`, `Qwen4-35B` deferred per `fs-juzb`; **KILLED** on `Qwen3.5-0.8B` Pure-SSD
    `D=1024` `B >= 4` [`1.061x < 1.20x`]; avoid `perm_rnorm`-only without `cal_surv_counts` since
    `corr=0.3921` increases spans across `B=1..16`; English-only calibration leaves polyglot/OOD
    fail-closed scans unaccelerated):
      - `perm_surv`: explicit 1D bijection `int32[V]` (`new_row -> orig_vocab_id`).
      - `cal_surv_counts`: compute `compute_perm_surv(r_norm_ceil_f16, cal_surv_counts)` in one pass.
      - `permute_by_survival=True`: compute `r_norm`-only (or `cal_surv_counts + r_norm`) ordering.
    When permuted, all packed row tensors are reordered via `arr[perm_surv]` and a fresh `inv_perm`
    copy (`int32[V]`, inverse of placement `orig_id -> new_row`, i.e. `inv_perm[new_row] == orig_id`)
    is included in the returned dict for persistence in the `hi4` safetensors file.
    """
    if int(group_size) != 64:
        raise ValueError(f"Bit-woven Q8 requires group_size=64, got {group_size}")
    if perm_surv is not None and (cal_surv_counts is not None or permute_by_survival):
        raise ValueError(
            "perm_surv is mutually exclusive with cal_surv_counts and permute_by_survival=True"
        )
    if isinstance(weight_u32, mx.array):
        wc = mx.contiguous(weight_u32)
        mx.eval(wc)  # guard: allow-eval
        w_np = np.asarray(wc, dtype=np.uint32)
    else:
        w_np = np.ascontiguousarray(weight_u32, dtype=np.uint32)
    if w_np.ndim != 2 or w_np.shape[0] <= 0:
        raise ValueError(f"Expected 2D non-empty Q8 weight [V, D//4], got {w_np.shape}")
    v_dim, w_cols = int(w_np.shape[0]), int(w_np.shape[1])
    perm_i32 = (
        _validate_perm_i32(perm_surv, v_dim, name="perm_surv")
        if perm_surv is not None
        else None
    )
    cal_f64 = (
        _validate_cal_surv_counts(cal_surv_counts, v_dim)
        if cal_surv_counts is not None
        else None
    )
    d_dim = w_cols * 4
    if d_dim % 64 != 0:
        raise ValueError(f"Hidden dim D={d_dim} must be divisible by group_size=64")
    n_groups = d_dim // 64

    s_raw, s_kind = _array_to_st_payload(scales, kind_hint=scale_kind)
    b_raw, b_kind = _array_to_st_payload(biases, kind_hint=scale_kind or s_kind)
    if s_kind != b_kind:
        raise ValueError(f"Mismatched scale/bias dtypes: {s_kind} vs {b_kind}")
    if s_raw.shape != (v_dim, n_groups) or b_raw.shape != (v_dim, n_groups):
        raise ValueError(
            f"Expected scales/biases shape {(v_dim, n_groups)}, got {s_raw.shape} / {b_raw.shape}"
        )

    q8_u8 = w_np.view(np.uint8).reshape(v_dim, d_dim)
    hi4 = q8_u8 >> np.uint8(4)
    lo4 = q8_u8 & np.uint8(0x0F)
    w_hi4 = np.ascontiguousarray(hi4[:, 0::2] | (hi4[:, 1::2] << np.uint8(4))).view(np.uint32)
    w_lo4 = np.ascontiguousarray(lo4[:, 0::2] | (lo4[:, 1::2] << np.uint8(4))).view(np.uint32)

    s_f32 = _st_payload_to_f32(s_raw, s_kind)
    b_f32 = _st_payload_to_f32(b_raw, s_kind)
    s_hi4_raw = _f32_to_st_payload(s_f32 * np.float32(16.0), s_kind)
    b_hi4_raw = _f32_to_st_payload(b_f32 + np.float32(7.5) * s_f32, s_kind)
    s_hi4_f64 = _st_payload_to_f32(s_hi4_raw, s_kind).astype(np.float64)
    b_hi4_f64 = _st_payload_to_f32(b_hi4_raw, s_kind).astype(np.float64)

    r_norm_ceil_f16 = np.empty((v_dim,), dtype=np.float16)
    step = max(1, int(chunk_rows))
    for i0 in range(0, v_dim, step):
        i1 = min(v_dim, i0 + step)
        sc = s_f32[i0:i1].astype(np.float64)[:, :, None]
        bc = b_f32[i0:i1].astype(np.float64)[:, :, None]
        shc = s_hi4_f64[i0:i1][:, :, None]
        bhc = b_hi4_f64[i0:i1][:, :, None]
        qc = q8_u8[i0:i1].reshape(-1, n_groups, 64).astype(np.float64)
        hc = hi4[i0:i1].reshape(-1, n_groups, 64).astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            res = (qc * sc + bc - (hc * shc + bhc)).reshape(-1, d_dim)
            r_norm_ceil_f16[i0:i1] = ceil_f16_norms(np.linalg.norm(res, axis=1))

    if perm_i32 is None and (cal_f64 is not None or permute_by_survival):
        perm_i32 = compute_perm_surv(r_norm_ceil_f16, cal_f64)
    if perm_i32 is not None:
        w_hi4 = np.ascontiguousarray(w_hi4[perm_i32])
        s_hi4_raw = np.ascontiguousarray(s_hi4_raw[perm_i32])
        b_hi4_raw = np.ascontiguousarray(b_hi4_raw[perm_i32])
        w_lo4 = np.ascontiguousarray(w_lo4[perm_i32])
        s_raw = np.ascontiguousarray(s_raw[perm_i32])
        b_raw = np.ascontiguousarray(b_raw[perm_i32])
        r_norm_ceil_f16 = np.ascontiguousarray(r_norm_ceil_f16[perm_i32])

    out: dict[str, Any] = {
        "w_hi4": w_hi4,
        "s_hi4": s_hi4_raw,
        "b_hi4": b_hi4_raw,
        "w_lo4": w_lo4,
        "scales": s_raw,
        "biases": b_raw,
        "r_norm_ceil_f16": r_norm_ceil_f16,
        "scale_kind": s_kind,
        "vocab_size": v_dim,
        "hidden_size": d_dim,
        "group_size": 64,
    }
    if perm_i32 is not None:
        out["inv_perm"] = perm_i32
    return out


def _write_safetensors_nocache(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], memoryview | bytes]],
    *,
    nocache_write: bool = True,
) -> int:
    """Write a safetensors file cleanly with optional Darwin `F_NOCACHE` (0 UBC write pollution)."""
    header: dict[str, Any] = {}
    payloads: list[memoryview | bytes] = []
    cur = 0
    for name, (kind, shape, buf) in tensors.items():
        nbytes = len(buf)
        header[name] = {
            "dtype": kind,
            "shape": list(shape),
            "data_offsets": [cur, cur + nbytes],
        }
        payloads.append(buf)
        cur += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if nocache_write and sys.platform == "darwin":
            try:
                fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
            except OSError:
                pass
        def _write_all(buf_bytes: bytes | memoryview) -> None:
            mv = memoryview(buf_bytes).cast("B")
            off = 0
            total = len(mv)
            blk = 4 << 20
            while off < total:
                end = min(total, off + blk)
                written = os.write(fd, mv[off:end])
                if written <= 0:
                    raise OSError("short write while creating bit-woven safetensors")
                off += written

        _write_all(struct.pack("<Q", len(hdr_bytes)))
        _write_all(hdr_bytes)
        for buf in payloads:
            _write_all(buf)
        os.fsync(fd)
    finally:
        os.close(fd)
    return cur


def save_q8_g64_bitwoven_safetensors(
    hi4_path: str | Path,
    lo4_path: str | Path,
    packed: Mapping[str, Any],
    *,
    nocache_write: bool = True,
) -> tuple[int, int]:
    """Persist packed `hi4` and `lo4` tensors to separate safetensors files for SSD `ColdLMHead`."""
    s_kind = str(packed["scale_kind"])
    w_hi4: np.ndarray = packed["w_hi4"]
    s_hi4: np.ndarray = packed["s_hi4"]
    b_hi4: np.ndarray = packed["b_hi4"]
    r_norm: np.ndarray = packed["r_norm_ceil_f16"]
    w_lo4: np.ndarray = packed["w_lo4"]
    scales: np.ndarray = packed["scales"]
    biases: np.ndarray = packed["biases"]

    hi_tensors: dict[str, tuple[str, tuple[int, ...], memoryview | bytes]] = {
        "lm_head.w_hi4": ("U32", tuple(w_hi4.shape), memoryview(w_hi4).cast("B")),
        "lm_head.s_hi4": (s_kind, tuple(s_hi4.shape), memoryview(s_hi4).cast("B")),
        "lm_head.b_hi4": (s_kind, tuple(b_hi4.shape), memoryview(b_hi4).cast("B")),
        "lm_head.r_norm_ceil_f16": ("F16", tuple(r_norm.shape), memoryview(r_norm).cast("B")),
    }
    inv_perm = packed.get("inv_perm")
    if inv_perm is not None:
        inv_arr = _validate_perm_i32(inv_perm, int(w_hi4.shape[0]), name="inv_perm")
        hi_tensors["lm_head.inv_perm"] = (
            "I32",
            tuple(inv_arr.shape),
            memoryview(inv_arr).cast("B"),
        )

    hi_bytes = _write_safetensors_nocache(
        Path(hi4_path),
        hi_tensors,
        nocache_write=nocache_write,
    )
    lo_bytes = _write_safetensors_nocache(
        Path(lo4_path),
        {
            "lm_head.w_lo4": ("U32", tuple(w_lo4.shape), memoryview(w_lo4).cast("B")),
            "lm_head.scales": (s_kind, tuple(scales.shape), memoryview(scales).cast("B")),
            "lm_head.biases": (s_kind, tuple(biases.shape), memoryview(biases).cast("B")),
        },
        nocache_write=nocache_write,
    )
    return hi_bytes, lo_bytes


_BITWOVEN_SPARSE_GAP_BYTES = 32768  # 32 KiB (2 APFS pages) gap merge without over-merging sparse hits
_BITWOVEN_SEEK_EQUIV_BYTES = 65536  # 64 KiB-equiv amortized 4T NVMe seek cost per span


def _coalesce_row_spans(
    sorted_ids: np.ndarray,
    *,
    row_bytes: int,
    gap_bytes: int = _BITWOVEN_SPARSE_GAP_BYTES,
) -> tuple[list[tuple[int, int, np.ndarray]], int, int]:
    """Group sorted row IDs into NVMe-coalesced spans `[(start_row, end_row, rel_offsets), ...]`.

    Returns `(spans, est_aligned_bytes, est_seek_adjusted_bytes)` so sparse scatter never triggers
    thousands of random 16 KiB NVMe IOPS when a sequential scan is faster.
    """
    n = int(sorted_ids.size)
    if n == 0:
        return [], 0, 0
    gap_rows = max(1, int(gap_bytes) // max(1, int(row_bytes)))
    splits = np.flatnonzero(np.diff(sorted_ids) > gap_rows) + 1
    groups = np.split(sorted_ids, splits)
    spans: list[tuple[int, int, np.ndarray]] = []
    est_aligned_bytes = 0
    align = _DARWIN_NOCACHE_ALIGN
    for grp in groups:
        s0 = int(grp[0])
        s1 = int(grp[-1]) + 1
        spans.append((s0, s1, (grp - s0).astype(np.intp, copy=False)))
        raw_b = (s1 - s0) * row_bytes
        est_aligned_bytes += (raw_b + align - 1) & ~(align - 1)
    est_cost_bytes = est_aligned_bytes + max(0, len(spans) - 1) * _BITWOVEN_SEEK_EQUIV_BYTES
    return spans, est_aligned_bytes, est_cost_bytes


class BitWovenQ8ColdLMHead:
    """Exact `Q8_g64 -> hi4 + lo4` vertically bit-woven LM head with `ceil_f16` guard & `< 5 us` union gate.

    Scoped promotion regime (`fs-l7rs`, `fs-rypq`):
      - **Recommended default (untied `lm_head`, `hi4_resident=True, lo4_resident=False`):**
        `4.32x` at `B=1` and `1.55x–1.74x` at `B=4..16` on untied `Qwen4-35B`, and `5.73x` at `B=1`
        / `2.18x` `B=8` / `1.66x` `B=16` on untied `gpt-oss-20B` (`0.53x` wired RAM vs full Q8,
        `0` Top-1/Top-50 flips, `0 MiB` UBC, `<= 1.012x` fail-closed overhead).
      - **Opt-in `perm_surv` (`lm_head.inv_perm` `I32[V]`, `cal_surv_counts + r_norm`):**
        Scoped strictly to **untied Hybrid (`hi4_resident=True, lo4_resident=False`) with
        `D >= 2048`** (`gpt-oss-20B`: `7.15x` `B=1`, `3.78x` `B=2` [`1.56x` vs unperm], `2.80x`
        `B=4` [`1.21x` vs unperm], `2.37x` `B=8`, `1.79x` `B=16`, `0` flips; `Qwen4-35B` live ABBA
        deferred per `fs-juzb`). **KILLED** on `Qwen3.5-0.8B` Pure-SSD (`D=1024`) `B >= 4`
        (`1.061x < 1.20x` vs unpermuted); avoid `perm_rnorm`-only without `cal_surv_counts`
        (`corr=0.3921`, increases spans across `B=1..16`). English-only calibration leaves
        polyglot/OOD fail-closed sequential scans unaccelerated (`page_amp_max_frac` remains
        mandatory).
      - **Pure-SSD (`hi4_resident=False`):** Recommended for `B=1` Top-1 only (`1.62x` on `0.8B`
        tied embeddings); on `D=1024` at `B >= 2`, 32 rows share each 16 KiB APFS `F_NOCACHE` page
        so scattered survivors touch most pages (`0.79x–1.19x`).
      - **Tied-embedding guardrail:** `tied_embeddings=True` with `hi4_resident=True` raises
        `ValueError` so resident `hi4` never duplicates a tied embedding table.

    Guarantees `100.000%` exact Top-1 & Top-K parity against full `Q8_g64` via:
      1. Native MLX 4-bit Pass-1 GEMM (`hi4`, midpoint-centered `b_hi4 = b + 7.5*s`),
      2. Mandatory upward-rounded `ceil_f16` (+2 B/row) residual l2 norm + sound rounding slack
         (`1.006 * x_norm * r_norm + (1/127) * |y_hi| + 2e-4 * x_norm + 1e-4` on GPU BF16;
         `1.001 * x_norm * r_norm + 1e-4 * |y_hi| + 1e-5` on CPU FP32),
      3. `< 5 us` Pass-1 runtime batch-union gate `|S_union(B)| / V <= 0.35` (plus NVMe seek/page
         amplification cost guard), streaming filtered unions or failing closed to sequential `lo4`.
    """

    def __init__(
        self,
        hi4_path: str | Path,
        lo4_path: str | Path,
        active_vocab_size: int | None = None,
        *,
        hi4_resident: bool = True,
        lo4_resident: bool = False,
        tied_embeddings: bool = False,
        nocache: bool = True,
        use_mmap: bool | None = None,
        io_workers: int = 4,
        tile_rows: int | None = None,
        union_gate_max_frac: float = BITWOVEN_DEFAULT_UNION_GATE_MAX_FRAC,
        page_amp_max_frac: float = BITWOVEN_DEFAULT_PAGE_AMP_MAX_FRAC,
    ) -> None:
        if tied_embeddings and (hi4_resident or lo4_resident):
            raise ValueError(
                "Resident Q8 bit-weaving is prohibited on tied-embedding models (Wave-3 guardrail); "
                "use hi4_resident=False, lo4_resident=False (SSD ColdLMHead) or untied lm_head."
            )
        if lo4_resident and not hi4_resident:
            raise ValueError("lo4_resident=True requires hi4_resident=True")
        if int(io_workers) < 1:
            raise ValueError(f"io_workers must be >= 1, got {io_workers!r}")
        if tile_rows is not None and int(tile_rows) < 1:
            raise ValueError(f"tile_rows must be >= 1, got {tile_rows!r}")
        if not (0.0 <= float(union_gate_max_frac) <= 1.0):
            raise ValueError(f"union_gate_max_frac must be in [0, 1], got {union_gate_max_frac!r}")

        self.hi4_resident = bool(hi4_resident)
        self.lo4_resident = bool(lo4_resident)
        self.tied_embeddings = bool(tied_embeddings)
        self.nocache = bool(nocache)
        self.use_mmap = (not self.nocache) if use_mmap is None else bool(use_mmap)
        self.io_workers = int(io_workers)
        self.union_gate_max_frac = float(union_gate_max_frac)
        self.page_amp_max_frac = float(page_amp_max_frac)
        self.last_stats: dict[str, Any] = {}
        self._io_lock = threading.Lock()
        self._io_pool: ThreadPoolExecutor | None = None
        self._io_pool_pid: int | None = None
        self._files = ExitStack()
        self._closed = False

        try:
            hi_p = Path(hi4_path)
            lo_p = Path(lo4_path)
            self._hi_file = self._files.enter_context(
                SafeTensorMMap(hi_p, use_mmap=self.use_mmap, nocache=self.nocache)
            )
            self._lo_file = (
                self._hi_file
                if lo_p.resolve() == hi_p.resolve()
                else self._files.enter_context(
                    SafeTensorMMap(lo_p, use_mmap=self.use_mmap, nocache=self.nocache)
                )
            )
            self._t_w_hi4 = self._hi_file.tensor("lm_head.w_hi4")
            self._t_s_hi4 = self._hi_file.tensor("lm_head.s_hi4")
            self._t_b_hi4 = self._hi_file.tensor("lm_head.b_hi4")
            self._t_r_norm = self._hi_file.tensor("lm_head.r_norm_ceil_f16")
            self._t_w_lo4 = self._lo_file.tensor("lm_head.w_lo4")
            self._t_scales = self._lo_file.tensor("lm_head.scales")
            self._t_biases = self._lo_file.tensor("lm_head.biases")

            if self._t_w_hi4.kind != "U32" or len(self._t_w_hi4.shape) != 2:
                raise ValueError(
                    f"Invalid lm_head.w_hi4 spec: kind={self._t_w_hi4.kind}, shape={self._t_w_hi4.shape}"
                )
            full_v = int(self._t_w_hi4.shape[0])
            d_dim = int(self._t_w_hi4.shape[1]) * 8
            if full_v <= 0 or d_dim <= 0 or (d_dim % 64) != 0:
                raise ValueError(
                    f"Invalid bit-woven dimensions: vocab={full_v}, hidden={d_dim} (must be >0, D%64==0)"
                )
            n_groups = d_dim // 64
            if self._t_w_lo4.kind != "U32" or self._t_w_lo4.shape != self._t_w_hi4.shape:
                raise ValueError(
                    f"Invalid lm_head.w_lo4 spec: kind={self._t_w_lo4.kind}, shape={self._t_w_lo4.shape}"
                )
            s_kind = self._t_scales.kind
            if s_kind not in ("BF16", "F16", "F32"):
                raise ValueError(f"Unsupported bit-woven scale dtype: {s_kind!r}")
            for t_name, t_rng in (
                ("lm_head.s_hi4", self._t_s_hi4),
                ("lm_head.b_hi4", self._t_b_hi4),
                ("lm_head.scales", self._t_scales),
                ("lm_head.biases", self._t_biases),
            ):
                if t_rng.kind != s_kind or t_rng.shape != (full_v, n_groups):
                    raise ValueError(
                        f"Invalid {t_name}: kind={t_rng.kind} shape={t_rng.shape}, "
                        f"expected kind={s_kind} shape={(full_v, n_groups)}"
                    )
            if self._t_r_norm.kind != "F16" or self._t_r_norm.shape != (full_v,):
                raise ValueError(
                    f"Invalid lm_head.r_norm_ceil_f16: kind={self._t_r_norm.kind} shape={self._t_r_norm.shape}, "
                    f"expected kind=F16 shape={(full_v,)}"
                )

            self.full_vocab_size = full_v
            self.size = full_v if active_vocab_size is None else int(active_vocab_size)
            if self.size <= 0 or self.size > full_v:
                raise ValueError(f"Invalid active_vocab_size={self.size} for vocab={full_v}")
            self._inv_perm: np.ndarray | None = None
            if "lm_head.inv_perm" in self._hi_file.tensors:
                t_inv = self._hi_file.tensor("lm_head.inv_perm")
                if t_inv.kind != "I32" or t_inv.shape != (full_v,):
                    raise ValueError(
                        f"Invalid lm_head.inv_perm: kind={t_inv.kind} shape={t_inv.shape}, "
                        f"expected kind=I32 shape={(full_v,)}"
                    )
                inv_np = np.frombuffer(t_inv.read(0, full_v), dtype="<i4").copy()
                inv_checked = _validate_perm_i32(inv_np, full_v, name="lm_head.inv_perm")
                inv_checked.setflags(write=False)
                self._inv_perm = inv_checked
            # When permuted, inactive padding rows (`orig_id >= self.size`) are scattered across
            # the full table, so we scan `full_v` stored rows and mask `inv_perm >= self.size`.
            self._table_rows = full_v if self._inv_perm is not None else self.size
            self._active_row_mask_np: np.ndarray | None = None
            self._active_row_mask_mx: mx.array | None = None
            if self._inv_perm is not None and self.size < full_v:
                act_np = np.ascontiguousarray(self._inv_perm < self.size, dtype=np.bool_)
                act_np.setflags(write=False)
                self._active_row_mask_np = act_np
                self._active_row_mask_mx = mx.array(act_np, dtype=mx.bool_)

            self.hidden_size = d_dim
            self.group_size = 64
            self.spec_hi4 = {"group_size": 64, "bits": 4, "mode": "affine"}
            self.spec_q8 = {"group_size": 64, "bits": 8, "mode": "affine"}
            self.spec = self.spec_q8
            if tile_rows is None:
                # Target ~12 MiB per w_hi4/w_lo4 tile to saturate Darwin page-aligned pread (~5.9 GB/s).
                raw_rows = max(1024, _DARWIN_NOCACHE_ALIGNED_BUF_CHUNK // max(1, self._t_w_hi4.row_bytes))
                self.tile_rows = max(1024, (raw_rows // 1024) * 1024)
            else:
                self.tile_rows = int(tile_rows)

            # Always keep compact `ceil_f16` residual norms resident; `wired_bytes` counts
            # `r_f16.nbytes` (+2 B/row, matching the `fs-l7rs` accounting contract; runtime MLX copy
            # `_r_norm_f32_mx` is 4 B/row), plus `inv_perm` and both NumPy/MLX active-row masks
            # when `active_vocab_size < full_vocab_size`.
            r_raw = self._t_r_norm.read(0, self._table_rows)
            r_f16 = np.frombuffer(r_raw, dtype=np.float16).copy()
            self._r_norm_f32_mx: mx.array | None = mx.array(r_f16.astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
            wired = int(r_f16.nbytes)
            if self._inv_perm is not None:
                wired += int(self._inv_perm.nbytes)
            if self._active_row_mask_np is not None:
                wired += int(self._active_row_mask_np.nbytes)
            if self._active_row_mask_mx is not None:
                wired += int(self._active_row_mask_mx.nbytes)

            self._w_hi4_mx: mx.array | None = None
            self._w_hi4_np: np.ndarray | None = None
            self._s_hi4_mx: mx.array | None = None
            self._b_hi4_mx: mx.array | None = None
            self._w_lo4_mx: mx.array | None = None
            self._w_lo4_np: np.ndarray | None = None
            self._scales_mx: mx.array | None = None
            self._biases_mx: mx.array | None = None

            self._s_hi4_all_finite = False
            init_eval: list[mx.array] = [self._r_norm_f32_mx]
            if self._active_row_mask_mx is not None:
                init_eval.append(self._active_row_mask_mx)
            if self.hi4_resident:
                self._w_hi4_mx = self._read_range_mx(self._t_w_hi4, 0, self._table_rows)
                self._s_hi4_mx = self._read_range_mx(self._t_s_hi4, 0, self._table_rows)
                self._b_hi4_mx = self._read_range_mx(self._t_b_hi4, 0, self._table_rows)
                wired += int(
                    self._w_hi4_mx.nbytes + self._s_hi4_mx.nbytes + self._b_hi4_mx.nbytes
                )
                s_fin_mx = mx.all(
                    mx.isfinite(self._s_hi4_mx.astype(mx.float32))  # guard: allow-fp32
                    & mx.isfinite(self._b_hi4_mx.astype(mx.float32))  # guard: allow-fp32
                )
                init_eval.extend((self._w_hi4_mx, self._s_hi4_mx, self._b_hi4_mx, s_fin_mx))
                mx.eval(*init_eval)  # guard: allow-eval
                self._s_hi4_all_finite = bool(s_fin_mx.item())
                # Zero-copy UMA view for fast zero-GPU-temp NumPy re-weaving!
                self._w_hi4_np = np.frombuffer(memoryview(self._w_hi4_mx), dtype=np.uint32).reshape(
                    tuple(int(d) for d in self._w_hi4_mx.shape)
                )
            else:
                mx.eval(*init_eval)  # guard: allow-eval

            if self.lo4_resident:
                self._w_lo4_mx = self._read_range_mx(self._t_w_lo4, 0, self._table_rows)
                self._scales_mx = self._read_range_mx(self._t_scales, 0, self._table_rows)
                self._biases_mx = self._read_range_mx(self._t_biases, 0, self._table_rows)
                wired += int(
                    self._w_lo4_mx.nbytes + self._scales_mx.nbytes + self._biases_mx.nbytes
                )
                mx.eval(self._w_lo4_mx, self._scales_mx, self._biases_mx)  # guard: allow-eval
                self._w_lo4_np = np.frombuffer(memoryview(self._w_lo4_mx), dtype=np.uint32).reshape(
                    tuple(int(d) for d in self._w_lo4_mx.shape)
                )

            self.wired_bytes = wired
            if not self.lo4_resident and not self.use_mmap and self.io_workers > 1:
                self._io_pool_for_process()
        except BaseException:
            self.close()
            raise

    @property
    def permuted(self) -> bool:
        return self._inv_perm is not None

    @property
    def inv_perm(self) -> np.ndarray | None:
        return self._inv_perm

    def _to_orig_ids(self, stored_ids: np.ndarray) -> np.ndarray:
        if self._inv_perm is None:
            return stored_ids
        return self._inv_perm[stored_ids]

    def _active_pass2_disk_tensors(
        self,
        *,
        use_delta_path: bool,
    ) -> tuple[SafeTensorRange, ...]:
        """Return all disk-backed tensors read during a Pass-2 sparse or tile-filtered gather."""
        if self.lo4_resident:
            return ()
        if self.hi4_resident:
            if self._s_hi4_all_finite:
                return (self._t_w_lo4, self._t_biases)
            return (self._t_w_lo4, self._t_biases, self._t_scales)
        if use_delta_path:
            return (self._t_w_lo4, self._t_biases, self._t_scales, self._t_b_hi4)
        return (self._t_w_lo4, self._t_w_hi4, self._t_biases, self._t_scales)

    def _full_pass2_disk_bytes(self, *, use_delta_path: bool = True) -> int:
        """Return full sequential table bytes across active Pass-2 tensors for the current mode."""
        if self.lo4_resident:
            return self._table_rows * (self._t_w_lo4.row_bytes + self._t_biases.row_bytes)
        return sum(
            self._table_rows * t.row_bytes
            for t in self._active_pass2_disk_tensors(use_delta_path=use_delta_path)
        )

    def _estimate_disk_gather_cost(
        self,
        sorted_ids: np.ndarray,
        *,
        use_delta_path: bool,
    ) -> tuple[
        list[tuple[int, int, np.ndarray]],
        list[tuple[int, int, np.ndarray]],
        int,
        int,
        int,
        int,
        int,
    ]:
        """Sum exact 16 KiB span cost and sequential table bytes across all active disk-backed tensors.

        Returns `(spans_lo, spans_b, est_lo_bytes, est_b_bytes, est_aligned_bytes, est_cost_bytes, seq_table_bytes)`.
        """
        tensors = self._active_pass2_disk_tensors(use_delta_path=use_delta_path)
        if not tensors:
            return [], [], 0, 0, 0, 0, 0
        spans_by_rb: dict[int, tuple[list[tuple[int, int, np.ndarray]], int, int]] = {}
        est_aligned_bytes = 0
        est_cost_bytes = 0
        seq_table_bytes = 0
        for t in tensors:
            rb = t.row_bytes
            cached = spans_by_rb.get(rb)
            if cached is None:
                cached = _coalesce_row_spans(sorted_ids, row_bytes=rb)
                spans_by_rb[rb] = cached
            _, al_b, cost_b = cached
            est_aligned_bytes += al_b
            est_cost_bytes += cost_b
            seq_table_bytes += self._table_rows * rb
        spans_lo, est_lo_bytes, _ = spans_by_rb[self._t_w_lo4.row_bytes]
        spans_b, est_b_bytes, _ = spans_by_rb[self._t_biases.row_bytes]
        return (
            spans_lo,
            spans_b,
            est_lo_bytes,
            est_b_bytes,
            est_aligned_bytes,
            est_cost_bytes,
            seq_table_bytes,
        )

    def _read_stored_rows(self, ordered: np.ndarray) -> HeadRows:
        """Read and exact-reweave strictly increasing stored row IDs into `Q8_g64` `HeadRows`."""
        n = int(ordered.size)
        if self.lo4_resident:
            assert (
                self._w_hi4_np is not None
                and self._w_lo4_np is not None
                and self._scales_mx is not None
                and self._biases_mx is not None
            )
            w_q8 = mx.array(
                reweave_hi4_lo4_to_q8_np(self._w_hi4_np[ordered], self._w_lo4_np[ordered])
            )
            ord_mx = mx.array(ordered.astype(np.int32), dtype=mx.int32)
            return HeadRows(w_q8, self._scales_mx[ord_mx], self._biases_mx[ord_mx], spec=self.spec_q8)

        spans_lo, spans_b, _, _, _, est_cost, seq_ref_bytes = self._estimate_disk_gather_cost(
            ordered, use_delta_path=False
        )
        use_tf = est_cost > self.page_amp_max_frac * seq_ref_bytes
        if use_tf:
            w_lo_np, _ = self._read_tile_filtered_np(self._t_w_lo4, ordered)
            b_mx, _ = self._read_tile_filtered_mx(self._t_biases, ordered)
            if self.hi4_resident:
                assert self._w_hi4_np is not None
                w_hi_np = self._w_hi4_np[ordered]
                s_mx = self._resolve_resident_scales(ordered, use_tile_filter=True)
            else:
                w_hi_np, _ = self._read_tile_filtered_np(self._t_w_hi4, ordered)
                s_mx, _ = self._read_tile_filtered_mx(self._t_scales, ordered)
        else:
            w_lo_np = self._read_spans_np(self._t_w_lo4, spans_lo, n)
            b_mx = self._read_spans_mx(self._t_biases, spans_b, n)
            if self.hi4_resident:
                assert self._w_hi4_np is not None
                w_hi_np = self._w_hi4_np[ordered]
                s_mx = self._resolve_resident_scales(ordered, spans_b=spans_b)
            else:
                w_hi_np = self._read_spans_np(self._t_w_hi4, spans_lo, n)
                s_mx = self._read_spans_mx(self._t_scales, spans_b, n)
        w_q8 = mx.array(reweave_hi4_lo4_to_q8_np(w_hi_np, w_lo_np))
        return HeadRows(w_q8, s_mx, b_mx, spec=self.spec_q8)

    def rows(self, indices) -> HeadRows:
        """Return exact re-woven `Q8_g64` `HeadRows` for original vocabulary indices or slice."""
        if self._closed:
            raise ValueError("BitWovenQ8ColdLMHead is closed")
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.size)
            idx = np.arange(start, stop, step, dtype=np.int64)
        else:
            idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or (idx.size > 0 and bool(np.any((idx < 0) | (idx >= self.size)))):
            raise IndexError("LM head row outside the active vocabulary")
        if idx.size == 0:
            w_empty = mx.zeros((0, int(self._t_w_hi4.shape[1]) * 2), dtype=mx.uint32)
            s_dt = np.dtype(SAFETENSORS_DTYPES[self._t_scales.kind])
            sb_np = np.zeros((0, int(self._t_scales.shape[1])), dtype=s_dt)
            s_empty = mx.array(sb_np)
            b_empty = mx.array(sb_np)
            if self._t_scales.kind == "BF16":
                s_empty = s_empty.view(mx.bfloat16)
                b_empty = b_empty.view(mx.bfloat16)
            return HeadRows(w_empty, s_empty, b_empty, spec=self.spec_q8)

        if self._inv_perm is not None:
            # Build transient O(V) inverse map on demand so permanent wired RAM stays +inv_perm only.
            fwd = np.empty(self._table_rows, dtype=np.int32)
            fwd[self._inv_perm] = np.arange(self._table_rows, dtype=np.int32)
            stored_idx = fwd[idx].astype(np.int64, copy=False)
            del fwd
        else:
            stored_idx = idx

        ordered, inverse = np.unique(stored_idx, return_inverse=True)
        head = self._read_stored_rows(ordered)
        return head if np.array_equal(ordered, stored_idx) else head.select(inverse)

    def compute_full_logits_1d(self, hidden) -> mx.array:
        """Compute exact full `[size]` `Q8_g64` logits in original vocabulary order."""
        if self._closed:
            raise ValueError("BitWovenQ8ColdLMHead is closed")
        x = hidden.reshape(-1)
        if self._inv_perm is None:
            tiles = []
            for start in range(0, self.size, _TILE_ROWS):
                y = self.rows(slice(start, start + _TILE_ROWS)).exact_row(x)
                mx.eval(y)  # guard: allow-eval
                tiles.append(y)
            return mx.concatenate(tiles)
        out_np: np.ndarray | None = None
        out_dtype: mx.Dtype | None = None
        for start in range(0, self._table_rows, self.tile_rows):
            cnt = min(self.tile_rows, self._table_rows - start)
            orig_t = self._inv_perm[start : start + cnt]
            if self._active_row_mask_np is not None:
                act = self._active_row_mask_np[start : start + cnt]
                if not bool(act.any()):
                    continue
                act_loc = np.flatnonzero(act)
                orig_t = orig_t[act_loc]
                sub_rows = self._read_stored_rows((start + act_loc).astype(np.int64, copy=False))
            else:
                sub_rows = self._read_stored_rows(np.arange(start, start + cnt, dtype=np.int64))
            y_t = sub_rows.exact_row(x)
            mx.eval(y_t)  # guard: allow-eval
            if out_np is None:
                out_dtype = y_t.dtype
                raw_dt = np.uint16 if out_dtype == mx.bfloat16 else np.asarray(y_t).dtype
                out_np = np.empty((self.size,), dtype=raw_dt)
            y_np = np.asarray(y_t.view(mx.uint16)) if out_dtype == mx.bfloat16 else np.asarray(y_t)
            out_np[orig_t] = y_np
        assert out_np is not None and out_dtype is not None
        arr = mx.array(out_np)
        return arr.view(mx.bfloat16) if out_dtype == mx.bfloat16 else arr

    def _io_pool_for_process(self) -> ThreadPoolExecutor:
        with self._io_lock:
            if self._closed:
                raise ValueError("BitWovenQ8ColdLMHead is closed")
            pid = os.getpid()
            if self._io_pool is None or self._io_pool_pid != pid:
                self._io_pool = ThreadPoolExecutor(
                    max_workers=self.io_workers,
                    initializer=_io_worker_qos,
                )
                self._io_pool_pid = pid
            return self._io_pool

    @staticmethod
    def _read_range_np(t: SafeTensorRange, start: int, count: int) -> np.ndarray:
        dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
        buf = np.empty((count, *t.shape[1:]), dtype=dt)
        if count > 0:
            t.read_rows_into(start, count, buf)
        return buf

    @staticmethod
    def _raw_np_view(arr_mx: mx.array, kind: str) -> tuple[np.ndarray, mx.array]:
        """Return a zero-copy raw-storage NumPy view over `arr_mx` plus its owning alias."""
        raw_mx = arr_mx.view(mx.uint16) if kind == "BF16" else arr_mx
        mx.eval(raw_mx)  # guard: allow-eval
        dt = np.dtype(SAFETENSORS_DTYPES[kind]).newbyteorder("=")
        view = np.frombuffer(memoryview(raw_mx), dtype=dt).reshape(
            tuple(int(d) for d in raw_mx.shape)
        )
        return view, raw_mx

    @classmethod
    def _read_range_mx(cls, t: SafeTensorRange, start: int, count: int) -> mx.array:
        if count < 0 or start < 0 or start + count > (t.shape[0] if t.shape else 1):
            raise ValueError("row range outside safetensors tensor")
        row_bytes = t.row_bytes
        nbytes = count * row_bytes
        base_off = t.offset + start * row_bytes
        if base_off + nbytes > t.file.size:
            raise ValueError("safetensors byte range outside file")
        if t.file._fd is None and t.file._map is None:
            raise RuntimeError("SafeTensorMMap is closed")
        shape = (count, *t.shape[1:])
        mx_dt = _SAFETENSORS_MX_DTYPES.get(t.kind) if sys.byteorder == "little" else None
        if mx_dt is None:
            buf = cls._read_range_np(t, start, count)
            arr = mx.array(buf)
            return arr.view(mx.bfloat16) if t.kind == "BF16" else arr
        if count == 0:
            dst_empty = mx.zeros(shape, dtype=mx_dt)
            return dst_empty.view(mx.bfloat16) if t.kind == "BF16" else dst_empty

        step_rows = max(
            1,
            min(
                count,
                int(_BITWOVEN_DIRECT_LOAD_CHUNK_ROWS),
                int(_BITWOVEN_DIRECT_LOAD_CHUNK_BYTES) // max(1, row_bytes),
            ),
        )
        dst = mx.zeros(shape, dtype=mx_dt, stream=mx.cpu)
        mx.eval(dst)  # guard: allow-eval
        raw_mv: memoryview | None = None
        dst_mv: memoryview | None = None
        direct_ok = False
        try:
            raw_mv = memoryview(dst)
            if (
                not raw_mv.readonly
                and raw_mv.c_contiguous
                and (raw_mv.nbytes == 0 or all(s > 0 for s in raw_mv.strides))
            ):
                dst_mv = raw_mv.cast("B")
                if not dst_mv.readonly and len(dst_mv) == nbytes:
                    direct_ok = True
                    for r0 in range(0, count, step_rows):
                        take = min(step_rows, count - r0)
                        b0 = r0 * row_bytes
                        bn = take * row_bytes
                        sub_mv = dst_mv[b0 : b0 + bn]
                        try:
                            t.file.read_into(base_off + b0, bn, sub_mv)
                        finally:
                            sub_mv.release()
        except (TypeError, BufferError):
            if direct_ok:
                raise
            direct_ok = False
        finally:
            if dst_mv is not None:
                dst_mv.release()
            if raw_mv is not None:
                raw_mv.release()
        if direct_ok:
            return dst.view(mx.bfloat16) if t.kind == "BF16" else dst
        del dst
        # Bounded chunked fallback if MLX exports a read-only or non-contiguous buffer.
        chunks: list[mx.array] = []
        for r0 in range(0, count, step_rows):
            take = min(step_rows, count - r0)
            chunk_np = cls._read_range_np(t, start + r0, take)
            chunk_mx = mx.array(chunk_np)
            del chunk_np
            mx.eval(chunk_mx)  # guard: allow-eval
            chunks.append(chunk_mx)
        arr = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
        return arr.view(mx.bfloat16) if t.kind == "BF16" else arr

    def _read_spans_into(
        self,
        t: SafeTensorRange,
        spans: Sequence[tuple[int, int, np.ndarray]],
        out: np.ndarray,
    ) -> None:
        if out.shape[0] == 0:
            return
        dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
        row_shape = t.shape[1:]
        offsets_out: list[int] = []
        cur = 0
        for _, _, rel in spans:
            offsets_out.append(cur)
            cur += int(rel.size)

        def _fetch_batch(batch: Sequence[tuple[int, tuple[int, int, np.ndarray]]]) -> None:
            for dst_pos, (s0, s1, rel) in batch:
                span_rows = s1 - s0
                n_rel = int(rel.size)
                if span_rows == 0 or n_rel == 0:
                    continue
                if span_rows == n_rel:
                    t.read_rows_into(s0, span_rows, out[dst_pos : dst_pos + span_rows])
                    continue
                tmp = np.empty((span_rows, *row_shape), dtype=dt)
                t.read_rows_into(s0, span_rows, tmp)
                out[dst_pos : dst_pos + n_rel] = tmp[rel]

        indexed = list(zip(offsets_out, spans))
        if not self.use_mmap and self.io_workers > 1 and len(indexed) >= 2:
            # Cap futures to <= 4 * io_workers balanced batches (never 3000+ per-span futures!).
            n_buckets = min(len(indexed), self.io_workers * 4)
            step = (len(indexed) + n_buckets - 1) // n_buckets
            batches = [indexed[i : i + step] for i in range(0, len(indexed), step)]
            futs = [self._io_pool_for_process().submit(_fetch_batch, b) for b in batches]
            wait_futures(futs)
            for fut in futs:
                fut.result()
        else:
            _fetch_batch(indexed)

    def _read_spans_np(
        self,
        t: SafeTensorRange,
        spans: Sequence[tuple[int, int, np.ndarray]],
        total_rows: int,
    ) -> np.ndarray:
        dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
        out = np.empty((total_rows, *t.shape[1:]), dtype=dt)
        self._read_spans_into(t, spans, out)
        return out

    def _read_tile_filtered_into(
        self,
        t: SafeTensorRange,
        sorted_ids: np.ndarray,
        out: np.ndarray,
    ) -> int:
        """Sequentially stream only tiles containing `sorted_ids` directly into `out`."""
        if t.file._fd is None and t.file._map is None:
            raise RuntimeError("SafeTensorMMap is closed")
        n = int(sorted_ids.size)
        if n == 0:
            return 0
        dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
        row_bytes = t.row_bytes
        row_shape = t.shape[1:]
        align = _DARWIN_NOCACHE_ALIGN
        bytes_read = 0
        scratch: np.ndarray | None = None
        for start in range(0, self._table_rows, self.tile_rows):
            end = min(self._table_rows, start + self.tile_rows)
            p0 = int(np.searchsorted(sorted_ids, start, side="left"))
            p1 = int(np.searchsorted(sorted_ids, end, side="left"))
            if p0 == p1:
                continue
            tile_ids = sorted_ids[p0:p1]
            r0 = int(tile_ids[0])
            r1 = int(tile_ids[-1]) + 1
            span_rows = r1 - r0
            raw_b = span_rows * row_bytes
            bytes_read += (raw_b + align - 1) & ~(align - 1)
            if span_rows == (p1 - p0):
                t.read_rows_into(r0, span_rows, out[p0:p1])
                continue
            if scratch is None or scratch.shape[0] < span_rows:
                scratch = np.empty(
                    (max(span_rows, min(self.tile_rows, self._table_rows)), *row_shape), dtype=dt
                )
            view_buf = scratch[:span_rows]
            t.read_rows_into(r0, span_rows, view_buf)
            out[p0:p1] = view_buf[tile_ids - r0]
        return bytes_read

    def _read_tile_filtered_np(
        self,
        t: SafeTensorRange,
        sorted_ids: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """Sequentially stream only tiles containing `sorted_ids`, slicing `sorted_ids` in-RAM."""
        dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
        n = int(sorted_ids.size)
        out = np.empty((n, *t.shape[1:]), dtype=dt)
        bytes_read = self._read_tile_filtered_into(t, sorted_ids, out)
        return out, bytes_read

    def _read_tile_filtered_mx(
        self,
        t: SafeTensorRange,
        sorted_ids: np.ndarray,
    ) -> tuple[mx.array, int]:
        """Sequentially stream only tiles containing `sorted_ids` directly into an MLX array."""
        if t.file._fd is None and t.file._map is None:
            raise RuntimeError("SafeTensorMMap is closed")
        n = int(sorted_ids.size)
        if n == 0:
            return t.read_rows_to_mx(0, 0), 0
        out_shape = (n, *t.shape[1:])
        dst, view = _try_alloc_zero_copy_mx_view(out_shape, t.kind)
        if dst is not None and view is not None:
            bytes_read = self._read_tile_filtered_into(t, sorted_ids, view)
            del view
            return (dst.view(mx.bfloat16) if t.kind == "BF16" else dst), bytes_read
        out, bytes_read = self._read_tile_filtered_np(t, sorted_ids)
        arr = mx.array(out)
        del out
        return (arr.view(mx.bfloat16) if t.kind == "BF16" else arr), bytes_read

    def _resolve_resident_scales_with_bytes(
        self,
        row_ids: np.ndarray,
        *,
        spans_b: Sequence[tuple[int, int, np.ndarray]] | None = None,
        est_b_bytes: int | None = None,
        use_tile_filter: bool = False,
    ) -> tuple[mx.array, int]:
        """Recover exact Q8 scales from resident `s_hi4` (0 B disk) or `_t_scales` with disk bytes."""
        assert self._s_hi4_mx is not None
        if self._s_hi4_all_finite:
            idx_mx = mx.array(row_ids.astype(np.int32), dtype=mx.int32)
            return (self._s_hi4_mx[idx_mx] * 0.0625).astype(self._s_hi4_mx.dtype), 0
        if use_tile_filter:
            s_mx, bytes_s = self._read_tile_filtered_mx(self._t_scales, row_ids)
            return s_mx, int(bytes_s)
        if spans_b is None or est_b_bytes is None:
            spans_b, est_b_bytes, _ = _coalesce_row_spans(row_ids, row_bytes=self._t_scales.row_bytes)
        return self._read_spans_mx(self._t_scales, spans_b, int(row_ids.size)), int(est_b_bytes)

    def _resolve_resident_scales(
        self,
        row_ids: np.ndarray,
        *,
        spans_b: Sequence[tuple[int, int, np.ndarray]] | None = None,
        use_tile_filter: bool = False,
    ) -> mx.array:
        """Recover exact Q8 scales from resident `s_hi4` (0.0 ULP when finite) or `_t_scales`."""
        return self._resolve_resident_scales_with_bytes(
            row_ids,
            spans_b=spans_b,
            use_tile_filter=use_tile_filter,
        )[0]

    def _read_spans_mx(
        self,
        t: SafeTensorRange,
        spans: Sequence[tuple[int, int, np.ndarray]],
        total_rows: int,
    ) -> mx.array:
        if total_rows == 0:
            return t.read_rows_to_mx(0, 0)
        if len(spans) == 1:
            s0, s1, rel = spans[0]
            span_rows = s1 - s0
            if span_rows == int(rel.size) == total_rows:
                return t.read_rows_to_mx(s0, span_rows)
        out_shape = (total_rows, *t.shape[1:])
        dst, view = _try_alloc_zero_copy_mx_view(out_shape, t.kind)
        if dst is not None and view is not None:
            self._read_spans_into(t, spans, view)
            del view
            return dst.view(mx.bfloat16) if t.kind == "BF16" else dst
        out = self._read_spans_np(t, spans, total_rows)
        arr = mx.array(out)
        del out
        return arr.view(mx.bfloat16) if t.kind == "BF16" else arr

    def _qmm(self, x: mx.array, w: mx.array, s: mx.array, b: mx.array, *, bits: int, use_fp32: bool) -> mx.array:
        if use_fp32:
            return mx.quantized_matmul(
                x.astype(mx.float32),  # guard: allow-fp32
                w,
                s.astype(mx.float32),  # guard: allow-fp32
                b.astype(mx.float32),  # guard: allow-fp32
                transpose=True,
                group_size=64,
                bits=bits,
                mode="affine",
            )
        return mx.quantized_matmul(
            x,
            w,
            s,
            b,
            transpose=True,
            group_size=64,
            bits=bits,
            mode="affine",
        )

    def _compute_eps(self, y_hi_f32: mx.array, x_norm: mx.array, r_norm_f32: mx.array, *, use_fp32: bool) -> mx.array:
        # Mandatory upward-rounded ceil_f16 l2 norm + sound FP32/BF16 rounding margins.
        if use_fp32:
            # (1 + 1e-3) FP32 dot margin + FP32 output ULP slack even for degenerate r_v == 0 rows.
            base = mx.array(1.0 + BITWOVEN_FP32_DOT_MARGIN, dtype=mx.float32) * x_norm * r_norm_f32[None, :]  # guard: allow-fp32
            return (
                base
                + mx.array(1e-4, dtype=mx.float32) * mx.abs(y_hi_f32)  # guard: allow-fp32
                + mx.array(2e-4, dtype=mx.float32) * x_norm  # guard: allow-fp32
                + mx.array(1e-5, dtype=mx.float32)  # guard: allow-fp32
            )
        # GPU BF16 rounds both y_hi and y_q8 (<= 2^-8 each): exact bound requires
        # (1 + 2^-8) * (1 + 1e-3) < 1.006 on x_norm * r_norm and (2 / 255) < 1/127 on |y_hi|.
        return (
            mx.array(1.006, dtype=mx.float32) * x_norm * r_norm_f32[None, :]  # guard: allow-fp32
            + mx.array(1.0 / 127.0, dtype=mx.float32) * mx.abs(y_hi_f32)  # guard: allow-fp32
            + mx.array(2e-4, dtype=mx.float32) * x_norm  # guard: allow-fp32
            + mx.array(1e-4, dtype=mx.float32)  # guard: allow-fp32
        )

    @staticmethod
    def _select_topk_from_scores(
        scores_f32: np.ndarray,
        row_ids: np.ndarray | None,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact descending Top-K with deterministic lowest-token-id tie-breaking and NaN safety."""
        bsz, n_cand = scores_f32.shape
        k_eff = min(top_k, n_cand)
        out_ids = np.empty((bsz, k_eff), dtype=np.int32)
        out_vals = np.empty((bsz, k_eff), dtype=np.float32)
        if bsz == 0 or k_eff == 0:
            return out_ids, out_vals
        base_ids = np.arange(n_cand, dtype=np.int32) if row_ids is None else row_ids.astype(np.int32, copy=False)
        for b in range(bsz):
            s = scores_f32[b]
            has_nan = bool(np.isnan(s).any())
            if k_eff == 1:
                if has_nan:
                    nan_flag = np.isnan(s)
                    s_sort = np.where(nan_flag, -np.inf, s)
                    best_j = int(np.lexsort((base_ids, -s_sort, nan_flag))[0])
                elif row_ids is None:
                    best_j = int(np.argmax(s))
                else:
                    max_val = s.max()
                    ties = np.flatnonzero(s == max_val)
                    if ties.size == 1:
                        best_j = int(ties[0])
                    else:
                        best_j = int(ties[int(np.argmin(base_ids[ties]))])
                out_ids[b, 0] = base_ids[best_j]
                out_vals[b, 0] = s[best_j]
                continue
            if n_cand > k_eff and not has_nan:
                part = np.argpartition(-s, kth=k_eff - 1)[:k_eff]
                # Include any exact ties at the k-th boundary so lowest-id tie-break is 100% exact.
                kth_val = float(np.min(s[part]))
                if math.isfinite(kth_val):
                    pool = np.flatnonzero(s >= kth_val)
                else:
                    pool = np.arange(n_cand, dtype=np.intp)
            else:
                pool = np.arange(n_cand, dtype=np.intp)
            if has_nan:
                s_pool = s[pool]
                nan_flag = np.isnan(s_pool)
                s_sort = np.where(nan_flag, -np.inf, s_pool)
                order = np.lexsort((base_ids[pool], -s_sort, nan_flag))[:k_eff]
            else:
                order = np.lexsort((base_ids[pool], -s[pool]))[:k_eff]
            chosen = pool[order]
            out_ids[b] = base_ids[chosen]
            out_vals[b] = s[chosen]
        return out_ids, out_vals

    @classmethod
    def _tile_topk_gpu(
        cls,
        y_t_f32: mx.array,
        start: int,
        k_req: int,
        row_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract exact top-k (with exact lowest-id boundary ties & NaN safety) per tile."""
        bsz, cnt = int(y_t_f32.shape[0]), int(y_t_f32.shape[1])
        if k_req == 1:
            has_nan_mx = mx.any(mx.isnan(y_t_f32))
            best_j = mx.argmax(y_t_f32, axis=-1)
            best_v = mx.max(y_t_f32, axis=-1)
            if row_ids is None:
                mx.eval(has_nan_mx, best_j, best_v)  # guard: allow-eval
                if not bool(has_nan_mx.item()):
                    return (
                        (np.asarray(best_j, dtype=np.int32) + start).reshape(bsz, 1),
                        np.asarray(best_v, dtype=np.float32).reshape(bsz, 1),
                    )
            else:
                unique_max_mx = mx.all(mx.sum(y_t_f32 == best_v[:, None], axis=-1) == 1)
                mx.eval(has_nan_mx, unique_max_mx, best_j, best_v)  # guard: allow-eval
                if not bool(has_nan_mx.item()) and bool(unique_max_mx.item()):
                    ids_arr = np.asarray(row_ids, dtype=np.int32)
                    return (
                        ids_arr[np.asarray(best_j, dtype=np.intp)].reshape(bsz, 1),
                        np.asarray(best_v, dtype=np.float32).reshape(bsz, 1),
                    )
        mx.eval(y_t_f32)  # guard: allow-eval
        return cls._select_topk_from_scores(
            np.asarray(y_t_f32, dtype=np.float32),
            np.arange(start, start + cnt, dtype=np.int32) if row_ids is None else row_ids,
            k_req,
        )

    def _approx_delta_and_slack(
        self,
        x_use: mx.array,
        x_gsum_f32: mx.array,
        x_norm: mx.array,
        y_hi_t: mx.array,
        w_lo_t: mx.array,
        s_t: mx.array,
        b_t: mx.array,
        b_hi_t: mx.array,
        *,
        use_fp32: bool,
    ) -> tuple[mx.array, mx.array]:
        """Compute `y_hi + y_lo_delta` (+ exact BF16/F16 `b_delta` group correction) and tight sound slack."""
        b_delta_f32 = b_t.astype(mx.float32) - b_hi_t.astype(mx.float32)  # guard: allow-fp32
        if use_fp32:
            y_lo_f32 = self._qmm(x_use, w_lo_t, s_t, b_delta_f32, bits=4, use_fp32=True)
            y_ap_t = y_hi_t + y_lo_f32
            sl_t = (
                mx.array(1e-3, dtype=mx.float32) * (mx.abs(y_hi_t) + mx.abs(y_lo_f32))  # guard: allow-fp32
                + mx.array(1e-3, dtype=mx.float32) * x_norm  # guard: allow-fp32
                + mx.array(1e-4, dtype=mx.float32)  # guard: allow-fp32
            )
            return y_ap_t, sl_t
        b_delta_raw = b_delta_f32.astype(b_t.dtype)
        b_delta_t = mx.where(mx.isfinite(b_delta_raw), b_delta_raw, mx.array(0.0, dtype=b_t.dtype))
        y_lo_f32 = self._qmm(x_use, w_lo_t, s_t, b_delta_t, bits=4, use_fp32=False).astype(mx.float32)  # guard: allow-fp32
        # Exact 64-elem group-sum correction eliminates any BF16/F16 rounding error in (b - b_hi4).
        err_b = b_delta_f32 - b_delta_t.astype(mx.float32)  # guard: allow-fp32
        corr_b = x_gsum_f32 @ err_b.T
        y_ap_t = y_hi_t + y_lo_f32 + corr_b
        # Worst-case scalar BF16 rounding of y_hi, y_lo, y_q8 (2/255 < 1/127 on |y_hi|+|y_lo|,
        # 1/256 < 1/254 on |corr_b|) + FP32 dot slack.
        sl_t = (
            mx.array(1.0 / 127.0, dtype=mx.float32) * (mx.abs(y_hi_t) + mx.abs(y_lo_f32))  # guard: allow-fp32
            + mx.array(1.0 / 254.0, dtype=mx.float32) * mx.abs(corr_b)  # guard: allow-fp32
            + mx.array(5e-4, dtype=mx.float32) * x_norm  # guard: allow-fp32
            + mx.array(1e-3, dtype=mx.float32)  # guard: allow-fp32
        )
        return y_ap_t, sl_t

    def _sequential_lo4_delta_exact(
        self,
        x_use: mx.array,
        x_gsum_f32: mx.array,
        x_norm: mx.array,
        k_req: int,
        *,
        use_fp32: bool,
        y_hi_f32_full: mx.array | None,
        y_hi_tiles_f32: list[mx.array] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-pass streaming sequential `lo4` scan with zero re-reads and tiny in-RAM exact Q8 polish."""
        tau_running: mx.array | None = None
        top_k_lo: mx.array | None = None
        rows_seen = 0
        kept_ids_list: list[np.ndarray] = []
        kept_hi_ap_list: list[np.ndarray] = []
        kept_w_lo_list: list[np.ndarray] = []
        kept_b_raw_list: list[np.ndarray] = []
        kept_s_raw_list: list[np.ndarray] = []
        kept_w_lo_bytes = 0
        dropped_cached_weights = False
        prev_tau_np: np.ndarray | None = None
        max_kept_bytes = max(1, int(_BITWOVEN_SEQ_KEPT_MAX_BYTES))
        prune_thresh = min(max_kept_bytes, max(1, self.tile_rows * self._t_w_lo4.row_bytes))

        for ti, start in enumerate(range(0, self._table_rows, self.tile_rows)):
            cnt = min(self.tile_rows, self._table_rows - start)
            act_np = (
                None
                if self._active_row_mask_np is None
                else self._active_row_mask_np[start : start + cnt]
            )
            act_cnt = cnt if act_np is None else int(np.count_nonzero(act_np))
            if act_cnt == 0:
                continue
            w_lo_t = self._read_range_mx(self._t_w_lo4, start, cnt)
            b_t = self._read_range_mx(self._t_biases, start, cnt)
            s_t_from_disk = False
            if self.hi4_resident:
                assert (
                    self._s_hi4_mx is not None
                    and self._b_hi4_mx is not None
                    and y_hi_f32_full is not None
                )
                if self._s_hi4_all_finite:
                    s_t = (self._s_hi4_mx[start : start + cnt] * 0.0625).astype(self._s_hi4_mx.dtype)
                    b_hi_t = self._b_hi4_mx[start : start + cnt]
                    y_hi_t = y_hi_f32_full[:, start : start + cnt]
                else:
                    assert self._w_hi4_mx is not None
                    s_t = self._read_range_mx(self._t_scales, start, cnt)
                    s_t_from_disk = True
                    b_hi_raw = self._b_hi4_mx[start : start + cnt]
                    b_hi_t = mx.where(mx.isfinite(b_hi_raw), b_hi_raw, b_t)
                    s_hi_f32 = s_t.astype(mx.float32) * mx.array(16.0, dtype=mx.float32)  # guard: allow-fp32
                    y_hi_t = self._qmm(
                        x_use,
                        self._w_hi4_mx[start : start + cnt],
                        s_hi_f32,
                        b_hi_t,
                        bits=4,
                        use_fp32=True,
                    )
            else:
                assert y_hi_tiles_f32 is not None
                s_t = self._read_range_mx(self._t_scales, start, cnt)
                s_t_from_disk = True
                b_hi_raw = self._read_range_mx(self._t_b_hi4, start, cnt)
                b_hi_t = mx.where(mx.isfinite(b_hi_raw), b_hi_raw, b_t)
                y_hi_t = y_hi_tiles_f32[ti]

            y_ap_t, sl_t = self._approx_delta_and_slack(
                x_use, x_gsum_f32, x_norm, y_hi_t, w_lo_t, s_t, b_t, b_hi_t, use_fp32=use_fp32
            )
            lo_ap_t = y_ap_t - sl_t
            hi_ap_t = y_ap_t + sl_t
            lo_ap_safe = mx.where(mx.isnan(lo_ap_t) | mx.isinf(lo_ap_t), mx.array(-math.inf, dtype=mx.float32), lo_ap_t)  # guard: allow-fp32
            act_mx = (
                None
                if self._active_row_mask_mx is None
                else self._active_row_mask_mx[start : start + cnt]
            )
            if act_mx is not None:
                lo_ap_safe = mx.where(
                    act_mx[None, :], lo_ap_safe, mx.array(-math.inf, dtype=mx.float32)  # guard: allow-fp32
                )

            rows_seen += act_cnt
            if k_req == 1:
                t_max = mx.max(lo_ap_safe, axis=-1, keepdims=True)
                tau_running = t_max if tau_running is None else mx.maximum(tau_running, t_max)
            else:
                k_t = min(k_req, act_cnt)
                t_top = mx.topk(lo_ap_safe, k=k_t, axis=-1)
                merged = t_top if top_k_lo is None else mx.concatenate([top_k_lo, t_top], axis=-1)
                top_k_lo = mx.topk(merged, k=min(k_req, int(merged.shape[-1])), axis=-1)
                tau_running = mx.min(top_k_lo, axis=-1, keepdims=True) if rows_seen >= k_req else None

            if tau_running is None:
                mx.eval(hi_ap_t)  # guard: allow-eval
                if act_np is None:
                    keep_local = np.arange(cnt, dtype=np.int64)
                    hi_ap_keep_np = np.asarray(hi_ap_t, dtype=np.float32).copy()
                else:
                    keep_local = np.flatnonzero(act_np)
                    hi_ap_keep_np = np.ascontiguousarray(
                        np.asarray(hi_ap_t, dtype=np.float32)[:, keep_local]
                    )
            else:
                non_fin = mx.isnan(y_ap_t) | mx.isinf(y_ap_t) | mx.isnan(sl_t) | mx.isinf(sl_t)
                keep_mask = mx.any((hi_ap_t >= tau_running) | non_fin, axis=0)
                if act_mx is not None:
                    keep_mask = keep_mask & act_mx
                mx.eval(keep_mask, hi_ap_t, tau_running)  # guard: allow-eval
                keep_local = np.flatnonzero(np.asarray(keep_mask, dtype=np.bool_))
                hi_ap_keep_np = (
                    np.ascontiguousarray(np.asarray(hi_ap_t, dtype=np.float32)[:, keep_local])
                    if keep_local.size > 0
                    else np.empty((int(hi_ap_t.shape[0]), 0), dtype=np.float32)
                )

            if keep_local.size > 0:
                kept_ids_list.append(keep_local + start)
                kept_hi_ap_list.append(hi_ap_keep_np)
                if not dropped_cached_weights:
                    w_lo_np, w_lo_alias = self._raw_np_view(w_lo_t, self._t_w_lo4.kind)
                    b_np, b_alias = self._raw_np_view(b_t, self._t_biases.kind)
                    w_keep = w_lo_np[keep_local]
                    b_keep = b_np[keep_local]
                    del w_lo_np, w_lo_alias, b_np, b_alias
                    kept_w_lo_list.append(w_keep)
                    kept_b_raw_list.append(b_keep)
                    kept_w_lo_bytes += int(w_keep.nbytes) + int(b_keep.nbytes)
                    if s_t_from_disk:
                        s_np, s_alias = self._raw_np_view(s_t, self._t_scales.kind)
                        s_keep = s_np[keep_local]
                        del s_np, s_alias
                        kept_s_raw_list.append(s_keep)
                        kept_w_lo_bytes += int(s_keep.nbytes)

            del w_lo_t, b_t
            if s_t_from_disk:
                del s_t, b_hi_t

            if (
                tau_running is not None
                and not dropped_cached_weights
                and kept_w_lo_bytes > prune_thresh
            ):
                tau_cur_np = np.asarray(tau_running, dtype=np.float32)
                if (
                    prev_tau_np is None
                    or bool(np.any(tau_cur_np > prev_tau_np))
                    or kept_w_lo_bytes > max_kept_bytes
                ):
                    chunk_pos = [
                        np.flatnonzero(
                            np.any((hi_c >= tau_cur_np) | ~np.isfinite(hi_c), axis=0)
                        )
                        for hi_c in kept_hi_ap_list
                    ]
                    if any(p.size > 0 for p in chunk_pos):
                        new_ids: list[np.ndarray] = []
                        new_hi: list[np.ndarray] = []
                        new_w: list[np.ndarray] = []
                        new_b: list[np.ndarray] = []
                        new_s: list[np.ndarray] = []
                        new_bytes = 0
                        has_s = bool(kept_s_raw_list)
                        for ci, p in enumerate(chunk_pos):
                            ids_c = kept_ids_list[ci]
                            hi_c = kept_hi_ap_list[ci]
                            w_c_old = kept_w_lo_list[ci]
                            b_c_old = kept_b_raw_list[ci]
                            s_c_old = kept_s_raw_list[ci] if has_s else None
                            kept_ids_list[ci] = np.empty(0, dtype=ids_c.dtype)
                            kept_hi_ap_list[ci] = np.empty(0, dtype=hi_c.dtype)
                            kept_w_lo_list[ci] = np.empty(0, dtype=w_c_old.dtype)
                            kept_b_raw_list[ci] = np.empty(0, dtype=b_c_old.dtype)
                            if s_c_old is not None:
                                kept_s_raw_list[ci] = np.empty(0, dtype=s_c_old.dtype)
                            if p.size == 0:
                                del ids_c, hi_c, w_c_old, b_c_old, s_c_old
                                continue
                            full_c = p.size == ids_c.shape[0]
                            new_ids.append(ids_c if full_c else ids_c[p])
                            new_hi.append(hi_c if full_c else hi_c[:, p])
                            w_c = w_c_old if full_c else w_c_old[p]
                            b_c = b_c_old if full_c else b_c_old[p]
                            del ids_c, hi_c, w_c_old, b_c_old
                            new_w.append(w_c)
                            new_b.append(b_c)
                            new_bytes += int(w_c.nbytes) + int(b_c.nbytes)
                            if s_c_old is not None:
                                s_c = s_c_old if full_c else s_c_old[p]
                                del s_c_old
                                new_s.append(s_c)
                                new_bytes += int(s_c.nbytes)
                        kept_ids_list = new_ids
                        kept_hi_ap_list = new_hi
                        kept_w_lo_list = new_w
                        kept_b_raw_list = new_b
                        kept_s_raw_list = new_s
                        kept_w_lo_bytes = new_bytes
                    prev_tau_np = tau_cur_np.copy()
                if kept_w_lo_bytes > max_kept_bytes:
                    kept_w_lo_list.clear()
                    kept_b_raw_list.clear()
                    kept_s_raw_list.clear()
                    kept_w_lo_bytes = 0
                    dropped_cached_weights = True

        assert tau_running is not None
        mx.eval(tau_running)  # guard: allow-eval
        tau_global_np = np.asarray(tau_running, dtype=np.float32)
        per_chunk_pos = [
            np.flatnonzero(np.any((hi_c >= tau_global_np) | ~np.isfinite(hi_c), axis=0))
            for hi_c in kept_hi_ap_list
        ]
        if not any(p.size > 0 for p in per_chunk_pos):
            per_chunk_pos = [np.arange(int(c.size), dtype=np.int64) for c in kept_ids_list]

        def _gather_filtered(chunks: list[np.ndarray]) -> np.ndarray:
            parts: list[np.ndarray] = []
            for ci, p in enumerate(per_chunk_pos):
                arr_c = chunks[ci]
                if p.size > 0:
                    parts.append(arr_c if p.size == arr_c.shape[0] else arr_c[p])
                chunks[ci] = np.empty(0, dtype=arr_c.dtype)
            chunks.clear()
            return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

        kept_hi_ap_list.clear()
        band_ids = _gather_filtered(kept_ids_list)

        if dropped_cached_weights:
            bsz = int(x_use.shape[0])
            best_ids_list: list[np.ndarray] = []
            best_vals_list: list[np.ndarray] = []
            for p0 in range(0, int(band_ids.size), self.tile_rows):
                sub_ids = band_ids[p0 : p0 + self.tile_rows]
                hr = self._read_stored_rows(sub_ids)
                assert hr.scales is not None and hr.biases is not None
                y_c = self._qmm(x_use, hr.weight, hr.scales, hr.biases, bits=8, use_fp32=use_fp32)
                y_c_f32 = y_c if use_fp32 else y_c.astype(mx.float32)  # guard: allow-fp32
                mx.eval(y_c_f32)  # guard: allow-eval
                c_ids, c_vals = self._select_topk_from_scores(
                    np.asarray(y_c_f32, dtype=np.float32), self._to_orig_ids(sub_ids), k_req
                )
                best_ids_list.append(c_ids)
                best_vals_list.append(c_vals)
            cat_ids = np.concatenate(best_ids_list, axis=1)
            cat_vals = np.concatenate(best_vals_list, axis=1)
            k_out = min(k_req, int(cat_ids.shape[1]))
            top_ids_np = np.empty((bsz, k_out), dtype=np.int32)
            top_vals_np = np.empty((bsz, k_out), dtype=np.float32)
            for b in range(bsz):
                sv = cat_vals[b]
                nan_f = np.isnan(sv)
                sv_sort = np.where(nan_f, -np.inf, sv)
                order = np.lexsort((cat_ids[b], -sv_sort, nan_f))[:k_out]
                top_ids_np[b] = cat_ids[b, order]
                top_vals_np[b] = sv[order]
            return top_ids_np, top_vals_np

        w_lo_b_np = _gather_filtered(kept_w_lo_list)
        b_b_np = _gather_filtered(kept_b_raw_list)
        b_b = mx.array(b_b_np).view(mx.bfloat16) if self._t_biases.kind == "BF16" else mx.array(b_b_np)

        if self.hi4_resident:
            assert self._w_hi4_np is not None and self._s_hi4_mx is not None
            w_hi_b_np = self._w_hi4_np[band_ids]
            if kept_s_raw_list:
                s_b_np = _gather_filtered(kept_s_raw_list)
                s_b = mx.array(s_b_np).view(mx.bfloat16) if self._t_scales.kind == "BF16" else mx.array(s_b_np)
            else:
                s_b = self._resolve_resident_scales(band_ids)
        else:
            sp_lo_b, _, _ = _coalesce_row_spans(band_ids, row_bytes=self._t_w_hi4.row_bytes)
            w_hi_b_np = self._read_spans_np(self._t_w_hi4, sp_lo_b, int(band_ids.size))
            s_b_np = _gather_filtered(kept_s_raw_list)
            s_b = mx.array(s_b_np).view(mx.bfloat16) if self._t_scales.kind == "BF16" else mx.array(s_b_np)

        w_q8_b = mx.array(reweave_hi4_lo4_to_q8_np(w_hi_b_np, w_lo_b_np))
        y_b = self._qmm(x_use, w_q8_b, s_b, b_b, bits=8, use_fp32=use_fp32)
        y_b_f32 = y_b if use_fp32 else y_b.astype(mx.float32)  # guard: allow-fp32
        mx.eval(y_b_f32)  # guard: allow-eval
        return self._select_topk_from_scores(
            np.asarray(y_b_f32, dtype=np.float32), self._to_orig_ids(band_ids), k_req
        )

    def topk_exact(
        self,
        hidden: mx.array,
        *,
        top_k: int = 1,
        union_gate_max_frac: float | None = None,
        precision: str = "auto",
    ) -> tuple[mx.array, mx.array]:
        """Return exact `(top_ids [B, K], top_logits [B, K])` with 100.000% Q8_g64 parity."""
        if self._closed:
            raise ValueError("BitWovenQ8ColdLMHead is closed")
        k_req = int(top_k)
        if k_req < 1 or k_req > self.size:
            raise ValueError(f"top_k must be in [1, {self.size}], got {top_k}")
        if precision not in ("auto", "bf16", "fp32"):
            raise ValueError(f"Unsupported precision={precision!r}")
        # MLX CPU quantized_matmul in BF16 accumulates in BF16 (~0.96 drift); use FP32 on CPU.
        use_fp32 = precision == "fp32" or (precision == "auto" and mx.default_device() == mx.cpu)
        gate_max = self.union_gate_max_frac if union_gate_max_frac is None else float(union_gate_max_frac)

        if hidden.ndim < 1 or int(hidden.shape[-1]) != self.hidden_size:
            raise ValueError(
                f"Expected hidden[..., {self.hidden_size}], got shape {tuple(int(d) for d in hidden.shape)}"
            )
        squeeze_1d = hidden.ndim == 1
        x_in = hidden.reshape(1, -1) if squeeze_1d else hidden.reshape(-1, self.hidden_size)
        bsz = int(x_in.shape[0])
        if bsz == 0:
            self.last_stats = {
                "batch_size": 0,
                "top_k": k_req,
                "vocab_size": self.size,
                "n_union": 0,
                "union_frac": 0.0,
                "pruned_pct": 100.0,
                "used_sparse_lo4": True,
                "page_amp_fallback": False,
                "lo4_io_mode": "empty_batch",
                "gate_us": 0.0,
                "lo4_bytes_read": 0,
                "lo4_bytes_full": self._full_pass2_disk_bytes(use_delta_path=True),
                "permuted": self._inv_perm is not None,
                "n_spans": 0,
                "inv_perm_bytes": int(self._inv_perm.nbytes) if self._inv_perm is not None else 0,
            }
            return mx.zeros((0, k_req), dtype=mx.int32), mx.zeros((0, k_req), dtype=mx.float32)  # guard: allow-fp32
        x_use = x_in.astype(mx.float32) if use_fp32 else x_in.astype(mx.bfloat16)  # guard: allow-fp32
        x_f32 = x_use if use_fp32 else x_use.astype(mx.float32)  # guard: allow-fp32
        x_norm = mx.sqrt(mx.sum(mx.square(x_f32), axis=-1, keepdims=True))
        x_gsum_f32 = mx.sum(x_f32.reshape(bsz, -1, 64), axis=-1)

        # --- Pass 1: native 4-bit hi4 GEMM + exact Cauchy-Schwarz survivor union ---
        y_hi_f32_full: mx.array | None = None
        y_hi_tiles_f32: list[mx.array] | None = None
        if self.hi4_resident:
            assert self._w_hi4_mx is not None and self._s_hi4_mx is not None and self._b_hi4_mx is not None
            y_hi = self._qmm(x_use, self._w_hi4_mx, self._s_hi4_mx, self._b_hi4_mx, bits=4, use_fp32=use_fp32)
            y_hi_f32_full = y_hi if use_fp32 else y_hi.astype(mx.float32)  # guard: allow-fp32
            eps = self._compute_eps(y_hi_f32_full, x_norm, self._r_norm_f32_mx, use_fp32=use_fp32)
            lo = y_hi_f32_full - eps
            hi = y_hi_f32_full + eps
            lo_safe = mx.where(mx.isnan(lo) | mx.isinf(lo), mx.array(-math.inf, dtype=mx.float32), lo)  # guard: allow-fp32
            if self._active_row_mask_mx is not None:
                lo_safe = mx.where(
                    self._active_row_mask_mx[None, :],
                    lo_safe,
                    mx.array(-math.inf, dtype=mx.float32),  # guard: allow-fp32
                )
            if k_req == 1:
                tau = mx.max(lo_safe, axis=-1, keepdims=True)
            else:
                tau = mx.min(mx.topk(lo_safe, k=k_req, axis=-1), axis=-1, keepdims=True)
            cand_mask = (hi >= tau) | mx.isnan(lo) | mx.isinf(lo) | mx.isnan(hi) | mx.isinf(hi)
            if self._active_row_mask_mx is not None:
                cand_mask = cand_mask & self._active_row_mask_mx[None, :]
            union_mask = mx.any(cand_mask, axis=0)
            n_union_mx = mx.sum(union_mask)
            mx.eval(y_hi_f32_full, union_mask, n_union_mx)  # guard: allow-eval
        else:
            y_hi_tiles_f32 = []
            hi_tiles: list[mx.array] = []
            lo_tiles: list[mx.array] = []
            for start in range(0, self._table_rows, self.tile_rows):
                cnt = min(self.tile_rows, self._table_rows - start)
                wt = self._read_range_mx(self._t_w_hi4, start, cnt)
                st = self._read_range_mx(self._t_s_hi4, start, cnt)
                bt = self._read_range_mx(self._t_b_hi4, start, cnt)
                yt = self._qmm(x_use, wt, st, bt, bits=4, use_fp32=use_fp32)
                yt_f32 = yt if use_fp32 else yt.astype(mx.float32)  # guard: allow-fp32
                et = self._compute_eps(
                    yt_f32,
                    x_norm,
                    self._r_norm_f32_mx[start : start + cnt],
                    use_fp32=use_fp32,
                )
                lt = yt_f32 - et
                ht = yt_f32 + et
                st_fin = mx.all(mx.isfinite(st.astype(mx.float32)))  # guard: allow-fp32
                bt_fin = mx.all(mx.isfinite(bt.astype(mx.float32)))  # guard: allow-fp32
                mx.eval(yt_f32, lt, ht, st_fin, bt_fin)  # guard: allow-eval
                if bool(st_fin.item()) and bool(bt_fin.item()):
                    y_hi_tiles_f32.append(yt_f32)
                else:
                    s_t = self._read_range_mx(self._t_scales, start, cnt)
                    if bool(bt_fin.item()):
                        b_hi_clean = bt
                    else:
                        b_t = self._read_range_mx(self._t_biases, start, cnt)
                        b_hi_clean = mx.where(mx.isfinite(bt), bt, b_t)
                    s_hi_f32 = s_t.astype(mx.float32) * mx.array(16.0, dtype=mx.float32)  # guard: allow-fp32
                    yt_clean = self._qmm(
                        x_use,
                        wt,
                        s_hi_f32,
                        b_hi_clean,
                        bits=4,
                        use_fp32=True,
                    )
                    mx.eval(yt_clean)  # guard: allow-eval
                    y_hi_tiles_f32.append(yt_clean)
                lo_tiles.append(lt)
                hi_tiles.append(ht)
            lo = mx.concatenate(lo_tiles, axis=-1)
            hi = mx.concatenate(hi_tiles, axis=-1)
            lo_safe = mx.where(mx.isnan(lo) | mx.isinf(lo), mx.array(-math.inf, dtype=mx.float32), lo)  # guard: allow-fp32
            if self._active_row_mask_mx is not None:
                lo_safe = mx.where(
                    self._active_row_mask_mx[None, :],
                    lo_safe,
                    mx.array(-math.inf, dtype=mx.float32),  # guard: allow-fp32
                )
            if k_req == 1:
                tau = mx.max(lo_safe, axis=-1, keepdims=True)
            else:
                tau = mx.min(mx.topk(lo_safe, k=k_req, axis=-1), axis=-1, keepdims=True)
            cand_mask = (hi >= tau) | mx.isnan(lo) | mx.isinf(lo) | mx.isnan(hi) | mx.isinf(hi)
            if self._active_row_mask_mx is not None:
                cand_mask = cand_mask & self._active_row_mask_mx[None, :]
            union_mask = mx.any(cand_mask, axis=0)
            n_union_mx = mx.sum(union_mask)
            mx.eval(union_mask, n_union_mx)  # guard: allow-eval

        # --- Exact < 5 us Pass-1 runtime union-fraction gate ---
        n_union_i = int(n_union_mx.item())
        vocab_sz = self.size
        t_gate0 = time.perf_counter_ns()
        sparse_ok = 0 <= n_union_i <= vocab_sz and vocab_sz > 0 and (n_union_i / vocab_sz) <= gate_max
        gate_us = (time.perf_counter_ns() - t_gate0) / 1e3

        full_lo4_bytes = self._full_pass2_disk_bytes(use_delta_path=True)
        page_amp_fallback = False
        lo4_io_mode = "seq_full_failclosed"
        lo4_bytes_read = 0
        n_spans = 0

        if sparse_ok and n_union_i > 0:
            union_ids = np.flatnonzero(np.asarray(union_mask, dtype=np.bool_))
            if self.lo4_resident:
                assert (
                    self._w_hi4_np is not None
                    and self._w_lo4_np is not None
                    and self._scales_mx is not None
                    and self._biases_mx is not None
                )
                lo4_io_mode = "resident_sparse"
                idx_mx = mx.array(union_ids.astype(np.int32), dtype=mx.int32)
                w_q8_sub = mx.array(
                    reweave_hi4_lo4_to_q8_np(self._w_hi4_np[union_ids], self._w_lo4_np[union_ids])
                )
                y_sub = self._qmm(
                    x_use,
                    w_q8_sub,
                    self._scales_mx[idx_mx],
                    self._biases_mx[idx_mx],
                    bits=8,
                    use_fp32=use_fp32,
                )
                y_sub_f32 = y_sub if use_fp32 else y_sub.astype(mx.float32)  # guard: allow-fp32
                mx.eval(y_sub_f32)  # guard: allow-eval
                lo4_bytes_read = int(union_ids.size) * (self._t_w_lo4.row_bytes + self._t_biases.row_bytes)
                top_ids_np, top_vals_np = self._select_topk_from_scores(
                    np.asarray(y_sub_f32, dtype=np.float32), self._to_orig_ids(union_ids), k_req
                )
            else:
                use_delta_path = (not self.hi4_resident and union_ids.size > 512) or (
                    self.hi4_resident and union_ids.size > 4096
                )
                (
                    spans_lo,
                    spans_b,
                    est_lo_bytes,
                    est_b_bytes,
                    est_aligned_bytes,
                    est_cost_bytes,
                    seq_ref_bytes,
                ) = self._estimate_disk_gather_cost(union_ids, use_delta_path=use_delta_path)
                n_spans = len(spans_lo)
                full_lo4_bytes = seq_ref_bytes
                # Seek- and page-amplification guard across ALL active disk-backed tensors for the
                # current mode (Hybrid 2x/3x and Pure-SSD 4x): if random 16 KiB IOPS cost would
                # exceed sequential scan cost, keep `union_ids` and stream only touched tiles
                # sequentially in-RAM (avoiding BOTH random 16 KiB NVMe IOPS AND full-vocab tiles).
                use_tile_filter = est_cost_bytes > self.page_amp_max_frac * seq_ref_bytes
                page_amp_fallback = use_tile_filter
                lo4_io_mode = "seq_filtered_union" if use_tile_filter else "sparse_spans"
                if use_delta_path:
                    # Zero-reread sparse lo4 delta path: reuse Pass-1 y_hi (avoids both w_hi4
                    # re-reads and large >4K-row CPU byte-shuffles), then exact-reweave tiny band!
                    idx_mx = mx.array(union_ids.astype(np.int32), dtype=mx.int32)
                    if self.hi4_resident:
                        assert (
                            y_hi_f32_full is not None
                            and self._b_hi4_mx is not None
                            and self._w_hi4_np is not None
                        )
                        if use_tile_filter:
                            w_lo_sub, bytes_w = self._read_tile_filtered_mx(self._t_w_lo4, union_ids)
                            b_sub, bytes_b = self._read_tile_filtered_mx(self._t_biases, union_ids)
                            s_sub, bytes_s = self._resolve_resident_scales_with_bytes(
                                union_ids, use_tile_filter=True
                            )
                            lo4_bytes_read = bytes_w + bytes_b + bytes_s
                        else:
                            w_lo_sub = self._read_spans_mx(self._t_w_lo4, spans_lo, int(union_ids.size))
                            b_sub = self._read_spans_mx(self._t_biases, spans_b, int(union_ids.size))
                            s_sub, bytes_s = self._resolve_resident_scales_with_bytes(
                                union_ids, spans_b=spans_b, est_b_bytes=est_b_bytes
                            )
                            lo4_bytes_read = est_lo_bytes + est_b_bytes + bytes_s
                        if self._s_hi4_all_finite:
                            y_hi_sub = y_hi_f32_full[:, idx_mx]
                            b_hi_sub = self._b_hi4_mx[idx_mx]
                        else:
                            assert self._w_hi4_mx is not None
                            b_hi_raw = self._b_hi4_mx[idx_mx]
                            b_hi_sub = mx.where(mx.isfinite(b_hi_raw), b_hi_raw, b_sub)
                            s_hi_f32 = s_sub.astype(mx.float32) * mx.array(16.0, dtype=mx.float32)  # guard: allow-fp32
                            y_hi_sub = self._qmm(
                                x_use,
                                self._w_hi4_mx[idx_mx],
                                s_hi_f32,
                                b_hi_sub,
                                bits=4,
                                use_fp32=True,
                            )
                    else:
                        assert y_hi_tiles_f32 is not None
                        y_hi_all = mx.concatenate(y_hi_tiles_f32, axis=-1)
                        y_hi_sub = y_hi_all[:, idx_mx]
                        if use_tile_filter:
                            w_lo_sub, bytes_w = self._read_tile_filtered_mx(self._t_w_lo4, union_ids)
                            s_sub, bytes_s = self._read_tile_filtered_mx(self._t_scales, union_ids)
                            b_sub, bytes_b = self._read_tile_filtered_mx(self._t_biases, union_ids)
                            b_hi_raw, bytes_bhi = self._read_tile_filtered_mx(self._t_b_hi4, union_ids)
                            lo4_bytes_read = bytes_w + bytes_s + bytes_b + bytes_bhi
                        else:
                            w_lo_sub = self._read_spans_mx(self._t_w_lo4, spans_lo, int(union_ids.size))
                            s_sub = self._read_spans_mx(self._t_scales, spans_b, int(union_ids.size))
                            b_sub = self._read_spans_mx(self._t_biases, spans_b, int(union_ids.size))
                            b_hi_raw = self._read_spans_mx(self._t_b_hi4, spans_b, int(union_ids.size))
                            lo4_bytes_read = est_aligned_bytes
                        b_hi_sub = mx.where(mx.isfinite(b_hi_raw), b_hi_raw, b_sub)
                    y_ap, sl = self._approx_delta_and_slack(
                        x_use, x_gsum_f32, x_norm, y_hi_sub, w_lo_sub, s_sub, b_sub, b_hi_sub, use_fp32=use_fp32
                    )
                    lo_ap = y_ap - sl
                    hi_ap = y_ap + sl
                    lo_ap_safe = mx.where(mx.isnan(lo_ap) | mx.isinf(lo_ap), mx.array(-math.inf, dtype=mx.float32), lo_ap)  # guard: allow-fp32
                    k_sub = min(k_req, int(union_ids.size))
                    if k_sub == 1:
                        tau_sub = mx.max(lo_ap_safe, axis=-1, keepdims=True)
                    else:
                        tau_sub = mx.min(mx.topk(lo_ap_safe, k=k_sub, axis=-1), axis=-1, keepdims=True)
                    non_fin = mx.isnan(y_ap) | mx.isinf(y_ap) | mx.isnan(sl) | mx.isinf(sl)
                    band_m = mx.any((hi_ap >= tau_sub) | non_fin, axis=0)
                    mx.eval(band_m)  # guard: allow-eval
                    band_loc = np.flatnonzero(np.asarray(band_m, dtype=np.bool_))
                    if band_loc.size == 0:
                        band_loc = np.arange(union_ids.size, dtype=np.int64)
                    band_ids = union_ids[band_loc]
                    band_loc_mx = mx.array(band_loc.astype(np.int32), dtype=mx.int32)
                    if self.hi4_resident:
                        assert self._w_hi4_np is not None
                        w_hi_b_np = self._w_hi4_np[band_ids]
                    else:
                        sp_hi_b, est_whi_b_bytes, _ = _coalesce_row_spans(
                            band_ids, row_bytes=self._t_w_hi4.row_bytes
                        )
                        w_hi_b_np = self._read_spans_np(self._t_w_hi4, sp_hi_b, int(band_ids.size))
                        lo4_bytes_read += est_whi_b_bytes
                    w_lo_view, w_lo_alias = self._raw_np_view(w_lo_sub, self._t_w_lo4.kind)
                    w_lo_b_np = w_lo_view[band_loc]
                    del w_lo_view, w_lo_alias
                    w_q8_b = mx.array(reweave_hi4_lo4_to_q8_np(w_hi_b_np, w_lo_b_np))
                    s_b = s_sub[band_loc_mx]
                    b_b = b_sub[band_loc_mx]
                    y_sub = self._qmm(x_use, w_q8_b, s_b, b_b, bits=8, use_fp32=use_fp32)
                    y_sub_f32 = y_sub if use_fp32 else y_sub.astype(mx.float32)  # guard: allow-fp32
                    mx.eval(y_sub_f32)  # guard: allow-eval
                    top_ids_np, top_vals_np = self._select_topk_from_scores(
                        np.asarray(y_sub_f32, dtype=np.float32), self._to_orig_ids(band_ids), k_req
                    )
                else:
                    if use_tile_filter:
                        w_lo4_sub_np, bytes_w = self._read_tile_filtered_np(self._t_w_lo4, union_ids)
                        b_sub, bytes_b = self._read_tile_filtered_mx(self._t_biases, union_ids)
                        if self.hi4_resident:
                            assert self._w_hi4_np is not None
                            w_hi4_sub_np = self._w_hi4_np[union_ids]
                            s_sub, bytes_s = self._resolve_resident_scales_with_bytes(
                                union_ids, use_tile_filter=True
                            )
                            lo4_bytes_read = bytes_w + bytes_b + bytes_s
                        else:
                            w_hi4_sub_np, bytes_whi = self._read_tile_filtered_np(self._t_w_hi4, union_ids)
                            s_sub, bytes_s = self._read_tile_filtered_mx(self._t_scales, union_ids)
                            lo4_bytes_read = bytes_w + bytes_b + bytes_whi + bytes_s
                    else:
                        w_lo4_sub_np = self._read_spans_np(self._t_w_lo4, spans_lo, int(union_ids.size))
                        b_sub = self._read_spans_mx(self._t_biases, spans_b, int(union_ids.size))
                        if self.hi4_resident:
                            assert self._w_hi4_np is not None
                            w_hi4_sub_np = self._w_hi4_np[union_ids]
                            s_sub, bytes_s = self._resolve_resident_scales_with_bytes(
                                union_ids, spans_b=spans_b, est_b_bytes=est_b_bytes
                            )
                            lo4_bytes_read = est_lo_bytes + est_b_bytes + bytes_s
                        else:
                            w_hi4_sub_np = self._read_spans_np(self._t_w_hi4, spans_lo, int(union_ids.size))
                            s_sub = self._read_spans_mx(self._t_scales, spans_b, int(union_ids.size))
                            lo4_bytes_read = est_aligned_bytes
                    w_q8_sub = mx.array(reweave_hi4_lo4_to_q8_np(w_hi4_sub_np, w_lo4_sub_np))
                    y_sub = self._qmm(x_use, w_q8_sub, s_sub, b_sub, bits=8, use_fp32=use_fp32)
                    y_sub_f32 = y_sub if use_fp32 else y_sub.astype(mx.float32)  # guard: allow-fp32
                    mx.eval(y_sub_f32)  # guard: allow-eval
                    top_ids_np, top_vals_np = self._select_topk_from_scores(
                        np.asarray(y_sub_f32, dtype=np.float32), self._to_orig_ids(union_ids), k_req
                    )

        if not sparse_ok or n_union_i == 0:
            # Fail-closed exact sequential scan (<= 1.03x vs full sequential lo4, bounded RAM).
            lo4_bytes_read = full_lo4_bytes
            if self.lo4_resident:
                assert (
                    self._w_hi4_np is not None
                    and self._w_lo4_np is not None
                    and self._scales_mx is not None
                    and self._biases_mx is not None
                )
                lo4_io_mode = "resident_full_failclosed"
                best_ids_list: list[np.ndarray] = []
                best_vals_list: list[np.ndarray] = []
                for start in range(0, self._table_rows, self.tile_rows):
                    end = min(self._table_rows, start + self.tile_rows)
                    tile_orig_ids: np.ndarray | None = None
                    if self._active_row_mask_np is not None:
                        act = self._active_row_mask_np[start:end]
                        if not bool(act.any()):
                            continue
                        act_loc = np.flatnonzero(act)
                        if act_loc.size < (end - start):
                            r_abs = start + act_loc
                            r_mx = mx.array(r_abs.astype(np.int32), dtype=mx.int32)
                            w_q8_t = mx.array(
                                reweave_hi4_lo4_to_q8_np(self._w_hi4_np[r_abs], self._w_lo4_np[r_abs])
                            )
                            s_tile = self._scales_mx[r_mx]
                            b_tile = self._biases_mx[r_mx]
                            assert self._inv_perm is not None
                            tile_orig_ids = self._inv_perm[r_abs]
                        else:
                            w_q8_t = mx.array(
                                reweave_hi4_lo4_to_q8_np(self._w_hi4_np[start:end], self._w_lo4_np[start:end])
                            )
                            s_tile = self._scales_mx[start:end]
                            b_tile = self._biases_mx[start:end]
                            assert self._inv_perm is not None
                            tile_orig_ids = self._inv_perm[start:end]
                    else:
                        w_q8_t = mx.array(
                            reweave_hi4_lo4_to_q8_np(self._w_hi4_np[start:end], self._w_lo4_np[start:end])
                        )
                        s_tile = self._scales_mx[start:end]
                        b_tile = self._biases_mx[start:end]
                        if self._inv_perm is not None:
                            tile_orig_ids = self._inv_perm[start:end]
                    y_t = self._qmm(
                        x_use,
                        w_q8_t,
                        s_tile,
                        b_tile,
                        bits=8,
                        use_fp32=use_fp32,
                    )
                    y_t_f32 = y_t if use_fp32 else y_t.astype(mx.float32)  # guard: allow-fp32
                    t_ids, t_vals = self._tile_topk_gpu(y_t_f32, start, k_req, row_ids=tile_orig_ids)
                    best_ids_list.append(t_ids)
                    best_vals_list.append(t_vals)
                cat_ids = np.concatenate(best_ids_list, axis=1)
                cat_vals = np.concatenate(best_vals_list, axis=1)
                top_ids_np = np.empty((bsz, k_req), dtype=np.int32)
                top_vals_np = np.empty((bsz, k_req), dtype=np.float32)
                for b in range(bsz):
                    sv = cat_vals[b]
                    nan_f = np.isnan(sv)
                    sv_sort = np.where(nan_f, -np.inf, sv)
                    order = np.lexsort((cat_ids[b], -sv_sort, nan_f))[:k_req]
                    top_ids_np[b] = cat_ids[b, order]
                    top_vals_np[b] = sv[order]
            else:
                top_ids_np, top_vals_np = self._sequential_lo4_delta_exact(
                    x_use,
                    x_gsum_f32,
                    x_norm,
                    k_req,
                    use_fp32=use_fp32,
                    y_hi_f32_full=y_hi_f32_full,
                    y_hi_tiles_f32=y_hi_tiles_f32,
                )

        self.last_stats = {
            "batch_size": bsz,
            "top_k": k_req,
            "vocab_size": vocab_sz,
            "n_union": n_union_i,
            "union_frac": round(n_union_i / float(vocab_sz), 6),
            "pruned_pct": round(100.0 * (1.0 - n_union_i / float(vocab_sz)), 3),
            "used_sparse_lo4": bool(sparse_ok and n_union_i > 0),
            "page_amp_fallback": page_amp_fallback,
            "lo4_io_mode": lo4_io_mode,
            "gate_us": round(gate_us, 3),
            "lo4_bytes_read": int(lo4_bytes_read),
            "lo4_bytes_full": int(full_lo4_bytes),
            "permuted": self._inv_perm is not None,
            "n_spans": int(n_spans),
            "inv_perm_bytes": int(self._inv_perm.nbytes) if self._inv_perm is not None else 0,
        }

        ids_mx = mx.array(top_ids_np, dtype=mx.int32)
        vals_mx = mx.array(top_vals_np, dtype=mx.float32)  # guard: allow-fp32
        if squeeze_1d:
            return ids_mx[0], vals_mx[0]
        return ids_mx, vals_mx

    def close(self) -> None:
        lock = getattr(self, "_io_lock", None)
        ctx = lock if lock is not None else nullcontext()
        with ctx:
            if getattr(self, "_closed", True):
                return
            self._closed = True
            io_pool = getattr(self, "_io_pool", None)
            self._io_pool = None
            self._io_pool_pid = None
        first_exc: BaseException | None = None
        try:
            if io_pool is not None:
                try:
                    io_pool.shutdown(wait=True)
                except BaseException as exc:
                    first_exc = exc
        finally:
            # Clear zero-copy NumPy UMA views before underlying MLX/Metal arrays.
            self._w_hi4_np = None
            self._w_lo4_np = None
            self._w_hi4_mx = None
            self._s_hi4_mx = None
            self._b_hi4_mx = None
            self._w_lo4_mx = None
            self._scales_mx = None
            self._biases_mx = None
            self._r_norm_f32_mx = None
            self._active_row_mask_np = None
            self._active_row_mask_mx = None
            self._inv_perm = None
            self.wired_bytes = 0
            files = getattr(self, "_files", None)
            if files is not None:
                try:
                    files.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> "BitWovenQ8ColdLMHead":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _read_runs_into_np(t: SafeTensorRange, runs: Sequence[np.ndarray]) -> np.ndarray:
    """Gather sorted contiguous row runs from a `SafeTensorRange` without holding persistent mmap views."""
    dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
    total = sum(int(len(r)) for r in runs)
    out = np.empty((total, *t.shape[1:]), dtype=dt)
    if total == 0:
        return out
    mm = t.file._map
    row_elems = int(math.prod(t.shape[1:]))
    row_bytes = t.row_bytes
    cursor = 0
    if mm is not None:
        for run in runs:
            cnt = int(len(run))
            if cnt == 0:
                continue
            r0 = int(run[0])
            view = np.frombuffer(
                mm,
                dtype=dt,
                count=cnt * row_elems,
                offset=t.offset + r0 * row_bytes,
            ).reshape((cnt, *t.shape[1:]))
            out[cursor : cursor + cnt] = view
            del view
            cursor += cnt
        return out
    raw_mv = memoryview(out)
    try:
        flat_mv = raw_mv.cast("B")
        try:
            byte_cursor = 0
            for run in runs:
                cnt = int(len(run))
                if cnt == 0:
                    continue
                nbytes = cnt * row_bytes
                sub_mv = flat_mv[byte_cursor : byte_cursor + nbytes]
                try:
                    t.file.read_into(
                        t.offset + int(run[0]) * row_bytes,
                        nbytes,
                        sub_mv,
                    )
                finally:
                    sub_mv.release()
                byte_cursor += nbytes
        finally:
            flat_mv.release()
    finally:
        raw_mv.release()
    return out


_AFFINE_FMA_CHUNK_ELEMS = 1 << 20


def _unpack_affine_u32_to_u8_np(w_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Unpack little-endian MLX `uint32` affine words (`bits in {2, 3, 4, 6, 8}`) into `uint8` levels."""
    w_le = np.ascontiguousarray(w_u32, dtype=np.dtype("<u4"))
    prefix = w_le.shape[:-1]
    packed_cols = int(w_le.shape[-1])
    if bits == 8:
        return w_le.view(np.uint8).reshape(*prefix, packed_cols * 4)
    if bits == 4:
        wb = w_le.view(np.uint8)
        q_u8 = np.empty((*prefix, packed_cols * 8), dtype=np.uint8)
        q_u8[..., 0::2] = wb & np.uint8(0x0F)
        q_u8[..., 1::2] = wb >> np.uint8(4)
        return q_u8
    if bits == 2:
        wb = w_le.view(np.uint8)
        q_u8 = np.empty((*prefix, packed_cols * 16), dtype=np.uint8)
        q_u8[..., 0::4] = wb & np.uint8(0x03)
        q_u8[..., 1::4] = (wb >> np.uint8(2)) & np.uint8(0x03)
        q_u8[..., 2::4] = (wb >> np.uint8(4)) & np.uint8(0x03)
        q_u8[..., 3::4] = wb >> np.uint8(6)
        return q_u8
    if bits == 6:
        if packed_cols % 3 != 0:
            raise ValueError(f"6-bit packed cols={packed_cols} must be divisible by 3")
        n_tri = (packed_cols // 3) * 4
        wb = w_le.view(np.uint8).reshape(*prefix, n_tri, 3)
        q_tmp = np.empty((*prefix, n_tri, 4), dtype=np.uint8)
        b0, b1, b2 = wb[..., 0], wb[..., 1], wb[..., 2]
        q_tmp[..., 0] = b0 & np.uint8(0x3F)
        q_tmp[..., 1] = (b0 >> np.uint8(6)) | ((b1 & np.uint8(0x0F)) << np.uint8(2))
        q_tmp[..., 2] = (b1 >> np.uint8(4)) | ((b2 & np.uint8(0x03)) << np.uint8(4))
        q_tmp[..., 3] = b2 >> np.uint8(2)
        return q_tmp.reshape(*prefix, (packed_cols // 3) * 16)
    if bits == 3:
        if packed_cols % 3 != 0:
            raise ValueError(f"3-bit packed cols={packed_cols} must be divisible by 3")
        n_tri = (packed_cols // 3) * 4
        wb = w_le.view(np.uint8).reshape(*prefix, n_tri, 3)
        q_tmp = np.empty((*prefix, n_tri, 8), dtype=np.uint8)
        b0, b1, b2 = wb[..., 0], wb[..., 1], wb[..., 2]
        q_tmp[..., 0] = b0 & np.uint8(0x07)
        q_tmp[..., 1] = (b0 >> np.uint8(3)) & np.uint8(0x07)
        q_tmp[..., 2] = (b0 >> np.uint8(6)) | ((b1 & np.uint8(0x01)) << np.uint8(2))
        q_tmp[..., 3] = (b1 >> np.uint8(1)) & np.uint8(0x07)
        q_tmp[..., 4] = (b1 >> np.uint8(4)) & np.uint8(0x07)
        q_tmp[..., 5] = (b1 >> np.uint8(7)) | ((b2 & np.uint8(0x03)) << np.uint8(1))
        q_tmp[..., 6] = (b2 >> np.uint8(2)) & np.uint8(0x07)
        q_tmp[..., 7] = b2 >> np.uint8(5)
        return q_tmp.reshape(*prefix, (packed_cols // 3) * 32)
    raise ValueError(f"Unsupported affine bits={bits}; expected 2, 3, 4, 6, or 8")


def _fp64_fma_round_to_odd(p_d: np.ndarray, b_d: np.ndarray) -> np.ndarray:
    """Knuth TwoSum + Boldo-Melquiond round-to-odd in FP64 for exact single-rounded FP32 FMA.

    Assumes `p_d = q * s` is exact in FP64 (provably true for every integer `0 <= q <= 255` and
    every finite binary32 scale `s`). Casting the returned FP64 array to `float32` eliminates
    FP64->FP32 double rounding and matches IEEE-754 `fmaf(q, s, b)` to 0 ULP.
    """
    s_sum = p_d + b_d
    v_sum = s_sum - p_d
    e_sum = (p_d - (s_sum - v_sum)) + (b_d - v_sum)
    u_sum = s_sum.view(np.dtype("<u8"))
    adj = (
        np.isfinite(s_sum)
        & np.isfinite(e_sum)
        & (e_sum != 0.0)
        & ((u_sum & np.uint64(1)) == np.uint64(0))
    )
    if np.any(adj):
        same_sign = (
            (u_sum ^ e_sum.view(np.dtype("<u8"))) & np.uint64(1 << 63)
        ) == np.uint64(0)
        u_sum[adj & same_sign] += np.uint64(1)
        u_sum[adj & ~same_sign] -= np.uint64(1)
    return s_sum


def _fp64_to_f32_canonical_nan(arr_f64: np.ndarray) -> np.ndarray:
    q_f = arr_f64.astype(np.dtype("<f4"))
    u_f = q_f.view(np.dtype("<u4"))
    is_nan_f = (u_f & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    if np.any(is_nan_f):
        np.copyto(u_f, np.uint32(0x7FC00000), where=is_nan_f)
    return q_f


def _prepare_affine_fma_out(
    out: np.ndarray | None,
    out_shape: tuple[int, ...],
    inputs: tuple[np.ndarray | None, ...],
) -> np.ndarray:
    """Validate optional `out` buffer and stage writes when non-contiguous, non-LE, or aliased."""
    if out is None:
        return np.empty(out_shape, dtype=np.dtype("<f4"))
    if not isinstance(out, np.ndarray):
        raise TypeError(f"out must be a numpy.ndarray, got {type(out).__name__}")
    if out.dtype != np.dtype(np.float32):
        raise ValueError(f"out dtype must be float32, got {out.dtype}")
    if out.shape != out_shape:
        raise ValueError(f"out shape {out.shape} does not match expected {out_shape}")
    if not out.flags.writeable:
        raise ValueError("out array is read-only")
    can_write_direct = (
        out.flags.c_contiguous
        and out.dtype.byteorder in ("=", "<")
        and not any(arr is not None and np.shares_memory(out, arr) for arr in inputs)
    )
    return out if can_write_direct else np.empty(out_shape, dtype=np.dtype("<f4"))


def dequantize_affine_fma_np(
    q_u32_or_vals: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray | None = None,
    *,
    bits: int | None = None,
    group_size: int = 64,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Bit-exact pure-NumPy single-rounded GPU-FMA (`fmaf(q, s, b)`) FP32 affine dequantizer.

    Accepts either:
      - Packed MLX `uint32` words (`bits in {2, 3, 4, 6, 8}`) with shape `(*prefix, packed_cols)`
        and `scales`/`biases` of shape `(*prefix, k_dim // group_size)`, OR
      - Unpacked integer quant levels (`bits=None`) with `scales`/`biases` in one of 4 shapes:
          1. grouped `(*prefix, n_groups)` for `q` of shape `(*prefix, n_groups, group_size)`,
          2. flat-grouped `(*prefix, n_groups)` for `q` of shape `(*prefix, n_groups * group_size)`,
          3. elementwise `q.shape` matching `q` directly, or
          4. per-row broadcast `(*prefix, 1)` for `q` of shape `(*prefix, row_elems)`.

    Uses exact FP64 multiplication followed by Knuth TwoSum + Boldo-Melquiond round-to-odd so
    both `BF16` and `F32` scales/biases achieve 0-ULP parity with IEEE-754 `libm.fmaf` and
    Metal GPU FMA, chunked in `<= 1M`-element slices to keep transient FP64 scratch bounded.
    """
    s_arr = np.asarray(scales, dtype=np.dtype("<f4"))
    b_arr = None if biases is None else np.asarray(biases, dtype=np.dtype("<f4"))
    if b_arr is not None and b_arr.shape != s_arr.shape:
        raise ValueError(f"scales shape {s_arr.shape} does not match biases shape {b_arr.shape}")

    if bits is not None:
        if bits not in (2, 3, 4, 6, 8):
            raise ValueError(f"Unsupported affine bits={bits}; expected 2, 3, 4, 6, or 8")
        if int(group_size) <= 0:
            raise ValueError(f"group_size must be positive, got {group_size!r}")
        w_u32 = np.ascontiguousarray(q_u32_or_vals, dtype=np.dtype("<u4"))
        if w_u32.ndim < 1:
            raise ValueError(f"Expected >=1D packed affine weight, got shape {w_u32.shape}")
        prefix = w_u32.shape[:-1]
        packed_cols = int(w_u32.shape[-1])
        if bits in (2, 4, 8):
            k_dim = packed_cols * (32 // bits)
        elif bits == 6:
            if packed_cols % 3 != 0:
                raise ValueError(f"6-bit packed cols={packed_cols} must be divisible by 3")
            k_dim = (packed_cols // 3) * 16
        else:
            if packed_cols % 3 != 0:
                raise ValueError(f"3-bit packed cols={packed_cols} must be divisible by 3")
            k_dim = (packed_cols // 3) * 32
        gs = int(group_size)
        if k_dim % gs != 0:
            raise ValueError(f"Unpacked dim {k_dim} is not divisible by group_size={gs}")
        n_groups = k_dim // gs
        exp_sb_shape = (*prefix, n_groups)
        if s_arr.shape != exp_sb_shape:
            raise ValueError(
                f"Incompatible affine scales shape {s_arr.shape}; expected {exp_sb_shape} "
                f"for weight={w_u32.shape}, bits={bits}, group_size={gs}"
            )
        out_shape = (*prefix, k_dim)
        n_rows = int(math.prod(prefix))
        row_elems = k_dim
        dst_full = _prepare_affine_fma_out(out, out_shape, (w_u32, s_arr, b_arr))
        if dst_full.size == 0:
            if out is not None and dst_full is not out:
                np.copyto(out, dst_full)
                return out
            return dst_full

        w_2d = w_u32.reshape(n_rows, packed_cols)
        s_2d = s_arr.reshape(n_rows, n_groups)
        b_2d = None if b_arr is None else b_arr.reshape(n_rows, n_groups)
        dst_2d = dst_full.reshape(n_rows, row_elems)
        chunk_rows = max(1, _AFFINE_FMA_CHUNK_ELEMS // max(1, row_elems))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(n_rows, r0 + chunk_rows)
                c_rows = r1 - r0
                q_u8 = _unpack_affine_u32_to_u8_np(w_2d[r0:r1], bits=bits).reshape(c_rows, n_groups, gs)
                q_d = q_u8.astype(np.dtype("<f8"))
                s_d = s_2d[r0:r1].astype(np.dtype("<f8"))[:, :, None]
                np.multiply(q_d, s_d, out=q_d)
                if b_2d is not None:
                    b_d = b_2d[r0:r1].astype(np.dtype("<f8"))[:, :, None]
                    q_d = _fp64_fma_round_to_odd(q_d, b_d)
                else:
                    np.add(q_d, 0.0, out=q_d)
                dst_2d[r0:r1] = _fp64_to_f32_canonical_nan(q_d).reshape(c_rows, row_elems)
        if out is not None and dst_full is not out:
            np.copyto(out, dst_full)
            return out
        return dst_full

    q_arr = np.asarray(q_u32_or_vals)
    out_shape = q_arr.shape
    if s_arr.ndim == q_arr.ndim - 1 and s_arr.shape == q_arr.shape[:-1]:
        n_groups = int(s_arr.shape[-1]) if s_arr.ndim >= 1 else 1
        gs = int(q_arr.shape[-1])
        prefix = s_arr.shape[:-1] if s_arr.ndim >= 1 else ()
        n_rows = int(math.prod(prefix))
    elif (
        s_arr.ndim == q_arr.ndim
        and q_arr.ndim >= 1
        and s_arr.shape[:-1] == q_arr.shape[:-1]
        and int(group_size) > 0
        and int(s_arr.shape[-1]) * int(group_size) == int(q_arr.shape[-1])
    ):
        n_groups = int(s_arr.shape[-1])
        gs = int(group_size)
        prefix = q_arr.shape[:-1]
        n_rows = int(math.prod(prefix))
    elif s_arr.shape == q_arr.shape:
        n_rows = int(q_arr.size)
        n_groups = 1
        gs = 1
    elif (
        s_arr.ndim == q_arr.ndim
        and q_arr.ndim >= 1
        and s_arr.shape[:-1] == q_arr.shape[:-1]
        and int(s_arr.shape[-1]) == 1
    ):
        n_groups = 1
        gs = int(q_arr.shape[-1])
        prefix = q_arr.shape[:-1]
        n_rows = int(math.prod(prefix))
    else:
        raise ValueError(
            f"Incompatible unpacked affine shapes: q={q_arr.shape}, scales={s_arr.shape}, group_size={group_size}"
        )

    dst_full = _prepare_affine_fma_out(out, out_shape, (q_arr, s_arr, b_arr))
    if dst_full.size == 0:
        if out is not None and dst_full is not out:
            np.copyto(out, dst_full)
            return out
        return dst_full

    row_elems = n_groups * gs
    q_3d = np.ascontiguousarray(q_arr).reshape(n_rows, n_groups, gs)
    s_2d = np.ascontiguousarray(s_arr).reshape(n_rows, n_groups)
    b_2d = None if b_arr is None else np.ascontiguousarray(b_arr).reshape(n_rows, n_groups)
    dst_2d = dst_full.reshape(n_rows, row_elems)
    chunk_rows = max(1, _AFFINE_FMA_CHUNK_ELEMS // max(1, row_elems))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(n_rows, r0 + chunk_rows)
            c_rows = r1 - r0
            q_d = q_3d[r0:r1].astype(np.dtype("<f8"))
            s_d = s_2d[r0:r1].astype(np.dtype("<f8"))[:, :, None]
            np.multiply(q_d, s_d, out=q_d)
            if b_2d is not None:
                b_d = b_2d[r0:r1].astype(np.dtype("<f8"))[:, :, None]
                q_d = _fp64_fma_round_to_odd(q_d, b_d)
            else:
                np.add(q_d, 0.0, out=q_d)
            dst_2d[r0:r1] = _fp64_to_f32_canonical_nan(q_d).reshape(c_rows, row_elems)
    if out is not None and dst_full is not out:
        np.copyto(out, dst_full)
        return out
    return dst_full


class MMapEmbeddingTable:
    """Zero-wired-VRAM disk-backed embedding table with bounded MRU-preserving LRU and coalesced span gather.

    Supports both dense (`BF16`/`F16`/`F32`) and MLX affine quantized (`q4`/`q6`/`q8` with `scales`/`biases`)
    safetensors embedding tables, decoding matching-dtype affine misses in pure NumPy with Metal GPU-FMA
    single-rounded parity (no synchronous `mx.eval` stall) while keeping `wired_bytes = 0` and Darwin
    `F_NOCACHE` enabled by default so 120B-scale vocabularies (`201088 x 2880`) never inflate Metal wired
    memory or page-cache UMA.
    """

    wired_bytes = 0
    _GAP_SPAN_MAX_BYTES = 4 << 20
    _DECODE_CHUNK_ELEMS = 1 << 20

    def __init__(
        self,
        path: str | Path,
        *,
        weight_key: str = "model.embed_tokens.weight",
        scales_key: str | None = None,
        biases_key: str | None = None,
        scales_path: str | Path | None = None,
        biases_path: str | Path | None = None,
        group_size: int | None = None,
        bits: int | None = None,
        hidden_size: int | None = None,
        nocache: bool = True,
        use_mmap: bool | None = None,
        cache_max_bytes: int = 8 * 1024 * 1024,
        out_dtype: Any = mx.bfloat16 if mx is not None else None,
    ) -> None:
        if mx is None:
            raise ImportError("MMapEmbeddingTable requires mlx (mlx.core is not installed)")
        if out_dtype not in (mx.bfloat16, mx.float16, mx.float32):
            raise ValueError(f"Unsupported MMapEmbeddingTable out_dtype={out_dtype!r}")
        if int(cache_max_bytes) < 0:
            raise ValueError(f"cache_max_bytes must be >= 0, got {cache_max_bytes!r}")

        self.path = Path(path)
        self.weight_key = str(weight_key)
        self.nocache = bool(nocache)
        self.use_mmap = (not self.nocache) if use_mmap is None else bool(use_mmap)
        self.out_dtype = out_dtype
        self._out_np_dtype = (
            np.dtype("<u2")
            if out_dtype == mx.bfloat16
            else (np.dtype("<f2") if out_dtype == mx.float16 else np.dtype("<f4"))
        )
        self._out_kind = (
            "BF16" if out_dtype == mx.bfloat16 else ("F16" if out_dtype == mx.float16 else "F32")
        )
        self._files = ExitStack()
        self._closed = False
        self._lru: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

        files: dict[Path, SafeTensorMMap] = {}
        try:
            p_w = self.path.resolve()
            wf = self._files.enter_context(SafeTensorMMap(p_w, use_mmap=self.use_mmap, nocache=self.nocache))
            files[p_w] = wf
            self._weight_range = wf.tensor(self.weight_key)
            if len(self._weight_range.shape) != 2:
                raise ValueError(
                    f"Embedding weight {self.weight_key!r} must be 2D, got shape {self._weight_range.shape}"
                )

            stem = self.weight_key[:-7] if self.weight_key.endswith(".weight") else self.weight_key
            eff_s_key = scales_key if scales_key is not None else f"{stem}.scales"
            eff_b_key = biases_key if biases_key is not None else f"{stem}.biases"

            self._scales_range: SafeTensorRange | None = None
            self._biases_range: SafeTensorRange | None = None

            s_file_p = Path(scales_path).resolve() if scales_path is not None else p_w
            if s_file_p not in files:
                files[s_file_p] = self._files.enter_context(
                    SafeTensorMMap(s_file_p, use_mmap=self.use_mmap, nocache=self.nocache)
                )
            if eff_s_key in files[s_file_p].tensors:
                self._scales_range = files[s_file_p].tensor(eff_s_key)

            b_file_p = Path(biases_path).resolve() if biases_path is not None else s_file_p
            if b_file_p not in files:
                files[b_file_p] = self._files.enter_context(
                    SafeTensorMMap(b_file_p, use_mmap=self.use_mmap, nocache=self.nocache)
                )
            if eff_b_key in files[b_file_p].tensors:
                self._biases_range = files[b_file_p].tensor(eff_b_key)

            self.vocab_size = int(self._weight_range.shape[0])
            if self._scales_range is not None:
                if self._weight_range.kind != "U32":
                    raise ValueError(
                        f"Quantized embedding weight must have dtype U32, got {self._weight_range.kind}"
                    )
                if self._biases_range is None:
                    raise ValueError(
                        f"Quantized affine embedding {self.weight_key!r} is missing biases tensor {eff_b_key!r}"
                    )
                if (
                    len(self._scales_range.shape) != 2
                    or self._scales_range.shape != self._biases_range.shape
                    or int(self._scales_range.shape[0]) != self.vocab_size
                ):
                    raise ValueError(
                        f"Incompatible quantized embedding shapes: weight={self._weight_range.shape}, "
                        f"scales={self._scales_range.shape}, biases={self._biases_range.shape}"
                    )
                w_cols = int(self._weight_range.shape[1])
                s_cols = int(self._scales_range.shape[1])
                if hidden_size is not None:
                    hidden = int(hidden_size)
                    if hidden <= 0:
                        raise ValueError(f"hidden_size must be positive, got {hidden}")
                    if hidden % s_cols != 0:
                        raise ValueError(
                            f"hidden_size={hidden} not divisible by scales_cols={s_cols}"
                        )
                    if (w_cols * 32) % hidden != 0:
                        raise ValueError(
                            f"weight_cols={w_cols} incompatible with hidden_size={hidden}"
                        )
                    gs_i = hidden // s_cols
                    b_i = (w_cols * 32) // hidden
                    if b_i not in (4, 6, 8):
                        raise ValueError(
                            f"Unsupported affine bits={b_i} for hidden_size={hidden}, weight={self._weight_range.shape}"
                        )
                    if bits is not None and int(bits) != b_i:
                        raise ValueError(
                            f"Conflicting bits={bits} vs inferred bits={b_i} for hidden_size={hidden}"
                        )
                    if group_size is not None and int(group_size) != gs_i:
                        raise ValueError(
                            f"Conflicting group_size={group_size} vs inferred group_size={gs_i} for hidden_size={hidden}"
                        )
                elif group_size is not None and bits is not None:
                    gs_i = int(group_size)
                    b_i = int(bits)
                    hidden = s_cols * gs_i
                    if b_i not in (4, 6, 8) or gs_i <= 0 or (hidden * b_i) != (w_cols * 32):
                        raise ValueError(
                            f"Incompatible explicit bits={b_i}, group_size={gs_i} for "
                            f"weight={self._weight_range.shape}, scales={self._scales_range.shape}"
                        )
                elif bits is not None:
                    b_i = int(bits)
                    if b_i not in (4, 6, 8) or (w_cols * 32) % b_i != 0:
                        raise ValueError(f"Unsupported quantized embedding bits={b_i}")
                    hidden = (w_cols * 32) // b_i
                    if hidden % s_cols != 0:
                        raise ValueError(f"hidden={hidden} not divisible by scales_cols={s_cols}")
                    gs_i = hidden // s_cols
                elif group_size is not None:
                    gs_i = int(group_size)
                    if gs_i <= 0:
                        raise ValueError(f"group_size must be positive, got {gs_i}")
                    hidden = s_cols * gs_i
                    if (w_cols * 32) % hidden != 0:
                        raise ValueError(f"Cannot infer bits for hidden={hidden}, weight_cols={w_cols}")
                    b_i = (w_cols * 32) // hidden
                    if b_i not in (4, 6, 8):
                        raise ValueError(f"Unsupported inferred affine bits={b_i}; expected 4, 6, or 8")
                else:
                    matches: list[tuple[int, int, int]] = []
                    for cand_gs in (32, 64, 128):
                        cand_h = s_cols * cand_gs
                        if (w_cols * 32) % cand_h == 0:
                            cand_b = (w_cols * 32) // cand_h
                            if cand_b in (4, 6, 8):
                                matches.append((cand_b, cand_gs, cand_h))
                    if not matches:
                        raise ValueError(
                            f"Cannot infer affine (bits, group_size) for weight={self._weight_range.shape}, "
                            f"scales={self._scales_range.shape}"
                        )
                    if len(matches) > 1:
                        raise ValueError(
                            f"Ambiguous quantized embedding spec for weight={self._weight_range.shape}, "
                            f"scales={self._scales_range.shape}: candidates={matches}; "
                            "pass explicit bits=, group_size=, or hidden_size=."
                        )
                    b_i, gs_i, hidden = matches[0]

                self.is_quantized = True
                self.bits = b_i
                self.group_size = gs_i
                self.hidden_size = hidden
            else:
                if self._weight_range.kind not in ("BF16", "F16", "F32"):
                    raise ValueError(
                        f"Unsupported dense embedding dtype {self._weight_range.kind}; expected BF16, F16, or F32"
                    )
                self.is_quantized = False
                self.bits = 16 if self._weight_range.kind in ("BF16", "F16") else 32
                self.group_size = 0
                self.hidden_size = int(self._weight_range.shape[1])

            self.cache_max_bytes = int(cache_max_bytes)
            self._row_cache_bytes = self.hidden_size * self._out_np_dtype.itemsize
            self._max_cache_rows = (
                self.cache_max_bytes // self._row_cache_bytes
                if self._row_cache_bytes > 0 and self.cache_max_bytes > 0
                else 0
            )
            self._mx_files = files
        except BaseException:
            self.close()
            raise

    @property
    def cache_bytes(self) -> int:
        return len(self._lru) * self._row_cache_bytes

    @property
    def cache_rows(self) -> int:
        return len(self._lru)

    def _np_to_mx_out(self, arr_np: np.ndarray, shape: tuple[int, ...]) -> mx.array:
        res = mx.array(arr_np)
        if self.out_dtype == mx.bfloat16:
            res = res.view(mx.bfloat16)
        return res.reshape(shape)

    def _mx_out_to_np(self, arr_mx: mx.array) -> np.ndarray:
        xc = mx.contiguous(arr_mx if arr_mx.dtype == self.out_dtype else arr_mx.astype(self.out_dtype))
        mx.eval(xc)  # guard: allow-eval
        return np.frombuffer(memoryview(xc), dtype=self._out_np_dtype).reshape(xc.shape).copy()

    @staticmethod
    def _bf16_u16_to_f32(raw: np.ndarray) -> np.ndarray:
        return (raw.astype(np.dtype("<u4")) << np.uint32(16)).view(np.dtype("<f4"))

    @staticmethod
    def _round_f32_to_bf16_inplace(a_f32: np.ndarray) -> np.ndarray:
        """Round writeable C-contiguous `<f4` array in place to MLX-canonical BF16-valued `<f4`."""
        u = a_f32.view(np.dtype("<u4"))
        is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        with np.errstate(over="ignore"):
            u += np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
        u &= np.uint32(0xFFFF0000)
        np.copyto(u, np.uint32(0x7FC00000), where=is_nan)
        return u

    @classmethod
    def _f32_to_bf16_u16(cls, a_f32: np.ndarray) -> np.ndarray:
        buf = np.array(a_f32, dtype=np.dtype("<f4"), copy=True, order="C")
        u = cls._round_f32_to_bf16_inplace(buf)
        u >>= np.uint32(16)
        return u.astype(np.dtype("<u2"))

    @classmethod
    def _cast_kind_to_out_np(cls, arr: np.ndarray, src_kind: str, out_kind: str) -> np.ndarray:
        if src_kind == out_kind:
            return arr
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if src_kind == "BF16":
                f32 = cls._bf16_u16_to_f32(arr)
                return f32 if out_kind == "F32" else f32.astype(np.dtype("<f2"))
            if src_kind == "F16":
                f32 = arr.astype(np.dtype("<f4"))
                return f32 if out_kind == "F32" else cls._f32_to_bf16_u16(f32)
            if src_kind == "F32":
                return arr.astype(np.dtype("<f2")) if out_kind == "F16" else cls._f32_to_bf16_u16(arr)
        raise ValueError(f"Unsupported embedding cast {src_kind!r} -> {out_kind!r}")

    @classmethod
    def _dequantize_affine_to_out_np(
        cls,
        w_np: np.ndarray,
        s_np: np.ndarray,
        b_np: np.ndarray,
        *,
        sb_kind: str,
        bits: int,
        group_size: int,
        hidden_size: int,
        out_kind: str,
        out_np_dtype: np.dtype[Any],
    ) -> np.ndarray:
        """Pure-NumPy MLX Metal GPU-FMA bit-exact affine dequantizer (`fma(s, q, b)` in `sb_kind`, then cast).

        MLX Metal's `affine_dequantize<T>` contracts `scale * d + bias` to a single-rounded hardware FMA in
        `sb_kind` (`bfloat` promoted to FP32 `fmaf` then rounded to BF16; `half` native FMA; `float` `fmaf`)
        before casting to `out_kind`. Evaluating `q * s + b` in FP64 (`53`-bit significand) is mathematically
        exact for every finite `(BF16, u8)` and `(F16, u8)` triple (preventing intermediate overflow and
        double-rounding on zero-mean `bias ~= -128 * scale` cancellation). For `F32`, applying Knuth `TwoSum`
        with round-to-odd (Boldo-Melquiond) in FP64 eliminates FP64->FP32 double rounding so `F32` is also
        provably 0-ULP identical to IEEE-754 `fmaf` across `4`/`6`/`8`-bit.
        """
        n_rows = int(w_np.shape[0])
        n_groups = int(s_np.shape[1])
        out = np.empty((n_rows, hidden_size), dtype=out_np_dtype)
        chunk_rows = max(1, cls._DECODE_CHUNK_ELEMS // max(1, hidden_size))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(n_rows, r0 + chunk_rows)
                c_rows = r1 - r0
                w_c = np.ascontiguousarray(w_np[r0:r1], dtype=np.dtype("<u4"))
                s_c = s_np[r0:r1]
                b_c = b_np[r0:r1]
                if bits in (4, 6, 8):
                    q_u8 = _unpack_affine_u32_to_u8_np(w_c, bits=bits).reshape(c_rows, n_groups, group_size)
                else:
                    raise ValueError(f"Unsupported affine bits={bits}")

                q_d = q_u8.astype(np.dtype("<f8"))
                if sb_kind == "BF16":
                    s_d = cls._bf16_u16_to_f32(s_c).astype(np.dtype("<f8"))
                    b_d = cls._bf16_u16_to_f32(b_c).astype(np.dtype("<f8"))
                else:
                    s_d = s_c.astype(np.dtype("<f8"))
                    b_d = b_c.astype(np.dtype("<f8"))
                np.multiply(q_d, s_d[:, :, None], out=q_d)
                if sb_kind == "F32":
                    q_d = _fp64_fma_round_to_odd(q_d, b_d[:, :, None])
                else:
                    np.add(q_d, b_d[:, :, None], out=q_d)

                if sb_kind == "BF16":
                    q_f = q_d.astype(np.dtype("<f4"))
                    u_res = cls._round_f32_to_bf16_inplace(q_f)
                    if out_kind == "BF16":
                        u_res >>= np.uint32(16)
                        out[r0:r1] = u_res.astype(np.dtype("<u2")).reshape(c_rows, hidden_size)
                    elif out_kind == "F32":
                        out[r0:r1] = q_f.reshape(c_rows, hidden_size)
                    else:
                        out[r0:r1] = q_f.astype(np.dtype("<f2")).reshape(c_rows, hidden_size)
                elif sb_kind == "F16":
                    q_h = q_d.astype(np.dtype("<f2"))
                    u_h = q_h.view(np.dtype("<u2"))
                    is_nan_h = (u_h & np.uint16(0x7FFF)) > np.uint16(0x7C00)
                    np.copyto(u_h, np.uint16(0x7E00), where=is_nan_h)
                    if out_kind == "F16":
                        out[r0:r1] = q_h.reshape(c_rows, hidden_size)
                    elif out_kind == "F32":
                        out[r0:r1] = q_h.astype(np.dtype("<f4")).reshape(c_rows, hidden_size)
                    else:
                        q_f = q_h.astype(np.dtype("<f4"))
                        u_res = cls._round_f32_to_bf16_inplace(q_f)
                        u_res >>= np.uint32(16)
                        out[r0:r1] = u_res.astype(np.dtype("<u2")).reshape(c_rows, hidden_size)
                else:
                    q_f = q_d.astype(np.dtype("<f4"))
                    u_f = q_f.view(np.dtype("<u4"))
                    is_nan_f = (u_f & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
                    np.copyto(u_f, np.uint32(0x7FC00000), where=is_nan_f)
                    if out_kind == "F32":
                        out[r0:r1] = q_f.reshape(c_rows, hidden_size)
                    elif out_kind == "F16":
                        out[r0:r1] = q_f.astype(np.dtype("<f2")).reshape(c_rows, hidden_size)
                    else:
                        u_res = cls._round_f32_to_bf16_inplace(q_f)
                        u_res >>= np.uint32(16)
                        out[r0:r1] = u_res.astype(np.dtype("<u2")).reshape(c_rows, hidden_size)
        return out

    @classmethod
    def _read_spans_into_np(
        cls,
        t: SafeTensorRange,
        spans: Sequence[tuple[int, int, np.ndarray]],
        total_rows: int,
    ) -> np.ndarray:
        """Gather coalesced sorted row spans from `t` with bounded transient gap-fill scratch."""
        dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
        row_shape = t.shape[1:]
        out = np.empty((total_rows, *row_shape), dtype=dt)
        row_bytes = t.row_bytes
        if total_rows == 0 or row_bytes == 0:
            return out

        mm = t.file._map
        row_elems = int(math.prod(row_shape))
        if mm is not None:
            cursor = 0
            for s0, s1, rel in spans:
                cnt = int(rel.size)
                if cnt == 0:
                    continue
                span_rows = s1 - s0
                view = np.frombuffer(
                    mm,
                    dtype=dt,
                    count=span_rows * row_elems,
                    offset=t.offset + s0 * row_bytes,
                ).reshape((span_rows, *row_shape))
                out[cursor : cursor + cnt] = view if span_rows == cnt else view[rel]
                del view
                cursor += cnt
            return out

        chunk_rows = max(1, cls._GAP_SPAN_MAX_BYTES // row_bytes)
        max_gap_rows = 0
        for s0, s1, rel in spans:
            span_rows = s1 - s0
            if span_rows > int(rel.size) and span_rows > max_gap_rows:
                max_gap_rows = span_rows
        scratch_cap = min(max_gap_rows, chunk_rows)
        scratch: np.ndarray | None = None

        raw_mv = memoryview(out)
        try:
            flat_mv = raw_mv.cast("B")
            try:
                cursor = 0
                byte_cursor = 0
                for s0, s1, rel in spans:
                    n_rel = int(rel.size)
                    if n_rel == 0:
                        continue
                    span_rows = s1 - s0
                    if span_rows == n_rel:
                        nbytes = span_rows * row_bytes
                        sub_mv = flat_mv[byte_cursor : byte_cursor + nbytes]
                        try:
                            t.file.read_into(
                                t.offset + s0 * row_bytes,
                                nbytes,
                                sub_mv,
                            )
                        finally:
                            sub_mv.release()
                        cursor += n_rel
                        byte_cursor += nbytes
                        continue
                    if span_rows <= chunk_rows:
                        if scratch is None:
                            scratch = np.empty((scratch_cap, *row_shape), dtype=dt)
                        buf = scratch[:span_rows]
                        buf_raw_mv = memoryview(buf)
                        try:
                            buf_mv = buf_raw_mv.cast("B")
                            try:
                                t.file.read_into(t.offset + s0 * row_bytes, span_rows * row_bytes, buf_mv)
                            finally:
                                buf_mv.release()
                        finally:
                            buf_raw_mv.release()
                        out[cursor : cursor + n_rel] = buf[rel]
                        cursor += n_rel
                        byte_cursor += n_rel * row_bytes
                        continue
                    rel_idx = 0
                    while rel_idx < n_rel:
                        r_start = int(rel[rel_idx])
                        rel_end = int(np.searchsorted(rel, r_start + chunk_rows, side="left"))
                        sub_rel = rel[rel_idx:rel_end]
                        sub_s0 = s0 + r_start
                        sub_s1 = s0 + int(sub_rel[-1]) + 1
                        sub_rows = sub_s1 - sub_s0
                        sub_cnt = rel_end - rel_idx
                        sub_nbytes = sub_cnt * row_bytes
                        if sub_rows == sub_cnt:
                            sub_mv = flat_mv[byte_cursor : byte_cursor + sub_nbytes]
                            try:
                                t.file.read_into(
                                    t.offset + sub_s0 * row_bytes,
                                    sub_nbytes,
                                    sub_mv,
                                )
                            finally:
                                sub_mv.release()
                        else:
                            if scratch is None:
                                scratch = np.empty((scratch_cap, *row_shape), dtype=dt)
                            buf = scratch[:sub_rows]
                            buf_raw_mv = memoryview(buf)
                            try:
                                buf_mv = buf_raw_mv.cast("B")
                                try:
                                    t.file.read_into(
                                        t.offset + sub_s0 * row_bytes, sub_rows * row_bytes, buf_mv
                                    )
                                finally:
                                    buf_mv.release()
                            finally:
                                buf_raw_mv.release()
                            out[cursor : cursor + sub_cnt] = buf[sub_rel - r_start]
                        cursor += sub_cnt
                        byte_cursor += sub_nbytes
                        rel_idx = rel_end
            finally:
                flat_mv.release()
        finally:
            raw_mv.release()
        return out

    def _decode_sorted_ids_to_out_np(self, sorted_ids: np.ndarray) -> np.ndarray:
        n_rows = int(sorted_ids.size)
        if n_rows == 0:
            return np.empty((0, self.hidden_size), dtype=self._out_np_dtype)
        spans_w, _, _ = _coalesce_row_spans(sorted_ids, row_bytes=self._weight_range.row_bytes)
        w_np = self._read_spans_into_np(self._weight_range, spans_w, n_rows)
        if not self.is_quantized:
            kind = self._weight_range.kind
            if kind == self._out_kind:
                return w_np
            chunk_rows = max(1, self._DECODE_CHUNK_ELEMS // max(1, self.hidden_size))
            if n_rows <= chunk_rows:
                return self._cast_kind_to_out_np(w_np, kind, self._out_kind)
            out = np.empty((n_rows, self.hidden_size), dtype=self._out_np_dtype)
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(n_rows, r0 + chunk_rows)
                out[r0:r1] = self._cast_kind_to_out_np(w_np[r0:r1], kind, self._out_kind)
            return out

        assert self._scales_range is not None and self._biases_range is not None
        spans_s, _, _ = _coalesce_row_spans(sorted_ids, row_bytes=self._scales_range.row_bytes)
        spans_b = (
            spans_s
            if self._biases_range.row_bytes == self._scales_range.row_bytes
            else _coalesce_row_spans(sorted_ids, row_bytes=self._biases_range.row_bytes)[0]
        )
        s_np = self._read_spans_into_np(self._scales_range, spans_s, n_rows)
        b_np = self._read_spans_into_np(self._biases_range, spans_b, n_rows)
        s_kind = self._scales_range.kind
        b_kind = self._biases_range.kind
        if s_kind == b_kind and s_kind in ("BF16", "F16", "F32") and self.bits in (4, 6, 8):
            return self._dequantize_affine_to_out_np(
                w_np,
                s_np,
                b_np,
                sb_kind=s_kind,
                bits=self.bits,
                group_size=self.group_size,
                hidden_size=self.hidden_size,
                out_kind=self._out_kind,
                out_np_dtype=self._out_np_dtype,
            )
        w_mx = mx.array(w_np)
        s_mx = mx.array(s_np).view(mx.bfloat16) if s_kind == "BF16" else mx.array(s_np)
        b_mx = mx.array(b_np).view(mx.bfloat16) if b_kind == "BF16" else mx.array(b_np)
        dq = mx.dequantize(
            w_mx,
            s_mx,
            b_mx,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            dtype=self.out_dtype,
        )
        return self._mx_out_to_np(dq)

    def _lru_put(self, tid: int, row_np: np.ndarray) -> None:
        if self._max_cache_rows <= 0:
            return
        if tid in self._lru:
            self._lru.move_to_end(tid)
            return
        while len(self._lru) >= self._max_cache_rows:
            self._lru.popitem(last=False)
        self._lru[tid] = row_np

    def lookup(
        self,
        tokens: mx.array | np.ndarray | Sequence[int] | int,
        *,
        host_token_ids: np.ndarray | Sequence[int] | int | None = None,
    ) -> mx.array:
        """Gather embeddings for arbitrary leading shape `(...) -> (*shape, hidden_size)`.

        When `host_token_ids` is supplied alongside an `mx.array` `tokens`, reads IDs from host
        memory without forcing device-to-host synchronization on `tokens`, preserving `tokens.shape`.
        """
        if self._closed:
            raise ValueError("MMapEmbeddingTable is closed")
        lead_shape: tuple[int, ...]
        if host_token_ids is not None:
            if isinstance(host_token_ids, mx.array):
                raise TypeError("host_token_ids must be a host array/sequence/int, not mx.array")
            if isinstance(host_token_ids, (bool, np.bool_)):
                raise TypeError("host_token_ids cannot be bool")
            if isinstance(host_token_ids, (str, bytes, bytearray)):
                raise TypeError(
                    f"Unsupported host_token_ids type {type(host_token_ids).__name__}"
                )
            if isinstance(host_token_ids, (int, np.integer)):
                host_shape: tuple[int, ...] = ()
                ids_flat = np.array([int(host_token_ids)], dtype=np.int64)
            else:
                raw_host = np.asarray(host_token_ids)
                if raw_host.dtype == np.bool_ or (
                    raw_host.size > 0 and not np.issubdtype(raw_host.dtype, np.integer)
                ):
                    raise TypeError(
                        f"host_token_ids must have integer dtype, got {raw_host.dtype}"
                    )
                host_arr = raw_host.astype(np.int64, copy=False)
                host_shape = tuple(int(d) for d in host_arr.shape)
                ids_flat = host_arr.reshape(-1)
            if isinstance(tokens, (mx.array, np.ndarray)):
                lead_shape = tuple(int(d) for d in tokens.shape)
            elif isinstance(tokens, (bool, np.bool_)):
                raise TypeError("tokens cannot be bool")
            elif isinstance(tokens, (int, np.integer)):
                lead_shape = ()
            elif isinstance(tokens, Sequence) and not isinstance(tokens, (str, bytes, bytearray)):
                lead_shape = tuple(int(d) for d in np.asarray(tokens).shape)
            else:
                raise TypeError(f"Unsupported tokens type {type(tokens).__name__}")
            if int(ids_flat.size) != math.prod(lead_shape) or (
                host_shape != lead_shape and len(host_shape) > 1
            ):
                raise ValueError(
                    f"host_token_ids shape {host_shape} does not match tokens shape {lead_shape}"
                )
        elif isinstance(tokens, (int, np.integer)):
            lead_shape = ()
            ids_flat = np.array([int(tokens)], dtype=np.int64)
        elif isinstance(tokens, mx.array):
            lead_shape = tuple(int(d) for d in tokens.shape)
            ids_flat = np.asarray(tokens, dtype=np.int64).reshape(-1)
        else:
            arr = np.asarray(tokens, dtype=np.int64)
            lead_shape = tuple(int(d) for d in arr.shape)
            ids_flat = arr.reshape(-1)

        out_shape = (*lead_shape, self.hidden_size)
        n_tok = int(ids_flat.size)
        if n_tok == 0:
            return mx.zeros(out_shape, dtype=self.out_dtype)

        # Ultra-fast B=1 single-token decode hot path (< 0.1 ms on LRU hit)
        if n_tok == 1:
            tid = int(ids_flat[0])
            if tid < 0 or tid >= self.vocab_size:
                raise IndexError(f"Token ID {tid} outside embedding vocab [0, {self.vocab_size})")
            cached = self._lru.get(tid)
            if cached is not None:
                self._lru.move_to_end(tid)
                self.cache_hits += 1
                return self._np_to_mx_out(cached, out_shape)
            decoded = self._decode_sorted_ids_to_out_np(ids_flat)[0]
            self.cache_misses += 1
            self._lru_put(tid, decoded)
            return self._np_to_mx_out(decoded, out_shape)

        # Reverse `np.unique` gives `first_rev` = distance from end of batch (0 == MRU).
        uniq_ids, first_rev, inverse_rev = np.unique(
            ids_flat[::-1], return_index=True, return_inverse=True
        )
        inverse = inverse_rev[::-1]
        if int(uniq_ids[0]) < 0 or int(uniq_ids[-1]) >= self.vocab_size:
            raise IndexError(
                f"Token ID outside embedding vocab [0, {self.vocab_size}): "
                f"min={int(uniq_ids[0])}, max={int(uniq_ids[-1])}"
            )

        n_uniq = int(uniq_ids.size)
        out_uniq = np.empty((n_uniq, self.hidden_size), dtype=self._out_np_dtype)
        uniq_list = uniq_ids.tolist()

        if not self._lru:
            miss_pos = np.arange(n_uniq, dtype=np.int64)
            miss_ids = uniq_ids
            n_hits = 0
            n_misses = n_uniq
        else:
            lru = self._lru
            miss_pos_list: list[int] = []
            n_hits = 0
            for idx_u, raw_tid in enumerate(uniq_list):
                row = lru.get(raw_tid)
                if row is not None:
                    out_uniq[idx_u] = row
                    n_hits += 1
                else:
                    miss_pos_list.append(idx_u)
            n_misses = len(miss_pos_list)
            miss_pos = np.asarray(miss_pos_list, dtype=np.int64)
            miss_ids = uniq_ids[miss_pos] if miss_pos.size > 0 else np.empty(0, dtype=np.int64)

        if miss_ids.size > 0:
            decoded_miss = self._decode_sorted_ids_to_out_np(miss_ids)
            out_uniq[miss_pos] = decoded_miss

        self.cache_hits += n_hits
        self.cache_misses += n_misses

        cap = self._max_cache_rows
        if cap > 0:
            lru = self._lru
            if n_uniq >= cap:
                if n_uniq > cap:
                    part = np.argpartition(first_rev, cap - 1)[:cap]
                    keep_mru = part[np.argsort(first_rev[part])]
                else:
                    keep_mru = np.argsort(first_rev)
                keep_lru_to_mru = keep_mru[::-1].tolist()
                if lru:
                    reused: dict[int, np.ndarray] = {}
                    for idx_u in keep_lru_to_mru:
                        tid_i = uniq_list[idx_u]
                        prev_row = lru.get(tid_i)
                        if prev_row is not None:
                            reused[tid_i] = prev_row
                    lru.clear()
                    for idx_u in keep_lru_to_mru:
                        tid_i = uniq_list[idx_u]
                        prev_row = reused.get(tid_i)
                        lru[tid_i] = prev_row if prev_row is not None else out_uniq[idx_u].copy()
                else:
                    for idx_u in keep_lru_to_mru:
                        lru[uniq_list[idx_u]] = out_uniq[idx_u].copy()
            else:
                order_lru_to_mru = np.argsort(first_rev)[::-1].tolist()
                for idx_u in order_lru_to_mru:
                    tid_i = uniq_list[idx_u]
                    if tid_i in lru:
                        lru.move_to_end(tid_i)
                    else:
                        self._lru_put(tid_i, out_uniq[idx_u].copy())

        gathered = (
            out_uniq
            if n_uniq == n_tok and np.array_equal(uniq_ids, ids_flat)
            else out_uniq[inverse]
        )
        return self._np_to_mx_out(gathered, out_shape)

    def __call__(
        self,
        tokens: mx.array | np.ndarray | Sequence[int] | int,
        *,
        host_token_ids: np.ndarray | Sequence[int] | int | None = None,
    ) -> mx.array:
        return self.lookup(tokens, host_token_ids=host_token_ids)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lru.clear()
            self._files.close()

    def __enter__(self) -> "MMapEmbeddingTable":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _barron_lse_entropy_1d(
    f: mx.array,
    *,
    best_idx: mx.array | None = None,
    best: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute collapse-free argmax-excluded `(best_f, lse, entropy)` for 1D FP32 logits `f`."""
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-mx.inf, dtype=mx.float32)  # guard: allow-fp32
    pos_inf = mx.array(mx.inf, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32

    n = int(f.size)
    if n == 0:
        return neg_inf, neg_inf, zero_f
    best_i32 = mx.argmax(f).astype(mx.int32) if best_idx is None else best_idx.astype(mx.int32)
    best_f = mx.max(f) if best is None else best.astype(mx.float32)  # guard: allow-fp32
    has_nan = mx.any(mx.isnan(f))
    has_pos_inf = mx.any(f == pos_inf)
    best_fin = mx.isfinite(best_f)

    is_best = mx.arange(n, dtype=mx.int32) == best_i32
    other_fin = (~is_best) & mx.isfinite(f)
    has_other = mx.any(other_fin)
    other_vals = mx.where(other_fin, f, neg_inf)
    om = mx.where(has_other, mx.max(other_vals), zero_f)
    exp_rel = mx.where(other_fin, mx.exp(mx.where(other_fin, f - om, zero_f)), zero_f)
    os_sum = mx.sum(exp_rel)
    use_other = best_fin & has_other
    exp_om = mx.where(use_other, mx.exp(mx.where(use_other, om - best_f, zero_f)), zero_f)
    s_other = os_sum * exp_om
    nll_top1 = mx.log1p(s_other)

    lse_fin = mx.where(best_fin, best_f + nll_top1, neg_inf)
    lse = mx.where(has_nan, nan_f, mx.where(has_pos_inf, pos_inf, lse_fin))

    shift_other = mx.where(other_fin & best_fin, f - best_f, zero_f)
    active_shift = (exp_rel > zero_f) & (exp_om > zero_f) & mx.isfinite(shift_other)
    weighted_shift = mx.where(active_shift, exp_rel * shift_other, zero_f)
    inv_z = one_f / (one_f + s_other)
    ent_fin = nll_top1 - (exp_om * inv_z) * mx.sum(weighted_shift)
    entropy = mx.where(
        has_nan | has_pos_inf,
        nan_f,
        mx.where(best_fin, ent_fin, zero_f),
    )
    return best_f, lse, entropy


def logit_tile_stats(y: mx.array, start: int, telemetry: bool, valid_mask: mx.array | None):
    """Compute exact per-tile argmax/max and optional `(best, second, lse, entropy, valid_lse)` summary."""
    best_idx = mx.argmax(y)
    best = mx.max(y)
    best_idx_i32 = best_idx.astype(mx.int32)
    win = mx.where(mx.any(mx.isnan(y)), -1, best_idx_i32 + start)
    if not telemetry:
        return win, best.reshape(1)
    f = y.astype(mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-mx.inf, dtype=mx.float32)  # guard: allow-fp32
    if int(y.size) <= 1:
        second = neg_inf
    else:
        second = mx.max(mx.where(mx.arange(y.size, dtype=mx.int32) == best_idx_i32, neg_inf, f))
    best_f, lse, entropy = _barron_lse_entropy_1d(f, best_idx=best_idx_i32, best=best)
    if valid_mask is None:
        valid = lse
    else:
        _, valid, _ = _barron_lse_entropy_1d(mx.where(valid_mask, f, neg_inf))
    return win, mx.stack((best_f, second, lse, entropy, valid))


__all__ = [
    "BITWOVEN_DEFAULT_PAGE_AMP_MAX_FRAC",
    "BITWOVEN_DEFAULT_UNION_GATE_MAX_FRAC",
    "BITWOVEN_FP32_DOT_MARGIN",
    "BitWovenQ8ColdLMHead",
    "ColdLMHead",
    "HeadRows",
    "MMapEmbeddingTable",
    "SAFETENSORS_DTYPES",
    "SafeTensorMMap",
    "SafeTensorRange",
    "UMA_CANDIDATE_MAX_K",
    "UmaCandidateHeadView",
    "ceil_f16_norms",
    "compute_perm_surv",
    "dequantize_affine_fma_np",
    "logit_tile_stats",
    "pack_q8_g64_to_hi4_lo4",
    "restore_fp8",
    "reweave_hi4_lo4_to_q8_mx",
    "reweave_hi4_lo4_to_q8_np",
    "save_q8_g64_bitwoven_safetensors",
    "score_candidate_rows_1d",
    "should_use_sparse_lo4",
]
