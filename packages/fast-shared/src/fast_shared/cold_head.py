"""Shared zero-VRAM mmap safetensors reader, aligned `HeadRows`, and disk-backed `ColdLMHead`"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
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
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .exact_linear_kernels import (
    multi_row_gemv_exact_bf16,
    multi_row_qmv_exact_bf16,
)

SAFETENSORS_DTYPES: dict[str, str] = {
    "U32": "<u4",
    "I32": "<i4",
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "I8": "i1",
    "U8": "u1",
    "F8_E4M3": "u1",
}
_SAFETENSORS_MX_DTYPES: dict[str, mx.Dtype] = {
    "U32": mx.uint32,
    "I32": mx.int32,
    "BF16": mx.uint16,
    "F16": mx.float16,
    "F32": mx.float32,  # guard: allow-fp32
    "I8": mx.int8,
    "U8": mx.uint8,
    "F8_E4M3": mx.uint8,
}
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
    got = 0
    while got < size:
        n = int(_DARWIN_LIBC_PREAD(fd, ctypes.c_void_p(addr + got), size - got, offset + got))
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
    if size == 0:
        return b""
    data = os.pread(fd, size, offset)
    if len(data) == size:
        return data
    if not data:
        raise OSError("short safetensors read")
    chunks = [data]
    got = len(data)
    while got < size:
        chunk = os.pread(fd, size - got, offset + got)
        if not chunk:
            raise OSError("short safetensors read")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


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
    if size == 0:
        return
    mask = align - 1
    aligned_off = offset & ~mask
    end = offset + size
    aligned_end = min(file_size, (end + mask) & ~mask)
    aligned_len = aligned_end - aligned_off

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
                    dst_mv[written : written + n_copy] = scratch_mv[c_start:c_end]
                    written += n_copy
                pos += take
        finally:
            scratch_mv.release()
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
            dst_mv[written : written + n_copy] = memoryview(raw)[c_start:c_end]
            written += n_copy
        pos += take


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
    _pread_aligned_into(
        fd,
        offset,
        size,
        file_size,
        memoryview(out),
        align=align,
        max_chunk=max_chunk,
    )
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
    """Zero-byte-copy UMA pointer view for `O(K)` small-`K` (`<= 64`) candidate logit scoring."""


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
    """Score `O(K)` candidate logits using zero-copy UMA (`K <= max_uma_k`) with exact MLX row-slice fallback."""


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
        if row < 0 or count < 0 or row + count > (self.shape[0] if self.shape else 1):
            raise ValueError("row range outside safetensors tensor")
        return self.file.read(self.offset + row * self.row_bytes, count * self.row_bytes)

    def read_row_into(self, row: int, dst: np.ndarray) -> None:
        if row < 0 or row >= (self.shape[0] if self.shape else 1):
            raise ValueError("row index outside safetensors tensor")
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        row_shape = self.shape[1:]
        if dst.dtype != dt or dst.shape != row_shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {row_shape}/{dt}"
            )
        byte_off = self.offset + row * self.row_bytes
        mm = self.file._map
        if mm is not None:
            view = np.frombuffer(
                mm, dtype=dt, count=math.prod(row_shape), offset=byte_off
            ).reshape(row_shape)
            np.copyto(dst, view)
            del view
            return
        if dst.flags.c_contiguous and dst.flags.writeable:
            self.file.read_into(byte_off, self.row_bytes, memoryview(dst).cast("B"))
            return
        raw = self.file.read(byte_off, self.row_bytes)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(row_shape))

    def read_all_into(self, dst: np.ndarray) -> None:
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        if dst.dtype != dt or dst.shape != self.shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {self.shape}/{dt}"
            )
        n_elem = math.prod(self.shape)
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
            self.file.read_into(self.offset, nbytes, memoryview(dst).cast("B"))
            return
        raw = self.file.read(self.offset, nbytes)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(self.shape))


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
                # Avoid combining F_RDADVISE and F_NOCACHE on Darwin.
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
        assert self._fd is not None
        return self.identity == self._identity(os.fstat(self._fd))

    def read(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("safetensors byte range outside file")
        if size == 0:
            return b""
        if self._map is not None:
            return self._map[offset : offset + size]
        assert self._fd is not None
        if self.nocache or self._nocache_requested:
            return _pread_aligned(self._fd, offset, size, self.size)
        return _pread_exact(self._fd, size, offset)

    def read_into(self, offset: int, size: int, dst_mv: memoryview) -> None:
        """Read `size` bytes at `offset` directly into writable byte `memoryview` `dst_mv`."""
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("safetensors byte range outside file")
        if len(dst_mv) != size:
            raise ValueError(f"destination byte length {len(dst_mv)} != {size}")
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
        assert self._fd is not None
        if self.nocache or self._nocache_requested:
            _pread_aligned_into(self._fd, offset, size, self.size, dst_mv)
            return
        dst_mv[:] = _pread_exact(self._fd, size, offset)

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
            assert self._fd is not None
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
        if mm is not None:
            mm.close()
            self._map = None
        fd = getattr(self, "_fd", None)
        if fd is not None:
            os.close(fd)
            self._fd = None

    def __enter__(self) -> "SafeTensorMMap":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class HeadRows(nn.Module):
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
        fields = {}
        count = sum(len(run) for run in runs)
        for name, t in self._tensors.items():
            if name != "weight_scale_inv":
                dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
                buf = np.empty((count, *t.shape[1:]), dtype=dt)
                if count > 0:
                    mm = t.file._map
                    row_bytes = t.row_bytes
                    cursor = 0
                    if mm is not None:
                        row_elems = int(math.prod(t.shape[1:]))
                        for run in runs:
                            cnt = len(run)
                            if cnt == 0:
                                continue
                            view = np.frombuffer(
                                mm,
                                dtype=dt,
                                count=cnt * row_elems,
                                offset=t.offset + int(run[0]) * row_bytes,
                            ).reshape((cnt, *t.shape[1:]))
                            buf[cursor : cursor + cnt] = view
                            del view
                            cursor += cnt
                    else:
                        flat_mv = memoryview(buf).cast("B")
                        byte_cursor = 0
                        for run in runs:
                            cnt = len(run)
                            if cnt == 0:
                                continue
                            nbytes = cnt * row_bytes
                            t.file.read_into(
                                t.offset + int(run[0]) * row_bytes,
                                nbytes,
                                flat_mv[byte_cursor : byte_cursor + nbytes],
                            )
                            byte_cursor += nbytes
                arr = mx.array(buf)
                fields[name] = arr.view(mx.bfloat16) if t.kind == "BF16" else arr
        return fields

    def _restore(self, fields, ordered):
        if self.fp8_block_size is not None:
            scale = self._tensors["weight_scale_inv"]
            values = _mlx_tensor(
                scale.read(count=scale.shape[0]), scale.kind, scale.shape
            )
            fields["weight"] = restore_fp8(
                fields["weight"], values, self.fp8_block_size, ordered
            )
        return HeadRows(**fields, spec=self.spec)

    def rows(self, indices) -> HeadRows:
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
        x = hidden.reshape(-1)
        tiles = []
        for start in range(0, self.size, _TILE_ROWS):
            y = self.rows(slice(start, start + _TILE_ROWS)).exact_row(x)
            mx.eval(y)  # guard: allow-eval
            tiles.append(y)
        return mx.concatenate(tiles)

    def close(self) -> None:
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


_SPARSE_READ_GAP_BYTES = 32768  # 32 KiB (2 APFS pages) gap merge without over-merging sparse hits


def _coalesce_row_spans(
    sorted_ids: np.ndarray,
    *,
    row_bytes: int,
    gap_bytes: int = _SPARSE_READ_GAP_BYTES,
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
    est_cost_bytes = est_aligned_bytes + max(0, len(spans) - 1) * 65536
    return spans, est_aligned_bytes, est_cost_bytes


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
    flat_mv = memoryview(out).cast("B")
    byte_cursor = 0
    for run in runs:
        cnt = int(len(run))
        if cnt == 0:
            continue
        nbytes = cnt * row_bytes
        t.file.read_into(
            t.offset + int(run[0]) * row_bytes,
            nbytes,
            flat_mv[byte_cursor : byte_cursor + nbytes],
        )
        byte_cursor += nbytes
    return out


class MMapEmbeddingTable:
    """Zero-wired-VRAM disk-backed embedding table with bounded MRU-preserving LRU and coalesced span gather.

    Supports both dense (`BF16`/`F16`/`F32`) and MLX affine quantized (`q4`/`q8` with `scales`/`biases`)
    safetensors embedding tables, decoding matching-dtype affine misses in pure NumPy (no synchronous
    `mx.eval` stall) while keeping `wired_bytes = 0` and Darwin `F_NOCACHE` enabled by default so
    120B-scale vocabularies (`201088 x 2880`) never inflate Metal wired memory or page-cache UMA.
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
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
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
                    if b_i not in (4, 8):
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
                    if b_i not in (4, 8) or gs_i <= 0 or (hidden * b_i) != (w_cols * 32):
                        raise ValueError(
                            f"Incompatible explicit bits={b_i}, group_size={gs_i} for "
                            f"weight={self._weight_range.shape}, scales={self._scales_range.shape}"
                        )
                elif bits is not None:
                    b_i = int(bits)
                    if b_i not in (4, 8) or (w_cols * 32) % b_i != 0:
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
                    if b_i not in (4, 8):
                        raise ValueError(f"Unsupported inferred affine bits={b_i}; expected 4 or 8")
                else:
                    matches: list[tuple[int, int, int]] = []
                    for cand_gs in (32, 64, 128):
                        cand_h = s_cols * cand_gs
                        if (w_cols * 32) % cand_h == 0:
                            cand_b = (w_cols * 32) // cand_h
                            if cand_b in (4, 8):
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
        """Pure-NumPy MLX-exact affine dequantizer (`b + q * s` rounded in `sb_kind`, then cast)."""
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
                if bits == 8:
                    q_u8 = w_c.view(np.uint8).reshape(c_rows, n_groups, group_size)
                else:
                    wb = w_c.view(np.uint8)
                    q_flat = np.empty((c_rows, hidden_size), dtype=np.uint8)
                    q_flat[:, 0::2] = wb & np.uint8(0x0F)
                    q_flat[:, 1::2] = wb >> np.uint8(4)
                    q_u8 = q_flat.reshape(c_rows, n_groups, group_size)

                if sb_kind == "BF16":
                    q_f = q_u8.astype(np.dtype("<f4"))
                    np.multiply(q_f, cls._bf16_u16_to_f32(s_c)[:, :, None], out=q_f)
                    cls._round_f32_to_bf16_inplace(q_f)
                    np.add(cls._bf16_u16_to_f32(b_c)[:, :, None], q_f, out=q_f)
                    u_res = cls._round_f32_to_bf16_inplace(q_f)
                    if out_kind == "BF16":
                        u_res >>= np.uint32(16)
                        out[r0:r1] = u_res.astype(np.dtype("<u2")).reshape(c_rows, hidden_size)
                    elif out_kind == "F32":
                        out[r0:r1] = q_f.reshape(c_rows, hidden_size)
                    else:
                        out[r0:r1] = q_f.astype(np.dtype("<f2")).reshape(c_rows, hidden_size)
                elif sb_kind == "F16":
                    q_h = q_u8.astype(np.dtype("<f2"))
                    np.multiply(q_h, s_c[:, :, None], out=q_h)
                    np.add(b_c[:, :, None], q_h, out=q_h)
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
                    q_f = q_u8.astype(np.dtype("<f4"))
                    np.multiply(q_f, s_c[:, :, None], out=q_f)
                    np.add(b_c[:, :, None], q_f, out=q_f)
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

        flat_mv = memoryview(out).cast("B")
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
                    t.file.read_into(
                        t.offset + s0 * row_bytes,
                        nbytes,
                        flat_mv[byte_cursor : byte_cursor + nbytes],
                    )
                    cursor += n_rel
                    byte_cursor += nbytes
                    continue
                if span_rows <= chunk_rows:
                    if scratch is None:
                        scratch = np.empty((scratch_cap, *row_shape), dtype=dt)
                    buf = scratch[:span_rows]
                    buf_mv = memoryview(buf).cast("B")
                    try:
                        t.file.read_into(t.offset + s0 * row_bytes, span_rows * row_bytes, buf_mv)
                    finally:
                        buf_mv.release()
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
                        t.file.read_into(
                            t.offset + sub_s0 * row_bytes,
                            sub_nbytes,
                            flat_mv[byte_cursor : byte_cursor + sub_nbytes],
                        )
                    else:
                        if scratch is None:
                            scratch = np.empty((scratch_cap, *row_shape), dtype=dt)
                        buf = scratch[:sub_rows]
                        buf_mv = memoryview(buf).cast("B")
                        try:
                            t.file.read_into(
                                t.offset + sub_s0 * row_bytes, sub_rows * row_bytes, buf_mv
                            )
                        finally:
                            buf_mv.release()
                        out[cursor : cursor + sub_cnt] = buf[sub_rel - r_start]
                    cursor += sub_cnt
                    byte_cursor += sub_nbytes
                    rel_idx = rel_end
        finally:
            flat_mv.release()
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
        if s_kind == b_kind and s_kind in ("BF16", "F16", "F32") and self.bits in (4, 8):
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


def logit_tile_stats(y: mx.array, start: int, telemetry: bool, valid_mask: mx.array | None):
    """Compute exact per-tile argmax/max and optional `(best, second, lse, entropy, valid_lse)` summary."""
    best_idx = mx.argmax(y)
    best = mx.max(y)
    win = mx.where(mx.any(mx.isnan(y)), -1, best_idx.astype(mx.int32) + start)
    if not telemetry:
        return win, best.reshape(1)
    f = y.astype(mx.float32)  # guard: allow-fp32
    second = mx.max(mx.where(mx.arange(y.size) == best_idx, -mx.inf, f))
    lse = mx.logsumexp(f)
    center = mx.where(mx.isfinite(best), best, 0)
    shift = f - center
    p = mx.exp(f - lse)
    entropy = lse - center - mx.sum(p * mx.where(mx.isfinite(shift), shift, 0))
    valid = (
        lse if valid_mask is None else mx.logsumexp(mx.where(valid_mask, f, -mx.inf))
    )
    return win, mx.stack((best.astype(mx.float32), second, lse, entropy, valid))  # guard: allow-fp32


__all__ = [
    "ColdLMHead",
    "HeadRows",
    "MMapEmbeddingTable",
    "SAFETENSORS_DTYPES",
    "SafeTensorMMap",
    "SafeTensorRange",
    "UMA_CANDIDATE_MAX_K",
    "UmaCandidateHeadView",
    "logit_tile_stats",
    "restore_fp8",
    "score_candidate_rows_1d",
]
