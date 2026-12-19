"""Part A (`fs-0rb0`): 16 KiB-aligned contiguous `.experts` sidecar packer, reader, and verifier.

Formal & hardware invariants:
1. Backed by `lean4_tiered_serving_quant` Thm 2 (`fast_codecs.tiered_ssd_moe_overlap_phase`):
   packs each expert's weights + scales into one `16 KiB`-aligned contiguous blob so every
   expert miss takes 1 `pread` syscall and eliminates split-scale page amplification
   (`alignedBytes(sum(bs), 16384) <= sum(alignedBytes(b, 16384))`, exact `6.0x` on `[2048]*6`).
2. Darwin `F_NOCACHE` & `16 KiB` DMA fences (`cold_head.py`, `prefix_disk.py`, `fs-l9sl`):
   - Sets `F_NOCACHE=1` + `os.fsync(fd)` on writes (with optional `F_PREALLOCATE`) so APFS
     write buffers never mask cold NVMe reads.
   - Sets `F_NOCACHE=1` + `F_RDAHEAD=0` on reads, NEVER pairs `F_RDADVISE` with `F_NOCACHE`,
     and fails closed (`ValueError`) on `use_mmap=True` + `nocache=True`.
   - Uses a `16 KiB`-aligned DMA buffer (or lands directly into a caller's `16 KiB`-aligned
     `mlock`-wired arena slot via `libc.pread`) so `> 1 MiB` reads never spill into XNU UBC.
3. Single-pass-only guard (FMA `#32` / `fs-8m92`): forbids nested multi-precision bitplanes.
4. Non-tautological parity (`mad-scientist` §4.1): `verify_experts_sidecar` verifies every
   decoded subtensor bit-for-bit against independent `SafeTensorMMap` source reads, plus
   header/payload CRC32, SHA256, and zero tail-padding checks.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import ctypes
import errno
import fcntl
from fractions import Fraction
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
import zlib

try:
    import numpy as np
except ImportError:  # pragma: no cover - bare python3 -S isolation fallback
    np = None  # type: ignore[assignment]

_SAFETENSORS_DTYPE_ITEMSIZE: dict[str, int] = {
    "U32": 4,
    "I32": 4,
    "U16": 2,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
}

_SAFETENSORS_DTYPE_NP_STR: dict[str, str] = {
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


def _open_safetensor_mmap(path: str | Path, *, use_mmap: bool = False, nocache: bool = True) -> Any:
    from fast_shared.cold_head import SafeTensorMMap

    return SafeTensorMMap(path, use_mmap=use_mmap, nocache=nocache)


def _to_exact_fraction_stdlib(x: Any) -> Fraction | None:
    if isinstance(x, bool) or (type(x).__module__ == "numpy" and type(x).__name__ == "bool_"):
        return None
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return Fraction(str(f))


def _to_exact_int_stdlib(x: Any) -> int | None:
    if isinstance(x, bool) or (type(x).__module__ == "numpy" and type(x).__name__ == "bool_"):
        return None
    if isinstance(x, int):
        return int(x)
    if type(x).__module__ == "numpy" and hasattr(x, "item"):
        val = x.item()
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
    return None


def _load_fast_codecs_tiered_overlap() -> Any | None:
    """Lazily import `fast_codecs.theorems.tiered_ssd_moe_overlap_phase` without pulling `knob_advisor`."""
    if "fast_codecs" in sys.modules and sys.modules["fast_codecs"] is None:
        return None
    if "fast_codecs.theorems" in sys.modules and sys.modules["fast_codecs.theorems"] is None:
        return None
    try:
        from fast_codecs.theorems import tiered_ssd_moe_overlap_phase
    except (ImportError, AttributeError):
        return None
    return tiered_ssd_moe_overlap_phase


def _eval_tiered_ssd_moe_overlap_phase(
    t_comp: int | float | Fraction,
    t_miss_raw: int | float | Fraction,
    overlap_eta: int | float | Fraction,
    hit_rate: int | float | Fraction,
    *,
    tensor_bytes: Sequence[int] | None = None,
    page_bytes: int = 16384,
    uma_active_bytes: int | float | Fraction | None = None,
    uma_miss_bytes: int | float | Fraction | None = None,
    uma_bw_bytes_per_sec: int | float | Fraction | None = None,
) -> dict[str, Any]:
    """Evaluate bandwidth-conserving tiered SSD/UMA MoE overlap phase (`lean4_tiered_serving_quant` Thm 2).

    Physics (bandwidth-conserving):
      - `t_io = (1 - p_hit) * t_miss_raw`
      - `T = max(t_comp, eta * t_io) + (1 - eta) * t_io >= t_io`
      - For `eta > 0`: `p* = 1 - t_comp / (eta * t_miss_raw)` (compute hides overlapped I/O iff `p_hit >= p*`).
      - For `eta == 0`: zero overlap (`T = t_comp + t_io`, `p* = 1`).
    Delegates lazily to `fast_codecs.theorems.tiered_ssd_moe_overlap_phase` when installed and
    bandwidth-conserving; otherwise computes the exact rational `Fraction` fallback in pure stdlib.
    """
    tid = "tiered_ssd_moe_overlap_phase"
    thm = "lean4_tiered_serving_quant.thm2_tiered_ssd_moe_overlap_and_page_amplification"
    tc = _to_exact_fraction_stdlib(t_comp)
    tm = _to_exact_fraction_stdlib(t_miss_raw)
    eta = _to_exact_fraction_stdlib(overlap_eta)
    ph = _to_exact_fraction_stdlib(hit_rate)
    p_i = _to_exact_int_stdlib(page_bytes)
    if (
        None in (tc, tm, eta, ph, p_i)
        or tc <= 0
        or tm <= 0
        or eta < 0
        or eta > Fraction(1)
        or ph < 0
        or ph > Fraction(1)
        or p_i <= 0
    ):
        return {
            "theorem_id": tid,
            "status": "YELLOW",
            "in_regime": False,
            "provenance": "PROVED_LEAN",
            "lean_theorem": thm,
            "formula": "T = max(t_comp, eta * t_io) + (1 - eta) * t_io",
            "reason": "[OUT_OF_REGIME] Require finite t_comp,t_miss_raw > 0, eta in [0, 1], hit_rate in [0, 1], integer page_bytes > 0.",
            "details": {},
            "source": "local_stdlib_fallback",
        }
    assert tc is not None and tm is not None and eta is not None and ph is not None and p_i is not None

    t_io = (Fraction(1) - ph) * tm
    overlapped_io = eta * t_io
    serial_io = (Fraction(1) - eta) * t_io
    t_token = (tc if tc >= overlapped_io else overlapped_io) + serial_io
    if eta > 0:
        p_star = Fraction(1) - tc / (eta * tm)
        margin = ph - p_star
        compute_bound = ph >= p_star
    else:
        p_star = Fraction(1)
        margin = ph - Fraction(1)
        compute_bound = t_io == 0

    expected_token_exact = f"{t_token.numerator}/{t_token.denominator}"
    expected_p_star_exact = f"{p_star.numerator}/{p_star.denominator}"
    fc_fn = _load_fast_codecs_tiered_overlap()
    if fc_fn is not None:
        try:
            verdict = fc_fn(
                t_comp,
                t_miss_raw,
                overlap_eta,
                hit_rate,
                tensor_bytes=tensor_bytes,
                page_bytes=page_bytes,
                uma_active_bytes=uma_active_bytes,
                uma_miss_bytes=uma_miss_bytes,
                uma_bw_bytes_per_sec=uma_bw_bytes_per_sec,
            )
            vd = verdict.to_dict() if hasattr(verdict, "to_dict") else dict(verdict)
            vdet = vd.get("details", {})
            if (
                vd.get("in_regime") is True
                and vdet.get("tiered_token_time_exact") == expected_token_exact
                and vdet.get("critical_hit_rate_exact") == expected_p_star_exact
                and vdet.get("bandwidth_conserving") is True
            ):
                return vd
        except Exception:
            pass

    det: dict[str, Any] = {
        "t_comp": float(tc),
        "t_miss_raw": float(tm),
        "overlap_eta": float(eta),
        "hit_rate": float(ph),
        "raw_io_time": float(t_io),
        "overlapped_io_time": float(overlapped_io),
        "serial_io_time": float(serial_io),
        "critical_hit_rate": float(p_star),
        "critical_hit_rate_exact": f"{p_star.numerator}/{p_star.denominator}",
        "effective_io_time": float(overlapped_io),
        "tiered_token_time": float(t_token),
        "tiered_token_time_exact": expected_token_exact,
        "bandwidth_conserving": t_token >= t_io,
        "compute_bound": compute_bound,
        "io_slowdown_factor": float(t_token / tc),
    }

    if tensor_bytes is not None:
        if isinstance(tensor_bytes, (str, bytes)):
            return {
                "theorem_id": tid,
                "status": "YELLOW",
                "in_regime": False,
                "provenance": "PROVED_LEAN",
                "lean_theorem": thm,
                "formula": "alignedBytes(sum) <= sum(alignedBytes)",
                "reason": "[OUT_OF_REGIME] tensor_bytes must be a sequence of non-negative ints.",
                "details": det,
                "source": "local_stdlib_fallback",
            }
        bs: list[int] = []
        for x in tensor_bytes:
            xi = _to_exact_int_stdlib(x)
            if xi is None or xi < 0:
                return {
                    "theorem_id": tid,
                    "status": "YELLOW",
                    "in_regime": False,
                    "provenance": "PROVED_LEAN",
                    "lean_theorem": thm,
                    "formula": "alignedBytes(sum) <= sum(alignedBytes)",
                    "reason": "[OUT_OF_REGIME] All tensor_bytes entries must be non-negative integers.",
                    "details": det,
                    "source": "local_stdlib_fallback",
                }
            bs.append(xi)

        def _align_b(b: int, p: int) -> int:
            return ((b + p - 1) // p) * p if b > 0 else 0

        raw_sum = sum(bs)
        packed_aligned = _align_b(raw_sum, p_i)
        split_aligned = sum(_align_b(b, p_i) for b in bs)
        amp_ratio = Fraction(split_aligned, packed_aligned) if packed_aligned > 0 else Fraction(1)
        det.update(
            {
                "page_bytes": p_i,
                "raw_tensor_bytes_sum": raw_sum,
                "packed_aligned_bytes": packed_aligned,
                "split_aligned_bytes": split_aligned,
                "page_amplification_ratio": float(amp_ratio),
                "page_amplification_exact": f"{amp_ratio.numerator}/{amp_ratio.denominator}",
                "subadditivity_holds": packed_aligned <= split_aligned,
            }
        )

    if uma_active_bytes is not None or uma_miss_bytes is not None or uma_bw_bytes_per_sec is not None:
        ba = _to_exact_fraction_stdlib(uma_active_bytes)
        bm = _to_exact_fraction_stdlib(uma_miss_bytes)
        bw = _to_exact_fraction_stdlib(uma_bw_bytes_per_sec)
        if None in (ba, bm, bw) or ba < 0 or bm < 0 or bw <= 0:
            return {
                "theorem_id": tid,
                "status": "YELLOW",
                "in_regime": False,
                "provenance": "PROVED_LEAN",
                "lean_theorem": thm,
                "formula": "umaZeroCopySwapTime < umaStagedSwapTime",
                "reason": "[OUT_OF_REGIME] Require finite uma_active_bytes >= 0, uma_miss_bytes >= 0, uma_bw_bytes_per_sec > 0.",
                "details": det,
                "source": "local_stdlib_fallback",
            }
        assert ba is not None and bm is not None and bw is not None
        t_zc = ba / bw
        t_staged = (ba + Fraction(2) * bm) / bw
        t_save = (Fraction(2) * bm) / bw
        det.update(
            {
                "uma_zero_copy_time_sec": float(t_zc),
                "uma_staged_swap_time_sec": float(t_staged),
                "uma_swap_saving_sec": float(t_save),
                "uma_zero_copy_strictly_faster": t_zc < t_staged,
            }
        )

    if margin > 0:
        status = "GREEN"
        reason = (
            f"Hit rate {float(ph):.4f} clears critical p*={float(p_star):.4f}: "
            f"compute covers overlapped I/O (T={float(t_token):.4g})."
        )
    elif margin < 0:
        status = "RED"
        reason = (
            f"Hit rate {float(ph):.4f} falls below critical p*={float(p_star):.4f}: "
            f"I/O-bound ({float(t_token / tc):.3f}x slowdown)."
        )
    else:
        status = "YELLOW"
        reason = f"Hit rate {float(ph):.4f} sits exactly on critical phase boundary p*={float(p_star):.4f}."
    return {
        "theorem_id": tid,
        "status": status,
        "margin": float(margin),
        "value": float(ph),
        "threshold": float(p_star),
        "in_regime": True,
        "provenance": "EXACT_ANALYTIC",
        "lean_theorem": thm,
        "formula": "T = max(t_comp, eta * t_io) + (1 - eta) * t_io",
        "reason": reason,
        "details": det,
        "source": "local_stdlib_fallback",
    }

EXPERTS_MAGIC: bytes = b"FSEXP001"
EXPERTS_VERSION: int = 1
DEFAULT_PAGE_SIZE: int = 16384  # Apple Silicon arm64 vm.pagesize (16 KiB)
_PREAMBLE_FMT: str = "<8sIIIIQQQQQ"
_PREAMBLE_SIZE: int = struct.calcsize(_PREAMBLE_FMT)
assert _PREAMBLE_SIZE == 64

_FLAG_SINGLE_PASS_ONLY: int = 1 << 0
_FLAG_NOCACHE_WRITTEN: int = 1 << 1

_DARWIN_F_PREALLOCATE: int = 42
_DARWIN_F_RDAHEAD: int = 45
_DARWIN_F_NOCACHE: int = 48
_DARWIN_F_ALLOCATECONTIG: int = 0x00000002
_DARWIN_F_ALLOCATEALL: int = 0x00000004
_DARWIN_F_PEOFPOSMODE: int = 3
_DARWIN_FSTORE_FMT: str = "<Iiqqq"
_MAX_POSIX_IO_CHUNK: int = 1 << 30  # 1 GiB (< INT_MAX for Darwin pread/pwrite)

_FORBIDDEN_BITPLANE_MARKERS: tuple[str, ...] = (
    "nested_bitplane",
    "nested_bitplanes",
    "multi_precision_bitplane",
    "multi_precision_bitplanes",
    "bitplane_tier",
    "bitplane_level",
)


class SidecarFormatError(ValueError):
    """Raised when an `.experts` sidecar violates structural, alignment, or format invariants."""


class SidecarIntegrityError(ValueError):
    """Raised when an `.experts` sidecar fails CRC32, SHA256, padding, or source-parity checks."""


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


def align_up(nbytes: int, align: int = DEFAULT_PAGE_SIZE) -> int:
    """Round non-negative `nbytes` up to the next multiple of positive `align` (`0 -> 0`)."""
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
        raise ValueError(f"nbytes must be a non-negative int, got {nbytes!r}")
    if isinstance(align, bool) or not isinstance(align, int) or align <= 0:
        raise ValueError(f"align must be a positive int, got {align!r}")
    if nbytes == 0:
        return 0
    return ((nbytes + align - 1) // align) * align


def _validate_page_size(page_size: int) -> int:
    if isinstance(page_size, bool) or not isinstance(page_size, int):
        raise SidecarFormatError(f"page_size must be an integer, got {page_size!r}")
    if page_size < 4096 or (page_size & (page_size - 1)) != 0:
        raise SidecarFormatError(
            f"page_size must be a power of two >= 4096, got {page_size!r}"
        )
    return int(page_size)


def _validate_subtensor_align(
    subtensor_align: int, *, page_size: int = DEFAULT_PAGE_SIZE
) -> int:
    if isinstance(subtensor_align, bool) or not isinstance(subtensor_align, int):
        raise SidecarFormatError(
            f"subtensor_align must be an integer, got {subtensor_align!r}"
        )
    if subtensor_align < 1 or (subtensor_align & (subtensor_align - 1)) != 0:
        raise SidecarFormatError(
            f"subtensor_align must be a power of two >= 1, got {subtensor_align!r}"
        )
    if subtensor_align > page_size:
        raise SidecarFormatError(
            f"subtensor_align={subtensor_align} exceeds page_size={page_size} "
            f"(would violate 16 KiB page-alignment subadditivity)"
        )
    return int(subtensor_align)


def _assert_no_nested_bitplanes(
    metadata: Mapping[str, Any] | None,
    subtensor_names: Sequence[str],
) -> None:
    """Enforce FMA #32 (`fs-8m92`): reject nested multi-precision bitplanes."""
    if metadata is not None:
        for k, v in metadata.items():
            kl = str(k).lower()
            vl = str(v).lower()
            for marker in _FORBIDDEN_BITPLANE_MARKERS:
                if marker in kl or marker in vl:
                    raise SidecarFormatError(
                        f"Nested multi-precision bitplanes are forbidden (FMA #32 / fs-8m92): "
                        f"metadata[{k!r}]={v!r}"
                    )
    for name in subtensor_names:
        nl = name.lower()
        for marker in _FORBIDDEN_BITPLANE_MARKERS:
            if marker in nl:
                raise SidecarFormatError(
                    f"Nested multi-precision bitplanes are forbidden (FMA #32 / fs-8m92): "
                    f"subtensor {name!r}"
                )


def _configure_darwin_fd(
    fd: int,
    *,
    nocache: bool,
    disable_rdahead: bool,
    preallocate_bytes: int = 0,
) -> tuple[bool, bool, bool]:
    """Apply Darwin `F_NOCACHE`, `F_RDAHEAD=0`, and optional `F_PREALLOCATE`. Never uses `F_RDADVISE`."""
    if sys.platform != "darwin":
        return False, False, False
    nocache_ok = False
    rdahead_disabled = False
    preallocated = False
    if disable_rdahead:
        try:
            fcntl.fcntl(fd, _DARWIN_F_RDAHEAD, 0)
            rdahead_disabled = True
        except OSError:
            pass
    if nocache:
        try:
            fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
            nocache_ok = True
        except OSError:
            pass
    if preallocate_bytes > 0:
        for flags in (
            _DARWIN_F_ALLOCATECONTIG | _DARWIN_F_ALLOCATEALL,
            _DARWIN_F_ALLOCATEALL,
        ):
            req = struct.pack(
                _DARWIN_FSTORE_FMT,
                flags,
                _DARWIN_F_PEOFPOSMODE,
                0,
                int(preallocate_bytes),
                0,
            )
            try:
                fcntl.fcntl(fd, _DARWIN_F_PREALLOCATE, req)
                preallocated = True
                break
            except OSError:
                continue
    return nocache_ok, rdahead_disabled, preallocated


def _has_nonzero_bytes(mv: memoryview | bytes | bytearray) -> bool:
    """Fast zero check over a byte buffer without per-byte Python int boxing."""
    if len(mv) == 0:
        return False
    if np is not None:
        return bool(np.any(np.frombuffer(mv, dtype=np.uint8)))
    return any(mv)


class _AlignedDmaScratch:
    """Thread-local page-aligned anonymous mmap buffer for Darwin `F_NOCACHE` DMA.

    Over-allocates by `align` bytes whenever `align > mmap.PAGESIZE` (e.g. 16 KiB on 4 KiB Linux
    or 32 KiB+ on 16 KiB Apple Silicon) and exposes the exact aligned `[offset : offset + cap]` slice.
    """

    __slots__ = ("mm", "cap", "raw_cap", "offset", "addr", "align")

    def __init__(self, cap: int, align: int = DEFAULT_PAGE_SIZE) -> None:
        self.align = int(align)
        self.cap = align_up(max(int(cap), self.align), self.align)
        os_page = int(mmap.PAGESIZE)
        need_pad = self.align > os_page
        self.raw_cap = self.cap + self.align if need_pad else self.cap
        self.mm: mmap.mmap | None = mmap.mmap(-1, self.raw_cap, access=mmap.ACCESS_WRITE)
        self.offset = 0
        self.addr = 0
        try:
            c_byte = (ctypes.c_char * 1).from_buffer(self.mm)
            try:
                base_addr = int(ctypes.addressof(c_byte))
            finally:
                del c_byte
            self.offset = (self.align - (base_addr % self.align)) % self.align if need_pad else 0
            self.addr = base_addr + self.offset
            if self.addr % self.align != 0 or self.offset + self.cap > self.raw_cap:
                raise RuntimeError(
                    f"anonymous mmap base 0x{self.addr:x} is not {self.align}-byte aligned"
                )
        except BaseException:
            self.close()
            raise

    @contextmanager
    def borrow_view(self, length: int | None = None) -> Iterator[memoryview]:
        """Yield a writable byte `memoryview` over `[offset : offset + length]` and release cleanly."""
        mm = self.mm
        if mm is None:
            raise RuntimeError("_AlignedDmaScratch is closed")
        n = self.cap if length is None else int(length)
        if n < 0 or n > self.cap:
            raise ValueError(f"scratch view length {n} out of range [0, {self.cap}]")
        mm_mv = memoryview(mm)
        sub_mv: memoryview | None = None
        try:
            sub_mv = mm_mv[self.offset : self.offset + n]
            yield sub_mv
        finally:
            if sub_mv is not None:
                sub_mv.release()
            mm_mv.release()

    def close(self) -> None:
        mm = self.mm
        self.mm = None
        self.addr = 0
        self.cap = 0
        self.raw_cap = 0
        self.offset = 0
        if mm is not None:
            mm.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_THREAD_DMA_SCRATCH = threading.local()


def _get_dma_scratch(min_bytes: int, align: int = DEFAULT_PAGE_SIZE) -> _AlignedDmaScratch:
    need = align_up(max(int(min_bytes), align), align)
    buf: _AlignedDmaScratch | None = getattr(_THREAD_DMA_SCRATCH, "buf", None)
    if buf is not None and buf.mm is not None and buf.cap >= need and buf.align == align:
        return buf
    if buf is not None:
        buf.close()
    buf = _AlignedDmaScratch(need, align=align)
    _THREAD_DMA_SCRATCH.buf = buf
    return buf


def _pread_exact_addr(fd: int, addr: int, size: int, offset: int) -> int:
    """Issue positional `libc.pread` directly into `addr` and return exact syscall count."""
    if _DARWIN_LIBC_PREAD is None:
        raise RuntimeError("Darwin libc.pread is unavailable on this platform")
    if size < 0 or offset < 0:
        raise ValueError(f"invalid pread range size={size}, offset={offset}")
    if size == 0:
        return 0
    got = 0
    calls = 0
    while got < size:
        take = min(_MAX_POSIX_IO_CHUNK, size - got)
        n = int(
            _DARWIN_LIBC_PREAD(fd, ctypes.c_void_p(addr + got), take, offset + got)
        )
        if n > 0:
            calls += 1
            got += n
            continue
        if n == 0:
            raise SidecarIntegrityError(
                f"short pread at offset={offset + got} (wanted {size}, got {got})"
            )
        err = ctypes.get_errno()
        if err == errno.EINTR:
            continue
        raise OSError(err, os.strerror(err))
    return calls


def _pread_exact_bytes(fd: int, size: int, offset: int) -> tuple[bytes, int]:
    """Portable fallback positional `os.pread` returning `(bytes, syscall_count)`."""
    if size == 0:
        return b"", 0
    chunks: list[bytes] = []
    got = 0
    calls = 0
    while got < size:
        take = min(_MAX_POSIX_IO_CHUNK, size - got)
        try:
            chunk = os.pread(fd, take, offset + got)
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            raise
        if not chunk:
            raise SidecarIntegrityError(
                f"short pread at offset={offset + got} (wanted {size}, got {got})"
            )
        calls += 1
        chunks.append(chunk)
        got += len(chunk)
    return (chunks[0] if len(chunks) == 1 else b"".join(chunks)), calls


def _write_all_fd(fd: int, buf: memoryview | bytes | bytearray) -> None:
    mv = memoryview(buf).cast("B")
    try:
        off = 0
        total = len(mv)
        while off < total:
            end = min(total, off + (4 << 20))
            try:
                written = os.write(fd, mv[off:end])
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                raise
            if written <= 0:
                raise OSError("short write while writing .experts sidecar")
            off += written
    finally:
        mv.release()


def _pwrite_all_fd(fd: int, buf: memoryview | bytes | bytearray, file_offset: int) -> None:
    mv = memoryview(buf).cast("B")
    try:
        off = 0
        total = len(mv)
        while off < total:
            end = min(total, off + (4 << 20))
            try:
                written = os.pwrite(fd, mv[off:end], file_offset + off)
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                raise
            if written <= 0:
                raise OSError("short pwrite while finalizing .experts sidecar header")
            off += written
    finally:
        mv.release()


def _header_crc32(preamble_bytes: bytes, rest_of_header: memoryview | bytes) -> int:
    """Compute CRC32 over preamble (with crc32 field zeroed) + remaining aligned header block."""
    assert len(preamble_bytes) == _PREAMBLE_SIZE
    # Preamble layout: <8s(0..8) I(8..12) I(12..16) I(16..20) I_crc(20..24) 5*Q(24..64)
    zeroed = preamble_bytes[:20] + b"\x00\x00\x00\x00" + preamble_bytes[24:]
    crc = zlib.crc32(zeroed)
    crc = zlib.crc32(rest_of_header, crc)
    return crc & 0xFFFFFFFF


def _buffer_addr_and_len(buf: Any) -> tuple[int | None, int]:
    """Return `(base_addr, nbytes)` if `buf` is C-contiguous writable memory, else `(None, len)`."""
    if np is not None and isinstance(buf, np.ndarray):
        if not buf.flags.c_contiguous or not buf.flags.writeable:
            return None, int(buf.nbytes)
        return int(buf.ctypes.data), int(buf.nbytes)
    mv = memoryview(buf)
    try:
        if not mv.c_contiguous or mv.readonly:
            return None, int(mv.nbytes)
        byte_mv = mv if (mv.format == "B" and mv.ndim == 1) else mv.cast("B")
        try:
            nbytes = len(byte_mv)
            if nbytes == 0:
                return None, 0
            c_byte = (ctypes.c_char * 1).from_buffer(byte_mv)
            try:
                addr = ctypes.addressof(c_byte)
            finally:
                del c_byte
            return int(addr), nbytes
        finally:
            if byte_mv is not mv:
                byte_mv.release()
    finally:
        mv.release()


def _inspect_source_subtensor(
    sf: Any,
    tensor_name: str,
    source_row: int | None,
) -> tuple[str, tuple[int, ...], int, int]:
    """Return `(dtype_str, logical_shape, file_offset, nbytes)` from safetensors header only (0 payload I/O)."""
    tr = sf.tensor(tensor_name)
    itemsize = _SAFETENSORS_DTYPE_ITEMSIZE[tr.kind]
    if source_row is None:
        shape = tuple(int(d) for d in tr.shape)
        nbytes = int(math.prod(shape)) * itemsize
        return tr.kind, shape, int(tr.offset), nbytes
    if isinstance(source_row, bool) or not isinstance(source_row, int):
        raise ValueError(f"source_row must be int or None, got {source_row!r}")
    if len(tr.shape) < 1:
        raise ValueError(f"Cannot row-slice 0-D tensor {tensor_name!r}")
    if source_row < 0 or source_row >= tr.shape[0]:
        raise IndexError(
            f"source_row={source_row} out of range for {tensor_name!r} shape={tr.shape}"
        )
    sub_shape = tuple(int(d) for d in tr.shape[1:])
    row_nbytes = int(math.prod(sub_shape)) * itemsize
    return tr.kind, sub_shape, int(tr.offset + source_row * row_nbytes), row_nbytes


def _read_source_subtensor_bytes(
    sf: Any,
    tensor_name: str,
    source_row: int | None,
) -> tuple[str, tuple[int, ...], bytes]:
    """Independently read raw bytes, safetensors dtype, and logical shape from `SafeTensorMMap`."""
    kind, shape, src_off, nbytes = _inspect_source_subtensor(sf, tensor_name, source_row)
    raw = sf.read(src_off, nbytes)
    return kind, shape, raw


@dataclass(frozen=True)
class SubtensorSourceSpec:
    """Descriptor for one subtensor inside an expert packed from a source `.safetensors` file."""

    name: str
    source_path: str | Path
    source_tensor: str
    source_row: int | None = None


@dataclass(frozen=True)
class ExpertPackSpec:
    """Descriptor for one `(layer_idx, expert_idx)` record to pack into an `.experts` sidecar."""

    layer_idx: int
    expert_idx: int
    subtensors: Sequence[SubtensorSourceSpec]


@dataclass(frozen=True)
class SubtensorEntry:
    """TOC entry for one subtensor inside a packed expert blob."""

    name: str
    source_tensor: str
    source_file_id: int
    source_row: int | None
    dtype: str
    shape: tuple[int, ...]
    blob_offset: int
    nbytes: int


@dataclass(frozen=True)
class ExpertRecord:
    """TOC entry for one `16 KiB`-aligned contiguous expert blob."""

    layer_idx: int
    expert_idx: int
    file_offset: int
    raw_bytes: int
    blob_bytes: int
    aligned_bytes: int
    crc32: int
    sha256: str
    subtensors: tuple[SubtensorEntry, ...]


@dataclass(frozen=True)
class SidecarPackReceipt:
    """Structured receipt emitted by `pack_experts_sidecar` including Lean Thm 2 page-amp check."""

    sidecar_path: str
    num_records: int
    page_size: int
    subtensor_align: int
    header_aligned_bytes: int
    total_file_bytes: int
    raw_payload_bytes: int
    packed_aligned_bytes: int
    split_aligned_bytes: int
    page_amplification_ratio: float
    syscalls_split: int
    syscalls_packed: int
    syscall_reduction_x: float
    subadditivity_holds: bool
    nocache_write_enabled: bool
    preallocated: bool
    fsynced: bool
    single_pass_only: bool
    theorem_check: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SidecarVerifyReceipt:
    """Structured non-tautological verification receipt against source `.safetensors`."""

    sidecar_path: str
    verified_records: int
    verified_subtensors: int
    verified_payload_bytes: int
    pread_calls: int
    pread_per_record: float
    header_crc_ok: bool
    alignment_ok: bool
    zero_tail_padding_ok: bool
    bit_exact_vs_source: bool
    nocache_read_enabled: bool
    rdahead_disabled: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pack_experts_sidecar(
    out_path: str | Path,
    experts: Sequence[ExpertPackSpec],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    subtensor_align: int = 64,
    nocache_write: bool = True,
    preallocate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    t_comp_ms: float = 20.0,
    t_miss_raw_ms: float = 120.0,
    overlap_eta: float = 0.25,
    hit_rate: float = 0.85,
) -> SidecarPackReceipt:
    """Pack expert weights + scales into a single `16 KiB`-aligned contiguous `F_NOCACHE` `.experts` file.

    Two-pass streaming implementation (`O(max_expert_bytes + header_bytes)` peak RAM, never buffers
    the full `> 17 GiB` / `63.3 GB` checkpoint in memory):
    - Pass 1 inspects `SafeTensorMMap` headers only to compute exact record layouts, page-amp checks,
      and upper-bound `header_aligned_bytes` using max-width placeholders (`crc32=0xFFFFFFFF`,
      `sha256="0"*64`).
    - Pass 2 streams 1 expert at a time directly into a single reusable `16 KiB`-aligned DMA scratch
      buffer, computes exact `crc32`/`sha256`, writes aligned records sequentially with `F_NOCACHE=1`,
      then `pwrite`s the finalized header block (with truthful `nocache_ok` flag) at offset `0` before
      `os.fsync(fd)` + atomic `os.replace`.
    """
    ps = _validate_page_size(page_size)
    st_align = _validate_subtensor_align(subtensor_align, page_size=ps)
    if not experts:
        raise SidecarFormatError("experts list must be non-empty")

    _assert_no_nested_bitplanes(
        metadata,
        [st.name for ex in experts for st in ex.subtensors],
    )

    seen_keys: set[tuple[int, int]] = set()
    for ex in experts:
        if isinstance(ex.layer_idx, bool) or not isinstance(ex.layer_idx, int) or ex.layer_idx < 0:
            raise SidecarFormatError(f"invalid layer_idx={ex.layer_idx!r}")
        if isinstance(ex.expert_idx, bool) or not isinstance(ex.expert_idx, int) or ex.expert_idx < 0:
            raise SidecarFormatError(f"invalid expert_idx={ex.expert_idx!r}")
        key = (ex.layer_idx, ex.expert_idx)
        if key in seen_keys:
            raise SidecarFormatError(f"duplicate expert record key={key}")
        seen_keys.add(key)
        if not ex.subtensors:
            raise SidecarFormatError(f"expert {key} has no subtensors")
        seen_names: set[str] = set()
        for st in ex.subtensors:
            if not st.name or st.name in seen_names:
                raise SidecarFormatError(f"invalid or duplicate subtensor name {st.name!r} in {key}")
            seen_names.add(st.name)

    # Pass 1: inspect safetensors headers only (0 payload RAM) to plan exact aligned offsets.
    open_sources: dict[Path, tuple[int, Any]] = {}
    source_files_toc: list[dict[str, Any]] = []
    # Per-record streaming copy descriptors: list of (sf, src_offset, blob_offset, nbytes)
    copy_plans: list[list[tuple[Any, int, int, int]]] = []
    records_meta: list[dict[str, Any]] = []
    total_raw_bytes = 0
    total_packed_aligned = 0
    total_split_aligned = 0
    total_syscalls_split = 0
    distinct_shape_sigs: dict[tuple[int, ...], list[int]] = {}
    first_record_subtensor_sizes: list[int] | None = None

    try:
        for ex in experts:
            for st in ex.subtensors:
                rp = Path(st.source_path).resolve()
                if rp not in open_sources:
                    sf = _open_safetensor_mmap(rp, use_mmap=False, nocache=True)
                    fid = len(open_sources)
                    open_sources[rp] = (fid, sf)
                    # Never store absolute user paths in sidecar headers (zero-leak hygiene).
                    source_files_toc.append(
                        {
                            "id": fid,
                            "name": rp.name,
                            "file_size": int(sf.size),
                            "header_sha256": str(sf.header_digest),
                        }
                    )

        for ex in experts:
            sub_entries: list[dict[str, Any]] = []
            plan: list[tuple[Any, int, int, int]] = []
            cur_blob_off = 0
            rec_raw_bytes = 0
            rec_sub_sizes: list[int] = []

            for st in ex.subtensors:
                rp = Path(st.source_path).resolve()
                fid, sf = open_sources[rp]
                dtype_str, shape, src_off, nbytes = _inspect_source_subtensor(
                    sf, st.source_tensor, st.source_row
                )
                if dtype_str not in _SAFETENSORS_DTYPE_ITEMSIZE:
                    raise SidecarFormatError(f"unsupported dtype {dtype_str!r} for {st.name!r}")
                aligned_off = align_up(cur_blob_off, st_align)
                cur_blob_off = aligned_off
                sub_entries.append(
                    {
                        "name": st.name,
                        "source_tensor": st.source_tensor,
                        "source_file_id": fid,
                        "source_row": st.source_row,
                        "dtype": dtype_str,
                        "shape": list(shape),
                        "blob_offset": cur_blob_off,
                        "nbytes": nbytes,
                    }
                )
                plan.append((sf, src_off, cur_blob_off, nbytes))
                cur_blob_off += nbytes
                rec_raw_bytes += nbytes
                rec_sub_sizes.append(nbytes)

            blob_bytes = cur_blob_off
            aligned_bytes = align_up(blob_bytes, ps)
            if aligned_bytes == 0:
                raise SidecarFormatError(
                    f"expert ({ex.layer_idx}, {ex.expert_idx}) produced empty 0-byte blob"
                )
            copy_plans.append(plan)
            # Max-width placeholder digests guarantee final JSON length <= planned header_aligned_bytes.
            records_meta.append(
                {
                    "layer_idx": ex.layer_idx,
                    "expert_idx": ex.expert_idx,
                    "file_offset": 0,
                    "raw_bytes": rec_raw_bytes,
                    "blob_bytes": blob_bytes,
                    "aligned_bytes": aligned_bytes,
                    "crc32": 0xFFFFFFFF,
                    "sha256": "0" * 64,
                    "subtensors": sub_entries,
                }
            )
            total_raw_bytes += rec_raw_bytes
            total_packed_aligned += aligned_bytes
            total_split_aligned += sum(align_up(b, ps) for b in rec_sub_sizes)
            total_syscalls_split += len(rec_sub_sizes)
            sig = tuple(rec_sub_sizes)
            if sig not in distinct_shape_sigs:
                distinct_shape_sigs[sig] = rec_sub_sizes
            if first_record_subtensor_sizes is None:
                first_record_subtensor_sizes = rec_sub_sizes

        # Fixed-point header_aligned_bytes with max-width crc32/sha256 placeholders.
        header_aligned_bytes = ps
        while True:
            cur_file_off = header_aligned_bytes
            for rm in records_meta:
                rm["file_offset"] = cur_file_off
                cur_file_off += int(rm["aligned_bytes"])
            toc_obj: dict[str, Any] = {
                "format": "full_silicon.experts_sidecar",
                "version": EXPERTS_VERSION,
                "page_size": ps,
                "subtensor_align": st_align,
                "single_pass_only": True,
                "metadata": dict(metadata) if metadata is not None else {},
                "source_files": source_files_toc,
                "records": records_meta,
            }
            placeholder_json = json.dumps(
                toc_obj, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            needed_hdr = align_up(_PREAMBLE_SIZE + len(placeholder_json), ps)
            if needed_hdr == header_aligned_bytes:
                total_file_bytes = cur_file_off
                break
            header_aligned_bytes = needed_hdr

        assert total_file_bytes % ps == 0
        assert header_aligned_bytes % ps == 0

        # Pass 2: stream 1 expert at a time through one reusable 16 KiB-aligned DMA scratch buffer.
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        fd = os.open(tmp_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        fd_closed = False
        nocache_ok = False
        preallocated = False
        fsynced = False
        try:
            nocache_ok, _, preallocated = _configure_darwin_fd(
                fd,
                nocache=nocache_write,
                disable_rdahead=False,
                preallocate_bytes=total_file_bytes if preallocate else 0,
            )
            max_record_aligned = max(int(rm["aligned_bytes"]) for rm in records_meta)
            max_write_block = max(header_aligned_bytes, max_record_aligned)
            write_scratch = _AlignedDmaScratch(max_write_block, align=ps)
            try:
                with write_scratch.borrow_view(max_write_block) as ws_mv:
                    # Reserve sequential header pages at offset 0 (overwritten after streaming).
                    ws_mv[:header_aligned_bytes] = bytes(header_aligned_bytes)
                    _write_all_fd(fd, ws_mv[:header_aligned_bytes])

                    # Stream each expert record in O(max_expert_bytes) RAM.
                    for rm, plan in zip(records_meta, copy_plans, strict=True):
                        aln_b = int(rm["aligned_bytes"])
                        blob_b = int(rm["blob_bytes"])
                        prev_end = 0
                        for sf, src_off, b_off, nb in plan:
                            if b_off > prev_end:
                                gap = b_off - prev_end
                                ws_mv[prev_end:b_off] = bytes(gap)
                            sub_mv = ws_mv[b_off : b_off + nb]
                            try:
                                sf.read_into(src_off, nb, sub_mv)
                            finally:
                                sub_mv.release()
                            prev_end = b_off + nb
                        assert prev_end == blob_b
                        if aln_b > blob_b:
                            ws_mv[blob_b:aln_b] = bytes(aln_b - blob_b)

                        payload_mv = ws_mv[:blob_b]
                        try:
                            rm["crc32"] = zlib.crc32(payload_mv) & 0xFFFFFFFF
                            rm["sha256"] = hashlib.sha256(payload_mv).hexdigest()
                        finally:
                            payload_mv.release()

                        _write_all_fd(fd, ws_mv[:aln_b])

                    # Finalize header with real digests and truthful `nocache_ok` flag, pwrite at offset 0.
                    final_toc: dict[str, Any] = {
                        "format": "full_silicon.experts_sidecar",
                        "version": EXPERTS_VERSION,
                        "page_size": ps,
                        "subtensor_align": st_align,
                        "single_pass_only": True,
                        "metadata": dict(metadata) if metadata is not None else {},
                        "source_files": source_files_toc,
                        "records": records_meta,
                    }
                    header_json = json.dumps(
                        final_toc, separators=(",", ":"), sort_keys=True
                    ).encode("utf-8")
                    if _PREAMBLE_SIZE + len(header_json) > header_aligned_bytes:
                        raise RuntimeError(
                            "final header_json exceeded placeholder header_aligned_bytes"
                        )
                    flags = _FLAG_SINGLE_PASS_ONLY | (_FLAG_NOCACHE_WRITTEN if nocache_ok else 0)
                    preamble_no_crc = struct.pack(
                        _PREAMBLE_FMT,
                        EXPERTS_MAGIC,
                        EXPERTS_VERSION,
                        ps,
                        flags,
                        0,
                        len(header_json),
                        header_aligned_bytes,
                        len(records_meta),
                        total_file_bytes,
                        0,
                    )
                    ws_mv[:header_aligned_bytes] = bytes(header_aligned_bytes)
                    ws_mv[:_PREAMBLE_SIZE] = preamble_no_crc
                    ws_mv[_PREAMBLE_SIZE : _PREAMBLE_SIZE + len(header_json)] = header_json
                    hdr_rest_mv = ws_mv[_PREAMBLE_SIZE:header_aligned_bytes]
                    try:
                        hdr_crc = _header_crc32(preamble_no_crc, hdr_rest_mv)
                    finally:
                        hdr_rest_mv.release()
                    preamble_final = struct.pack(
                        _PREAMBLE_FMT,
                        EXPERTS_MAGIC,
                        EXPERTS_VERSION,
                        ps,
                        flags,
                        hdr_crc,
                        len(header_json),
                        header_aligned_bytes,
                        len(records_meta),
                        total_file_bytes,
                        0,
                    )
                    ws_mv[:_PREAMBLE_SIZE] = preamble_final
                    _pwrite_all_fd(fd, ws_mv[:header_aligned_bytes], 0)
            finally:
                write_scratch.close()
            os.fsync(fd)
            fsynced = True
            os.close(fd)
            fd_closed = True
            os.replace(tmp_p, out_p)
        except BaseException:
            try:
                if not fd_closed:
                    os.close(fd)
            finally:
                try:
                    tmp_p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
    finally:
        for _, sf in open_sources.values():
            sf.close()

    # Cross-check page-amplification across EVERY distinct expert shape signature
    # using lazy `fast_codecs.theorems` (with pure-stdlib exact-Fraction fallback).
    assert first_record_subtensor_sizes is not None
    all_shapes_subadd_ok = True
    first_thm_dict: dict[str, Any] | None = None
    for sig, sizes in distinct_shape_sigs.items():
        vd = _eval_tiered_ssd_moe_overlap_phase(
            t_comp_ms,
            t_miss_raw_ms,
            overlap_eta,
            hit_rate,
            tensor_bytes=sizes,
            page_bytes=ps,
        )
        all_shapes_subadd_ok = all_shapes_subadd_ok and bool(
            vd.get("details", {}).get("subadditivity_holds", False)
        )
        if list(sig) == first_record_subtensor_sizes and first_thm_dict is None:
            first_thm_dict = vd
    assert first_thm_dict is not None
    first_thm_dict["distinct_expert_shapes_verified"] = len(distinct_shape_sigs)
    first_thm_dict["all_shapes_subadditivity_hold"] = all_shapes_subadd_ok

    amp_ratio = (
        float(total_split_aligned) / float(total_packed_aligned)
        if total_packed_aligned > 0
        else 1.0
    )
    syscalls_packed = len(records_meta)
    syscall_red = float(total_syscalls_split) / float(syscalls_packed)
    return SidecarPackReceipt(
        sidecar_path=out_p.name,
        num_records=len(records_meta),
        page_size=ps,
        subtensor_align=st_align,
        header_aligned_bytes=header_aligned_bytes,
        total_file_bytes=total_file_bytes,
        raw_payload_bytes=total_raw_bytes,
        packed_aligned_bytes=total_packed_aligned,
        split_aligned_bytes=total_split_aligned,
        page_amplification_ratio=amp_ratio,
        syscalls_split=total_syscalls_split,
        syscalls_packed=syscalls_packed,
        syscall_reduction_x=syscall_red,
        subadditivity_holds=(
            (total_packed_aligned <= total_split_aligned) and all_shapes_subadd_ok
        ),
        nocache_write_enabled=nocache_ok,
        preallocated=preallocated,
        fsynced=fsynced,
        single_pass_only=True,
        theorem_check=first_thm_dict,
    )


class ExpertsSidecarReader:
    """Single-`pread` `F_NOCACHE` + `F_RDAHEAD=0` reader for `16 KiB`-aligned `.experts` sidecars."""

    def __init__(
        self,
        path: str | Path,
        *,
        use_mmap: bool | None = None,
        nocache: bool | None = None,
    ) -> None:
        if use_mmap is not None and not isinstance(use_mmap, bool):
            raise ValueError(f"use_mmap must be bool or None, got {use_mmap!r}")
        if nocache is not None and not isinstance(nocache, bool):
            raise ValueError(f"nocache must be bool or None, got {nocache!r}")
        if use_mmap is True and nocache is True:
            raise ValueError(
                "Cannot combine use_mmap=True with nocache=True: Darwin F_NOCACHE does not "
                "apply to mmap demand faults; pass use_mmap=False or nocache=False."
            )
        if use_mmap is None and nocache is None:
            self.use_mmap = False
            self.nocache_requested = True
        elif use_mmap is None:
            self.nocache_requested = bool(nocache)
            self.use_mmap = not self.nocache_requested
        elif nocache is None:
            self.use_mmap = bool(use_mmap)
            self.nocache_requested = not self.use_mmap
        else:
            self.use_mmap = bool(use_mmap)
            self.nocache_requested = bool(nocache)

        self.path = Path(path)
        self._fd: int | None = os.open(self.path, os.O_RDONLY)
        self._map: mmap.mmap | None = None
        self._io_lock = threading.Lock()
        self._io_cond = threading.Condition(self._io_lock)
        self._closing: bool = False
        self._inflight_reads: int = 0
        self.nocache: bool = False
        self.rdahead_disabled: bool = False
        self.pread_calls: int = 0
        self.bytes_read: int = 0
        self.direct_zero_copy_reads: int = 0
        self.scratch_dma_reads: int = 0

        try:
            self.nocache, self.rdahead_disabled, _ = _configure_darwin_fd(
                self._fd,
                nocache=self.nocache_requested,
                disable_rdahead=True,
            )
            st = os.fstat(self._fd)
            self.file_size = int(st.st_size)
            if self.file_size < _PREAMBLE_SIZE:
                raise SidecarFormatError(
                    f"sidecar file too small ({self.file_size} B < {_PREAMBLE_SIZE} B)"
                )

            # Read initial 16 KiB-aligned preamble page (or file_size if smaller, rejected below).
            first_read = min(self.file_size, DEFAULT_PAGE_SIZE)
            preamble_page = self._raw_pread(0, first_read, align=DEFAULT_PAGE_SIZE)
            (
                magic,
                version,
                page_size,
                flags,
                header_crc32,
                header_json_len,
                header_aligned_bytes,
                num_records,
                file_total_bytes,
                reserved,
            ) = struct.unpack_from(_PREAMBLE_FMT, preamble_page, 0)

            if magic != EXPERTS_MAGIC:
                raise SidecarFormatError(
                    f"bad .experts magic: expected {EXPERTS_MAGIC!r}, got {magic!r}"
                )
            if version != EXPERTS_VERSION:
                raise SidecarFormatError(
                    f"unsupported .experts version {version} (expected {EXPERTS_VERSION})"
                )
            self.page_size = _validate_page_size(int(page_size))
            if reserved != 0:
                raise SidecarIntegrityError(f"non-zero reserved preamble field: {reserved}")
            if (flags & _FLAG_SINGLE_PASS_ONLY) == 0:
                raise SidecarFormatError("sidecar missing FLAG_SINGLE_PASS_ONLY (FMA #32)")
            if self.file_size % self.page_size != 0:
                raise SidecarFormatError(
                    f"sidecar file_size={self.file_size} is not aligned to page_size={self.page_size}"
                )
            if int(file_total_bytes) != self.file_size:
                raise SidecarIntegrityError(
                    f"sidecar truncated or size mismatch: header file_total_bytes={file_total_bytes} "
                    f"!= stat size={self.file_size}"
                )
            if (
                header_aligned_bytes < self.page_size
                or header_aligned_bytes % self.page_size != 0
                or header_aligned_bytes > self.file_size
                or _PREAMBLE_SIZE + header_json_len > header_aligned_bytes
            ):
                raise SidecarFormatError(
                    f"invalid header bounds json_len={header_json_len}, "
                    f"aligned={header_aligned_bytes}, file_size={self.file_size}"
                )

            if header_aligned_bytes <= len(preamble_page):
                header_block = preamble_page[:header_aligned_bytes]
            else:
                header_block = self._raw_pread(0, header_aligned_bytes, align=self.page_size)

            calc_crc = _header_crc32(header_block[:_PREAMBLE_SIZE], header_block[_PREAMBLE_SIZE:])
            if calc_crc != int(header_crc32):
                raise SidecarIntegrityError(
                    f"header CRC32 mismatch: expected 0x{header_crc32:08x}, got 0x{calc_crc:08x}"
                )
            pad_start = _PREAMBLE_SIZE + int(header_json_len)
            if _has_nonzero_bytes(header_block[pad_start:header_aligned_bytes]):
                raise SidecarIntegrityError("non-zero bytes found in header alignment padding")

            try:
                toc = json.loads(header_block[_PREAMBLE_SIZE:pad_start].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SidecarIntegrityError(f"corrupt JSON TOC: {exc}") from exc

            def _toc_int(
                obj: Mapping[str, Any],
                key: str,
                *,
                min_val: int | None = None,
                max_val: int | None = None,
                ctx: str = "TOC",
            ) -> int:
                if key not in obj:
                    raise SidecarFormatError(f"{ctx} missing required integer field {key!r}")
                val = obj[key]
                if isinstance(val, bool) or not isinstance(val, int):
                    raise SidecarFormatError(f"{ctx} field {key!r} must be an int, got {val!r}")
                if min_val is not None and val < min_val:
                    raise SidecarFormatError(f"{ctx} field {key!r}={val} < {min_val}")
                if max_val is not None and val > max_val:
                    raise SidecarFormatError(f"{ctx} field {key!r}={val} > {max_val}")
                return int(val)

            if not isinstance(toc, dict) or toc.get("format") != "full_silicon.experts_sidecar":
                raise SidecarFormatError("invalid sidecar TOC format marker")
            toc_ver = toc.get("version")
            if isinstance(toc_ver, bool) or not isinstance(toc_ver, int) or toc_ver != EXPERTS_VERSION:
                raise SidecarFormatError(
                    f"TOC version mismatch: expected {EXPERTS_VERSION}, got {toc_ver!r}"
                )
            if toc.get("single_pass_only") is not True:
                raise SidecarFormatError("TOC missing single_pass_only=True (FMA #32)")
            toc_ps = _toc_int(toc, "page_size", ctx="TOC")
            if toc_ps != self.page_size:
                raise SidecarFormatError("TOC page_size mismatch vs preamble")

            self.header_aligned_bytes = int(header_aligned_bytes)
            raw_st_align = toc.get("subtensor_align", 1)
            self.subtensor_align = _validate_subtensor_align(
                raw_st_align, page_size=self.page_size
            )
            raw_meta = toc.get("metadata")
            if raw_meta is not None and not isinstance(raw_meta, dict):
                raise SidecarFormatError(f"TOC metadata must be a dict, got {type(raw_meta).__name__}")
            self.metadata: dict[str, Any] = dict(raw_meta) if raw_meta is not None else {}
            raw_src_files = toc.get("source_files")
            if raw_src_files is not None and not isinstance(raw_src_files, list):
                raise SidecarFormatError(
                    f"TOC source_files must be a list, got {type(raw_src_files).__name__}"
                )
            self.source_files: list[dict[str, Any]] = (
                list(raw_src_files) if raw_src_files is not None else []
            )
            raw_records = toc.get("records")
            if int(num_records) <= 0:
                raise SidecarFormatError("sidecar must contain at least 1 expert record")
            if not isinstance(raw_records, list) or len(raw_records) != int(num_records):
                raise SidecarIntegrityError(
                    f"TOC record count mismatch: preamble={num_records}, json={len(raw_records) if isinstance(raw_records, list) else 'invalid'}"
                )

            self._records: dict[tuple[int, int], ExpertRecord] = {}
            self._ordered_records: list[ExpertRecord] = []
            all_sub_names: list[str] = []
            expected_off = self.header_aligned_bytes
            for r_idx, item in enumerate(raw_records):
                if not isinstance(item, dict):
                    raise SidecarFormatError(
                        f"TOC record[{r_idx}] must be a dict, got {type(item).__name__}"
                    )
                l_idx = _toc_int(item, "layer_idx", min_val=0, ctx=f"record[{r_idx}]")
                e_idx = _toc_int(item, "expert_idx", min_val=0, ctx=f"record[{r_idx}]")
                f_off = _toc_int(item, "file_offset", min_val=0, ctx=f"record({l_idx},{e_idx})")
                raw_b = _toc_int(item, "raw_bytes", min_val=1, ctx=f"record({l_idx},{e_idx})")
                blob_b = _toc_int(item, "blob_bytes", min_val=1, ctx=f"record({l_idx},{e_idx})")
                aln_b = _toc_int(item, "aligned_bytes", min_val=1, ctx=f"record({l_idx},{e_idx})")
                if f_off % self.page_size != 0 or aln_b % self.page_size != 0:
                    raise SidecarFormatError(
                        f"unaligned record offset={f_off} or aligned_bytes={aln_b} (page={self.page_size})"
                    )
                if f_off != expected_off or aln_b != align_up(blob_b, self.page_size):
                    raise SidecarFormatError(
                        f"non-contiguous or mismatched record layout at offset={f_off} (expected {expected_off})"
                    )
                if f_off + aln_b > self.file_size or raw_b > blob_b:
                    raise SidecarFormatError(f"invalid record byte bounds at offset={f_off}")
                expected_off = f_off + aln_b

                rec_crc32 = _toc_int(
                    item, "crc32", min_val=0, max_val=0xFFFFFFFF, ctx=f"record({l_idx},{e_idx})"
                )
                rec_sha = item.get("sha256")
                if not isinstance(rec_sha, str) or not rec_sha:
                    raise SidecarFormatError(
                        f"record ({l_idx}, {e_idx}) missing valid sha256 string"
                    )

                raw_subs = item.get("subtensors")
                if not isinstance(raw_subs, list) or not raw_subs:
                    raise SidecarFormatError(f"record ({l_idx}, {e_idx}) has empty subtensors")
                subs: list[SubtensorEntry] = []
                seen_sub_names: set[str] = set()
                spans: list[tuple[int, int]] = []
                for s_idx, se in enumerate(raw_subs):
                    if not isinstance(se, dict):
                        raise SidecarFormatError(
                            f"record ({l_idx}, {e_idx}) subtensor[{s_idx}] must be a dict"
                        )
                    s_name = se.get("name")
                    if not isinstance(s_name, str) or not s_name or s_name in seen_sub_names:
                        raise SidecarFormatError(
                            f"invalid or duplicate subtensor name {s_name!r} in ({l_idx}, {e_idx})"
                        )
                    seen_sub_names.add(s_name)
                    all_sub_names.append(s_name)
                    dt_str = se.get("dtype")
                    if not isinstance(dt_str, str) or dt_str not in _SAFETENSORS_DTYPE_ITEMSIZE:
                        raise SidecarFormatError(f"unsupported subtensor dtype {dt_str!r}")
                    raw_shape = se.get("shape")
                    if not isinstance(raw_shape, list):
                        raise SidecarFormatError(f"invalid subtensor shape {raw_shape!r}")
                    shape_list: list[int] = []
                    for d in raw_shape:
                        if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
                            raise SidecarFormatError(f"invalid subtensor shape {raw_shape!r}")
                        shape_list.append(int(d))
                    shape = tuple(shape_list)
                    b_off = _toc_int(se, "blob_offset", min_val=0, ctx=f"subtensor {s_name!r}")
                    nb = _toc_int(se, "nbytes", min_val=1, ctx=f"subtensor {s_name!r}")
                    exp_nb = int(math.prod(shape)) * _SAFETENSORS_DTYPE_ITEMSIZE[dt_str]
                    if b_off % self.subtensor_align != 0:
                        raise SidecarFormatError(
                            f"unaligned subtensor {s_name!r} blob_offset={b_off} (align={self.subtensor_align})"
                        )
                    if nb != exp_nb or b_off + nb > blob_b:
                        raise SidecarFormatError(
                            f"invalid subtensor bounds {s_name!r}: off={b_off}, nbytes={nb}, expected={exp_nb}, blob={blob_b}"
                        )
                    src_tensor = se.get("source_tensor")
                    if not isinstance(src_tensor, str) or not src_tensor:
                        raise SidecarFormatError(
                            f"invalid source_tensor {src_tensor!r} in subtensor {s_name!r}"
                        )
                    sfid = _toc_int(
                        se,
                        "source_file_id",
                        min_val=0,
                        max_val=(len(self.source_files) - 1 if self.source_files else None),
                        ctx=f"subtensor {s_name!r}",
                    )
                    srow = se.get("source_row")
                    if srow is not None and (isinstance(srow, bool) or not isinstance(srow, int) or srow < 0):
                        raise SidecarFormatError(
                            f"invalid source_row {srow!r} in subtensor {s_name!r}"
                        )
                    spans.append((b_off, b_off + nb))
                    subs.append(
                        SubtensorEntry(
                            name=s_name,
                            source_tensor=src_tensor,
                            source_file_id=sfid,
                            source_row=None if srow is None else int(srow),
                            dtype=dt_str,
                            shape=shape,
                            blob_offset=b_off,
                            nbytes=nb,
                        )
                    )
                spans.sort()
                for (a0, a1), (b0, _) in zip(spans, spans[1:]):
                    if a1 > b0:
                        raise SidecarFormatError(
                            f"overlapping subtensor spans [{a0}, {a1}) and [{b0}, ...) in ({l_idx}, {e_idx})"
                        )
                if self.source_files:
                    n_sf = len(self.source_files)
                    for sub_e in subs:
                        if sub_e.source_file_id >= n_sf:
                            raise SidecarFormatError(
                                f"subtensor {sub_e.name!r} source_file_id={sub_e.source_file_id} "
                                f"out of range (num source_files={n_sf})"
                            )
                rec = ExpertRecord(
                    layer_idx=l_idx,
                    expert_idx=e_idx,
                    file_offset=f_off,
                    raw_bytes=raw_b,
                    blob_bytes=blob_b,
                    aligned_bytes=aln_b,
                    crc32=rec_crc32,
                    sha256=rec_sha,
                    subtensors=tuple(subs),
                )
                key = (rec.layer_idx, rec.expert_idx)
                if key in self._records:
                    raise SidecarFormatError(f"duplicate record key {key}")
                self._records[key] = rec
                self._ordered_records.append(rec)

            _assert_no_nested_bitplanes(self.metadata, all_sub_names)

            if expected_off != self.file_size:
                raise SidecarIntegrityError(
                    f"trailing unindexed bytes: records end at {expected_off} != file_size {self.file_size}"
                )

            if self.use_mmap:
                self._map = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        except BaseException:
            self.close()
            raise

    def _raw_pread(self, offset: int, size: int, *, align: int) -> bytes:
        assert self._fd is not None
        if _DARWIN_LIBC_PREAD is not None and size % align == 0 and offset % align == 0:
            scratch = _get_dma_scratch(size, align=align)
            calls = _pread_exact_addr(self._fd, scratch.addr, size, offset)
            self.pread_calls += calls
            self.bytes_read += size
            with scratch.borrow_view(size) as s_mv:
                return bytes(s_mv)
        data, calls = _pread_exact_bytes(self._fd, size, offset)
        self.pread_calls += calls
        self.bytes_read += size
        return data

    def __enter__(self) -> "ExpertsSidecarReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _begin_read(self) -> tuple[int | None, mmap.mmap | None]:
        with self._io_cond:
            if self._closing or (self._fd is None and self._map is None):
                raise RuntimeError("ExpertsSidecarReader is closed")
            self._inflight_reads += 1
            return self._fd, self._map

    def _end_read(
        self,
        *,
        pread_calls: int = 0,
        bytes_read: int = 0,
        direct_zero_copy: int = 0,
        scratch_dma: int = 0,
    ) -> None:
        with self._io_cond:
            self.pread_calls += pread_calls
            self.bytes_read += bytes_read
            self.direct_zero_copy_reads += direct_zero_copy
            self.scratch_dma_reads += scratch_dma
            self._inflight_reads -= 1
            if self._inflight_reads == 0 and self._closing:
                self._io_cond.notify_all()

    def stats(self) -> dict[str, Any]:
        with self._io_cond:
            return {
                "path": self.path.name,
                "file_size": self.file_size,
                "page_size": self.page_size,
                "header_aligned_bytes": self.header_aligned_bytes,
                "num_records": len(self._ordered_records),
                "max_aligned_record_bytes": self.max_aligned_record_bytes,
                "use_mmap": self.use_mmap,
                "nocache": self.nocache,
                "rdahead_disabled": self.rdahead_disabled,
                "pread_calls": self.pread_calls,
                "bytes_read": self.bytes_read,
                "direct_zero_copy_reads": self.direct_zero_copy_reads,
                "scratch_dma_reads": self.scratch_dma_reads,
                "closed": self._closing,
            }

    def close(self) -> None:
        with self._io_cond:
            self._closing = True
            while self._inflight_reads > 0:
                self._io_cond.wait()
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

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def records(self) -> tuple[ExpertRecord, ...]:
        return tuple(self._ordered_records)

    @property
    def max_aligned_record_bytes(self) -> int:
        return max((r.aligned_bytes for r in self._ordered_records), default=0)

    def has_expert(self, layer_idx: int, expert_idx: int) -> bool:
        """Return True iff `(layer_idx, expert_idx)` is indexed in this sidecar."""
        return (int(layer_idx), int(expert_idx)) in self._records

    def record(self, layer_idx: int, expert_idx: int) -> ExpertRecord:
        try:
            return self._records[(int(layer_idx), int(expert_idx))]
        except KeyError as exc:
            raise KeyError(
                f"expert ({layer_idx}, {expert_idx}) not found in {self.path.name}"
            ) from exc

    @staticmethod
    def _verify_record_buffer(
        rec: ExpertRecord,
        buf_mv: memoryview,
        *,
        check_tail_padding: bool = True,
    ) -> None:
        payload_mv = buf_mv[: rec.blob_bytes]
        try:
            got_crc = zlib.crc32(payload_mv) & 0xFFFFFFFF
            if got_crc != rec.crc32:
                raise SidecarIntegrityError(
                    f"CRC32 mismatch for expert ({rec.layer_idx}, {rec.expert_idx}): "
                    f"expected 0x{rec.crc32:08x}, got 0x{got_crc:08x}"
                )
        finally:
            payload_mv.release()
        if check_tail_padding and len(buf_mv) >= rec.aligned_bytes and rec.aligned_bytes > rec.blob_bytes:
            tail_mv = buf_mv[rec.blob_bytes : rec.aligned_bytes]
            try:
                if _has_nonzero_bytes(tail_mv):
                    raise SidecarIntegrityError(
                        f"non-zero tail alignment padding in expert ({rec.layer_idx}, {rec.expert_idx})"
                    )
            finally:
                tail_mv.release()

    def read_expert_into_addr(
        self,
        layer_idx: int,
        expert_idx: int,
        dst_addr: int,
        dst_nbytes: int,
        *,
        verify_crc: bool = False,
    ) -> ExpertRecord:
        """Issue 1 `F_NOCACHE` `libc.pread` directly into a `16 KiB`-aligned wired slot address."""
        rec = self.record(layer_idx, expert_idx)
        if dst_addr <= 0 or dst_addr % self.page_size != 0:
            raise ValueError(
                f"dst_addr=0x{dst_addr:x} must be aligned to page_size={self.page_size}"
            )
        if dst_nbytes < rec.aligned_bytes:
            raise ValueError(
                f"dst_nbytes={dst_nbytes} < rec.aligned_bytes={rec.aligned_bytes}"
            )
        fd, mm = self._begin_read()
        calls = 0
        bread = 0
        direct = 0
        scratch_r = 0
        try:
            if _DARWIN_LIBC_PREAD is not None and mm is None:
                assert fd is not None
                calls = _pread_exact_addr(fd, dst_addr, rec.aligned_bytes, rec.file_offset)
                bread = rec.aligned_bytes
                direct = 1
            elif mm is not None:
                raw = bytes(mm[rec.file_offset : rec.file_offset + rec.aligned_bytes])
                ctypes.memmove(ctypes.c_void_p(dst_addr), raw, rec.aligned_bytes)
                bread = rec.aligned_bytes
            else:
                assert fd is not None
                raw, calls = _pread_exact_bytes(fd, rec.aligned_bytes, rec.file_offset)
                ctypes.memmove(ctypes.c_void_p(dst_addr), raw, rec.aligned_bytes)
                bread = rec.aligned_bytes
                scratch_r = 1
            if verify_crc:
                c_arr = (ctypes.c_ubyte * rec.aligned_bytes).from_address(dst_addr)
                mv = memoryview(c_arr).cast("B")
                try:
                    self._verify_record_buffer(rec, mv, check_tail_padding=True)
                finally:
                    mv.release()
            return rec
        finally:
            self._end_read(
                pread_calls=calls,
                bytes_read=bread,
                direct_zero_copy=direct,
                scratch_dma=scratch_r,
            )

    def read_expert_into(
        self,
        layer_idx: int,
        expert_idx: int,
        dst: Any,
        *,
        verify_crc: bool = False,
    ) -> ExpertRecord:
        """Read expert into caller buffer in 1 `pread` (zero-copy when `dst` is `16 KiB`-aligned)."""
        rec = self.record(layer_idx, expert_idx)
        addr, nbytes = _buffer_addr_and_len(dst)
        if nbytes < rec.blob_bytes:
            raise ValueError(
                f"destination buffer too small ({nbytes} B < blob_bytes={rec.blob_bytes} B)"
            )

        fd, mm = self._begin_read()
        calls = 0
        bread = 0
        direct = 0
        scratch_r = 0
        try:
            # Fast zero-copy DMA directly into caller's 16 KiB-aligned slot.
            if (
                mm is None
                and _DARWIN_LIBC_PREAD is not None
                and addr is not None
                and addr % self.page_size == 0
                and nbytes >= rec.aligned_bytes
            ):
                assert fd is not None
                calls = _pread_exact_addr(fd, addr, rec.aligned_bytes, rec.file_offset)
                bread = rec.aligned_bytes
                direct = 1
                if verify_crc:
                    mv = memoryview(dst).cast("B")
                    try:
                        self._verify_record_buffer(rec, mv, check_tail_padding=True)
                    finally:
                        mv.release()
                return rec

            # Fallback: 1 aligned DMA pread into thread-local 16 KiB-aligned scratch (0 UBC spill),
            # or mmap slice if caller explicitly opted into `use_mmap=True, nocache=False`.
            dst_mv = memoryview(dst).cast("B")
            try:
                if dst_mv.readonly:
                    raise TypeError("cannot read into read-only destination buffer")
                if mm is not None:
                    mm_mv = memoryview(mm)
                    try:
                        rec_mv = mm_mv[rec.file_offset : rec.file_offset + rec.aligned_bytes]
                        try:
                            if verify_crc:
                                self._verify_record_buffer(rec, rec_mv, check_tail_padding=True)
                            copy_len = rec.aligned_bytes if nbytes >= rec.aligned_bytes else rec.blob_bytes
                            dst_mv[:copy_len] = rec_mv[:copy_len]
                            bread = rec.aligned_bytes
                        finally:
                            rec_mv.release()
                    finally:
                        mm_mv.release()
                    return rec

                assert fd is not None
                if _DARWIN_LIBC_PREAD is not None:
                    scratch = _get_dma_scratch(rec.aligned_bytes, align=self.page_size)
                    calls = _pread_exact_addr(
                        fd, scratch.addr, rec.aligned_bytes, rec.file_offset
                    )
                    bread = rec.aligned_bytes
                    scratch_r = 1
                    with scratch.borrow_view(rec.aligned_bytes) as s_mv:
                        if verify_crc:
                            self._verify_record_buffer(rec, s_mv, check_tail_padding=True)
                        copy_len = rec.aligned_bytes if nbytes >= rec.aligned_bytes else rec.blob_bytes
                        dst_mv[:copy_len] = s_mv[:copy_len]
                    return rec

                raw, calls = _pread_exact_bytes(fd, rec.aligned_bytes, rec.file_offset)
                bread = rec.aligned_bytes
                scratch_r = 1
                raw_mv = memoryview(raw)
                try:
                    if verify_crc:
                        self._verify_record_buffer(rec, raw_mv, check_tail_padding=True)
                    copy_len = rec.aligned_bytes if nbytes >= rec.aligned_bytes else rec.blob_bytes
                    dst_mv[:copy_len] = raw_mv[:copy_len]
                finally:
                    raw_mv.release()
                return rec
            finally:
                dst_mv.release()
        finally:
            self._end_read(
                pread_calls=calls,
                bytes_read=bread,
                direct_zero_copy=direct,
                scratch_dma=scratch_r,
            )

    @staticmethod
    def slice_expert_views(rec: ExpertRecord, buf: Any) -> dict[str, Any]:
        """Return zero-copy NumPy views over `buf` for all subtensors in `rec`."""
        if np is None:
            raise RuntimeError("numpy is required for slice_expert_views()")
        views: dict[str, Any] = {}
        for se in rec.subtensors:
            dt = np.dtype(_SAFETENSORS_DTYPE_NP_STR[se.dtype])
            n_elem = int(math.prod(se.shape))
            views[se.name] = np.frombuffer(
                buf, dtype=dt, count=n_elem, offset=se.blob_offset
            ).reshape(se.shape)
        return views

    def read_expert_views(
        self,
        layer_idx: int,
        expert_idx: int,
        dst_buf: Any,
        *,
        verify_crc: bool = False,
    ) -> dict[str, np.ndarray]:
        """Read expert into `dst_buf` in 1 `pread` and return zero-copy NumPy subtensor views."""
        rec = self.read_expert_into(layer_idx, expert_idx, dst_buf, verify_crc=verify_crc)
        return self.slice_expert_views(rec, dst_buf)

    @staticmethod
    def _copy_subtensors_from_mv(
        by_name: Mapping[str, SubtensorEntry],
        src_mv: memoryview,
        validated_targets: Sequence[tuple[str, memoryview]],
    ) -> None:
        for name, dst_mv in validated_targets:
            se = by_name[name]
            slice_mv = src_mv[se.blob_offset : se.blob_offset + se.nbytes]
            try:
                dst_mv[:] = slice_mv
            finally:
                slice_mv.release()

    def read_expert_into_views(
        self,
        layer_idx: int,
        expert_idx: int,
        targets: Mapping[str, np.ndarray],
        *,
        verify_crc: bool = False,
    ) -> int:
        """Read expert in 1 aligned `F_NOCACHE` `pread` and copy subtensors into `targets`.

        Pre-validates all destination buffers (membership, writability, C-contiguity, exact
        `nbytes`) before issuing any I/O so invalid targets fail closed with zero partial
        overwrites and zero exported-buffer leaks. Returns `rec.aligned_bytes` read.
        """
        rec = self.record(layer_idx, expert_idx)
        by_name = {se.name: se for se in rec.subtensors}
        missing = [k for k in targets if k not in by_name]
        if missing:
            raise KeyError(
                f"sidecar expert ({layer_idx}, {expert_idx}) missing subtensors {missing!r}"
            )
        validated: list[tuple[str, memoryview]] = []
        try:
            for name, dst_arr in targets.items():
                se = by_name[name]
                raw_mv = memoryview(dst_arr)
                byte_mv: memoryview | None = None
                try:
                    if raw_mv.readonly:
                        raise TypeError(f"target {name!r} is read-only")
                    if not raw_mv.c_contiguous:
                        raise ValueError(f"target {name!r} must be C-contiguous")
                    byte_mv = (
                        raw_mv
                        if (raw_mv.format == "B" and raw_mv.ndim == 1)
                        else raw_mv.cast("B")
                    )
                    if len(byte_mv) != se.nbytes:
                        raise ValueError(
                            f"target {name!r} nbytes={len(byte_mv)} != sidecar {se.nbytes}"
                        )
                    if byte_mv is not raw_mv:
                        raw_mv.release()
                    validated.append((name, byte_mv))
                except BaseException:
                    if byte_mv is not None and byte_mv is not raw_mv:
                        byte_mv.release()
                    raw_mv.release()
                    raise

            fd, mm = self._begin_read()
            calls = 0
            bread = 0
            scratch_r = 0
            try:
                if mm is not None:
                    mm_mv = memoryview(mm)
                    try:
                        rec_mv = mm_mv[rec.file_offset : rec.file_offset + rec.aligned_bytes]
                        try:
                            if verify_crc:
                                self._verify_record_buffer(rec, rec_mv, check_tail_padding=True)
                            self._copy_subtensors_from_mv(by_name, rec_mv, validated)
                            bread = rec.aligned_bytes
                        finally:
                            rec_mv.release()
                    finally:
                        mm_mv.release()
                    return rec.aligned_bytes

                assert fd is not None
                if _DARWIN_LIBC_PREAD is not None:
                    scratch = _get_dma_scratch(rec.aligned_bytes, align=self.page_size)
                    calls = _pread_exact_addr(fd, scratch.addr, rec.aligned_bytes, rec.file_offset)
                    bread = rec.aligned_bytes
                    scratch_r = 1
                    with scratch.borrow_view(rec.aligned_bytes) as s_mv:
                        if verify_crc:
                            self._verify_record_buffer(rec, s_mv, check_tail_padding=True)
                        self._copy_subtensors_from_mv(by_name, s_mv, validated)
                    return rec.aligned_bytes

                raw, calls = _pread_exact_bytes(fd, rec.aligned_bytes, rec.file_offset)
                bread = rec.aligned_bytes
                scratch_r = 1
                raw_mv = memoryview(raw)
                try:
                    if verify_crc:
                        self._verify_record_buffer(rec, raw_mv, check_tail_padding=True)
                    self._copy_subtensors_from_mv(by_name, raw_mv, validated)
                finally:
                    raw_mv.release()
                return rec.aligned_bytes
            finally:
                self._end_read(
                    pread_calls=calls,
                    bytes_read=bread,
                    scratch_dma=scratch_r,
                )
        finally:
            for _, mv in validated:
                mv.release()

    def read_expert_bytes(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        verify_crc: bool = True,
    ) -> bytes:
        """Read and return the exact `blob_bytes` payload for `(layer_idx, expert_idx)`."""
        rec = self.record(layer_idx, expert_idx)
        out = bytearray(rec.blob_bytes)
        self.read_expert_into(layer_idx, expert_idx, out, verify_crc=verify_crc)
        return bytes(out)


def verify_experts_sidecar(
    sidecar_path: str | Path,
    source_specs: Sequence[ExpertPackSpec],
) -> SidecarVerifyReceipt:
    """Mandatory non-tautological verifier: `decode(sidecar) == source_safetensors` bit-for-bit.

    Never trusts the sidecar's internal hashes alone — independently opens every source
    `.safetensors` file via `SafeTensorMMap(..., use_mmap=False, nocache=True)` and verifies
    exact byte-for-byte + SHA256 + CRC32 + `16 KiB` alignment + zero-tail-padding parity.
    """
    open_sources: dict[Path, Any] = {}
    try:
        with ExpertsSidecarReader(sidecar_path, use_mmap=False, nocache=True) as reader:
            expected_keys: set[tuple[int, int]] = set()
            for ex in source_specs:
                k = (ex.layer_idx, ex.expert_idx)
                if k in expected_keys:
                    raise SidecarIntegrityError(f"duplicate expert key {k} in source_specs")
                expected_keys.add(k)
            actual_keys = {(r.layer_idx, r.expert_idx) for r in reader.records}
            if expected_keys != actual_keys:
                raise SidecarIntegrityError(
                    f"expert key set mismatch: expected {len(expected_keys)}, found {len(actual_keys)}"
                )

            scratch = _AlignedDmaScratch(max(reader.max_aligned_record_bytes, reader.page_size), align=reader.page_size)
            verified_subtensors = 0
            verified_payload_bytes = 0
            preads_before = reader.pread_calls
            try:
                for ex in source_specs:
                    rec = reader.record(ex.layer_idx, ex.expert_idx)
                    if (
                        rec.file_offset % reader.page_size != 0
                        or rec.aligned_bytes % reader.page_size != 0
                        or rec.aligned_bytes != align_up(rec.blob_bytes, reader.page_size)
                    ):
                        raise SidecarIntegrityError(
                            f"alignment check failed for expert ({ex.layer_idx}, {ex.expert_idx})"
                        )

                    # Read into aligned buffer and verify CRC32 + tail zero-padding.
                    with scratch.borrow_view(rec.aligned_bytes) as buf_mv:
                        reader.read_expert_into(
                            ex.layer_idx, ex.expert_idx, buf_mv, verify_crc=True
                        )
                        payload_mv = buf_mv[: rec.blob_bytes]
                        try:
                            got_sha = hashlib.sha256(payload_mv).hexdigest()
                        finally:
                            payload_mv.release()
                        if got_sha != rec.sha256:
                            raise SidecarIntegrityError(
                                f"SHA256 mismatch for expert ({ex.layer_idx}, {ex.expert_idx}): "
                                f"expected {rec.sha256}, got {got_sha}"
                            )

                        # Compare every decoded subtensor bit-for-bit against independent source SafeTensorMMap.
                        if len(rec.subtensors) != len(ex.subtensors):
                            raise SidecarIntegrityError(
                                f"subtensor count mismatch for expert ({ex.layer_idx}, {ex.expert_idx})"
                            )
                        views = reader.slice_expert_views(rec, buf_mv)
                        try:
                            for se, spec in zip(rec.subtensors, ex.subtensors, strict=True):
                                if (
                                    se.name != spec.name
                                    or se.source_tensor != spec.source_tensor
                                    or se.source_row != spec.source_row
                                ):
                                    raise SidecarIntegrityError(
                                        f"subtensor metadata mismatch in expert ({ex.layer_idx}, {ex.expert_idx}): "
                                        f"({se.name!r}, row={se.source_row!r}) vs ({spec.name!r}, row={spec.source_row!r})"
                                    )
                                rp = Path(spec.source_path).resolve()
                                if rp not in open_sources:
                                    open_sources[rp] = _open_safetensor_mmap(
                                        rp, use_mmap=False, nocache=True
                                    )
                                src_dtype, src_shape, src_raw = _read_source_subtensor_bytes(
                                    open_sources[rp], spec.source_tensor, spec.source_row
                                )
                                if se.dtype != src_dtype or se.shape != src_shape:
                                    raise SidecarIntegrityError(
                                        f"dtype/shape mismatch for {se.name!r}: "
                                        f"sidecar=({se.dtype}, {se.shape}) != source=({src_dtype}, {src_shape})"
                                    )
                                decoded_raw = views[se.name].tobytes()
                                if decoded_raw != src_raw:
                                    raise SidecarIntegrityError(
                                        f"bit-exact parity mismatch vs source safetensors for "
                                        f"expert ({ex.layer_idx}, {ex.expert_idx}) subtensor {se.name!r}"
                                    )
                                verified_subtensors += 1
                                verified_payload_bytes += len(src_raw)
                        finally:
                            views.clear()
            finally:
                scratch.close()

            rec_preads = reader.pread_calls - preads_before
            n_recs = len(source_specs)
            return SidecarVerifyReceipt(
                sidecar_path=Path(sidecar_path).name,
                verified_records=n_recs,
                verified_subtensors=verified_subtensors,
                verified_payload_bytes=verified_payload_bytes,
                pread_calls=rec_preads,
                pread_per_record=float(rec_preads) / float(n_recs) if n_recs else 0.0,
                header_crc_ok=True,
                alignment_ok=True,
                zero_tail_padding_ok=True,
                bit_exact_vs_source=True,
                nocache_read_enabled=reader.nocache,
                rdahead_disabled=reader.rdahead_disabled,
            )
    finally:
        for sf in open_sources.values():
            sf.close()
