"""SplitZip-Top15-Sentinel: lossless fixed-stride BF16 page codec for L1 prefix-cache slabs (fs-hgqz Part A).

Page ABI (locked): one page is ``n = 16,384`` BF16 elements (``T=64`` tokens x ``D=256``, 32,768 B raw).
Each BF16 word ``u`` is rotated ``r = rotl16(u, 1)`` (the ``exp8_rot1`` split of ``_llm_cpu_kernels``), so
``hi = r >> 8`` is the 8-bit exponent and ``lo = r & 0xFF`` is ``mantissa7 | sign``. Per page the SoA buffers are

* ``lo``   ``u8[16384]``   raw ``lo`` bytes,
* ``nib``  ``u8[8192]``    4-bit exponent codes (element ``2j`` low nibble); ``0..14`` index the shared 15-entry
  codebook, ``15`` is the sentinel (escape),
* ``esc``  ``u32[C]``      ``pos | raw_bf16 << 16`` for the first ``C`` sentinels in ascending position, zero-filled,
* ``meta`` ``u32``         ``n_esc`` for a normal page; ``RAW_BIT | slot`` when ``n_esc > C`` and the page lives
  uncompressed in the dedicated ``u16[n_raw, 16384]`` backing (allocated only when ``n_raw > 0``).

``C in {64, 96}`` gives ``1.3194x`` / ``1.3126x`` shrink on all-normal pages. A trailing ``n % 16384`` tail stays raw.
``n_esc`` is held as ``u32`` and compared to ``C`` BEFORE anything is narrowed (`finalize_meta`).

``pack_ref`` / ``unpack_ref`` are the NumPy oracle; ``sz_pack`` / ``sz_unpack`` are the Metal kernels and must match
the oracle buffer-for-buffer. ``SplitZipCodec`` adds the per-layer codebook cache and the admission gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any, Sequence

import numpy as np

PAGE_ELEMS = 16384
PAGE_BYTES = PAGE_ELEMS * 2
DICT_SIZE = 15
SENTINEL = 15
ESC_CAPS = (64, 96)
RAW_BIT = 0x80000000
MIN_ARRAY_BYTES = 512 * 1024
MIN_TOP15_COV = 0.997
MIN_NET_SHRINK = 1.30
# Expected escapes/page at or below this keep C=64 overflow-free in practice (Poisson tail ~1e-10); else C=96.
_C64_MAX_MU = 24.0

# ---------------------------------------------------------------------------
# NumPy reference (oracle)
# ---------------------------------------------------------------------------


def build_codebook(x_u16: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(dict15 u8[15], top15_cov)`` from the exact stride-1 exponent histogram of ``x_u16``.

    Selection is purely by count (ties toward the smaller exponent). ``0x00`` is deliberately NOT force-promoted: when
    zeros are frequent they already rank in the top 15, and when they are rare promotion only evicts a heavier exponent
    and lowers coverage (one stray zero used to push a 6.6%-mass exponent out and fail the 99.7% gate). A cached
    codebook that later meets many zeros is caught by the coverage gate and rebuilt. Fewer than 15 distinct exponents
    are padded with the smallest unused values so entries stay distinct.
    """
    u = np.ascontiguousarray(x_u16, dtype=np.uint16).reshape(-1)
    hist = np.bincount((u >> 7) & 0xFF, minlength=256)
    order = np.lexsort((np.arange(256), -hist))  # primary: count desc, secondary: exponent asc
    chosen = [int(e) for e in order[:DICT_SIZE] if hist[e] > 0]
    chosen += [e for e in range(256) if e not in chosen][: DICT_SIZE - len(chosen)]
    dict15 = np.array(chosen, dtype=np.uint8)
    cov = float(hist[dict15].sum()) / float(max(1, u.size))
    return dict15, cov


def choose_esc_cap(cov: float) -> int:
    """Pick ``C=64`` only when the expected escapes per page make an overflow vanishingly unlikely."""
    return ESC_CAPS[0] if (1.0 - cov) * PAGE_ELEMS <= _C64_MAX_MU else ESC_CAPS[1]


def _validate_esc_cap(esc_cap: int) -> int:
    if isinstance(esc_cap, bool) or not isinstance(esc_cap, (int, np.integer)):
        raise ValueError(f"esc_cap must be one of {ESC_CAPS}, got {esc_cap!r}")
    cap = int(esc_cap)
    if cap not in ESC_CAPS:
        raise ValueError(f"esc_cap must be one of {ESC_CAPS}, got {esc_cap!r}")
    return cap


def _validate_dict15_np(dict15: np.ndarray) -> np.ndarray:
    d = np.ascontiguousarray(dict15, dtype=np.uint8).reshape(-1)
    if d.size != DICT_SIZE:
        raise ValueError(f"dict15 must have {DICT_SIZE} entries, got shape {np.asarray(dict15).shape}")
    if len(set(d.tolist())) != DICT_SIZE:
        raise ValueError("dict15 entries must be 15 distinct exponents")
    return d


def _lut(dict15: np.ndarray) -> np.ndarray:
    d = _validate_dict15_np(dict15)
    lut = np.full(256, SENTINEL, dtype=np.uint8)
    lut[d.astype(np.intp)] = np.arange(DICT_SIZE, dtype=np.uint8)
    return lut


def pack_ref(x_u16: np.ndarray, dict15: np.ndarray, esc_cap: int) -> tuple[np.ndarray, ...]:
    """Pack ``P`` full pages. Returns ``lo[P,16384] u8, nib[P,8192] u8, esc[P,C] u32, n_esc[P] u32`` (pre-finalize)."""
    cap = _validate_esc_cap(esc_cap)
    lut = _lut(dict15)
    x = np.ascontiguousarray(x_u16, dtype=np.uint16).reshape(-1, PAGE_ELEMS)
    rot = np.bitwise_or(np.left_shift(x, 1, dtype=np.uint16), np.right_shift(x, 15, dtype=np.uint16))
    lo = (rot & 0xFF).astype(np.uint8)
    code = lut[(rot >> 8).astype(np.uint8)]
    nib = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
    is_esc = code == SENTINEL
    n_esc = is_esc.sum(axis=1).astype(np.uint32)
    esc = np.zeros((x.shape[0], cap), dtype=np.uint32)
    for p in range(x.shape[0]):
        pos = np.flatnonzero(is_esc[p])[:cap]
        esc[p, : pos.size] = pos.astype(np.uint32) | (x[p, pos].astype(np.uint32) << 16)
    return lo, nib, esc, n_esc


def finalize_meta(n_esc: np.ndarray, esc_cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(meta u32[P], raw_pages int[n_raw])``; the ``n_esc > C`` test runs on the full ``u32`` count."""
    cap = _validate_esc_cap(esc_cap)
    n = np.asarray(n_esc, dtype=np.uint32).reshape(-1)
    raw_pages = np.flatnonzero(n > np.uint32(cap))
    meta = n.copy()
    meta[raw_pages] = np.uint32(RAW_BIT) | np.arange(raw_pages.size, dtype=np.uint32)
    return meta, raw_pages


def unpack_ref(
    lo: np.ndarray,
    nib: np.ndarray,
    esc: np.ndarray,
    meta: np.ndarray,
    dict15: np.ndarray,
    raw_pages: np.ndarray | None,
    esc_cap: int,
) -> np.ndarray:
    """Inverse of `pack_ref` + `finalize_meta`; returns ``u16[P, 16384]``."""
    cap = _validate_esc_cap(esc_cap)
    d15 = _validate_dict15_np(dict15)
    p_n = lo.shape[0]
    code = np.empty((p_n, PAGE_ELEMS), dtype=np.uint8)
    code[:, 0::2] = nib & 0xF
    code[:, 1::2] = nib >> 4
    table = np.concatenate([d15, np.zeros(1, dtype=np.uint8)])
    rot = (table[code].astype(np.uint16) << 8) | lo.astype(np.uint16)
    out = np.bitwise_or(np.right_shift(rot, 1, dtype=np.uint16), np.left_shift(rot, 15, dtype=np.uint16))
    for p in range(p_n):
        m = int(meta[p])
        if m & RAW_BIT:
            slot = m & ~RAW_BIT
            if raw_pages is None:
                raise ValueError(f"page {p}: RAW_BIT set (slot={slot}) but raw_pages is None")
            if slot >= raw_pages.shape[0]:
                raise ValueError(f"page {p}: RAW slot {slot} out of range (n_raw={raw_pages.shape[0]})")
            out[p] = raw_pages[slot]
        else:
            if m > cap:
                raise ValueError(f"page {p}: n_esc={m} exceeds C={cap} without RAW_BIT")
            e = esc[p, :m]
            pos = (e & 0xFFFF).astype(np.intp)
            if pos.size and int(pos.max()) >= PAGE_ELEMS:
                raise ValueError(f"page {p}: escape position {int(pos.max())} out of bounds (>= {PAGE_ELEMS})")
            out[p, pos] = (e >> 16).astype(np.uint16)
    return out


# ---------------------------------------------------------------------------
# Metal kernels
# ---------------------------------------------------------------------------

# One 256-thread threadgroup per page; thread `t` owns 64 contiguous elements (16 u64 words) so escapes come out in
# ascending position order via a deterministic SIMD prefix-sum (no atomics).
_PACK_SRC = """
    uint t = thread_position_in_threadgroup.x;
    uint p = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    threadgroup uchar lut[256];
    threadgroup uint sg_tot[8];
    lut[t] = 15;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 15u) { lut[dict15[t]] = (uchar)t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong wbase = (ulong)p * 4096ul + (ulong)t * 16ul;
    ulong mask = 0ul;
    for (uint j = 0; j < 16u; ++j) {
        ulong w = x64[wbase + j];
        uint lo4 = 0u;
        uint nb = 0u;
        for (uint m = 0; m < 4u; ++m) {
            uint u = (uint)((w >> (16u * m)) & 0xFFFFul);
            uint r = ((u << 1) | (u >> 15)) & 0xFFFFu;
            uint code = (uint)lut[r >> 8];
            lo4 |= (r & 0xFFu) << (8u * m);
            nb |= code << (4u * m);
            mask |= ((ulong)(code == 15u)) << (ulong)(4u * j + m);
        }
        lo32[wbase + j] = lo4;
        nib16[wbase + j] = (ushort)nb;
    }

    uint ne = (uint)popcount(mask);
    uint inc = simd_prefix_inclusive_sum(ne);
    if (lane == 31u) { sg_tot[sg] = inc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0u;
    uint total = 0u;
    for (uint s = 0; s < 8u; ++s) {
        uint v = sg_tot[s];
        off += (s < sg) ? v : 0u;
        total += v;
    }
    uint slot = off + inc - ne;
    ulong ebase = (ulong)p * (ulong)C;
    while (mask != 0ul) {
        uint k = (uint)ctz(mask);
        mask &= (mask - 1ul);
        if (slot < (uint)C) {
            uint pos = t * 64u + k;
            uint raw = (uint)((x64[(ulong)p * 4096ul + (ulong)(pos >> 2)] >> (16u * (pos & 3u))) & 0xFFFFul);
            esc[ebase + slot] = pos | (raw << 16);
        }
        slot += 1u;
    }
    if (t < (uint)C && t >= total) { esc[ebase + t] = 0u; }
    if (t == 0u) { meta[p] = total; }
"""

# Dense decode of every element (coalesced u64 stores), device barrier, then sparse escape overwrite.
_UNPACK_SRC = """
    uint t = thread_position_in_threadgroup.x;
    uint p = threadgroup_position_in_grid.x;
    threadgroup ushort dl[16];
    if (t < 16u) { dl[t] = (t < 15u) ? (ushort)dict15[t] : (ushort)0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ulong* o64 = (device ulong*)out;
    uint mt = meta[p];
    ulong pbase = (ulong)p * 4096ul;
    if ((mt & 0x80000000u) != 0u) {
        ulong rbase = (ulong)(mt & 0x7FFFFFFFu) * 4096ul;
        for (uint k = 0; k < 16u; ++k) {
            uint i = t + 256u * k;
            o64[pbase + i] = raw64[rbase + i];
        }
        return;
    }
    for (uint k = 0; k < 16u; ++k) {
        uint i = t + 256u * k;
        uint lo4 = lo32[pbase + i];
        uint nb = (uint)nib16[pbase + i];
        ulong w = 0ul;
        for (uint m = 0; m < 4u; ++m) {
            uint code = (nb >> (4u * m)) & 0xFu;
            uint r = (((uint)dl[code]) << 8) | ((lo4 >> (8u * m)) & 0xFFu);
            uint u = ((r >> 1) | (r << 15)) & 0xFFFFu;
            w |= ((ulong)u) << (16u * m);
        }
        o64[pbase + i] = w;
    }
    uint ne = min(mt, (uint)C);
    threadgroup_barrier(mem_flags::mem_device);
    if (t < ne) {
        uint e = esc[(ulong)p * (ulong)C + t];
        out[(ulong)p * 16384ul + (e & 0xFFFFu)] = (ushort)(e >> 16);
    }
"""

_KERNELS: tuple[Any, Any] | None = None
_LOCK = threading.Lock()


def _get_splitzip_kernels() -> tuple[Any, Any]:
    """Return the cached ``(sz_pack, sz_unpack)`` Metal kernels (``C`` is a template parameter)."""
    global _KERNELS
    kerns = _KERNELS
    if kerns is None:
        with _LOCK:
            kerns = _KERNELS
            if kerns is None:
                import mlx.core as mx

                pack = mx.fast.metal_kernel(
                    name="fast_shared_splitzip_pack",
                    input_names=["x64", "dict15"],
                    output_names=["lo32", "nib16", "esc", "meta"],
                    source=_PACK_SRC,
                )
                unpack = mx.fast.metal_kernel(
                    name="fast_shared_splitzip_unpack",
                    input_names=["lo32", "nib16", "esc", "meta", "dict15", "raw64"],
                    output_names=["out"],
                    source=_UNPACK_SRC,
                )
                kerns = (pack, unpack)
                _KERNELS = kerns
    return kerns


def sz_pack(x_u16: Any, dict15: Any, esc_cap: int) -> tuple[Any, Any, Any, Any]:
    """Lazy 1-dispatch pack of ``P`` full pages. Returns ``lo32, nib16, esc[P*C], n_esc[P]`` (``n_esc`` is pre-finalize)."""
    import mlx.core as mx

    cap = _validate_esc_cap(esc_cap)
    if x_u16.dtype != mx.uint16:
        raise ValueError(f"sz_pack expects uint16 input, got {x_u16.dtype}")
    n_elems = int(x_u16.size)
    if n_elems == 0 or (n_elems % PAGE_ELEMS) != 0:
        raise ValueError(f"sz_pack expects a non-empty multiple of {PAGE_ELEMS} elements, got {n_elems}")
    if dict15.dtype != mx.uint8 or int(dict15.size) != DICT_SIZE:
        raise ValueError(f"sz_pack expects uint8[{DICT_SIZE}] dict15, got {dict15.dtype}[{int(dict15.size)}]")
    pages = n_elems // PAGE_ELEMS
    pack, _ = _get_splitzip_kernels()
    x64 = mx.contiguous(x_u16).reshape(-1).view(mx.uint64)
    d15 = mx.contiguous(dict15).reshape(-1)
    return tuple(
        pack(
            inputs=[x64, d15],
            template=[("C", cap)],
            grid=(pages * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(pages * 4096,), (pages * 4096,), (pages * cap,), (pages,)],
            output_dtypes=[mx.uint32, mx.uint16, mx.uint32, mx.uint32],
        )
    )


def sz_unpack(lo32: Any, nib16: Any, esc: Any, meta: Any, dict15: Any, raw64: Any | None, esc_cap: int) -> Any:
    """Lazy 1-dispatch hydrate of ``P`` pages to a flat ``uint16`` array."""
    import mlx.core as mx

    cap = _validate_esc_cap(esc_cap)
    if meta.dtype != mx.uint32 or int(meta.size) == 0:
        raise ValueError(f"sz_unpack expects non-empty uint32 meta, got {meta.dtype}[{int(meta.size)}]")
    pages = int(meta.size)
    if lo32.dtype != mx.uint32 or int(lo32.size) != pages * 4096:
        raise ValueError(f"sz_unpack lo32 mismatch: expected uint32[{pages * 4096}], got {lo32.dtype}[{int(lo32.size)}]")
    if nib16.dtype != mx.uint16 or int(nib16.size) != pages * 4096:
        raise ValueError(
            f"sz_unpack nib16 mismatch: expected uint16[{pages * 4096}], got {nib16.dtype}[{int(nib16.size)}]"
        )
    if esc.dtype != mx.uint32 or int(esc.size) != pages * cap:
        raise ValueError(f"sz_unpack esc mismatch: expected uint32[{pages * cap}], got {esc.dtype}[{int(esc.size)}]")
    if dict15.dtype != mx.uint8 or int(dict15.size) != DICT_SIZE:
        raise ValueError(f"sz_unpack expects uint8[{DICT_SIZE}] dict15, got {dict15.dtype}[{int(dict15.size)}]")
    if raw64 is not None and (raw64.dtype != mx.uint64 or (int(raw64.size) % 4096) != 0):
        raise ValueError(f"sz_unpack raw64 mismatch: expected uint64[n_raw*4096], got {raw64.dtype}[{int(raw64.size)}]")
    _, unpack = _get_splitzip_kernels()
    raw_in = mx.contiguous(raw64).reshape(-1) if raw64 is not None else mx.zeros((1,), dtype=mx.uint64)
    return unpack(
        inputs=[
            mx.contiguous(lo32).reshape(-1),
            mx.contiguous(nib16).reshape(-1),
            mx.contiguous(esc).reshape(-1),
            mx.contiguous(meta).reshape(-1),
            mx.contiguous(dict15).reshape(-1),
            raw_in,
        ],
        template=[("C", cap)],
        grid=(pages * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(pages * PAGE_ELEMS,)],
        output_dtypes=[mx.uint16],
    )[0]


# ---------------------------------------------------------------------------
# Container, codec, payload walkers
# ---------------------------------------------------------------------------


@dataclass
class SplitZipArray:
    """Compressed stand-in for one BF16 ``mx.array`` (opt-in L1 prefix-cache leaf)."""

    shape: tuple[int, ...]
    esc_cap: int
    pages: int
    dict15: Any
    lo32: Any
    nib16: Any
    esc: Any
    meta: Any
    raw64: Any | None
    tail: Any | None

    _is_ephemeral_gpu_pages = False

    @property
    def nbytes(self) -> int:
        bufs = (self.dict15, self.lo32, self.nib16, self.esc, self.meta, self.raw64, self.tail)
        return sum(int(b.nbytes) for b in bufs if b is not None)

    def hydrate(self) -> Any:
        import mlx.core as mx

        lo32, nib16, esc, meta, dict15, raw64, tail = (
            self.lo32,
            self.nib16,
            self.esc,
            self.meta,
            self.dict15,
            self.raw64,
            self.tail,
        )
        if lo32 is None or nib16 is None or esc is None or meta is None or dict15 is None:
            raise RuntimeError("SplitZipArray has been released")
        flat = sz_unpack(lo32, nib16, esc, meta, dict15, raw64, self.esc_cap)
        if tail is not None:
            flat = mx.concatenate([flat, tail])
        return flat.view(mx.bfloat16).reshape(self.shape)

    def release(self) -> None:
        self.dict15 = self.lo32 = self.nib16 = self.esc = self.meta = self.raw64 = self.tail = None


def _is_candidate(obj: Any) -> bool:
    try:
        import mlx.core as mx
    except ImportError:
        return False

    return (
        isinstance(obj, mx.array)
        and obj.dtype == mx.bfloat16
        and int(obj.nbytes) >= MIN_ARRAY_BYTES
        and int(obj.size) >= PAGE_ELEMS
    )


class SplitZipCodec:
    """Per-layer cached codebooks + admission gate (``top15_cov >= 99.7%`` and ``>= 1.30x`` net shrink)."""

    def __init__(self, *, min_cov: float = MIN_TOP15_COV, min_shrink: float = MIN_NET_SHRINK) -> None:
        if isinstance(min_cov, bool) or not isinstance(min_cov, (int, float)):
            raise ValueError(f"min_cov must be a finite float in [0.0, 1.0], got {min_cov!r}")
        if isinstance(min_shrink, bool) or not isinstance(min_shrink, (int, float)):
            raise ValueError(f"min_shrink must be a finite float > 0.0, got {min_shrink!r}")
        cov_f = float(min_cov)
        shrink_f = float(min_shrink)
        if not math.isfinite(cov_f) or cov_f < 0.0 or cov_f > 1.0:
            raise ValueError(f"min_cov must be a finite float in [0.0, 1.0], got {min_cov!r}")
        if not math.isfinite(shrink_f) or shrink_f <= 0.0:
            raise ValueError(f"min_shrink must be a finite float > 0.0, got {min_shrink!r}")
        self.min_cov = cov_f
        self.min_shrink = shrink_f
        self._lock = threading.RLock()
        self._books: dict[Any, tuple[np.ndarray, int]] = {}
        self.stats: dict[str, int] = {
            "arrays_seen": 0,
            "arrays_compressed": 0,
            "arrays_rejected_cov": 0,
            "arrays_rejected_shrink": 0,
            "raw_pages": 0,
            "bytes_in": 0,
            "bytes_out": 0,
        }

    def stats_snapshot(self) -> dict[str, int]:
        """Return a thread-safe copy of codec statistics."""
        with self._lock:
            return {k: int(v) for k, v in self.stats.items()}

    def _book_for(
        self,
        key: Any,
        full_u16: Any,
        *,
        rebuild: bool,
        batch_books: dict[Any, tuple[np.ndarray, int]] | None = None,
    ) -> tuple[np.ndarray, int, bool]:
        """Return ``(dict15, C, fresh)`` without prematurely mutating persistent ``_books``."""
        if not rebuild:
            if key in self._books:
                return (*self._books[key], False)
            if batch_books is not None and key in batch_books:
                return (*batch_books[key], False)
        dict15, cov = build_codebook(np.asarray(full_u16))
        cap = choose_esc_cap(cov)
        if batch_books is not None and not rebuild:
            batch_books[key] = (dict15, cap)
        return dict15, cap, True

    def _pack(
        self,
        key: Any,
        x_u16: Any,
        *,
        rebuild: bool = False,
        cap: int | None = None,
        dict15_override: np.ndarray | None = None,
        batch_books: dict[Any, tuple[np.ndarray, int]] | None = None,
    ) -> dict[str, Any]:
        import mlx.core as mx

        pages = int(x_u16.size) // PAGE_ELEMS
        full = x_u16[: pages * PAGE_ELEMS]
        if dict15_override is not None:
            dict15 = dict15_override
            book_cap = ESC_CAPS[1] if cap is None else cap
            fresh = True
        else:
            dict15, book_cap, fresh = self._book_for(key, full, rebuild=rebuild, batch_books=batch_books)
        eff_cap = book_cap if cap is None else cap
        d_mx = mx.array(dict15)
        lo32, nib16, esc, n_esc = sz_pack(full, d_mx, eff_cap)
        return {
            "cap": eff_cap,
            "fresh": fresh,
            "pages": pages,
            "dict_np": dict15,
            "dict": d_mx,
            "full": full,
            "lo32": lo32,
            "nib16": nib16,
            "esc": esc,
            "n_esc": n_esc,
        }

    def compress(self, items: Sequence[tuple[Any, Any]]) -> list[SplitZipArray | None]:
        """Compress ``(key, bf16 mx.array)`` items; ``None`` marks an array rejected by the gate (store it raw).

        All packs are dispatched first and synchronised once, so there is no per-layer host sync.
        """
        if not items:
            return []
        import mlx.core as mx

        for _, arr in items:
            if not isinstance(arr, mx.array) or arr.dtype != mx.bfloat16:
                raise ValueError(f"SplitZipCodec.compress expects bfloat16 mx.array, got {type(arr).__name__}")
            if int(arr.size) < PAGE_ELEMS:
                raise ValueError(f"SplitZipCodec.compress requires >= {PAGE_ELEMS} elements, got {int(arr.size)}")

        with self._lock:
            jobs = []
            batch_books: dict[Any, tuple[np.ndarray, int]] = {}
            for key, arr in items:
                self.stats["arrays_seen"] += 1
                self.stats["bytes_in"] += int(arr.nbytes)
                x_u16 = mx.contiguous(arr).reshape(-1).view(mx.uint16)
                jobs.append((key, arr, x_u16, self._pack(key, x_u16, batch_books=batch_books)))
            mx.eval([j[3][name] for j in jobs for name in ("lo32", "nib16", "esc", "n_esc")])
            out: list[SplitZipArray | None] = []
            to_detach: list[Any] = []
            for key, arr, x_u16, packed in jobs:
                z, reason = self._finish(arr, x_u16, packed)
                if z is None and not packed["fresh"]:
                    # The cached codebook may have gone stale: rebuild from this array once before rejecting.
                    packed = self._pack(key, x_u16, rebuild=True)
                    mx.eval([packed[name] for name in ("lo32", "nib16", "esc", "n_esc")])
                    z, reason = self._finish(arr, x_u16, packed)
                if z is None and reason == "shrink" and packed["cap"] == ESC_CAPS[0]:
                    # One overflowing C=64 page costs a whole 32 KiB RAW page and sinks a small array below the shrink
                    # gate; C=96 absorbs the tail. Remember the wider cap for later chunks of this layer.
                    packed = self._pack(key, x_u16, cap=ESC_CAPS[1], dict15_override=packed["dict_np"])
                    mx.eval([packed[name] for name in ("lo32", "nib16", "esc", "n_esc")])
                    z, reason = self._finish(arr, x_u16, packed)
                if z is None:
                    self.stats[f"arrays_rejected_{reason}"] += 1
                else:
                    # Commit the winning codebook only on acceptance so rejected outliers never poison `_books`.
                    self._books[key] = (packed["dict_np"], packed["cap"])
                    self.stats["arrays_compressed"] += 1
                    self.stats["bytes_out"] += z.nbytes
                    if z.raw64 is not None:
                        to_detach.append(z.raw64)
                    if z.tail is not None:
                        to_detach.append(z.tail)
                out.append(z)
            # Materialize any RAW-page gathers and detached odd tails in one batched eval so no `SplitZipArray`
            # retains an unevaluated graph or zero-copy slice reference to the full uncompressed `x_u16` buffer.
            if to_detach:
                mx.eval(to_detach)
            return out

    def _finish(self, arr: Any, x_u16: Any, packed: dict[str, Any]) -> tuple[SplitZipArray | None, str]:
        import mlx.core as mx

        cap, pages = packed["cap"], packed["pages"]
        n_esc = np.asarray(packed["n_esc"])
        cov = 1.0 - float(n_esc.sum(dtype=np.uint64)) / float(pages * PAGE_ELEMS)
        if cov < self.min_cov:
            return None, "cov"
        meta_np, raw_idx = finalize_meta(n_esc, cap)
        raw64 = None
        if raw_idx.size:
            raw_pages = packed["full"].reshape(pages, PAGE_ELEMS)[mx.array(raw_idx.astype(np.uint32))]
            raw64 = raw_pages.reshape(-1).view(mx.uint64)
        tail_n = int(x_u16.size) - pages * PAGE_ELEMS
        # Detach odd tail into its own minimal Metal allocation (a bare slice aliases the entire `x_u16` buffer).
        tail = mx.bitwise_or(x_u16[pages * PAGE_ELEMS :], mx.array(0, dtype=mx.uint16)) if tail_n else None
        z = SplitZipArray(
            shape=tuple(int(s) for s in arr.shape),
            esc_cap=cap,
            pages=pages,
            dict15=packed["dict"],
            lo32=packed["lo32"],
            nib16=packed["nib16"],
            esc=packed["esc"],
            meta=mx.array(meta_np),
            raw64=raw64,
            tail=tail,
        )
        if float(arr.nbytes) / float(z.nbytes) < self.min_shrink:
            return None, "shrink"
        self.stats["raw_pages"] += int(raw_idx.size)
        return z, ""


def compress_payload(payload: Any, codec: SplitZipCodec) -> Any:
    """Return ``payload`` with every eligible BF16 leaf replaced by a `SplitZipArray`; untouched leaves keep identity.

    Only exact ``tuple`` / ``list`` / ``dict`` containers are walked; any other object (e.g. ``SparsePrefixPagesChunk``)
    is opaque and returned as-is, and non-BF16 leaves (quantized ``uint32`` tuples, small scales) are never touched.
    """
    leaves: list[tuple[tuple[Any, ...], Any]] = []

    def collect(obj: Any, path: tuple[Any, ...]) -> None:
        if type(obj) in (tuple, list):
            for idx, item in enumerate(obj):
                collect(item, (*path, idx))
        elif type(obj) is dict:
            for k, item in obj.items():
                collect(item, (*path, k))
        elif _is_candidate(obj):
            leaves.append((path, obj))

    collect(payload, ())
    if not leaves:
        return payload
    results = iter(codec.compress(leaves))

    return _map_leaves(payload, lambda leaf: leaf if (res := next(results)) is None else res, _is_candidate)


def hydrate_payload(payload: Any) -> Any:
    """Inverse of `compress_payload`: expand every `SplitZipArray` leaf back to its BF16 ``mx.array`` (lazy)."""
    return _map_leaves(payload, SplitZipArray.hydrate, lambda leaf: isinstance(leaf, SplitZipArray))


def _map_leaves(obj: Any, fn: Any, is_leaf: Any) -> Any:
    """Apply ``fn`` to leaves selected by ``is_leaf`` inside exact tuple/list/dict containers (traversal order).

    A container whose children are all unchanged is returned as the same object, so untouched sub-trees (quantized
    tuples, opaque chunks) keep their identity and a payload with no compressed leaf costs nothing to hydrate.
    """
    if is_leaf(obj):
        return fn(obj)
    if type(obj) in (tuple, list):
        mapped = [_map_leaves(item, fn, is_leaf) for item in obj]
        return obj if all(m is o for m, o in zip(mapped, obj, strict=True)) else type(obj)(mapped)
    if type(obj) is dict:
        mapped_d = {k: _map_leaves(v, fn, is_leaf) for k, v in obj.items()}
        return obj if all(mapped_d[k] is v for k, v in obj.items()) else mapped_d
    return obj
