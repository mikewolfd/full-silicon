"""Part B (`fs-0rb0`): Two-class UMA `filecache_min` cap, stepped-fill planner, and Darwin `mlock` arena.

Formal & hardware invariants:
1. Backed by `lean4_tiered_serving_quant` Thm 1 (`fast_codecs.two_class_uma_filecache_cap` and
   `fast_codecs.advise_tiered_uma_and_offload`):
   - Separates anonymous pinned caps (`anonFootprintCap = min(ws, phys - max(2/5*phys, f_min + head_os))`)
     from clean file-backed `mmap` caps (`residentMmapCap = min(ws, 7/10*phys)`).
   - Enforces `CompressorSafe`: `m_anon + m_app + f_min <= phys`.
   - Supports `1.5 GiB` stepped-fill arena growth crediting `unfilled_chunk_gb`
     (`steppedFillHeadroom = avail + unfilled - step >= floor`).
2. Darwin `sysctl` unit safety: reads `hw.memsize` (bytes), `vm.pagesize` (16384 B on Apple Silicon),
   and `vm.vm_page_filecache_min` (PAGES, multiplied by `page_size` -> bytes) and cross-checks
   against `fast_shared.runtime_lessons.sample_host_memory()`.
3. Hard Kill-List boundaries:
   - ASMO Row 42 (`fs-l9jf`/`fs-dti9`) & FMA `#20` (`W7202049560`): never apply SSD LRU offload
     to `<= 17 GiB` resident-fitting models; always fail closed if `arena_slots < k * L`.
4. Darwin `mlock`/`munlock` safety: allocates `16 KiB` page-aligned anonymous slabs via
   `mmap.mmap(-1, nbytes)`, faults pages, locks via `libSystem.B.dylib` `mlock()`, exposes
   zero-copy `16 KiB`-aligned slot addresses for `ExpertsSidecarReader.read_expert_into_addr`,
   and guarantees exception-safe `munlock()` + `close()` teardown in `finally:`.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
import errno
from fractions import Fraction
import math
import mmap
import os
import sys
import threading
from typing import Any, Iterator

from .experts_sidecar import (
    DEFAULT_PAGE_SIZE,
    _eval_tiered_ssd_moe_overlap_phase,
    _to_exact_fraction_stdlib,
    _to_exact_int_stdlib,
    align_up,
)

BYTES_PER_GIB: int = 1 << 30
_DECIMAL_GB: int = 1_000_000_000
MIN_SSD_OFFLOAD_MODEL_GB: float = 17.0  # ASMO Row 42 / FMA #20 resident-fit cutoff (24 GB+ Macs)
DEFAULT_STEP_GB: Fraction = Fraction(3, 2)  # 1.5 GiB stepped fill
DEFAULT_MIN_STEP_FLOOR_GB: Fraction = Fraction(5, 2)  # 2.5 GiB min headroom floor
_CANONICAL_TWO_CAP_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)


def _is_bool_like(x: Any) -> bool:
    return isinstance(x, bool) or (type(x).__module__ == "numpy" and type(x).__name__ == "bool_")


def _is_int_like(x: Any) -> bool:
    if _is_bool_like(x):
        return False
    if isinstance(x, int):
        return True
    if type(x).__module__ == "numpy" and hasattr(x, "item"):
        val = x.item()
        return isinstance(val, int) and not isinstance(val, bool)
    return False


def _load_fast_codecs_uma_theorems() -> tuple[Any | None, Any | None]:
    """Lazily import `two_class_uma_filecache_cap` and `two_cap_uma_ceilings` from `fast_codecs.theorems`.

    Never imports `fast_codecs.knob_advisor` or `numpy` eagerly, and respects test disabling via
    `sys.modules['fast_codecs'] = None` or `sys.modules['fast_codecs.theorems'] = None`.
    """
    if "fast_codecs" in sys.modules and sys.modules["fast_codecs"] is None:
        return None, None
    if "fast_codecs.theorems" in sys.modules and sys.modules["fast_codecs.theorems"] is None:
        return None, None
    try:
        from fast_codecs.theorems import two_cap_uma_ceilings, two_class_uma_filecache_cap
    except (ImportError, AttributeError):
        return None, None
    return two_class_uma_filecache_cap, two_cap_uma_ceilings


def _stdlib_two_cap_ceiling_bytes(host_mem_bytes: int, uma_ceiling_fraction: float = 0.78) -> int:
    """Pure-stdlib Two-Cap ceiling `min(wiredPolicyBytes, decimal_cap)` matching `runtime_lessons`."""
    hb = int(host_mem_bytes)
    if hb <= 0:
        return 0
    gb_f = float(hb) / float(BYTES_PER_GIB)
    rounded = int(round(gb_f))
    if rounded > 0 and abs(gb_f - float(rounded)) <= 0.15:
        bucket_gb = rounded
    else:
        bucket_gb = max(1, int(gb_f))
    cap_basis = bucket_gb * _DECIMAL_GB
    ceil_bps = round(max(0.25, min(0.95, float(uma_ceiling_fraction))) * 10_000)
    decimal_cap = (cap_basis * ceil_bps) // 10_000
    gib_bytes = bucket_gb << 30
    if bucket_gb <= 24:
        wired_cap = (gib_bytes * 72) // 100
    elif bucket_gb >= 48:
        wired_cap = (gib_bytes * 75) // 100
    else:
        wired_cap = (gib_bytes * (552 + bucket_gb)) // 800
    return min(wired_cap, decimal_cap) if wired_cap > 0 else decimal_cap


def _read_env_safe_wired_limit_bytes() -> int | None:
    """Read optional per-process `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` cap (stdlib-safe)."""
    try:
        from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

        val = safe_wired_limit_bytes_from_env()
        return int(val) if val is not None and int(val) > 0 else None
    except ImportError:
        raw = os.environ.get("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", "").strip()
        if not raw:
            return None
        try:
            val_i = int(raw)
        except ValueError:
            return None
        return val_i if val_i > 0 else None


def _stdlib_recommended_safe_wired_limit_bytes(
    host_mem_bytes: int,
    *,
    respect_env: bool = True,
) -> int:
    """Conservative wired ceiling delegating lazily to `runtime_lessons.resolve_safe_wired_limit_bytes`."""
    hb = int(host_mem_bytes)
    if hb <= 0:
        return 0
    try:
        from fast_shared.runtime_lessons import resolve_safe_wired_limit_bytes
    except ImportError:
        resolve_safe_wired_limit_bytes = None  # type: ignore[assignment]
    if resolve_safe_wired_limit_bytes is not None:
        val = resolve_safe_wired_limit_bytes(
            host_bytes=hb, rec_max_bytes=0, respect_env=respect_env
        )
        if val is not None and int(val) > 0:
            return int(val)
    gb_f = float(hb) / float(BYTES_PER_GIB)
    if gb_f <= 24.0:
        cap = (hb * 72) // 100
    elif gb_f >= 48.0:
        cap = (hb * 75) // 100
    else:
        frac = 0.72 + 0.03 * ((gb_f - 24.0) / 24.0)
        cap = int(float(hb) * frac)
    if respect_env:
        env_cap = _read_env_safe_wired_limit_bytes()
        if env_cap is not None:
            cap = min(cap, env_cap)
    return cap


def default_os_headroom_gb(phys_gb: int | float | Fraction) -> Fraction:
    """Bucket-scaled default OS headroom (`2 GiB` on 8 GB, `4 GiB` on 16 GB, `6 GiB` on >= 24 GB)."""
    pf = _to_exact_fraction_stdlib(phys_gb)
    if pf is None or pf <= 0:
        return Fraction(6)
    if pf <= 10:
        return Fraction(2)
    if pf <= 18:
        return Fraction(4)
    return Fraction(6)


def default_min_step_floor_gb(phys_gb: int | float | Fraction) -> Fraction:
    """Bucket-scaled post-`filecache_min` compressor-free step floor (`0.25`/`0.5`/`1.0 GiB`).

    Unlike `DEFAULT_MIN_STEP_FLOOR_GB` (`2.5 GiB`, calibrated for pre-`filecache_min`
    `os_proc_available_memory` stepped-fill planning), live Darwin `compressor_free_available_gib`
    already excludes protected `filecache_min` and compressor credit, so default ring/stack
    creation uses `0.25 GiB` (<= 10 GiB), `0.5 GiB` (<= 24 GiB), or `1.0 GiB` (> 24 GiB).
    """
    pf = _to_exact_fraction_stdlib(phys_gb)
    if pf is None or pf <= 0:
        return Fraction(1, 2)
    if pf <= 10:
        return Fraction(1, 4)
    if pf <= 24:
        return Fraction(1, 2)
    return Fraction(1)


def resolve_resident_fit_threshold_gb(
    host_ram_bytes: int | None = None,
    *,
    kv_reserve_gb: float = 0.28,
    cap_at_row42: bool = False,
) -> float:
    """Compute host-bucket-aware resident-fit weight threshold (GiB) from Two-Cap 78% ceiling.

    Derived from `resolve_two_cap_ceiling_bytes(host_ram_bytes, uma_ceiling_fraction=0.78)`:
    - 8 GB Mac  (`5.76 GiB` binding cap): `~5.48 GiB` (allows 15.5 GiB models to offload)
    - 16 GB Mac (`11.52 GiB` binding cap): `~11.24 GiB` (allows 15.5 GiB models to offload)
    - 24 GB Mac (`17.28 GiB` binding cap): `~17.00 GiB` (exact ASMO Row 42 cutoff)
    - 36 GB Mac (`26.15 GiB` binding cap): `~25.87 GiB`
    - 48 GB Mac (`34.87 GiB` binding cap): `~34.59 GiB`
    When `cap_at_row42=True`, caps at `MIN_SSD_OFFLOAD_MODEL_GB` (`17.0 GiB`) for `>= 24 GB` hosts.
    """
    if host_ram_bytes is None or int(host_ram_bytes) <= 0:
        return MIN_SSD_OFFLOAD_MODEL_GB
    hb = int(host_ram_bytes)
    cap_b = 0
    try:
        from fast_shared.runtime_lessons import resolve_two_cap_ceiling_bytes

        cap_b = int(resolve_two_cap_ceiling_bytes(hb, uma_ceiling_fraction=0.78))
    except Exception:
        cap_b = _stdlib_two_cap_ceiling_bytes(hb, uma_ceiling_fraction=0.78)
    if cap_b <= 0:
        return MIN_SSD_OFFLOAD_MODEL_GB
    cap_gib = float(cap_b) / float(BYTES_PER_GIB)
    threshold = max(1.0, round(cap_gib - float(kv_reserve_gb), 4))
    if cap_at_row42:
        return min(MIN_SSD_OFFLOAD_MODEL_GB, threshold)
    return threshold


def _eval_two_class_uma_stdlib(
    phys_gb: int | float | Fraction,
    working_set_gb: int | float | Fraction,
    filecache_min_gb: int | float | Fraction,
    os_headroom_gb: int | float | Fraction,
    *,
    anon_footprint_gb: int | float | Fraction,
    app_footprint_gb: int | float | Fraction = 0,
    avail_gb: int | float | Fraction | None = None,
    unfilled_chunk_gb: int | float | Fraction = 0,
    step_gb: int | float | Fraction = 0,
    min_step_floor_gb: int | float | Fraction = 0,
) -> dict[str, Any]:
    """Pure-stdlib exact-`Fraction` `two_class_uma_filecache_cap` with `max(0, anon_limit)` clamping."""
    tid = "two_class_uma_filecache_cap"
    thm = "lean4_tiered_serving_quant.thm1_two_class_uma_filecache_and_stepped_fill"
    phys = _to_exact_fraction_stdlib(phys_gb)
    ws = _to_exact_fraction_stdlib(working_set_gb)
    fmin = _to_exact_fraction_stdlib(filecache_min_gb)
    head_os = _to_exact_fraction_stdlib(os_headroom_gb)
    m_anon = _to_exact_fraction_stdlib(anon_footprint_gb)
    m_app = _to_exact_fraction_stdlib(app_footprint_gb)
    avail = None if avail_gb is None else _to_exact_fraction_stdlib(avail_gb)
    unfilled = _to_exact_fraction_stdlib(unfilled_chunk_gb)
    step = _to_exact_fraction_stdlib(step_gb)
    floor = _to_exact_fraction_stdlib(min_step_floor_gb)
    if (
        None in (phys, ws, fmin, head_os, m_anon, m_app, unfilled, step, floor)
        or (avail_gb is not None and (avail is None or avail < 0))
        or phys <= 0
        or ws <= 0
        or fmin < 0
        or head_os < 0
        or m_anon < 0
        or m_app < 0
        or unfilled < 0
        or step < 0
        or floor < 0
    ):
        return {
            "theorem_id": tid,
            "status": "YELLOW",
            "in_regime": False,
            "provenance": "PROVED_LEAN",
            "lean_theorem": thm,
            "formula": "m_anon <= anonFootprintCap and m_anon + m_app + f_min <= phys",
            "reason": "[OUT_OF_REGIME] Require finite phys,ws > 0 and non-negative memory/availability/step quantities.",
            "details": {},
            "source": "local_stdlib_fallback",
        }
    assert phys is not None and ws is not None and fmin is not None and head_os is not None
    assert m_anon is not None and m_app is not None and unfilled is not None and step is not None and floor is not None

    mmap_limit = max(Fraction(0), phys - Fraction(3, 10) * phys)
    resident_mmap_cap = ws if ws <= mmap_limit else mmap_limit
    os_share = Fraction(2, 5) * phys
    floor_sum = fmin + head_os
    anon_reserve = os_share if os_share >= floor_sum else floor_sum
    anon_limit = max(Fraction(0), phys - anon_reserve)
    anon_cap = ws if ws <= anon_limit else anon_limit
    compressor_limit = max(Fraction(0), phys - m_app - fmin)
    binding_cap = anon_cap if anon_cap <= compressor_limit else compressor_limit
    compressor_safe = (m_anon + m_app + fmin) <= phys
    strict_sep = anon_cap < resident_mmap_cap
    cap_margin = binding_cap - m_anon

    det: dict[str, Any] = {
        "phys_gb": float(phys),
        "working_set_gb": float(ws),
        "filecache_min_gb": float(fmin),
        "os_headroom_gb": float(head_os),
        "anon_footprint_gb": float(m_anon),
        "app_footprint_gb": float(m_app),
        "resident_mmap_cap_gb": float(resident_mmap_cap),
        "resident_mmap_cap_exact": f"{resident_mmap_cap.numerator}/{resident_mmap_cap.denominator}",
        "anon_footprint_cap_gb": float(anon_cap),
        "anon_footprint_cap_exact": f"{anon_cap.numerator}/{anon_cap.denominator}",
        "binding_anon_cap_gb": float(binding_cap),
        "strict_cap_separation": strict_sep,
        "compressor_safe": compressor_safe,
        "compressor_margin_gb": float(phys - (m_anon + m_app + fmin)),
        "app_within_headroom": m_app <= head_os,
        "policy_scope": (
            "tiered_offload_filecache_reserve: conservative 60% anon / 70% mmap caps protect OS file cache "
            "during out-of-core SSD streaming; use two_cap_uma_ceilings for 72-80% fully-resident budgets."
        ),
        "unit_note": "All inputs use binary GiB (1024^3 bytes).",
    }

    if avail is not None:
        raw_headroom = avail - step
        stepped_headroom = avail + unfilled - step
        step_margin = stepped_headroom - floor
        det.update(
            {
                "avail_gb": float(avail),
                "unfilled_chunk_gb": float(unfilled),
                "step_gb": float(step),
                "min_step_floor_gb": float(floor),
                "raw_fill_headroom_gb": float(raw_headroom),
                "stepped_fill_headroom_gb": float(stepped_headroom),
                "stepped_fill_headroom_exact": f"{stepped_headroom.numerator}/{stepped_headroom.denominator}",
                "stepped_fill_clears_floor": stepped_headroom >= floor,
                "stepped_fill_rescues_raw": (raw_headroom < floor) and (stepped_headroom >= floor),
            }
        )
        if step_margin <= 0 and step_margin < cap_margin:
            status = "RED" if step_margin < 0 else "YELLOW"
            reason = (
                f"Stepped-fill headroom {float(stepped_headroom):.3f} GB falls below floor {float(floor):.3f} GB."
                if step_margin < 0
                else "Stepped-fill sits exactly on floor."
            )
            return {
                "theorem_id": tid,
                "status": status,
                "margin": float(step_margin),
                "value": float(stepped_headroom),
                "threshold": float(floor),
                "in_regime": True,
                "provenance": "EXACT_ANALYTIC",
                "lean_theorem": None,
                "formula": f"steppedFillHeadroom({float(stepped_headroom):.4g}) - floor({float(floor):.4g}) = {float(step_margin):+.4g} GB",
                "reason": reason,
                "details": det,
                "source": "local_stdlib_fallback",
            }

    if cap_margin > 0 and compressor_safe:
        status = "GREEN"
        reason = (
            f"Tiered-offload anonymous footprint {float(m_anon):.3f} GB fits strictly under "
            f"file-cache-safe cap {float(binding_cap):.3f} GB (CompressorSafe=True; mmap cap={float(resident_mmap_cap):.3f} GB)."
        )
    elif cap_margin < 0 or not compressor_safe:
        status = "RED"
        reason = (
            f"Tiered-offload anonymous footprint {float(m_anon):.3f} GB breaches file-cache-safe cap "
            f"{float(binding_cap):.3f} GB (CompressorSafe={compressor_safe}; file-cache floor={float(fmin):.3f} GB)."
        )
    else:
        status = "YELLOW"
        reason = (
            f"Tiered-offload anonymous footprint {float(m_anon):.3f} GB sits exactly on cap "
            f"{float(binding_cap):.3f} GB (CompressorSafe={compressor_safe})."
        )
    return {
        "theorem_id": tid,
        "status": status,
        "margin": float(cap_margin),
        "value": float(m_anon),
        "threshold": float(binding_cap),
        "in_regime": True,
        "provenance": "PROVED_LEAN",
        "lean_theorem": thm,
        "formula": f"binding_anon_cap({binding_cap.numerator}/{binding_cap.denominator}) - m_anon({m_anon.numerator}/{m_anon.denominator}) = {float(cap_margin):+.4g} GB",
        "reason": reason,
        "details": det,
        "source": "local_stdlib_fallback",
    }


class ArenaBudgetError(RuntimeError):
    """Raised when an arena growth step breaches two-class UMA caps or stepped-fill floors."""


def _load_libc() -> ctypes.CDLL | None:
    try:
        lib_path = "/usr/lib/libSystem.B.dylib" if sys.platform == "darwin" else None
        lib = ctypes.CDLL(lib_path, use_errno=True)
        lib.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mlock.restype = ctypes.c_int
        lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.munlock.restype = ctypes.c_int
        if sys.platform == "darwin":
            lib.sysctlbyname.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.sysctlbyname.restype = ctypes.c_int
        return lib
    except (OSError, AttributeError):
        return None


_LIBC = _load_libc()


def _darwin_sysctl_int(name: bytes) -> int | None:
    """Read an integer Darwin `sysctl` value (handles both 4-byte int32 and 8-byte int64)."""
    if sys.platform != "darwin" or _LIBC is None:
        return None
    size = ctypes.c_size_t(0)
    if _LIBC.sysctlbyname(name, None, ctypes.byref(size), None, 0) != 0:
        return None
    if size.value == 8:
        val64 = ctypes.c_uint64(0)
        sz = ctypes.c_size_t(8)
        if _LIBC.sysctlbyname(name, ctypes.byref(val64), ctypes.byref(sz), None, 0) != 0:
            return None
        return int(val64.value)
    if size.value == 4:
        val32 = ctypes.c_uint32(0)
        sz = ctypes.c_size_t(4)
        if _LIBC.sysctlbyname(name, ctypes.byref(val32), ctypes.byref(sz), None, 0) != 0:
            return None
        return int(val32.value)
    return None


def _to_exact_frac(x: int | float | Fraction) -> Fraction:
    if _is_bool_like(x):
        raise ValueError(f"Expected numeric value, got bool {x!r}")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    f = float(x)
    if not math.isfinite(f):
        raise ValueError(f"Expected finite numeric value, got {x!r}")
    return Fraction(str(f))


@dataclass(frozen=True)
class HostUmaProfile:
    """Host or simulated Apple Silicon unified-memory profile with exact `filecache_min` units."""

    platform: str
    phys_bytes: int
    page_size_bytes: int
    filecache_min_pages: int
    filecache_min_bytes: int
    available_bytes: int
    healthy_bytes: int
    phys_footprint_bytes: int
    wired_bytes: int | None
    swap_used_mib: float | None
    pressure_level: str
    source: str
    runtime_lessons_filecache_min_bytes: int | None = None
    filecache_min_matches_runtime_lessons: bool | None = None
    compressor_free_available_bytes: int | None = None
    vm_swapouts: int | None = None
    global_user_wire_limit_bytes: int | None = None
    internal_pages: int = 0
    _exact_phys_gib: Fraction | None = None
    _exact_filecache_min_gib: Fraction | None = None
    _exact_available_gib: Fraction | None = None

    @property
    def phys_gib(self) -> Fraction:
        return (
            self._exact_phys_gib
            if self._exact_phys_gib is not None
            else Fraction(self.phys_bytes, BYTES_PER_GIB)
        )

    @property
    def filecache_min_gib(self) -> Fraction:
        return (
            self._exact_filecache_min_gib
            if self._exact_filecache_min_gib is not None
            else Fraction(self.filecache_min_bytes, BYTES_PER_GIB)
        )

    @property
    def available_gib(self) -> Fraction:
        return (
            self._exact_available_gib
            if self._exact_available_gib is not None
            else Fraction(self.available_bytes, BYTES_PER_GIB)
        )

    @property
    def compressor_free_available_gib(self) -> Fraction:
        if self.compressor_free_available_bytes is not None:
            if (
                self._exact_available_gib is not None
                and self.compressor_free_available_bytes == self.available_bytes
            ):
                return self._exact_available_gib
            return Fraction(max(0, int(self.compressor_free_available_bytes)), BYTES_PER_GIB)
        return self.available_gib

    @property
    def phys_footprint_gib(self) -> Fraction:
        return Fraction(self.phys_footprint_bytes, BYTES_PER_GIB)

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        d["phys_gib"] = float(self.phys_gib)
        d["filecache_min_gib"] = float(self.filecache_min_gib)
        d["available_gib"] = float(self.available_gib)
        d["compressor_free_available_gib"] = float(self.compressor_free_available_gib)
        return d


def _read_linux_proc_meminfo() -> tuple[int, int]:
    """Read `(phys_bytes, avail_bytes)` on Linux from `/proc/meminfo` or `os.sysconf`."""
    mem_total_b = 0
    mem_avail_b = 0
    mem_free_b = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_total_b = int(parts[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_avail_b = int(parts[1]) * 1024
                elif line.startswith("MemFree:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_free_b = int(parts[1]) * 1024
    except OSError:
        pass
    if mem_total_b <= 0:
        try:
            ps = int(os.sysconf("SC_PAGE_SIZE"))
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            if ps > 0 and pages > 0:
                mem_total_b = pages * ps
        except (ValueError, OSError, AttributeError):
            pass
    if mem_avail_b <= 0:
        try:
            ps = int(os.sysconf("SC_PAGE_SIZE"))
            av_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            if ps > 0 and av_pages > 0:
                mem_avail_b = av_pages * ps
        except (ValueError, OSError, AttributeError):
            pass
    if mem_avail_b <= 0:
        mem_avail_b = mem_free_b if mem_free_b > 0 else (mem_total_b // 2)
    return int(mem_total_b), int(mem_avail_b)


def _sample_host_memory_lazy() -> Any | None:
    try:
        from fast_shared.runtime_lessons import sample_host_memory

        return sample_host_memory()
    except Exception:
        return None


def read_darwin_uma_profile() -> HostUmaProfile:
    """Read live Darwin `sysctl` (`hw.memsize`, `vm.pagesize`, `vm.vm_page_filecache_min * page_size`,
    `vm.global_user_wire_limit`) and Mach `sample_host_memory()`, or Linux `/proc/meminfo`/`sysconf`.
    """
    snap = _sample_host_memory_lazy()
    if sys.platform != "darwin":
        try:
            os_ps = int(os.sysconf("SC_PAGE_SIZE"))
        except (ValueError, OSError, AttributeError):
            os_ps = 4096
        ps = max(4096, int(getattr(snap, "page_size_bytes", 0) or os_ps))
        phys_b = int(getattr(snap, "host_mem_bytes", 0) or 0)
        avail_b = int(getattr(snap, "available_bytes", 0) or 0)
        healthy_b = int(getattr(snap, "healthy_bytes", 0) or 0)
        fmin_b = int(getattr(snap, "file_cache_minimum_bytes", 0) or 0)
        source = "non_darwin_fallback"
        pressure = str(getattr(snap, "pressure_level", "unknown"))
        if phys_b <= 0:
            phys_b, avail_b = _read_linux_proc_meminfo()
            healthy_b = avail_b
            pressure = "normal"
            source = "linux_proc_meminfo"
        elif avail_b <= 0:
            _, avail_b = _read_linux_proc_meminfo()
            healthy_b = avail_b
        return HostUmaProfile(
            platform=sys.platform,
            phys_bytes=phys_b,
            page_size_bytes=ps,
            filecache_min_pages=fmin_b // ps if ps > 0 else 0,
            filecache_min_bytes=fmin_b,
            available_bytes=avail_b,
            healthy_bytes=healthy_b,
            phys_footprint_bytes=int(getattr(snap, "phys_footprint_bytes", 0) or 0),
            wired_bytes=getattr(snap, "wired_bytes", None),
            swap_used_mib=getattr(snap, "swap_used_mib", None),
            pressure_level=pressure,
            source=source,
            runtime_lessons_filecache_min_bytes=fmin_b,
            filecache_min_matches_runtime_lessons=True,
            compressor_free_available_bytes=avail_b,
            vm_swapouts=getattr(snap, "vm_swapouts", None),
            global_user_wire_limit_bytes=None,
            internal_pages=int(getattr(snap, "internal_pages", 0) or 0),
        )

    phys_b = _darwin_sysctl_int(b"hw.memsize")
    page_b = _darwin_sysctl_int(b"vm.pagesize")
    fmin_pages_sysctl = _darwin_sysctl_int(b"vm.vm_page_filecache_min")
    wire_limit_b = _darwin_sysctl_int(b"vm.global_user_wire_limit")
    if wire_limit_b is None or wire_limit_b <= 0:
        wire_limit_b = _darwin_sysctl_int(b"vm.user_wire_limit")

    snap_host_b = int(getattr(snap, "host_mem_bytes", 0) or 0)
    snap_page_b = int(getattr(snap, "page_size_bytes", 0) or DEFAULT_PAGE_SIZE)
    snap_fmin_b = int(getattr(snap, "file_cache_minimum_bytes", 0) or 0)
    if phys_b is None or phys_b <= 0:
        phys_b = snap_host_b
    if page_b is None or page_b <= 0:
        page_b = snap_page_b
    snap_fmin_pages = snap_fmin_b // page_b if page_b > 0 else 0
    if fmin_pages_sysctl is None or fmin_pages_sysctl < 0:
        fmin_pages = snap_fmin_pages
    elif snap_fmin_pages > 0:
        # Take conservative max across both samples so dynamic XNU page updates never under-reserve.
        fmin_pages = max(int(fmin_pages_sysctl), int(snap_fmin_pages))
    else:
        fmin_pages = int(fmin_pages_sysctl)

    # Critical Darwin sysctl unit invariant: `vm.vm_page_filecache_min` is in PAGES, not bytes!
    fmin_bytes = int(fmin_pages) * int(page_b)
    if snap is not None and snap_host_b > 0 and snap_fmin_b > 0:
        sysctl_bytes = int(fmin_pages_sysctl) * int(page_b) if fmin_pages_sysctl is not None else fmin_bytes
        # Verify unit-scale parity (allow normal XNU dynamic jitter between adjacent syscalls,
        # while catching any raw-page vs page*16384 unit bug which is off by 16384x).
        tol = max(64 << 20, snap_fmin_b // 4)
        matches_rl: bool | None = abs(sysctl_bytes - snap_fmin_b) <= tol
    else:
        matches_rl = None

    if snap is not None:
        comp_free_b = (
            max(0, int(snap.free_pages) - max(0, int(snap.speculative_pages)))
            + max(0, int(snap.external_pages) - int(fmin_pages))
            + max(0, int(snap.purgeable_pages))
        ) * int(page_b)
        avail_b = int(snap.available_bytes)
        healthy_b = int(snap.healthy_bytes)
        phys_fp_b = int(snap.phys_footprint_bytes)
        wired_b = snap.wired_bytes
        swap_mib = snap.swap_used_mib
        pressure = str(snap.pressure_level)
        vm_swapouts = getattr(snap, "vm_swapouts", None)
        internal_p = int(snap.internal_pages)
    else:
        comp_free_b = max(0, int(phys_b) - int(fmin_bytes))
        avail_b = comp_free_b
        healthy_b = comp_free_b
        phys_fp_b = 0
        wired_b = None
        swap_mib = None
        pressure = "unknown"
        vm_swapouts = None
        internal_p = 0

    return HostUmaProfile(
        platform=sys.platform,
        phys_bytes=int(phys_b),
        page_size_bytes=int(page_b),
        filecache_min_pages=int(fmin_pages),
        filecache_min_bytes=int(fmin_bytes),
        available_bytes=avail_b,
        healthy_bytes=healthy_b,
        phys_footprint_bytes=phys_fp_b,
        wired_bytes=wired_b,
        swap_used_mib=swap_mib,
        pressure_level=pressure,
        source="darwin_sysctl_and_mach",
        runtime_lessons_filecache_min_bytes=snap_fmin_b if snap is not None else None,
        filecache_min_matches_runtime_lessons=matches_rl,
        compressor_free_available_bytes=int(comp_free_b),
        vm_swapouts=vm_swapouts,
        global_user_wire_limit_bytes=int(wire_limit_b) if wire_limit_b and wire_limit_b > 0 else None,
        internal_pages=internal_p,
    )


def simulated_mac_profile(
    phys_gb: int | float | Fraction,
    filecache_min_gb: int | float | Fraction,
    *,
    available_gb: int | float | Fraction | None = None,
    page_size_bytes: int = DEFAULT_PAGE_SIZE,
    pressure_level: str = "normal",
    wired_bytes: int = 0,
    vm_swapouts: int = 0,
    global_user_wire_limit_bytes: int | None = None,
) -> HostUmaProfile:
    """Create a deterministic simulated Mac profile (`8/16/24/32/36/48/128 GB`) with exact rational caps."""
    phys_f = _to_exact_frac(phys_gb)
    fmin_f = _to_exact_frac(filecache_min_gb)
    if phys_f <= 0 or fmin_f < 0 or page_size_bytes <= 0:
        raise ValueError("Require phys_gb > 0, filecache_min_gb >= 0, page_size_bytes > 0")
    phys_bytes = int(round(phys_f * BYTES_PER_GIB))
    fmin_bytes = int(round(fmin_f * BYTES_PER_GIB))
    fmin_pages = fmin_bytes // page_size_bytes
    avail_f = (phys_f - fmin_f) if available_gb is None else _to_exact_frac(available_gb)
    avail_bytes = max(0, int(round(avail_f * BYTES_PER_GIB)))
    return HostUmaProfile(
        platform="darwin",
        phys_bytes=phys_bytes,
        page_size_bytes=int(page_size_bytes),
        filecache_min_pages=int(fmin_pages),
        filecache_min_bytes=int(fmin_bytes),
        available_bytes=avail_bytes,
        healthy_bytes=avail_bytes,
        phys_footprint_bytes=0,
        wired_bytes=int(wired_bytes),
        swap_used_mib=0.0,
        pressure_level=pressure_level,
        source="simulated",
        compressor_free_available_bytes=avail_bytes,
        vm_swapouts=int(vm_swapouts),
        global_user_wire_limit_bytes=global_user_wire_limit_bytes,
        _exact_phys_gib=phys_f,
        _exact_filecache_min_gib=fmin_f,
        _exact_available_gib=max(Fraction(0), avail_f),
    )


def validate_ssd_offload_policy(
    *,
    working_set_gb: int | float | Fraction,
    k_top: int,
    num_layers: int,
    arena_slots: int,
    enforce_resident_threshold: bool = True,
    min_offload_model_gb: float | None = None,
    host_ram_bytes: int | None = None,
    max_unique_experts_per_layer: int | None = None,
) -> dict[str, Any]:
    """Enforce host-bucket-aware ASMO Row 42 and FMA #20 (`arena_slots >= k*L`) hard boundaries."""
    if not _is_int_like(k_top) or int(k_top) < 1:
        raise ValueError(f"k_top must be an int >= 1, got {k_top!r}")
    if not _is_int_like(num_layers) or int(num_layers) < 1:
        raise ValueError(f"num_layers must be an int >= 1, got {num_layers!r}")
    if not _is_int_like(arena_slots) or int(arena_slots) < 0:
        raise ValueError(f"arena_slots must be a non-negative int, got {arena_slots!r}")
    if max_unique_experts_per_layer is not None and (
        not _is_int_like(max_unique_experts_per_layer) or int(max_unique_experts_per_layer) < 1
    ):
        raise ValueError(
            f"max_unique_experts_per_layer must be an int >= 1, got {max_unique_experts_per_layer!r}"
        )
    if _is_bool_like(working_set_gb):
        raise ValueError(f"working_set_gb must be finite > 0, got {working_set_gb!r}")
    ws_f = float(working_set_gb)
    if not math.isfinite(ws_f) or ws_f <= 0.0:
        raise ValueError(f"working_set_gb must be finite > 0, got {working_set_gb!r}")

    eff_min_gb = (
        float(min_offload_model_gb)
        if min_offload_model_gb is not None
        else resolve_resident_fit_threshold_gb(host_ram_bytes, cap_at_row42=True)
    )
    min_required_slots = int(k_top) * int(num_layers)
    if max_unique_experts_per_layer is not None:
        min_required_slots = max(min_required_slots, int(max_unique_experts_per_layer))
    if int(arena_slots) < min_required_slots:
        raise ValueError(
            f"FMA #20 / W7202049560 violation: arena_slots={arena_slots} < k*L="
            f"{k_top}*{num_layers}={min_required_slots} (causes guaranteed per-token LRU thrash)"
        )
    if enforce_resident_threshold and ws_f <= eff_min_gb:
        raise ValueError(
            f"ASMO Row 42 / FMA #20 violation: working_set_gb={ws_f:.3f} <= "
            f"{eff_min_gb:.2f} GiB resident-fitting threshold; never SSD-offload "
            f"models that fit 100%-resident."
        )
    return {
        "working_set_gb": ws_f,
        "k_top": int(k_top),
        "num_layers": int(num_layers),
        "min_required_slots": min_required_slots,
        "arena_slots": int(arena_slots),
        "min_offload_model_gb": eff_min_gb,
        "eligible_for_ssd_offload": ws_f > eff_min_gb,
    }


@dataclass(frozen=True)
class TwoClassBudgetDecision:
    """Structured two-class UMA residency & stepped-fill verdict backed by `fast_codecs`."""

    status: str
    in_regime: bool
    compressor_safe: bool
    phys_gb: float
    working_set_gb: float
    filecache_min_gb: float
    os_headroom_gb: float
    anon_footprint_gb: float
    app_footprint_gb: float
    resident_mmap_cap_gb: float
    anon_footprint_cap_gb: float
    binding_anon_cap_gb: float
    strict_cap_separation: bool
    compressor_margin_gb: float
    stepped_fill_headroom_gb: float | None
    stepped_fill_clears_floor: bool | None
    stepped_fill_rescues_raw: bool | None
    offload_scope_eligible: bool
    reason: str
    theorem_verdict: dict[str, Any]
    advisor_receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SteppedFillPlan:
    """Multi-step arena growth plan crediting unfilled reservations in `1.5 GiB` steps."""

    approved: bool
    requested_target_anon_gb: float
    planned_anon_gb: float
    binding_anon_cap_gb: float
    step_gb: float
    min_step_floor_gb: float
    steps: tuple[dict[str, Any], ...]
    halted_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TwoClassUmaGovernor:
    """Adaptive two-class UMA budgeter delegating lazily to `fast_codecs.theorems` (with stdlib fallback)."""

    def __init__(
        self,
        profile: HostUmaProfile | None = None,
        *,
        os_headroom_gb: int | float | Fraction | None = None,
        min_step_floor_gb: int | float | Fraction = DEFAULT_MIN_STEP_FLOOR_GB,
        step_gb: int | float | Fraction = DEFAULT_STEP_GB,
        min_offload_model_gb: float | None = None,
        exact_phys_gb: int | float | Fraction | None = None,
        exact_filecache_min_gb: int | float | Fraction | None = None,
    ) -> None:
        self.profile: HostUmaProfile = profile if profile is not None else read_darwin_uma_profile()
        self._phys_gb: int | float | Fraction = (
            exact_phys_gb if exact_phys_gb is not None else self.profile.phys_gib
        )
        self._filecache_min_gb: int | float | Fraction = (
            exact_filecache_min_gb
            if exact_filecache_min_gb is not None
            else self.profile.filecache_min_gib
        )
        self.os_headroom_gb: int | float | Fraction = (
            default_os_headroom_gb(self._phys_gb) if os_headroom_gb is None else os_headroom_gb
        )
        self.min_step_floor_gb = min_step_floor_gb
        self.step_gb = step_gb
        self.min_offload_model_gb = (
            float(min_offload_model_gb)
            if min_offload_model_gb is not None
            else resolve_resident_fit_threshold_gb(self.profile.phys_bytes, cap_at_row42=True)
        )

    @property
    def phys_gb(self) -> int | float | Fraction:
        return self._phys_gb

    @property
    def filecache_min_gb(self) -> int | float | Fraction:
        return self._filecache_min_gb

    def evaluate(
        self,
        *,
        working_set_gb: int | float | Fraction,
        anon_footprint_gb: int | float | Fraction,
        app_footprint_gb: int | float | Fraction = 0,
        os_headroom_gb: int | float | Fraction | None = None,
        filecache_min_gb_override: int | float | Fraction | None = None,
        avail_gb: int | float | Fraction | None = None,
        unfilled_chunk_gb: int | float | Fraction = 0,
        step_gb: int | float | Fraction = 0,
        min_step_floor_gb: int | float | Fraction = 0,
        t_comp: float | None = None,
        t_miss_raw: float | None = None,
        overlap_eta: float = 0.0,
        hit_rate: float | None = None,
        tensor_bytes: list[int] | tuple[int, ...] | None = None,
    ) -> TwoClassBudgetDecision:
        """Evaluate two-class anonymous vs. file-cache caps via lazy `fast_codecs.theorems` + stdlib fallback."""
        head_os = self.os_headroom_gb if os_headroom_gb is None else os_headroom_gb
        eff_fmin = (
            self._filecache_min_gb
            if filecache_min_gb_override is None
            else filecache_min_gb_override
        )
        fc_two_class, fc_two_cap = _load_fast_codecs_uma_theorems()
        v_dict: dict[str, Any] | None = None
        if fc_two_class is not None:
            try:
                uma_v = fc_two_class(
                    self._phys_gb,
                    working_set_gb,
                    eff_fmin,
                    head_os,
                    anon_footprint_gb=anon_footprint_gb,
                    app_footprint_gb=app_footprint_gb,
                    avail_gb=avail_gb,
                    unfilled_chunk_gb=unfilled_chunk_gb,
                    step_gb=step_gb,
                    min_step_floor_gb=min_step_floor_gb,
                )
                cand = uma_v.to_dict()
                # Guard against unclamped negative anon_footprint_cap_gb on 8 GB hosts.
                cand_det = cand.get("details", {})
                if (
                    cand.get("in_regime") is True
                    and (
                        float(cand_det.get("anon_footprint_cap_gb", 0.0)) < 0.0
                        or float(cand_det.get("binding_anon_cap_gb", 0.0)) < 0.0
                    )
                ):
                    v_dict = None
                else:
                    v_dict = cand
            except Exception:
                v_dict = None

        if v_dict is None:
            v_dict = _eval_two_class_uma_stdlib(
                self._phys_gb,
                working_set_gb,
                eff_fmin,
                head_os,
                anon_footprint_gb=anon_footprint_gb,
                app_footprint_gb=app_footprint_gb,
                avail_gb=avail_gb,
                unfilled_chunk_gb=unfilled_chunk_gb,
                step_gb=step_gb,
                min_step_floor_gb=min_step_floor_gb,
            )

        det: dict[str, Any] = v_dict.get("details", {})
        adv: dict[str, Any] = {
            "uma_two_class": v_dict,
            "recommended_anon_cap_gb": det.get("anon_footprint_cap_gb"),
            "recommended_mmap_cap_gb": det.get("resident_mmap_cap_gb"),
            "compressor_safe": bool(det.get("compressor_safe", False)),
            "policy_scope": det.get("policy_scope"),
        }
        if v_dict.get("in_regime"):
            phys_f = _to_exact_fraction_stdlib(self._phys_gb)
            phys_i = (
                int(phys_f.numerator)
                if (phys_f is not None and phys_f.denominator == 1)
                else None
            )
            anon_f = _to_exact_fraction_stdlib(anon_footprint_gb)
            if phys_i is not None and anon_f is not None and phys_i in _CANONICAL_TWO_CAP_BUCKETS_GB:
                # Exact binary GiB -> bytes (1024**3, never decimal 1000**3 which understates by 7.374%).
                peak_bytes = int(anon_f * BYTES_PER_GIB)
                if fc_two_cap is not None:
                    try:
                        adv["resident_non_streaming_ref"] = fc_two_cap(
                            peak_bytes, ram_gb=phys_i
                        ).to_dict()
                    except Exception:
                        pass
                if "resident_non_streaming_ref" not in adv:
                    cap_b = _stdlib_two_cap_ceiling_bytes(phys_i << 30, uma_ceiling_fraction=0.78)
                    margin_b = cap_b - peak_bytes
                    adv["resident_non_streaming_ref"] = {
                        "theorem_id": "two_cap_uma_ceilings",
                        "status": "GREEN" if margin_b > 0 else ("RED" if margin_b < 0 else "YELLOW"),
                        "in_regime": True,
                        "details": {
                            "peak_bytes": peak_bytes,
                            "target_bucket_gb": phys_i,
                            "binding_cap_bytes": cap_b,
                            "target_fits": peak_bytes <= cap_b,
                            "buckets": {
                                f"{phys_i}GB": {
                                    "binding_cap_bytes": cap_b,
                                    "fits_binding": peak_bytes <= cap_b,
                                    "headroom_bytes": margin_b,
                                }
                            },
                        },
                        "source": "local_stdlib_fallback",
                    }

        overall_ok = (v_dict.get("status") != "RED") and bool(v_dict.get("in_regime", False))
        ssd_touched = (
            any(
                x is not None
                for x in (t_comp, t_miss_raw, hit_rate, tensor_bytes)
            )
            or overlap_eta != 0
        )
        if ssd_touched:
            if t_comp is None or t_miss_raw is None or hit_rate is None:
                adv["ssd_moe_offload"] = {
                    "in_regime": False,
                    "status": "YELLOW",
                    "reason": "[OUT_OF_REGIME] Incomplete SSD offload inputs: provide t_comp, t_miss_raw, and hit_rate together.",
                }
                overall_ok = False
            else:
                ssd_d = _eval_tiered_ssd_moe_overlap_phase(
                    t_comp,
                    t_miss_raw,
                    overlap_eta,
                    hit_rate,
                    tensor_bytes=tensor_bytes,
                    page_bytes=self.profile.page_size_bytes,
                )
                adv["ssd_moe_offload"] = ssd_d
                ssd_det = ssd_d.get("details", {})
                adv["critical_hit_rate"] = ssd_det.get("critical_hit_rate")
                adv["compute_bound"] = bool(ssd_det.get("compute_bound", False))
                if "page_amplification_ratio" in ssd_det:
                    adv["contiguous_packing_saving_x"] = ssd_det["page_amplification_ratio"]
                overall_ok = overall_ok and (ssd_d.get("status") != "RED") and bool(
                    ssd_d.get("in_regime", False)
                )

        adv["verdict"] = "WIN" if overall_ok else "KILL"
        adv["provenance"] = str(v_dict.get("provenance", "EXACT_ANALYTIC"))
        adv["theorems"] = [
            t
            for t in (
                v_dict.get("lean_theorem"),
                adv.get("ssd_moe_offload", {}).get("lean_theorem"),
            )
            if t is not None
        ]
        adv["why"] = (
            str(v_dict["reason"])
            if "ssd_moe_offload" not in adv
            else f"{v_dict['reason']} | {adv['ssd_moe_offload']['reason']}"
        )

        return TwoClassBudgetDecision(
            status=str(v_dict["status"]),
            in_regime=bool(v_dict["in_regime"]),
            compressor_safe=bool(det.get("compressor_safe", False)),
            phys_gb=float(det.get("phys_gb", float(self._phys_gb))),
            working_set_gb=float(det.get("working_set_gb", float(working_set_gb))),
            filecache_min_gb=float(det.get("filecache_min_gb", float(eff_fmin))),
            os_headroom_gb=float(det.get("os_headroom_gb", float(head_os))),
            anon_footprint_gb=float(det.get("anon_footprint_gb", float(anon_footprint_gb))),
            app_footprint_gb=float(det.get("app_footprint_gb", float(app_footprint_gb))),
            resident_mmap_cap_gb=float(det.get("resident_mmap_cap_gb", 0.0)),
            anon_footprint_cap_gb=float(det.get("anon_footprint_cap_gb", 0.0)),
            binding_anon_cap_gb=float(det.get("binding_anon_cap_gb", 0.0)),
            strict_cap_separation=bool(det.get("strict_cap_separation", False)),
            compressor_margin_gb=float(det.get("compressor_margin_gb", 0.0)),
            stepped_fill_headroom_gb=(
                float(det["stepped_fill_headroom_gb"])
                if "stepped_fill_headroom_gb" in det
                else None
            ),
            stepped_fill_clears_floor=(
                bool(det["stepped_fill_clears_floor"])
                if "stepped_fill_clears_floor" in det
                else None
            ),
            stepped_fill_rescues_raw=(
                bool(det["stepped_fill_rescues_raw"])
                if "stepped_fill_rescues_raw" in det
                else None
            ),
            offload_scope_eligible=float(working_set_gb) > self.min_offload_model_gb,
            reason=str(v_dict["reason"]),
            theorem_verdict=v_dict,
            advisor_receipt=adv,
        )

    def plan_stepped_fill(
        self,
        *,
        working_set_gb: int | float | Fraction,
        target_anon_gb: int | float | Fraction,
        avail_gb: int | float | Fraction,
        initial_anon_gb: int | float | Fraction = 0,
        unfilled_chunk_gb: int | float | Fraction = 0,
        app_footprint_gb: int | float | Fraction = 0,
        os_headroom_gb: int | float | Fraction | None = None,
        step_gb: int | float | Fraction | None = None,
        min_step_floor_gb: int | float | Fraction | None = None,
    ) -> SteppedFillPlan:
        """Plan stepped arena fills (`1.5 GiB` default), crediting `unfilled_chunk_gb` at every step."""
        s_gb = _to_exact_frac(self.step_gb if step_gb is None else step_gb)
        floor_gb = _to_exact_frac(
            self.min_step_floor_gb if min_step_floor_gb is None else min_step_floor_gb
        )
        cur_anon = _to_exact_frac(initial_anon_gb)
        tgt_anon = _to_exact_frac(target_anon_gb)
        cur_avail = _to_exact_frac(avail_gb)
        cur_unfilled = _to_exact_frac(unfilled_chunk_gb)
        if s_gb <= 0 or tgt_anon < cur_anon or cur_avail < 0 or cur_unfilled < 0:
            raise ValueError("Require step_gb > 0, target_anon_gb >= initial_anon_gb, avail/unfilled >= 0")

        probe = self.evaluate(
            working_set_gb=working_set_gb,
            anon_footprint_gb=cur_anon,
            app_footprint_gb=app_footprint_gb,
            os_headroom_gb=os_headroom_gb,
        )
        binding_cap = probe.binding_anon_cap_gb
        steps_out: list[dict[str, Any]] = []
        halted_reason: str | None = None

        if not probe.in_regime or probe.status == "RED" or not probe.compressor_safe:
            halted_reason = probe.reason

        while halted_reason is None and cur_anon < tgt_anon:
            delta = min(s_gb, tgt_anon - cur_anon)
            next_anon = cur_anon + delta
            dec = self.evaluate(
                working_set_gb=working_set_gb,
                anon_footprint_gb=next_anon,
                app_footprint_gb=app_footprint_gb,
                os_headroom_gb=os_headroom_gb,
                avail_gb=cur_avail,
                unfilled_chunk_gb=cur_unfilled,
                step_gb=delta,
                min_step_floor_gb=floor_gb,
            )
            step_rec = {
                "step_idx": len(steps_out),
                "from_anon_gb": float(cur_anon),
                "to_anon_gb": float(next_anon),
                "delta_gb": float(delta),
                "avail_before_gb": float(cur_avail),
                "unfilled_before_gb": float(cur_unfilled),
                "status": dec.status,
                "compressor_safe": dec.compressor_safe,
                "stepped_fill_headroom_gb": dec.stepped_fill_headroom_gb,
                "stepped_fill_clears_floor": dec.stepped_fill_clears_floor,
                "stepped_fill_rescues_raw": dec.stepped_fill_rescues_raw,
                "reason": dec.reason,
            }
            steps_out.append(step_rec)
            if (
                not dec.in_regime
                or dec.status == "RED"
                or not dec.compressor_safe
                or dec.stepped_fill_clears_floor is False
            ):
                halted_reason = dec.reason
                break
            cur_anon = next_anon
            # Consuming a step draws down pre-reserved unfilled capacity first, then live avail.
            from_unfilled = min(cur_unfilled, delta)
            cur_unfilled -= from_unfilled
            cur_avail = max(Fraction(0), cur_avail - (delta - from_unfilled))

        return SteppedFillPlan(
            approved=(halted_reason is None and cur_anon == tgt_anon),
            requested_target_anon_gb=float(tgt_anon),
            planned_anon_gb=float(cur_anon),
            binding_anon_cap_gb=float(binding_cap),
            step_gb=float(s_gb),
            min_step_floor_gb=float(floor_gb),
            steps=tuple(steps_out),
            halted_reason=halted_reason,
        )


def check_uma_wired_growth_guards(
    governor: TwoClassUmaGovernor,
    *,
    alloc_bytes: int,
    already_allocated_bytes: int,
    baseline_vm_swapouts: int | None,
    require_mlock: bool,
    avail_gb_override: int | float | Fraction | None = None,
) -> tuple[int | float | Fraction, int | float | Fraction | None, HostUmaProfile]:
    """Refresh live Darwin UMA telemetry and enforce pressure, `vm_swapouts`, and wired-limit guards.

    Returns `(eff_avail_gb, refreshed_filecache_min_gb, active_profile)`.
    """
    is_live_darwin = governor.profile.source == "darwin_sysctl_and_mach"
    active_prof = read_darwin_uma_profile() if is_live_darwin else governor.profile

    # 1) Memory pressure guard: never grow wired slabs under warning or critical OS pressure.
    if active_prof.pressure_level in ("warning", "critical"):
        raise ArenaBudgetError(
            f"Host memory pressure is {active_prof.pressure_level!r}; refusing wired allocation (+{alloc_bytes} B)"
        )

    # 2) vm_swapouts delta guard (ASMO Row #206): refuse growth if swapouts increased since baseline.
    if (
        baseline_vm_swapouts is not None
        and active_prof.vm_swapouts is not None
        and active_prof.vm_swapouts > baseline_vm_swapouts
    ):
        delta = active_prof.vm_swapouts - baseline_vm_swapouts
        raise ArenaBudgetError(
            f"Host vm_swapouts increased by +{delta} ({baseline_vm_swapouts} -> {active_prof.vm_swapouts}); "
            f"refusing wired allocation (+{alloc_bytes} B)"
        )

    # 3) Split wired ceiling guard:
    #    (a) Host-wide wired (`vm_statistics64.wire_count * page_size`) vs host-wide safe wired cap
    #        (`min(recommended_safe_wired_limit_bytes(phys, respect_env=False), vm.global_user_wire_limit)`).
    #    (b) Per-process `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` cap vs this process's footprint + alloc
    #        (never compare system-wide kernel+all-apps `wire_count` against a per-process worker cap!).
    if require_mlock and active_prof.phys_bytes > 0:
        if active_prof.wired_bytes is not None:
            host_safe_wired = _stdlib_recommended_safe_wired_limit_bytes(
                active_prof.phys_bytes, respect_env=False
            )
            g_limit = active_prof.global_user_wire_limit_bytes
            if g_limit is not None and g_limit > 0:
                host_wired_cap = min(host_safe_wired, g_limit) if host_safe_wired > 0 else g_limit
            else:
                host_wired_cap = host_safe_wired
            projected_host_wired = int(active_prof.wired_bytes) + int(alloc_bytes)
            if not is_live_darwin:
                projected_host_wired += int(already_allocated_bytes)
            if host_wired_cap > 0 and projected_host_wired > host_wired_cap:
                raise ArenaBudgetError(
                    f"Projected host wired bytes {projected_host_wired} B exceeds safe wired limit "
                    f"{host_wired_cap} B (current wired={active_prof.wired_bytes} B, alloc={alloc_bytes} B)"
                )
        env_proc_cap = _read_env_safe_wired_limit_bytes()
        if env_proc_cap is not None and env_proc_cap > 0:
            proc_base = (
                int(active_prof.phys_footprint_bytes)
                if is_live_darwin
                else int(already_allocated_bytes)
            )
            projected_proc_wired = proc_base + int(alloc_bytes)
            if projected_proc_wired > env_proc_cap:
                raise ArenaBudgetError(
                    f"Projected process wired bytes {projected_proc_wired} B exceeds "
                    f"FAST_WORKER_SAFE_WIRED_LIMIT_BYTES={env_proc_cap} B "
                    f"(proc_base={proc_base} B, alloc={alloc_bytes} B)"
                )

    # 4) Availability gating:
    #    - For `mlock()` (`require_mlock=True`): use strictly compressor-free availability
    #      (never double-count protected filecache_min or compressor credit).
    #    - For unwired anonymous mmap (`require_mlock=False`): use reclaimable `available_gib`.
    if avail_gb_override is not None:
        eff_avail_gb: int | float | Fraction = avail_gb_override
    elif is_live_darwin:
        eff_avail_gb = (
            active_prof.compressor_free_available_gib
            if require_mlock
            else active_prof.available_gib
        )
    else:
        base_avail = (
            active_prof.compressor_free_available_gib
            if require_mlock
            else active_prof.available_gib
        )
        eff_avail_gb = max(
            Fraction(0),
            base_avail - Fraction(already_allocated_bytes, BYTES_PER_GIB),
        )

    refreshed_fmin = active_prof.filecache_min_gib if is_live_darwin else None
    return eff_avail_gb, refreshed_fmin, active_prof


@dataclass
class _WiredChunk:
    mm: mmap.mmap
    addr: int
    nbytes: int
    locked: bool
    slot_start: int
    slot_count: int
    base_offset: int = 0
    raw_nbytes: int = 0


@dataclass(frozen=True)
class ArenaGrowthStep:
    """Receipt for one stepped anonymous `mlock` slab allocation."""

    chunk_index: int
    slot_start: int
    slot_count: int
    alloc_bytes: int
    total_wired_bytes: int
    mlock_active: bool
    budget_status: str
    compressor_safe: bool
    stepped_fill_headroom_gb: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class WiredExpertArena:
    """Exception-safe `16 KiB`-aligned Darwin `mlock`-wired anonymous slab arena with stepped fill.

    Designed so Wave-1 (`fs-0rb0-stream`) can land `ExpertsSidecarReader.read_expert_into_addr`
    inside `with arena.borrow_slot_address(slot_idx) as (addr, nbytes):` (or
    `with arena.borrow_slot(slot_idx) as slot_mv: reader.read_expert_into(..., slot_mv)`)
    with 1 `F_NOCACHE` `pread`, 0 intermediate copies, and borrow-pinned protection against
    concurrent `close()`/`munlock()`.
    """

    def __init__(
        self,
        *,
        slot_bytes: int,
        total_slots: int,
        k_top: int,
        num_layers: int,
        working_set_gb: int | float | Fraction,
        governor: TwoClassUmaGovernor | None = None,
        os_headroom_gb: int | float | Fraction | None = None,
        app_footprint_gb: int | float | Fraction = 0,
        step_bytes: int | None = None,
        min_step_floor_gb: int | float | Fraction = DEFAULT_MIN_STEP_FLOOR_GB,
        base_anon_bytes: int = 0,
        require_mlock: bool = True,
        enforce_resident_threshold: bool = True,
        page_size: int | None = None,
    ) -> None:
        if not _is_int_like(slot_bytes) or int(slot_bytes) <= 0:
            raise ValueError(f"slot_bytes must be a positive int, got {slot_bytes!r}")
        if not _is_int_like(base_anon_bytes) or int(base_anon_bytes) < 0:
            raise ValueError(f"base_anon_bytes must be a non-negative int, got {base_anon_bytes!r}")

        self.governor: TwoClassUmaGovernor = (
            governor if governor is not None else TwoClassUmaGovernor()
        )
        # Hard FMA #20 (`arena_slots >= k * L`) and host-bucket-aware Row 42 boundary.
        self.policy_receipt = validate_ssd_offload_policy(
            working_set_gb=working_set_gb,
            k_top=k_top,
            num_layers=num_layers,
            arena_slots=total_slots,
            enforce_resident_threshold=enforce_resident_threshold,
            host_ram_bytes=self.governor.profile.phys_bytes,
        )
        self.page_size: int = int(
            page_size
            if page_size is not None
            else max(DEFAULT_PAGE_SIZE, int(self.governor.profile.page_size_bytes))
        )
        if self.page_size < 4096 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"invalid page_size={self.page_size}")

        self.aligned_slot_bytes: int = align_up(int(slot_bytes), self.page_size)
        self.total_slots: int = int(total_slots)
        self.k_top: int = int(k_top)
        self.num_layers: int = int(num_layers)
        self.working_set_gb = working_set_gb
        self.os_headroom_gb = os_headroom_gb
        self.app_footprint_gb = app_footprint_gb
        self.min_step_floor_gb = min_step_floor_gb
        self.base_anon_bytes: int = int(base_anon_bytes)
        self.require_mlock: bool = bool(require_mlock)
        self._baseline_vm_swapouts: int | None = self.governor.profile.vm_swapouts

        default_step = int(DEFAULT_STEP_GB * BYTES_PER_GIB)
        req_step = default_step if step_bytes is None else int(step_bytes)
        if req_step < self.aligned_slot_bytes:
            req_step = self.aligned_slot_bytes
        self.step_slots: int = max(1, req_step // self.aligned_slot_bytes)
        self.step_bytes: int = self.step_slots * self.aligned_slot_bytes

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._chunks: list[_WiredChunk] = []
        self._allocated_slots: int = 0
        self._allocated_bytes: int = 0
        self._wired_bytes: int = 0
        self._closing: bool = False
        self._closed: bool = False
        self._active_borrows: int = 0
        self._borrow_owners: dict[int, int] = {}
        self.growth_history: list[ArenaGrowthStep] = []

    @property
    def allocated_slots(self) -> int:
        return self._allocated_slots

    @property
    def allocated_bytes(self) -> int:
        return self._allocated_bytes

    @property
    def wired_bytes(self) -> int:
        return self._wired_bytes

    @property
    def locked_chunks(self) -> int:
        return sum(1 for c in self._chunks if c.locked)

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def unallocated_planned_bytes(self) -> int:
        """Bytes of future planned slots not yet allocated (NEVER credited as `unfilled_chunk_gb`)."""
        remaining_slots = max(0, self.total_slots - self._allocated_slots)
        return remaining_slots * self.aligned_slot_bytes

    def __enter__(self) -> "WiredExpertArena":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def grow_step(
        self,
        *,
        slots_to_add: int | None = None,
        avail_gb: int | float | Fraction | None = None,
        unfilled_chunk_gb: int | float | Fraction | None = None,
        step_gb_override: int | float | Fraction | None = None,
        next_anon_gb_override: int | float | Fraction | None = None,
        app_footprint_gb: int | float | Fraction | None = None,
        min_step_floor_gb: int | float | Fraction | None = None,
    ) -> ArenaGrowthStep:
        """Allocate and `mlock()` one page-aligned slab step if two-class UMA budget approves.

        Fresh `mmap(-1)` allocations have `eff_unfilled_gb = 0` by default (never crediting
        unallocated future slots as phantom free RAM). Callers with pre-reserved unfilled chunk
        reservations whose bytes were already deducted from `avail_gb` pass `unfilled_chunk_gb`
        explicitly.
        """
        with self._lock:
            if self._closed or self._closing:
                raise RuntimeError("WiredExpertArena is closed")
            remaining = self.total_slots - self._allocated_slots
            if remaining <= 0:
                raise ArenaBudgetError(
                    f"arena already at planned capacity ({self.total_slots} slots)"
                )
            n_slots = min(
                remaining,
                self.step_slots if slots_to_add is None else int(slots_to_add),
            )
            if n_slots <= 0:
                raise ValueError(f"slots_to_add must be >= 1, got {slots_to_add!r}")
            alloc_bytes = n_slots * self.aligned_slot_bytes

            eff_step_gb: int | float | Fraction = (
                Fraction(alloc_bytes, BYTES_PER_GIB)
                if step_gb_override is None
                else step_gb_override
            )
            # Bill ALL allocated anonymous slab bytes (locked or unlocked) against `anon_footprint_gb`.
            eff_next_anon_gb: int | float | Fraction = (
                Fraction(self.base_anon_bytes + self._allocated_bytes + alloc_bytes, BYTES_PER_GIB)
                if next_anon_gb_override is None
                else next_anon_gb_override
            )
            # Never fabricate phantom headroom from unallocated future slots: default unfilled = 0.
            eff_unfilled_gb: int | float | Fraction = (
                Fraction(0) if unfilled_chunk_gb is None else unfilled_chunk_gb
            )
            eff_avail_gb, refreshed_fmin_gb, _ = check_uma_wired_growth_guards(
                self.governor,
                alloc_bytes=alloc_bytes,
                already_allocated_bytes=self._allocated_bytes,
                baseline_vm_swapouts=self._baseline_vm_swapouts,
                require_mlock=self.require_mlock,
                avail_gb_override=avail_gb,
            )

            eff_app_gb = self.app_footprint_gb if app_footprint_gb is None else app_footprint_gb
            eff_floor_gb = self.min_step_floor_gb if min_step_floor_gb is None else min_step_floor_gb

            dec = self.governor.evaluate(
                working_set_gb=self.working_set_gb,
                anon_footprint_gb=eff_next_anon_gb,
                app_footprint_gb=eff_app_gb,
                os_headroom_gb=self.os_headroom_gb,
                filecache_min_gb_override=refreshed_fmin_gb,
                avail_gb=eff_avail_gb,
                unfilled_chunk_gb=eff_unfilled_gb,
                step_gb=eff_step_gb,
                min_step_floor_gb=eff_floor_gb,
            )
            if (
                not dec.in_regime
                or dec.status == "RED"
                or not dec.compressor_safe
                or dec.stepped_fill_clears_floor is False
            ):
                raise ArenaBudgetError(
                    f"Two-class UMA governor refused slab growth (+{alloc_bytes} B): {dec.reason}"
                )

            os_page = int(mmap.PAGESIZE)
            need_pad = self.page_size > os_page
            raw_alloc_bytes = alloc_bytes + self.page_size if need_pad else alloc_bytes
            mm = mmap.mmap(-1, raw_alloc_bytes, access=mmap.ACCESS_WRITE)
            locked = False
            addr = 0
            base_offset = 0
            try:
                c_byte = (ctypes.c_char * 1).from_buffer(mm)
                try:
                    base_addr = int(ctypes.addressof(c_byte))
                finally:
                    del c_byte
                base_offset = (
                    (self.page_size - (base_addr % self.page_size)) % self.page_size
                    if need_pad
                    else 0
                )
                addr = base_addr + base_offset
                if addr % self.page_size != 0 or base_offset + alloc_bytes > raw_alloc_bytes:
                    raise RuntimeError(
                        f"anonymous mmap base 0x{addr:x} is not {self.page_size}-byte aligned"
                    )
                # Fault one byte per VM page so physical frames back the slab cleanly before mlock.
                fault_step = min(self.page_size, os_page)
                n_pages = alloc_bytes // fault_step
                mv = memoryview(mm)
                try:
                    mv[base_offset : base_offset + alloc_bytes : fault_step] = bytes(n_pages)
                finally:
                    mv.release()

                if self.require_mlock:
                    if _LIBC is None:
                        raise RuntimeError("libc mlock is unavailable on this host")
                    rc = int(_LIBC.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(alloc_bytes)))
                    if rc != 0:
                        err = ctypes.get_errno()
                        raise OSError(
                            err,
                            f"mlock(addr=0x{addr:x}, len={alloc_bytes}) failed: {os.strerror(err)}",
                        )
                    locked = True
            except BaseException:
                if locked and _LIBC is not None:
                    _LIBC.munlock(ctypes.c_void_p(addr), ctypes.c_size_t(alloc_bytes))
                mm.close()
                raise

            chunk = _WiredChunk(
                mm=mm,
                addr=addr,
                nbytes=alloc_bytes,
                locked=locked,
                slot_start=self._allocated_slots,
                slot_count=n_slots,
                base_offset=base_offset,
                raw_nbytes=raw_alloc_bytes,
            )
            self._chunks.append(chunk)
            self._allocated_slots += n_slots
            self._allocated_bytes += alloc_bytes
            if locked:
                self._wired_bytes += alloc_bytes
            step = ArenaGrowthStep(
                chunk_index=len(self._chunks) - 1,
                slot_start=chunk.slot_start,
                slot_count=chunk.slot_count,
                alloc_bytes=alloc_bytes,
                total_wired_bytes=self._wired_bytes,
                mlock_active=locked,
                budget_status=dec.status,
                compressor_safe=dec.compressor_safe,
                stepped_fill_headroom_gb=dec.stepped_fill_headroom_gb,
            )
            self.growth_history.append(step)
            return step

    def allocate_all(
        self,
        *,
        avail_gb: int | float | Fraction | None = None,
        unfilled_chunk_gb: int | float | Fraction | None = None,
    ) -> list[ArenaGrowthStep]:
        """Grow the arena in configured steps, decrementing explicit `avail_gb`/`unfilled_chunk_gb` per step."""
        cur_avail = None if avail_gb is None else _to_exact_frac(avail_gb)
        cur_unfilled = None if unfilled_chunk_gb is None else _to_exact_frac(unfilled_chunk_gb)
        steps: list[ArenaGrowthStep] = []
        while self._allocated_slots < self.total_slots:
            step = self.grow_step(
                avail_gb=cur_avail,
                unfilled_chunk_gb=cur_unfilled,
            )
            steps.append(step)
            delta = Fraction(step.alloc_bytes, BYTES_PER_GIB)
            if cur_unfilled is not None:
                from_unfilled = min(cur_unfilled, delta)
                cur_unfilled -= from_unfilled
                rem = delta - from_unfilled
            else:
                rem = delta
            if cur_avail is not None:
                cur_avail = max(Fraction(0), cur_avail - rem)
        return steps

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "page_size": self.page_size,
                "aligned_slot_bytes": self.aligned_slot_bytes,
                "total_slots": self.total_slots,
                "allocated_slots": self._allocated_slots,
                "allocated_bytes": self._allocated_bytes,
                "k_top": self.k_top,
                "num_layers": self.num_layers,
                "wired_bytes": self._wired_bytes,
                "locked_chunks": self.locked_chunks,
                "step_bytes": self.step_bytes,
                "step_slots": self.step_slots,
                "is_closed": self._closed,
                "growth_steps": len(self.growth_history),
                "policy_receipt": dict(self.policy_receipt),
            }

    def _locate_slot(self, slot_idx: int) -> tuple[_WiredChunk, int]:
        if self._closed or self._closing:
            raise RuntimeError("WiredExpertArena is closed")
        if isinstance(slot_idx, bool) or not isinstance(slot_idx, int):
            raise ValueError(f"slot_idx must be an int, got {slot_idx!r}")
        if slot_idx < 0 or slot_idx >= self._allocated_slots:
            raise IndexError(
                f"slot_idx={slot_idx} out of range (allocated_slots={self._allocated_slots})"
            )
        for ch in self._chunks:
            if ch.slot_start <= slot_idx < ch.slot_start + ch.slot_count:
                rel_off = (slot_idx - ch.slot_start) * self.aligned_slot_bytes
                return ch, rel_off
        raise IndexError(f"slot_idx={slot_idx} not mapped to any chunk")

    def slot_address(self, slot_idx: int) -> tuple[int, int]:
        """Return unpinned `(slot_virtual_addr, aligned_slot_bytes)` aligned to `16 KiB`.

        For any DMA that can run concurrently with `close()`, use `borrow_slot_address(slot_idx)`
        or `borrow_slot(slot_idx)` so `_active_borrows` blocks `munlock()`/`close()` until done.
        """
        with self._lock:
            ch, rel_off = self._locate_slot(slot_idx)
            slot_addr = ch.addr + rel_off
            assert slot_addr % self.page_size == 0
            return slot_addr, self.aligned_slot_bytes

    @contextmanager
    def borrow_slot_address(self, slot_idx: int) -> Iterator[tuple[int, int]]:
        """Pin `slot_idx` against concurrent `close()`/`munlock()` and yield `(addr, aligned_slot_bytes)`."""
        tid = threading.get_ident()
        with self._cond:
            ch, rel_off = self._locate_slot(slot_idx)
            slot_addr = ch.addr + rel_off
            assert slot_addr % self.page_size == 0
            self._active_borrows += 1
            self._borrow_owners[tid] = self._borrow_owners.get(tid, 0) + 1
        try:
            yield slot_addr, self.aligned_slot_bytes
        finally:
            with self._cond:
                self._active_borrows -= 1
                rem = self._borrow_owners.get(tid, 1) - 1
                if rem <= 0:
                    self._borrow_owners.pop(tid, None)
                else:
                    self._borrow_owners[tid] = rem
                if self._active_borrows == 0 and self._closing:
                    self._cond.notify_all()

    @contextmanager
    def borrow_slot(self, slot_idx: int) -> Iterator[memoryview]:
        """Context manager yielding a writable `memoryview` for `slot_idx` and releasing it safely."""
        tid = threading.get_ident()
        with self._cond:
            ch, rel_off = self._locate_slot(slot_idx)
            self._active_borrows += 1
            self._borrow_owners[tid] = self._borrow_owners.get(tid, 0) + 1
        mm_mv: memoryview | None = None
        slot_mv: memoryview | None = None
        try:
            mm_mv = memoryview(ch.mm)
            start = ch.base_offset + rel_off
            slot_mv = mm_mv[start : start + self.aligned_slot_bytes]
            yield slot_mv
        finally:
            try:
                if slot_mv is not None:
                    slot_mv.release()
            finally:
                try:
                    if mm_mv is not None:
                        mm_mv.release()
                finally:
                    with self._cond:
                        self._active_borrows -= 1
                        rem = self._borrow_owners.get(tid, 1) - 1
                        if rem <= 0:
                            self._borrow_owners.pop(tid, None)
                        else:
                            self._borrow_owners[tid] = rem
                        if self._active_borrows == 0 and self._closing:
                            self._cond.notify_all()

    def close(self) -> None:
        """Idempotently `munlock()` and close every wired slab chunk (exception-safe)."""
        tid = threading.get_ident()
        with self._cond:
            if self._closed:
                return
            if self._borrow_owners.get(tid, 0) > 0:
                raise RuntimeError(
                    "Cannot close WiredExpertArena while the current thread still holds borrow_slot()"
                )
            self._closing = True
            while self._active_borrows > 0:
                self._cond.wait()
            self._closed = True
            chunks = self._chunks
            self._chunks = []
            self._allocated_slots = 0
            self._allocated_bytes = 0

            first_exc: BaseException | None = None
            for ch in chunks:
                if ch.locked and _LIBC is not None:
                    rc = int(
                        _LIBC.munlock(ctypes.c_void_p(ch.addr), ctypes.c_size_t(ch.nbytes))
                    )
                    if rc != 0 and first_exc is None:
                        err = ctypes.get_errno()
                        first_exc = OSError(
                            err,
                            f"munlock(addr=0x{ch.addr:x}, len={ch.nbytes}) failed: {os.strerror(err)}",
                        )
                    ch.locked = False
                    self._wired_bytes = max(0, self._wired_bytes - ch.nbytes)
                try:
                    ch.mm.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            self._wired_bytes = 0
            if first_exc is not None:
                raise first_exc

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
