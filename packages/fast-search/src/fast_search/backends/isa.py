"""Cross-platform CPU ISA detection, C++17 compiler flags, and shared kernel JIT compilation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
from typing import Any, Literal

CpuBackendMode = Literal[
    "auto",
    "neon_i8mm",
    "neon",
    "avx512",
    "avx512_vnni",
    "avx512_bw",
    "avx2_vnni",
    "avx2",
    "sse42",
    "portable_cpp",
    "numpy",
]
VALID_CPU_BACKEND_MODES: frozenset[str] = frozenset(
    {
        "auto",
        "neon_i8mm",
        "neon",
        "avx512",
        "avx512_vnni",
        "avx512_bw",
        "avx2_vnni",
        "avx2",
        "sse42",
        "portable_cpp",
        "numpy",
    }
)
X86_MULTI_ISA_TIERS: tuple[str, ...] = (
    "portable_cpp",
    "sse42",
    "avx2",
    "avx2_vnni",
    "avx512_bw",
    "avx512_vnni",
    "avx512",
)

_ISA_CACHE: dict[str, Any] | None = None
_ISA_LOCK = threading.Lock()
_LIB_CACHE: dict[tuple[str, str], ctypes.CDLL | None] = {}
_LIB_LOCK = threading.Lock()
_CXX_FINGERPRINT_CACHE: dict[str, tuple[str, str]] = {}
_CXX_FINGERPRINT_LOCK = threading.Lock()


def _sysctl_str(key: str) -> str:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", key],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).strip()
    except Exception:
        return ""


def _sysctl_int(key: str, default: int = 0) -> int:
    raw = _sysctl_str(key)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _parse_proc_cpuinfo_tokens(text: str, field_names: tuple[str, ...]) -> set[str]:
    tokens: set[str] = set()
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() in field_names:
            tokens.update(tok.strip().lower() for tok in v.split() if tok.strip())
    return tokens


def _parse_proc_cpuinfo_first_scalar(text: str, field_name: str) -> str:
    target = field_name.strip().lower()
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() == target:
            val = v.strip()
            if val:
                return val
    return ""


def _parse_cgroup_v2_cpu_max_text(text: str) -> int | None:
    parts = text.strip().split()
    if len(parts) < 2:
        return None
    if parts[0].lower() == "max":
        return None
    try:
        quota = int(parts[0])
        period = int(parts[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, (quota + period - 1) // period)


def _parse_cgroup_v1_quota_text(quota_text: str, period_text: str) -> int | None:
    try:
        quota = int(quota_text.strip())
        period = int(period_text.strip())
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, (quota + period - 1) // period)


def detect_cgroup_cpu_limit(
    *,
    cgroup_v2_path: str | Path | None = None,
    cgroup_v1_quota_path: str | Path | None = None,
    cgroup_v1_period_path: str | Path | None = None,
    proc_self_cgroup_path: str | Path | None = None,
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> int | None:
    """Detect Linux cgroup v2 (`cpu.max`) or v1 (`cpu.cfs_quota_us` / `cpu.cfs_period_us`) vCPU cap.

    Returns ``ceil(quota / period)`` (>= 1) when CPU bandwidth is capped, or ``None`` when unconstrained.
    """
    explicit = any(
        p is not None
        for p in (cgroup_v2_path, cgroup_v1_quota_path, cgroup_v1_period_path, proc_self_cgroup_path)
    )
    limits: list[int] = []

    v2_paths: list[Path] = []
    if cgroup_v2_path is not None:
        v2_paths.append(Path(cgroup_v2_path))
    elif not explicit:
        v2_paths.append(Path("/sys/fs/cgroup/cpu.max"))

    # Nested cgroup v2 lookup via /proc/self/cgroup when default paths or explicit self-cgroup path are used
    self_cg = Path(proc_self_cgroup_path) if proc_self_cgroup_path is not None else (
        Path("/proc/self/cgroup") if not explicit else None
    )
    if self_cg is not None and self_cg.is_file():
        try:
            for line in self_cg.read_text(errors="replace").splitlines():
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                    rel = parts[2].lstrip("/")
                    if rel:
                        cand = Path(cgroup_root) / rel / "cpu.max"
                        if cand not in v2_paths:
                            v2_paths.append(cand)
                    break
        except OSError:
            pass

    for p in v2_paths:
        if p.is_file():
            try:
                lim = _parse_cgroup_v2_cpu_max_text(p.read_text(errors="replace"))
                if lim is not None:
                    limits.append(lim)
            except OSError:
                pass

    q_path = Path(cgroup_v1_quota_path) if cgroup_v1_quota_path is not None else (
        Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") if not explicit else None
    )
    p_path = Path(cgroup_v1_period_path) if cgroup_v1_period_path is not None else (
        Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us") if not explicit else None
    )
    if q_path is not None and p_path is not None and q_path.is_file() and p_path.is_file():
        try:
            lim = _parse_cgroup_v1_quota_text(
                q_path.read_text(errors="replace"),
                p_path.read_text(errors="replace"),
            )
            if lim is not None:
                limits.append(lim)
        except OSError:
            pass

    return min(limits) if limits else None


def _compute_x86_avx512_downclock_risk(
    *,
    vendor: str,
    family: int,
    model: int,
    stepping: int,
    has_avx512_bw: bool,
    has_avx512_vpopcntdq: bool,
) -> bool:
    """Detect Intel Skylake-SP / Cascade Lake AVX-512 heavy-frequency downclocking risk."""
    if not has_avx512_bw or has_avx512_vpopcntdq:
        return False
    is_intel = vendor in ("", "GenuineIntel")
    if not is_intel:
        return False
    if family == 6 and model == 85:
        return stepping < 8 or stepping < 0
    # Masked VM / hypervisor presenting Intel AVX-512F+BW+DQ+VL without VPOPCNTDQ
    return True


def _recommend_x86_backend(
    isa: Mapping[str, Any],
    *,
    avoid_skylake_avx512: bool | None = None,
) -> str:
    if avoid_skylake_avx512 is None:
        avoid_skylake_avx512 = os.environ.get("FAST_SILICON_AVOID_SKYLAKE_AVX512") == "1"

    xcr0_avx = bool(isa.get("x86_xcr0_avx", True))
    xcr0_avx512 = bool(isa.get("x86_xcr0_avx512", True))
    has_avx512_vnni = bool(isa.get("x86_avx512_vnni")) and xcr0_avx512
    has_avx512_bw = bool(isa.get("x86_avx512_bw", has_avx512_vnni)) and xcr0_avx512
    has_avx512_vpopcntdq = bool(isa.get("x86_avx512_vpopcntdq")) and xcr0_avx512
    downclock_risk = bool(isa.get("x86_avx512_downclock_risk", False))

    has_avx2 = bool(isa.get("x86_avx2")) and bool(isa.get("x86_popcnt")) and xcr0_avx
    has_fma = bool(isa.get("x86_fma", False)) and xcr0_avx
    has_f16c = bool(isa.get("x86_f16c", False)) and xcr0_avx
    has_avx_vnni = bool(isa.get("x86_avx_vnni", False)) and has_avx2 and has_fma and has_f16c
    has_sse42 = (
        bool(isa.get("x86_ssse3", False))
        and bool(isa.get("x86_sse42", False))
        and bool(isa.get("x86_popcnt", False))
    )

    if has_avx512_vnni and has_avx512_vpopcntdq:
        return "avx512"
    if has_avx512_vnni:
        if avoid_skylake_avx512 and downclock_risk:
            if has_avx_vnni:
                return "avx2_vnni"
            if has_avx2:
                return "avx2"
        return "avx512_vnni"
    if has_avx512_bw:
        if avoid_skylake_avx512 and downclock_risk:
            if has_avx_vnni:
                return "avx2_vnni"
            if has_avx2:
                return "avx2"
        return "avx512_bw"
    if has_avx_vnni:
        return "avx2_vnni"
    if has_avx2:
        return "avx2"
    if has_sse42:
        return "sse42"
    return "portable_cpp"


def parse_linux_x86_cpuinfo(
    info_txt: str,
    *,
    osxsave: bool | None = None,
    xcr0: int | None = None,
    has_cxx: bool = True,
    avoid_skylake_avx512: bool | None = None,
) -> dict[str, Any]:
    """Parse Linux `/proc/cpuinfo` text into granular x86_64 ISA capabilities + Skylake quirk flags.

    When `osxsave` or `xcr0` are supplied (from hardware `CPUID` + `xgetbv(0)` or tests),
    AVX/YMM features strictly require `OSXSAVE` and `(XCR0 & 0x6) == 0x6`, and AVX-512
    features strictly require `OSXSAVE` and `(XCR0 & 0xE6) == 0xE6`.
    """
    flags = _parse_proc_cpuinfo_tokens(info_txt, ("flags",))
    vendor = _parse_proc_cpuinfo_first_scalar(info_txt, "vendor_id")
    try:
        family = int(_parse_proc_cpuinfo_first_scalar(info_txt, "cpu family") or "0")
    except ValueError:
        family = 0
    try:
        model = int(_parse_proc_cpuinfo_first_scalar(info_txt, "model") or "0")
    except ValueError:
        model = 0
    try:
        stepping_raw = _parse_proc_cpuinfo_first_scalar(info_txt, "stepping")
        stepping = int(stepping_raw) if stepping_raw else -1
    except ValueError:
        stepping = -1

    if osxsave is None:
        eff_osxsave = ("osxsave" in flags) or ("xsave" in flags) or (xcr0 is not None and xcr0 != 0)
    else:
        eff_osxsave = bool(osxsave)

    if xcr0 is not None:
        xcr0_avx = eff_osxsave and ((int(xcr0) & 0x6) == 0x6)
        xcr0_avx512 = eff_osxsave and ((int(xcr0) & 0xE6) == 0xE6)
    elif osxsave is not None:
        xcr0_avx = eff_osxsave
        xcr0_avx512 = eff_osxsave
    else:
        # Offline /proc/cpuinfo parsing: Linux masks AVX/AVX-512 out of flags when XSAVE is disabled;
        # live x86_64 detection in detect_cpu_isa() always verifies hardware OSXSAVE + XCR0 via xgetbv.
        xcr0_avx = True
        xcr0_avx512 = True

    ssse3 = "ssse3" in flags
    sse42 = "sse4_2" in flags
    popcnt = "popcnt" in flags
    avx = ("avx" in flags) and xcr0_avx
    avx2 = ("avx2" in flags) and xcr0_avx
    fma = ("fma" in flags) and xcr0_avx
    f16c = ("f16c" in flags) and xcr0_avx
    avx_vnni = ("avx_vnni" in flags) and avx2 and xcr0_avx

    avx512f = ("avx512f" in flags) and xcr0_avx512
    avx512bw = ("avx512bw" in flags) and xcr0_avx512
    avx512dq = ("avx512dq" in flags) and xcr0_avx512
    avx512vl = ("avx512vl" in flags) and xcr0_avx512
    avx512_bw = avx512f and avx512bw and avx512dq and avx512vl
    avx512_vnni = avx512_bw and ("avx512_vnni" in flags)
    avx512_vpopcntdq = avx512_bw and ("avx512_vpopcntdq" in flags)

    downclock_risk = _compute_x86_avx512_downclock_risk(
        vendor=vendor,
        family=family,
        model=model,
        stepping=stepping,
        has_avx512_bw=avx512_bw,
        has_avx512_vpopcntdq=avx512_vpopcntdq,
    )

    out: dict[str, Any] = {
        "system": "Linux",
        "machine": "x86_64",
        "has_cxx": bool(has_cxx),
        "arm_dotprod": False,
        "arm_i8mm": False,
        "arm_sme2": False,
        "arm_sme2p1": False,
        "x86_vendor": vendor,
        "x86_family": family,
        "x86_model": model,
        "x86_stepping": stepping,
        "x86_osxsave": eff_osxsave,
        "x86_xcr0": int(xcr0) if xcr0 is not None else None,
        "x86_xcr0_avx": xcr0_avx,
        "x86_xcr0_avx512": xcr0_avx512,
        "x86_ssse3": ssse3,
        "x86_sse42": sse42,
        "x86_popcnt": popcnt,
        "x86_avx": avx,
        "x86_avx2": avx2,
        "x86_fma": fma,
        "x86_f16c": f16c,
        "x86_avx_vnni": avx_vnni,
        "x86_avx512f": avx512f,
        "x86_avx512bw": avx512bw,
        "x86_avx512dq": avx512dq,
        "x86_avx512vl": avx512vl,
        "x86_avx512_bw": avx512_bw,
        "x86_avx512_vnni": avx512_vnni,
        "x86_avx512_vpopcntdq": avx512_vpopcntdq,
        "x86_avx512_downclock_risk": downclock_risk,
    }
    out["recommended_backend"] = (
        "numpy"
        if not has_cxx
        else _recommend_x86_backend(out, avoid_skylake_avx512=avoid_skylake_avx512)
    )
    return out


_X86_CPUID_PROBE_CPP = r"""
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

extern "C" {

struct FsX86ProbeResult {
    uint64_t xcr0;
    uint32_t feature_bits;
    int32_t family;
    int32_t model;
    int32_t stepping;
    char vendor[16];
};

// feature_bits bit layout:
// 0: ssse3, 1: sse42, 2: popcnt, 3: osxsave, 4: xcr0_avx, 5: xcr0_avx512,
// 6: avx, 7: fma, 8: f16c, 9: avx2, 10: avx_vnni,
// 11: avx512f, 12: avx512bw, 13: avx512dq, 14: avx512vl,
// 15: avx512_vnni, 16: avx512_vpopcntdq
void fast_cpu_probe_x86_cpuid(FsX86ProbeResult* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->stepping = -1;
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(0, 0, a, b, c, d);
    const unsigned int max_leaf = a;
    std::memcpy(out->vendor + 0, &b, 4);
    std::memcpy(out->vendor + 4, &d, 4);
    std::memcpy(out->vendor + 8, &c, 4);
    out->vendor[12] = '\0';

    uint32_t bits = 0;
    bool osxsave = false;
    bool xcr0_avx = false;
    bool xcr0_avx512 = false;
    bool avx_hw = false;
    bool fma_hw = false;
    bool f16c_hw = false;

    if (max_leaf >= 1u) {
        __cpuid_count(1, 0, a, b, c, d);
        const int stepping = static_cast<int>(a & 0xFu);
        const int base_model = static_cast<int>((a >> 4) & 0xFu);
        const int base_family = static_cast<int>((a >> 8) & 0xFu);
        const int ext_model = static_cast<int>((a >> 16) & 0xFu);
        const int ext_family = static_cast<int>((a >> 20) & 0xFFu);
        out->family = (base_family == 0xF) ? (base_family + ext_family) : base_family;
        out->model = (base_family == 6 || base_family == 0xF) ? ((ext_model << 4) | base_model) : base_model;
        out->stepping = stepping;

        if ((c >> 9) & 1u) bits |= (1u << 0);   // ssse3
        if ((c >> 20) & 1u) bits |= (1u << 1);  // sse4.2
        if ((c >> 23) & 1u) bits |= (1u << 2);  // popcnt
        osxsave = (((c >> 27) & 1u) != 0u);
        avx_hw = (((c >> 28) & 1u) != 0u);
        fma_hw = (((c >> 12) & 1u) != 0u);
        f16c_hw = (((c >> 29) & 1u) != 0u);
        if (osxsave) {
            bits |= (1u << 3);
            uint32_t xlo = 0, xhi = 0;
            __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
            out->xcr0 = (static_cast<uint64_t>(xhi) << 32) | static_cast<uint64_t>(xlo);
            xcr0_avx = ((out->xcr0 & 0x6ULL) == 0x6ULL);
            xcr0_avx512 = ((out->xcr0 & 0xE6ULL) == 0xE6ULL);
            if (xcr0_avx) bits |= (1u << 4);
            if (xcr0_avx512) bits |= (1u << 5);
        }
        if (avx_hw && xcr0_avx) bits |= (1u << 6);
        if (fma_hw && xcr0_avx) bits |= (1u << 7);
        if (f16c_hw && xcr0_avx) bits |= (1u << 8);
    }

    if (max_leaf >= 7u) {
        unsigned int a7 = 0, b7 = 0, c7 = 0, d7 = 0;
        __cpuid_count(7, 0, a7, b7, c7, d7);
        const bool avx2_ok = (((b7 >> 5) & 1u) != 0u) && avx_hw && xcr0_avx;
        if (avx2_ok) bits |= (1u << 9);
        if (xcr0_avx512) {
            if ((b7 >> 16) & 1u) bits |= (1u << 11);  // avx512f
            if ((b7 >> 30) & 1u) bits |= (1u << 12);  // avx512bw
            if ((b7 >> 17) & 1u) bits |= (1u << 13);  // avx512dq
            if ((b7 >> 31) & 1u) bits |= (1u << 14);  // avx512vl
            if ((c7 >> 11) & 1u) bits |= (1u << 15);  // avx512_vnni
            if ((c7 >> 14) & 1u) bits |= (1u << 16);  // avx512_vpopcntdq
        }
        if (a7 >= 1u && avx2_ok) {
            unsigned int a71 = 0, b71 = 0, c71 = 0, d71 = 0;
            __cpuid_count(7, 1, a71, b71, c71, d71);
            if ((a71 >> 4) & 1u) bits |= (1u << 10);  // avx_vnni
        }
    }
    out->feature_bits = bits;
#endif
}

} // extern "C"
"""


class _FsX86ProbeResult(ctypes.Structure):
    _fields_ = [
        ("xcr0", ctypes.c_uint64),
        ("feature_bits", ctypes.c_uint32),
        ("family", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("stepping", ctypes.c_int32),
        ("vendor", ctypes.c_char * 16),
    ]


def _probe_x86_cpuid_xcr0() -> dict[str, Any] | None:
    """Compile (cached) and run baseline-SSE2 CPUID + `xgetbv(0)` (`XCR0`) probe on live x86_64 hosts."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    cxx = _find_cxx_compiler()
    if not cxx:
        return None
    try:
        lib = _compile_shared_kernel("x86probe", _X86_CPUID_PROBE_CPP, "portable_cpp")
        if lib is None:
            return None
        lib.fast_cpu_probe_x86_cpuid.argtypes = [ctypes.POINTER(_FsX86ProbeResult)]
        lib.fast_cpu_probe_x86_cpuid.restype = None
        res = _FsX86ProbeResult()
        lib.fast_cpu_probe_x86_cpuid(ctypes.byref(res))
        bits = int(res.feature_bits)
        vendor = bytes(res.vendor).split(b"\x00", 1)[0].decode("ascii", errors="replace")
        avx512f = bool(bits & (1 << 11))
        avx512bw = bool(bits & (1 << 12))
        avx512dq = bool(bits & (1 << 13))
        avx512vl = bool(bits & (1 << 14))
        avx512_bw = avx512f and avx512bw and avx512dq and avx512vl
        avx512_vnni = avx512_bw and bool(bits & (1 << 15))
        avx512_vpopcntdq = avx512_bw and bool(bits & (1 << 16))
        return {
            "x86_vendor": vendor,
            "x86_family": int(res.family),
            "x86_model": int(res.model),
            "x86_stepping": int(res.stepping),
            "x86_osxsave": bool(bits & (1 << 3)),
            "x86_xcr0": int(res.xcr0),
            "x86_xcr0_avx": bool(bits & (1 << 4)),
            "x86_xcr0_avx512": bool(bits & (1 << 5)),
            "x86_ssse3": bool(bits & (1 << 0)),
            "x86_sse42": bool(bits & (1 << 1)),
            "x86_popcnt": bool(bits & (1 << 2)),
            "x86_avx": bool(bits & (1 << 6)),
            "x86_fma": bool(bits & (1 << 7)),
            "x86_f16c": bool(bits & (1 << 8)),
            "x86_avx2": bool(bits & (1 << 9)),
            "x86_avx_vnni": bool(bits & (1 << 10)),
            "x86_avx512f": avx512f,
            "x86_avx512bw": avx512bw,
            "x86_avx512dq": avx512dq,
            "x86_avx512vl": avx512vl,
            "x86_avx512_bw": avx512_bw,
            "x86_avx512_vnni": avx512_vnni,
            "x86_avx512_vpopcntdq": avx512_vpopcntdq,
        }
    except Exception:
        return None


def detect_cpu_isa(*, refresh: bool = False) -> dict[str, Any]:
    """Detect host CPU ISA capabilities and cgroup vCPU quota across macOS, Linux, and generic platforms."""
    global _ISA_CACHE
    if _ISA_CACHE is not None and not refresh:
        return dict(_ISA_CACHE)
    with _ISA_LOCK:
        if _ISA_CACHE is not None and not refresh:
            return dict(_ISA_CACHE)

        sys_name = platform.system()
        mach = platform.machine().lower()
        is_arm64 = mach in ("arm64", "aarch64")
        is_x86_64 = mach in ("x86_64", "amd64")

        cpu_count = int(os.cpu_count() or 1)
        cgroup_limit = detect_cgroup_cpu_limit() if sys_name == "Linux" else None
        effective_cpu_count = min(cpu_count, cgroup_limit) if cgroup_limit is not None else cpu_count
        p_cores = effective_cpu_count

        arm_dotprod = False
        arm_i8mm = False
        arm_sme2 = False
        arm_sme2p1 = False

        x86_vendor = ""
        x86_family = 0
        x86_model = 0
        x86_stepping = -1
        x86_osxsave = False
        x86_xcr0: int | None = None
        x86_xcr0_avx = False
        x86_xcr0_avx512 = False
        x86_ssse3 = False
        x86_sse42 = False
        x86_popcnt = False
        x86_avx = False
        x86_avx2 = False
        x86_fma = False
        x86_f16c = False
        x86_avx_vnni = False
        x86_avx512f = False
        x86_avx512bw = False
        x86_avx512dq = False
        x86_avx512vl = False
        x86_avx512_bw = False
        x86_avx512_vnni = False
        x86_avx512_vpopcntdq = False

        if sys_name == "Darwin":
            if is_arm64:
                p_val = _sysctl_int("hw.perflevel0.physicalcpu", 0)
                if p_val > 0:
                    p_cores = p_val
                arm_dotprod = _sysctl_int("hw.optional.arm.FEAT_DotProd", 0) == 1
                arm_i8mm = _sysctl_int("hw.optional.arm.FEAT_I8MM", 0) == 1
                arm_sme2 = _sysctl_int("hw.optional.arm.FEAT_SME2", 0) == 1
                arm_sme2p1 = _sysctl_int("hw.optional.arm.FEAT_SME2p1", 0) == 1
            elif is_x86_64:
                p_val = _sysctl_int("hw.physicalcpu", 0)
                if p_val > 0:
                    p_cores = p_val
                feats = {
                    t.lower()
                    for t in (
                        _sysctl_str("machdep.cpu.features")
                        + " "
                        + _sysctl_str("machdep.cpu.leaf7_features")
                        + " "
                        + _sysctl_str("machdep.cpu.extfeatures")
                    ).split()
                    if t
                }
                x86_vendor = _sysctl_str("machdep.cpu.vendor")
                x86_family = _sysctl_int("machdep.cpu.family", 0)
                x86_model = _sysctl_int("machdep.cpu.model", 0)
                x86_stepping = _sysctl_int("machdep.cpu.stepping", -1)
                x86_ssse3 = ("ssse3" in feats) or (_sysctl_int("hw.optional.supplementalsse3", 0) == 1)
                x86_sse42 = ("sse4.2" in feats) or ("sse4_2" in feats) or (_sysctl_int("hw.optional.sse4_2", 0) == 1)
                x86_popcnt = ("popcnt" in feats) or (_sysctl_int("hw.optional.popcnt", 0) == 1)
                x86_avx = ("avx1.0" in feats) or ("avx" in feats) or (_sysctl_int("hw.optional.avx1_0", 0) == 1)
                x86_avx2 = ("avx2" in feats) or (_sysctl_int("hw.optional.avx2_0", 0) == 1)
                x86_fma = ("fma" in feats) or (_sysctl_int("hw.optional.fma", 0) == 1)
                x86_f16c = ("f16c" in feats) or (_sysctl_int("hw.optional.f16c", 0) == 1)
                x86_avx_vnni = "avxvnni" in feats or "avx_vnni" in feats
                x86_avx512f = ("avx512f" in feats) or (_sysctl_int("hw.optional.avx512f", 0) == 1)
                x86_avx512bw = ("avx512bw" in feats) or (_sysctl_int("hw.optional.avx512bw", 0) == 1)
                x86_avx512dq = ("avx512dq" in feats) or (_sysctl_int("hw.optional.avx512dq", 0) == 1)
                x86_avx512vl = ("avx512vl" in feats) or (_sysctl_int("hw.optional.avx512vl", 0) == 1)
                x86_avx512_bw = x86_avx512f and x86_avx512bw and x86_avx512dq and x86_avx512vl
                x86_avx512_vnni = x86_avx512_bw and ("avx512vnni" in feats or "avx512_vnni" in feats)
                x86_avx512_vpopcntdq = x86_avx512_bw and (
                    "avx512vpopcntdq" in feats or "avx512_vpopcntdq" in feats
                )
                x86_osxsave = "osxsave" in feats or x86_avx
                x86_xcr0_avx = x86_osxsave and x86_avx
                x86_xcr0_avx512 = x86_osxsave and x86_avx512f
        elif sys_name == "Linux":
            cpuinfo_path = Path("/proc/cpuinfo")
            if cpuinfo_path.is_file():
                info_txt = cpuinfo_path.read_text(errors="replace")
                if is_arm64:
                    feats = _parse_proc_cpuinfo_tokens(info_txt, ("features",))
                    arm_dotprod = "asimddp" in feats
                    arm_i8mm = "i8mm" in feats
                elif is_x86_64:
                    parsed = parse_linux_x86_cpuinfo(info_txt, has_cxx=True)
                    x86_vendor = str(parsed["x86_vendor"])
                    x86_family = int(parsed["x86_family"])
                    x86_model = int(parsed["x86_model"])
                    x86_stepping = int(parsed["x86_stepping"])
                    x86_osxsave = bool(parsed["x86_osxsave"])
                    x86_xcr0_avx = bool(parsed["x86_xcr0_avx"])
                    x86_xcr0_avx512 = bool(parsed["x86_xcr0_avx512"])
                    x86_ssse3 = bool(parsed["x86_ssse3"])
                    x86_sse42 = bool(parsed["x86_sse42"])
                    x86_popcnt = bool(parsed["x86_popcnt"])
                    x86_avx = bool(parsed["x86_avx"])
                    x86_avx2 = bool(parsed["x86_avx2"])
                    x86_fma = bool(parsed["x86_fma"])
                    x86_f16c = bool(parsed["x86_f16c"])
                    x86_avx_vnni = bool(parsed["x86_avx_vnni"])
                    x86_avx512f = bool(parsed["x86_avx512f"])
                    x86_avx512bw = bool(parsed["x86_avx512bw"])
                    x86_avx512dq = bool(parsed["x86_avx512dq"])
                    x86_avx512vl = bool(parsed["x86_avx512vl"])
                    x86_avx512_bw = bool(parsed["x86_avx512_bw"])
                    x86_avx512_vnni = bool(parsed["x86_avx512_vnni"])
                    x86_avx512_vpopcntdq = bool(parsed["x86_avx512_vpopcntdq"])

        cxx = _find_cxx_compiler()
        has_cxx = bool(cxx)

        # On live x86_64 hosts with a C++ compiler, ALWAYS verify hardware CPUID + OSXSAVE + xgetbv(0) (XCR0)!
        if is_x86_64 and has_cxx:
            hw = _probe_x86_cpuid_xcr0()
            if hw is not None:
                x86_vendor = str(hw["x86_vendor"]) or x86_vendor
                if int(hw["x86_family"]) > 0:
                    x86_family = int(hw["x86_family"])
                    x86_model = int(hw["x86_model"])
                    x86_stepping = int(hw["x86_stepping"])
                x86_osxsave = bool(hw["x86_osxsave"])
                x86_xcr0 = int(hw["x86_xcr0"])
                x86_xcr0_avx = bool(hw["x86_xcr0_avx"])
                x86_xcr0_avx512 = bool(hw["x86_xcr0_avx512"])
                x86_ssse3 = bool(hw["x86_ssse3"])
                x86_sse42 = bool(hw["x86_sse42"])
                x86_popcnt = bool(hw["x86_popcnt"])
                x86_avx = bool(hw["x86_avx"])
                x86_fma = bool(hw["x86_fma"])
                x86_f16c = bool(hw["x86_f16c"])
                x86_avx2 = bool(hw["x86_avx2"])
                x86_avx_vnni = bool(hw["x86_avx_vnni"])
                x86_avx512f = bool(hw["x86_avx512f"])
                x86_avx512bw = bool(hw["x86_avx512bw"])
                x86_avx512dq = bool(hw["x86_avx512dq"])
                x86_avx512vl = bool(hw["x86_avx512vl"])
                x86_avx512_bw = bool(hw["x86_avx512_bw"])
                x86_avx512_vnni = bool(hw["x86_avx512_vnni"])
                x86_avx512_vpopcntdq = bool(hw["x86_avx512_vpopcntdq"])

        x86_avx512_downclock_risk = _compute_x86_avx512_downclock_risk(
            vendor=x86_vendor,
            family=x86_family,
            model=x86_model,
            stepping=x86_stepping,
            has_avx512_bw=x86_avx512_bw,
            has_avx512_vpopcntdq=x86_avx512_vpopcntdq,
        )

        info: dict[str, Any] = {
            "system": sys_name,
            "machine": mach,
            "cpu_count": cpu_count,
            "cgroup_cpu_limit": cgroup_limit,
            "effective_cpu_count": max(1, effective_cpu_count),
            "p_cores": max(1, p_cores),
            "has_cxx": has_cxx,
            "cxx_compiler": cxx or "",
            "arm_dotprod": arm_dotprod,
            "arm_i8mm": arm_i8mm,
            "arm_sme2": arm_sme2,
            "arm_sme2p1": arm_sme2p1,
            "x86_vendor": x86_vendor,
            "x86_family": x86_family,
            "x86_model": x86_model,
            "x86_stepping": x86_stepping,
            "x86_osxsave": x86_osxsave,
            "x86_xcr0": x86_xcr0,
            "x86_xcr0_avx": x86_xcr0_avx,
            "x86_xcr0_avx512": x86_xcr0_avx512,
            "x86_ssse3": x86_ssse3,
            "x86_sse42": x86_sse42,
            "x86_popcnt": x86_popcnt,
            "x86_avx": x86_avx,
            "x86_avx2": x86_avx2,
            "x86_fma": x86_fma,
            "x86_f16c": x86_f16c,
            "x86_avx_vnni": x86_avx_vnni,
            "x86_avx512f": x86_avx512f,
            "x86_avx512bw": x86_avx512bw,
            "x86_avx512dq": x86_avx512dq,
            "x86_avx512vl": x86_avx512vl,
            "x86_avx512_bw": x86_avx512_bw,
            "x86_avx512_vnni": x86_avx512_vnni,
            "x86_avx512_vpopcntdq": x86_avx512_vpopcntdq,
            "x86_avx512_downclock_risk": x86_avx512_downclock_risk,
        }
        if not has_cxx:
            recommended = "numpy"
        elif is_arm64 and arm_dotprod:
            recommended = "neon"
        elif is_x86_64:
            recommended = _recommend_x86_backend(info)
        else:
            recommended = "portable_cpp"
        info["recommended_backend"] = recommended

        _ISA_CACHE = info
        return dict(info)


def _find_cxx_compiler() -> str | None:
    env_cxx = os.environ.get("FAST_SILICON_CXX", "").strip()
    if env_cxx:
        found = shutil.which(env_cxx)
        if found:
            return found
    for candidate in ("clang++", "g++", "c++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _compiler_fingerprint(cxx: str) -> tuple[str, str]:
    """Return `(short_tag, full_version_id)` cached per compiler binary path for NFS-safe cache keys."""
    with _CXX_FINGERPRINT_LOCK:
        cached = _CXX_FINGERPRINT_CACHE.get(cxx)
        if cached is not None:
            return cached
    ver_txt = ""
    try:
        proc = subprocess.run(
            [cxx, "--version"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        ver_txt = (proc.stdout or proc.stderr or "").strip()
    except Exception:
        ver_txt = Path(cxx).name
    first_line = ver_txt.splitlines()[0] if ver_txt else Path(cxx).name
    low = first_line.lower()
    if "clang" in low:
        family = "clang"
    elif "g++" in low or "gcc" in low or "free software foundation" in ver_txt.lower():
        family = "gcc"
    else:
        family = "cxx"
    libc_tag = "_".join(t for t in platform.libc_ver() if t) if platform.system() == "Linux" else platform.mac_ver()[0]
    abi_id = f"{first_line}|ptr{struct.calcsize('P') * 8}|{libc_tag}"
    ver_hash = hashlib.sha256(abi_id.encode("utf-8")).hexdigest()[:8]
    result = (f"{family}_{ver_hash}", abi_id)
    with _CXX_FINGERPRINT_LOCK:
        _CXX_FINGERPRINT_CACHE[cxx] = result
    return result


def resolve_cpu_backend(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
    isa_info: Mapping[str, Any] | None = None,
) -> str:
    """Resolve effective CPU kernel backend across ARM64, varying-AVX x86_64, portable C++, and NumPy."""
    req = str(cpu_backend).strip().lower()
    if req not in VALID_CPU_BACKEND_MODES:
        raise ValueError(
            f"cpu_backend must be one of {sorted(VALID_CPU_BACKEND_MODES)}, got {cpu_backend!r}"
        )
    if not use_neon or os.environ.get("FAST_SILICON_DISABLE_NEON_INDEX") == "1":
        return "numpy"

    if req == "auto":
        env_req = os.environ.get("FAST_SILICON_CPU_BACKEND", "").strip().lower()
        if env_req:
            if env_req not in VALID_CPU_BACKEND_MODES:
                raise ValueError(
                    f"FAST_SILICON_CPU_BACKEND must be one of {sorted(VALID_CPU_BACKEND_MODES)}, got {env_req!r}"
                )
            req = env_req

    if req == "numpy":
        return "numpy"

    isa = dict(isa_info) if isa_info is not None else detect_cpu_isa()
    if not isa.get("has_cxx", True):
        return "numpy"

    mach = str(isa.get("machine") or "").lower()
    is_arm64 = mach in ("arm64", "aarch64")
    is_x86_64 = mach in ("x86_64", "amd64")

    def _x86_best() -> str:
        return _recommend_x86_backend(isa)

    if req == "auto":
        if is_x86_64:
            return _x86_best()
        return str(isa.get("recommended_backend") or "portable_cpp")

    if req == "neon_i8mm":
        if is_arm64 and isa.get("arm_i8mm"):
            return "neon_i8mm"
        return str(isa.get("recommended_backend") or "portable_cpp")
    if req == "neon":
        if is_arm64 and isa.get("arm_dotprod"):
            return "neon"
        return str(isa.get("recommended_backend") or "portable_cpp")

    if is_x86_64:
        xcr0_avx = bool(isa.get("x86_xcr0_avx", True))
        xcr0_avx512 = bool(isa.get("x86_xcr0_avx512", True))
        has_avx512_vnni = bool(isa.get("x86_avx512_vnni")) and xcr0_avx512
        has_avx512_bw = bool(isa.get("x86_avx512_bw", has_avx512_vnni)) and xcr0_avx512
        has_avx512_vpop = bool(isa.get("x86_avx512_vpopcntdq")) and xcr0_avx512
        has_avx2 = bool(isa.get("x86_avx2")) and bool(isa.get("x86_popcnt")) and xcr0_avx
        has_avx_vnni = bool(isa.get("x86_avx_vnni")) and has_avx2
        has_sse42 = (
            bool(isa.get("x86_ssse3", False))
            and bool(isa.get("x86_sse42", False))
            and bool(isa.get("x86_popcnt", False))
        )
        if req == "avx512":
            if has_avx512_vnni and has_avx512_vpop:
                return "avx512"
            return _x86_best()
        if req == "avx512_vnni":
            if has_avx512_vnni:
                return "avx512_vnni"
            return _x86_best()
        if req == "avx512_bw":
            if has_avx512_bw:
                return "avx512_bw"
            return _x86_best()
        if req == "avx2_vnni":
            if has_avx_vnni:
                return "avx2_vnni"
            return _x86_best()
        if req == "avx2":
            if has_avx2:
                return "avx2"
            return _x86_best()
        if req == "sse42":
            if has_sse42:
                return "sse42"
            return "portable_cpp"
        return "portable_cpp"

    if req in ("avx512", "avx512_vnni", "avx512_bw", "avx2_vnni", "avx2", "sse42"):
        return str(isa.get("recommended_backend") or "portable_cpp")
    return "portable_cpp"


def cpu_compile_flags(
    mode: str,
    *,
    system: str | None = None,
    arch: str | None = None,
    shared: bool = True,
    isa_info: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return deterministic C++17 compiler flags for a target CPU backend and architecture."""
    eff_sys = system or platform.system()
    eff_arch = (arch or platform.machine()).lower()
    flags: list[str] = ["-O3", "-std=c++17", "-Wall", "-Wextra"]
    if shared:
        if eff_sys == "Darwin":
            flags.append("-dynamiclib")
        else:
            flags.extend(["-shared", "-fPIC"])
        if eff_sys == "Linux":
            flags.append("-pthread")
    if eff_sys == "Darwin":
        darwin_arch = (
            "arm64"
            if eff_arch in ("arm64", "aarch64")
            else ("x86_64" if eff_arch in ("x86_64", "amd64") else eff_arch)
        )
        flags.extend(["-arch", darwin_arch])

    if eff_arch in ("arm64", "aarch64"):
        if mode == "neon_i8mm":
            if eff_sys == "Darwin":
                flags.extend(["-march=armv8.6-a+dotprod+i8mm+fp16", "-DFS_ENABLE_I8MM=1", "-DFS_ENABLE_DOTPROD=1"])
            else:
                flags.extend(["-march=armv8.6-a+dotprod+i8mm", "-DFS_ENABLE_I8MM=1", "-DFS_ENABLE_DOTPROD=1"])
        elif mode == "neon":
            if eff_sys == "Darwin":
                flags.extend(["-march=armv8.4-a+dotprod+fp16", "-DFS_ENABLE_I8MM=0", "-DFS_ENABLE_DOTPROD=1"])
            else:
                flags.extend(["-march=armv8.2-a+dotprod", "-DFS_ENABLE_I8MM=0", "-DFS_ENABLE_DOTPROD=1"])
        else:
            flags.extend(["-DFS_ENABLE_I8MM=0", "-DFS_ENABLE_DOTPROD=0"])
    elif eff_arch in ("x86_64", "amd64"):
        if mode == "avx512":
            flags.extend(
                [
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512dq",
                    "-mavx512vl",
                    "-mavx512vnni",
                    "-mavx512vpopcntdq",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-DFS_ENABLE_AVX512=1",
                    "-DFS_ENABLE_AVX512_BW=1",
                    "-DFS_ENABLE_AVX512_VNNI=1",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=1",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx512_vnni":
            flags.extend(
                [
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512dq",
                    "-mavx512vl",
                    "-mavx512vnni",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=1",
                    "-DFS_ENABLE_AVX512_VNNI=1",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx512_bw":
            flags.extend(
                [
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512dq",
                    "-mavx512vl",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=1",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx2_vnni":
            flags.extend(
                [
                    "-mavx2",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-mavxvnni",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=1",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx2":
            use_fma = bool(isa_info.get("x86_fma", True)) if isa_info is not None else True
            use_f16c = bool(isa_info.get("x86_f16c", True)) if isa_info is not None else True
            flags.extend(["-mavx2", "-mpopcnt"])
            if use_fma:
                flags.append("-mfma")
            if use_f16c:
                flags.append("-mf16c")
            flags.extend(
                [
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    f"-DFS_ENABLE_FMA={1 if use_fma else 0}",
                    f"-DFS_ENABLE_F16C={1 if use_f16c else 0}",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "sse42":
            flags.extend(
                [
                    "-mssse3",
                    "-msse4.2",
                    "-mpopcnt",
                    "-mno-avx",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=0",
                    "-DFS_ENABLE_FMA=0",
                    "-DFS_ENABLE_F16C=0",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        else:
            flags.extend(
                [
                    "-mno-avx",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=0",
                    "-DFS_ENABLE_FMA=0",
                    "-DFS_ENABLE_F16C=0",
                    "-DFS_ENABLE_SSE42=0",
                ]
            )
    else:
        flags.extend(
            [
                "-DFS_ENABLE_AVX512=0",
                "-DFS_ENABLE_AVX512_BW=0",
                "-DFS_ENABLE_AVX512_VNNI=0",
                "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                "-DFS_ENABLE_AVX2_VNNI=0",
                "-DFS_ENABLE_AVX2=0",
                "-DFS_ENABLE_FMA=0",
                "-DFS_ENABLE_F16C=0",
                "-DFS_ENABLE_SSE42=0",
            ]
        )
    return flags


_COMMON_RUNTIME_CPP = r"""
#if defined(FS_EXTERNAL_PARALLEL_RUNTIME) && FS_EXTERNAL_PARALLEL_RUNTIME
extern "C" {
int fs_dispatch_detect_worker_threads(int max_hint);
void fs_dispatch_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx);
}

namespace {

static inline int detect_worker_threads(int max_hint) {
    return fs_dispatch_detect_worker_threads(max_hint);
}

template <typename Fn>
static void parallel_for_chunks(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(0);
        return;
    }
    struct Ctx {
        Fn* fp;
    } ctx{&fn};
    fs_dispatch_parallel_for(
        n_tasks,
        [](void* raw, int idx) { (*static_cast<Ctx*>(raw)->fp)(idx); },
        &ctx
    );
}

} // namespace
#else
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#endif

namespace {

#if defined(__linux__) || defined(FS_ENABLE_CGROUP_PARSER)
static int fs_parse_cgroup_v2_file(const char* path) {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char buf[128];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    if (n == 0) return 0;
    if (std::strncmp(buf, "max", 3) == 0) return 0;
    long long quota = 0;
    long long period = 0;
    if (std::sscanf(buf, "%lld %lld", &quota, &period) == 2 && quota > 0 && period > 0) {
        long long lim = (quota + period - 1) / period;
        if (lim < 1) lim = 1;
        if (lim > 64) lim = 64;
        return static_cast<int>(lim);
    }
    return 0;
}

static int fs_parse_cgroup_v1_files(const char* q_path, const char* p_path) {
    std::FILE* fq = std::fopen(q_path, "r");
    if (!fq) return 0;
    long long quota = -1;
    const int rq = std::fscanf(fq, "%lld", &quota);
    std::fclose(fq);
    if (rq != 1 || quota <= 0) return 0;

    std::FILE* fp = std::fopen(p_path, "r");
    if (!fp) return 0;
    long long period = 0;
    const int rp = std::fscanf(fp, "%lld", &period);
    std::fclose(fp);
    if (rp != 1 || period <= 0) return 0;

    long long lim = (quota + period - 1) / period;
    if (lim < 1) lim = 1;
    if (lim > 64) lim = 64;
    return static_cast<int>(lim);
}

static int detect_cgroup_cpu_limit() {
    int best = 0;
    auto consider = [&](int lim) {
        if (lim > 0 && (best == 0 || lim < best)) best = lim;
    };
    consider(fs_parse_cgroup_v2_file("/sys/fs/cgroup/cpu.max"));
    std::FILE* fself = std::fopen("/proc/self/cgroup", "r");
    if (fself) {
        char line[512];
        while (std::fgets(line, sizeof(line), fself)) {
            if (std::strncmp(line, "0::", 3) == 0) {
                char* rel = line + 3;
                while (*rel == '/') ++rel;
                size_t len = std::strlen(rel);
                while (len > 0 && (rel[len - 1] == '\n' || rel[len - 1] == '\r')) rel[--len] = '\0';
                if (len > 0 && len < 400) {
                    static constexpr char kPre[] = "/sys/fs/cgroup/";
                    static constexpr char kSuf[] = "/cpu.max";
                    char path[512];
                    std::memcpy(path, kPre, sizeof(kPre) - 1);
                    std::memcpy(path + (sizeof(kPre) - 1), rel, len);
                    std::memcpy(path + (sizeof(kPre) - 1) + len, kSuf, sizeof(kSuf));
                    consider(fs_parse_cgroup_v2_file(path));
                }
                break;
            }
        }
        std::fclose(fself);
    }
    consider(fs_parse_cgroup_v1_files(
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
    ));
    return best;
}
#else
static int detect_cgroup_cpu_limit() {
    return 0;
}
#endif

static int detect_worker_threads(int max_hint) {
    if (max_hint == 1) return 1;
    int threads = 0;
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        threads = pcores;
    }
#endif
    if (threads <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        threads = hw > 0u ? static_cast<int>(hw) : 4;
    }
    const int cg_lim = detect_cgroup_cpu_limit();
    if (cg_lim > 0 && cg_lim < threads) {
        threads = cg_lim;
    }
    // Auto-sized native kernels share the outer thread setting used by fast-worker and BLAS.
    if (max_hint <= 0) {
        if (const char* value = std::getenv("OMP_NUM_THREADS")) {
            char* end = nullptr;
            const long outer = std::strtol(value, &end, 10);
            if (outer > 0 && outer < threads && (*end == '\0' || *end == ',')) {
                threads = static_cast<int>(outer);
            }
        }
    }
    if (max_hint > 0 && max_hint < threads) {
        threads = max_hint;
    }
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    return threads;
}

#if !defined(__APPLE__) || defined(FS_FORCE_STD_THREAD_POOL)
static thread_local bool g_fs_in_parallel_region = false;

struct FsPersistentPool {
    std::mutex dispatch_mu;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    void (*cur_fn)(void*, int) = nullptr;
    void* cur_ctx = nullptr;
    int cur_n_tasks = 0;
    int active_workers = 0;
    uint64_t generation = 0;
    std::atomic<int> remaining{0};
    std::atomic<int> next_task{0};
    bool stop = false;
    pid_t owner_pid = 0;

    explicit FsPersistentPool(int init_workers) : owner_pid(getpid()) {
        const int target = init_workers < 0 ? 0 : (init_workers > 63 ? 63 : init_workers);
        workers.reserve(static_cast<size_t>(target));
        for (int w = 0; w < target; ++w) {
            workers.emplace_back([this, w]() { worker_loop(w, 0ULL); });
        }
    }

    void ensure_workers(int needed) {
        if (needed <= static_cast<int>(workers.size())) return;
        const int target = needed > 63 ? 63 : needed;
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t cur_gen = generation;
        while (static_cast<int>(workers.size()) < target) {
            const int w = static_cast<int>(workers.size());
            workers.emplace_back([this, w, cur_gen]() { worker_loop(w, cur_gen); });
        }
    }

    void worker_loop(int worker_id, uint64_t init_gen) {
        uint64_t seen_gen = init_gen;
        while (true) {
            void (*fn)(void*, int) = nullptr;
            void* ctx = nullptr;
            int n_tasks = 0;
            bool active = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || generation != seen_gen; });
                if (stop) return;
                seen_gen = generation;
                active = (worker_id < active_workers);
                if (active) {
                    fn = cur_fn;
                    ctx = cur_ctx;
                    n_tasks = cur_n_tasks;
                }
            }
            if (active) {
                g_fs_in_parallel_region = true;
                try {
                    const int first_tid = worker_id + 1;
                    if (first_tid < n_tasks) {
                        fn(ctx, first_tid);
                    }
                    while (true) {
                        const int extra = next_task.fetch_add(1, std::memory_order_relaxed);
                        if (extra >= n_tasks) break;
                        fn(ctx, extra);
                    }
                } catch (...) {
                }
                g_fs_in_parallel_region = false;
                if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_one();
                }
            }
        }
    }

    void run(int n_tasks, void (*fn)(void*, int), void* ctx) {
        std::lock_guard<std::mutex> call_lk(dispatch_mu);
        const int want_workers = (n_tasks - 1 > 63) ? 63 : (n_tasks - 1);
        ensure_workers(want_workers);
        const int n_active = (want_workers < static_cast<int>(workers.size()))
                                 ? want_workers
                                 : static_cast<int>(workers.size());
        if (n_active <= 0) {
            g_fs_in_parallel_region = true;
            for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
            g_fs_in_parallel_region = false;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn = fn;
            cur_ctx = ctx;
            cur_n_tasks = n_tasks;
            active_workers = n_active;
            next_task.store(n_active + 1, std::memory_order_relaxed);
            remaining.store(n_active, std::memory_order_release);
            ++generation;
        }
        cv_work.notify_all();

        g_fs_in_parallel_region = true;
        try {
            fn(ctx, 0);
            while (true) {
                const int extra = next_task.fetch_add(1, std::memory_order_relaxed);
                if (extra >= n_tasks) break;
                fn(ctx, extra);
            }
        } catch (...) {
            g_fs_in_parallel_region = false;
            if (remaining.load(std::memory_order_acquire) != 0) {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return remaining.load(std::memory_order_acquire) == 0; });
            }
            throw;
        }
        g_fs_in_parallel_region = false;

        if (remaining.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining.load(std::memory_order_acquire) == 0; });
        }
    }
};

static pthread_mutex_t g_fs_pool_init_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_fs_atfork_once = PTHREAD_ONCE_INIT;
static std::atomic<FsPersistentPool*> g_fs_pool{nullptr};

static void fs_pool_atfork_prepare() {
    pthread_mutex_lock(&g_fs_pool_init_mu);
    FsPersistentPool* pool = g_fs_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        pool->dispatch_mu.lock();
        pool->mu.lock();
    }
}

static void fs_pool_atfork_parent() {
    FsPersistentPool* pool = g_fs_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        pool->mu.unlock();
        pool->dispatch_mu.unlock();
    }
    pthread_mutex_unlock(&g_fs_pool_init_mu);
}

static void fs_pool_atfork_child() {
    // Discard parent's dead worker threads & mutex state; child lazily creates a fresh pool.
    g_fs_pool.store(nullptr, std::memory_order_release);
    g_fs_in_parallel_region = false;
    pthread_mutex_unlock(&g_fs_pool_init_mu);
}

static void fs_register_atfork() {
    pthread_atfork(fs_pool_atfork_prepare, fs_pool_atfork_parent, fs_pool_atfork_child);
}

static FsPersistentPool* get_persistent_pool(int min_workers) {
    pthread_once(&g_fs_atfork_once, fs_register_atfork);
    const pid_t self_pid = getpid();
    FsPersistentPool* pool = g_fs_pool.load(std::memory_order_acquire);
    if (pool != nullptr && pool->owner_pid == self_pid) {
        return pool;
    }
    pthread_mutex_lock(&g_fs_pool_init_mu);
    pool = g_fs_pool.load(std::memory_order_relaxed);
    if (pool == nullptr || pool->owner_pid != self_pid) {
        const int default_w = detect_worker_threads(0) - 1;
        const int init_w = (min_workers > default_w) ? min_workers : default_w;
        pool = new FsPersistentPool(init_w > 0 ? init_w : 1);
        g_fs_pool.store(pool, std::memory_order_release);
    }
    pthread_mutex_unlock(&g_fs_pool_init_mu);
    return pool;
}

static void fs_parallel_for_raw(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
    if (g_fs_in_parallel_region) {
        for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
        return;
    }
    FsPersistentPool* pool = get_persistent_pool(n_tasks - 1);
    pool->run(n_tasks, fn, ctx);
}
#else
static void fs_parallel_for_raw(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
    struct Ctx {
        void (*fp)(void*, int);
        void* inner;
    } wrap{fn, ctx};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &wrap,
        [](void* raw, size_t idx) {
            auto* w = static_cast<Ctx*>(raw);
            w->fp(w->inner, static_cast<int>(idx));
        }
    );
}
#endif

template <typename Fn>
static void parallel_for_chunks(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(0);
        return;
    }
    struct Ctx {
        Fn* fp;
    } ctx{&fn};
    fs_parallel_for_raw(
        n_tasks,
        [](void* raw, int idx) { (*static_cast<Ctx*>(raw)->fp)(idx); },
        &ctx
    );
}

} // namespace

#if defined(FS_EXPORT_PARALLEL_RUNTIME) && FS_EXPORT_PARALLEL_RUNTIME
extern "C" {
int fs_dispatch_detect_worker_threads(int max_hint) {
    return detect_worker_threads(max_hint);
}
void fs_dispatch_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx) {
    fs_parallel_for_raw(n_tasks, fn, ctx);
}
} // extern "C"
#endif
#endif
"""


def _default_cache_dir(cache_dir: Path | str | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(os.environ.get("FAST_SILICON_CACHE_DIR") or (Path.home() / ".cache" / "fast_silicon"))


def _compile_shared_kernel(
    kind: str,
    source: str,
    mode: str,
    *,
    isa_info: Mapping[str, Any] | None = None,
    cxx: str | None = None,
    extra_flags: Sequence[str] | None = None,
    cache_dir: Path | str | None = None,
) -> ctypes.CDLL | None:
    cxx_path = cxx or _find_cxx_compiler()
    if not cxx_path:
        return None
    sys_name = platform.system()
    arch_name = platform.machine().lower()
    flags = cpu_compile_flags(
        mode,
        shared=True,
        system=sys_name,
        arch=arch_name,
        isa_info=isa_info,
    )
    if extra_flags:
        flags = [*flags, *list(extra_flags)]
    compiler_tag, compiler_abi = _compiler_fingerprint(cxx_path)
    digest = hashlib.sha256(
        f"{kind}|{mode}|{sys_name}|{arch_name}|{compiler_abi}|{' '.join(flags)}|{source}".encode("utf-8")
    ).hexdigest()[:12]
    resolved_cache = _default_cache_dir(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys_name == "Darwin" else ".so"
    sys_tag = sys_name.lower()
    lib_path = resolved_cache / f"libfast_{kind}_{mode}_{sys_tag}_{arch_name}_{compiler_tag}_{digest}{ext}"
    if not lib_path.is_file():
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".cpp", dir=str(resolved_cache), delete=False, encoding="utf-8"
        ) as tf:
            tf.write(source)
            src_path = Path(tf.name)
        tmp_lib = resolved_cache / f".tmp_{kind}_{os.getpid()}_{threading.get_ident()}_{digest}{ext}"
        link_id_flags = (
            [f"-Wl,-install_name,{lib_path}"]
            if sys_name == "Darwin"
            else ([f"-Wl,-soname,{lib_path.name}"] if sys_name == "Linux" else [])
        )
        try:
            subprocess.run(
                [cxx_path, *flags, *link_id_flags, str(src_path), "-o", str(tmp_lib)],
                check=True,
                capture_output=True,
                timeout=120,
            )
            os.replace(tmp_lib, lib_path)
        finally:
            src_path.unlink(missing_ok=True)
            tmp_lib.unlink(missing_ok=True)
    return ctypes.CDLL(str(lib_path))




def get_or_compile_kernel(
    kind: str,
    source: str,
    binder: Callable[[ctypes.CDLL], ctypes.CDLL | None],
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Compile (or reuse cached) C++17 shared kernel with automatic portable fallback."""
    isa_info = detect_cpu_isa()
    resolved = resolve_cpu_backend(cpu_backend, use_neon=use_neon, isa_info=isa_info)
    if resolved == "numpy":
        return "numpy", None

    candidates = [resolved] if resolved == "portable_cpp" else [resolved, "portable_cpp"]
    for cand in candidates:
        key = (kind, cand)
        with _LIB_LOCK:
            if key in _LIB_CACHE:
                cached = _LIB_CACHE[key]
                if cached is not None:
                    return cand, cached
                continue
        try:
            lib = _compile_shared_kernel(kind, source, cand, isa_info=isa_info)
            bound = binder(lib) if lib is not None else None
        except Exception:
            bound = None
        with _LIB_LOCK:
            _LIB_CACHE[key] = bound
        if bound is not None:
            return cand, bound
    return "numpy", None
