"""Host MacBook / Apple Silicon detection, M4/M5/M6 capability matrix, and preflight checks."""

from __future__ import annotations

import argparse
import base64
import csv
import ctypes
import fnmatch
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import mmap
import os
import platform
import plistlib
import posixpath
import re
import shutil
import stat
import struct
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Callable

# SKU-invariant logic-cycles-per-weight ceiling (`243 / 50 = 4.86`, `XORTrellisSpec.lean:160`).
DEFAULT_ELL_MAX_LC_PER_W: float = 243.0 / 50.0

TESTED_REFERENCE_HARDWARE: dict[str, Any] = {
    "system": "Darwin",
    "machine": "arm64",
    "hw_model": "Mac16,8",
    "model_name": "14-inch MacBook Pro",
    "brand": "Apple M4 Pro",
    "mem_gb": 48,
    "cpu_cores": 14,
    "perf_cores": 10,
    "eff_cores": 4,
    "gpu_cores": 20,
    "ane_cores": 16,
    "slc_mib": 24,
    "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
}

# Validated M4 (Apple9), M5 (Apple10 / NAX), & M6 (Apple11) capability matrix.
# Sources: references/m4-m5-capability-matrix.md, references/m4-vs-m5-architecture.md,
# and Xcode 27.2 SDK Metal/Clang headers.
SUPPORTED_APPLE_SILICON_PROFILES: dict[str, dict[str, Any]] = {
    "Apple M4": {
        "chip_family": "M4",
        "gpu_family": "Apple9",
        "has_nax": False,
        "cpu_cores": (8, 9, 10),
        "gpu_cores": (8, 10),
        "ane_cores": 16,
        "mem_gb": (16, 24, 32),
        "thunderbolt": "TB4",
        "nominal_bw_gbs": 120.0,
        "empirical_gpu_tf": 3.7,
        "empirical_dram_gbs": 95.0,
        "has_eff_cores": True,
        "slc_mib": 8,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
    "Apple M4 Pro": {
        "chip_family": "M4 Pro",
        "gpu_family": "Apple9",
        "has_nax": False,
        "cpu_cores": (12, 14),
        "gpu_cores": (16, 20),
        "ane_cores": 16,
        "mem_gb": (24, 48, 64),
        "thunderbolt": "TB5",
        "nominal_bw_gbs": 273.0,
        "empirical_gpu_tf": 7.4,
        "empirical_dram_gbs": 200.0,
        "has_eff_cores": True,
        "slc_mib": 24,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
    "Apple M4 Max": {
        "chip_family": "M4 Max",
        "gpu_family": "Apple9",
        "has_nax": False,
        "cpu_cores": (14, 16),
        "gpu_cores": (32, 40),
        "ane_cores": 16,
        "mem_gb": (36, 48, 64, 128),
        "thunderbolt": "TB5",
        "nominal_bw_gbs": 546.0,
        "empirical_gpu_tf": 14.8,
        "empirical_dram_gbs": 420.0,
        "has_eff_cores": True,
        "slc_mib": 48,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
    "Apple M5": {
        "chip_family": "M5",
        "gpu_family": "Apple10",
        "has_nax": True,
        "cpu_cores": (10,),
        "gpu_cores": (8, 10),
        "ane_cores": 16,
        "mem_gb": (16, 24, 32),
        "thunderbolt": "TB4",
        "nominal_bw_gbs": 153.0,
        "empirical_gpu_tf": 11.66,
        "empirical_dram_gbs": 123.4,
        "has_eff_cores": True,
        "slc_mib": 16,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
    "Apple M5 Pro": {
        "chip_family": "M5 Pro",
        "gpu_family": "Apple10",
        "has_nax": True,
        "cpu_cores": (15, 18),
        "gpu_cores": (16, 20),
        "ane_cores": 16,
        "mem_gb": (24, 48, 64),
        "thunderbolt": "TB5",
        "nominal_bw_gbs": 307.0,
        "empirical_gpu_tf": 23.3,
        "empirical_dram_gbs": 245.0,
        "has_eff_cores": False,
        "slc_mib": 24,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
    "Apple M5 Max": {
        "chip_family": "M5 Max",
        "gpu_family": "Apple10",
        "has_nax": True,
        "cpu_cores": (18,),
        "gpu_cores": (32, 40),
        "ane_cores": 16,
        "mem_gb": (36, 48, 64, 128),
        "thunderbolt": "TB5",
        "nominal_bw_gbs": 614.0,
        "empirical_gpu_tf": 46.6,
        "empirical_dram_gbs": 490.0,
        "has_eff_cores": False,
        "slc_mib": 48,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
    "Apple M5 Ultra": {
        "chip_family": "M5 Ultra",
        "gpu_family": "Apple10",
        "has_nax": True,
        "cpu_cores": (30, 32, 36),
        "gpu_cores": (64, 80),
        "ane_cores": 32,
        "mem_gb": (96, 128, 192, 256, 512),
        "thunderbolt": "TB5",
        "nominal_bw_gbs": 1228.0,
        "empirical_gpu_tf": 93.2,
        "empirical_dram_gbs": 980.0,
        "has_eff_cores": False,
        "slc_mib": 96,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
    "Apple M6": {
        "chip_family": "M6",
        "gpu_family": "Apple11",
        "has_nax": True,
        "cpu_cores": (10, 12),
        "gpu_cores": (8, 10, 12),
        "ane_cores": 32,
        "mem_gb": (16, 24, 32, 48),
        "thunderbolt": "TB5",
        "nominal_bw_gbs": 180.0,
        "empirical_gpu_tf": 16.0,
        "empirical_dram_gbs": 144.0,
        "has_eff_cores": True,
        "slc_mib": 16,
        "ell_max_lc_per_w": DEFAULT_ELL_MAX_LC_PER_W,
    },
}

_ARM_OPTIONAL_FEATURE_KEYS: tuple[str, ...] = (
    "FEAT_BF16",
    "FEAT_EBF16",
    "FEAT_SME",
    "FEAT_SME2",
    "FEAT_SME2p1",
    "FEAT_SME_F16F16",
    "FEAT_SME_B16B16",
    "FEAT_SVE_B16B16",
    "FEAT_CSSC",
    "FEAT_HBC",
    "FEAT_MTE4",
    "FEAT_SPECRES",
    "FEAT_SPECRES2",
    "FEAT_FP8",
    "FEAT_FPMR",
    "FEAT_LUT",
    "FEAT_FAMINMAX",
    "FEAT_CPA",
    "FEAT_CPA2",
    "FEAT_PAuth_LR",
    "FEAT_SME_F8F16",
    "FEAT_SME_F8F32",
    "FEAT_SME_LUTv2",
)

# Metal GPU family constants (MTLDevice.h).
_MTL_GPU_FAMILY_APPLE9 = 1009
_MTL_GPU_FAMILY_APPLE10 = 1010
_MTL_GPU_FAMILY_APPLE11 = 1011
_MTL_GPU_FAMILY_METAL4 = 5002

_WARNED = False


def parse_version_tuple(version_str: str | None) -> tuple[int, ...]:
    """Parse a dotted numeric version string (e.g. '26.6', '0.32.4', '27.2.1') into an int tuple."""
    if not version_str:
        return ()
    m = re.search(r"(\d+(?:\.\d+)*)", str(version_str))
    if not m:
        return ()
    return tuple(int(part) for part in m.group(1).split("."))


def _version_ge(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> bool:
    if not lhs or not rhs:
        return False
    n = max(len(lhs), len(rhs))
    a = lhs + (0,) * (n - len(lhs))
    b = rhs + (0,) * (n - len(rhs))
    return a >= b


def _run_cmd(argv: list[str], *, timeout: float = 2.0) -> str:
    try:
        return subprocess.check_output(
            argv,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        ).strip()
    except Exception:
        return ""


def _has_apple_developer_tools() -> bool:
    """Return True when Xcode or Command Line Tools are configured (avoids `xcrun` GUI popups)."""
    if platform.system() != "Darwin":
        return False
    dev_dir = os.environ.get("DEVELOPER_DIR") or _run_cmd(["xcode-select", "-p"])
    return bool(dev_dir)


def _sysctl(key: str) -> str:
    if platform.system() != "Darwin":
        return ""
    return _run_cmd(["sysctl", "-n", key])


def _sysctl_int(key: str) -> int | None:
    raw = _sysctl(key)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _ioreg_first_plist(io_class: str) -> dict[str, Any]:
    if platform.system() != "Darwin":
        return {}
    try:
        raw = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-c", io_class, "-a"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        items = plistlib.loads(raw)
        if isinstance(items, list) and items and isinstance(items[0], dict):
            return items[0]
    except Exception:
        pass
    return {}


def _probe_mem_bytes() -> int:
    mem = _sysctl_int("hw.memsize")
    if mem is not None and mem > 0:
        return mem
    if hasattr(os, "sysconf"):
        try:
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            page_sz = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_sz > 0:
                return pages * page_sz
        except (ValueError, OSError):
            pass
    return 0


def host_phys_memory_bytes(default: int | None = None) -> int:
    """Physical RAM as `SC_PAGE_SIZE * SC_PHYS_PAGES`, read without a subprocess.

    Engines read this at construction and in per-batch gates, so unlike `_probe_mem_bytes()` it never shells out
    to `sysctl`. The caller owns the failure policy and thresholds: with no `default` a failing `os.sysconf` raises,
    otherwise `default` is returned.
    """
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        if default is None:
            raise
        return default


def host_phys_memory_gib(default: float | None = None) -> float:
    """`host_phys_memory_bytes()` in GiB (`1024**3`), with the same failure policy."""
    try:
        return host_phys_memory_bytes() / (1024.0**3)
    except Exception:
        if default is None:
            raise
        return default


def _probe_metal_device_caps() -> dict[str, bool | None]:
    """Query MTLDevice GPU family and placement-sparse support via ObjC runtime.

    Missing selectors return ``None`` (preserving Missing != False).
    """
    out: dict[str, bool | None] = {
        "supports_apple9": None,
        "supports_apple10": None,
        "supports_apple11": None,
        "supports_metal4": None,
        "supports_placement_sparse": None,
    }
    if platform.system() != "Darwin":
        return out
    try:
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:
            return out
        try:
            msg_bool_i = ctypes.CFUNCTYPE(
                ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long
            )(("objc_msgSend", objc))
            msg_bool_p = ctypes.CFUNCTYPE(
                ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
            )(("objc_msgSend", objc))
            msg_bool = ctypes.CFUNCTYPE(
                ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p
            )(("objc_msgSend", objc))

            sel_sf = objc.sel_registerName(b"supportsFamily:")
            sel_resp = objc.sel_registerName(b"respondsToSelector:")
            sel_ps = objc.sel_registerName(b"supportsPlacementSparse")

            if msg_bool_p(dev, sel_resp, sel_sf):
                out["supports_apple9"] = bool(msg_bool_i(dev, sel_sf, _MTL_GPU_FAMILY_APPLE9))
                out["supports_apple10"] = bool(msg_bool_i(dev, sel_sf, _MTL_GPU_FAMILY_APPLE10))
                out["supports_apple11"] = bool(msg_bool_i(dev, sel_sf, _MTL_GPU_FAMILY_APPLE11))
                out["supports_metal4"] = bool(msg_bool_i(dev, sel_sf, _MTL_GPU_FAMILY_METAL4))
            if msg_bool_p(dev, sel_resp, sel_ps):
                out["supports_placement_sparse"] = bool(msg_bool(dev, sel_ps))
        finally:
            msg_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            msg_void(dev, objc.sel_registerName(b"release"))
    except Exception:
        pass
    return out


def _probe_arm_optional_features() -> dict[str, bool | None]:
    """Read Darwin `hw.optional.arm.*` sysctls, returning `None` when absent (`Missing != False`)."""
    feats: dict[str, bool | None] = {}
    if platform.system() != "Darwin":
        return {k: None for k in _ARM_OPTIONAL_FEATURE_KEYS}
    try:
        raw = subprocess.check_output(
            ["sysctl", "hw.optional.arm"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        parsed: dict[str, int] = {}
        for line in raw.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            if k.startswith("hw.optional.arm."):
                try:
                    parsed[k[len("hw.optional.arm.") :]] = int(v.strip())
                except ValueError:
                    pass
        for key in _ARM_OPTIONAL_FEATURE_KEYS:
            val = parsed.get(key)
            feats[key] = None if val is None else bool(val)
    except Exception:
        for key in _ARM_OPTIONAL_FEATURE_KEYS:
            val = _sysctl_int(f"hw.optional.arm.{key}")
            feats[key] = None if val is None else bool(val)
    return feats


def _probe_mlx_runtime() -> dict[str, Any]:
    tf32_env = os.environ.get("MLX_ENABLE_TF32")
    tf32_enabled = True if tf32_env is None else (tf32_env.strip().lower() not in ("0", "false", "off", "no"))
    no_nax_env = os.environ.get("MLX_METAL_NO_NAX")
    no_nax = False if no_nax_env is None else (no_nax_env.strip().lower() not in ("0", "false", "off", "no", ""))

    mlx_version: str | None = None
    mlx_arch: str | None = None
    try:
        import mlx.core as mx

        mlx_version = str(getattr(mx, "__version__", "")) or None
        dev_info = mx.device_info()
        if isinstance(dev_info, dict):
            arch = dev_info.get("architecture")
            if arch:
                mlx_arch = str(arch)
    except Exception:
        pass

    return {
        "mlx_version": mlx_version,
        "mlx_architecture": mlx_arch,
        "mlx_enable_tf32": tf32_enabled,
        "mlx_enable_tf32_env": tf32_env,
        "mlx_metal_no_nax": no_nax,
        "mlx_metal_no_nax_env": no_nax_env,
    }


def _identify_chip_profile(brand: str) -> dict[str, Any] | None:
    if brand in SUPPORTED_APPLE_SILICON_PROFILES:
        return SUPPORTED_APPLE_SILICON_PROFILES[brand]
    low = brand.strip().lower()
    if not low:
        return None
    for name in sorted(SUPPORTED_APPLE_SILICON_PROFILES, key=len, reverse=True):
        pat = rf"(?<![a-z0-9]){re.escape(name.lower())}(?![a-z0-9])(?!\s+(?:pro|max|ultra|extreme)\b)"
        if re.search(pat, low):
            return SUPPORTED_APPLE_SILICON_PROFILES[name]
    return None


def resolve_chip_slc_mib(
    hw: Mapping[str, Any] | None = None,
    *,
    brand: str | None = None,
) -> int | None:
    """Resolve System Level Cache size in MiB without importing or touching Metal/MLX."""
    if hw is not None:
        raw_slc = hw.get("slc_mib")
        if (
            raw_slc is not None
            and not isinstance(raw_slc, bool)
            and isinstance(raw_slc, (int, float))
            and math.isfinite(float(raw_slc))
        ):
            slc_f = float(raw_slc)
            if slc_f > 0.0 and slc_f.is_integer():
                return int(slc_f)
    eff_brand = brand if brand is not None else (str(hw.get("brand") or "") if hw is not None else "")
    if brand is None and hw is None:
        eff_brand = _sysctl("machdep.cpu.brand_string")
    if not eff_brand:
        return None
    profile = _identify_chip_profile(str(eff_brand))
    if profile is None or profile.get("slc_mib") is None:
        return None
    return int(profile["slc_mib"])


def _parse_apple_gpu_family_num(value: str | None) -> int | None:
    """Parse Metal/AGX GPU family generation number (e.g. 'Apple11' -> 11, 'applegpu_g18' -> 11)."""
    if not value:
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    m_apple = re.search(r"apple(?:_?gpu)?_?(\d+)", s)
    if m_apple is not None:
        return int(m_apple.group(1))
    m_g = re.search(r"(?:^|_|agx(?:metal)?)g(\d+)(?:[a-z]?)(?:$|[^a-z0-9])", s)
    if m_g is not None:
        g_num = int(m_g.group(1))
        if g_num >= 17:
            return g_num - 7  # G17 -> Apple10, G18 -> Apple11, G19 -> Apple12
        if g_num in (15, 16):
            return 9  # G15 (M3) & G16 (M4) -> Apple9
        if g_num == 14:
            return 8  # G14 (M2) -> Apple8
        if g_num == 13:
            return 7  # G13 (M1) -> Apple7
    return None


def _parse_apple_chip_gen(brand: str | None) -> int | None:
    """Parse Apple M-series generation number (e.g. 'Apple M6' -> 6, 'Apple M5 Ultra' -> 5)."""
    if not brand:
        return None
    m = re.search(r"(?:^|[^a-z0-9])m(\d+)(?:$|[^a-z0-9])", str(brand).strip().lower())
    return int(m.group(1)) if m is not None else None


def _resolve_perflevel_topology(
    *,
    perflevel0_cores: int | None,
    perflevel1_cores: int | None,
    perflevel2_cores: int | None,
    perflevel0_name: str | None,
    perflevel1_name: str | None,
    perflevel2_name: str | None,
    nperflevels: int | None = None,
    profile_has_eff_cores: bool | None = None,
) -> tuple[int | None, int | None, bool | None, int, tuple[int, ...], tuple[str, ...]]:
    """Resolve `(perf_cores, eff_cores, has_eff_cores, nperflevels, level_cores, level_names)`.

    Handles 2-level P+E (M4 / Base M5), 2-level E-coreless Super+Performance
    (M5 Pro / M5 Max / M5 Ultra), and 3-level tri-cluster Super+Performance+Efficiency (M6).
    """
    raw_levels: list[tuple[int, int, str | None]] = [
        (0, perflevel0_cores, perflevel0_name),
        (1, perflevel1_cores, perflevel1_name),
        (2, perflevel2_cores, perflevel2_name),
    ]
    present = [(idx, cnt, name) for idx, cnt, name in raw_levels if cnt is not None and cnt > 0]
    if not present:
        inferred_n = int(nperflevels) if nperflevels is not None and nperflevels > 0 else 0
        if perflevel0_cores is None and perflevel1_cores is None and perflevel2_cores is None:
            return None, None, None, inferred_n, (), ()
        p_val = perflevel0_cores if perflevel0_cores is not None else 0
        e_val = perflevel1_cores if perflevel1_cores is not None else 0
        if profile_has_eff_cores is False and e_val == 0:
            return p_val, 0, False, inferred_n, (), ()
        return p_val, e_val, (e_val > 0), inferred_n, (), ()

    has_level2 = (perflevel2_cores is not None and perflevel2_cores > 0) or (
        nperflevels is not None and nperflevels >= 3
    )
    eff_nlevels = max(
        int(nperflevels or 0),
        max(idx for idx, _, _ in present) + 1,
    )

    p_total = 0
    e_total = 0
    level_cores: list[int] = []
    level_names: list[str] = []
    for idx, cnt, raw_name in present:
        clean_name = (raw_name or "").strip()
        low_name = clean_name.lower()
        if idx == 0:
            is_eff = "eff" in low_name
            default_label = "Super" if has_level2 else "P"
        elif idx == 2:
            if low_name and ("perf" in low_name or "super" in low_name) and "eff" not in low_name:
                is_eff = False
            else:
                is_eff = True
            default_label = "Efficiency"
        else:
            # idx == 1: on tri-cluster chips level 1 is Performance unless explicitly Efficiency;
            # on 2-level chips level 1 is Efficiency unless named non-Efficiency or known 0-E chip.
            if has_level2:
                is_eff = "eff" in low_name
                default_label = "Performance"
            elif low_name:
                is_eff = "eff" in low_name
                default_label = "E"
            elif profile_has_eff_cores is False:
                is_eff = False
                default_label = "Performance"
            else:
                is_eff = True
                default_label = "E"

        if is_eff:
            e_total += cnt
        else:
            p_total += cnt
        level_cores.append(int(cnt))
        level_names.append(clean_name or default_label)

    return p_total, e_total, (e_total > 0), eff_nlevels, tuple(level_cores), tuple(level_names)


def _format_cpu_topology(
    perf_cores: int | None,
    eff_cores: int | None,
    perflevel0_name: str | None,
    perflevel1_name: str | None,
    perflevel2_cores: int | None = None,
    perflevel2_name: str | None = None,
    *,
    perflevel0_cores: int | None = None,
    perflevel1_cores: int | None = None,
) -> str:
    l0 = (perflevel0_name or "").strip()
    l1 = (perflevel1_name or "").strip()
    l2 = (perflevel2_name or "").strip()

    if perflevel2_cores is not None and perflevel2_cores > 0:
        c0 = perflevel0_cores if perflevel0_cores is not None else perf_cores
        c1 = perflevel1_cores
        parts: list[str] = []
        if c0 is not None and c0 > 0:
            parts.append(f"{c0} {l0 or 'Super'}")
        if c1 is not None and c1 > 0:
            parts.append(f"{c1} {l1 or 'Performance'}")
        parts.append(f"{perflevel2_cores} {l2 or 'Efficiency'}")
        return " + ".join(parts)

    if perflevel0_cores is not None and perflevel1_cores is not None and perflevel1_cores > 0 and (l0 or l1):
        return f"{perflevel0_cores} {l0 or 'P'} + {perflevel1_cores} {l1 or 'E'}"

    if perf_cores is None and eff_cores is None:
        return "unknown P/E"
    if l0 or l1:
        parts = []
        if perf_cores is not None:
            parts.append(f"{perf_cores} {l0 or 'P'}")
        if eff_cores is not None:
            parts.append(f"{eff_cores} {l1 or 'E'}")
        return " + ".join(parts)
    return f"{perf_cores}P + {eff_cores}E"


def probe_host_hardware() -> dict[str, Any]:
    """Probe local MacBook / host OS, SDK, MLX, chip, unified RAM, CPU topology, GPU/Metal family, and ANE."""
    sys_name = platform.system()
    machine = platform.machine()
    brand = _sysctl("machdep.cpu.brand_string") or platform.processor() or "Unknown CPU"
    hw_model = _sysctl("hw.model") or "unknown"
    mem_bytes = _probe_mem_bytes()
    mem_gb = int(round(mem_bytes / (1024**3))) if mem_bytes > 0 else 0
    cpu_cores = _sysctl_int("hw.ncpu") or (os.cpu_count() or 0)
    nperflevels_raw = _sysctl_int("hw.nperflevels")
    perflevel0_cores = _sysctl_int("hw.perflevel0.physicalcpu")
    perflevel1_cores = _sysctl_int("hw.perflevel1.physicalcpu")
    perflevel2_cores = _sysctl_int("hw.perflevel2.physicalcpu")
    perflevel0_name = _sysctl("hw.perflevel0.name") or None
    perflevel1_name = _sysctl("hw.perflevel1.name") or None
    perflevel2_name = _sysctl("hw.perflevel2.name") or None
    perflevel0_l2_bytes = _sysctl_int("hw.perflevel0.l2cachesize")
    perflevel1_l2_bytes = _sysctl_int("hw.perflevel1.l2cachesize")
    perflevel2_l2_bytes = _sysctl_int("hw.perflevel2.l2cachesize")

    agx = _ioreg_first_plist("AGXAccelerator")
    gpu_raw = agx.get("gpu-core-count")
    gpu_cores = int(gpu_raw) if isinstance(gpu_raw, int) else None
    agx_io_class = str(agx["IOClass"]) if agx.get("IOClass") else None
    metal_plugin_name = str(agx["MetalPluginName"]) if agx.get("MetalPluginName") else None
    metal_plugin_class_name = str(agx["MetalPluginClassName"]) if agx.get("MetalPluginClassName") else None
    agx_trace_code_version = str(agx["AGXTraceCodeVersion"]) if agx.get("AGXTraceCodeVersion") else None

    dual_gfx_asc: bool | None = None
    gpu_peak_mhz: float | None = None
    gpu_pstate_count: int | None = None
    if sys_name == "Darwin":
        try:
            from .agx_telemetry import has_dual_gfx_asc, read_sgx_perf_states

            dual_gfx_asc = has_dual_gfx_asc()
            sgx_info = read_sgx_perf_states()
            if isinstance(sgx_info, dict):
                pk = sgx_info.get("peak_mhz")
                cnt = sgx_info.get("pstate_count")
                gpu_peak_mhz = float(pk) if isinstance(pk, (int, float)) and pk > 0 else None
                gpu_pstate_count = int(cnt) if isinstance(cnt, int) and cnt > 0 else None
        except Exception:
            pass

    ane = _ioreg_first_plist("H11ANEIn")
    ane_props = ane.get("DeviceProperties") if isinstance(ane.get("DeviceProperties"), dict) else {}
    ane_raw = ane_props.get("ANEDevicePropertyNumANECores")
    ane_cores = int(ane_raw) if isinstance(ane_raw, int) else None
    ane_arch = ane_props.get("ANEDevicePropertyTypeANEArchitectureTypeStr")

    macos_version = _run_cmd(["sw_vers", "-productVersion"]) if sys_name == "Darwin" else ""
    if not macos_version and sys_name == "Darwin":
        macos_version = platform.mac_ver()[0] or ""
    macos_build = _run_cmd(["sw_vers", "-buildVersion"]) if sys_name == "Darwin" else ""
    xcode_sdk_version = _run_cmd(["xcrun", "--show-sdk-version"]) if _has_apple_developer_tools() else ""

    metal_caps = _probe_metal_device_caps()
    mlx_info = _probe_mlx_runtime()
    arm_features = _probe_arm_optional_features()

    profile = _identify_chip_profile(brand)
    chip_family = profile["chip_family"] if profile else None
    thunderbolt = profile["thunderbolt"] if profile else None

    (
        perf_cores,
        eff_cores,
        has_eff_cores,
        nperflevels,
        perflevel_cores,
        perflevel_names,
    ) = _resolve_perflevel_topology(
        perflevel0_cores=perflevel0_cores,
        perflevel1_cores=perflevel1_cores,
        perflevel2_cores=perflevel2_cores,
        perflevel0_name=perflevel0_name,
        perflevel1_name=perflevel1_name,
        perflevel2_name=perflevel2_name,
        nperflevels=nperflevels_raw,
        profile_has_eff_cores=profile.get("has_eff_cores") if profile is not None else None,
    )

    gpu_family: str | None = None
    if metal_caps["supports_apple11"] is True:
        gpu_family = "Apple11"
    elif metal_caps["supports_apple10"] is True:
        gpu_family = "Apple10"
    elif metal_caps["supports_apple9"] is True:
        gpu_family = "Apple9"
    else:
        parsed_fam = _parse_apple_gpu_family_num(mlx_info["mlx_architecture"]) or _parse_apple_gpu_family_num(
            metal_plugin_name
        )
        if parsed_fam is not None:
            gpu_family = f"Apple{parsed_fam}"
        elif profile is not None:
            gpu_family = str(profile["gpu_family"])

    dual_ane: bool | None = None if ane_cores is None else (ane_cores >= 32)

    cpu_topology = _format_cpu_topology(
        perf_cores,
        eff_cores,
        perflevel0_name,
        perflevel1_name,
        perflevel2_cores=perflevel2_cores,
        perflevel2_name=perflevel2_name,
        perflevel0_cores=perflevel0_cores,
        perflevel1_cores=perflevel1_cores,
    )

    hw_out: dict[str, Any] = {
        "system": sys_name,
        "machine": machine,
        "hw_model": hw_model,
        "brand": brand,
        "chip_family": chip_family,
        "mem_bytes": mem_bytes,
        "mem_gb": mem_gb,
        "cpu_cores": cpu_cores,
        "perf_cores": perf_cores,
        "eff_cores": eff_cores,
        "has_eff_cores": has_eff_cores,
        "nperflevels": nperflevels,
        "perflevel0_cores": perflevel0_cores,
        "perflevel1_cores": perflevel1_cores,
        "perflevel2_cores": perflevel2_cores,
        "perflevel0_name": perflevel0_name,
        "perflevel1_name": perflevel1_name,
        "perflevel2_name": perflevel2_name,
        "perflevel0_l2_bytes": perflevel0_l2_bytes,
        "perflevel1_l2_bytes": perflevel1_l2_bytes,
        "perflevel2_l2_bytes": perflevel2_l2_bytes,
        "perflevel_cores": list(perflevel_cores),
        "perflevel_names": list(perflevel_names),
        "cpu_topology": cpu_topology,
        "gpu_cores": gpu_cores,
        "gpu_family": gpu_family,
        "agx_io_class": agx_io_class,
        "metal_plugin_name": metal_plugin_name,
        "metal_plugin_class_name": metal_plugin_class_name,
        "agx_trace_code_version": agx_trace_code_version,
        "dual_gfx_asc": dual_gfx_asc,
        "gpu_peak_mhz": gpu_peak_mhz,
        "gpu_pstate_count": gpu_pstate_count,
        "supports_apple9": metal_caps["supports_apple9"],
        "supports_apple10": metal_caps["supports_apple10"],
        "supports_apple11": metal_caps["supports_apple11"],
        "supports_metal4": metal_caps["supports_metal4"],
        "supports_placement_sparse": metal_caps["supports_placement_sparse"],
        "ane_cores": ane_cores,
        "dual_ane": dual_ane,
        "ane_arch": str(ane_arch) if ane_arch else None,
        "thunderbolt": thunderbolt,
        "slc_mib": profile["slc_mib"] if profile else None,
        "ell_max_lc_per_w": profile["ell_max_lc_per_w"] if profile else None,
        "macos_version": macos_version or None,
        "macos_version_tuple": list(parse_version_tuple(macos_version)),
        "macos_build": macos_build or None,
        "xcode_sdk_version": xcode_sdk_version or None,
        "mlx_version": mlx_info["mlx_version"],
        "mlx_architecture": mlx_info["mlx_architecture"],
        "mlx_enable_tf32": mlx_info["mlx_enable_tf32"],
        "mlx_enable_tf32_env": mlx_info["mlx_enable_tf32_env"],
        "mlx_metal_no_nax": mlx_info["mlx_metal_no_nax"],
        "mlx_metal_no_nax_env": mlx_info["mlx_metal_no_nax_env"],
        "arm_features": arm_features,
    }
    hw_out["core_ai"] = probe_core_ai_support(hw_out)
    return hw_out


def _detect_pkg_version(dist_name: str, mod_name: str) -> str | None:
    try:
        return str(importlib.metadata.version(dist_name))
    except importlib.metadata.PackageNotFoundError:
        pass
    except Exception:
        pass
    try:
        if importlib.util.find_spec(mod_name) is not None:
            return "installed"
    except Exception:
        pass
    return None


def _probe_coreai_delegate_support(os_runtime_eligible: bool, *, runtime_installed: bool) -> bool | None:
    """Query whether live Core AI runtime delegate (`SpecializationOptions`) is available.

    Returns ``False`` when host OS is below 27.0, ``None`` when ``coreai.runtime``
    is absent from the current Python environment (``Missing != False``), and
    ``True``/``False`` when the runtime module can be inspected directly.
    """
    if not os_runtime_eligible:
        return False
    if not runtime_installed:
        return None
    try:
        rt = importlib.import_module("coreai.runtime")
        spec_cls = getattr(rt, "SpecializationOptions", None)
        if spec_cls is not None and callable(getattr(spec_cls, "is_supported", None)):
            return bool(spec_cls.is_supported())
        return bool(hasattr(rt, "AIModel") and (spec_cls is not None or hasattr(rt, "ComputeUnit") or hasattr(rt, "ComputeUnits")))
    except Exception:
        return None


def probe_core_ai_support(
    hw: dict[str, Any] | None = None,
    *,
    use_os_coreai: bool | None = None,
    pkg_versions: dict[str, str | None] | None = None,
    delegate_probe: Callable[[], bool | None] | None = None,
    coreai_build_path: str | None = None,
    framework_exists: bool | None = None,
) -> dict[str, Any]:
    """Probe decoupled offline Core AI authoring/export vs live OS runtime delegation support.

    Offline model export (``coreai_torch >= 0.4.1`` and ``coreai_opt``) is evaluated
    independently from OS 27.0+ runtime execution (``USE_OS_COREAI=1``, ``coreai.runtime``,
    and ``SpecializationOptions`` delegate support). Preserves ``Missing != False``.
    """
    if hw is not None:
        sys_name = str(hw.get("system") or platform.system())
        mach = str(hw.get("machine") or platform.machine())
        macos_ver_str = str(hw.get("macos_version") or "")
    else:
        sys_name = platform.system()
        mach = platform.machine()
        macos_ver_str = (_run_cmd(["sw_vers", "-productVersion"]) or platform.mac_ver()[0] or "") if sys_name == "Darwin" else ""

    os_ver = parse_version_tuple(macos_ver_str)
    is_darwin_arm = sys_name == "Darwin" and mach == "arm64"
    os_runtime_eligible = bool(is_darwin_arm and os_ver and _version_ge(os_ver, (27, 0)))
    fp4_fp8_preset_eligible = bool(is_darwin_arm and os_ver and _version_ge(os_ver, (27, 2)))

    use_os_coreai_env = os.environ.get("USE_OS_COREAI")
    use_os_coreai_flag = (use_os_coreai_env == "1") if use_os_coreai is None else bool(use_os_coreai)

    if framework_exists is not None:
        fw_present: bool | None = bool(framework_exists)
    elif sys_name == "Darwin":
        fw_present = os.path.exists("/System/Library/Frameworks/CoreAI.framework")
    else:
        fw_present = None

    resolved_build = (
        coreai_build_path
        if coreai_build_path is not None
        else (shutil.which("coreai-build") if sys_name == "Darwin" else None)
    )

    vers = pkg_versions if pkg_versions is not None else {}
    coreai_torch_ver = vers["coreai-torch"] if "coreai-torch" in vers else _detect_pkg_version("coreai-torch", "coreai_torch")
    coreai_opt_ver = vers["coreai-opt"] if "coreai-opt" in vers else _detect_pkg_version("coreai-opt", "coreai_opt")
    coreai_core_ver = vers["coreai-core"] if "coreai-core" in vers else _detect_pkg_version("coreai-core", "coreai_core")
    coreai_runtime_ver = vers["coreai"] if "coreai" in vers else _detect_pkg_version("coreai", "coreai.runtime")

    if coreai_torch_ver is None:
        coreai_torch_ge_041: bool | None = None
    else:
        parsed_torch = parse_version_tuple(coreai_torch_ver)
        coreai_torch_ge_041 = _version_ge(parsed_torch, (0, 4, 1)) if parsed_torch else None

    runtime_installed = coreai_runtime_ver is not None
    if delegate_probe is not None:
        delegate_supported = delegate_probe() if os_runtime_eligible else False
    else:
        delegate_supported = _probe_coreai_delegate_support(os_runtime_eligible, runtime_installed=runtime_installed)

    export_ready = bool(coreai_torch_ver is not None and coreai_torch_ge_041 is True)
    runtime_ready = bool(os_runtime_eligible and use_os_coreai_flag and runtime_installed and (delegate_supported is not False))

    return {
        "os_runtime_eligible": os_runtime_eligible,
        "fp4_fp8_preset_eligible": fp4_fp8_preset_eligible,
        "use_os_coreai": use_os_coreai_flag,
        "use_os_coreai_env": use_os_coreai_env,
        "coreai_framework_present": fw_present,
        "coreai_build_available": bool(resolved_build),
        "coreai_build_path": resolved_build,
        "coreai_torch_version": coreai_torch_ver,
        "coreai_opt_version": coreai_opt_ver,
        "coreai_core_version": coreai_core_ver,
        "coreai_runtime_version": coreai_runtime_ver,
        "coreai_torch_ge_041": coreai_torch_ge_041,
        "delegate_supported": delegate_supported,
        "export_ready": export_ready,
        "runtime_ready": runtime_ready,
    }


def coreai_specialization_cache_key_parts(
    *,
    model_hash: str,
    coreai_toolchain_ver: str | None,
    min_os: str,
    arch: str,
    spec_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic cache-key components for specialized `.aimodel` / AOT `.aimodelc` bundles.

    Covers all dimensions across which OS updates, SDK toolchains, target architectures,
    or specialization policies invalidate cached compiled assets.
    """
    if not str(model_hash).strip():
        raise ValueError("model_hash must be non-empty")
    if not str(min_os).strip():
        raise ValueError("min_os must be non-empty")
    if not str(arch).strip():
        raise ValueError("arch must be non-empty")
    parts: dict[str, Any] = {
        "model_hash": str(model_hash),
        "coreai_toolchain_ver": str(coreai_toolchain_ver or "unknown"),
        "min_os": str(min_os),
        "arch": str(arch),
        "spec_options": dict(spec_options or {}),
    }
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    parts["cache_key_sha256"] = digest
    return parts


def apple_gpu_generation(hw: Mapping[str, Any] | None = None) -> int | None:
    """Return the Apple Metal GPU family generation number (e.g. ``9`` for Apple9), or ``None``.

    Reuses :func:`_parse_apple_gpu_family_num` across ``gpu_family``, ``mlx_architecture``, and
    ``metal_plugin_name``, falling back to explicit ``supports_apple{11,10,9}`` flags when absent.
    Calls :func:`probe_host_hardware` when ``hw is None``. Returns ``None`` for unknown, non-Apple,
    or malformed/non-string entries without raising.
    """
    info = hw if hw is not None else probe_host_hardware()
    if not isinstance(info, Mapping):
        return None
    for key in ("gpu_family", "mlx_architecture", "metal_plugin_name"):
        raw = info.get(key)
        if isinstance(raw, str):
            fam = _parse_apple_gpu_family_num(raw)
            if fam is not None and fam > 0:
                return fam
    if info.get("supports_apple11") is True:
        return 11
    if info.get("supports_apple10") is True:
        return 10
    if info.get("supports_apple9") is True:
        return 9
    return None


def supports_apple10_nax(hw: dict[str, Any] | None = None) -> bool:
    """Return True if the host supports Apple10+ (M5/M6+) GPU Neural Accelerators (NAX) in MLX/Metal."""
    info = hw if hw is not None else probe_host_hardware()
    if info.get("system") != "Darwin" or info.get("machine") != "arm64":
        return False
    if info.get("mlx_metal_no_nax"):
        return False
    a11 = info.get("supports_apple11")
    a10 = info.get("supports_apple10")
    if a11 is True or a10 is True:
        has_nax_hw = True
    elif a10 is False and a11 is not True:
        return False
    else:
        fam_num = (
            _parse_apple_gpu_family_num(info.get("gpu_family"))
            or _parse_apple_gpu_family_num(info.get("mlx_architecture"))
            or _parse_apple_gpu_family_num(info.get("metal_plugin_name"))
        )
        chip_gen = _parse_apple_chip_gen(info.get("brand")) or _parse_apple_chip_gen(info.get("chip_family"))
        has_nax_hw = bool((fam_num is not None and fam_num >= 10) or (chip_gen is not None and chip_gen >= 5))
    if not has_nax_hw:
        return False
    os_ver = parse_version_tuple(info.get("macos_version"))
    if os_ver and not _version_ge(os_ver, (26, 2)):
        return False
    return True


def supports_apple11(hw: dict[str, Any] | None = None) -> bool:
    """Return True if the host supports Apple11+ (M6+) GPU family capabilities."""
    info = hw if hw is not None else probe_host_hardware()
    if info.get("system") != "Darwin" or info.get("machine") != "arm64":
        return False
    a11 = info.get("supports_apple11")
    if a11 is True:
        return True
    if a11 is False:
        return False
    fam_num = (
        _parse_apple_gpu_family_num(info.get("gpu_family"))
        or _parse_apple_gpu_family_num(info.get("mlx_architecture"))
        or _parse_apple_gpu_family_num(info.get("metal_plugin_name"))
    )
    if fam_num is not None:
        return fam_num >= 11
    chip_gen = _parse_apple_chip_gen(info.get("brand")) or _parse_apple_chip_gen(info.get("chip_family"))
    return bool(chip_gen is not None and chip_gen >= 6)


def _probe_sdpa_force_fused() -> bool:
    """Probe runtime support for `mx.fast.scaled_dot_product_attention(..., force_fused=...)`."""
    try:
        import inspect
        import mlx.core as mx

        fn = mx.fast.scaled_dot_product_attention
        try:
            sig = inspect.signature(fn)
            if "force_fused" in sig.parameters:
                return True
        except (TypeError, ValueError):
            pass
        # nanobind C++ builtins expose (*args, **kwargs) without explicit kwargs in inspect.signature;
        # probe a tiny tensor call once instead.
        q = mx.zeros((1, 1, 1, 8), dtype=mx.float16)
        _ = fn(q, q, q, scale=1.0, force_fused=False)
        return True
    except Exception:
        return False


_CACHED_SDPA_FORCE_FUSED: bool | None = None


def detect_apple10_d256_force_fused(
    device_info: Mapping[str, Any] | None = None,
    macos_version: str | None = None,
) -> bool:
    """Return True on Apple10 (M5+) + macOS >= 26.2 + MLX supporting `force_fused` D=256 SDPA."""
    global _CACHED_SDPA_FORCE_FUSED
    if os.environ.get("MLX_METAL_NO_NAX") == "1":
        return False
    if _CACHED_SDPA_FORCE_FUSED is None:
        _CACHED_SDPA_FORCE_FUSED = _probe_sdpa_force_fused()
    if not _CACHED_SDPA_FORCE_FUSED:
        return False

    info = dict(device_info) if device_info is not None else {}
    if not info:
        hw = probe_host_hardware()
        info = {
            "device_name": hw.get("brand", ""),
            "architecture": hw.get("mlx_architecture", ""),
            "gpu_family": hw.get("gpu_family", ""),
            "metal_plugin_name": hw.get("metal_plugin_name", ""),
            "supports_apple10": hw.get("supports_apple10"),
            "supports_apple11": hw.get("supports_apple11"),
        }
    if info.get("supports_apple11") is True or info.get("supports_apple10") is True:
        is_m5_plus = True
    elif info.get("supports_apple10") is False and info.get("supports_apple11") is not True:
        is_m5_plus = False
    else:
        candidates = (
            info.get("gpu_family"),
            info.get("architecture"),
            info.get("mlx_architecture"),
            info.get("metal_plugin_name"),
            info.get("device_name"),
            info.get("brand"),
            info.get("chip_family"),
        )
        is_m5_plus = any(_is_apple10_device_gen(str(cand)) for cand in candidates if cand)
    if not is_m5_plus:
        return False
    mac_ver = parse_version_tuple(platform.mac_ver()[0] if macos_version is None else macos_version)
    if mac_ver and not _version_ge(mac_ver, (26, 2)):
        return False
    return True


_VALID_FORCE_FUSED_DTYPE_NAMES: frozenset[str] = frozenset(
    {
        "bf16",
        "bfloat16",
        "mlx.core.bfloat16",
        "fp16",
        "float16",
        "mlx.core.float16",
    }
)


def _is_apple10_device_gen(device_gen: str | int | bool | None) -> bool:
    """Return True iff `device_gen` identifies Apple10+ (M5+ / NAX) silicon."""
    if isinstance(device_gen, bool):
        return device_gen
    if device_gen is None:
        return detect_apple10_d256_force_fused()
    if isinstance(device_gen, int):
        return device_gen >= 10
    if isinstance(device_gen, str):
        s = device_gen.strip().lower()
        if not s:
            return False
        m_apple = re.search(r"apple(?:_?gpu)?_?(\d+)", s)
        if m_apple is not None:
            return int(m_apple.group(1)) >= 10
        m_g = re.search(r"(?:^|_)g(\d+)(?:[a-z]?)(?:$|[^a-z0-9])", s)
        if m_g is not None:
            return int(m_g.group(1)) >= 17
        m_chip = re.search(r"(?:^|[^a-z0-9])m(\d+)(?:$|[^a-z0-9])", s)
        if m_chip is not None:
            return int(m_chip.group(1)) >= 5
        return False
    return False


def should_force_fused_d256_sdpa(
    q_len: int,
    gqa: int,
    head_dim: int,
    device_gen: str | int | bool | None = None,
    *,
    dtype: Any = None,
    is_gpu: bool | None = None,
) -> bool:
    """Unified two-regime Apple10 (M5+) `D=256` SDPA `force_fused=True` predicate (`fs-jkxx`).

    Returns ``True`` strictly when:
    - ``head_dim == 256`` (strictly excludes ``D=512``, ``D=128``, etc.)
    - ``q_len > 0`` and ``gqa > 0``
    - ``(q_len * gqa <= 32) or (q_len >= 128)`` (unlocks Apple10 NAX FlashAttention for
      ``L_q >= 128`` while guarding the ``q_len * gqa > 32 and q_len < 128`` MLX
      vector-SDPA crash/slowdown band)
    - ``dtype`` (when provided) is BF16 or FP16 (excludes FP32)
    - ``is_gpu`` (when provided) is ``True`` (excludes CPU execution)
    - ``device_gen`` identifies Apple10+ / M5+ (strictly false on Apple9 / M4 and unknown
      hosts; ``None`` delegates to ``detect_apple10_d256_force_fused()``).
    """
    if isinstance(head_dim, bool) or int(head_dim) != 256:
        return False
    if isinstance(q_len, bool) or isinstance(gqa, bool):
        return False
    q_l = int(q_len)
    g = int(gqa)
    if q_l <= 0 or g <= 0:
        return False
    if not ((q_l * g <= 32) or (q_l >= 128)):
        return False
    if is_gpu is False:
        return False
    if dtype is not None:
        dt_str = str(dtype).strip().lower()
        if dt_str not in _VALID_FORCE_FUSED_DTYPE_NAMES:
            return False
    return _is_apple10_device_gen(device_gen)


def supports_metal4_fp16(hw: dict[str, Any] | None = None) -> bool:
    """Return True if host supports Metal 4 MPP FP16 tensor operations (macOS >= 26.0, Apple9+)."""
    info = hw if hw is not None else probe_host_hardware()
    if info.get("system") != "Darwin" or info.get("machine") != "arm64":
        return False
    if info.get("supports_metal4") is False:
        return False
    os_ver = parse_version_tuple(info.get("macos_version"))
    if os_ver and not _version_ge(os_ver, (26, 0)):
        return False
    if info.get("supports_metal4") is True:
        return True
    if (
        info.get("supports_apple11") is True
        or info.get("supports_apple10") is True
        or info.get("supports_apple9") is True
    ):
        return True
    fam_num = (
        _parse_apple_gpu_family_num(info.get("gpu_family"))
        or _parse_apple_gpu_family_num(info.get("mlx_architecture"))
        or _parse_apple_gpu_family_num(info.get("metal_plugin_name"))
    )
    if fam_num is not None:
        return fam_num >= 9
    chip_gen = _parse_apple_chip_gen(info.get("brand")) or _parse_apple_chip_gen(info.get("chip_family"))
    if chip_gen is not None:
        return chip_gen >= 3
    return _identify_chip_profile(str(info.get("brand") or "")) is not None


def supports_metal4_bf16(hw: dict[str, Any] | None = None) -> bool:
    """Return True if host supports Metal 4 MPP BF16 tensor operands (macOS >= 26.1, Apple9+)."""
    info = hw if hw is not None else probe_host_hardware()
    if not supports_metal4_fp16(info):
        return False
    os_ver = parse_version_tuple(info.get("macos_version"))
    if os_ver and not _version_ge(os_ver, (26, 1)):
        return False
    return True


supports_metal4_mpp_fp16 = supports_metal4_fp16
supports_metal4_mpp_bf16 = supports_metal4_bf16


def default_roofline_ceilings(hw: dict[str, Any] | None = None) -> tuple[float, float]:
    """Return empirical `(gpu_tf, dram_gbs)` roofline defaults for the detected M4/M5 chip."""
    info = hw if hw is not None else probe_host_hardware()
    profile = _identify_chip_profile(str(info.get("brand") or ""))
    if profile is not None:
        gpu_tf = float(profile["empirical_gpu_tf"])
        dram_gbs = float(profile["empirical_dram_gbs"])
        # Scale lower-bin Max SKUs (32 GPU cores vs 40 GPU cores, 3/4 memory bus)
        if profile["chip_family"] in ("M4 Max", "M5 Max") and info.get("gpu_cores") == 32:
            gpu_tf = round(gpu_tf * 0.8, 2)
            dram_gbs = round(dram_gbs * 0.75, 1)
        elif profile["chip_family"] == "M5 Ultra" and info.get("gpu_cores") == 64:
            gpu_tf = round(gpu_tf * 0.8, 2)
        return gpu_tf, dram_gbs
    return 7.4, 200.0


def evaluate_hardware_support(
    hw: dict[str, Any] | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate detected hardware against the 6-chip M4/M5 capability matrix (and primary M4 Pro baseline)."""
    info = hw if hw is not None else probe_host_hardware()
    ref = TESTED_REFERENCE_HARDWARE
    mismatches: list[str] = []

    is_darwin_arm = info.get("system") == "Darwin" and info.get("machine") == "arm64"
    profile = _identify_chip_profile(str(info.get("brand") or ""))

    if is_darwin_arm and profile is not None:
        if info.get("cpu_cores") is not None and int(info["cpu_cores"]) not in profile["cpu_cores"]:
            mismatches.append(f"cpu_cores={info.get('cpu_cores')} (expected {profile['cpu_cores']} for {profile['chip_family']})")
        if info.get("gpu_cores") is not None and int(info["gpu_cores"]) not in profile["gpu_cores"]:
            mismatches.append(f"gpu_cores={info.get('gpu_cores')} (expected {profile['gpu_cores']} for {profile['chip_family']})")
        if info.get("ane_cores") is not None and int(info["ane_cores"]) != profile["ane_cores"]:
            mismatches.append(f"ane_cores={info.get('ane_cores')} (expected {profile['ane_cores']})")
        if info.get("mem_gb") is not None and int(info["mem_gb"]) > 0 and int(info["mem_gb"]) not in profile["mem_gb"]:
            mismatches.append(f"memory={info.get('mem_gb')} GB (expected {profile['mem_gb']} GB for {profile['chip_family']})")
        return (len(mismatches) == 0), mismatches, info

    if not is_darwin_arm:
        mismatches.append(f"platform={info.get('system')}/{info.get('machine')} (tested Darwin/arm64)")
    if info.get("brand") != ref["brand"]:
        mismatches.append(f"chip={info.get('brand')!r} (supported: {', '.join(SUPPORTED_APPLE_SILICON_PROFILES)})")
    if info.get("hw_model") != ref["hw_model"]:
        mismatches.append(f"model={info.get('hw_model')!r} (tested {ref['hw_model']!r})")
    if info.get("mem_gb") != ref["mem_gb"]:
        mismatches.append(f"memory={info.get('mem_gb')} GB (tested {ref['mem_gb']} GB)")
    if (
        info.get("cpu_cores") != ref["cpu_cores"]
        or info.get("perf_cores") != ref["perf_cores"]
        or info.get("eff_cores") != ref["eff_cores"]
    ):
        mismatches.append(
            f"cpu_cores={info.get('cpu_cores')} ({info.get('perf_cores')}P+{info.get('eff_cores')}E; "
            f"tested {ref['cpu_cores']} [{ref['perf_cores']}P+{ref['eff_cores']}E])"
        )
    if info.get("gpu_cores") != ref["gpu_cores"]:
        mismatches.append(f"gpu_cores={info.get('gpu_cores')} (tested {ref['gpu_cores']})")
    if info.get("ane_cores") != ref["ane_cores"]:
        mismatches.append(f"ane_cores={info.get('ane_cores')} (tested {ref['ane_cores']})")

    return (len(mismatches) == 0), mismatches, info


def preflight_silicon_env(
    require_mlx_min: str = "0.32.4",
    check_tf32: bool = False,
    strict: bool = False,
    *,
    hw: dict[str, Any] | None = None,
    require_tf32_off: bool = False,
    require_coreai_export: bool = False,
    require_coreai_runtime: bool = False,
) -> dict[str, Any]:
    """Run hardware, macOS/SDK, MLX floor, Core AI export/runtime, NAX, and TF32 environment preflight checks."""
    hw_info = probe_host_hardware() if hw is None else hw
    matched, hw_mismatches, _ = evaluate_hardware_support(hw_info)
    warnings: list[str] = []
    errors: list[str] = []

    if not matched:
        warnings.append(f"Unsupported/unvalidated hardware profile: {', '.join(hw_mismatches)}")

    mlx_ver = hw_info.get("mlx_version")
    min_tuple = parse_version_tuple(require_mlx_min)
    cur_tuple = parse_version_tuple(mlx_ver)
    mlx_meets_min = bool(mlx_ver and _version_ge(cur_tuple, min_tuple))
    if mlx_ver is None:
        msg = f"mlx is not installed (required >= {require_mlx_min})"
        (errors if strict else warnings).append(msg)
    elif not mlx_meets_min:
        msg = f"mlx=={mlx_ver} is below required minimum {require_mlx_min}"
        (errors if strict else warnings).append(msg)

    a10_nax = supports_apple10_nax(hw_info)
    a11_gpu = supports_apple11(hw_info)
    m4_fp16 = supports_metal4_fp16(hw_info)
    m4_bf16 = supports_metal4_bf16(hw_info)

    if hw_info.get("mlx_metal_no_nax"):
        warnings.append("MLX_METAL_NO_NAX is set; Apple10/M5 NAX acceleration is disabled.")

    os_ver = parse_version_tuple(hw_info.get("macos_version"))
    if hw_info.get("system") == "Darwin" and os_ver and not _version_ge(os_ver, (26, 0)):
        warnings.append(f"macOS {hw_info.get('macos_version')} < 26.0; Metal 4 MPP kernels are unavailable.")
    elif hw_info.get("system") == "Darwin" and os_ver and not _version_ge(os_ver, (26, 1)):
        warnings.append(f"macOS {hw_info.get('macos_version')} < 26.1; Metal 4 MPP BF16 tensor operands are unavailable.")

    tf32_enabled = bool(hw_info.get("mlx_enable_tf32", True))
    if check_tf32:
        if hw_info.get("mlx_enable_tf32_env") is None and tf32_enabled:
            warnings.append(
                "MLX_ENABLE_TF32 is unset (defaults to 1, cached on first MLX call); "
                "set MLX_ENABLE_TF32=0 before process launch for strict FP32 parity on Apple10/NAX."
            )
        elif tf32_enabled:
            warnings.append(
                "MLX_ENABLE_TF32=1 enables TF32 on eligible FP32 NAX GEMM/SDPA paths; "
                "record this setting in FP32 benchmarks or set MLX_ENABLE_TF32=0 for strict FP32."
            )
    if require_tf32_off and tf32_enabled:
        errors.append("MLX_ENABLE_TF32=0 is required for strict FP32 parity runs (currently enabled).")

    core_ai = hw_info.get("core_ai") if isinstance(hw_info.get("core_ai"), dict) else probe_core_ai_support(hw_info)
    export_ready = bool(core_ai.get("export_ready", False))
    runtime_ready = bool(core_ai.get("runtime_ready", False))
    if core_ai.get("coreai_torch_version") is not None and core_ai.get("coreai_torch_ge_041") is False:
        warnings.append(
            f"coreai-torch=={core_ai.get('coreai_torch_version')} produces broken OS 27 beta 2+ exports; upgrade to >=0.4.1."
        )
    if require_coreai_export and not export_ready:
        errors.append(
            f"Core AI offline export requires coreai-torch >= 0.4.1 (detected {core_ai.get('coreai_torch_version')!r})."
        )
    if require_coreai_runtime and not runtime_ready:
        errors.append(
            f"Core AI OS runtime requires macOS >= 27.0, USE_OS_COREAI=1, and active delegate "
            f"(macos={hw_info.get('macos_version')!r}, use_os_coreai={core_ai.get('use_os_coreai')}, "
            f"coreai_runtime={core_ai.get('coreai_runtime_version')!r}, delegate={core_ai.get('delegate_supported')!r})."
        )

    ok = len(errors) == 0 and (matched or not strict)
    report: dict[str, Any] = {
        "ok": ok,
        "matched_supported_silicon": matched,
        "warnings": warnings,
        "errors": errors,
        "hardware": hw_info,
        "mlx_version": mlx_ver,
        "require_mlx_min": require_mlx_min,
        "mlx_meets_min": mlx_meets_min,
        "supports_apple10_nax": a10_nax,
        "supports_apple11": a11_gpu,
        "supports_metal4_fp16": m4_fp16,
        "supports_metal4_bf16": m4_bf16,
        "tf32_enabled": tf32_enabled,
        "mlx_metal_no_nax": bool(hw_info.get("mlx_metal_no_nax", False)),
        "core_ai": core_ai,
        "coreai_export_ready": export_ready,
        "coreai_runtime_ready": runtime_ready,
    }
    if strict and not ok:
        details = "; ".join(errors or warnings)
        raise RuntimeError(f"Apple Silicon preflight failed: {details}")
    return report


def format_hardware_summary(hw: dict[str, Any]) -> str:
    cpu_topo = hw.get("cpu_topology") or _format_cpu_topology(
        hw.get("perf_cores"),
        hw.get("eff_cores"),
        hw.get("perflevel0_name"),
        hw.get("perflevel1_name"),
        perflevel2_cores=hw.get("perflevel2_cores"),
        perflevel2_name=hw.get("perflevel2_name"),
        perflevel0_cores=hw.get("perflevel0_cores"),
        perflevel1_cores=hw.get("perflevel1_cores"),
    )
    gpu_s = f"{hw['gpu_cores']} GPU cores" if hw.get("gpu_cores") is not None else "GPU cores unknown"
    if hw.get("gpu_family"):
        gpu_s = f"{gpu_s} ({hw['gpu_family']})"
    ane_s = f"{hw['ane_cores']} ANE cores" if hw.get("ane_cores") is not None else "ANE cores unknown"
    extras: list[str] = []
    if hw.get("macos_version"):
        os_s = f"macOS {hw['macos_version']}"
        if hw.get("macos_build"):
            os_s += f" ({hw['macos_build']})"
        extras.append(os_s)
    if hw.get("mlx_version"):
        extras.append(f"MLX {hw['mlx_version']}")
    if hw.get("thunderbolt"):
        extras.append(str(hw["thunderbolt"]))
    extra_str = f" | {' | '.join(extras)}" if extras else ""
    return (
        f"{hw.get('hw_model')} ({hw.get('system')}/{hw.get('machine')}) | "
        f"{hw.get('brand')} | {hw.get('mem_gb')} GB RAM | "
        f"{hw.get('cpu_cores')} CPU cores ({cpu_topo}) | {gpu_s} | {ane_s}{extra_str}"
    )


def format_hardware_warning(hw: dict[str, Any], mismatches: list[str]) -> str:
    ref = TESTED_REFERENCE_HARDWARE
    tested_line = (
        f"{ref['hw_model']} {ref['model_name']} ({ref['system']}/{ref['machine']}) | "
        f"{ref['brand']} | {ref['mem_gb']} GB RAM | "
        f"{ref['cpu_cores']} CPU cores ({ref['perf_cores']}P + {ref['eff_cores']}E) | "
        f"{ref['gpu_cores']} GPU cores | {ref['ane_cores']} ANE cores"
    )
    return "\n".join(
        [
            "[fast-silicon] WARNING: Untested hardware configuration detected!",
            f"  Detected : {format_hardware_summary(hw)}",
            f"  Tested on: {tested_line}",
            f"  Supported: {', '.join(SUPPORTED_APPLE_SILICON_PROFILES)}",
            f"  Differs  : {', '.join(mismatches)}",
            "  Note     : Primary reference baseline is a 48 GB Apple M4 Pro MacBook Pro "
            f"({ref['hw_model']}) with {ref['cpu_cores']} CPU cores ({ref['perf_cores']}P + {ref['eff_cores']}E), "
            f"{ref['gpu_cores']} GPU cores, and {ref['ane_cores']} ANE cores, with validated M4/M5 family profiles. "
            "Other Macs or memory sizes may hit OOMs, kernel compile limits, or lower throughput "
            "(set FAST_SILICON_NO_HW_WARN=1 to silence runtime warnings).",
        ]
    )


def warn_if_untested_hardware(*, stream: Any = None, once: bool = True) -> bool:
    """Warn once on stderr when running outside the validated M4/M5 Apple Silicon family matrix."""
    global _WARNED
    if os.environ.get("FAST_SILICON_NO_HW_WARN") == "1":
        matched, _, _ = evaluate_hardware_support()
        return matched
    if once and _WARNED:
        matched, _, _ = evaluate_hardware_support()
        return matched
    matched, mismatches, hw = evaluate_hardware_support()
    if not matched:
        _WARNED = True
        out = sys.stderr if stream is None else stream
        print(format_hardware_warning(hw, mismatches), file=out)
    return matched


def _normalize_compute_device_kind(value: Any) -> str:
    """Normalize Core ML / Core AI compute-device identifiers to ``ane``, ``gpu``, ``cpu``, or ``other``."""
    if value is None:
        return "unknown"
    text = str(value).strip()
    if not text:
        return "unknown"
    lower = text.lower()
    if "neural" in lower or lower in {"ane", "mlneuralenginecomputedevice"}:
        return "ane"
    if "gpu" in lower or lower in {"metal", "mlgpucomputedevice"}:
        return "gpu"
    if "cpu" in lower or lower in {"mlcpucomputedevice"}:
        return "cpu"
    return "other"


def extract_coreml_compute_plan_ops(plan: Any) -> list[dict[str, Any]]:
    """Extract normalized per-operation placement records from a ``coremltools`` ``MLComputePlan``."""
    struct = getattr(plan, "model_structure", None)
    prog = getattr(struct, "program", None) if struct is not None else None
    funcs = prog if isinstance(prog, Mapping) else getattr(prog, "functions", None)
    if funcs is None or not hasattr(funcs, "items"):
        return []

    records: list[dict[str, Any]] = []

    def _walk_block(fn_name: str, block: Any) -> None:
        for op in getattr(block, "operations", ()) or ():
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            est_cost = plan.get_estimated_cost_for_mlprogram_operation(op)
            pref_raw = getattr(usage, "preferred_compute_device", None) if usage is not None else None
            pref_name = type(pref_raw).__name__ if pref_raw is not None and not isinstance(pref_raw, str) else pref_raw
            sup_raw = getattr(usage, "supported_compute_devices", None) if usage is not None else ()
            sup_names = [
                _normalize_compute_device_kind(type(d).__name__ if not isinstance(d, str) else d)
                for d in (sup_raw or ())
            ]
            assigned = _normalize_compute_device_kind(pref_name)
            op_name = str(getattr(op, "operator_name", getattr(op, "name", "")))
            outputs = getattr(op, "outputs", ()) or ()
            out_names = [str(getattr(o, "name", o)) for o in outputs]
            est_weight = getattr(est_cost, "weight", None) if est_cost is not None else None
            records.append(
                {
                    "function": str(fn_name),
                    "op_name": out_names[0] if out_names else op_name,
                    "op_type": op_name,
                    "preferred_device": assigned,
                    "raw_preferred_device": str(pref_name) if pref_name is not None else None,
                    "supported_devices": sup_names,
                    "estimated_cost_weight": float(est_weight) if est_weight is not None else None,
                    "declined_reason": None,
                }
            )
            for sub in getattr(op, "blocks", ()) or ():
                _walk_block(fn_name, sub)

    for fn_name, fn in funcs.items():
        blk = getattr(fn, "block", None)
        if blk is not None:
            _walk_block(str(fn_name), blk)
    return records


def summarize_accelerator_placement(
    operations: Any,
    *,
    target_device: str = "ane",
    model_name: str = "<model>",
    include_ops: bool = False,
) -> dict[str, Any]:
    """Summarize accelerator placement, fallback rate, and declined-placement reasons (P4 probe)."""
    target = _normalize_compute_device_kind(target_device)
    counts: dict[str, int] = {"ane": 0, "gpu": 0, "cpu": 0, "other": 0, "unknown": 0}
    cost_weights: dict[str, float] = {"ane": 0.0, "gpu": 0.0, "cpu": 0.0, "other": 0.0, "unknown": 0.0}
    decline_reason_counts: dict[str, int] = {}
    fallback_ops: list[dict[str, Any]] = []
    normalized_ops: list[dict[str, Any]] = []

    for idx, entry in enumerate(operations or ()):
        if not isinstance(entry, dict):
            continue
        raw_dev = (
            entry.get("preferred_device")
            if entry.get("preferred_device") is not None
            else (
                entry.get("device")
                if entry.get("device") is not None
                else entry.get("compute_unit", entry.get("assigned_device"))
            )
        )
        dev = _normalize_compute_device_kind(raw_dev)
        counts[dev] = counts.get(dev, 0) + 1

        cost_val = entry.get("estimated_cost_weight", entry.get("cost_weight", entry.get("cost")))
        if isinstance(cost_val, (int, float)) and not isinstance(cost_val, bool):
            cost_weights[dev] = cost_weights.get(dev, 0.0) + float(cost_val)

        sup = [_normalize_compute_device_kind(s) for s in (entry.get("supported_devices") or ())]
        reason = (
            entry.get("declined_reason")
            or entry.get("decline_reason")
            or entry.get("fallback_reason")
            or entry.get("reason")
        )
        if reason is None and isinstance(entry.get("declined_placements"), dict):
            decl = entry["declined_placements"]
            reason = decl.get(target) or decl.get(target_device) or next(iter(decl.values()), None)
        reason_str = str(reason).strip() if reason is not None and str(reason).strip() else None

        op_rec = {
            "index": idx,
            "function": entry.get("function", "main"),
            "op_name": str(entry.get("op_name", entry.get("name", f"op_{idx}"))),
            "op_type": str(entry.get("op_type", entry.get("kind", entry.get("operator_name", "unknown")))),
            "preferred_device": dev,
            "supported_devices": sup,
            "declined_reason": reason_str,
            "estimated_cost_weight": (
                float(cost_val) if isinstance(cost_val, (int, float)) and not isinstance(cost_val, bool) else None
            ),
        }
        if include_ops:
            normalized_ops.append(op_rec)

        if dev != target or reason_str is not None:
            fallback_ops.append(op_rec)
            rkey = reason_str or f"placed_on_{dev}"
            decline_reason_counts[rkey] = decline_reason_counts.get(rkey, 0) + 1

    total = sum(counts.values())
    target_count = counts.get(target, 0)
    total_cost = sum(cost_weights.values())
    target_cost_share = round(cost_weights.get(target, 0.0) / total_cost * 100.0, 2) if total_cost > 0.0 else None

    out: dict[str, Any] = {
        "model_name": model_name,
        "target_device": target,
        "total_ops": total,
        "device_counts": {k: v for k, v in counts.items() if v > 0},
        "target_ops": target_count,
        "target_share_pct": round((target_count / total) * 100.0, 2) if total > 0 else 0.0,
        "target_cost_share_pct": target_cost_share,
        "all_on_target": total > 0 and target_count == total,
        "fallback_op_count": len(fallback_ops),
        "decline_reason_counts": decline_reason_counts,
        "fallback_ops": fallback_ops[:50],
    }
    if include_ops:
        out["operations"] = normalized_ops
    return out


_BINARY_FINGERPRINT_SUFFIXES: tuple[str, ...] = (".dylib", ".so", ".metallib")
_DEFAULT_MACHO_HEADER_BYTES: int = 65536
_MTLB_HEADER_BYTES: int = 88
_MTLB_SECTION_HASH_CAP: int = 8 * 1024 * 1024
_DEFAULT_HEADER_BYTE_HASH_CAP: int = 8 * 1024 * 1024
_EMPTY_SHA256: str = hashlib.sha256(b"").hexdigest()
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_B64_SHA256_RE = re.compile(r"^[A-Za-z0-9_-]{43}=?$")
_DRIVE_OR_SCHEME_RE = re.compile(r"^(?:[A-Za-z]:|[A-Za-z][A-Za-z0-9+.-]*://)")

_MH_MAGIC = 0xFEEDFACE
_MH_CIGAM = 0xCEFAEDFE
_MH_MAGIC_64 = 0xFEEDFACF
_MH_CIGAM_64 = 0xCFFAEDFE
_FAT_MAGIC = 0xCAFEBABE
_FAT_MAGIC_64 = 0xCAFEBABF
_LC_UUID = 0x1B


def _read_macos_version_and_build_fast() -> tuple[str | None, str | None]:
    """Read macOS ProductVersion and ProductBuildVersion without spawning `sw_vers` when possible."""
    compat = os.environ.get("SYSTEM_VERSION_COMPAT") == "1"
    plist_path = (
        "/System/Library/CoreServices/SystemVersionCompat.plist"
        if compat
        else "/System/Library/CoreServices/SystemVersion.plist"
    )
    ver: str | None = None
    build: str | None = None
    try:
        with open(plist_path, "rb") as fh:
            data = plistlib.load(fh)
        if isinstance(data, dict):
            raw_ver = data.get("ProductVersion")
            raw_build = data.get("ProductBuildVersion")
            if isinstance(raw_ver, str) and raw_ver.strip():
                ver = raw_ver.strip()
            if isinstance(raw_build, str) and raw_build.strip():
                build = raw_build.strip()
    except (OSError, plistlib.InvalidFileException, KeyError, ValueError):
        pass
    if not ver:
        try:
            mv = platform.mac_ver()[0]
        except (OSError, plistlib.InvalidFileException, KeyError, ValueError):
            mv = ""
        ver = mv.strip() if isinstance(mv, str) and mv.strip() else None
    if not build:
        raw = _run_cmd(["sw_vers", "-buildVersion"])
        build = raw.strip() if raw else None
    return ver, build


def _sanitize_record_relpath(raw: str) -> str:
    """Normalize a distribution RECORD path to a relative, PII-free POSIX key."""
    s = str(raw)
    if (
        s
        and s[0] not in ("/", ".", "~")
        and "\\" not in s
        and "//" not in s
        and "/." not in s
        and ":" not in s
    ):
        return s

    def _external_key(raw_str: str, posix_str: str) -> str:
        tag = hashlib.sha256(raw_str.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
        base = posixpath.basename(posix_str.rstrip("/"))
        if base in ("", ".", "..", "~") or ":" in base:
            base = "entry"
        return f"external/{tag}/{base}"

    raw_posix = s.replace("\\", "/")
    if raw_posix.startswith(("/", "~")) or _DRIVE_OR_SCHEME_RE.match(raw_posix):
        return _external_key(s, raw_posix)
    norm = posixpath.normpath(raw_posix)
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm in (".", "..", "~") or norm.startswith(("/", "../", "~")):
        return _external_key(s, raw_posix)
    return norm


def _decode_record_sha256(raw_hash: Any) -> str | None:
    """Decode a PEP 376 SHA-256 FileHash or 64-char hex digest strictly into lowercase 64-hex or None."""
    if raw_hash is None:
        return None
    if isinstance(raw_hash, str):
        val = raw_hash.strip()
        if not val:
            return None
        if val.startswith("sha256="):
            val = val[7:]
        elif "=" in val and not _B64_SHA256_RE.fullmatch(val):
            return None
        if len(val) == 64:
            low = val.lower()
            if _HEX64_RE.fullmatch(low):
                return low
        if _B64_SHA256_RE.fullmatch(val):
            try:
                decoded = base64.urlsafe_b64decode(val + "=" * (-len(val) % 4))
                if len(decoded) == 32:
                    return decoded.hex()
            except ValueError:
                return None
        return None
    mode = getattr(raw_hash, "mode", None)
    val = getattr(raw_hash, "value", None)
    if str(mode or "").lower() != "sha256" or not isinstance(val, str) or not val:
        return None
    return _decode_record_sha256(val)


def _matches_header_glob(relpath: str, header_globs: Sequence[str]) -> bool:
    for pat in header_globs:
        if any(ch in pat for ch in ("*", "?", "[")):
            if fnmatch.fnmatchcase(relpath, pat) or fnmatch.fnmatchcase(posixpath.basename(relpath), pat):
                return True
        elif relpath.endswith(pat):
            return True
    return False


def _sha256_file_mmap(path: str, size: int) -> str:
    """Hash a whole regular file via zero-copy mmap, refreshing size via fstat after open."""
    if size <= 0:
        return _EMPTY_SHA256
    with open(path, "rb") as fh:
        st_fd = os.fstat(fh.fileno())
        if not stat.S_ISREG(st_fd.st_mode):
            raise OSError("not a regular file")
        cur_size = int(st_fd.st_size)
        if cur_size <= 0:
            return _EMPTY_SHA256
        with mmap.mmap(fh.fileno(), cur_size, access=mmap.ACCESS_READ) as mm:
            return hashlib.sha256(mm).hexdigest()


def _extract_thin_macho_uuid(buf: memoryview | bytes) -> str | None:
    n = len(buf)
    if n < 28:
        return None
    magic_le = struct.unpack_from("<I", buf, 0)[0]
    if magic_le == _MH_MAGIC_64:
        if n < 32:
            return None
        endian, ncmds, sizeofcmds, off = "<", *struct.unpack_from("<II", buf, 16), 32
    elif magic_le == _MH_CIGAM_64:
        if n < 32:
            return None
        endian, ncmds, sizeofcmds, off = ">", *struct.unpack_from(">II", buf, 16), 32
    elif magic_le == _MH_MAGIC:
        endian, ncmds, sizeofcmds, off = "<", *struct.unpack_from("<II", buf, 16), 28
    elif magic_le == _MH_CIGAM:
        endian, ncmds, sizeofcmds, off = ">", *struct.unpack_from(">II", buf, 16), 28
    else:
        return None
    limit = min(n, off + sizeofcmds)
    for _ in range(min(ncmds, 4096)):
        if off + 8 > limit:
            break
        cmd, cmdsize = struct.unpack_from(f"{endian}II", buf, off)
        if cmdsize < 8 or off + cmdsize > limit:
            break
        if cmd == _LC_UUID and cmdsize >= 24:
            return str(uuid.UUID(bytes=bytes(buf[off + 8 : off + 24])))
        off += cmdsize
    return None


def _parse_macho_headers_from_stream(fh: Any, head: bytes, size: int) -> tuple[str, list[str]]:
    hdr_hasher = hashlib.sha256(head)
    head_len = len(head)
    uuids: list[str] = []
    if head_len >= 8:
        magic_be, nfat = struct.unpack_from(">II", head, 0)
        if magic_be in (_FAT_MAGIC, _FAT_MAGIC_64):
            entry_sz = 20 if magic_be == _FAT_MAGIC else 32
            for idx in range(min(nfat, 16)):
                pos = 8 + idx * entry_sz
                if pos + entry_sz > head_len:
                    break
                if magic_be == _FAT_MAGIC:
                    _ct, _cst, s_off, s_sz, _al = struct.unpack_from(">IIIII", head, pos)
                else:
                    _ct, _cst, s_off, s_sz, _al, _res = struct.unpack_from(">IIQQII", head, pos)
                if s_off >= size or s_sz <= 0:
                    continue
                s_len = min(s_sz, _DEFAULT_MACHO_HEADER_BYTES, size - s_off)
                if s_off + s_len <= head_len:
                    slice_bytes = head[s_off : s_off + s_len]
                else:
                    fh.seek(s_off)
                    slice_bytes = fh.read(s_len)
                    hdr_hasher.update(slice_bytes[max(0, head_len - s_off) :])
                u = _extract_thin_macho_uuid(slice_bytes)
                if u:
                    uuids.append(u)
        else:
            u = _extract_thin_macho_uuid(head)
            if u:
                uuids.append(u)
    return hdr_hasher.hexdigest(), sorted(dict.fromkeys(uuids))


def _empty_macho_details(*, full: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "header_sha256": _EMPTY_SHA256,
        "lc_uuids": [],
        "lc_uuid": None,
        "sha256": _EMPTY_SHA256,
    }
    if full:
        out["full_sha256"] = _EMPTY_SHA256
    return out


def _inspect_macho_binary(path: str, size: int, *, full: bool) -> dict[str, Any]:
    """Hash Mach-O header/load commands (or full file via mmap in full mode) and extract LC_UUID(s).

    In `fast` mode uses `read(65536)` instead of `mmap` on `.dylib`/`.so` to avoid macOS XNU
    AMFI/EndpointSecurity `mmap` hook latency spikes (~5-13 ms per Mach-O mapping).
    """
    if size <= 0:
        return _empty_macho_details(full=full)

    with open(path, "rb") as fh:
        st_fd = os.fstat(fh.fileno())
        if not stat.S_ISREG(st_fd.st_mode):
            raise OSError("not a regular file")
        cur_size = int(st_fd.st_size)
        if cur_size <= 0:
            return _empty_macho_details(full=full)
        head = fh.read(min(cur_size, _DEFAULT_MACHO_HEADER_BYTES))
        header_sha, uniq_uuids = _parse_macho_headers_from_stream(fh, head, cur_size)
        full_sha: str | None = None
        if full:
            map_size = int(os.fstat(fh.fileno()).st_size)
            if map_size <= 0:
                return _empty_macho_details(full=full)
            with mmap.mmap(fh.fileno(), map_size, access=mmap.ACCESS_READ) as mm:
                full_sha = hashlib.sha256(mm).hexdigest()

    out = {
        "header_sha256": header_sha,
        "lc_uuids": uniq_uuids,
        "lc_uuid": uniq_uuids[0] if uniq_uuids else None,
        "sha256": full_sha if full_sha is not None else header_sha,
    }
    if full_sha is not None:
        out["full_sha256"] = full_sha
    return out


def _empty_metallib_details(*, full: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mtlb_magic": False,
        "mtlb_file_size": None,
        "mtlb_sections": {},
        "mtlb_metadata_sha256": _EMPTY_SHA256,
        "sha256": _EMPTY_SHA256,
    }
    if full:
        out["full_sha256"] = _EMPTY_SHA256
    return out


def _inspect_metallib_binary(path: str, size: int, *, full: bool) -> dict[str, Any]:
    """Hash MTLB header + bounded function-list/metadata tables (or full file in full mode)."""
    if size <= 0:
        return _empty_metallib_details(full=full)

    with open(path, "rb") as fh:
        st_fd = os.fstat(fh.fileno())
        if not stat.S_ISREG(st_fd.st_mode):
            raise OSError("not a regular file")
        cur_size = int(st_fd.st_size)
        if cur_size <= 0:
            return _empty_metallib_details(full=full)
        hdr = fh.read(min(cur_size, _MTLB_HEADER_BYTES))
        is_mtlb = len(hdr) >= _MTLB_HEADER_BYTES and hdr[:4] == b"MTLB"
        mtlb_file_size: int | None = None
        sections: dict[str, list[int]] = {}
        ranges: list[tuple[int, int]] = []
        max_end = min(cur_size, _DEFAULT_MACHO_HEADER_BYTES) if not is_mtlb else _MTLB_HEADER_BYTES
        if is_mtlb:
            mtlb_file_size = int(struct.unpack_from("<Q", hdr, 0x10)[0])
            for sec_name, off_pos in (("func_list", 0x18), ("public_meta", 0x28), ("private_meta", 0x38)):
                sec_off, sec_sz = struct.unpack_from("<QQ", hdr, off_pos)
                hashed = 0
                if 0 < sec_sz and sec_off < cur_size:
                    end = min(cur_size, sec_off + sec_sz)
                    span = end - sec_off
                    if span <= _MTLB_SECTION_HASH_CAP:
                        ranges.append((sec_off, end))
                        hashed = span
                        if end > max_end:
                            max_end = end
                sections[sec_name] = [int(sec_off), int(sec_sz), int(hashed)]

        live_size = int(os.fstat(fh.fileno()).st_size)
        if live_size <= 0:
            return _empty_metallib_details(full=full)
        map_len = live_size if full else min(live_size, max_end)
        with mmap.mmap(fh.fileno(), map_len, access=mmap.ACCESS_READ) as mm:
            with memoryview(mm) as mv:
                mv_len = len(mv)
                meta_hasher = hashlib.sha256()
                if is_mtlb and mv_len >= _MTLB_HEADER_BYTES:
                    with mv[:_MTLB_HEADER_BYTES] as hdr_mv:
                        meta_hasher.update(hdr_mv)
                    for start, end in ranges:
                        if start < mv_len:
                            with mv[start : min(end, mv_len)] as sec_mv:
                                meta_hasher.update(sec_mv)
                else:
                    with mv[: min(mv_len, _DEFAULT_MACHO_HEADER_BYTES)] as head_mv:
                        meta_hasher.update(head_mv)
                meta_sha = meta_hasher.hexdigest()
                full_sha = hashlib.sha256(mv).hexdigest() if full else None

    out = {
        "mtlb_magic": is_mtlb,
        "mtlb_file_size": mtlb_file_size,
        "mtlb_sections": sections,
        "mtlb_metadata_sha256": meta_sha,
        "sha256": full_sha if full_sha is not None else meta_sha,
    }
    if full_sha is not None:
        out["full_sha256"] = full_sha
    return out


def _iter_dist_record_entries(dist_obj: Any) -> tuple[str, list[tuple[str, str, str | None]]]:
    """Return `(version, [(relpath, abs_path, record_sha256), ...])` for a Distribution or dict spec."""
    if isinstance(dist_obj, Mapping):
        version = str(dist_obj.get("version") or "unknown")
        root_raw = dist_obj.get("root")
        root = os.fspath(root_raw) if root_raw is not None else None
        entries: list[tuple[str, str, str | None]] = []
        for item in dist_obj.get("files") or ():
            if isinstance(item, Mapping):
                raw_rel = str(item.get("path") or item.get("relpath") or "")
                abs_raw = item.get("abs_path")
                rec_hash = _decode_record_sha256(
                    item.get("record_sha256") if "record_sha256" in item else item.get("hash")
                )
                abs_path = os.fspath(abs_raw) if abs_raw is not None else (os.path.join(root, raw_rel) if root else raw_rel)
            else:
                raw_rel = str(item)
                rec_hash = _decode_record_sha256(getattr(item, "hash", None))
                abs_path = os.path.join(root, raw_rel) if root else raw_rel
            entries.append((raw_rel, abs_path, rec_hash))
        return version, entries

    try:
        version = str(getattr(dist_obj, "version", "") or "unknown")
    except (OSError, UnicodeDecodeError, ValueError, csv.Error):
        version = "unknown"
    meta_path = getattr(dist_obj, "_path", None)
    root = str(meta_path.parent) if meta_path is not None and hasattr(meta_path, "parent") else None
    if meta_path is not None and root is not None:
        rec_path = os.path.join(str(meta_path), "RECORD")
        try:
            with open(rec_path, "r", encoding="utf-8", newline="") as fh:
                entries = []
                sep = os.sep
                for line in fh:
                    if not line or "\x00" in line:
                        continue
                    line_s = line.rstrip("\r\n")
                    if not line_s:
                        continue
                    if line_s[0] == '"':
                        row = next(csv.reader([line_s]), None)
                        if not row:
                            continue
                        raw_rel = row[0]
                        raw_h = row[1] if len(row) > 1 else ""
                    else:
                        raw_rel, _, rest = line_s.partition(",")
                        raw_h, _, _ = rest.partition(",")
                    if not raw_rel or "\x00" in raw_rel:
                        continue
                    rec_hash = _decode_record_sha256(raw_h) if raw_h else None
                    abs_path = f"{root}{sep}{raw_rel}" if not raw_rel.startswith(sep) else raw_rel
                    entries.append((raw_rel, abs_path, rec_hash))
                return version, entries
        except (OSError, UnicodeDecodeError, ValueError, csv.Error):
            pass

    locate = getattr(dist_obj, "locate_file", None)
    entries = []
    try:
        dist_files = getattr(dist_obj, "files", None) or ()
        for item in dist_files:
            raw_rel = str(item)
            if not raw_rel or "\x00" in raw_rel:
                continue
            rec_hash = _decode_record_sha256(getattr(item, "hash", None))
            if root is not None:
                abs_path = os.path.join(root, raw_rel)
            elif callable(locate):
                abs_path = os.fspath(locate(item))
            else:
                abs_path = raw_rel
            entries.append((raw_rel, abs_path, rec_hash))
    except (OSError, UnicodeDecodeError, ValueError, csv.Error):
        return version, []
    return version, entries


def fingerprint_mlx_from_records(
    dist_map: Mapping[str, Any],
    *,
    mode: str = "fast",
    distributions: Sequence[str] | None = None,
    header_globs: Sequence[str] = (".h", ".hpp"),
    system: str = "Darwin",
    macos_version: str | None = None,
    macos_build: str | None = None,
    include_timing: bool = False,
    header_byte_hash_cap: int = _DEFAULT_HEADER_BYTE_HASH_CAP,
) -> dict[str, Any]:
    """Build a deterministic, PII-free MLX/Metal runtime fingerprint from injected distribution metadata."""
    t0 = time.perf_counter() if include_timing else 0.0
    if mode not in ("fast", "full"):
        raise ValueError(f"Unsupported fingerprint mode {mode!r}; expected 'fast' or 'full'")

    def _finish(payload: dict[str, Any]) -> dict[str, Any]:
        if include_timing:
            payload["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return payload

    if system != "Darwin":
        return _finish(
            {
                "status": "unavailable",
                "reason": f"unsupported platform: {system}",
                "mode": mode,
                "digest_sha256": None,
                "packages": {},
                "binaries": {},
                "headers_digest_sha256": None,
                "macos_version": macos_version,
                "macos_build": None,
            }
        )

    target_names = tuple(distributions) if distributions is not None else tuple(dist_map.keys())
    selected = [(name, dist_map[name]) for name in sorted(dict.fromkeys(target_names)) if name in dist_map and dist_map[name] is not None]
    if not selected:
        return _finish(
            {
                "status": "unavailable",
                "reason": "no target MLX distributions installed",
                "mode": mode,
                "digest_sha256": None,
                "packages": {},
                "binaries": {},
                "headers_digest_sha256": None,
                "macos_version": macos_version,
                "macos_build": None,
            }
        )

    packages: dict[str, str] = {}
    binary_candidates: list[tuple[str, str, str, str | None]] = []
    header_candidates: list[tuple[str, str, str, str | None]] = []

    for dist_name, dist_obj in selected:
        version, entries = _iter_dist_record_entries(dist_obj)
        packages[str(dist_name)] = version
        for raw_rel, abs_path, rec_sha in entries:
            if not raw_rel or "\x00" in raw_rel or "\x00" in abs_path:
                continue
            rel = _sanitize_record_relpath(raw_rel)
            if rel.endswith(_BINARY_FINGERPRINT_SUFFIXES):
                binary_candidates.append((rel, str(dist_name), abs_path, rec_sha))
            elif header_globs and _matches_header_glob(rel, header_globs):
                header_candidates.append((rel, str(dist_name), abs_path, rec_sha))

    binary_candidates.sort(key=lambda row: (row[0], row[1]))
    header_candidates.sort(key=lambda row: (row[0], row[1]))

    full = mode == "full"
    binaries: dict[str, dict[str, Any]] = {}
    for rel, dist_name, abs_path, rec_sha in binary_candidates:
        key = rel if rel not in binaries else f"{dist_name}:{rel}"
        kind = "metallib" if rel.endswith(".metallib") else "macho"
        try:
            st = os.stat(abs_path)
            if not stat.S_ISREG(st.st_mode):
                binaries[key] = {
                    "distribution": dist_name,
                    "kind": kind,
                    "missing": False,
                    "unreadable": True,
                    "record_sha256": rec_sha,
                    "size": None,
                    "mtime_ns": None,
                    "sha256": None,
                }
                continue
            size = int(st.st_size)
            details = (
                _inspect_metallib_binary(abs_path, size, full=full)
                if kind == "metallib"
                else _inspect_macho_binary(abs_path, size, full=full)
            )
        except (OSError, ValueError) as exc:
            is_missing = isinstance(exc, (FileNotFoundError, NotADirectoryError))
            rec_err: dict[str, Any] = {
                "distribution": dist_name,
                "kind": kind,
                "missing": is_missing,
                "record_sha256": rec_sha,
                "size": None,
                "mtime_ns": None,
                "sha256": None,
            }
            if not is_missing:
                rec_err["unreadable"] = True
            binaries[key] = rec_err
            continue
        binaries[key] = {
            "distribution": dist_name,
            "kind": kind,
            "missing": False,
            "record_sha256": rec_sha,
            "size": size,
            "mtime_ns": int(st.st_mtime_ns),
            **details,
        }

    headers_hasher = hashlib.sha256()
    remaining_hdr_bytes = max(0, int(header_byte_hash_cap))
    for rel, _dist_name, abs_path, rec_sha in header_candidates:
        byte_sha: str | None = None
        try:
            st = os.stat(abs_path)
            if not stat.S_ISREG(st.st_mode):
                raise OSError("not a regular file")
            size_val: int | None = int(st.st_size)
            mtime_val: int | None = int(st.st_mtime_ns)
            missing = False
            if full:
                byte_sha = _sha256_file_mmap(abs_path, size_val)
            elif rec_sha is None and size_val <= remaining_hdr_bytes:
                byte_sha = _sha256_file_mmap(abs_path, size_val)
                remaining_hdr_bytes -= size_val
        except (OSError, ValueError):
            size_val = None
            mtime_val = None
            byte_sha = None
            missing = True
        headers_hasher.update(
            json.dumps([rel, size_val, mtime_val, rec_sha, byte_sha, missing], separators=(",", ":")).encode("utf-8")
        )
        headers_hasher.update(b"\n")
    headers_digest = headers_hasher.hexdigest()

    canonical = {
        "packages": packages,
        "binaries": binaries,
        "headers_digest_sha256": headers_digest,
        "macos_version": macos_version,
        "macos_build": macos_build,
    }
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return _finish(
        {
            "status": "ok",
            "mode": mode,
            "digest_sha256": digest,
            "packages": packages,
            "binaries": binaries,
            "headers_digest_sha256": headers_digest,
            "header_count": len(header_candidates),
            "macos_version": macos_version,
            "macos_build": macos_build,
        }
    )


def fingerprint_mlx_runtime_no_mlx(
    *,
    mode: str = "fast",
    distributions: Sequence[str] = ("mlx", "mlx-metal"),
    header_globs: Sequence[str] = (".h", ".hpp"),
    include_timing: bool = False,
) -> dict[str, Any]:
    """Fingerprint installed MLX/Metal binaries, AIR metadata, and headers without importing `mlx`.

    Pure stdlib (`importlib.metadata`, `mmap`, `hashlib`, `struct`, `plistlib`). Never touches Metal or GPU locks.
    `mode="fast"` (default, `< 50 ms` target) combines PEP 376 `RECORD` SHA-256 + `stat` + zero-copy `mmap` of
    `MTLB` header/function-list/metadata tables and Mach-O headers/`LC_UUID`. `mode="full"` hashes full file bytes.
    """
    t0 = time.perf_counter() if include_timing else 0.0
    if mode not in ("fast", "full"):
        raise ValueError(f"Unsupported fingerprint mode {mode!r}; expected 'fast' or 'full'")

    sys_name = platform.system()
    if sys_name != "Darwin":
        out = fingerprint_mlx_from_records(
            {},
            mode=mode,
            distributions=distributions,
            header_globs=header_globs,
            system=sys_name,
            macos_version=None,
            macos_build=None,
            include_timing=False,
        )
        if include_timing:
            out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out

    macos_version, macos_build = _read_macos_version_and_build_fast()
    dist_map: dict[str, importlib.metadata.Distribution] = {}
    for name in dict.fromkeys(distributions):
        try:
            dist_map[name] = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue

    out = fingerprint_mlx_from_records(
        dist_map,
        mode=mode,
        distributions=distributions,
        header_globs=header_globs,
        system=sys_name,
        macos_version=macos_version,
        macos_build=macos_build,
        include_timing=False,
    )
    if include_timing:
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `fast-silicon-hw-check` (`python -m fast_shared.hw_check`)."""
    p = argparse.ArgumentParser(
        description="Check current MacBook/host specs against the validated M4/M5 Apple Silicon capability matrix."
    )
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON hardware report")
    p.add_argument("--strict", action="store_true", help="Exit with code 2 when host is outside validated M4/M5 profiles")
    p.add_argument("--quiet-ok", action="store_true", help="Suppress output when host is validated")
    args = p.parse_args(argv)

    matched, mismatches, hw = evaluate_hardware_support()
    if args.json:
        print(
            json.dumps(
                {
                    "matched_tested_baseline": matched,
                    "mismatches": mismatches,
                    "detected": hw,
                    "tested_reference": TESTED_REFERENCE_HARDWARE,
                    "supported_profiles": list(SUPPORTED_APPLE_SILICON_PROFILES.keys()),
                    "supports_apple10_nax": supports_apple10_nax(hw),
                    "supports_apple11": supports_apple11(hw),
                    "supports_metal4_fp16": supports_metal4_fp16(hw),
                    "supports_metal4_bf16": supports_metal4_bf16(hw),
                    "core_ai": hw.get("core_ai") or probe_core_ai_support(hw),
                },
                indent=2,
            )
        )
    elif not matched:
        print(format_hardware_warning(hw, mismatches), file=sys.stderr)
    elif not args.quiet_ok:
        print(f"[fast-silicon] Host verified: {format_hardware_summary(hw)} (matches tested baseline)")
    return 0 if (matched or not args.strict) else 2


__all__ = [
    "SUPPORTED_APPLE_SILICON_PROFILES",
    "TESTED_REFERENCE_HARDWARE",
    "apple_gpu_generation",
    "coreai_specialization_cache_key_parts",
    "default_roofline_ceilings",
    "detect_apple10_d256_force_fused",
    "evaluate_hardware_support",
    "extract_coreml_compute_plan_ops",
    "fingerprint_mlx_from_records",
    "fingerprint_mlx_runtime_no_mlx",
    "format_hardware_summary",
    "format_hardware_warning",
    "host_phys_memory_bytes",
    "host_phys_memory_gib",
    "main",
    "parse_version_tuple",
    "preflight_silicon_env",
    "probe_core_ai_support",
    "probe_host_hardware",
    "resolve_chip_slc_mib",
    "should_force_fused_d256_sdpa",
    "summarize_accelerator_placement",
    "supports_apple10_nax",
    "supports_apple11",
    "supports_metal4_bf16",
    "supports_metal4_fp16",
    "supports_metal4_mpp_bf16",
    "supports_metal4_mpp_fp16",
    "warn_if_untested_hardware",
]


if __name__ == "__main__":
    raise SystemExit(main())
