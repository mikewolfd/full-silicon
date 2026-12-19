"""Self-contained zero-dependency host hardware & burden telemetry probes.

Supports macOS (pure-stdlib ``ctypes`` against ``libSystem``, ``libproc``,
``IOKit``, ``CoreFoundation``, ``libobjc``/``Foundation``, and optional
``libIOReport``) and Linux (pure-stdlib ``/proc`` and ``/sys`` readers) with
graceful degradation to ``None``/``"unknown"`` whenever a platform symbol or
kernel interface is unavailable.

Hard invariants:
- Pure Python 3.12+ standard library only (zero ``fast_shared``, ``mlx``,
  ``numpy``, or third-party dependencies).
- No hot-path subprocesses in ``sample_burden()`` (steady-state ``< 5 ms`` on
  macOS, ``< 2 ms`` on Linux).
"""

from __future__ import annotations

import collections
import ctypes
import dataclasses
import os
import platform
import re
import select
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .placement import _get_libproc, read_darwin_pid_rusage

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GIB = float(1 << 30)
_MIB = float(1 << 20)

# Mach host_statistics64 / host_statistics constants (Darwin)
_MACH_HOST_CPU_LOAD_INFO = 3
_MACH_HOST_CPU_LOAD_INFO_COUNT = 4
_MACH_HOST_VM_INFO64 = 4
_MACH_HOST_VM_INFO64_COUNT = 104  # 416 bytes

# libproc constants (Darwin)
_PROC_PIDTASKINFO = 4
_PROC_PIDTASKINFO_SIZE = 96
_PROC_PIDT_SHORTBSDINFO = 13
_PROC_PIDT_SHORTBSDINFO_SIZE = 64

# CoreFoundation constants (Darwin)
_KCF_STRING_ENCODING_UTF8 = 0x08000100
_KCF_NUMBER_SINT64_TYPE = 4

# Darwin kern.memorystatus_vm_pressure_level codes
_DARWIN_VM_PRESSURE_MAP: dict[int, str] = {
    1: "normal",
    2: "warning",
    4: "critical",
}
_DARWIN_VM_SWAP_DISK_RESERVE_MIB = 4096.0

# Darwin kqueue EVFILT_MEMORYSTATUS & notifyd constants (<sys/event.h>, <notify.h>)
_EVFILT_MEMORYSTATUS: int = -14
_NOTE_MEMORYSTATUS_PRESSURE_NORMAL: int = 0x1
_NOTE_MEMORYSTATUS_PRESSURE_WARN: int = 0x2
_NOTE_MEMORYSTATUS_PRESSURE_CRITICAL: int = 0x4
_DARWIN_THERMAL_NOTIFY_NAME: bytes = b"com.apple.system.thermalpressurelevel"

# Darwin NSProcessInfoThermalState codes
_DARWIN_THERMAL_STATE_MAP: dict[int, str] = {
    0: "nominal",
    1: "fair",
    2: "serious",
    3: "critical",
}

# Known Apple Silicon families (ordered longest-first for substring match)
_APPLE_CHIP_SPECS: tuple[tuple[str, str, bool, bool, str, int], ...] = (
    # (brand_substring, chip_family, has_nax, default_has_eff_cores, gpu_family, default_ane_cores)
    ("Apple M6 Ultra", "M6 Ultra", True, True, "Apple11", 32),
    ("Apple M6 Max", "M6 Max", True, True, "Apple11", 32),
    ("Apple M6 Pro", "M6 Pro", True, True, "Apple11", 32),
    ("Apple M6", "M6", True, True, "Apple11", 32),
    ("Apple M5 Ultra", "M5 Ultra", True, False, "Apple10", 32),
    ("Apple M5 Max", "M5 Max", True, False, "Apple10", 16),
    ("Apple M5 Pro", "M5 Pro", True, False, "Apple10", 16),
    ("Apple M5", "M5", True, True, "Apple10", 16),
    ("Apple M4 Ultra", "M4 Ultra", False, True, "Apple9", 32),
    ("Apple M4 Max", "M4 Max", False, True, "Apple9", 16),
    ("Apple M4 Pro", "M4 Pro", False, True, "Apple9", 16),
    ("Apple M4", "M4", False, True, "Apple9", 16),
    ("Apple M3 Ultra", "M3 Ultra", False, True, "Apple9", 32),
    ("Apple M3 Max", "M3 Max", False, True, "Apple9", 16),
    ("Apple M3 Pro", "M3 Pro", False, True, "Apple9", 16),
    ("Apple M3", "M3", False, True, "Apple9", 16),
    ("Apple M2 Ultra", "M2 Ultra", False, True, "Apple8", 32),
    ("Apple M2 Max", "M2 Max", False, True, "Apple8", 16),
    ("Apple M2 Pro", "M2 Pro", False, True, "Apple8", 16),
    ("Apple M2", "M2", False, True, "Apple8", 16),
    ("Apple M1 Ultra", "M1 Ultra", False, True, "Apple7", 32),
    ("Apple M1 Max", "M1 Max", False, True, "Apple7", 16),
    ("Apple M1 Pro", "M1 Pro", False, True, "Apple7", 16),
    ("Apple M1", "M1", False, True, "Apple7", 16),
)

_APPLE_GEN_RE = re.compile(r"\bApple\s+M(\d+)(?:\s+(Pro|Max|Ultra))?\b", re.IGNORECASE)
_AGX_GEN_RE = re.compile(r"G(\d+)", re.IGNORECASE)
_MAC_MODEL_RE = re.compile(r"^Mac(\d+),", re.IGNORECASE)
_NODE_ID_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")
_WEIGHT_EXTENSIONS = (".safetensors", ".gguf", ".bin", ".npz", ".mlx")


# ---------------------------------------------------------------------------
# Self-Contained Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostHardwareProfile:
    """Static host hardware capabilities cached once at worker boot."""

    os: str
    arch: str
    hostname: str
    node_id: str
    brand: str
    chip_family: str | None
    hw_model: str
    mem_gb: float
    cpu_cores: int
    perf_cores: int
    eff_cores: int
    has_eff_cores: bool
    gpu_cores: int | None
    has_nax: bool
    ane_cores: int | None
    os_version: str
    cgroup_cpu_limit: float | None = None
    has_weights: list[str] = field(default_factory=list)
    gpu_family: str | None = None
    dual_ane: bool | None = None
    nperflevels: int = 0
    perflevel_cores: tuple[int, ...] = ()
    perflevel_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.dual_ane is None:
            object.__setattr__(
                self,
                "dual_ane",
                bool(self.ane_cores is not None and self.ane_cores >= 32),
            )
        if not isinstance(self.perflevel_cores, tuple):
            object.__setattr__(self, "perflevel_cores", tuple(int(c) for c in self.perflevel_cores))
        if not isinstance(self.perflevel_names, tuple):
            object.__setattr__(self, "perflevel_names", tuple(str(n) for n in self.perflevel_names))

    def to_dict(self) -> dict[str, Any]:
        return {
            "os": self.os,
            "arch": self.arch,
            "hostname": self.hostname,
            "node_id": self.node_id,
            "brand": self.brand,
            "chip_family": self.chip_family,
            "gpu_family": self.gpu_family,
            "hw_model": self.hw_model,
            "mem_gb": self.mem_gb,
            "cpu_cores": self.cpu_cores,
            "perf_cores": self.perf_cores,
            "eff_cores": self.eff_cores,
            "has_eff_cores": self.has_eff_cores,
            "gpu_cores": self.gpu_cores,
            "has_nax": self.has_nax,
            "ane_cores": self.ane_cores,
            "dual_ane": bool(self.dual_ane),
            "nperflevels": int(self.nperflevels),
            "perflevel_cores": list(self.perflevel_cores),
            "perflevel_names": list(self.perflevel_names),
            "os_version": self.os_version,
            "cgroup_cpu_limit": self.cgroup_cpu_limit,
            "has_weights": list(self.has_weights),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HostHardwareProfile:
        eff_cores = int(data.get("eff_cores", 0))
        raw_has_eff = data.get("has_eff_cores")
        has_eff_cores = (eff_cores > 0) if raw_has_eff is None else bool(raw_has_eff)
        gpu_raw = data.get("gpu_cores")
        ane_raw = data.get("ane_cores")
        ane_val = None if ane_raw is None else int(ane_raw)
        raw_dual_ane = data.get("dual_ane")
        dual_ane = (
            bool(ane_val is not None and ane_val >= 32)
            if raw_dual_ane is None
            else bool(raw_dual_ane)
        )
        cg_raw = data.get("cgroup_cpu_limit")
        weights_raw = data.get("has_weights") or []
        gpu_fam_raw = data.get("gpu_family")
        pl_cores_raw = data.get("perflevel_cores") or ()
        pl_names_raw = data.get("perflevel_names") or ()
        return cls(
            os=str(data.get("os", "")),
            arch=str(data.get("arch", "")),
            hostname=str(data.get("hostname", "")),
            node_id=str(data.get("node_id", "")),
            brand=str(data.get("brand", "")),
            chip_family=None if data.get("chip_family") is None else str(data["chip_family"]),
            gpu_family=None if gpu_fam_raw is None else str(gpu_fam_raw),
            hw_model=str(data.get("hw_model", "unknown")),
            mem_gb=float(data.get("mem_gb", 0.0)),
            cpu_cores=int(data.get("cpu_cores", 0)),
            perf_cores=int(data.get("perf_cores", 0)),
            eff_cores=eff_cores,
            has_eff_cores=has_eff_cores,
            gpu_cores=None if gpu_raw is None else int(gpu_raw),
            has_nax=bool(data.get("has_nax", False)),
            ane_cores=ane_val,
            dual_ane=dual_ane,
            nperflevels=int(data.get("nperflevels", 0)),
            perflevel_cores=tuple(int(c) for c in pl_cores_raw),
            perflevel_names=tuple(str(n) for n in pl_names_raw),
            os_version=str(data.get("os_version", "")),
            cgroup_cpu_limit=None if cg_raw is None else float(cg_raw),
            has_weights=[str(w) for w in weights_raw],
        )


@dataclass(frozen=True)
class HostBurdenSample:
    """Point-in-time host resource, thermal, UMA, swap, and GPU burden sample."""

    timestamp: float
    free_uma_gb: float | None = None
    total_mem_gb: float | None = None
    swap_used_mib: float | None = None
    swap_total_mib: float | None = None
    swap_free_mib: float | None = None
    swap_delta_10s_mib: float | None = None
    vm_pageouts: int | None = None
    vm_swapouts: int | None = None
    vm_pressure: str = "unknown"
    thermal_state: str = "unknown"
    cpu_load_1m: float | None = None
    cpu_util_pct: float | None = None
    agx_device_util_pct: float | None = None
    agx_renderer_util_pct: float | None = None
    agx_alloc_mem_gb: float | None = None
    agx_in_use_mem_gb: float | None = None
    agx_recovery_count: int | None = None
    gpu_active_mhz: float | None = None
    gpu_cltm_clamped_frac: float | None = None
    gpu_power_w: float | None = None
    power_mode: str | None = None
    sample_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_node_telemetry(self, **overrides: Any) -> Any:
        """Build a ``fast_worker.models.NodeTelemetry`` snapshot from this burden sample."""
        from .models import NodeTelemetry

        vm_raw = (self.vm_pressure or "unknown").strip().lower()
        vm_pressure = "warn" if vm_raw == "warning" else (vm_raw or "unknown")
        thermal_raw = (self.thermal_state or "unknown").strip().lower()
        thermal_state = thermal_raw or "unknown"
        kwargs: dict[str, Any] = {
            "free_uma_gb": self.free_uma_gb,
            "swap_used_mib": float(self.swap_used_mib) if self.swap_used_mib is not None else 0.0,
            "swap_free_mib": self.swap_free_mib,
            "swap_delta_10s_mib": (
                float(self.swap_delta_10s_mib) if self.swap_delta_10s_mib is not None else 0.0
            ),
            "vm_pressure": vm_pressure,
            "thermal_state": thermal_state,
            "agx_util_pct": (
                float(self.agx_device_util_pct) if self.agx_device_util_pct is not None else 0.0
            ),
            "gpu_cltm_frac": (
                float(self.gpu_cltm_clamped_frac)
                if self.gpu_cltm_clamped_frac is not None
                else 0.0
            ),
            "sampled_at": float(self.timestamp) if self.timestamp > 0.0 else time.time(),
        }
        if "swap_total_mib" in {f.name for f in dataclasses.fields(NodeTelemetry)}:
            kwargs["swap_total_mib"] = self.swap_total_mib
        kwargs.update(overrides)
        return NodeTelemetry(**kwargs)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HostBurdenSample:
        def _opt_float(key: str) -> float | None:
            v = data.get(key)
            return None if v is None else float(v)

        def _opt_int(key: str) -> int | None:
            v = data.get(key)
            return None if v is None else int(v)

        def _opt_str(key: str) -> str | None:
            v = data.get(key)
            return None if v is None else str(v)

        return cls(
            timestamp=float(data.get("timestamp", 0.0)),
            free_uma_gb=_opt_float("free_uma_gb"),
            total_mem_gb=_opt_float("total_mem_gb"),
            swap_used_mib=_opt_float("swap_used_mib"),
            swap_total_mib=_opt_float("swap_total_mib"),
            swap_free_mib=_opt_float("swap_free_mib"),
            swap_delta_10s_mib=_opt_float("swap_delta_10s_mib"),
            vm_pageouts=_opt_int("vm_pageouts"),
            vm_swapouts=_opt_int("vm_swapouts"),
            vm_pressure=str(data.get("vm_pressure") or "unknown"),
            thermal_state=str(data.get("thermal_state") or "unknown"),
            cpu_load_1m=_opt_float("cpu_load_1m"),
            cpu_util_pct=_opt_float("cpu_util_pct"),
            agx_device_util_pct=_opt_float("agx_device_util_pct"),
            agx_renderer_util_pct=_opt_float("agx_renderer_util_pct"),
            agx_alloc_mem_gb=_opt_float("agx_alloc_mem_gb"),
            agx_in_use_mem_gb=_opt_float("agx_in_use_mem_gb"),
            agx_recovery_count=_opt_int("agx_recovery_count"),
            gpu_active_mhz=_opt_float("gpu_active_mhz"),
            gpu_cltm_clamped_frac=_opt_float("gpu_cltm_clamped_frac"),
            gpu_power_w=_opt_float("gpu_power_w"),
            power_mode=_opt_str("power_mode"),
            sample_ms=float(data.get("sample_ms", 0.0)),
        )


@dataclass(frozen=True)
class ProcessInfo:
    """Observed host process record used for PGID tracking and quiescence scans."""

    pid: int
    ppid: int
    pgid: int
    cpu_pct: float
    rss_mib: float
    phys_footprint_mib: float | None
    command: str
    priority: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProcessInfo:
        pf = data.get("phys_footprint_mib")
        pr = data.get("priority")
        return cls(
            pid=int(data["pid"]),
            ppid=int(data.get("ppid", 0)),
            pgid=int(data.get("pgid", 0)),
            cpu_pct=float(data.get("cpu_pct", 0.0)),
            rss_mib=float(data.get("rss_mib", 0.0)),
            phys_footprint_mib=None if pf is None else float(pf),
            command=str(data.get("command", "")),
            priority=None if pr is None else int(pr),
        )


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class TelemetryProbe(Protocol):
    """Platform telemetry probe contract consumed by agents and schedulers."""

    def probe_hardware(self) -> HostHardwareProfile: ...

    def sample_burden(self) -> HostBurdenSample: ...

    def list_pgrp_pids(self, pgid: int) -> list[int]: ...

    def read_pgrp_footprint_mib(self, pgid: int) -> float: ...


# ---------------------------------------------------------------------------
# Pure Parsers & Helpers (Cross-Platform Unit-Testable)
# ---------------------------------------------------------------------------


def sanitize_node_id(hostname: str) -> str:
    """Return a deterministic sanitized short node identifier from ``hostname``."""
    raw = (hostname or "").strip().lower()
    if "." in raw:
        raw = raw.split(".", 1)[0]
    cleaned = _NODE_ID_CLEAN_RE.sub("-", raw).strip("-._")
    return cleaned or "node"


def _gpu_family_from_agx_plugin(agx_metal_plugin: str | None) -> str | None:
    if not agx_metal_plugin:
        return None
    m_agx = _AGX_GEN_RE.search(agx_metal_plugin)
    if not m_agx:
        return None
    g_num = int(m_agx.group(1))
    if g_num >= 17:
        return f"Apple{g_num - 7}"  # G17 -> Apple10, G18 -> Apple11, G19 -> Apple12
    if g_num in (15, 16):
        return "Apple9"
    if g_num == 14:
        return "Apple8"
    if g_num == 13:
        return "Apple7"
    return None


def detect_apple_silicon_profile(
    brand: str,
    *,
    hw_model: str = "",
    perflevel0_cpu: int | None = None,
    perflevel1_cpu: int | None = None,
    perflevel2_cpu: int | None = None,
    perflevel0_name: str | None = None,
    perflevel1_name: str | None = None,
    perflevel2_name: str | None = None,
    nperflevels: int | None = None,
    total_cores: int = 0,
    agx_metal_plugin: str | None = None,
    ane_cores: int | None = None,
) -> dict[str, Any]:
    """Classify Apple Silicon chip family, GPU family, NAX, Dual-ANE, and 2/3-level topology.

    Handles E-coreless chips (e.g. M5 Pro / M5 Max / M5 Ultra with 0 Efficiency cores
    or ``perflevel1`` reported as ``"Performance"``) and tri-cluster chips (e.g. M6
    with 2 Super + 4 Performance + 6 Efficiency cores via ``hw.perflevel2``) without
    importing MLX or allocating a Metal device.
    """
    brand_str = (brand or "").strip()
    brand_low = brand_str.lower()

    chip_family: str | None = None
    has_nax = False
    spec_has_eff: bool | None = None
    gpu_family: str | None = None
    spec_ane_cores: int | None = None

    for substr, family, nax, default_eff, default_gpu_fam, default_ane in _APPLE_CHIP_SPECS:
        if substr.lower() in brand_low:
            chip_family = family
            has_nax = nax
            spec_has_eff = default_eff
            gpu_family = default_gpu_fam
            spec_ane_cores = default_ane
            break

    if chip_family is None:
        m_gen = _APPLE_GEN_RE.search(brand_str)
        if m_gen:
            gen_num = int(m_gen.group(1))
            tier = m_gen.group(2)
            chip_family = f"M{gen_num}" + (f" {tier.title()}" if tier else "")
            has_nax = gen_num >= 5
            if gen_num >= 6:
                gpu_family = f"Apple{gen_num + 5}"
                spec_ane_cores = 32
            elif gen_num == 5:
                gpu_family = "Apple10"
                spec_ane_cores = 32 if (tier or "").lower() == "ultra" else 16
            elif gen_num in (3, 4):
                gpu_family = "Apple9"
                spec_ane_cores = 32 if (tier or "").lower() == "ultra" else 16
            elif gen_num == 2:
                gpu_family = "Apple8"
                spec_ane_cores = 32 if (tier or "").lower() == "ultra" else 16
            elif gen_num == 1:
                gpu_family = "Apple7"
                spec_ane_cores = 32 if (tier or "").lower() == "ultra" else 16

    # Secondary Apple10/Apple11/NAX detection from IOKit MetalPluginName (e.g. AGXG17*, AGXG18*)
    plugin_gpu_fam = _gpu_family_from_agx_plugin(agx_metal_plugin)
    if plugin_gpu_fam is not None:
        if gpu_family is None:
            gpu_family = plugin_gpu_fam
        if not has_nax:
            m_agx = _AGX_GEN_RE.search(agx_metal_plugin or "")
            if m_agx and int(m_agx.group(1)) >= 17:
                has_nax = True

    # Fallback Apple10 detection from hw_model only when brand gave no M-gen
    if not has_nax and chip_family is None and hw_model:
        m_hw = _MAC_MODEL_RE.match(hw_model.strip())
        if m_hw and int(m_hw.group(1)) >= 17:
            has_nax = True
            if gpu_family is None:
                gpu_family = "Apple10"

    # Resolve P-core / E-core counts cleanly across 2-level and 3-level (tri-cluster) topologies.
    l0 = perflevel0_cpu if (perflevel0_cpu is not None and perflevel0_cpu > 0) else 0
    l1 = perflevel1_cpu if (perflevel1_cpu is not None and perflevel1_cpu > 0) else 0
    l2 = perflevel2_cpu if (perflevel2_cpu is not None and perflevel2_cpu > 0) else 0
    l0_name = (perflevel0_name or "").strip()
    l1_name = (perflevel1_name or "").strip()
    l2_name = (perflevel2_name or "").strip()

    has_tri_cluster = l2 > 0 or (nperflevels is not None and nperflevels >= 3)
    raw_levels: list[tuple[int, int, str]] = [
        (0, l0, l0_name),
        (1, l1, l1_name),
        (2, l2, l2_name),
    ]
    present_levels = [(idx, cnt, name) for idx, cnt, name in raw_levels if cnt > 0]

    perflevel_cores: list[int] = []
    perflevel_names: list[str] = []
    if present_levels:
        p_total = 0
        e_total = 0
        for idx, cnt, raw_name in present_levels:
            low_name = raw_name.lower()
            if idx == 0:
                is_eff = "eff" in low_name
                default_lbl = "Super" if has_tri_cluster else "Performance"
            elif idx == 2:
                if low_name and ("perf" in low_name or "super" in low_name) and "eff" not in low_name:
                    is_eff = False
                else:
                    is_eff = True
                default_lbl = "Efficiency"
            else:
                if has_tri_cluster:
                    is_eff = "eff" in low_name
                    default_lbl = "Performance"
                elif low_name:
                    is_eff = "eff" in low_name
                    default_lbl = "Efficiency"
                elif spec_has_eff is False:
                    is_eff = False
                    default_lbl = "Performance"
                else:
                    is_eff = True
                    default_lbl = "Efficiency"

            if is_eff:
                e_total += cnt
            else:
                p_total += cnt
            perflevel_cores.append(int(cnt))
            perflevel_names.append(raw_name or default_lbl)

        perf_cores = p_total if p_total > 0 else max(0, total_cores - e_total)
        eff_cores = e_total
        eff_nperflevels = max(int(nperflevels or 0), max(idx for idx, _, _ in present_levels) + 1)
    else:
        perf_cores = max(0, total_cores)
        eff_cores = 0
        eff_nperflevels = int(nperflevels) if (nperflevels is not None and nperflevels > 0) else 0

    cpu_cores = total_cores if total_cores > 0 else (perf_cores + eff_cores)
    if perf_cores == 0 and cpu_cores > 0 and eff_cores == 0:
        perf_cores = cpu_cores

    resolved_ane = ane_cores if ane_cores is not None else spec_ane_cores
    dual_ane = bool(resolved_ane is not None and resolved_ane >= 32)

    return {
        "chip_family": chip_family,
        "gpu_family": gpu_family,
        "has_nax": has_nax,
        "cpu_cores": int(cpu_cores),
        "perf_cores": int(perf_cores),
        "eff_cores": int(eff_cores),
        "has_eff_cores": eff_cores > 0,
        "ane_cores": resolved_ane,
        "dual_ane": dual_ane,
        "nperflevels": int(eff_nperflevels),
        "perflevel_cores": tuple(perflevel_cores),
        "perflevel_names": tuple(perflevel_names),
    }


def read_vm_swap_disk_free_mib(path: str | os.PathLike[str] = "/private/var/vm") -> float | None:
    """Return unprivileged free disk space (MiB) on the Darwin VM swap volume.

    Uses ``os.statvfs(path)`` (zero subprocesses) and degrades cleanly to ``None``
    when the path or ``statvfs`` syscall is unavailable.
    """
    if not hasattr(os, "statvfs"):
        return None
    try:
        st = os.statvfs(path)
        block_size = int(st.f_frsize) if int(st.f_frsize) > 0 else int(st.f_bsize)
        avail_blocks = int(st.f_bavail)
        if block_size <= 0 or avail_blocks < 0:
            return None
        return float(avail_blocks * block_size) / _MIB
    except Exception:
        return None


def parse_xsw_usage(raw: bytes) -> dict[str, Any]:
    """Parse Darwin ``sysctlbyname("vm.swapusage")`` ``struct xsw_usage`` (``<QQQII``)."""
    if len(raw) < 32:
        raise ValueError(f"Expected >= 32 bytes for struct xsw_usage, got {len(raw)}")
    total_b, avail_b, used_b, pagesize, encrypted = struct.unpack_from("<QQQII", raw, 0)
    avail_mib = round(float(avail_b) / _MIB, 2)
    return {
        "total_bytes": int(total_b),
        "avail_bytes": int(avail_b),
        "used_bytes": int(used_b),
        "swap_total_mib": round(float(total_b) / _MIB, 2),
        "swap_avail_mib": avail_mib,
        "swap_free_mib": None if total_b == 0 else avail_mib,
        "swap_used_mib": round(float(used_b) / _MIB, 2),
        "pagesize": int(pagesize),
        "encrypted": bool(encrypted),
    }


def parse_vm_stat64_bytes(
    raw: bytes,
    page_size: int,
    *,
    pressure_level: str = "normal",
) -> float:
    """Compute available unified memory in GiB from Mach ``vm_statistics64`` bytes.

    Matches Apple Silicon UMA headroom accounting:
    ``reclaimable = (free - speculative) + external + purgeable``, plus bounded
    anonymous-page compression credit only when ``pressure_level`` is ``"normal"``
    and the compressor already holds compressed pages (``compressor_p > 0``).
    Volatile ``purgeable`` pages are excluded from the compressible anonymous base
    because XNU includes ``purgeable_count`` in ``internal_page_count`` and they
    are already credited 100% in ``reclaimable``.
    """
    if len(raw) < 152 or page_size <= 0:
        return 0.0
    free_p = int(struct.unpack_from("<I", raw, 0)[0])
    purgeable_p = int(struct.unpack_from("<I", raw, 88)[0])
    speculative_p = int(struct.unpack_from("<I", raw, 92)[0])
    compressor_p = int(struct.unpack_from("<I", raw, 128)[0])
    external_p = int(struct.unpack_from("<I", raw, 136)[0])
    internal_p = int(struct.unpack_from("<I", raw, 140)[0])
    compressed_p = int(struct.unpack_from("<Q", raw, 144)[0])

    if speculative_p > free_p:
        reclaimable_p = max(0, external_p) + max(0, purgeable_p)
    else:
        reclaimable_p = (free_p - speculative_p) + max(0, external_p) + max(0, purgeable_p)

    # Grant bounded compression credit only under normal pressure with an observed
    # compressor occupancy (do not invent 2:1 savings when compressor_p == 0, under
    # warning/critical/unknown pressure, or on purgeable pages already counted above).
    norm_pressure = (pressure_level or "unknown").strip().lower()
    credit_p = 0
    if norm_pressure == "normal" and compressor_p > 0:
        compressible_p = max(0, internal_p - max(0, purgeable_p))
        if (compressed_p // 2) >= compressor_p:
            credit_p = compressible_p // 2
        elif compressed_p > compressor_p:
            credit_p = max(
                0, compressible_p - (compressible_p * compressor_p) // compressed_p
            )

    avail_bytes = (reclaimable_p + credit_p) * int(page_size)
    return round(float(avail_bytes) / _GIB, 3)


def parse_vm_stat64_paging(raw: bytes) -> tuple[int, int] | None:
    """Extract cumulative ``(pageouts, swapouts)`` counters from Mach ``vm_statistics64`` bytes.

    Uses verified Darwin ABI offsets: ``pageouts`` at byte 40 (``uint64``) and
    ``swapouts`` at byte 120 (``uint64``). Returns ``None`` if ``raw`` is shorter
    than 128 bytes.
    """
    if len(raw) < 128:
        return None
    pageouts = int(struct.unpack_from("<Q", raw, 40)[0])
    swapouts = int(struct.unpack_from("<Q", raw, 120)[0])
    return pageouts, swapouts


def parse_proc_meminfo(text: str) -> dict[str, float | None]:
    """Parse Linux ``/proc/meminfo`` text into GiB/MiB memory & swap metrics."""
    kv_kib: dict[str, float] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        tokens = rest.strip().split()
        if not tokens:
            continue
        try:
            val = float(tokens[0])
        except ValueError:
            continue
        unit = tokens[1].lower() if len(tokens) > 1 else "kb"
        if unit in ("kb", "kib"):
            kib = val
        elif unit in ("mb", "mib"):
            kib = val * 1024.0
        elif unit in ("gb", "gib"):
            kib = val * 1024.0 * 1024.0
        elif unit == "b":
            kib = val / 1024.0
        else:
            kib = val
        kv_kib[key.strip()] = kib

    total_kib = kv_kib.get("MemTotal", 0.0)
    if "MemAvailable" in kv_kib:
        avail_kib = kv_kib["MemAvailable"]
    else:
        avail_kib = (
            kv_kib.get("MemFree", 0.0)
            + kv_kib.get("Buffers", 0.0)
            + kv_kib.get("Cached", 0.0)
            + kv_kib.get("SReclaimable", 0.0)
        )
    swap_total_kib = kv_kib.get("SwapTotal", 0.0)
    swap_free_kib = kv_kib.get("SwapFree", swap_total_kib)
    swap_used_kib = max(0.0, swap_total_kib - swap_free_kib)
    swap_free_mib: float | None = (
        round(max(0.0, swap_free_kib) / 1024.0, 2) if swap_total_kib > 0.0 else None
    )

    return {
        "total_mem_gb": round(total_kib / (1024.0 * 1024.0), 3),
        "free_uma_gb": round(avail_kib / (1024.0 * 1024.0), 3),
        "swap_total_mib": round(swap_total_kib / 1024.0, 2),
        "swap_used_mib": round(swap_used_kib / 1024.0, 2),
        "swap_free_mib": swap_free_mib,
    }


def parse_proc_stat(text: str) -> dict[str, int] | None:
    """Parse aggregate ``cpu `` tick counters from Linux ``/proc/stat``."""
    for line in text.splitlines():
        if line.startswith("cpu ") or line.startswith("cpu\t"):
            parts = line.split()
            if len(parts) < 5:
                return None
            try:
                vals = [int(p) for p in parts[1:]]
            except ValueError:
                return None
            # user, nice, system, idle, [iowait, irq, softirq, steal, ...]
            user = vals[0]
            nice = vals[1]
            system = vals[2]
            idle = vals[3]
            iowait = vals[4] if len(vals) > 4 else 0
            irq = vals[5] if len(vals) > 5 else 0
            softirq = vals[6] if len(vals) > 6 else 0
            steal = vals[7] if len(vals) > 7 else 0
            total = sum(vals[:8])
            idle_total = idle + iowait
            return {
                "user": user,
                "nice": nice,
                "system": system,
                "idle": idle,
                "iowait": iowait,
                "irq": irq,
                "softirq": softirq,
                "steal": steal,
                "total": total,
                "idle_total": idle_total,
            }
    return None


def compute_cpu_util_pct(
    prev_total: int,
    prev_idle: int,
    curr_total: int,
    curr_idle: int,
    *,
    wrap_bits: int | None = None,
) -> float | None:
    """Compute percentage CPU utilization ``[0.0, 100.0]`` between two tick samples."""
    if wrap_bits is not None:
        mask = (1 << wrap_bits) - 1
        d_total = (curr_total - prev_total) & mask
        d_idle = (curr_idle - prev_idle) & mask
    else:
        d_total = curr_total - prev_total
        d_idle = curr_idle - prev_idle
    if d_total <= 0:
        return None
    busy = max(0, min(d_total, d_total - d_idle))
    return round((busy * 100.0) / float(d_total), 2)


def parse_cgroup_cpu_max(text: str) -> float | None:
    """Parse Linux cgroup v2 ``cpu.max`` (``"<quota> <period>"`` or ``"max <period>"``)."""
    raw = (text or "").strip()
    if not raw:
        return None
    parts = raw.split()
    if len(parts) < 2:
        return None
    quota_s, period_s = parts[0], parts[1]
    if quota_s.lower() == "max":
        return None
    try:
        quota = float(quota_s)
        period = float(period_s)
    except ValueError:
        return None
    if quota <= 0.0 or period <= 0.0:
        return None
    return round(quota / period, 3)


def parse_cgroup_v1_cpu_quota(quota_text: str, period_text: str) -> float | None:
    """Parse Linux cgroup v1 ``cpu.cfs_quota_us`` and ``cpu.cfs_period_us``."""
    try:
        quota = float((quota_text or "").strip())
        period = float((period_text or "").strip())
    except ValueError:
        return None
    if quota <= 0.0 or period <= 0.0:
        return None
    return round(quota / period, 3)


def parse_proc_cpuinfo(text: str) -> dict[str, Any]:
    """Parse Linux ``/proc/cpuinfo`` for CPU model name and logical processor count."""
    processors = 0
    brand = ""
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        k = key.strip().lower()
        v = val.strip()
        if k == "processor":
            processors += 1
        elif not brand and k in ("model name", "hardware", "cpu model"):
            brand = v
    return {
        "brand": brand or "Unknown CPU",
        "cpu_cores": processors,
    }


def parse_proc_pid_stat(text: str) -> dict[str, Any] | None:
    """Parse Linux ``/proc/<pid>/stat`` safely even when ``comm`` contains spaces/parens."""
    raw = (text or "").strip()
    lparen = raw.find("(")
    rparen = raw.rfind(")")
    if lparen <= 0 or rparen <= lparen:
        return None
    try:
        pid = int(raw[:lparen].strip())
    except ValueError:
        return None
    comm = raw[lparen + 1 : rparen]
    rest = raw[rparen + 1 :].strip().split()
    # rest[0]=state, rest[1]=ppid, rest[2]=pgrp, rest[3]=session, ...
    # rest[11]=utime, rest[12]=stime, rest[15]=priority, rest[16]=nice, rest[21]=rss(pages)
    if len(rest) < 17:
        return None
    try:
        ppid = int(rest[1])
        pgrp = int(rest[2])
        utime = int(rest[11])
        stime = int(rest[12])
        priority = int(rest[15])
        nice = int(rest[16])
        rss_pages = int(rest[21]) if len(rest) > 21 else 0
    except ValueError:
        return None
    return {
        "pid": pid,
        "comm": comm,
        "state": rest[0],
        "ppid": ppid,
        "pgid": pgrp,
        "utime": utime,
        "stime": stime,
        "priority": priority,
        "nice": nice,
        "rss_pages": rss_pages,
    }


def parse_proc_pid_status(text: str) -> dict[str, int]:
    """Parse KiB memory fields (``VmRSS``, ``RssAnon``, ``VmSwap``) from ``/proc/<pid>/status``."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        if key in ("VmRSS", "VmSize", "VmSwap", "RssAnon", "RssFile", "RssShmem", "Pss"):
            parts = v.strip().split()
            if parts:
                try:
                    out[key] = int(parts[0])
                except ValueError:
                    pass
    return out


def parse_ps_aux_lines(lines: Iterable[str] | str) -> list[ProcessInfo]:
    """Parse ``ps aux`` output lines into ``ProcessInfo`` entries."""
    seq = lines.splitlines() if isinstance(lines, str) else lines
    results: list[ProcessInfo] = []
    for raw_line in seq:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 10)
        if len(parts) < 11:
            continue
        if parts[1].upper() == "PID":
            continue
        try:
            pid = int(parts[1])
            cpu_pct = float(parts[2])
            rss_kib = float(parts[5])
        except ValueError:
            continue
        results.append(
            ProcessInfo(
                pid=pid,
                ppid=0,
                pgid=0,
                cpu_pct=cpu_pct,
                rss_mib=round(rss_kib / 1024.0, 2),
                phys_footprint_mib=None,
                command=parts[10],
                priority=None,
            )
        )
    return results


def parse_ps_axo_lines(lines: Iterable[str] | str) -> list[ProcessInfo]:
    """Parse ``ps -axo pid=,ppid=,pgid=,%cpu=,rss=,pri=,command=`` lines into ``ProcessInfo``."""
    seq = lines.splitlines() if isinstance(lines, str) else lines
    results: list[ProcessInfo] = []
    for raw_line in seq:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 6)
        if len(parts) < 7:
            continue
        if parts[0].upper() == "PID":
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            pgid = int(parts[2])
            cpu_pct = float(parts[3])
            rss_kib = float(parts[4])
        except ValueError:
            continue
        try:
            priority: int | None = int(parts[5])
        except ValueError:
            priority = None
        results.append(
            ProcessInfo(
                pid=pid,
                ppid=ppid,
                pgid=pgid,
                cpu_pct=cpu_pct,
                rss_mib=round(rss_kib / 1024.0, 2),
                phys_footprint_mib=None,
                command=parts[6],
                priority=priority,
            )
        )
    return results


def scan_weight_dirs(dirs: Sequence[str | os.PathLike[str]] | None) -> list[str]:
    """Scan configured local weight cache directories (shallow, max depth 2) for model IDs."""
    if not dirs:
        return []
    found: set[str] = set()
    for raw_dir in dirs:
        base = Path(raw_dir)
        try:
            if not base.is_dir():
                continue
            for entry in base.iterdir():
                name = entry.name
                if name.startswith(".") or not entry.is_dir():
                    continue
                if name.startswith("models--"):
                    # Hugging Face hub cache naming convention: models--org--repo
                    found.add(name[len("models--") :].replace("--", "/"))
                    continue
                # Check direct children for weight files or config.json
                has_weight_marker = False
                try:
                    for sub in entry.iterdir():
                        sname = sub.name.lower()
                        if sname == "config.json" or sname.endswith(_WEIGHT_EXTENSIONS):
                            has_weight_marker = True
                            break
                except OSError:
                    continue
                if has_weight_marker:
                    found.add(name)
        except OSError:
            continue
    return sorted(found)


class _SwapDeltaTracker:
    """Thread-safe 10-second sliding ring computing ``swap_delta_10s_mib``."""

    def __init__(self, window_sec: float = 10.0) -> None:
        self._window_sec = float(window_sec)
        self._ring: collections.deque[tuple[float, float]] = collections.deque()

    def record(self, swap_used_mib: float, *, now_mono: float | None = None) -> float:
        ts = time.monotonic() if now_mono is None else float(now_mono)
        val = float(swap_used_mib)
        self._ring.append((ts, val))
        cutoff = ts - self._window_sec
        while len(self._ring) >= 2 and self._ring[1][0] <= cutoff:
            self._ring.popleft()
        if len(self._ring) <= 1:
            return 0.0
        return round(val - self._ring[0][1], 2)


# ---------------------------------------------------------------------------
# Darwin Zero-Subprocess Ctypes Probe
# ---------------------------------------------------------------------------


def compute_cltm_clamped_frac(state_ticks: Sequence[tuple[str, int]]) -> float | None:
    """Compute ``GPU_CLTM`` clamped residency fraction excluding ``OFF``/``IDLE`` ticks.

    Matches ``fast_shared.agx_telemetry.compute_cltm_metrics`` semantics so idle
    OFF residency never dilutes active CLTM clamping (e.g. 80% OFF + 20% P3_CLTM
    -> ``1.0``, not ``0.20``).
    """
    seen_ticks = 0
    non_off_ticks = 0
    clamped_ticks = 0
    for raw_name, raw_res in state_ticks:
        res = int(raw_res)
        if res <= 0:
            continue
        seen_ticks += res
        upper = str(raw_name).strip().upper()
        if upper in ("OFF", "IDLE", ""):
            continue
        non_off_ticks += res
        if upper not in ("NO_CLTM", "NONE"):
            clamped_ticks += res
    if seen_ticks <= 0:
        return None
    if non_off_ticks <= 0:
        return 0.0
    return round(max(0.0, min(1.0, float(clamped_ticks) / float(non_off_ticks))), 4)


def resolve_dvfs_state_freq_mhz(
    dvfs_mhz: Sequence[float],
    state_name: str,
    state_idx: int,
) -> float | None:
    """Map an IOReport GPUPH state name/index to MHz with ``P0`` and ``starts_with_off`` guards."""
    if not dvfs_mhz:
        return None
    upper = state_name.strip().upper()
    if upper in ("OFF", "IDLE", "P0", ""):
        return 0.0
    starts_with_off = float(dvfs_mhz[0]) == 0.0
    if upper.startswith("P") and upper[1:].isdigit():
        p_idx = int(upper[1:])
        if p_idx <= 0:
            return 0.0
        t_idx = p_idx if starts_with_off else (p_idx - 1)
        if 0 <= t_idx < len(dvfs_mhz):
            return float(dvfs_mhz[t_idx])
        return None
    if 0 <= state_idx < len(dvfs_mhz):
        return float(dvfs_mhz[state_idx])
    return None


class _DarwinIOReportReader:
    """Pruned driver-filtered ``libIOReport.dylib`` reader for AGX GPU stats.

    Filters channels directly via ``IOReportCopyChannelsForDriver`` on
    ``AGXAccelerator`` and prunes the subscription to 3 channels (``GPUPH``,
    ``GPU_CLTM``, ``GPU Energy``) so init stays ``< 15 ms`` and steady-state
    deltas run in ``~0.2–0.8 ms``.
    """

    def __init__(
        self,
        iokit: Any,
        cf: Any,
        agx_svc: int,
        dvfs_mhz: list[float],
    ) -> None:
        self._cf = cf
        self._iorep: Any = None
        self._sub: int = 0
        self._sub_ch: int = 0
        self._prev_sample: int = 0
        self._prev_mono: float = 0.0
        self._k_channels: int = 0
        self._dvfs_mhz = dvfs_mhz
        self._available = False
        self._init_subscription(iokit, cf, agx_svc)

    @property
    def available(self) -> bool:
        return self._available

    def _cfstr_to_py(self, ptr: Any) -> str:
        if not ptr or not self._cf:
            return ""
        if self._cf.CFGetTypeID(ptr) != self._cf.CFStringGetTypeID():
            return ""
        buf = ctypes.create_string_buffer(256)
        if self._cf.CFStringGetCString(ptr, buf, 256, _KCF_STRING_ENCODING_UTF8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def _init_subscription(self, iokit: Any, cf: Any, agx_svc: int) -> None:
        if not agx_svc:
            return
        try:
            iorep = ctypes.CDLL("/usr/lib/libIOReport.dylib")
            iorep.IOReportCopyChannelsForDriver.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            iorep.IOReportCopyChannelsForDriver.restype = ctypes.c_void_p
            iorep.IOReportCreateSubscription.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            iorep.IOReportCreateSubscription.restype = ctypes.c_void_p
            iorep.IOReportCreateSamples.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            iorep.IOReportCreateSamples.restype = ctypes.c_void_p
            iorep.IOReportCreateSamplesDelta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            iorep.IOReportCreateSamplesDelta.restype = ctypes.c_void_p
            iorep.IOReportChannelGetGroup.argtypes = [ctypes.c_void_p]
            iorep.IOReportChannelGetGroup.restype = ctypes.c_void_p
            iorep.IOReportChannelGetSubGroup.argtypes = [ctypes.c_void_p]
            iorep.IOReportChannelGetSubGroup.restype = ctypes.c_void_p
            iorep.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
            iorep.IOReportChannelGetChannelName.restype = ctypes.c_void_p
            iorep.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
            iorep.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p
            iorep.IOReportChannelGetFormat.argtypes = [ctypes.c_void_p]
            iorep.IOReportChannelGetFormat.restype = ctypes.c_int
            iorep.IOReportSimpleGetIntegerValue.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            iorep.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64
            iorep.IOReportStateGetCount.argtypes = [ctypes.c_void_p]
            iorep.IOReportStateGetCount.restype = ctypes.c_int32
            iorep.IOReportStateGetNameForIndex.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            iorep.IOReportStateGetNameForIndex.restype = ctypes.c_void_p
            iorep.IOReportStateGetResidency.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            iorep.IOReportStateGetResidency.restype = ctypes.c_int64
        except Exception:
            return

        self._iorep = iorep
        ch_dict = 0
        pruned_dict = 0
        pruned_arr = 0
        try:
            ch_dict = iorep.IOReportCopyChannelsForDriver(agx_svc, 0, None)
            if not ch_dict or cf.CFGetTypeID(ch_dict) != cf.CFDictionaryGetTypeID():
                return
            self._k_channels = cf.CFStringCreateWithCString(
                None, b"IOReportChannels", _KCF_STRING_ENCODING_UTF8
            )
            if not self._k_channels:
                return

            arr = cf.CFDictionaryGetValue(ch_dict, self._k_channels)
            if not arr or cf.CFGetTypeID(arr) != cf.CFArrayGetTypeID():
                return

            # Copy mutable dict + array so pruning never mutates an immutable CFArray
            pruned_dict = cf.CFDictionaryCreateMutableCopy(None, 0, ch_dict)
            pruned_arr = cf.CFArrayCreateMutableCopy(None, 0, arr)
            if not pruned_dict or not pruned_arr:
                return

            n = cf.CFArrayGetCount(pruned_arr)
            for idx in range(n - 1, -1, -1):
                item = cf.CFArrayGetValueAtIndex(pruned_arr, idx)
                if not item:
                    cf.CFArrayRemoveValueAtIndex(pruned_arr, idx)
                    continue
                grp = self._cfstr_to_py(iorep.IOReportChannelGetGroup(item))
                sgrp = self._cfstr_to_py(iorep.IOReportChannelGetSubGroup(item))
                name = self._cfstr_to_py(iorep.IOReportChannelGetChannelName(item))
                keep = (grp == "Energy Model" and "GPU" in name) or (
                    grp == "GPU Stats"
                    and sgrp
                    in (
                        "GPU Performance States",
                        "CLTM-induced GPU Performance States",
                    )
                )
                if not keep:
                    cf.CFArrayRemoveValueAtIndex(pruned_arr, idx)

            if cf.CFArrayGetCount(pruned_arr) <= 0:
                return

            cf.CFDictionarySetValue(pruned_dict, self._k_channels, pruned_arr)

            sub_ch = ctypes.c_void_p()
            sub = iorep.IOReportCreateSubscription(None, pruned_dict, ctypes.byref(sub_ch), 0, None)
            if not sub or not sub_ch.value:
                if sub:
                    cf.CFRelease(sub)
                if sub_ch.value:
                    cf.CFRelease(sub_ch.value)
                return

            self._sub = sub
            self._sub_ch = sub_ch.value
            self._prev_sample = iorep.IOReportCreateSamples(self._sub, self._sub_ch, None)
            self._prev_mono = time.monotonic()
            if not self._prev_sample:
                return
            self._available = True
        except Exception:
            self.close()
        finally:
            if pruned_arr:
                cf.CFRelease(pruned_arr)
            if pruned_dict:
                cf.CFRelease(pruned_dict)
            if ch_dict:
                cf.CFRelease(ch_dict)
            if not self._available:
                self.close()

    def sample_delta(self) -> tuple[float | None, float | None, float | None]:
        """Return ``(gpu_active_mhz, gpu_cltm_clamped_frac, gpu_power_w)`` since prior sample."""
        if not self._available or not self._sub or not self._prev_sample:
            return None, None, None

        cf = self._cf
        iorep = self._iorep
        now_mono = time.monotonic()
        dt_sec = now_mono - self._prev_mono

        cur_sample = 0
        delta = 0
        try:
            cur_sample = iorep.IOReportCreateSamples(self._sub, self._sub_ch, None)
            if not cur_sample:
                return None, None, None
            delta = iorep.IOReportCreateSamplesDelta(self._prev_sample, cur_sample, None)
            if not delta or cf.CFGetTypeID(delta) != cf.CFDictionaryGetTypeID():
                cf.CFRelease(cur_sample)
                cur_sample = 0
                return None, None, None

            # Swap baseline sample
            old_prev = self._prev_sample
            self._prev_sample = cur_sample
            cur_sample = 0
            self._prev_mono = now_mono
            cf.CFRelease(old_prev)

            arr = cf.CFDictionaryGetValue(delta, self._k_channels)
            if not arr or cf.CFGetTypeID(arr) != cf.CFArrayGetTypeID():
                return None, None, None

            gpu_active_mhz: float | None = None
            gpu_cltm_clamped_frac: float | None = None
            gpu_power_w: float | None = None

            count = cf.CFArrayGetCount(arr)
            for i in range(count):
                item = cf.CFArrayGetValueAtIndex(arr, i)
                if not item:
                    continue
                grp = self._cfstr_to_py(iorep.IOReportChannelGetGroup(item))
                sgrp = self._cfstr_to_py(iorep.IOReportChannelGetSubGroup(item))
                name = self._cfstr_to_py(iorep.IOReportChannelGetChannelName(item))
                fmt = int(iorep.IOReportChannelGetFormat(item))

                if grp == "Energy Model" and fmt == 1 and ("GPU Energy" == name or name == "GPU"):
                    raw_val = int(iorep.IOReportSimpleGetIntegerValue(item, 0))
                    unit = self._cfstr_to_py(iorep.IOReportChannelGetUnitLabel(item)).strip()
                    if dt_sec >= 0.002 and raw_val >= 0:
                        if unit == "nJ":
                            joules = raw_val * 1e-9
                        elif unit in ("uJ", "µJ"):
                            joules = raw_val * 1e-6
                        elif unit == "mJ":
                            joules = raw_val * 1e-3
                        elif unit == "J":
                            joules = float(raw_val)
                        else:
                            joules = raw_val * 1e-9
                        gpu_power_w = round(joules / dt_sec, 3)

                elif grp == "GPU Stats" and sgrp == "GPU Performance States" and fmt == 2:
                    nstates = int(iorep.IOReportStateGetCount(item))
                    active_ticks = 0
                    weighted_mhz = 0.0
                    total_ticks = 0
                    for s_idx in range(nstates):
                        res = int(iorep.IOReportStateGetResidency(item, s_idx))
                        if res <= 0:
                            continue
                        total_ticks += res
                        st_name = self._cfstr_to_py(iorep.IOReportStateGetNameForIndex(item, s_idx))
                        if st_name.strip().upper() in ("OFF", "IDLE", "P0", ""):
                            continue
                        freq = self._state_freq_mhz(st_name, s_idx)
                        if freq is not None and freq > 0.0:
                            active_ticks += res
                            weighted_mhz += res * freq
                    if active_ticks > 0:
                        gpu_active_mhz = round(weighted_mhz / float(active_ticks), 1)
                    elif total_ticks > 0 and self._dvfs_mhz:
                        gpu_active_mhz = 0.0

                elif grp == "GPU Stats" and sgrp == "CLTM-induced GPU Performance States" and fmt == 2:
                    nstates = int(iorep.IOReportStateGetCount(item))
                    cltm_states: list[tuple[str, int]] = []
                    for s_idx in range(nstates):
                        res = int(iorep.IOReportStateGetResidency(item, s_idx))
                        if res <= 0:
                            continue
                        st_name = self._cfstr_to_py(
                            iorep.IOReportStateGetNameForIndex(item, s_idx)
                        )
                        cltm_states.append((st_name, res))
                    cltm_val = compute_cltm_clamped_frac(cltm_states)
                    if cltm_val is not None:
                        gpu_cltm_clamped_frac = cltm_val

            return gpu_active_mhz, gpu_cltm_clamped_frac, gpu_power_w
        except Exception:
            return None, None, None
        finally:
            if delta:
                cf.CFRelease(delta)
            if cur_sample:
                cf.CFRelease(cur_sample)

    def _state_freq_mhz(self, state_name: str, state_idx: int) -> float | None:
        return resolve_dvfs_state_freq_mhz(self._dvfs_mhz, state_name, state_idx)

    def close(self) -> None:
        self._available = False
        cf = self._cf
        if cf is None:
            return
        for attr in ("_prev_sample", "_sub_ch", "_sub", "_k_channels"):
            ptr = getattr(self, attr, 0)
            if ptr:
                setattr(self, attr, 0)
                try:
                    cf.CFRelease(ptr)
                except Exception:
                    pass


class DarwinTelemetryProbe:
    """Zero-sudo macOS telemetry probe backed by pure-stdlib ``ctypes``."""

    agx_perf_min_interval_sec: float = 0.10

    def __init__(
        self,
        *,
        enable_ioreport: bool = True,
        weights_dirs: Sequence[str | os.PathLike[str]] | None = None,
        agx_perf_min_interval_sec: float = 0.10,
        proc_cpu_delta_window_sec: float = 2.0,
    ) -> None:
        self._lock = threading.Lock()
        self._weights_dirs = list(weights_dirs) if weights_dirs else []
        self._enable_ioreport = bool(enable_ioreport)
        self.agx_perf_min_interval_sec: float = max(0.0, float(agx_perf_min_interval_sec))
        self.proc_cpu_delta_window_sec: float = max(0.05, float(proc_cpu_delta_window_sec))
        self._proc_cpu_history: dict[int, tuple[str, list[tuple[float, int]]]] = {}
        self._timebase_ns_per_tick: float | None = None
        self._last_agx_perf_mono: float = 0.0
        self._last_agx_perf_vals: tuple[
            float | None, float | None, float | None, float | None, int | None
        ] | None = None
        self._hw_profile: HostHardwareProfile | None = None
        self._swap_tracker = _SwapDeltaTracker(window_sec=10.0)
        self._prev_cpu_ticks: tuple[int, int] | None = None
        self._last_cpu_util_pct: float | None = None
        self._last_cpu_util_mono: float = 0.0
        self._closed = False

        # C library handles (degrade cleanly to None off-Darwin or if missing)
        self._libsystem: Any = None
        self._libproc: Any = None
        self._iokit: Any = None
        self._cf: Any = None
        self._objc: Any = None
        self._objc_send_id: Any = None
        self._objc_send_long: Any = None
        self._objc_send_bool: Any = None
        self._ns_proc_info: int = 0
        self._sel_thermal: int = 0
        self._sel_low_power: int = 0

        self._agx_svc: int = 0
        self._cf_keys: dict[str, int] = {}
        self._dvfs_mhz: list[float] = []
        self._ioreport: _DarwinIOReportReader | None = None
        self._total_mem_gb: float | None = None

        if sys.platform == "darwin":
            self._init_darwin_handles()

    def _init_darwin_handles(self) -> None:
        # 1. libSystem (Mach + sysctlbyname)
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            lib.mach_host_self.argtypes = []
            lib.mach_host_self.restype = ctypes.c_uint32
            lib.mach_task_self.argtypes = []
            lib.mach_task_self.restype = ctypes.c_uint32
            lib.mach_port_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            lib.mach_port_deallocate.restype = ctypes.c_int
            lib.host_page_size.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
            lib.host_page_size.restype = ctypes.c_int
            lib.host_statistics.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.host_statistics.restype = ctypes.c_int
            lib.host_statistics64.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.host_statistics64.restype = ctypes.c_int
            lib.sysctlbyname.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.sysctlbyname.restype = ctypes.c_int
            if hasattr(lib, "mach_timebase_info"):
                lib.mach_timebase_info.argtypes = [ctypes.c_void_p]
                lib.mach_timebase_info.restype = ctypes.c_int
            self._libsystem = lib
            mem_bytes = self._sysctl_int(b"hw.memsize")
            if mem_bytes and mem_bytes > 0:
                self._total_mem_gb = round(float(mem_bytes) / _GIB, 2)
            # Capture initial CPU ticks so first sample_burden() has a delta
            self._prev_cpu_ticks = self._read_cpu_ticks()
        except Exception:
            self._libsystem = None

        # 2. libproc (shared singleton from placement: PGID enumeration + taskinfo + rusage V6/V4)
        self._libproc = _get_libproc()

        # 3. Objective-C runtime + Foundation (NSProcessInfo thermalState / low power mode)
        try:
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            msg_ptr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
            if msg_ptr:
                send_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
                    msg_ptr
                )
                send_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(
                    msg_ptr
                )
                send_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(
                    msg_ptr
                )
                send_bool_sel = ctypes.CFUNCTYPE(
                    ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
                )(msg_ptr)
                cls_ptr = objc.objc_getClass(b"NSProcessInfo")
                sel_proc = objc.sel_registerName(b"processInfo")
                sel_therm = objc.sel_registerName(b"thermalState")
                sel_lpm = objc.sel_registerName(b"isLowPowerModeEnabled")
                sel_resp = objc.sel_registerName(b"respondsToSelector:")
                if cls_ptr and sel_proc and sel_therm:
                    pinfo = send_id(cls_ptr, sel_proc)
                    if pinfo:
                        lpm_supported = bool(
                            sel_lpm and sel_resp and send_bool_sel(pinfo, sel_resp, sel_lpm)
                        )
                        self._objc = objc
                        self._objc_send_id = send_id
                        self._objc_send_long = send_long
                        self._objc_send_bool = send_bool
                        self._ns_proc_info = pinfo
                        self._sel_thermal = sel_therm
                        self._sel_low_power = sel_lpm if lpm_supported else 0
        except Exception:
            self._objc = None

        # 4. IOKit + CoreFoundation (AGXAccelerator PerformanceStatistics + DVFS + optional IOReport)
        try:
            iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
            iokit.IOServiceMatching.restype = ctypes.c_void_p
            iokit.IOServiceNameMatching.argtypes = [ctypes.c_char_p]
            iokit.IOServiceNameMatching.restype = ctypes.c_void_p
            iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
            iokit.IORegistryEntryCreateCFProperty.argtypes = [
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
            iokit.IOObjectRelease.argtypes = [ctypes.c_uint32]
            iokit.IOObjectRelease.restype = ctypes.c_int

            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
            cf.CFGetTypeID.restype = ctypes.c_ulong
            cf.CFArrayGetTypeID.restype = ctypes.c_ulong
            cf.CFDictionaryGetTypeID.restype = ctypes.c_ulong
            cf.CFNumberGetTypeID.restype = ctypes.c_ulong
            cf.CFStringGetTypeID.restype = ctypes.c_ulong
            cf.CFDataGetTypeID.restype = ctypes.c_ulong
            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            cf.CFDictionaryCreateMutableCopy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
            ]
            cf.CFDictionaryCreateMutableCopy.restype = ctypes.c_void_p
            cf.CFDictionarySetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_long
            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
            cf.CFArrayCreateMutableCopy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
            ]
            cf.CFArrayCreateMutableCopy.restype = ctypes.c_void_p
            cf.CFArrayRemoveValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
            cf.CFNumberGetValue.restype = ctypes.c_bool
            cf.CFDataGetLength.argtypes = [ctypes.c_void_p]
            cf.CFDataGetLength.restype = ctypes.c_long
            cf.CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
            cf.CFDataGetBytePtr.restype = ctypes.c_void_p

            self._iokit = iokit
            self._cf = cf

            # Pre-allocate static CFString keys
            for key_name in (
                "PerformanceStatistics",
                "Device Utilization %",
                "Renderer Utilization %",
                "Alloc system memory",
                "In use system memory",
                "recoveryCount",
                "gpu-core-count",
                "MetalPluginName",
                "MetalPluginClassName",
                "DeviceProperties",
                "ANEDevicePropertyNumANECores",
                "voltage-states9",
            ):
                ptr = cf.CFStringCreateWithCString(
                    None, key_name.encode("utf-8"), _KCF_STRING_ENCODING_UTF8
                )
                if ptr:
                    self._cf_keys[key_name] = ptr

            matching = iokit.IOServiceMatching(b"AGXAccelerator")
            if matching:
                svc = int(iokit.IOServiceGetMatchingService(0, matching))
                if svc:
                    self._agx_svc = svc
                    self._dvfs_mhz = self._read_gpu_dvfs_mhz()
                    if self._enable_ioreport:
                        reader = _DarwinIOReportReader(iokit, cf, svc, self._dvfs_mhz)
                        if reader.available:
                            self._ioreport = reader
                        else:
                            reader.close()
        except Exception:
            if self._ioreport is not None:
                try:
                    self._ioreport.close()
                except Exception:
                    pass
                self._ioreport = None
            if self._cf is not None:
                for ptr in self._cf_keys.values():
                    if ptr:
                        try:
                            self._cf.CFRelease(ptr)
                        except Exception:
                            pass
                self._cf_keys.clear()
            if self._agx_svc and self._iokit is not None:
                try:
                    self._iokit.IOObjectRelease(self._agx_svc)
                except Exception:
                    pass
                self._agx_svc = 0
            self._iokit = None
            self._cf = None

    def close(self) -> None:
        """Release cached CoreFoundation and IOKit handles cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._ioreport is not None:
                try:
                    self._ioreport.close()
                except Exception:
                    pass
                self._ioreport = None
            if self._cf is not None:
                for ptr in self._cf_keys.values():
                    if ptr:
                        try:
                            self._cf.CFRelease(ptr)
                        except Exception:
                            pass
                self._cf_keys.clear()
            if self._agx_svc and self._iokit is not None:
                try:
                    self._iokit.IOObjectRelease(self._agx_svc)
                except Exception:
                    pass
                self._agx_svc = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # --- Low-level Darwin readers ---

    def _sysctl_int(self, name: bytes) -> int | None:
        lib = self._libsystem
        if lib is None:
            return None
        try:
            buf = ctypes.create_string_buffer(8)
            sz = ctypes.c_size_t(8)
            if lib.sysctlbyname(name, ctypes.byref(buf), ctypes.byref(sz), None, 0) != 0:
                return None
            if sz.value == 4:
                return int(struct.unpack_from("<I", buf.raw, 0)[0])
            if sz.value == 8:
                return int(struct.unpack_from("<Q", buf.raw, 0)[0])
        except Exception:
            return None
        return None

    def _sysctl_str(self, name: bytes) -> str:
        lib = self._libsystem
        if lib is None:
            return ""
        try:
            sz = ctypes.c_size_t(0)
            if lib.sysctlbyname(name, None, ctypes.byref(sz), None, 0) != 0 or sz.value <= 0:
                return ""
            buf = ctypes.create_string_buffer(sz.value)
            if lib.sysctlbyname(name, ctypes.byref(buf), ctypes.byref(sz), None, 0) != 0:
                return ""
            return buf.value.decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def _read_swap_usage(self) -> tuple[float | None, float | None, float | None]:
        lib = self._libsystem
        if lib is None:
            return None, None, None
        try:
            buf = ctypes.create_string_buffer(32)
            sz = ctypes.c_size_t(32)
            if lib.sysctlbyname(b"vm.swapusage", ctypes.byref(buf), ctypes.byref(sz), None, 0) != 0:
                return None, None, None
            if sz.value < 32:
                return None, None, None
            parsed = parse_xsw_usage(buf.raw[: sz.value])
            return (
                float(parsed["swap_used_mib"]),
                float(parsed["swap_total_mib"]),
                float(parsed["swap_avail_mib"]),
            )
        except Exception:
            return None, None, None

    def _read_vm_pressure(self) -> str:
        raw = self._sysctl_int(b"kern.memorystatus_vm_pressure_level")
        if raw is None:
            return "unknown"
        return _DARWIN_VM_PRESSURE_MAP.get(raw, "unknown")

    def _read_vm_stat64_raw(self) -> tuple[bytes, int] | None:
        lib = getattr(self, "_libsystem", None)
        if lib is None:
            return None
        host = lib.mach_host_self()
        task = lib.mach_task_self()
        try:
            ps_c = ctypes.c_size_t(0)
            ps_kr = lib.host_page_size(host, ctypes.byref(ps_c))
            vm_buf = (ctypes.c_uint64 * (_MACH_HOST_VM_INFO64_COUNT // 2))()
            vm_cnt = ctypes.c_uint32(_MACH_HOST_VM_INFO64_COUNT)
            vm_kr = lib.host_statistics64(host, _MACH_HOST_VM_INFO64, vm_buf, ctypes.byref(vm_cnt))
            if vm_kr != 0:
                return None
            page_size = int(ps_c.value) if ps_kr == 0 and int(ps_c.value) > 0 else 16384
            raw_all = bytes(vm_buf)
            n_bytes = min(len(raw_all), max(0, int(vm_cnt.value) * 4))
            return raw_all[:n_bytes], page_size
        except Exception:
            return None
        finally:
            try:
                lib.mach_port_deallocate(task, host)
            except Exception:
                pass

    def _read_vm_stat64_metrics(
        self, pressure_level: str
    ) -> tuple[float | None, int | None, int | None]:
        """Read ``(free_uma_gb, pageouts, swapouts)`` from one Mach ``host_statistics64`` call."""
        res = self._read_vm_stat64_raw()
        if res is None:
            return None, None, None
        raw, page_size = res
        free_uma = parse_vm_stat64_bytes(raw, page_size, pressure_level=pressure_level)
        paging = parse_vm_stat64_paging(raw)
        if paging is None:
            return free_uma, None, None
        return free_uma, paging[0], paging[1]

    def _read_free_uma_gb(self, pressure_level: str) -> float | None:
        res = self._read_vm_stat64_raw()
        if res is None:
            return None
        raw, page_size = res
        return parse_vm_stat64_bytes(raw, page_size, pressure_level=pressure_level)

    def _read_cpu_ticks(self) -> tuple[int, int] | None:
        lib = self._libsystem
        if lib is None:
            return None
        host = lib.mach_host_self()
        task = lib.mach_task_self()
        try:
            buf = (ctypes.c_uint32 * _MACH_HOST_CPU_LOAD_INFO_COUNT)()
            cnt = ctypes.c_uint32(_MACH_HOST_CPU_LOAD_INFO_COUNT)
            if lib.host_statistics(host, _MACH_HOST_CPU_LOAD_INFO, buf, ctypes.byref(cnt)) != 0:
                return None
            # [CPU_STATE_USER, CPU_STATE_SYSTEM, CPU_STATE_IDLE, CPU_STATE_NICE]
            total = (int(buf[0]) + int(buf[1]) + int(buf[2]) + int(buf[3])) & 0xFFFFFFFF
            idle = int(buf[2]) & 0xFFFFFFFF
            return total, idle
        except Exception:
            return None
        finally:
            try:
                lib.mach_port_deallocate(task, host)
            except Exception:
                pass

    def _read_thermal_and_power(self) -> tuple[str, str | None]:
        if not self._ns_proc_info or not self._objc_send_long:
            return "unknown", None
        thermal = "unknown"
        power_mode: str | None = None
        try:
            raw_t = int(self._objc_send_long(self._ns_proc_info, self._sel_thermal))
            thermal = _DARWIN_THERMAL_STATE_MAP.get(raw_t, "unknown")
        except Exception:
            thermal = "unknown"
        if self._sel_low_power and self._objc_send_bool:
            try:
                is_low = bool(self._objc_send_bool(self._ns_proc_info, self._sel_low_power))
                power_mode = "low_power" if is_low else "normal"
            except Exception:
                power_mode = None
        return thermal, power_mode

    def _cf_dict_int(self, dict_ptr: int, key_name: str) -> int | None:
        cf = self._cf
        key_ptr = self._cf_keys.get(key_name, 0)
        if not cf or not dict_ptr or not key_ptr:
            return None
        val_ptr = cf.CFDictionaryGetValue(dict_ptr, key_ptr)
        if not val_ptr or cf.CFGetTypeID(val_ptr) != cf.CFNumberGetTypeID():
            return None
        v = ctypes.c_int64()
        if cf.CFNumberGetValue(val_ptr, _KCF_NUMBER_SINT64_TYPE, ctypes.byref(v)):
            return int(v.value)
        return None

    def _cf_prop_str(self, svc: int, key_name: str) -> str | None:
        iokit = self._iokit
        cf = self._cf
        key_ptr = self._cf_keys.get(key_name, 0)
        if not iokit or not cf or not svc or not key_ptr:
            return None
        prop = iokit.IORegistryEntryCreateCFProperty(svc, key_ptr, None, 0)
        if not prop:
            return None
        try:
            if cf.CFGetTypeID(prop) != cf.CFStringGetTypeID():
                return None
            buf = ctypes.create_string_buffer(256)
            if cf.CFStringGetCString(prop, buf, 256, _KCF_STRING_ENCODING_UTF8):
                return buf.value.decode("utf-8", errors="replace").strip()
            return None
        finally:
            cf.CFRelease(prop)

    def _cf_prop_int(self, svc: int, key_name: str) -> int | None:
        iokit = self._iokit
        cf = self._cf
        key_ptr = self._cf_keys.get(key_name, 0)
        if not iokit or not cf or not svc or not key_ptr:
            return None
        prop = iokit.IORegistryEntryCreateCFProperty(svc, key_ptr, None, 0)
        if not prop:
            return None
        try:
            if cf.CFGetTypeID(prop) != cf.CFNumberGetTypeID():
                return None
            v = ctypes.c_int64()
            if cf.CFNumberGetValue(prop, _KCF_NUMBER_SINT64_TYPE, ctypes.byref(v)):
                return int(v.value)
            return None
        finally:
            cf.CFRelease(prop)

    def _read_gpu_dvfs_mhz(self) -> list[float]:
        iokit = self._iokit
        cf = self._cf
        key_ptr = self._cf_keys.get("voltage-states9", 0)
        if not iokit or not cf or not key_ptr:
            return []
        svc = 0
        prop = 0
        try:
            matching = iokit.IOServiceNameMatching(b"pmgr")
            if not matching:
                return []
            svc = int(iokit.IOServiceGetMatchingService(0, matching))
            if not svc:
                return []
            prop = iokit.IORegistryEntryCreateCFProperty(svc, key_ptr, None, 0)
            if not prop or cf.CFGetTypeID(prop) != cf.CFDataGetTypeID():
                return []
            nbytes = int(cf.CFDataGetLength(prop))
            ptr = cf.CFDataGetBytePtr(prop)
            if not ptr or nbytes < 8:
                return []
            raw = ctypes.string_at(ptr, nbytes)
            return [
                round(struct.unpack_from("<I", raw, off)[0] / 1e6, 2)
                for off in range(0, nbytes - 3, 8)
            ]
        except Exception:
            return []
        finally:
            if prop and cf:
                cf.CFRelease(prop)
            if svc and iokit:
                iokit.IOObjectRelease(svc)

    def _read_ane_cores(self) -> int | None:
        iokit = self._iokit
        cf = self._cf
        k_dp = self._cf_keys.get("DeviceProperties", 0)
        if not iokit or not cf or not k_dp:
            return None
        svc = 0
        dp = 0
        try:
            matching = iokit.IOServiceMatching(b"H11ANEIn")
            if not matching:
                return None
            svc = int(iokit.IOServiceGetMatchingService(0, matching))
            if not svc:
                return None
            dp = iokit.IORegistryEntryCreateCFProperty(svc, k_dp, None, 0)
            if not dp or cf.CFGetTypeID(dp) != cf.CFDictionaryGetTypeID():
                return None
            return self._cf_dict_int(dp, "ANEDevicePropertyNumANECores")
        except Exception:
            return None
        finally:
            if dp and cf:
                cf.CFRelease(dp)
            if svc and iokit:
                iokit.IOObjectRelease(svc)

    def _read_agx_perf_stats(
        self,
    ) -> tuple[float | None, float | None, float | None, float | None, int | None]:
        iokit = self._iokit
        cf = self._cf
        k_perf = self._cf_keys.get("PerformanceStatistics", 0)
        if not iokit or not cf or not self._agx_svc or not k_perf:
            return None, None, None, None, None
        prop = 0
        try:
            prop = iokit.IORegistryEntryCreateCFProperty(self._agx_svc, k_perf, None, 0)
            if not prop or cf.CFGetTypeID(prop) != cf.CFDictionaryGetTypeID():
                return None, None, None, None, None
            dev_u = self._cf_dict_int(prop, "Device Utilization %")
            ren_u = self._cf_dict_int(prop, "Renderer Utilization %")
            alloc_b = self._cf_dict_int(prop, "Alloc system memory")
            in_use_b = self._cf_dict_int(prop, "In use system memory")
            rec_cnt = self._cf_dict_int(prop, "recoveryCount")
            return (
                None if dev_u is None else float(dev_u),
                None if ren_u is None else float(ren_u),
                None if alloc_b is None else round(float(alloc_b) / _GIB, 3),
                None if in_use_b is None else round(float(in_use_b) / _GIB, 3),
                rec_cnt,
            )
        except Exception:
            return None, None, None, None, None
        finally:
            if prop and cf:
                cf.CFRelease(prop)

    # --- Public TelemetryProbe methods ---

    def probe_hardware(self, *, refresh: bool = False) -> HostHardwareProfile:
        with self._lock:
            if self._hw_profile is not None and not refresh:
                return self._hw_profile

            hostname = socket.gethostname()
            brand = self._sysctl_str(b"machdep.cpu.brand_string") or platform.processor() or "Unknown CPU"
            hw_model = self._sysctl_str(b"hw.model") or "unknown"
            mem_bytes = self._sysctl_int(b"hw.memsize")
            if not mem_bytes and hasattr(os, "sysconf"):
                try:
                    mem_bytes = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
                except (OSError, ValueError):
                    mem_bytes = 0
            mem_gb = round(float(mem_bytes or 0) / _GIB, 2)
            self._total_mem_gb = mem_gb if mem_gb > 0 else self._total_mem_gb

            ncpu = self._sysctl_int(b"hw.ncpu") or (os.cpu_count() or 1)
            nperflevels = self._sysctl_int(b"hw.nperflevels")
            l0_cpu = self._sysctl_int(b"hw.perflevel0.physicalcpu")
            l1_cpu = self._sysctl_int(b"hw.perflevel1.physicalcpu")
            l2_cpu = self._sysctl_int(b"hw.perflevel2.physicalcpu")
            l0_name = self._sysctl_str(b"hw.perflevel0.name") or None
            l1_name = self._sysctl_str(b"hw.perflevel1.name") or None
            l2_name = self._sysctl_str(b"hw.perflevel2.name") or None

            gpu_cores = self._cf_prop_int(self._agx_svc, "gpu-core-count") if self._agx_svc else None
            agx_plugin = (
                self._cf_prop_str(self._agx_svc, "MetalPluginName")
                or self._cf_prop_str(self._agx_svc, "MetalPluginClassName")
                if self._agx_svc
                else None
            )
            ane_cores = self._read_ane_cores()

            chip = detect_apple_silicon_profile(
                brand,
                hw_model=hw_model,
                perflevel0_cpu=l0_cpu,
                perflevel1_cpu=l1_cpu,
                perflevel2_cpu=l2_cpu,
                perflevel0_name=l0_name,
                perflevel1_name=l1_name,
                perflevel2_name=l2_name,
                nperflevels=nperflevels,
                total_cores=ncpu,
                agx_metal_plugin=agx_plugin,
                ane_cores=ane_cores,
            )

            os_ver = self._sysctl_str(b"kern.osproductversion") or platform.mac_ver()[0] or platform.release()
            os_build = self._sysctl_str(b"kern.osversion")
            if os_build:
                os_ver = f"{os_ver} ({os_build})"

            resolved_ane = ane_cores if ane_cores is not None else chip["ane_cores"]
            profile = HostHardwareProfile(
                os=platform.system(),
                arch=platform.machine(),
                hostname=hostname,
                node_id=sanitize_node_id(hostname),
                brand=brand,
                chip_family=chip["chip_family"],
                gpu_family=chip["gpu_family"],
                hw_model=hw_model,
                mem_gb=mem_gb,
                cpu_cores=chip["cpu_cores"],
                perf_cores=chip["perf_cores"],
                eff_cores=chip["eff_cores"],
                has_eff_cores=chip["has_eff_cores"],
                gpu_cores=gpu_cores,
                has_nax=chip["has_nax"],
                ane_cores=resolved_ane,
                dual_ane=bool(resolved_ane is not None and resolved_ane >= 32),
                nperflevels=chip["nperflevels"],
                perflevel_cores=chip["perflevel_cores"],
                perflevel_names=chip["perflevel_names"],
                os_version=os_ver,
                cgroup_cpu_limit=None,
                has_weights=scan_weight_dirs(self._weights_dirs),
            )
            self._hw_profile = profile
            return profile

    def sample_burden(self) -> HostBurdenSample:
        t0 = time.perf_counter()
        ts = time.time()
        with self._lock:
            vm_pressure = self._read_vm_pressure()
            if "_read_free_uma_gb" in getattr(self, "__dict__", {}):
                free_uma_gb = self._read_free_uma_gb(vm_pressure)
                vm_pageouts: int | None = None
                vm_swapouts: int | None = None
            else:
                free_uma_gb, vm_pageouts, vm_swapouts = self._read_vm_stat64_metrics(vm_pressure)
            swap_used_mib, swap_total_mib, xsu_avail_mib = self._read_swap_usage()
            swap_free_mib: float | None = None
            if swap_total_mib is not None or xsu_avail_mib is not None:
                disk_free_mib = read_vm_swap_disk_free_mib()
                if disk_free_mib is not None:
                    swap_free_mib = round(
                        (xsu_avail_mib or 0.0)
                        + max(0.0, disk_free_mib - _DARWIN_VM_SWAP_DISK_RESERVE_MIB),
                        2,
                    )
                    if swap_total_mib is not None and swap_total_mib <= 0.0:
                        # Dynamic APFS swap is active even before swapfile0 is allocated;
                        # avoid reporting swap_total_mib=0.0 so exhausted APFS disk
                        # (swap_free_mib=0.0) is never misclassified as a swapless host.
                        swap_total_mib = None
                elif swap_total_mib is not None and swap_total_mib <= 0.0:
                    swap_free_mib = None
                else:
                    swap_free_mib = xsu_avail_mib
            swap_delta_10s = (
                self._swap_tracker.record(swap_used_mib) if swap_used_mib is not None else None
            )
            thermal_state, power_mode = self._read_thermal_and_power()

            cpu_load_1m: float | None = None
            try:
                cpu_load_1m = round(float(os.getloadavg()[0]), 3)
            except OSError:
                cpu_load_1m = None

            cpu_util_pct: float | None = None
            cur_ticks = self._read_cpu_ticks()
            if cur_ticks is not None:
                if self._prev_cpu_ticks is not None:
                    cpu_util_pct = compute_cpu_util_pct(
                        self._prev_cpu_ticks[0],
                        self._prev_cpu_ticks[1],
                        cur_ticks[0],
                        cur_ticks[1],
                        wrap_bits=32,
                    )
                if cpu_util_pct is not None:
                    self._prev_cpu_ticks = cur_ticks
                    self._last_cpu_util_pct = cpu_util_pct
                    self._last_cpu_util_mono = time.monotonic()
                elif self._prev_cpu_ticks is None:
                    self._prev_cpu_ticks = cur_ticks
                elif (
                    self._last_cpu_util_pct is not None
                    and (time.monotonic() - self._last_cpu_util_mono) <= 5.0
                ):
                    # Back-to-back sample_burden() calls within the same 10 ms Mach
                    # tick observe d_total == 0; reuse the recent valid sample so
                    # headroom checks do not flap to cpu_headroom_unknown.
                    cpu_util_pct = self._last_cpu_util_pct

            # fs-pw8p: macOS AGXAccelerator.PerformanceStatistics resets its kernel
            # "Device Utilization %" delta counter on every IOKit read and returns 0%
            # for ~30-50 ms until the next hardware refresh tick. Re-using the last
            # sample within agx_perf_min_interval_sec prevents back-to-back
            # sample_burden() calls from self-zeroing utilization while leaving
            # direct _read_agx_perf_stats() calls uncached.
            min_iv = float(getattr(self, "agx_perf_min_interval_sec", 0.0) or 0.0)
            last_vals = getattr(self, "_last_agx_perf_vals", None)
            last_mono = float(getattr(self, "_last_agx_perf_mono", 0.0) or 0.0)
            if (
                min_iv > 0.0
                and last_vals is not None
                and (time.monotonic() - last_mono) < min_iv
            ):
                agx_dev, agx_ren, agx_alloc, agx_in_use, agx_rec = last_vals
            else:
                agx_vals = self._read_agx_perf_stats()
                agx_dev, agx_ren, agx_alloc, agx_in_use, agx_rec = agx_vals
                if any(v is not None for v in agx_vals):
                    self._last_agx_perf_vals = agx_vals
                    self._last_agx_perf_mono = time.monotonic()

            gpu_mhz: float | None = None
            gpu_cltm: float | None = None
            gpu_w: float | None = None
            if self._ioreport is not None:
                gpu_mhz, gpu_cltm, gpu_w = self._ioreport.sample_delta()

            sample_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return HostBurdenSample(
                timestamp=ts,
                free_uma_gb=free_uma_gb,
                total_mem_gb=self._total_mem_gb,
                swap_used_mib=swap_used_mib,
                swap_total_mib=swap_total_mib,
                swap_free_mib=swap_free_mib,
                swap_delta_10s_mib=swap_delta_10s,
                vm_pageouts=vm_pageouts,
                vm_swapouts=vm_swapouts,
                vm_pressure=vm_pressure,
                thermal_state=thermal_state,
                cpu_load_1m=cpu_load_1m,
                cpu_util_pct=cpu_util_pct,
                agx_device_util_pct=agx_dev,
                agx_renderer_util_pct=agx_ren,
                agx_alloc_mem_gb=agx_alloc,
                agx_in_use_mem_gb=agx_in_use,
                agx_recovery_count=agx_rec,
                gpu_active_mhz=gpu_mhz,
                gpu_cltm_clamped_frac=gpu_cltm,
                gpu_power_w=gpu_w,
                power_mode=power_mode,
                sample_ms=sample_ms,
            )

    def list_pgrp_pids(self, pgid: int) -> list[int]:
        """Enumerate every live PID in process group ``pgid`` via ``libproc.proc_listpgrppids``."""
        if pgid <= 0 or self._libproc is None:
            return []
        lp = self._libproc
        try:
            # Note: proc_listpgrppids returns PID COUNT (not byte count), while
            # buffersize argument is in BYTES.
            hint = int(lp.proc_listpgrppids(pgid, None, 0))
            if hint <= 0:
                return []
            cap = max(64, hint + 32)
            arr = (ctypes.c_int32 * 0)()
            got = 0
            for _ in range(3):
                arr = (ctypes.c_int32 * cap)()
                got = int(lp.proc_listpgrppids(pgid, arr, ctypes.sizeof(arr)))
                if got <= 0:
                    return []
                if got < cap:
                    return sorted({int(arr[i]) for i in range(got) if int(arr[i]) > 0})
                cap *= 2
            return sorted({int(arr[i]) for i in range(min(got, len(arr))) if int(arr[i]) > 0})
        except Exception:
            return []

    def read_pid_footprint_mib(self, pid: int) -> float:
        """Read single-PID footprint (MiB) via ``RUSAGE_INFO_V6`` (``ri_phys_footprint``) with V4/taskinfo fallback."""
        if pid <= 0 or self._libproc is None:
            return 0.0
        lp = self._libproc
        try:
            ru = read_darwin_pid_rusage(pid, libproc=lp)
            if ru is not None:
                # XNU's ri_neural_footprint overlaps ri_phys_footprint; never double-count.
                total_bytes = ru["phys_footprint_bytes"]
                if total_bytes > 0:
                    return float(total_bytes) / _MIB
                return float(ru["resident_bytes"]) / _MIB
            # Fallback to PROC_PIDTASKINFO resident size
            ti_buf = ctypes.create_string_buffer(_PROC_PIDTASKINFO_SIZE)
            if (
                lp.proc_pidinfo(pid, _PROC_PIDTASKINFO, 0, ti_buf, _PROC_PIDTASKINFO_SIZE)
                >= _PROC_PIDTASKINFO_SIZE
            ):
                rss_bytes = int(struct.unpack_from("<Q", ti_buf.raw, 8)[0])
                return float(rss_bytes) / _MIB
        except Exception:
            return 0.0
        return 0.0

    def read_pgrp_footprint_mib(self, pgid: int) -> float:
        """Sum ``ri_phys_footprint`` (MiB) across all live PIDs in ``pgid``."""
        pids = self.list_pgrp_pids(pgid)
        if not pids:
            return 0.0
        total_mib = 0.0
        for pid in pids:
            total_mib += self.read_pid_footprint_mib(pid)
        return round(total_mib, 3)

    def read_pid_taskinfo(self, pid: int) -> dict[str, int] | None:
        """Read ``PROC_PIDTASKINFO`` (resident bytes, CPU time, priority) for a single PID."""
        if pid <= 0 or self._libproc is None:
            return None
        try:
            buf = ctypes.create_string_buffer(_PROC_PIDTASKINFO_SIZE)
            got = int(
                self._libproc.proc_pidinfo(
                    pid, _PROC_PIDTASKINFO, 0, buf, _PROC_PIDTASKINFO_SIZE
                )
            )
            if got < _PROC_PIDTASKINFO_SIZE:
                return None
            vsz, rss, t_user, t_sys, th_user, th_sys = struct.unpack_from("<6Q", buf.raw, 0)
            threadnum, numrunning, prio = struct.unpack_from("<3i", buf.raw, 84)
            return {
                "virtual_bytes": int(vsz),
                "resident_bytes": int(rss),
                "total_user": int(t_user),
                "total_system": int(t_sys),
                "threads_user": int(th_user),
                "threads_system": int(th_sys),
                "threadnum": int(threadnum),
                "numrunning": int(numrunning),
                "priority": int(prio),
            }
        except Exception:
            return None

    def read_agx_device_util_pct(self) -> float | None:
        """Read AGX device utilization without advancing CPU tick or IOReport deltas.

        Enforces ``agx_perf_min_interval_sec`` under ``_lock`` (matching
        ``sample_burden()``) so concurrent threads cannot trigger the reset-on-read
        self-zero race on ``AGXAccelerator.PerformanceStatistics``.
        """
        def _read_guarded() -> float | None:
            min_iv = float(getattr(self, "agx_perf_min_interval_sec", 0.0) or 0.0)
            last_vals = getattr(self, "_last_agx_perf_vals", None)
            last_mono = float(getattr(self, "_last_agx_perf_mono", 0.0) or 0.0)
            if (
                min_iv > 0.0
                and last_vals is not None
                and (time.monotonic() - last_mono) < min_iv
            ):
                return last_vals[0]
            agx_vals = self._read_agx_perf_stats()
            if any(v is not None for v in agx_vals):
                self._last_agx_perf_vals = agx_vals
                self._last_agx_perf_mono = time.monotonic()
            return agx_vals[0]

        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                return _read_guarded()
        return _read_guarded()

    def _get_timebase_ns_per_tick(self) -> float | None:
        cached = getattr(self, "_timebase_ns_per_tick", None)
        if cached is not None and cached > 0.0:
            return float(cached)
        lib = getattr(self, "_libsystem", None)
        if lib is not None and hasattr(lib, "mach_timebase_info"):
            try:
                tb = (ctypes.c_uint32 * 2)(0, 0)
                if int(lib.mach_timebase_info(ctypes.byref(tb))) == 0:
                    numer = int(tb[0])
                    denom = int(tb[1])
                    if numer > 0 and denom > 0:
                        ratio = float(numer) / float(denom)
                        self._timebase_ns_per_tick = ratio
                        return ratio
            except Exception:
                return None
        return None

    def _safe_read_pid_start_abstime(self, pid: int) -> int:
        libproc = getattr(self, "_libproc", None)
        if libproc is None:
            return 0
        try:
            info = read_darwin_pid_rusage(pid, libproc=libproc)
        except Exception:
            return 0
        if not isinstance(info, dict):
            return 0
        try:
            return max(0, int(info.get("proc_start_abstime", 0)))
        except (TypeError, ValueError):
            return 0

    def _safe_read_task_cpu_ticks(self, pid: int) -> int | None:
        try:
            ti = self.read_pid_taskinfo(pid)
        except Exception:
            return None
        if not isinstance(ti, dict):
            return None
        try:
            return int(ti["total_user"]) + int(ti["total_system"])
        except (KeyError, TypeError, ValueError):
            return None

    def list_processes(
        self,
        *,
        sample_interval_sec: float | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> list[ProcessInfo]:
        """List host processes via ``ps -axo`` with Darwin ``PROC_PIDTASKINFO`` CPU% deltas.

        Replaces macOS ``ps``'s 30–60s EWMA ``%cpu`` with a ``PROC_PIDTASKINFO`` tick
        delta converted via ``mach_timebase_info`` (rolling ``proc_cpu_delta_window_sec``
        defaulting to ``2.0s``, or an explicit blocking ``sample_interval_sec`` when
        requested). Cleanly falls back to ``ps %cpu`` on cold first samples, non-Darwin,
        or processes where ``proc_pidinfo`` fails (e.g. ``EPERM`` on root daemons).
        """
        try:
            out = subprocess.check_output(
                ["ps", "-axo", "pid=,ppid=,pgid=,%cpu=,rss=,pri=,command="],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            parsed = parse_ps_axo_lines(out)
        except Exception:
            return []
        if not parsed:
            return []

        ns_per_tick = self._get_timebase_ns_per_tick()
        if ns_per_tick is None or ns_per_tick <= 0.0:
            return parsed

        window = max(0.05, float(getattr(self, "proc_cpu_delta_window_sec", 2.0) or 2.0))
        interval = 0.0 if sample_interval_sec is None else max(0.0, float(sample_interval_sec))

        def _trim_samples(samples: list[tuple[float, int]], cutoff: float) -> list[tuple[float, int]]:
            keep_idx = 0
            for idx in range(len(samples) - 1, -1, -1):
                if samples[idx][0] <= cutoff:
                    keep_idx = idx
                    break
            return samples[keep_idx:]

        def _get_lock() -> threading.Lock:
            lk = getattr(self, "_lock", None)
            if lk is None:
                lk = threading.Lock()
                self._lock = lk
            return lk

        if interval > 0.0:
            t0 = time.monotonic()
            ticks0: dict[int, int] = {}
            start0: dict[int, int] = {}
            for proc in parsed:
                t_val = self._safe_read_task_cpu_ticks(proc.pid)
                if t_val is not None:
                    ticks0[proc.pid] = t_val
                    start0[proc.pid] = self._safe_read_pid_start_abstime(proc.pid)
            if ticks0:
                if (sleep_fn or time.sleep)(interval) is True:
                    return parsed
                t1 = time.monotonic()
                dt = t1 - t0
                min_dt = max(0.01, min(0.05, interval * 0.5))
                if dt < min_dt:
                    return parsed
                updated: list[ProcessInfo] = []
                new_samples: dict[int, tuple[tuple[str, int], int]] = {}
                for proc in parsed:
                    t0_val = ticks0.get(proc.pid)
                    if t0_val is None:
                        updated.append(proc)
                        continue
                    t1_val = self._safe_read_task_cpu_ticks(proc.pid)
                    if t1_val is None or t1_val < t0_val:
                        updated.append(proc)
                        continue
                    s0 = start0.get(proc.pid, 0)
                    s1 = self._safe_read_pid_start_abstime(proc.pid)
                    if s0 > 0 and s1 > 0 and s1 != s0:
                        updated.append(proc)
                        continue
                    identity = (proc.command, s1 if s1 > 0 else s0)
                    new_samples[proc.pid] = (identity, t1_val)
                    cpu_sec = (float(t1_val - t0_val) * ns_per_tick) / 1e9
                    cpu_pct = round(max(0.0, (cpu_sec / dt) * 100.0), 2)
                    updated.append(dataclasses.replace(proc, cpu_pct=cpu_pct))
                live_pids = {p.pid for p in parsed}
                with _get_lock():
                    hist = getattr(self, "_proc_cpu_history", None)
                    if hist is None:
                        hist = {}
                        self._proc_cpu_history = hist
                    for pid in list(hist.keys()):
                        prev = hist.get(pid)
                        if pid not in live_pids and (not prev or not prev[1] or prev[1][-1][0] <= t1):
                            hist.pop(pid, None)
                    cutoff = t1 - window
                    for pid, (identity, t1_val) in new_samples.items():
                        prev = hist.get(pid)
                        if prev is not None and prev[1] and prev[1][-1][0] >= t1:
                            continue
                        if prev is not None and prev[0] == identity:
                            samples = list(prev[1])
                            if not samples or t0 > samples[-1][0]:
                                samples.append((t0, ticks0[pid]))
                            if not samples or t1 > samples[-1][0]:
                                samples.append((t1, t1_val))
                            hist[pid] = (identity, _trim_samples(samples, cutoff))
                        else:
                            hist[pid] = (identity, [(t0, ticks0[pid]), (t1, t1_val)])
                return updated
            return parsed

        now_mono = time.monotonic()
        cur_ticks: dict[int, int] = {}
        cur_starts: dict[int, int] = {}
        for proc in parsed:
            t_val = self._safe_read_task_cpu_ticks(proc.pid)
            if t_val is not None:
                cur_ticks[proc.pid] = t_val
                cur_starts[proc.pid] = self._safe_read_pid_start_abstime(proc.pid)

        updated = []
        live_pids = {p.pid for p in parsed}
        with _get_lock():
            hist = getattr(self, "_proc_cpu_history", None)
            if hist is None:
                hist = {}
                self._proc_cpu_history = hist
            for pid in list(hist.keys()):
                prev = hist.get(pid)
                if pid not in live_pids and (not prev or not prev[1] or prev[1][-1][0] <= now_mono):
                    hist.pop(pid, None)
            cutoff = now_mono - window
            for proc in parsed:
                t_now = cur_ticks.get(proc.pid)
                prev_entry = hist.get(proc.pid)
                if t_now is None:
                    if prev_entry is not None and (
                        not prev_entry[1] or prev_entry[1][-1][0] <= now_mono
                    ):
                        hist.pop(proc.pid, None)
                    updated.append(proc)
                    continue
                if prev_entry is not None and prev_entry[1] and now_mono <= prev_entry[1][-1][0]:
                    # Concurrent caller already recorded a newer monotonic sample; keep it intact.
                    updated.append(proc)
                    continue
                identity = (proc.command, cur_starts.get(proc.pid, 0))
                anchor: tuple[float, int] | None = None
                samples: list[tuple[float, int]]
                if prev_entry is not None and prev_entry[0] == identity:
                    samples = list(prev_entry[1])
                    # Prefer the most recent sample at least `window` seconds old; else the
                    # oldest sample at least 50 ms old so early polls still replace ps EWMA.
                    for sm_t, sm_ticks in reversed(samples):
                        if (now_mono - sm_t) >= window - 1e-9:
                            anchor = (sm_t, sm_ticks)
                            break
                    if anchor is None:
                        for sm_t, sm_ticks in samples:
                            if (now_mono - sm_t) >= 0.05:
                                anchor = (sm_t, sm_ticks)
                                break
                else:
                    samples = []

                if anchor is not None and t_now >= anchor[1] and now_mono > anchor[0]:
                    cpu_sec = (float(t_now - anchor[1]) * ns_per_tick) / 1e9
                    cpu_pct = round(max(0.0, (cpu_sec / (now_mono - anchor[0])) * 100.0), 2)
                    updated.append(dataclasses.replace(proc, cpu_pct=cpu_pct))
                else:
                    updated.append(proc)

                if not samples or now_mono > samples[-1][0]:
                    samples.append((now_mono, t_now))
                # Keep one anchor sample at/before `cutoff` plus all samples after `cutoff`.
                hist[proc.pid] = (identity, _trim_samples(samples, cutoff))
        return updated


class DarwinKernelEventMonitor:
    """Zero-polling Darwin kernel event monitor for VM memory pressure and thermal state.

    Multiplexes three sources on a single ``select.kqueue()``:
    1. ``EVFILT_MEMORYSTATUS`` (``-14``) for ``NOTE_MEMORYSTATUS_PRESSURE_{NORMAL,WARN,CRITICAL}``
    2. ``notify_register_file_descriptor("com.apple.system.thermalpressurelevel", ...)``
       monitored via ``KQ_FILTER_READ`` (draining 4-byte token packets and refreshing
       state via ``notify_get_state``)
    3. A non-blocking self-pipe (``os.pipe()``) so ``close()`` wakes any blocked ``wait()``
       call instantaneously without waiting for the timeout.

    Gracefully degrades on non-Darwin platforms (``is_supported == False``, ``wait()`` -> ``[]``).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._in_wait = 0
        self._closed = False
        self._close_waiting = False
        self._kq: Any = None
        self._wake_r: int = -1
        self._wake_w: int = -1
        self._notify_fd: int = -1
        self._notify_token: int | None = None
        self._libsystem: Any = None
        self._memorystatus_registered: bool = False
        self._thermal_registered: bool = False
        self._last_thermal_state: int | None = None

        if sys.platform == "darwin" and hasattr(select, "kqueue"):
            self._init_darwin()

    @staticmethod
    def _load_libsystem() -> Any:
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
            lib.notify_register_file_descriptor.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.notify_register_file_descriptor.restype = ctypes.c_uint32
            lib.notify_get_state.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
            lib.notify_get_state.restype = ctypes.c_uint32
            lib.notify_cancel.argtypes = [ctypes.c_int]
            lib.notify_cancel.restype = ctypes.c_uint32
            return lib
        except (OSError, AttributeError):
            return None

    def _init_darwin(self) -> None:
        kq: Any = None
        wake_r = -1
        wake_w = -1
        notify_fd = -1
        notify_token: int | None = None
        lib: Any = None
        mem_ok = False
        thermal_ok = False

        try:
            kq = select.kqueue()
            wake_r, wake_w = os.pipe()
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
            kq.control(
                [
                    select.kevent(
                        wake_r,
                        filter=select.KQ_FILTER_READ,
                        flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
                    )
                ],
                0,
                0,
            )

            # 1. EVFILT_MEMORYSTATUS (-14)
            try:
                mem_kev = select.kevent(
                    0,
                    filter=_EVFILT_MEMORYSTATUS,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_CLEAR,
                    fflags=(
                        _NOTE_MEMORYSTATUS_PRESSURE_NORMAL
                        | _NOTE_MEMORYSTATUS_PRESSURE_WARN
                        | _NOTE_MEMORYSTATUS_PRESSURE_CRITICAL
                    ),
                )
                kq.control([mem_kev], 0, 0)
                mem_ok = True
            except OSError:
                mem_ok = False

            # 2. Thermal pressure notifyd FD
            lib = self._load_libsystem()
            if lib is not None:
                try:
                    c_fd = ctypes.c_int(-1)
                    c_tok = ctypes.c_int(0)
                    status = int(
                        lib.notify_register_file_descriptor(
                            _DARWIN_THERMAL_NOTIFY_NAME,
                            ctypes.byref(c_fd),
                            0,
                            ctypes.byref(c_tok),
                        )
                    )
                    if status == 0 and c_fd.value >= 0:
                        notify_fd = int(c_fd.value)
                        notify_token = int(c_tok.value)
                        os.set_blocking(notify_fd, False)
                        kq.control(
                            [
                                select.kevent(
                                    notify_fd,
                                    filter=select.KQ_FILTER_READ,
                                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
                                )
                            ],
                            0,
                            0,
                        )
                        c_state = ctypes.c_uint64(0)
                        if int(lib.notify_get_state(notify_token, ctypes.byref(c_state))) == 0:
                            self._last_thermal_state = int(c_state.value)
                        thermal_ok = True
                except Exception:
                    if notify_token is not None:
                        try:
                            lib.notify_cancel(ctypes.c_int(notify_token))
                        except Exception:
                            pass
                        notify_token = None
                        notify_fd = -1
                    thermal_ok = False

            if not (mem_ok or thermal_ok):
                raise RuntimeError("No Darwin kernel event sources registered")

            self._kq = kq
            self._wake_r = wake_r
            self._wake_w = wake_w
            self._notify_fd = notify_fd
            self._notify_token = notify_token
            self._libsystem = lib
            self._memorystatus_registered = mem_ok
            self._thermal_registered = thermal_ok
        except Exception:
            if kq is not None:
                try:
                    kq.close()
                except OSError:
                    pass
            if wake_r >= 0:
                try:
                    os.close(wake_r)
                except OSError:
                    pass
            if wake_w >= 0:
                try:
                    os.close(wake_w)
                except OSError:
                    pass
            if notify_token is not None and lib is not None:
                try:
                    lib.notify_cancel(ctypes.c_int(notify_token))
                except Exception:
                    pass
            self._kq = None
            self._wake_r = -1
            self._wake_w = -1
            self._notify_fd = -1
            self._notify_token = None
            self._libsystem = None
            self._memorystatus_registered = False
            self._thermal_registered = False

    @property
    def is_supported(self) -> bool:
        """True when kqueue and at least one Darwin kernel event source are active."""
        with self._lock:
            return (
                not self._closed
                and self._kq is not None
                and (self._memorystatus_registered or self._thermal_registered)
            )

    @property
    def last_thermal_state(self) -> int | None:
        """Most recent ``notify_get_state`` thermal pressure integer (if available)."""
        with self._lock:
            return self._last_thermal_state

    def _has_resources_locked(self) -> bool:
        return (
            self._kq is not None
            or self._wake_r >= 0
            or self._wake_w >= 0
            or self._notify_token is not None
        )

    def _detach_resources_locked(self) -> tuple[Any, int, int, int | None, Any]:
        kq = self._kq
        wake_r = self._wake_r
        wake_w = self._wake_w
        notify_token = self._notify_token
        lib = self._libsystem

        self._kq = None
        self._wake_r = -1
        self._wake_w = -1
        self._notify_fd = -1
        self._notify_token = None
        self._libsystem = None
        self._memorystatus_registered = False
        self._thermal_registered = False
        return kq, wake_r, wake_w, notify_token, lib

    @staticmethod
    def _release_resources(
        kq: Any,
        wake_r: int,
        wake_w: int,
        notify_token: int | None,
        lib: Any,
    ) -> None:
        if kq is not None:
            try:
                kq.close()
            except OSError:
                pass
        if wake_r >= 0:
            try:
                os.close(wake_r)
            except OSError:
                pass
        if wake_w >= 0:
            try:
                os.close(wake_w)
            except OSError:
                pass
        # notify_cancel() closes the file descriptor owned by notify_register_file_descriptor().
        if notify_token is not None and lib is not None:
            try:
                lib.notify_cancel(ctypes.c_int(notify_token))
            except Exception:
                pass

    def wait(self, timeout_sec: float) -> list[str]:
        """Block up to ``timeout_sec`` seconds for kernel memory/thermal events.

        Returns a list of event names from:
        ``"memory_pressure_warn"``, ``"memory_pressure_critical"``,
        ``"memory_pressure_normal"``, ``"thermal_pressure_changed"``.
        Returns ``[]`` cleanly on timeout, close, interrupt, or off-Darwin hosts.
        """
        with self._cond:
            if self._closed or self._kq is None:
                return []
            kq = self._kq
            wake_r = self._wake_r
            notify_fd = self._notify_fd
            notify_token = self._notify_token
            lib = self._libsystem
            self._in_wait += 1

        try:
            wait_sec = max(0.0, float(timeout_sec))
            deadline = time.monotonic() + wait_sec
            raw_events: list[Any] = []
            while True:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    raw_events = kq.control(None, 16, remaining)
                    break
                except InterruptedError:
                    if self._closed or remaining <= 0.0:
                        return []
                    continue
                except (OSError, ValueError):
                    return []

            if self._closed or not raw_events:
                return []

            results: list[str] = []
            seen: set[str] = set()

            def _add(name: str) -> None:
                if name not in seen:
                    seen.add(name)
                    results.append(name)

            kq_filter_read = getattr(select, "KQ_FILTER_READ", -1)
            kq_ev_error = getattr(select, "KQ_EV_ERROR", 0x4000)
            kq_ev_eof = getattr(select, "KQ_EV_EOF", 0x8000)
            kq_ev_delete = getattr(select, "KQ_EV_DELETE", 0x0002)
            for ev in raw_events:
                ev_flags = int(getattr(ev, "flags", 0))
                if ev_flags & kq_ev_error:
                    continue
                ev_filter = int(ev.filter)
                ev_ident = int(ev.ident)

                if ev_filter == kq_filter_read and wake_r >= 0 and ev_ident == wake_r:
                    if self._closed:
                        return []
                    while True:
                        try:
                            chunk = os.read(wake_r, 64)
                            if not chunk:
                                break
                        except InterruptedError:
                            continue
                        except BlockingIOError:
                            break
                        except OSError:
                            break
                    continue

                if ev_filter == _EVFILT_MEMORYSTATUS:
                    fflags = int(ev.fflags)
                    if fflags & _NOTE_MEMORYSTATUS_PRESSURE_WARN:
                        _add("memory_pressure_warn")
                    if fflags & _NOTE_MEMORYSTATUS_PRESSURE_CRITICAL:
                        _add("memory_pressure_critical")
                    if fflags & _NOTE_MEMORYSTATUS_PRESSURE_NORMAL:
                        _add("memory_pressure_normal")
                    continue

                if ev_filter == kq_filter_read and notify_fd >= 0 and ev_ident == notify_fd:
                    notify_eof = bool(ev_flags & kq_ev_eof)
                    if not notify_eof:
                        # Drain all queued 4-byte token packets until EAGAIN so
                        # level-triggered KQ_FILTER_READ never busy-loops.
                        while True:
                            try:
                                data = os.read(notify_fd, 64)
                                if not data:
                                    notify_eof = True
                                    break
                            except InterruptedError:
                                continue
                            except BlockingIOError:
                                break
                            except OSError:
                                notify_eof = True
                                break
                    if notify_eof:
                        try:
                            kq.control(
                                [
                                    select.kevent(
                                        notify_fd,
                                        filter=kq_filter_read,
                                        flags=kq_ev_delete,
                                    )
                                ],
                                0,
                                0,
                            )
                        except (OSError, ValueError, AttributeError):
                            pass
                        with self._cond:
                            self._thermal_registered = False
                        continue
                    if notify_token is not None and lib is not None:
                        try:
                            c_state = ctypes.c_uint64(0)
                            if int(lib.notify_get_state(notify_token, ctypes.byref(c_state))) == 0:
                                with self._cond:
                                    self._last_thermal_state = int(c_state.value)
                        except Exception:
                            pass
                    _add("thermal_pressure_changed")

            return results
        except Exception:
            return []
        finally:
            deferred_resources: tuple[Any, int, int, int | None, Any] | None = None
            with self._cond:
                self._in_wait = max(0, self._in_wait - 1)
                if self._in_wait == 0:
                    if (
                        self._closed
                        and not self._close_waiting
                        and self._has_resources_locked()
                    ):
                        deferred_resources = self._detach_resources_locked()
                    self._cond.notify_all()
            if deferred_resources is not None:
                self._release_resources(*deferred_resources)

    def close(self) -> None:
        """Idempotently wake any blocked ``wait()`` and release all FDs / notify tokens."""
        resources: tuple[Any, int, int, int | None, Any] | None = None
        with self._cond:
            if self._closed:
                return
            self._closed = True
            if self._in_wait == 0:
                if self._has_resources_locked():
                    resources = self._detach_resources_locked()
            else:
                # wake_w is non-blocking; write under _cond so an exiting wait()
                # cannot close or recycle wake_w before this write completes.
                if self._wake_w >= 0:
                    try:
                        os.write(self._wake_w, b"\x01")
                    except OSError:
                        pass
                self._close_waiting = True
                try:
                    deadline = time.monotonic() + 0.5
                    while self._in_wait > 0:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._cond.wait(timeout=rem)
                finally:
                    self._close_waiting = False
                # Only close FDs here when all waiters have exited; otherwise the
                # last exiting wait() performs deferred cleanup once _in_wait == 0.
                if self._in_wait == 0 and self._has_resources_locked():
                    resources = self._detach_resources_locked()

        if resources is not None:
            self._release_resources(*resources)

    def __enter__(self) -> DarwinKernelEventMonitor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Linux Pure-Stdlib /proc & /sys Probe
# ---------------------------------------------------------------------------


class LinuxTelemetryProbe:
    """Pure-stdlib Linux ``/proc`` + ``/sys`` telemetry probe (zero third-party deps)."""

    def __init__(
        self,
        *,
        proc_root: str | os.PathLike[str] = "/proc",
        sys_root: str | os.PathLike[str] = "/sys",
        etc_os_release: str | os.PathLike[str] = "/etc/os-release",
        enable_nvidia_smi: bool = False,
        weights_dirs: Sequence[str | os.PathLike[str]] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._proc = Path(proc_root)
        self._sys = Path(sys_root)
        self._os_release = Path(etc_os_release)
        self._enable_nvidia_smi = bool(enable_nvidia_smi)
        self._weights_dirs = list(weights_dirs) if weights_dirs else []
        self._hw_profile: HostHardwareProfile | None = None
        self._swap_tracker = _SwapDeltaTracker(window_sec=10.0)
        self._prev_stat: dict[str, int] | None = None
        self._last_cpu_util_pct: float | None = None
        self._last_cpu_util_mono: float = 0.0
        self._prev_proc_ticks: dict[int, tuple[float, int]] = {}
        self._page_size = self._detect_page_size()
        self._clk_tck = self._detect_clk_tck()
        self._nvidia_smi_path: str | None = (
            shutil.which("nvidia-smi") if self._enable_nvidia_smi else None
        )

        # Prime initial /proc/stat baseline if present
        raw_stat = self._read_text(self._proc / "stat")
        if raw_stat:
            self._prev_stat = parse_proc_stat(raw_stat)

    @staticmethod
    def _detect_page_size() -> int:
        try:
            return int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, AttributeError):
            return 4096

    @staticmethod
    def _detect_clk_tck() -> int:
        try:
            return int(os.sysconf("SC_CLK_TCK"))
        except (OSError, ValueError, AttributeError):
            return 100

    @staticmethod
    def _read_text(path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def _read_cgroup_cpu_limit(self) -> float | None:
        cg_root = self._sys / "fs" / "cgroup"
        # cgroup v2: check current process slice from /proc/self/cgroup (0::<relpath>) before root
        v2_candidates: list[Path] = []
        self_cg = self._read_text(self._proc / "self" / "cgroup")
        if self_cg:
            for line in self_cg.splitlines():
                if line.startswith("0::"):
                    rel = line[3:].strip().lstrip("/")
                    if rel:
                        rel_path = Path(rel)
                        if ".." not in rel_path.parts:
                            cur = cg_root / rel_path
                            while cur != cg_root and cg_root in cur.parents:
                                v2_candidates.append(cur / "cpu.max")
                                cur = cur.parent
                    break
        v2_candidates.append(cg_root / "cpu.max")
        for cand in v2_candidates:
            v2 = self._read_text(cand)
            if v2 is not None:
                limit = parse_cgroup_cpu_max(v2)
                if limit is not None:
                    return limit
        # cgroup v1 fallback
        q = self._read_text(cg_root / "cpu" / "cpu.cfs_quota_us")
        p = self._read_text(cg_root / "cpu" / "cpu.cfs_period_us")
        if q is not None and p is not None:
            return parse_cgroup_v1_cpu_quota(q, p)
        return None

    def _read_os_version(self) -> str:
        raw = self._read_text(self._os_release)
        if raw:
            for line in raw.splitlines():
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
        return platform.release()

    def _read_hw_model(self) -> str:
        for rel in (
            self._sys / "devices" / "virtual" / "dmi" / "id" / "product_name",
            self._proc / "device-tree" / "model",
        ):
            raw = self._read_text(rel)
            if raw:
                cleaned = raw.replace("\x00", "").strip()
                if cleaned:
                    return cleaned
        return "unknown"

    def _read_thermal_state(self) -> str:
        t_dir = self._sys / "class" / "thermal"
        try:
            if not t_dir.is_dir():
                return "unknown"
            max_c: float | None = None
            for zone in t_dir.iterdir():
                if not zone.name.startswith("thermal_zone"):
                    continue
                raw = self._read_text(zone / "temp")
                if not raw:
                    continue
                try:
                    val = float(raw.strip())
                except ValueError:
                    continue
                c = val / 1000.0 if val > 200.0 else val
                if 0.0 < c < 150.0:
                    max_c = c if max_c is None else max(max_c, c)
            if max_c is None:
                return "unknown"
            if max_c >= 95.0:
                return "critical"
            if max_c >= 85.0:
                return "serious"
            if max_c >= 75.0:
                return "fair"
            return "nominal"
        except OSError:
            return "unknown"

    def _read_vm_pressure(self, free_gb: float | None, total_gb: float | None) -> str:
        psi = self._read_text(self._proc / "pressure" / "memory")
        if psi:
            some_avg10: float | None = None
            full_avg10: float | None = None
            for line in psi.splitlines():
                m = re.search(r"avg10=([0-9.]+)", line)
                if not m:
                    continue
                if line.startswith("full "):
                    full_avg10 = float(m.group(1))
                elif line.startswith("some "):
                    some_avg10 = float(m.group(1))
            if full_avg10 is not None or some_avg10 is not None:
                if (full_avg10 is not None and full_avg10 >= 10.0) or (
                    some_avg10 is not None and some_avg10 >= 25.0
                ):
                    return "critical"
                if (full_avg10 is not None and full_avg10 >= 2.0) or (
                    some_avg10 is not None and some_avg10 >= 5.0
                ):
                    return "warning"
                return "normal"
        if free_gb is not None and total_gb is not None and total_gb > 0:
            frac = free_gb / total_gb
            if frac < 0.05:
                return "critical"
            if frac < 0.12:
                return "warning"
            return "normal"
        return "unknown"

    def _read_nvidia_smi_optional(self) -> tuple[float | None, float | None]:
        """Optional non-blocking nvidia-smi probe (util%, power W), disabled by default."""
        if not self._nvidia_smi_path:
            return None, None
        try:
            out = subprocess.check_output(
                [
                    self._nvidia_smi_path,
                    "--query-gpu=utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=0.5,
            ).strip()
            if not out:
                return None, None
            first = out.splitlines()[0].split(",")
            if len(first) < 2:
                return None, None
            util = float(first[0].strip())
            power = float(first[1].strip())
            return util, power
        except Exception:
            return None, None

    def probe_hardware(self, *, refresh: bool = False) -> HostHardwareProfile:
        with self._lock:
            if self._hw_profile is not None and not refresh:
                return self._hw_profile

            hostname = socket.gethostname()
            raw_cpuinfo = self._read_text(self._proc / "cpuinfo") or ""
            cpu_parsed = parse_proc_cpuinfo(raw_cpuinfo)
            cpu_cores = cpu_parsed["cpu_cores"] or (os.cpu_count() or 1)
            brand = cpu_parsed["brand"]
            if brand == "Unknown CPU":
                brand = platform.processor() or "Unknown CPU"

            raw_mem = self._read_text(self._proc / "meminfo")
            mem_gb = 0.0
            if raw_mem:
                parsed_total = parse_proc_meminfo(raw_mem)["total_mem_gb"]
                mem_gb = round(float(parsed_total), 2) if parsed_total is not None else 0.0
            elif hasattr(os, "sysconf"):
                try:
                    mem_gb = round(
                        float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / _GIB,
                        2,
                    )
                except (OSError, ValueError):
                    mem_gb = 0.0

            profile = HostHardwareProfile(
                os="Linux",
                arch=platform.machine(),
                hostname=hostname,
                node_id=sanitize_node_id(hostname),
                brand=brand,
                chip_family=None,
                hw_model=self._read_hw_model(),
                mem_gb=mem_gb,
                cpu_cores=cpu_cores,
                perf_cores=cpu_cores,
                eff_cores=0,
                has_eff_cores=False,
                gpu_cores=None,
                has_nax=False,
                ane_cores=None,
                os_version=self._read_os_version(),
                cgroup_cpu_limit=self._read_cgroup_cpu_limit(),
                has_weights=scan_weight_dirs(self._weights_dirs),
            )
            self._hw_profile = profile
            return profile

    def sample_burden(self) -> HostBurdenSample:
        t0 = time.perf_counter()
        ts = time.time()
        with self._lock:
            raw_mem = self._read_text(self._proc / "meminfo")
            free_uma_gb: float | None = None
            total_mem_gb: float | None = None
            swap_used_mib: float | None = None
            swap_total_mib: float | None = None
            swap_free_mib: float | None = None
            swap_delta_10s: float | None = None
            if raw_mem:
                mem = parse_proc_meminfo(raw_mem)
                free_uma_gb = mem["free_uma_gb"]
                total_mem_gb = mem["total_mem_gb"]
                swap_used_mib = mem["swap_used_mib"]
                swap_total_mib = mem["swap_total_mib"]
                swap_free_mib = mem["swap_free_mib"]
                swap_delta_10s = (
                    self._swap_tracker.record(swap_used_mib) if swap_used_mib is not None else None
                )

            cpu_load_1m: float | None = None
            raw_load = self._read_text(self._proc / "loadavg")
            if raw_load:
                parts = raw_load.split()
                if parts:
                    try:
                        cpu_load_1m = round(float(parts[0]), 3)
                    except ValueError:
                        cpu_load_1m = None
            if cpu_load_1m is None:
                try:
                    cpu_load_1m = round(float(os.getloadavg()[0]), 3)
                except OSError:
                    cpu_load_1m = None

            cpu_util_pct: float | None = None
            raw_stat = self._read_text(self._proc / "stat")
            if raw_stat:
                cur_stat = parse_proc_stat(raw_stat)
                if cur_stat is not None:
                    if self._prev_stat is not None:
                        cpu_util_pct = compute_cpu_util_pct(
                            self._prev_stat["total"],
                            self._prev_stat["idle_total"],
                            cur_stat["total"],
                            cur_stat["idle_total"],
                        )
                    if cpu_util_pct is not None:
                        self._prev_stat = cur_stat
                        self._last_cpu_util_pct = cpu_util_pct
                        self._last_cpu_util_mono = time.monotonic()
                    elif self._prev_stat is None:
                        self._prev_stat = cur_stat
                    elif (
                        self._last_cpu_util_pct is not None
                        and (time.monotonic() - self._last_cpu_util_mono) <= 5.0
                    ):
                        cpu_util_pct = self._last_cpu_util_pct

            vm_pressure = self._read_vm_pressure(free_uma_gb, total_mem_gb)
            thermal_state = self._read_thermal_state()
            nv_util, nv_power = self._read_nvidia_smi_optional()

            sample_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return HostBurdenSample(
                timestamp=ts,
                free_uma_gb=free_uma_gb,
                total_mem_gb=total_mem_gb,
                swap_used_mib=swap_used_mib,
                swap_total_mib=swap_total_mib,
                swap_free_mib=swap_free_mib,
                swap_delta_10s_mib=swap_delta_10s,
                vm_pressure=vm_pressure,
                thermal_state=thermal_state,
                cpu_load_1m=cpu_load_1m,
                cpu_util_pct=cpu_util_pct,
                agx_device_util_pct=nv_util,
                agx_renderer_util_pct=None,
                agx_alloc_mem_gb=None,
                agx_in_use_mem_gb=None,
                agx_recovery_count=None,
                gpu_active_mhz=None,
                gpu_cltm_clamped_frac=None,
                gpu_power_w=nv_power,
                power_mode=None,
                sample_ms=sample_ms,
            )

    def list_pgrp_pids(self, pgid: int) -> list[int]:
        if pgid <= 0:
            return []
        pids: list[int] = []
        try:
            for entry in self._proc.iterdir():
                if not entry.name.isdigit():
                    continue
                raw = self._read_text(entry / "stat")
                if not raw:
                    continue
                parsed = parse_proc_pid_stat(raw)
                if parsed is not None and parsed["pgid"] == pgid:
                    pids.append(int(parsed["pid"]))
        except OSError:
            return []
        return sorted(pids)

    def read_pgrp_footprint_mib(self, pgid: int) -> float:
        pids = self.list_pgrp_pids(pgid)
        if not pids:
            return 0.0
        total_kib = 0.0
        for pid in pids:
            pdir = self._proc / str(pid)
            smaps = self._read_text(pdir / "smaps_rollup")
            pss_kib: float | None = None
            if smaps:
                parsed_smaps = parse_proc_pid_status(smaps)
                if "Pss" in parsed_smaps:
                    pss_kib = float(parsed_smaps["Pss"])
            if pss_kib is not None:
                total_kib += pss_kib
                continue
            status = self._read_text(pdir / "status")
            if status:
                parsed_st = parse_proc_pid_status(status)
                if "VmRSS" in parsed_st:
                    total_kib += float(parsed_st["VmRSS"])
                    continue
            stat = self._read_text(pdir / "stat")
            if stat:
                parsed_stat = parse_proc_pid_stat(stat)
                if parsed_stat:
                    total_kib += (float(parsed_stat["rss_pages"]) * float(self._page_size)) / 1024.0
        return round(total_kib / 1024.0, 3)

    def _list_processes_from_proc(self) -> list[ProcessInfo]:
        now_mono = time.monotonic()
        procs: list[ProcessInfo] = []
        new_ticks: dict[int, tuple[float, int]] = {}
        try:
            for entry in self._proc.iterdir():
                if not entry.name.isdigit():
                    continue
                stat_raw = self._read_text(entry / "stat")
                if not stat_raw:
                    continue
                st = parse_proc_pid_stat(stat_raw)
                if st is None:
                    continue
                pid = int(st["pid"])
                ticks = int(st["utime"]) + int(st["stime"])
                new_ticks[pid] = (now_mono, ticks)
                cpu_pct = 0.0
                prev = self._prev_proc_ticks.get(pid)
                if prev is not None:
                    dt = now_mono - prev[0]
                    if dt > 0.01 and ticks >= prev[1]:
                        cpu_pct = round(
                            ((ticks - prev[1]) / float(max(1, self._clk_tck))) / dt * 100.0,
                            1,
                        )
                cmd_raw = self._read_text(entry / "cmdline")
                if cmd_raw:
                    cmd = " ".join(part for part in cmd_raw.split("\x00") if part).strip()
                else:
                    cmd = st["comm"]
                rss_mib = round((float(st["rss_pages"]) * float(self._page_size)) / _MIB, 2)
                procs.append(
                    ProcessInfo(
                        pid=pid,
                        ppid=int(st["ppid"]),
                        pgid=int(st["pgid"]),
                        cpu_pct=cpu_pct,
                        rss_mib=rss_mib,
                        phys_footprint_mib=None,
                        command=cmd or st["comm"],
                        priority=int(st["priority"]),
                    )
                )
        except OSError:
            return []
        self._prev_proc_ticks = new_ticks
        return procs

    def list_processes(self) -> list[ProcessInfo]:
        """List host processes via ``/proc`` (with tick-delta CPU%) or ``ps -axo``."""
        with self._lock:
            is_custom_root = self._proc != Path("/proc")
            if is_custom_root and self._proc.is_dir():
                return self._list_processes_from_proc()
            if self._proc.is_dir() and self._prev_proc_ticks:
                procs = self._list_processes_from_proc()
                if procs:
                    return procs
        try:
            out = subprocess.check_output(
                ["ps", "-axo", "pid=,ppid=,pgid=,%cpu=,rss=,pri=,command="],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            parsed = parse_ps_axo_lines(out)
            if parsed:
                # Seed /proc tick map so subsequent calls can avoid shelling out
                if self._proc.is_dir():
                    with self._lock:
                        self._list_processes_from_proc()
                return parsed
        except Exception:
            pass
        if self._proc.is_dir():
            with self._lock:
                return self._list_processes_from_proc()
        return []


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_telemetry_probe(
    *,
    enable_ioreport: bool = True,
    enable_nvidia_smi: bool = False,
    weights_dirs: Sequence[str | os.PathLike[str]] | None = None,
) -> TelemetryProbe:
    """Instantiate the native ``TelemetryProbe`` for the current OS."""
    if sys.platform == "darwin":
        return DarwinTelemetryProbe(
            enable_ioreport=enable_ioreport,
            weights_dirs=weights_dirs,
        )
    return LinuxTelemetryProbe(
        enable_nvidia_smi=enable_nvidia_smi,
        weights_dirs=weights_dirs,
    )
