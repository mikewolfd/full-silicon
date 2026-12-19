"""Pull-based Worker Agent daemon and OS service unit generators for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).

Implements:
- Boot hardware probing and deterministic sanitized ``node_id`` derivation.
- Periodic host burden & Row-61 quiescence heartbeat loop separating managed
  process-group trees from external contenders, plus PGID fork-straggler guard.
- Pull claim loop with the verified two-step ``reserving_strict`` reservation
  state machine (pausing only explicitly ``pausable=True`` CPU jobs, draining
  non-pausable jobs to zero, evicting configured inference servers until
  ``lifecycle.state == "UNLOADED"``, and gating on strict Row-61 quiescence).
- PGID-wide soft demotion and refcounted re-promotion across overlapping
  soft/GPU jobs.
- Non-blocking ``LegacyLockBusyError`` handling with 5s cooldown, immediate
  ``CONTENDED_EXTERNAL`` heartbeat, and zero-retry-burn ``release_job``.
- Per-job lease heartbeat handling ``FencingAbortError (409)`` and
  ``cancel_requested=True``, plus live byte-offset log shipping and full
  ``JobReceipt`` assembly.
- Graceful ``SIGTERM``/``SIGINT`` drain and ``launchd`` (``ProcessType=Interactive``)
  / rootless ``systemd --user`` service unit generators.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field
import hashlib
import inspect
import logging
import math
import os
from pathlib import Path
import platform
import plistlib
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Literal

from . import legacy_lock
from .eviction import (
    EvictionResult,
    IdleEvictHttpHook,
    discover_registered_evict_servers,
    discover_registered_evict_urls,
    merge_evict_urls,
)
from .executor import (
    RECEIPT_LINE_PREFIX,
    TICK_LINE_PREFIX,
    ExecutionReceipt,
    ExecutionSpec,
    JobExecutor,
    LaunchCancelledError,
    LaunchTimeoutError,
    RunningProcessHandle,
    _force_kill_and_reap_pgid,
    classify_termination_trigger,
    format_terminal_receipt_line,
)
from .legacy_lock import (
    DEFAULT_M4_LOCK_PATH,
    DEFAULT_M5_LOCK_PATH,
    GENERIC_GPU_LOCK_HELD_ENV,
    GPU_LOCK_HELD_PATH_ENV,
    M4_LOCK_HELD_ENV,
    LegacyLockBusyError,
    canonical_lock_path,
    is_lock_busy,
)
from .models import (
    ANE_WORKLOAD_CLASSES,
    CPU_WORKLOAD_CLASSES,
    GPU_WORKLOAD_CLASSES,
    MEM_WORKLOAD_CLASSES,
    PREEMPT_REQUEUE_EXIT_CODE,
    RECEIPT_SCHEMA_VERSION,
    BurdenState,
    JobReceipt,
    JobRecord,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    OwnerConfig,
    QueueConfig,
    QuiesceMode,
    WorkloadClass,
    assess_launch_and_timing,
    compute_code_fingerprint,
    compute_valid_row61,
    effective_wall_timeout_sec,
    sanitize_log_line,
)
from .placement import (
    PlacementBackend,
    MLX_CACHE_LIMIT_BYTES_ENV,
    TIMEOUT_SEC_ENV,
    PlacementRequest,
    _format_positive_float_env,
    _parse_strict_positive_int_env,
    _snapshot_procfs_pid_tree,
    build_child_env,
    compute_safe_wired_limit_bytes,
    create_placement_backend,
    list_descendant_tree,
    read_pid_footprint_mib,
)

_ORIG_LIST_DESCENDANT_TREE = list_descendant_tree
from .protocol import (
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_LEASE_TTL_SEC,
    AuthError,
    ClaimResult,
    CoordinatorClient,
    FastWorkerError,
    FencingAbortError,
    NotFoundError,
    ValidationError,
)
from .quiescence import (
    BurdenAssessment,
    BurdenThresholds,
    QuiescenceReport,
    assess_host_burden,
    format_contender_summary,
    scan_quiescence,
)
from .scheduler import (
    STRICT_MAX_AGX_UTIL_PCT,
    BoPFAgedSJFPolicy,
    JobScore,
    resolve_headroom_agx_wait_sec,
)
from .telemetry import (
    DarwinKernelEventMonitor,
    HostBurdenSample,
    HostHardwareProfile,
    TelemetryProbe,
    create_telemetry_probe,
    sanitize_node_id,
)

logger = logging.getLogger(__name__)

_VALID_SERVICE_ROLES: frozenset[str] = frozenset({"up", "serve", "agent"})
_VALID_SERVICE_PLATFORMS: frozenset[str] = frozenset({"launchd", "systemd"})
_EXTERNAL_FLOCK_COOLDOWN_SEC = 5.0
_STRICT_CONTENDED_COOLDOWN_SEC = 5.0
_EVICT_BUSY_COOLDOWN_SEC = 10.0
_STRICT_FLOCK_INVERSION_MAX_REPAUSES = 2
_STRICT_FLOCK_INVERSION_POLL_SEC = 0.05
_STRICT_FLOCK_INVERSION_REPROBE_SEC = 2.0
_MAX_FLOCK_ANCESTOR_HOPS = 32
_LOG_SHIP_CHUNK_BYTES = 256 * 1024
_FREE_UMA_RECLAIM_WAIT_SEC = 3.0
_PRESPAWN_TIMED_SETTLE_WAIT_SEC = 5.0
_POST_PAUSE_CPU_SAMPLE_WINDOW_SEC = 0.04
_MAX_NODE_ID_LEN = 128
_DEFAULT_LAUNCHD_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_PREFLIGHT_MAX_TIMEOUT_SEC = 30.0
_PREFLIGHT_POLL_SLICE_SEC = 0.05
_PREFLIGHT_MAX_OUTPUT_BYTES = 256 * 1024
_PREFLIGHT_SNIPPET_MAX_CHARS = 400
_CACHED_WEIGHT_EXTENSIONS: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".npz",
    ".mlmodelc",
    ".aimodel",
    ".gguf",
    ".mlx",
)
_MAX_DISCOVERED_WEIGHTS = 256
_MAX_WEIGHT_SCAN_ENTRIES_PER_DIR = 2000
_WEIGHT_SCAN_DEADLINE_SEC = 2.0
MAX_RESIDENT_IDLE_SEC = 600.0
DEFAULT_RESIDENT_MAX_SWAP_DELTA_MIB = 4.0
DEFAULT_WEIGHTS_REFRESH_INTERVAL_SEC = 300.0
DEFAULT_WORK_GC_GRACE_SEC = 3600.0
DEFAULT_WORK_GC_INTERVAL_SEC = 300.0
DEFAULT_MAX_CACHED_BUNDLES = 16


# ---------------------------------------------------------------------------
# Node Identity, Weight Cache Discovery & Config
# ---------------------------------------------------------------------------


def _format_chip_slug(chip: str | None) -> str:
    if not isinstance(chip, str):
        return ""
    raw = chip.strip().lower()
    if not raw:
        return ""
    if raw.startswith("apple "):
        raw = raw[len("apple ") :].strip()
    compact = "".join(raw.split())
    if not compact:
        return ""
    cleaned = sanitize_node_id(compact)
    if cleaned == "node" and compact != "node":
        return ""
    return cleaned


def _format_ram_slug(ram_gb: float | None) -> str:
    if ram_gb is None or isinstance(ram_gb, bool):
        return ""
    try:
        val = float(ram_gb)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(val) or val <= 0.0:
        return ""
    return f"{max(1, int(round(val)))}g"


def _lazy_probe_chip_and_ram() -> tuple[str | None, float | None]:
    try:
        from . import telemetry as _telemetry_mod

        probe_fn = getattr(_telemetry_mod, "probe_host_capabilities", None)
        info: Any = None
        if callable(probe_fn):
            info = probe_fn()
        else:
            probe = create_telemetry_probe(enable_ioreport=False)
            try:
                info = probe.probe_hardware()
            finally:
                close_fn = getattr(probe, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

        if isinstance(info, Mapping):
            raw_chip = info.get("chip_family") or info.get("chip") or info.get("arch")
            raw_ram = (
                info.get("mem_gb")
                if info.get("mem_gb") is not None
                else info.get("ram_gb")
            )
        elif info is not None:
            raw_chip = (
                getattr(info, "chip_family", None)
                or getattr(info, "chip", None)
                or getattr(info, "arch", None)
            )
            raw_ram = getattr(info, "mem_gb", None)
            if raw_ram is None:
                raw_ram = getattr(info, "ram_gb", None)
        else:
            raw_chip, raw_ram = None, None

        chip_str = str(raw_chip).strip() if raw_chip else None
        ram_val: float | None = None
        if raw_ram is not None and not isinstance(raw_ram, bool):
            try:
                parsed_ram = float(raw_ram)
                if math.isfinite(parsed_ram) and parsed_ram > 0.0:
                    ram_val = parsed_ram
            except (TypeError, ValueError):
                ram_val = None
        if chip_str:
            return chip_str, ram_val
        mach = platform.machine().strip()
        return (mach or None), ram_val
    except Exception:
        mach = platform.machine().strip()
        return (mach or None), None


def derive_node_id(
    explicit: str | None = None,
    *,
    hostname: str | None = None,
    chip: str | None = None,
    ram_gb: float | None = None,
) -> str:
    """Derive a deterministic, coordinator-safe, leak-safe short node identifier.

    If ``explicit`` is non-empty, sanitizes and returns it directly.
    Otherwise derives an opaque hardware slug ``<chip_slug>-<ram>g-<6-hex-hash>``
    (e.g. ``m4pro-48g-a1b2c3`` or ``arm64-24g-a1b2c3`` / ``node-<6-hex-hash>``)
    so raw machine hostnames never appear in coordinator state or logs.
    """
    if explicit is not None:
        if not isinstance(explicit, str):
            raise ValidationError("node_id must be a string or None")
        raw = explicit.strip()
        if raw:
            cleaned = sanitize_node_id(raw)
            if len(cleaned) > _MAX_NODE_ID_LEN:
                cleaned = cleaned[:_MAX_NODE_ID_LEN].strip("-._") or "node"
            if not cleaned:
                raise ValidationError("derived node_id must be non-empty")
            return cleaned

    seed_host = (
        hostname.strip()
        if isinstance(hostname, str) and hostname.strip()
        else (socket.gethostname().strip() or "localhost")
    )
    short_hash = hashlib.sha256(seed_host.encode("utf-8")).hexdigest()[:6]

    eff_chip = chip
    eff_ram = ram_gb
    if eff_chip is None and eff_ram is None:
        eff_chip, eff_ram = _lazy_probe_chip_and_ram()

    chip_slug = _format_chip_slug(eff_chip)
    ram_slug = _format_ram_slug(eff_ram)

    parts: list[str] = [chip_slug or "node"]
    if ram_slug:
        parts.append(ram_slug)
    parts.append(short_hash)

    cleaned = sanitize_node_id("-".join(parts))
    if len(cleaned) > _MAX_NODE_ID_LEN:
        cleaned = cleaned[:_MAX_NODE_ID_LEN].strip("-._") or f"node-{short_hash}"
    if not cleaned:
        raise ValidationError("derived node_id must be non-empty")
    return cleaned


def _dir_has_weight_files(
    root: Path,
    *,
    max_depth: int = 2,
    max_entries_per_dir: int = _MAX_WEIGHT_SCAN_ENTRIES_PER_DIR,
    deadline_mono: float | None = None,
) -> bool:
    """Return True iff ``root`` contains at least one real weight file or ``.mlmodelc`` bundle."""
    per_dir_cap = max(1, int(max_entries_per_dir))
    try:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            return False
        if not root.is_dir():
            return False
        stack: list[tuple[str, int]] = [(os.fspath(root), 0)]
        while stack:
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                return False
            cur, depth = stack.pop()
            scanned = 0
            try:
                with os.scandir(cur) as it:
                    for child in it:
                        if deadline_mono is not None and time.monotonic() >= deadline_mono:
                            return False
                        scanned += 1
                        if scanned > per_dir_cap:
                            break
                        name = child.name
                        if name.startswith("."):
                            continue
                        low = name.lower()
                        try:
                            if low.endswith(".mlmodelc"):
                                if child.is_dir(follow_symlinks=True) or child.is_file(
                                    follow_symlinks=True
                                ):
                                    return True
                                continue
                            if low.endswith(_CACHED_WEIGHT_EXTENSIONS):
                                if child.is_file(follow_symlinks=True):
                                    return True
                                continue
                            if depth < max_depth and child.is_dir(follow_symlinks=False):
                                stack.append((child.path, depth + 1))
                        except OSError:
                            continue
            except OSError:
                continue
    except OSError:
        return False
    return False


def _hf_model_dir_has_weights(
    model_dir: Path,
    *,
    max_entries_per_dir: int = _MAX_WEIGHT_SCAN_ENTRIES_PER_DIR,
    deadline_mono: float | None = None,
) -> bool:
    """Return True iff a Hugging Face ``models--*`` cache dir has a snapshot with real weights."""
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        return False
    snapshots_dir = model_dir / "snapshots"
    per_dir_cap = max(1, int(max_entries_per_dir))
    try:
        if not snapshots_dir.is_dir():
            return False
        scanned = 0
        with os.scandir(snapshots_dir) as it:
            for snap in it:
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    return False
                scanned += 1
                if scanned > per_dir_cap:
                    break
                if snap.name.startswith("."):
                    continue
                try:
                    if not snap.is_dir(follow_symlinks=True):
                        continue
                except OSError:
                    continue
                if _dir_has_weight_files(
                    Path(snap.path),
                    max_depth=2,
                    max_entries_per_dir=per_dir_cap,
                    deadline_mono=deadline_mono,
                ):
                    return True
    except OSError:
        return False
    return False


def _hf_model_slugs(dirname: str) -> tuple[str, ...]:
    remainder = dirname[len("models--") :].strip("-")
    if not remainder:
        return ()
    parts = [p for p in remainder.split("--") if p]
    if not parts:
        return ()
    if len(parts) >= 2:
        full_slug = "/".join(parts)
        short_slug = parts[-1]
        return (full_slug, short_slug) if short_slug != full_slug else (full_slug,)
    return (parts[0],)


def _resolve_hf_hub_candidate(hf_home: str | Path | None = None) -> Path:
    if hf_home is not None:
        hf_base = Path(hf_home)
        if hf_base.name == "hub":
            return hf_base
        return hf_base / "hub"
    env_hf = os.environ.get("HF_HOME", "").strip()
    hf_base = Path(env_hf) if env_hf else (Path.home() / ".cache" / "huggingface")
    return hf_base / "hub"


def _weights_roots_mtime_sig(
    weights_dirs: Sequence[str | Path] = (),
    *,
    hf_home: str | Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Return a lightweight sorted ``(path, ino, mtime_ns)`` signature for weight cache roots."""
    candidates: list[Path] = [_resolve_hf_hub_candidate(hf_home)]
    candidates.extend(Path(d) for d in weights_dirs)
    sig: list[tuple[str, int, int]] = []
    seen: set[str] = set()
    for path in candidates:
        key = os.fspath(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            st = os.stat(path)
            if stat.S_ISDIR(st.st_mode):
                sig.append((key, st.st_ino, st.st_mtime_ns))
            else:
                sig.append((key, 0, -1))
        except OSError:
            sig.append((key, 0, -1))
    sig.sort()
    return tuple(sig)


def discover_cached_weights(
    weights_dirs: Sequence[str | Path] = (),
    *,
    hf_home: str | Path | None = None,
    explicit: Sequence[str] = (),
    max_entries: int = _MAX_DISCOVERED_WEIGHTS,
    max_entries_per_dir: int = _MAX_WEIGHT_SCAN_ENTRIES_PER_DIR,
    deadline_sec: float | None = _WEIGHT_SCAN_DEADLINE_SEC,
) -> tuple[str, ...]:
    """Scan ``$HF_HOME/hub`` and ``weights_dirs`` for complete cached model weights.

    Explicitly ignores README-only / metadata-only incomplete snapshots lacking weight
    files (``.safetensors``, ``.bin``, ``.npz``, ``.mlmodelc``, ``.aimodel``, ``.gguf``,
    ``.mlx``). Normalizes ``models--<org>--<repo>`` into both ``"org/repo"`` and short
    ``"repo"`` slugs, preserves ``explicit`` entries first, deduplicates, sorts discovered
    entries, bounds per-directory entry scans, stops early once ``max_entries`` is reached,
    and enforces a wall-clock scan deadline (default 2.0s) so huge/slow directories never
    stall daemon startup.
    """
    limit = max(0, int(max_entries))
    if limit == 0:
        return ()

    merged: list[str] = []
    seen: set[str] = set()
    for raw_item in explicit:
        item = str(raw_item).strip()
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
            if len(merged) >= limit:
                return tuple(merged)

    needed = limit - len(merged)
    per_dir_cap = max(1, int(max_entries_per_dir))
    deadline_mono: float | None = (
        time.monotonic() + max(0.0, float(deadline_sec))
        if deadline_sec is not None
        else None
    )

    discovered: set[str] = set()

    def _cap_reached() -> bool:
        return len(discovered) >= needed

    def _timed_out() -> bool:
        return deadline_mono is not None and time.monotonic() >= deadline_mono

    def _record_slugs(slugs: Sequence[str]) -> None:
        for slug in slugs:
            if slug and slug not in seen:
                discovered.add(slug)

    hf_hub: Path | None = None
    if not _timed_out():
        cand_hub = _resolve_hf_hub_candidate(hf_home)
        if cand_hub.is_dir():
            hf_hub = cand_hub

    if hf_hub is not None and not _cap_reached() and not _timed_out():
        try:
            scanned = 0
            with os.scandir(hf_hub) as it:
                for entry in it:
                    if _cap_reached() or _timed_out():
                        break
                    scanned += 1
                    if scanned > per_dir_cap:
                        break
                    if not entry.name.startswith("models--"):
                        continue
                    try:
                        if not entry.is_dir(follow_symlinks=True):
                            continue
                    except OSError:
                        continue
                    if _hf_model_dir_has_weights(
                        Path(entry.path),
                        max_entries_per_dir=per_dir_cap,
                        deadline_mono=deadline_mono,
                    ):
                        _record_slugs(_hf_model_slugs(entry.name))
        except OSError:
            pass

    for raw_dir in weights_dirs:
        if _cap_reached() or _timed_out():
            break
        base = Path(raw_dir)
        try:
            if not base.is_dir():
                continue
            scanned = 0
            with os.scandir(base) as it:
                for entry in it:
                    if _cap_reached() or _timed_out():
                        break
                    scanned += 1
                    if scanned > per_dir_cap:
                        break
                    name = entry.name
                    if name.startswith("."):
                        continue
                    low = name.lower()
                    try:
                        is_dir = entry.is_dir(follow_symlinks=True)
                    except OSError:
                        continue
                    if not is_dir:
                        try:
                            if low.endswith((".gguf", ".mlx")) and entry.is_file(
                                follow_symlinks=True
                            ):
                                _record_slugs((name,))
                        except OSError:
                            pass
                        continue
                    if name.startswith("models--"):
                        if _hf_model_dir_has_weights(
                            Path(entry.path),
                            max_entries_per_dir=per_dir_cap,
                            deadline_mono=deadline_mono,
                        ):
                            _record_slugs(_hf_model_slugs(name))
                        continue
                    if low.endswith(".mlmodelc") or _dir_has_weight_files(
                        Path(entry.path),
                        max_depth=2,
                        max_entries_per_dir=per_dir_cap,
                        deadline_mono=deadline_mono,
                    ):
                        _record_slugs((name,))
        except OSError:
            continue

    for item in sorted(discovered):
        if item not in seen:
            seen.add(item)
            merged.append(item)
            if len(merged) >= limit:
                break

    return tuple(merged)


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number > 0, got {value!r}")
    res = float(value)
    if not math.isfinite(res) or res <= 0.0:
        raise ValidationError(f"{name} must be a finite number > 0, got {value!r}")
    return res


def _validate_nonneg_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number >= 0, got {value!r}")
    res = float(value)
    if not math.isfinite(res) or res < 0.0:
        raise ValidationError(f"{name} must be a finite number >= 0, got {value!r}")
    return res


def _validate_optional_slot(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{name} must be an integer >= 0 or None, got {value!r}")
    return value


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for a pull-based ``WorkerAgent`` instance."""

    state_dir: Path
    node_id: str | None = None
    gpu_slots: int | None = None
    cpu_slots: int | None = None
    ane_slots: int | None = None
    legacy_gpu_lock_path: str | None = "auto"
    legacy_queue_root: str | Path = legacy_lock.DEFAULT_LEGACY_QUEUE_ROOT
    evict_server_urls: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    has_weights: tuple[str, ...] = ()
    weights_dirs: tuple[str, ...] = ()
    auto_scan_weights: bool = True
    hf_home: str | None = None
    base_repo_dir: Path | None = None
    max_uma_fraction: float = 0.78
    burden_interval_sec: float = 2.0
    claim_poll_sec: float = 0.25
    lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC
    lease_heartbeat_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC
    strict_drain_timeout_sec: float = 300.0
    strict_quiesce_wait_sec: float = 30.0
    drain_grace_sec: float = 30.0
    log_flush_interval_sec: float = 0.25
    max_log_bytes: int = 50 * 1024 * 1024
    resident_idle_sec: float = field(default_factory=lambda: float(os.getenv("FAST_WORKER_LOCAL_RESIDENT_SEC", "0")))
    resident_max_swap_delta_mib: float = DEFAULT_RESIDENT_MAX_SWAP_DELTA_MIB
    weights_refresh_interval_sec: float = DEFAULT_WEIGHTS_REFRESH_INTERVAL_SEC
    work_gc_grace_sec: float = DEFAULT_WORK_GC_GRACE_SEC
    work_gc_interval_sec: float = DEFAULT_WORK_GC_INTERVAL_SEC
    max_cached_bundles: int = DEFAULT_MAX_CACHED_BUNDLES
    mlx_cache_limit_bytes: int | None = None
    enable_kernel_events: bool = True
    coordinator_url: str | None = None
    bonjour_fallback: bool = False
    bonjour_timeout_sec: float = 2.0
    bonjour_failover_threshold: int = 3

    def __post_init__(self) -> None:
        res_idle = _validate_nonneg_finite(self.resident_idle_sec, "resident_idle_sec")
        if res_idle > MAX_RESIDENT_IDLE_SEC:
            raise ValidationError(
                f"resident_idle_sec cannot exceed {int(MAX_RESIDENT_IDLE_SEC)}"
            )
        object.__setattr__(self, "resident_idle_sec", res_idle)
        object.__setattr__(
            self,
            "resident_max_swap_delta_mib",
            _validate_nonneg_finite(
                self.resident_max_swap_delta_mib, "resident_max_swap_delta_mib"
            ),
        )
        object.__setattr__(
            self,
            "weights_refresh_interval_sec",
            _validate_nonneg_finite(
                self.weights_refresh_interval_sec, "weights_refresh_interval_sec"
            ),
        )
        object.__setattr__(
            self,
            "work_gc_grace_sec",
            _validate_nonneg_finite(self.work_gc_grace_sec, "work_gc_grace_sec"),
        )
        object.__setattr__(
            self,
            "work_gc_interval_sec",
            _validate_nonneg_finite(self.work_gc_interval_sec, "work_gc_interval_sec"),
        )
        if (
            isinstance(self.max_cached_bundles, bool)
            or not isinstance(self.max_cached_bundles, int)
            or self.max_cached_bundles < 0
        ):
            raise ValidationError(
                f"max_cached_bundles must be an integer >= 0, got {self.max_cached_bundles!r}"
            )
        if self.mlx_cache_limit_bytes is not None:
            if (
                isinstance(self.mlx_cache_limit_bytes, bool)
                or not isinstance(self.mlx_cache_limit_bytes, int)
                or self.mlx_cache_limit_bytes <= 0
            ):
                raise ValidationError(
                    "mlx_cache_limit_bytes must be a positive integer or None, "
                    f"got {self.mlx_cache_limit_bytes!r}"
                )
        if not isinstance(self.state_dir, Path):
            object.__setattr__(self, "state_dir", Path(self.state_dir))
        object.__setattr__(
            self,
            "evict_server_urls",
            tuple(str(u) for u in self.evict_server_urls),
        )
        object.__setattr__(self, "tags", tuple(str(t) for t in self.tags))
        object.__setattr__(self, "has_weights", tuple(str(w) for w in self.has_weights))
        object.__setattr__(self, "weights_dirs", tuple(str(d) for d in self.weights_dirs))
        if not isinstance(self.auto_scan_weights, bool):
            raise ValidationError(
                f"auto_scan_weights must be a boolean, got {self.auto_scan_weights!r}"
            )
        if self.hf_home is not None:
            object.__setattr__(self, "hf_home", os.fspath(self.hf_home))
        if self.base_repo_dir is not None and not isinstance(self.base_repo_dir, Path):
            object.__setattr__(self, "base_repo_dir", Path(self.base_repo_dir))

        _validate_optional_slot(self.gpu_slots, "gpu_slots")
        _validate_optional_slot(self.cpu_slots, "cpu_slots")
        _validate_optional_slot(self.ane_slots, "ane_slots")

        uma = _validate_positive_finite(self.max_uma_fraction, "max_uma_fraction")
        if uma > 1.0:
            raise ValidationError(
                f"max_uma_fraction must be in (0.0, 1.0], got {self.max_uma_fraction!r}"
            )
        object.__setattr__(self, "max_uma_fraction", uma)
        object.__setattr__(
            self,
            "burden_interval_sec",
            _validate_positive_finite(self.burden_interval_sec, "burden_interval_sec"),
        )
        object.__setattr__(
            self,
            "claim_poll_sec",
            _validate_positive_finite(self.claim_poll_sec, "claim_poll_sec"),
        )
        object.__setattr__(
            self,
            "lease_ttl_sec",
            _validate_positive_finite(self.lease_ttl_sec, "lease_ttl_sec"),
        )
        object.__setattr__(
            self,
            "lease_heartbeat_sec",
            _validate_positive_finite(self.lease_heartbeat_sec, "lease_heartbeat_sec"),
        )
        object.__setattr__(
            self,
            "strict_drain_timeout_sec",
            _validate_nonneg_finite(self.strict_drain_timeout_sec, "strict_drain_timeout_sec"),
        )
        object.__setattr__(
            self,
            "strict_quiesce_wait_sec",
            _validate_nonneg_finite(self.strict_quiesce_wait_sec, "strict_quiesce_wait_sec"),
        )
        object.__setattr__(
            self,
            "drain_grace_sec",
            _validate_nonneg_finite(self.drain_grace_sec, "drain_grace_sec"),
        )
        object.__setattr__(
            self,
            "log_flush_interval_sec",
            _validate_positive_finite(self.log_flush_interval_sec, "log_flush_interval_sec"),
        )
        if (
            isinstance(self.max_log_bytes, bool)
            or not isinstance(self.max_log_bytes, int)
            or self.max_log_bytes < 0
        ):
            raise ValidationError(
                f"max_log_bytes must be an integer >= 0, got {self.max_log_bytes!r}"
            )
        if not isinstance(self.enable_kernel_events, bool):
            raise ValidationError(
                f"enable_kernel_events must be a boolean, got {self.enable_kernel_events!r}"
            )
        if self.coordinator_url is not None:
            if not isinstance(self.coordinator_url, str):
                raise ValidationError(
                    f"coordinator_url must be a string or None, got {self.coordinator_url!r}"
                )
            cleaned_url = self.coordinator_url.strip()
            object.__setattr__(self, "coordinator_url", cleaned_url or None)
        if not isinstance(self.bonjour_fallback, bool):
            raise ValidationError(
                f"bonjour_fallback must be a boolean, got {self.bonjour_fallback!r}"
            )
        object.__setattr__(
            self,
            "bonjour_timeout_sec",
            _validate_positive_finite(self.bonjour_timeout_sec, "bonjour_timeout_sec"),
        )
        if (
            isinstance(self.bonjour_failover_threshold, bool)
            or not isinstance(self.bonjour_failover_threshold, int)
            or self.bonjour_failover_threshold < 1
        ):
            raise ValidationError(
                f"bonjour_failover_threshold must be an integer >= 1, got {self.bonjour_failover_threshold!r}"
            )


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _normalize_vm_pressure(raw: str | None) -> str:
    val = (raw or "unknown").strip().lower()
    if val == "warning":
        return "warn"
    return val or "unknown"


def _normalize_thermal_state(raw: str | None) -> str:
    val = (raw or "unknown").strip().lower()
    return val or "unknown"


def _is_strict_job(job: JobRecord) -> bool:
    return (
        job.quiesce == QuiesceMode.STRICT
        or job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
    )


def _is_timed_non_strict_job(job: JobRecord) -> bool:
    return (
        job.quiesce in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED)
        and not _is_strict_job(job)
    )


def _is_headroom_gpu_job(job: JobRecord) -> bool:
    return (
        job.quiesce == QuiesceMode.HEADROOM
        and job.workload_class in (WorkloadClass.GPU_DECODE, WorkloadClass.GPU_TRAIN)
    )


def _job_requires_soft_demotion(job: JobRecord) -> bool:
    return (
        job.quiesce == QuiesceMode.SOFT
        or job.workload_class in GPU_WORKLOAD_CLASSES
    )


def _is_bonjour_url(url: str | None) -> bool:
    if not isinstance(url, str):
        return False
    low = url.strip().lower()
    return low == "bonjour" or low.startswith("bonjour://")


def _extract_bonjour_node_id(url: str | None) -> str | None:
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned.lower().startswith("bonjour://"):
        return None
    suffix = cleaned[len("bonjour://") :].strip().strip("/")
    return suffix or None


def _is_remote_lan_url(url: str | None) -> bool:
    """Return True iff ``url`` targets an RFC-1918, link-local, ULA, or ``.local`` mDNS host."""
    if not isinstance(url, str) or not url.strip():
        return False
    import ipaddress
    from urllib.parse import urlsplit

    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost":
        return False
    if host.endswith(".local") and len(host) > len(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        rfc1918_or_ll = (
            ipaddress.IPv4Network("10.0.0.0/8"),
            ipaddress.IPv4Network("172.16.0.0/12"),
            ipaddress.IPv4Network("192.168.0.0/16"),
            ipaddress.IPv4Network("169.254.0.0/16"),
        )
        return any(ip in net for net in rfc1918_or_ll)
    # Strip any IPv6 %scope_id before subnet membership checks.
    unscoped = ipaddress.IPv6Address(int(ip))
    return (
        unscoped in ipaddress.IPv6Network("fe80::/10")
        or unscoped in ipaddress.IPv6Network("fc00::/7")
    )


def _is_transport_error(exc: BaseException) -> bool:
    if isinstance(exc, (AuthError, ValidationError, NotFoundError, FencingAbortError)):
        return False
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    return any(
        cls.__name__ == "CoordinatorUnreachableError" for cls in type(exc).__mro__
    )


def _is_retryable_complete_error(exc: BaseException) -> bool:
    """Return True only for transient transport or HTTP 5xx errors during complete_job."""
    if isinstance(exc, (AuthError, ValidationError, NotFoundError, FencingAbortError)):
        return False
    if isinstance(exc, FastWorkerError):
        code = getattr(exc, "status_code", None)
        if isinstance(code, int) and 400 <= code < 500:
            return False
        if isinstance(code, int) and code >= 500:
            return True
        return _is_transport_error(exc)
    return _is_transport_error(exc)


def _resolve_legacy_lock_path(
    configured: str | None,
    hw: HostHardwareProfile,
    gpu_cores: int,
) -> str | None:
    if configured is None:
        return None
    raw = configured.strip()
    if not raw:
        return None
    if raw.lower() == "auto":
        if hw.os.lower() != "darwin" or gpu_cores <= 0:
            return None
        chip = (hw.chip_family or "").strip().upper()
        if chip.startswith("M5"):
            return DEFAULT_M5_LOCK_PATH
        return DEFAULT_M4_LOCK_PATH
    return canonical_lock_path(raw)


def _probe_git_state(
    cwd: str | Path | None,
    *,
    timeout_sec: float = 0.5,
) -> tuple[str | None, bool | None]:
    """Capture short 12-char git HEAD and tracked-file dirty flag fail-softly."""
    if cwd is None:
        return None, None
    target = Path(cwd)
    if not target.is_dir():
        return None, None
    eff_timeout = max(0.05, float(timeout_sec))
    try:
        head_res = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(target),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if head_res.returncode != 0:
        return None, None
    git_head = head_res.stdout.strip()
    if not git_head:
        return None, None

    try:
        status_res = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(target),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return git_head, None
    if status_res.returncode != 0:
        return git_head, None
    git_dirty = bool(status_res.stdout.strip())
    return git_head, git_dirty


def _truncate_preflight_snippet(
    text: str,
    *,
    max_chars: int = _PREFLIGHT_SNIPPET_MAX_CHARS,
) -> str:
    cleaned = sanitize_log_line(text, max_len=max_chars) or ""
    if len(text.strip()) > max_chars and len(cleaned) >= max_chars:
        return cleaned[: max(1, max_chars - 3)].rstrip() + "..."
    return cleaned


def _drain_pipe_bounded(pipe: Any, chunks: list[bytes], max_bytes: int) -> None:
    if pipe is None:
        return
    captured = 0
    try:
        while True:
            data = pipe.read(8192)
            if not data:
                break
            if captured < max_bytes:
                keep = data[: max_bytes - captured]
                chunks.append(keep)
                captured += len(keep)
    except (OSError, ValueError):
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def _run_preflight_cmd(
    preflight_cmd: str,
    *,
    cwd: str | Path | None,
    env: dict[str, str],
    timeout_sec: float,
    abort_event: threading.Event | None = None,
    stop_event: threading.Event | None = None,
    on_spawn: Callable[[int, int], None] | None = None,
) -> tuple[bool, int | None, str | None, str]:
    """Run ``preflight_cmd`` via ``/bin/sh -c`` in its own session with abort/timeout PGID reap.

    Polls in short slices (``<= 0.05s``) while draining stdout/stderr on helper threads so
    ``abort_event`` / ``stop_event`` interrupt hanging preflights promptly and
    ``_force_kill_and_reap_pgid`` guarantees stubborn grandchildren are reaped.
    Returns ``(ok, exit_code, error_message, log_text)``.
    """
    eff_timeout = max(0.05, float(timeout_sec))
    if (abort_event is not None and abort_event.is_set()) or (
        stop_event is not None and stop_event.is_set()
    ):
        return False, None, "preflight_aborted", "[fast-worker] preflight aborted\n"

    try:
        proc = subprocess.Popen(
            ["/bin/sh", "-c", preflight_cmd],
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as exc:
        err = f"preflight_launch_error: {exc}"
        return False, None, err, f"[fast-worker] preflight failed: {err}\n"

    pgid = int(proc.pid)
    if on_spawn is not None:
        try:
            on_spawn(pgid, pgid)
        except Exception:
            pass
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_thr = threading.Thread(
        target=_drain_pipe_bounded,
        args=(proc.stdout, out_chunks, _PREFLIGHT_MAX_OUTPUT_BYTES),
        name=f"fw-pf-out-{pgid}",
        daemon=True,
    )
    err_thr = threading.Thread(
        target=_drain_pipe_bounded,
        args=(proc.stderr, err_chunks, _PREFLIGHT_MAX_OUTPUT_BYTES),
        name=f"fw-pf-err-{pgid}",
        daemon=True,
    )
    out_thr.start()
    err_thr.start()

    deadline = time.monotonic() + eff_timeout
    aborted = False
    timed_out = False

    while True:
        if proc.poll() is not None:
            break
        if (abort_event is not None and abort_event.is_set()) or (
            stop_event is not None and stop_event.is_set()
        ):
            aborted = True
            break
        now = time.monotonic()
        remaining = deadline - now
        if remaining <= 0.0:
            timed_out = True
            break
        slice_sec = min(_PREFLIGHT_POLL_SLICE_SEC, max(0.005, remaining))
        if abort_event is not None:
            abort_event.wait(timeout=slice_sec)
        elif stop_event is not None:
            stop_event.wait(timeout=slice_sec)
        else:
            time.sleep(slice_sec)

    if aborted or timed_out:
        # Attempt gentle SIGCONT+SIGTERM first, then guaranteed full-PGID SIGKILL & reap.
        for sig in (signal.SIGCONT, signal.SIGTERM):
            try:
                os.killpg(pgid, sig)
            except OSError:
                break
        term_deadline = time.monotonic() + 0.08
        while proc.poll() is None and time.monotonic() < term_deadline:
            time.sleep(0.01)
        _force_kill_and_reap_pgid(proc, pgid, wait_sec=2.0)

    out_thr.join(timeout=0.5)
    err_thr.join(timeout=0.5)
    stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
    combined_raw = "\n".join(p for p in (stderr.strip(), stdout.strip()) if p)

    if aborted:
        log_text = "[fast-worker] preflight aborted\n"
        if combined_raw:
            log_text += f"{combined_raw}\n"
        return False, None, "preflight_aborted", log_text

    if timed_out:
        snippet = _truncate_preflight_snippet(combined_raw) if combined_raw else ""
        err_msg = (
            f"preflight_timeout: timed out after {eff_timeout:.1f}s"
            + (f": {snippet}" if snippet else "")
        )
        log_text = f"[fast-worker] preflight timed out after {eff_timeout:.1f}s\n"
        if combined_raw:
            log_text += f"{combined_raw}\n"
        return False, None, err_msg, log_text

    rc = proc.returncode
    if rc == 0:
        return True, 0, None, combined_raw
    snippet = _truncate_preflight_snippet(combined_raw) if combined_raw else "non-zero exit"
    err_msg = f"preflight_failed (exit={rc}): {snippet}"
    log_text = f"[fast-worker] preflight failed (exit={rc}): {snippet}\n"
    if combined_raw:
        log_text += f"{combined_raw}\n"
    return False, rc, err_msg, log_text


def _build_node_capabilities(
    hw: HostHardwareProfile,
    config: AgentConfig,
    *,
    code_fingerprint: str = "",
) -> NodeCapabilities:
    gpu_cores = 0 if config.gpu_slots == 0 else int(hw.gpu_cores or 0)
    if config.gpu_slots is not None and config.gpu_slots > 0 and gpu_cores == 0:
        gpu_cores = int(config.gpu_slots)
    has_nax = False if config.gpu_slots == 0 else bool(hw.has_nax)

    ane_cores = 0 if config.ane_slots == 0 else int(hw.ane_cores or 0)
    if config.ane_slots is not None and config.ane_slots > 0 and ane_cores == 0:
        ane_cores = int(config.ane_slots)

    cpu_cores = int(hw.cpu_cores)
    perf_cores = int(hw.perf_cores)
    eff_cores = int(hw.eff_cores)
    has_eff_cores = bool(hw.has_eff_cores)
    if config.cpu_slots is not None:
        cpu_cores = max(0, int(config.cpu_slots))
        perf_cores = min(max(0, perf_cores), cpu_cores)
        eff_cores = min(max(0, eff_cores), max(0, cpu_cores - perf_cores))
        has_eff_cores = eff_cores > 0

    if config.auto_scan_weights:
        merged_weights = list(
            discover_cached_weights(
                config.weights_dirs,
                hf_home=config.hf_home,
                explicit=(*config.has_weights, *hw.has_weights),
            )
        )
    else:
        seen_w: set[str] = set()
        merged_weights = []
        for raw_w in (*config.has_weights, *sorted(hw.has_weights)):
            cleaned_w = str(raw_w).strip()
            if cleaned_w and cleaned_w not in seen_w:
                seen_w.add(cleaned_w)
                merged_weights.append(cleaned_w)

    return NodeCapabilities(
        os=hw.os,
        arch=hw.arch,
        chip_family=hw.chip_family or "",
        gpu_family=hw.gpu_family or "",
        hw_model=hw.hw_model,
        mem_gb=hw.mem_gb,
        cpu_cores=cpu_cores,
        perf_cores=perf_cores,
        eff_cores=eff_cores,
        has_eff_cores=has_eff_cores,
        gpu_cores=gpu_cores,
        has_nax=has_nax,
        ane_cores=ane_cores,
        dual_ane=bool(ane_cores >= 32),
        nperflevels=int(hw.nperflevels),
        perflevel_cores=list(hw.perflevel_cores),
        perflevel_names=list(hw.perflevel_names),
        tags=list(config.tags),
        has_weights=merged_weights,
        code_fingerprint=code_fingerprint,
    )


def _coordinator_wait_sec(
    job: JobRecord,
    *,
    now: float | None = None,
    elapsed_sec: float = 0.0,
    coordinator_clock_anchor: tuple[float, float] | None = None,
) -> float:
    """Compute elapsed wait seconds for ``job`` without cross-clock drift (fs-exf9).

    Precedence:
    1. Explicit ``now`` (e.g. deterministic unit tests): ``max(0.0, float(now) - enqueued_at)``.
    2. Claimed job with finite ``job.started_at > 0``: same-clock coordinator delta
       ``max(0.0, float(job.started_at) - enqueued_at)`` plus bounded local monotonic
       ``elapsed_sec`` (clamping backward NTP steps ``started_at < enqueued_at`` to
       ``0.0 + extra_elapsed`` without mixing clocks).
    3. Unclaimed / reserved ``QUEUED`` job with a live coordinator clock anchor
       ``(coord_ts, mono_at_recv)`` captured from coordinator ``NodeRecord`` responses:
       ``max(0.0, (coord_ts - enqueued_at) + max(0.0, time.monotonic() - mono_at_recv))``
       so two-step strict reservations stay immune to remote agent wall-clock skew.
    4. Fallback to ``max(0.0, time.time() - enqueued_at)`` only when neither
       ``started_at`` nor a valid coordinator clock anchor is available.
    """
    enqueued_raw = job.enqueued_at
    if enqueued_raw is None or isinstance(enqueued_raw, bool):
        return 0.0
    try:
        enqueued_at = float(enqueued_raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(enqueued_at) or enqueued_at <= 0.0:
        return 0.0
    if isinstance(elapsed_sec, bool):
        extra_elapsed = 0.0
    else:
        try:
            parsed_elapsed = float(elapsed_sec)
        except (TypeError, ValueError):
            parsed_elapsed = 0.0
        extra_elapsed = (
            max(0.0, parsed_elapsed) if math.isfinite(parsed_elapsed) else 0.0
        )
    if now is not None:
        if isinstance(now, bool):
            return 0.0
        try:
            now_val = float(now)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(now_val):
            return 0.0
        return max(0.0, now_val - enqueued_at)
    started_raw = job.started_at
    if started_raw is not None and not isinstance(started_raw, bool):
        try:
            started_at = float(started_raw)
        except (TypeError, ValueError):
            started_at = math.nan
        if math.isfinite(started_at) and started_at > 0.0:
            return max(0.0, started_at - enqueued_at) + extra_elapsed
    if (
        coordinator_clock_anchor is not None
        and isinstance(coordinator_clock_anchor, tuple)
        and len(coordinator_clock_anchor) == 2
    ):
        raw_coord_ts, raw_mono_recv = coordinator_clock_anchor
        if not isinstance(raw_coord_ts, bool) and not isinstance(raw_mono_recv, bool):
            try:
                coord_ts = float(raw_coord_ts)
                mono_recv = float(raw_mono_recv)
            except (TypeError, ValueError):
                coord_ts = math.nan
                mono_recv = math.nan
            if math.isfinite(coord_ts) and coord_ts > 0.0 and math.isfinite(mono_recv):
                mono_delta = max(0.0, time.monotonic() - mono_recv)
                return max(0.0, (coord_ts - enqueued_at) + mono_delta)
    return max(0.0, time.time() - enqueued_at)


@dataclass
class _ActiveJob:
    job: JobRecord
    fencing_token: int
    handle: RunningProcessHandle | None = None
    lease_until: float = 0.0
    phase: str = "starting"  # starting | running | finishing
    uses_legacy_lock: bool = False
    acquiring_legacy_lock: bool = False
    paused_handles: list[RunningProcessHandle] = field(default_factory=list)
    evicted_servers: list[str] = field(default_factory=list)
    abort_event: threading.Event = field(default_factory=threading.Event)
    fencing_aborted: bool = False
    cancel_requested: bool = False
    preempt_requested: bool = False
    preempted_by: str | None = None
    thread: threading.Thread | None = None
    last_output_at: float | None = None
    last_log_line: str | None = None
    git_head: str | None = None
    git_dirty: bool | None = None
    quiesce_degraded: bool = False
    quiesce_degraded_wait_sec: float | None = None
    quiesce_degraded_reason: str | None = None
    contender_samples: list[dict[str, Any]] = field(default_factory=list)
    contenders_seen: set[str] = field(default_factory=set)
    run_started_mono: float | None = None
    during_total_ticks: int = 0
    during_contended_ticks: int = 0
    during_consec_contended: int = 0
    during_max_consec_contended: int = 0
    midrun_contender_categories: set[str] = field(default_factory=set)
    contended_midrun: bool = False
    pre_cltm_frac: float | None = None
    max_during_cltm_frac: float | None = None
    pre_contender_count: int = 0
    max_during_contender_count: int = 0
    during_external_agx_ticks: int = 0
    during_cltm_clamped_ticks: int = 0
    managed_coexec_cpu_jobs: int = 0
    managed_coexec_mem_jobs: int = 0
    released_prespawn: bool = False
    pause_lock: threading.Lock = field(default_factory=threading.Lock)
    user_paused: bool = False
    preempt_paused: bool = False
    pressure_paused: bool = False
    strict_paused: bool = False
    resume_pending: bool = False
    preempt_unclaimed_ticks: int = 0
    preempt_cooldown_until: float = 0.0
    preempt_backoff_strikes: int = 0
    preempt_last_waiter_sig: tuple[str, ...] = ()
    workdir_name: str | None = None
    preflight_pid: int | None = None
    preflight_pgid: int | None = None
    extended_timeout_sec: float | None = None

    def child_env(self, node_id: str) -> dict[str, str]:
        """The current claim supplies worker identity even if the caller sets these keys."""
        return {
            **self.job.env,
            "FAST_WORKER_JOB_ID": self.job.job_id,
            "FAST_WORKER_NODE_ID": node_id,
            "FAST_WORKER_FENCING_TOKEN": str(self.fencing_token),
            # A release before launch restores attempts and advances the fence.
            # A requeue after launch also retains the preemption record.
            "FAST_WORKER_FIRST_ATTEMPT": "1" if self.job.attempts == 1 and not self.job.preempted_by else "0",
        }


@dataclass(frozen=True)
class _FlockHolderClassification:
    """Managed-vs-external ownership classification for legacy flock holder(s) (fs-pgqh)."""

    info: legacy_lock.ExternalFlockHolderInfo | None
    paused_entries: tuple[_ActiveJob, ...] = ()
    running_entries: tuple[_ActiveJob, ...] = ()
    unmatched_pids: tuple[int, ...] = ()


class _LocalLogShipper:
    """Tails a local job log file and ships byte chunks to the coordinator."""

    def __init__(
        self,
        *,
        log_path: Path,
        entry: _ActiveJob,
        node_id: str,
        client: CoordinatorClient,
        interval_sec: float,
        on_fencing_abort: Any,
        on_output_liveness: Callable[[_ActiveJob, float, str | None], None] | None = None,
    ) -> None:
        self._log_path = log_path
        self._entry = entry
        self._node_id = node_id
        self._client = client
        self._interval_sec = max(0.02, float(interval_sec))
        self._on_fencing_abort = on_fencing_abort
        self._on_output_liveness = on_output_liveness
        self._offset = 0
        self._line_tail = ""
        self._in_marker_line = False
        self._tail_emitted = False
        self._flush_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        thread = threading.Thread(
            target=self._run,
            name=f"fw-logship-{self._entry.job.job_id}",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(timeout=self._interval_sec):
            if self._entry.fencing_aborted:
                break
            self.flush_once()

    @staticmethod
    def _is_executor_marker_line(cleaned: str) -> bool:
        return (
            cleaned == TICK_LINE_PREFIX
            or cleaned.startswith(f"{TICK_LINE_PREFIX} ")
            or cleaned == RECEIPT_LINE_PREFIX
            or cleaned.startswith(f"{RECEIPT_LINE_PREFIX} ")
        )

    @classmethod
    def _is_potential_marker_prefix(cls, text: str) -> bool:
        if not text:
            return False
        if cls._is_executor_marker_line(text):
            return True
        return any(
            prefix.startswith(text)
            for prefix in (f"{TICK_LINE_PREFIX} ", f"{RECEIPT_LINE_PREFIX} ")
        )

    def _extract_liveness_line(self, chunk: bytes) -> tuple[str | None, bool]:
        """Extract the newest non-marker log line and whether chunk had real child output.

        Streaming line state machine across arbitrary chunk boundaries:
        - Executor-generated ``[fw-tick]`` and ``[fw-receipt]`` lines (even when split
          across chunks or preceded by a synthetic ``\\n`` after a partial child line)
          never advance ``last_output_at`` or replace ``last_log_line``.
        - Incomplete trailing fragments that could be a prefix of ``[fw-tick] `` or
          ``[fw-receipt] `` are buffered until the next chunk resolves them.
        """
        text = chunk.decode("utf-8", errors="replace")
        if not text:
            return None, False

        parts = text.replace("\r", "\n").split("\n")
        completed_segments = parts[:-1]
        trailing_seg = parts[-1]

        last_non_empty: str | None = None
        had_child_output = False

        for idx, seg in enumerate(completed_segments):
            if idx == 0:
                if self._in_marker_line:
                    # Completing a marker line that began in a previous chunk.
                    self._line_tail = ""
                    self._in_marker_line = False
                    self._tail_emitted = False
                    continue

                if seg == "" and self._tail_emitted:
                    # Synthetic newline (e.g. from write_marker / _append_terminal_receipt_marker)
                    # or bare line break right after an already-emitted partial child line.
                    self._line_tail = ""
                    self._tail_emitted = False
                    continue

                full_line = self._line_tail + seg
                self._line_tail = ""
                self._tail_emitted = False
            else:
                full_line = seg

            cleaned = sanitize_log_line(full_line)
            if cleaned and self._is_executor_marker_line(cleaned):
                continue

            if full_line == "":
                # A bare newline on its own (e.g. an empty echo line) is child output
                # UNLESS this chunk is purely a synthetic leading newline immediately
                # preceding an executor marker line.
                next_idx = idx + 1
                next_seg = (
                    completed_segments[next_idx]
                    if next_idx < len(completed_segments)
                    else trailing_seg
                )
                next_clean = sanitize_log_line(next_seg) if next_seg else ""
                if next_clean and (
                    self._is_executor_marker_line(next_clean)
                    or self._is_potential_marker_prefix(next_clean)
                ):
                    continue

            had_child_output = True
            if cleaned:
                last_non_empty = cleaned

        if not self._in_marker_line and trailing_seg:
            if not completed_segments:
                # Continuing the same incomplete line from the prior chunk.
                full_tail = self._line_tail + trailing_seg
            else:
                # Fresh incomplete line after at least one line break in this chunk.
                self._line_tail = ""
                self._in_marker_line = False
                self._tail_emitted = False
                full_tail = trailing_seg

            if self._is_executor_marker_line(full_tail):
                self._line_tail = full_tail[-4096:]
                self._in_marker_line = True
                self._tail_emitted = False
            elif self._is_potential_marker_prefix(full_tail):
                # Hold in buffer until subsequent bytes disambiguate marker vs child output.
                self._line_tail = full_tail[-4096:]
                self._in_marker_line = False
                self._tail_emitted = False
            else:
                self._line_tail = full_tail[-4096:]
                self._in_marker_line = False
                self._tail_emitted = True
                had_child_output = True
                cleaned = sanitize_log_line(full_tail)
                if cleaned:
                    last_non_empty = cleaned
        elif trailing_seg:
            # Continuing an in-progress marker line across chunks.
            self._line_tail = (self._line_tail + trailing_seg)[-4096:]
        else:
            # Chunk ended cleanly on a line break; reset trailing state.
            self._line_tail = ""
            self._in_marker_line = False
            self._tail_emitted = False

        return last_non_empty, had_child_output

    def flush_once(self) -> None:
        if self._entry.fencing_aborted:
            return
        with self._flush_lock:
            if self._entry.fencing_aborted or not self._log_path.exists():
                return
            try:
                with open(self._log_path, "rb") as fh:
                    fh.seek(self._offset)
                    while not self._entry.fencing_aborted:
                        chunk = fh.read(_LOG_SHIP_CHUNK_BYTES)
                        if not chunk:
                            break
                        try:
                            self._client.append_job_logs(
                                self._entry.job.job_id,
                                self._node_id,
                                self._entry.fencing_token,
                                chunk,
                            )
                        except FencingAbortError:
                            self._on_fencing_abort(self._entry, fencing=True)
                            return
                        except Exception:
                            # Keep offset, _line_tail, and liveness unchanged so retries
                            # never fabricate fresh liveness on a stalled job.
                            return
                        self._offset += len(chunk)
                        if self._on_output_liveness is not None:
                            last_line, had_child_output = self._extract_liveness_line(chunk)
                            if had_child_output:
                                self._on_output_liveness(self._entry, time.time(), last_line)
            except OSError:
                return

    def _has_trailing_bytes(self) -> bool:
        try:
            return self._log_path.exists() and self._log_path.stat().st_size > self._offset
        except OSError:
            return False

    def stop_and_final_flush(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        backoffs = (0.1, 0.2)
        for attempt in range(3):
            if self._entry.fencing_aborted:
                return
            self.flush_once()
            if self._entry.fencing_aborted or not self._has_trailing_bytes():
                return
            if attempt < len(backoffs):
                time.sleep(backoffs[attempt])


# ---------------------------------------------------------------------------
# WorkerAgent Daemon
# ---------------------------------------------------------------------------


class WorkerAgent:
    """Pull-based multi-machine worker agent daemon."""

    def __init__(
        self,
        client: CoordinatorClient,
        config: AgentConfig,
        *,
        probe: TelemetryProbe | None = None,
        placement: PlacementBackend | None = None,
        executor: JobExecutor | None = None,
        syncer: Any | None = None,
        evictor: Any | None = None,
        quiescence_checker: Any | None = None,
        kernel_event_monitor: Any | None = None,
    ) -> None:
        self._client: CoordinatorClient = client
        self._config: AgentConfig = config
        self._state_dir: Path = Path(os.path.realpath(os.fspath(config.state_dir)))
        self._work_root: Path = self._state_dir / "work"
        self._bundle_cache_dir: Path = self._state_dir / "bundle_cache"
        self._agent_logs_dir: Path = self._state_dir / "agent_logs"

        self._owns_probe = probe is None
        self._probe: TelemetryProbe = (
            probe
            if probe is not None
            else create_telemetry_probe(
                weights_dirs=None if config.auto_scan_weights else (config.weights_dirs or None)
            )
        )

        if executor is not None:
            self._executor: JobExecutor = executor
            self._placement: PlacementBackend = (
                placement
                if placement is not None
                else getattr(executor, "placement_backend", create_placement_backend())
            )
        else:
            self._placement = (
                placement if placement is not None else create_placement_backend()
            )
            self._executor = JobExecutor(placement_backend=self._placement)

        self._syncer: Any | None = syncer
        self._evictor: Any = evictor if evictor is not None else IdleEvictHttpHook()
        self._quiescence_checker: Any | None = quiescence_checker
        self._injected_kernel_monitor: Any | None = kernel_event_monitor
        self._kernel_monitor: Any | None = None
        self._owns_kernel_monitor: bool = False

        self._hw: HostHardwareProfile = self._probe.probe_hardware()
        self._node_id: str = derive_node_id(
            config.node_id,
            hostname=self._hw.hostname or self._hw.node_id or None,
            chip=self._hw.chip_family or self._hw.arch or None,
            ram_gb=self._hw.mem_gb if (self._hw.mem_gb and self._hw.mem_gb > 0.0) else None,
        )
        self._resident = None
        if config.resident_idle_sec and config.gpu_slots in (None, 1):
            from .resident import ResidentPool, idle_marker

            self._resident = ResidentPool(self._executor, config.resident_idle_sec, config.legacy_queue_root,
                                          marker=idle_marker(self._state_dir, self._node_id))
        self._code_fingerprint: str = compute_code_fingerprint()
        self._caps: NodeCapabilities = _build_node_capabilities(
            self._hw,
            config,
            code_fingerprint=self._code_fingerprint,
        )
        resolved_lock = _resolve_legacy_lock_path(
            config.legacy_gpu_lock_path,
            self._hw,
            self._caps.gpu_cores,
        )
        self._protected_lock = resolved_lock
        if resolved_lock and getattr(client, "protected_transport", False) is True:
            self._caps.protected_placement = 1
        self._node_config: NodeConfig = NodeConfig(
            max_uma_fraction=config.max_uma_fraction,
            legacy_gpu_lock_path=resolved_lock,
            evict_server_urls=list(config.evict_server_urls),
            max_log_mib=max(1, config.max_log_bytes // (1024 * 1024)),
            tags=list(config.tags),
        )

        self._state_lock = threading.RLock()
        self._state_cv = threading.Condition(self._state_lock)
        self._demotion_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._heartbeat_send_lock = threading.Lock()
        self._heartbeat_epoch: int = 0

        self._active_jobs: dict[str, _ActiveJob] = {}
        self._job_threads: set[threading.Thread] = set()
        self._reserving_strict_job_id: str | None = None
        self._reserving_strict_job: JobRecord | None = None
        self._coordinator_reserved_strict_job_id: str | None = None
        self._coordinator_clock_anchor: tuple[float, float] | None = None
        self._reservation_confirmed_by_coordinator: bool = False
        self._draining: bool = False
        self._update_draining: bool = False
        self._shutdown_requested: bool = False
        self._external_flock_until: float = 0.0
        self._strict_contended_until: float = 0.0
        self._strict_idle_yield_until: float = 0.0
        self._strict_idle_wait_job_id: str | None = None
        self._strict_idle_wait_started_mono: float | None = None
        self._evict_busy_until: float = 0.0
        self._policy = BoPFAgedSJFPolicy()
        self._legacy_ticket_bridge = legacy_lock.LegacyQueueTicketBridge(
            node_id=self._node_id,
            queue_root=config.legacy_queue_root,
        )
        self._legacy_ticket_handoff_until: float = 0.0

        self._cached_quiescence: QuiescenceReport | None = None
        self._cached_quiescence_mono: float = 0.0
        self._cached_flock_holder: str | None = None
        self._cached_flock_holder_info: legacy_lock.ExternalFlockHolderInfo | None = None
        self._cached_flock_holder_ancestors: dict[int, tuple[tuple[int, int | None], ...]] = {}
        self._cached_flock_holder_path: str | None = None
        self._cached_flock_holder_mono: float = 0.0
        self._flock_holder_cache_epoch: int = 0
        self._flock_holder_refreshing: bool = False
        self._flock_holder_first_seen_wall: float | None = None
        self._flock_holder_first_seen_mono: float | None = None
        self._flock_holder_tracked_path: str | None = None
        self._flock_holder_tracked_pid: int | None = None
        self._latest_assessment: BurdenAssessment | None = None
        self._latest_telemetry: NodeTelemetry | None = None

        self._started: bool = False
        self._stopped: bool = False
        self._stop_event = threading.Event()
        self._drain_event = threading.Event()
        self._teardown_abort_event = threading.Event()
        self._run_wakeup_event = threading.Event()
        self._force_cancel_event = threading.Event()
        self._burden_cv = threading.Condition()
        self._burden_wake_requested: bool = False
        self._kernel_memory_pressured: bool = False
        self._kernel_memory_critical: bool = False
        self._gpu_resuming_job_ids: set[str] = set()
        self._gpu_claim_in_flight: bool = False
        self._claim_in_flight: bool = False
        initial_coord_nid = _extract_bonjour_node_id(config.coordinator_url)
        if initial_coord_nid is None:
            raw_client_nid = getattr(client, "_initial_coordinator_node_id", None)
            if isinstance(raw_client_nid, str) and raw_client_nid.strip():
                initial_coord_nid = raw_client_nid.strip()
        self._known_coordinator_node_id: str | None = initial_coord_nid
        self._last_bonjour_attempt_mono: float = 0.0
        self._last_weights_refresh_mono: float = time.monotonic()
        self._last_weights_mtime_sig: tuple[tuple[str, int, int], ...] = (
            _weights_roots_mtime_sig(config.weights_dirs, hf_home=config.hf_home)
            if config.auto_scan_weights
            else ()
        )
        self._weights_refresh_lock = threading.Lock()
        self._weights_registration_dirty: bool = False
        self._weights_push_failures: int = 0
        self._weights_push_backoff_until: float = 0.0
        self._last_work_gc_mono: float = 0.0

        self._burden_thread: threading.Thread | None = None
        self._claim_thread: threading.Thread | None = None
        self._kernel_event_thread: threading.Thread | None = None

    @property
    def node_id(self) -> str:
        return self._node_id

    # -----------------------------------------------------------------------
    # Lifecycle API
    # -----------------------------------------------------------------------

    def start(self) -> None:
        """Register node with coordinator and launch burden & claim worker loops."""
        with self._state_lock:
            if self._started:
                return
            self._stopped = False
            self._stop_event.clear()

        self._state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._state_dir, 0o700)
        except OSError:
            pass
        self._work_root.mkdir(parents=True, exist_ok=True)
        self._agent_logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.gc_orphaned_workdirs()
        except Exception:
            logger.debug("WorkerAgent(%s) startup workdir GC failed", self._node_id, exc_info=True)
        self._last_work_gc_mono = time.monotonic()

        already_resolved = bool(
            getattr(self._client, "_initial_health_verified", False)
            and getattr(self._client, "_resolved_from_url", None) == self._config.coordinator_url
        )
        if _is_bonjour_url(self._config.coordinator_url) and not already_resolved:
            self._try_bonjour_rebind(reason="startup", force=True)

        self._register_with_backoff()
        if (
            self._stop_event.is_set()
            or self._shutdown_requested
            or self._drain_event.is_set()
        ):
            return
        health_info: dict[str, Any] | None = None
        if self._resident or (
            self._known_coordinator_node_id is None
            and (
                _is_bonjour_url(self._config.coordinator_url)
                or (
                    self._config.bonjour_fallback
                    and _is_remote_lan_url(
                        getattr(self._client, "base_url", None) or self._config.coordinator_url
                    )
                )
            )
        ):
            try:
                health_info = self._client.health()
            except Exception:
                health_info = None
        if isinstance(health_info, Mapping):
            raw_coord_nid = health_info.get("node_id")
            if isinstance(raw_coord_nid, str) and raw_coord_nid.strip():
                self._known_coordinator_node_id = raw_coord_nid.strip()
        if self._resident:
            compatible = bool(
                isinstance(health_info, Mapping)
                and health_info.get("authenticated")
                and health_info.get("code_fingerprint") == self._code_fingerprint
            )
            if not compatible:
                # Older schedulers cannot account for idle memory.
                self._resident = None

        kernel_monitor: Any | None = None
        owns_kernel_monitor = False
        if self._injected_kernel_monitor is not None:
            kernel_monitor = self._injected_kernel_monitor
        elif self._config.enable_kernel_events and sys.platform == "darwin":
            try:
                kernel_monitor = DarwinKernelEventMonitor()
                owns_kernel_monitor = True
            except Exception:
                kernel_monitor = None
        if kernel_monitor is not None and not bool(getattr(kernel_monitor, "is_supported", False)):
            if owns_kernel_monitor:
                try:
                    kernel_monitor.close()
                except Exception:
                    pass
            kernel_monitor = None
            owns_kernel_monitor = False

        with self._state_lock:
            if (
                self._stop_event.is_set()
                or self._shutdown_requested
                or self._drain_event.is_set()
            ):
                if owns_kernel_monitor and kernel_monitor is not None:
                    try:
                        kernel_monitor.close()
                    except Exception:
                        pass
                return
            self._burden_thread = threading.Thread(
                target=self._burden_loop,
                name=f"fw-agent-burden-{self._node_id}",
                daemon=True,
            )
            self._claim_thread = threading.Thread(
                target=self._claim_loop,
                name=f"fw-agent-claim-{self._node_id}",
                daemon=True,
            )
            self._kernel_monitor = kernel_monitor
            self._owns_kernel_monitor = owns_kernel_monitor
            if kernel_monitor is not None:
                self._kernel_event_thread = threading.Thread(
                    target=self._kernel_event_loop,
                    args=(kernel_monitor,),
                    name=f"fw-agent-kevents-{self._node_id}",
                    daemon=True,
                )
            self._started = True
            self._burden_thread.start()
            self._claim_thread.start()
            if self._kernel_event_thread is not None:
                self._kernel_event_thread.start()

    def run_forever(self) -> None:
        """Start the agent, handle SIGTERM/SIGINT cleanly, and block until shutdown."""
        installed_signals = False
        prev_sigterm: Any = None
        prev_sigint: Any = None

        if threading.current_thread() is threading.main_thread():
            def _handle_signal(_signum: int, _frame: Any) -> None:
                if not self._drain_event.is_set():
                    self._shutdown_requested = True
                    self._draining = True
                    self._drain_event.set()
                    self._run_wakeup_event.set()
                else:
                    self._force_cancel_event.set()
                    self._run_wakeup_event.set()

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, _handle_signal)
            signal.signal(signal.SIGINT, _handle_signal)
            installed_signals = True

        try:
            self.start()
            while not self._stop_event.is_set() and not self._drain_event.is_set():
                self._run_wakeup_event.wait(timeout=0.25)
                if self._drain_event.is_set():
                    break
        finally:
            try:
                self.shutdown()
            finally:
                if installed_signals:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                    signal.signal(signal.SIGINT, prev_sigint)

    def request_drain(self) -> None:
        """Signal the agent to stop claiming new jobs and drain active jobs."""
        self._shutdown_requested = True
        self._draining = True
        self._drain_event.set()
        self._run_wakeup_event.set()
        if self._state_lock.acquire(blocking=False):
            try:
                self._state_cv.notify_all()
            finally:
                self._state_lock.release()

    @property
    def is_update_draining(self) -> bool:
        """Return True while this node is locally self-draining for an automatic release update."""
        with self._state_lock:
            return bool(self._update_draining)

    @property
    def active_job_count(self) -> int:
        """Return the number of currently active jobs on this worker node."""
        with self._state_lock:
            return len(self._active_jobs)

    def begin_update_drain(self) -> bool:
        """Stop claiming new jobs on this node locally while letting active jobs finish naturally."""
        with self._state_lock:
            if self._update_draining:
                return False
            self._update_draining = True
            self._heartbeat_epoch += 1
            was_started = self._started
            self._state_cv.notify_all()
        if self._resident:
            self._resident.retire()
        self._resume_preempt_paused_jobs(clear_preempt=True)
        if was_started:
            self._push_status_heartbeat(override_state=BurdenState.DRAINING)
        return True

    def cancel_update_drain(self) -> bool:
        """Clear local auto-update self-drain (e.g. if release symlink reverted) and resume claiming."""
        with self._state_lock:
            if not self._update_draining:
                return False
            self._update_draining = False
            self._heartbeat_epoch += 1
            was_started = self._started
            self._state_cv.notify_all()
        if was_started:
            self._push_status_heartbeat()
        return True

    def is_idle_for_update(self) -> bool:
        """Return True iff local update drain is armed and zero jobs/claims/reservations are active."""
        with self._state_lock:
            return bool(
                self._update_draining
                and not self._active_jobs
                and not self._job_threads
                and not self._claim_in_flight
                and self._reserving_strict_job_id is None
                and not self._gpu_resuming_job_ids
            )

    def _cancel_and_join_job_threads(self) -> None:
        with self._state_lock:
            self._teardown_abort_event.set()
            remaining_entries = list(self._active_jobs.values())
            for entry in remaining_entries:
                entry.cancel_requested = True
                entry.abort_event.set()
            self._state_cv.notify_all()

        # Cancel any remaining stragglers outside _state_lock (preserving K1 reap-before-unlock).
        max_kill_grace = 0.0
        for entry in remaining_entries:
            max_kill_grace = max(max_kill_grace, float(entry.job.kill_grace_sec))
            handle = entry.handle
            if handle is not None and handle.is_running:
                try:
                    handle.cancel(reason="agent_shutdown")
                except Exception:
                    pass

        # Wait for all active job threads (and their handles) to finish cleanup.
        teardown_deadline = time.monotonic() + max(10.0, max_kill_grace + 10.0)
        while True:
            with self._state_lock:
                threads = [
                    t for t in self._job_threads if t is not threading.current_thread()
                ]
            if not threads:
                break
            rem = teardown_deadline - time.monotonic()
            if rem <= 0.0:
                break
            for thr in threads:
                thr.join(timeout=min(0.25, max(0.01, teardown_deadline - time.monotonic())))

    def shutdown(self, *, grace_sec: float | None = None) -> None:
        """Gracefully drain active jobs up to ``grace_sec``, cancel stragglers, and stop."""
        eff_grace = (
            self._config.drain_grace_sec
            if grace_sec is None
            else max(0.0, float(grace_sec))
        )

        # Wake all waiting loops immediately before serializing teardown on _shutdown_lock.
        with self._state_lock:
            self._shutdown_requested = True
            self._draining = True
            self._drain_event.set()
            self._run_wakeup_event.set()
            self._state_cv.notify_all()
        if self._resident:
            self._resident.retire(close=True)
        self._legacy_ticket_bridge.clear()
        self._resume_preempt_paused_jobs(clear_preempt=True)

        with self._shutdown_lock:
            with self._state_lock:
                if self._stopped:
                    return
                was_started = self._started

            # Best-effort immediate draining heartbeat so coordinator stops routing new work.
            if was_started:
                self._push_status_heartbeat(override_state=BurdenState.DRAINING)

            # Wait up to eff_grace for active jobs to finish naturally.
            deadline = time.monotonic() + eff_grace
            with self._state_lock:
                while self._active_jobs and not self._force_cancel_event.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._state_cv.wait(timeout=min(remaining, 0.1))

            # First cancel + join pass for active jobs past grace.
            self._cancel_and_join_job_threads()

            # Join _claim_thread before final job-thread drain & burden/probe teardown.
            with self._state_lock:
                claim_thr = self._claim_thread
                self._claim_thread = None
                self._state_cv.notify_all()

            if claim_thr is not None and claim_thr is not threading.current_thread():
                claim_thr.join(timeout=5.0)

            # Second cancel + join pass in case _claim_thread spawned a job right before exit.
            self._cancel_and_join_job_threads()

            # Stop and join _burden_thread & _kernel_event_thread strictly before closing the probe.
            with self._state_lock:
                self._stop_event.set()
                self._state_cv.notify_all()
                burden_thr = self._burden_thread
                self._burden_thread = None
                kernel_thr = self._kernel_event_thread
                self._kernel_event_thread = None
                kernel_mon = self._kernel_monitor
                self._kernel_monitor = None
                self._owns_kernel_monitor = False
                self._started = False
                self._stopped = True

            self._wake_burden_loop()
            if kernel_mon is not None:
                close_mon = getattr(kernel_mon, "close", None)
                if callable(close_mon):
                    try:
                        close_mon()
                    except Exception:
                        pass

            if kernel_thr is not None and kernel_thr is not threading.current_thread():
                kernel_thr.join(timeout=5.0)

            if burden_thr is not None and burden_thr is not threading.current_thread():
                burden_thr.join(timeout=5.0)

            # Close owned probe STRICTLY LAST after every worker thread has exited.
            if self._owns_probe:
                close_fn = getattr(self._probe, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

    def stop(self, *, grace_sec: float | None = None) -> None:
        """Alias for ``shutdown(grace_sec=...)``."""
        self.shutdown(grace_sec=grace_sec)

    def _wake_burden_loop(self) -> None:
        with self._burden_cv:
            self._burden_wake_requested = True
            self._burden_cv.notify_all()

    def _try_bonjour_rebind(self, *, reason: str, force: bool = False) -> bool:
        """Resolve ``bonjour://`` or opt-in pinned LAN DHCP-failover coordinator address and re-bind client."""
        set_url_fn = getattr(self._client, "set_base_url", None)
        if not callable(set_url_fn):
            return False

        now_mono = time.monotonic()
        min_interval = max(1.0, float(self._config.bonjour_timeout_sec))
        if not force and (now_mono - self._last_bonjour_attempt_mono) < min_interval:
            return False
        self._last_bonjour_attempt_mono = now_mono

        cfg_url = self._config.coordinator_url
        cur_url = getattr(self._client, "base_url", None)
        is_explicit_bonjour = _is_bonjour_url(cfg_url)

        if is_explicit_bonjour:
            pinned_node_id = _extract_bonjour_node_id(cfg_url) or self._known_coordinator_node_id
        elif (
            self._config.bonjour_fallback
            and sys.platform == "darwin"
            and _is_remote_lan_url(cur_url or cfg_url)
        ):
            pinned_node_id = self._known_coordinator_node_id
            if not pinned_node_id:
                # Fail closed on static URLs unless coordinator node_id was verified & pinned.
                return False
        else:
            return False

        try:
            from .discovery import discover_coordinators

            found = discover_coordinators(
                timeout_sec=self._config.bonjour_timeout_sec,
                node_id=pinned_node_id,
            )
        except Exception:
            logger.debug(
                "WorkerAgent(%s) Bonjour re-discovery (%s) failed",
                self._node_id,
                reason,
                exc_info=True,
            )
            return False

        # Fail closed unless exactly 1 matching coordinator responded (reject 0 or ambiguous/spoofed >=2).
        if len(found) != 1:
            if len(found) > 1:
                logger.warning(
                    "WorkerAgent(%s) Bonjour re-discovery (%s) rejected %d ambiguous responder(s) for node_id=%r",
                    self._node_id,
                    reason,
                    len(found),
                    pinned_node_id,
                )
            return False

        candidate = found[0]
        if pinned_node_id is not None and candidate.node_id != pinned_node_id:
            return False

        new_url = candidate.url
        if not new_url:
            return False

        # Refuse https:// -> http:// scheme downgrade (fail closed even on custom/mock clients).
        from urllib.parse import urlsplit

        for ref_url in (cur_url, cfg_url):
            if isinstance(ref_url, str) and ref_url.strip().lower().startswith("https://"):
                if urlsplit(new_url).scheme.lower() != "https":
                    logger.warning(
                        "WorkerAgent(%s) Bonjour re-discovery (%s) refused scheme downgrade %s -> %s",
                        self._node_id,
                        reason,
                        ref_url,
                        new_url,
                    )
                    return False

        old_url = str(cur_url or "")
        try:
            bound_url = str(set_url_fn(new_url) or new_url)
        except Exception:
            return False

        if self._known_coordinator_node_id is None and candidate.node_id:
            self._known_coordinator_node_id = candidate.node_id

        if bound_url != old_url:
            msg = (
                f"[fast-worker] node {self._node_id}: Bonjour re-bound coordinator "
                f"{old_url or '(unset)'} -> {bound_url} ({reason})\n"
            )
            logger.warning(msg.strip())
            try:
                sys.stderr.write(msg)
                sys.stderr.flush()
            except OSError:
                pass
        return True

    # -----------------------------------------------------------------------
    # Registration & Burden Assessment
    # -----------------------------------------------------------------------

    def _register_once(self, *, telemetry: NodeTelemetry | None = None) -> NodeRecord:
        if telemetry is None:
            _, telemetry = self._sample_and_assess_burden(force_quiescence_scan=True)
        with self._state_lock:
            cfg = self._node_config
        rec = self._client.register_node(
            self._node_id,
            self._caps,
            config=cfg,
            telemetry=telemetry,
        )
        self._apply_node_record(rec)
        return rec

    def _register_with_backoff(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            try:
                self._register_once()
                return
            except (AuthError, ValidationError):
                raise
            except Exception as exc:
                if self._stop_event.is_set() or self._drain_event.is_set():
                    return
                if _is_transport_error(exc):
                    self._try_bonjour_rebind(reason="register_retry")
                logger.warning(
                    "WorkerAgent(%s) register failed (%s); retrying in %.2fs",
                    self._node_id,
                    exc,
                    backoff,
                )
                self._stop_event.wait(timeout=backoff)
                backoff = min(5.0, backoff * 2.0)

    def _apply_node_record(self, rec: NodeRecord) -> None:
        anchor_ts: float | None = None
        for raw_ts in (rec.last_heartbeat_at, rec.reserved_strict_since):
            if raw_ts is not None and not isinstance(raw_ts, bool):
                try:
                    parsed_ts = float(raw_ts)
                except (TypeError, ValueError):
                    parsed_ts = math.nan
                if math.isfinite(parsed_ts) and parsed_ts > 0.0:
                    anchor_ts = parsed_ts
                    break
        anchor_mono = time.monotonic()
        with self._state_lock:
            if anchor_ts is not None:
                self._coordinator_clock_anchor = (anchor_ts, anchor_mono)
            prev_drain = self._draining
            prev_eff_drain = self._draining or self._update_draining
            prev_coord_res = self._coordinator_reserved_strict_job_id
            self._node_config = rec.config
            self._draining = self._shutdown_requested or bool(rec.config.drain)
            eff_drain = self._draining or self._update_draining
            self._coordinator_reserved_strict_job_id = rec.reserved_strict_job_id
            if (
                self._reserving_strict_job_id is not None
                and rec.reserved_strict_job_id == self._reserving_strict_job_id
            ):
                self._reservation_confirmed_by_coordinator = True
            if (
                prev_drain != self._draining
                or prev_eff_drain != eff_drain
                or prev_coord_res != rec.reserved_strict_job_id
            ):
                self._state_cv.notify_all()

        if self._resident and (eff_drain or rec.reserved_strict_job_id):
            self._resident.retire()
        if eff_drain and not prev_eff_drain:
            self._resume_preempt_paused_jobs(clear_preempt=True)

    def _build_thresholds(self, *, min_free_mem_gb: float | None = None) -> BurdenThresholds:
        with self._state_lock:
            cfg = self._node_config
        if min_free_mem_gb is None:
            if self._hw.mem_gb > 0.0:
                floor = min(2.0, max(0.0, self._hw.mem_gb * (1.0 - cfg.max_uma_fraction)))
            else:
                floor = 2.0
        else:
            floor = max(0.0, float(min_free_mem_gb))
        return BurdenThresholds(
            max_uma_fraction=cfg.max_uma_fraction,
            min_free_mem_gb=floor,
            min_free_swap_mb=cfg.min_free_swap_mb,
            swap_delta_halt_mib=cfg.swap_delta_halt_mib,
            resident_max_swap_delta_mib=self._config.resident_max_swap_delta_mib,
            thermal_backpressure_level=cfg.thermal_backpressure_level,
            cltm_clamp_threshold=cfg.cltm_clamp_threshold,
            window_server_block_cpu_pct=cfg.window_server_block_cpu_pct,
            browser_block_cpu_pct=cfg.browser_block_cpu_pct,
            ide_helper_block_cpu_pct=cfg.ide_helper_block_cpu_pct,
        )

    def _resident_swap_delta_ok(self, swap_delta_mib: float | None) -> bool:
        """True when 10s swap delta stays within the resident jitter tolerance."""
        return float(swap_delta_mib or 0.0) <= float(self._config.resident_max_swap_delta_mib)

    def _resolved_mlx_cache_limit_bytes(self) -> int | None:
        if self._config.mlx_cache_limit_bytes is not None:
            return int(self._config.mlx_cache_limit_bytes)
        return _parse_strict_positive_int_env(os.environ.get(MLX_CACHE_LIMIT_BYTES_ENV))

    def refresh_cached_weights(
        self,
        *,
        force: bool = False,
        telemetry: NodeTelemetry | None = None,
        now_mono: float | None = None,
    ) -> bool:
        """Re-scan cached model weights when TTL expires or root directory mtime changes.

        Re-registers updated capabilities with the coordinator (passing ``config=None``
        and ``telemetry=None`` so live coordinator node config and telemetry transitions
        are never overwritten) only when ``has_weights`` actually changed or a prior push
        failed. Serialized via ``_weights_refresh_lock`` with exponential backoff on push
        failure. Returns ``True`` iff ``has_weights`` changed during this call.
        """
        del telemetry
        if not self._config.auto_scan_weights:
            return False
        with self._weights_refresh_lock:
            interval = float(self._config.weights_refresh_interval_sec)
            cur_mono = time.monotonic() if now_mono is None else float(now_mono)
            if not force and interval <= 0.0:
                return False
            cur_sig = _weights_roots_mtime_sig(
                self._config.weights_dirs,
                hf_home=self._config.hf_home,
            )
            with self._state_lock:
                elapsed = cur_mono - self._last_weights_refresh_mono
                sig_changed = cur_sig != self._last_weights_mtime_sig
                dirty = self._weights_registration_dirty
                backoff_until = self._weights_push_backoff_until
            needs_scan = force or elapsed >= interval or sig_changed
            if not needs_scan and not dirty:
                return False
            if not needs_scan and dirty and not force and cur_mono < backoff_until:
                return False

            changed = False
            if needs_scan:
                new_weights = list(
                    discover_cached_weights(
                        self._config.weights_dirs,
                        hf_home=self._config.hf_home,
                        explicit=(*self._config.has_weights, *self._hw.has_weights),
                    )
                )
                with self._state_lock:
                    changed = new_weights != list(self._caps.has_weights)
                    if changed:
                        self._caps = dataclasses.replace(self._caps, has_weights=new_weights)
                        self._weights_registration_dirty = True
                        self._weights_push_backoff_until = 0.0
                    self._last_weights_refresh_mono = cur_mono
                    self._last_weights_mtime_sig = cur_sig

            with self._state_lock:
                should_push = (
                    self._weights_registration_dirty
                    and (force or cur_mono >= self._weights_push_backoff_until)
                    and not self._shutdown_requested
                    and not self._stop_event.is_set()
                )

            if should_push:
                try:
                    with self._heartbeat_send_lock:
                        with self._state_lock:
                            if self._shutdown_requested or self._stop_event.is_set():
                                return changed
                            updated_caps = self._caps
                        self._client.register_node(
                            self._node_id,
                            updated_caps,
                            config=None,
                            telemetry=None,
                        )
                    with self._state_lock:
                        if list(self._caps.has_weights) == list(updated_caps.has_weights):
                            self._weights_registration_dirty = False
                        self._weights_push_failures = 0
                        self._weights_push_backoff_until = 0.0
                except Exception:
                    with self._state_lock:
                        self._weights_push_failures += 1
                        delay = min(300.0, 2.0 * (2 ** min(self._weights_push_failures - 1, 7)))
                        self._weights_push_backoff_until = cur_mono + delay
                    logger.debug(
                        "WorkerAgent(%s) failed to push refreshed cached weights",
                        self._node_id,
                        exc_info=True,
                    )
            return changed

    def _is_active_workdir_name_locked(self, name: str) -> bool:
        if name in self._active_jobs:
            return True
        if "_" in name:
            prefix, tok = name.rsplit("_", 1)
            if tok.isdigit() and prefix in self._active_jobs:
                return True
        for entry in self._active_jobs.values():
            if entry.workdir_name == name:
                return True
        return False

    def gc_orphaned_workdirs(
        self,
        *,
        grace_sec: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Prune stale orphaned entries under ``state_dir/work/`` without touching active jobs.

        Scans ``work/`` before snapshotting ``_active_jobs``, never follows symlinks,
        verifies containment inside canonical ``work/``, and skips any entry whose most
        recent ``lstat`` mtime is younger than ``grace_sec`` (protecting in-flight
        materialization and recently retained ``artifact_sync_mode='rsync'`` workdirs).
        """
        eff_grace = (
            float(self._config.work_gc_grace_sec)
            if grace_sec is None
            else max(0.0, float(grace_sec))
        )
        ts = float(now if now is not None else time.time())
        removed: list[str] = []
        skipped_active: list[str] = []
        skipped_fresh: list[str] = []
        freed_bytes = 0

        if self._work_root.is_symlink() or not self._work_root.is_dir():
            return {
                "removed": removed,
                "skipped_active": skipped_active,
                "skipped_fresh": skipped_fresh,
                "freed_bytes": freed_bytes,
            }
        root_real = Path(os.path.realpath(self._work_root))
        try:
            entries = sorted(self._work_root.iterdir(), key=lambda p: p.name)
        except OSError:
            return {
                "removed": removed,
                "skipped_active": skipped_active,
                "skipped_fresh": skipped_fresh,
                "freed_bytes": freed_bytes,
            }

        with self._state_lock:
            active_names_snap = {
                e.workdir_name for e in self._active_jobs.values() if e.workdir_name
            }
            active_jids_snap = set(self._active_jobs.keys())

        def _snap_is_active(name: str) -> bool:
            if name in active_names_snap or name in active_jids_snap:
                return True
            if "_" in name:
                prefix, tok = name.rsplit("_", 1)
                if tok.isdigit() and prefix in active_jids_snap:
                    return True
            return False

        for item in entries:
            name = item.name
            if _snap_is_active(name):
                skipped_active.append(name)
                continue
            try:
                lst = os.lstat(item)
            except OSError:
                continue
            if stat.S_ISLNK(lst.st_mode):
                if (ts - lst.st_mtime) < eff_grace:
                    skipped_fresh.append(name)
                    continue
                with self._state_lock:
                    if self._is_active_workdir_name_locked(name):
                        skipped_active.append(name)
                        continue
                try:
                    item.unlink(missing_ok=True)
                    removed.append(name)
                except OSError:
                    continue
                continue
            if stat.S_ISDIR(lst.st_mode):
                max_mtime = lst.st_mtime
                dir_bytes = 0
                def _raise_walk_err(err: OSError) -> None:
                    raise err

                try:
                    for dirpath, dirnames, filenames in os.walk(
                        item, followlinks=False, onerror=_raise_walk_err
                    ):
                        dp = Path(dirpath)
                        try:
                            dst = os.lstat(dp)
                            if dst.st_mtime > max_mtime:
                                max_mtime = dst.st_mtime
                        except OSError:
                            pass
                        for child_name in (*dirnames, *filenames):
                            try:
                                cst = os.lstat(dp / child_name)
                                if cst.st_mtime > max_mtime:
                                    max_mtime = cst.st_mtime
                                if stat.S_ISREG(cst.st_mode):
                                    dir_bytes += cst.st_size
                            except OSError:
                                pass
                except OSError:
                    continue
                if (ts - max_mtime) < eff_grace:
                    skipped_fresh.append(name)
                    continue
                if item.is_symlink() or Path(os.path.realpath(item)).parent != root_real:
                    continue
                with self._state_lock:
                    if self._is_active_workdir_name_locked(name):
                        skipped_active.append(name)
                        continue
                try:
                    shutil.rmtree(item)
                    removed.append(name)
                    freed_bytes += dir_bytes
                except OSError:
                    continue
                continue
            if (ts - lst.st_mtime) < eff_grace:
                skipped_fresh.append(name)
                continue
            with self._state_lock:
                if self._is_active_workdir_name_locked(name):
                    skipped_active.append(name)
                    continue
            try:
                item.unlink(missing_ok=True)
                removed.append(name)
                if stat.S_ISREG(lst.st_mode):
                    freed_bytes += lst.st_size
            except OSError:
                continue

        return {
            "removed": removed,
            "skipped_active": skipped_active,
            "skipped_fresh": skipped_fresh,
            "freed_bytes": freed_bytes,
        }

    def _collect_live_managed_ids(self) -> tuple[set[int], set[int]]:
        """Return sanitized live managed ``(pids, pgids)`` across all active jobs, preflights, launches, and resident."""
        self_pid = os.getpid()
        try:
            self_pgid = os.getpgrp()
        except OSError:
            self_pgid = 0

        managed_pids: set[int] = set()
        managed_pgids: set[int] = set()

        def _add_pid(raw: Any) -> None:
            if raw is None or isinstance(raw, bool):
                return
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return
            if val > 1 and val != self_pid:
                managed_pids.add(val)

        def _add_pgid(raw: Any) -> None:
            if raw is None or isinstance(raw, bool):
                return
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return
            if val > 1 and val != self_pgid:
                managed_pgids.add(val)

        with self._state_lock:
            snap_handles = [
                (e.handle, e.preflight_pid, e.preflight_pgid)
                for e in self._active_jobs.values()
            ]

        if self._resident:
            try:
                res_pid, _ = self._resident.snapshot()
            except Exception:
                res_pid = None
            _add_pid(res_pid)
            _add_pgid(res_pid)

        snap_launch_fn = getattr(self._executor, "snapshot_launching_ids", None)
        if callable(snap_launch_fn):
            try:
                launch_pids, launch_pgids = snap_launch_fn()
                for lp in launch_pids:
                    _add_pid(lp)
                for lg in launch_pgids:
                    _add_pgid(lg)
            except Exception:
                pass

        for handle, pf_pid, pf_pgid in snap_handles:
            _add_pid(pf_pid)
            _add_pgid(pf_pgid)
            if handle is not None and getattr(handle, "is_running", False):
                _add_pid(getattr(handle, "pid", None))
                _add_pgid(getattr(handle, "pgid", None))
                snap_detached_fn = getattr(handle, "snapshot_detached_ids", None)
                if callable(snap_detached_fn):
                    try:
                        det_pids, det_pgids = snap_detached_fn()
                        for dp in det_pids:
                            _add_pid(dp)
                        for dg in det_pgids:
                            _add_pgid(dg)
                    except Exception:
                        pass

        return managed_pids, managed_pgids

    def _snapshot_managed_state(
        self,
        *,
        exclude_job_id: str | None = None,
        exclude_paused_from_counts: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            all_entry_snaps = [
                (
                    jid,
                    e,
                    e.handle,
                    e.uses_legacy_lock,
                    e.acquiring_legacy_lock,
                    e.preflight_pid,
                    e.preflight_pgid,
                )
                for jid, e in self._active_jobs.items()
            ]
            resuming_ids = set(self._gpu_resuming_job_ids)
            lock_path = self._node_config.legacy_gpu_lock_path
            draining = (
                self._draining
                or self._update_draining
                or self._shutdown_requested
                or self._drain_event.is_set()
            )
            reserving_strict = self._reserving_strict_job_id is not None
            flock_cooldown = time.monotonic() < self._external_flock_until

        self_pid = os.getpid()
        try:
            self_pgid = os.getpgrp()
        except OSError:
            self_pgid = 0

        managed_pgids: set[int] = set()
        managed_pids: set[int] = set()

        def _add_pid(raw: Any) -> None:
            if raw is None or isinstance(raw, bool):
                return
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return
            if val > 1 and val != self_pid:
                managed_pids.add(val)

        def _add_pgid(raw: Any) -> None:
            if raw is None or isinstance(raw, bool):
                return
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return
            if val > 1 and val != self_pgid:
                managed_pgids.add(val)

        self_holds_lock = False
        active_gpu = 0
        active_cpu = 0
        active_ane = 0
        active_mem = 0
        active_mem_gb = 0.0
        active_cpu_cores = 0
        counted_jobs = 0

        resident_mem_gb = 0.0
        resident_footprint_gb: float | None = None
        if self._resident:
            pid, resident_mem_gb = self._resident.snapshot()
            if pid:
                _add_pid(pid)
                _add_pgid(pid)
                self_holds_lock = True
            snap_fp_fn = getattr(self._resident, "snapshot_footprint_gb", None)
            if callable(snap_fp_fn):
                resident_footprint_gb = snap_fp_fn()

        snap_launch_fn = getattr(self._executor, "snapshot_launching_ids", None)
        if callable(snap_launch_fn):
            try:
                launch_pids, launch_pgids = snap_launch_fn()
                for lp in launch_pids:
                    _add_pid(lp)
                for lg in launch_pgids:
                    _add_pgid(lg)
            except Exception:
                pass

        for (
            jid,
            entry,
            handle,
            uses_legacy_lock,
            acquiring_legacy_lock,
            pf_pid,
            pf_pgid,
        ) in all_entry_snaps:
            # Always keep every live managed job (including exclude_job_id) in
            # managed_pids / managed_pgids so managed processes are never misclassified
            # as external_contenders even when exclude_job_id omits them from slot counts.
            _add_pid(pf_pid)
            _add_pgid(pf_pgid)
            handle_running = handle is not None and bool(getattr(handle, "is_running", False))
            if handle_running:
                _add_pid(getattr(handle, "pid", None))
                _add_pgid(getattr(handle, "pgid", None))
                snap_detached_fn = getattr(handle, "snapshot_detached_ids", None)
                if callable(snap_detached_fn):
                    try:
                        det_pids, det_pgids = snap_detached_fn()
                        for dp in det_pids:
                            _add_pid(dp)
                        for dg in det_pgids:
                            _add_pgid(dg)
                    except Exception:
                        pass
            if jid == exclude_job_id:
                continue

            is_resuming_gpu = entry.job.job_id in resuming_ids
            is_paused_gpu = bool(
                not is_resuming_gpu
                and entry.job.workload_class in GPU_WORKLOAD_CLASSES
                and entry.job.gpu_pausable
                and handle is not None
                and bool(getattr(handle, "is_paused", False))
            )
            is_paused_cpu_or_mem = bool(
                (
                    entry.job.workload_class in CPU_WORKLOAD_CLASSES
                    or entry.job.workload_class in MEM_WORKLOAD_CLASSES
                )
                and entry.job.pausable
                and handle is not None
                and bool(getattr(handle, "is_paused", False))
            )
            if uses_legacy_lock and (acquiring_legacy_lock or is_resuming_gpu):
                self_holds_lock = True
            if handle_running and uses_legacy_lock and not is_paused_gpu:
                self_holds_lock = True
            if (
                (exclude_paused_from_counts and handle is not None and bool(getattr(handle, "is_paused", False)) and not is_resuming_gpu)
                or is_paused_gpu
                or is_paused_cpu_or_mem
            ):
                if is_paused_gpu and not exclude_paused_from_counts:
                    raw_paused_mib = float(getattr(handle, "paused_gpu_uma_mib", 0.0) or 0.0)
                    # FW-10: fall back conservatively to declared job.mem_gb when residual is unknown/0.
                    active_mem_gb += (
                        (raw_paused_mib / 1024.0)
                        if (math.isfinite(raw_paused_mib) and raw_paused_mib > 0.0)
                        else max(0.0, float(entry.job.mem_gb or 0.0))
                    )
                elif is_paused_cpu_or_mem and not exclude_paused_from_counts:
                    # SIGSTOP stops CPU/DRAM traffic without freeing resident RAM.
                    active_mem_gb += max(0.0, float(entry.job.mem_gb or 0.0))
                continue
            counted_jobs += 1
            active_mem_gb += float(entry.job.mem_gb)
            active_cpu_cores += int(entry.job.cpu_cores)
            wc = entry.job.workload_class
            if wc in GPU_WORKLOAD_CLASSES:
                active_gpu += 1
            elif wc in ANE_WORKLOAD_CLASSES:
                active_ane += 1
            elif wc in CPU_WORKLOAD_CLASSES:
                active_cpu += 1
            elif wc in MEM_WORKLOAD_CLASSES:
                active_mem += 1

        return {
            "managed_pgids": managed_pgids,
            "managed_pids": managed_pids,
            "self_holds_lock": self_holds_lock,
            "lock_path": lock_path,
            "draining": draining,
            "reserving_strict": reserving_strict,
            "flock_cooldown": flock_cooldown,
            "active_jobs": counted_jobs,
            "active_gpu": active_gpu,
            "active_cpu": active_cpu,
            "active_ane": active_ane,
            "active_mem": active_mem,
            "active_mem_gb": round(active_mem_gb, 3),
            "resident_mem_gb": resident_mem_gb,
            "resident_footprint_gb": resident_footprint_gb,
            "active_cpu_cores": active_cpu_cores,
        }

    def _probe_external_flock(
        self,
        *,
        lock_path: str | None,
        self_holds_lock: bool,
        flock_cooldown: bool,
    ) -> bool:
        if self_holds_lock:
            return False
        if flock_cooldown:
            return True
        if not lock_path:
            return False
        try:
            return bool(is_lock_busy(lock_path))
        except OSError:
            return False

    @staticmethod
    def _apply_confirmed_agx_util(
        sample: HostBurdenSample,
        q_report: QuiescenceReport | None,
    ) -> HostBurdenSample:
        if (
            q_report is not None
            and getattr(q_report, "agx_spike_unconfirmed", False)
            and q_report.agx_util_pct is not None
        ):
            return dataclasses.replace(sample, agx_device_util_pct=q_report.agx_util_pct)
        return sample

    def _run_quiescence_scan(
        self,
        *,
        sample: HostBurdenSample,
        managed_pgids: set[int],
        managed_pids: set[int],
        active_gpu_jobs: int,
        lock_path: str | None,
        self_holds_lock: bool,
        external_flock: bool,
        abort_event: threading.Event | None = None,
        agx_external_util_threshold_pct: float | None = None,
    ) -> QuiescenceReport:
        with self._state_lock:
            ws_block_cpu = float(self._node_config.window_server_block_cpu_pct)
            browser_block_cpu = float(self._node_config.browser_block_cpu_pct)
            ide_helper_block_cpu = float(self._node_config.ide_helper_block_cpu_pct)

        def _interruptible_sleep(sec: float) -> bool:
            dur = max(0.0, float(sec))
            if dur <= 0.0:
                return bool(
                    self._stop_event.is_set()
                    or (abort_event is not None and abort_event.is_set())
                )
            if abort_event is None:
                return bool(self._stop_event.wait(timeout=dur))
            deadline = time.monotonic() + dur
            while True:
                if self._stop_event.is_set() or abort_event.is_set():
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                if abort_event.wait(timeout=min(0.05, rem)):
                    return True

        self_pid = os.getpid()
        try:
            self_pgid = os.getpgrp()
        except OSError:
            self_pgid = 0
        live_pids, live_pgids = self._collect_live_managed_ids()
        eff_managed_pids = {
            int(p)
            for p in managed_pids
            if not isinstance(p, bool) and int(p) > 1 and int(p) != self_pid
        } | live_pids
        eff_managed_pgids = {
            int(g)
            for g in managed_pgids
            if not isinstance(g, bool) and int(g) > 1 and int(g) != self_pgid
        } | live_pgids

        scan_kwargs: dict[str, Any] = {
            "probe": self._probe,
            "managed_pgids": eff_managed_pgids,
            "managed_pids": eff_managed_pids,
            "managed_ids_refresh": self._collect_live_managed_ids,
            "agx_device_util_pct": sample.agx_device_util_pct,
            "active_gpu_jobs": active_gpu_jobs,
            "sleep_fn": _interruptible_sleep,
            "window_server_block_cpu_pct": ws_block_cpu,
            "browser_block_cpu_pct": browser_block_cpu,
            "ide_helper_block_cpu_pct": ide_helper_block_cpu,
            "legacy_lock_path": lock_path,
            "legacy_lock_held_by_self": self_holds_lock,
            "external_flock_held": external_flock,
        }
        if agx_external_util_threshold_pct is not None:
            scan_kwargs["agx_external_util_threshold_pct"] = float(agx_external_util_threshold_pct)

        checker = self._quiescence_checker
        if checker is None:
            return scan_quiescence(**scan_kwargs)

        fn = (
            checker
            if callable(checker)
            else getattr(checker, "scan", None) or getattr(checker, "check", None)
        )
        if not callable(fn):
            return scan_quiescence(**scan_kwargs)

        all_kwargs = {**scan_kwargs, "sample": sample}
        try:
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if has_var_kw:
                result = fn(**all_kwargs)
            else:
                accepted = {k: v for k, v in all_kwargs.items() if k in sig.parameters}
                result = fn(**accepted)
        except (TypeError, ValueError):
            result = fn()

        if isinstance(result, QuiescenceReport):
            return result
        is_q = bool(result)
        return QuiescenceReport(
            quiescent=is_q and not external_flock,
            contender_count=0 if is_q else 1,
            categories=[] if is_q else ["external_contender"],
            contenders=[],
            agx_util_pct=sample.agx_device_util_pct,
            external_flock_held=external_flock,
            reason="quiescent" if (is_q and not external_flock) else "external_contention",
        )

    def _probe_flock_holder_value(
        self,
        lock_path_str: str,
        *,
        timeout_sec: float | None = None,
    ) -> str | None:
        inspect_fn = getattr(legacy_lock, "inspect_external_flock_holder", None)
        if not callable(inspect_fn):
            return None
        try:
            if timeout_sec is not None:
                try:
                    raw_holder = inspect_fn(lock_path_str, timeout_sec=timeout_sec)
                except TypeError:
                    raw_holder = inspect_fn(lock_path_str)
            else:
                raw_holder = inspect_fn(lock_path_str)
            if isinstance(raw_holder, str) and raw_holder.strip():
                return raw_holder.strip()
        except Exception:
            return None
        return None

    def _probe_flock_holder_info(
        self,
        lock_path_str: str,
        *,
        timeout_sec: float | None = None,
    ) -> legacy_lock.ExternalFlockHolderInfo | None:
        details_fn = getattr(legacy_lock, "inspect_external_flock_holder_details", None)
        if callable(details_fn):
            try:
                if timeout_sec is not None:
                    try:
                        info = details_fn(lock_path_str, timeout_sec=timeout_sec)
                    except TypeError:
                        info = details_fn(lock_path_str)
                else:
                    info = details_fn(lock_path_str)
                if isinstance(info, legacy_lock.ExternalFlockHolderInfo) and info.summary.strip():
                    return info
            except Exception:
                pass
        raw = self._probe_flock_holder_value(lock_path_str, timeout_sec=timeout_sec)
        if not raw:
            return None
        pid, cmd = legacy_lock.extract_primary_holder_pid_cmd(raw)
        return legacy_lock.ExternalFlockHolderInfo(summary=raw, pid=pid, cmd=cmd)

    @staticmethod
    def _walk_pid_ancestors(
        pid: int,
        *,
        self_pid: int,
        ppid_cache: dict[int, tuple[int | None, int | None]],
        allow_subprocess_walk: bool,
        target_pids: set[int] | None = None,
        target_pgids: set[int] | None = None,
        max_hops: int = _MAX_FLOCK_ANCESTOR_HOPS,
    ) -> tuple[tuple[int, int | None], ...]:
        """Return bounded, cycle-safe ancestor ``(pid, pgid)`` hops for ``pid``."""
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
            return ()
        is_linux_proc = sys.platform.startswith("linux") and os.path.isdir("/proc")
        is_mocked_reader = (
            legacy_lock.read_process_ppid_pgid
            is not legacy_lock._ORIG_READ_PROCESS_PPID_PGID
        )
        if not allow_subprocess_walk and not is_linux_proc and not is_mocked_reader:
            return ()
        if not is_linux_proc and not is_mocked_reader and sys.platform == "darwin":
            try:
                os.getpgid(pid)
            except ProcessLookupError:
                return ()
            except OSError:
                pass
        chain: list[tuple[int, int | None]] = []
        visited: set[int] = set()
        cur = pid
        for _ in range(max_hops):
            if cur <= 1 or cur == self_pid or cur in visited:
                break
            visited.add(cur)
            if cur in ppid_cache:
                ppid, cur_pgid = ppid_cache[cur]
            else:
                ppid, cur_pgid = legacy_lock.read_process_ppid_pgid(cur)
                ppid_cache[cur] = (ppid, cur_pgid)
            if cur_pgid is None:
                try:
                    cur_pgid = os.getpgid(cur)
                except OSError:
                    cur_pgid = None
            norm_pgid = cur_pgid if (cur_pgid is not None and cur_pgid > 1) else None
            chain.append((cur, norm_pgid))
            if (target_pids and cur in target_pids) or (
                target_pgids and norm_pgid is not None and norm_pgid in target_pgids
            ):
                break
            if ppid is None or ppid <= 1 or ppid == self_pid or ppid in visited:
                break
            if target_pids and ppid in target_pids:
                chain.append((ppid, None))
                break
            cur = ppid
        return tuple(chain)

    def _snapshot_live_managed_pid_maps(
        self,
        *,
        exclude_job_id: str | None = None,
    ) -> tuple[
        dict[int, tuple[_ActiveJob, bool]],
        dict[int, tuple[_ActiveJob, bool]],
        int,
        int,
    ]:
        """Build ``(pid_to_entry, pgid_to_entry, self_pid, self_pgid)`` for live managed jobs."""
        self_pid = os.getpid()
        try:
            self_pgid = os.getpgrp()
        except OSError:
            self_pgid = 0
        with self._state_lock:
            live_entries = [
                (entry, entry.handle)
                for jid, entry in self._active_jobs.items()
                if jid != exclude_job_id
                and entry.phase != "finishing"
                and entry.handle is not None
                and entry.handle.is_running
            ]
        pid_to_entry: dict[int, tuple[_ActiveJob, bool]] = {}
        pgid_to_entry: dict[int, tuple[_ActiveJob, bool]] = {}
        for entry, handle in live_entries:
            is_paused = bool(getattr(handle, "is_paused", False))
            raw_pid = getattr(handle, "pid", None)
            if (
                isinstance(raw_pid, int)
                and not isinstance(raw_pid, bool)
                and raw_pid > 1
                and raw_pid != self_pid
            ):
                pid_to_entry[raw_pid] = (entry, is_paused)
            raw_pgid = getattr(handle, "pgid", None)
            if (
                isinstance(raw_pgid, int)
                and not isinstance(raw_pgid, bool)
                and raw_pgid > 1
                and raw_pgid != self_pgid
            ):
                pgid_to_entry[raw_pgid] = (entry, is_paused)
            snap_detached_fn = getattr(handle, "snapshot_detached_ids", None)
            if callable(snap_detached_fn):
                try:
                    det_pids, det_pgids = snap_detached_fn()
                    for dp in det_pids:
                        if (
                            isinstance(dp, int)
                            and not isinstance(dp, bool)
                            and dp > 1
                            and dp != self_pid
                        ):
                            pid_to_entry.setdefault(dp, (entry, is_paused))
                    for dg in det_pgids:
                        if (
                            isinstance(dg, int)
                            and not isinstance(dg, bool)
                            and dg > 1
                            and dg != self_pgid
                        ):
                            pgid_to_entry.setdefault(dg, (entry, is_paused))
                except Exception:
                    pass
        return pid_to_entry, pgid_to_entry, self_pid, self_pgid

    def _collect_flock_holder_ancestors(
        self,
        info: legacy_lock.ExternalFlockHolderInfo | None,
        *,
        exclude_job_id: str | None = None,
    ) -> dict[int, tuple[tuple[int, int | None], ...]]:
        """Pre-resolve ancestor chains for holder PIDs when live managed jobs exist."""
        if info is None or not info.holder_pids:
            return {}
        pid_to_entry, pgid_to_entry, self_pid, self_pgid = (
            self._snapshot_live_managed_pid_maps(exclude_job_id=exclude_job_id)
        )
        if not pid_to_entry and not pgid_to_entry:
            return {}
        target_pids = set(pid_to_entry.keys())
        target_pgids = set(pgid_to_entry.keys())
        ppid_cache: dict[int, tuple[int | None, int | None]] = {}
        ancestors: dict[int, tuple[tuple[int, int | None], ...]] = {}
        for h_pid in info.holder_pids:
            if h_pid in pid_to_entry:
                continue
            try:
                h_pgid = os.getpgid(h_pid)
            except OSError:
                h_pgid = 0
            if h_pgid > 1 and h_pgid != self_pgid and h_pgid in pgid_to_entry:
                continue
            ancestors[h_pid] = self._walk_pid_ancestors(
                h_pid,
                self_pid=self_pid,
                ppid_cache=ppid_cache,
                allow_subprocess_walk=True,
                target_pids=target_pids,
                target_pgids=target_pgids,
            )
        return ancestors

    def _classify_flock_holder_info(
        self,
        info: legacy_lock.ExternalFlockHolderInfo | None,
        *,
        allow_subprocess_walk: bool = True,
        cached_ancestors: Mapping[int, tuple[tuple[int, int | None], ...]] | None = None,
        exclude_job_id: str | None = None,
    ) -> _FlockHolderClassification:
        """Classify legacy flock holder PID(s) against live running and paused managed jobs (fs-pgqh)."""
        if info is None:
            return _FlockHolderClassification(info=None)
        holder_pids = info.holder_pids
        if not holder_pids:
            return _FlockHolderClassification(info=info)

        pid_to_entry, pgid_to_entry, self_pid, self_pgid = (
            self._snapshot_live_managed_pid_maps(exclude_job_id=exclude_job_id)
        )
        if not pid_to_entry and not pgid_to_entry:
            return _FlockHolderClassification(info=info, unmatched_pids=holder_pids)

        target_pids = set(pid_to_entry.keys())
        target_pgids = set(pgid_to_entry.keys())
        ppid_cache: dict[int, tuple[int | None, int | None]] = {}
        paused_by_id: dict[str, _ActiveJob] = {}
        running_by_id: dict[str, _ActiveJob] = {}
        unmatched: list[int] = []

        for h_pid in holder_pids:
            matched: tuple[_ActiveJob, bool] | None = pid_to_entry.get(h_pid)
            if matched is None:
                try:
                    h_pgid = os.getpgid(h_pid)
                except OSError:
                    h_pgid = 0
                if h_pgid > 1 and h_pgid != self_pgid:
                    matched = pgid_to_entry.get(h_pgid)
            if matched is None:
                chain: tuple[tuple[int, int | None], ...] | None = (
                    cached_ancestors.get(h_pid)
                    if cached_ancestors is not None
                    else None
                )
                if chain is None:
                    chain = self._walk_pid_ancestors(
                        h_pid,
                        self_pid=self_pid,
                        ppid_cache=ppid_cache,
                        allow_subprocess_walk=allow_subprocess_walk,
                        target_pids=target_pids,
                        target_pgids=target_pgids,
                    )
                for anc_pid, anc_pgid in chain:
                    if anc_pid in pid_to_entry:
                        matched = pid_to_entry[anc_pid]
                        break
                    if (
                        anc_pgid is not None
                        and anc_pgid > 1
                        and anc_pgid != self_pgid
                        and anc_pgid in pgid_to_entry
                    ):
                        matched = pgid_to_entry[anc_pgid]
                        break
            if matched is None:
                unmatched.append(h_pid)
            else:
                entry, is_paused = matched
                if is_paused:
                    paused_by_id.setdefault(entry.job.job_id, entry)
                else:
                    running_by_id.setdefault(entry.job.job_id, entry)

        paused_entries = tuple(paused_by_id.values())
        running_entries = tuple(running_by_id.values())
        unmatched_pids = tuple(unmatched)

        new_ownership = info.ownership
        if not unmatched_pids:
            if paused_entries:
                new_ownership = "managed_paused"
            elif running_entries:
                new_ownership = "managed_running"
        elif paused_entries or running_entries:
            if info.pid in unmatched_pids:
                ext_own = info.ownership
            elif allow_subprocess_walk or (
                sys.platform.startswith("linux") and os.path.isdir("/proc")
            ):
                ext_own = legacy_lock.inspect_process_lock_ownership(
                    unmatched_pids[0], timeout_sec=0.5
                )
                if ext_own == "unknown" and info.ownership in (
                    "external",
                    "orphaned fast-worker child",
                ):
                    ext_own = info.ownership
            else:
                ext_own = info.ownership
            if ext_own in ("external", "orphaned fast-worker child"):
                new_ownership = ext_own
            elif paused_entries:
                new_ownership = "managed_paused"
            elif running_entries:
                new_ownership = "managed_running"

        updated_info = (
            dataclasses.replace(info, ownership=new_ownership)
            if new_ownership != info.ownership
            else info
        )
        return _FlockHolderClassification(
            info=updated_info,
            paused_entries=paused_entries,
            running_entries=running_entries,
            unmatched_pids=unmatched_pids,
        )

    def _invalidate_flock_holder_cache_locked(self) -> None:
        """Clear cached flock holder state and advance epoch so in-flight older probes cannot resurrect it."""
        self._cached_flock_holder = None
        self._cached_flock_holder_info = None
        self._cached_flock_holder_ancestors = {}
        self._cached_flock_holder_path = None
        self._cached_flock_holder_mono = 0.0
        self._flock_holder_cache_epoch += 1

    def _probe_flock_holder_info_fresh(
        self,
        lock_path_str: str,
        *,
        timeout_sec: float = 2.0,
        exclude_job_id: str | None = None,
    ) -> tuple[
        legacy_lock.ExternalFlockHolderInfo | None,
        dict[int, tuple[tuple[int, int | None], ...]],
    ]:
        """Run a bounded synchronous flock-holder probe bypassing the 10s telemetry cache."""
        with self._state_lock:
            started_mono = time.monotonic()
            started_epoch = self._flock_holder_cache_epoch
        info = self._probe_flock_holder_info(lock_path_str, timeout_sec=timeout_sec)
        ancestors = self._collect_flock_holder_ancestors(
            info, exclude_job_id=exclude_job_id
        )
        now_done = time.monotonic()
        with self._state_lock:
            if (
                self._flock_holder_cache_epoch == started_epoch
                and (
                    self._cached_flock_holder_path != lock_path_str
                    or self._cached_flock_holder_mono <= started_mono
                )
            ):
                self._cached_flock_holder_info = info
                self._cached_flock_holder = info.summary if info is not None else None
                self._cached_flock_holder_ancestors = ancestors
                self._cached_flock_holder_path = lock_path_str
                self._cached_flock_holder_mono = now_done
        return info, ancestors

    def _refresh_flock_holder_sync(
        self, lock_path_str: str
    ) -> legacy_lock.ExternalFlockHolderInfo | None:
        with self._state_lock:
            if self._flock_holder_refreshing:
                return (
                    self._cached_flock_holder_info
                    if self._cached_flock_holder_path == lock_path_str
                    else None
                )
            self._flock_holder_refreshing = True
            started_mono = time.monotonic()
            started_epoch = self._flock_holder_cache_epoch
        info: legacy_lock.ExternalFlockHolderInfo | None = None
        ancestors: dict[int, tuple[tuple[int, int | None], ...]] = {}
        try:
            info = self._probe_flock_holder_info(lock_path_str)
            ancestors = self._collect_flock_holder_ancestors(info)
            return info
        finally:
            now_done = time.monotonic()
            with self._state_lock:
                if (
                    self._flock_holder_cache_epoch == started_epoch
                    and (
                        self._cached_flock_holder_path != lock_path_str
                        or self._cached_flock_holder_mono <= started_mono
                    )
                ):
                    self._cached_flock_holder_info = info
                    self._cached_flock_holder = info.summary if info is not None else None
                    self._cached_flock_holder_ancestors = ancestors
                    self._cached_flock_holder_path = lock_path_str
                    self._cached_flock_holder_mono = now_done
                self._flock_holder_refreshing = False

    def _schedule_flock_holder_refresh_async(self, lock_path_str: str) -> None:
        with self._state_lock:
            if self._flock_holder_refreshing or self._stop_event.is_set():
                return
            self._flock_holder_refreshing = True
            started_mono = time.monotonic()
            started_epoch = self._flock_holder_cache_epoch

        def _worker() -> None:
            info: legacy_lock.ExternalFlockHolderInfo | None = None
            ancestors: dict[int, tuple[tuple[int, int | None], ...]] = {}
            try:
                info = self._probe_flock_holder_info(lock_path_str)
                ancestors = self._collect_flock_holder_ancestors(info)
            finally:
                now_done = time.monotonic()
                with self._state_lock:
                    if (
                        self._flock_holder_cache_epoch == started_epoch
                        and self._cached_flock_holder_mono <= started_mono
                    ):
                        self._cached_flock_holder_info = info
                        self._cached_flock_holder = info.summary if info is not None else None
                        self._cached_flock_holder_ancestors = ancestors
                        self._cached_flock_holder_path = lock_path_str
                        self._cached_flock_holder_mono = now_done
                    self._flock_holder_refreshing = False

        thr = threading.Thread(
            target=_worker,
            name=f"fw-flock-inspect-{self._node_id}",
            daemon=True,
        )
        thr.start()

    def _build_node_telemetry(
        self,
        *,
        sample: HostBurdenSample,
        assessment: BurdenAssessment,
        snap: dict[str, Any],
        external_flock: bool,
        override_state: BurdenState | None = None,
        allow_flock_holder_probe: bool = False,
        schedule_async_flock_probe: bool = True,
    ) -> NodeTelemetry:
        if override_state is not None:
            state_val = override_state
        else:
            now_m = time.monotonic()
            with self._state_lock:
                strict_contended = now_m < self._strict_contended_until
                strict_idle_yield = now_m < self._strict_idle_yield_until
            if strict_idle_yield and assessment.burden_state not in (
                "draining",
                "reserving_strict",
            ):
                state_val = BurdenState.CONTENDED_EXTERNAL
            elif strict_contended and assessment.burden_state not in (
                "draining",
                "pressured",
                "reserving_strict",
            ):
                state_val = BurdenState.CONTENDED_EXTERNAL
            else:
                state_val = BurdenState(assessment.burden_state)
        ext_flock_held = bool(external_flock or assessment.quiescence.external_flock_held)
        ext_flock_holder: str | None = None
        ext_flock_holder_info: legacy_lock.ExternalFlockHolderInfo | None = None
        ext_flock_first_seen: float | None = None
        ext_flock_age_sec: float | None = None
        ext_flock_cwd: str | None = None
        ext_flock_ownership: str | None = None
        lock_path_str = snap.get("lock_path")
        if ext_flock_held and lock_path_str:
            now_mono = time.monotonic()
            now_wall = float(sample.timestamp) if sample.timestamp > 0.0 else time.time()
            with self._state_lock:
                same_path = self._cached_flock_holder_path == lock_path_str
                cache_valid = same_path and (now_mono - self._cached_flock_holder_mono) < 10.0
                cached_info = self._cached_flock_holder_info if same_path else None
            if cache_valid:
                raw_holder_info = cached_info
            elif allow_flock_holder_probe:
                raw_holder_info = self._refresh_flock_holder_sync(lock_path_str)
            else:
                raw_holder_info = cached_info
                if schedule_async_flock_probe:
                    self._schedule_flock_holder_refresh_async(lock_path_str)
            with self._state_lock:
                cached_ancestors = (
                    dict(self._cached_flock_holder_ancestors)
                    if self._cached_flock_holder_path == lock_path_str
                    else {}
                )
            classified = self._classify_flock_holder_info(
                raw_holder_info,
                allow_subprocess_walk=allow_flock_holder_probe,
                cached_ancestors=cached_ancestors,
            )
            ext_flock_holder_info = classified.info
            if ext_flock_holder_info is not None:
                ext_flock_holder = ext_flock_holder_info.summary
                ext_flock_cwd = ext_flock_holder_info.cwd_basename
                ext_flock_ownership = ext_flock_holder_info.ownership
                holder_pid = ext_flock_holder_info.pid
            else:
                holder_pid = None
            with self._state_lock:
                path_changed = self._flock_holder_tracked_path != lock_path_str
                pid_changed = (
                    self._flock_holder_tracked_pid is not None
                    and holder_pid is not None
                    and self._flock_holder_tracked_pid != holder_pid
                )
                if (
                    self._flock_holder_first_seen_mono is None
                    or path_changed
                    or pid_changed
                ):
                    self._flock_holder_first_seen_mono = now_mono
                    self._flock_holder_first_seen_wall = now_wall
                    self._flock_holder_tracked_path = lock_path_str
                    self._flock_holder_tracked_pid = holder_pid
                elif self._flock_holder_tracked_pid is None and holder_pid is not None:
                    self._flock_holder_tracked_pid = holder_pid
                ext_flock_first_seen = self._flock_holder_first_seen_wall
                ext_flock_age_sec = round(
                    max(0.0, now_mono - self._flock_holder_first_seen_mono),
                    1,
                )
        else:
            with self._state_lock:
                self._invalidate_flock_holder_cache_locked()
                self._flock_holder_first_seen_wall = None
                self._flock_holder_first_seen_mono = None
                self._flock_holder_tracked_path = None
                self._flock_holder_tracked_pid = None

        raw_swap_free = getattr(sample, "swap_free_mib", None)
        swap_free_mib: float | None = None
        if raw_swap_free is not None and not isinstance(raw_swap_free, bool):
            try:
                parsed_swap_free = float(raw_swap_free)
                if math.isfinite(parsed_swap_free):
                    swap_free_mib = parsed_swap_free
            except (TypeError, ValueError):
                swap_free_mib = None

        ext_contender_summary = format_contender_summary(assessment.quiescence.contenders)

        idle_cpu_cores = None
        if sample.cpu_util_pct is not None and 0.0 <= sample.cpu_util_pct <= 100.0:
            idle_cpu_cores = self._hw.cpu_cores * (100.0 - sample.cpu_util_pct) / 100.0
            if self._hw.cgroup_cpu_limit is not None:
                quota_left = max(0.0, self._hw.cgroup_cpu_limit - snap["active_cpu_cores"])
                idle_cpu_cores = min(idle_cpu_cores, quota_left)

        has_evict_servers, evict_server_mem_gb = self._snapshot_evictable_servers()

        return NodeTelemetry(
            burden_state=state_val,
            idle_cpu_cores=idle_cpu_cores,
            free_uma_gb=sample.free_uma_gb,
            swap_used_mib=float(sample.swap_used_mib) if sample.swap_used_mib is not None else 0.0,
            swap_free_mib=swap_free_mib,
            swap_delta_10s_mib=(
                float(sample.swap_delta_10s_mib) if sample.swap_delta_10s_mib is not None else 0.0
            ),
            vm_pressure=_normalize_vm_pressure(sample.vm_pressure),
            thermal_state=_normalize_thermal_state(sample.thermal_state),
            agx_util_pct=(
                float(sample.agx_device_util_pct) if sample.agx_device_util_pct is not None else 0.0
            ),
            gpu_cltm_frac=(
                float(sample.gpu_cltm_clamped_frac)
                if sample.gpu_cltm_clamped_frac is not None
                else 0.0
            ),
            external_contenders=int(assessment.quiescence.contender_count),
            external_contender_summary=ext_contender_summary,
            external_flock_held=ext_flock_held,
            external_flock_holder=ext_flock_holder,
            external_flock_holder_first_seen_at=ext_flock_first_seen,
            external_flock_holder_age_sec=ext_flock_age_sec,
            external_flock_holder_cwd=ext_flock_cwd,
            external_flock_holder_ownership=ext_flock_ownership,
            active_jobs=int(snap["active_jobs"]),
            active_mem_gb=float(snap["active_mem_gb"]),
            resident_mem_gb=snap.get("resident_mem_gb", 0.0),
            resident_footprint_gb=snap.get("resident_footprint_gb"),
            evictable_server_mem_gb=evict_server_mem_gb,
            has_evictable_servers=has_evict_servers,
            active_cpu_cores=int(snap["active_cpu_cores"]),
            active_gpu_slots=int(snap["active_gpu"]),
            active_ane_slots=int(snap["active_ane"]),
            sampled_at=float(sample.timestamp) if sample.timestamp > 0.0 else time.time(),
        )

    def _sample_and_assess_burden(
        self,
        *,
        force_quiescence_scan: bool = False,
        min_free_mem_gb: float | None = None,
        exclude_job_id: str | None = None,
        exclude_paused_from_counts: bool = False,
        reserving_strict_override: bool | None = None,
        allow_flock_holder_probe: bool | None = None,
        schedule_async_flock_probe: bool = True,
        abort_event: threading.Event | None = None,
    ) -> tuple[BurdenAssessment, NodeTelemetry]:
        snap = self._snapshot_managed_state(
            exclude_job_id=exclude_job_id,
            exclude_paused_from_counts=exclude_paused_from_counts,
        )
        sample = self._probe.sample_burden()
        external_flock = self._probe_external_flock(
            lock_path=snap["lock_path"],
            self_holds_lock=snap["self_holds_lock"],
            flock_cooldown=snap["flock_cooldown"],
        )

        now_mono = time.monotonic()
        cache_ttl = min(self._config.burden_interval_sec, 1.0)
        with self._state_lock:
            cached_q = self._cached_quiescence
            cached_age = now_mono - self._cached_quiescence_mono

        thresholds = self._build_thresholds(min_free_mem_gb=min_free_mem_gb)
        agx_thresh = float(thresholds.agx_external_util_threshold_pct)
        agx_spike_uncached = (
            snap["active_gpu"] == 0
            and sample.agx_device_util_pct is not None
            and float(sample.agx_device_util_pct) >= agx_thresh
            and cached_q is not None
            and (cached_q.agx_util_pct is None or float(cached_q.agx_util_pct) < agx_thresh)
        )
        if force_quiescence_scan or agx_spike_uncached or cached_q is None or cached_age >= cache_ttl:
            q_report = self._run_quiescence_scan(
                sample=sample,
                managed_pgids=snap["managed_pgids"],
                managed_pids=snap["managed_pids"],
                active_gpu_jobs=snap["active_gpu"],
                lock_path=snap["lock_path"],
                self_holds_lock=snap["self_holds_lock"],
                external_flock=external_flock,
                abort_event=abort_event,
                agx_external_util_threshold_pct=agx_thresh,
            )
            sample = self._apply_confirmed_agx_util(sample, q_report)
            with self._state_lock:
                self._cached_quiescence = q_report
                self._cached_quiescence_mono = now_mono
        else:
            q_report = cached_q

        reserving = (
            snap["reserving_strict"]
            if reserving_strict_override is None
            else reserving_strict_override
        )
        assessment = assess_host_burden(
            sample,
            quiescence=q_report,
            thresholds=thresholds,
            active_gpu_jobs=snap["active_gpu"],
            active_cpu_jobs=snap["active_cpu"] + snap["active_mem"],
            active_ane_jobs=snap["active_ane"],
            draining=snap["draining"],
            reserving_strict=reserving,
            external_flock_held=external_flock,
        )
        eff_allow_flock_probe = (
            bool(force_quiescence_scan)
            if allow_flock_holder_probe is None
            else bool(allow_flock_holder_probe)
        )
        telemetry = self._build_node_telemetry(
            sample=sample,
            assessment=assessment,
            snap=snap,
            external_flock=external_flock,
            allow_flock_holder_probe=eff_allow_flock_probe,
            schedule_async_flock_probe=schedule_async_flock_probe,
        )
        with self._state_lock:
            prev_state = (
                self._latest_assessment.burden_state
                if self._latest_assessment is not None
                else None
            )
            self._latest_assessment = assessment
            self._latest_telemetry = telemetry
            if prev_state != assessment.burden_state:
                self._state_cv.notify_all()
        return assessment, telemetry

    def _push_status_heartbeat(
        self,
        *,
        override_state: BurdenState | None = None,
        external_flock_override: bool | None = None,
        exclude_job_id: str | None = None,
    ) -> None:
        try:
            with self._state_lock:
                self._heartbeat_epoch += 1
            snap = self._snapshot_managed_state(exclude_job_id=exclude_job_id)
            sample = self._probe.sample_burden()
            ext_flock = (
                bool(external_flock_override)
                if external_flock_override is not None
                else self._probe_external_flock(
                    lock_path=snap["lock_path"],
                    self_holds_lock=snap["self_holds_lock"],
                    flock_cooldown=snap["flock_cooldown"],
                )
            )
            q_report = self._run_quiescence_scan(
                sample=sample,
                managed_pgids=snap["managed_pgids"],
                managed_pids=snap["managed_pids"],
                active_gpu_jobs=snap["active_gpu"],
                lock_path=snap["lock_path"],
                self_holds_lock=snap["self_holds_lock"],
                external_flock=ext_flock,
            )
            sample = self._apply_confirmed_agx_util(sample, q_report)
            assessment = assess_host_burden(
                sample,
                quiescence=q_report,
                thresholds=self._build_thresholds(),
                active_gpu_jobs=snap["active_gpu"],
                active_cpu_jobs=snap["active_cpu"] + snap["active_mem"],
                active_ane_jobs=snap["active_ane"],
                draining=snap["draining"],
                reserving_strict=snap["reserving_strict"],
                external_flock_held=ext_flock,
            )
            telemetry = self._build_node_telemetry(
                sample=sample,
                assessment=assessment,
                snap=snap,
                external_flock=ext_flock,
                override_state=override_state,
                allow_flock_holder_probe=False,
            )
            rec: NodeRecord | None = None
            with self._heartbeat_send_lock:
                try:
                    rec = self._client.heartbeat_node(self._node_id, telemetry)
                except NotFoundError:
                    if not self._shutdown_requested and not self._stop_event.is_set():
                        self._register_once(telemetry=telemetry)
            if rec is not None:
                self._apply_node_record(rec)
        except Exception:
            logger.debug("WorkerAgent(%s) status heartbeat failed", self._node_id, exc_info=True)

    # -----------------------------------------------------------------------
    # Soft Demotion & Refcounted Re-Promotion
    # -----------------------------------------------------------------------

    def _needs_soft_demotion_locked(self) -> bool:
        return any(
            entry.phase != "finishing"
            and _job_requires_soft_demotion(entry.job)
            and not (entry.handle is not None and bool(getattr(entry.handle, "is_paused", False)))
            for entry in self._active_jobs.values()
        )

    def _needs_external_cpu_demotion_locked(self) -> bool:
        """True when kernel memory pressure is active or external contenders leave low CPU idle."""
        if self._kernel_memory_pressured:
            return True
        tel = self._latest_telemetry
        if tel is None or int(tel.external_contenders or 0) <= 0:
            return False
        if tel.idle_cpu_cores is None or self._hw.cpu_cores <= 0:
            return False
        if self._hw.cpu_cores >= 8:
            low_idle_floor = max(2.0, float(self._hw.cpu_cores) * 0.25)
        else:
            low_idle_floor = min(2.0, float(self._hw.cpu_cores) * 0.25)
        return float(tel.idle_cpu_cores) < low_idle_floor

    def _sync_soft_demotion(self, *, reapply_for_stragglers: bool = False) -> None:
        """Apply PGID soft demotion while a soft/GPU job runs or external CPU contention is heavy."""
        with self._demotion_lock:
            with self._state_lock:
                needs_gpu_demotion = self._needs_soft_demotion_locked()
                needs_ext_demotion = self._needs_external_cpu_demotion_locked()
                entries = list(self._active_jobs.values())

            if needs_gpu_demotion or needs_ext_demotion:
                for entry in entries:
                    handle = entry.handle
                    if (
                        handle is None
                        or not entry.job.demotable
                        or _job_requires_soft_demotion(entry.job)
                        or not handle.is_running
                        or bool(getattr(handle, "is_paused", False))
                    ):
                        continue
                    # Never demote timed benchmarks (headroom / paired / strict) on external load.
                    if not needs_gpu_demotion and entry.job.quiesce not in (
                        QuiesceMode.NONE,
                        QuiesceMode.SOFT,
                    ):
                        if handle.is_demoted:
                            try:
                                handle.promote()
                            except (RuntimeError, OSError):
                                pass
                        continue
                    if not handle.is_demoted or reapply_for_stragglers:
                        try:
                            handle.demote()
                        except (RuntimeError, OSError):
                            pass
            else:
                for entry in entries:
                    handle = entry.handle
                    if handle is None or not handle.is_running or not handle.is_demoted:
                        continue
                    try:
                        handle.promote()
                    except (RuntimeError, OSError):
                        pass

    # -----------------------------------------------------------------------
    # 2s Burden Heartbeat Loop
    # -----------------------------------------------------------------------

    def _sync_legacy_queue_ticket(
        self,
        *,
        assessment: BurdenAssessment,
        snap: dict[str, Any],
        external_flock: bool,
    ) -> None:
        """Cooperate with legacy ``fast_shared.gpu_queue`` SJF ticket handoff (fs-5fq9)."""
        lock_path = snap.get("lock_path")
        if (
            not lock_path
            or snap.get("self_holds_lock")
            or snap.get("draining")
            or self._shutdown_requested
            or assessment.burden_state in ("draining", "pressured")
        ):
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        now_mono = time.monotonic()
        if not external_flock:
            # Keep bridge ticket briefly (<= 2.0s) after flock release so legacy SJF waiters
            # stay yielded while _claim_loop acquires the lock; auto-clear after grace to prevent
            # any mutual livelock if fast-worker cannot claim.
            if self._legacy_ticket_bridge.active and now_mono < self._legacy_ticket_handoff_until:
                with self._state_lock:
                    self._state_cv.notify_all()
                return
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        if not legacy_lock.has_legacy_queue_tickets(
            lock_path,
            queue_root=self._config.legacy_queue_root,
            ignore_ticket_id=self._legacy_ticket_bridge.ticket_id,
        ):
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        status_fn = getattr(self._client, "status", None)
        if not callable(status_fn):
            return
        try:
            st = status_fn(
                include_why=False,
                include_terminal=False,
                queue="gpu",
                limit=50,
            )
        except Exception:
            return

        now_ts = time.time()
        queues_by_name: dict[str, QueueConfig] = {
            q.name: q
            for q in (getattr(st, "queues", ()) or ())
            if isinstance(q, QueueConfig)
        }
        default_gpu_queue = queues_by_name.get("gpu") or QueueConfig(
            name="gpu",
            max_concurrent=1,
        )
        eligible_jobs: list[JobRecord] = []
        for job in getattr(st, "jobs", ()) or ():
            if getattr(job, "state", None) != JobState.QUEUED:
                continue
            not_before = getattr(job, "not_before", None)
            if not_before is not None and float(not_before) > now_ts:
                continue
            req = getattr(job, "require", None) or {}
            req_nid = req.get("node_id") or req.get("node")
            if isinstance(req_nid, str) and req_nid != self._node_id:
                continue
            if isinstance(req_nid, (list, tuple, set)) and self._node_id not in req_nid:
                continue
            eligible_jobs.append(job)

        owner_configs: dict[str, OwnerConfig] | None = None
        if any(getattr(job, "owner", "") for job in eligible_jobs):
            list_owners_fn = getattr(self._client, "list_owners", None)
            if callable(list_owners_fn):
                try:
                    owner_configs = {
                        o.owner: o
                        for o in (list_owners_fn() or ())
                        if isinstance(o, OwnerConfig)
                    }
                except Exception:
                    owner_configs = None

        candidates: list[tuple[tuple[int, int, float, float, str], JobScore, JobRecord]] = []
        for job in eligible_jobs:
            q_name = str(getattr(job, "queue", "gpu") or "gpu")
            queue_cfg = queues_by_name.get(q_name) or (
                default_gpu_queue
                if q_name == "gpu"
                else QueueConfig(name=q_name, max_concurrent=1)
            )
            jscore = self._policy.score_job(
                job,
                queue_cfg,
                now_ts,
                owner_configs=owner_configs,
            )
            candidates.append((jscore.sort_key, jscore, job))

        if not candidates:
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        candidates.sort(key=lambda item: item[0])
        _, top_score, top = candidates[0]
        self._legacy_ticket_bridge.upsert(
            lock_path,
            est_sec=float(top.est_sec),
            enqueued_at=float(top.enqueued_at),
            priority=int(top_score.effective_priority),
            label=f"fast-worker:{top.label or top.job_id}",
        )
        self._legacy_ticket_handoff_until = now_mono + 2.0

    # -----------------------------------------------------------------------
    # Instant Kernel Event Loop (Darwin EVFILT_MEMORYSTATUS + Thermal notifyd)
    # -----------------------------------------------------------------------

    def _kernel_event_loop(self, monitor: Any) -> None:
        while not self._stop_event.is_set():
            try:
                events = monitor.wait(1.0)
            except Exception:
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(timeout=0.25)
                continue
            if self._stop_event.is_set():
                break
            if not events:
                continue
            try:
                self._handle_kernel_events(events)
            except Exception:
                logger.debug(
                    "WorkerAgent(%s) kernel event handler failed",
                    self._node_id,
                    exc_info=True,
                )

    def _handle_kernel_events(self, events: Sequence[str]) -> None:
        ev_set = {str(e) for e in events}
        mem_warn = "memory_pressure_warn" in ev_set
        mem_crit = "memory_pressure_critical" in ev_set
        mem_norm = "memory_pressure_normal" in ev_set
        thermal_chg = "thermal_pressure_changed" in ev_set

        if mem_warn or mem_crit or mem_norm:
            with self._state_lock:
                active_entries = list(self._active_jobs.values())

            if mem_warn or mem_crit:
                # 1. Immediately wake memory watchdogs on all active job handles.
                for entry in active_entries:
                    handle = entry.handle
                    if handle is not None and handle.is_running:
                        trig = getattr(handle, "trigger_watchdog_now", None)
                        if callable(trig):
                            try:
                                trig()
                            except Exception:
                                pass

            # 2. Sample fresh burden telemetry to disambiguate coalesced kqueue pressure edges.
            live_vm_pressure: str | None = None
            if mem_warn or mem_crit:
                try:
                    _, telemetry = self._sample_and_assess_burden(
                        force_quiescence_scan=False,
                        allow_flock_holder_probe=False,
                    )
                    live_vm_pressure = _normalize_vm_pressure(telemetry.vm_pressure)
                except Exception:
                    live_vm_pressure = None

            resolved_normal = mem_norm and (
                (not mem_warn and not mem_crit) or live_vm_pressure == "normal"
            )
            if resolved_normal:
                with self._state_lock:
                    self._kernel_memory_pressured = False
                    self._kernel_memory_critical = False
                    self._state_cv.notify_all()
                    pressure_entries = [
                        e for e in self._active_jobs.values() if e.pressure_paused
                    ]
                    pending_cpu_entries = [
                        e
                        for e in self._active_jobs.values()
                        if e.resume_pending
                        and not e.pressure_paused
                        and e.job.workload_class not in GPU_WORKLOAD_CLASSES
                    ]
                self._sync_soft_demotion()
                for entry in pressure_entries:
                    self._resume_entry_if_eligible(entry, clear_pressure=True)
                for entry in pending_cpu_entries:
                    self._resume_entry_if_eligible(entry)
                self._wake_burden_loop()
            else:
                effective_crit = bool(
                    (mem_crit and not (mem_norm and live_vm_pressure == "warn"))
                    or live_vm_pressure == "critical"
                )
                with self._state_lock:
                    self._kernel_memory_pressured = True
                    self._kernel_memory_critical = effective_crit
                    self._state_cv.notify_all()
                    active_entries = list(self._active_jobs.values())
                # 3. Demote demotable untimed background jobs immediately.
                self._sync_soft_demotion(reapply_for_stragglers=True)
                # 4. On critical memory pressure, cooperatively pause untimed pausable CPU / gpu_pausable jobs.
                if effective_crit:
                    if self._resident:
                        try:
                            self._resident.retire(force=True)
                        except Exception:
                            pass
                    for entry in active_entries:
                        if entry.phase == "finishing":
                            continue
                        if entry.job.quiesce not in (QuiesceMode.NONE, QuiesceMode.SOFT):
                            continue
                        if entry.job.workload_class == WorkloadClass.EXCLUSIVE_BENCH:
                            continue
                        is_pausable_cpu = (
                            entry.job.pausable
                            and entry.job.workload_class in CPU_WORKLOAD_CLASSES
                            and not entry.uses_legacy_lock
                        )
                        is_pausable_gpu = (
                            entry.job.gpu_pausable
                            and entry.job.workload_class in GPU_WORKLOAD_CLASSES
                        )
                        if is_pausable_cpu or is_pausable_gpu:
                            self._pause_entry(entry, reason="pressure")
                self._wake_burden_loop()

        if thermal_chg:
            try:
                self._sample_and_assess_burden(
                    force_quiescence_scan=False,
                    allow_flock_holder_probe=False,
                )
            except Exception:
                pass
            self._wake_burden_loop()

    # -----------------------------------------------------------------------
    # Cooperative Job Pause / Resume & Automatic GPU Preemption
    # -----------------------------------------------------------------------

    def _has_other_active_gpu_job_locked(
        self,
        exclude_job_id: str,
        *,
        ignore_strict_reservation: bool = False,
    ) -> bool:
        if (
            not ignore_strict_reservation
            and self._reserving_strict_job_id is not None
            and self._reserving_strict_job_id != exclude_job_id
        ):
            return True
        for jid, other in self._active_jobs.items():
            if jid == exclude_job_id or other.phase == "finishing":
                continue
            if other.job.workload_class not in GPU_WORKLOAD_CLASSES:
                if other.job.quiesce in (
                    QuiesceMode.HEADROOM,
                    QuiesceMode.PAIRED,
                    QuiesceMode.STRICT,
                ):
                    other_handle = other.handle
                    if (
                        other.strict_paused
                        and other_handle is not None
                        and bool(getattr(other_handle, "is_paused", False))
                    ):
                        continue
                    return True
                continue
            other_handle = other.handle
            if other_handle is not None and bool(getattr(other_handle, "is_paused", False)):
                continue
            return True
        return False

    def _has_active_headroom_gpu_job_locked(
        self,
        exclude_job_id: str | None = None,
        *,
        ignore_strict_reservation: bool = False,
    ) -> bool:
        """True if an unpaused HEADROOM/PAIRED/STRICT GPU bench (or active strict reservation) holds the node."""
        if (
            not ignore_strict_reservation
            and self._reserving_strict_job_id is not None
            and self._reserving_strict_job_id != exclude_job_id
        ):
            res_entry = self._active_jobs.get(self._reserving_strict_job_id)
            if res_entry is None or res_entry.phase != "finishing":
                return True
        for jid, other in self._active_jobs.items():
            if jid == exclude_job_id or other.phase == "finishing":
                continue
            other_handle = other.handle
            if other_handle is not None and bool(getattr(other_handle, "is_paused", False)):
                continue
            if _is_strict_job(other.job) or other.job.quiesce == QuiesceMode.PAIRED:
                return True
            if _is_headroom_gpu_job(other.job):
                return True
        return False

    def _resume_preempt_paused_cpu_jobs(
        self,
        *,
        clear_preempt: bool,
        apply_backoff: bool = False,
        exclude_job_id: str | None = None,
    ) -> None:
        """Resume eligible paused CPU jobs when no HEADROOM/PAIRED/STRICT GPU bench is active."""
        with self._state_lock:
            if self._kernel_memory_pressured or self._kernel_memory_critical:
                return
            if self._has_active_headroom_gpu_job_locked(exclude_job_id):
                return
            targets: list[tuple[_ActiveJob, bool]] = []
            for entry in self._active_jobs.values():
                if entry.phase == "finishing":
                    continue
                if entry.cancel_requested or entry.preempt_requested or entry.fencing_aborted:
                    continue
                if (
                    entry.job.workload_class not in CPU_WORKLOAD_CLASSES
                    and entry.job.workload_class not in MEM_WORKLOAD_CLASSES
                ):
                    continue
                if entry.user_paused or entry.pressure_paused or entry.strict_paused:
                    continue
                handle = entry.handle
                if handle is None or not handle.is_running or not bool(getattr(handle, "is_paused", False)):
                    continue
                if (
                    clear_preempt
                    and entry.job.workload_class in CPU_WORKLOAD_CLASSES
                    and (entry.preempt_paused or entry.resume_pending)
                ):
                    if apply_backoff and entry.preempt_paused:
                        strikes = entry.preempt_backoff_strikes
                        backoff_sec = 2.0 * (2 ** min(strikes, 4))
                        entry.preempt_backoff_strikes = min(strikes + 1, 5)
                        entry.preempt_cooldown_until = time.monotonic() + backoff_sec
                        if self._gpu_claim_in_flight:
                            # Claim is in flight right now: clear preempt_paused once so
                            # backoff is never double-counted, and let _claim_loop drain
                            # resume_pending as soon as _gpu_claim_in_flight clears.
                            entry.preempt_paused = False
                            entry.resume_pending = True
                            continue
                    targets.append((entry, True))
                elif entry.resume_pending and not entry.preempt_paused:
                    targets.append((entry, False))
        for entry, clear_pre in targets:
            self._resume_entry_if_eligible(entry, clear_preempt=clear_pre)

    def _resume_preempt_paused_gpu_jobs(
        self,
        *,
        clear_preempt: bool,
    ) -> None:
        """Resume eligible preempt-paused / resume-pending GPU jobs when the GPU slot is free."""
        with self._state_lock:
            if self._kernel_memory_pressured or self._kernel_memory_critical:
                return
            targets: list[tuple[_ActiveJob, bool]] = []
            for entry in self._active_jobs.values():
                if entry.phase == "finishing":
                    continue
                if entry.cancel_requested or entry.preempt_requested or entry.fencing_aborted:
                    continue
                if entry.job.workload_class not in GPU_WORKLOAD_CLASSES:
                    continue
                if entry.user_paused or entry.pressure_paused or entry.strict_paused:
                    continue
                handle = entry.handle
                if handle is None or not handle.is_running or not bool(getattr(handle, "is_paused", False)):
                    continue
                if self._has_other_active_gpu_job_locked(entry.job.job_id):
                    continue
                if clear_preempt and (entry.preempt_paused or entry.resume_pending):
                    targets.append((entry, True))
                elif entry.resume_pending and not entry.preempt_paused:
                    targets.append((entry, False))
        for entry, clear_pre in targets:
            self._resume_entry_if_eligible(entry, clear_preempt=clear_pre)

    def _resume_preempt_paused_jobs(
        self,
        *,
        clear_preempt: bool,
        apply_backoff: bool = False,
        exclude_job_id: str | None = None,
    ) -> None:
        """Resume eligible preempt-paused / resume-pending CPU and GPU jobs."""
        self._resume_preempt_paused_cpu_jobs(
            clear_preempt=clear_preempt,
            apply_backoff=apply_backoff,
            exclude_job_id=exclude_job_id,
        )
        self._resume_preempt_paused_gpu_jobs(clear_preempt=clear_preempt)

    def _pause_entry(
        self,
        entry: _ActiveJob,
        *,
        reason: Literal["user", "preempt", "pressure", "strict"],
        ack_timeout_sec: float | None = None,
    ) -> bool:
        with entry.pause_lock:
            with self._state_lock:
                handle = entry.handle
                if (
                    handle is None
                    or not handle.is_running
                    or entry.phase == "finishing"
                    or entry.cancel_requested
                    or entry.preempt_requested
                    or entry.fencing_aborted
                ):
                    return False
                if not (entry.job.pausable or entry.job.gpu_pausable):
                    return False
                if bool(getattr(handle, "is_paused", False)):
                    if reason == "user":
                        entry.user_paused = True
                        entry.resume_pending = False
                    elif reason == "preempt":
                        entry.preempt_paused = True
                        entry.preempt_unclaimed_ticks = 0
                    elif reason == "pressure":
                        entry.pressure_paused = True
                    elif reason == "strict":
                        entry.strict_paused = True
                    return True
            try:
                if ack_timeout_sec is not None:
                    try:
                        paused_ok = bool(handle.pause(ack_timeout_sec=float(ack_timeout_sec)))
                    except TypeError:
                        paused_ok = bool(handle.pause())
                else:
                    paused_ok = bool(handle.pause())
            except Exception:
                return False
            if not paused_ok:
                return False
            with self._state_lock:
                if reason == "user":
                    entry.user_paused = True
                    entry.resume_pending = False
                elif reason == "preempt":
                    entry.preempt_paused = True
                    entry.preempt_unclaimed_ticks = 0
                elif reason == "pressure":
                    entry.pressure_paused = True
                elif reason == "strict":
                    entry.strict_paused = True
                self._state_cv.notify_all()
            self._push_job_liveness_heartbeat(entry)
            self._sync_soft_demotion()
            return True

    def _resume_entry_if_eligible(
        self,
        entry: _ActiveJob,
        *,
        clear_user: bool = False,
        clear_preempt: bool = False,
        clear_pressure: bool = False,
        clear_strict: bool = False,
        allow_during_strict_quiesce: bool = False,
        ack_timeout_sec: float | None = None,
    ) -> bool:
        with entry.pause_lock:
            reserving_gpu_resume = False
            with self._state_lock:
                if allow_during_strict_quiesce and (
                    entry.user_paused
                    or (entry.pressure_paused and self._kernel_memory_critical)
                ):
                    return False
                prev_preempt = bool(entry.preempt_paused)
                prev_resume_pending = bool(entry.resume_pending)
                eff_clear_pressure = bool(clear_pressure and not self._kernel_memory_critical)
                cleared_permanent = bool(clear_user or eff_clear_pressure or clear_strict)
                if clear_user:
                    entry.user_paused = False
                if clear_preempt:
                    entry.preempt_paused = False
                    entry.preempt_unclaimed_ticks = 0
                if eff_clear_pressure:
                    entry.pressure_paused = False
                if clear_strict:
                    entry.strict_paused = False

                handle = entry.handle
                if handle is None or not handle.is_running or entry.phase == "finishing":
                    entry.resume_pending = False
                    return False
                if not bool(getattr(handle, "is_paused", False)):
                    entry.resume_pending = False
                    return True
                if (
                    entry.user_paused
                    or entry.preempt_paused
                    or entry.pressure_paused
                    or entry.strict_paused
                ):
                    return False
                if entry.cancel_requested or entry.preempt_requested or entry.fencing_aborted:
                    entry.resume_pending = False
                    return False

                is_gpu = entry.job.workload_class in GPU_WORKLOAD_CLASSES
                if is_gpu:
                    if (
                        self._has_other_active_gpu_job_locked(entry.job.job_id)
                        or self._gpu_resuming_job_ids
                        or self._gpu_claim_in_flight
                    ):
                        if cleared_permanent or prev_resume_pending:
                            entry.resume_pending = True
                        if clear_preempt and prev_preempt:
                            entry.preempt_paused = True
                        return False
                    self._gpu_resuming_job_ids.add(entry.job.job_id)
                    reserving_gpu_resume = True
                elif (
                    entry.job.workload_class in CPU_WORKLOAD_CLASSES
                    or entry.job.workload_class in MEM_WORKLOAD_CLASSES
                ):
                    if allow_during_strict_quiesce:
                        blocked_by_headroom = any(
                            jid != entry.job.job_id
                            and jid != self._reserving_strict_job_id
                            and other.phase not in ("finishing", "quiescing")
                            and not (
                                other.handle is not None
                                and bool(getattr(other.handle, "is_paused", False))
                            )
                            and (
                                _is_strict_job(other.job)
                                or other.job.quiesce == QuiesceMode.PAIRED
                                or _is_headroom_gpu_job(other.job)
                            )
                            for jid, other in self._active_jobs.items()
                        )
                    else:
                        blocked_by_headroom = (
                            self._has_active_headroom_gpu_job_locked(
                                entry.job.job_id,
                                ignore_strict_reservation=bool(clear_strict),
                            )
                            or (not clear_strict and self._gpu_claim_in_flight)
                        )
                    if blocked_by_headroom:
                        if cleared_permanent or prev_resume_pending:
                            entry.resume_pending = True
                        if clear_preempt and prev_preempt:
                            entry.preempt_paused = True
                        return False

            try:
                try:
                    if ack_timeout_sec is not None:
                        try:
                            resumed_ok = bool(handle.resume(ack_timeout_sec=float(ack_timeout_sec)))
                        except TypeError:
                            resumed_ok = bool(handle.resume())
                    else:
                        resumed_ok = bool(handle.resume())
                except Exception:
                    resumed_ok = False
                if not resumed_ok:
                    with self._state_lock:
                        if cleared_permanent or prev_resume_pending:
                            entry.resume_pending = True
                        if clear_preempt and prev_preempt:
                            entry.preempt_paused = True
                    return False
                with self._state_lock:
                    entry.resume_pending = False
                self._push_job_liveness_heartbeat(entry)
                self._sync_soft_demotion()
                return True
            finally:
                if reserving_gpu_resume:
                    with self._state_lock:
                        self._gpu_resuming_job_ids.discard(entry.job.job_id)
                        self._state_cv.notify_all()

    def _sync_gpu_pause_preemption(self) -> None:
        """Cooperatively pause lower-priority ``gpu_pausable`` jobs for urgent GPU waiters, and auto-resume once clear."""
        now_mono = time.monotonic()
        with self._state_lock:
            all_unpaused_gpu_pausable: list[_ActiveJob] = []
            paused_gpu_resumable: list[_ActiveJob] = []
            other_resident_entries: list[_ActiveJob] = []
            for entry in self._active_jobs.values():
                if entry.phase == "finishing":
                    continue
                if entry.cancel_requested or entry.preempt_requested or entry.fencing_aborted:
                    continue
                handle = entry.handle
                if handle is None or not handle.is_running:
                    continue
                if not entry.job.gpu_pausable or entry.job.workload_class not in GPU_WORKLOAD_CLASSES:
                    if entry.job.workload_class not in GPU_WORKLOAD_CLASSES:
                        other_resident_entries.append(entry)
                    continue
                if not bool(getattr(handle, "is_paused", False)):
                    all_unpaused_gpu_pausable.append(entry)
                else:
                    other_resident_entries.append(entry)
                    if (
                        not entry.user_paused
                        and not entry.pressure_paused
                        and not entry.strict_paused
                        and (entry.preempt_paused or entry.resume_pending)
                    ):
                        paused_gpu_resumable.append(entry)

        if not all_unpaused_gpu_pausable and not paused_gpu_resumable:
            return

        from .scheduler import find_gpu_pause_preemption_candidates

        list_jobs_fn = getattr(self._client, "list_jobs", None)
        queued_jobs: list[JobRecord] = []
        if callable(list_jobs_fn):
            try:
                queued_jobs = list(
                    list_jobs_fn(
                        state=str(JobState.QUEUED),
                        include_terminal=False,
                        limit=100,
                    )
                )
            except Exception:
                return

        queues_map: dict[str, QueueConfig] | None = None
        list_queues_fn = getattr(self._client, "list_queues", None)
        if callable(list_queues_fn):
            try:
                queues_map = {q.name: q for q in list_queues_fn()}
            except Exception:
                queues_map = None

        now_ts = time.time()
        with self._state_lock:
            local_node = NodeRecord(
                node_id=self._node_id,
                caps=self._caps,
                config=self._node_config,
                status="online",
            )
            waiter_sig = tuple(
                sorted(
                    q.job_id
                    for q in queued_jobs
                    if q.state == JobState.QUEUED
                    and q.workload_class in GPU_WORKLOAD_CLASSES
                    and (q.not_before is None or float(q.not_before) <= now_ts)
                )
            )
            unpaused_gpu_pausable: list[_ActiveJob] = []
            for entry in all_unpaused_gpu_pausable:
                if entry.preempt_backoff_strikes > 0 and waiter_sig != entry.preempt_last_waiter_sig:
                    entry.preempt_backoff_strikes = 0
                    entry.preempt_cooldown_until = 0.0
                if now_mono >= entry.preempt_cooldown_until:
                    unpaused_gpu_pausable.append(entry)

        def _snapshot_resident_context(*, exclude_job_id: str | None = None) -> list[JobRecord]:
            snaps: list[JobRecord] = []
            for other in other_resident_entries:
                if exclude_job_id is not None and other.job.job_id == exclude_job_id:
                    continue
                h = other.handle
                is_other_paused = bool(h is not None and getattr(h, "is_paused", False))
                if other.job.workload_class in GPU_WORKLOAD_CLASSES and not is_other_paused:
                    continue
                raw_uma = float(getattr(h, "paused_gpu_uma_mib", 0.0) or 0.0) if h is not None else 0.0
                uma_mib = raw_uma if (is_other_paused and math.isfinite(raw_uma) and raw_uma > 0.0) else 0.0
                snaps.append(
                    dataclasses.replace(
                        other.job,
                        state=JobState.RUNNING,
                        node_id=self._node_id,
                        paused=is_other_paused,
                        paused_gpu_uma_mib=uma_mib,
                        pause_requested=bool(other.user_paused),
                        cancel_requested=bool(other.cancel_requested),
                    )
                )
            return snaps

        # Step A: cooperatively pause running gpu_pausable jobs if higher-priority/urgent GPU work waits
        # and projected residual UMA + waiter.mem_gb stays within the node UMA cap (FW-10).
        if unpaused_gpu_pausable and queued_jobs:
            entry_by_id: dict[str, _ActiveJob] = {}
            running_snaps: list[JobRecord] = _snapshot_resident_context()
            for entry in unpaused_gpu_pausable:
                entry_by_id[entry.job.job_id] = entry
                running_snaps.append(
                    dataclasses.replace(
                        entry.job,
                        state=JobState.RUNNING,
                        node_id=self._node_id,
                        paused=False,
                        paused_gpu_uma_mib=0.0,
                        pause_requested=bool(entry.user_paused),
                        cancel_requested=bool(entry.cancel_requested),
                    )
                )
            candidates = find_gpu_pause_preemption_candidates(
                running_snaps,
                queued_jobs,
                node_id=self._node_id,
                node=local_node,
                now=now_ts,
                queues=queues_map,
            )
            for cand in candidates:
                target_entry = entry_by_id.get(cand.job_id)
                if target_entry is not None:
                    if self._pause_entry(target_entry, reason="preempt"):
                        with self._state_lock:
                            target_entry.preempt_last_waiter_sig = waiter_sig

        # Step B: auto-resume preempt-paused or resume-pending GPU jobs once the GPU is clear
        # and no higher-priority eligible waiter is ready to claim this node.
        if paused_gpu_resumable:
            for entry in paused_gpu_resumable:
                with self._state_lock:
                    if (
                        self._kernel_memory_pressured
                        or self._kernel_memory_critical
                        or self._has_other_active_gpu_job_locked(entry.job.job_id)
                    ):
                        continue
                uma_overflow_resume = False
                if queued_jobs:
                    h = entry.handle
                    raw_uma = float(getattr(h, "paused_gpu_uma_mib", 0.0) or 0.0) if h is not None else 0.0
                    measured_uma = raw_uma if (math.isfinite(raw_uma) and raw_uma > 0.0) else 0.0
                    unpaused_snap = dataclasses.replace(
                        entry.job,
                        state=JobState.RUNNING,
                        node_id=self._node_id,
                        paused=False,
                        paused_gpu_uma_mib=measured_uma,
                        pause_requested=False,
                        cancel_requested=False,
                    )
                    ctx_snaps = _snapshot_resident_context(exclude_job_id=entry.job.job_id)
                    if find_gpu_pause_preemption_candidates(
                        [unpaused_snap, *ctx_snaps],
                        queued_jobs,
                        node_id=self._node_id,
                        node=local_node,
                        now=now_ts,
                        queues=queues_map,
                    ):
                        continue
                    # If measured residual after pause exceeded declared mem_gb and blocked a
                    # waiter that would otherwise re-trigger Step A, back off before re-pausing.
                    if (
                        measured_uma > 0.0
                        and (measured_uma / 1024.0) > max(0.0, float(entry.job.mem_gb or 0.0)) + 1e-9
                        and find_gpu_pause_preemption_candidates(
                            [dataclasses.replace(unpaused_snap, paused_gpu_uma_mib=0.0), *ctx_snaps],
                            queued_jobs,
                            node_id=self._node_id,
                            node=local_node,
                            now=now_ts,
                            queues=queues_map,
                        )
                    ):
                        uma_overflow_resume = True
                if self._resume_entry_if_eligible(entry, clear_preempt=True) and uma_overflow_resume:
                    with self._state_lock:
                        strikes = entry.preempt_backoff_strikes
                        backoff_sec = 2.0 * (2 ** min(strikes, 4))
                        entry.preempt_backoff_strikes = min(strikes + 1, 5)
                        entry.preempt_cooldown_until = time.monotonic() + backoff_sec
                        entry.preempt_last_waiter_sig = waiter_sig

    def _sync_headroom_cpu_pause(self, *, telemetry: NodeTelemetry) -> bool:
        """Cooperatively pause untimed ``pausable=True`` CPU jobs for eligible HEADROOM GPU benches, and auto-resume once clear."""
        now_mono = time.monotonic()
        with self._state_lock:
            all_unpaused_cpu_pausable: list[_ActiveJob] = []
            paused_cpu_resumable: list[_ActiveJob] = []
            all_running_entries: list[_ActiveJob] = []
            for entry in self._active_jobs.values():
                if entry.phase == "finishing":
                    continue
                if entry.cancel_requested or entry.preempt_requested or entry.fencing_aborted:
                    continue
                handle = entry.handle
                is_paused_h = bool(handle is not None and getattr(handle, "is_paused", False))
                all_running_entries.append(entry)
                if entry.job.workload_class not in CPU_WORKLOAD_CLASSES:
                    continue
                if handle is None or not handle.is_running:
                    continue
                if not is_paused_h:
                    if (
                        entry.job.pausable
                        and not entry.uses_legacy_lock
                        and entry.job.quiesce in (QuiesceMode.NONE, QuiesceMode.SOFT)
                    ):
                        all_unpaused_cpu_pausable.append(entry)
                else:
                    if (
                        not entry.user_paused
                        and not entry.pressure_paused
                        and not entry.strict_paused
                        and (entry.preempt_paused or entry.resume_pending)
                    ):
                        paused_cpu_resumable.append(entry)

        if not all_unpaused_cpu_pausable and not paused_cpu_resumable:
            return False

        from .scheduler import find_headroom_cpu_pause_candidates

        list_jobs_fn = getattr(self._client, "list_jobs", None)
        queued_jobs: list[JobRecord] = []
        if callable(list_jobs_fn):
            try:
                queued_jobs = list(
                    list_jobs_fn(
                        state=str(JobState.QUEUED),
                        include_terminal=False,
                        limit=100,
                    )
                )
            except Exception:
                return False

        queues_map: dict[str, QueueConfig] | None = None
        list_queues_fn = getattr(self._client, "list_queues", None)
        if callable(list_queues_fn):
            try:
                queues_map = {q.name: q for q in list_queues_fn()}
            except Exception:
                queues_map = None

        now_ts = time.time()
        waiter_sig = tuple(
            sorted(
                q.job_id
                for q in queued_jobs
                if q.state == JobState.QUEUED
                and _is_headroom_gpu_job(q)
                and (q.not_before is None or float(q.not_before) <= now_ts)
            )
        )
        with self._state_lock:
            local_node = NodeRecord(
                node_id=self._node_id,
                caps=self._caps,
                config=self._node_config,
                status="online",
                telemetry=telemetry,
                reserved_strict_job_id=self._reserving_strict_job_id,
            )
            cooldown_excluded_ids: list[str] = []
            for entry in all_unpaused_cpu_pausable:
                if entry.preempt_backoff_strikes > 0 and waiter_sig != entry.preempt_last_waiter_sig:
                    entry.preempt_backoff_strikes = 0
                    entry.preempt_cooldown_until = 0.0
                if now_mono < entry.preempt_cooldown_until:
                    cooldown_excluded_ids.append(entry.job.job_id)

        def _snapshot_running_records() -> list[JobRecord]:
            snaps: list[JobRecord] = []
            for other in all_running_entries:
                h = other.handle
                is_other_paused = bool(h is not None and getattr(h, "is_paused", False))
                raw_uma = (
                    float(getattr(h, "paused_gpu_uma_mib", 0.0) or 0.0)
                    if (h is not None and other.job.workload_class in GPU_WORKLOAD_CLASSES)
                    else 0.0
                )
                uma_mib = raw_uma if (is_other_paused and math.isfinite(raw_uma) and raw_uma > 0.0) else 0.0
                snaps.append(
                    dataclasses.replace(
                        other.job,
                        state=JobState.RUNNING,
                        node_id=self._node_id,
                        paused=is_other_paused,
                        paused_gpu_uma_mib=uma_mib,
                        pause_requested=bool(other.user_paused),
                        cancel_requested=bool(other.cancel_requested),
                        preempt_requested=bool(other.preempt_requested),
                    )
                )
            return snaps

        paused_any = False
        # Step A: cooperatively pause untimed pausable=True CPU jobs (all-or-nothing)
        # iff an eligible HEADROOM GPU bench would be selected immediately after pause.
        if all_unpaused_cpu_pausable and waiter_sig:
            entry_by_id = {e.job.job_id: e for e in all_unpaused_cpu_pausable}
            running_snaps = _snapshot_running_records()
            candidates = find_headroom_cpu_pause_candidates(
                local_node,
                running_snaps,
                queued_jobs,
                queues=queues_map,
                now=now_ts,
                policy=self._policy,
                exclude_job_ids=cooldown_excluded_ids,
            )
            if candidates:
                newly_paused: list[_ActiveJob] = []
                pause_failed_still_running = False
                for cand in candidates:
                    target_entry = entry_by_id.get(cand.job_id)
                    if target_entry is None:
                        continue
                    if self._pause_entry(target_entry, reason="preempt"):
                        newly_paused.append(target_entry)
                    else:
                        h_chk = target_entry.handle
                        if h_chk is not None and h_chk.is_running and not bool(getattr(h_chk, "is_paused", False)):
                            pause_failed_still_running = True
                            break
                if pause_failed_still_running:
                    for p_entry in newly_paused:
                        with self._state_lock:
                            strikes = p_entry.preempt_backoff_strikes
                            backoff_sec = 2.0 * (2 ** min(strikes, 4))
                            p_entry.preempt_backoff_strikes = min(strikes + 1, 5)
                            p_entry.preempt_cooldown_until = time.monotonic() + backoff_sec
                            p_entry.preempt_last_waiter_sig = waiter_sig
                        self._resume_entry_if_eligible(p_entry, clear_preempt=True)
                elif newly_paused:
                    paused_any = True
                    with self._state_lock:
                        for p_entry in newly_paused:
                            p_entry.preempt_last_waiter_sig = waiter_sig

        # Step B: auto-resume preempt-paused or resume-pending CPU jobs once no HEADROOM
        # GPU job is active and no eligible HEADROOM GPU waiter would claim next.
        # Skip Step B when Step A paused jobs on this tick (local_node telemetry is pre-pause).
        if paused_cpu_resumable and not paused_any:
            eff_queues: Mapping[str, QueueConfig] = (
                queues_map
                if queues_map is not None
                else {q.queue: QueueConfig(name=q.queue) for q in queued_jobs}
            )
            running_snaps_now = _snapshot_running_records() if (queued_jobs and waiter_sig) else []
            headroom_waiter_claimable_prio: int | None = None
            if waiter_sig and running_snaps_now:
                sel_now = self._policy.select_next_job(
                    local_node,
                    eff_queues,
                    queued_jobs,
                    running_snaps_now,
                    running_snaps_now,
                    now_ts,
                )
                if sel_now.selected_job is not None and _is_headroom_gpu_job(sel_now.selected_job):
                    headroom_waiter_claimable_prio = (
                        int(sel_now.score.effective_priority)
                        if sel_now.score is not None
                        else int(sel_now.selected_job.priority)
                    )

            eligible_resumable: list[tuple[_ActiveJob, bool]] = []
            for entry in paused_cpu_resumable:
                with self._state_lock:
                    if (
                        self._kernel_memory_pressured
                        or self._kernel_memory_critical
                        or self._has_active_headroom_gpu_job_locked(entry.job.job_id)
                    ):
                        continue
                    eligible_resumable.append((entry, bool(entry.preempt_paused)))

            any_outranks_waiter = any(
                is_preempt
                and headroom_waiter_claimable_prio is not None
                and headroom_waiter_claimable_prio > int(entry.job.priority)
                for entry, is_preempt in eligible_resumable
            )
            should_resume_all = any(
                (not is_preempt)
                or headroom_waiter_claimable_prio is None
                or headroom_waiter_claimable_prio > int(entry.job.priority)
                for entry, is_preempt in eligible_resumable
            )
            if should_resume_all:
                apply_waiter_backoff = bool(
                    waiter_sig
                    and headroom_waiter_claimable_prio is None
                    and not any_outranks_waiter
                )
                for entry, is_preempt in eligible_resumable:
                    if self._resume_entry_if_eligible(entry, clear_preempt=True):
                        if is_preempt and apply_waiter_backoff:
                            with self._state_lock:
                                strikes = entry.preempt_backoff_strikes
                                backoff_sec = 2.0 * (2 ** min(strikes, 4))
                                entry.preempt_backoff_strikes = min(strikes + 1, 5)
                                entry.preempt_cooldown_until = time.monotonic() + backoff_sec
                                entry.preempt_last_waiter_sig = waiter_sig

        return paused_any

    def _burden_loop(self) -> None:
        consecutive_failures = 0
        last_warn_mono: float | None = None
        warn_interval_sec = 60.0
        while not self._stop_event.is_set():
            with self._burden_cv:
                if not self._burden_wake_requested and not self._stop_event.is_set():
                    self._burden_cv.wait(timeout=self._config.burden_interval_sec)
                self._burden_wake_requested = False
            if self._stop_event.is_set():
                break
            try:
                with self._state_lock:
                    hb_epoch = self._heartbeat_epoch
                assessment, telemetry = self._sample_and_assess_burden(
                    force_quiescence_scan=True,
                    allow_flock_holder_probe=True,
                )
                with self._state_lock:
                    monitored_running = [
                        e
                        for e in self._active_jobs.values()
                        if e.phase == "running"
                        and (
                            _is_strict_job(e.job)
                            or _is_timed_non_strict_job(e.job)
                            or e.quiesce_degraded
                        )
                    ]
                    cltm_thresh_now = float(self._node_config.cltm_clamp_threshold)
                newly_contended_entries: list[_ActiveJob] = []
                for s_entry in monitored_running:
                    is_gpu_job = s_entry.job.workload_class in GPU_WORKLOAD_CLASSES
                    is_strict_entry = _is_strict_job(s_entry.job)
                    # fs-k8ad: Never fire mid-run contender sampling on total device AGX util
                    # driven by a managed GPU job itself; only trigger on external process
                    # contenders (contender_count > 0) or external AGX util when zero managed
                    # GPU jobs are active (e.g. a timed strict/paired CPU benchmark).
                    external_agx_during = (
                        not is_gpu_job
                        and int(telemetry.active_gpu_slots) == 0
                        and assessment.telemetry.agx_device_util_pct is not None
                        and float(assessment.telemetry.agx_device_util_pct) >= STRICT_MAX_AGX_UTIL_PCT
                    )
                    cur_contender_cnt = int(assessment.quiescence.contender_count)
                    cur_cltm = (
                        float(assessment.telemetry.gpu_cltm_clamped_frac)
                        if assessment.telemetry.gpu_cltm_clamped_frac is not None
                        else None
                    )
                    is_contended_tick = cur_contender_cnt > 0 or external_agx_during
                    coexec_cpu_now = 0
                    coexec_mem_now = 0
                    if _is_headroom_gpu_job(s_entry.job):
                        snap_during = self._snapshot_managed_state(exclude_job_id=s_entry.job.job_id)
                        coexec_cpu_now = int(snap_during.get("active_cpu", 0) or 0)
                        coexec_mem_now = int(snap_during.get("active_mem", 0) or 0)
                    became_contended = False
                    tick_idx = 0
                    with self._state_lock:
                        s_entry.during_total_ticks += 1
                        tick_idx = s_entry.during_total_ticks
                        if coexec_cpu_now > s_entry.managed_coexec_cpu_jobs:
                            s_entry.managed_coexec_cpu_jobs = coexec_cpu_now
                        if coexec_mem_now > s_entry.managed_coexec_mem_jobs:
                            s_entry.managed_coexec_mem_jobs = coexec_mem_now
                        if cur_contender_cnt > s_entry.max_during_contender_count:
                            s_entry.max_during_contender_count = cur_contender_cnt
                        if cur_cltm is not None:
                            if (
                                s_entry.max_during_cltm_frac is None
                                or cur_cltm > s_entry.max_during_cltm_frac
                            ):
                                s_entry.max_during_cltm_frac = cur_cltm
                            if cur_cltm > cltm_thresh_now:
                                s_entry.during_cltm_clamped_ticks += 1
                        if external_agx_during:
                            s_entry.during_external_agx_ticks += 1
                        if is_contended_tick:
                            s_entry.during_contended_ticks += 1
                            s_entry.during_consec_contended += 1
                            if s_entry.during_consec_contended > s_entry.during_max_consec_contended:
                                s_entry.during_max_consec_contended = s_entry.during_consec_contended
                            if assessment.quiescence.contenders:
                                for c in assessment.quiescence.contenders:
                                    cat = getattr(c, "category", None)
                                    if isinstance(cat, str) and cat.strip():
                                        s_entry.midrun_contender_categories.add(cat.strip())
                            if external_agx_during:
                                s_entry.midrun_contender_categories.add("external_agx")
                            if is_strict_entry and not s_entry.contended_midrun and (
                                s_entry.during_max_consec_contended >= 2
                                or (
                                    s_entry.during_contended_ticks >= 2
                                    and s_entry.during_total_ticks > 0
                                    and (s_entry.during_contended_ticks / s_entry.during_total_ticks) >= 0.05
                                )
                            ):
                                s_entry.contended_midrun = True
                                became_contended = True
                        else:
                            s_entry.during_consec_contended = 0
                    if is_contended_tick:
                        self._record_contender_sample(
                            s_entry,
                            sample=assessment.telemetry,
                            q_report=assessment.quiescence,
                            phase_label="during",
                            tick_index=tick_idx,
                            external_agx=external_agx_during,
                        )
                    if became_contended and not s_entry.fencing_aborted:
                        newly_contended_entries.append(s_entry)
                for c_entry in newly_contended_entries:
                    try:
                        liveness_kw = self._heartbeat_liveness_kwargs(c_entry)
                        if liveness_kw.get("contended_midrun"):
                            res_mid = self._client.heartbeat_job(
                                c_entry.job.job_id,
                                self._node_id,
                                c_entry.fencing_token,
                                lease_ttl_sec=self._config.lease_ttl_sec,
                                **liveness_kw,
                            )
                            self._apply_heartbeat_timeout(c_entry, res_mid)
                    except (FencingAbortError, NotFoundError):
                        self._trigger_job_abort(c_entry, fencing=True)
                    except Exception:
                        pass
                self._sync_legacy_queue_ticket(
                    assessment=assessment,
                    snap=self._snapshot_managed_state(),
                    external_flock=bool(telemetry.external_flock_held),
                )
                # PGID fork-straggler guard: re-apply demotion to newly forked grandchildren.
                self._sync_soft_demotion(reapply_for_stragglers=True)
                # Periodically retry CPU jobs whose resume was deferred (e.g. post-pressure).
                with self._state_lock:
                    pending_cpu_resumes = (
                        [
                            e
                            for e in self._active_jobs.values()
                            if e.resume_pending
                            and e.job.workload_class not in GPU_WORKLOAD_CLASSES
                            and not e.user_paused
                            and not e.strict_paused
                            and not e.preempt_paused
                            and not e.pressure_paused
                        ]
                        if (not self._kernel_memory_pressured and not self._kernel_memory_critical)
                        else []
                    )
                for p_entry in pending_cpu_resumes:
                    self._resume_entry_if_eligible(p_entry)
                rec: NodeRecord | None = None
                stale_tick = False
                with self._heartbeat_send_lock:
                    with self._state_lock:
                        stale_tick = self._heartbeat_epoch != hb_epoch
                    if not stale_tick:
                        try:
                            rec = self._client.heartbeat_node(self._node_id, telemetry)
                        except NotFoundError:
                            if not self._shutdown_requested and not self._stop_event.is_set():
                                self._register_once(telemetry=telemetry)
                if rec is not None:
                    self._apply_node_record(rec)
                if stale_tick:
                    continue
                if not self._shutdown_requested and not self._stop_event.is_set():
                    try:
                        self.refresh_cached_weights(telemetry=telemetry)
                    except Exception:
                        logger.debug(
                            "WorkerAgent(%s) periodic cached-weight refresh failed",
                            self._node_id,
                            exc_info=True,
                        )
                    if (
                        self._config.work_gc_interval_sec > 0.0
                        and (time.monotonic() - self._last_work_gc_mono)
                        >= self._config.work_gc_interval_sec
                    ):
                        try:
                            self.gc_orphaned_workdirs()
                        except Exception:
                            logger.debug(
                                "WorkerAgent(%s) periodic workdir GC failed",
                                self._node_id,
                                exc_info=True,
                            )
                        self._last_work_gc_mono = time.monotonic()
                if consecutive_failures >= 3:
                    msg = (
                        f"[fast-worker] node {self._node_id}: coordinator heartbeat recovered "
                        f"after {consecutive_failures} consecutive failure(s)\n"
                    )
                    logger.warning(msg.strip())
                    try:
                        sys.stderr.write(msg)
                        sys.stderr.flush()
                    except OSError:
                        pass
                consecutive_failures = 0
                last_warn_mono = None
            except Exception as exc:
                consecutive_failures += 1
                logger.debug("WorkerAgent(%s) burden heartbeat tick failed", self._node_id, exc_info=True)
                if (
                    consecutive_failures >= self._config.bonjour_failover_threshold
                    and _is_transport_error(exc)
                    and not self._stop_event.is_set()
                ):
                    if self._try_bonjour_rebind(
                        reason=f"heartbeat_fail_{consecutive_failures}x"
                    ):
                        self._wake_burden_loop()
                now_mono = time.monotonic()
                should_warn = consecutive_failures == 3 or (
                    consecutive_failures > 3
                    and last_warn_mono is not None
                    and (now_mono - last_warn_mono) >= warn_interval_sec
                )
                if should_warn and not self._stop_event.is_set():
                    last_warn_mono = now_mono
                    err_text = str(exc)
                    hint = ""
                    low_err = err_text.lower()
                    is_ehostunreach = (
                        getattr(exc, "errno", None) == 65
                        or "errno 65" in low_err
                        or "no route to host" in low_err
                    )
                    if sys.platform == "darwin" and is_ehostunreach:
                        hint = (
                            " (macOS Local Network Privacy blocks user LaunchAgents/orphaned "
                            "Python on LAN; use Tailscale or run inside Terminal/tmux)"
                        )
                    msg = (
                        f"[fast-worker] WARNING: node {self._node_id} heartbeat failed "
                        f"({consecutive_failures}x): {type(exc).__name__}: {err_text}{hint}\n"
                    )
                    logger.warning(msg.strip())
                    try:
                        sys.stderr.write(msg)
                        sys.stderr.flush()
                    except OSError:
                        pass

    # -----------------------------------------------------------------------
    # Pull Claim Loop & Strict Reservation State Machine
    # -----------------------------------------------------------------------

    def _release_unspawned_job(self, job: JobRecord, *, reason: str) -> None:
        try:
            self._client.release_job(
                job.job_id,
                self._node_id,
                int(job.fencing_token),
                reason=reason,
            )
        except Exception:
            logger.debug(
                "WorkerAgent(%s) release_job(%s, reason=%s) failed",
                self._node_id,
                job.job_id,
                reason,
                exc_info=True,
            )

    def _claim_loop(self) -> None:
        transient_backoff = self._config.claim_poll_sec
        while not self._stop_event.is_set() and not self._shutdown_requested:
            if self._resident:
                self._resident.yield_if_requested()
            with self._state_lock:
                if self._stop_event.is_set() or self._shutdown_requested:
                    break
                draining_now = bool(
                    self._draining or self._update_draining or self._drain_event.is_set()
                )
                if (
                    draining_now
                    or self._reserving_strict_job_id is not None
                    or bool(self._gpu_resuming_job_ids)
                    or self._kernel_memory_critical
                ):
                    if not draining_now:
                        self._state_cv.wait(timeout=min(self._config.claim_poll_sec, 0.25))
                        continue
            if draining_now:
                self._resume_preempt_paused_jobs(clear_preempt=True)
                self._wait_poll(min(self._config.claim_poll_sec, 0.25))
                continue

            try:
                self._sync_gpu_pause_preemption()
            except Exception:
                logger.debug(
                    "WorkerAgent(%s) gpu pause preemption check failed",
                    self._node_id,
                    exc_info=True,
                )

            with self._state_lock:
                used_idle_yield = time.monotonic() < self._strict_idle_yield_until
            try:
                assessment, telemetry = self._sample_and_assess_burden(
                    force_quiescence_scan=False,
                    allow_flock_holder_probe=False,
                )
            except Exception:
                self._wait_poll(self._config.claim_poll_sec)
                continue

            if self._resident and (
                telemetry.free_uma_gb is None or telemetry.vm_pressure != "normal"
                or telemetry.thermal_state == "critical"
                or not self._resident_swap_delta_ok(telemetry.swap_delta_10s_mib)
                or assessment.burden_state in ("pressured", "draining")
            ):
                self._resident.retire(force=True)
            # Hard stop on DRAINING or CRITICAL pressure (running jobs remain untouched).
            # Under soft PRESSURED, defer to coordinator scheduler.py as the single policy
            # authority (which decouples non-strict/non-HEADROOM CPU/mem_heavy from GPU-only
            # CLTM clamping, allows urgent priority<0 non-strict GPU/ANE overrides, and blocks
            # priority>=0 GPU/ANE, HEADROOM, and strict jobs consistent with `status --why`).
            with self._state_lock:
                kernel_mem_crit = self._kernel_memory_critical
            is_critical_pressure = (
                kernel_mem_crit
                or (telemetry.vm_pressure or "").lower() == "critical"
                or (telemetry.thermal_state or "").lower() == "critical"
            )
            if (
                assessment.burden_state == "draining"
                or kernel_mem_crit
                or (assessment.burden_state == "pressured" and is_critical_pressure)
            ):
                self._wait_poll(self._config.claim_poll_sec)
                continue

            try:
                if self._sync_headroom_cpu_pause(telemetry=telemetry):
                    # Advance probe CPU tick baseline past SIGSTOP and wait >= 3 kernel
                    # 100 Hz ticks so the delta reflects post-pause idle cores instead of
                    # reusing stale pre-pause _last_cpu_util_pct (d_total == 0 < 10 ms).
                    try:
                        self._probe.sample_burden()
                    except Exception:
                        pass
                    settle_sec = float(
                        getattr(
                            self,
                            "_post_pause_cpu_sample_window_sec",
                            _POST_PAUSE_CPU_SAMPLE_WINDOW_SEC,
                        )
                    )
                    if settle_sec > 0.0:
                        self._stop_event.wait(timeout=settle_sec)
                    if not (self._stop_event.is_set() or self._shutdown_requested):
                        assessment, telemetry = self._sample_and_assess_burden(
                            force_quiescence_scan=False,
                            allow_flock_holder_probe=False,
                        )
            except Exception:
                logger.debug(
                    "WorkerAgent(%s) headroom cpu pause sync failed",
                    self._node_id,
                    exc_info=True,
                )

            with self._state_lock:
                if (
                    self._stop_event.is_set()
                    or self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._draining
                    or self._update_draining
                    or self._reserving_strict_job_id is not None
                    or bool(self._gpu_resuming_job_ids)
                    or self._kernel_memory_critical
                ):
                    continue
                self._gpu_claim_in_flight = True
                self._claim_in_flight = True

            claim: ClaimResult | None = None
            claim_action = "none"
            enter_strict_job_id: str | None = None
            aborted_strict_for_update = False
            try:
                try:
                    claim_started = time.monotonic()
                    claim = self._client.claim_job(
                        self._node_id,
                        lease_ttl_sec=self._config.lease_ttl_sec,
                        telemetry=telemetry,
                        **({"protected_fingerprint": self._code_fingerprint} if self._caps.protected_placement else {}),
                    )
                    transient_backoff = self._config.claim_poll_sec
                except NotFoundError:
                    if not self._shutdown_requested and not self._stop_event.is_set():
                        try:
                            self._register_once(telemetry=telemetry)
                        except Exception:
                            pass
                    claim_action = "retry_notfound"
                except Exception:
                    logger.debug("WorkerAgent(%s) claim_job failed", self._node_id, exc_info=True)
                    claim_action = "retry_transient"

                if claim is not None and claim.job is not None:
                    with self._state_lock:
                        stopping_now = bool(
                            self._shutdown_requested
                            or self._drain_event.is_set()
                            or self._stop_event.is_set()
                        )
                        update_draining_now = bool(self._update_draining)
                    if stopping_now:
                        self._release_unspawned_job(claim.job, reason="agent_shutdown")
                        claim_action = "break"
                    elif update_draining_now:
                        self._release_unspawned_job(claim.job, reason="update_drain")
                        claim_action = "update_draining"
                    else:
                        try:
                            spawned_entry = self._spawn_job(
                                claim.job,
                                skip_strict_precheck=False,
                                claim_started=claim_started,
                            )
                            claim_action = "spawned" if spawned_entry is not None else "released"
                        except Exception:
                            logger.debug(
                                "WorkerAgent(%s) spawn_job(%s) failed",
                                self._node_id,
                                claim.job.job_id,
                                exc_info=True,
                            )
                            self._release_unspawned_job(claim.job, reason="spawn_error")
                            claim_action = "retry_spawn"
            finally:
                with self._state_lock:
                    if claim is not None and not claim.needs_strict_drain:
                        if (
                            used_idle_yield
                            and telemetry.burden_state == BurdenState.CONTENDED_EXTERNAL
                            and float(self._node_config.strict_reserve_yield_sec) > 0.0
                        ):
                            self._strict_idle_yield_until = 0.0
                            self._strict_contended_until = 0.0
                        self._strict_idle_wait_job_id = None
                        self._strict_idle_wait_started_mono = None
                    if (
                        claim_action == "none"
                        and claim is not None
                        and claim.job is None
                        and claim.needs_strict_drain
                        and claim.reserved_job_id
                    ):
                        if (
                            self._shutdown_requested
                            or self._drain_event.is_set()
                            or self._stop_event.is_set()
                        ):
                            claim_action = "break"
                        elif self._draining or self._update_draining:
                            aborted_strict_for_update = bool(self._update_draining)
                            claim_action = "update_draining"
                        else:
                            enter_strict_job_id = claim.reserved_job_id
                            self._reserving_strict_job_id = enter_strict_job_id
                            self._reservation_confirmed_by_coordinator = (
                                self._coordinator_reserved_strict_job_id == enter_strict_job_id
                            )
                    self._gpu_claim_in_flight = False
                    self._claim_in_flight = False
                    self._state_cv.notify_all()

            if claim_action == "break":
                break
            if claim_action == "update_draining":
                if aborted_strict_for_update:
                    self._push_status_heartbeat(override_state=BurdenState.DRAINING)
                self._resume_preempt_paused_jobs(clear_preempt=True)
                self._wait_poll(min(self._config.claim_poll_sec, 0.25))
                continue
            if claim_action == "released":
                self._wait_poll(min(self._config.claim_poll_sec, 0.25))
                continue
            if claim_action == "retry_notfound":
                self._resume_preempt_paused_cpu_jobs(clear_preempt=False)
                self._wait_poll(self._config.claim_poll_sec)
                continue
            if claim_action == "retry_transient":
                self._resume_preempt_paused_cpu_jobs(clear_preempt=False)
                self._wait_poll(transient_backoff)
                transient_backoff = min(2.0, max(self._config.claim_poll_sec, transient_backoff * 1.5))
                continue
            if claim_action == "retry_spawn":
                self._resume_preempt_paused_cpu_jobs(clear_preempt=False)
                self._wait_poll(transient_backoff)
                continue
            if claim_action == "spawned":
                assert claim is not None and claim.job is not None
                if _is_headroom_gpu_job(claim.job) or claim.job.workload_class in GPU_WORKLOAD_CLASSES:
                    with self._state_lock:
                        for entry in self._active_jobs.values():
                            if not entry.preempt_paused:
                                continue
                            if (
                                _is_headroom_gpu_job(claim.job)
                                and entry.job.workload_class in CPU_WORKLOAD_CLASSES
                            ):
                                # Defer clearing preempt_backoff_strikes until pre-spawn passes
                                # and the HEADROOM GPU bench reaches phase == "running".
                                entry.preempt_unclaimed_ticks = 0
                            elif (
                                claim.job.workload_class in GPU_WORKLOAD_CLASSES
                                and entry.job.workload_class in GPU_WORKLOAD_CLASSES
                            ):
                                entry.preempt_unclaimed_ticks = 0
                                entry.preempt_backoff_strikes = 0
                if not _is_headroom_gpu_job(claim.job):
                    self._resume_preempt_paused_cpu_jobs(clear_preempt=False)
                continue

            assert claim is not None
            if enter_strict_job_id is not None:
                self._execute_strict_reservation(enter_strict_job_id)
                continue

            # If a gpu_pausable GPU job or pausable CPU job was preempt-paused for a
            # waiter that the coordinator cannot actually claim on this node, release it
            # back to running after 2 unclaimed polls with exponential backoff.
            unclaimed_to_resume: list[tuple[_ActiveJob, bool]] = []
            with self._state_lock:
                if not self._kernel_memory_pressured and not self._kernel_memory_critical:
                    for entry in self._active_jobs.values():
                        if not (
                            (entry.preempt_paused or entry.resume_pending)
                            and not entry.user_paused
                            and not entry.pressure_paused
                            and not entry.strict_paused
                            and entry.handle is not None
                            and entry.handle.is_running
                            and bool(getattr(entry.handle, "is_paused", False))
                        ):
                            continue
                        is_gpu_ent = entry.job.workload_class in GPU_WORKLOAD_CLASSES
                        is_cpu_ent = entry.job.workload_class in CPU_WORKLOAD_CLASSES
                        is_mem_ent = entry.job.workload_class in MEM_WORKLOAD_CLASSES
                        if is_gpu_ent and not self._has_other_active_gpu_job_locked(entry.job.job_id):
                            entry.preempt_unclaimed_ticks += 1
                            if entry.preempt_unclaimed_ticks >= 2:
                                strikes = entry.preempt_backoff_strikes
                                backoff_sec = 2.0 * (2 ** min(strikes, 4))
                                entry.preempt_backoff_strikes = min(strikes + 1, 5)
                                entry.preempt_cooldown_until = time.monotonic() + backoff_sec
                                unclaimed_to_resume.append((entry, True))
                        elif (is_cpu_ent or is_mem_ent) and not self._has_active_headroom_gpu_job_locked(entry.job.job_id):
                            if is_cpu_ent and entry.preempt_paused:
                                entry.preempt_unclaimed_ticks += 1
                                if entry.preempt_unclaimed_ticks >= 2:
                                    strikes = entry.preempt_backoff_strikes
                                    backoff_sec = 2.0 * (2 ** min(strikes, 4))
                                    entry.preempt_backoff_strikes = min(strikes + 1, 5)
                                    entry.preempt_cooldown_until = time.monotonic() + backoff_sec
                                    unclaimed_to_resume.append((entry, True))
                            elif entry.resume_pending and not entry.preempt_paused:
                                unclaimed_to_resume.append((entry, False))
            for entry, clear_pre in unclaimed_to_resume:
                self._resume_entry_if_eligible(entry, clear_preempt=clear_pre)

            sleep_sec = min(self._config.claim_poll_sec, max(0.02, float(claim.retry_after_sec)))
            self._wait_poll(sleep_sec)

    def _wait_poll(self, timeout_sec: float) -> None:
        with self._state_lock:
            if not self._stop_event.is_set() and not self._shutdown_requested:
                self._state_cv.wait(timeout=max(0.01, float(timeout_sec)))

    @staticmethod
    def _required_free_mem_gb(job: JobRecord) -> float:
        return max(float(job.min_free_mem_gb), float(job.mem_gb))

    def _fetch_job_min_free_mem_gb(self, job_id: str) -> float | None:
        try:
            rec = self._client.get_job(job_id)
            return self._required_free_mem_gb(rec)
        except Exception:
            return None

    def _run_eviction(
        self,
        urls: Sequence[str],
        *,
        timeout_sec: float,
        abort_event: threading.Event | None = None,
        wait_if_busy: bool = True,
    ) -> tuple[bool, list[str]]:
        if not urls:
            return True, []
        evictor = self._evictor
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        evicted_servers: list[str] = []
        terminal_reasons = frozenset(
            {
                "http_error",
                "invalid_url",
                "invalid_response",
                "server_unreachable",
                "timeout",
            }
        )

        def _is_aborted() -> bool:
            return (
                self._stop_event.is_set()
                or self._drain_event.is_set()
                or self._shutdown_requested
                or (abort_event is not None and abort_event.is_set())
            )

        def _classify_item(item: Any, fallback_url: str) -> tuple[str, str]:
            """Return (status, url) where status is 'unloaded' | 'not_running' | 'retry' | 'fail'."""
            if isinstance(item, EvictionResult):
                state_upper = (item.state or "").strip().upper()
                url_str = item.url or fallback_url
                if item.ok and state_upper == "UNLOADED":
                    return "unloaded", url_str
                if item.ok and state_upper == "UNREACHABLE" and item.reason == "server_not_running":
                    return "not_running", url_str
                if item.reason in terminal_reasons:
                    return "fail", url_str
                if (
                    item.active_requests > 0
                    or item.reason in ("server_busy", "eviction_incomplete")
                    or (state_upper not in ("UNLOADED", "UNREACHABLE", "UNKNOWN"))
                ):
                    return "retry", url_str
                return "fail", url_str
            if isinstance(item, dict):
                lc = item.get("lifecycle") if isinstance(item.get("lifecycle"), dict) else item
                state_upper = str(lc.get("state", "")).strip().upper()
                url_str = str(item.get("url") or fallback_url)
                if state_upper == "UNLOADED":
                    return "unloaded", url_str
                active_reqs = int(lc.get("active_requests", 0) or 0)
                if active_reqs > 0 or state_upper in ("LOADED", "LOADING", "BUSY", "EVICTING"):
                    return "retry", url_str
                return "fail", url_str
            return "fail", fallback_url

        # Prefer per-URL evict() so busy retries honor the shared deadline & wake quickly on abort.
        if hasattr(evictor, "evict") and callable(evictor.evict):
            all_ok = True
            for url in urls:
                backoff = 0.05
                while True:
                    if _is_aborted():
                        return False, evicted_servers
                    remaining = max(0.05, deadline - time.monotonic())
                    slice_timeout = min(remaining, 1.0)
                    try:
                        try:
                            if not wait_if_busy:
                                try:
                                    item = evictor.evict(
                                        url, timeout_sec=slice_timeout, wait_if_busy=False
                                    )
                                except TypeError:
                                    item = evictor.evict(url, timeout_sec=slice_timeout)
                            else:
                                item = evictor.evict(url, timeout_sec=slice_timeout)
                        except TypeError:
                            item = evictor.evict(url)
                    except Exception:
                        logger.debug("WorkerAgent(%s) evictor raised", self._node_id, exc_info=True)
                        if not wait_if_busy:
                            all_ok = False
                            break
                        return False, evicted_servers

                    status, resolved_url = _classify_item(item, str(url))
                    if status == "unloaded":
                        evicted_servers.append(resolved_url)
                        break
                    if status == "not_running":
                        break
                    if status == "fail":
                        if not wait_if_busy:
                            all_ok = False
                            break
                        return False, evicted_servers
                    if not wait_if_busy:
                        all_ok = False
                        break
                    if _is_aborted():
                        return False, evicted_servers
                    rem_after = deadline - time.monotonic()
                    if rem_after <= 0.0:
                        return False, evicted_servers
                    wait_for = min(backoff, rem_after)
                    if abort_event is not None:
                        if abort_event.wait(timeout=min(wait_for, 0.1)):
                            return False, evicted_servers
                    else:
                        self._wait_poll(wait_for)
                    backoff = min(0.5, backoff * 1.5)
            return all_ok, evicted_servers

        if _is_aborted():
            return False, []

        try:
            if hasattr(evictor, "evict_all") and callable(evictor.evict_all):
                if not wait_if_busy:
                    try:
                        raw_results = list(
                            evictor.evict_all(
                                urls,
                                timeout_sec=max(0.05, float(timeout_sec)),
                                wait_if_busy=False,
                            )
                        )
                    except TypeError:
                        raw_results = list(
                            evictor.evict_all(urls, timeout_sec=max(0.05, float(timeout_sec)))
                        )
                else:
                    raw_results = list(
                        evictor.evict_all(urls, timeout_sec=max(0.05, float(timeout_sec)))
                    )
            elif callable(evictor):
                res = evictor(urls)
                raw_results = list(res) if isinstance(res, (list, tuple)) else [res]
            else:
                return False, []
        except Exception:
            logger.debug("WorkerAgent(%s) evictor raised", self._node_id, exc_info=True)
            return False, []

        all_ok = True
        for idx, item in enumerate(raw_results):
            fallback_url = str(urls[idx]) if idx < len(urls) else ""
            status, resolved_url = _classify_item(item, fallback_url)
            if status == "unloaded":
                evicted_servers.append(resolved_url)
            elif status == "not_running":
                continue
            else:
                if not wait_if_busy:
                    all_ok = False
                    continue
                return False, evicted_servers
        return all_ok, evicted_servers

    def _is_pure_cltm_cooldown(
        self,
        assessment: BurdenAssessment | None,
        telemetry: NodeTelemetry | None,
    ) -> bool:
        """True when strict quiescence is waiting solely on non-critical GPU CLTM cooldown."""
        if assessment is None or telemetry is None:
            return False
        if assessment.burden_state != "pressured":
            return False
        non_res = [r for r in assessment.reasons if r != "reserving_strict"]
        if len(non_res) != 1 or not non_res[0].startswith("gpu_cltm_clamped:"):
            return False
        if not assessment.quiescence.quiescent:
            return False
        if bool(telemetry.external_flock_held) or int(telemetry.external_contenders) > 0:
            return False
        thresh = self._build_thresholds()
        if float(telemetry.agx_util_pct) >= float(thresh.agx_external_util_threshold_pct):
            return False
        if float(telemetry.swap_delta_10s_mib) > float(thresh.strict_max_swap_delta_mib):
            return False
        return True

    def _record_contender_sample(
        self,
        entry: _ActiveJob,
        *,
        sample: HostBurdenSample | None,
        q_report: QuiescenceReport | None,
        phase_label: str,
        tick_index: int | None = None,
        external_agx: bool = False,
    ) -> None:
        """Append a bounded, leak-free contender telemetry sample for strict receipt auditing (fs-y6o7/fs-k8ad)."""
        contenders_list: list[str] = []
        categories: set[str] = set()
        if q_report is not None and q_report.contenders:
            for c in q_report.contenders:
                cat = getattr(c, "category", None)
                if isinstance(cat, str) and cat.strip():
                    categories.add(cat.strip())
                summary_piece = format_contender_summary([c])
                if summary_piece:
                    contenders_list.append(summary_piece)
        if external_agx:
            categories.add("external_agx")
        agx_pct = (
            round(float(sample.agx_device_util_pct), 2)
            if (sample is not None and sample.agx_device_util_pct is not None)
            else None
        )
        now_mono = time.monotonic()
        with self._state_lock:
            for label in contenders_list:
                norm_tag = str(label).split("(", 1)[0].strip()
                if norm_tag and len(entry.contenders_seen) < 64:
                    entry.contenders_seen.add(norm_tag)
            if len(entry.contender_samples) < 64:
                t_sec = (
                    round(max(0.0, now_mono - entry.run_started_mono), 2)
                    if entry.run_started_mono is not None
                    else 0.0
                )
                sample_dict: dict[str, Any] = {
                    "t_sec": t_sec,
                    "phase": phase_label,
                    "agx_util_pct": agx_pct,
                    "contender_count": int(q_report.contender_count) if q_report is not None else 0,
                    "contenders": contenders_list,
                    "categories": sorted(categories),
                }
                if tick_index is not None:
                    sample_dict["tick_index"] = int(tick_index)
                if external_agx:
                    sample_dict["external_agx"] = True
                entry.contender_samples.append(sample_dict)

    def _effective_max_strict_wait_sec(self, job: JobRecord | None) -> float | None:
        if job is not None and job.max_strict_wait_sec is not None:
            raw: Any = job.max_strict_wait_sec
        else:
            with self._state_lock:
                raw = self._node_config.max_strict_wait_sec
        if raw is None or isinstance(raw, bool):
            return None
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(parsed) or parsed < 0.0:
            return None
        return parsed

    def _can_admit_strict_degraded(
        self,
        *,
        assessment: BurdenAssessment,
        telemetry: NodeTelemetry,
        min_free_mem_gb: float | None,
        job: JobRecord | None,
        now: float | None = None,
        elapsed_sec: float = 0.0,
    ) -> tuple[bool, float]:
        """True if ``job`` exceeded ``max_strict_wait_sec`` and hard host safety gates remain green."""
        del assessment
        eff_max_strict = self._effective_max_strict_wait_sec(job)
        if eff_max_strict is None or job is None:
            return False, 0.0
        with self._state_lock:
            clock_anchor = self._coordinator_clock_anchor
        waited = _coordinator_wait_sec(
            job,
            now=now,
            elapsed_sec=elapsed_sec,
            coordinator_clock_anchor=clock_anchor,
        )
        if waited < eff_max_strict:
            return False, waited
        if bool(telemetry.external_flock_held):
            return False, waited
        if (telemetry.vm_pressure or "").lower() == "critical":
            return False, waited
        if (telemetry.thermal_state or "").lower() == "critical":
            return False, waited
        if (
            min_free_mem_gb is not None
            and min_free_mem_gb > 0.0
            and telemetry.free_uma_gb is not None
            and float(telemetry.free_uma_gb) < float(min_free_mem_gb)
        ):
            return False, waited
        thresh = self._build_thresholds(min_free_mem_gb=min_free_mem_gb)
        if float(telemetry.swap_delta_10s_mib) > float(thresh.swap_delta_halt_mib):
            return False, waited
        if int(telemetry.active_jobs) > 0:
            return False, waited
        return True, waited

    def _is_entry_scheduler_paused_for_flock_recovery(
        self,
        entry: _ActiveJob,
        paused_handles: Sequence[RunningProcessHandle] | None,
    ) -> bool:
        """True iff ``entry`` is a scheduler-paused CPU/MEM job eligible to resume and release the flock."""
        with self._state_lock:
            if entry.job.job_id not in self._active_jobs:
                return False
            handle = entry.handle
            if (
                handle is None
                or not handle.is_running
                or not bool(getattr(handle, "is_paused", False))
                or entry.phase == "finishing"
                or entry.cancel_requested
                or entry.preempt_requested
                or entry.fencing_aborted
            ):
                return False
            # NEVER override an explicit user pause.
            if entry.user_paused:
                return False
            if not (
                entry.job.workload_class in CPU_WORKLOAD_CLASSES
                or entry.job.workload_class in MEM_WORKLOAD_CLASSES
            ):
                return False
            if entry.pressure_paused and self._kernel_memory_critical:
                return False
            in_paused_handles = bool(paused_handles and handle in paused_handles)
            return bool(
                entry.strict_paused
                or entry.preempt_paused
                or entry.pressure_paused
                or in_paused_handles
            )

    def _wait_for_strict_quiescence(
        self,
        *,
        min_free_mem_gb: float | None,
        abort_event: threading.Event | None = None,
        should_abort: Callable[[], bool] | None = None,
        exclude_job_id: str | None = None,
        job: JobRecord | None = None,
        entry: _ActiveJob | None = None,
        paused_handles: list[RunningProcessHandle] | None = None,
        drain_deadline: float | None = None,
    ) -> tuple[bool, NodeTelemetry | None]:
        now_start = time.monotonic()
        deadline = now_start + self._config.strict_quiesce_wait_sec
        eff_drain_deadline = float(drain_deadline) if drain_deadline is not None else deadline
        poll_sec = (
            0.5
            if self._config.strict_quiesce_wait_sec >= 2.0
            else min(0.5, max(0.02, self._config.strict_quiesce_wait_sec / 10.0))
        )
        self._last_strict_quiesce_assessment: BurdenAssessment | None = None
        self._last_strict_quiesce_degraded: bool = False
        self._last_strict_quiesce_degraded_wait_sec: float | None = None
        self._last_strict_quiesce_unreserved: bool = False
        agx_min_interval = max(
            0.0, float(getattr(self._probe, "agx_perf_min_interval_sec", 0.0) or 0.0)
        )
        confirmed_zero_agx = False

        repause_counts: dict[str, int] = {}
        last_inversion_probe_mono: float = 0.0
        last_inversion_probe_sig: tuple[tuple[str, int], ...] = ()
        last_inversion_probe_empty: bool = False
        needs_fresh_telemetry_on_fail: bool = False

        def _interrupted() -> bool:
            return bool(
                self._stop_event.is_set()
                or self._drain_event.is_set()
                or self._shutdown_requested
                or self._draining
                or self._update_draining
                or (abort_event is not None and abort_event.is_set())
            )

        def _wait_slice(dur: float) -> bool:
            if dur <= 0.0:
                return _interrupted()
            if abort_event is not None:
                return bool(abort_event.wait(timeout=dur) or _interrupted())
            self._wait_poll(dur)
            return _interrupted()

        def _snapshot_paused_sig() -> tuple[str | None, tuple[tuple[str, int], ...]]:
            with self._state_lock:
                cur_lock_path = self._node_config.legacy_gpu_lock_path
                sig_items: list[tuple[str, int]] = []
                for jid, act in self._active_jobs.items():
                    if jid == exclude_job_id or act.phase == "finishing":
                        continue
                    act_h = act.handle
                    if (
                        act_h is not None
                        and act_h.is_running
                        and bool(getattr(act_h, "is_paused", False))
                    ):
                        raw_p = getattr(act_h, "pid", None)
                        raw_pg = getattr(act_h, "pgid", None)
                        sig_pid = (
                            int(raw_p)
                            if isinstance(raw_p, int) and not isinstance(raw_p, bool)
                            else (
                                int(raw_pg)
                                if isinstance(raw_pg, int) and not isinstance(raw_pg, bool)
                                else 0
                            )
                        )
                        sig_items.append((jid, sig_pid))
                sig_items.sort()
                return cur_lock_path, tuple(sig_items)

        def _resample_fresh_failure_telemetry() -> tuple[BurdenAssessment, NodeTelemetry]:
            with self._state_lock:
                self._invalidate_flock_holder_cache_locked()
                cur_lock_path = self._node_config.legacy_gpu_lock_path
            if cur_lock_path:
                self._probe_flock_holder_info_fresh(
                    cur_lock_path,
                    timeout_sec=1.0,
                    exclude_job_id=exclude_job_id,
                )
            latest_assess, latest_tel = self._sample_and_assess_burden(
                force_quiescence_scan=True,
                min_free_mem_gb=min_free_mem_gb,
                exclude_job_id=exclude_job_id,
                exclude_paused_from_counts=True,
                reserving_strict_override=True,
                allow_flock_holder_probe=True,
                schedule_async_flock_probe=False,
                abort_event=abort_event,
            )
            self._last_strict_quiesce_assessment = latest_assess
            return latest_assess, latest_tel

        while True:
            if _interrupted():
                return False, None
            if should_abort is not None and should_abort():
                self._last_strict_quiesce_unreserved = True
                return False, None

            pre_lock_path, pre_paused_sig = _snapshot_paused_sig()
            assessment, telemetry = self._sample_and_assess_burden(
                force_quiescence_scan=True,
                min_free_mem_gb=min_free_mem_gb,
                exclude_job_id=exclude_job_id,
                exclude_paused_from_counts=True,
                reserving_strict_override=True,
                allow_flock_holder_probe=False,
                schedule_async_flock_probe=not bool(pre_lock_path and pre_paused_sig),
                abort_event=abort_event,
            )
            self._last_strict_quiesce_assessment = assessment
            if not bool(telemetry.external_flock_held):
                needs_fresh_telemetry_on_fail = False
            if assessment.allow_strict_bench:
                # fs-pw8p: If an external process just read macOS AGX PerformanceStatistics
                # moments ago, the first 0.0% read can be a reset-on-read artifact. Wait one
                # full kernel refresh interval and re-confirm before admitting a strict bench.
                if (
                    agx_min_interval > 0.0
                    and not confirmed_zero_agx
                    and assessment.telemetry.agx_device_util_pct is not None
                    and float(assessment.telemetry.agx_device_util_pct) == 0.0
                ):
                    confirm_wait = agx_min_interval + 0.02
                    remaining_confirm = deadline - time.monotonic()
                    if remaining_confirm < confirm_wait:
                        return False, telemetry
                    confirmed_zero_agx = True
                    if abort_event is not None:
                        if abort_event.wait(timeout=confirm_wait):
                            return False, telemetry
                    else:
                        self._wait_poll(confirm_wait)
                    continue
                return True, telemetry
            confirmed_zero_agx = False

            # fs-pgqh: Priority-inversion detection & bounded recovery when a scheduler-paused
            # managed job (or its descendant/sub-session tree) holds the legacy GPU/UMA flock.
            if bool(telemetry.external_flock_held):
                lock_path_str, paused_sig = _snapshot_paused_sig()

                if lock_path_str and paused_sig:
                    now_probe_mono = time.monotonic()
                    need_probe = (
                        last_inversion_probe_mono <= 0.0
                        or paused_sig != last_inversion_probe_sig
                        or last_inversion_probe_empty
                        or (now_probe_mono - last_inversion_probe_mono)
                        >= _STRICT_FLOCK_INVERSION_REPROBE_SEC
                    )
                    if need_probe:
                        budget_rem = max(deadline, eff_drain_deadline) - now_probe_mono
                        probe_timeout = min(2.0, max(0.25, budget_rem))
                        raw_info, fresh_ancestors = self._probe_flock_holder_info_fresh(
                            lock_path_str,
                            timeout_sec=probe_timeout,
                            exclude_job_id=exclude_job_id,
                        )
                        classified = self._classify_flock_holder_info(
                            raw_info,
                            allow_subprocess_walk=True,
                            cached_ancestors=fresh_ancestors,
                            exclude_job_id=exclude_job_id,
                        )
                        last_inversion_probe_mono = time.monotonic()
                        last_inversion_probe_sig = paused_sig
                        last_inversion_probe_empty = raw_info is None

                        if classified.info is not None:
                            telemetry = dataclasses.replace(
                                telemetry,
                                external_flock_holder=classified.info.summary,
                                external_flock_holder_cwd=classified.info.cwd_basename,
                                external_flock_holder_ownership=classified.info.ownership,
                            )
                            with self._state_lock:
                                self._latest_telemetry = telemetry

                        recoverable_entries = [
                            pe
                            for pe in classified.paused_entries
                            if self._is_entry_scheduler_paused_for_flock_recovery(
                                pe, paused_handles
                            )
                        ]
                        if recoverable_entries:
                            resumed_entries: list[_ActiveJob] = []
                            natural_drain_ids: set[str] = set()
                            for pe in recoverable_entries:
                                pe_handle = pe.handle
                                if self._resume_entry_if_eligible(
                                    pe,
                                    clear_strict=True,
                                    clear_preempt=True,
                                    clear_pressure=True,
                                    allow_during_strict_quiesce=True,
                                ):
                                    resumed_entries.append(pe)
                                    if paused_handles is not None and pe_handle is not None:
                                        with self._state_lock:
                                            while pe_handle in paused_handles:
                                                paused_handles.remove(pe_handle)
                                    if (
                                        repause_counts.get(pe.job.job_id, 0)
                                        >= _STRICT_FLOCK_INVERSION_MAX_REPAUSES
                                    ):
                                        natural_drain_ids.add(pe.job.job_id)

                            if resumed_entries:
                                has_unresumed_coholder = bool(
                                    classified.unmatched_pids
                                ) or (
                                    len(resumed_entries) < len(classified.paused_entries)
                                )
                                recovery_deadline = (
                                    min(deadline, eff_drain_deadline)
                                    if has_unresumed_coholder
                                    else eff_drain_deadline
                                )
                                flock_released = False
                                while True:
                                    if _interrupted():
                                        return False, None
                                    if should_abort is not None and should_abort():
                                        self._last_strict_quiesce_unreserved = True
                                        return False, None

                                    flock_still_busy = self._probe_external_flock(
                                        lock_path=lock_path_str,
                                        self_holds_lock=False,
                                        flock_cooldown=False,
                                    )
                                    with self._state_lock:
                                        live_resumed = [
                                            pe
                                            for pe in resumed_entries
                                            if pe.job.job_id in self._active_jobs
                                            and pe.handle is not None
                                            and pe.handle.is_running
                                            and not bool(getattr(pe.handle, "is_paused", False))
                                            and not pe.user_paused
                                            and not pe.pressure_paused
                                        ]
                                        natural_drain_blocked = any(
                                            pe.job.job_id in natural_drain_ids
                                            and pe.job.job_id in self._active_jobs
                                            and (
                                                (
                                                    pe.handle is not None
                                                    and bool(getattr(pe.handle, "is_paused", False))
                                                )
                                                or pe.user_paused
                                                or pe.pressure_paused
                                            )
                                            for pe in resumed_entries
                                        )
                                        live_natural_drain = [
                                            pe
                                            for pe in resumed_entries
                                            if pe.job.job_id in natural_drain_ids
                                            and pe.job.job_id in self._active_jobs
                                            and not (
                                                pe.handle is not None
                                                and bool(getattr(pe.handle, "is_paused", False))
                                            )
                                            and not pe.user_paused
                                            and not pe.pressure_paused
                                        ]

                                    if not flock_still_busy:
                                        with self._state_lock:
                                            self._external_flock_until = 0.0
                                        if natural_drain_blocked:
                                            flock_released = False
                                            break
                                        flock_released = True
                                        if not live_natural_drain:
                                            break
                                    else:
                                        flock_released = False
                                        if not live_resumed or natural_drain_blocked:
                                            # Resumed job(s) exited or were paused mid-recovery
                                            # while another holder kept the lock.
                                            break

                                    rem_rec = recovery_deadline - time.monotonic()
                                    if rem_rec <= 0.0:
                                        _, latest_tel = _resample_fresh_failure_telemetry()
                                        return False, latest_tel

                                    if _wait_slice(min(_STRICT_FLOCK_INVERSION_POLL_SEC, rem_rec)):
                                        return False, None

                                if flock_released:
                                    with self._state_lock:
                                        eff_reserved_job = (
                                            job if job is not None else self._reserving_strict_job
                                        )
                                        active_snap_repause = list(self._active_jobs.values())
                                    repause_paused_gb, repause_paused_gpu_gb = (
                                        self._paused_uma_totals(active_snap_repause)
                                    )
                                    repause_live_free_gb = (
                                        self._sample_live_free_uma_gb()
                                        if eff_reserved_job is not None
                                        else None
                                    )
                                    repause_budget_used_gb = (
                                        max(0.0, float(eff_reserved_job.mem_gb or 0.0))
                                        + repause_paused_gb
                                        if eff_reserved_job is not None
                                        else 0.0
                                    )
                                    uma_natural_drain_ids: set[str] = set()
                                    for pe in resumed_entries:
                                        if pe.job.job_id in natural_drain_ids:
                                            continue
                                        pe_handle = pe.handle
                                        with self._state_lock:
                                            can_repause = (
                                                paused_handles is not None
                                                and pe.job.job_id in self._active_jobs
                                                and pe_handle is not None
                                                and pe_handle.is_running
                                                and pe.phase != "finishing"
                                                and pe.job.pausable
                                                and pe.job.workload_class in CPU_WORKLOAD_CLASSES
                                                and not pe.uses_legacy_lock
                                                and not pe.cancel_requested
                                                and not pe.preempt_requested
                                                and not pe.fencing_aborted
                                            )
                                        if not can_repause:
                                            continue
                                        pe_mem = max(0.0, float(pe.job.mem_gb or 0.0))
                                        if eff_reserved_job is not None and not self._can_keep_cpu_paused_for_strict(
                                            reserved_job=eff_reserved_job,
                                            budget_used_gb=repause_budget_used_gb,
                                            additional_mem_gb=pe_mem,
                                            paused_gpu_uma_gb=repause_paused_gpu_gb,
                                            live_free_uma_gb=repause_live_free_gb,
                                        ):
                                            natural_drain_ids.add(pe.job.job_id)
                                            uma_natural_drain_ids.add(pe.job.job_id)
                                            continue
                                        if self._pause_entry(pe, reason="strict"):
                                            repause_counts[pe.job.job_id] = (
                                                repause_counts.get(pe.job.job_id, 0) + 1
                                            )
                                            if eff_reserved_job is not None:
                                                repause_budget_used_gb += pe_mem
                                            if paused_handles is not None and pe_handle is not None:
                                                with self._state_lock:
                                                    if (
                                                        pe_handle.is_running
                                                        and pe_handle not in paused_handles
                                                    ):
                                                        paused_handles.append(pe_handle)
                                    if uma_natural_drain_ids:
                                        while True:
                                            if _interrupted():
                                                return False, None
                                            if should_abort is not None and should_abort():
                                                self._last_strict_quiesce_unreserved = True
                                                return False, None
                                            with self._state_lock:
                                                still_draining = any(
                                                    jid in self._active_jobs
                                                    and not (
                                                        self._active_jobs[jid].handle is not None
                                                        and bool(
                                                            getattr(
                                                                self._active_jobs[jid].handle,
                                                                "is_paused",
                                                                False,
                                                            )
                                                        )
                                                    )
                                                    for jid in uma_natural_drain_ids
                                                )
                                            if not still_draining:
                                                break
                                            rem_uma_drain = eff_drain_deadline - time.monotonic()
                                            if rem_uma_drain <= 0.0:
                                                _, latest_tel = _resample_fresh_failure_telemetry()
                                                return False, latest_tel
                                            if _wait_slice(
                                                min(_STRICT_FLOCK_INVERSION_POLL_SEC, rem_uma_drain)
                                            ):
                                                return False, None
                                    # Verify flock immediately after re-pause; only refresh
                                    # quiescence deadline if the flock stayed released.
                                    post_repause_busy = self._probe_external_flock(
                                        lock_path=lock_path_str,
                                        self_holds_lock=False,
                                        flock_cooldown=False,
                                    )
                                    if not post_repause_busy:
                                        deadline = max(
                                            deadline,
                                            min(
                                                eff_drain_deadline,
                                                time.monotonic()
                                                + self._config.strict_quiesce_wait_sec,
                                            ),
                                        )
                                    last_inversion_probe_mono = 0.0
                                    last_inversion_probe_sig = ()
                                    last_inversion_probe_empty = False
                                    needs_fresh_telemetry_on_fail = False
                                    continue
                                else:
                                    with self._state_lock:
                                        self._invalidate_flock_holder_cache_locked()
                                    last_inversion_probe_mono = 0.0
                                    last_inversion_probe_sig = ()
                                    last_inversion_probe_empty = False
                                    needs_fresh_telemetry_on_fail = True

            degraded_ok, waited_sec = self._can_admit_strict_degraded(
                assessment=assessment,
                telemetry=telemetry,
                min_free_mem_gb=min_free_mem_gb,
                job=job,
                elapsed_sec=max(0.0, time.monotonic() - now_start),
            )
            if degraded_ok:
                self._last_strict_quiesce_degraded = True
                self._last_strict_quiesce_degraded_wait_sec = round(waited_sec, 2)
                if entry is not None:
                    with self._state_lock:
                        entry.quiesce_degraded = True
                        entry.quiesce_degraded_wait_sec = round(waited_sec, 2)
                    self._record_contender_sample(
                        entry,
                        sample=assessment.telemetry,
                        q_report=assessment.quiescence,
                        phase_label="admit_degraded",
                    )
                return True, telemetry

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                if needs_fresh_telemetry_on_fail:
                    _, latest_tel = _resample_fresh_failure_telemetry()
                    return False, latest_tel
                return False, telemetry

            wait_for = min(poll_sec, remaining)
            if _wait_slice(wait_for):
                return False, telemetry

    def _push_job_liveness_heartbeat(self, entry: _ActiveJob) -> None:
        """Best-effort immediate heartbeat push for live phase transitions (e.g. paused/running)."""
        if entry.abort_event.is_set() or entry.fencing_aborted:
            return
        liveness_kw = self._heartbeat_liveness_kwargs(entry)
        if not liveness_kw:
            return
        try:
            res_live = self._client.heartbeat_job(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                lease_ttl_sec=self._config.lease_ttl_sec,
                **liveness_kw,
            )
            self._apply_heartbeat_timeout(entry, res_live)
        except (FencingAbortError, NotFoundError):
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            pass

    def _resume_handles(
        self,
        handles: Sequence[RunningProcessHandle],
        *,
        clear_preempt: bool = False,
    ) -> None:
        for handle in handles:
            with self._state_lock:
                entry = self._active_jobs.get(handle.job_id)
            if entry is not None:
                self._resume_entry_if_eligible(
                    entry,
                    clear_strict=True,
                    clear_preempt=clear_preempt,
                )
            elif handle.is_running and bool(getattr(handle, "is_paused", False)):
                try:
                    handle.resume()
                except Exception:
                    pass

    def _sample_live_free_uma_gb(self) -> float | None:
        """Return live host free UMA (GiB) from probe, falling back to latest telemetry."""
        try:
            sample = self._probe.sample_burden()
            if sample is not None and sample.free_uma_gb is not None:
                val = float(sample.free_uma_gb)
                if math.isfinite(val):
                    return val
        except Exception:
            pass
        with self._state_lock:
            tel = self._latest_telemetry
        if tel is not None and tel.free_uma_gb is not None:
            val = float(tel.free_uma_gb)
            if math.isfinite(val):
                return val
        return None

    @staticmethod
    def _paused_uma_totals(
        entries: Sequence[_ActiveJob],
        *,
        exclude_preempt_only_cpu: bool = False,
    ) -> tuple[float, float]:
        """Return ``(paused_total_gb, paused_gpu_uma_gb)`` across currently paused running entries."""
        total_gb = 0.0
        paused_gpu_gb = 0.0
        for entry in entries:
            handle = entry.handle
            if (
                handle is None
                or not handle.is_running
                or not bool(getattr(handle, "is_paused", False))
            ):
                continue
            if (
                exclude_preempt_only_cpu
                and entry.job.workload_class in CPU_WORKLOAD_CLASSES
                and entry.preempt_paused
                and not entry.strict_paused
                and not entry.user_paused
                and not entry.pressure_paused
            ):
                continue
            if entry.job.workload_class in GPU_WORKLOAD_CLASSES:
                raw_mib = float(getattr(handle, "paused_gpu_uma_mib", 0.0) or 0.0)
                gpu_gb = (
                    (raw_mib / 1024.0)
                    if (math.isfinite(raw_mib) and raw_mib > 0.0)
                    else max(0.0, float(entry.job.mem_gb or 0.0))
                )
                total_gb += gpu_gb
                paused_gpu_gb += gpu_gb
            else:
                total_gb += max(0.0, float(entry.job.mem_gb or 0.0))
        return total_gb, paused_gpu_gb

    def _can_keep_cpu_paused_for_strict(
        self,
        *,
        reserved_job: JobRecord | None,
        budget_used_gb: float,
        additional_mem_gb: float,
        paused_gpu_uma_gb: float,
        live_free_uma_gb: float | None,
    ) -> bool:
        """Return True iff pausing/keeping a CPU job fits declared and live UMA limits for ``reserved_job``.

        Since SIGSTOP retains physical RAM, refuses to pause any CPU job when:
        1. ``budget_used_gb + additional_mem_gb > hw.mem_gb * max_uma_fraction``;
        2. live ``free_uma_gb < required_free_mem_gb`` (``max(min_free_mem_gb, mem_gb)``);
        3. FW-10 paused GPU headroom ``free_uma_gb - paused_gpu_uma_gb < required_free_mem_gb``
           (or ``free_uma_gb is None`` while ``paused_gpu_uma_gb > 0``); or
        4. live host UMA utilization ``(hw.mem_gb - free_uma_gb) / hw.mem_gb > max_uma_fraction``.
        """
        if reserved_job is None:
            return True
        with self._state_lock:
            max_uma_fraction = float(self._node_config.max_uma_fraction)
        hw_mem_gb = float(self._hw.mem_gb)
        max_uma_gb = (
            hw_mem_gb * max_uma_fraction
            if (hw_mem_gb > 0.0 and max_uma_fraction > 0.0)
            else None
        )
        if max_uma_gb is not None and (budget_used_gb + additional_mem_gb) > max_uma_gb + 1e-9:
            return False

        required_free_gb = self._required_free_mem_gb(reserved_job)
        if live_free_uma_gb is not None:
            if required_free_gb > 0.0 and (live_free_uma_gb + 1e-9) < required_free_gb:
                return False
            if (
                paused_gpu_uma_gb > 0.0
                and required_free_gb > 0.0
                and ((live_free_uma_gb - paused_gpu_uma_gb) + 1e-9) < required_free_gb
            ):
                return False
            if hw_mem_gb > 0.0 and max_uma_fraction > 0.0:
                uma_used_frac = (hw_mem_gb - live_free_uma_gb) / hw_mem_gb
                if uma_used_frac > max_uma_fraction + 1e-9:
                    return False
        elif paused_gpu_uma_gb > 0.0 and required_free_gb > 0.0:
            return False
        return True

    def _resume_and_drain_paused_handles_naturally(
        self,
        paused_handles: list[RunningProcessHandle],
        *,
        drain_deadline: float,
        reservation_invalidated: Callable[[], bool],
        require_all_resumed: bool = True,
    ) -> str:
        """Resume paused handles once and wait for resumed jobs to exit within ``drain_deadline``."""
        self._resume_handles(paused_handles, clear_preempt=True)
        still_paused_handles = [
            h
            for h in paused_handles
            if h.is_running and bool(getattr(h, "is_paused", False))
        ]
        previously_paused_ids = {
            h.job_id for h in paused_handles if h not in still_paused_handles
        }
        paused_handles.clear()
        if (require_all_resumed and still_paused_handles) or not previously_paused_ids:
            return "none_resumed"

        while True:
            if reservation_invalidated():
                return "unreserved"
            with self._state_lock:
                if (
                    self._stop_event.is_set()
                    or self._drain_event.is_set()
                    or self._shutdown_requested
                    or self._draining
                    or self._update_draining
                ):
                    return "aborted"
                if not any(jid in self._active_jobs for jid in previously_paused_ids):
                    return "drained"
                rem = drain_deadline - time.monotonic()
                if rem <= 0.0:
                    return "timed_out"
                self._state_cv.wait(timeout=min(rem, 0.2))

    def _pause_eligible_cpu_jobs(
        self,
        paused_handles: list[RunningProcessHandle],
    ) -> list[_ActiveJob]:
        """Pause explicitly pausable=True CPU jobs (NEVER GPU/ANE/lock jobs) and return remaining non-paused jobs.

        When the reserved strict job is known, refuses to SIGSTOP any CPU job that
        fails ``_can_keep_cpu_paused_for_strict`` (declared UMA cap, live free UMA,
        FW-10 paused GPU headroom, or live UMA-cap fraction), leaving it unpaused so
        it drains naturally and actually releases its RAM. Also resumes any
        preempt-only paused CPU job that fails the UMA-fit guard instead of stamping
        ``strict_paused=True``.
        """
        with self._state_lock:
            entries = list(self._active_jobs.values())
            reserved_job = self._reserving_strict_job

        already_paused_mem_gb = 0.0
        paused_gpu_uma_gb = 0.0
        live_free_uma_gb: float | None = None
        if reserved_job is not None:
            already_paused_mem_gb, paused_gpu_uma_gb = self._paused_uma_totals(
                entries, exclude_preempt_only_cpu=True
            )
            live_free_uma_gb = self._sample_live_free_uma_gb()

        # Tuple: (entry, handle, already_paused, is_preempt_only_paused)
        candidates: list[tuple[_ActiveJob, RunningProcessHandle, bool, bool]] = []
        for entry in entries:
            handle = entry.handle
            if (
                handle is not None
                and handle.is_running
                and not entry.strict_paused
                and entry.job.pausable
                and entry.job.workload_class in CPU_WORKLOAD_CLASSES
                and not entry.uses_legacy_lock
            ):
                already_paused = bool(getattr(handle, "is_paused", False))
                is_preempt_only = bool(
                    already_paused
                    and entry.preempt_paused
                    and not entry.user_paused
                    and not entry.pressure_paused
                )
                candidates.append((entry, handle, already_paused, is_preempt_only))

        budget_used_gb = 0.0
        if reserved_job is not None:
            # Order: (0) user/pressure already-paused (counted in already_paused_mem_gb),
            # (1) preempt-only already-paused smallest-first, (2) unpaused smallest-first.
            candidates.sort(
                key=lambda item: (
                    0 if (item[2] and not item[3]) else (1 if item[3] else 2),
                    max(0.0, float(item[0].job.mem_gb or 0.0)),
                    item[0].job.job_id,
                )
            )
            budget_used_gb = max(0.0, float(reserved_job.mem_gb or 0.0)) + already_paused_mem_gb

        for entry, handle, already_paused, is_preempt_only in candidates:
            job_mem = max(0.0, float(entry.job.mem_gb or 0.0))
            if reserved_job is not None and (not already_paused or is_preempt_only):
                if not self._can_keep_cpu_paused_for_strict(
                    reserved_job=reserved_job,
                    budget_used_gb=budget_used_gb,
                    additional_mem_gb=job_mem,
                    paused_gpu_uma_gb=paused_gpu_uma_gb,
                    live_free_uma_gb=live_free_uma_gb,
                ):
                    if is_preempt_only:
                        self._resume_entry_if_eligible(
                            entry,
                            clear_preempt=True,
                            allow_during_strict_quiesce=True,
                        )
                    continue
            if self._pause_entry(entry, reason="strict"):
                if handle not in paused_handles:
                    paused_handles.append(handle)
                if reserved_job is not None and (not already_paused or is_preempt_only):
                    budget_used_gb += job_mem

        # Prune handles that exited concurrently.
        paused_handles[:] = [h for h in paused_handles if h.is_running]

        with self._state_lock:
            return [
                e
                for e in self._active_jobs.values()
                if not (e.handle is not None and bool(getattr(e.handle, "is_paused", False)))
            ]

    def _is_reserved_strict_job_invalid(self, job: JobRecord | None) -> bool:
        """True if a coordinator JobRecord is no longer an active strict reservation target."""
        if job is None:
            return True
        if job.state in (
            JobState.CANCELLED,
            JobState.SUCCEEDED,
            JobState.FAILED,
            JobState.TIMED_OUT,
        ):
            return True
        if (
            job.state == JobState.RUNNING
            and job.node_id is not None
            and job.node_id != self._node_id
        ):
            return True
        if not _is_strict_job(job):
            return True
        return False

    def _is_strict_reservation_still_valid(
        self,
        reserved_job_id: str,
        *,
        job_known_on_coord: bool,
        last_job_check_mono: float,
        check_interval_sec: float = 0.5,
    ) -> tuple[bool, float]:
        """Return ``(still_valid, updated_last_check_mono)`` for an active strict reservation (fs-jkc4)."""
        with self._state_lock:
            if self._reserving_strict_job_id != reserved_job_id:
                return False, last_job_check_mono
            if (
                self._reservation_confirmed_by_coordinator
                and self._coordinator_reserved_strict_job_id != reserved_job_id
            ):
                return False, last_job_check_mono
        now_mono = time.monotonic()
        if job_known_on_coord and (now_mono - last_job_check_mono) >= max(0.05, float(check_interval_sec)):
            try:
                cur_job = self._client.get_job(reserved_job_id)
            except NotFoundError:
                return False, now_mono
            except Exception:
                return True, now_mono
            if self._is_reserved_strict_job_invalid(cur_job):
                return False, now_mono
            return True, now_mono
        return True, last_job_check_mono

    def _abort_strict_reservation(
        self,
        paused_handles: list[RunningProcessHandle],
        *,
        push_contended_heartbeat: bool,
        push_clear_heartbeat: bool = False,
        yield_on_idle_cap: bool = False,
        clear_idle_wait: bool = True,
    ) -> None:
        self._resume_handles(paused_handles)
        should_mark_contended = False
        should_push_clear = False
        with self._state_lock:
            self._reserving_strict_job_id = None
            self._reserving_strict_job = None
            self._reservation_confirmed_by_coordinator = False
            if clear_idle_wait or yield_on_idle_cap:
                self._strict_idle_wait_job_id = None
                self._strict_idle_wait_started_mono = None
            stopping = (
                self._draining
                or self._update_draining
                or self._shutdown_requested
                or self._drain_event.is_set()
                or self._stop_event.is_set()
            )
            if (push_contended_heartbeat or yield_on_idle_cap) and not stopping:
                now_mono = time.monotonic()
                self._strict_contended_until = now_mono + _STRICT_CONTENDED_COOLDOWN_SEC
                if yield_on_idle_cap:
                    self._strict_idle_yield_until = now_mono + _STRICT_CONTENDED_COOLDOWN_SEC
                self._heartbeat_epoch += 1
                should_mark_contended = True
            elif push_clear_heartbeat and not stopping:
                self._heartbeat_epoch += 1
                should_push_clear = True
            self._state_cv.notify_all()
        if should_mark_contended:
            self._push_status_heartbeat(override_state=BurdenState.CONTENDED_EXTERNAL)
        elif should_push_clear:
            self._push_status_heartbeat()

    def _collect_evict_urls(self) -> list[str]:
        """Return static configured eviction URLs merged with local auto-discovered loopback servers."""
        with self._state_lock:
            static_urls = list(self._node_config.evict_server_urls)
        discovered_urls = discover_registered_evict_urls(self._config.state_dir)
        return merge_evict_urls(static_urls, discovered_urls)

    def _snapshot_evictable_servers(self) -> tuple[bool, float]:
        """Return ``(has_evictable_servers, reclaimable_gib)`` with zero HTTP I/O.

        Returns ``(False, 0.0)`` while the busy-eviction anti-thrash cooldown is active.
        If any configured static ``evict_server_urls`` entry lacks a matching registered
        PID in ``<state_dir>/servers/*.json``, returns ``(True, 0.0)`` so the scheduler
        delegates capacity verification to post-claim eviction (bounded by cooldown).
        """
        with self._state_lock:
            if time.monotonic() < float(getattr(self, "_evict_busy_until", 0.0) or 0.0):
                return False, 0.0
            static_urls = list(self._node_config.evict_server_urls)
        state_dir = getattr(getattr(self, "_config", None), "state_dir", None)
        discovered = discover_registered_evict_servers(state_dir, prune_dead=False)
        clean_static = [str(u or "").strip().rstrip("/") for u in static_urls if str(u or "").strip()]
        if not clean_static and not discovered:
            return False, 0.0
        discovered_url_set = {u.rstrip("/") for u, _pid in discovered}
        if any(u not in discovered_url_set for u in clean_static):
            return True, 0.0
        linux_snap = (
            _snapshot_procfs_pid_tree()
            if (sys.platform.startswith("linux") and list_descendant_tree is _ORIG_LIST_DESCENDANT_TREE)
            else None
        )
        seen_pids: set[int] = set()
        total_mib = 0.0
        for _url, pid in discovered:
            if pid <= 1:
                continue
            try:
                pgid = os.getpgid(pid)
            except OSError:
                continue
            root_pgid = pgid if (pgid == pid and pgid > 1) else 0
            try:
                if linux_snap is not None and list_descendant_tree is _ORIG_LIST_DESCENDANT_TREE:
                    tree_pids, _tree_pgids = list_descendant_tree(
                        pid, root_pgid, procfs_snapshot=linux_snap
                    )
                else:
                    tree_pids, _tree_pgids = list_descendant_tree(pid, root_pgid)
            except Exception:
                tree_pids = []
            candidate_pids = list(tree_pids)
            if pid not in candidate_pids:
                candidate_pids.append(pid)
            for p in candidate_pids:
                if p <= 1 or p in seen_pids:
                    continue
                seen_pids.add(p)
                try:
                    fp_opt = read_pid_footprint_mib(p)
                    fp = float(fp_opt) if fp_opt is not None else 0.0
                except Exception:
                    fp = 0.0
                if fp > 0.0:
                    total_mib += fp
        if total_mib <= 0.0:
            return False, 0.0
        return True, max(0.001, round(total_mib / 1024.0, 3))

    def _is_uma_quiescence_failure(
        self,
        assessment: BurdenAssessment | None,
        telemetry: NodeTelemetry | None,
        min_free_mem_gb: float | None,
    ) -> bool:
        """Return True when strict quiescence failed due to low free UMA or UMA-cap pressure."""
        if assessment is not None and any(
            r.startswith(("low_free_uma:", "uma_fraction:")) for r in (assessment.reasons or ())
        ):
            return True
        if telemetry is not None and telemetry.free_uma_gb is not None:
            free_gb = float(telemetry.free_uma_gb)
            if (
                min_free_mem_gb is not None
                and min_free_mem_gb > 0.0
                and free_gb < float(min_free_mem_gb)
            ):
                return True
            if self._hw.mem_gb > 0.0:
                with self._state_lock:
                    max_frac = float(self._node_config.max_uma_fraction)
                if (
                    max_frac > 0.0
                    and ((float(self._hw.mem_gb) - free_gb) / float(self._hw.mem_gb))
                    > max_frac + 1e-9
                ):
                    return True
        return False

    def _build_job_placement(self, job: JobRecord) -> tuple[str | None, PlacementRequest]:
        """Build the ``(legacy_lock_path, PlacementRequest)`` pair shared by resident checks and launch."""
        with self._state_lock:
            legacy_lock_path = (
                self._node_config.legacy_gpu_lock_path
                if job.workload_class in GPU_WORKLOAD_CLASSES
                else None
            )
            node_uma_frac = self._node_config.max_uma_fraction
        cpu_threads_req = (
            int(job.cpu_threads)
            if (job.cpu_threads is not None and int(job.cpu_threads) >= 1)
            else None
        )
        pin_cores_req = list(job.pin_cores) if job.pin_cores else None
        safe_wired_bytes = compute_safe_wired_limit_bytes(
            self._hw.mem_gb if self._hw.mem_gb > 0.0 else None,
            max_uma_fraction=node_uma_frac,
            mem_limit_gb=job.mem_limit_gb,
        )
        placement_req = PlacementRequest(
            core_tier=str(job.core_tier),
            cpu_cores=max(1, int(job.cpu_cores)),
            cpu_threads=cpu_threads_req,
            pin_cores=pin_cores_req,
            mem_limit_gb=job.mem_limit_gb,
            prevent_sleep=(job.workload_class in GPU_WORKLOAD_CLASSES),
            dvfs_prewarm_hint=bool(job.dvfs_prewarm_hint),
            safe_wired_limit_bytes=safe_wired_bytes,
            mlx_cache_limit_bytes=self._resolved_mlx_cache_limit_bytes(),
        )
        return legacy_lock_path, placement_req

    def _execute_strict_reservation(self, reserved_job_id: str) -> None:
        """Execute two-step reserving_strict protocol: pause/drain -> evict -> quiesce -> re-claim."""
        if self._resident:
            self._resident.retire()
        paused_handles: list[RunningProcessHandle] = []
        unspawned_claim_job: JobRecord | None = None
        with self._state_lock:
            self._reserving_strict_job_id = reserved_job_id
            self._reservation_confirmed_by_coordinator = (
                self._coordinator_reserved_strict_job_id == reserved_job_id
            )
            self._state_cv.notify_all()
        evict_urls = self._collect_evict_urls()

        # Notify coordinator immediately that we entered reserving_strict.
        self._push_status_heartbeat(override_state=BurdenState.RESERVING_STRICT)
        reserved_job: JobRecord | None = None
        try:
            reserved_job = self._client.get_job(reserved_job_id)
        except Exception:
            reserved_job = None
        job_known_on_coord = reserved_job is not None
        last_job_check = [time.monotonic()]
        if reserved_job is not None and self._is_reserved_strict_job_invalid(reserved_job):
            self._abort_strict_reservation(
                paused_handles,
                push_contended_heartbeat=False,
                push_clear_heartbeat=True,
            )
            return

        def _reservation_invalidated() -> bool:
            check_interval = min(0.5, max(0.05, float(self._config.burden_interval_sec)))
            ok, updated = self._is_strict_reservation_still_valid(
                reserved_job_id,
                job_known_on_coord=job_known_on_coord,
                last_job_check_mono=last_job_check[0],
                check_interval_sec=check_interval,
            )
            last_job_check[0] = updated
            return not ok

        min_free_mem_gb = (
            self._required_free_mem_gb(reserved_job)
            if reserved_job is not None
            else self._fetch_job_min_free_mem_gb(reserved_job_id)
        )

        with self._state_lock:
            self._reserving_strict_job = reserved_job

        try:
            # 1-3. Pause pausable=True CPU jobs and drain remaining non-paused jobs to 0.
            drain_deadline = time.monotonic() + self._config.strict_drain_timeout_sec
            while True:
                if (
                    self._stop_event.is_set()
                    or self._drain_event.is_set()
                    or self._shutdown_requested
                    or self._draining
                    or self._update_draining
                ):
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return
                if _reservation_invalidated():
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=False,
                        push_clear_heartbeat=True,
                    )
                    return

                remaining_active = self._pause_eligible_cpu_jobs(paused_handles)
                if not remaining_active:
                    break

                rem = drain_deadline - time.monotonic()
                if rem <= 0.0:
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=True)
                    return
                self._wait_poll(min(rem, 0.2))

            if _reservation_invalidated():
                self._abort_strict_reservation(
                    paused_handles,
                    push_contended_heartbeat=False,
                    push_clear_heartbeat=True,
                )
                return

            # 4. Evict configured and auto-discovered inference servers and verify lifecycle.state == "UNLOADED".
            evict_urls = self._collect_evict_urls()
            evict_timeout = min(15.0, max(0.2, self._config.strict_quiesce_wait_sec))
            evict_ok, evicted_servers = self._run_eviction(evict_urls, timeout_sec=evict_timeout)
            if not evict_ok:
                with self._state_lock:
                    self._evict_busy_until = time.monotonic() + _EVICT_BUSY_COOLDOWN_SEC
                self._abort_strict_reservation(paused_handles, push_contended_heartbeat=True)
                return

            # 5. Wait for Row-61 strict quiescence (including GPU CLTM cooldown),
            # bounded by node_config.strict_reserve_max_idle_sec so persistent
            # desktop contention/CLTM yields cleanly to short non-strict jobs (fs-7ylq).
            # Persist cumulative idle-wait start per reserved_job_id across multi-slice
            # CLTM re-entries so strict_quiesce_wait_sec < strict_reserve_max_idle_sec
            # cannot reset the idle cap timer on every slice (P0-2).
            with self._state_lock:
                if (
                    self._strict_idle_wait_job_id != reserved_job_id
                    or self._strict_idle_wait_started_mono is None
                ):
                    self._strict_idle_wait_job_id = reserved_job_id
                    self._strict_idle_wait_started_mono = time.monotonic()
                idle_wait_started = self._strict_idle_wait_started_mono
            idle_cap_hit = [False]

            def _should_abort_idle_quiesce() -> bool:
                if _reservation_invalidated():
                    return True
                with self._state_lock:
                    max_idle = float(self._node_config.strict_reserve_max_idle_sec)
                if max_idle > 0.0 and (time.monotonic() - idle_wait_started) >= max_idle:
                    idle_cap_hit[0] = True
                    return True
                return False

            quiesce_ok, quiet_telemetry = self._wait_for_strict_quiescence(
                min_free_mem_gb=min_free_mem_gb,
                should_abort=_should_abort_idle_quiesce,
                job=reserved_job,
                paused_handles=paused_handles,
                drain_deadline=drain_deadline,
            )
            if not quiesce_ok and not getattr(self, "_last_strict_quiesce_unreserved", False):
                last_assess = getattr(self, "_last_strict_quiesce_assessment", None)
                pure_cltm = self._is_pure_cltm_cooldown(last_assess, quiet_telemetry)
                stopping = (
                    self._draining
                    or self._update_draining
                    or self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                )
                # Defense-in-depth (fs-ttgn): if quiescence failed due to UMA pressure
                # while paused CPU jobs are holding RAM (e.g. under-declared CPU RSS),
                # resume them once and drain naturally within drain_deadline before
                # re-quiescing rather than aborting into CONTENDED_EXTERNAL / thrash.
                if (
                    paused_handles
                    and not pure_cltm
                    and not stopping
                    and self._is_uma_quiescence_failure(
                        last_assess, quiet_telemetry, min_free_mem_gb
                    )
                ):
                    drain_status = self._resume_and_drain_paused_handles_naturally(
                        paused_handles,
                        drain_deadline=drain_deadline,
                        reservation_invalidated=_reservation_invalidated,
                        require_all_resumed=False,
                    )
                    if drain_status == "unreserved":
                        self._abort_strict_reservation(
                            paused_handles,
                            push_contended_heartbeat=False,
                            push_clear_heartbeat=True,
                        )
                        return
                    if drain_status == "aborted":
                        self._abort_strict_reservation(
                            paused_handles, push_contended_heartbeat=False
                        )
                        return
                    if drain_status == "timed_out":
                        self._abort_strict_reservation(
                            paused_handles, push_contended_heartbeat=True
                        )
                        return
                    if drain_status == "drained":
                        quiesce_ok, quiet_telemetry = self._wait_for_strict_quiescence(
                            min_free_mem_gb=min_free_mem_gb,
                            should_abort=_should_abort_idle_quiesce,
                            job=reserved_job,
                            paused_handles=paused_handles,
                            drain_deadline=drain_deadline,
                        )

            if not quiesce_ok:
                if getattr(self, "_last_strict_quiesce_unreserved", False) and not idle_cap_hit[0]:
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=False,
                        push_clear_heartbeat=True,
                    )
                    return
                last_assess = getattr(self, "_last_strict_quiesce_assessment", None)
                pure_cltm = self._is_pure_cltm_cooldown(
                    last_assess,
                    quiet_telemetry,
                )
                stopping = (
                    self._draining
                    or self._update_draining
                    or self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                )
                if (
                    evict_urls
                    and not pure_cltm
                    and not stopping
                    and self._is_uma_quiescence_failure(last_assess, quiet_telemetry, min_free_mem_gb)
                ):
                    with self._state_lock:
                        self._evict_busy_until = time.monotonic() + _EVICT_BUSY_COOLDOWN_SEC
                # fs-zk8k: If quiescence wait expired solely because GPU CLTM is still
                # cooling down (zero external contenders/flock), do NOT push a bogus
                # CONTENDED_EXTERNAL heartbeat unless the strict_reserve_max_idle_sec
                # starvation cap itself expired (fs-7ylq).
                with self._state_lock:
                    max_idle_now = float(self._node_config.strict_reserve_max_idle_sec)
                yield_on_idle_cap = bool(
                    idle_cap_hit[0]
                    or (
                        max_idle_now > 0.0
                        and (time.monotonic() - idle_wait_started) >= max_idle_now
                    )
                )
                keep_idle_wait = bool(pure_cltm and not yield_on_idle_cap)
                self._abort_strict_reservation(
                    paused_handles,
                    push_contended_heartbeat=(not pure_cltm) or yield_on_idle_cap,
                    yield_on_idle_cap=yield_on_idle_cap,
                    clear_idle_wait=not keep_idle_wait,
                )
                if keep_idle_wait:
                    self._push_status_heartbeat()
                    self._wait_poll(min(self._config.claim_poll_sec, 0.25))
                return

            # 6. Re-call claim_job now that node is drained, evicted, and quiescent.
            try:
                claim2_started = time.monotonic()
                claim2 = self._client.claim_job(
                    self._node_id,
                    lease_ttl_sec=self._config.lease_ttl_sec,
                    telemetry=quiet_telemetry,
                    **({"protected_fingerprint": self._code_fingerprint} if self._caps.protected_placement else {}),
                )
            except Exception:
                self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                return

            if (
                self._shutdown_requested
                or self._drain_event.is_set()
                or self._stop_event.is_set()
                or self._update_draining
            ):
                if claim2.job is not None:
                    rel_reason = (
                        "update_drain"
                        if (
                            self._update_draining
                            and not (
                                self._shutdown_requested
                                or self._drain_event.is_set()
                                or self._stop_event.is_set()
                            )
                        )
                        else "agent_shutdown"
                    )
                    self._release_unspawned_job(claim2.job, reason=rel_reason)
                self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                return

            # P0-1 defense: if coordinator still reports needs_strict_drain while paused
            # pausable=True CPU jobs are active, NEVER bounce back to _claim_loop and
            # re-pause in a tight SIGSTOP/SIGCONT loop. Resume them once, wait for them
            # to finish naturally within drain_deadline, then re-run quiescence + claim2.
            if claim2.job is None and claim2.needs_strict_drain and paused_handles:
                drain_status = self._resume_and_drain_paused_handles_naturally(
                    paused_handles,
                    drain_deadline=drain_deadline,
                    reservation_invalidated=_reservation_invalidated,
                    require_all_resumed=True,
                )
                if drain_status == "unreserved":
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=False,
                        push_clear_heartbeat=True,
                    )
                    return
                if drain_status == "aborted":
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return
                if drain_status in ("timed_out", "none_resumed"):
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=True)
                    return

                quiesce_ok, quiet_telemetry = self._wait_for_strict_quiescence(
                    min_free_mem_gb=min_free_mem_gb,
                    should_abort=_should_abort_idle_quiesce,
                    job=reserved_job,
                    paused_handles=paused_handles,
                    drain_deadline=drain_deadline,
                )
                if not quiesce_ok:
                    if getattr(self, "_last_strict_quiesce_unreserved", False) and not idle_cap_hit[0]:
                        self._abort_strict_reservation(
                            paused_handles,
                            push_contended_heartbeat=False,
                            push_clear_heartbeat=True,
                        )
                        return
                    pure_cltm = self._is_pure_cltm_cooldown(
                        getattr(self, "_last_strict_quiesce_assessment", None),
                        quiet_telemetry,
                    )
                    with self._state_lock:
                        max_idle_now = float(self._node_config.strict_reserve_max_idle_sec)
                    yield_on_idle_cap = bool(
                        idle_cap_hit[0]
                        or (
                            max_idle_now > 0.0
                            and (time.monotonic() - idle_wait_started) >= max_idle_now
                        )
                    )
                    keep_idle_wait = bool(pure_cltm and not yield_on_idle_cap)
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=(not pure_cltm) or yield_on_idle_cap,
                        yield_on_idle_cap=yield_on_idle_cap,
                        clear_idle_wait=not keep_idle_wait,
                    )
                    if keep_idle_wait:
                        self._push_status_heartbeat()
                        self._wait_poll(min(self._config.claim_poll_sec, 0.25))
                    return

                try:
                    claim2_started = time.monotonic()
                    claim2 = self._client.claim_job(
                        self._node_id,
                        lease_ttl_sec=self._config.lease_ttl_sec,
                        telemetry=quiet_telemetry,
                        **({"protected_fingerprint": self._code_fingerprint} if self._caps.protected_placement else {}),
                    )
                except Exception:
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return

                if (
                    self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                    or self._update_draining
                ):
                    if claim2.job is not None:
                        rel_reason2 = (
                            "update_drain"
                            if (
                                self._update_draining
                                and not (
                                    self._shutdown_requested
                                    or self._drain_event.is_set()
                                    or self._stop_event.is_set()
                                )
                            )
                            else "agent_shutdown"
                        )
                        self._release_unspawned_job(claim2.job, reason=rel_reason2)
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return

            if claim2.job is None:
                # Reserved job was canceled, claimed elsewhere, or could not be admitted yet.
                self._abort_strict_reservation(
                    paused_handles,
                    push_contended_heartbeat=False,
                    push_clear_heartbeat=True,
                )
                if claim2.retry_after_sec > 0.0:
                    self._wait_poll(min(self._config.claim_poll_sec, claim2.retry_after_sec))
                return

            # Hand ownership of paused_handles & evicted_servers to the claimed job thread,
            # clearing paused_handles ONLY AFTER _spawn_job succeeds.
            unspawned_claim_job = claim2.job
            if _is_strict_job(claim2.job):
                was_degraded = bool(getattr(self, "_last_strict_quiesce_degraded", False))
                degraded_wait = getattr(self, "_last_strict_quiesce_degraded_wait_sec", None)
                last_assess = getattr(self, "_last_strict_quiesce_assessment", None)
                entry = self._spawn_job(
                    claim2.job,
                    paused_handles=list(paused_handles),
                    evicted_servers=evicted_servers,
                    skip_strict_precheck=True,
                    quiesce_degraded=was_degraded,
                    quiesce_degraded_wait_sec=degraded_wait if was_degraded else None,
                    initial_degraded_assessment=last_assess if was_degraded else None,
                    claim_started=claim2_started,
                )
                if entry is not None:
                    with self._state_lock:
                        self._strict_idle_wait_job_id = None
                        self._strict_idle_wait_started_mono = None
                    unspawned_claim_job = None
                    paused_handles.clear()
                else:
                    unspawned_claim_job = None
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
            else:
                self._resume_handles(paused_handles)
                paused_handles.clear()
                with self._state_lock:
                    self._claim_in_flight = True
                    self._reserving_strict_job_id = None
                    self._strict_idle_wait_job_id = None
                    self._strict_idle_wait_started_mono = None
                    self._state_cv.notify_all()
                try:
                    self._spawn_job(claim2.job, skip_strict_precheck=False, claim_started=claim2_started)
                    unspawned_claim_job = None
                finally:
                    with self._state_lock:
                        self._claim_in_flight = False
                        self._state_cv.notify_all()
        except Exception:
            logger.debug(
                "WorkerAgent(%s) strict reservation error for %s",
                self._node_id,
                reserved_job_id,
                exc_info=True,
            )
            if unspawned_claim_job is not None:
                try:
                    self._release_unspawned_job(unspawned_claim_job, reason="spawn_error")
                except Exception:
                    pass
            self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
        finally:
            with self._state_lock:
                self._reserving_strict_job = None

    # -----------------------------------------------------------------------
    # Per-Job Execution State Machine
    # -----------------------------------------------------------------------

    def _resolve_syncer(self, job: JobRecord) -> Any | None:
        if self._syncer is not None:
            return self._syncer
        if job.sync_mode == "bundle" or bool(job.artifacts):
            from .sync import syncer_for_mode

            cache_dir = (
                self._bundle_cache_dir
                if job.sync_mode == "bundle" and self._config.max_cached_bundles > 0
                else None
            )
            return syncer_for_mode(
                job.sync_mode,
                base_repo_dir=self._config.base_repo_dir,
                unpacked_cache_dir=cache_dir,
                max_cached_bundles=self._config.max_cached_bundles,
            )
        return None

    def _materialize_workdir(self, job: JobRecord) -> tuple[Any | None, Path | None]:
        syncer = self._resolve_syncer(job)
        if job.sync_mode == "bundle":
            assert syncer is not None
            return syncer, syncer.materialize_for_job(job, self._client, self._work_root)
        if syncer is not None and self._syncer is not None:
            return syncer, syncer.materialize_for_job(job, self._client, self._work_root)
        if job.cwd:
            workdir = Path(os.path.realpath(job.cwd))
            if not workdir.is_dir():
                raise FileNotFoundError(f"Working directory does not exist: {workdir}")
            return syncer, workdir
        return syncer, None

    def _append_terminal_receipt_marker(
        self,
        entry: _ActiveJob,
        receipt: JobReceipt,
        *,
        local_log: Path | None = None,
        log_shipper: _LocalLogShipper | None = None,
    ) -> None:
        """Best-effort append a single ``[fw-receipt]`` marker line to the job's log.

        Never alters ``last_output_at`` or ``last_log_line``, inserts a leading newline
        when the existing local log does not end with ``\\n``, and never fails job
        completion if the log file or coordinator log endpoint is unavailable.
        """
        if entry.fencing_aborted:
            return
        trigger = receipt.extra.get("termination_trigger") if isinstance(receipt.extra, Mapping) else None
        line = format_terminal_receipt_line(
            state=receipt.state,
            exit_code=receipt.exit_code,
            termination_trigger=str(trigger) if isinstance(trigger, str) else None,
            wall_s=receipt.duration_sec,
            peak_mib=receipt.peak_phys_footprint_mib,
            swap_mib=receipt.swap_delta_mib,
            artifacts=len(receipt.artifact_names),
            failure_reason=receipt.failure_reason,
        )
        payload = (line + "\n").encode("utf-8", errors="replace")
        if local_log is not None:
            needs_leading_nl = False
            try:
                if local_log.exists():
                    size = local_log.stat().st_size
                    if size > 0:
                        with open(local_log, "rb") as rf:
                            rf.seek(size - 1)
                            needs_leading_nl = rf.read(1) != b"\n"
                if needs_leading_nl:
                    payload = b"\n" + payload
                if log_shipper is not None:
                    local_log.parent.mkdir(parents=True, exist_ok=True)
                    with open(local_log, "ab") as af:
                        af.write(payload)
                        af.flush()
                    return
                if local_log.exists():
                    with open(local_log, "ab") as af:
                        af.write(payload)
                        af.flush()
            except OSError:
                if log_shipper is not None:
                    # Flush any remaining child bytes from local_log BEFORE directly
                    # shipping [fw-receipt] so log ordering is strictly preserved.
                    log_shipper.stop_and_final_flush()
                    if entry.fencing_aborted:
                        return
        try:
            self._client.append_job_logs(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                payload,
            )
        except FencingAbortError:
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            pass

    def _ship_agent_error_log(self, entry: _ActiveJob, message: str) -> None:
        """Best-effort ship an agent-generated ``[fast-worker]`` diagnostic line to job logs."""
        text = str(message or "").strip()
        if not text:
            return
        if not text.startswith("[fast-worker]"):
            text = f"[fast-worker] {text}"
        first_line = text.splitlines()[0]
        self._record_output_liveness(entry, time.time(), first_line)
        if entry.fencing_aborted:
            return
        payload = (text + "\n").encode("utf-8", errors="replace")
        try:
            self._client.append_job_logs(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                payload,
            )
        except FencingAbortError:
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            pass

    def _record_output_liveness(
        self,
        entry: _ActiveJob,
        output_at: float | None,
        log_line: str | None,
    ) -> None:
        cleaned = sanitize_log_line(log_line) if isinstance(log_line, str) else None
        parsed_ts: float | None = None
        if output_at is not None and not isinstance(output_at, bool):
            try:
                val = float(output_at)
                if math.isfinite(val):
                    parsed_ts = val
            except (TypeError, ValueError):
                parsed_ts = None
        with self._state_lock:
            if parsed_ts is not None and (
                entry.last_output_at is None or parsed_ts >= entry.last_output_at
            ):
                entry.last_output_at = parsed_ts
            if cleaned:
                entry.last_log_line = cleaned

    def _heartbeat_liveness_kwargs(self, entry: _ActiveJob) -> dict[str, Any]:
        fn = getattr(self._client, "heartbeat_job", None)
        if not callable(fn):
            return {}
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return {}
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        supports_out = has_var_kw or "last_output_at" in params
        supports_line = has_var_kw or "last_log_line" in params
        supports_phase = has_var_kw or "phase" in params
        supports_contended = has_var_kw or "contended_midrun" in params
        supports_paused_since = has_var_kw or "paused_since" in params
        supports_paused_sec = has_var_kw or "paused_sec" in params
        supports_paused_count = has_var_kw or "paused_count" in params
        supports_paused = has_var_kw or "paused" in params
        supports_paused_gpu_uma = has_var_kw or "paused_gpu_uma_mib" in params
        if (
            not supports_out
            and not supports_line
            and not supports_phase
            and not supports_contended
            and not supports_paused_since
            and not supports_paused_sec
            and not supports_paused_count
            and not supports_paused
            and not supports_paused_gpu_uma
        ):
            return {}

        with self._state_lock:
            handle = entry.handle
            last_out = entry.last_output_at
            last_line = entry.last_log_line
            phase_val = entry.phase
            contended_val = bool(entry.contended_midrun)

        is_handle_paused = False
        paused_since_val: float | None = None
        paused_sec_val: float | None = None
        paused_count_val: int | None = None
        paused_gpu_uma_val: float = 0.0
        if handle is not None:
            handle_newer_or_equal = True
            h_out = getattr(handle, "last_output_at", None)
            if h_out is not None and not isinstance(h_out, bool):
                try:
                    h_val = float(h_out)
                    if math.isfinite(h_val):
                        if last_out is None or h_val >= last_out:
                            last_out = h_val
                            handle_newer_or_equal = True
                        else:
                            handle_newer_or_equal = False
                except (TypeError, ValueError):
                    pass
            h_line = getattr(handle, "last_log_line", None)
            if isinstance(h_line, str) and h_line.strip() and (handle_newer_or_equal or not last_line):
                cleaned = sanitize_log_line(h_line)
                if cleaned:
                    last_line = cleaned
            if bool(getattr(handle, "is_running", False)) and bool(getattr(handle, "is_paused", False)):
                is_handle_paused = True
                raw_ps = getattr(handle, "paused_since", None)
                if raw_ps is not None and not isinstance(raw_ps, bool):
                    try:
                        val_ps = float(raw_ps)
                        if math.isfinite(val_ps):
                            paused_since_val = val_ps
                    except (TypeError, ValueError):
                        pass
                raw_uma = getattr(handle, "paused_gpu_uma_mib", 0.0)
                if raw_uma is not None and not isinstance(raw_uma, bool):
                    try:
                        val_uma = float(raw_uma)
                        if math.isfinite(val_uma) and val_uma >= 0.0:
                            paused_gpu_uma_val = val_uma
                    except (TypeError, ValueError):
                        pass
            raw_psec = getattr(handle, "paused_sec", None)
            if raw_psec is not None and not isinstance(raw_psec, bool):
                try:
                    val_psec = float(raw_psec)
                    if math.isfinite(val_psec) and val_psec >= 0.0:
                        paused_sec_val = val_psec
                except (TypeError, ValueError):
                    pass
            raw_pcnt = getattr(handle, "paused_count", None)
            if raw_pcnt is not None and not isinstance(raw_pcnt, bool):
                try:
                    val_pcnt = int(raw_pcnt)
                    if val_pcnt >= 0:
                        paused_count_val = val_pcnt
                except (TypeError, ValueError):
                    pass

        effective_phase = "paused" if is_handle_paused else phase_val
        extra_kw: dict[str, Any] = {}
        if supports_out and last_out is not None:
            extra_kw["last_output_at"] = last_out
        if supports_line and last_line is not None:
            extra_kw["last_log_line"] = last_line
        if supports_phase and effective_phase in ("quiescing", "running", "paused"):
            extra_kw["phase"] = effective_phase
        if supports_contended and contended_val:
            extra_kw["contended_midrun"] = True
        if supports_paused_since and is_handle_paused and paused_since_val is not None:
            extra_kw["paused_since"] = paused_since_val
        if supports_paused_sec and paused_sec_val is not None and (is_handle_paused or paused_sec_val > 0.0):
            extra_kw["paused_sec"] = paused_sec_val
        if supports_paused_count and paused_count_val is not None and (is_handle_paused or paused_count_val > 0):
            extra_kw["paused_count"] = paused_count_val
        if supports_paused and handle is not None:
            extra_kw["paused"] = bool(is_handle_paused)
        if supports_paused_gpu_uma and handle is not None:
            extra_kw["paused_gpu_uma_mib"] = float(paused_gpu_uma_val if is_handle_paused else 0.0)
        return extra_kw

    def _trigger_job_abort(self, entry: _ActiveJob, *, fencing: bool) -> None:
        with self._state_lock:
            if fencing:
                entry.fencing_aborted = True
            else:
                entry.cancel_requested = True
            entry.abort_event.set()
            self._state_cv.notify_all()
            handle = entry.handle
        if handle is not None and handle.is_running:
            reason = "fencing_abort" if fencing else "cancelled"
            try:
                handle.cancel(reason=reason)
            except Exception:
                pass

    def _trigger_job_preempt(self, entry: _ActiveJob, *, preempted_by: str | None = None) -> None:
        with self._state_lock:
            entry.preempt_requested = True
            if preempted_by and not entry.preempted_by:
                entry.preempted_by = str(preempted_by)
            entry.abort_event.set()
            handle = entry.handle
        if handle is not None and handle.is_running:
            who = entry.preempted_by or "preempted"
            reason = who if who.startswith("preempted_by:") else f"preempted_by:{who}"
            try:
                handle.cancel(reason=reason)
            except Exception:
                pass

    def _effective_entry_timeout_sec(self, entry: _ActiveJob) -> float | None:
        """Resolve effective wall-clock timeout including any monotonic running extension."""
        base = effective_wall_timeout_sec(entry.job)
        if base is None:
            return None
        with self._state_lock:
            ext = entry.extended_timeout_sec
        if ext is not None and ext > base:
            return ext
        return base

    def _apply_extended_timeout(self, entry: _ActiveJob, raw_timeout_sec: Any) -> bool:
        """Monotonically propagate a coordinator-tuned ``timeout_sec`` to an active job."""
        if (
            raw_timeout_sec is None
            or isinstance(raw_timeout_sec, bool)
            or not isinstance(raw_timeout_sec, (int, float))
            or not math.isfinite(float(raw_timeout_sec))
            or float(raw_timeout_sec) <= 0.0
        ):
            return False
        target = float(raw_timeout_sec)
        with self._state_lock:
            if (
                entry.job.spec.protected_node_id
                or entry.fencing_aborted
                or entry.cancel_requested
                or entry.preempt_requested
            ):
                return False
            base = effective_wall_timeout_sec(entry.job)
            if base is None:
                return False
            cur_eff = (
                entry.extended_timeout_sec
                if (entry.extended_timeout_sec is not None and entry.extended_timeout_sec > base)
                else base
            )
            if target > cur_eff:
                entry.extended_timeout_sec = target
            apply_val = entry.extended_timeout_sec
            handle = entry.handle
        if apply_val is not None and handle is not None and handle.is_running:
            extend_fn = getattr(handle, "extend_timeout", None)
            if callable(extend_fn):
                try:
                    return bool(extend_fn(apply_val))
                except Exception:
                    return False
        return False

    def _apply_heartbeat_timeout(self, entry: _ActiveJob, res: Any) -> bool:
        """Apply a heartbeat's ``timeout_sec`` only when the response is not aborting/cancelling/preempting."""
        if (
            getattr(res, "abort", False)
            or getattr(res, "cancel_requested", False)
            or getattr(res, "preempt_requested", False)
        ):
            return False
        return self._apply_extended_timeout(entry, getattr(res, "timeout_sec", None))

    def _job_lease_heartbeat_loop(
        self,
        entry: _ActiveJob,
        stop_event: threading.Event,
    ) -> None:
        interval = max(
            0.02,
            min(self._config.lease_heartbeat_sec, self._config.lease_ttl_sec / 3.0),
        )
        while not stop_event.wait(timeout=interval):
            if entry.fencing_aborted:
                break
            try:
                liveness_kw = self._heartbeat_liveness_kwargs(entry)
                sent_at = time.monotonic()
                res = self._client.heartbeat_job(
                    entry.job.job_id,
                    self._node_id,
                    entry.fencing_token,
                    lease_ttl_sec=self._config.lease_ttl_sec,
                    **liveness_kw,
                )
            except (FencingAbortError, NotFoundError):
                self._trigger_job_abort(entry, fencing=True)
                break
            except Exception:
                continue

            if res.abort:
                self._trigger_job_abort(entry, fencing=True)
                break
            if (self._resident or entry.job.spec.protected_node_id) and getattr(res, "lease_expires_at", None):
                # A blocked or delayed renewal cannot revive an expired claim.
                now = time.monotonic()
                if now < entry.lease_until:
                    entry.lease_until = min(sent_at + self._config.lease_ttl_sec,
                                            now + res.lease_expires_at - time.time())
            if res.cancel_requested and not entry.cancel_requested:
                self._trigger_job_abort(entry, fencing=False)
            elif getattr(res, "preempt_requested", False) and not entry.preempt_requested:
                self._trigger_job_preempt(
                    entry,
                    preempted_by=getattr(res, "preempted_by", None),
                )
            else:
                self._apply_heartbeat_timeout(entry, res)
                hb_ack_timeout = min(2.0, max(0.5, float(self._config.lease_ttl_sec) / 4.0))
                pause_req = bool(getattr(res, "pause_requested", False))
                if pause_req and (entry.job.pausable or entry.job.gpu_pausable):
                    self._pause_entry(entry, reason="user", ack_timeout_sec=hb_ack_timeout)
                elif not pause_req:
                    with self._state_lock:
                        is_gpu_entry = entry.job.workload_class in GPU_WORKLOAD_CLASSES
                        should_clear_user = bool(entry.user_paused)
                        should_retry_cpu_pending = bool(
                            not is_gpu_entry
                            and entry.resume_pending
                            and not self._kernel_memory_pressured
                            and not self._kernel_memory_critical
                            and not entry.strict_paused
                            and not entry.preempt_paused
                            and not entry.pressure_paused
                        )
                    if should_clear_user or should_retry_cpu_pending:
                        self._resume_entry_if_eligible(
                            entry,
                            clear_user=should_clear_user,
                            ack_timeout_sec=hb_ack_timeout,
                        )

    def _spawn_job(
        self,
        job: JobRecord,
        *,
        paused_handles: list[RunningProcessHandle] | None = None,
        evicted_servers: list[str] | None = None,
        skip_strict_precheck: bool = False,
        quiesce_degraded: bool = False,
        quiesce_degraded_wait_sec: float | None = None,
        initial_degraded_assessment: BurdenAssessment | None = None,
        claim_started: float | None = None,
    ) -> _ActiveJob | None:
        entry = _ActiveJob(
            job=job,
            fencing_token=int(job.fencing_token),
            paused_handles=list(paused_handles or ()),
            evicted_servers=list(evicted_servers or ()),
            quiesce_degraded=bool(quiesce_degraded),
            quiesce_degraded_wait_sec=quiesce_degraded_wait_sec,
        )
        if job.spec.protected_node_id:
            # Count request latency against the lease even if clocks differ.
            if claim_started is not None and job.lease_expires_at and job.started_at:
                entry.lease_until = claim_started + min(
                    self._config.lease_ttl_sec, job.lease_expires_at - job.started_at
                )
        elif self._resident and job.lease_expires_at:
            entry.lease_until = time.monotonic() + min(
                self._config.lease_ttl_sec, job.lease_expires_at - time.time()
            )
        if quiesce_degraded and initial_degraded_assessment is not None:
            self._record_contender_sample(
                entry,
                sample=initial_degraded_assessment.telemetry,
                q_report=initial_degraded_assessment.quiescence,
                phase_label="admit_degraded",
            )
        thread = threading.Thread(
            target=self._run_job,
            args=(entry,),
            kwargs={"skip_strict_precheck": skip_strict_precheck},
            name=f"fw-job-{job.job_id}",
            daemon=True,
        )
        entry.thread = thread
        aborted_reason: str | None = None
        with self._state_lock:
            if (
                self._shutdown_requested
                or self._drain_event.is_set()
                or self._stop_event.is_set()
            ):
                aborted_reason = "agent_shutdown"
            elif self._update_draining:
                aborted_reason = "update_drain"
            elif job.workload_class in GPU_WORKLOAD_CLASSES:
                gpu_concurrency = (
                    1 if self._config.gpu_slots is None else int(self._config.gpu_slots)
                )
                if bool(self._gpu_resuming_job_ids) or (
                    gpu_concurrency <= 1
                    and self._has_other_active_gpu_job_locked(
                        job.job_id,
                        ignore_strict_reservation=skip_strict_precheck,
                    )
                ):
                    aborted_reason = "gpu_slot_resumed"
            if aborted_reason is None:
                prev_reserving = self._reserving_strict_job_id
                self._active_jobs[job.job_id] = entry
                if _is_strict_job(job):
                    self._reserving_strict_job_id = job.job_id
                if job.workload_class in GPU_WORKLOAD_CLASSES:
                    for other_id, other_entry in self._active_jobs.items():
                        if other_id != job.job_id and other_entry.job.gpu_pausable:
                            other_entry.preempt_backoff_strikes = 0
                            other_entry.preempt_unclaimed_ticks = 0
                self._job_threads.add(thread)
                try:
                    thread.start()
                except Exception:
                    self._active_jobs.pop(job.job_id, None)
                    self._job_threads.discard(thread)
                    self._reserving_strict_job_id = prev_reserving
                    self._state_cv.notify_all()
                    raise
                self._state_cv.notify_all()
        if aborted_reason is not None:
            self._release_unspawned_job(job, reason=aborted_reason)
            return None
        return entry

    def _safe_release_job(self, entry: _ActiveJob, *, reason: str) -> None:
        if entry.fencing_aborted:
            return
        if entry.handle is None and _is_headroom_gpu_job(entry.job):
            with self._state_lock:
                entry.released_prespawn = True
        try:
            self._client.release_job(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                reason=reason,
            )
        except FencingAbortError:
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            logger.debug(
                "WorkerAgent(%s) release_job(%s, reason=%s) failed",
                self._node_id,
                entry.job.job_id,
                reason,
                exc_info=True,
            )

    def _should_abort_complete_retry(self, entry: _ActiveJob) -> bool:
        """Return True when shutdown teardown, stop, fencing, or non-user-cancel abort should stop retries."""
        return bool(
            entry.fencing_aborted
            or self._stop_event.is_set()
            or self._teardown_abort_event.is_set()
            or (
                entry.abort_event.is_set()
                and not (entry.cancel_requested and not self._shutdown_requested)
            )
        )

    def _wait_complete_retry(self, entry: _ActiveJob, sleep_sec: float) -> bool:
        """Sleep up to ``sleep_sec`` between ``complete_job`` retries; return True if aborted."""
        sleep_until = time.monotonic() + max(0.0, float(sleep_sec))
        with self._state_lock:
            while True:
                if self._should_abort_complete_retry(entry):
                    return True
                rem = sleep_until - time.monotonic()
                if rem <= 0.0:
                    return False
                self._state_cv.wait(timeout=min(rem, 0.05))

    def _safe_complete_job(
        self,
        entry: _ActiveJob,
        *,
        state: JobState | str,
        exit_code: int | None,
        failure_reason: str | None,
        receipt: JobReceipt,
        artifact_ids: list[str],
    ) -> None:
        if entry.fencing_aborted:
            return
        receipt_dict = receipt.to_dict()
        budget_sec = min(15.0, max(2.0, float(self._config.lease_ttl_sec) / 2.0))
        override_budget = getattr(self, "_complete_retry_budget_sec", None)
        if override_budget is not None:
            budget_sec = max(0.0, float(override_budget))
        base_sleep = max(0.01, float(getattr(self, "_complete_retry_initial_sleep_sec", 0.2)))
        max_sleep = max(base_sleep, float(getattr(self, "_complete_retry_max_sleep_sec", 1.0)))
        deadline = time.monotonic() + budget_sec
        backoff = base_sleep
        attempt = 0
        while True:
            if entry.fencing_aborted:
                return
            attempt += 1
            try:
                self._client.complete_job(
                    entry.job.job_id,
                    self._node_id,
                    entry.fencing_token,
                    state=state,
                    exit_code=exit_code,
                    failure_reason=failure_reason,
                    receipt=receipt_dict,
                    artifact_ids=artifact_ids,
                )
                return
            except FencingAbortError:
                self._trigger_job_abort(entry, fencing=True)
                return
            except Exception as exc:
                if not _is_retryable_complete_error(exc):
                    logger.debug(
                        "WorkerAgent(%s) complete_job(%s) failed",
                        self._node_id,
                        entry.job.job_id,
                        exc_info=True,
                    )
                    return
                if _is_transport_error(exc):
                    self._try_bonjour_rebind(reason="complete_job_retry")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0 or self._should_abort_complete_retry(entry):
                    logger.warning(
                        "WorkerAgent(%s) complete_job(%s) failed after %d attempt(s): %s",
                        self._node_id,
                        entry.job.job_id,
                        attempt,
                        exc,
                    )
                    return
                sleep_sec = min(backoff, max_sleep, remaining)
                logger.debug(
                    "WorkerAgent(%s) complete_job(%s) attempt %d transient error (%s); retrying in %.2fs",
                    self._node_id,
                    entry.job.job_id,
                    attempt,
                    exc,
                    sleep_sec,
                )
                if self._wait_complete_retry(entry, sleep_sec):
                    return
                backoff = min(max_sleep, backoff * 2.0)

    def _assemble_receipt(
        self,
        *,
        entry: _ActiveJob,
        exec_receipt: ExecutionReceipt | None,
        state: str,
        exit_code: int | None,
        failure_reason: str | None,
        pre_sample: HostBurdenSample | None,
        post_sample: HostBurdenSample | None,
        pre_contenders: int,
        artifact_names: list[str],
        pinned_cores: list[int] | None,
        extra: dict[str, Any] | None = None,
    ) -> JobReceipt:
        job = entry.job
        swap_start = pre_sample.swap_used_mib if pre_sample is not None else None
        swap_end = post_sample.swap_used_mib if post_sample is not None else None
        swap_delta = (
            round(swap_end - swap_start, 3)
            if (swap_start is not None and swap_end is not None)
            else None
        )
        pre_swapouts = getattr(pre_sample, "vm_swapouts", None) if pre_sample is not None else None
        post_swapouts = (
            getattr(post_sample, "vm_swapouts", None) if post_sample is not None else None
        )
        vm_swapouts_delta = (
            int(post_swapouts) - int(pre_swapouts)
            if (
                pre_swapouts is not None
                and post_swapouts is not None
                and int(post_swapouts) >= int(pre_swapouts)
            )
            else None
        )
        pre_pageouts = getattr(pre_sample, "vm_pageouts", None) if pre_sample is not None else None
        post_pageouts = (
            getattr(post_sample, "vm_pageouts", None) if post_sample is not None else None
        )
        vm_pageouts_delta = (
            int(post_pageouts) - int(pre_pageouts)
            if (
                pre_pageouts is not None
                and post_pageouts is not None
                and int(post_pageouts) >= int(pre_pageouts)
            )
            else None
        )
        started_at = exec_receipt.started_at if exec_receipt is not None else time.time()
        finished_at = exec_receipt.finished_at if exec_receipt is not None else started_at
        duration_sec = exec_receipt.duration_s if exec_receipt is not None else 0.0
        queue_wait_sec = (
            round(max(0.0, started_at - float(job.enqueued_at)), 3)
            if job.enqueued_at and float(job.enqueued_at) > 0.0
            else None
        )
        peak_fp = exec_receipt.peak_pgrp_footprint_mib if exec_receipt is not None else None
        peak_rss = (
            peak_fp
            if (peak_fp is not None and self._hw.os.lower() == "linux")
            else None
        )
        pre_cltm = pre_sample.gpu_cltm_clamped_frac if pre_sample is not None else None
        post_cltm = post_sample.gpu_cltm_clamped_frac if post_sample is not None else None
        with self._state_lock:
            during_cltm = entry.max_during_cltm_frac
            rec_max_during_cnt = entry.max_during_contender_count
            rec_ext_agx_ticks = entry.during_external_agx_ticks
            rec_cltm_ticks = entry.during_cltm_clamped_ticks
            rec_during_ticks_all = entry.during_total_ticks
            rec_coexec_cpu = int(entry.managed_coexec_cpu_jobs)
            rec_coexec_mem = int(entry.managed_coexec_mem_jobs)
        cltm_candidates = [
            float(v)
            for v in (pre_cltm, post_cltm, during_cltm)
            if v is not None
        ]
        cltm: float | None = max(cltm_candidates) if cltm_candidates else None

        paused_sec = (
            round(min(duration_sec, max(0.0, float(exec_receipt.paused_s))), 3)
            if exec_receipt is not None
            else 0.0
        )
        paused_count = int(exec_receipt.paused_count) if exec_receipt is not None else 0
        exec_duration_sec = (
            round(max(0.0, float(exec_receipt.exec_duration_s)), 3)
            if (exec_receipt is not None and exec_receipt.exec_duration_s is not None)
            else round(max(0.0, duration_sec - paused_sec), 3)
        )
        timed_out_while_paused = bool(
            state == str(JobState.TIMED_OUT)
            and exec_receipt is not None
            and bool(exec_receipt.paused_at_exit)
        )

        merged_extra: dict[str, Any] = {}
        if exec_receipt is not None:
            merged_extra.update(
                {
                    "end_pgrp_footprint_mib": exec_receipt.end_pgrp_footprint_mib,
                    "log_bytes_written": exec_receipt.log_bytes_written,
                    "log_truncated": exec_receipt.log_truncated,
                    "paused_count": paused_count,
                    "paused_sec": paused_sec,
                    "exec_duration_sec": exec_duration_sec,
                    "paused_at_exit": bool(exec_receipt.paused_at_exit),
                    "placement_warnings": list(exec_receipt.placement_warnings),
                }
            )
            peak_inst_fp = getattr(exec_receipt, "peak_inst_pgrp_footprint_mib", None)
            if peak_inst_fp is not None:
                merged_extra["peak_inst_pgrp_footprint_mib"] = peak_inst_fp
            max_proc_lmax_fp = getattr(exec_receipt, "max_proc_lifetime_max_footprint_mib", None)
            if max_proc_lmax_fp is not None:
                merged_extra["max_proc_lifetime_max_footprint_mib"] = max_proc_lmax_fp
            if timed_out_while_paused:
                merged_extra["timed_out_while_paused"] = True
        if (
            pre_sample is not None
            and post_sample is not None
            and pre_sample.agx_recovery_count is not None
            and post_sample.agx_recovery_count is not None
        ):
            merged_extra["agx_recovery_count_delta"] = int(post_sample.agx_recovery_count) - int(
                pre_sample.agx_recovery_count
            )
        if job.quiesce in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED) and pre_sample is not None:
            merged_extra["cpu_util_start_pct"] = pre_sample.cpu_util_pct
            merged_extra["requested_cpu_cores"] = job.cpu_cores
        if pre_cltm is not None:
            merged_extra["pre_cltm_frac"] = round(float(pre_cltm), 4)
        if post_cltm is not None:
            merged_extra["post_cltm_frac"] = round(float(post_cltm), 4)
        if during_cltm is not None:
            merged_extra["max_during_cltm_frac"] = round(float(during_cltm), 4)
        if rec_during_ticks_all > 0:
            merged_extra["max_during_contender_count"] = int(rec_max_during_cnt)
            if rec_ext_agx_ticks > 0:
                merged_extra["during_external_agx_ticks"] = int(rec_ext_agx_ticks)
            if rec_cltm_ticks > 0:
                merged_extra["during_cltm_clamped_ticks"] = int(rec_cltm_ticks)
        if rec_coexec_cpu > 0:
            merged_extra["managed_coexec_cpu_jobs"] = rec_coexec_cpu
        if rec_coexec_mem > 0:
            merged_extra["managed_coexec_mem_jobs"] = rec_coexec_mem
        if entry.git_dirty is True:
            merged_extra["git_dirty_note"] = "working tree had uncommitted tracked changes at launch"
        if extra:
            merged_extra.update(extra)
        # Deduplicate contenders_seen across top-level extra and any caller-provided
        # launch_assessment so receipts store a single bounded normalized list at
        # receipt.extra["contenders_seen"] and never duplicate it inside launch_assessment.
        raw_in_la = merged_extra.get("launch_assessment")
        la_in_seen = raw_in_la.get("contenders_seen") if isinstance(raw_in_la, Mapping) else None
        if "contenders_seen" in merged_extra or la_in_seen is not None:
            dedup_seen: set[str] = set()
            for src in (merged_extra.get("contenders_seen"), la_in_seen):
                if isinstance(src, (list, tuple, set)):
                    for item in src:
                        if isinstance(item, str):
                            norm_tag = item.split("(", 1)[0].strip()
                            if norm_tag:
                                dedup_seen.add(norm_tag)
            merged_extra["contenders_seen"] = sorted(dedup_seen)[:64]

        with self._state_lock:
            cltm_threshold = float(self._node_config.cltm_clamp_threshold)
            swap_halt_mib = float(self._node_config.swap_delta_halt_mib)

        receipt = JobReceipt(
            schema_version=RECEIPT_SCHEMA_VERSION,
            job_id=job.job_id,
            node_id=self._node_id,
            attempt=max(1, int(job.attempts)),
            fencing_token=entry.fencing_token,
            queue=job.queue,
            workload_class=str(job.workload_class),
            state=state,
            exit_code=exit_code,
            failure_reason=failure_reason,
            started_at=started_at,
            finished_at=finished_at,
            duration_sec=duration_sec,
            exec_duration_sec=exec_duration_sec,
            paused_sec=paused_sec,
            paused_count=paused_count,
            timed_out_while_paused=timed_out_while_paused,
            queue_wait_sec=queue_wait_sec,
            swap_start_mib=swap_start,
            swap_end_mib=swap_end,
            swap_delta_mib=swap_delta,
            vm_swapouts_delta=vm_swapouts_delta,
            vm_pageouts_delta=vm_pageouts_delta,
            free_uma_start_gb=pre_sample.free_uma_gb if pre_sample is not None else None,
            free_uma_end_gb=post_sample.free_uma_gb if post_sample is not None else None,
            peak_rss_mib=peak_rss,
            peak_phys_footprint_mib=peak_fp,
            agx_util_start_pct=pre_sample.agx_device_util_pct if pre_sample is not None else None,
            agx_util_end_pct=post_sample.agx_device_util_pct if post_sample is not None else None,
            gpu_cltm_frac=cltm,
            thermal_state_start=pre_sample.thermal_state if pre_sample is not None else None,
            thermal_state_end=post_sample.thermal_state if post_sample is not None else None,
            quiesce_mode=str(job.quiesce),
            quiescence_contenders_start=int(pre_contenders),
            evicted_servers=list(entry.evicted_servers),
            placement_backend=type(self._placement).__name__,
            core_tier_applied=(
                exec_receipt.placement_tier if exec_receipt is not None else str(job.core_tier)
            ),
            pinned_cores=list(pinned_cores) if pinned_cores is not None else None,
            demotions_count=exec_receipt.demoted_count if exec_receipt is not None else 0,
            legacy_lock_path=exec_receipt.legacy_lock_path if exec_receipt is not None else None,
            artifact_names=list(artifact_names),
            git_head=entry.git_head,
            git_dirty=entry.git_dirty,
            extra=merged_extra,
        )
        receipt.extra["termination_trigger"] = classify_termination_trigger(
            state=state,
            exit_code=exit_code,
            failure_reason=failure_reason,
            extra=merged_extra,
        )
        receipt.valid_row61 = compute_valid_row61(
            receipt,
            cltm_clamp_threshold=cltm_threshold,
        )
        launch_assessment = assess_launch_and_timing(
            receipt,
            cltm_clamp_threshold=cltm_threshold,
            swap_delta_halt_mib=swap_halt_mib,
        )
        launch_assessment.pop("contenders_seen", None)
        receipt.extra["timing_grade"] = launch_assessment["timing_grade"]
        receipt.extra["launch_assessment"] = launch_assessment
        if job.quiesce == QuiesceMode.PAIRED:
            receipt.extra["paired_valid"] = bool(launch_assessment["paired_valid"])
        if (
            peak_fp is not None
            and not isinstance(peak_fp, bool)
            and math.isfinite(float(peak_fp))
            and float(peak_fp) > 0.0
        ):
            # When mem_gb_auto=True and auto-calibration already raised the floor, compare
            # against the calibrated effective mem_gb so we don't perpetually nag the caller
            # after auto-calibration already fixed it. When explicit --mem-gb was passed
            # (mem_gb_auto=False), compare against mem_gb_declared so hardcoded under-declarations
            # still warn.
            if job.spec.mem_gb_auto and job.spec.mem_gb_calibrated_from:
                baseline_mem_gb = float(job.spec.mem_gb)
            else:
                baseline_mem_gb = float(
                    job.spec.mem_gb_declared
                    if job.spec.mem_gb_declared is not None
                    else job.spec.mem_gb
                )
            peak_gb = float(peak_fp) / 1024.0
            if (
                math.isfinite(baseline_mem_gb)
                and baseline_mem_gb > 0.0
                and peak_gb > max(4.0, 1.5 * baseline_mem_gb)
            ):
                recommended_gb = round(math.ceil(peak_gb * 1.10 * 10.0 - 1e-9) / 10.0, 1)
                receipt.extra["mem_under_declared"] = {
                    "declared_mem_gb": round(baseline_mem_gb, 2),
                    "peak_phys_footprint_gb": round(peak_gb, 2),
                    "ratio": round(peak_gb / baseline_mem_gb, 2),
                    "recommended_mem_gb": recommended_gb,
                }
        baseline_est_sec = float(
            job.spec.est_sec_declared
            if job.spec.est_sec_declared is not None
            else job.spec.est_sec
        )
        if (
            math.isfinite(baseline_est_sec)
            and baseline_est_sec > 0.0
            and math.isfinite(float(exec_duration_sec))
            and float(exec_duration_sec) > max(60.0, 5.0 * baseline_est_sec)
        ):
            receipt.extra["est_sec_overrun"] = {
                "declared_est_sec": round(baseline_est_sec, 1),
                "actual_exec_sec": round(float(exec_duration_sec), 1),
                "ratio": round(float(exec_duration_sec) / baseline_est_sec, 2),
            }
        return receipt

    def _can_admit_headroom_agx_degraded(
        self,
        *,
        job: JobRecord | None,
        q_report: QuiescenceReport | None,
        quiescence_error: bool = False,
        external_flock_held: bool = False,
        now: float | None = None,
        prespawn_elapsed_sec: float = 0.0,
    ) -> tuple[bool, float, float | None]:
        """Return ``(allowed, waited_sec, wait_limit_sec)`` for HEADROOM/PAIRED compositor-AGX fallback."""
        if job is None or not _is_timed_non_strict_job(job):
            return False, 0.0, None
        with self._state_lock:
            cfg = self._node_config
            clock_anchor = self._coordinator_clock_anchor
        eff_wait = resolve_headroom_agx_wait_sec(job, cfg)
        if eff_wait is None:
            return False, 0.0, None
        waited = _coordinator_wait_sec(
            job,
            now=now,
            elapsed_sec=prespawn_elapsed_sec,
            coordinator_clock_anchor=clock_anchor,
        )
        if waited < eff_wait:
            return False, waited, eff_wait
        if quiescence_error or q_report is None:
            return False, waited, eff_wait
        if external_flock_held or bool(q_report.external_flock_held):
            return False, waited, eff_wait
        if int(q_report.contender_count) > 0:
            return False, waited, eff_wait
        return True, waited, eff_wait

    def _assess_prespawn_timed_blocker(
        self,
        job: JobRecord,
        sample: HostBurdenSample,
        q_report: QuiescenceReport | None,
        snap: dict[str, Any],
        *,
        now: float | None = None,
        quiescence_error: bool = False,
        external_flock_held: bool = False,
        prespawn_elapsed_sec: float = 0.0,
    ) -> str | None:
        """Dynamic pre-spawn throttle/contention check for timed HEADROOM & PAIRED jobs."""
        with self._state_lock:
            cfg = self._node_config
        vm_p = str(sample.vm_pressure or "normal").strip().lower()
        if vm_p not in ("normal", "unknown"):
            return f"vm_pressure_{vm_p}"
        therm = _normalize_thermal_state(sample.thermal_state)
        therm_order = {"nominal": 0, "fair": 1, "serious": 2, "critical": 3}
        back_lvl = _normalize_thermal_state(cfg.thermal_backpressure_level)
        if (
            therm in therm_order
            and back_lvl in therm_order
            and therm_order[therm] >= therm_order[back_lvl]
        ):
            return f"thermal_backpressure({therm})"
        if (
            sample.gpu_cltm_clamped_frac is not None
            and float(sample.gpu_cltm_clamped_frac) > float(cfg.cltm_clamp_threshold)
        ):
            return (
                f"cltm_clamped({float(sample.gpu_cltm_clamped_frac):.2f}"
                f">{float(cfg.cltm_clamp_threshold):.2f})"
            )
        agx_util = (
            float(sample.agx_device_util_pct)
            if sample.agx_device_util_pct is not None
            else (
                float(q_report.agx_util_pct)
                if (q_report is not None and q_report.agx_util_pct is not None)
                else None
            )
        )
        if (
            job.quiesce in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED)
            and job.workload_class not in GPU_WORKLOAD_CLASSES
            and int(snap.get("active_gpu", 0)) > 0
        ):
            return (
                "phasegate_paired_during_gpu"
                if job.quiesce == QuiesceMode.PAIRED
                else "phasegate_headroom_during_gpu"
            )
        if _is_headroom_gpu_job(job):
            if int(snap.get("active_mem", 0) or 0) > 0:
                return "phasegate_headroom_active_mem_heavy"
            if int(snap.get("active_cpu", 0) or 0) > 0:
                return "phasegate_headroom_active_cpu"
        if (
            int(snap.get("active_gpu", 0)) == 0
            and agx_util is not None
            and agx_util >= STRICT_MAX_AGX_UTIL_PCT
        ):
            degraded_ok, _, _ = self._can_admit_headroom_agx_degraded(
                job=job,
                q_report=q_report,
                quiescence_error=quiescence_error,
                external_flock_held=external_flock_held,
                now=now,
                prespawn_elapsed_sec=prespawn_elapsed_sec,
            )
            if not degraded_ok:
                return f"external_agx_busy({agx_util:.1f}%)"
        if (
            job.quiesce == QuiesceMode.PAIRED
            and sample.swap_delta_10s_mib is not None
            and float(sample.swap_delta_10s_mib) > 0.0
        ):
            return f"paired_swap_delta({float(sample.swap_delta_10s_mib):.1f}MiB)"
        if (
            sample.cpu_util_pct is not None
            and 0.0 <= float(sample.cpu_util_pct) <= 100.0
            and self._hw.cpu_cores > 0
            and job.cpu_cores > 0
        ):
            idle_cores = self._hw.cpu_cores * (100.0 - float(sample.cpu_util_pct)) / 100.0
            if self._hw.cgroup_cpu_limit is not None:
                quota_left = max(
                    0.0, self._hw.cgroup_cpu_limit - int(snap.get("active_cpu_cores", 0))
                )
                idle_cores = min(idle_cores, quota_left)
            if idle_cores + 1e-6 < float(job.cpu_cores):
                return f"cpu_headroom({idle_cores:.2f}<{job.cpu_cores})"
        return None

    def _handle_strict_precheck_failure(self, entry: _ActiveJob) -> None:
        if entry.fencing_aborted:
            return
        if (
            self._shutdown_requested
            or self._drain_event.is_set()
            or self._stop_event.is_set()
        ):
            self._safe_release_job(entry, reason="agent_shutdown")
            return
        if self._update_draining:
            with self._state_lock:
                if self._reserving_strict_job_id == entry.job.job_id:
                    self._reserving_strict_job_id = None
                self._state_cv.notify_all()
            self._safe_release_job(entry, reason="update_drain")
            return
        if entry.cancel_requested:
            with self._state_lock:
                if self._reserving_strict_job_id == entry.job.job_id:
                    self._reserving_strict_job_id = None
            receipt = self._assemble_receipt(
                entry=entry,
                exec_receipt=None,
                state=str(JobState.CANCELLED),
                exit_code=None,
                failure_reason="cancelled",
                pre_sample=None,
                post_sample=None,
                pre_contenders=0,
                artifact_names=[],
                pinned_cores=None,
            )
            self._append_terminal_receipt_marker(entry, receipt)
            self._safe_complete_job(
                entry,
                state=JobState.CANCELLED,
                exit_code=None,
                failure_reason="cancelled",
                receipt=receipt,
                artifact_ids=[],
            )
            return
        with self._state_lock:
            if self._reserving_strict_job_id == entry.job.job_id:
                self._reserving_strict_job_id = None
            self._strict_contended_until = (
                time.monotonic() + _STRICT_CONTENDED_COOLDOWN_SEC
            )
            self._heartbeat_epoch += 1
        self._push_status_heartbeat(
            override_state=BurdenState.CONTENDED_EXTERNAL,
            exclude_job_id=entry.job.job_id,
        )
        self._safe_release_job(entry, reason="strict_quiescence_contended")

    def _check_protected_claim(self, entry: _ActiveJob) -> None:
        job = entry.job
        job.spec.validate()
        if (job.spec.protected_node_id != self._node_id or job.node_id != self._node_id
                or job.attempts != 1 or job.fencing_token != 1 or entry.fencing_token != 1
                or job.preempted_by or job.cancel_requested or job.preempt_requested
                or self._caps.protected_placement != 1 or not self._protected_lock
                or self._node_config.legacy_gpu_lock_path != self._protected_lock
                or compute_code_fingerprint() != self._code_fingerprint):
            raise ValidationError("protected claim does not match the installed worker")
        if entry.abort_event.is_set() or time.monotonic() >= entry.lease_until:
            raise ValidationError("expired protected claim")

    def _run_job(self, entry: _ActiveJob, *, skip_strict_precheck: bool = False) -> None:
        job = entry.job
        hb_stop = threading.Event()
        hb_thread = threading.Thread(
            target=self._job_lease_heartbeat_loop,
            args=(entry, hb_stop),
            name=f"fw-lease-{job.job_id}",
            daemon=True,
        )
        hb_thread.start()

        syncer: Any | None = None
        workdir: Path | None = None
        materialized = False
        retain_workdir_for_rsync = False
        local_log = self._agent_logs_dir / f"{job.job_id}_{entry.fencing_token}.log"
        resident_run = None
        protected = job.spec.protected_node_id is not None or job.spec.protected_command
        probe_dir = None
        log_shipper: _LocalLogShipper | None = None
        pre_sample: HostBurdenSample | None = None
        pre_contenders = 0

        try:
            if protected:
                try:
                    self._check_protected_claim(entry)
                except ValidationError:
                    self._safe_release_job(entry, reason="invalid_protected_claim")
                    return
            use_resident = False
            if self._resident and (job.workload_class in GPU_WORKLOAD_CLASSES or _is_strict_job(job)):
                from .resident import eligible

                use_resident = (
                    not protected
                    and eligible(job, self._node_id)
                    and not _is_strict_job(job)
                    and not job.gpu_pausable
                )
                if not use_resident:
                    # Materialization and preflight can consume the job's memory budget.
                    self._resident.retire()
            # -1. Zero-lock --preflight check BEFORE eviction, strict quiescence, demotion, or flock.
            preflight_cmd = (job.preflight_cmd or "").strip()
            if preflight_cmd:
                try:
                    syncer, workdir = self._materialize_workdir(job)
                    materialized = True
                except FencingAbortError:
                    self._trigger_job_abort(entry, fencing=True)
                    return
                except Exception as exc:
                    failure_reason = f"sync_error:{type(exc).__name__}:{exc}"
                    self._ship_agent_error_log(
                        entry,
                        f"[fast-worker] preflight sync failed on {self._node_id}: {failure_reason}",
                    )
                    hb_stop.set()
                    hb_thread.join(timeout=5.0)
                    if entry.fencing_aborted:
                        return
                    receipt = self._assemble_receipt(
                        entry=entry,
                        exec_receipt=None,
                        state=str(JobState.FAILED),
                        exit_code=None,
                        failure_reason=failure_reason,
                        pre_sample=None,
                        post_sample=None,
                        pre_contenders=0,
                        artifact_names=[],
                        pinned_cores=None,
                    )
                    self._append_terminal_receipt_marker(entry, receipt)
                    self._safe_complete_job(
                        entry,
                        state=JobState.FAILED,
                        exit_code=None,
                        failure_reason=receipt.failure_reason,
                        receipt=receipt,
                        artifact_ids=[],
                    )
                    return

                entry.git_head, entry.git_dirty = _probe_git_state(workdir)
                if entry.fencing_aborted:
                    return

                wall_cap = self._effective_entry_timeout_sec(entry)
                preflight_timeout = min(
                    _PREFLIGHT_MAX_TIMEOUT_SEC,
                    wall_cap if wall_cap is not None else _PREFLIGHT_MAX_TIMEOUT_SEC,
                )
                with self._state_lock:
                    pf_uma_frac = self._node_config.max_uma_fraction
                pf_safe_wired = compute_safe_wired_limit_bytes(
                    self._hw.mem_gb if self._hw.mem_gb > 0.0 else None,
                    max_uma_fraction=pf_uma_frac,
                    mem_limit_gb=job.mem_limit_gb,
                )
                pf_base_env = dict(os.environ)
                for _stale_lock_key in (
                    M4_LOCK_HELD_ENV,
                    GENERIC_GPU_LOCK_HELD_ENV,
                    GPU_LOCK_HELD_PATH_ENV,
                ):
                    pf_base_env.pop(_stale_lock_key, None)
                pf_spec_env = entry.child_env(self._node_id)
                if job.sync_mode == "bundle" and job.python_mode != "none" and workdir is not None:
                    from .sync import resolve_bundle_execution

                    pf_base_repo = getattr(syncer, "base_repo_dir", None) or self._config.base_repo_dir
                    _, pf_spec_env = resolve_bundle_execution(
                        ["sh", "-c", preflight_cmd],
                        pf_spec_env,
                        workdir=workdir,
                        sync_mode=job.sync_mode,
                        python_mode=job.python_mode,
                        base_repo_dir=pf_base_repo,
                        base_env=pf_base_env,
                    )
                preflight_env = build_child_env(
                    base_env=pf_base_env,
                    spec_env=pf_spec_env,
                    host_ram_gb=self._hw.mem_gb if self._hw.mem_gb > 0.0 else None,
                    max_uma_fraction=pf_uma_frac,
                    safe_wired_limit_bytes=pf_safe_wired,
                    mlx_cache_limit_bytes=self._resolved_mlx_cache_limit_bytes(),
                    timeout_sec=preflight_timeout if preflight_timeout > 0.0 else None,
                    mem_limit_gb=job.mem_limit_gb,
                    clear_m4_lock_env_key=M4_LOCK_HELD_ENV,
                )
                for _stale_lock_key in (
                    M4_LOCK_HELD_ENV,
                    GENERIC_GPU_LOCK_HELD_ENV,
                    GPU_LOCK_HELD_PATH_ENV,
                    "FAST_WORKER_PAUSABLE",
                    "FAST_WORKER_DEMOTABLE",
                ):
                    preflight_env.pop(_stale_lock_key, None)
                def _on_preflight_spawn(pf_pid: int, pf_pgid: int) -> None:
                    with self._state_lock:
                        entry.preflight_pid = pf_pid
                        entry.preflight_pgid = pf_pgid

                try:
                    pf_ok, pf_rc, pf_err, pf_log = _run_preflight_cmd(
                        preflight_cmd,
                        cwd=workdir,
                        env=preflight_env,
                        timeout_sec=preflight_timeout,
                        abort_event=entry.abort_event,
                        stop_event=self._stop_event,
                        on_spawn=_on_preflight_spawn,
                    )
                finally:
                    with self._state_lock:
                        entry.preflight_pid = None
                        entry.preflight_pgid = None
                if entry.fencing_aborted:
                    return
                if not pf_ok:
                    if self._shutdown_requested or self._drain_event.is_set() or self._stop_event.is_set():
                        hb_stop.set()
                        hb_thread.join(timeout=5.0)
                        if not entry.fencing_aborted:
                            self._safe_release_job(entry, reason="agent_shutdown")
                        return
                    if entry.cancel_requested:
                        receipt = self._assemble_receipt(
                            entry=entry,
                            exec_receipt=None,
                            state=str(JobState.CANCELLED),
                            exit_code=None,
                            failure_reason="cancelled",
                            pre_sample=None,
                            post_sample=None,
                            pre_contenders=0,
                            artifact_names=[],
                            pinned_cores=None,
                            extra={"preflight_aborted": True},
                        )
                        hb_stop.set()
                        hb_thread.join(timeout=5.0)
                        if not entry.fencing_aborted:
                            self._append_terminal_receipt_marker(entry, receipt)
                            self._safe_complete_job(
                                entry,
                                state=JobState.CANCELLED,
                                exit_code=None,
                                failure_reason="cancelled",
                                receipt=receipt,
                                artifact_ids=[],
                            )
                        return
                    if pf_log:
                        try:
                            local_log.write_text(pf_log, encoding="utf-8")
                        except OSError:
                            pass
                        try:
                            self._client.append_job_logs(
                                job.job_id,
                                self._node_id,
                                entry.fencing_token,
                                pf_log.encode("utf-8"),
                            )
                        except FencingAbortError:
                            self._trigger_job_abort(entry, fencing=True)
                            return
                        except Exception:
                            pass
                    elif pf_err:
                        self._ship_agent_error_log(
                            entry,
                            f"[fast-worker] preflight failed on {self._node_id}: {pf_err}",
                        )
                        if entry.fencing_aborted:
                            hb_stop.set()
                            hb_thread.join(timeout=5.0)
                            return
                    receipt = self._assemble_receipt(
                        entry=entry,
                        exec_receipt=None,
                        state=str(JobState.FAILED),
                        exit_code=pf_rc,
                        failure_reason=pf_err,
                        pre_sample=None,
                        post_sample=None,
                        pre_contenders=0,
                        artifact_names=[],
                        pinned_cores=None,
                        extra={"preflight_failed": True, "preflight_error": pf_err},
                    )
                    hb_stop.set()
                    hb_thread.join(timeout=5.0)
                    if not entry.fencing_aborted:
                        self._append_terminal_receipt_marker(entry, receipt, local_log=local_log)
                        self._safe_complete_job(
                            entry,
                            state=JobState.FAILED,
                            exit_code=pf_rc,
                            failure_reason=pf_err,
                            receipt=receipt,
                            artifact_ids=[],
                        )
                    return

            def _ensure_materialized() -> bool:
                nonlocal syncer, workdir, probe_dir, materialized
                if materialized:
                    return True
                try:
                    if protected:
                        self._check_protected_claim(entry)
                    if protected and job.sync_mode == "none":
                        syncer = self._resolve_syncer(job)
                        with self._state_lock:
                            probe_dir = tempfile.TemporaryDirectory(dir=self._work_root)
                            workdir = Path(probe_dir.name)
                            entry.workdir_name = workdir.name
                    else:
                        syncer, workdir = self._materialize_workdir(job)
                        if workdir is not None and Path(os.path.realpath(workdir)).parent == Path(os.path.realpath(self._work_root)):
                            with self._state_lock:
                                entry.workdir_name = workdir.name
                    materialized = True
                except FencingAbortError:
                    self._trigger_job_abort(entry, fencing=True)
                    return False
                except Exception as exc:
                    failure_reason = f"sync_error:{type(exc).__name__}:{exc}"
                    self._ship_agent_error_log(
                        entry,
                        f"[fast-worker] workspace sync failed on {self._node_id}: {failure_reason}",
                    )
                    hb_stop.set()
                    hb_thread.join(timeout=5.0)
                    if entry.fencing_aborted:
                        return False
                    with self._state_lock:
                        if self._reserving_strict_job_id == job.job_id:
                            self._reserving_strict_job_id = None
                    receipt = self._assemble_receipt(
                        entry=entry,
                        exec_receipt=None,
                        state=str(JobState.FAILED),
                        exit_code=None,
                        failure_reason=failure_reason,
                        pre_sample=None,
                        post_sample=None,
                        pre_contenders=0,
                        artifact_names=[],
                        pinned_cores=None,
                    )
                    self._append_terminal_receipt_marker(entry, receipt)
                    self._safe_complete_job(
                        entry,
                        state=JobState.FAILED,
                        exit_code=None,
                        failure_reason=receipt.failure_reason,
                        receipt=receipt,
                        artifact_ids=[],
                    )
                    return False
                entry.git_head, entry.git_dirty = _probe_git_state(workdir)
                return True

            # 0. Strict eviction + Row-61 quiescence when claimed directly on an idle node.
            if self._resident and _is_strict_job(job):
                self._resident.retire()
            if _is_strict_job(job) and not skip_strict_precheck:
                with self._state_lock:
                    entry.phase = "quiescing"
                    self._reserving_strict_job_id = job.job_id
                evict_urls = self._collect_evict_urls()
                evict_timeout = min(15.0, max(0.2, self._config.strict_quiesce_wait_sec))
                evict_ok, evicted_servers = self._run_eviction(
                    evict_urls,
                    timeout_sec=evict_timeout,
                    abort_event=entry.abort_event,
                )
                entry.evicted_servers = evicted_servers
                if not evict_ok:
                    with self._state_lock:
                        self._evict_busy_until = time.monotonic() + _EVICT_BUSY_COOLDOWN_SEC
                    self._handle_strict_precheck_failure(entry)
                    return
                if (
                    entry.fencing_aborted
                    or entry.cancel_requested
                    or self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                ):
                    self._handle_strict_precheck_failure(entry)
                    return
                # Materialize workspace AFTER eviction (so failed/fenced eviction never
                # writes to disk) and BEFORE strict quiescence wait so bundle extraction,
                # page-cache growth, and any brief indexing activity settle prior to
                # launch instead of perturbing the quiet window (and sync errors fail fast).
                # Any early return below cleans up workdir/probe_dir in the finally block.
                if not _ensure_materialized():
                    return
                if (
                    entry.fencing_aborted
                    or entry.cancel_requested
                    or self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                ):
                    self._handle_strict_precheck_failure(entry)
                    return
                quiesce_ok, quiet_telemetry = self._wait_for_strict_quiescence(
                    min_free_mem_gb=self._required_free_mem_gb(job),
                    abort_event=entry.abort_event,
                    exclude_job_id=job.job_id,
                    job=job,
                    entry=entry,
                    paused_handles=entry.paused_handles,
                    drain_deadline=time.monotonic() + self._config.strict_drain_timeout_sec,
                )
                if not quiesce_ok:
                    last_assess = getattr(self, "_last_strict_quiesce_assessment", None)
                    pure_cltm = self._is_pure_cltm_cooldown(last_assess, quiet_telemetry)
                    stopping = (
                        entry.fencing_aborted
                        or entry.cancel_requested
                        or entry.abort_event.is_set()
                        or self._draining
                        or self._update_draining
                        or self._shutdown_requested
                        or self._drain_event.is_set()
                        or self._stop_event.is_set()
                    )
                    if (
                        evict_urls
                        and not pure_cltm
                        and not stopping
                        and self._is_uma_quiescence_failure(
                            last_assess, quiet_telemetry, self._required_free_mem_gb(job)
                        )
                    ):
                        with self._state_lock:
                            self._evict_busy_until = time.monotonic() + _EVICT_BUSY_COOLDOWN_SEC
                    self._handle_strict_precheck_failure(entry)
                    return

            if entry.fencing_aborted:
                return

            # 1. Soft PGID demotion for concurrent demotable CPU jobs.
            if _job_requires_soft_demotion(job):
                self._sync_soft_demotion()

            if entry.fencing_aborted:
                return

            # 2. Workspace materialization (lazy syncer for bundle; inline fast path for none).
            if not _ensure_materialized():
                return

            # 3. Pre-launch telemetry, best-effort idle-server eviction for non-strict GPU jobs,
            #    and free-UMA floor check (>= max(min_free_mem_gb, job.mem_gb)).
            required_free_gb = self._required_free_mem_gb(job)
            pre_legacy_lock_path: str | None = None
            pre_placement_req: PlacementRequest | None = None
            resident_credit_gb = 0.0
            if self._resident and use_resident:
                pre_legacy_lock_path, pre_placement_req = self._build_job_placement(job)
                if not pre_legacy_lock_path:
                    use_resident = False
                    self._resident.retire()
                elif hasattr(self._resident, "check_or_retire_for_key"):
                    res_key = self._resident.make_key(
                        list(job.cmd),
                        str(workdir) if workdir is not None else None,
                        pre_placement_req,
                        pre_legacy_lock_path,
                        job.owner,
                        job.mem_gb,
                        job.mem_limit_gb,
                    )
                    resident_credit_gb = float(self._resident.check_or_retire_for_key(res_key))
            pre_sample = self._probe.sample_burden()
            if resident_credit_gb > 0.0 and self._resident is not None:
                step4_can_reuse = (
                    pre_sample.free_uma_gb is not None
                    and pre_sample.vm_pressure == "normal"
                    and pre_sample.thermal_state != "critical"
                    and self._resident_swap_delta_ok(pre_sample.swap_delta_10s_mib)
                )
                below_min_floor_retire_fits = (
                    pre_sample.free_uma_gb is not None
                    and float(job.min_free_mem_gb) > 0.0
                    and float(pre_sample.free_uma_gb) < float(job.min_free_mem_gb)
                    and (float(pre_sample.free_uma_gb) + resident_credit_gb) >= required_free_gb
                )
                if not step4_can_reuse or below_min_floor_retire_fits:
                    self._resident.retire()
                    resident_credit_gb = 0.0
                    pre_sample = self._probe.sample_burden()

            def _free_uma_insufficient(sample: HostBurdenSample | None) -> bool:
                if sample is None or sample.free_uma_gb is None:
                    return False
                free_gb = float(sample.free_uma_gb)
                min_floor = float(job.min_free_mem_gb)
                mem_need = float(job.mem_gb)
                if min_floor > 0.0 and free_gb < min_floor:
                    return True
                if mem_need > 0.0 and (free_gb + resident_credit_gb) < mem_need:
                    return True
                return False

            with self._state_lock:
                evict_uma_frac = float(self._node_config.max_uma_fraction)

            def _uma_over_cap(sample: HostBurdenSample | None) -> bool:
                if sample is None or sample.free_uma_gb is None or sample.total_mem_gb is None:
                    return False
                free_gb = float(sample.free_uma_gb)
                total_gb = float(sample.total_mem_gb)
                if not (math.isfinite(free_gb) and math.isfinite(total_gb) and total_gb > 0.0):
                    return False
                if evict_uma_frac <= 0.0:
                    return False
                used_gb = max(0.0, total_gb - (free_gb + resident_credit_gb))
                return (used_gb / total_gb) > evict_uma_frac + 1e-9

            eviction_attempted = False
            newly_evicted: list[str] = []
            if job.workload_class in GPU_WORKLOAD_CLASSES and not _is_strict_job(job):
                incremental_mem_gb = max(0.0, float(job.mem_gb) - resident_credit_gb)
                needs_idle_evict = (
                    _is_timed_non_strict_job(job)
                    or pre_sample.free_uma_gb is None
                    or _free_uma_insufficient(pre_sample)
                    or (
                        pre_sample.total_mem_gb is not None
                        and pre_sample.total_mem_gb > 0.0
                        and (pre_sample.total_mem_gb - pre_sample.free_uma_gb + incremental_mem_gb)
                        > pre_sample.total_mem_gb * evict_uma_frac
                    )
                )
                if needs_idle_evict:
                    evict_urls = self._collect_evict_urls()
                    if evict_urls:
                        eviction_attempted = True
                        evict_timeout = min(5.0, max(0.2, self._config.strict_quiesce_wait_sec))
                        _ev_ok, newly_evicted = self._run_eviction(
                            evict_urls,
                            timeout_sec=evict_timeout,
                            abort_event=entry.abort_event,
                            wait_if_busy=False,
                        )
                        if newly_evicted:
                            entry.evicted_servers = list(
                                dict.fromkeys([*entry.evicted_servers, *newly_evicted])
                            )
                            pre_sample = self._probe.sample_burden()
            check_over_cap = eviction_attempted and (
                job.priority >= 0 or _is_timed_non_strict_job(job)
            )
            low_free_now = required_free_gb > 0.0 and _free_uma_insufficient(pre_sample)
            over_cap_now = check_over_cap and _uma_over_cap(pre_sample)
            if low_free_now or over_cap_now:
                if low_free_now or bool(newly_evicted):
                    reclaim_wait = min(
                        _FREE_UMA_RECLAIM_WAIT_SEC,
                        max(0.05, self._config.strict_quiesce_wait_sec),
                    )
                    reclaim_deadline = time.monotonic() + reclaim_wait
                    while (
                        (
                            (required_free_gb > 0.0 and _free_uma_insufficient(pre_sample))
                            or (check_over_cap and bool(newly_evicted) and _uma_over_cap(pre_sample))
                        )
                        and time.monotonic() < reclaim_deadline
                    ):
                        if (
                            entry.abort_event.is_set()
                            or self._stop_event.is_set()
                            or self._shutdown_requested
                            or self._drain_event.is_set()
                        ):
                            break
                        entry.abort_event.wait(
                            timeout=min(0.25, max(0.01, reclaim_deadline - time.monotonic()))
                        )
                        pre_sample = self._probe.sample_burden()

                still_low_free = required_free_gb > 0.0 and _free_uma_insufficient(pre_sample)
                still_over_cap = check_over_cap and _uma_over_cap(pre_sample)
                if (
                    (still_low_free or still_over_cap)
                    and not entry.fencing_aborted
                    and not entry.cancel_requested
                    and not self._shutdown_requested
                    and not self._drain_event.is_set()
                ):
                    with self._state_lock:
                        if eviction_attempted:
                            self._evict_busy_until = time.monotonic() + _EVICT_BUSY_COOLDOWN_SEC
                        if self._reserving_strict_job_id == job.job_id:
                            self._reserving_strict_job_id = None
                        self._heartbeat_epoch += 1
                    self._push_status_heartbeat(
                        override_state=BurdenState.PRESSURED,
                        exclude_job_id=job.job_id,
                    )
                    release_reason = "low_free_uma" if still_low_free else "uma_over_cap"
                    self._safe_release_job(entry, reason=release_reason)
                    return

            # Capture pre-launch external contender count and run dynamic pre-spawn
            # throttle/contention assessment for timed HEADROOM & PAIRED jobs.
            pre_quiescence_error = False
            pre_q: QuiescenceReport | None = None
            snap_pre = self._snapshot_managed_state(exclude_job_id=job.job_id)
            try:
                pre_q = self._run_quiescence_scan(
                    sample=pre_sample,
                    managed_pgids=snap_pre["managed_pgids"],
                    managed_pids=snap_pre["managed_pids"],
                    active_gpu_jobs=snap_pre["active_gpu"],
                    lock_path=snap_pre["lock_path"],
                    self_holds_lock=snap_pre["self_holds_lock"],
                    external_flock=False,
                    abort_event=entry.abort_event,
                )
                pre_contenders = int(pre_q.contender_count)
                pre_sample = self._apply_confirmed_agx_util(pre_sample, pre_q)
            except Exception:
                pre_contenders = 0
                pre_quiescence_error = True

            if _is_timed_non_strict_job(job):
                prespawn_start_mono = time.monotonic()
                pre_external_flock = self._probe_external_flock(
                    lock_path=snap_pre["lock_path"],
                    self_holds_lock=snap_pre["self_holds_lock"],
                    flock_cooldown=snap_pre["flock_cooldown"],
                )
                prespawn_blocker = self._assess_prespawn_timed_blocker(
                    job,
                    pre_sample,
                    pre_q,
                    snap_pre,
                    quiescence_error=pre_quiescence_error,
                    external_flock_held=pre_external_flock,
                    prespawn_elapsed_sec=0.0,
                )
                if prespawn_blocker is not None:
                    settle_wait = min(
                        _PRESPAWN_TIMED_SETTLE_WAIT_SEC,
                        max(0.05, self._config.strict_quiesce_wait_sec),
                    )
                    settle_deadline = time.monotonic() + settle_wait
                    while prespawn_blocker is not None and time.monotonic() < settle_deadline:
                        if (
                            entry.abort_event.is_set()
                            or entry.fencing_aborted
                            or entry.cancel_requested
                            or self._stop_event.is_set()
                            or self._shutdown_requested
                            or self._drain_event.is_set()
                        ):
                            break
                        entry.abort_event.wait(
                            timeout=min(0.25, max(0.01, settle_deadline - time.monotonic()))
                        )
                        pre_sample = self._probe.sample_burden()
                        snap_pre = self._snapshot_managed_state(exclude_job_id=job.job_id)
                        pre_external_flock = self._probe_external_flock(
                            lock_path=snap_pre["lock_path"],
                            self_holds_lock=snap_pre["self_holds_lock"],
                            flock_cooldown=snap_pre["flock_cooldown"],
                        )
                        try:
                            pre_q = self._run_quiescence_scan(
                                sample=pre_sample,
                                managed_pgids=snap_pre["managed_pgids"],
                                managed_pids=snap_pre["managed_pids"],
                                active_gpu_jobs=snap_pre["active_gpu"],
                                lock_path=snap_pre["lock_path"],
                                self_holds_lock=snap_pre["self_holds_lock"],
                                external_flock=False,
                                abort_event=entry.abort_event,
                            )
                            pre_contenders = int(pre_q.contender_count)
                            pre_sample = self._apply_confirmed_agx_util(pre_sample, pre_q)
                            pre_quiescence_error = False
                        except Exception:
                            pre_q = None
                            pre_contenders = 0
                            pre_quiescence_error = True
                        prespawn_blocker = self._assess_prespawn_timed_blocker(
                            job,
                            pre_sample,
                            pre_q,
                            snap_pre,
                            quiescence_error=pre_quiescence_error,
                            external_flock_held=pre_external_flock,
                            prespawn_elapsed_sec=max(0.0, time.monotonic() - prespawn_start_mono),
                        )

                    if (
                        prespawn_blocker is not None
                        and not entry.fencing_aborted
                        and not entry.cancel_requested
                        and not self._shutdown_requested
                        and not self._drain_event.is_set()
                    ):
                        with self._state_lock:
                            self._heartbeat_epoch += 1
                        override_st = (
                            BurdenState.PRESSURED
                            if (
                                prespawn_blocker.startswith("cltm_clamped")
                                or prespawn_blocker.startswith("thermal_")
                                or prespawn_blocker.startswith("vm_pressure")
                            )
                            else (
                                BurdenState.BUSY_MANAGED
                                if prespawn_blocker.startswith("phasegate_")
                                else BurdenState.CONTENDED_EXTERNAL
                            )
                        )
                        self._push_status_heartbeat(
                            override_state=override_st,
                            exclude_job_id=job.job_id,
                        )
                        self._safe_release_job(entry, reason=f"prespawn_{prespawn_blocker}")
                        return

                if prespawn_blocker is None:
                    final_agx = (
                        float(pre_sample.agx_device_util_pct)
                        if pre_sample.agx_device_util_pct is not None
                        else (
                            float(pre_q.agx_util_pct)
                            if (pre_q is not None and pre_q.agx_util_pct is not None)
                            else None
                        )
                    )
                    if (
                        int(snap_pre.get("active_gpu", 0)) == 0
                        and final_agx is not None
                        and final_agx >= STRICT_MAX_AGX_UTIL_PCT
                    ):
                        deg_ok, deg_wait, _ = self._can_admit_headroom_agx_degraded(
                            job=job,
                            q_report=pre_q,
                            quiescence_error=pre_quiescence_error,
                            external_flock_held=pre_external_flock,
                            prespawn_elapsed_sec=max(0.0, time.monotonic() - prespawn_start_mono),
                        )
                        if deg_ok:
                            with self._state_lock:
                                entry.quiesce_degraded = True
                                entry.quiesce_degraded_wait_sec = round(deg_wait, 2)
                                entry.quiesce_degraded_reason = (
                                    f"external_agx_compositor({final_agx:.1f}%>={STRICT_MAX_AGX_UTIL_PCT:.1f}%)"
                                )
                            self._record_contender_sample(
                                entry,
                                sample=pre_sample,
                                q_report=pre_q,
                                phase_label="admit_degraded",
                                external_agx=True,
                            )

            with self._state_lock:
                entry.pre_cltm_frac = (
                    float(pre_sample.gpu_cltm_clamped_frac)
                    if pre_sample.gpu_cltm_clamped_frac is not None
                    else None
                )
                entry.pre_contender_count = int(pre_contenders)
                entry.max_during_contender_count = int(pre_contenders)
                if _is_headroom_gpu_job(job):
                    start_coexec_cpu = int(snap_pre.get("active_cpu", 0) or 0)
                    start_coexec_mem = int(snap_pre.get("active_mem", 0) or 0)
                    if start_coexec_cpu > entry.managed_coexec_cpu_jobs:
                        entry.managed_coexec_cpu_jobs = start_coexec_cpu
                    if start_coexec_mem > entry.managed_coexec_mem_jobs:
                        entry.managed_coexec_mem_jobs = start_coexec_mem
            if (
                pre_q is not None
                and (_is_strict_job(job) or _is_timed_non_strict_job(job) or entry.quiesce_degraded or pre_contenders > 0)
            ):
                start_agx_val = (
                    float(pre_sample.agx_device_util_pct)
                    if pre_sample.agx_device_util_pct is not None
                    else (
                        float(pre_q.agx_util_pct)
                        if pre_q.agx_util_pct is not None
                        else None
                    )
                )
                start_ext_agx = bool(
                    int(snap_pre.get("active_gpu", 0)) == 0
                    and start_agx_val is not None
                    and start_agx_val >= STRICT_MAX_AGX_UTIL_PCT
                )
                self._record_contender_sample(
                    entry,
                    sample=pre_sample,
                    q_report=pre_q,
                    phase_label="start",
                    external_agx=start_ext_agx,
                )

            # Pre-launch shutdown / abort gate.
            if entry.fencing_aborted:
                return
            if self._shutdown_requested or self._drain_event.is_set():
                self._safe_release_job(entry, reason="agent_shutdown")
                return
            if entry.cancel_requested:
                receipt = self._assemble_receipt(
                    entry=entry,
                    exec_receipt=None,
                    state=str(JobState.CANCELLED),
                    exit_code=None,
                    failure_reason="cancelled",
                    pre_sample=pre_sample,
                    post_sample=pre_sample,
                    pre_contenders=pre_contenders,
                    artifact_names=[],
                    pinned_cores=None,
                    extra={"quiescence_passed": False} if pre_quiescence_error else None,
                )
                self._append_terminal_receipt_marker(entry, receipt)
                self._safe_complete_job(
                    entry,
                    state=JobState.CANCELLED,
                    exit_code=None,
                    failure_reason="cancelled",
                    receipt=receipt,
                    artifact_ids=[],
                )
                return

            # 4. Build ExecutionSpec and launch via Wave 1C JobExecutor.
            if pre_placement_req is not None:
                legacy_lock_path = pre_legacy_lock_path
                placement_req = pre_placement_req
            else:
                legacy_lock_path, placement_req = self._build_job_placement(job)
            with self._state_lock:
                entry.uses_legacy_lock = bool(legacy_lock_path)
            exec_env = entry.child_env(self._node_id)
            exec_env["FAST_WORKER_PREEMPT_EXIT_CODE"] = str(PREEMPT_REQUEUE_EXIT_CODE)
            exec_env["FAST_WORKER_QUIESCE_MODE"] = str(job.quiesce)
            if job.preemptible:
                exec_env["FAST_WORKER_PREEMPTIBLE"] = "1"
            if job.pausable:
                exec_env["FAST_WORKER_PAUSABLE"] = "1"
            else:
                exec_env.pop("FAST_WORKER_PAUSABLE", None)
            if job.demotable:
                exec_env["FAST_WORKER_DEMOTABLE"] = "1"
            else:
                exec_env.pop("FAST_WORKER_DEMOTABLE", None)
            if job.owner:
                exec_env["FAST_WORKER_OWNER"] = job.owner
            if MLX_CACHE_LIMIT_BYTES_ENV in exec_env:
                parsed_mlx_cache = _parse_strict_positive_int_env(
                    exec_env.get(MLX_CACHE_LIMIT_BYTES_ENV)
                )
                if parsed_mlx_cache is not None:
                    exec_env[MLX_CACHE_LIMIT_BYTES_ENV] = str(parsed_mlx_cache)
                else:
                    exec_env.pop(MLX_CACHE_LIMIT_BYTES_ENV, None)
            if (
                MLX_CACHE_LIMIT_BYTES_ENV not in exec_env
                and placement_req.mlx_cache_limit_bytes is not None
            ):
                exec_env[MLX_CACHE_LIMIT_BYTES_ENV] = str(placement_req.mlx_cache_limit_bytes)
            eff_timeout_sec = self._effective_entry_timeout_sec(entry)
            if eff_timeout_sec is not None and math.isfinite(eff_timeout_sec) and eff_timeout_sec > 0.0:
                exec_env[TIMEOUT_SEC_ENV] = _format_positive_float_env(eff_timeout_sec)
            else:
                exec_env.pop(TIMEOUT_SEC_ENV, None)
            def _on_exec_liveness(*args: Any, **kwargs: Any) -> None:
                ts = kwargs.get(
                    "last_output_at",
                    kwargs.get("output_at", args[0] if len(args) >= 1 else None),
                )
                line = kwargs.get(
                    "last_log_line",
                    kwargs.get("log_line", args[1] if len(args) >= 2 else None),
                )
                self._record_output_liveness(entry, ts, line)

            eff_base_repo = getattr(syncer, "base_repo_dir", None) or self._config.base_repo_dir
            exec_spec_fields = {f.name for f in dataclasses.fields(ExecutionSpec)}
            exec_spec_kwargs: dict[str, Any] = {
                "job_id": job.job_id,
                "cmd": [sys.executable, *job.cmd[1:]] if protected else list(job.cmd),
                "cwd": str(workdir) if workdir is not None else None,
                "env": exec_env,
                "placement": placement_req,
                "timeout_sec": eff_timeout_sec,
                "kill_grace_sec": 0.0 if protected else job.kill_grace_sec,
                "mem_limit_gb": job.mem_limit_gb,
                "legacy_lock_path": legacy_lock_path,
                "log_path": str(local_log),
                "max_log_bytes": self._config.max_log_bytes,
                "pausable": bool(job.pausable),
                "demotable": bool(job.demotable),
            }
            if "gpu_pausable" in exec_spec_fields:
                exec_spec_kwargs["gpu_pausable"] = bool(job.gpu_pausable)
            if "sync_mode" in exec_spec_fields:
                exec_spec_kwargs["sync_mode"] = job.sync_mode
            if "python_mode" in exec_spec_fields:
                exec_spec_kwargs["python_mode"] = job.python_mode
            if "base_repo_dir" in exec_spec_fields and eff_base_repo is not None:
                exec_spec_kwargs["base_repo_dir"] = str(eff_base_repo)
            if "stall_timeout_sec" in exec_spec_fields:
                exec_spec_kwargs["stall_timeout_sec"] = job.stall_timeout_sec
            if "tick_interval_sec" in exec_spec_fields:
                exec_spec_kwargs["tick_interval_sec"] = getattr(job, "tick_interval_sec", None)
            if "launch_cancel_event" in exec_spec_fields:
                exec_spec_kwargs["launch_cancel_event"] = entry.abort_event
            captured_post_sample: list[HostBurdenSample | None] = [None]

            def _on_before_log_flush() -> None:
                if captured_post_sample[0] is not None:
                    return
                try:
                    captured_post_sample[0] = self._probe.sample_burden()
                except Exception:
                    pass

            if "on_output_liveness" in exec_spec_fields:
                exec_spec_kwargs["on_output_liveness"] = _on_exec_liveness
            if "on_before_log_flush" in exec_spec_fields:
                exec_spec_kwargs["on_before_log_flush"] = _on_before_log_flush
            exec_spec = ExecutionSpec(**exec_spec_kwargs)

            with self._state_lock:
                entry.acquiring_legacy_lock = bool(legacy_lock_path)

            try:
                if protected:
                    from .protected import launch

                    self._check_protected_claim(entry)
                    handle = launch(self._executor, exec_spec, entry)
                elif self._resident and job.workload_class in GPU_WORKLOAD_CLASSES:
                    if (use_resident and legacy_lock_path
                            and pre_sample.free_uma_gb is not None and pre_sample.vm_pressure == "normal"
                            and pre_sample.thermal_state != "critical" and self._resident_swap_delta_ok(pre_sample.swap_delta_10s_mib)):
                        handle = resident_run = self._resident.launch(exec_spec, entry)
                    else:
                        self._resident.retire()
                        handle = self._executor.launch(exec_spec)
                else:
                    handle = self._executor.launch(exec_spec)
            except LegacyLockBusyError:
                with self._state_lock:
                    entry.acquiring_legacy_lock = False
                    if self._reserving_strict_job_id == job.job_id:
                        self._reserving_strict_job_id = None
                    self._external_flock_until = time.monotonic() + _EXTERNAL_FLOCK_COOLDOWN_SEC
                    self._heartbeat_epoch += 1
                self._push_status_heartbeat(
                    override_state=BurdenState.CONTENDED_EXTERNAL,
                    external_flock_override=True,
                    exclude_job_id=job.job_id,
                )
                self._safe_release_job(entry, reason="external_flock_busy")
                return
            except LaunchCancelledError:
                with self._state_lock:
                    entry.acquiring_legacy_lock = False
                    if self._reserving_strict_job_id == job.job_id:
                        self._reserving_strict_job_id = None
                if entry.fencing_aborted:
                    return
                if entry.cancel_requested:
                    post_sample = self._probe.sample_burden()
                    self._ship_agent_error_log(
                        entry,
                        f"[fast-worker] launch cancelled before exec on {self._node_id}",
                    )
                    receipt = self._assemble_receipt(
                        entry=entry,
                        exec_receipt=None,
                        state=str(JobState.CANCELLED),
                        exit_code=None,
                        failure_reason="cancelled",
                        pre_sample=pre_sample,
                        post_sample=post_sample,
                        pre_contenders=pre_contenders,
                        artifact_names=[],
                        pinned_cores=None,
                        extra={"quiescence_passed": False} if pre_quiescence_error else None,
                    )
                    self._append_terminal_receipt_marker(entry, receipt)
                    self._safe_complete_job(
                        entry,
                        state=JobState.CANCELLED,
                        exit_code=None,
                        failure_reason="cancelled",
                        receipt=receipt,
                        artifact_ids=[],
                    )
                    return
                self._safe_release_job(entry, reason="agent_shutdown")
                return
            except Exception as exc:
                with self._state_lock:
                    entry.acquiring_legacy_lock = False
                failure_reason = f"launch_error:{type(exc).__name__}:{exc}"
                post_sample = self._probe.sample_burden()
                self._ship_agent_error_log(
                    entry,
                    f"[fast-worker] launch failed on {self._node_id}: {failure_reason}",
                )
                if entry.fencing_aborted:
                    return
                receipt = self._assemble_receipt(
                    entry=entry,
                    exec_receipt=None,
                    state=str(JobState.FAILED),
                    exit_code=None,
                    failure_reason=failure_reason,
                    pre_sample=pre_sample,
                    post_sample=post_sample,
                    pre_contenders=pre_contenders,
                    artifact_names=[],
                    pinned_cores=None,
                    extra={"quiescence_passed": False} if pre_quiescence_error else None,
                )
                self._append_terminal_receipt_marker(entry, receipt)
                self._safe_complete_job(
                    entry,
                    state=JobState.FAILED,
                    exit_code=None,
                    failure_reason=receipt.failure_reason,
                    receipt=receipt,
                    artifact_ids=[],
                )
                return

            with self._state_lock:
                entry.handle = handle
                entry.acquiring_legacy_lock = False
                entry.phase = "running"
                entry.run_started_mono = time.monotonic()
                if _is_headroom_gpu_job(job):
                    for other in self._active_jobs.values():
                        if (
                            other.preempt_paused
                            and other.job.workload_class in CPU_WORKLOAD_CLASSES
                        ):
                            other.preempt_unclaimed_ticks = 0
                            other.preempt_backoff_strikes = 0
                aborted_now = entry.abort_event.is_set()
                fencing_now = entry.fencing_aborted
                post_launch_timeout = entry.extended_timeout_sec
                self._state_cv.notify_all()

            if post_launch_timeout is not None and not aborted_now:
                extend_fn = getattr(handle, "extend_timeout", None)
                if callable(extend_fn):
                    try:
                        extend_fn(post_launch_timeout)
                    except Exception:
                        pass

            # Notify coordinator promptly when a strict job transitions quiescing -> running.
            if _is_strict_job(job) and not aborted_now:
                try:
                    liveness_kw = self._heartbeat_liveness_kwargs(entry)
                    if "phase" in liveness_kw:
                        res_strict = self._client.heartbeat_job(
                            entry.job.job_id,
                            self._node_id,
                            entry.fencing_token,
                            lease_ttl_sec=self._config.lease_ttl_sec,
                            **liveness_kw,
                        )
                        self._apply_heartbeat_timeout(entry, res_strict)
                except (FencingAbortError, NotFoundError):
                    self._trigger_job_abort(entry, fencing=True)
                    aborted_now = True
                    fencing_now = True
                except Exception:
                    pass

            # Immediately demote if a soft/GPU job is already active.
            self._sync_soft_demotion()

            if aborted_now:
                try:
                    if entry.preempt_requested and not fencing_now and not entry.cancel_requested:
                        who = entry.preempted_by or "preempted"
                        p_reason = who if who.startswith("preempted_by:") else f"preempted_by:{who}"
                        handle.cancel(reason=p_reason)
                    else:
                        handle.cancel(reason="fencing_abort" if fencing_now else "cancelled")
                except Exception:
                    pass

            # 5. Start live local log shipping and await process-group completion.
            log_shipper = _LocalLogShipper(
                log_path=local_log,
                entry=entry,
                node_id=self._node_id,
                client=self._client,
                interval_sec=self._config.log_flush_interval_sec,
                on_fencing_abort=self._trigger_job_abort,
                on_output_liveness=self._record_output_liveness,
            )
            log_shipper.start()

            exec_receipt = handle.wait()

            # 6. Capture post-run telemetry BEFORE final log flush so log I/O / HTTP shipping
            #    cannot skew post-job UMA, swap, or VM paging counters.
            post_sample = captured_post_sample[0]
            if post_sample is None:
                post_sample = self._probe.sample_burden()

            external_agx_end = False
            if _is_strict_job(job) or _is_timed_non_strict_job(job) or entry.quiesce_degraded:
                snap_post = self._snapshot_managed_state(exclude_job_id=job.job_id)
                if _is_headroom_gpu_job(job):
                    post_coexec_cpu = int(snap_post.get("active_cpu", 0) or 0)
                    post_coexec_mem = int(snap_post.get("active_mem", 0) or 0)
                    with self._state_lock:
                        if post_coexec_cpu > entry.managed_coexec_cpu_jobs:
                            entry.managed_coexec_cpu_jobs = post_coexec_cpu
                        if post_coexec_mem > entry.managed_coexec_mem_jobs:
                            entry.managed_coexec_mem_jobs = post_coexec_mem
                try:
                    post_q = self._run_quiescence_scan(
                        sample=post_sample,
                        managed_pgids=snap_post["managed_pgids"],
                        managed_pids=snap_post["managed_pids"],
                        active_gpu_jobs=snap_post["active_gpu"],
                        lock_path=snap_post["lock_path"],
                        self_holds_lock=snap_post["self_holds_lock"],
                        external_flock=False,
                        abort_event=entry.abort_event,
                    )
                    post_sample = self._apply_confirmed_agx_util(post_sample, post_q)
                    external_agx_end = (
                        job.workload_class not in GPU_WORKLOAD_CLASSES
                        and int(snap_post["active_gpu"]) == 0
                        and post_sample.agx_device_util_pct is not None
                        and float(post_sample.agx_device_util_pct) >= STRICT_MAX_AGX_UTIL_PCT
                    )
                    if post_q.contender_count > 0 or external_agx_end or entry.quiesce_degraded:
                        self._record_contender_sample(
                            entry,
                            sample=post_sample,
                            q_report=post_q,
                            phase_label="end",
                            external_agx=external_agx_end,
                        )
                except Exception:
                    pass

            artifact_names: list[str] = []
            artifact_error: str | None = None
            extra_receipt: dict[str, Any] = {}
            if external_agx_end:
                extra_receipt["end_external_agx"] = True
            if self._resident and getattr(handle, "metrics", None):
                extra_receipt["resident"] = handle.metrics
            if pre_quiescence_error:
                extra_receipt["quiescence_passed"] = False
            with self._state_lock:
                rec_degraded = bool(entry.quiesce_degraded)
                rec_degraded_wait = entry.quiesce_degraded_wait_sec
                rec_degraded_reason = entry.quiesce_degraded_reason
                rec_contenders_seen = sorted(entry.contenders_seen)
                rec_contender_samples = list(entry.contender_samples)
                rec_during_total = int(entry.during_total_ticks)
                rec_during_contended = int(entry.during_contended_ticks)
                rec_during_max_consec = int(entry.during_max_consec_contended)
                rec_midrun_cats = sorted(entry.midrun_contender_categories)
            if _is_strict_job(job) or rec_degraded or rec_contender_samples:
                extra_receipt["quiesce_degraded"] = rec_degraded
                if rec_degraded_wait is not None:
                    extra_receipt["quiesce_degraded_wait_sec"] = rec_degraded_wait
                if rec_degraded_reason is not None:
                    extra_receipt["quiesce_degraded_reason"] = rec_degraded_reason
                extra_receipt["contenders_seen"] = rec_contenders_seen
                extra_receipt["contender_samples"] = rec_contender_samples
                extra_receipt["burden_interval_sec"] = float(self._config.burden_interval_sec)
                if rec_during_total > 0 or rec_during_contended > 0:
                    extra_receipt["during_total_ticks"] = rec_during_total
                    extra_receipt["during_contended_ticks"] = rec_during_contended
                    extra_receipt["during_max_consec_contended"] = rec_during_max_consec
                if rec_midrun_cats:
                    extra_receipt["midrun_contender_categories"] = rec_midrun_cats
            if job.artifacts and not entry.fencing_aborted:
                try:
                    art_root = (
                        workdir
                        if workdir is not None
                        else Path(os.path.realpath(os.getcwd()))
                    )
                    if protected:
                        from .sync import build_artifact_sha256_manifest

                        self._check_protected_claim(entry)
                        extra_receipt["artifact_sha256"] = build_artifact_sha256_manifest(art_root, job.artifacts)
                    if job.artifact_sync_mode == "rsync":
                        from .sync import build_artifact_sha256_manifest

                        manifest = build_artifact_sha256_manifest(art_root, job.artifacts)
                        artifact_names = sorted(manifest.keys())
                        extra_receipt["artifact_sync_mode"] = "rsync"
                        extra_receipt["artifact_root"] = str(art_root)
                        extra_receipt["artifact_sha256"] = manifest
                        if artifact_names:
                            retain_workdir_for_rsync = True
                            extra_receipt["workdir_retained_for_rsync"] = True
                    else:
                        art_syncer = syncer or self._resolve_syncer(job)
                        if art_syncer is not None:
                            artifact_names = list(
                                art_syncer.collect_artifacts(
                                    job,
                                    art_root,
                                    self._client,
                                    node_id=self._node_id,
                                    fencing_token=entry.fencing_token,
                                )
                            )
                except FencingAbortError:
                    self._trigger_job_abort(entry, fencing=True)
                except Exception as exc:
                    artifact_error = f"artifact_error:{type(exc).__name__}:{exc}"

            final_state = exec_receipt.state
            final_reason = exec_receipt.failure_reason
            if artifact_error is not None:
                if log_shipper is not None:
                    log_shipper.stop_and_final_flush()
                    log_shipper = None
                self._ship_agent_error_log(
                    entry,
                    f"[fast-worker] artifact sync failed on {self._node_id}: {artifact_error}",
                )
                extra_receipt["artifact_error"] = artifact_error
                if final_state == str(JobState.SUCCEEDED):
                    final_state = str(JobState.FAILED)
                    final_reason = artifact_error

            pinned_cores = (
                list(handle.plan.preexec_affinity)
                if handle.plan.preexec_affinity is not None
                else None
            )
            job_receipt = self._assemble_receipt(
                entry=entry,
                exec_receipt=exec_receipt,
                state=final_state,
                exit_code=exec_receipt.exit_code,
                failure_reason=final_reason,
                pre_sample=pre_sample,
                post_sample=post_sample,
                pre_contenders=pre_contenders,
                artifact_names=artifact_names,
                pinned_cores=pinned_cores,
                extra=extra_receipt,
            )

            # Stop lease heartbeat thread before final completion or preemption requeue.
            hb_stop.set()
            hb_thread.join(timeout=5.0)

            with self._state_lock:
                was_preempted = bool(entry.preempt_requested)
                preempted_by_who = entry.preempted_by
                was_cancelled = bool(entry.cancel_requested)
            cooperative_requeue = (
                bool(job.preemptible)
                and exec_receipt.exit_code == PREEMPT_REQUEUE_EXIT_CODE
                and not was_cancelled
            )
            will_requeue = (
                (was_preempted or cooperative_requeue)
                and not entry.fencing_aborted
                and not was_cancelled
            )
            if not will_requeue and not entry.fencing_aborted:
                if log_shipper is not None:
                    # Stop the background shipper thread before appending to local_log so
                    # the final receipt line is written once and flushed cleanly without
                    # racing with an in-flight chunk read.
                    log_shipper._stop_event.set()
                    if log_shipper._thread is not None:
                        log_shipper._thread.join(timeout=5.0)
                self._append_terminal_receipt_marker(
                    entry,
                    job_receipt,
                    local_log=local_log,
                    log_shipper=log_shipper,
                )

            # Final log flush BEFORE complete_job (skipped if fencing_aborted).
            if log_shipper is not None:
                log_shipper.stop_and_final_flush()
                log_shipper = None

            if will_requeue:
                # handle.wait() has already reaped the full PGID and released the legacy GPU flock.
                if preempted_by_who:
                    p_reason = (
                        preempted_by_who
                        if preempted_by_who.startswith("preempted_by:")
                        else f"preempted_by:{preempted_by_who}"
                    )
                else:
                    p_reason = "preempted_by:cooperative_checkpoint"
                self._safe_release_job(entry, reason=p_reason)
            elif not entry.fencing_aborted:
                self._safe_complete_job(
                    entry,
                    state=final_state,
                    exit_code=exec_receipt.exit_code,
                    failure_reason=final_reason,
                    receipt=job_receipt,
                    artifact_ids=artifact_names,
                )
        finally:
            hb_stop.set()
            if resident_run is not None:
                self._resident.finish(resident_run, False)
                if (
                    entry.abort_event.is_set()
                    or self._draining
                    or self._update_draining
                    or self._coordinator_reserved_strict_job_id
                ):
                    self._resident.retire()
            if log_shipper is not None:
                try:
                    log_shipper._stop_event.set()
                    if log_shipper._thread is not None:
                        log_shipper._thread.join(timeout=2.0)
                except Exception:
                    pass
            if hb_thread.is_alive():
                hb_thread.join(timeout=5.0)

            try:
                local_log.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                if probe_dir is not None:
                    probe_dir.cleanup()
                elif syncer is not None and workdir is not None and not retain_workdir_for_rsync:
                    syncer.cleanup_workdir(job, workdir)
            except Exception:
                logger.warning("Unable to clean up workspace for job %s", job.job_id, exc_info=True)

            with self._state_lock:
                entry.acquiring_legacy_lock = False
                entry.phase = "finishing"
                paused_to_resume = list(entry.paused_handles)
                entry.paused_handles.clear()
                was_prespawn_release = bool(entry.released_prespawn)

            # Resume paused CPU jobs BEFORE clearing strict reservation & waking _claim_loop.
            self._resume_handles(paused_to_resume)
            if was_prespawn_release and _is_headroom_gpu_job(job):
                self._resume_preempt_paused_cpu_jobs(
                    clear_preempt=True,
                    apply_backoff=True,
                    exclude_job_id=job.job_id,
                )

            with self._state_lock:
                self._active_jobs.pop(job.job_id, None)
                if self._reserving_strict_job_id == job.job_id:
                    self._reserving_strict_job_id = None
                if entry.thread is not None:
                    self._job_threads.discard(entry.thread)
                draining_or_no_claim_loop = bool(
                    self._draining
                    or self._update_draining
                    or self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._claim_thread is None
                    or not self._claim_thread.is_alive()
                )
                self._state_cv.notify_all()

            if draining_or_no_claim_loop:
                self._resume_preempt_paused_jobs(clear_preempt=True)
            else:
                self._resume_preempt_paused_jobs(clear_preempt=False)

            self._sync_soft_demotion()


# ---------------------------------------------------------------------------
# OS Service Unit Generators (launchd & Rootless systemd --user)
# ---------------------------------------------------------------------------


def _validate_service_args(
    *,
    role: str,
    program_args: Sequence[str],
) -> list[str]:
    if role not in _VALID_SERVICE_ROLES:
        valid = ", ".join(sorted(_VALID_SERVICE_ROLES))
        raise ValidationError(f"invalid service role {role!r}; expected one of: {valid}")
    if not isinstance(program_args, Sequence) or isinstance(program_args, (str, bytes)):
        raise ValidationError("program_args must be a non-empty sequence of strings")
    args = [str(a) for a in program_args]
    if not args or any(not a for a in args):
        raise ValidationError("program_args must contain non-empty strings")
    for arg in args:
        if any(ch in arg for ch in ("\r", "\n", "\x00")):
            raise ValidationError(f"program_args contains forbidden control characters: {arg!r}")
        if arg == "--token" or arg.startswith("--token="):
            raise ValidationError(
                "service unit program_args must not pass '--token' on argv; "
                "use '--token-file' or environment variables instead"
            )
    return args


def _systemd_escape_arg(arg: str, *, escape_dollar: bool = True) -> str:
    escaped = arg.replace("%", "%%")
    special_chars = ('"', "'", "\\", "$", ";") if escape_dollar else ('"', "'", "\\", ";")
    needs_quotes = (
        not escaped
        or any(ch.isspace() for ch in escaped)
        or any(ch in escaped for ch in special_chars)
    )
    if not needs_quotes:
        return escaped
    quoted = escaped.replace("\\", "\\\\").replace('"', '\\"')
    if escape_dollar:
        quoted = quoted.replace("$", "$$")
    return f'"{quoted}"'


def render_launchd_plist(
    *,
    role: Literal["up", "serve", "agent"],
    program_args: Sequence[str],
    state_dir: Path,
    label: str | None = None,
    env_path: str | None = None,
) -> str:
    """Render a macOS ``launchd`` plist XML with ``ProcessType=Interactive`` (K10)."""
    args = _validate_service_args(role=role, program_args=program_args)
    resolved_state = Path(os.path.realpath(os.fspath(state_dir)))
    resolved_label = (
        label.strip()
        if isinstance(label, str) and label.strip()
        else f"com.fast-silicon.fast-worker.{role}"
    )
    resolved_path = (
        env_path
        if env_path is not None
        else (os.environ.get("PATH") or _DEFAULT_LAUNCHD_PATH)
    )

    plist_dict: dict[str, Any] = {
        "EnvironmentVariables": {
            "FAST_WORKER_STATE_DIR": str(resolved_state),
            "PATH": resolved_path,
        },
        "KeepAlive": {"SuccessfulExit": False},
        "Label": resolved_label,
        "ProcessType": "Interactive",
        "ProgramArguments": args,
        "RunAtLoad": True,
        "SoftResourceLimits": {"NumberOfFiles": 8192},
        "StandardErrorPath": str(resolved_state / f"launchd-{role}.stderr.log"),
        "StandardOutPath": str(resolved_state / f"launchd-{role}.stdout.log"),
        "ThrottleInterval": 5,
        "WorkingDirectory": str(resolved_state),
    }
    return plistlib.dumps(plist_dict, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def render_systemd_unit(
    *,
    role: Literal["up", "serve", "agent"],
    program_args: Sequence[str],
    state_dir: Path,
    description: str | None = None,
) -> str:
    """Render a rootless ``systemd --user`` service unit (no negative OOMScoreAdjust)."""
    args = _validate_service_args(role=role, program_args=program_args)
    raw_state = os.fspath(state_dir)
    if isinstance(raw_state, bytes):
        raw_state = os.fsdecode(raw_state)
    if any(ch in raw_state for ch in ("\r", "\n", "\x00")):
        raise ValidationError("state_dir contains forbidden control characters")
    resolved_state = Path(os.path.realpath(raw_state))
    resolved_state_str = str(resolved_state)
    if any(ch in resolved_state_str for ch in ("\r", "\n", "\x00")):
        raise ValidationError("state_dir contains forbidden control characters")
    resolved_desc = (
        description.strip()
        if isinstance(description, str) and description.strip()
        else f"fast-worker ({role})"
    )
    if any(ch in resolved_desc for ch in ("\r", "\n", "\x00")):
        raise ValidationError("description contains forbidden control characters")

    exec_start = " ".join(_systemd_escape_arg(a) for a in args)
    working_dir = resolved_state_str.replace("%", "%%")
    env_state_escaped = _systemd_escape_arg(
        f"FAST_WORKER_STATE_DIR={resolved_state_str}",
        escape_dollar=False,
    )
    lines = [
        "[Unit]",
        f"Description={resolved_desc}",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={working_dir}",
        f"Environment={env_state_escaped}",
        f"ExecStart={exec_start}",
        "Restart=on-failure",
        "RestartSec=5",
        "TimeoutStopSec=45",
        "KillMode=mixed",
        "LimitNOFILE=8192",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ]
    return "\n".join(lines)


def default_service_path(
    *,
    role: Literal["up", "serve", "agent"],
    platform_kind: Literal["launchd", "systemd"],
) -> Path:
    """Return the default user-level service definition path for ``launchd`` or ``systemd``."""
    if role not in _VALID_SERVICE_ROLES:
        valid = ", ".join(sorted(_VALID_SERVICE_ROLES))
        raise ValidationError(f"invalid service role {role!r}; expected one of: {valid}")
    if platform_kind not in _VALID_SERVICE_PLATFORMS:
        valid = ", ".join(sorted(_VALID_SERVICE_PLATFORMS))
        raise ValidationError(
            f"invalid platform_kind {platform_kind!r}; expected one of: {valid}"
        )
    if platform_kind == "launchd":
        return (
            Path.home()
            / "Library"
            / "LaunchAgents"
            / f"com.fast-silicon.fast-worker.{role}.plist"
        )
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    config_root = Path(xdg_config) if xdg_config else (Path.home() / ".config")
    return config_root / "systemd" / "user" / f"fast-worker-{role}.service"


__all__ = [
    "MAX_RESIDENT_IDLE_SEC",
    "AgentConfig",
    "WorkerAgent",
    "default_service_path",
    "derive_node_id",
    "discover_cached_weights",
    "render_launchd_plist",
    "render_systemd_unit",
]
