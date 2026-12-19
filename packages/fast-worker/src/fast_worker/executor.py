"""Process-group job executor with live PGID controls, memory watchdog, and receipts.

Pure Python 3.12+ stdlib implementation with zero external dependencies.

Lifecycle guarantees:
1. Acquire ``LegacyFlockGuard.acquire_nonblocking()`` BEFORE planning/spawning
   when ``legacy_lock_path`` is set, injecting the three lock-inheritance env
   vars into the child environment.
2. Spawn the subprocess with ``start_new_session=True`` so it owns a dedicated
   process group (``pgid == proc.pid``), capturing merged stdout+stderr via a
   non-blocking size-capped log writer (``max_log_bytes``).
3. Monitor wall-clock ``timeout_sec``, external cancellation, and a periodic
   process-group physical-memory watchdog summing ``phys_footprint`` (Darwin
   ``libproc.proc_pid_rusage(RUSAGE_INFO_V4)``) or ``VmRSS`` (Linux ``/proc``)
   across every live PID in ``pgid``.
4. Teardown invariant (BUG-1 / P1-2): on cancel, timeout, or
   ``mem_limit_exceeded``, ALWAYS send ``SIGCONT`` first (waking any
   ``SIGSTOP``'d children) followed by ``SIGTERM`` to ``-pgid``, wait up to
   ``kill_grace_sec`` for BOTH leader reap and zero remaining PGID PIDs,
   escalate to ``SIGKILL`` across the full PGID until every process in ``pgid``
   is dead, stop ``caffeinate`` if active, flush logs, release placement
   allocations, and ONLY THEN release ``LegacyFlockGuard``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field, replace
import errno
import json
import math
import os
from pathlib import Path
import re
import select
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, BinaryIO, Callable, Mapping

from fast_worker.legacy_lock import (
    GPU_PROOF_ENV,
    LegacyFlockGuard,
    LegacyLockBusyError,
    M4_LOCK_HELD_ENV,
    canonical_lock_path,
)
from fast_worker.models import VALID_PYTHON_MODES, VALID_SYNC_MODES, sanitize_log_line
from fast_worker.redaction import scrub_observer_text
from fast_worker.placement import (
    TIMEOUT_SEC_ENV,
    NoopPlacement,
    PlacementBackend,
    PlacementPlan,
    PlacementRequest,
    _snapshot_procfs_pid_tree,
    apply_darwin_io_policy,
    build_child_env,
    create_placement_backend,
    list_descendant_tree,
    list_pgid_pids,
    read_pgid_footprint_mib,
    read_pid_cpu_rss_sample,
    read_pid_footprint_mib,
    read_pid_footprint_sample,
    read_pid_lifetime_max_footprint_mib,
    read_pid_tick_sample,
)

_ORIG_READ_PGID_FOOTPRINT_MIB = read_pgid_footprint_mib
_ORIG_READ_PID_FOOTPRINT_MIB = read_pid_footprint_mib
_ORIG_READ_PID_LIFETIME_MAX_MIB = read_pid_lifetime_max_footprint_mib
_ORIG_LIST_PGID_PIDS = list_pgid_pids
_ORIG_LIST_DESCENDANT_TREE = list_descendant_tree

RECEIPT_SCHEMA_VERSION = "fast-worker.receipt.v1"
VALID_RECEIPT_STATES: tuple[str, ...] = (
    "succeeded",
    "failed",
    "timed_out",
    "cancelled",
    "mem_limit_exceeded",
)
DEFAULT_MAX_LOG_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_MARKER_BYTES = 2 * 1024 * 1024
DEFAULT_WATCHDOG_INTERVAL_SEC = 0.25
DEFAULT_LIVENESS_THROTTLE_SEC = 0.5
DEFAULT_LAUNCH_TIMEOUT_SEC = 15.0
# Executor-emitted ``[fw-tick]`` liveness line cadence (fs-hgmp). ``0`` disables ticks.
DEFAULT_TICK_INTERVAL_SEC = 60.0
TICK_INTERVAL_ENV = "FAST_WORKER_TICK_SEC"
TICK_LINE_PREFIX = "[fw-tick]"
RECEIPT_LINE_PREFIX = "[fw-receipt]"
PYTHONUNBUFFERED_ENV = "PYTHONUNBUFFERED"
_MAX_PARTIAL_LINE_BYTES = 4096
_MAX_PAUSE_FIFO_BUF_BYTES = 65536
_POLL_SLICE_SEC = 0.05
_LAUNCH_POLL_SLICE_SEC = 0.05
_TEARDOWN_POLL_SEC = 0.02
_SIGKILL_WAIT_SEC = 5.0
_LAUNCH_ERR_PREFIX = b"__FW_LAUNCH_ERR__:"
_SAFE_FIFO_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_SAFE_TRIGGER_SLUG_RE = re.compile(r"[^a-z0-9_.-]+")
# Receipt-specific scrubbers layered on top of ``redaction.scrub_observer_text``:
# collapse all non-home/tilde/Windows paths (and any trailing segments after a
# redacted ``<path>`` home prefix), emails/user@host, private hostnames, and
# RFC1918 private IPs so ``[fw-receipt]`` lines stay completely leak-free.
_RECEIPT_PATH_RE = re.compile(
    r"(?:<path>(?:[/\\][^\s'\",;:)\]}]+)+|"
    r"~(?:[/\\][^\s'\",;:)\]}]+)+|"
    r"(?:(?<=^)|(?<=[\s'\"(\[=:,]))(?:/[A-Za-z0-9_.-]+){2,}[^\s'\",;:)\]}]*|"
    r"[A-Za-z]:\\[^\s'\",;:)\]}]+)"
)
_RECEIPT_USER_HOST_RE = re.compile(r"\b[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\b")
_RECEIPT_PRIVATE_HOST_RE = re.compile(
    r"(?i)\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:local|lan|home|internal|arpa|localdomain)\b"
)
_RECEIPT_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)

kIOPMAssertionTypePreventUserIdleSystemSleep: bytes = b"PreventUserIdleSystemSleep"
kIOPMAssertionLevelOn: int = 255
_CF_STRING_ENCODING_UTF8: int = 0x08000100

_DARWIN_POWER_LIBS_LOCK = threading.Lock()
_DARWIN_POWER_LIBS_LOADED = False
_DARWIN_CF_LIB: ctypes.CDLL | None = None
_DARWIN_IOKIT_LIB: ctypes.CDLL | None = None


def _get_darwin_power_libs() -> tuple[ctypes.CDLL, ctypes.CDLL] | None:
    """Lazy-load Darwin CoreFoundation & IOKit frameworks for IOKit power assertions."""
    global _DARWIN_POWER_LIBS_LOADED, _DARWIN_CF_LIB, _DARWIN_IOKIT_LIB
    if sys.platform != "darwin":
        return None
    if _DARWIN_POWER_LIBS_LOADED:
        if _DARWIN_CF_LIB is not None and _DARWIN_IOKIT_LIB is not None:
            return _DARWIN_CF_LIB, _DARWIN_IOKIT_LIB
        return None
    with _DARWIN_POWER_LIBS_LOCK:
        if not _DARWIN_POWER_LIBS_LOADED:
            try:
                cf = ctypes.CDLL(
                    "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
                )
                cf.CFStringCreateWithCString.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_uint32,
                ]
                cf.CFStringCreateWithCString.restype = ctypes.c_void_p
                cf.CFRelease.argtypes = [ctypes.c_void_p]
                cf.CFRelease.restype = None

                iokit = ctypes.CDLL(
                    "/System/Library/Frameworks/IOKit.framework/IOKit"
                )
                iokit.IOPMAssertionCreateWithName.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                iokit.IOPMAssertionCreateWithName.restype = ctypes.c_int32
                iokit.IOPMAssertionRelease.argtypes = [ctypes.c_uint32]
                iokit.IOPMAssertionRelease.restype = ctypes.c_int32

                _DARWIN_CF_LIB = cf
                _DARWIN_IOKIT_LIB = iokit
            except (OSError, AttributeError):
                _DARWIN_CF_LIB = None
                _DARWIN_IOKIT_LIB = None
            _DARWIN_POWER_LIBS_LOADED = True
    if _DARWIN_CF_LIB is not None and _DARWIN_IOKIT_LIB is not None:
        return _DARWIN_CF_LIB, _DARWIN_IOKIT_LIB
    return None


class DarwinPowerAssertion:
    """Native macOS IOKit idle-sleep prevention assertion (zero ``caffeinate`` subprocesses).

    Uses lazy ``ctypes`` bindings to ``IOPMAssertionCreateWithName`` and
    ``IOPMAssertionRelease``. Off-Darwin (Linux), ``acquire()`` cleanly returns ``False``
    and ``release()`` is a no-op.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._assertion_id: int | None = None
        self._released: bool = False

    @property
    def active(self) -> bool:
        with self._lock:
            return self._assertion_id is not None

    @property
    def assertion_id(self) -> int | None:
        with self._lock:
            return self._assertion_id

    def poll(self) -> int | None:
        """Process-like status probe: ``None`` while active, ``0`` when inactive or released."""
        with self._lock:
            return None if self._assertion_id is not None else 0

    def acquire(self, reason: str = "fast-worker job") -> bool:
        """Acquire a ``PreventUserIdleSystemSleep`` IOKit power assertion."""
        with self._lock:
            if self._assertion_id is not None:
                return True
            if sys.platform != "darwin":
                return False
            libs = _get_darwin_power_libs()
            if libs is None:
                return False
            cf, iokit = libs
            clean_reason = (str(reason).strip() if reason else "fast-worker job")[:128]
            reason_bytes = clean_reason.encode("utf-8", errors="replace") or b"fast-worker job"
            cf_type: int | None = None
            cf_reason: int | None = None
            try:
                cf_type = cf.CFStringCreateWithCString(
                    None,
                    kIOPMAssertionTypePreventUserIdleSystemSleep,
                    _CF_STRING_ENCODING_UTF8,
                )
                cf_reason = cf.CFStringCreateWithCString(
                    None,
                    reason_bytes,
                    _CF_STRING_ENCODING_UTF8,
                )
                if not cf_type or not cf_reason:
                    return False
                aid = ctypes.c_uint32(0)
                rc = int(
                    iokit.IOPMAssertionCreateWithName(
                        cf_type,
                        kIOPMAssertionLevelOn,
                        cf_reason,
                        ctypes.byref(aid),
                    )
                )
                if rc == 0:
                    self._assertion_id = int(aid.value)
                    self._released = False
                    return True
                return False
            except Exception:
                return False
            finally:
                if cf_reason:
                    try:
                        cf.CFRelease(cf_reason)
                    except Exception:
                        pass
                if cf_type:
                    try:
                        cf.CFRelease(cf_type)
                    except Exception:
                        pass

    def release(self) -> None:
        """Idempotently release the IOKit power assertion if currently held."""
        with self._lock:
            aid = self._assertion_id
            if aid is None:
                self._released = True
                return
            self._assertion_id = None
            self._released = True
        libs = _get_darwin_power_libs()
        if libs is None:
            return
        _cf, iokit = libs
        try:
            iokit.IOPMAssertionRelease(ctypes.c_uint32(aid))
        except Exception:
            pass

    def __enter__(self) -> DarwinPowerAssertion:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class LaunchTimeoutError(TimeoutError):
    """Raised when a child process fails to complete pre-exec setup within its startup deadline."""


class LaunchCancelledError(RuntimeError):
    """Raised when cancellation or shutdown interrupts a child before exec completes."""


def resolve_tick_interval_sec(
    value: float | None, environ: Mapping[str, str] | None = None
) -> float:
    """Resolve the effective ``[fw-tick]`` interval in seconds (``0.0`` = disabled).

    An explicit per-job ``value`` wins (must be a finite number ``>= 0``; ``bool``,
    ``NaN``, ``inf``, negative, or non-numeric values raise ``ValueError``). Otherwise
    the daemon-wide default comes from ``FAST_WORKER_TICK_SEC`` in the executor process
    environment (finite ``>= 0``; malformed values are ignored), falling back to
    ``DEFAULT_TICK_INTERVAL_SEC``.
    """
    if value is not None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0.0
        ):
            raise ValueError(f"tick_interval_sec must be finite >= 0, got {value!r}")
        return float(value)
    env = os.environ if environ is None else environ
    raw = env.get(TICK_INTERVAL_ENV)
    if raw is not None and raw.strip():
        try:
            parsed = float(raw)
        except ValueError:
            parsed = math.nan
        if math.isfinite(parsed) and parsed >= 0.0:
            return parsed
    return DEFAULT_TICK_INTERVAL_SEC


def _sanitize_receipt_failure(reason: str | None, *, max_len: int = 120) -> str | None:
    """Sanitize a failure reason for ``[fw-receipt]`` with zero paths, secrets, or whitespace."""
    if not isinstance(reason, str) or not reason.strip():
        return None
    cleaned = sanitize_log_line(reason, max_len=512)
    if not cleaned:
        return None
    cleaned = scrub_observer_text(
        cleaned,
        home_replacement="<path>",
        redacted="<redacted>",
        strict_inline_labels=True,
    )
    cleaned = _RECEIPT_PATH_RE.sub("<path>", cleaned)
    cleaned = _RECEIPT_USER_HOST_RE.sub("<redacted>", cleaned)
    cleaned = _RECEIPT_PRIVATE_HOST_RE.sub("<host>", cleaned)
    cleaned = _RECEIPT_PRIVATE_IP_RE.sub("<ip>", cleaned)
    cleaned = "_".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_")
    return cleaned or None


def classify_termination_trigger(
    state: str,
    exit_code: int | None = None,
    failure_reason: str | None = None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Classify a terminal job outcome into a compact, deterministic trigger label."""
    st = str(state or "").strip().lower()
    reason = str(failure_reason or "").strip()
    reason_low = reason.lower()
    if st == "succeeded":
        return "normal"
    if (
        st == "mem_limit_exceeded"
        or reason_low == "mem_limit_exceeded"
        or reason_low.startswith("mem_limit_exceeded")
    ):
        return "mem_limit_exceeded"
    if st == "timed_out":
        if reason_low == "stall_timeout" or "stall_timeout" in reason_low:
            return "stall_timeout"
        return "timeout"
    if st == "lease_lost" or reason_low == "lease_lost" or reason_low.startswith("lease_lost"):
        return "lease_lost"
    if reason_low == "fencing_abort" or reason_low.startswith("fencing_abort"):
        return "fencing_abort"
    if st == "cancelled":
        return "cancelled"
    if reason_low == "stall_timeout" or "stall_timeout" in reason_low:
        return "stall_timeout"
    if reason_low in ("timed_out", "timeout"):
        return "timeout"
    if (
        (isinstance(extra, Mapping) and bool(extra.get("preflight_failed")))
        or reason_low.startswith(("preflight_", "precheck_"))
    ):
        return "precheck_failed"
    if reason_low.startswith(("launch_error", "launch_failed", "launch_timeout")):
        return "launch_failed"
    if (
        isinstance(exit_code, int)
        and not isinstance(exit_code, bool)
        and exit_code != 0
        and not reason_low.startswith(("artifact_error", "sync_error"))
    ):
        return "nonzero_exit"
    if reason:
        head = reason.split(":", 1)[0].strip().lower()
        slug = _SAFE_TRIGGER_SLUG_RE.sub("_", head).strip("_.-")[:48]
        if slug:
            return slug
    if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code == 0:
        return "normal"
    return _SAFE_TRIGGER_SLUG_RE.sub("_", st).strip("_.-")[:48] or "unknown"


def format_terminal_receipt_line(
    *,
    state: str,
    exit_code: int | None = None,
    termination_trigger: str | None = None,
    wall_s: float | None = None,
    peak_mib: float | None = None,
    swap_mib: float | None = None,
    artifacts: int | None = None,
    failure_reason: str | None = None,
) -> str:
    """Format one single-line, leak-free ``[fw-receipt]`` terminal marker for job logs."""
    st = _SAFE_TRIGGER_SLUG_RE.sub("_", str(state or "unknown").strip().lower()).strip("_.-") or "unknown"
    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
        exit_str = str(exit_code)
    else:
        exit_str = "none"
    if isinstance(termination_trigger, str) and termination_trigger.strip():
        trig = (
            _SAFE_TRIGGER_SLUG_RE.sub("_", termination_trigger.strip().lower()).strip("_.-")[:48]
            or "unknown"
        )
    else:
        trig = classify_termination_trigger(
            state=st,
            exit_code=exit_code,
            failure_reason=failure_reason,
        )
    parts: list[str] = [
        RECEIPT_LINE_PREFIX,
        f"state={st}",
        f"exit_code={exit_str}",
        f"trigger={trig}",
    ]
    if (
        wall_s is not None
        and not isinstance(wall_s, bool)
        and isinstance(wall_s, (int, float))
        and math.isfinite(wall_s)
    ):
        parts.append(f"wall_s={max(0.0, float(wall_s)):.1f}")
    if (
        peak_mib is not None
        and not isinstance(peak_mib, bool)
        and isinstance(peak_mib, (int, float))
        and math.isfinite(peak_mib)
    ):
        parts.append(f"peak_mib={max(0.0, float(peak_mib)):.0f}")
    if (
        swap_mib is not None
        and not isinstance(swap_mib, bool)
        and isinstance(swap_mib, (int, float))
        and math.isfinite(swap_mib)
    ):
        norm_swap = 0.0 if abs(float(swap_mib)) < 0.05 else float(swap_mib)
        parts.append(f"swap_mib={norm_swap:+.1f}")
    if artifacts is not None and not isinstance(artifacts, bool) and isinstance(artifacts, int):
        parts.append(f"artifacts={max(0, artifacts)}")
    sanitized_failure = _sanitize_receipt_failure(failure_reason)
    if sanitized_failure:
        parts.append(f"failure={sanitized_failure}")
    return " ".join(parts)


@dataclass(frozen=True)
class ExecutionSpec:
    """Complete execution specification for a single local job run."""

    job_id: str
    cmd: list[str]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    placement: PlacementRequest = field(default_factory=PlacementRequest)
    timeout_sec: float | None = None
    max_paused_wall_sec: float | None = None
    kill_grace_sec: float = 15.0
    mem_limit_gb: float | None = None
    legacy_lock_path: str | None = None
    log_path: str = ""
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES
    pausable: bool = False
    gpu_pausable: bool = False
    demotable: bool = True
    watchdog_interval_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC
    legacy_lock_retry_sec: float = 0.2
    inherit_env: bool = True
    sync_mode: str = "none"
    python_mode: str = "none"
    base_repo_dir: str | None = None
    stall_timeout_sec: float | None = None
    # ``None`` = daemon default (``FAST_WORKER_TICK_SEC`` env, else 60 s); ``0`` disables.
    tick_interval_sec: float | None = None
    launch_timeout_sec: float = DEFAULT_LAUNCH_TIMEOUT_SEC
    launch_cancel_event: threading.Event | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    on_output_liveness: Callable[[float, str], None] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    on_before_log_flush: Callable[[], None] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not self.job_id or not isinstance(self.job_id, str):
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(self.cmd, list) or len(self.cmd) == 0 or not all(isinstance(x, str) for x in self.cmd):
            raise ValueError("cmd must be a non-empty list of strings")
        if self.timeout_sec is not None:
            if (
                isinstance(self.timeout_sec, bool)
                or not isinstance(self.timeout_sec, (int, float))
                or not math.isfinite(self.timeout_sec)
                or self.timeout_sec <= 0.0
            ):
                raise ValueError(f"timeout_sec must be finite > 0, got {self.timeout_sec!r}")
            object.__setattr__(self, "timeout_sec", float(self.timeout_sec))
        if self.max_paused_wall_sec is not None:
            if (
                isinstance(self.max_paused_wall_sec, bool)
                or not isinstance(self.max_paused_wall_sec, (int, float))
                or not math.isfinite(self.max_paused_wall_sec)
                or self.max_paused_wall_sec <= 0.0
            ):
                raise ValueError(
                    f"max_paused_wall_sec must be finite > 0, got {self.max_paused_wall_sec!r}"
                )
            object.__setattr__(self, "max_paused_wall_sec", float(self.max_paused_wall_sec))
        if (
            isinstance(self.kill_grace_sec, bool)
            or not isinstance(self.kill_grace_sec, (int, float))
            or not math.isfinite(self.kill_grace_sec)
            or self.kill_grace_sec < 0.0
        ):
            raise ValueError(f"kill_grace_sec must be finite >= 0, got {self.kill_grace_sec!r}")
        object.__setattr__(self, "kill_grace_sec", float(self.kill_grace_sec))
        if self.mem_limit_gb is not None:
            if (
                isinstance(self.mem_limit_gb, bool)
                or not isinstance(self.mem_limit_gb, (int, float))
                or not math.isfinite(self.mem_limit_gb)
                or self.mem_limit_gb <= 0.0
            ):
                raise ValueError(f"mem_limit_gb must be finite > 0, got {self.mem_limit_gb!r}")
            object.__setattr__(self, "mem_limit_gb", float(self.mem_limit_gb))
        if not isinstance(self.max_log_bytes, int) or isinstance(self.max_log_bytes, bool) or self.max_log_bytes < 0:
            raise ValueError(f"max_log_bytes must be an integer >= 0, got {self.max_log_bytes!r}")
        if not isinstance(self.pausable, bool):
            raise ValueError(f"pausable must be a boolean, got {self.pausable!r}")
        if not isinstance(self.gpu_pausable, bool):
            raise ValueError(f"gpu_pausable must be a boolean, got {self.gpu_pausable!r}")
        if self.pausable and self.gpu_pausable:
            raise ValueError("pausable and gpu_pausable cannot both be True")
        if (
            isinstance(self.watchdog_interval_sec, bool)
            or not isinstance(self.watchdog_interval_sec, (int, float))
            or not math.isfinite(self.watchdog_interval_sec)
            or self.watchdog_interval_sec <= 0.0
        ):
            raise ValueError(
                f"watchdog_interval_sec must be finite > 0, got {self.watchdog_interval_sec!r}"
            )
        object.__setattr__(self, "watchdog_interval_sec", float(self.watchdog_interval_sec))
        if (
            isinstance(self.legacy_lock_retry_sec, bool)
            or not isinstance(self.legacy_lock_retry_sec, (int, float))
            or not math.isfinite(self.legacy_lock_retry_sec)
            or self.legacy_lock_retry_sec < 0.0
        ):
            raise ValueError(
                f"legacy_lock_retry_sec must be finite >= 0, got {self.legacy_lock_retry_sec!r}"
            )
        object.__setattr__(self, "legacy_lock_retry_sec", float(self.legacy_lock_retry_sec))
        if self.sync_mode not in VALID_SYNC_MODES:
            raise ValueError(
                f"invalid sync_mode {self.sync_mode!r}; expected one of {sorted(VALID_SYNC_MODES)}"
            )
        if self.python_mode not in VALID_PYTHON_MODES:
            raise ValueError(
                f"invalid python_mode {self.python_mode!r}; expected one of {sorted(VALID_PYTHON_MODES)}"
            )
        if self.stall_timeout_sec is not None:
            if (
                isinstance(self.stall_timeout_sec, bool)
                or not isinstance(self.stall_timeout_sec, (int, float))
                or not math.isfinite(self.stall_timeout_sec)
                or self.stall_timeout_sec <= 0.0
            ):
                raise ValueError(
                    f"stall_timeout_sec must be finite > 0, got {self.stall_timeout_sec!r}"
                )
            object.__setattr__(self, "stall_timeout_sec", float(self.stall_timeout_sec))
        if self.tick_interval_sec is not None:
            if (
                isinstance(self.tick_interval_sec, bool)
                or not isinstance(self.tick_interval_sec, (int, float))
                or not math.isfinite(self.tick_interval_sec)
                or self.tick_interval_sec < 0.0
            ):
                raise ValueError(
                    f"tick_interval_sec must be finite >= 0, got {self.tick_interval_sec!r}"
                )
            object.__setattr__(self, "tick_interval_sec", float(self.tick_interval_sec))
        if (
            isinstance(self.launch_timeout_sec, bool)
            or not isinstance(self.launch_timeout_sec, (int, float))
            or not math.isfinite(self.launch_timeout_sec)
            or self.launch_timeout_sec <= 0.0
        ):
            raise ValueError(
                f"launch_timeout_sec must be finite > 0, got {self.launch_timeout_sec!r}"
            )
        object.__setattr__(self, "launch_timeout_sec", float(self.launch_timeout_sec))
        if self.on_output_liveness is not None and not callable(self.on_output_liveness):
            raise ValueError("on_output_liveness must be callable or None")
        if self.on_before_log_flush is not None and not callable(self.on_before_log_flush):
            raise ValueError("on_before_log_flush must be callable or None")

    def effective_mem_limit_gb(self) -> float | None:
        if self.mem_limit_gb is not None:
            return self.mem_limit_gb
        return self.placement.mem_limit_gb

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "cmd": list(self.cmd),
            "cwd": self.cwd,
            "env": dict(self.env),
            "placement": self.placement.to_dict(),
            "timeout_sec": self.timeout_sec,
            "kill_grace_sec": self.kill_grace_sec,
            "mem_limit_gb": self.mem_limit_gb,
            "legacy_lock_path": self.legacy_lock_path,
            "log_path": self.log_path,
            "max_log_bytes": self.max_log_bytes,
            "pausable": self.pausable,
            "gpu_pausable": self.gpu_pausable,
            "demotable": self.demotable,
            "watchdog_interval_sec": self.watchdog_interval_sec,
            "legacy_lock_retry_sec": self.legacy_lock_retry_sec,
            "inherit_env": self.inherit_env,
            "sync_mode": self.sync_mode,
            "python_mode": self.python_mode,
            "base_repo_dir": self.base_repo_dir,
            "stall_timeout_sec": self.stall_timeout_sec,
            "tick_interval_sec": self.tick_interval_sec,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionSpec:
        placement_raw = data.get("placement")
        placement = (
            placement_raw
            if isinstance(placement_raw, PlacementRequest)
            else PlacementRequest.from_dict(placement_raw or {})
        )
        timeout_raw = data.get("timeout_sec")
        mem_raw = data.get("mem_limit_gb")
        stall_raw = data.get("stall_timeout_sec")
        tick_raw = data.get("tick_interval_sec")
        return cls(
            job_id=str(data["job_id"]),
            cmd=[str(x) for x in data["cmd"]],
            cwd=(str(data["cwd"]) if data.get("cwd") is not None else None),
            env={str(k): str(v) for k, v in dict(data.get("env", {})).items()},
            placement=placement,
            timeout_sec=(float(timeout_raw) if timeout_raw is not None else None),
            kill_grace_sec=float(data.get("kill_grace_sec", 15.0)),
            mem_limit_gb=(float(mem_raw) if mem_raw is not None else None),
            legacy_lock_path=(
                str(data["legacy_lock_path"]) if data.get("legacy_lock_path") is not None else None
            ),
            log_path=str(data.get("log_path", "")),
            max_log_bytes=int(data.get("max_log_bytes", DEFAULT_MAX_LOG_BYTES)),
            pausable=bool(data.get("pausable", False)),
            gpu_pausable=bool(data.get("gpu_pausable", False)),
            demotable=bool(data.get("demotable", True)),
            watchdog_interval_sec=float(data.get("watchdog_interval_sec", DEFAULT_WATCHDOG_INTERVAL_SEC)),
            legacy_lock_retry_sec=float(data.get("legacy_lock_retry_sec", 0.2)),
            inherit_env=bool(data.get("inherit_env", True)),
            sync_mode=str(data.get("sync_mode", "none")),
            python_mode=str(data.get("python_mode", "none")),
            base_repo_dir=(
                str(data["base_repo_dir"]) if data.get("base_repo_dir") is not None else None
            ),
            stall_timeout_sec=(float(stall_raw) if stall_raw is not None else None),
            tick_interval_sec=(
                float(tick_raw)
                if tick_raw is not None
                and isinstance(tick_raw, (int, float))
                and not isinstance(tick_raw, bool)
                else tick_raw
            ),
        )


@dataclass(frozen=True)
class ExecutionReceipt:
    """Structured final receipt emitted after job teardown completes."""

    schema_version: str = RECEIPT_SCHEMA_VERSION
    job_id: str = ""
    state: str = "failed"
    exit_code: int | None = None
    failure_reason: str | None = None
    started_at: float = 0.0
    finished_at: float = 0.0
    duration_s: float = 0.0
    peak_pgrp_footprint_mib: float = 0.0
    end_pgrp_footprint_mib: float = 0.0
    peak_inst_pgrp_footprint_mib: float | None = None
    max_proc_lifetime_max_footprint_mib: float | None = None
    placement_tier: str = "auto"
    placement_warnings: list[str] = field(default_factory=list)
    legacy_lock_path: str | None = None
    log_bytes_written: int = 0
    log_truncated: bool = False
    demoted_count: int = 0
    paused_count: int = 0
    paused_s: float = 0.0
    exec_duration_s: float | None = None
    paused_at_exit: bool = False
    last_output_at: float | None = None
    last_log_line: str | None = None

    def __post_init__(self) -> None:
        if self.state not in VALID_RECEIPT_STATES:
            raise ValueError(
                f"Invalid receipt state {self.state!r}; expected one of {VALID_RECEIPT_STATES}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "state": self.state,
            "exit_code": self.exit_code,
            "failure_reason": self.failure_reason,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "peak_pgrp_footprint_mib": self.peak_pgrp_footprint_mib,
            "end_pgrp_footprint_mib": self.end_pgrp_footprint_mib,
            "peak_inst_pgrp_footprint_mib": self.peak_inst_pgrp_footprint_mib,
            "max_proc_lifetime_max_footprint_mib": self.max_proc_lifetime_max_footprint_mib,
            "placement_tier": self.placement_tier,
            "placement_warnings": list(self.placement_warnings),
            "legacy_lock_path": self.legacy_lock_path,
            "log_bytes_written": self.log_bytes_written,
            "log_truncated": self.log_truncated,
            "demoted_count": self.demoted_count,
            "paused_count": self.paused_count,
            "paused_s": self.paused_s,
            "exec_duration_s": self.exec_duration_s,
            "paused_at_exit": self.paused_at_exit,
            "last_output_at": self.last_output_at,
            "last_log_line": self.last_log_line,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionReceipt:
        exit_raw = data.get("exit_code")
        last_out_raw = data.get("last_output_at")
        last_line_raw = data.get("last_log_line")
        return cls(
            schema_version=str(data.get("schema_version", RECEIPT_SCHEMA_VERSION)),
            job_id=str(data.get("job_id", "")),
            state=str(data.get("state", "failed")),
            exit_code=(int(exit_raw) if exit_raw is not None else None),
            failure_reason=(
                str(data["failure_reason"]) if data.get("failure_reason") is not None else None
            ),
            started_at=float(data.get("started_at", 0.0)),
            finished_at=float(data.get("finished_at", 0.0)),
            duration_s=float(data.get("duration_s", 0.0)),
            peak_pgrp_footprint_mib=float(data.get("peak_pgrp_footprint_mib", 0.0)),
            end_pgrp_footprint_mib=float(data.get("end_pgrp_footprint_mib", 0.0)),
            peak_inst_pgrp_footprint_mib=(
                float(data["peak_inst_pgrp_footprint_mib"])
                if data.get("peak_inst_pgrp_footprint_mib") is not None
                else None
            ),
            max_proc_lifetime_max_footprint_mib=(
                float(data["max_proc_lifetime_max_footprint_mib"])
                if data.get("max_proc_lifetime_max_footprint_mib") is not None
                else None
            ),
            placement_tier=str(data.get("placement_tier", "auto")),
            placement_warnings=[str(w) for w in data.get("placement_warnings", [])],
            legacy_lock_path=(
                str(data["legacy_lock_path"]) if data.get("legacy_lock_path") is not None else None
            ),
            log_bytes_written=int(data.get("log_bytes_written", 0)),
            log_truncated=bool(data.get("log_truncated", False)),
            demoted_count=int(data.get("demoted_count", 0)),
            paused_count=int(data.get("paused_count", 0)),
            paused_s=float(data.get("paused_s", 0.0)),
            exec_duration_s=(
                float(data["exec_duration_s"])
                if data.get("exec_duration_s") is not None
                else None
            ),
            paused_at_exit=bool(data.get("paused_at_exit", False)),
            last_output_at=(float(last_out_raw) if last_out_raw is not None else None),
            last_log_line=(str(last_line_raw) if last_line_raw is not None else None),
        )


class CappedLogWriter:
    """Append-only size-capped pipe drainer keeping runaway job logs bounded.

    Continues reading from the subprocess pipe until EOF even after
    ``max_log_bytes`` is reached so noisy children never stall on a full pipe.
    Appends a single truncation notice once the cap is exceeded and flushes
    every chunk immediately for byte-offset live tailing.
    """

    def __init__(
        self,
        log_path: str | Path,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
        *,
        max_marker_bytes: int = DEFAULT_MAX_MARKER_BYTES,
        file_obj: BinaryIO | None = None,
        started_at: float | None = None,
        started_mono: float | None = None,
        on_output_liveness: Callable[[float, str], None] | None = None,
        liveness_throttle_sec: float = DEFAULT_LIVENESS_THROTTLE_SEC,
        monotonic_fn: Callable[[], float] | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self._log_path = Path(log_path)
        self._max_log_bytes = max(0, int(max_log_bytes))
        self._max_marker_bytes = max(0, int(max_marker_bytes))
        self._file_obj: BinaryIO | None = file_obj
        self._monotonic_fn = monotonic_fn
        self._time_fn = time_fn
        self._bytes_written = 0
        self._job_bytes_written = 0
        self._marker_bytes_written = 0
        self._truncated = False
        self._last_output_at: float = (
            float(started_at)
            if started_at is not None
            else (time_fn() if time_fn is not None else time.time())
        )
        self._last_output_mono: float = (
            float(started_mono)
            if started_mono is not None
            else (monotonic_fn() if monotonic_fn is not None else time.monotonic())
        )
        self._last_log_line: str | None = None
        self._live_out: BinaryIO | None = None
        self._at_line_start = True
        self._on_output_liveness: Callable[[float, str], None] | None = on_output_liveness
        self._liveness_throttle_sec: float = max(0.0, float(liveness_throttle_sec))
        # Lock order: always acquire ``_io_lock`` before ``_lock`` (never the reverse),
        # and never hold either lock across blocking pipe reads or liveness callbacks.
        self._io_lock = threading.Lock()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pipe: Any = None

    @property
    def bytes_written(self) -> int:
        with self._lock:
            return self._bytes_written

    @property
    def truncated(self) -> bool:
        with self._lock:
            return self._truncated

    @property
    def last_output_at(self) -> float:
        with self._lock:
            return self._last_output_at

    @property
    def last_output_mono(self) -> float:
        with self._lock:
            return self._last_output_mono

    @property
    def last_log_line(self) -> str | None:
        with self._lock:
            return self._last_log_line

    def set_start_timestamps(self, started_at: float, started_mono: float) -> None:
        with self._lock:
            self._last_output_at = float(started_at)
            self._last_output_mono = float(started_mono)

    def set_output_liveness_callback(
        self, callback: Callable[[float, str], None] | None
    ) -> None:
        with self._lock:
            self._on_output_liveness = callback

    def write_marker(self, text: str) -> bool:
        """Append an executor-generated line (e.g. ``[fw-tick]``) to the live job log.

        Markers never advance ``last_output_at`` / ``last_output_mono`` (stall-timeout
        anchor), never replace ``last_log_line``, never fire the output-liveness callback,
        and never count against the child's ``max_log_bytes`` budget (capped independently
        by ``max_marker_bytes`` to guard against sub-second tick floods). If the child
        left a partial line, a newline is inserted first so the marker stays on its own
        line. Returns ``False`` when the drain thread is not (or no longer) writing the
        log or the marker budget is exhausted.
        """
        data = text.encode("utf-8", errors="replace")
        if not data.endswith(b"\n"):
            data += b"\n"
        with self._io_lock:
            out = self._live_out
            if out is None:
                return False
            if not self._at_line_start:
                data = b"\n" + data
            if (self._marker_bytes_written + len(data)) > self._max_marker_bytes:
                return False
            try:
                out.write(data)
                out.flush()
            except (OSError, ValueError):
                return False
            self._marker_bytes_written += len(data)
            self._at_line_start = True
            with self._lock:
                self._bytes_written += len(data)
        return True

    def _invoke_liveness(self, ts: float, line: str) -> None:
        with self._lock:
            cb = self._on_output_liveness
        if cb is None:
            return
        try:
            cb(ts, line)
        except Exception:
            pass

    @staticmethod
    def _extract_last_completed_line(chunk: bytes, line_buf: bytearray) -> str | None:
        parts = chunk.replace(b"\r", b"\n").split(b"\n")
        if len(parts) == 1:
            rem = _MAX_PARTIAL_LINE_BYTES - len(line_buf)
            if rem > 0:
                line_buf.extend(parts[0][:rem])
            return None

        rem = _MAX_PARTIAL_LINE_BYTES - len(line_buf)
        if rem > 0:
            line_buf.extend(parts[0][:rem])
        first_complete = bytes(line_buf)
        line_buf.clear()
        line_buf.extend(parts[-1][:_MAX_PARTIAL_LINE_BYTES])

        # Scan completed segments from newest to oldest to find the latest non-empty sanitized line.
        for idx in range(len(parts) - 2, 0, -1):
            raw_seg = parts[idx]
            if not raw_seg:
                continue
            cleaned = sanitize_log_line(raw_seg.decode("utf-8", errors="replace"))
            if cleaned:
                return cleaned
        if first_complete:
            cleaned = sanitize_log_line(first_complete.decode("utf-8", errors="replace"))
            if cleaned:
                return cleaned
        return None

    def close(self) -> None:
        """Close any pre-opened file handle if the drain thread was never started."""
        if self._thread is None and self._file_obj is not None:
            out = self._file_obj
            self._file_obj = None
            try:
                out.close()
            except Exception:
                pass

    def start(self, pipe: Any) -> None:
        self._pipe = pipe
        if self._file_obj is None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._file_obj = open(self._log_path, "wb")
        thread = threading.Thread(
            target=self._drain,
            name=f"fw-log-{self._log_path.name}",
            daemon=True,
        )
        try:
            thread.start()
        except BaseException:
            self.close()
            raise
        self._thread = thread

    def _drain(self) -> None:
        pipe = self._pipe
        out = self._file_obj
        self._file_obj = None
        line_buf = bytearray()
        last_cb_mono: float | None = None
        pending_cb: tuple[float, str] | None = None
        try:
            if pipe is None or out is None:
                return
            try:
                fd = pipe.fileno()
            except Exception:
                fd = -1

            notice = f"\n[fast-worker] log truncated at {self._max_log_bytes} bytes\n".encode("utf-8")
            with self._io_lock:
                self._live_out = out
            while True:
                try:
                    if fd >= 0:
                        chunk = os.read(fd, 16384)
                    else:
                        chunk = pipe.read(16384)
                except InterruptedError:
                    continue
                except OSError:
                    break
                if not chunk:
                    break

                now_mono = self._monotonic_fn() if self._monotonic_fn is not None else time.monotonic()
                now_wall = self._time_fn() if self._time_fn is not None else time.time()
                completed_line = self._extract_last_completed_line(chunk, line_buf)

                with self._lock:
                    if now_mono > self._last_output_mono:
                        self._last_output_mono = now_mono
                    if now_wall > self._last_output_at:
                        self._last_output_at = now_wall
                    emit_ts = self._last_output_at
                    if completed_line:
                        self._last_log_line = completed_line

                with self._io_lock:
                    if not self._truncated:
                        remaining = self._max_log_bytes - self._job_bytes_written
                        if len(chunk) <= remaining:
                            out.write(chunk)
                            out.flush()
                            self._job_bytes_written += len(chunk)
                            self._at_line_start = chunk.endswith(b"\n")
                            with self._lock:
                                self._bytes_written += len(chunk)
                        else:
                            added = 0
                            if remaining > 0:
                                part = chunk[:remaining]
                                out.write(part)
                                self._job_bytes_written += len(part)
                                added += len(part)
                            out.write(notice)
                            out.flush()
                            added += len(notice)
                            self._at_line_start = True
                            with self._lock:
                                self._bytes_written += added
                                self._truncated = True

                if completed_line:
                    if (
                        last_cb_mono is None
                        or (now_mono - last_cb_mono) >= self._liveness_throttle_sec
                    ):
                        self._invoke_liveness(emit_ts, completed_line)
                        last_cb_mono = now_mono
                        pending_cb = None
                    else:
                        pending_cb = (emit_ts, completed_line)

            with self._io_lock:
                self._live_out = None
            try:
                out.close()
            except Exception:
                pass
            out = None

            if line_buf:
                trailing = sanitize_log_line(bytes(line_buf).decode("utf-8", errors="replace"))
                if trailing:
                    with self._lock:
                        self._last_log_line = trailing
                        emit_ts = self._last_output_at
                    pending_cb = (emit_ts, trailing)
            if pending_cb is not None:
                self._invoke_liveness(pending_cb[0], pending_cb[1])
                pending_cb = None
        finally:
            with self._io_lock:
                self._live_out = None
            if out is not None:
                try:
                    out.close()
                except Exception:
                    pass
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def join(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)


def _apply_preexec(
    preexec_affinity: list[int] | None,
    preexec_nice: int | None,
    io_class: str | None = None,
) -> None:
    """Apply Linux CPU affinity, POSIX nice value, and/or Darwin idle I/O policy in the child."""
    if preexec_affinity is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(preexec_affinity))
    if preexec_nice is not None:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, int(preexec_nice))
        except PermissionError:
            pass
    if io_class == "idle" and sys.platform == "darwin":
        apply_darwin_io_policy("idle")


def _make_preexec_fn(
    plan: PlacementPlan,
    io_class: str | None = None,
) -> Callable[[], None] | None:
    effective_io = io_class if io_class is not None else getattr(plan, "io_class", None)
    needs_darwin_io = effective_io == "idle" and sys.platform == "darwin"
    if plan.preexec_affinity is None and plan.preexec_nice is None and not needs_darwin_io:
        return None
    affinity = list(plan.preexec_affinity) if plan.preexec_affinity is not None else None
    nice = plan.preexec_nice

    def _preexec() -> None:
        _apply_preexec(affinity, nice, effective_io)

    return _preexec


_POSIX_SPAWN_BOOTSTRAP_SCRIPT = (
    "import json,os,signal,sys\n"
    "sync_fd=os.dup(2)\n"
    "os.dup2(1,2)\n"
    "try:\n"
    " for _n in ('SIGPIPE','SIGXFZ','SIGXFSZ'):\n"
    "  _s=getattr(signal,_n,None)\n"
    "  if _s is not None:\n"
    "   try:signal.signal(_s,signal.SIG_DFL)\n"
    "   except(OSError,ValueError):pass\n"
    " if os.getsid(0)!=os.getpid():os.setsid()\n"
    " cfg=json.loads(sys.argv[1])\n"
    " cmd=sys.argv[2:]\n"
    " cwd=cfg.get('cwd')\n"
    " if cwd is not None:os.chdir(cwd)\n"
    " aff=cfg.get('affinity')\n"
    " if aff is not None and hasattr(os,'sched_setaffinity'):"
    "os.sched_setaffinity(0,set(aff))\n"
    " nice=cfg.get('nice')\n"
    " if nice is not None:\n"
    "  try:os.setpriority(os.PRIO_PROCESS,0,int(nice))\n"
    "  except PermissionError:pass\n"
    " if cfg.get('io_class')=='idle' and sys.platform=='darwin':\n"
    "  try:\n"
    "   import ctypes as _ct\n"
    "   _lb=_ct.CDLL('/usr/lib/libSystem.B.dylib')\n"
    "   _lb.setiopolicy_np.argtypes=[_ct.c_int,_ct.c_int,_ct.c_int]\n"
    "   _lb.setiopolicy_np.restype=_ct.c_int\n"
    "   _lb.setiopolicy_np(0,0,3)\n"
    "  except Exception:pass\n"
    " _keep={sync_fd}|set(cfg.get('keep_fds') or ())\n"
    " _fd_dir='/proc/self/fd' if os.path.isdir('/proc/self/fd') else "
    "('/dev/fd' if os.path.isdir('/dev/fd') else None)\n"
    " if _fd_dir is not None:\n"
    "  try:_fds=[int(_x) for _x in os.listdir(_fd_dir) if _x.isdigit()]\n"
    "  except OSError:_fds=[]\n"
    " else:\n"
    "  try:\n"
    "   import resource\n"
    "   _lim=min(4096,int(resource.getrlimit(resource.RLIMIT_NOFILE)[0]))\n"
    "  except Exception:_lim=256\n"
    "  _fds=range(3,_lim)\n"
    " for _fd in _fds:\n"
    "  if _fd>=3 and _fd not in _keep:\n"
    "   try:os.close(_fd)\n"
    "   except OSError:pass\n"
    " os.execvp(cmd[0],cmd)\n"
    "except BaseException as _e:\n"
    " _en=getattr(_e,'errno',None)\n"
    " _p=b'__FW_LAUNCH_ERR__:'+json.dumps({"
    "'type':type(_e).__name__,"
    "'errno':_en if isinstance(_en,int) else None,"
    "'msg':str(_e)"
    "}).encode('utf-8',errors='replace')\n"
    " try:os.write(sync_fd,_p)\n"
    " except OSError:pass\n"
    " os._exit(127)\n"
)


def _build_bootstrap_argv(
    full_cmd: list[str],
    *,
    cwd: str | Path | None,
    affinity: list[int] | None,
    nice: int | None,
    io_class: str | None = None,
    keep_fds: tuple[int, ...] = (),
    script: str | None = None,
) -> list[str]:
    """Build a lock-free ``posix_spawn`` bootstrap argv that applies setsid/cwd/affinity/nice/iopolicy
    in a single-threaded freshly exec'd process before replacing itself via ``os.execvp``.
    """
    cfg: dict[str, Any] = {
        "cwd": os.fspath(cwd) if cwd is not None else None,
        "affinity": list(affinity) if affinity is not None else None,
        "nice": int(nice) if nice is not None else None,
    }
    if io_class == "idle":
        cfg["io_class"] = "idle"
    if keep_fds:
        cfg["keep_fds"] = [int(fd) for fd in keep_fds]
    py_exe = os.path.abspath(sys.executable)
    return [
        py_exe,
        "-S",
        "-I",
        "-c",
        _POSIX_SPAWN_BOOTSTRAP_SCRIPT if script is None else script,
        json.dumps(cfg, separators=(",", ":")),
        *full_cmd,
    ]


def _reconstruct_launch_error(raw: bytes, returncode: int | None) -> Exception:
    """Reconstruct the original OSError/exception emitted on the pre-exec sync pipe."""
    idx = raw.find(_LAUNCH_ERR_PREFIX)
    if idx != -1:
        json_part = raw[idx + len(_LAUNCH_ERR_PREFIX) :]
        try:
            info = json.loads(json_part.decode("utf-8", errors="replace"))
        except Exception:
            info = None
        if isinstance(info, dict):
            err_no = info.get("errno")
            msg = str(info.get("msg") or "child pre-exec failure")
            err_type = str(info.get("type") or "")
            if isinstance(err_no, int):
                return OSError(err_no, msg)
            if err_type == "FileNotFoundError":
                return FileNotFoundError(msg)
            if err_type == "PermissionError":
                return PermissionError(msg)
            return RuntimeError(f"{err_type}: {msg}" if err_type else msg)
    detail = raw.decode("utf-8", errors="replace").strip()
    return OSError(
        f"child pre-exec bootstrap failed (rc={returncode})"
        + (f": {detail}" if detail else "")
    )


def _wait_for_launch_ready(
    proc: subprocess.Popen[bytes],
    *,
    timeout_sec: float,
    cancel_event: threading.Event | None,
    job_id: str,
    monotonic_fn: Callable[[], float] | None = None,
) -> None:
    """Wait up to ``timeout_sec`` for the bootstrap child to close its O_CLOEXEC sync pipe on exec."""
    sync_pipe = proc.stderr
    if sync_pipe is None:
        return
    mono = monotonic_fn if monotonic_fn is not None else time.monotonic
    deadline = mono() + max(0.0, float(timeout_sec))
    chunks: list[bytes] = []
    total_bytes = 0
    sync_fd = sync_pipe.fileno()
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(sync_fd, selectors.EVENT_READ)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise LaunchCancelledError(
                        f"job {job_id!r} cancelled before child completed exec"
                    )
                remaining = deadline - mono()
                if remaining <= 0.0:
                    raise LaunchTimeoutError(
                        f"job {job_id!r} stalled before exec for >{timeout_sec:.2f}s"
                    )
                slice_sec = min(_LAUNCH_POLL_SLICE_SEC, remaining)
                try:
                    events = sel.select(timeout=slice_sec)
                except InterruptedError:
                    continue
                if not events:
                    continue
                try:
                    chunk = os.read(sync_fd, 4096)
                except InterruptedError:
                    continue
                if not chunk:
                    break
                chunks.append(chunk)
                total_bytes += len(chunk)
                if total_bytes >= 65536:
                    break
    finally:
        try:
            sync_pipe.close()
        except Exception:
            pass

    if chunks:
        raw = b"".join(chunks)
        try:
            rc = proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            rc = proc.poll()
        raise _reconstruct_launch_error(raw, rc)


def _safe_killpg(pgid: int, sig: int) -> bool:
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    except OSError:
        return False


def _safe_kill_pid(pid: int, sig: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    except OSError:
        return False


def _is_pid_live_in_expected_pgid(pid: int, expected_pgid: int) -> bool:
    """Return True iff ``pid`` is alive and still belongs to ``expected_pgid`` (PID-reuse guard)."""
    if pid <= 1 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    if expected_pgid > 1:
        try:
            cur_pgid = os.getpgid(pid)
            if cur_pgid != expected_pgid:
                return False
        except OSError:
            return False
    return True


_ORIG_IS_PID_LIVE_IN_EXPECTED_PGID = _is_pid_live_in_expected_pgid


def _group_gone(pgid: int) -> bool:
    """An empty process list or an inspection error is not proof of death."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


def _force_kill_and_reap_pgid(
    proc: subprocess.Popen[bytes],
    pgid: int,
    *,
    wait_sec: float = _SIGKILL_WAIT_SEC,
    extra_pgids: set[int] | None = None,
    extra_pids: dict[int, int] | None = None,
    observed_groups: set[int] | None = None,
) -> None:
    """Escalate to SIGKILL across ``pgid`` and any detached descendant PGIDs/PIDs until dead."""
    self_pid = os.getpid()
    try:
        self_pgid = os.getpgrp()
    except OSError:
        self_pgid = 0

    tracked_pgids: set[int] = set()
    if pgid > 1 and pgid != self_pgid:
        tracked_pgids.add(pgid)
    if extra_pgids:
        for ep in extra_pgids:
            if ep > 1 and ep != self_pgid:
                tracked_pgids.add(ep)
    tracked_pids: dict[int, int] = {}
    if extra_pids:
        for p, p_pg in extra_pids.items():
            if p > 1 and p != self_pid and p_pg != self_pgid:
                tracked_pids[p] = p_pg

    def _discover_descendants() -> None:
        tree_pids, tree_pgids = list_descendant_tree(int(proc.pid), pgid)
        for tpg in tree_pgids:
            if tpg > 1 and tpg != self_pgid:
                tracked_pgids.add(tpg)
        for tp in tree_pids:
            if tp > 1 and tp != self_pid and tp not in tracked_pids:
                try:
                    tpg = os.getpgid(tp)
                except OSError:
                    tpg = pgid
                if tpg != self_pgid:
                    tracked_pids[tp] = tpg
        if observed_groups is not None:
            observed_groups.update(tracked_pgids)
            observed_groups.update(pg for pg in tracked_pids.values() if pg > 1)

    def _live_remaining() -> list[int]:
        alive: set[int] = set()
        for tpg in list(tracked_pgids):
            for p in list_pgid_pids(tpg):
                if p > 1 and p != self_pid:
                    alive.add(p)
        for p, expected_pg in list(tracked_pids.items()):
            if _is_pid_live_in_expected_pgid(p, expected_pg):
                alive.add(p)
            else:
                tracked_pids.pop(p, None)
        return sorted(alive)

    # Snapshot full descendant tree BEFORE signaling parent so start_new_session grandchildren
    # cannot escape via reparenting to PID 1.
    _discover_descendants()

    kill_deadline = time.monotonic() + max(0.0, wait_sec)
    last_kill_mono: float | None = None
    while True:
        now = time.monotonic()
        if last_kill_mono is None or (now - last_kill_mono) >= 0.25:
            _discover_descendants()
            if proc.poll() is None:
                _safe_kill_pid(int(proc.pid), signal.SIGCONT)
                _safe_kill_pid(int(proc.pid), signal.SIGKILL)
            for tpg in list(tracked_pgids):
                _safe_killpg(tpg, signal.SIGCONT)
                _safe_killpg(tpg, signal.SIGKILL)
            for pid in _live_remaining():
                _safe_kill_pid(pid, signal.SIGCONT)
                _safe_kill_pid(pid, signal.SIGKILL)
            last_kill_mono = now

        leader_done = proc.poll() is not None
        remaining_pids = _live_remaining()
        if leader_done and not remaining_pids:
            return
        if now >= kill_deadline:
            break
        time.sleep(_TEARDOWN_POLL_SEC)

    if proc.poll() is None:
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


def _reap_protected(
    proc: subprocess.Popen[bytes],
    detached_pgids: set[int] | None = None,
    detached_pids: dict[int, int] | None = None,
) -> None:
    """Hold placement and the GPU lock until the OS confirms every group is gone."""
    groups = {proc.pid, *(detached_pgids or ())}
    while True:
        try:
            groups = {pg for pg in groups if not _group_gone(pg)}
            if proc.poll() is not None and not groups:
                return
            # A bounded kill attempt may time out. Keep newly discovered
            # groups across retries, even after their parent is reaped.
            _force_kill_and_reap_pgid(
                proc, proc.pid, wait_sec=0.25, extra_pgids=groups,
                extra_pids=detached_pids, observed_groups=groups,
            )
        except Exception:
            # An inspection failure cannot authorize reusing the hardware.
            pass
        time.sleep(_TEARDOWN_POLL_SEC)


_EXITED_CLD_CODES: frozenset[int] = frozenset(
    code
    for name in ("CLD_EXITED", "CLD_KILLED", "CLD_DUMPED")
    if (code := getattr(os, name, None)) is not None
)

_DARWIN_P_PID = 1
_DARWIN_WNOHANG = 0x01
_DARWIN_WEXITED = 0x04
_DARWIN_WNOWAIT = 0x20
_DARWIN_EXITED_CLD_CODES: frozenset[int] = frozenset((1, 2, 3))


class _DarwinSigInfo(ctypes.Structure):
    """Exact ABI layout of Darwin ``siginfo_t`` (104 bytes, <sys/signal.h>)."""

    _fields_ = [
        ("si_signo", ctypes.c_int32),   # offset 0
        ("si_errno", ctypes.c_int32),   # offset 4
        ("si_code", ctypes.c_int32),    # offset 8
        ("si_pid", ctypes.c_int32),     # offset 12
        ("si_uid", ctypes.c_uint32),    # offset 16
        ("si_status", ctypes.c_int32),  # offset 20
        ("_pad", ctypes.c_uint8 * 80),  # offsets 24..103 (total 104 bytes)
    ]


_DARWIN_LIBSYSTEM_LOCK = threading.Lock()
_DARWIN_LIBSYSTEM_LOADED = False
_DARWIN_LIBSYSTEM: ctypes.CDLL | None = None


def _get_darwin_libsystem() -> ctypes.CDLL | None:
    global _DARWIN_LIBSYSTEM_LOADED, _DARWIN_LIBSYSTEM
    if sys.platform != "darwin":
        return None
    if _DARWIN_LIBSYSTEM_LOADED:
        return _DARWIN_LIBSYSTEM
    with _DARWIN_LIBSYSTEM_LOCK:
        if not _DARWIN_LIBSYSTEM_LOADED:
            try:
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                lib.waitid.argtypes = [
                    ctypes.c_int,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_int,
                ]
                lib.waitid.restype = ctypes.c_int
                _DARWIN_LIBSYSTEM = lib
            except (OSError, AttributeError):
                _DARWIN_LIBSYSTEM = None
            _DARWIN_LIBSYSTEM_LOADED = True
    return _DARWIN_LIBSYSTEM


def _peek_child_exited(proc: subprocess.Popen[bytes]) -> bool:
    """Return ``True`` if ``proc`` has exited, without reaping the zombie when possible.

    Explicitly filters ``si_code`` to ``{CLD_EXITED, CLD_KILLED, CLD_DUMPED}``
    because macOS XNU ``waitid(WEXITED | WNOHANG | WNOWAIT)`` can report
    ``CLD_STOPPED`` when a process group is paused with ``SIGSTOP``.
    """
    if proc.returncode is not None:
        return True
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT") and _EXITED_CLD_CODES:
        try:
            res = os.waitid(
                os.P_PID,
                proc.pid,
                os.WEXITED | os.WNOHANG | os.WNOWAIT,
            )
            return (
                res is not None
                and res.si_pid == proc.pid
                and res.si_code in _EXITED_CLD_CODES
            )
        except ChildProcessError:
            return proc.poll() is not None
        except OSError:
            pass
    elif sys.platform == "darwin" and proc.pid > 0:
        lib = _get_darwin_libsystem()
        if lib is not None:
            si = _DarwinSigInfo()
            rc = lib.waitid(
                _DARWIN_P_PID,
                proc.pid,
                ctypes.byref(si),
                _DARWIN_WEXITED | _DARWIN_WNOHANG | _DARWIN_WNOWAIT,
            )
            if rc == 0:
                return si.si_pid == proc.pid and si.si_code in _DARWIN_EXITED_CLD_CODES
    return proc.poll() is not None


class RunningProcessHandle:
    """Thread-safe controller for an active process-group job."""

    def __init__(
        self,
        *,
        spec: ExecutionSpec,
        plan: PlacementPlan,
        proc: subprocess.Popen[bytes],
        placement_backend: PlacementBackend,
        lock_guard: LegacyFlockGuard | None,
        log_writer: CappedLogWriter,
        caffeinate_proc: subprocess.Popen[bytes] | DarwinPowerAssertion | None,
        started_at: float,
        started_mono: float,
        effective_mem_limit_gb: float | None,
        on_output_liveness: Callable[[float, str], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        time_fn: Callable[[], float] | None = None,
        protected: bool = False,
        power_assertion: DarwinPowerAssertion | None = None,
        pause_fifo_path: str | None = None,
        pause_fifo_dir: str | None = None,
        pause_fifo_r_fd: int = -1,
        pause_fifo_w_fd: int = -1,
    ) -> None:
        self._protected = protected
        self._spec = spec
        self._plan = plan
        self._proc = proc
        self._pid = int(proc.pid)
        self._pgid = int(proc.pid)  # start_new_session=True guarantees pgid == pid
        self._placement = placement_backend
        self._lock_guard = lock_guard
        self._log_writer = log_writer
        if on_output_liveness is not None:
            self._log_writer.set_output_liveness_callback(on_output_liveness)
        if power_assertion is None and isinstance(caffeinate_proc, DarwinPowerAssertion):
            power_assertion = caffeinate_proc
        self._power_assertion = power_assertion
        self._caffeinate_proc: subprocess.Popen[bytes] | DarwinPowerAssertion | None = (
            caffeinate_proc if caffeinate_proc is not None else power_assertion
        )
        self._started_at = started_at
        self._started_mono = started_mono
        self._effective_mem_limit_gb = effective_mem_limit_gb
        self._monotonic_fn = monotonic_fn
        self._time_fn = time_fn

        self._state_lock = threading.Lock()
        self._policy_lock = threading.Lock()
        self._wake_pipe_lock = threading.Lock()
        self._pause_fifo_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._watchdog_now_event = threading.Event()
        self._done_event = threading.Event()
        self._cancel_reason: str | None = None
        self._terminating = False
        self._done = False
        self._paused = False
        self._pause_started_mono: float | None = None
        self._pause_started_at: float | None = None
        self._paused_total_sec: float = 0.0
        self._paused_gpu_uma_mib: float = 0.0
        self._paused_at_exit = False
        self._timeout_sec: float | None = (
            float(spec.timeout_sec) if spec.timeout_sec is not None else None
        )
        self._timeout_deadline: float | None = (
            started_mono + spec.timeout_sec if spec.timeout_sec is not None else None
        )
        if spec.max_paused_wall_sec is not None:
            self._max_paused_budget: float | None = float(spec.max_paused_wall_sec)
        elif spec.timeout_sec is not None and not spec.gpu_pausable:
            # Generous safety cap so SIGSTOP-paused CPU/MEM jobs never get killed
            # during normal benchmark pauses, while still preventing infinite wedging.
            self._max_paused_budget = max(3600.0, 4.0 * float(spec.timeout_sec))
        else:
            self._max_paused_budget = None
        self._stall_last_output_mono: float = started_mono
        self._stall_anchor_mono: float = started_mono
        self._tick_interval_sec: float = resolve_tick_interval_sec(spec.tick_interval_sec)
        self._tick_count = 0
        # Per-PID cumulative CPU seconds at the previous tick (baseline: job start = 0).
        self._tick_prev_mono: float = started_mono
        self._tick_prev_cpu: dict[int, float] = {}
        self._demoted = False
        self._demoted_count = 0
        self._paused_count = 0
        self._watchdog_runs = 0
        self._detached_pid_pgid: dict[int, int] = {}
        self._detached_pid_start: dict[int, int] = {}
        self._detached_pgids: set[int] = set()
        self._proc_lifetime_max_mib: dict[tuple[int, int], float] = {}
        self._max_proc_lifetime_max_mib: float = 0.0
        self._receipt: ExecutionReceipt | None = None

        self._pause_fifo_dir: str | None = pause_fifo_dir
        self._pause_fifo_path: str | None = pause_fifo_path
        self._pause_fifo_r_fd: int = int(pause_fifo_r_fd)
        self._pause_fifo_w_fd: int = int(pause_fifo_w_fd)
        self._pause_fifo_buf = bytearray()
        self._pause_armed_pid: int | None = None
        self._pause_armed_pids: list[int] = []
        self._paused_target_pid: int | None = None

        self._wake_r: int = -1
        self._wake_w: int = -1
        try:
            rfd, wfd = os.pipe()
            os.set_blocking(rfd, False)
            os.set_blocking(wfd, False)
            self._wake_r = rfd
            self._wake_w = wfd
        except OSError:
            self._wake_r = -1
            self._wake_w = -1

        self._monitor_thread = threading.Thread(
            target=self._monitor_and_teardown,
            name=f"fw-exec-{spec.job_id}",
            daemon=True,
        )
        try:
            self._monitor_thread.start()
        except BaseException:
            self._close_wake_pipe()
            raise

    @property
    def job_id(self) -> str:
        return self._spec.job_id

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def pgid(self) -> int:
        return self._pgid

    @property
    def plan(self) -> PlacementPlan:
        return self._plan

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return not self._done

    def _monotonic(self) -> float:
        return self._monotonic_fn() if self._monotonic_fn is not None else time.monotonic()

    def _now(self) -> float:
        return self._time_fn() if self._time_fn is not None else time.time()

    @property
    def is_paused(self) -> bool:
        with self._state_lock:
            return self._paused

    @property
    def paused_since(self) -> float | None:
        with self._state_lock:
            return self._pause_started_at if self._paused else None

    @property
    def paused_count(self) -> int:
        with self._state_lock:
            return self._paused_count

    @property
    def gpu_pausable(self) -> bool:
        return bool(self._spec.gpu_pausable)

    @property
    def paused_gpu_uma_mib(self) -> float:
        with self._state_lock:
            return float(self._paused_gpu_uma_mib)

    def snapshot_detached_ids(self) -> tuple[set[int], set[int]]:
        """Return a thread-safe copy of tracked detached ``(pids, pgids)`` for this handle."""
        with self._state_lock:
            if self._done:
                return set(), set()
            return set(self._detached_pid_pgid.keys()), set(self._detached_pgids)

    @property
    def power_assertion(self) -> DarwinPowerAssertion | None:
        return self._power_assertion

    @property
    def watchdog_runs(self) -> int:
        with self._state_lock:
            return int(self._watchdog_runs)

    @property
    def timeout_sec(self) -> float | None:
        with self._state_lock:
            return self._timeout_sec

    @property
    def timeout_deadline(self) -> float | None:
        with self._state_lock:
            return self._timeout_deadline

    def extend_timeout(self, new_timeout_sec: float) -> bool:
        """Monotonically extend the wall-clock timeout deadline on a running handle.

        Returns True when ``new_timeout_sec`` strictly increases the active timeout,
        or False for no-op (already done/terminating, unbounded handle, or non-increasing).
        """
        if (
            isinstance(new_timeout_sec, bool)
            or not isinstance(new_timeout_sec, (int, float))
            or not math.isfinite(float(new_timeout_sec))
            or float(new_timeout_sec) <= 0.0
        ):
            raise ValueError(f"new_timeout_sec must be finite > 0, got {new_timeout_sec!r}")
        target = float(new_timeout_sec)
        with self._state_lock:
            if self._done or self._terminating:
                return False
            if self._timeout_sec is None or self._timeout_deadline is None:
                return False
            if target <= self._timeout_sec:
                return False
            delta = target - self._timeout_sec
            self._timeout_sec = target
            self._timeout_deadline += delta
            if self._spec.max_paused_wall_sec is None and not self._spec.gpu_pausable:
                new_pause_cap = max(3600.0, 4.0 * target)
                if self._max_paused_budget is None or new_pause_cap > self._max_paused_budget:
                    self._max_paused_budget = new_pause_cap
        self._wake_monitor()
        return True

    @property
    def paused_sec(self) -> float:
        now_m = self._monotonic()
        with self._state_lock:
            total = self._paused_total_sec
            if self._paused and self._pause_started_mono is not None:
                total += max(0.0, now_m - self._pause_started_mono)
            return round(max(0.0, total), 3)

    def _wake_monitor(self) -> None:
        with self._wake_pipe_lock:
            wfd = self._wake_w
            if wfd >= 0:
                try:
                    os.write(wfd, b"\x01")
                except OSError:
                    pass

    def _drain_wake_pipe(self) -> None:
        with self._wake_pipe_lock:
            rfd = self._wake_r
            if rfd < 0:
                return
            while True:
                try:
                    chunk = os.read(rfd, 4096)
                    if not chunk:
                        break
                except InterruptedError:
                    continue
                except BlockingIOError:
                    break
                except OSError:
                    break

    def _close_wake_pipe(self) -> None:
        with self._wake_pipe_lock:
            rfd, wfd = self._wake_r, self._wake_w
            self._wake_r = -1
            self._wake_w = -1
        for fd in (rfd, wfd):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _append_pause_fifo_bytes_locked(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._pause_fifo_buf.extend(chunk)
        if len(self._pause_fifo_buf) > _MAX_PAUSE_FIFO_BUF_BYTES:
            excess = len(self._pause_fifo_buf) - _MAX_PAUSE_FIFO_BUF_BYTES
            nl_idx = self._pause_fifo_buf.find(b"\n", excess)
            if nl_idx != -1:
                del self._pause_fifo_buf[: nl_idx + 1]
            else:
                del self._pause_fifo_buf[:excess]

    def _pop_pause_fifo_event_locked(
        self,
        expected_event: str | None,
    ) -> dict[str, Any] | None:
        while b"\n" in self._pause_fifo_buf:
            idx = self._pause_fifo_buf.index(b"\n")
            raw_line = bytes(self._pause_fifo_buf[:idx])
            del self._pause_fifo_buf[: idx + 1]
            if not raw_line:
                continue
            try:
                parsed = json.loads(raw_line.decode("utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue
            ev_name = parsed.get("event")
            if ev_name == "ready":
                raw_pid = parsed.get("pid")
                if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 1:
                    if raw_pid in self._pause_armed_pids:
                        self._pause_armed_pids.remove(raw_pid)
                    self._pause_armed_pids.append(raw_pid)
                    if len(self._pause_armed_pids) > 64:
                        del self._pause_armed_pids[:-64]
                    if self._pause_armed_pid is None or raw_pid == self._pid:
                        self._pause_armed_pid = raw_pid
            if expected_event is not None and ev_name == expected_event:
                return parsed
        return None

    def _is_validated_armed_pid(self, target_pid: int | None) -> bool:
        if target_pid is None or target_pid <= 1 or target_pid == os.getpid():
            return False
        if _is_pid_live_in_expected_pgid(target_pid, self._pgid):
            return True
        try:
            os.kill(target_pid, 0)
        except OSError:
            return False
        tree_pids, _ = list_descendant_tree(self._pid, self._pgid)
        return target_pid in tree_pids

    def _select_live_armed_pid(self) -> int | None:
        with self._pause_fifo_lock:
            candidates = list(self._pause_armed_pids)
        live: list[int] = []
        for pid in candidates:
            if self._is_validated_armed_pid(pid):
                live.append(pid)
        chosen: int | None = None
        if self._pid in live:
            chosen = self._pid
        elif live:
            chosen = live[-1]
        with self._pause_fifo_lock:
            for pid in self._pause_armed_pids:
                if pid not in candidates and pid not in live:
                    live.append(pid)
            self._pause_armed_pids = live[-64:]
            self._pause_armed_pid = chosen
        return chosen

    def _drain_pause_fifo(self) -> None:
        with self._pause_fifo_lock:
            rfd = self._pause_fifo_r_fd
            if rfd >= 0:
                for _ in range(64):
                    try:
                        chunk = os.read(rfd, 4096)
                        if not chunk:
                            break
                        self._append_pause_fifo_bytes_locked(chunk)
                    except InterruptedError:
                        continue
                    except BlockingIOError:
                        break
                    except OSError:
                        break
            self._pop_pause_fifo_event_locked(None)

    def _ensure_pause_armed(self, wait_timeout_sec: float) -> int | None:
        self._drain_pause_fifo()
        chosen = self._select_live_armed_pid()
        if chosen is not None:
            return chosen
        if wait_timeout_sec <= 0.0:
            return None
        deadline = time.monotonic() + max(0.0, float(wait_timeout_sec))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            ev = self._read_pause_fifo_event("ready", remaining)
            if ev is None:
                return None
            chosen = self._select_live_armed_pid()
            if chosen is not None:
                return chosen

    def _read_pause_fifo_event(
        self,
        expected_event: str,
        timeout_sec: float,
    ) -> dict[str, Any] | None:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while True:
            # Check any already buffered complete JSON lines first under lock.
            with self._pause_fifo_lock:
                matched = self._pop_pause_fifo_event_locked(expected_event)
                rfd = self._pause_fifo_r_fd
            if matched is not None:
                return matched

            with self._state_lock:
                if self._done or self._terminating:
                    return None
            if _peek_child_exited(self._proc):
                return None

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            if rfd < 0:
                return None

            wait_slice = min(0.02, remaining)
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(rfd, selectors.EVENT_READ)
                    events = sel.select(timeout=wait_slice)
            except InterruptedError:
                continue
            except (OSError, ValueError):
                return None
            if not events:
                continue
            with self._pause_fifo_lock:
                if self._pause_fifo_r_fd != rfd or rfd < 0:
                    return None
                try:
                    chunk = os.read(rfd, 4096)
                except InterruptedError:
                    continue
                except BlockingIOError:
                    continue
                except OSError:
                    return None
                if not chunk:
                    return None
                self._append_pause_fifo_bytes_locked(chunk)

    def _close_pause_fifo(self) -> None:
        with self._pause_fifo_lock:
            rfd = self._pause_fifo_r_fd
            wfd = self._pause_fifo_w_fd
            fifo_path = self._pause_fifo_path
            fifo_dir = self._pause_fifo_dir
            self._pause_fifo_r_fd = -1
            self._pause_fifo_w_fd = -1
            self._pause_fifo_path = None
            self._pause_fifo_dir = None
            self._pause_fifo_buf.clear()
        for fd in (rfd, wfd):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if fifo_path:
            try:
                os.unlink(fifo_path)
            except OSError:
                pass
        if fifo_dir:
            try:
                os.rmdir(fifo_dir)
            except OSError:
                pass

    def trigger_watchdog_now(self) -> None:
        """Wake the monitor thread immediately to run a PGID memory watchdog sweep."""
        self._watchdog_now_event.set()
        self._wake_monitor()

    def _close_active_pause_locked(
        self,
        now_mono: float,
        *,
        mark_paused_at_exit: bool = False,
    ) -> None:
        if not self._paused:
            return
        if mark_paused_at_exit:
            self._paused_at_exit = True
        if self._pause_started_mono is not None:
            self._paused_total_sec += max(0.0, now_mono - self._pause_started_mono)
            self._pause_started_mono = None
        self._pause_started_at = None
        self._paused_gpu_uma_mib = 0.0
        self._paused = False

    @property
    def is_demoted(self) -> bool:
        with self._state_lock:
            return self._demoted

    @property
    def last_output_at(self) -> float:
        return self._log_writer.last_output_at

    @property
    def last_log_line(self) -> str | None:
        return self._log_writer.last_log_line

    def _collect_live_pgids_for_policy(self, *, allow_cached_on_error: bool = False) -> list[int]:
        """Return ``[self._pgid, *sorted(verified live detached pgids)]`` excluding init and self."""
        try:
            self_pgid = os.getpgrp()
        except OSError:
            self_pgid = 0
        try:
            detached_pids, detached_pgids = self._refresh_detached_descendants()
        except Exception:
            if not allow_cached_on_error:
                return [self._pgid]
            with self._state_lock:
                detached_pgids = set(self._detached_pgids)
            extras = sorted(
                pg for pg in detached_pgids if pg > 1 and pg != self._pgid and pg != self_pgid
            )
            return [self._pgid, *extras]

        if detached_pids:
            with self._state_lock:
                known_starts = dict(self._detached_pid_start)
            recycled_pids: list[int] = []
            new_starts: dict[int, int] = {}
            for pid, pg in detached_pids.items():
                if pg <= 1 or pg == self._pgid or pg == self_pgid:
                    continue
                try:
                    sample = read_pid_footprint_sample(pid)
                except Exception:
                    sample = None
                if sample is not None and sample[0] > 0:
                    prev_start = known_starts.get(pid, 0)
                    if prev_start > 0 and sample[0] != prev_start:
                        recycled_pids.append(pid)
                    elif prev_start == 0:
                        new_starts[pid] = sample[0]
            if recycled_pids or new_starts:
                with self._state_lock:
                    for pid, st_key in new_starts.items():
                        if pid in self._detached_pid_pgid and pid not in self._detached_pid_start:
                            self._detached_pid_start[pid] = st_key
                    for pid in recycled_pids:
                        old_pg = self._detached_pid_pgid.pop(pid, None)
                        self._detached_pid_start.pop(pid, None)
                        if old_pg is not None and (
                            old_pg == pid or old_pg not in self._detached_pid_pgid.values()
                        ):
                            self._detached_pgids.discard(old_pg)
                            detached_pgids.discard(old_pg)

        extras = sorted(
            pg for pg in detached_pgids if pg > 1 and pg != self._pgid and pg != self_pgid
        )
        return [self._pgid, *extras]

    def demote(self) -> list[int]:
        if not self._spec.demotable:
            raise RuntimeError(f"Job {self._spec.job_id!r} is not demotable")
        with self._policy_lock:
            with self._state_lock:
                if self._done or self._terminating:
                    return []
            target_pgids = self._collect_live_pgids_for_policy()
            pids: list[int] = []
            seen: set[int] = set()
            for pg in target_pgids:
                with self._state_lock:
                    if self._done or self._terminating:
                        break
                try:
                    demoted = self._placement.demote_pgid(pg)
                except OSError:
                    continue
                for pid in demoted:
                    if pid not in seen:
                        seen.add(pid)
                        pids.append(pid)
            with self._state_lock:
                if pids and not self._done and not self._terminating:
                    self._demoted = True
                    self._demoted_count += 1
            return pids

    def promote(self) -> list[int]:
        with self._policy_lock:
            with self._state_lock:
                if self._done or self._terminating:
                    return []
            target_pgids = self._collect_live_pgids_for_policy()
            pids: list[int] = []
            seen: set[int] = set()
            for pg in target_pgids:
                with self._state_lock:
                    if self._done or self._terminating:
                        break
                try:
                    promoted = self._placement.promote_pgid(pg)
                except OSError:
                    continue
                for pid in promoted:
                    if pid not in seen:
                        seen.add(pid)
                        pids.append(pid)
            with self._state_lock:
                if not self._done and (pids or self._demoted):
                    self._demoted = False
            return pids

    def pause(self, ack_timeout_sec: float = 5.0) -> bool:
        if not self._spec.pausable and not self._spec.gpu_pausable:
            raise RuntimeError(
                f"Job {self._spec.job_id!r} is not pausable "
                "(requires pausable=True for CPU jobs or gpu_pausable=True for GPU jobs)"
            )
        if self._spec.gpu_pausable:
            with self._policy_lock:
                with self._state_lock:
                    if self._done or self._terminating:
                        return False
                    if self._paused:
                        return True
                ready_wait = min(max(0.0, float(ack_timeout_sec)), 0.5)
                target_pid = self._ensure_pause_armed(ready_wait)
                if target_pid is None:
                    return False
                self._drain_pause_fifo()
                sigusr1 = getattr(signal, "SIGUSR1", None)
                sigusr2 = getattr(signal, "SIGUSR2", None)
                if sigusr1 is None:
                    return False
                with self._state_lock:
                    if self._done or self._terminating or _peek_child_exited(self._proc):
                        return False
                    if not self._is_validated_armed_pid(target_pid):
                        return False
                    sent_usr1 = _safe_kill_pid(target_pid, sigusr1)
                if not sent_usr1:
                    return False
                ack = self._read_pause_fifo_event("paused", ack_timeout_sec)
                if ack is None:
                    with self._state_lock:
                        if (
                            sigusr2 is not None
                            and not self._done
                            and not self._terminating
                            and not _peek_child_exited(self._proc)
                            and self._is_validated_armed_pid(target_pid)
                        ):
                            _safe_kill_pid(target_pid, sigusr2)
                    return False
                raw_uma = ack.get("active_after_mib", 0.0)
                try:
                    uma_mib = float(raw_uma)
                    if not math.isfinite(uma_mib) or uma_mib < 0.0:
                        uma_mib = 0.0
                except (TypeError, ValueError):
                    uma_mib = 0.0
                with self._state_lock:
                    if self._done or self._terminating:
                        return False
                    if self._lock_guard is not None:
                        self._lock_guard.release_keeping_proof()
                    cur_out_mono = self._log_writer.last_output_mono
                    if cur_out_mono > self._stall_last_output_mono:
                        self._stall_last_output_mono = cur_out_mono
                        self._stall_anchor_mono = cur_out_mono
                    self._pause_started_mono = self._monotonic()
                    self._pause_started_at = self._now()
                    self._paused_count += 1
                    self._paused_gpu_uma_mib = uma_mib
                    self._paused_target_pid = target_pid
                    self._paused = True
                self._wake_monitor()
                return True

        with self._policy_lock:
            # Pause the leader PGID first so it cannot fork additional detached descendants,
            # then iteratively discover and pause newly forked detached (start_new_session) PGIDs.
            sent = False
            aborted = False
            stopped_pgids: set[int] = {self._pgid}
            try:
                with self._state_lock:
                    if self._done or self._terminating:
                        aborted = True
                    else:
                        try:
                            sent = bool(self._placement.pause_pgid(self._pgid))
                        except OSError:
                            sent = False
                if not aborted:
                    for _pass in range(4):
                        detached_pgids = self._collect_live_pgids_for_policy()[1:]
                        new_pgids = [pg for pg in detached_pgids if pg not in stopped_pgids]
                        if not new_pgids:
                            break
                        with self._state_lock:
                            if self._done or self._terminating:
                                aborted = True
                                break
                            for pg in new_pgids:
                                stopped_pgids.add(pg)
                                try:
                                    if self._placement.pause_pgid(pg):
                                        sent = True
                                except OSError:
                                    continue
            finally:
                with self._state_lock:
                    if sent and not aborted and not self._done and not self._terminating:
                        if not self._paused:
                            cur_out_mono = self._log_writer.last_output_mono
                            if cur_out_mono > self._stall_last_output_mono:
                                self._stall_last_output_mono = cur_out_mono
                                self._stall_anchor_mono = cur_out_mono
                            self._pause_started_mono = self._monotonic()
                            self._pause_started_at = self._now()
                            self._paused_count += 1
                        self._paused = True
                    elif self._done or self._terminating:
                        aborted = True
        if aborted:
            return False
        if sent:
            self._wake_monitor()
        return sent

    def resume(self, ack_timeout_sec: float = 5.0) -> bool:
        if self._spec.gpu_pausable:
            with self._policy_lock:
                with self._state_lock:
                    if self._done or self._terminating:
                        return False
                    if not self._paused:
                        return True
                    target_pid = self._paused_target_pid
                if target_pid is None:
                    target_pid = self._select_live_armed_pid()
                if target_pid is None:
                    return False
                reacquired_lock = False
                if (
                    self._spec.legacy_lock_path
                    and self._lock_guard is not None
                    and not self._lock_guard.held
                ):
                    if not self._lock_guard.reacquire_and_rebind(self._pgid, retry_sec=0.5):
                        return False
                    reacquired_lock = True

                resumed_ok = False
                try:
                    self._drain_pause_fifo()
                    sigusr2 = getattr(signal, "SIGUSR2", None)
                    if sigusr2 is None:
                        return False
                    with self._state_lock:
                        if self._done or self._terminating or _peek_child_exited(self._proc):
                            return False
                        if not self._is_validated_armed_pid(target_pid):
                            return False
                        sent_usr2 = _safe_kill_pid(target_pid, sigusr2)
                    if not sent_usr2:
                        return False
                    self._read_pause_fifo_event(
                        "resumed", min(max(0.0, float(ack_timeout_sec)), 2.0)
                    )
                    with self._state_lock:
                        if self._done or self._terminating:
                            return False
                        now_m = self._monotonic()
                        paused_delta = (
                            max(0.0, now_m - self._pause_started_mono)
                            if self._pause_started_mono is not None
                            else 0.0
                        )
                        cur_out_mono = self._log_writer.last_output_mono
                        if cur_out_mono > self._stall_last_output_mono:
                            self._stall_last_output_mono = cur_out_mono
                            self._stall_anchor_mono = now_m
                        elif self._pause_started_mono is not None:
                            self._stall_anchor_mono += paused_delta
                        if (
                            self._timeout_deadline is not None
                            and self._pause_started_mono is not None
                        ):
                            self._timeout_deadline += paused_delta
                        self._paused_total_sec += paused_delta
                        self._pause_started_mono = None
                        self._pause_started_at = None
                        self._paused_gpu_uma_mib = 0.0
                        self._paused_target_pid = None
                        self._paused = False
                        resumed_ok = True
                    self._wake_monitor()
                    return True
                finally:
                    if reacquired_lock and not resumed_ok and self._lock_guard is not None:
                        with self._state_lock:
                            still_terminating = self._done or self._terminating
                        if still_terminating:
                            self._lock_guard.release()
                        else:
                            self._lock_guard.release_keeping_proof()

        with self._policy_lock:
            with self._state_lock:
                if self._done or self._terminating:
                    return False
            target_pgids = self._collect_live_pgids_for_policy(allow_cached_on_error=True)
            with self._state_lock:
                if self._done or self._terminating:
                    return False
                sent = False
                for pg in target_pgids:
                    try:
                        if self._placement.resume_pgid(pg):
                            sent = True
                    except OSError:
                        continue
                if self._paused:
                    now_m = self._monotonic()
                    paused_delta = (
                        max(0.0, now_m - self._pause_started_mono)
                        if self._pause_started_mono is not None
                        else 0.0
                    )
                    cur_out_mono = self._log_writer.last_output_mono
                    if cur_out_mono > self._stall_last_output_mono:
                        self._stall_last_output_mono = cur_out_mono
                        self._stall_anchor_mono = now_m
                    elif self._pause_started_mono is not None:
                        self._stall_anchor_mono += paused_delta
                    if (
                        self._timeout_deadline is not None
                        and self._pause_started_mono is not None
                    ):
                        self._timeout_deadline += paused_delta
                    if self._pause_started_mono is not None:
                        self._paused_total_sec += paused_delta
                    self._pause_started_mono = None
                    self._pause_started_at = None
                self._paused = False
        self._wake_monitor()
        return sent

    def cancel(self, reason: str = "cancelled") -> None:
        with self._state_lock:
            if self._done:
                return
            if self._cancel_reason is None:
                self._cancel_reason = str(reason) if reason else "cancelled"
        self._cancel_event.set()
        self._wake_monitor()

    def wait(self, timeout: float | None = None) -> ExecutionReceipt:
        finished = self._done_event.wait(timeout=timeout)
        if not finished:
            raise TimeoutError(f"Timed out waiting for job {self._spec.job_id!r}")
        assert self._receipt is not None
        return self._receipt

    def bind_resident_lease(self, env: dict[str, str]) -> None:
        if self._lock_guard is None or not self.is_running:
            raise RuntimeError("Resident process has no GPU reservation")
        self._lock_guard.bind_child_proof(env, self.pgid)

    def unbind_resident_lease(self) -> None:
        if self._lock_guard is not None:
            self._lock_guard.revoke_child_proof()

    def _refresh_detached_descendants_full(
        self,
        *,
        procfs_snapshot: tuple[dict[int, list[int]], dict[int, list[int]], dict[int, int]] | None = None,
    ) -> tuple[dict[int, int], set[int], list[int]]:
        """Discover any ``start_new_session=True`` descendant PIDs/PGIDs, returning raw ``tree_pids``."""
        self_pid = os.getpid()
        try:
            self_pgid = os.getpgrp()
        except OSError:
            self_pgid = 0

        if procfs_snapshot is not None and list_descendant_tree is _ORIG_LIST_DESCENDANT_TREE:
            tree_pids, tree_pgids = list_descendant_tree(
                self._pid, self._pgid, procfs_snapshot=procfs_snapshot
            )
        else:
            tree_pids, tree_pgids = list_descendant_tree(self._pid, self._pgid)
        pids_by_pgid = procfs_snapshot[1] if procfs_snapshot is not None else None
        pgid_by_pid = procfs_snapshot[2] if procfs_snapshot is not None else None
        use_snap_live = (
            pgid_by_pid is not None
            and _is_pid_live_in_expected_pgid is _ORIG_IS_PID_LIVE_IN_EXPECTED_PGID
        )
        use_snap_pgid = pids_by_pgid is not None and list_pgid_pids is _ORIG_LIST_PGID_PIDS

        with self._state_lock:
            # Prune previously tracked detached PIDs that have exited or changed PGID.
            for old_pid, old_pg in list(self._detached_pid_pgid.items()):
                if use_snap_live:
                    assert pgid_by_pid is not None
                    is_live = (
                        old_pid > 1
                        and old_pid != self_pid
                        and (
                            pgid_by_pid.get(old_pid) == old_pg
                            if old_pg > 1
                            else old_pid in pgid_by_pid
                        )
                    )
                else:
                    is_live = _is_pid_live_in_expected_pgid(old_pid, old_pg)
                if not is_live:
                    self._detached_pid_pgid.pop(old_pid, None)
                    self._detached_pid_start.pop(old_pid, None)
            # Prune detached PGIDs that have no live processes left.
            for old_pg in list(self._detached_pgids):
                if self._protected:
                    gone = _group_gone(old_pg)
                elif use_snap_pgid:
                    assert pids_by_pgid is not None
                    gone = not pids_by_pgid.get(old_pg)
                else:
                    gone = not list_pgid_pids(old_pg)
                if gone:
                    self._detached_pgids.discard(old_pg)

            for pg in tree_pgids:
                if pg > 1 and pg != self._pgid and pg != self_pgid:
                    self._detached_pgids.add(pg)
            for p in tree_pids:
                if p <= 1 or p == self_pid:
                    continue
                if pgid_by_pid is not None:
                    p_pg = pgid_by_pid.get(p, 0)
                else:
                    try:
                        p_pg = os.getpgid(p)
                    except OSError:
                        continue
                if p_pg > 1 and p_pg != self._pgid and p_pg != self_pgid:
                    self._detached_pid_pgid[p] = p_pg
                    self._detached_pgids.add(p_pg)

            return dict(self._detached_pid_pgid), set(self._detached_pgids), list(tree_pids)

    def _refresh_detached_descendants(self) -> tuple[dict[int, int], set[int]]:
        """Discover any ``start_new_session=True`` descendant PIDs/PGIDs and prune dead ones."""
        detached_pids, detached_pgids, _tree_pids = self._refresh_detached_descendants_full()
        return detached_pids, detached_pgids

    def _sample_tree_footprint_mib(
        self, *, include_leader: bool = True
    ) -> tuple[float, float, float]:
        """Sample ``(inst_sum_mib, live_lmax_sum_mib, max_proc_lmax_mib)`` across the full tree.

        Covers ``self._pgid``, recursive ``ppid`` descendants (including detached
        ``setsid`` child PGIDs), and unreaped zombie PIDs whose ``(pid, start_abstime)``
        identity still matches a tracked descendant. Per-process lifetime peaks are
        keyed by ``(pid, start_abstime)`` to avoid PID-reuse aliasing; ``live_lmax_sum``
        sums only currently-live/active tree processes so sequential exited children are
        never double-counted.
        """
        self_pid = os.getpid()
        if (
            read_pgid_footprint_mib is not _ORIG_READ_PGID_FOOTPRINT_MIB
            or read_pid_footprint_mib is not _ORIG_READ_PID_FOOTPRINT_MIB
            or read_pid_lifetime_max_footprint_mib is not _ORIG_READ_PID_LIFETIME_MAX_MIB
        ):
            pgid_pids = set(list_pgid_pids(self._pgid))
            total = read_pgid_footprint_mib(self._pgid)
            detached_pids, detached_pgids = self._refresh_detached_descendants()
            extra_pids: set[int] = set(detached_pids.keys())
            for dpg in detached_pgids:
                extra_pids.update(list_pgid_pids(dpg))
            for pid in extra_pids - pgid_pids:
                fp = read_pid_footprint_mib(pid)
                if fp is not None and fp > 0.0:
                    total += fp
            all_pids = pgid_pids | extra_pids
            if include_leader and self._pid > 1:
                all_pids.add(self._pid)
            live_lmax_sum = 0.0
            local_max = 0.0
            for pid in sorted(all_pids):
                if pid <= 1 or pid == self_pid:
                    continue
                lmax = read_pid_lifetime_max_footprint_mib(pid)
                if lmax is not None and lmax > 0.0:
                    live_lmax_sum += lmax
                    if lmax > local_max:
                        local_max = lmax
            with self._state_lock:
                if local_max > self._max_proc_lifetime_max_mib:
                    self._max_proc_lifetime_max_mib = local_max
                max_proc_out = self._max_proc_lifetime_max_mib
            return total, max(total, live_lmax_sum), max_proc_out

        with self._state_lock:
            prev_detached_pids = dict(self._detached_pid_pgid)
            prev_detached_starts = dict(self._detached_pid_start)

        if (
            sys.platform.startswith("linux")
            and list_pgid_pids is _ORIG_LIST_PGID_PIDS
            and list_descendant_tree is _ORIG_LIST_DESCENDANT_TREE
        ):
            linux_snap = _snapshot_procfs_pid_tree()
            pgid_pids = set(linux_snap[1].get(self._pgid, ()))
            detached_pids, detached_pgids, tree_pids = self._refresh_detached_descendants_full(
                procfs_snapshot=linux_snap
            )
            tree_pid_set = set(tree_pids)
            live_pids: set[int] = set(pgid_pids) | tree_pid_set | set(detached_pids.keys())
            for dpg in detached_pgids:
                live_pids.update(linux_snap[1].get(dpg, ()))
        else:
            pgid_pids = set(list_pgid_pids(self._pgid))
            detached_pids, detached_pgids, tree_pids = self._refresh_detached_descendants_full()
            tree_pid_set = set(tree_pids)
            live_pids = set(pgid_pids) | tree_pid_set | set(detached_pids.keys())
            for dpg in detached_pgids:
                live_pids.update(list_pgid_pids(dpg))
        if include_leader and self._pid > 1:
            live_pids.add(self._pid)

        prev_only_pids = {
            pid
            for pid in prev_detached_pids
            if pid not in live_pids and prev_detached_starts.get(pid, 0) > 0
        }

        probed: list[tuple[int, int, float, float]] = []
        recycled_pids: set[int] = set()
        new_detached_starts: dict[int, int] = {}

        for pid in sorted(live_pids | prev_only_pids):
            if pid <= 1 or pid == self_pid:
                continue
            sample = read_pid_footprint_sample(pid)
            if sample is None:
                continue
            start_key, cur_mib, lmax_mib = sample
            prev_start = prev_detached_starts.get(pid, 0)
            if pid in prev_only_pids:
                if prev_start <= 0 or start_key != prev_start:
                    continue
            elif (
                prev_start > 0
                and start_key > 0
                and start_key != prev_start
                and pid not in tree_pid_set
                and pid not in pgid_pids
            ):
                # PID was recycled after the tracked detached process exited (e.g. unrelated setsid()).
                recycled_pids.add(pid)
                continue

            if pid in detached_pids and start_key > 0:
                new_detached_starts[pid] = start_key
            probed.append((pid, start_key, cur_mib, lmax_mib))

        inst_sum = 0.0
        live_lmax_sum = 0.0
        active_keys: set[tuple[int, int]] = set()
        with self._state_lock:
            for pid in recycled_pids:
                old_pg = self._detached_pid_pgid.pop(pid, None)
                self._detached_pid_start.pop(pid, None)
                if old_pg is not None and (
                    old_pg == pid or old_pg not in self._detached_pid_pgid.values()
                ):
                    self._detached_pgids.discard(old_pg)
            for pid, start_key, cur_mib, lmax_mib in probed:
                key = (pid, start_key)
                eff_lmax = max(self._proc_lifetime_max_mib.get(key, 0.0), lmax_mib, cur_mib)
                self._proc_lifetime_max_mib[key] = eff_lmax
                if eff_lmax > self._max_proc_lifetime_max_mib:
                    self._max_proc_lifetime_max_mib = eff_lmax
                if pid in live_pids:
                    active_keys.add(key)
                    inst_sum += cur_mib
                    live_lmax_sum += eff_lmax
            for pid, st in new_detached_starts.items():
                if pid in self._detached_pid_pgid:
                    self._detached_pid_start[pid] = st
            if len(self._proc_lifetime_max_mib) > 4096:
                self._proc_lifetime_max_mib = {
                    k: v for k, v in self._proc_lifetime_max_mib.items() if k in active_keys
                }
            max_proc_out = self._max_proc_lifetime_max_mib

        return inst_sum, max(inst_sum, live_lmax_sum), max_proc_out

    def _read_tree_footprint_mib(self) -> float:
        """Sum instantaneous physical footprint across ``self._pgid`` plus live detached descendants."""
        inst_mib, _live_lmax_mib, _max_proc_mib = self._sample_tree_footprint_mib()
        return inst_mib

    def _sample_tick_cpu_rss(
        self, now_mono: float
    ) -> tuple[float | None, float | None, float | None]:
        """Return ``(rss_mib, fp_mib, cpu_pct)`` for the job tree since the previous tick.

        Uses native per-PID probes (``proc_pid_rusage`` / ``/proc/<pid>/stat``) and
        ``list_pgid_pids`` (``libproc.proc_listpgrppids`` / ``/proc``); no subprocesses.
        ``fp_mib`` is Darwin ``ri_phys_footprint`` from the same ``proc_pid_rusage`` call
        (``None`` on Linux or when unavailable). ``cpu_pct`` is the interval-average CPU
        across the PGID plus tracked detached descendants (100 = one fully busy core).
        """
        try:
            pids: set[int] = set(list_pgid_pids(self._pgid))
            with self._state_lock:
                pids.update(self._detached_pid_pgid.keys())
                detached_pgids = set(self._detached_pgids)
            for dpg in detached_pgids:
                pids.update(list_pgid_pids(dpg))
        except Exception:
            return None, None, None
        self_pid = os.getpid()
        cpu_now: dict[int, float] = {}
        rss_total = 0.0
        fp_total = 0.0
        has_fp = False
        for pid in pids:
            if pid <= 1 or pid == self_pid:
                continue
            try:
                sample = read_pid_tick_sample(pid)
            except Exception:
                sample = None
            if sample is None:
                continue
            cpu_now[pid] = sample[0]
            rss_total += sample[1]
            if sample[2] is not None and sample[2] > 0.0:
                fp_total += sample[2]
                has_fp = True
        prev_mono = self._tick_prev_mono
        prev_cpu = self._tick_prev_cpu
        self._tick_prev_mono = now_mono
        self._tick_prev_cpu = cpu_now
        if not cpu_now:
            return None, None, None
        cpu_pct: float | None = None
        dt = now_mono - prev_mono
        if dt > 0.0:
            delta = sum(max(0.0, cpu - prev_cpu.get(pid, 0.0)) for pid, cpu in cpu_now.items())
            cpu_pct = 100.0 * delta / dt
        return rss_total, (fp_total if has_fp else None), cpu_pct

    def _emit_liveness_tick(self, now_mono: float) -> None:
        """Append one ``[fw-tick]`` line to the job log (fs-hgmp).

        Written through ``CappedLogWriter.write_marker`` so it never advances
        ``last_output_at``, never resets the stall-timeout anchor, and never replaces
        ``last_log_line``; ``idle`` therefore stays an honest measure of child silence.
        """
        elapsed = max(0.0, now_mono - self._started_mono)
        idle = max(0.0, now_mono - self._log_writer.last_output_mono)
        parts = [TICK_LINE_PREFIX, f"elapsed={elapsed:.1f}", f"idle={idle:.1f}"]
        rss_mib, fp_mib, cpu_pct = self._sample_tick_cpu_rss(now_mono)
        if rss_mib is not None:
            parts.append(f"rss_mib={rss_mib:.0f}")
        if fp_mib is not None:
            parts.append(f"fp_mib={fp_mib:.0f}")
        if cpu_pct is not None:
            parts.append(f"cpu_pct={cpu_pct:.0f}")
        with self._state_lock:
            paused = bool(self._paused)
        if paused:
            parts.append("paused=1")
        if self._log_writer.write_marker(" ".join(parts)):
            self._tick_count += 1

    def _has_live_descendants(self) -> bool:
        if list_pgid_pids(self._pgid):
            return True
        detached_pids, detached_pgids = self._refresh_detached_descendants()
        return bool(detached_pids or detached_pgids)

    def _terminate_pgid_completely(self, grace_sec: float) -> None:
        """Send SIGCONT+SIGTERM -> grace -> SIGKILL across ``self._pgid`` AND detached descendants."""
        # Never send SIGUSR2 before SIGTERM to a GPU-paused child: waking it into
        # sitecustomize.py's finally: block would restore wired limits or touch the GPU
        # while another job holds the GPU flock. SIGTERM terminates it directly.

        # Snapshot full descendant tree BEFORE signaling parent so start_new_session grandchildren
        # cannot escape via reparenting to PID 1.
        detached_pids, detached_pgids = self._refresh_detached_descendants()
        all_pgids: set[int] = {self._pgid, *detached_pgids}

        for target_pg in list(all_pgids):
            _safe_killpg(target_pg, signal.SIGCONT)
            _safe_killpg(target_pg, signal.SIGTERM)
        for dpid in list(detached_pids):
            _safe_kill_pid(dpid, signal.SIGCONT)
            _safe_kill_pid(dpid, signal.SIGTERM)

        grace_deadline = time.monotonic() + max(0.0, grace_sec)
        while True:
            leader_done = self._proc.poll() is not None
            new_pids, new_pgids = self._refresh_detached_descendants()
            # Signal any late-forked detached processes discovered during grace period.
            for npg in new_pgids - all_pgids:
                all_pgids.add(npg)
                _safe_killpg(npg, signal.SIGCONT)
                _safe_killpg(npg, signal.SIGTERM)
            for npid, npg in new_pids.items():
                if npid not in detached_pids:
                    detached_pids[npid] = npg
                    _safe_kill_pid(npid, signal.SIGCONT)
                    _safe_kill_pid(npid, signal.SIGTERM)

            remaining_pids = list_pgid_pids(self._pgid)
            if leader_done and not remaining_pids and not new_pids and not new_pgids:
                return
            if time.monotonic() >= grace_deadline:
                break
            time.sleep(_TEARDOWN_POLL_SEC)

        final_pids, final_pgids = self._refresh_detached_descendants()
        all_pgids.update(final_pgids)
        detached_pids.update(final_pids)
        _force_kill_and_reap_pgid(
            self._proc,
            self._pgid,
            wait_sec=_SIGKILL_WAIT_SEC,
            extra_pgids=all_pgids - {self._pgid},
            extra_pids=detached_pids,
        )

    def _stop_caffeinate(self) -> None:
        assertion = self._power_assertion
        if assertion is not None:
            try:
                assertion.release()
            except Exception:
                pass
        caff = self._caffeinate_proc
        if caff is None or isinstance(caff, DarwinPowerAssertion):
            return
        try:
            if caff.poll() is None:
                caff.terminate()
                try:
                    caff.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    caff.kill()
                    try:
                        caff.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass

    def _monitor_and_teardown(self) -> None:
        mem_limit_mib = (
            self._effective_mem_limit_gb * 1024.0
            if self._effective_mem_limit_gb is not None
            else None
        )
        next_watchdog_mono = self._started_mono + min(0.05, self._spec.watchdog_interval_sec)
        # getattr: tolerate partially constructed handles (object.__new__ test stubs).
        tick_interval = float(getattr(self, "_tick_interval_sec", 0.0) or 0.0)
        next_tick_mono: float | None = (
            self._started_mono + tick_interval if tick_interval > 0.0 else None
        )

        peak_mib = 0.0
        peak_inst_mib = 0.0
        max_proc_lmax_mib = 0.0
        end_mib = 0.0
        termination_trigger: str | None = None
        failure_reason: str | None = None
        exit_code: int | None = None

        def _record_tree_sample(*, include_leader: bool = True) -> float:
            nonlocal peak_mib, peak_inst_mib, max_proc_lmax_mib
            inst_mib, live_lmax_mib, max_proc_mib = self._sample_tree_footprint_mib(
                include_leader=include_leader
            )
            if inst_mib > peak_inst_mib:
                peak_inst_mib = inst_mib
            if max_proc_mib > max_proc_lmax_mib:
                max_proc_lmax_mib = max_proc_mib
            candidate = max(inst_mib, live_lmax_mib, max_proc_mib)
            if candidate > peak_mib:
                peak_mib = candidate
            return inst_mib

        kq: Any = None
        proc_exit_pending = False
        if (
            sys.platform == "darwin"
            and hasattr(select, "kqueue")
            and hasattr(select, "KQ_FILTER_PROC")
            and hasattr(select, "KQ_NOTE_EXIT")
        ):
            try:
                kq = select.kqueue()
                changes: list[Any] = []
                with self._wake_pipe_lock:
                    wake_r_fd = self._wake_r
                if wake_r_fd >= 0:
                    changes.append(
                        select.kevent(
                            wake_r_fd,
                            filter=select.KQ_FILTER_READ,
                            flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
                        )
                    )
                proc_ev = select.kevent(
                    self._pid,
                    filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_EXIT,
                )
                try:
                    kq.control([*changes, proc_ev], 0, 0)
                except OSError as exc:
                    if exc.errno == errno.ESRCH:
                        # Child already exited before registration; cap poll slice until SZOMB
                        # and keep wake pipe registered if available.
                        proc_exit_pending = True
                        if changes:
                            try:
                                kq.control(changes, 0, 0)
                            except OSError:
                                kq.close()
                                kq = None
                        else:
                            kq.close()
                            kq = None
                    else:
                        kq.close()
                        kq = None
            except Exception:
                if kq is not None:
                    try:
                        kq.close()
                    except Exception:
                        pass
                kq = None

        try:
            # 1. Monitor loop: child exit, cancellation, wall timeout, and PGID memory watchdog.
            while True:
                if _peek_child_exited(self._proc):
                    # Capture pre-reap lifetime max across the entire tracked tree (leader zombie,
                    # PGID peers, and surviving/exiting detached descendants) before poll() reaps it.
                    end_mib = _record_tree_sample(include_leader=True)
                    with self._state_lock:
                        self._terminating = True
                    polled = self._proc.poll()
                    if polled is not None:
                        with self._state_lock:
                            self._close_active_pause_locked(
                                self._monotonic(), mark_paused_at_exit=True
                            )
                        exit_code = polled
                        break
                    with self._state_lock:
                        self._terminating = False

                if self._cancel_event.is_set():
                    with self._state_lock:
                        self._terminating = True
                        self._close_active_pause_locked(
                            self._monotonic(), mark_paused_at_exit=True
                        )
                        failure_reason = self._cancel_reason or "cancelled"
                    termination_trigger = "cancelled"
                    break

                now_mono = self._monotonic()
                pause_cap_deadline: float | None = None
                with self._state_lock:
                    timeout_deadline = self._timeout_deadline
                    is_paused_now = bool(self._paused)
                    if is_paused_now:
                        if (
                            self._max_paused_budget is not None
                            and self._pause_started_mono is not None
                        ):
                            rem_pause = max(
                                0.0, self._max_paused_budget - self._paused_total_sec
                            )
                            pause_cap_deadline = self._pause_started_mono + rem_pause
                            if now_mono >= pause_cap_deadline:
                                self._terminating = True
                                self._close_active_pause_locked(
                                    now_mono, mark_paused_at_exit=True
                                )
                                termination_trigger = "timed_out"
                                failure_reason = "timed_out"
                    elif timeout_deadline is not None and now_mono >= timeout_deadline:
                        self._terminating = True
                        self._close_active_pause_locked(now_mono, mark_paused_at_exit=True)
                        termination_trigger = "timed_out"
                        failure_reason = "timed_out"
                if termination_trigger == "timed_out":
                    break

                stall_deadline: float | None = None
                if self._spec.stall_timeout_sec is not None:
                    with self._state_lock:
                        if not self._paused:
                            cur_out_mono = self._log_writer.last_output_mono
                            if cur_out_mono > self._stall_last_output_mono:
                                self._stall_last_output_mono = cur_out_mono
                                self._stall_anchor_mono = cur_out_mono
                            stall_deadline = (
                                self._stall_anchor_mono + self._spec.stall_timeout_sec
                            )
                            if now_mono >= stall_deadline:
                                self._terminating = True
                                termination_trigger = "stall_timeout"
                                failure_reason = "stall_timeout"
                    if termination_trigger == "stall_timeout":
                        break

                force_watchdog = self._watchdog_now_event.is_set()
                if force_watchdog:
                    self._watchdog_now_event.clear()
                if force_watchdog or now_mono >= next_watchdog_mono:
                    fp_mib = _record_tree_sample(include_leader=True)
                    with self._state_lock:
                        self._watchdog_runs += 1
                    end_mib = fp_mib
                    next_watchdog_mono = now_mono + self._spec.watchdog_interval_sec
                    if mem_limit_mib is not None and fp_mib > mem_limit_mib:
                        with self._state_lock:
                            self._terminating = True
                            self._close_active_pause_locked(now_mono, mark_paused_at_exit=True)
                        termination_trigger = "mem_limit_exceeded"
                        failure_reason = "mem_limit_exceeded"
                        break

                if next_tick_mono is not None and now_mono >= next_tick_mono:
                    try:
                        self._emit_liveness_tick(now_mono)
                    except Exception:
                        pass
                    next_tick_mono += tick_interval
                    if next_tick_mono <= now_mono:
                        # Monitor overslept (host sleep / heavy load): skip missed ticks, no catch-up burst.
                        next_tick_mono = now_mono + tick_interval

                if self._cancel_event.is_set() or self._watchdog_now_event.is_set():
                    continue

                now_after = self._monotonic()
                if kq is not None and self._monotonic_fn is None:
                    sleep_s = max(0.0, next_watchdog_mono - now_after)
                else:
                    sleep_s = min(_POLL_SLICE_SEC, max(0.005, next_watchdog_mono - now_after))
                if next_tick_mono is not None:
                    sleep_s = min(sleep_s, max(0.0, next_tick_mono - now_after))
                if proc_exit_pending:
                    sleep_s = min(sleep_s, _TEARDOWN_POLL_SEC)
                if is_paused_now:
                    if pause_cap_deadline is not None:
                        sleep_s = min(sleep_s, max(0.0, pause_cap_deadline - now_after))
                elif timeout_deadline is not None:
                    sleep_s = min(sleep_s, max(0.0, timeout_deadline - now_after))
                if stall_deadline is not None:
                    sleep_s = min(sleep_s, max(0.0, stall_deadline - now_after))
                if sleep_s <= 0.0:
                    continue

                if kq is not None:
                    try:
                        events = kq.control(None, 4, sleep_s)
                    except InterruptedError:
                        events = []
                    except OSError:
                        try:
                            kq.close()
                        except Exception:
                            pass
                        kq = None
                        events = []
                    for ev in events:
                        if ev.filter == select.KQ_FILTER_READ:
                            self._drain_wake_pipe()
                        elif ev.filter == select.KQ_FILTER_PROC:
                            proc_exit_pending = True
                else:
                    with self._wake_pipe_lock:
                        w_rfd = self._wake_r
                    if w_rfd >= 0:
                        try:
                            with selectors.DefaultSelector() as sel:
                                sel.register(w_rfd, selectors.EVENT_READ)
                                ready = sel.select(timeout=sleep_s)
                            if ready:
                                self._drain_wake_pipe()
                        except InterruptedError:
                            pass
                        except (OSError, ValueError):
                            self._cancel_event.wait(timeout=sleep_s)
                    else:
                        self._cancel_event.wait(timeout=sleep_s)

            # Lock out concurrent pause/resume/demote/promote before teardown or lock release.
            with self._state_lock:
                self._terminating = True

            # 2. Teardown: kill full PGID and detached descendants before releasing locks.
            if termination_trigger is not None:
                fp_before_kill = _record_tree_sample(include_leader=True)
                if fp_before_kill > 0.0:
                    end_mib = fp_before_kill
                if not self._protected:
                    self._terminate_pgid_completely(self._spec.kill_grace_sec)
                    exit_code = self._proc.poll()
            else:
                # Leader exited on its own. Detect direct-child OS jetsam kill (-m -P kill) if applicable.
                if (
                    exit_code == -signal.SIGKILL
                    and mem_limit_mib is not None
                    and peak_mib >= mem_limit_mib * 0.95
                ):
                    termination_trigger = "mem_limit_exceeded"
                    failure_reason = "mem_limit_exceeded"

                # Guarantee zero orphan grandchildren survive leader exit before lock release (K1 / fs-917e).
                if not self._protected and self._has_live_descendants():
                    _record_tree_sample(include_leader=False)
                    orphan_grace = (
                        self._spec.kill_grace_sec
                        if termination_trigger == "mem_limit_exceeded"
                        else min(self._spec.kill_grace_sec, 2.0)
                    )
                    self._terminate_pgid_completely(orphan_grace)
                    if exit_code is None:
                        exit_code = self._proc.poll()
        except Exception as exc:
            if failure_reason is None:
                failure_reason = f"monitor_error: {type(exc).__name__}: {exc}"
        finally:
            # 3. Guarantee PGID & detached descendants are dead/reaped even on unexpected exception,
            # then stop caffeinate, flush log reader, release placement & legacy lock LAST.
            with self._state_lock:
                self._terminating = True
            if self._protected:
                _reap_protected(self._proc, self._detached_pgids, self._detached_pid_pgid)
                exit_code = self._proc.poll()
            elif self._proc.poll() is None or self._has_live_descendants():
                try:
                    self._terminate_pgid_completely(0.0)
                except Exception:
                    pass
                if exit_code is None:
                    exit_code = self._proc.poll()
            self._stop_caffeinate()
            if kq is not None:
                try:
                    kq.close()
                except Exception:
                    pass
                kq = None
            self._close_wake_pipe()
            self._close_pause_fifo()
            before_flush = getattr(self._spec, "on_before_log_flush", None)
            if callable(before_flush):
                try:
                    before_flush()
                except Exception:
                    pass
            self._log_writer.join(timeout=5.0)
            try:
                self._placement.release_plan(self._plan)
            except Exception:
                pass
            if self._lock_guard is not None:
                if self._spec.gpu_pausable:
                    with self._policy_lock:
                        self._lock_guard.release()
                else:
                    self._lock_guard.release()

            finished_at = self._now()
            finish_mono = self._monotonic()
            duration_s = max(0.0, finish_mono - self._started_mono)

            if termination_trigger == "cancelled":
                state = "cancelled"
                final_reason = failure_reason or "cancelled"
            elif termination_trigger == "timed_out":
                state = "timed_out"
                final_reason = "timed_out"
            elif termination_trigger == "stall_timeout":
                state = "timed_out"
                final_reason = "stall_timeout"
            elif termination_trigger == "mem_limit_exceeded":
                state = "mem_limit_exceeded"
                final_reason = "mem_limit_exceeded"
            elif exit_code == 0 and failure_reason is None:
                state = "succeeded"
                final_reason = None
            else:
                state = "failed"
                if failure_reason is not None:
                    final_reason = failure_reason
                elif exit_code is not None and exit_code < 0:
                    final_reason = f"signal_{-exit_code}"
                elif exit_code is not None:
                    final_reason = f"exit_code_{exit_code}"
                else:
                    final_reason = "unknown_failure"

            with self._state_lock:
                self._close_active_pause_locked(finish_mono, mark_paused_at_exit=True)
                self._demoted = False
                demoted_count = self._demoted_count
                paused_count = self._paused_count
                paused_s = round(min(duration_s, max(0.0, self._paused_total_sec)), 3)
                exec_duration_s = round(max(0.0, duration_s - paused_s), 3)
                paused_at_exit = bool(self._paused_at_exit)
                self._receipt = ExecutionReceipt(
                    schema_version=RECEIPT_SCHEMA_VERSION,
                    job_id=self._spec.job_id,
                    state=state,
                    exit_code=exit_code,
                    failure_reason=final_reason,
                    started_at=self._started_at,
                    finished_at=finished_at,
                    duration_s=duration_s,
                    peak_pgrp_footprint_mib=round(peak_mib, 3),
                    end_pgrp_footprint_mib=round(end_mib, 3),
                    peak_inst_pgrp_footprint_mib=round(peak_inst_mib, 3),
                    max_proc_lifetime_max_footprint_mib=round(max_proc_lmax_mib, 3),
                    placement_tier=self._plan.effective_tier,
                    placement_warnings=list(self._plan.warnings),
                    legacy_lock_path=(
                        self._lock_guard.lock_path
                        if self._lock_guard is not None
                        else (
                            canonical_lock_path(self._spec.legacy_lock_path)
                            if self._spec.legacy_lock_path
                            else None
                        )
                    ),
                    log_bytes_written=self._log_writer.bytes_written,
                    log_truncated=self._log_writer.truncated,
                    demoted_count=demoted_count,
                    paused_count=paused_count,
                    paused_s=paused_s,
                    exec_duration_s=exec_duration_s,
                    paused_at_exit=paused_at_exit,
                    last_output_at=self._log_writer.last_output_at,
                    last_log_line=self._log_writer.last_log_line,
                )
                self._done = True
            self._done_event.set()


class JobExecutor:
    """Process-group job executor coordinating placement, legacy locks, and lifecycle."""

    def __init__(
        self,
        placement_backend: PlacementBackend | None = None,
        *,
        default_launch_timeout_sec: float | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self._placement: PlacementBackend = (
            placement_backend if placement_backend is not None else create_placement_backend()
        )
        if default_launch_timeout_sec is not None:
            if (
                isinstance(default_launch_timeout_sec, bool)
                or not isinstance(default_launch_timeout_sec, (int, float))
                or not math.isfinite(default_launch_timeout_sec)
                or default_launch_timeout_sec <= 0.0
            ):
                raise ValueError(
                    "default_launch_timeout_sec must be finite > 0, "
                    f"got {default_launch_timeout_sec!r}"
                )
            self._default_launch_timeout_sec: float | None = float(default_launch_timeout_sec)
        else:
            self._default_launch_timeout_sec = None
        self._monotonic_fn = monotonic_fn
        self._time_fn = time_fn
        self._launching_lock = threading.Lock()
        self._launching_pids: set[int] = set()

    @property
    def placement_backend(self) -> PlacementBackend:
        return self._placement

    def snapshot_launching_ids(self) -> tuple[set[int], set[int]]:
        """Return a thread-safe snapshot of ``(pids, pgids)`` currently in pre-handle launch."""
        with self._launching_lock:
            pids = set(self._launching_pids)
        return pids, set(pids)

    def launch(
        self,
        spec: ExecutionSpec,
        *,
        control_fd: int | None = None,
        lease_fd: int | None = None,
        on_output_liveness: Callable[[float, str], None] | None = None,
    ) -> RunningProcessHandle:
        """Acquire optional legacy flock, plan placement, and start the job subprocess."""
        if not spec.log_path:
            raise ValueError("ExecutionSpec.log_path must be a non-empty file path")

        effective_liveness_cb = (
            on_output_liveness if on_output_liveness is not None else spec.on_output_liveness
        )
        effective_mem_limit_gb = spec.effective_mem_limit_gb()
        placement_req = spec.placement
        if effective_mem_limit_gb is not None and placement_req.mem_limit_gb != effective_mem_limit_gb:
            placement_req = replace(placement_req, mem_limit_gb=effective_mem_limit_gb)

        # 1. Acquire legacy flock FIRST (non-blocking). Raises LegacyLockBusyError immediately if busy.
        lock_guard: LegacyFlockGuard | None = None
        if spec.legacy_lock_path:
            lock_guard = LegacyFlockGuard(spec.legacy_lock_path)
            lock_guard.acquire_nonblocking(retry_sec=spec.legacy_lock_retry_sec)

        plan: PlacementPlan | None = None
        proc: subprocess.Popen[bytes] | None = None
        launched_pid: int | None = None
        log_file: BinaryIO | None = None
        log_writer: CappedLogWriter | None = None
        log_started = False
        caffeinate_proc: subprocess.Popen[bytes] | None = None
        power_assertion: DarwinPowerAssertion | None = None
        pause_fifo_dir: str | None = None
        pause_fifo_path: str | None = None
        pause_fifo_r_fd: int = -1
        pause_fifo_w_fd: int = -1
        try:
            # 2. Plan OS placement (core tier / Linux disjoint core set / thread env vars).
            plan = self._placement.plan(placement_req)

            caps = getattr(self._placement, "caps", None)
            base_env_for_child: Mapping[str, str] | None = os.environ if spec.inherit_env else None
            resolved_cmd = list(spec.cmd)
            resolved_spec_env = dict(spec.env)
            if spec.sync_mode == "bundle" and spec.python_mode != "none" and spec.cwd:
                from fast_worker.sync import resolve_bundle_execution

                bundle_warnings: list[str] = []
                resolved_cmd, resolved_spec_env = resolve_bundle_execution(
                    resolved_cmd,
                    resolved_spec_env,
                    workdir=spec.cwd,
                    sync_mode=spec.sync_mode,
                    python_mode=spec.python_mode,
                    base_repo_dir=spec.base_repo_dir,
                    base_env=base_env_for_child,
                    warnings_out=bundle_warnings,
                )
                if bundle_warnings:
                    plan.warnings.extend(bundle_warnings)

            child_env = build_child_env(
                placement_req,
                base_env=base_env_for_child,
                plan_env=plan.env_overrides,
                spec_env=resolved_spec_env,
                lock_env=(lock_guard.child_env_vars() if lock_guard is not None else None),
                system=(getattr(caps, "system", None) if caps is not None else None),
                host_ram_gb=(getattr(caps, "mem_gb", None) if caps is not None else None),
                timeout_sec=spec.timeout_sec,
                clear_m4_lock_env_key=(M4_LOCK_HELD_ENV if lock_guard is not None else None),
            )

            # The local agent alone can provide this private socket.
            child_env.pop("FAST_WORKER_LEASE_FD", None)
            if lease_fd is not None:
                child_env["FAST_WORKER_LEASE_FD"] = str(lease_fd)
            child_env.pop("FAST_WORKER_RESIDENT_FD", None)
            if control_fd is not None:
                child_env["FAST_WORKER_RESIDENT_FD"] = str(control_fd)
            child_env.pop(GPU_PROOF_ENV, None)
            if lock_guard is not None:
                lock_guard.prepare_child_proof(child_env, spec.job_id)

            # Cooperative MLX GPU pause FIFO & sitecustomize hook injection.
            if spec.gpu_pausable:
                from fast_worker._mlx_pause_hook import get_mlx_pause_hook_dir

                raw_tmp = os.environ.get("TMPDIR") or (
                    "/private/tmp" if sys.platform == "darwin" else tempfile.gettempdir()
                )
                fifo_parent = raw_tmp if os.path.isdir(raw_tmp) else tempfile.gettempdir()
                safe_jid = _SAFE_FIFO_SLUG_RE.sub("_", spec.job_id).strip("_")[:48] or "job"
                pause_fifo_dir = tempfile.mkdtemp(
                    prefix=f"fw_gpupause_{safe_jid}_",
                    dir=fifo_parent,
                )
                os.chmod(pause_fifo_dir, 0o700)
                pause_fifo_path = os.path.join(pause_fifo_dir, "ctrl.fifo")
                os.mkfifo(pause_fifo_path, 0o600)
                cloexec = getattr(os, "O_CLOEXEC", 0)
                # Open read end BEFORE spawn so child's O_WRONLY|O_NONBLOCK open always succeeds;
                # keep a parent-side non-blocking write FD open (O_CLOEXEC) so repeated child
                # open/write/close cycles never trigger sticky EOF on the reader FD.
                pause_fifo_r_fd = os.open(pause_fifo_path, os.O_RDONLY | os.O_NONBLOCK | cloexec)
                pause_fifo_w_fd = os.open(pause_fifo_path, os.O_WRONLY | os.O_NONBLOCK | cloexec)

                hook_dir = str(get_mlx_pause_hook_dir())
                hook_dir_real = os.path.realpath(hook_dir)
                child_env["FAST_WORKER_MLX_PAUSE"] = "1"
                child_env["FAST_WORKER_PAUSE_FIFO"] = pause_fifo_path
                existing_pp = child_env.get("PYTHONPATH", "")
                if existing_pp:
                    pp_parts = [
                        p
                        for p in existing_pp.split(os.pathsep)
                        if p and p != hook_dir and os.path.realpath(p) != hook_dir_real
                    ]
                    child_env["PYTHONPATH"] = os.pathsep.join([hook_dir, *pp_parts])
                else:
                    child_env["PYTHONPATH"] = hook_dir
            else:
                if "FAST_WORKER_MLX_PAUSE" not in resolved_spec_env:
                    child_env.pop("FAST_WORKER_MLX_PAUSE", None)
                if "FAST_WORKER_PAUSE_FIFO" not in resolved_spec_env:
                    child_env.pop("FAST_WORKER_PAUSE_FIFO", None)
            if spec.timeout_sec is None and TIMEOUT_SEC_ENV not in resolved_spec_env:
                child_env.pop(TIMEOUT_SEC_ENV, None)
            if not spec.pausable and "FAST_WORKER_PAUSABLE" not in resolved_spec_env:
                child_env.pop("FAST_WORKER_PAUSABLE", None)
            if not spec.demotable and "FAST_WORKER_DEMOTABLE" not in resolved_spec_env:
                child_env.pop("FAST_WORKER_DEMOTABLE", None)
            # fs-hgmp: block-buffered child Python stdout hides progress from the log until
            # exit. Force unbuffered output unless the job itself chose a value (any value,
            # including "0" or empty, is preserved verbatim).
            if PYTHONUNBUFFERED_ENV not in resolved_spec_env:
                child_env[PYTHONUNBUFFERED_ENV] = "1"

            full_cmd = [*plan.argv_prefix, *resolved_cmd]
            keep_fds = tuple(fd for fd in (control_fd, lease_fd) if fd is not None)
            effective_io_class = getattr(plan, "io_class", None) or placement_req.io_class
            bootstrap_kwargs: dict[str, Any] = {
                "cwd": spec.cwd,
                "affinity": plan.preexec_affinity,
                "nice": plan.preexec_nice,
                "keep_fds": keep_fds,
            }
            if effective_io_class == "idle" and sys.platform == "darwin":
                bootstrap_kwargs["io_class"] = "idle"
            bootstrap_argv = _build_bootstrap_argv(full_cmd, **bootstrap_kwargs)
            effective_launch_timeout = (
                self._default_launch_timeout_sec
                if self._default_launch_timeout_sec is not None
                and spec.launch_timeout_sec == DEFAULT_LAUNCH_TIMEOUT_SEC
                else spec.launch_timeout_sec
            )
            if spec.timeout_sec is not None and effective_launch_timeout == DEFAULT_LAUNCH_TIMEOUT_SEC:
                effective_launch_timeout = min(effective_launch_timeout, max(spec.timeout_sec, 1.0))

            # Open/validate log file BEFORE spawning so bad log_path never spawns an orphan child.
            log_file_path = Path(spec.log_path)
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(log_file_path, "wb")
            log_writer = CappedLogWriter(
                log_file_path,
                max_log_bytes=spec.max_log_bytes,
                file_obj=log_file,
                on_output_liveness=effective_liveness_cb,
                monotonic_fn=self._monotonic_fn,
                time_fn=self._time_fn,
            )

            started_at = self._time_fn() if self._time_fn is not None else time.time()
            started_mono = self._monotonic_fn() if self._monotonic_fn is not None else time.monotonic()
            log_writer.set_start_timestamps(started_at, started_mono)
            # Launch via lock-free posix_spawn (when keep_fds is empty: preexec_fn=None, cwd=None,
            # start_new_session=False, close_fds=False) or pure-C fork_exec (with pass_fds=keep_fds,
            # still zero preexec_fn) into our single-threaded bootstrap helper, which runs setsid(),
            # chdir(), sched_setaffinity(), setpriority(), FD cleanup, and os.execvp() with a bounded
            # O_CLOEXEC sync pipe on stderr (fs-badk).
            popen_kwargs: dict[str, Any] = {
                "env": child_env,
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "close_fds": bool(keep_fds),
            }
            if keep_fds:
                popen_kwargs["pass_fds"] = keep_fds
            proc = subprocess.Popen(bootstrap_argv, **popen_kwargs)
            pid_val = int(proc.pid)
            if pid_val > 1:
                with self._launching_lock:
                    self._launching_pids.add(pid_val)
                launched_pid = pid_val
            if lock_guard is not None:
                lock_guard.bind_child_proof(child_env, proc.pid)
            _wait_for_launch_ready(
                proc,
                timeout_sec=effective_launch_timeout,
                cancel_event=spec.launch_cancel_event,
                job_id=spec.job_id,
                monotonic_fn=self._monotonic_fn,
            )
            log_writer.start(proc.stdout)
            log_started = True

            want_prevent_sleep = (
                sys.platform == "darwin"
                and not isinstance(self._placement, NoopPlacement)
                and (plan.prevent_sleep or spec.placement.prevent_sleep)
            )
            if want_prevent_sleep:
                if os.environ.get("FAST_WORKER_USE_CAFFEINATE") != "1":
                    cand_assertion = DarwinPowerAssertion()
                    if cand_assertion.acquire(f"fast-worker:{spec.job_id}"):
                        power_assertion = cand_assertion
                if power_assertion is None:
                    caff_bin = shutil.which("caffeinate")
                    if caff_bin:
                        try:
                            caffeinate_proc = subprocess.Popen(
                                [caff_bin, "-i", "-w", str(proc.pid)],
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                close_fds=True,
                            )
                        except OSError:
                            caffeinate_proc = None

            return RunningProcessHandle(
                spec=spec,
                plan=plan,
                proc=proc,
                placement_backend=self._placement,
                lock_guard=lock_guard,
                protected=lease_fd is not None,
                log_writer=log_writer,
                caffeinate_proc=caffeinate_proc,
                power_assertion=power_assertion,
                pause_fifo_path=pause_fifo_path,
                pause_fifo_dir=pause_fifo_dir,
                pause_fifo_r_fd=pause_fifo_r_fd,
                pause_fifo_w_fd=pause_fifo_w_fd,
                started_at=started_at,
                started_mono=started_mono,
                effective_mem_limit_gb=effective_mem_limit_gb,
                monotonic_fn=self._monotonic_fn,
                time_fn=self._time_fn,
            )
        except BaseException:
            if proc is not None and proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
            if proc is not None and lease_fd is not None:
                _reap_protected(proc)
            elif proc is not None:
                try:
                    _force_kill_and_reap_pgid(proc, int(proc.pid), wait_sec=_SIGKILL_WAIT_SEC)
                except Exception:
                    pass
            if power_assertion is not None:
                try:
                    power_assertion.release()
                except Exception:
                    pass
            if caffeinate_proc is not None:
                try:
                    caffeinate_proc.kill()
                    caffeinate_proc.wait(timeout=1.0)
                except Exception:
                    pass
            for _fd in (pause_fifo_r_fd, pause_fifo_w_fd):
                if _fd >= 0:
                    try:
                        os.close(_fd)
                    except OSError:
                        pass
            if pause_fifo_path:
                try:
                    os.unlink(pause_fifo_path)
                except OSError:
                    pass
            if pause_fifo_dir:
                try:
                    os.rmdir(pause_fifo_dir)
                except OSError:
                    pass
            if log_started and log_writer is not None:
                try:
                    log_writer.join(timeout=5.0)
                except Exception:
                    pass
            else:
                if proc is not None and proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if log_writer is not None:
                    try:
                        log_writer.close()
                    except Exception:
                        pass
                elif log_file is not None:
                    try:
                        log_file.close()
                    except Exception:
                        pass
            if plan is not None:
                try:
                    self._placement.release_plan(plan)
                except Exception:
                    pass
            if lock_guard is not None:
                try:
                    lock_guard.release()
                except Exception:
                    pass
            raise
        finally:
            if launched_pid is not None:
                with self._launching_lock:
                    self._launching_pids.discard(launched_pid)

    def run(
        self,
        spec: ExecutionSpec,
        *,
        on_output_liveness: Callable[[float, str], None] | None = None,
    ) -> ExecutionReceipt:
        """Launch ``spec`` and wait synchronously for its finalized ``ExecutionReceipt``."""
        handle = self.launch(spec, on_output_liveness=on_output_liveness)
        return handle.wait()


def launch_job(
    spec: ExecutionSpec,
    *,
    placement_backend: PlacementBackend | None = None,
    on_output_liveness: Callable[[float, str], None] | None = None,
) -> RunningProcessHandle:
    """Convenience wrapper launching a job via a ``JobExecutor``."""
    return JobExecutor(placement_backend=placement_backend).launch(
        spec,
        on_output_liveness=on_output_liveness,
    )


def execute_job(
    spec: ExecutionSpec,
    *,
    placement_backend: PlacementBackend | None = None,
    on_output_liveness: Callable[[float, str], None] | None = None,
) -> ExecutionReceipt:
    """Convenience wrapper running a job synchronously and returning its ``ExecutionReceipt``."""
    return JobExecutor(placement_backend=placement_backend).run(
        spec,
        on_output_liveness=on_output_liveness,
    )


__all__ = [
    "CappedLogWriter",
    "DEFAULT_LIVENESS_THROTTLE_SEC",
    "DEFAULT_MAX_LOG_BYTES",
    "DEFAULT_MAX_MARKER_BYTES",
    "DEFAULT_TICK_INTERVAL_SEC",
    "DEFAULT_WATCHDOG_INTERVAL_SEC",
    "DarwinPowerAssertion",
    "ExecutionReceipt",
    "ExecutionSpec",
    "JobExecutor",
    "RECEIPT_LINE_PREFIX",
    "RECEIPT_SCHEMA_VERSION",
    "RunningProcessHandle",
    "TICK_INTERVAL_ENV",
    "TICK_LINE_PREFIX",
    "VALID_RECEIPT_STATES",
    "classify_termination_trigger",
    "execute_job",
    "format_terminal_receipt_line",
    "kIOPMAssertionLevelOn",
    "kIOPMAssertionTypePreventUserIdleSystemSleep",
    "launch_job",
    "read_pgid_footprint_mib",
    "resolve_tick_interval_sec",
]
