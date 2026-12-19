"""Thread-safe SQLite WAL state store for fast-worker coordinator.

Uses per-thread sqlite3 connections (isolation_level=None) for lock-free concurrent
WAL reads and a single RLock serializing all BEGIN IMMEDIATE write transactions with
bounded transient SQLITE_BUSY retry.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import sqlite3
import threading
import time
from typing import Any
import uuid
import weakref

from .models import (
    ACTIVE_JOB_STATES,
    CPU_WORKLOAD_CLASSES,
    FAILED_JOB_STATES,
    GPU_WORKLOAD_CLASSES,
    TERMINAL_JOB_STATES,
    VALID_NODE_STATUSES,
    BurdenState,
    CoreTier,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    OwnerConfig,
    QueueConfig,
    QuiesceMode,
    WorkloadClass,
    effective_wall_timeout_sec,
    evaluate_midrun_contention,
    sanitize_log_line,
    sanitize_owner,
)
from .protocol import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    ClusterStatus,
    ConflictError,
    FencingAbortError,
    NotFoundError,
    ValidationError,
    owner_prefix_upper_bound,
    validate_owner_prefix,
)
from .scheduler import (
    STRICT_MAX_AGX_UTIL_PCT,
    BoPFAgedSJFPolicy,
    SchedulingPolicy,
    estimate_queue_etas,
)

_TUNABLE_JOB_FIELDS: frozenset[str] = frozenset(
    {
        "priority",
        "est_sec",
        "max_wait_sec",
        "max_strict_wait_sec",
        "max_jumps",
        "queue",
        "quiesce",
        "core_tier",
        "require",
        "prefer",
        "timeout_sec",
        "rerun_on_contention",
    }
)

_UPDATABLE_NODE_FIELDS: frozenset[str] = frozenset(
    {
        "drain",
        "max_uma_fraction",
        "swap_delta_halt_mib",
        "min_free_swap_mb",
        "thermal_backpressure_level",
        "cltm_clamp_threshold",
        "window_server_block_cpu_pct",
        "browser_block_cpu_pct",
        "ide_helper_block_cpu_pct",
        "max_strict_wait_sec",
        "max_headroom_agx_wait_sec",
        "strict_reserve_max_idle_sec",
        "strict_reserve_yield_sec",
        "strict_reserve_yield_max_est_sec",
        "external_lock_warn_sec",
        "legacy_gpu_lock_path",
        "evict_server_urls",
        "max_log_mib",
        "tags",
        "status",
    }
)

_UPDATABLE_QUEUE_FIELDS: frozenset[str] = frozenset(
    {
        "paused",
        "max_concurrent",
        "aging_half_life_sec",
        "bopf_max_jumps",
        "default_quiesce",
        "default_core_tier",
        "coexec_cpu_during_gpu_decode",
        "coexec_cpu_during_gpu_prefill",
        "coexec_ane_light_during_gpu",
        "default_rerun_on_contention",
        "preempt_priority_margin",
    }
)

_UPDATABLE_OWNER_FIELDS: frozenset[str] = frozenset(
    {
        "priority_offset",
        "weight",
    }
)

_RETRIABLE_COMPLETE_STATES: frozenset[JobState] = frozenset(
    {
        JobState.FAILED,
        JobState.TIMED_OUT,
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'online',
    caps_json TEXT NOT NULL,
    telemetry_json TEXT NOT NULL,
    config_json TEXT NOT NULL,
    registered_at REAL NOT NULL,
    last_heartbeat_at REAL NOT NULL,
    reserved_strict_job_id TEXT,
    reserved_strict_since REAL,
    strict_yield_until REAL,
    strict_yield_job_id TEXT,
    strict_settling_since REAL,
    strict_settling_job_id TEXT
);

CREATE TABLE IF NOT EXISTS queues (
    name TEXT PRIMARY KEY,
    paused INTEGER NOT NULL DEFAULT 0,
    max_concurrent INTEGER NOT NULL DEFAULT 1,
    aging_half_life_sec REAL NOT NULL DEFAULT 600.0,
    bopf_max_jumps INTEGER NOT NULL DEFAULT 4,
    default_quiesce TEXT NOT NULL DEFAULT 'none',
    default_core_tier TEXT NOT NULL DEFAULT 'auto',
    coexec_cpu_during_gpu_decode INTEGER NOT NULL DEFAULT 0,
    coexec_cpu_during_gpu_prefill INTEGER NOT NULL DEFAULT 2,
    coexec_ane_light_during_gpu INTEGER NOT NULL DEFAULT 1,
    default_rerun_on_contention INTEGER NOT NULL DEFAULT 0,
    preempt_priority_margin INTEGER NOT NULL DEFAULT 5,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS owners (
    owner TEXT PRIMARY KEY,
    priority_offset INTEGER NOT NULL DEFAULT 0,
    weight REAL NOT NULL DEFAULT 1.0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    queue TEXT NOT NULL,
    state TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    est_sec REAL NOT NULL DEFAULT 120.0,
    max_wait_sec REAL NOT NULL DEFAULT 1800.0,
    max_jumps INTEGER NOT NULL DEFAULT 4,
    workload_class TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    enqueued_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    not_before REAL,
    node_id TEXT,
    fencing_token INTEGER NOT NULL DEFAULT 0,
    lease_expires_at REAL,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    jumps_suffered INTEGER NOT NULL DEFAULT 0,
    exit_code INTEGER,
    failure_reason TEXT,
    receipt_json TEXT,
    artifact_ids_json TEXT NOT NULL DEFAULT '[]',
    dedupe_key TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    last_output_at REAL,
    last_log_line TEXT,
    phase TEXT,
    paused_since REAL,
    paused_sec REAL NOT NULL DEFAULT 0.0,
    paused_count INTEGER NOT NULL DEFAULT 0,
    last_probe_at REAL,
    contended_midrun INTEGER NOT NULL DEFAULT 0,
    prior_receipts_json TEXT NOT NULL DEFAULT '[]',
    owner TEXT NOT NULL DEFAULT '',
    preemptible INTEGER NOT NULL DEFAULT 0,
    preempt_requested INTEGER NOT NULL DEFAULT 0,
    preempted_by TEXT,
    pause_requested INTEGER NOT NULL DEFAULT 0,
    paused INTEGER NOT NULL DEFAULT 0,
    paused_gpu_uma_mib REAL NOT NULL DEFAULT 0.0,
    compacted_at REAL
);

CREATE TABLE IF NOT EXISTS job_deps (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    dep_job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    PRIMARY KEY (job_id, dep_job_id)
);

CREATE TABLE IF NOT EXISTS bundles (
    bundle_id TEXT PRIMARY KEY,
    sha256 TEXT,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS stats_node_rollups (
    bucket_ts INTEGER NOT NULL,
    node_id TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    sample_sec REAL NOT NULL DEFAULT 0.0,
    samples INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (bucket_ts, node_id, state, reason)
);

CREATE TABLE IF NOT EXISTS stats_block_rollups (
    bucket_ts INTEGER NOT NULL,
    queue TEXT NOT NULL,
    node_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    blocker TEXT NOT NULL DEFAULT '',
    wait_job_sec REAL NOT NULL DEFAULT 0.0,
    samples INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (bucket_ts, queue, node_id, reason, blocker)
);

CREATE INDEX IF NOT EXISTS idx_jobs_history
    ON jobs(created_at DESC, job_id DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_state_queue
    ON jobs(state, queue, priority, enqueued_at);
CREATE INDEX IF NOT EXISTS idx_jobs_node_state
    ON jobs(node_id, state);
CREATE INDEX IF NOT EXISTS idx_jobs_lease
    ON jobs(state, lease_expires_at);
CREATE INDEX IF NOT EXISTS idx_jobs_finished
    ON jobs(finished_at);
CREATE INDEX IF NOT EXISTS idx_jobs_queue_finished
    ON jobs(queue, finished_at DESC, job_id DESC);
CREATE INDEX IF NOT EXISTS idx_job_deps_dep
    ON job_deps(dep_job_id);
"""

_TRANSIENT_SQLITE_CODES: frozenset[int] = frozenset(
    {
        getattr(sqlite3, "SQLITE_BUSY", 5),
        getattr(sqlite3, "SQLITE_LOCKED", 6),
        getattr(sqlite3, "SQLITE_PROTOCOL", 15),
    }
)
_SQLITE_RETRY_BUDGET_SEC: float = 12.0
_SQLITE_WAL_AUTOCHECKPOINT_PAGES: int = 1000
_SQLITE_JOURNAL_SIZE_LIMIT_BYTES: int = 8 * 1024 * 1024
MAX_TERMINAL_LIST_LIMIT: int = 500
MAX_ACTIVE_LIST_LIMIT: int = 10000
DEFAULT_MAX_TERMINAL_JOBS: int = 3000
DEFAULT_COMPACT_TERMINAL_AFTER_SEC: float = 86400.0
DEFAULT_COMPACT_BATCH_LIMIT: int = 200
_COMPACT_CMD_MAX_BYTES: int = 8 * 1024
_COMPACT_ENV_MAX_BYTES: int = 8 * 1024
_COMPACT_PREFLIGHT_MAX_BYTES: int = 8 * 1024
_COMPACT_ARG_MAX_BYTES: int = 512
_COMPACT_ENV_VAL_MAX_BYTES: int = 256
_COMPACT_ENV_TARGET_BYTES: int = 4 * 1024
_TERMINAL_CAP_GRACE_SEC: float = 300.0


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    errcode = getattr(exc, "sqlite_errorcode", None)
    if isinstance(errcode, int) and (errcode & 0xFF) in _TRANSIENT_SQLITE_CODES:
        return True
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg or "locking protocol" in msg


def _is_json_extract_error(exc: sqlite3.OperationalError) -> bool:
    """Return True only when ``json_extract`` failed due to JSON1 absence or malformed JSON."""
    if _is_busy_error(exc):
        return False
    msg = str(exc).lower()
    return "json" in msg or "no such function" in msg


def _is_safe_ascii_instr_literal(value: str) -> bool:
    return bool(value) and all(32 <= ord(ch) < 127 and ch not in ('"', "\\") for ch in value)


def _close_quietly(conn: sqlite3.Connection) -> None:
    try:
        conn.close()
    except sqlite3.Error:
        pass


class _ThreadConn:
    """Weak-referenceable holder closing its SQLite connection on GC or explicit close()."""

    __slots__ = ("conn", "_finalizer", "__weakref__")

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn: sqlite3.Connection = conn
        self._finalizer = weakref.finalize(self, _close_quietly, conn)

    @property
    def alive(self) -> bool:
        return self._finalizer.alive

    def close(self) -> None:
        self._finalizer()


def _validate_lease_ttl(lease_ttl_sec: Any) -> float:
    if isinstance(lease_ttl_sec, bool) or not isinstance(lease_ttl_sec, (int, float)):
        raise ValidationError("lease_ttl_sec must be a finite number > 0")
    ttl = float(lease_ttl_sec)
    if not math.isfinite(ttl) or ttl <= 0.0:
        raise ValidationError("lease_ttl_sec must be a finite number > 0")
    return ttl


def _validate_optional_finite_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field_name} must be a finite number or None")
    res = float(value)
    if not math.isfinite(res):
        raise ValidationError(f"{field_name} must be a finite number or None")
    return res


_MEM_CALIBRATION_WINDOW_SEC: float = 14.0 * 86400.0
_MEM_CALIBRATION_SAMPLE_LIMIT: int = 20
_MEM_CALIBRATION_SAFETY_FACTOR: float = 1.10
_MEM_UNDER_DECLARED_RATIO: float = 1.5
_MEM_UNDER_DECLARED_MIN_GB: float = 4.0
_MEM_SINGLE_SAMPLE_HIGH_PEAK_GB: float = 12.0
_MEM_FAST_FAIL_MAX_SEC: float = 5.0
_MEM_FAST_FAIL_MAX_PEAK_GB: float = 1.0
_EST_OVERRUN_CALIBRATION_RATIO: float = 5.0
_EST_OVERRUN_MIN_SEC: float = 60.0
_EST_OVERRUN_SINGLE_SAMPLE_MIN_SEC: float = 300.0
_MEM_CALIBRATION_STATES: tuple[str, ...] = tuple(
    str(s) for s in sorted(TERMINAL_JOB_STATES, key=str) if s != JobState.CANCELLED
)


def _parse_calibrated_peak_gb(calibrated_from: str | None) -> float | None:
    """Parse ``:peak=<X>g`` historical peak GiB from ``spec.mem_gb_calibrated_from``."""
    if not isinstance(calibrated_from, str) or ":peak=" not in calibrated_from:
        return None
    tail = calibrated_from.rsplit(":peak=", 1)[1].strip()
    if not tail.endswith("g"):
        return None
    try:
        val = float(tail[:-1])
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def _median_float(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _p75_float(values: list[float]) -> float:
    """Return the linear-interpolated 75th percentile of a non-empty list of finite floats."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = 0.75 * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _round_up_tenth_gb(value_gb: float) -> float:
    """Round a positive GiB estimate up cleanly to the nearest 0.1 GiB."""
    return round(math.ceil(float(value_gb) * 10.0 - 1e-9) / 10.0, 1)


def _extract_receipt_peak_phys_gb(receipt_raw: Any) -> float | None:
    """Parse finite positive ``peak_phys_footprint_mib`` from receipt JSON/dict and convert to GiB."""
    if not receipt_raw:
        return None
    rec_d: Any
    if isinstance(receipt_raw, str):
        try:
            rec_d = json.loads(receipt_raw)
        except (TypeError, ValueError):
            return None
    elif isinstance(receipt_raw, Mapping):
        rec_d = receipt_raw
    else:
        return None
    if not isinstance(rec_d, Mapping):
        return None
    raw_mib = rec_d.get("peak_phys_footprint_mib")
    if isinstance(raw_mib, bool) or raw_mib is None:
        return None
    try:
        mib = float(raw_mib)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(mib) or mib <= 0.0:
        return None
    return mib / 1024.0


_PY_BINS: frozenset[str] = frozenset({"python", "python3", "python3.12", "python3.13", "python3.14"})
_SHELL_BINS: frozenset[str] = frozenset({"sh", "bash", "zsh", "dash", "fish"})
_PY_VALUE_FLAGS: frozenset[str] = frozenset({"-W", "-X", "--check-hash-based-pycs"})
_PY_BOOL_SHORT_FLAGS: frozenset[str] = frozenset("bBdEiIOPqsSuvx")
_PYTEST_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-k", "-m", "-n", "-o", "-c", "-p", "--maxfail", "--rootdir", "--basetemp", "--junitxml", "-W"}
)
_PYTEST_BOOL_SHORT_FLAGS: frozenset[str] = frozenset("qvsxl")
_UV_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--extra",
        "--no-extra",
        "--group",
        "--only-group",
        "--no-group",
        "--python",
        "-p",
        "--directory",
        "-C",
        "--project",
        "--with",
        "--with-editable",
        "--with-requirements",
        "--package",
        "--env-file",
        "--cache-dir",
        "--config-file",
        "--index",
        "--default-index",
        "--index-url",
        "-i",
        "--extra-index-url",
        "--index-strategy",
        "--find-links",
        "-f",
        "--color",
        "--python-preference",
        "--python-fetch",
        "--link-mode",
        "--resolution",
        "--prerelease",
        "--exclude-newer",
    }
)


def _normalize_target_path(raw: str) -> str:
    """Reduce a filesystem path or repo-relative test target to a leak-free slug."""
    cleaned = str(raw).strip().replace("\\", "/")
    if not cleaned:
        return ""
    if "::" in cleaned:
        cleaned = cleaned.split("::", 1)[0]
    cleaned = cleaned.rstrip("/")
    if not cleaned:
        return ""
    while cleaned.startswith("//"):
        cleaned = cleaned[1:]
    has_win_drive = len(cleaned) >= 2 and cleaned[0].isalpha() and cleaned[1] == ":"
    if has_win_drive:
        drive_rest = cleaned[2:]
        if not drive_rest.startswith("/"):
            drive_rest = "/" + drive_rest
        norm_rest = posixpath.normpath(drive_rest)
        parts = [p for p in norm_rest.split("/") if p and p not in (".", "..")]
        if len(parts) >= 2 and parts[0].lower() == "users":
            parts = parts[2:]
    elif cleaned.startswith("/"):
        norm_abs = posixpath.normpath(cleaned)
        parts = [p for p in norm_abs.split("/") if p and p not in (".", "..")]
        if (
            len(parts) >= 3
            and parts[0].lower() == "system"
            and parts[1].lower() == "volumes"
            and parts[2].lower() == "data"
        ):
            parts = parts[3:]
        if len(parts) >= 2 and parts[0].lower() in ("users", "home"):
            parts = parts[2:]
    else:
        if cleaned.startswith("~"):
            tilde_parts = cleaned.split("/", 1)
            if len(tilde_parts) == 1:
                return ""
            cleaned = tilde_parts[1]
        norm_rel = posixpath.normpath(cleaned)
        parts = [p for p in norm_rel.split("/") if p and p not in (".", "..")]
    if not parts:
        return ""
    if "packages" in parts:
        idx = parts.index("packages")
        rel = parts[idx + 1 :]
        if rel:
            return "/".join(rel[:3])
    if len(parts) >= 2 and parts[-1] == "tests":
        return f"{parts[-2]}/tests"
    return parts[-1]


def _pytest_calibration_sig(args: Sequence[str]) -> str:
    filtered = False
    targets: list[str] = []
    after_dd = False
    i = 0
    while i < len(args):
        a = args[i]
        if not after_dd:
            if a == "--":
                after_dd = True
                i += 1
                continue
            if a in ("-k", "-m"):
                filtered = True
                i += 2
                continue
            if len(a) > 2 and a[0] == "-" and a[1] in ("k", "m"):
                filtered = True
                i += 1
                continue
            if a in _PYTEST_VALUE_FLAGS:
                i += 2
                continue
            if a.startswith("-") and not a.startswith("--") and len(a) >= 2:
                pos = 1
                while pos < len(a) and a[pos] in _PYTEST_BOOL_SHORT_FLAGS:
                    pos += 1
                if pos < len(a) and a[pos] in ("k", "m"):
                    filtered = True
                    i += 2 if pos == len(a) - 1 else 1
                    continue
                if pos == len(a) - 1 and f"-{a[pos]}" in _PYTEST_VALUE_FLAGS:
                    i += 2
                    continue
                i += 1
                continue
            if a.startswith("-"):
                i += 1
                continue
        norm = _normalize_target_path(a)
        if norm:
            targets.append(norm)
        i += 1
    suffix = ":filtered" if filtered else ""
    if not targets:
        return f"pytest{suffix}"
    if len(targets) == 1:
        return f"pytest:{targets[0][:64]}{suffix}"
    ordered = sorted(targets)
    digest = hashlib.sha256("\x00".join(ordered).encode("utf-8")).hexdigest()[:6]
    return f"pytest:{ordered[0][:56]}+{len(targets) - 1}:{digest}{suffix}"


def command_calibration_signature(cmd: Sequence[str], queue: str = "") -> str | None:
    """Return a bounded, leak-free command signature for unlabeled ``est_sec_auto`` calibration.

    Returns ``None`` for ad-hoc inline shell/Python snippets (``sh -c``, ``python -c``)
    whose runtimes vary unpredictably without an explicit ``--label``.
    """
    if not cmd:
        return None
    tokens = [str(t) for t in cmd if str(t).strip()]
    idx = 0
    while idx < len(tokens):
        base = os.path.basename(tokens[idx].replace("\\", "/")).lower()
        if base == "env":
            idx += 1
            while idx < len(tokens) and (tokens[idx].startswith("-") or "=" in tokens[idx]):
                idx += 1
            continue
        if base == "uv":
            j = idx + 1
            while j < len(tokens) and tokens[j].startswith("-"):
                if tokens[j] in _UV_VALUE_FLAGS:
                    j += 2
                else:
                    j += 1
            if j < len(tokens) and tokens[j] == "run":
                j += 1
                while j < len(tokens):
                    tok = tokens[j]
                    if tok == "--":
                        j += 1
                        break
                    if tok in ("-m", "--module") and j + 1 < len(tokens):
                        tokens = [*tokens[:j], "python", "-m", *tokens[j + 1 :]]
                        break
                    if tok.startswith("--module="):
                        mod_val = tok.split("=", 1)[1]
                        tokens = [*tokens[:j], "python", "-m", mod_val, *tokens[j + 1 :]]
                        break
                    if tok.startswith("-m") and len(tok) > 2:
                        tokens = [*tokens[:j], "python", tok, *tokens[j + 1 :]]
                        break
                    if tok in _UV_VALUE_FLAGS:
                        j += 2
                        continue
                    if tok.startswith("-"):
                        j += 1
                        continue
                    break
                idx = j
                continue
            break
        if "=" in tokens[idx] and not tokens[idx].startswith("-") and "/" not in tokens[idx].split("=", 1)[0]:
            idx += 1
            continue
        break
    if idx >= len(tokens):
        return None

    exe = os.path.basename(tokens[idx].replace("\\", "/")).lower()
    args = tokens[idx + 1 :]
    if not exe or exe in _SHELL_BINS:
        return None

    sig: str | None = None
    if exe in _PY_BINS or exe.startswith("python3."):
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--":
                i += 1
                if i < len(args):
                    target = _normalize_target_path(args[i])
                    sig = f"py:{target}" if target else None
                break
            if a.startswith("-c"):
                return None
            if a == "-m":
                if i + 1 < len(args):
                    mod = args[i + 1].strip()
                    rest = args[i + 2 :]
                    if mod == "pytest":
                        sig = _pytest_calibration_sig(rest)
                    elif mod:
                        sig = f"py:-m:{mod[:48]}"
                break
            if a.startswith("-m"):
                mod = a[2:].strip()
                rest = args[i + 1 :]
                if mod == "pytest":
                    sig = _pytest_calibration_sig(rest)
                elif mod:
                    sig = f"py:-m:{mod[:48]}"
                break
            if a in _PY_VALUE_FLAGS:
                i += 2
                continue
            if a.startswith("-") and not a.startswith("--") and len(a) >= 2:
                pos = 1
                while pos < len(a) and a[pos] in _PY_BOOL_SHORT_FLAGS:
                    pos += 1
                if pos < len(a) and a[pos] == "c":
                    return None
                if pos < len(a) and a[pos] == "m":
                    tail = a[pos + 1 :].strip()
                    if tail:
                        mod = tail
                        rest = args[i + 1 :]
                    elif i + 1 < len(args):
                        mod = args[i + 1].strip()
                        rest = args[i + 2 :]
                    else:
                        mod = ""
                        rest = []
                    if mod == "pytest":
                        sig = _pytest_calibration_sig(rest)
                    elif mod:
                        sig = f"py:-m:{mod[:48]}"
                    break
                if pos == len(a) - 1 and a[pos] in ("W", "X"):
                    i += 2
                    continue
                i += 1
                continue
            if a.startswith("-"):
                i += 1
                continue
            target = _normalize_target_path(a)
            sig = f"py:{target}" if target else None
            break
    elif exe == "pytest":
        sig = _pytest_calibration_sig(args)
    elif exe == "make":
        target = ""
        i = 0
        while i < len(args):
            a = args[i]
            if a in ("-j", "--jobs"):
                if i + 1 < len(args) and args[i + 1].isdigit():
                    i += 2
                else:
                    i += 1
                continue
            if a in ("-C", "-f", "--directory", "--file"):
                i += 2
                continue
            if a.startswith("-") or "=" in a:
                i += 1
                continue
            target = (
                _normalize_target_path(a)
                if ("/" in a or "\\" in a or a.startswith("~"))
                else a
            )
            break
        sig = f"make:{target}" if target else "make"
    else:
        sub = ""
        for a in args:
            if a.startswith("-") or "=" in a or "/" in a or "\\" in a or a.startswith("~"):
                continue
            sub = a
            break
        sig = f"{exe}:{sub}" if sub else exe

    if not sig:
        return None
    q_prefix = f"{queue.strip().lower()}:" if isinstance(queue, str) and queue.strip() else ""
    out = f"{q_prefix}{sig}"
    safe = "".join(ch for ch in out if ch.isalnum() or ch in ("_", "-", ".", ":", "/", "+"))
    return safe[:96] if safe else None


def _is_safe_path_segment(segment: str) -> bool:
    return (
        bool(segment)
        and segment not in (".", "..")
        and "/" not in segment
        and "\\" not in segment
        and "\x00" not in segment
    )


def _is_safe_within(path: Path, root_resolved: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return resolved != root_resolved and resolved.is_relative_to(root_resolved)


def _auto_vacuum_mode_name(code: int) -> str:
    if code == 1:
        return "full"
    if code == 2:
        return "incremental"
    return "none"


def _normalize_contender_tag(raw: Any) -> str:
    """Normalize a contender string to a deduplicated ``category:basename`` tag."""
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    return cleaned.split("(", 1)[0].strip()


def _safe_cmd_label_preview(cmd: Sequence[str]) -> str:
    """Delegate to ``stats.safe_cmd_label`` so compaction guarantees exact stats parity."""
    from .stats import safe_cmd_label

    return safe_cmd_label(cmd)


def _compact_arg_head(arg: str, max_chars: int = 64) -> str:
    """Return a short prefix preserving leading CLI flags or ``KEY=`` syntax."""
    snippet = arg[:max_chars]
    if snippet.startswith("-") and "=" in snippet:
        flag_prefix = snippet.split("=", 1)[0] + "="
        cleaned = sanitize_log_line(flag_prefix, max_len=max_chars) or flag_prefix[:max_chars]
    elif "=" in snippet and not snippet.startswith(("/", "\\", "~")):
        key_prefix = snippet.split("=", 1)[0] + "="
        cleaned = sanitize_log_line(key_prefix, max_len=max_chars) or key_prefix[:max_chars]
    else:
        cleaned = sanitize_log_line(snippet, max_len=min(32, max_chars)) or ""
    return cleaned.replace("/", "_").replace("\\", "_")


def _compact_single_cmd_arg(
    arg: str,
    *,
    preserve_label_behavior: bool,
) -> str:
    arg_bytes = len(arg.encode("utf-8"))
    if arg_bytes <= _COMPACT_ARG_MAX_BYTES:
        return arg

    if preserve_label_behavior:
        clean_full = sanitize_log_line(arg, max_len=len(arg)) or ""
        if any(ch.isspace() for ch in clean_full):
            from .stats import _scrub_label_text

            scrubbed = _scrub_label_text(clean_full)
            if len(scrubbed) >= 64:
                return f"{scrubbed[:128]} ...[compacted {arg_bytes}B]"
            return scrubbed
        if "/" in clean_full or "\\" in clean_full:
            norm_slash = clean_full.replace("\\", "/").rstrip("/")
            orig_base = os.path.basename(norm_slash)
            if not orig_base:
                return "/"
            head = _compact_arg_head(clean_full)
            tail = sanitize_log_line(orig_base, max_len=128) or ""
            if tail:
                return f"{head}...[compacted_{arg_bytes}B]/{tail}"
            # orig_base was non-empty whitespace/control chars; trailing space after '/'
            # preserves non-empty basename while sanitizing identically to empty text.
            return f"{head}...[compacted_{arg_bytes}B]/ "
        if clean_full.startswith("~"):
            clean_prefix = sanitize_log_line(clean_full, max_len=128) or "~"
            if len(clean_prefix) >= 64:
                return f"{clean_prefix}...[compacted_{arg_bytes}B]"
            return clean_prefix
        clean_prefix = sanitize_log_line(clean_full, max_len=128) or ""
        if len(clean_prefix) >= 64:
            return f"{clean_prefix}...[compacted_{arg_bytes}B]"
        return clean_prefix

    head = _compact_arg_head(arg, max_chars=128)
    if head:
        return f"{head}...[compacted {arg_bytes}B]"
    return f"[compacted {arg_bytes}B]"


def _compact_cmd_list(
    cmd: list[Any],
    *,
    label: str,
    queue: str,
) -> tuple[list[Any], bool]:
    """Strip oversized inline command blobs while preserving calibration & stats parity."""
    if not cmd or not all(isinstance(tok, str) for tok in cmd):
        return cmd, False
    orig_bytes = len(json.dumps(cmd, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if orig_bytes <= _COMPACT_CMD_MAX_BYTES:
        return cmd, False

    orig_sig = command_calibration_signature(cmd, queue=queue)
    has_explicit_label = bool(isinstance(label, str) and label.strip())
    orig_label_preview = None if has_explicit_label else _safe_cmd_label_preview(cmd)

    def _preserves_invariants(candidate: list[str]) -> bool:
        if not candidate or not candidate[0].strip():
            return False
        if command_calibration_signature(candidate, queue=queue) != orig_sig:
            return False
        if not has_explicit_label and _safe_cmd_label_preview(candidate) != orig_label_preview:
            return False
        return True

    # Pass 1: compact individual oversized arguments.
    compacted: list[str] = []
    for idx, tok in enumerate(cmd):
        if idx == 0 and len(tok.encode("utf-8")) <= 1024:
            compacted.append(tok)
        else:
            compacted.append(
                _compact_single_cmd_arg(
                    tok,
                    preserve_label_behavior=(idx < 4 and not has_explicit_label),
                )
            )

    if not _preserves_invariants(compacted):
        # Conservative per-arg fallback: compact only individual arguments that preserve
        # both command_calibration_signature and stats _safe_job_label exactly.
        safe_cmd = list(cmd)
        for idx in range(len(safe_cmd)):
            if idx == 0 and len(safe_cmd[idx].encode("utf-8")) <= 1024:
                continue
            cand_arg = _compact_single_cmd_arg(
                safe_cmd[idx],
                preserve_label_behavior=(idx < 4 and not has_explicit_label),
            )
            if cand_arg == safe_cmd[idx]:
                continue
            trial = list(safe_cmd)
            trial[idx] = cand_arg
            if _preserves_invariants(trial):
                safe_cmd = trial
        compacted = safe_cmd

    # Pass 2: if thousands of short trailing args still exceed the 8 KB cap, trim tail args
    # while keeping at least cmd[:4] and verifying calibration & label invariants.
    cur_bytes = len(
        json.dumps(compacted, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    if cur_bytes > _COMPACT_CMD_MAX_BYTES and len(compacted) > 5:
        kept: list[str] = []
        running_bytes = 2
        for idx, tok in enumerate(compacted):
            tok_bytes = len(json.dumps(tok, ensure_ascii=False).encode("utf-8")) + 1
            if idx < 4 or (running_bytes + tok_bytes <= 4096):
                kept.append(tok)
                running_bytes += tok_bytes
            else:
                break
        dropped = len(compacted) - len(kept)
        if dropped > 1:
            trimmed = [*kept, f"...[compacted {dropped} args]"]
            if _preserves_invariants(trimmed):
                compacted = trimmed

    new_bytes = len(
        json.dumps(compacted, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    if compacted != cmd and new_bytes < orig_bytes:
        return compacted, True
    return cmd, False


def _compact_env_dict(env: Mapping[str, Any]) -> tuple[dict[str, str], bool]:
    """Strip oversized ``env`` blobs (> 8 KB) while keeping a valid ``dict[str, str]``."""
    if not env:
        return {}, False
    raw_bytes = len(json.dumps(env, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if raw_bytes <= _COMPACT_ENV_MAX_BYTES:
        return {str(k): str(v) for k, v in env.items()}, False

    # Pass 1: truncate bulky individual env values.
    shrunk: dict[str, str] = {}
    for k, v in sorted(env.items(), key=lambda kv: str(kv[0])):
        ks = str(k)
        vs = str(v)
        v_bytes = len(vs.encode("utf-8"))
        if v_bytes > _COMPACT_ENV_VAL_MAX_BYTES:
            shrunk[ks] = f"{vs[:96]}...[compacted {v_bytes}B]"
        else:
            shrunk[ks] = vs

    cur_bytes = len(
        json.dumps(shrunk, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    if cur_bytes <= _COMPACT_ENV_MAX_BYTES:
        return shrunk, True

    # Pass 2: if hundreds of env keys still exceed 8 KB, keep a bounded prefix + marker.
    bounded: dict[str, str] = {}
    running = 2
    dropped = 0
    for ks, vs in shrunk.items():
        entry_bytes = len(json.dumps({ks: vs}, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        if running + entry_bytes <= _COMPACT_ENV_TARGET_BYTES:
            bounded[ks] = vs
            running += entry_bytes
        else:
            dropped += 1
    if dropped > 0:
        bounded["_fast_worker_env_compacted"] = f"dropped {dropped} keys (was {raw_bytes}B)"
    return bounded, True


def _compact_spec_dict(
    spec_d: Mapping[str, Any],
    *,
    queue: str,
) -> tuple[dict[str, Any], bool]:
    """Compact oversized ``cmd``, ``env``, and ``preflight_cmd`` fields in a terminal JobSpec dict."""
    out = dict(spec_d)
    changed = False
    eff_queue = str(out.get("queue") or queue or "")
    label = str(out.get("label") or "")

    raw_cmd = out.get("cmd")
    if isinstance(raw_cmd, list):
        new_cmd, cmd_changed = _compact_cmd_list(raw_cmd, label=label, queue=eff_queue)
        if cmd_changed:
            out["cmd"] = new_cmd
            changed = True

    raw_env = out.get("env")
    if isinstance(raw_env, Mapping):
        new_env, env_changed = _compact_env_dict(raw_env)
        if env_changed:
            out["env"] = new_env
            changed = True

    raw_preflight = out.get("preflight_cmd")
    if isinstance(raw_preflight, str):
        pf_bytes = len(raw_preflight.encode("utf-8"))
        if pf_bytes > _COMPACT_PREFLIGHT_MAX_BYTES:
            head = (sanitize_log_line(raw_preflight[:256], max_len=256) or "preflight").replace("\x00", "")
            out["preflight_cmd"] = f"{head}...[compacted {pf_bytes}B]"
            changed = True

    if changed:
        # Guarantee deserialization parity before accepting compacted payload.
        JobSpec.from_dict(out)
    return out, changed


def _compact_receipt_dict(
    receipt_d: Mapping[str, Any],
    *,
    _allow_prior: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Strip bulky ``contender_samples`` and redundant copies while preserving all stats/receipt fields.

    Preserves compact diagnostic metadata in ``extra`` including ``termination_trigger``,
    ``timing_grade``, ``contenders_seen``, and ``launch_assessment``.
    """
    out = dict(receipt_d)
    changed = False

    if "contender_samples" in out:
        out.pop("contender_samples", None)
        changed = True

    raw_extra = out.get("extra")
    if isinstance(raw_extra, Mapping):
        extra = dict(raw_extra)
        preserved_trigger = extra.get("termination_trigger")
        if "contender_samples" in extra:
            extra.pop("contender_samples", None)
            changed = True

        # Merge and deduplicate contenders_seen across extra and legacy launch_assessment copies.
        raw_la = extra.get("launch_assessment")
        la_seen: Any = None
        if isinstance(raw_la, Mapping):
            la = dict(raw_la)
            if "contenders_seen" in la:
                la_seen = la.pop("contenders_seen")
                changed = True
            if "contender_samples" in la:
                la.pop("contender_samples")
                changed = True
            extra["launch_assessment"] = la

        had_seen = "contenders_seen" in extra or la_seen is not None
        if had_seen:
            seen_tags: set[str] = set()
            for src in (extra.get("contenders_seen"), la_seen):
                if isinstance(src, (list, tuple, set)):
                    for raw_c in src:
                        tag = _normalize_contender_tag(raw_c)
                        if tag:
                            seen_tags.add(tag)
            deduped = sorted(seen_tags)
            if extra.get("contenders_seen") != deduped:
                extra["contenders_seen"] = deduped
                changed = True

        # Compact nested prior_receipts if present in extra.
        if "prior_receipts" in extra:
            if not _allow_prior:
                extra.pop("prior_receipts", None)
                changed = True
            elif isinstance(extra["prior_receipts"], list):
                new_priors: list[Any] = []
                priors_changed = False
                for item in extra["prior_receipts"]:
                    if isinstance(item, Mapping):
                        c_item, item_chg = _compact_receipt_dict(item, _allow_prior=False)
                        new_priors.append(c_item)
                        priors_changed = priors_changed or item_chg
                    else:
                        new_priors.append(item)
                if priors_changed:
                    extra["prior_receipts"] = new_priors
                    changed = True

        if isinstance(preserved_trigger, str) and preserved_trigger:
            extra["termination_trigger"] = preserved_trigger
        out["extra"] = extra

    if changed:
        JobReceipt.from_dict(out)
    return out, changed


def _canonical_db_path(db_path: str | Path) -> str:
    raw = str(db_path)
    if raw == ":memory:":
        return raw
    p = Path(raw).expanduser()
    parent_real = Path(os.path.realpath(str(p.parent)))
    parent_real.mkdir(parents=True, exist_ok=True)
    return os.path.realpath(str(parent_real / p.name))


_AGENT_BOOT_NODE_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "max_uma_fraction",
        "legacy_gpu_lock_path",
        "evict_server_urls",
        "max_log_mib",
        "tags",
    }
)


def _merge_reregister_node_config(
    existing: NodeConfig,
    incoming: NodeConfig,
) -> NodeConfig:
    """Preserve coordinator-only operator-tuned NodeConfig fields across agent re-registration.

    Agent-boot fields (``max_uma_fraction``, ``legacy_gpu_lock_path``,
    ``evict_server_urls``, ``max_log_mib``, ``tags``) always take ``incoming`` so
    restarting an agent with ``--no-legacy-lock``, removed ``--tag`` /
    ``--evict-server``, or default ``--max-uma-fraction`` applies cleanly.
    Coordinator-only ``PATCH`` tuning fields retain the persisted ``existing``
    value when ``incoming`` supplies the ``NodeConfig`` class default (so agent
    restarts do not clobber ``max_headroom_agx_wait_sec``, ``max_strict_wait_sec``,
    ``drain``, etc.).
    """
    defaults = NodeConfig().to_dict()
    existing_dict = existing.to_dict()
    incoming_dict = incoming.to_dict()
    merged: dict[str, Any] = {}
    for key, def_val in defaults.items():
        inc_val = incoming_dict.get(key, def_val)
        if key in _AGENT_BOOT_NODE_CONFIG_FIELDS or inc_val != def_val:
            merged[key] = inc_val
        else:
            merged[key] = existing_dict.get(key, def_val)
    result = NodeConfig.from_dict(merged)
    result.validate()
    return result


class StateStore:
    """SQLite WAL state store for jobs, queues, nodes, leases, DAGs, and disk GC."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path: str = _canonical_db_path(db_path)
        self._is_memory: bool = self.db_path == ":memory:"
        self._lock = threading.RLock()
        self._local = threading.local()
        self._connections: weakref.WeakSet[_ThreadConn] = weakref.WeakSet()
        self._shared_mem_conn: _ThreadConn | None = None
        self._job_change = threading.Condition(threading.Lock())
        self._job_generation = 0
        self._tx_depth: int = 0
        self._closed: bool = False
        self._bundle_touch_gen: dict[str, int] = {}
        self._bundle_last_submit_gen: dict[str, int] = {}
        self._init_database()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def wake_job_waiters(self) -> None:
        """Wake all threads currently waiting in ``job_states(..., wait_ms>0)``."""
        with self._job_change:
            self._job_change.notify_all()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for holder in list(self._connections):
                holder.close()
            self._connections.clear()
            if self._shared_mem_conn is not None:
                self._shared_mem_conn.close()
                self._shared_mem_conn = None
            if hasattr(self._local, "holder"):
                delattr(self._local, "holder")
        with self._job_change:
            self._job_change.notify_all()

    def close_thread_connection(self) -> None:
        """Deterministically close and detach the current thread's SQLite connection."""
        if self._is_memory:
            return
        holder: _ThreadConn | None = getattr(self._local, "holder", None)
        if holder is None:
            return
        try:
            delattr(self._local, "holder")
        except AttributeError:
            pass
        try:
            holder.close()
        finally:
            with self._lock:
                self._connections.discard(holder)

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            max_attempts = 8
            deadline = time.monotonic() + _SQLITE_RETRY_BUDGET_SEC
            for attempt in range(max_attempts):
                try:
                    conn.execute("PRAGMA busy_timeout=5000;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute("PRAGMA foreign_keys=ON;")
                    if not self._is_memory:
                        conn.execute(f"PRAGMA wal_autocheckpoint={_SQLITE_WAL_AUTOCHECKPOINT_PAGES};")
                        conn.execute(f"PRAGMA journal_size_limit={_SQLITE_JOURNAL_SIZE_LIMIT_BYTES};")
                    break
                except sqlite3.OperationalError as exc:
                    if (
                        _is_busy_error(exc)
                        and attempt + 1 < max_attempts
                        and time.monotonic() < deadline
                    ):
                        time.sleep(min(0.05, 0.004 * (attempt + 1)))
                        continue
                    raise
        except BaseException:
            _close_quietly(conn)
            raise
        return conn

    def _get_conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("StateStore is closed")
        if self._is_memory:
            with self._lock:
                if self._closed:
                    raise RuntimeError("StateStore is closed")
                if self._shared_mem_conn is None or not self._shared_mem_conn.alive:
                    holder = _ThreadConn(self._open_connection())
                    self._shared_mem_conn = holder
                    self._connections.add(holder)
                return self._shared_mem_conn.conn
        holder: _ThreadConn | None = getattr(self._local, "holder", None)
        if holder is None or not holder.alive:
            conn = self._open_connection()
            new_holder = _ThreadConn(conn)
            with self._lock:
                if self._closed:
                    new_holder.close()
                    raise RuntimeError("StateStore is closed")
                self._connections.add(new_holder)
                self._local.holder = new_holder
            return conn
        return holder.conn

    def _init_database(self) -> None:
        with self._lock:
            conn = self._get_conn()
            for attempt in range(12):
                try:
                    if not self._is_memory:
                        pc_row = conn.execute("PRAGMA page_count;").fetchone()
                        if pc_row is not None and int(pc_row[0]) == 0:
                            conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
                        conn.execute("PRAGMA journal_mode=WAL;")
                    conn.executescript(_SCHEMA_SQL)
                    break
                except sqlite3.OperationalError as exc:
                    if _is_busy_error(exc) and attempt + 1 < 12:
                        time.sleep(min(0.05, 0.004 * (attempt + 1)))
                        continue
                    raise

            now = time.time()
            defaults = [
                QueueConfig(
                    name="gpu",
                    max_concurrent=1,
                    default_quiesce=QuiesceMode.SOFT,
                    default_core_tier=CoreTier.PERF,
                    updated_at=now,
                ),
                QueueConfig(
                    name="cpu",
                    max_concurrent=4,
                    default_quiesce=QuiesceMode.NONE,
                    default_core_tier=CoreTier.AUTO,
                    updated_at=now,
                ),
                QueueConfig(
                    name="ane",
                    max_concurrent=1,
                    default_quiesce=QuiesceMode.NONE,
                    default_core_tier=CoreTier.AUTO,
                    updated_at=now,
                ),
                QueueConfig(
                    name="mem",
                    max_concurrent=1,
                    aging_half_life_sec=600.0,
                    bopf_max_jumps=4,
                    default_quiesce=QuiesceMode.NONE,
                    default_core_tier=CoreTier.AUTO,
                    coexec_cpu_during_gpu_decode=0,
                    coexec_cpu_during_gpu_prefill=2,
                    coexec_ane_light_during_gpu=1,
                    updated_at=now,
                ),
            ]
            # Idempotent schema migration + default queue seeding inside a single
            # BEGIN IMMEDIATE transaction so concurrent openers never collide.
            with self._write_tx() as tx:
                existing_cols = {
                    str(r["name"])
                    for r in tx.execute("PRAGMA table_info(jobs);").fetchall()
                }
                for col_name, col_ddl in (
                    ("dedupe_key", "TEXT"),
                    ("tags_json", "TEXT NOT NULL DEFAULT '[]'"),
                    ("last_output_at", "REAL"),
                    ("last_log_line", "TEXT"),
                    ("phase", "TEXT"),
                    ("paused_since", "REAL"),
                    ("paused_sec", "REAL NOT NULL DEFAULT 0.0"),
                    ("paused_count", "INTEGER NOT NULL DEFAULT 0"),
                    ("last_probe_at", "REAL"),
                    ("contended_midrun", "INTEGER NOT NULL DEFAULT 0"),
                    ("prior_receipts_json", "TEXT NOT NULL DEFAULT '[]'"),
                    ("owner", "TEXT NOT NULL DEFAULT ''"),
                    ("preemptible", "INTEGER NOT NULL DEFAULT 0"),
                    ("preempt_requested", "INTEGER NOT NULL DEFAULT 0"),
                    ("preempted_by", "TEXT"),
                    ("pause_requested", "INTEGER NOT NULL DEFAULT 0"),
                    ("paused", "INTEGER NOT NULL DEFAULT 0"),
                    ("paused_gpu_uma_mib", "REAL NOT NULL DEFAULT 0.0"),
                    ("compacted_at", "REAL"),
                ):
                    if col_name not in existing_cols:
                        try:
                            tx.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_ddl};")
                        except sqlite3.OperationalError as exc:
                            if "duplicate column name" not in str(exc).lower():
                                raise
                existing_node_cols = {
                    str(r["name"])
                    for r in tx.execute("PRAGMA table_info(nodes);").fetchall()
                }
                for col_name, col_ddl in (
                    ("reserved_strict_since", "REAL"),
                    ("strict_yield_until", "REAL"),
                    ("strict_yield_job_id", "TEXT"),
                    ("strict_settling_since", "REAL"),
                    ("strict_settling_job_id", "TEXT"),
                ):
                    if col_name not in existing_node_cols:
                        try:
                            tx.execute(f"ALTER TABLE nodes ADD COLUMN {col_name} {col_ddl};")
                        except sqlite3.OperationalError as exc:
                            if "duplicate column name" not in str(exc).lower():
                                raise
                existing_queue_cols = {
                    str(r["name"])
                    for r in tx.execute("PRAGMA table_info(queues);").fetchall()
                }
                for col_name, col_ddl in (
                    ("default_rerun_on_contention", "INTEGER NOT NULL DEFAULT 0"),
                    ("preempt_priority_margin", "INTEGER NOT NULL DEFAULT 5"),
                ):
                    if col_name not in existing_queue_cols:
                        try:
                            tx.execute(f"ALTER TABLE queues ADD COLUMN {col_name} {col_ddl};")
                        except sqlite3.OperationalError as exc:
                            if "duplicate column name" not in str(exc).lower():
                                raise
                tx.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_dedupe_key ON jobs(dedupe_key);"
                )
                tx.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_owner_state ON jobs(owner, state);"
                )
                tx.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_uncompacted_terminal "
                    "ON jobs(finished_at) WHERE compacted_at IS NULL AND finished_at IS NOT NULL;"
                )
                tx.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_queue_finished "
                    "ON jobs(queue, finished_at DESC, job_id DESC);"
                )
                for q in defaults:
                    tx.execute(
                        """
                        INSERT OR IGNORE INTO queues (
                            name, paused, max_concurrent, aging_half_life_sec,
                            bopf_max_jumps, default_quiesce, default_core_tier,
                            coexec_cpu_during_gpu_decode, coexec_cpu_during_gpu_prefill,
                            coexec_ane_light_during_gpu, default_rerun_on_contention,
                            preempt_priority_margin, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            q.name,
                            int(q.paused),
                            q.max_concurrent,
                            q.aging_half_life_sec,
                            q.bopf_max_jumps,
                            str(q.default_quiesce),
                            str(q.default_core_tier),
                            q.coexec_cpu_during_gpu_decode,
                            q.coexec_cpu_during_gpu_prefill,
                            q.coexec_ane_light_during_gpu,
                            int(q.default_rerun_on_contention),
                            int(q.preempt_priority_margin),
                            q.updated_at,
                        ),
                    )

    @contextmanager
    def _write_tx(self, *, job_changes: bool = False) -> Iterator[sqlite3.Connection]:
        pre_conn = None if self._is_memory else self._get_conn()
        notify_job_change = False
        with self._lock:
            conn = self._get_conn() if pre_conn is None else pre_conn
            outermost = self._tx_depth == 0
            if outermost:
                self._track_jobs = False
                before = conn.total_changes
                max_attempts = 12
                begin_deadline = time.monotonic() + _SQLITE_RETRY_BUDGET_SEC
                for attempt in range(max_attempts):
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        break
                    except sqlite3.OperationalError as exc:
                        if (
                            _is_busy_error(exc)
                            and attempt + 1 < max_attempts
                            and time.monotonic() < begin_deadline
                        ):
                            time.sleep(min(0.05, 0.004 * (attempt + 1)))
                            continue
                        raise
            self._track_jobs |= job_changes
            self._tx_depth += 1
            try:
                yield conn
            except BaseException:
                self._tx_depth -= 1
                if outermost:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                raise
            else:
                self._tx_depth -= 1
                if outermost:
                    max_commit_attempts = 12
                    commit_deadline = min(
                        begin_deadline + 5.0,
                        time.monotonic() + _SQLITE_RETRY_BUDGET_SEC,
                    )
                    for attempt in range(max_commit_attempts):
                        try:
                            conn.execute("COMMIT;")
                            if self._track_jobs and conn.total_changes != before:
                                notify_job_change = True
                            break
                        except sqlite3.OperationalError as exc:
                            if (
                                _is_busy_error(exc)
                                and attempt + 1 < max_commit_attempts
                                and time.monotonic() < commit_deadline
                            ):
                                time.sleep(min(0.05, 0.004 * (attempt + 1)))
                                continue
                            try:
                                conn.execute("ROLLBACK;")
                            except sqlite3.Error:
                                pass
                            raise
                        except BaseException:
                            try:
                                conn.execute("ROLLBACK;")
                            except sqlite3.Error:
                                pass
                            raise
        if notify_job_change:
            with self._job_change:
                self._job_generation += 1
                self._job_change.notify_all()

    def _read_execute(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
    ) -> list[sqlite3.Row]:
        max_attempts = 8
        deadline = time.monotonic() + _SQLITE_RETRY_BUDGET_SEC
        for attempt in range(max_attempts):
            try:
                if self._is_memory:
                    with self._lock:
                        cur = self._get_conn().execute(sql, params)
                        try:
                            return cur.fetchall()
                        finally:
                            cur.close()
                cur = self._get_conn().execute(sql, params)
                try:
                    return cur.fetchall()
                finally:
                    cur.close()
            except sqlite3.OperationalError as exc:
                if (
                    _is_busy_error(exc)
                    and attempt + 1 < max_attempts
                    and time.monotonic() < deadline
                ):
                    time.sleep(min(0.04, 0.003 * (attempt + 1)))
                    continue
                raise
        return []  # pragma: no cover

    # ------------------------------------------------------------------
    # Row Deserializers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> NodeRecord:
        row_keys = set(row.keys())
        raw_since = row["reserved_strict_since"] if "reserved_strict_since" in row_keys else None
        raw_yield_until = row["strict_yield_until"] if "strict_yield_until" in row_keys else None
        raw_yield_job = row["strict_yield_job_id"] if "strict_yield_job_id" in row_keys else None
        raw_settling_since = (
            row["strict_settling_since"] if "strict_settling_since" in row_keys else None
        )
        raw_settling_job = (
            row["strict_settling_job_id"] if "strict_settling_job_id" in row_keys else None
        )
        return NodeRecord(
            node_id=str(row["node_id"]),
            caps=NodeCapabilities.from_dict(json.loads(row["caps_json"])),
            telemetry=NodeTelemetry.from_dict(json.loads(row["telemetry_json"])),
            config=NodeConfig.from_dict(json.loads(row["config_json"])),
            status=str(row["status"]),
            registered_at=float(row["registered_at"]),
            last_heartbeat_at=float(row["last_heartbeat_at"]),
            reserved_strict_job_id=row["reserved_strict_job_id"],
            reserved_strict_since=(float(raw_since) if raw_since is not None else None),
            strict_yield_until=(
                float(raw_yield_until) if raw_yield_until is not None else None
            ),
            strict_yield_job_id=raw_yield_job,
            strict_settling_since=(
                float(raw_settling_since) if raw_settling_since is not None else None
            ),
            strict_settling_job_id=raw_settling_job,
        )

    @staticmethod
    def _row_to_queue(row: sqlite3.Row) -> QueueConfig:
        row_keys = set(row.keys())
        raw_rerun = (
            row["default_rerun_on_contention"]
            if "default_rerun_on_contention" in row_keys and row["default_rerun_on_contention"] is not None
            else 0
        )
        raw_margin = (
            row["preempt_priority_margin"]
            if "preempt_priority_margin" in row_keys and row["preempt_priority_margin"] is not None
            else 5
        )
        return QueueConfig(
            name=str(row["name"]),
            paused=bool(row["paused"]),
            max_concurrent=int(row["max_concurrent"]),
            aging_half_life_sec=float(row["aging_half_life_sec"]),
            bopf_max_jumps=int(row["bopf_max_jumps"]),
            default_quiesce=QuiesceMode(str(row["default_quiesce"])),
            default_core_tier=CoreTier(str(row["default_core_tier"])),
            coexec_cpu_during_gpu_decode=int(row["coexec_cpu_during_gpu_decode"]),
            coexec_cpu_during_gpu_prefill=int(row["coexec_cpu_during_gpu_prefill"]),
            coexec_ane_light_during_gpu=int(row["coexec_ane_light_during_gpu"]),
            default_rerun_on_contention=int(raw_rerun),
            preempt_priority_margin=int(raw_margin),
            updated_at=float(row["updated_at"]),
        )

    @staticmethod
    def _row_to_owner(row: sqlite3.Row) -> OwnerConfig:
        return OwnerConfig(
            owner=str(row["owner"]),
            priority_offset=int(row["priority_offset"]),
            weight=float(row["weight"]),
            updated_at=float(row["updated_at"]),
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        spec = JobSpec.from_dict(json.loads(row["spec_json"]))
        receipt = json.loads(row["receipt_json"]) if row["receipt_json"] else None
        artifact_ids = json.loads(row["artifact_ids_json"]) if row["artifact_ids_json"] else []
        row_keys = set(row.keys())
        raw_last_output = row["last_output_at"] if "last_output_at" in row_keys else None
        raw_last_line = row["last_log_line"] if "last_log_line" in row_keys else None
        raw_phase = row["phase"] if "phase" in row_keys else None
        raw_paused_since = row["paused_since"] if "paused_since" in row_keys else None
        raw_paused_sec = row["paused_sec"] if "paused_sec" in row_keys else None
        raw_paused_count = row["paused_count"] if "paused_count" in row_keys else None
        raw_last_probe = row["last_probe_at"] if "last_probe_at" in row_keys else None
        raw_contended = (
            bool(row["contended_midrun"])
            if "contended_midrun" in row_keys and row["contended_midrun"] is not None
            else False
        )
        raw_prior_json = (
            row["prior_receipts_json"]
            if "prior_receipts_json" in row_keys and row["prior_receipts_json"]
            else "[]"
        )
        try:
            parsed_prior = json.loads(raw_prior_json)
            prior_receipts = (
                [dict(r) for r in parsed_prior if isinstance(r, Mapping)]
                if isinstance(parsed_prior, list)
                else []
            )
        except (TypeError, ValueError):
            prior_receipts = []
        raw_preempt_req = (
            bool(row["preempt_requested"])
            if "preempt_requested" in row_keys and row["preempt_requested"] is not None
            else False
        )
        raw_preempted_by = row["preempted_by"] if "preempted_by" in row_keys else None
        raw_pause_req = (
            bool(row["pause_requested"])
            if "pause_requested" in row_keys and row["pause_requested"] is not None
            else False
        )
        raw_paused = (
            bool(row["paused"])
            if "paused" in row_keys and row["paused"] is not None
            else False
        )
        raw_paused_gpu_uma = (
            row["paused_gpu_uma_mib"]
            if "paused_gpu_uma_mib" in row_keys and row["paused_gpu_uma_mib"] is not None
            else 0.0
        )
        return JobRecord(
            job_id=str(row["job_id"]),
            spec=spec,
            state=JobState(str(row["state"])),
            created_at=float(row["created_at"]),
            enqueued_at=float(row["enqueued_at"]),
            started_at=float(row["started_at"]) if row["started_at"] is not None else None,
            finished_at=float(row["finished_at"]) if row["finished_at"] is not None else None,
            not_before=float(row["not_before"]) if row["not_before"] is not None else None,
            node_id=row["node_id"],
            fencing_token=int(row["fencing_token"]),
            lease_expires_at=(
                float(row["lease_expires_at"]) if row["lease_expires_at"] is not None else None
            ),
            cancel_requested=bool(row["cancel_requested"]),
            attempts=int(row["attempts"]),
            jumps_suffered=int(row["jumps_suffered"]),
            exit_code=row["exit_code"],
            failure_reason=row["failure_reason"],
            receipt=receipt,
            artifact_ids=list(artifact_ids),
            last_output_at=(
                float(raw_last_output) if raw_last_output is not None else None
            ),
            last_log_line=str(raw_last_line) if raw_last_line is not None else None,
            phase=str(raw_phase) if raw_phase is not None else None,
            paused_since=(
                float(raw_paused_since) if raw_paused_since is not None else None
            ),
            paused_sec=max(0.0, float(raw_paused_sec)) if raw_paused_sec is not None else 0.0,
            paused_count=max(0, int(raw_paused_count)) if raw_paused_count is not None else 0,
            last_probe_at=(
                float(raw_last_probe) if raw_last_probe is not None else None
            ),
            contended_midrun=raw_contended,
            prior_receipts=prior_receipts,
            preempt_requested=raw_preempt_req,
            preempted_by=str(raw_preempted_by) if raw_preempted_by is not None else None,
            pause_requested=raw_pause_req,
            paused=raw_paused,
            paused_gpu_uma_mib=max(0.0, float(raw_paused_gpu_uma)),
        )

    # ------------------------------------------------------------------
    # Node Operations
    # ------------------------------------------------------------------

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
        now: float | None = None,
    ) -> NodeRecord:
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValidationError("node_id must be a non-empty string")
        ts = float(now if now is not None else time.time())
        if config is not None:
            config.validate()

        with self._write_tx() as tx:
            existing_row = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if existing_row is not None:
                existing = self._row_to_node(existing_row)
                final_cfg = (
                    _merge_reregister_node_config(existing.config, config)
                    if config is not None
                    else existing.config
                )
                final_tel = telemetry if telemetry is not None else existing.telemetry
                registered_at = existing.registered_at
                reserved_id = existing.reserved_strict_job_id
                reserved_since = existing.reserved_strict_since
                yield_until = existing.strict_yield_until
                yield_job_id = existing.strict_yield_job_id
                # Reset settling timestamp on (re-)registration so a restarted agent
                # never inherits stale pre-restart settling state (fs-7ylq P1-2).
                settling_since = None
                settling_job_id = None
            else:
                final_cfg = config if config is not None else NodeConfig()
                final_cfg.validate()
                final_tel = telemetry if telemetry is not None else NodeTelemetry()
                registered_at = ts
                reserved_id = None
                reserved_since = None
                yield_until = None
                yield_job_id = None
                settling_since = None
                settling_job_id = None

            tx.execute(
                """
                INSERT INTO nodes (
                    node_id, status, caps_json, telemetry_json, config_json,
                    registered_at, last_heartbeat_at, reserved_strict_job_id,
                    reserved_strict_since, strict_yield_until, strict_yield_job_id,
                    strict_settling_since, strict_settling_job_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    status = excluded.status,
                    caps_json = excluded.caps_json,
                    telemetry_json = excluded.telemetry_json,
                    config_json = excluded.config_json,
                    last_heartbeat_at = excluded.last_heartbeat_at,
                    reserved_strict_job_id = excluded.reserved_strict_job_id,
                    reserved_strict_since = excluded.reserved_strict_since,
                    strict_yield_until = excluded.strict_yield_until,
                    strict_yield_job_id = excluded.strict_yield_job_id,
                    strict_settling_since = excluded.strict_settling_since,
                    strict_settling_job_id = excluded.strict_settling_job_id
                """,
                (
                    node_id,
                    "online",
                    json.dumps(caps.to_dict(), sort_keys=True),
                    json.dumps(final_tel.to_dict(), sort_keys=True),
                    json.dumps(final_cfg.to_dict(), sort_keys=True),
                    registered_at,
                    ts,
                    reserved_id,
                    reserved_since,
                    yield_until,
                    yield_job_id,
                    settling_since,
                    settling_job_id,
                ),
            )
            row = tx.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            assert row is not None
            return self._row_to_node(row)

    def heartbeat_node(
        self,
        node_id: str,
        telemetry: NodeTelemetry,
        *,
        now: float | None = None,
    ) -> NodeRecord:
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            existing = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if existing is None:
                raise NotFoundError(f"node {node_id!r} not found")
            node_before = self._row_to_node(existing)
            new_res_id = node_before.reserved_strict_job_id
            new_res_since = node_before.reserved_strict_since
            new_settling_since = node_before.strict_settling_since
            new_settling_job = node_before.strict_settling_job_id
            new_yield_until = node_before.strict_yield_until
            new_yield_job = node_before.strict_yield_job_id
            if new_res_id is not None:
                if new_settling_job is not None and new_settling_job != new_res_id:
                    new_settling_since = None
                    new_settling_job = None
                active_cnt = int(telemetry.active_jobs) if telemetry.active_jobs is not None else 0
                if active_cnt == 0 and new_settling_since is None:
                    new_settling_since = ts
                    new_settling_job = new_res_id
                max_idle = float(node_before.config.strict_reserve_max_idle_sec)
                yield_sec = float(node_before.config.strict_reserve_yield_sec)
                if (
                    telemetry.burden_state == BurdenState.CONTENDED_EXTERNAL
                    and new_settling_since is not None
                    and max_idle > 0.0
                    and (ts - float(new_settling_since)) >= max_idle - 1e-6
                ):
                    cleared_jid = new_res_id
                    new_res_id = None
                    new_res_since = None
                    new_settling_since = None
                    new_settling_job = None
                    if yield_sec > 0.0:
                        new_yield_until = ts + yield_sec
                        new_yield_job = cleared_jid
            tx.execute(
                """
                UPDATE nodes
                SET telemetry_json = ?,
                    last_heartbeat_at = ?,
                    status = 'online',
                    reserved_strict_job_id = ?,
                    reserved_strict_since = ?,
                    strict_settling_since = ?,
                    strict_settling_job_id = ?,
                    strict_yield_until = ?,
                    strict_yield_job_id = ?
                WHERE node_id = ?
                """,
                (
                    json.dumps(telemetry.to_dict(), sort_keys=True),
                    ts,
                    new_res_id,
                    new_res_since,
                    new_settling_since,
                    new_settling_job,
                    new_yield_until,
                    new_yield_job,
                    node_id,
                ),
            )
            row = tx.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            assert row is not None
            return self._row_to_node(row)

    def update_node_config(
        self,
        node_id: str,
        updates: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> NodeRecord:
        del now
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _UPDATABLE_NODE_FIELDS
        if unknown:
            raise ValidationError(f"unsupported node config fields: {sorted(unknown)}")

        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"node {node_id!r} not found")
            node = self._row_to_node(row)

            new_status = node.status
            cfg_dict = node.config.to_dict()
            for key, val in updates.items():
                if key == "status":
                    if not isinstance(val, str) or val not in VALID_NODE_STATUSES:
                        raise ValidationError(f"invalid node status {val!r}")
                    new_status = val
                else:
                    cfg_dict[key] = val

            new_cfg = NodeConfig.from_dict(cfg_dict)
            new_cfg.validate()
            tx.execute(
                "UPDATE nodes SET config_json = ?, status = ? WHERE node_id = ?",
                (json.dumps(new_cfg.to_dict(), sort_keys=True), new_status, node_id),
            )
            updated = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            assert updated is not None
            return self._row_to_node(updated)

    def list_nodes(
        self,
        *,
        stale_after_sec: float | None = None,
        now: float | None = None,
    ) -> list[NodeRecord]:
        rows = self._read_execute("SELECT * FROM nodes ORDER BY node_id ASC")
        nodes = [self._row_to_node(r) for r in rows]
        if stale_after_sec is not None:
            ts = float(now if now is not None else time.time())
            for n in nodes:
                if n.status == "online" and (ts - n.last_heartbeat_at) > stale_after_sec:
                    n.status = "stale"
        return nodes

    def get_node(self, node_id: str) -> NodeRecord:
        rows = self._read_execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,))
        if not rows:
            raise NotFoundError(f"node {node_id!r} not found")
        return self._row_to_node(rows[0])

    # ------------------------------------------------------------------
    # Queue Operations
    # ------------------------------------------------------------------

    def upsert_queue(
        self,
        config: QueueConfig,
        *,
        now: float | None = None,
    ) -> QueueConfig:
        config.validate()
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO queues (
                    name, paused, max_concurrent, aging_half_life_sec,
                    bopf_max_jumps, default_quiesce, default_core_tier,
                    coexec_cpu_during_gpu_decode, coexec_cpu_during_gpu_prefill,
                    coexec_ane_light_during_gpu, default_rerun_on_contention,
                    preempt_priority_margin, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    paused = excluded.paused,
                    max_concurrent = excluded.max_concurrent,
                    aging_half_life_sec = excluded.aging_half_life_sec,
                    bopf_max_jumps = excluded.bopf_max_jumps,
                    default_quiesce = excluded.default_quiesce,
                    default_core_tier = excluded.default_core_tier,
                    coexec_cpu_during_gpu_decode = excluded.coexec_cpu_during_gpu_decode,
                    coexec_cpu_during_gpu_prefill = excluded.coexec_cpu_during_gpu_prefill,
                    coexec_ane_light_during_gpu = excluded.coexec_ane_light_during_gpu,
                    default_rerun_on_contention = excluded.default_rerun_on_contention,
                    preempt_priority_margin = excluded.preempt_priority_margin,
                    updated_at = excluded.updated_at
                """,
                (
                    config.name,
                    int(config.paused),
                    config.max_concurrent,
                    float(config.aging_half_life_sec),
                    int(config.bopf_max_jumps),
                    str(config.default_quiesce),
                    str(config.default_core_tier),
                    int(config.coexec_cpu_during_gpu_decode),
                    int(config.coexec_cpu_during_gpu_prefill),
                    int(config.coexec_ane_light_during_gpu),
                    int(config.default_rerun_on_contention),
                    int(config.preempt_priority_margin),
                    ts,
                ),
            )
            row = tx.execute("SELECT * FROM queues WHERE name = ?", (config.name,)).fetchone()
            assert row is not None
            return self._row_to_queue(row)

    def update_queue(
        self,
        name: str,
        updates: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> QueueConfig:
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _UPDATABLE_QUEUE_FIELDS
        if unknown:
            raise ValidationError(f"unsupported queue fields: {sorted(unknown)}")
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM queues WHERE name = ?", (name,)).fetchone()
            if row is None:
                raise NotFoundError(f"queue {name!r} not found")
            current = self._row_to_queue(row).to_dict()
            current.update(updates)
            new_cfg = QueueConfig.from_dict(current)
            new_cfg.validate()
            return self.upsert_queue(new_cfg, now=ts)

    def list_queues(self) -> list[QueueConfig]:
        rows = self._read_execute("SELECT * FROM queues ORDER BY name ASC")
        return [self._row_to_queue(r) for r in rows]

    def get_queue(self, name: str) -> QueueConfig:
        rows = self._read_execute("SELECT * FROM queues WHERE name = ?", (name,))
        if not rows:
            raise NotFoundError(f"queue {name!r} not found")
        return self._row_to_queue(rows[0])

    # ------------------------------------------------------------------
    # Owner Priority & Fair-Share Operations (fs-yard)
    # ------------------------------------------------------------------

    def upsert_owner(
        self,
        config: OwnerConfig,
        *,
        now: float | None = None,
    ) -> OwnerConfig:
        config.validate()
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO owners (owner, priority_offset, weight, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(owner) DO UPDATE SET
                    priority_offset = excluded.priority_offset,
                    weight = excluded.weight,
                    updated_at = excluded.updated_at
                """,
                (config.owner, int(config.priority_offset), float(config.weight), ts),
            )
            row = tx.execute("SELECT * FROM owners WHERE owner = ?", (config.owner,)).fetchone()
            assert row is not None
            return self._row_to_owner(row)

    def update_owner(
        self,
        owner: str,
        updates: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> OwnerConfig:
        cleaned_owner = sanitize_owner(owner)
        if not cleaned_owner:
            raise ValidationError("owner must be a non-empty sanitized identifier")
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _UPDATABLE_OWNER_FIELDS
        if unknown:
            raise ValidationError(f"unsupported owner fields: {sorted(unknown)}")
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM owners WHERE owner = ?", (cleaned_owner,)).fetchone()
            current = (
                self._row_to_owner(row).to_dict()
                if row is not None
                else OwnerConfig(owner=cleaned_owner).to_dict()
            )
            current.update(updates)
            cfg = OwnerConfig.from_dict(current)
            return self.upsert_owner(cfg, now=ts)

    def list_owners(self) -> list[OwnerConfig]:
        rows = self._read_execute("SELECT * FROM owners ORDER BY owner ASC")
        return [self._row_to_owner(r) for r in rows]

    def get_owner(self, owner: str) -> OwnerConfig:
        cleaned_owner = sanitize_owner(owner)
        rows = self._read_execute("SELECT * FROM owners WHERE owner = ?", (cleaned_owner,))
        if not rows:
            raise NotFoundError(f"owner {owner!r} not found")
        return self._row_to_owner(rows[0])

    @staticmethod
    def _aggregate_owner_usage(
        rows: Sequence[sqlite3.Row],
        now: float,
        cutoff: float,
    ) -> dict[str, float]:
        usage: dict[str, float] = {}
        for r in rows:
            ow = str(r["owner"] or "").strip()
            if not ow:
                continue
            start_ts = float(r["started_at"])
            end_ts = float(r["finished_at"]) if r["finished_at"] is not None else float(now)
            eff_start = max(start_ts, cutoff)
            dur = max(0.0, end_ts - eff_start)
            usage[ow] = usage.get(ow, 0.0) + dur
        return usage

    @classmethod
    def _compute_owner_usage_locked(
        cls,
        conn: sqlite3.Connection,
        now: float,
        window_sec: float = 3600.0,
    ) -> dict[str, float]:
        """Compute recent executed + active runtime seconds per owner for weighted fair-share."""
        cutoff = float(now) - max(60.0, float(window_sec))
        rows = conn.execute(
            """
            SELECT owner, state, started_at, finished_at
            FROM jobs
            WHERE owner != ''
              AND started_at IS NOT NULL
              AND (state = ? OR (finished_at IS NOT NULL AND finished_at >= ?))
            """,
            (str(JobState.RUNNING), cutoff),
        ).fetchall()
        return cls._aggregate_owner_usage(rows, float(now), cutoff)

    def _compute_owner_usage_readonly(
        self,
        now: float,
        window_sec: float = 3600.0,
    ) -> dict[str, float]:
        """Read-only owner usage rollup using pooled/retried ``_read_execute``."""
        cutoff = float(now) - max(60.0, float(window_sec))
        rows = self._read_execute(
            """
            SELECT owner, state, started_at, finished_at
            FROM jobs
            WHERE owner != ''
              AND started_at IS NOT NULL
              AND (state = ? OR (finished_at IS NOT NULL AND finished_at >= ?))
            """,
            (str(JobState.RUNNING), cutoff),
        )
        return self._aggregate_owner_usage(rows, float(now), cutoff)

    # ------------------------------------------------------------------
    # Job Lifecycle, Leasing, Fencing, BoPF Jumps, DAG Propagation
    # ------------------------------------------------------------------

    def _ensure_queue_exists_locked(
        self,
        tx: sqlite3.Connection,
        queue_name: str,
        workload_class: Any,
        now: float,
    ) -> None:
        default_conc = 4 if workload_class in CPU_WORKLOAD_CLASSES else 1
        tx.execute(
            """
            INSERT OR IGNORE INTO queues (
                name, paused, max_concurrent, aging_half_life_sec,
                bopf_max_jumps, default_quiesce, default_core_tier,
                coexec_cpu_during_gpu_decode, coexec_cpu_during_gpu_prefill,
                coexec_ane_light_during_gpu, default_rerun_on_contention,
                preempt_priority_margin, updated_at
            ) VALUES (?, 0, ?, 600.0, 4, 'none', 'auto', 0, 2, 1, 0, 5, ?)
            """,
            (queue_name, default_conc, now),
        )

    @staticmethod
    def _estimate_mem_gb_from_rows(
        rows: list[sqlite3.Row],
        label: str | None,
        *,
        cmd_signature: str | None = None,
        queue: str = "",
        limit: int = _MEM_CALIBRATION_SAMPLE_LIMIT,
        safety_factor: float = _MEM_CALIBRATION_SAFETY_FACTOR,
    ) -> tuple[float, float, int] | None:
        """Return ``(calibrated_mem_gb, raw_peak_gb, sample_count)`` from historical receipt rows."""
        use_label = isinstance(label, str) and bool(label.strip())
        target_label = label.strip() if use_label else ""
        target_sig = (
            cmd_signature.strip()
            if (not use_label and isinstance(cmd_signature, str) and cmd_signature.strip())
            else ""
        )
        if not use_label and not target_sig:
            return None

        sample_limit = max(1, int(limit))
        samples_gb: list[float] = []
        for row in rows:
            row_keys = set(row.keys())
            row_state = str(row["state"]) if "state" in row_keys and row["state"] is not None else ""
            if row_state == str(JobState.CANCELLED):
                continue
            try:
                spec_d = json.loads(row["spec_json"])
            except (TypeError, ValueError):
                continue
            if not isinstance(spec_d, dict):
                continue
            if use_label:
                raw_label = spec_d.get("label")
                if not isinstance(raw_label, str) or raw_label.strip() != target_label:
                    continue
            else:
                raw_label = spec_d.get("label")
                if isinstance(raw_label, str) and raw_label.strip():
                    continue
                row_cmd = spec_d.get("cmd")
                if not isinstance(row_cmd, list):
                    continue
                if command_calibration_signature(row_cmd, queue=queue) != target_sig:
                    continue
            peak_gb = _extract_receipt_peak_phys_gb(row["receipt_json"])
            if peak_gb is None:
                continue
            # Protect p75 against early-abort dilution: skip fast-fail rows (<5s and <1 GiB)
            # such as immediate CLI/import errors before weights load.
            if row_state == str(JobState.FAILED) and peak_gb < _MEM_FAST_FAIL_MAX_PEAK_GB:
                runtime_sec: float | None = None
                if (
                    "started_at" in row_keys
                    and "finished_at" in row_keys
                    and row["started_at"] is not None
                    and row["finished_at"] is not None
                ):
                    try:
                        wall = float(row["finished_at"]) - float(row["started_at"])
                        paused_val = (
                            float(row["paused_sec"])
                            if ("paused_sec" in row_keys and row["paused_sec"] not in (None, ""))
                            else 0.0
                        )
                        if math.isfinite(wall) and wall >= 0.0 and math.isfinite(paused_val) and paused_val >= 0.0:
                            runtime_sec = max(0.0, wall - paused_val)
                    except (TypeError, ValueError):
                        runtime_sec = None
                if runtime_sec is None:
                    try:
                        rec_d = json.loads(row["receipt_json"]) if isinstance(row["receipt_json"], str) else row["receipt_json"]
                        if isinstance(rec_d, Mapping):
                            raw_dur = rec_d.get("exec_duration_sec")
                            if raw_dur is None:
                                raw_dur = rec_d.get("duration_sec")
                            if raw_dur is not None and not isinstance(raw_dur, bool):
                                d_val = float(raw_dur)
                                if math.isfinite(d_val) and d_val >= 0.0:
                                    runtime_sec = d_val
                    except (TypeError, ValueError):
                        runtime_sec = None
                if runtime_sec is not None and runtime_sec < _MEM_FAST_FAIL_MAX_SEC:
                    continue
            samples_gb.append(peak_gb)
            if len(samples_gb) >= sample_limit:
                break

        if not samples_gb:
            return None
        # Use p75 over recent valid peaks (robust to one-off noise, equals max for n=1 and
        # stays close to upper tail for n>=2), scaled by safety_factor and rounded to 0.1 GiB.
        raw_peak_gb = round(_p75_float(samples_gb), 3)
        calibrated_gb = _round_up_tenth_gb(raw_peak_gb * max(1.0, float(safety_factor)))
        return calibrated_gb, raw_peak_gb, len(samples_gb)

    def estimate_mem_gb_from_history(
        self,
        label: str | None,
        *,
        cmd: Sequence[str] | None = None,
        queue: str | None = None,
        limit: int = _MEM_CALIBRATION_SAMPLE_LIMIT,
        window_sec: float = _MEM_CALIBRATION_WINDOW_SEC,
        now: float | None = None,
    ) -> tuple[float, float, int, str] | None:
        """Estimate peak memory floor (GiB) from recent terminal ``peak_phys_footprint_mib`` receipts.

        Matches by ``(label, queue)`` first when labeled, falling back to
        ``command_calibration_signature(cmd, queue=queue)`` when unlabeled.
        Excludes ``cancelled`` runs and fast-fail (<5s, <1 GiB) ``failed`` runs to avoid
        early-abort p75 dilution.
        Returns ``(calibrated_mem_gb, raw_peak_gb, sample_count, source_tag)`` or ``None``.
        """
        ts = float(now if now is not None else time.time())
        cutoff = ts - max(0.0, float(window_sec))
        q_str = queue.strip() if isinstance(queue, str) and queue.strip() else ""
        term_ph = ",".join("?" for _ in _MEM_CALIBRATION_STATES)
        term_vals = _MEM_CALIBRATION_STATES

        if isinstance(label, str) and label.strip():
            target_label = label.strip()
            if q_str:
                rows = self._read_execute(
                    f"""
                    SELECT state, spec_json, receipt_json, started_at, finished_at, paused_sec
                    FROM jobs
                    WHERE queue = ?
                      AND finished_at IS NOT NULL
                      AND finished_at >= ?
                      AND state IN ({term_ph})
                      AND receipt_json IS NOT NULL
                      AND TRIM(COALESCE(json_extract(spec_json, '$.label'), '')) = ?
                    ORDER BY finished_at DESC, job_id DESC
                    LIMIT 200
                    """,
                    (q_str, cutoff, *term_vals, target_label),
                )
            else:
                rows = self._read_execute(
                    f"""
                    SELECT state, spec_json, receipt_json, started_at, finished_at, paused_sec
                    FROM jobs
                    WHERE finished_at IS NOT NULL
                      AND finished_at >= ?
                      AND state IN ({term_ph})
                      AND receipt_json IS NOT NULL
                      AND TRIM(COALESCE(json_extract(spec_json, '$.label'), '')) = ?
                    ORDER BY finished_at DESC, job_id DESC
                    LIMIT 200
                    """,
                    (cutoff, *term_vals, target_label),
                )
            est = self._estimate_mem_gb_from_rows(
                rows,
                target_label,
                queue=q_str,
                limit=limit,
            )
            if est is None:
                return None
            cal_gb, raw_peak_gb, count = est
            return cal_gb, raw_peak_gb, count, f"label:{target_label[:64]}"

        if cmd:
            sig = command_calibration_signature(cmd, queue=q_str)
            if sig is None:
                return None
            if q_str:
                rows = self._read_execute(
                    f"""
                    SELECT state, spec_json, receipt_json, started_at, finished_at, paused_sec
                    FROM jobs
                    WHERE queue = ?
                      AND finished_at IS NOT NULL
                      AND finished_at >= ?
                      AND state IN ({term_ph})
                      AND receipt_json IS NOT NULL
                      AND TRIM(COALESCE(json_extract(spec_json, '$.label'), '')) = ''
                    ORDER BY finished_at DESC, job_id DESC
                    LIMIT 200
                    """,
                    (q_str, cutoff, *term_vals),
                )
            else:
                rows = self._read_execute(
                    f"""
                    SELECT state, spec_json, receipt_json, started_at, finished_at, paused_sec
                    FROM jobs
                    WHERE finished_at IS NOT NULL
                      AND finished_at >= ?
                      AND state IN ({term_ph})
                      AND receipt_json IS NOT NULL
                      AND TRIM(COALESCE(json_extract(spec_json, '$.label'), '')) = ''
                    ORDER BY finished_at DESC, job_id DESC
                    LIMIT 200
                    """,
                    (cutoff, *term_vals),
                )
            est = self._estimate_mem_gb_from_rows(
                rows,
                None,
                cmd_signature=sig,
                queue=q_str,
                limit=limit,
            )
            if est is None:
                return None
            cal_gb, raw_peak_gb, count = est
            return cal_gb, raw_peak_gb, count, f"cmd:{sig[:96]}"

        return None

    def _calibrate_mem_gb_readonly(
        self,
        spec: JobSpec,
        *,
        now: float,
    ) -> tuple[float, float, int, str] | None:
        """Read-only history lookup for effective ``mem_gb`` floor run outside ``_write_tx``."""
        return self.estimate_mem_gb_from_history(
            spec.label if spec.label.strip() else None,
            cmd=spec.cmd,
            queue=spec.queue,
            now=now,
        )

    @staticmethod
    def _max_eligible_node_uma_cap(
        nodes: Sequence[NodeRecord],
        spec: JobSpec,
        declared_mem_gb: float,
        *,
        hist_peak_gb: float | None = None,
        policy: SchedulingPolicy | None = None,
    ) -> float | None:
        """Return max registered eligible node UMA cap (GiB) that physically fits ``hist_peak_gb``.

        Inspects ALL registered nodes matching ``spec``'s capabilities (not only currently online
        nodes) so a temporarily offline larger node (e.g. 48 GiB M4 Pro) never causes a workload
        to be capped down onto a smaller sibling node (e.g. 24 GiB M5). Also enforces the
        physical-RAM fit guard ``hist_peak_gb <= node.caps.mem_gb`` so a workload that historically
        peaked above a node's physical RAM is never capped onto that node.
        """
        if hist_peak_gb is None or not math.isfinite(float(hist_peak_gb)) or float(hist_peak_gb) <= 0.0:
            return None
        peak_gb = float(hist_peak_gb)
        sched: SchedulingPolicy = policy if policy is not None else BoPFAgedSJFPolicy()
        probe_spec = JobSpec.from_dict(spec.to_dict())
        probe_spec.mem_gb = float(declared_mem_gb)
        probe_job = JobRecord(job_id="__mem_cap_probe__", spec=probe_spec)

        eligible_caps: list[float] = []
        for node in nodes:
            node_mem = float(node.caps.mem_gb)
            uma_frac = float(node.config.max_uma_fraction)
            if not (math.isfinite(node_mem) and node_mem > 0.0 and math.isfinite(uma_frac) and uma_frac > 0.0):
                continue
            if peak_gb > node_mem + 1e-9:
                continue
            cap_gb = node_mem * uma_frac
            ok, _ = sched.matches_capabilities(node, probe_job)
            if ok:
                eligible_caps.append(cap_gb)
        if not eligible_caps:
            return None
        return round(math.floor(max(eligible_caps) * 10.0 + 1e-9) / 10.0, 1)

    def _max_eligible_node_uma_cap_locked(
        self,
        tx: sqlite3.Connection,
        spec: JobSpec,
        declared_mem_gb: float,
        *,
        hist_peak_gb: float | None = None,
        policy: SchedulingPolicy | None = None,
    ) -> float | None:
        node_rows = tx.execute("SELECT * FROM nodes").fetchall()
        if not node_rows:
            return None
        all_nodes = [self._row_to_node(r) for r in node_rows]
        return self._max_eligible_node_uma_cap(
            all_nodes,
            spec,
            declared_mem_gb,
            hist_peak_gb=hist_peak_gb,
            policy=policy,
        )

    @classmethod
    def _apply_calibrated_mem_caps(
        cls,
        jobs: Sequence[JobRecord],
        nodes: Sequence[NodeRecord],
        policy: SchedulingPolicy,
    ) -> list[JobRecord]:
        """Apply in-memory anti-deadlock UMA cap on auto-calibrated ``mem_gb`` floors.

        Handles jobs calibrated before nodes registered (without mutating persisted
        ``spec_json``): caps an auto-calibrated floor at the largest registered eligible
        node's UMA cap iff ``hist_peak_gb <= node.caps.mem_gb`` and
        ``mem_gb_declared <= max_cap``. Explicit user ``mem_gb_declared > node_uma_cap``
        rejections and peaks exceeding physical RAM on all eligible nodes remain unchanged.
        """
        if not nodes:
            return list(jobs)
        out: list[JobRecord] = []
        for job in jobs:
            if not job.spec.mem_gb_calibrated_from:
                out.append(job)
                continue
            hist_peak_gb = _parse_calibrated_peak_gb(job.spec.mem_gb_calibrated_from)
            if hist_peak_gb is None:
                out.append(job)
                continue
            declared = (
                float(job.spec.mem_gb_declared)
                if job.spec.mem_gb_declared is not None
                else float(job.spec.mem_gb)
            )
            max_cap = cls._max_eligible_node_uma_cap(
                nodes,
                job.spec,
                declared,
                hist_peak_gb=hist_peak_gb,
                policy=policy,
            )
            if (
                max_cap is not None
                and declared <= max_cap + 1e-9
                and float(job.spec.mem_gb) > max_cap + 1e-9
            ):
                capped_spec = JobSpec.from_dict(job.spec.to_dict())
                capped_spec.mem_gb = max(declared, max_cap)
                capped_job = JobRecord.from_dict({**job.to_dict(), "spec": capped_spec.to_dict()})
                out.append(capped_job)
            else:
                out.append(job)
        return out

    @staticmethod
    def _estimate_duration_with_count_from_rows(
        rows: list[sqlite3.Row],
        label: str | None,
        chip_family: str | None = None,
        limit: int = 10,
        *,
        cmd_signature: str | None = None,
        queue: str = "",
        min_samples: int = 1,
    ) -> tuple[float, int] | None:
        use_label = isinstance(label, str) and bool(label.strip())
        target_label = label.strip() if use_label else ""
        target_sig = (
            cmd_signature.strip()
            if (not use_label and isinstance(cmd_signature, str) and cmd_signature.strip())
            else ""
        )
        if not use_label and not target_sig:
            return None
        target_chip = (
            chip_family.strip().lower()
            if isinstance(chip_family, str) and chip_family.strip()
            else None
        )
        sample_limit = max(1, int(limit))
        chip_samples: list[float] = []
        all_samples: list[float] = []

        for row in rows:
            try:
                spec_d = json.loads(row["spec_json"])
            except (TypeError, ValueError):
                continue
            if not isinstance(spec_d, dict):
                continue
            if use_label:
                raw_label = spec_d.get("label")
                if not isinstance(raw_label, str) or raw_label.strip() != target_label:
                    continue
            else:
                raw_label = spec_d.get("label")
                if isinstance(raw_label, str) and raw_label.strip():
                    continue
                row_cmd = spec_d.get("cmd")
                if not isinstance(row_cmd, list):
                    continue
                if command_calibration_signature(row_cmd, queue=queue) != target_sig:
                    continue
            started = row["started_at"]
            finished = row["finished_at"]
            if started is None or finished is None:
                continue
            row_keys = set(row.keys())
            raw_paused = row["paused_sec"] if "paused_sec" in row_keys else None
            try:
                raw_wall = float(finished) - float(started)
                paused_s = float(raw_paused if raw_paused not in (None, "") else 0.0)
            except (TypeError, ValueError):
                continue
            if (
                not math.isfinite(raw_wall)
                or raw_wall < 0.0
                or not math.isfinite(paused_s)
                or paused_s < 0.0
            ):
                continue
            dur = max(0.0, raw_wall - paused_s)
            if not math.isfinite(dur):
                continue
            clamped = min(86400.0, max(1.0, dur))
            if len(all_samples) < sample_limit:
                all_samples.append(clamped)
            if target_chip is not None and len(chip_samples) < sample_limit:
                caps_raw = row["caps_json"]
                if caps_raw:
                    try:
                        caps_d = json.loads(caps_raw)
                        raw_chip = (
                            caps_d.get("chip_family") if isinstance(caps_d, dict) else None
                        )
                        row_chip = raw_chip.strip().lower() if isinstance(raw_chip, str) else ""
                    except (TypeError, ValueError):
                        row_chip = ""
                    if row_chip == target_chip:
                        chip_samples.append(clamped)
            if len(all_samples) >= sample_limit and (
                target_chip is None or len(chip_samples) >= sample_limit
            ):
                break

        needed = max(1, int(min_samples))
        if target_chip is not None and len(chip_samples) >= max(2, needed):
            chosen = chip_samples
        elif len(all_samples) >= needed:
            chosen = all_samples
        else:
            return None
        med = _median_float(chosen)
        return round(min(86400.0, max(1.0, med)), 3), len(chosen)

    @staticmethod
    def _estimate_duration_from_rows(
        rows: list[sqlite3.Row],
        label: str | None,
        chip_family: str | None = None,
        limit: int = 10,
        *,
        cmd_signature: str | None = None,
        queue: str = "",
        min_samples: int = 1,
    ) -> float | None:
        res = StateStore._estimate_duration_with_count_from_rows(
            rows,
            label,
            chip_family=chip_family,
            limit=limit,
            cmd_signature=cmd_signature,
            queue=queue,
            min_samples=min_samples,
        )
        return res[0] if res is not None else None

    def estimate_duration_from_history(
        self,
        label: str | None,
        chip_family: str | None = None,
        limit: int = 10,
        *,
        cmd: Sequence[str] | None = None,
        queue: str | None = None,
    ) -> float | None:
        """Estimate job runtime from recent succeeded jobs with matching ``label`` or command signature.

        Prefers samples executed on ``chip_family`` when at least 2 matching samples
        exist; otherwise falls back to recent succeeded runs across any chip. When
        ``label`` is empty and ``cmd`` is given, falls back to a sanitized command
        signature requiring at least 2 matching unlabeled runs. Returns median active
        duration clamped to ``[1.0, 86400.0]`` or ``None``.
        """
        if isinstance(label, str) and label.strip():
            target_label = label.strip()
            rows = self._read_execute(
                """
                SELECT j.spec_json, j.started_at, j.finished_at, j.paused_sec, n.caps_json
                FROM jobs j
                LEFT JOIN nodes n ON n.node_id = j.node_id
                WHERE j.state = ?
                  AND j.started_at IS NOT NULL
                  AND j.finished_at IS NOT NULL
                  AND json_extract(j.spec_json, '$.label') = ?
                ORDER BY j.finished_at DESC, j.job_id DESC
                LIMIT 200
                """,
                (str(JobState.SUCCEEDED), target_label),
            )
            return self._estimate_duration_from_rows(
                rows, target_label, chip_family=chip_family, limit=limit
            )

        if cmd:
            q_str = queue.strip() if isinstance(queue, str) and queue.strip() else ""
            sig = command_calibration_signature(cmd, queue=q_str)
            if sig is None:
                return None
            if q_str:
                rows = self._read_execute(
                    """
                    SELECT j.spec_json, j.started_at, j.finished_at, j.paused_sec, n.caps_json
                    FROM jobs j
                    LEFT JOIN nodes n ON n.node_id = j.node_id
                    WHERE j.state = ?
                      AND j.queue = ?
                      AND j.started_at IS NOT NULL
                      AND j.finished_at IS NOT NULL
                      AND COALESCE(json_extract(j.spec_json, '$.label'), '') = ''
                    ORDER BY j.finished_at DESC, j.job_id DESC
                    LIMIT 200
                    """,
                    (str(JobState.SUCCEEDED), q_str),
                )
            else:
                rows = self._read_execute(
                    """
                    SELECT j.spec_json, j.started_at, j.finished_at, j.paused_sec, n.caps_json
                    FROM jobs j
                    LEFT JOIN nodes n ON n.node_id = j.node_id
                    WHERE j.state = ?
                      AND j.started_at IS NOT NULL
                      AND j.finished_at IS NOT NULL
                      AND COALESCE(json_extract(j.spec_json, '$.label'), '') = ''
                    ORDER BY j.finished_at DESC, j.job_id DESC
                    LIMIT 200
                    """,
                    (str(JobState.SUCCEEDED),),
                )
            return self._estimate_duration_from_rows(
                rows,
                None,
                chip_family=chip_family,
                limit=limit,
                cmd_signature=sig,
                queue=q_str,
                min_samples=2,
            )
        return None

    def submit_job_with_dedupe(
        self,
        spec: JobSpec,
        *,
        job_id: str | None = None,
        now: float | None = None,
    ) -> tuple[JobRecord, bool]:
        """Submit a job with optional idempotent ``dedupe_key`` matching and ``est_sec_auto``.

        Returns ``(job, was_deduped)``. When ``spec.dedupe_key`` matches an active
        (``pending``, ``queued``, or ``running``) job, returns ``(existing_job, True)``
        without inserting a duplicate row.
        """
        spec.validate()
        ts = float(now if now is not None else time.time())
        jid = job_id if job_id is not None else f"job-{uuid.uuid4().hex[:12]}"
        if not isinstance(jid, str) or not jid.strip():
            raise ValidationError("job_id must be a non-empty string")

        # Deduplicate dependencies preserving order.
        unique_deps = list(dict.fromkeys(spec.depends_on))
        if jid in unique_deps:
            raise ValidationError("job cannot depend on itself")

        # Run read-only est_sec_auto and mem_gb history calibration BEFORE acquiring the
        # exclusive write lock so json_extract history scans never stall concurrent heartbeats
        # or claims.
        calibrated_est_info: tuple[float, int, str] | None = None
        calibrated_mem_info: tuple[float, float, int, str] | None = None
        skip_calibration = False
        if spec.dedupe_key is not None:
            active_ph = ",".join("?" for _ in ACTIVE_JOB_STATES)
            skip_calibration = bool(
                self._read_execute(
                    f"SELECT 1 FROM jobs WHERE dedupe_key = ? AND state IN ({active_ph}) LIMIT 1",
                    (spec.dedupe_key, *(str(s) for s in ACTIVE_JOB_STATES)),
                )
            )
        if not skip_calibration:
            calibrated_est_info = self._calibrate_est_sec_info_readonly(spec)
            calibrated_mem_info = self._calibrate_mem_gb_readonly(spec, now=ts)

        with self._write_tx(job_changes=True) as tx:
            if spec.dedupe_key is not None:
                active_placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
                dup_row = tx.execute(
                    f"""
                    SELECT * FROM jobs
                    WHERE dedupe_key = ? AND state IN ({active_placeholders})
                    ORDER BY created_at DESC, job_id DESC
                    LIMIT 1
                    """,
                    (spec.dedupe_key, *(str(s) for s in ACTIVE_JOB_STATES)),
                ).fetchone()
                if dup_row is not None:
                    existing_job = self._row_to_job(dup_row)
                    old = existing_job.spec
                    if ((old.protected_node_id or spec.protected_node_id)
                            and (old.protected_node_id, old.require, old.prefer, old.cmd, old.bundle_id)
                            != (spec.protected_node_id, spec.require, spec.prefer, spec.cmd, spec.bundle_id)):
                        raise ConflictError("dedupe key conflicts with protected placement")
                    return existing_job, True

            existing = tx.execute("SELECT 1 FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            if existing is not None:
                raise ConflictError(f"job {jid!r} already exists")

            self._ensure_queue_exists_locked(tx, spec.queue, spec.workload_class, ts)

            initial_state = JobState.QUEUED
            finished_at: float | None = None
            failure_reason: str | None = None

            if unique_deps:
                placeholders = ",".join("?" for _ in unique_deps)
                dep_rows = tx.execute(
                    f"SELECT job_id, state FROM jobs WHERE job_id IN ({placeholders})",
                    tuple(unique_deps),
                ).fetchall()
                dep_states = {str(r["job_id"]): JobState(str(r["state"])) for r in dep_rows}
                missing = [d for d in unique_deps if d not in dep_states]
                if missing:
                    raise NotFoundError(f"dependency job(s) not found: {missing}")

                failed_dep = next(
                    ((d, dep_states[d]) for d in unique_deps if dep_states[d] in FAILED_JOB_STATES),
                    None,
                )
                all_succeeded = all(dep_states[d] == JobState.SUCCEEDED for d in unique_deps)
                all_terminal = all(dep_states[d] in TERMINAL_JOB_STATES for d in unique_deps)

                if all_succeeded:
                    initial_state = JobState.QUEUED
                elif failed_dep is not None and spec.on_dep_fail == "cancel":
                    initial_state = JobState.DEP_FAILED
                    finished_at = ts
                    failure_reason = (
                        f"dependency {failed_dep[0]} ended in {failed_dep[1].value}"
                    )
                elif all_terminal and spec.on_dep_fail in ("run", "continue"):
                    initial_state = JobState.QUEUED
                else:
                    initial_state = JobState.PENDING

            spec_to_store = JobSpec.from_dict(spec.to_dict())
            spec_to_store.depends_on = unique_deps
            # Server-authoritative calibration metadata: always treat spec.mem_gb as the
            # caller's declared request and clear any caller-supplied/cloned calibration fields
            # so a spoofed or cloned JobSpec cannot bypass explicit mem_gb > node_uma_cap checks.
            spec_to_store.est_sec_declared = None
            spec_to_store.est_sec_calibrated_from = None
            spec_to_store.mem_gb_declared = None
            spec_to_store.mem_gb_calibrated_from = None

            if calibrated_est_info is not None:
                cal_est_sec, est_sample_count, est_cal_source = calibrated_est_info
                declared_est = float(spec_to_store.est_sec)
                orig_default_max_wait = max(
                    1800.0, 3.0 * max(1.0, declared_est)
                )
                if spec_to_store.est_sec_auto:
                    spec_to_store.est_sec = cal_est_sec
                    if (
                        spec_to_store.max_wait_sec is None
                        or abs(float(spec_to_store.max_wait_sec) - orig_default_max_wait)
                        < 1e-9
                    ):
                        spec_to_store.max_wait_sec = max(1800.0, 3.0 * cal_est_sec)
                else:
                    # fs-7ylq: Calibrate explicit --est-sec when recent historical runs
                    # consistently overrun the declared estimate by > 5x (e.g. est=120s
                    # running 32m), respecting any explicit timeout_sec cap.
                    baseline_est = max(1.0, declared_est)
                    eff_cal_est = cal_est_sec
                    if (
                        spec_to_store.timeout_sec is not None
                        and float(spec_to_store.timeout_sec) > 0.0
                    ):
                        eff_cal_est = min(eff_cal_est, float(spec_to_store.timeout_sec))
                    has_enough_est = est_sample_count >= 2 or (
                        est_sample_count >= 1
                        and eff_cal_est >= _EST_OVERRUN_SINGLE_SAMPLE_MIN_SEC
                    )
                    if has_enough_est and eff_cal_est > max(
                        _EST_OVERRUN_MIN_SEC,
                        _EST_OVERRUN_CALIBRATION_RATIO * baseline_est,
                    ):
                        spec_to_store.est_sec_declared = declared_est
                        spec_to_store.est_sec = round(eff_cal_est, 3)
                        suffix = f":n={est_sample_count}:med={cal_est_sec:.0f}s:overrun>5x"
                        clean_src = (
                            sanitize_log_line(
                                est_cal_source, max_len=max(1, 128 - len(suffix))
                            )
                            or "hist"
                        )
                        spec_to_store.est_sec_calibrated_from = f"{clean_src}{suffix}"[:128]
                        if (
                            spec_to_store.max_wait_sec is None
                            or abs(float(spec_to_store.max_wait_sec) - orig_default_max_wait)
                            < 1e-9
                        ):
                            spec_to_store.max_wait_sec = max(1800.0, 3.0 * spec_to_store.est_sec)

            # fs-bhhg: Auto-calibrate effective mem_gb floor from recent historical
            # peak_phys_footprint_mib receipts with physical-fit anti-deadlock cap at the
            # largest registered eligible node UMA cap.
            if calibrated_mem_info is not None:
                cal_mem_gb, hist_peak_gb, sample_count, cal_source = calibrated_mem_info
                declared_mem_gb = float(spec_to_store.mem_gb)
                has_enough_samples = (
                    sample_count >= 2
                    or (sample_count >= 1 and hist_peak_gb > _MEM_SINGLE_SAMPLE_HIGH_PEAK_GB)
                )
                severely_under_declared = (
                    has_enough_samples
                    and hist_peak_gb
                    > max(
                        _MEM_UNDER_DECLARED_MIN_GB,
                        _MEM_UNDER_DECLARED_RATIO * declared_mem_gb,
                    )
                )
                apply_default_floor = (
                    spec_to_store.mem_gb_auto
                    and has_enough_samples
                    and cal_mem_gb > declared_mem_gb + 1e-9
                )
                if (apply_default_floor or severely_under_declared) and cal_mem_gb > declared_mem_gb + 1e-9:
                    max_eligible_cap = self._max_eligible_node_uma_cap_locked(
                        tx,
                        spec_to_store,
                        declared_mem_gb,
                        hist_peak_gb=hist_peak_gb,
                    )
                    effective_mem_gb = cal_mem_gb
                    if max_eligible_cap is not None and declared_mem_gb <= max_eligible_cap + 1e-9:
                        effective_mem_gb = min(effective_mem_gb, max_eligible_cap)
                    if effective_mem_gb > declared_mem_gb + 1e-9:
                        spec_to_store.mem_gb_declared = declared_mem_gb
                        spec_to_store.mem_gb = round(effective_mem_gb, 1)
                        suffix = f":n={sample_count}:peak={hist_peak_gb:.2f}g"
                        clean_src = (
                            sanitize_log_line(cal_source, max_len=max(1, 128 - len(suffix)))
                            or "hist"
                        )
                        spec_to_store.mem_gb_calibrated_from = f"{clean_src}{suffix}"[:128]

            tx.execute(
                """
                INSERT INTO jobs (
                    job_id, queue, state, priority, est_sec, max_wait_sec, max_jumps,
                    workload_class, spec_json, created_at, enqueued_at, started_at,
                    finished_at, not_before, node_id, fencing_token, lease_expires_at,
                    cancel_requested, attempts, jumps_suffered, exit_code,
                    failure_reason, receipt_json, artifact_ids_json,
                    dedupe_key, tags_json, last_output_at, last_log_line,
                    owner, preemptible,
                    pause_requested, paused, paused_gpu_uma_mib
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, NULL,
                    ?, NULL, NULL, 0, NULL,
                    0, 0, 0, NULL,
                    ?, NULL, '[]',
                    ?, ?, NULL, NULL,
                    ?, ?,
                    0, 0, 0.0
                )
                """,
                (
                    jid,
                    spec_to_store.queue,
                    str(initial_state),
                    int(spec_to_store.priority),
                    float(spec_to_store.est_sec),
                    float(spec_to_store.effective_max_wait_sec),
                    int(spec_to_store.max_jumps),
                    str(spec_to_store.workload_class),
                    json.dumps(spec_to_store.to_dict(), sort_keys=True),
                    ts,
                    ts,
                    finished_at,
                    failure_reason,
                    spec_to_store.dedupe_key,
                    json.dumps(list(spec_to_store.tags)),
                    spec_to_store.owner,
                    int(bool(spec_to_store.preemptible)),
                ),
            )
            if (
                spec_to_store.bundle_id
                and initial_state != JobState.DEP_FAILED
                and spec_to_store.bundle_id in self._bundle_touch_gen
            ):
                self._bundle_last_submit_gen[spec_to_store.bundle_id] = self._bundle_touch_gen[
                    spec_to_store.bundle_id
                ]
            for dep_id in unique_deps:
                tx.execute(
                    "INSERT INTO job_deps (job_id, dep_job_id) VALUES (?, ?)",
                    (jid, dep_id),
                )
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            assert row is not None
            return self._row_to_job(row), False

    def submit_job(
        self,
        spec: JobSpec,
        *,
        job_id: str | None = None,
        now: float | None = None,
    ) -> JobRecord:
        job, _ = self.submit_job_with_dedupe(spec, job_id=job_id, now=now)
        return job

    def claim_next_job(
        self,
        node_id: str,
        now: float | None = None,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        policy: SchedulingPolicy | None = None,
        *,
        telemetry: NodeTelemetry | None = None,
        protected_fingerprint: str | None = None,
    ) -> ClaimResult:
        ttl_sec = _validate_lease_ttl(lease_ttl_sec)
        ts = float(now if now is not None else time.time())
        sched: SchedulingPolicy = policy if policy is not None else BoPFAgedSJFPolicy()

        with self._write_tx(job_changes=True) as tx:
            node_row = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if node_row is None:
                raise NotFoundError(f"node {node_id!r} not found")
            node = self._row_to_node(node_row)

            if telemetry is not None:
                node.telemetry = telemetry
                node.last_heartbeat_at = ts
                node.status = "online"
                tx.execute(
                    """
                    UPDATE nodes
                    SET telemetry_json = ?, last_heartbeat_at = ?, status = 'online'
                    WHERE node_id = ?
                    """,
                    (json.dumps(telemetry.to_dict(), sort_keys=True), ts, node_id),
                )

            # Clear stale strict reservation if that job is no longer queued/ready now.
            if node.reserved_strict_job_id is not None:
                res_row = tx.execute(
                    "SELECT state, not_before FROM jobs WHERE job_id = ?",
                    (node.reserved_strict_job_id,),
                ).fetchone()
                is_stale = (
                    res_row is None
                    or str(res_row["state"]) != str(JobState.QUEUED)
                    or (
                        res_row["not_before"] is not None
                        and float(res_row["not_before"]) > ts
                    )
                )
                if is_stale:
                    node.reserved_strict_job_id = None
                    node.reserved_strict_since = None
                    node.strict_settling_since = None
                    node.strict_settling_job_id = None
                    tx.execute(
                        """
                        UPDATE nodes
                        SET reserved_strict_job_id = NULL,
                            reserved_strict_since = NULL,
                            strict_settling_since = NULL,
                            strict_settling_job_id = NULL
                        WHERE node_id = ?
                        """,
                        (node_id,),
                    )

            # Clear stale strict_settling timestamp if its job is no longer queued/ready now.
            if node.strict_settling_job_id is not None:
                s_row = tx.execute(
                    "SELECT state, not_before FROM jobs WHERE job_id = ?",
                    (node.strict_settling_job_id,),
                ).fetchone()
                s_stale = (
                    s_row is None
                    or str(s_row["state"]) != str(JobState.QUEUED)
                    or (
                        s_row["not_before"] is not None
                        and float(s_row["not_before"]) > ts
                    )
                )
                if s_stale:
                    node.strict_settling_since = None
                    node.strict_settling_job_id = None
                    tx.execute(
                        "UPDATE nodes SET strict_settling_since = NULL, strict_settling_job_id = NULL WHERE node_id = ?",
                        (node_id,),
                    )

            # Clear expired or stale strict-reservation yield window.
            if node.strict_yield_until is not None:
                yield_stale = ts >= float(node.strict_yield_until)
                if not yield_stale and node.strict_yield_job_id is not None:
                    y_row = tx.execute(
                        "SELECT state FROM jobs WHERE job_id = ?",
                        (node.strict_yield_job_id,),
                    ).fetchone()
                    if y_row is None or str(y_row["state"]) != str(JobState.QUEUED):
                        yield_stale = True
                if yield_stale:
                    node.strict_yield_until = None
                    node.strict_yield_job_id = None
                    tx.execute(
                        "UPDATE nodes SET strict_yield_until = NULL, strict_yield_job_id = NULL WHERE node_id = ?",
                        (node_id,),
                    )

            queue_rows = tx.execute("SELECT * FROM queues").fetchall()
            queues = {str(r["name"]): self._row_to_queue(r) for r in queue_rows}

            owner_rows = tx.execute("SELECT * FROM owners").fetchall()
            owner_configs = {str(r["owner"]): self._row_to_owner(r) for r in owner_rows}
            owner_usage = self._compute_owner_usage_locked(tx, ts)

            active_rows = tx.execute(
                "SELECT * FROM jobs WHERE state = ?", (str(JobState.RUNNING),)
            ).fetchall()
            all_active = [self._row_to_job(r) for r in active_rows]
            active_on_node = [j for j in all_active if j.node_id == node_id]
            unpaused_active_on_node = [
                j
                for j in active_on_node
                if not (j.paused or j.pause_requested or getattr(j, "phase", None) == "paused")
            ]
            # Track when a strict reservation actually becomes idle (zero unpaused managed
            # jobs) so strict_reserve_max_idle_sec measures stalled idle wait rather than
            # active managed-job drain time (fs-7ylq). Once recorded for a reserved job,
            # preserve it monotonically for that same job so transient paused-CPU resume/re-pause
            # during multi-slice CLTM cooldown never resets the idle timer to 0s (P0-2).
            if node.reserved_strict_job_id is not None:
                if (
                    node.strict_settling_job_id is not None
                    and node.strict_settling_job_id != node.reserved_strict_job_id
                ):
                    node.strict_settling_since = None
                    node.strict_settling_job_id = None
                    tx.execute(
                        "UPDATE nodes SET strict_settling_since = NULL, strict_settling_job_id = NULL WHERE node_id = ?",
                        (node_id,),
                    )
                if not unpaused_active_on_node and node.strict_settling_since is None:
                    node.strict_settling_since = ts
                    node.strict_settling_job_id = node.reserved_strict_job_id
                    tx.execute(
                        "UPDATE nodes SET strict_settling_since = ?, strict_settling_job_id = ? WHERE node_id = ?",
                        (ts, node.reserved_strict_job_id, node_id),
                    )

            queued_rows = tx.execute(
                """
                SELECT * FROM jobs
                WHERE state = ? AND (not_before IS NULL OR not_before <= ?)
                ORDER BY priority ASC, enqueued_at ASC, job_id ASC
                """,
                (str(JobState.QUEUED), ts),
            ).fetchall()
            # Old claimants may share a node ID with a newer registration.
            # Never disclose a protected job based on registration alone.
            protected_ok = (protected_fingerprint and node.caps.protected_placement == 1
                            and node.caps.code_fingerprint == protected_fingerprint
                            and node.config.legacy_gpu_lock_path)
            queued_jobs = []
            for row in queued_rows:
                candidate = self._row_to_job(row)
                pin = candidate.spec.protected_node_id
                if pin and (pin != node_id or not protected_ok or candidate.attempts or candidate.fencing_token):
                    continue
                queued_jobs.append(candidate)

            # fs-bhhg: In-memory anti-deadlock cap on auto-calibrated mem_gb floors!
            # Evaluates ALL registered eligible nodes with the physical-RAM fit guard
            # (hist_peak_gb <= node.caps.mem_gb) without mutating persisted spec_json,
            # so pre-registered jobs schedule cleanly on the largest physically-fitting node
            # and retries/requeues never get permanently downgraded when a large node blinks offline.
            all_nodes_for_cap: list[NodeRecord] | None = None
            if any(j.spec.mem_gb_calibrated_from for j in queued_jobs) or any(
                j.spec.mem_gb_calibrated_from for j in all_active
            ):
                all_node_rows = tx.execute("SELECT * FROM nodes").fetchall()
                all_nodes_for_cap = [self._row_to_node(r) for r in all_node_rows]
                if all_nodes_for_cap:
                    queued_jobs = self._apply_calibrated_mem_caps(
                        queued_jobs, all_nodes_for_cap, sched
                    )
                    all_active = self._apply_calibrated_mem_caps(
                        all_active, all_nodes_for_cap, sched
                    )
                    active_on_node = [j for j in all_active if j.node_id == node_id]
            def _run_select(cand_queued: Sequence[JobRecord] | None = None) -> Any:
                eff_queued = queued_jobs if cand_queued is None else cand_queued
                if isinstance(sched, BoPFAgedSJFPolicy):
                    return sched.select_next_job(
                        node,
                        queues,
                        eff_queued,
                        active_on_node,
                        all_active,
                        ts,
                        owner_configs=owner_configs,
                        owner_usage_sec=owner_usage,
                    )
                return sched.select_next_job(
                    node,
                    queues,
                    eff_queued,
                    active_on_node,
                    all_active,
                    ts,
                )

            selection = _run_select()

            # fs-7ylq: Persist strict-reservation / strict_settling idle-wait yield & cooldown.
            yielded_jid = getattr(selection, "yielded_strict_job_id", None)
            if yielded_jid is not None:
                yield_sec = float(node.config.strict_reserve_yield_sec)
                node.reserved_strict_job_id = None
                node.reserved_strict_since = None
                node.strict_settling_since = None
                node.strict_settling_job_id = None
                node.strict_yield_until = (ts + yield_sec) if yield_sec > 0.0 else None
                node.strict_yield_job_id = yielded_jid if yield_sec > 0.0 else None
                tx.execute(
                    """
                    UPDATE nodes
                    SET reserved_strict_job_id = NULL,
                        reserved_strict_since = NULL,
                        strict_settling_since = NULL,
                        strict_settling_job_id = NULL,
                        strict_yield_until = ?,
                        strict_yield_job_id = ?
                    WHERE node_id = ?
                    """,
                    (node.strict_yield_until, node.strict_yield_job_id, node_id),
                )

            # If a strict reservation is held yet the reserved job can neither be admitted
            # nor still needs strict drain (e.g. its queue was paused or node state changed),
            # clear the stale reservation and re-run selection once so eligible jobs proceed.
            # Exclude the just-cleared reserved job from the fallback re-select so clearing
            # node.reserved_strict_job_id cannot flip paused_cpu_only True -> False and
            # immediately self-re-reserve the same job in a claim2 feedback loop.
            # When the clear was caused by external desktop contention / AGX / swap, enter
            # strict_reserve_yield_sec cooldown so the exact same strict job cannot
            # immediately re-reserve and starve short normal jobs (fs-7ylq).
            if (
                node.reserved_strict_job_id is not None
                and selection.selected_job is None
                and not selection.needs_strict_drain
            ):
                cleared_strict_job_id = node.reserved_strict_job_id
                tel_now = node.telemetry
                has_unpaused_gpu = any(
                    j.workload_class in GPU_WORKLOAD_CLASSES
                    for j in unpaused_active_on_node
                )
                ext_blocked = (
                    tel_now.burden_state == BurdenState.CONTENDED_EXTERNAL
                    or (
                        tel_now.external_contenders is not None
                        and int(tel_now.external_contenders) > 0
                    )
                    or (
                        not has_unpaused_gpu
                        and tel_now.agx_util_pct is not None
                        and float(tel_now.agx_util_pct) >= STRICT_MAX_AGX_UTIL_PCT
                    )
                    or (
                        not unpaused_active_on_node
                        and tel_now.swap_delta_10s_mib is not None
                        and float(tel_now.swap_delta_10s_mib) > 0.0
                    )
                )
                yield_sec = float(node.config.strict_reserve_yield_sec)
                node.reserved_strict_job_id = None
                node.reserved_strict_since = None
                node.strict_settling_since = None
                node.strict_settling_job_id = None
                if ext_blocked and yield_sec > 0.0:
                    node.strict_yield_until = ts + yield_sec
                    node.strict_yield_job_id = cleared_strict_job_id
                tx.execute(
                    """
                    UPDATE nodes
                    SET reserved_strict_job_id = NULL,
                        reserved_strict_since = NULL,
                        strict_settling_since = NULL,
                        strict_settling_job_id = NULL,
                        strict_yield_until = ?,
                        strict_yield_job_id = ?
                    WHERE node_id = ?
                    """,
                    (node.strict_yield_until, node.strict_yield_job_id, node_id),
                )
                selection = _run_select(
                    [j for j in queued_jobs if j.job_id != cleared_strict_job_id]
                )

            # Automatic safe preemption (fs-yard): if no job could be admitted directly,
            # check whether a higher-priority waiter outranks a running --preemptible
            # non-strict job on this node by >= queue.preempt_priority_margin.
            if (
                selection.selected_job is None
                and active_on_node
                and queued_jobs
                and isinstance(sched, BoPFAgedSJFPolicy)
            ):
                preempt_pair = sched.find_preemption_victim(
                    node,
                    queues,
                    queued_jobs,
                    active_on_node,
                    ts,
                    owner_configs=owner_configs,
                    owner_usage_sec=owner_usage,
                )
                if preempt_pair is not None:
                    victim, contender = preempt_pair
                    tx.execute(
                        """
                        UPDATE jobs
                        SET preempt_requested = 1, pause_requested = 0, preempted_by = ?
                        WHERE job_id = ? AND state = ? AND preempt_requested = 0
                        """,
                        (contender.job_id, victim.job_id, str(JobState.RUNNING)),
                    )

            if selection.needs_strict_drain and selection.reserved_job is not None:
                res_jid = selection.reserved_job.job_id
                res_since = (
                    node.reserved_strict_since
                    if (
                        node.reserved_strict_job_id == res_jid
                        and node.reserved_strict_since is not None
                    )
                    else ts
                )
                if (
                    node.strict_settling_job_id == res_jid
                    and node.strict_settling_since is not None
                ):
                    next_settling_since: float | None = node.strict_settling_since
                    next_settling_job_id: str | None = res_jid
                elif unpaused_active_on_node:
                    next_settling_since = None
                    next_settling_job_id = None
                else:
                    next_settling_since = ts
                    next_settling_job_id = res_jid
                tx.execute(
                    """
                    UPDATE nodes
                    SET reserved_strict_job_id = ?,
                        reserved_strict_since = ?,
                        strict_settling_since = ?,
                        strict_settling_job_id = ?
                    WHERE node_id = ?
                    """,
                    (res_jid, res_since, next_settling_since, next_settling_job_id, node_id),
                )
                return ClaimResult(
                    job=None,
                    needs_strict_drain=True,
                    reserved_job_id=res_jid,
                    retry_after_sec=0.5,
                    reason=selection.reason,
                )

            if selection.selected_job is None:
                sel_reason = selection.reason or "no_eligible_jobs"
                if sel_reason.startswith("strict_settling:"):
                    settle_jid = getattr(selection, "settling_strict_job_id", None)
                    if (
                        node.strict_settling_since is None
                        or (settle_jid is not None and node.strict_settling_job_id != settle_jid)
                    ):
                        tx.execute(
                            "UPDATE nodes SET strict_settling_since = ?, strict_settling_job_id = ? WHERE node_id = ?",
                            (ts, settle_jid, node_id),
                        )
                elif node.strict_settling_since is not None or node.strict_settling_job_id is not None:
                    tx.execute(
                        "UPDATE nodes SET strict_settling_since = NULL, strict_settling_job_id = NULL WHERE node_id = ?",
                        (node_id,),
                    )
                return ClaimResult(
                    job=None,
                    needs_strict_drain=False,
                    reason=sel_reason,
                )

            claimed = selection.selected_job
            new_token = claimed.fencing_token + 1
            new_attempts = claimed.attempts + 1
            lease_expires = ts + ttl_sec
            is_strict_claim = (
                claimed.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                or claimed.quiesce == QuiesceMode.STRICT
            )
            initial_phase = "quiescing" if is_strict_claim else "running"

            tx.execute(
                """
                UPDATE jobs
                SET state = ?,
                    node_id = ?,
                    fencing_token = ?,
                    attempts = ?,
                    started_at = ?,
                    lease_expires_at = ?,
                    cancel_requested = 0,
                    failure_reason = NULL,
                    phase = ?,
                    paused_since = NULL,
                    paused_sec = 0.0,
                    paused_count = 0,
                    contended_midrun = 0,
                    preempt_requested = 0,
                    pause_requested = 0,
                    paused = 0,
                    paused_gpu_uma_mib = 0.0
                WHERE job_id = ? AND state = ?
                """,
                (
                    str(JobState.RUNNING),
                    node_id,
                    new_token,
                    new_attempts,
                    ts,
                    lease_expires,
                    initial_phase,
                    claimed.job_id,
                    str(JobState.QUEUED),
                ),
            )

            # Unconditionally clear any strict reservation or settling timer referencing the
            # claimed job across all nodes (including sibling nodes).
            tx.execute(
                """
                UPDATE nodes
                SET reserved_strict_job_id = NULL,
                    reserved_strict_since = NULL,
                    strict_settling_since = NULL,
                    strict_settling_job_id = NULL
                WHERE reserved_strict_job_id = ?
                """,
                (claimed.job_id,),
            )
            tx.execute(
                """
                UPDATE nodes
                SET strict_settling_since = NULL,
                    strict_settling_job_id = NULL
                WHERE strict_settling_job_id = ? OR node_id = ?
                """,
                (claimed.job_id, node_id),
            )
            if is_strict_claim:
                tx.execute(
                    """
                    UPDATE nodes
                    SET strict_yield_until = NULL,
                        strict_yield_job_id = NULL
                    WHERE strict_yield_job_id = ?
                    """,
                    (claimed.job_id,),
                )

            # Persist exact BoPF jumps_suffered for eligible older same-queue waiters.
            if selection.jumped_job_ids:
                tx.executemany(
                    """
                    UPDATE jobs
                    SET jumps_suffered = jumps_suffered + 1
                    WHERE job_id = ? AND state = ?
                    """,
                    [(jid, str(JobState.QUEUED)) for jid in selection.jumped_job_ids],
                )

            claimed_row = tx.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (claimed.job_id,)
            ).fetchone()
            assert claimed_row is not None
            claimed_rec = self._row_to_job(claimed_row)
            if claimed_rec.spec.mem_gb_calibrated_from and all_nodes_for_cap:
                claimed_rec = self._apply_calibrated_mem_caps(
                    [claimed_rec], all_nodes_for_cap, sched
                )[0]
            return ClaimResult(
                job=claimed_rec,
                needs_strict_drain=False,
                reason="claimed",
            )

    def verify_job_fencing(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        now: float | None = None,
    ) -> JobRecord:
        """Verify that (node_id, fencing_token) holds an active, unexpired lease."""
        ts = float(now if now is not None else time.time())
        rows = self._read_execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            raise NotFoundError(f"job {job_id!r} not found")
        job = self._row_to_job(rows[0])
        self._assert_fencing(job, node_id, fencing_token, ts)
        return job

    @staticmethod
    def _assert_fencing(
        job: JobRecord,
        node_id: str,
        fencing_token: int,
        now: float,
        *,
        check_expiry: bool = True,
    ) -> None:
        if job.state != JobState.RUNNING:
            raise FencingAbortError(
                f"job {job.job_id} is no longer running (state={job.state.value})"
            )
        if job.node_id != node_id:
            raise FencingAbortError(
                f"node_id mismatch for job {job.job_id}: expected {job.node_id!r}, got {node_id!r}"
            )
        if job.fencing_token != fencing_token:
            raise FencingAbortError(
                f"stale fencing_token for job {job.job_id}: expected {job.fencing_token}, got {fencing_token}"
            )
        if job.spec.protected_node_id and (job.lease_expires_at is None or now >= job.lease_expires_at):
            raise FencingAbortError("protected lease expired")
        if check_expiry and job.lease_expires_at is not None and now > job.lease_expires_at:
            raise FencingAbortError(
                f"lease expired for job {job.job_id} at {job.lease_expires_at:.3f} (now={now:.3f})"
            )

    def update_job_liveness(
        self,
        job_id: str,
        fencing_token: int,
        *,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
    ) -> bool:
        """Persist live output timestamp and sanitized tail line for an active job lease."""
        parsed_out = _validate_optional_finite_float(last_output_at, "last_output_at")
        if last_log_line is not None and not isinstance(last_log_line, str):
            raise ValidationError("last_log_line must be a string or None")
        sanitized_line = sanitize_log_line(last_log_line)

        with self._write_tx() as tx:
            row = tx.execute(
                "SELECT state, fencing_token, last_output_at, last_log_line, phase FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if (
                row is None
                or str(row["state"]) != str(JobState.RUNNING)
                or int(row["fencing_token"]) != int(fencing_token)
            ):
                return False
            next_out = parsed_out if parsed_out is not None else row["last_output_at"]
            next_line = sanitized_line if sanitized_line else row["last_log_line"]
            next_phase = "running" if row["phase"] == "quiescing" else row["phase"]
            cur = tx.execute(
                """
                UPDATE jobs
                SET last_output_at = ?, last_log_line = ?, phase = ?
                WHERE job_id = ? AND state = ? AND fencing_token = ?
                """,
                (next_out, next_line, next_phase, job_id, str(JobState.RUNNING), int(fencing_token)),
            )
            return cur.rowcount > 0

    def renew_lease(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        now: float | None = None,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        *,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
        phase: str | None = None,
        contended_midrun: bool | None = None,
        paused_since: float | None = None,
        paused_sec: float | None = None,
        paused_count: int | None = None,
        paused: bool | None = None,
        paused_gpu_uma_mib: float | None = None,
    ) -> dict[str, Any]:
        ttl_sec = _validate_lease_ttl(lease_ttl_sec)
        parsed_out = _validate_optional_finite_float(last_output_at, "last_output_at")
        parsed_paused_since = _validate_optional_finite_float(paused_since, "paused_since")
        parsed_paused_sec = _validate_optional_finite_float(paused_sec, "paused_sec")
        if parsed_paused_sec is not None and parsed_paused_sec < 0.0:
            raise ValidationError("paused_sec must be >= 0")
        parsed_paused_count: int | None = None
        if paused_count is not None:
            if isinstance(paused_count, bool) or not isinstance(paused_count, int):
                raise ValidationError("paused_count must be an integer or None")
            if paused_count < 0:
                raise ValidationError("paused_count must be >= 0")
            parsed_paused_count = int(paused_count)
        if paused is not None and not isinstance(paused, bool):
            raise ValidationError("paused must be a boolean or None")
        parsed_paused_gpu_uma = _validate_optional_finite_float(
            paused_gpu_uma_mib, "paused_gpu_uma_mib"
        )
        if parsed_paused_gpu_uma is not None and parsed_paused_gpu_uma < 0.0:
            raise ValidationError("paused_gpu_uma_mib must be >= 0")
        if last_log_line is not None and not isinstance(last_log_line, str):
            raise ValidationError("last_log_line must be a string or None")
        if phase is not None and not isinstance(phase, str):
            raise ValidationError("phase must be a string or None")
        if contended_midrun is not None and not isinstance(contended_midrun, bool):
            raise ValidationError("contended_midrun must be a boolean or None")
        sanitized_line = sanitize_log_line(last_log_line)
        cleaned_phase = phase.strip() if isinstance(phase, str) and phase.strip() else None
        ts = float(now if now is not None else time.time())

        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=True)

            new_expiry = ts + ttl_sec
            next_out = parsed_out if parsed_out is not None else job.last_output_at
            next_line = sanitized_line if sanitized_line else job.last_log_line
            next_phase = cleaned_phase if cleaned_phase is not None else job.phase
            next_started_at = (
                ts
                if (job.phase == "quiescing" and next_phase == "running")
                else job.started_at
            )
            next_contended = (
                True
                if contended_midrun is True
                else (False if contended_midrun is False else bool(job.contended_midrun))
            )
            next_paused = bool(paused) if paused is not None else bool(job.paused)
            if not next_paused:
                next_paused_gpu_uma = 0.0
            elif parsed_paused_gpu_uma is not None:
                next_paused_gpu_uma = float(parsed_paused_gpu_uma)
            else:
                next_paused_gpu_uma = float(job.paused_gpu_uma_mib)
            if paused is False and cleaned_phase is None and job.phase == "paused":
                next_phase = "running"
            is_currently_paused = (
                next_paused if paused is not None else (next_phase == "paused" or next_paused)
            )
            if is_currently_paused:
                next_paused_since = (
                    parsed_paused_since
                    if parsed_paused_since is not None
                    else (job.paused_since if job.paused_since is not None else ts)
                )
            else:
                next_paused_since = None
            next_paused_sec = (
                parsed_paused_sec if parsed_paused_sec is not None else float(job.paused_sec)
            )
            next_paused_count = (
                parsed_paused_count if parsed_paused_count is not None else int(job.paused_count)
            )
            tx.execute(
                """
                UPDATE jobs
                SET lease_expires_at = ?, last_output_at = ?, last_log_line = ?,
                    phase = ?, paused_since = ?, paused_sec = ?, paused_count = ?,
                    started_at = ?, contended_midrun = ?,
                    paused = ?, paused_gpu_uma_mib = ?
                WHERE job_id = ?
                """,
                (
                    new_expiry,
                    next_out,
                    next_line,
                    next_phase,
                    next_paused_since,
                    next_paused_sec,
                    next_paused_count,
                    next_started_at,
                    int(next_contended),
                    int(next_paused),
                    next_paused_gpu_uma,
                    job_id,
                ),
            )
            preempt_req = bool(job.preempt_requested)
            preempted_by = job.preempted_by
            # Also evaluate automatic preemption on heartbeat so running preemptible victims
            # observe higher-priority waiters promptly even between node claim polls.
            if (
                not preempt_req
                and not job.cancel_requested
                and not next_paused
                and job.preemptible
                and job.workload_class != WorkloadClass.EXCLUSIVE_BENCH
                and job.quiesce != QuiesceMode.STRICT
            ):
                node_row = tx.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if node_row is not None:
                    node_obj = self._row_to_node(node_row)
                    q_rows = tx.execute("SELECT * FROM queues").fetchall()
                    q_map = {str(r["name"]): self._row_to_queue(r) for r in q_rows}
                    o_rows = tx.execute("SELECT * FROM owners").fetchall()
                    o_map = {str(r["owner"]): self._row_to_owner(r) for r in o_rows}
                    o_usage = self._compute_owner_usage_locked(tx, ts)
                    act_rows = tx.execute(
                        "SELECT * FROM jobs WHERE state = ? AND node_id = ?",
                        (str(JobState.RUNNING), node_id),
                    ).fetchall()
                    act_on_node = [self._row_to_job(r) for r in act_rows]
                    q_job_rows = tx.execute(
                        "SELECT * FROM jobs WHERE state = ? AND (not_before IS NULL OR not_before <= ?)",
                        (str(JobState.QUEUED), ts),
                    ).fetchall()
                    q_jobs = [self._row_to_job(r) for r in q_job_rows]
                    sched_preempt = BoPFAgedSJFPolicy()
                    if any(j.spec.mem_gb_calibrated_from for j in q_jobs) or any(
                        j.spec.mem_gb_calibrated_from for j in act_on_node
                    ):
                        all_node_rows = tx.execute("SELECT * FROM nodes").fetchall()
                        all_nodes = [self._row_to_node(r) for r in all_node_rows]
                        if all_nodes:
                            q_jobs = self._apply_calibrated_mem_caps(
                                q_jobs, all_nodes, sched_preempt
                            )
                            act_on_node = self._apply_calibrated_mem_caps(
                                act_on_node, all_nodes, sched_preempt
                            )
                    pair = sched_preempt.find_preemption_victim(
                        node_obj,
                        q_map,
                        q_jobs,
                        act_on_node,
                        ts,
                        owner_configs=o_map,
                        owner_usage_sec=o_usage,
                    )
                    if pair is not None and pair[0].job_id == job_id:
                        preempt_req = True
                        preempted_by = pair[1].job_id
                        tx.execute(
                            "UPDATE jobs SET preempt_requested = 1, pause_requested = 0, preempted_by = ? WHERE job_id = ?",
                            (preempted_by, job_id),
                        )
            result_hb: dict[str, Any] = {
                "abort": False,
                "cancel_requested": bool(job.cancel_requested),
                "lease_expires_at": new_expiry,
            }
            if preempt_req:
                result_hb["preempt_requested"] = True
                result_hb["preempted_by"] = preempted_by
            if (
                job.pause_requested
                or job.pausable
                or job.gpu_pausable
                or paused is not None
                or paused_gpu_uma_mib is not None
            ):
                result_hb["pause_requested"] = bool(job.pause_requested)
            if job.spec.timeout_sec is not None:
                result_hb["timeout_sec"] = float(job.spec.timeout_sec)
            return result_hb

    def heartbeat_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        now: float | None = None,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        *,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
        phase: str | None = None,
        contended_midrun: bool | None = None,
        paused_since: float | None = None,
        paused_sec: float | None = None,
        paused_count: int | None = None,
        paused: bool | None = None,
        paused_gpu_uma_mib: float | None = None,
    ) -> dict[str, Any]:
        """Renew an active job lease and report live pause/liveness state (always includes ``pause_requested``)."""
        res = self.renew_lease(
            job_id,
            node_id,
            fencing_token,
            now=now,
            lease_ttl_sec=lease_ttl_sec,
            last_output_at=last_output_at,
            last_log_line=last_log_line,
            phase=phase,
            contended_midrun=contended_midrun,
            paused_since=paused_since,
            paused_sec=paused_sec,
            paused_count=paused_count,
            paused=paused,
            paused_gpu_uma_mib=paused_gpu_uma_mib,
        )
        res.setdefault("pause_requested", False)
        return res

    def request_pause_job(
        self,
        job_id: str,
        *,
        paused: bool,
    ) -> JobRecord:
        """Request cooperative pause or resume for a running pausable or gpu_pausable job."""
        if not isinstance(paused, bool):
            raise ValidationError("paused must be a boolean")
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            if job.state != JobState.RUNNING:
                raise ConflictError(
                    f"cannot pause/resume job {job_id!r} in state {job.state.value!r}; job must be running"
                )
            if not (job.pausable or job.gpu_pausable):
                raise ValidationError(
                    f"job {job_id!r} is neither pausable nor gpu_pausable"
                )
            if paused and (job.cancel_requested or job.preempt_requested):
                reason = "cancelling" if job.cancel_requested else "preempting"
                raise ConflictError(
                    f"cannot pause job {job_id!r} while {reason}"
                )
            tx.execute(
                "UPDATE jobs SET pause_requested = ? WHERE job_id = ?",
                (1 if paused else 0, job_id),
            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def release_claim(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        reason: str = "external_flock_busy",
        now: float | None = None,
    ) -> JobRecord:
        """Requeue a claimed job without burning retries or consuming attempts.

        Used when an agent hits BlockingIOError on a non-blocking legacy flock so
        sibling nodes can claim the job immediately while the old fencing token
        remains permanently invalidated. If cancellation was already requested
        for the job, transitions directly to CANCELLED and cascades dependents
        instead of resurrecting it.
        """
        ts = float(now if now is not None else time.time())
        with self._write_tx(job_changes=True) as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=False)

            next_token = job.fencing_token + 1
            if job.cancel_requested or job.spec.protected_node_id:
                terminal = JobState.CANCELLED if job.cancel_requested else JobState.FAILED
                final_reason = job.failure_reason or reason or terminal.value
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        finished_at = ?,
                        lease_expires_at = NULL,
                        fencing_token = ?,
                        failure_reason = ?,
                        pause_requested = 0,
                        paused = 0,
                        paused_gpu_uma_mib = 0.0
                    WHERE job_id = ?
                    """,
                    (
                        str(terminal),
                        ts,
                        next_token,
                        final_reason,
                        job_id,
                    ),
                )
                tx.execute(
                    """
                    UPDATE nodes
                    SET reserved_strict_job_id = NULL,
                        reserved_strict_since = NULL,
                        strict_settling_since = NULL,
                        strict_settling_job_id = NULL
                    WHERE reserved_strict_job_id = ?
                    """,
                    (job_id,),
                )
                tx.execute(
                    "UPDATE nodes SET strict_settling_since = NULL, strict_settling_job_id = NULL WHERE strict_settling_job_id = ?",
                    (job_id,),
                )
                tx.execute(
                    "UPDATE nodes SET strict_yield_until = NULL, strict_yield_job_id = NULL WHERE strict_yield_job_id = ?",
                    (job_id,),
                )
                self._resolve_dependents_locked(tx, job_id, terminal, ts)
            else:
                restored_attempts = max(0, job.attempts - 1)
                preempt_by_val = job.preempted_by
                if reason.startswith("preempted_by:") and not preempt_by_val:
                    preempt_by_val = reason.split(":", 1)[1].strip() or "operator"
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        started_at = NULL,
                        lease_expires_at = NULL,
                        attempts = ?,
                        fencing_token = ?,
                        failure_reason = ?,
                        last_output_at = NULL,
                        last_log_line = NULL,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = 0.0,
                        paused_count = 0,
                        last_probe_at = ?,
                        contended_midrun = 0,
                        preempt_requested = 0,
                        preempted_by = ?,
                        pause_requested = 0,
                        paused = 0,
                        paused_gpu_uma_mib = 0.0
                    WHERE job_id = ?
                    """,
                    (
                        str(JobState.QUEUED),
                        restored_attempts,
                        next_token,
                        reason,
                        ts,
                        preempt_by_val,
                        job_id,
                    ),
                )
                tx.execute(
                    """
                    UPDATE nodes
                    SET reserved_strict_job_id = NULL,
                        reserved_strict_since = NULL,
                        strict_settling_since = NULL,
                        strict_settling_job_id = NULL
                    WHERE reserved_strict_job_id = ?
                    """,
                    (job_id,),
                )
                tx.execute(
                    "UPDATE nodes SET strict_settling_since = NULL, strict_settling_job_id = NULL WHERE strict_settling_job_id = ?",
                    (job_id,),
                )
                if reason == "strict_quiescence_contended":
                    n_row = tx.execute(
                        "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                    ).fetchone()
                    if n_row is not None:
                        rel_node = self._row_to_node(n_row)
                        yield_sec = float(rel_node.config.strict_reserve_yield_sec)
                        if yield_sec > 0.0:
                            tx.execute(
                                """
                                UPDATE nodes
                                SET strict_yield_until = ?,
                                    strict_yield_job_id = ?,
                                    strict_settling_since = NULL,
                                    strict_settling_job_id = NULL
                                WHERE node_id = ?
                                """,
                                (ts + yield_sec, job_id, node_id),
                            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def add_job_artifact(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        artifact_name: str,
        *,
        now: float | None = None,
    ) -> JobRecord:
        """Register an uploaded artifact name for an actively leased job."""
        if not isinstance(artifact_name, str) or not artifact_name.strip():
            raise ValidationError("artifact_name must be a non-empty string")
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=False)
            artifacts = list(job.artifact_ids)
            if artifact_name not in artifacts:
                artifacts.append(artifact_name)
            tx.execute(
                "UPDATE jobs SET artifact_ids_json = ? WHERE job_id = ?",
                (json.dumps(artifacts), job_id),
            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def _resolve_dependents_locked(
        self,
        tx: sqlite3.Connection,
        completed_job_id: str,
        completed_state: JobState,
        now: float,
    ) -> None:
        """Cascade DAG unlocks (pending -> queued) and failures (pending -> dep_failed)."""
        frontier: deque[tuple[str, JobState]] = deque([(completed_job_id, completed_state)])
        while frontier:
            parent_id, parent_state = frontier.popleft()
            child_rows = tx.execute(
                "SELECT job_id FROM job_deps WHERE dep_job_id = ?",
                (parent_id,),
            ).fetchall()
            for crow in child_rows:
                child_id = str(crow["job_id"])
                job_row = tx.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (child_id,)
                ).fetchone()
                if job_row is None or str(job_row["state"]) != str(JobState.PENDING):
                    continue
                child = self._row_to_job(job_row)

                all_dep_rows = tx.execute(
                    """
                    SELECT j.job_id, j.state
                    FROM job_deps d
                    JOIN jobs j ON j.job_id = d.dep_job_id
                    WHERE d.job_id = ?
                    """,
                    (child_id,),
                ).fetchall()
                dep_states = {str(r["job_id"]): JobState(str(r["state"])) for r in all_dep_rows}

                any_failed = any(st in FAILED_JOB_STATES for st in dep_states.values())
                all_succeeded = all(st == JobState.SUCCEEDED for st in dep_states.values())
                all_terminal = all(st in TERMINAL_JOB_STATES for st in dep_states.values())

                if any_failed and child.on_dep_fail == "cancel":
                    reason = f"dependency {parent_id} ended in {parent_state.value}"
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?, finished_at = ?, failure_reason = ?
                        WHERE job_id = ? AND state = ?
                        """,
                        (
                            str(JobState.DEP_FAILED),
                            now,
                            reason,
                            child_id,
                            str(JobState.PENDING),
                        ),
                    )
                    frontier.append((child_id, JobState.DEP_FAILED))
                elif all_succeeded or (
                    all_terminal and child.on_dep_fail in ("run", "continue")
                ):
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?, enqueued_at = ?
                        WHERE job_id = ? AND state = ?
                        """,
                        (
                            str(JobState.QUEUED),
                            now,
                            child_id,
                            str(JobState.PENDING),
                        ),
                    )

    def complete_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        state: JobState | str,
        exit_code: int | None = None,
        failure_reason: str | None = None,
        receipt: dict[str, Any] | JobReceipt | None = None,
        now: float | None = None,
        *,
        artifact_ids: list[str] | None = None,
    ) -> JobRecord:
        try:
            final_state = state if isinstance(state, JobState) else JobState(str(state))
        except ValueError as exc:
            raise ValidationError(f"invalid completion state {state!r}") from exc
        if final_state not in TERMINAL_JOB_STATES:
            raise ValidationError(
                f"completion state must be terminal, got {final_state.value!r}"
            )

        ts = float(now if now is not None else time.time())
        receipt_dict: dict[str, Any] | None = (
            receipt.to_dict()
            if isinstance(receipt, JobReceipt)
            else (dict(receipt) if isinstance(receipt, Mapping) else None)
        )

        with self._write_tx(job_changes=True) as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=False)

            merged_artifacts = list(job.artifact_ids)
            if artifact_ids:
                for aid in artifact_ids:
                    if aid not in merged_artifacts:
                        merged_artifacts.append(aid)

            is_strict_job = (
                job.quiesce == QuiesceMode.STRICT
                or job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
            )
            midrun_invalid = False
            midrun_reason: str | None = None
            if is_strict_job and receipt_dict is not None:
                raw_extra = receipt_dict.get("extra")
                extra_copy: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}
                eval_invalid, eval_reason = evaluate_midrun_contention(receipt_dict)
                if eval_invalid:
                    midrun_invalid = True
                    midrun_reason = str(extra_copy.get("invalid_reason") or eval_reason or "midrun_contention:external")
                    extra_copy["midrun_contended"] = True
                    extra_copy["invalid_reason"] = midrun_reason
                    receipt_dict["extra"] = extra_copy
                    receipt_dict["valid_row61"] = False
                elif (
                    receipt_dict.get("valid_row61") is False
                    and (
                        extra_copy.get("midrun_contended") is True
                        or (
                            isinstance(extra_copy.get("invalid_reason"), str)
                            and str(extra_copy.get("invalid_reason")).startswith("midrun_contention:")
                        )
                    )
                ):
                    midrun_invalid = True
                    midrun_reason = str(extra_copy.get("invalid_reason") or "midrun_contention:external")

            queue_default_rerun = 0
            if is_strict_job:
                q_row = tx.execute(
                    "SELECT default_rerun_on_contention FROM queues WHERE name = ?",
                    (job.queue,),
                ).fetchone()
                if q_row is not None and q_row["default_rerun_on_contention"] is not None:
                    queue_default_rerun = max(0, int(q_row["default_rerun_on_contention"]))
            max_contention_reruns = max(int(job.rerun_on_contention), queue_default_rerun)
            prior_receipts = list(job.prior_receipts)

            can_rerun_contention = (
                final_state == JobState.SUCCEEDED
                and is_strict_job
                and midrun_invalid
                and not job.cancel_requested
                and len(prior_receipts) < max_contention_reruns
            )

            # Explicit retry policy: retry retriable failures while attempts <= retries.
            can_retry = (
                final_state in _RETRIABLE_COMPLETE_STATES
                and not job.cancel_requested
                and job.attempts <= job.retries
            )
            if can_rerun_contention and receipt_dict is not None:
                prior_receipts.append(dict(receipt_dict))
                receipt_json = json.dumps(receipt_dict, sort_keys=True)
                not_before = (
                    ts + float(job.retry_backoff_sec)
                    if job.retry_backoff_sec > 0.0
                    else None
                )
                next_token = job.fencing_token + 1
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        started_at = NULL,
                        lease_expires_at = NULL,
                        fencing_token = ?,
                        enqueued_at = ?,
                        not_before = ?,
                        jumps_suffered = 0,
                        exit_code = ?,
                        failure_reason = ?,
                        receipt_json = ?,
                        artifact_ids_json = ?,
                        last_output_at = NULL,
                        last_log_line = NULL,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = 0.0,
                        paused_count = 0,
                        last_probe_at = ?,
                        contended_midrun = 0,
                        prior_receipts_json = ?,
                        pause_requested = 0,
                        paused = 0,
                        paused_gpu_uma_mib = 0.0
                    WHERE job_id = ?
                    """,
                    (
                        str(JobState.QUEUED),
                        next_token,
                        ts,
                        not_before,
                        exit_code,
                        midrun_reason or "midrun_contention:external",
                        receipt_json,
                        json.dumps(merged_artifacts),
                        ts,
                        json.dumps(prior_receipts, sort_keys=True),
                        job_id,
                    ),
                )
            elif can_retry:
                receipt_json = (
                    json.dumps(receipt_dict, sort_keys=True) if receipt_dict is not None else None
                )
                not_before = (
                    ts + float(job.retry_backoff_sec)
                    if job.retry_backoff_sec > 0.0
                    else None
                )
                next_token = job.fencing_token + 1
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        started_at = NULL,
                        lease_expires_at = NULL,
                        fencing_token = ?,
                        enqueued_at = ?,
                        not_before = ?,
                        jumps_suffered = 0,
                        exit_code = ?,
                        failure_reason = ?,
                        receipt_json = ?,
                        artifact_ids_json = ?,
                        last_output_at = NULL,
                        last_log_line = NULL,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = 0.0,
                        paused_count = 0,
                        contended_midrun = 0,
                        pause_requested = 0,
                        paused = 0,
                        paused_gpu_uma_mib = 0.0
                    WHERE job_id = ?
                    """,
                    (
                        str(JobState.QUEUED),
                        next_token,
                        ts,
                        not_before,
                        exit_code,
                        failure_reason,
                        receipt_json,
                        json.dumps(merged_artifacts),
                        job_id,
                    ),
                )
            else:
                if prior_receipts and receipt_dict is not None:
                    raw_extra = receipt_dict.get("extra")
                    extra_copy = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}
                    extra_copy["prior_receipts"] = [dict(r) for r in prior_receipts]
                    receipt_dict["extra"] = extra_copy
                receipt_json = (
                    json.dumps(receipt_dict, sort_keys=True) if receipt_dict is not None else None
                )
                final_contended = bool(midrun_invalid)
                final_paused_sec = float(job.paused_sec)
                final_paused_count = int(job.paused_count)
                if isinstance(receipt_dict, Mapping):
                    raw_ps = receipt_dict.get("paused_sec")
                    if raw_ps is not None and not isinstance(raw_ps, bool):
                        try:
                            final_paused_sec = max(0.0, float(raw_ps))
                        except (TypeError, ValueError):
                            pass
                    raw_pc = receipt_dict.get("paused_count")
                    if raw_pc is not None and not isinstance(raw_pc, bool):
                        try:
                            final_paused_count = max(0, int(raw_pc))
                        except (TypeError, ValueError):
                            pass
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        finished_at = ?,
                        lease_expires_at = NULL,
                        exit_code = ?,
                        failure_reason = ?,
                        receipt_json = ?,
                        artifact_ids_json = ?,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = ?,
                        paused_count = ?,
                        contended_midrun = ?,
                        prior_receipts_json = ?,
                        pause_requested = 0,
                        paused = 0,
                        paused_gpu_uma_mib = 0.0
                    WHERE job_id = ?
                    """,
                    (
                        str(final_state),
                        ts,
                        exit_code,
                        failure_reason,
                        receipt_json,
                        json.dumps(merged_artifacts),
                        final_paused_sec,
                        final_paused_count,
                        int(final_contended),
                        json.dumps(prior_receipts, sort_keys=True),
                        job_id,
                    ),
                )
                self._resolve_dependents_locked(tx, job_id, final_state, ts)

            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def _calibrate_est_sec_info_readonly(
        self, spec: JobSpec
    ) -> tuple[float, int, str] | None:
        """Read-only history lookup returning ``(median_sec, sample_count, source)``."""
        raw_chip = spec.require.get("chip_family") or spec.require.get("chip")
        if not isinstance(raw_chip, str):
            raw_chip = spec.prefer.get("chip_family") or spec.prefer.get("chip")
        chip_hint = raw_chip if isinstance(raw_chip, str) else None
        if spec.label.strip():
            target_label = spec.label.strip()
            hist_rows = self._read_execute(
                """
                SELECT j.spec_json, j.started_at, j.finished_at, j.paused_sec, n.caps_json
                FROM jobs j
                LEFT JOIN nodes n ON n.node_id = j.node_id
                WHERE j.state = ?
                  AND j.started_at IS NOT NULL
                  AND j.finished_at IS NOT NULL
                  AND json_extract(j.spec_json, '$.label') = ?
                ORDER BY j.finished_at DESC, j.job_id DESC
                LIMIT 200
                """,
                (str(JobState.SUCCEEDED), target_label),
            )
            res = self._estimate_duration_with_count_from_rows(
                hist_rows, target_label, chip_family=chip_hint
            )
            if res is None:
                return None
            return res[0], res[1], f"label:{target_label}"
        cmd_sig = command_calibration_signature(spec.cmd, queue=spec.queue)
        if cmd_sig is None:
            return None
        hist_rows = self._read_execute(
            """
            SELECT j.spec_json, j.started_at, j.finished_at, j.paused_sec, n.caps_json
            FROM jobs j
            LEFT JOIN nodes n ON n.node_id = j.node_id
            WHERE j.state = ?
              AND j.queue = ?
              AND j.started_at IS NOT NULL
              AND j.finished_at IS NOT NULL
              AND COALESCE(json_extract(j.spec_json, '$.label'), '') = ''
            ORDER BY j.finished_at DESC, j.job_id DESC
            LIMIT 200
            """,
            (str(JobState.SUCCEEDED), spec.queue),
        )
        res = self._estimate_duration_with_count_from_rows(
            hist_rows,
            None,
            chip_family=chip_hint,
            cmd_signature=cmd_sig,
            queue=spec.queue,
            min_samples=2,
        )
        if res is None:
            return None
        return res[0], res[1], f"cmd:{cmd_sig}"

    def _calibrate_est_sec_readonly(self, spec: JobSpec) -> float | None:
        """Read-only history lookup for ``est_sec_auto`` run outside ``_write_tx``."""
        info = self._calibrate_est_sec_info_readonly(spec)
        return info[0] if info is not None else None

    def reap_expired_leases(self, now: float | None = None) -> list[JobRecord]:
        """Expire stale running leases and requeue only idempotent opt-in jobs."""
        ts = float(now if now is not None else time.time())
        has_expired = bool(
            self._read_execute(
                """
                SELECT 1 FROM jobs
                WHERE state = ? AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?
                LIMIT 1
                """,
                (str(JobState.RUNNING), ts),
            )
        )
        has_stale_reservation = False
        if not has_expired:
            has_stale_reservation = bool(
                self._read_execute(
                    """
                    SELECT 1 FROM nodes
                    WHERE reserved_strict_job_id IS NOT NULL
                      AND reserved_strict_job_id NOT IN (
                          SELECT job_id FROM jobs
                          WHERE state = ? AND (not_before IS NULL OR not_before <= ?)
                      )
                    LIMIT 1
                    """,
                    (str(JobState.QUEUED), ts),
                )
            )
        if not has_expired and not has_stale_reservation:
            return []

        affected: list[JobRecord] = []

        with self._write_tx(job_changes=True) as tx:
            rows = tx.execute(
                """
                SELECT * FROM jobs
                WHERE state = ? AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?
                ORDER BY lease_expires_at ASC
                """,
                (str(JobState.RUNNING), ts),
            ).fetchall()

            for row in rows:
                job = self._row_to_job(row)
                next_token = job.fencing_token + 1
                if job.retry_on_lease_loss and not job.cancel_requested and job.attempts <= job.retries:
                    not_before = (
                        ts + float(job.retry_backoff_sec)
                        if job.retry_backoff_sec > 0.0
                        else None
                    )
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?,
                            node_id = NULL,
                            started_at = NULL,
                            lease_expires_at = NULL,
                            fencing_token = ?,
                            enqueued_at = ?,
                            not_before = ?,
                            jumps_suffered = 0,
                            failure_reason = 'lease_expired_requeued',
                            last_output_at = NULL,
                            last_log_line = NULL,
                            phase = NULL,
                            paused_since = NULL,
                            paused_sec = 0.0,
                            paused_count = 0,
                            pause_requested = 0,
                            paused = 0,
                            paused_gpu_uma_mib = 0.0
                        WHERE job_id = ?
                        """,
                        (str(JobState.QUEUED), next_token, ts, not_before, job.job_id),
                    )
                else:
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?,
                            finished_at = ?,
                            lease_expires_at = NULL,
                            fencing_token = ?,
                            failure_reason = 'lease_expired',
                            phase = NULL,
                            paused_since = NULL,
                            pause_requested = 0,
                            paused = 0,
                            paused_gpu_uma_mib = 0.0
                        WHERE job_id = ?
                        """,
                        (str(JobState.LEASE_LOST), ts, next_token, job.job_id),
                    )
                    self._resolve_dependents_locked(tx, job.job_id, JobState.LEASE_LOST, ts)

                updated = tx.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job.job_id,)
                ).fetchone()
                if updated is not None:
                    affected.append(self._row_to_job(updated))

            # Clear any strict reservation or settling timer whose job is no longer queued/ready now.
            tx.execute(
                """
                UPDATE nodes
                SET reserved_strict_job_id = NULL,
                    reserved_strict_since = NULL,
                    strict_settling_since = NULL,
                    strict_settling_job_id = NULL
                WHERE reserved_strict_job_id IS NOT NULL
                  AND reserved_strict_job_id NOT IN (
                      SELECT job_id FROM jobs
                      WHERE state = ? AND (not_before IS NULL OR not_before <= ?)
                  )
                """,
                (str(JobState.QUEUED), ts),
            )
            tx.execute(
                """
                UPDATE nodes
                SET strict_settling_since = NULL,
                    strict_settling_job_id = NULL
                WHERE strict_settling_job_id IS NOT NULL
                  AND strict_settling_job_id NOT IN (
                      SELECT job_id FROM jobs
                      WHERE state = ? AND (not_before IS NULL OR not_before <= ?)
                  )
                """,
                (str(JobState.QUEUED), ts),
            )

        return affected

    def tune_job(
        self,
        job_id: str,
        updates: Mapping[str, Any],
        now: float | None = None,
        *,
        relax_require: Sequence[str] | None = None,
    ) -> JobRecord:
        """Live-update scheduling knobs for a queued or pending job.

        Optional ``relax_require`` moves listed selector keys (or ``"all"``) from
        ``require`` into ``prefer`` atomically inside the write transaction.
        """
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _TUNABLE_JOB_FIELDS
        if unknown:
            raise ValidationError(f"unsupported tune fields: {sorted(unknown)}")
        relax_keys = [str(k).strip() for k in (relax_require or ()) if str(k).strip()]
        if not updates and not relax_keys:
            return self.get_job(job_id)

        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            if job.state == JobState.RUNNING:
                if job.spec.protected_node_id:
                    raise ConflictError("protected job execution and placement cannot be changed")
                disallowed = sorted(k for k in updates if k != "timeout_sec")
                if relax_keys:
                    disallowed.append("relax_require")
                if disallowed:
                    raise ConflictError(
                        f"cannot tune job {job_id!r} in state 'running' for field(s) "
                        f"{', '.join(disallowed)}; only monotonic timeout_sec extension is allowed while running"
                    )
                raw_timeout = updates.get("timeout_sec")
                if (
                    raw_timeout is None
                    or isinstance(raw_timeout, bool)
                    or not isinstance(raw_timeout, (int, float))
                    or not math.isfinite(float(raw_timeout))
                    or float(raw_timeout) <= 0.0
                ):
                    raise ValidationError("timeout_sec must be a finite number > 0")
                new_timeout = float(raw_timeout)
                if job.cancel_requested or job.preempt_requested:
                    reason = "cancelling" if job.cancel_requested else "preempting"
                    raise ConflictError(
                        f"cannot extend timeout_sec on job {job_id!r} while {reason}"
                    )
                cur_timeout = effective_wall_timeout_sec(job)
                if cur_timeout is None:
                    raise ConflictError(
                        f"cannot set finite timeout_sec={new_timeout:g} on unbounded running job {job_id!r}"
                    )
                if new_timeout <= cur_timeout:
                    raise ConflictError(
                        f"cannot shrink or keep timeout_sec on running job {job_id!r} "
                        f"(requested {new_timeout:g}s <= current {cur_timeout:g}s); "
                        "only strictly increasing timeout_sec is allowed while running"
                    )
                spec_dict = job.spec.to_dict()
                spec_dict["timeout_sec"] = new_timeout
                new_spec = JobSpec.from_dict(spec_dict)
                new_spec.validate()
                tx.execute(
                    "UPDATE jobs SET spec_json = ? WHERE job_id = ?",
                    (json.dumps(new_spec.to_dict(), sort_keys=True), job_id),
                )
                updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                assert updated is not None
                return self._row_to_job(updated)

            if job.state not in (JobState.QUEUED, JobState.PENDING):
                raise ConflictError(
                    f"cannot tune job {job_id!r} in state {job.state.value!r}"
                )

            if job.spec.protected_node_id:
                # Only the ordering fields excluded from the gateway's durable
                # execution digest may change after submission.
                ordering = {"priority", "est_sec", "max_wait_sec", "max_strict_wait_sec", "max_jumps", "queue"}
                if relax_keys or not ordering.issuperset(updates):
                    raise ConflictError("protected job execution and placement cannot be changed")
            spec_dict = job.spec.to_dict()
            for key, value in updates.items():
                spec_dict[key] = value
            if "est_sec" in updates:
                spec_dict["est_sec_auto"] = False
                spec_dict.pop("est_sec_declared", None)
                spec_dict.pop("est_sec_calibrated_from", None)
            if relax_keys:
                req_map = dict(spec_dict.get("require") or {})
                pref_map = dict(spec_dict.get("prefer") or {})
                target_keys = list(req_map.keys()) if "all" in relax_keys else relax_keys
                for rk in target_keys:
                    if rk in req_map:
                        val = req_map.pop(rk)
                        if rk not in pref_map:
                            pref_map[rk] = val
                spec_dict["require"] = req_map
                spec_dict["prefer"] = pref_map
            # fs-8yh1: Tuning --quiesce soft|none on an exclusive_bench job must relax
            # strict admission instead of staying forced-strict via workload_class.
            if (
                "quiesce" in updates
                and str(spec_dict.get("quiesce", "")).lower()
                in ("soft", "none", "headroom", "paired", "abba")
                and str(spec_dict.get("workload_class", "")).lower() == "exclusive_bench"
            ):
                spec_dict["workload_class"] = WorkloadClass.GPU_DECODE.value
            new_spec = JobSpec.from_dict(spec_dict)
            new_spec.validate()

            queue_changed = new_spec.queue != job.queue
            if queue_changed:
                self._ensure_queue_exists_locked(tx, new_spec.queue, new_spec.workload_class, ts)

            new_jumps = 0 if queue_changed else job.jumps_suffered

            tx.execute(
                """
                UPDATE jobs
                SET queue = ?,
                    priority = ?,
                    est_sec = ?,
                    max_wait_sec = ?,
                    max_jumps = ?,
                    workload_class = ?,
                    spec_json = ?,
                    jumps_suffered = ?
                WHERE job_id = ?
                """,
                (
                    new_spec.queue,
                    int(new_spec.priority),
                    float(new_spec.est_sec),
                    float(new_spec.effective_max_wait_sec),
                    int(new_spec.max_jumps),
                    new_spec.workload_class.value,
                    json.dumps(new_spec.to_dict(), sort_keys=True),
                    new_jumps,
                    job_id,
                ),
            )
            tx.execute(
                """
                UPDATE nodes
                SET reserved_strict_job_id = NULL,
                    reserved_strict_since = NULL,
                    strict_settling_since = NULL,
                    strict_settling_job_id = NULL
                WHERE reserved_strict_job_id = ?
                """,
                (job_id,),
            )
            tx.execute(
                "UPDATE nodes SET strict_settling_since = NULL, strict_settling_job_id = NULL WHERE strict_settling_job_id = ?",
                (job_id,),
            )
            tx.execute(
                "UPDATE nodes SET strict_yield_until = NULL, strict_yield_job_id = NULL WHERE strict_yield_job_id = ?",
                (job_id,),
            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def preempt_job(
        self,
        job_id: str,
        *,
        requeue: bool = True,
        reason: str = "preempted_by:operator",
        now: float | None = None,
    ) -> JobRecord:
        """Explicit operator override to cooperatively preempt a running job (fs-yard)."""
        ts = float(now if now is not None else time.time())
        cleaned_reason = sanitize_log_line(reason, max_len=200) or "preempted_by:operator"
        if not requeue:
            return self.cancel_job(job_id, now=ts, reason=cleaned_reason)
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            if job.spec.protected_node_id:
                raise ConflictError("protected jobs cannot be requeued")
            if job.state != JobState.RUNNING:
                raise ConflictError(
                    f"cannot preempt job {job_id!r} in state {job.state.value!r}; job must be running"
                )
            tx.execute(
                """
                UPDATE jobs
                SET preempt_requested = 1,
                    pause_requested = 0,
                    preempted_by = ?,
                    failure_reason = ?
                WHERE job_id = ?
                """,
                (cleaned_reason, cleaned_reason, job_id),
            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def cancel_job(
        self,
        job_id: str,
        now: float | None = None,
        *,
        reason: str | None = None,
    ) -> JobRecord:
        ts = float(now if now is not None else time.time())
        with self._write_tx(job_changes=True) as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)

            if job.state in (JobState.QUEUED, JobState.PENDING):
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        finished_at = ?,
                        cancel_requested = 1,
                        pause_requested = 0,
                        failure_reason = ?
                    WHERE job_id = ?
                    """,
                    (str(JobState.CANCELLED), ts, reason or "cancelled", job_id),
                )
                tx.execute(
                    """
                    UPDATE nodes
                    SET reserved_strict_job_id = NULL,
                        reserved_strict_since = NULL,
                        strict_settling_since = NULL,
                        strict_settling_job_id = NULL
                    WHERE reserved_strict_job_id = ?
                    """,
                    (job_id,),
                )
                tx.execute(
                    "UPDATE nodes SET strict_settling_since = NULL, strict_settling_job_id = NULL WHERE strict_settling_job_id = ?",
                    (job_id,),
                )
                tx.execute(
                    "UPDATE nodes SET strict_yield_until = NULL, strict_yield_job_id = NULL WHERE strict_yield_job_id = ?",
                    (job_id,),
                )
                self._resolve_dependents_locked(tx, job_id, JobState.CANCELLED, ts)
            elif job.state == JobState.RUNNING:
                tx.execute(
                    """
                    UPDATE jobs
                    SET cancel_requested = 1,
                        pause_requested = 0,
                        failure_reason = COALESCE(?, failure_reason, 'cancel_requested')
                    WHERE job_id = ?
                    """,
                    (reason, job_id),
                )

            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    # ------------------------------------------------------------------
    # Read-Only Queries (Strictly Zero Mutations)
    # ------------------------------------------------------------------

    def get_job(self, job_id: str) -> JobRecord:
        rows = self._read_execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            raise NotFoundError(f"job {job_id!r} not found")
        return self._row_to_job(rows[0])

    def get_job_state(self, job_id: str) -> JobState:
        """Lightweight single-column state read avoiding ``spec_json``/``receipt_json`` parsing."""
        rows = self._read_execute("SELECT state FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            raise NotFoundError(f"job {job_id!r} not found")
        return JobState(str(rows[0]["state"]))

    def job_states(
        self,
        job_ids: Sequence[str],
        *,
        wait_ms: int = 0,
        shutdown_event: threading.Event | None = None,
        acquire_long_poll: Callable[[], bool] | None = None,
        release_long_poll: Callable[[], None] | None = None,
        on_degraded: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Read exact IDs, optionally waiting for a committed transition.

        Reads execute outside both ``self._lock`` and ``self._job_change`` so a slow or
        retrying read never blocks concurrent writers, while comparing ``_job_generation``
        captured before the read closes any lost-wakeup window.
        """
        if not 1 <= len(job_ids) <= 256 or isinstance(job_ids, (str, bytes)):
            raise ValidationError("expected 1..256 job IDs")
        if type(wait_ms) is not int or not 0 <= wait_ms <= 5000:
            raise ValidationError("wait_ms must be an integer in 0..5000")
        ids = tuple(dict.fromkeys(job_ids))
        sql = (
            "SELECT job_id, state, node_id, exit_code, substr(failure_reason,1,512) AS failure_reason FROM jobs "
            f"WHERE job_id IN ({','.join('?' for _ in ids)})"
        )
        deadline = time.monotonic() + wait_ms / 1000
        initial = None
        long_poll_acquired = False
        try:
            while True:
                with self._job_change:
                    if self._closed:
                        raise RuntimeError("StateStore is closed")
                    version = self._job_generation
                rows = self._read_execute(sql, ids)
                states = {r["job_id"]: r["state"] for r in rows}
                missing = [jid for jid in ids if jid not in states]
                remaining = deadline - time.monotonic()
                if (
                    missing
                    or remaining <= 0
                    or (shutdown_event is not None and shutdown_event.is_set())
                    or any(s in TERMINAL_JOB_STATES for s in states.values())
                    or (initial is not None and states != initial)
                ):
                    break
                initial = states
                with self._job_change:
                    if self._closed:
                        if shutdown_event is not None:
                            break
                        raise RuntimeError("StateStore is closed")
                    if shutdown_event is not None and shutdown_event.is_set():
                        break
                    if self._job_generation != version:
                        continue
                    if not long_poll_acquired:
                        if acquire_long_poll is not None and not acquire_long_poll():
                            if on_degraded is not None:
                                on_degraded()
                            break
                        long_poll_acquired = True
                    if not self._job_change.wait_for(
                        lambda: (
                            self._closed
                            or (shutdown_event is not None and shutdown_event.is_set())
                            or self._job_generation != version
                        ),
                        timeout=remaining,
                    ):
                        break
                    if shutdown_event is not None and shutdown_event.is_set():
                        break
                    if self._closed and shutdown_event is not None:
                        break
        finally:
            if long_poll_acquired and release_long_poll is not None:
                release_long_poll()
        return {"jobs": [dict(row) for row in rows], "missing": missing}

    def job_history(self, *, limit: int = 50, before: str | None = None) -> dict[str, Any]:
        """Newest first. Seek on the index, including when the boundary row was GC'd."""
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValidationError("history limit must be in 1..200")
        where = ""
        params: tuple[Any, ...] = ()
        if before is not None:
            try:
                stamp, jid = before.split(",", 1)
                ts = float(stamp)
                if not math.isfinite(ts) or not jid or len(jid) > 128:
                    raise ValueError
            except (AttributeError, ValueError) as exc:
                raise ValidationError("invalid history cursor") from exc
            where = "WHERE (created_at, job_id) < (?, ?)"
            params = (ts, jid)
        rows = self._read_execute(
            "SELECT job_id, state, queue, owner, node_id, created_at, started_at, finished_at, exit_code "
            f"FROM jobs {where} ORDER BY created_at DESC, job_id DESC LIMIT ?",
            (*params, limit + 1),
        )
        cursor = None
        if len(rows) > limit:
            last = rows[limit - 1]
            cursor = f"{last['created_at']},{last['job_id']}"
        return {"jobs": [dict(row) for row in rows[:limit]], "next_cursor": cursor}

    def list_jobs(
        self,
        *,
        state: JobState | str | None = None,
        queue: str | None = None,
        node_id: str | None = None,
        owner: str | None = None,
        owner_prefix: str | None = None,
        group: str | None = None,
        tag: str | None = None,
        include_terminal: bool = True,
        limit: int = 100,
    ) -> list[JobRecord]:
        if owner is not None and owner_prefix is not None:
            raise ValidationError("cannot specify both owner and owner_prefix")
        validated_prefix = (
            validate_owner_prefix(owner_prefix) if owner_prefix is not None else None
        )
        clauses: list[str] = []
        params: list[Any] = []
        if state is not None:
            clauses.append("state = ?")
            params.append(str(state))
        elif not include_terminal:
            placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
            clauses.append(f"state IN ({placeholders})")
            params.extend(str(s) for s in ACTIVE_JOB_STATES)
        if queue is not None:
            clauses.append("queue = ?")
            params.append(queue)
        if node_id is not None:
            clauses.append("node_id = ?")
            params.append(node_id)
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        elif validated_prefix is not None:
            clauses.append("owner >= ?")
            params.append(validated_prefix)
            upper = owner_prefix_upper_bound(validated_prefix)
            if upper is not None:
                clauses.append("owner < ?")
                params.append(upper)
        cleaned_tag = tag.strip() if tag is not None else None
        if cleaned_tag and _is_safe_ascii_instr_literal(cleaned_tag):
            clauses.append("instr(tags_json, ?) > 0")
            params.append(f'"{cleaned_tag}"')
        if group is not None and _is_safe_ascii_instr_literal(group):
            clauses.append("instr(spec_json, ?) > 0")
            params.append(f'"{group}"')

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        from_clause = (
            "FROM jobs INDEXED BY idx_jobs_owner_state"
            if validated_prefix is not None
            else "FROM jobs"
        )
        sql = (
            f"SELECT * {from_clause} {where} "
            "ORDER BY created_at DESC, job_id DESC"
        )
        needs_post_filter = (group is not None) or (tag is not None)
        if not needs_post_filter:
            if limit > 0:
                sql += " LIMIT ?"
                params.append(int(limit))
            rows = self._read_execute(sql, tuple(params))
            return [self._row_to_job(r) for r in rows]

        # Stream in bounded batches when post-filtering by group/tag so large historical
        # tables do not materialize every row before applying ``limit``.
        max_attempts = 8
        deadline = time.monotonic() + _SQLITE_RETRY_BUDGET_SEC
        query_params = tuple(params)
        for attempt in range(max_attempts):
            try:
                jobs: list[JobRecord] = []
                if self._is_memory:
                    with self._lock:
                        cur = self._get_conn().execute(sql, query_params)
                        try:
                            while True:
                                batch = cur.fetchmany(256)
                                if not batch:
                                    break
                                for r in batch:
                                    j = self._row_to_job(r)
                                    if group is not None and j.group != group:
                                        continue
                                    if tag is not None and cleaned_tag not in j.tags:
                                        continue
                                    jobs.append(j)
                                    if limit > 0 and len(jobs) >= int(limit):
                                        return jobs
                        finally:
                            cur.close()
                    return jobs
                cur = self._get_conn().execute(sql, query_params)
                try:
                    while True:
                        batch = cur.fetchmany(256)
                        if not batch:
                            break
                        for r in batch:
                            j = self._row_to_job(r)
                            if group is not None and j.group != group:
                                continue
                            if tag is not None and cleaned_tag not in j.tags:
                                continue
                            jobs.append(j)
                            if limit > 0 and len(jobs) >= int(limit):
                                return jobs
                finally:
                    cur.close()
                return jobs
            except sqlite3.OperationalError as exc:
                if (
                    _is_busy_error(exc)
                    and attempt + 1 < max_attempts
                    and time.monotonic() < deadline
                ):
                    time.sleep(min(0.04, 0.003 * (attempt + 1)))
                    continue
                raise
        return []  # pragma: no cover

    def build_cluster_status(
        self,
        *,
        policy: SchedulingPolicy | None = None,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        tag: str | None = None,
        owner: str | None = None,
        owner_prefix: str | None = None,
        limit: int = 100,
        now: float | None = None,
        pending_restart_when_idle: bool = False,
        restart_remaining_timeout_sec: float | None = None,
        restart_waiting_job_ids: Sequence[str] | None = None,
    ) -> ClusterStatus:
        """Strictly read-only cluster snapshot for ``GET /v1/status``."""
        if owner is not None and owner_prefix is not None:
            raise ValidationError("cannot specify both owner and owner_prefix")
        validated_prefix = (
            validate_owner_prefix(owner_prefix) if owner_prefix is not None else None
        )
        ts = float(now if now is not None else time.time())
        sched = policy if policy is not None else BoPFAgedSJFPolicy()
        nodes = self.list_nodes()
        queues = self.list_queues()
        queue_map = {q.name: q for q in queues}
        jobs = self.list_jobs(
            queue=queue,
            owner=owner,
            owner_prefix=validated_prefix,
            tag=tag,
            include_terminal=include_terminal,
            limit=limit,
        )

        active_rows = self._read_execute(
            "SELECT * FROM jobs WHERE state = ?", (str(JobState.RUNNING),)
        )
        all_active_jobs = [self._row_to_job(r) for r in active_rows]
        if nodes and any(j.spec.mem_gb_calibrated_from for j in all_active_jobs):
            all_active_jobs = self._apply_calibrated_mem_caps(all_active_jobs, nodes, sched)
        if nodes and any(j.spec.mem_gb_calibrated_from for j in jobs):
            jobs = self._apply_calibrated_mem_caps(jobs, nodes, sched)
        if queue is not None:
            queued_rows = self._read_execute(
                "SELECT * FROM jobs WHERE state = ? AND queue = ?",
                (str(JobState.QUEUED), queue),
            )
            eta_active = [j for j in all_active_jobs if j.queue == queue]
        else:
            queued_rows = self._read_execute(
                "SELECT * FROM jobs WHERE state = ?",
                (str(JobState.QUEUED),),
            )
            eta_active = all_active_jobs
        queued_jobs = [self._row_to_job(r) for r in queued_rows]
        if nodes and any(j.spec.mem_gb_calibrated_from for j in queued_jobs):
            queued_jobs = self._apply_calibrated_mem_caps(queued_jobs, nodes, sched)

        waiting_ids = (
            [str(jid) for jid in restart_waiting_job_ids]
            if restart_waiting_job_ids is not None
            else (
                sorted(j.job_id for j in all_active_jobs)
                if pending_restart_when_idle
                else []
            )
        )
        rankings: list[dict[str, Any]] = []
        if include_why:
            owner_configs = {o.owner: o for o in self.list_owners()}
            owner_usage = self._compute_owner_usage_readonly(ts)
            if isinstance(sched, BoPFAgedSJFPolicy):
                rankings = sched.explain_ranking(
                    queued_jobs,
                    queue_map,
                    nodes,
                    all_active_jobs,
                    ts,
                    owner_configs=owner_configs,
                    owner_usage_sec=owner_usage,
                    coordinator_draining_for_restart=bool(pending_restart_when_idle),
                    restart_remaining_timeout_sec=restart_remaining_timeout_sec,
                    restart_waiting_job_ids=waiting_ids,
                )
            else:
                rankings = sched.explain_ranking(
                    queued_jobs,
                    queue_map,
                    nodes,
                    all_active_jobs,
                    ts,
                )

        etas = estimate_queue_etas(
            [*eta_active, *queued_jobs],
            queue_map,
            nodes,
            ts,
            policy=sched,
            all_active_jobs=all_active_jobs,
        )
        return ClusterStatus(
            nodes=nodes,
            queues=queues,
            jobs=jobs,
            rankings=rankings,
            server_time=ts,
            etas=etas,
            pending_restart_when_idle=bool(pending_restart_when_idle),
            restart_remaining_timeout_sec=(
                float(restart_remaining_timeout_sec)
                if (pending_restart_when_idle and restart_remaining_timeout_sec is not None)
                else None
            ),
            restart_waiting_job_ids=waiting_ids if pending_restart_when_idle else [],
        )

    # ------------------------------------------------------------------
    # Lightweight Block-Reason & Node-Idle Rollups (fast-worker stats)
    # ------------------------------------------------------------------

    def record_stats_sample(
        self,
        *,
        policy: SchedulingPolicy | None = None,
        dt_sec: float = 10.0,
        now: float | None = None,
        node_stale_sec: float = 15.0,
        coordinator_draining_for_restart: bool = False,
    ) -> dict[str, int]:
        """Record one point-in-time node-state & block-reason rollup sample."""
        from .stats import classify_stats_sample

        ts = float(now if now is not None else time.time())
        nodes = self.list_nodes()
        queues = {q.name: q for q in self.list_queues()}
        live_rows = self._read_execute(
            "SELECT * FROM jobs WHERE state IN (?, ?)",
            (str(JobState.RUNNING), str(JobState.QUEUED)),
        )
        active_jobs: list[JobRecord] = []
        queued_jobs: list[JobRecord] = []
        for r in live_rows:
            rec = self._row_to_job(r)
            if rec.state == JobState.RUNNING:
                active_jobs.append(rec)
            elif rec.state == JobState.QUEUED:
                queued_jobs.append(rec)

        sched_stats = policy if policy is not None else BoPFAgedSJFPolicy()
        if nodes:
            if any(j.spec.mem_gb_calibrated_from for j in active_jobs):
                active_jobs = self._apply_calibrated_mem_caps(active_jobs, nodes, sched_stats)
            if any(j.spec.mem_gb_calibrated_from for j in queued_jobs):
                queued_jobs = self._apply_calibrated_mem_caps(queued_jobs, nodes, sched_stats)

        node_inc, block_inc = classify_stats_sample(
            nodes=nodes,
            queues=queues,
            active_jobs=active_jobs,
            queued_jobs=queued_jobs,
            now=ts,
            dt_sec=dt_sec,
            policy=policy,
            node_stale_sec=node_stale_sec,
            coordinator_draining_for_restart=coordinator_draining_for_restart,
        )
        if not node_inc and not block_inc:
            return {"node_rows": 0, "block_rows": 0}

        with self._write_tx() as tx:
            if node_inc:
                tx.executemany(
                    """
                    INSERT INTO stats_node_rollups (
                        bucket_ts, node_id, state, reason, sample_sec, samples
                    ) VALUES (?, ?, ?, ?, ?, 1)
                    ON CONFLICT(bucket_ts, node_id, state, reason) DO UPDATE SET
                        sample_sec = sample_sec + excluded.sample_sec,
                        samples = samples + 1
                    """,
                    node_inc,
                )
            if block_inc:
                tx.executemany(
                    """
                    INSERT INTO stats_block_rollups (
                        bucket_ts, queue, node_id, reason, blocker, wait_job_sec, samples
                    ) VALUES (?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(bucket_ts, queue, node_id, reason, blocker) DO UPDATE SET
                        wait_job_sec = wait_job_sec + excluded.wait_job_sec,
                        samples = samples + 1
                    """,
                    block_inc,
                )
        return {"node_rows": len(node_inc), "block_rows": len(block_inc)}

    def build_cluster_stats(
        self,
        *,
        since_sec: float = 86400.0,
        queue: str | None = None,
        node_id: str | None = None,
        policy: SchedulingPolicy | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Strictly read-only cluster statistics report for ``GET /v1/stats``."""
        from .stats import MAX_STATS_WINDOW_SEC, STATS_BUCKET_SEC, compute_cluster_stats

        if isinstance(since_sec, bool) or not isinstance(since_sec, (int, float)):
            raise ValidationError("since_sec must be a finite number > 0")
        win = float(since_sec)
        if not math.isfinite(win) or win <= 0.0 or win > MAX_STATS_WINDOW_SEC:
            raise ValidationError(
                f"since_sec must be > 0 and <= {int(MAX_STATS_WINDOW_SEC)}"
            )

        ts = float(now if now is not None else time.time())
        t0 = ts - win
        bucket_cutoff = int(t0 // STATS_BUCKET_SEC) * STATS_BUCKET_SEC

        nodes = self.list_nodes()
        job_rows = self._read_execute(
            """
            SELECT * FROM jobs
            WHERE (enqueued_at >= ? AND enqueued_at <= ?)
               OR (started_at IS NOT NULL AND started_at <= ? AND (finished_at IS NULL OR finished_at >= ?))
               OR (finished_at IS NOT NULL AND finished_at >= ? AND enqueued_at <= ?)
               OR (state IN ('queued', 'running') AND enqueued_at <= ?)
            """,
            (t0, ts, ts, t0, t0, ts, ts),
        )
        jobs = [self._row_to_job(r) for r in job_rows]
        if nodes and any(j.spec.mem_gb_calibrated_from for j in jobs):
            sched_stats = policy if policy is not None else BoPFAgedSJFPolicy()
            jobs = self._apply_calibrated_mem_caps(jobs, nodes, sched_stats)

        node_rollups = [
            dict(r)
            for r in self._read_execute(
                """
                SELECT node_id, state, reason,
                       SUM(sample_sec) AS sample_sec,
                       SUM(samples) AS samples
                FROM stats_node_rollups
                WHERE bucket_ts >= ? AND bucket_ts <= ?
                GROUP BY node_id, state, reason
                """,
                (bucket_cutoff, int(ts)),
            )
        ]
        block_rollups = [
            dict(r)
            for r in self._read_execute(
                """
                SELECT queue, node_id, reason, blocker,
                       SUM(wait_job_sec) AS wait_job_sec,
                       SUM(samples) AS samples
                FROM stats_block_rollups
                WHERE bucket_ts >= ? AND bucket_ts <= ?
                GROUP BY queue, node_id, reason, blocker
                """,
                (bucket_cutoff, int(ts)),
            )
        ]
        return compute_cluster_stats(
            jobs=jobs,
            nodes=nodes,
            node_rollups=node_rollups,
            block_rollups=block_rollups,
            window_start=t0,
            window_end=ts,
            queue_filter=queue,
            node_filter=node_id,
            policy=policy,
        )

    def prune_old_stat_rollups(
        self,
        older_than_sec: float = 30.0 * 86400.0,
        *,
        dry_run: bool = False,
        now: float | None = None,
    ) -> int:
        """Delete 5-minute stat rollup buckets older than ``older_than_sec``."""
        from .stats import STATS_BUCKET_SEC

        if isinstance(older_than_sec, bool) or not isinstance(older_than_sec, (int, float)):
            raise ValidationError("older_than_sec must be a finite number >= 0")
        age_sec = float(older_than_sec)
        if not math.isfinite(age_sec) or age_sec < 0.0:
            raise ValidationError("older_than_sec must be a finite number >= 0")
        if not isinstance(dry_run, bool):
            raise ValidationError("dry_run must be a boolean")

        ts = float(now if now is not None else time.time())
        cutoff_bucket = int((ts - age_sec) // STATS_BUCKET_SEC) * STATS_BUCKET_SEC
        if dry_run:
            n_rows = self._read_execute(
                "SELECT COUNT(*) AS c FROM stats_node_rollups WHERE bucket_ts < ?",
                (cutoff_bucket,),
            )
            b_rows = self._read_execute(
                "SELECT COUNT(*) AS c FROM stats_block_rollups WHERE bucket_ts < ?",
                (cutoff_bucket,),
            )
            return int(n_rows[0]["c"]) + int(b_rows[0]["c"])

        has_old_rollups = bool(
            self._read_execute(
                "SELECT 1 FROM stats_node_rollups WHERE bucket_ts < ? LIMIT 1",
                (cutoff_bucket,),
            )
        ) or bool(
            self._read_execute(
                "SELECT 1 FROM stats_block_rollups WHERE bucket_ts < ? LIMIT 1",
                (cutoff_bucket,),
            )
        )
        if not has_old_rollups:
            return 0

        with self._write_tx() as tx:
            c1 = tx.execute(
                "DELETE FROM stats_node_rollups WHERE bucket_ts < ?",
                (cutoff_bucket,),
            ).rowcount
            c2 = tx.execute(
                "DELETE FROM stats_block_rollups WHERE bucket_ts < ?",
                (cutoff_bucket,),
            ).rowcount
        return max(0, int(c1)) + max(0, int(c2))

    # ------------------------------------------------------------------
    # Bundle Metadata & Soldered-SSD Disk GC (K11)
    # ------------------------------------------------------------------

    def record_bundle(
        self,
        bundle_id: str,
        sha256: str | None,
        size_bytes: int,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO bundles (bundle_id, sha256, size_bytes, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(bundle_id) DO UPDATE SET
                    sha256 = excluded.sha256,
                    size_bytes = excluded.size_bytes,
                    created_at = excluded.created_at
                """,
                (bundle_id, sha256, int(size_bytes), ts),
            )
            self._bundle_touch_gen[bundle_id] = self._bundle_touch_gen.get(bundle_id, 0) + 1
        return {
            "bundle_id": bundle_id,
            "sha256": sha256,
            "size_bytes": int(size_bytes),
            "created_at": ts,
        }

    def touch_bundle(
        self,
        bundle_id: str,
        *,
        expected_size_bytes: int | None = None,
        now: float | None = None,
    ) -> bool:
        """Atomically refresh ``created_at`` for an existing bundle row without inserting.

        Returns ``True`` iff a matching row existed (preventing concurrent ``HEAD``
        dedup probes from resurrecting a bundle deleted by ``gc_completed_artifacts``).
        """
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            if expected_size_bytes is not None:
                cur = tx.execute(
                    """
                    UPDATE bundles
                    SET created_at = CASE WHEN created_at < ? THEN ? ELSE created_at END
                    WHERE bundle_id = ? AND size_bytes = ?
                    """,
                    (ts, ts, bundle_id, int(expected_size_bytes)),
                )
            else:
                cur = tx.execute(
                    """
                    UPDATE bundles
                    SET created_at = CASE WHEN created_at < ? THEN ? ELSE created_at END
                    WHERE bundle_id = ?
                    """,
                    (ts, ts, bundle_id),
                )
            touched = int(cur.rowcount or 0) > 0
            if touched:
                self._bundle_touch_gen[bundle_id] = self._bundle_touch_gen.get(bundle_id, 0) + 1
            return touched

    def get_bundle(self, bundle_id: str) -> dict[str, Any]:
        rows = self._read_execute(
            "SELECT bundle_id, sha256, size_bytes, created_at FROM bundles WHERE bundle_id = ?",
            (bundle_id,),
        )
        if not rows:
            raise NotFoundError(f"bundle {bundle_id!r} not found")
        r = rows[0]
        return {
            "bundle_id": str(r["bundle_id"]),
            "sha256": r["sha256"],
            "size_bytes": int(r["size_bytes"]),
            "created_at": float(r["created_at"]),
        }

    @staticmethod
    def _is_bundle_active_locked(tx: sqlite3.Connection, bundle_id: str) -> bool:
        placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
        rows = tx.execute(
            f"SELECT spec_json FROM jobs WHERE state IN ({placeholders})",
            tuple(str(s) for s in ACTIVE_JOB_STATES),
        ).fetchall()
        for r in rows:
            try:
                spec_d = json.loads(r["spec_json"])
                if spec_d.get("bundle_id") == bundle_id:
                    return True
            except (ValueError, TypeError):
                continue
        return False

    def gc_completed_artifacts(
        self,
        storage_dir: str | Path,
        max_total_mib: float = 1024.0,
        retention_days: float = 14.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Prune completed job logs, artifacts, and unreferenced bundles (K11).

        Never deletes files belonging to active (pending, queued, running) jobs.
        Scans disk before querying SQLite, protects fresh unlinked entries under
        a 60s grace period, and re-verifies bundle liveness under the store lock
        immediately prior to deleting each bundle file + metadata row.
        """
        root = Path(storage_dir)
        if not root.exists():
            return {
                "deleted_items": 0,
                "deleted_paths": [],
                "freed_bytes": 0,
                "remaining_bytes": 0,
            }

        ts = float(now if now is not None else time.time())
        cutoff_ts = ts - max(0.0, float(retention_days)) * 86400.0
        max_bytes = int(max(0.0, float(max_total_mib)) * 1024 * 1024)
        unlinked_grace_sec = 60.0

        def _entry_size_and_mtime(p: Path) -> tuple[int, float]:
            if p.is_file() or p.is_symlink():
                try:
                    st = p.stat()
                    return st.st_size, st.st_mtime
                except OSError:
                    return 0, ts
            total = 0
            try:
                max_mtime = p.stat().st_mtime
            except OSError:
                max_mtime = ts
            for child in p.rglob("*"):
                try:
                    cst = child.stat()
                    if cst.st_mtime > max_mtime:
                        max_mtime = cst.st_mtime
                    if child.is_file():
                        total += cst.st_size
                except OSError:
                    pass
            return total, max_mtime

        def _item_id_from_name(name: str) -> str:
            for suffix in (".tar.gz", ".tgz", ".log", ".json", ".txt"):
                if name.endswith(suffix):
                    return name[: -len(suffix)]
            return name

        # 1. Scan disk entries FIRST (before querying SQLite) so concurrently
        #    created active jobs/bundles cannot appear in the scan unseen by DB.
        #    Tuple: (entry, kind, item_id, size_bytes, mtime)
        scanned: list[tuple[Path, str, str, int, float]] = []
        for kind in ("logs", "artifacts", "bundles"):
            subdir = root / kind
            if not subdir.is_dir():
                continue
            for entry in sorted(subdir.iterdir()):
                item_id = _item_id_from_name(entry.name)
                size, mtime = _entry_size_and_mtime(entry)
                scanned.append((entry, kind, item_id, size, mtime))

        # 2. Query SQLite active job IDs, referenced active bundle IDs, and timestamps
        #    using targeted queries instead of scanning every historical job's spec_json.
        active_states = tuple(str(s) for s in ACTIVE_JOB_STATES)
        active_ph = ",".join("?" for _ in active_states)
        active_rows = self._read_execute(
            f"SELECT job_id, spec_json FROM jobs WHERE state IN ({active_ph})",
            active_states,
        )
        active_job_ids: set[str] = set()
        active_bundle_ids: set[str] = set()
        for r in active_rows:
            active_job_ids.add(str(r["job_id"]))
            try:
                spec_d = json.loads(r["spec_json"])
                bid = spec_d.get("bundle_id")
                if isinstance(bid, str) and bid:
                    active_bundle_ids.add(bid)
            except (ValueError, TypeError, AttributeError):
                pass

        finished_times: dict[str, float] = {}
        disk_job_ids = sorted(
            {
                item_id
                for _, kind, item_id, _, _ in scanned
                if kind != "bundles" and item_id not in active_job_ids
            }
        )
        for offset in range(0, len(disk_job_ids), 500):
            chunk = disk_job_ids[offset : offset + 500]
            ph = ",".join("?" for _ in chunk)
            for r in self._read_execute(
                f"SELECT job_id, finished_at FROM jobs WHERE job_id IN ({ph}) AND finished_at IS NOT NULL",
                tuple(chunk),
            ):
                finished_times[str(r["job_id"])] = float(r["finished_at"])

        bundle_last_created: dict[str, float] = {}
        disk_bundle_ids = sorted(
            {
                item_id
                for _, kind, item_id, _, _ in scanned
                if kind == "bundles" and item_id not in active_bundle_ids
            }
        )
        if disk_bundle_ids:
            # Key on immutable created_at (never mutable enqueued_at) and ignore DEP_FAILED
            # jobs so an immediately terminal dependency-failed job cannot clear HEAD grace.
            excluded_states = (*active_states, str(JobState.DEP_FAILED))
            excl_ph = ",".join("?" for _ in excluded_states)
            used_json_extract = True
            for offset in range(0, len(disk_bundle_ids), 500):
                chunk = disk_bundle_ids[offset : offset + 500]
                b_ph = ",".join("?" for _ in chunk)
                try:
                    b_created_rows = self._read_execute(
                        f"""
                        SELECT json_extract(spec_json, '$.bundle_id') AS bundle_id,
                               MAX(created_at) AS max_created_at
                        FROM jobs
                        WHERE state NOT IN ({excl_ph})
                          AND created_at IS NOT NULL
                          AND spec_json LIKE '%"bundle_id"%'
                          AND json_extract(spec_json, '$.bundle_id') IN ({b_ph})
                        GROUP BY json_extract(spec_json, '$.bundle_id')
                        """,
                        (*excluded_states, *chunk),
                    )
                    for r in b_created_rows:
                        bid = r["bundle_id"]
                        if isinstance(bid, str) and bid and r["max_created_at"] is not None:
                            crt_ts = float(r["max_created_at"])
                            prev_crt = bundle_last_created.get(bid)
                            if prev_crt is None or crt_ts > prev_crt:
                                bundle_last_created[bid] = crt_ts
                except sqlite3.OperationalError as exc:
                    if not _is_json_extract_error(exc):
                        raise
                    used_json_extract = False
                    bundle_last_created.clear()
                    break
            if not used_json_extract:
                disk_bundle_set = set(disk_bundle_ids)
                fallback_rows = self._read_execute(
                    f"""
                    SELECT created_at, spec_json
                    FROM jobs
                    WHERE state NOT IN ({excl_ph})
                      AND created_at IS NOT NULL
                      AND spec_json LIKE '%"bundle_id"%'
                    """,
                    excluded_states,
                )
                for r in fallback_rows:
                    try:
                        bid = json.loads(r["spec_json"]).get("bundle_id")
                    except (ValueError, TypeError, AttributeError):
                        continue
                    if isinstance(bid, str) and bid in disk_bundle_set:
                        crt_ts = float(r["created_at"])
                        prev_crt = bundle_last_created.get(bid)
                        if prev_crt is None or crt_ts > prev_crt:
                            bundle_last_created[bid] = crt_ts

        with self._lock:
            bundle_rows = self._read_execute("SELECT bundle_id, created_at FROM bundles")
            touch_gens_snap = dict(self._bundle_touch_gen)
            submit_gens_snap = dict(self._bundle_last_submit_gen)
        bundle_times = {str(r["bundle_id"]): float(r["created_at"]) for r in bundle_rows}

        # Tuple: (sort_ts, size_bytes, path, kind, item_id, observed_bundle_ts, observed_touch_gen)
        deletable: list[tuple[float, int, Path, str, str, float | None, int]] = []
        protected_bytes = 0

        for entry, kind, item_id, size, mtime in scanned:
            if kind == "bundles":
                if item_id in active_bundle_ids:
                    protected_bytes += size
                    continue
                obs_bundle_ts = bundle_times.get(item_id)
                obs_gen = touch_gens_snap.get(item_id, 0)
                obs_submit_gen = submit_gens_snap.get(item_id, 0)
                sort_ts = obs_bundle_ts if obs_bundle_ts is not None else mtime
                # Protect bundles within the 60s grace period when unlinked: no DB row yet,
                # never referenced by a non-DEP_FAILED job, uploaded/HEAD-touched after the
                # most recent referencing job's immutable created_at, or touched in-process
                # since the last submit (closing equal-tick and backward-clock races).
                last_crt_ts = bundle_last_created.get(item_id)
                is_pending_unlinked = (
                    obs_bundle_ts is None
                    or last_crt_ts is None
                    or obs_bundle_ts > last_crt_ts
                    or obs_gen > obs_submit_gen
                )
                if is_pending_unlinked and (ts - sort_ts) < unlinked_grace_sec:
                    protected_bytes += size
                    continue
                deletable.append((sort_ts, size, entry, kind, item_id, obs_bundle_ts, obs_gen))
            else:
                if item_id in active_job_ids:
                    protected_bytes += size
                    continue
                finished_ts = finished_times.get(item_id)
                if finished_ts is None and (ts - mtime) < unlinked_grace_sec:
                    protected_bytes += size
                    continue
                sort_ts = finished_ts if finished_ts is not None else mtime
                deletable.append((sort_ts, size, entry, kind, item_id, None, 0))

        deletable.sort(key=lambda item: (item[0], str(item[2])))
        total_bytes = protected_bytes + sum(item[1] for item in deletable)
        freed_bytes = 0
        deleted_paths: list[str] = []

        def _remove_entry(path: Path) -> bool:
            try:
                if path.is_dir() and not path.is_symlink():
                    import shutil

                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
                return True
            except OSError:
                return False

        def _delete_candidate(
            entry: Path,
            kind: str,
            item_id: str,
            observed_bundle_ts: float | None,
            observed_touch_gen: int,
        ) -> bool:
            if kind == "bundles":
                # Re-verify bundle liveness, created_at, and touch generation under self._lock
                # before deleting the file and its DB metadata row atomically.
                with self._write_tx() as tx:
                    if self._is_bundle_active_locked(tx, item_id):
                        return False
                    b_row = tx.execute(
                        "SELECT created_at FROM bundles WHERE bundle_id = ?",
                        (item_id,),
                    ).fetchone()
                    if b_row is None:
                        # Row vanished since snapshot (concurrent GC); never unlink a possible
                        # freshly os.replace()'d re-upload awaiting record_bundle().
                        if observed_bundle_ts is not None:
                            return False
                    else:
                        live_created = float(b_row["created_at"])
                        if (
                            observed_bundle_ts is None
                            or live_created > observed_bundle_ts
                            or self._bundle_touch_gen.get(item_id, 0) != observed_touch_gen
                        ):
                            return False
                    if not _remove_entry(entry):
                        return False
                    tx.execute("DELETE FROM bundles WHERE bundle_id = ?", (item_id,))
                    self._bundle_touch_gen.pop(item_id, None)
                    self._bundle_last_submit_gen.pop(item_id, None)
                    return True
            return _remove_entry(entry)

        remaining_deletable: list[tuple[float, int, Path, str, str, float | None, int]] = []

        # Pass 1: Retention days expiry.
        for item in deletable:
            sort_ts, size, entry, kind, item_id, obs_bundle_ts, obs_gen = item
            if sort_ts < cutoff_ts:
                if _delete_candidate(entry, kind, item_id, obs_bundle_ts, obs_gen):
                    freed_bytes += size
                    total_bytes -= size
                    deleted_paths.append(str(entry))
            else:
                remaining_deletable.append(item)

        # Pass 2: Enforce global disk cap pruning oldest completed items first.
        for item in remaining_deletable:
            if total_bytes <= max_bytes:
                break
            _, size, entry, kind, item_id, obs_bundle_ts, obs_gen = item
            if _delete_candidate(entry, kind, item_id, obs_bundle_ts, obs_gen):
                freed_bytes += size
                total_bytes -= size
                deleted_paths.append(str(entry))

        return {
            "deleted_items": len(deleted_paths),
            "deleted_paths": deleted_paths,
            "freed_bytes": freed_bytes,
            "remaining_bytes": max(0, total_bytes),
        }

    def gc_terminal_jobs(
        self,
        older_than_sec: float,
        *,
        state_dir: Path | str | None = None,
        dry_run: bool = False,
        now: float | None = None,
        max_terminal_jobs: int | None = None,
        cap_grace_sec: float = _TERMINAL_CAP_GRACE_SEC,
    ) -> dict[str, Any]:
        """Prune old or over-cap terminal job rows and their per-job state_dir files.

        Enforces both age retention (``older_than_sec``) and optional newest-row cap
        (``max_terminal_jobs``, always respecting ``cap_grace_sec`` — default 5 minutes —
        on freshly completed rows). Never touches active jobs (``pending``, ``queued``,
        ``running``) or terminal jobs that still have active dependents. File removal is
        strictly bounded inside ``state_dir`` via
        ``Path.resolve().is_relative_to(state_dir.resolve())``.
        """
        if isinstance(older_than_sec, bool) or not isinstance(older_than_sec, (int, float)):
            raise ValidationError("older_than_sec must be a finite number >= 0")
        age_sec = float(older_than_sec)
        if not math.isfinite(age_sec) or age_sec < 0.0:
            raise ValidationError("older_than_sec must be a finite number >= 0")
        if not isinstance(dry_run, bool):
            raise ValidationError("dry_run must be a boolean")
        if max_terminal_jobs is not None:
            if (
                isinstance(max_terminal_jobs, bool)
                or not isinstance(max_terminal_jobs, int)
                or max_terminal_jobs < 0
            ):
                raise ValidationError("max_terminal_jobs must be an integer >= 0 or None")
        if isinstance(cap_grace_sec, bool) or not isinstance(cap_grace_sec, (int, float)):
            raise ValidationError("cap_grace_sec must be a finite number >= 0")
        grace_sec = float(cap_grace_sec)
        if not math.isfinite(grace_sec) or grace_sec < 0.0:
            raise ValidationError("cap_grace_sec must be a finite number >= 0")

        ts = float(now if now is not None else time.time())
        cutoff = ts - age_sec
        cap_cutoff = ts - grace_sec
        bundle_cutoff = min(cutoff, ts - 60.0)
        active_states = tuple(str(s) for s in ACTIVE_JOB_STATES)
        terminal_states = tuple(str(s) for s in TERMINAL_JOB_STATES)
        active_ph = ",".join("?" for _ in active_states)
        term_ph = ",".join("?" for _ in terminal_states)

        def _extract_bundle_id(spec_json: Any) -> str | None:
            if not isinstance(spec_json, str):
                return None
            try:
                spec_d = json.loads(spec_json)
            except (TypeError, ValueError):
                return None
            bid = spec_d.get("bundle_id")
            return bid if isinstance(bid, str) and bid.strip() else None

        def _plan_candidates(
            fetch: Any,
        ) -> tuple[list[str], list[str]]:
            prot_rows = fetch(
                f"""
                SELECT DISTINCT d.dep_job_id
                FROM job_deps d
                JOIN jobs c ON c.job_id = d.job_id
                WHERE c.state IN ({active_ph})
                """,
                active_states,
            )
            protected_ids = {str(r["dep_job_id"]) for r in prot_rows}

            cand_rows = list(
                fetch(
                    f"""
                    SELECT job_id, spec_json
                    FROM jobs
                    WHERE state IN ({term_ph})
                      AND COALESCE(finished_at, enqueued_at, created_at) < ?
                    ORDER BY COALESCE(finished_at, enqueued_at, created_at) ASC, job_id ASC
                    """,
                    (*terminal_states, cutoff),
                )
            )
            if max_terminal_jobs is not None:
                cap_rows = fetch(
                    f"""
                    SELECT job_id, spec_json
                    FROM (
                        SELECT job_id, spec_json,
                               COALESCE(finished_at, enqueued_at, created_at) AS term_ts
                        FROM jobs
                        WHERE state IN ({term_ph})
                        ORDER BY term_ts DESC, job_id DESC
                        LIMIT -1 OFFSET ?
                    )
                    WHERE term_ts < ?
                    ORDER BY term_ts ASC, job_id ASC
                    """,
                    (*terminal_states, max_terminal_jobs, cap_cutoff),
                )
                if cap_rows:
                    cand_rows.extend(cap_rows)

            pruned_ids: list[str] = []
            seen_pruned: set[str] = set()
            cand_bundles: set[str] = set()
            for r in cand_rows:
                jid = str(r["job_id"])
                if jid in protected_ids or jid in seen_pruned:
                    continue
                seen_pruned.add(jid)
                pruned_ids.append(jid)
                bid = _extract_bundle_id(r["spec_json"])
                if bid is not None:
                    cand_bundles.add(bid)

            orphan_bundles: list[str] = []
            if cand_bundles:
                pruned_set = set(pruned_ids)
                still_referenced: set[str] = set()
                cand_list = sorted(cand_bundles)
                used_json_extract = True
                for offset in range(0, len(cand_list), 500):
                    chunk = cand_list[offset : offset + 500]
                    c_ph = ",".join("?" for _ in chunk)
                    try:
                        ref_rows = fetch(
                            f"""
                            SELECT job_id, json_extract(spec_json, '$.bundle_id') AS bundle_id
                            FROM jobs
                            WHERE spec_json LIKE '%"bundle_id"%'
                              AND json_extract(spec_json, '$.bundle_id') IN ({c_ph})
                            """,
                            tuple(chunk),
                        )
                        for r in ref_rows:
                            if str(r["job_id"]) in pruned_set:
                                continue
                            bid = r["bundle_id"]
                            if isinstance(bid, str) and bid.strip():
                                still_referenced.add(bid)
                    except sqlite3.OperationalError as exc:
                        if not _is_json_extract_error(exc):
                            raise
                        used_json_extract = False
                        still_referenced.clear()
                        break
                if not used_json_extract:
                    all_job_rows = fetch(
                        "SELECT job_id, spec_json FROM jobs WHERE spec_json LIKE '%\"bundle_id\"%'",
                        (),
                    )
                    for r in all_job_rows:
                        if str(r["job_id"]) in pruned_set:
                            continue
                        bid = _extract_bundle_id(r["spec_json"])
                        if bid is not None:
                            still_referenced.add(bid)
                unreferenced = sorted(cand_bundles - still_referenced)
                if unreferenced:
                    b_ph = ",".join("?" for _ in unreferenced)
                    b_rows = fetch(
                        f"SELECT bundle_id, created_at FROM bundles WHERE bundle_id IN ({b_ph})",
                        tuple(unreferenced),
                    )
                    bundle_created = {
                        str(r["bundle_id"]): float(r["created_at"]) for r in b_rows
                    }
                    orphan_bundles = [
                        bid
                        for bid in unreferenced
                        if (
                            bid not in bundle_created
                            or bundle_created[bid] < bundle_cutoff
                        )
                    ]

            return pruned_ids, orphan_bundles

        if dry_run:
            pruned_job_ids, orphan_bundle_ids = _plan_candidates(self._read_execute)
        else:
            has_expired = bool(
                self._read_execute(
                    f"""
                    SELECT 1 FROM jobs
                    WHERE finished_at IS NOT NULL
                      AND finished_at < ?
                      AND +state IN ({term_ph})
                    LIMIT 1
                    """,
                    (cutoff, *terminal_states),
                )
            )
            if not has_expired:
                has_expired = bool(
                    self._read_execute(
                        f"""
                        SELECT 1 FROM jobs
                        WHERE finished_at IS NULL
                          AND state IN ({term_ph})
                          AND COALESCE(enqueued_at, created_at) < ?
                        LIMIT 1
                        """,
                        (*terminal_states, cutoff),
                    )
                )
            if not has_expired and max_terminal_jobs is not None:
                has_expired = bool(
                    self._read_execute(
                        f"""
                        SELECT 1 FROM (
                            SELECT COALESCE(finished_at, enqueued_at, created_at) AS term_ts
                            FROM jobs
                            WHERE state IN ({term_ph})
                            ORDER BY term_ts DESC, job_id DESC
                            LIMIT -1 OFFSET ?
                        )
                        WHERE term_ts < ?
                        LIMIT 1
                        """,
                        (*terminal_states, max_terminal_jobs, cap_cutoff),
                    )
                )
            if not has_expired:
                pruned_job_ids, orphan_bundle_ids = [], []
            else:
                with self._write_tx(job_changes=True) as tx:
                    pruned_job_ids, orphan_bundle_ids = _plan_candidates(
                        lambda sql, params: tx.execute(sql, params).fetchall()
                    )
                    if pruned_job_ids:
                        tx.executemany(
                            "DELETE FROM jobs WHERE job_id = ?",
                            [(jid,) for jid in pruned_job_ids],
                        )

        removed_files = 0
        freed_bytes = 0
        root_resolved: Path | None = None
        if state_dir is not None:
            root_path = Path(state_dir)
            if root_path.exists():
                root_resolved = root_path.resolve()

        if root_resolved is not None and pruned_job_ids:
            pruned_set = set(pruned_job_ids)
            job_candidates: list[Path] = []
            for jid in pruned_job_ids:
                if not _is_safe_path_segment(jid):
                    continue
                job_candidates.append(root_resolved / "logs" / f"{jid}.log")
                job_candidates.append(root_resolved / "artifacts" / jid)
            work_dir = root_resolved / "work"
            if work_dir.is_dir() and not work_dir.is_symlink():
                try:
                    for w_entry in sorted(work_dir.iterdir()):
                        w_name = w_entry.name
                        if "_" not in w_name:
                            continue
                        w_jid, w_tok = w_name.rsplit("_", 1)
                        if w_tok.isdigit() and w_jid in pruned_set and _is_safe_path_segment(w_jid):
                            job_candidates.append(w_entry)
                except OSError:
                    pass

            for target in job_candidates:
                if not target.exists() and not target.is_symlink():
                    continue
                if not _is_safe_within(target, root_resolved):
                    continue

                if target.is_dir() and not target.is_symlink():
                    dir_files = 0
                    dir_bytes = 0
                    for child in target.rglob("*"):
                        if not _is_safe_within(child, root_resolved):
                            continue
                        if child.is_file() or child.is_symlink():
                            dir_files += 1
                            try:
                                if not child.is_symlink():
                                    dir_bytes += child.stat().st_size
                            except OSError:
                                pass
                    if dry_run:
                        removed_files += dir_files
                        freed_bytes += dir_bytes
                    else:
                        try:
                            import shutil

                            shutil.rmtree(target)
                            removed_files += dir_files
                            freed_bytes += dir_bytes
                        except OSError:
                            pass
                else:
                    file_bytes = 0
                    try:
                        if not target.is_symlink():
                            file_bytes = target.stat().st_size
                    except OSError:
                        pass
                    if dry_run:
                        removed_files += 1
                        freed_bytes += file_bytes
                    else:
                        try:
                            target.unlink(missing_ok=True)
                            removed_files += 1
                            freed_bytes += file_bytes
                        except OSError:
                            pass

        # Prune orphan bundles atomically under _write_tx() so concurrent
        # POST /v1/bundles + POST /v1/jobs can never lose an in-flight tarball.
        if orphan_bundle_ids:
            if dry_run:
                if root_resolved is not None:
                    for bid in orphan_bundle_ids:
                        if not _is_safe_path_segment(bid):
                            continue
                        for target in (
                            root_resolved / "bundles" / f"{bid}.tar.gz",
                            root_resolved / "bundles" / f"{bid}.tgz",
                        ):
                            if not target.exists() and not target.is_symlink():
                                continue
                            if not _is_safe_within(target, root_resolved):
                                continue
                            file_bytes = 0
                            try:
                                if not target.is_symlink():
                                    file_bytes = target.stat().st_size
                            except OSError:
                                pass
                            removed_files += 1
                            freed_bytes += file_bytes
            else:
                for bid in orphan_bundle_ids:
                    with self._write_tx() as tx:
                        if self._is_bundle_active_locked(tx, bid):
                            continue
                        b_row = tx.execute(
                            "SELECT created_at FROM bundles WHERE bundle_id = ?",
                            (bid,),
                        ).fetchone()
                        if b_row is not None and float(b_row["created_at"]) >= bundle_cutoff:
                            continue
                        if root_resolved is not None and _is_safe_path_segment(bid):
                            for target in (
                                root_resolved / "bundles" / f"{bid}.tar.gz",
                                root_resolved / "bundles" / f"{bid}.tgz",
                            ):
                                if not target.exists() and not target.is_symlink():
                                    continue
                                if not _is_safe_within(target, root_resolved):
                                    continue
                                file_bytes = 0
                                try:
                                    if not target.is_symlink():
                                        file_bytes = target.stat().st_size
                                except OSError:
                                    pass
                                try:
                                    target.unlink(missing_ok=True)
                                    removed_files += 1
                                    freed_bytes += file_bytes
                                except OSError:
                                    pass
                        tx.execute("DELETE FROM bundles WHERE bundle_id = ?", (bid,))

        from .stats import DEFAULT_STATS_RETENTION_SEC

        pruned_stat_rollups = self.prune_old_stat_rollups(
            max(age_sec, DEFAULT_STATS_RETENTION_SEC),
            dry_run=dry_run,
            now=ts,
        )

        if not dry_run and (pruned_job_ids or pruned_stat_rollups > 0):
            self.maybe_checkpoint_and_vacuum(force_checkpoint=True)

        return {
            "dry_run": dry_run,
            "older_than_sec": age_sec,
            "pruned_jobs": len(pruned_job_ids),
            "pruned_job_ids": pruned_job_ids,
            "removed_files": removed_files,
            "freed_bytes": freed_bytes,
            "pruned_stat_rollups": pruned_stat_rollups,
        }

    def maybe_checkpoint_and_vacuum(self, *, force_checkpoint: bool = False) -> dict[str, int]:
        """Run non-blocking WAL PASSIVE checkpoint and bounded incremental_vacuum on file-backed DBs."""
        out = {
            "checkpoint_busy": 0,
            "wal_frames": 0,
            "checkpointed_frames": 0,
            "incremental_vacuum": 0,
        }
        if self._is_memory or self._closed:
            return out
        wal_path = Path(f"{self.db_path}-wal")
        wal_large = False
        try:
            wal_large = wal_path.exists() and wal_path.stat().st_size > _SQLITE_JOURNAL_SIZE_LIMIT_BYTES
        except OSError:
            wal_large = False
        if not force_checkpoint and not wal_large:
            return out
        try:
            conn = self._get_conn()
            with self._lock:
                if self._closed:
                    return out
                cp = conn.execute("PRAGMA wal_checkpoint(PASSIVE);").fetchone()
                if cp is not None:
                    out["checkpoint_busy"] = int(cp[0])
                    out["wal_frames"] = int(cp[1])
                    out["checkpointed_frames"] = int(cp[2])
                av = conn.execute("PRAGMA auto_vacuum;").fetchone()
                if av is not None and int(av[0]) == 2:
                    conn.execute("PRAGMA incremental_vacuum(512);")
                    out["incremental_vacuum"] = 1
        except sqlite3.OperationalError as exc:
            if not _is_busy_error(exc):
                raise
        return out

    def compact_terminal_jobs(
        self,
        older_than_sec: float = DEFAULT_COMPACT_TERMINAL_AFTER_SEC,
        *,
        batch_limit: int | None = DEFAULT_COMPACT_BATCH_LIMIT,
        dry_run: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Compact aged terminal job payloads while preserving 100% history/stats/calibration parity.

        Strips oversized inline ``cmd``/``env``/``preflight_cmd`` blobs (> 8 KB) and bulky
        ``contender_samples`` arrays (plus redundant ``launch_assessment.contenders_seen`` copies)
        while preserving ``command_calibration_signature``, ``_safe_job_label``, ``contenders_seen``,
        ``timing_grade``, ``valid_row61``, ``swap_delta_mib``, and valid ``JobSpec``/``JobReceipt``
        deserialization. Marks inspected rows via ``compacted_at`` so already-compacted rows are
        never re-scanned on subsequent GC ticks.
        """
        if isinstance(older_than_sec, bool) or not isinstance(older_than_sec, (int, float)):
            raise ValidationError("older_than_sec must be a finite number >= 0")
        age_sec = float(older_than_sec)
        if not math.isfinite(age_sec) or age_sec < 0.0:
            raise ValidationError("older_than_sec must be a finite number >= 0")
        if batch_limit is not None:
            if isinstance(batch_limit, bool) or not isinstance(batch_limit, int) or batch_limit < 1:
                raise ValidationError("batch_limit must be an integer >= 1 or None")
        if not isinstance(dry_run, bool):
            raise ValidationError("dry_run must be a boolean")

        ts = float(now if now is not None else time.time())
        cutoff = ts - age_sec
        terminal_states = tuple(str(s) for s in TERMINAL_JOB_STATES)
        term_ph = ",".join("?" for _ in terminal_states)

        compacted_jobs = 0
        scanned_jobs = 0
        bytes_saved = 0
        chunk_size = (
            min(DEFAULT_COMPACT_BATCH_LIMIT, batch_limit)
            if batch_limit is not None
            else DEFAULT_COMPACT_BATCH_LIMIT
        )

        def _prepare_row(
            row: sqlite3.Row,
        ) -> tuple[str, str | None, str | None, str | None, bool, int]:
            jid = str(row["job_id"])
            queue_name = str(row["queue"] or "")
            orig_spec_json: str = str(row["spec_json"] or "")
            orig_receipt_json: str | None = (
                str(row["receipt_json"]) if row["receipt_json"] is not None else None
            )
            orig_prior_json: str = str(row["prior_receipts_json"] or "[]")

            new_spec_json: str | None = None
            new_receipt_json: str | None = None
            new_prior_json: str | None = None
            row_changed = False
            saved = 0

            if orig_spec_json:
                try:
                    spec_d = json.loads(orig_spec_json)
                    if isinstance(spec_d, Mapping):
                        c_spec, spec_chg = _compact_spec_dict(spec_d, queue=queue_name)
                        if spec_chg:
                            cand_spec = json.dumps(
                                c_spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                            )
                            old_b = len(orig_spec_json.encode("utf-8"))
                            new_b = len(cand_spec.encode("utf-8"))
                            if new_b < old_b:
                                new_spec_json = cand_spec
                                saved += old_b - new_b
                                row_changed = True
                except (TypeError, ValueError, ValidationError):
                    pass

            if orig_receipt_json:
                try:
                    rec_d = json.loads(orig_receipt_json)
                    if isinstance(rec_d, Mapping):
                        c_rec, rec_chg = _compact_receipt_dict(rec_d, _allow_prior=True)
                        if rec_chg:
                            cand_rec = json.dumps(
                                c_rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                            )
                            old_b = len(orig_receipt_json.encode("utf-8"))
                            new_b = len(cand_rec.encode("utf-8"))
                            new_receipt_json = cand_rec
                            saved += max(0, old_b - new_b)
                            row_changed = True
                except (TypeError, ValueError, ValidationError):
                    pass

            if orig_prior_json and orig_prior_json != "[]":
                try:
                    priors = json.loads(orig_prior_json)
                    if isinstance(priors, list) and priors:
                        new_priors: list[Any] = []
                        priors_chg = False
                        for item in priors:
                            if isinstance(item, Mapping):
                                c_item, item_chg = _compact_receipt_dict(item, _allow_prior=False)
                                new_priors.append(c_item)
                                priors_chg = priors_chg or item_chg
                            else:
                                new_priors.append(item)
                        if priors_chg:
                            cand_prior = json.dumps(
                                new_priors, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                            )
                            old_b = len(orig_prior_json.encode("utf-8"))
                            new_b = len(cand_prior.encode("utf-8"))
                            new_prior_json = cand_prior
                            saved += max(0, old_b - new_b)
                            row_changed = True
                except (TypeError, ValueError, ValidationError):
                    pass

            return jid, new_spec_json, new_receipt_json, new_prior_json, row_changed, saved

        fin_cursor: tuple[float, str] | None = None
        null_cursor: tuple[float, str] | None = None
        done_finished = False
        remaining = batch_limit

        while True:
            take = chunk_size if remaining is None else min(chunk_size, remaining)
            if take <= 0:
                break

            rows: list[sqlite3.Row] = []
            if not done_finished:
                if dry_run and fin_cursor is not None:
                    rows = self._read_execute(
                        f"""
                        SELECT job_id, queue, spec_json, receipt_json, prior_receipts_json,
                               finished_at AS sort_ts
                        FROM jobs
                        WHERE compacted_at IS NULL
                          AND finished_at IS NOT NULL
                          AND finished_at <= ?
                          AND +state IN ({term_ph})
                          AND (finished_at, job_id) > (?, ?)
                        ORDER BY finished_at ASC, job_id ASC
                        LIMIT ?
                        """,
                        (cutoff, *terminal_states, fin_cursor[0], fin_cursor[1], take),
                    )
                else:
                    rows = self._read_execute(
                        f"""
                        SELECT job_id, queue, spec_json, receipt_json, prior_receipts_json,
                               finished_at AS sort_ts
                        FROM jobs
                        WHERE compacted_at IS NULL
                          AND finished_at IS NOT NULL
                          AND finished_at <= ?
                          AND +state IN ({term_ph})
                        ORDER BY finished_at ASC, job_id ASC
                        LIMIT ?
                        """,
                        (cutoff, *terminal_states, take),
                    )
                if dry_run and rows:
                    fin_cursor = (float(rows[-1]["sort_ts"]), str(rows[-1]["job_id"]))
                if len(rows) < take:
                    done_finished = True

            if not rows:
                # Also sweep rare legacy terminal rows whose finished_at is NULL.
                if dry_run and null_cursor is not None:
                    rows = self._read_execute(
                        f"""
                        SELECT job_id, queue, spec_json, receipt_json, prior_receipts_json,
                               COALESCE(enqueued_at, created_at) AS sort_ts
                        FROM jobs
                        WHERE compacted_at IS NULL
                          AND finished_at IS NULL
                          AND state IN ({term_ph})
                          AND COALESCE(enqueued_at, created_at) <= ?
                          AND (COALESCE(enqueued_at, created_at), job_id) > (?, ?)
                        ORDER BY COALESCE(enqueued_at, created_at) ASC, job_id ASC
                        LIMIT ?
                        """,
                        (*terminal_states, cutoff, null_cursor[0], null_cursor[1], take),
                    )
                else:
                    rows = self._read_execute(
                        f"""
                        SELECT job_id, queue, spec_json, receipt_json, prior_receipts_json,
                               COALESCE(enqueued_at, created_at) AS sort_ts
                        FROM jobs
                        WHERE compacted_at IS NULL
                          AND finished_at IS NULL
                          AND state IN ({term_ph})
                          AND COALESCE(enqueued_at, created_at) <= ?
                        ORDER BY COALESCE(enqueued_at, created_at) ASC, job_id ASC
                        LIMIT ?
                        """,
                        (*terminal_states, cutoff, take),
                    )
                if not rows:
                    break
                if dry_run:
                    null_cursor = (float(rows[-1]["sort_ts"]), str(rows[-1]["job_id"]))

            # Compute compacted payloads OUTSIDE self._lock so JSON parsing never stalls heartbeats/claims.
            prepared = [_prepare_row(r) for r in rows]
            if dry_run:
                for _, _, _, _, row_changed, saved in prepared:
                    scanned_jobs += 1
                    if row_changed:
                        compacted_jobs += 1
                        bytes_saved += saved
            else:
                chunk_updated = 0
                with self._write_tx() as tx:
                    for jid, new_spec, new_rec, new_prior, row_changed, saved in prepared:
                        if row_changed:
                            set_parts = ["compacted_at = ?"]
                            params: list[Any] = [ts]
                            if new_spec is not None:
                                set_parts.append("spec_json = ?")
                                params.append(new_spec)
                            if new_rec is not None:
                                set_parts.append("receipt_json = ?")
                                params.append(new_rec)
                            if new_prior is not None:
                                set_parts.append("prior_receipts_json = ?")
                                params.append(new_prior)
                            params.extend([jid, *terminal_states])
                            cur = tx.execute(
                                f"UPDATE jobs SET {', '.join(set_parts)} "
                                f"WHERE job_id = ? AND compacted_at IS NULL AND state IN ({term_ph})",
                                tuple(params),
                            )
                        else:
                            cur = tx.execute(
                                f"UPDATE jobs SET compacted_at = ? "
                                f"WHERE job_id = ? AND compacted_at IS NULL AND state IN ({term_ph})",
                                (ts, jid, *terminal_states),
                            )
                        if int(cur.rowcount or 0) > 0:
                            chunk_updated += 1
                            scanned_jobs += 1
                            if row_changed:
                                compacted_jobs += 1
                                bytes_saved += saved
                if chunk_updated == 0:
                    break

            if remaining is not None:
                remaining -= len(rows)
                if remaining <= 0:
                    break

        return {
            "dry_run": dry_run,
            "older_than_sec": age_sec,
            "compacted_jobs": compacted_jobs,
            "scanned_jobs": scanned_jobs,
            "bytes_saved": bytes_saved,
        }

    def _count_active_jobs_locked(self, conn: sqlite3.Connection) -> int:
        terminal_states = tuple(str(s) for s in TERMINAL_JOB_STATES)
        term_ph = ",".join("?" for _ in terminal_states)
        cur = conn.execute(
            f"""
            SELECT COUNT(*) AS c
            FROM jobs
            WHERE state NOT IN ({term_ph})
               OR paused != 0
               OR lease_expires_at IS NOT NULL
            """,
            terminal_states,
        )
        try:
            row = cur.fetchone()
            return int(row["c"]) if row is not None else 0
        finally:
            cur.close()

    def _db_files_size_bytes(self) -> int:
        if self._is_memory:
            return 0
        db_file = Path(self.db_path)
        total = 0
        for candidate in (
            db_file,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        ):
            try:
                total += int(candidate.stat().st_size)
            except OSError:
                pass
        return total

    def check_vacuum_preflight(self) -> dict[str, Any]:
        """Verify 0 active jobs and >= 3x DB size free disk space under ``self._lock``."""
        import shutil

        with self._lock:
            if self._closed:
                raise RuntimeError("StateStore is closed")
            if self._tx_depth > 0:
                raise ConflictError(
                    "cannot vacuum queue database while a write transaction is active",
                    details={"reason": "transaction_active"},
                )
            conn = self._get_conn()
            active_jobs = self._count_active_jobs_locked(conn)
            if active_jobs > 0:
                raise ConflictError(
                    f"cannot vacuum queue database while {active_jobs} active job(s) exist",
                    details={"reason": "active_jobs", "active_jobs": active_jobs},
                )
            db_bytes = self._db_files_size_bytes()
            if not self._is_memory:
                db_parent = Path(self.db_path).parent
                try:
                    usage = shutil.disk_usage(db_parent)
                except OSError as exc:
                    raise ConflictError(
                        f"cannot vacuum queue database: unable to inspect free disk space ({exc})",
                        details={"reason": "disk_usage_unavailable"},
                    ) from exc
                free_bytes = int(usage.free)
                required_bytes = 3 * db_bytes
                if free_bytes < required_bytes:
                    raise ConflictError(
                        f"cannot vacuum queue database: insufficient free disk space "
                        f"({free_bytes}B free < {required_bytes}B required for 3x db_size={db_bytes}B)",
                        details={
                            "reason": "insufficient_disk_space",
                            "free_bytes": free_bytes,
                            "required_free_bytes": required_bytes,
                            "db_size_bytes": db_bytes,
                        },
                    )
            cur = conn.execute("PRAGMA auto_vacuum;")
            try:
                av_row = cur.fetchone()
                av_code = int(av_row[0]) if av_row is not None else 0
            finally:
                cur.close()
            return {
                "db_bytes": db_bytes,
                "auto_vacuum": av_code,
                "auto_vacuum_mode": _auto_vacuum_mode_name(av_code),
            }

    def vacuum_if_idle(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Opt-in safe idle SQLite ``VACUUM`` with legacy ``auto_vacuum=0 -> INCREMENTAL`` migration.

        Fails closed with ``ConflictError`` (HTTP 409) when ANY active/paused/leased job exists,
        when free disk space on ``db_path.parent`` is ``< 3 * db_size`` (main + ``-wal`` + ``-shm``),
        or when SQLite reports persistent lock/busy contention.
        """
        if not isinstance(dry_run, bool):
            raise ValidationError("dry_run must be a boolean")

        with self._lock:
            preflight = self.check_vacuum_preflight()
            db_bytes_before = int(preflight["db_bytes"])
            av_before = int(preflight["auto_vacuum"])
            if dry_run:
                return {
                    "vacuumed": False,
                    "db_bytes_before": db_bytes_before,
                    "db_bytes_after": db_bytes_before,
                    "auto_vacuum_before": av_before,
                    "auto_vacuum_after": av_before,
                    "auto_vacuum_mode": _auto_vacuum_mode_name(av_before),
                }

            conn = self._get_conn()
            if conn.in_transaction:
                raise ConflictError(
                    "cannot vacuum queue database while a SQLite transaction is open",
                    details={"reason": "transaction_active"},
                )

            def _exec_with_retry(
                sql: str,
                *,
                max_attempts: int = 6,
                budget_sec: float = 3.0,
            ) -> None:
                deadline = time.monotonic() + budget_sec
                for attempt in range(max_attempts):
                    try:
                        cur = conn.execute(sql)
                        try:
                            cur.fetchall()
                        finally:
                            cur.close()
                        return
                    except sqlite3.OperationalError as exc:
                        if (
                            _is_busy_error(exc)
                            and attempt + 1 < max_attempts
                            and time.monotonic() < deadline
                        ):
                            time.sleep(min(0.1, 0.01 * (attempt + 1)))
                            continue
                        if _is_busy_error(exc):
                            raise ConflictError(
                                f"cannot vacuum queue database: database is busy ({exc})",
                                details={"reason": "database_busy"},
                            ) from exc
                        raise

            if not self._is_memory:
                _exec_with_retry("PRAGMA wal_checkpoint(TRUNCATE);")

            switched_auto_vacuum = False
            try:
                if not self._is_memory and av_before == 0:
                    _exec_with_retry("PRAGMA auto_vacuum = INCREMENTAL;")
                    switched_auto_vacuum = True
                _exec_with_retry("VACUUM;")
            except BaseException:
                if switched_auto_vacuum:
                    try:
                        cur = conn.execute("PRAGMA auto_vacuum = NONE;")
                        cur.close()
                    except sqlite3.Error:
                        pass
                raise

            if not self._is_memory:
                try:
                    _exec_with_retry("PRAGMA wal_checkpoint(TRUNCATE);")
                except ConflictError:
                    # VACUUM already completed; best-effort passive checkpoint if a reader is active.
                    try:
                        cur = conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
                        cur.close()
                    except sqlite3.Error:
                        pass

            cur = conn.execute("PRAGMA auto_vacuum;")
            try:
                av_row = cur.fetchone()
                av_after = int(av_row[0]) if av_row is not None else av_before
            finally:
                cur.close()
            db_bytes_after = self._db_files_size_bytes()
            return {
                "vacuumed": True,
                "db_bytes_before": db_bytes_before,
                "db_bytes_after": db_bytes_after,
                "auto_vacuum_before": av_before,
                "auto_vacuum_after": av_after,
                "auto_vacuum_mode": _auto_vacuum_mode_name(av_after),
            }
