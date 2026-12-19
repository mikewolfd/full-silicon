"""Lightweight cluster statistics, block-reason rollups, and node-idle analytics.

Pure Python 3.12+ stdlib only (no mlx, no numpy, no third-party dependencies).
Designed for bounded SQLite storage (5-minute time buckets) and strictly
read-only querying over both historical ``jobs`` records and live rollup tables.
"""

from __future__ import annotations

import collections
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Mapping, Sequence

from .models import (
    BurdenState,
    CPU_WORKLOAD_CLASSES,
    GPU_WORKLOAD_CLASSES,
    JobRecord,
    JobSpec,
    JobState,
    MEM_WORKLOAD_CLASSES,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    QueueConfig,
    TERMINAL_JOB_STATES,
    sanitize_log_line,
)
from .protocol import ValidationError
from .redaction import (
    REDACTED_VALUE,
    _HOME_PATH_RE as _HOME_PATH_RE,
    _SECRET_KEY_RE as _SECRET_KEY_RE,
    _follow_state_after_redacted_token,
    _is_env_command,
    is_attached_basic_auth_token,
    is_basic_auth_flag,
    is_header_flag,
    is_secret_env_key,
    is_secret_flag_key,
    is_two_token_secret_flag,
    redact_home_path as redact_home_path,
    scrub_cmd_argv as scrub_cmd_argv,
    scrub_env_map as scrub_env_map,
    scrub_header_value,
    scrub_observer_text,
    scrub_userpass_value,
)
from .scheduler import BoPFAgedSJFPolicy, SchedulingPolicy

STATS_BUCKET_SEC: int = 300
DEFAULT_STATS_SAMPLE_INTERVAL_SEC: float = 10.0
MAX_STATS_SAMPLE_DT_SEC: float = 60.0
DEFAULT_STATS_RETENTION_SEC: float = 30.0 * 86400.0
MAX_STATS_WINDOW_SEC: float = 365.0 * 86400.0

SEVERE_OVERESTIMATE_MAX_RATIO: float = 0.2
SEVERE_OVERESTIMATE_MIN_EST_SEC: float = 120.0
SEVERE_OVERESTIMATE_MIN_FAILED_EXEC_SEC: float = 5.0
SEVERE_OVERRUN_MIN_RATIO: float = 2.5
SEVERE_OVERRUN_MIN_EXEC_SEC: float = 60.0
SEVERE_MEM_UNDERDECL_MIN_RATIO: float = 1.5
SEVERE_MEM_UNDERDECL_MIN_PEAK_GB: float = 4.0
MAX_DIAGNOSTIC_TOP: int = 8

_STATIC_REASON_PREFIXES: tuple[str, ...] = (
    "require_",
    "invalid_require_",
    "mem_gb>node_uma_cap",
    "mem_gbnode_uma_cap",
    "node_has_no_",
    "pin_cores_out_of_range",
    "missing_tags",
    "missing_weights",
)

_CLASS_PRIORITY: dict[str, int] = {
    "exclusive_bench": 0,
    "gpu_decode": 1,
    "gpu_prefill": 2,
    "gpu_train": 3,
    "ane_heavy": 4,
    "ane_light": 5,
    "mem_heavy": 6,
    "cpu_compute": 7,
    "cpu_io": 8,
}

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.:/+> -]+")
_SAFE_TOKEN_NO_SLASH_RE = re.compile(r"[^A-Za-z0-9_.:+> -]+")


def _is_paused_gpu(job: JobRecord) -> bool:
    return bool(
        job.workload_class in GPU_WORKLOAD_CLASSES
        and job.gpu_pausable
        and job.paused
    )


def _is_paused_cpu_or_mem(job: JobRecord) -> bool:
    return bool(
        (job.workload_class in CPU_WORKLOAD_CLASSES or job.workload_class in MEM_WORKLOAD_CLASSES)
        and job.pausable
        and job.paused
    )


def _sanitize_token(raw: str, *, max_len: int = 48, strip_paths: bool = True) -> str:
    """Return a bounded, leak-free label fragment (strips paths, quotes, PIDs)."""
    text = str(raw or "").strip().strip("'\"")
    if not text:
        return ""
    if strip_paths:
        text = text.replace("\\", "/")
        if "/" in text:
            # Preserve category:basename only when the prefix before ':' is not a path.
            if ":" in text:
                cat, rest = text.split(":", 1)
                if "/" not in cat:
                    text = f"{cat.strip()}:{os.path.basename(rest.strip())}"
                else:
                    text = os.path.basename(text)
            else:
                text = os.path.basename(text)
        cleaned = _SAFE_TOKEN_NO_SLASH_RE.sub("", text).strip()
    else:
        cleaned = _SAFE_TOKEN_RE.sub("", text).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def is_static_block_reason(reason_key: str) -> bool:
    """Return True when ``reason_key`` reflects static node/job capability mismatch."""
    return any(reason_key.startswith(prefix) for prefix in _STATIC_REASON_PREFIXES)


def _canonicalize_rollup_reason(reason: str) -> str:
    """Canonicalize legacy persisted rollup reason keys on read."""
    r = str(reason or "")
    if r in (
        "mem_gbnode_uma_cap",
        "mem_gbnode_uma_cap:node_uma_cap",
        "mem_gb>node_uma_cap:node_uma_cap",
    ):
        return "mem_gb>node_uma_cap"
    if r.startswith("mem_gbnode_uma_cap:"):
        return "mem_gb>node_uma_cap:" + r[len("mem_gbnode_uma_cap:") :]
    if r.startswith("mem_gbnode_uma_cap"):
        return "mem_gb>node_uma_cap" + r[len("mem_gbnode_uma_cap") :]
    return r


def _format_idle_reason_label(reason_key: str, blocker: str) -> str:
    """Combine ``reason_key`` and ``blocker`` without duplicating trailing suffixes."""
    if (
        blocker
        and blocker != reason_key
        and not reason_key.endswith(f":{blocker}")
        and not reason_key.endswith(f">{blocker}")
    ):
        return f"{reason_key}:{blocker}"
    return reason_key


def _summarize_active_blocker(
    active_jobs: Sequence[JobRecord],
    *,
    prefer_queue: str | None = None,
    prefer_paused_gpu: bool = False,
) -> str:
    """Summarize active jobs on a node into a bounded ``active:<q>/<class>`` tag."""
    if not active_jobs:
        return ""
    if prefer_paused_gpu:
        candidates = [j for j in active_jobs if _is_paused_gpu(j)]
        if not candidates:
            candidates = list(active_jobs)
    else:
        candidates = [
            j for j in active_jobs if not _is_paused_gpu(j) and not _is_paused_cpu_or_mem(j)
        ]
        if not candidates:
            candidates = list(active_jobs)
    if prefer_queue is not None:
        same_q = [j for j in candidates if j.queue == prefer_queue]
        if same_q:
            candidates = same_q
    tags: list[tuple[int, str]] = []
    seen: set[str] = set()
    for job in candidates:
        tag = f"{_sanitize_token(job.queue, max_len=16)}/{_sanitize_token(str(job.workload_class), max_len=20)}"
        if tag not in seen:
            seen.add(tag)
            prio = _CLASS_PRIORITY.get(str(job.workload_class), 99)
            tags.append((prio, tag))
    tags.sort()
    joined = "+".join(tag for _, tag in tags[:2])
    return _sanitize_token(f"active:{joined}", max_len=48, strip_paths=False) if joined else ""


def _extract_first_contender(raw_reason: str) -> str:
    """Extract first external contender ``category:name`` without PID or %CPU."""
    lpar = raw_reason.find("(")
    if lpar < 0:
        return ""
    inner = raw_reason[lpar + 1 :].rstrip(")")
    if not inner:
        return ""
    # Split before nested '(pid=...)' on the first contender entry.
    first = inner.split("(", 1)[0].split(",", 1)[0].strip()
    return _sanitize_token(first, max_len=48)


def normalize_block_reason(
    raw_reason: str,
    *,
    active_jobs_on_node: Sequence[JobRecord] = (),
    job_queue: str | None = None,
    reserved_job: JobRecord | None = None,
) -> tuple[str, str, bool]:
    """Normalize a scheduler block reason into ``(reason_key, blocker, is_static)``.

    Strips dynamic numeric values, PIDs, and paths so rollup table cardinality
    remains strictly bounded and zero personal paths leak into metrics.
    """
    raw = str(raw_reason or "").strip()
    if not raw:
        return "unknown", "", False

    # mem_gb(26.0)>node_uma_cap(18.7) (or already-normalized / legacy rollup keys)
    if (raw.startswith("mem_gb(") and ">node_uma_cap(" in raw) or raw in (
        "mem_gb>node_uma_cap",
        "mem_gb>node_uma_cap:node_uma_cap",
        "mem_gbnode_uma_cap",
        "mem_gbnode_uma_cap:node_uma_cap",
    ):
        return "mem_gb>node_uma_cap", "node_uma_cap", True

    # require_node_id('m4pro-...'), require_chip('M4 Pro'), require_gpu_family('Apple9'), etc.
    if raw.startswith("require_") or raw.startswith("invalid_require_"):
        lpar = raw.find("(")
        if lpar > 0:
            key = _sanitize_token(raw[:lpar], max_len=48)
            if key == "require_hostname":
                return key, "hostname", True
            arg = raw[lpar + 1 :].rstrip(")")
            blocker = _sanitize_token(arg, max_len=48)
            return key, blocker, True
        key = _sanitize_token(raw, max_len=48)
        return key, "", True

    if raw.startswith("missing_tags") or raw.startswith("missing_weights"):
        lpar = raw.find("(")
        key = _sanitize_token(raw[:lpar] if lpar > 0 else raw, max_len=48)
        arg = raw[lpar + 1 :].rstrip(")").strip("[]") if lpar > 0 else ""
        blocker = _sanitize_token(arg.replace("'", "").replace('"', ""), max_len=48)
        return key, blocker, True

    if raw.startswith("node_has_no_") or raw.startswith("pin_cores_out_of_range"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        return key, "", True

    # External contenders (strict or headroom)
    if raw.startswith("strict_external_contenders") or raw.startswith("external_contenders"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        blocker = _extract_first_contender(raw) or "external_process"
        return key, blocker, False

    if (
        raw.startswith("headroom_external_agx")
        or raw.startswith("external_agx_busy")
        or raw.startswith("strict_external_agx")
        or raw.startswith("strict_agx_busy")
    ):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        return key, "external_agx", False

    # critical_pressure:<subcause>(...) / pressured_backpressure:<subcause>(...) / combined flock+pressure
    if (
        raw.startswith("pressured_backpressure:")
        or raw.startswith("critical_pressure:")
        or raw.startswith("external_flock_held+pressured_backpressure:")
    ):
        base = raw.split("(", 1)[0]
        sub = base.split(":", 1)[1] if ":" in base else ""
        return _sanitize_token(base, max_len=64), _sanitize_token(sub, max_len=40), False

    if raw.startswith("external_flock_held") or raw.startswith("legacy_lock_held"):
        return "external_flock_held", "external_lock", False

    # Queue concurrency / PhaseGate / active-job contention
    if raw.startswith("queue_max_concurrent") or raw.startswith("mem_heavy_max_concurrent"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        blocker = _summarize_active_blocker(active_jobs_on_node, prefer_queue=job_queue)
        return key, blocker, False

    if raw.startswith("paused_gpu_uma_risk"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=64)
        blocker = _summarize_active_blocker(active_jobs_on_node, prefer_paused_gpu=True)
        return key, blocker, False

    if (
        raw.startswith("phasegate_")
        or raw.startswith("coexec_")
        or raw.startswith("strict_needs_drain")
        or raw.startswith("sme2_units_exhausted")
        or raw
        in (
            "active_exclusive_bench",
            "active_paired_bench",
            "gpu_slot_busy",
            "active_ane_heavy",
            "active_ane_exceeds_coexec_mem",
            "ane_slot_busy",
            "headroom_active_mem_heavy",
            "headroom_active_cpu",
            "paired_active_managed_jobs",
        )
    ):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=64)
        blocker = _summarize_active_blocker(active_jobs_on_node)
        return key, blocker, False

    if raw == "cpu_headroom_unknown":
        return "cpu_headroom_unknown", "telemetry_unknown", False

    if raw.startswith("uma_budget_exceeded") or raw.startswith("free_uma_below_floor"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        blocker = _summarize_active_blocker(active_jobs_on_node) or "system_uma"
        return key, blocker, False

    if raw.startswith("cpu_cores_exhausted") or raw.startswith("cpu_cores_exceeded"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        blocker = _summarize_active_blocker(active_jobs_on_node) or "system_cpu"
        return key, blocker, False

    if raw.startswith("cpu_headroom") or raw.startswith("cpu_external_load_throttle"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        blocker = _summarize_active_blocker(active_jobs_on_node) or "external_cpu"
        return key, blocker, False

    if (
        raw.startswith("strict_swap_delta")
        or raw.startswith("paired_swap_delta")
        or raw.startswith("low_free_swap")
    ):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        return key, "swap_pressure", False

    if raw.startswith("node_reserving_strict") or raw.startswith("node_reserved_strict"):
        key = _sanitize_token(raw.split("(", 1)[0], max_len=48)
        if reserved_job is not None:
            r_q = _sanitize_token(reserved_job.queue, max_len=16)
            r_cls = _sanitize_token(str(reserved_job.workload_class), max_len=20)
            blocker = _sanitize_token(f"strict:{r_q}/{r_cls}", max_len=48, strip_paths=False)
        else:
            blocker = "strict_bench"
        return key, blocker, False

    if raw.startswith("coordinator_draining_for_restart"):
        return "coordinator_draining_for_restart", "coordinator_restart", False

    if raw.startswith("not_before_backoff"):
        return "not_before_backoff", "", False

    # Generic fallback (node_stale, node_offline, node_draining, queue_paused, etc.)
    key = _sanitize_token(raw.split("(", 1)[0], max_len=64) or "unknown"
    return key, "", is_static_block_reason(key)


def _primary_active_class(active_jobs: Sequence[JobRecord]) -> str:
    best_prio = 999
    best_cls = "busy"
    for job in active_jobs:
        cls_name = str(job.workload_class)
        prio = _CLASS_PRIORITY.get(cls_name, 50)
        if prio < best_prio:
            best_prio = prio
            best_cls = cls_name
    return _sanitize_token(best_cls, max_len=32) or "busy"


def classify_stats_sample(
    *,
    nodes: Sequence[NodeRecord],
    queues: Mapping[str, QueueConfig],
    active_jobs: Sequence[JobRecord],
    queued_jobs: Sequence[JobRecord],
    now: float,
    dt_sec: float,
    policy: SchedulingPolicy | None = None,
    node_stale_sec: float = 15.0,
    coordinator_draining_for_restart: bool = False,
) -> tuple[list[tuple[int, str, str, str, float]], list[tuple[int, str, str, str, str, float]]]:
    """Classify one point-in-time cluster snapshot into node & block rollup increments.

    Returns ``(node_increments, block_increments)`` where:
    - ``node_increments``: ``(bucket_ts, node_id, state, reason, dt_sec)``
    - ``block_increments``: ``(bucket_ts, queue, node_id, reason, blocker, dt_sec)``
    """
    if isinstance(dt_sec, bool) or not isinstance(dt_sec, (int, float)):
        return [], []
    raw_dt = float(dt_sec)
    if not math.isfinite(raw_dt) or raw_dt <= 0.0:
        return [], []
    dt = min(MAX_STATS_SAMPLE_DT_SEC, raw_dt)
    ts = float(now)
    bucket_ts = int(ts // STATS_BUCKET_SEC) * STATS_BUCKET_SEC
    sched = policy if policy is not None else BoPFAgedSJFPolicy()

    active_by_node: dict[str, list[JobRecord]] = {}
    for aj in active_jobs:
        if aj.state == JobState.RUNNING and aj.node_id:
            active_by_node.setdefault(aj.node_id, []).append(aj)

    queued_by_id: dict[str, JobRecord] = {j.job_id: j for j in queued_jobs}
    effective_nodes: list[NodeRecord] = []
    for node in nodes:
        if node.status == "online" and (ts - float(node.last_heartbeat_at)) > float(node_stale_sec):
            effective_nodes.append(replace(node, status="stale"))
        else:
            effective_nodes.append(node)

    # 1. Evaluate every queued job across every node once so node-idle and block
    #    attribution stay 100% consistent.
    block_accum: dict[tuple[int, str, str, str, str], float] = {}
    node_idle_static_reasons: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    node_idle_dynamic_reasons: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    node_has_admitted_queued: set[str] = set()
    node_has_capable_queued: set[str] = set()

    def _is_node_drained(n: NodeRecord) -> bool:
        return bool(n.config.drain or n.telemetry.burden_state == BurdenState.DRAINING)

    def _unpaused_active(nid: str) -> list[JobRecord]:
        return [j for j in active_by_node.get(nid, []) if not _is_paused_gpu(j)]

    for job in queued_jobs:
        if job.state != JobState.QUEUED:
            continue
        if job.not_before is not None and float(job.not_before) > ts:
            key = (bucket_ts, job.queue, "*", "not_before_backoff", "")
            block_accum[key] = block_accum.get(key, 0.0) + dt
            for node in effective_nodes:
                if (
                    node.status == "online"
                    and not _is_node_drained(node)
                    and not _unpaused_active(node.node_id)
                ):
                    ok_cap, cap_reason = sched.matches_capabilities(node, job)
                    if ok_cap:
                        node_has_capable_queued.add(node.node_id)
                        node_idle_dynamic_reasons[node.node_id]["not_before_backoff"] += 1
                    else:
                        r_key, blk, _ = normalize_block_reason(cap_reason)
                        label = _format_idle_reason_label(r_key, blk)
                        node_idle_static_reasons[node.node_id][label] += 1
            continue

        if not effective_nodes:
            key = (bucket_ts, job.queue, "*", "no_registered_nodes", "")
            block_accum[key] = block_accum.get(key, 0.0) + dt
            continue

        queue_cfg = queues.get(job.queue) or QueueConfig(name=job.queue)
        admitted_any = False
        per_node_blocks: list[tuple[str, str, str, bool]] = []

        for node in effective_nodes:
            node_active = active_by_node.get(node.node_id, [])
            decision = sched.can_node_admit(node, queue_cfg, job, node_active, now=ts)
            if decision.admitted:
                admitted_any = True
                node_has_admitted_queued.add(node.node_id)
                node_has_capable_queued.add(node.node_id)
            else:
                raw_reason = decision.reason
                # If a node is offline/stale/draining/reserved/queue_paused, still check
                # static capabilities first so an M4-pinned job never blames a stale M5.
                if raw_reason in (
                    "node_offline",
                    "node_stale",
                    "node_draining",
                    "node_reserved_strict",
                    "node_reserving_strict",
                    "queue_paused",
                ):
                    ok_cap, cap_reason = sched.matches_capabilities(node, job)
                    if not ok_cap:
                        raw_reason = cap_reason
                res_job = (
                    queued_by_id.get(node.reserved_strict_job_id)
                    if node.reserved_strict_job_id is not None
                    else None
                )
                reason_key, blocker, is_static = normalize_block_reason(
                    raw_reason,
                    active_jobs_on_node=node_active,
                    job_queue=job.queue,
                    reserved_job=res_job,
                )
                per_node_blocks.append((node.node_id, reason_key, blocker, is_static))
                if not _unpaused_active(node.node_id) and node.status == "online" and not _is_node_drained(node):
                    label = _format_idle_reason_label(reason_key, blocker)
                    if is_static:
                        node_idle_static_reasons[node.node_id][label] += 1
                    else:
                        ok_cap, _ = sched.matches_capabilities(node, job)
                        if ok_cap:
                            node_has_capable_queued.add(node.node_id)
                            node_idle_dynamic_reasons[node.node_id][label] += 1
                        else:
                            node_idle_static_reasons[node.node_id][label] += 1

        if admitted_any:
            if coordinator_draining_for_restart:
                key = (bucket_ts, job.queue, "*", "coordinator_draining_for_restart", "coordinator_restart")
                block_accum[key] = block_accum.get(key, 0.0) + dt
            # Otherwise claimable right now — do not count other nodes as blocking this job.
        else:
            for nid, reason_key, blocker, _ in per_node_blocks:
                key = (bucket_ts, job.queue, nid, reason_key, blocker)
                block_accum[key] = block_accum.get(key, 0.0) + dt

    # 2. Classify each node's state for this sample interval.
    node_rows: list[tuple[int, str, str, str, float]] = []
    has_queued = any(j.state == JobState.QUEUED for j in queued_jobs)
    for node in effective_nodes:
        nid = node.node_id
        node_active = active_by_node.get(nid, [])
        unpaused_active = _unpaused_active(nid)
        if node.status == "offline":
            state, reason = "offline", ""
        elif node.status == "stale":
            state, reason = "stale", "heartbeat_stale"
        elif _is_node_drained(node):
            state, reason = "online_drained", "drained"
        elif unpaused_active:
            state, reason = "online_busy", _primary_active_class(unpaused_active)
        elif not has_queued:
            state = "online_idle_empty"
            reason = "paused_gpu_resident" if node_active else ""
        elif nid in node_has_admitted_queued:
            if coordinator_draining_for_restart:
                state, reason = "online_idle_blocked", "coordinator_draining_for_restart"
            else:
                state, reason = "online_idle_blocked", "claim_pending"
        elif nid in node_has_capable_queued and node_idle_dynamic_reasons.get(nid):
            top_dyn = min(
                node_idle_dynamic_reasons[nid].items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[0]
            state, reason = "online_idle_blocked", _sanitize_token(top_dyn, max_len=64, strip_paths=False)
        elif node_idle_static_reasons.get(nid):
            top_stat = min(
                node_idle_static_reasons[nid].items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[0]
            state, reason = "online_idle_ineligible", _sanitize_token(top_stat, max_len=64, strip_paths=False)
        else:
            state, reason = "online_idle_empty", ""
        node_rows.append((bucket_ts, nid, state, reason, dt))

    block_rows = [
        (b_ts, q, nid, r_key, blk, sec)
        for (b_ts, q, nid, r_key, blk), sec in sorted(block_accum.items())
    ]
    return node_rows, block_rows


def _percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for a, b in ordered[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _interval_total(intervals: Sequence[tuple[float, float]]) -> float:
    return sum(b - a for a, b in intervals)


def _intersect_total(
    a_iv: Sequence[tuple[float, float]], b_iv: Sequence[tuple[float, float]]
) -> float:
    i = j = 0
    total = 0.0
    while i < len(a_iv) and j < len(b_iv):
        lo = max(a_iv[i][0], b_iv[j][0])
        hi = min(a_iv[i][1], b_iv[j][1])
        if hi > lo:
            total += hi - lo
        if a_iv[i][1] < b_iv[j][1]:
            i += 1
        else:
            j += 1
    return total


def _complement_intervals(
    intervals: Sequence[tuple[float, float]], start: float, end: float
) -> list[tuple[float, float]]:
    cur = start
    out: list[tuple[float, float]] = []
    for a, b in intervals:
        if a > cur:
            out.append((cur, a))
        if b > cur:
            cur = b
    if cur < end:
        out.append((cur, end))
    return out


def _timing_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "p50_sec": None,
            "p90_sec": None,
            "p95_sec": None,
            "max_sec": None,
            "total_sec": 0.0,
        }
    return {
        "count": len(values),
        "p50_sec": round(_percentile(values, 0.50) or 0.0, 2),
        "p90_sec": round(_percentile(values, 0.90) or 0.0, 2),
        "p95_sec": round(_percentile(values, 0.95) or 0.0, 2),
        "max_sec": round(max(values), 2),
        "total_sec": round(sum(values), 2),
    }


def _finite_real(val: Any) -> float | None:
    """Return finite ``float(val)`` when ``val`` is a non-bool real number, else ``None``."""
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _strip_control_preserve_len(text: str) -> str:
    """Strip ANSI CSI and control characters without premature truncation."""
    if not text:
        return ""
    return sanitize_log_line(text, max_len=len(text)) or ""


def _scrub_path_value(val: str) -> str:
    scrubbed = scrub_observer_text(val, home_replacement="<home>", redacted=REDACTED_VALUE)
    if scrubbed == "~" or scrubbed.startswith(("~/", "~\\")):
        base = os.path.basename(scrubbed.replace("\\", "/").rstrip("/"))
        return base if (base and base != "~") else "<home>"
    if "/" in scrubbed or "\\" in scrubbed:
        base = os.path.basename(scrubbed.replace("\\", "/").rstrip("/"))
        if not base or base == "<home>":
            return "<home>" if scrubbed.startswith("<home>") else "<path>"
        return base
    return scrubbed


def _scrub_label_text(text: str) -> str:
    return scrub_observer_text(text, home_replacement="<home>", redacted=REDACTED_VALUE)


def safe_cmd_label(cmd: Sequence[str] | Any) -> str:
    """Return a bounded, leak-free label preview for a command token sequence.

    Shared by ``stats._safe_job_label`` and ``store._safe_cmd_label_preview`` so
    compaction preserves exact label parity and never re-exposes scrubbed secrets
    or home paths.
    """
    if not cmd or isinstance(cmd, (str, bytes)) or not isinstance(cmd, Sequence):
        return ""
    parts: list[str] = []
    redact_next = False
    expect_header = False
    expect_userpass = False
    in_env_prefix = False
    for idx, tok in enumerate(cmd[:4]):
        s = _strip_control_preserve_len(str(tok))
        if redact_next:
            parts.append(REDACTED_VALUE)
            redact_next, expect_header, expect_userpass = _follow_state_after_redacted_token(s)
            continue
        if expect_header:
            parts.append(
                scrub_header_value(s, home_replacement="<home>", redacted=REDACTED_VALUE)
            )
            expect_header = False
            continue
        if expect_userpass:
            parts.append(
                scrub_userpass_value(s, home_replacement="<home>", redacted=REDACTED_VALUE)
            )
            expect_userpass = False
            continue
        if not s:
            continue
        core = s.strip("'\"()")
        if idx == 0 and _is_env_command(s):
            in_env_prefix = True
            parts.append(_scrub_path_value(s) if ("/" in s or "\\" in s or s.startswith("~")) else s)
            continue
        if core.startswith("-H") and len(core) > 2 and ":" in core[2:] and "-H" in s:
            h_idx = s.index("-H") + 2
            parts.append(
                s[:h_idx]
                + scrub_header_value(
                    s[h_idx:], home_replacement="<home>", redacted=REDACTED_VALUE
                )
            )
            in_env_prefix = False
            continue
        if is_attached_basic_auth_token(s):
            u_flag = "-u" if "-u" in s else ("-U" if "-U" in s else "")
            if u_flag:
                u_idx = s.index(u_flag) + 2
                parts.append(
                    s[:u_idx]
                    + scrub_userpass_value(
                        s[u_idx:], home_replacement="<home>", redacted=REDACTED_VALUE
                    )
                )
                in_env_prefix = False
                continue
        has_ws_or_shell_sep = any(ch.isspace() for ch in s) or (
            (";" in s or "|" in s or "&&" in s) and "://" not in s
        )
        if "=" in s:
            eq_idx = s.index("=")
            k_part = s[:eq_idx]
            v_part = s[eq_idx + 1 :]
            if (
                not any(ch.isspace() for ch in k_part)
                and not k_part.startswith(("/", "\\", "~"))
                and "://" not in k_part
            ):
                k_stripped = k_part.lstrip("'\"(")
                if k_stripped.startswith("-"):
                    in_env_prefix = False
                    if k_stripped in ("-H", "--header"):
                        parts.append(
                            f"{k_part}="
                            + scrub_header_value(
                                v_part, home_replacement="<home>", redacted=REDACTED_VALUE
                            )
                        )
                        continue
                    if k_stripped in ("-u", "-U", "--user", "--proxy-user"):
                        parts.append(
                            f"{k_part}="
                            + scrub_userpass_value(
                                v_part, home_replacement="<home>", redacted=REDACTED_VALUE
                            )
                        )
                        continue
                    if is_secret_flag_key(k_stripped):
                        parts.append(f"{k_part}={REDACTED_VALUE}")
                        continue
                elif (in_env_prefix or not has_ws_or_shell_sep) and is_secret_env_key(k_stripped):
                    parts.append(f"{k_part}={REDACTED_VALUE}")
                    continue
        if has_ws_or_shell_sep:
            in_env_prefix = False
            parts.append(_scrub_label_text(s))
            continue
        if "=" in s and not s.startswith(("/", "\\", "~")) and "://" not in s.split("=", 1)[0]:
            k, v = s.split("=", 1)
            if "/" in v or "\\" in v or v.startswith("~"):
                parts.append(f"{k}={_scrub_path_value(v)}")
            else:
                parts.append(f"{k}={_scrub_label_text(v)}")
            continue
        if is_header_flag(core):
            in_env_prefix = False
            parts.append(s)
            expect_header = True
            continue
        if is_basic_auth_flag(core):
            if not (in_env_prefix and core == "-u"):
                expect_userpass = True
            parts.append(s)
            continue
        if is_two_token_secret_flag(core):
            in_env_prefix = False
            parts.append(s)
            redact_next = True
            continue
        if in_env_prefix and not core.startswith("-"):
            in_env_prefix = False
        if "/" in s or "\\" in s or s.startswith("~"):
            s = _scrub_path_value(s)
        else:
            s = _scrub_label_text(s)
        parts.append(s)
    raw = sanitize_log_line(" ".join(parts), max_len=64) or ""
    cleaned = " ".join(raw.split())
    if len(cleaned) > 48:
        cleaned = cleaned[:45] + "..."
    return cleaned


def _safe_job_label(job: JobRecord) -> str:
    if job.label and job.label.strip():
        stripped = _strip_control_preserve_len(job.label)
        scrubbed = _scrub_label_text(stripped)
        raw = sanitize_log_line(scrubbed, max_len=64) or job.job_id
        cleaned = " ".join(raw.split())
        if len(cleaned) > 48:
            cleaned = cleaned[:45] + "..."
        return cleaned
    if job.cmd:
        return safe_cmd_label(job.cmd) or job.job_id
    return job.job_id


def compute_cluster_stats(
    *,
    jobs: Sequence[JobRecord],
    nodes: Sequence[NodeRecord],
    node_rollups: Sequence[Mapping[str, Any]],
    block_rollups: Sequence[Mapping[str, Any]],
    window_start: float,
    window_end: float,
    queue_filter: str | None = None,
    node_filter: str | None = None,
    policy: SchedulingPolicy | None = None,
) -> dict[str, Any]:
    """Compute a complete, JSON-serializable cluster stats report over ``[window_start, window_end]``."""
    t0 = float(window_start)
    t1 = max(t0 + 1e-6, float(window_end))
    win_sec = t1 - t0
    sched = policy if policy is not None else BoPFAgedSJFPolicy()

    target_nodes = [n for n in nodes if node_filter is None or n.node_id == node_filter]
    target_nodes.sort(key=lambda n: n.node_id)

    states: collections.Counter[str] = collections.Counter()
    failure_reasons: collections.Counter[str] = collections.Counter()
    waits_all: list[float] = []
    runs_all: list[float] = []
    est_ratios: list[float] = []
    paused_jobs = 0
    paused_total_sec = 0.0
    contended_midrun_jobs = 0

    receipt_count = 0
    timing_grades: collections.Counter[str] = collections.Counter()
    valid_row61_count = 0
    swap_nonzero_count = 0
    midrun_contenders: collections.Counter[str] = collections.Counter()

    by_queue_waits: dict[str, list[float]] = collections.defaultdict(list)
    by_queue_runs: dict[str, list[float]] = collections.defaultdict(list)
    by_queue_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    node_jobs_run: collections.Counter[str] = collections.Counter()
    node_busy_iv: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    any_queued_iv: list[tuple[float, float]] = []
    node_elig_queued_iv: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    static_from_jobs: dict[str, dict[tuple[str, str], list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: [0.0, 0.0])  # [count, wait_sec]
    )

    slowest_runs: list[dict[str, Any]] = []
    slowest_waits: list[dict[str, Any]] = []

    severe_overest_groups: dict[tuple[str, str], dict[str, Any]] = {}
    severe_overest_job_count = 0
    severe_overrun_groups: dict[tuple[str, str], dict[str, Any]] = {}
    severe_overrun_job_count = 0
    mem_under_groups: dict[tuple[str, str], dict[str, Any]] = {}
    mem_under_job_count = 0

    total_window_jobs = 0
    started_window_jobs = 0
    finished_window_jobs = 0

    for job in jobs:
        started_val = _finite_real(job.started_at)
        finished_val = _finite_real(job.finished_at)
        enqueued_val = _finite_real(job.enqueued_at)
        est_val = _finite_real(job.spec.est_sec)
        paused_val = _finite_real(job.paused_sec)

        # 1. Node-wide busy interval & active-job count BEFORE queue_filter so
        #    filtering by queue (e.g. --queue cpu) never misreports a GPU-busy node as idle.
        if started_val is not None and job.node_id:
            a = max(t0, started_val)
            b = min(t1, finished_val if finished_val is not None else t1)
            if b > a:
                node_busy_iv[job.node_id].append((a, b))
                node_jobs_run[job.node_id] += 1

        if queue_filter is not None and job.queue != queue_filter:
            continue

        # 2. Interval accounting for queued wait time & static node eligibility.
        w_end = (
            started_val
            if started_val is not None
            else (finished_val if finished_val is not None else t1)
        )
        if enqueued_val is not None:
            wa = max(t0, enqueued_val)
            wb = min(t1, w_end)
            if wb > wa and job.state not in (JobState.PENDING, JobState.DEP_FAILED):
                any_queued_iv.append((wa, wb))
                wait_overlap = wb - wa
                for node in target_nodes:
                    ok_cap, cap_reason = sched.matches_capabilities(node, job)
                    if ok_cap:
                        node_elig_queued_iv[node.node_id].append((wa, wb))
                        entry = static_from_jobs[node.node_id][("eligible", "")]
                        entry[0] += 1.0
                        entry[1] += wait_overlap
                    else:
                        r_key, blk, _ = normalize_block_reason(cap_reason)
                        entry = static_from_jobs[node.node_id][(r_key, blk)]
                        entry[0] += 1.0
                        entry[1] += wait_overlap

        # 3. Job-level summary & timing distributions (jobs enqueued in [t0, t1]).
        if enqueued_val is None or enqueued_val < t0 or enqueued_val > t1:
            continue
        if node_filter is not None and job.node_id != node_filter:
            continue

        total_window_jobs += 1
        st_str = str(job.state)
        states[st_str] += 1
        by_queue_counts[job.queue]["total"] += 1
        if job.state == JobState.SUCCEEDED:
            by_queue_counts[job.queue]["succeeded"] += 1
        elif job.state in (JobState.FAILED, JobState.TIMED_OUT, JobState.MEM_LIMIT_EXCEEDED, JobState.LEASE_LOST):
            by_queue_counts[job.queue]["failed"] += 1
        elif job.state == JobState.CANCELLED:
            by_queue_counts[job.queue]["cancelled"] += 1
        elif job.state == JobState.DEP_FAILED:
            by_queue_counts[job.queue]["dep_failed"] += 1

        if job.failure_reason and job.state in TERMINAL_JOB_STATES and job.state != JobState.SUCCEEDED:
            raw_fr = str(job.failure_reason).strip()
            if raw_fr.startswith("dependency ") and " ended in " in raw_fr:
                fr = "dependency_failed"
            else:
                scrubbed_fr = scrub_observer_text(
                    _strip_control_preserve_len(raw_fr),
                    home_replacement="home",
                    redacted="redacted",
                )
                fr = _sanitize_token(scrubbed_fr.split(":", 1)[0], max_len=48) or "error"
            failure_reasons[fr] += 1

        job_label = _safe_job_label(job)
        est_sec_disp = round(est_val, 1) if est_val is not None else 0.0
        wait_sec: float | None = None
        run_sec: float | None = None
        if started_val is not None:
            started_window_jobs += 1
            raw_wait = started_val - enqueued_val
            if math.isfinite(raw_wait):
                wait_sec = max(0.0, raw_wait)
                waits_all.append(wait_sec)
                by_queue_waits[job.queue].append(wait_sec)
                slowest_waits.append(
                    {
                        "job_id": job.job_id,
                        "queue": job.queue,
                        "node_id": job.node_id,
                        "state": st_str,
                        "wait_sec": round(wait_sec, 1),
                        "est_sec": est_sec_disp,
                        "label": job_label,
                    }
                )
        elif job.state == JobState.QUEUED:
            cur_wait = max(0.0, t1 - enqueued_val)
            if math.isfinite(cur_wait):
                slowest_waits.append(
                    {
                        "job_id": job.job_id,
                        "queue": job.queue,
                        "node_id": None,
                        "state": st_str,
                        "wait_sec": round(cur_wait, 1),
                        "est_sec": est_sec_disp,
                        "label": job_label,
                    }
                )

        if started_val is not None and finished_val is not None:
            raw_wall = finished_val - started_val
            if math.isfinite(raw_wall):
                finished_window_jobs += 1
                run_sec = max(0.0, raw_wall)
                runs_all.append(run_sec)
                by_queue_runs[job.queue].append(run_sec)
                if est_val is not None and est_val > 0.0:
                    wall_ratio = run_sec / est_val
                    if math.isfinite(wall_ratio):
                        est_ratios.append(wall_ratio)
                slowest_runs.append(
                    {
                        "job_id": job.job_id,
                        "queue": job.queue,
                        "node_id": job.node_id,
                        "state": st_str,
                        "run_sec": round(run_sec, 1),
                        "wait_sec": round(wait_sec or 0.0, 1),
                        "est_sec": est_sec_disp,
                        "label": job_label,
                    }
                )

                # Severe runtime estimate skew diagnostics (finished non-cancelled jobs,
                # subtracting paused_sec to reflect active execution duration).
                if job.state in TERMINAL_JOB_STATES and job.state not in (
                    JobState.CANCELLED,
                    JobState.DEP_FAILED,
                ):
                    paused_diag = 0.0 if job.paused_sec is None else paused_val
                    if (
                        raw_wall >= 0.0
                        and paused_diag is not None
                        and paused_diag >= 0.0
                        and est_val is not None
                        and est_val > 0.0
                    ):
                        actual_exec = max(0.0, raw_wall - paused_diag)
                        exec_ratio = actual_exec / est_val
                        excess_est = max(0.0, est_val - actual_exec)
                        if (
                            math.isfinite(actual_exec)
                            and math.isfinite(exec_ratio)
                            and math.isfinite(excess_est)
                        ):
                            grp_key = (job.queue, job_label)
                            is_succ = job.state == JobState.SUCCEEDED
                            if (
                                est_val >= SEVERE_OVERESTIMATE_MIN_EST_SEC
                                and exec_ratio < SEVERE_OVERESTIMATE_MAX_RATIO
                                and (
                                    is_succ
                                    or actual_exec >= SEVERE_OVERESTIMATE_MIN_FAILED_EXEC_SEC
                                )
                            ):
                                severe_overest_job_count += 1
                                grp = severe_overest_groups.get(grp_key)
                                if grp is None:
                                    grp = {
                                        "count": 0,
                                        "succeeded": 0,
                                        "ests": [],
                                        "execs": [],
                                        "ratios": [],
                                        "excess_est_sec": 0.0,
                                    }
                                    severe_overest_groups[grp_key] = grp
                                grp["count"] += 1
                                if is_succ:
                                    grp["succeeded"] += 1
                                grp["ests"].append(est_val)
                                grp["execs"].append(actual_exec)
                                grp["ratios"].append(exec_ratio)
                                next_excess = grp["excess_est_sec"] + excess_est
                                if math.isfinite(next_excess):
                                    grp["excess_est_sec"] = next_excess
                            elif (
                                actual_exec >= SEVERE_OVERRUN_MIN_EXEC_SEC
                                and exec_ratio > SEVERE_OVERRUN_MIN_RATIO
                            ):
                                severe_overrun_job_count += 1
                                grp = severe_overrun_groups.get(grp_key)
                                if grp is None:
                                    grp = {
                                        "count": 0,
                                        "succeeded": 0,
                                        "ests": [],
                                        "execs": [],
                                        "ratios": [],
                                    }
                                    severe_overrun_groups[grp_key] = grp
                                grp["count"] += 1
                                if is_succ:
                                    grp["succeeded"] += 1
                                grp["ests"].append(est_val)
                                grp["execs"].append(actual_exec)
                                grp["ratios"].append(exec_ratio)

        paused_cnt = (
            int(job.paused_count)
            if job.paused_count is not None and not isinstance(job.paused_count, bool)
            else 0
        )
        if paused_cnt > 0 or (paused_val is not None and paused_val > 0.0):
            paused_jobs += 1
            if paused_val is not None and paused_val > 0.0:
                paused_total_sec += paused_val
        if job.contended_midrun:
            contended_midrun_jobs += 1

        if job.receipt is not None:
            receipt_count += 1
            rec = job.receipt
            if isinstance(rec, Mapping):
                extra = rec.get("extra") if isinstance(rec.get("extra"), Mapping) else {}
                valid_row61 = bool(rec.get("valid_row61", False))
                raw_swap = rec.get("swap_delta_mib")
                raw_swapouts = rec.get("vm_swapouts_delta")
                raw_peak_fp = rec.get("peak_phys_footprint_mib")
            else:
                extra = rec.extra if isinstance(getattr(rec, "extra", None), Mapping) else {}
                valid_row61 = bool(getattr(rec, "valid_row61", False))
                raw_swap = getattr(rec, "swap_delta_mib", None)
                raw_swapouts = getattr(rec, "vm_swapouts_delta", None)
                raw_peak_fp = getattr(rec, "peak_phys_footprint_mib", None)

            tg = extra.get("timing_grade")
            if not isinstance(tg, str) or not tg:
                launch_assess_tmp = extra.get("launch_assessment")
                if isinstance(launch_assess_tmp, Mapping):
                    tg = launch_assess_tmp.get("timing_grade")
            if isinstance(tg, str) and tg:
                timing_grades[_sanitize_token(tg, max_len=24)] += 1
            if valid_row61:
                valid_row61_count += 1
            swap_val = _finite_real(raw_swap)
            swapouts_vals = [
                v
                for v in (
                    _finite_real(raw_swapouts),
                    _finite_real(extra.get("vm_swapouts_delta")),
                )
                if v is not None
            ]
            if (swap_val is not None and swap_val > 0.0) or any(v > 0.0 for v in swapouts_vals):
                swap_nonzero_count += 1

            peak_fp_mib = _finite_real(raw_peak_fp)
            decl_gb = _finite_real(job.spec.mem_gb)
            if (
                peak_fp_mib is not None
                and peak_fp_mib > 0.0
                and decl_gb is not None
                and decl_gb > 0.0
            ):
                peak_gb = peak_fp_mib / 1024.0
                threshold_gb = SEVERE_MEM_UNDERDECL_MIN_RATIO * decl_gb
                if (
                    math.isfinite(peak_gb)
                    and math.isfinite(threshold_gb)
                    and peak_gb > max(SEVERE_MEM_UNDERDECL_MIN_PEAK_GB, threshold_gb)
                ):
                    mem_ratio = peak_gb / decl_gb
                    if math.isfinite(mem_ratio):
                        mem_under_job_count += 1
                        grp_key = (job.queue, job_label)
                        grp = mem_under_groups.get(grp_key)
                        if grp is None:
                            mem_under_groups[grp_key] = {
                                "count": 1,
                                "declared_mem_gb": decl_gb,
                                "max_peak_gb": peak_gb,
                                "max_ratio": mem_ratio,
                                "max_swap_delta_mib": (
                                    max(0.0, swap_val) if swap_val is not None else 0.0
                                ),
                            }
                        else:
                            grp["count"] += 1
                            if peak_gb > grp["max_peak_gb"] or (
                                peak_gb == grp["max_peak_gb"]
                                and decl_gb < grp["declared_mem_gb"]
                            ):
                                grp["max_peak_gb"] = peak_gb
                                grp["declared_mem_gb"] = decl_gb
                            if mem_ratio > grp["max_ratio"]:
                                grp["max_ratio"] = mem_ratio
                            if swap_val is not None and swap_val > grp["max_swap_delta_mib"]:
                                grp["max_swap_delta_mib"] = swap_val

            job_contenders: set[str] = set()
            seen_lists: list[Any] = [extra.get("contenders_seen")]
            launch_assess = extra.get("launch_assessment")
            if isinstance(launch_assess, Mapping):
                seen_lists.append(launch_assess.get("contenders_seen"))
            for contenders_list in seen_lists:
                if isinstance(contenders_list, (list, tuple)):
                    for raw_c in contenders_list:
                        tag = _sanitize_token(str(raw_c).split("(", 1)[0], max_len=48)
                        if tag:
                            job_contenders.add(tag)
            for tag in sorted(job_contenders):
                midrun_contenders[tag] += 1

    # 4. Aggregate rollup rows.
    node_rollup_states: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    node_rollup_idle_reasons: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    node_rollup_totals: dict[str, float] = collections.defaultdict(float)

    for row in node_rollups:
        nid = str(row["node_id"])
        if node_filter is not None and nid != node_filter:
            continue
        sec = float(row["sample_sec"])
        if sec <= 0.0:
            continue
        r_state = str(row["state"])
        r_reason = _canonicalize_rollup_reason(str(row["reason"] or ""))
        node_rollup_states[nid][r_state] += sec
        node_rollup_totals[nid] += sec
        if r_state in ("online_idle_ineligible", "online_idle_blocked", "online_drained", "stale", "offline"):
            key = f"{r_state}:{r_reason}" if r_reason else r_state
            node_rollup_idle_reasons[nid][key] += sec

    dyn_blocks: dict[tuple[str, str, str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    stat_blocks: dict[tuple[str, str, str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    total_dyn_block_sec = 0.0
    total_stat_block_sec = 0.0

    for row in block_rollups:
        q = str(row["queue"])
        nid = str(row["node_id"])
        if queue_filter is not None and q != queue_filter:
            continue
        if node_filter is not None and nid not in (node_filter, "*"):
            continue
        sec = float(row["wait_job_sec"])
        cnt = float(row["samples"])
        if sec <= 0.0:
            continue
        r_key = _canonicalize_rollup_reason(str(row["reason"]))
        blk = str(row["blocker"] or "")
        if is_static_block_reason(r_key):
            entry = stat_blocks[(q, nid, r_key, blk)]
            entry[0] += sec
            entry[1] += cnt
            total_stat_block_sec += sec
        else:
            entry = dyn_blocks[(q, nid, r_key, blk)]
            entry[0] += sec
            entry[1] += cnt
            total_dyn_block_sec += sec

    # 5. Build per-node summary combining job intervals + rollup breakdowns.
    merged_any_q = _merge_intervals(any_queued_iv)
    by_node_list: list[dict[str, Any]] = []
    for node in target_nodes:
        nid = node.node_id
        busy = _merge_intervals(node_busy_iv.get(nid, ()))
        idle = _complement_intervals(busy, t0, t1)
        busy_sec = _interval_total(busy)
        idle_sec = _interval_total(idle)
        idle_any_q_sec = _intersect_total(idle, merged_any_q)
        elig_q = _merge_intervals(node_elig_queued_iv.get(nid, ()))
        idle_elig_q_sec = _intersect_total(idle, elig_q)

        r_tot = node_rollup_totals.get(nid, 0.0)
        r_states = {
            k: round(v, 1) for k, v in sorted(node_rollup_states.get(nid, {}).items())
        }
        top_idle = [
            {
                "reason": k,
                "sec": round(v, 1),
                "pct_of_observed": round((v / r_tot) * 100.0, 1) if r_tot > 0.0 else 0.0,
            }
            for k, v in sorted(
                node_rollup_idle_reasons.get(nid, {}).items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[:6]
        ]
        by_node_list.append(
            {
                "node_id": nid,
                "chip": node.caps.chip_family or node.caps.arch,
                "jobs_run": int(node_jobs_run.get(nid, 0)),
                "busy_sec": round(busy_sec, 1),
                "busy_pct": round((busy_sec / win_sec) * 100.0, 1),
                "idle_sec": round(idle_sec, 1),
                "idle_pct": round((idle_sec / win_sec) * 100.0, 1),
                "idle_while_any_queued_sec": round(idle_any_q_sec, 1),
                "idle_while_any_queued_pct": round((idle_any_q_sec / win_sec) * 100.0, 1),
                "idle_while_eligible_queued_sec": round(idle_elig_q_sec, 1),
                "idle_while_eligible_queued_pct": round((idle_elig_q_sec / win_sec) * 100.0, 1),
                "rollup_sec": round(r_tot, 1),
                "rollup_states_sec": r_states,
                "top_idle_reasons": top_idle,
            }
        )

    # 6. Build per-queue summary.
    all_queues = sorted(set(by_queue_counts) | set(by_queue_waits) | set(by_queue_runs))
    by_queue_list: list[dict[str, Any]] = []
    for q in all_queues:
        qc = by_queue_counts[q]
        ws = by_queue_waits.get(q, [])
        rs = by_queue_runs.get(q, [])
        by_queue_list.append(
            {
                "queue": q,
                "jobs": int(qc["total"]),
                "succeeded": int(qc["succeeded"]),
                "failed": int(qc["failed"]),
                "cancelled": int(qc["cancelled"]),
                "dep_failed": int(qc["dep_failed"]),
                "wait_p50_sec": round(_percentile(ws, 0.50), 1) if ws else None,
                "wait_p95_sec": round(_percentile(ws, 0.95), 1) if ws else None,
                "run_p50_sec": round(_percentile(rs, 0.50), 1) if rs else None,
                "run_p95_sec": round(_percentile(rs, 0.95), 1) if rs else None,
                "total_run_sec": round(sum(rs), 1),
                "total_wait_sec": round(sum(ws), 1),
            }
        )

    # 7. Format top blocked entries (dynamic bottlenecks & static constraints).
    dynamic_top = [
        {
            "queue": q,
            "node_id": nid,
            "reason": r_key,
            "blocker": blk,
            "wait_job_sec": round(vals[0], 1),
            "samples": int(vals[1]),
            "share_pct": round((vals[0] / total_dyn_block_sec) * 100.0, 1) if total_dyn_block_sec > 0.0 else 0.0,
        }
        for (q, nid, r_key, blk), vals in sorted(
            dyn_blocks.items(), key=lambda kv: (-kv[1][0], kv[0])
        )[:15]
    ]
    static_top = [
        {
            "queue": q,
            "node_id": nid,
            "reason": r_key,
            "blocker": blk,
            "wait_job_sec": round(vals[0], 1),
            "samples": int(vals[1]),
            "share_pct": round((vals[0] / total_stat_block_sec) * 100.0, 1) if total_stat_block_sec > 0.0 else 0.0,
        }
        for (q, nid, r_key, blk), vals in sorted(
            stat_blocks.items(), key=lambda kv: (-kv[1][0], kv[0])
        )[:15]
    ]
    static_jobs_by_node: dict[str, list[dict[str, Any]]] = {}
    for node in target_nodes:
        nid = node.node_id
        rows_out = [
            {
                "reason": r_key,
                "blocker": blk,
                "jobs": int(vals[0]),
                "wait_job_sec": round(vals[1], 1),
            }
            for (r_key, blk), vals in sorted(
                static_from_jobs.get(nid, {}).items(),
                key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]),
            )
        ]
        static_jobs_by_node[nid] = rows_out

    terminal_total = sum(states.get(str(s), 0) for s in TERMINAL_JOB_STATES)
    succeeded_cnt = states.get(str(JobState.SUCCEEDED), 0)
    rollup_max_sec = max(node_rollup_totals.values(), default=0.0)
    overruns = sum(1 for r in est_ratios if r > 1.2)

    slowest_runs.sort(key=lambda item: (-item["run_sec"], item["job_id"]))
    slowest_waits.sort(key=lambda item: (-item["wait_sec"], item["job_id"]))

    severe_overestimates_top = [
        {
            "queue": q,
            "label": lbl,
            "count": int(grp["count"]),
            "succeeded": int(grp["succeeded"]),
            "p50_est_sec": round(_percentile(grp["ests"], 0.50) or 0.0, 1),
            "p50_exec_sec": round(_percentile(grp["execs"], 0.50) or 0.0, 1),
            "p50_ratio": round(_percentile(grp["ratios"], 0.50) or 0.0, 3),
            "min_ratio": round(min(grp["ratios"]), 3),
        }
        for (q, lbl), grp in sorted(
            severe_overest_groups.items(),
            key=lambda kv: (
                -int(kv[1]["succeeded"]),
                -int(kv[1]["count"]),
                -round(float(kv[1]["excess_est_sec"]), 1),
                round(_percentile(kv[1]["ratios"], 0.50) or 0.0, 3),
                kv[0][0],
                kv[0][1],
            ),
        )[:MAX_DIAGNOSTIC_TOP]
    ]
    severe_overruns_top = [
        {
            "queue": q,
            "label": lbl,
            "count": int(grp["count"]),
            "succeeded": int(grp["succeeded"]),
            "p50_est_sec": round(_percentile(grp["ests"], 0.50) or 0.0, 1),
            "p50_exec_sec": round(_percentile(grp["execs"], 0.50) or 0.0, 1),
            "p50_ratio": round(_percentile(grp["ratios"], 0.50) or 0.0, 2),
            "max_ratio": round(max(grp["ratios"]), 2),
        }
        for (q, lbl), grp in sorted(
            severe_overrun_groups.items(),
            key=lambda kv: (
                -int(kv[1]["count"]),
                -round(max(kv[1]["ratios"]), 2),
                -round(_percentile(kv[1]["execs"], 0.50) or 0.0, 1),
                kv[0][0],
                kv[0][1],
            ),
        )[:MAX_DIAGNOSTIC_TOP]
    ]
    mem_under_declarations_top = [
        {
            "queue": q,
            "label": lbl,
            "count": int(grp["count"]),
            "declared_mem_gb": round(float(grp["declared_mem_gb"]), 1),
            "max_peak_gb": round(float(grp["max_peak_gb"]), 2),
            "max_ratio": round(float(grp["max_ratio"]), 2),
            "max_swap_delta_mib": round(float(grp["max_swap_delta_mib"]), 1),
        }
        for (q, lbl), grp in sorted(
            mem_under_groups.items(),
            key=lambda kv: (
                -int(kv[1]["count"]),
                -round(float(kv[1]["max_peak_gb"]), 2),
                -round(float(kv[1]["max_ratio"]), 2),
                -round(float(kv[1]["max_swap_delta_mib"]), 1),
                kv[0][0],
                kv[0][1],
            ),
        )[:MAX_DIAGNOSTIC_TOP]
    ]

    return {
        "schema_version": 1,
        "window": {
            "since_sec": round(win_sec, 1),
            "start_ts": round(t0, 3),
            "end_ts": round(t1, 3),
            "bucket_sec": STATS_BUCKET_SEC,
            "queue_filter": queue_filter,
            "node_filter": node_filter,
            "rollup_observed_sec": round(rollup_max_sec, 1),
            "rollup_coverage_pct": round(min(100.0, (rollup_max_sec / win_sec) * 100.0), 1),
        },
        "summary": {
            "total_jobs": total_window_jobs,
            "started_jobs": started_window_jobs,
            "finished_jobs": finished_window_jobs,
            "terminal_jobs": terminal_total,
            "succeeded_rate_pct": round((succeeded_cnt / terminal_total) * 100.0, 1) if terminal_total > 0 else None,
            "states": dict(states.most_common()),
            "paused_jobs": paused_jobs,
            "paused_total_sec": round(paused_total_sec, 1),
            "contended_midrun_jobs": contended_midrun_jobs,
            "top_failure_reasons": [
                {"reason": k, "count": int(v)} for k, v in failure_reasons.most_common(6)
            ],
        },
        "timings": {
            "queue_wait": _timing_summary(waits_all),
            "run_duration": _timing_summary(runs_all),
            "est_accuracy": {
                "count": len(est_ratios),
                "p50_ratio": round(_percentile(est_ratios, 0.50), 2) if est_ratios else None,
                "p90_ratio": round(_percentile(est_ratios, 0.90), 2) if est_ratios else None,
                "overrun_count": overruns,
                "overrun_pct": round((overruns / len(est_ratios)) * 100.0, 1) if est_ratios else None,
            },
        },
        "by_queue": by_queue_list,
        "by_node": by_node_list,
        "blocked": {
            "rollup_dynamic_total_sec": round(total_dyn_block_sec, 1),
            "rollup_static_total_sec": round(total_stat_block_sec, 1),
            "dynamic_top": dynamic_top,
            "static_top": static_top,
            "static_from_jobs_by_node": static_jobs_by_node,
        },
        "receipts": {
            "count": receipt_count,
            "timing_grades": dict(timing_grades.most_common()),
            "valid_row61_count": valid_row61_count,
            "swap_nonzero_count": swap_nonzero_count,
            "top_midrun_contenders": [
                {"contender": k, "count": int(v)}
                for k, v in sorted(midrun_contenders.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            ],
        },
        "diagnostics": {
            "severe_overestimates": {
                "count": severe_overest_job_count,
                "threshold_ratio": SEVERE_OVERESTIMATE_MAX_RATIO,
                "min_est_sec": SEVERE_OVERESTIMATE_MIN_EST_SEC,
                "top": severe_overestimates_top,
            },
            "severe_overruns": {
                "count": severe_overrun_job_count,
                "threshold_ratio": SEVERE_OVERRUN_MIN_RATIO,
                "min_exec_sec": SEVERE_OVERRUN_MIN_EXEC_SEC,
                "top": severe_overruns_top,
            },
            "mem_under_declarations": {
                "count": mem_under_job_count,
                "threshold_ratio": SEVERE_MEM_UNDERDECL_MIN_RATIO,
                "min_peak_gb": SEVERE_MEM_UNDERDECL_MIN_PEAK_GB,
                "top": mem_under_declarations_top,
            },
        },
        "slowest_run": slowest_runs[:5],
        "slowest_wait": slowest_waits[:5],
    }


def _row_to_node_readonly(row: sqlite3.Row) -> NodeRecord:
    keys = set(row.keys())
    raw_res_id = row["reserved_strict_job_id"] if "reserved_strict_job_id" in keys else None
    raw_res_since = row["reserved_strict_since"] if "reserved_strict_since" in keys else None
    raw_yield_until = row["strict_yield_until"] if "strict_yield_until" in keys else None
    raw_yield_job = row["strict_yield_job_id"] if "strict_yield_job_id" in keys else None
    raw_settling_since = (
        row["strict_settling_since"] if "strict_settling_since" in keys else None
    )
    raw_settling_job = (
        row["strict_settling_job_id"] if "strict_settling_job_id" in keys else None
    )
    return NodeRecord(
        node_id=str(row["node_id"]),
        status=str(row["status"]),
        caps=NodeCapabilities.from_dict(json.loads(row["caps_json"])),
        telemetry=NodeTelemetry.from_dict(json.loads(row["telemetry_json"])),
        config=NodeConfig.from_dict(json.loads(row["config_json"])),
        registered_at=float(row["registered_at"]),
        last_heartbeat_at=float(row["last_heartbeat_at"]),
        reserved_strict_job_id=raw_res_id,
        reserved_strict_since=(float(raw_res_since) if raw_res_since is not None else None),
        strict_yield_until=(float(raw_yield_until) if raw_yield_until is not None else None),
        strict_yield_job_id=raw_yield_job,
        strict_settling_since=(
            float(raw_settling_since) if raw_settling_since is not None else None
        ),
        strict_settling_job_id=raw_settling_job,
    )


def _row_to_job_readonly(row: sqlite3.Row) -> JobRecord:
    keys = set(row.keys())

    def _opt(name: str, default: Any = None) -> Any:
        return row[name] if name in keys else default

    spec = JobSpec.from_dict(json.loads(row["spec_json"]))
    rec_raw = _opt("receipt_json")
    receipt = json.loads(rec_raw) if rec_raw else None
    return JobRecord(
        job_id=str(row["job_id"]),
        spec=spec,
        state=JobState(str(row["state"])),
        created_at=float(row["created_at"]),
        enqueued_at=float(row["enqueued_at"]),
        started_at=float(row["started_at"]) if row["started_at"] is not None else None,
        finished_at=float(row["finished_at"]) if row["finished_at"] is not None else None,
        not_before=float(row["not_before"]) if _opt("not_before") is not None else None,
        node_id=_opt("node_id"),
        fencing_token=int(_opt("fencing_token", 0) or 0),
        lease_expires_at=(
            float(row["lease_expires_at"]) if _opt("lease_expires_at") is not None else None
        ),
        cancel_requested=bool(_opt("cancel_requested", 0)),
        attempts=int(_opt("attempts", 0) or 0),
        jumps_suffered=int(_opt("jumps_suffered", 0) or 0),
        exit_code=int(row["exit_code"]) if _opt("exit_code") is not None else None,
        failure_reason=_opt("failure_reason"),
        receipt=receipt,
        contended_midrun=bool(_opt("contended_midrun", 0)),
        paused_sec=float(_opt("paused_sec", 0.0) or 0.0),
        paused_count=int(_opt("paused_count", 0) or 0),
        paused=bool(_opt("paused", 0)),
        paused_gpu_uma_mib=float(_opt("paused_gpu_uma_mib", 0.0) or 0.0),
    )


def read_cluster_stats_from_db(
    db_path: Path | str,
    *,
    since_sec: float = 86400.0,
    queue: str | None = None,
    node_id: str | None = None,
    policy: SchedulingPolicy | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Strictly read-only stats query directly against a local SQLite ``queue.db``.

    Never creates files, mutates schema, or takes a SQLite write lock. Safely
    handles older databases that do not yet have ``stats_*_rollups`` tables.
    """
    if isinstance(since_sec, bool) or not isinstance(since_sec, (int, float)):
        raise ValidationError("since_sec must be a finite number > 0")
    win = float(since_sec)
    if not math.isfinite(win) or win <= 0.0 or win > MAX_STATS_WINDOW_SEC:
        raise ValidationError(f"since_sec must be > 0 and <= {int(MAX_STATS_WINDOW_SEC)}")

    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"queue database not found: {path}")

    ts = float(now if now is not None else time.time())
    t0 = ts - win
    bucket_cutoff = int(t0 // STATS_BUCKET_SEC) * STATS_BUCKET_SEC

    wal_path = Path(f"{path}-wal")
    shm_path = Path(f"{path}-shm")
    base_uri = path.as_uri()

    def _is_transient_sqlite_error(exc: sqlite3.OperationalError) -> bool:
        code = getattr(exc, "sqlite_errorcode", None)
        if isinstance(code, int) and (code & 0xFF) in (5, 6, 15):
            return True
        msg = str(exc).lower()
        return "locked" in msg or "busy" in msg or "locking protocol" in msg

    def _query_readonly(uri: str) -> tuple[list[NodeRecord], list[JobRecord], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
        max_attempts = 6
        deadline = time.monotonic() + 12.0
        for attempt in range(max_attempts):
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(uri, uri=True, timeout=5.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout = 5000;")
                conn.execute("PRAGMA query_only = ON;")
                node_rows = conn.execute("SELECT * FROM nodes ORDER BY node_id").fetchall()
                nodes_out = [_row_to_node_readonly(r) for r in node_rows]

                job_rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE (enqueued_at >= ? AND enqueued_at <= ?)
                       OR (started_at IS NOT NULL AND started_at <= ? AND (finished_at IS NULL OR finished_at >= ?))
                       OR (finished_at IS NOT NULL AND finished_at >= ? AND enqueued_at <= ?)
                       OR (state IN ('queued', 'running') AND enqueued_at <= ?)
                    """,
                    (t0, ts, ts, t0, t0, ts, ts),
                ).fetchall()
                jobs_out = [_row_to_job_readonly(r) for r in job_rows]

                node_rollups_out: list[Mapping[str, Any]] = []
                block_rollups_out: list[Mapping[str, Any]] = []
                try:
                    node_rollups_out = [
                        dict(r)
                        for r in conn.execute(
                            """
                            SELECT node_id, state, reason,
                                   SUM(sample_sec) AS sample_sec,
                                   SUM(samples) AS samples
                            FROM stats_node_rollups
                            WHERE bucket_ts >= ? AND bucket_ts <= ?
                            GROUP BY node_id, state, reason
                            """,
                            (bucket_cutoff, int(ts)),
                        ).fetchall()
                    ]
                except sqlite3.OperationalError as exc:
                    if "no such table" not in str(exc).lower():
                        raise
                    node_rollups_out = []
                try:
                    block_rollups_out = [
                        dict(r)
                        for r in conn.execute(
                            """
                            SELECT queue, node_id, reason, blocker,
                                   SUM(wait_job_sec) AS wait_job_sec,
                                   SUM(samples) AS samples
                            FROM stats_block_rollups
                            WHERE bucket_ts >= ? AND bucket_ts <= ?
                            GROUP BY queue, node_id, reason, blocker
                            """,
                            (bucket_cutoff, int(ts)),
                        ).fetchall()
                    ]
                except sqlite3.OperationalError as exc:
                    if "no such table" not in str(exc).lower():
                        raise
                    block_rollups_out = []
                return nodes_out, jobs_out, node_rollups_out, block_rollups_out
            except sqlite3.OperationalError as exc:
                if (
                    _is_transient_sqlite_error(exc)
                    and attempt + 1 < max_attempts
                    and time.monotonic() < deadline
                ):
                    time.sleep(min(0.05, 0.005 * (attempt + 1)))
                    continue
                raise
            finally:
                if conn is not None:
                    conn.close()
        return [], [], [], []  # pragma: no cover

    # Cleanly closed WAL DBs have neither -wal nor -shm; opening with immutable=1
    # avoids creating sidecar files and succeeds in read-only directories.
    if not wal_path.exists() and not shm_path.exists():
        nodes, jobs, node_rollups, block_rollups = _query_readonly(f"{base_uri}?mode=ro&immutable=1")
    else:
        try:
            nodes, jobs, node_rollups, block_rollups = _query_readonly(f"{base_uri}?mode=ro")
        except sqlite3.OperationalError:
            if not wal_path.exists():
                nodes, jobs, node_rollups, block_rollups = _query_readonly(
                    f"{base_uri}?mode=ro&immutable=1"
                )
            else:
                raise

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


def _fmt_sec(sec: float | None) -> str:
    if sec is None:
        return "-"
    v = float(sec)
    if v < 60.0:
        return f"{v:.1f}s"
    if v < 3600.0:
        return f"{v / 60.0:.1f}m"
    return f"{v / 3600.0:.2f}h"


def _fmt_window(sec: float | None) -> str:
    if sec is None:
        return "-"
    v = float(sec)
    if v >= 2.0 * 86400.0:
        return f"{v / 86400.0:.1f}d"
    return _fmt_sec(v)


def _fmt_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "-"
    v = float(ratio)
    if v < 0.1:
        return f"{v:.3f}x"
    return f"{v:.2f}x"


def _fmt_job_count(count: int) -> str:
    return "1 job" if count == 1 else f"{count} jobs"


def _fmt_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    if not rows:
        return []
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    lines = [
        "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        "  ".join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return lines


def format_stats_text(stats: Mapping[str, Any]) -> str:
    """Format a ``build_cluster_stats`` report into a scannable plain-text table."""
    win = stats.get("window") or {}
    summ = stats.get("summary") or {}
    tim = stats.get("timings") or {}
    wait_t = tim.get("queue_wait") or {}
    run_t = tim.get("run_duration") or {}
    est_t = tim.get("est_accuracy") or {}
    blocked = stats.get("blocked") or {}
    receipts = stats.get("receipts") or {}

    lines: list[str] = []
    filt_parts = []
    if win.get("queue_filter"):
        filt_parts.append(f"queue={win['queue_filter']}")
    if win.get("node_filter"):
        filt_parts.append(f"node={win['node_filter']}")
    filt_str = f" ({', '.join(filt_parts)})" if filt_parts else ""
    cov_pct = float(win.get("rollup_coverage_pct") or 0.0)
    cov_sec = float(win.get("rollup_observed_sec") or 0.0)
    lines.append(
        f"Cluster Stats — window={_fmt_window(win.get('since_sec'))}{filt_str} "
        f"(live rollup coverage: {cov_pct:.1f}% / {_fmt_sec(cov_sec)})"
    )

    state_str = ", ".join(f"{k}={v}" for k, v in (summ.get("states") or {}).items()) or "none"
    sr = summ.get("succeeded_rate_pct")
    sr_str = f"{sr:.1f}%" if sr is not None else "-"
    lines.append(
        f"Jobs: total={summ.get('total_jobs', 0)} started={summ.get('started_jobs', 0)} "
        f"finished={summ.get('finished_jobs', 0)} success_rate={sr_str} ({state_str})"
    )
    lines.append(
        f"Timings: wait p50={_fmt_sec(wait_t.get('p50_sec'))} p95={_fmt_sec(wait_t.get('p95_sec'))} "
        f"max={_fmt_sec(wait_t.get('max_sec'))} | "
        f"run p50={_fmt_sec(run_t.get('p50_sec'))} p95={_fmt_sec(run_t.get('p95_sec'))} "
        f"max={_fmt_sec(run_t.get('max_sec'))}"
    )
    p50_r = est_t.get("p50_ratio")
    p90_r = est_t.get("p90_ratio")
    ov_c = est_t.get("overrun_count", 0)
    ov_n = est_t.get("count", 0)
    lines.append(
        f"Estimates & Pauses: actual/est p50={f'{p50_r:.2f}x' if p50_r is not None else '-'} "
        f"p90={f'{p90_r:.2f}x' if p90_r is not None else '-'} overruns(>1.2x)={ov_c}/{ov_n} | "
        f"paused={summ.get('paused_jobs', 0)} ({_fmt_sec(summ.get('paused_total_sec'))}) | "
        f"contended_midrun={summ.get('contended_midrun_jobs', 0)}"
    )

    by_queue = stats.get("by_queue") or []
    if by_queue:
        lines.append("")
        lines.append("By Queue:")
        q_rows = [
            [
                str(q["queue"]),
                str(q["jobs"]),
                f"{q['succeeded']}/{q['failed']}",
                f"{_fmt_sec(q['wait_p50_sec'])} / {_fmt_sec(q['wait_p95_sec'])}",
                f"{_fmt_sec(q['run_p50_sec'])} / {_fmt_sec(q['run_p95_sec'])}",
                _fmt_sec(q["total_run_sec"]),
            ]
            for q in by_queue
        ]
        lines.extend(_fmt_table(["QUEUE", "JOBS", "OK/FAIL", "WAIT P50/P95", "RUN P50/P95", "TOTAL_RUN"], q_rows))

    by_node = stats.get("by_node") or []
    if by_node:
        lines.append("")
        lines.append("Nodes (Utilization & Idle While Queued):")
        n_rows = []
        for n in by_node:
            top_idle = ", ".join(
                f"{it['reason']}({_fmt_sec(it['sec'])})" for it in (n.get("top_idle_reasons") or [])[:2]
            ) or ("(collecting rollups)" if float(n.get("rollup_sec") or 0.0) <= 0.0 else "-")
            n_rows.append(
                [
                    str(n["node_id"]),
                    str(n["jobs_run"]),
                    f"{n['busy_pct']:.1f}% ({_fmt_sec(n['busy_sec'])})",
                    f"{n['idle_pct']:.1f}%",
                    f"{n['idle_while_any_queued_pct']:.1f}% ({_fmt_sec(n['idle_while_any_queued_sec'])})",
                    f"{n['idle_while_eligible_queued_pct']:.1f}% ({_fmt_sec(n['idle_while_eligible_queued_sec'])})",
                    top_idle,
                ]
            )
        lines.extend(
            _fmt_table(
                ["NODE", "JOBS", "BUSY", "IDLE", "IDLE_W/ANY_Q", "IDLE_W/ELIG_Q", "TOP_IDLE_WHY (ROLLUP)"],
                n_rows,
            )
        )

    dyn_top = blocked.get("dynamic_top") or []
    if dyn_top:
        lines.append("")
        lines.append("Blocked — Dynamic Bottlenecks (Live Rollups):")
        b_rows = [
            [
                str(b["queue"]),
                str(b["node_id"]),
                str(b["reason"]),
                str(b["blocker"] or "-"),
                _fmt_sec(b["wait_job_sec"]),
                f"{b['share_pct']:.1f}%",
            ]
            for b in dyn_top[:10]
        ]
        lines.extend(_fmt_table(["QUEUE", "NODE", "WHY", "BY_WHAT", "JOB_WAIT", "SHARE"], b_rows))
    else:
        lines.append("")
        lines.append("Blocked — Dynamic Bottlenecks: (no dynamic block rollups recorded in window yet)")

    static_jobs = blocked.get("static_from_jobs_by_node") or {}
    static_rows = []
    for nid, entries in sorted(static_jobs.items()):
        non_elig = [item for item in entries if item["reason"] != "eligible"]
        for item in non_elig[:6]:
            static_rows.append(
                [
                    nid,
                    str(item["reason"]),
                    str(item["blocker"] or "-"),
                    str(item["jobs"]),
                    _fmt_sec(item["wait_job_sec"]),
                ]
            )
    if static_rows:
        lines.append("")
        lines.append("Node Static Ineligibility (Why Queued Jobs Could Not Run on a Node):")
        lines.extend(_fmt_table(["NODE", "WHY", "TARGET", "JOBS", "JOB_WAIT"], static_rows))

    tgrades = receipts.get("timing_grades") or {}
    conts = receipts.get("top_midrun_contenders") or []
    if int(receipts.get("count") or 0) > 0:
        lines.append("")
        tg_str = ", ".join(f"{k}={v}" for k, v in tgrades.items()) or "-"
        lines.append(
            f"Receipts ({receipts.get('count', 0)}): timing_grades=[{tg_str}] "
            f"valid_row61={receipts.get('valid_row61_count', 0)} "
            f"swap_nonzero={receipts.get('swap_nonzero_count', 0)}"
        )
        if conts:
            c_str = ", ".join(f"{c['contender']}({c['count']})" for c in conts[:6])
            lines.append(f"Top Mid-Run Contenders: {c_str}")

    diagnostics = stats.get("diagnostics") or {}
    overest = diagnostics.get("severe_overestimates") or {}
    overest_top = overest.get("top") or []
    if overest_top:
        lines.append("")
        ov_total = int(overest.get("count") or sum(int(it.get("count") or 0) for it in overest_top))
        raw_ov_ratio = overest.get("threshold_ratio")
        ov_ratio = float(raw_ov_ratio if raw_ov_ratio is not None else SEVERE_OVERESTIMATE_MAX_RATIO)
        raw_ov_min_est = overest.get("min_est_sec")
        ov_min_est = raw_ov_min_est if raw_ov_min_est is not None else SEVERE_OVERESTIMATE_MIN_EST_SEC
        lines.append(
            f"Estimate Skew — Severe Overestimates "
            f"(actual/est < {ov_ratio:.1f}x, "
            f"est >= {_fmt_sec(ov_min_est)}; {_fmt_job_count(ov_total)}):"
        )
        oe_rows = []
        for it in overest_top[:6]:
            succ_v = it.get("succeeded")
            succ_cnt = int(succ_v) if succ_v is not None else int(it["count"])
            oe_rows.append(
                [
                    str(it["queue"]),
                    str(it["label"]),
                    f"{it['count']} ({succ_cnt})",
                    _fmt_sec(it.get("p50_est_sec")),
                    _fmt_sec(it.get("p50_exec_sec")),
                    _fmt_ratio(it.get("p50_ratio")),
                    _fmt_ratio(it.get("min_ratio")),
                ]
            )
        lines.extend(
            _fmt_table(
                ["QUEUE", "LABEL", "JOBS (OK)", "P50_EST", "P50_EXEC", "P50_RATIO", "MIN_RATIO"],
                oe_rows,
            )
        )

    overrun = diagnostics.get("severe_overruns") or {}
    overrun_top = overrun.get("top") or []
    if overrun_top:
        lines.append("")
        or_total = int(overrun.get("count") or sum(int(it.get("count") or 0) for it in overrun_top))
        raw_or_ratio = overrun.get("threshold_ratio")
        or_ratio = float(raw_or_ratio if raw_or_ratio is not None else SEVERE_OVERRUN_MIN_RATIO)
        raw_or_min_exec = overrun.get("min_exec_sec")
        or_min_exec = raw_or_min_exec if raw_or_min_exec is not None else SEVERE_OVERRUN_MIN_EXEC_SEC
        lines.append(
            f"Estimate Skew — Severe Overruns "
            f"(actual/est > {or_ratio:.1f}x, "
            f"exec >= {_fmt_sec(or_min_exec)}; {_fmt_job_count(or_total)}):"
        )
        or_rows = []
        for it in overrun_top[:6]:
            succ_v = it.get("succeeded")
            succ_cnt = int(succ_v) if succ_v is not None else int(it["count"])
            or_rows.append(
                [
                    str(it["queue"]),
                    str(it["label"]),
                    f"{it['count']} ({succ_cnt})",
                    _fmt_sec(it.get("p50_est_sec")),
                    _fmt_sec(it.get("p50_exec_sec")),
                    _fmt_ratio(it.get("p50_ratio")),
                    _fmt_ratio(it.get("max_ratio")),
                ]
            )
        lines.extend(
            _fmt_table(
                ["QUEUE", "LABEL", "JOBS (OK)", "P50_EST", "P50_EXEC", "P50_RATIO", "MAX_RATIO"],
                or_rows,
            )
        )

    mem_under = diagnostics.get("mem_under_declarations") or {}
    mem_under_top = mem_under.get("top") or []
    if mem_under_top:
        lines.append("")
        mu_total = int(mem_under.get("count") or sum(int(it.get("count") or 0) for it in mem_under_top))
        raw_mu_ratio = mem_under.get("threshold_ratio")
        mu_ratio = float(raw_mu_ratio if raw_mu_ratio is not None else SEVERE_MEM_UNDERDECL_MIN_RATIO)
        raw_mu_min_peak = mem_under.get("min_peak_gb")
        mu_min_peak = float(raw_mu_min_peak if raw_mu_min_peak is not None else SEVERE_MEM_UNDERDECL_MIN_PEAK_GB)
        lines.append(
            f"Memory Under-Declarations "
            f"(peak > {mu_ratio:.1f}x declared "
            f"& > {mu_min_peak:.1f} GiB; {_fmt_job_count(mu_total)}):"
        )
        mu_rows = []
        for it in mem_under_top[:6]:
            sw = float(it.get("max_swap_delta_mib") or 0.0)
            sw_str = f"+{sw:.1f} MiB" if sw > 0.0 else "-"
            decl_v = it.get("declared_mem_gb")
            peak_v = it.get("max_peak_gb")
            mu_rows.append(
                [
                    str(it["queue"]),
                    str(it["label"]),
                    str(it["count"]),
                    f"{float(decl_v):.1f} GiB" if decl_v is not None else "-",
                    f"{float(peak_v):.2f} GiB" if peak_v is not None else "-",
                    _fmt_ratio(it.get("max_ratio")),
                    sw_str,
                ]
            )
        lines.extend(
            _fmt_table(
                ["QUEUE", "LABEL", "JOBS", "DECLARED", "MAX_PEAK", "MAX_RATIO", "MAX_SWAP"],
                mu_rows,
            )
        )

    return "\n".join(lines) + "\n"
