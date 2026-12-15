"""Bridge between Full Silicon HTTP servers (`gateway.py`, `batch_api.py`) and `fast-worker`.

Provides two clean, decoupled integrations without breaking `fast-worker`'s pure-stdlib invariant:
1. `FastWorkerQuiescenceGuard`: strictly read-only guard invoked right before spawning a GPU
   worker subprocess. If `fast-worker` has reserved the node for a strict benchmark
   (`reserving_strict` / running `exclusive_bench` / active GPU flock), raises
   `CapacityExhaustedError` (HTTP `429 Retry-After`) instead of respawning mid-benchmark.
2. `FastWorkerBatchExecutor`: dispatches OpenAI `/v1/batches` and Anthropic `/v1/messages/batches`
   chunks as `fast-worker` GPU/ANE jobs (local loopback `sync_mode="none"` or multi-Mac remote
   `sync_mode="bundle"` + HTTP artifact download), with live cancellation propagation and
   `fast-worker status` observability.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import threading
import time
from typing import Any, Callable, Literal
from urllib.parse import urlsplit
import uuid

from fast_shared.batch_group import run_group, split_chunks
from fast_shared.batch_worker import WorkerRecovery, child_identity, download_chunk, run_recoverable
from fast_shared.idle_evict import (
    CapacityExhaustedError,
    SubprocessGenerationBatchResult,
    _deserialize_batch_result,
    _serialize_batch_result,
    _json_safe,
)

BatchExecutorMode = Literal["local", "fast-worker", "auto"]

_DEFAULT_GPU_LOCK_PATHS: tuple[str, ...] = (
    "/tmp/m4_gpu_validation.lock",
    "/tmp/m5_gpu_validation.lock",
)
_STRICT_BURDEN_STATES: frozenset[str] = frozenset({"reserving_strict"})
_UNSET_NODE_ID: object = object()
_TERMINAL_JOB_STATES: frozenset[str] = frozenset(
    {"SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT", "LEASE_LOST", "MEM_LIMIT_EXCEEDED", "DEP_FAILED"}
)


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlsplit(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def _try_connect_existing_fast_worker(
    *,
    coordinator_url: str | None = None,
    token_file: str | Path | None = None,
    state_dir: str | Path | None = None,
    timeout_sec: float = 1.5,
) -> tuple[Any | None, str | None]:
    """Connect strictly read-only to an already-running `fast-worker` coordinator (never auto-starts)."""
    try:
        from fast_worker.client import connect_or_autostart
    except Exception:
        return None, None

    eff_url = (coordinator_url or os.environ.get("FAST_WORKER_URL") or "").strip() or None
    eff_token_file = token_file or os.environ.get("FAST_WORKER_TOKEN_FILE") or None
    try:
        client = connect_or_autostart(
            url=eff_url,
            token_file=eff_token_file,
            state_dir=state_dir,
            auto_start=False,
            health_timeout_sec=timeout_sec,
        )
        if client is None:
            return None, eff_url
        return client, str(getattr(client, "base_url", eff_url or "http://127.0.0.1:7842"))
    except Exception:
        return None, eff_url


def _connect_or_autostart_fast_worker(
    *,
    coordinator_url: str | None = None,
    token_file: str | Path | None = None,
    state_dir: str | Path | None = None,
    timeout_sec: float = 15.0,
) -> tuple[Any, str]:
    """Connect to an explicit `fast-worker` coordinator or auto-start a local loopback daemon."""
    from fast_worker.client import connect_or_autostart

    eff_url = (coordinator_url or os.environ.get("FAST_WORKER_URL") or "").strip() or None
    eff_token_file = token_file or os.environ.get("FAST_WORKER_TOKEN_FILE") or None
    client = connect_or_autostart(
        url=eff_url,
        token_file=eff_token_file,
        state_dir=state_dir,
        auto_start=(eff_url is None),
        health_timeout_sec=min(5.0, float(timeout_sec)),
    )
    if client is None:
        raise RuntimeError("fast-worker coordinator unavailable")
    return client, str(getattr(client, "base_url", eff_url or "http://127.0.0.1:7842"))


def probe_legacy_gpu_flock_busy(lock_paths: Sequence[str] = _DEFAULT_GPU_LOCK_PATHS) -> str | None:
    """Non-blocking probe returning the lock filename if an external process holds a GPU flock.

    Never creates missing lock files and immediately releases any lock acquired during probing.
    """
    try:
        from fast_worker.legacy_lock import is_lock_busy
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker":
            raise
        from fast_shared.gpu_queue import is_legacy_lock_busy as is_lock_busy
    for path in lock_paths:
        try:
            if is_lock_busy(path):
                return Path(os.path.realpath(path)).name
        except OSError:
            continue
    return None


def _match_selector_str_or_list(actual: str, expected: Any, *, case_insensitive: bool = True) -> bool:
    act = actual.lower() if case_insensitive else actual
    if isinstance(expected, str):
        exp = expected.lower() if case_insensitive else expected
        return act == exp
    if isinstance(expected, (list, tuple, set, frozenset)):
        exps = {str(x).lower() if case_insensitive else str(x) for x in expected}
        return act in exps
    return False


def _normalize_selector_chip(value: str) -> str:
    cleaned = value.strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(cleaned.split())


def _match_selector_chip_or_list(actual: str, expected: Any) -> bool:
    norm_actual = _normalize_selector_chip(actual)
    if isinstance(expected, (list, tuple, set, frozenset)):
        return any(_normalize_selector_chip(str(v)) == norm_actual for v in expected)
    return _normalize_selector_chip(str(expected)) == norm_actual


def _job_targets_node(
    job: Mapping[str, Any],
    spec: Mapping[str, Any],
    target_node_id: str,
    target_node: Mapping[str, Any] | None,
) -> bool:
    """Return True if ``job`` is assigned to or could plausibly be scheduled onto ``target_node_id``.

    Fails closed (returns True) when node capability fields required to exclude the job
    are omitted from a partial status snapshot.
    """
    raw_nid = job.get("node_id")
    if isinstance(raw_nid, str) and raw_nid.strip():
        return raw_nid.strip() == target_node_id

    protected_nid = spec.get("protected_node_id")
    if isinstance(protected_nid, str) and protected_nid.strip():
        if protected_nid.strip() != target_node_id:
            return False

    req = spec.get("require") if isinstance(spec.get("require"), Mapping) else {}
    if not req:
        return True

    for key in ("node_id", "node"):
        if key in req and req[key] is not None:
            if not _match_selector_str_or_list(target_node_id, req[key], case_insensitive=False):
                return False

    caps = target_node.get("caps") if (isinstance(target_node, Mapping) and isinstance(target_node.get("caps"), Mapping)) else None
    if "hostname" in req and req["hostname"] is not None:
        raw_host = caps.get("hostname") if caps is not None else None
        actual_host = str(raw_host).strip() if isinstance(raw_host, str) and raw_host.strip() else target_node_id
        if not _match_selector_str_or_list(actual_host, req["hostname"], case_insensitive=True):
            return False

    if caps is None:
        return True

    for key in ("os", "arch", "gpu_family", "hw_model"):
        if key in req and req[key] is not None:
            actual = caps.get(key)
            if isinstance(actual, str) and actual.strip():
                if not _match_selector_str_or_list(actual.strip(), req[key], case_insensitive=True):
                    return False

    for key in ("chip", "chip_family"):
        if key in req and req[key] is not None:
            actual = caps.get("chip_family")
            if isinstance(actual, str) and actual.strip():
                if not _match_selector_chip_or_list(actual, req[key]):
                    return False

    for key in ("has_nax", "has_eff_cores"):
        if key in req and req[key] is not None and caps.get(key) is not None:
            if bool(caps.get(key)) != bool(req[key]):
                return False

    if "dual_ane" in req and req["dual_ane"] is not None:
        raw_dual = caps.get("dual_ane")
        raw_ane = caps.get("ane_cores")
        if raw_dual is not None or raw_ane is not None:
            ane_ge_32 = (
                not isinstance(raw_ane, bool)
                and isinstance(raw_ane, (int, float))
                and math.isfinite(float(raw_ane))
                and float(raw_ane) >= 32.0
            )
            if bool(bool(raw_dual) or ane_ge_32) != bool(req["dual_ane"]):
                return False

    if "min_mem_gb" in req and req["min_mem_gb"] is not None and caps.get("mem_gb") is not None:
        req_mem = req["min_mem_gb"]
        cap_mem = caps["mem_gb"]
        if (
            not isinstance(req_mem, bool)
            and not isinstance(cap_mem, bool)
            and isinstance(req_mem, (int, float))
            and isinstance(cap_mem, (int, float))
            and math.isfinite(float(req_mem))
            and math.isfinite(float(cap_mem))
            and float(cap_mem) > 0.0
            and float(cap_mem) + 1e-9 < float(req_mem)
        ):
            return False

    int_map = (
        ("min_p_cores", "perf_cores"),
        ("min_perf_cores", "perf_cores"),
        ("min_cpu_cores", "cpu_cores"),
        ("min_gpu_cores", "gpu_cores"),
        ("min_ane_cores", "ane_cores"),
    )
    for req_key, cap_key in int_map:
        if req_key in req and req[req_key] is not None and caps.get(cap_key) is not None:
            need = req[req_key]
            have = caps[cap_key]
            if (
                not isinstance(need, bool)
                and not isinstance(have, bool)
                and isinstance(need, (int, float))
                and isinstance(have, (int, float))
                and math.isfinite(float(need))
                and math.isfinite(float(have))
                and float(need).is_integer()
                and float(have).is_integer()
                and int(have) < int(need)
            ):
                return False

    return True


class FastWorkerQuiescenceGuard:
    """Guard preventing GPU model respawns while `fast-worker` holds the GPU for strict benchmarks."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        coordinator_url: str | None = None,
        token_file: str | Path | None = None,
        state_dir: str | Path | None = None,
        node_id: str | None = None,
        block_on_any_gpu_job: bool = False,
        check_legacy_gpu_flock: bool = True,
        yield_idle_resident: bool = False,
        gpu_lock_paths: Sequence[str] = _DEFAULT_GPU_LOCK_PATHS,
        retry_after_sec: int = 5,
        cache_ttl_sec: float = 0.25,
        status_reader: Callable[[], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.coordinator_url = coordinator_url
        self.token_file = token_file
        self.state_dir = state_dir
        self.node_id: str | None = (
            node_id.strip() if isinstance(node_id, str) and node_id.strip() else None
        )
        self.block_on_any_gpu_job = bool(block_on_any_gpu_job)
        self.check_legacy_gpu_flock = bool(check_legacy_gpu_flock)
        self.yield_idle_resident = yield_idle_resident
        self.gpu_lock_paths = tuple(gpu_lock_paths)
        self.retry_after_sec = max(1, int(retry_after_sec))
        self.cache_ttl_sec = max(0.0, float(cache_ttl_sec))
        self._status_reader = status_reader
        self._lock = threading.Lock()
        self._last_check_mono: float = -1e9
        self._last_result: tuple[bool, str | None] = (False, None)
        self._discovered_node_id: str | None = None
        self._derived_local_node_id: str | None = None
        self._derived_local_probed: bool = False

    def _resolve_discovered_node_id(self, st: Mapping[str, Any]) -> str | None:
        if self.node_id is not None:
            return self.node_id
        nodes = st.get("nodes") or []
        node_ids = {
            n["node_id"].strip()
            for n in nodes
            if isinstance(n, Mapping)
            and isinstance(n.get("node_id"), str)
            and n["node_id"].strip()
        }
        if not node_ids:
            return None
        try:
            from fast_worker.client import read_daemon_info, resolve_state_dir

            info = read_daemon_info(resolve_state_dir(self.state_dir)) or {}
            raw_info_nid = info.get("node_id")
            if isinstance(raw_info_nid, str) and raw_info_nid.strip() in node_ids:
                return raw_info_nid.strip()
        except Exception:
            pass
        env_nid = (os.environ.get("FAST_WORKER_NODE_ID") or "").strip()
        if env_nid and env_nid in node_ids:
            return env_nid
        with self._lock:
            probed = self._derived_local_probed
            derived = self._derived_local_node_id
        if not probed:
            try:
                from fast_worker.agent import derive_node_id

                derived = derive_node_id(None)
            except Exception:
                derived = None
            with self._lock:
                self._derived_local_node_id = derived
                self._derived_local_probed = True
        if isinstance(derived, str) and derived in node_ids:
            return derived
        return None

    def _read_cluster_status_with_node_id(self) -> tuple[Mapping[str, Any] | None, str | None]:
        if self._status_reader is not None:
            return self._status_reader(), self.node_id
        client, _ = _try_connect_existing_fast_worker(
            coordinator_url=self.coordinator_url,
            token_file=self.token_file,
            state_dir=self.state_dir,
            timeout_sec=0.75,
        )
        if client is None:
            return None, self.node_id
        try:
            st = client.status(include_why=False, include_terminal=False)
            if hasattr(st, "to_dict"):
                st = st.to_dict()
            snap_node_id = self.node_id
            if self.yield_idle_resident:
                from fast_worker.client import read_daemon_info, resolve_state_dir
                info = read_daemon_info(resolve_state_dir(self.state_dir)) or {}
                if not info.get("instance_id") or info["instance_id"] != client.health().get("instance_id"):
                    return None, self.node_id
                local = next(n for n in st["nodes"] if n["node_id"] == info["node_id"])
                path = local["config"].get("legacy_gpu_lock_path")
                info_nid = info["node_id"].strip() if isinstance(info.get("node_id"), str) and info["node_id"].strip() else None
                with self._lock:
                    if path and path not in self.gpu_lock_paths:
                        self.gpu_lock_paths = (*self.gpu_lock_paths, path)
                    if self.node_id is None and info_nid is not None:
                        self._discovered_node_id = info_nid
                if snap_node_id is None:
                    snap_node_id = info_nid
            if isinstance(st, Mapping):
                if not self.yield_idle_resident and self.node_id is None:
                    discovered = self._resolve_discovered_node_id(st)
                    with self._lock:
                        self._discovered_node_id = discovered
                    snap_node_id = discovered
                return st, snap_node_id
        except Exception:
            return None, self.node_id
        return None, self.node_id

    def _read_cluster_status(self) -> Mapping[str, Any] | None:
        st, _ = self._read_cluster_status_with_node_id()
        return st

    def _inspect_status_busy(
        self,
        status_dict: Mapping[str, Any],
        own: tuple[str, str] | None = None,
        *,
        node_id: Any = _UNSET_NODE_ID,
    ) -> str | None:
        if node_id is not _UNSET_NODE_ID:
            target_node_id: str | None = (
                node_id.strip() if isinstance(node_id, str) and node_id.strip() else None
            )
        elif self.node_id is not None:
            target_node_id = self.node_id
        else:
            with self._lock:
                target_node_id = self._discovered_node_id

        nodes = status_dict.get("nodes") or []
        target_node: Mapping[str, Any] | None = None
        reserved_here: set[str] = set()
        reserved_elsewhere: set[str] = set()
        if target_node_id is not None:
            for node in nodes:
                if not isinstance(node, Mapping):
                    continue
                nid = node.get("node_id")
                res_jid = node.get("reserved_strict_job_id")
                if nid == target_node_id:
                    target_node = node
                    if res_jid:
                        reserved_here.add(str(res_jid))
                elif res_jid and node.get("status") in (None, "online"):
                    reserved_elsewhere.add(str(res_jid))
            reserved_elsewhere -= reserved_here

        paused_queues: set[str] = set()
        for q in status_dict.get("queues") or []:
            if isinstance(q, Mapping) and q.get("paused"):
                qname = str(q.get("name") or "").strip().lower()
                if qname:
                    paused_queues.add(qname)
        raw_server_time = status_dict.get("server_time")
        server_time: float | None = None
        if isinstance(raw_server_time, (int, float)) and not isinstance(raw_server_time, bool):
            parsed_st = float(raw_server_time)
            if math.isfinite(parsed_st) and parsed_st > 0.0:
                server_time = parsed_st

        own_strict_running = False
        jobs = status_dict.get("jobs") or []
        for job in jobs:
            if not isinstance(job, Mapping):
                continue
            jstate = str(job.get("state") or "").strip().upper()
            if jstate not in ("RUNNING", "QUIESCING", "CLAIMED", "QUEUED"):
                continue
            spec = job.get("spec") if isinstance(job.get("spec"), Mapping) else {}
            quiesce = str(spec.get("quiesce") or "").strip().lower()
            wclass = str(spec.get("workload_class") or "").strip().lower()
            queue_name = str(spec.get("queue") or "").strip().lower()
            strict = quiesce == "strict" or wclass == "exclusive_bench"
            if own is not None and own == (job.get("job_id"), job.get("node_id")):
                own_strict_running = strict and jstate == "RUNNING"
                continue
            if jstate == "QUEUED":
                if not strict:
                    continue
                if queue_name and queue_name in paused_queues:
                    continue
                not_before = job.get("not_before")
                if (
                    server_time is not None
                    and isinstance(not_before, (int, float))
                    and not isinstance(not_before, bool)
                    and math.isfinite(float(not_before))
                    and float(not_before) > server_time
                ):
                    continue
                if target_node_id is not None:
                    jid_str = str(job.get("job_id") or "")
                    if jid_str and jid_str in reserved_elsewhere:
                        continue
                    if not _job_targets_node(job, spec, target_node_id, target_node):
                        continue
                return f"queued strict fast-worker job {job.get('job_id', '?')}"
            if target_node_id is not None and not _job_targets_node(job, spec, target_node_id, target_node):
                continue
            if strict:
                return f"active strict fast-worker job {job.get('job_id', '?')}"
            if self.block_on_any_gpu_job and queue_name == "gpu":
                return f"active fast-worker GPU job {job.get('job_id', '?')}"
        for node in nodes:
            if not isinstance(node, Mapping):
                continue
            if target_node_id is not None and node.get("node_id") != target_node_id:
                continue
            if own is not None and own[1] == node.get("node_id"):
                # Claim clears the coordinator reservation, but the agent keeps
                # reporting reserving_strict until the benchmark finishes.
                reserved = node.get("reserved_strict_job_id", "")
                if reserved == own[0] or (reserved is None and own_strict_running):
                    continue
            # The coordinator records a strict reservation before the agent
            # releases its idle GPU lock and updates its burden sample.
            if node.get("reserved_strict_job_id"):
                return f"node {node.get('node_id', 'local')} in reserving_strict"
            tel = node.get("telemetry")
            if isinstance(tel, Mapping):
                bstate = str(tel.get("burden_state") or "").strip().lower()
                if bstate in _STRICT_BURDEN_STATES:
                    return f"node {node.get('node_id', 'local')} in {bstate}"
        return None

    def check_busy(self, *, bypass_cache: bool = False) -> tuple[bool, str | None]:
        if not self.enabled:
            return False, None
        now = time.monotonic()
        with self._lock:
            if not bypass_cache and self.cache_ttl_sec > 0.0 and (now - self._last_check_mono) < self.cache_ttl_sec:
                return self._last_result

        st, snap_node_id = self._read_cluster_status_with_node_id()
        if self.yield_idle_resident and st is None:
            return True, "local worker identity unavailable"
        own = None
        lock_name = None
        if self.check_legacy_gpu_flock:
            # A managed job anywhere in the cluster cannot account for a local
            # flock. Verify each busy path separately, including a second GPU.
            for path in self.gpu_lock_paths:
                lock_name = probe_legacy_gpu_flock_busy((path,))
                if lock_name is None:
                    continue
                if self.block_on_any_gpu_job:
                    break
                try:
                    from fast_worker.legacy_lock import verified_gpu_reservation
                except ImportError:  # Optional or older worker package.
                    break
                own = verified_gpu_reservation(path)
                if own is None:
                    break
                lock_name = None

        reason = self._inspect_status_busy(st, own, node_id=snap_node_id) if isinstance(st, Mapping) else None
        if reason is None and lock_name is not None:
            reason = f"GPU lock held ({lock_name})"

        result = (reason is not None, reason)
        with self._lock:
            # Do not reuse permission after the worker releases its proof.
            self._last_check_mono = time.monotonic() if own is None else -1e9
            self._last_result = result
        return result

    def _request_idle_release(self) -> bool:
        # The marker never grants access. Recheck the real lock and scheduler
        # before spawning, including if another job won the handoff.
        try:
            from fast_worker.client import read_daemon_info, resolve_state_dir
            from fast_worker.resident import idle_marker

            state = resolve_state_dir(self.state_dir)
            info = read_daemon_info(state) or {}
            if info.get("node_id"):
                idle_marker(state, info["node_id"]).unlink()
                return True
        except (ImportError, OSError):
            pass
        return False

    def assert_spawn_allowed(self, model_id: str, *, uses_gpu: bool = True) -> None:
        if not self.enabled or not uses_gpu:
            return
        busy, reason = self.check_busy(bypass_cache=self.yield_idle_resident)
        if busy and self.yield_idle_resident and self._request_idle_release():
            deadline = time.monotonic() + 1.5
            while probe_legacy_gpu_flock_busy(self.gpu_lock_paths) and time.monotonic() < deadline:
                time.sleep(0.025)
            busy, reason = self.check_busy(bypass_cache=True)
        if busy:
            raise CapacityExhaustedError(
                f"Cannot load `{model_id}` while GPU is reserved by fast-worker ({reason}); retry shortly.",
                retry_after_sec=self.retry_after_sec,
                status_code=429,
            )


@dataclass(frozen=True)
class BatchChunkTarget:
    """Factory metadata allowing `FastWorkerBatchExecutor` to run a chunk inside a `fast-worker` job."""

    factory: str
    factory_kwargs: dict[str, Any]
    approx_ram_gb: float = 4.0
    profile: str = "gpu"
    require: dict[str, Any] | None = None


def extract_batch_chunk_target(
    engine_or_adapter: Any,
    *,
    approx_ram_gb: float = 4.0,
    profile: str = "gpu",
    require: Mapping[str, Any] | None = None,
) -> BatchChunkTarget | None:
    """Inspect a `SubprocessIdleEngineManager` (directly or behind an adapter) for a serializable factory."""
    candidates = [engine_or_adapter, getattr(engine_or_adapter, "engine", None)]
    for obj in candidates:
        if obj is None:
            continue
        fac = getattr(obj, "_factory", None)
        fkw = getattr(obj, "_factory_kwargs", None)
        if isinstance(fac, str) and ":" in fac:
            return BatchChunkTarget(
                factory=fac,
                factory_kwargs=dict(fkw) if isinstance(fkw, Mapping) else {},
                approx_ram_gb=float(approx_ram_gb),
                profile=str(profile),
                require=(dict(require) if require else None),
            )
    return None


class FastWorkerBatchExecutor:
    """Submits Full Silicon batch chunks to a `fast-worker` coordinator and collects typed outputs."""

    def __init__(
        self,
        *,
        mode: BatchExecutorMode = "auto",
        resident: bool = False,
        cache_token_file: str | None = None,
        approved_node: str | None = None,
        trust_coordinator: bool = False,
        allow_resident: Callable[[], bool] | None = None,
        coordinator_url: str | None = None,
        token_file: str | Path | None = None,
        state_dir: str | Path | None = None,
        python_executable: str | None = None,
        remote_python_executable: str = ".venv/bin/python",
        poll_interval_sec: float = 0.2,
        job_timeout_sec: float = 3600.0,
        client_override: Any | None = None,
        is_remote_override: bool | None = None,
        before_local_submit_hook: Callable[[str, float], None] | None = None,
    ) -> None:
        if mode not in ("local", "fast-worker", "auto"):
            raise ValueError(f"Unsupported batch_executor mode {mode!r}; choose local|fast-worker|auto")
        self.mode: BatchExecutorMode = mode
        self.resident_scope = uuid.uuid4().hex if resident else None
        self.allow_resident = allow_resident
        self.cache_scope = None
        self.approved_node = approved_node
        self.coordinator_url = coordinator_url
        self.token_file = token_file
        self.state_dir = state_dir
        self.python_executable = str(python_executable or sys.executable)
        self.remote_python_executable = str(remote_python_executable or ".venv/bin/python")
        self.poll_interval_sec = max(0.02, float(poll_interval_sec))
        self.job_timeout_sec = max(10.0, float(job_timeout_sec))
        self._client_override = client_override
        self._is_remote_override = is_remote_override
        self.before_local_submit_hook = before_local_submit_hook
        if bool(approved_node) != trust_coordinator:
            raise ValueError("Approved placement requires explicit coordinator trust")
        if approved_node:
            from .batch_placement import validate_origin
            validate_origin(coordinator_url or "")
            if (mode != "fast-worker" or resident or not coordinator_url or not token_file
                    or client_override is not None or approved_node.strip() != approved_node):
                raise ValueError("Approved placement requires explicit fast-worker URL and token file")
        if cache_token_file:
            from .batch_cache import read_scope
            if resident or approved_node or mode != "fast-worker" or self.destination()[1]:
                raise ValueError("Batch cache requires fresh local fast-worker jobs")
            self.cache_scope = read_scope(Path(cache_token_file).expanduser())

    def destination(self) -> tuple[str, bool]:
        """Identify the requested coordinator without contacting it or starting a daemon."""
        if self.mode == "local":
            return "", False
        if self._client_override is not None:
            url = str(self._client_override.base_url).rstrip("/")
            if self._is_remote_override is not None:
                return url, bool(self._is_remote_override)
        else:
            url = (self.coordinator_url or os.environ.get("FAST_WORKER_URL") or "").strip().rstrip("/")
        return url, bool(self.approved_node or (url and not _is_loopback_url(url)))

    def _check_portable(self, client: Any) -> None:
        if self.approved_node:
            if not client.protected_transport or self.destination() != (client.base_url.rstrip("/"), True):
                raise RuntimeError("Unapproved coordinator")
            return
        # A coordinator URL selects a scheduler, not a trusted model host.
        # Keep portable dispatch restricted to explicitly injected transports
        # until the gateway can verify a pinned destination before upload.
        if (client is not self._client_override or self._is_remote_override is not True
                or self.destination() != (client.base_url.rstrip("/"), True)):
            raise RuntimeError("unapproved remote batch worker placement")

    def resolve_client(self) -> tuple[Any | None, bool]:
        """Return `(client, is_remote)` or `(None, False)` when local execution should be used."""
        if self.approved_node:
            from .batch_placement import connect
            return connect(self.destination()[0], self.token_file, self.state_dir), True
        if self.mode == "local":
            return None, False
        if self._client_override is not None:
            is_rem = (
                bool(self._is_remote_override)
                if self._is_remote_override is not None
                else not _is_loopback_url(str(getattr(self._client_override, "base_url", "http://127.0.0.1:7842")))
            )
            return self._client_override, is_rem
        if self.mode == "auto":
            client, url = _try_connect_existing_fast_worker(
                coordinator_url=self.coordinator_url,
                token_file=self.token_file,
                state_dir=self.state_dir,
            )
            if client is None or url is None:
                return None, False
            return client, (not _is_loopback_url(url))
        client, url = _connect_or_autostart_fast_worker(
            coordinator_url=self.coordinator_url,
            token_file=self.token_file,
            state_dir=self.state_dir,
        )
        return client, (not _is_loopback_url(url))

    @staticmethod
    def _build_chunk_bundle_bytes(chunk_payload: Mapping[str, Any]) -> tuple[bytes, str]:
        # A remote installation may ignore chunk_sizes and combine all rows
        # into one oversized batch. Require a verified local worker for groups.
        if "chunk_sizes" in chunk_payload:
            raise RuntimeError("Grouped batch execution requires a local worker")
        raw_json = json.dumps(_json_safe(chunk_payload), ensure_ascii=False).encode("utf-8")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            ti = tarfile.TarInfo(name="chunk_in.json")
            ti.size = len(raw_json)
            ti.mode = 0o600
            tf.addfile(ti, io.BytesIO(raw_json))
        archive_bytes = buf.getvalue()
        return archive_bytes, hashlib.sha256(archive_bytes).hexdigest()

    def _pin_local_node(self, client: Any, require: dict[str, Any]) -> bool:
        # Local chunk files can only be opened by the gateway's own node.
        from fast_worker.client import read_daemon_info, resolve_state_dir

        info = read_daemon_info(resolve_state_dir(self.state_dir)) or {}
        node_id = info.get("node_id")
        if (
            node_id
            and info.get("instance_id")
            and info["instance_id"] == client.health().get("instance_id")
            and require.get("node_id", node_id) == node_id
        ):
            require["node_id"] = node_id
            return True
        return False

    def _chunk_spec(
        self, batch_id: str, model_id: str, target: BatchChunkTarget,
        require: dict[str, Any], bundle_id: str | None,
        local_in_path: Path | None, local_out_path: Path | None,
        *, grouped: bool = False, verified: bool = False, resident_stamp: str | None = None,
        cache_node: str | None = None, **options: Any,
    ) -> Any:
        from fast_worker.models import JobSpec

        remote = bundle_id is not None
        cmd = [
            self.remote_python_executable if remote else self.python_executable,
            # Older children must reject groups before opening the model.
            "-m", "fast_shared.worker_bridge", "--run-batch-group" if grouped else "--run-batch-chunk",
            "--input", "chunk_in.json" if remote else str(local_in_path),
            "--output", "chunk_out.json" if remote else str(local_out_path),
        ]
        if verified:
            # An older executable must refuse before it can open the model.
            cmd.append("--verify-batch-model")
            if cache_node:
                from .batch_identity import digest
                cmd.append("--cache-node=" + digest(cache_node))
            if (resident_stamp and self.resident_scope and not remote
                    and isinstance(require.get("node_id"), str) and require["node_id"]):
                from .batch_templates import template_for_factory
                from .batch_identity import digest

                tmpl = template_for_factory(target.factory)
                if (tmpl is not None and tmpl.supports_resident and target.profile == tmpl.profile
                        and not target.factory_kwargs.get("prefix_disk_dir")
                        and (self.allow_resident is None or self.allow_resident())):
                    key = digest([self.resident_scope, resident_stamp, model_id, require])
                    cmd.append("--resident-key=" + digest(require["node_id"])[:32] + key[:32])
        overrides: dict[str, Any] = {
            "label": f"batch:{batch_id}:{model_id}",
            "tags": ["full-silicon-batch", model_id],
            "mem_gb": max(1.0, float(target.approx_ram_gb)),
            "timeout_sec": float(self.job_timeout_sec),
            "sync_mode": "bundle" if remote else "none",
            "artifacts": ["chunk_out.json"] if remote else [],
            "artifact_sync_mode": "http",
        }
        if self.approved_node:
            if not verified or not remote or grouped or target.profile != "gpu":
                raise ValueError("Approved placement requires one durable GPU chunk")
            cmd[:1] = ["python", "-I"]
            cmd.append("--protected-node=" + self.approved_node)
            overrides.update(protected_node_id=self.approved_node, python_mode="none",
                             prefer={"node_id": self.approved_node})
        if bundle_id is not None:
            overrides["bundle_id"] = bundle_id
        if require:
            overrides["require"] = require
        if target.profile == "gpu":
            # Avoid evicting the server while running its own batch job unless strict bench demands it
            overrides["quiesce"] = "none"

        overrides.update(options)
        return JobSpec.from_profile(target.profile, cmd, **overrides)

    def run_chunk(
        self,
        *,
        batch_id: str,
        model_id: str,
        target: BatchChunkTarget,
        chunk_payload: Mapping[str, Any],
        work_dir: Path,
        cancel_event: threading.Event,
        on_job_submitted: Callable[[str], None] | None = None,
        recovery: WorkerRecovery | None = None,
    ) -> dict[str, Any]:
        """Submit one batch chunk to `fast-worker`, wait with cancel propagation, and return parsed output."""
        if recovery is not None:
            return run_recoverable(
                self, recovery, batch_id, model_id, target, chunk_payload, work_dir,
                cancel_event, on_job_submitted,
            )
        if self.approved_node:
            raise ValueError("Portable batch requires journal recovery")
        client, is_remote = self.resolve_client()
        if client is None:
            raise RuntimeError("fast-worker coordinator unavailable")

        chunk_token = uuid.uuid4().hex[:12]
        local_in_path: Path | None = None
        local_out_path: Path | None = None
        bundle_id: str | None = None

        require = dict(target.require or {})
        if not is_remote and not self._pin_local_node(client, require):
            raise RuntimeError("cannot confirm local batch worker placement")

        if is_remote:
            self._check_portable(client)
            archive_bytes, sha = self._build_chunk_bundle_bytes(chunk_payload)
            up = client.upload_bundle(archive_bytes, sha256=sha)
            bundle_id = str(up["bundle_id"])
        else:
            if self.before_local_submit_hook is not None:
                self.before_local_submit_hook(model_id, float(target.approx_ram_gb))
            work_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            local_in_path = work_dir / f"fw_chunk_in_{chunk_token}.json"
            local_out_path = work_dir / f"fw_chunk_out_{chunk_token}.json"
            fd = os.open(str(local_in_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(json.dumps(_json_safe(chunk_payload), ensure_ascii=False).encode("utf-8"))

        try:
            spec = self._chunk_spec(
                batch_id, model_id, target, require, bundle_id, local_in_path, local_out_path,
                grouped="chunk_sizes" in chunk_payload,
            )
            rec = client.submit_job(spec)
            fw_job_id = str(rec.job_id)
            if on_job_submitted is not None:
                on_job_submitted(fw_job_id)

            deadline = time.monotonic() + self.job_timeout_sec
            while True:
                if cancel_event.is_set():
                    try:
                        client.cancel_job(fw_job_id, reason="batch_cancelled")
                    except Exception:
                        pass
                    raise RuntimeError(f"fast-worker batch job {fw_job_id} cancelled")

                cur = client.get_job(fw_job_id)
                st = str(cur.state.value if hasattr(cur.state, "value") else cur.state).upper()
                if st == "SUCCEEDED":
                    if is_remote:
                        raw_out = download_chunk(client, cur)
                        return dict(json.loads(raw_out.decode("utf-8")))
                    assert local_out_path is not None
                    return dict(json.loads(local_out_path.read_text(encoding="utf-8")))
                if st in _TERMINAL_JOB_STATES:
                    err_msg = (
                        getattr(cur, "failure_reason", None)
                        or getattr(cur, "error", None)
                        or getattr(cur, "result_summary", None)
                        or (f"exit_code={getattr(cur, 'exit_code', None)}" if getattr(cur, "exit_code", None) is not None else f"state={st}")
                    )
                    raise RuntimeError(f"fast-worker batch job {fw_job_id} ended in {st}: {err_msg}")
                if time.monotonic() >= deadline:
                    try:
                        client.cancel_job(fw_job_id, reason="batch_timeout")
                    except Exception:
                        pass
                    raise TimeoutError(f"fast-worker batch job {fw_job_id} timed out after {self.job_timeout_sec}s")
                time.sleep(self.poll_interval_sec)
        finally:
            for p in (local_in_path, local_out_path):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass


def _import_factory(factory_spec: str) -> Callable[..., Any]:
    mod_name, qualname = factory_spec.split(":", 1)
    obj: Any = importlib.import_module(mod_name.strip())
    for attr in qualname.strip().split("."):
        obj = getattr(obj, attr)
    return obj


def deserialize_batch_result(raw_out: Mapping[str, Any]) -> SubprocessGenerationBatchResult:
    """Use the same generation fields for worker jobs and live IPC."""
    return _deserialize_batch_result(raw_out)


def _execute_chunk(engine: Any, payload: dict) -> dict:
    kind = payload.get("kind")
    if kind == "embeddings":
        from fast_shared.server import run_embedding_request

        req = dict(payload.get("embed_req") or {})
        status, body = run_embedding_request(engine, req, model_name=payload.get("model_name"))
        return {"kind": kind, "status": int(status), "payload": _json_safe(body)}
    if kind not in ("chat", "completions"):
        raise ValueError(f"Unsupported batch chunk kind: {kind!r}")

    from fast_shared.server import _prepare_generation_batch
    from fast_shared.serving_options import check_requirements

    prompts = list(payload.get("prompts") or [])
    gen_kwargs = dict(payload.get("gen_kwargs") or {})
    check_requirements(gen_kwargs)
    gb_fn = getattr(engine, "generate_batch", None)
    if gb_fn is not None:
        prompts, gen_kwargs = _prepare_generation_batch(gb_fn, prompts, gen_kwargs)
    return {"kind": kind, **_serialize_batch_result(engine.generate_batch(prompts, **gen_kwargs))}


def execute_batch_chunk_file(input_path: Path, output_path: Path, *, grouped: bool = False,
                             verified: bool = False, resident=None, protected_node=None) -> int:
    """Run a single chunk or a bounded group under one worker reservation."""
    if protected_node:
        from fast_worker.protected import verify_lease
        from .batch_placement import runtime_digest
        verify_lease(protected_node)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    from .batch_templates import template_for_factory

    spec = str(payload.get("factory") or "")
    tmpl = template_for_factory(spec)
    if protected_node or "_placement" in payload:
        if (not protected_node or not verified or resident or grouped or "_batch_cache" in payload
                or tmpl is None or not tmpl.supports_protected_placement
                or payload.get("kind") not in tmpl.allowed_kinds
                or payload.get("model_name") != tmpl.model_id
                or payload["factory"] != tmpl.factory or payload["factory_kwargs"] != tmpl.options
                or payload["_placement"] != {"node": protected_node, "runtime": runtime_digest(tmpl)}):
            raise ValueError("Unverified installed runner")
    if grouped != ("chunk_sizes" in payload):
        raise ValueError("Batch runner mode does not match input chunk sizes")
    durable = "_worker" in payload
    if durable != verified or (verified and not payload.get("_model_stamp")):
        raise ValueError("Durable batch requires verified model input")
    identity = child_identity(payload, input_path)
    if verified and identity is None:
        raise ValueError("Durable batch requires verified worker identity")
    deadline = identity["deadline"] if identity else None
    chunks = split_chunks(payload)
    from .batch_identity import load_engine, verify_factory

    kwargs = dict(payload.get("factory_kwargs") or {})
    stamp = payload.get("_model_stamp")
    if protected_node:
        from .batch_identity import model_proof
        verify_lease(protected_node)
        actual, current = model_proof(spec, kwargs)
        if actual != payload["_model_sha256"]:
            raise ValueError("Approved model changed")
    else:
        current = verify_factory(spec, kwargs, stamp, payload.get("_model_sha256"))
    if resident is not None:
        from .batch_resident import reset
        if tmpl is None or not tmpl.supports_resident or not verified:
            raise ValueError("Unsupported resident factory")
        pin_fn = getattr(resident, "pin_runtime", None)
        if callable(pin_fn):
            pin_fn(tmpl)
    factory = _import_factory(spec)
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("batch expired before model load")
    from contextlib import nullcontext
    cache = nullcontext({})
    if "_batch_cache" in payload:
        from fast_worker.legacy_lock import GPU_LOCK_HELD_PATH_ENV, verified_gpu_reservation
        from .batch_cache import RestoreTracker, open_cache
        if (not identity or resident is not None or input_path.name != f"fw_chunk_in_{identity['tag']}.json"
                or verified_gpu_reservation(os.environ[GPU_LOCK_HELD_PATH_ENV])
                != (identity["job_id"], identity["node_id"])):
            raise ValueError("Unverified batch cache reservation")
        cache = open_cache(payload, input_path.parent)
    if protected_node:
        verify_lease(protected_node)
    with cache as overrides:
        # Preserve the journalled factory identity but never open an interactive
        # disk store in a batch process, including for legacy Qwen4 targets.
        fresh = dict(kwargs)
        fresh.pop("prefix_disk_dir", None)
        engine = (load_engine(factory, {**fresh, **overrides}, current) if resident is None
                  else resident.acquire(factory, kwargs, current, template=tmpl))
        started = time.monotonic() if resident is not None else 0.0
        try:
            verify_factory(spec, kwargs, current)
            tracker = RestoreTracker(engine) if overrides else None

            def generate(chunk):
                result = _execute_chunk(engine, chunk)
                if tracker:
                    result.setdefault("stats", {})["prefix_disk_restored_tokens"] = tracker.take()
                return result

            if len(chunks) == 1:
                out_obj = generate(payload)
            else:
                out_obj = run_group(chunks, generate, deadline)
        finally:
            if resident is not None:
                resident.generation_sec = time.monotonic() - started
                reset(engine, template=tmpl)
            close_fn = getattr(engine, "close", None)
            if resident is None and callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    if overrides:
                        raise

        if identity is not None:
            if durable:
                # Lazy model components may first be mapped during generation.
                verify_factory(spec, kwargs, current)
                identity["verified_model_stamp"] = stamp
            out_obj["_worker"] = identity
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(json.dumps(out_obj, ensure_ascii=False, default=_json_safe).encode("utf-8"))
            if identity is not None:
                f.flush()
                os.fsync(f.fileno())
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("batch expired before publishing results")
        if protected_node:
            if runtime_digest(tmpl) != payload["_placement"]["runtime"]:
                raise ValueError("Runner changed during generation")
            verify_lease(protected_node)
        os.replace(tmp_path, output_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full Silicon fast-worker batch chunk runner")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-batch-chunk", action="store_true")
    mode.add_argument("--run-batch-group", action="store_true")
    parser.add_argument("--verify-batch-model", action="store_true")
    parser.add_argument("--resident-key", help=argparse.SUPPRESS)
    mode.add_argument("--probe-batch-model", action="store_true")
    parser.add_argument("--protected-node", help=argparse.SUPPRESS)
    parser.add_argument("--cache-node", help=argparse.SUPPRESS)
    parser.add_argument("--template", default="gemma4", help=argparse.SUPPRESS)
    parser.add_argument("--challenge", help=argparse.SUPPRESS)
    parser.add_argument("--input", help="Input chunk spec JSON path")
    parser.add_argument("--output", help="Output chunk result JSON path")
    args = parser.parse_args(argv)
    if args.cache_node:
        from .batch_identity import digest
        if args.cache_node != digest(os.environ.get("FAST_WORKER_NODE_ID")):
            raise RuntimeError("Batch cache moved off the pinned node")
    if args.probe_batch_model:
        from .batch_placement import probe_child
        if not args.challenge or not args.protected_node or args.input or args.output or args.resident_key:
            parser.error("Expected a no-input protected model probe")
        probe_child(args.protected_node, args.challenge, template_id=args.template)
        return 0
    if not args.input or not args.output or (args.protected_node and args.resident_key):
        parser.error("Expected input and output for a single batch execution mode")
    fd = os.environ.pop("FAST_WORKER_RESIDENT_FD", None)
    if args.resident_key:
        from .batch_identity import digest
        if not args.resident_key.startswith(digest(os.environ.get("FAST_WORKER_NODE_ID"))[:32]):
            raise RuntimeError("Resident batch moved off the pinned node")
    if args.resident_key and fd:
        from .batch_resident import serve
        return serve(int(fd), args.resident_key, execute_batch_chunk_file)
    return execute_batch_chunk_file(Path(args.input), Path(args.output), grouped=args.run_batch_group,
                                    verified=args.verify_batch_model, protected_node=args.protected_node)


__all__ = [
    "BatchChunkTarget",
    "BatchExecutorMode",
    "FastWorkerBatchExecutor",
    "FastWorkerQuiescenceGuard",
    "deserialize_batch_result",
    "execute_batch_chunk_file",
    "extract_batch_chunk_target",
    "main",
    "probe_legacy_gpu_flock_busy",
]


if __name__ == "__main__":
    raise SystemExit(main())
